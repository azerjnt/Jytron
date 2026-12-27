#!/usr/bin/env python3
"""Host-side parity tests for the clean Jytron JoE expert implementation.

The implementation under test is Jytron.  Python only builds a deterministic
GGUF fixture, calculates an independent reference, and cross-checks VM/AOT.
No model inference or external model download is involved.
"""
from __future__ import annotations

import math
import struct
import subprocess
import tempfile
import unittest
from pathlib import Path

from tests.run_arm64_emu import LinuxAArch64Emu
from tests.test_jtq2 import _align_up, _write_gguf_v3

ROOT = Path(__file__).resolve().parent.parent
JY = str(ROOT / "native" / "jytron")
D = F = 256


def _f16(value: float) -> bytes:
    return struct.pack("<e", float(value))


def _bases(path: Path) -> dict[str, int]:
    """Return payload bases for the no-KV, three-tensor fixture."""
    data = path.read_bytes()
    nt, nkv = struct.unpack_from("<QQ", data, 8)
    if nkv != 0:
        raise AssertionError("fixture parser expects no metadata")
    pos = 24
    infos: list[tuple[str, int]] = []
    for _ in range(nt):
        nl = struct.unpack_from("<Q", data, pos)[0]
        pos += 8
        name = data[pos : pos + nl].decode()
        pos += nl
        nd = struct.unpack_from("<I", data, pos)[0]
        pos += 4 + nd * 8
        typ = struct.unpack_from("<I", data, pos)[0]
        off = struct.unpack_from("<Q", data, pos + 4)[0]
        pos += 12
        infos.append((name, off))
        if typ not in (0, 1, 104):
            raise AssertionError(f"unexpected tensor type {typ}")
    data_start = _align_up(pos, 32)
    return {name: data_start + off for name, off in infos}


def _driver(path: Path, model: Path, typ: int, bases: dict[str, int]) -> None:
    xs = [((i % 17) - 8) * 0.125 for i in range(D)]
    stride = 0 if typ == 104 else D * F * 2
    lines = [
        f'include "{(ROOT / "lib/joe_expert.jy").as_posix()}"',
        "pack8 p[4096]",
        "fn run_test()",
        "  n = argv(p, 1)",
        "  fd = file_open(p, n)",
        "  if fd < 0",
        "    return 1",
        "  end",
        "  je_cfg[0] = fd",
        f"  je_cfg[1] = {D}",
        f"  je_cfg[2] = {F}",
        "  je_cfg[3] = 0",
        f"  je_cfg[4] = {bases['gate']}",
        f"  je_cfg[5] = {typ}",
        f"  je_cfg[6] = {stride}",
        f"  je_cfg[7] = {bases['up']}",
        f"  je_cfg[8] = {typ}",
        f"  je_cfg[9] = {stride}",
        f"  je_cfg[10] = {bases['down']}",
        f"  je_cfg[11] = {typ}",
        f"  je_cfg[12] = {stride}",
    ]
    lines += [f"  je_x[{i}] = {value}" for i, value in enumerate(xs)]
    lines += [
        "  joe_logits[0] = 0.0",
        "  rc = joe_moe_forward(1, 1, 1)",
        "  print(rc)",
        "  i = 0",
        f"  while i < {D}",
        "    print(je_acc[i])",
        "    i = i + 1",
        "  end",
        "  file_close(fd)",
        "  return 0",
        "end",
        "run_test()",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _one_row_driver(path: Path, typ: int, bases: dict[str, int]) -> None:
    """Build a small AOT workload using the same file-backed JTQ decoder."""
    xs = [((i % 17) - 8) * 0.125 for i in range(D)]
    lines = [
        f'include "{(ROOT / "lib/joe_expert.jy").as_posix()}"',
        "pack8 p[4096]",
        "fn run_test()",
        "  n = argv(p, 1)",
        "  fd = file_open(p, n)",
        "  if fd < 0",
        "    return 1",
        "  end",
        "  je_cfg[0] = fd",
        "  je_cfg[15] = 0",
    ]
    lines += [f"  je_x[{i}] = {value}" for i, value in enumerate(xs)]
    lines += [
        f"  rc = joe_matvec_expert({bases['gate']}, {typ}, 0, {F}, 0, 1, {D}, 0)",
        "  print(rc)",
        "  print(je_proj[0])",
        "  file_close(fd)",
        "  return 0",
        "end",
        "run_test()",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _run(driver: Path, model: Path) -> list[float]:
    result = subprocess.run([JY, str(driver), str(model)], capture_output=True, text=True, timeout=300)
    if result.returncode != 0:
        raise AssertionError(f"{driver}: {result.stdout}\n{result.stderr}")
    lines = result.stdout.splitlines()
    if len(lines) != D + 1 or lines[0] != "1":
        raise AssertionError(f"bad JoE output: {result.stdout[:1000]}")
    return [float(line) for line in lines[1:]]


class JoEExpertTests(unittest.TestCase):
    def test_small_f32_f16_vm_and_aot(self) -> None:
        """Exercise both unquantized formats through the complete MoE path."""
        driver = ROOT / "selfhost/tests/test_joe_expert.jy"
        vm = subprocess.run([JY, str(driver)], capture_output=True, text=True, timeout=300)
        self.assertEqual(vm.returncode, 0, vm.stdout + vm.stderr)
        self.assertIn("TEST JOE EXPERT ALL PASSED", vm.stdout)
        with tempfile.TemporaryDirectory(prefix="joe_expert_small_") as td:
            elf = Path(td) / "small.elf"
            built = subprocess.run([JY, "build", str(driver), "-o", str(elf)], capture_output=True, text=True, timeout=300)
            self.assertEqual(built.returncode, 0, built.stdout + built.stderr)
            emu = LinuxAArch64Emu(str(elf), argv=[str(elf)], max_steps=100_000_000)
            self.assertEqual(emu.run(), 0, emu.stdout.decode(errors="replace"))
            self.assertIn(b"TEST JOE EXPERT ALL PASSED", emu.stdout)

    def test_two_expert_weighted_moe_vm_and_aot(self) -> None:
        """Check expert strides, top-k order, and weighted accumulation."""
        d, f, n_experts = 2, 3, 2
        xs = [0.5, -0.25]

        def value(kind: str, expert: int, row: int, col: int) -> float:
            if kind == "gate":
                return 0.07 * (expert + 1) + 0.03 * row - 0.02 * col
            if kind == "up":
                return -0.04 * (expert + 1) + 0.05 * row + 0.01 * col
            return 0.06 * (expert + 1) - 0.02 * row + 0.04 * col

        def tensor(kind: str) -> bytes:
            rows, cols = (f, d) if kind in ("gate", "up") else (d, f)
            return b"".join(
                struct.pack("<f", value(kind, expert, row, col))
                for expert in range(n_experts)
                for row in range(rows)
                for col in range(cols)
            )

        with tempfile.TemporaryDirectory(prefix="joe_expert_two_") as td:
            work = Path(td)
            model = work / "two_experts.gguf"
            _write_gguf_v3(
                model,
                [],
                [("gate", (d, f, n_experts), 0, tensor("gate")),
                 ("up", (d, f, n_experts), 0, tensor("up")),
                 ("down", (f, d, n_experts), 0, tensor("down"))],
            )
            bases = _bases(model)
            driver = work / "two_experts.jy"
            lines = [
                f'include "{(ROOT / "lib/joe_expert.jy").as_posix()}"',
                "pack8 p[4096]",
                "fn run_test()",
                "  n = argv(p, 1)",
                "  fd = file_open(p, n)",
                "  if fd < 0",
                "    return 1",
                "  end",
                "  je_cfg[0] = fd",
                f"  je_cfg[1] = {d}",
                f"  je_cfg[2] = {f}",
                "  je_cfg[3] = 0",
                f"  je_cfg[4] = {bases['gate']}",
                "  je_cfg[5] = 0",
                f"  je_cfg[6] = {f * d * 4}",
                f"  je_cfg[7] = {bases['up']}",
                "  je_cfg[8] = 0",
                f"  je_cfg[9] = {f * d * 4}",
                f"  je_cfg[10] = {bases['down']}",
                "  je_cfg[11] = 0",
                f"  je_cfg[12] = {d * f * 4}",
                f"  je_x[0] = {xs[0]}",
                f"  je_x[1] = {xs[1]}",
                "  joe_logits[0] = 1.0",
                "  joe_logits[1] = 3.0",
                "  rc = joe_moe_forward(2, 2, 1)",
                "  print(rc)",
                "  print(joe_ids[0])",
                "  print(joe_ids[1])",
                "  print(joe_weights[0])",
                "  print(joe_weights[1])",
                "  print(je_acc[0])",
                "  print(je_acc[1])",
                "  file_close(fd)",
                "  return 0",
                "end",
                "run_test()",
            ]
            driver.write_text("\n".join(lines) + "\n", encoding="utf-8")
            vm = subprocess.run([JY, str(driver), str(model)], capture_output=True, text=True, timeout=300)
            self.assertEqual(vm.returncode, 0, vm.stdout + vm.stderr)
            vm_values = [float(line) for line in vm.stdout.splitlines()]
            self.assertEqual(len(vm_values), 7)
            self.assertEqual(vm_values[:3], [2.0, 1.0, 0.0])

            elf = work / "two_experts.elf"
            built = subprocess.run([JY, "build", str(driver), "-o", str(elf)], capture_output=True, text=True, timeout=300)
            self.assertEqual(built.returncode, 0, built.stdout + built.stderr)
            emu = LinuxAArch64Emu(str(elf), argv=[str(elf), str(model)], max_steps=100_000_000)
            self.assertEqual(emu.run(), 0, emu.stdout.decode(errors="replace"))
            aot_values = [float(line) for line in emu.stdout.decode().splitlines()]
            self.assertEqual(len(aot_values), 7)
            for got, want in zip(aot_values, vm_values):
                self.assertAlmostEqual(got, want, delta=2e-5)

            # Independent reference using the actual float32 fixture values.
            def f32(value_: float) -> float:
                return struct.unpack("<f", struct.pack("<f", value_))[0]

            def matrix(kind: str, expert: int) -> list[list[float]]:
                rows, cols = (f, d) if kind in ("gate", "up") else (d, f)
                return [[f32(value(kind, expert, row, col)) for col in range(cols)] for row in range(rows)]

            def matvec(matrix_: list[list[float]], vector: list[float]) -> list[float]:
                return [sum(a * b for a, b in zip(row, vector)) for row in matrix_]

            def expert_output(expert: int) -> list[float]:
                gate = matvec(matrix("gate", expert), xs)
                up = matvec(matrix("up", expert), xs)
                hidden = [(v / (1.0 + math.exp(-v))) * up[i] for i, v in enumerate(gate)]
                return matvec(matrix("down", expert), hidden)

            logits = [1.0, 3.0]
            probs = [math.exp(v - max(logits)) for v in logits]
            probs = [v / sum(probs) for v in probs]
            ids = sorted(range(n_experts), key=lambda i: (-logits[i], i))
            weights = [probs[i] for i in ids]
            weights = [v / sum(weights) for v in weights]
            expected = [0.0, 0.0]
            for weight, expert in zip(weights, ids):
                output = expert_output(expert)
                for i in range(d):
                    expected[i] += weight * output[i]
            for got, want in zip(vm_values[3:5], weights):
                self.assertAlmostEqual(got, want, delta=2e-5)
            for got, want in zip(vm_values[5:], expected):
                self.assertAlmostEqual(got, want, delta=2e-5)

    def test_jtq_flattened_expert_offset_vm_and_aot(self) -> None:
        rows_per_expert, n_experts = 2, 2
        xs = [((i % 17) - 8) * 0.125 for i in range(D)]
        raw = b"".join(
            _f16(float(row + 1))
            for row in range(rows_per_expert * n_experts)
            for _ in range(D)
        )
        with tempfile.TemporaryDirectory(prefix="joe_expert_flat_") as td:
            work = Path(td)
            source = work / "flat.gguf"
            quantized = work / "flat_jtq.gguf"
            _write_gguf_v3(source, [], [("gate", (D, rows_per_expert, n_experts), 1, raw)])
            converted = subprocess.run(
                [JY, str(ROOT / "selfhost/jquant/jtq_convert.jy"), str(source), str(quantized),
                 "--preset", "16", "--yes", "--no-sqnr"],
                capture_output=True, text=True, timeout=300,
            )
            self.assertEqual(converted.returncode, 0, converted.stdout + converted.stderr)
            base = _bases(quantized)["gate"]
            driver = work / "flat.jy"
            lines = [
                f'include "{(ROOT / "lib/joe_expert.jy").as_posix()}"',
                "pack8 p[4096]",
                "fn run_test()",
                "  n = argv(p, 1)",
                "  fd = file_open(p, n)",
                "  if fd < 0",
                "    return 1",
                "  end",
                "  je_cfg[0] = fd",
                "  je_cfg[15] = 0",
            ]
            lines += [f"  je_x[{i}] = {value}" for i, value in enumerate(xs)]
            lines += [
                f"  rc = joe_matvec_expert({base}, 104, 1, {rows_per_expert}, 1, 1, {D}, 0)",
                "  print(rc)",
                "  print(je_proj[0])",
                f"  bad = joe_matvec_expert({base}, 104, {n_experts}, {rows_per_expert}, 0, 1, {D}, 0)",
                "  print(bad)",
                "  file_close(fd)",
                "  return 0",
                "end",
                "run_test()",
            ]
            driver.write_text("\n".join(lines) + "\n", encoding="utf-8")
            vm = subprocess.run([JY, str(driver), str(quantized)], capture_output=True, text=True, timeout=300)
            self.assertEqual(vm.returncode, 0, vm.stdout + vm.stderr)
            vm_lines = vm.stdout.splitlines()
            self.assertEqual(len(vm_lines), 3)
            self.assertEqual(vm_lines[0], "1")
            self.assertLess(float(vm_lines[2]), 0.0)
            self.assertAlmostEqual(float(vm_lines[1]), 4.0 * sum(xs), delta=2e-5)

            elf = work / "flat.elf"
            built = subprocess.run([JY, "build", str(driver), "-o", str(elf)], capture_output=True, text=True, timeout=300)
            self.assertEqual(built.returncode, 0, built.stdout + built.stderr)
            emu = LinuxAArch64Emu(str(elf), argv=[str(elf), str(quantized)], max_steps=100_000_000)
            self.assertEqual(emu.run(), 0, emu.stdout.decode(errors="replace"))
            aot_lines = emu.stdout.decode().splitlines()
            self.assertEqual(len(aot_lines), 3)
            self.assertEqual(aot_lines[0], vm_lines[0])
            self.assertAlmostEqual(float(aot_lines[1]), float(vm_lines[1]), delta=2e-5)
            self.assertLess(float(aot_lines[2]), 0.0)

    def test_f16_jtq16_and_aot_parity(self) -> None:
        xs = [((i % 17) - 8) * 0.125 for i in range(D)]
        gate = b"".join(_f16(1.0 if c == r else 0.0) for r in range(F) for c in range(D))
        up = b"".join(_f16(1.0 if c == 0 else 0.0) for r in range(F) for c in range(D))
        down = b"".join(_f16(1.0 if c == r else 0.0) for r in range(D) for c in range(F))
        with tempfile.TemporaryDirectory(prefix="joe_expert_") as td:
            work = Path(td)
            source = work / "source.gguf"
            quantized = work / "quantized.gguf"
            _write_gguf_v3(
                source,
                [],
                [("gate", (D, F), 1, gate), ("up", (D, F), 1, up), ("down", (F, D), 1, down)],
            )
            converted = subprocess.run(
                [JY, str(ROOT / "selfhost/jquant/jtq_convert.jy"), str(source), str(quantized),
                 "--preset", "16", "--yes", "--no-sqnr"],
                capture_output=True, text=True, timeout=300,
            )
            self.assertEqual(converted.returncode, 0, converted.stdout + converted.stderr)
            f16_bases = _bases(source)
            jtq_bases = _bases(quantized)
            f16_driver = work / "f16.jy"
            jtq_driver = work / "jtq.jy"
            _driver(f16_driver, source, 1, f16_bases)
            _driver(jtq_driver, quantized, 104, jtq_bases)
            f16_values = _run(f16_driver, source)
            jtq_values = _run(jtq_driver, quantized)
            expected = [xs[0] * (x / (1.0 + math.exp(-x))) for x in xs]
            for got, want in zip(f16_values, expected):
                self.assertAlmostEqual(got, want, delta=2e-5)
            for got, want in zip(jtq_values, expected):
                self.assertAlmostEqual(got, want, delta=2e-5)
            for got, want in zip(f16_values, jtq_values):
                self.assertAlmostEqual(got, want, delta=2e-5)

            # The complete 256-wide MoE forward pass is checked in the VM
            # above.  Use one row for the AOT numerical check so this test is
            # practical on the instruction-level emulator; the small pure
            # Jytron FFN/MoE test covers the complete path in AOT as well.
            one_row = work / "one_row.jy"
            _one_row_driver(one_row, 104, jtq_bases)
            vm_one_row = subprocess.run([JY, str(one_row), str(quantized)], capture_output=True, text=True, timeout=300)
            self.assertEqual(vm_one_row.returncode, 0, vm_one_row.stdout + vm_one_row.stderr)
            elf = work / "one_row.elf"
            built = subprocess.run([JY, "build", str(one_row), "-o", str(elf)], capture_output=True, text=True, timeout=300)
            self.assertEqual(built.returncode, 0, built.stdout + built.stderr)
            emu = LinuxAArch64Emu(str(elf), argv=[str(elf), str(quantized)], max_steps=200_000_000)
            self.assertEqual(emu.run(), 0, emu.stdout.decode(errors="replace"))
            vm_lines = vm_one_row.stdout.splitlines()
            aot_lines = emu.stdout.decode().splitlines()
            self.assertEqual(len(vm_lines), 2)
            self.assertEqual(vm_lines, aot_lines)
            self.assertEqual(aot_lines[0], "1")
            self.assertAlmostEqual(float(aot_lines[1]), xs[0], delta=2e-5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
