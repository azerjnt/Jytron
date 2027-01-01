"""Tests for JoE (lib/joe.jy), JTQ2/JTQ4/JTQ8/JTQ16 role protection, and device-aware auto-JTQ."""
from __future__ import annotations

import os
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
JYTRON_BIN = str(ROOT / "native" / "jytron")
JYTRONC_BIN = str(ROOT / "native" / "jytronc")
GGUF2JTQ2_BIN = str(ROOT / "native" / "gguf2jtq2")

GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_Q8_0 = 8
GGML_TYPE_Q2_K = 10
GGML_TYPE_JTQ2 = 100


def _make_q8_0_bytes(rows: int, cols: int) -> bytes:
    nb = (rows * cols) // 32
    blk = struct.pack("<H", 0x3800) + bytes((i & 0x07) for i in range(32))
    return blk * nb


def _write_gguf_v3(path: Path, tensors: list[tuple[str, tuple[int, ...], int, bytes]]) -> None:
    def _s(text: str) -> bytes:
        b = text.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    buf = bytearray(struct.pack("<IIQQ", 0x46554747, 3, len(tensors), 1))
    buf += _s("general.architecture") + struct.pack("<I", 8) + _s("olmoe")
    align = 32
    off = 0
    payload = bytearray()
    for name, dims, gtype, data in tensors:
        pad = (align - (off % align)) % align
        payload += b"\x00" * pad
        off += pad
        buf += _s(name) + struct.pack("<I", len(dims))
        for d in dims:
            buf += struct.pack("<Q", d)
        buf += struct.pack("<IQ", gtype, off)
        payload += data
        off += len(data)
    pad = (align - (len(buf) % align)) % align
    buf += b"\x00" * pad
    buf += payload
    path.write_bytes(bytes(buf))


def _read_gguf_tensor_types(path: Path) -> dict[str, int]:
    data = path.read_bytes()
    magic, ver, nt, nkv = struct.unpack_from("<IIQQ", data, 0)
    assert magic == 0x46554747 and ver in (2, 3)
    pos = 24
    for _ in range(nkv):
        kl = struct.unpack_from("<Q", data, pos)[0]
        pos += 8 + kl
        vt = struct.unpack_from("<I", data, pos)[0]
        pos += 4
        assert vt == 8  # string (matches fixture)
        vl = struct.unpack_from("<Q", data, pos)[0]
        pos += 8 + vl
    out: dict[str, int] = {}
    for _ in range(nt):
        nl = struct.unpack_from("<Q", data, pos)[0]
        pos += 8
        name = data[pos : pos + nl].decode("utf-8")
        pos += nl
        nd = struct.unpack_from("<I", data, pos)[0]
        pos += 4 + 8 * nd
        gtype = struct.unpack_from("<I", data, pos)[0]
        pos += 12
        out[name] = gtype
    return out


def _make_q2k_bytes(rows: int, cols: int) -> bytes:
    assert cols % 256 == 0
    return (b"\x01\x00" + b"\x00" * 82) * (rows * (cols // 256))


def _make_f32_bytes(n: int) -> bytes:
    return struct.pack(f"<{n}f", *[((i % 17) - 8) * 0.01 for i in range(n)])


class TestJoEAndJtqTiers(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if (
            not Path(JYTRON_BIN).is_file()
            or not Path(JYTRONC_BIN).is_file()
            or not Path(GGUF2JTQ2_BIN).is_file()
        ):
            subprocess.run(["make", "-C", str(ROOT / "native"), "all"], check=True)
        if not (ROOT / "native" / "jquant" / "gguf2jtq2").is_file():
            subprocess.run(["make", "-C", str(ROOT / "native" / "jquant"), "all"], check=True)

    def test_joe_pure_jytron_vm_and_arm64_aot(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "joe_test.jy"
            src.write_text(
                (ROOT / "lib" / "joe.jy").read_text(encoding="utf-8")
                + "\n"
                + (ROOT / "selfhost" / "tests" / "test_joe_engine.jy").read_text(encoding="utf-8"),
                encoding="utf-8",
            )
            fix = Path(td) / "experts.bin"
            fix.write_bytes(bytes([10] * 16 + [20] * 16 + [30] * 16 + [40] * 16))

            vm = subprocess.run([JYTRON_BIN, str(src), str(fix)], capture_output=True, text=True, timeout=30)
            self.assertEqual(vm.returncode, 0, vm.stdout + vm.stderr)
            self.assertIn("JOE TEST ALL PASSED", vm.stdout)

            elf = Path(td) / "joe_test.elf"
            cc = subprocess.run([JYTRONC_BIN, str(src), "-o", str(elf)], capture_output=True, text=True, timeout=30)
            self.assertEqual(cc.returncode, 0, cc.stdout + cc.stderr)
            self.assertTrue(elf.is_file() and elf.stat().st_size > 0)

            emu = subprocess.run(
                [sys.executable, str(ROOT / "tests" / "run_arm64_emu.py"), str(elf), str(fix)],
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(emu.returncode, 0, emu.stdout + emu.stderr)
            self.assertIn("JOE TEST ALL PASSED", emu.stdout)

    def test_gguf2jtq2_router_protection_shared_floor_and_zero_q2k(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            in_gguf = Path(td) / "in_moe.gguf"
            _write_gguf_v3(
                in_gguf,
                [
                    ("blk.0.attn_norm.weight", (256,), GGML_TYPE_F32, _make_f32_bytes(256)),
                    ("blk.0.ffn_gate_inp.weight", (256, 8), GGML_TYPE_Q8_0, _make_q8_0_bytes(8, 256)),
                    ("blk.0.ffn_gate_shexp.weight", (256, 16), GGML_TYPE_F32, _make_f32_bytes(16 * 256)),
                    ("blk.0.ffn_gate_exps.weight", (256, 16), GGML_TYPE_Q8_0, _make_q8_0_bytes(16, 256)),
                    ("blk.0.attn_q.weight", (256, 16), GGML_TYPE_F32, _make_f32_bytes(16 * 256)),
                ],
            )
            for tier, expect_dense in [
                ("JTQ2", GGML_TYPE_JTQ2),
                ("JTQ4", GGML_TYPE_JTQ2),
                ("JTQ8", GGML_TYPE_JTQ2),
                ("JTQ16", GGML_TYPE_F16),
            ]:
                out_gguf = Path(td) / f"out_{tier}.gguf"
                res = subprocess.run(
                    [GGUF2JTQ2_BIN, str(in_gguf), str(out_gguf), "--preset", tier, "--threads", "2"],
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
                types = _read_gguf_tensor_types(out_gguf)
                # ZERO Q2_K tensors may survive conversion in ANY tier!
                self.assertNotIn(GGML_TYPE_Q2_K, types.values(), f"{tier} leaked Q2_K: {types}")
                # Norm stays F32
                self.assertEqual(types["blk.0.attn_norm.weight"], GGML_TYPE_F32)
                # Router MUST be promoted to F16 (JTQ16), NEVER quantized down!
                self.assertEqual(types["blk.0.ffn_gate_inp.weight"], GGML_TYPE_F16)
                # Dense & routed expert match target tier
                self.assertEqual(types["blk.0.ffn_gate_exps.weight"], expect_dense)
                self.assertEqual(types["blk.0.attn_q.weight"], expect_dense)
                # Shared expert is upgraded to JTQ8 (JTQ2 container) or F16 (for JTQ16)
                self.assertEqual(types["blk.0.ffn_gate_shexp.weight"], expect_dense)
                self.assertIn("protected routers=1", res.stdout)

    def test_device_aware_jtq_plan_and_no_user_facing_q2k(self) -> None:
        models = subprocess.run([JYTRON_BIN, "models"], capture_output=True, text=True, timeout=15)
        self.assertEqual(models.returncode, 0, models.stderr)
        self.assertNotIn("Q2_K", models.stdout)
        self.assertIn("joe", models.stdout)

        # Tight/constrained device -> auto-selects JTQ2
        tight = subprocess.run(
            [JYTRON_BIN, "jtq-plan", "qwen:3b", "--ram-mb", "1500"],
            capture_output=True,
            text=True,
            timeout=15,
        )
        self.assertEqual(tight.returncode, 0, tight.stdout + tight.stderr)
        self.assertIn("SELECTED=JTQ2", tight.stdout)
        self.assertIn("constrained device", tight.stderr)

        # Roomy device -> lists multiple options and picks JTQ4 by default
        roomy = subprocess.run(
            [JYTRON_BIN, "jtq-plan", "qwen:1.5b", "--ram-mb", "8000"],
            capture_output=True,
            text=True,
            timeout=15,
        )
        self.assertEqual(roomy.returncode, 0, roomy.stdout + roomy.stderr)
        self.assertIn("SELECTED=JTQ4", roomy.stdout)
        for t in ("JTQ2", "JTQ4", "JTQ8", "JTQ16"):
            self.assertIn(t, roomy.stderr)

        # Sparse JoE streaming -> fits within phone-class 4 GB RAM
        joe_plan = subprocess.run(
            [JYTRON_BIN, "jtq-plan", "joe", "--ram-mb", "4000"],
            capture_output=True,
            text=True,
            timeout=15,
        )
        self.assertEqual(joe_plan.returncode, 0, joe_plan.stdout + joe_plan.stderr)
        self.assertIn("SPARSE_JOE=1", joe_plan.stdout)
        self.assertIn("JTQ2", joe_plan.stderr)

    def test_edge_boost_and_gptq_tans(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            in_gguf = Path(td) / "six_layer.gguf"
            tensors = []
            for l in range(6):
                tensors.append((f"blk.{l}.attn_q.weight", (256, 16), GGML_TYPE_F32, _make_f32_bytes(16 * 256)))
            _write_gguf_v3(in_gguf, tensors)
            out_eb = Path(td) / "six_eb.gguf"
            res = subprocess.run(
                [GGUF2JTQ2_BIN, str(in_gguf), str(out_eb), "--preset", "JTQ2", "--edge-boost", "--threads", "2"],
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
            self.assertIn("edge_boost=2", res.stdout)
            self.assertIn("[edge-boost]", res.stdout)

            out_gptq = Path(td) / "six_gptq.gguf"
            rg = subprocess.run(
                [GGUF2JTQ2_BIN, str(in_gguf), str(out_gptq), "--preset", "JTQ4", "--gptq", "--threads", "2"],
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(rg.returncode, 0, rg.stdout + rg.stderr)
            self.assertEqual(_read_gguf_tensor_types(out_gptq)["blk.0.attn_q.weight"], GGML_TYPE_JTQ2)

    def test_selfhost_models_and_gguf2jtq2_router_guard(self) -> None:
        models_txt = (ROOT / "selfhost" / "models.jy").read_text(encoding="utf-8")
        for forbidden in ("Q2_K", "Q4_K", "Q8_K", "Q16_K", "Q4_0", "Q5_K_M", "IQ4_NL", "olmoe"):
            self.assertNotIn(forbidden, models_txt, f"selfhost/models.jy still contains {forbidden}")
        tm = subprocess.run(
            [JYTRON_BIN, str(ROOT / "selfhost" / "tests" / "test_models.jy")],
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(tm.returncode, 0, tm.stdout + tm.stderr)
        self.assertIn("TEST MODELS ALL PASSED", tm.stdout)

        with tempfile.TemporaryDirectory() as td:
            in_gguf = Path(td) / "in_sh.gguf"
            out_gguf = Path(td) / "out_sh.gguf"
            _write_gguf_v3(
                in_gguf,
                [
                    ("blk.0.attn_norm.weight", (256,), GGML_TYPE_F32, _make_f32_bytes(256)),
                    ("blk.0.ffn_gate_inp.weight", (256, 8), GGML_TYPE_F32, _make_f32_bytes(8 * 256)),
                    ("blk.0.ffn_gate_exps.weight", (256, 16), GGML_TYPE_F32, _make_f32_bytes(16 * 256)),
                ],
            )
            sh = subprocess.run(
                [
                    JYTRON_BIN,
                    str(ROOT / "selfhost" / "jquant" / "gguf2jtq2.jy"),
                    str(in_gguf),
                    str(out_gguf),
                    "--preset",
                    "JTQ2",
                    "--edge-boost",
                ],
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(sh.returncode, 0, sh.stdout + sh.stderr)
            types = _read_gguf_tensor_types(out_gguf)
            self.assertEqual(types["blk.0.attn_norm.weight"], GGML_TYPE_F32)
            # Router MUST stay F32 (never quantized by selfhost gguf2jtq2.jy either!)
            self.assertEqual(types["blk.0.ffn_gate_inp.weight"], GGML_TYPE_F32)
            self.assertEqual(types["blk.0.ffn_gate_exps.weight"], GGML_TYPE_JTQ2)

    def test_pull_local_single_step_jtq(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "demo.gguf"
            _write_gguf_v3(
                src,
                [
                    ("blk.0.ffn_gate_inp.weight", (256, 8), GGML_TYPE_Q8_0, _make_q8_0_bytes(8, 256)),
                    ("blk.0.attn_q.weight", (256, 16), GGML_TYPE_Q8_0, _make_q8_0_bytes(16, 256)),
                ],
            )
            res = subprocess.run(
                [JYTRON_BIN, "pull", str(src), "--jtq", "JTQ2"],
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
            out_path = Path(res.stdout.strip().splitlines()[-1])
            self.assertTrue(out_path.name.endswith(".JTQ2.jtq.gguf"))
            self.assertTrue(out_path.is_file())
            types = _read_gguf_tensor_types(out_path)
            self.assertNotIn(GGML_TYPE_Q2_K, types.values())
            self.assertEqual(types["blk.0.ffn_gate_inp.weight"], GGML_TYPE_F16)

    def test_vq4_iq8_vm_and_arm64_aot_parity_odd_rows(self) -> None:
        """Verify v6 and fast JTQ tiers emit their flags and match between VM & ARM64 AOT."""
        with tempfile.TemporaryDirectory() as td:
            in_gguf = Path(td) / "odd_rows.gguf"
            rows, cols = 13, 256  # non-multiple-of-4 rows!
            _write_gguf_v3(
                in_gguf,
                [("w.weight", (cols, rows), GGML_TYPE_F32, _make_f32_bytes(rows * cols))],
            )
            v12_base = (1 << 29) | (1 << 30) | (1 << 22)
            tiers_flags = (
                ("JTQ2-MIN", v12_base | (1 << 24)),
                ("JTQ2-FAST", v12_base | (1 << 23)),
                ("JTQ2", v12_base | (1 << 25)),
                ("JTQ12-3B64", v12_base | (1 << 31)),
                ("JTQ4", v12_base | (1 << 26)),
                ("JTQ5", v12_base | (1 << 27)),
                ("JTQ8", v12_base | (1 << 28)),
                ("JTQ10-2D32", (1 << 22) | (1 << 25)),
                ("JTQ9-2D32", (1 << 16) | (1 << 18)),
                ("JTQ2K", 256),
                ("JTQ4K", 1024),
                ("JTQ8K", 2048),
                ("vq4", 64),
                ("iq8", 128),
            )
            for tier, expect_flag in tiers_flags:
                out_gguf = Path(td) / f"odd_{tier}.gguf"
                res = subprocess.run(
                    [GGUF2JTQ2_BIN, str(in_gguf), str(out_gguf), "--preset", tier, "--threads", "1"],
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
                raw = out_gguf.read_bytes()
                # Locate aligned data start (single tensor, KV has 1 string, align=32)
                magic, ver, nt, nkv = struct.unpack_from("<IIQQ", raw, 0)
                self.assertEqual((magic, ver, nt, nkv), (0x46554747, 3, 1, 1))
                pos = 24
                kl = struct.unpack_from("<Q", raw, pos)[0]; pos += 8 + kl + 4
                vl = struct.unpack_from("<Q", raw, pos)[0]; pos += 8 + vl
                nl = struct.unpack_from("<Q", raw, pos)[0]; pos += 8 + nl
                nd = struct.unpack_from("<I", raw, pos)[0]; pos += 4 + 8 * nd + 12
                data_start = (pos + 31) & ~31
                flag = struct.unpack_from("<I", raw, data_start + 0x10)[0]
                self.assertEqual(flag & ~512, expect_flag, f"{tier}: expected flag {expect_flag}, got {flag}")

                prog = Path(td) / f"mv_{tier}.jy"
                prog.write_text(
                    f"""
pack8 pbuf[512]
array mm[4]
f32 x[{cols}]
f32 out[{rows}]
fn main_mv()
  pl = argv(pbuf, 1)
  sz = file_mmap_open(pbuf, mm, pl)
  if sz < 0
    return 1
  end
  i = 0
  while i < {cols}
    x[i] = float((i % 13) - 6) * 0.1
    i = i + 1
  end
  rc = jtq2_matvec_mmap(out, mm, x, {data_start}, {rows}, {cols}, 1)
  if rc != {rows}
    return 2
  end
  i = 0
  while i < {rows}
    print(out[i])
    i = i + 1
  end
  file_mmap_close(mm)
  return 0
end
m_rc = main_mv()
""",
                    encoding="utf-8",
                )
                vm = subprocess.run([JYTRON_BIN, str(prog), str(out_gguf)], capture_output=True, text=True, timeout=30)
                self.assertEqual(vm.returncode, 0, vm.stdout + vm.stderr)
                vm_vals = [float(ln) for ln in vm.stdout.strip().splitlines()]
                self.assertEqual(len(vm_vals), rows)

                elf = Path(td) / f"mv_{tier}.elf"
                cc = subprocess.run([JYTRONC_BIN, str(prog), "-o", str(elf)], capture_output=True, text=True, timeout=30)
                self.assertEqual(cc.returncode, 0, cc.stdout + cc.stderr)
                emu = subprocess.run(
                    [sys.executable, str(ROOT / "tests" / "run_arm64_emu.py"), str(elf), str(out_gguf)],
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                self.assertEqual(emu.returncode, 0, emu.stdout + emu.stderr)
                emu_vals = [float(ln) for ln in emu.stdout.strip().splitlines()]
                self.assertEqual(len(emu_vals), rows)
                max_err = max(abs(a - b) for a, b in zip(vm_vals, emu_vals))
                self.assertLess(max_err, 1e-4, f"{tier} VM vs ARM64 AOT drift: {max_err}")

    def test_jtq_mirror_publish_build_and_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "tiny.gguf"
            mdir = Path(td) / "mirror"
            _write_gguf_v3(
                src,
                [
                    ("blk.0.ffn_gate_inp.weight", (256, 8), GGML_TYPE_Q8_0, _make_q8_0_bytes(8, 256)),
                    ("blk.0.attn_q.weight", (256, 16), GGML_TYPE_F32, _make_f32_bytes(16 * 256)),
                ],
            )
            res = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "tools" / "jtq_mirror_publish.py"),
                    "build",
                    "--in",
                    str(src),
                    "--out",
                    str(mdir),
                    "--tiers",
                    "JTQ2,JTQ4,JTQ8,JTQ16",
                    "--threads",
                    "1",
                ],
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
            import json
            mf = json.loads((mdir / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(mf["format"], "jtq-mirror-v1")
            for t in ("JTQ2", "JTQ4", "JTQ8", "JTQ16"):
                fn = f"tiny.{t}.jtq.gguf"
                self.assertIn(fn, mf["files"])
                self.assertTrue((mdir / fn).is_file())
                types = _read_gguf_tensor_types(mdir / fn)
                self.assertNotIn(GGML_TYPE_Q2_K, types.values())
                self.assertEqual(types["blk.0.ffn_gate_inp.weight"], GGML_TYPE_F16)

    def test_transformer_stream_joe_integration_compiles(self) -> None:
        """Verify lib/transformer_stream.jy with integrated JoE parses & compiles to ARM64 ELF64."""
        with tempfile.TemporaryDirectory() as td:
            for libf in (ROOT / "lib").glob("*.jy"):
                (Path(td) / libf.name).write_text(libf.read_text(encoding="utf-8"), encoding="utf-8")
            src = Path(td) / "ts_joe_check.jy"
            src.write_text(
                (ROOT / "lib" / "transformer_stream.jy").read_text(encoding="utf-8")
                + """
fn joe_int_main()
  ts_joe_reset()
  ts_joe_load[0] = 5
  ts_joe_load[1] = 5
  ts_joe_load[2] = 5
  ts_joe_load[3] = 5
  h = ts_joe_health_pm(4)
  if h != 1000
    print("FAIL health")
    return 1
  end
  print("TS JOE OK")
  return 0
end
jrc = joe_int_main()
""",
                encoding="utf-8",
            )
            vm = subprocess.run([JYTRON_BIN, str(src)], capture_output=True, text=True, timeout=30)
            self.assertEqual(vm.returncode, 0, vm.stdout + vm.stderr)
            self.assertIn("TS JOE OK", vm.stdout)
            elf = Path(td) / "ts_joe_check.elf"
            cc = subprocess.run([JYTRONC_BIN, str(src), "-o", str(elf)], capture_output=True, text=True, timeout=30)
            self.assertEqual(cc.returncode, 0, cc.stdout + cc.stderr)
            self.assertTrue(elf.is_file() and elf.stat().st_size > 0)

    def test_virtual_jtq_pull_interactive_and_mirror(self) -> None:
        """Virtual *-JTQ.gguf URL plans by RAM, prompts all 4 JTQ tiers, and pulls cleanly from mirror."""
        spec_7b = "hf://bartowski/Qwen2.5-7B-Instruct-GGUF/Qwen2.5-7B-Instruct-JTQ.gguf"
        weak = subprocess.run(
            [JYTRON_BIN, "jtq-plan", spec_7b, "--ram-mb", "3500"],
            capture_output=True, text=True, timeout=15,
        )
        self.assertEqual(weak.returncode, 0, weak.stdout + weak.stderr)
        self.assertIn("PARAMS_M=7000", weak.stdout)
        self.assertIn("SELECTED=JTQ2", weak.stdout)
        for bad in ("Q2_K", "Q4_K", "Q4_0", "Q8_0", "IQ4_NL"):
            self.assertNotIn(bad, weak.stdout + weak.stderr)

        strong = subprocess.run(
            [JYTRON_BIN, "jtq-plan", spec_7b, "--ram-mb", "12000"],
            capture_output=True, text=True, timeout=15,
        )
        self.assertEqual(strong.returncode, 0, strong.stdout + strong.stderr)
        self.assertIn("PARAMS_M=7000", strong.stdout)
        self.assertIn("SELECTED=JTQ4", strong.stdout)
        self.assertIn("[recommended]", strong.stderr)
        for bad in ("Q2_K", "Q4_K", "Q4_0", "Q8_0", "IQ4_NL"):
            self.assertNotIn(bad, strong.stdout + strong.stderr)

        # End-to-end interactive PTY prompt + live local JTQ mirror HTTP serve
        import os, pty, select, socket, time
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "tiny.gguf"
            mdir = Path(td) / "mirror"
            cache = Path(td) / "cache"
            _write_gguf_v3(
                src,
                [
                    ("blk.0.ffn_gate_inp.weight", (256, 8), GGML_TYPE_Q8_0, _make_q8_0_bytes(8, 256)),
                    ("blk.0.attn_q.weight", (256, 16), GGML_TYPE_F32, _make_f32_bytes(16 * 256)),
                ],
            )
            bld = subprocess.run(
                [
                    sys.executable, str(ROOT / "tools" / "jtq_mirror_publish.py"),
                    "build", "--in", str(src), "--out", str(mdir),
                    "--tiers", "JTQ2,JTQ4,JTQ8,JTQ16", "--threads", "1",
                ],
                capture_output=True, text=True, timeout=30,
            )
            self.assertEqual(bld.returncode, 0, bld.stdout + bld.stderr)
            with socket.socket() as s:
                s.bind(("127.0.0.1", 0))
                port = s.getsockname()[1]
            srv = subprocess.Popen(
                [
                    sys.executable, str(ROOT / "tools" / "jtq_mirror_publish.py"),
                    "serve", "--dir", str(mdir), "--host", "127.0.0.1", "--port", str(port), "--quiet",
                ],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            try:
                for _ in range(30):
                    try:
                        with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                            break
                    except OSError:
                        time.sleep(0.05)
                env = dict(os.environ)
                env["JYTRON_MODEL_DIR"] = str(cache)
                env["JYTRON_JTQ_MIRROR"] = f"http://127.0.0.1:{port}"
                master, slave = pty.openpty()
                proc = subprocess.Popen(
                    [JYTRON_BIN, "pull", "hf://example/repo/tiny-JTQ.gguf"],
                    stdin=slave, stdout=slave, stderr=slave, env=env, close_fds=True,
                )
                os.close(slave)
                out_buf = bytearray()
                sent = False
                deadline = time.time() + 20
                while time.time() < deadline:
                    r, _, _ = select.select([master], [], [], 0.1)
                    if r:
                        try:
                            chunk = os.read(master, 4096)
                        except OSError:
                            break
                        if not chunk:
                            break
                        out_buf += chunk
                        if not sent and b"Select JTQ tier" in out_buf:
                            os.write(master, b"JTQ2\n")
                            sent = True
                    elif proc.poll() is not None:
                        break
                os.close(master)
                rc = proc.wait(timeout=10)
                text = out_buf.decode("utf-8", errors="replace")
                self.assertEqual(rc, 0, text)
                self.assertTrue(sent, f"did not prompt user for JTQ tier:\n{text}")
                for t in ("JTQ2", "JTQ4", "JTQ8", "JTQ16", "[recommended]"):
                    self.assertIn(t, text)
                for bad in ("Q2_K", "Q4_K", "Q4_0", "Q8_0", "IQ4_NL"):
                    self.assertNotIn(bad, text)
                self.assertTrue((cache / "tiny.JTQ2.jtq.gguf").is_file())
            finally:
                srv.terminate()
                srv.wait(timeout=5)


    def test_jtq2_matvec_range_mmap_all_tiers_and_quiet_flag(self) -> None:
        """Regression test for Qwen2.5-7B lm_head chunking crash: jtq2_matvec_range_mmap across VQ2D/VQ4/IQ8/tANS."""
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "range_src.gguf"
            rows, cols = 13, 256
            w_bytes = struct.pack(
                f"<{rows * cols}f",
                *[((r * 257 + c * 17) % 29 - 14) * 0.05 for r in range(rows) for c in range(cols)],
            )
            _write_gguf_v3(src, [("output.weight", (cols, rows), 0, w_bytes)])
            for tier in ("JTQ2", "JTQ4", "JTQ8", "j2"):
                out_gguf = Path(td) / f"range_{tier}.gguf"
                r = subprocess.run(
                    [GGUF2JTQ2_BIN, str(src), str(out_gguf), "--preset", tier, "--threads", "1", "--quiet"],
                    capture_output=True, text=True, timeout=30,
                )
                self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
                # --quiet must suppress per-tensor spam and staging path leaks, and render box bar
                self.assertNotIn("[VQ2D", r.stdout + r.stderr)
                self.assertNotIn("[JTQ4", r.stdout + r.stderr)
                self.assertNotIn("[JTQ8", r.stdout + r.stderr)
                self.assertNotIn(str(src), r.stdout + r.stderr)
                self.assertIn("|", r.stdout + r.stderr)
                self.assertIn("100%", r.stdout + r.stderr)
                raw = out_gguf.read_bytes()
                pos = 24
                kl = struct.unpack_from("<Q", raw, pos)[0]; pos += 8 + kl + 4
                vl = struct.unpack_from("<Q", raw, pos)[0]; pos += 8 + vl
                nl = struct.unpack_from("<Q", raw, pos)[0]; pos += 8 + nl
                nd = struct.unpack_from("<I", raw, pos)[0]; pos += 4 + 8 * nd + 12
                data_start = (pos + 31) & ~31
                for first_row, count in ((0, rows), (4, 7), (3, 8)):
                    prog = Path(td) / f"rng_{tier}_{first_row}.jy"
                    prog.write_text(
                        f"""pack8 pbuf[512]
array mm[4]
f32 x[{cols}]
f32 full[{rows}]
f32 part[{count}]
fn main_rng()
  pl = argv(pbuf, 1)
  sz = file_mmap_open(pbuf, mm, pl)
  if sz < 0
    return 1
  end
  i = 0
  while i < {cols}
    x[i] = float((i % 13) - 6) * 0.1
    i = i + 1
  end
  rc0 = jtq2_matvec_mmap(full, mm, x, {data_start}, {rows}, {cols}, 1)
  if rc0 != {rows}
    return 2
  end
  rc1 = jtq2_matvec_range_mmap(part, mm, x, {data_start}, {first_row}, {count}, {cols}, 1)
  if rc1 != {count}
    return 3
  end
  i = 0
  while i < {count}
    print(full[{first_row} + i])
    print(part[i])
    i = i + 1
  end
  file_mmap_close(mm)
  return 0
end
m_rc = main_rng()
""",
                        encoding="utf-8",
                    )
                    vm = subprocess.run([JYTRON_BIN, str(prog), str(out_gguf)], capture_output=True, text=True, timeout=30)
                    self.assertEqual(vm.returncode, 0, f"{tier} first={first_row}: {vm.stdout}{vm.stderr}")
                    nums = [float(ln) for ln in vm.stdout.strip().splitlines()]
                    self.assertEqual(len(nums), 2 * count)
                    for k in range(count):
                        self.assertAlmostEqual(nums[2 * k], nums[2 * k + 1], places=4, msg=f"{tier} VM range mismatch")

                    elf = Path(td) / f"rng_{tier}_{first_row}.elf"
                    cc = subprocess.run([JYTRONC_BIN, str(prog), "-o", str(elf)], capture_output=True, text=True, timeout=30)
                    self.assertEqual(cc.returncode, 0, cc.stdout + cc.stderr)
                    emu = subprocess.run(
                        [sys.executable, str(ROOT / "tests" / "run_arm64_emu.py"), str(elf), str(out_gguf)],
                        capture_output=True, text=True, timeout=30,
                    )
                    self.assertEqual(emu.returncode, 0, f"{tier} ARM64 first={first_row}: {emu.stdout}{emu.stderr}")
                    enums = [float(ln) for ln in emu.stdout.strip().splitlines()]
                    self.assertEqual(len(enums), 2 * count)
                    for k in range(count):
                        self.assertAlmostEqual(enums[2 * k], enums[2 * k + 1], places=4, msg=f"{tier} ARM64 range mismatch")
                        self.assertAlmostEqual(nums[2 * k + 1], enums[2 * k + 1], places=4, msg=f"{tier} VM vs ARM64 mismatch")


if __name__ == "__main__":
    unittest.main()
