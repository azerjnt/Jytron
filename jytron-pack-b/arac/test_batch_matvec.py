#!/usr/bin/env python3
"""Correctness and native-codegen checks for the batched Q4 matvec operation."""
from pathlib import Path
import platform
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "sonuc"
OUT.mkdir(exist_ok=True)


def run(argv, *, timeout=60):
    return subprocess.run(argv, cwd=ROOT, text=True, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, timeout=timeout, check=False)


def make_source(op, batch=3, workers=1, run_scalar=False):
    rows, cols = 2, 32
    lines = [
        f"pack w[{rows * cols}]",
        f"int8 xb[{batch * cols}]",
        *(f"int8 x{b}[{cols}]" for b in range(batch)),
        "array sc[2]",
        f"array yb[{batch * rows}]",
        *(f"array y{b}[{rows}]" for b in range(batch)),
    ]
    for i in range(rows * cols):
        code = (i * 7 + 3) % 15
        lines.append(f"w[{i}] = {code - 7}")
    for b in range(batch):
        for i in range(cols):
            value = (b * 11 + i * 7) % 31 - 15
            lines.append(f"xb[{b * cols + i}] = {value}")
            lines.append(f"x{b}[{i}] = {value}")
    lines += ["sc[0] = 3", "sc[1] = 5"]
    lines.append(f"{op}(w, xb, sc, yb, {rows}, {cols}, {batch}, {workers})")
    if op == "matvec4b" and run_scalar:
        # Also cover the documented default T=1 spelling.
        lines.append(f"{op}(w, xb, sc, yb, {rows}, {cols}, {batch})")
        for b in range(batch):
            lines.append(f"matvec4(w, x{b}, sc, y{b}, {rows}, {cols})")
        lines.extend(f"print(yb[{i}])" for i in range(batch * rows))
        for b in range(batch):
            lines.extend(f"print(y{b}[{i}])" for i in range(rows))
    return "\n".join(lines) + "\n"


def check_elf(op, src):
    compiled = run([sys.executable, "jyc2.py", src.relative_to(ROOT).as_posix()])
    exe = src.with_suffix("")
    if compiled.returncode or not exe.is_file():
        raise AssertionError(f"{op}: native code generation failed: {compiled.stdout[-2500:]}")
    image = exe.read_bytes()
    if image[:4] != b"\x7fELF" or int.from_bytes(image[18:20], "little") != 183:
        raise AssertionError(f"{op}: output is not an AArch64 ELF")
    print(f"PASS {op}: AArch64 ELF generated ({len(image)} bytes)")
    return exe


def check_invalid_shapes(tmp):
    cases = (
        ("zero_batch", 64, 4, "matvec4b(w, x, sc, y, 2, 32, 0)"),
        ("short_input", 32, 4, "matvec4b(w, x, sc, y, 2, 32, 2)"),
        ("short_output", 64, 3, "matvec4b(w, x, sc, y, 2, 32, 2)"),
        ("bad_worker_count", 64, 4, "matvec4b(w, x, sc, y, 2, 32, 2, 9)"),
    )
    for label, xsize, ysize, call in cases:
        src = tmp / f"{label}.jy"
        src.write_text("\n".join(("pack w[64]", f"int8 x[{xsize}]", "array sc[1]",
                                    f"array y[{ysize}]", call)) + "\n", encoding="utf-8")
        vm = run([sys.executable, "jytron.py", src.relative_to(ROOT).as_posix()])
        if vm.returncode == 0 or "matvec4b: sinir disi" not in vm.stdout:
            raise AssertionError(f"{label}: invalid dimensions accepted: {vm.returncode}, {vm.stdout!r}")
    print("PASS matvec4b: zero batch, short X/Y, and invalid T rejected by VM")


def check_vm_reference(batch, output):
    rows, cols = 2, 32
    lines = output.splitlines()
    count = batch * rows
    if len(lines) != 2 * count or lines[:count] != lines[count:]:
        raise AssertionError(f"batch/scalar results differ for B={batch}: {output!r}")
    table = (-127, -98, -76, -58, -41, -26, -13, 0, 13, 26, 41, 58, 76, 98, 127)
    expected = []
    for b in range(batch):
        for r in range(rows):
            dot = sum(table[((r * cols + k) * 7 + 3) % 15] * ((b * 11 + k * 7) % 31 - 15)
                      for k in range(cols))
            expected.append(dot * 3)
    if [int(value) for value in lines[:count]] != expected:
        raise AssertionError(f"B={batch}: VM differs from independent reference: {lines[:count]} != {expected}")


def main():
    native_host = platform.machine().lower() in ("aarch64", "arm64")
    with tempfile.TemporaryDirectory(prefix="_arena_batch_mv_", dir=OUT) as td:
        tmp = Path(td)
        for batch, workers in ((1, 1), (2, 2), (4, 4), (8, 8)):
            src = tmp / f"matvec4b_B{batch}.jy"
            src.write_text(make_source("matvec4b", batch, workers, run_scalar=True), encoding="utf-8")
            exe = check_elf(f"matvec4b B={batch}, T={workers}", src)
            vm = run([sys.executable, "jytron.py", src.relative_to(ROOT).as_posix()])
            if vm.returncode:
                raise AssertionError(f"B={batch}: VM failed: {vm.stdout[-2500:]}")
            check_vm_reference(batch, vm.stdout)
            print(f"PASS matvec4b: batch/scalar/independent parity for B={batch}")
            if native_host:
                native = run([str(exe)])
                if native.returncode or native.stdout != vm.stdout:
                    raise AssertionError(f"B={batch}: native mismatch: {native.returncode}, {native.stdout!r}")
                print(f"PASS matvec4b: native/VM parity for B={batch}")

        # Ensure both floating scale layouts lower to valid AArch64 code.
        for op in ("matvec4bf", "matvec4bs"):
            src = tmp / f"{op}.jy"
            src.write_text(make_source(op, batch=3, workers=2), encoding="utf-8")
            check_elf(op, src)
        check_invalid_shapes(tmp)
        if not native_host:
            print("SKIP native execution: host is not AArch64; ELF code generation was checked")


if __name__ == "__main__":
    main()
