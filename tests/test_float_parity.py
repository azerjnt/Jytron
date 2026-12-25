"""Binary64 formatting parity for VM, C AOT, and optional self-host AOT."""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tests"))
from run_arm64_emu import LinuxAArch64Emu  # noqa: E402

VM = ROOT / "native" / "jytron"
JYC = ROOT / "native" / "jytronc"

PROGRAM = """a = bits_f64(0x44B52D02C7E14AF6)
b = bits_f64(0x7FEFFFFFFFFFFFFF)
z = bits_f64(0x8000000000000000)
n = bits_f64(0xFFF8000000000000)
print(a)
print(b)
print(z)
print(n)
print(bits_f64(0x3EC4F8B588E368F1))
print(-bits_f64(0x3EC4F8B588E368F1))
print([a, n])
print(bits_f64(0x7FF0000000000000))
print(bits_f64(0xFFF0000000000000))
print(bits_f64(0x7FF8000000000000))
print(bits_f64(0x0000000000000001))
print(bits_f64(0x8000000000000001))
print(bits_f64(0x000FFFFFFFFFFFFF))
"""

MAX_DOUBLE = (
    "179769313486231570814527423731704356798070567525844996598917476803157260780028538760589558632766878171540458953514382464234321326889464182768467546703537516986049910576551282076245490090389328944075868508455133942304583236903222948165808559332123348274797826204144723168738177180919299881250404026184124858368.000000\n"
)
EXPECTED = (
    "99999999999999991611392.000000\n"
    + MAX_DOUBLE
    + "-0.000000\n"
    + "-nan\n"
    + "0.000003\n"
    + "-0.000003\n"
    + "[99999999999999991611392.000000, -nan]\n"
    + "inf\n"
    + "-inf\n"
    + "nan\n"
    + "0.000000\n"
    + "-0.000000\n"
    + "0.000000\n"
)


class DiagnosticEmu(LinuxAArch64Emu):
    """Capture fd 2 instead of letting the base emulator discard it."""

    def __init__(self, path: str, argv=None, cwd: str | None = None, max_steps: int = 20_000_000):
        self.stderr_buf = bytearray()
        super().__init__(path, argv=argv, cwd=cwd, max_steps=max_steps)

    def _syscall(self) -> bool:
        if self._gx(8) == 64 and self._gx(0) == 2:  # write(2, buf, count)
            data = self.mem.read_bytes(self._gx(1), self._gx(2))
            self.stderr_buf.extend(data)
            self._sx(0, len(data))
            return False
        return super()._syscall()


def run_process(path: Path, argv=None, cwd: Path | None = None, max_steps: int = 20_000_000):
    emu = DiagnosticEmu(str(path), argv=argv, cwd=str(cwd) if cwd else None, max_steps=max_steps)
    rc = emu.run()
    return (
        rc,
        bytes(emu.stdout).decode("utf-8", errors="replace"),
        bytes(emu.stderr_buf).decode("utf-8", errors="replace"),
    )


def run_c_aot(source: Path, elf: Path, cwd: Path):
    compiled = subprocess.run(
        [JYC, source, "-o", elf], cwd=cwd, capture_output=True, text=True
    )
    if compiled.returncode != 0:
        return compiled.returncode, compiled.returncode, compiled.stdout, compiled.stderr
    rc, out, err = run_process(elf, cwd=cwd)
    return 0, rc, out, err


def run_selfhost_aot(compiler: Path, source: Path, elf: Path, cwd: Path):
    compile_rc, compile_out, compile_err = run_process(
        compiler,
        argv=[str(compiler), str(source), "-o", str(elf)],
        cwd=cwd,
        max_steps=400_000_000,
    )
    if compile_rc != 0 or not elf.is_file():
        return compile_rc, compile_rc, compile_out, compile_err
    rc, out, err = run_process(elf, cwd=cwd)
    return 0, rc, out, err


class FloatParityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        subprocess.run(
            ["make", "-C", str(ROOT / "native"), "jytron", "jytronc"], check=True
        )

    def test_exact_binary64_formatting(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            cwd = Path(d)
            source = cwd / "float.jy"
            source.write_text(PROGRAM, encoding="utf-8")

            vm = subprocess.run(
                [VM, source], cwd=cwd, capture_output=True, text=True
            )
            self.assertEqual((vm.returncode, vm.stdout, vm.stderr), (0, EXPECTED, ""))

            c_compile_rc, c_rc, c_out, c_err = run_c_aot(
                source, cwd / "float-c.elf", cwd
            )
            self.assertEqual((c_compile_rc, c_rc, c_out, c_err), (0, 0, EXPECTED, ""))

            compiler = os.environ.get("JYTRON_SELFHOST_COMPILER")
            if compiler:
                s_compile_rc, s_rc, s_out, s_err = run_selfhost_aot(
                    Path(compiler), source, cwd / "float-self.elf", cwd
                )
                self.assertEqual(
                    (s_compile_rc, s_rc, s_out, s_err), (0, 0, EXPECTED, "")
                )


if __name__ == "__main__":
    unittest.main()
