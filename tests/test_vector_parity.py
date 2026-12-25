"""Vector semantics and failure-status parity for VM, C AOT, and self-host AOT."""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VM = ROOT / "native" / "jytron"
JYC = ROOT / "native" / "jytronc"
sys.path.insert(0, str(ROOT / "tests"))
from run_arm64_emu import LinuxAArch64Emu  # noqa: E402


NORMAL_PROGRAM = """fn make_vec(x)
  v = [x, x + 1]
  return v * 2
end
v = make_vec(3)
print(v)
print(sum(v))
print(dot(v, [1, 2]))
print(len(v))
print(2 + v)
print(v % 2)
print(v << 1)
print(v & 3)
if v
  print(1)
else
  print(0)
end
if []
  print(1)
else
  print(0)
end
"""

NORMAL_OUTPUT = """[6, 8]
14
22
2
[8, 10]
[0, 0]
[12, 16]
[2, 0]
1
0
"""

NONFINITE_PROGRAM = """n = bits_f64(0x7FF8000000000000)
i = bits_f64(0x7FF0000000000000)
ni = bits_f64(0xFFF0000000000000)
print(n)
print(i)
print(ni)
print([n, i, ni])
"""
NONFINITE_OUTPUT = "nan\ninf\n-inf\n[nan, inf, -inf]\n"

# These failures happen in generated code, after successful compilation.
RUNTIME_FAILURES = {
    "wrong_builtin_type": (
        "print(sum(1))\n",
        "built-in 'sum' is unsupported or called with wrong argument count (1)\n",
    ),
    "length_mismatch": ("print([1, 2] + [3])\n", "vector length mismatch\n"),
    "division_by_zero": ("print([4, 8] / 0)\n", "division by zero\n"),
    "vector_conversion": ("print(int([1, 2]))\n", "expected numeric value\n"),
    "vector_comparison": (
        "print([1, 2] == [1, 2])\n",
        "expected numeric value\n",
    ),
    "vector_index": ("v = [1, 2]\nprint(v[0])\n", "not an array: v\n"),
    "nested_sum": ("v = [[1], [2]]\nprint(sum(v))\n", "sum: expected numeric vector\n"),
    "nested_dot": ("v = [[1], [2]]\nprint(dot(v, v))\n", "expected numeric value\n"),
}

# These are rejected by the compiler itself and must not leave an ELF behind.
COMPILE_FAILURES = {
    "wrong_sum_arity": "v = [1, 2]\nprint(sum(v, v))\n",
    "wrong_dot_arity": "v = [1, 2]\nprint(dot(v))\n",
    "wrong_len_arity": "v = [1, 2]\nprint(len(v, v))\n",
    "wrong_int_arity": "print(int(1, 2))\n",
    "bad_syntax": "print([1, 2)\n",
}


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


def selfhost_compiler() -> Path | None:
    value = os.environ.get("JYTRON_SELFHOST_COMPILER")
    return Path(value) if value else None


class VectorParityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        subprocess.run(["make", "-C", str(ROOT / "native"), "jytron", "jytronc"], check=True)

    def assert_success_parity(self, source: Path, expected: str, cwd: Path) -> None:
        vm = subprocess.run([VM, source], cwd=cwd, capture_output=True, text=True)
        self.assertEqual((vm.returncode, vm.stdout, vm.stderr), (0, expected, ""), vm.stderr)

        c_compile_rc, c_rc, c_out, c_err = run_c_aot(source, cwd / "program-c.elf", cwd)
        self.assertEqual((c_compile_rc, c_rc, c_out, c_err), (0, 0, expected, ""))

        compiler = selfhost_compiler()
        if compiler:
            s_compile_rc, s_rc, s_out, s_err = run_selfhost_aot(
                compiler, source, cwd / "program-self.elf", cwd
            )
            self.assertEqual((s_compile_rc, s_rc, s_out, s_err), (0, 0, expected, ""))

    def test_normal_vector_program_matches_all_backends(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            cwd = Path(d)
            source = cwd / "normal.jy"
            source.write_text(NORMAL_PROGRAM, encoding="utf-8")
            self.assert_success_parity(source, NORMAL_OUTPUT, cwd)

    def test_nonfinite_vector_output_matches_all_backends(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            cwd = Path(d)
            source = cwd / "nonfinite.jy"
            source.write_text(NONFINITE_PROGRAM, encoding="utf-8")
            self.assert_success_parity(source, NONFINITE_OUTPUT, cwd)

    def test_runtime_diagnostics_and_status_match_all_backends(self) -> None:
        compiler = selfhost_compiler()
        for name, (code, diagnostic) in RUNTIME_FAILURES.items():
            with self.subTest(case=name), tempfile.TemporaryDirectory() as d:
                cwd = Path(d)
                source = cwd / "failure.jy"
                source.write_text(code, encoding="utf-8")
                vm = subprocess.run([VM, source], cwd=cwd, capture_output=True, text=True)
                self.assertEqual((vm.returncode, vm.stdout, vm.stderr), (2, "", diagnostic), name)

                c_compile_rc, c_rc, c_out, c_err = run_c_aot(source, cwd / "failure-c.elf", cwd)
                self.assertEqual((c_compile_rc, c_rc, c_out, c_err), (0, 2, "", diagnostic), name)

                if compiler:
                    s_compile_rc, s_rc, s_out, s_err = run_selfhost_aot(
                        compiler, source, cwd / "failure-self.elf", cwd
                    )
                    self.assertEqual((s_compile_rc, s_rc, s_out, s_err), (0, 2, "", diagnostic), name)

    def test_compile_failures_have_nonzero_status_and_no_elf(self) -> None:
        compiler = selfhost_compiler()
        for name, code in COMPILE_FAILURES.items():
            with self.subTest(case=name), tempfile.TemporaryDirectory() as d:
                cwd = Path(d)
                source = cwd / "invalid.jy"
                source.write_text(code, encoding="utf-8")
                vm = subprocess.run([VM, source], cwd=cwd, capture_output=True, text=True)
                self.assertNotEqual(vm.returncode, 0, name)

                c_elf = cwd / "invalid-c.elf"
                c_compile_rc, _, _, c_err = run_c_aot(source, c_elf, cwd)
                self.assertNotEqual(c_compile_rc, 0, name)
                self.assertTrue(c_err, name)
                self.assertFalse(c_elf.exists(), name)

                if compiler:
                    s_elf = cwd / "invalid-self.elf"
                    s_compile_rc, _, s_out, s_err = run_selfhost_aot(
                        compiler, source, s_elf, cwd
                    )
                    self.assertNotEqual(s_compile_rc, 0, name)
                    self.assertTrue(s_out or s_err, name)
                    self.assertFalse(s_elf.exists(), name)


if __name__ == "__main__":
    unittest.main()
