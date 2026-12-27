"""Top-level return status parity for the native VM and ARM64 AOT compilers."""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
JY = ROOT / "native" / "jytron"
JYC = ROOT / "native" / "jytronc"
sys.path.insert(0, str(ROOT / "tests"))
import run_arm64_emu  # noqa: E402

STATUS_PROGRAM = """fn status()
  return 7
end
print(status())
return status()
print(\"unreachable\")
"""

ZERO_PROGRAM = """return 0
print(\"unreachable\")
"""


def run_emu(elf: Path, argv: list[str] | None = None, max_steps: int = 10_000_000):
    emu = run_arm64_emu.LinuxAArch64Emu(
        str(elf), argv=argv or [str(elf)], cwd=ROOT, max_steps=max_steps
    )
    rc = emu.run()
    return rc, bytes(emu.stdout).decode("utf-8", errors="replace")


class TopLevelReturnTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        subprocess.run(["make", "-C", str(ROOT / "native"), "jytron", "jytronc"], check=True)

    def test_native_source_and_c_aot_status(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            src = Path(d) / "status.jy"
            elf = Path(d) / "status.elf"
            src.write_text(STATUS_PROGRAM, encoding="utf-8")

            vm = subprocess.run([JY, src], capture_output=True, text=True)
            self.assertEqual(vm.returncode, 7, vm.stderr)
            self.assertEqual(vm.stdout, "7\n")

            compiled = subprocess.run([JYC, src, "-o", elf], capture_output=True, text=True)
            self.assertEqual(compiled.returncode, 0, compiled.stderr)
            rc, out = run_emu(elf)
            self.assertEqual(rc, 7)
            self.assertEqual(out, "7\n")

    def test_zero_status_and_test_runner_failure(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            zero = Path(d) / "zero.jy"
            zero_elf = Path(d) / "zero.elf"
            zero.write_text(ZERO_PROGRAM, encoding="utf-8")
            vm = subprocess.run([JY, zero], capture_output=True, text=True)
            self.assertEqual((vm.returncode, vm.stdout), (0, ""))
            compiled = subprocess.run([JYC, zero, "-o", zero_elf], capture_output=True, text=True)
            self.assertEqual(compiled.returncode, 0, compiled.stderr)
            self.assertEqual(run_emu(zero_elf), (0, ""))

            failing = Path(d) / "failing.jy"
            failing.write_text(STATUS_PROGRAM, encoding="utf-8")
            tested = subprocess.run([JY, "test", failing], capture_output=True, text=True)
            self.assertEqual(tested.returncode, 1)
            self.assertIn("jytron test: 0 passed, 1 failed", tested.stdout)
            self.assertNotIn("PASS", tested.stdout)

    def test_selfhost_aot_status_when_compiler_is_provided(self) -> None:
        compiler = os.environ.get("JYTRON_SELFHOST_COMPILER")
        if not compiler:
            self.skipTest("set JYTRON_SELFHOST_COMPILER to an ARM64 self-host compiler ELF")
        with tempfile.TemporaryDirectory() as d:
            src = Path(d) / "status.jy"
            elf = Path(d) / "status-self.elf"
            src.write_text(STATUS_PROGRAM, encoding="utf-8")
            compile_rc, compile_out = run_emu(
                Path(compiler),
                argv=[compiler, str(src), "-o", str(elf)],
                max_steps=200_000_000,
            )
            self.assertEqual(compile_rc, 0, compile_out)
            self.assertTrue(elf.is_file())
            self.assertEqual(run_emu(elf), (7, "7\n"))

    def test_selfhost_compiler_cli_error_status_when_compiler_is_provided(self) -> None:
        compiler = os.environ.get("JYTRON_SELFHOST_COMPILER")
        if not compiler:
            self.skipTest("set JYTRON_SELFHOST_COMPILER to an ARM64 self-host compiler ELF")
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            bad = root / "bad.jy"
            # Vector builtins are valid now; use a wrong arity to exercise the
            # compiler-error status without rejecting the vector surface.
            bad.write_text("v = [1, 2]\nprint(sum(v, v))\n", encoding="utf-8")
            bad_elf = root / "bad.elf"
            rc, out = run_emu(
                Path(compiler),
                argv=[compiler, str(bad), "-o", str(bad_elf)],
                max_steps=200_000_000,
            )
            self.assertNotEqual(rc, 0, out)
            self.assertFalse(bad_elf.exists(), "failed compilation emitted an ELF")

            for args in (["--bogus"], ["-o"], ["-o", str(root / "unused.elf")]):
                rc, out = run_emu(
                    Path(compiler), argv=[compiler, *args], max_steps=20_000_000
                )
                self.assertNotEqual(rc, 0, f"args={args}, output={out!r}")

            rc, out = run_emu(
                Path(compiler), argv=[compiler, "--version"], max_steps=20_000_000
            )
            self.assertEqual(rc, 0, out)


if __name__ == "__main__":
    unittest.main()
