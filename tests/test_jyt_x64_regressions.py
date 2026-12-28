"""Cross-backend regressions for x86-64 JYT sdot_i8 and int64 division."""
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
JYT = ROOT / "native" / "jytron-jyt"
sys.path.insert(0, str(ROOT / "tests"))
import run_arm64_emu  # noqa: E402


SDOT_SOURCE = """a: bytes[80]
b: bytes[80]
0..80 | i ->
  (i, 1) -> a
  (i, 2) -> b
sdot_i8(a, b, 80) -> ekran
0..80 | j ->
  (j, j - 40) -> a
sdot_i8(a, b, 80) -> ekran
"""

DIVISION_SOURCE = """state a: i64 = -9223372036854775807
state minimum: i64 = a - 1
state minus_one: i64 = -1
minimum -> ekran
(minimum / minus_one) -> ekran
(minimum % minus_one) -> ekran
"""

LEGACY_DIVISION_SOURCE = """a = -9223372036854775807 - 1
b = 0 - 1
print(a)
print(a / b)
print(a % b)
"""


class JytX64RegressionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        subprocess.run(["make", "-C", str(ROOT / "native"), "-j4"], check=True)

    def compile_jyt(self, source: Path, elf: Path, target: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [str(JYT), str(source), "-o", str(elf), "--target", target, "--no-fold"],
            capture_output=True,
            text=True,
            timeout=30,
        )

    def run_jyt(self, elf: Path, target: str) -> tuple[int, str, str]:
        if target == "arm64":
            emu = run_arm64_emu.LinuxAArch64Emu(
                str(elf), argv=[str(elf)], cwd=elf.parent, max_steps=2_000_000
            )
            rc = emu.run()
            return rc, bytes(emu.stdout).decode("utf-8", errors="replace"), ""
        os.chmod(elf, 0o755)
        result = subprocess.run([str(elf)], capture_output=True, text=True, timeout=10)
        return result.returncode, result.stdout, result.stderr

    def test_sdot_i8_matches_signed_reference_on_arm64_and_x64(self) -> None:
        for target in ("arm64", "x86_64"):
            with self.subTest(target=target), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                source = root / "sdot.jyt"
                elf = root / "sdot.elf"
                source.write_text(SDOT_SOURCE, encoding="utf-8")
                compiled = self.compile_jyt(source, elf, target)
                self.assertEqual(compiled.returncode, 0, compiled.stderr)
                rc, stdout, stderr = self.run_jyt(elf, target)
                self.assertEqual((rc, stdout, stderr), (0, "160\n-80\n", ""))

    def test_int64_min_division_and_remainder_match_across_backends(self) -> None:
        expected = "-9223372036854775808\n-9223372036854775808\n0\n"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            legacy = root / "division.jy"
            legacy.write_text(LEGACY_DIVISION_SOURCE, encoding="utf-8")
            vm = subprocess.run([str(JY), str(legacy)], capture_output=True, text=True, timeout=10)
            self.assertEqual((vm.returncode, vm.stdout), (0, expected), vm.stderr)

            legacy_elf = root / "legacy.elf"
            compiled = subprocess.run(
                [str(JYC), str(legacy), "-o", str(legacy_elf)],
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(compiled.returncode, 0, compiled.stderr)
            emu = run_arm64_emu.LinuxAArch64Emu(
                str(legacy_elf), argv=[str(legacy_elf)], cwd=root, max_steps=2_000_000
            )
            self.assertEqual(emu.run(), 0)
            self.assertEqual(bytes(emu.stdout).decode(), expected)

        for target in ("arm64", "x86_64"):
            with self.subTest(target=target), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                source = root / "division.jyt"
                elf = root / "division.elf"
                source.write_text(DIVISION_SOURCE, encoding="utf-8")
                compiled = self.compile_jyt(source, elf, target)
                self.assertEqual(compiled.returncode, 0, compiled.stderr)
                rc, stdout, stderr = self.run_jyt(elf, target)
                self.assertEqual((rc, stdout, stderr), (0, expected, ""))


if __name__ == "__main__":
    unittest.main()
