"""Regression tests for package manifest path confinement."""
from __future__ import annotations

import hashlib
import subprocess
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
JY = ROOT / "native" / "jytron"
PKG = ROOT / "jytron" / "jytron-pkg"
PURE_PKG = ROOT / "selfhost" / "jytron" / "jytron_pkg.jy"


class PackagePathTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        subprocess.run(["make", "-C", str(ROOT / "native"), "jytron"], check=True)
        subprocess.run(["make", "-C", str(ROOT / "jytron"), "jytron-pkg"], check=True)

    def run_tool(self, tool: Path, cwd: Path, *args: str) -> subprocess.CompletedProcess[str]:
        command = [str(JY), str(tool)] if tool.suffix == ".jy" else [str(tool)]
        return subprocess.run(
            [*command, *args], cwd=cwd, capture_output=True, text=True, timeout=30
        )

    def test_add_rejects_absolute_and_parent_paths_but_accepts_relative(self) -> None:
        for tool in (PKG, PURE_PKG):
            with self.subTest(tool=tool.name), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                package = root / "package"
                package.mkdir()
                outside = root / "outside.ktp"
                outside.write_text("return 0\n", encoding="utf-8")
                module = package / "module.ktp"
                module.write_text("return 0\n", encoding="utf-8")

                initialized = self.run_tool(tool, package, "init")
                self.assertEqual(initialized.returncode, 0, initialized.stderr)

                for unsafe in (str(module.resolve()), "../outside.ktp"):
                    rejected = self.run_tool(tool, package, "add", unsafe)
                    output = rejected.stdout + rejected.stderr
                    self.assertEqual(
                        rejected.returncode,
                        3,
                        f"{tool.name} accepted {unsafe!r}: rc={rejected.returncode}, output={output!r}",
                    )
                    self.assertIn("refusing path", output)
                    self.assertNotIn(unsafe, (package / "jytron.lock").read_text(encoding="utf-8"))

                added = self.run_tool(tool, package, "add", "module.ktp")
                self.assertEqual(added.returncode, 0, added.stdout + added.stderr)
                verified = self.run_tool(tool, package, "verify")
                self.assertEqual(verified.returncode, 0, verified.stdout + verified.stderr)

    def test_verify_rejects_unsafe_locked_paths(self) -> None:
        for tool in (PKG, PURE_PKG):
            with self.subTest(tool=tool.name), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                package = root / "package"
                package.mkdir()
                module = package / "module.ktp"
                outside = root / "outside.ktp"
                module.write_text("return 0\n", encoding="utf-8")
                outside.write_text("return 0\n", encoding="utf-8")

                def digest(path: Path) -> str:
                    return hashlib.sha256(path.read_bytes()).hexdigest()

                entries = (
                    f"{module.resolve()} {digest(module)} none\n"
                    f"../outside.ktp {digest(outside)} none\n"
                )
                lock = package / "jytron.lock"
                lock.write_text(entries, encoding="utf-8")
                verified = self.run_tool(tool, package, "verify")
                output = verified.stdout + verified.stderr
                self.assertEqual(
                    verified.returncode,
                    7,
                    f"{tool.name} accepted unsafe lock entries: rc={verified.returncode}, output={output!r}",
                )
                self.assertEqual(output.count("FAIL unsafe path"), 2, output)
                self.assertNotIn("verify ok", output)


if __name__ == "__main__":
    unittest.main()
