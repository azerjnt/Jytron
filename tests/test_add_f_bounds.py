"""Regression tests for runtime length checks in elementwise transformer ops."""
from __future__ import annotations

import subprocess
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
JY = ROOT / "native" / "jytron"


class AddFBoundsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not JY.is_file():
            subprocess.run(["make", "-C", str(ROOT / "native"), "jytron"], check=True)

    def run_program(self, op: str, n: int) -> subprocess.CompletedProcess[str]:
        code = f"""
f32 a[4]
f32 b[4]
a[0] = 1.5
b[0] = 2.25
{op}(a, b, {n})
print(a[0])
"""
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "add_f_bounds.jy"
            source.write_text(code, encoding="utf-8")
            return subprocess.run(
                [str(JY), str(source)],
                cwd=directory,
                capture_output=True,
                text=True,
                timeout=10,
            )

    def test_elementwise_ops_check_both_buffer_lengths(self) -> None:
        for op in ("add_f", "silu_mul", "softmax"):
            with self.subTest(op=op):
                invalid = self.run_program(op, 5)
                self.assertEqual(
                    invalid.returncode,
                    2,
                    f"{op} accepted n=5 for two length-4 buffers; stderr={invalid.stderr!r}",
                )
                self.assertIn(f"{op}: out of bounds", invalid.stderr)

        valid = self.run_program("add_f", 4)
        self.assertEqual(valid.returncode, 0, valid.stderr)
        self.assertEqual(valid.stdout, "3.750000\n")


if __name__ == "__main__":
    unittest.main()
