"""--selfhost opt-in route to the pure-Jytron v3 compiler.

Default .ktp/.jyt compilation must keep using the C jytron-jyt, and the
selfhost route must produce the same bytes as running the selfhost script
directly under the jytron VM.
"""
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
JYTRONC = ROOT / "native" / "jytronc"
JYTRON = ROOT / "native" / "jytron"
SELFHOST = ROOT / "selfhost" / "jytron" / "jytron_jyt.jy"
EXAMPLE = ROOT / "jytron" / "examples" / "fact.ktp"


class TestSelfhostOptIn(unittest.TestCase):
    def test_selfhost_route_matches_direct_script(self):
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            via_flag = Path(td) / "flag.elf"
            direct = Path(td) / "direct.elf"
            r1 = subprocess.run([str(JYTRONC), "--selfhost", str(EXAMPLE), "-o", str(via_flag)],
                                capture_output=True, text=True, timeout=300, cwd="/")
            self.assertEqual(r1.returncode, 0, r1.stdout + r1.stderr)
            r2 = subprocess.run([str(JYTRON), str(SELFHOST), str(EXAMPLE), "-o", str(direct)],
                                capture_output=True, text=True, timeout=300, cwd=ROOT)
            self.assertEqual(r2.returncode, 0, r2.stdout + r2.stderr)
            self.assertEqual(via_flag.read_bytes(), direct.read_bytes())

    def test_default_route_still_uses_c_compiler(self):
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            dflt = Path(td) / "d.elf"
            cdirect = Path(td) / "c.elf"
            r1 = subprocess.run([str(JYTRONC), str(EXAMPLE), "-o", str(dflt)],
                                capture_output=True, text=True, timeout=300, cwd=ROOT)
            self.assertEqual(r1.returncode, 0, r1.stdout + r1.stderr)
            r2 = subprocess.run([str(ROOT / "native" / "jytron-jyt"), str(EXAMPLE), "-o", str(cdirect)],
                                capture_output=True, text=True, timeout=300, cwd=ROOT)
            self.assertEqual(r2.returncode, 0, r2.stdout + r2.stderr)
            self.assertEqual(dflt.read_bytes(), cdirect.read_bytes())


if __name__ == "__main__":
    unittest.main()
