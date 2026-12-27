#!/usr/bin/env python3
"""CLI confirmation and VM/AOT tests for the pure-Jytron JTQ1 converter."""
from __future__ import annotations

import struct
import subprocess
import tempfile
import unittest
from pathlib import Path

from tests.run_arm64_emu import LinuxAArch64Emu
from tests.test_jtq2 import _write_gguf_v3

ROOT = Path(__file__).resolve().parent.parent
JY = str(ROOT / "native" / "jytron")
CONVERTER = ROOT / "selfhost/jquant/jtq_convert.jy"


class JTQ1ConverterPolicyTests(unittest.TestCase):
    def test_usage_and_typed_confirmation_vm_and_aot(self) -> None:
        usage = subprocess.run([JY, str(CONVERTER)], capture_output=True, text=True, timeout=60)
        self.assertNotEqual(usage.returncode, 0)
        self.assertIn("--jtq NAME", usage.stdout)
        self.assertIn("--quant-embd", usage.stdout)
        self.assertIn("--threads N", usage.stdout)
        help_result = subprocess.run([JY, str(CONVERTER), "--help"], capture_output=True, text=True, timeout=60)
        self.assertEqual(help_result.returncode, 0, help_result.stdout + help_result.stderr)
        self.assertIn("usage: jtq_convert", help_result.stdout)

        with tempfile.TemporaryDirectory(prefix="jtq1_policy_") as td:
            work = Path(td)
            source = work / "input.gguf"
            raw = struct.pack("<256f", *[((i % 17) - 8) * 0.03125 for i in range(256)])
            _write_gguf_v3(source, [], [("w.weight", (256, 1), 0, raw)])

            def convert(name: str, extra: list[str], answer: str | None = None) -> tuple[subprocess.CompletedProcess[str], Path]:
                output = work / name
                command = [JY, str(CONVERTER), str(source), str(output), "--preset", "auto", "--no-sqnr", *extra]
                result = subprocess.run(command, input=answer, capture_output=True, text=True, timeout=300)
                return result, output

            declined, declined_output = convert("declined.gguf", [], "yellow\n")
            self.assertNotEqual(declined.returncode, 0, declined.stdout + declined.stderr)
            self.assertFalse(declined_output.exists())

            for answer, name in (("y\n", "lower.gguf"), ("Y\n", "upper.gguf"), ("JTQ2\n", "typed.gguf")):
                result, output = convert(name, [], answer)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertTrue(output.is_file())

            vm_result, vm_output = convert("vm.gguf", ["--yes"])
            self.assertEqual(vm_result.returncode, 0, vm_result.stdout + vm_result.stderr)
            elf = work / "converter.elf"
            built = subprocess.run([JY, "build", str(CONVERTER), "-o", str(elf)], capture_output=True, text=True, timeout=300)
            self.assertEqual(built.returncode, 0, built.stdout + built.stderr)
            aot_output = work / "aot.gguf"
            emu = LinuxAArch64Emu(
                str(elf),
                argv=[str(elf), str(source), str(aot_output), "--preset", "auto", "--no-sqnr", "--yes"],
                max_steps=200_000_000,
            )
            self.assertEqual(emu.run(), 0, emu.stdout.decode(errors="replace"))
            self.assertTrue(aot_output.is_file())
            self.assertEqual(vm_output.read_bytes(), aot_output.read_bytes())


if __name__ == "__main__":
    unittest.main(verbosity=2)
