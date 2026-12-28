"""Focused native and pure-Jytron JTQ CLI/reporting regressions."""
from __future__ import annotations

import random
import struct
import subprocess
import tempfile
import unittest
from pathlib import Path

from tests.test_jtq2 import (
    GGML_TYPE_F32,
    GGML_TYPE_Q8_0,
    _make_random_block_tensor,
    _write_gguf_v3,
)

ROOT = Path(__file__).resolve().parent.parent
CONVERTER = ROOT / "native" / "jquant" / "gguf2jtq2"
JYTRON = ROOT / "native" / "jytron"
PURE_CONVERTER = ROOT / "selfhost" / "jquant" / "gguf2jtq2.jy"


class TestJtqPresetValidation(unittest.TestCase):
    def test_unknown_and_removed_presets_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory(prefix="jtq_preset_regression_") as td:
            work = Path(td)
            source = work / "input.gguf"
            raw = struct.pack("<256f", *([0.01] * 256))
            _write_gguf_v3(source, [], [("w.weight", (256, 1), GGML_TYPE_F32, raw)])
            for preset in ("definitely_not_a_preset", "Q2_K"):
                with self.subTest(preset=preset):
                    output = work / f"{preset}.gguf"
                    result = subprocess.run(
                        [str(CONVERTER), str(source), str(output), "--preset", preset, "--threads", "1"],
                        capture_output=True,
                        text=True,
                        timeout=60,
                    )
                    self.assertNotEqual(
                        result.returncode,
                        0,
                        f"invalid preset {preset!r} was accepted:\n{result.stdout}\n{result.stderr}",
                    )
                    self.assertIn("unsupported", (result.stdout + result.stderr).lower())
                    self.assertFalse(output.exists(), "invalid preset created an output file")

    def test_explicit_legacy_presets_remain_supported(self) -> None:
        presets = (
            "j1.5", "j1.7", "j2.5", "j3", "j3.5", "j4", "j5", "j6",
            "j8", "j16", "j2-tans", "JTQ4-tans", "JTQ8-tans", "JTQ16", "f16",
        )
        with tempfile.TemporaryDirectory(prefix="jtq_legacy_presets_") as td:
            work = Path(td)
            source = work / "input.gguf"
            raw = struct.pack("<256f", *([0.01] * 256))
            _write_gguf_v3(source, [], [("w.weight", (256, 1), GGML_TYPE_F32, raw)])
            for index, preset in enumerate(presets):
                with self.subTest(preset=preset):
                    output = work / f"{index}.gguf"
                    result = subprocess.run(
                        [str(CONVERTER), str(source), str(output), "--preset", preset, "--threads", "1", "--quiet"],
                        capture_output=True,
                        text=True,
                        timeout=60,
                    )
                    self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                    self.assertTrue(output.is_file())


class TestPureJtqConverter(unittest.TestCase):
    def test_pure_unknown_and_removed_presets_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory(prefix="jtq_pure_preset_regression_") as td:
            work = Path(td)
            source = work / "input.gguf"
            raw = struct.pack("<256f", *([0.01] * 256))
            _write_gguf_v3(source, [], [("w.weight", (256, 1), GGML_TYPE_F32, raw)])
            for preset in ("definitely_not_a_preset", "Q2_K"):
                with self.subTest(preset=preset):
                    output = work / f"{preset}.gguf"
                    result = subprocess.run(
                        [
                            str(JYTRON),
                            str(PURE_CONVERTER),
                            str(source),
                            str(output),
                            "--preset",
                            preset,
                            "--threads",
                            "1",
                        ],
                        capture_output=True,
                        text=True,
                        timeout=60,
                    )
                    self.assertNotEqual(
                        result.returncode,
                        0,
                        f"invalid preset {preset!r} was accepted:\n{result.stdout}\n{result.stderr}",
                    )
                    self.assertIn("unsupported", (result.stdout + result.stderr).lower())
                    self.assertFalse(output.exists(), "invalid preset created an output file")

    def test_report_and_output_match_native(self) -> None:
        with tempfile.TemporaryDirectory(prefix="jtq_pure_report_") as td:
            work = Path(td)
            source = work / "input.gguf"
            rng = random.Random(1234)
            tensors = [
                (
                    "a.weight",
                    (37, 2),
                    GGML_TYPE_F32,
                    struct.pack("<74f", *[rng.uniform(-1.0, 1.0) for _ in range(74)]),
                ),
                (
                    "b.weight",
                    (256, 3),
                    GGML_TYPE_F32,
                    _make_random_block_tensor(GGML_TYPE_F32, 3, 256, rng),
                ),
                (
                    "blk.0.ffn_gate_inp.weight",
                    (256, 2),
                    GGML_TYPE_Q8_0,
                    _make_random_block_tensor(GGML_TYPE_Q8_0, 2, 256, rng),
                ),
                (
                    "blk.0.attn_norm.weight",
                    (256,),
                    GGML_TYPE_F32,
                    _make_random_block_tensor(GGML_TYPE_F32, 1, 256, rng),
                ),
                (
                    "blk.0.ffn_gate_shexp.weight",
                    (256, 2),
                    GGML_TYPE_F32,
                    _make_random_block_tensor(GGML_TYPE_F32, 2, 256, rng),
                ),
            ]
            _write_gguf_v3(source, [], tensors)
            for preset in ("JTQ2K", "JTQ4K", "JTQ8K"):
                with self.subTest(preset=preset):
                    native_output = work / f"native_{preset}.gguf"
                    pure_output = work / f"pure_{preset}.gguf"
                    args = ["--preset", preset, "--threads", "1"]
                    native = subprocess.run(
                        [str(CONVERTER), str(source), str(native_output), *args],
                        capture_output=True,
                        text=True,
                        timeout=60,
                    )
                    pure = subprocess.run(
                        [
                            str(JYTRON),
                            str(PURE_CONVERTER),
                            str(source),
                            str(pure_output),
                            *args,
                        ],
                        capture_output=True,
                        text=True,
                        timeout=120,
                        cwd=ROOT,
                    )
                    self.assertEqual(native.returncode, 0, native.stdout + native.stderr)
                    self.assertEqual(pure.returncode, 0, pure.stdout + pure.stderr)
                    self.assertEqual(native_output.read_bytes(), pure_output.read_bytes())
                    self.assertEqual(
                        native.stdout.replace(str(native_output), str(pure_output)),
                        pure.stdout,
                    )

    def test_legacy_small_shared_router_and_default_report_parity(self) -> None:
        """Cover the legacy paths that differ from the v6 streaming path."""
        with tempfile.TemporaryDirectory(prefix="jtq_legacy_parity_") as td:
            work = Path(td)
            source = work / "input.gguf"
            rng = random.Random(991)
            _write_gguf_v3(
                source,
                [],
                [
                    (
                        "output.weight",
                        (37, 2),
                        GGML_TYPE_F32,
                        struct.pack("<74f", *[rng.uniform(-1.0, 1.0) for _ in range(74)]),
                    ),
                    (
                        "blk.0.ffn_gate_shexp.weight",
                        (256, 4),
                        GGML_TYPE_F32,
                        _make_random_block_tensor(GGML_TYPE_F32, 4, 256, rng),
                    ),
                    (
                        "blk.0.ffn_gate_inp.weight",
                        (256, 2),
                        GGML_TYPE_Q8_0,
                        _make_random_block_tensor(GGML_TYPE_Q8_0, 2, 256, rng),
                    ),
                    (
                        "blk.0.attn_norm.weight",
                        (256,),
                        GGML_TYPE_F32,
                        _make_random_block_tensor(GGML_TYPE_F32, 1, 256, rng),
                    ),
                ],
            )
            for preset in ("j2", "j2h", "j2+"):
                with self.subTest(preset=preset):
                    native_output = work / f"native_{preset}.gguf"
                    pure_output = work / f"pure_{preset}.gguf"
                    args = ["--preset", preset, "--threads", "1"]
                    native = subprocess.run(
                        [str(CONVERTER), str(source), str(native_output), *args],
                        capture_output=True,
                        text=True,
                        timeout=60,
                    )
                    pure = subprocess.run(
                        [str(JYTRON), str(PURE_CONVERTER), str(source), str(pure_output), *args],
                        capture_output=True,
                        text=True,
                        timeout=120,
                        cwd=ROOT,
                    )
                    self.assertEqual(native.returncode, 0, native.stdout + native.stderr)
                    self.assertEqual(pure.returncode, 0, pure.stdout + pure.stderr)
                    self.assertEqual(native_output.read_bytes(), pure_output.read_bytes())
                    self.assertEqual(
                        native.stdout.replace(str(native_output), str(pure_output)),
                        pure.stdout,
                    )

            # No explicit --threads: both frontends must report the same
            # online-CPU default, capped at eight, while producing identical
            # v6 bytes.  --no-sqnr keeps this reporting regression quick.
            native_output = work / "native_default.gguf"
            pure_output = work / "pure_default.gguf"
            args = ["--preset", "JTQ2K", "--no-sqnr"]
            native = subprocess.run(
                [str(CONVERTER), str(source), str(native_output), *args],
                capture_output=True,
                text=True,
                timeout=60,
            )
            pure = subprocess.run(
                [str(JYTRON), str(PURE_CONVERTER), str(source), str(pure_output), *args],
                capture_output=True,
                text=True,
                timeout=120,
                cwd=ROOT,
            )
            self.assertEqual(native.returncode, 0, native.stdout + native.stderr)
            self.assertEqual(pure.returncode, 0, pure.stdout + pure.stderr)
            self.assertEqual(native_output.read_bytes(), pure_output.read_bytes())
            self.assertEqual(
                native.stdout.replace(str(native_output), str(pure_output)),
                pure.stdout,
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
