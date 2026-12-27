#!/usr/bin/env python3
"""Independent correctness and VM/AOT parity tests for moe_core.jy.

The implementation under test is Jytron source.  This Python file is only a
reference calculator and test runner; it is not part of the MoE implementation.
"""
from __future__ import annotations

import math
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SRC = HERE / "moe_core.jy"
VM = ROOT / "jytron-pack-b" / "jytron.py"
JYC = ROOT / "jytron-pack-b" / "jyc2.py"
EMU = ROOT / "jytron-pack-b" / "arac" / "arm64_emu.py"

E, D, F, K = 8, 8, 16, 2


def f32(value: float) -> float:
    return struct.unpack("<f", struct.pack("<f", float(value)))[0]


def reference() -> tuple[list[int], bytes, bytes]:
    """Calculate the expected result independently, including f32 stores."""
    x = [f32(0.125 * i - 0.5) for i in range(D)]
    rw = [[f32(0.01 * (e + 1) - 0.002 * k) for k in range(D)] for e in range(E)]
    wg = [
        [[f32(0.001 * (i + 1) - 0.0005 * k + 0.0001 * e) for k in range(D)] for i in range(F)]
        for e in range(E)
    ]
    wu = [
        [[f32(-0.001 * (i + 1) + 0.0007 * k - 0.0002 * e) for k in range(D)] for i in range(F)]
        for e in range(E)
    ]
    wd = [
        [[f32(0.0008 * (k + 1) - 0.0003 * i + 0.0002 * e) for k in range(F)] for i in range(D)]
        for e in range(E)
    ]

    logits = []
    for e in range(E):
        value = 0.0
        for k in range(D):
            value = value + x[k] * rw[e][k]
        logits.append(f32(value))
    maximum = max(logits)
    exponentials = [math.exp(max(-88.0, min(88.0, value - maximum))) for value in logits]
    denominator = sum(exponentials)
    probabilities = [f32(value / denominator) for value in exponentials]

    used: set[int] = set()
    top: list[int] = []
    top_weights: list[float] = []
    for _ in range(K):
        best_i = None
        best_value = None
        for i, value in enumerate(probabilities):
            if i in used:
                continue
            if best_value is None or value > best_value:
                best_i, best_value = i, value
        used.add(best_i)
        top.append(best_i)
        top_weights.append(best_value)

    def silu(gate: float, up: float) -> float:
        bounded = max(-88.0, min(88.0, gate))
        return f32((gate / (1.0 + math.exp(-bounded))) * up)

    acc = [f32(0.0) for _ in range(D)]
    for j, expert in enumerate(top):
        gate: list[float] = []
        up: list[float] = []
        for i in range(F):
            g = 0.0
            u = 0.0
            for k in range(D):
                g = g + x[k] * wg[expert][i][k]
                u = u + x[k] * wu[expert][i][k]
            gate.append(f32(g))
            up.append(f32(u))
        gate = [silu(g, u) for g, u in zip(gate, up)]
        output: list[float] = []
        for i in range(D):
            value = 0.0
            for k in range(F):
                value = value + gate[k] * wd[expert][i][k]
            output.append(f32(value))
        weight = top_weights[j] / (top_weights[0] + top_weights[1])
        for i in range(D):
            acc[i] = f32(acc[i] + weight * output[i])

    # The dense baseline contains exactly the same weights, laid out as 128 rows.
    dense_gate_weights = [[wg[e][i][k] for k in range(D)] for e in range(E) for i in range(F)]
    dense_up_weights = [[wu[e][i][k] for k in range(D)] for e in range(E) for i in range(F)]
    dense_down_weights = [[wd[e][i][k] for e in range(E) for k in range(F)] for i in range(D)]
    dense_gate: list[float] = []
    dense_up: list[float] = []
    for i in range(E * F):
        g = 0.0
        u = 0.0
        for k in range(D):
            g = g + x[k] * dense_gate_weights[i][k]
            u = u + x[k] * dense_up_weights[i][k]
        dense_gate.append(f32(g))
        dense_up.append(f32(u))
    dense_gate = [silu(g, u) for g, u in zip(dense_gate, dense_up)]
    dense_output: list[float] = []
    for i in range(D):
        value = 0.0
        for k in range(E * F):
            value = value + dense_gate[k] * dense_down_weights[i][k]
        dense_output.append(f32(value))

    return top, struct.pack("<8f", *acc), struct.pack("<8f", *dense_output)


def run_vm(work: Path) -> str:
    result = subprocess.run(
        [sys.executable, str(VM), str(SRC)], cwd=work, capture_output=True, text=True
    )
    if result.returncode:
        raise AssertionError(f"VM failed: {result.stdout}\n{result.stderr}")
    return result.stdout


def run_aot(work: Path) -> None:
    shutil.copy(SRC, work / "moe_core.jy")
    compiled = subprocess.run(
        [sys.executable, str(JYC), str(work / "moe_core.jy")],
        cwd=ROOT, capture_output=True, text=True,
    )
    if compiled.returncode:
        raise AssertionError(f"AOT compile failed: {compiled.stdout}\n{compiled.stderr}")
    emulated = subprocess.run(
        [sys.executable, str(EMU), str(work / "moe_core"), str(work)],
        cwd=work, capture_output=True, text=True,
    )
    if emulated.returncode:
        raise AssertionError(f"AOT execution failed: {emulated.stdout}\n{emulated.stderr}")


class MoECoreTests(unittest.TestCase):
    def test_vm_matches_independent_reference(self) -> None:
        expected_top, expected_moe, expected_dense = reference()
        with tempfile.TemporaryDirectory(prefix="jytron_moe_vm_") as directory:
            work = Path(directory)
            stdout = run_vm(work)
            actual_top = [int(line) for line in stdout.splitlines()[:2]]
            self.assertEqual(actual_top, expected_top)
            self.assertEqual((work / "moe_out.bin").read_bytes(), expected_moe)
            self.assertEqual((work / "dense_out.bin").read_bytes(), expected_dense)

    def test_vm_aot_byte_parity(self) -> None:
        with tempfile.TemporaryDirectory(prefix="jytron_moe_aot_") as directory:
            work = Path(directory)
            run_vm(work)
            vm_moe = (work / "moe_out.bin").read_bytes()
            vm_dense = (work / "dense_out.bin").read_bytes()
            run_aot(work)
            self.assertEqual((work / "moe_out.bin").read_bytes(), vm_moe)
            self.assertEqual((work / "dense_out.bin").read_bytes(), vm_dense)


if __name__ == "__main__":
    unittest.main(verbosity=2)
