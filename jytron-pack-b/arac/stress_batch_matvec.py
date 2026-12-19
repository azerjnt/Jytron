#!/usr/bin/env python3
"""Timed deterministic stress test for VM batch-matvec semantics (not a speed benchmark)."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import platform
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "sonuc"


def make_vm(weights, x, scales, output_size):
    import jytron as J
    vm = J.VM()
    rows, cols, codes = weights
    packed = bytearray(J.pack_bytes(rows * cols))
    for i, code in enumerate(codes):
        packed[(i >> 5) * 16 + (i & 15)] |= code << (4 * ((i >> 4) & 1))
    vm.paks["w"] = (packed, rows * cols)
    vm.arrs["x"] = x
    vm.i8s.add("x")
    vm.arrs["sc"] = scales
    vm.arrs["y"] = [0] * output_size
    return vm


def run_one(rng):
    import jytron as J
    rows = rng.randint(1, 8)
    cols = 32 * rng.randint(1, 16)
    batch = rng.randint(1, 8)
    workers = rng.randint(1, 8)
    codes = [rng.randrange(15) for _ in range(rows * cols)]
    xs = [rng.randint(-128, 127) for _ in range(batch * cols)]
    scales = [rng.randint(-5, 5) for _ in range(cols // 32)]

    vm = make_vm((rows, cols, codes), xs, scales, batch * rows)
    vm.st = [rows, cols, batch, workers]
    vm.matvec4b(("w", "x", "sc", "y"))
    actual = vm.arrs["y"]

    table = J.TABLO
    expected = []
    for b in range(batch):
        for r in range(rows):
            acc = 0
            for block in range(cols // 32):
                start = r * cols + block * 32
                dot = sum(table[codes[start + i]] * xs[b * cols + block * 32 + i]
                          for i in range(32))
                acc += scales[block] * dot
            acc &= 0xFFFFFFFF
            if acc >= 0x80000000:
                acc -= 0x100000000
            expected.append(acc)
    if actual != expected:
        raise AssertionError((rows, cols, batch, workers, "independent reference", actual, expected))

    scalar = []
    for b in range(batch):
        one = make_vm((rows, cols, codes), xs[b * cols:(b + 1) * cols], scales, rows)
        one.st = [rows, cols, 1]
        one.matvec4(("w", "x", "sc", "y"))
        scalar.extend(one.arrs["y"])
    if actual != scalar:
        raise AssertionError((rows, cols, batch, workers, "scalar comparison", actual, scalar))
    return rows, cols, batch, workers, actual


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=300.0)
    ap.add_argument("--seed", type=int, default=4923964)
    args = ap.parse_args()
    if not 1 <= args.seconds <= 1800:
        raise SystemExit("--seconds must be between 1 and 1800")
    OUT.mkdir(exist_ok=True)
    rng = random.Random(args.seed)
    started_utc = datetime.now(timezone.utc)
    started = time.monotonic()
    deadline = started + args.seconds
    count = 0
    checksum = 0
    dims = {"rows": [10**9, 0], "cols": [10**9, 0], "batch": [10**9, 0], "workers": [10**9, 0]}
    while time.monotonic() < deadline:
        rows, cols, batch, workers, values = run_one(rng)
        for key, value in (("rows", rows), ("cols", cols), ("batch", batch), ("workers", workers)):
            dims[key][0] = min(dims[key][0], value)
            dims[key][1] = max(dims[key][1], value)
        for value in values:
            checksum = ((checksum * 0x1F123BB5) ^ (value & 0xFFFFFFFF)) & 0xFFFFFFFFFFFFFFFF
        count += 1
        if count % 1000 == 0:
            elapsed = time.monotonic() - started
            print(f"progress: {count} cases, {elapsed:.1f}s", flush=True)

    elapsed = time.monotonic() - started
    report = {
        "started_utc": started_utc.isoformat(),
        "finished_utc": datetime.now(timezone.utc).isoformat(),
        "duration_requested_seconds": args.seconds,
        "duration_actual_seconds": elapsed,
        "cases": count,
        "seed": args.seed,
        "dimensions_min_max": {k: v for k, v in dims.items()},
        "output_checksum_u64": checksum,
        "machine": platform.machine(),
        "python": sys.version.split()[0],
        "jytron_sha256": hashlib.sha256((ROOT / "jytron.py").read_bytes()).hexdigest(),
        "scope": "Python VM semantics only; each result checked against an independent integer reference and scalar matvec4; no native timing claim",
    }
    path = OUT / f"stress_batch_matvec_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}.json"
    path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))
    print(f"report: {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
