#!/usr/bin/env python3
import subprocess, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
steps = [
    ("batch matvec regression", [sys.executable, "arac/test_batch_matvec.py"]),
    ("pack15 regression", [sys.executable, "arac/test_pack15.py"]),
    ("function semantics regression", [sys.executable, "arac/test_functions.py"]),
    ("test.sh syntax", ["bash", "-n", "arac/test.sh"]),
    ("native and VM suite", ["bash", "arac/test.sh", "--vm"]),
]
for name, argv in steps:
    print(f"=== {name} ===", flush=True)
    p = subprocess.run(argv, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    print(p.stdout[-12000:], end="" if p.stdout.endswith("\n") else "\n", flush=True)
    print(f"exit={p.returncode}", flush=True)
    if p.returncode:
        raise SystemExit(p.returncode)
