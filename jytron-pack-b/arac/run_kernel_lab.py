#!/usr/bin/env python3
import os,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/"arac"))
import lab
try:
    cpus=sorted(os.sched_getaffinity(0))
    if cpus: os.sched_setaffinity(0,{cpus[0]})
except (AttributeError,OSError): cpus=[]
if not cpus: cpus=["unavailable"]
print(f"microbenchmark affinity={cpus[0]}",flush=True)
def direct_run(name):
    t=time.perf_counter()
    p=subprocess.run([str(ROOT/name)],cwd=ROOT,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE)
    if p.returncode: raise RuntimeError(f"{name} exit {p.returncode}: {p.stderr[:1000]!r}")
    return time.perf_counter()-t
lab.run=direct_run
try:
    for name in ("KERNEL 4 blok (128 w)","KERNEL v2 (ldp yukleme)"):
        print("=== "+name+" ===",flush=True)
        lab.measure(name,lab.TESTS[name]())
finally:
    for name in ("lab_a","lab_b"):
        path=ROOT/name
        if path.exists(): path.unlink()
