#!/usr/bin/env python3
"""Round benchmark: CANDIDATE (fast) vs CHAMPION (reference), bit-exact check.

Usage: jtq_round_bench.py CANDIDATE.jy CHAMPION.jy RUNS OUT.json [kusursuz_bench args]
Built on tools/jtq_kusursuz_bench.py (same harness, same quality/timing protocol).
"""
import importlib.util, subprocess as sp, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('kb', HERE / 'jtq_kusursuz_bench.py')
kb = importlib.util.module_from_spec(spec); spec.loader.exec_module(kb)
cand, champ, runs, out = sys.argv[1:5]
kb.PRODUCTION_JTQ = Path(cand).resolve()
_champ_bytes = Path(champ).read_bytes()
_orig = sp.check_output
def _co(args, **kw):
    if list(args[:2]) == ['git', 'show'] and str(args[2]).startswith('HEAD:lib/jtq.jy'):
        return _champ_bytes
    return _orig(args, **kw)
kb.subprocess.check_output = _co
# Speed driver WITHOUT the mmap-disable override (ts_st[25]=0).  With mmap off,
# JTQ rows are re-read from disk per row and the benchmark measures I/O, not decode.
_orig_speed = kb._speed_driver
def _speed_mmap(runtime, model, tokens):
    return _orig_speed(runtime, model, tokens).replace("  ts_st[25] = 0\n", "", 1)
kb._speed_driver = _speed_mmap
sys.argv = ['x', '--old-head', '--runs', runs, '--output', out] + sys.argv[5:]
kb.main()
