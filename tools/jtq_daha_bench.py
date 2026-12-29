#!/usr/bin/env python3
"""Benchmark lib/jtq_daha_kusursuz.jy (fast) against HEAD lib/jtq.jy (reference) via jtq_kusursuz_bench.py."""
import sys, importlib.util
from pathlib import Path
spec = importlib.util.spec_from_file_location('kb', '/home/user/Jytron/tools/jtq_kusursuz_bench.py')
kb = importlib.util.module_from_spec(spec); spec.loader.exec_module(kb)
kb.PRODUCTION_JTQ = Path('/home/user/Jytron/lib/jtq_daha_kusursuz.jy')
sys.argv = ['x', '--old-head', '--runs', sys.argv[1], '--output', '/tmp/daha/result.json'] + sys.argv[2:]
kb.main()
