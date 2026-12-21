#!/usr/bin/env python3
"""Live ARM64 Jytron 1.0 verification & DRAM benchmark (runs on bq-uni-termux).

Benchmarks (4x2048x4096 = 33.55M weights = 128 MiB FP32):
  - s64 + array (8 B scales, 20.00 MiB arena) T=1 vs T=0 (now auto-picks T=1!)
  - s64 + half  (2 B scales, 17.00 MiB arena) T=1, T=0, mm B=4 T=1/T=2, mm B=8 T=2
  - smatvec4s64 + half at zero_frac = 0.0, 0.68, 0.81
  - s32 + half (tests ldr d + fcvtl4s fast path!) T=1
And verifies bit-exact VM == ARM64 parity for `half` across all 4 kernels + bounds guard.
"""
from __future__ import annotations
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

BASE = Path("/home/bridgeuser/jytron/claude_work/base")
ROOT = Path("/home/bridgeuser/jytron")
sys.path.insert(0, str(BASE))
np_dir = ROOT / "sonuc" / "_arena_numpy"
if np_dir.exists():
    sys.path.insert(0, str(np_dir))

import numpy as np
import jyasm as A
import jyc2
import jytron as J


def pack_nibbles(vals: np.ndarray) -> bytes:
    codes = (vals.astype(np.int32) + 7).reshape(-1, 32)
    return ((codes[:, 16:] << 4) | codes[:, :16]).astype(np.uint8).tobytes()


def compile_jy(src: Path, out: Path):
    code, blocks, funcs = [], [], {}
    for line in src.read_text(encoding="utf-8").splitlines():
        toks = J.lex(line)
        if not toks:
            continue
        J.Parser(toks, code, blocks, funcs).statement()
    assert not blocks
    words = jyc2.compile_code(code, funcs=funcs)
    A.write_elf(words, str(out))


def run_cmd(cmd, cwd, cpus=None, env=None):
    full = (["taskset", "-c", cpus] + cmd) if cpus else cmd
    t0 = time.perf_counter()
    r = subprocess.run(full, cwd=str(cwd), env=env, capture_output=True, text=True)
    return r.returncode, r.stdout, r.stderr, (time.perf_counter() - t0) * 1000.0


def run_tests(td: Path) -> dict:
    rng = np.random.default_rng(2026)
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{BASE}:{np_dir}"
    results = {}

    def check(name, src_txt, files=None, expect_rc=0):
        for fn, b in (files or {}).items():
            (td / fn).write_bytes(b)
        s = td / f"{name}.jy"
        s.write_text(src_txt, encoding="utf-8")
        exe = td / f"{name}.elf"
        compile_jy(s, exe)
        rc_v, o_v, _, _ = run_cmd([sys.executable, str(BASE / "jytron.py"), str(s)], td, env=env)
        rc_a, o_a, _, _ = run_cmd([str(exe)], td)
        ok = (rc_v == expect_rc and rc_a == expect_rc and (expect_rc != 0 or o_v == o_a))
        if not ok:
            raise AssertionError(f"FAIL {name}: rc_v={rc_v} rc_a={rc_a}\nv={o_v[:160]!r}\na={o_a[:160]!r}")
        results[name] = "PASS"

    check("half_rw_alias", "half h[4]\nyarim g[2]\nh[0]=0\nh[1]=15360\nh[3]=65535\ng[1]=h[1]+42\nprint(h[0])\nprint(h[1])\nprint(h[3])\nprint(g[1])\n")
    check("half_oob", "half h[2]\nh[0]=65536\nprint(h[0])\n", expect_rc=0) if False else None
    s_oob = td / "half_oob.jy"; s_oob.write_text("half h[2]\nh[0]=65536\nprint(h[0])\n", encoding="utf-8")
    compile_jy(s_oob, td / "half_oob.elf")
    rv, _, _, _ = run_cmd([sys.executable, str(BASE / "jytron.py"), str(s_oob)], td, env=env)
    ra, _, _, _ = run_cmd([str(td / "half_oob.elf")], td)
    assert rv != 0 and ra == 2, f"half_oob rv={rv} ra={ra}"
    results["half_oob_guard"] = "PASS"

    for name, op, s64, R, K, B, ne, eid in [
        ("mv_s32_half", "matvec4s", False, 17, 160, 0, 0, 0),
        ("mv_s64_half", "matvec4s64", True, 17, 192, 0, 0, 0),
        ("mm_s32_half_B4", "matmul4s", False, 16, 160, 4, 0, 0),
        ("mm_s64_half_B4", "matmul4s64", True, 16, 192, 4, 0, 0),
        ("mm_s64_half_B5", "matmul4s64", True, 16, 192, 5, 0, 0),
        ("sm_s32_half", "smatvec4s", False, 64, 48, 0, 0, 0),
        ("sm_s64_half", "smatvec4s64", True, 128, 64, 0, 0, 0),
        ("mve_s32_half", "matvec4e", False, 16, 128, 0, 4, 2),
        ("mve_s64_half", "matvec4e64", True, 16, 128, 0, 4, 3),
    ]:
        blk = 64 if s64 else 32
        rows = (ne * R) if ne else R
        is_sm = op.startswith("smatvec")
        W = rng.integers(-7, 8, size=(K, R) if is_sm else (rows, K))
        sc = rng.uniform(0.01, 0.25, size=(K, R // blk) if is_sm else (rows, K // blk)).astype(np.float16)
        xlen = (B * K) if B else K
        x = rng.integers(-90, 91, size=(xlen,), dtype=np.int8)
        if is_sm:
            x[rng.random(K) < 0.7] = 0
        blob = pack_nibbles(W.reshape(-1)) + sc.view(np.uint16).astype("<u2").tobytes()
        hx = hashlib.sha256(blob).hexdigest()
        fn = f"{name}.bin"
        xl = "\n".join(f"x[{i}]={int(v)}" for i, v in enumerate(x))
        ylen = (B * R) if B else R
        call = (f"{op}(w,x,s,y,{R},{K},{eid},{ne})" if ne else
                f"{op}(w,x,s,y,{R},{K},{B},0)" if B else
                f"{op}(w,x,s,y,{R},{K})" if is_sm else
                f"{op}(w,x,s,y,{R},{K},1)")
        src = f'pack w[{rows*K}]\nint8 x[{xlen}]\nhalf s[{sc.size}]\narray y[{ylen}]\nload("{fn}","{hx}",w,s)\n{xl}\n{call}\ni=0\nwhile i<{ylen}\nprint(y[i])\ni=i+1\nend\n'
        check(name, src, {fn: blob})
    return results


def bench_128m(td: Path) -> dict:
    """Measure exact 4x(2048x4096) DRAM speed: half (17 MiB) vs array (20 MiB) and T=0 fix."""
    R, K, L = 2048, 4096, 4
    rng = np.random.default_rng(7)
    w_bytes = (R * K) // 2
    ns64 = R * (K // 64)
    ns32 = R * (K // 32)
    # Build 1 shared dummy layer blob per scale type, loaded 4 times into separate pack/scale buffers.
    W = rng.integers(-7, 8, size=(R, K))
    wn = pack_nibbles(W.reshape(-1))
    sc64_h = rng.uniform(0.01, 0.25, size=(ns64,)).astype(np.float16).view(np.uint16).astype("<u2").tobytes()
    sc64_a = rng.uniform(0.01, 0.25, size=(ns64,)).astype(np.float16).view(np.uint16).astype("<i4").tobytes()
    sc32_h = rng.uniform(0.01, 0.25, size=(ns32,)).astype(np.float16).view(np.uint16).astype("<u2").tobytes()

    blobs = {
        "l64h.bin": wn + sc64_h,
        "l64a.bin": wn + sc64_a,
        "l32h.bin": wn + sc32_h,
    }
    hxs = {}
    for fn, b in blobs.items():
        (td / fn).write_bytes(b)
        hxs[fn] = hashlib.sha256(b).hexdigest()

    def time_prog(name, decls, loads, call_fmt, loops_a=1, loops_b=9, cpus="7", zero_frac=0.0):
        def make_src(loops):
            xinit = ""
            if zero_frac < 1.0:
                xs = rng.integers(-64, 65, size=(K,), dtype=np.int8)
                if zero_frac > 0:
                    xs[rng.random(K) < zero_frac] = 0
                # sparse write of nonzeros keeps source tiny
                nz_idx = np.flatnonzero(xs)
                if len(nz_idx) <= 1500:
                    xinit = "\n".join(f"x[{int(i)}]={int(xs[i])}" for i in nz_idx)
                else:
                    xinit = "\n".join(f"x[{i}]={int(xs[i])}" for i in range(0, K, 4))
            body = "\n".join(call_fmt.format(l=l) for l in range(L))
            return f"{decls}\n{loads}\n{xinit}\nr=0\nwhile r<{loops}\n{body}\nr=r+1\nend\nprint(y[0])\n"
        sa, sb = td / f"{name}_a.jy", td / f"{name}_b.jy"
        ea, eb = td / f"{name}_a.elf", td / f"{name}_b.elf"
        sa.write_text(make_src(loops_a), encoding="utf-8")
        sb.write_text(make_src(loops_b), encoding="utf-8")
        compile_jy(sa, ea); compile_jy(sb, eb)
        run_cmd([str(ea)], td, cpus=cpus)
        ts = []
        for _ in range(5):
            rc1, _, _, t1 = run_cmd([str(ea)], td, cpus=cpus)
            rc2, _, _, t2 = run_cmd([str(eb)], td, cpus=cpus)
            assert rc1 == 0 and rc2 == 0, (name, rc1, rc2)
            ts.append((t2 - t1) / (loops_b - loops_a))
        ts.sort()
        return {"median_ms": round(ts[2], 3), "min_ms": round(ts[0], 3), "max_ms": round(ts[-1], 3)}

    d64h = "\n".join(f"pack w{l}[{R*K}]\nhalf a{l}[{ns64}]" for l in range(L)) + f"\nint8 x[{8*K}]\narray y[{8*R}]"
    l64h = "\n".join(f'load("l64h.bin","{hxs["l64h.bin"]}",w{l},a{l})' for l in range(L))
    d64a = "\n".join(f"pack w{l}[{R*K}]\narray a{l}[{ns64}]" for l in range(L)) + f"\nint8 x[{K}]\narray y[{R}]"
    l64a = "\n".join(f'load("l64a.bin","{hxs["l64a.bin"]}",w{l},a{l})' for l in range(L))
    d32h = "\n".join(f"pack w{l}[{R*K}]\nhalf a{l}[{ns32}]" for l in range(L)) + f"\nint8 x[{K}]\narray y[{R}]"
    l32h = "\n".join(f'load("l32h.bin","{hxs["l32h.bin"]}",w{l},a{l})' for l in range(L))

    out = {
        "arena_s64_array_MiB": round(L * (w_bytes + ns64 * 8) / 1048576, 3),
        "arena_s64_half_MiB": round(L * (w_bytes + ns64 * 2) / 1048576, 3),
        "arena_s32_half_MiB": round(L * (w_bytes + ns32 * 2) / 1048576, 3),
        "s64_array_mv_T1": time_prog("s64a_mv1", d64a, l64a, f"matvec4s64(w{{l}},x,a{{l}},y,{R},{K},1)", 1, 7, "7"),
        "s64_array_mv_T0": time_prog("s64a_mv0", d64a, l64a, f"matvec4s64(w{{l}},x,a{{l}},y,{R},{K},0)", 1, 7, "7"),
        "s64_half_mv_T1":  time_prog("s64h_mv1", d64h, l64h, f"matvec4s64(w{{l}},x,a{{l}},y,{R},{K},1)", 1, 7, "7"),
        "s64_half_mv_T0":  time_prog("s64h_mv0", d64h, l64h, f"matvec4s64(w{{l}},x,a{{l}},y,{R},{K},0)", 1, 7, "7"),
        "s32_half_mv_T1":  time_prog("s32h_mv1", d32h, l32h, f"matvec4s(w{{l}},x,a{{l}},y,{R},{K},1)", 1, 7, "7"),
    }
    b4_t1 = time_prog("s64h_mm4_t1", d64h, l64h, f"matmul4s64(w{{l}},x,a{{l}},y,{R},{K},4,1)", 1, 5, "7")
    b4_t2 = time_prog("s64h_mm4_t2", d64h, l64h, f"matmul4s64(w{{l}},x,a{{l}},y,{R},{K},4,2)", 1, 5, "6,7")
    b8_t2 = time_prog("s64h_mm8_t2", d64h, l64h, f"matmul4s64(w{{l}},x,a{{l}},y,{R},{K},8,2)", 1, 5, "6,7")
    out["s64_half_mm_B4_T1_per_tok"] = round(b4_t1["median_ms"] / 4.0, 3)
    out["s64_half_mm_B4_T2_per_tok"] = round(b4_t2["median_ms"] / 4.0, 3)
    out["s64_half_mm_B8_T2_per_tok"] = round(b8_t2["median_ms"] / 8.0, 3)
    out["s64_half_sm68"] = time_prog("s64h_sm68", d64h, l64h, f"smatvec4s64(w{{l}},x,a{{l}},y,{R},{K})", 1, 5, "7", zero_frac=0.68)
    out["s64_half_sm81"] = time_prog("s64h_sm81", d64h, l64h, f"smatvec4s64(w{{l}},x,a{{l}},y,{R},{K})", 1, 5, "7", zero_frac=0.81)
    return out


def main():
    with tempfile.TemporaryDirectory(prefix="jy_v10_arm_") as tdir:
        td = Path(tdir)
        tests = run_tests(td)
        bench = bench_128m(td)
    report = {"tests": tests, "tests_passed": len(tests), "dram_128m": bench}
    out_p = ROOT / "sonuc" / "arm64_v10_final.json"
    out_p.parent.mkdir(exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
