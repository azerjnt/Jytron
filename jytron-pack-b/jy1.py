#!/usr/bin/env python3
"""Jytron 1.0 Unified CLI (`jy1.py`).

Single-download entry point bundling Jytron's parser/VM, native x86_64 SIMD runtime
(AVX-512 VNNI / AVX2+FMA+F16C / scalar-C via `jy_rt`), ARM64 W^X ELF64 compiler (`jyc2`),
standalone ELF packager (`jypack`), and automatic model quantization + dispatch profiler.

Commands:
  version                                 Print Jytron version and built-in backend info.
  info                                    Inspect CPU, SIMD backend, and built-in accelerators.
  run <file.jy> [--metrics]               Execute a .jy program via VM + native backend.
  build <file.jy> <out.elf> [--embed-all] Compile to standalone ARM64 W^X ELF64.
  bench-model <model.npz> [opts]          Import 2D FP32 weights, auto-pack s64+half, auto-dispatch,
                                          and report honest FP32 vs Jytron 1.0 speed & compression.
  bench-model --synthetic-128m [opts]     Run the 4x(2048x4096) 128 MiB DRAM benchmark directly.
"""
from __future__ import annotations
import array
import ctypes
import hashlib
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
from pathlib import Path

VERSION = "1.0.0"
ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
np_dir = ROOT / "sonuc" / "_arena_numpy"
if np_dir.exists() and str(np_dir) not in sys.path:
    sys.path.insert(0, str(np_dir))

import jy_rt
import jytron as J

TABLO_F = (-127, -98, -76, -58, -41, -26, -13, 0, 13, 26, 41, 58, 76, 98, 127, 0)


def cmd_info():
    info = {
        "name": "Jytron",
        "version": VERSION,
        "arch": platform.machine(),
        "os": platform.system(),
        "python": platform.python_version(),
        "native_simd": jy_rt.simd_name(),
        "native_available": jy_rt.available(),
        "arm64_compiler": (ROOT / "jyc2.py").exists(),
        "standalone_packager": (ROOT / "jypack.py").exists(),
        "quant_format": "split-16 nibble (-7..+7, code 15 reserved invalid)",
        "scale_storage": "half (2 B packed fp16) & array (8 B legacy compatible)",
        "builtin_kernels": [
            "matvec4s", "matvec4s64", "matvec4f64",
            "matmul4s", "matmul4s64",
            "smatvec4s", "smatvec4s64",
            "matvec4e", "matvec4e64",
            "topk", "topkf",
        ],
    }
    print(json.dumps(info, indent=2))


def cmd_run(argv: list[str]):
    show_metrics = "--metrics" in argv
    files = [a for a in argv if a != "--metrics"]
    if len(files) != 1:
        sys.exit("Usage: jy1.py run <file.jy> [--metrics]")
    src = Path(files[0])
    code, blocks, funcs = [], [], {}
    for no, line in enumerate(src.read_text(encoding="utf-8").splitlines(), 1):
        toks = J.lex(line)
        if not toks:
            continue
        try:
            J.Parser(toks, code, blocks, funcs).statement()
        except SyntaxError as exc:
            sys.exit(f"{src}:{no}: syntax error: {exc}")
    if blocks:
        sys.exit(f"{src}: unclosed block")
    vm = J.VM(funcs)
    vm.run(code)
    if show_metrics:
        vm.metrics["native_simd"] = jy_rt.simd_name()
        sys.stderr.write(json.dumps(vm.metrics, sort_keys=True) + "\n")


def cmd_build(argv: list[str]):
    if len(argv) < 2:
        sys.exit("Usage: jy1.py build <file.jy> <out.elf> [--embed-all]")
    cmd = [sys.executable, str(ROOT / "jypack.py"), "build-elf", *argv]
    raise SystemExit(subprocess.call(cmd))


def _quantize_s64(W, np):
    """Quantize FP32 matrix (R, K) into Jytron split-16 s64 row-major nibbles + col-major nibbles + fp16 scales."""
    R, K = W.shape
    assert K % 64 == 0 and R % 64 == 0, f"dims must be multiples of 64, got {W.shape}"
    tab = np.array(TABLO_F[:15], dtype=np.float32)  # codes 0..14 -> -127..127 (15 reserved invalid)
    Wg = W.reshape(R, K // 64, 64)
    mx = np.max(np.abs(Wg), axis=2)
    sc = (mx / 127.0).astype(np.float16)
    sc_f = sc.astype(np.float32)
    inv = np.where(sc_f > 0, 1.0 / sc_f, 0.0)[:, :, None]
    norm = Wg * inv
    # Nearest table level in codes 0..14
    diffs = np.abs(norm[:, :, :, None] - tab[None, None, None, :])
    codes = np.argmin(diffs, axis=3).astype(np.uint8)  # 0..14 (never 15!)
    # Row-major split-16 packing: each 32-weight block -> 16 bytes (lo=0..15, hi=16..31)
    c_row = codes.reshape(R, K // 32, 32)
    w_row = ((c_row[:, :, 16:] << 4) | c_row[:, :, :16]).astype(np.uint8).tobytes()
    sc_row_u16 = sc.view(np.uint16).astype("<u2").reshape(-1).tobytes()
    # Column-major split-16 packing for smatvec4s64 (K columns, R rows in 64-row scale groups)
    Wc_g = W.T.reshape(K, R // 64, 64)
    mxc = np.max(np.abs(Wc_g), axis=2)
    scc = (mxc / 127.0).astype(np.float16)
    invc = np.where(scc.astype(np.float32) > 0, 1.0 / scc.astype(np.float32), 0.0)[:, :, None]
    cc = np.argmin(np.abs((Wc_g * invc)[:, :, :, None] - tab[None, None, None, :]), axis=3).astype(np.uint8)
    c_col = cc.reshape(K, R // 32, 32)
    w_col = ((c_col[:, :, 16:] << 4) | c_col[:, :, :16]).astype(np.uint8).tobytes()
    sc_col_u16 = scc.view(np.uint16).astype("<u2").reshape(-1).tobytes()
    # Dequantized reconstruction for honest error reporting
    W_hat = (tab[codes] * sc_f[:, :, None]).reshape(R, K)
    return w_row, sc_row_u16, w_col, sc_col_u16, W_hat


def _auto_dispatch_ms(w_row, sc_row, w_col, sc_col, x_i8, X_b_i8, R, K, B, zero_frac, rounds=5):
    """Run exact Jytron native dispatch: sparse -> smatvec4s64, B>1 -> matmul4s64, else matvec4s64."""
    sc_r = array.array("H"); sc_r.frombytes(sc_row)
    sc_c = array.array("H"); sc_c.frombytes(sc_col)
    y = array.array("i", bytes(4 * R))
    Yb = array.array("i", bytes(4 * B * R))
    xa = array.array("b", x_i8.tobytes())
    Xba = array.array("b", X_b_i8.tobytes())
    wr = bytearray(w_row)
    wc = bytearray(w_col)

    def _med(fn):
        fn()
        ts = []
        for _ in range(rounds):
            t0 = time.perf_counter()
            fn()
            ts.append((time.perf_counter() - t0) * 1000.0)
        ts.sort()
        return ts[len(ts) // 2], (ts[0], ts[-1])

    mv_ms, mv_rng = _med(lambda: jy_rt.matvec4s(wr, xa, sc_r, y, R, K, blk=64))
    mm_ms, mm_rng = _med(lambda: jy_rt.matmul4s(wr, Xba, sc_r, Yb, R, K, B, blk=64))
    sm_ms, sm_rng = _med(lambda: jy_rt.smatvec4s(wc, xa, sc_c, y, R, K, blk=64))
    picked = "smatvec4s64" if zero_frac >= 0.55 else ("matmul4s64" if B > 1 else "matvec4s64")
    return {
        "auto_picked": picked,
        "matvec4s64_ms": mv_ms, "matvec4s64_rng": mv_rng,
        "matmul4s64_ms_per_tok": mm_ms / B, "matmul4s64_batch_ms": mm_ms,
        "smatvec4s64_ms": sm_ms, "smatvec4s64_rng": sm_rng,
    }


def _fp32_c_mv_ms(W, x_f32, rounds=5):
    lib = jy_rt._load_lib()
    if lib is None:
        import numpy as np
        def fn(): _ = W @ x_f32
    else:
        R, K = W.shape
        out = (ctypes.c_float * R)()
        wp = W.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        xp = x_f32.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        def fn(): lib.jy_rt_fp32_mv(wp, xp, out, R, K)
    fn()
    ts = []
    for _ in range(rounds):
        t0 = time.perf_counter()
        fn()
        ts.append((time.perf_counter() - t0) * 1000.0)
    ts.sort()
    return ts[len(ts) // 2]


def cmd_bench_model(argv: list[str]):
    import numpy as np
    synthetic = "--synthetic-128m" in argv
    rounds = 5
    spec_b = 4
    spec_tpv = 3.048
    zero_frac = None
    json_out = None
    pos = []
    i = 0
    while i < len(argv):
        a = argv[i]
        if a == "--synthetic-128m":
            i += 1
        elif a == "--rounds":
            rounds = int(argv[i + 1]); i += 2
        elif a == "--spec-b":
            spec_b = int(argv[i + 1]); i += 2
        elif a == "--zero-frac":
            zero_frac = float(argv[i + 1]); i += 2
        elif a == "--json-out":
            json_out = argv[i + 1]; i += 2
        else:
            pos.append(a); i += 1

    layers = []
    if synthetic:
        rng = np.random.default_rng(7)
        for li in range(4):
            layers.append((f"layer{li}", rng.standard_normal((2048, 4096), dtype=np.float32) * 0.02))
        if zero_frac is None:
            zero_frac = 0.68
    else:
        if zero_frac is None:
            zero_frac = 0.0
        if len(pos) != 1:
            sys.exit("Usage: jy1.py bench-model <model.npz> [--rounds N] [--spec-b B] [--zero-frac F]")
        z = np.load(pos[0])
        for k in z.files:
            arr = z[k]
            if arr.ndim == 2 and np.issubdtype(arr.dtype, np.floating):
                R, K = arr.shape
                if R >= 64 and K >= 64 and (R % 64 == 0) and (K % 64 == 0):
                    layers.append((k, np.ascontiguousarray(arr, dtype=np.float32)))
        if not layers:
            sys.exit("No 2D float weight matrices divisible by 64 found in npz.")

    rng = np.random.default_rng(123)
    # Allocate packed layer states once, then stream across ALL layers per timed round
    # so large models (>= 16 MiB) are measured honestly without per-layer L3 caching.
    packed_layers = []
    tot_fp32_b = 0
    tot_s64_b = 0
    layer_reports = []
    for name, W in layers:
        R, K = W.shape
        w_row, sc_row, w_col, sc_col, W_hat = _quantize_s64(W, np)
        x_f32 = rng.standard_normal(K, dtype=np.float32)
        if zero_frac > 0:
            x_f32[rng.random(K) < zero_frac] = 0.0
        sc_x = max(float(np.max(np.abs(x_f32))) / 127.0, 1e-12)
        x_i8 = np.clip(np.rint(x_f32 / sc_x), -127, 127).astype(np.int8)
        X_b_i8 = np.repeat(x_i8[None, :], spec_b, axis=0)
        y_ref = W @ x_f32
        y_hat = W_hat @ x_f32
        cos = float(np.dot(y_ref, y_hat) / (np.linalg.norm(y_ref) * np.linalg.norm(y_hat) + 1e-12))
        sc_r = array.array("H"); sc_r.frombytes(sc_row)
        sc_c = array.array("H"); sc_c.frombytes(sc_col)
        packed_layers.append({
            "W": W, "x_f32": x_f32, "fp_out": (ctypes.c_float * R)(),
            "wr": bytearray(w_row), "wc": bytearray(w_col),
            "sc_r": sc_r, "sc_c": sc_c,
            "xa": array.array("b", x_i8.tobytes()),
            "Xba": array.array("b", X_b_i8.tobytes()),
            "y": array.array("i", bytes(4 * R)),
            "Yb": array.array("i", bytes(4 * spec_b * R)),
            "R": R, "K": K,
        })
        fp_b = R * K * 4
        s64_b = len(w_row) + len(sc_row)
        tot_fp32_b += fp_b; tot_s64_b += s64_b
        picked = "smatvec4s64" if zero_frac >= 0.55 else ("matmul4s64" if spec_b > 1 else "matvec4s64")
        layer_reports.append({
            "layer": name, "shape": [R, K],
            "fp32_mib": round(fp_b / 1048576, 3),
            "s64_half_mib": round(s64_b / 1048576, 3),
            "ratio_bytes": round(fp_b / s64_b, 2),
            "cosine_sim": round(cos, 5),
            "auto_picked": picked,
        })

    lib = jy_rt._load_lib()

    def _med_all(fn):
        fn()
        ts = []
        for _ in range(rounds):
            t0 = time.perf_counter()
            fn()
            ts.append((time.perf_counter() - t0) * 1000.0)
        ts.sort()
        return ts[len(ts) // 2]

    def _run_fp32():
        for st in packed_layers:
            if lib is not None:
                wp = st["W"].ctypes.data_as(ctypes.POINTER(ctypes.c_float))
                xp = st["x_f32"].ctypes.data_as(ctypes.POINTER(ctypes.c_float))
                lib.jy_rt_fp32_mv(wp, xp, st["fp_out"], st["R"], st["K"])
            else:
                _ = st["W"] @ st["x_f32"]

    def _run_mv():
        for st in packed_layers:
            jy_rt.matvec4s(st["wr"], st["xa"], st["sc_r"], st["y"], st["R"], st["K"], blk=64)

    def _run_mm():
        for st in packed_layers:
            jy_rt.matmul4s(st["wr"], st["Xba"], st["sc_r"], st["Yb"], st["R"], st["K"], spec_b, blk=64)

    def _run_sm():
        for st in packed_layers:
            jy_rt.smatvec4s(st["wc"], st["xa"], st["sc_c"], st["y"], st["R"], st["K"], blk=64)

    tot_fp32_ms = _med_all(_run_fp32)
    tot_mv_ms = _med_all(_run_mv)
    tot_mm_tok_ms = _med_all(_run_mm) / spec_b
    tot_sm_ms = _med_all(_run_sm)

    spec_eff_ms = (tot_mm_tok_ms * spec_b) / spec_tpv
    report = {
        "jytron_version": VERSION,
        "backend": jy_rt.simd_name(),
        "mode": "streaming_all_layers_per_round",
        "layers": len(layers),
        "zero_frac_tested": zero_frac,
        "spec_b": spec_b,
        "spec_tpv_assumed": spec_tpv,
        "total_fp32_mib": round(tot_fp32_b / 1048576, 3),
        "total_s64_half_mib": round(tot_s64_b / 1048576, 3),
        "compression_ratio": round(tot_fp32_b / tot_s64_b, 2),
        "fp32_baseline_ms": round(tot_fp32_ms, 3),
        "matvec4s64_b1_ms": round(tot_mv_ms, 3),
        "speedup_b1_vs_fp32": round(tot_fp32_ms / tot_mv_ms, 2),
        "matmul4s64_tok_ms": round(tot_mm_tok_ms, 3),
        "speedup_mm_tok_vs_fp32": round(tot_fp32_ms / tot_mm_tok_ms, 2),
        "smatvec4s64_ms": round(tot_sm_ms, 3),
        "speedup_sparse_vs_fp32": round(tot_fp32_ms / tot_sm_ms, 2),
        "speculative_amortized_tok_ms": round(spec_eff_ms, 3),
        "speedup_spec_vs_fp32": round(tot_fp32_ms / spec_eff_ms, 2),
        "note": "Honest streaming single-core CPU measurements cycling all layers per round vs AVX-512F/AVX2 C FP32 baseline; 4.25b s64+half uses -7..+7 (code 15 invalid).",
        "per_layer": layer_reports,
    }
    out_txt = json.dumps(report, indent=2)
    if json_out:
        Path(json_out).write_text(out_txt + "\n", encoding="utf-8")
    print(out_txt)


def main():
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        print(__doc__.strip())
        return
    cmd, rest = sys.argv[1], sys.argv[2:]
    if cmd in ("version", "--version"):
        print(f"Jytron {VERSION} ({platform.machine()}, backend: {jy_rt.simd_name()})")
    elif cmd == "info":
        cmd_info()
    elif cmd == "run":
        cmd_run(rest)
    elif cmd == "build":
        cmd_build(rest)
    elif cmd == "bench-model":
        cmd_bench_model(rest)
    else:
        sys.exit(f"Unknown command: {cmd}. Run `jy1.py --help`.")


if __name__ == "__main__":
    main()
