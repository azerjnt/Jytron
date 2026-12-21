#!/usr/bin/env python3
"""v1.5 Real distilled neural draft model + exact speculative decoding on trained char-LMs.

Trains a compact 1-hidden-layer MLP draft model (d_emb=16, H_draft=64 -> ~0.12 MiB FP32 / ~16 KiB s64+half?
actually 256*64 + 64*256 = 32,768 weights = 128 KiB FP32 / 17 KiB s64+half!) strictly on `ortak.veri()`
train split using teacher logits from `model_q.npz` (QAT) and `model_f.npz` (FP32).
Zero validation leakage: evaluates exact greedy-rejection speculative decoding (`spec == B1` 100% EXACT)
on the held-out validation split (`start=64`, `512` tokens) vs train-only 4-gram draft baseline!
"""
from __future__ import annotations
import ctypes, json, os, sys, time
from pathlib import Path

for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[k] = "1"

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
np_dir = ROOT / "sonuc" / "_arena_numpy"
if np_dir.is_dir():
    sys.path.insert(0, str(np_dir))

import numpy as np
import jy_rt
from ortak import C, D, H, V, veri
from bench_real_lm_spec_v12 import (
    load_jy_model, forward_jy_batch, forward_fp32_batch, quantize_weight_jy, qact_i8,
    build_ngram_draft, draft_next, MODELS_DIR
)

OUT_JSON = ROOT / "sonuc" / "neural_draft_v15_x86_64.json"


def train_tiny_draft(tr: np.ndarray, teacher: dict, steps: int = 450, bs: int = 512, hd: int = 64, ed: int = 16, seed: int = 42):
    """Distill tiny MLP draft (C*ed=256 -> hd=64 -> V=256) strictly on train split targeting teacher argmax/KL."""
    rng = np.random.default_rng(seed)
    E = (rng.standard_normal((V, ed)) * 0.1).astype(np.float32)
    W1 = (rng.standard_normal((C * ed, hd)) * (1.0 / np.sqrt(C * ed))).astype(np.float32)
    b1 = np.zeros(hd, dtype=np.float32)
    W2 = (rng.standard_normal((hd, V)) * (1.0 / np.sqrt(hd))).astype(np.float32)
    b2 = np.zeros(V, dtype=np.float32)
    params = [E, W1, b1, W2, b2]
    m_opt = [np.zeros_like(p) for p in params]
    v_opt = [np.zeros_like(p) for p in params]
    ar = np.arange(C)
    n_tr = len(tr) - C - 1
    lr = 0.015
    for st in range(1, steps + 1):
        pos = rng.integers(0, n_tr, size=bs)
        idx = tr[pos[:, None] + ar].astype(np.int64)
        # Teacher soft probabilities (temperature 1.0)
        tl = forward_fp32_batch(teacher, idx)
        tm = tl.max(1, keepdims=True)
        tp = np.exp(tl - tm); tp /= tp.sum(1, keepdims=True)
        # Also blend 0.3 hard teacher argmax + 0.7 soft KL for sharper greedy match!
        t_arg = np.argmax(tl, axis=1)
        target = 0.7 * tp
        target[np.arange(bs), t_arg] += 0.3

        X = E[idx].reshape(bs, C * ed)
        z1 = X @ W1 + b1
        a1 = np.maximum(z1, 0.0)
        lg = a1 @ W2 + b2
        lm = lg.max(1, keepdims=True)
        p = np.exp(lg - lm); p /= p.sum(1, keepdims=True)

        dlg = (p - target) / bs
        gW2 = a1.T @ dlg; gb2 = dlg.sum(0)
        da1 = dlg @ W2.T; dz1 = da1 * (z1 > 0.0)
        gW1 = X.T @ dz1; gb1 = dz1.sum(0)
        dX = (dz1 @ W1.T).reshape(bs, C, ed)
        gE = np.zeros_like(E)
        np.add.at(gE, idx, dX)

        # Adam update
        lrt = lr * (0.25 if st > int(steps * 0.7) else 1.0)
        b1c = 1.0 - 0.9 ** st; b2c = 1.0 - 0.999 ** st
        for i, (pr, gr) in enumerate(zip(params, [gE, gW1, gb1, gW2, gb2])):
            m_opt[i] = 0.9 * m_opt[i] + 0.1 * gr
            v_opt[i] = 0.999 * v_opt[i] + 0.001 * (gr * gr)
            pr -= lrt * (m_opt[i] / b1c) / (np.sqrt(v_opt[i] / b2c) + 1e-8)

    # Pack W1.T (64x256) and W2.T (256x64) into exact s64+half for real C VNNI draft execution!
    p1, s1 = quantize_weight_jy(np.ascontiguousarray(W1.T), 64)
    p2, s2 = quantize_weight_jy(np.ascontiguousarray(W2.T), 64)
    return {
        "E": E, "W1": W1, "b1": b1, "W2": W2, "b2": b2,
        "lays": [
            (np.ascontiguousarray(p1), np.ascontiguousarray(s1), b1, hd, C * ed),
            (np.ascontiguousarray(p2), np.ascontiguousarray(s2), b2, V, hd),
        ],
        "y1": np.zeros(hd, dtype=np.int32), "y2": np.zeros(V, dtype=np.int32),
        "bytes_s64": int(p1.nbytes + s1.nbytes + p2.nbytes + s2.nbytes),
    }


def draft_neural_next(dr, ctx_list, lib):
    # Quantized forward through tiny 17 KiB s64+half draft MLP via AVX-512 VNNI!
    idx = np.asarray(ctx_list[-C:], dtype=np.int64)
    x = dr["E"][idx].reshape(1, -1)
    for li, (pk, sc, b, R, K) in enumerate(dr["lays"]):
        xq, sx = qact_i8(x)
        yb = dr["y1"] if li == 0 else dr["y2"]
        rc = lib.jy_rt_matvec_t(pk.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                                xq.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
                                sc.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                                yb.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                                R, K, 64, 1)
        assert rc == 0
        yf = yb.astype(np.float32) * (sx[0, 0] / 127.0) + b
        x = np.maximum(yf, 0.0)[None, :] if li == 0 else yf[None, :]
    return int(np.argmax(x[0]))


def eval_spec(m, lib, va, drafter_fn, K_d=7, n_steps=512, start=64):
    prompt = [int(x) for x in va[start - C:start]]
    cb1 = np.empty((1, C), dtype=np.int64)
    ctx = list(prompt)
    ref = []
    t0 = time.perf_counter()
    for _ in range(n_steps):
        cb1[0] = ctx[-C:]
        nxt = int(np.argmax(forward_jy_batch(m, cb1, lib)[0]))
        ref.append(nxt); ctx.append(nxt)
    ms_b1 = (time.perf_counter() - t0) * 1e3 / n_steps

    B = K_d + 1
    ctx_s = list(prompt); out = []; rounds = 0; acc = 0; tot_d = 0
    td = 0.0; tv = 0.0
    cb_b = np.empty((B, C), dtype=np.int64)
    while len(out) < n_steps:
        t0 = time.perf_counter()
        tmp = list(ctx_s); drafts = []
        for _ in range(K_d):
            dt = drafter_fn(tmp)
            drafts.append(dt); tmp.append(dt)
        for j in range(B):
            cb_b[j] = tmp[len(ctx_s) - C + j:len(ctx_s) + j]
        td += (time.perf_counter() - t0) * 1e3
        t0 = time.perf_counter()
        preds = np.argmax(forward_jy_batch(m, cb_b, lib), axis=1)
        tv += (time.perf_counter() - t0) * 1e3
        rounds += 1; n_acc = 0
        for j in range(K_d):
            if int(preds[j]) == drafts[j]:
                out.append(drafts[j]); ctx_s.append(drafts[j]); n_acc += 1
            else:
                out.append(int(preds[j])); ctx_s.append(int(preds[j])); break
        else:
            out.append(int(preds[K_d])); ctx_s.append(int(preds[K_d]))
        acc += n_acc; tot_d += K_d
    out = out[:n_steps]
    assert out == ref, "PARITY FAIL"
    e2e = (td + tv) / n_steps
    return {
        "exact": True, "rounds": rounds, "tpv": round(n_steps / rounds, 3),
        "acc": round(acc / max(1, tot_d), 3),
        "draft_ms_r": round(td / rounds, 4), "verify_ms_r": round(tv / rounds, 4),
        "e2e_ms": round(e2e, 4), "b1_ms": round(ms_b1, 4),
        "spd_vs_jy_b1": round(ms_b1 / e2e, 2),
    }


def main():
    lib = jy_rt._load_lib()
    tr, va = veri()
    t4, t3, t2, fb = build_ngram_draft(tr)
    res = {"backend": jy_rt.simd_name(), "models": {}}
    for mname in ("model_q", "model_f"):
        mp = MODELS_DIR / f"{mname}.npz"
        m = load_jy_model(mp, 64)
        t0 = time.perf_counter()
        dr = train_tiny_draft(tr, m, steps=600, bs=512, hd=64, ed=16, seed=42)
        t_train = time.perf_counter() - t0
        print(f"\n[{mname}] trained tiny s64+half neural draft ({dr['bytes_s64']/1024:.1f} KiB) in {t_train:.2f}s", flush=True)
        mr = {"draft_s64_kib": round(dr["bytes_s64"] / 1024, 1), "train_s": round(t_train, 2), "cases": {}}
        for K_d in (3, 7):
            r_ng = eval_spec(m, lib, va, lambda c: draft_next(c, t4, t3, t2, fb), K_d=K_d)
            r_nn = eval_spec(m, lib, va, lambda c, d=dr: draft_neural_next(d, c, lib), K_d=K_d)
            mr["cases"][f"ngram_K{K_d}"] = r_ng
            mr["cases"][f"neural_K{K_d}"] = r_nn
            print(f"  K={K_d} ngram : EXACT tpv={r_ng['tpv']:.3f} acc={r_ng['acc']:.3f} e2e={r_ng['e2e_ms']:.4f}ms ({r_ng['spd_vs_jy_b1']}x)", flush=True)
            print(f"  K={K_d} neural: EXACT tpv={r_nn['tpv']:.3f} acc={r_nn['acc']:.3f} e2e={r_nn['e2e_ms']:.4f}ms ({r_nn['spd_vs_jy_b1']}x)  [draft={r_nn['draft_ms_r']:.4f}ms/r]", flush=True)
        res["models"][mname] = mr
    OUT_JSON.write_text(json.dumps(res, indent=2))
    print(f"\nSaved {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
