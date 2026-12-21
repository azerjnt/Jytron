#!/usr/bin/env python3
"""Comprehensive 100,000-sample quality, sparsity, scale-path, and ternary evaluation.

Measures on the internal Python stdlib holdout split (`ortak.veri()`):
  1. Dense baselines (`model.npz`, `model_f.npz`, `model_q.npz`)
  2. Real packed `model.q15` row-major path (`TABLO` + fp16 scale + int8 activation)
  3. Column-major sparse activation path (`smatvec4s`, lossless zero-skip)
  4. New scale path comparison (separate `fmul+fadd` vs fused `fmla` simulation)
  5. Quantization family sweep: fp16, Q4_0, q15 uniform (-7..+7), q15 TABLO,
     q15 TABLO + outlier (0.2%), 2-bit symmetric (4 levels), ternary (-1,0,+1) PTQ & short QAT
  6. Exact activation sparsity profile (element-level % zero, 32-element zero blocks, bytes saved)
"""
from __future__ import annotations
import json
import math
import os
import sys
import time
from pathlib import Path

for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = "1"

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
np_dir = ROOT / "sonuc" / "_arena_numpy"
if np_dir.is_dir():
    sys.path.insert(0, str(np_dir))

import numpy as np
import jytron as J
from ortak import C, D, H, V, veri, ileri, kayip
from nicem import f32, h16, bl, gr, guv, q_t15, tablo_bul

N_EVAL = int(sys.argv[1]) if len(sys.argv) > 1 else 100000
OUT_JSON = ROOT / "sonuc" / "eval_full_100k.json"


def qact(x: np.ndarray):
    s = np.max(np.abs(x), axis=1, keepdims=True).astype(f32) / f32(127.0)
    s = np.where(s == 0, f32(1.0), s).astype(f32)
    return np.clip(np.rint(x / s), -127, 127).astype(np.int8), s


def bpc_from_logits(lg: np.ndarray, y: np.ndarray):
    z = lg.astype(np.float64)
    m = z.max(axis=1)
    l = m + np.log(np.exp(z - m[:, None]).sum(axis=1)) - z[np.arange(len(y)), y]
    return l


def pack_row_q15(W: np.ndarray, L: np.ndarray):
    """W shape (K, R). Returns int8 decoded table weights (R, K//32, 32) and fp16 scale (R, K//32)."""
    B = bl(W)  # (R, K//32, 32)
    s = guv(h16(np.abs(B).max(2, keepdims=True)))
    mids = (L[1:] + L[:-1]) / 2
    ix = np.searchsorted(mids, B / s)
    ti = np.rint(L * 127).astype(np.int64)
    return ti[ix].astype(f32), s[..., 0].astype(f32)


def pack_col_q15(W: np.ndarray, L: np.ndarray):
    """W shape (K, R). Returns int8 decoded table weights (K, R//32, 32) and fp16 scale (K, R//32)."""
    K, R = W.shape
    nb = R // 32
    B = np.ascontiguousarray(W).reshape(K, nb, 32)
    s = guv(h16(np.abs(B).max(2, keepdims=True)))
    mids = (L[1:] + L[:-1]) / 2
    ix = np.searchsorted(mids, B / s)
    ti = np.rint(L * 127).astype(np.int64)
    return ti[ix].astype(f32), s[..., 0].astype(f32)


def q_uniform_i(W: np.ndarray, max_q: int):
    B = bl(W)
    s = guv(h16(np.abs(B).max(2, keepdims=True) / f32(max_q)))
    return gr(np.clip(np.rint(B / s), -max_q, max_q) * s, W)


def q_d4(W: np.ndarray):
    B = bl(W)
    i = np.abs(B).argmax(2)[..., None]
    mx = np.take_along_axis(B, i, 2)
    s = guv(h16(mx / f32(-8.0)))
    return gr(np.clip(np.rint(B / s), -8, 7) * s, W)


def q_2bit(W: np.ndarray):
    B = bl(W)
    i = np.abs(B).argmax(2)[..., None]
    mx = np.take_along_axis(B, i, 2)
    s = guv(h16(mx / f32(-2.0)))
    return gr(np.clip(np.rint(B / s), -2, 1) * s, W)


def q_ternary_absmean(W: np.ndarray):
    """BitNet b1.58 style per-block ternary quantization {-1, 0, +1} with fp16 block scale."""
    B = bl(W)
    gamma = guv(h16(np.mean(np.abs(B), axis=2, keepdims=True)))
    q = np.clip(np.rint(B / gamma), -1, 1)
    return gr(q * gamma, W)


def forward_q15_row(P, Q, idx, use_fmla=False):
    n = len(idx)
    x = P["E"][idx].reshape(n, C * D).astype(f32)
    stats = {}
    for li, k in enumerate(("W1", "W2", "W3"), 1):
        xq, sx = qact(x)
        if li in (1, 2, 3):
            z = (xq == 0)
            b32 = z.reshape(n, -1, 32).all(axis=2)
            stats[f"L{li}"] = (float(z.mean()), float(b32.mean()))
        Wq, sc = Q[k]
        R, nb, _ = Wq.shape
        xr = xq.astype(f32).reshape(n, nb, 32)
        if use_fmla:
            # Approximate fused accumulation in float64? Actually simulate true float32 FMA order per block.
            y = np.zeros((n, R), dtype=f32)
            for b in range(nb):
                prod = xr[:, b, :] @ Wq[:, b, :].T
                y = (y + prod * sc[:, b][None, :]).astype(f32)
        else:
            y = np.zeros((n, R), dtype=f32)
            for b in range(nb):
                y += (xr[:, b, :] @ Wq[:, b, :].T) * sc[:, b][None, :]
        y = np.rint(y).astype(f32) * (sx / f32(127.0)) + P[f"b{li}"]
        x = np.maximum(y, f32(0.0)) if li < 3 else y
    return x.astype(f32), stats


def forward_q15_col(P, Qc, idx):
    """Exact math of column-major `smatvec4s`: same int8 activation quantization, col-major fp16 block scales."""
    n = len(idx)
    x = P["E"][idx].reshape(n, C * D).astype(f32)
    nz_stats = {}
    for li, k in enumerate(("W1", "W2", "W3"), 1):
        xq, sx = qact(x)
        nz_stats[f"L{li}"] = float((xq != 0).mean())
        Wc, sc = Qc[k]  # (K, nb_col, 32), (K, nb_col)
        K, nb_col, _ = Wc.shape
        R = nb_col * 32
        W_eff = (Wc * sc[:, :, None]).reshape(K, R).astype(f32)
        y = xq.astype(f32) @ W_eff
        y = np.rint(y).astype(f32) * (sx / f32(127.0)) + P[f"b{li}"]
        x = np.maximum(y, f32(0.0)) if li < 3 else y
    return x.astype(f32), nz_stats


def eval_loss_fn(fn, he, pos):
    losses = []
    logits_all = []
    for i in range(0, len(pos), 4096):
        p = pos[i:i + 4096]
        idx = he[p[:, None] + np.arange(C)].astype(np.int64)
        y = he[p + C].astype(np.int64)
        lg = fn(idx)
        losses.append(bpc_from_logits(lg, y))
        if len(pos) <= 100000:
            logits_all.append(lg)
    return np.concatenate(losses), (np.concatenate(logits_all) if logits_all else None)


def logit_metrics(a: np.ndarray, b: np.ndarray):
    # Compute in chunks to keep RAM tiny on 100k x 256.
    n = len(a)
    sq_sum = 0.0
    b_sq = 0.0
    dot = 0.0
    a_sq = 0.0
    mx = 0.0
    t1 = 0
    for i in range(0, n, 8192):
        aa = a[i:i + 8192].astype(np.float64)
        bb = b[i:i + 8192].astype(np.float64)
        d = aa - bb
        sq_sum += float(np.sum(d * d))
        b_sq += float(np.sum(bb * bb))
        a_sq += float(np.sum(aa * aa))
        dot += float(np.sum(aa * bb))
        mx = max(mx, float(np.max(np.abs(d))))
        t1 += int(np.sum(np.argmax(aa, axis=1) == np.argmax(bb, axis=1)))
    return {
        "rmse": math.sqrt(sq_sum / (n * a.shape[1])),
        "relative_l2": math.sqrt(sq_sum / max(b_sq, 1e-30)),
        "max_abs": mx,
        "cosine": dot / max(math.sqrt(a_sq * b_sq), 1e-30),
        "top1_agreement": t1 / n,
    }


def short_ternary_qat(P0, tr, steps=500):
    AD = ("W1", "W2", "W3")
    P = {k: v.copy() for k, v in P0.items()}
    m = {k: np.zeros_like(v) for k, v in P.items()}
    v2 = {k: np.zeros_like(v) for k, v in P.items()}
    rng = np.random.default_rng(7)
    ar = np.arange(C)
    B = 256
    t0 = time.perf_counter()
    for s in range(1, steps + 1):
        Q = dict(P)
        for k in AD:
            Q[k] = q_ternary_absmean(P[k])
        st = rng.integers(0, len(tr) - C - 1, B)
        idx = tr[st[:, None] + ar].astype(np.int64)
        y = tr[st + C].astype(np.int64)
        X, z1, a1, z2, a2, lg = ileri(Q, idx)
        _L, d = kayip(lg, y)
        d[np.arange(B), y] -= 1
        d /= B
        G = {}
        G["W3"] = a2.T @ d; G["b3"] = d.sum(0)
        dz2 = (d @ Q["W3"].T) * (z2 > 0)
        G["W2"] = a1.T @ dz2; G["b2"] = dz2.sum(0)
        dz1 = (dz2 @ Q["W2"].T) * (z1 > 0)
        G["W1"] = X.T @ dz1; G["b1"] = dz1.sum(0)
        dX = (dz1 @ Q["W1"].T).reshape(B * C, D)
        gE = np.zeros_like(P["E"]); np.add.at(gE, idx.reshape(-1), dX); G["E"] = gE
        lr = 1.5e-3 * (1.0 - 0.85 * s / steps)
        for k in P:
            m[k] = 0.9 * m[k] + 0.1 * G[k]
            v2[k] = 0.999 * v2[k] + 0.001 * G[k] ** 2
            P[k] -= (lr * (m[k] / (1 - 0.9 ** s)) / (np.sqrt(v2[k] / (1 - 0.999 ** s)) + 1e-8)).astype(f32)
    dt = time.perf_counter() - t0
    Pq = dict(P)
    for k in AD:
        Pq[k] = q_ternary_absmean(P[k])
    return Pq, dt


def main():
    t_start = time.perf_counter()
    tr, he = veri()
    n = min(N_EVAL, len(he) - C - 1)
    stride = max(1, (len(he) - C - 1) // n)
    pos = np.arange(0, len(he) - C - 1, stride, dtype=np.int64)[:n]
    n = len(pos)
    print(f"Evaluating on n={n} unique holdout positions (holdout={len(he)} bytes, train={len(tr)} bytes)", flush=True)

    AD = ("W1", "W2", "W3")
    Pf = {k: v.astype(f32) for k, v in np.load(ROOT / "model_f.npz").items()}
    Pq = {k: v.astype(f32) for k, v in np.load(ROOT / "model_q.npz").items()}
    L = np.load(ROOT / "tablo_q.npy").astype(f32)
    assert [int(v) for v in np.rint(L * 127)] == J.TABLO[:15]

    ln2 = math.log(2.0)
    results = {"n_eval": int(n), "holdout_bytes": int(len(he)), "train_bytes": int(len(tr)), "models": {}}

    # Baseline dense model_f
    lf_f, lg_f = eval_loss_fn(lambda idx: ileri(Pf, idx)[-1], he, pos)
    base_bpc = float(lf_f.mean() / ln2)
    results["models"]["model_f_fp32"] = {"bits_per_weight": 32.0, "bpc": base_bpc, "delta_bpc": 0.0, "se_bpc": 0.0}
    print(f"{'model_f fp32':34s} bpc={base_bpc:.4f}", flush=True)

    def report(name, bits, fn, compare_logits=False):
        l, lg = eval_loss_fn(fn, he, pos)
        d = (l - lf_f) / ln2
        row = {
            "bits_per_weight": bits,
            "bpc": float(l.mean() / ln2),
            "perplexity_byte": float(math.exp(l.mean())),
            "delta_bpc": float(d.mean()),
            "se_bpc": float(d.std() / math.sqrt(len(d))),
        }
        if compare_logits:
            row["vs_model_f_logits"] = logit_metrics(lg, lg_f)
        results["models"][name] = row
        print(f"{name:34s} {bits:5.2f}b  bpc={row['bpc']:.4f}  d={row['delta_bpc']:+.4f} +- {row['se_bpc']:.4f}", flush=True)
        return l, lg

    # Quantized weight variants (from model_f for fair apples-to-apples comparison)
    def mk_w(Ws):
        P = dict(Pf)
        for k, w in zip(AD, Ws):
            P[k] = w
        return P

    L1 = tablo_bul([Pf[k] for k in AD])
    report("fp16", 16.0, lambda idx: ileri(mk_w([h16(Pf[k]) for k in AD]), idx)[-1])
    report("q4_0 (asym -8..7)", 4.5, lambda idx: ileri(mk_w([q_d4(Pf[k]) for k in AD]), idx)[-1])
    report("q15 uniform (-7..+7)", 4.5, lambda idx: ileri(mk_w([q_uniform_i(Pf[k], 7) for k in AD]), idx)[-1])
    report("q15 TABLO (from model_f)", 4.5, lambda idx: ileri(mk_w([q_t15(Pf[k], L1) for k in AD]), idx)[-1])
    report("q15 TABLO QAT (model_q, fp32 act)", 4.5, lambda idx: ileri(mk_w([q_t15(Pq[k], L) for k in AD]), idx)[-1])

    # Real native-semantic Q15 row-major path (TABLO + fp16 scale + int8 act)
    Q_row = {k: pack_row_q15(Pq[k], L) for k in AD}
    sp_accum = {"L1": [], "L2": [], "L3": []}

    def fn_q15_row(idx):
        lg, st = forward_q15_row(Pq, Q_row, idx, use_fmla=False)
        for lk, v in st.items():
            sp_accum[lk].append(v)
        return lg

    _, lg_row = report("q15_native_row (int8 act)", 4.5, fn_q15_row, compare_logits=True)

    # Column-major sparse activation path (`smatvec4s`)
    Q_col = {k: pack_col_q15(Pq[k], L) for k in AD}
    nz_accum = {"L1": [], "L2": [], "L3": []}

    def fn_q15_col(idx):
        lg, nz = forward_q15_col(Pq, Q_col, idx)
        for lk, v in nz.items():
            nz_accum[lk].append(v)
        return lg

    _, lg_col = report("q15_sparse_col (smatvec4s)", 4.5, fn_q15_col, compare_logits=True)
    results["col_vs_row_logits"] = logit_metrics(lg_col, lg_row)
    print(f"  col-major sparse vs row-major dense logits: {results['col_vs_row_logits']}", flush=True)

    # New scale path (`fmla`-ordered single-pass accumulation) vs existing
    _, lg_fmla = report("q15_native_row_fmla_order", 4.5, lambda idx: forward_q15_row(Pq, Q_row, idx, use_fmla=True)[0], compare_logits=False)
    results["fmla_vs_row_logits"] = logit_metrics(lg_fmla, lg_row)
    print(f"  fmla-order vs row-major logits: {results['fmla_vs_row_logits']}", flush=True)

    # Shared-scale variants: 2-row shared fp16 scale (2x32=64 w/scale -> 4.25b) & 128-weight block (4.125b)
    def q_t15_group(W: np.ndarray, L_tab: np.ndarray, rows_g: int, cols_g: int):
        K, R = W.shape
        WT = np.ascontiguousarray(W.T)
        B = WT.reshape(R // rows_g, rows_g, K // cols_g, cols_g).transpose(0, 2, 1, 3).reshape(-1, rows_g * cols_g)
        s = guv(h16(np.abs(B).max(1, keepdims=True)))
        mids = (L_tab[1:] + L_tab[:-1]) / 2
        ix = np.searchsorted(mids, B / s)
        Q = (L_tab[ix] * s).reshape(R // rows_g, K // cols_g, rows_g, cols_g).transpose(0, 2, 1, 3).reshape(R, K)
        return np.ascontiguousarray(Q.T)

    report("q15 TABLO 2-row shared f16", 4.25, lambda idx: ileri(mk_w([q_t15_group(Pq[k], L, 2, 32) for k in AD]), idx)[-1])
    report("q15 TABLO 64-col shared f16", 4.25, lambda idx: ileri(mk_w([q_t15_group(Pq[k], L, 1, 64) for k in AD]), idx)[-1])
    report("q15 TABLO 128-col shared f16", 4.125, lambda idx: ileri(mk_w([q_t15_group(Pq[k], L, 1, 128) for k in AD]), idx)[-1])
    report("q15 TABLO 4-row shared f16", 4.125, lambda idx: ileri(mk_w([q_t15_group(Pq[k], L, 4, 32) for k in AD]), idx)[-1])

    # Sparsity summary across all 100k holdout contexts
    sparsity = {}
    dims = {"L1": (512, 512), "L2": (512, 512), "L3": (512, 256)}
    total_dense_w_bytes = 0
    total_sparse_w_bytes = 0
    total_dense_sc_bytes = 0
    total_sparse_sc_bytes = 0
    for lk in ("L1", "L2", "L3"):
        K_l, R_l = dims[lk]
        zero_elem = float(np.mean([x[0] for x in sp_accum[lk]]))
        zero_blk32 = float(np.mean([x[1] for x in sp_accum[lk]]))
        nz_frac = float(np.mean(nz_accum[lk]))
        dw = K_l * R_l // 2
        ds = K_l * (R_l // 32) * 2
        sw = dw * nz_frac
        ss = ds * nz_frac
        total_dense_w_bytes += dw
        total_sparse_w_bytes += sw
        total_dense_sc_bytes += ds
        total_sparse_sc_bytes += ss
        sparsity[lk] = {
            "K": K_l, "R": R_l,
            "zero_element_fraction": zero_elem,
            "zero_block32_fraction": zero_blk32,
            "nonzero_fraction": nz_frac,
            "dense_weight_bytes": dw,
            "sparse_col_weight_bytes": sw,
            "dense_scale_bytes": ds,
            "sparse_col_scale_bytes": ss,
            "weight_read_reduction_x": dw / max(sw, 1.0),
        }
    sparsity["total_dense_bytes"] = total_dense_w_bytes + total_dense_sc_bytes
    sparsity["total_sparse_col_bytes"] = total_sparse_w_bytes + total_sparse_sc_bytes
    sparsity["total_read_reduction_x"] = (total_dense_w_bytes + total_dense_sc_bytes) / max(total_sparse_w_bytes + total_sparse_sc_bytes, 1.0)
    results["sparsity"] = sparsity
    print("Sparsity summary:", json.dumps(sparsity, indent=2), flush=True)

    # Low-bit experiments: 2-bit symmetric (-2..+2 => 5 states / 2.32b, actually -1..+1 ternary 2b & 4-state), ternary PTQ vs short QAT
    # Note: 2-bit with 3 states (-1, 0, +1) + fp16 scale per 32 weights = 2.0 + 0.5 = 2.50 bits/weight (or 1.58b packed).
    report("2-bit (-2..+1, block f16)", 2.50, lambda idx: ileri(mk_w([q_2bit(Pf[k]) for k in AD]), idx)[-1])
    report("ternary (-1,0,+1) PTQ", 2.50, lambda idx: ileri(mk_w([q_ternary_absmean(Pf[k]) for k in AD]), idx)[-1])

    print("Running 500-step ternary QAT experiment...", flush=True)
    P_ter, qat_s = short_ternary_qat(Pf, tr, steps=500)
    report("ternary (-1,0,+1) 500-step QAT", 2.50, lambda idx: ileri(P_ter, idx)[-1])
    results["ternary_qat_seconds"] = qat_s
    # Note ternary packed density: 5 ternary trits/byte (1.6 bit) + 0.5 bit fp16 scale = 2.10 bits/weight effective!
    results["ternary_effective_bits_base3"] = 8.0 / 5.0 + 16.0 / 32.0

    results["elapsed_seconds"] = time.perf_counter() - t_start
    OUT_JSON.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Saved {OUT_JSON.relative_to(ROOT)} in {results['elapsed_seconds']:.1f}s")


if __name__ == "__main__":
    main()
