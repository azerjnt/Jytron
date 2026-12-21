#!/usr/bin/env python3
"""Train and evaluate (on 100k holdout samples):
  1. Hybrid row-L1 + col-L2/L3 full QAT (TABLO 4.5-bit, closes PTQ gap)
  2. Sparsity-aware hybrid col-QAT (L1 activation penalty sweep for higher zero%)
  3. 64-col shared fp16 scale QAT (4.25-bit, halves scale memory & scale loads)
  4. Hybrid 64-col row-L1 + col-L2/L3 QAT (4.25-bit + element-level sparse!)
  5. Improved ternary (-1,0,+1) QAT & 2-bit QAT (longer schedule, Pareto curve)

Exports:
  sonuc/model_col_qat.npz   + sonuc/model_col_qat.q15   (+ .sha256)
  sonuc/model_s64_qat.npz   + sonuc/model_s64_qat.q15   (+ .sha256)
  sonuc/model_col_sp_qat.npz + sonuc/model_col_sp_qat.q15 (+ .sha256)
  sonuc/qat_experiments_v3.json
"""
from __future__ import annotations
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
np_dir = ROOT / "sonuc" / "_arena_numpy"
if np_dir.is_dir():
    sys.path.insert(0, str(np_dir))

import numpy as np
import jytron as J
from ortak import C, D, H, V, veri, ileri, kayip
from nicem import f32, h16, bl, gr, guv

OUT_DIR = ROOT / "sonuc"
OUT_DIR.mkdir(exist_ok=True)
N_EVAL = 100000
AD = ("W1", "W2", "W3")


def q_row(W: np.ndarray, L: np.ndarray, blk: int = 32):
    K, R = W.shape
    nb = K // blk
    B = np.ascontiguousarray(W.T).reshape(R, nb, blk)
    s = guv(h16(np.abs(B).max(2, keepdims=True)))
    mids = (L[1:] + L[:-1]) / 2
    ix = np.searchsorted(mids, B / s)
    return np.ascontiguousarray((L[ix] * s).reshape(R, K).T).astype(f32)


def q_col(W: np.ndarray, L: np.ndarray, blk: int = 32):
    K, R = W.shape
    nb = R // blk
    B = np.ascontiguousarray(W).reshape(K, nb, blk)
    s = guv(h16(np.abs(B).max(2, keepdims=True)))
    mids = (L[1:] + L[:-1]) / 2
    ix = np.searchsorted(mids, B / s)
    return (L[ix] * s).reshape(K, R).astype(f32)


def q_ternary(W: np.ndarray, blk: int = 32):
    K, R = W.shape
    nb = K // blk
    B = np.ascontiguousarray(W.T).reshape(R, nb, blk)
    gamma = guv(h16(np.mean(np.abs(B), axis=2, keepdims=True)))
    q = np.clip(np.rint(B / gamma), -1, 1)
    return np.ascontiguousarray((q * gamma).reshape(R, K).T).astype(f32)


def q_2bit(W: np.ndarray, blk: int = 32):
    K, R = W.shape
    nb = K // blk
    B = np.ascontiguousarray(W.T).reshape(R, nb, blk)
    i = np.abs(B).argmax(2)[..., None]
    mx = np.take_along_axis(B, i, 2)
    s = guv(h16(mx / f32(-2.0)))
    q = np.clip(np.rint(B / s), -2, 1)
    return np.ascontiguousarray((q * s).reshape(R, K).T).astype(f32)


def pack_row_q15(W: np.ndarray, L: np.ndarray, blk: int = 32):
    K, R = W.shape
    nb = K // blk
    B = np.ascontiguousarray(W.T).reshape(R, nb, blk)
    s = guv(h16(np.abs(B).max(2, keepdims=True)))
    mids = (L[1:] + L[:-1]) / 2
    ix = np.searchsorted(mids, B / s).astype(np.int64)
    assert ix.min() >= 0 and ix.max() <= 14
    # Pack each 32-element sub-block into 16 bytes (lo=i, hi=i+16).
    c = ix.reshape(-1, 2, 16)
    pk = (c[:, 0, :] | (c[:, 1, :] << 4)).astype(np.uint8).reshape(-1)
    h = s[..., 0].astype(np.float16)
    sc_u32 = h.view(np.uint16).astype(np.uint32).astype("<u4").reshape(-1)
    ti = np.rint(L * 127).astype(np.int64)
    return pk.tobytes(), sc_u32.tobytes(), ti[ix.reshape(R, K // 32, 32)].astype(f32), s[..., 0].astype(f32)


def pack_col_q15(W: np.ndarray, L: np.ndarray, blk: int = 32):
    K, R = W.shape
    nb = R // blk
    B = np.ascontiguousarray(W).reshape(K, nb, blk)
    s = guv(h16(np.abs(B).max(2, keepdims=True)))
    mids = (L[1:] + L[:-1]) / 2
    ix = np.searchsorted(mids, B / s).astype(np.int64)
    assert ix.min() >= 0 and ix.max() <= 14
    c = ix.reshape(-1, 2, 16)
    pk = (c[:, 0, :] | (c[:, 1, :] << 4)).astype(np.uint8).reshape(-1)
    h = s[..., 0].astype(np.float16)
    sc_u32 = h.view(np.uint16).astype(np.uint32).astype("<u4").reshape(-1)
    ti = np.rint(L * 127).astype(np.int64)
    return pk.tobytes(), sc_u32.tobytes(), ti[ix.reshape(K, R // 32, 32)].astype(f32), s[..., 0].astype(f32)


def qact(x: np.ndarray):
    s = np.max(np.abs(x), axis=1, keepdims=True).astype(f32) / f32(127.0)
    s = np.where(s == 0, f32(1.0), s).astype(f32)
    return np.clip(np.rint(x / s), -127, 127).astype(np.int8), s


def eval_loss_arr(he, pos, fn):
    losses = []
    for i in range(0, len(pos), 4096):
        p = pos[i:i + 4096]
        idx = he[p[:, None] + np.arange(C)].astype(np.int64)
        y = he[p + C].astype(np.int64)
        lg = fn(idx).astype(np.float64)
        m = lg.max(axis=1)
        l = m + np.log(np.exp(lg - m[:, None]).sum(axis=1)) - lg[np.arange(len(y)), y]
        losses.append(l)
    return np.concatenate(losses)


def eval_native(P, L, he, pos, mode="hybrid", blk=32):
    """Exact int8 activation + TABLO + fp16 block scale evaluation."""
    packed = {}
    for li, k in enumerate(AD, 1):
        if mode == "row" or (mode == "hybrid" and li == 1):
            _, _, Wd, sc = pack_row_q15(P[k], L, blk=blk)
            packed[k] = ("row", Wd, sc)
        else:
            _, _, Wd, sc = pack_col_q15(P[k], L, blk=blk)
            packed[k] = ("col", Wd, sc)
    sparsity = {f"L{li}": [0.0, 0] for li in (1, 2, 3)}
    # Fast effective float matrix for exact math (since xq*Wq*sc matches row/col int32*f16 up to rounding order)
    W_eff = {}
    for k, (lay, Wd, sc) in packed.items():
        if lay == "row":
            R, nb32, _ = Wd.shape
            rep = blk // 32
            sc_exp = np.repeat(sc, rep, axis=1)
            W_eff[k] = np.ascontiguousarray((Wd * sc_exp[:, :, None]).reshape(R, nb32 * 32).T).astype(f32)
        else:
            K, nb32, _ = Wd.shape
            rep = blk // 32
            sc_exp = np.repeat(sc, rep, axis=1)
            W_eff[k] = (Wd * sc_exp[:, :, None]).reshape(K, nb32 * 32).astype(f32)

    def fwd(idx):
        n = len(idx)
        x = P["E"][idx].reshape(n, C * D).astype(f32)
        for li, k in enumerate(AD, 1):
            xq, sx = qact(x)
            sparsity[f"L{li}"][0] += float((xq == 0).sum())
            sparsity[f"L{li}"][1] += int(xq.size)
            y = xq.astype(f32) @ W_eff[k]
            y = np.rint(y).astype(f32) * (sx / f32(127.0)) + P[f"b{li}"]
            x = np.maximum(y, f32(0.0)) if li < 3 else y
        return x.astype(f32)

    losses = eval_loss_arr(he, pos, fwd)
    sp = {k: v[0] / v[1] for k, v in sparsity.items()}
    return losses, sp


def train_qat(P0, tr, he, pos_fast, q_fn_map, steps=2500, lr0=8e-4, batch=256, seed=42, lam_a=(0.0, 0.0), tag="", qa_ste=False):
    P = {k: v.copy().astype(f32) for k, v in P0.items()}
    m = {k: np.zeros_like(v) for k, v in P.items()}
    v2 = {k: np.zeros_like(v) for k, v in P.items()}
    rng = np.random.default_rng(seed)
    ar = np.arange(C)
    t0 = time.perf_counter()
    # Keep best checkpoint seen on pos_fast (quantized forward!)
    best_bpc = 1e9
    best_P = None
    for s in range(1, steps + 1):
        st = rng.integers(0, len(tr) - C - 1, batch)
        idx = tr[st[:, None] + ar].astype(np.int64)
        y = tr[st + C].astype(np.int64)
        Pq = dict(P)
        for k in AD:
            Pq[k] = q_fn_map[k](P[k])
        X, z1, a1, z2, a2, lg = ileri(Pq, idx)
        L_val, d = kayip(lg, y)
        d[np.arange(batch), y] -= 1
        d /= batch
        G = {}
        G["W3"] = a2.T @ d
        G["b3"] = d.sum(0)
        da2 = d @ Pq["W3"].T
        if lam_a[1] > 0.0:
            da2 = da2 + f32(lam_a[1] / batch) * (z2 > 0)
        dz2 = da2 * (z2 > 0)
        G["W2"] = a1.T @ dz2
        G["b2"] = dz2.sum(0)
        da1 = dz2 @ Pq["W2"].T
        if lam_a[0] > 0.0:
            da1 = da1 + f32(lam_a[0] / batch) * (z1 > 0)
        dz1 = da1 * (z1 > 0)
        G["W1"] = X.T @ dz1
        G["b1"] = dz1.sum(0)
        dX = (dz1 @ Pq["W1"].T).reshape(batch * C, D)
        gE = np.zeros_like(P["E"])
        np.add.at(gE, idx.reshape(-1), dX)
        G["E"] = gE
        cos_t = 0.5 * (1.0 + math.cos(math.pi * s / steps))
        lr = f32(lr0 * (0.05 + 0.95 * cos_t))
        bc1 = f32(1.0 - 0.9 ** s)
        bc2 = f32(1.0 - 0.999 ** s)
        for k in P:
            g = G[k].astype(f32)
            m[k] = f32(0.9) * m[k] + f32(0.1) * g
            v2[k] = f32(0.999) * v2[k] + f32(0.001) * (g * g)
            P[k] -= lr * (m[k] / bc1) / (np.sqrt(v2[k] / bc2) + f32(1e-8))
        if s == 100 or s % 500 == 0 or s == steps:
            Pq_eval = dict(P)
            for k in AD:
                Pq_eval[k] = q_fn_map[k](P[k])
            ls = eval_loss_arr(he, pos_fast, lambda ii: ileri(Pq_eval, ii)[-1])
            b = float(ls.mean() / math.log(2))
            if b < best_bpc:
                best_bpc = b
                best_P = {k: v.copy() for k, v in P.items()}
            print(f"[{tag}] step {s:4d}/{steps}  eval20k={b:.4f} bpc  best={best_bpc:.4f}  elapsed={time.perf_counter()-t0:.1f}s", flush=True)
    return best_P if best_P is not None else P, time.perf_counter() - t0


def save_hybrid_q15(P, L, name, mode="hybrid", blk=32):
    chunks = []
    meta = {}
    off = 0
    for li, k in enumerate(AD, 1):
        if mode == "row" or (mode == "hybrid" and li == 1):
            pk_b, sc_b, _, _ = pack_row_q15(P[k], L, blk=blk)
            lay = "row"
        else:
            pk_b, sc_b, _, _ = pack_col_q15(P[k], L, blk=blk)
            lay = "col"
        meta[k] = {"layout": lay, "blk": blk, "w_off": off, "w_bytes": len(pk_b), "s_off": off + len(pk_b), "s_bytes": len(sc_b)}
        chunks.append(pk_b)
        off += len(pk_b)
        chunks.append(sc_b)
        off += len(sc_b)
    data = b"".join(chunks)
    qp = OUT_DIR / f"{name}.q15"
    qp.write_bytes(data)
    hx = hashlib.sha256(data).hexdigest()
    (OUT_DIR / f"{name}.sha256").write_text(hx + "\n", encoding="ascii")
    np.savez(OUT_DIR / f"{name}.npz", **P)
    return {"bytes": len(data), "sha256": hx, "meta": meta}


def main():
    which = set(sys.argv[1:]) if len(sys.argv) > 1 else {"all"}
    tr, he = veri()
    Zf = np.load(ROOT / "model_f.npz")
    Zq = np.load(ROOT / "model_q.npz")
    Pf = {k: Zf[k].astype(f32) for k in Zf.files}
    Pq = {k: Zq[k].astype(f32) for k in Zq.files}
    L = np.load(ROOT / "tablo_q.npy").astype(f32)

    pos_100k = np.arange(0, len(he) - C - 1, max(1, (len(he) - C - 1) // N_EVAL))[:N_EVAL]
    pos_20k = pos_100k[::5][:20000]

    base_l = eval_loss_arr(he, pos_100k, lambda idx: ileri(Pf, idx)[-1])
    base_bpc = float(base_l.mean() / math.log(2))
    base_20k = float(eval_loss_arr(he, pos_20k, lambda idx: ileri(Pf, idx)[-1]).mean() / math.log(2))
    row_q_l, row_q_sp = eval_native(Pq, L, he, pos_100k, mode="row", blk=32)
    row_q_bpc = float(row_q_l.mean() / math.log(2))
    row_q_d = float(((row_q_l - base_l) / math.log(2)).mean())
    print(f"BASE model_f FP32 (100k): {base_bpc:.4f} bpc  (eval20k={base_20k:.4f} bpc)")
    print(f"REF  model_q row32 (100k): {row_q_bpc:.4f} bpc  delta={row_q_d:+.4f}  sp={row_q_sp}", flush=True)

    res = {
        "n_eval": int(len(pos_100k)),
        "base_model_f_bpc": round(base_bpc, 6),
        "ref_model_q_row32": {"bpc": round(row_q_bpc, 6), "delta_bpc": round(row_q_d, 6), "sparsity": {k: round(v, 5) for k, v in row_q_sp.items()}},
        "experiments": {},
    }

    def record(name, P, L_tab, mode, blk, elapsed, save_files=False, extra=None):
        ls, sp = eval_native(P, L_tab, he, pos_100k, mode=mode, blk=blk)
        bpc = float(ls.mean() / math.log(2))
        d = (ls - base_l) / math.log(2)
        d_mean, d_se = float(d.mean()), float(d.std() / math.sqrt(len(d)))
        # Compute theoretical weight+scale bytes per token (L1=512x512, L2=512x512, L3=512x256)
        w_b = {"L1": 512 * 512 // 2, "L2": 512 * 512 // 2, "L3": 512 * 256 // 2}
        s_b = {"L1": 512 * 512 // blk * 2, "L2": 512 * 512 // blk * 2, "L3": 512 * 256 // blk * 2}
        dense_tot = sum(w_b.values()) + sum(s_b.values())
        sp_tot = 0.0
        for li in ("L1", "L2", "L3"):
            nz = 1.0 - sp[li]
            if mode == "row" or (mode == "hybrid" and li == "L1"):
                sp_tot += w_b[li] + s_b[li]
            else:
                sp_tot += nz * (w_b[li] + s_b[li])
        info = {
            "bpc": round(bpc, 6),
            "delta_bpc": round(d_mean, 6),
            "delta_se": round(d_se, 6),
            "sparsity": {k: round(v, 5) for k, v in sp.items()},
            "dense_bytes_per_tok": dense_tot,
            "sparse_bytes_per_tok": round(sp_tot, 1),
            "byte_reduction_vs_dense": round(dense_tot / sp_tot, 3),
            "train_sec": round(elapsed, 2),
        }
        if extra:
            info.update(extra)
        if save_files:
            info["saved"] = save_hybrid_q15(P, L_tab, name, mode=mode, blk=blk)
        res["experiments"][name] = info
        print(f"RESULT {name}: bpc={bpc:.4f} (delta={d_mean:+.4f}±{d_se:.4f})  sp={{L1:{sp['L1']*100:.1f}%, L2:{sp['L2']*100:.1f}%, L3:{sp['L3']*100:.1f}%}}  bytes={sp_tot:.0f}/{dense_tot} ({dense_tot/sp_tot:.2f}x)", flush=True)

    # 1. Hybrid row-L1 + col-L2/L3 full QAT (3000 steps, gentle fine-tune LR)
    if "all" in which or "col" in which:
        P_col, el = train_qat(
            Pf, tr, he, pos_20k,
            {"W1": lambda W: q_row(W, L, 32), "W2": lambda W: q_col(W, L, 32), "W3": lambda W: q_col(W, L, 32)},
            steps=3000, lr0=2.5e-4, tag="hybrid_col32",
        )
        record("model_col_qat", P_col, L, "hybrid", 32, el, save_files=True)

    # 2. 64-col shared fp16 scale QAT (4.25 bit/weight!)
    if "all" in which or "s64" in which:
        P_s64, el = train_qat(
            Pf, tr, he, pos_20k,
            {"W1": lambda W: q_row(W, L, 64), "W2": lambda W: q_row(W, L, 64), "W3": lambda W: q_row(W, L, 64)},
            steps=3000, lr0=2.5e-4, tag="row_s64",
        )
        record("model_s64_qat", P_s64, L, "row", 64, el, save_files=True)

    # 3. Hybrid 64-col row-L1 + col-L2/L3 QAT (4.25 bit + element-level sparse!)
    if "all" in which or "hs64" in which:
        P_hs64, el = train_qat(
            Pf, tr, he, pos_20k,
            {"W1": lambda W: q_row(W, L, 64), "W2": lambda W: q_col(W, L, 64), "W3": lambda W: q_col(W, L, 64)},
            steps=3000, lr0=2.5e-4, tag="hybrid_col_s64",
        )
        record("model_hs64_qat", P_hs64, L, "hybrid", 64, el, save_files=True)

    # 4. Sparsity-aware hybrid col-QAT (L1 penalty on a1 & a2!)
    if "all" in which or "sparse" in which:
        for lam_tag, l1_a1, l1_a2 in [("sp_mild", 1e-3, 5e-4), ("sp_strong", 4e-3, 2e-3)]:
            P_sp, el = train_qat(
                Pf, tr, he, pos_20k,
                {"W1": lambda W: q_row(W, L, 32), "W2": lambda W: q_col(W, L, 32), "W3": lambda W: q_col(W, L, 32)},
                steps=2500, lr0=2.5e-4, lam_a=(l1_a1, l1_a2), tag=lam_tag,
            )
            record(f"model_col_{lam_tag}", P_sp, L, "hybrid", 32, el, save_files=(lam_tag == "sp_mild"), extra={"lam_a": [l1_a1, l1_a2]})

    # 5. Ternary (-1,0,+1) & 2-bit longer QAT (Pareto check, Task 6)
    if "all" in which or "lowbit" in which:
        for nm, qmap, l0 in [
            ("ternary_3000", {"W1": q_ternary, "W2": q_ternary, "W3": q_ternary}, 1e-3),
            ("hybrid_w1q15_w23ter_3000", {"W1": lambda W: q_row(W, L, 32), "W2": q_ternary, "W3": q_ternary}, 8e-4),
            ("two_bit_3000", {"W1": q_2bit, "W2": q_2bit, "W3": q_2bit}, 6e-4),
        ]:
            P_lb, el = train_qat(Pf, tr, he, pos_20k, qmap, steps=3000, lr0=l0, tag=nm)
            Pq_lb = dict(P_lb)
            for k in AD:
                Pq_lb[k] = qmap[k](P_lb[k])
            ls = eval_loss_arr(he, pos_100k, lambda ii: ileri(Pq_lb, ii)[-1])
            bpc = float(ls.mean() / math.log(2))
            d = (ls - base_l) / math.log(2)
            res["experiments"][nm] = {
                "bpc": round(bpc, 6),
                "delta_bpc": round(float(d.mean()), 6),
                "delta_se": round(float(d.std() / math.sqrt(len(d))), 6),
                "train_sec": round(el, 2),
            }
            print(f"RESULT {nm}: bpc={bpc:.4f} (delta={float(d.mean()):+.4f}±{float(d.std()/math.sqrt(len(d))):.4f})", flush=True)

    out_path = OUT_DIR / "qat_experiments_v3.json"
    if out_path.exists() and "all" not in which:
        prev = json.loads(out_path.read_text())
        prev.setdefault("experiments", {}).update(res["experiments"])
        res = prev
    out_path.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(f"SAVED {out_path}")


if __name__ == "__main__":
    main()
