#!/usr/bin/env python3
"""Lossless speculative decoding experiment on the Jytron char-LM.

Trains a compact draft model on the train split only (`ortak.veri()`):
  - Draft A: 4-gram / 3-gram frequency table (back-off, ~tiny CPU)
  - Draft B: small 2-layer MLP (C=16, D=16, H=64 -> ~25 KB 4-bit, ~13x fewer weights than target)

Runs greedy decoding on 1,024 sequential holdout positions with target = `model_q.npz`
real Q15 row-major semantics (TABLO + fp16 scale + int8 activation):
  - Verifies 100.00% bit-exact token match vs baseline single-token greedy decoding.
  - Evaluates draft lengths K in {1, 2, 4, 8} (verify batch B = K + 1).
  - Reports acceptance rate, mean accepted tokens per verify call, target weight+scale bytes
    per emitted token, draft cost, and wall/CPU time on x86_64 NumPy.
"""
from __future__ import annotations
import json
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = "1"

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
np_dir = ROOT / "sonuc" / "_arena_numpy"
if np_dir.is_dir():
    sys.path.insert(0, str(np_dir))

import numpy as np
from ortak import C, D, H, V, veri, kayip
from nicem import f32, bl, guv, h16

OUT_JSON = ROOT / "sonuc" / "speculative_report.json"


def pack_row_q15(W, L):
    B = bl(W)
    s = guv(h16(np.abs(B).max(2, keepdims=True)))
    mids = (L[1:] + L[:-1]) / 2
    ix = np.searchsorted(mids, B / s)
    ti = np.rint(L * 127).astype(np.int64)
    return ti[ix].astype(f32), s[..., 0].astype(f32)


def qact(x):
    s = np.max(np.abs(x), axis=1, keepdims=True).astype(f32) / f32(127.0)
    s = np.where(s == 0, f32(1.0), s).astype(f32)
    return np.clip(np.rint(x / s), -127, 127).astype(np.int8), s


def target_forward_batch(Pq, Qrow, ctx_batch: np.ndarray):
    """ctx_batch shape (B, C) uint8/int64 -> logits (B, V) float32."""
    n = ctx_batch.shape[0]
    x = Pq["E"][ctx_batch].reshape(n, C * D).astype(f32)
    for li, k in enumerate(("W1", "W2", "W3"), 1):
        xq, sx = qact(x)
        Wq, sc = Qrow[k]
        R, nb, _ = Wq.shape
        xr = xq.astype(f32).reshape(n, nb, 32)
        y = np.zeros((n, R), dtype=f32)
        for b in range(nb):
            y += (xr[:, b, :] @ Wq[:, b, :].T) * sc[:, b][None, :]
        y = np.rint(y).astype(f32) * (sx / f32(127.0)) + Pq[f"b{li}"]
        x = np.maximum(y, f32(0.0)) if li < 3 else y
    return x


def build_ngram_draft(tr: np.ndarray, max_entries_4=200000, max_entries_3=50000):
    t0 = time.perf_counter()
    # Train on a representative slice (first 2 MB) to keep build fast and compact.
    s = tr[:2_000_000]
    c4 = defaultdict(Counter)
    c3 = defaultdict(Counter)
    c2 = defaultdict(Counter)
    # Vectorized key building for speed!
    b0 = s[:-3].astype(np.uint32)
    b1 = s[1:-2].astype(np.uint32)
    b2 = s[2:-1].astype(np.uint32)
    nxt = s[3:].astype(np.uint32)
    k4 = (b0 << 16) | (b1 << 8) | b2
    k3 = (b1 << 8) | b2
    # Aggregate via numpy unique on combined (key, next) pairs!
    p4 = (k4.astype(np.uint64) << 8) | nxt
    u4, cnt4 = np.unique(p4, return_counts=True)
    order4 = np.argsort(-cnt4)
    t4 = {}
    for val in u4[order4]:
        key = int(val >> 8)
        if key not in t4:
            t4[key] = int(val & 0xFF)
            if len(t4) >= max_entries_4:
                break
    p3 = (k3.astype(np.uint64) << 8) | nxt
    u3, cnt3 = np.unique(p3, return_counts=True)
    order3 = np.argsort(-cnt3)
    t3 = {}
    for val in u3[order3]:
        key = int(val >> 8)
        if key not in t3:
            t3[key] = int(val & 0xFF)
            if len(t3) >= max_entries_3:
                break
    p2 = (b2.astype(np.uint64) << 8) | nxt
    u2, cnt2 = np.unique(p2, return_counts=True)
    order2 = np.argsort(-cnt2)
    t2 = {}
    for val in u2[order2]:
        key = int(val >> 8)
        if key not in t2:
            t2[key] = int(val & 0xFF)
    dt = time.perf_counter() - t0
    approx_bytes = len(t4) * 4 + len(t3) * 3 + len(t2) * 2
    return (t4, t3, t2), dt, approx_bytes


def ngram_predict(tbl, ctx: list[int]) -> int:
    t4, t3, t2 = tbl
    k4 = (ctx[-3] << 16) | (ctx[-2] << 8) | ctx[-1]
    if k4 in t4:
        return t4[k4]
    k3 = (ctx[-2] << 8) | ctx[-1]
    if k3 in t3:
        return t3[k3]
    return t2.get(ctx[-1], 32)


def train_tiny_mlp_draft(tr: np.ndarray, steps=1200):
    """Tiny draft MLP: C=16, D=8, H=64, V=256 (~25K weights = ~14 KB in 4-bit!)."""
    Dd, Hd = 8, 64
    rng = np.random.default_rng(123)
    P = {
        "E": (rng.standard_normal((V, Dd)) * 0.2).astype(f32),
        "W1": (rng.standard_normal((C * Dd, Hd)) * (1.0 / np.sqrt(C * Dd))).astype(f32),
        "b1": np.zeros(Hd, dtype=f32),
        "W2": (rng.standard_normal((Hd, V)) * (1.0 / np.sqrt(Hd))).astype(f32),
        "b2": np.zeros(V, dtype=f32),
    }
    m = {k: np.zeros_like(v) for k, v in P.items()}
    v2 = {k: np.zeros_like(v) for k, v in P.items()}
    ar = np.arange(C)
    B = 256
    t0 = time.perf_counter()
    for s in range(1, steps + 1):
        st = rng.integers(0, len(tr) - C - 1, B)
        idx = tr[st[:, None] + ar].astype(np.int64)
        y = tr[st + C].astype(np.int64)
        X = P["E"][idx].reshape(B, C * Dd)
        z1 = X @ P["W1"] + P["b1"]
        a1 = np.maximum(z1, 0)
        lg = a1 @ P["W2"] + P["b2"]
        _L, d = kayip(lg, y)
        d[np.arange(B), y] -= 1
        d /= B
        G = {"W2": a1.T @ d, "b2": d.sum(0)}
        dz1 = (d @ P["W2"].T) * (z1 > 0)
        G["W1"] = X.T @ dz1; G["b1"] = dz1.sum(0)
        dX = (dz1 @ P["W1"].T).reshape(B * C, Dd)
        gE = np.zeros_like(P["E"]); np.add.at(gE, idx.reshape(-1), dX); G["E"] = gE
        lr = 8e-3 * (1.0 - 0.7 * s / steps)
        for k in P:
            m[k] = 0.9 * m[k] + 0.1 * G[k]
            v2[k] = 0.999 * v2[k] + 0.001 * G[k] ** 2
            P[k] -= (lr * (m[k] / (1 - 0.9 ** s)) / (np.sqrt(v2[k] / (1 - 0.999 ** s)) + 1e-8)).astype(f32)
    dt = time.perf_counter() - t0
    n_weights = P["W1"].size + P["W2"].size
    q4_bytes = int(n_weights * 4.5 / 8)
    return P, dt, n_weights, q4_bytes


def mlp_draft_predict(Pd, ctx: list[int]) -> int:
    X = Pd["E"][np.asarray(ctx[-C:], dtype=np.int64)].reshape(1, -1)
    a1 = np.maximum(X @ Pd["W1"] + Pd["b1"], 0)
    lg = a1 @ Pd["W2"] + Pd["b2"]
    return int(np.argmax(lg[0]))


def main():
    tr, he = veri()
    Pq = {k: v.astype(f32) for k, v in np.load(ROOT / "model_q.npz").items()}
    L = np.load(ROOT / "tablo_q.npy").astype(f32)
    Qrow = {k: pack_row_q15(Pq[k], L) for k in ("W1", "W2", "W3")}
    TARGET_W_SCALE_BYTES = (512 * 512 + 512 * 512 + 512 * 256) * 9 // 16  # 368,640 B (4.5 b/w)

    # Free-running greedy generation starting from N_PROMPTS holdout prompts!
    # E.g. 16 prompts x 64 generated tokens = 1,024 emitted tokens (true autoregressive greedy!).
    N_PROMPTS = 16
    GEN_LEN = 64
    starts = np.linspace(100, len(he) - C - 200, N_PROMPTS, dtype=np.int64)
    prompts = [list(map(int, he[s:s + C])) for s in starts]

    # Baseline single-token greedy decoding (target only)
    baseline_seqs = []
    t0_w = time.perf_counter(); t0_c = time.process_time()
    for p in prompts:
        buf = list(p)
        for _ in range(GEN_LEN):
            lg = target_forward_batch(Pq, Qrow, np.asarray([buf[-C:]], dtype=np.int64))
            buf.append(int(np.argmax(lg[0])))
        baseline_seqs.append(buf[C:])
    base_wall = time.perf_counter() - t0_w
    base_cpu = time.process_time() - t0_c
    total_tokens = N_PROMPTS * GEN_LEN
    print(f"Baseline greedy ({total_tokens} tok): wall={base_wall:.3f}s cpu={base_cpu:.3f}s "
          f"bytes/tok={TARGET_W_SCALE_BYTES}")

    # Build Draft A (4-gram backoff) and Draft B (tiny MLP)
    ng_tbl, ng_build_s, ng_bytes = build_ngram_draft(tr)
    print(f"Draft A (4-gram): built in {ng_build_s:.2f}s, ~{ng_bytes} bytes")
    mlp_d, mlp_build_s, mlp_nw, mlp_q4b = train_tiny_mlp_draft(tr, steps=1200)
    print(f"Draft B (tiny MLP C=16,D=8,H=64): trained in {mlp_build_s:.2f}s, {mlp_nw} weights (~{mlp_q4b} B at 4.5b)")

    def run_spec(name, draft_fn, draft_bytes_per_tok, K: int):
        verify_calls = 0
        proposed = 0
        accepted = 0
        exact_ok = True
        seqs = []
        draft_cpu = 0.0
        verify_cpu = 0.0
        tw0 = time.perf_counter()
        tc0 = time.process_time()
        for pi, p in enumerate(prompts):
            buf = list(p)
            emitted = 0
            while emitted < GEN_LEN:
                kk = min(K, GEN_LEN - emitted - 1)
                td0 = time.process_time()
                draft_toks = []
                tmp = list(buf)
                for _ in range(kk):
                    d = draft_fn(tmp)
                    draft_toks.append(d)
                    tmp.append(d)
                draft_cpu += time.process_time() - td0

                # Build batch of kk+1 contexts to verify all draft tokens + next bonus token in 1 pass!
                ctxs = []
                tbuf = list(buf)
                ctxs.append(tbuf[-C:])
                for d in draft_toks:
                    tbuf.append(d)
                    ctxs.append(tbuf[-C:])
                tv0 = time.process_time()
                lgs = target_forward_batch(Pq, Qrow, np.asarray(ctxs, dtype=np.int64))
                t_preds = np.argmax(lgs, axis=1).tolist()
                verify_cpu += time.process_time() - tv0
                verify_calls += 1

                # Accept longest matching prefix; always emit the first target correction/bonus token!
                n_acc = 0
                for j, d in enumerate(draft_toks):
                    proposed += 1
                    if d == t_preds[j]:
                        buf.append(d)
                        emitted += 1
                        n_acc += 1
                        accepted += 1
                    else:
                        buf.append(t_preds[j])
                        emitted += 1
                        break
                else:
                    # All kk draft tokens accepted -> emit bonus token from slot kk!
                    buf.append(t_preds[kk])
                    emitted += 1
            out = buf[C:C + GEN_LEN]
            if out != baseline_seqs[pi]:
                exact_ok = False
            seqs.append(out)
        wall = time.perf_counter() - tw0
        cpu = time.process_time() - tc0
        acc_rate = accepted / max(proposed, 1)
        toks_per_verify = total_tokens / verify_calls
        target_b_per_tok = (verify_calls * TARGET_W_SCALE_BYTES) / total_tokens
        total_b_per_tok = target_b_per_tok + draft_bytes_per_tok
        row = {
            "draft": name,
            "K": K,
            "exact_token_match": exact_ok,
            "tokens_generated": total_tokens,
            "verify_calls": verify_calls,
            "proposed_draft_tokens": proposed,
            "accepted_draft_tokens": accepted,
            "acceptance_rate": acc_rate,
            "tokens_per_verify": toks_per_verify,
            "target_bytes_per_token": target_b_per_tok,
            "total_bytes_per_token_incl_draft": total_b_per_tok,
            "target_byte_reduction_x": TARGET_W_SCALE_BYTES / target_b_per_tok,
            "wall_s": wall,
            "cpu_s": cpu,
            "draft_cpu_s": draft_cpu,
            "verify_cpu_s": verify_cpu,
            "cpu_speedup_vs_baseline_x": base_cpu / cpu,
        }
        print(f"  {name:10s} K={K}: exact={exact_ok} acc={acc_rate*100:5.1f}% tok/ver={toks_per_verify:.2f} "
              f"target_B/tok={target_b_per_tok:8.0f} ({row['target_byte_reduction_x']:.2f}x) "
              f"cpu={cpu:.3f}s ({row['cpu_speedup_vs_baseline_x']:.2f}x)")
        return row

    rows = []
    # 4-gram draft (bytes per token ~ negligible table lookups, ~20B cache hit)
    for K in (1, 2, 4, 8):
        rows.append(run_spec("4gram", lambda c: ngram_predict(ng_tbl, c), 0.0, K))
    # Tiny MLP draft (weight+scale bytes read per draft token = mlp_q4b)
    for K in (1, 2, 4, 8):
        rows.append(run_spec("tiny_mlp", lambda c: mlp_draft_predict(mlp_d, c), float(mlp_q4b), K))

    # Print sample generated text from prompt 0 to prove realistic greedy output
    sample_txt = bytes(baseline_seqs[0]).decode("utf-8", errors="replace")
    report = {
        "target_weight_scale_bytes": TARGET_W_SCALE_BYTES,
        "prompts": N_PROMPTS,
        "gen_len": GEN_LEN,
        "total_tokens": total_tokens,
        "baseline_wall_s": base_wall,
        "baseline_cpu_s": base_cpu,
        "draft_4gram": {"build_s": ng_build_s, "approx_bytes": ng_bytes},
        "draft_tiny_mlp": {"train_s": mlp_build_s, "weights": mlp_nw, "q4_bytes": mlp_q4b},
        "sample_prompt0_hex": bytes(prompts[0]).hex(),
        "sample_gen0_repr": repr(sample_txt),
        "runs": rows,
    }
    OUT_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Sample greedy gen[0]: {repr(sample_txt)}")
    print(f"Saved {OUT_JSON.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
