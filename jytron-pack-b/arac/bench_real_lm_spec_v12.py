#!/usr/bin/env python3
"""End-to-end speculative decoding + real held-out BPC using trained Jytron char-LM weights.

Uses real trained weights (`/tmp/jy_models/model{,_f,_q}.npz`), real `ortak.veri()` train/val splits
(strictly train-only draft table, zero leakage), and the real `libjy_rt_x86.so` AVX-512 VNNI kernels
(`s32+half` and `s64+half`, exact `-7..+7` split-16 nibble encoding with `15` reserved invalid).

NOTE: On the local 2-core Intel Xeon host (L1d=48 KiB, L2=1.3 MiB, L3=54 MiB), the 2.5 MiB FP32 /
0.332 MiB s64+half model sits entirely inside L2/L3 cache, so timings reflect compute/dispatch
throughput rather than cold-DRAM streaming.
"""
from __future__ import annotations

import ctypes
import json
import os
import sys
import time
from pathlib import Path

for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
          "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = "1"

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
np_dir = ROOT / "sonuc" / "_arena_numpy"
if np_dir.is_dir():
    sys.path.insert(0, str(np_dir))

import numpy as np
import jy_rt
from ortak import C, D, H, V, veri

OUT_JSON = ROOT / "sonuc" / "real_lm_spec_v12_x86_64.json"
MODELS_DIR = Path("/tmp/jy_models")


JY_TAB_S8 = np.array([-127, -98, -76, -58, -41, -26, -13, 0,
                        13,  26,  41,  58,  76,  98, 127], dtype=np.float32)
JY_LEVELS = JY_TAB_S8 / np.float32(127.0)
JY_MIDS = (JY_LEVELS[1:] + JY_LEVELS[:-1]) * np.float32(0.5)


def pack_split16_codes(codes_0_14: np.ndarray) -> np.ndarray:
    """Pack uint8 codes in 0..14 into Jytron split-16 nibble bytes (15 reserved invalid)."""
    c = codes_0_14.astype(np.int32).reshape(-1, 32)
    assert ((c >= 0) & (c <= 14)).all(), "code outside 0..14"
    return ((c[:, 16:] << 4) | c[:, :16]).astype(np.uint8).reshape(-1)


def quantize_weight_jy(W: np.ndarray, blk: int) -> tuple[np.ndarray, np.ndarray]:
    """Exact Jytron non-uniform TABLO (codes 0..14) quantization with fp16 per-block absmax scale.
    Matches `jy_rt_x86.c` JY_TAB_S8/JY_TAB_U8 and `nicem.q_t15` exactly.
    """
    R, K = W.shape
    assert K % blk == 0
    Wb = W.astype(np.float32).reshape(R, K // blk, blk)
    amax = np.max(np.abs(Wb), axis=2)
    sc_f16 = np.where(amax > 0, amax, np.float32(1.0)).astype(np.float16)
    sc_f32 = np.where(sc_f16.astype(np.float32) == 0, np.float32(1.0), sc_f16.astype(np.float32))
    codes = np.searchsorted(JY_MIDS, Wb / sc_f32[:, :, None])
    packed = pack_split16_codes(codes.reshape(-1))
    sc_u16 = sc_f16.view(np.uint16).reshape(-1)
    return packed, sc_u16


def qact_i8(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-row int8 activation quantization (matching eval_speculative.py)."""
    mx = np.max(np.abs(x), axis=1, keepdims=True).astype(np.float32)
    sx = np.where(mx > 0, mx / np.float32(127.0), np.float32(1.0)).astype(np.float32)
    xq = np.clip(np.rint(x / sx), -127, 127).astype(np.int8)
    return xq, sx


def load_jy_model(npz_path: Path, blk: int) -> dict:
    """Load trained model .npz and pack W1.T, W2.T, W3.T as (R, K) row-major for jy_rt."""
    d = np.load(npz_path)
    # Note: in ortak/egitim, forward is x @ W1 + b1, so W1 is (in=512, out=512) -> transpose to (out, in).
    layers = []
    fp32_bytes = 0
    jy_bytes = 0
    for li, wk in enumerate(("W1", "W2", "W3"), 1):
        W_t = np.ascontiguousarray(d[wk].T.astype(np.float32))
        R, K = W_t.shape
        packed, sc_u16 = quantize_weight_jy(W_t, blk)
        fp32_bytes += W_t.nbytes
        jy_bytes += packed.nbytes + sc_u16.nbytes
        layers.append({
            "W_f32": W_t,
            "b": np.ascontiguousarray(d[f"b{li}"].astype(np.float32)),
            "packed": np.ascontiguousarray(packed),
            "sc_u16": np.ascontiguousarray(sc_u16),
            "R": R,
            "K": K,
            "y_buf_1": np.zeros(R, dtype=np.int32),
            "y_buf_8": np.zeros(8 * R, dtype=np.int32),
        })
        layers[-1]["p_u8"] = layers[-1]["packed"].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
        layers[-1]["p_u16"] = layers[-1]["sc_u16"].ctypes.data_as(ctypes.POINTER(ctypes.c_uint16))
        layers[-1]["p_y1"] = layers[-1]["y_buf_1"].ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
        layers[-1]["p_y8"] = layers[-1]["y_buf_8"].ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
    return {
        "E": np.ascontiguousarray(d["E"].astype(np.float32)),
        "layers": layers,
        "blk": blk,
        "fp32_bytes": fp32_bytes,
        "jy_bytes": jy_bytes,
    }


def forward_fp32_batch(m: dict, ctx_batch: np.ndarray) -> np.ndarray:
    n = ctx_batch.shape[0]
    x = m["E"][ctx_batch].reshape(n, C * D)
    for li, lay in enumerate(m["layers"]):
        y = x @ lay["W_f32"].T + lay["b"]
        x = np.maximum(y, 0.0) if li < 2 else y
    return x


def forward_jy_batch(m: dict, ctx_batch: np.ndarray, lib) -> np.ndarray:
    """Runs real libjy_rt_x86.so matvec4 / matmul4 (s32+half or s64+half) on B in 1..8."""
    B = int(ctx_batch.shape[0])
    blk = int(m["blk"])
    x = m["E"][ctx_batch].reshape(B, C * D)
    for li, lay in enumerate(m["layers"]):
        xq, sx = qact_i8(x)
        xq = np.ascontiguousarray(xq)
        xp = xq.ctypes.data_as(ctypes.POINTER(ctypes.c_int8))
        R, K = lay["R"], lay["K"]
        if B == 1:
            rc = lib.jy_rt_matvec(lay["p_u8"], xp, lay["p_u16"], lay["p_y1"], R, K, blk)
            assert rc == 0
            y_i32 = lay["y_buf_1"].reshape(1, R)
        else:
            rc = lib.jy_rt_matmul(lay["p_u8"], xp, lay["p_u16"], lay["p_y8"], R, K, B, blk)
            assert rc == 0
            y_i32 = lay["y_buf_8"][:B * R].reshape(B, R)
        y = y_i32.astype(np.float32) * (sx / np.float32(127.0)) + lay["b"]
        x = np.maximum(y, np.float32(0.0)) if li < 2 else y
    return x


def eval_bpc(logits: np.ndarray, targets: np.ndarray) -> float:
    mx = np.max(logits, axis=1, keepdims=True)
    lse = mx[:, 0] + np.log(np.sum(np.exp(logits - mx), axis=1))
    nll = lse - logits[np.arange(len(targets)), targets]
    return float(np.mean(nll) / np.log(2.0))


def build_ngram_draft(tr: np.ndarray, slice_len: int = 2_000_000) -> tuple[dict, dict, dict, int]:
    """Train-only 4-gram/3-gram/2-gram argmax draft tables (zero leakage)."""
    s = tr[:slice_len]
    b0 = s[:-3].astype(np.uint64)
    b1 = s[1:-2].astype(np.uint64)
    b2 = s[2:-1].astype(np.uint64)
    nxt = s[3:].astype(np.uint64)

    def top_table(keys, max_entries):
        pair = (keys << 8) | nxt
        u, cnt = np.unique(pair, return_counts=True)
        # Sort by key asc, count desc so first occurrence per key is argmax!
        k_u = u >> 8
        tok_u = (u & 0xFF).astype(np.int32)
        order = np.lexsort((-cnt, k_u))
        k_s, t_s, c_s = k_u[order], tok_u[order], cnt[order]
        first = np.empty(len(k_s), dtype=bool)
        first[0] = True
        first[1:] = k_s[1:] != k_s[:-1]
        fk, ft, fc = k_s[first], t_s[first], c_s[first]
        if len(fk) > max_entries:
            keep = np.argpartition(-fc, max_entries)[:max_entries]
            fk, ft = fk[keep], ft[keep]
        return dict(zip(fk.tolist(), ft.tolist()))

    t4 = top_table((b0 << 16) | (b1 << 8) | b2, 250_000)
    t3 = top_table((b1 << 8) | b2, 50_000)
    t2 = top_table(b2, 256)
    vals, cnts = np.unique(s, return_counts=True)
    fb = int(vals[np.argmax(cnts)])
    return t4, t3, t2, fb


def draft_next(ctx: list[int], t4, t3, t2, fb: int) -> int:
    b0, b1, b2 = ctx[-3], ctx[-2], ctx[-1]
    v = t4.get((b0 << 16) | (b1 << 8) | b2)
    if v is not None:
        return v
    v = t3.get((b1 << 8) | b2)
    if v is not None:
        return v
    return t2.get(b2, fb)


def run_spec_experiment(m: dict, lib, va: np.ndarray, t4, t3, t2, fb: int, n_steps: int = 512, start: int = 64):
    """Compares B=1 greedy vs speculative K=3 (B=4), K=4 (B=5), K=7 (B=8) on real validation prompt."""
    prompt = [int(x) for x in va[start - C:start]]

    # 1. Ground-truth B=1 greedy (pure jy_rt AVX-512 VNNI)
    ctx_list = list(prompt)
    # Warmup
    cb = np.empty((1, C), dtype=np.int64)
    for _ in range(8):
        cb[0] = ctx_list[-C:]
        _ = forward_jy_batch(m, cb, lib)

    ref_toks = []
    t0 = time.perf_counter()
    for _ in range(n_steps):
        cb[0] = ctx_list[-C:]
        lg = forward_jy_batch(m, cb, lib)
        nxt = int(np.argmax(lg[0]))
        ref_toks.append(nxt)
        ctx_list.append(nxt)
    dt_b1 = (time.perf_counter() - t0) * 1000.0
    ms_b1 = dt_b1 / n_steps

    # Also measure FP32 B=1 reference wall-clock on same n_steps
    ctx_f = list(prompt)
    f_toks = []
    t0 = time.perf_counter()
    for _ in range(n_steps):
        cb[0] = ctx_f[-C:]
        lg = forward_fp32_batch(m, cb)
        nxt = int(np.argmax(lg[0]))
        f_toks.append(nxt)
        ctx_f.append(nxt)
    dt_f32 = (time.perf_counter() - t0) * 1000.0
    ms_f32 = dt_f32 / n_steps

    # 2. Speculative decoding for K in (3, 4, 7) -> B in (4, 5, 8)
    spec_res = {}
    for K_d in (3, 4, 7):
        B = K_d + 1
        ctx_s = list(prompt)
        out = []
        rounds = 0
        accepted_draft = 0
        total_draft = 0
        t_draft = 0.0
        t_verify = 0.0
        cb_b = np.empty((B, C), dtype=np.int64)
        # Warmup
        for j in range(B):
            cb_b[j] = ctx_s[-C:]
        _ = forward_jy_batch(m, cb_b, lib)

        while len(out) < n_steps:
            td0 = time.perf_counter()
            tmp = list(ctx_s)
            drafts = []
            for _ in range(K_d):
                dtok = draft_next(tmp, t4, t3, t2, fb)
                drafts.append(dtok)
                tmp.append(dtok)
            for j in range(B):
                cb_b[j] = tmp[len(ctx_s) - C + j:len(ctx_s) + j]
            t_draft += (time.perf_counter() - td0) * 1000.0

            tv0 = time.perf_counter()
            lg = forward_jy_batch(m, cb_b, lib)
            preds = np.argmax(lg, axis=1)
            t_verify += (time.perf_counter() - tv0) * 1000.0

            rounds += 1
            n_acc = 0
            for j in range(K_d):
                if int(preds[j]) == drafts[j]:
                    out.append(drafts[j])
                    ctx_s.append(drafts[j])
                    n_acc += 1
                else:
                    out.append(int(preds[j]))
                    ctx_s.append(int(preds[j]))
                    break
            else:
                out.append(int(preds[K_d]))
                ctx_s.append(int(preds[K_d]))
            accepted_draft += n_acc
            total_draft += K_d
            if len(out) > n_steps:
                out = out[:n_steps]

        exact = (out == ref_toks)
        assert exact, f"SPEC K={K_d} mismatch vs B=1 greedy!"
        e2e_ms = (t_draft + t_verify) / n_steps
        spec_res[f"B{B}_K{K_d}"] = {
            "exact_match": exact,
            "n_steps": n_steps,
            "rounds": rounds,
            "tpv": round(n_steps / rounds, 3),
            "draft_accept_rate": round(accepted_draft / total_draft, 4),
            "draft_ms_per_tok": round(t_draft / n_steps, 4),
            "verify_ms_per_tok": round(t_verify / n_steps, 4),
            "verify_ms_per_round": round(t_verify / rounds, 4),
            "e2e_ms_per_tok": round(e2e_ms, 4),
            "speedup_vs_jy_b1": round(ms_b1 / e2e_ms, 3),
            "speedup_vs_fp32_b1": round(ms_f32 / e2e_ms, 3),
        }

    # Check exact agreement ratio between FP32 greedy and jy_rt greedy
    fp32_match = sum(a == b for a, b in zip(ref_toks, f_toks))
    return {
        "fp32_b1_ms_per_tok": round(ms_f32, 4),
        "jy_b1_ms_per_tok": round(ms_b1, 4),
        "jy_b1_speedup_vs_fp32": round(ms_f32 / ms_b1, 3),
        "fp32_vs_jy_greedy_match": f"{fp32_match}/{n_steps}",
        "prompt_text": bytes(prompt).decode("ascii", "replace"),
        "gen_jy_sample": bytes(ref_toks[:160]).decode("ascii", "replace"),
        "spec": spec_res,
    }


def main():
    lib = jy_rt._load_lib()
    assert lib is not None, "libjy_rt_x86.so unavailable"
    print(f"Backend: {jy_rt.simd_name()} (simd_level={lib.jy_rt_simd_level()})")
    tr, va = veri()
    print(f"Data: train={len(tr):,} B, val={len(va):,} B")
    t0 = time.perf_counter()
    t4, t3, t2, fb = build_ngram_draft(tr, 2_000_000)
    print(f"Train-only draft table built in {(time.perf_counter()-t0)*1000:.1f} ms "
          f"(4g={len(t4):,}, 3g={len(t3):,}, 2g={len(t2)})")

    # Held-out teacher-forced BPC on 16,384 consecutive val bytes
    n_bpc = 16384
    bpc_start = C
    ctx_all = np.lib.stride_tricks.sliding_window_view(va[bpc_start - C:bpc_start + n_bpc - 1], C)
    tgt_all = va[bpc_start:bpc_start + n_bpc].astype(np.int64)

    report = {
        "backend": jy_rt.simd_name(),
        "note": "x86_64 Xeon 2-core L3=54 MiB holds the entire 2.5 MiB FP32 / 0.332 MiB s64+half model in cache (compute-bound, NOT cold-DRAM).",
        "bpc_eval_bytes": n_bpc,
        "draft_train_bytes": 2_000_000,
        "models": {},
    }

    for tag, fname in [("model_fp32_trained", "model.npz"),
                       ("model_f_trained", "model_f.npz"),
                       ("model_q_qat", "model_q.npz")]:
        p = MODELS_DIR / fname
        if not p.exists():
            print(f"SKIP {p} (missing)")
            continue
        entry = {}
        # FP32 BPC once
        m32 = load_jy_model(p, 64)
        lgs_f = []
        for i in range(0, n_bpc, 256):
            lgs_f.append(forward_fp32_batch(m32, ctx_all[i:i + 256]))
        entry["fp32_bpc"] = round(eval_bpc(np.vstack(lgs_f), tgt_all), 4)
        entry["fp32_weight_bytes"] = m32["fp32_bytes"]

        for blk in (32, 64):
            m = load_jy_model(p, blk)
            # jy_rt BPC via B=8 batched matmul4
            lgs_j = []
            for i in range(0, n_bpc, 8):
                lgs_j.append(forward_jy_batch(m, ctx_all[i:i + 8], lib))
            bpc_j = eval_bpc(np.vstack(lgs_j), tgt_all)
            spec = run_spec_experiment(m, lib, va, t4, t3, t2, fb, n_steps=512, start=64)
            key = f"s{blk}_half"
            entry[key] = {
                "bpc": round(bpc_j, 4),
                "bpc_delta_vs_fp32": round(bpc_j - entry["fp32_bpc"], 4),
                "jy_weight_scale_bytes": m["jy_bytes"],
                "compression": round(m["fp32_bytes"] / m["jy_bytes"], 2),
                **spec,
            }
            print(f"\n[{tag} / {key}] size={m['fp32_bytes']/1024:.0f}->{m['jy_bytes']/1024:.0f} KiB "
                  f"({m['fp32_bytes']/m['jy_bytes']:.2f}x) BPC={bpc_j:.4f} (FP32={entry['fp32_bpc']:.4f}, "
                  f"d={bpc_j - entry['fp32_bpc']:+.4f})")
            print(f"  B=1: FP32={spec['fp32_b1_ms_per_tok']:.4f}ms  jy={spec['jy_b1_ms_per_tok']:.4f}ms "
                  f"({spec['jy_b1_speedup_vs_fp32']:.2f}x)  match_fp32={spec['fp32_vs_jy_greedy_match']}")
            for sk, sv in spec["spec"].items():
                print(f"  {sk}: EXACT={sv['exact_match']} tpv={sv['tpv']} acc={sv['draft_accept_rate']:.3f} "
                      f"e2e={sv['e2e_ms_per_tok']:.4f}ms ({sv['speedup_vs_jy_b1']:.2f}x vs jy B1, "
                      f"{sv['speedup_vs_fp32_b1']:.2f}x vs FP32 B1)")
            if blk == 64:
                print(f"  sample: {repr(spec['gen_jy_sample'][:90])}")
        report["models"][tag] = entry

    OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved {OUT_JSON}")


if __name__ == "__main__":
    main()
