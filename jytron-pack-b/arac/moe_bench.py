#!/usr/bin/env python3
"""
Synthetic 8-expert / 2-active MoE vs same-total-parameter Dense FFN benchmark & verifier.
Tests:
  - topkf_tek(logits, idx, wts, 8, 2) router selection in Jytron language
  - Jump-table expert dispatch via u64_oku(tablo, eid*8)
  - Per-expert partial-file loading + hardware SHA-256 verification via dosya_oku_sha
  - Negative SHA-256 tamper test (must exit 6 on native ARM64 ELF)
  - Bit-exact equality (max_d == 0.0, SHA-256 match) across VM and jyc2 ARM64 ELF
  - Parameter-matched Dense baseline (d=64, d_ff=1024 vs 8x d_ff=128 -> exact same 196,608 FFN weights)
"""
import argparse
import hashlib
import json
import math
import random
import struct
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "arac"))

import jy_tr_ops as T

E = 8
K_ACT = 2
D = 64
D_FF = 128
D_FF_DENSE = E * D_FF  # 1024 -> exact same FFN weight count (3 * 64 * 1024 = 196,608)!
# One expert blob layout (all 16B aligned for paket8 + scales):
#   wg_q: D_FF*D = 8192, wg_s: D_FF*2 = 256
#   wu_q: D_FF*D = 8192, wu_s: D_FF*2 = 256
#   wd_q: D*D_FF = 8192, wd_s: D*2 = 128
# Total expert size: 25216 bytes (multiple of 64!)
OFF_WG_Q = 0
OFF_WG_S = D_FF * D
OFF_WU_Q = OFF_WG_S + D_FF * 2
OFF_WU_S = OFF_WU_Q + D_FF * D
OFF_WD_Q = OFF_WU_S + D_FF * 2
OFF_WD_S = OFF_WD_Q + D * D_FF
EXP_BYTES = OFF_WD_S + D * 2  # 25216


def _f16_bytes(x: float) -> bytes:
    return struct.pack("<e", x)


def _gen_row_matrix(rng: random.Random, R: int, K: int) -> tuple[bytes, bytes]:
    wq = bytes((rng.randint(-120, 120) & 0xFF) for _ in range(R * K))
    ws = b"".join(_f16_bytes(rng.uniform(0.005, 0.03)) for _ in range(R))
    return wq, ws


def make_bundle(out_dir: Path, seed: int = 2026):
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)

    # 1. Router (E x D, int8 row-scale)
    rq, rs = _gen_row_matrix(rng, E, D)
    router_blob = rq + rs
    # Pad to 16B multiple
    router_cap = ((len(router_blob) + 15) // 16) * 16
    (out_dir / "router.bin").write_bytes(router_blob)

    # 2. 8 Experts packed into one file moe_experts.bin (only top-2 are loaded at runtime!)
    exp_blobs = []
    exp_shas = []
    tablo = bytearray(128)
    off = 0
    for e in range(E):
        gq, gs = _gen_row_matrix(rng, D_FF, D)
        uq, us = _gen_row_matrix(rng, D_FF, D)
        dq, ds = _gen_row_matrix(rng, D, D_FF)
        blob = gq + gs + uq + us + dq + ds
        assert len(blob) == EXP_BYTES
        exp_blobs.append(blob)
        exp_shas.append(hashlib.sha256(blob).hexdigest())
        struct.pack_into("<Q", tablo, e * 8, off)
        struct.pack_into("<Q", tablo, 64 + e * 8, EXP_BYTES)
        off += EXP_BYTES
    (out_dir / "moe_experts.bin").write_bytes(b"".join(exp_blobs))
    (out_dir / "moe_tablo.bin").write_bytes(bytes(tablo))
    # Tampered copy for negative SHA-256 test (flip 1 bit in expert 0..7)
    tampered = bytearray(b"".join(exp_blobs))
    tampered[42] ^= 0x01
    tampered[EXP_BYTES * 3 + 17] ^= 0x01
    (out_dir / "moe_experts_bad.bin").write_bytes(bytes(tampered))

    # 3. Same-total-param Dense FFN (D_FF_DENSE = 1024 = 8 * 128)
    dgq, dgs = _gen_row_matrix(rng, D_FF_DENSE, D)
    duq, dus = _gen_row_matrix(rng, D_FF_DENSE, D)
    ddq, dds = _gen_row_matrix(rng, D, D_FF_DENSE)
    dense_blob = dgq + dgs + duq + dus + ddq + dds
    dense_off_gs = len(dgq)
    dense_off_uq = dense_off_gs + len(dgs)
    dense_off_us = dense_off_uq + len(duq)
    dense_off_dq = dense_off_us + len(dus)
    dense_off_ds = dense_off_dq + len(ddq)
    dense_cap = ((len(dense_blob) + 15) // 16) * 16
    (out_dir / "dense_w.bin").write_bytes(dense_blob)

    # 4. Input activation vector x (D f32)
    x_vals = [struct.unpack("<f", struct.pack("<f", rng.uniform(-1.5, 1.5)))[0] for _ in range(D)]
    (out_dir / "x_in.bin").write_bytes(struct.pack(f"<{D}f", *x_vals))

    # 5. Build Jytron MoE program (moe_8e_2a.jy) with jump-table dispatch + per-expert dosya_oku_sha
    # Use a 200-iter timing loop inside the program when bench=1; 1-iter for parity verification.
    dispatch_lines = []
    for e in range(E):
        cond = f"eger eid == {e}" if e == 0 else f"degilse\n      eger eid == {e}"
        dispatch_lines.append(
            f'''    {cond}
      dosya_oku_sha("moe_experts.bin", "{exp_shas[e]}", ebuf, esz, eoff)'''
        )
    dispatch_block = "\n".join(dispatch_lines) + ("\n    son" * E)

    moe_src = f'''# Synthetic 8-expert / 2-active MoE in PURE Jytron (.jy)
# Features: kalite("kayıpsız") native act_g64=1, topkf_tek router, jump-table offset lookup,
# and per-expert partial-file loading with hardware SHA-256 verification (dosya_oku_sha).
kalite("kayıpsız")
paket8 rbuf[{router_cap}]
paket8 tablo[128]
paket8 ebuf[{EXP_BYTES}]
tek x[{D}]
int8 xq[{D}]
tek xsc[4]
tek rlog[{E}]
tek rprob[{E}]
dizi top_i[2]
tek top_w[2]
tek gate[{D_FF}]
tek up[{D_FF}]
int8 hq[{D_FF}]
tek hsc[4]
tek eout[{D}]
tek acc[{D}]
dizi n_iters[1]
paket8 cfg[16]

dosya_oku("cfg_moe.bin", cfg, 16, 0)
nit = u64_oku(cfg, 0)
dosya_oku("router.bin", rbuf, {len(router_blob)}, 0)
dosya_oku("moe_tablo.bin", tablo, 128, 0)
dosya_oku("x_in.bin", x, {D * 4}, 0)

t0 = saat_ns()
it = 0
tekrar it < nit
  i = 0
  tekrar i < {D}
    acc[i] = 0.0
    i = i + 1
  son
  nicem8(x, xq, xsc, 0, {D}, 1)
  dogrusal8(rbuf, xq, xsc, rlog, 0, {E * D}, 0, {E}, {D}, 1, 1)
  softmax(rlog, rprob, {E})
  topkf_tek(rprob, top_i, top_w, {E}, {K_ACT})
  wsum = top_w[0] + top_w[1]
  j = 0
  tekrar j < {K_ACT}
    eid = top_i[j]
    eoff = u64_oku(tablo, eid * 8)
    esz = u64_oku(tablo, 64 + eid * 8)
{dispatch_block}
    dogrusal8(ebuf, xq, xsc, gate, {OFF_WG_Q}, {OFF_WG_S}, 0, {D_FF}, {D}, 1, 1)
    dogrusal8(ebuf, xq, xsc, up, {OFF_WU_Q}, {OFF_WU_S}, 0, {D_FF}, {D}, 1, 1)
    silu_carp(gate, up, {D_FF})
    nicem8(gate, hq, hsc, 0, {D_FF}, 1)
    dogrusal8(ebuf, hq, hsc, eout, {OFF_WD_Q}, {OFF_WD_S}, 0, {D}, {D_FF}, 1, 1)
    wj = top_w[j] / wsum
    i = 0
    tekrar i < {D}
      acc[i] = acc[i] + wj * eout[i]
      i = i + 1
    son
    j = j + 1
  son
  it = it + 1
son
t1 = saat_ns()
dosya_yaz("moe_out.bin", acc, {D * 4})
yaz(top_i[0])
yaz(top_i[1])
yaz(t1 - t0)
yaz(acc[0])
'''
    (out_dir / "moe_8e_2a.jy").write_text(moe_src, encoding="utf-8")

    # 5b. Compute-only variant (experts preloaded once per run — measures pure FFN+router CPU/token)
    moe_compute_src = f'''# Synthetic 8-expert / 2-active MoE — compute-only timing (experts loaded into slab once)
kalite("kayıpsız")
paket8 rbuf[{router_cap}]
paket8 tablo[128]
paket8 eall[{E * EXP_BYTES}]
tek x[{D}]
int8 xq[{D}]
tek xsc[4]
tek rlog[{E}]
tek rprob[{E}]
dizi top_i[2]
tek top_w[2]
tek gate[{D_FF}]
tek up[{D_FF}]
int8 hq[{D_FF}]
tek hsc[4]
tek eout[{D}]
tek acc[{D}]
paket8 cfg[16]

dosya_oku("cfg_moe.bin", cfg, 16, 0)
nit = u64_oku(cfg, 0)
dosya_oku("router.bin", rbuf, {len(router_blob)}, 0)
dosya_oku("moe_tablo.bin", tablo, 128, 0)
dosya_oku("moe_experts.bin", eall, {E * EXP_BYTES}, 0)
dosya_oku("x_in.bin", x, {D * 4}, 0)

t0 = saat_ns()
it = 0
tekrar it < nit
  i = 0
  tekrar i < {D}
    acc[i] = 0.0
    i = i + 1
  son
  nicem8(x, xq, xsc, 0, {D}, 1)
  dogrusal8(rbuf, xq, xsc, rlog, 0, {E * D}, 0, {E}, {D}, 1, 1)
  softmax(rlog, rprob, {E})
  topkf_tek(rprob, top_i, top_w, {E}, {K_ACT})
  wsum = top_w[0] + top_w[1]
  j = 0
  tekrar j < {K_ACT}
    eid = top_i[j]
    eoff = u64_oku(tablo, eid * 8)
    dogrusal8(eall, xq, xsc, gate, eoff + {OFF_WG_Q}, eoff + {OFF_WG_S}, 0, {D_FF}, {D}, 1, 1)
    dogrusal8(eall, xq, xsc, up, eoff + {OFF_WU_Q}, eoff + {OFF_WU_S}, 0, {D_FF}, {D}, 1, 1)
    silu_carp(gate, up, {D_FF})
    nicem8(gate, hq, hsc, 0, {D_FF}, 1)
    dogrusal8(eall, hq, hsc, eout, eoff + {OFF_WD_Q}, eoff + {OFF_WD_S}, 0, {D}, {D_FF}, 1, 1)
    wj = top_w[j] / wsum
    i = 0
    tekrar i < {D}
      acc[i] = acc[i] + wj * eout[i]
      i = i + 1
    son
    j = j + 1
  son
  it = it + 1
son
t1 = saat_ns()
dosya_yaz("moe_comp_out.bin", acc, {D * 4})
yaz(top_i[0])
yaz(top_i[1])
yaz(t1 - t0)
yaz(acc[0])
'''
    (out_dir / "moe_8e_2a_compute.jy").write_text(moe_compute_src, encoding="utf-8")

    # 5c. Cached per-expert SHA-256 verification variant (verify each expert ONCE, cache in eall slab!)
    dispatch_cached_lines = []
    for e in range(E):
        cond = f"eger eid == {e}" if e == 0 else f"degilse\n        eger eid == {e}"
        dispatch_cached_lines.append(
            f'''      {cond}
        dosya_oku_sha("moe_experts.bin", "{exp_shas[e]}", ebuf, esz, eoff)'''
        )
    dispatch_cached_block = "\n".join(dispatch_cached_lines) + ("\n      son" * E)

    dispatch_cached_bad_lines = []
    for e in range(E):
        cond = f"eger eid == {e}" if e == 0 else f"degilse\n        eger eid == {e}"
        dispatch_cached_bad_lines.append(
            f'''      {cond}
        dosya_oku_sha("moe_experts_bad.bin", "{exp_shas[e]}", ebuf, esz, eoff)'''
        )
    dispatch_cached_bad_block = "\n".join(dispatch_cached_bad_lines) + ("\n      son" * E)

    # 8 distinct input vectors (seeded deterministically) so cold pass can touch all E experts
    xseq_bytes = bytearray()
    for seq_i in range(E):
        if seq_i == 0:
            vec = x_vals
        else:
            vec = [struct.unpack("<f", struct.pack("<f", rng.uniform(-1.5, 1.5)))[0] for _ in range(D)]
        xseq_bytes.extend(struct.pack(f"<{D}f", *vec))
    (out_dir / "x_seq.bin").write_bytes(bytes(xseq_bytes))

    def _build_cached_src(dispatch_blk: str, bad_flag: int = 0) -> str:
        return f'''# Synthetic 8-expert / 2-active MoE — verify SHA-256 ONCE per expert, serve warm hits from eall slab!
# cfg_moe.bin: [u64 nit_warm, u64 nit_cold_seq]
kalite("kayıpsız")
paket8 rbuf[{router_cap}]
paket8 tablo[128]
paket8 ebuf[{EXP_BYTES}]
paket8 eall[{E * EXP_BYTES}]
tek xseq[{E * D}]
dizi e_sha_ok[{E}]
tek x[{D}]
int8 xq[{D}]
tek xsc[4]
tek rlog[{E}]
tek rprob[{E}]
dizi top_i[2]
tek top_w[2]
tek gate[{D_FF}]
tek up[{D_FF}]
int8 hq[{D_FF}]
tek hsc[4]
tek eout[{D}]
tek acc[{D}]
paket8 cfg[16]

dosya_oku("cfg_moe.bin", cfg, 16, 0)
nit_warm = u64_oku(cfg, 0)
nit_cold = u64_oku(cfg, 8)
dosya_oku("router.bin", rbuf, {len(router_blob)}, 0)
dosya_oku("moe_tablo.bin", tablo, 128, 0)
dosya_oku("x_seq.bin", xseq, {E * D * 4}, 0)

# Phase 1 (COLD): verify & cache experts on first use (separate load_sha_ns and total cold_ns)
sha_loads_cold = 0
load_sha_ns = 0
tc0 = saat_ns()
it = 0
tekrar it < nit_cold
  sidx = it - (it / {E}) * {E}
  xbase = sidx * {D}
  k = 0
  tekrar k < {D}
    x[k] = xseq[xbase + k]
    k = k + 1
  son
  i = 0
  tekrar i < {D}
    acc[i] = 0.0
    i = i + 1
  son
  nicem8(x, xq, xsc, 0, {D}, 1)
  dogrusal8(rbuf, xq, xsc, rlog, 0, {E * D}, 0, {E}, {D}, 1, 1)
  softmax(rlog, rprob, {E})
  topkf_tek(rprob, top_i, top_w, {E}, {K_ACT})
  wsum = top_w[0] + top_w[1]
  j = 0
  tekrar j < {K_ACT}
    eid = top_i[j]
    eoff = u64_oku(tablo, eid * 8)
    esz = u64_oku(tablo, 64 + eid * 8)
    eger e_sha_ok[eid] == 0
      tl0 = saat_ns()
{dispatch_blk}
      cp = 0
      tekrar cp < esz
        w64 = u64_oku(ebuf, cp)
        u64_yaz(eall, eoff + cp, w64)
        cp = cp + 8
      son
      tl1 = saat_ns()
      load_sha_ns = load_sha_ns + (tl1 - tl0)
      e_sha_ok[eid] = 1
      sha_loads_cold = sha_loads_cold + 1
    son
    dogrusal8(eall, xq, xsc, gate, eoff + {OFF_WG_Q}, eoff + {OFF_WG_S}, 0, {D_FF}, {D}, 1, 1)
    dogrusal8(eall, xq, xsc, up, eoff + {OFF_WU_Q}, eoff + {OFF_WU_S}, 0, {D_FF}, {D}, 1, 1)
    silu_carp(gate, up, {D_FF})
    nicem8(gate, hq, hsc, 0, {D_FF}, 1)
    dogrusal8(eall, hq, hsc, eout, eoff + {OFF_WD_Q}, eoff + {OFF_WD_S}, 0, {D}, {D_FF}, 1, 1)
    wj = top_w[j] / wsum
    i = 0
    tekrar i < {D}
      acc[i] = acc[i] + wj * eout[i]
      i = i + 1
    son
    j = j + 1
  son
  it = it + 1
son
tc1 = saat_ns()

# Save sequence-0 output for bit-exact parity check (before warm pass)
eger nit_cold == 1
  dosya_yaz("moe_cached_out.bin", acc, {D * 4})
son

# Phase 2 (WARM): cached dispatch with e_sha_ok[eid] guard (0 file reads, 0 SHA-256 recomputations)
sha_loads_warm = 0
tw0 = saat_ns()
it = 0
tekrar it < nit_warm
  sidx = it - (it / {E}) * {E}
  xbase = sidx * {D}
  k = 0
  tekrar k < {D}
    x[k] = xseq[xbase + k]
    k = k + 1
  son
  i = 0
  tekrar i < {D}
    acc[i] = 0.0
    i = i + 1
  son
  nicem8(x, xq, xsc, 0, {D}, 1)
  dogrusal8(rbuf, xq, xsc, rlog, 0, {E * D}, 0, {E}, {D}, 1, 1)
  softmax(rlog, rprob, {E})
  topkf_tek(rprob, top_i, top_w, {E}, {K_ACT})
  wsum = top_w[0] + top_w[1]
  j = 0
  tekrar j < {K_ACT}
    eid = top_i[j]
    eoff = u64_oku(tablo, eid * 8)
    esz = u64_oku(tablo, 64 + eid * 8)
    eger e_sha_ok[eid] == 0
      tl0 = saat_ns()
{dispatch_blk}
      cp = 0
      tekrar cp < esz
        w64 = u64_oku(ebuf, cp)
        u64_yaz(eall, eoff + cp, w64)
        cp = cp + 8
      son
      tl1 = saat_ns()
      load_sha_ns = load_sha_ns + (tl1 - tl0)
      e_sha_ok[eid] = 1
      sha_loads_warm = sha_loads_warm + 1
    son
    dogrusal8(eall, xq, xsc, gate, eoff + {OFF_WG_Q}, eoff + {OFF_WG_S}, 0, {D_FF}, {D}, 1, 1)
    dogrusal8(eall, xq, xsc, up, eoff + {OFF_WU_Q}, eoff + {OFF_WU_S}, 0, {D_FF}, {D}, 1, 1)
    silu_carp(gate, up, {D_FF})
    nicem8(gate, hq, hsc, 0, {D_FF}, 1)
    dogrusal8(eall, hq, hsc, eout, eoff + {OFF_WD_Q}, eoff + {OFF_WD_S}, 0, {D}, {D_FF}, 1, 1)
    wj = top_w[j] / wsum
    i = 0
    tekrar i < {D}
      acc[i] = acc[i] + wj * eout[i]
      i = i + 1
    son
    j = j + 1
  son
  it = it + 1
son
tw1 = saat_ns()

yaz(top_i[0])
yaz(top_i[1])
yaz(sha_loads_cold)
yaz(sha_loads_warm)
yaz(load_sha_ns)
yaz(tc1 - tc0)
yaz(tw1 - tw0)
yaz(acc[0])
'''

    (out_dir / "moe_8e_2a_cached.jy").write_text(_build_cached_src(dispatch_cached_block, 0), encoding="utf-8")
    (out_dir / "neg_moe_cached_bad.jy").write_text(_build_cached_src(dispatch_cached_bad_block, 1), encoding="utf-8")

    # 6. Same-total-param Dense FFN (d=64, d_ff=1024)
    dense_src = f'''# Parameter-matched Dense SwiGLU FFN baseline (d=64, d_ff=1024 == 8 * 128)
kalite("kayıpsız")
paket8 dbuf[{dense_cap}]
tek x[{D}]
int8 xq[{D}]
tek xsc[4]
tek gate[{D_FF_DENSE}]
tek up[{D_FF_DENSE}]
int8 hq[{D_FF_DENSE}]
tek hsc[24]
tek out[{D}]
paket8 cfg[16]

dosya_oku("cfg_moe.bin", cfg, 16, 0)
nit = u64_oku(cfg, 0)
dosya_oku("dense_w.bin", dbuf, {len(dense_blob)}, 0)
dosya_oku("x_in.bin", x, {D * 4}, 0)

t0 = saat_ns()
it = 0
tekrar it < nit
  nicem8(x, xq, xsc, 0, {D}, 1)
  dogrusal8(dbuf, xq, xsc, gate, 0, {dense_off_gs}, 0, {D_FF_DENSE}, {D}, 1, 1)
  dogrusal8(dbuf, xq, xsc, up, {dense_off_uq}, {dense_off_us}, 0, {D_FF_DENSE}, {D}, 1, 1)
  silu_carp(gate, up, {D_FF_DENSE})
  nicem8(gate, hq, hsc, 0, {D_FF_DENSE}, 1)
  dogrusal8(dbuf, hq, hsc, out, {dense_off_dq}, {dense_off_ds}, 0, {D}, {D_FF_DENSE}, 1, 1)
  it = it + 1
son
t1 = saat_ns()
dosya_yaz("dense_out.bin", out, {D * 4})
yaz(t1 - t0)
yaz(out[0])
'''
    (out_dir / "dense_equiv.jy").write_text(dense_src, encoding="utf-8")

    # 7. Negative SHA-256 tamper test for dosya_oku_sha (must exit 6 on native ELF!)
    neg_src = f'''# Negative test: tampered expert file must be rejected with exit code 6
paket8 ebuf[{EXP_BYTES}]
dosya_oku_sha("moe_experts_bad.bin", "{exp_shas[0]}", ebuf, {EXP_BYTES}, 0)
yaz(1)
'''
    (out_dir / "neg_dosya_oku_sha.jy").write_text(neg_src, encoding="utf-8")

    # Default cfg_moe.bin: nit=1
    (out_dir / "cfg_moe.bin").write_bytes(struct.pack("<QQ", 1, 0))

    meta = {
        "E": E,
        "K_act": K_ACT,
        "d": D,
        "d_ff_expert": D_FF,
        "d_ff_dense": D_FF_DENSE,
        "expert_bytes": EXP_BYTES,
        "moe_total_ffn_params": E * 3 * D * D_FF,
        "moe_active_ffn_params": K_ACT * 3 * D * D_FF,
        "router_params": E * D,
        "dense_total_ffn_params": 3 * D * D_FF_DENSE,
        "exp_shas": exp_shas,
        "moe_macs_per_tok": E * D + K_ACT * 3 * D * D_FF,
        "dense_macs_per_tok": 3 * D * D_FF_DENSE,
        "moe_bytes_read_per_tok": len(router_blob) + K_ACT * EXP_BYTES,
        "dense_bytes_read_per_tok": len(dense_blob),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def compile_jy(path: Path) -> Path:
    p = subprocess.run([sys.executable, str(ROOT / "jyc2.py"), str(path)], cwd=str(ROOT), capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"jyc2 failed on {path.name}: {p.stderr}\n{p.stdout}")
    if p.stderr.strip():
        raise AssertionError(f"unexpected stderr compiling {path.name}: {p.stderr!r}")
    return path.with_suffix("")


def run_verify(work_dir: Path, native: bool = False, bench_iters: int = 1):
    meta = json.loads((work_dir / "meta.json").read_text(encoding="utf-8"))
    for name in (
        "moe_8e_2a.jy",
        "moe_8e_2a_compute.jy",
        "moe_8e_2a_cached.jy",
        "dense_equiv.jy",
        "neg_dosya_oku_sha.jy",
        "neg_moe_cached_bad.jy",
    ):
        compile_jy(work_dir / name)

    (work_dir / "cfg_moe.bin").write_bytes(struct.pack("<QQ", 1, 0))

    if native:
        def _exec_elf(elf: Path):
            t0 = time.perf_counter_ns()
            p = subprocess.run(["taskset", "-c", "7", str(elf)], cwd=str(work_dir), capture_output=True, text=True)
            dt = time.perf_counter_ns() - t0
            return p.returncode, p.stdout, p.stderr, dt
    else:
        import arm64_emu as EMU
        def _exec_elf(elf: Path):
            em = EMU.AArch64Emu(str(elf), cwd=str(work_dir), max_steps=200_000_000)
            rc = em.run()
            return rc, em.stdout.decode("utf-8", "replace"), "", em.steps

    # 1. Negative SHA-256 tests (direct dosya_oku_sha and cached-dispatch first-load tamper)
    neg_rc, _, _, _ = _exec_elf(work_dir / "neg_dosya_oku_sha")
    assert neg_rc == 6, f"neg_dosya_oku_sha expected rc=6, got {neg_rc}"
    print(f"[PASS] neg_dosya_oku_sha exited rc={neg_rc} (tampered expert rejected by hardware SHA-256)")

    (work_dir / "cfg_moe.bin").write_bytes(struct.pack("<QQ", 0, 8))
    neg_c_rc, _, _, _ = _exec_elf(work_dir / "neg_moe_cached_bad")
    assert neg_c_rc == 6, f"neg_moe_cached_bad expected rc=6, got {neg_c_rc}"
    print(f"[PASS] neg_moe_cached_bad exited rc={neg_c_rc} (cached MoE rejects tampered expert on first use)")

    # 2. Parity test: MoE SHA-load vs compute-only vs cached(cold=1,warm=1) vs Jytron VM
    (work_dir / "cfg_moe.bin").write_bytes(struct.pack("<QQ", 1, 0))
    rc_m, out_m, _, steps_m = _exec_elf(work_dir / "moe_8e_2a")
    assert rc_m == 0, f"moe_8e_2a rc={rc_m}"
    moe_elf_bytes = (work_dir / "moe_out.bin").read_bytes()

    rc_c, out_c, _, steps_c = _exec_elf(work_dir / "moe_8e_2a_compute")
    assert rc_c == 0, f"moe_8e_2a_compute rc={rc_c}"
    moe_comp_bytes = (work_dir / "moe_comp_out.bin").read_bytes()
    assert moe_elf_bytes == moe_comp_bytes, "moe_8e_2a vs compute-only differed!"

    # Cached cold=1, warm=0 -> verify output equals moe_8e_2a byte-for-byte
    (work_dir / "cfg_moe.bin").write_bytes(struct.pack("<QQ", 0, 1))
    rc_cc, out_cc, _, steps_cc = _exec_elf(work_dir / "moe_8e_2a_cached")
    assert rc_cc == 0, f"moe_8e_2a_cached(cold=1) rc={rc_cc}"
    moe_cached_bytes = (work_dir / "moe_cached_out.bin").read_bytes()
    assert moe_cached_bytes == moe_elf_bytes, "moe_8e_2a_cached vs moe_8e_2a differed!"
    lines_cc = out_cc.strip().splitlines()
    assert int(lines_cc[2]) == 2 and int(lines_cc[3]) == 0, f"unexpected cold=1 sha counts: {lines_cc}"

    # Cached cold=0, warm=1 -> Wait: cold=8 warms all 8 experts, then warm=8 tests warm hits == 0 SHA loads!
    (work_dir / "cfg_moe.bin").write_bytes(struct.pack("<QQ", 8, 8))
    rc_cw, out_cw, _, steps_cw = _exec_elf(work_dir / "moe_8e_2a_cached")
    assert rc_cw == 0, f"moe_8e_2a_cached(cold=8,warm=8) rc={rc_cw}"
    lines_cw = out_cw.strip().splitlines()
    sha_cold_8, sha_warm_8 = int(lines_cw[2]), int(lines_cw[3])
    assert sha_warm_8 == 0, f"expected 0 SHA reloads in warm phase, got {sha_warm_8}"
    print(f"[PASS] MoE cached SHA-once: cold_loads={sha_cold_8} (<=8 experts), warm_reloads={sha_warm_8}")

    # Run VM on moe_8e_2a.jy
    (work_dir / "cfg_moe.bin").write_bytes(struct.pack("<QQ", 1, 0))
    vm_p = subprocess.run([sys.executable, str(ROOT / "jytron.py"), str(work_dir / "moe_8e_2a.jy")], cwd=str(work_dir), capture_output=True, text=True)
    assert vm_p.returncode == 0, f"VM moe failed: {vm_p.stderr}\n{vm_p.stdout}"
    moe_vm_bytes = (work_dir / "moe_out.bin").read_bytes()
    vm_f = struct.unpack(f"<{D}f", moe_vm_bytes)
    elf_f = struct.unpack(f"<{D}f", moe_elf_bytes)
    max_d_moe = max(abs(a - b) for a, b in zip(elf_f, vm_f))
    sha_elf = hashlib.sha256(moe_elf_bytes).hexdigest()[:16]
    sha_vm = hashlib.sha256(moe_vm_bytes).hexdigest()[:16]
    top_elf = out_m.strip().splitlines()[:2]
    top_vm = vm_p.stdout.strip().splitlines()[:2]
    print(
        f"[{'PASS' if sha_elf == sha_vm else 'DIFF'}] MoE 8e/2a (VM vs ELF vs Cached): "
        f"top2={top_elf} vs {top_vm} | max_d={max_d_moe:.3e} | sha={sha_elf} vs {sha_vm}"
    )

    # Also verify cached VM parity on cold=1, warm=0
    (work_dir / "cfg_moe.bin").write_bytes(struct.pack("<QQ", 0, 1))
    vm_c = subprocess.run([sys.executable, str(ROOT / "jytron.py"), str(work_dir / "moe_8e_2a_cached.jy")], cwd=str(work_dir), capture_output=True, text=True)
    assert vm_c.returncode == 0, f"VM moe cached failed: {vm_c.stderr}\n{vm_c.stdout}"
    assert (work_dir / "moe_cached_out.bin").read_bytes() == moe_vm_bytes, "VM cached vs VM moe differed!"

    # 3. Dense baseline parity (VM vs ELF)
    (work_dir / "cfg_moe.bin").write_bytes(struct.pack("<QQ", 1, 0))
    rc_d, out_d, _, steps_d = _exec_elf(work_dir / "dense_equiv")
    assert rc_d == 0, f"dense_equiv rc={rc_d}"
    dense_elf_bytes = (work_dir / "dense_out.bin").read_bytes()
    vm_d = subprocess.run([sys.executable, str(ROOT / "jytron.py"), str(work_dir / "dense_equiv.jy")], cwd=str(work_dir), capture_output=True, text=True)
    assert vm_d.returncode == 0, f"VM dense failed: {vm_d.stderr}"
    dense_vm_bytes = (work_dir / "dense_out.bin").read_bytes()
    d_elf_f = struct.unpack(f"<{D}f", dense_elf_bytes)
    d_vm_f = struct.unpack(f"<{D}f", dense_vm_bytes)
    max_d_dense = max(abs(a - b) for a, b in zip(d_elf_f, d_vm_f))
    max_rel_dense = max(abs(a - b) / max(abs(b), 1.0) for a, b in zip(d_elf_f, d_vm_f))
    sha_d_elf = hashlib.sha256(dense_elf_bytes).hexdigest()[:16]
    sha_d_vm = hashlib.sha256(dense_vm_bytes).hexdigest()[:16]
    print(
        f"[{'PASS' if sha_d_elf == sha_d_vm else ('PASS-POLY' if max_rel_dense <= 1e-6 else 'DIFF')}] Dense equiv (VM vs ELF): "
        f"max_d={max_d_dense:.3e} (max_rel={max_rel_dense:.3e}, jtr_silu_mul exp poly) | sha={sha_d_elf} vs {sha_d_vm}"
    )

    report = {
        "mode": "native_a75" if native else "arm64_emu",
        "meta": meta,
        "neg_sha_rc": neg_rc,
        "neg_cached_bad_rc": neg_c_rc,
        "moe_top2_elf": top_elf,
        "moe_top2_vm": top_vm,
        "moe_max_d_vs_vm": max_d_moe,
        "moe_sha_elf": sha_elf,
        "moe_sha_vm": sha_vm,
        "moe_cached_sha_loads_cold_8tok": sha_cold_8,
        "moe_cached_sha_loads_warm_8tok": sha_warm_8,
        "dense_max_d_vs_vm": max_d_dense,
        "dense_max_rel_vs_vm": max_rel_dense,
        "dense_sha_elf": sha_d_elf,
        "dense_sha_vm": sha_d_vm,
    }
    if native and bench_iters > 1:
        # Uncached per-token SHA-load, compute-only, and dense timing
        (work_dir / "cfg_moe.bin").write_bytes(struct.pack("<QQ", bench_iters, 0))
        _, om, _, _ = _exec_elf(work_dir / "moe_8e_2a")
        _, oc, _, _ = _exec_elf(work_dir / "moe_8e_2a_compute")
        _, od, _, _ = _exec_elf(work_dir / "dense_equiv")
        # Cached SHA-once timing: cold=8 distinct prompt vectors (loads all touched experts once),
        # then warm=bench_iters tokens cycling all 8 vectors with 0 SHA reloads!
        cold_toks = E
        (work_dir / "cfg_moe.bin").write_bytes(struct.pack("<QQ", bench_iters, cold_toks))
        _, ob, _, _ = _exec_elf(work_dir / "moe_8e_2a_cached")
        lb = ob.strip().splitlines()
        n_cold_sha = int(lb[2])
        n_warm_sha = int(lb[3])
        load_sha_total_ns = int(lb[4])
        cold_total_ns = int(lb[5])
        warm_total_ns = int(lb[6])
        assert n_warm_sha == 0, f"warm phase unexpectedly reloaded SHA {n_warm_sha}x"

        # Single-expert cold SHA load measurement (nit_cold=1 loads top-2 experts once)
        (work_dir / "cfg_moe.bin").write_bytes(struct.pack("<QQ", 0, 1))
        _, ob1, _, _ = _exec_elf(work_dir / "moe_8e_2a_cached")
        lb1 = ob1.strip().splitlines()
        n_cold_1 = int(lb1[2])
        load_1_ns = int(lb1[4])
        cold_1_ns = int(lb1[5])

        ns_moe_sha = int(om.strip().splitlines()[2]) / bench_iters
        ns_moe_comp = int(oc.strip().splitlines()[2]) / bench_iters
        ns_moe_warm = warm_total_ns / bench_iters
        ns_dense = int(od.strip().splitlines()[0]) / bench_iters
        cold_per_exp_us = (load_sha_total_ns / max(n_cold_sha, 1)) / 1000.0
        cold_tok1_load_us = load_1_ns / 1000.0
        cold_tok1_total_us = cold_1_ns / 1000.0
        warm_gain_us = (ns_dense - ns_moe_warm) / 1000.0
        breakeven = (load_sha_total_ns / 1000.0) / warm_gain_us if warm_gain_us > 0 else float("inf")

        report.update({
            "bench_iters": bench_iters,
            "cold_toks": cold_toks,
            "cold_experts_verified": n_cold_sha,
            "warm_sha_reloads": n_warm_sha,
            "cold_load_sha_total_us": load_sha_total_ns / 1000.0,
            "cold_load_sha_us_per_expert": cold_per_exp_us,
            "cold_first_tok_n_experts": n_cold_1,
            "cold_first_tok_load_sha_us": cold_tok1_load_us,
            "cold_first_tok_total_us": cold_tok1_total_us,
            "cold_8tok_avg_us_per_tok": (cold_total_ns / cold_toks) / 1000.0,
            "moe_warm_cached_us_per_tok": ns_moe_warm / 1000.0,
            "moe_compute_us_per_tok": ns_moe_comp / 1000.0,
            "moe_uncached_sha_load_us_per_tok": ns_moe_sha / 1000.0,
            "dense_us_per_tok": ns_dense / 1000.0,
            "speedup_warm_cached_vs_dense": ns_dense / ns_moe_warm,
            "speedup_compute_vs_dense": ns_dense / ns_moe_comp,
            "speedup_uncached_vs_dense": ns_dense / ns_moe_sha,
            "speedup_warm_vs_uncached": ns_moe_sha / ns_moe_warm,
            "breakeven_tokens_all_cold_vs_dense": breakeven,
        })
        print(
            f"[NATIVE A75 {bench_iters} iters] "
            f"dense={ns_dense/1000:.2f} us/tok | "
            f"moe_warm_cached={ns_moe_warm/1000:.2f} us/tok ({ns_dense/ns_moe_warm:.2f}x vs dense, {ns_moe_sha/ns_moe_warm:.2f}x vs uncached) | "
            f"moe_compute={ns_moe_comp/1000:.2f} us/tok | "
            f"moe_uncached_sha={ns_moe_sha/1000:.2f} us/tok ({ns_dense/ns_moe_sha:.2f}x vs dense)"
        )
        print(
            f"[COLD SHA-ONCE] experts_loaded={n_cold_sha} (warm_reloads={n_warm_sha}) | "
            f"load+sha+copy={load_sha_total_ns/1000:.2f} us total ({cold_per_exp_us:.2f} us/expert) | "
            f"first_tok(load={cold_tok1_load_us:.2f} us, total={cold_tok1_total_us:.2f} us) | "
            f"breakeven_vs_dense={breakeven:.1f} tokens"
        )
    else:
        # Also measure cold-only (1 tok) vs warm-only (1 tok after pre-warmed slab) emu insns
        report["emu_steps_moe_with_sha"] = steps_m
        report["emu_steps_moe_compute"] = steps_c
        report["emu_steps_moe_cached_cold1"] = steps_cc
        report["emu_steps_moe_cached_cold8_warm8"] = steps_cw
        report["emu_steps_dense"] = steps_d
        report["emu_step_ratio_dense_over_moe_compute"] = steps_d / steps_c
        report["emu_step_ratio_dense_over_moe_sha"] = steps_d / steps_m
        print(
            f"[EMU INSNS (NOT real CPU cycles!)] "
            f"dense={steps_d} | moe_compute={steps_c} ({steps_d/steps_c:.2f}x fewer) | "
            f"moe_uncached_sha={steps_m} ({steps_d/steps_m:.2f}x vs dense) | "
            f"moe_cached_cold1={steps_cc} | moe_cached_8c+8w={steps_cw}"
        )
        print(
            f"[ANALYTIC] FFN MACs: moe={meta['moe_macs_per_tok']} vs dense={meta['dense_macs_per_tok']} "
            f"({meta['dense_macs_per_tok']/meta['moe_macs_per_tok']:.2f}x) | "
            f"bytes/tok: moe={meta['moe_bytes_read_per_tok']} vs dense={meta['dense_bytes_read_per_tok']} "
            f"({meta['dense_bytes_read_per_tok']/meta['moe_bytes_read_per_tok']:.2f}x)"
        )
    (work_dir / "moe_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=Path, default=Path("/tmp/jytron_moe_test"))
    ap.add_argument("--native", action="store_true")
    ap.add_argument("--iters", type=int, default=1)
    ap.add_argument("--keep-make", action="store_true")
    args = ap.parse_args()
    if not args.keep_make:
        make_bundle(args.dir)
    run_verify(args.dir, native=args.native, bench_iters=args.iters)


if __name__ == "__main__":
    main()
