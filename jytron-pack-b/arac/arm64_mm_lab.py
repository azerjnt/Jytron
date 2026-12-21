#!/usr/bin/env python3
"""Jytron v1.4 ARM64 MATMUL4 (B=4, B=8) + MATVEC4 Microkernel Lab.

Compares on real 4 x (2048 x 4096) = 17.0 MiB s64+half (128 MiB FP32 eq) with EXACT TABLO parity:
  0. peak_sdot     : register-only 8-acc SDOT roof (GMAC/s on T=1 CPU7, T=8 CPU0-7)
  1. b4_1r4t_v13   : v1.3 jyc2 baseline (1-row x 4-tok, 8 int32 + 8 fp32, 128w/iter)
  2. b4_1r4t_64w   : 1-row x 4-tok, 4 int32 + 4 fp32, 4-group ldr d scales (256w/iter)
  3. b4_2r4t       : 2-row x 4-tok (2x fewer x loads, 8 fp32 + 8 int32, 4-group ldr d scales)
  4. b4_2r4t_pipe  : 2-row x 4-tok + dual prfm (+256,+320) + interleaved tok/row sdot
  5. b4_2r4t_1sc   : 2-row x 4-tok, 8 fp32 + 8 int32, packed [s0,s1] in 1 reg, w0/w1 dual-load
  6. b4_4r4t_s64   : 4-row x 4-tok (16 fp32 accs, 1-row w reused across 4t, 4 int32? no: 2-row pairs)
  7. b8_2pass_v13  : 2 separate passes of b4_1r4t_v13 (current jyc2 B=8 behavior)
  8. b8_2pass_2r   : 2 separate passes of b4_2r4t_pipe
  9. b8_1r8t       : SINGLE-PASS 1-row x 8-tok (HALF w loads & TBL unpacks, 8 fp32 + 8 int32, dual x-buf!)
 10. b8_1r8t_pipe  : SINGLE-PASS 1-row x 8-tok + double-buffered x (v0..3, v8..11) + prfm +256/+384
 11. b8_2r8t       : SINGLE-PASS 2-row x 8-tok (HALF w unpacks + HALF x loads! 16 fp32 accs)
 12. b8_2r8t_grp2  : SINGLE-PASS 2-row x 8-tok, 2 tokens interleaved per sdot (breaks d0/d1 RAW stall)
 13. mv_k2_dual    : MATVEC4 baseline (T=1, T=8) for apples-to-apples comparison in same run
Also sweeps atomic grain (16, 32, 64) and T=1,2,4,8 + CPU pinning.
"""
from __future__ import annotations
import json, os, struct, subprocess, sys, tempfile, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / "arac")):
    if p not in sys.path:
        sys.path.insert(0, p)

import jyasm as A
from jyc import load_imm
import jytron as J

# --- Clean AArch64 NEON / Scalar Encodings ---
def mov_x(d, n): return A.mov(d, n)
def ldr_o(t, n, o=0): return 0xF9400000 | ((o // 8) << 10) | (n << 5) | t
def str_o(t, n, o=0): return 0xF9000000 | ((o // 8) << 10) | (n << 5) | t
def ldr_w(t, n, o=0): return 0xB9400000 | ((o // 4) << 10) | (n << 5) | t
def str_w(t, n, o=0): return 0xB9000000 | ((o // 4) << 10) | (n << 5) | t
def ldr_d_o(t, n, o=0): return 0xFD400000 | ((o // 8) << 10) | (n << 5) | t
def ldr_h_o(t, n, o=0): return 0x7D400000 | ((o // 2) << 10) | (n << 5) | t
def ldr_q_o(t, n, o=0): return 0x3DC00000 | ((o // 16) << 10) | (n << 5) | t
def ldp_q(t1, t2, n, off): return 0xAD400000 | (((off // 16) & 0x7F) << 15) | (t2 << 10) | (n << 5) | t1
def stp_q(t1, t2, n, off): return 0xAD000000 | (((off // 16) & 0x7F) << 15) | (t2 << 10) | (n << 5) | t1
def ld1_1(t, n): return 0x4C407000 | (n << 5) | t
def ld1r8h(t, n): return 0x4D40C400 | (n << 5) | t
def movi_imm(d, imm): return 0x4F00E400 | (((imm >> 5) & 7) << 16) | ((imm & 31) << 5) | d
def eor16(d, n, m): return 0x6E201C00 | (m << 16) | (n << 5) | d
def and16(d, n, m): return 0x4E201C00 | (m << 16) | (n << 5) | d
def ushr4(d, n): return 0x6F0C0400 | (n << 5) | d
def tbl(d, n, m): return 0x4E000000 | (m << 16) | (n << 5) | d
def sdot(d, n, m): return 0x4E809400 | (m << 16) | (n << 5) | d
def add4s(d, n, m): return 0x4EA08400 | (m << 16) | (n << 5) | d
def fcvtl4s(d, n): return 0x0E217800 | (n << 5) | d
def scvtf4s(d, n): return 0x4E21D800 | (n << 5) | d
def fmla4s_e(d, n, m, idx):
    return 0x4F801000 | ((idx & 1) << 21) | ((m >> 4) << 20) | ((m & 15) << 16) | ((idx >> 1) << 11) | (n << 5) | d
def fadd4s(d, n, m): return 0x4E20D400 | (m << 16) | (n << 5) | d
def faddp4s(d, n, m): return 0x6E20D400 | (m << 16) | (n << 5) | d
def faddps(d, n): return 0x7E30D800 | (n << 5) | d
def fcvtns_w(d, n): return 0x1E200000 | (n << 5) | d
def sxtw_x(d, n): return 0x93407C00 | (n << 5) | d
def zip1_4h(d, n, m): return 0x0E403800 | (m << 16) | (n << 5) | d
def zip1_8h(d, n, m): return 0x4E403800 | (m << 16) | (n << 5) | d
def mul_x(d, n, m): return 0x9B007C00 | (m << 16) | (n << 5) | d
def lsr_i(d, n, k): return 0xD340FC00 | (k << 16) | (n << 5) | d
def lsl_i(d, n, k): return 0xD3400000 | (((64 - k) % 64) << 16) | ((63 - k) << 10) | (n << 5) | d
def subs_i(d, n, imm): return 0xF1000000 | (imm << 10) | (n << 5) | d
def str_post_x(t, n): return 0xF8008400 | (n << 5) | t
def prfm_s(op, n, off): return 0xF9800000 | ((off // 8) << 10) | (n << 5) | op
def dmb_ish(): return 0xD5033BBF
def ldadd_w(s, n, t): return 0xB8200000 | (s << 16) | (n << 5) | t
def yield_i(): return 0xD503203F


def emit_mmap(a, size, dst_r=28):
    a.e(A.movz(0, 0))
    load_imm(a, 1, size)
    a.e(A.movz(2, 3))       # PROT_READ|PROT_WRITE
    a.e(A.movz(3, 0x22))    # MAP_PRIVATE|MAP_ANONYMOUS
    a.e(0x92800000 | 4)     # -1
    a.e(A.movz(5, 0))
    a.e(A.movz(8, 222))     # mmap
    a.e(A.SVC)
    a.e(A.mov(dst_r, 0))


def emit_print_i64(a, r):
    lb = "pi" + str(len(a.w))
    a.e(A.sub_i(31, 31, 48))
    a.e(A.add_i(10, 31, 31))
    a.e(A.movz(11, 10)); a.e(A.strb(11, 10))
    a.e(A.movz(12, 0))
    a.e(A.cmp_i(r, 0)); a.bcond(10, lb + "p")
    a.e(A.movz(12, 1)); a.e(A.sub_r(r, 31, r))
    a.label(lb + "p")
    a.e(A.movz(13, 10))
    a.label(lb + "l")
    a.e(A.sub_i(10, 10, 1))
    a.e(A.udiv(14, r, 13))
    a.e(A.msub(15, 14, 13, r))
    a.e(A.add_i(15, 15, 48)); a.e(A.strb(15, 10))
    a.e(A.mov(r, 14)); a.cbnz(r, lb + "l")
    a.cbz(12, lb + "s")
    a.e(A.sub_i(10, 10, 1)); a.e(A.movz(15, 45)); a.e(A.strb(15, 10))
    a.label(lb + "s")
    a.e(A.movz(0, 1)); a.e(A.mov(1, 10))
    a.e(A.add_i(2, 31, 32)); a.e(A.sub_r(2, 2, 10))
    a.e(A.movz(8, 64)); a.e(A.SVC)
    a.e(A.add_i(31, 31, 48))


# --- Helper: emit finish + store fp32 acc `v_acc` to Y[(t)*R + r] ---
def emit_fin_store(a, v_acc, tmp_r, y_ptr_r, off_bytes_r=None):
    a.e(faddp4s(v_acc, v_acc, v_acc))
    a.e(faddps(v_acc, v_acc))
    a.e(fcvtns_w(tmp_r, v_acc))
    a.e(sxtw_x(tmp_r, tmp_r))
    if off_bytes_r is None:
        a.e(str_o(tmp_r, y_ptr_r, 0))
    else:
        a.e(0xF8206800 | (off_bytes_r << 16) | (y_ptr_r << 5) | tmp_r)  # str xT, [y_ptr, off_bytes]


# --- Helper: unpack 32B (64 weights) at [w_ptr + w_off] into 4 s8 regs d0,d1,d2,d3 ---
# Clobbers t0, t1 (usually 0, 1). Requires v14=TABLO, v15=0x0F.
def emit_unpack64(a, w_ptr, w_off, t0, t1, d0, d1, d2, d3, tab_r=14, m0f_r=15):
    a.e(ldp_q(t0, t1, w_ptr, w_off))
    a.e(and16(d0, t0, m0f_r)); a.e(ushr4(d1, t0))
    a.e(and16(d2, t1, m0f_r)); a.e(ushr4(d3, t1))
    a.e(tbl(d0, tab_r, d0)); a.e(tbl(d1, tab_r, d1))
    a.e(tbl(d2, tab_r, d2)); a.e(tbl(d3, tab_r, d3))


# --- Helper: emit one token tile pass (Btile=4 or 8) over rows [r0..r1) ---
# Inputs: x0=w_base, x1=x_packed_base, x2=sc_base, x3=y_base, x4=r0, x5=r1, x6=K
# X-packed layout for tile of size BT: for each s64 group g in 0..K/64-1:
#   [tok 0: 64B], [tok 1: 64B], ..., [tok BT-1: 64B]  -> stride = BT * 64 bytes!
def emit_mm_kernel(a, variant, tag):
    lb = f"km_{tag}_"
    # Load TABLO & 0x0F from [x28+0], [x28+16]
    a.e(ldr_q_o(14, 28, 0))
    a.e(ldr_q_o(15, 28, 16))
    a.e(lsr_i(7, 6, 1))     # w_row_bytes = K // 2
    a.e(lsr_i(8, 6, 5))     # sc_row_bytes = (K // 64) * 2 = K // 32
    a.e(mul_x(9, 4, 7)); a.e(A.add_r(0, 0, 9))
    a.e(mul_x(9, 4, 8)); a.e(A.add_r(2, 2, 9))
    a.e(lsl_i(9, 4, 3)); a.e(A.add_r(3, 3, 9))
    # x19 = R (total rows, for token stride R*8 in Y) -> passed in x18!
    # r_rem = x5 - x4 -> x17
    wRowB, scRowB = 7, 8
    wW, wX, wP, wD, wR0, wR1, wK = 0, 1, 2, 3, 4, 5, 6
    wYstr = 18  # total R passed from caller
    wW1, wP1, wWp, wPp, wP1p, wXp, wQ = 9, 10, 11, 12, 13, 14, 15
    wT1, wT2 = 16, 17
    # Compute Y token stride = R * 8 in x18? Wait: keep caller's R in x18, copy R*8 to x19!
    a.e(lsl_i(19, 18, 3))

    if variant == "peak_sdot":
        # Pure register-only 8-acc SDOT loop: K/64 * (r1-r0) * BT iterations equivalent
        # Does 8*sdot per inner step, loop count = (r1-r0) * (K/64) * 4 / 8 = (r1-r0) * (K/128)
        for rv in range(16, 24):
            a.e(eor16(rv, rv, rv))
        a.e(A.sub_r(wT1, wR1, wR0))
        a.e(lsr_i(wT2, wK, 6))  # K/64
        a.e(mul_x(wQ, wT1, wT2))  # total 64-weight groups per row * rows
        # For B=4 equiv: 4 * 4 = 16 sdots per group -> 2 inner iters of 8 sdots!
        a.e(lsl_i(wQ, wQ, 1))
        a.label(lb + "pk")
        for j in range(8):
            a.e(sdot(16 + j, 4 + (j & 3), 8 + (j & 3)))
        a.e(subs_i(wQ, wQ, 1)); a.bcond(1, lb + "pk")
        a.e(fadd4s(16, 16, 17)); a.e(faddp4s(16, 16, 16)); a.e(fcvtns_w(wT1, 16)); a.e(sxtw_x(wT1, wT1))
        a.e(str_o(wT1, wD, 0))
        return

    if variant in ("b4_1r4t_v13", "b4_1r4t_64w"):
        # 1-row x 4-tok, 2 groups (128 weights) per iter (x stride = 512B per 128w!)
        # Note: if x is packed with stride BT*64 = 256B per 64w group, 2 groups = 512B.
        # Group 0 at bo + 0..255 (tok * 64), Group 1 at bo + 256..511 (256 + tok * 64).
        a.label(lb + "r")
        a.e(A.cmp_r(wR0, wR1)); a.bcond(2, lb + "end")
        a.e(A.mov(wWp, wW)); a.e(A.mov(wPp, wP)); a.e(A.mov(wXp, wX))
        a.e(lsr_i(wQ, wK, 8))  # 4 groups (256 weights) per iter
        for rv in range(16, 32):
            a.e(eor16(rv, rv, rv))
        a.label(lb + "q")
        a.e(prfm_s(1, wWp, 256)); a.e(prfm_s(1, wWp, 384))
        a.e(ldr_d_o(0, wPp, 0)); a.e(fcvtl4s(0, 0)); a.e(A.add_i(wPp, wPp, 8))
        for si in range(4):
            a.e(ldp_q(1, 2, wWp, 32 * si))
            a.e(and16(4, 1, 15)); a.e(ushr4(8, 1))
            a.e(and16(5, 2, 15)); a.e(ushr4(9, 2))
            a.e(tbl(4, 14, 4)); a.e(tbl(8, 14, 8))
            a.e(tbl(5, 14, 5)); a.e(tbl(9, 14, 9))
            # v4,v8 = first 32w, v5,v9 = next 32w
            for tok in range(4):
                bo = 256 * si + 64 * tok
                if variant == "b4_1r4t_v13":
                    r0 = 24 + tok  # 4 int32 accs in v24..v27 (even better, keep fp32 in v16..v19 or 2 sets)
                    # Actually match v1.3 8-acc: alternate even/odd si
                    r0 = (24 + tok) if (si & 1) == 0 else (28 + tok)
                    fp = 16 + tok + (4 if (si & 1) else 0)
                else:
                    r0 = 24 + tok
                    fp = 16 + tok
                a.e(ldp_q(1, 2, wXp, bo)); a.e(ldp_q(12, 13, wXp, bo + 32))
                a.e(eor16(r0, r0, r0))
                a.e(sdot(r0, 4, 1)); a.e(sdot(r0, 8, 2))
                a.e(sdot(r0, 5, 12)); a.e(sdot(r0, 9, 13))
            if variant == "b4_1r4t_v13":
                base = 24 if (si & 1) == 0 else 28
                fp_b = 16 if (si & 1) == 0 else 20
                for tok in range(4): a.e(scvtf4s(base + tok, base + tok))
                for tok in range(4): a.e(fmla4s_e(fp_b + tok, base + tok, 0, si))
            else:
                for tok in range(4): a.e(scvtf4s(24 + tok, 24 + tok))
                for tok in range(4): a.e(fmla4s_e(16 + tok, 24 + tok, 0, si))
        a.e(A.add_i(wWp, wWp, 128)); a.e(A.add_i(wXp, wXp, 1024))
        a.e(subs_i(wQ, wQ, 1)); a.bcond(1, lb + "q")
        for tok in range(4):
            if variant == "b4_1r4t_v13":
                a.e(fadd4s(16 + tok, 16 + tok, 20 + tok))
            if tok == 0:
                emit_fin_store(a, 16, wT1, wD)
            else:
                a.e(A.mov(wT2, 19))
                if tok == 2: a.e(lsl_i(wT2, 19, 1))
                elif tok == 3: a.e(A.add_r(wT2, 19, 19)); a.e(A.add_r(wT2, wT2, 19))
                emit_fin_store(a, 16 + tok, wT1, wD, wT2)
        a.e(A.add_r(wW, wW, wRowB)); a.e(A.add_r(wP, wP, scRowB)); a.e(A.add_i(wD, wD, 8))
        a.e(A.add_i(wR0, wR0, 1)); a.b(lb + "r")

    elif variant in ("b4_2r4t", "b4_2r4t_pipe"):
        # 2-row x 4-tok: 8 fp32 accs (v16..v23) + 8 int32 accs (v24..v31)
        # v4..v7 = unpacked w0 (64w), v8..v11 = unpacked w1 (64w), v0..v3 = x[tok] (64B, reused 2x!), v12=s0[4], v13=s1[4]!
        use_pipe = variant == "b4_2r4t_pipe"
        a.label(lb + "r")
        a.e(A.sub_r(wT1, wR1, wR0)); a.e(A.cmp_i(wT1, 2)); a.bcond(3, lb + "end")
        a.e(A.mov(wWp, wW)); a.e(A.add_r(wW1, wW, wRowB))
        a.e(A.mov(wPp, wP)); a.e(A.add_r(wP1, wP, scRowB))
        a.e(A.mov(wXp, wX)); a.e(lsr_i(wQ, wK, 8))  # 4 x s64 groups = 256w
        for rv in range(16, 24):
            a.e(eor16(rv, rv, rv))
        a.label(lb + "q")
        a.e(ldr_d_o(12, wPp, 0)); a.e(fcvtl4s(12, 12)); a.e(A.add_i(wPp, wPp, 8))
        a.e(ldr_d_o(13, wP1, 0)); a.e(fcvtl4s(13, 13)); a.e(A.add_i(wP1, wP1, 8))
        a.e(prfm_s(1, wWp, 256)); a.e(prfm_s(1, wW1, 256))
        if use_pipe:
            a.e(prfm_s(1, wWp, 320)); a.e(prfm_s(1, wW1, 320))
        for si in range(4):
            wo = 32 * si
            a.e(ldp_q(0, 1, wWp, wo)); a.e(ldp_q(2, 3, wW1, wo))
            for k in range(4):
                a.e(and16(4 + k, k, 15)); a.e(ushr4(8 + k, k))
            for k in range(4):
                a.e(tbl(4 + k, 14, 4 + k)); a.e(tbl(8 + k, 14, 8 + k))
            # v4,v8=r0_0, v5,v9=r0_1, v6,v10=r1_0, v7,v11=r1_1
            for tok in range(4):
                bo = 256 * si + 64 * tok
                a.e(ldp_q(0, 1, wXp, bo)); a.e(ldp_q(2, 3, wXp, bo + 32))
                a.e(eor16(24 + tok, 24 + tok, 24 + tok))
                a.e(eor16(28 + tok, 28 + tok, 28 + tok))
                if use_pipe:
                    a.e(sdot(24 + tok, 4, 0)); a.e(sdot(28 + tok, 6, 0))
                    a.e(sdot(24 + tok, 8, 1)); a.e(sdot(28 + tok, 10, 1))
                    a.e(sdot(24 + tok, 5, 2)); a.e(sdot(28 + tok, 7, 2))
                    a.e(sdot(24 + tok, 9, 3)); a.e(sdot(28 + tok, 11, 3))
                else:
                    a.e(sdot(24 + tok, 4, 0)); a.e(sdot(24 + tok, 8, 1))
                    a.e(sdot(24 + tok, 5, 2)); a.e(sdot(24 + tok, 9, 3))
                    a.e(sdot(28 + tok, 6, 0)); a.e(sdot(28 + tok, 10, 1))
                    a.e(sdot(28 + tok, 7, 2)); a.e(sdot(28 + tok, 11, 3))
            for tok in range(4):
                a.e(scvtf4s(24 + tok, 24 + tok))
                a.e(scvtf4s(28 + tok, 28 + tok))
            for tok in range(4):
                a.e(fmla4s_e(16 + tok, 24 + tok, 12, si))
                a.e(fmla4s_e(20 + tok, 28 + tok, 13, si))
        a.e(A.add_i(wWp, wWp, 128)); a.e(A.add_i(wW1, wW1, 128)); a.e(A.add_i(wXp, wXp, 1024))
        a.e(subs_i(wQ, wQ, 1)); a.bcond(1, lb + "q")
        # Store row 0 and row 1 across 4 tokens
        a.e(A.mov(wT2, wD))
        for tok in range(4):
            emit_fin_store(a, 16 + tok, wT1, wT2)
            a.e(A.add_i(wT2, wT2, 8))
            emit_fin_store(a, 20 + tok, wT1, wT2)
            if tok < 3:
                a.e(A.sub_i(wT2, wT2, 8)); a.e(A.add_r(wT2, wT2, 19))
        a.e(A.add_r(wW, wW, wRowB)); a.e(A.add_r(wW, wW, wRowB))
        a.e(A.add_r(wP, wP, scRowB)); a.e(A.add_r(wP, wP, scRowB))
        a.e(A.add_i(wD, wD, 16))
        a.e(A.add_i(wR0, wR0, 2)); a.b(lb + "r")

    elif variant in ("b4_2r4t_dualx",):
        # 2-row x 4-tok, 32w halves? No: keep s64! 2-row x 4-tok where we do 2 tokens at a time with dual int32?
        # Wait: even better -> b4_2r4t_dualsdot: unpack w0/w1 into v4..v11, use TWO int32 accs per (r,tok)? No, 8 fp32 + 8 int32 = 16!
        # What about: 2-row x 4-tok WITH prfm +512 and unroll 2 rows -> NO extra regs; try loading x[t0..t1] into v0..v3?
        # Wait: use v4..v7 = w0 (32B unpacked), v0..v3 = x[t0], v8..v11 = x[t1] -> r0 on t0,t1,t2,t3 then r1?
        # No, that would reload x. Instead test 2-row x 4-tok WITH ld1_1 / separate 2x ldp vs ldp+fmla overlap!
        # Let's overlap scvtf/fmla of group `si-1` with unpack of group `si`? Requires 2 sets of w regs.
        # Better: process 2 tokens of r0&r1 at a time with 4x 32w-halves keeping x[0..3] (half=32B -> 8 regs)
        # NO: 8 regs x + 4 regs w0 + 4 regs w1 = 16 regs, only 14 free!
        # WAIT: 2-row x 2-tok (x0=v0..3, x1=v8..11 loaded ONCE for both rows, ZERO x reloads inside 4-slice group?):
        # Check: v16..v19=fp32 (2r x 2t), v20..v23=int32 (2r x 2t), v24..v27=int32b (dual!), v12,13=s0,s1, v14=TAB, v15=0x0F
        # AND v4..v7=w0, v28..v31=w1, v0..v3=x0, v8..v11=x1! -> ALL 32 REGS, ZERO RAW STALLS!
        a.label(lb + "r")
        a.e(A.sub_r(wT1, wR1, wR0)); a.e(A.cmp_i(wT1, 2)); a.bcond(3, lb + "end")
        # 2 passes of 2-tok over the row pair (weights stay hot in L1d!)
        a.e(A.movz(29, 0))
        a.label(lb + "p")
        a.e(A.mov(wWp, wW)); a.e(A.add_r(wW1, wW, wRowB))
        a.e(A.mov(wPp, wP)); a.e(A.add_r(wP1, wP, scRowB))
        a.e(lsl_i(wXp, 29, 7)); a.e(A.add_r(wXp, wX, wXp))  # pass0=+0, pass1=+128 (2*64B)
        a.e(lsr_i(wQ, wK, 8))
        for rv in range(16, 20): a.e(eor16(rv, rv, rv))
        a.label(lb + "q")
        a.e(ldr_d_o(12, wPp, 0)); a.e(fcvtl4s(12, 12)); a.e(A.add_i(wPp, wPp, 8))
        a.e(ldr_d_o(13, wP1, 0)); a.e(fcvtl4s(13, 13)); a.e(A.add_i(wP1, wP1, 8))
        a.e(prfm_s(1, wWp, 256)); a.e(prfm_s(1, wW1, 256))
        for si in range(4):
            wo = 32 * si; bo = 256 * si
            a.e(ldp_q(0, 1, wWp, wo)); a.e(ldp_q(2, 3, wW1, wo))
            a.e(and16(4, 0, 15)); a.e(ushr4(5, 0)); a.e(and16(6, 1, 15)); a.e(ushr4(7, 1))
            a.e(and16(28, 2, 15)); a.e(ushr4(29, 2)); a.e(and16(30, 3, 15)); a.e(ushr4(31, 3))
            a.e(tbl(4, 14, 4)); a.e(tbl(5, 14, 5)); a.e(tbl(6, 14, 6)); a.e(tbl(7, 14, 7))
            a.e(tbl(28, 14, 28)); a.e(tbl(29, 14, 29)); a.e(tbl(30, 14, 30)); a.e(tbl(31, 14, 31))
            a.e(ldp_q(0, 1, wXp, bo)); a.e(ldp_q(2, 3, wXp, bo + 32))
            a.e(ldp_q(8, 9, wXp, bo + 64)); a.e(ldp_q(10, 11, wXp, bo + 96))
            for rv in range(20, 28): a.e(eor16(rv, rv, rv))
            # r0 t0, t1 (dual int32: 20/24 and 21/25)
            a.e(sdot(20, 4, 0)); a.e(sdot(24, 5, 1)); a.e(sdot(21, 4, 8)); a.e(sdot(25, 5, 9))
            a.e(sdot(22, 28, 0)); a.e(sdot(26, 29, 1)); a.e(sdot(23, 28, 8)); a.e(sdot(27, 29, 9))
            a.e(sdot(20, 6, 2)); a.e(sdot(24, 7, 3)); a.e(sdot(21, 6, 10)); a.e(sdot(25, 7, 11))
            a.e(sdot(22, 30, 2)); a.e(sdot(26, 31, 3)); a.e(sdot(23, 30, 10)); a.e(sdot(27, 31, 11))
            for j in range(4): a.e(add4s(20 + j, 20 + j, 24 + j)); a.e(scvtf4s(20 + j, 20 + j))
            a.e(fmla4s_e(16, 20, 12, si)); a.e(fmla4s_e(17, 21, 12, si))
            a.e(fmla4s_e(18, 22, 13, si)); a.e(fmla4s_e(19, 23, 13, si))
        a.e(A.add_i(wWp, wWp, 128)); a.e(A.add_i(wW1, wW1, 128)); a.e(A.add_i(wXp, wXp, 1024))
        a.e(subs_i(wQ, wQ, 1)); a.bcond(1, lb + "q")
        # Store (r0, r1) for (2*pass, 2*pass+1)
        a.e(lsl_i(wT2, 29, 1)); a.e(mul_x(wT2, wT2, 19)); a.e(A.add_r(wT2, wD, wT2))
        emit_fin_store(a, 16, wT1, wT2); a.e(A.add_i(wT2, wT2, 8)); emit_fin_store(a, 18, wT1, wT2)
        a.e(A.sub_i(wT2, wT2, 8)); a.e(A.add_r(wT2, wT2, 19))
        emit_fin_store(a, 17, wT1, wT2); a.e(A.add_i(wT2, wT2, 8)); emit_fin_store(a, 19, wT1, wT2)
        a.e(A.add_i(29, 29, 1)); a.e(A.cmp_i(29, 2)); a.bcond(3, lb + "p")
        a.e(A.add_r(wW, wW, wRowB)); a.e(A.add_r(wW, wW, wRowB))
        a.e(A.add_r(wP, wP, scRowB)); a.e(A.add_r(wP, wP, scRowB))
        a.e(A.add_i(wD, wD, 16))
        a.e(A.add_i(wR0, wR0, 2)); a.b(lb + "r")

    elif variant in ("b8_1r8t", "b8_1r8t_pipe"):
        # SINGLE-PASS 1-row x 8-tok!
        # v14=TABLO, v15=0x0F, v12=4 x s64 scales, v16..v23=8 fp32 accs, v24..v31=8 int32 accs
        # v4..v7=unpacked w (64w, HALF the loads & TBLs vs 2-pass!)
        # pipe: double-buffered x in (v0..v3) and (v8..v11)!
        use_pipe = variant == "b8_1r8t_pipe"
        a.label(lb + "r")
        a.e(A.cmp_r(wR0, wR1)); a.bcond(2, lb + "end")
        a.e(A.mov(wWp, wW)); a.e(A.mov(wPp, wP)); a.e(A.mov(wXp, wX))
        a.e(lsr_i(wQ, wK, 8))
        for rv in range(16, 24): a.e(eor16(rv, rv, rv))
        a.label(lb + "q")
        a.e(ldr_d_o(12, wPp, 0)); a.e(fcvtl4s(12, 12)); a.e(A.add_i(wPp, wPp, 8))
        a.e(prfm_s(1, wWp, 256))
        if use_pipe: a.e(prfm_s(1, wWp, 384))
        for si in range(4):
            a.e(ldp_q(0, 1, wWp, 32 * si))
            a.e(and16(4, 0, 15)); a.e(ushr4(5, 0))
            a.e(and16(6, 1, 15)); a.e(ushr4(7, 1))
            a.e(tbl(4, 14, 4)); a.e(tbl(5, 14, 5))
            a.e(tbl(6, 14, 6)); a.e(tbl(7, 14, 7))
            # v4,v5 = first 32w (lo,hi), v6,v7 = next 32w (lo,hi)
            if use_pipe:
                for tok in range(0, 8, 2):
                    bo0 = 64 * tok
                    bo1 = bo0 + 64
                    a.e(ldp_q(0, 1, wXp, bo0)); a.e(ldp_q(2, 3, wXp, bo0 + 32))
                    a.e(ldp_q(8, 9, wXp, bo1)); a.e(ldp_q(10, 11, wXp, bo1 + 32))
                    a.e(eor16(24 + tok, 24 + tok, 24 + tok))
                    a.e(eor16(25 + tok, 25 + tok, 25 + tok))
                    a.e(sdot(24 + tok, 4, 0)); a.e(sdot(25 + tok, 4, 8))
                    a.e(sdot(24 + tok, 5, 1)); a.e(sdot(25 + tok, 5, 9))
                    a.e(sdot(24 + tok, 6, 2)); a.e(sdot(25 + tok, 6, 10))
                    a.e(sdot(24 + tok, 7, 3)); a.e(sdot(25 + tok, 7, 11))
            else:
                for tok in range(8):
                    bo = 64 * tok
                    a.e(ldp_q(0, 1, wXp, bo)); a.e(ldp_q(2, 3, wXp, bo + 32))
                    a.e(eor16(24 + tok, 24 + tok, 24 + tok))
                    a.e(sdot(24 + tok, 4, 0)); a.e(sdot(24 + tok, 5, 1))
                    a.e(sdot(24 + tok, 6, 2)); a.e(sdot(24 + tok, 7, 3))
            for tok in range(8): a.e(scvtf4s(24 + tok, 24 + tok))
            for tok in range(8): a.e(fmla4s_e(16 + tok, 24 + tok, 12, si))
            a.e(A.add_i(wXp, wXp, 512))
        a.e(A.add_i(wWp, wWp, 128))
        a.e(subs_i(wQ, wQ, 1)); a.bcond(1, lb + "q")
        a.e(A.mov(wT2, wD))
        for tok in range(8):
            emit_fin_store(a, 16 + tok, wT1, wT2)
            if tok < 7: a.e(A.add_r(wT2, wT2, 19))
        a.e(A.add_r(wW, wW, wRowB)); a.e(A.add_r(wP, wP, scRowB)); a.e(A.add_i(wD, wD, 8))
        a.e(A.add_i(wR0, wR0, 1)); a.b(lb + "r")

    elif variant in ("b8_2r8t", "b8_2r8t_dual"):
        # SINGLE-PASS 2-row x 8-tok!
        # v16..v23 = r0 (8 fp32), v24..v31 = r1 (8 fp32)
        # v14 = TABLO, v15 = 0x0F (only needed during unpack -> load scales into v15/v12 after sdot!)
        # Actually: unpack w0->v4..v7, w1->v8..v11 using v15=0x0F. Then we have v0..v3 (x) and v12,v13 (d0,d1)!
        # For dual: keep 4 regs for d0,d1 across 2 tok? No, we need v12,v13 for d0,d1, so reload s0,s1 via
        # ldr_h_o(15, wPp, 2*si) + ldr_h_o(0, wP1, 2*si) + zip1_4h(15,15,0) + fcvtl4s(15,15) ONLY after tok loop?
        # Even better: keep s0,s1 in v15 for the entire tok=0..7 loop, re-movi v15=0x0F before unpack!
        # WAIT: 2r8t saves 50% of w unpacks AND 50% of x loads simultaneously!
        use_dual = variant == "b8_2r8t_dual"
        a.label(lb + "r")
        a.e(A.sub_r(wT1, wR1, wR0)); a.e(A.cmp_i(wT1, 2)); a.bcond(3, lb + "end")
        a.e(A.mov(wWp, wW)); a.e(A.add_r(wW1, wW, wRowB))
        a.e(A.mov(wPp, wP)); a.e(A.add_r(wP1, wP, scRowB))
        a.e(A.mov(wXp, wX)); a.e(lsr_i(wQ, wK, 8))
        for rv in range(16, 32): a.e(eor16(rv, rv, rv))
        a.label(lb + "q")
        a.e(prfm_s(1, wWp, 256)); a.e(prfm_s(1, wW1, 256))
        for si in range(4):
            wo = 32 * si
            a.e(movi_imm(15, 0x0F))
            a.e(ldp_q(0, 1, wWp, wo)); a.e(ldp_q(2, 3, wW1, wo))
            for k in range(4):
                a.e(and16(4 + k, k, 15)); a.e(ushr4(8 + k, k))
            for k in range(4):
                a.e(tbl(4 + k, 14, 4 + k)); a.e(tbl(8 + k, 14, 8 + k))
            # Load [s0, s1] into v15.4s lane 0, 1 (1 cycle pair outside tok=0..7!)
            a.e(ldr_h_o(15, wPp, 2 * si))
            a.e(ldr_h_o(0, wP1, 2 * si))
            a.e(zip1_4h(15, 15, 0))
            a.e(fcvtl4s(15, 15))
            # v4,v8=r0_0, v5,v9=r0_1, v6,v10=r1_0, v7,v11=r1_1
            for tok in range(8):
                bo = 64 * tok
                a.e(ldp_q(0, 1, wXp, bo)); a.e(ldp_q(2, 3, wXp, bo + 32))
                a.e(eor16(12, 12, 12)); a.e(eor16(13, 13, 13))
                if use_dual:
                    a.e(sdot(12, 4, 0)); a.e(sdot(13, 6, 0))
                    a.e(sdot(12, 8, 1)); a.e(sdot(13, 10, 1))
                    a.e(sdot(12, 5, 2)); a.e(sdot(13, 7, 2))
                    a.e(sdot(12, 9, 3)); a.e(sdot(13, 11, 3))
                else:
                    a.e(sdot(12, 4, 0)); a.e(sdot(12, 8, 1))
                    a.e(sdot(12, 5, 2)); a.e(sdot(12, 9, 3))
                    a.e(sdot(13, 6, 0)); a.e(sdot(13, 10, 1))
                    a.e(sdot(13, 7, 2)); a.e(sdot(13, 11, 3))
                a.e(scvtf4s(12, 12)); a.e(scvtf4s(13, 13))
                a.e(fmla4s_e(16 + tok, 12, 15, 0))
                a.e(fmla4s_e(24 + tok, 13, 15, 1))
            a.e(A.add_i(wXp, wXp, 512))
        a.e(A.add_i(wWp, wWp, 128)); a.e(A.add_i(wW1, wW1, 128))
        a.e(A.add_i(wPp, wPp, 8)); a.e(A.add_i(wP1, wP1, 8))
        a.e(subs_i(wQ, wQ, 1)); a.bcond(1, lb + "q")
        a.e(A.mov(wT2, wD))
        for tok in range(8):
            emit_fin_store(a, 16 + tok, wT1, wT2)
            a.e(A.add_i(wT2, wT2, 8))
            emit_fin_store(a, 24 + tok, wT1, wT2)
            if tok < 7:
                a.e(A.sub_i(wT2, wT2, 8)); a.e(A.add_r(wT2, wT2, 19))
        a.e(A.add_r(wW, wW, wRowB)); a.e(A.add_r(wW, wW, wRowB))
        a.e(A.add_r(wP, wP, scRowB)); a.e(A.add_r(wP, wP, scRowB))
        a.e(A.add_i(wD, wD, 16))
        a.e(A.add_i(wR0, wR0, 2)); a.b(lb + "r")

    elif variant == "b8_2r8t_sp":
        # SINGLE-PASS 2-row x 8-tok with NO MOVI inside si loop, load x[t] + 1 group = 256w, wait:
        # Process 2x2-row? No, keep w0=v4..v7, w1=v8..v11 and split tok into (0..3) and (4..7) — wait
        # even better: use int32 in v12,v13, keep v15=scales, and load w0/w1 with PRFM +256,+320 + NO movi:
        # Instead of movi_imm(15, 0x0F) x4, load ALL 4 s64 groups' scales into v12/v13? No, keep v12/v13 free.
        # Put 0x0F in v15 ONLY if we overwrite v0..v3? No, test b8_2r8t_no_scvtf? No, exact only!
        # Idea: b8_2r8t_batch4: inside each 64w group, do 4 tokens FIRST (accumulating 8 int32? no, no regs),
        # so instead compare b8_1r8t_int2: 1-row x 8-tok where we do 2x s64 groups (128w) per outer step,
        # OR **1-row x 8-tok with dual-buffered w (v4..7 AND v8..11)** so w loads/unpack overlap tok=0..7 SDOTs!
        a.label(lb + "r")
        a.e(A.cmp_r(wR0, wR1)); a.bcond(2, lb + "end")
        a.e(A.mov(wWp, wW)); a.e(A.mov(wPp, wP)); a.e(A.mov(wXp, wX))
        a.e(lsr_i(wQ, wK, 8))  # 4 x 64w = 256w
        for rv in range(16, 24): a.e(eor16(rv, rv, rv))
        # Prologue: unpack si=0 into v4..v7
        a.e(ldp_q(0, 1, wWp, 0))
        a.e(and16(4, 0, 15)); a.e(ushr4(5, 0)); a.e(and16(6, 1, 15)); a.e(ushr4(7, 1))
        a.e(tbl(4, 14, 4)); a.e(tbl(5, 14, 5)); a.e(tbl(6, 14, 6)); a.e(tbl(7, 14, 7))
        a.label(lb + "q")
        a.e(ldr_d_o(12, wPp, 0)); a.e(fcvtl4s(12, 12)); a.e(A.add_i(wPp, wPp, 8))
        a.e(prfm_s(1, wWp, 256)); a.e(prfm_s(1, wWp, 384))
        for si in range(4):
            cur = 4 if (si & 1) == 0 else 8
            nxt = 8 if (si & 1) == 0 else 4
            # Prefetch+unpack next group (si+1, wrapping to wWp+128 when si==3 if wQ>1 — always safe if we check)
            if si < 3:
                a.e(ldp_q(0, 1, wWp, 32 * (si + 1)))
                a.e(and16(nxt, 0, 15)); a.e(ushr4(nxt + 1, 0))
                a.e(and16(nxt + 2, 1, 15)); a.e(ushr4(nxt + 3, 1))
                a.e(tbl(nxt, 14, nxt)); a.e(tbl(nxt + 1, 14, nxt + 1))
                a.e(tbl(nxt + 2, 14, nxt + 2)); a.e(tbl(nxt + 3, 14, nxt + 3))
            for tok in range(8):
                bo = 64 * tok
                a.e(ldp_q(0, 1, wXp, bo)); a.e(ldp_q(2, 3, wXp, bo + 32))
                a.e(eor16(24 + tok, 24 + tok, 24 + tok))
                a.e(sdot(24 + tok, cur, 0)); a.e(sdot(24 + tok, cur + 1, 1))
                a.e(sdot(24 + tok, cur + 2, 2)); a.e(sdot(24 + tok, cur + 3, 3))
            for tok in range(8): a.e(scvtf4s(24 + tok, 24 + tok))
            for tok in range(8): a.e(fmla4s_e(16 + tok, 24 + tok, 12, si))
            a.e(A.add_i(wXp, wXp, 512))
        a.e(A.add_i(wWp, wWp, 128))
        a.e(subs_i(wQ, wQ, 1))
        a.bcond(0, lb + "qd")
        a.e(ldp_q(0, 1, wWp, 0))
        a.e(and16(4, 0, 15)); a.e(ushr4(5, 0)); a.e(and16(6, 1, 15)); a.e(ushr4(7, 1))
        a.e(tbl(4, 14, 4)); a.e(tbl(5, 14, 5)); a.e(tbl(6, 14, 6)); a.e(tbl(7, 14, 7))
        a.b(lb + "q")
        a.label(lb + "qd")
        a.e(A.mov(wT2, wD))
        for tok in range(8):
            emit_fin_store(a, 16 + tok, wT1, wT2)
            if tok < 7: a.e(A.add_r(wT2, wT2, 19))
        a.e(A.add_r(wW, wW, wRowB)); a.e(A.add_r(wP, wP, scRowB)); a.e(A.add_i(wD, wD, 8))
        a.e(A.add_i(wR0, wR0, 1)); a.b(lb + "r")

    elif variant == "b8_2pass_2r":
        # Two passes of b4_2r4t_pipe per row pair (weights stay hot in L1d across pass 0 and pass 1)
        a.label(lb + "r")
        a.e(A.sub_r(wT1, wR1, wR0)); a.e(A.cmp_i(wT1, 2)); a.bcond(3, lb + "end")
        a.e(A.movz(29, 0))
        a.label(lb + "p")
        a.e(A.mov(wWp, wW)); a.e(A.add_r(wW1, wW, wRowB))
        a.e(A.mov(wPp, wP)); a.e(A.add_r(wP1, wP, scRowB))
        a.e(lsl_i(wXp, 29, 8)); a.e(A.add_r(wXp, wX, wXp))  # pass0=+0, pass1=+256 (4*64B)
        a.e(lsr_i(wQ, wK, 8))
        for rv in range(16, 24): a.e(eor16(rv, rv, rv))
        a.label(lb + "q")
        a.e(ldr_d_o(12, wPp, 0)); a.e(fcvtl4s(12, 12)); a.e(A.add_i(wPp, wPp, 8))
        a.e(ldr_d_o(13, wP1, 0)); a.e(fcvtl4s(13, 13)); a.e(A.add_i(wP1, wP1, 8))
        a.e(prfm_s(1, wWp, 256)); a.e(prfm_s(1, wW1, 256))
        for si in range(4):
            wo = 32 * si
            a.e(ldp_q(0, 1, wWp, wo)); a.e(ldp_q(2, 3, wW1, wo))
            for k in range(4): a.e(and16(4 + k, k, 15)); a.e(ushr4(8 + k, k))
            for k in range(4): a.e(tbl(4 + k, 14, 4 + k)); a.e(tbl(8 + k, 14, 8 + k))
            for tok in range(4):
                bo = 64 * tok
                a.e(ldp_q(0, 1, wXp, bo)); a.e(ldp_q(2, 3, wXp, bo + 32))
                a.e(eor16(24 + tok, 24 + tok, 24 + tok)); a.e(eor16(28 + tok, 28 + tok, 28 + tok))
                a.e(sdot(24 + tok, 4, 0)); a.e(sdot(28 + tok, 6, 0))
                a.e(sdot(24 + tok, 8, 1)); a.e(sdot(28 + tok, 10, 1))
                a.e(sdot(24 + tok, 5, 2)); a.e(sdot(28 + tok, 7, 2))
                a.e(sdot(24 + tok, 9, 3)); a.e(sdot(28 + tok, 11, 3))
            for tok in range(4): a.e(scvtf4s(24 + tok, 24 + tok)); a.e(scvtf4s(28 + tok, 28 + tok))
            for tok in range(4): a.e(fmla4s_e(16 + tok, 24 + tok, 12, si)); a.e(fmla4s_e(20 + tok, 28 + tok, 13, si))
            a.e(A.add_i(wXp, wXp, 512))
        a.e(A.add_i(wWp, wWp, 128)); a.e(A.add_i(wW1, wW1, 128))
        a.e(subs_i(wQ, wQ, 1)); a.bcond(1, lb + "q")
        a.e(lsl_i(wT2, 29, 2)); a.e(mul_x(wT2, wT2, 19)); a.e(A.add_r(wT2, wD, wT2))
        for tok in range(4):
            emit_fin_store(a, 16 + tok, wT1, wT2); a.e(A.add_i(wT2, wT2, 8))
            emit_fin_store(a, 20 + tok, wT1, wT2)
            if tok < 3: a.e(A.sub_i(wT2, wT2, 8)); a.e(A.add_r(wT2, wT2, 19))
        a.e(A.add_i(29, 29, 1)); a.e(A.cmp_i(29, 2)); a.bcond(3, lb + "p")
        a.e(A.add_r(wW, wW, wRowB)); a.e(A.add_r(wW, wW, wRowB))
        a.e(A.add_r(wP, wP, scRowB)); a.e(A.add_r(wP, wP, scRowB))
        a.e(A.add_i(wD, wD, 16))
        a.e(A.add_i(wR0, wR0, 2)); a.b(lb + "r")

    elif variant == "b8_2pass_v13":
        # Two passes of b4_1r4t_v13 per row (matches current jyc2.py B=8 loop)
        a.label(lb + "r")
        a.e(A.cmp_r(wR0, wR1)); a.bcond(2, lb + "end")
        a.e(A.movz(29, 0))
        a.label(lb + "p")
        a.e(A.mov(wWp, wW)); a.e(A.mov(wPp, wP))
        a.e(lsl_i(wXp, 29, 8)); a.e(A.add_r(wXp, wX, wXp))
        a.e(lsr_i(wQ, wK, 8))
        for rv in range(16, 32): a.e(eor16(rv, rv, rv))
        a.label(lb + "q")
        a.e(prfm_s(1, wWp, 256))
        a.e(ldr_d_o(0, wPp, 0)); a.e(fcvtl4s(0, 0)); a.e(A.add_i(wPp, wPp, 8))
        for si in range(4):
            a.e(ldp_q(1, 2, wWp, 32 * si))
            a.e(and16(4, 1, 15)); a.e(ushr4(8, 1))
            a.e(and16(5, 2, 15)); a.e(ushr4(9, 2))
            a.e(tbl(4, 14, 4)); a.e(tbl(8, 14, 8))
            a.e(tbl(5, 14, 5)); a.e(tbl(9, 14, 9))
            for tok in range(4):
                bo = 64 * tok
                r0 = (24 + tok) if (si & 1) == 0 else (28 + tok)
                a.e(ldp_q(1, 2, wXp, bo)); a.e(ldp_q(12, 13, wXp, bo + 32))
                a.e(eor16(r0, r0, r0))
                a.e(sdot(r0, 4, 1)); a.e(sdot(r0, 8, 2))
                a.e(sdot(r0, 5, 12)); a.e(sdot(r0, 9, 13))
            base = 24 if (si & 1) == 0 else 28
            fp_b = 16 if (si & 1) == 0 else 20
            for tok in range(4): a.e(scvtf4s(base + tok, base + tok))
            for tok in range(4): a.e(fmla4s_e(fp_b + tok, base + tok, 0, si))
            a.e(A.add_i(wXp, wXp, 512))
        a.e(A.add_i(wWp, wWp, 128))
        a.e(subs_i(wQ, wQ, 1)); a.bcond(1, lb + "q")
        a.e(lsl_i(wT2, 29, 2)); a.e(mul_x(wT2, wT2, 19)); a.e(A.add_r(wT2, wD, wT2))
        for tok in range(4):
            a.e(fadd4s(16 + tok, 16 + tok, 20 + tok))
            emit_fin_store(a, 16 + tok, wT1, wT2)
            if tok < 3: a.e(A.add_r(wT2, wT2, 19))
        a.e(A.add_i(29, 29, 1)); a.e(A.cmp_i(29, 2)); a.bcond(3, lb + "p")
        a.e(A.add_r(wW, wW, wRowB)); a.e(A.add_r(wP, wP, scRowB)); a.e(A.add_i(wD, wD, 8))
        a.e(A.add_i(wR0, wR0, 1)); a.b(lb + "r")

    elif variant == "mv_k2_dual":
        # Exact jyc2 v1.1/v1.3 k2_tbl_dual for apples-to-apples check in same run
        a.label(lb + "r")
        a.e(A.sub_r(wT1, wR1, wR0)); a.e(A.cmp_i(wT1, 2)); a.bcond(3, lb + "end")
        a.e(A.mov(wWp, wW)); a.e(A.add_r(wW1, wW, wRowB))
        a.e(A.mov(wPp, wP)); a.e(A.add_r(wP1, wP, scRowB))
        a.e(A.mov(wXp, wX)); a.e(lsr_i(wQ, wK, 8))
        for rv in (20, 21, 22, 23): a.e(eor16(rv, rv, rv))
        a.label(lb + "q")
        a.e(ldr_d_o(12, wPp, 0)); a.e(fcvtl4s(12, 12)); a.e(A.add_i(wPp, wPp, 8))
        a.e(ldr_d_o(13, wP1, 0)); a.e(fcvtl4s(13, 13)); a.e(A.add_i(wP1, wP1, 8))
        a.e(prfm_s(1, wWp, 256)); a.e(prfm_s(1, wW1, 256))
        a.e(prfm_s(1, wWp, 320)); a.e(prfm_s(1, wW1, 320))
        for si in range(4):
            xo, wo = 64 * si, 32 * si
            a.e(ldp_q(24, 25, wXp, xo)); a.e(ldp_q(26, 27, wXp, xo + 32))
            a.e(ldp_q(0, 1, wWp, wo)); a.e(ldp_q(2, 3, wW1, wo))
            for k in range(4): a.e(and16(4 + k, k, 15)); a.e(ushr4(8 + k, k))
            for k in range(4): a.e(tbl(4 + k, 14, 4 + k)); a.e(tbl(8 + k, 14, 8 + k))
            a.e(eor16(28, 28, 28)); a.e(eor16(29, 29, 29))
            a.e(eor16(30, 30, 30)); a.e(eor16(31, 31, 31))
            a.e(sdot(28, 4, 24)); a.e(sdot(29, 8, 25))
            a.e(sdot(30, 6, 24)); a.e(sdot(31, 10, 25))
            a.e(sdot(28, 5, 26)); a.e(sdot(29, 9, 27))
            a.e(sdot(30, 7, 26)); a.e(sdot(31, 11, 27))
            a.e(add4s(28, 28, 29)); a.e(add4s(30, 30, 31))
            a.e(scvtf4s(28, 28)); a.e(scvtf4s(30, 30))
            a.e(fmla4s_e(20 + (si & 1), 28, 12, si))
            a.e(fmla4s_e(22 + (si & 1), 30, 13, si))
        a.e(A.add_i(wXp, wXp, 256)); a.e(A.add_i(wWp, wWp, 128)); a.e(A.add_i(wW1, wW1, 128))
        a.e(subs_i(wQ, wQ, 1)); a.bcond(1, lb + "q")
        a.e(fadd4s(20, 20, 21)); emit_fin_store(a, 20, wT1, wD); a.e(A.add_i(wD, wD, 8))
        a.e(fadd4s(22, 22, 23)); emit_fin_store(a, 22, wT1, wD); a.e(A.add_i(wD, wD, 8))
        a.e(A.add_r(wW, wW, wRowB)); a.e(A.add_r(wW, wW, wRowB))
        a.e(A.add_r(wP, wP, scRowB)); a.e(A.add_r(wP, wP, scRowB))
        a.e(A.add_i(wR0, wR0, 2)); a.b(lb + "r")
    else:
        raise ValueError(variant)
    a.label(lb + "end")


def x_val(tok, k):
    return ((tok * 29 + k * 17 + 3) % 127) - 63


def ref_mm(B, K, pat=0xD2A460E18539C627, sc_vals=(0.0625, 0.125, -0.09375, 0.15625)):
    wb = pat.to_bytes(8, "little")
    out = []
    for tok in range(B):
        acc = 0.0
        for b in range(K // 32):
            dot = 0
            for j in range(16):
                byte = wb[(b * 16 + j) & 7]
                lo = J.TABLO[byte & 15]
                hi = J.TABLO[(byte >> 4) & 15]
                dot += lo * x_val(tok, b * 32 + j) + hi * x_val(tok, b * 32 + j + 16)
            acc += float(dot) * sc_vals[(b >> 1) & 3]
        out.append(int(round(acc)))
    return out


def build_elf(path: Path, variant: str, R: int, K: int, L: int, passes: int, nthreads: int, B: int, sched="atomic", grain=32):
    assert K % 256 == 0 and R % (2 * grain if sched == "atomic" else 2) == 0
    w_bytes = (R * K) // 2
    sc_bytes = (R * (K // 64)) * 2
    layer_stride = (w_bytes + sc_bytes + 4095) & ~4095
    syn_off = 64
    stk_off = 4096
    off_x = (stk_off + nthreads * 16384 + 4095) & ~4095
    off_y = (off_x + B * K + 4095) & ~4095
    off_w = (off_y + B * R * 8 + 4095) & ~4095
    arena_sz = off_w + L * layer_stride

    a = A.Asm()
    emit_mmap(a, arena_sz, 28)
    tab_b = bytes([v & 0xFF for v in J.TABLO])
    for i in range(0, 16, 8):
        load_imm(a, 0, int.from_bytes(tab_b[i:i+8], "little"))
        a.e(str_o(0, 28, i))
    load_imm(a, 0, 0x0F0F0F0F0F0F0F0F)
    a.e(str_o(0, 28, 16)); a.e(str_o(0, 28, 24))

    # Fill X in packed layout: for g in 0..K/64-1, tok in 0..B-1, j in 0..63
    load_imm(a, 0, off_x); a.e(A.add_r(0, 0, 28))
    a.e(A.movz(1, 0))  # g
    load_imm(a, 6, K // 64)
    a.label("xg")
    a.e(A.movz(2, 0))  # tok
    a.label("xt")
    a.e(A.movz(3, 0))  # j
    a.label("xj")
    # k = g*64 + j; val = ((tok*29 + k*17 + 3) % 127) - 63
    a.e(lsl_i(4, 1, 6)); a.e(A.add_r(4, 4, 3))
    a.e(A.movz(5, 17)); a.e(mul_x(4, 4, 5))
    a.e(A.movz(5, 29)); a.e(mul_x(5, 2, 5))
    a.e(A.add_r(4, 4, 5)); a.e(A.add_i(4, 4, 3))
    a.e(A.movz(5, 127)); a.e(A.udiv(7, 4, 5)); a.e(A.msub(4, 7, 5, 4))
    a.e(A.sub_i(4, 4, 63)); a.e(A.strb(4, 0)); a.e(A.add_i(0, 0, 1))
    a.e(A.add_i(3, 3, 1)); a.e(A.cmp_i(3, 64)); a.bcond(3, "xj")
    a.e(A.add_i(2, 2, 1)); a.e(A.cmp_i(2, B)); a.bcond(3, "xt")
    a.e(A.add_i(1, 1, 1)); a.e(A.cmp_r(1, 6)); a.bcond(3, "xg")

    pat = 0xD2A460E18539C627
    sc_pat = struct.unpack("<Q", struct.pack("<4e", 0.0625, 0.125, -0.09375, 0.15625))[0]
    load_imm(a, 20, off_w); a.e(A.add_r(20, 20, 28))
    a.e(A.movz(21, 0))
    a.label("fl")
    a.e(A.mov(0, 20)); load_imm(a, 1, w_bytes // 8); load_imm(a, 2, pat)
    a.label("fw"); a.e(str_post_x(2, 0)); a.e(subs_i(1, 1, 1)); a.bcond(1, "fw")
    load_imm(a, 1, sc_bytes // 8); load_imm(a, 2, sc_pat)
    a.label("fs"); a.e(str_post_x(2, 0)); a.e(subs_i(1, 1, 1)); a.bcond(1, "fs")
    load_imm(a, 0, layer_stride); a.e(A.add_r(20, 20, 0))
    a.e(A.add_i(21, 21, 1)); a.e(A.cmp_i(21, L)); a.bcond(3, "fl")

    load_imm(a, 26, syn_off); a.e(A.add_r(26, 26, 28))
    a.e(str_o(31, 26, 0)); a.e(str_o(31, 26, 64))
    a.e(A.movz(27, 0))
    if nthreads > 1:
        for tid in range(1, nthreads):
            load_imm(a, 1, stk_off + tid * 16384 + 16384 - 64); a.e(A.add_r(1, 1, 28))
            load_imm(a, 0, 0x00010F00)
            a.e(A.movz(2, 0)); a.e(A.movz(3, 0)); a.e(A.movz(4, 0))
            a.e(A.movz(8, 220)); a.e(A.SVC)
            a.cbnz(0, f"sp_ok_{tid}")
            a.e(A.movz(27, tid)); a.b("worker_go")
            a.label(f"sp_ok_{tid}")

    a.label("worker_go")
    if sched == "static":
        rows_per = R // nthreads
        load_imm(a, 20, rows_per); a.e(mul_x(21, 27, 20)); a.e(A.add_r(22, 21, 20))
        a.e(A.movz(23, 0))
        a.label("pass_lp")
        a.e(A.movz(24, 0))
        load_imm(a, 25, off_w); a.e(A.add_r(25, 25, 28))
        a.label("lay_lp")
        a.e(A.mov(0, 25))
        load_imm(a, 1, off_x); a.e(A.add_r(1, 1, 28))
        load_imm(a, 2, w_bytes); a.e(A.add_r(2, 25, 2))
        load_imm(a, 3, off_y); a.e(A.add_r(3, 3, 28))
        a.e(A.mov(4, 21)); a.e(A.mov(5, 22)); load_imm(a, 6, K); load_imm(a, 18, R)
        emit_mm_kernel(a, variant, f"s{len(a.w)}")
        load_imm(a, 0, layer_stride); a.e(A.add_r(25, 25, 0))
        a.e(A.add_i(24, 24, 1)); a.e(A.cmp_i(24, L)); a.bcond(3, "lay_lp")
        a.e(A.add_i(23, 23, 1)); load_imm(a, 0, passes); a.e(A.cmp_r(23, 0)); a.bcond(3, "pass_lp")
    else:
        chunks_per_layer = R // grain
        total_chunks = passes * L * chunks_per_layer
        a.label("at_loop")
        a.e(A.movz(0, 1)); a.e(A.add_i(1, 26, 64)); a.e(ldadd_w(0, 1, 19))
        load_imm(a, 9, total_chunks); a.e(A.cmp_r(19, 9)); a.bcond(A.GE, "at_done")
        load_imm(a, 9, chunks_per_layer)
        a.e(A.udiv(10, 19, 9))
        a.e(A.msub(11, 10, 9, 19))
        load_imm(a, 9, L)
        a.e(A.udiv(12, 10, 9))
        a.e(A.msub(13, 12, 9, 10))
        load_imm(a, 9, layer_stride); a.e(mul_x(25, 13, 9))
        load_imm(a, 9, off_w); a.e(A.add_r(25, 25, 9)); a.e(A.add_r(25, 25, 28))
        load_imm(a, 9, grain); a.e(mul_x(4, 11, 9)); a.e(A.add_r(5, 4, 9))
        a.e(A.mov(0, 25))
        load_imm(a, 1, off_x); a.e(A.add_r(1, 1, 28))
        load_imm(a, 2, w_bytes); a.e(A.add_r(2, 25, 2))
        load_imm(a, 3, off_y); a.e(A.add_r(3, 3, 28))
        load_imm(a, 6, K); load_imm(a, 18, R)
        emit_mm_kernel(a, variant, f"a{len(a.w)}")
        a.b("at_loop")
        a.label("at_done")

    if nthreads > 1:
        a.cbz(27, "main_wait")
        a.e(dmb_ish())
        a.e(A.movz(0, 1)); a.e(ldadd_w(0, 26, 1))
        a.e(A.movz(0, 0)); a.e(A.movz(8, 93)); a.e(A.SVC)
        a.label("main_wait")
        a.e(ldr_w(0, 26, 0)); a.e(A.cmp_i(0, nthreads - 1)); a.bcond(A.GE, "main_done")
        a.e(yield_i()); a.b("main_wait")
        a.label("main_done"); a.e(dmb_ish())

    # Print Y[tok*R + 0] and Y[tok*R + R-1] for tok = 0..B-1
    load_imm(a, 20, off_y); a.e(A.add_r(20, 20, 28))
    for tok in range(B):
        load_imm(a, 1, tok * R * 8); a.e(A.add_r(21, 20, 1))
        a.e(ldr_o(0, 21, 0)); emit_print_i64(a, 0)
        load_imm(a, 1, (R - 1) * 8); a.e(A.add_r(21, 21, 1))
        a.e(ldr_o(0, 21, 0)); emit_print_i64(a, 0)
    a.e(A.movz(0, 0)); a.e(A.movz(8, 93)); a.e(A.SVC)
    a.link()
    A.write_elf(a.w, str(path))


def run_emu_selftest():
    import arm64_emu as E
    with tempfile.TemporaryDirectory(prefix="jy_mmlab_emu_") as td:
        d = Path(td)
        for v, B in [
            ("mv_k2_dual", 1),
            ("b4_1r4t_v13", 4), ("b4_1r4t_64w", 4), ("b4_2r4t", 4), ("b4_2r4t_pipe", 4), ("b4_2r4t_dualx", 4),
            ("b8_2pass_v13", 8), ("b8_2pass_2r", 8), ("b8_1r8t", 8), ("b8_1r8t_pipe", 8),
            ("b8_2r8t", 8), ("b8_2r8t_dual", 8), ("b8_2r8t_sp", 8),
        ]:
            ref = ref_mm(B, 256)
            elf = d / f"{v}.elf"
            build_elf(elf, v, 4, 256, 1, 1, 1, B, sched="static")
            emu = E.AArch64Emu(str(elf), cwd=str(d))
            rc = emu.run()
            got = [int(x) for x in emu.stdout.decode().split()]
            exp = []
            for r in ref: exp.extend([r, r])
            assert rc == 0 and got == exp, (v, rc, got, exp)
            print(f"EMU PARITY {v:16s} B={B}: OK {ref}", flush=True)


def main():
    if "--emu" in sys.argv:
        run_emu_selftest()
        return
    out = {"parity": {}, "bench": {}}
    with tempfile.TemporaryDirectory(prefix="jy_mmlab_") as td:
        d = Path(td)
        R_p, K_p = 16, 512
        for v, B in [
            ("mv_k2_dual", 1),
            ("b4_1r4t_v13", 4), ("b4_1r4t_64w", 4), ("b4_2r4t", 4), ("b4_2r4t_pipe", 4), ("b4_2r4t_dualx", 4),
            ("b8_2pass_v13", 8), ("b8_2pass_2r", 8), ("b8_1r8t", 8), ("b8_1r8t_pipe", 8),
            ("b8_2r8t", 8), ("b8_2r8t_dual", 8), ("b8_2r8t_sp", 8),
        ]:
            ref = ref_mm(B, K_p)
            exp = []
            for r in ref: exp.extend([r, r])
            elf = d / f"p_{v}.elf"
            build_elf(elf, v, R_p, K_p, 1, 1, 1, B, sched="static")
            r = subprocess.run([str(elf)], capture_output=True, text=True)
            assert r.returncode == 0, (v, r.returncode, r.stderr)
            got = [int(x) for x in r.stdout.split()]
            assert got == exp, (v, got, exp)
            out["parity"][v] = {"B": B, "ref": ref, "diff": 0}
            print(f"  PARITY {v:16s} B={B}: OK diff=0 ref={ref[:4]}", flush=True)
        # Multi-thread atomic parity check on winning families
        for v, B in [("b4_2r4t_pipe", 4), ("b8_1r8t_pipe", 8), ("b8_2r8t_dual", 8), ("b8_2r8t_sp", 8)]:
            ref = ref_mm(B, K_p)
            exp = []
            for r in ref: exp.extend([r, r])
            elf = d / f"pa_{v}.elf"
            build_elf(elf, v, 256, K_p, 2, 2, 8, B, sched="atomic", grain=32)
            got = [int(x) for x in subprocess.check_output([str(elf)], text=True).split()]
            assert got == exp, (v, got, exp)
            print(f"  PARITY {v:16s} T=8 atomic g=32: OK diff=0", flush=True)

        R, K, L = 2048, 4096, 4
        configs = [
            # Peak SDOT roof
            ("peak_sdot",     4, 1, "7",       "static", 32, 2, 10),
            ("peak_sdot",     4, 8, "0-7",     "atomic", 32, 2, 10),
            # MATVEC4 baseline
            ("mv_k2_dual",    1, 8, "0-7",     "atomic", 32, 2, 8),
            # B=4 T=1 sweep
            ("b4_1r4t_v13",   4, 1, "7",       "static", 32, 1, 4),
            ("b4_1r4t_64w",   4, 1, "7",       "static", 32, 1, 4),
            ("b4_2r4t",       4, 1, "7",       "static", 32, 1, 4),
            ("b4_2r4t_pipe",  4, 1, "7",       "static", 32, 1, 4),
            ("b4_2r4t_dualx", 4, 1, "7",       "static", 32, 1, 4),
            # B=4 T=8 sweep (+ grain check)
            ("b4_1r4t_v13",   4, 8, "0-7",     "atomic", 32, 2, 8),
            ("b4_1r4t_64w",   4, 8, "0-7",     "atomic", 32, 2, 8),
            ("b4_2r4t",       4, 8, "0-7",     "atomic", 32, 2, 8),
            ("b4_2r4t_pipe",  4, 8, "0-7",     "atomic", 32, 2, 8),
            ("b4_2r4t_pipe",  4, 8, "0-7",     "atomic", 16, 2, 8),
            ("b4_2r4t_pipe",  4, 8, "0-7",     "atomic", 64, 2, 8),
            ("b4_2r4t_dualx", 4, 8, "0-7",     "atomic", 32, 2, 8),
            # B=8 T=1 sweep
            ("b8_2pass_v13",  8, 1, "7",       "static", 32, 1, 3),
            ("b8_2pass_2r",   8, 1, "7",       "static", 32, 1, 3),
            ("b8_1r8t",       8, 1, "7",       "static", 32, 1, 3),
            ("b8_1r8t_pipe",  8, 1, "7",       "static", 32, 1, 3),
            ("b8_2r8t",       8, 1, "7",       "static", 32, 1, 3),
            ("b8_2r8t_dual",  8, 1, "7",       "static", 32, 1, 3),
            ("b8_2r8t_sp",    8, 1, "7",       "static", 32, 1, 3),
            # B=8 T=8 sweep (+ grain check)
            ("b8_2pass_v13",  8, 8, "0-7",     "atomic", 32, 2, 6),
            ("b8_2pass_2r",   8, 8, "0-7",     "atomic", 32, 2, 6),
            ("b8_1r8t",       8, 8, "0-7",     "atomic", 32, 2, 6),
            ("b8_1r8t_pipe",  8, 8, "0-7",     "atomic", 32, 2, 6),
            ("b8_2r8t",       8, 8, "0-7",     "atomic", 32, 2, 6),
            ("b8_2r8t_dual",  8, 8, "0-7",     "atomic", 32, 2, 6),
            ("b8_2r8t_dual",  8, 8, "0-7",     "atomic", 16, 2, 6),
            ("b8_2r8t_dual",  8, 8, "0-7",     "atomic", 64, 2, 6),
            ("b8_2r8t_sp",    8, 8, "0-7",     "atomic", 32, 2, 6),
        ]
        for v, B, nt, cpus, sc, gr, pa, pb in configs:
            tag = f"{v}_T{nt}_{cpus}_{sc[0]}{gr if sc=='atomic' else ''}"
            ea = d / f"b_{tag}_a.elf"
            eb = d / f"b_{tag}_b.elf"
            build_elf(ea, v, R, K, L, pa, nt, B, sched=sc, grain=gr)
            build_elf(eb, v, R, K, L, pb, nt, B, sched=sc, grain=gr)
            subprocess.run(["taskset", "-c", cpus, str(ea)], check=True, stdout=subprocess.DEVNULL)
            ts = []
            for _ in range(5):
                t0 = time.perf_counter(); subprocess.run(["taskset", "-c", cpus, str(ea)], check=True, stdout=subprocess.DEVNULL); t1 = time.perf_counter()
                t2 = time.perf_counter(); subprocess.run(["taskset", "-c", cpus, str(eb)], check=True, stdout=subprocess.DEVNULL); t3 = time.perf_counter()
                ts.append(((t3 - t2) - (t1 - t0)) * 1000.0 / (pb - pa))
            ts.sort()
            med = round(ts[2], 3)
            per_tok = round(med / B, 3)
            vs_fp = round(30.222 / per_tok, 2)
            out["bench"][tag] = {"B": B, "median_ms": med, "min_ms": round(ts[0], 3), "max_ms": round(ts[-1], 3), "ms_per_tok": per_tok, "vs_np30p22_x": vs_fp}
            print(f"  BENCH {tag:34s}: {med:6.3f} ms [{ts[0]:.3f},{ts[-1]:.3f}]  {per_tok:5.3f}/tok  {vs_fp:5.2f}x", flush=True)
    print("=== MM_LAB_JSON ===")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
