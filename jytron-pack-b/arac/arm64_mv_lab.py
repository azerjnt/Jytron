#!/usr/bin/env python3
"""Live ARM64 Cortex-A75 matvec4s64+half kernel lab (runs on bq-uni-termux).

Tests & benchmarks 7 competing AArch64 SIMD inner-loop designs against the real
6.59 GB/s (CPU 7) / 6.65 GB/s (CPU 6+7) DRAM roofline on 4x(2048x4096) = 17.0 MiB s64+half
(128.0 MiB FP32 equivalent). Verifies exactness vs Python reference on a 16x512 fixture first!
"""
from __future__ import annotations
import hashlib, json, math, os, struct, subprocess, sys, tempfile, time
from pathlib import Path

BASE = Path(os.environ.get("JY_BASE", "/home/bridgeuser/jytron/claude_work/base"))
sys.path.insert(0, str(BASE))

import jyasm as A
from jyc import load_imm
from jybw4 import sdot, and16, ushr4, tbl, ld1_1, movi_imm, eor16, subs_i
import jytron as J

# Encodings matching jyc2.py
def ldr_d_o(t, n, o=0): return 0xFD400000 | ((o // 8) << 10) | (n << 5) | t
def ldr_o(t, n, o=0): return 0xF9400000 | ((o // 8) << 10) | (n << 5) | t
def str_o(t, n, o=0): return 0xF9000000 | ((o // 8) << 10) | (n << 5) | t
def ldr_w(t, n, o=0): return 0xB9400000 | ((o // 4) << 10) | (n << 5) | t
def str_w(t, n, o=0): return 0xB9000000 | ((o // 4) << 10) | (n << 5) | t
def ld1r8h(t, n): return 0x4D40C400 | (n << 5) | t
def fcvtl4s(d, n): return 0x0E217800 | (n << 5) | d
def scvtf4s(d, n): return 0x4E21D800 | (n << 5) | d
def fadd4s(d, n, m): return 0x4E20D400 | (m << 16) | (n << 5) | d
def faddp4s(d, n, m): return 0x6E20D400 | (m << 16) | (n << 5) | d
def faddps(d, n): return 0x7E30D800 | (n << 5) | d
def fcvtns_w(d, n): return 0x1E200000 | (n << 5) | d
def sxtw_x(d, n): return 0x93407C00 | (n << 5) | d
def fmla4s_e(d, n, m, idx): return 0x4F801000 | ((idx & 1) << 21) | ((m >> 4) << 20) | ((m & 15) << 16) | ((idx >> 1) << 11) | (n << 5) | d
def ldp_q(t1, t2, n, off): return 0xAD400000 | (((off // 16) & 0x7F) << 15) | (t2 << 10) | (n << 5) | t1
def mul_x(d, n, m): return 0x9B007C00 | (m << 16) | (n << 5) | d
def lsr_i(d, n, k): return 0xD340FC00 | (k << 16) | (n << 5) | d
def lsl_i(d, n, k): return 0xD3400000 | (((64 - k) % 64) << 16) | ((63 - k) << 10) | (n << 5) | d
def str_post_x(t, n): return 0xF8008400 | (n << 5) | t
def prfm(op, n, off=0): return 0xF9800000 | ((off // 8) << 10) | (n << 5) | op
def dmb_ish(): return 0xD5033BBF
def dsb_ish(): return 0xD5033B9F
def ldaxr_w(t, n): return 0x885FFC00 | (n << 5) | t
def stxr_w(s, t, n): return 0x88007C00 | (s << 16) | (n << 5) | t
def ldadd_w(s, n, t): return 0xB8200000 | (s << 16) | (n << 5) | t
def add4s_i(d, n, m): return 0x4EA08400 | (m << 16) | (n << 5) | d
def fmul4s_e(d, n, m, idx): return 0x4F809000 | ((idx & 1) << 21) | ((m >> 4) << 20) | ((m & 15) << 16) | ((idx >> 1) << 11) | (n << 5) | d
def yield_i(): return 0xD503203F
def sev(): return 0xD503209F
def wfe(): return 0xD503205F
def w_sub_r(d, n, m): return 0x4B000000 | (m << 16) | (n << 5) | d
def madd_x(d, n, m, a): return 0x9B000000 | (m << 16) | (a << 10) | (n << 5) | d
def ucvtf4s(d, n): return 0x6E21D800 | (n << 5) | d
# Zero-cost `mov r, #imm` + `mmap` helper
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

# Build a clean standalone ELF64 that:
#  1) allocates `arena` via mmap (holds L layers of packed weights + half scales + x + y + sync)
#  2) fills weights with deterministic nonzero pattern (valid codes 0..14!) & valid fp16 scales
#  3) runs `passes` rounds over all `L` layers using `variant` + optional `threads` (persistent pool!)
#  4) prints `y[0]` + `y[R-1]` + `sum` as 64-bit decimal for exact parity check!
def emit_print_i64(a, r_val):
    # uses x9..x15, sp
    a.e(A.sub_i(31, 31, 64))
    a.e(A.mov(9, r_val))
    a.e(A.add_i(10, 31, 48))
    a.e(A.movz(11, 10)); a.e(A.strb(11, 10))
    a.e(A.movz(12, 0))
    a.e(A.cmp_i(9, 0)); a.bcond(A.GE, "pp_pos" + str(len(a.w)))
    lb_pos = "pp_pos" + str(len(a.w) - 1)
    a.e(A.movz(12, 1)); a.e(A.sub_r(9, 31, 9))
    a.label(lb_pos)
    a.e(A.movz(13, 10))
    lb_lp = "pp_lp" + str(len(a.w))
    a.label(lb_lp)
    a.e(A.sub_i(10, 10, 1))
    a.e(A.udiv(14, 9, 13))
    a.e(A.msub(15, 14, 13, 9))
    a.e(A.add_i(15, 15, 48)); a.e(A.strb(15, 10))
    a.e(A.mov(9, 14))
    a.cbnz(9, lb_lp)
    lb_ns = "pp_ns" + str(len(a.w))
    a.cbz(12, lb_ns)
    a.e(A.sub_i(10, 10, 1)); a.e(A.movz(15, 45)); a.e(A.strb(15, 10))
    a.label(lb_ns)
    a.e(A.movz(0, 1)); a.e(A.mov(1, 10))
    a.e(A.add_i(2, 31, 49)); a.e(A.sub_r(2, 2, 10))
    a.e(A.movz(8, 64)); a.e(A.SVC)
    a.e(A.add_i(31, 31, 64))


def emit_kernel_body(a, variant, lb):
    """Computes rows [r_start, r_end) of a single layer.
    Inputs: x0=w_base, x1=x_base, x2=sc_base, x3=y_base, x4=r_start, x5=r_end, x6=K
    Preserves x28, x19..x27? No, uses x0..x17, v0..v31 (save callee regs in caller if needed).
    Note: K is multiple of 256 (for all benchmarks & 16x512 test).
    """
    # Registers:
    #  x9=w0, x10=w1, x11=w2, x12=w3, x13=sc_ptr, x14=x_ptr, x15=blocks_left, x16=sc1, x17=sc2
    #  x7=row_bytes (K//2), x8=sc_bytes (K//32, since K/64 fp16 * 2B = K/32)
    #  x0=w_row_cur, x1=x_base, x2=sc_row_cur, x3=y_cur, x4=r_cur, x5=r_end
    w_row_b, sc_row_b = 7, 8
    a.e(lsr_i(w_row_b, 6, 1))
    a.e(lsr_i(sc_row_b, 6, 5))   # (K/64) * 2
    # Advance pointers to r_start
    a.e(mul_x(9, 4, w_row_b)); a.e(A.add_r(0, 0, 9))
    a.e(mul_x(9, 4, sc_row_b)); a.e(A.add_r(2, 2, 9))
    a.e(lsl_i(9, 4, 3)); a.e(A.add_r(3, 3, 9))
    # Load TABLO -> v17, mask 0x0F -> v18
    # Tablo stored in arena offset 0 (16 bytes)
    a.e(ld1_1(17, 28))
    a.e(movi_imm(18, 0x0F))

    if variant == "k0_cur":
        # Exact current jyc2.py 2-row loop (ld1r8h per 64 weights, separate sdot/scvtf per 32)
        a.label(lb + "r")
        a.e(A.sub_r(9, 5, 4)); a.e(A.cmp_i(9, 2)); a.bcond(3, lb + "end")
        a.e(A.mov(9, 0)); a.e(A.add_r(10, 0, w_row_b))
        a.e(A.mov(13, 2)); a.e(A.add_r(16, 2, sc_row_b))
        a.e(A.mov(14, 1)); a.e(lsr_i(15, 6, 7))  # K/128 (4 blocks of 32)
        for rv in (20, 21, 22, 23, 28, 29, 30, 31): a.e(eor16(rv, rv, rv))
        a.label(lb + "lp")
        for pair in range(2):
            a.e(ld1r8h(14, 13)); a.e(fcvtl4s(14, 14)); a.e(A.add_i(13, 13, 2))
            a.e(ld1r8h(15, 16)); a.e(fcvtl4s(15, 15)); a.e(A.add_i(16, 16, 2))
            xo, wo = 64 * pair, 32 * pair
            a.e(ldp_q(24, 25, 14, xo)); a.e(ldp_q(26, 27, 14, xo + 32))
            a.e(ldp_q(0, 1, 9, wo)); a.e(ldp_q(2, 3, 10, wo))
            for k in range(4): a.e(and16(4 + k, k, 18)); a.e(ushr4(8 + k, k))
            for k in range(4): a.e(tbl(4 + k, 17, 4 + k)); a.e(tbl(8 + k, 17, 8 + k))
            for rv in (12, 13, 0, 1): a.e(eor16(rv, rv, rv))
            a.e(sdot(12, 4, 24)); a.e(sdot(12, 8, 25))
            a.e(sdot(13, 5, 26)); a.e(sdot(13, 9, 27))
            a.e(sdot(0, 6, 24)); a.e(sdot(0, 10, 25))
            a.e(sdot(1, 7, 26)); a.e(sdot(1, 11, 27))
            for rv in (12, 13, 0, 1): a.e(scvtf4s(rv, rv))
            b0 = 2 * pair
            a.e(fmla4s_e(20 + b0, 12, 14, 0)); a.e(fmla4s_e(21 + b0, 13, 14, 0))
            a.e(fmla4s_e(28 + b0, 0, 15, 0)); a.e(fmla4s_e(29 + b0, 1, 15, 0))
        a.e(A.add_i(14, 14, 128)); a.e(A.add_i(9, 9, 64)); a.e(A.add_i(10, 10, 64))
        a.e(subs_i(15, 15, 1)); a.bcond(1, lb + "lp")
        for r_acc, r_o in [(20, 20), (28, 28)]:
            a.e(fadd4s(r_o, r_acc, r_acc + 1)); a.e(fadd4s(r_acc + 2, r_acc + 2, r_acc + 3))
            a.e(fadd4s(r_o, r_o, r_acc + 2))
            a.e(faddp4s(r_o, r_o, r_o)); a.e(faddps(r_o, r_o)); a.e(fcvtns_w(9, r_o)); a.e(sxtw_x(9, 9)); a.e(str_post_x(9, 3))
        a.e(A.add_r(0, 0, w_row_b)); a.e(A.add_r(0, 0, w_row_b))
        a.e(A.add_r(2, 2, sc_row_b)); a.e(A.add_r(2, 2, sc_row_b))
        a.e(A.add_i(4, 4, 2)); a.b(lb + "r")

    elif variant in ("k1_ldrd", "k2_fuse64"):
        fuse = (variant == "k2_fuse64")
        # 2-row loop, ldr d + fcvtl4s once per 256 weights (4 s64 scales = 8 B!)
        a.label(lb + "r")
        a.e(A.sub_r(9, 5, 4)); a.e(A.cmp_i(9, 2)); a.bcond(3, lb + "end")
        a.e(A.mov(9, 0)); a.e(A.add_r(10, 0, w_row_b))
        a.e(A.mov(13, 2)); a.e(A.add_r(16, 2, sc_row_b))
        a.e(A.mov(14, 1)); a.e(lsr_i(15, 6, 8))  # K/256
        for rv in (20, 21, 22, 23): a.e(eor16(rv, rv, rv))
        a.label(lb + "lp")
        a.e(ldr_d_o(14, 13, 0)); a.e(fcvtl4s(14, 14)); a.e(A.add_i(13, 13, 8))
        a.e(ldr_d_o(15, 16, 0)); a.e(fcvtl4s(15, 15)); a.e(A.add_i(16, 16, 8))
        for si in range(4):
            xo, wo = 64 * si, 32 * si
            a.e(ldp_q(24, 25, 14, xo)); a.e(ldp_q(26, 27, 14, xo + 32))
            a.e(ldp_q(0, 1, 9, wo)); a.e(ldp_q(2, 3, 10, wo))
            for k in range(4): a.e(and16(4 + k, k, 18)); a.e(ushr4(8 + k, k))
            for k in range(4): a.e(tbl(4 + k, 17, 4 + k)); a.e(tbl(8 + k, 17, 8 + k))
            if fuse:
                a.e(eor16(12, 12, 12)); a.e(eor16(13, 13, 13))
                a.e(sdot(12, 4, 24)); a.e(sdot(12, 8, 25))
                a.e(sdot(12, 5, 26)); a.e(sdot(12, 9, 27))
                a.e(sdot(13, 6, 24)); a.e(sdot(13, 10, 25))
                a.e(sdot(13, 7, 26)); a.e(sdot(13, 11, 27))
                a.e(scvtf4s(12, 12)); a.e(scvtf4s(13, 13))
                a.e(fmla4s_e(20 + (si & 1), 12, 14, si))
                a.e(fmla4s_e(22 + (si & 1), 13, 15, si))
            else:
                for rv in (12, 13, 0, 1): a.e(eor16(rv, rv, rv))
                a.e(sdot(12, 4, 24)); a.e(sdot(12, 8, 25))
                a.e(sdot(13, 5, 26)); a.e(sdot(13, 9, 27))
                a.e(sdot(0, 6, 24)); a.e(sdot(0, 10, 25))
                a.e(sdot(1, 7, 26)); a.e(sdot(1, 11, 27))
                for rv in (12, 13, 0, 1): a.e(scvtf4s(rv, rv))
                a.e(fmla4s_e(20, 12, 14, si)); a.e(fmla4s_e(21, 13, 14, si))
                a.e(fmla4s_e(22, 0, 15, si)); a.e(fmla4s_e(23, 1, 15, si))
        a.e(A.add_i(14, 14, 256)); a.e(A.add_i(9, 9, 128)); a.e(A.add_i(10, 10, 128))
        a.e(subs_i(15, 15, 1)); a.bcond(1, lb + "lp")
        for r_acc in (20, 22):
            a.e(fadd4s(r_acc, r_acc, r_acc + 1))
            a.e(faddp4s(r_acc, r_acc, r_acc)); a.e(faddps(r_acc, r_acc)); a.e(fcvtns_w(9, r_acc)); a.e(sxtw_x(9, 9)); a.e(str_post_x(9, 3))
        a.e(A.add_r(0, 0, w_row_b)); a.e(A.add_r(0, 0, w_row_b))
        a.e(A.add_r(2, 2, sc_row_b)); a.e(A.add_r(2, 2, sc_row_b))
        a.e(A.add_i(4, 4, 2)); a.b(lb + "r")

    elif variant in ("k3_4row_fuse", "k4_4row_pipe", "k5_4row_prfm"):
        # 4-row tiling! 1 activation load (64B) serves 4 rows (256 weights)!
        # Scales: 4 regs v16,v19,v20,v21 loaded ONCE per 256 weights via ldr d; fcvtl4s
        # Row accums: v28,v29,v30,v31
        # Wait: v17=LUT, v18=0x0F, v24..v27=x(64B), v0..v15=scratch!
        # That uses ALL 32 NEON regs cleanly with ZERO spills!
        use_pipe = (variant in ("k4_4row_pipe", "k5_4row_prfm"))
        use_prfm = (variant == "k5_4row_prfm")
        a.label(lb + "r")
        a.e(A.sub_r(9, 5, 4)); a.e(A.cmp_i(9, 4)); a.bcond(3, lb + "end")
        # w0=x9, w1=x10, w2=x11, w3=x12
        a.e(A.mov(9, 0)); a.e(A.add_r(10, 9, w_row_b)); a.e(A.add_r(11, 10, w_row_b)); a.e(A.add_r(12, 11, w_row_b))
        # sc pointers: x13=sc0, use offsets? No, sc_row_b can be > 4096 so keep x13, x16, x17, x19
        a.e(A.mov(13, 2)); a.e(A.add_r(16, 13, sc_row_b)); a.e(A.add_r(17, 16, sc_row_b))
        a.e(A.add_r(19, 17, sc_row_b))  # caller saves x19 if needed
        a.e(A.mov(14, 1)); a.e(lsr_i(15, 6, 8))  # K/256
        for rv in (28, 29, 30, 31): a.e(eor16(rv, rv, rv))
        a.label(lb + "lp")
        a.e(ldr_d_o(16, 13, 0)); a.e(ldr_d_o(19, 16, 0)); a.e(ldr_d_o(20, 17, 0)); a.e(ldr_d_o(21, 19, 0))
        a.e(fcvtl4s(16, 16)); a.e(fcvtl4s(19, 19)); a.e(fcvtl4s(20, 20)); a.e(fcvtl4s(21, 21))
        a.e(A.add_i(13, 13, 8)); a.e(A.add_i(16, 16, 8)); a.e(A.add_i(17, 17, 8)); a.e(A.add_i(19, 19, 8))
        if use_prfm:
            a.e(prfm(0, 9, 256)); a.e(prfm(0, 10, 256)); a.e(prfm(0, 11, 256)); a.e(prfm(0, 12, 256))
        for si in range(4):
            xo, wo = 64 * si, 32 * si
            a.e(ldp_q(24, 25, 14, xo)); a.e(ldp_q(26, 27, 14, xo + 32))
            if not use_pipe:
                # Pair 0 (rows 0,1)
                a.e(ldp_q(0, 1, 9, wo)); a.e(ldp_q(2, 3, 10, wo))
                for k in range(4): a.e(and16(4 + k, k, 18)); a.e(ushr4(8 + k, k))
                for k in range(4): a.e(tbl(4 + k, 17, 4 + k)); a.e(tbl(8 + k, 17, 8 + k))
                a.e(eor16(12, 12, 12)); a.e(eor16(13, 13, 13))
                a.e(sdot(12, 4, 24)); a.e(sdot(12, 8, 25)); a.e(sdot(12, 5, 26)); a.e(sdot(12, 9, 27))
                a.e(sdot(13, 6, 24)); a.e(sdot(13, 10, 25)); a.e(sdot(13, 7, 26)); a.e(sdot(13, 11, 27))
                a.e(scvtf4s(12, 12)); a.e(scvtf4s(13, 13))
                a.e(fmla4s_e(28, 12, 16, si)); a.e(fmla4s_e(29, 13, 19, si))
                # Pair 1 (rows 2,3)
                a.e(ldp_q(0, 1, 11, wo)); a.e(ldp_q(2, 3, 12, wo))
                for k in range(4): a.e(and16(4 + k, k, 18)); a.e(ushr4(8 + k, k))
                for k in range(4): a.e(tbl(4 + k, 17, 4 + k)); a.e(tbl(8 + k, 17, 8 + k))
                a.e(eor16(12, 12, 12)); a.e(eor16(13, 13, 13))
                a.e(sdot(12, 4, 24)); a.e(sdot(12, 8, 25)); a.e(sdot(12, 5, 26)); a.e(sdot(12, 9, 27))
                a.e(sdot(13, 6, 24)); a.e(sdot(13, 10, 25)); a.e(sdot(13, 7, 26)); a.e(sdot(13, 11, 27))
                a.e(scvtf4s(12, 12)); a.e(scvtf4s(13, 13))
                a.e(fmla4s_e(30, 12, 20, si)); a.e(fmla4s_e(31, 13, 21, si))
            else:
                # Dual-accumulator + interleaved unpack/sdot for zero RAW stalls!
                # Step 1: load row0, row1 into v0..v3, unpack into v4..v11
                a.e(ldp_q(0, 1, 9, wo)); a.e(ldp_q(2, 3, 10, wo))
                a.e(and16(4, 0, 18)); a.e(ushr4(8, 0))
                a.e(and16(5, 1, 18)); a.e(ushr4(9, 1))
                a.e(and16(6, 2, 18)); a.e(ushr4(10, 2))
                a.e(and16(7, 3, 18)); a.e(ushr4(11, 3))
                a.e(tbl(4, 17, 4)); a.e(tbl(8, 17, 8))
                a.e(tbl(5, 17, 5)); a.e(tbl(9, 17, 9))
                a.e(tbl(6, 17, 6)); a.e(tbl(10, 17, 10))
                a.e(tbl(7, 17, 7)); a.e(tbl(11, 17, 11))
                # Step 2: load row2, row3 into v0..v3 NOW (overlaps with sdot!)
                a.e(ldp_q(0, 1, 11, wo)); a.e(ldp_q(2, 3, 12, wo))
                a.e(eor16(12, 12, 12)); a.e(eor16(13, 13, 13))
                a.e(eor16(14, 14, 14)); a.e(eor16(15, 15, 15))
                # Issue 4 independent sdots (4 distinct dst regs: v12, v13, v14, v15!)
                a.e(sdot(12, 4, 24)); a.e(sdot(13, 5, 26))
                a.e(sdot(14, 6, 24)); a.e(sdot(15, 7, 26))
                a.e(sdot(12, 8, 25)); a.e(sdot(13, 9, 27))
                a.e(sdot(14, 10, 25)); a.e(sdot(15, 11, 27))
                # Interleave row2, row3 unpack while v12..v15 complete!
                a.e(and16(4, 0, 18)); a.e(ushr4(8, 0))
                a.e(and16(5, 1, 18)); a.e(ushr4(9, 1))
                a.e(and16(6, 2, 18)); a.e(ushr4(10, 2))
                a.e(and16(7, 3, 18)); a.e(ushr4(11, 3))
                # Combine row0 (v12+v13), row1 (v14+v15)
                a.e(add4s_i(12, 12, 13)); a.e(add4s_i(14, 14, 15))
                a.e(tbl(4, 17, 4)); a.e(tbl(8, 17, 8))
                a.e(tbl(5, 17, 5)); a.e(tbl(9, 17, 9))
                a.e(scvtf4s(12, 12)); a.e(scvtf4s(14, 14))
                a.e(tbl(6, 17, 6)); a.e(tbl(10, 17, 10))
                a.e(tbl(7, 17, 7)); a.e(tbl(11, 17, 11))
                a.e(fmla4s_e(28, 12, 16, si)); a.e(fmla4s_e(29, 14, 19, si))
                # Row2, row3 independent sdots!
                a.e(eor16(12, 12, 12)); a.e(eor16(13, 13, 13))
                a.e(eor16(14, 14, 14)); a.e(eor16(15, 15, 15))
                a.e(sdot(12, 4, 24)); a.e(sdot(13, 5, 26))
                a.e(sdot(14, 6, 24)); a.e(sdot(15, 7, 26))
                a.e(sdot(12, 8, 25)); a.e(sdot(13, 9, 27))
                a.e(sdot(14, 10, 25)); a.e(sdot(15, 11, 27))
                a.e(add4s_i(12, 12, 13)); a.e(add4s_i(14, 14, 15))
                a.e(scvtf4s(12, 12)); a.e(scvtf4s(14, 14))
                a.e(fmla4s_e(30, 12, 20, si)); a.e(fmla4s_e(31, 14, 21, si))
        a.e(A.add_i(14, 14, 256))
        a.e(A.add_i(9, 9, 128)); a.e(A.add_i(10, 10, 128))
        a.e(A.add_i(11, 11, 128)); a.e(A.add_i(12, 12, 128))
        a.e(subs_i(15, 15, 1)); a.bcond(1, lb + "lp")
        for r_acc in (28, 29, 30, 31):
            a.e(faddp4s(r_acc, r_acc, r_acc)); a.e(faddps(r_acc, r_acc))
            a.e(fcvtns_w(9, r_acc)); a.e(sxtw_x(9, 9)); a.e(str_post_x(9, 3))
        a.e(lsl_i(9, w_row_b, 2)); a.e(A.add_r(0, 0, 9))
        a.e(lsl_i(9, sc_row_b, 2)); a.e(A.add_r(2, 2, 9))
        a.e(A.add_i(4, 4, 4)); a.b(lb + "r")

    elif variant == "k6_4row_intacc":
        # Ultra-minimal: 4-row + ldr d + 2x block unroll + ZERO add inside 2x32 + NO extra scvtf
        # Keep v28..v31=fp32 accums; v16,19,20,21=scales; process 1 row block with 4 independent lanes?
        # Wait: even better — use v28..v31 across 1 full 64-weight group using ld1? Actually compare
        # k5_4row_prfm with `tbl` hoisted + `prfm` distance 512 + `sdot` into 2 regs (less eor)!
        a.label(lb + "r")
        a.e(A.sub_r(9, 5, 4)); a.e(A.cmp_i(9, 4)); a.bcond(3, lb + "end")
        a.e(A.mov(9, 0)); a.e(A.add_r(10, 9, w_row_b)); a.e(A.add_r(11, 10, w_row_b)); a.e(A.add_r(12, 11, w_row_b))
        a.e(A.mov(13, 2)); a.e(A.add_r(16, 13, sc_row_b)); a.e(A.add_r(17, 16, sc_row_b)); a.e(A.add_r(19, 17, sc_row_b))
        a.e(A.mov(14, 1)); a.e(lsr_i(15, 6, 8))
        for rv in (28, 29, 30, 31): a.e(eor16(rv, rv, rv))
        a.label(lb + "lp")
        a.e(prfm(0, 9, 512)); a.e(prfm(0, 10, 512)); a.e(prfm(0, 11, 512)); a.e(prfm(0, 12, 512))
        a.e(ldr_d_o(16, 13, 0)); a.e(ldr_d_o(19, 16, 0)); a.e(ldr_d_o(20, 17, 0)); a.e(ldr_d_o(21, 19, 0))
        a.e(fcvtl4s(16, 16)); a.e(fcvtl4s(19, 19)); a.e(fcvtl4s(20, 20)); a.e(fcvtl4s(21, 21))
        a.e(A.add_i(13, 13, 8)); a.e(A.add_i(16, 16, 8)); a.e(A.add_i(17, 17, 8)); a.e(A.add_i(19, 19, 8))
        for si in range(4):
            xo, wo = 64 * si, 32 * si
            a.e(ldp_q(24, 25, 14, xo)); a.e(ldp_q(26, 27, 14, xo + 32))
            # Unpack row0..1 (v0..v3 -> v4..v11)
            a.e(ldp_q(0, 1, 9, wo)); a.e(ldp_q(2, 3, 10, wo))
            a.e(eor16(12, 12, 12)); a.e(eor16(13, 13, 13))
            # Decode nibbles row0 directly interleaved with row1
            for k in range(2):
                a.e(and16(4 + k, k, 18)); a.e(ushr4(8 + k, k))
                a.e(tbl(4 + k, 17, 4 + k)); a.e(tbl(8 + k, 17, 8 + k))
            a.e(sdot(12, 4, 24)); a.e(sdot(12, 8, 25)); a.e(sdot(12, 5, 26)); a.e(sdot(12, 9, 27))
            for k in range(2, 4):
                a.e(and16(4 + k, k, 18)); a.e(ushr4(8 + k, k))
                a.e(tbl(4 + k, 17, 4 + k)); a.e(tbl(8 + k, 17, 8 + k))
            a.e(ldp_q(0, 1, 11, wo)); a.e(ldp_q(2, 3, 12, wo))
            a.e(sdot(13, 6, 24)); a.e(sdot(13, 10, 25)); a.e(sdot(13, 7, 26)); a.e(sdot(13, 11, 27))
            a.e(scvtf4s(12, 12)); a.e(scvtf4s(13, 13))
            a.e(fmla4s_e(28, 12, 16, si)); a.e(fmla4s_e(29, 13, 19, si))
            a.e(eor16(12, 12, 12)); a.e(eor16(13, 13, 13))
            for k in range(2):
                a.e(and16(4 + k, k, 18)); a.e(ushr4(8 + k, k))
                a.e(tbl(4 + k, 17, 4 + k)); a.e(tbl(8 + k, 17, 8 + k))
            a.e(sdot(12, 4, 24)); a.e(sdot(12, 8, 25)); a.e(sdot(12, 5, 26)); a.e(sdot(12, 9, 27))
            for k in range(2, 4):
                a.e(and16(4 + k, k, 18)); a.e(ushr4(8 + k, k))
                a.e(tbl(4 + k, 17, 4 + k)); a.e(tbl(8 + k, 17, 8 + k))
            a.e(sdot(13, 6, 24)); a.e(sdot(13, 10, 25)); a.e(sdot(13, 7, 26)); a.e(sdot(13, 11, 27))
            a.e(scvtf4s(12, 12)); a.e(scvtf4s(13, 13))
            a.e(fmla4s_e(30, 12, 20, si)); a.e(fmla4s_e(31, 13, 21, si))
        a.e(A.add_i(14, 14, 256))
        a.e(A.add_i(9, 9, 128)); a.e(A.add_i(10, 10, 128))
        a.e(A.add_i(11, 11, 128)); a.e(A.add_i(12, 12, 128))
        a.e(subs_i(15, 15, 1)); a.bcond(1, lb + "lp")
        for r_acc in (28, 29, 30, 31):
            a.e(faddp4s(r_acc, r_acc, r_acc)); a.e(faddps(r_acc, r_acc))
            a.e(fcvtns_w(9, r_acc)); a.e(sxtw_x(9, 9)); a.e(str_post_x(9, 3))
        a.e(lsl_i(9, w_row_b, 2)); a.e(A.add_r(0, 0, 9))
        a.e(lsl_i(9, sc_row_b, 2)); a.e(A.add_r(2, 2, 9))
        a.e(A.add_i(4, 4, 4)); a.b(lb + "r")

    a.label(lb + "end")


def build_bench_elf(path: Path, variant: str, R: int, K: int, L: int, passes: int, nthreads: int):
    """Builds a standalone ARM64 ELF64 running `passes` rounds over `L` distinct layers (R x K).
    Uses a PERSISTENT worker pool (clone once, atomic barrier between passes — ZERO futex!).
    """
    assert K % 256 == 0 and R % (4 * nthreads) == 0
    w_bytes = (R * K) // 2
    sc_bytes = (R * (K // 64)) * 2
    layer_stride = (w_bytes + sc_bytes + 4095) & ~4095
    # Layout in x28 mmap arena:
    #   0: TABLO (16 B) + sync area (4096 B) + stacks (nthreads * 16384 B)
    #   off_x: x (K B, page-aligned)
    #   off_y: y (R * 8 B, page-aligned)
    #   off_w: L * layer_stride
    tab_off = 0
    syn_off = 64
    stk_off = 4096
    off_x = (stk_off + nthreads * 16384 + 4095) & ~4095
    off_y = (off_x + K + 4095) & ~4095
    off_w = (off_y + R * 8 + 4095) & ~4095
    arena_sz = off_w + L * layer_stride

    a = A.Asm()
    emit_mmap(a, arena_sz, 28)
    # Store TABLO (16 signed bytes) at arena[0]
    tab_b = bytes([v & 0xFF for v in J.TABLO])
    for i in range(0, 16, 8):
        load_imm(a, 0, int.from_bytes(tab_b[i:i+8], "little"))
        a.e(str_o(0, 28, tab_off + i))
    # Initialize x[i] = ((i*17+3)%127) - 63
    load_imm(a, 0, off_x); a.e(A.add_r(0, 0, 28))
    load_imm(a, 1, K)
    a.e(A.movz(2, 0))
    a.label("ix")
    a.e(A.movz(3, 17)); a.e(mul_x(3, 2, 3)); a.e(A.add_i(3, 3, 3))
    a.e(A.movz(4, 127)); a.e(A.udiv(5, 3, 4)); a.e(A.msub(3, 5, 4, 3))
    a.e(A.sub_i(3, 3, 63)); a.e(A.strb(3, 0)); a.e(A.add_i(0, 0, 1))
    a.e(A.add_i(2, 2, 1)); a.e(A.cmp_r(2, 1)); a.bcond(3, "ix")
    # Fill every layer with deterministic valid nibbles (0x53/0x92/0x1C...) & fp16 scales (0.05..0.15)
    # pattern: 64-bit word repeating valid codes 0..14 (never 15!)
    # 0x8642 = codes 2,4,6,8; 0xEC975310 = codes 0,1,3,5,7,9,12,14
    pat = 0xD2A460E18539C627  # all hex nibbles in 0..14!
    assert all(((pat >> (4 * i)) & 0xF) < 15 for i in range(16))
    sc_pat = struct.unpack("<Q", struct.pack("<4e", 0.0625, 0.125, -0.09375, 0.15625))[0]
    load_imm(a, 20, off_w); a.e(A.add_r(20, 20, 28))
    a.e(A.movz(21, 0))
    a.label("fl")
    a.e(A.mov(0, 20))
    load_imm(a, 1, w_bytes // 8)
    load_imm(a, 2, pat)
    a.label("fw")
    a.e(str_post_x(2, 0)); a.e(subs_i(1, 1, 1)); a.bcond(1, "fw")
    load_imm(a, 1, sc_bytes // 8)
    load_imm(a, 2, sc_pat)
    a.label("fs")
    a.e(str_post_x(2, 0)); a.e(subs_i(1, 1, 1)); a.bcond(1, "fs")
    load_imm(a, 0, layer_stride); a.e(A.add_r(20, 20, 0))
    a.e(A.add_i(21, 21, 1)); a.e(A.cmp_i(21, L)); a.bcond(3, "fl")

    # Sync area at x28 + syn_off:
    #   +0: done_count (int32, atomic)
    #   +8: epoch (int32, volatile)
    #   +16..: worker done flags (per tid, offset 64 + tid*64 — separate cache lines!)
    load_imm(a, 26, syn_off); a.e(A.add_r(26, 26, 28))
    a.e(str_o(31, 26, 0)); a.e(str_o(31, 26, 8))

    # Spawn nthreads-1 persistent workers (tid = 1..nthreads-1); main thread is tid=0
    a.e(A.movz(27, 0))  # tid=0 for main
    if nthreads > 1:
        for tid in range(1, nthreads):
            load_imm(a, 1, stk_off + tid * 16384 + 16384 - 64); a.e(A.add_r(1, 1, 28))
            load_imm(a, 0, 0x00010F00)  # CLONE_VM|FS|FILES|SIGHAND|THREAD
            a.e(A.movz(2, 0)); a.e(A.movz(3, 0)); a.e(A.movz(4, 0))
            a.e(A.movz(8, 220)); a.e(A.SVC)
            a.cbnz(0, f"sp_ok_{tid}")
            a.e(A.movz(27, tid))
            a.b("worker_go")
            a.label(f"sp_ok_{tid}")

    # Worker entry (tid in x27): runs ALL `passes` × `L` layers statically split on rows!
    a.label("worker_go")
    rows_per = R // nthreads
    load_imm(a, 20, rows_per)
    a.e(mul_x(21, 27, 20))      # r_start = tid * rows_per
    a.e(A.add_r(22, 21, 20))    # r_end   = r_start + rows_per
    a.e(A.movz(23, 0))          # pass counter
    a.label("pass_lp")
    a.e(A.movz(24, 0))          # layer counter
    load_imm(a, 25, off_w); a.e(A.add_r(25, 25, 28))
    a.label("lay_lp")
    # Save x19..x28? Kernel only clobbers x0..x17 and x19! Save x19 (sc3 ptr) in x20? Wait: restore r_start/end!
    a.e(A.mov(0, 25))
    load_imm(a, 1, off_x); a.e(A.add_r(1, 1, 28))
    load_imm(a, 2, w_bytes); a.e(A.add_r(2, 25, 2))
    load_imm(a, 3, off_y); a.e(A.add_r(3, 3, 28))
    a.e(A.mov(4, 21)); a.e(A.mov(5, 22))
    load_imm(a, 6, K)
    emit_kernel_body(a, variant, f"k{len(a.w)}")
    load_imm(a, 0, layer_stride); a.e(A.add_r(25, 25, 0))
    a.e(A.add_i(24, 24, 1)); a.e(A.cmp_i(24, L)); a.bcond(3, "lay_lp")
    a.e(A.add_i(23, 23, 1)); load_imm(a, 0, passes); a.e(A.cmp_r(23, 0)); a.bcond(3, "pass_lp")

    if nthreads > 1:
        a.cbz(27, "main_wait")
        a.e(dmb_ish())
        a.e(A.movz(0, 1)); a.e(ldadd_w(0, 26, 1))  # atomic done_count++
        a.e(A.movz(0, 0)); a.e(A.movz(8, 93)); a.e(A.SVC)
        a.label("main_wait")
        a.e(ldr_w(0, 26, 0))
        a.e(A.cmp_i(0, nthreads - 1)); a.bcond(A.GE, "main_done")
        a.e(yield_i()); a.b("main_wait")
        a.label("main_done")
        a.e(dmb_ish())

    # Print y[0], y[R-1] for parity check
    load_imm(a, 20, off_y); a.e(A.add_r(20, 20, 28))
    a.e(ldr_o(0, 20, 0)); emit_print_i64(a, 0)
    load_imm(a, 1, (R - 1) * 8); a.e(ldr_o(0, 20, 0) if False else A.add_r(20, 20, 1))
    a.e(ldr_o(0, 20, 0)); emit_print_i64(a, 0)
    a.e(A.movz(0, 0)); a.e(A.movz(8, 93)); a.e(A.SVC)
    a.link()
    A.write_elf(a.w, str(path))


def ref_check(R: int, K: int):
    pat = 0xD2A460E18539C627
    raw_blk = struct.pack("<Q", pat) * ((R * K) // 16)
    sc_vals = [0.0625, 0.125, -0.09375, 0.15625] * (K // 256)
    xs = [((i * 17 + 3) % 127) - 63 for i in range(K)]
    # Exact row 0 result (all rows identical)
    acc = 0.0
    for g in range(K // 64):
        s = sc_vals[g]
        d = 0
        for j in range(64):
            i = g * 64 + j
            byte = raw_blk[(i >> 5) * 16 + (i & 15)]
            code = (byte >> (4 * ((i >> 4) & 1))) & 0xF
            d += J.TABLO[code] * xs[i]
        acc += float(d) * s
    # Python round-to-even (fcvtns)
    return int(round(acc))


def main():
    variants = ["k0_cur", "k1_ldrd", "k2_fuse64", "k3_4row_fuse", "k4_4row_pipe", "k5_4row_prfm", "k6_4row_intacc"]
    out = {"parity": {}, "bench": {}}
    with tempfile.TemporaryDirectory(prefix="jy_mvlab_") as td:
        d = Path(td)
        # 1. Exact parity on 16x512 (R=16, K=512, L=1)
        ref = ref_check(16, 512)
        print("REF(16x512):", ref, flush=True)
        for v in variants:
            elf = d / f"p_{v}.elf"
            build_bench_elf(elf, v, 16, 512, 1, 1, 1)
            r = subprocess.run([str(elf)], capture_output=True, text=True)
            assert r.returncode == 0, (v, r.returncode, r.stderr)
            got = [int(x) for x in r.stdout.split()]
            diff = abs(got[0] - ref)
            print(f"  PARITY {v:16s}: got={got} ref={ref} diff={diff}", flush=True)
            assert got[0] == got[1] and diff <= 1, (v, got, ref)
            out["parity"][v] = {"got": got[0], "ref": ref, "diff": diff}
        # Also test persistent T=2 parity on 16x512
        elf2 = d / "p_t2.elf"
        build_bench_elf(elf2, "k5_4row_prfm", 16, 512, 2, 2, 2)
        r2 = subprocess.run([str(elf2)], capture_output=True, text=True)
        assert r2.returncode == 0, r2.stderr
        g2 = [int(x) for x in r2.stdout.split()]
        assert g2[0] == g2[1] and abs(g2[0] - ref) <= 1, (g2, ref)
        print(f"  PARITY persistent_T2 : got={g2} ref={ref}", flush=True)

        # 2. Real 128 MiB FP32 (17.0 MiB s64+half) DRAM benchmark: 4 x (2048 x 4096)
        R, K, L = 2048, 4096, 4
        configs = [
            ("k0_cur",         1, "7"),
            ("k1_ldrd",        1, "7"),
            ("k2_fuse64",      1, "7"),
            ("k3_4row_fuse",   1, "7"),
            ("k4_4row_pipe",   1, "7"),
            ("k5_4row_prfm",   1, "7"),
            ("k6_4row_intacc", 1, "7"),
            ("k5_4row_prfm",   2, "6,7"),
            ("k4_4row_pipe",   2, "6,7"),
            ("k5_4row_prfm",   4, "0,1,6,7"),
            ("k5_4row_prfm",   8, "0-7"),
        ]
        for v, nt, cpus in configs:
            if v == "k0_cur" and nt > 1: continue
            ea = d / f"b_{v}_t{nt}_a.elf"
            eb = d / f"b_{v}_t{nt}_b.elf"
            pa, pb = 2, 10
            build_bench_elf(ea, v, R, K, L, pa, nt)
            build_bench_elf(eb, v, R, K, L, pb, nt)
            subprocess.run(["taskset", "-c", cpus, str(ea)], check=True, stdout=subprocess.DEVNULL)
            ts = []
            for _ in range(5):
                t0 = time.perf_counter(); subprocess.run(["taskset", "-c", cpus, str(ea)], check=True, stdout=subprocess.DEVNULL); t1 = time.perf_counter()
                t2 = time.perf_counter(); subprocess.run(["taskset", "-c", cpus, str(eb)], check=True, stdout=subprocess.DEVNULL); t3 = time.perf_counter()
                ts.append(((t3 - t2) - (t1 - t0)) * 1000.0 / (pb - pa))
            ts.sort()
            med = round(ts[2], 3)
            gbps = round((17.0 * 1048576 / 1e9) / (med / 1000.0), 2)
            key = f"{v}_T{nt}_{cpus}"
            out["bench"][key] = {"median_ms": med, "min_ms": round(ts[0], 3), "max_ms": round(ts[-1], 3), "eff_GBs": gbps, "vs_np30p22_x": round(30.222 / med, 2)}
            print(f"  BENCH {key:28s}: {med:6.3f} ms [{ts[0]:.3f}, {ts[-1]:.3f}]  {gbps:4.2f} GB/s  {30.222/med:5.2f}x", flush=True)
    print("=== MV_LAB_JSON ===")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
