#!/usr/bin/env python3
"""Jytron v1.1 ARM64 matvec4s64+half Kernel Lab v2 — ZERO-TBL (n*x - 7*xsum) + DUAL-ACC + PREFETCH.

Reuses arm64_mv_lab.py's proven differential timing harness (pa=2, pb=10) & ref_check (-2771).
Tests on 4 x (2048 x 4096) = 17.0 MiB s64+half (128 MiB FP32 eq):
  - dram_read      : pure LDP Q read floor over exact same buffers
  - k2_fuse64      : v1 winner (TBL + ldr d + fused sdot, 2-row)
  - k7_notbl_1r    : ZERO TBL! n*x - 7*xsum64, 1-row sequential stream
  - k8_notbl_2r    : ZERO TBL! n*x - 7*xsum64, 2-row fused sdot
  - k9_notbl_2r_p  : k8 + PRFM PLDL1STRM ahead
  - k10_notbl_2r_d : k8 + PRFM + dual independent sdot accumulators (breaks 3-cyc RAW)
  - k11_notbl_2r_s : k10 + software-pipelined next-si weight loads
  - k12_notbl_4r   : ZERO TBL! 4-row tiling (1 x-load serves 4 rows = 256 weights)
  - k13_notbl_4r_d : k12 + PRFM + dual independent sdot accumulators
  - k14_sub7_2r    : control: SUB #7 instead of xsum64
  - k15_notbl_2r_u : ZERO TBL! 2-row, pure integer sdot loop per 256 weights + 4x unrolled
Plus T=1 (CPU 7), T=2 (CPU 6,7), T=4 (CPU 0,1,6,7), T=8 (CPU 0-7) + big-weighted T=8.
"""
import json, os, struct, subprocess, sys, tempfile, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "arac"))
import jyasm as A
import jytron as J
import arm64_mv_lab as L1

eor16 = L1.eor16; and16 = L1.and16; ushr4 = L1.ushr4; tbl = L1.tbl
sdot = L1.sdot; scvtf4s = L1.scvtf4s; fmla4s_e = L1.fmla4s_e
fadd4s = L1.fadd4s; faddp4s = L1.faddp4s; faddps = L1.faddps
fcvtns_w = L1.fcvtns_w; sxtw_x = L1.sxtw_x; ldr_d_o = L1.ldr_d_o
def ldr_q_o(d, n, off):  assert off % 16 == 0; return 0x3DC00000 | ((off // 16) << 10) | (n << 5) | d
ldp_q = L1.ldp_q; fcvtl4s = L1.fcvtl4s
str_post_x = L1.str_post_x; subs_i = L1.subs_i; lsr_i = L1.lsr_i
lsl_i = L1.lsl_i; mul_x = L1.mul_x; ldr_o = L1.ldr_o; str_o = L1.str_o
ldr_w = L1.ldr_w; ldadd_w = L1.ldadd_w; yield_i = L1.yield_i; dmb_ish = L1.dmb_ish
load_imm = L1.load_imm; emit_mmap = L1.emit_mmap; emit_print_i64 = L1.emit_print_i64

def sub16b(d, n, m):   return 0x6E208400 | (m << 16) | (n << 5) | d
def add4s(d, n, m):    return 0x4EA08400 | (m << 16) | (n << 5) | d
def saddlp8h(d, n):    return 0x4E202800 | (n << 5) | d
def saddlp4s(d, n):    return 0x4E602800 | (n << 5) | d
def fmla4s_v(d, n, m): return 0x4E20CC00 | (m << 16) | (n << 5) | d
def fsub4s(d, n, m):   return 0x4EA0D400 | (m << 16) | (n << 5) | d
def fmul_s(d, n, m):   return 0x1E200800 | (m << 16) | (n << 5) | d
def scvtf_s_w(d, rn):  return 0x1E220000 | (rn << 5) | d
def str_s_post(d, n):  return 0xBC004400 | (n << 5) | d
def prfm_s(op, n, off): return 0xF9800000 | ((off // 8) << 10) | (n << 5) | op
# op: 0=PLDL1KEEP, 1=PLDL1STRM, 2=PLDL2KEEP, 3=PLDL2STRM
def ldp_q_post(d1, d2, n, off):
    assert off % 16 == 0 and -64 <= off // 16 <= 63
    return 0xACC00000 | (((off // 16) & 0x7F) << 15) | (d2 << 10) | (n << 5) | d1
def ldnp_q(d1, d2, n, off):
    assert off % 16 == 0 and -64 <= off // 16 <= 63
    return 0x2C400000 | (((off // 16) & 0x7F) << 15) | (d2 << 10) | (n << 5) | d1


def emit_precomp_xsum64(a, x_ptr_r, xsum_ptr_r, K_r, tag):
    """xsum64[g] = float32(7 * sum(x[64*g : 64*g+64])) for g=0..K/64-1. Clobbers x9..x12, v0..v7, v16."""
    lb = f"xs_{tag}_"
    a.e(A.mov(9, x_ptr_r)); a.e(A.mov(10, xsum_ptr_r))
    a.e(lsr_i(11, K_r, 6))
    a.e(A.movz(12, 7)); a.e(scvtf_s_w(16, 12))
    a.label(lb + "lp")
    a.e(ldp_q(0, 1, 9, 0)); a.e(ldp_q(2, 3, 9, 32))
    for k in range(4): a.e(saddlp8h(4 + k, k))
    for k in range(4): a.e(saddlp4s(4 + k, 4 + k))
    a.e(add4s(4, 4, 5)); a.e(add4s(6, 6, 7)); a.e(add4s(4, 4, 6))
    a.e(scvtf4s(4, 4)); a.e(faddp4s(4, 4, 4)); a.e(faddps(4, 4))
    a.e(fmul_s(4, 4, 16)); a.e(str_s_post(4, 10))
    a.e(A.add_i(9, 9, 64)); a.e(subs_i(11, 11, 1)); a.bcond(1, lb + "lp")


def emit_kernel2(a, variant, tag):
    """Inputs: x0=w_ptr, x1=x_ptr, x2=sc_ptr, x3=y_ptr, x4=r0, x5=r1, x6=K, x18=xsum_ptr, x28=arena_base.
    Clobbers x0..x17, x19, v0..v31."""
    lb = f"k_{tag}_"
    a.e(ldr_q_o(17, 28, 0))   # TABLO (for k2)
    a.e(ldr_q_o(18, 28, 16))  # 0x0F mask
    if variant == "k14_sub7_2r":
        a.e(ldr_q_o(17, 28, 32))  # dup(7)
    a.e(lsr_i(7, 6, 1))   # w_row_b = K/2
    a.e(lsr_i(8, 6, 5))   # sc_row_b = K/32
    a.e(mul_x(9, 4, 7)); a.e(A.add_r(0, 0, 9))
    a.e(mul_x(9, 4, 8)); a.e(A.add_r(2, 2, 9))
    a.e(lsl_i(9, 4, 3)); a.e(A.add_r(3, 3, 9))
    w_row_b, sc_row_b = 7, 8

    if variant == "dram_read":
        a.e(eor16(20, 20, 20)); a.e(eor16(21, 21, 21))
        a.label(lb + "r")
        a.e(A.sub_r(9, 5, 4)); a.e(A.cmp_i(9, 2)); a.bcond(3, lb + "end")
        a.e(A.mov(9, 0)); a.e(A.add_r(10, 0, w_row_b))
        a.e(lsr_i(15, 6, 8))  # K/256
        a.label(lb + "lp")
        a.e(ldp_q(0, 1, 9, 0)); a.e(ldp_q(2, 3, 9, 32))
        a.e(ldp_q(4, 5, 9, 64)); a.e(ldp_q(6, 7, 9, 96))
        a.e(ldp_q(8, 9, 10, 0)); a.e(ldp_q(10, 11, 10, 32))
        a.e(ldp_q(12, 13, 10, 64)); a.e(ldp_q(14, 15, 10, 96))
        a.e(eor16(20, 20, 0)); a.e(eor16(20, 20, 4))
        a.e(eor16(21, 21, 8)); a.e(eor16(21, 21, 12))
        a.e(A.add_i(9, 9, 128)); a.e(A.add_i(10, 10, 128))
        a.e(subs_i(15, 15, 1)); a.bcond(1, lb + "lp")
        a.e(eor16(20, 20, 21))
        a.e(fcvtns_w(9, 20)); a.e(sxtw_x(9, 9)); a.e(str_post_x(9, 3)); a.e(str_post_x(9, 3))
        a.e(A.add_r(0, 0, w_row_b)); a.e(A.add_r(0, 0, w_row_b))
        a.e(A.add_r(2, 2, sc_row_b)); a.e(A.add_r(2, 2, sc_row_b))
        a.e(A.add_i(4, 4, 2)); a.b(lb + "r")

    elif variant == "k2_fuse64":
        L1.emit_kernel_body(a, "k2_fuse64", tag + "_base") if False else None
        a.label(lb + "r")
        a.e(A.sub_r(9, 5, 4)); a.e(A.cmp_i(9, 2)); a.bcond(3, lb + "end")
        a.e(A.mov(9, 0)); a.e(A.add_r(10, 0, w_row_b))
        a.e(A.mov(13, 2)); a.e(A.add_r(16, 2, sc_row_b))
        a.e(A.mov(14, 1)); a.e(lsr_i(15, 6, 8))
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
            a.e(eor16(12, 12, 12)); a.e(eor16(13, 13, 13))
            a.e(sdot(12, 4, 24)); a.e(sdot(12, 8, 25)); a.e(sdot(12, 5, 26)); a.e(sdot(12, 9, 27))
            a.e(sdot(13, 6, 24)); a.e(sdot(13, 10, 25)); a.e(sdot(13, 7, 26)); a.e(sdot(13, 11, 27))
            a.e(scvtf4s(12, 12)); a.e(scvtf4s(13, 13))
            a.e(fmla4s_e(20 + (si & 1), 12, 14, si))
            a.e(fmla4s_e(22 + (si & 1), 13, 15, si))
        a.e(A.add_i(14, 14, 256)); a.e(A.add_i(9, 9, 128)); a.e(A.add_i(10, 10, 128))
        a.e(subs_i(15, 15, 1)); a.bcond(1, lb + "lp")
        for r_acc in (20, 22):
            a.e(fadd4s(r_acc, r_acc, r_acc + 1))
            a.e(faddp4s(r_acc, r_acc, r_acc)); a.e(faddps(r_acc, r_acc)); a.e(fcvtns_w(9, r_acc)); a.e(sxtw_x(9, 9)); a.e(str_post_x(9, 3))
        a.e(A.add_r(0, 0, w_row_b)); a.e(A.add_r(0, 0, w_row_b))
        a.e(A.add_r(2, 2, sc_row_b)); a.e(A.add_r(2, 2, sc_row_b))
        a.e(A.add_i(4, 4, 2)); a.b(lb + "r")

    elif variant == "k7_notbl_1r":
        # 1-row sequential stream, ZERO TBL! 256 weights = 128B per iter!
        a.label(lb + "r")
        a.e(A.sub_r(9, 5, 4)); a.e(A.cmp_i(9, 1)); a.bcond(3, lb + "end")
        a.e(A.mov(9, 0)); a.e(A.mov(13, 2)); a.e(A.mov(14, 1)); a.e(A.mov(17, 18))
        a.e(lsr_i(15, 6, 8))
        for rv in (20, 21, 22, 23, 28): a.e(eor16(rv, rv, rv))
        a.label(lb + "lp")
        a.e(ldr_d_o(14, 13, 0)); a.e(fcvtl4s(14, 14)); a.e(A.add_i(13, 13, 8))
        a.e(ldr_q_o(30, 17, 0)); a.e(A.add_i(17, 17, 16))
        a.e(fmla4s_v(28, 14, 30))
        a.e(prfm_s(1, 9, 256)); a.e(prfm_s(1, 9, 320))
        # Load all 128B of weights (8 Q regs) in one burst!
        a.e(ldp_q(0, 1, 9, 0)); a.e(ldp_q(2, 3, 9, 32))
        a.e(ldp_q(4, 5, 9, 64)); a.e(ldp_q(6, 7, 9, 96))
        for si in range(4):
            xo = 64 * si
            a.e(ldp_q(24, 25, 14, xo)); a.e(ldp_q(26, 27, 14, xo + 32))
            wa, wb = 2 * si, 2 * si + 1
            a.e(and16(8, wa, 18)); a.e(ushr4(9, wa))
            a.e(and16(10, wb, 18)); a.e(ushr4(11, wb))
            a.e(eor16(12, 12, 12)); a.e(eor16(13, 13, 13))
            a.e(sdot(12, 8, 24)); a.e(sdot(13, 9, 25))
            a.e(sdot(12, 10, 26)); a.e(sdot(13, 11, 27))
            a.e(add4s(12, 12, 13))
            a.e(scvtf4s(12, 12))
            a.e(fmla4s_e(20 + si, 12, 14, si))
        a.e(A.add_i(14, 14, 256)); a.e(A.add_i(9, 9, 128))
        a.e(subs_i(15, 15, 1)); a.bcond(1, lb + "lp")
        a.e(fadd4s(20, 20, 21)); a.e(fadd4s(22, 22, 23)); a.e(fadd4s(20, 20, 22))
        a.e(fsub4s(20, 20, 28))
        a.e(faddp4s(20, 20, 20)); a.e(faddps(20, 20))
        a.e(fcvtns_w(9, 20)); a.e(sxtw_x(9, 9)); a.e(str_post_x(9, 3))
        a.e(A.add_r(0, 0, w_row_b)); a.e(A.add_r(2, 2, sc_row_b))
        a.e(A.add_i(4, 4, 1)); a.b(lb + "r")

    elif variant in ("k8_notbl_2r", "k9_notbl_2r_p", "k10_notbl_2r_d", "k11_notbl_2r_s", "k14_sub7_2r"):
        use_prfm = variant in ("k9_notbl_2r_p", "k10_notbl_2r_d", "k11_notbl_2r_s")
        use_dual = variant in ("k10_notbl_2r_d", "k11_notbl_2r_s")
        use_swp  = variant == "k11_notbl_2r_s"
        use_sub7 = variant == "k14_sub7_2r"
        a.label(lb + "r")
        a.e(A.sub_r(9, 5, 4)); a.e(A.cmp_i(9, 2)); a.bcond(3, lb + "end")
        a.e(A.mov(9, 0)); a.e(A.add_r(10, 0, w_row_b))
        a.e(A.mov(13, 2)); a.e(A.add_r(16, 2, sc_row_b))
        a.e(A.mov(14, 1)); a.e(lsr_i(15, 6, 8))
        if not use_sub7:
            a.e(A.mov(17, 18))
        for rv in (20, 21, 22, 23, 28, 29): a.e(eor16(rv, rv, rv))
        a.label(lb + "lp")
        a.e(ldr_d_o(14, 13, 0)); a.e(fcvtl4s(14, 14)); a.e(A.add_i(13, 13, 8))
        a.e(ldr_d_o(15, 16, 0)); a.e(fcvtl4s(15, 15)); a.e(A.add_i(16, 16, 8))
        if not use_sub7:
            a.e(ldr_q_o(30, 17, 0)); a.e(A.add_i(17, 17, 16))
            a.e(fmla4s_v(28, 14, 30)); a.e(fmla4s_v(29, 15, 30))
        if use_prfm:
            a.e(prfm_s(1, 9, 256)); a.e(prfm_s(1, 10, 256))
            a.e(prfm_s(1, 9, 320)); a.e(prfm_s(1, 10, 320))
        if use_swp:
            a.e(ldp_q(0, 1, 9, 0)); a.e(ldp_q(2, 3, 10, 0))
        for si in range(4):
            xo, wo = 64 * si, 32 * si
            a.e(ldp_q(24, 25, 14, xo)); a.e(ldp_q(26, 27, 14, xo + 32))
            if not use_swp:
                a.e(ldp_q(0, 1, 9, wo)); a.e(ldp_q(2, 3, 10, wo))
            a.e(and16(4, 0, 18)); a.e(ushr4(8, 0))
            a.e(and16(5, 1, 18)); a.e(ushr4(9, 1))
            a.e(and16(6, 2, 18)); a.e(ushr4(10, 2))
            a.e(and16(7, 3, 18)); a.e(ushr4(11, 3))
            if use_swp and si < 3:
                a.e(ldp_q(0, 1, 9, wo + 32)); a.e(ldp_q(2, 3, 10, wo + 32))
            if use_sub7:
                for k in range(4):
                    a.e(sub16b(4 + k, 4 + k, 17)); a.e(sub16b(8 + k, 8 + k, 17))
            if use_dual:
                a.e(eor16(12, 12, 12)); a.e(eor16(16, 16, 16))
                a.e(eor16(13, 13, 13)); a.e(eor16(19, 19, 19))
                a.e(sdot(12, 4, 24)); a.e(sdot(16, 8, 25))
                a.e(sdot(13, 6, 24)); a.e(sdot(19, 10, 25))
                a.e(sdot(12, 5, 26)); a.e(sdot(16, 9, 27))
                a.e(sdot(13, 7, 26)); a.e(sdot(19, 11, 27))
                a.e(add4s(12, 12, 16)); a.e(add4s(13, 13, 19))
            else:
                a.e(eor16(12, 12, 12)); a.e(eor16(13, 13, 13))
                a.e(sdot(12, 4, 24)); a.e(sdot(12, 8, 25)); a.e(sdot(12, 5, 26)); a.e(sdot(12, 9, 27))
                a.e(sdot(13, 6, 24)); a.e(sdot(13, 10, 25)); a.e(sdot(13, 7, 26)); a.e(sdot(13, 11, 27))
            a.e(scvtf4s(12, 12)); a.e(scvtf4s(13, 13))
            a.e(fmla4s_e(20 + (si & 1), 12, 14, si))
            a.e(fmla4s_e(22 + (si & 1), 13, 15, si))
        a.e(A.add_i(14, 14, 256)); a.e(A.add_i(9, 9, 128)); a.e(A.add_i(10, 10, 128))
        a.e(subs_i(15, 15, 1)); a.bcond(1, lb + "lp")
        for r_acc, r_xc in [(20, 28), (22, 29)]:
            a.e(fadd4s(r_acc, r_acc, r_acc + 1))
            if not use_sub7:
                a.e(fsub4s(r_acc, r_acc, r_xc))
            a.e(faddp4s(r_acc, r_acc, r_acc)); a.e(faddps(r_acc, r_acc))
            a.e(fcvtns_w(9, r_acc)); a.e(sxtw_x(9, 9)); a.e(str_post_x(9, 3))
        a.e(A.add_r(0, 0, w_row_b)); a.e(A.add_r(0, 0, w_row_b))
        a.e(A.add_r(2, 2, sc_row_b)); a.e(A.add_r(2, 2, sc_row_b))
        a.e(A.add_i(4, 4, 2)); a.b(lb + "r")

    elif variant in ("k12_notbl_4r", "k13_notbl_4r_d"):
        use_dual = (variant == "k13_notbl_4r_d")
        a.label(lb + "r")
        a.e(A.sub_r(9, 5, 4)); a.e(A.cmp_i(9, 4)); a.bcond(3, lb + "end")
        a.e(A.mov(9, 0)); a.e(A.add_r(10, 9, w_row_b)); a.e(A.add_r(11, 10, w_row_b)); a.e(A.add_r(12, 11, w_row_b))
        a.e(A.mov(13, 2)); a.e(A.add_r(16, 13, sc_row_b)); a.e(A.add_r(17, 16, sc_row_b)); a.e(A.add_r(19, 17, sc_row_b))
        a.e(A.mov(14, 1)); a.e(lsr_i(15, 6, 8))
        for rv in (28, 29, 30, 31): a.e(eor16(rv, rv, rv))
        a.label(lb + "lp")
        a.e(ldr_d_o(16, 13, 0)); a.e(ldr_d_o(19, 16, 0)); a.e(ldr_d_o(20, 17, 0)); a.e(ldr_d_o(21, 19, 0))
        a.e(fcvtl4s(16, 16)); a.e(fcvtl4s(19, 19)); a.e(fcvtl4s(20, 20)); a.e(fcvtl4s(21, 21))
        a.e(A.add_i(13, 13, 8)); a.e(A.add_i(16, 16, 8)); a.e(A.add_i(17, 17, 8)); a.e(A.add_i(19, 19, 8))
        a.e(prfm_s(1, 9, 256)); a.e(prfm_s(1, 10, 256)); a.e(prfm_s(1, 11, 256)); a.e(prfm_s(1, 12, 256))
        for si in range(4):
            xo, wo = 64 * si, 32 * si
            a.e(ldp_q(24, 25, 14, xo)); a.e(ldp_q(26, 27, 14, xo + 32))
            for ra, rb, sa, sb, aa, ab in [(9, 10, 16, 19, 28, 29), (11, 12, 20, 21, 30, 31)]:
                a.e(ldp_q(0, 1, ra, wo)); a.e(ldp_q(2, 3, rb, wo))
                a.e(and16(4, 0, 18)); a.e(ushr4(8, 0))
                a.e(and16(5, 1, 18)); a.e(ushr4(9, 1))
                a.e(and16(6, 2, 18)); a.e(ushr4(10, 2))
                a.e(and16(7, 3, 18)); a.e(ushr4(11, 3))
                if use_dual:
                    a.e(eor16(12, 12, 12)); a.e(eor16(14, 14, 14))
                    a.e(eor16(13, 13, 13)); a.e(eor16(15, 15, 15))
                    a.e(sdot(12, 4, 24)); a.e(sdot(14, 8, 25))
                    a.e(sdot(13, 6, 24)); a.e(sdot(15, 10, 25))
                    a.e(sdot(12, 5, 26)); a.e(sdot(14, 9, 27))
                    a.e(sdot(13, 7, 26)); a.e(sdot(15, 11, 27))
                    a.e(add4s(12, 12, 14)); a.e(add4s(13, 13, 15))
                else:
                    a.e(eor16(12, 12, 12)); a.e(eor16(13, 13, 13))
                    a.e(sdot(12, 4, 24)); a.e(sdot(12, 8, 25)); a.e(sdot(12, 5, 26)); a.e(sdot(12, 9, 27))
                    a.e(sdot(13, 6, 24)); a.e(sdot(13, 10, 25)); a.e(sdot(13, 7, 26)); a.e(sdot(13, 11, 27))
                a.e(scvtf4s(12, 12)); a.e(scvtf4s(13, 13))
                a.e(fmla4s_e(aa, 12, sa, si)); a.e(fmla4s_e(ab, 13, sb, si))
        a.e(A.add_i(14, 14, 256))
        a.e(A.add_i(9, 9, 128)); a.e(A.add_i(10, 10, 128)); a.e(A.add_i(11, 11, 128)); a.e(A.add_i(12, 12, 128))
        a.e(subs_i(15, 15, 1)); a.bcond(1, lb + "lp")
        a.e(A.mov(13, 2)); a.e(A.add_r(16, 13, sc_row_b)); a.e(A.add_r(17, 16, sc_row_b)); a.e(A.add_r(19, 17, sc_row_b))
        a.e(A.mov(14, 18)); a.e(lsr_i(15, 6, 8))
        for rv in (0, 1, 2, 3): a.e(eor16(rv, rv, rv))
        a.label(lb + "xc")
        a.e(ldr_q_o(12, 14, 0)); a.e(A.add_i(14, 14, 16))
        a.e(ldr_d_o(4, 13, 0)); a.e(fcvtl4s(4, 4)); a.e(fmla4s_v(0, 4, 12)); a.e(A.add_i(13, 13, 8))
        a.e(ldr_d_o(5, 16, 0)); a.e(fcvtl4s(5, 5)); a.e(fmla4s_v(1, 5, 12)); a.e(A.add_i(16, 16, 8))
        a.e(ldr_d_o(6, 17, 0)); a.e(fcvtl4s(6, 6)); a.e(fmla4s_v(2, 6, 12)); a.e(A.add_i(17, 17, 8))
        a.e(ldr_d_o(7, 19, 0)); a.e(fcvtl4s(7, 7)); a.e(fmla4s_v(3, 7, 12)); a.e(A.add_i(19, 19, 8))
        a.e(subs_i(15, 15, 1)); a.bcond(1, lb + "xc")
        for r_acc, r_xc in [(28, 0), (29, 1), (30, 2), (31, 3)]:
            a.e(fsub4s(r_acc, r_acc, r_xc))
            a.e(faddp4s(r_acc, r_acc, r_acc)); a.e(faddps(r_acc, r_acc))
            a.e(fcvtns_w(9, r_acc)); a.e(sxtw_x(9, 9)); a.e(str_post_x(9, 3))
        a.e(lsl_i(9, w_row_b, 2)); a.e(A.add_r(0, 0, 9))
        a.e(lsl_i(9, sc_row_b, 2)); a.e(A.add_r(2, 2, 9))
        a.e(A.add_i(4, 4, 4)); a.b(lb + "r")

    else:
        raise ValueError(variant)
    a.label(lb + "end")


def build_bench_elf(path: Path, variant: str, R: int, K: int, L: int, passes: int, nthreads: int):
    assert K % 256 == 0 and R % (4 * nthreads) == 0
    w_bytes = (R * K) // 2
    sc_bytes = (R * (K // 64)) * 2
    layer_stride = (w_bytes + sc_bytes + 4095) & ~4095
    syn_off = 64
    stk_off = 4096
    off_x = (stk_off + nthreads * 16384 + 4095) & ~4095
    off_xsum = (off_x + K + 4095) & ~4095
    off_y = (off_xsum + (K // 64) * 4 + 4095) & ~4095
    off_w = (off_y + R * 8 + 4095) & ~4095
    arena_sz = off_w + L * layer_stride

    a = A.Asm()
    emit_mmap(a, arena_sz, 28)
    # arena[0..16]=TABLO, [16..32]=0x0F, [32..48]=7
    tab_b = bytes([v & 0xFF for v in J.TABLO])
    for i in range(0, 16, 8):
        load_imm(a, 0, int.from_bytes(tab_b[i:i+8], "little"))
        a.e(str_o(0, 28, i))
    load_imm(a, 0, 0x0F0F0F0F0F0F0F0F)
    a.e(str_o(0, 28, 16)); a.e(str_o(0, 28, 24))
    load_imm(a, 0, 0x0707070707070707)
    a.e(str_o(0, 28, 32)); a.e(str_o(0, 28, 40))

    # Init x
    load_imm(a, 0, off_x); a.e(A.add_r(0, 0, 28))
    load_imm(a, 1, K); a.e(A.movz(2, 0))
    a.label("ix")
    a.e(A.movz(3, 17)); a.e(mul_x(3, 2, 3)); a.e(A.add_i(3, 3, 3))
    a.e(A.movz(4, 127)); a.e(A.udiv(5, 3, 4)); a.e(A.msub(3, 5, 4, 3))
    a.e(A.sub_i(3, 3, 63)); a.e(A.strb(3, 0)); a.e(A.add_i(0, 0, 1))
    a.e(A.add_i(2, 2, 1)); a.e(A.cmp_r(2, 1)); a.bcond(3, "ix")

    # Precompute xsum64 ONCE (before spawning threads, so all workers read clean L1/L2)
    load_imm(a, 0, off_x); a.e(A.add_r(0, 0, 28))
    load_imm(a, 1, off_xsum); a.e(A.add_r(1, 1, 28))
    load_imm(a, 2, K)
    emit_precomp_xsum64(a, 0, 1, 2, "init")

    # Fill layers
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
    a.e(str_o(31, 26, 0)); a.e(str_o(31, 26, 8))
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
    rows_per = R // nthreads
    load_imm(a, 20, rows_per); a.e(mul_x(21, 27, 20)); a.e(A.add_r(22, 21, 20))
    a.e(A.movz(23, 0))
    a.label("pass_lp")
    # Include xsum64 recompute per pass in main thread so timing is 100% honest!
    if variant not in ("dram_read", "k2_fuse64", "k14_sub7_2r"):
        a.cbnz(27, "skip_xs")
        load_imm(a, 0, off_x); a.e(A.add_r(0, 0, 28))
        load_imm(a, 1, off_xsum); a.e(A.add_r(1, 1, 28))
        load_imm(a, 2, K)
        emit_precomp_xsum64(a, 0, 1, 2, "p")
        a.label("skip_xs")
    a.e(A.movz(24, 0))
    load_imm(a, 25, off_w); a.e(A.add_r(25, 25, 28))
    a.label("lay_lp")
    a.e(A.mov(0, 25))
    load_imm(a, 1, off_x); a.e(A.add_r(1, 1, 28))
    load_imm(a, 2, w_bytes); a.e(A.add_r(2, 25, 2))
    load_imm(a, 3, off_y); a.e(A.add_r(3, 3, 28))
    a.e(A.mov(4, 21)); a.e(A.mov(5, 22)); load_imm(a, 6, K)
    load_imm(a, 18, off_xsum); a.e(A.add_r(18, 18, 28))
    emit_kernel2(a, variant, f"k{len(a.w)}")
    load_imm(a, 0, layer_stride); a.e(A.add_r(25, 25, 0))
    a.e(A.add_i(24, 24, 1)); a.e(A.cmp_i(24, L)); a.bcond(3, "lay_lp")
    a.e(A.add_i(23, 23, 1)); load_imm(a, 0, passes); a.e(A.cmp_r(23, 0)); a.bcond(3, "pass_lp")

    if nthreads > 1:
        a.cbz(27, "main_wait")
        a.e(dmb_ish())
        a.e(A.movz(0, 1)); a.e(ldadd_w(0, 26, 1))
        a.e(A.movz(0, 0)); a.e(A.movz(8, 93)); a.e(A.SVC)
        a.label("main_wait")
        a.e(ldr_w(0, 26, 0)); a.e(A.cmp_i(0, nthreads - 1)); a.bcond(A.GE, "main_done")
        a.e(yield_i()); a.b("main_wait")
        a.label("main_done"); a.e(dmb_ish())

    load_imm(a, 20, off_y); a.e(A.add_r(20, 20, 28))
    a.e(ldr_o(0, 20, 0)); emit_print_i64(a, 0)
    load_imm(a, 1, (R - 1) * 8); a.e(A.add_r(20, 20, 1))
    a.e(ldr_o(0, 20, 0)); emit_print_i64(a, 0)
    a.e(A.movz(0, 0)); a.e(A.movz(8, 93)); a.e(A.SVC)
    a.link()
    A.write_elf(a.w, str(path))


def main():
    variants = ["k2_fuse64", "k7_notbl_1r", "k8_notbl_2r", "k9_notbl_2r_p",
                "k10_notbl_2r_d", "k11_notbl_2r_s", "k12_notbl_4r", "k13_notbl_4r_d", "k14_sub7_2r"]
    out = {"parity": {}, "bench": {}}
    with tempfile.TemporaryDirectory(prefix="jy_mvlab2_") as td:
        d = Path(td)
        ref = L1.ref_check(16, 512)
        print("REF(16x512):", ref, flush=True)
        for v in variants:
            elf = d / f"p_{v}.elf"
            build_bench_elf(elf, v, 16, 512, 1, 1, 1)
            r = subprocess.run([str(elf)], capture_output=True, text=True)
            assert r.returncode == 0, (v, r.returncode, r.stderr)
            got = [int(x) for x in r.stdout.split()]
            diff = abs(got[0] - ref)
            print(f"  PARITY {v:16s}: got={got} ref={ref} diff={diff}", flush=True)
            assert got[0] == got[1] and diff == 0, (v, got, ref)
            out["parity"][v] = {"got": got[0], "ref": ref, "diff": diff}
        elf2 = d / "p_t2.elf"
        build_bench_elf(elf2, "k10_notbl_2r_d", 64, 512, 2, 2, 2)
        g2 = [int(x) for x in subprocess.check_output([str(elf2)], text=True).split()]
        assert g2[0] == g2[1] == ref, g2
        print(f"  PARITY persistent_T2 : got={g2} ref={ref}", flush=True)

        R, K, L = 2048, 4096, 4
        configs = [
            ("dram_read",      1, "7"),
            ("dram_read",      2, "6,7"),
            ("dram_read",      8, "0-7"),
            ("k2_fuse64",      1, "7"),
            ("k7_notbl_1r",    1, "7"),
            ("k8_notbl_2r",    1, "7"),
            ("k9_notbl_2r_p",  1, "7"),
            ("k10_notbl_2r_d", 1, "7"),
            ("k11_notbl_2r_s", 1, "7"),
            ("k12_notbl_4r",   1, "7"),
            ("k13_notbl_4r_d", 1, "7"),
            ("k14_sub7_2r",    1, "7"),
            ("k2_fuse64",      2, "6,7"),
            ("k8_notbl_2r",    2, "6,7"),
            ("k10_notbl_2r_d", 2, "6,7"),
            ("k11_notbl_2r_s", 2, "6,7"),
            ("k13_notbl_4r_d", 2, "6,7"),
            ("k10_notbl_2r_d", 4, "0,1,6,7"),
            ("k10_notbl_2r_d", 8, "0-7"),
            ("k13_notbl_4r_d", 8, "0-7"),
        ]
        for v, nt, cpus in configs:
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
    print("=== MV_LAB2_JSON ===")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
