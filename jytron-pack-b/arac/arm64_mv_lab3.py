#!/usr/bin/env python3
"""Jytron v1.1 ARM64 matvec4s64+half Kernel Lab v3 — EXACT TABLO TBL OPTIMIZATION + BIG/LITTLE ATOMIC + DRAM FLOOR.

Compares on real 4 x (2048 x 4096) = 17.0 MiB s64+half (128 MiB FP32 eq):
  1. dram_read      : pure LDP Q read floor (T=1, T=2, T=8)
  2. k2_fuse64      : v1 winner (TBL, 2-row, ldr d) — tested on T=1, T=2, T=4, T=8 (equal + atomic!)
  3. k2_tbl_prfm    : k2 + PRFM PLDL1STRM +256/+320
  4. k2_tbl_dual    : k2 + dual sdot accumulators (v12/v16, v13/v19) + PRFM
  5. k2_tbl_pipe    : k2 + interleaved unpack/sdot + dual acc + PRFM + pre-issued loads
  6. k2_tbl_ldnp    : k2 + LDNP Q non-temporal weight loads (keeps x hot in L1/L2) + dual acc
  7. k2_tbl_1r      : 1-row sequential stream (TBL, dual acc, PRFM)
  8. k2_tbl_4r_hi   : 4-row (TBL, PRFM, dual acc, 2-row scale pipelining)
  9. diag_notbl_2r  : diagnostic ONLY (uniform n-7, zero TBL) to measure exact TBL cycle cost!
Also compares atomic coarse-grain (grain=32, 64) vs static vs big-weighted on T=8 (2×A75 + 6×A55)!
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
ldp_q = L1.ldp_q; fcvtl4s = L1.fcvtl4s; str_post_x = L1.str_post_x
subs_i = L1.subs_i; lsr_i = L1.lsr_i; lsl_i = L1.lsl_i; mul_x = L1.mul_x
ldr_o = L1.ldr_o; str_o = L1.str_o; ldr_w = L1.ldr_w; ldadd_w = L1.ldadd_w
yield_i = L1.yield_i; dmb_ish = L1.dmb_ish; load_imm = L1.load_imm
emit_mmap = L1.emit_mmap; emit_print_i64 = L1.emit_print_i64

def ldr_q_o(d, n, off): return 0x3DC00000 | ((off // 16) << 10) | (n << 5) | d
def ldnp_q(d1, d2, n, off):
    return 0xAC400000 | (((off // 16) & 0x7F) << 15) | (d2 << 10) | (n << 5) | d1
def prfm_s(op, n, off): return 0xF9800000 | ((off // 8) << 10) | (n << 5) | op
def add4s(d, n, m):     return 0x4EA08400 | (m << 16) | (n << 5) | d
def saddlp8h(d, n):     return 0x4E202800 | (n << 5) | d
def saddlp4s(d, n):     return 0x4E602800 | (n << 5) | d
def fmla4s_v(d, n, m):  return 0x4E20CC00 | (m << 16) | (n << 5) | d
def fsub4s(d, n, m):    return 0x4EA0D400 | (m << 16) | (n << 5) | d
def fmul_s(d, n, m):    return 0x1E200800 | (m << 16) | (n << 5) | d
def scvtf_s_w(d, rn):   return 0x1E220000 | (rn << 5) | d
def str_s_post(d, n):   return 0xBC004400 | (n << 5) | d
def str_w_o(t, n, off): return 0xB9000000 | ((off // 4) << 10) | (n << 5) | t


def emit_precomp_xsum64(a, x_ptr_r, xsum_ptr_r, K_r, tag):
    lb = f"xs_{tag}_"
    a.e(A.mov(9, x_ptr_r)); a.e(A.mov(10, xsum_ptr_r))
    a.e(lsr_i(11, K_r, 6)); a.e(A.movz(12, 7)); a.e(scvtf_s_w(16, 12))
    a.label(lb + "lp")
    a.e(ldp_q(0, 1, 9, 0)); a.e(ldp_q(2, 3, 9, 32))
    for k in range(4): a.e(saddlp8h(4 + k, k))
    for k in range(4): a.e(saddlp4s(4 + k, 4 + k))
    a.e(add4s(4, 4, 5)); a.e(add4s(6, 6, 7)); a.e(add4s(4, 4, 6))
    a.e(scvtf4s(4, 4)); a.e(faddp4s(4, 4, 4)); a.e(faddps(4, 4))
    a.e(fmul_s(4, 4, 16)); a.e(str_s_post(4, 10))
    a.e(A.add_i(9, 9, 64)); a.e(subs_i(11, 11, 1)); a.bcond(1, lb + "lp")


def emit_k3(a, variant, tag):
    lb = f"k_{tag}_"
    a.e(ldr_q_o(17, 28, 0))   # TABLO
    a.e(ldr_q_o(18, 28, 16))  # 0x0F
    a.e(lsr_i(7, 6, 1)); a.e(lsr_i(8, 6, 5))
    a.e(mul_x(9, 4, 7)); a.e(A.add_r(0, 0, 9))
    a.e(mul_x(9, 4, 8)); a.e(A.add_r(2, 2, 9))
    a.e(lsl_i(9, 4, 3)); a.e(A.add_r(3, 3, 9))
    w_row_b, sc_row_b = 7, 8

    if variant == "dram_read":
        a.e(eor16(20, 20, 20)); a.e(eor16(21, 21, 21))
        a.label(lb + "r")
        a.e(A.sub_r(9, 5, 4)); a.e(A.cmp_i(9, 2)); a.bcond(3, lb + "end")
        a.e(A.mov(9, 0)); a.e(A.add_r(10, 0, w_row_b))
        a.e(lsr_i(15, 6, 8))
        a.label(lb + "lp")
        a.e(ldp_q(0, 1, 9, 0)); a.e(ldp_q(2, 3, 9, 32))
        a.e(ldp_q(4, 5, 9, 64)); a.e(ldp_q(6, 7, 9, 96))
        a.e(ldp_q(8, 9, 10, 0)); a.e(ldp_q(10, 11, 10, 32))
        a.e(ldp_q(12, 13, 10, 64)); a.e(ldp_q(14, 15, 10, 96))
        a.e(eor16(20, 20, 0)); a.e(eor16(20, 20, 4))
        a.e(eor16(21, 21, 8)); a.e(eor16(21, 21, 12))
        a.e(A.add_i(9, 9, 128)); a.e(A.add_i(10, 10, 128))
        a.e(subs_i(15, 15, 1)); a.bcond(1, lb + "lp")
        a.e(eor16(20, 20, 21)); a.e(fcvtns_w(9, 20)); a.e(sxtw_x(9, 9))
        a.e(str_post_x(9, 3)); a.e(str_post_x(9, 3))
        a.e(A.add_r(0, 0, w_row_b)); a.e(A.add_r(0, 0, w_row_b))
        a.e(A.add_r(2, 2, sc_row_b)); a.e(A.add_r(2, 2, sc_row_b))
        a.e(A.add_i(4, 4, 2)); a.b(lb + "r")

    elif variant == "k2_tbl_1r":
        a.label(lb + "r")
        a.e(A.sub_r(9, 5, 4)); a.e(A.cmp_i(9, 1)); a.bcond(3, lb + "end")
        a.e(A.mov(9, 0)); a.e(A.mov(13, 2)); a.e(A.mov(14, 1)); a.e(lsr_i(15, 6, 8))
        for rv in (20, 21, 22, 23): a.e(eor16(rv, rv, rv))
        a.label(lb + "lp")
        a.e(ldr_d_o(14, 13, 0)); a.e(fcvtl4s(14, 14)); a.e(A.add_i(13, 13, 8))
        a.e(prfm_s(1, 9, 256)); a.e(prfm_s(1, 9, 320))
        a.e(ldp_q(0, 1, 9, 0)); a.e(ldp_q(2, 3, 9, 32))
        a.e(ldp_q(4, 5, 9, 64)); a.e(ldp_q(6, 7, 9, 96))
        for si in range(4):
            xo = 64 * si
            a.e(ldp_q(24, 25, 14, xo)); a.e(ldp_q(26, 27, 14, xo + 32))
            wa, wb = 2 * si, 2 * si + 1
            a.e(and16(8, wa, 18)); a.e(ushr4(9, wa)); a.e(and16(10, wb, 18)); a.e(ushr4(11, wb))
            a.e(tbl(8, 17, 8)); a.e(tbl(9, 17, 9)); a.e(tbl(10, 17, 10)); a.e(tbl(11, 17, 11))
            a.e(eor16(12, 12, 12)); a.e(eor16(13, 13, 13))
            a.e(sdot(12, 8, 24)); a.e(sdot(13, 9, 25)); a.e(sdot(12, 10, 26)); a.e(sdot(13, 11, 27))
            a.e(add4s(12, 12, 13)); a.e(scvtf4s(12, 12)); a.e(fmla4s_e(20 + si, 12, 14, si))
        a.e(A.add_i(14, 14, 256)); a.e(A.add_i(9, 9, 128))
        a.e(subs_i(15, 15, 1)); a.bcond(1, lb + "lp")
        a.e(fadd4s(20, 20, 21)); a.e(fadd4s(22, 22, 23)); a.e(fadd4s(20, 20, 22))
        a.e(faddp4s(20, 20, 20)); a.e(faddps(20, 20))
        a.e(fcvtns_w(9, 20)); a.e(sxtw_x(9, 9)); a.e(str_post_x(9, 3))
        a.e(A.add_r(0, 0, w_row_b)); a.e(A.add_r(2, 2, sc_row_b))
        a.e(A.add_i(4, 4, 1)); a.b(lb + "r")

    elif variant in ("k2_fuse64", "k2_tbl_prfm", "k2_tbl_dual", "k2_tbl_pipe", "k2_tbl_ldnp", "diag_notbl_2r"):
        use_prfm = variant in ("k2_tbl_prfm", "k2_tbl_dual", "k2_tbl_pipe", "diag_notbl_2r")
        use_dual = variant in ("k2_tbl_dual", "k2_tbl_pipe", "k2_tbl_ldnp", "diag_notbl_2r")
        use_pipe = variant == "k2_tbl_pipe"
        use_ldnp = variant == "k2_tbl_ldnp"
        use_tbl  = variant != "diag_notbl_2r"
        a.label(lb + "r")
        a.e(A.sub_r(9, 5, 4)); a.e(A.cmp_i(9, 2)); a.bcond(3, lb + "end")
        a.e(A.mov(9, 0)); a.e(A.add_r(10, 0, w_row_b))
        a.e(A.mov(13, 2)); a.e(A.add_r(16, 2, sc_row_b))
        a.e(A.mov(14, 1)); a.e(lsr_i(15, 6, 8))
        if not use_tbl:
            a.e(A.mov(17, 18))
            a.e(eor16(28, 28, 28)); a.e(eor16(29, 29, 29))
        for rv in (20, 21, 22, 23): a.e(eor16(rv, rv, rv))
        a.label(lb + "lp")
        a.e(ldr_d_o(14, 13, 0)); a.e(fcvtl4s(14, 14)); a.e(A.add_i(13, 13, 8))
        a.e(ldr_d_o(15, 16, 0)); a.e(fcvtl4s(15, 15)); a.e(A.add_i(16, 16, 8))
        if not use_tbl:
            a.e(ldr_q_o(30, 17, 0)); a.e(A.add_i(17, 17, 16))
            a.e(fmla4s_v(28, 14, 30)); a.e(fmla4s_v(29, 15, 30))
        if use_prfm:
            a.e(prfm_s(1, 9, 256)); a.e(prfm_s(1, 10, 256))
            a.e(prfm_s(1, 9, 320)); a.e(prfm_s(1, 10, 320))
        ld_fn = ldnp_q if use_ldnp else ldp_q
        if use_pipe:
            a.e(ldp_q(0, 1, 9, 0)); a.e(ldp_q(2, 3, 10, 0))
        for si in range(4):
            xo, wo = 64 * si, 32 * si
            a.e(ldp_q(24, 25, 14, xo)); a.e(ldp_q(26, 27, 14, xo + 32))
            if not use_pipe:
                a.e(ld_fn(0, 1, 9, wo)); a.e(ld_fn(2, 3, 10, wo))
            if use_pipe:
                # Interleave AND/USHR/TBL on r0 -> issue r1 loads while TBL/SDOT execute!
                a.e(and16(4, 0, 18)); a.e(ushr4(8, 0))
                a.e(and16(5, 1, 18)); a.e(ushr4(9, 1))
                a.e(and16(6, 2, 18)); a.e(ushr4(10, 2))
                a.e(and16(7, 3, 18)); a.e(ushr4(11, 3))
                if si < 3:
                    a.e(ldp_q(0, 1, 9, wo + 32)); a.e(ldp_q(2, 3, 10, wo + 32))
                if use_tbl:
                    a.e(tbl(4, 17, 4)); a.e(tbl(8, 17, 8)); a.e(tbl(5, 17, 5)); a.e(tbl(9, 17, 9))
                    a.e(tbl(6, 17, 6)); a.e(tbl(10, 17, 10)); a.e(tbl(7, 17, 7)); a.e(tbl(11, 17, 11))
            else:
                for k in range(4): a.e(and16(4 + k, k, 18)); a.e(ushr4(8 + k, k))
                if use_tbl:
                    for k in range(4): a.e(tbl(4 + k, 17, 4 + k)); a.e(tbl(8 + k, 17, 8 + k))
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
            if not use_tbl: a.e(fsub4s(r_acc, r_acc, r_xc))
            a.e(faddp4s(r_acc, r_acc, r_acc)); a.e(faddps(r_acc, r_acc))
            a.e(fcvtns_w(9, r_acc)); a.e(sxtw_x(9, 9)); a.e(str_post_x(9, 3))
        a.e(A.add_r(0, 0, w_row_b)); a.e(A.add_r(0, 0, w_row_b))
        a.e(A.add_r(2, 2, sc_row_b)); a.e(A.add_r(2, 2, sc_row_b))
        a.e(A.add_i(4, 4, 2)); a.b(lb + "r")
    else:
        raise ValueError(variant)
    a.label(lb + "end")


def build_elf(path: Path, variant: str, R: int, K: int, L: int, passes: int, nthreads: int, sched="static", grain=64):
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
    tab_b = bytes([v & 0xFF for v in J.TABLO])
    for i in range(0, 16, 8):
        load_imm(a, 0, int.from_bytes(tab_b[i:i+8], "little"))
        a.e(str_o(0, 28, i))
    load_imm(a, 0, 0x0F0F0F0F0F0F0F0F)
    a.e(str_o(0, 28, 16)); a.e(str_o(0, 28, 24))

    load_imm(a, 0, off_x); a.e(A.add_r(0, 0, 28))
    load_imm(a, 1, K); a.e(A.movz(2, 0))
    a.label("ix")
    a.e(A.movz(3, 17)); a.e(mul_x(3, 2, 3)); a.e(A.add_i(3, 3, 3))
    a.e(A.movz(4, 127)); a.e(A.udiv(5, 3, 4)); a.e(A.msub(3, 5, 4, 3))
    a.e(A.sub_i(3, 3, 63)); a.e(A.strb(3, 0)); a.e(A.add_i(0, 0, 1))
    a.e(A.add_i(2, 2, 1)); a.e(A.cmp_r(2, 1)); a.bcond(3, "ix")

    load_imm(a, 0, off_x); a.e(A.add_r(0, 0, 28))
    load_imm(a, 1, off_xsum); a.e(A.add_r(1, 1, 28))
    load_imm(a, 2, K)
    emit_precomp_xsum64(a, 0, 1, 2, "init")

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

    # syn_off: +0 done_count, +64 next_r (atomic coarse-grain), +128.. per-pass counters!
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
        a.e(A.mov(4, 21)); a.e(A.mov(5, 22)); load_imm(a, 6, K)
        load_imm(a, 18, off_xsum); a.e(A.add_r(18, 18, 28))
        emit_k3(a, variant, f"k{len(a.w)}")
        load_imm(a, 0, layer_stride); a.e(A.add_r(25, 25, 0))
        a.e(A.add_i(24, 24, 1)); a.e(A.cmp_i(24, L)); a.bcond(3, "lay_lp")
        a.e(A.add_i(23, 23, 1)); load_imm(a, 0, passes); a.e(A.cmp_r(23, 0)); a.bcond(3, "pass_lp")
    else:
        # Coarse-grain atomic over (pass * L * (R // grain)) total work units — ZERO barrier between layers!
        chunks_per_layer = R // grain
        total_chunks = passes * L * chunks_per_layer
        a.label("at_loop")
        a.e(A.movz(0, 1)); a.e(A.add_i(1, 26, 64)); a.e(ldadd_w(0, 1, 19))  # x19 = global chunk idx
        load_imm(a, 9, total_chunks); a.e(A.cmp_r(19, 9)); a.bcond(A.GE, "at_done")
        # layer_idx = (x19 // chunks_per_layer) % L
        load_imm(a, 9, chunks_per_layer)
        a.e(A.udiv(10, 19, 9))       # pass*L + lay
        a.e(A.msub(11, 10, 9, 19))   # chunk_in_layer
        load_imm(a, 9, L)
        a.e(A.udiv(12, 10, 9))
        a.e(A.msub(13, 12, 9, 10))   # lay in 0..L-1
        load_imm(a, 9, layer_stride); a.e(mul_x(25, 13, 9))
        load_imm(a, 9, off_w); a.e(A.add_r(25, 25, 9)); a.e(A.add_r(25, 25, 28))
        load_imm(a, 9, grain); a.e(mul_x(4, 11, 9)); a.e(A.add_r(5, 4, 9))
        a.e(A.mov(0, 25))
        load_imm(a, 1, off_x); a.e(A.add_r(1, 1, 28))
        load_imm(a, 2, w_bytes); a.e(A.add_r(2, 25, 2))
        load_imm(a, 3, off_y); a.e(A.add_r(3, 3, 28))
        load_imm(a, 6, K); load_imm(a, 18, off_xsum); a.e(A.add_r(18, 18, 28))
        emit_k3(a, variant, f"ka{len(a.w)}")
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

    load_imm(a, 20, off_y); a.e(A.add_r(20, 20, 28))
    a.e(ldr_o(0, 20, 0)); emit_print_i64(a, 0)
    load_imm(a, 1, (R - 1) * 8); a.e(A.add_r(20, 20, 1))
    a.e(ldr_o(0, 20, 0)); emit_print_i64(a, 0)
    a.e(A.movz(0, 0)); a.e(A.movz(8, 93)); a.e(A.SVC)
    a.link()
    A.write_elf(a.w, str(path))


def main():
    exact_vars = ["k2_fuse64", "k2_tbl_1r", "k2_tbl_prfm", "k2_tbl_dual", "k2_tbl_pipe", "k2_tbl_ldnp"]
    out = {"parity": {}, "bench": {}}
    with tempfile.TemporaryDirectory(prefix="jy_mvlab3_") as td:
        d = Path(td)
        ref = L1.ref_check(16, 512)
        print("REF(16x512):", ref, flush=True)
        for v in exact_vars:
            elf = d / f"p_{v}.elf"
            build_elf(elf, v, 16, 512, 1, 1, 1)
            r = subprocess.run([str(elf)], capture_output=True, text=True)
            assert r.returncode == 0, (v, r.returncode, r.stderr)
            got = [int(x) for x in r.stdout.split()]
            assert got[0] == got[1] == ref, (v, got, ref)
            print(f"  PARITY {v:16s}: got={got} ref={ref} diff=0", flush=True)
            out["parity"][v] = {"got": got[0], "ref": ref, "diff": 0}
        # Diagnostic uniform-4bit control (no TBL) parity check only prints value
        ea0 = d / "p_diag.elf"; build_elf(ea0, "diag_notbl_2r", 16, 512, 1, 1, 1)
        gd = [int(x) for x in subprocess.check_output([str(ea0)], text=True).split()]
        print(f"  DIAG   diag_notbl_2r   : got={gd} (uniform n-7, expected -161)", flush=True)
        assert gd[0] == gd[1] == -161, gd
        # Verify atomic parity on T=8
        ea8 = d / "p_at8.elf"; build_elf(ea8, "k2_tbl_dual", 256, 512, 2, 2, 8, sched="atomic", grain=32)
        g8 = [int(x) for x in subprocess.check_output([str(ea8)], text=True).split()]
        assert g8[0] == g8[1] == ref, g8
        print(f"  PARITY atomic_T8_g32   : got={g8} ref={ref} diff=0", flush=True)

        R, K, L = 2048, 4096, 4
        configs = [
            ("dram_read",      1, "7",       "static", 64),
            ("dram_read",      2, "6,7",     "static", 64),
            ("dram_read",      8, "0-7",     "atomic", 64),
            ("k2_fuse64",      1, "7",       "static", 64),
            ("k2_tbl_1r",      1, "7",       "static", 64),
            ("k2_tbl_prfm",    1, "7",       "static", 64),
            ("k2_tbl_dual",    1, "7",       "static", 64),
            ("k2_tbl_pipe",    1, "7",       "static", 64),
            ("k2_tbl_ldnp",    1, "7",       "static", 64),
            ("diag_notbl_2r",  1, "7",       "static", 64),
            ("k2_fuse64",      2, "6,7",     "static", 64),
            ("k2_tbl_dual",    2, "6,7",     "static", 64),
            ("k2_tbl_pipe",    2, "6,7",     "static", 64),
            ("k2_tbl_ldnp",    2, "6,7",     "static", 64),
            ("diag_notbl_2r",  2, "6,7",     "static", 64),
            ("k2_tbl_dual",    4, "0,1,6,7", "atomic", 64),
            ("k2_fuse64",      8, "0-7",     "static", 64),
            ("k2_tbl_dual",    8, "0-7",     "atomic", 64),
            ("k2_tbl_dual",    8, "0-7",     "atomic", 32),
            ("k2_tbl_pipe",    8, "0-7",     "atomic", 64),
            ("k2_tbl_ldnp",    8, "0-7",     "atomic", 64),
            ("diag_notbl_2r",  8, "0-7",     "atomic", 64),
        ]
        for v, nt, cpus, sc, gr in configs:
            tag = f"{v}_T{nt}_{cpus}_{sc[0]}{gr if sc=='atomic' else ''}"
            ea = d / f"b_{tag}_a.elf"
            eb = d / f"b_{tag}_b.elf"
            pa, pb = 2, 10
            build_elf(ea, v, R, K, L, pa, nt, sched=sc, grain=gr)
            build_elf(eb, v, R, K, L, pb, nt, sched=sc, grain=gr)
            subprocess.run(["taskset", "-c", cpus, str(ea)], check=True, stdout=subprocess.DEVNULL)
            ts = []
            for _ in range(5):
                t0 = time.perf_counter(); subprocess.run(["taskset", "-c", cpus, str(ea)], check=True, stdout=subprocess.DEVNULL); t1 = time.perf_counter()
                t2 = time.perf_counter(); subprocess.run(["taskset", "-c", cpus, str(eb)], check=True, stdout=subprocess.DEVNULL); t3 = time.perf_counter()
                ts.append(((t3 - t2) - (t1 - t0)) * 1000.0 / (pb - pa))
            ts.sort()
            med = round(ts[2], 3)
            gbps = round((17.0 * 1048576 / 1e9) / (med / 1000.0), 2)
            out["bench"][tag] = {"median_ms": med, "min_ms": round(ts[0], 3), "max_ms": round(ts[-1], 3), "eff_GBs": gbps, "vs_np30p22_x": round(30.222 / med, 2)}
            print(f"  BENCH {tag:34s}: {med:6.3f} ms [{ts[0]:.3f}, {ts[-1]:.3f}]  {gbps:4.2f} GB/s  {30.222/med:5.2f}x", flush=True)
    print("=== MV_LAB3_JSON ===")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
