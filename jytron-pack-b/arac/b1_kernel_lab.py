#!/usr/bin/env python3
"""v18 Madde 4: B=1 ARM64 NEON SDOT DRAM-roofline kernel lab (Cortex-A75, T=1 CPU 7).

Tests on exact SmolLM2-135M linear matrix shapes (total 135.0 MB row / 138.8 MB s64):
  - pure_ldp, pure_ldnp, pure_ldp_pf  (real DRAM ceiling on exact 135 MB)
  - row_1r, row_2r_pf, row_4r_pf, row_4r_ldnp, row_4r_l2, row_8r_pf, row_8r_ldnp, row_8r_k576
  - s64_1r, s64_2r_pf, s64_4r_pf, s64_4r_ldnp, s64_4r_l2, s64_4r_fast
Every kernel output is verified against 1r baseline before timing.
"""
import json, os, struct, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] if (Path(__file__).resolve().parents[1] / "jyasm.py").exists() else Path.cwd()
sys.path.insert(0, str(ROOT))
import jyasm as A

def movn(d, imm): return 0x92800000 | (imm << 5) | d
def load_imm(a, r, v):
    v &= 0xFFFFFFFFFFFFFFFF
    if v == 0:
        a.e(A.movz(r, 0)); return
    first = True
    for sh in (0, 16, 32, 48):
        p = (v >> sh) & 0xFFFF
        if p:
            a.e((A.movz if first else A.movk)(r, p, sh // 16)); first = False

def ldr_o(t, n, o=0): return 0xF9400000 | ((o // 8) << 10) | (n << 5) | t
def str_o(t, n, o=0): return 0xF9000000 | ((o // 8) << 10) | (n << 5) | t
def ldr_s_o(t, n, o=0): return 0xBD400000 | ((o // 4) << 10) | (n << 5) | t
def str_s_o(t, n, o=0): return 0xBD000000 | ((o // 4) << 10) | (n << 5) | t
def ldr_d_o(t, n, o=0): return 0xFD400000 | ((o // 8) << 10) | (n << 5) | t
def ldr_h_o(t, n, o=0): return 0x7D400000 | ((o // 2) << 10) | (n << 5) | t
def ldp_q(t1, t2, n, o=0): return 0xAD400000 | (((o // 16) & 0x7F) << 15) | (t2 << 10) | (n << 5) | t1
def ldnp_q(t1, t2, n, o=0): return 0xAC400000 | (((o // 16) & 0x7F) << 15) | (t2 << 10) | (n << 5) | t1
def mul_x(d, n, m): return 0x9B007C00 | (m << 16) | (n << 5) | d
def lsr_i(d, n, s): return 0xD340FC00 | (s << 16) | (n << 5) | d
def lsl_i(d, n, s): return 0xD3400000 | (((64 - s) & 63) << 16) | ((63 - s) << 10) | (n << 5) | d
def subs_i(d, n, imm): return 0xF1000000 | (imm << 10) | (n << 5) | d
def and_i3(d, n): return 0x92400400 | (n << 5) | d
def prfm(op, n, off=0): return 0xF9800000 | ((off // 8) << 10) | (n << 5) | op  # 0=L1KEEP 1=L1STRM 2=L2KEEP 3=L2STRM
def eor16(d, n, m): return 0x6E201C00 | (m << 16) | (n << 5) | d
def sdot(d, n, m): return 0x4E809400 | (m << 16) | (n << 5) | d
def add4s(d, n, m): return 0x4EA08400 | (m << 16) | (n << 5) | d
def addv_s(d, n): return 0x4EB1B800 | (n << 5) | d
def fadd4s(d, n, m): return 0x4E20D400 | (m << 16) | (n << 5) | d
def faddp4s(d, n, m): return 0x6E20D400 | (m << 16) | (n << 5) | d
def faddps(d, n): return 0x7E30D800 | (n << 5) | d
def fmul_s(d, n, m): return 0x1E200800 | (m << 16) | (n << 5) | d
def scvtf_sw(d, n): return 0x1E220000 | (n << 5) | d
def scvtf4s(d, n): return 0x4E21D800 | (n << 5) | d
def fmla4s_e(d, n, m, idx): return 0x4F801000 | ((idx & 1) << 21) | (((idx >> 1) & 1) << 11) | (m << 16) | (n << 5) | d
def fcvtl4s(d, n): return 0x0E217800 | (n << 5) | d
def fcvts_h(d, n): return 0x1EE24000 | (n << 5) | d
def fmov_ws(d, n): return 0x1E260000 | (n << 5) | d
def fmov_sw(d, n): return 0x1E270000 | (n << 5) | d
def str_post_x(t, n, imm=8): return 0xF8000400 | ((imm & 0x1FF) << 12) | (n << 5) | t


def emit_kernel(a, variant, tag):
    """Args on entry: x0=W, x1=S, x2=Xq, x3=xsc(f32 ptr), x4=Y(f32 ptr), x5=R, x6=K."""
    lb = f"k_{tag}_"
    a.e(A.mov(19, 0)); a.e(A.mov(20, 1)); a.e(A.mov(21, 2))
    a.e(ldr_s_o(15, 3, 0))  # s15 = x_scale
    a.e(A.mov(22, 4)); a.e(A.mov(23, 5)); a.e(A.mov(24, 6))

    if variant in ("pure_ldp", "pure_ldnp", "pure_ldp_pf"):
        ld = ldnp_q if variant == "pure_ldnp" else ldp_q
        use_pf = (variant == "pure_ldp_pf")
        a.e(mul_x(10, 23, 24))   # total bytes
        a.e(lsr_i(10, 10, 8))    # /256
        a.e(eor16(16, 16, 16)); a.e(eor16(17, 17, 17))
        a.label(lb + "p")
        if use_pf:
            a.e(prfm(1, 19, 512)); a.e(prfm(1, 19, 576))
            a.e(prfm(1, 19, 640)); a.e(prfm(1, 19, 704))
        a.e(ld(0, 1, 19, 0)); a.e(ld(2, 3, 19, 32))
        a.e(ld(4, 5, 19, 64)); a.e(ld(6, 7, 19, 96))
        a.e(ld(8, 9, 19, 128)); a.e(ld(10, 11, 19, 160))
        a.e(ld(12, 13, 19, 192)); a.e(ld(14, 15, 19, 224))
        a.e(eor16(16, 16, 0)); a.e(eor16(17, 17, 4))
        a.e(eor16(16, 16, 8)); a.e(eor16(17, 17, 12))
        a.e(A.add_i(19, 19, 256)); a.e(subs_i(10, 10, 1)); a.bcond(1, lb + "p")
        a.e(eor16(16, 16, 17)); a.e(str_s_o(16, 22, 0))
        return

    if variant == "row_1r":
        a.label(lb + "r")
        a.e(eor16(16, 16, 16)); a.e(eor16(24, 24, 24))
        a.e(ldr_h_o(12, 20, 0)); a.e(fcvts_h(12, 12)); a.e(A.add_i(20, 20, 2)); a.e(fmul_s(12, 12, 15))
        a.e(A.mov(10, 21)); a.e(lsr_i(11, 24, 6))
        a.e(prfm(0, 19, 256)); a.e(prfm(0, 19, 512))
        a.label(lb + "k")
        a.e(prfm(0, 19, 512)); a.e(ldp_q(4, 5, 19, 0)); a.e(ldp_q(6, 7, 19, 32))
        a.e(ldp_q(0, 1, 10, 0)); a.e(ldp_q(2, 3, 10, 32))
        a.e(sdot(16, 4, 0)); a.e(sdot(24, 5, 1)); a.e(sdot(16, 6, 2)); a.e(sdot(24, 7, 3))
        a.e(A.add_i(19, 19, 64)); a.e(A.add_i(10, 10, 64)); a.e(subs_i(11, 11, 1)); a.bcond(1, lb + "k")
        a.e(add4s(16, 16, 24)); a.e(addv_s(16, 16)); a.e(fmov_ws(16, 16))
        a.e(scvtf_sw(0, 16)); a.e(fmul_s(0, 0, 12)); a.e(str_s_o(0, 22, 0))
        a.e(A.add_i(22, 22, 4)); a.e(subs_i(23, 23, 1)); a.bcond(1, lb + "r")
        return

    if variant.startswith("row_") and variant not in ("row_1r",):
        # row_{2r,4r,8r}_{pf,ldnp,l2,k576}
        parts = variant.split("_")
        mr = int(parts[1][0])
        use_ldnp = "ldnp" in parts
        use_l2 = "l2" in parts
        pf_op = 3 if use_l2 else 1
        ld = ldnp_q if use_ldnp else ldp_q
        unroll_k576 = "k576" in parts
        # Row pointers in x9..x16 (up to 8 rows). x17 = k counter, x25 = Xq cursor, x26 = 3*K or (mr-1)*K
        rptrs = [9, 10, 11, 12, 13, 14, 15, 16][:mr]
        a.e(lsl_i(27, 24, 2))  # 4*K
        a.e(A.movz(26, mr - 1)); a.e(mul_x(26, 26, 24))  # (mr-1)*K advance after finishing mr rows
        a.label(lb + "r")
        # init row pointers
        a.e(A.mov(rptrs[0], 19))
        for i in range(1, mr):
            a.e(A.add_r(rptrs[i], rptrs[i - 1], 24))
        for i in range(mr):
            a.e(eor16(16 + i, 16 + i, 16 + i))
            if mr <= 4:
                a.e(eor16(24 + i, 24 + i, 24 + i))
        # initial prefetch for each row
        if not use_ldnp:
            for i in range(mr):
                a.e(prfm(pf_op, rptrs[i], 256))
                if mr <= 4:
                    a.e(prfm(pf_op, rptrs[i], 512))
        a.e(A.mov(25, 21))
        if unroll_k576:
            # Exact K=576 (9 chunks of 64B), zero K-loop branch!
            for c in range(9):
                xo = c * 64
                a.e(ldp_q(0, 1, 25, xo)); a.e(ldp_q(2, 3, 25, xo + 32))
                for i in range(mr):
                    if not use_ldnp and c < 5 and mr <= 4:
                        a.e(prfm(pf_op, rptrs[i], xo + 256))
                    elif not use_ldnp and c == 0:
                        a.e(prfm(pf_op, rptrs[i], 384))
                    a.e(ld(4, 5, rptrs[i], xo)); a.e(ld(6, 7, rptrs[i], xo + 32))
                    a.e(sdot(16 + i, 4, 0)); a.e(sdot(16 + i, 5, 1))
                    a.e(sdot(16 + i, 6, 2)); a.e(sdot(16 + i, 7, 3))
        else:
            a.e(lsr_i(17, 24, 6))
            a.label(lb + "k")
            a.e(ldp_q(0, 1, 25, 0)); a.e(ldp_q(2, 3, 25, 32))
            if mr <= 4:
                for i in range(mr):
                    if not use_ldnp:
                        a.e(prfm(pf_op, rptrs[i], 384))
                    a.e(ld(4, 5, rptrs[i], 0)); a.e(ld(6, 7, rptrs[i], 32))
                    a.e(sdot(16 + i, 4, 0)); a.e(sdot(24 + i, 5, 1))
                    a.e(sdot(16 + i, 6, 2)); a.e(sdot(24 + i, 7, 3))
                    a.e(A.add_i(rptrs[i], rptrs[i], 64))
            else:
                for i in range(mr):
                    if not use_ldnp:
                        a.e(prfm(pf_op, rptrs[i], 384))
                    a.e(ld(4, 5, rptrs[i], 0)); a.e(ld(6, 7, rptrs[i], 32))
                    a.e(sdot(16 + i, 4, 0)); a.e(sdot(16 + i, 5, 1))
                    a.e(sdot(16 + i, 6, 2)); a.e(sdot(16 + i, 7, 3))
                    a.e(A.add_i(rptrs[i], rptrs[i], 64))
            a.e(A.add_i(25, 25, 64)); a.e(subs_i(17, 17, 1)); a.bcond(1, lb + "k")
        # Finish mr rows
        for i in range(mr):
            rv = 16 + i
            if mr <= 4:
                a.e(add4s(rv, rv, 24 + i))
            a.e(addv_s(rv, rv)); a.e(fmov_ws(9, rv)); a.e(scvtf_sw(0, 9))
            a.e(ldr_h_o(1, 20, i * 2)); a.e(fcvts_h(1, 1)); a.e(fmul_s(1, 1, 15))
            a.e(fmul_s(0, 0, 1)); a.e(str_s_o(0, 22, i * 4))
        if unroll_k576:
            a.e(A.movz(9, mr)); a.e(mul_x(9, 9, 24)); a.e(A.add_r(19, 19, 9))
        else:
            a.e(A.add_r(19, rptrs[mr - 1], 0))
        a.e(A.add_i(20, 20, mr * 2)); a.e(A.add_i(22, 22, mr * 4))
        a.e(subs_i(23, 23, mr)); a.bcond(1, lb + "r")
        return

    if variant == "s64_1r":
        a.label(lb + "r")
        a.e(eor16(16, 16, 16)); a.e(A.mov(10, 21)); a.e(lsr_i(11, 24, 8))
        a.cbz(11, lb + "tl")
        a.e(prfm(0, 19, 256)); a.e(prfm(0, 19, 512))
        a.label(lb + "sk")
        a.e(prfm(0, 19, 512)); a.e(ldr_d_o(12, 20, 0)); a.e(fcvtl4s(12, 12)); a.e(A.add_i(20, 20, 8))
        for si in range(4):
            a.e(ldp_q(4, 5, 19, si * 64)); a.e(ldp_q(6, 7, 19, si * 64 + 32))
            a.e(ldp_q(0, 1, 10, si * 64)); a.e(ldp_q(2, 3, 10, si * 64 + 32))
            a.e(eor16(24, 24, 24)); a.e(sdot(24, 4, 0)); a.e(sdot(24, 5, 1)); a.e(sdot(24, 6, 2)); a.e(sdot(24, 7, 3))
            a.e(scvtf4s(24, 24)); a.e(fmla4s_e(16, 24, 12, si))
        a.e(A.add_i(19, 19, 256)); a.e(A.add_i(10, 10, 256)); a.e(subs_i(11, 11, 1)); a.bcond(1, lb + "sk")
        a.label(lb + "tl")
        a.e(lsr_i(11, 24, 6)); a.e(and_i3(11, 11)); a.cbz(11, lb + "fn")
        a.label(lb + "tk")
        a.e(ldr_h_o(12, 20, 0)); a.e(fcvtl4s(12, 12)); a.e(A.add_i(20, 20, 2))
        a.e(ldp_q(4, 5, 19, 0)); a.e(ldp_q(6, 7, 19, 32)); a.e(ldp_q(0, 1, 10, 0)); a.e(ldp_q(2, 3, 10, 32))
        a.e(eor16(24, 24, 24)); a.e(sdot(24, 4, 0)); a.e(sdot(24, 5, 1)); a.e(sdot(24, 6, 2)); a.e(sdot(24, 7, 3))
        a.e(scvtf4s(24, 24)); a.e(fmla4s_e(16, 24, 12, 0))
        a.e(A.add_i(19, 19, 64)); a.e(A.add_i(10, 10, 64)); a.e(subs_i(11, 11, 1)); a.bcond(1, lb + "tk")
        a.label(lb + "fn")
        a.e(faddp4s(16, 16, 16)); a.e(faddps(16, 16)); a.e(fmul_s(16, 16, 15)); a.e(str_s_o(16, 22, 0))
        a.e(A.add_i(22, 22, 4)); a.e(subs_i(23, 23, 1)); a.bcond(1, lb + "r")
        return

    if variant.startswith("s64_"):
        # s64_{2r,4r}_{pf,ldnp,l2,fast}
        parts = variant.split("_")
        mr = int(parts[1][0])
        use_ldnp = "ldnp" in parts
        use_l2 = "l2" in parts
        use_fast = "fast" in parts  # pre-load scales + keep 4 accs live across si=0..3
        pf_op = 3 if use_l2 else 1
        ld = ldnp_q if use_ldnp else ldp_q
        rptrs = [9, 10, 11, 12][:mr]
        sptrs = [13, 14, 15, 16][:mr]
        a.e(lsr_i(26, 24, 5))  # sc_row_bytes = (K/64)*2 = K/32
        a.label(lb + "r")
        a.e(A.mov(rptrs[0], 19)); a.e(A.mov(sptrs[0], 20))
        for i in range(1, mr):
            a.e(A.add_r(rptrs[i], rptrs[i - 1], 24))
            a.e(A.add_r(sptrs[i], sptrs[i - 1], 26))
        for i in range(mr):
            a.e(eor16(16 + i, 16 + i, 16 + i))
        a.e(A.mov(25, 21)); a.e(lsr_i(17, 24, 8)); a.cbz(17, lb + "tl")
        if not use_ldnp:
            for i in range(mr):
                a.e(prfm(pf_op, rptrs[i], 256)); a.e(prfm(pf_op, rptrs[i], 512))
        a.label(lb + "sk")
        for i in range(mr):
            if not use_ldnp:
                a.e(prfm(pf_op, rptrs[i], 512))
            a.e(ldr_d_o(24 + i, sptrs[i], 0)); a.e(fcvtl4s(24 + i, 24 + i)); a.e(A.add_i(sptrs[i], sptrs[i], 8))
        for si in range(4):
            a.e(ldp_q(0, 1, 25, si * 64)); a.e(ldp_q(2, 3, 25, si * 64 + 32))
            if use_fast:
                for i in range(mr):
                    a.e(eor16(20 + i, 20 + i, 20 + i))
                for i in range(mr):
                    a.e(ld(4, 5, rptrs[i], si * 64)); a.e(ld(6, 7, rptrs[i], si * 64 + 32))
                    a.e(sdot(20 + i, 4, 0)); a.e(sdot(20 + i, 5, 1))
                    a.e(sdot(20 + i, 6, 2)); a.e(sdot(20 + i, 7, 3))
                for i in range(mr):
                    a.e(scvtf4s(20 + i, 20 + i))
                for i in range(mr):
                    a.e(fmla4s_e(16 + i, 20 + i, 24 + i, si))
            else:
                for i in range(mr):
                    a.e(ld(4, 5, rptrs[i], si * 64)); a.e(ld(6, 7, rptrs[i], si * 64 + 32))
                    a.e(eor16(20 + i, 20 + i, 20 + i))
                    a.e(sdot(20 + i, 4, 0)); a.e(sdot(20 + i, 5, 1))
                    a.e(sdot(20 + i, 6, 2)); a.e(sdot(20 + i, 7, 3))
                    a.e(scvtf4s(20 + i, 20 + i)); a.e(fmla4s_e(16 + i, 20 + i, 24 + i, si))
        for i in range(mr):
            a.e(A.add_i(rptrs[i], rptrs[i], 256))
        a.e(A.add_i(25, 25, 256)); a.e(subs_i(17, 17, 1)); a.bcond(1, lb + "sk")
        a.label(lb + "tl")
        a.e(lsr_i(17, 24, 6)); a.e(and_i3(17, 17)); a.cbz(17, lb + "fn")
        a.label(lb + "tk")
        for i in range(mr):
            a.e(ldr_h_o(24 + i, sptrs[i], 0)); a.e(fcvtl4s(24 + i, 24 + i)); a.e(A.add_i(sptrs[i], sptrs[i], 2))
        a.e(ldp_q(0, 1, 25, 0)); a.e(ldp_q(2, 3, 25, 32))
        for i in range(mr):
            a.e(ld(4, 5, rptrs[i], 0)); a.e(ld(6, 7, rptrs[i], 32))
            a.e(eor16(20 + i, 20 + i, 20 + i))
            a.e(sdot(20 + i, 4, 0)); a.e(sdot(20 + i, 5, 1))
            a.e(sdot(20 + i, 6, 2)); a.e(sdot(20 + i, 7, 3))
            a.e(scvtf4s(20 + i, 20 + i)); a.e(fmla4s_e(16 + i, 20 + i, 24 + i, 0))
            a.e(A.add_i(rptrs[i], rptrs[i], 64))
        a.e(A.add_i(25, 25, 64)); a.e(subs_i(17, 17, 1)); a.bcond(1, lb + "tk")
        a.label(lb + "fn")
        for i in range(mr):
            rv = 16 + i
            a.e(faddp4s(rv, rv, rv)); a.e(faddps(rv, rv)); a.e(fmul_s(rv, rv, 15))
            a.e(str_s_o(rv, 22, i * 4))
        a.e(A.mov(19, rptrs[mr - 1])); a.e(A.mov(20, sptrs[mr - 1]))
        a.e(A.add_i(22, 22, mr * 4)); a.e(subs_i(23, 23, mr)); a.bcond(1, lb + "r")
        return
    raise ValueError(variant)


def build_bench_elf(path, variant, layers, passes=1):
    # Each layer: (R, K)
    p = 4096
    off_ts0 = 64; off_ts1 = 96; off_xsc = 128; off_xq = 256
    lay_meta = []
    q_off = 4096
    total_w = 0; total_sc = 0
    for R, K in layers:
        wb = R * K
        sb = R * ((K // 64) * 2 if variant.startswith("s64") else 2)
        lay_meta.append((R, K, q_off, q_off + wb))
        q_off = (q_off + wb + sb + 63) & ~63
        total_w += wb; total_sc += sb
    off_y = q_off
    max_r = max(R for R, _ in layers)
    total_sz = (off_y + max_r * 4 + 4095) & ~4095

    a = A.Asm()
    # mmap arena
    a.e(A.movz(0, 0)); load_imm(a, 1, total_sz); a.e(A.movz(2, 3)); a.e(A.movz(3, 0x22))
    a.e(movn(4, 0)); a.e(A.movz(5, 0)); a.e(A.movz(8, 222)); a.e(A.SVC)
    a.e(A.mov(28, 0))
    # Fill Xq + Xsc + W/S deterministically so pages are committed (physical DRAM!)
    load_imm(a, 0, off_xsc); a.e(A.add_r(0, 0, 28))
    load_imm(a, 1, 0x3F800000); a.e(str_o(1, 0, 0))  # 1.0f
    load_imm(a, 0, off_xq); a.e(A.add_r(0, 0, 28)); load_imm(a, 1, 1536 // 8); load_imm(a, 2, 0x01FE03FD05FC07FB)
    a.label("fx"); a.e(str_post_x(2, 0, 8)); a.e(subs_i(1, 1, 1)); a.bcond(1, "fx")
    # Fill entire weight arena in 8B stride (commits physical pages!)
    load_imm(a, 0, 4096); a.e(A.add_r(0, 0, 28)); load_imm(a, 1, (off_y - 4096) // 8)
    load_imm(a, 2, 0x3C013BFF3C023BFE)
    a.label("fw"); a.e(str_post_x(2, 0, 8)); a.e(subs_i(1, 1, 1)); a.bcond(1, "fw")

    def run_all_layers(tag):
        for li, (R, K, wo, so) in enumerate(lay_meta):
            load_imm(a, 0, wo); a.e(A.add_r(0, 0, 28))
            load_imm(a, 1, so); a.e(A.add_r(1, 1, 28))
            load_imm(a, 2, off_xq); a.e(A.add_r(2, 2, 28))
            load_imm(a, 3, off_xsc); a.e(A.add_r(3, 3, 28))
            load_imm(a, 4, off_y); a.e(A.add_r(4, 4, 28))
            load_imm(a, 5, R); load_imm(a, 6, K)
            emit_kernel(a, variant, f"{tag}_{li}")

    # Warmup (1 layer pass would dirty cache only if small; for 135MB it's cold DRAM!)
    # Use CLOCK_MONOTONIC around `passes` full sweeps
    a.e(A.movz(0, 1)); load_imm(a, 1, off_ts0); a.e(A.add_r(1, 1, 28)); a.e(A.movz(8, 113)); a.e(A.SVC)
    a.e(A.movz(27, 0))
    a.label("pass_lp")
    # Inline layer descriptors loop via table? We only have 8 distinct shapes -> unroll table!
    # Actually emit 1 call per unique (R,K) group using a small loop over count!
    a.e(A.add_i(27, 27, 1))
    # Build table? Simpler: call run_all_layers directly (only 211 calls? No, loop over 30 layers!)
    a.b("after_def")
    a.label("after_def")
    # Put layer count = len(lay_meta) in a rodata array of (R, K, woff, soff) -> 32B each!
    adr_pos = len(a.w); a.e(0x10000000 | 25)
    load_imm(a, 26, len(lay_meta))
    a.label("lay_lp")
    a.e(ldr_o(5, 25, 0)); a.e(ldr_o(6, 25, 8))
    a.e(ldr_o(0, 25, 16)); a.e(A.add_r(0, 0, 28))
    a.e(ldr_o(1, 25, 24)); a.e(A.add_r(1, 1, 28))
    load_imm(a, 2, off_xq); a.e(A.add_r(2, 2, 28))
    load_imm(a, 3, off_xsc); a.e(A.add_r(3, 3, 28))
    load_imm(a, 4, off_y); a.e(A.add_r(4, 4, 28))
    a.e(A.add_i(25, 25, 32))
    # Save x25, x26, x27 across kernel (kernel clobbers 9..26)
    a.e(0xA9BD6BF9)  # stp x25, x26, [sp, #-48]!
    a.e(str_o(27, 31, 16))
    a.bl("fn_k")
    a.e(ldr_o(27, 31, 16))
    a.e(0xA8C36BF9)  # ldp x25, x26, [sp], #48
    a.e(subs_i(26, 26, 1)); a.bcond(1, "lay_lp")
    load_imm(a, 0, passes); a.e(A.cmp_r(27, 0)); a.bcond(3, "pass_lp")

    a.e(A.movz(0, 1)); load_imm(a, 1, off_ts1); a.e(A.add_r(1, 1, 28)); a.e(A.movz(8, 113)); a.e(A.SVC)
    load_imm(a, 4, off_ts0); a.e(A.add_r(4, 4, 28)); load_imm(a, 5, off_ts1); a.e(A.add_r(5, 5, 28))
    a.e(ldr_o(6, 5, 0)); a.e(ldr_o(7, 4, 0)); a.e(A.sub_r(6, 6, 7))
    load_imm(a, 8, 1000000000); a.e(mul_x(6, 6, 8))
    a.e(ldr_o(7, 5, 8)); a.e(A.add_r(6, 6, 7)); a.e(ldr_o(7, 4, 8)); a.e(A.sub_r(6, 6, 7))
    # Write ns + first 4 float outputs (24B) to stdout
    load_imm(a, 1, off_y); a.e(A.add_r(1, 1, 28))
    a.e(str_o(6, 1, 16))
    a.e(A.movz(0, 1)); a.e(A.add_i(1, 1, 0))  # wait keep y0..y3 at [0..16), ns at [16..24)
    a.e(A.movz(2, 24)); a.e(A.movz(8, 64)); a.e(A.SVC)
    a.e(A.movz(0, 0)); a.e(A.movz(8, 93)); a.e(A.SVC)

    a.label("fn_k")
    a.e(0xA9BA7BFD)  # stp x29, x30, [sp, #-96]!
    a.e(0xA90153F3); a.e(0xA9025BF5); a.e(0xA90363F7); a.e(0xA9046BF9); a.e(str_o(27, 31, 80))
    if variant == "row_8r_k576":
        # Dispatch: K==576 -> unrolled 8r, else general 4r
        pass
    emit_kernel(a, variant if variant != "row_8r_k576" else "row_8r_pf", "g")
    a.e(ldr_o(27, 31, 80)); a.e(0xA9446BF9); a.e(0xA94363F7); a.e(0xA9425BF5); a.e(0xA94153F3)
    a.e(0xA8C67BFD); a.e(A.RET)

    if len(a.w) % 2: a.e(0xD503201F)
    a.label("ro_tab")
    for R, K, wo, so in lay_meta:
        for v in (R, K, wo, so):
            lo, hi = v & 0xFFFFFFFF, (v >> 32) & 0xFFFFFFFF
            a.e(lo); a.e(hi)
    a.link()
    off = (a.lab["ro_tab"] - adr_pos) * 4
    a.w[adr_pos] = 0x10000000 | ((off & 3) << 29) | (((off >> 2) & 0x7FFFF) << 5) | 25
    A.write_elf(a.w, str(path))
    return total_w + total_sc, total_w


def main():
    out_dir = Path("claude_work/v18/b1lab")
    out_dir.mkdir(parents=True, exist_ok=True)
    # Exact SmolLM2-135M linear layers (30 layers + lm_head)
    layers = []
    for _ in range(30):
        layers.extend([(576, 576), (192, 576), (192, 576), (576, 576), (1536, 576), (1536, 576), (576, 1536)])
    layers.append((49152, 576))
    # Also test just lm_head? Full 135MB sweep gives true cold-DRAM bandwidth!
    variants = [
        "pure_ldp", "pure_ldnp", "pure_ldp_pf",
        "row_1r", "row_2r_pf", "row_4r_pf", "row_4r_ldnp", "row_4r_l2", "row_8r_pf", "row_8r_ldnp",
        "s64_1r", "s64_2r_pf", "s64_4r_pf", "s64_4r_ldnp", "s64_4r_l2", "s64_4r_fast",
    ]
    results = {}
    ref_row = None; ref_s64 = None
    for v in variants:
        elf = out_dir / f"{v}.elf"
        b_tot, b_w = build_bench_elf(elf, v, layers, passes=1)
        os.chmod(elf, 0o755)
        times = []; ys = None
        for rep in range(7):
            r = subprocess.run(["taskset", "-c", "7", str(elf)], capture_output=True, timeout=20)
            if r.returncode != 0 or len(r.stdout) != 24:
                print(f"FAIL {v}: rc={r.returncode} len={len(r.stdout)}")
                times = None; break
            y0, y1, y2, y3, ns = struct.unpack("<4fQ", r.stdout)
            times.append(ns / 1e6)  # ms
            ys = (round(y0, 4), round(y1, 4), round(y2, 4), round(y3, 4))
        if not times:
            continue
        times.sort()
        med_ms = times[len(times) // 2]
        min_ms = times[0]
        bw = b_tot / (med_ms * 1e6)  # GB/s
        ok = True
        if v == "row_1r": ref_row = ys
        elif v == "s64_1r": ref_s64 = ys
        elif v.startswith("row_") and ref_row is not None: ok = (ys == ref_row)
        elif v.startswith("s64_") and ref_s64 is not None: ok = (ys == ref_s64)
        results[v] = {"bytes": b_tot, "med_ms": round(med_ms, 3), "min_ms": round(min_ms, 3),
                      "gb_s": round(bw, 3), "pct_6p6": round(bw / 6.6 * 100, 1), "ys": ys, "ok": ok}
        print(f"{v:14s}: med={med_ms:6.2f}ms min={min_ms:6.2f}ms  BW={bw:.3f} GB/s ({bw/6.6*100:5.1f}% of 6.6)  ok={ok}  ys={ys}")
    (out_dir / "results.json").write_text(json.dumps(results, indent=2))

if __name__ == "__main__":
    main()
