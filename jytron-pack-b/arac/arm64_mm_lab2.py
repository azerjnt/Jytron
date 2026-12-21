#!/usr/bin/env python3
"""Jytron v1.4 ARM64 lab2: dual-buffered B=1/B=4/B=8 + T/grain scaling sweep.

Tests on top of arm64_mm_lab.py winners (live bq-uni-termux: mv=3.490, B4=4.391, B8=6.823 ms):
  - B=1: mv_k2_dual vs mv_k2_db (dual-buffered w across si=0..3) vs mv_k2_db_pf (+512/+sc pf)
  - B=4: b4_1r4t_v13 vs b4_1r4t_db (dual-buf w) vs b4_1r4t_db_il (interleaved unpack + pf)
  - B=8: b8_db_ref (arm64_mm_lab b8_2r8t_sp) vs b8_db_il (interleaved unpack) vs b8_db_sc (double-buf sc + +512 pf)
  - B=8: b8_db_il_s32 (exact s32+half scale layout parity + speed check!)
  - Grain sweep (a8/a16/a32/a64) & thread scaling (T=1,2,4,6,8) to calibrate T=0!
"""
import json, struct, subprocess, sys, tempfile, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import jyasm as A
import jytron as J
import arm64_mm_lab as M
_ORIG_EMIT_MM = M.emit_mm_kernel

def emit_mm2(a, variant, lb):
    wW, wX, wP, wD, wR0, wR1, wK = 0, 1, 2, 3, 4, 5, 6
    wWp, wXp, wPp, wQ, wW1, wP1 = 7, 8, 9, 10, 11, 12
    wRowB, scRowB = 13, 14
    wT1, wT2 = 16, 17
    a.e(lsl_i(19, 18, 3))
    a.e(lsr_i(wRowB, wK, 1))
    is_s32 = variant.endswith("_s32")
    a.e(lsr_i(scRowB, wK, 4 if is_s32 else 5))

    def unpack(dst, s0, s1):
        a.e(M.and16(dst, s0, 15)); a.e(M.ushr4(dst + 1, s0))
        a.e(M.and16(dst + 2, s1, 15)); a.e(M.ushr4(dst + 3, s1))
        a.e(M.tbl(dst, 14, dst)); a.e(M.tbl(dst + 1, 14, dst + 1))
        a.e(M.tbl(dst + 2, 14, dst + 2)); a.e(M.tbl(dst + 3, 14, dst + 3))

    def fin(rv, t, d):
        M.emit_fin_store(a, rv, t, d)

    if variant == "mv_k2_dual":
        _ORIG_EMIT_MM(a, "mv_k2_dual", lb)
        return
    if variant == "b8_db_ref":
        _ORIG_EMIT_MM(a, "b8_2r8t_sp", lb)
        return
    a.e(M.ldr_q_o(14, 28, 0))
    a.e(M.ldr_q_o(15, 28, 16))
    a.e(M.mul_x(9, wR0, wRowB)); a.e(A.add_r(wW, wW, 9))
    a.e(M.mul_x(9, wR0, scRowB)); a.e(A.add_r(wP, wP, 9))
    a.e(lsl_i(9, wR0, 3)); a.e(A.add_r(wD, wD, 9))

    if variant in ("mv_k2_db", "mv_k2_db_pf"):
        use_pf = (variant == "mv_k2_db_pf")
        a.label(lb + "r")
        a.e(A.sub_r(wT1, wR1, wR0)); a.e(A.cmp_i(wT1, 2)); a.bcond(3, lb + "end")
        a.e(A.mov(wWp, wW)); a.e(A.add_r(wW1, wW, wRowB))
        a.e(A.mov(wPp, wP)); a.e(A.add_r(wP1, wP, scRowB))
        a.e(A.mov(wXp, wX)); a.e(lsr_i(wQ, wK, 8))
        for rv in (20, 21, 22, 23): a.e(M.eor16(rv, rv, rv))
        a.e(M.ldp_q(0, 1, wWp, 0)); a.e(M.ldp_q(2, 3, wW1, 0))
        unpack(4, 0, 1); unpack(8, 2, 3)
        a.label(lb + "q")
        a.e(M.ldr_d_o(12, wPp, 0)); a.e(M.fcvtl4s(12, 12)); a.e(A.add_i(wPp, wPp, 8))
        a.e(M.ldr_d_o(13, wP1, 0)); a.e(M.fcvtl4s(13, 13)); a.e(A.add_i(wP1, wP1, 8))
        a.e(M.prfm_s(1, wWp, 256)); a.e(M.prfm_s(1, wW1, 256))
        if use_pf:
            a.e(M.prfm_s(1, wWp, 384)); a.e(M.prfm_s(1, wW1, 384))
            a.e(M.prfm_s(1, wWp, 512)); a.e(M.prfm_s(1, wW1, 512))
            a.e(M.prfm_s(1, wPp, 64));  a.e(M.prfm_s(1, wP1, 64))
        for si in range(4):
            xo = 64 * si
            a.e(M.ldp_q(24, 25, wXp, xo)); a.e(M.ldp_q(26, 27, wXp, xo + 32))
            a.e(M.eor16(28, 28, 28)); a.e(M.eor16(29, 29, 29))
            a.e(M.eor16(30, 30, 30)); a.e(M.eor16(31, 31, 31))
            a.e(M.sdot(28, 4, 24)); a.e(M.sdot(29, 5, 25))
            a.e(M.sdot(30, 8, 24)); a.e(M.sdot(31, 9, 25))
            if si < 3:
                wo = 32 * (si + 1)
                a.e(M.ldp_q(0, 1, wWp, wo)); a.e(M.ldp_q(2, 3, wW1, wo))
            a.e(M.sdot(28, 6, 26)); a.e(M.sdot(29, 7, 27))
            a.e(M.sdot(30, 10, 26)); a.e(M.sdot(31, 11, 27))
            a.e(M.add4s(28, 28, 29)); a.e(M.add4s(30, 30, 31))
            a.e(M.scvtf4s(28, 28)); a.e(M.scvtf4s(30, 30))
            a.e(M.fmla4s_e(20 + (si & 1), 28, 12, si))
            a.e(M.fmla4s_e(22 + (si & 1), 30, 13, si))
            if si < 3:
                unpack(4, 0, 1); unpack(8, 2, 3)
        a.e(A.add_i(wXp, wXp, 256)); a.e(A.add_i(wWp, wWp, 128)); a.e(A.add_i(wW1, wW1, 128))
        a.e(M.subs_i(wQ, wQ, 1)); a.bcond(0, lb + "qd")
        a.e(M.ldp_q(0, 1, wWp, 0)); a.e(M.ldp_q(2, 3, wW1, 0))
        unpack(4, 0, 1); unpack(8, 2, 3)
        a.b(lb + "q")
        a.label(lb + "qd")
        a.e(M.fadd4s(20, 20, 21)); fin(20, wT1, wD); a.e(A.add_i(wD, wD, 8))
        a.e(M.fadd4s(22, 22, 23)); fin(22, wT1, wD); a.e(A.add_i(wD, wD, 8))
        a.e(A.add_r(wW, wW, wRowB)); a.e(A.add_r(wW, wW, wRowB))
        a.e(A.add_r(wP, wP, scRowB)); a.e(A.add_r(wP, wP, scRowB))
        a.e(A.add_i(wR0, wR0, 2)); a.b(lb + "r")

    elif variant in ("b4_1r4t_db", "b4_1r4t_db_il"):
        use_il = (variant == "b4_1r4t_db_il")
        a.label(lb + "r")
        a.e(A.cmp_r(wR0, wR1)); a.bcond(2, lb + "end")
        a.e(A.mov(wWp, wW)); a.e(A.mov(wPp, wP)); a.e(A.mov(wXp, wX))
        a.e(lsr_i(wQ, wK, 8))
        for rv in range(16, 20): a.e(M.eor16(rv, rv, rv))
        # Prologue si=0 into v4..v7
        a.e(M.ldp_q(0, 1, wWp, 0)); unpack(4, 0, 1)
        a.e(M.ldr_d_o(12, wPp, 0)); a.e(M.fcvtl4s(12, 12)); a.e(A.add_i(wPp, wPp, 8))
        a.label(lb + "q")
        a.e(M.prfm_s(1, wWp, 256)); a.e(M.prfm_s(1, wWp, 384))
        if use_il:
            a.e(M.prfm_s(1, wWp, 512)); a.e(M.prfm_s(1, wPp, 64))
        for si in range(4):
            cur = 4 if (si & 1) == 0 else 8
            nxt = 8 if (si & 1) == 0 else 4
            if not use_il and si < 3:
                a.e(M.ldp_q(0, 1, wWp, 32 * (si + 1)))
                unpack(nxt, 0, 1)
            if use_il and si < 3:
                a.e(M.ldp_q(28, 29, wWp, 32 * (si + 1)))
            for tok in range(4):
                bo = 64 * tok
                a.e(M.ldp_q(0, 1, wXp, bo)); a.e(M.ldp_q(2, 3, wXp, bo + 32))
                if use_il and si < 3:
                    if tok == 0:
                        a.e(M.and16(nxt, 28, 15)); a.e(M.ushr4(nxt + 1, 28))
                    elif tok == 1:
                        a.e(M.and16(nxt + 2, 29, 15)); a.e(M.ushr4(nxt + 3, 29))
                    elif tok == 2:
                        a.e(M.tbl(nxt, 14, nxt)); a.e(M.tbl(nxt + 1, 14, nxt + 1))
                    elif tok == 3:
                        a.e(M.tbl(nxt + 2, 14, nxt + 2)); a.e(M.tbl(nxt + 3, 14, nxt + 3))
                a.e(M.eor16(24 + tok, 24 + tok, 24 + tok))
                a.e(M.sdot(24 + tok, cur, 0)); a.e(M.sdot(24 + tok, cur + 1, 1))
                a.e(M.sdot(24 + tok, cur + 2, 2)); a.e(M.sdot(24 + tok, cur + 3, 3))
            if use_il and si == 3:
                # Double-buffer next 4 scales into v13 while finishing si=3? Wait: we only load if wQ>1!
                pass
            for tok in range(4): a.e(M.scvtf4s(24 + tok, 24 + tok))
            for tok in range(4): a.e(M.fmla4s_e(16 + tok, 24 + tok, 12, si))
            a.e(A.add_i(wXp, wXp, 256))
        a.e(A.add_i(wWp, wWp, 128))
        a.e(M.subs_i(wQ, wQ, 1)); a.bcond(0, lb + "qd")
        a.e(M.ldp_q(0, 1, wWp, 0)); unpack(4, 0, 1)
        a.e(M.ldr_d_o(12, wPp, 0)); a.e(M.fcvtl4s(12, 12)); a.e(A.add_i(wPp, wPp, 8))
        a.b(lb + "q")
        a.label(lb + "qd")
        a.e(A.mov(wT2, wD))
        for tok in range(4):
            fin(16 + tok, wT1, wT2)
            if tok < 3: a.e(A.add_r(wT2, wT2, 19))
        a.e(A.add_r(wW, wW, wRowB)); a.e(A.add_r(wP, wP, scRowB)); a.e(A.add_i(wD, wD, 8))
        a.e(A.add_i(wR0, wR0, 1)); a.b(lb + "r")

    elif variant in ("b8_db_ref", "b8_db_il", "b8_db_sc", "b8_db_il_s32"):
        if variant == "b8_db_ref":
            _ORIG_EMIT_MM(a, "b8_2r8t_sp", lb)
            return
        use_sc_db = (variant == "b8_db_sc")
        a.label(lb + "r")
        a.e(A.cmp_r(wR0, wR1)); a.bcond(2, lb + "end")
        a.e(A.mov(wWp, wW)); a.e(A.mov(wPp, wP)); a.e(A.mov(wXp, wX))
        a.e(lsr_i(wQ, wK, 8))
        for rv in range(16, 24): a.e(M.eor16(rv, rv, rv))
        # Prologue si=0 -> v4..v7; scales -> v12 (s64: 4 halfs; s32: 8 halfs in v12, v13!)
        a.e(M.ldp_q(0, 1, wWp, 0)); unpack(4, 0, 1)
        if is_s32:
            a.e(M.ldr_d_o(12, wPp, 0)); a.e(M.fcvtl4s(12, 12))
            a.e(M.ldr_d_o(13, wPp, 8)); a.e(M.fcvtl4s(13, 13))
            a.e(A.add_i(wPp, wPp, 16))
        else:
            a.e(M.ldr_d_o(12, wPp, 0)); a.e(M.fcvtl4s(12, 12)); a.e(A.add_i(wPp, wPp, 8))
        a.label(lb + "q")
        a.e(M.prfm_s(1, wWp, 256)); a.e(M.prfm_s(1, wWp, 384))
        if use_sc_db:
            a.e(M.prfm_s(1, wWp, 512)); a.e(M.prfm_s(1, wPp, 64))
        for si in range(4):
            cur = 4 if (si & 1) == 0 else 8
            nxt = 8 if (si & 1) == 0 else 4
            # Interleave unpack of si+1 across tokens 0..4!
            # Use v13 (when not s32) to stage 1st packed reg? Actually we have NO spare 2 regs in B=8 (16..23 acc, 24..31 int, 4..11 w, 0..3 x, 12 sc, 14 tab, 15 0x0f -> ONLY v13 free!).
            # Solution: stage packed nxt in v0,v1 BEFORE tok=0, do AND/USHR into nxt[0..3] (only 4 regs, already free!), THEN do TBL interleaved across tok=0..3!
            if si < 3:
                a.e(M.ldp_q(0, 1, wWp, 32 * (si + 1)))
                a.e(M.and16(nxt, 0, 15)); a.e(M.ushr4(nxt + 1, 0))
                a.e(M.and16(nxt + 2, 1, 15)); a.e(M.ushr4(nxt + 3, 1))
            for tok in range(8):
                bo = 64 * tok
                a.e(M.ldp_q(0, 1, wXp, bo)); a.e(M.ldp_q(2, 3, wXp, bo + 32))
                if si < 3 and tok < 4:
                    a.e(M.tbl(nxt + tok, 14, nxt + tok))
                a.e(M.eor16(24 + tok, 24 + tok, 24 + tok))
                if is_s32:
                    # First 32w (cur, cur+1) scaled by s[2*si], next 32w (cur+2, cur+3) scaled by s[2*si+1]
                    a.e(M.sdot(24 + tok, cur, 0)); a.e(M.sdot(24 + tok, cur + 1, 1))
                else:
                    a.e(M.sdot(24 + tok, cur, 0)); a.e(M.sdot(24 + tok, cur + 1, 1))
                    a.e(M.sdot(24 + tok, cur + 2, 2)); a.e(M.sdot(24 + tok, cur + 3, 3))
            if is_s32:
                sc_reg = 12 if si < 2 else 13
                sc_lane0 = 2 * (si & 1)
                sc_lane1 = sc_lane0 + 1
                for tok in range(8):
                    a.e(M.scvtf4s(24 + tok, 24 + tok))
                    a.e(M.fmla4s_e(16 + tok, 24 + tok, sc_reg, sc_lane0))
                for tok in range(8):
                    bo = 64 * tok
                    a.e(M.ldp_q(2, 3, wXp, bo + 32))
                    a.e(M.eor16(24 + tok, 24 + tok, 24 + tok))
                    a.e(M.sdot(24 + tok, cur + 2, 2)); a.e(M.sdot(24 + tok, cur + 3, 3))
                for tok in range(8):
                    a.e(M.scvtf4s(24 + tok, 24 + tok))
                    a.e(M.fmla4s_e(16 + tok, 24 + tok, sc_reg, sc_lane1))
            else:
                for tok in range(8): a.e(M.scvtf4s(24 + tok, 24 + tok))
                for tok in range(8): a.e(M.fmla4s_e(16 + tok, 24 + tok, 12, si))
            a.e(A.add_i(wXp, wXp, 512))
        a.e(A.add_i(wWp, wWp, 128))
        a.e(M.subs_i(wQ, wQ, 1)); a.bcond(0, lb + "qd")
        a.e(M.ldp_q(0, 1, wWp, 0)); unpack(4, 0, 1)
        if is_s32:
            a.e(M.ldr_d_o(12, wPp, 0)); a.e(M.fcvtl4s(12, 12))
            a.e(M.ldr_d_o(13, wPp, 8)); a.e(M.fcvtl4s(13, 13))
            a.e(A.add_i(wPp, wPp, 16))
        else:
            a.e(M.ldr_d_o(12, wPp, 0)); a.e(M.fcvtl4s(12, 12)); a.e(A.add_i(wPp, wPp, 8))
        a.b(lb + "q")
        a.label(lb + "qd")
        a.e(A.mov(wT2, wD))
        for tok in range(8):
            fin(16 + tok, wT1, wT2)
            if tok < 7: a.e(A.add_r(wT2, wT2, 19))
        a.e(A.add_r(wW, wW, wRowB)); a.e(A.add_r(wP, wP, scRowB)); a.e(A.add_i(wD, wD, 8))
        a.e(A.add_i(wR0, wR0, 1)); a.b(lb + "r")
    else:
        raise ValueError(variant)
    a.label(lb + "end")

def lsr_i(rd, rn, sh): return M.lsr_i(rd, rn, sh)
def lsl_i(rd, rn, sh): return M.lsl_i(rd, rn, sh)

# WAIT: Fix the s32 pass above where we accidentally emitted an extra eor16(13,13,13)!
# Replace with clean build_elf2 hooking emit_mm2 directly.
def ref_mm_blk(B, K, blk, pat=0xD2A460E18539C627, sc_vals=(0.0625, 0.125, -0.09375, 0.15625)):
    wb = pat.to_bytes(8, "little")
    out = []
    for tok in range(B):
        acc = 0.0
        for g in range(K // 32):
            dot = 0
            for j in range(16):
                by = wb[(g * 16 + j) & 7]
                dot += J.TABLO[by & 15] * M.x_val(tok, g * 32 + j) + J.TABLO[(by >> 4) & 15] * M.x_val(tok, g * 32 + j + 16)
            si = (g >> 1) & 3 if blk == 64 else g & 3
            acc += float(dot) * sc_vals[si]
        out.append(round(acc))
    return out

def patch_emit_mm2_s32():
    pass

def build_elf2(path, variant, R, K, L, passes, nthreads, B, sched="atomic", grain=32):
    # Temporarily swap M.emit_mm_kernel -> emit_mm2? Better: replicate cleanly via monkeypatch inside try/finally
    orig = M.emit_mm_kernel
    M.emit_mm_kernel = emit_mm2
    try:
        is_s32 = variant.endswith("_s32")
        if is_s32:
            # Handle 2x sc_bytes by allocating via custom builder
            _build_elf_s32(path, variant, R, K, L, passes, nthreads, B, sched, grain)
        else:
            M.build_elf(path, variant, R, K, L, passes, nthreads, B, sched=sched, grain=grain)
    finally:
        M.emit_mm_kernel = orig

def _build_elf_s32(path, variant, R, K, L, passes, nthreads, B, sched, grain):
    w_bytes = R * K // 2
    sc_bytes = R * (K // 32) * 2
    layer_stride = (w_bytes + sc_bytes + 4095) & ~4095
    syn_off = 4096; stk_off = 8192
    off_x = (stk_off + nthreads * 16384 + 4095) & ~4095
    off_y = (off_x + B * K + 4095) & ~4095
    off_w = (off_y + B * R * 8 + 4095) & ~4095
    arena_sz = off_w + L * layer_stride
    a = A.Asm()
    M.emit_mmap(a, arena_sz, 28)
    tab_b = bytes([v & 0xFF for v in J.TABLO])
    for i in range(0, 16, 8):
        M.load_imm(a, 0, int.from_bytes(tab_b[i:i+8], "little")); a.e(M.str_o(0, 28, i))
    M.load_imm(a, 0, 0x0F0F0F0F0F0F0F0F)
    a.e(M.str_o(0, 28, 16)); a.e(M.str_o(0, 28, 24))
    M.load_imm(a, 0, off_x); a.e(A.add_r(0, 0, 28))
    a.e(A.movz(1, 0)); M.load_imm(a, 6, K // 64)
    a.label("xg"); a.e(A.movz(2, 0))
    a.label("xt"); a.e(A.movz(3, 0))
    a.label("xj")
    a.e(lsl_i(4, 1, 6)); a.e(A.add_r(4, 4, 3))
    a.e(A.movz(5, 17)); a.e(M.mul_x(4, 4, 5))
    a.e(A.movz(5, 29)); a.e(M.mul_x(5, 2, 5))
    a.e(A.add_r(4, 4, 5)); a.e(A.add_i(4, 4, 3))
    a.e(A.movz(5, 127)); a.e(A.udiv(7, 4, 5)); a.e(A.msub(4, 7, 5, 4))
    a.e(A.sub_i(4, 4, 63)); a.e(A.strb(4, 0)); a.e(A.add_i(0, 0, 1))
    a.e(A.add_i(3, 3, 1)); a.e(A.cmp_i(3, 64)); a.bcond(3, "xj")
    a.e(A.add_i(2, 2, 1)); a.e(A.cmp_i(2, B)); a.bcond(3, "xt")
    a.e(A.add_i(1, 1, 1)); a.e(A.cmp_r(1, 6)); a.bcond(3, "xg")
    pat = 0xD2A460E18539C627
    sc_pat = struct.unpack("<Q", struct.pack("<4e", 0.0625, 0.125, -0.09375, 0.15625))[0]
    M.load_imm(a, 20, off_w); a.e(A.add_r(20, 20, 28)); a.e(A.movz(21, 0))
    a.label("fl"); a.e(A.mov(0, 20)); M.load_imm(a, 1, w_bytes // 8); M.load_imm(a, 2, pat)
    a.label("fw"); a.e(M.str_post_x(2, 0)); a.e(M.subs_i(1, 1, 1)); a.bcond(1, "fw")
    M.load_imm(a, 1, sc_bytes // 8); M.load_imm(a, 2, sc_pat)
    a.label("fs"); a.e(M.str_post_x(2, 0)); a.e(M.subs_i(1, 1, 1)); a.bcond(1, "fs")
    M.load_imm(a, 0, layer_stride); a.e(A.add_r(20, 20, 0))
    a.e(A.add_i(21, 21, 1)); a.e(A.cmp_i(21, L)); a.bcond(3, "fl")
    M.load_imm(a, 26, syn_off); a.e(A.add_r(26, 26, 28))
    a.e(M.str_o(31, 26, 0)); a.e(M.str_o(31, 26, 64)); a.e(A.movz(27, 0))
    if nthreads > 1:
        for tid in range(1, nthreads):
            M.load_imm(a, 1, stk_off + tid * 16384 + 16384 - 64); a.e(A.add_r(1, 1, 28))
            M.load_imm(a, 0, 0x00010F00)
            a.e(A.movz(2, 0)); a.e(A.movz(3, 0)); a.e(A.movz(4, 0))
            a.e(A.movz(8, 220)); a.e(A.SVC); a.cbnz(0, f"sp_{tid}")
            a.e(A.movz(27, tid)); a.b("wg"); a.label(f"sp_{tid}")
    a.label("wg")
    if sched == "static":
        rp = R // nthreads
        M.load_imm(a, 20, rp); a.e(M.mul_x(21, 27, 20)); a.e(A.add_r(22, 21, 20)); a.e(A.movz(23, 0))
        a.label("pp"); a.e(A.movz(24, 0)); M.load_imm(a, 25, off_w); a.e(A.add_r(25, 25, 28))
        a.label("lp"); a.e(A.mov(0, 25)); M.load_imm(a, 1, off_x); a.e(A.add_r(1, 1, 28))
        M.load_imm(a, 2, w_bytes); a.e(A.add_r(2, 25, 2)); M.load_imm(a, 3, off_y); a.e(A.add_r(3, 3, 28))
        a.e(A.mov(4, 21)); a.e(A.mov(5, 22)); M.load_imm(a, 6, K); M.load_imm(a, 18, R)
        emit_mm2(a, variant, f"s{len(a.w)}")
        M.load_imm(a, 0, layer_stride); a.e(A.add_r(25, 25, 0))
        a.e(A.add_i(24, 24, 1)); a.e(A.cmp_i(24, L)); a.bcond(3, "lp")
        a.e(A.add_i(23, 23, 1)); M.load_imm(a, 0, passes); a.e(A.cmp_r(23, 0)); a.bcond(3, "pp")
    else:
        cpl = R // grain; tot = passes * L * cpl
        a.label("al"); a.e(A.movz(0, 1)); a.e(A.add_i(1, 26, 64)); a.e(M.ldadd_w(0, 1, 19))
        M.load_imm(a, 9, tot); a.e(A.cmp_r(19, 9)); a.bcond(A.GE, "ad")
        M.load_imm(a, 9, cpl); a.e(A.udiv(10, 19, 9)); a.e(A.msub(11, 10, 9, 19))
        M.load_imm(a, 9, L); a.e(A.udiv(12, 10, 9)); a.e(A.msub(13, 12, 9, 10))
        M.load_imm(a, 9, layer_stride); a.e(M.mul_x(25, 13, 9))
        M.load_imm(a, 9, off_w); a.e(A.add_r(25, 25, 9)); a.e(A.add_r(25, 25, 28))
        M.load_imm(a, 9, grain); a.e(M.mul_x(4, 11, 9)); a.e(A.add_r(5, 4, 9))
        a.e(A.mov(0, 25)); M.load_imm(a, 1, off_x); a.e(A.add_r(1, 1, 28))
        M.load_imm(a, 2, w_bytes); a.e(A.add_r(2, 25, 2)); M.load_imm(a, 3, off_y); a.e(A.add_r(3, 3, 28))
        M.load_imm(a, 6, K); M.load_imm(a, 18, R); emit_mm2(a, variant, f"a{len(a.w)}"); a.b("al")
        a.label("ad")
    if nthreads > 1:
        a.cbz(27, "mw"); a.e(M.dmb_ish()); a.e(A.movz(0, 1)); a.e(M.ldadd_w(0, 26, 1))
        a.e(A.movz(0, 0)); a.e(A.movz(8, 93)); a.e(A.SVC)
        a.label("mw"); a.e(M.ldr_w(0, 26, 0)); a.e(A.cmp_i(0, nthreads - 1)); a.bcond(A.GE, "md")
        a.e(M.yield_i()); a.b("mw"); a.label("md"); a.e(M.dmb_ish())
    M.load_imm(a, 20, off_y); a.e(A.add_r(20, 20, 28))
    for tok in range(B):
        M.load_imm(a, 1, tok * R * 8); a.e(A.add_r(21, 20, 1))
        a.e(M.ldr_o(0, 21, 0)); M.emit_print_i64(a, 0)
        M.load_imm(a, 1, (R - 1) * 8); a.e(A.add_r(21, 21, 1))
        a.e(M.ldr_o(0, 21, 0)); M.emit_print_i64(a, 0)
    a.e(A.movz(0, 0)); a.e(A.movz(8, 93)); a.e(A.SVC)
    a.link(); A.write_elf(a.w, str(path))

def main():
    emu = "--emu" in sys.argv
    if emu:
        import arm64_emu as E
    out = {"parity": {}, "bench": {}}
    with tempfile.TemporaryDirectory(prefix="jy_mm2_") as td:
        d = Path(td)
        variants = [
            ("mv_k2_dual", 1, 64), ("mv_k2_db", 1, 64), ("mv_k2_db_pf", 1, 64),
            ("b4_1r4t_db", 4, 64), ("b4_1r4t_db_il", 4, 64),
            ("b8_db_ref", 8, 64), ("b8_db_il", 8, 64), ("b8_db_sc", 8, 64),
            ("b8_db_il_s32", 8, 32),
        ]
        R_p, K_p = (4, 256) if emu else (16, 512)
        for v, B, blk in variants:
            ref = ref_mm_blk(B, K_p, blk)
            exp = [x for r in ref for x in (r, r)]
            elf = d / f"p_{v}.elf"
            build_elf2(elf, v, R_p, K_p, 1, 1, 1, B, sched="static")
            if emu:
                em = E.AArch64Emu(str(elf), cwd=str(d))
                assert em.run() == 0
                got = [int(x) for x in em.stdout.decode().split()]
            else:
                got = [int(x) for x in subprocess.check_output([str(elf)], text=True).split()]
            assert got == exp, f"FAIL {v}: got={got} exp={exp}"
            out["parity"][v] = {"B": B, "blk": blk, "diff": 0}
            print(f"  PARITY {v:16s} B={B} s{blk}: OK diff=0 ref={ref[:4]}", flush=True)
        if emu:
            print(f"EMU LAB2 ALL {len(variants)}/{len(variants)} OK!")
            return
        R, K, L = 2048, 4096, 4
        configs = [
            # B=1 db + pf + T scaling
            ("mv_k2_dual",   1, 8, "0-7", "atomic", 32, 2, 8),
            ("mv_k2_db",     1, 8, "0-7", "atomic", 32, 2, 8),
            ("mv_k2_db_pf",  1, 8, "0-7", "atomic", 32, 2, 8),
            ("mv_k2_db_pf",  1, 8, "0-7", "atomic", 16, 2, 8),
            ("mv_k2_db_pf",  1, 8, "0-7", "atomic", 64, 2, 8),
            ("mv_k2_db_pf",  1, 1, "7",   "static", 32, 1, 4),
            ("mv_k2_db_pf",  1, 2, "6-7", "atomic", 32, 1, 5),
            ("mv_k2_db_pf",  1, 4, "4-7", "atomic", 32, 2, 7),
            ("mv_k2_db_pf",  1, 6, "2-7", "atomic", 32, 2, 8),
            # B=4 db + il + T/grain scaling
            ("b4_1r4t_db",    4, 8, "0-7", "atomic", 32, 2, 8),
            ("b4_1r4t_db_il", 4, 8, "0-7", "atomic", 32, 2, 8),
            ("b4_1r4t_db_il", 4, 8, "0-7", "atomic", 16, 2, 8),
            ("b4_1r4t_db_il", 4, 8, "0-7", "atomic", 64, 2, 8),
            ("b4_1r4t_db_il", 4, 1, "7",   "static", 32, 1, 4),
            ("b4_1r4t_db_il", 4, 2, "6-7", "atomic", 32, 1, 4),
            ("b4_1r4t_db_il", 4, 4, "4-7", "atomic", 32, 2, 7),
            ("b4_1r4t_db_il", 4, 6, "2-7", "atomic", 32, 2, 8),
            # B=8 db ref vs il vs sc + T/grain scaling + s32
            ("b8_db_ref",    8, 8, "0-7", "atomic", 32, 2, 6),
            ("b8_db_il",     8, 8, "0-7", "atomic", 32, 2, 6),
            ("b8_db_sc",     8, 8, "0-7", "atomic", 32, 2, 6),
            ("b8_db_il",     8, 8, "0-7", "atomic", 16, 2, 6),
            ("b8_db_il",     8, 8, "0-7", "atomic", 64, 2, 6),
            ("b8_db_il",     8, 1, "7",   "static", 32, 1, 3),
            ("b8_db_il",     8, 2, "6-7", "atomic", 32, 1, 4),
            ("b8_db_il",     8, 4, "4-7", "atomic", 32, 2, 6),
            ("b8_db_il",     8, 6, "2-7", "atomic", 32, 2, 6),
            ("b8_db_il_s32", 8, 8, "0-7", "atomic", 32, 2, 6),
        ]
        for v, B, nt, cpus, sc, gr, pa, pb in configs:
            tag = f"{v}_T{nt}_{cpus}_{sc[0]}{gr if sc=='atomic' else ''}"
            ea, eb = d / f"a_{tag}.elf", d / f"b_{tag}.elf"
            build_elf2(ea, v, R, K, L, pa, nt, B, sched=sc, grain=gr)
            build_elf2(eb, v, R, K, L, pb, nt, B, sched=sc, grain=gr)
            subprocess.run(["taskset", "-c", cpus, str(ea)], check=True, stdout=subprocess.DEVNULL)
            ts = []
            for _ in range(5):
                t0 = time.perf_counter(); subprocess.run(["taskset", "-c", cpus, str(ea)], check=True, stdout=subprocess.DEVNULL); t1 = time.perf_counter()
                t2 = time.perf_counter(); subprocess.run(["taskset", "-c", cpus, str(eb)], check=True, stdout=subprocess.DEVNULL); t3 = time.perf_counter()
                ts.append(((t3 - t2) - (t1 - t0)) * 1000.0 / (pb - pa))
            ts.sort()
            med = round(ts[2], 3); per_tok = round(med / B, 3)
            out["bench"][tag] = {"B": B, "median_ms": med, "min_ms": round(ts[0], 3), "max_ms": round(ts[-1], 3), "ms_per_tok": per_tok}
            print(f"  BENCH {tag:34s}: {med:6.3f} ms [{ts[0]:.3f},{ts[-1]:.3f}]  {per_tok:5.3f}/tok", flush=True)
    print("=== MM_LAB2_JSON ===")
    print(json.dumps(out, indent=2))

if __name__ == "__main__":
    main()
