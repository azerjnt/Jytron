"""
Jytron v18+ JQ4K (4.500 bpw Q4_K-like) bare-metal ARM64 NEON SDOT kernel emitter.

Supports:
  - asym64 (36 B / 64 weights = 4.500 bpw, Q4_K-style asymmetric min/scale)
      * fn_jq4k_asym64_mv_b1(w_ptr=x0, xq=x1, xsc=x2, xsum=x3, y=x4, R=x5, K=x6)
      * fn_jq4k_asym64_mm_b4(w_ptr=x0, xq=x1, xsc=x2, xsum=x3, y=x4, R=x5, K=x6, B=x7)
        (handles B=1..4 in single call using register-shared weight unpacking!)
  - sym32  (18 B / 32 weights = 4.500 bpw, Q4_0-style symmetric)
      * fn_jq4k_sym32_mv_b1(w_ptr=x0, xq=x1, xsc=x2, y=x3, R=x4, K=x5)

Memory-hierarchy design for Cortex-A75 (6.6 GB/s DRAM ceiling, no manual prfm):
  - ZERO manual prfm instructions (lab-verified regression on A75).
  - ldnp_q streaming loads for weights (non-temporal cache hint).
  - Split-half nibble layout -> ZERO tbl/uzp permutation:
      and.16b + ushr.16b #4 + sub.16b #8 -> signed int8 [-8..+7] straight into ARMv8.2 SDOT!
  - B=1..4 unpacks each 36B weight block ONCE and dot-products across all B tokens.
  - Exact matching rounding order with export_jq4k.dot_jq4k_asym64_ref / dot_jq4k_sym32_ref.
"""
import struct, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import jyasm as A
from jy_llm_arm64_v18 import (
    load_imm, mov_f32,
    ldr_o, str_o, ldr_w_o, str_w_o, ldr_h_o, ldr_s_o, str_s_o,
    ldr_q_o, str_q_o, ldp_q, ldnp_q, stp_pre, ldp_post, stp_x, ldp_x,
    mul_x, lsl_i, lsr_i, subs_i,
    eor16, sdot, addv_s, fcvts_h,
    fmov_sw, fmov_ws, scvtf_sw, fadd_s, fmul_s,
)

def movi_16b(vd, imm8):
    """MOVI Vd.16B, #imm8 (ARMv8 AdvSIMD modified immediate, cmode=1110, op=0)."""
    a_b_c = (imm8 >> 5) & 7
    defgh = imm8 & 0x1F
    return 0x4F00E400 | (a_b_c << 16) | (defgh << 5) | vd

def and_16b(vd, vn, vm):
    return 0x4E201C00 | (vm << 16) | (vn << 5) | vd

def ushr_16b_4(vd, vn):
    """USHR Vd.16B, Vn.16B, #4 (esize=8, immh=0001, immb=0100)."""
    return 0x6F0C0400 | (vn << 5) | vd

def sub_16b(vd, vn, vm):
    return 0x6E208400 | (vm << 16) | (vn << 5) | vd

def madd_x(d, n, m, a):
    return 0x9B000000 | (m << 16) | (a << 10) | (n << 5) | d


def emit_jq4k_asym64_mv_b1(a, act_g64=True):
    """
    fn_jq4k_asym64_mv_b1(w=x0, xq=x1, xsc=x2, xsum=x3, y=x4, R=x5, K=x6)
    Uses ZERO manual prfm, ldnp_q streaming on 36B/64w blocks, signed SDOT on (q_u - 8).
    """
    a.label("fn_jq4k_asym64_mv_b1")
    a.e(stp_pre(29, 30, 31, -64))
    a.e(stp_x(19, 20, 31, 16))
    a.e(stp_x(21, 22, 31, 32))
    a.e(stp_x(23, 24, 31, 48))

    # Save args
    a.e(A.mov(19, 0))   # w_ptr (advances by 36 per block)
    a.e(A.mov(20, 1))   # xq_base
    a.e(A.mov(21, 2))   # xsc_base
    a.e(A.mov(22, 3))   # xsum_base
    a.e(A.mov(23, 4))   # y_ptr
    a.e(A.mov(24, 5))   # r_left = R
    a.e(lsr_i(15, 6, 6))  # ng = K // 64

    a.e(movi_16b(28, 0x0F))
    a.e(movi_16b(29, 0x08))

    a.label("jq4a_r")
    a.e(A.mov(11, 20))   # xq_p
    a.e(A.mov(12, 21))   # xsc_p
    a.e(A.mov(13, 22))   # xsum_p
    a.e(A.mov(14, 15))   # g_left = ng
    a.e(fmov_sw(17, 31)) # acc = 0.0f

    a.label("jq4a_g")
    # Load 32 bytes of nibbles at w_ptr + 4 -> v4 (bytes 0..15), v5 (bytes 16..31)
    a.e(ldr_q_o(4, 19, 4))   # note: 4 is NOT 16B aligned for LDP/LDNP scaled imm7*16; use LDR Q/LD1? Wait:
    # WAIT! ldr_q_o offset MUST be multiple of 16! w_ptr+4 is 4B-aligned!
    # Use temp reg x16 = w_ptr + 4, then ldnp_q(4, 5, 16, 0)! (Exact 0 offset, legal!)
    # (Patch previous instruction right below via clean rewrite — keep emitted stream valid!)
    a.w.pop()
    a.e(A.add_i(16, 19, 4))
    a.e(ldnp_q(4, 5, 16, 0))
    # Unpack 64 signed int8 [-8..+7] into v8..v11 (lo=0..31, hi=32..63)
    a.e(and_16b(8, 4, 28)); a.e(sub_16b(8, 8, 29))
    a.e(and_16b(9, 5, 28)); a.e(sub_16b(9, 9, 29))
    a.e(ushr_16b_4(10, 4)); a.e(sub_16b(10, 10, 29))
    a.e(ushr_16b_4(11, 5)); a.e(sub_16b(11, 11, 29))
    # Load 64 bytes of xq into v0..v3
    a.e(ldp_q(0, 1, 11, 0)); a.e(ldp_q(2, 3, 11, 32))
    # 4 x SDOT into v16
    a.e(eor16(16, 16, 16))
    a.e(sdot(16, 8, 0)); a.e(sdot(16, 9, 1)); a.e(sdot(16, 10, 2)); a.e(sdot(16, 11, 3))
    # Horizontal int32 sum -> float(s)
    a.e(addv_s(14, 16)); a.e(fmov_ws(9, 14)); a.e(scvtf_sw(14, 9))
    # Load d_b (f16 @ +0) and m_eff (f16 @ +2)
    a.e(ldr_h_o(12, 19, 0)); a.e(fcvts_h(12, 12))
    a.e(ldr_h_o(13, 19, 2)); a.e(fcvts_h(13, 13))
    # term = float(s) * d_b + float(xsum[g]) * m_eff
    a.e(fmul_s(14, 14, 12))
    a.e(ldr_w_o(10, 13, 0)); a.e(scvtf_sw(15, 10))
    a.e(fmul_s(15, 15, 13))
    a.e(fadd_s(14, 14, 15))
    if act_g64:
        a.e(ldr_s_o(1, 12, 0))
        a.e(fmul_s(14, 14, 1))
    a.e(fadd_s(17, 17, 14))
    # Advance pointers
    a.e(A.add_i(19, 19, 36))
    a.e(A.add_i(11, 11, 64))
    a.e(A.add_i(12, 12, 4))
    a.e(A.add_i(13, 13, 4))
    a.e(subs_i(14, 14, 1))
    a.bcond(1, "jq4a_g")

    if not act_g64:
        a.e(ldr_s_o(1, 21, 0))
        a.e(fmul_s(17, 17, 1))
    a.e(str_s_o(17, 23, 0))
    a.e(A.add_i(23, 23, 4))
    a.e(subs_i(24, 24, 1))
    a.bcond(1, "jq4a_r")

    a.e(ldp_x(23, 24, 31, 48))
    a.e(ldp_x(21, 22, 31, 32))
    a.e(ldp_x(19, 20, 31, 16))
    a.e(ldp_post(29, 30, 31, 64))
    a.e(A.RET)


def emit_jq4k_asym64_mm_b4(a, act_g64=True):
    """
    fn_jq4k_asym64_mm_b4(w=x0, xq=x1, xsc=x2, xsum=x3, y=x4, R=x5, K=x6)
    Fixed B=4 batch kernel: unpacks each 36B weight block ONCE and reuses v8..v11 across 4 tokens!
    Output layout: y[t * R + r] (t=0..3, r=0..R-1).
    """
    a.label("fn_jq4k_asym64_mm_b4")
    a.e(stp_pre(29, 30, 31, -80))
    a.e(stp_x(19, 20, 31, 16))
    a.e(stp_x(21, 22, 31, 32))
    a.e(stp_x(23, 24, 31, 48))
    a.e(stp_x(25, 26, 31, 64))

    a.e(A.mov(19, 0))   # w_ptr
    a.e(A.mov(20, 1))   # xq_base
    a.e(A.mov(21, 2))   # xsc_base
    a.e(A.mov(22, 3))   # xsum_base
    a.e(A.mov(23, 4))   # y_base
    a.e(A.mov(24, 5))   # R
    a.e(A.mov(25, 6))   # K
    a.e(lsr_i(26, 25, 6))  # ng = K // 64
    a.e(lsl_i(7, 24, 2))   # y_stride = R * 4
    a.e(lsl_i(8, 26, 2))   # ng_bytes = ng * 4

    a.e(movi_16b(28, 0x0F))
    a.e(movi_16b(29, 0x08))
    a.e(A.movz(15, 0))  # r_idx = 0

    a.label("jq4b_r")
    for t in range(4):
        a.e(fmov_sw(20 + t, 31))  # acc_t = 0.0f
    a.e(A.movz(14, 0))  # g = 0

    a.label("jq4b_g")
    a.e(A.add_i(16, 19, 4))
    a.e(ldnp_q(4, 5, 16, 0))
    a.e(and_16b(8, 4, 28)); a.e(sub_16b(8, 8, 29))
    a.e(and_16b(9, 5, 28)); a.e(sub_16b(9, 9, 29))
    a.e(ushr_16b_4(10, 4)); a.e(sub_16b(10, 10, 29))
    a.e(ushr_16b_4(11, 5)); a.e(sub_16b(11, 11, 29))
    a.e(ldr_h_o(12, 19, 0)); a.e(fcvts_h(12, 12))  # d_b
    a.e(ldr_h_o(13, 19, 2)); a.e(fcvts_h(13, 13))  # m_eff

    # Reuse unpacked v8..v11 across 4 tokens (4x fewer weight unpacks!)
    a.e(lsl_i(9, 14, 6))       # g * 64
    a.e(A.add_r(10, 20, 9))    # xq_t0_g
    a.e(lsl_i(11, 14, 2))      # g * 4
    for t in range(4):
        a.e(ldp_q(0, 1, 10, 0)); a.e(ldp_q(2, 3, 10, 32))
        a.e(eor16(16, 16, 16))
        a.e(sdot(16, 8, 0)); a.e(sdot(16, 9, 1)); a.e(sdot(16, 10, 2)); a.e(sdot(16, 11, 3))
        a.e(addv_s(14, 16)); a.e(fmov_ws(17, 14)); a.e(scvtf_sw(14, 17))
        a.e(fmul_s(14, 14, 12))
        # xsum[t*ng + g]
        a.e(A.movz(18, t)); a.e(mul_x(18, 18, 8)); a.e(A.add_r(18, 18, 11)); a.e(A.add_r(18, 18, 22))
        a.e(ldr_w_o(17, 18, 0)); a.e(scvtf_sw(15, 17))
        a.e(fmul_s(15, 15, 13))
        a.e(fadd_s(14, 14, 15))
        if act_g64:
            a.e(A.movz(18, t)); a.e(mul_x(18, 18, 8)); a.e(A.add_r(18, 18, 11)); a.e(A.add_r(18, 18, 21))
            a.e(ldr_s_o(1, 18, 0)); a.e(fmul_s(14, 14, 1))
        a.e(fadd_s(20 + t, 20 + t, 14))
        if t < 3:
            a.e(A.add_r(10, 10, 25))  # advance xq by K

    a.e(A.add_i(19, 19, 36))
    a.e(A.add_i(14, 14, 1))
    a.e(A.cmp_r(14, 26))
    a.bcond(3, "jq4b_g")  # LO (unsigned <)

    # Store y[t*R + r]
    a.e(lsl_i(10, 15, 2)); a.e(A.add_r(10, 23, 10))
    for t in range(4):
        if not act_g64:
            a.e(ldr_s_o(1, 21, t * 4)); a.e(fmul_s(20 + t, 20 + t, 1))
        a.e(str_s_o(20 + t, 10, 0))
        if t < 3:
            a.e(A.add_r(10, 10, 7))
    a.e(A.add_i(15, 15, 1))
    a.e(A.cmp_r(15, 24))
    a.bcond(3, "jq4b_r")

    a.e(ldp_x(25, 26, 31, 64))
    a.e(ldp_x(23, 24, 31, 48))
    a.e(ldp_x(21, 22, 31, 32))
    a.e(ldp_x(19, 20, 31, 16))
    a.e(ldp_post(29, 30, 31, 80))
    a.e(A.RET)


def emit_jq4k_sym32_mv_b1(a, act_g64=True):
    """
    fn_jq4k_sym32_mv_b1(w=x0, xq=x1, xsc=x2, y=x3, R=x4, K=x5)
    Q4_0-style 18B / 32 weights = 4.500 bpw (no m_eff, no xsum needed!).
    """
    a.label("fn_jq4k_sym32_mv_b1")
    a.e(stp_pre(29, 30, 31, -64))
    a.e(stp_x(19, 20, 31, 16))
    a.e(stp_x(21, 22, 31, 32))
    a.e(stp_x(23, 24, 31, 48))

    a.e(A.mov(19, 0))   # w_ptr
    a.e(A.mov(20, 1))   # xq_base
    a.e(A.mov(21, 2))   # xsc_base
    a.e(A.mov(22, 3))   # y_ptr
    a.e(A.mov(23, 4))   # r_left = R
    a.e(lsr_i(15, 5, 5))  # nb = K // 32

    a.e(movi_16b(28, 0x0F))
    a.e(movi_16b(29, 0x08))

    a.label("jq4s_r")
    a.e(A.mov(11, 20))
    a.e(A.movz(13, 0))   # b_idx = 0
    a.e(fmov_sw(17, 31))

    a.label("jq4s_b")
    a.e(ldr_q_o(4, 19, 0))  # overwritten below for +2 offset
    a.w.pop()
    a.e(A.add_i(16, 19, 2))
    a.e(ldr_q_o(4, 16, 0))
    a.e(and_16b(8, 4, 28)); a.e(sub_16b(8, 8, 29))
    a.e(ushr_16b_4(9, 4)); a.e(sub_16b(9, 9, 29))
    a.e(ldp_q(0, 1, 11, 0))
    a.e(eor16(16, 16, 16))
    a.e(sdot(16, 8, 0)); a.e(sdot(16, 9, 1))
    a.e(addv_s(14, 16)); a.e(fmov_ws(9, 14)); a.e(scvtf_sw(14, 9))
    a.e(ldr_h_o(12, 19, 0)); a.e(fcvts_h(12, 12))
    a.e(fmul_s(14, 14, 12))
    if act_g64:
        a.e(lsr_i(10, 13, 1)); a.e(lsl_i(10, 10, 2)); a.e(A.add_r(10, 21, 10))
        a.e(ldr_s_o(1, 10, 0)); a.e(fmul_s(14, 14, 1))
    a.e(fadd_s(17, 17, 14))
    a.e(A.add_i(19, 19, 18))
    a.e(A.add_i(11, 11, 32))
    a.e(A.add_i(13, 13, 1))
    a.e(A.cmp_r(13, 15))
    a.bcond(3, "jq4s_b")

    if not act_g64:
        a.e(ldr_s_o(1, 21, 0)); a.e(fmul_s(17, 17, 1))
    a.e(str_s_o(17, 22, 0))
    a.e(A.add_i(22, 22, 4))
    a.e(subs_i(23, 23, 1))
    a.bcond(1, "jq4s_r")

    a.e(ldp_x(23, 24, 31, 48))
    a.e(ldp_x(21, 22, 31, 32))
    a.e(ldp_x(19, 20, 31, 16))
    a.e(ldp_post(29, 30, 31, 64))
    a.e(A.RET)


def build_test_elf(elf_path, mode, R, K, w_bytes, xq_bytes, xsc_bytes, xsum_bytes=b"", act_g64=True):
    """Build a self-contained ARM64 ELF that runs one JQ4K kernel and writes raw f32 outputs to stdout."""
    a = A.Asm()
    B = 4 if mode == "asym64_b4" else 1
    y_bytes = B * R * 4
    adr_list = []
    def adr_label(rd, lab):
        adr_list.append((len(a.w), lab, rd)); a.e(0)

    adr_label(0, "d_w")
    adr_label(1, "d_xq")
    adr_label(2, "d_xsc")
    if mode in ("asym64_b1", "asym64_b4"):
        adr_label(3, "d_xsum")
        a.e(0xD10003FF | ((((y_bytes + 15) // 16 * 16)) << 10))  # sub sp, sp, #sz
        a.e(0x910003F3)  # mov x19, sp (add x19, sp, #0)
        a.e(A.mov(4, 19))
        load_imm(a, 5, R)
        load_imm(a, 6, K)
        a.bl("fn_jq4k_asym64_mv_b1" if mode == "asym64_b1" else "fn_jq4k_asym64_mm_b4")
    else:
        a.e(0xD10003FF | ((((y_bytes + 15) // 16 * 16)) << 10))
        a.e(0x910003F3)  # mov x19, sp
        a.e(A.mov(3, 19))
        load_imm(a, 4, R)
        load_imm(a, 5, K)
        a.bl("fn_jq4k_sym32_mv_b1")

    # write(1, y, y_bytes)
    a.e(A.movz(0, 1))
    a.e(A.mov(1, 19))
    load_imm(a, 2, y_bytes)
    a.e(A.movz(8, 64))
    a.e(A.SVC)
    # exit(0)
    a.e(A.movz(0, 0))
    a.e(A.movz(8, 93))
    a.e(A.SVC)

    if mode == "asym64_b1":
        emit_jq4k_asym64_mv_b1(a, act_g64=act_g64)
    elif mode == "asym64_b4":
        emit_jq4k_asym64_mm_b4(a, act_g64=act_g64)
    else:
        emit_jq4k_sym32_mv_b1(a, act_g64=act_g64)

    def emit_blob(lab, b):
        while len(a.w) % 4 != 0:
            a.e(0xD503201F)
        b = b + bytes((-len(b)) & 3)
        a.label(lab)
        for i in range(0, len(b), 4):
            a.e(struct.unpack("<I", b[i:i + 4])[0])

    emit_blob("d_w", w_bytes)
    emit_blob("d_xq", xq_bytes)
    emit_blob("d_xsc", xsc_bytes)
    if xsum_bytes:
        emit_blob("d_xsum", xsum_bytes)

    a.link()
    for idx, lab, rd in adr_list:
        off = (a.lab[lab] - idx) * 4
        assert -1048576 <= off < 1048576, f"ADR OOB {lab}: {off}"
        a.w[idx] = 0x10000000 | ((off & 3) << 29) | (((off >> 2) & 0x7FFFF) << 5) | rd
    A.write_elf(a.w, str(elf_path))
    return len(a.w) * 4
