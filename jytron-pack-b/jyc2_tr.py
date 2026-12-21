"""
Jytron v18 native ARM64 NEON SDOT Transformer runtime emitter for jyc2.py.
Zero libc, zero Python runtime — emits raw AArch64 machine code using jyasm.py!
Reuses verified v18 kernels:
  - row_pin16_k576 (zero-prfm ldnp_q streaming, 6.655 GB/s microbench / 5.29 GB/s e2e on A75!)
  - row_nos_u4 (generic K zero-prfm ldnp_q streaming)
  - s64_1r_ldnp_u4 (generic s64 zero-prfm ldnp_q streaming)
  - B=8 prefill register-tiled SDOT
  - 4-wide NEON fn_silu_mul_4s (max_err 1.98e-7) & fn_argmax (s6 fix, exact lower-index tie-breaking)
"""
import struct

def load_imm(a, rd, val):
    v = val & ((1 << 64) - 1)
    first = True
    for sh in (0, 16, 32, 48):
        p = (v >> sh) & 0xFFFF
        if p or (first and sh == 48):
            if first:
                a.e(0xD2800000 | ((sh // 16) << 21) | (p << 5) | rd)
                first = False
            else:
                a.e(0xF2800000 | ((sh // 16) << 21) | (p << 5) | rd)
    if first:
        a.e(0xD2800000 | rd)

def f32_bits(x): return struct.unpack("<I", struct.pack("<f", float(x)))[0]
def movn(d, imm): return 0x92800000 | ((imm & 0xFFFF) << 5) | d
def stp_pre(t, t2, n, off): return 0xA9800000 | (((off >> 3) & 0x7F) << 15) | (t2 << 10) | (n << 5) | t
def ldp_post(t, t2, n, off): return 0xA8C00000 | (((off >> 3) & 0x7F) << 15) | (t2 << 10) | (n << 5) | t
def stp_x(t, t2, n, off): return 0xA9000000 | (((off >> 3) & 0x7F) << 15) | (t2 << 10) | (n << 5) | t
def ldp_x(t, t2, n, off): return 0xA9400000 | (((off >> 3) & 0x7F) << 15) | (t2 << 10) | (n << 5) | t
def str_o(t, n, off): return 0xF9000000 | ((off >> 3) << 10) | (n << 5) | t
def ldr_o(t, n, off): return 0xF9400000 | ((off >> 3) << 10) | (n << 5) | t
def str_w_o(t, n, off): return 0xB9000000 | ((off >> 2) << 10) | (n << 5) | t
def ldr_w_o(t, n, off): return 0xB9400000 | ((off >> 2) << 10) | (n << 5) | t
def ldr_h_o(t, n, off): return 0x7D400000 | ((off >> 1) << 10) | (n << 5) | t
def ldr_d_o(t, n, off): return 0xFD400000 | ((off >> 3) << 10) | (n << 5) | t
def ldr_s_o(t, n, off): return 0xBD400000 | ((off >> 2) << 10) | (n << 5) | t
def str_s_o(t, n, off): return 0xBD000000 | ((off >> 2) << 10) | (n << 5) | t
def ldr_q_o(t, n, off): return 0x3DC00000 | ((off >> 4) << 10) | (n << 5) | t
def str_q_o(t, n, off): return 0x3D800000 | ((off >> 4) << 10) | (n << 5) | t
def ldp_q(t, t2, n, off): return 0xAD400000 | (((off >> 4) & 0x7F) << 15) | (t2 << 10) | (n << 5) | t
def ldnp_q(t, t2, n, off): return 0xAC400000 | (((off >> 4) & 0x7F) << 15) | (t2 << 10) | (n << 5) | t
def ldrsb_o(t, n, off): return 0x39800000 | (off << 10) | (n << 5) | t
def str_b_o(t, n, off): return 0x39000000 | (off << 10) | (n << 5) | t
def mul_x(d, n, m): return 0x9B007C00 | (m << 16) | (n << 5) | d
def udiv_x(d, n, m): return 0x9AC00800 | (m << 16) | (n << 5) | d
def lsr_i(d, n, sh): return 0xD340FC00 | (sh << 16) | (n << 5) | d
def lsl_i(d, n, sh): return 0xD3400000 | (((64 - sh) & 63) << 16) | ((63 - sh) << 10) | (n << 5) | d
def lsl_w_i(d, n, sh): return 0x53000000 | (((32 - sh) & 31) << 16) | ((31 - sh) << 10) | (n << 5) | d
def subs_i(d, n, imm): return 0xF1000000 | ((imm & 0xFFF) << 10) | (n << 5) | d
def and_i3(d, n): return 0x92400400 | (n << 5) | d
def sdot(d, n, m): return 0x4E809400 | (m << 16) | (n << 5) | d
def eor16(d, n, m): return 0x6E201C00 | (m << 16) | (n << 5) | d
def add4s(d, n, m): return 0x4EA08400 | (m << 16) | (n << 5) | d
def fadd4s(d, n, m): return 0x4E20D400 | (m << 16) | (n << 5) | d
def fsub4s(d, n, m): return 0x4EA0D400 | (m << 16) | (n << 5) | d
def fmul4s(d, n, m): return 0x6E20DC00 | (m << 16) | (n << 5) | d
def fdiv4s(d, n, m): return 0x6E20FC00 | (m << 16) | (n << 5) | d
def fneg4s(d, n): return 0x6EA0F800 | (n << 5) | d
def frintn4s(d, n): return 0x4E218800 | (n << 5) | d
def fcvtzs4s(d, n): return 0x4EA1B800 | (n << 5) | d
def shl4s_23(d, n): return 0x4F375400 | (n << 5) | d
def fcmgt4s(d, n, m): return 0x6EA0E400 | (m << 16) | (n << 5) | d
def bsl_16b(d, n, m): return 0x6E601C00 | (m << 16) | (n << 5) | d
def fmla4s(d, n, m): return 0x4E20CC00 | (m << 16) | (n << 5) | d
def fmla4s_e(d, n, m, idx): return 0x4F801000 | ((idx & 1) << 21) | (((idx >> 1) & 1) << 11) | (m << 16) | (n << 5) | d
def fmax4s(d, n, m): return 0x4E20F400 | (m << 16) | (n << 5) | d
def fmin4s(d, n, m): return 0x4EA0F400 | (m << 16) | (n << 5) | d
def fabs4s(d, n): return 0x4EA0F800 | (n << 5) | d
def fmaxv_4s(d, n): return 0x6E30F800 | (n << 5) | d
def scvtf4s(d, n): return 0x4E21D800 | (n << 5) | d
def fcvtns4s(d, n): return 0x4E21A800 | (n << 5) | d
def fcvtl4s(d, n): return 0x0E217800 | (n << 5) | d
def fcvts_h(d, n): return 0x1EE24000 | (n << 5) | d
def dup4s_e0(d, n): return 0x4E040400 | (n << 5) | d
def dup4s_w(d, rn): return 0x4E040C00 | (rn << 5) | d
def umov_w(rd, vn, idx): return 0x0E043C00 | (idx << 19) | (vn << 5) | rd
def fmov_sw(d, n): return 0x1E270000 | (n << 5) | d
def fmov_ws(d, n): return 0x1E260000 | (n << 5) | d
def scvtf_sw(d, n): return 0x1E220000 | (n << 5) | d
def fcvtzs_ws(d, n): return 0x1E380000 | (n << 5) | d
def frintn_s(d, n): return 0x1E244000 | (n << 5) | d
def fsqrt_s(d, n): return 0x1E21C000 | (n << 5) | d
def fadd_s(d, n, m): return 0x1E202800 | (m << 16) | (n << 5) | d
def fsub_s(d, n, m): return 0x1E203800 | (m << 16) | (n << 5) | d
def fmul_s(d, n, m): return 0x1E200800 | (m << 16) | (n << 5) | d
def fdiv_s(d, n, m): return 0x1E201800 | (m << 16) | (n << 5) | d
def fmin_s(d, n, m): return 0x1E205800 | (m << 16) | (n << 5) | d
def fmax_s(d, n, m): return 0x1E204800 | (m << 16) | (n << 5) | d
def mov_s(d, n): return 0x1E204000 | (n << 5) | d
def fcmp_s(n, m): return 0x1E202000 | (m << 16) | (n << 5)
def fcmp0_s(n): return 0x1E202008 | (n << 5)
def faddp4s(d, n, m): return 0x6E20D400 | (m << 16) | (n << 5) | d
def faddps(d, n): return 0x7E30D800 | (n << 5) | d
def addv_s(d, n): return 0x4EB1B800 | (n << 5) | d

def mov_f32(a, sreg, val, scratch=16):
    load_imm(a, scratch, f32_bits(val)); a.e(fmov_sw(sreg, scratch))

def dup4s_const(a, vreg, val, scratch=16):
    load_imm(a, scratch, f32_bits(val)); a.e(dup4s_w(vreg, scratch))

def emit_tr_runtime(a, A, with_sha=False):
    """Emit all Jytron v18 native ARM64 Transformer subroutines (called via a.bl('jtr_*'))."""
    # jtr_read_file_off(path=x0, dst=x1, n=x2, off=x3) -> x0=bytes_read
    a.label("jtr_read_file_off")
    a.e(stp_pre(29, 30, 31, -48)); a.e(stp_x(19, 20, 31, 16)); a.e(str_o(21, 31, 32))
    a.e(A.mov(19, 1)); a.e(A.mov(20, 2)); a.e(A.mov(21, 3))
    a.e(A.mov(1, 0)); a.e(movn(0, 99)); a.e(A.movz(2, 0)); a.e(A.movz(3, 0)); a.e(A.movz(8, 56)); a.e(A.SVC)
    a.e(A.cmp_i(0, 0)); a.bcond(11, "jrf_err")
    a.e(A.mov(29, 0)); a.cbz(21, "jrf_ns")
    a.e(A.mov(0, 29)); a.e(A.mov(1, 21)); a.e(A.movz(2, 0)); a.e(A.movz(8, 62)); a.e(A.SVC)
    a.label("jrf_ns"); a.e(A.movz(21, 0))
    a.label("jrf_lp")
    a.e(A.sub_r(2, 20, 21)); a.cbz(2, "jrf_ok")
    a.e(A.mov(0, 29)); a.e(A.add_r(1, 19, 21)); a.e(A.movz(8, 63)); a.e(A.SVC)
    a.cbz(0, "jrf_ok"); a.e(A.cmp_i(0, 0)); a.bcond(11, "jrf_err")
    a.e(A.add_r(21, 21, 0)); a.b("jrf_lp")
    a.label("jrf_ok")
    a.e(A.mov(0, 29)); a.e(A.movz(8, 57)); a.e(A.SVC); a.e(A.mov(0, 21))
    a.e(ldr_o(21, 31, 32)); a.e(ldp_x(19, 20, 31, 16)); a.e(ldp_post(29, 30, 31, 48)); a.e(A.RET)
    a.label("jrf_err"); a.e(A.movz(0, 21)); a.e(A.movz(8, 93)); a.e(A.SVC)

    # jtr_write_file(path=x0, src=x1, n=x2)
    a.label("jtr_write_file")
    a.e(stp_pre(29, 30, 31, -48)); a.e(stp_x(19, 20, 31, 16)); a.e(str_o(21, 31, 32))
    a.e(A.mov(19, 1)); a.e(A.mov(20, 2))
    a.e(A.mov(1, 0)); a.e(movn(0, 99)); load_imm(a, 2, 577); load_imm(a, 3, 420); a.e(A.movz(8, 56)); a.e(A.SVC)
    a.e(A.cmp_i(0, 0)); a.bcond(11, "jwf_err")
    a.e(A.mov(29, 0)); a.e(A.movz(21, 0))
    a.label("jwf_lp")
    a.e(A.sub_r(2, 20, 21)); a.cbz(2, "jwf_ok")
    a.e(A.mov(0, 29)); a.e(A.add_r(1, 19, 21)); a.e(A.movz(8, 64)); a.e(A.SVC)
    a.e(A.cmp_i(0, 0)); a.bcond(11, "jwf_err")
    a.e(A.add_r(21, 21, 0)); a.b("jwf_lp")
    a.label("jwf_ok")
    a.e(A.mov(0, 29)); a.e(A.movz(8, 57)); a.e(A.SVC)
    a.e(ldr_o(21, 31, 32)); a.e(ldp_x(19, 20, 31, 16)); a.e(ldp_post(29, 30, 31, 48)); a.e(A.RET)
    a.label("jwf_err"); a.e(A.movz(0, 22)); a.e(A.movz(8, 93)); a.e(A.SVC)

    # jtr_clock_ns() -> x0
    a.label("jtr_clock_ns")
    a.e(A.sub_i(31, 31, 16))
    a.e(A.movz(0, 1)); a.e(0x910003E1); a.e(A.movz(8, 113)); a.e(A.SVC)
    a.e(ldr_o(0, 31, 0)); a.e(ldr_o(1, 31, 8))
    load_imm(a, 2, 1000000000); a.e(mul_x(0, 0, 2)); a.e(A.add_r(0, 0, 1))
    a.e(A.add_i(31, 31, 16)); a.e(A.RET)

    # jtr_exp_s(s0) -> s0
    a.label("jtr_exp_s")
    mov_f32(a, 1, -88.0, 16); a.e(fmax_s(0, 0, 1))
    mov_f32(a, 1, 88.0, 16);  a.e(fmin_s(0, 0, 1))
    mov_f32(a, 1, 1.4426950408889634, 16); a.e(fmul_s(2, 0, 1)); a.e(frintn_s(2, 2))
    mov_f32(a, 1, 0.693359375, 16); a.e(fmul_s(3, 2, 1)); a.e(fsub_s(0, 0, 3))
    mov_f32(a, 1, -2.12194440e-4, 16); a.e(fmul_s(3, 2, 1)); a.e(fsub_s(0, 0, 3))
    mov_f32(a, 3, 1.38888889e-3, 16)
    for c in (8.33333333e-3, 4.16666667e-2, 1.66666667e-1, 0.5, 1.0, 1.0):
        mov_f32(a, 4, c, 16); a.e(fmul_s(3, 3, 0)); a.e(fadd_s(3, 3, 4))
    a.e(fcvtzs_ws(16, 2)); a.e(A.add_i(16, 16, 127))
    a.e(lsl_w_i(16, 16, 23)); a.e(fmov_sw(5, 16)); a.e(fmul_s(0, 3, 5))
    a.e(A.RET)

    # jtr_embed(w_q=x0, w_s=x1, out=x2, tok_id=x3, d=x4, mod=x5)  mod=0 s64, mod=1 row
    a.label("jtr_embed")
    a.e(mul_x(6, 3, 4)); a.e(A.add_r(0, 0, 6))
    a.cbz(5, "jem_s64")
    a.e(lsl_i(6, 3, 1)); a.e(A.add_r(1, 1, 6)); a.e(ldr_h_o(7, 1, 0)); a.e(fcvts_h(7, 7))
    a.label("jem_rl")
    a.e(ldrsb_o(6, 0, 0)); a.e(scvtf_sw(0, 6)); a.e(fmul_s(0, 0, 7)); a.e(str_s_o(0, 2, 0))
    a.e(A.add_i(0, 0, 1)); a.e(A.add_i(2, 2, 4)); a.e(subs_i(4, 4, 1)); a.bcond(1, "jem_rl")
    a.e(A.RET)
    a.label("jem_s64")
    a.e(lsr_i(8, 4, 6)); a.e(lsl_i(6, 8, 1)); a.e(mul_x(6, 3, 6)); a.e(A.add_r(1, 1, 6))
    a.label("jem_gl")
    a.e(ldr_h_o(7, 1, 0)); a.e(fcvts_h(7, 7)); a.e(A.add_i(1, 1, 2)); a.e(A.movz(6, 64))
    a.label("jem_kl")
    a.e(ldrsb_o(9, 0, 0)); a.e(scvtf_sw(0, 9)); a.e(fmul_s(0, 0, 7)); a.e(str_s_o(0, 2, 0))
    a.e(A.add_i(0, 0, 1)); a.e(A.add_i(2, 2, 4)); a.e(subs_i(6, 6, 1)); a.bcond(1, "jem_kl")
    a.e(subs_i(8, 8, 1)); a.bcond(1, "jem_gl"); a.e(A.RET)

    # jtr_rmsnorm(x=x0, w=x1, out=x2, n=x3, eps_bits=x4)
    a.label("jtr_rmsnorm")
    a.e(eor16(0, 0, 0)); a.e(lsr_i(5, 3, 2)); a.e(A.mov(6, 0)); a.e(A.mov(7, 5))
    a.label("jrn_1")
    a.e(ldr_q_o(1, 6, 0)); a.e(fmla4s(0, 1, 1)); a.e(A.add_i(6, 6, 16)); a.e(subs_i(7, 7, 1)); a.bcond(1, "jrn_1")
    a.e(faddp4s(0, 0, 0)); a.e(faddps(0, 0))
    a.e(scvtf_sw(1, 3)); a.e(fdiv_s(0, 0, 1))
    a.e(fmov_sw(2, 4)); a.e(fadd_s(0, 0, 2))
    a.e(fsqrt_s(0, 0)); mov_f32(a, 2, 1.0, 16); a.e(fdiv_s(7, 2, 0)); a.e(dup4s_e0(7, 7))
    a.e(A.mov(6, 0)); a.e(A.mov(7, 1)); a.e(A.mov(8, 2))
    a.label("jrn_2")
    a.e(ldr_q_o(1, 6, 0)); a.e(ldr_q_o(2, 7, 0)); a.e(fmul4s(1, 1, 7)); a.e(fmul4s(1, 1, 2)); a.e(str_q_o(1, 8, 0))
    a.e(A.add_i(6, 6, 16)); a.e(A.add_i(7, 7, 16)); a.e(A.add_i(8, 8, 16)); a.e(subs_i(5, 5, 1)); a.bcond(1, "jrn_2")
    a.e(A.RET)

    # jtr_quant_batch(x=x0, xq=x1, xsc=x2, n=x3, B=x4)
    a.label("jtr_quant_batch")
    a.e(stp_pre(29, 30, 31, -48)); a.e(stp_x(19, 20, 31, 16)); a.e(stp_x(21, 22, 31, 32))
    a.e(A.mov(19, 0)); a.e(A.mov(20, 1)); a.e(A.mov(21, 2)); a.e(A.mov(22, 4))
    a.e(A.mov(9, 3))
    dup4s_const(a, 5, 127.0); dup4s_const(a, 6, -127.0)
    a.label("jqb_t")
    a.e(eor16(0, 0, 0)); a.e(lsr_i(4, 9, 2)); a.e(A.mov(5, 19)); a.e(A.mov(6, 4))
    a.label("jqb_m")
    a.e(ldr_q_o(1, 5, 0)); a.e(fabs4s(1, 1)); a.e(fmax4s(0, 0, 1)); a.e(A.add_i(5, 5, 16)); a.e(subs_i(6, 6, 1)); a.bcond(1, "jqb_m")
    a.e(fmaxv_4s(0, 0)); a.e(fcmp0_s(0)); a.bcond(0, "jqb_z")
    mov_f32(a, 1, 127.0, 16); a.e(fdiv_s(2, 0, 1)); a.e(fdiv_s(7, 1, 0)); a.b("jqb_go")
    a.label("jqb_z"); mov_f32(a, 2, 1.0, 16); a.e(fmov_sw(7, 31))
    a.label("jqb_go")
    a.e(str_s_o(2, 21, 0)); a.e(dup4s_e0(7, 7))
    a.e(A.mov(5, 19)); a.e(A.mov(6, 20))
    a.label("jqb_q")
    a.e(ldr_q_o(1, 5, 0)); a.e(fmul4s(1, 1, 7)); a.e(fmin4s(1, 1, 5)); a.e(fmax4s(1, 1, 6)); a.e(fcvtns4s(1, 1))
    for k in range(4): a.e(umov_w(7, 1, k)); a.e(str_b_o(7, 6, k))
    a.e(A.add_i(5, 5, 16)); a.e(A.add_i(6, 6, 4)); a.e(subs_i(4, 4, 1)); a.bcond(1, "jqb_q")
    a.e(lsl_i(4, 9, 2)); a.e(A.add_r(19, 19, 4)); a.e(A.add_r(20, 20, 9)); a.e(A.add_i(21, 21, 4))
    a.e(subs_i(22, 22, 1)); a.bcond(1, "jqb_t")
    a.e(ldp_x(21, 22, 31, 32)); a.e(ldp_x(19, 20, 31, 16)); a.e(ldp_post(29, 30, 31, 48)); a.e(A.RET)

    # jtr_lin_p8(W=x0, Sw=x1, Xq=x2, Xsc=x3, Y=x4, R=x5, K=x6, B=x7, mod=x8)  mod=0 s64, mod=1 row
    a.label("jtr_lin_p8")
    a.e(stp_pre(29, 30, 31, -80))
    a.e(stp_x(19, 20, 31, 16)); a.e(stp_x(21, 22, 31, 32))
    a.e(stp_x(23, 24, 31, 48)); a.e(stp_x(25, 26, 31, 64))
    a.e(A.mov(9, 0)); a.e(A.mov(10, 1)); a.e(A.mov(11, 2)); a.e(A.mov(12, 3))
    a.e(A.mov(13, 4)); a.e(A.mov(14, 5)); a.e(A.mov(15, 6)); a.e(A.mov(19, 7)); a.e(A.mov(26, 8))
    a.e(lsl_i(20, 14, 2))
    a.e(A.cmp_i(19, 8)); a.bcond(0, "jlp_tb8")

    a.label("jlp_t1")
    a.e(A.mov(21, 9)); a.e(A.mov(22, 10)); a.e(A.mov(23, 13)); a.e(A.mov(24, 14)); a.e(A.mov(25, 12))
    a.cbz(26, "jlp_s64")
    # ROW mode: check K==576 -> row_pin16_k576 (6.655 GB/s!)
    a.e(A.cmp_i(15, 576)); a.bcond(1, "jlp_rg")
    for i in range(0, 16, 2): a.e(ldp_q(i, i + 1, 11, i * 16))
    a.label("jlp_r576")
    a.e(eor16(28, 28, 28)); a.e(eor16(29, 29, 29))
    for j in range(0, 12, 2): a.e(ldnp_q(16 + j, 17 + j, 21, j * 16))
    for j in range(12): a.e(sdot(28 + (j & 1), 16 + j, j))
    for j in range(0, 12, 2): a.e(ldnp_q(16 + j, 17 + j, 21, 192 + j * 16))
    for j in range(4): a.e(sdot(28 + (j & 1), 16 + j, 12 + j))
    for j in range(4, 12, 2):
        a.e(ldp_q(30, 31, 11, 192 + j * 16)); a.e(sdot(28, 16 + j, 30)); a.e(sdot(29, 17 + j, 31))
    for j in range(0, 12, 2): a.e(ldnp_q(16 + j, 17 + j, 21, 384 + j * 16))
    for j in range(0, 12, 2):
        a.e(ldp_q(30, 31, 11, 384 + j * 16)); a.e(sdot(28, 16 + j, 30)); a.e(sdot(29, 17 + j, 31))
    a.e(ldr_h_o(30, 22, 0)); a.e(fcvts_h(30, 30)); a.e(A.add_i(22, 22, 2))
    a.e(ldr_s_o(31, 25, 0)); a.e(fmul_s(30, 30, 31))
    a.e(add4s(28, 28, 29)); a.e(addv_s(28, 28)); a.e(fmov_ws(16, 28))
    a.e(scvtf_sw(31, 16)); a.e(fmul_s(31, 31, 30)); a.e(str_s_o(31, 23, 0))
    a.e(A.add_i(21, 21, 576)); a.e(A.add_i(23, 23, 4)); a.e(subs_i(24, 24, 1)); a.bcond(1, "jlp_r576")
    a.b("jlp_next")

    # Generic K row (zero-prfm ldnp_q u4_nos)
    a.label("jlp_rg")
    a.e(ldr_s_o(15, 25, 0))
    a.label("jlp_rg_r")
    a.e(eor16(16, 16, 16)); a.e(eor16(17, 17, 17)); a.e(eor16(18, 18, 18)); a.e(eor16(19, 19, 19))
    a.e(ldr_h_o(12, 22, 0)); a.e(fcvts_h(12, 12)); a.e(A.add_i(22, 22, 2)); a.e(fmul_s(12, 12, 15))
    a.e(A.mov(16, 11)); a.e(lsr_i(17, 15, 8)); a.cbz(17, "jlp_rg_tl")
    a.label("jlp_rg_k")
    a.e(ldnp_q(4, 5, 21, 0)); a.e(ldnp_q(6, 7, 21, 32))
    a.e(ldnp_q(20, 21, 21, 64)); a.e(ldnp_q(22, 23, 21, 96))
    a.e(ldnp_q(24, 25, 21, 128)); a.e(ldnp_q(26, 27, 21, 160))
    a.e(ldnp_q(28, 29, 21, 192)); a.e(ldnp_q(30, 31, 21, 224))
    for si, wr in enumerate([(4,5,6,7),(20,21,22,23),(24,25,26,27),(28,29,30,31)]):
        xr = (0,1,2,3) if si % 2 == 0 else (8,9,10,11)
        a.e(ldp_q(xr[0], xr[1], 16, si * 64)); a.e(ldp_q(xr[2], xr[3], 16, si * 64 + 32))
        a.e(sdot(16, wr[0], xr[0])); a.e(sdot(17, wr[1], xr[1]))
        a.e(sdot(18, wr[2], xr[2])); a.e(sdot(19, wr[3], xr[3]))
    a.e(A.add_i(21, 21, 256)); a.e(A.add_i(16, 16, 256)); a.e(subs_i(17, 17, 1)); a.bcond(1, "jlp_rg_k")
    a.label("jlp_rg_tl")
    a.e(lsr_i(17, 15, 6)); a.e(and_i3(17, 17)); a.cbz(17, "jlp_rg_fn")
    a.label("jlp_rg_tk")
    a.e(ldnp_q(4, 5, 21, 0)); a.e(ldnp_q(6, 7, 21, 32)); a.e(ldp_q(0, 1, 16, 0)); a.e(ldp_q(2, 3, 16, 32))
    a.e(sdot(16, 4, 0)); a.e(sdot(17, 5, 1)); a.e(sdot(18, 6, 2)); a.e(sdot(19, 7, 3))
    a.e(A.add_i(21, 21, 64)); a.e(A.add_i(16, 16, 64)); a.e(subs_i(17, 17, 1)); a.bcond(1, "jlp_rg_tk")
    a.label("jlp_rg_fn")
    a.e(add4s(16, 16, 17)); a.e(add4s(18, 18, 19)); a.e(add4s(16, 16, 18))
    a.e(addv_s(16, 16)); a.e(fmov_ws(16, 16)); a.e(scvtf_sw(0, 16)); a.e(fmul_s(0, 0, 12)); a.e(str_s_o(0, 23, 0))
    a.e(A.add_i(23, 23, 4)); a.e(subs_i(24, 24, 1)); a.bcond(1, "jlp_rg_r")
    a.b("jlp_next")

    # S64 mode: zero-prfm ldnp_q u4
    a.label("jlp_s64")
    a.e(ldr_s_o(13, 25, 0))
    a.label("jlp_s_r")
    a.e(eor16(16, 16, 16)); a.e(A.mov(16, 11))
    a.e(lsr_i(17, 15, 8)); a.cbz(17, "jlp_s_tl")
    a.label("jlp_s_k")
    a.e(ldnp_q(4, 5, 21, 0)); a.e(ldnp_q(6, 7, 21, 32))
    a.e(ldnp_q(20, 21, 21, 64)); a.e(ldnp_q(22, 23, 21, 96))
    a.e(ldnp_q(24, 25, 21, 128)); a.e(ldnp_q(26, 27, 21, 160))
    a.e(ldnp_q(28, 29, 21, 192)); a.e(ldnp_q(30, 31, 21, 224))
    a.e(ldr_d_o(12, 22, 0)); a.e(fcvtl4s(12, 12)); a.e(A.add_i(22, 22, 8))
    for si, wr in enumerate([(4,5,6,7),(20,21,22,23),(24,25,26,27),(28,29,30,31)]):
        a.e(ldp_q(0, 1, 16, si * 64)); a.e(ldp_q(2, 3, 16, si * 64 + 32))
        a.e(eor16(8, 8, 8)); a.e(sdot(8, wr[0], 0)); a.e(sdot(8, wr[1], 1)); a.e(sdot(8, wr[2], 2)); a.e(sdot(8, wr[3], 3))
        a.e(scvtf4s(8, 8)); a.e(fmla4s_e(16, 8, 12, si))
    a.e(A.add_i(21, 21, 256)); a.e(A.add_i(16, 16, 256)); a.e(subs_i(17, 17, 1)); a.bcond(1, "jlp_s_k")
    a.label("jlp_s_tl")
    a.e(lsr_i(17, 15, 6)); a.e(and_i3(17, 17)); a.cbz(17, "jlp_s_fn")
    a.label("jlp_s_tk")
    a.e(ldnp_q(4, 5, 21, 0)); a.e(ldnp_q(6, 7, 21, 32)); a.e(ldp_q(0, 1, 16, 0)); a.e(ldp_q(2, 3, 16, 32))
    a.e(ldr_h_o(12, 22, 0)); a.e(fcvtl4s(12, 12)); a.e(A.add_i(22, 22, 2))
    a.e(eor16(8, 8, 8)); a.e(sdot(8, 4, 0)); a.e(sdot(8, 5, 1)); a.e(sdot(8, 6, 2)); a.e(sdot(8, 7, 3))
    a.e(scvtf4s(8, 8)); a.e(fmla4s_e(16, 8, 12, 0))
    a.e(A.add_i(21, 21, 64)); a.e(A.add_i(16, 16, 64)); a.e(subs_i(17, 17, 1)); a.bcond(1, "jlp_s_tk")
    a.label("jlp_s_fn")
    a.e(faddp4s(16, 16, 16)); a.e(faddps(16, 16)); a.e(fmul_s(16, 16, 13)); a.e(str_s_o(16, 23, 0))
    a.e(A.add_i(23, 23, 4)); a.e(subs_i(24, 24, 1)); a.bcond(1, "jlp_s_r")
    a.label("jlp_next")
    a.e(A.add_r(11, 11, 15)); a.e(A.add_i(12, 12, 4)); a.e(A.add_r(13, 13, 20))
    a.e(subs_i(19, 19, 1)); a.bcond(1, "jlp_t1"); a.b("jlp_ret")

    # B=8 prefill
    a.label("jlp_tb8")
    a.e(A.mov(21, 9)); a.e(A.mov(22, 10)); a.e(A.mov(23, 13)); a.e(A.mov(24, 14))
    a.label("jlp_t8_r")
    for t in range(8): a.e(eor16(16 + t, 16 + t, 16 + t))
    a.e(A.mov(16, 11)); a.cbz(26, "jlp_t8_s")
    for t in range(8): a.e(eor16(24 + t, 24 + t, 24 + t))
    a.e(ldr_h_o(12, 22, 0)); a.e(fcvts_h(12, 12)); a.e(A.add_i(22, 22, 2)); a.e(lsr_i(17, 15, 6))
    a.label("jlp_t8_rk")
    a.e(ldnp_q(4, 5, 21, 0)); a.e(ldnp_q(6, 7, 21, 32)); a.e(A.mov(19, 16))
    for t in range(8):
        a.e(ldp_q(0, 1, 19, 0)); a.e(ldp_q(2, 3, 19, 32))
        a.e(sdot(16 + t, 4, 0)); a.e(sdot(24 + t, 5, 1)); a.e(sdot(16 + t, 6, 2)); a.e(sdot(24 + t, 7, 3))
        if t < 7: a.e(A.add_r(19, 19, 15))
    a.e(A.add_i(21, 21, 64)); a.e(A.add_i(16, 16, 64)); a.e(subs_i(17, 17, 1)); a.bcond(1, "jlp_t8_rk")
    a.e(A.mov(19, 23))
    for t in range(8):
        rv = 16 + t; a.e(add4s(rv, rv, 24 + t)); a.e(addv_s(rv, rv))
        a.e(fmov_ws(17, rv)); a.e(scvtf_sw(0, 17)); a.e(ldr_s_o(1, 12, t * 4)); a.e(fmul_s(0, 0, 12)); a.e(fmul_s(0, 0, 1))
        a.e(str_s_o(0, 19, 0))
        if t < 7: a.e(A.add_r(19, 19, 20))
    a.b("jlp_t8_nx")
    a.label("jlp_t8_s")
    a.e(lsr_i(17, 15, 6))
    a.label("jlp_t8_sk")
    a.e(ldr_h_o(12, 22, 0)); a.e(fcvtl4s(12, 12)); a.e(A.add_i(22, 22, 2))
    a.e(ldnp_q(4, 5, 21, 0)); a.e(ldnp_q(6, 7, 21, 32)); a.e(A.mov(19, 16))
    for t in range(8):
        a.e(ldp_q(0, 1, 19, 0)); a.e(ldp_q(2, 3, 19, 32))
        a.e(eor16(24 + t, 24 + t, 24 + t))
        a.e(sdot(24 + t, 4, 0)); a.e(sdot(24 + t, 5, 1)); a.e(sdot(24 + t, 6, 2)); a.e(sdot(24 + t, 7, 3))
        a.e(scvtf4s(24 + t, 24 + t)); a.e(fmla4s_e(16 + t, 24 + t, 12, 0))
        if t < 7: a.e(A.add_r(19, 19, 15))
    a.e(A.add_i(21, 21, 64)); a.e(A.add_i(16, 16, 64)); a.e(subs_i(17, 17, 1)); a.bcond(1, "jlp_t8_sk")
    a.e(A.mov(19, 23))
    for t in range(8):
        rv = 16 + t; a.e(faddp4s(rv, rv, rv)); a.e(faddps(rv, rv))
        a.e(ldr_s_o(1, 12, t * 4)); a.e(fmul_s(rv, rv, 1)); a.e(str_s_o(rv, 19, 0))
        if t < 7: a.e(A.add_r(19, 19, 20))
    a.label("jlp_t8_nx")
    a.e(A.add_i(23, 23, 4)); a.e(subs_i(24, 24, 1)); a.bcond(1, "jlp_t8_r")
    a.label("jlp_ret")
    a.e(ldp_x(25, 26, 31, 64)); a.e(ldp_x(23, 24, 31, 48))
    a.e(ldp_x(21, 22, 31, 32)); a.e(ldp_x(19, 20, 31, 16)); a.e(ldp_post(29, 30, 31, 80)); a.e(A.RET)

    # jtr_rope(qk=x0, cos=x1, sin=x2, pos=x3, n_head=x4, hd=x5)
    a.label("jtr_rope")
    a.e(lsr_i(6, 5, 1)); a.e(lsl_i(7, 6, 2)); a.e(mul_x(7, 3, 7))
    a.e(A.add_r(1, 1, 7)); a.e(A.add_r(2, 2, 7))
    a.label("jrp_h")
    a.e(A.mov(7, 1)); a.e(A.mov(8, 2)); a.e(A.mov(9, 6))
    a.label("jrp_k")
    a.e(ldr_s_o(0, 0, 0)); a.e(ldr_s_o(1, 0, 4)); a.e(ldr_s_o(2, 7, 0)); a.e(ldr_s_o(3, 8, 0))
    a.e(fmul_s(4, 0, 2)); a.e(fmul_s(5, 1, 3)); a.e(fsub_s(4, 4, 5))
    a.e(fmul_s(5, 0, 3)); a.e(fmul_s(6, 1, 2)); a.e(fadd_s(5, 5, 6))
    a.e(str_s_o(4, 0, 0)); a.e(str_s_o(5, 0, 4))
    a.e(A.add_i(0, 0, 8)); a.e(A.add_i(7, 7, 4)); a.e(A.add_i(8, 8, 4)); a.e(subs_i(9, 9, 1)); a.bcond(1, "jrp_k")
    a.e(subs_i(4, 4, 1)); a.bcond(1, "jrp_h"); a.e(A.RET)

    # jtr_kv_yaz(k=x0, v=x1, kc=x2, vc=x3, layer=x4, pos=x5, max_ctx=x6, kv_dim=x7)
    a.label("jtr_kv_yaz")
    a.e(mul_x(8, 4, 6)); a.e(A.add_r(8, 8, 5)); a.e(mul_x(8, 8, 7)); a.e(lsl_i(8, 8, 2))
    a.e(A.add_r(2, 2, 8)); a.e(A.add_r(3, 3, 8)); a.e(lsr_i(9, 7, 2))
    a.label("jkv_lp")
    a.e(ldr_q_o(0, 0, 0)); a.e(str_q_o(0, 2, 0)); a.e(ldr_q_o(1, 1, 0)); a.e(str_q_o(1, 3, 0))
    a.e(A.add_i(0, 0, 16)); a.e(A.add_i(1, 1, 16)); a.e(A.add_i(2, 2, 16)); a.e(A.add_i(3, 3, 16))
    a.e(subs_i(9, 9, 1)); a.bcond(1, "jkv_lp"); a.e(A.RET)

    # jtr_gqa(q=x0, kc=x1, vc=x2, o=x3, att=x4, pos=x5, kv_dim_bytes=x6, n_h=x7, grp=x8, hd_bytes=x9)
    # Note: caller adds layer*max_ctx*kv_dim*4 to kc & vc! Uses inv_sqrt(hd) computed dynamically!
    a.label("jtr_gqa")
    a.e(stp_pre(29, 30, 31, -96))
    a.e(stp_x(19, 20, 31, 16)); a.e(stp_x(21, 22, 31, 32))
    a.e(stp_x(23, 24, 31, 48)); a.e(stp_x(25, 26, 31, 64)); a.e(str_o(27, 31, 80))
    a.e(A.mov(19, 0)); a.e(A.mov(20, 1)); a.e(A.mov(21, 2)); a.e(A.mov(22, 3))
    a.e(A.mov(27, 4)); a.e(A.mov(23, 5))
    a.e(A.mov(11, 6)); a.e(A.mov(12, 7)); a.e(A.mov(13, 8)); a.e(A.mov(14, 9))
    a.e(lsr_i(15, 14, 2)); a.e(scvtf_sw(12, 15)); a.e(fsqrt_s(12, 12))
    mov_f32(a, 13, 1.0, 16); a.e(fdiv_s(12, 13, 12))  # s12 = 1/sqrt(hd)
    a.e(A.movz(24, 0))
    a.label("jgq_h")
    a.e(udiv_x(25, 24, 13))
    a.e(mul_x(4, 24, 14)); a.e(A.add_r(9, 19, 4))
    mov_f32(a, 10, -1e30, 16); a.e(A.movz(26, 0))
    a.label("jgq_s")
    a.e(mul_x(5, 26, 11)); a.e(A.add_r(5, 20, 5)); a.e(mul_x(6, 25, 14)); a.e(A.add_r(5, 5, 6))
    a.e(eor16(0, 0, 0)); a.e(lsr_i(7, 14, 4)); a.e(A.mov(8, 9))
    a.label("jgq_d")
    a.e(ldr_q_o(1, 8, 0)); a.e(ldr_q_o(2, 5, 0)); a.e(fmla4s(0, 1, 2))
    a.e(A.add_i(8, 8, 16)); a.e(A.add_i(5, 5, 16)); a.e(subs_i(7, 7, 1)); a.bcond(1, "jgq_d")
    a.e(faddp4s(0, 0, 0)); a.e(faddps(0, 0)); a.e(fmul_s(0, 0, 12))
    a.e(lsl_i(6, 26, 2)); a.e(A.add_r(6, 27, 6)); a.e(str_s_o(0, 6, 0)); a.e(fmax_s(10, 10, 0))
    a.e(A.add_i(26, 26, 1)); a.e(A.cmp_r(26, 23)); a.bcond(9, "jgq_s")
    a.e(fmov_sw(11, 31)); a.e(A.movz(26, 0))
    a.label("jgq_e")
    a.e(lsl_i(6, 26, 2)); a.e(A.add_r(6, 27, 6)); a.e(ldr_s_o(0, 6, 0)); a.e(fsub_s(0, 0, 10))
    a.bl("jtr_exp_s")
    a.e(lsl_i(6, 26, 2)); a.e(A.add_r(6, 27, 6)); a.e(str_s_o(0, 6, 0)); a.e(fadd_s(11, 11, 0))
    a.e(A.add_i(26, 26, 1)); a.e(A.cmp_r(26, 23)); a.bcond(9, "jgq_e")
    mov_f32(a, 1, 1.0, 16); a.e(fdiv_s(11, 1, 11))
    a.e(mul_x(4, 24, 14)); a.e(A.add_r(9, 22, 4)); a.e(eor16(0, 0, 0))
    a.e(lsr_i(7, 14, 4)); a.e(A.mov(8, 9))
    a.label("jgq_z")
    a.e(str_q_o(0, 8, 0)); a.e(A.add_i(8, 8, 16)); a.e(subs_i(7, 7, 1)); a.bcond(1, "jgq_z")
    a.e(A.movz(26, 0))
    a.label("jgq_v")
    a.e(lsl_i(6, 26, 2)); a.e(A.add_r(6, 27, 6)); a.e(ldr_s_o(7, 6, 0)); a.e(fmul_s(7, 7, 11)); a.e(dup4s_e0(7, 7))
    a.e(mul_x(5, 26, 11)); a.e(A.add_r(5, 21, 5)); a.e(mul_x(6, 25, 14)); a.e(A.add_r(5, 5, 6))
    a.e(lsr_i(7, 14, 4)); a.e(A.mov(8, 9))
    a.label("jgq_a")
    a.e(ldr_q_o(1, 8, 0)); a.e(ldr_q_o(2, 5, 0)); a.e(fmla4s(1, 2, 7)); a.e(str_q_o(1, 8, 0))
    a.e(A.add_i(8, 8, 16)); a.e(A.add_i(5, 5, 16)); a.e(subs_i(7, 7, 1)); a.bcond(1, "jgq_a")
    a.e(A.add_i(26, 26, 1)); a.e(A.cmp_r(26, 23)); a.bcond(9, "jgq_v")
    a.e(A.add_i(24, 24, 1)); a.e(A.cmp_r(24, 12)); a.bcond(3, "jgq_h")
    a.e(ldr_o(27, 31, 80)); a.e(ldp_x(25, 26, 31, 64)); a.e(ldp_x(23, 24, 31, 48))
    a.e(ldp_x(21, 22, 31, 32)); a.e(ldp_x(19, 20, 31, 16)); a.e(ldp_post(29, 30, 31, 96)); a.e(A.RET)

    # jtr_silu_mul(gate=x0, up=x1, n=x2)  (4-wide NEON, max_err 1.98e-7)
    a.label("jtr_silu_mul")
    dup4s_const(a, 16, -88.0); dup4s_const(a, 17, 88.0)
    dup4s_const(a, 18, 1.4426950408889634); dup4s_const(a, 19, 0.693359375); dup4s_const(a, 20, -2.12194440e-4)
    dup4s_const(a, 21, 1.38888889e-3); dup4s_const(a, 22, 8.33333333e-3); dup4s_const(a, 23, 4.16666667e-2)
    dup4s_const(a, 24, 1.66666667e-1); dup4s_const(a, 25, 0.5); dup4s_const(a, 26, 1.0)
    load_imm(a, 16, 127); a.e(dup4s_w(27, 16))
    a.e(lsr_i(2, 2, 2))
    a.label("jsm_lp")
    a.e(ldr_q_o(6, 0, 0)); a.e(fneg4s(0, 6))
    a.e(fmax4s(0, 0, 16)); a.e(fmin4s(0, 0, 17))
    a.e(fmul4s(2, 0, 18)); a.e(frintn4s(2, 2))
    a.e(fmul4s(3, 2, 19)); a.e(fsub4s(0, 0, 3))
    a.e(fmul4s(3, 2, 20)); a.e(fsub4s(0, 0, 3))
    a.e(fmul4s(3, 21, 0)); a.e(fadd4s(3, 3, 22))
    a.e(fmul4s(3, 3, 0)); a.e(fadd4s(3, 3, 23))
    a.e(fmul4s(3, 3, 0)); a.e(fadd4s(3, 3, 24))
    a.e(fmul4s(3, 3, 0)); a.e(fadd4s(3, 3, 25))
    a.e(fmul4s(3, 3, 0)); a.e(fadd4s(3, 3, 26))
    a.e(fmul4s(3, 3, 0)); a.e(fadd4s(3, 3, 26))
    a.e(fcvtzs4s(4, 2)); a.e(add4s(4, 4, 27)); a.e(shl4s_23(4, 4))
    a.e(fmul4s(0, 3, 4)); a.e(fadd4s(0, 0, 26)); a.e(fdiv4s(0, 6, 0))
    a.e(ldr_q_o(1, 1, 0)); a.e(fmul4s(0, 0, 1)); a.e(str_q_o(0, 0, 0))
    a.e(A.add_i(0, 0, 16)); a.e(A.add_i(1, 1, 16)); a.e(subs_i(2, 2, 1)); a.bcond(1, "jsm_lp")
    a.e(A.RET)

    # jtr_add_f(a=x0, b=x1, n=x2)
    a.label("jtr_add_f")
    a.e(lsr_i(2, 2, 2))
    a.label("jaf_lp")
    a.e(ldr_q_o(0, 0, 0)); a.e(ldr_q_o(1, 1, 0)); a.e(fadd4s(0, 0, 1)); a.e(str_q_o(0, 0, 0))
    a.e(A.add_i(0, 0, 16)); a.e(A.add_i(1, 1, 16)); a.e(subs_i(2, 2, 1)); a.bcond(1, "jaf_lp")
    a.e(A.RET)

    # jtr_softmax(x=x0, out=x1, n=x2)
    a.label("jtr_softmax")
    a.e(stp_pre(29, 30, 31, -48)); a.e(stp_x(19, 20, 31, 16)); a.e(stp_x(21, 22, 31, 32))
    a.e(A.mov(19, 0)); a.e(A.mov(20, 1)); a.e(A.mov(21, 2))
    a.e(ldr_s_o(10, 19, 0)); a.e(A.movz(22, 0))
    a.label("jsfx_m")
    a.e(lsl_i(4, 22, 2)); a.e(A.add_r(4, 19, 4)); a.e(ldr_s_o(1, 4, 0)); a.e(fmax_s(10, 10, 1))
    a.e(A.add_i(22, 22, 1)); a.e(A.cmp_r(22, 21)); a.bcond(3, "jsfx_m")
    a.e(fmov_sw(11, 31)); a.e(A.movz(22, 0))
    a.label("jsfx_e")
    a.e(lsl_i(4, 22, 2)); a.e(A.add_r(4, 19, 4)); a.e(ldr_s_o(0, 4, 0)); a.e(fsub_s(0, 0, 10))
    a.bl("jtr_exp_s")
    a.e(lsl_i(4, 22, 2)); a.e(A.add_r(4, 20, 4)); a.e(str_s_o(0, 4, 0)); a.e(fadd_s(11, 11, 0))
    a.e(A.add_i(22, 22, 1)); a.e(A.cmp_r(22, 21)); a.bcond(3, "jsfx_e")
    mov_f32(a, 1, 1.0, 16); a.e(fdiv_s(11, 1, 11)); a.e(A.movz(22, 0))
    a.label("jsfx_d")
    a.e(lsl_i(4, 22, 2)); a.e(A.add_r(4, 20, 4)); a.e(ldr_s_o(0, 4, 0)); a.e(fmul_s(0, 0, 11)); a.e(str_s_o(0, 4, 0))
    a.e(A.add_i(22, 22, 1)); a.e(A.cmp_r(22, 21)); a.bcond(3, "jsfx_d")
    a.e(ldp_x(21, 22, 31, 32)); a.e(ldp_x(19, 20, 31, 16)); a.e(ldp_post(29, 30, 31, 48)); a.e(A.RET)

    # jtr_argmax(x=x0, n=x1) -> x0  (4-wide NEON, s6 fix so v0/v1 stay intact!)
    a.label("jtr_argmax")
    a.e(ldr_q_o(0, 0, 0))
    a.e(A.movz(2, 0)); a.e(dup4s_w(1, 2))
    for i in range(4):
        a.e(A.movz(2, i)); a.e(0x4E041C00 | (i << 19) | (2 << 5) | 1)
    a.e(A.movz(2, 4)); a.e(dup4s_w(2, 2)); a.e(add4s(2, 1, 2))
    a.e(A.movz(3, 4)); a.e(dup4s_w(3, 3))
    a.e(A.add_i(0, 0, 16)); a.e(lsr_i(3, 1, 2)); a.e(subs_i(3, 3, 1)); a.cbz(3, "jam_red")
    a.label("jam_lp")
    a.e(ldr_q_o(4, 0, 0))
    a.e(fcmgt4s(5, 4, 0))
    a.e(0x4EA51CA6); a.e(bsl_16b(5, 4, 0)); a.e(0x4EA51CA0)
    a.e(bsl_16b(6, 2, 1)); a.e(0x4EA61CC1)
    a.e(add4s(2, 2, 3))
    a.e(A.add_i(0, 0, 16)); a.e(subs_i(3, 3, 1)); a.bcond(1, "jam_lp")
    a.label("jam_red")
    a.e(umov_w(4, 0, 0)); a.e(fmov_sw(6, 4))
    a.e(umov_w(0, 1, 0))
    for ln in range(1, 4):
        a.e(umov_w(4, 0, ln)); a.e(fmov_sw(4, 4))
        a.e(umov_w(5, 1, ln))
        a.e(fcmp_s(4, 6)); a.bcond(13, f"jam_s{ln}")
        a.bcond(1, f"jam_t{ln}")
        a.e(A.cmp_r(5, 0)); a.bcond(2, f"jam_s{ln}")
        a.label(f"jam_t{ln}"); a.e(mov_s(6, 4)); a.e(A.mov(0, 5))
        a.label(f"jam_s{ln}")
    a.e(A.RET)

    # jtr_quant_batch_g64(x=x0, xq=x1, xsc=x2, n=x3, B=x4)
    # Matches jy_llm_arm64_v18.py act_g64=True instruction-for-instruction!
    # Falls back to jtr_quant_batch when n < 64 or (n & 63) != 0.
    a.label("jtr_quant_batch_g64")
    a.e(A.cmp_i(3, 64)); a.bcond(3, "jtr_quant_batch")
    a.e(0x92401400 | (3 << 5) | 9)  # and x9, x3, #0x3f
    a.cbnz(9, "jtr_quant_batch")
    a.e(stp_pre(29, 30, 31, -64))
    a.e(stp_x(19, 20, 31, 16)); a.e(stp_x(21, 22, 31, 32)); a.e(str_o(23, 31, 48))
    a.e(A.mov(19, 0)); a.e(A.mov(20, 1)); a.e(A.mov(21, 2)); a.e(A.mov(22, 4))
    a.e(A.mov(23, 3))
    dup4s_const(a, 5, 127.0); dup4s_const(a, 6, -127.0)
    a.label("jqg_t")
    a.e(lsr_i(8, 23, 6))  # ng = n // 64
    a.e(A.mov(5, 19)); a.e(A.mov(6, 20))
    a.label("jqg_g")
    a.e(eor16(0, 0, 0))
    for i in range(16):
        a.e(ldr_q_o(1, 5, i * 16)); a.e(fabs4s(1, 1)); a.e(fmax4s(0, 0, 1))
    a.e(fmaxv_4s(0, 0)); a.e(fcmp0_s(0)); a.bcond(0, "jqg_z")
    mov_f32(a, 1, 127.0, 16); a.e(fdiv_s(4, 0, 1)); a.e(fdiv_s(7, 1, 0)); a.b("jqg_go")
    a.label("jqg_z"); mov_f32(a, 4, 1.0, 16); a.e(fmov_sw(7, 31))
    a.label("jqg_go")
    a.e(str_s_o(4, 21, 0)); a.e(A.add_i(21, 21, 4)); a.e(dup4s_e0(7, 7))
    for i in range(16):
        a.e(ldr_q_o(1, 5, i * 16)); a.e(fmul4s(1, 1, 7)); a.e(fmin4s(1, 1, 5)); a.e(fmax4s(1, 1, 6)); a.e(fcvtns4s(1, 1))
        for k in range(4):
            a.e(umov_w(7, 1, k)); a.e(str_b_o(7, 6, i * 4 + k))
    a.e(A.add_i(5, 5, 256)); a.e(A.add_i(6, 6, 64)); a.e(subs_i(8, 8, 1)); a.bcond(1, "jqg_g")
    a.e(lsl_i(4, 23, 2)); a.e(A.add_r(19, 19, 4)); a.e(A.add_r(20, 20, 23))
    a.e(subs_i(22, 22, 1)); a.bcond(1, "jqg_t")
    a.e(ldr_o(23, 31, 48)); a.e(ldp_x(21, 22, 31, 32))
    a.e(ldp_x(19, 20, 31, 16)); a.e(ldp_post(29, 30, 31, 64)); a.e(A.RET)

    # jtr_lin_p8_g64(W=x0, Sw=x1, Xq=x2, Xsc=x3, Y=x4, R=x5, K=x6, B=x7, mod=x8)
    # Matches jy_llm_arm64_v18.py act_g64=True instruction-for-instruction (row mod=1 & s64 mod=0, B=1..8)!
    # Falls back to jtr_lin_p8 when K < 64 or (K & 63) != 0.
    a.label("jtr_lin_p8_g64")
    a.e(A.cmp_i(6, 64)); a.bcond(3, "jtr_lin_p8")
    a.e(0x92401400 | (6 << 5) | 9)  # and x9, x6, #0x3f
    a.cbnz(9, "jtr_lin_p8")
    a.e(stp_pre(29, 30, 31, -96))
    a.e(stp_x(19, 20, 31, 16)); a.e(stp_x(21, 22, 31, 32))
    a.e(stp_x(23, 24, 31, 48)); a.e(stp_x(25, 26, 31, 64)); a.e(str_o(27, 31, 80))
    a.e(A.mov(9, 0)); a.e(A.mov(10, 1)); a.e(A.mov(11, 2)); a.e(A.mov(12, 3))
    a.e(A.mov(13, 4)); a.e(A.mov(14, 5)); a.e(A.mov(15, 6)); a.e(A.mov(19, 7)); a.e(A.mov(27, 8))
    a.e(lsl_i(20, 14, 2))
    a.e(A.cmp_i(19, 8)); a.bcond(0, "jlg_tb8")

    # B=1..7 act_g64=True
    a.label("jlg_t1")
    a.e(A.mov(21, 9)); a.e(A.mov(22, 10)); a.e(A.mov(23, 13)); a.e(A.mov(24, 14)); a.e(A.mov(25, 12))
    a.cbz(27, "jlg_s_r")
    a.label("jlg_rg64_r")
    a.e(eor16(16, 16, 16)); a.e(A.mov(16, 11)); a.e(A.mov(26, 25))
    a.e(ldr_h_o(12, 22, 0)); a.e(fcvts_h(12, 12)); a.e(A.add_i(22, 22, 2)); a.e(dup4s_e0(12, 12))
    a.e(lsr_i(17, 15, 6))
    a.label("jlg_rg64_k")
    a.e(ldnp_q(4, 5, 21, 0)); a.e(ldnp_q(6, 7, 21, 32)); a.e(ldp_q(0, 1, 16, 0)); a.e(ldp_q(2, 3, 16, 32))
    a.e(ldr_s_o(14, 26, 0)); a.e(A.add_i(26, 26, 4))
    a.e(eor16(24, 24, 24)); a.e(sdot(24, 4, 0)); a.e(sdot(24, 5, 1)); a.e(sdot(24, 6, 2)); a.e(sdot(24, 7, 3))
    a.e(scvtf4s(24, 24)); a.e(fmul_s(14, 14, 12)); a.e(fmla4s_e(16, 24, 14, 0))
    a.e(A.add_i(21, 21, 64)); a.e(A.add_i(16, 16, 64)); a.e(subs_i(17, 17, 1)); a.bcond(1, "jlg_rg64_k")
    a.e(faddp4s(16, 16, 16)); a.e(faddps(16, 16)); a.e(str_s_o(16, 23, 0))
    a.e(A.add_i(23, 23, 4)); a.e(subs_i(24, 24, 1)); a.bcond(1, "jlg_rg64_r")
    a.b("jlg_next")

    # S64 act_g64=True
    a.label("jlg_s_r")
    a.e(eor16(16, 16, 16)); a.e(A.mov(16, 11)); a.e(A.mov(26, 25))
    a.e(lsr_i(17, 15, 8)); a.cbz(17, "jlg_s_tl")
    a.label("jlg_s_k")
    a.e(ldr_d_o(12, 22, 0)); a.e(fcvtl4s(12, 12)); a.e(A.add_i(22, 22, 8))
    a.e(ldr_q_o(14, 26, 0)); a.e(A.add_i(26, 26, 16)); a.e(fmul4s(12, 12, 14))
    a.e(ldnp_q(4, 5, 21, 0)); a.e(ldnp_q(6, 7, 21, 32))
    a.e(ldnp_q(20, 21, 21, 64)); a.e(ldnp_q(22, 23, 21, 96))
    a.e(ldnp_q(24, 25, 21, 128)); a.e(ldnp_q(26, 27, 21, 160))
    a.e(ldnp_q(28, 29, 21, 192)); a.e(ldnp_q(30, 31, 21, 224))
    for si, wr in enumerate([(4,5,6,7),(20,21,22,23),(24,25,26,27),(28,29,30,31)]):
        a.e(ldp_q(0, 1, 16, si * 64)); a.e(ldp_q(2, 3, 16, si * 64 + 32))
        a.e(eor16(8, 8, 8)); a.e(sdot(8, wr[0], 0)); a.e(sdot(8, wr[1], 1)); a.e(sdot(8, wr[2], 2)); a.e(sdot(8, wr[3], 3))
        a.e(scvtf4s(8, 8)); a.e(fmla4s_e(16, 8, 12, si))
    a.e(A.add_i(21, 21, 256)); a.e(A.add_i(16, 16, 256)); a.e(subs_i(17, 17, 1)); a.bcond(1, "jlg_s_k")
    a.label("jlg_s_tl")
    a.e(lsr_i(17, 15, 6)); a.e(and_i3(17, 17)); a.cbz(17, "jlg_s_fn")
    a.label("jlg_s_tk")
    a.e(ldr_h_o(12, 22, 0)); a.e(fcvtl4s(12, 12)); a.e(A.add_i(22, 22, 2))
    a.e(ldr_s_o(14, 26, 0)); a.e(A.add_i(26, 26, 4)); a.e(fmul_s(12, 12, 14))
    a.e(ldnp_q(4, 5, 21, 0)); a.e(ldnp_q(6, 7, 21, 32)); a.e(ldp_q(0, 1, 16, 0)); a.e(ldp_q(2, 3, 16, 32))
    a.e(eor16(8, 8, 8)); a.e(sdot(8, 4, 0)); a.e(sdot(8, 5, 1)); a.e(sdot(8, 6, 2)); a.e(sdot(8, 7, 3))
    a.e(scvtf4s(8, 8)); a.e(fmla4s_e(16, 8, 12, 0))
    a.e(A.add_i(21, 21, 64)); a.e(A.add_i(16, 16, 64)); a.e(subs_i(17, 17, 1)); a.bcond(1, "jlg_s_tk")
    a.label("jlg_s_fn")
    a.e(faddp4s(16, 16, 16)); a.e(faddps(16, 16)); a.e(str_s_o(16, 23, 0))
    a.e(A.add_i(23, 23, 4)); a.e(subs_i(24, 24, 1)); a.bcond(1, "jlg_s_r")
    a.label("jlg_next")
    a.e(A.add_r(11, 11, 15))
    a.e(lsr_i(17, 15, 6)); a.e(lsl_i(17, 17, 2)); a.e(A.add_r(12, 12, 17))
    a.e(A.add_r(13, 13, 20))
    a.e(subs_i(19, 19, 1)); a.bcond(1, "jlg_t1"); a.b("jlg_ret")

    # B=8 prefill act_g64=True (row mod=1 & s64 mod=0)
    a.label("jlg_tb8")
    a.e(A.mov(21, 9)); a.e(A.mov(22, 10)); a.e(A.mov(23, 13)); a.e(A.mov(24, 14))
    a.e(lsr_i(25, 15, 6))  # ng = K // 64
    a.label("jlg_t8_r")
    for t in range(8): a.e(eor16(16 + t, 16 + t, 16 + t))
    a.e(A.mov(16, 11)); a.e(lsr_i(17, 15, 6)); a.e(A.movz(26, 0))
    a.cbz(27, "jlg_t8_gk")
    a.e(ldr_h_o(12, 22, 0)); a.e(fcvtl4s(12, 12)); a.e(A.add_i(22, 22, 2)); a.e(dup4s_e0(12, 12))
    a.label("jlg_t8_gk")
    a.cbnz(27, "jlg_t8_ws_done")
    a.e(ldr_h_o(12, 22, 0)); a.e(fcvtl4s(12, 12)); a.e(A.add_i(22, 22, 2))
    a.label("jlg_t8_ws_done")
    a.e(ldnp_q(4, 5, 21, 0)); a.e(ldnp_q(6, 7, 21, 32)); a.e(A.mov(19, 16))
    for t in range(8):
        a.e(ldp_q(0, 1, 19, 0)); a.e(ldp_q(2, 3, 19, 32))
        a.e(eor16(24 + t, 24 + t, 24 + t))
        a.e(sdot(24 + t, 4, 0)); a.e(sdot(24 + t, 5, 1)); a.e(sdot(24 + t, 6, 2)); a.e(sdot(24 + t, 7, 3))
        a.e(scvtf4s(24 + t, 24 + t))
        a.e(A.add_r(8, 12, 26))
        if t > 0:
            a.e(A.movz(18, t)); a.e(mul_x(18, 18, 25)); a.e(lsl_i(18, 18, 2)); a.e(A.add_r(8, 8, 18))
        a.e(ldr_s_o(13, 8, 0)); a.e(fmul_s(13, 13, 12)); a.e(fmla4s_e(16 + t, 24 + t, 13, 0))
        if t < 7: a.e(A.add_r(19, 19, 15))
    a.e(A.add_i(21, 21, 64)); a.e(A.add_i(16, 16, 64)); a.e(A.add_i(26, 26, 4))
    a.e(subs_i(17, 17, 1)); a.bcond(1, "jlg_t8_gk")
    a.e(A.mov(19, 23))
    for t in range(8):
        rv = 16 + t; a.e(faddp4s(rv, rv, rv)); a.e(faddps(rv, rv))
        a.e(str_s_o(rv, 19, 0))
        if t < 7: a.e(A.add_r(19, 19, 20))
    a.e(A.add_i(23, 23, 4)); a.e(subs_i(24, 24, 1)); a.bcond(1, "jlg_t8_r")
    a.label("jlg_ret")
    a.e(ldr_o(27, 31, 80)); a.e(ldp_x(25, 26, 31, 64)); a.e(ldp_x(23, 24, 31, 48))
    a.e(ldp_x(21, 22, 31, 32)); a.e(ldp_x(19, 20, 31, 16)); a.e(ldp_post(29, 30, 31, 96)); a.e(A.RET)

    # jtr_topkf_tek(scores_f32=x0, idx_i64=x1, vals_f32=x2, n=x3, k=x4)
    # Selects top-k largest finite f32 values; NaN rejected (exit 2); lower-index tie-break.
    a.label("jtr_topkf_tek")
    a.e(A.movz(5, 0))  # j = 0
    a.label("jtft_ou")
    a.e(A.movz(8, 0)); a.e(A.movz(9, 0)); a.e(A.movz(6, 0))  # found=0, best_i=0, i=0
    a.label("jtft_in")
    a.e(A.movz(7, 0))  # p = 0
    a.label("jtft_ck")
    a.e(A.cmp_r(7, 5)); a.bcond(2, "jtft_ok")  # HS -> done checking
    a.e(0xF8607800 | (7 << 16) | (1 << 5) | 10)  # ldr x10, [x1, x7, lsl #3]
    a.e(A.cmp_r(10, 6)); a.bcond(0, "jtft_nx")
    a.e(A.add_i(7, 7, 1)); a.b("jtft_ck")
    a.label("jtft_ok")
    a.e(lsl_i(10, 6, 2)); a.e(A.add_r(10, 0, 10)); a.e(ldr_s_o(1, 10, 0))
    a.e(fcmp_s(1, 1)); a.bcond(6, "oob")  # VS -> NaN rejected (exit 2)
    a.cbz(8, "jtft_tk")
    a.e(fcmp_s(1, 0)); a.bcond(12, "jtft_tk")  # GT -> strictly larger (lower index wins ties)
    a.b("jtft_nx")
    a.label("jtft_tk")
    a.e(A.movz(8, 1)); a.e(A.mov(9, 6)); a.e(mov_s(0, 1))
    a.label("jtft_nx")
    a.e(A.add_i(6, 6, 1)); a.e(A.cmp_r(6, 3)); a.bcond(3, "jtft_in")
    a.e(0xF8207800 | (5 << 16) | (1 << 5) | 9)  # str x9, [x1, x5, lsl #3]
    a.e(lsl_i(10, 5, 2)); a.e(A.add_r(10, 2, 10)); a.e(str_s_o(0, 10, 0))
    a.e(A.add_i(5, 5, 1)); a.e(A.cmp_r(5, 4)); a.bcond(3, "jtft_ou")
    a.e(A.RET)

    if not with_sha:
        return
    # jtr_read_file_sha(path=x0, exp_sha_ptr=x1, dst=x2, n=x3, off=x4, sha_k_ptr=x5)
    # Reads exactly n bytes from file at off, computes SHA-256 using stack scratch block
    # (never touches dst past n bytes!), compares with 32-byte BE-word-LE expected digest.
    # Exits: 4=open/read error, 5=short read, 6=sha256 mismatch (matches yukle contract!).
    a.label("jtr_read_file_sha")
    a.e(stp_pre(29, 30, 31, -240))
    a.e(stp_x(19, 20, 31, 16)); a.e(stp_x(21, 22, 31, 32))
    a.e(stp_x(23, 24, 31, 48)); a.e(stp_x(25, 26, 31, 64)); a.e(str_o(27, 31, 80))
    # Stack slots: [sp+96..sp+127] = state (32B), [sp+128..sp+255]? No, frame=240 -> [sp+96..127]=state, [sp+128..191]=64B block, [sp+192..239]=unused (need 128B for tail? two blocks max!)
    # Use sub sp, sp, #128 extra for 2x64B tail scratch -> sp+0..127 = tail scratch, sp+128..159 = state!
    a.e(0xD10203FF)  # sub sp, sp, #128
    a.e(A.mov(19, 1)); a.e(A.mov(20, 2)); a.e(A.mov(21, 3)); a.e(A.mov(22, 5))
    # openat(AT_FDCWD, path, O_RDONLY, 0)
    load_imm(a, 10, (-100) & 0xFFFFFFFFFFFFFFFF)
    a.e(A.mov(1, 0)); a.e(A.mov(0, 10)); a.e(A.movz(2, 0)); a.e(A.movz(3, 0))
    a.e(A.movz(8, 56)); a.e(A.SVC)
    a.e(A.cmp_i(0, 0)); a.bcond(4, "jfs_e4")
    a.e(A.mov(23, 0))  # fd
    # lseek(fd, off, SEEK_SET=0)
    a.e(A.mov(1, 4)); a.e(A.movz(2, 0)); a.e(A.movz(8, 62)); a.e(A.SVC)
    a.e(A.cmp_i(0, 0)); a.bcond(4, "jfs_e4")
    # read loop: read exactly n bytes into dst (x20)
    a.e(A.mov(24, 20)); a.e(A.mov(25, 21))
    a.cbz(25, "jfs_rdone")
    a.label("jfs_rlp")
    a.e(A.mov(0, 23)); a.e(A.mov(1, 24)); a.e(A.mov(2, 25)); a.e(A.movz(8, 63)); a.e(A.SVC)
    a.e(A.cmp_i(0, 0)); a.bcond(4, "jfs_e4")
    a.cbz(0, "jfs_e5")  # EOF before n bytes -> short read (exit 5)
    a.e(A.add_r(24, 24, 0)); a.e(A.sub_r(25, 25, 0)); a.cbnz(25, "jfs_rlp")
    a.label("jfs_rdone")
    a.e(A.mov(0, 23)); a.e(A.movz(8, 57)); a.e(A.SVC)
    # Stack layout after stp_pre(-240) + sub sp, #128:
    #   [sp+0..127]   = 2x64B SHA-256 tail scratch
    #   [sp+128..143] = saved x29, x30
    #   [sp+144..215] = saved x19..x27
    #   [sp+224..255] = SHA-256 state H0..H7 (32B)
    a.e(0x910003E0 | (224 << 10) | 26)  # add x26, sp, #224
    h0 = [0x6A09E667, 0xBB67AE85, 0x3C6EF372, 0xA54FF53A, 0x510E527F, 0x9B05688C, 0x1F83D9AB, 0x5BE0CD19]
    for j in range(4):
        load_imm(a, 9, h0[2 * j] | (h0[2 * j + 1] << 32))
        a.e(str_o(9, 26, j * 8))
    # Full 64-byte blocks directly from dst (x20)
    a.e(A.mov(24, 20)); a.e(lsr_i(25, 21, 6))
    a.cbz(25, "jfs_tail")
    a.label("jfs_blk")
    a.e(A.mov(0, 26)); a.e(A.mov(1, 24)); a.e(A.mov(2, 22)); a.bl("sha_block")
    a.e(A.add_i(24, 24, 64)); a.e(A.sub_i(25, 25, 1)); a.cbnz(25, "jfs_blk")
    # Tail: copy remaining (n & 63) bytes to sp+0..127 zero-filled, append 0x80 and BE bitlen!
    a.label("jfs_tail")
    a.e(0x910003E0 | 27)  # mov x27, sp (0..127)
    for j in range(16):
        a.e(str_o(31, 27, j * 8))
    a.e(0x92401400 | (21 << 5) | 25)  # rem = n & 63
    a.e(A.movz(9, 0))
    a.cbz(25, "jfs_pad")
    a.label("jfs_cp")
    a.e(0x38606800 | (9 << 16) | (24 << 5) | 10)  # ldrb w10, [x24, x9]
    a.e(0x38206800 | (9 << 16) | (27 << 5) | 10)  # strb w10, [x27, x9]
    a.e(A.add_i(9, 9, 1)); a.e(A.cmp_r(9, 25)); a.bcond(3, "jfs_cp")
    a.label("jfs_pad")
    a.e(A.movz(10, 0x80))
    a.e(0x38206800 | (25 << 16) | (27 << 5) | 10)  # strb 0x80 at tail[rem]
    # If rem >= 56 -> 2 blocks (bitlen at offset 120), else 1 block (bitlen at offset 56).
    a.e(A.cmp_i(25, 56)); a.bcond(2, "jfs_two")  # HS
    a.e(lsl_i(10, 21, 3)); a.e(0xDAC00C00 | (10 << 5) | 10)  # rev x10, x10 (BE 64-bit bitlen!)
    a.e(str_o(10, 27, 56))
    a.e(A.mov(0, 26)); a.e(A.mov(1, 27)); a.e(A.mov(2, 22)); a.bl("sha_block")
    a.b("jfs_cmp")
    a.label("jfs_two")
    a.e(lsl_i(10, 21, 3)); a.e(0xDAC00C00 | (10 << 5) | 10)  # rev x10, x10
    a.e(str_o(10, 27, 120))
    a.e(A.mov(0, 26)); a.e(A.mov(1, 27)); a.e(A.mov(2, 22)); a.bl("sha_block")
    a.e(A.add_i(1, 27, 64)); a.e(A.mov(0, 26)); a.e(A.mov(2, 22)); a.bl("sha_block")
    a.label("jfs_cmp")
    for j in range(4):
        a.e(ldr_o(9, 26, j * 8)); a.e(ldr_o(10, 19, j * 8))
        a.e(A.cmp_r(9, 10)); a.bcond(1, "jfs_e6")
    a.e(0x910203FF)  # add sp, sp, #128
    a.e(ldr_o(27, 31, 80)); a.e(ldp_x(25, 26, 31, 64)); a.e(ldp_x(23, 24, 31, 48))
    a.e(ldp_x(21, 22, 31, 32)); a.e(ldp_x(19, 20, 31, 16)); a.e(ldp_post(29, 30, 31, 240)); a.e(A.RET)
    a.label("jfs_e4"); a.e(A.movz(0, 4)); a.e(A.movz(8, 93)); a.e(A.SVC)
    a.label("jfs_e5"); a.e(A.movz(0, 5)); a.e(A.movz(8, 93)); a.e(A.SVC)
    a.label("jfs_e6"); a.e(A.movz(0, 6)); a.e(A.movz(8, 93)); a.e(A.SVC)
