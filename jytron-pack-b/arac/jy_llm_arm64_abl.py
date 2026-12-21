"""
v18 Bare-metal ARM64 NEON SDOT Transformer engine for Jytron SmolLM2-135M (and generic GQA shapes).
Upgrades over v17:
  1. ZERO manual prfm on B=1 streaming (Cortex-A75 lab proved prfm hurts 20-40%!)
  2. B=1 row: row_pin16_k576 (pins Xq[0..256) in v0..v15 outside row loop, 192B ldnp_q(W)) -> 6.655 GB/s (82.1% of same-run pure_ldnp_u4!)
  3. B=1 s64: s64_1r_ldnp_u4_k576 (256B ldnp_q(W) upfront, zero-branch K=576/general loop)
  4. 4-wide NEON SiLU (fn_exp_4s + fdiv_4s), 4-wide NEON argmax (fcmgt_4s + bsl_16b)
  5. Optional per-group activation quant (act_g64=True) for Madde 2 PPL ablation!
  6. Supports arbitrary model shapes via meta (135M, 360M, tiny VM-parity shapes!)
"""
import json, struct, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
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

def f32_bits(x): return struct.unpack("<I", struct.pack("<f", float(x)))[0]
def f64_bits(x): return struct.unpack("<Q", struct.pack("<d", float(x)))[0]
def mov_f32(a, sreg, val, tmp=16): load_imm(a, tmp, f32_bits(val)); a.e(fmov_sw(sreg, tmp))
def mov_f64(a, dreg, val, tmp=16): load_imm(a, tmp, f64_bits(val)); a.e(fmov_dx(dreg, tmp))

def ldr_o(t, n, o=0): return 0xF9400000 | ((o // 8) << 10) | (n << 5) | t
def str_o(t, n, o=0): return 0xF9000000 | ((o // 8) << 10) | (n << 5) | t
def ldr_w_o(t, n, o=0): return 0xB9400000 | ((o // 4) << 10) | (n << 5) | t
def str_w_o(t, n, o=0): return 0xB9000000 | ((o // 4) << 10) | (n << 5) | t
def ldr_w_r(t, n, m): return 0xB8606800 | (m << 16) | (n << 5) | t
def str_b_o(t, n, o=0): return 0x39000000 | (o << 10) | (n << 5) | t
def ldrsb_o(t, n, o=0): return 0x39800000 | (o << 10) | (n << 5) | t
def ldr_s_o(t, n, o=0): return 0xBD400000 | ((o // 4) << 10) | (n << 5) | t
def str_s_o(t, n, o=0): return 0xBD000000 | ((o // 4) << 10) | (n << 5) | t
def ldr_d_o(t, n, o=0): return 0xFD400000 | ((o // 8) << 10) | (n << 5) | t
def str_d_o(t, n, o=0): return 0xFD000000 | ((o // 8) << 10) | (n << 5) | t
def ldr_h_o(t, n, o=0): return 0x7D400000 | ((o // 2) << 10) | (n << 5) | t
def ldr_q_o(t, n, o=0): return 0x3DC00000 | ((o // 16) << 10) | (n << 5) | t
def str_q_o(t, n, o=0): return 0x3D800000 | ((o // 16) << 10) | (n << 5) | t
def ldp_q(t1, t2, n, o=0): return 0xAD400000 | (((o // 16) & 0x7F) << 15) | (t2 << 10) | (n << 5) | t1
def ldnp_q(t1, t2, n, o=0): return 0xAC400000 | (((o // 16) & 0x7F) << 15) | (t2 << 10) | (n << 5) | t1
def stp_x(t1, t2, n, o=0): return 0xA9000000 | (((o // 8) & 0x7F) << 15) | (t2 << 10) | (n << 5) | t1
def ldp_x(t1, t2, n, o=0): return 0xA9400000 | (((o // 8) & 0x7F) << 15) | (t2 << 10) | (n << 5) | t1
def stp_pre(t1, t2, n, o): return 0xA9800000 | (((o // 8) & 0x7F) << 15) | (t2 << 10) | (n << 5) | t1
def ldp_post(t1, t2, n, o): return 0xA8C00000 | (((o // 8) & 0x7F) << 15) | (t2 << 10) | (n << 5) | t1
def mul_x(d, n, m): return 0x9B007C00 | (m << 16) | (n << 5) | d
def udiv_x(d, n, m): return 0x9AC00800 | (m << 16) | (n << 5) | d
def lsl_i(d, n, s): return 0xD3400000 | (((64 - s) & 63) << 16) | ((63 - s) << 10) | (n << 5) | d
def lsr_i(d, n, s): return 0xD340FC00 | (s << 16) | (n << 5) | d
def lsl_w_i(d, n, s): return 0x53000000 | (((32 - s) & 31) << 16) | ((31 - s) << 10) | (n << 5) | d
def subs_i(d, n, imm): return 0xF1000000 | (imm << 10) | (n << 5) | d
def and_i3(d, n): return 0x92400400 | (n << 5) | d
def prfm_keep(n, off=0): return 0xF9800000 | ((off // 8) << 10) | (n << 5)
def eor16(d, n, m): return 0x6E201C00 | (m << 16) | (n << 5) | d
def bsl_16b(d, n, m): return 0x6E601C00 | (m << 16) | (n << 5) | d
def sdot(d, n, m): return 0x4E809400 | (m << 16) | (n << 5) | d
def add4s(d, n, m): return 0x4EA08400 | (m << 16) | (n << 5) | d
def addv_s(d, n): return 0x4EB1B800 | (n << 5) | d
def faddp4s(d, n, m): return 0x6E20D400 | (m << 16) | (n << 5) | d
def faddps(d, n): return 0x7E30D800 | (n << 5) | d
def fadd4s(d, n, m): return 0x4E20D400 | (m << 16) | (n << 5) | d
def fsub4s(d, n, m): return 0x4EA0D400 | (m << 16) | (n << 5) | d
def fmul4s(d, n, m): return 0x6E20DC00 | (m << 16) | (n << 5) | d
def fdiv4s(d, n, m): return 0x6E20FC00 | (m << 16) | (n << 5) | d
def fneg4s(d, n): return 0x6EA0F800 | (n << 5) | d
def frintn4s(d, n): return 0x4E218800 | (n << 5) | d
def fcvtzs4s(d, n): return 0x4EA1B800 | (n << 5) | d
def shl4s_23(d, n): return 0x4F375400 | (n << 5) | d
def fcmgt4s(d, n, m): return 0x6EA0E400 | (m << 16) | (n << 5) | d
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
def fneg_s(d, n): return 0x1E214000 | (n << 5) | d
def fcmp_s(n, m): return 0x1E202000 | (m << 16) | (n << 5)
def fcmp0_s(n): return 0x1E202008 | (n << 5)
def fcvt_ds(d, n): return 0x1E22C000 | (n << 5) | d
def fadd_d(d, n, m): return 0x1E602800 | (m << 16) | (n << 5) | d
def fsub_d(d, n, m): return 0x1E603800 | (m << 16) | (n << 5) | d
def fmul_d(d, n, m): return 0x1E600800 | (m << 16) | (n << 5) | d
def fdiv_d(d, n, m): return 0x1E601800 | (m << 16) | (n << 5) | d
def scvtf_dx(d, n): return 0x9E620000 | (n << 5) | d
def fmov_xd(d, n): return 0x9E660000 | (n << 5) | d
def fmov_dx(d, n): return 0x9E670000 | (n << 5) | d
def dup4s_const(a, vreg, fval, tmp=16):
    load_imm(a, tmp, f32_bits(fval)); a.e(dup4s_w(vreg, tmp))

def fcvtl2_4s(d, n): return 0x4E217800 | (n << 5) | d

def build_elf(meta, jp8_path, rope_path, in_path, out_path, elf_path, mode="s64", act_g64=False, max_ctx=256, tok_f16_path=None, emb_f16=False, lm_f16=False):
    n_layer = meta["n_layer"]
    d = meta["d"]
    d_ff = meta["d_ff"]
    n_h = meta["n_h"]
    n_kv = meta["n_kv"]
    hd = meta["hd"]
    kv_dim = n_kv * hd
    vocab = meta["vocab"]
    eps = meta["eps"]
    row_sc = (mode == "row")
    assert d % 64 == 0 and d_ff % 64 == 0 and hd == 64 and n_h % n_kv == 0
    gqa_grp = n_h // n_kv
    max_ng = d_ff // 64
    sc_per_tok = max_ng if act_g64 else 1

    ts = meta["tensors"]
    def toff(name): return ts[name]["off"] - 64
    raw_data_sz = max((t["off"] - 64) + t["len"] for t in ts.values())
    data_sz = (raw_data_sz + 4095) // 4096 * 4096

    def aln(o, a_=64): return (o + a_ - 1) // a_ * a_
    p = data_sz
    B_MAX, MAX_CTX = 8, max_ctx
    OFF_X     = p; p = aln(p + B_MAX * d * 4)
    OFF_H     = p; p = aln(p + B_MAX * d * 4)
    OFF_XQ    = p; p = aln(p + B_MAX * d_ff)
    OFF_XSC   = p; p = aln(p + B_MAX * sc_per_tok * 4)
    OFF_Q     = p; p = aln(p + B_MAX * d * 4)
    OFF_K     = p; p = aln(p + B_MAX * kv_dim * 4)
    OFF_V     = p; p = aln(p + B_MAX * kv_dim * 4)
    OFF_O     = p; p = aln(p + B_MAX * d * 4)
    OFF_GATE  = p; p = aln(p + B_MAX * d_ff * 4)
    OFF_UP    = p; p = aln(p + B_MAX * d_ff * 4)
    OFF_LOG   = p; p = aln(p + B_MAX * vocab * 4)
    OFF_KC    = p; p = aln(p + n_layer * MAX_CTX * kv_dim * 4)
    OFF_VC    = p; p = aln(p + n_layer * MAX_CTX * kv_dim * 4)
    OFF_ATT   = p; p = aln(p + MAX_CTX * 4)
    OFF_COS   = p; p = aln(p + MAX_CTX * (hd // 2) * 4)
    OFF_SIN   = p; p = aln(p + MAX_CTX * (hd // 2) * 4)
    OFF_INBUF = p; p = aln(p + 1024 * 1024)
    OFF_OUTB  = p; p = aln(p + 1024 * 1024)
    OFF_TS0   = p; p = aln(p + 32)
    OFF_TS1   = p; p = aln(p + 32)
    use_f16_tok = bool(tok_f16_path and (emb_f16 or lm_f16))
    OFF_TOKF16 = p
    if use_f16_tok:
        p = aln(p + vocab * d * 2)
    TOTAL_SZ  = aln(p, 4096)

    ltab = bytearray()
    for l in range(n_layer):
        for k in [
            f"l{l}.an", f"l{l}.fn",
            f"l{l}.wq_q", f"l{l}.wq_s", f"l{l}.wk_q", f"l{l}.wk_s",
            f"l{l}.wv_q", f"l{l}.wv_s", f"l{l}.wo_q", f"l{l}.wo_s",
            f"l{l}.wg_q", f"l{l}.wg_s", f"l{l}.wu_q", f"l{l}.wu_s",
            f"l{l}.wd_q", f"l{l}.wd_s",
        ]:
            ltab += struct.pack("<Q", toff(k))

    def pack_cstr(s):
        b = s.encode("utf-8") + b"\x00"
        return b + b"\x00" * ((8 - len(b) % 8) % 8)

    a = A.Asm()
    adr_list = []
    def adr_label(rd, lab):
        adr_list.append((len(a.w), lab, rd))
        a.e(0x10000000 | rd)

    # 1. mmap anonymous arena
    a.e(A.movz(0, 0)); load_imm(a, 1, TOTAL_SZ); a.e(A.movz(2, 3)); a.e(A.movz(3, 0x22))
    a.e(movn(4, 0)); a.e(A.movz(5, 0)); a.e(A.movz(8, 222)); a.e(A.SVC)
    a.e(A.cmp_i(0, 0)); a.bcond(11, "die_mmap")
    a.e(A.mov(28, 0))

    # 2. Load jp8 weights skipping 64-byte header
    adr_label(1, "ro_jp8"); a.e(A.mov(2, 28)); load_imm(a, 3, raw_data_sz); a.e(A.movz(4, 64))
    a.bl("fn_read_file_off")
    load_imm(a, 1, raw_data_sz); a.e(A.cmp_r(0, 1)); a.bcond(1, "die_jp8")

    # 3. Load RoPE table
    adr_label(1, "ro_rope"); load_imm(a, 2, OFF_COS); a.e(A.add_r(2, 2, 28))
    load_imm(a, 3, MAX_CTX * (hd // 2) * 4 * 2); a.e(A.movz(4, 0))
    a.bl("fn_read_file_off")
    load_imm(a, 1, MAX_CTX * (hd // 2) * 4 * 2); a.e(A.cmp_r(0, 1)); a.bcond(1, "die_rope")
    if use_f16_tok:
        adr_label(1, "ro_tokf16"); load_imm(a, 2, OFF_TOKF16); a.e(A.add_r(2, 2, 28))
        load_imm(a, 3, vocab * d * 2); a.e(A.movz(4, 0))
        a.bl("fn_read_file_off")
        load_imm(a, 1, vocab * d * 2); a.e(A.cmp_r(0, 1)); a.bcond(1, "die_rope")

    # 4. Load input command file
    adr_label(1, "ro_in"); load_imm(a, 2, OFF_INBUF); a.e(A.add_r(2, 2, 28))
    load_imm(a, 3, 1024 * 1024); a.e(A.movz(4, 0))
    a.bl("fn_read_file_off")
    a.e(A.cmp_i(0, 8)); a.bcond(11, "die_in")

    load_imm(a, 19, OFF_INBUF); a.e(A.add_r(19, 19, 28))
    load_imm(a, 20, OFF_OUTB);  a.e(A.add_r(20, 20, 28))
    a.e(ldr_w_o(0, 19, 0))
    a.e(A.cmp_i(0, 0)); a.bcond(0, "do_mode0")
    a.e(A.cmp_i(0, 1)); a.bcond(0, "do_mode1")
    a.e(A.cmp_i(0, 2)); a.bcond(0, "do_mode2")
    a.e(A.cmp_i(0, 3)); a.bcond(0, "do_mode3")
    a.b("die_mode")

    # MODE 0: last-token logits
    a.label("do_mode0")
    a.e(ldr_w_o(21, 19, 4)); a.e(A.add_i(22, 19, 8)); a.e(A.movz(23, 0))
    a.label("m0_lp")
    a.e(A.sub_r(24, 21, 23)); a.cbz(24, "m0_done")
    a.e(A.cmp_i(24, 8)); a.bcond(3, "m0_lt8"); a.e(A.movz(24, 8))
    a.label("m0_lt8")
    a.e(A.add_r(25, 23, 24)); a.e(A.cmp_r(25, 21)); a.e(A.movz(3, 0)); a.bcond(1, "m0_nl"); a.e(A.movz(3, 1))
    a.label("m0_nl")
    a.e(lsl_i(4, 23, 2)); a.e(A.add_r(0, 22, 4)); a.e(A.mov(1, 23)); a.e(A.mov(2, 24)); a.e(A.mov(26, 3))
    a.bl("fn_forward")
    a.e(A.add_r(23, 23, 24)); a.cbz(26, "m0_lp")
    a.e(subs_i(24, 24, 1)); load_imm(a, 5, vocab * 4); a.e(mul_x(5, 24, 5))
    load_imm(a, 2, OFF_LOG); a.e(A.add_r(2, 2, 28)); a.e(A.add_r(2, 2, 5))
    adr_label(1, "ro_out"); load_imm(a, 3, vocab * 4); a.bl("fn_write_file")
    a.label("m0_done"); a.b("exit_ok")

    # MODE 1: WikiText-2 PPL
    a.label("do_mode1")
    a.e(ldr_w_o(21, 19, 4)); a.e(ldr_w_o(22, 19, 8)); a.e(A.add_i(23, 19, 12))
    a.e(A.movz(24, 0)); a.e(A.mov(27, 20))
    a.label("m1_ch")
    a.e(A.cmp_r(24, 21)); a.bcond(2, "m1_done")
    a.e(str_o(31, 27, 0)); a.e(str_o(31, 27, 8)); a.e(str_o(31, 27, 16))
    a.e(mul_x(25, 24, 22)); a.e(lsl_i(25, 25, 2)); a.e(A.add_r(25, 23, 25))
    a.e(A.movz(26, 0))
    a.label("m1_pos")
    a.e(A.cmp_r(26, 22)); a.bcond(2, "m1_ch_end")
    a.e(lsl_i(4, 26, 2)); a.e(A.add_r(0, 25, 4)); a.e(A.mov(1, 26)); a.e(A.movz(2, 8))
    a.e(A.movz(3, 0)); a.e(A.cmp_i(26, 120)); a.bcond(3, "m1_nol"); a.e(A.movz(3, 1))
    a.label("m1_nol")
    a.bl("fn_forward")
    a.e(A.cmp_i(26, 120)); a.bcond(3, "m1_next")
    a.e(stp_pre(24, 25, 31, -16)); a.e(A.movz(24, 0))
    a.label("m1_t")
    a.e(A.add_r(4, 26, 24)); a.e(A.cmp_i(4, 127)); a.bcond(11, "m1_tn"); a.e(A.cmp_i(4, 255)); a.bcond(2, "m1_tn")
    a.e(A.add_i(5, 4, 1)); a.e(lsl_i(5, 5, 2)); a.e(ldr_o(25, 31, 8)); a.e(ldr_w_r(1, 25, 5))
    load_imm(a, 6, vocab * 4); a.e(mul_x(6, 24, 6))
    load_imm(a, 0, OFF_LOG); a.e(A.add_r(0, 0, 28)); a.e(A.add_r(0, 0, 6))
    a.bl("fn_nll_f64")
    a.e(ldr_d_o(1, 27, 0)); a.e(fadd_d(1, 1, 0)); a.e(str_d_o(1, 27, 0))
    a.e(fmul_d(2, 0, 0)); a.e(ldr_d_o(1, 27, 8)); a.e(fadd_d(1, 1, 2)); a.e(str_d_o(1, 27, 8))
    a.e(ldr_o(4, 27, 16)); a.e(A.add_i(4, 4, 1)); a.e(str_o(4, 27, 16))
    a.label("m1_tn")
    a.e(A.add_i(24, 24, 1)); a.e(A.cmp_i(24, 8)); a.bcond(3, "m1_t")
    a.e(ldp_post(24, 25, 31, 16))
    a.label("m1_next")
    a.e(A.add_i(26, 26, 8)); a.b("m1_pos")
    a.label("m1_ch_end")
    a.e(A.add_i(27, 27, 24)); a.e(A.add_i(24, 24, 1)); a.b("m1_ch")
    a.label("m1_done")
    adr_label(1, "ro_out"); a.e(A.mov(2, 20)); a.e(A.sub_r(3, 27, 20)); a.bl("fn_write_file")
    a.b("exit_ok")

    # MODE 2: tg benchmark
    a.label("do_mode2")
    a.e(ldr_w_o(21, 19, 4)); a.e(ldr_w_o(22, 19, 8)); a.e(A.add_i(23, 19, 12)); a.e(A.movz(24, 0))
    a.label("m2_pf")
    a.e(A.sub_r(25, 21, 24)); a.cbz(25, "m2_pf_done")
    a.e(A.cmp_i(25, 8)); a.bcond(3, "m2_p8"); a.e(A.movz(25, 8))
    a.label("m2_p8")
    a.e(A.add_r(26, 24, 25)); a.e(A.cmp_r(26, 21)); a.e(A.movz(3, 0)); a.bcond(1, "m2_pnl"); a.e(A.movz(3, 1))
    a.label("m2_pnl")
    a.e(lsl_i(4, 24, 2)); a.e(A.add_r(0, 23, 4)); a.e(A.mov(1, 24)); a.e(A.mov(2, 25))
    a.e(A.mov(27, 25)); a.bl("fn_forward")
    a.e(A.add_r(24, 24, 27)); a.b("m2_pf")
    a.label("m2_pf_done")
    a.e(subs_i(27, 27, 1)); load_imm(a, 5, vocab * 4); a.e(mul_x(5, 27, 5))
    load_imm(a, 0, OFF_LOG); a.e(A.add_r(0, 0, 28)); a.e(A.add_r(0, 0, 5))
    a.bl("fn_argmax"); a.e(A.mov(25, 0))
    a.e(A.movz(0, 1)); load_imm(a, 1, OFF_TS0); a.e(A.add_r(1, 1, 28)); a.e(A.movz(8, 113)); a.e(A.SVC)
    a.e(A.movz(26, 0)); a.e(A.add_i(27, 20, 8))
    a.label("m2_tg")
    a.e(A.cmp_r(26, 22)); a.bcond(2, "m2_tg_done")
    a.e(str_w_o(25, 27, 0))
    a.e(A.mov(0, 27)); a.e(A.mov(1, 24)); a.e(A.movz(2, 1)); a.e(A.movz(3, 1))
    a.bl("fn_forward")
    load_imm(a, 0, OFF_LOG); a.e(A.add_r(0, 0, 28))
    a.bl("fn_argmax"); a.e(A.mov(25, 0))
    a.e(A.add_i(27, 27, 4)); a.e(A.add_i(24, 24, 1)); a.e(A.add_i(26, 26, 1)); a.b("m2_tg")
    a.label("m2_tg_done")
    a.e(A.movz(0, 1)); load_imm(a, 1, OFF_TS1); a.e(A.add_r(1, 1, 28)); a.e(A.movz(8, 113)); a.e(A.SVC)
    load_imm(a, 4, OFF_TS0); a.e(A.add_r(4, 4, 28)); load_imm(a, 5, OFF_TS1); a.e(A.add_r(5, 5, 28))
    a.e(ldr_o(6, 5, 0)); a.e(ldr_o(7, 4, 0)); a.e(A.sub_r(6, 6, 7))
    load_imm(a, 8, 1000000000); a.e(mul_x(6, 6, 8))
    a.e(ldr_o(7, 5, 8)); a.e(A.add_r(6, 6, 7)); a.e(ldr_o(7, 4, 8)); a.e(A.sub_r(6, 6, 7))
    a.e(str_o(6, 20, 0))
    adr_label(1, "ro_out"); a.e(A.mov(2, 20)); a.e(A.sub_r(3, 27, 20)); a.bl("fn_write_file")
    a.b("exit_ok")

    # MODE 3: pp benchmark
    a.label("do_mode3")
    a.e(ldr_w_o(21, 19, 4)); a.e(ldr_w_o(22, 19, 8)); a.e(A.add_i(23, 19, 12))
    a.e(A.movz(0, 1)); load_imm(a, 1, OFF_TS0); a.e(A.add_r(1, 1, 28)); a.e(A.movz(8, 113)); a.e(A.SVC)
    a.e(A.movz(24, 0))
    a.label("m3_lp")
    a.e(A.cmp_r(24, 22)); a.bcond(2, "m3_done")
    a.e(A.mov(0, 23)); a.e(A.movz(1, 0)); a.e(A.mov(2, 21)); a.e(A.movz(3, 1))
    a.bl("fn_forward")
    a.e(A.add_i(24, 24, 1)); a.b("m3_lp")
    a.label("m3_done")
    a.e(A.movz(0, 1)); load_imm(a, 1, OFF_TS1); a.e(A.add_r(1, 1, 28)); a.e(A.movz(8, 113)); a.e(A.SVC)
    load_imm(a, 4, OFF_TS0); a.e(A.add_r(4, 4, 28)); load_imm(a, 5, OFF_TS1); a.e(A.add_r(5, 5, 28))
    a.e(ldr_o(6, 5, 0)); a.e(ldr_o(7, 4, 0)); a.e(A.sub_r(6, 6, 7))
    load_imm(a, 8, 1000000000); a.e(mul_x(6, 6, 8))
    a.e(ldr_o(7, 5, 8)); a.e(A.add_r(6, 6, 7)); a.e(ldr_o(7, 4, 8)); a.e(A.sub_r(6, 6, 7))
    a.e(str_o(6, 20, 0))
    load_imm(a, 0, OFF_LOG); a.e(A.add_r(0, 0, 28)); a.e(ldr_w_o(7, 0, 0)); a.e(str_o(7, 20, 8))
    adr_label(1, "ro_out"); a.e(A.mov(2, 20)); a.e(A.movz(3, 16)); a.bl("fn_write_file")
    a.b("exit_ok")

    for lab, code in [("exit_ok", 0), ("die_mmap", 11), ("die_jp8", 12), ("die_rope", 13), ("die_in", 14), ("die_mode", 15)]:
        a.label(lab); a.e(A.movz(0, code)); a.e(A.movz(8, 93)); a.e(A.SVC)

    # fn_read_file_off
    a.label("fn_read_file_off")
    a.e(stp_pre(29, 30, 31, -48)); a.e(stp_x(19, 20, 31, 16)); a.e(str_o(21, 31, 32))
    a.e(A.mov(19, 2)); a.e(A.mov(20, 3)); a.e(A.mov(21, 4))
    a.e(movn(0, 99)); a.e(A.movz(2, 0)); a.e(A.movz(3, 0)); a.e(A.movz(8, 56)); a.e(A.SVC)
    a.e(A.cmp_i(0, 0)); a.bcond(11, "rf_err")
    a.e(A.mov(29, 0)); a.cbz(21, "rf_ns")
    a.e(A.mov(0, 29)); a.e(A.mov(1, 21)); a.e(A.movz(2, 0)); a.e(A.movz(8, 62)); a.e(A.SVC)
    a.label("rf_ns"); a.e(A.movz(21, 0))
    a.label("rf_lp")
    a.e(A.sub_r(2, 20, 21)); a.cbz(2, "rf_done")
    a.e(A.mov(0, 29)); a.e(A.add_r(1, 19, 21)); a.e(A.movz(8, 63)); a.e(A.SVC)
    a.cbz(0, "rf_done"); a.e(A.cmp_i(0, 0)); a.bcond(11, "rf_err")
    a.e(A.add_r(21, 21, 0)); a.b("rf_lp")
    a.label("rf_done")
    a.e(A.mov(0, 29)); a.e(A.movz(8, 57)); a.e(A.SVC); a.e(A.mov(0, 21))
    a.e(ldr_o(21, 31, 32)); a.e(ldp_x(19, 20, 31, 16)); a.e(ldp_post(29, 30, 31, 48)); a.e(A.RET)
    a.label("rf_err"); a.e(A.movz(0, 21)); a.e(A.movz(8, 93)); a.e(A.SVC)

    # fn_write_file
    a.label("fn_write_file")
    a.e(stp_pre(29, 30, 31, -48)); a.e(stp_x(19, 20, 31, 16)); a.e(str_o(21, 31, 32))
    a.e(A.mov(19, 2)); a.e(A.mov(20, 3))
    a.e(movn(0, 99)); load_imm(a, 2, 577); load_imm(a, 3, 420); a.e(A.movz(8, 56)); a.e(A.SVC)
    a.e(A.cmp_i(0, 0)); a.bcond(11, "wf_err")
    a.e(A.mov(29, 0)); a.e(A.movz(21, 0))
    a.label("wf_lp")
    a.e(A.sub_r(2, 20, 21)); a.cbz(2, "wf_done")
    a.e(A.mov(0, 29)); a.e(A.add_r(1, 19, 21)); a.e(A.movz(8, 64)); a.e(A.SVC)
    a.e(A.cmp_i(0, 0)); a.bcond(11, "wf_err")
    a.e(A.add_r(21, 21, 0)); a.b("wf_lp")
    a.label("wf_done")
    a.e(A.mov(0, 29)); a.e(A.movz(8, 57)); a.e(A.SVC)
    a.e(ldr_o(21, 31, 32)); a.e(ldp_x(19, 20, 31, 16)); a.e(ldp_post(29, 30, 31, 48)); a.e(A.RET)
    a.label("wf_err"); a.e(A.movz(0, 22)); a.e(A.movz(8, 93)); a.e(A.SVC)

    # fn_exp_s (for NLL & GQA scalar exp)
    a.label("fn_exp_s")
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

    # fn_silu_mul_4s(gate_ptr=x0, up_ptr=x1, n=x2) — 4-wide NEON SiLU * up!
    a.label("fn_silu_mul_4s")
    dup4s_const(a, 16, -88.0); dup4s_const(a, 17, 88.0)
    dup4s_const(a, 18, 1.4426950408889634)
    dup4s_const(a, 19, 0.693359375); dup4s_const(a, 20, -2.12194440e-4)
    dup4s_const(a, 21, 1.38888889e-3); dup4s_const(a, 22, 8.33333333e-3)
    dup4s_const(a, 23, 4.16666667e-2); dup4s_const(a, 24, 1.66666667e-1)
    dup4s_const(a, 25, 0.5); dup4s_const(a, 26, 1.0)
    load_imm(a, 16, 127); a.e(dup4s_w(27, 16))
    a.e(lsr_i(2, 2, 2))
    a.label("sm_lp")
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
    a.e(fmul4s(0, 3, 4))
    a.e(fadd4s(0, 0, 26)); a.e(fdiv4s(0, 6, 0))
    a.e(ldr_q_o(1, 1, 0)); a.e(fmul4s(0, 0, 1)); a.e(str_q_o(0, 0, 0))
    a.e(A.add_i(0, 0, 16)); a.e(A.add_i(1, 1, 16)); a.e(subs_i(2, 2, 1)); a.bcond(1, "sm_lp")
    a.e(A.RET)

    # fn_argmax (4-wide NEON lane tracking, exact tie-breaking lower index!)
    a.label("fn_argmax")
    a.e(ldr_q_o(0, 0, 0))
    # Initialize v1 = {0, 1, 2, 3}
    a.e(A.movz(1, 0)); a.e(0x4E040C00 | (1 << 5) | 1)  # dup v1.4s, w1
    for i in range(4):
        a.e(A.movz(1, i)); a.e(0x4E041C00 | (i << 19) | (1 << 5) | 1)  # ins v1.s[i], w1
    a.e(A.movz(1, 4)); a.e(dup4s_w(2, 1))  # cur_idx = {4,5,6,7}? add {4,4,4,4}
    a.e(add4s(2, 1, 2))
    a.e(A.movz(1, 4)); a.e(dup4s_w(3, 1))  # step = {4,4,4,4}
    a.e(A.add_i(0, 0, 16))
    load_imm(a, 3, (vocab // 4) - 1)
    a.label("am4_lp")
    a.e(ldr_q_o(4, 0, 0))
    a.e(fcmgt4s(5, 4, 0))   # mask = cur > best
    a.e(0x4EA51CA6)         # orr v6.16b, v5.16b, v5.16b (copy mask)
    a.e(bsl_16b(5, 4, 0))   # v5 = mask ? cur : best
    a.e(0x4EA51CA0)         # mov v0.16b, v5.16b
    a.e(bsl_16b(6, 2, 1))   # v6 = mask ? cur_idx : best_idx
    a.e(0x4EA61CC1)         # mov v1.16b, v6.16b
    a.e(add4s(2, 2, 3))
    a.e(A.add_i(0, 0, 16)); a.e(subs_i(3, 3, 1)); a.bcond(1, "am4_lp")
    # Horizontal reduce 4 lanes (tie -> lower index); keep v0 & v1 intact by using s6 for best_val!
    a.e(umov_w(4, 0, 0)); a.e(fmov_sw(6, 4))
    a.e(umov_w(0, 1, 0))
    for ln in range(1, 4):
        a.e(umov_w(4, 0, ln)); a.e(fmov_sw(4, 4))
        a.e(umov_w(5, 1, ln))
        a.e(fcmp_s(4, 6)); a.bcond(13, f"am4_s{ln}")
        a.bcond(1, f"am4_t{ln}")
        a.e(A.cmp_r(5, 0)); a.bcond(2, f"am4_s{ln}")
        a.label(f"am4_t{ln}"); a.e(mov_s(6, 4)); a.e(A.mov(0, 5))
        a.label(f"am4_s{ln}")
    a.e(A.RET)

    # fn_nll_f64
    a.label("fn_nll_f64")
    a.e(stp_pre(29, 30, 31, -32)); a.e(stp_x(19, 20, 31, 16))
    a.e(A.mov(19, 0)); a.e(A.mov(20, 1))
    a.e(ldr_s_o(6, 19, 0)); a.e(A.mov(2, 19)); load_imm(a, 3, vocab)
    a.label("nl_m")
    a.e(ldr_s_o(1, 2, 0)); a.e(fmax_s(6, 6, 1)); a.e(A.add_i(2, 2, 4)); a.e(subs_i(3, 3, 1)); a.bcond(1, "nl_m")
    a.e(fmov_dx(7, 31)); a.e(A.mov(2, 19)); load_imm(a, 3, vocab)
    a.label("nl_e")
    a.e(ldr_s_o(0, 2, 0)); a.e(fsub_s(0, 0, 6)); a.bl("fn_exp_s")
    a.e(fcvt_ds(0, 0)); a.e(fadd_d(7, 7, 0)); a.e(A.add_i(2, 2, 4)); a.e(subs_i(3, 3, 1)); a.bcond(1, "nl_e")
    a.e(fmov_xd(4, 7)); a.e(lsr_i(5, 4, 52)); a.e(subs_i(5, 5, 1023))
    load_imm(a, 6, 0x000FFFFFFFFFFFFF); a.e(0x8A060084)
    load_imm(a, 6, 0x3FF0000000000000); a.e(0xAA060084)
    a.e(fmov_dx(0, 4)); mov_f64(a, 1, 1.0, 16)
    a.e(fsub_d(2, 0, 1)); a.e(fadd_d(3, 0, 1)); a.e(fdiv_d(2, 2, 3)); a.e(fmul_d(3, 2, 2))
    mov_f64(a, 4, 1.0 / 11.0, 16)
    for k in (9.0, 7.0, 5.0, 3.0, 1.0):
        a.e(fmul_d(4, 4, 3)); mov_f64(a, 5, 1.0 / k, 16); a.e(fadd_d(4, 4, 5))
    a.e(fmul_d(4, 4, 2)); mov_f64(a, 5, 2.0, 16); a.e(fmul_d(4, 4, 5))
    a.e(scvtf_dx(5, 5)); mov_f64(a, 0, 0.6931471805599453, 16); a.e(fmul_d(5, 5, 0)); a.e(fadd_d(4, 4, 5))
    a.e(fcvt_ds(0, 6)); a.e(fadd_d(4, 4, 0))
    a.e(lsl_i(5, 20, 2)); a.e(A.add_r(5, 19, 5)); a.e(ldr_s_o(0, 5, 0)); a.e(fcvt_ds(0, 0))
    a.e(fsub_d(0, 4, 0))
    a.e(ldp_x(19, 20, 31, 16)); a.e(ldp_post(29, 30, 31, 32)); a.e(A.RET)

    # fn_rmsnorm
    a.label("fn_rmsnorm")
    a.e(eor16(0, 0, 0)); a.e(lsr_i(4, 3, 2)); a.e(A.mov(5, 0)); a.e(A.mov(6, 4))
    a.label("rn_s1")
    a.e(ldr_q_o(1, 5, 0)); a.e(fmla4s(0, 1, 1)); a.e(A.add_i(5, 5, 16)); a.e(subs_i(6, 6, 1)); a.bcond(1, "rn_s1")
    a.e(faddp4s(0, 0, 0)); a.e(faddps(0, 0))
    a.e(scvtf_sw(1, 3)); a.e(fdiv_s(0, 0, 1))
    mov_f32(a, 2, eps, 16); a.e(fadd_s(0, 0, 2))
    a.e(fsqrt_s(0, 0)); mov_f32(a, 2, 1.0, 16); a.e(fdiv_s(7, 2, 0)); a.e(dup4s_e0(7, 7))
    a.e(A.mov(5, 0)); a.e(A.mov(6, 1)); a.e(A.mov(7, 2))
    a.label("rn_s2")
    a.e(ldr_q_o(1, 5, 0)); a.e(ldr_q_o(2, 6, 0)); a.e(fmul4s(1, 1, 7)); a.e(fmul4s(1, 1, 2)); a.e(str_q_o(1, 7, 0))
    a.e(A.add_i(5, 5, 16)); a.e(A.add_i(6, 6, 16)); a.e(A.add_i(7, 7, 16)); a.e(subs_i(4, 4, 1)); a.bcond(1, "rn_s2")
    a.e(A.RET)

    # fn_quant_i8(x=x0, xq=x1, xsc=x2, n=x3) — supports per-token OR per-group-64!
    a.label("fn_quant_i8")
    if act_g64:
        a.e(lsr_i(8, 3, 6))  # ng = n // 64
        dup4s_const(a, 5, 127.0); dup4s_const(a, 6, -127.0)
        a.label("qg_lp")
        a.e(eor16(0, 0, 0))
        for i in range(16): a.e(ldr_q_o(1, 0, i * 16)); a.e(fabs4s(1, 1)); a.e(fmax4s(0, 0, 1))
        a.e(fmaxv_4s(0, 0)); a.e(fcmp0_s(0)); a.bcond(0, "qg_z")
        mov_f32(a, 1, 127.0, 16); a.e(fdiv_s(4, 0, 1)); a.e(fdiv_s(7, 1, 0)); a.b("qg_go")
        a.label("qg_z"); mov_f32(a, 4, 1.0, 16); a.e(fmov_sw(7, 31))
        a.label("qg_go")
        a.e(str_s_o(4, 2, 0)); a.e(A.add_i(2, 2, 4)); a.e(dup4s_e0(7, 7))
        for i in range(16):
            a.e(ldr_q_o(1, 0, i * 16)); a.e(fmul4s(1, 1, 7)); a.e(fmin4s(1, 1, 5)); a.e(fmax4s(1, 1, 6)); a.e(fcvtns4s(1, 1))
            for k in range(4): a.e(umov_w(7, 1, k)); a.e(str_b_o(7, 1, i * 4 + k))
        a.e(A.add_i(0, 0, 256)); a.e(A.add_i(1, 1, 64)); a.e(subs_i(8, 8, 1)); a.bcond(1, "qg_lp")
        a.e(A.RET)
    else:
        a.e(eor16(0, 0, 0)); a.e(lsr_i(4, 3, 2)); a.e(A.mov(5, 0)); a.e(A.mov(6, 4))
        a.label("qi_m")
        a.e(ldr_q_o(1, 5, 0)); a.e(fabs4s(1, 1)); a.e(fmax4s(0, 0, 1)); a.e(A.add_i(5, 5, 16)); a.e(subs_i(6, 6, 1)); a.bcond(1, "qi_m")
        a.e(fmaxv_4s(0, 0)); a.e(fcmp0_s(0)); a.bcond(0, "qi_z")
        mov_f32(a, 1, 127.0, 16); a.e(fdiv_s(2, 0, 1)); a.e(fdiv_s(7, 1, 0)); a.b("qi_go")
        a.label("qi_z"); mov_f32(a, 2, 1.0, 16); a.e(fmov_sw(7, 31))
        a.label("qi_go")
        a.e(str_s_o(2, 2, 0)); a.e(dup4s_e0(7, 7))
        dup4s_const(a, 5, 127.0); dup4s_const(a, 6, -127.0)
        a.e(A.mov(5, 0)); a.e(A.mov(6, 1))
        a.label("qi_q")
        a.e(ldr_q_o(1, 5, 0)); a.e(fmul4s(1, 1, 7)); a.e(fmin4s(1, 1, 5)); a.e(fmax4s(1, 1, 6)); a.e(fcvtns4s(1, 1))
        for k in range(4): a.e(umov_w(7, 1, k)); a.e(str_b_o(7, 6, k))
        a.e(A.add_i(5, 5, 16)); a.e(A.add_i(6, 6, 4)); a.e(subs_i(4, 4, 1)); a.bcond(1, "qi_q")
        a.e(A.RET)

    # fn_quant_batch(x=x0, k=x1, B=x2)
    a.label("fn_quant_batch")
    a.e(stp_pre(29, 30, 31, -48)); a.e(stp_x(19, 20, 31, 16)); a.e(stp_x(21, 22, 31, 32))
    a.e(A.mov(19, 0)); a.e(A.mov(20, 1)); a.e(A.mov(21, 2)); a.e(A.movz(22, 0))
    a.label("qb_lp")
    a.e(mul_x(4, 22, 20)); a.e(lsl_i(5, 4, 2)); a.e(A.add_r(0, 19, 5))
    load_imm(a, 1, OFF_XQ); a.e(A.add_r(1, 1, 28)); a.e(A.add_r(1, 1, 4))
    load_imm(a, 2, OFF_XSC); a.e(A.add_r(2, 2, 28))
    if act_g64:
        a.e(lsr_i(5, 20, 6)); a.e(mul_x(5, 22, 5)); a.e(lsl_i(5, 5, 2)); a.e(A.add_r(2, 2, 5))
    else:
        a.e(lsl_i(5, 22, 2)); a.e(A.add_r(2, 2, 5))
    a.e(A.mov(3, 20)); a.bl("fn_quant_i8")
    a.e(A.add_i(22, 22, 1)); a.e(A.cmp_r(22, 21)); a.bcond(3, "qb_lp")
    a.e(ldp_x(21, 22, 31, 32)); a.e(ldp_x(19, 20, 31, 16)); a.e(ldp_post(29, 30, 31, 48)); a.e(A.RET)

    # fn_rope
    a.label("fn_rope")
    a.label("rp_h")
    a.e(A.mov(4, 2)); a.e(A.mov(5, 3)); load_imm(a, 6, hd // 2)
    a.label("rp_k")
    a.e(ldr_s_o(0, 0, 0)); a.e(ldr_s_o(1, 0, 4)); a.e(ldr_s_o(2, 4, 0)); a.e(ldr_s_o(3, 5, 0))
    a.e(fmul_s(4, 0, 2)); a.e(fmul_s(5, 1, 3)); a.e(fsub_s(4, 4, 5))
    a.e(fmul_s(5, 0, 3)); a.e(fmul_s(6, 1, 2)); a.e(fadd_s(5, 5, 6))
    a.e(str_s_o(4, 0, 0)); a.e(str_s_o(5, 0, 4))
    a.e(A.add_i(0, 0, 8)); a.e(A.add_i(4, 4, 4)); a.e(A.add_i(5, 5, 4)); a.e(subs_i(6, 6, 1)); a.bcond(1, "rp_k")
    a.e(subs_i(1, 1, 1)); a.bcond(1, "rp_h"); a.e(A.RET)

    # fn_embed
    a.label("fn_embed")
    if emb_f16 and use_f16_tok:
        load_imm(a, 2, OFF_TOKF16); a.e(A.add_r(2, 2, 28)); load_imm(a, 3, d * 2); a.e(mul_x(4, 0, 3)); a.e(A.add_r(2, 2, 4))
        load_imm(a, 6, d)
        a.label("em_f16")
        a.e(ldr_h_o(0, 2, 0)); a.e(fcvts_h(0, 0)); a.e(str_s_o(0, 1, 0))
        a.e(A.add_i(2, 2, 2)); a.e(A.add_i(1, 1, 4)); a.e(subs_i(6, 6, 1)); a.bcond(1, "em_f16")
        a.e(A.RET)
    else:
        load_imm(a, 2, toff("tok_q")); a.e(A.add_r(2, 2, 28)); load_imm(a, 3, d); a.e(mul_x(4, 0, 3)); a.e(A.add_r(2, 2, 4))
        load_imm(a, 5, toff("tok_s")); a.e(A.add_r(5, 5, 28))
        if row_sc:
            a.e(lsl_i(4, 0, 1)); a.e(A.add_r(5, 5, 4)); a.e(ldr_h_o(7, 5, 0)); a.e(fcvts_h(7, 7)); load_imm(a, 6, d)
            a.label("em_r")
            a.e(ldrsb_o(4, 2, 0)); a.e(scvtf_sw(0, 4)); a.e(fmul_s(0, 0, 7)); a.e(str_s_o(0, 1, 0))
            a.e(A.add_i(2, 2, 1)); a.e(A.add_i(1, 1, 4)); a.e(subs_i(6, 6, 1)); a.bcond(1, "em_r")
        else:
            ng = d // 64; load_imm(a, 6, ng * 2); a.e(mul_x(4, 0, 6)); a.e(A.add_r(5, 5, 4)); load_imm(a, 8, ng)
            a.label("em_g")
            a.e(ldr_h_o(7, 5, 0)); a.e(fcvts_h(7, 7)); a.e(A.add_i(5, 5, 2)); load_imm(a, 6, 64)
            a.label("em_k")
            a.e(ldrsb_o(4, 2, 0)); a.e(scvtf_sw(0, 4)); a.e(fmul_s(0, 0, 7)); a.e(str_s_o(0, 1, 0))
            a.e(A.add_i(2, 2, 1)); a.e(A.add_i(1, 1, 4)); a.e(subs_i(6, 6, 1)); a.bcond(1, "em_k")
            a.e(subs_i(8, 8, 1)); a.bcond(1, "em_g")
        a.e(A.RET)
    if lm_f16 and use_f16_tok:
        # fn_lm_f16(W=x0, X=x1, Y=x2, R=x3, K=x4, B=x5)  W is f16 [R, K], X is f32 [B, K], Y is f32 [B, R]
        a.label("fn_lm_f16")
        a.e(stp_pre(29, 30, 31, -48)); a.e(stp_x(19, 20, 31, 16)); a.e(stp_x(21, 22, 31, 32))
        a.e(A.mov(9, 0)); a.e(A.mov(10, 1)); a.e(A.mov(11, 2)); a.e(A.mov(12, 3)); a.e(A.mov(13, 4)); a.e(A.mov(14, 5))
        a.label("lmf_b")
        a.e(A.mov(19, 9)); a.e(A.mov(20, 11)); a.e(A.mov(21, 12))
        a.label("lmf_r")
        a.e(eor16(0, 0, 0)); a.e(eor16(1, 1, 1))
        a.e(A.mov(22, 10)); a.e(lsr_i(15, 13, 3))
        a.label("lmf_k")
        a.e(ldr_q_o(2, 19, 0)); a.e(fcvtl4s(4, 2)); a.e(fcvtl2_4s(5, 2))
        a.e(ldp_q(6, 7, 22, 0)); a.e(fmla4s(0, 4, 6)); a.e(fmla4s(1, 5, 7))
        a.e(A.add_i(19, 19, 16)); a.e(A.add_i(22, 22, 32)); a.e(subs_i(15, 15, 1)); a.bcond(1, "lmf_k")
        a.e(fadd4s(0, 0, 1)); a.e(faddp4s(0, 0, 0)); a.e(faddps(0, 0)); a.e(str_s_o(0, 20, 0))
        a.e(A.add_i(20, 20, 4)); a.e(subs_i(21, 21, 1)); a.bcond(1, "lmf_r")
        a.e(lsl_i(15, 13, 2)); a.e(A.add_r(10, 10, 15))
        a.e(lsl_i(15, 12, 2)); a.e(A.add_r(11, 11, 15))
        a.e(subs_i(14, 14, 1)); a.bcond(1, "lmf_b")
        a.e(ldp_x(21, 22, 31, 32)); a.e(ldp_x(19, 20, 31, 16)); a.e(ldp_post(29, 30, 31, 48)); a.e(A.RET)

    # fn_gqa_tok
    a.label("fn_gqa_tok")
    a.e(stp_pre(29, 30, 31, -80))
    a.e(stp_x(19, 20, 31, 16)); a.e(stp_x(21, 22, 31, 32))
    a.e(stp_x(23, 24, 31, 48)); a.e(stp_x(25, 26, 31, 64))
    a.e(A.mov(19, 0)); a.e(A.mov(20, 1)); a.e(A.mov(21, 2)); a.e(A.mov(22, 3)); a.e(A.mov(23, 4))
    a.e(A.movz(24, 0))
    a.label("gq_h")
    a.e(A.movz(4, gqa_grp)); a.e(udiv_x(25, 24, 4))
    a.e(lsl_i(4, 24, 8)); a.e(A.add_r(9, 19, 4))
    load_imm(a, 10, OFF_ATT); a.e(A.add_r(10, 10, 28))
    mov_f32(a, 10, -1e30, 16); a.e(A.movz(26, 0))
    a.label("gq_s")
    load_imm(a, 5, kv_dim * 4); a.e(mul_x(5, 26, 5)); a.e(A.add_r(5, 20, 5))
    a.e(lsl_i(6, 25, 8)); a.e(A.add_r(5, 5, 6)); a.e(eor16(0, 0, 0))
    for i in range(0, 64, 4): a.e(ldr_q_o(1, 9, i * 4)); a.e(ldr_q_o(2, 5, i * 4)); a.e(fmla4s(0, 1, 2))
    a.e(faddp4s(0, 0, 0)); a.e(faddps(0, 0)); mov_f32(a, 1, 0.125, 16); a.e(fmul_s(0, 0, 1))
    a.e(lsl_i(6, 26, 2)); a.e(A.add_r(6, 10, 6)); a.e(str_s_o(0, 6, 0)); a.e(fmax_s(10, 10, 0))
    a.e(A.add_i(26, 26, 1)); a.e(A.cmp_r(26, 23)); a.bcond(9, "gq_s")
    a.e(fmov_sw(11, 31)); a.e(A.movz(26, 0))
    a.label("gq_e")
    a.e(lsl_i(6, 26, 2)); a.e(A.add_r(6, 10, 6)); a.e(ldr_s_o(0, 6, 0)); a.e(fsub_s(0, 0, 10))
    a.bl("fn_exp_s")
    a.e(lsl_i(6, 26, 2)); a.e(A.add_r(6, 10, 6)); a.e(str_s_o(0, 6, 0)); a.e(fadd_s(11, 11, 0))
    a.e(A.add_i(26, 26, 1)); a.e(A.cmp_r(26, 23)); a.bcond(9, "gq_e")
    mov_f32(a, 1, 1.0, 16); a.e(fdiv_s(11, 1, 11))
    a.e(lsl_i(4, 24, 8)); a.e(A.add_r(9, 22, 4)); a.e(eor16(0, 0, 0))
    for i in range(16): a.e(str_q_o(0, 9, i * 16))
    a.e(A.movz(26, 0))
    a.label("gq_v")
    a.e(lsl_i(6, 26, 2)); a.e(A.add_r(6, 10, 6)); a.e(ldr_s_o(7, 6, 0)); a.e(fmul_s(7, 7, 11)); a.e(dup4s_e0(7, 7))
    load_imm(a, 5, kv_dim * 4); a.e(mul_x(5, 26, 5)); a.e(A.add_r(5, 21, 5)); a.e(lsl_i(6, 25, 8)); a.e(A.add_r(5, 5, 6))
    for i in range(16): a.e(ldr_q_o(1, 9, i * 16)); a.e(ldr_q_o(2, 5, i * 16)); a.e(fmla4s(1, 2, 7)); a.e(str_q_o(1, 9, i * 16))
    a.e(A.add_i(26, 26, 1)); a.e(A.cmp_r(26, 23)); a.bcond(9, "gq_v")
    a.e(A.add_i(24, 24, 1)); a.e(A.cmp_i(24, n_h)); a.bcond(3, "gq_h")
    a.e(ldp_x(25, 26, 31, 64)); a.e(ldp_x(23, 24, 31, 48))
    a.e(ldp_x(21, 22, 31, 32)); a.e(ldp_x(19, 20, 31, 16)); a.e(ldp_post(29, 30, 31, 80)); a.e(A.RET)

    # fn_lin_p8(W=x0, Sw=x1, Xq=x2, Xsc=x3, Y=x4, R=x5, K=x6, B=x7)
    a.label("fn_lin_p8")
    a.e(stp_pre(29, 30, 31, -80))
    a.e(stp_x(19, 20, 31, 16)); a.e(stp_x(21, 22, 31, 32))
    a.e(stp_x(23, 24, 31, 48)); a.e(stp_x(25, 26, 31, 64))
    a.e(A.mov(9, 0)); a.e(A.mov(10, 1)); a.e(A.mov(11, 2)); a.e(A.mov(12, 3))
    a.e(A.mov(13, 4)); a.e(A.mov(14, 5)); a.e(A.mov(15, 6)); a.e(A.mov(19, 7))
    a.e(lsl_i(20, 14, 2))
    a.e(A.cmp_i(19, 8)); a.bcond(0, "lp_tb8")

    # ---- B=1..7 FAST ZERO-PRFM STREAMING (ldnp_q!) ----
    a.label("lp_t1_tok")
    a.e(A.mov(21, 9)); a.e(A.mov(22, 10)); a.e(A.mov(23, 13)); a.e(A.mov(24, 14)); a.e(A.mov(25, 12))
    if row_sc and not act_g64:
        # row_pin16_k576: 6.655 GB/s (82.1% of same-run pure_ldnp_u4!)
        a.e(A.cmp_i(15, 576)); a.bcond(1, "lp_r_gen")
        for i in range(0, 16, 2): a.e(ldp_q(i, i + 1, 11, i * 16))
        a.label("lp_r576")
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
        a.e(A.add_i(21, 21, 576)); a.e(A.add_i(23, 23, 4)); a.e(subs_i(24, 24, 1)); a.bcond(1, "lp_r576")
        a.b("lp_t1_next")
        # General K zero-prfm u4_nos (256B W upfront via ldnp_q, alternating Xq v0..v3/v8..v11!)
        a.label("lp_r_gen")
        a.e(ldr_s_o(15, 25, 0))
        a.label("lp_rg")
        a.e(eor16(16, 16, 16)); a.e(eor16(17, 17, 17)); a.e(eor16(18, 18, 18)); a.e(eor16(19, 19, 19))
        a.e(ldr_h_o(12, 22, 0)); a.e(fcvts_h(12, 12)); a.e(A.add_i(22, 22, 2)); a.e(fmul_s(12, 12, 15))
        a.e(A.mov(16, 11)); a.e(lsr_i(17, 15, 8)); a.cbz(17, "lp_rg_tl")
        a.label("lp_rg_k")
        a.e(ldnp_q(4, 5, 21, 0)); a.e(ldnp_q(6, 7, 21, 32))
        a.e(ldnp_q(20, 21, 21, 64)); a.e(ldnp_q(22, 23, 21, 96))
        a.e(ldnp_q(24, 25, 21, 128)); a.e(ldnp_q(26, 27, 21, 160))
        a.e(ldnp_q(28, 29, 21, 192)); a.e(ldnp_q(30, 31, 21, 224))
        for si, wr in enumerate([(4,5,6,7),(20,21,22,23),(24,25,26,27),(28,29,30,31)]):
            xr = (0,1,2,3) if si % 2 == 0 else (8,9,10,11)
            a.e(ldp_q(xr[0], xr[1], 16, si * 64)); a.e(ldp_q(xr[2], xr[3], 16, si * 64 + 32))
            a.e(sdot(16, wr[0], xr[0])); a.e(sdot(17, wr[1], xr[1]))
            a.e(sdot(18, wr[2], xr[2])); a.e(sdot(19, wr[3], xr[3]))
        a.e(A.add_i(21, 21, 256)); a.e(A.add_i(16, 16, 256)); a.e(subs_i(17, 17, 1)); a.bcond(1, "lp_rg_k")
        a.label("lp_rg_tl")
        a.e(lsr_i(17, 15, 6)); a.e(and_i3(17, 17)); a.cbz(17, "lp_rg_fn")
        a.label("lp_rg_tk")
        a.e(ldnp_q(4, 5, 21, 0)); a.e(ldnp_q(6, 7, 21, 32)); a.e(ldp_q(0, 1, 16, 0)); a.e(ldp_q(2, 3, 16, 32))
        a.e(sdot(16, 4, 0)); a.e(sdot(17, 5, 1)); a.e(sdot(18, 6, 2)); a.e(sdot(19, 7, 3))
        a.e(A.add_i(21, 21, 64)); a.e(A.add_i(16, 16, 64)); a.e(subs_i(17, 17, 1)); a.bcond(1, "lp_rg_tk")
        a.label("lp_rg_fn")
        a.e(add4s(16, 16, 17)); a.e(add4s(18, 18, 19)); a.e(add4s(16, 16, 18))
        a.e(addv_s(16, 16)); a.e(fmov_ws(16, 16))
        a.e(scvtf_sw(0, 16)); a.e(fmul_s(0, 0, 12)); a.e(str_s_o(0, 23, 0))
        a.e(A.add_i(23, 23, 4)); a.e(subs_i(24, 24, 1)); a.bcond(1, "lp_rg")
    else:
        # s64_1r_ldnp_u4 (or row w/ act_g64): ZERO prfm, 256B ldnp_q(W) upfront!
        a.e(A.mov(26, 25))
        if not act_g64: a.e(ldr_s_o(13, 25, 0))
        a.label("lp_s_r")
        a.e(eor16(16, 16, 16))
        a.e(A.mov(16, 11)); a.e(A.mov(26, 25))
        if row_sc:
            a.e(ldr_h_o(12, 22, 0)); a.e(fcvts_h(12, 12)); a.e(A.add_i(22, 22, 2)); a.e(dup4s_e0(12, 12))
            a.e(lsr_i(17, 15, 6))
            a.label("lp_rg64_k")
            a.e(ldnp_q(4, 5, 21, 0)); a.e(ldnp_q(6, 7, 21, 32)); a.e(ldp_q(0, 1, 16, 0)); a.e(ldp_q(2, 3, 16, 32))
            a.e(ldr_s_o(14, 26, 0)); a.e(A.add_i(26, 26, 4))
            a.e(eor16(24, 24, 24)); a.e(sdot(24, 4, 0)); a.e(sdot(24, 5, 1)); a.e(sdot(24, 6, 2)); a.e(sdot(24, 7, 3))
            a.e(scvtf4s(24, 24)); a.e(fmul_s(14, 14, 12)); a.e(fmla4s_e(16, 24, 14, 0))
            a.e(A.add_i(21, 21, 64)); a.e(A.add_i(16, 16, 64)); a.e(subs_i(17, 17, 1)); a.bcond(1, "lp_rg64_k")
            a.e(faddp4s(16, 16, 16)); a.e(faddps(16, 16)); a.e(str_s_o(16, 23, 0))
        else:
            a.e(lsr_i(17, 15, 8)); a.cbz(17, "lp_s_tl")
            a.label("lp_s_k")
            a.e(ldr_d_o(12, 22, 0)); a.e(fcvtl4s(12, 12)); a.e(A.add_i(22, 22, 8))
            if act_g64:
                a.e(ldr_q_o(14, 26, 0)); a.e(A.add_i(26, 26, 16)); a.e(fmul4s(12, 12, 14))
            a.e(ldnp_q(4, 5, 21, 0)); a.e(ldnp_q(6, 7, 21, 32))
            a.e(ldnp_q(20, 21, 21, 64)); a.e(ldnp_q(22, 23, 21, 96))
            a.e(ldnp_q(24, 25, 21, 128)); a.e(ldnp_q(26, 27, 21, 160))
            a.e(ldnp_q(28, 29, 21, 192)); a.e(ldnp_q(30, 31, 21, 224))
            for si, wr in enumerate([(4,5,6,7),(20,21,22,23),(24,25,26,27),(28,29,30,31)]):
                a.e(ldp_q(0, 1, 16, si * 64)); a.e(ldp_q(2, 3, 16, si * 64 + 32))
                a.e(eor16(8, 8, 8)); a.e(sdot(8, wr[0], 0)); a.e(sdot(8, wr[1], 1)); a.e(sdot(8, wr[2], 2)); a.e(sdot(8, wr[3], 3))
                a.e(scvtf4s(8, 8)); a.e(fmla4s_e(16, 8, 12, si))
            a.e(A.add_i(21, 21, 256)); a.e(A.add_i(16, 16, 256)); a.e(subs_i(17, 17, 1)); a.bcond(1, "lp_s_k")
            a.label("lp_s_tl")
            a.e(lsr_i(17, 15, 6)); a.e(and_i3(17, 17)); a.cbz(17, "lp_s_fn")
            a.label("lp_s_tk")
            a.e(ldr_h_o(12, 22, 0)); a.e(fcvtl4s(12, 12)); a.e(A.add_i(22, 22, 2))
            if act_g64:
                a.e(ldr_s_o(14, 26, 0)); a.e(A.add_i(26, 26, 4)); a.e(fmul_s(12, 12, 14))
            a.e(ldnp_q(4, 5, 21, 0)); a.e(ldnp_q(6, 7, 21, 32)); a.e(ldp_q(0, 1, 16, 0)); a.e(ldp_q(2, 3, 16, 32))
            a.e(eor16(8, 8, 8)); a.e(sdot(8, 4, 0)); a.e(sdot(8, 5, 1)); a.e(sdot(8, 6, 2)); a.e(sdot(8, 7, 3))
            a.e(scvtf4s(8, 8)); a.e(fmla4s_e(16, 8, 12, 0))
            a.e(A.add_i(21, 21, 64)); a.e(A.add_i(16, 16, 64)); a.e(subs_i(17, 17, 1)); a.bcond(1, "lp_s_tk")
            a.label("lp_s_fn")
            a.e(faddp4s(16, 16, 16)); a.e(faddps(16, 16))
            if not act_g64: a.e(fmul_s(16, 16, 13))
            a.e(str_s_o(16, 23, 0))
        a.e(A.add_i(23, 23, 4)); a.e(subs_i(24, 24, 1)); a.bcond(1, "lp_s_r")
    a.label("lp_t1_next")
    a.e(A.add_r(11, 11, 15))
    if act_g64:
        a.e(lsr_i(17, 15, 6)); a.e(lsl_i(17, 17, 2)); a.e(A.add_r(12, 12, 17))
    else:
        a.e(A.add_i(12, 12, 4))
    a.e(A.add_r(13, 13, 20))
    a.e(subs_i(19, 19, 1)); a.bcond(1, "lp_t1_tok"); a.b("lp_ret")

    # ---- B=8 PREFILL ----
    a.label("lp_tb8")
    a.e(A.mov(21, 9)); a.e(A.mov(22, 10)); a.e(A.mov(23, 13)); a.e(A.mov(24, 14))
    a.label("lp_t8_r")
    for t in range(8):
        a.e(eor16(16 + t, 16 + t, 16 + t))
        if row_sc and not act_g64: a.e(eor16(24 + t, 24 + t, 24 + t))
    a.e(A.mov(16, 11))
    if row_sc and not act_g64:
        a.e(ldr_h_o(12, 22, 0)); a.e(fcvts_h(12, 12)); a.e(A.add_i(22, 22, 2)); a.e(lsr_i(17, 15, 6))
        a.label("lp_t8_rk")
        a.e(ldnp_q(4, 5, 21, 0)); a.e(ldnp_q(6, 7, 21, 32)); a.e(A.mov(19, 16))
        for t in range(8):
            a.e(ldp_q(0, 1, 19, 0)); a.e(ldp_q(2, 3, 19, 32))
            a.e(sdot(16 + t, 4, 0)); a.e(sdot(24 + t, 5, 1)); a.e(sdot(16 + t, 6, 2)); a.e(sdot(24 + t, 7, 3))
            if t < 7: a.e(A.add_r(19, 19, 15))
        a.e(A.add_i(21, 21, 64)); a.e(A.add_i(16, 16, 64)); a.e(subs_i(17, 17, 1)); a.bcond(1, "lp_t8_rk")
        a.e(A.mov(19, 23))
        for t in range(8):
            rv = 16 + t; a.e(add4s(rv, rv, 24 + t)); a.e(addv_s(rv, rv))
            a.e(fmov_ws(17, rv)); a.e(scvtf_sw(0, 17)); a.e(ldr_s_o(1, 12, t * 4)); a.e(fmul_s(1, 12, 1)); a.e(fmul_s(0, 0, 1))
            a.e(str_s_o(0, 19, 0))
            if t < 7: a.e(A.add_r(19, 19, 20))
    else:
        a.e(lsr_i(25, 15, 6))  # ng = K // 64
        a.e(lsr_i(17, 15, 6)); a.e(A.movz(26, 0))
        if row_sc:
            a.e(ldr_h_o(12, 22, 0)); a.e(fcvtl4s(12, 12)); a.e(A.add_i(22, 22, 2)); a.e(dup4s_e0(12, 12))
        a.label("lp_t8_gk")
        if not row_sc:
            a.e(ldr_h_o(12, 22, 0)); a.e(fcvtl4s(12, 12)); a.e(A.add_i(22, 22, 2))
        a.e(ldnp_q(4, 5, 21, 0)); a.e(ldnp_q(6, 7, 21, 32)); a.e(A.mov(19, 16))
        for t in range(8):
            a.e(ldp_q(0, 1, 19, 0)); a.e(ldp_q(2, 3, 19, 32))
            a.e(eor16(24 + t, 24 + t, 24 + t))
            a.e(sdot(24 + t, 4, 0)); a.e(sdot(24 + t, 5, 1)); a.e(sdot(24 + t, 6, 2)); a.e(sdot(24 + t, 7, 3))
            a.e(scvtf4s(24 + t, 24 + t))
            if act_g64:
                a.e(A.add_r(8, 12, 26))
                if t > 0:
                    a.e(A.movz(18, t)); a.e(mul_x(18, 18, 25)); a.e(lsl_i(18, 18, 2)); a.e(A.add_r(8, 8, 18))
                a.e(ldr_s_o(13, 8, 0)); a.e(fmul_s(13, 13, 12)); a.e(fmla4s_e(16 + t, 24 + t, 13, 0))
            else:
                a.e(fmla4s_e(16 + t, 24 + t, 12, 0))
            if t < 7: a.e(A.add_r(19, 19, 15))
        a.e(A.add_i(21, 21, 64)); a.e(A.add_i(16, 16, 64)); a.e(A.add_i(26, 26, 4))
        a.e(subs_i(17, 17, 1)); a.bcond(1, "lp_t8_gk")
        a.e(A.mov(19, 23))
        for t in range(8):
            rv = 16 + t; a.e(faddp4s(rv, rv, rv)); a.e(faddps(rv, rv))
            if not act_g64:
                a.e(ldr_s_o(1, 12, t * 4)); a.e(fmul_s(rv, rv, 1))
            a.e(str_s_o(rv, 19, 0))
            if t < 7: a.e(A.add_r(19, 19, 20))
    a.e(A.add_i(23, 23, 4)); a.e(subs_i(24, 24, 1)); a.bcond(1, "lp_t8_r")
    a.label("lp_ret")
    a.e(ldp_x(25, 26, 31, 64)); a.e(ldp_x(23, 24, 31, 48))
    a.e(ldp_x(21, 22, 31, 32)); a.e(ldp_x(19, 20, 31, 16)); a.e(ldp_post(29, 30, 31, 80)); a.e(A.RET)

    # fn_forward
    def call_lin(q_slot, s_slot, out_off, R_dim, K_dim):
        a.e(ldr_o(0, 25, q_slot * 8)); a.e(A.add_r(0, 0, 28))
        a.e(ldr_o(1, 25, s_slot * 8)); a.e(A.add_r(1, 1, 28))
        load_imm(a, 2, OFF_XQ); a.e(A.add_r(2, 2, 28))
        load_imm(a, 3, OFF_XSC); a.e(A.add_r(3, 3, 28))
        load_imm(a, 4, out_off); a.e(A.add_r(4, 4, 28))
        load_imm(a, 5, R_dim); load_imm(a, 6, K_dim); a.e(A.mov(7, 21)); a.bl("fn_lin_p8")

    a.label("fn_forward")
    a.e(stp_pre(29, 30, 31, -96))
    a.e(stp_x(19, 20, 31, 16)); a.e(stp_x(21, 22, 31, 32))
    a.e(stp_x(23, 24, 31, 48)); a.e(stp_x(25, 26, 31, 64)); a.e(str_o(27, 31, 80))
    a.e(A.mov(19, 0)); a.e(A.mov(20, 1)); a.e(A.mov(21, 2)); a.e(A.mov(22, 3))
    a.e(A.movz(23, 0))
    a.label("fw_emb")
    a.e(lsl_i(4, 23, 2)); a.e(ldr_w_r(0, 19, 4))
    load_imm(a, 1, OFF_X); a.e(A.add_r(1, 1, 28)); load_imm(a, 5, d * 4); a.e(mul_x(5, 23, 5)); a.e(A.add_r(1, 1, 5))
    a.bl("fn_embed"); a.e(A.add_i(23, 23, 1)); a.e(A.cmp_r(23, 21)); a.bcond(3, "fw_emb")
    a.e(A.movz(24, 0))
    a.label("fw_lay")
    adr_label(25, "ro_ltab"); load_imm(a, 4, 16 * 8); a.e(mul_x(4, 24, 4)); a.e(A.add_r(25, 25, 4))
    a.e(A.movz(23, 0))
    a.label("fw_an")
    load_imm(a, 4, d * 4); a.e(mul_x(4, 23, 4))
    load_imm(a, 0, OFF_X); a.e(A.add_r(0, 0, 28)); a.e(A.add_r(0, 0, 4))
    a.e(ldr_o(1, 25, 0)); a.e(A.add_r(1, 1, 28))
    load_imm(a, 2, OFF_H); a.e(A.add_r(2, 2, 28)); a.e(A.add_r(2, 2, 4))
    load_imm(a, 3, d); a.bl("fn_rmsnorm"); a.e(A.add_i(23, 23, 1)); a.e(A.cmp_r(23, 21)); a.bcond(3, "fw_an")
    load_imm(a, 0, OFF_H); a.e(A.add_r(0, 0, 28)); load_imm(a, 1, d); a.e(A.mov(2, 21)); a.bl("fn_quant_batch")
    call_lin(2, 3, OFF_Q, d, d); call_lin(4, 5, OFF_K, kv_dim, d); call_lin(6, 7, OFF_V, kv_dim, d)
    a.e(A.movz(23, 0))
    a.label("fw_at")
    a.e(A.add_r(26, 20, 23))
    load_imm(a, 6, (hd // 2) * 4); a.e(mul_x(6, 26, 6))
    load_imm(a, 2, OFF_COS); a.e(A.add_r(2, 2, 28)); a.e(A.add_r(2, 2, 6))
    load_imm(a, 3, OFF_SIN); a.e(A.add_r(3, 3, 28)); a.e(A.add_r(3, 3, 6))
    load_imm(a, 4, d * 4); a.e(mul_x(4, 23, 4))
    load_imm(a, 0, OFF_Q); a.e(A.add_r(0, 0, 28)); a.e(A.add_r(0, 0, 4)); load_imm(a, 1, n_h); a.bl("fn_rope")
    load_imm(a, 6, (hd // 2) * 4); a.e(mul_x(6, 26, 6))
    load_imm(a, 2, OFF_COS); a.e(A.add_r(2, 2, 28)); a.e(A.add_r(2, 2, 6))
    load_imm(a, 3, OFF_SIN); a.e(A.add_r(3, 3, 28)); a.e(A.add_r(3, 3, 6))
    load_imm(a, 4, kv_dim * 4); a.e(mul_x(4, 23, 4))
    load_imm(a, 0, OFF_K); a.e(A.add_r(0, 0, 28)); a.e(A.add_r(0, 0, 4)); load_imm(a, 1, n_kv); a.bl("fn_rope")
    load_imm(a, 7, MAX_CTX * kv_dim * 4); a.e(mul_x(7, 24, 7))
    load_imm(a, 8, kv_dim * 4); a.e(mul_x(8, 26, 8))
    load_imm(a, 4, kv_dim * 4); a.e(mul_x(4, 23, 4))
    load_imm(a, 9, OFF_K); a.e(A.add_r(9, 9, 28)); a.e(A.add_r(9, 9, 4))
    load_imm(a, 10, OFF_KC); a.e(A.add_r(10, 10, 28)); a.e(A.add_r(10, 10, 7)); a.e(A.add_r(10, 10, 8))
    load_imm(a, 11, OFF_V); a.e(A.add_r(11, 11, 28)); a.e(A.add_r(11, 11, 4))
    load_imm(a, 12, OFF_VC); a.e(A.add_r(12, 12, 28)); a.e(A.add_r(12, 12, 7)); a.e(A.add_r(12, 12, 8))
    for i in range(kv_dim // 4):
        a.e(ldr_q_o(0, 9, i * 16)); a.e(str_q_o(0, 10, i * 16))
        a.e(ldr_q_o(1, 11, i * 16)); a.e(str_q_o(1, 12, i * 16))
    load_imm(a, 4, d * 4); a.e(mul_x(4, 23, 4))
    load_imm(a, 0, OFF_Q); a.e(A.add_r(0, 0, 28)); a.e(A.add_r(0, 0, 4))
    load_imm(a, 1, OFF_KC); a.e(A.add_r(1, 1, 28)); a.e(A.add_r(1, 1, 7))
    load_imm(a, 2, OFF_VC); a.e(A.add_r(2, 2, 28)); a.e(A.add_r(2, 2, 7))
    load_imm(a, 3, OFF_O); a.e(A.add_r(3, 3, 28)); a.e(A.add_r(3, 3, 4))
    a.e(A.mov(4, 26)); a.bl("fn_gqa_tok")
    a.e(A.add_i(23, 23, 1)); a.e(A.cmp_r(23, 21)); a.bcond(3, "fw_at")
    load_imm(a, 0, OFF_O); a.e(A.add_r(0, 0, 28)); load_imm(a, 1, d); a.e(A.mov(2, 21)); a.bl("fn_quant_batch")
    call_lin(8, 9, OFF_H, d, d)
    load_imm(a, 4, OFF_X); a.e(A.add_r(4, 4, 28)); load_imm(a, 5, OFF_H); a.e(A.add_r(5, 5, 28))
    load_imm(a, 6, d); a.e(mul_x(6, 6, 21)); a.e(lsr_i(6, 6, 2))
    a.label("fw_r1")
    a.e(ldr_q_o(0, 4, 0)); a.e(ldr_q_o(1, 5, 0)); a.e(fadd4s(0, 0, 1)); a.e(str_q_o(0, 4, 0))
    a.e(A.add_i(4, 4, 16)); a.e(A.add_i(5, 5, 16)); a.e(subs_i(6, 6, 1)); a.bcond(1, "fw_r1")
    a.e(A.movz(23, 0))
    a.label("fw_fn")
    load_imm(a, 4, d * 4); a.e(mul_x(4, 23, 4))
    load_imm(a, 0, OFF_X); a.e(A.add_r(0, 0, 28)); a.e(A.add_r(0, 0, 4))
    a.e(ldr_o(1, 25, 8)); a.e(A.add_r(1, 1, 28))
    load_imm(a, 2, OFF_H); a.e(A.add_r(2, 2, 28)); a.e(A.add_r(2, 2, 4))
    load_imm(a, 3, d); a.bl("fn_rmsnorm"); a.e(A.add_i(23, 23, 1)); a.e(A.cmp_r(23, 21)); a.bcond(3, "fw_fn")
    load_imm(a, 0, OFF_H); a.e(A.add_r(0, 0, 28)); load_imm(a, 1, d); a.e(A.mov(2, 21)); a.bl("fn_quant_batch")
    call_lin(10, 11, OFF_GATE, d_ff, d); call_lin(12, 13, OFF_UP, d_ff, d)
    load_imm(a, 0, OFF_GATE); a.e(A.add_r(0, 0, 28))
    load_imm(a, 1, OFF_UP); a.e(A.add_r(1, 1, 28))
    load_imm(a, 2, d_ff); a.e(mul_x(2, 2, 21)); a.bl("fn_silu_mul_4s")
    load_imm(a, 0, OFF_GATE); a.e(A.add_r(0, 0, 28)); load_imm(a, 1, d_ff); a.e(A.mov(2, 21)); a.bl("fn_quant_batch")
    call_lin(14, 15, OFF_H, d, d_ff)
    load_imm(a, 4, OFF_X); a.e(A.add_r(4, 4, 28)); load_imm(a, 5, OFF_H); a.e(A.add_r(5, 5, 28))
    load_imm(a, 6, d); a.e(mul_x(6, 6, 21)); a.e(lsr_i(6, 6, 2))
    a.label("fw_r2")
    a.e(ldr_q_o(0, 4, 0)); a.e(ldr_q_o(1, 5, 0)); a.e(fadd4s(0, 0, 1)); a.e(str_q_o(0, 4, 0))
    a.e(A.add_i(4, 4, 16)); a.e(A.add_i(5, 5, 16)); a.e(subs_i(6, 6, 1)); a.bcond(1, "fw_r2")
    a.e(A.add_i(24, 24, 1)); a.e(A.cmp_i(24, n_layer)); a.bcond(3, "fw_lay")
    a.cbz(22, "fw_done")
    a.e(A.movz(23, 0))
    a.label("fw_on")
    load_imm(a, 4, d * 4); a.e(mul_x(4, 23, 4))
    load_imm(a, 0, OFF_X); a.e(A.add_r(0, 0, 28)); a.e(A.add_r(0, 0, 4))
    load_imm(a, 1, toff("out_n")); a.e(A.add_r(1, 1, 28))
    load_imm(a, 2, OFF_H); a.e(A.add_r(2, 2, 28)); a.e(A.add_r(2, 2, 4))
    load_imm(a, 3, d); a.bl("fn_rmsnorm"); a.e(A.add_i(23, 23, 1)); a.e(A.cmp_r(23, 21)); a.bcond(3, "fw_on")
    if lm_f16 and use_f16_tok:
        load_imm(a, 0, OFF_TOKF16); a.e(A.add_r(0, 0, 28))
        load_imm(a, 1, OFF_H); a.e(A.add_r(1, 1, 28))
        load_imm(a, 2, OFF_LOG); a.e(A.add_r(2, 2, 28))
        load_imm(a, 3, vocab); load_imm(a, 4, d); a.e(A.mov(5, 21)); a.bl("fn_lm_f16")
    else:
        load_imm(a, 0, OFF_H); a.e(A.add_r(0, 0, 28)); load_imm(a, 1, d); a.e(A.mov(2, 21)); a.bl("fn_quant_batch")
        load_imm(a, 0, toff("tok_q")); a.e(A.add_r(0, 0, 28))
        load_imm(a, 1, toff("tok_s")); a.e(A.add_r(1, 1, 28))
        load_imm(a, 2, OFF_XQ); a.e(A.add_r(2, 2, 28))
        load_imm(a, 3, OFF_XSC); a.e(A.add_r(3, 3, 28))
        load_imm(a, 4, OFF_LOG); a.e(A.add_r(4, 4, 28))
        load_imm(a, 5, vocab); load_imm(a, 6, d); a.e(A.mov(7, 21)); a.bl("fn_lin_p8")
    a.label("fw_done")
    a.e(ldr_o(27, 31, 80)); a.e(ldp_x(25, 26, 31, 64)); a.e(ldp_x(23, 24, 31, 48))
    a.e(ldp_x(21, 22, 31, 32)); a.e(ldp_x(19, 20, 31, 16)); a.e(ldp_post(29, 30, 31, 96)); a.e(A.RET)

    if len(a.w) % 2: a.e(0xD503201F)
    def emit_blob(label, data):
        assert len(data) % 4 == 0
        a.label(label)
        for i in range(0, len(data), 4): a.e(struct.unpack("<I", data[i:i + 4])[0])
    emit_blob("ro_ltab", bytes(ltab))
    emit_blob("ro_jp8",  pack_cstr(str(jp8_path)))
    emit_blob("ro_rope", pack_cstr(str(rope_path)))
    emit_blob("ro_in",   pack_cstr(str(in_path)))
    emit_blob("ro_out",  pack_cstr(str(out_path)))
    if use_f16_tok:
        emit_blob("ro_tokf16", pack_cstr(str(tok_f16_path)))

    a.link()
    for idx, lab, rd in adr_list:
        off = (a.lab[lab] - idx) * 4
        assert -1048576 <= off < 1048576, f"ADR OOB {lab}: {off}"
        a.w[idx] = 0x10000000 | ((off & 3) << 29) | (((off >> 2) & 0x7FFFF) << 5) | rd
    A.write_elf(a.w, str(elf_path))
    return len(a.w) * 4, TOTAL_SZ
