/*
 * jytron_v19_sdot.h — Ported v19 AArch64 NEON SDOT.4s & Register-Tiled Batched Kernels
 * for unified Jytron v20 (.jyt) compiler (jytron-jyt).
 *
 * Zero libc, zero Python runtime — emits raw AArch64 machine code via JyAsm.
 * Ports verified kernels from jytron-pack-b/jyc2_tr.py & arac/sdot_batch_opt.py:
 *   - kv19_emit_sdot_i8_fn     : exact int8*int8 -> int64 dot product (AT_HWCAP_ASIMDDP + ARMv8.0 fallback)
 *   - kv19_emit_quant_g64_fn   : f32 -> int8 group-64 quantization (jtr_quant_batch_g64)
 *   - kv19_emit_lin_p8_g64_fn  : int8 SDOT.4s linear kernel:
 *       mode 0 = s64 (per-group-64 f16 w_sc * f32 x_sc)
 *       mode 1 = row_g64 (per-row f16 w_sc * per-group-64 f32 x_sc, exact v19 1-ULP order)
 *       mode 2 = row_opt (per-row f16 w_sc * per-token f32 x_sc):
 *                  B=1 K=576 -> row_pin16_k576 (zero-prfm ldnp_q streaming, pinned v0..v15)
 *                  B=1 gen K -> generic zero-prfm ldnp_q u4_nos
 *                  B=3 R%4=0 -> 4r x 3t register-tiled pure-int32 (12 acc, zero Xq reload)
 *                  B=4 R%4=0 -> 4r x 4t register-tiled pure-int32 (16 acc, 2x W & 2x Xq reuse)
 *                  B=8 R%2=0 -> 2r x 8t register-tiled pure-int32 (16 acc, 8x W reuse)
 *                  fallback  -> safe generic row loop for all other B / R
 *
 * Every SDOT kernel checks runtime AT_HWCAP_ASIMDDP (via /proc/self/auxv helper) and
 * dispatches cleanly to overflow-safe ARMv8.0 NEON SMULL/SADDLP when ASIMDDP is absent.
 */
#ifndef JYTRON_V19_SDOT_H
#define JYTRON_V19_SDOT_H

#include <stdint.h>
#include <string.h>
#include "jyasm.h"

static inline uint32_t kv19_f32_bits(float x) {
    uint32_t u = 0;
    memcpy(&u, &x, 4);
    return u;
}

static inline uint32_t kv19_stp_pre(int t, int t2, int n, int off) {
    return 0xA9800000U | (((uint32_t)(off >> 3) & 0x7FU) << 15) | ((uint32_t)t2 << 10) | ((uint32_t)n << 5) | (uint32_t)t;
}
static inline uint32_t kv19_ldp_post(int t, int t2, int n, int off) {
    return 0xA8C00000U | (((uint32_t)(off >> 3) & 0x7FU) << 15) | ((uint32_t)t2 << 10) | ((uint32_t)n << 5) | (uint32_t)t;
}
static inline uint32_t kv19_stp_x(int t, int t2, int n, int off) {
    return 0xA9000000U | (((uint32_t)(off >> 3) & 0x7FU) << 15) | ((uint32_t)t2 << 10) | ((uint32_t)n << 5) | (uint32_t)t;
}
static inline uint32_t kv19_ldp_x(int t, int t2, int n, int off) {
    return 0xA9400000U | (((uint32_t)(off >> 3) & 0x7FU) << 15) | ((uint32_t)t2 << 10) | ((uint32_t)n << 5) | (uint32_t)t;
}
static inline uint32_t kv19_ldr_h_o(int t, int n, uint32_t off) {
    return 0x7D400000U | ((off >> 1) << 10) | ((uint32_t)n << 5) | (uint32_t)t;
}
static inline uint32_t kv19_ldr_d_o(int t, int n, uint32_t off) {
    return 0xFD400000U | ((off >> 3) << 10) | ((uint32_t)n << 5) | (uint32_t)t;
}
static inline uint32_t kv19_ldr_s_o(int t, int n, uint32_t off) {
    return 0xBD400000U | ((off >> 2) << 10) | ((uint32_t)n << 5) | (uint32_t)t;
}
static inline uint32_t kv19_str_s_o(int t, int n, uint32_t off) {
    return 0xBD000000U | ((off >> 2) << 10) | ((uint32_t)n << 5) | (uint32_t)t;
}
static inline uint32_t kv19_ldr_q_o(int t, int n, uint32_t off) {
    return 0x3DC00000U | ((off >> 4) << 10) | ((uint32_t)n << 5) | (uint32_t)t;
}
static inline uint32_t kv19_ldp_q(int t, int t2, int n, int off) {
    return 0xAD400000U | (((uint32_t)(off >> 4) & 0x7FU) << 15) | ((uint32_t)t2 << 10) | ((uint32_t)n << 5) | (uint32_t)t;
}
static inline uint32_t kv19_ldnp_q(int t, int t2, int n, int off) {
    return 0xAC400000U | (((uint32_t)(off >> 4) & 0x7FU) << 15) | ((uint32_t)t2 << 10) | ((uint32_t)n << 5) | (uint32_t)t;
}
static inline uint32_t kv19_str_b_o(int t, int n, uint32_t off) {
    return 0x39000000U | (off << 10) | ((uint32_t)n << 5) | (uint32_t)t;
}
static inline uint32_t kv19_ldrsb_o(int t, int n, uint32_t off) {
    return 0x39800000U | (off << 10) | ((uint32_t)n << 5) | (uint32_t)t;
}
static inline uint32_t kv19_subs_i(int d, int n, uint32_t imm) {
    return 0xF1000000U | ((imm & 0xFFFU) << 10) | ((uint32_t)n << 5) | (uint32_t)d;
}
static inline uint32_t kv19_and_i3(int d, int n) {
    return 0x92400400U | ((uint32_t)n << 5) | (uint32_t)d;
}
static inline uint32_t kv19_sdot(int d, int n, int m) {
    return 0x4E809400U | ((uint32_t)m << 16) | ((uint32_t)n << 5) | (uint32_t)d;
}
static inline uint32_t kv19_eor16(int d, int n, int m) {
    return 0x6E201C00U | ((uint32_t)m << 16) | ((uint32_t)n << 5) | (uint32_t)d;
}
static inline uint32_t kv19_add4s(int d, int n, int m) {
    return 0x4EA08400U | ((uint32_t)m << 16) | ((uint32_t)n << 5) | (uint32_t)d;
}
static inline uint32_t kv19_fmul4s(int d, int n, int m) {
    return 0x6E20DC00U | ((uint32_t)m << 16) | ((uint32_t)n << 5) | (uint32_t)d;
}
static inline uint32_t kv19_fmla4s_e(int d, int n, int m, int idx) {
    return 0x4F801000U | ((uint32_t)(idx & 1) << 21) | ((uint32_t)((idx >> 1) & 1) << 11) |
           ((uint32_t)m << 16) | ((uint32_t)n << 5) | (uint32_t)d;
}
static inline uint32_t kv19_fmax4s(int d, int n, int m) {
    return 0x4E20F400U | ((uint32_t)m << 16) | ((uint32_t)n << 5) | (uint32_t)d;
}
static inline uint32_t kv19_fmin4s(int d, int n, int m) {
    return 0x4EA0F400U | ((uint32_t)m << 16) | ((uint32_t)n << 5) | (uint32_t)d;
}
static inline uint32_t kv19_fabs4s(int d, int n) {
    return 0x4EA0F800U | ((uint32_t)n << 5) | (uint32_t)d;
}
static inline uint32_t kv19_fmaxv_4s(int d, int n) {
    return 0x6E30F800U | ((uint32_t)n << 5) | (uint32_t)d;
}
static inline uint32_t kv19_scvtf4s(int d, int n) {
    return 0x4E21D800U | ((uint32_t)n << 5) | (uint32_t)d;
}
static inline uint32_t kv19_fcvtns4s(int d, int n) {
    return 0x4E21A800U | ((uint32_t)n << 5) | (uint32_t)d;
}
static inline uint32_t kv19_fcvtl4s(int d, int n) {
    return 0x0E217800U | ((uint32_t)n << 5) | (uint32_t)d;
}
static inline uint32_t kv19_fcvts_h(int d, int n) {
    return 0x1EE24000U | ((uint32_t)n << 5) | (uint32_t)d;
}
static inline uint32_t kv19_dup4s_e0(int d, int n) {
    return 0x4E040400U | ((uint32_t)n << 5) | (uint32_t)d;
}
static inline uint32_t kv19_dup4s_w(int d, int rn) {
    return 0x4E040C00U | ((uint32_t)rn << 5) | (uint32_t)d;
}
static inline uint32_t kv19_umov_w(int rd, int vn, int idx) {
    return 0x0E043C00U | ((uint32_t)idx << 19) | ((uint32_t)vn << 5) | (uint32_t)rd;
}
static inline uint32_t kv19_fmov_sw(int d, int n) {
    return 0x1E270000U | ((uint32_t)n << 5) | (uint32_t)d;
}
static inline uint32_t kv19_fmov_ws(int d, int n) {
    return 0x1E260000U | ((uint32_t)n << 5) | (uint32_t)d;
}
static inline uint32_t kv19_scvtf_sw(int d, int n) {
    return 0x1E220000U | ((uint32_t)n << 5) | (uint32_t)d;
}
static inline uint32_t kv19_fmul_s(int d, int n, int m) {
    return 0x1E200800U | ((uint32_t)m << 16) | ((uint32_t)n << 5) | (uint32_t)d;
}
static inline uint32_t kv19_fdiv_s(int d, int n, int m) {
    return 0x1E201800U | ((uint32_t)m << 16) | ((uint32_t)n << 5) | (uint32_t)d;
}
static inline uint32_t kv19_fcmp0_s(int n) {
    return 0x1E202008U | ((uint32_t)n << 5);
}
static inline uint32_t kv19_faddp4s(int d, int n, int m) {
    return 0x6E20D400U | ((uint32_t)m << 16) | ((uint32_t)n << 5) | (uint32_t)d;
}
static inline uint32_t kv19_faddps(int d, int n) {
    return 0x7E30D800U | ((uint32_t)n << 5) | (uint32_t)d;
}
static inline uint32_t kv19_addv_s(int d, int n) {
    return 0x4EB1B800U | ((uint32_t)n << 5) | (uint32_t)d;
}
static inline void kv19_mov_f32(JyAsm *a, int sreg, float val, int scratch) {
    ja_load_u64(a, scratch, kv19_f32_bits(val));
    ja_e(a, kv19_fmov_sw(sreg, scratch));
}
static inline void kv19_dup4s_const(JyAsm *a, int vreg, float val, int scratch) {
    ja_load_u64(a, scratch, kv19_f32_bits(val));
    ja_e(a, kv19_dup4s_w(vreg, scratch));
}

/* Helper: emit ARMv8.0-safe int8x64 dot product accumulating into v_acc (4s).
 * Uses w_ptr=ptr_w+w_off, x_ptr=ptr_x+x_off; clobbers v4..v7, v12..v15! */
static inline void kv19_emit_sdot64_v8_add(JyAsm *a, int acc_v, int w_base, int w_off, int x_base, int x_off) {
    for (int c = 0; c < 4; c++) {
        ja_e(a, kv19_ldr_q_o(4, w_base, (uint32_t)(w_off + c * 16)));
        ja_e(a, kv19_ldr_q_o(5, x_base, (uint32_t)(x_off + c * 16)));
        ja_e(a, ja_smull_8h(6, 4, 5));
        ja_e(a, ja_smull2_8h(7, 4, 5));
        ja_e(a, ja_saddlp_4s(6, 6));
        ja_e(a, ja_saddlp_4s(7, 7));
        ja_e(a, kv19_add4s(acc_v, acc_v, 6));
        ja_e(a, kv19_add4s(acc_v, acc_v, 7));
    }
}

/* .kv19_sdot_i8(a=x0, b=x1, n=x2) -> x0 = signed int64 dot product (n % 16 == 0) */
static inline void kv19_emit_sdot_i8_fn(JyAsm *a, uint64_t hwcap_off) {
    ja_label(a, ".kv19_sdot_i8");
    ja_e(a, kv19_stp_pre(29, 30, 31, -48));
    ja_e(a, kv19_stp_x(19, 20, 31, 16));
    ja_e(a, kv19_stp_x(21, 22, 31, 32));
    ja_add_imm_any(a, 22, 20, hwcap_off, 15);
    ja_e(a, ja_ldr_o(22, 22, 0)); /* cached AT_HWCAP_ASIMDDP (probed once in _start) */
    ja_e(a, ja_mov(19, 0));
    ja_e(a, ja_mov(20, 1));
    ja_e(a, ja_mov(21, 2));
    ja_e(a, kv19_eor16(0, 0, 0));
    ja_e(a, kv19_eor16(1, 1, 1));
    ja_e(a, kv19_eor16(2, 2, 2));
    ja_e(a, kv19_eor16(3, 3, 3));
    ja_cbz(a, 22, ".kv19sd_v8");

    ja_e(a, ja_lsr_i(11, 21, 6));
    ja_cbz(a, 11, ".kv19sd_16");
    ja_label(a, ".kv19sd_64");
    ja_e(a, kv19_ldnp_q(4, 5, 19, 0));  ja_e(a, kv19_ldnp_q(6, 7, 19, 32));
    ja_e(a, kv19_ldp_q(8, 9, 20, 0));   ja_e(a, kv19_ldp_q(10, 11, 20, 32));
    ja_e(a, kv19_sdot(0, 4, 8)); ja_e(a, kv19_sdot(1, 5, 9));
    ja_e(a, kv19_sdot(2, 6, 10)); ja_e(a, kv19_sdot(3, 7, 11));
    ja_e(a, ja_add_i(19, 19, 64)); ja_e(a, ja_add_i(20, 20, 64));
    ja_e(a, kv19_subs_i(11, 11, 1)); ja_bcond(a, JA_NE, ".kv19sd_64");

    ja_label(a, ".kv19sd_16");
    ja_e(a, ja_lsr_i(11, 21, 4));
    ja_e(a, kv19_and_i3(11, 11));
    ja_cbz(a, 11, ".kv19sd_red");
    ja_label(a, ".kv19sd_16lp");
    ja_e(a, kv19_ldr_q_o(4, 19, 0)); ja_e(a, kv19_ldr_q_o(5, 20, 0));
    ja_e(a, kv19_sdot(0, 4, 5));
    ja_e(a, ja_add_i(19, 19, 16)); ja_e(a, ja_add_i(20, 20, 16));
    ja_e(a, kv19_subs_i(11, 11, 1)); ja_bcond(a, JA_NE, ".kv19sd_16lp");
    ja_b(a, ".kv19sd_red");

    /* ARMv8.0 overflow-safe SMULL/SADDLP fallback */
    ja_label(a, ".kv19sd_v8");
    ja_e(a, ja_lsr_i(11, 21, 4));
    ja_cbz(a, 11, ".kv19sd_red");
    ja_label(a, ".kv19sd_v8lp");
    ja_e(a, kv19_ldr_q_o(4, 19, 0)); ja_e(a, kv19_ldr_q_o(5, 20, 0));
    ja_e(a, ja_smull_8h(6, 4, 5));   ja_e(a, ja_smull2_8h(7, 4, 5));
    ja_e(a, ja_saddlp_4s(6, 6));     ja_e(a, ja_saddlp_4s(7, 7));
    ja_e(a, kv19_add4s(0, 0, 6));    ja_e(a, kv19_add4s(1, 1, 7));
    ja_e(a, ja_add_i(19, 19, 16));   ja_e(a, ja_add_i(20, 20, 16));
    ja_e(a, kv19_subs_i(11, 11, 1)); ja_bcond(a, JA_NE, ".kv19sd_v8lp");

    ja_label(a, ".kv19sd_red");
    ja_e(a, kv19_add4s(0, 0, 1));
    ja_e(a, kv19_add4s(2, 2, 3));
    ja_e(a, kv19_add4s(0, 0, 2));
    ja_e(a, kv19_addv_s(0, 0));
    ja_e(a, kv19_fmov_ws(0, 0));
    ja_e(a, ja_sxtw(0, 0));
    ja_e(a, kv19_ldp_x(21, 22, 31, 32));
    ja_e(a, kv19_ldp_x(19, 20, 31, 16));
    ja_e(a, kv19_ldp_post(29, 30, 31, 48));
    ja_e(a, JA_RET);
}

/* .kv19_quant_g64(x=x0, xq=x1, xsc=x2, n=x3, B=x4) — exact port of jtr_quant_batch_g64 */
static inline void kv19_emit_quant_g64_fn(JyAsm *a) {
    ja_label(a, ".kv19_quant_g64");
    ja_e(a, kv19_stp_pre(29, 30, 31, -64));
    ja_e(a, kv19_stp_x(19, 20, 31, 16));
    ja_e(a, kv19_stp_x(21, 22, 31, 32));
    ja_e(a, ja_str_o(23, 31, 48));
    ja_e(a, ja_mov(19, 0)); ja_e(a, ja_mov(20, 1));
    ja_e(a, ja_mov(21, 2)); ja_e(a, ja_mov(22, 4));
    ja_e(a, ja_mov(23, 3));
    kv19_dup4s_const(a, 5, 127.0f, 16);
    kv19_dup4s_const(a, 6, -127.0f, 16);

    ja_label(a, ".kv19qg_t");
    ja_e(a, ja_lsr_i(8, 23, 6));
    ja_e(a, ja_mov(5, 19)); ja_e(a, ja_mov(6, 20));
    ja_label(a, ".kv19qg_g");
    ja_e(a, kv19_eor16(0, 0, 0));
    for (int i = 0; i < 16; i++) {
        ja_e(a, kv19_ldr_q_o(1, 5, (uint32_t)(i * 16)));
        ja_e(a, kv19_fabs4s(1, 1));
        ja_e(a, kv19_fmax4s(0, 0, 1));
    }
    ja_e(a, kv19_fmaxv_4s(0, 0));
    ja_e(a, kv19_fcmp0_s(0));
    ja_bcond(a, JA_EQ, ".kv19qg_z");
    kv19_mov_f32(a, 1, 127.0f, 16);
    ja_e(a, kv19_fdiv_s(4, 0, 1));
    ja_e(a, kv19_fdiv_s(7, 1, 0));
    ja_b(a, ".kv19qg_go");
    ja_label(a, ".kv19qg_z");
    kv19_mov_f32(a, 4, 1.0f, 16);
    ja_e(a, kv19_fmov_sw(7, 31));
    ja_label(a, ".kv19qg_go");
    ja_e(a, kv19_str_s_o(4, 21, 0));
    ja_e(a, ja_add_i(21, 21, 4));
    ja_e(a, kv19_dup4s_e0(7, 7));
    for (int i = 0; i < 16; i++) {
        ja_e(a, kv19_ldr_q_o(1, 5, (uint32_t)(i * 16)));
        ja_e(a, kv19_fmul4s(1, 1, 7));
        ja_e(a, kv19_fmin4s(1, 1, 5));
        ja_e(a, kv19_fmax4s(1, 1, 6));
        ja_e(a, kv19_fcvtns4s(1, 1));
        for (int k = 0; k < 4; k++) {
            ja_e(a, kv19_umov_w(7, 1, k));
            ja_e(a, kv19_str_b_o(7, 6, (uint32_t)(i * 4 + k)));
        }
    }
    ja_e(a, ja_add_i(5, 5, 256));
    ja_e(a, ja_add_i(6, 6, 64));
    ja_e(a, kv19_subs_i(8, 8, 1));
    ja_bcond(a, JA_NE, ".kv19qg_g");
    ja_e(a, ja_lsl_i(4, 23, 2));
    ja_e(a, ja_add_r(19, 19, 4));
    ja_e(a, ja_add_r(20, 20, 23));
    ja_e(a, kv19_subs_i(22, 22, 1));
    ja_bcond(a, JA_NE, ".kv19qg_t");
    ja_e(a, ja_ldr_o(23, 31, 48));
    ja_e(a, kv19_ldp_x(21, 22, 31, 32));
    ja_e(a, kv19_ldp_x(19, 20, 31, 16));
    ja_e(a, kv19_ldp_post(29, 30, 31, 64));
    ja_e(a, JA_RET);
}

/* Helper: emit register-tiled int32 row-scale SDOT kernel (from arac/sdot_batch_opt.py).
 * Signature: fn(w=x0, ws=x1, xq=x2, xsc=x3, y=x4, R=x5, K=x6)
 * Requires R % RT == 0, K % 64 == 0, and AT_HWCAP_ASIMDDP == 1. */
static inline void kv19_emit_tiled_row_int32(JyAsm *a, const char *label, int RT, int BT) {
    char l_r[64], l_k[64];
    snprintf(l_r, sizeof(l_r), "%s_r", label);
    snprintf(l_k, sizeof(l_k), "%s_k", label);
    ja_label(a, label);
    ja_e(a, kv19_stp_pre(29, 30, 31, -80));
    ja_e(a, kv19_stp_x(19, 20, 31, 16));
    ja_e(a, kv19_stp_x(21, 22, 31, 32));
    ja_e(a, kv19_stp_x(23, 24, 31, 48));
    ja_e(a, kv19_stp_x(25, 26, 31, 64));

    ja_e(a, ja_mov(19, 0));   /* w_base */
    ja_e(a, ja_mov(20, 1));   /* ws_ptr (f16) */
    ja_e(a, ja_mov(21, 2));   /* xq_base */
    ja_e(a, ja_mov(22, 3));   /* xsc_base (BT f32 values) */
    ja_e(a, ja_mov(23, 4));   /* y_base */
    ja_e(a, ja_mov(24, 5));   /* R */
    ja_e(a, ja_mov(25, 6));   /* K */
    ja_e(a, ja_lsl_i(26, 24, 2)); /* y_stride = R * 4 */
    ja_e(a, ja_lsr_i(15, 25, 6)); /* ng = K / 64 */
    if (RT == 4) ja_e(a, ja_lsr_i(14, 24, 2));
    else if (RT == 2) ja_e(a, ja_lsr_i(14, 24, 1));
    else ja_e(a, ja_mov(14, 24));

    ja_label(a, l_r);
    for (int i = 0; i < RT * BT; i++) ja_e(a, kv19_eor16(16 + i, 16 + i, 16 + i));
    ja_e(a, ja_mov(10, 19));
    ja_e(a, ja_mov(11, 21));
    ja_e(a, ja_mov(12, 15));

    ja_label(a, l_k);
    if (RT <= 2) {
        ja_e(a, kv19_ldnp_q(4, 5, 10, 0)); ja_e(a, kv19_ldnp_q(6, 7, 10, 32));
        if (RT == 2) {
            ja_e(a, ja_add_r(13, 10, 25));
            ja_e(a, kv19_ldnp_q(8, 9, 13, 0)); ja_e(a, kv19_ldnp_q(10, 11, 13, 32));
        }
        ja_e(a, ja_mov(9, 11));
        for (int t = 0; t < BT; t++) {
            ja_e(a, kv19_ldp_q(0, 1, 9, 0)); ja_e(a, kv19_ldp_q(2, 3, 9, 32));
            for (int c = 0; c < 4; c++) {
                for (int rr = 0; rr < RT; rr++) {
                    ja_e(a, kv19_sdot(16 + rr * BT + t, 4 + rr * 4 + c, c));
                }
            }
            if (t + 1 < BT) ja_e(a, ja_add_r(9, 9, 25));
        }
    } else if (BT == 3) {
        ja_e(a, ja_mov(9, 11));
        for (int t = 0; t < BT; t++) {
            int xb = t * 4;
            ja_e(a, kv19_ldp_q(xb, xb + 1, 9, 0)); ja_e(a, kv19_ldp_q(xb + 2, xb + 3, 9, 32));
            if (t + 1 < BT) ja_e(a, ja_add_r(9, 9, 25));
        }
        ja_e(a, ja_mov(13, 10));
        for (int rr = 0; rr < RT; rr++) {
            ja_e(a, kv19_ldnp_q(12, 13, 13, 0)); ja_e(a, kv19_ldnp_q(14, 15, 13, 32));
            for (int t = 0; t < BT; t++) {
                int acc = 16 + rr * BT + t;
                for (int c = 0; c < 4; c++) ja_e(a, kv19_sdot(acc, 12 + c, t * 4 + c));
            }
            if (rr + 1 < RT) ja_e(a, ja_add_r(13, 13, 25));
        }
    } else {
        /* RT=4, BT=4: 2 rows of W in v8..v15, stream Xq[t] in v0..v3 (2x W & 2x Xq reuse) */
        for (int half = 0; half < 4; half += 2) {
            ja_e(a, ja_mov(13, 10));
            if (half == 2) { ja_e(a, ja_add_r(13, 13, 25)); ja_e(a, ja_add_r(13, 13, 25)); }
            ja_e(a, kv19_ldnp_q(8, 9, 13, 0)); ja_e(a, kv19_ldnp_q(10, 11, 13, 32));
            ja_e(a, ja_add_r(13, 13, 25));
            ja_e(a, kv19_ldnp_q(12, 13, 13, 0)); ja_e(a, kv19_ldnp_q(14, 15, 13, 32));
            ja_e(a, ja_mov(9, 11));
            for (int t = 0; t < BT; t++) {
                ja_e(a, kv19_ldp_q(0, 1, 9, 0)); ja_e(a, kv19_ldp_q(2, 3, 9, 32));
                for (int c = 0; c < 4; c++) {
                    ja_e(a, kv19_sdot(16 + half * BT + t, 8 + c, c));
                    ja_e(a, kv19_sdot(16 + (half + 1) * BT + t, 12 + c, c));
                }
                if (t + 1 < BT) ja_e(a, ja_add_r(9, 9, 25));
            }
        }
    }

    ja_e(a, ja_add_i(10, 10, 64));
    ja_e(a, ja_add_i(11, 11, 64));
    ja_e(a, kv19_subs_i(12, 12, 1));
    ja_bcond(a, JA_NE, l_k);

    for (int rr = 0; rr < RT; rr++) {
        ja_e(a, kv19_ldr_h_o(12, 20, (uint32_t)(rr * 2)));
        ja_e(a, kv19_fcvts_h(12, 12));
        ja_e(a, ja_mov(9, 23));
        if (rr > 0) ja_e(a, ja_add_i(9, 9, (uint32_t)(rr * 4)));
        for (int t = 0; t < BT; t++) {
            int acc = 16 + rr * BT + t;
            ja_e(a, kv19_addv_s(13, acc));
            ja_e(a, kv19_fmov_ws(8, 13));
            ja_e(a, kv19_scvtf_sw(13, 8));
            ja_e(a, kv19_ldr_s_o(1, 22, (uint32_t)(t * 4)));
            ja_e(a, kv19_fmul_s(1, 12, 1));
            ja_e(a, kv19_fmul_s(13, 13, 1));
            ja_e(a, kv19_str_s_o(13, 9, 0));
            if (t + 1 < BT) ja_e(a, ja_add_r(9, 9, 26));
        }
    }

    for (int rr = 0; rr < RT; rr++) ja_e(a, ja_add_r(19, 19, 25));
    ja_e(a, ja_add_i(20, 20, (uint32_t)(RT * 2)));
    ja_e(a, ja_add_i(23, 23, (uint32_t)(RT * 4)));
    ja_e(a, kv19_subs_i(14, 14, 1));
    ja_bcond(a, JA_NE, l_r);

    ja_e(a, kv19_ldp_x(25, 26, 31, 64));
    ja_e(a, kv19_ldp_x(23, 24, 31, 48));
    ja_e(a, kv19_ldp_x(21, 22, 31, 32));
    ja_e(a, kv19_ldp_x(19, 20, 31, 16));
    ja_e(a, kv19_ldp_post(29, 30, 31, 80));
    ja_e(a, JA_RET);
}

/* .kv19_lin_p8_g64(W=x0, Sw=x1, Xq=x2, Xsc=x3, Y=x4, R=x5, K=x6, B=x7, mod=x8)
 *   mod = 0 : s64 (Sw=R*(K/64) f16, Xsc=B*(K/64) f32)
 *   mod = 1 : row_g64 (Sw=R f16, Xsc=B*(K/64) f32 — exact v19 act_g64=True)
 *   mod = 2 : row_opt (Sw=R f16, Xsc=B f32 — v19 row_pin16_k576 + sdot_batch_opt 4r3t/4r4t/2r8t!)
 * Requires K >= 64, (K & 63) == 0, B >= 1. Uses runtime AT_HWCAP_ASIMDDP dispatch! */
static inline void kv19_emit_lin_p8_g64_fn(JyAsm *a, uint64_t hwcap_off) {
    kv19_emit_tiled_row_int32(a, ".kv19_opt_b3_4r3t", 4, 3);
    kv19_emit_tiled_row_int32(a, ".kv19_opt_b4_4r4t", 4, 4);
    kv19_emit_tiled_row_int32(a, ".kv19_opt_b8_2r8t", 2, 8);

    ja_label(a, ".kv19_lin_p8_g64");
    ja_e(a, kv19_stp_pre(29, 30, 31, -96));
    ja_e(a, kv19_stp_x(19, 20, 31, 16));
    ja_e(a, kv19_stp_x(21, 22, 31, 32));
    ja_e(a, kv19_stp_x(23, 24, 31, 48));
    ja_e(a, kv19_stp_x(25, 26, 31, 64));
    ja_e(a, kv19_stp_x(27, 28, 31, 80));

    ja_add_imm_any(a, 28, 20, hwcap_off, 15);
    ja_e(a, ja_ldr_o(28, 28, 0)); /* cached AT_HWCAP_ASIMDDP (probed once in _start) */
    ja_e(a, ja_mov(19, 0));  /* W */
    ja_e(a, ja_mov(20, 1));  /* Sw */
    ja_e(a, ja_mov(21, 2));  /* Xq */
    ja_e(a, ja_mov(22, 3));  /* Xsc */
    ja_e(a, ja_mov(23, 4));  /* Y */
    ja_e(a, ja_mov(24, 5));  /* R */
    ja_e(a, ja_mov(25, 6));  /* K */
    ja_e(a, ja_mov(26, 7));  /* B */
    ja_e(a, ja_mov(27, 8));  /* mod */

    ja_cbz(a, 28, ".kv19_v8_fb");

    /* mod == 2: sdot_batch_opt fast pure-int32 row-scale dispatch! */
    ja_e(a, ja_cmp_i(27, 2));
    ja_bcond(a, JA_NE, ".kv19_g64_loop");

    ja_e(a, ja_cmp_i(26, 8));
    ja_bcond(a, JA_NE, ".kv19_m2_c4");
    ja_e(a, ja_and_1(9, 24));
    ja_cbnz(a, 9, ".kv19_m2_gen");
    ja_e(a, ja_mov(0, 19)); ja_e(a, ja_mov(1, 20)); ja_e(a, ja_mov(2, 21));
    ja_e(a, ja_mov(3, 22)); ja_e(a, ja_mov(4, 23)); ja_e(a, ja_mov(5, 24)); ja_e(a, ja_mov(6, 25));
    ja_bl(a, ".kv19_opt_b8_2r8t");
    ja_b(a, ".kv19_done");

    ja_label(a, ".kv19_m2_c4");
    ja_e(a, ja_cmp_i(26, 4));
    ja_bcond(a, JA_NE, ".kv19_m2_c3");
    ja_e(a, 0x92400400U | (24U << 5) | 9U); /* and x9, x24, #3 */
    ja_cbnz(a, 9, ".kv19_m2_gen");
    ja_e(a, ja_mov(0, 19)); ja_e(a, ja_mov(1, 20)); ja_e(a, ja_mov(2, 21));
    ja_e(a, ja_mov(3, 22)); ja_e(a, ja_mov(4, 23)); ja_e(a, ja_mov(5, 24)); ja_e(a, ja_mov(6, 25));
    ja_bl(a, ".kv19_opt_b4_4r4t");
    ja_b(a, ".kv19_done");

    ja_label(a, ".kv19_m2_c3");
    ja_e(a, ja_cmp_i(26, 3));
    ja_bcond(a, JA_NE, ".kv19_m2_gen");
    ja_e(a, 0x92400400U | (24U << 5) | 9U); /* and x9, x24, #3 */
    ja_cbnz(a, 9, ".kv19_m2_gen");
    ja_e(a, ja_mov(0, 19)); ja_e(a, ja_mov(1, 20)); ja_e(a, ja_mov(2, 21));
    ja_e(a, ja_mov(3, 22)); ja_e(a, ja_mov(4, 23)); ja_e(a, ja_mov(5, 24)); ja_e(a, ja_mov(6, 25));
    ja_bl(a, ".kv19_opt_b3_4r3t");
    ja_b(a, ".kv19_done");

    /* mod == 2 generic / B=1 row_pin16_k576 (exact jtr_lin_p8 fast path!) */
    ja_label(a, ".kv19_m2_gen");
    ja_e(a, ja_mov(9, 19));   /* W */
    ja_e(a, ja_mov(10, 20));  /* Sw */
    ja_e(a, ja_mov(11, 21));  /* Xq_t */
    ja_e(a, ja_mov(12, 22));  /* Xsc_t */
    ja_e(a, ja_mov(13, 23));  /* Y_t */
    ja_e(a, ja_mov(14, 24));  /* R */
    ja_e(a, ja_mov(15, 25));  /* K */
    ja_e(a, ja_mov(28, 26));  /* B rem */

    ja_label(a, ".kv19_m2_tlp");
    ja_e(a, ja_cmp_i(15, 576));
    ja_bcond(a, JA_NE, ".kv19_m2_rg");
    /* row_pin16_k576: pin Xq[0..255] in v0..v15, stream W with zero-prfm ldnp_q! */
    ja_e(a, ja_mov(2, 9));  /* w_r */
    ja_e(a, ja_mov(3, 10)); /* ws_r */
    ja_e(a, ja_mov(4, 13)); /* y_r */
    ja_e(a, ja_mov(5, 14)); /* r_rem */
    for (int i = 0; i < 16; i += 2) ja_e(a, kv19_ldp_q(i, i + 1, 11, i * 16));
    ja_label(a, ".kv19_r576");
    ja_e(a, kv19_eor16(28, 28, 28)); ja_e(a, kv19_eor16(29, 29, 29));
    for (int j = 0; j < 12; j += 2) ja_e(a, kv19_ldnp_q(16 + j, 17 + j, 2, j * 16));
    for (int j = 0; j < 12; j++) ja_e(a, kv19_sdot(28 + (j & 1), 16 + j, j));
    for (int j = 0; j < 12; j += 2) ja_e(a, kv19_ldnp_q(16 + j, 17 + j, 2, 192 + j * 16));
    for (int j = 0; j < 4; j++) ja_e(a, kv19_sdot(28 + (j & 1), 16 + j, 12 + j));
    for (int j = 4; j < 12; j += 2) {
        ja_e(a, kv19_ldp_q(30, 31, 11, 192 + j * 16));
        ja_e(a, kv19_sdot(28, 16 + j, 30));
        ja_e(a, kv19_sdot(29, 17 + j, 31));
    }
    for (int j = 0; j < 12; j += 2) ja_e(a, kv19_ldnp_q(16 + j, 17 + j, 2, 384 + j * 16));
    for (int j = 0; j < 12; j += 2) {
        ja_e(a, kv19_ldp_q(30, 31, 11, 384 + j * 16));
        ja_e(a, kv19_sdot(28, 16 + j, 30));
        ja_e(a, kv19_sdot(29, 17 + j, 31));
    }
    ja_e(a, kv19_ldr_h_o(30, 3, 0)); ja_e(a, kv19_fcvts_h(30, 30)); ja_e(a, ja_add_i(3, 3, 2));
    ja_e(a, kv19_ldr_s_o(31, 12, 0)); ja_e(a, kv19_fmul_s(30, 30, 31));
    ja_e(a, kv19_add4s(28, 28, 29)); ja_e(a, kv19_addv_s(28, 28)); ja_e(a, kv19_fmov_ws(16, 28));
    ja_e(a, kv19_scvtf_sw(31, 16)); ja_e(a, kv19_fmul_s(31, 31, 30)); ja_e(a, kv19_str_s_o(31, 4, 0));
    ja_e(a, ja_add_i(2, 2, 576)); ja_e(a, ja_add_i(4, 4, 4));
    ja_e(a, kv19_subs_i(5, 5, 1)); ja_bcond(a, JA_NE, ".kv19_r576");
    ja_b(a, ".kv19_m2_nxt");

    /* generic K row pure-int32 u4_nos (zero-prfm ldnp_q streaming) */
    ja_label(a, ".kv19_m2_rg");
    ja_e(a, ja_mov(2, 9));
    ja_e(a, ja_mov(3, 10));
    ja_e(a, ja_mov(4, 13));
    ja_e(a, ja_mov(5, 14));
    ja_e(a, kv19_ldr_s_o(15, 12, 0));
    ja_label(a, ".kv19_m2_rgr");
    ja_e(a, kv19_eor16(16, 16, 16)); ja_e(a, kv19_eor16(17, 17, 17));
    ja_e(a, kv19_eor16(18, 18, 18)); ja_e(a, kv19_eor16(19, 19, 19));
    ja_e(a, kv19_ldr_h_o(12, 3, 0)); ja_e(a, kv19_fcvts_h(12, 12)); ja_e(a, ja_add_i(3, 3, 2));
    ja_e(a, kv19_fmul_s(12, 12, 15));
    ja_e(a, ja_mov(6, 11));
    ja_e(a, ja_lsr_i(7, 15, 8));
    ja_cbz(a, 7, ".kv19_m2_rgtl");
    ja_label(a, ".kv19_m2_rgk");
    ja_e(a, kv19_ldnp_q(4, 5, 2, 0));    ja_e(a, kv19_ldnp_q(6, 7, 2, 32));
    ja_e(a, kv19_ldnp_q(20, 21, 2, 64)); ja_e(a, kv19_ldnp_q(22, 23, 2, 96));
    ja_e(a, kv19_ldnp_q(24, 25, 2, 128));ja_e(a, kv19_ldnp_q(26, 27, 2, 160));
    ja_e(a, kv19_ldnp_q(28, 29, 2, 192));ja_e(a, kv19_ldnp_q(30, 31, 2, 224));
    {
        static const int wr[4][4] = {{4,5,6,7},{20,21,22,23},{24,25,26,27},{28,29,30,31}};
        for (int si = 0; si < 4; si++) {
            int xb = (si % 2 == 0) ? 0 : 8;
            ja_e(a, kv19_ldp_q(xb, xb + 1, 6, si * 64));
            ja_e(a, kv19_ldp_q(xb + 2, xb + 3, 6, si * 64 + 32));
            ja_e(a, kv19_sdot(16, wr[si][0], xb));
            ja_e(a, kv19_sdot(17, wr[si][1], xb + 1));
            ja_e(a, kv19_sdot(18, wr[si][2], xb + 2));
            ja_e(a, kv19_sdot(19, wr[si][3], xb + 3));
        }
    }
    ja_e(a, ja_add_i(2, 2, 256)); ja_e(a, ja_add_i(6, 6, 256));
    ja_e(a, kv19_subs_i(7, 7, 1)); ja_bcond(a, JA_NE, ".kv19_m2_rgk");
    ja_label(a, ".kv19_m2_rgtl");
    ja_e(a, ja_lsr_i(7, 15, 6)); ja_e(a, kv19_and_i3(7, 7)); ja_cbz(a, 7, ".kv19_m2_rgfn");
    ja_label(a, ".kv19_m2_rgtk");
    ja_e(a, kv19_ldnp_q(4, 5, 2, 0)); ja_e(a, kv19_ldnp_q(6, 7, 2, 32));
    ja_e(a, kv19_ldp_q(0, 1, 6, 0));  ja_e(a, kv19_ldp_q(2, 3, 6, 32));
    ja_e(a, kv19_sdot(16, 4, 0)); ja_e(a, kv19_sdot(17, 5, 1));
    ja_e(a, kv19_sdot(18, 6, 2)); ja_e(a, kv19_sdot(19, 7, 3));
    ja_e(a, ja_add_i(2, 2, 64)); ja_e(a, ja_add_i(6, 6, 64));
    ja_e(a, kv19_subs_i(7, 7, 1)); ja_bcond(a, JA_NE, ".kv19_m2_rgtk");
    ja_label(a, ".kv19_m2_rgfn");
    ja_e(a, kv19_add4s(16, 16, 17)); ja_e(a, kv19_add4s(18, 18, 19)); ja_e(a, kv19_add4s(16, 16, 18));
    ja_e(a, kv19_addv_s(16, 16)); ja_e(a, kv19_fmov_ws(16, 16)); ja_e(a, kv19_scvtf_sw(0, 16));
    ja_e(a, kv19_fmul_s(0, 0, 12)); ja_e(a, kv19_str_s_o(0, 4, 0));
    ja_e(a, ja_add_i(4, 4, 4)); ja_e(a, kv19_subs_i(5, 5, 1)); ja_bcond(a, JA_NE, ".kv19_m2_rgr");

    ja_label(a, ".kv19_m2_nxt");
    ja_e(a, ja_add_r(11, 11, 15));
    ja_e(a, ja_add_i(12, 12, 4));
    ja_e(a, ja_lsl_i(6, 14, 2)); ja_e(a, ja_add_r(13, 13, 6));
    ja_e(a, kv19_subs_i(28, 28, 1)); ja_bcond(a, JA_NE, ".kv19_m2_tlp");
    ja_b(a, ".kv19_done");

    /* mod == 0 (s64) & mod == 1 (row_g64): exact per-g64 SDOT matching jtr_lin_p8_g64 */
    ja_label(a, ".kv19_g64_loop");
    ja_e(a, ja_lsr_i(16, 25, 6)); /* ng = K / 64 */
    ja_label(a, ".kv19_g_tlp");
    ja_e(a, ja_mov(2, 19));   /* w_r */
    ja_e(a, ja_mov(3, 20));   /* ws_r */
    ja_e(a, ja_mov(4, 23));   /* y_r */
    ja_e(a, ja_mov(5, 24));   /* r_rem */
    ja_label(a, ".kv19_g_rlp");
    ja_e(a, kv19_eor16(16, 16, 16));
    ja_e(a, ja_mov(6, 21));   /* xq_k */
    ja_e(a, ja_mov(7, 22));   /* xsc_k */
    ja_e(a, ja_mov(8, 16));   /* ng_rem */
    ja_cbz(a, 27, ".kv19_g_s64k");
    /* mod=1 row_g64: single f16 w_sc per row */
    ja_e(a, kv19_ldr_h_o(12, 3, 0)); ja_e(a, kv19_fcvts_h(12, 12)); ja_e(a, ja_add_i(3, 3, 2));
    ja_e(a, kv19_dup4s_e0(12, 12));
    ja_label(a, ".kv19_g_rowk");
    ja_e(a, kv19_ldnp_q(4, 5, 2, 0)); ja_e(a, kv19_ldnp_q(6, 7, 2, 32));
    ja_e(a, kv19_ldp_q(0, 1, 6, 0));  ja_e(a, kv19_ldp_q(2, 3, 6, 32));
    ja_e(a, kv19_ldr_s_o(14, 7, 0));  ja_e(a, ja_add_i(7, 7, 4));
    ja_e(a, kv19_eor16(24, 24, 24));
    ja_e(a, kv19_sdot(24, 4, 0)); ja_e(a, kv19_sdot(24, 5, 1));
    ja_e(a, kv19_sdot(24, 6, 2)); ja_e(a, kv19_sdot(24, 7, 3));
    ja_e(a, kv19_scvtf4s(24, 24));
    ja_e(a, kv19_fmul_s(14, 14, 12));
    ja_e(a, kv19_fmla4s_e(16, 24, 14, 0));
    ja_e(a, ja_add_i(2, 2, 64)); ja_e(a, ja_add_i(6, 6, 64));
    ja_e(a, kv19_subs_i(8, 8, 1)); ja_bcond(a, JA_NE, ".kv19_g_rowk");
    ja_b(a, ".kv19_g_fin");

    ja_label(a, ".kv19_g_s64k");
    ja_e(a, kv19_ldnp_q(4, 5, 2, 0)); ja_e(a, kv19_ldnp_q(6, 7, 2, 32));
    ja_e(a, kv19_ldp_q(0, 1, 6, 0));  ja_e(a, kv19_ldp_q(2, 3, 6, 32));
    ja_e(a, kv19_ldr_h_o(12, 3, 0));  ja_e(a, kv19_fcvtl4s(12, 12)); ja_e(a, ja_add_i(3, 3, 2));
    ja_e(a, kv19_ldr_s_o(14, 7, 0));  ja_e(a, ja_add_i(7, 7, 4));
    ja_e(a, kv19_fmul_s(12, 12, 14));
    ja_e(a, kv19_eor16(24, 24, 24));
    ja_e(a, kv19_sdot(24, 4, 0)); ja_e(a, kv19_sdot(24, 5, 1));
    ja_e(a, kv19_sdot(24, 6, 2)); ja_e(a, kv19_sdot(24, 7, 3));
    ja_e(a, kv19_scvtf4s(24, 24));
    ja_e(a, kv19_fmla4s_e(16, 24, 12, 0));
    ja_e(a, ja_add_i(2, 2, 64)); ja_e(a, ja_add_i(6, 6, 64));
    ja_e(a, kv19_subs_i(8, 8, 1)); ja_bcond(a, JA_NE, ".kv19_g_s64k");

    ja_label(a, ".kv19_g_fin");
    ja_e(a, kv19_faddp4s(16, 16, 16)); ja_e(a, kv19_faddps(16, 16));
    ja_e(a, kv19_str_s_o(16, 4, 0));
    ja_e(a, ja_add_i(4, 4, 4)); ja_e(a, kv19_subs_i(5, 5, 1)); ja_bcond(a, JA_NE, ".kv19_g_rlp");

    ja_e(a, ja_add_r(21, 21, 25));
    ja_e(a, ja_lsl_i(9, 16, 2)); ja_e(a, ja_add_r(22, 22, 9));
    ja_e(a, ja_lsl_i(9, 24, 2)); ja_e(a, ja_add_r(23, 23, 9));
    ja_e(a, kv19_subs_i(26, 26, 1)); ja_bcond(a, JA_NE, ".kv19_g_tlp");
    ja_b(a, ".kv19_done");

    /* ARMv8.0 SMULL/SADDLP safe fallback (supports mod 0, 1, 2 cleanly without SDOT!) */
    ja_label(a, ".kv19_v8_fb");
    ja_e(a, ja_lsr_i(16, 25, 6)); /* ng = K / 64 */
    ja_label(a, ".kv19_v8_tlp");
    ja_e(a, ja_mov(2, 19)); ja_e(a, ja_mov(3, 20)); ja_e(a, ja_mov(4, 23)); ja_e(a, ja_mov(5, 24));
    ja_label(a, ".kv19_v8_rlp");
    ja_e(a, kv19_eor16(16, 16, 16));
    ja_e(a, ja_mov(6, 21)); ja_e(a, ja_mov(7, 22)); ja_e(a, ja_mov(8, 16));
    ja_e(a, ja_cmp_i(27, 0)); ja_bcond(a, JA_EQ, ".kv19_v8_k");
    ja_e(a, kv19_ldr_h_o(12, 3, 0)); ja_e(a, kv19_fcvts_h(12, 12)); ja_e(a, ja_add_i(3, 3, 2));
    ja_label(a, ".kv19_v8_k");
    ja_e(a, kv19_eor16(24, 24, 24));
    kv19_emit_sdot64_v8_add(a, 24, 2, 0, 6, 0);
    ja_e(a, kv19_scvtf4s(24, 24));
    ja_e(a, ja_cmp_i(27, 0)); ja_bcond(a, JA_NE, ".kv19_v8_rscale");
    ja_e(a, kv19_ldr_h_o(12, 3, 0)); ja_e(a, kv19_fcvts_h(12, 12)); ja_e(a, ja_add_i(3, 3, 2));
    ja_e(a, kv19_ldr_s_o(14, 7, 0)); ja_e(a, ja_add_i(7, 7, 4));
    ja_b(a, ".kv19_v8_acc");
    ja_label(a, ".kv19_v8_rscale");
    ja_e(a, ja_cmp_i(27, 2)); ja_bcond(a, JA_EQ, ".kv19_v8_toksc");
    ja_e(a, kv19_ldr_s_o(14, 7, 0)); ja_e(a, ja_add_i(7, 7, 4));
    ja_b(a, ".kv19_v8_acc");
    ja_label(a, ".kv19_v8_toksc");
    ja_e(a, kv19_ldr_s_o(14, 22, 0));
    ja_label(a, ".kv19_v8_acc");
    ja_e(a, kv19_fmul_s(14, 12, 14));
    ja_e(a, kv19_fmla4s_e(16, 24, 14, 0));
    ja_e(a, ja_add_i(2, 2, 64)); ja_e(a, ja_add_i(6, 6, 64));
    ja_e(a, kv19_subs_i(8, 8, 1)); ja_bcond(a, JA_NE, ".kv19_v8_k");
    ja_e(a, kv19_faddp4s(16, 16, 16)); ja_e(a, kv19_faddps(16, 16));
    ja_e(a, kv19_str_s_o(16, 4, 0));
    ja_e(a, ja_add_i(4, 4, 4)); ja_e(a, kv19_subs_i(5, 5, 1)); ja_bcond(a, JA_NE, ".kv19_v8_rlp");
    ja_e(a, ja_add_r(21, 21, 25));
    ja_e(a, ja_cmp_i(27, 2)); ja_bcond(a, JA_EQ, ".kv19_v8_ad4");
    ja_e(a, ja_lsl_i(9, 16, 2)); ja_e(a, ja_add_r(22, 22, 9));
    ja_b(a, ".kv19_v8_ady");
    ja_label(a, ".kv19_v8_ad4");
    ja_e(a, ja_add_i(22, 22, 4));
    ja_label(a, ".kv19_v8_ady");
    ja_e(a, ja_lsl_i(9, 24, 2)); ja_e(a, ja_add_r(23, 23, 9));
    ja_e(a, kv19_subs_i(26, 26, 1)); ja_bcond(a, JA_NE, ".kv19_v8_tlp");

    ja_label(a, ".kv19_done");
    ja_e(a, kv19_ldp_x(27, 28, 31, 80));
    ja_e(a, kv19_ldp_x(25, 26, 31, 64));
    ja_e(a, kv19_ldp_x(23, 24, 31, 48));
    ja_e(a, kv19_ldp_x(21, 22, 31, 32));
    ja_e(a, kv19_ldp_x(19, 20, 31, 16));
    ja_e(a, kv19_ldp_post(29, 30, 31, 96));
    ja_e(a, JA_RET);
}

#endif /* JYTRON_V19_SDOT_H */
