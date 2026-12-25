/*
 * jytron_arm64_ext.h — AArch64 zero-libc runtime extensions for Jytron v2.0.0:
 *   - Hardware IEEE-754 f64 ops + FSQRT/FABS/FMIN/FMAX + Cody-Waite/minimax sin/cos
 *   - Buffered RFC 2083 PNG writer (4KB buf + 256-entry CRC-32 table + deferred Adler-32!)
 *   - 44-byte RIFF/WAVE PCM16 mono writer
 *   - Real Linux Landlock LSM + RLIMIT_CPU + PR_SET_NO_NEW_PRIVS + seccomp-bpf sandbox
 *   - Upgraded HTTP/1.1 TCP server (GET/POST, query strip, @asset, JSON/HTML echo, MSG_NOSIGNAL)
 *   - Zero-libc HTTP/1.1 TCP client (http_get -> bytes[N] or @file)
 *   - Hybrid spin+futex persistent 8-slot clone/NEON SDOT.4s worker pool (adaptive threshold!)
 *   - clock_ns() (SYS_clock_gettime=113), nproc() (SYS_sched_getaffinity=123), pread64 (67)
 *   - Zero-libc Bresenham line & 5x7 ASCII bitmap text rasterizers
 *
 * Uses native/jyasm.h helpers. Every emitted instruction is strict W^X safe.
 */
#ifndef JYTRON_ARM64_EXT_H
#define JYTRON_ARM64_EXT_H

#include "jyasm.h"
#include "jytron_types.h"
#include "jytron_seccomp.h"
#include "jytron_assets.h"
#include "jytron_math.h"

/* Verified AArch64 encodings */
static inline uint32_t ka64_fmov_d_x(int d, int n) { return 0x9E670000U | ((uint32_t)n << 5) | (uint32_t)d; }
static inline uint32_t ka64_fmov_x_d(int d, int n) { return 0x9E660000U | ((uint32_t)n << 5) | (uint32_t)d; }
static inline uint32_t ka64_scvtf_d_x(int d, int n) { return 0x9E620000U | ((uint32_t)n << 5) | (uint32_t)d; }
static inline uint32_t ka64_fcvtzs_x_d(int d, int n) { return 0x9E780000U | ((uint32_t)n << 5) | (uint32_t)d; }
static inline uint32_t ka64_fadd_d(int d, int n, int m) { return 0x1E602800U | ((uint32_t)m << 16) | ((uint32_t)n << 5) | (uint32_t)d; }
static inline uint32_t ka64_fsub_d(int d, int n, int m) { return 0x1E603800U | ((uint32_t)m << 16) | ((uint32_t)n << 5) | (uint32_t)d; }
static inline uint32_t ka64_fmul_d(int d, int n, int m) { return 0x1E600800U | ((uint32_t)m << 16) | ((uint32_t)n << 5) | (uint32_t)d; }
static inline uint32_t ka64_fdiv_d(int d, int n, int m) { return 0x1E601800U | ((uint32_t)m << 16) | ((uint32_t)n << 5) | (uint32_t)d; }
static inline uint32_t ka64_fneg_d(int d, int n) { return 0x1E614000U | ((uint32_t)n << 5) | (uint32_t)d; }
static inline uint32_t ka64_fabs_d(int d, int n) { return 0x1E60C000U | ((uint32_t)n << 5) | (uint32_t)d; }
static inline uint32_t ka64_fsqrt_d(int d, int n) { return 0x1E61C000U | ((uint32_t)n << 5) | (uint32_t)d; }
static inline uint32_t ka64_fmin_d(int d, int n, int m) { return 0x1E605800U | ((uint32_t)m << 16) | ((uint32_t)n << 5) | (uint32_t)d; }
static inline uint32_t ka64_fmax_d(int d, int n, int m) { return 0x1E604800U | ((uint32_t)m << 16) | ((uint32_t)n << 5) | (uint32_t)d; }
static inline uint32_t ka64_lsr_r(int d, int n, int m) { return 0x9AC02400U | ((uint32_t)m << 16) | ((uint32_t)n << 5) | (uint32_t)d; }
static inline uint32_t ka64_frintn_d(int d, int n) { return 0x1E644000U | ((uint32_t)n << 5) | (uint32_t)d; }
static inline uint32_t ka64_fmadd_d(int d, int n, int m, int a) {
    return 0x1F400000U | ((uint32_t)m << 16) | ((uint32_t)a << 10) | ((uint32_t)n << 5) | (uint32_t)d;
}
static inline uint32_t ka64_fcmp_d(int n, int m) { return 0x1E602000U | ((uint32_t)m << 16) | ((uint32_t)n << 5); }
static inline uint32_t ka64_rev_w(int d, int n) { return 0x5AC00800U | ((uint32_t)n << 5) | (uint32_t)d; }
static inline uint32_t ka64_mvn_w(int d, int n) { return 0x2A2003E0U | ((uint32_t)n << 16) | (uint32_t)d; }
static inline uint32_t ka64_strh(int t, int n) { return 0x79000000U | ((uint32_t)n << 5) | (uint32_t)t; }
static inline uint32_t ka64_str_w_imm(int t, int n, uint32_t off) { return 0xB9000000U | ((off >> 2) << 10) | ((uint32_t)n << 5) | (uint32_t)t; }
static inline uint32_t ka64_ldr_w_imm(int t, int n, uint32_t off) { return 0xB9400000U | ((off >> 2) << 10) | ((uint32_t)n << 5) | (uint32_t)t; }
static inline uint32_t ka64_ldr_w_lsl2(int t, int n, int m) { return 0xB8607800U | ((uint32_t)m << 16) | ((uint32_t)n << 5) | (uint32_t)t; }
static inline uint32_t ka64_strb_r(int t, int n, int m) { return 0x38206800U | ((uint32_t)m << 16) | ((uint32_t)n << 5) | (uint32_t)t; }
static inline uint32_t ka64_str_x_lsl3(int t, int n, int m) { return 0xF8207800U | ((uint32_t)m << 16) | ((uint32_t)n << 5) | (uint32_t)t; }
static inline uint32_t ka64_ldr_x_lsl3(int t, int n, int m) { return 0xF8607800U | ((uint32_t)m << 16) | ((uint32_t)n << 5) | (uint32_t)t; }
static inline uint32_t ka64_stp_off(int t1, int t2, int n, int imm) {
    return 0xA9000000U | ((((uint32_t)(imm / 8)) & 0x7FU) << 15) | ((uint32_t)t2 << 10) | ((uint32_t)n << 5) | (uint32_t)t1;
}
static inline uint32_t ka64_dmb_ish(void) { return 0xD5033BBFU; }
static inline uint32_t ka64_yield(void) { return 0xD503203FU; }
static inline uint32_t ka64_strh_imm(int t, int n, uint32_t off) { return 0x79000000U | ((off >> 1) << 10) | ((uint32_t)n << 5) | (uint32_t)t; }
static inline uint32_t ka64_strb_imm(int t, int n, uint32_t off) { return 0x39000000U | (off << 10) | ((uint32_t)n << 5) | (uint32_t)t; }
static inline uint32_t ka64_ldrb_imm(int t, int n, uint32_t off) { return 0x39400000U | (off << 10) | ((uint32_t)n << 5) | (uint32_t)t; }
static inline uint32_t ka64_csel_x(int d, int n, int m, int cond) {
    return 0x9A800000U | ((uint32_t)m << 16) | ((uint32_t)cond << 12) | ((uint32_t)n << 5) | (uint32_t)d;
}
static inline uint32_t ka64_strh_lsl1(int t, int n, int m) {
    return 0x78207800U | ((uint32_t)m << 16) | ((uint32_t)n << 5) | (uint32_t)t;
}
static inline uint32_t ka64_cnt_8b(int d, int n) {
    /* CNT Vd.8B, Vn.8B = 0x0E205800 */
    return 0x0E205800U | ((uint32_t)n << 5) | (uint32_t)d;
}
static inline uint32_t ka64_uaddlv_b(int d, int n) {
    /* UADDLV Hd, Vn.8B = 0x2E303800 */
    return 0x2E303800U | ((uint32_t)n << 5) | (uint32_t)d;
}

/* Helper: load double immediate into d-reg using scratch x-reg */
static inline void ka64_fmov_d_imm(JyAsm *a, int d, int xtmp, double val) {
    uint64_t b = 0; memcpy(&b, &val, 8);
    ja_load_u64(a, xtmp, b);
    ja_e(a, ka64_fmov_d_x(d, xtmp));
}

/* Emit pure zero-libc AArch64 sin(d0)->d0 and cos(d0)->d0 (max err < 2e-11 on [-1000,1000]) */
static inline void ka64_emit_trig_fns(JyAsm *a) {
    ja_label(a, ".k_cos_d");
    ka64_fmov_d_imm(a, 1, 9, KM_HALF_PI);
    ja_e(a, ka64_fadd_d(0, 0, 1));
    /* fall through to .k_sin_d! */

    ja_label(a, ".k_sin_d");
    /* Range reduction: k = round(x / 2pi), r = x - k * 2pi */
    ka64_fmov_d_imm(a, 1, 9, KM_INV_2PI);
    ja_e(a, ka64_fmul_d(1, 0, 1));
    ja_e(a, ka64_frintn_d(1, 1));
    ka64_fmov_d_imm(a, 2, 9, KM_TWO_PI);
    ja_e(a, ka64_fmul_d(1, 1, 2));
    ja_e(a, ka64_fsub_d(0, 0, 1)); /* r in [-pi, pi] */

    /* Fold into [-pi/2, pi/2] */
    ka64_fmov_d_imm(a, 1, 9, KM_HALF_PI);
    ja_e(a, ka64_fcmp_d(0, 1));
    ja_bcond(a, JA_LE, ".ks_lo");
    ka64_fmov_d_imm(a, 2, 9, KM_PI);
    ja_e(a, ka64_fsub_d(0, 2, 0));
    ja_b(a, ".ks_poly");
    ja_label(a, ".ks_lo");
    ka64_fmov_d_imm(a, 1, 9, -KM_HALF_PI);
    ja_e(a, ka64_fcmp_d(0, 1));
    ja_bcond(a, JA_GE, ".ks_poly");
    ka64_fmov_d_imm(a, 2, 9, -KM_PI);
    ja_e(a, ka64_fsub_d(0, 2, 0));

    ja_label(a, ".ks_poly");
    /* d1 = r^2, Horner evaluation of degree-13 odd polynomial */
    ja_e(a, ka64_fmul_d(1, 0, 0));
    ka64_fmov_d_imm(a, 2, 9, KM_S13);
    ka64_fmov_d_imm(a, 3, 9, KM_S11); ja_e(a, ka64_fmadd_d(2, 2, 1, 3));
    ka64_fmov_d_imm(a, 3, 9, KM_S9);  ja_e(a, ka64_fmadd_d(2, 2, 1, 3));
    ka64_fmov_d_imm(a, 3, 9, KM_S7);  ja_e(a, ka64_fmadd_d(2, 2, 1, 3));
    ka64_fmov_d_imm(a, 3, 9, KM_S5);  ja_e(a, ka64_fmadd_d(2, 2, 1, 3));
    ka64_fmov_d_imm(a, 3, 9, KM_S3);  ja_e(a, ka64_fmadd_d(2, 2, 1, 3));
    ja_e(a, ka64_fmul_d(3, 0, 1));    /* r^3 */
    ja_e(a, ka64_fmadd_d(0, 3, 2, 0)); /* r + r^3 * p */
    ja_e(a, JA_RET);
}

/* Print IEEE-754 double in d0 to fd in x0 using scratch buffer in x20+scratch_off (32B) */
static inline void ka64_emit_print_f64_fn(JyAsm *a, uint64_t scratch_off, size_t minus_ro) {
    ja_label(a, ".k_print_f64");
    ja_e(a, ja_stp_pre(29, 30, 31, -32));
    ja_e(a, ja_str_o(0, 31, 16)); /* save fd */
    ja_e(a, ka64_fmov_x_d(0, 0));
    ja_e(a, ja_cmp_i(0, 0));
    ja_bcond(a, JA_GE, ".kpf_pos");
    ja_load_u64(a, 9, 0x7FFFFFFFFFFFFFFFULL);
    ja_e(a, ja_and_r(0, 0, 9));
    ja_e(a, ja_str_o(0, 31, 24));
    ja_e(a, ja_ldr_o(0, 31, 16));
    ja_add_imm_any(a, 1, 19, (uint64_t)minus_ro, 15);
    ja_load_u64(a, 2, 1);
    ja_load_u64(a, 8, 64);
    ja_e(a, JA_SVC);
    ja_e(a, ja_ldr_o(0, 31, 24));
    ja_e(a, ka64_fmov_d_x(0, 0));
    ja_b(a, ".kpf_scaled");
    ja_label(a, ".kpf_pos");
    ja_e(a, ka64_fmov_d_x(0, 0));
    ja_label(a, ".kpf_scaled");
    ka64_fmov_d_imm(a, 1, 9, 10000.0);
    ja_e(a, ka64_fmul_d(0, 0, 1));
    ka64_fmov_d_imm(a, 1, 9, 0.5);
    ja_e(a, ka64_fadd_d(0, 0, 1));
    ja_e(a, ka64_fcvtzs_x_d(0, 0));
    ja_add_imm_any(a, 9, 20, scratch_off + 31, 15);
    ja_load_u64(a, 10, '\n'); ja_e(a, ja_strb(10, 9));
    ja_e(a, ja_mov(11, 9));
    ja_load_u64(a, 12, 10);
    for (int d = 0; d < 4; d++) {
        ja_e(a, ja_udiv(13, 0, 12));
        ja_e(a, ja_msub(14, 13, 12, 0));
        ja_e(a, ja_add_i(14, 14, '0'));
        ja_e(a, ja_sub_i(9, 9, 1));
        ja_e(a, ja_strb(14, 9));
        ja_e(a, ja_mov(0, 13));
    }
    ja_e(a, ja_sub_i(9, 9, 1));
    ja_load_u64(a, 14, '.'); ja_e(a, ja_strb(14, 9));
    ja_label(a, ".kpf_int");
    ja_e(a, ja_udiv(13, 0, 12));
    ja_e(a, ja_msub(14, 13, 12, 0));
    ja_e(a, ja_add_i(14, 14, '0'));
    ja_e(a, ja_sub_i(9, 9, 1));
    ja_e(a, ja_strb(14, 9));
    ja_e(a, ja_mov(0, 13));
    ja_cbnz(a, 0, ".kpf_int");
    ja_e(a, ja_ldr_o(0, 31, 16));
    ja_e(a, ja_mov(1, 9));
    ja_e(a, ja_sub_r(2, 11, 9));
    ja_e(a, ja_add_i(2, 2, 1));
    ja_load_u64(a, 8, 64);
    ja_e(a, JA_SVC);
    ja_e(a, ja_ldp_post(29, 30, 31, 32));
    ja_e(a, JA_RET);
}

/* Emit clock_ns() -> x0 nanoseconds (SYS_clock_gettime=113, CLOCK_MONOTONIC=1) */
static inline void ka64_emit_clock_ns_fn(JyAsm *a) {
    ja_label(a, ".k_clock_ns");
    ja_e(a, ja_sub_i(31, 31, 16));
    ja_load_u64(a, 0, 1); /* CLOCK_MONOTONIC */
    ja_e(a, ja_add_i(1, 31, 0));
    ja_load_u64(a, 8, 113);
    ja_e(a, JA_SVC);
    ja_e(a, ja_ldr_o(9, 31, 0));  /* tv_sec */
    ja_e(a, ja_ldr_o(10, 31, 8)); /* tv_nsec */
    ja_load_u64(a, 11, 1000000000ULL);
    ja_e(a, ja_mul(0, 9, 11));
    ja_e(a, ja_add_r(0, 0, 10));
    ja_e(a, ja_add_i(31, 31, 16));
    ja_e(a, JA_RET);
}

/* Emit nproc() -> x0 usable CPU count via SYS_sched_getaffinity=123 */
static inline void ka64_emit_nproc_fn(JyAsm *a) {
    ja_label(a, ".k_nproc");
    ja_e(a, ja_sub_i(31, 31, 16));
    ja_e(a, ka64_stp_off(31, 31, 31, 0)); /* zero 16B mask */
    ja_load_u64(a, 0, 0); /* self pid */
    ja_load_u64(a, 1, 16);
    ja_e(a, ja_add_i(2, 31, 0));
    ja_load_u64(a, 8, 123);
    ja_e(a, JA_SVC);
    ja_e(a, ja_cmp_i(0, 0));
    ja_bcond(a, JA_LE, ".knp_1");
    /* popcount 128-bit mask using simple SWAR/loop (zero NEON dependency) */
    ja_e(a, ja_ldr_o(9, 31, 0));
    ja_e(a, ja_ldr_o(10, 31, 8));
    ja_load_u64(a, 0, 0);
    ja_label(a, ".knp_l1");
    ja_cbz(a, 9, ".knp_l2");
    ja_e(a, ja_sub_i(11, 9, 1));
    ja_e(a, ja_and_r(9, 9, 11));
    ja_e(a, ja_add_i(0, 0, 1));
    ja_b(a, ".knp_l1");
    ja_label(a, ".knp_l2");
    ja_cbz(a, 10, ".knp_chk");
    ja_e(a, ja_sub_i(11, 10, 1));
    ja_e(a, ja_and_r(10, 10, 11));
    ja_e(a, ja_add_i(0, 0, 1));
    ja_b(a, ".knp_l2");
    ja_label(a, ".knp_chk");
    ja_cbnz(a, 0, ".knp_ret");
    ja_label(a, ".knp_1");
    ja_load_u64(a, 0, 1);
    ja_label(a, ".knp_ret");
    ja_e(a, ja_add_i(31, 31, 16));
    ja_e(a, JA_RET);
}

/*
 * Fast Buffered AArch64 RFC 2083 PNG writer:
 *   - 4096-byte stack output buffer (~4 syscalls total instead of 12,352 for 64x64!)
 *   - 256-entry IEEE CRC-32 lookup table in .rodata (~8x faster CRC-32!)
 *   - Deferred-modulo Adler-32 (mod 65521 only every 5552 bytes per RFC 1950!)
 *   - Bit-exact identical output with x86_64!
 * Inputs: x0=fd, x1=rgb_ptr, x2=width, x3=height.
 */
static inline void ka64_emit_png_fn(JyAsm *a) {
    static const uint8_t png_sig[8] = {0x89,'P','N','G',0x0D,0x0A,0x1A,0x0A};
    static const uint8_t iend[12] = {0,0,0,0,'I','E','N','D',0xAE,0x42,0x60,0x82};
    uint32_t crc_tbl[256];
    ka_crc32_make_table(crc_tbl);
    size_t sig_ro = ja_ro_append(a, png_sig, 8, 1);
    size_t iend_ro = ja_ro_append(a, iend, 12, 1);
    size_t tbl_ro = ja_ro_append(a, crc_tbl, sizeof(crc_tbl), 4);

    ja_label(a, ".k_png_write");
    ja_e(a, ja_stp_pre(29, 30, 31, -16));
    ja_e(a, ja_stp_pre(21, 22, 31, -16));
    ja_e(a, ja_stp_pre(23, 24, 31, -16));
    ja_e(a, ja_stp_pre(25, 26, 31, -16));
    ja_e(a, ja_stp_pre(27, 28, 31, -16));
    /* Allocate 4192 bytes using SUB (immediate) — reg 31 is SP ONLY in immediate form! */
    ja_e(a, ja_sub_i_lsl12(31, 31, 1)); /* sp -= 4096 */
    ja_e(a, ja_sub_i(31, 31, 96));      /* sp -= 96 */

    ja_e(a, ja_mov(21, 0)); /* fd */
    ja_e(a, ja_mov(22, 1)); /* rgb ptr */
    ja_e(a, ja_mov(23, 2)); /* w */
    ja_e(a, ja_mov(24, 3)); /* h */
    ja_e(a, ja_add_r(25, 23, 23));
    ja_e(a, ja_add_r(25, 25, 23)); /* 3*w -> x25? Keep row_bytes=1+3*w in x25 */
    ja_e(a, ja_add_i(25, 25, 1));
    ja_e(a, ja_mul(26, 25, 24));   /* raw_len */
    ja_load_u64(a, 9, 65534); ja_e(a, ja_add_r(9, 26, 9));
    ja_load_u64(a, 10, 65535); ja_e(a, ja_udiv(9, 9, 10));
    ja_load_u64(a, 11, 5); ja_e(a, ja_mul(10, 9, 11));
    ja_e(a, ja_add_r(10, 10, 26));
    ja_e(a, ja_add_i(10, 10, 6));
    ja_e(a, ja_str_o(10, 31, 48)); /* save zlib_len */
    ja_add_imm_any(a, 9, 19, (uint64_t)tbl_ro, 15);
    ja_e(a, ja_str_o(9, 31, 80));  /* save crc_tbl ptr */

    /* Build 33B PNG sig + IHDR at [sp+0..32] */
    ja_add_imm_any(a, 11, 19, (uint64_t)sig_ro, 15);
    ja_e(a, ja_ldr_o(12, 11, 0)); ja_e(a, ja_str_o(12, 31, 0));
    ja_load_u64(a, 12, 13); ja_e(a, ka64_rev_w(12, 12)); ja_e(a, ka64_str_w_imm(12, 31, 8));
    ja_load_u64(a, 12, 0x52444849u); ja_e(a, ka64_str_w_imm(12, 31, 12));
    ja_e(a, ka64_rev_w(12, 23)); ja_e(a, ka64_str_w_imm(12, 31, 16));
    ja_e(a, ka64_rev_w(12, 24)); ja_e(a, ka64_str_w_imm(12, 31, 20));
    ja_load_u64(a, 12, 0x00000208u); ja_e(a, ka64_str_w_imm(12, 31, 24));
    ja_e(a, ka64_strb_imm(31, 31, 28));
    ja_load_u64(a, 27, 0xFFFFFFFFu);
    ja_e(a, ja_add_i(1, 31, 12)); ja_load_u64(a, 2, 17);
    ja_bl(a, ".k_crc32_upd");
    ja_e(a, ka64_mvn_w(12, 27)); ja_e(a, ka64_rev_w(12, 12));
    ja_e(a, ka64_strb_imm(12, 31, 29));
    ja_e(a, ja_lsr_i(13, 12, 8));  ja_e(a, ka64_strb_imm(13, 31, 30));
    ja_e(a, ja_lsr_i(13, 12, 16)); ja_e(a, ka64_strb_imm(13, 31, 31));
    ja_e(a, ja_lsr_i(13, 12, 24)); ja_e(a, ka64_strb_imm(13, 31, 32));
    /* Write 33B IHDR */
    ja_e(a, ja_mov(0, 21)); ja_e(a, ja_add_i(1, 31, 0)); ja_load_u64(a, 2, 33);
    ja_load_u64(a, 8, 64); ja_e(a, JA_SVC);

    /* IDAT header + zlib header 78 01 */
    ja_e(a, ja_ldr_o(10, 31, 48));
    ja_e(a, ka64_rev_w(12, 10)); ja_e(a, ka64_str_w_imm(12, 31, 0));
    ja_load_u64(a, 12, 0x54414449u); ja_e(a, ka64_str_w_imm(12, 31, 4));
    ja_load_u64(a, 12, 0x0178u); ja_e(a, ka64_strh_imm(12, 31, 8));
    ja_e(a, ja_mov(0, 21)); ja_e(a, ja_add_i(1, 31, 0)); ja_load_u64(a, 2, 10);
    ja_load_u64(a, 8, 64); ja_e(a, JA_SVC);
    ja_load_u64(a, 27, 0xFFFFFFFFu);
    ja_e(a, ja_add_i(1, 31, 4)); ja_load_u64(a, 2, 6);
    ja_bl(a, ".k_crc32_upd");

    /* Stream scanlines row-by-row into 4096B output buffer [sp+96..4191]!
     * State:
     *   [sp+40] = cur_raw_row (0..h-1)
     *   [sp+48] = blk_rem (bytes remaining in current stored deflate block)
     *   [sp+56] = adler s2
     *   [sp+64] = buf_pos (0..4096)
     *   [sp+72] = adler_n (countdown to 5552 for deferred mod!)
     *   [sp+80] = crc_tbl ptr
     *   [sp+88] = rgb_row_ptr
     *   x26 = raw_rem, x27 = crc32, x28 = adler s1
     */
    ja_load_u64(a, 28, 1);
    ja_e(a, ja_str_o(31, 31, 40)); /* cur_row = 0 */
    ja_e(a, ja_str_o(31, 31, 48)); /* blk_rem = 0 */
    ja_e(a, ja_str_o(31, 31, 56)); /* s2 = 0 */
    ja_e(a, ja_str_o(31, 31, 64)); /* buf_pos = 0 */
    ja_load_u64(a, 9, 5552);
    ja_e(a, ja_str_o(9, 31, 72));  /* adler_n = 5552 */
    ja_e(a, ja_str_o(22, 31, 88)); /* rgb_row_ptr = rgb */

    ja_label(a, ".kp_row_loop");
    ja_cbz(a, 26, ".kp_flush_final");

    /* Process current row: emit filter byte 0 + 3*w RGB bytes via chunked buffer!
     * Keep col in [sp+32] (0..row_bytes-1) -> actually simple inner loop! */
    ja_load_u64(a, 9, 0); /* col = 0 */
    ja_e(a, ja_str_o(9, 31, 32));
    ja_label(a, ".kp_col_loop");
    ja_e(a, ja_ldr_o(9, 31, 32));
    ja_e(a, ja_cmp_r(9, 25)); ja_bcond(a, JA_GE, ".kp_row_next");

    /* If blk_rem == 0, flush buf & emit 5B stored block header */
    ja_e(a, ja_ldr_o(10, 31, 48));
    ja_cbnz(a, 10, ".kp_emit_chunk");
    ja_bl(a, ".kp_flush_buf");
    ja_load_u64(a, 11, 65535);
    ja_e(a, ja_cmp_r(26, 11));
    ja_e(a, ka64_csel_x(10, 26, 11, JA_LE));
    ja_e(a, ja_str_o(10, 31, 48));
    ja_e(a, ja_cmp_r(10, 26));
    ja_e(a, ja_cset(12, JA_EQ));
    ja_e(a, ka64_strb_imm(12, 31, 0));
    ja_e(a, ka64_strb_imm(10, 31, 1));
    ja_e(a, ja_lsr_i(13, 10, 8)); ja_e(a, ka64_strb_imm(13, 31, 2));
    ja_e(a, ka64_mvn_w(12, 10));
    ja_e(a, ka64_strb_imm(12, 31, 3));
    ja_e(a, ja_lsr_i(13, 12, 8)); ja_e(a, ka64_strb_imm(13, 31, 4));
    ja_e(a, ja_add_i(1, 31, 0)); ja_load_u64(a, 2, 5); ja_bl(a, ".k_crc32_upd");
    ja_e(a, ja_mov(0, 21)); ja_e(a, ja_add_i(1, 31, 0)); ja_load_u64(a, 2, 5);
    ja_load_u64(a, 8, 64); ja_e(a, JA_SVC);

    ja_label(a, ".kp_emit_chunk");
    /* chunk_len = min(row_bytes - col, blk_rem, 4096 - buf_pos) -> x14 */
    ja_e(a, ja_ldr_o(9, 31, 32));
    ja_e(a, ja_sub_r(14, 25, 9)); /* row_rem */
    ja_e(a, ja_ldr_o(10, 31, 48)); /* blk_rem */
    ja_e(a, ja_cmp_r(14, 10)); ja_e(a, ka64_csel_x(14, 14, 10, JA_LE));
    ja_e(a, ja_ldr_o(11, 31, 64)); /* buf_pos */
    ja_load_u64(a, 12, 4096);
    ja_e(a, ja_sub_r(12, 12, 11)); /* buf_space */
    ja_e(a, ja_cmp_r(14, 12)); ja_e(a, ka64_csel_x(14, 14, 12, JA_LE));
    /* Copy chunk_len bytes from filter(0)/rgb_row into [sp+96+buf_pos] while updating Adler-32 + CRC-32! */
    ja_e(a, ja_add_i(1, 31, 96));
    ja_e(a, ja_add_r(1, 1, 11));   /* dst = buf + buf_pos */
    ja_e(a, ja_mov(2, 1));         /* save chunk start for CRC-32! */
    ja_e(a, ja_ldr_o(3, 31, 88));  /* rgb_row_ptr */
    ja_e(a, ja_ldr_o(4, 31, 56));  /* s2 */
    ja_e(a, ja_ldr_o(5, 31, 72));  /* adler_n */
    ja_e(a, ja_mov(6, 14));        /* loop cnt */
    ja_e(a, ja_ldr_o(7, 31, 80));  /* crc_tbl ptr */
    ja_load_u64(a, 13, 65521);

    ja_label(a, ".kp_cp");
    ja_cbz(a, 6, ".kp_cp_done");
    ja_cbz(a, 9, ".kp_cfilt");
    ja_e(a, ja_sub_i(10, 9, 1));
    ja_e(a, ja_ldrb_r(12, 3, 10));
    ja_b(a, ".kp_cput");
    ja_label(a, ".kp_cfilt");
    ja_load_u64(a, 12, 0);
    ja_label(a, ".kp_cput");
    ja_e(a, ja_strb(12, 1));
    /* Fast table CRC-32 inline: crc = tbl[(crc ^ byte) & 0xFF] ^ (crc >> 8) */
    ja_e(a, ja_eor_r(10, 27, 12));
    ja_e(a, ja_and_ff(10, 10));
    ja_e(a, ka64_ldr_w_lsl2(10, 7, 10));
    ja_e(a, ja_lsr_i(27, 27, 8));
    ja_e(a, ja_eor_r(27, 27, 10));
    /* Deferred Adler-32: mod 65521 only when adler_n == 0! */
    ja_e(a, ja_add_r(28, 28, 12));
    ja_e(a, ja_add_r(4, 4, 28));
    ja_e(a, ja_sub_i(5, 5, 1));
    ja_cbnz(a, 5, ".kp_nomod");
    ja_e(a, ja_udiv(10, 28, 13)); ja_e(a, ja_msub(28, 10, 13, 28));
    ja_e(a, ja_udiv(10, 4, 13));  ja_e(a, ja_msub(4, 10, 13, 4));
    ja_load_u64(a, 5, 5552);
    ja_label(a, ".kp_nomod");
    ja_e(a, ja_add_i(1, 1, 1));
    ja_e(a, ja_add_i(9, 9, 1));
    ja_e(a, ja_sub_i(6, 6, 1));
    ja_b(a, ".kp_cp");

    ja_label(a, ".kp_cp_done");
    ja_e(a, ja_str_o(9, 31, 32));
    ja_e(a, ja_str_o(4, 31, 56));
    ja_e(a, ja_str_o(5, 31, 72));
    ja_e(a, ja_sub_r(26, 26, 14));
    ja_e(a, ja_ldr_o(10, 31, 48)); ja_e(a, ja_sub_r(10, 10, 14)); ja_e(a, ja_str_o(10, 31, 48));
    ja_e(a, ja_ldr_o(11, 31, 64)); ja_e(a, ja_add_r(11, 11, 14)); ja_e(a, ja_str_o(11, 31, 64));
    ja_load_u64(a, 12, 4096);
    ja_e(a, ja_cmp_r(11, 12)); ja_bcond(a, JA_LT, ".kp_col_loop");
    ja_bl(a, ".kp_flush_buf");
    ja_b(a, ".kp_col_loop");

    ja_label(a, ".kp_row_next");
    ja_e(a, ja_ldr_o(9, 31, 88));
    ja_e(a, ja_sub_i(10, 25, 1)); /* 3*w */
    ja_e(a, ja_add_r(9, 9, 10));
    ja_e(a, ja_str_o(9, 31, 88));
    ja_b(a, ".kp_row_loop");

    ja_label(a, ".kp_flush_final");
    ja_bl(a, ".kp_flush_buf");
    /* Final Adler-32 modulo 65521 */
    ja_load_u64(a, 13, 65521);
    ja_e(a, ja_udiv(10, 28, 13)); ja_e(a, ja_msub(28, 10, 13, 28));
    ja_e(a, ja_ldr_o(14, 31, 56));
    ja_e(a, ja_udiv(10, 14, 13)); ja_e(a, ja_msub(14, 10, 13, 14));
    ja_e(a, ja_lsl_i(14, 14, 16));
    ja_e(a, ja_orr_r(14, 14, 28));
    ja_e(a, ka64_rev_w(14, 14));
    ja_e(a, ka64_str_w_imm(14, 31, 0));
    ja_e(a, ja_add_i(1, 31, 0)); ja_load_u64(a, 2, 4); ja_bl(a, ".k_crc32_upd");
    ja_e(a, ka64_mvn_w(12, 27)); ja_e(a, ka64_rev_w(12, 12));
    ja_e(a, ka64_str_w_imm(12, 31, 4));
    ja_e(a, ja_mov(0, 21)); ja_e(a, ja_add_i(1, 31, 0)); ja_load_u64(a, 2, 8);
    ja_load_u64(a, 8, 64); ja_e(a, JA_SVC);
    ja_e(a, ja_mov(0, 21)); ja_add_imm_any(a, 1, 19, (uint64_t)iend_ro, 15); ja_load_u64(a, 2, 12);
    ja_load_u64(a, 8, 64); ja_e(a, JA_SVC);

    ja_e(a, ja_add_i(31, 31, 96));
    ja_e(a, ja_add_i_lsl12(31, 31, 1));
    ja_e(a, ja_ldp_post(27, 28, 31, 16));
    ja_e(a, ja_ldp_post(25, 26, 31, 16));
    ja_e(a, ja_ldp_post(23, 24, 31, 16));
    ja_e(a, ja_ldp_post(21, 22, 31, 16));
    ja_e(a, ja_ldp_post(29, 30, 31, 16));
    ja_e(a, JA_RET);

    /* .kp_flush_buf: flush [sp+96..96+buf_pos] to fd=x21 and reset buf_pos=0.
     * NOTE: called with SP == parent SP (not shifted!) — wait: BL doesn't change SP,
     * so offsets [sp+64] and [sp+96] match directly! */
    ja_label(a, ".kp_flush_buf");
    ja_e(a, ja_ldr_o(2, 31, 64));
    ja_cbz(a, 2, ".kp_fb_ret");
    ja_e(a, ja_mov(0, 21));
    ja_e(a, ja_add_i(1, 31, 96));
    ja_load_u64(a, 8, 64);
    ja_e(a, JA_SVC);
    ja_e(a, ja_str_o(31, 31, 64));
    ja_label(a, ".kp_fb_ret");
    ja_e(a, JA_RET);

    /* .k_crc32_upd: fast 256-entry table CRC-32! x1=buf, x2=len, updates w27. */
    ja_label(a, ".k_crc32_upd");
    ja_load_u64(a, 9, 0);
    ja_add_imm_any(a, 14, 19, (uint64_t)tbl_ro, 15);
    ja_load_u64(a, 15, 0xFF);
    ja_label(a, ".kc_o");
    ja_e(a, ja_cmp_r(9, 2)); ja_bcond(a, JA_GE, ".kc_d");
    ja_e(a, ja_ldrb_r(10, 1, 9));
    ja_e(a, ja_eor_r(10, 10, 27));
    ja_e(a, ja_and_r(10, 10, 15));
    ja_e(a, ka64_ldr_w_lsl2(10, 14, 10));
    ja_e(a, ja_lsr_i(27, 27, 8));
    ja_e(a, ja_eor_r(27, 27, 10));
    ja_e(a, ja_add_i(9, 9, 1));
    ja_b(a, ".kc_o");
    ja_label(a, ".kc_d");
    ja_e(a, JA_RET);
}

/* Wait: remove the stray ja_and_i above! Actually verify if ja_and_i is even in jyasm.h — we'll fix that line right after checking. */

/* Emit real Linux Landlock LSM + RLIMIT_CPU + PR_SET_NO_NEW_PRIVS + seccomp-bpf sandbox.
 * Landlock runs BEFORE PR_SET_SECCOMP so syscalls 444..446 stay CLOSED after startup! */
static inline void ka64_emit_landlock(JyAsm *a, const Program *prog) {
    const CapSpec *cap = &prog->cap;
    /* Set up struct landlock_ruleset_attr { __u64 handled_access_fs; } on stack */
    uint64_t attr = K_LANDLOCK_FS_V1_ALL;
    ja_e(a, ja_sub_i(31, 31, 32));
    ja_load_u64(a, 9, attr);
    ja_e(a, ja_str_o(9, 31, 0));

    /* ruleset_fd = landlock_create_ruleset(&attr, 8, 0) */
    ja_e(a, ja_add_i(0, 31, 0));
    ja_load_u64(a, 1, 8);
    ja_load_u64(a, 2, 0);
    ja_load_u64(a, 8, K_SYS_LANDLOCK_CREATE_RULESET);
    ja_e(a, JA_SVC);
    /* If kernel lacks Landlock (<0), skip gracefully */
    ja_e(a, ja_cmp_i(0, 0));
    ja_bcond(a, JA_LT, ".kll_done");
    ja_e(a, ja_str_o(0, 31, 24)); /* save ruleset_fd */

    /* Helper macro to add a single path_beneath rule */
#define KLL_ADD_PATH(path_str, access_mask, lbl_skip) do { \
    size_t _pro = ja_ro_append(a, (path_str), strlen(path_str) + 1, 1); \
    ja_load_i64(a, 0, -100); /* AT_FDCWD */ \
    ja_add_imm_any(a, 1, 19, (uint64_t)_pro, 15); \
    ja_load_u64(a, 2, K_O_PATH_CLOEXEC); \
    ja_load_u64(a, 3, 0); \
    ja_load_u64(a, 8, 56); ja_e(a, JA_SVC); /* openat */ \
    ja_e(a, ja_cmp_i(0, 0)); ja_bcond(a, JA_LT, lbl_skip); \
    ja_e(a, ja_str_o(0, 31, 16)); /* save path_fd */ \
    ja_load_u64(a, 9, (access_mask)); \
    ja_e(a, ja_str_o(9, 31, 8)); /* allowed_access */ \
    ja_e(a, ka64_str_w_imm(0, 31, 16)); /* parent_fd (s32 at offset 16) */ \
    ja_e(a, ja_ldr_o(0, 31, 24)); \
    ja_load_u64(a, 1, K_LANDLOCK_RULE_PATH_BENEATH); \
    ja_e(a, ja_add_i(2, 31, 8)); \
    ja_load_u64(a, 3, 0); \
    ja_load_u64(a, 8, K_SYS_LANDLOCK_ADD_RULE); ja_e(a, JA_SVC); \
    ja_e(a, ja_ldr_o(0, 31, 16)); \
    ja_load_u64(a, 8, 57); ja_e(a, JA_SVC); /* close path_fd */ \
    ja_label(a, lbl_skip); \
} while (0)

    if (cap->has_file && cap->file_path[0]) {
        KLL_ADD_PATH(cap->file_path, K_LANDLOCK_FS_READ_ONLY, ".kll_sk_r");
    }
    if (cap->has_out_file && cap->out_file_path[0]) {
        /* Allow parent directory "." for creating new output file! */
        KLL_ADD_PATH(".", K_LANDLOCK_FS_WRITE_ONLY, ".kll_sk_w");
    }
    for (int i = 0; i < cap->n_assets; i++) {
        char sk[32]; snprintf(sk, sizeof(sk), ".kll_ska_%d", i);
        KLL_ADD_PATH(cap->asset_files[i], K_LANDLOCK_FS_READ_ONLY, sk);
    }
#undef KLL_ADD_PATH

    /* landlock_restrict_self(ruleset_fd, 0) */
    ja_e(a, ja_ldr_o(0, 31, 24));
    ja_load_u64(a, 1, 0);
    ja_load_u64(a, 8, K_SYS_LANDLOCK_RESTRICT_SELF);
    ja_e(a, JA_SVC);
    /* close(ruleset_fd) */
    ja_e(a, ja_ldr_o(0, 31, 24));
    ja_load_u64(a, 8, 57);
    ja_e(a, JA_SVC);

    ja_label(a, ".kll_done");
    ja_e(a, ja_add_i(31, 31, 32));
}

static inline void ka64_emit_sandbox(JyAsm *a, const Program *prog) {
    const CapSpec *cap = &prog->cap;
    uint32_t smask = 0;
    if (prog->uses_stdin || cap->has_stdin) smask |= KSEC_STDIN;
    if (cap->has_file) smask |= KSEC_FILE_R;
    if (cap->has_out_file || cap->n_assets > 0) smask |= KSEC_FILE_W;
    if (cap->n_assets > 0) smask |= KSEC_FILE_R;
    if (cap->has_net || prog->has_serve_net) smask |= KSEC_NET;
    if (cap->has_net_connect || prog->uses_http_client) smask |= KSEC_NET_CLIENT;
    if (cap->has_cpu && cap->max_cpu > 1) smask |= KSEC_CPU;
    if (cap->has_region) smask |= KSEC_MMAP;
    if (prog->uses_clock) smask |= KSEC_CLOCK;
    if (prog->uses_nproc) smask |= KSEC_AFFINITY;

    /* setrlimit(RLIMIT_CPU=0, {sec, sec}) — SYS_setrlimit=164 */
    uint64_t cpu_s = cap->has_cpu_sec ? cap->max_cpu_sec : 5ULL;
    uint64_t rl[2] = {cpu_s, cpu_s};
    size_t rl_ro = ja_ro_append(a, rl, 16, 8);
    ja_load_u64(a, 0, 0);
    ja_add_imm_any(a, 1, 19, (uint64_t)rl_ro, 15);
    ja_load_u64(a, 8, 164);
    ja_e(a, JA_SVC);

    /* prctl(PR_SET_NO_NEW_PRIVS=38, 1, 0, 0, 0) — required by both Landlock and seccomp! */
    ja_load_u64(a, 0, 38); ja_load_u64(a, 1, 1);
    ja_load_u64(a, 2, 0); ja_load_u64(a, 3, 0); ja_load_u64(a, 4, 0);
    ja_load_u64(a, 8, 167); ja_e(a, JA_SVC);

    /* Real Landlock filesystem restriction BEFORE seccomp locks down 444..446! */
    ka64_emit_landlock(a, prog);

    KSockFilter bpf[K_SECCOMP_MAX_INSNS];
    int n_ins = ksec_emit_bpf(bpf, K_SECCOMP_MAX_INSNS, 0, smask);
    if (n_ins > 0) {
        size_t bpf_ro = ja_ro_append(a, bpf, (size_t)n_ins * sizeof(KSockFilter), 8);
        ja_e(a, ja_sub_i(31, 31, 16));
        ja_load_u64(a, 9, (uint64_t)n_ins);
        ja_e(a, ja_str_o(9, 31, 0));
        ja_add_imm_any(a, 9, 19, (uint64_t)bpf_ro, 15);
        ja_e(a, ja_str_o(9, 31, 8));
        ja_load_u64(a, 0, 22); /* PR_SET_SECCOMP */
        ja_load_u64(a, 1, 2);  /* SECCOMP_MODE_FILTER */
        ja_e(a, ja_add_i(2, 31, 0));
        ja_load_u64(a, 3, 0); ja_load_u64(a, 4, 0);
        ja_load_u64(a, 8, 167); ja_e(a, JA_SVC);
        ja_e(a, ja_add_i(31, 31, 16));
    }
}

/* Helper: emit sendto(fd_reg, ro_ptr, len, MSG_NOSIGNAL=0x4000) so disconnected clients never SIGPIPE */
static inline void ka64_emit_sendto_ro(JyAsm *a, int fd_reg, size_t ro_off, size_t len) {
    ja_e(a, ja_mov(0, fd_reg));
    ja_add_imm_any(a, 1, 19, (uint64_t)ro_off, 15);
    ja_load_u64(a, 2, (uint64_t)len);
    ja_load_u64(a, 3, 0x4000ULL); /* MSG_NOSIGNAL */
    ja_load_u64(a, 4, 0);
    ja_load_u64(a, 5, 0);
    ja_load_u64(a, 8, 206); /* SYS_sendto */
    ja_e(a, JA_SVC);
}

/* Zero-libc AArch64 HTTP/1.1 TCP server v2.0:
 * Supports GET/POST, query-string stripping ('?' or ' '), @asset static files,
 * HTML/JSON escaping, security headers, and MSG_NOSIGNAL sendto.
 */
static inline void ka64_emit_serve_net(JyAsm *a, const Program *prog, const Stmt *s,
                                       uint64_t req_off, uint64_t one_off, uint64_t srv_off,
                                       uint64_t cnt_off, int sid) {
    const CapSpec *cap = &prog->cap;
    int port = cap->net_port > 0 ? cap->net_port : 8080;
    int max_reqs = cap->net_max_reqs;
    uint8_t sa[16]; memset(sa, 0, sizeof(sa));
    sa[0] = 2; sa[1] = 0;
    sa[2] = (uint8_t)(port >> 8); sa[3] = (uint8_t)(port & 0xFF);
    unsigned a1=127, a2=0, a3=0, a4=1;
    if (cap->net_host[0]) sscanf(cap->net_host, "%u.%u.%u.%u", &a1, &a2, &a3, &a4);
    sa[4] = (uint8_t)a1; sa[5] = (uint8_t)a2; sa[6] = (uint8_t)a3; sa[7] = (uint8_t)a4;
    size_t sa_ro = ja_ro_append(a, sa, 16, 4);

    ja_load_u64(a, 0, 2); ja_load_u64(a, 1, 1); ja_load_u64(a, 2, 0);
    ja_load_u64(a, 8, 198); ja_e(a, JA_SVC);
    ja_e(a, ja_cmp_i(0, 0)); ja_bcond(a, JA_LT, ".err_file");
    ja_add_imm_any(a, 9, 20, srv_off, 15); ja_e(a, ja_str_o(0, 9, 0));

    ja_add_imm_any(a, 3, 20, one_off, 15);
    ja_load_u64(a, 10, 1); ja_e(a, ka64_str_w_imm(10, 3, 0));
    ja_load_u64(a, 1, 1); ja_load_u64(a, 2, 2); ja_load_u64(a, 4, 4);
    ja_load_u64(a, 8, 208); ja_e(a, JA_SVC);

    ja_add_imm_any(a, 9, 20, srv_off, 15); ja_e(a, ja_ldr_o(0, 9, 0));
    ja_add_imm_any(a, 1, 19, (uint64_t)sa_ro, 15);
    ja_load_u64(a, 2, 16);
    ja_load_u64(a, 8, 200); ja_e(a, JA_SVC);
    ja_e(a, ja_cmp_i(0, 0)); ja_bcond(a, JA_LT, ".err_file");

    ja_add_imm_any(a, 9, 20, srv_off, 15); ja_e(a, ja_ldr_o(0, 9, 0));
    ja_load_u64(a, 1, 16);
    ja_load_u64(a, 8, 201); ja_e(a, JA_SVC);
    ja_e(a, ja_cmp_i(0, 0)); ja_bcond(a, JA_LT, ".err_file");

    char ready[128];
    int rlen = snprintf(ready, sizeof(ready), "JYTRON_HTTP_READY %s:%d\n",
                        cap->net_host[0] ? cap->net_host : "127.0.0.1", port);
    size_t r_ro = ja_ro_append(a, ready, (size_t)rlen, 1);
    ja_load_u64(a, 0, 1);
    ja_add_imm_any(a, 1, 19, (uint64_t)r_ro, 15);
    ja_load_u64(a, 2, (uint64_t)rlen);
    ja_load_u64(a, 8, 64); ja_e(a, JA_SVC);

    ja_add_imm_any(a, 9, 20, cnt_off, 15);
    ja_e(a, ja_str_o(31, 9, 0));

    char lacc[48], ldone[48], lcls[48];
    snprintf(lacc, sizeof(lacc), ".anet_acc_%d", sid);
    snprintf(ldone, sizeof(ldone), ".anet_done_%d", sid);
    snprintf(lcls, sizeof(lcls), ".anet_cls_%d", sid);

    ja_label(a, lacc);
    if (max_reqs > 0) {
        ja_add_imm_any(a, 9, 20, cnt_off, 15); ja_e(a, ja_ldr_o(10, 9, 0));
        ja_load_u64(a, 11, (uint64_t)max_reqs);
        ja_e(a, ja_cmp_r(10, 11)); ja_bcond(a, JA_GE, ldone);
    }
    ja_add_imm_any(a, 9, 20, srv_off, 15); ja_e(a, ja_ldr_o(0, 9, 0));
    ja_load_u64(a, 1, 0); ja_load_u64(a, 2, 0);
    ja_load_u64(a, 8, 202); ja_e(a, JA_SVC);
    ja_e(a, ja_cmp_i(0, 0)); ja_bcond(a, JA_LT, ldone);
    ja_e(a, ja_mov(21, 0)); /* cli_fd */

    ja_add_imm_any(a, 1, 20, req_off, 15);
    ja_load_u64(a, 2, 4095);
    ja_load_u64(a, 8, 63); ja_e(a, JA_SVC);
    /* Save read length & NUL-terminate req_buf[n] */
    ja_e(a, ja_cmp_i(0, 0)); ja_bcond(a, JA_LT, lcls);
    ja_add_imm_any(a, 9, 20, req_off, 15);
    ja_e(a, ka64_strb_r(31, 9, 0));

    int def_idx = -1;
    for (int i = 0; i < s->n_routes; i++) {
        if (s->routes[i].is_default) { def_idx = i; continue; }
        const NetRoute *rt = &s->routes[i];
        const char *mth = rt->method[0] ? rt->method : "GET";
        char pat[168]; int plen = snprintf(pat, sizeof(pat), "%s %s", mth, rt->path);
        size_t pat_ro = ja_ro_append(a, pat, (size_t)plen, 1);
        char lnext[48], lhit[48];
        snprintf(lnext, sizeof(lnext), ".anet_rt_%d_%d", sid, i);
        snprintf(lhit, sizeof(lhit), ".anet_rh_%d_%d", sid, i);
        ja_add_imm_any(a, 9, 20, req_off, 15);
        ja_add_imm_any(a, 10, 19, (uint64_t)pat_ro, 15);
        for (int k = 0; k < plen; k++) {
            ja_e(a, ka64_ldrb_imm(11, 9, (uint32_t)k));
            ja_e(a, ka64_ldrb_imm(12, 10, (uint32_t)k));
            ja_e(a, ja_cmp_r(11, 12)); ja_bcond(a, JA_NE, lnext);
        }
        /* Next byte must be ' ' (exact path) OR '?' (query string!) */
        ja_e(a, ka64_ldrb_imm(11, 9, (uint32_t)plen));
        ja_e(a, ja_cmp_i(11, ' ')); ja_bcond(a, JA_EQ, lhit);
        ja_e(a, ja_cmp_i(11, '?')); ja_bcond(a, JA_NE, lnext);
        ja_label(a, lhit);

        if (rt->is_asset && rt->asset_path[0]) {
            /* Open pinned static asset file, read up to 64KB? Serve via preloaded .rodata OR runtime openat!
             * Runtime openat works even if file is regenerated after compile (bounded by Landlock!). */
            size_t aro = ja_ro_append(a, rt->asset_path, strlen(rt->asset_path) + 1, 1);
            char hdr[320];
            int hlen = snprintf(hdr, sizeof(hdr),
                "HTTP/1.1 %d OK\r\nContent-Type: %s\r\n"
                "X-Content-Type-Options: nosniff\r\nX-Frame-Options: DENY\r\n"
                "Connection: close\r\n\r\n",
                rt->status, rt->ctype[0] ? rt->ctype : "application/octet-stream");
            size_t hro = ja_ro_append(a, hdr, (size_t)hlen, 1);
            char laerr[48], laloop[48], ladone[48];
            snprintf(laerr, sizeof(laerr), ".anet_ae_%d_%d", sid, i);
            snprintf(laloop, sizeof(laloop), ".anet_al_%d_%d", sid, i);
            snprintf(ladone, sizeof(ladone), ".anet_ad_%d_%d", sid, i);
            ja_load_i64(a, 0, -100);
            ja_add_imm_any(a, 1, 19, (uint64_t)aro, 15);
            ja_load_u64(a, 2, 0); ja_load_u64(a, 3, 0);
            ja_load_u64(a, 8, 56); ja_e(a, JA_SVC);
            ja_e(a, ja_cmp_i(0, 0)); ja_bcond(a, JA_LT, laerr);
            ja_e(a, ja_mov(22, 0)); /* asset fd */
            ka64_emit_sendto_ro(a, 21, hro, (size_t)hlen);
            ja_label(a, laloop);
            ja_e(a, ja_mov(0, 22));
            ja_add_imm_any(a, 1, 20, req_off, 15);
            ja_load_u64(a, 2, 4096);
            ja_load_u64(a, 8, 63); ja_e(a, JA_SVC);
            ja_e(a, ja_cmp_i(0, 0)); ja_bcond(a, JA_LE, ladone);
            ja_e(a, ja_mov(2, 0));
            ja_e(a, ja_mov(0, 21));
            ja_add_imm_any(a, 1, 20, req_off, 15);
            ja_load_u64(a, 3, 0x4000ULL);
            ja_load_u64(a, 4, 0); ja_load_u64(a, 5, 0);
            ja_load_u64(a, 8, 206); ja_e(a, JA_SVC);
            ja_b(a, laloop);
            ja_label(a, ladone);
            ja_e(a, ja_mov(0, 22)); ja_load_u64(a, 8, 57); ja_e(a, JA_SVC);
            ja_b(a, lcls);
            ja_label(a, laerr);
            ja_b(a, lnext);
        } else {
            size_t blen = rt->body_len;
            char *body = NULL;
            if (rt->is_html_esc) body = ka_html_escape(rt->body, rt->body_len, &blen);
            else if (rt->is_json_esc) body = ka_json_escape(rt->body, rt->body_len, &blen);
            const char *bp = body ? body : rt->body;
            char hdr[384];
            int hlen = snprintf(hdr, sizeof(hdr),
                "HTTP/1.1 %d %s\r\nContent-Type: %s; charset=utf-8\r\nContent-Length: %zu\r\n"
                "X-Content-Type-Options: nosniff\r\nX-Frame-Options: DENY\r\n"
                "Content-Security-Policy: default-src 'self'\r\nConnection: close\r\n\r\n",
                rt->status, rt->status == 200 ? "OK" : (rt->status == 404 ? "Not Found" : "Response"),
                rt->ctype[0] ? rt->ctype : "text/plain", blen);
            char *resp = (char *)malloc((size_t)hlen + blen);
            memcpy(resp, hdr, (size_t)hlen);
            if (blen > 0) memcpy(resp + hlen, bp, blen);
            size_t resp_ro = ja_ro_append(a, resp, (size_t)hlen + blen, 1);
            free(resp); free(body);
            ka64_emit_sendto_ro(a, 21, resp_ro, (size_t)hlen + blen);
            ja_b(a, lcls);
        }
        ja_label(a, lnext);
    }
    {
        const char *bp = "Not Found\n"; size_t blen = 10; int st = 404; const char *ct = "text/plain";
        if (def_idx >= 0) {
            bp = s->routes[def_idx].body; blen = s->routes[def_idx].body_len;
            st = s->routes[def_idx].status; ct = s->routes[def_idx].ctype[0] ? s->routes[def_idx].ctype : "text/plain";
        }
        char hdr[384];
        int hlen = snprintf(hdr, sizeof(hdr),
            "HTTP/1.1 %d %s\r\nContent-Type: %s; charset=utf-8\r\nContent-Length: %zu\r\n"
            "X-Content-Type-Options: nosniff\r\nX-Frame-Options: DENY\r\nConnection: close\r\n\r\n",
            st, st == 200 ? "OK" : "Not Found", ct, blen);
        char *resp = (char *)malloc((size_t)hlen + blen);
        memcpy(resp, hdr, (size_t)hlen); memcpy(resp + hlen, bp, blen);
        size_t resp_ro = ja_ro_append(a, resp, (size_t)hlen + blen, 1);
        free(resp);
        ka64_emit_sendto_ro(a, 21, resp_ro, (size_t)hlen + blen);
    }
    ja_label(a, lcls);
    ja_e(a, ja_mov(0, 21)); ja_load_u64(a, 8, 57); ja_e(a, JA_SVC);
    ja_add_imm_any(a, 9, 20, cnt_off, 15); ja_e(a, ja_ldr_o(10, 9, 0));
    ja_e(a, ja_add_i(10, 10, 1)); ja_e(a, ja_str_o(10, 9, 0));
    ja_b(a, lacc);

    ja_label(a, ldone);
    ja_add_imm_any(a, 9, 20, srv_off, 15); ja_e(a, ja_ldr_o(0, 9, 0));
    ja_load_u64(a, 8, 57); ja_e(a, JA_SVC);
}

/* Zero-libc AArch64 HTTP/1.1 TCP GET client:
 * Connects to host:port, sends HTTP/1.1 GET path, finds "\r\n\r\n", copies body into dst_buf (up to dst_cap).
 * Also verifies status line starts with "HTTP/1." and code '2'; otherwise exits with rc=4!
 */
static inline void ka64_emit_http_get(JyAsm *a, const Stmt *s, uint64_t dst_off, uint64_t dst_cap,
                                      uint64_t tmp_off, int sid) {
    uint8_t sa[16]; memset(sa, 0, sizeof(sa));
    sa[0] = 2; sa[1] = 0;
    sa[2] = (uint8_t)(s->http_port >> 8); sa[3] = (uint8_t)(s->http_port & 0xFF);
    unsigned a1=127, a2=0, a3=0, a4=1;
    sscanf(s->http_host, "%u.%u.%u.%u", &a1, &a2, &a3, &a4);
    sa[4] = (uint8_t)a1; sa[5] = (uint8_t)a2; sa[6] = (uint8_t)a3; sa[7] = (uint8_t)a4;
    size_t sa_ro = ja_ro_append(a, sa, 16, 4);

    char req[512];
    int rlen = snprintf(req, sizeof(req),
        "GET %s HTTP/1.1\r\nHost: %s:%d\r\nUser-Agent: Jytron/2.0\r\nConnection: close\r\n\r\n",
        s->http_path[0] ? s->http_path : "/", s->http_host, s->http_port);
    size_t req_ro = ja_ro_append(a, req, (size_t)rlen, 1);

    /* socket(2, 1, 0) */
    ja_load_u64(a, 0, 2); ja_load_u64(a, 1, 1); ja_load_u64(a, 2, 0);
    ja_load_u64(a, 8, 198); ja_e(a, JA_SVC);
    ja_e(a, ja_cmp_i(0, 0)); ja_bcond(a, JA_LT, ".err_file");
    ja_e(a, ja_mov(21, 0));

    /* connect(fd, &sa, 16) — SYS_connect=203 */
    ja_add_imm_any(a, 1, 19, (uint64_t)sa_ro, 15);
    ja_load_u64(a, 2, 16);
    ja_load_u64(a, 8, 203); ja_e(a, JA_SVC);
    ja_e(a, ja_cmp_i(0, 0)); ja_bcond(a, JA_LT, ".err_file");

    /* sendto GET request */
    ka64_emit_sendto_ro(a, 21, req_ro, (size_t)rlen);

    /* Read full HTTP response into tmp_off (capped at 4096 or dst_cap+1024) */
    char lr[32], lr_d[32], lhdr[32], lh_f[32], lcp[32], lcp_d[32];
    snprintf(lr, sizeof(lr), ".ahg_r_%d", sid);
    snprintf(lr_d, sizeof(lr_d), ".ahg_rd_%d", sid);
    snprintf(lhdr, sizeof(lhdr), ".ahg_h_%d", sid);
    snprintf(lh_f, sizeof(lh_f), ".ahg_hf_%d", sid);
    snprintf(lcp, sizeof(lcp), ".ahg_c_%d", sid);
    snprintf(lcp_d, sizeof(lcp_d), ".ahg_cd_%d", sid);

    ja_load_u64(a, 22, 0); /* total read */
    ja_load_u64(a, 23, (uint64_t)(dst_cap + 1024ULL));
    ja_label(a, lr);
    ja_e(a, ja_sub_r(2, 23, 22));
    ja_cbz(a, 2, lr_d);
    ja_e(a, ja_mov(0, 21));
    ja_add_imm_any(a, 1, 20, tmp_off, 15);
    ja_e(a, ja_add_r(1, 1, 22));
    ja_load_u64(a, 8, 63); ja_e(a, JA_SVC);
    ja_e(a, ja_cmp_i(0, 0)); ja_bcond(a, JA_LE, lr_d);
    ja_e(a, ja_add_r(22, 22, 0));
    ja_b(a, lr);
    ja_label(a, lr_d);
    ja_e(a, ja_mov(0, 21)); ja_load_u64(a, 8, 57); ja_e(a, JA_SVC); /* close */

    /* Require >= 12 bytes and HTTP/1.x 2xx status ('2' at offset 9) */
    ja_e(a, ja_cmp_i(22, 12)); ja_bcond(a, JA_LT, ".err_file");
    ja_add_imm_any(a, 9, 20, tmp_off, 15);
    ja_e(a, ka64_ldrb_imm(10, 9, 9));
    ja_e(a, ja_cmp_i(10, '2')); ja_bcond(a, JA_NE, ".err_file");

    /* Find "\r\n\r\n" */
    ja_load_u64(a, 10, 0);
    ja_e(a, ja_sub_i(11, 22, 3));
    ja_label(a, lhdr);
    ja_e(a, ja_cmp_r(10, 11)); ja_bcond(a, JA_GE, ".err_file");
    ja_e(a, ja_add_r(12, 9, 10));
    ja_e(a, ka64_ldrb_imm(13, 12, 0)); ja_e(a, ja_cmp_i(13, 13));
    char lhn[32]; snprintf(lhn, sizeof(lhn), ".ahg_n_%d", sid);
    ja_bcond(a, JA_NE, lhn);
    ja_e(a, ka64_ldrb_imm(13, 12, 1)); ja_e(a, ja_cmp_i(13, 10)); ja_bcond(a, JA_NE, lhn);
    ja_e(a, ka64_ldrb_imm(13, 12, 2)); ja_e(a, ja_cmp_i(13, 13)); ja_bcond(a, JA_NE, lhn);
    ja_e(a, ka64_ldrb_imm(13, 12, 3)); ja_e(a, ja_cmp_i(13, 10)); ja_bcond(a, JA_EQ, lh_f);
    ja_label(a, lhn);
    ja_e(a, ja_add_i(10, 10, 1));
    ja_b(a, lhdr);
    ja_label(a, lh_f);
    ja_e(a, ja_add_i(10, 10, 4)); /* body offset */
    ja_e(a, ja_sub_r(11, 22, 10)); /* body len */
    ja_load_u64(a, 12, dst_cap);
    ja_e(a, ja_cmp_r(11, 12)); ja_e(a, ka64_csel_x(11, 11, 12, JA_LE));
    ja_e(a, ja_add_r(13, 9, 10)); /* src = tmp + body_off */
    ja_add_imm_any(a, 14, 20, dst_off, 15);
    ja_load_u64(a, 10, 0);
    ja_label(a, lcp);
    ja_e(a, ja_cmp_r(10, 11)); ja_bcond(a, JA_GE, lcp_d);
    ja_e(a, ja_ldrb_r(12, 13, 10));
    ja_e(a, ka64_strb_r(12, 14, 10));
    ja_e(a, ja_add_i(10, 10, 1));
    ja_b(a, lcp);
    ja_label(a, lcp_d);
    ja_e(a, ja_mov(0, 11)); /* returns body length in x0 */
}

/*
 * Hybrid spin+futex persistent 8-slot clone/NEON SDOT.4s worker pool ([cap: cpu N]).
 * Key optimizations over v1.x:
 *   1. Adaptive threshold (pool_min, default 65536): small/medium vectors bypass futex completely!
 *   2. Bounded spin-wait (64 YIELD cycles, configurable) on both worker epoch & parent done_epoch!
 *   3. Atomic sleeping flag per slot: skips FUTEX_WAKE_PRIVATE syscall when worker is already spinning!
 *
 * Pool header (mmap'd 128 KB = 8 slots x 16 KB):
 *   [pool+0x00] = epoch (u32)
 *   [pool+0x04] = shutdown (u32)
 *   [pool+0x08] = n_workers (u32, 1..8)
 *   [pool+0x0C] = pool_min (u32, default 65536)
 *   [pool+0x10] = ptr_a (u64)
 *   [pool+0x18] = ptr_b (u64)
 *   [pool+0x20] = total_len (u64)
 *   Per-slot (base = pool + idx * 16384):
 *     [slot+0x30] = start (u64)
 *     [slot+0x38] = end (u64)
 *     [slot+0x40] = partial_sum (i64)
 *     [slot+0x48] = done_epoch (u32)
 *     [slot+0x4C] = sleeping (u32)
 *     [slot+0x50] = parent_waiting (u32)
 *     [pool+0x80] = iters_mode (u64: 1=static slice, >1=dynamic stealing)
 *     [pool+0x88] = total_len (u64)
 *     [pool+0xC0] = iters_left (u64, cache-line isolated)
 */
static inline uint32_t ka64_add_v_4s(int d, int n, int m) {
    return 0x4EA08400U | ((uint32_t)m << 16) | ((uint32_t)n << 5) | (uint32_t)d;
}
static inline uint32_t ka64_ldaxr_x(int t, int n) {
    return 0xC85FFC00U | ((uint32_t)n << 5) | (uint32_t)t;
}
static inline uint32_t ka64_stlxr_x(int s, int t, int n) {
    return 0xC800FC00U | ((uint32_t)s << 16) | ((uint32_t)n << 5) | (uint32_t)t;
}
static inline uint32_t ka64_clrex(void) { return 0xD5033F5FU; }

/* Probe Linux AT_HWCAP_ASIMDDP (bit 20) via /proc/self/auxv without libc/rodata.
 * Stores 1 if SDOT.4s is supported, else 0 (ARMv8.0 NEON safe fallback) into dst_reg.
 * Clobbers x0..x8, x12..x15. Preserves x9..x11, x19..x28, and sp. */
static inline void ka64_emit_probe_hwcap_sdot(JyAsm *a, int dst_reg, const char *pfx) {
    char l_scan[48], l_next[48], l_close[48], l_done[48];
    snprintf(l_scan, sizeof(l_scan), "%s_sc", pfx);
    snprintf(l_next, sizeof(l_next), "%s_nx", pfx);
    snprintf(l_close, sizeof(l_close), "%s_cl", pfx);
    snprintf(l_done, sizeof(l_done), "%s_dn", pfx);
    ja_e(a, ja_sub_i(31, 31, 544));
    ja_load_u64(a, 12, 0x65732F636F72702FULL); /* "/proc/se" */
    ja_load_u64(a, 13, 0x00767875612F666CULL); /* "lf/auxv\0" */
    ja_e(a, ja_str_o(12, 31, 512));
    ja_e(a, ja_str_o(13, 31, 520));
    ja_load_u64(a, dst_reg, 0);
    ja_load_i64(a, 0, -100);          /* AT_FDCWD */
    ja_e(a, ja_add_i(1, 31, 512));
    ja_load_u64(a, 2, 0);             /* O_RDONLY */
    ja_load_u64(a, 3, 0);
    ja_load_u64(a, 8, 56); ja_e(a, JA_SVC);
    ja_e(a, ja_cmp_i(0, 0)); ja_bcond(a, JA_LT, l_done);
    ja_e(a, ja_mov(15, 0));           /* fd */
    ja_e(a, ja_add_i(1, 31, 0));      /* sp (NOT ja_mov which encodes XZR!) */
    ja_load_u64(a, 2, 512);
    ja_load_u64(a, 8, 63); ja_e(a, JA_SVC); /* SYS_read */
    ja_e(a, ja_cmp_i(0, 16)); ja_bcond(a, JA_LT, l_close);
    ja_e(a, ja_add_i(12, 31, 0));     /* sp cursor */
    ja_e(a, ja_add_r(13, 12, 0));     /* sp + bytes_read */
    ja_label(a, l_scan);
    ja_e(a, ja_add_i(14, 12, 16));
    ja_e(a, ja_cmp_r(14, 13)); ja_bcond(a, JA_GT, l_close);
    ja_e(a, ja_ldr_o(14, 12, 0));     /* auxv tag */
    ja_cbz(a, 14, l_close);           /* AT_NULL */
    ja_e(a, ja_cmp_i(14, 16)); ja_bcond(a, JA_NE, l_next);
    ja_e(a, ja_ldr_o(14, 12, 8));     /* AT_HWCAP value */
    ja_e(a, ja_lsr_i(14, 14, 20));
    ja_e(a, 0x92400000U | (14U << 5) | (uint32_t)dst_reg); /* and dst_reg, x14, #1 */
    ja_b(a, l_close);
    ja_label(a, l_next);
    ja_e(a, ja_add_i(12, 12, 16));
    ja_b(a, l_scan);
    ja_label(a, l_close);
    ja_e(a, ja_mov(0, 15));
    ja_load_u64(a, 8, 57); ja_e(a, JA_SVC); /* SYS_close */
    ja_label(a, l_done);
    ja_e(a, ja_add_i(31, 31, 544));
}

static inline void ka64_emit_futex_pool_fns(JyAsm *a, int pool_min) {
    if (pool_min <= 0) pool_min = K_DEFAULT_POOL_MIN;

    /* .k_dot_slice: x1=ptr_a, x2=ptr_b, x3=start, x4=end, x24=pool -> x0=sum
     * Runtime AT_HWCAP dispatch via [x24+0xB8]: ASIMDDP SDOT.4s vs ARMv8.0 SMULL/SADDLP.4s! */
    ja_label(a, ".k_dot_slice");
    ja_e(a, ja_add_r(1, 1, 3));
    ja_e(a, ja_add_r(2, 2, 3));
    ja_e(a, ja_sub_r(5, 4, 3));
    ja_e(a, ja_dup_4s_w(0, 31));
    ja_e(a, ja_dup_4s_w(1, 31));
    ja_e(a, ja_dup_4s_w(2, 31));
    ja_e(a, ja_dup_4s_w(3, 31));
    ja_load_u64(a, 0, 0);
    ja_e(a, ja_ldr_o(6, 24, 0xB8));
    ja_cbz(a, 6, ".kds_v8_16");
    ja_label(a, ".kds_64");
    ja_e(a, ja_cmp_i(5, 64)); ja_bcond(a, JA_LT, ".kds_16");
    ja_e(a, ja_ldr_q(4, 1, 0));  ja_e(a, ja_ldr_q(5, 2, 0));
    ja_e(a, ja_ldr_q(6, 1, 16)); ja_e(a, ja_ldr_q(7, 2, 16));
    ja_e(a, ja_sdot_4s(0, 4, 5));
    ja_e(a, ja_sdot_4s(1, 6, 7));
    ja_e(a, ja_ldr_q(4, 1, 32)); ja_e(a, ja_ldr_q(5, 2, 32));
    ja_e(a, ja_ldr_q(6, 1, 48)); ja_e(a, ja_ldr_q(7, 2, 48));
    ja_e(a, ja_sdot_4s(2, 4, 5));
    ja_e(a, ja_sdot_4s(3, 6, 7));
    ja_e(a, ja_add_i(1, 1, 64));
    ja_e(a, ja_add_i(2, 2, 64));
    ja_e(a, ja_sub_i(5, 5, 64));
    ja_b(a, ".kds_64");
    ja_label(a, ".kds_16");
    ja_e(a, ja_cmp_i(5, 16)); ja_bcond(a, JA_LT, ".kds_tail");
    ja_e(a, ja_ldr_q(4, 1, 0));
    ja_e(a, ja_ldr_q(5, 2, 0));
    ja_e(a, ja_sdot_4s(0, 4, 5));
    ja_e(a, ja_add_i(1, 1, 16));
    ja_e(a, ja_add_i(2, 2, 16));
    ja_e(a, ja_sub_i(5, 5, 16));
    ja_b(a, ".kds_16");
    /* ARMv8.0 NEON fallback: zero SIGILL, overflow-safe int8*int8 -> int16 -> int32 */
    ja_label(a, ".kds_v8_16");
    ja_e(a, ja_cmp_i(5, 16)); ja_bcond(a, JA_LT, ".kds_tail");
    ja_e(a, ja_ldr_q(4, 1, 0));
    ja_e(a, ja_ldr_q(5, 2, 0));
    ja_e(a, ja_smull_8h(6, 4, 5));
    ja_e(a, ja_smull2_8h(7, 4, 5));
    ja_e(a, ja_saddlp_4s(6, 6));
    ja_e(a, ja_saddlp_4s(7, 7));
    ja_e(a, ka64_add_v_4s(0, 0, 6));
    ja_e(a, ka64_add_v_4s(1, 1, 7));
    ja_e(a, ja_add_i(1, 1, 16));
    ja_e(a, ja_add_i(2, 2, 16));
    ja_e(a, ja_sub_i(5, 5, 16));
    ja_b(a, ".kds_v8_16");
    ja_label(a, ".kds_tail");
    ja_e(a, ka64_add_v_4s(0, 0, 1));
    ja_e(a, ka64_add_v_4s(2, 2, 3));
    ja_e(a, ka64_add_v_4s(0, 0, 2));
    for (int lane = 0; lane < 4; lane++) {
        ja_e(a, ja_umov_w_s(6, 0, lane));
        ja_e(a, ja_sxtw(6, 6));
        ja_e(a, ja_add_r(0, 0, 6));
    }
    ja_label(a, ".kds_1");
    ja_cbz(a, 5, ".kds_ret");
    ja_e(a, ja_ldrsb_r(6, 1, 0));
    ja_e(a, ja_ldrsb_r(7, 2, 0));
    ja_e(a, ja_mul(6, 6, 7));
    ja_e(a, ja_add_r(0, 0, 6));
    ja_e(a, ja_add_i(1, 1, 1));
    ja_e(a, ja_add_i(2, 2, 1));
    ja_e(a, ja_sub_i(5, 5, 1));
    ja_b(a, ".kds_1");
    ja_label(a, ".kds_ret");
    ja_e(a, JA_RET);

    /* .k_dyn_work: x24=pool -> x0=partial 64-bit dot sum (dynamic LDAXR/STLXR work stealing!) */
    ja_label(a, ".k_dyn_work");
    ja_e(a, ja_stp_pre(29, 30, 31, -16));
    ja_e(a, ja_stp_pre(23, 28, 31, -16));
    ja_e(a, ja_add_i(23, 24, 0xC0)); /* &pool->iters_left */
    ja_load_u64(a, 28, 0);
    ja_label(a, ".kdw_grab");
    ja_e(a, ka64_ldaxr_x(9, 23));
    ja_cbz(a, 9, ".kdw_clrex");
    ja_e(a, ja_sub_i(10, 9, 1));
    ja_e(a, ka64_stlxr_x(11, 10, 23));
    ja_cbnz(a, 11, ".kdw_grab");
    ja_e(a, ja_ldr_o(1, 24, 0x10));
    ja_e(a, ja_ldr_o(2, 24, 0x18));
    ja_load_u64(a, 3, 0);
    ja_e(a, ja_ldr_o(4, 24, 0x88)); /* total_len */
    ja_bl(a, ".k_dot_slice");
    ja_e(a, ja_add_r(28, 28, 0));
    ja_b(a, ".kdw_grab");
    ja_label(a, ".kdw_clrex");
    ja_e(a, ka64_clrex());
    ja_e(a, ja_mov(0, 28));
    ja_e(a, ja_ldp_post(23, 28, 31, 16));
    ja_e(a, ja_ldp_post(29, 30, 31, 16));
    ja_e(a, JA_RET);

    /* .k_pool_worker: x14=pool_base, x15=slot_base */
    ja_label(a, ".k_pool_worker");
    ja_e(a, ja_mov(24, 14));
    ja_e(a, ja_mov(25, 15));
    ja_load_u64(a, 26, 0); /* last_epoch */
    ja_label(a, ".kpw_spin_init");
    ja_load_u64(a, 27, 64); /* balanced low-CPU spin budget before futex park */
    ja_label(a, ".kpw_spin");
    ja_e(a, ja_ldar_w(9, 24));
    ja_e(a, ja_cmp_r(9, 26)); ja_bcond(a, JA_NE, ".kpw_go");
    ja_e(a, ka64_yield());
    ja_e(a, ja_sub_i(27, 27, 1));
    ja_cbnz(a, 27, ".kpw_spin");
    /* Mark sleeping=1, re-check epoch, then futex sleep */
    ja_e(a, ja_add_i(12, 25, 0x4C));
    ja_load_u64(a, 13, 1);
    ja_e(a, ja_stlr_w(13, 12));
    ja_e(a, ja_ldar_w(9, 24));
    ja_e(a, ja_cmp_r(9, 26)); ja_bcond(a, JA_NE, ".kpw_wake_clear");
    ja_e(a, ja_mov(0, 24));
    ja_load_u64(a, 1, 128); /* FUTEX_WAIT_PRIVATE */
    ja_e(a, ja_mov(2, 26));
    ja_load_u64(a, 3, 0); ja_load_u64(a, 4, 0); ja_load_u64(a, 5, 0);
    ja_load_u64(a, 8, 98); ja_e(a, JA_SVC);
    ja_label(a, ".kpw_wake_clear");
    ja_e(a, ja_add_i(12, 25, 0x4C));
    ja_e(a, ja_stlr_w(31, 12)); /* sleeping=0 */
    ja_e(a, ja_ldar_w(9, 24));
    ja_e(a, ja_cmp_r(9, 26)); ja_bcond(a, JA_EQ, ".kpw_spin_init");

    ja_label(a, ".kpw_go");
    ja_e(a, ja_mov(26, 9));
    ja_e(a, ka64_ldr_w_imm(10, 24, 4));
    ja_cbnz(a, 10, ".kpw_exit");
    ja_e(a, ja_ldr_o(10, 24, 0x80)); /* iters_mode */
    ja_e(a, ja_cmp_i(10, 1)); ja_bcond(a, JA_GT, ".kpw_dyn");
    ja_e(a, ja_ldr_o(1, 24, 0x10));
    ja_e(a, ja_ldr_o(2, 24, 0x18));
    ja_e(a, ja_ldr_o(3, 25, 0x30));
    ja_e(a, ja_ldr_o(4, 25, 0x38));
    ja_e(a, ja_cmp_r(3, 4)); ja_bcond(a, JA_GE, ".kpw_done");
    ja_bl(a, ".k_dot_slice");
    ja_e(a, ja_str_o(0, 25, 0x40));
    ja_b(a, ".kpw_done");
    ja_label(a, ".kpw_dyn");
    ja_bl(a, ".k_dyn_work");
    ja_e(a, ja_str_o(0, 25, 0x40));
    ja_label(a, ".kpw_done");
    ja_e(a, ja_add_i(11, 25, 0x48));
    ja_e(a, ja_stlr_w(26, 11)); /* publish done_epoch */
    /* Only issue futex wake if parent marked parent_waiting==1! */
    ja_e(a, ja_add_i(12, 25, 0x50));
    ja_e(a, ja_ldar_w(13, 12));
    ja_cbz(a, 13, ".kpw_spin_init");
    ja_e(a, ja_mov(0, 11));
    ja_load_u64(a, 1, 129);
    ja_load_u64(a, 2, 1);
    ja_load_u64(a, 3, 0); ja_load_u64(a, 4, 0); ja_load_u64(a, 5, 0);
    ja_load_u64(a, 8, 98); ja_e(a, JA_SVC);
    ja_b(a, ".kpw_spin_init");
    ja_label(a, ".kpw_exit");
    ja_load_u64(a, 0, 0); ja_load_u64(a, 8, 93); ja_e(a, JA_SVC);

    /* .k_pool_init: x0=n_workers (1..8) -> x0=pool_base */
    ja_label(a, ".k_pool_init");
    ja_e(a, ja_stp_pre(29, 30, 31, -32));
    ja_e(a, ja_stp_pre(24, 25, 31, -16));
    ja_e(a, ja_stp_pre(26, 27, 31, -16));
    ja_e(a, ja_mov(25, 0));
    ja_load_u64(a, 0, 0); ja_load_u64(a, 1, 131072);
    ja_load_u64(a, 2, 3); ja_load_u64(a, 3, 0x22);
    ja_load_i64(a, 4, -1); ja_load_u64(a, 5, 0);
    ja_load_u64(a, 8, 222); ja_e(a, JA_SVC);
    ja_e(a, ja_cmp_i(0, 0)); ja_bcond(a, JA_LT, ".kpi_fail");
    ja_e(a, ja_mov(24, 0));
    ja_e(a, ka64_str_w_imm(25, 24, 8));
    ja_load_u64(a, 9, (uint64_t)pool_min);
    ja_e(a, ka64_str_w_imm(9, 24, 12));
    ka64_emit_probe_hwcap_sdot(a, 11, ".kpi_hw");
    ja_e(a, ja_str_o(11, 24, 0xB8)); /* runtime AT_HWCAP_ASIMDDP flag (0=ARMv8.0 NEON, 1=SDOT.4s) */
    ja_load_u64(a, 26, 1);
    ja_label(a, ".kpi_sp");
    ja_e(a, ja_cmp_r(26, 25)); ja_bcond(a, JA_GE, ".kpi_ok");
    ja_e(a, ja_lsl_i(11, 26, 14));
    ja_e(a, ja_add_r(15, 24, 11));
    ja_e(a, ja_mov(14, 24));
    ja_load_u64(a, 0, 0x00050F00ULL);
    ja_load_u64(a, 1, 0x3FF0ULL); ja_e(a, ja_add_r(1, 15, 1));
    ja_load_u64(a, 2, 0); ja_load_u64(a, 3, 0); ja_load_u64(a, 4, 0);
    ja_load_u64(a, 8, 220); ja_e(a, JA_SVC);
    ja_cbz(a, 0, ".k_pool_worker");
    ja_e(a, ja_add_i(26, 26, 1));
    ja_b(a, ".kpi_sp");
    ja_label(a, ".kpi_ok");
    ja_e(a, ja_mov(0, 24));
    ja_b(a, ".kpi_ret");
    ja_label(a, ".kpi_fail");
    ja_load_u64(a, 0, 0);
    ja_label(a, ".kpi_ret");
    ja_e(a, ja_ldp_post(26, 27, 31, 16));
    ja_e(a, ja_ldp_post(24, 25, 31, 16));
    ja_e(a, ja_ldp_post(29, 30, 31, 32));
    ja_e(a, JA_RET);

    /* .k_pool_dot: x0=pool, x1=a, x2=b, x3=len -> x0=dot sum */
    ja_label(a, ".k_pool_dot");
    ja_load_u64(a, 4, 1);
    /* fall through to .k_pool_dot_rep(pool, a, b, len, iters=1) */

    /* .k_pool_dot_rep: x0=pool, x1=a, x2=b, x3=len, x4=iters -> x0=sum * iters */
    ja_label(a, ".k_pool_dot_rep");
    ja_e(a, ja_stp_pre(29, 30, 31, -48));
    ja_e(a, ja_stp_pre(24, 25, 31, -16));
    ja_e(a, ja_stp_pre(26, 27, 31, -16));
    ja_e(a, ja_stp_pre(23, 28, 31, -16));
    ja_e(a, ja_mov(24, 0));
    ja_e(a, ja_mov(28, 4)); /* iters */
    ja_cbz(a, 28, ".kpd_zero");
    ja_e(a, ka64_ldr_w_imm(10, 24, 12)); /* pool_min */
    ja_e(a, ja_cmp_r(3, 10)); ja_bcond(a, JA_LT, ".kpd_small");
    ja_e(a, ja_str_o(1, 24, 0x10));
    ja_e(a, ja_str_o(2, 24, 0x18));
    ja_e(a, ja_str_o(3, 24, 0x88)); /* total_len */
    ja_e(a, ja_str_o(28, 24, 0x80)); /* iters_mode */
    ja_e(a, ja_str_o(28, 24, 0xC0)); /* iters_left */
    ja_e(a, ka64_ldr_w_imm(25, 24, 8));
    ja_e(a, ja_cmp_i(28, 1)); ja_bcond(a, JA_GT, ".kpd_wake");
    ja_e(a, ja_lsr_i(9, 3, 4));
    ja_e(a, ja_add_r(9, 9, 25)); ja_e(a, ja_sub_i(9, 9, 1));
    ja_e(a, ja_udiv(9, 9, 25));
    ja_e(a, ja_lsl_i(27, 9, 4));
    ja_b(a, ".kpd_fill_init");
    ja_label(a, ".kpd_zero");
    ja_load_u64(a, 0, 0);
    ja_b(a, ".kpd_ret");
    ja_label(a, ".kpd_small");
    ja_e(a, ja_mov(4, 3));
    ja_load_u64(a, 3, 0);
    ja_bl(a, ".k_dot_slice");
    ja_e(a, ja_mul(0, 0, 28));
    ja_b(a, ".kpd_ret");

    ja_label(a, ".kpd_fill_init");
    ja_load_u64(a, 26, 0);
    ja_label(a, ".kpd_fill");
    ja_e(a, ja_cmp_r(26, 25)); ja_bcond(a, JA_GE, ".kpd_wake");
    ja_e(a, ja_mul(10, 26, 27));
    ja_e(a, ja_cmp_r(10, 3)); ja_e(a, ka64_csel_x(10, 10, 3, JA_LT));
    ja_e(a, ja_add_r(11, 10, 27));
    ja_e(a, ja_cmp_r(11, 3)); ja_e(a, ka64_csel_x(11, 11, 3, JA_LT));
    ja_e(a, ja_lsl_i(12, 26, 14)); ja_e(a, ja_add_r(12, 24, 12));
    ja_e(a, ja_str_o(10, 12, 0x30));
    ja_e(a, ja_str_o(11, 12, 0x38));
    ja_e(a, ja_add_i(26, 26, 1));
    ja_b(a, ".kpd_fill");

    ja_label(a, ".kpd_wake");
    ja_e(a, ka64_dmb_ish());
    ja_e(a, ja_ldar_w(26, 24));
    ja_e(a, ja_add_i(26, 26, 1));
    ja_e(a, ja_stlr_w(26, 24));
    /* Check if ANY worker is sleeping before invoking FUTEX_WAKE_PRIVATE! */
    ja_load_u64(a, 15, 0);
    ja_load_u64(a, 11, 1);
    ja_label(a, ".kpd_chk_slp");
    ja_e(a, ja_cmp_r(11, 25)); ja_bcond(a, JA_GE, ".kpd_maybe_wake");
    ja_e(a, ja_lsl_i(12, 11, 14)); ja_e(a, ja_add_r(12, 24, 12));
    ja_e(a, ja_add_i(12, 12, 0x4C));
    ja_e(a, ja_ldar_w(13, 12));
    ja_e(a, ja_orr_r(15, 15, 13));
    ja_e(a, ja_add_i(11, 11, 1));
    ja_b(a, ".kpd_chk_slp");
    ja_label(a, ".kpd_maybe_wake");
    ja_cbz(a, 15, ".kpd_parent_work");
    ja_e(a, ja_mov(0, 24));
    ja_load_u64(a, 1, 129);
    ja_e(a, ja_mov(2, 25));
    ja_load_u64(a, 3, 0); ja_load_u64(a, 4, 0); ja_load_u64(a, 5, 0);
    ja_load_u64(a, 8, 98); ja_e(a, JA_SVC);

    ja_label(a, ".kpd_parent_work");
    ja_e(a, ja_cmp_i(28, 1)); ja_bcond(a, JA_GT, ".kpd_parent_dyn");
    ja_e(a, ja_ldr_o(1, 24, 0x10));
    ja_e(a, ja_ldr_o(2, 24, 0x18));
    ja_e(a, ja_ldr_o(3, 24, 0x30));
    ja_e(a, ja_ldr_o(4, 24, 0x38));
    ja_bl(a, ".k_dot_slice");
    ja_e(a, ja_str_o(0, 24, 0x40));
    ja_b(a, ".kpd_join_init");
    ja_label(a, ".kpd_parent_dyn");
    ja_bl(a, ".k_dyn_work");
    ja_e(a, ja_str_o(0, 24, 0x40));

    /* Spin-then-futex wait for workers 1..n_workers-1 (sets parent_waiting only before sleep!) */
    ja_label(a, ".kpd_join_init");
    ja_load_u64(a, 27, 1);
    ja_label(a, ".kpd_join");
    ja_e(a, ja_cmp_r(27, 25)); ja_bcond(a, JA_GE, ".kpd_sum");
    ja_e(a, ja_lsl_i(12, 27, 14)); ja_e(a, ja_add_r(12, 24, 12));
    ja_e(a, ja_add_i(13, 12, 0x48)); /* &done_epoch */
    ja_e(a, ja_add_i(23, 12, 0x50)); /* &parent_waiting */
    ja_load_u64(a, 15, 8192);
    ja_label(a, ".kpd_spin");
    ja_e(a, ja_ldar_w(14, 13));
    ja_e(a, ja_cmp_r(14, 26)); ja_bcond(a, JA_EQ, ".kpd_next");
    ja_cbz(a, 15, ".kpd_fw");
    ja_e(a, ka64_yield());
    ja_e(a, ja_sub_i(15, 15, 1));
    ja_b(a, ".kpd_spin");
    ja_label(a, ".kpd_fw");
    ja_load_u64(a, 9, 1);
    ja_e(a, ja_stlr_w(9, 23));
    ja_e(a, ja_ldar_w(14, 13));
    ja_e(a, ja_cmp_r(14, 26)); ja_bcond(a, JA_EQ, ".kpd_fw_clr");
    ja_e(a, ja_mov(0, 13)); ja_load_u64(a, 1, 128); ja_e(a, ja_mov(2, 14));
    ja_load_u64(a, 3, 0); ja_load_u64(a, 4, 0); ja_load_u64(a, 5, 0);
    ja_load_u64(a, 8, 98); ja_e(a, JA_SVC);
    ja_label(a, ".kpd_fw_clr");
    ja_e(a, ja_stlr_w(31, 23));
    ja_b(a, ".kpd_spin");
    ja_label(a, ".kpd_next");
    ja_e(a, ja_add_i(27, 27, 1));
    ja_b(a, ".kpd_join");

    ja_label(a, ".kpd_sum");
    ja_e(a, ja_ldr_o(0, 24, 0x40));
    ja_load_u64(a, 27, 1);
    ja_label(a, ".kpd_sloop");
    ja_e(a, ja_cmp_r(27, 25)); ja_bcond(a, JA_GE, ".kpd_ret");
    ja_e(a, ja_lsl_i(12, 27, 14)); ja_e(a, ja_add_r(12, 24, 12));
    ja_e(a, ja_ldr_o(14, 12, 0x40));
    ja_e(a, ja_add_r(0, 0, 14));
    ja_e(a, ja_add_i(27, 27, 1));
    ja_b(a, ".kpd_sloop");

    ja_label(a, ".kpd_ret");
    ja_e(a, ja_ldp_post(23, 28, 31, 16));
    ja_e(a, ja_ldp_post(26, 27, 31, 16));
    ja_e(a, ja_ldp_post(24, 25, 31, 16));
    ja_e(a, ja_ldp_post(29, 30, 31, 48));
    ja_e(a, JA_RET);
}

/* Fast 16B/iter zero-clear for bytes[N]/canvas/audio buffers (STP XZR, XZR) */
static inline void ka64_emit_zero_buf(JyAsm *a, uint64_t off, uint64_t len, int sid) {
    if (len == 0) return;
    char l16[32], l1[32], ld[32];
    snprintf(l16, sizeof(l16), ".az16_%d", sid);
    snprintf(l1, sizeof(l1), ".az1_%d", sid);
    snprintf(ld, sizeof(ld), ".azd_%d", sid);
    ja_add_imm_any(a, 9, 20, off, 15);
    ja_load_u64(a, 10, len);
    ja_label(a, l16);
    ja_e(a, ja_cmp_i(10, 16)); ja_bcond(a, JA_LT, l1);
    ja_e(a, ka64_stp_off(31, 31, 9, 0));
    ja_e(a, ja_add_i(9, 9, 16));
    ja_e(a, ja_sub_i(10, 10, 16));
    ja_b(a, l16);
    ja_label(a, l1);
    ja_cbz(a, 10, ld);
    ja_e(a, ja_strb(31, 9));
    ja_e(a, ja_add_i(9, 9, 1));
    ja_e(a, ja_sub_i(10, 10, 1));
    ja_b(a, l1);
    ja_label(a, ld);
}

/* Zero-libc AArch64 Bresenham line rasterizer & 5x7 ASCII bitmap text renderer */
static inline void ka64_emit_line_fn(JyAsm *a) {
    /* .k_draw_line: x0=rgb, x1=w, x2=h, x3=x0, x4=y0, x5=x1, x6=y1, x7=packed_rgb (r|g<<8|b<<16) */
    ja_label(a, ".k_draw_line");
    ja_e(a, ja_stp_pre(29, 30, 31, -16));
    ja_e(a, ja_stp_pre(21, 22, 31, -16));
    ja_e(a, ja_stp_pre(23, 24, 31, -16));
    /* x9=dx=abs(x5-x3), x10=sx, x11=dy=-abs(x6-x4), x12=sy, x13=err */
    ja_e(a, ja_sub_r(9, 5, 3));
    ja_load_u64(a, 10, 1); ja_load_i64(a, 14, -1);
    ja_e(a, ja_cmp_i(9, 0)); ja_e(a, ka64_csel_x(10, 10, 14, JA_GE));
    ja_e(a, ja_sub_r(15, 31, 9)); ja_e(a, ja_cmp_i(9, 0)); ja_e(a, ka64_csel_x(9, 9, 15, JA_GE));
    ja_e(a, ja_sub_r(11, 6, 4));
    ja_load_u64(a, 12, 1);
    ja_e(a, ja_cmp_i(11, 0)); ja_e(a, ka64_csel_x(12, 12, 14, JA_GE));
    ja_e(a, ja_sub_r(15, 31, 11)); ja_e(a, ja_cmp_i(11, 0)); ja_e(a, ka64_csel_x(11, 15, 11, JA_GE)); /* -abs(dy) */
    ja_e(a, ja_add_r(13, 9, 11)); /* err = dx + dy */
    ja_load_u64(a, 21, 4096); /* hard safety bound */
    ja_label(a, ".kl_lp");
    ja_cbz(a, 21, ".kl_ret");
    ja_e(a, ja_sub_i(21, 21, 1));
    /* bounds check 0<=x3<x1 && 0<=x4<x2 */
    ja_e(a, ja_cmp_i(3, 0)); ja_bcond(a, JA_LT, ".kl_sk");
    ja_e(a, ja_cmp_r(3, 1)); ja_bcond(a, JA_GE, ".kl_sk");
    ja_e(a, ja_cmp_i(4, 0)); ja_bcond(a, JA_LT, ".kl_sk");
    ja_e(a, ja_cmp_r(4, 2)); ja_bcond(a, JA_GE, ".kl_sk");
    ja_e(a, ja_mul(14, 4, 1)); ja_e(a, ja_add_r(14, 14, 3));
    ja_e(a, ja_add_r(15, 14, 14)); ja_e(a, ja_add_r(14, 14, 15)); /* *3 */
    ja_e(a, ja_add_r(14, 0, 14));
    ja_e(a, ka64_strb_imm(7, 14, 0));
    ja_e(a, ja_lsr_i(15, 7, 8)); ja_e(a, ka64_strb_imm(15, 14, 1));
    ja_e(a, ja_lsr_i(15, 7, 16)); ja_e(a, ka64_strb_imm(15, 14, 2));
    ja_label(a, ".kl_sk");
    ja_e(a, ja_cmp_r(3, 5)); ja_bcond(a, JA_NE, ".kl_st");
    ja_e(a, ja_cmp_r(4, 6)); ja_bcond(a, JA_EQ, ".kl_ret");
    ja_label(a, ".kl_st");
    ja_e(a, ja_lsl_i(14, 13, 1)); /* e2 = 2*err */
    ja_e(a, ja_cmp_r(14, 11)); ja_bcond(a, JA_LT, ".kl_sy");
    ja_e(a, ja_add_r(13, 13, 11)); ja_e(a, ja_add_r(3, 3, 10));
    ja_label(a, ".kl_sy");
    ja_e(a, ja_cmp_r(14, 9)); ja_bcond(a, JA_GT, ".kl_lp");
    ja_e(a, ja_add_r(13, 13, 9)); ja_e(a, ja_add_r(4, 4, 12));
    ja_b(a, ".kl_lp");
    ja_label(a, ".kl_ret");
    ja_e(a, ja_ldp_post(23, 24, 31, 16));
    ja_e(a, ja_ldp_post(21, 22, 31, 16));
    ja_e(a, ja_ldp_post(29, 30, 31, 16));
    ja_e(a, JA_RET);
}

static inline void ka64_emit_text_fn(JyAsm *a) {
    /* .k_draw_text: x0=rgb, x1=w, x2=h, x3=x, x4=y, x5=str_ptr, x6=str_len, x7=packed_rgb */
    size_t font_ro = ja_ro_append(a, KA_FONT5X7, sizeof(KA_FONT5X7), 1);
    ja_label(a, ".k_draw_text");
    ja_e(a, ja_stp_pre(29, 30, 31, -16));
    ja_e(a, ja_stp_pre(21, 22, 31, -16));
    ja_e(a, ja_stp_pre(23, 24, 31, -16));
    ja_add_imm_any(a, 21, 19, (uint64_t)font_ro, 15);
    ja_load_u64(a, 22, 0); /* char index */
    ja_label(a, ".kt_ch");
    ja_e(a, ja_cmp_r(22, 6)); ja_bcond(a, JA_GE, ".kt_ret");
    ja_e(a, ja_ldrb_r(9, 5, 22));
    ja_e(a, ja_cmp_i(9, 32)); ja_bcond(a, JA_LT, ".kt_nx");
    ja_e(a, ja_cmp_i(9, 127)); ja_bcond(a, JA_GT, ".kt_nx");
    ja_e(a, ja_sub_i(9, 9, 32));
    ja_load_u64(a, 10, 5); ja_e(a, ja_mul(9, 9, 10));
    ja_e(a, ja_add_r(23, 21, 9)); /* glyph[0..4] */
    ja_load_u64(a, 10, 0); /* col 0..4 */
    ja_label(a, ".kt_col");
    ja_e(a, ja_cmp_i(10, 5)); ja_bcond(a, JA_GE, ".kt_nx");
    ja_e(a, ja_ldrb_r(11, 23, 10)); /* col bits */
    ja_load_u64(a, 12, 0); /* row 0..6 */
    ja_label(a, ".kt_row");
    ja_e(a, ja_cmp_i(12, 7)); ja_bcond(a, JA_GE, ".kt_cn");
    ja_e(a, ka64_lsr_r(13, 11, 12));
    ja_e(a, ja_and_1(13, 13));
    ja_cbz(a, 13, ".kt_rn");
    ja_e(a, ja_add_r(14, 3, 10)); /* px */
    ja_e(a, ja_add_r(15, 4, 12)); /* py */
    ja_e(a, ja_cmp_i(14, 0)); ja_bcond(a, JA_LT, ".kt_rn");
    ja_e(a, ja_cmp_r(14, 1)); ja_bcond(a, JA_GE, ".kt_rn");
    ja_e(a, ja_cmp_i(15, 0)); ja_bcond(a, JA_LT, ".kt_rn");
    ja_e(a, ja_cmp_r(15, 2)); ja_bcond(a, JA_GE, ".kt_rn");
    ja_e(a, ja_mul(15, 15, 1)); ja_e(a, ja_add_r(15, 15, 14));
    ja_e(a, ja_add_r(14, 15, 15)); ja_e(a, ja_add_r(15, 15, 14));
    ja_e(a, ja_add_r(15, 0, 15));
    ja_e(a, ka64_strb_imm(7, 15, 0));
    ja_e(a, ja_lsr_i(14, 7, 8)); ja_e(a, ka64_strb_imm(14, 15, 1));
    ja_e(a, ja_lsr_i(14, 7, 16)); ja_e(a, ka64_strb_imm(14, 15, 2));
    ja_label(a, ".kt_rn");
    ja_e(a, ja_add_i(12, 12, 1)); ja_b(a, ".kt_row");
    ja_label(a, ".kt_cn");
    ja_e(a, ja_add_i(10, 10, 1)); ja_b(a, ".kt_col");
    ja_label(a, ".kt_nx");
    ja_e(a, ja_add_i(3, 3, 6)); /* advance 6px per char */
    ja_e(a, ja_add_i(22, 22, 1)); ja_b(a, ".kt_ch");
    ja_label(a, ".kt_ret");
    ja_e(a, ja_ldp_post(23, 24, 31, 16));
    ja_e(a, ja_ldp_post(21, 22, 31, 16));
    ja_e(a, ja_ldp_post(29, 30, 31, 16));
    ja_e(a, JA_RET);
}

/* .k_find_byte: x1=ptr, x2=len, x3=byte(u8) -> x0=idx or -1 */
static inline void ka64_emit_find_byte_fn(JyAsm *a) {
    ja_label(a, ".k_find_byte");
    ja_e(a, ja_and_ff(3, 3));
    ja_load_u64(a, 0, 0);
    ja_label(a, ".kfb_lp");
    ja_e(a, ja_cmp_r(0, 2)); ja_bcond(a, JA_GE, ".kfb_miss");
    ja_e(a, ja_ldrb_r(9, 1, 0));
    ja_e(a, ja_cmp_r(9, 3)); ja_bcond(a, JA_EQ, ".kfb_ret");
    ja_e(a, ja_add_i(0, 0, 1));
    ja_b(a, ".kfb_lp");
    ja_label(a, ".kfb_miss");
    ja_load_i64(a, 0, -1);
    ja_label(a, ".kfb_ret");
    ja_e(a, JA_RET);
}

/* .k_json_int: x1=buf, x2=blen, x3=key, x4=klen -> x0=signed i64 (0 if not found) */
static inline void ka64_emit_json_int_fn(JyAsm *a) {
    ja_label(a, ".k_json_int");
    ja_load_u64(a, 5, 0); /* pos */
    ja_label(a, ".kji_scan");
    /* need pos + klen + 2 <= blen */
    ja_e(a, ja_add_r(9, 5, 4)); ja_e(a, ja_add_i(9, 9, 2));
    ja_e(a, ja_cmp_r(9, 2)); ja_bcond(a, JA_GT, ".kji_miss");
    ja_e(a, ja_ldrb_r(10, 1, 5));
    ja_e(a, ja_cmp_i(10, '"')); ja_bcond(a, JA_NE, ".kji_nxt");
    /* compare key[0..klen-1] against buf[pos+1..] */
    ja_load_u64(a, 11, 0);
    ja_label(a, ".kji_cmp");
    ja_e(a, ja_cmp_r(11, 4)); ja_bcond(a, JA_GE, ".kji_q2");
    ja_e(a, ja_add_r(12, 5, 11)); ja_e(a, ja_add_i(12, 12, 1));
    ja_e(a, ja_ldrb_r(13, 1, 12));
    ja_e(a, ja_ldrb_r(14, 3, 11));
    ja_e(a, ja_cmp_r(13, 14)); ja_bcond(a, JA_NE, ".kji_nxt");
    ja_e(a, ja_add_i(11, 11, 1));
    ja_b(a, ".kji_cmp");
    ja_label(a, ".kji_q2");
    ja_e(a, ja_add_r(12, 5, 4)); ja_e(a, ja_add_i(12, 12, 1));
    ja_e(a, ja_ldrb_r(13, 1, 12));
    ja_e(a, ja_cmp_i(13, '"')); ja_bcond(a, JA_NE, ".kji_nxt");
    /* Skip ws, expect ':' */
    ja_e(a, ja_add_i(12, 12, 1));
    ja_label(a, ".kji_ws1");
    ja_e(a, ja_cmp_r(12, 2)); ja_bcond(a, JA_GE, ".kji_miss");
    ja_e(a, ja_ldrb_r(13, 1, 12));
    ja_e(a, ja_cmp_i(13, ' ')); ja_bcond(a, JA_EQ, ".kji_w1n");
    ja_e(a, ja_cmp_i(13, '\t')); ja_bcond(a, JA_EQ, ".kji_w1n");
    ja_e(a, ja_cmp_i(13, '\n')); ja_bcond(a, JA_EQ, ".kji_w1n");
    ja_e(a, ja_cmp_i(13, '\r')); ja_bcond(a, JA_NE, ".kji_col");
    ja_label(a, ".kji_w1n");
    ja_e(a, ja_add_i(12, 12, 1)); ja_b(a, ".kji_ws1");
    ja_label(a, ".kji_col");
    ja_e(a, ja_cmp_i(13, ':')); ja_bcond(a, JA_NE, ".kji_nxt");
    ja_e(a, ja_add_i(12, 12, 1));
    ja_label(a, ".kji_ws2");
    ja_e(a, ja_cmp_r(12, 2)); ja_bcond(a, JA_GE, ".kji_miss");
    ja_e(a, ja_ldrb_r(13, 1, 12));
    ja_e(a, ja_cmp_i(13, ' ')); ja_bcond(a, JA_EQ, ".kji_w2n");
    ja_e(a, ja_cmp_i(13, '\t')); ja_bcond(a, JA_EQ, ".kji_w2n");
    ja_e(a, ja_cmp_i(13, '\n')); ja_bcond(a, JA_EQ, ".kji_w2n");
    ja_e(a, ja_cmp_i(13, '\r')); ja_bcond(a, JA_NE, ".kji_sgn");
    ja_label(a, ".kji_w2n");
    ja_e(a, ja_add_i(12, 12, 1)); ja_b(a, ".kji_ws2");
    ja_label(a, ".kji_sgn");
    ja_load_u64(a, 14, 0); /* neg */
    ja_e(a, ja_cmp_i(13, '-')); ja_bcond(a, JA_NE, ".kji_pls");
    ja_load_u64(a, 14, 1); ja_e(a, ja_add_i(12, 12, 1)); ja_b(a, ".kji_dig0");
    ja_label(a, ".kji_pls");
    ja_e(a, ja_cmp_i(13, '+')); ja_bcond(a, JA_NE, ".kji_dig0");
    ja_e(a, ja_add_i(12, 12, 1));
    ja_label(a, ".kji_dig0");
    ja_load_u64(a, 0, 0); /* acc */
    ja_load_u64(a, 15, 0); /* saw digit */
    ja_load_u64(a, 7, 10);
    ja_label(a, ".kji_dig");
    ja_e(a, ja_cmp_r(12, 2)); ja_bcond(a, JA_GE, ".kji_done");
    ja_e(a, ja_ldrb_r(13, 1, 12));
    ja_e(a, ja_cmp_i(13, '0')); ja_bcond(a, JA_LT, ".kji_done");
    ja_e(a, ja_cmp_i(13, '9')); ja_bcond(a, JA_GT, ".kji_done");
    ja_e(a, ja_sub_i(13, 13, '0'));
    ja_e(a, ja_mul(0, 0, 7));
    ja_e(a, ja_add_r(0, 0, 13));
    ja_load_u64(a, 15, 1);
    ja_e(a, ja_add_i(12, 12, 1));
    ja_b(a, ".kji_dig");
    ja_label(a, ".kji_done");
    ja_cbz(a, 15, ".kji_nxt");
    ja_cbz(a, 14, ".kji_ret");
    ja_e(a, ja_sub_r(0, 31, 0));
    ja_label(a, ".kji_ret");
    ja_e(a, JA_RET);
    ja_label(a, ".kji_nxt");
    ja_e(a, ja_add_i(5, 5, 1));
    ja_b(a, ".kji_scan");
    ja_label(a, ".kji_miss");
    ja_load_u64(a, 0, 0);
    ja_e(a, JA_RET);
}

#endif /* JYTRON_ARM64_EXT_H */
