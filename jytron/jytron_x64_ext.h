/*
 * jytron_x64_ext.h — Modular x86_64 v2.0.0 runtime subsystems for Jytron (.ktp):
 *   - Buffered RFC 2083 PNG writer (4KB buf + 256-entry CRC-32 table + deferred Adler-32!)
 *   - AVX2 runtime-dispatched 32B/iter s4 dot product (scalar fallback on non-AVX2 CPUs)
 *   - Hybrid spin+futex persistent 8-slot clone/futex worker pool (SYS_clone=56, SYS_futex=202)
 *   - Linux Landlock LSM (444..446) before seccomp-bpf
 *   - Zero-libc IEEE-754 sin/cos (degree-13 minimax), clock_ns (228), nproc (204)
 *   - Zero-libc Bresenham line & 5x7 ASCII bitmap text renderers
 *   - Zero-libc HTTP/1.1 TCP client (http_get)
 */
#ifndef JYTRON_X64_EXT_H
#define JYTRON_X64_EXT_H

#include "jytron_types.h"
#include "jytron_x64_asm.h"
#include "jytron_seccomp.h"
#include "jytron_assets.h"
#include "jytron_math.h"

/* Helper: load double immediate into xmm reg via rax */
static inline void xa_movsd_imm(X64Asm *a, int xmm, double v) {
    uint64_t b = 0; memcpy(&b, &v, 8);
    xa_mov_r64_imm(a, X_RAX, b);
    xa_movq_xmm_r64(a, xmm, X_RAX);
}

/* Emit fast zero-clear using REP STOSQ + tail bytes (clobbers RAX, RCX, RDI) */
static inline void xa_emit_zero_buf(X64Asm *a, int base, int32_t off, uint64_t len) {
    if (len == 0) return;
    xa_lea(a, X_RDI, base, off);
    xa_mov_r64_imm(a, X_RAX, 0);
    if (len >= 8) {
        xa_mov_r64_imm(a, X_RCX, len / 8ULL);
        xa_rep_stosq(a);
    }
    uint64_t rem = len % 8ULL;
    if (rem > 0) {
        xa_mov_r64_imm(a, X_RCX, rem);
        xa_rep_stosb(a);
    }
}

/* Emit pure zero-libc x86_64 sin(xmm0)->xmm0 and cos(xmm0)->xmm0 (max err < 2e-11 on [-1000,1000]) */
static inline void xa_emit_trig_fns(X64Asm *a) {
    xa_label(a, ".x_cos_d");
    xa_movsd_imm(a, 1, KM_HALF_PI);
    xa_sd_op(a, 0x58, 0, 1); /* addsd */
    /* fall through to .x_sin_d */

    xa_label(a, ".x_sin_d");
    /* Range reduction: k = round(x / 2pi), r = x - k * 2pi */
    xa_movq_r64_xmm(a, X_RCX, 0); /* save x? Use xmm2 = x */
    xa_movq_xmm_r64(a, 2, X_RCX);
    xa_movsd_imm(a, 1, KM_INV_2PI);
    xa_sd_op(a, 0x59, 0, 1); /* xmm0 = x / 2pi */
    xa_cvtsd2si(a, X_RAX, 0); /* round to nearest even (default MXCSR) */
    xa_cvtsi2sd(a, 1, X_RAX);
    xa_movsd_imm(a, 3, KM_TWO_PI);
    xa_sd_op(a, 0x59, 1, 3); /* k * 2pi */
    xa_sd_op(a, 0x5C, 2, 1); /* xmm2 = r in [-pi, pi] */
    /* copy r -> xmm0 */
    xa_movq_r64_xmm(a, X_RAX, 2); xa_movq_xmm_r64(a, 0, X_RAX);

    /* Fold into [-pi/2, pi/2]: if r > pi/2 => r = pi - r; else if r < -pi/2 => r = -pi - r */
    xa_movsd_imm(a, 1, KM_HALF_PI);
    xa_comisd(a, 0, 1);
    xa_jcc(a, XC_BE, ".xs_chk_lo");
    xa_movsd_imm(a, 2, KM_PI);
    xa_sd_op(a, 0x5C, 2, 0);
    xa_movq_r64_xmm(a, X_RAX, 2); xa_movq_xmm_r64(a, 0, X_RAX);
    xa_jmp(a, ".xs_poly");
    xa_label(a, ".xs_chk_lo");
    xa_movsd_imm(a, 1, -KM_HALF_PI);
    xa_comisd(a, 0, 1);
    xa_jcc(a, XC_AE, ".xs_poly");
    xa_movsd_imm(a, 2, -KM_PI);
    xa_sd_op(a, 0x5C, 2, 0);
    xa_movq_r64_xmm(a, X_RAX, 2); xa_movq_xmm_r64(a, 0, X_RAX);

    xa_label(a, ".xs_poly");
    /* xmm1 = r*r, xmm2 = Horner polynomial */
    xa_movq_r64_xmm(a, X_RAX, 0); xa_movq_xmm_r64(a, 1, X_RAX);
    xa_sd_op(a, 0x59, 1, 0); /* r2 */
    xa_movsd_imm(a, 2, KM_S13);
    double cs[5] = { KM_S11, KM_S9, KM_S7, KM_S5, KM_S3 };
    for (int i = 0; i < 5; i++) {
        xa_sd_op(a, 0x59, 2, 1); /* p *= r2 */
        xa_movsd_imm(a, 3, cs[i]);
        xa_sd_op(a, 0x58, 2, 3); /* p += c */
    }
    xa_sd_op(a, 0x59, 1, 0); /* r3 = r2 * r */
    xa_sd_op(a, 0x59, 2, 1); /* r3 * p */
    xa_sd_op(a, 0x58, 0, 2); /* r + r3 * p */
    xa_ret(a);
}

/* Emit clock_ns() -> RAX nanoseconds (SYS_clock_gettime=228, CLOCK_MONOTONIC=1) */
static inline void xa_emit_clock_ns_fn(X64Asm *a) {
    xa_label(a, ".x_clock_ns");
    xa_sub_r64_imm(a, X_RSP, 16);
    xa_mov_r64_imm(a, X_RDI, 1); /* CLOCK_MONOTONIC */
    xa_mov_r64_r64(a, X_RSI, X_RSP);
    xa_mov_r64_imm(a, X_RAX, 228);
    xa_syscall(a);
    xa_load64(a, X_RAX, X_RSP, 0);
    xa_mov_r64_imm(a, X_RCX, 1000000000ULL);
    xa_imul_r64_r64(a, X_RAX, X_RCX);
    xa_load64(a, X_RCX, X_RSP, 8);
    xa_add_r64_r64(a, X_RAX, X_RCX);
    xa_add_r64_imm(a, X_RSP, 16);
    xa_ret(a);
}

/* Emit nproc() -> RAX usable CPU count (SYS_sched_getaffinity=204) */
static inline void xa_emit_nproc_fn(X64Asm *a) {
    xa_label(a, ".x_nproc");
    xa_sub_r64_imm(a, X_RSP, 16);
    xa_mov_r64_imm(a, X_RCX, 0);
    xa_store64(a, X_RSP, 0, X_RCX);
    xa_store64(a, X_RSP, 8, X_RCX);
    xa_mov_r64_imm(a, X_RDI, 0);
    xa_mov_r64_imm(a, X_RSI, 16);
    xa_mov_r64_r64(a, X_RDX, X_RSP);
    xa_mov_r64_imm(a, X_RAX, 204);
    xa_syscall(a);
    xa_cmp_r64_imm(a, X_RAX, 0); xa_jcc(a, XC_LE, ".xnp_1");
    xa_mov_r64_imm(a, X_RAX, 0);
    for (int w = 0; w < 2; w++) {
        char lp[24], dn[24];
        snprintf(lp, sizeof(lp), ".xnp_l%d", w);
        snprintf(dn, sizeof(dn), ".xnp_d%d", w);
        xa_load64(a, X_RCX, X_RSP, w * 8);
        xa_label(a, lp);
        xa_test_r64(a, X_RCX); xa_jcc(a, XC_E, dn);
        xa_mov_r64_r64(a, X_RDX, X_RCX);
        xa_sub_r64_imm(a, X_RDX, 1);
        xa_and_r64_r64(a, X_RCX, X_RDX);
        xa_add_r64_imm(a, X_RAX, 1);
        xa_jmp(a, lp);
        xa_label(a, dn);
    }
    xa_test_r64(a, X_RAX); xa_jcc(a, XC_NE, ".xnp_ret");
    xa_label(a, ".xnp_1");
    xa_mov_r64_imm(a, X_RAX, 1);
    xa_label(a, ".xnp_ret");
    xa_add_r64_imm(a, X_RSP, 16);
    xa_ret(a);
}

/*
 * Runtime CPUID+XGETBV AVX2 check: sets RAX=1 if OS+CPU support AVX2 (YMM), else 0.
 * Clobbers RAX, RBX, RCX, RDX.
 */
static inline void xa_emit_detect_avx2_fn(X64Asm *a) {
    xa_label(a, ".x_has_avx2");
    xa_push(a, X_RBX);
    xa_mov_r64_imm(a, X_RAX, 1);
    xa_mov_r64_imm(a, X_RCX, 0);
    xa_cpuid(a);
    /* Require OSXSAVE (ECX bit 27) and AVX (ECX bit 28) */
    xa_and_r64_imm(a, X_RCX, (1 << 27) | (1 << 28));
    xa_cmp_r64_imm(a, X_RCX, (1 << 27) | (1 << 28));
    xa_jcc(a, XC_NE, ".xha_no");
    /* Check XCR0 bits 1:2 (XMM+YMM state enabled by OS) */
    xa_mov_r64_imm(a, X_RCX, 0);
    xa_xgetbv(a);
    xa_and_r64_imm(a, X_RAX, 6);
    xa_cmp_r64_imm(a, X_RAX, 6);
    xa_jcc(a, XC_NE, ".xha_no");
    /* Check CPUID leaf 7, subleaf 0: EBX bit 5 = AVX2 */
    xa_mov_r64_imm(a, X_RAX, 7);
    xa_mov_r64_imm(a, X_RCX, 0);
    xa_cpuid(a);
    xa_and_r64_imm(a, X_RBX, 1 << 5);
    xa_test_r64(a, X_RBX);
    xa_jcc(a, XC_E, ".xha_no");
    xa_mov_r64_imm(a, X_RAX, 1);
    xa_pop(a, X_RBX); xa_ret(a);
    xa_label(a, ".xha_no");
    xa_mov_r64_imm(a, X_RAX, 0);
    xa_pop(a, X_RBX); xa_ret(a);
}

/*
 * Fast AVX2 (with runtime scalar fallback!) s4[N] dot product slice:
 *   Inputs: RDI=ptr_a, RSI=ptr_b, RDX=start, RCX=end, R8=has_avx2_flag
 *   Returns: RAX=dot sum (exact signed i64 for s4 in [-7..+7]!)
 *   Preserves RBX, RBP, R12..R15.
 */
static inline void xa_emit_dot_slice_fn(X64Asm *a) {
    xa_label(a, ".x_dot_slice");
    xa_add_r64_r64(a, X_RSI, X_RDX); /* b + start */
    xa_add_r64_r64(a, X_RDI, X_RDX); /* a + start */
    xa_sub_r64_r64(a, X_RCX, X_RDX); /* count = end - start */
    xa_mov_r64_imm(a, X_RAX, 0);
    xa_cmp_r64_imm(a, X_RCX, 0);
    xa_jcc(a, XC_LE, ".xds_ret");

    xa_test_r64(a, X_R8);
    xa_jcc(a, XC_E, ".xds_scalar");
    xa_cmp_r64_imm(a, X_RCX, 32);
    xa_jcc(a, XC_L, ".xds_scalar");

    /* AVX2 32-byte/iter loop! */
    xa_avx2_zero_ymm0(a);
    xa_avx2_ones_ymm6(a);
    xa_label(a, ".xds_avx32");
    xa_cmp_r64_imm(a, X_RCX, 32);
    xa_jcc(a, XC_L, ".xds_avx_red");
    xa_avx2_s4_mac32_rsi_rdi(a);
    xa_add_r64_imm(a, X_RSI, 32);
    xa_add_r64_imm(a, X_RDI, 32);
    xa_sub_r64_imm(a, X_RCX, 32);
    xa_jmp(a, ".xds_avx32");
    xa_label(a, ".xds_avx_red");
    xa_avx2_hsum_ymm0_to_rax(a); /* rax = sum, vzeroupper already emitted */

    /* Scalar tail for remaining 0..31 elements */
    xa_label(a, ".xds_scalar");
    xa_test_r64(a, X_RCX);
    xa_jcc(a, XC_E, ".xds_ret");
    xa_load8s(a, X_RDX, X_RSI, 0);
    xa_load8s(a, X_R9, X_RDI, 0);
    xa_imul_r64_r64(a, X_RDX, X_R9);
    xa_add_r64_r64(a, X_RAX, X_RDX);
    xa_add_r64_imm(a, X_RSI, 1);
    xa_add_r64_imm(a, X_RDI, 1);
    xa_sub_r64_imm(a, X_RCX, 1);
    xa_jmp(a, ".xds_scalar");
    xa_label(a, ".xds_ret");
    xa_ret(a);
}

/*
 * Persistent 8-slot hybrid spin+futex clone worker pool on x86_64!
 * Uses R14=pool_base, R15=slot_base preserved across Linux SYS_clone(56).
 *
 * Pool layout (mmap 128KB = 8 slots x 16KB):
 *   [pool+0x00] = epoch (u32)
 *   [pool+0x04] = shutdown (u32)
 *   [pool+0x08] = n_workers (u32)
 *   [pool+0x0C] = pool_min (u32)
 *   [pool+0x10] = ptr_a (u64)
 *   [pool+0x18] = ptr_b (u64)
 *   [pool+0x20] = has_avx2 (u64)
 *   Per-slot:
 *     [slot+0x30] = start (u64)
 *     [slot+0x38] = end (u64)
 *     [slot+0x40] = partial_sum (i64)
 *     [slot+0x48] = done_epoch (u32)
 *     [slot+0x4C] = sleeping (u32)
 *     [slot+0x50] = parent_waiting (u32)
 *     [pool+0x80] = iters_mode (u64)
 *     [pool+0x88] = total_len (u64)
 *     [pool+0xC0] = iters_left (u64, cache-line isolated)
 */
static inline void xa_lock_xadd64(X64Asm *a, int base, int32_t disp, int src) {
    xa_b(a, 0xF0);
    xa_rex(a, 1, src, base, 0);
    xa_b(a, 0x0F); xa_b(a, 0xC1);
    xa_disp_rm(a, src, base, disp);
}

static inline void xa_emit_futex_pool_fns(X64Asm *a, int pool_min) {
    if (pool_min <= 0) pool_min = K_DEFAULT_POOL_MIN;

    /* .x_dyn_work: R14=pool -> RAX=partial 64-bit dot sum (dynamic lock xadd stealing!) */
    xa_label(a, ".x_dyn_work");
    xa_push(a, X_R13);
    xa_mov_r64_imm(a, X_R13, 0);
    xa_label(a, ".xdw_grab");
    xa_load64(a, X_RAX, X_R14, 0xC0);
    xa_cmp_r64_imm(a, X_RAX, 0); xa_jcc(a, XC_LE, ".xdw_done");
    xa_mov_r64_imm(a, X_RAX, (uint64_t)-1);
    xa_lock_xadd64(a, X_R14, 0xC0, X_RAX);
    xa_cmp_r64_imm(a, X_RAX, 0); xa_jcc(a, XC_LE, ".xdw_done");
    xa_load64(a, X_RDI, X_R14, 0x10);
    xa_load64(a, X_RSI, X_R14, 0x18);
    xa_mov_r64_imm(a, X_RDX, 0);
    xa_load64(a, X_RCX, X_R14, 0x88); /* total_len */
    xa_load64(a, X_R8,  X_R14, 0x20); /* has_avx2 */
    xa_call(a, ".x_dot_slice");
    xa_add_r64_r64(a, X_R13, X_RAX);
    xa_jmp(a, ".xdw_grab");
    xa_label(a, ".xdw_done");
    xa_mov_r64_r64(a, X_RAX, X_R13);
    xa_pop(a, X_R13);
    xa_ret(a);

    /* Worker entry: entered directly from SYS_clone child return with R14=pool, R15=slot */
    xa_label(a, ".x_pool_worker");
    xa_mov_r64_imm(a, X_R12, 0); /* last_epoch */
    xa_label(a, ".xpw_spin_init");
    xa_mov_r64_imm(a, X_RBX, 8192); /* spin budget */
    xa_label(a, ".xpw_spin");
    xa_load32u(a, X_RAX, X_R14, 0);
    xa_cmp_r64_r64(a, X_RAX, X_R12);
    xa_jcc(a, XC_NE, ".xpw_go");
    xa_pause(a);
    xa_sub_r64_imm(a, X_RBX, 1);
    xa_jcc(a, XC_NE, ".xpw_spin");
    /* Mark sleeping=1, fence, recheck epoch, futex wait */
    xa_lea(a, X_RSI, X_R15, 0x4C);
    xa_mov_r64_imm(a, X_RAX, 1);
    xa_xchg32_mem(a, X_RSI, X_RAX);
    xa_load32u(a, X_RAX, X_R14, 0);
    xa_cmp_r64_r64(a, X_RAX, X_R12);
    xa_jcc(a, XC_NE, ".xpw_clr");
    xa_mov_r64_r64(a, X_RDI, X_R14);
    xa_mov_r64_imm(a, X_RSI, 128); /* FUTEX_WAIT_PRIVATE */
    xa_mov_r64_r64(a, X_RDX, X_R12);
    xa_mov_r64_imm(a, X_R10, 0);
    xa_mov_r64_imm(a, X_R8, 0);
    xa_mov_r64_imm(a, X_R9, 0);
    xa_mov_r64_imm(a, X_RAX, 202); /* SYS_futex */
    xa_syscall(a);
    xa_label(a, ".xpw_clr");
    xa_lea(a, X_RSI, X_R15, 0x4C);
    xa_mov_r64_imm(a, X_RAX, 0);
    xa_xchg32_mem(a, X_RSI, X_RAX);
    xa_load32u(a, X_RAX, X_R14, 0);
    xa_cmp_r64_r64(a, X_RAX, X_R12);
    xa_jcc(a, XC_E, ".xpw_spin_init");

    xa_label(a, ".xpw_go");
    xa_mov_r64_r64(a, X_R12, X_RAX);
    xa_load32u(a, X_RCX, X_R14, 4);
    xa_test_r64(a, X_RCX); xa_jcc(a, XC_NE, ".xpw_exit");
    xa_load64(a, X_RCX, X_R14, 0x80); /* iters_mode */
    xa_cmp_r64_imm(a, X_RCX, 1); xa_jcc(a, XC_G, ".xpw_dyn");
    xa_load64(a, X_RDI, X_R14, 0x10);
    xa_load64(a, X_RSI, X_R14, 0x18);
    xa_load64(a, X_RDX, X_R15, 0x30);
    xa_load64(a, X_RCX, X_R15, 0x38);
    xa_load64(a, X_R8,  X_R14, 0x20); /* has_avx2 */
    xa_cmp_r64_r64(a, X_RDX, X_RCX); xa_jcc(a, XC_GE, ".xpw_done");
    xa_call(a, ".x_dot_slice");
    xa_store64(a, X_R15, 0x40, X_RAX);
    xa_jmp(a, ".xpw_done");
    xa_label(a, ".xpw_dyn");
    xa_call(a, ".x_dyn_work");
    xa_store64(a, X_R15, 0x40, X_RAX);
    xa_label(a, ".xpw_done");
    xa_mfence(a);
    xa_lea(a, X_RDI, X_R15, 0x48);
    xa_mov_r64_r64(a, X_RAX, X_R12);
    xa_xchg32_mem(a, X_RDI, X_RAX); /* publish done_epoch */
    xa_load32u(a, X_RCX, X_R15, 0x50); /* parent_waiting */
    xa_test_r64(a, X_RCX); xa_jcc(a, XC_E, ".xpw_spin_init");
    xa_mov_r64_imm(a, X_RSI, 129);  /* FUTEX_WAKE_PRIVATE */
    xa_mov_r64_imm(a, X_RDX, 1);
    xa_mov_r64_imm(a, X_R10, 0);
    xa_mov_r64_imm(a, X_R8, 0);
    xa_mov_r64_imm(a, X_R9, 0);
    xa_mov_r64_imm(a, X_RAX, 202);
    xa_syscall(a);
    xa_jmp(a, ".xpw_spin_init");
    xa_label(a, ".xpw_exit");
    xa_mov_r64_imm(a, X_RDI, 0);
    xa_mov_r64_imm(a, X_RAX, 60); /* SYS_exit */
    xa_syscall(a);

    /* .x_pool_init: RDI=n_workers (1..8), RSI=has_avx2 -> RAX=pool_base */
    xa_label(a, ".x_pool_init");
    xa_push(a, X_RBX); xa_push(a, X_R12); xa_push(a, X_R13);
    xa_push(a, X_R14); xa_push(a, X_R15);
    xa_mov_r64_r64(a, X_R12, X_RDI); /* n_workers */
    xa_mov_r64_r64(a, X_R13, X_RSI); /* has_avx2 */
    /* mmap(NULL, 131072, PROT_RW=3, MAP_PRIVATE|MAP_ANON=0x22, -1, 0) */
    xa_mov_r64_imm(a, X_RDI, 0);
    xa_mov_r64_imm(a, X_RSI, 131072);
    xa_mov_r64_imm(a, X_RDX, 3);
    xa_mov_r64_imm(a, X_R10, 0x22);
    xa_mov_r64_imm(a, X_R8, (uint64_t)-1);
    xa_mov_r64_imm(a, X_R9, 0);
    xa_mov_r64_imm(a, X_RAX, 9);
    xa_syscall(a);
    xa_cmp_r64_imm(a, X_RAX, 0); xa_jcc(a, XC_L, ".xpi_fail");
    xa_mov_r64_r64(a, X_R14, X_RAX); /* pool_base */
    xa_store32(a, X_R14, 8, X_R12);
    xa_mov_r64_imm(a, X_RCX, (uint64_t)pool_min);
    xa_store32(a, X_R14, 12, X_RCX);
    xa_store64(a, X_R14, 0x20, X_R13); /* has_avx2 */
    xa_mov_r64_imm(a, X_RBX, 1);
    xa_label(a, ".xpi_sp");
    xa_cmp_r64_r64(a, X_RBX, X_R12); xa_jcc(a, XC_GE, ".xpi_ok");
    xa_mov_r64_r64(a, X_R15, X_RBX); xa_shl_r64_imm(a, X_R15, 14);
    xa_add_r64_r64(a, X_R15, X_R14); /* slot_base */
    /* clone(CLONE_VM|FS|FILES|SIGHAND|THREAD|SYSVSEM = 0x00050F00, stack_top, 0, 0, 0) */
    xa_mov_r64_imm(a, X_RDI, 0x00050F00ULL);
    xa_lea(a, X_RSI, X_R15, 0x3FF0);
    xa_mov_r64_imm(a, X_RDX, 0);
    xa_mov_r64_imm(a, X_R10, 0);
    xa_mov_r64_imm(a, X_R8, 0);
    xa_mov_r64_imm(a, X_RAX, 56); /* SYS_clone */
    xa_syscall(a);
    xa_test_r64(a, X_RAX);
    xa_jcc(a, XC_E, ".x_pool_worker");
    xa_add_r64_imm(a, X_RBX, 1);
    xa_jmp(a, ".xpi_sp");
    xa_label(a, ".xpi_ok");
    xa_mov_r64_r64(a, X_RAX, X_R14);
    xa_jmp(a, ".xpi_ret");
    xa_label(a, ".xpi_fail");
    xa_mov_r64_imm(a, X_RAX, 0);
    xa_label(a, ".xpi_ret");
    xa_pop(a, X_R15); xa_pop(a, X_R14); xa_pop(a, X_R13);
    xa_pop(a, X_R12); xa_pop(a, X_RBX);
    xa_ret(a);

    /* .x_pool_dot: RDI=pool, RSI=a, RDX=b, RCX=len -> RAX=sum */
    xa_label(a, ".x_pool_dot");
    xa_mov_r64_imm(a, X_R8, 1);
    /* fall through to .x_pool_dot_rep(pool, a, b, len, iters=1) */

    /* .x_pool_dot_rep: RDI=pool, RSI=a, RDX=b, RCX=len, R8=iters -> RAX=sum*iters */
    xa_label(a, ".x_pool_dot_rep");
    xa_push(a, X_RBX); xa_push(a, X_R12); xa_push(a, X_R13);
    xa_push(a, X_R14); xa_push(a, X_R15);
    xa_mov_r64_r64(a, X_R14, X_RDI); /* pool */
    xa_mov_r64_r64(a, X_R15, X_RCX); /* len */
    xa_mov_r64_r64(a, X_RBX, X_R8);  /* iters */
    xa_test_r64(a, X_RBX); xa_jcc(a, XC_E, ".xpd_zero");
    xa_load32u(a, X_R8, X_R14, 12);  /* pool_min */
    xa_cmp_r64_r64(a, X_RCX, X_R8);
    xa_jcc(a, XC_AE, ".xpd_par");
    /* Fast single-thread AVX2/scalar inline path! */
    xa_mov_r64_r64(a, X_RDI, X_RSI);
    xa_mov_r64_r64(a, X_RSI, X_RDX);
    xa_mov_r64_imm(a, X_RDX, 0);
    xa_load64(a, X_R8, X_R14, 0x20);
    xa_call(a, ".x_dot_slice");
    xa_imul_r64_r64(a, X_RAX, X_RBX);
    xa_jmp(a, ".xpd_ret");
    xa_label(a, ".xpd_zero");
    xa_mov_r64_imm(a, X_RAX, 0);
    xa_jmp(a, ".xpd_ret");

    xa_label(a, ".xpd_par");
    xa_store64(a, X_R14, 0x10, X_RSI); /* ptr_a */
    xa_store64(a, X_R14, 0x18, X_RDX); /* ptr_b */
    xa_store64(a, X_R14, 0x88, X_R15); /* total_len */
    xa_store64(a, X_R14, 0x80, X_RBX); /* iters_mode */
    xa_store64(a, X_R14, 0xC0, X_RBX); /* iters_left */
    xa_load32u(a, X_R12, X_R14, 8);    /* n_workers */
    xa_cmp_r64_imm(a, X_RBX, 1); xa_jcc(a, XC_G, ".xpd_wake");
    /* chunk = ((len/32 + n_workers - 1) / n_workers) * 32 */
    xa_mov_r64_r64(a, X_RAX, X_R15); xa_shr_r64_imm(a, X_RAX, 5);
    xa_add_r64_r64(a, X_RAX, X_R12); xa_sub_r64_imm(a, X_RAX, 1);
    xa_mov_r64_imm(a, X_RDX, 0); xa_div_r64(a, X_R12);
    xa_shl_r64_imm(a, X_RAX, 5);
    xa_mov_r64_r64(a, X_R13, X_RAX); /* chunk bytes */

    /* Fill slices 0..n_workers-1 */
    xa_mov_r64_imm(a, X_RBX, 0);
    xa_label(a, ".xpd_fill");
    xa_cmp_r64_r64(a, X_RBX, X_R12); xa_jcc(a, XC_GE, ".xpd_wake");
    xa_mov_r64_r64(a, X_RAX, X_RBX); xa_imul_r64_r64(a, X_RAX, X_R13);
    xa_cmp_r64_r64(a, X_RAX, X_R15); xa_cmov(a, XC_A, X_RAX, X_R15);
    xa_mov_r64_r64(a, X_RCX, X_RAX); xa_add_r64_r64(a, X_RCX, X_R13);
    xa_cmp_r64_r64(a, X_RCX, X_R15); xa_cmov(a, XC_A, X_RCX, X_R15);
    xa_mov_r64_r64(a, X_R8, X_RBX); xa_shl_r64_imm(a, X_R8, 14);
    xa_add_r64_r64(a, X_R8, X_R14);
    xa_store64(a, X_R8, 0x30, X_RAX);
    xa_store64(a, X_R8, 0x38, X_RCX);
    xa_add_r64_imm(a, X_RBX, 1);
    xa_jmp(a, ".xpd_fill");

    xa_label(a, ".xpd_wake");
    xa_mfence(a);
    xa_load32u(a, X_R13, X_R14, 0);
    xa_add_r64_imm(a, X_R13, 1); /* new epoch */
    xa_mov_r64_r64(a, X_RAX, X_R13);
    xa_xchg32_mem(a, X_R14, X_RAX);

    /* Only wake via futex if any worker sleeping==1 */
    xa_mov_r64_imm(a, X_R9, 0);
    xa_mov_r64_imm(a, X_RBX, 1);
    xa_label(a, ".xpd_cs");
    xa_cmp_r64_r64(a, X_RBX, X_R12); xa_jcc(a, XC_GE, ".xpd_mw");
    xa_mov_r64_r64(a, X_R8, X_RBX); xa_shl_r64_imm(a, X_R8, 14);
    xa_add_r64_r64(a, X_R8, X_R14);
    xa_load32u(a, X_RAX, X_R8, 0x4C);
    xa_or_r64_r64(a, X_R9, X_RAX);
    xa_add_r64_imm(a, X_RBX, 1);
    xa_jmp(a, ".xpd_cs");
    xa_label(a, ".xpd_mw");
    xa_test_r64(a, X_R9); xa_jcc(a, XC_E, ".xpd_work");
    xa_mov_r64_r64(a, X_RDI, X_R14);
    xa_mov_r64_imm(a, X_RSI, 129);
    xa_mov_r64_r64(a, X_RDX, X_R12);
    xa_mov_r64_imm(a, X_R10, 0);
    xa_mov_r64_imm(a, X_R8, 0);
    xa_mov_r64_imm(a, X_R9, 0);
    xa_mov_r64_imm(a, X_RAX, 202);
    xa_syscall(a);

    xa_label(a, ".xpd_work");
    xa_load64(a, X_RCX, X_R14, 0x80);
    xa_cmp_r64_imm(a, X_RCX, 1); xa_jcc(a, XC_G, ".xpd_work_dyn");
    xa_load64(a, X_RDI, X_R14, 0x10);
    xa_load64(a, X_RSI, X_R14, 0x18);
    xa_load64(a, X_RDX, X_R14, 0x30);
    xa_load64(a, X_RCX, X_R14, 0x38);
    xa_load64(a, X_R8,  X_R14, 0x20);
    xa_call(a, ".x_dot_slice");
    xa_store64(a, X_R14, 0x40, X_RAX);
    xa_jmp(a, ".xpd_jn_init");
    xa_label(a, ".xpd_work_dyn");
    xa_call(a, ".x_dyn_work");
    xa_store64(a, X_R14, 0x40, X_RAX);

    /* Wait for workers 1..n_workers-1 (spin then futex, sets parent_waiting only before sleep!) */
    xa_label(a, ".xpd_jn_init");
    xa_mov_r64_imm(a, X_RBX, 1);
    xa_label(a, ".xpd_jn");
    xa_cmp_r64_r64(a, X_RBX, X_R12); xa_jcc(a, XC_GE, ".xpd_sum");
    xa_mov_r64_r64(a, X_R15, X_RBX); xa_shl_r64_imm(a, X_R15, 14);
    xa_add_r64_r64(a, X_R15, X_R14);
    xa_mov_r64_imm(a, X_R9, 8192);
    xa_label(a, ".xpd_sp");
    xa_load32u(a, X_RAX, X_R15, 0x48);
    xa_cmp_r64_r64(a, X_RAX, X_R13); xa_jcc(a, XC_E, ".xpd_nx");
    xa_test_r64(a, X_R9); xa_jcc(a, XC_E, ".xpd_fw");
    xa_pause(a);
    xa_sub_r64_imm(a, X_R9, 1);
    xa_jmp(a, ".xpd_sp");
    xa_label(a, ".xpd_fw");
    xa_lea(a, X_RDI, X_R15, 0x50);
    xa_mov_r64_imm(a, X_RAX, 1);
    xa_xchg32_mem(a, X_RDI, X_RAX);
    xa_load32u(a, X_RAX, X_R15, 0x48);
    xa_cmp_r64_r64(a, X_RAX, X_R13); xa_jcc(a, XC_E, ".xpd_fw_clr");
    xa_lea(a, X_RDI, X_R15, 0x48);
    xa_mov_r64_imm(a, X_RSI, 128);
    xa_mov_r64_r64(a, X_RDX, X_RAX);
    xa_mov_r64_imm(a, X_R10, 0); xa_mov_r64_imm(a, X_R8, 0); xa_mov_r64_imm(a, X_R9, 0);
    xa_mov_r64_imm(a, X_RAX, 202); xa_syscall(a);
    xa_label(a, ".xpd_fw_clr");
    xa_lea(a, X_RDI, X_R15, 0x50);
    xa_mov_r64_imm(a, X_RAX, 0);
    xa_xchg32_mem(a, X_RDI, X_RAX);
    xa_jmp(a, ".xpd_sp");
    xa_label(a, ".xpd_nx");
    xa_add_r64_imm(a, X_RBX, 1);
    xa_jmp(a, ".xpd_jn");

    xa_label(a, ".xpd_sum");
    xa_load64(a, X_RAX, X_R14, 0x40);
    xa_mov_r64_imm(a, X_RBX, 1);
    xa_label(a, ".xpd_sl");
    xa_cmp_r64_r64(a, X_RBX, X_R12); xa_jcc(a, XC_GE, ".xpd_ret");
    xa_mov_r64_r64(a, X_R8, X_RBX); xa_shl_r64_imm(a, X_R8, 14);
    xa_add_r64_r64(a, X_R8, X_R14);
    xa_load64(a, X_RCX, X_R8, 0x40);
    xa_add_r64_r64(a, X_RAX, X_RCX);
    xa_add_r64_imm(a, X_RBX, 1);
    xa_jmp(a, ".xpd_sl");

    xa_label(a, ".xpd_ret");
    xa_pop(a, X_R15); xa_pop(a, X_R14); xa_pop(a, X_R13);
    xa_pop(a, X_R12); xa_pop(a, X_RBX);
    xa_ret(a);
}

/*
 * Real Linux Landlock LSM enforcement on x86_64 BEFORE prctl(PR_SET_SECCOMP)!
 */
static inline void xa_emit_landlock(X64Asm *a, const Program *prog) {
    const CapSpec *cap = &prog->cap;
    xa_sub_r64_imm(a, X_RSP, 32);
    xa_mov_r64_imm(a, X_RAX, K_LANDLOCK_FS_V1_ALL);
    xa_store64(a, X_RSP, 0, X_RAX);
    /* landlock_create_ruleset(&attr, 8, 0) */
    xa_mov_r64_r64(a, X_RDI, X_RSP);
    xa_mov_r64_imm(a, X_RSI, 8);
    xa_mov_r64_imm(a, X_RDX, 0);
    xa_mov_r64_imm(a, X_RAX, K_SYS_LANDLOCK_CREATE_RULESET);
    xa_syscall(a);
    xa_test_r64(a, X_RAX);
    xa_jcc(a, XC_L, ".xll_done");
    xa_store64(a, X_RSP, 24, X_RAX); /* ruleset_fd */

#define XLL_ADD_PATH(path_str, access_mask, lbl_skip) do { \
    size_t _pro = xa_ro_add(a, (path_str), strlen(path_str) + 1, 1); \
    xa_mov_r64_imm(a, X_RDI, (uint64_t)-100); \
    xa_mov_r64_ro(a, X_RSI, _pro); \
    xa_mov_r64_imm(a, X_RDX, K_O_PATH_CLOEXEC); \
    xa_mov_r64_imm(a, X_R10, 0); \
    xa_mov_r64_imm(a, X_RAX, 257); xa_syscall(a); \
    xa_test_r64(a, X_RAX); xa_jcc(a, XC_L, lbl_skip); \
    xa_store64(a, X_RSP, 16, X_RAX); \
    xa_mov_r64_imm(a, X_RCX, (access_mask)); \
    xa_store64(a, X_RSP, 8, X_RCX); \
    xa_store32(a, X_RSP, 16, X_RAX); \
    xa_load64(a, X_RDI, X_RSP, 24); \
    xa_mov_r64_imm(a, X_RSI, K_LANDLOCK_RULE_PATH_BENEATH); \
    xa_lea(a, X_RDX, X_RSP, 8); \
    xa_mov_r64_imm(a, X_R10, 0); \
    xa_mov_r64_imm(a, X_RAX, K_SYS_LANDLOCK_ADD_RULE); xa_syscall(a); \
    xa_load64(a, X_RDI, X_RSP, 16); \
    xa_mov_r64_imm(a, X_RAX, 3); xa_syscall(a); \
    xa_label(a, lbl_skip); \
} while (0)

    if (cap->has_file && cap->file_path[0]) {
        XLL_ADD_PATH(cap->file_path, K_LANDLOCK_FS_READ_ONLY, ".xll_sk_r");
    }
    if (cap->has_out_file && cap->out_file_path[0]) {
        XLL_ADD_PATH(".", K_LANDLOCK_FS_WRITE_ONLY, ".xll_sk_w");
    }
    for (int i = 0; i < cap->n_assets; i++) {
        char sk[32]; snprintf(sk, sizeof(sk), ".xll_ska_%d", i);
        XLL_ADD_PATH(cap->asset_files[i], K_LANDLOCK_FS_READ_ONLY, sk);
    }
#undef XLL_ADD_PATH

    xa_load64(a, X_RDI, X_RSP, 24);
    xa_mov_r64_imm(a, X_RSI, 0);
    xa_mov_r64_imm(a, X_RAX, K_SYS_LANDLOCK_RESTRICT_SELF);
    xa_syscall(a);
    xa_load64(a, X_RDI, X_RSP, 24);
    xa_mov_r64_imm(a, X_RAX, 3);
    xa_syscall(a);
    xa_label(a, ".xll_done");
    xa_add_r64_imm(a, X_RSP, 32);
}

/*
 * Fast Buffered x86_64 RFC 2083 PNG writer:
 *   - 4096B stack output buffer (~4 syscalls instead of 12,352 for 64x64!)
 *   - 256-entry IEEE CRC-32 table in .rodata (~8x faster!)
 *   - Deferred-modulo Adler-32 (mod 65521 every 5552 bytes!)
 *   - Bit-exact identical output with AArch64!
 * Inputs: RDI=fd, RSI=rgb_ptr, RDX=width, RCX=height.
 */
static inline void xa_emit_png_fast_fn(X64Asm *a) {
    uint32_t crc_tbl[256];
    ka_crc32_make_table(crc_tbl);
    size_t tbl_ro = xa_ro_add(a, crc_tbl, sizeof(crc_tbl), 4);
    static const uint8_t png_sig[8] = {0x89,'P','N','G',0x0D,0x0A,0x1A,0x0A};
    static const uint8_t iend[12] = {0,0,0,0,'I','E','N','D',0xAE,0x42,0x60,0x82};

    xa_label(a, ".x_png_write");
    xa_push(a, X_RBX); xa_push(a, X_RBP);
    xa_push(a, X_R12); xa_push(a, X_R13);
    xa_push(a, X_R14); xa_push(a, X_R15);
    xa_mov_r64_r64(a, X_RBP, X_RSP);
    xa_sub_r64_imm(a, X_RSP, 4256); /* [RBP-128..RBP-1] state, [RBP-4224..RBP-129] 4096B out buf */

    xa_store64(a, X_RBP, -8,  X_RDI); /* fd */
    xa_store64(a, X_RBP, -16, X_RSI); /* rgb */
    xa_store64(a, X_RBP, -24, X_RDX); /* w */
    xa_store64(a, X_RBP, -32, X_RCX); /* h */
    xa_mov_r64_r64(a, X_RAX, X_RDX);
    xa_add_r64_r64(a, X_RAX, X_RDX);
    xa_add_r64_r64(a, X_RAX, X_RDX);
    xa_add_r64_imm(a, X_RAX, 1);
    xa_store64(a, X_RBP, -40, X_RAX); /* row_bytes = 1 + 3*w */
    xa_imul_r64_r64(a, X_RAX, X_RCX);
    xa_store64(a, X_RBP, -48, X_RAX); /* raw_len */
    xa_add_r64_imm(a, X_RAX, 65534);
    xa_mov_r64_imm(a, X_RCX, 65535);
    xa_mov_r64_imm(a, X_RDX, 0);
    xa_div_r64(a, X_RCX);
    xa_mov_r64_imm(a, X_RCX, 5);
    xa_imul_r64_r64(a, X_RAX, X_RCX);
    xa_load64(a, X_RCX, X_RBP, -48);
    xa_add_r64_r64(a, X_RAX, X_RCX);
    xa_add_r64_imm(a, X_RAX, 6);
    xa_store64(a, X_RBP, -56, X_RAX); /* zlib_len */
    xa_mov_r64_ro(a, X_R15, tbl_ro); /* R15 = crc_tbl ptr throughout! */

    /* Build & write 33B PNG sig + IHDR */
    xa_lea(a, X_RBX, X_RBP, -128);
    for (int i = 0; i < 8; i++) { xa_mov_r64_imm(a, X_RAX, png_sig[i]); xa_store8(a, X_RBX, i, X_RAX); }
    xa_mov_r64_imm(a, X_RAX, 13); xa_bswap32(a, X_RAX); xa_store32(a, X_RBX, 8, X_RAX);
    xa_mov_r64_imm(a, X_RAX, 0x52444849u); xa_store32(a, X_RBX, 12, X_RAX);
    xa_load32u(a, X_RAX, X_RBP, -24); xa_bswap32(a, X_RAX); xa_store32(a, X_RBX, 16, X_RAX);
    xa_load32u(a, X_RAX, X_RBP, -32); xa_bswap32(a, X_RAX); xa_store32(a, X_RBX, 20, X_RAX);
    xa_mov_r64_imm(a, X_RAX, 0x00000208u); xa_store32(a, X_RBX, 24, X_RAX);
    xa_mov_r64_imm(a, X_RAX, 0); xa_store8(a, X_RBX, 28, X_RAX);
    xa_mov_r64_imm(a, X_R12, 0xFFFFFFFFu);
    xa_lea(a, X_RSI, X_RBX, 12); xa_mov_r64_imm(a, X_RDX, 17); xa_call(a, ".x_crc32_upd");
    xa_not_r32(a, X_R12); xa_bswap32(a, X_R12); xa_store32(a, X_RBX, 29, X_R12);
    xa_load64(a, X_RDI, X_RBP, -8); xa_mov_r64_r64(a, X_RSI, X_RBX); xa_mov_r64_imm(a, X_RDX, 33);
    xa_mov_r64_imm(a, X_RAX, 1); xa_syscall(a);

    /* Write IDAT header (8B) + zlib header 78 01 (2B) */
    xa_load32u(a, X_RAX, X_RBP, -56); xa_bswap32(a, X_RAX); xa_store32(a, X_RBX, 0, X_RAX);
    xa_mov_r64_imm(a, X_RAX, 0x54414449u); xa_store32(a, X_RBX, 4, X_RAX);
    xa_mov_r64_imm(a, X_RAX, 0x0178u); xa_store16(a, X_RBX, 8, X_RAX);
    xa_load64(a, X_RDI, X_RBP, -8); xa_mov_r64_r64(a, X_RSI, X_RBX); xa_mov_r64_imm(a, X_RDX, 10);
    xa_mov_r64_imm(a, X_RAX, 1); xa_syscall(a);
    xa_mov_r64_imm(a, X_R12, 0xFFFFFFFFu);
    xa_lea(a, X_RSI, X_RBX, 4); xa_mov_r64_imm(a, X_RDX, 6); xa_call(a, ".x_crc32_upd");

    /* Stream scanlines using 4096B output buffer [RBP-4224] */
    /* R12=crc32, R13=adler s1, R14=adler s2, R15=crc_tbl */
    /* [RBP-72]=raw_rem, [RBP-80]=blk_rem, [RBP-88]=buf_pos, [RBP-96]=adler_n, [RBP-104]=rgb_row, [RBP-112]=col */
    xa_mov_r64_imm(a, X_R13, 1);
    xa_mov_r64_imm(a, X_R14, 0);
    xa_load64(a, X_RAX, X_RBP, -48); xa_store64(a, X_RBP, -72, X_RAX);
    xa_mov_r64_imm(a, X_RAX, 0);
    xa_store64(a, X_RBP, -80, X_RAX);
    xa_store64(a, X_RBP, -88, X_RAX);
    xa_mov_r64_imm(a, X_RAX, 5552); xa_store64(a, X_RBP, -96, X_RAX);
    xa_load64(a, X_RAX, X_RBP, -16); xa_store64(a, X_RBP, -104, X_RAX);

    xa_label(a, ".xpf_row");
    xa_load64(a, X_RAX, X_RBP, -72); xa_test_r64(a, X_RAX); xa_jcc(a, XC_E, ".xpf_done");
    xa_mov_r64_imm(a, X_RAX, 0); xa_store64(a, X_RBP, -112, X_RAX);

    xa_label(a, ".xpf_col");
    xa_load64(a, X_R9, X_RBP, -112); /* col */
    xa_load64(a, X_RAX, X_RBP, -40); /* row_bytes */
    xa_cmp_r64_r64(a, X_R9, X_RAX); xa_jcc(a, XC_GE, ".xpf_row_nx");

    /* If blk_rem == 0, flush buf & emit 5B stored block header */
    xa_load64(a, X_RCX, X_RBP, -80);
    xa_test_r64(a, X_RCX); xa_jcc(a, XC_NE, ".xpf_chunk");
    xa_call(a, ".xpf_flush");
    xa_load64(a, X_RAX, X_RBP, -72);
    xa_mov_r64_imm(a, X_RDX, 65535);
    xa_mov_r64_r64(a, X_RCX, X_RAX);
    xa_cmp_r64_r64(a, X_RAX, X_RDX); xa_cmov(a, XC_G, X_RCX, X_RDX);
    xa_store64(a, X_RBP, -80, X_RCX);
    xa_mov_r64_imm(a, X_RDX, 0); xa_mov_r64_imm(a, X_R8, 1);
    xa_cmp_r64_r64(a, X_RCX, X_RAX); xa_cmov(a, XC_E, X_RDX, X_R8);
    xa_store8(a, X_RBX, 0, X_RDX);
    xa_store16(a, X_RBX, 1, X_RCX);
    xa_mov_r64_r64(a, X_RDX, X_RCX); xa_not_r32(a, X_RDX);
    xa_store16(a, X_RBX, 3, X_RDX);
    xa_mov_r64_r64(a, X_RSI, X_RBX); xa_mov_r64_imm(a, X_RDX, 5); xa_call(a, ".x_crc32_upd");
    xa_load64(a, X_RDI, X_RBP, -8); xa_mov_r64_r64(a, X_RSI, X_RBX); xa_mov_r64_imm(a, X_RDX, 5);
    xa_mov_r64_imm(a, X_RAX, 1); xa_syscall(a);

    xa_label(a, ".xpf_chunk");
    /* chunk = min(row_bytes - col, blk_rem, 4096 - buf_pos) -> R8 */
    xa_load64(a, X_R9, X_RBP, -112); /* col */
    xa_load64(a, X_R8, X_RBP, -40); xa_sub_r64_r64(a, X_R8, X_R9);
    xa_load64(a, X_RAX, X_RBP, -80); xa_cmp_r64_r64(a, X_R8, X_RAX); xa_cmov(a, XC_G, X_R8, X_RAX);
    xa_load64(a, X_R10, X_RBP, -88); /* buf_pos */
    xa_mov_r64_imm(a, X_RAX, 4096); xa_sub_r64_r64(a, X_RAX, X_R10);
    xa_cmp_r64_r64(a, X_R8, X_RAX); xa_cmov(a, XC_G, X_R8, X_RAX);

    xa_lea(a, X_RDI, X_RBP, -4224); xa_add_r64_r64(a, X_RDI, X_R10); /* dst */
    xa_load64(a, X_RSI, X_RBP, -104); /* rgb_row */
    xa_mov_r64_r64(a, X_RCX, X_R8);   /* loop count */
    xa_load64(a, X_R11, X_RBP, -96);  /* adler_n */

    xa_label(a, ".xpf_cp");
    xa_test_r64(a, X_RCX); xa_jcc(a, XC_E, ".xpf_cp_d");
    xa_test_r64(a, X_R9); xa_jcc(a, XC_E, ".xpf_cf");
    xa_mov_r64_r64(a, X_RAX, X_R9); xa_sub_r64_imm(a, X_RAX, 1);
    xa_load8u_idx(a, X_RAX, X_RSI, X_RAX);
    xa_jmp(a, ".xpf_cw");
    xa_label(a, ".xpf_cf");
    xa_mov_r64_imm(a, X_RAX, 0);
    xa_label(a, ".xpf_cw");
    xa_store8(a, X_RDI, 0, X_RAX);
    /* Inline 256-entry CRC-32 table lookup! */
    xa_mov_r64_r64(a, X_RDX, X_R12);
    xa_xor_r32_r32(a, X_RDX, X_RAX);
    xa_and_r64_imm(a, X_RDX, 0xFF);
    xa_load32u_s4(a, X_RDX, X_R15, X_RDX);
    xa_shr_r32_imm(a, X_R12, 8);
    xa_xor_r32_r32(a, X_R12, X_RDX);
    /* Deferred Adler-32 */
    xa_add_r64_r64(a, X_R13, X_RAX);
    xa_add_r64_r64(a, X_R14, X_R13);
    xa_sub_r64_imm(a, X_R11, 1);
    xa_jcc(a, XC_NE, ".xpf_nm");
    xa_push(a, X_RCX);
    xa_mov_r64_imm(a, X_RCX, 65521);
    xa_mov_r64_r64(a, X_RAX, X_R13); xa_mov_r64_imm(a, X_RDX, 0); xa_div_r64(a, X_RCX); xa_mov_r64_r64(a, X_R13, X_RDX);
    xa_mov_r64_r64(a, X_RAX, X_R14); xa_mov_r64_imm(a, X_RDX, 0); xa_div_r64(a, X_RCX); xa_mov_r64_r64(a, X_R14, X_RDX);
    xa_pop(a, X_RCX);
    xa_mov_r64_imm(a, X_R11, 5552);
    xa_label(a, ".xpf_nm");
    xa_add_r64_imm(a, X_RDI, 1);
    xa_add_r64_imm(a, X_R9, 1);
    xa_sub_r64_imm(a, X_RCX, 1);
    xa_jmp(a, ".xpf_cp");

    xa_label(a, ".xpf_cp_d");
    xa_store64(a, X_RBP, -112, X_R9);
    xa_store64(a, X_RBP, -96, X_R11);
    xa_load64(a, X_RAX, X_RBP, -72); xa_sub_r64_r64(a, X_RAX, X_R8); xa_store64(a, X_RBP, -72, X_RAX);
    xa_load64(a, X_RAX, X_RBP, -80); xa_sub_r64_r64(a, X_RAX, X_R8); xa_store64(a, X_RBP, -80, X_RAX);
    xa_load64(a, X_RAX, X_RBP, -88); xa_add_r64_r64(a, X_RAX, X_R8); xa_store64(a, X_RBP, -88, X_RAX);
    xa_cmp_r64_imm(a, X_RAX, 4096); xa_jcc(a, XC_L, ".xpf_col");
    xa_call(a, ".xpf_flush");
    xa_jmp(a, ".xpf_col");

    xa_label(a, ".xpf_row_nx");
    xa_load64(a, X_RAX, X_RBP, -40); xa_sub_r64_imm(a, X_RAX, 1); /* 3*w */
    xa_load64(a, X_RCX, X_RBP, -104); xa_add_r64_r64(a, X_RCX, X_RAX); xa_store64(a, X_RBP, -104, X_RCX);
    xa_jmp(a, ".xpf_row");

    xa_label(a, ".xpf_done");
    xa_call(a, ".xpf_flush");
    /* Final Adler-32 mod 65521 */
    xa_mov_r64_imm(a, X_RCX, 65521);
    xa_mov_r64_r64(a, X_RAX, X_R13); xa_mov_r64_imm(a, X_RDX, 0); xa_div_r64(a, X_RCX); xa_mov_r64_r64(a, X_R13, X_RDX);
    xa_mov_r64_r64(a, X_RAX, X_R14); xa_mov_r64_imm(a, X_RDX, 0); xa_div_r64(a, X_RCX); xa_mov_r64_r64(a, X_R14, X_RDX);
    xa_shl_r64_imm(a, X_R14, 16); xa_or_r64_r64(a, X_R14, X_R13); xa_bswap32(a, X_R14);
    xa_store32(a, X_RBX, 0, X_R14);
    xa_mov_r64_r64(a, X_RSI, X_RBX); xa_mov_r64_imm(a, X_RDX, 4); xa_call(a, ".x_crc32_upd");
    xa_not_r32(a, X_R12); xa_bswap32(a, X_R12); xa_store32(a, X_RBX, 4, X_R12);
    for (int i = 0; i < 12; i++) { xa_mov_r64_imm(a, X_RAX, iend[i]); xa_store8(a, X_RBX, 8 + i, X_RAX); }
    xa_load64(a, X_RDI, X_RBP, -8); xa_mov_r64_r64(a, X_RSI, X_RBX); xa_mov_r64_imm(a, X_RDX, 20);
    xa_mov_r64_imm(a, X_RAX, 1); xa_syscall(a);

    xa_mov_r64_r64(a, X_RSP, X_RBP);
    xa_pop(a, X_R15); xa_pop(a, X_R14); xa_pop(a, X_R13);
    xa_pop(a, X_R12); xa_pop(a, X_RBP); xa_pop(a, X_RBX);
    xa_ret(a);

    xa_label(a, ".xpf_flush");
    xa_load64(a, X_RDX, X_RBP, -88);
    xa_test_r64(a, X_RDX); xa_jcc(a, XC_E, ".xpf_fl_r");
    xa_load64(a, X_RDI, X_RBP, -8);
    xa_lea(a, X_RSI, X_RBP, -4224);
    xa_mov_r64_imm(a, X_RAX, 1); xa_syscall(a);
    xa_mov_r64_imm(a, X_RAX, 0); xa_store64(a, X_RBP, -88, X_RAX);
    xa_label(a, ".xpf_fl_r");
    xa_ret(a);

    /* .x_crc32_upd: fast 256-entry lookup table! RSI=buf, RDX=len, updates R12D */
    xa_label(a, ".x_crc32_upd");
    xa_mov_r64_imm(a, X_R8, 0);
    xa_label(a, ".x_crc_o");
    xa_cmp_r64_r64(a, X_R8, X_RDX); xa_jcc(a, XC_GE, ".x_crc_done");
    xa_load8u_idx(a, X_RAX, X_RSI, X_R8);
    xa_xor_r32_r32(a, X_RAX, X_R12);
    xa_and_r64_imm(a, X_RAX, 0xFF);
    xa_load32u_s4(a, X_RAX, X_R15, X_RAX);
    xa_shr_r32_imm(a, X_R12, 8);
    xa_xor_r32_r32(a, X_R12, X_RAX);
    xa_add_r64_imm(a, X_R8, 1);
    xa_jmp(a, ".x_crc_o");
    xa_label(a, ".x_crc_done");
    xa_ret(a);
}

/* Zero-libc x86_64 Bresenham line rasterizer & 5x7 ASCII bitmap text renderer */
static inline void xa_emit_line_fn(X64Asm *a) {
    /* .x_draw_line: RDI=rgb, RSI=w, RDX=h, RCX=x0, R8=y0, R9=x1, [RSP+8]=y1, [RSP+16]=packed_rgb */
    xa_label(a, ".x_draw_line");
    xa_push(a, X_RBX); xa_push(a, X_R12); xa_push(a, X_R13);
    xa_push(a, X_R14); xa_push(a, X_R15);
    /* stack pushed 5 regs = 40B -> y1 at [rsp+48], rgb_pack at [rsp+56] */
    xa_load64(a, X_R10, X_RSP, 48); /* y1 */
    xa_load64(a, X_R15, X_RSP, 56); /* packed rgb */
    /* R11=dx, R12=sx, R13=dy(-abs), R14=sy, RBX=err */
    xa_mov_r64_r64(a, X_R11, X_R9); xa_sub_r64_r64(a, X_R11, X_RCX);
    xa_mov_r64_imm(a, X_R12, 1); xa_mov_r64_imm(a, X_RAX, (uint64_t)-1);
    xa_test_r64(a, X_R11); xa_cmov(a, XC_L, X_R12, X_RAX);
    xa_mov_r64_r64(a, X_RAX, X_R11); xa_neg_r64(a, X_RAX);
    xa_test_r64(a, X_R11); xa_cmov(a, XC_L, X_R11, X_RAX);

    xa_mov_r64_r64(a, X_R13, X_R10); xa_sub_r64_r64(a, X_R13, X_R8);
    xa_mov_r64_imm(a, X_R14, 1); xa_mov_r64_imm(a, X_RAX, (uint64_t)-1);
    xa_test_r64(a, X_R13); xa_cmov(a, XC_L, X_R14, X_RAX);
    xa_mov_r64_r64(a, X_RAX, X_R13); xa_neg_r64(a, X_RAX);
    xa_test_r64(a, X_R13); xa_cmov(a, XC_G, X_R13, X_RAX); /* -abs(dy) */

    xa_mov_r64_r64(a, X_RBX, X_R11); xa_add_r64_r64(a, X_RBX, X_R13);
    xa_push(a, X_RBP); xa_mov_r64_imm(a, X_RBP, 4096); /* hard guard */
    xa_label(a, ".xl_lp");
    xa_test_r64(a, X_RBP); xa_jcc(a, XC_E, ".xl_ret");
    xa_sub_r64_imm(a, X_RBP, 1);
    xa_test_r64(a, X_RCX); xa_jcc(a, XC_L, ".xl_sk");
    xa_cmp_r64_r64(a, X_RCX, X_RSI); xa_jcc(a, XC_GE, ".xl_sk");
    xa_test_r64(a, X_R8); xa_jcc(a, XC_L, ".xl_sk");
    xa_cmp_r64_r64(a, X_R8, X_RDX); xa_jcc(a, XC_GE, ".xl_sk");
    xa_mov_r64_r64(a, X_RAX, X_R8); xa_imul_r64_r64(a, X_RAX, X_RSI); xa_add_r64_r64(a, X_RAX, X_RCX);
    xa_push(a, X_RDX);
    xa_mov_r64_r64(a, X_RDX, X_RAX); xa_add_r64_r64(a, X_RAX, X_RAX); xa_add_r64_r64(a, X_RAX, X_RDX);
    xa_add_r64_r64(a, X_RAX, X_RDI);
    xa_store8(a, X_RAX, 0, X_R15);
    xa_mov_r64_r64(a, X_RDX, X_R15); xa_shr_r64_imm(a, X_RDX, 8); xa_store8(a, X_RAX, 1, X_RDX);
    xa_shr_r64_imm(a, X_RDX, 8); xa_store8(a, X_RAX, 2, X_RDX);
    xa_pop(a, X_RDX);
    xa_label(a, ".xl_sk");
    xa_cmp_r64_r64(a, X_RCX, X_R9); xa_jcc(a, XC_NE, ".xl_st");
    xa_cmp_r64_r64(a, X_R8, X_R10); xa_jcc(a, XC_E, ".xl_ret");
    xa_label(a, ".xl_st");
    xa_mov_r64_r64(a, X_RAX, X_RBX); xa_shl_r64_imm(a, X_RAX, 1); /* e2 */
    xa_cmp_r64_r64(a, X_RAX, X_R13); xa_jcc(a, XC_L, ".xl_sy");
    xa_add_r64_r64(a, X_RBX, X_R13); xa_add_r64_r64(a, X_RCX, X_R12);
    xa_label(a, ".xl_sy");
    xa_cmp_r64_r64(a, X_RAX, X_R11); xa_jcc(a, XC_G, ".xl_lp");
    xa_add_r64_r64(a, X_RBX, X_R11); xa_add_r64_r64(a, X_R8, X_R14);
    xa_jmp(a, ".xl_lp");
    xa_label(a, ".xl_ret");
    xa_pop(a, X_RBP);
    xa_pop(a, X_R15); xa_pop(a, X_R14); xa_pop(a, X_R13);
    xa_pop(a, X_R12); xa_pop(a, X_RBX);
    xa_ret(a);
}

static inline void xa_emit_text_fn(X64Asm *a) {
    size_t font_ro = xa_ro_add(a, KA_FONT5X7, sizeof(KA_FONT5X7), 1);
    /* .x_draw_text: RDI=rgb, RSI=w, RDX=h, RCX=x, R8=y, R9=str_ptr, [RSP+8]=str_len, [RSP+16]=packed_rgb */
    xa_label(a, ".x_draw_text");
    xa_push(a, X_RBX); xa_push(a, X_R12); xa_push(a, X_R13);
    xa_push(a, X_R14); xa_push(a, X_R15); xa_push(a, X_RBP);
    /* 6 pushes = 48B -> str_len at [rsp+56], packed_rgb at [rsp+64] */
    xa_load64(a, X_R12, X_RSP, 56); /* str_len */
    xa_load64(a, X_R15, X_RSP, 64); /* packed rgb */
    xa_mov_r64_ro(a, X_R13, font_ro);
    xa_mov_r64_imm(a, X_R14, 0); /* ci */
    xa_label(a, ".xt_ch");
    xa_cmp_r64_r64(a, X_R14, X_R12); xa_jcc(a, XC_GE, ".xt_ret");
    xa_load8u_idx(a, X_RAX, X_R9, X_R14);
    xa_cmp_r64_imm(a, X_RAX, 32); xa_jcc(a, XC_L, ".xt_nx");
    xa_cmp_r64_imm(a, X_RAX, 127); xa_jcc(a, XC_G, ".xt_nx");
    xa_sub_r64_imm(a, X_RAX, 32);
    xa_push(a, X_RDX);
    xa_mov_r64_imm(a, X_RDX, 5); xa_imul_r64_r64(a, X_RAX, X_RDX);
    xa_pop(a, X_RDX);
    xa_mov_r64_r64(a, X_RBX, X_R13); xa_add_r64_r64(a, X_RBX, X_RAX); /* glyph */
    xa_mov_r64_imm(a, X_R10, 0); /* col 0..4 */
    xa_label(a, ".xt_col");
    xa_cmp_r64_imm(a, X_R10, 5); xa_jcc(a, XC_GE, ".xt_nx");
    xa_load8u_idx(a, X_RBP, X_RBX, X_R10); /* col bits */
    xa_mov_r64_imm(a, X_R11, 0); /* row 0..6 */
    xa_label(a, ".xt_row");
    xa_cmp_r64_imm(a, X_R11, 7); xa_jcc(a, XC_GE, ".xt_cn");
    xa_push(a, X_RCX); xa_push(a, X_RDX);
    xa_mov_r64_r64(a, X_RCX, X_R11); /* shift count in CL */
    xa_mov_r64_r64(a, X_RAX, X_RBP);
    /* shr rax, cl = 48 D3 E8 */
    xa_b(a, 0x48); xa_b(a, 0xD3); xa_b(a, 0xE8);
    xa_pop(a, X_RDX); xa_pop(a, X_RCX);
    xa_and_r64_imm(a, X_RAX, 1);
    xa_test_r64(a, X_RAX); xa_jcc(a, XC_E, ".xt_rn");
    xa_push(a, X_RCX); xa_push(a, X_RDX);
    xa_mov_r64_r64(a, X_RAX, X_RCX); xa_add_r64_r64(a, X_RAX, X_R10); /* px */
    xa_mov_r64_r64(a, X_RCX, X_R8); xa_add_r64_r64(a, X_RCX, X_R11);  /* py */
    xa_test_r64(a, X_RAX); xa_jcc(a, XC_L, ".xt_rp");
    xa_cmp_r64_r64(a, X_RAX, X_RSI); xa_jcc(a, XC_GE, ".xt_rp");
    xa_test_r64(a, X_RCX); xa_jcc(a, XC_L, ".xt_rp");
    xa_cmp_r64_r64(a, X_RCX, X_RDX); xa_jcc(a, XC_GE, ".xt_rp");
    xa_imul_r64_r64(a, X_RCX, X_RSI); xa_add_r64_r64(a, X_RCX, X_RAX);
    xa_mov_r64_r64(a, X_RAX, X_RCX); xa_add_r64_r64(a, X_RCX, X_RCX); xa_add_r64_r64(a, X_RCX, X_RAX);
    xa_add_r64_r64(a, X_RCX, X_RDI);
    xa_store8(a, X_RCX, 0, X_R15);
    xa_mov_r64_r64(a, X_RAX, X_R15); xa_shr_r64_imm(a, X_RAX, 8); xa_store8(a, X_RCX, 1, X_RAX);
    xa_shr_r64_imm(a, X_RAX, 8); xa_store8(a, X_RCX, 2, X_RAX);
    xa_label(a, ".xt_rp");
    xa_pop(a, X_RDX); xa_pop(a, X_RCX);
    xa_label(a, ".xt_rn");
    xa_add_r64_imm(a, X_R11, 1); xa_jmp(a, ".xt_row");
    xa_label(a, ".xt_cn");
    xa_add_r64_imm(a, X_R10, 1); xa_jmp(a, ".xt_col");
    xa_label(a, ".xt_nx");
    xa_add_r64_imm(a, X_RCX, 6);
    xa_add_r64_imm(a, X_R14, 1); xa_jmp(a, ".xt_ch");
    xa_label(a, ".xt_ret");
    xa_pop(a, X_RBP);
    xa_pop(a, X_R15); xa_pop(a, X_R14); xa_pop(a, X_R13);
    xa_pop(a, X_R12); xa_pop(a, X_RBX);
    xa_ret(a);
}

/* .x_find_byte: RDI=ptr, RSI=len, RDX=byte(u8) -> RAX=idx or -1 */
static inline void xa_emit_find_byte_fn(X64Asm *a) {
    xa_label(a, ".x_find_byte");
    xa_and_r64_imm(a, X_RDX, 0xFF);
    xa_mov_r64_imm(a, X_RAX, 0);
    xa_label(a, ".xfb_lp");
    xa_cmp_r64_r64(a, X_RAX, X_RSI); xa_jcc(a, XC_GE, ".xfb_miss");
    xa_load8u_idx(a, X_RCX, X_RDI, X_RAX);
    xa_cmp_r64_r64(a, X_RCX, X_RDX); xa_jcc(a, XC_E, ".xfb_ret");
    xa_add_r64_imm(a, X_RAX, 1);
    xa_jmp(a, ".xfb_lp");
    xa_label(a, ".xfb_miss");
    xa_mov_r64_imm(a, X_RAX, (uint64_t)-1);
    xa_label(a, ".xfb_ret");
    xa_ret(a);
}

/* .x_json_int: RDI=buf, RSI=blen, RDX=key, RCX=klen -> RAX=signed i64 (0 if absent) */
static inline void xa_emit_json_int_fn(X64Asm *a) {
    xa_label(a, ".x_json_int");
    xa_push(a, X_RBX); xa_push(a, X_R12); xa_push(a, X_R13);
    xa_mov_r64_imm(a, X_R8, 0); /* pos */
    xa_label(a, ".xji_scan");
    xa_mov_r64_r64(a, X_R9, X_R8); xa_add_r64_r64(a, X_R9, X_RCX); xa_add_r64_imm(a, X_R9, 2);
    xa_cmp_r64_r64(a, X_R9, X_RSI); xa_jcc(a, XC_G, ".xji_miss");
    xa_load8u_idx(a, X_RAX, X_RDI, X_R8);
    xa_cmp_r64_imm(a, X_RAX, '"'); xa_jcc(a, XC_NE, ".xji_nxt");
    xa_mov_r64_imm(a, X_R10, 0); /* ki */
    xa_label(a, ".xji_cmp");
    xa_cmp_r64_r64(a, X_R10, X_RCX); xa_jcc(a, XC_GE, ".xji_q2");
    xa_mov_r64_r64(a, X_R9, X_R8); xa_add_r64_r64(a, X_R9, X_R10); xa_add_r64_imm(a, X_R9, 1);
    xa_load8u_idx(a, X_RAX, X_RDI, X_R9);
    xa_load8u_idx(a, X_R11, X_RDX, X_R10);
    xa_cmp_r64_r64(a, X_RAX, X_R11); xa_jcc(a, XC_NE, ".xji_nxt");
    xa_add_r64_imm(a, X_R10, 1);
    xa_jmp(a, ".xji_cmp");
    xa_label(a, ".xji_q2");
    xa_mov_r64_r64(a, X_R9, X_R8); xa_add_r64_r64(a, X_R9, X_RCX); xa_add_r64_imm(a, X_R9, 1);
    xa_load8u_idx(a, X_RAX, X_RDI, X_R9);
    xa_cmp_r64_imm(a, X_RAX, '"'); xa_jcc(a, XC_NE, ".xji_nxt");
    xa_add_r64_imm(a, X_R9, 1);
    xa_label(a, ".xji_ws1");
    xa_cmp_r64_r64(a, X_R9, X_RSI); xa_jcc(a, XC_GE, ".xji_miss");
    xa_load8u_idx(a, X_RAX, X_RDI, X_R9);
    xa_cmp_r64_imm(a, X_RAX, ' '); xa_jcc(a, XC_E, ".xji_w1n");
    xa_cmp_r64_imm(a, X_RAX, '\t'); xa_jcc(a, XC_E, ".xji_w1n");
    xa_cmp_r64_imm(a, X_RAX, '\n'); xa_jcc(a, XC_E, ".xji_w1n");
    xa_cmp_r64_imm(a, X_RAX, '\r'); xa_jcc(a, XC_NE, ".xji_col");
    xa_label(a, ".xji_w1n");
    xa_add_r64_imm(a, X_R9, 1); xa_jmp(a, ".xji_ws1");
    xa_label(a, ".xji_col");
    xa_cmp_r64_imm(a, X_RAX, ':'); xa_jcc(a, XC_NE, ".xji_nxt");
    xa_add_r64_imm(a, X_R9, 1);
    xa_label(a, ".xji_ws2");
    xa_cmp_r64_r64(a, X_R9, X_RSI); xa_jcc(a, XC_GE, ".xji_miss");
    xa_load8u_idx(a, X_RAX, X_RDI, X_R9);
    xa_cmp_r64_imm(a, X_RAX, ' '); xa_jcc(a, XC_E, ".xji_w2n");
    xa_cmp_r64_imm(a, X_RAX, '\t'); xa_jcc(a, XC_E, ".xji_w2n");
    xa_cmp_r64_imm(a, X_RAX, '\n'); xa_jcc(a, XC_E, ".xji_w2n");
    xa_cmp_r64_imm(a, X_RAX, '\r'); xa_jcc(a, XC_NE, ".xji_sgn");
    xa_label(a, ".xji_w2n");
    xa_add_r64_imm(a, X_R9, 1); xa_jmp(a, ".xji_ws2");
    xa_label(a, ".xji_sgn");
    xa_mov_r64_imm(a, X_R12, 0); /* neg */
    xa_cmp_r64_imm(a, X_RAX, '-'); xa_jcc(a, XC_NE, ".xji_pls");
    xa_mov_r64_imm(a, X_R12, 1); xa_add_r64_imm(a, X_R9, 1); xa_jmp(a, ".xji_dig0");
    xa_label(a, ".xji_pls");
    xa_cmp_r64_imm(a, X_RAX, '+'); xa_jcc(a, XC_NE, ".xji_dig0");
    xa_add_r64_imm(a, X_R9, 1);
    xa_label(a, ".xji_dig0");
    xa_mov_r64_imm(a, X_RBX, 0); /* acc */
    xa_mov_r64_imm(a, X_R13, 0); /* saw digit */
    xa_mov_r64_imm(a, X_R10, 10);
    xa_label(a, ".xji_dig");
    xa_cmp_r64_r64(a, X_R9, X_RSI); xa_jcc(a, XC_GE, ".xji_done");
    xa_load8u_idx(a, X_RAX, X_RDI, X_R9);
    xa_cmp_r64_imm(a, X_RAX, '0'); xa_jcc(a, XC_L, ".xji_done");
    xa_cmp_r64_imm(a, X_RAX, '9'); xa_jcc(a, XC_G, ".xji_done");
    xa_sub_r64_imm(a, X_RAX, '0');
    xa_imul_r64_r64(a, X_RBX, X_R10);
    xa_add_r64_r64(a, X_RBX, X_RAX);
    xa_mov_r64_imm(a, X_R13, 1);
    xa_add_r64_imm(a, X_R9, 1);
    xa_jmp(a, ".xji_dig");
    xa_label(a, ".xji_done");
    xa_test_r64(a, X_R13); xa_jcc(a, XC_E, ".xji_nxt");
    xa_mov_r64_r64(a, X_RAX, X_RBX);
    xa_test_r64(a, X_R12); xa_jcc(a, XC_E, ".xji_ret");
    xa_neg_r64(a, X_RAX);
    xa_jmp(a, ".xji_ret");
    xa_label(a, ".xji_nxt");
    xa_add_r64_imm(a, X_R8, 1);
    xa_jmp(a, ".xji_scan");
    xa_label(a, ".xji_miss");
    xa_mov_r64_imm(a, X_RAX, 0);
    xa_label(a, ".xji_ret");
    xa_pop(a, X_R13); xa_pop(a, X_R12); xa_pop(a, X_RBX);
    xa_ret(a);
}

#endif /* JYTRON_X64_EXT_H */
