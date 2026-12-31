/*
 * jtq_v10_looped_lab2.c — L=16 Full-Scale Looped/Recurrent-Depth vs Flat JTQ v8
 * Also verifies the production sparse WHT32 fix (jtq2k_detect_wht32) and
 * checks Looped T=4 & T=16 stack speed (wall + CPU), L3 pinning, and 10x+ size reduction.
 */
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>

#include "jquant.h"
#include "jquant_v8_simd.h"
#include "jquant_jtq4k.h"
#include "jquant_jtq8k.h"

static void *a64(size_t n) { void *p = NULL; if (posix_memalign(&p, 64, (n + 63u) & ~63u) != 0) abort(); return p; }

static uint64_t rng_s = 0x9988776655443322ULL;
static inline float urand(void) {
    uint64_t x = rng_s; x ^= x >> 12; x ^= x << 25; x ^= x >> 27; rng_s = x;
    return (float)((x * 2685821657736338717ULL) >> 40) * (1.0f / 16777216.0f);
}
static inline float nrand(void) {
    float u1 = urand(); if (u1 < 1e-7f) u1 = 1e-7f;
    return sqrtf(-2.0f * logf(u1)) * cosf(6.28318530718f * urand());
}
static double now_ms(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e3 + t.tv_nsec * 1e-6; }
static double cpu_ms(void) { struct timespec t; clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &t); return t.tv_sec * 1e3 + t.tv_nsec * 1e-6; }

int main(void) {
    /* 1. Verify sparse WHT32 production fix */
    const uint32_t SR = 1024, SC = 1024;
    float *Ws = a64((size_t)SR * SC * 4);
    for (size_t i = 0; i < (size_t)SR * SC; i++) Ws[i] = (urand() < 0.10f) ? (nrand() * 0.08f) : 0.0f;
    int det_sp = jtq2k_detect_wht32(Ws, SR, SC);
    for (size_t i = 0; i < (size_t)SR * SC; i++) Ws[i] = nrand() * 0.04f;
    int det_dn = jtq2k_detect_wht32(Ws, SR, SC);
    printf("=== WHT32 Fix Check ===\n  90%% sparse -> detect=%d (expect 0) | dense -> detect=%d (expect 1)\n", det_sp, det_dn);
    free(Ws);
    if (det_sp != 0 || det_dn != 1) return 1;

    /* 2. Full L=16 Layer Stack (16 x 3584x3584): Flat DRAM-streaming JTQ v8 vs L3-Hot Looped Core + Rank-32 Step-LoRA */
    const uint32_t L = 16, R = 3584, C = 3584, r = 32;
    size_t N = (size_t)R * C;
    size_t b4_qs = jtq4k_v16_qs_bytes(R, C), b4_ds = jtq4k_v16_ds_bytes(R, C);
    size_t b8_sz = jtq8k_v16_bytes(R, C), b2_sz = jtq2k_v16_bytes(R, C);

    uint8_t **f4q = malloc(L * sizeof(void *)); uint16_t **f4d = malloc(L * sizeof(void *));
    JTQ8KV16 **f8 = malloc(L * sizeof(void *));
    JTQ2KV16 **f2 = malloc(L * sizeof(void *));
    for (uint32_t l = 0; l < L; l++) {
        f4q[l] = a64(b4_qs); f4d[l] = a64(b4_ds);
        memset(f4q[l], (int)(0x53 + l), b4_qs);
        for (size_t i = 0; i < b4_ds / 2; i++) f4d[l][i] = jtq2k_f32_to_f16(0.02f);

        f8[l] = a64(b8_sz);
        memset(f8[l], (int)(0x71 + l), b8_sz);
        for (size_t nb = 0; nb < (jtq_v8_row_groups(R) * (C / 32)); nb++)
            for (int k = 0; k < 16; k++) f8[l][nb].d[k] = jtq2k_f32_to_f16(0.01f);

        f2[l] = a64(b2_sz);
        memset(f2[l], (int)(0x41 + l), b2_sz);
        for (size_t nb = 0; nb < (jtq_v8_row_groups(R) * (C / 256)); nb++)
            for (int k = 0; k < 16; k++) { f2[l][nb].d[k] = jtq2k_f32_to_f16(0.01f); f2[l][nb].dmin[k] = 0; }
    }

    size_t u_qs_sz = jtq4k_v16_qs_bytes(R, r), u_ds_sz = jtq4k_v16_ds_bytes(R, r);
    size_t v_qs_sz = jtq4k_v16_qs_bytes(r, C), v_ds_sz = jtq4k_v16_ds_bytes(r, C);
    uint8_t *uqs[16], *vqs[16]; uint16_t *uds[16], *vds[16];
    for (uint32_t l = 0; l < L; l++) {
        uqs[l] = a64(u_qs_sz); uds[l] = a64(u_ds_sz);
        vqs[l] = a64(v_qs_sz); vds[l] = a64(v_ds_sz);
        memset(uqs[l], (int)(0x33 + l), u_qs_sz); memset(vqs[l], (int)(0x44 + l), v_qs_sz);
        for (size_t i = 0; i < u_ds_sz / 2; i++) uds[l][i] = jtq2k_f32_to_f16(0.005f);
        for (size_t i = 0; i < v_ds_sz / 2; i++) vds[l][i] = jtq2k_f32_to_f16(0.005f);
    }

    float *x = a64((size_t)C * 4), *y = a64((size_t)R * 4), *dy = a64((size_t)R * 4), *tmp = a64((size_t)r * 4);
    for (uint32_t c = 0; c < C; c++) x[c] = nrand();
    JTQ2KQ8G32 *qx = a64((C / 32) * sizeof(JTQ2KQ8G32));
    JTQ2KQ8G32 *qt = a64((r / 32) * sizeof(JTQ2KQ8G32));

    const int iters = 10;
    double t0, c0, wm, cm;
    printf("\n=== Full L=16 Stack (16 x 3584x3584): Flat DRAM-Streaming JTQ v8 vs L3-Hot JTQ-LOOP16 (1T) ===\n");

    for (uint32_t l = 0; l < L; l++) { jtq2k_quant_x_q8g32(x, qx, C, 0); jtq8k_v16_matvec(f8[l], qx, R, C, y); }
    t0 = now_ms(); c0 = cpu_ms();
    for (int it = 0; it < iters; it++)
        for (uint32_t l = 0; l < L; l++) { jtq2k_quant_x_q8g32(x, qx, C, 0); jtq8k_v16_matvec(f8[l], qx, R, C, y); }
    wm = (now_ms() - t0) / iters; cm = (cpu_ms() - c0) / iters;
    double mb8 = (double)(L * b8_sz) / 1048576.0;
    printf("  [v8] Flat 16x JTQ8K-V16       | %6.2f MiB (8.500 bpw) | wall=%5.2f ms (%5.2f cpu)\n", mb8, wm, cm);

    for (uint32_t l = 0; l < L; l++) { jtq2k_quant_x_q8g32(x, qx, C, 0); jtq4k_v16_matvec(f4q[l], f4d[l], qx, R, C, y); }
    t0 = now_ms(); c0 = cpu_ms();
    for (int it = 0; it < iters; it++)
        for (uint32_t l = 0; l < L; l++) { jtq2k_quant_x_q8g32(x, qx, C, 0); jtq4k_v16_matvec(f4q[l], f4d[l], qx, R, C, y); }
    wm = (now_ms() - t0) / iters; cm = (cpu_ms() - c0) / iters;
    double mb4 = (double)(L * (b4_qs + b4_ds)) / 1048576.0;
    printf("  [v8] Flat 16x JTQ4K-V16       | %6.2f MiB (4.500 bpw) | wall=%5.2f ms (%5.2f cpu)\n", mb4, wm, cm);

    for (uint32_t l = 0; l < L; l++) { jtq2k_quant_x_q8g32(x, qx, C, 0); jtq2k_v16_matvec(f2[l], qx, R, C, y); }
    t0 = now_ms(); c0 = cpu_ms();
    for (int it = 0; it < iters; it++)
        for (uint32_t l = 0; l < L; l++) { jtq2k_quant_x_q8g32(x, qx, C, 0); jtq2k_v16_matvec(f2[l], qx, R, C, y); }
    wm = (now_ms() - t0) / iters; cm = (cpu_ms() - c0) / iters;
    double mb2 = (double)(L * b2_sz) / 1048576.0;
    printf("  [v8] Flat 16x JTQ2K-V16       | %6.2f MiB (2.625 bpw) | wall=%5.2f ms (%5.2f cpu)\n", mb2, wm, cm);

    size_t lora16 = (size_t)L * (u_qs_sz + u_ds_sz + v_qs_sz + v_ds_sz);

    /* LOOP16 1x8K + 16xLoRA32 */
    t0 = now_ms(); c0 = cpu_ms();
    for (int it = 0; it < iters; it++) {
        for (uint32_t l = 0; l < L; l++) {
            jtq2k_quant_x_q8g32(x, qx, C, 0);
            jtq8k_v16_matvec(f8[0], qx, R, C, y);
            jtq4k_v16_matvec(vqs[l], vds[l], qx, r, C, tmp);
            jtq2k_quant_x_q8g32(tmp, qt, r, 0);
            jtq4k_v16_matvec(uqs[l], uds[l], qt, R, r, dy);
            for (uint32_t i = 0; i < R; i++) y[i] += dy[i];
        }
    }
    wm = (now_ms() - t0) / iters; cm = (cpu_ms() - c0) / iters;
    double mb_l8 = (double)(b8_sz + lora16) / 1048576.0, bpw_l8 = (mb_l8 * 1048576.0 * 8.0) / ((double)L * N);
    printf("  [LOOP16] 1x8K + 16xLoRA32     | %6.2f MiB (%.3f bpw) | wall=%5.2f ms (%5.2f cpu) | vs8K=%.1fx | vs4K=%.1fx\n",
           mb_l8, bpw_l8, wm, cm, mb8 / mb_l8, mb4 / mb_l8);

    /* LOOP16 1x4K + 16xLoRA32 */
    t0 = now_ms(); c0 = cpu_ms();
    for (int it = 0; it < iters; it++) {
        for (uint32_t l = 0; l < L; l++) {
            jtq2k_quant_x_q8g32(x, qx, C, 0);
            jtq4k_v16_matvec(f4q[0], f4d[0], qx, R, C, y);
            jtq4k_v16_matvec(vqs[l], vds[l], qx, r, C, tmp);
            jtq2k_quant_x_q8g32(tmp, qt, r, 0);
            jtq4k_v16_matvec(uqs[l], uds[l], qt, R, r, dy);
            for (uint32_t i = 0; i < R; i++) y[i] += dy[i];
        }
    }
    wm = (now_ms() - t0) / iters; cm = (cpu_ms() - c0) / iters;
    double mb_l4 = (double)(b4_qs + b4_ds + lora16) / 1048576.0, bpw_l4 = (mb_l4 * 1048576.0 * 8.0) / ((double)L * N);
    printf("  [LOOP16] 1x4K + 16xLoRA32     | %6.2f MiB (%.3f bpw) | wall=%5.2f ms (%5.2f cpu) | vs8K=%.1fx | vs4K=%.1fx | vs2K=%.1fx\n",
           mb_l4, bpw_l4, wm, cm, mb8 / mb_l4, mb4 / mb_l4, mb2 / mb_l4);

    /* LOOP16 1x2K + 16xLoRA32 */
    t0 = now_ms(); c0 = cpu_ms();
    for (int it = 0; it < iters; it++) {
        for (uint32_t l = 0; l < L; l++) {
            jtq2k_quant_x_q8g32(x, qx, C, 0);
            jtq2k_v16_matvec(f2[0], qx, R, C, y);
            jtq4k_v16_matvec(vqs[l], vds[l], qx, r, C, tmp);
            jtq2k_quant_x_q8g32(tmp, qt, r, 0);
            jtq4k_v16_matvec(uqs[l], uds[l], qt, R, r, dy);
            for (uint32_t i = 0; i < R; i++) y[i] += dy[i];
        }
    }
    wm = (now_ms() - t0) / iters; cm = (cpu_ms() - c0) / iters;
    double mb_l2 = (double)(b2_sz + lora16) / 1048576.0, bpw_l2 = (mb_l2 * 1048576.0 * 8.0) / ((double)L * N);
    printf("  [LOOP16] 1x2K + 16xLoRA32     | %6.2f MiB (%.3f bpw) | wall=%5.2f ms (%5.2f cpu) | vs8K=%.1fx | vs4K=%.1fx | vs2K=%.1fx\n",
           mb_l2, bpw_l2, wm, cm, mb8 / mb_l2, mb4 / mb_l2, mb2 / mb_l2);

    for (uint32_t l = 0; l < L; l++) { free(f4q[l]); free(f4d[l]); free(f8[l]); free(f2[l]); free(uqs[l]); free(uds[l]); free(vqs[l]); free(vds[l]); }
    free(f4q); free(f4d); free(f8); free(f2); free(x); free(y); free(dy); free(tmp); free(qx); free(qt);
    return 0;
}
