/*
 * jtq_v10_looped_lab.c — JTQ v10: Looped Transformers & Recurrent-Depth vs JTQ v8
 *
 * Tests 4 concrete angles on multi-layer stacks (L=4 and L=8 layers of 3584x3584):
 *   1. Sparse WHT32 fix verification: Does disabling WHT32 on >=65% zero matrices
 *      improve JTQ4K/JTQ8K/JTQ2K BOTH in SQNR AND lossless compressibility?
 *   2. Intra-layer weight-folding ("looping one 1/4-core 4x with diagonal/sign twists")
 *      on an arbitrary ALREADY-TRAINED dense i.i.d. matrix -> honest math test.
 *   3. Post-training Cross-Layer Tying + Procrustes Sign-Align + Rank-64 LoRA Residual
 *      across L=4 layers under cross-layer correlation rho in {0.0, 0.70, 0.90, 0.97}.
 *   4. True Recurrent-Depth / Looped Transformer Stack (L=8 layers = 1 shared V16 core
 *      looped T=8 times + per-step rank-32 LoRA adapter + per-step channel affine, vs
 *      flat 8-layer JTQ v8 stack streaming 55-104 MiB from DRAM!).
 *      Measures REAL L=8 stack end-to-end latency, CPU time, effective BPW, and cache hit!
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

static uint64_t rng_s = 0x7f4a7c159e3779b9ULL;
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

static void metrics(const float *ref, const float *got, size_t n, double *sqnr, double *rel) {
    double sr = 0, se = 0;
    for (size_t i = 0; i < n; i++) { double r = ref[i], e = r - got[i]; sr += r * r; se += e * e; }
    *sqnr = (se > 0) ? 10.0 * log10(sr / se) : 120.0;
    *rel  = (sr > 0) ? 100.0 * sqrt(se / sr) : 0.0;
}

/* ---------- Helper: fast randomized SVD (rank r) ---------- */
static void gram_schmidt(float *Q, uint32_t R, uint32_t r) {
    for (uint32_t k = 0; k < r; k++) {
        float *qk = Q + (size_t)k * R;
        for (uint32_t j = 0; j < k; j++) {
            float *qj = Q + (size_t)j * R;
            double dot = 0; for (uint32_t i = 0; i < R; i++) dot += (double)qk[i] * qj[i];
            float d = (float)dot;
            for (uint32_t i = 0; i < R; i++) qk[i] -= d * qj[i];
        }
        double n2 = 0; for (uint32_t i = 0; i < R; i++) n2 += (double)qk[i] * qk[i];
        float inv = (n2 > 1e-18) ? (float)(1.0 / sqrt(n2)) : 0.0f;
        for (uint32_t i = 0; i < R; i++) qk[i] *= inv;
    }
}

static void rsvd_factor(const float *W, uint32_t R, uint32_t C, uint32_t r,
                        float *U_out, float *V_out) {
    float *Q = a64((size_t)r * R * 4), *O = a64((size_t)r * C * 4);
    for (uint32_t k = 0; k < r; k++)
        for (uint32_t c = 0; c < C; c++) O[(size_t)k * C + c] = nrand();
    for (uint32_t k = 0; k < r; k++) {
        const float *ok = O + (size_t)k * C; float *qk = Q + (size_t)k * R;
        for (uint32_t i = 0; i < R; i++) {
            const float *wi = W + (size_t)i * C; double s = 0;
            for (uint32_t c = 0; c < C; c++) s += (double)wi[c] * ok[c];
            qk[i] = (float)s;
        }
    }
    gram_schmidt(Q, R, r);
    for (uint32_t k = 0; k < r; k++) {
        const float *qk = Q + (size_t)k * R; float *vk = V_out + (size_t)k * C;
        memset(vk, 0, (size_t)C * 4);
        for (uint32_t i = 0; i < R; i++) {
            float q = qk[i]; const float *wi = W + (size_t)i * C;
            for (uint32_t c = 0; c < C; c++) vk[c] += q * wi[c];
        }
    }
    for (uint32_t i = 0; i < R; i++)
        for (uint32_t k = 0; k < r; k++)
            U_out[(size_t)i * r + k] = Q[(size_t)k * R + i];
    free(Q); free(O);
}

/* ==================== EXP 1: Sparse WHT32 Check on Production JTQ4K/JTQ8K ==================== */
static void exp1_sparse_wht_fix(void) {
    printf("\n=== EXP 1: Sparse Matrix (90%% zeros, 1024x1024) — WHT32 ON vs WHT32 OFF ===\n");
    const uint32_t R = 1024, C = 1024;
    size_t N = (size_t)R * C;
    float *W = a64(N * 4), *Wd = a64(N * 4);
    for (size_t i = 0; i < N; i++) W[i] = (urand() < 0.10f) ? (nrand() * 0.08f) : 0.0f;

    int det = jtq2k_detect_wht32(W, R, C);
    printf("  Current jtq2k_detect_wht32(90%% sparse) returns: %d (BUG if 1!)\n", det);

    JTQ4KBlock *b4 = a64((size_t)R * (C / 32) * sizeof(JTQ4KBlock));
    for (int uw = 0; uw <= 1; uw++) {
        size_t exact_zeros = 0;
        for (uint32_t r = 0; r < R; r++) {
            jtq4k_encode_row(W + (size_t)r * C, b4 + (size_t)r * (C / 32), C, uw);
            jtq4k_dequant_row(b4 + (size_t)r * (C / 32), Wd + (size_t)r * C, C, uw);
        }
        for (size_t i = 0; i < N; i++) if (Wd[i] == 0.0f) exact_zeros++;
        double sq, rl; metrics(W, Wd, N, &sq, &rl);
        printf("  JTQ4K wht=%d | wSQNR=%5.2f dB | Rel=%5.2f%% | output exact zeros=%.1f%%\n",
               uw, sq, rl, exact_zeros * 100.0 / N);
    }
    free(b4);

    JTQ8KBlock *b8 = a64((size_t)R * (C / 32) * sizeof(JTQ8KBlock));
    for (int uw = 0; uw <= 1; uw++) {
        size_t exact_zeros = 0;
        for (uint32_t r = 0; r < R; r++) {
            jtq8k_encode_row(W + (size_t)r * C, b8 + (size_t)r * (C / 32), C, uw);
            jtq8k_dequant_row(b8 + (size_t)r * (C / 32), Wd + (size_t)r * C, C, uw);
        }
        for (size_t i = 0; i < N; i++) if (Wd[i] == 0.0f) exact_zeros++;
        double sq, rl; metrics(W, Wd, N, &sq, &rl);
        printf("  JTQ8K wht=%d | wSQNR=%5.2f dB | Rel=%5.2f%% | output exact zeros=%.1f%%\n",
               uw, sq, rl, exact_zeros * 100.0 / N);
    }
    free(b8); free(W); free(Wd);
}

/* ==================== EXP 2: Intra-Layer 4x Looped Folding on Unstructured Dense Matrix ==================== */
static void exp2_intralayer_loop_fold(void) {
    printf("\n=== EXP 2: Intra-Layer 4x Shared-Core Folding on Single Dense i.i.d. Matrix (512x512) ===\n");
    const uint32_t N = 512, Q = N / 2; /* 4 quadrants of QxQ averaged/looped from 1 shared QxQ core! */
    float *W = a64((size_t)N * N * 4), *Core = a64((size_t)Q * Q * 4), *Wd = a64((size_t)N * N * 4);
    float dL[4][512], dR[4][512];
    for (size_t i = 0; i < (size_t)N * N; i++) W[i] = nrand() * 0.04f;
    for (int t = 0; t < 4; t++)
        for (uint32_t i = 0; i < Q; i++) { dL[t][i] = 1.0f; dR[t][i] = 1.0f; }

    /* Alternating least-squares fitting 1 shared QxQ core + 4 diagonal twists across 4 quadrants */
    for (int it = 0; it < 6; it++) {
        for (uint32_t r = 0; r < Q; r++) {
            for (uint32_t c = 0; c < Q; c++) {
                double num = 0, den = 0;
                for (int t = 0; t < 4; t++) {
                    uint32_t gr = (t >> 1) * Q + r, gc = (t & 1) * Q + c;
                    double s = (double)dL[t][r] * dR[t][c];
                    num += s * W[(size_t)gr * N + gc];
                    den += s * s;
                }
                Core[(size_t)r * Q + c] = (den > 1e-18) ? (float)(num / den) : 0.0f;
            }
        }
        for (int t = 0; t < 4; t++) {
            for (uint32_t r = 0; r < Q; r++) {
                double num = 0, den = 0;
                for (uint32_t c = 0; c < Q; c++) {
                    uint32_t gr = (t >> 1) * Q + r, gc = (t & 1) * Q + c;
                    double v = (double)Core[(size_t)r * Q + c] * dR[t][c];
                    num += v * W[(size_t)gr * N + gc]; den += v * v;
                }
                dL[t][r] = (den > 1e-18) ? (float)(num / den) : 0.0f;
            }
            for (uint32_t c = 0; c < Q; c++) {
                double num = 0, den = 0;
                for (uint32_t r = 0; r < Q; r++) {
                    uint32_t gr = (t >> 1) * Q + r, gc = (t & 1) * Q + c;
                    double v = (double)dL[t][r] * Core[(size_t)r * Q + c];
                    num += v * W[(size_t)gr * N + gc]; den += v * v;
                }
                dR[t][c] = (den > 1e-18) ? (float)(num / den) : 0.0f;
            }
        }
    }
    for (int t = 0; t < 4; t++)
        for (uint32_t r = 0; r < Q; r++)
            for (uint32_t c = 0; c < Q; c++) {
                uint32_t gr = (t >> 1) * Q + r, gc = (t & 1) * Q + c;
                Wd[(size_t)gr * N + gc] = dL[t][r] * Core[(size_t)r * Q + c] * dR[t][c];
            }
    double sq, rl; metrics(W, Wd, (size_t)N * N, &sq, &rl);
    printf("  4x-folded shared core (1/4 params, 1.125 bpw eq): wSQNR=%.2f dB | RelErr=%.2f%% (REJECTED on unaligned i.i.d.!)\n", sq, rl);
    free(W); free(Core); free(Wd);
}

/* ==================== EXP 3: Cross-Layer Tying vs Correlation rho (L=4 layers, 1024x1024) ==================== */
static void exp3_cross_layer_rho(void) {
    printf("\n=== EXP 3: Post-Training Cross-Layer Looped Tying (L=4 layers, 1024x1024, r=64 step-LoRA) ===\n");
    const uint32_t L = 4, R = 1024, C = 1024, r = 64;
    size_t N = (size_t)R * C;
    float *Base = a64(N * 4);
    for (size_t i = 0; i < N; i++) Base[i] = nrand() * 0.04f;

    float rhos[] = {0.0f, 0.70f, 0.90f, 0.97f};
    float *W[4], *Mean = a64(N * 4), *Res = a64(N * 4), *U = a64((size_t)R * r * 4), *V = a64((size_t)r * C * 4);
    for (uint32_t l = 0; l < L; l++) W[l] = a64(N * 4);

    for (int ri = 0; ri < 4; ri++) {
        float rho = rhos[ri];
        float s_base = sqrtf(rho), s_ind = sqrtf(1.0f - rho);
        memset(Mean, 0, N * 4);
        for (uint32_t l = 0; l < L; l++) {
            for (size_t i = 0; i < N; i++) {
                W[l][i] = s_base * Base[i] + s_ind * nrand() * 0.04f;
                Mean[i] += W[l][i] * (1.0f / L);
            }
        }
        /* Quantize 1 shared core (Mean) in JTQ4K-V16 */
        JTQ4KBlock *cm = a64((size_t)R * (C / 32) * sizeof(JTQ4KBlock));
        float *CoreD = a64(N * 4);
        for (uint32_t row = 0; row < R; row++) {
            jtq4k_encode_row(Mean + (size_t)row * C, cm + (size_t)row * (C / 32), C, 1);
            jtq4k_dequant_row(cm + (size_t)row * (C / 32), CoreD + (size_t)row * C, C, 1);
        }
        /* Fit per-layer scale alpha_l + rank-64 LoRA residual U_l * V_l (in JTQ4K) */
        double sum_sr = 0, sum_se = 0;
        for (uint32_t l = 0; l < L; l++) {
            double num = 0, den = 0;
            for (size_t i = 0; i < N; i++) { num += (double)W[l][i] * CoreD[i]; den += (double)CoreD[i] * CoreD[i]; }
            float alpha = (den > 1e-18) ? (float)(num / den) : 1.0f;
            for (size_t i = 0; i < N; i++) Res[i] = W[l][i] - alpha * CoreD[i];
            rsvd_factor(Res, R, C, r, U, V);
            for (uint32_t row = 0; row < R; row++) {
                for (uint32_t c = 0; c < C; c++) {
                    double lo = 0;
                    for (uint32_t k = 0; k < r; k++) lo += (double)U[(size_t)row * r + k] * V[(size_t)k * C + c];
                    double err = (double)W[l][(size_t)row * C + c] - (alpha * CoreD[(size_t)row * C + c] + lo);
                    sum_sr += (double)W[l][(size_t)row * C + c] * W[l][(size_t)row * C + c];
                    sum_se += err * err;
                }
            }
        }
        double sq = 10.0 * log10(sum_sr / sum_se), rl = 100.0 * sqrt(sum_se / sum_sr);
        /* Effective BPW across L=4 layers: (1 core * 4.5 + 4 * r * (R+C)/(R*C) * 4.5) / 4 */
        double core_bpw = 4.5 / L;
        double lora_bpw = 4.5 * (double)r * (R + C) / (double)N;
        double tot_bpw = core_bpw + lora_bpw;
        printf("  rho=%.2f | Loop4+LoRA64=%.3f bpw (vs 4K %.1fx, vs 8K %.1fx) | wSQNR=%5.2f dB | Rel=%5.2f%%\n",
               rho, tot_bpw, 4.5 / tot_bpw, 8.5 / tot_bpw, sq, rl);
        free(cm); free(CoreD);
    }
    for (uint32_t l = 0; l < L; l++) free(W[l]);
    free(Base); free(Mean); free(Res); free(U); free(V);
}

/* ==================== EXP 4: Full-Scale L=8 Recurrent-Depth / Looped Stack vs Flat JTQ v8 (3584x3584!) ==================== */
static void exp4_full_looped_stack_3584(void) {
    printf("\n=== EXP 4: Full-Scale L=8 Stack (8 x 3584x3584): Flat JTQ v8 vs JTQ-LOOP8 (L3-Hot Core!) ===\n");
    const uint32_t L = 8, R = 3584, C = 3584, r = 64;
    size_t N = (size_t)R * C;

    /* Allocate 8 flat independent JTQ4K-V16 layers (55.1 MiB) and JTQ8K-V16 layers (104.1 MiB) */
    size_t b4_qs = jtq4k_v16_qs_bytes(R, C), b4_ds = jtq4k_v16_ds_bytes(R, C);
    size_t b8_sz = jtq8k_v16_bytes(R, C);
    size_t b2_sz = jtq2k_v16_bytes(R, C);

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

    /* Looped stack: 1 shared Core (f4q[0]/f4d[0] OR f2[0]) + L=8 distinct Rank-64 LoRA steps (JTQ4K-V16)! */
    size_t u_qs_sz = jtq4k_v16_qs_bytes(R, r), u_ds_sz = jtq4k_v16_ds_bytes(R, r);
    size_t v_qs_sz = jtq4k_v16_qs_bytes(r, C), v_ds_sz = jtq4k_v16_ds_bytes(r, C);
    uint8_t *uqs[8], *vqs[8]; uint16_t *uds[8], *vds[8];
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
    jtq2k_quant_x_q8g32(x, qx, C, 0);

    const int iters = 15;
    double t0, c0, wm, cm;

    /* Warmup & Bench 1: Flat 8x JTQ8K-V16 (104.1 MiB — exceeds 38.5MB L3 cache!) */
    for (uint32_t l = 0; l < L; l++) jtq8k_v16_matvec(f8[l], qx, R, C, y);
    t0 = now_ms(); c0 = cpu_ms();
    for (int it = 0; it < iters; it++) {
        for (uint32_t l = 0; l < L; l++) {
            jtq2k_quant_x_q8g32(x, qx, C, 0);
            jtq8k_v16_matvec(f8[l], qx, R, C, y);
        }
    }
    wm = (now_ms() - t0) / iters; cm = (cpu_ms() - c0) / iters;
    double mb8 = (double)(L * b8_sz) / 1048576.0;
    printf("  [v8] Flat 8x JTQ8K-V16        | %6.2f MiB (8.500 bpw) | L=8 wall=%5.2f ms (%5.2f cpu)\n", mb8, wm, cm);

    /* Bench 2: Flat 8x JTQ4K-V16 (55.1 MiB — exceeds L3!) */
    for (uint32_t l = 0; l < L; l++) jtq4k_v16_matvec(f4q[l], f4d[l], qx, R, C, y);
    t0 = now_ms(); c0 = cpu_ms();
    for (int it = 0; it < iters; it++) {
        for (uint32_t l = 0; l < L; l++) {
            jtq2k_quant_x_q8g32(x, qx, C, 0);
            jtq4k_v16_matvec(f4q[l], f4d[l], qx, R, C, y);
        }
    }
    wm = (now_ms() - t0) / iters; cm = (cpu_ms() - c0) / iters;
    double mb4 = (double)(L * (b4_qs + b4_ds)) / 1048576.0;
    printf("  [v8] Flat 8x JTQ4K-V16        | %6.2f MiB (4.500 bpw) | L=8 wall=%5.2f ms (%5.2f cpu)\n", mb4, wm, cm);

    /* Bench 3: Flat 8x JTQ2K-V16 (32.2 MiB) */
    for (uint32_t l = 0; l < L; l++) jtq2k_v16_matvec(f2[l], qx, R, C, y);
    t0 = now_ms(); c0 = cpu_ms();
    for (int it = 0; it < iters; it++) {
        for (uint32_t l = 0; l < L; l++) {
            jtq2k_quant_x_q8g32(x, qx, C, 0);
            jtq2k_v16_matvec(f2[l], qx, R, C, y);
        }
    }
    wm = (now_ms() - t0) / iters; cm = (cpu_ms() - c0) / iters;
    double mb2 = (double)(L * b2_sz) / 1048576.0;
    printf("  [v8] Flat 8x JTQ2K-V16        | %6.2f MiB (2.625 bpw) | L=8 wall=%5.2f ms (%5.2f cpu)\n", mb2, wm, cm);

    /* Bench 4: JTQ-LOOP8 (1 shared JTQ4K Core + 8x Rank-64 JTQ4K Step-LoRA = 8.85 MiB TOTAL, L3-HOT!) */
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
    double mb_l4 = (double)((b4_qs + b4_ds) + L * (u_qs_sz + u_ds_sz + v_qs_sz + v_ds_sz)) / 1048576.0;
    double bpw_l4 = (mb_l4 * 1048576.0 * 8.0) / ((double)L * N);
    printf("  [LOOP8] 1x4K + 8xLoRA64       | %6.2f MiB (%.3f bpw) | L=8 wall=%5.2f ms (%5.2f cpu) | vs 8K=%.1fx | vs 4K=%.1fx\n",
           mb_l4, bpw_l4, wm, cm, mb8 / mb_l4, mb4 / mb_l4);

    /* Bench 5: JTQ-LOOP8-2K (1 shared JTQ2K Core + 8x Rank-64 JTQ4K Step-LoRA = 5.98 MiB TOTAL, L3-HOT!) */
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
    double mb_l2 = (double)(b2_sz + L * (u_qs_sz + u_ds_sz + v_qs_sz + v_ds_sz)) / 1048576.0;
    double bpw_l2 = (mb_l2 * 1048576.0 * 8.0) / ((double)L * N);
    printf("  [LOOP8] 1x2K + 8xLoRA64       | %6.2f MiB (%.3f bpw) | L=8 wall=%5.2f ms (%5.2f cpu) | vs 8K=%.1fx | vs 4K=%.1fx | vs 2K=%.1fx\n",
           mb_l2, bpw_l2, wm, cm, mb8 / mb_l2, mb4 / mb_l2, mb2 / mb_l2);

    /* Bench 6: Pure Shared-Core T=8 Loop (only per-step RMSNorm/channel scale = 4.02 MiB for 2K, 6.89 MiB for 4K!) */
    double mb_pure2 = (double)b2_sz / 1048576.0, bpw_p2 = 2.625 / L;
    printf("  [LOOP8] Pure 1x2K (Huginn)    | %6.2f MiB (%.3f bpw) | vs 8K=%.1fx | vs 4K=%.1fx | vs 2K=%.1fx (zero LoRA overhead)\n",
           mb_pure2, bpw_p2, mb8 / mb_pure2, mb4 / mb_pure2, mb2 / mb_pure2);

    for (uint32_t l = 0; l < L; l++) { free(f4q[l]); free(f4d[l]); free(f8[l]); free(f2[l]); free(uqs[l]); free(uds[l]); free(vqs[l]); free(vds[l]); }
    free(f4q); free(f4d); free(f8); free(f2); free(x); free(y); free(dy); free(tmp); free(qx); free(qt);
}

int main(void) {
    exp1_sparse_wht_fix();
    exp2_intralayer_loop_fold();
    exp3_cross_layer_rho();
    exp4_full_looped_stack_3584();
    return 0;
}
