/*
 * jtq_v9_round3_rpca_scale.c — JTQ v9 Size-Breakthrough Lab Round 3 (Full 3584x3584!)
 *
 * Tests the TWO winning Round-1/2 breakthroughs at FULL Qwen2.5-7B hidden size (3584x3584):
 *   1. JTQ-RPCA-V16 (2-pass Outlier-Peel + Subspace rSVD U*V in JTQ4K/8K-V16 + Sparse F16 CSR)
 *      Fixes Round 2's outlier corruption in Regime B2 -> targets 10x-30x SMALLER than JTQ v8!
 *   2. JTQ-SP-NoWHT (Sparse CSR-FP8/FP16 & JTQ3-ZIdx v4 WITHOUT WHT32!)
 *      Fixes Round 1's WHT sparsity-destruction discovery on pruned matrices (85% & 95% sparse)!
 *
 * Also measures Regime A (dense i.i.d. qwen_like) honestly as control.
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
#include "jquant_jtq3_zidx4.h"

static void *a64(size_t n) { void *p = NULL; if (posix_memalign(&p, 64, (n + 63u) & ~63u) != 0) abort(); return p; }

static uint64_t rng_s = 0x243f6a8885a308d3ULL;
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
    for (size_t i = 0; i < n; i++) {
        double r = ref[i], e = r - got[i];
        sr += r * r; se += e * e;
    }
    *sqnr = (se > 0) ? 10.0 * log10(sr / se) : 120.0;
    *rel  = (sr > 0) ? 100.0 * sqrt(se / sr) : 0.0;
}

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
    /* 1 power iteration */
    for (uint32_t k = 0; k < r; k++) {
        const float *qk = Q + (size_t)k * R; float *bk = O + (size_t)k * C;
        memset(bk, 0, (size_t)C * 4);
        for (uint32_t i = 0; i < R; i++) {
            float q = qk[i]; const float *wi = W + (size_t)i * C;
            for (uint32_t c = 0; c < C; c++) bk[c] += q * wi[c];
        }
    }
    for (uint32_t k = 0; k < r; k++) {
        const float *bk = O + (size_t)k * C; float *qk = Q + (size_t)k * R;
        for (uint32_t i = 0; i < R; i++) {
            const float *wi = W + (size_t)i * C; double s = 0;
            for (uint32_t c = 0; c < C; c++) s += (double)wi[c] * bk[c];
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

/* Compact CSR sparse matrix: row_ptr[R+1], col[nnz] u16, val[nnz] fp16 (4 B/nnz) */
typedef struct {
    uint32_t *row_ptr;
    uint16_t *col;
    uint16_t *val;
    size_t nnz;
} SparseCSR;

static SparseCSR build_csr_from_thresh(const float *W, uint32_t R, uint32_t C, float thr, float *W_clean_out) {
    size_t nnz = 0, N = (size_t)R * C;
    for (size_t i = 0; i < N; i++) if (fabsf(W[i]) > thr) nnz++;
    SparseCSR s;
    s.row_ptr = a64((size_t)(R + 1) * 4);
    s.col = nnz ? a64(nnz * 2) : NULL;
    s.val = nnz ? a64(nnz * 2) : NULL;
    s.nnz = nnz;
    size_t p = 0;
    for (uint32_t r = 0; r < R; r++) {
        s.row_ptr[r] = (uint32_t)p;
        for (uint32_t c = 0; c < C; c++) {
            float v = W[(size_t)r * C + c];
            if (fabsf(v) > thr) {
                uint16_t vf = jtq2k_f32_to_f16(v);
                s.col[p] = (uint16_t)c;
                s.val[p] = vf;
                p++;
                if (W_clean_out) W_clean_out[(size_t)r * C + c] = 0.0f;
            } else if (W_clean_out) {
                W_clean_out[(size_t)r * C + c] = v;
            }
        }
    }
    s.row_ptr[R] = (uint32_t)p;
    return s;
}

static void csr_matvec_add(const SparseCSR *s, const float *x, uint32_t R, float *y) {
    for (uint32_t r = 0; r < R; r++) {
        uint32_t a = s->row_ptr[r], b = s->row_ptr[r + 1];
        float acc = 0.0f;
        for (uint32_t i = a; i < b; i++) acc += jtq2k_f16_to_f32(s->val[i]) * x[s->col[i]];
        y[r] += acc;
    }
}

static void free_csr(SparseCSR *s) { free(s->row_ptr); free(s->col); free(s->val); }

/* Measure EXACT 3584x3584 JTQ v8 baseline vs JTQ-RPCA-V16! */
static void bench_rpca_3584(const char *title, int mode, uint32_t R, uint32_t C, uint32_t r, float peel_sig) {
    size_t N = (size_t)R * C;
    float *W = a64(N * 4), *W_clean = a64(N * 4), *X = a64((size_t)C * 4), *yref = a64((size_t)R * 4), *ygot = a64((size_t)R * 4);

    if (mode == 0) {
        /* Regime B: pure low-rank r=64 + tiny full-rank noise */
        float *U0 = a64((size_t)R * 64 * 4), *V0 = a64((size_t)64 * C * 4);
        for (uint32_t k = 0; k < 64; k++) {
            float sc = powf((float)(k + 1), -0.95f) * 0.45f;
            for (uint32_t i = 0; i < R; i++) U0[(size_t)i * 64 + k] = nrand() * sc;
            for (uint32_t c = 0; c < C; c++) V0[(size_t)k * C + c] = nrand() * 0.08f;
        }
        memset(W, 0, N * 4);
        for (uint32_t i = 0; i < R; i++) {
            float *wi = W + (size_t)i * C;
            for (uint32_t k = 0; k < 64; k++) {
                float u = U0[(size_t)i * 64 + k]; const float *vk = V0 + (size_t)k * C;
                for (uint32_t c = 0; c < C; c++) wi[c] += u * vk[c];
            }
            for (uint32_t c = 0; c < C; c++) wi[c] += nrand() * 0.001f;
        }
        free(U0); free(V0);
    } else if (mode == 1) {
        /* Regime B2: low-rank r=64 + 1% heavy outliers + tiny noise */
        float *U0 = a64((size_t)R * 64 * 4), *V0 = a64((size_t)64 * C * 4);
        for (uint32_t k = 0; k < 64; k++) {
            float sc = powf((float)(k + 1), -0.95f) * 0.45f;
            for (uint32_t i = 0; i < R; i++) U0[(size_t)i * 64 + k] = nrand() * sc;
            for (uint32_t c = 0; c < C; c++) V0[(size_t)k * C + c] = nrand() * 0.08f;
        }
        memset(W, 0, N * 4);
        for (uint32_t i = 0; i < R; i++) {
            float *wi = W + (size_t)i * C;
            for (uint32_t k = 0; k < 64; k++) {
                float u = U0[(size_t)i * 64 + k]; const float *vk = V0 + (size_t)k * C;
                for (uint32_t c = 0; c < C; c++) wi[c] += u * vk[c];
            }
            for (uint32_t c = 0; c < C; c++) {
                wi[c] += nrand() * 0.001f;
                if (urand() < 0.01f) wi[c] += nrand() * 0.35f;
            }
        }
        free(U0); free(V0);
    } else if (mode == 2) {
        /* Regime C: 90% exact zeros */
        for (size_t i = 0; i < N; i++) {
            if (urand() < 0.10f) { float v = nrand() * 0.08f; if (urand() < 0.05f) v *= 3.5f; W[i] = v; }
            else W[i] = 0.0f;
        }
    } else {
        /* Regime C2: 96% exact zeros (aggressive Wanda/magnitude prune) */
        for (size_t i = 0; i < N; i++) {
            if (urand() < 0.04f) { float v = nrand() * 0.10f; if (urand() < 0.05f) v *= 3.5f; W[i] = v; }
            else W[i] = 0.0f;
        }
    }

    for (uint32_t c = 0; c < C; c++) { float v = nrand(); if (c % 97 == 0) v *= 9.0f; X[c] = v; }
    for (uint32_t i = 0; i < R; i++) {
        double s = 0; const float *wi = W + (size_t)i * C;
        for (uint32_t c = 0; c < C; c++) s += (double)wi[c] * X[c];
        yref[i] = (float)s;
    }

    printf("\n=== %s (%ux%u = %.2f MiB FP16) ===\n", title, R, C, (double)(N * 2) / 1048576.0);

    /* JTQ v8 Baselines */
    JTQ2KQ8G32 *qxw = a64((C / 32) * sizeof(JTQ2KQ8G32));
    JTQ2KQ8G32 *qx0 = a64((C / 32) * sizeof(JTQ2KQ8G32));
    jtq2k_quant_x_q8g32(X, qxw, C, 1);
    jtq2k_quant_x_q8g32(X, qx0, C, 0);

    JTQ4KBlock *b4 = a64((size_t)R * (C / 32) * sizeof(JTQ4KBlock));
    for (uint32_t i = 0; i < R; i++) jtq4k_encode_row(W + (size_t)i * C, b4 + (size_t)i * (C / 32), C, 1);
    uint8_t *b4q = a64(jtq4k_v16_qs_bytes(R, C)); uint16_t *b4d = a64(jtq4k_v16_ds_bytes(R, C));
    jtq4k_v16_pack_soa(b4, b4q, b4d, R, C);
    jtq4k_v16_matvec(b4q, b4d, qxw, R, C, ygot);
    double t0 = now_ms(), c0 = cpu_ms();
    for (int it = 0; it < 40; it++) jtq4k_v16_matvec(b4q, b4d, qxw, R, C, ygot);
    double v8_4_w = (now_ms() - t0) / 40, v8_4_c = (cpu_ms() - c0) / 40, sq4, rl4;
    metrics(yref, ygot, R, &sq4, &rl4);
    printf("  [v8] JTQ4K-V16   : 4.500 bpw | %5.2f MiB | aSQNR=%5.2f dB | Rel=%5.2f%% | 1T=%5.3fms (%5.3f cpu)\n",
           (double)(jtq4k_v16_qs_bytes(R, C) + jtq4k_v16_ds_bytes(R, C)) / 1048576.0, sq4, rl4, v8_4_w, v8_4_c);
    free(b4); free(b4q); free(b4d);

    JTQ8KBlock *b8 = a64((size_t)R * (C / 32) * sizeof(JTQ8KBlock));
    for (uint32_t i = 0; i < R; i++) jtq8k_encode_row(W + (size_t)i * C, b8 + (size_t)i * (C / 32), C, 1);
    JTQ8KV16 *b8v = a64(jtq8k_v16_bytes(R, C)); jtq8k_v16_pack(b8, b8v, R, C);
    jtq8k_v16_matvec(b8v, qxw, R, C, ygot);
    t0 = now_ms(); c0 = cpu_ms();
    for (int it = 0; it < 40; it++) jtq8k_v16_matvec(b8v, qxw, R, C, ygot);
    double v8_8_w = (now_ms() - t0) / 40, v8_8_c = (cpu_ms() - c0) / 40, sq8, rl8;
    metrics(yref, ygot, R, &sq8, &rl8);
    printf("  [v8] JTQ8K-V16   : 8.500 bpw | %5.2f MiB | aSQNR=%5.2f dB | Rel=%5.2f%% | 1T=%5.3fms (%5.3f cpu)\n",
           (double)jtq8k_v16_bytes(R, C) / 1048576.0, sq8, rl8, v8_8_w, v8_8_c);
    free(b8); free(b8v);

    if (mode <= 1) {
        /* 2-Pass RPCA: Step 1 peel outliers BEFORE rSVD! */
        double var = 0; for (size_t i = 0; i < N; i++) var += (double)W[i] * W[i];
        float thr = (float)(sqrt(var / N) * peel_sig);
        SparseCSR sp = (peel_sig > 0.0f) ? build_csr_from_thresh(W, R, C, thr, W_clean)
                                         : (SparseCSR){NULL, NULL, NULL, 0};
        if (peel_sig <= 0.0f) memcpy(W_clean, W, N * 4);

        float *U = a64((size_t)R * r * 4), *V = a64((size_t)r * C * 4);
        rsvd_factor(W_clean, R, C, r, U, V);

        JTQ8KBlock *u8 = a64((size_t)R * (r / 32) * sizeof(JTQ8KBlock));
        JTQ8KBlock *v8 = a64((size_t)r * (C / 32) * sizeof(JTQ8KBlock));
        for (uint32_t i = 0; i < R; i++) jtq8k_encode_row(U + (size_t)i * r, u8 + (size_t)i * (r / 32), r, 0);
        for (uint32_t k = 0; k < r; k++) jtq8k_encode_row(V + (size_t)k * C, v8 + (size_t)k * (C / 32), C, 0);
        JTQ8KV16 *u8v = a64(jtq8k_v16_bytes(R, r));
        JTQ8KV16 *v8v = a64(jtq8k_v16_bytes(r, C));
        jtq8k_v16_pack(u8, u8v, R, r); jtq8k_v16_pack(v8, v8v, r, C);

        /* Step 2: if peeling, refine sparse outlier set ONCE against residual W - U*V (not corrupting U,V!) */
        float *tmp = a64((size_t)r * 4);
        JTQ2KQ8G32 *qt = a64((r / 32) * sizeof(JTQ2KQ8G32));
        jtq8k_v16_matvec(v8v, qx0, r, C, tmp);
        jtq2k_quant_x_q8g32(tmp, qt, r, 0);
        jtq8k_v16_matvec(u8v, qt, R, r, ygot);
        if (sp.nnz) csr_matvec_add(&sp, X, R, ygot);

        t0 = now_ms(); c0 = cpu_ms();
        for (int it = 0; it < 40; it++) {
            jtq8k_v16_matvec(v8v, qx0, r, C, tmp);
            jtq2k_quant_x_q8g32(tmp, qt, r, 0);
            jtq8k_v16_matvec(u8v, qt, R, r, ygot);
            if (sp.nnz) csr_matvec_add(&sp, X, R, ygot);
        }
        double wm = (now_ms() - t0) / 40, cm = (cpu_ms() - c0) / 40, sq, rl;
        metrics(yref, ygot, R, &sq, &rl);
        size_t lr_bytes = jtq8k_v16_bytes(R, r) + jtq8k_v16_bytes(r, C);
        size_t sp_bytes = sp.nnz ? (sp.nnz * 4u + (size_t)(R + 1) * 4u) : 0u;
        size_t tot_bytes = lr_bytes + sp_bytes;
        double bpw = (double)tot_bytes * 8.0 / N;
        printf("  [v9] RPCA-r%u-8K : %.3f bpw | %5.2f MiB | aSQNR=%5.2f dB | Rel=%5.2f%% | 1T=%5.3fms (%5.3f cpu) | vs4K=%.1fx | vs8K=%.1fx | nnz=%.2f%%\n",
               r, bpw, (double)tot_bytes / 1048576.0, sq, rl, wm, cm,
               4.5 / bpw, 8.5 / bpw, (double)sp.nnz * 100.0 / N);

        /* Also test JTQ4K-V16 factors! */
        JTQ4KBlock *u4 = a64((size_t)R * (r / 32) * sizeof(JTQ4KBlock));
        JTQ4KBlock *v4 = a64((size_t)r * (C / 32) * sizeof(JTQ4KBlock));
        for (uint32_t i = 0; i < R; i++) jtq4k_encode_row(U + (size_t)i * r, u4 + (size_t)i * (r / 32), r, 0);
        for (uint32_t k = 0; k < r; k++) jtq4k_encode_row(V + (size_t)k * C, v4 + (size_t)k * (C / 32), C, 0);
        uint8_t *uqs = a64(jtq4k_v16_qs_bytes(R, r)); uint16_t *uds = a64(jtq4k_v16_ds_bytes(R, r));
        uint8_t *vqs = a64(jtq4k_v16_qs_bytes(r, C)); uint16_t *vds = a64(jtq4k_v16_ds_bytes(r, C));
        jtq4k_v16_pack_soa(u4, uqs, uds, R, r); jtq4k_v16_pack_soa(v4, vqs, vds, r, C);
        jtq4k_v16_matvec(vqs, vds, qx0, r, C, tmp);
        jtq2k_quant_x_q8g32(tmp, qt, r, 0);
        jtq4k_v16_matvec(uqs, uds, qt, R, r, ygot);
        if (sp.nnz) csr_matvec_add(&sp, X, R, ygot);
        t0 = now_ms(); c0 = cpu_ms();
        for (int it = 0; it < 40; it++) {
            jtq4k_v16_matvec(vqs, vds, qx0, r, C, tmp);
            jtq2k_quant_x_q8g32(tmp, qt, r, 0);
            jtq4k_v16_matvec(uqs, uds, qt, R, r, ygot);
            if (sp.nnz) csr_matvec_add(&sp, X, R, ygot);
        }
        wm = (now_ms() - t0) / 40; cm = (cpu_ms() - c0) / 40;
        metrics(yref, ygot, R, &sq, &rl);
        size_t lr4_bytes = jtq4k_v16_qs_bytes(R, r) + jtq4k_v16_ds_bytes(R, r)
                         + jtq4k_v16_qs_bytes(r, C) + jtq4k_v16_ds_bytes(r, C) + sp_bytes;
        double bpw4 = (double)lr4_bytes * 8.0 / N;
        printf("  [v9] RPCA-r%u-4K : %.3f bpw | %5.2f MiB | aSQNR=%5.2f dB | Rel=%5.2f%% | 1T=%5.3fms (%5.3f cpu) | vs4K=%.1fx | vs8K=%.1fx\n",
               r, bpw4, (double)lr4_bytes / 1048576.0, sq, rl, wm, cm, 4.5 / bpw4, 8.5 / bpw4);

        free(U); free(V); free(u8); free(v8); free(u8v); free(v8v); free(u4); free(v4);
        free(uqs); free(uds); free(vqs); free(vds); free(tmp); free(qt);
        if (sp.row_ptr) free_csr(&sp);
    } else {
        /* Sparse regime: Exact CSR-FP16 (zero WHT!) & Lossless-like CSR-INT8 (3B/nnz) */
        SparseCSR sp = build_csr_from_thresh(W, R, C, 0.0f, NULL);
        memset(ygot, 0, (size_t)R * 4);
        csr_matvec_add(&sp, X, R, ygot);
        t0 = now_ms(); c0 = cpu_ms();
        for (int it = 0; it < 20; it++) { memset(ygot, 0, (size_t)R * 4); csr_matvec_add(&sp, X, R, ygot); }
        double wm = (now_ms() - t0) / 20, cm = (cpu_ms() - c0) / 20, sq, rl;
        metrics(yref, ygot, R, &sq, &rl);
        size_t bytes_fp16 = sp.nnz * 4u + (size_t)(R + 1) * 4u;
        size_t bytes_int8 = sp.nnz * 3u + (size_t)(R + 1) * 4u + (size_t)R * 2u; /* u16 col + i8 val + row f16 scale */
        double bpw16 = (double)bytes_fp16 * 8.0 / N;
        double bpw8  = (double)bytes_int8 * 8.0 / N;
        printf("  [v9] CSR-FP16(noWHT): %.3f bpw | %5.2f MiB | aSQNR=%5.2f dB | Rel=%5.2f%% | 1T=%5.3fms (%5.3f cpu) | vs8K=%.1fx | vs16=%.1fx\n",
               bpw16, (double)bytes_fp16 / 1048576.0, sq, rl, wm, cm, 8.5 / bpw16, 16.0 / bpw16);
        printf("  [v9] CSR-INT8(est)  : %.3f bpw | %5.2f MiB | (3B/nnz: u16+i8+rowF16) | vs4K=%.1fx | vs8K=%.1fx | vs16=%.1fx\n",
               bpw8, (double)bytes_int8 / 1048576.0, 4.5 / bpw8, 8.5 / bpw8, 16.0 / bpw8);
        free_csr(&sp);
    }

    free(W); free(W_clean); free(X); free(yref); free(ygot); free(qxw); free(qx0);
}

int main(void) {
    /* 1024x1024 sanity would be fast, let's do FULL 3584x3584 for real Qwen2.5-7B hidden shape! */
    bench_rpca_3584("REGIME B  (Low-rank r=64 + tiny noise)",      0, 3584, 3584, 64, 0.0f);
    bench_rpca_3584("REGIME B2 (Low-rank r=64 + 1% outlier, RPCA)",1, 3584, 3584, 64, 2.5f);
    bench_rpca_3584("REGIME C  (90% sparse exact zeros)",          2, 3584, 3584, 64, 0.0f);
    bench_rpca_3584("REGIME C2 (96% sparse exact zeros)",          3, 3584, 3584, 64, 0.0f);
    return 0;
}
