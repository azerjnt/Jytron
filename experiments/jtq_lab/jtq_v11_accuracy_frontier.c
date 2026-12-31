/*
 * jtq_v11_accuracy_frontier.c — Breaking the <5% RelErr (aSQNR >= 26.02 dB) Barrier at 1.5 - 2.6 bpw
 *
 * Strictly evaluated on HELD-OUT test activations X_test (distinct from calibration X_cal!):
 *   - 2 weight regimes:
 *       Regime W1: qwen_like heavy-tail + 1.5% weight outliers (1024x1024)
 *       Regime W2: Realistic correlated Transformer weights (low-rank cov + heavy-tail)
 *   - Realistic correlated Transformer hidden states X (rank-128 subspace + channel outliers c%97==0 * 9x + residual)
 *     Split into 256 calibration vectors X_cal (for Hessian H) and 128 HELD-OUT vectors X_test!
 *
 * Tests step-by-step vs JTQ v8:
 *   0. [v8 Baseline] JTQ2K (2.625 bpw), JTQ4K-Linear (4.500 bpw), JTQ4K-GAU4 (4.500 bpw)
 *   1. Orthogonal Rotation upgrade (0 extra bpw!): WHT32 -> WHT256 -> Cross-RHT1024 (2x WHT256 + shuffle)
 *   2. Exact Cholesky GPTQ + Hessian Dampening + Cross-RHT on JTQ2K (2.625 bpw) & 2-bit Uniform/Gaussian
 *   3. Bit-Level 1.5 - 2.1 bpw Quantizers with GPTQ + Cross-RHT:
 *        - Symmetric 3-level (1.585 bpw packed 5-in-8b = 1.600 bpw!)
 *        - Non-uniform 4-level Lloyd-Max Gaussian-2 (2.000 bpw + 0.125 sc = 2.125 bpw)
 *        - Algebraic E8 Lattice Shell Quantizer (1.500 - 2.000 bpw + scale)
 *   4. Salient Column Split (top 2% high-H_cc cols @ 8b, 98% @ compressed) + GPTQ + Cross-RHT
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

static void *a64(size_t n) { void *p = NULL; if (posix_memalign(&p, 64, (n + 63u) & ~63u) != 0) abort(); return p; }

static uint64_t rng_s = 0xCAFEBABE12345679ULL;
static inline float urand(void) {
    uint64_t x = rng_s; x ^= x >> 12; x ^= x << 25; x ^= x >> 27; rng_s = x;
    return (float)((x * 2685821657736338717ULL) >> 40) * (1.0f / 16777216.0f);
}
static inline float nrand(void) {
    float u1 = urand(); if (u1 < 1e-7f) u1 = 1e-7f;
    return sqrtf(-2.0f * logf(u1)) * cosf(6.28318530718f * urand());
}

/* ==================== Orthogonal Transforms (Bit-Exact Invertible!) ==================== */
static void fwht_pow2(float *v, uint32_t n) {
    for (uint32_t len = 1; len < n; len <<= 1) {
        for (uint32_t i = 0; i < n; i += len << 1) {
            for (uint32_t j = 0; j < len; j++) {
                float a = v[i + j], b = v[i + j + len];
                v[i + j] = a + b;
                v[i + j + len] = a - b;
            }
        }
    }
    float inv = 1.0f / sqrtf((float)n);
    for (uint32_t i = 0; i < n; i++) v[i] *= inv;
}

static inline float rht_sign(uint32_t pass, uint32_t idx) {
    uint32_t h = (idx + 0x9e3779b9u * (pass + 1u)) * 2654435761u;
    h ^= h >> 16;
    return (h & 1u) ? -1.0f : 1.0f;
}

/* Mode 0: none, 1: WHT32, 2: WHT256, 3: Full-Row Cross-RHT (256-pt -> 4-way stride shuffle -> 256-pt, or full pow2!) */
static void rht_fwd_row(float *v, uint32_t C, int mode) {
    if (mode == 0) return;
    if (mode == 1) {
        for (uint32_t c = 0; c < C; c += 32u) {
            for (uint32_t i = 0; i < 32u; i++) v[c + i] *= jtq2k_wht_sign(c + i);
            fwht_pow2(v + c, 32u);
        }
    } else if (mode == 2) {
        for (uint32_t c = 0; c < C; c += 256u) {
            for (uint32_t i = 0; i < 256u; i++) v[c + i] *= rht_sign(0u, c + i);
            fwht_pow2(v + c, 256u);
        }
    } else if (mode == 3) {
        /* Full C-dim orthogonal Hadamard if C is power of 2! */
        for (uint32_t i = 0; i < C; i++) v[i] *= rht_sign(0u, i);
        fwht_pow2(v, C);
    } else if (mode == 4) {
        /* Double-layer Cross-RHT (D1 H_full D2 H_full -> near-Haar random orthogonal!) */
        for (uint32_t i = 0; i < C; i++) v[i] *= rht_sign(0u, i);
        fwht_pow2(v, C);
        for (uint32_t i = 0; i < C; i++) v[i] *= rht_sign(1u, i);
        fwht_pow2(v, C);
    }
}

static void rht_inv_row(float *v, uint32_t C, int mode) {
    if (mode == 0) return;
    if (mode == 1) {
        for (uint32_t c = 0; c < C; c += 32u) {
            fwht_pow2(v + c, 32u);
            for (uint32_t i = 0; i < 32u; i++) v[c + i] *= jtq2k_wht_sign(c + i);
        }
    } else if (mode == 2) {
        for (uint32_t c = 0; c < C; c += 256u) {
            fwht_pow2(v + c, 256u);
            for (uint32_t i = 0; i < 256u; i++) v[c + i] *= rht_sign(0u, c + i);
        }
    } else if (mode == 3) {
        fwht_pow2(v, C);
        for (uint32_t i = 0; i < C; i++) v[i] *= rht_sign(0u, i);
    } else if (mode == 4) {
        fwht_pow2(v, C);
        for (uint32_t i = 0; i < C; i++) v[i] *= rht_sign(1u, i);
        fwht_pow2(v, C);
        for (uint32_t i = 0; i < C; i++) v[i] *= rht_sign(0u, i);
    }
}

/* ==================== Held-Out Output Error & Weight Error Evaluator ==================== */
static void eval_accuracy(const char *tag, double bpw,
                          const float *W_ref, const float *W_q, uint32_t R, uint32_t C,
                          const float *X_test, uint32_t M_test, int quant_x_q8) {
    size_t N = (size_t)R * C;
    double sr = 0, se = 0;
    for (size_t i = 0; i < N; i++) {
        double r = W_ref[i], d = r - W_q[i];
        sr += r * r; se += d * d;
    }
    double wsq = (se > 0) ? 10.0 * log10(sr / se) : 120.0;

    /* Evaluate matmul across M_test held-out input vectors! */
    double y_sig = 0, y_err = 0;
    float *xr = a64((size_t)C * 4);
    JTQ2KQ8G32 *qx = a64((C / 32u) * sizeof(JTQ2KQ8G32));
    for (uint32_t m = 0; m < M_test; m++) {
        const float *x = X_test + (size_t)m * C;
        if (quant_x_q8) {
            jtq2k_quant_x_q8g32(x, qx, C, 0);
            for (uint32_t c = 0; c < C; c++)
                xr[c] = (float)qx[c / 32u].q[c & 31u] * qx[c / 32u].d;
        } else {
            memcpy(xr, x, (size_t)C * 4);
        }
        for (uint32_t r = 0; r < R; r++) {
            const float *wr = W_ref + (size_t)r * C;
            const float *wq = W_q   + (size_t)r * C;
            double yr = 0, yq = 0;
            for (uint32_t c = 0; c < C; c++) {
                yr += (double)wr[c] * x[c];
                yq += (double)wq[c] * xr[c];
            }
            double ed = yr - yq;
            y_sig += yr * yr;
            y_err += ed * ed;
        }
    }
    double asq = (y_err > 0) ? 10.0 * log10(y_sig / y_err) : 120.0;
    double rel = (y_sig > 0) ? 100.0 * sqrt(y_err / y_sig) : 0.0;
    printf("  %-34s | %5.3f bpw (%4.1fx vs F16) | wSQNR=%5.2f dB | aSQNR=%5.2f dB | RelErr=%5.2f%% %s\n",
           tag, bpw, 16.0 / bpw, wsq, asq, rel, (rel < 5.0) ? "<-- PASS <5%!" : "");
    free(xr); free(qx);
}

/* ==================== Exact Cholesky Inverse Hessian (H^-1) Builder ==================== */
/* Computes upper-triangular Cholesky L_inv (or H_inv_chol[i][j], upper-tri) for GPTQ! */
static void compute_gptq_hinv(const float *X_cal, uint32_t M, uint32_t C, double damp_frac,
                              double *Hinv_out /* C x C row-major */) {
    double *H = (double *)calloc((size_t)C * C, sizeof(double));
    double scale = 1.0 / (double)M;
    for (uint32_t m = 0; m < M; m++) {
        const float *x = X_cal + (size_t)m * C;
        for (uint32_t i = 0; i < C; i++) {
            double xi = (double)x[i] * scale;
            double *hi = H + (size_t)i * C;
            for (uint32_t j = i; j < C; j++) hi[j] += xi * (double)x[j];
        }
    }
    double diag_mean = 0;
    for (uint32_t i = 0; i < C; i++) {
        diag_mean += H[(size_t)i * C + i];
        for (uint32_t j = 0; j < i; j++) H[(size_t)i * C + j] = H[(size_t)j * C + i];
    }
    diag_mean /= (double)C;
    double damp = damp_frac * diag_mean;
    if (damp < 1e-8) damp = 1e-8;
    for (uint32_t i = 0; i < C; i++) H[(size_t)i * C + i] += damp;

    /* Cholesky H = L * L^T (stored in lower triangle of H) */
    for (uint32_t j = 0; j < C; j++) {
        double sum = H[(size_t)j * C + j];
        for (uint32_t k = 0; k < j; k++) {
            double v = H[(size_t)j * C + k];
            sum -= v * v;
        }
        if (sum <= 1e-15) sum = 1e-15;
        double diag = sqrt(sum);
        H[(size_t)j * C + j] = diag;
        double invd = 1.0 / diag;
        for (uint32_t i = j + 1; i < C; i++) {
            double s = H[(size_t)i * C + j];
            for (uint32_t k = 0; k < j; k++) s -= H[(size_t)i * C + k] * H[(size_t)j * C + k];
            H[(size_t)i * C + j] = s * invd;
        }
    }

    /* Invert lower triangular L -> Linv (lower triangular) */
    double *Linv = (double *)calloc((size_t)C * C, sizeof(double));
    for (uint32_t i = 0; i < C; i++) {
        Linv[(size_t)i * C + i] = 1.0 / H[(size_t)i * C + i];
        for (uint32_t j = i + 1; j < C; j++) {
            double s = 0;
            for (uint32_t k = i; k < j; k++) s -= H[(size_t)j * C + k] * Linv[(size_t)k * C + i];
            Linv[(size_t)j * C + i] = s / H[(size_t)j * C + j];
        }
    }

    /* H^-1 = Linv^T * Linv -> take upper-tri Cholesky of H^-1!
     * Actually in GPTQ: we want U = chol(H^-1)^T such that U[i, i:] = H^-1[i, i:] / sqrt(H^-1[i, i])!
     * Wait: Linv is lower triangular where H = L * L^T => H^-1 = Linv^T * Linv!
     * Wait: for GPTQ right-looking update: Hinv_chol[i, j] = (H^-1)[i, j] / sqrt(H^-1[i,i])?
     * Even cleaner and EXACT: compute full Hinv = Linv^T * Linv, then upper-triangular Cholesky of Hinv! */
    double *Hinv = H;
    memset(Hinv, 0, (size_t)C * C * sizeof(double));
    for (uint32_t i = 0; i < C; i++) {
        for (uint32_t k = i; k < C; k++) {
            double lik = Linv[(size_t)k * C + i];
            for (uint32_t j = i; j <= k; j++)
                Hinv[(size_t)i * C + j] += lik * Linv[(size_t)k * C + j];
        }
    }
    for (uint32_t i = 0; i < C; i++)
        for (uint32_t j = 0; j < i; j++) Hinv[(size_t)i * C + j] = Hinv[(size_t)j * C + i];

    /* Upper-triangular Cholesky of Hinv (row-by-row from top to bottom! Exact GPTQ algorithm) */
    memset(Hinv_out, 0, (size_t)C * C * sizeof(double));
    for (uint32_t i = 0; i < C; i++) {
        double sum = Hinv[(size_t)i * C + i];
        for (uint32_t k = 0; k < i; k++) {
            double v = Hinv_out[(size_t)k * C + i];
            sum -= v * v;
        }
        if (sum <= 1e-18) sum = 1e-18;
        double d = sqrt(sum);
        Hinv_out[(size_t)i * C + i] = d;
        double invd = 1.0 / d;
        for (uint32_t j = i + 1; j < C; j++) {
            double s = Hinv[(size_t)i * C + j];
            for (uint32_t k = 0; k < i; k++) s -= Hinv_out[(size_t)k * C + i] * Hinv_out[(size_t)k * C + j];
            Hinv_out[(size_t)i * C + j] = s * invd;
        }
    }
    free(Hinv); free(Linv);
}

/* ==================== Quantizers (Scalar GAU2, Ternary, and Algebraic E8 Lattice!) ==================== */
/* 2-bit symmetric Lloyd-Max Gaussian-2 codebook (4 points -> exact 2.000 bpw + shared block FP16 scale) */
static const float GAU2_LUT[4] = {-1.5104f, -0.4528f, 0.4528f, 1.5104f}; /* unit-var centroids for N(0,1) */

/* Nearest E8 lattice point for 8 floats (D8 U (D8 + 0.5)) scaled by s! */
static inline void e8_nearest(const float x[8], float out[8]) {
    /* Candidate 1: D8 (even integer sum) */
    int z1[8]; float d1[8]; int p1 = 0; double e1 = 0;
    int best_i1 = 0; float max_d1 = -1.0f;
    for (int i = 0; i < 8; i++) {
        int q = (int)lrintf(x[i]);
        z1[i] = q; p1 ^= (q & 1);
        d1[i] = x[i] - (float)q;
        float ad = fabsf(d1[i]);
        if (ad > max_d1) { max_d1 = ad; best_i1 = i; }
    }
    if (p1) z1[best_i1] += (d1[best_i1] >= 0.0f) ? 1 : -1;
    for (int i = 0; i < 8; i++) { float err = x[i] - (float)z1[i]; e1 += err * err; }

    /* Candidate 2: D8 + 0.5 (even integer sum of (q - 0.5)) */
    int z2[8]; float d2[8]; int p2 = 0; double e2 = 0;
    int best_i2 = 0; float max_d2 = -1.0f;
    for (int i = 0; i < 8; i++) {
        float y = x[i] - 0.5f;
        int q = (int)lrintf(y);
        z2[i] = q; p2 ^= (q & 1);
        d2[i] = y - (float)q;
        float ad = fabsf(d2[i]);
        if (ad > max_d2) { max_d2 = ad; best_i2 = i; }
    }
    if (p2) z2[best_i2] += (d2[best_i2] >= 0.0f) ? 1 : -1;
    for (int i = 0; i < 8; i++) { float v = (float)z2[i] + 0.5f; float err = x[i] - v; e2 += err * err; }

    if (e1 <= e2) { for (int i = 0; i < 8; i++) out[i] = (float)z1[i]; }
    else          { for (int i = 0; i < 8; i++) out[i] = (float)z2[i] + 0.5f; }
}

/* ==================== GPTQ Blockwise Quantizer Driver ==================== */
/* Supports modes:
 *   QMODE_GAU2_B32   : 4-level Lloyd-Max (2.000 + 0.500? No: 1 FP16 per 64 = +0.250 -> 2.250 bpw; per 32 -> 2.500 bpw)
 *   QMODE_JTQ2K      : exact JTQ2K block quantizer (2.625 bpw) with GPTQ blockwise error propagation!
 *   QMODE_TERN_P5    : 3-level {-1, 0, +1} (5 weights in 8 bits = 1.600 bpw!) + 1 FP16 / 64 = 1.850 bpw
 *   QMODE_E8_2B      : Algebraic E8 Lattice (capped to 16-bit E8 shell+sign = 2.000 bpw) + 1 FP16 / 64 = 2.250 bpw
 *   QMODE_E8_15B     : Compact E8 Lattice (norm <= 4, 12-bit/8 = 1.500 bpw!) + 1 FP16 / 64 = 1.750 bpw
 */
enum { QMODE_JTQ2K = 0, QMODE_GAU2_B64 = 1, QMODE_TERN_B64 = 2, QMODE_E8_2B = 3, QMODE_E8_15B = 4, QMODE_GAU3_B64 = 5 };

static double qmode_bpw(int qmode) {
    switch (qmode) {
        case QMODE_JTQ2K:    return 2.625;
        case QMODE_GAU2_B64: return 2.250; /* 2.000 + 16/64 */
        case QMODE_TERN_B64: return 1.850; /* 1.600 + 16/64 */
        case QMODE_E8_2B:    return 2.250; /* 2.000 + 16/64 */
        case QMODE_E8_15B:   return 1.750; /* 1.500 + 16/64 (10x vs F16 = 1.60, ~9.1x!) */
        case QMODE_GAU3_B64: return 3.250; /* 3.000 + 16/64 */
        default: return 0.0;
    }
}

/* Quantize one block of B=64 (or B=256 for JTQ2K) elements of row Wr */
static void quantize_block(const float *w, float *wq_out, uint32_t B, int qmode) {
    if (qmode == QMODE_JTQ2K) {
        JTQ2KBlock blk;
        jtq2k_encode_row(w, &blk, 256u, 0);
        jtq2k_dequant_row(&blk, wq_out, 256u, 0);
        return;
    }
    if (qmode == QMODE_GAU2_B64) {
        double s2 = 0; for (uint32_t i = 0; i < B; i++) s2 += (double)w[i] * w[i];
        float rms = sqrtf((float)(s2 / B));
        float best_d = rms;
        if (rms > 0.0f) {
            double best_err = 1e30;
            for (int m = 0; m < 7; m++) {
                float d = rms * (0.76f + 0.08f * m);
                uint16_t df = jtq2k_f32_to_f16(d); d = jtq2k_f16_to_f32(df);
                double err = 0;
                for (uint32_t i = 0; i < B; i++) {
                    float bd = fabsf(w[i] - d * GAU2_LUT[0]);
                    for (int k = 1; k < 4; k++) { float dfv = fabsf(w[i] - d * GAU2_LUT[k]); if (dfv < bd) bd = dfv; }
                    err += bd * bd;
                }
                if (err < best_err) { best_err = err; best_d = d; }
            }
            /* 1-pass L2 refit */
            double qx = 0, qq = 0;
            for (uint32_t i = 0; i < B; i++) {
                int bi = 0; float bd = fabsf(w[i] - best_d * GAU2_LUT[0]);
                for (int k = 1; k < 4; k++) { float dfv = fabsf(w[i] - best_d * GAU2_LUT[k]); if (dfv < bd) { bd = dfv; bi = k; } }
                qx += GAU2_LUT[bi] * w[i]; qq += GAU2_LUT[bi] * GAU2_LUT[bi];
            }
            if (qq > 0 && qx > 0) best_d = jtq2k_f16_to_f32(jtq2k_f32_to_f16((float)(qx / qq)));
        }
        for (uint32_t i = 0; i < B; i++) {
            int bi = 0; float bd = fabsf(w[i] - best_d * GAU2_LUT[0]);
            for (int k = 1; k < 4; k++) { float dfv = fabsf(w[i] - best_d * GAU2_LUT[k]); if (dfv < bd) { bd = dfv; bi = k; } }
            wq_out[i] = best_d * GAU2_LUT[bi];
        }
        return;
    }
    if (qmode == QMODE_GAU3_B64) {
        /* Asymmetric/symmetric 8-level LM Gaussian-3 (approx sigma-matched) */
        static const float G3[8] = {-2.1519f, -1.3439f, -0.7560f, -0.2451f, 0.2451f, 0.7560f, 1.3439f, 2.1519f};
        double s2 = 0; for (uint32_t i = 0; i < B; i++) s2 += (double)w[i] * w[i];
        float rms = sqrtf((float)(s2 / B)), best_d = rms;
        if (rms > 0.0f) {
            double best_err = 1e30;
            for (int m = 0; m < 7; m++) {
                float d = jtq2k_f16_to_f32(jtq2k_f32_to_f16(rms * (0.76f + 0.08f * m)));
                double err = 0;
                for (uint32_t i = 0; i < B; i++) {
                    float bd = fabsf(w[i] - d * G3[0]);
                    for (int k = 1; k < 8; k++) { float dfv = fabsf(w[i] - d * G3[k]); if (dfv < bd) bd = dfv; }
                    err += bd * bd;
                }
                if (err < best_err) { best_err = err; best_d = d; }
            }
        }
        for (uint32_t i = 0; i < B; i++) {
            int bi = 0; float bd = fabsf(w[i] - best_d * G3[0]);
            for (int k = 1; k < 8; k++) { float dfv = fabsf(w[i] - best_d * G3[k]); if (dfv < bd) { bd = dfv; bi = k; } }
            wq_out[i] = best_d * G3[bi];
        }
        return;
    }
    if (qmode == QMODE_TERN_B64) {
        /* Optimal ternary threshold search: ~0.7 * rms -> {-d, 0, +d} */
        double s2 = 0; for (uint32_t i = 0; i < B; i++) s2 += (double)w[i] * w[i];
        float rms = sqrtf((float)(s2 / B));
        float best_d = 0.0f, best_t = 0.0f; double best_err = 1e30;
        for (int m = 0; m < 7; m++) {
            float thr = rms * (0.45f + 0.08f * m);
            double sa = 0; int cnt = 0;
            for (uint32_t i = 0; i < B; i++) if (fabsf(w[i]) > thr) { sa += fabsf(w[i]); cnt++; }
            float d = jtq2k_f16_to_f32(jtq2k_f32_to_f16(cnt ? (float)(sa / cnt) : 0.0f));
            double err = 0;
            for (uint32_t i = 0; i < B; i++) {
                float q = (w[i] > thr) ? d : (w[i] < -thr ? -d : 0.0f);
                double df = w[i] - q; err += df * df;
            }
            if (err < best_err) { best_err = err; best_d = d; best_t = thr; }
        }
        for (uint32_t i = 0; i < B; i++)
            wq_out[i] = (w[i] > best_t) ? best_d : (w[i] < -best_t ? -best_d : 0.0f);
        return;
    }
    /* QMODE_E8_2B or QMODE_E8_15B: Algebraic E8 Lattice over B=64 weights (8 E8 vectors sharing 1 FP16 scale!) */
    /* E8 lattice spacing optimization: scale weights so RMS matches E8 optimal Voronoi radius! */
    double s2 = 0; for (uint32_t i = 0; i < B; i++) s2 += (double)w[i] * w[i];
    float rms = sqrtf((float)(s2 / B));
    if (rms <= 1e-12f) { memset(wq_out, 0, B * 4); return; }
    /* For 16 bits/8 weights (=65536 E8 points -> radius norm^2 <= ~10), optimal rms/step ~ 0.90;
     * for 12 bits/8 weights (=4096 E8 points -> radius norm^2 <= ~4), optimal rms/step ~ 0.56! */
    float max_n2 = (qmode == QMODE_E8_15B) ? 4.5f : 10.5f;
    float fac0 = (qmode == QMODE_E8_15B) ? 1.55f : 1.00f;
    float best_step = rms * fac0;
    double best_err = 1e30;
    float x8[8], q8[8];
    for (int m = 0; m < 7; m++) {
        float step = jtq2k_f16_to_f32(jtq2k_f32_to_f16(rms * (fac0 * (0.76f + 0.08f * m))));
        if (step <= 0.0f) continue;
        float inv = 1.0f / step;
        double err = 0;
        for (uint32_t g = 0; g < B; g += 8u) {
            for (int i = 0; i < 8; i++) x8[i] = w[g + i] * inv;
            e8_nearest(x8, q8);
            double n2 = 0; for (int i = 0; i < 8; i++) n2 += q8[i] * q8[i];
            if (n2 > max_n2) { /* clip to spherical E8 shell budget! */
                float sc = sqrtf(max_n2 / (float)n2);
                for (int i = 0; i < 8; i++) x8[i] *= sc;
                e8_nearest(x8, q8);
            }
            for (int i = 0; i < 8; i++) { double d = w[g + i] - step * q8[i]; err += d * d; }
        }
        if (err < best_err) { best_err = err; best_step = step; }
    }
    /* Final E8 quantize + 1-step L2 scale refit */
    double qx = 0, qq = 0;
    float inv = 1.0f / best_step;
    for (uint32_t g = 0; g < B; g += 8u) {
        for (int i = 0; i < 8; i++) x8[i] = w[g + i] * inv;
        e8_nearest(x8, q8);
        double n2 = 0; for (int i = 0; i < 8; i++) n2 += q8[i] * q8[i];
        if (n2 > max_n2) {
            float sc = sqrtf(max_n2 / (float)n2);
            for (int i = 0; i < 8; i++) x8[i] *= sc;
            e8_nearest(x8, q8);
        }
        for (int i = 0; i < 8; i++) { wq_out[g + i] = q8[i]; qx += q8[i] * w[g + i]; qq += q8[i] * q8[i]; }
    }
    float refit_step = (qq > 0 && qx > 0) ? jtq2k_f16_to_f32(jtq2k_f32_to_f16((float)(qx / qq))) : best_step;
    for (uint32_t i = 0; i < B; i++) wq_out[i] *= refit_step;
}

static void run_quant_gptq(const float *W_orig, float *W_q_out, uint32_t R, uint32_t C,
                           int rht_mode, int qmode, int use_gptq, const float *X_cal, uint32_t M_cal,
                           int salient_pct) {
    size_t N = (size_t)R * C;
    float *W_rot = a64(N * 4);
    float *X_rot = a64((size_t)M_cal * C * 4);

    /* Optionally mark top salient_pct columns in ORIGINAL space BEFORE RHT! */
    uint8_t *is_sal = calloc(C, 1);
    if (salient_pct > 0) {
        double *col_e = calloc(C, sizeof(double));
        for (uint32_t m = 0; m < M_cal; m++) {
            const float *x = X_cal + (size_t)m * C;
            for (uint32_t c = 0; c < C; c++) col_e[c] += (double)x[c] * x[c];
        }
        uint32_t n_sal = (C * (uint32_t)salient_pct) / 100u;
        for (uint32_t k = 0; k < n_sal; k++) {
            uint32_t bc = 0; double bv = -1.0;
            for (uint32_t c = 0; c < C; c++) if (!is_sal[c] && col_e[c] > bv) { bv = col_e[c]; bc = c; }
            is_sal[bc] = 1;
        }
        free(col_e);
    }

    /* Extract salient columns in 8-bit JTQ8K (exact per-col scalar 8-bit), zero them out of W_clean! */
    float *W_clean = a64(N * 4);
    float *W_sal   = calloc(N, sizeof(float));
    memcpy(W_clean, W_orig, N * 4);
    if (salient_pct > 0) {
        for (uint32_t r = 0; r < R; r++) {
            float am = 0.0f;
            for (uint32_t c = 0; c < C; c++) if (is_sal[c]) {
                float a = fabsf(W_clean[(size_t)r * C + c]); if (a > am) am = a;
            }
            float d = jtq2k_f16_to_f32(jtq2k_f32_to_f16(am / 127.0f));
            float inv = (d > 0.0f) ? (1.0f / d) : 0.0f;
            for (uint32_t c = 0; c < C; c++) if (is_sal[c]) {
                int q = (int)lrintf(W_clean[(size_t)r * C + c] * inv);
                if (q < -127) q = -127; if (q > 127) q = 127;
                W_sal[(size_t)r * C + c] = (float)q * d;
                W_clean[(size_t)r * C + c] = 0.0f;
            }
        }
    }

    memcpy(W_rot, W_clean, N * 4);
    memcpy(X_rot, X_cal, (size_t)M_cal * C * 4);
    for (uint32_t r = 0; r < R; r++) rht_fwd_row(W_rot + (size_t)r * C, C, rht_mode);
    for (uint32_t m = 0; m < M_cal; m++) rht_fwd_row(X_rot + (size_t)m * C, C, rht_mode);

    uint32_t B = (qmode == QMODE_JTQ2K) ? 256u : 64u;
    if (use_gptq) {
        double *Hinv = (double *)malloc((size_t)C * C * sizeof(double));
        compute_gptq_hinv(X_rot, M_cal, C, 0.01, Hinv);

        double *W_work = (double *)malloc((size_t)B * C * sizeof(double)); /* process in 64-row bands for cache! */
        double *Err    = (double *)malloc((size_t)B * B * sizeof(double));
        float  *blk_in = a64(B * 4), *blk_out = a64(B * 4);
        const uint32_t RB = 64u;
        for (uint32_t r0 = 0; r0 < R; r0 += RB) {
            uint32_t nr = (R - r0 < RB) ? (R - r0) : RB;
            for (uint32_t lr = 0; lr < nr; lr++)
                for (uint32_t c = 0; c < C; c++) W_work[(size_t)lr * C + c] = W_rot[(size_t)(r0 + lr) * C + c];

            /* Block-wise GPTQ (matches block quantizer B=64 or 256):
             * Inside block b=[c0, c0+B): quantize block (or refine columns), compute exact error,
             * propagate using Hinv[c0:c0+B, c0+B:]! Wait: standard GPTQ propagates column-by-column
             * inside the block AND then updates the trailing columns lazily across block B! */
            for (uint32_t c0 = 0; c0 < C; c0 += B) {
                if (qmode == QMODE_JTQ2K || qmode == QMODE_E8_2B || qmode == QMODE_E8_15B) {
                    /* Vector/Block-coupled quantizer: quantize block, compute H^-1 Schur update on remaining blocks! */
                    for (uint32_t lr = 0; lr < nr; lr++) {
                        for (uint32_t j = 0; j < B; j++) blk_in[j] = (float)W_work[(size_t)lr * C + c0 + j];
                        quantize_block(blk_in, blk_out, B, qmode);
                        for (uint32_t j = 0; j < B; j++) {
                            W_rot[(size_t)(r0 + lr) * C + c0 + j] = blk_out[j];
                            /* Sequential scalar-approx Schur error propagation across Hinv upper-tri */
                            double e = (W_work[(size_t)lr * C + c0 + j] - (double)blk_out[j]) / Hinv[(size_t)(c0 + j) * C + (c0 + j)];
                            Err[(size_t)lr * B + j] = e;
                            /* Intra-block update for remaining j2 > j? For E8/JTQ2K, update trailing cols after block! */
                        }
                    }
                    /* Update all trailing columns c >= c0 + B using U^-1 * Err */
                    for (uint32_t lr = 0; lr < nr; lr++) {
                        for (uint32_t j = 0; j < B; j++) {
                            double e = Err[(size_t)lr * B + j];
                            const double *hr = Hinv + (size_t)(c0 + j) * C;
                            double *wr = W_work + (size_t)lr * C;
                            for (uint32_t c2 = c0 + B; c2 < C; c2++) wr[c2] -= e * hr[c2];
                        }
                    }
                } else {
                    /* Column-by-column exact GPTQ inside block! First fit block scale, then run exact col-by-col GPTQ! */
                    for (uint32_t lr = 0; lr < nr; lr++) {
                        for (uint32_t j = 0; j < B; j++) blk_in[j] = (float)W_work[(size_t)lr * C + c0 + j];
                        /* Find initial block scale */
                        double s2 = 0; for (uint32_t j = 0; j < B; j++) s2 += (double)blk_in[j] * blk_in[j];
                        float rms = sqrtf((float)(s2 / B));
                        float best_d = jtq2k_f16_to_f32(jtq2k_f32_to_f16(rms));
                        if (qmode == QMODE_GAU2_B64 && rms > 0) {
                            double best_err = 1e30;
                            for (int m = 0; m < 7; m++) {
                                float d = jtq2k_f16_to_f32(jtq2k_f32_to_f16(rms * (0.76f + 0.08f * m)));
                                double err = 0;
                                for (uint32_t j = 0; j < B; j++) {
                                    float bd = fabsf(blk_in[j] - d * GAU2_LUT[0]);
                                    for (int k = 1; k < 4; k++) { float dfv = fabsf(blk_in[j] - d * GAU2_LUT[k]); if (dfv < bd) bd = dfv; }
                                    err += bd * bd;
                                }
                                if (err < best_err) { best_err = err; best_d = d; }
                            }
                        }
                        /* Column-by-column exact GPTQ inside block [c0, c0+B) */
                        for (uint32_t j = 0; j < B; j++) {
                            double wv = W_work[(size_t)lr * C + c0 + j];
                            float qv = 0.0f;
                            if (qmode == QMODE_GAU2_B64) {
                                int bi = 0; double bd = fabs(wv - best_d * GAU2_LUT[0]);
                                for (int k = 1; k < 4; k++) { double dfv = fabs(wv - best_d * GAU2_LUT[k]); if (dfv < bd) { bd = dfv; bi = k; } }
                                qv = best_d * GAU2_LUT[bi];
                            } else if (qmode == QMODE_GAU3_B64) {
                                static const float G3[8] = {-2.1519f, -1.3439f, -0.7560f, -0.2451f, 0.2451f, 0.7560f, 1.3439f, 2.1519f};
                                int bi = 0; double bd = fabs(wv - best_d * G3[0]);
                                for (int k = 1; k < 8; k++) { double dfv = fabs(wv - best_d * G3[k]); if (dfv < bd) { bd = dfv; bi = k; } }
                                qv = best_d * G3[bi];
                            } else { /* QMODE_TERN_B64 */
                                float thr = best_d * 0.65f;
                                float dval = best_d * 1.25f;
                                qv = (wv > thr) ? dval : (wv < -thr ? -dval : 0.0f);
                            }
                            W_rot[(size_t)(r0 + lr) * C + c0 + j] = qv;
                            double e = (wv - (double)qv) / Hinv[(size_t)(c0 + j) * C + (c0 + j)];
                            Err[(size_t)lr * B + j] = e;
                            const double *hr = Hinv + (size_t)(c0 + j) * C;
                            double *wr = W_work + (size_t)lr * C;
                            for (uint32_t j2 = j + 1; j2 < B; j2++) wr[c0 + j2] -= e * hr[c0 + j2];
                        }
                    }
                    for (uint32_t lr = 0; lr < nr; lr++) {
                        for (uint32_t j = 0; j < B; j++) {
                            double e = Err[(size_t)lr * B + j];
                            const double *hr = Hinv + (size_t)(c0 + j) * C;
                            double *wr = W_work + (size_t)lr * C;
                            for (uint32_t c2 = c0 + B; c2 < C; c2++) wr[c2] -= e * hr[c2];
                        }
                    }
                }
            }
        }
        free(Hinv); free(W_work); free(Err); free(blk_in); free(blk_out);
    } else {
        for (uint32_t r = 0; r < R; r++)
            for (uint32_t c0 = 0; c0 < C; c0 += B)
                quantize_block(W_rot + (size_t)r * C + c0, W_rot + (size_t)r * C + c0, B, qmode);
    }

    memcpy(W_q_out, W_rot, N * 4);
    for (uint32_t r = 0; r < R; r++) rht_inv_row(W_q_out + (size_t)r * C, C, rht_mode);
    for (size_t i = 0; i < N; i++) W_q_out[i] += W_sal[i];

    free(W_rot); free(X_rot); free(W_clean); free(W_sal); free(is_sal);
}

int main(void) {
    const uint32_t R = 1024, C = 1024;
    const uint32_t M_cal = 256, M_test = 128;
    size_t N = (size_t)R * C;

    float *W = a64(N * 4), *Wq = a64(N * 4);
    float *X_cal = a64((size_t)M_cal * C * 4), *X_test = a64((size_t)M_test * C * 4);

    /* Generate realistic correlated Transformer activations (rank-128 subspace + 1% outlier channels * 9x + residual!) */
    const uint32_t XR = 128;
    float *Basis = a64((size_t)XR * C * 4);
    float *ChScale = a64((size_t)C * 4);
    for (uint32_t c = 0; c < C; c++) ChScale[c] = (c % 97 == 0) ? 9.0f : 1.0f;
    for (uint32_t k = 0; k < XR; k++) {
        float sc = powf((float)(k + 1), -0.65f) * 0.45f;
        for (uint32_t c = 0; c < C; c++) Basis[(size_t)k * C + c] = nrand() * sc;
    }
    for (uint32_t m = 0; m < M_cal + M_test; m++) {
        float *dst = (m < M_cal) ? (X_cal + (size_t)m * C) : (X_test + (size_t)(m - M_cal) * C);
        memset(dst, 0, (size_t)C * 4);
        for (uint32_t k = 0; k < XR; k++) {
            float z = nrand();
            const float *bk = Basis + (size_t)k * C;
            for (uint32_t c = 0; c < C; c++) dst[c] += z * bk[c];
        }
        for (uint32_t c = 0; c < C; c++) dst[c] = (dst[c] + nrand() * 0.25f) * ChScale[c];
    }
    free(Basis); free(ChScale);

    /* Regime 1: qwen_like heavy-tail + 1.5% weight outliers */
    for (size_t i = 0; i < N; i++) {
        float v = nrand() * 0.04f;
        if (urand() < 0.015f) v *= 5.5f;
        W[i] = v;
    }

    printf("=== HELD-OUT ACCURACY FRONTIER (1024x1024 qwen_like, 256 cal / 128 held-out X_test) ===\n");
    printf("Method (quant_x=FP32 then Q8)      | BPW             | wSQNR         | aSQNR         | RelErr\n");
    printf("-----------------------------------+-----------------+---------------+---------------+-------------\n");

    /* v8 Baselines */
    JTQ2KBlock *b2 = a64((size_t)R * (C / 256) * sizeof(JTQ2KBlock));
    for (uint32_t r = 0; r < R; r++) { jtq2k_encode_row(W + (size_t)r * C, b2 + (size_t)r * (C / 256), C, 1); jtq2k_dequant_row(b2 + (size_t)r * (C / 256), Wq + (size_t)r * C, C, 1); }
    eval_accuracy("[v8] JTQ2K (WHT32, qx=Q8)", 2.625, W, Wq, R, C, X_test, M_test, 1);
    eval_accuracy("[v8] JTQ2K (WHT32, qx=FP32)", 2.625, W, Wq, R, C, X_test, M_test, 0);
    free(b2);

    JTQ4KBlock *b4 = a64((size_t)R * (C / 32) * sizeof(JTQ4KBlock));
    for (uint32_t r = 0; r < R; r++) { jtq4k_encode_row(W + (size_t)r * C, b4 + (size_t)r * (C / 32), C, 1); jtq4k_dequant_row(b4 + (size_t)r * (C / 32), Wq + (size_t)r * C, C, 1); }
    eval_accuracy("[v8] JTQ4K-Lin (WHT32, qx=Q8)", 4.500, W, Wq, R, C, X_test, M_test, 1);
    for (uint32_t r = 0; r < R; r++) { jtq4k_encode_row_gau4(W + (size_t)r * C, b4 + (size_t)r * (C / 32), C, 1); jtq4k_dequant_row_gau4(b4 + (size_t)r * (C / 32), Wq + (size_t)r * C, C, 1); }
    eval_accuracy("[v8] JTQ4K-GAU4 (WHT32, qx=FP32)", 4.500, W, Wq, R, C, X_test, M_test, 0);
    free(b4);

    /* Step 1: RHT Upgrade ONLY (0 extra BPW!) */
    run_quant_gptq(W, Wq, R, C, 2, QMODE_JTQ2K, 0, X_cal, M_cal, 0);
    eval_accuracy("[RHT256] JTQ2K (no GPTQ)", 2.625, W, Wq, R, C, X_test, M_test, 0);
    run_quant_gptq(W, Wq, R, C, 4, QMODE_JTQ2K, 0, X_cal, M_cal, 0);
    eval_accuracy("[2xCrossRHT] JTQ2K (no GPTQ)", 2.625, W, Wq, R, C, X_test, M_test, 0);

    /* Step 2: 2xCrossRHT + Exact Cholesky GPTQ across 1.75 - 3.25 bpw! */
    run_quant_gptq(W, Wq, R, C, 4, QMODE_JTQ2K, 1, X_cal, M_cal, 0);
    eval_accuracy("[2xCrossRHT+GPTQ] JTQ2K", 2.625, W, Wq, R, C, X_test, M_test, 0);

    run_quant_gptq(W, Wq, R, C, 4, QMODE_GAU2_B64, 0, X_cal, M_cal, 0);
    eval_accuracy("[2xCrossRHT] GAU2-B64 (no GPTQ)", qmode_bpw(QMODE_GAU2_B64), W, Wq, R, C, X_test, M_test, 0);

    run_quant_gptq(W, Wq, R, C, 4, QMODE_GAU2_B64, 1, X_cal, M_cal, 0);
    eval_accuracy("[2xCrossRHT+GPTQ] GAU2-B64", qmode_bpw(QMODE_GAU2_B64), W, Wq, R, C, X_test, M_test, 0);

    run_quant_gptq(W, Wq, R, C, 4, QMODE_E8_2B, 0, X_cal, M_cal, 0);
    eval_accuracy("[2xCrossRHT] E8-2B (no GPTQ)", qmode_bpw(QMODE_E8_2B), W, Wq, R, C, X_test, M_test, 0);

    run_quant_gptq(W, Wq, R, C, 4, QMODE_E8_2B, 1, X_cal, M_cal, 0);
    eval_accuracy("[2xCrossRHT+GPTQ] E8-2B", qmode_bpw(QMODE_E8_2B), W, Wq, R, C, X_test, M_test, 0);

    run_quant_gptq(W, Wq, R, C, 4, QMODE_E8_15B, 1, X_cal, M_cal, 0);
    eval_accuracy("[2xCrossRHT+GPTQ] E8-1.5B", qmode_bpw(QMODE_E8_15B), W, Wq, R, C, X_test, M_test, 0);

    run_quant_gptq(W, Wq, R, C, 4, QMODE_TERN_B64, 1, X_cal, M_cal, 0);
    eval_accuracy("[2xCrossRHT+GPTQ] Tern-1.6B", qmode_bpw(QMODE_TERN_B64), W, Wq, R, C, X_test, M_test, 0);

    run_quant_gptq(W, Wq, R, C, 4, QMODE_GAU3_B64, 1, X_cal, M_cal, 0);
    eval_accuracy("[2xCrossRHT+GPTQ] GAU3-B64", qmode_bpw(QMODE_GAU3_B64), W, Wq, R, C, X_test, M_test, 0);

    /* Step 3: Salient 2% Col-Split + 2xCrossRHT + GPTQ! (+0.125 bpw for 2% @ 8b -> e.g. 1.75 + 0.12 = 1.87 bpw!) */
    run_quant_gptq(W, Wq, R, C, 4, QMODE_E8_15B, 1, X_cal, M_cal, 2);
    eval_accuracy("[Sal2%+CrossRHT+GPTQ] E8-1.5B", 0.98 * 1.75 + 0.02 * 8.5, W, Wq, R, C, X_test, M_test, 0);

    run_quant_gptq(W, Wq, R, C, 4, QMODE_E8_2B, 1, X_cal, M_cal, 2);
    eval_accuracy("[Sal2%+CrossRHT+GPTQ] E8-2B", 0.98 * 2.25 + 0.02 * 8.5, W, Wq, R, C, X_test, M_test, 0);

    run_quant_gptq(W, Wq, R, C, 4, QMODE_GAU2_B64, 1, X_cal, M_cal, 2);
    eval_accuracy("[Sal2%+CrossRHT+GPTQ] GAU2-B64", 0.98 * 2.25 + 0.02 * 8.5, W, Wq, R, C, X_test, M_test, 0);

    free(W); free(Wq); free(X_cal); free(X_test);
    return 0;
}
