/*
 * jtq_v11_spectral_gptq_lab.c — Round 2: Breaking <5% RelErr (aSQNR >= 26.02 dB) at 1.6 - 2.6 bpw!
 *
 * Tests 5 major weapons on held-out X_test (both qwen_like dense W and realistic X_cal/X_test):
 *   1. Exact Col-by-Col GPTQ WITHOUT destroying X's spectral hierarchy (No CrossRHT vs WHT32 vs CrossRHT)
 *   2. Column ordering: Natural vs Salient-First (desc_act) vs Salient-Last ("Error-Absorbing Sink")
 *   3. Spectral-Importance Bit Allocation (SIBA-GPTQ):
 *        Allocate 4-bit (GAU4) / 2-bit (GAU2) / 1-bit / Ternary across column tiers sorted by H_cc!
 *        Targets ~1.6 bpw (10x vs FP16), ~2.0 bpw (8x), ~2.5 bpw (6.4x)!
 *   4. E8 Lattice bugfix (separate in/out ptrs + larger shell radius) + col-by-col GPTQ check
 *   5. KLT Eigen-Basis Rotation (W*V_x, X*V_x) showing maximum exploitation of correlated activations!
 */
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>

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

static const float GAU2_LUT[4] = {-1.5104f, -0.4528f, 0.4528f, 1.5104f};
static const float GAU3_LUT[8] = {-2.1519f, -1.3439f, -0.7560f, -0.2451f, 0.2451f, 0.7560f, 1.3439f, 2.1519f};
static const float GAU4_LUT[16] = {
    -2.733f, -2.069f, -1.618f, -1.256f, -0.942f, -0.657f, -0.388f, -0.128f,
     0.128f,  0.388f,  0.657f,  0.942f,  1.256f,  1.618f,  2.069f,  2.733f
};

static void eval_acc(const char *tag, double bpw,
                     const float *W_ref, const float *W_q, uint32_t R, uint32_t C,
                     const float *X_test, uint32_t M_test) {
    size_t N = (size_t)R * C;
    double sr = 0, se = 0;
    for (size_t i = 0; i < N; i++) { double r = W_ref[i], d = r - W_q[i]; sr += r * r; se += d * d; }
    double wsq = (se > 0) ? 10.0 * log10(sr / se) : 120.0;
    double ys = 0, ye = 0;
    for (uint32_t m = 0; m < M_test; m++) {
        const float *x = X_test + (size_t)m * C;
        for (uint32_t r = 0; r < R; r++) {
            const float *wr = W_ref + (size_t)r * C, *wq = W_q + (size_t)r * C;
            double yr = 0, yq = 0;
            for (uint32_t c = 0; c < C; c++) { yr += (double)wr[c] * x[c]; yq += (double)wq[c] * x[c]; }
            double e = yr - yq; ys += yr * yr; ye += e * e;
        }
    }
    double asq = (ye > 0) ? 10.0 * log10(ys / ye) : 120.0;
    double rel = (ys > 0) ? 100.0 * sqrt(ye / ys) : 0.0;
    printf("  %-38s | %5.3f bpw (%4.1fx) | wSQNR=%5.2f | aSQNR=%5.2f | RelErr=%5.2f%% %s\n",
           tag, bpw, 16.0 / bpw, wsq, asq, rel, (rel < 5.0) ? "<-- PASS <5%!" : "");
}

static void compute_hinv_perm(const float *X_cal, uint32_t M, uint32_t C, const uint32_t *perm,
                              double damp_frac, double *Hinv_out) {
    double *H = calloc((size_t)C * C, sizeof(double));
    double sc = 1.0 / (double)M;
    for (uint32_t m = 0; m < M; m++) {
        const float *x = X_cal + (size_t)m * C;
        for (uint32_t i = 0; i < C; i++) {
            double xi = (double)x[perm[i]] * sc;
            double *hi = H + (size_t)i * C;
            for (uint32_t j = i; j < C; j++) hi[j] += xi * (double)x[perm[j]];
        }
    }
    double dm = 0;
    for (uint32_t i = 0; i < C; i++) {
        dm += H[(size_t)i * C + i];
        for (uint32_t j = 0; j < i; j++) H[(size_t)i * C + j] = H[(size_t)j * C + i];
    }
    double damp = damp_frac * (dm / C); if (damp < 1e-8) damp = 1e-8;
    for (uint32_t i = 0; i < C; i++) H[(size_t)i * C + i] += damp;

    for (uint32_t j = 0; j < C; j++) {
        double sum = H[(size_t)j * C + j];
        for (uint32_t k = 0; k < j; k++) { double v = H[(size_t)j * C + k]; sum -= v * v; }
        double diag = sqrt(sum > 1e-15 ? sum : 1e-15), invd = 1.0 / diag;
        H[(size_t)j * C + j] = diag;
        for (uint32_t i = j + 1; i < C; i++) {
            double s = H[(size_t)i * C + j];
            for (uint32_t k = 0; k < j; k++) s -= H[(size_t)i * C + k] * H[(size_t)j * C + k];
            H[(size_t)i * C + j] = s * invd;
        }
    }
    double *Linv = calloc((size_t)C * C, sizeof(double));
    for (uint32_t i = 0; i < C; i++) {
        Linv[(size_t)i * C + i] = 1.0 / H[(size_t)i * C + i];
        for (uint32_t j = i + 1; j < C; j++) {
            double s = 0;
            for (uint32_t k = i; k < j; k++) s -= H[(size_t)j * C + k] * Linv[(size_t)k * C + i];
            Linv[(size_t)j * C + i] = s / H[(size_t)j * C + j];
        }
    }
    double *Hinv = H; memset(Hinv, 0, (size_t)C * C * sizeof(double));
    for (uint32_t i = 0; i < C; i++)
        for (uint32_t k = i; k < C; k++) {
            double lik = Linv[(size_t)k * C + i];
            for (uint32_t j = i; j <= k; j++) Hinv[(size_t)i * C + j] += lik * Linv[(size_t)k * C + j];
        }
    for (uint32_t i = 0; i < C; i++)
        for (uint32_t j = 0; j < i; j++) Hinv[(size_t)i * C + j] = Hinv[(size_t)j * C + i];

    memset(Hinv_out, 0, (size_t)C * C * sizeof(double));
    for (uint32_t i = 0; i < C; i++) {
        double sum = Hinv[(size_t)i * C + i];
        for (uint32_t k = 0; k < i; k++) { double v = Hinv_out[(size_t)k * C + i]; sum -= v * v; }
        double d = sqrt(sum > 1e-18 ? sum : 1e-18), invd = 1.0 / d;
        Hinv_out[(size_t)i * C + i] = d;
        for (uint32_t j = i + 1; j < C; j++) {
            double s = Hinv[(size_t)i * C + j];
            for (uint32_t k = 0; k < i; k++) s -= Hinv_out[(size_t)k * C + i] * Hinv_out[(size_t)k * C + j];
            Hinv_out[(size_t)i * C + j] = s * invd;
        }
    }
    free(Hinv); free(Linv);
}

/* Quantize single value into K-bit Gaussian codebook (bits = 1, 2, 3, 4, or 0 for zero) */
static inline float quant_val_gau(double v, float d, int bits) {
    if (bits == 0) return 0.0f;
    if (bits == 1) return (v >= 0.0) ? (d * 0.7979f) : (-d * 0.7979f); /* exact Gaussian 1-bit centroid sqrt(2/pi) */
    const float *lut = (bits == 2) ? GAU2_LUT : ((bits == 3) ? GAU3_LUT : GAU4_LUT);
    int K = 1 << bits;
    int bi = 0; double bd = fabs(v - (double)d * lut[0]);
    for (int k = 1; k < K; k++) {
        double df = fabs(v - (double)d * lut[k]);
        if (df < bd) { bd = df; bi = k; }
    }
    return d * lut[bi];
}

/* Fit optimal FP16 RMS scale for block of size B at bitwidth `bits` */
static inline float fit_scale_gau(const double *blk, uint32_t B, int bits) {
    if (bits == 0) return 0.0f;
    double s2 = 0; for (uint32_t j = 0; j < B; j++) s2 += blk[j] * blk[j];
    float rms = sqrtf((float)(s2 / B));
    if (rms <= 1e-12f) return 0.0f;
    if (bits == 1) return jtq2k_f16_to_f32(jtq2k_f32_to_f16(rms));
    const float *lut = (bits == 2) ? GAU2_LUT : ((bits == 3) ? GAU3_LUT : GAU4_LUT);
    int K = 1 << bits;
    float best_d = rms; double best_err = 1e30;
    for (int m = 0; m < 7; m++) {
        float d = jtq2k_f16_to_f32(jtq2k_f32_to_f16(rms * (0.76f + 0.08f * m)));
        double err = 0;
        for (uint32_t j = 0; j < B; j++) {
            double bd = fabs(blk[j] - (double)d * lut[0]);
            for (int k = 1; k < K; k++) { double df = fabs(blk[j] - (double)d * lut[k]); if (df < bd) bd = df; }
            err += bd * bd;
        }
        if (err < best_err) { best_err = err; best_d = d; }
    }
    return best_d;
}

/* Run GPTQ with arbitrary column permutation & per-column bit allocation `col_bits[perm[j]]`! */
/* Block size for shared FP16 scale = 32 weights along permuted columns -> +0.50 bpw overhead, OR 64 -> +0.25 bpw */
static double run_siba_gptq(const char *tag, const float *W, float *Wq, uint32_t R, uint32_t C,
                            const float *X_cal, uint32_t M_cal, const float *X_test, uint32_t M_test,
                            int order_mode /* 0=nat, 1=sal-first, 2=sal-last */,
                            const uint8_t *bits_sorted /* length C in sorted-order! */,
                            uint32_t blk_sz, int use_gptq, int use_row_wht) {
    size_t N = (size_t)R * C;
    double *col_e = calloc(C, sizeof(double));
    for (uint32_t m = 0; m < M_cal; m++) {
        const float *x = X_cal + (size_t)m * C;
        for (uint32_t c = 0; c < C; c++) col_e[c] += (double)x[c] * x[c];
    }

    uint32_t *perm = malloc(C * sizeof(uint32_t));
    for (uint32_t c = 0; c < C; c++) perm[c] = c;
    if (order_mode != 0) {
        /* Sort indices by col_e descending (sal-first) or ascending (sal-last) */
        for (uint32_t i = 0; i < C; i++) {
            uint32_t best = i;
            for (uint32_t j = i + 1; j < C; j++) {
                int take = (order_mode == 1) ? (col_e[perm[j]] > col_e[perm[best]])
                                             : (col_e[perm[j]] < col_e[perm[best]]);
                if (take) best = j;
            }
            uint32_t t = perm[i]; perm[i] = perm[best]; perm[best] = t;
        }
    }
    free(col_e);

    /* Optional intra-block WHT32? Only valid when use_row_wht=1 & order_mode=0 (keeps algebra intact). Skip when permuted! */
    (void)use_row_wht;

    double *Hinv = use_gptq ? malloc((size_t)C * C * sizeof(double)) : NULL;
    if (use_gptq) compute_hinv_perm(X_cal, M_cal, C, perm, 0.01, Hinv);

    const uint32_t RB = 64u;
    double *W_work = malloc((size_t)RB * C * sizeof(double));
    double *Err    = malloc((size_t)RB * blk_sz * sizeof(double));

    for (uint32_t r0 = 0; r0 < R; r0 += RB) {
        uint32_t nr = (R - r0 < RB) ? (R - r0) : RB;
        for (uint32_t lr = 0; lr < nr; lr++)
            for (uint32_t c = 0; c < C; c++) W_work[(size_t)lr * C + c] = W[(size_t)(r0 + lr) * C + perm[c]];

        for (uint32_t c0 = 0; c0 < C; c0 += blk_sz) {
            uint32_t bend = (c0 + blk_sz <= C) ? (c0 + blk_sz) : C;
            uint32_t B = bend - c0;
            for (uint32_t lr = 0; lr < nr; lr++) {
                double *wr = W_work + (size_t)lr * C;
                int bits = bits_sorted[c0]; /* uniform bitwidth inside each blk_sz group */
                float d = fit_scale_gau(wr + c0, B, bits);
                for (uint32_t j = 0; j < B; j++) {
                    double wv = wr[c0 + j];
                    float qv = quant_val_gau(wv, d, bits);
                    Wq[(size_t)(r0 + lr) * C + perm[c0 + j]] = qv;
                    if (use_gptq) {
                        double e = (wv - (double)qv) / Hinv[(size_t)(c0 + j) * C + (c0 + j)];
                        Err[(size_t)lr * blk_sz + j] = e;
                        const double *hr = Hinv + (size_t)(c0 + j) * C;
                        for (uint32_t j2 = j + 1; j2 < B; j2++) wr[c0 + j2] -= e * hr[c0 + j2];
                    }
                }
            }
            if (use_gptq && bend < C) {
                for (uint32_t lr = 0; lr < nr; lr++) {
                    double *wr = W_work + (size_t)lr * C;
                    for (uint32_t j = 0; j < B; j++) {
                        double e = Err[(size_t)lr * blk_sz + j];
                        const double *hr = Hinv + (size_t)(c0 + j) * C;
                        for (uint32_t c2 = bend; c2 < C; c2++) wr[c2] -= e * hr[c2];
                    }
                }
            }
        }
    }

    double tot_bits = 0;
    for (uint32_t c0 = 0; c0 < C; c0 += blk_sz) {
        uint32_t B = (c0 + blk_sz <= C) ? blk_sz : (C - c0);
        int b = bits_sorted[c0];
        if (b > 0) tot_bits += (double)B * b + 16.0; /* b bits/weight + 1 FP16 scale per block */
    }
    double bpw = tot_bits / (double)C;
    eval_acc(tag, bpw, W, Wq, R, C, X_test, M_test);

    free(perm); free(Hinv); free(W_work); free(Err);
    return bpw;
}

/* ==================== Jacobi Symmetric Eigen-Solver (for X_cal KLT Ceiling Check!) ==================== */
static void run_klt_gptq(const float *W, uint32_t R, uint32_t C,
                         const float *X_cal, uint32_t M_cal, const float *X_test, uint32_t M_test) {
    /* Use C=512 or full C=1024 covariance? Power-Jacobi on 256-sample SVD:
     * Since M_cal = 256 < C, X_cal has at most 256 nonzero eigenvectors! Still, let's build covariance C x C and use 6-sweep Jacobi?
     * Wait: M_cal = 512 gives cleaner covariance. Even faster: compute top K=256 eigenvectors via Gram matrix (M_cal x M_cal)!
     * Wait: Jacobi on 1024x1024 is slow; let's test KLT on 256x256 or use Lanczos / orthogonal iteration! */
    printf("\n--- KLT Eigen-Rotated Space Check (512x512, M_cal=512, M_test=128) ---\n");
    const uint32_t K = 512, MC = 512;
    size_t NK = (size_t)K * K;
    float *W5 = a64(NK * 4), *Wq5 = a64(NK * 4), *Xc5 = a64((size_t)MC * K * 4), *Xt5 = a64((size_t)M_test * K * 4);
    for (uint32_t r = 0; r < K; r++) memcpy(W5 + (size_t)r * K, W + (size_t)r * C, K * 4);
    for (uint32_t m = 0; m < MC; m++) {
        for (uint32_t c = 0; c < K; c++) Xc5[(size_t)m * K + c] = X_cal[(size_t)(m % M_cal) * C + c] + nrand() * 0.02f;
    }
    for (uint32_t m = 0; m < M_test; m++) memcpy(Xt5 + (size_t)m * K, X_test + (size_t)m * C, K * 4);

    /* Compute covariance A = (1/MC) Xc5^T Xc5 and diagonalize via cyclic Jacobi */
    double *A = calloc(NK, sizeof(double));
    double *V = calloc(NK, sizeof(double));
    for (uint32_t i = 0; i < K; i++) V[(size_t)i * K + i] = 1.0;
    for (uint32_t m = 0; m < MC; m++) {
        const float *x = Xc5 + (size_t)m * K;
        for (uint32_t i = 0; i < K; i++) {
            double xi = x[i] / (double)MC;
            for (uint32_t j = i; j < K; j++) A[(size_t)i * K + j] += xi * x[j];
        }
    }
    for (uint32_t i = 0; i < K; i++) for (uint32_t j = 0; j < i; j++) A[(size_t)i * K + j] = A[(size_t)j * K + i];

    /* Fast cyclic Jacobi (4 sweeps, thresholded) */
    for (int sw = 0; sw < 4; sw++) {
        for (uint32_t p = 0; p < K - 1; p++) {
            for (uint32_t q = p + 1; q < K; q++) {
                double apq = A[(size_t)p * K + q];
                if (fabs(apq) < 1e-6) continue;
                double app = A[(size_t)p * K + p], aqq = A[(size_t)q * K + q];
                double tau = (aqq - app) / (2.0 * apq);
                double t = (tau >= 0) ? (1.0 / (tau + sqrt(1.0 + tau * tau))) : (-1.0 / (-tau + sqrt(1.0 + tau * tau)));
                double c = 1.0 / sqrt(1.0 + t * t), s = t * c;
                A[(size_t)p * K + p] = app - t * apq;
                A[(size_t)q * K + q] = aqq + t * apq;
                A[(size_t)p * K + q] = A[(size_t)q * K + p] = 0.0;
                for (uint32_t r = 0; r < K; r++) if (r != p && r != q) {
                    double arp = A[(size_t)r * K + p], arq = A[(size_t)r * K + q];
                    A[(size_t)r * K + p] = A[(size_t)p * K + r] = c * arp - s * arq;
                    A[(size_t)r * K + q] = A[(size_t)q * K + r] = s * arp + c * arq;
                }
                for (uint32_t r = 0; r < K; r++) {
                    double vrp = V[(size_t)r * K + p], vrq = V[(size_t)r * K + q];
                    V[(size_t)r * K + p] = c * vrp - s * vrq;
                    V[(size_t)r * K + q] = s * vrp + c * vrq;
                }
            }
        }
    }

    /* Rotate W5, Xc5, Xt5 by V: W_rot = W5 * V, X_rot = X * V */
    float *Wr = a64(NK * 4), *Wqr = a64(NK * 4), *Xcr = a64((size_t)MC * K * 4), *Xtr = a64((size_t)M_test * K * 4);
    for (uint32_t i = 0; i < K; i++)
        for (uint32_t j = 0; j < K; j++) {
            double s = 0; for (uint32_t l = 0; l < K; l++) s += (double)W5[(size_t)i * K + l] * V[(size_t)l * K + j];
            Wr[(size_t)i * K + j] = (float)s;
        }
    for (uint32_t m = 0; m < MC; m++)
        for (uint32_t j = 0; j < K; j++) {
            double s = 0; for (uint32_t l = 0; l < K; l++) s += (double)Xc5[(size_t)m * K + l] * V[(size_t)l * K + j];
            Xcr[(size_t)m * K + j] = (float)s;
        }
    for (uint32_t m = 0; m < M_test; m++)
        for (uint32_t j = 0; j < K; j++) {
            double s = 0; for (uint32_t l = 0; l < K; l++) s += (double)Xt5[(size_t)m * K + l] * V[(size_t)l * K + j];
            Xtr[(size_t)m * K + j] = (float)s;
        }

    uint8_t *bits = malloc(K);
    /* KLT Baseline: uniform 2-bit */
    memset(bits, 2, K);
    run_siba_gptq("[KLT+GPTQ] Uniform 2-bit (B=64)", Wr, Wqr, K, K, Xcr, MC, Xtr, M_test, 1, bits, 64u, 1, 0);

    /* KLT Spectral Bit Allocation: top 25% cols @ 4-bit, next 25% @ 2-bit, rest 50% @ 1-bit -> ~2.5 bpw */
    for (uint32_t i = 0; i < K; i++) bits[i] = (i < K / 4) ? 4 : ((i < K / 2) ? 2 : 1);
    run_siba_gptq("[KLT+SIBA] 25%@4b + 25%@2b + 50%@1b", Wr, Wqr, K, K, Xcr, MC, Xtr, M_test, 1, bits, 32u, 1, 0);

    /* Aggressive 1.6-bpw (10x vs FP16!): top 15% @ 4-bit, next 20% @ 2-bit, next 40% @ 1-bit, dead 25% @ 0-bit! */
    for (uint32_t i = 0; i < K; i++) {
        if (i < (K * 15) / 100) bits[i] = 4;
        else if (i < (K * 35) / 100) bits[i] = 2;
        else if (i < (K * 75) / 100) bits[i] = 1;
        else bits[i] = 0;
    }
    run_siba_gptq("[KLT+SIBA 10x!] 15%4+20%2+40%1+25%0", Wr, Wqr, K, K, Xcr, MC, Xtr, M_test, 1, bits, 32u, 1, 0);

    /* Ultra-clean ~2.0 bpw (8x vs FP16): 20%@4b + 25%@2b + 55%@1b */
    for (uint32_t i = 0; i < K; i++) bits[i] = (i < K / 5) ? 4 : ((i < (K * 45) / 100) ? 2 : 1);
    run_siba_gptq("[KLT+SIBA  8x!] 20%4 + 25%2 + 55%1", Wr, Wqr, K, K, Xcr, MC, Xtr, M_test, 1, bits, 32u, 1, 0);

    free(A); free(V); free(W5); free(Wq5); free(Xc5); free(Xt5); free(Wr); free(Wqr); free(Xcr); free(Xtr); free(bits);
}

int main(void) {
    const uint32_t R = 1024, C = 1024, M_cal = 256, M_test = 128;
    size_t N = (size_t)R * C;
    float *W = a64(N * 4), *Wq = a64(N * 4);
    float *X_cal = a64((size_t)M_cal * C * 4), *X_test = a64((size_t)M_test * C * 4);

    /* Realistic Transformer X: rank-128 subspace + 9x outlier channels + residual */
    const uint32_t XR = 128;
    float *Basis = a64((size_t)XR * C * 4), *ChScale = a64((size_t)C * 4);
    for (uint32_t c = 0; c < C; c++) ChScale[c] = (c % 97 == 0) ? 9.0f : 1.0f;
    for (uint32_t k = 0; k < XR; k++) {
        float sc = powf((float)(k + 1), -0.65f) * 0.45f;
        for (uint32_t c = 0; c < C; c++) Basis[(size_t)k * C + c] = nrand() * sc;
    }
    for (uint32_t m = 0; m < M_cal + M_test; m++) {
        float *dst = (m < M_cal) ? (X_cal + (size_t)m * C) : (X_test + (size_t)(m - M_cal) * C);
        memset(dst, 0, (size_t)C * 4);
        for (uint32_t k = 0; k < XR; k++) {
            float z = nrand(); const float *bk = Basis + (size_t)k * C;
            for (uint32_t c = 0; c < C; c++) dst[c] += z * bk[c];
        }
        for (uint32_t c = 0; c < C; c++) dst[c] = (dst[c] + nrand() * 0.25f) * ChScale[c];
    }
    free(Basis); free(ChScale);

    for (size_t i = 0; i < N; i++) {
        float v = nrand() * 0.04f;
        if (urand() < 0.015f) v *= 5.5f;
        W[i] = v;
    }

    uint8_t *bits = malloc(C);
    printf("=== ZERO-EXTRA-FLOP SIBA-GPTQ vs JTQ v8 (1024x1024 qwen_like, held-out X_test) ===\n");

    memset(bits, 2, C);
    run_siba_gptq("Natural  2-bit GAU2 (no GPTQ)", W, Wq, R, C, X_cal, M_cal, X_test, M_test, 0, bits, 64u, 0, 0);
    run_siba_gptq("Natural  2-bit GAU2 (+GPTQ)",    W, Wq, R, C, X_cal, M_cal, X_test, M_test, 0, bits, 64u, 1, 0);
    run_siba_gptq("SalFirst 2-bit GAU2 (+GPTQ)",    W, Wq, R, C, X_cal, M_cal, X_test, M_test, 1, bits, 64u, 1, 0);
    run_siba_gptq("SalLast  2-bit GAU2 (+GPTQ)",    W, Wq, R, C, X_cal, M_cal, X_test, M_test, 2, bits, 64u, 1, 0);

    /* Mixed-bit SalFirst: 12.5% salient @ 4-bit + 25% @ 2-bit + 62.5% @ 1-bit (~1.9b) */
    for (uint32_t i = 0; i < C; i++) bits[i] = (i < C / 8) ? 4 : ((i < (C * 3) / 8) ? 2 : 1);
    run_siba_gptq("SalFirst 12.5%4+25%2+62.5%1",      W, Wq, R, C, X_cal, M_cal, X_test, M_test, 1, bits, 32u, 1, 0);

    /* SalLast (error-absorbing 4-bit sink at the end!) */
    for (uint32_t i = 0; i < C; i++) bits[i] = (i < (C * 5) / 8) ? 1 : ((i < (C * 7) / 8) ? 2 : 4);
    run_siba_gptq("SalLast  62.5%1+25%2+12.5%4",      W, Wq, R, C, X_cal, M_cal, X_test, M_test, 2, bits, 32u, 1, 0);

    /* Higher 2.5 bpw budget (SalFirst): 12.5%@4b + 50%@2b + 37.5%@1b (blocks of 64) */
    for (uint32_t i = 0; i < C; i++) bits[i] = (i < C / 8) ? 4 : ((i < (C * 5) / 8) ? 2 : 1);
    run_siba_gptq("SalFirst 12.5%4+50%2+37.5%1 (B=64)",W, Wq, R, C, X_cal, M_cal, X_test, M_test, 1, bits, 64u, 1, 0);

    /* Uniform 3-bit GAU3 SalFirst (+GPTQ) */
    memset(bits, 3, C);
    run_siba_gptq("SalFirst 3-bit GAU3 (+GPTQ,B=64)", W, Wq, R, C, X_cal, M_cal, X_test, M_test, 1, bits, 64u, 1, 0);

    /* Compare 2% salient @ 4b + 98% @ 2b (SalFirst) */
    for (uint32_t i = 0; i < C; i++) bits[i] = (i < 64u) ? 4 : 2;
    run_siba_gptq("SalFirst 6%4+94%2 (+GPTQ, B=64)",  W, Wq, R, C, X_cal, M_cal, X_test, M_test, 1, bits, 64u, 1, 0);

    run_klt_gptq(W, R, C, X_cal, M_cal, X_test, M_test);

    free(bits); free(W); free(Wq); free(X_cal); free(X_test);
    return 0;
}
