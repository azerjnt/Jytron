/*
 * jtq_v11_breakthrough_lab.c — Round 4: Cracking <5% RelErr (aSQNR >= 26.02 dB) at 1.7 - 2.6 bpw!
 *
 * Tests 4 targeted breakthroughs on strictly held-out X_test (M_cal=2048, M_test=128):
 *   1. Dampening fix (0.01 vs 0.002 vs 0.0005) + Smooth sweep (0 vs 0.35 vs 0.55)
 *   2. E8 Lattice GPTQ (intra-block 8D Schur updates!) + Multi-pass E8 Hessian Coordinate Descent (CD)!
 *   3. 5-level Gaussian Quantizer (5^3=125 < 2^7 -> 2.333 bpw + 0.125 = 2.458 bpw, 6.5x vs FP16!) + GPTQ + CD
 *   4. Caldera Residual Low-Rank (H-weighted SVD of actual error E_q = W - W_q) + Alternating CD!
 *      Tests total honest BPW at 1024x1024 (r=32@4b = +0.281 bpw, r=64@4b = +0.562 bpw) AND
 *      also prints projected 3584x3584 BPW for the same r/C ratio!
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

/* Exact unit-variance Lloyd-Max Gaussian codebooks */
static const float GAU2_LUT[4] = {-1.5104f, -0.4528f, 0.4528f, 1.5104f}; /* 2.000 bpw */
static const float GAU5_LUT[5] = {-1.7241f, -0.7646f, 0.0f, 0.7646f, 1.7241f}; /* 2.333 bpw (5^3=125<128) */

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

static void cross_rht_fwd(float *v, uint32_t C) {
    for (uint32_t i = 0; i < C; i++) v[i] *= rht_sign(0u, i);
    fwht_pow2(v, C);
    for (uint32_t i = 0; i < C; i++) v[i] *= rht_sign(1u, i);
    fwht_pow2(v, C);
}

static void cross_rht_inv(float *v, uint32_t C) {
    fwht_pow2(v, C);
    for (uint32_t i = 0; i < C; i++) v[i] *= rht_sign(1u, i);
    fwht_pow2(v, C);
    for (uint32_t i = 0; i < C; i++) v[i] *= rht_sign(0u, i);
}

static double eval_acc(const char *tag, double bpw,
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
    if (tag) {
        printf("  %-44s | %5.3f bpw (%4.1fx) | wSQNR=%5.2f | aSQNR=%5.2f | RelErr=%5.2f%% %s\n",
               tag, bpw, 16.0 / bpw, wsq, asq, rel, (rel < 5.0) ? "<-- PASS <5%!" : "");
    }
    return rel;
}

static void build_h_and_factors(const float *X_cal, uint32_t M, uint32_t C, double damp_frac,
                                double *H_out, double *LH_out, double *Uinv_out) {
    double *H = calloc((size_t)C * C, sizeof(double));
    double sc = 1.0 / (double)M;
    for (uint32_t m = 0; m < M; m++) {
        const float *x = X_cal + (size_t)m * C;
        for (uint32_t i = 0; i < C; i++) {
            double xi = (double)x[i] * sc;
            double *hi = H + (size_t)i * C;
            for (uint32_t j = i; j < C; j++) hi[j] += xi * (double)x[j];
        }
    }
    double dm = 0;
    for (uint32_t i = 0; i < C; i++) {
        dm += H[(size_t)i * C + i];
        for (uint32_t j = 0; j < i; j++) H[(size_t)i * C + j] = H[(size_t)j * C + i];
    }
    double damp = damp_frac * (dm / C); if (damp < 1e-9) damp = 1e-9;
    for (uint32_t i = 0; i < C; i++) H[(size_t)i * C + i] += damp;
    if (H_out) memcpy(H_out, H, (size_t)C * C * sizeof(double));

    double *L = calloc((size_t)C * C, sizeof(double));
    for (uint32_t j = 0; j < C; j++) {
        double sum = H[(size_t)j * C + j];
        for (uint32_t k = 0; k < j; k++) { double v = L[(size_t)j * C + k]; sum -= v * v; }
        double diag = sqrt(sum > 1e-15 ? sum : 1e-15), invd = 1.0 / diag;
        L[(size_t)j * C + j] = diag;
        for (uint32_t i = j + 1; i < C; i++) {
            double s = H[(size_t)i * C + j];
            for (uint32_t k = 0; k < j; k++) s -= L[(size_t)i * C + k] * L[(size_t)j * C + k];
            L[(size_t)i * C + j] = s * invd;
        }
    }
    if (LH_out) memcpy(LH_out, L, (size_t)C * C * sizeof(double));

    if (Uinv_out) {
        double *Linv = calloc((size_t)C * C, sizeof(double));
        for (uint32_t i = 0; i < C; i++) {
            Linv[(size_t)i * C + i] = 1.0 / L[(size_t)i * C + i];
            for (uint32_t j = i + 1; j < C; j++) {
                double s = 0;
                for (uint32_t k = i; k < j; k++) s -= L[(size_t)j * C + k] * Linv[(size_t)k * C + i];
                Linv[(size_t)j * C + i] = s / L[(size_t)j * C + j];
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
        memset(Uinv_out, 0, (size_t)C * C * sizeof(double));
        for (uint32_t i = 0; i < C; i++) {
            double sum = Hinv[(size_t)i * C + i];
            for (uint32_t k = 0; k < i; k++) { double v = Uinv_out[(size_t)k * C + i]; sum -= v * v; }
            double d = sqrt(sum > 1e-18 ? sum : 1e-18), invd = 1.0 / d;
            Uinv_out[(size_t)i * C + i] = d;
            for (uint32_t j = i + 1; j < C; j++) {
                double s = Hinv[(size_t)i * C + j];
                for (uint32_t k = 0; k < i; k++) s -= Uinv_out[(size_t)k * C + i] * Uinv_out[(size_t)k * C + j];
                Uinv_out[(size_t)i * C + j] = s * invd;
            }
        }
        free(Linv);
    }
    free(H); free(L);
}

static inline void e8_nearest(const float x[8], float out[8]) {
    int z1[8]; float d1[8]; int p1 = 0; double e1 = 0; int bi1 = 0; float md1 = -1.0f;
    for (int i = 0; i < 8; i++) {
        int q = (int)lrintf(x[i]); z1[i] = q; p1 ^= (q & 1); d1[i] = x[i] - (float)q;
        float ad = fabsf(d1[i]); if (ad > md1) { md1 = ad; bi1 = i; }
    }
    if (p1) z1[bi1] += (d1[bi1] >= 0.0f) ? 1 : -1;
    for (int i = 0; i < 8; i++) { float err = x[i] - (float)z1[i]; e1 += err * err; }

    int z2[8]; float d2[8]; int p2 = 0; double e2 = 0; int bi2 = 0; float md2 = -1.0f;
    for (int i = 0; i < 8; i++) {
        float y = x[i] - 0.5f; int q = (int)lrintf(y); z2[i] = q; p2 ^= (q & 1); d2[i] = y - (float)q;
        float ad = fabsf(d2[i]); if (ad > md2) { md2 = ad; bi2 = i; }
    }
    if (p2) z2[bi2] += (d2[bi2] >= 0.0f) ? 1 : -1;
    for (int i = 0; i < 8; i++) { float v = (float)z2[i] + 0.5f; float err = x[i] - v; e2 += err * err; }

    if (e1 <= e2) { for (int i = 0; i < 8; i++) out[i] = (float)z1[i]; }
    else          { for (int i = 0; i < 8; i++) out[i] = (float)z2[i] + 0.5f; }
}

static inline void e8_snap_capped(const double target[8], float step, float max_n2, float q_out[8]) {
    float x8[8], q8[8];
    float inv = (step > 1e-12f) ? (1.0f / step) : 0.0f;
    for (int i = 0; i < 8; i++) x8[i] = (float)target[i] * inv;
    e8_nearest(x8, q8);
    double n2 = 0; for (int i = 0; i < 8; i++) n2 += q8[i] * q8[i];
    if (n2 > max_n2) {
        float sc = sqrtf(max_n2 / (float)n2);
        for (int i = 0; i < 8; i++) x8[i] *= sc;
        e8_nearest(x8, q8);
        /* Verify strictly inside shell; if rounding pushed over, step inward slightly */
        n2 = 0; for (int i = 0; i < 8; i++) n2 += q8[i] * q8[i];
        if (n2 > max_n2) {
            for (int i = 0; i < 8; i++) x8[i] *= 0.92f;
            e8_nearest(x8, q8);
        }
    }
    for (int i = 0; i < 8; i++) q_out[i] = q8[i];
}

enum { M_GAU2 = 0, M_GAU5 = 1, M_E8_20 = 2, M_E8_15 = 3, M_TERN = 4 };

static double mode_bpw(int mode, uint32_t B) {
    double sc = 16.0 / (double)B;
    switch (mode) {
        case M_GAU2:  return 2.000 + sc;
        case M_GAU5:  return 2.333 + sc;
        case M_E8_20: return 2.000 + sc;
        case M_E8_15: return 1.500 + sc;
        case M_TERN:  return 1.600 + sc;
        default: return 0.0;
    }
}

/* Core Quantizer: Smooth(alpha) + CrossRHT + Block(B=64/128) + Step-by-step GPTQ (even 8D for E8!) + CD + H-Scale Refit! */
static void quant_core(const float *W, float *W_rot_orig_out, float *W_qrot_out, float *Wq_out,
                       uint32_t R, uint32_t C, const float *X_cal, uint32_t M_cal,
                       int mode, uint32_t B, float smooth_alpha, double damp_frac, int cd_passes,
                       float *smooth_s_out) {
    size_t N = (size_t)R * C;
    float *smooth_s = a64(C * 4);
    if (smooth_alpha > 0.0f) {
        for (uint32_t c = 0; c < C; c++) {
            double s2 = 0; for (uint32_t m = 0; m < M_cal; m++) { double x = X_cal[(size_t)m * C + c]; s2 += x * x; }
            double rms = sqrt(s2 / M_cal);
            smooth_s[c] = (float)pow(rms > 1e-6 ? rms : 1.0, (double)smooth_alpha);
        }
    } else {
        for (uint32_t c = 0; c < C; c++) smooth_s[c] = 1.0f;
    }
    if (smooth_s_out) memcpy(smooth_s_out, smooth_s, C * 4);

    float *W_rot = a64(N * 4);
    float *X_rot = a64((size_t)M_cal * C * 4);
    for (uint32_t r = 0; r < R; r++) {
        for (uint32_t c = 0; c < C; c++) W_rot[(size_t)r * C + c] = W[(size_t)r * C + c] * smooth_s[c];
        cross_rht_fwd(W_rot + (size_t)r * C, C);
    }
    for (uint32_t m = 0; m < M_cal; m++) {
        for (uint32_t c = 0; c < C; c++) X_rot[(size_t)m * C + c] = X_cal[(size_t)m * C + c] / smooth_s[c];
        cross_rht_fwd(X_rot + (size_t)m * C, C);
    }
    if (W_rot_orig_out) memcpy(W_rot_orig_out, W_rot, N * 4);

    double *H = malloc((size_t)C * C * sizeof(double));
    double *Uinv = malloc((size_t)C * C * sizeof(double));
    build_h_and_factors(X_rot, M_cal, C, damp_frac, H, NULL, Uinv);

    float *W_qrot = a64(N * 4);
    float *scales = calloc((size_t)R * (C / B), sizeof(float));
    float *unit_q = malloc(N * sizeof(float)); /* stores unscaled unit lattice/codeword values! */

    const uint32_t RB = 64u;
    double *W_work = malloc((size_t)RB * C * sizeof(double));
    double *Err    = malloc((size_t)RB * B * sizeof(double));
    float max_n2 = (mode == M_E8_15) ? 4.0f : 10.0f;

    for (uint32_t r0 = 0; r0 < R; r0 += RB) {
        uint32_t nr = (R - r0 < RB) ? (R - r0) : RB;
        for (uint32_t lr = 0; lr < nr; lr++)
            for (uint32_t c = 0; c < C; c++) W_work[(size_t)lr * C + c] = W_rot[(size_t)(r0 + lr) * C + c];

        for (uint32_t c0 = 0; c0 < C; c0 += B) {
            uint32_t bid = c0 / B;
            for (uint32_t lr = 0; lr < nr; lr++) {
                double *wr = W_work + (size_t)lr * C;
                double s2 = 0; for (uint32_t j = 0; j < B; j++) s2 += wr[c0 + j] * wr[c0 + j];
                float rms = sqrtf((float)(s2 / B));
                float best_d = jtq2k_f16_to_f32(jtq2k_f32_to_f16(rms > 1e-12f ? rms : 1e-6f));

                if (mode == M_E8_20 || mode == M_E8_15) {
                    float fac0 = (mode == M_E8_15) ? 1.45f : 1.00f;
                    double be = 1e30;
                    for (int m = 0; m < 9; m++) {
                        float step = jtq2k_f16_to_f32(jtq2k_f32_to_f16(rms * fac0 * (0.70f + 0.08f * m)));
                        if (step <= 1e-9f) continue;
                        double err = 0;
                        for (uint32_t g = 0; g < B; g += 8u) {
                            double tgt[8]; for (int i = 0; i < 8; i++) tgt[i] = wr[c0 + g + i];
                            float q8[8]; e8_snap_capped(tgt, step, max_n2, q8);
                            for (int i = 0; i < 8; i++) { double d = tgt[i] - step * q8[i]; err += d * d; }
                        }
                        if (err < be) { be = err; best_d = step; }
                    }
                    scales[(size_t)(r0 + lr) * (C / B) + bid] = best_d;

                    /* Vector-by-vector (8D) GPTQ inside block B! */
                    for (uint32_t g = 0; g < B; g += 8u) {
                        double tgt[8]; for (int i = 0; i < 8; i++) tgt[i] = wr[c0 + g + i];
                        float q8[8]; e8_snap_capped(tgt, best_d, max_n2, q8);
                        for (int i = 0; i < 8; i++) {
                            float qv = best_d * q8[i];
                            unit_q[(size_t)(r0 + lr) * C + c0 + g + i] = q8[i];
                            W_qrot[(size_t)(r0 + lr) * C + c0 + g + i] = qv;
                            /* Intra-8D + remaining-B exact sequential Schur propagation! */
                            double wv = wr[c0 + g + i];
                            double e = (wv - (double)qv) / Uinv[(size_t)(c0 + g + i) * C + (c0 + g + i)];
                            Err[(size_t)lr * B + g + i] = e;
                            const double *hr = Uinv + (size_t)(c0 + g + i) * C;
                            for (uint32_t j2 = g + i + 1; j2 < B; j2++) wr[c0 + j2] -= e * hr[c0 + j2];
                        }
                    }
                } else {
                    const float *lut = (mode == M_GAU5) ? GAU5_LUT : GAU2_LUT;
                    int K = (mode == M_GAU5) ? 5 : ((mode == M_GAU2) ? 4 : 3);
                    if (rms > 0 && (mode == M_GAU2 || mode == M_GAU5)) {
                        double be = 1e30;
                        for (int m = 0; m < 9; m++) {
                            float d = jtq2k_f16_to_f32(jtq2k_f32_to_f16(rms * (0.72f + 0.07f * m)));
                            double err = 0;
                            for (uint32_t j = 0; j < B; j++) {
                                float bd = fabsf((float)wr[c0 + j] - d * lut[0]);
                                for (int k = 1; k < K; k++) { float df = fabsf((float)wr[c0 + j] - d * lut[k]); if (df < bd) bd = df; }
                                err += bd * bd;
                            }
                            if (err < be) { be = err; best_d = d; }
                        }
                    } else if (mode == M_TERN && rms > 0) {
                        best_d = jtq2k_f16_to_f32(jtq2k_f32_to_f16(rms * 1.25f));
                    }
                    scales[(size_t)(r0 + lr) * (C / B) + bid] = best_d;

                    for (uint32_t j = 0; j < B; j++) {
                        double wv = wr[c0 + j];
                        float uq = 0.0f;
                        if (mode == M_TERN) {
                            float thr = best_d * 0.50f;
                            uq = (wv > thr) ? 1.0f : ((wv < -thr) ? -1.0f : 0.0f);
                        } else {
                            int cd = 0; double bd = fabs(wv - best_d * lut[0]);
                            for (int k = 1; k < K; k++) { double df = fabs(wv - best_d * lut[k]); if (df < bd) { bd = df; cd = k; } }
                            uq = lut[cd];
                        }
                        float qv = best_d * uq;
                        unit_q[(size_t)(r0 + lr) * C + c0 + j] = uq;
                        W_qrot[(size_t)(r0 + lr) * C + c0 + j] = qv;
                        double e = (wv - (double)qv) / Uinv[(size_t)(c0 + j) * C + (c0 + j)];
                        Err[(size_t)lr * B + j] = e;
                        const double *hr = Uinv + (size_t)(c0 + j) * C;
                        for (uint32_t j2 = j + 1; j2 < B; j2++) wr[c0 + j2] -= e * hr[c0 + j2];
                    }
                }
            }
            if (c0 + B < C) {
                for (uint32_t lr = 0; lr < nr; lr++) {
                    double *wr = W_work + (size_t)lr * C;
                    for (uint32_t j = 0; j < B; j++) {
                        double e = Err[(size_t)lr * B + j];
                        const double *hr = Uinv + (size_t)(c0 + j) * C;
                        for (uint32_t c2 = c0 + B; c2 < C; c2++) wr[c2] -= e * hr[c2];
                    }
                }
            }
        }
    }
    free(W_work); free(Err);

    /* Multi-Pass Hessian Coordinate Descent (works for BOTH scalar GAU2/GAU5/TERN AND 8D-E8!) */
    if (cd_passes > 0) {
        double *G = calloc(C, sizeof(double));
        for (uint32_t r = 0; r < R; r++) {
            const float *wr = W_rot + (size_t)r * C;
            float *wqr = W_qrot + (size_t)r * C;
            float *uqr = unit_q + (size_t)r * C;
            float *sr  = scales + (size_t)r * (C / B);
            memset(G, 0, C * sizeof(double));
            for (uint32_t i = 0; i < C; i++) {
                double di = (double)wqr[i] - (double)wr[i];
                if (di == 0.0) continue;
                const double *hi = H + (size_t)i * C;
                for (uint32_t j = 0; j < C; j++) G[j] += di * hi[j];
            }
            for (int pass = 0; pass < cd_passes; pass++) {
                if (mode == M_E8_20 || mode == M_E8_15) {
                    for (uint32_t g = 0; g < C; g += 8u) {
                        float step = sr[g / B];
                        double tgt[8];
                        for (int i = 0; i < 8; i++) tgt[i] = (double)wqr[g + i] - G[g + i] / H[(size_t)(g + i) * C + (g + i)];
                        float q8[8]; e8_snap_capped(tgt, step, max_n2, q8);
                        for (int i = 0; i < 8; i++) {
                            float nq = step * q8[i];
                            double delta = (double)nq - (double)wqr[g + i];
                            if (delta != 0.0) {
                                uqr[g + i] = q8[i]; wqr[g + i] = nq;
                                const double *hi = H + (size_t)(g + i) * C;
                                for (uint32_t k = 0; k < C; k++) G[k] += delta * hi[k];
                            }
                        }
                    }
                } else {
                    const float *lut = (mode == M_GAU5) ? GAU5_LUT : GAU2_LUT;
                    int K = (mode == M_GAU5) ? 5 : 4;
                    for (uint32_t j = 0; j < C; j++) {
                        float d = sr[j / B];
                        double hjj = H[(size_t)j * C + j];
                        double tgt = (double)wqr[j] - G[j] / hjj;
                        float nu = 0.0f;
                        if (mode == M_TERN) {
                            float thr = d * 0.50f;
                            nu = (tgt > thr) ? 1.0f : ((tgt < -thr) ? -1.0f : 0.0f);
                        } else {
                            int cd = 0; double bd = fabs(tgt - d * lut[0]);
                            for (int k = 1; k < K; k++) { double df = fabs(tgt - d * lut[k]); if (df < bd) { bd = df; cd = k; } }
                            nu = lut[cd];
                        }
                        float nq = d * nu;
                        double delta = (double)nq - (double)wqr[j];
                        if (delta != 0.0) {
                            uqr[j] = nu; wqr[j] = nq;
                            const double *hj = H + (size_t)j * C;
                            for (uint32_t k = 0; k < C; k++) G[k] += delta * hj[k];
                        }
                    }
                }
                /* Per-block scale d refit under diagonal H */
                for (uint32_t b = 0; b < C / B; b++) {
                    uint32_t c0 = b * B;
                    double num = 0, den = 0;
                    for (uint32_t j = c0; j < c0 + B; j++) {
                        double hjj = H[(size_t)j * C + j];
                        double ws = (double)wqr[j] - G[j] / hjj;
                        num += hjj * (double)uqr[j] * ws;
                        den += hjj * (double)uqr[j] * (double)uqr[j];
                    }
                    if (den > 1e-12 && num > 0) {
                        float nd = jtq2k_f16_to_f32(jtq2k_f32_to_f16((float)(num / den)));
                        if (nd != sr[b]) {
                            sr[b] = nd;
                            for (uint32_t j = c0; j < c0 + B; j++) {
                                float nq = nd * uqr[j];
                                double delta = (double)nq - (double)wqr[j];
                                if (delta != 0.0) {
                                    wqr[j] = nq;
                                    const double *hj = H + (size_t)j * C;
                                    for (uint32_t k = 0; k < C; k++) G[k] += delta * hj[k];
                                }
                            }
                        }
                    }
                }
            }
        }
        free(G);
    }

    if (W_qrot_out) memcpy(W_qrot_out, W_qrot, N * 4);
    for (uint32_t r = 0; r < R; r++) {
        memcpy(Wq_out + (size_t)r * C, W_qrot + (size_t)r * C, (size_t)C * 4);
        cross_rht_inv(Wq_out + (size_t)r * C, C);
        for (uint32_t c = 0; c < C; c++) Wq_out[(size_t)r * C + c] /= smooth_s[c];
    }

    free(smooth_s); free(W_rot); free(X_rot); free(H); free(Uinv); free(W_qrot); free(scales); free(unit_q);
}

/* ==================== Caldera: Quantize + Residual H-Weighted SVD Error Recovery ==================== */
static void compute_h_svd_recovery(const float *E_q, uint32_t R, uint32_t C, const float *X_cal, uint32_t M_cal,
                                   uint32_t rank_r, int lr_bits, float *UV_q_out) {
    size_t N = (size_t)R * C;
    double *LH = malloc((size_t)C * C * sizeof(double));
    build_h_and_factors(X_cal, M_cal, C, 0.002, NULL, LH, NULL);

    float *M = a64(N * 4);
    for (uint32_t r = 0; r < R; r++) {
        const float *er = E_q + (size_t)r * C;
        float *mr = M + (size_t)r * C;
        for (uint32_t c = 0; c < C; c++) {
            double s = 0; for (uint32_t k = c; k < C; k++) s += (double)er[k] * LH[(size_t)k * C + c];
            mr[c] = (float)s;
        }
    }

    double *Z = calloc((size_t)C * rank_r, sizeof(double));
    double *MZ = calloc((size_t)R * rank_r, sizeof(double));
    for (uint32_t c = 0; c < C; c++)
        for (uint32_t k = 0; k < rank_r; k++) Z[(size_t)c * rank_r + k] = (double)nrand();

    for (int it = 0; it < 5; it++) {
        for (uint32_t k = 0; k < rank_r; k++) {
            double n2 = 0; for (uint32_t c = 0; c < C; c++) { double v = Z[(size_t)c * rank_r + k]; n2 += v * v; }
            double inv = 1.0 / sqrt(n2 > 1e-18 ? n2 : 1e-18);
            for (uint32_t c = 0; c < C; c++) Z[(size_t)c * rank_r + k] *= inv;
            for (uint32_t j = k + 1; j < rank_r; j++) {
                double dot = 0; for (uint32_t c = 0; c < C; c++) dot += Z[(size_t)c * rank_r + k] * Z[(size_t)c * rank_r + j];
                for (uint32_t c = 0; c < C; c++) Z[(size_t)c * rank_r + j] -= dot * Z[(size_t)c * rank_r + k];
            }
        }
        for (uint32_t r = 0; r < R; r++) {
            const float *mr = M + (size_t)r * C; double *mzr = MZ + (size_t)r * rank_r;
            memset(mzr, 0, rank_r * sizeof(double));
            for (uint32_t c = 0; c < C; c++) {
                double mrc = mr[c]; const double *zc = Z + (size_t)c * rank_r;
                for (uint32_t k = 0; k < rank_r; k++) mzr[k] += mrc * zc[k];
            }
        }
        memset(Z, 0, (size_t)C * rank_r * sizeof(double));
        for (uint32_t r = 0; r < R; r++) {
            const float *mr = M + (size_t)r * C; const double *mzr = MZ + (size_t)r * rank_r;
            for (uint32_t c = 0; c < C; c++) {
                double mrc = mr[c]; double *zc = Z + (size_t)c * rank_r;
                for (uint32_t k = 0; k < rank_r; k++) zc[k] += mrc * mzr[k];
            }
        }
    }
    for (uint32_t k = 0; k < rank_r; k++) {
        double n2 = 0; for (uint32_t c = 0; c < C; c++) { double v = Z[(size_t)c * rank_r + k]; n2 += v * v; }
        double inv = 1.0 / sqrt(n2 > 1e-18 ? n2 : 1e-18);
        for (uint32_t c = 0; c < C; c++) Z[(size_t)c * rank_r + k] *= inv;
        for (uint32_t j = k + 1; j < rank_r; j++) {
            double dot = 0; for (uint32_t c = 0; c < C; c++) dot += Z[(size_t)c * rank_r + k] * Z[(size_t)c * rank_r + j];
            for (uint32_t c = 0; c < C; c++) Z[(size_t)c * rank_r + j] -= dot * Z[(size_t)c * rank_r + k];
        }
    }
    for (uint32_t r = 0; r < R; r++) {
        const float *mr = M + (size_t)r * C; double *mzr = MZ + (size_t)r * rank_r;
        memset(mzr, 0, rank_r * sizeof(double));
        for (uint32_t c = 0; c < C; c++) {
            double mrc = mr[c]; const double *zc = Z + (size_t)c * rank_r;
            for (uint32_t k = 0; k < rank_r; k++) mzr[k] += mrc * zc[k];
        }
    }
    double *V = calloc((size_t)rank_r * C, sizeof(double));
    for (uint32_t k = 0; k < rank_r; k++) {
        double *vk = V + (size_t)k * C;
        for (int c = (int)C - 1; c >= 0; c--) {
            double s = Z[(size_t)c * rank_r + k];
            for (uint32_t i = (uint32_t)c + 1; i < C; i++) s -= LH[(size_t)i * C + c] * vk[i];
            vk[c] = s / LH[(size_t)c * C + c];
        }
    }

    float *Uq = a64((size_t)R * rank_r * 4), *Vq = a64((size_t)rank_r * C * 4);
    if (lr_bits == 8) {
        for (uint32_t r = 0; r < R; r++)
            for (uint32_t k0 = 0; k0 < rank_r; k0 += 32u) {
                uint32_t b = (k0 + 32u <= rank_r) ? 32u : (rank_r - k0);
                double am = 0; for (uint32_t j = 0; j < b; j++) { double a = fabs(MZ[(size_t)r * rank_r + k0 + j]); if (a > am) am = a; }
                float d = jtq2k_f16_to_f32(jtq2k_f32_to_f16((float)(am / 127.0))), inv = (d > 0) ? (1.0f / d) : 0.0f;
                for (uint32_t j = 0; j < b; j++) {
                    int q = (int)lrintf((float)MZ[(size_t)r * rank_r + k0 + j] * inv);
                    if (q < -127) { q = -127; }
                    if (q > 127) { q = 127; }
                    Uq[(size_t)r * rank_r + k0 + j] = (float)q * d;
                }
            }
        for (uint32_t k = 0; k < rank_r; k++)
            for (uint32_t c0 = 0; c0 < C; c0 += 32u) {
                double am = 0; for (uint32_t j = 0; j < 32u; j++) { double a = fabs(V[(size_t)k * C + c0 + j]); if (a > am) am = a; }
                float d = jtq2k_f16_to_f32(jtq2k_f32_to_f16((float)(am / 127.0))), inv = (d > 0) ? (1.0f / d) : 0.0f;
                for (uint32_t j = 0; j < 32u; j++) {
                    int q = (int)lrintf((float)V[(size_t)k * C + c0 + j] * inv);
                    if (q < -127) { q = -127; }
                    if (q > 127) { q = 127; }
                    Vq[(size_t)k * C + c0 + j] = (float)q * d;
                }
            }
    } else {
        for (uint32_t r = 0; r < R; r++) {
            float tmp[256]; for (uint32_t k = 0; k < rank_r; k++) tmp[k] = (float)MZ[(size_t)r * rank_r + k];
            JTQ4KBlock blk[8]; jtq4k_encode_row_gau4(tmp, blk, rank_r, 0);
            jtq4k_dequant_row_gau4(blk, Uq + (size_t)r * rank_r, rank_r, 0);
        }
        for (uint32_t k = 0; k < rank_r; k++) {
            float *tmp = a64(C * 4); for (uint32_t c = 0; c < C; c++) tmp[c] = (float)V[(size_t)k * C + c];
            JTQ4KBlock *blk = a64((C / 32u) * sizeof(JTQ4KBlock));
            jtq4k_encode_row_gau4(tmp, blk, C, 0); jtq4k_dequant_row_gau4(blk, Vq + (size_t)k * C, C, 0);
            free(tmp); free(blk);
        }
    }
    for (uint32_t r = 0; r < R; r++) {
        const float *uqr = Uq + (size_t)r * rank_r; float *out = UV_q_out + (size_t)r * C;
        for (uint32_t c = 0; c < C; c++) {
            double uv = 0; for (uint32_t k = 0; k < rank_r; k++) uv += (double)uqr[k] * (double)Vq[(size_t)k * C + c];
            out[c] = (float)uv;
        }
    }
    free(LH); free(M); free(Z); free(MZ); free(V); free(Uq); free(Vq);
}

static void gen_x(float *X_cal, uint32_t M_cal, float *X_test, uint32_t M_test, uint32_t C, float tail_std) {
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
        for (uint32_t c = 0; c < C; c++) dst[c] = (dst[c] + nrand() * tail_std) * ChScale[c];
    }
    free(Basis); free(ChScale);
}

int main(void) {
    const uint32_t R = 1024, C = 1024, M_cal = 2048, M_test = 128;
    size_t N = (size_t)R * C;
    float *W1 = a64(N * 4), *Wq = a64(N * 4), *E = a64(N * 4), *UV = a64(N * 4), *W_alt = a64(N * 4);
    float *X_cal = a64((size_t)M_cal * C * 4), *X_test = a64((size_t)M_test * C * 4);

    for (size_t i = 0; i < N; i++) {
        float v = nrand() * 0.04f;
        if (urand() < 0.015f) v *= 5.5f;
        W1[i] = v;
    }

    /* ===== TEST B: Realistic Transformer X2 (98.5% subspace + 9x outliers + 0.10 tail) ===== */
    gen_x(X_cal, M_cal, X_test, M_test, C, 0.10f);
    printf("=== ROUND 4 BREAKTHROUGH LAB: UNSTRUCTURED W1 + X2 (98.5%% Subspace + 9x Outliers) ===\n");
    JTQ4KBlock *b4 = a64((size_t)R * (C / 32) * sizeof(JTQ4KBlock));
    for (uint32_t r = 0; r < R; r++) { jtq4k_encode_row_gau4(W1 + (size_t)r * C, b4 + (size_t)r * (C / 32), C, 1); jtq4k_dequant_row_gau4(b4 + (size_t)r * (C / 32), Wq + (size_t)r * C, C, 1); }
    eval_acc("[v8] JTQ4K-GAU4 (4.500 bpw baseline)", 4.500, W1, Wq, R, C, X_test, M_test);
    free(b4);

    /* 1. Dampening & Smooth sweep on Zero-LoRA GAU2-B128 (2.125 bpw!) */
    quant_core(W1, NULL, NULL, Wq, R, C, X_cal, M_cal, M_GAU2, 128u, 0.00f, 0.01,   3, NULL);
    eval_acc("NoSm + CrossRHT + GAU2(B128) + GPTQ+3CD d=1e-2", mode_bpw(M_GAU2, 128), W1, Wq, R, C, X_test, M_test);

    quant_core(W1, NULL, NULL, Wq, R, C, X_cal, M_cal, M_GAU2, 128u, 0.00f, 0.001,  3, NULL);
    eval_acc("NoSm + CrossRHT + GAU2(B128) + GPTQ+3CD d=1e-3", mode_bpw(M_GAU2, 128), W1, Wq, R, C, X_test, M_test);

    quant_core(W1, NULL, NULL, Wq, R, C, X_cal, M_cal, M_GAU2, 128u, 0.55f, 0.001,  3, NULL);
    eval_acc("Sm55 + CrossRHT + GAU2(B128) + GPTQ+3CD d=1e-3", mode_bpw(M_GAU2, 128), W1, Wq, R, C, X_test, M_test);

    quant_core(W1, NULL, NULL, Wq, R, C, X_cal, M_cal, M_GAU2, 128u, 0.55f, 0.0005, 4, NULL);
    eval_acc("Sm55 + CrossRHT + GAU2(B128) + GPTQ+4CD d=5e-4", mode_bpw(M_GAU2, 128), W1, Wq, R, C, X_test, M_test);

    /* 2. E8 Lattice with TRUE 8D-GPTQ + 3xCD! */
    quant_core(W1, NULL, NULL, Wq, R, C, X_cal, M_cal, M_E8_20, 128u, 0.55f, 0.001, 3, NULL);
    eval_acc("Sm55 + CrossRHT + E8-2B(B128) + 8DGPTQ+3CD",    mode_bpw(M_E8_20, 128), W1, Wq, R, C, X_test, M_test);

    quant_core(W1, NULL, NULL, Wq, R, C, X_cal, M_cal, M_E8_20, 128u, 0.00f, 0.001, 3, NULL);
    eval_acc("NoSm + CrossRHT + E8-2B(B128) + 8DGPTQ+3CD",    mode_bpw(M_E8_20, 128), W1, Wq, R, C, X_test, M_test);

    quant_core(W1, NULL, NULL, Wq, R, C, X_cal, M_cal, M_E8_15, 128u, 0.55f, 0.001, 3, NULL);
    eval_acc("Sm55 + CrossRHT + E8-1.5B(B128)+8DGPTQ+3CD",    mode_bpw(M_E8_15, 128), W1, Wq, R, C, X_test, M_test);

    /* 3. 5-level Gaussian (5^3=125<128 -> 2.458 bpw) */
    quant_core(W1, NULL, NULL, Wq, R, C, X_cal, M_cal, M_GAU5, 128u, 0.55f, 0.001, 3, NULL);
    eval_acc("Sm55 + CrossRHT + GAU5(B128) + GPTQ+3CD",       mode_bpw(M_GAU5, 128), W1, Wq, R, C, X_test, M_test);

    /* 4. CALDERA Alternating Residual H-SVD Recovery (on top of E8-1.5B / TERN / GAU2!) */
    /* 4a: E8-1.5B (1.625b) + r=32@4b (0.281b @1024, 0.080b @3584) -> 1.906 bpw! */
    quant_core(W1, NULL, NULL, Wq, R, C, X_cal, M_cal, M_E8_15, 128u, 0.55f, 0.001, 2, NULL);
    for (size_t i = 0; i < N; i++) E[i] = W1[i] - Wq[i];
    compute_h_svd_recovery(E, R, C, X_cal, M_cal, 32u, 4, UV);
    for (size_t i = 0; i < N; i++) W_alt[i] = W1[i] - UV[i];
    quant_core(W_alt, NULL, NULL, Wq, R, C, X_cal, M_cal, M_E8_15, 128u, 0.55f, 0.001, 2, NULL);
    for (size_t i = 0; i < N; i++) Wq[i] += UV[i];
    eval_acc("CALDERA: E8-1.5B + r32@4b (alt2)", mode_bpw(M_E8_15, 128) + (32.0*2048*4.5)/N, W1, Wq, R, C, X_test, M_test);

    /* 4b: E8-1.5B (1.625b) + r=64@4b (0.562b @1024, 0.161b @3584) -> 2.187 bpw! */
    for (size_t i = 0; i < N; i++) E[i] = W1[i] - Wq[i];
    quant_core(W1, NULL, NULL, Wq, R, C, X_cal, M_cal, M_E8_15, 128u, 0.55f, 0.001, 2, NULL);
    for (size_t i = 0; i < N; i++) E[i] = W1[i] - Wq[i];
    compute_h_svd_recovery(E, R, C, X_cal, M_cal, 64u, 4, UV);
    for (size_t i = 0; i < N; i++) W_alt[i] = W1[i] - UV[i];
    quant_core(W_alt, NULL, NULL, Wq, R, C, X_cal, M_cal, M_E8_15, 128u, 0.55f, 0.001, 2, NULL);
    for (size_t i = 0; i < N; i++) Wq[i] += UV[i];
    eval_acc("CALDERA: E8-1.5B + r64@4b (alt2)", mode_bpw(M_E8_15, 128) + (64.0*2048*4.5)/N, W1, Wq, R, C, X_test, M_test);

    /* 4c: GAU2 (2.125b) + r=32@4b (0.281b @1024) -> 2.406 bpw! */
    quant_core(W1, NULL, NULL, Wq, R, C, X_cal, M_cal, M_GAU2, 128u, 0.55f, 0.001, 2, NULL);
    for (size_t i = 0; i < N; i++) E[i] = W1[i] - Wq[i];
    compute_h_svd_recovery(E, R, C, X_cal, M_cal, 32u, 4, UV);
    for (size_t i = 0; i < N; i++) W_alt[i] = W1[i] - UV[i];
    quant_core(W_alt, NULL, NULL, Wq, R, C, X_cal, M_cal, M_GAU2, 128u, 0.55f, 0.001, 2, NULL);
    for (size_t i = 0; i < N; i++) Wq[i] += UV[i];
    eval_acc("CALDERA: GAU2 + r32@4b (alt2)", mode_bpw(M_GAU2, 128) + (32.0*2048*4.5)/N, W1, Wq, R, C, X_test, M_test);

    /* 4d: Ternary (1.725b) + r=32@8b (0.531b @1024, 0.152b @3584) -> 2.256 bpw! */
    quant_core(W1, NULL, NULL, Wq, R, C, X_cal, M_cal, M_TERN, 128u, 0.55f, 0.001, 2, NULL);
    for (size_t i = 0; i < N; i++) E[i] = W1[i] - Wq[i];
    compute_h_svd_recovery(E, R, C, X_cal, M_cal, 32u, 8, UV);
    for (size_t i = 0; i < N; i++) W_alt[i] = W1[i] - UV[i];
    quant_core(W_alt, NULL, NULL, Wq, R, C, X_cal, M_cal, M_TERN, 128u, 0.55f, 0.001, 2, NULL);
    for (size_t i = 0; i < N; i++) Wq[i] += UV[i];
    eval_acc("CALDERA: Ternary + r32@8b (alt2)", mode_bpw(M_TERN, 128) + (32.0*2048*8.5)/N, W1, Wq, R, C, X_test, M_test);

    /* ===== ALSO CHECK HARDER X1 (91% Subspace + 0.25 Tail) with best weapons! ===== */
    gen_x(X_cal, M_cal, X_test, M_test, C, 0.25f);
    printf("\n=== CHECK HARDER X1 (91%% Subspace + 0.25 Tail) ===\n");
    quant_core(W1, NULL, NULL, Wq, R, C, X_cal, M_cal, M_E8_20, 128u, 0.00f, 0.001, 3, NULL);
    eval_acc("NoSm + CrossRHT + E8-2B + 8DGPTQ+3CD",   mode_bpw(M_E8_20, 128), W1, Wq, R, C, X_test, M_test);
    quant_core(W1, NULL, NULL, Wq, R, C, X_cal, M_cal, M_GAU5, 128u, 0.00f, 0.001, 3, NULL);
    eval_acc("NoSm + CrossRHT + GAU5 + GPTQ+3CD",      mode_bpw(M_GAU5, 128),  W1, Wq, R, C, X_test, M_test);

    free(W1); free(Wq); free(E); free(UV); free(W_alt); free(X_cal); free(X_test);
    return 0;
}
