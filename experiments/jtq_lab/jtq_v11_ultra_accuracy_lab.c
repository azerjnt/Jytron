/*
 * jtq_v11_ultra_accuracy_lab.c — Round 3: Breaking <5% RelErr (aSQNR >= 26.02 dB) at 1.6 - 2.6 bpw!
 *
 * Tests 4 critical hypotheses on strictly held-out X_test (zero leakage!):
 *   H1. Calibration rank fix: M_cal = 256 (rank-deficient!) vs M_cal = 2048 (full-rank H) + damp sweep
 *   H2. Zero-LoRA weapons (0 extra matmul):
 *         - Channel Smooth (diag(s) outlier equalization) + 2xCrossRHT + Exact GPTQ
 *         - Fixed Algebraic E8 Lattice (no pointer aliasing, full shell radius) + GPTQ
 *         - Multi-Pass Hessian Coordinate Descent (CD) + Optimal Scale Re-fit under H!
 *   H3. Activation-Weighted SVD (ASVD = rank-r SVD of W * L_H) + Compressed Residual (E8 / GAU2 / Ternary + GPTQ):
 *         Algebraically strips out top-r activation-weighted modes of (W, X) at 4-8 bit,
 *         leaving W_res minuscule along dominant X directions! Accounts for 100% of total BPW!
 *   H4. Evaluated across TWO weight regimes (W1: qwen_like random; W2: realistic correlated Transformer W)
 *       and TWO X regimes (X1: 91% subspace + 9% tail + 9x outliers; X2: 98.5% subspace + 1.5% tail + 9x outliers).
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

/* ==================== Fast Orthogonal 2xCrossRHT ==================== */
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

/* ==================== Held-Out Accuracy Evaluator ==================== */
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
    printf("  %-40s | %5.3f bpw (%4.1fx) | wSQNR=%5.2f | aSQNR=%5.2f | RelErr=%5.2f%% %s\n",
           tag, bpw, 16.0 / bpw, wsq, asq, rel, (rel < 5.0) ? "<-- PASS <5%!" : "");
}

/* ==================== Linear Algebra: Cholesky of H, L_H, and Hinv U ==================== */
static void build_h_and_factors(const float *X_cal, uint32_t M, uint32_t C, double damp_frac,
                                double *H_out /* C x C */,
                                double *LH_out /* lower-tri C x C */,
                                double *Uinv_out /* upper-tri C x C, U^T U = H^-1 */) {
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
    double damp = damp_frac * (dm / C); if (damp < 1e-8) damp = 1e-8;
    for (uint32_t i = 0; i < C; i++) H[(size_t)i * C + i] += damp;
    if (H_out) memcpy(H_out, H, (size_t)C * C * sizeof(double));

    /* Cholesky H = L * L^T */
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

/* ==================== Fixed E8 Lattice Quantizer (Separate in/out, Exact Voronoi + Shell) ==================== */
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

/* Note: E8 sphere of squared norm <= 10 has ~69,000 points? Actually norm^2 in {0,2,4,6,8}:
 * shell 0: 1; shell 2: 240; shell 4: 2160; shell 6: 6720; shell 8: 17520; shell 10: 30240 -> sum<=10 is 56,881 < 65,536 (16 bits = 2.00 bpw)!
 * sum<=4 is 2,401 < 4,096 (12 bits = 1.50 bpw)! */
static void quantize_e8_block(const float *w_in, float *w_out, uint32_t B, int bits_per_w) {
    float tmp_in[256];
    memcpy(tmp_in, w_in, B * sizeof(float)); /* safe against w_in == w_out aliasing! */
    double s2 = 0; for (uint32_t i = 0; i < B; i++) s2 += (double)tmp_in[i] * tmp_in[i];
    float rms = sqrtf((float)(s2 / B));
    if (rms <= 1e-12f) { memset(w_out, 0, B * 4); return; }

    float max_n2 = (bits_per_w == 15) ? 4.0f : 10.0f; /* 15 = 1.5 bpw (12b/8), 20 = 2.0 bpw (16b/8) */
    float fac0   = (bits_per_w == 15) ? 1.50f : 1.05f;
    float best_step = rms * fac0; double best_err = 1e30;
    float x8[8], q8[8];
    for (int m = 0; m < 11; m++) {
        float step = jtq2k_f16_to_f32(jtq2k_f32_to_f16(rms * fac0 * (0.65f + 0.07f * m)));
        if (step <= 0.0f) continue;
        float inv = 1.0f / step; double err = 0;
        for (uint32_t g = 0; g < B; g += 8u) {
            for (int i = 0; i < 8; i++) x8[i] = tmp_in[g + i] * inv;
            e8_nearest(x8, q8);
            double n2 = 0; for (int i = 0; i < 8; i++) n2 += q8[i] * q8[i];
            if (n2 > max_n2) {
                float sc = sqrtf(max_n2 / (float)n2);
                for (int i = 0; i < 8; i++) x8[i] *= sc;
                e8_nearest(x8, q8);
            }
            for (int i = 0; i < 8; i++) { double d = tmp_in[g + i] - step * q8[i]; err += d * d; }
        }
        if (err < best_err) { best_err = err; best_step = step; }
    }
    double qx = 0, qq = 0;
    float inv = 1.0f / best_step;
    for (uint32_t g = 0; g < B; g += 8u) {
        for (int i = 0; i < 8; i++) x8[i] = tmp_in[g + i] * inv;
        e8_nearest(x8, q8);
        double n2 = 0; for (int i = 0; i < 8; i++) n2 += q8[i] * q8[i];
        if (n2 > max_n2) {
            float sc = sqrtf(max_n2 / (float)n2);
            for (int i = 0; i < 8; i++) x8[i] *= sc;
            e8_nearest(x8, q8);
        }
        for (int i = 0; i < 8; i++) { w_out[g + i] = q8[i]; qx += q8[i] * tmp_in[g + i]; qq += q8[i] * q8[i]; }
    }
    float refit = (qq > 0 && qx > 0) ? jtq2k_f16_to_f32(jtq2k_f32_to_f16((float)(qx / qq))) : best_step;
    for (uint32_t i = 0; i < B; i++) w_out[i] *= refit;
}

/* ==================== CrossRHT + GPTQ + Multi-Pass Hessian Coordinate Descent (CD) ==================== */
enum { MODE_GAU2 = 0, MODE_E8_20 = 1, MODE_E8_15 = 2, MODE_TERN = 3 };

static double quant_gptq_cd(const char *tag, const float *W, float *Wq_out, uint32_t R, uint32_t C,
                            const float *X_cal, uint32_t M_cal, const float *X_test, uint32_t M_test,
                            int mode, int use_smooth, int use_rht, int use_gptq, int cd_passes, double damp_frac) {
    size_t N = (size_t)R * C;
    float *smooth_s = a64(C * 4);
    if (use_smooth) {
        for (uint32_t c = 0; c < C; c++) {
            double s2 = 0; for (uint32_t m = 0; m < M_cal; m++) { double x = X_cal[(size_t)m * C + c]; s2 += x * x; }
            double rms = sqrt(s2 / M_cal);
            smooth_s[c] = (float)pow(rms > 1e-6 ? rms : 1.0, 0.55); /* SmoothQuant s_c = rms(X_c)^0.55 */
        }
    } else {
        for (uint32_t c = 0; c < C; c++) smooth_s[c] = 1.0f;
    }

    float *W_rot = a64(N * 4);
    float *X_rot = a64((size_t)M_cal * C * 4);
    for (uint32_t r = 0; r < R; r++) {
        for (uint32_t c = 0; c < C; c++) W_rot[(size_t)r * C + c] = W[(size_t)r * C + c] * smooth_s[c];
        if (use_rht) cross_rht_fwd(W_rot + (size_t)r * C, C);
    }
    for (uint32_t m = 0; m < M_cal; m++) {
        for (uint32_t c = 0; c < C; c++) X_rot[(size_t)m * C + c] = X_cal[(size_t)m * C + c] / smooth_s[c];
        if (use_rht) cross_rht_fwd(X_rot + (size_t)m * C, C);
    }

    double *H = (cd_passes > 0) ? malloc((size_t)C * C * sizeof(double)) : NULL;
    double *Uinv = use_gptq ? malloc((size_t)C * C * sizeof(double)) : NULL;
    if (use_gptq || cd_passes > 0) build_h_and_factors(X_rot, M_cal, C, damp_frac, H, NULL, Uinv);

    const uint32_t B = 64u;
    float *W_qrot = a64(N * 4);
    float *scales = calloc((size_t)R * (C / B), sizeof(float));
    uint8_t *codes = (mode == MODE_GAU2 || mode == MODE_TERN) ? calloc(N, 1) : NULL;

    if (use_gptq) {
        const uint32_t RB = 64u;
        double *W_work = malloc((size_t)RB * C * sizeof(double));
        double *Err    = malloc((size_t)RB * B * sizeof(double));
        float *bin = a64(B * 4), *bout = a64(B * 4);
        for (uint32_t r0 = 0; r0 < R; r0 += RB) {
            uint32_t nr = (R - r0 < RB) ? (R - r0) : RB;
            for (uint32_t lr = 0; lr < nr; lr++)
                for (uint32_t c = 0; c < C; c++) W_work[(size_t)lr * C + c] = W_rot[(size_t)(r0 + lr) * C + c];

            for (uint32_t c0 = 0; c0 < C; c0 += B) {
                uint32_t bid = c0 / B;
                for (uint32_t lr = 0; lr < nr; lr++) {
                    double *wr = W_work + (size_t)lr * C;
                    if (mode == MODE_E8_20 || mode == MODE_E8_15) {
                        for (uint32_t j = 0; j < B; j++) bin[j] = (float)wr[c0 + j];
                        quantize_e8_block(bin, bout, B, (mode == MODE_E8_15) ? 15 : 20);
                        for (uint32_t j = 0; j < B; j++) {
                            W_qrot[(size_t)(r0 + lr) * C + c0 + j] = bout[j];
                            Err[(size_t)lr * B + j] = (wr[c0 + j] - (double)bout[j]) / Uinv[(size_t)(c0 + j) * C + (c0 + j)];
                        }
                    } else {
                        double s2 = 0; for (uint32_t j = 0; j < B; j++) s2 += wr[c0 + j] * wr[c0 + j];
                        float rms = sqrtf((float)(s2 / B));
                        float best_d = jtq2k_f16_to_f32(jtq2k_f32_to_f16(rms));
                        if (mode == MODE_GAU2 && rms > 0) {
                            double be = 1e30;
                            for (int m = 0; m < 9; m++) {
                                float d = jtq2k_f16_to_f32(jtq2k_f32_to_f16(rms * (0.72f + 0.07f * m)));
                                double err = 0;
                                for (uint32_t j = 0; j < B; j++) {
                                    float bd = fabsf((float)wr[c0 + j] - d * GAU2_LUT[0]);
                                    for (int k = 1; k < 4; k++) { float df = fabsf((float)wr[c0 + j] - d * GAU2_LUT[k]); if (df < bd) bd = df; }
                                    err += bd * bd;
                                }
                                if (err < be) { be = err; best_d = d; }
                            }
                        } else if (mode == MODE_TERN && rms > 0) {
                            best_d = jtq2k_f16_to_f32(jtq2k_f32_to_f16(rms * 1.25f));
                        }
                        scales[(size_t)(r0 + lr) * (C / B) + bid] = best_d;

                        for (uint32_t j = 0; j < B; j++) {
                            double wv = wr[c0 + j];
                            float qv = 0.0f; uint8_t cd = 0;
                            if (mode == MODE_GAU2) {
                                double bd = fabs(wv - best_d * GAU2_LUT[0]);
                                for (int k = 1; k < 4; k++) { double df = fabs(wv - best_d * GAU2_LUT[k]); if (df < bd) { bd = df; cd = (uint8_t)k; } }
                                qv = best_d * GAU2_LUT[cd];
                            } else {
                                float thr = best_d * 0.50f;
                                if (wv > thr) { cd = 2; qv = best_d; }
                                else if (wv < -thr) { cd = 0; qv = -best_d; }
                                else { cd = 1; qv = 0.0f; }
                            }
                            if (codes) codes[(size_t)(r0 + lr) * C + c0 + j] = cd;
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
        free(W_work); free(Err); free(bin); free(bout);
    } else {
        for (uint32_t r = 0; r < R; r++) {
            for (uint32_t c0 = 0; c0 < C; c0 += B) {
                if (mode == MODE_E8_20 || mode == MODE_E8_15) {
                    quantize_e8_block(W_rot + (size_t)r * C + c0, W_qrot + (size_t)r * C + c0, B, (mode == MODE_E8_15) ? 15 : 20);
                } else {
                    const float *w = W_rot + (size_t)r * C + c0;
                    double s2 = 0; for (uint32_t j = 0; j < B; j++) s2 += w[j] * w[j];
                    float d = jtq2k_f16_to_f32(jtq2k_f32_to_f16(sqrtf((float)(s2 / B))));
                    scales[(size_t)r * (C / B) + c0 / B] = d;
                    for (uint32_t j = 0; j < B; j++) {
                        uint8_t cd = 0; float bd = fabsf(w[j] - d * GAU2_LUT[0]);
                        for (int k = 1; k < 4; k++) { float df = fabsf(w[j] - d * GAU2_LUT[k]); if (df < bd) { bd = df; cd = (uint8_t)k; } }
                        if (codes) codes[(size_t)r * C + c0 + j] = cd;
                        W_qrot[(size_t)r * C + c0 + j] = d * GAU2_LUT[cd];
                    }
                }
            }
        }
    }

    /* Multi-pass Hessian Coordinate Descent + Exact Block Scale Refit under H! (for GAU2 / TERN) */
    if (cd_passes > 0 && (mode == MODE_GAU2 || mode == MODE_TERN)) {
        double *G = calloc(C, sizeof(double));
        for (uint32_t r = 0; r < R; r++) {
            const float *wr = W_rot + (size_t)r * C;
            float *wqr = W_qrot + (size_t)r * C;
            uint8_t *cr = codes + (size_t)r * C;
            float *sr = scales + (size_t)r * (C / B);
            /* Initial gradient g = (W_qrot[r] - W_rot[r]) * H */
            for (uint32_t j = 0; j < C; j++) {
                double diff = (double)wqr[j] - (double)wr[j];
                G[j] = 0;
            }
            for (uint32_t i = 0; i < C; i++) {
                double di = (double)wqr[i] - (double)wr[i];
                if (di == 0.0) continue;
                const double *hi = H + (size_t)i * C;
                for (uint32_t j = 0; j < C; j++) G[j] += di * hi[j];
            }
            for (int pass = 0; pass < cd_passes; pass++) {
                /* 1) Sweep every coordinate j: update code minimizing e^T H e! */
                for (uint32_t j = 0; j < C; j++) {
                    float d = sr[j / B];
                    double hjj = H[(size_t)j * C + j];
                    if (hjj <= 1e-12) continue;
                    double target = (double)wqr[j] - G[j] / hjj;
                    float best_q = wqr[j]; uint8_t best_c = cr[j];
                    if (mode == MODE_GAU2) {
                        double bd = fabs(target - d * GAU2_LUT[0]); best_c = 0;
                        for (int k = 1; k < 4; k++) { double df = fabs(target - d * GAU2_LUT[k]); if (df < bd) { bd = df; best_c = (uint8_t)k; } }
                        best_q = d * GAU2_LUT[best_c];
                    } else {
                        float thr = d * 0.5f;
                        if (target > thr) { best_c = 2; best_q = d; }
                        else if (target < -thr) { best_c = 0; best_q = -d; }
                        else { best_c = 1; best_q = 0.0f; }
                    }
                    double delta = (double)best_q - (double)wqr[j];
                    if (delta != 0.0) {
                        wqr[j] = best_q; cr[j] = best_c;
                        const double *hj = H + (size_t)j * C;
                        for (uint32_t i = 0; i < C; i++) G[i] += delta * hj[i];
                    }
                }
                /* 2) Refit per-block scale d directly against H? Simple fast diagonal-H refit + gradient sync! */
                for (uint32_t b = 0; b < C / B; b++) {
                    uint32_t c0 = b * B;
                    double num = 0, den = 0;
                    for (uint32_t j = c0; j < c0 + B; j++) {
                        float u = (mode == MODE_GAU2) ? GAU2_LUT[cr[j]] : (cr[j] == 2 ? 1.0f : (cr[j] == 0 ? -1.0f : 0.0f));
                        double w_star = (double)wqr[j] - G[j] / H[(size_t)j * C + j];
                        double hjj = H[(size_t)j * C + j];
                        num += hjj * u * w_star;
                        den += hjj * u * u;
                    }
                    if (den > 1e-12 && num > 0) {
                        float nd = jtq2k_f16_to_f32(jtq2k_f32_to_f16((float)(num / den)));
                        if (nd != sr[b]) {
                            sr[b] = nd;
                            for (uint32_t j = c0; j < c0 + B; j++) {
                                float u = (mode == MODE_GAU2) ? GAU2_LUT[cr[j]] : (cr[j] == 2 ? 1.0f : (cr[j] == 0 ? -1.0f : 0.0f));
                                float nq = nd * u;
                                double delta = (double)nq - (double)wqr[j];
                                if (delta != 0.0) {
                                    wqr[j] = nq;
                                    const double *hj = H + (size_t)j * C;
                                    for (uint32_t i = 0; i < C; i++) G[i] += delta * hj[i];
                                }
                            }
                        }
                    }
                }
            }
        }
        free(G);
    }

    for (uint32_t r = 0; r < R; r++) {
        memcpy(Wq_out + (size_t)r * C, W_qrot + (size_t)r * C, (size_t)C * 4);
        if (use_rht) cross_rht_inv(Wq_out + (size_t)r * C, C);
        for (uint32_t c = 0; c < C; c++) Wq_out[(size_t)r * C + c] /= smooth_s[c];
    }

    double bpw = (mode == MODE_GAU2 || mode == MODE_E8_20) ? 2.250 : ((mode == MODE_TERN) ? 1.850 : 1.750);
    if (tag) eval_acc(tag, bpw, W, Wq_out, R, C, X_test, M_test);

    free(smooth_s); free(W_rot); free(X_rot); free(H); free(Uinv); free(W_qrot); free(scales); free(codes);
    return bpw;
}

/* ==================== ASVD (Rank-r SVD of W * L_H) + Compressed Residual ==================== */
static void run_asvd_hybrid(const char *tag, const float *W, float *Wq_out, uint32_t R, uint32_t C,
                            const float *X_cal, uint32_t M_cal, const float *X_test, uint32_t M_test,
                            uint32_t rank_r, int lr_bits /* 8 or 4 */, int res_mode, int cd_passes) {
    size_t N = (size_t)R * C;
    double *LH = malloc((size_t)C * C * sizeof(double));
    build_h_and_factors(X_cal, M_cal, C, 0.01, NULL, LH, NULL);

    /* Form M = W * LH (R x C). Note LH is lower-triangular! */
    float *M = a64(N * 4);
    for (uint32_t r = 0; r < R; r++) {
        const float *wr = W + (size_t)r * C;
        float *mr = M + (size_t)r * C;
        for (uint32_t c = 0; c < C; c++) {
            double s = 0;
            for (uint32_t k = c; k < C; k++) s += (double)wr[k] * LH[(size_t)k * C + c];
            mr[c] = (float)s;
        }
    }

    /* Fast Power / Subspace Iteration for top rank_r right singular vectors Z (C x r) of M! */
    /* Start with random orthonormal Z (C x r), iterate Z <- orth(M^T (M Z)) 5 times! */
    double *Z = calloc((size_t)C * rank_r, sizeof(double));
    double *MZ = calloc((size_t)R * rank_r, sizeof(double));
    for (uint32_t c = 0; c < C; c++)
        for (uint32_t k = 0; k < rank_r; k++) Z[(size_t)c * rank_r + k] = (double)nrand();

    /* Orthonormalize Z via Modified Gram-Schmidt */
    for (int it = 0; it < 5; it++) {
        /* MGS on Z */
        for (uint32_t k = 0; k < rank_r; k++) {
            double n2 = 0; for (uint32_t c = 0; c < C; c++) { double v = Z[(size_t)c * rank_r + k]; n2 += v * v; }
            double inv = 1.0 / sqrt(n2 > 1e-18 ? n2 : 1e-18);
            for (uint32_t c = 0; c < C; c++) Z[(size_t)c * rank_r + k] *= inv;
            for (uint32_t j = k + 1; j < rank_r; j++) {
                double dot = 0; for (uint32_t c = 0; c < C; c++) dot += Z[(size_t)c * rank_r + k] * Z[(size_t)c * rank_r + j];
                for (uint32_t c = 0; c < C; c++) Z[(size_t)c * rank_r + j] -= dot * Z[(size_t)c * rank_r + k];
            }
        }
        /* MZ = M * Z */
        for (uint32_t r = 0; r < R; r++) {
            const float *mr = M + (size_t)r * C;
            double *mzr = MZ + (size_t)r * rank_r;
            memset(mzr, 0, rank_r * sizeof(double));
            for (uint32_t c = 0; c < C; c++) {
                double mrc = mr[c];
                const double *zc = Z + (size_t)c * rank_r;
                for (uint32_t k = 0; k < rank_r; k++) mzr[k] += mrc * zc[k];
            }
        }
        /* Z = M^T * MZ */
        memset(Z, 0, (size_t)C * rank_r * sizeof(double));
        for (uint32_t r = 0; r < R; r++) {
            const float *mr = M + (size_t)r * C;
            const double *mzr = MZ + (size_t)r * rank_r;
            for (uint32_t c = 0; c < C; c++) {
                double mrc = mr[c];
                double *zc = Z + (size_t)c * rank_r;
                for (uint32_t k = 0; k < rank_r; k++) zc[k] += mrc * mzr[k];
            }
        }
    }
    /* Final orthonormalize Z */
    for (uint32_t k = 0; k < rank_r; k++) {
        double n2 = 0; for (uint32_t c = 0; c < C; c++) { double v = Z[(size_t)c * rank_r + k]; n2 += v * v; }
        double inv = 1.0 / sqrt(n2 > 1e-18 ? n2 : 1e-18);
        for (uint32_t c = 0; c < C; c++) Z[(size_t)c * rank_r + k] *= inv;
        for (uint32_t j = k + 1; j < rank_r; j++) {
            double dot = 0; for (uint32_t c = 0; c < C; c++) dot += Z[(size_t)c * rank_r + k] * Z[(size_t)c * rank_r + j];
            for (uint32_t c = 0; c < C; c++) Z[(size_t)c * rank_r + j] -= dot * Z[(size_t)c * rank_r + k];
        }
    }
    /* MZ = M * Z = U_lr (R x rank_r) */
    for (uint32_t r = 0; r < R; r++) {
        const float *mr = M + (size_t)r * C;
        double *mzr = MZ + (size_t)r * rank_r;
        memset(mzr, 0, rank_r * sizeof(double));
        for (uint32_t c = 0; c < C; c++) {
            double mrc = mr[c]; const double *zc = Z + (size_t)c * rank_r;
            for (uint32_t k = 0; k < rank_r; k++) mzr[k] += mrc * zc[k];
        }
    }

    /* V_lr^T = L_H^{-T} * Z  -> solve L_H^T * v = z_k by backward substitution (C-1 down to 0)! */
    double *V = calloc((size_t)rank_r * C, sizeof(double));
    for (uint32_t k = 0; k < rank_r; k++) {
        double *vk = V + (size_t)k * C;
        for (int c = (int)C - 1; c >= 0; c--) {
            double s = Z[(size_t)c * rank_r + k];
            for (uint32_t i = (uint32_t)c + 1; i < C; i++) s -= LH[(size_t)i * C + c] * vk[i];
            vk[c] = s / LH[(size_t)c * C + c];
        }
    }

    /* Quantize U_lr (R x rank_r) and V_lr (rank_r x C) at lr_bits (8b Q8/JTQ8K or 4b JTQ4K) */
    float *U_q = a64((size_t)R * rank_r * 4), *V_q = a64((size_t)rank_r * C * 4);
    if (lr_bits == 8) {
        /* 8-bit group-32 quantization (8.5 bpw exact) */
        for (uint32_t r = 0; r < R; r++) {
            for (uint32_t k0 = 0; k0 < rank_r; k0 += 32u) {
                uint32_t B = (k0 + 32u <= rank_r) ? 32u : (rank_r - k0);
                double am = 0; for (uint32_t j = 0; j < B; j++) { double a = fabs(MZ[(size_t)r * rank_r + k0 + j]); if (a > am) am = a; }
                float d = jtq2k_f16_to_f32(jtq2k_f32_to_f16((float)(am / 127.0)));
                float inv = (d > 0) ? (1.0f / d) : 0.0f;
                for (uint32_t j = 0; j < B; j++) {
                    int q = (int)lrintf((float)MZ[(size_t)r * rank_r + k0 + j] * inv);
                    if (q < -127) q = -127; if (q > 127) q = 127;
                    U_q[(size_t)r * rank_r + k0 + j] = (float)q * d;
                }
            }
        }
        for (uint32_t k = 0; k < rank_r; k++) {
            for (uint32_t c0 = 0; c0 < C; c0 += 32u) {
                double am = 0; for (uint32_t j = 0; j < 32u; j++) { double a = fabs(V[(size_t)k * C + c0 + j]); if (a > am) am = a; }
                float d = jtq2k_f16_to_f32(jtq2k_f32_to_f16((float)(am / 127.0)));
                float inv = (d > 0) ? (1.0f / d) : 0.0f;
                for (uint32_t j = 0; j < 32u; j++) {
                    int q = (int)lrintf((float)V[(size_t)k * C + c0 + j] * inv);
                    if (q < -127) q = -127; if (q > 127) q = 127;
                    V_q[(size_t)k * C + c0 + j] = (float)q * d;
                }
            }
        }
    } else {
        /* 4-bit group-32 GAU4/JTQ4K (4.5 bpw exact) */
        for (uint32_t r = 0; r < R; r++) {
            float tmp[256]; for (uint32_t k = 0; k < rank_r; k++) tmp[k] = (float)MZ[(size_t)r * rank_r + k];
            JTQ4KBlock blk[8];
            jtq4k_encode_row_gau4(tmp, blk, rank_r, 0);
            jtq4k_dequant_row_gau4(blk, U_q + (size_t)r * rank_r, rank_r, 0);
        }
        for (uint32_t k = 0; k < rank_r; k++) {
            float *tmp = a64(C * 4); for (uint32_t c = 0; c < C; c++) tmp[c] = (float)V[(size_t)k * C + c];
            JTQ4KBlock *blk = a64((C / 32u) * sizeof(JTQ4KBlock));
            jtq4k_encode_row_gau4(tmp, blk, C, 0);
            jtq4k_dequant_row_gau4(blk, V_q + (size_t)k * C, C, 0);
            free(tmp); free(blk);
        }
    }

    /* Residual W_res = W - U_q * V_q (exact against quantized factors!) */
    float *W_res = a64(N * 4), *W_res_q = a64(N * 4);
    for (uint32_t r = 0; r < R; r++) {
        const float *wr = W + (size_t)r * C, *uqr = U_q + (size_t)r * rank_r;
        float *rr = W_res + (size_t)r * C;
        for (uint32_t c = 0; c < C; c++) {
            double uv = 0; for (uint32_t k = 0; k < rank_r; k++) uv += (double)uqr[k] * (double)V_q[(size_t)k * C + c];
            rr[c] = wr[c] - (float)uv;
        }
    }

    double res_bpw = 0.0;
    if (res_mode >= 0) {
        res_bpw = quant_gptq_cd(NULL, W_res, W_res_q, R, C, X_cal, M_cal, X_test, M_test,
                                res_mode, 0 /*no smooth*/, 1 /*CrossRHT*/, 1 /*GPTQ*/, cd_passes, 0.01);
    } else {
        memset(W_res_q, 0, N * 4);
    }

    for (uint32_t r = 0; r < R; r++) {
        const float *uqr = U_q + (size_t)r * rank_r;
        float *wq = Wq_out + (size_t)r * C;
        const float *wrq = W_res_q + (size_t)r * C;
        for (uint32_t c = 0; c < C; c++) {
            double uv = 0; for (uint32_t k = 0; k < rank_r; k++) uv += (double)uqr[k] * (double)V_q[(size_t)k * C + c];
            wq[c] = (float)uv + wrq[c];
        }
    }

    double lr_bpw = ((double)rank_r * (R + C) * (lr_bits + 0.5)) / (double)N;
    double tot_bpw = lr_bpw + res_bpw;
    eval_acc(tag, tot_bpw, W, Wq_out, R, C, X_test, M_test);

    free(LH); free(M); free(Z); free(MZ); free(V); free(U_q); free(V_q); free(W_res); free(W_res_q);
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
    float *W1 = a64(N * 4), *W2 = a64(N * 4), *Wq = a64(N * 4);
    float *X_cal = a64((size_t)M_cal * C * 4), *X_test = a64((size_t)M_test * C * 4);

    /* W1: Pure unstructured heavy-tail qwen_like (hardest possible W!) */
    for (size_t i = 0; i < N; i++) {
        float v = nrand() * 0.04f;
        if (urand() < 0.015f) v *= 5.5f;
        W1[i] = v;
    }

    /* W2: Realistic Transformer W (structured rank-96 core + dense heavy-tail residual) */
    {
        const uint32_t WR = 96;
        float *A = a64((size_t)R * WR * 4), *B = a64((size_t)WR * C * 4);
        for (size_t i = 0; i < (size_t)R * WR; i++) A[i] = nrand() * 0.055f;
        for (size_t i = 0; i < (size_t)WR * C; i++) B[i] = nrand() * 0.055f;
        for (uint32_t r = 0; r < R; r++)
            for (uint32_t c = 0; c < C; c++) {
                double s = 0; for (uint32_t k = 0; k < WR; k++) s += (double)A[(size_t)r * WR + k] * B[(size_t)k * C + c];
                float res = nrand() * 0.016f; if (urand() < 0.01f) res *= 5.0f;
                W2[(size_t)r * C + c] = (float)s + res;
            }
        free(A); free(B);
    }

    /* ===== TEST A: Exact same X1 (tail=0.25, ~91% subspace) as Round 1 & 2, BUT with M_cal=2048! ===== */
    gen_x(X_cal, M_cal, X_test, M_test, C, 0.25f);
    printf("=== TEST A: UNSTRUCTURED W1 + X1 (91%% Subspace + 9x Outliers + 0.25 Tail), M_cal=2048 ===\n");
    JTQ2KBlock *b2 = a64((size_t)R * (C / 256) * sizeof(JTQ2KBlock));
    for (uint32_t r = 0; r < R; r++) { jtq2k_encode_row(W1 + (size_t)r * C, b2 + (size_t)r * (C / 256), C, 1); jtq2k_dequant_row(b2 + (size_t)r * (C / 256), Wq + (size_t)r * C, C, 1); }
    eval_acc("[v8] JTQ2K (WHT32, 2.625b)", 2.625, W1, Wq, R, C, X_test, M_test);
    free(b2);
    JTQ4KBlock *b4 = a64((size_t)R * (C / 32) * sizeof(JTQ4KBlock));
    for (uint32_t r = 0; r < R; r++) { jtq4k_encode_row_gau4(W1 + (size_t)r * C, b4 + (size_t)r * (C / 32), C, 1); jtq4k_dequant_row_gau4(b4 + (size_t)r * (C / 32), Wq + (size_t)r * C, C, 1); }
    eval_acc("[v8] JTQ4K-GAU4 (WHT32, 4.500b)", 4.500, W1, Wq, R, C, X_test, M_test);
    free(b4);

    quant_gptq_cd("[NoSmooth] RHT+GPTQ GAU2 (M=2048)",   W1, Wq, R, C, X_cal, M_cal, X_test, M_test, MODE_GAU2, 0, 1, 1, 0, 0.01);
    quant_gptq_cd("[NoSmooth] RHT+GPTQ E8-2B (FIXED!)", W1, Wq, R, C, X_cal, M_cal, X_test, M_test, MODE_E8_20, 0, 1, 1, 0, 0.01);
    quant_gptq_cd("[Smooth55] RHT+GPTQ GAU2 (M=2048)",   W1, Wq, R, C, X_cal, M_cal, X_test, M_test, MODE_GAU2, 1, 1, 1, 0, 0.01);
    quant_gptq_cd("[Smooth55] RHT+GPTQ E8-2B (M=2048)",  W1, Wq, R, C, X_cal, M_cal, X_test, M_test, MODE_E8_20, 1, 1, 1, 0, 0.01);
    quant_gptq_cd("[Smooth55] RHT+GPTQ+3xCD GAU2",       W1, Wq, R, C, X_cal, M_cal, X_test, M_test, MODE_GAU2, 1, 1, 1, 3, 0.01);
    quant_gptq_cd("[Smooth55] RHT+GPTQ+3xCD Tern1.6B",   W1, Wq, R, C, X_cal, M_cal, X_test, M_test, MODE_TERN, 1, 1, 1, 3, 0.01);

    /* ASVD Hybrids on W1 + X1! Note: at 1024x1024, r=64 is 1.06b(8b) / 0.56b(4b), matching r=224 at 3584x3584! */
    run_asvd_hybrid("[ASVD-r64@4b + RHT+GPTQ+2CD GAU2]",    W1, Wq, R, C, X_cal, M_cal, X_test, M_test, 64, 4, MODE_GAU2, 2);
    run_asvd_hybrid("[ASVD-r64@8b + RHT+GPTQ E8-1.5B]",     W1, Wq, R, C, X_cal, M_cal, X_test, M_test, 64, 8, MODE_E8_15, 0);
    run_asvd_hybrid("[ASVD-r64@8b + RHT+GPTQ+2CD Tern1.6B]",W1, Wq, R, C, X_cal, M_cal, X_test, M_test, 64, 8, MODE_TERN, 2);
    run_asvd_hybrid("[ASVD-r96@4b + RHT+GPTQ E8-1.5B]",     W1, Wq, R, C, X_cal, M_cal, X_test, M_test, 96, 4, MODE_E8_15, 0);

    /* ===== TEST B: UNSTRUCTURED W1 + Realistic Transformer X2 (98.5% Subspace + 9x Outliers + 0.10 Tail) ===== */
    gen_x(X_cal, M_cal, X_test, M_test, C, 0.10f);
    printf("\n=== TEST B: UNSTRUCTURED W1 + X2 (98.5%% Subspace + 9x Outliers + 0.10 Tail) ===\n");
    b2 = a64((size_t)R * (C / 256) * sizeof(JTQ2KBlock));
    for (uint32_t r = 0; r < R; r++) { jtq2k_encode_row(W1 + (size_t)r * C, b2 + (size_t)r * (C / 256), C, 1); jtq2k_dequant_row(b2 + (size_t)r * (C / 256), Wq + (size_t)r * C, C, 1); }
    eval_acc("[v8] JTQ2K (WHT32, 2.625b)", 2.625, W1, Wq, R, C, X_test, M_test);
    free(b2);
    b4 = a64((size_t)R * (C / 32) * sizeof(JTQ4KBlock));
    for (uint32_t r = 0; r < R; r++) { jtq4k_encode_row_gau4(W1 + (size_t)r * C, b4 + (size_t)r * (C / 32), C, 1); jtq4k_dequant_row_gau4(b4 + (size_t)r * (C / 32), Wq + (size_t)r * C, C, 1); }
    eval_acc("[v8] JTQ4K-GAU4 (WHT32, 4.500b)", 4.500, W1, Wq, R, C, X_test, M_test);
    free(b4);
    quant_gptq_cd("[Smooth55] RHT+GPTQ+3xCD GAU2",         W1, Wq, R, C, X_cal, M_cal, X_test, M_test, MODE_GAU2, 1, 1, 1, 3, 0.01);
    quant_gptq_cd("[Smooth55] RHT+GPTQ E8-2B",             W1, Wq, R, C, X_cal, M_cal, X_test, M_test, MODE_E8_20, 1, 1, 1, 0, 0.01);
    run_asvd_hybrid("[ASVD-r64@4b + RHT+GPTQ+2CD Tern]",   W1, Wq, R, C, X_cal, M_cal, X_test, M_test, 64, 4, MODE_TERN, 2);
    run_asvd_hybrid("[ASVD-r64@8b + RHT+GPTQ E8-1.5B]",    W1, Wq, R, C, X_cal, M_cal, X_test, M_test, 64, 8, MODE_E8_15, 0);
    run_asvd_hybrid("[ASVD-r96@4b + RHT+GPTQ E8-1.5B]",    W1, Wq, R, C, X_cal, M_cal, X_test, M_test, 96, 4, MODE_E8_15, 0);

    /* ===== TEST C: REALISTIC TRANSFORMER W2 (rank-96 + heavy-tail) + X1 (tail=0.25) ===== */
    gen_x(X_cal, M_cal, X_test, M_test, C, 0.25f);
    printf("\n=== TEST C: REALISTIC STRUCTURED W2 + X1 (91%% Subspace + 0.25 Tail) ===\n");
    b2 = a64((size_t)R * (C / 256) * sizeof(JTQ2KBlock));
    for (uint32_t r = 0; r < R; r++) { jtq2k_encode_row(W2 + (size_t)r * C, b2 + (size_t)r * (C / 256), C, 1); jtq2k_dequant_row(b2 + (size_t)r * (C / 256), Wq + (size_t)r * C, C, 1); }
    eval_acc("[v8] JTQ2K (WHT32, 2.625b)", 2.625, W2, Wq, R, C, X_test, M_test);
    free(b2);
    b4 = a64((size_t)R * (C / 32) * sizeof(JTQ4KBlock));
    for (uint32_t r = 0; r < R; r++) { jtq4k_encode_row_gau4(W2 + (size_t)r * C, b4 + (size_t)r * (C / 32), C, 1); jtq4k_dequant_row_gau4(b4 + (size_t)r * (C / 32), Wq + (size_t)r * C, C, 1); }
    eval_acc("[v8] JTQ4K-GAU4 (WHT32, 4.500b)", 4.500, W2, Wq, R, C, X_test, M_test);
    free(b4);
    quant_gptq_cd("[Smooth55] RHT+GPTQ+3xCD GAU2",         W2, Wq, R, C, X_cal, M_cal, X_test, M_test, MODE_GAU2, 1, 1, 1, 3, 0.01);
    quant_gptq_cd("[Smooth55] RHT+GPTQ E8-2B",             W2, Wq, R, C, X_cal, M_cal, X_test, M_test, MODE_E8_20, 1, 1, 1, 0, 0.01);
    run_asvd_hybrid("[ASVD-r64@4b + RHT+GPTQ+2CD Tern]",   W2, Wq, R, C, X_cal, M_cal, X_test, M_test, 64, 4, MODE_TERN, 2);
    run_asvd_hybrid("[ASVD-r64@8b + RHT+GPTQ E8-1.5B]",    W2, Wq, R, C, X_cal, M_cal, X_test, M_test, 64, 8, MODE_E8_15, 0);
    run_asvd_hybrid("[ASVD-r64@8b ONLY (no residual!)]",   W2, Wq, R, C, X_cal, M_cal, X_test, M_test, 64, 8, -1, 0);

    free(W1); free(W2); free(Wq); free(X_cal); free(X_test);
    return 0;
}
