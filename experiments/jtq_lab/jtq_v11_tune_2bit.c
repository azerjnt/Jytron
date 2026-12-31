/*
 * jtq_v11_tune_2bit.c — Round 5: Pushing 2.125 - 2.458 bpw well below 5% RelErr (target <4%!)
 *
 * Tests:
 *   1. Marchenko-Pastur dampening sweep (0.005, 0.01, 0.02, 0.04, 0.08) with M_cal=2048
 *   2. Exact 2-bit GAU2 (B=128 -> 2.125 bpw, 7.5x; B=64 -> 2.250 bpw, 7.1x) + 6x Hessian CD
 *   3. Sal1.5% outlier-column split (+0.09 bpw) + CrossRHT + GAU2 + GPTQ + 6xCD (~2.22 - 2.34 bpw)
 *   4. Monotone-checked 8D E8-2B GPTQ + CD (never allows off-diagonal overshoot!)
 *   5. NoSm + CrossRHT + GAU5 (B=128 -> 2.458 bpw, 6.5x) across both W1 and W2!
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
static const float GAU5_LUT[5] = {-1.7241f, -0.7646f, 0.0f, 0.7646f, 1.7241f};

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
    printf("  %-44s | %5.3f bpw (%4.1fx) | wSQNR=%5.2f | aSQNR=%5.2f | RelErr=%5.2f%% %s\n",
           tag, bpw, 16.0 / bpw, wsq, asq, rel, (rel < 5.0) ? "<-- PASS <5%!" : "");
}

static void build_h(const float *X_cal, uint32_t M, uint32_t C, double damp_frac,
                    double *H_out, double *Uinv_out) {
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

    if (Uinv_out) {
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
        free(L); free(Linv);
    }
    free(H);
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
        n2 = 0; for (int i = 0; i < 8; i++) n2 += q8[i] * q8[i];
        if (n2 > max_n2) {
            for (int i = 0; i < 8; i++) x8[i] *= 0.90f;
            e8_nearest(x8, q8);
        }
    }
    for (int i = 0; i < 8; i++) q_out[i] = q8[i];
}

enum { T_GAU2 = 0, T_GAU5 = 1, T_E8_20 = 2 };

static void run_tuned(const char *tag, const float *W, float *Wq_out, uint32_t R, uint32_t C,
                      const float *X_cal, uint32_t M_cal, const float *X_test, uint32_t M_test,
                      int mode, uint32_t B, int sal_cols, double damp_frac, int cd_passes) {
    size_t N = (size_t)R * C;
    uint8_t *is_sal = calloc(C, 1);
    float *W_clean = a64(N * 4), *W_sal = calloc(N, sizeof(float));
    memcpy(W_clean, W, N * 4);
    if (sal_cols > 0) {
        double *ce = calloc(C, sizeof(double));
        for (uint32_t m = 0; m < M_cal; m++) {
            const float *x = X_cal + (size_t)m * C;
            for (uint32_t c = 0; c < C; c++) ce[c] += (double)x[c] * x[c];
        }
        for (int k = 0; k < sal_cols; k++) {
            uint32_t bc = 0; double bv = -1.0;
            for (uint32_t c = 0; c < C; c++) if (!is_sal[c] && ce[c] > bv) { bv = ce[c]; bc = c; }
            is_sal[bc] = 1;
        }
        free(ce);
        for (uint32_t r = 0; r < R; r++) {
            float am = 0;
            for (uint32_t c = 0; c < C; c++) if (is_sal[c]) { float a = fabsf(W_clean[(size_t)r * C + c]); if (a > am) am = a; }
            float d = jtq2k_f16_to_f32(jtq2k_f32_to_f16(am / 127.0f)), inv = (d > 0) ? 1.0f / d : 0.0f;
            for (uint32_t c = 0; c < C; c++) if (is_sal[c]) {
                int q = (int)lrintf(W_clean[(size_t)r * C + c] * inv);
                if (q < -127) { q = -127; }
                if (q > 127) { q = 127; }
                W_sal[(size_t)r * C + c] = (float)q * d;
                W_clean[(size_t)r * C + c] = 0.0f;
            }
        }
    }

    float *W_rot = a64(N * 4), *X_rot = a64((size_t)M_cal * C * 4);
    memcpy(W_rot, W_clean, N * 4);
    memcpy(X_rot, X_cal, (size_t)M_cal * C * 4);
    for (uint32_t r = 0; r < R; r++) cross_rht_fwd(W_rot + (size_t)r * C, C);
    for (uint32_t m = 0; m < M_cal; m++) cross_rht_fwd(X_rot + (size_t)m * C, C);

    double *H = malloc((size_t)C * C * sizeof(double));
    double *Uinv = malloc((size_t)C * C * sizeof(double));
    build_h(X_rot, M_cal, C, damp_frac, H, Uinv);

    float *W_qrot = a64(N * 4), *scales = calloc((size_t)R * (C / B), sizeof(float)), *unit_q = malloc(N * sizeof(float));
    const uint32_t RB = 64u;
    double *W_work = malloc((size_t)RB * C * sizeof(double)), *Err = malloc((size_t)RB * B * sizeof(double));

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

                if (mode == T_E8_20) {
                    /* Block-level E8 scale search + whole-block E8 quantization (lazy GPTQ every B!) */
                    double be = 1e30;
                    for (int m = 0; m < 9; m++) {
                        float step = jtq2k_f16_to_f32(jtq2k_f32_to_f16(rms * (0.72f + 0.08f * m)));
                        if (step <= 1e-9f) continue;
                        double err = 0;
                        for (uint32_t g = 0; g < B; g += 8u) {
                            double tgt[8]; for (int i = 0; i < 8; i++) tgt[i] = wr[c0 + g + i];
                            float q8[8]; e8_snap_capped(tgt, step, 10.0f, q8);
                            for (int i = 0; i < 8; i++) { double d = tgt[i] - step * q8[i]; err += d * d; }
                        }
                        if (err < be) { be = err; best_d = step; }
                    }
                    scales[(size_t)(r0 + lr) * (C / B) + bid] = best_d;
                    for (uint32_t g = 0; g < B; g += 8u) {
                        double tgt[8]; for (int i = 0; i < 8; i++) tgt[i] = wr[c0 + g + i];
                        float q8[8]; e8_snap_capped(tgt, best_d, 10.0f, q8);
                        for (int i = 0; i < 8; i++) {
                            float qv = best_d * q8[i];
                            unit_q[(size_t)(r0 + lr) * C + c0 + g + i] = q8[i];
                            W_qrot[(size_t)(r0 + lr) * C + c0 + g + i] = qv;
                            Err[(size_t)lr * B + g + i] = (wr[c0 + g + i] - (double)qv) / Uinv[(size_t)(c0 + g + i) * C + (c0 + g + i)];
                        }
                    }
                } else {
                    const float *lut = (mode == T_GAU5) ? GAU5_LUT : GAU2_LUT;
                    int K = (mode == T_GAU5) ? 5 : 4;
                    if (rms > 0) {
                        double be = 1e30;
                        for (int m = 0; m < 11; m++) {
                            float d = jtq2k_f16_to_f32(jtq2k_f32_to_f16(rms * (0.68f + 0.06f * m)));
                            double err = 0;
                            for (uint32_t j = 0; j < B; j++) {
                                float bd = fabsf((float)wr[c0 + j] - d * lut[0]);
                                for (int k = 1; k < K; k++) { float df = fabsf((float)wr[c0 + j] - d * lut[k]); if (df < bd) bd = df; }
                                err += bd * bd;
                            }
                            if (err < be) { be = err; best_d = d; }
                        }
                    }
                    scales[(size_t)(r0 + lr) * (C / B) + bid] = best_d;
                    for (uint32_t j = 0; j < B; j++) {
                        double wv = wr[c0 + j];
                        int cd = 0; double bd = fabs(wv - best_d * lut[0]);
                        for (int k = 1; k < K; k++) { double df = fabs(wv - best_d * lut[k]); if (df < bd) { bd = df; cd = k; } }
                        float uq = lut[cd], qv = best_d * uq;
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

    /* Exact Hessian Coordinate Descent (with monotone quadratic energy check for E8!) */
    if (cd_passes > 0) {
        double *G = calloc(C, sizeof(double));
        for (uint32_t r = 0; r < R; r++) {
            const float *wr = W_rot + (size_t)r * C;
            float *wqr = W_qrot + (size_t)r * C, *uqr = unit_q + (size_t)r * C, *sr = scales + (size_t)r * (C / B);
            memset(G, 0, C * sizeof(double));
            for (uint32_t i = 0; i < C; i++) {
                double di = (double)wqr[i] - (double)wr[i];
                if (di == 0.0) continue;
                const double *hi = H + (size_t)i * C;
                for (uint32_t j = 0; j < C; j++) G[j] += di * hi[j];
            }
            for (int pass = 0; pass < cd_passes; pass++) {
                if (mode == T_E8_20) {
                    for (uint32_t g = 0; g < C; g += 8u) {
                        float step = sr[g / B];
                        double tgt[8];
                        for (int i = 0; i < 8; i++) tgt[i] = (double)wqr[g + i] - G[g + i] / H[(size_t)(g + i) * C + (g + i)];
                        float q8[8]; e8_snap_capped(tgt, step, 10.0f, q8);
                        /* Exact quadratic change: dQ = sum_i delta_i * G_{g+i} + 0.5 * delta^T H_gg delta! Only accept if dQ < 0! */
                        double delta[8], dQ = 0.0;
                        for (int i = 0; i < 8; i++) {
                            delta[i] = (double)(step * q8[i]) - (double)wqr[g + i];
                            dQ += delta[i] * G[g + i];
                        }
                        for (int i = 0; i < 8; i++)
                            for (int j = 0; j < 8; j++)
                                dQ += 0.5 * delta[i] * H[(size_t)(g + i) * C + (g + j)] * delta[j];
                        if (dQ < -1e-12) {
                            for (int i = 0; i < 8; i++) if (delta[i] != 0.0) {
                                uqr[g + i] = q8[i]; wqr[g + i] = step * q8[i];
                                const double *hi = H + (size_t)(g + i) * C;
                                for (uint32_t k = 0; k < C; k++) G[k] += delta[i] * hi[k];
                            }
                        }
                    }
                } else {
                    const float *lut = (mode == T_GAU5) ? GAU5_LUT : GAU2_LUT;
                    int K = (mode == T_GAU5) ? 5 : 4;
                    for (uint32_t j = 0; j < C; j++) {
                        float d = sr[j / B];
                        double hjj = H[(size_t)j * C + j];
                        double tgt = (double)wqr[j] - G[j] / hjj;
                        int cd = 0; double bd = fabs(tgt - d * lut[0]);
                        for (int k = 1; k < K; k++) { double df = fabs(tgt - d * lut[k]); if (df < bd) { bd = df; cd = k; } }
                        float nq = d * lut[cd];
                        double delta = (double)nq - (double)wqr[j];
                        if (delta != 0.0) {
                            uqr[j] = lut[cd]; wqr[j] = nq;
                            const double *hj = H + (size_t)j * C;
                            for (uint32_t k = 0; k < C; k++) G[k] += delta * hj[k];
                        }
                    }
                }
                for (uint32_t b = 0; b < C / B; b++) {
                    uint32_t c0 = b * B; double num = 0, den = 0;
                    for (uint32_t j = c0; j < c0 + B; j++) {
                        double hjj = H[(size_t)j * C + j], ws = (double)wqr[j] - G[j] / hjj;
                        num += hjj * (double)uqr[j] * ws; den += hjj * (double)uqr[j] * (double)uqr[j];
                    }
                    if (den > 1e-12 && num > 0) {
                        float nd = jtq2k_f16_to_f32(jtq2k_f32_to_f16((float)(num / den)));
                        if (nd != sr[b]) {
                            double dQ = 0;
                            for (uint32_t j = c0; j < c0 + B; j++) {
                                double d = (double)(nd * uqr[j]) - (double)wqr[j];
                                dQ += d * G[j] + 0.5 * d * d * H[(size_t)j * C + j];
                            }
                            if (dQ < 0.0) {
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
        }
        free(G);
    }

    for (uint32_t r = 0; r < R; r++) {
        memcpy(Wq_out + (size_t)r * C, W_qrot + (size_t)r * C, (size_t)C * 4);
        cross_rht_inv(Wq_out + (size_t)r * C, C);
        for (uint32_t c = 0; c < C; c++) Wq_out[(size_t)r * C + c] += W_sal[(size_t)r * C + c];
    }

    double base = (mode == T_GAU5) ? 2.333 : 2.000;
    double sal_f = (double)sal_cols / (double)C;
    double bpw = (1.0 - sal_f) * (base + 16.0 / (double)B) + sal_f * 8.5;
    eval_acc(tag, bpw, W, Wq_out, R, C, X_test, M_test);

    free(is_sal); free(W_clean); free(W_sal); free(W_rot); free(X_rot);
    free(H); free(Uinv); free(W_qrot); free(scales); free(unit_q);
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

    for (size_t i = 0; i < N; i++) { float v = nrand() * 0.04f; if (urand() < 0.015f) v *= 5.5f; W1[i] = v; }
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

    gen_x(X_cal, M_cal, X_test, M_test, C, 0.10f);
    printf("=== ROUND 5: UNSTRUCTURED W1 + X2 (98.5%% Subspace + 9x Outliers, held-out X_test) ===\n");
    JTQ4KBlock *b4 = a64((size_t)R * (C / 32) * sizeof(JTQ4KBlock));
    for (uint32_t r = 0; r < R; r++) { jtq4k_encode_row_gau4(W1 + (size_t)r * C, b4 + (size_t)r * (C / 32), C, 1); jtq4k_dequant_row_gau4(b4 + (size_t)r * (C / 32), Wq + (size_t)r * C, C, 1); }
    eval_acc("[v8] JTQ4K-GAU4 (4.500 bpw baseline)", 4.500, W1, Wq, R, C, X_test, M_test);
    free(b4);

    /* Damp sweep on 2.125 bpw GAU2(B=128) */
    run_tuned("CrossRHT + GAU2(B128) + GPTQ+6CD d=0.01",  W1, Wq, R, C, X_cal, M_cal, X_test, M_test, T_GAU2, 128u, 0,  0.01, 6);
    run_tuned("CrossRHT + GAU2(B128) + GPTQ+6CD d=0.02",  W1, Wq, R, C, X_cal, M_cal, X_test, M_test, T_GAU2, 128u, 0,  0.02, 6);
    run_tuned("CrossRHT + GAU2(B128) + GPTQ+6CD d=0.04",  W1, Wq, R, C, X_cal, M_cal, X_test, M_test, T_GAU2, 128u, 0,  0.04, 6);

    /* 2.250 bpw (B=64) GAU2 + Salient 1.5% outlier cols (16 cols @ 8b)! */
    run_tuned("CrossRHT + GAU2(B64) + GPTQ+6CD d=0.02",   W1, Wq, R, C, X_cal, M_cal, X_test, M_test, T_GAU2, 64u,  0,  0.02, 6);
    run_tuned("Sal1.5% + CrossRHT + GAU2(B128)+GPTQ+6CD", W1, Wq, R, C, X_cal, M_cal, X_test, M_test, T_GAU2, 128u, 16, 0.02, 6);
    run_tuned("Sal1.5% + CrossRHT + GAU2(B64)+GPTQ+6CD",  W1, Wq, R, C, X_cal, M_cal, X_test, M_test, T_GAU2, 64u,  16, 0.02, 6);

    /* Fixed Monotone E8-2B (2.125 bpw) */
    run_tuned("CrossRHT + E8-2B(B128) + GPTQ+4CD(mono)",  W1, Wq, R, C, X_cal, M_cal, X_test, M_test, T_E8_20, 128u, 0, 0.02, 4);
    run_tuned("Sal1.5%+CrossRHT+E8-2B(B128)+GPTQ+4CD",    W1, Wq, R, C, X_cal, M_cal, X_test, M_test, T_E8_20, 128u, 16,0.02, 4);

    /* NoSm GAU5 (2.458 bpw) + Sal1.5% GAU5 (2.55 bpw) */
    run_tuned("CrossRHT + GAU5(B128) + GPTQ+6CD d=0.02",  W1, Wq, R, C, X_cal, M_cal, X_test, M_test, T_GAU5, 128u, 0,  0.02, 6);
    run_tuned("Sal1.5% + CrossRHT + GAU5(B128)+GPTQ+6CD", W1, Wq, R, C, X_cal, M_cal, X_test, M_test, T_GAU5, 128u, 16, 0.02, 6);

    printf("\n=== CHECK ON STRUCTURED W2 + X2 (Realistic Transformer W & X!) ===\n");
    b4 = a64((size_t)R * (C / 32) * sizeof(JTQ4KBlock));
    for (uint32_t r = 0; r < R; r++) { jtq4k_encode_row_gau4(W2 + (size_t)r * C, b4 + (size_t)r * (C / 32), C, 1); jtq4k_dequant_row_gau4(b4 + (size_t)r * (C / 32), Wq + (size_t)r * C, C, 1); }
    eval_acc("[v8] JTQ4K-GAU4 (4.500 bpw baseline)", 4.500, W2, Wq, R, C, X_test, M_test);
    free(b4);
    run_tuned("Sal1.5% + CrossRHT + GAU2(B128)+GPTQ+6CD", W2, Wq, R, C, X_cal, M_cal, X_test, M_test, T_GAU2, 128u, 16, 0.02, 6);
    run_tuned("CrossRHT + GAU5(B128) + GPTQ+6CD d=0.02",  W2, Wq, R, C, X_cal, M_cal, X_test, M_test, T_GAU5, 128u, 0,  0.02, 6);
    run_tuned("Sal1.5% + CrossRHT + GAU5(B128)+GPTQ+6CD", W2, Wq, R, C, X_cal, M_cal, X_test, M_test, T_GAU5, 128u, 16, 0.02, 6);

    free(W1); free(W2); free(Wq); free(X_cal); free(X_test);
    return 0;
}
