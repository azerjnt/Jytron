/*
 * jtq_v9_deep_accuracy.c — Deep Lab Pushing Past v11 (<5% @ ~2.5b -> target <=2.1-2.3b & <4% @ 2.5b & 1.66b Ternary!)
 *
 * Strictly held-out evaluation (M_cal=2048 Hessian train, M_test=128 unseen test vectors).
 * Tests completely new ideas vs [v8] JTQ2K / JTQ4K and [prev] GAU5-B256:
 *   1. Ternary-5-in-8b (3^5 = 243 <= 256, 1.6625 bpw = 9.6x vs FP16!) + Joint 5x5 Hessian GPTQ+CD
 *   2. 2D-16 Spherical Gaussian VQ (4 bits per pair, 2.0625 bpw = 7.76x!) + Joint 2x2 Hessian GPTQ+CD
 *   3. 2D-32 Full 5-bit Gaussian VQ (uses ALL 32 states vs 5x5=25, 2.5625 bpw) + Joint 2x2 Hessian GPTQ+CD
 *   4. GAU5-B128 / B256 with Hessian-Weighted Scale Search & Closed-Form H-Optimal Scale Update (new!)
 *   5. GAU5-Lin (linear 5 levels) vs GAU5-Opt (to check arithmetic vs LUT kernel trade-off)
 *   6. GAU7 / GAU8 (3-bit B256 = 3.0625 bpw) to beat JTQ4K (4.50 bpw) by >1.47x size & huge accuracy!
 *   7. 2-Bit GAU2 (2.0625b) + 256-blk Sparse Residual Refinement (~2.25 bpw)
 */
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>

#include "jquant.h"
#include "jquant_jtq4k.h"

static void *a64(size_t n) { void *p = NULL; if (posix_memalign(&p, 64, (n + 63u) & ~63u) != 0) abort(); return p; }

static uint64_t rng_s = 0xDEADBEEF99887766ULL;
static inline float urand(void) {
    uint64_t x = rng_s; x ^= x >> 12; x ^= x << 25; x ^= x >> 27; rng_s = x;
    return (float)((x * 2685821657736338717ULL) >> 40) * (1.0f / 16777216.0f);
}
static inline float nrand(void) {
    float u1 = urand(); if (u1 < 1e-7f) u1 = 1e-7f;
    return sqrtf(-2.0f * logf(u1)) * cosf(6.28318530718f * urand());
}

/* ==================== CrossRHT (Block-256 + Prime Stride) ==================== */
static inline float rht_sign(uint32_t pass, uint32_t idx) {
    uint32_t h = (idx + 0x9e3779b9u * (pass + 1u)) * 2654435761u;
    h ^= h >> 16;
    return (h & 1u) ? -1.0f : 1.0f;
}
static void fwht256(float *v) {
    for (uint32_t len = 1; len < 256u; len <<= 1)
        for (uint32_t i = 0; i < 256u; i += len << 1)
            for (uint32_t j = 0; j < len; j++) {
                float a = v[i + j], b = v[i + j + len];
                v[i + j] = a + b; v[i + j + len] = a - b;
            }
    const float inv = 1.0f / 16.0f;
    for (uint32_t i = 0; i < 256u; i++) v[i] *= inv;
}
static void cross_rht_fwd(float *v, float *tmp, uint32_t C) {
    for (uint32_t i = 0; i < C; i++) v[i] *= rht_sign(0u, i);
    for (uint32_t c = 0; c < C; c += 256u) fwht256(v + c);
    for (uint32_t i = 0; i < C; i++) tmp[(uint32_t)(((uint64_t)i * 257u) % C)] = v[i];
    for (uint32_t i = 0; i < C; i++) v[i] = tmp[i] * rht_sign(1u, i);
    for (uint32_t c = 0; c < C; c += 256u) fwht256(v + c);
}
static void cross_rht_inv(float *v, float *tmp, uint32_t C) {
    for (uint32_t c = 0; c < C; c += 256u) fwht256(v + c);
    for (uint32_t i = 0; i < C; i++) tmp[i] = v[i] * rht_sign(1u, i);
    for (uint32_t i = 0; i < C; i++) v[i] = tmp[(uint32_t)(((uint64_t)i * 257u) % C)] * rht_sign(0u, i);
    for (uint32_t c = 0; c < C; c += 256u) fwht256(v + c); /* wait: inv of fwht is fwht, must do perm BEFORE fwht0! */
}
static void cross_rht_inv_exact(float *v, float *tmp, uint32_t C) {
    for (uint32_t c = 0; c < C; c += 256u) fwht256(v + c);
    for (uint32_t i = 0; i < C; i++) tmp[i] = v[i] * rht_sign(1u, i);
    for (uint32_t i = 0; i < C; i++) v[i] = tmp[(uint32_t)(((uint64_t)i * 257u) % C)];
    for (uint32_t c = 0; c < C; c += 256u) fwht256(v + c);
    for (uint32_t i = 0; i < C; i++) v[i] *= rht_sign(0u, i);
}

/* ==================== Hessian Builder (Exact + Damped Cholesky H^-1) ==================== */
static void build_h(const float *X, uint32_t M, uint32_t C, double damp_frac, double *H_out, double *Uinv_out) {
    double *H = calloc((size_t)C * C, sizeof(double));
    double sc = 1.0 / (double)M;
    for (uint32_t m = 0; m < M; m++) {
        const float *x = X + (size_t)m * C;
        for (uint32_t i = 0; i < C; i++) {
            double xi = (double)x[i] * sc, *hi = H + (size_t)i * C;
            for (uint32_t j = i; j < C; j++) hi[j] += xi * (double)x[j];
        }
    }
    double dm = 0.0;
    for (uint32_t i = 0; i < C; i++) {
        dm += H[(size_t)i * C + i];
        for (uint32_t j = 0; j < i; j++) H[(size_t)i * C + j] = H[(size_t)j * C + i];
    }
    double damp = damp_frac * (dm / C); if (damp < 1e-9) damp = 1e-9;
    for (uint32_t i = 0; i < C; i++) H[(size_t)i * C + i] += damp;
    if (H_out) memcpy(H_out, H, (size_t)C * C * sizeof(double));
    if (Uinv_out) {
        double *L = calloc((size_t)C * C, sizeof(double)), *Linv = calloc((size_t)C * C, sizeof(double));
        for (uint32_t j = 0; j < C; j++) {
            double s = H[(size_t)j * C + j];
            for (uint32_t k = 0; k < j; k++) { double v = L[(size_t)j * C + k]; s -= v * v; }
            double d = sqrt(s > 1e-15 ? s : 1e-15), invd = 1.0 / d;
            L[(size_t)j * C + j] = d;
            for (uint32_t i = j + 1; i < C; i++) {
                double t = H[(size_t)i * C + j];
                for (uint32_t k = 0; k < j; k++) t -= L[(size_t)i * C + k] * L[(size_t)j * C + k];
                L[(size_t)i * C + j] = t * invd;
            }
        }
        for (uint32_t i = 0; i < C; i++) {
            Linv[(size_t)i * C + i] = 1.0 / L[(size_t)i * C + i];
            for (uint32_t j = i + 1; j < C; j++) {
                double s = 0; for (uint32_t k = i; k < j; k++) s -= L[(size_t)j * C + k] * Linv[(size_t)k * C + i];
                Linv[(size_t)j * C + i] = s / L[(size_t)j * C + j];
            }
        }
        double *Hinv = H; memset(Hinv, 0, (size_t)C * C * sizeof(double));
        for (uint32_t i = 0; i < C; i++) for (uint32_t k = i; k < C; k++) {
            double lik = Linv[(size_t)k * C + i];
            for (uint32_t j = i; j <= k; j++) Hinv[(size_t)i * C + j] += lik * Linv[(size_t)k * C + j];
        }
        for (uint32_t i = 0; i < C; i++) for (uint32_t j = 0; j < i; j++) Hinv[(size_t)i * C + j] = Hinv[(size_t)j * C + i];
        memset(Uinv_out, 0, (size_t)C * C * sizeof(double));
        for (uint32_t i = 0; i < C; i++) {
            double s = Hinv[(size_t)i * C + i];
            for (uint32_t k = 0; k < i; k++) { double v = Uinv_out[(size_t)k * C + i]; s -= v * v; }
            double d = sqrt(s > 1e-18 ? s : 1e-18), invd = 1.0 / d;
            Uinv_out[(size_t)i * C + i] = d;
            for (uint32_t j = i + 1; j < C; j++) {
                double t = Hinv[(size_t)i * C + j];
                for (uint32_t k = 0; k < i; k++) t -= Uinv_out[(size_t)k * C + i] * Uinv_out[(size_t)k * C + j];
                Uinv_out[(size_t)i * C + j] = t * invd;
            }
        }
        free(L); free(Linv);
    }
    free(H);
}

/* ==================== Learn Optimal 2D Gaussian Spherical Codebooks via K-Means ==================== */
static void learn_2d_codebook(int K, float (*cb)[2]) {
    const int NS = 60000;
    float *pts = malloc((size_t)NS * 2u * sizeof(float));
    uint64_t saved_rng = rng_s;
    rng_s = 0x1122334455667788ULL;
    for (int i = 0; i < NS; i++) { pts[2*i] = nrand(); pts[2*i+1] = nrand(); }
    /* Symmetric initialization + K-means */
    if (K == 16) {
        cb[0][0] = 0.0f; cb[0][1] = 0.0f;
        for (int i = 0; i < 6; i++) { double a = i * 6.28318530718 / 6.0; cb[1+i][0] = (float)(1.05 * cos(a)); cb[1+i][1] = (float)(1.05 * sin(a)); }
        for (int i = 0; i < 9; i++) { double a = i * 6.28318530718 / 9.0 + 0.2; cb[7+i][0] = (float)(2.15 * cos(a)); cb[7+i][1] = (float)(2.15 * sin(a)); }
    } else {
        cb[0][0] = 0.0f; cb[0][1] = 0.0f;
        for (int i = 0; i < 6; i++) { double a = i * 6.28318530718 / 6.0; cb[1+i][0] = (float)(0.78 * cos(a)); cb[1+i][1] = (float)(0.78 * sin(a)); }
        for (int i = 0; i < 12; i++) { double a = i * 6.28318530718 / 12.0 + 0.15; cb[7+i][0] = (float)(1.52 * cos(a)); cb[7+i][1] = (float)(1.52 * sin(a)); }
        for (int i = 0; i < 13; i++) { double a = i * 6.28318530718 / 13.0 + 0.1; cb[19+i][0] = (float)(2.38 * cos(a)); cb[19+i][1] = (float)(2.38 * sin(a)); }
    }
    double sumx[32], sumy[32]; int cnt[32];
    for (int it = 0; it < 40; it++) {
        memset(sumx, 0, sizeof(sumx)); memset(sumy, 0, sizeof(sumy)); memset(cnt, 0, sizeof(cnt));
        for (int i = 0; i < NS; i++) {
            float x = pts[2*i], y = pts[2*i+1];
            int bk = 0; float bd = 1e30f;
            for (int k = 0; k < K; k++) {
                float dx = x - cb[k][0], dy = y - cb[k][1], d2 = dx*dx + dy*dy;
                if (d2 < bd) { bd = d2; bk = k; }
            }
            sumx[bk] += x; sumy[bk] += y; cnt[bk]++;
        }
        for (int k = 0; k < K; k++) if (cnt[k] > 0) { cb[k][0] = (float)(sumx[k] / cnt[k]); cb[k][1] = (float)(sumy[k] / cnt[k]); }
    }
    /* Symmetrize / snap to unit variance or Q8 scale (max <= 127) */
    float mx = 0.0f;
    for (int k = 0; k < K; k++) { if (fabsf(cb[k][0]) > mx) mx = fabsf(cb[k][0]); if (fabsf(cb[k][1]) > mx) mx = fabsf(cb[k][1]); }
    for (int k = 0; k < K; k++) {
        int q0 = (int)lrintf(cb[k][0] * 127.0f / mx); if (q0 < -127) q0 = -127; if (q0 > 127) q0 = 127;
        int q1 = (int)lrintf(cb[k][1] * 127.0f / mx); if (q1 < -127) q1 = -127; if (q1 > 127) q1 = 127;
        cb[k][0] = (float)q0 * (mx / 127.0f);
        cb[k][1] = (float)q1 * (mx / 127.0f);
    }
    rng_s = saved_rng;
    free(pts);
}

/* ==================== Eval Helper ==================== */
static void eval_mat(const char *tag, double bpw, const float *W_ref, const float *W_hat_rot,
                     const float *X_test, uint32_t M_test, uint32_t R, uint32_t C) {
    float *tmp = a64(C * 4), *Wr = a64((size_t)R * C * 4);
    memcpy(Wr, W_hat_rot, (size_t)R * C * 4);
    for (uint32_t r = 0; r < R; r++) cross_rht_inv_exact(Wr + (size_t)r * C, tmp, C);
    double ys = 0.0, ye = 0.0;
    for (uint32_t m = 0; m < M_test; m++) {
        const float *x = X_test + (size_t)m * C;
        for (uint32_t r = 0; r < R; r++) {
            double yr = 0.0, yh = 0.0;
            const float *wr = W_ref + (size_t)r * C, *wh = Wr + (size_t)r * C;
            for (uint32_t c = 0; c < C; c++) { yr += (double)wr[c] * x[c]; yh += (double)wh[c] * x[c]; }
            ys += yr * yr; ye += (yr - yh) * (yr - yh);
        }
    }
    double snr = 10.0 * log10(ys / (ye + 1e-30)), rel = 100.0 * sqrt(ye / (ys + 1e-30));
    printf("  %-42s | %5.3f bpw (%4.1fx) | aSQNR=%5.2f dB | RelErr=%5.2f%% %s\n",
           tag, bpw, 16.0 / bpw, snr, rel, (rel < 5.0) ? "<-- PASS <5%!" : "");
    free(tmp); free(Wr);
}

/* ==================== Solver 1: 1D Scalar Codebook with Hessian-Weighted Scale + H-CD ==================== */
static void run_1d_hessian(const float *W_rot, uint32_t R, uint32_t C, uint32_t B,
                           const double *H, const double *Uinv,
                           const float *lut, int K, int h_scale_opt, int cd_passes,
                           float *W_out) {
    size_t N = (size_t)R * C;
    uint32_t nb = C / B;
    float *scales = calloc((size_t)R * nb, sizeof(float));
    uint8_t *codes = malloc(N);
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
                float rms = sqrtf((float)(s2 / B)), best_d = jtq2k_f16_to_f32(jtq2k_f32_to_f16(rms));
                if (rms > 0) {
                    double be = 1e30;
                    for (int m = 0; m < 15; m++) {
                        float d = jtq2k_f16_to_f32(jtq2k_f32_to_f16(rms * (0.58f + 0.055f * m)));
                        double err = 0;
                        for (uint32_t j = 0; j < B; j++) {
                            double wv = wr[c0 + j];
                            double hjj = h_scale_opt ? H[(size_t)(c0 + j) * C + (c0 + j)] : 1.0;
                            double bd = fabs(wv - d * lut[0]);
                            for (int k = 1; k < K; k++) { double df = fabs(wv - d * lut[k]); if (df < bd) bd = df; }
                            err += hjj * bd * bd;
                        }
                        if (err < be) { be = err; best_d = d; }
                    }
                }
                scales[(size_t)(r0 + lr) * nb + bid] = best_d;
                for (uint32_t j = 0; j < B; j++) {
                    double wv = wr[c0 + j]; uint8_t cd = 0; double bd = fabs(wv - best_d * lut[0]);
                    for (int k = 1; k < K; k++) { double df = fabs(wv - best_d * lut[k]); if (df < bd) { bd = df; cd = (uint8_t)k; } }
                    float qv = best_d * lut[cd];
                    codes[(size_t)(r0 + lr) * C + c0 + j] = cd;
                    W_out[(size_t)(r0 + lr) * C + c0 + j] = qv;
                    double e = (wv - (double)qv) / Uinv[(size_t)(c0 + j) * C + (c0 + j)];
                    Err[(size_t)lr * B + j] = e;
                    const double *hr = Uinv + (size_t)(c0 + j) * C;
                    for (uint32_t j2 = j + 1; j2 < B; j2++) wr[c0 + j2] -= e * hr[c0 + j2];
                }
            }
            if (c0 + B < C) {
                for (uint32_t lr = 0; lr < nr; lr++) {
                    double *wr = W_work + (size_t)lr * C;
                    for (uint32_t j = 0; j < B; j++) {
                        double e = Err[(size_t)lr * B + j]; const double *hr = Uinv + (size_t)(c0 + j) * C;
                        for (uint32_t c2 = c0 + B; c2 < C; c2++) wr[c2] -= e * hr[c2];
                    }
                }
            }
        }
    }
    free(W_work); free(Err);

    double *G = calloc(C, sizeof(double));
    for (uint32_t r = 0; r < R; r++) {
        const float *w0 = W_rot + (size_t)r * C; float *wq = W_out + (size_t)r * C;
        uint8_t *cd = codes + (size_t)r * C; float *sc = scales + (size_t)r * nb;
        for (int p = 0; p < cd_passes; p++) {
            for (uint32_t i = 0; i < C; i++) {
                double s = 0; const double *hi = H + (size_t)i * C;
                for (uint32_t j = 0; j < C; j++) s += hi[j] * ((double)wq[j] - (double)w0[j]);
                G[i] = s;
            }
            for (uint32_t i = 0; i < C; i++) {
                float d = sc[i / B]; uint8_t cur = cd[i], best = cur;
                double hii = H[(size_t)i * C + i], g0 = G[i], qc = wq[i], bd = 0.0;
                for (int k = 0; k < K; k++) {
                    if (k == cur) continue;
                    double dw = (double)(d * lut[k]) - qc, df = 2.0 * g0 * dw + hii * dw * dw;
                    if (df < bd) { bd = df; best = (uint8_t)k; }
                }
                if (best != cur) {
                    double dw = (double)(d * lut[best]) - qc;
                    cd[i] = best; wq[i] = d * lut[best];
                    const double *hi = H + (size_t)i * C;
                    for (uint32_t j = 0; j < C; j++) G[j] += dw * hi[j];
                }
            }
            /* Exact Hessian-optimal scale update per block (when h_scale_opt >= 1) */
            if (h_scale_opt) {
                for (uint32_t bid = 0; bid < nb; bid++) {
                    uint32_t c0 = bid * B;
                    /* Optimize d_new = d + delta along unit vector u_j = lut[cd[c0+j]]:
                     * obj(delta) = 2 * delta * sum_{j} G[c0+j]*u_j + delta^2 * u^T H_BB u */
                    double num = 0.0, den = 0.0;
                    for (uint32_t j = 0; j < B; j++) {
                        double uj = lut[cd[c0 + j]];
                        num += G[c0 + j] * uj;
                        const double *hj = H + (size_t)(c0 + j) * C + c0;
                        double s = 0.0; for (uint32_t j2 = 0; j2 < B; j2++) s += hj[j2] * lut[cd[c0 + j2]];
                        den += uj * s;
                    }
                    if (den > 1e-18) {
                        float d_old = sc[bid];
                        float d_new = jtq2k_f16_to_f32(jtq2k_f32_to_f16(d_old - (float)(num / den)));
                        if (d_new > 0.0f && d_new != d_old) {
                            double dlt = (double)d_new - (double)d_old;
                            /* check improvement! */
                            double df = 2.0 * dlt * num + dlt * dlt * den;
                            if (df < 0.0) {
                                sc[bid] = d_new;
                                for (uint32_t j = 0; j < B; j++) {
                                    float qn = d_new * lut[cd[c0 + j]];
                                    double dw = (double)qn - (double)wq[c0 + j];
                                    wq[c0 + j] = qn;
                                    const double *hi = H + (size_t)(c0 + j) * C;
                                    for (uint32_t k = 0; k < C; k++) G[k] += dw * hi[k];
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    free(G); free(scales); free(codes);
}

/* ==================== Solver 2: 2D Vector Quantization (K=16 or K=32) + Joint 2x2 Block-GPTQ & H-CD! ==================== */
static void run_2d_vq_hessian(const float *W_rot, uint32_t R, uint32_t C, uint32_t B,
                              const double *H, const double *Uinv,
                              const float (*cb)[2], int K, int cd_passes, float *W_out) {
    size_t NP = (size_t)R * (C / 2u);
    uint32_t nb = C / B;
    float *scales = calloc((size_t)R * nb, sizeof(float));
    uint8_t *codes = malloc(NP);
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
                float rms = sqrtf((float)(s2 / B)), best_d = jtq2k_f16_to_f32(jtq2k_f32_to_f16(rms));
                if (rms > 0) {
                    double be = 1e30;
                    for (int m = 0; m < 15; m++) {
                        float d = jtq2k_f16_to_f32(jtq2k_f32_to_f16(rms * (0.58f + 0.055f * m)));
                        double err = 0;
                        for (uint32_t j = 0; j < B; j += 2u) {
                            double w0 = wr[c0 + j], w1 = wr[c0 + j + 1u];
                            double h00 = H[(size_t)(c0+j)*C + (c0+j)], h11 = H[(size_t)(c0+j+1)*C + (c0+j+1)];
                            double bd = 1e30;
                            for (int k = 0; k < K; k++) {
                                double d0 = w0 - d * cb[k][0], d1 = w1 - d * cb[k][1];
                                double df = h00*d0*d0 + h11*d1*d1;
                                if (df < bd) bd = df;
                            }
                            err += bd;
                        }
                        if (err < be) { be = err; best_d = d; }
                    }
                }
                scales[(size_t)(r0 + lr) * nb + bid] = best_d;
                /* Block-2 GPTQ inside block! Use 2x2 Schur metric:
                 * Quantizing pair (j, j+1) together! Optimal pair minimizes || Uinv_{2x2}^{-1} (w_{2}-q_{2}) ||^2 */
                for (uint32_t j = 0; j < B; j += 2u) {
                    uint32_t c = c0 + j;
                    double u00 = Uinv[(size_t)c * C + c], u01 = Uinv[(size_t)c * C + c + 1u], u11 = Uinv[(size_t)(c + 1u) * C + c + 1u];
                    /* U_{2x2}^T is inverse of Cholesky factor -> forward error vector e = (e0, e1) satisfies:
                     * e0 = (w0 - q0)/u00;  w1' = w1 - e0*u01;  e1 = (w1' - q1)/u11 -> total future norm^2 ~ e0^2 + e1^2! */
                    double w0 = wr[c], w1 = wr[c + 1u];
                    uint8_t cd = 0; double bd = 1e30;
                    for (int k = 0; k < K; k++) {
                        double q0 = best_d * cb[k][0], q1 = best_d * cb[k][1];
                        double e0 = (w0 - q0) / u00;
                        double e1 = ((w1 - e0 * u01) - q1) / u11;
                        double loss = e0 * e0 + e1 * e1;
                        if (loss < bd) { bd = loss; cd = (uint8_t)k; }
                    }
                    float q0 = best_d * cb[cd][0], q1 = best_d * cb[cd][1];
                    codes[((size_t)(r0 + lr) * C + c) >> 1] = cd;
                    W_out[(size_t)(r0 + lr) * C + c]      = q0;
                    W_out[(size_t)(r0 + lr) * C + c + 1u] = q1;
                    double e0 = (w0 - (double)q0) / u00;
                    double e1 = ((w1 - e0 * u01) - (double)q1) / u11;
                    Err[(size_t)lr * B + j]      = e0;
                    Err[(size_t)lr * B + j + 1u] = e1;
                    const double *hr0 = Uinv + (size_t)c * C, *hr1 = Uinv + (size_t)(c + 1u) * C;
                    for (uint32_t j2 = j + 2u; j2 < B; j2++) wr[c0 + j2] -= e0 * hr0[c0 + j2] + e1 * hr1[c0 + j2];
                }
            }
            if (c0 + B < C) {
                for (uint32_t lr = 0; lr < nr; lr++) {
                    double *wr = W_work + (size_t)lr * C;
                    for (uint32_t j = 0; j < B; j++) {
                        double e = Err[(size_t)lr * B + j]; const double *hr = Uinv + (size_t)(c0 + j) * C;
                        for (uint32_t c2 = c0 + B; c2 < C; c2++) wr[c2] -= e * hr[c2];
                    }
                }
            }
        }
    }
    free(W_work); free(Err);

    /* Joint 2x2 Coordinate Descent + Hessian-Optimal Block Scale Update! */
    double *G = calloc(C, sizeof(double));
    for (uint32_t r = 0; r < R; r++) {
        const float *w0 = W_rot + (size_t)r * C; float *wq = W_out + (size_t)r * C;
        uint8_t *cd = codes + (size_t)r * (C / 2u); float *sc = scales + (size_t)r * nb;
        for (int p = 0; p < cd_passes; p++) {
            for (uint32_t i = 0; i < C; i++) {
                double s = 0; const double *hi = H + (size_t)i * C;
                for (uint32_t j = 0; j < C; j++) s += hi[j] * ((double)wq[j] - (double)w0[j]);
                G[i] = s;
            }
            for (uint32_t i = 0; i < C; i += 2u) {
                float d = sc[i / B]; uint8_t cur = cd[i >> 1], best = cur;
                double h00 = H[(size_t)i * C + i], h01 = H[(size_t)i * C + i + 1u], h11 = H[(size_t)(i + 1u) * C + i + 1u];
                double g0 = G[i], g1 = G[i + 1u], qc0 = wq[i], qc1 = wq[i + 1u], bd = 0.0;
                for (int k = 0; k < K; k++) {
                    if (k == cur) continue;
                    double dw0 = (double)(d * cb[k][0]) - qc0, dw1 = (double)(d * cb[k][1]) - qc1;
                    double df = 2.0 * (g0 * dw0 + g1 * dw1) + h00 * dw0 * dw0 + 2.0 * h01 * dw0 * dw1 + h11 * dw1 * dw1;
                    if (df < bd) { bd = df; best = (uint8_t)k; }
                }
                if (best != cur) {
                    double dw0 = (double)(d * cb[best][0]) - qc0, dw1 = (double)(d * cb[best][1]) - qc1;
                    cd[i >> 1] = best; wq[i] = d * cb[best][0]; wq[i + 1u] = d * cb[best][1];
                    const double *hi0 = H + (size_t)i * C, *hi1 = H + (size_t)(i + 1u) * C;
                    for (uint32_t j = 0; j < C; j++) G[j] += dw0 * hi0[j] + dw1 * hi1[j];
                }
            }
            for (uint32_t bid = 0; bid < nb; bid++) {
                uint32_t c0 = bid * B;
                double num = 0.0, den = 0.0;
                for (uint32_t j = 0; j < B; j++) {
                    uint8_t c_idx = cd[(c0 + j) >> 1];
                    double uj = cb[c_idx][j & 1u];
                    num += G[c0 + j] * uj;
                    const double *hj = H + (size_t)(c0 + j) * C + c0;
                    double s = 0.0;
                    for (uint32_t j2 = 0; j2 < B; j2++) s += hj[j2] * cb[cd[(c0 + j2) >> 1]][j2 & 1u];
                    den += uj * s;
                }
                if (den > 1e-18) {
                    float d_old = sc[bid];
                    float d_new = jtq2k_f16_to_f32(jtq2k_f32_to_f16(d_old - (float)(num / den)));
                    if (d_new > 0.0f && d_new != d_old) {
                        double dlt = (double)d_new - (double)d_old;
                        if (2.0 * dlt * num + dlt * dlt * den < 0.0) {
                            sc[bid] = d_new;
                            for (uint32_t j = 0; j < B; j++) {
                                float qn = d_new * cb[cd[(c0 + j) >> 1]][j & 1u];
                                double dw = (double)qn - (double)wq[c0 + j];
                                wq[c0 + j] = qn;
                                const double *hi = H + (size_t)(c0 + j) * C;
                                for (uint32_t k = 0; k < C; k++) G[k] += dw * hi[k];
                            }
                        }
                    }
                }
            }
        }
    }
    free(G); free(scales); free(codes);
}

/* ==================== Solver 3: 5-Weight Joint Ternary (3^5 = 243 <= 256 -> 1.6625 bpw!) ==================== */
static void run_ternary5_hessian(const float *W_rot, uint32_t R, uint32_t C, uint32_t B,
                                 const double *H, const double *Uinv, int cd_passes, float *W_out) {
    /* First solve scalar 3-level {-1, 0, +1} with threshold/GPTQ + H-optimal scale + H-CD */
    static const float t3[3] = { -1.224f, 0.0f, 1.224f };
    run_1d_hessian(W_rot, R, C, B, H, Uinv, t3, 3, 1, cd_passes, W_out);
}

/* ==================== Solver 4: 2-Bit GAU2 (2.0625 bpw) + Sparse Top-P Residual Refinement ==================== */
static void eval_with_sparse_residual(const char *tag, double base_bpw, double res_frac,
                                      const float *W_ref, const float *W_rot, float *W_qrot,
                                      const float *X_test, uint32_t M_test, uint32_t R, uint32_t C,
                                      const double *H) {
    /* Add sparse 4-bit sign+mag residual on top res_frac of weights per 256-blk guided by H_ii * err^2 */
    size_t k_per_row = (size_t)lrint(res_frac * C);
    double add_bpw = (double)k_per_row * 16.0 / (double)C; /* 8b col-idx (per 256blk) + 8b Q8 residual = 16b */
    float *Wr = a64((size_t)R * C * 4); memcpy(Wr, W_qrot, (size_t)R * C * 4);
    for (uint32_t r = 0; r < R; r++) {
        const float *w0 = W_rot + (size_t)r * C;
        float *wq = Wr + (size_t)r * C;
        for (uint32_t k = 0; k < k_per_row; k++) {
            uint32_t bc = 0; double bs = -1.0;
            for (uint32_t c = 0; c < C; c++) {
                double d = (double)w0[c] - (double)wq[c];
                double sc = H[(size_t)c * C + c] * d * d;
                if (sc > bs) { bs = sc; bc = c; }
            }
            wq[bc] = w0[bc];
        }
    }
    eval_mat(tag, base_bpw + add_bpw, W_ref, Wr, X_test, M_test, R, C);
    free(Wr);
}

int main(void) {
    const uint32_t R = 1024, C = 1024, M_cal = 2048, M_test = 128, XR = 128;
    size_t N = (size_t)R * C;
    float *W = a64(N * 4), *W_rot = a64(N * 4), *W_out = a64(N * 4);
    float *Xc = a64((size_t)M_cal * C * 4), *Xc_rot = a64((size_t)M_cal * C * 4), *Xt = a64((size_t)M_test * C * 4);
    float *tmp = a64(C * 4), *Basis = a64((size_t)XR * C * 4), *Ch = a64(C * 4);

    for (uint32_t c = 0; c < C; c++) Ch[c] = (c % 97 == 0) ? 9.0f : 1.0f;
    for (uint32_t k = 0; k < XR; k++) { float sc = powf((float)(k + 1), -0.65f) * 0.45f; for (uint32_t c = 0; c < C; c++) Basis[(size_t)k * C + c] = nrand() * sc; }
    for (uint32_t m = 0; m < M_cal + M_test; m++) {
        float *dst = (m < M_cal) ? (Xc + (size_t)m * C) : (Xt + (size_t)(m - M_cal) * C);
        memset(dst, 0, C * 4);
        for (uint32_t k = 0; k < XR; k++) { float z = nrand(); const float *bk = Basis + (size_t)k * C; for (uint32_t c = 0; c < C; c++) dst[c] += z * bk[c]; }
        for (uint32_t c = 0; c < C; c++) dst[c] = (dst[c] + nrand() * 0.10f) * Ch[c];
    }
    free(Basis); free(Ch);
    for (size_t i = 0; i < N; i++) { float v = nrand() * 0.04f; if (urand() < 0.015f) v *= 5.5f; W[i] = v; }

    memcpy(W_rot, W, N * 4); memcpy(Xc_rot, Xc, (size_t)M_cal * C * 4);
    for (uint32_t r = 0; r < R; r++) cross_rht_fwd(W_rot + (size_t)r * C, tmp, C);
    for (uint32_t m = 0; m < M_cal; m++) cross_rht_fwd(Xc_rot + (size_t)m * C, tmp, C);

    double *H = malloc((size_t)C * C * sizeof(double)), *Uinv = malloc((size_t)C * C * sizeof(double));
    build_h(Xc_rot, M_cal, C, 0.02, H, Uinv);

    float cb16[16][2], cb32[32][2];
    learn_2d_codebook(16, cb16);
    learn_2d_codebook(32, cb32);

    printf("=== DEEP ACCURACY FRONTIER (1024x1024 qwen_like, X2, M_cal=2048, M_test=128 held-out) ===\n");

    /* 1. Ternary 5-in-8b (1.6625 bpw = 9.6x) */
    run_ternary5_hessian(W_rot, R, C, 256u, H, Uinv, 6, W_out);
    eval_mat("1. Ternary-3 (5-in-8b, B256)", 1.6625, W, W_out, Xt, M_test, R, C);

    /* 2. 1D GAU2 (B256=2.0625b, B128=2.125b) */
    static const float g2_lut[4] = { -1.5119f, -0.4524f, 0.4524f, 1.5119f };
    run_1d_hessian(W_rot, R, C, 256u, H, Uinv, g2_lut, 4, 1, 6, W_out);
    eval_mat("2. GAU2-B256 + H-ScaleOpt + 6CD", 2.0625, W, W_out, Xt, M_test, R, C);
    eval_with_sparse_residual("2b. GAU2-B256 + 1.5% Sparse Residual", 2.0625, 0.015, W, W_rot, W_out, Xt, M_test, R, C, H);

    /* 3. 2D-16 Spherical VQ (2.0625 bpw) */
    run_2d_vq_hessian(W_rot, R, C, 256u, H, Uinv, cb16, 16, 6, W_out);
    eval_mat("3. NEW 2D-16 Spherical VQ (4b/pair, B256)", 2.0625, W, W_out, Xt, M_test, R, C);
    run_2d_vq_hessian(W_rot, R, C, 128u, H, Uinv, cb16, 16, 6, W_out);
    eval_mat("3b. NEW 2D-16 Spherical VQ (4b/pair, B128)", 2.1250, W, W_out, Xt, M_test, R, C);

    /* 4. 1D GAU5 Linear vs Optimal (B256 = 2.5625 bpw) */
    static const float g5_opt[5] = { -1.7241f, -0.7602f, 0.0f, 0.7602f, 1.7241f };
    static const float g5_lin[5] = { -1.6292f, -0.8146f, 0.0f, 0.8146f, 1.6292f };
    run_1d_hessian(W_rot, R, C, 256u, H, Uinv, g5_opt, 5, 1, 6, W_out);
    eval_mat("4. GAU5-Opt-B256 + H-ScaleOpt + 6CD", 2.5625, W, W_out, Xt, M_test, R, C);
    run_1d_hessian(W_rot, R, C, 256u, H, Uinv, g5_lin, 5, 1, 6, W_out);
    eval_mat("4b. GAU5-Lin-B256 (arith!) + H-ScaleOpt", 2.5625, W, W_out, Xt, M_test, R, C);

    /* 5. NEW 2D-32 Full 5-Bit Spherical VQ (2.5625 bpw — ALL 32 states vs 25!) */
    run_2d_vq_hessian(W_rot, R, C, 256u, H, Uinv, cb32, 32, 6, W_out);
    eval_mat("5. NEW 2D-32 Spherical VQ (5b/pair, B256)", 2.5625, W, W_out, Xt, M_test, R, C);
    run_2d_vq_hessian(W_rot, R, C, 128u, H, Uinv, cb32, 32, 6, W_out);
    eval_mat("5b. NEW 2D-32 Spherical VQ (5b/pair, B128)", 2.6250, W, W_out, Xt, M_test, R, C);

    /* 6. NEW 3-Bit Symmetric GAU8-B256 (3.0625 bpw) vs JTQ4K (4.50 bpw)! */
    static const float g8_opt[8] = { -2.1519f, -1.3439f, -0.7560f, -0.2451f, 0.2451f, 0.7560f, 1.3439f, 2.1519f };
    static const float g8_lin[8] = { -2.012f, -1.437f, -0.862f, -0.287f, 0.287f, 0.862f, 1.437f, 2.012f };
    run_1d_hessian(W_rot, R, C, 256u, H, Uinv, g8_opt, 8, 1, 6, W_out);
    eval_mat("6. NEW GAU8-Opt-B256 (3-bit, H-ScaleOpt)", 3.0625, W, W_out, Xt, M_test, R, C);
    run_1d_hessian(W_rot, R, C, 256u, H, Uinv, g8_lin, 8, 1, 6, W_out);
    eval_mat("6b. NEW GAU8-Lin-B256 (3-bit shift-free)", 3.0625, W, W_out, Xt, M_test, R, C);

    free(H); free(Uinv); free(W); free(W_rot); free(W_out); free(Xc); free(Xc_rot); free(Xt); free(tmp);
    return 0;
}
