/*
 * jtq_v7_ab_lab.c — Side-by-side A/B Benchmark Lab: JTQ v6/v3 vs JTQ v7/v4
 * =========================================================================
 * Measures BOTH wall time (CLOCK_MONOTONIC, Mw/s) AND CPU time
 * (CLOCK_PROCESS_CPUTIME_ID, ms CPU) alongside wSQNR, aSQNR, RelErr%, BPW,
 * and fused-dot parity (ParDB).
 *
 * Build:
 *   gcc -O3 -std=gnu99 -Wall -Wextra -Wno-unused-function \
 *       -I../../native/jquant jtq_v7_ab_lab.c -o /tmp/jtq_v7_ab_lab -lm
 */
#define _POSIX_C_SOURCE 200809L
#include <immintrin.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "jquant.h"
#include "jquant_jtq2k.h"
#include "jquant_jtq4k.h"
#include "jquant_jtq8k.h"

static inline void *xaligned_alloc(size_t align, size_t size) {
    void *p = NULL;
    if (posix_memalign(&p, align, size) != 0) abort();
    return p;
}

/* ---------------- Timing & PRNG ---------------- */
static inline double now_wall(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}
static inline double now_cpu(void) {
    struct timespec ts;
    clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static uint64_t rng_state = 0x9E3779B97F4A7C15ULL;
static inline uint64_t rng_u64(void) {
    uint64_t x = rng_state;
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
    rng_state = x;
    return x * 2685821657736338717ULL;
}
static inline float rng_unif(void) {
    return (float)((rng_u64() >> 40) * (1.0 / 16777216.0));
}
static inline float rng_gauss(void) {
    float u1 = rng_unif(); if (u1 < 1e-7f) u1 = 1e-7f;
    float u2 = rng_unif();
    return sqrtf(-2.0f * logf(u1)) * cosf(6.28318530718f * u2);
}
static inline float rng_laplace(void) {
    float u = rng_unif() - 0.5f;
    float a = fabsf(u); if (a > 0.499999f) a = 0.499999f;
    return (u < 0.0f ? 1.0f : -1.0f) * logf(1.0f - 2.0f * a) * 0.70710678f;
}

static double calc_sqnr_db(const float *ref, const float *got, size_t n) {
    double sig = 0.0, err = 0.0;
    for (size_t i = 0; i < n; i++) {
        double r = ref[i], d = ref[i] - got[i];
        sig += r * r;
        err += d * d;
    }
    if (err <= 1e-30) return 120.0;
    return 10.0 * log10(sig / err);
}
static double calc_relerr_pct(const float *ref, const float *got, size_t n) {
    double sig = 0.0, err = 0.0;
    for (size_t i = 0; i < n; i++) {
        double r = ref[i], d = ref[i] - got[i];
        sig += r * r;
        err += d * d;
    }
    if (sig <= 1e-30) return 0.0;
    return 100.0 * sqrt(err / sig);
}

static void fill_gauss(float *W, uint32_t R, uint32_t C) {
    float sc = 1.0f / sqrtf((float)C);
    for (size_t i = 0; i < (size_t)R * C; i++) W[i] = rng_gauss() * sc;
}
static void fill_outlier(float *W, uint32_t R, uint32_t C) {
    float sc = 1.0f / sqrtf((float)C);
    for (size_t i = 0; i < (size_t)R * C; i++) {
        float v = rng_laplace() * sc;
        if ((rng_u64() & 255u) == 0u) v *= 10.0f; /* ~0.4% 10x super-weights */
        W[i] = v;
    }
}
static void fill_corr(float *W, float *Xtr, float *Xte, uint32_t R, uint32_t C, uint32_t N, uint32_t rank) {
    /* Low-rank + residual correlated activations (Qwen-like anisotropy) */
    float *A = (float *)malloc((size_t)C * rank * 4u);
    float *col_sc = (float *)malloc((size_t)C * 4u);
    for (uint32_t c = 0; c < C; c++) {
        float s = 0.35f + 0.65f * expf(-(float)c / ((float)C * 0.18f));
        if ((c % 64u) == 0u) s *= 4.5f; /* salient channels */
        col_sc[c] = s;
        for (uint32_t k = 0; k < rank; k++) A[(size_t)c * rank + k] = rng_gauss() / sqrtf((float)rank);
    }
    fill_outlier(W, R, C);
    for (uint32_t n = 0; n < N * 2u; n++) {
        float *dst = (n < N ? Xtr : Xte) + (size_t)(n % N) * C;
        float z[64];
        for (uint32_t k = 0; k < rank; k++) z[k] = rng_gauss();
        for (uint32_t c = 0; c < C; c++) {
            float s = 0.0f;
            for (uint32_t k = 0; k < rank; k++) s += A[(size_t)c * rank + k] * z[k];
            dst[c] = (0.85f * s + 0.15f * rng_gauss()) * col_sc[c];
        }
    }
    free(A); free(col_sc);
}

/* ---------------- SOA Deinterleaved Activation for JTQ2K / 4K / 8K ---------------- */
typedef struct {
    int8_t  *x0, *x1, *x2, *x3; /* [nb * 64] deinterleaved 4 lanes for JTQ2K (zero shuffle!) */
    int8_t  *xl, *xh;           /* [nb_32 * 16] lo/hi halves for JTQ4K */
    int8_t  *xf;                /* [nb_32 * 32] contiguous int8 for JTQ8K */
    int16_t *bsum16;            /* [nb_32 * 2] = [nb * 16] */
    int32_t *bsum32;            /* [nb_32] = bsum[0] + bsum[1] */
    float   *xd;                /* [nb_32] */
    float   *xd16;              /* [nb_32 * 2] duplicated for 16-lane AVX-512 */
    uint32_t cols;
} JTQV7Act;

static JTQV7Act jtq_v7_act_alloc(uint32_t cols) {
    JTQV7Act a; memset(&a, 0, sizeof(a));
    uint32_t ng = cols / 32u;
    a.cols = cols;
    a.x0 = (int8_t *)xaligned_alloc(64, (cols / 4u + 63u) & ~63u);
    a.x1 = (int8_t *)xaligned_alloc(64, (cols / 4u + 63u) & ~63u);
    a.x2 = (int8_t *)xaligned_alloc(64, (cols / 4u + 63u) & ~63u);
    a.x3 = (int8_t *)xaligned_alloc(64, (cols / 4u + 63u) & ~63u);
    a.xl = (int8_t *)xaligned_alloc(64, (cols / 2u + 63u) & ~63u);
    a.xh = (int8_t *)xaligned_alloc(64, (cols / 2u + 63u) & ~63u);
    a.xf = (int8_t *)xaligned_alloc(64, (cols + 63u) & ~63u);
    a.bsum16 = (int16_t *)xaligned_alloc(64, (ng * 4u + 63u) & ~63u);
    a.bsum32 = (int32_t *)xaligned_alloc(64, (ng * 4u + 63u) & ~63u);
    a.xd = (float *)xaligned_alloc(64, (ng * 4u + 63u) & ~63u);
    a.xd16 = (float *)xaligned_alloc(64, (ng * 8u + 63u) & ~63u);
    return a;
}
static void jtq_v7_act_free(JTQV7Act *a) {
    free(a->x0); free(a->x1); free(a->x2); free(a->x3);
    free(a->xl); free(a->xh); free(a->xf);
    free(a->bsum16); free(a->bsum32); free(a->xd); free(a->xd16);
}
static void jtq_v7_act_pack(const JTQ2KQ8G32 *qx, uint32_t cols, JTQV7Act *a) {
    uint32_t ng = cols / 32u;
    for (uint32_t g = 0; g < ng; g++) {
        const int8_t *q = qx[g].q;
        uint32_t o4 = g * 8u;
        for (uint32_t i = 0; i < 8u; i++) {
            a->x0[o4 + i] = q[i * 4 + 0];
            a->x1[o4 + i] = q[i * 4 + 1];
            a->x2[o4 + i] = q[i * 4 + 2];
            a->x3[o4 + i] = q[i * 4 + 3];
        }
        memcpy(a->xl + g * 16u, q, 16u);
        memcpy(a->xh + g * 16u, q + 16u, 16u);
        memcpy(a->xf + g * 32u, q, 32u);
        a->bsum16[g * 2u + 0] = qx[g].bsum[0];
        a->bsum16[g * 2u + 1] = qx[g].bsum[1];
        a->bsum32[g] = (int32_t)qx[g].bsum[0] + (int32_t)qx[g].bsum[1];
        a->xd[g] = qx[g].d;
        a->xd16[g * 2u + 0] = qx[g].d;
        a->xd16[g * 2u + 1] = qx[g].d;
    }
}

/* ---------------- WHT256 (0 extra bytes!) ---------------- */
static inline void jtq_fwht256(float v[256]) {
    for (int len = 1; len < 256; len <<= 1) {
        for (int i = 0; i < 256; i += len << 1) {
            for (int j = 0; j < len; j++) {
                float a = v[i + j], b = v[i + j + len];
                v[i + j] = a + b;
                v[i + j + len] = a - b;
            }
        }
    }
    const float inv = 0.0625f; /* 1 / sqrt(256) */
    for (int i = 0; i < 256; i++) v[i] *= inv;
}
static inline void jtq_wht256_fwd(const float *in, float *out) {
    for (uint32_t i = 0; i < 256u; i++) out[i] = in[i] * jtq2k_wht_sign(i);
    jtq_fwht256(out);
}
static inline void jtq_wht256_inv(const float *in, float *out) {
    memcpy(out, in, 256u * 4u);
    jtq_fwht256(out);
    for (uint32_t i = 0; i < 256u; i++) out[i] *= jtq2k_wht_sign(i);
}

/* ---------------- JTQ2K v7 Quality Encoder ---------------- */
static inline float jtq2k_v7_make_qkx2(const float *x, uint8_t L[16], float *the_min) {
    float mn = x[0], mx = x[0];
    double sum_x = (double)x[0];
    for (int i = 1; i < 16; i++) {
        if (x[i] < mn) mn = x[i];
        if (x[i] > mx) mx = x[i];
        sum_x += (double)x[i];
    }
    if (mn > 0.0f) mn = 0.0f;
    if (mx <= mn) { memset(L, 0, 16); *the_min = -mn; return 0.0f; }
    float iscale = 3.0f / (mx - mn);
    float scale = 1.0f / iscale;
    double best_err = 0.0;
    for (int i = 0; i < 16; i++) {
        int l = jtq2k_rint_even(iscale * (x[i] - mn));
        if (l < 0) l = 0; else if (l > 3) l = 3;
        L[i] = (uint8_t)l;
        double df = (double)scale * l + (double)mn - (double)x[i];
        best_err += df * df;
    }
    /* Widened grid search: [-0.8..+2.0] covers outlier-stretched sub-blocks! */
    uint8_t Laux[16];
    for (int is = 0; is <= 11; is++) {
        float sc_try = (-0.8f + 0.25f * (float)is + 3.0f) / (mx - mn);
        if (sc_try <= 0.0f) continue;
        double sum_l = 0.0, sum_l2 = 0.0, sum_xl = 0.0;
        for (int i = 0; i < 16; i++) {
            int l = jtq2k_rint_even(sc_try * (x[i] - mn));
            if (l < 0) l = 0; else if (l > 3) l = 3;
            Laux[i] = (uint8_t)l;
            double fl = (double)l;
            sum_l += fl; sum_l2 += fl * fl; sum_xl += fl * (double)x[i];
        }
        double D = 16.0 * sum_l2 - sum_l * sum_l;
        if (D > 0.0) {
            double tsc = (16.0 * sum_xl - sum_x * sum_l) / D;
            double tmn = (sum_l2 * sum_x - sum_l * sum_xl) / D;
            if (tmn > 0.0) { tmn = 0.0; tsc = (sum_l2 > 0.0) ? (sum_xl / sum_l2) : 0.0; }
            double err = 0.0;
            for (int i = 0; i < 16; i++) {
                double df = tsc * (double)Laux[i] + tmn - (double)x[i];
                err += df * df;
            }
            if (err < best_err) {
                memcpy(L, Laux, 16); best_err = err;
                scale = (float)tsc; mn = (float)tmn;
            }
        }
    }
    *the_min = -mn;
    return scale;
}

static void jtq2k_v7_encode_row(const float *row_src, JTQ2KBlock *dst, uint32_t cols, int wht_mode) {
    /* wht_mode: 0=none, 1=WHT32, 2=WHT256 */
    uint32_t nb = cols / 256u;
    uint8_t L[256];
    float scales[16], mins[16], tmp[256];
    for (uint32_t b = 0; b < nb; b++) {
        const float *xb = row_src + (size_t)b * 256u;
        if (wht_mode == 1) { jtq2k_wht32_fwd_256(xb, tmp); xb = tmp; }
        else if (wht_mode == 2) { jtq_wht256_fwd(xb, tmp); xb = tmp; }

        float max_scale = 0.0f, max_min = 0.0f;
        for (int j = 0; j < 16; j++) {
            scales[j] = jtq2k_v7_make_qkx2(xb + j * 16, L + j * 16, &mins[j]);
            if (scales[j] > max_scale) max_scale = scales[j];
            if (mins[j] > max_min) max_min = mins[j];
        }
        float best_d = (max_scale > 0.0f) ? (max_scale / 15.0f) : 0.0f;
        float best_dm = (max_min > 0.0f) ? (max_min / 15.0f) : 0.0f;
        if (best_d > 0.0f) {
            float d0 = best_d, dm0 = best_dm;
            double best_err = 1e30;
            /* Wider outlier-resistant grid search: [0.52 .. 1.06] */
            for (int cs = 0; cs < 10; cs++) {
                float fac = 0.52f + 0.06f * (float)cs;
                float cd = d0 * fac, cdm = dm0 * fac;
                double err = 0.0;
                for (int j = 0; j < 16; j++) {
                    int sq = jtq2k_rint_even(scales[j] / cd);
                    if (sq > 15) sq = 15; else if (sq < 0) sq = 0;
                    int mq = (cdm > 0.0f) ? jtq2k_rint_even(mins[j] / cdm) : 0;
                    if (mq > 15) mq = 15; else if (mq < 0) mq = 0;
                    float dl = cd * (float)sq, ml = cdm * (float)mq;
                    for (int l = 0; l < 16; l++) {
                        float xv = xb[j * 16 + l];
                        int lq = (dl > 0.0f) ? jtq2k_rint_even((xv + ml) / dl) : 0;
                        if (lq < 0) lq = 0; else if (lq > 3) lq = 3;
                        double df = (double)dl * lq - (double)ml - (double)xv;
                        err += df * df;
                    }
                }
                if (err < best_err) { best_err = err; best_d = cd; best_dm = cdm; }
            }
        }
        if (best_d > 0.0f) {
            float isc = 1.0f / best_d;
            for (int j = 0; j < 16; j++) {
                int l = jtq2k_rint_even(isc * scales[j]);
                if (l > 15) l = 15; else if (l < 0) l = 0;
                dst[b].scales[j] = (uint8_t)l;
            }
            dst[b].d = jtq2k_f32_to_f16(best_d);
        } else {
            memset(dst[b].scales, 0, 16);
            dst[b].d = 0;
        }
        if (best_dm > 0.0f) {
            float isc = 1.0f / best_dm;
            for (int j = 0; j < 16; j++) {
                int l = jtq2k_rint_even(isc * mins[j]);
                if (l > 15) l = 15; else if (l < 0) l = 0;
                dst[b].scales[j] |= (uint8_t)(l << 4);
            }
            dst[b].dmin = jtq2k_f32_to_f16(best_dm);
        } else {
            dst[b].dmin = 0;
        }
        /* 5-pass alternating CD + final L quantization */
        for (int pass = 0; pass < 5; pass++) {
            float d = jtq2k_f16_to_f32(dst[b].d);
            float dm = jtq2k_f16_to_f32(dst[b].dmin);
            for (int j = 0; j < 16; j++) {
                float dl = d * (float)(dst[b].scales[j] & 0xFu);
                if (dl <= 0.0f) { memset(L + j * 16, 0, 16); continue; }
                float ml = dm * (float)((dst[b].scales[j] >> 4) & 0xFu);
                for (int ii = 0; ii < 16; ii++) {
                    int l = jtq2k_rint_even((xb[j * 16 + ii] + ml) / dl);
                    if (l < 0) l = 0; else if (l > 3) l = 3;
                    L[j * 16 + ii] = (uint8_t)l;
                }
            }
            if (pass == 4) break;
            if (d > 0.0f && dm > 0.0f) {
                for (int j = 0; j < 16; j++) {
                    double b0 = 0.0, b1 = 0.0, q2 = 0.0, q1 = 0.0;
                    for (int ii = 0; ii < 16; ii++) {
                        double lq = (double)L[j * 16 + ii];
                        double xv = (double)xb[j * 16 + ii];
                        q2 += lq * lq; q1 += lq; b0 += lq * xv; b1 += xv;
                    }
                    double det = 16.0 * q2 - q1 * q1;
                    if (det > 1e-12) {
                        double dl = (16.0 * b0 - q1 * b1) / det;
                        double ml = (q1 * b0 - q2 * b1) / det;
                        if (dl > 0.0 && ml >= 0.0) {
                            int nsc = jtq2k_rint_even((float)(dl / d));
                            int nm  = jtq2k_rint_even((float)(ml / dm));
                            if (nsc > 15) nsc = 15; else if (nsc < 0) nsc = 0;
                            if (nm > 15) nm = 15; else if (nm < 0) nm = 0;
                            dst[b].scales[j] = (uint8_t)(nsc | (nm << 4));
                        }
                    }
                }
            }
            double a00 = 0.0, a01 = 0.0, a11 = 0.0, b0 = 0.0, b1 = 0.0;
            for (int j = 0; j < 16; j++) {
                double s = (double)(dst[b].scales[j] & 0xFu);
                double m = (double)((dst[b].scales[j] >> 4) & 0xFu);
                for (int ii = 0; ii < 16; ii++) {
                    double u = s * (double)L[j * 16 + ii];
                    double v = -m;
                    double xv = (double)xb[j * 16 + ii];
                    a00 += u * u; a01 += u * v; a11 += v * v;
                    b0 += u * xv; b1 += v * xv;
                }
            }
            double det = a00 * a11 - a01 * a01;
            if (det > 1e-24) {
                double nd  = (a11 * b0 - a01 * b1) / det;
                double ndm = (a00 * b1 - a01 * b0) / det;
                if (nd > 0.0) dst[b].d = jtq2k_f32_to_f16((float)nd);
                if (ndm >= 0.0) dst[b].dmin = jtq2k_f32_to_f16((float)ndm);
            } else if (a00 > 1e-24 && b0 > 0.0) {
                dst[b].d = jtq2k_f32_to_f16((float)(b0 / a00));
            }
        }
        for (int idx = 0; idx < 64; idx++) {
            dst[b].qs[idx] = (uint8_t)(L[idx * 4] | (L[idx * 4 + 1] << 2) |
                                       (L[idx * 4 + 2] << 4) | (L[idx * 4 + 3] << 6));
        }
    }
}

static void jtq2k_dequant_row_mode(const JTQ2KBlock *src, float *out, uint32_t cols, int wht_mode) {
    uint32_t nb = cols / 256u;
    float tmp[256];
    for (uint32_t b = 0; b < nb; b++) {
        float d = jtq2k_f16_to_f32(src[b].d);
        float dm = jtq2k_f16_to_f32(src[b].dmin);
        float *dst = wht_mode ? tmp : (out + (size_t)b * 256u);
        for (int j = 0; j < 16; j++) {
            float dl = d * (float)(src[b].scales[j] & 0xFu);
            float ml = dm * (float)((src[b].scales[j] >> 4) & 0xFu);
            for (int l = 0; l < 16; l++) {
                int idx = j * 16 + l;
                int q = (src[b].qs[idx >> 2] >> ((idx & 3) * 2)) & 3;
                dst[idx] = dl * (float)q - ml;
            }
        }
        if (wht_mode == 1) jtq2k_wht32_inv_256(tmp, out + (size_t)b * 256u);
        else if (wht_mode == 2) jtq_wht256_inv(tmp, out + (size_t)b * 256u);
    }
}

/* ---------------- JTQ4K v7 Quality Encoder ---------------- */
static void jtq4k_v7_encode_row(const float *src, JTQ4KBlock *dst, uint32_t cols_pad, int wht_mode) {
    uint32_t nb = cols_pad / 32u;
    float wbuf[256];
    for (uint32_t b0 = 0; b0 < nb; ) {
        if (wht_mode == 2 && (b0 + 8u) <= nb) {
            jtq_wht256_fwd(src + (size_t)b0 * 32u, wbuf);
        }
        uint32_t nstep = (wht_mode == 2 && (b0 + 8u) <= nb) ? 8u : 1u;
        for (uint32_t sub = 0; sub < nstep; sub++) {
            uint32_t b = b0 + sub;
            float xb[32];
            if (wht_mode == 2 && nstep == 8u) {
                memcpy(xb, wbuf + sub * 32u, 32u * 4u);
            } else {
                uint32_t base = b * 32u;
                for (uint32_t i = 0; i < 32u; i++)
                    xb[i] = src[base + i] * (wht_mode == 1 ? jtq2k_wht_sign(base + i) : 1.0f);
                if (wht_mode == 1) jtq2k_fwht32(xb);
            }
            float am = 0.0f;
            for (uint32_t i = 0; i < 32u; i++) {
                float a = fabsf(xb[i]); if (a > am) am = a;
            }
            uint16_t best_df = 0u; float dr = 0.0f;
            if (am > 0.0f) {
                double best_err = 1e30;
                /* Wider clipping search [0.56 .. 1.04] catches heavy-tail outliers! */
                for (int m = 0; m < 13; m++) {
                    float fac = 1.04f - 0.04f * (float)m;
                    uint16_t df = jtq2k_f32_to_f16((am * fac) / 7.0f);
                    float d = jtq2k_f16_to_f32(df);
                    if (d <= 0.0f) continue;
                    float inv = 1.0f / d;
                    double err = 0.0;
                    for (uint32_t i = 0; i < 32u; i++) {
                        int q = jtq2k_rint_even(xb[i] * inv);
                        if (q < -8) q = -8; else if (q > 7) q = 7;
                        double e = (double)xb[i] - (double)d * (double)q;
                        err += e * e;
                    }
                    if (err < best_err) { best_err = err; best_df = df; dr = d; }
                }
                for (int p = 0; p < 4; p++) {
                    float inv = (dr > 0.0f) ? (1.0f / dr) : 0.0f;
                    double qx = 0.0, qq = 0.0;
                    for (uint32_t i = 0; i < 32u; i++) {
                        int q = jtq2k_rint_even(xb[i] * inv);
                        if (q < -8) q = -8; else if (q > 7) q = 7;
                        qx += (double)q * (double)xb[i];
                        qq += (double)q * (double)q;
                    }
                    if (qq > 0.0 && qx > 0.0) {
                        uint16_t ndf = jtq2k_f32_to_f16((float)(qx / qq));
                        if (ndf == best_df) break;
                        best_df = ndf; dr = jtq2k_f16_to_f32(best_df);
                    }
                }
            }
            dst[b].d = best_df;
            float inv = (dr > 0.0f) ? (1.0f / dr) : 0.0f;
            for (uint32_t i = 0; i < 16u; i++) {
                int q0 = jtq2k_rint_even(xb[i] * inv);
                int q1 = jtq2k_rint_even(xb[i + 16u] * inv);
                if (q0 < -8) q0 = -8; else if (q0 > 7) q0 = 7;
                if (q1 < -8) q1 = -8; else if (q1 > 7) q1 = 7;
                dst[b].qs[i] = (uint8_t)(((q0 + 8) & 15) | (((q1 + 8) & 15) << 4));
            }
        }
        b0 += nstep;
    }
}

/* ---------------- JTQ2K v7 Fast Kernels (Portable / AVX2 / AVX-512 VNNI) ---------------- */
static void jtq2k_matvec_v7_port4(const JTQ2KBlock *W, const JTQV7Act *a, uint32_t rows, uint32_t cols, float *out) {
    uint32_t nb = cols / 256u;
    uint32_t r = 0;
    for (; r + 4u <= rows; r += 4u) {
        const JTQ2KBlock *w0 = W + (size_t)(r + 0) * nb;
        const JTQ2KBlock *w1 = W + (size_t)(r + 1) * nb;
        const JTQ2KBlock *w2 = W + (size_t)(r + 2) * nb;
        const JTQ2KBlock *w3 = W + (size_t)(r + 3) * nb;
        float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
        for (uint32_t b = 0; b < nb; b++) {
            float d0 = jtq_f16_lut[w0[b].d], dm0 = jtq_f16_lut[w0[b].dmin];
            float d1 = jtq_f16_lut[w1[b].d], dm1 = jtq_f16_lut[w1[b].dmin];
            float d2 = jtq_f16_lut[w2[b].d], dm2 = jtq_f16_lut[w2[b].dmin];
            float d3 = jtq_f16_lut[w3[b].d], dm3 = jtq_f16_lut[w3[b].dmin];
            float sd0 = 0, sm0 = 0, sd1 = 0, sm1 = 0, sd2 = 0, sm2 = 0, sd3 = 0, sm3 = 0;
            const int8_t *x0 = a->x0 + b * 64u, *x1 = a->x1 + b * 64u;
            const int8_t *x2 = a->x2 + b * 64u, *x3 = a->x3 + b * 64u;
            const int16_t *bs = a->bsum16 + b * 16u;
            const float *xd = a->xd + b * 8u;
            for (int h = 0; h < 8; h++) {
                int32_t hs0=0,hm0=0, hs1=0,hm1=0, hs2=0,hm2=0, hs3=0,hm3=0;
                for (int hf = 0; hf < 2; hf++) {
                    int j = h * 2 + hf;
                    int32_t bsv = bs[j];
                    int32_t dt0=0,dt1=0,dt2=0,dt3=0;
                    for (int i = 0; i < 4; i++) {
                        int p = j * 4 + i;
                        int xv0 = x0[p], xv1 = x1[p], xv2 = x2[p], xv3 = x3[p];
                        uint8_t q0 = w0[b].qs[p], q1 = w1[b].qs[p], q2 = w2[b].qs[p], q3 = w3[b].qs[p];
                        dt0 += (int)(q0&3)*xv0 + (int)((q0>>2)&3)*xv1 + (int)((q0>>4)&3)*xv2 + (int)((q0>>6)&3)*xv3;
                        dt1 += (int)(q1&3)*xv0 + (int)((q1>>2)&3)*xv1 + (int)((q1>>4)&3)*xv2 + (int)((q1>>6)&3)*xv3;
                        dt2 += (int)(q2&3)*xv0 + (int)((q2>>2)&3)*xv1 + (int)((q2>>4)&3)*xv2 + (int)((q2>>6)&3)*xv3;
                        dt3 += (int)(q3&3)*xv0 + (int)((q3>>2)&3)*xv1 + (int)((q3>>4)&3)*xv2 + (int)((q3>>6)&3)*xv3;
                    }
                    uint8_t sb0=w0[b].scales[j], sb1=w1[b].scales[j], sb2=w2[b].scales[j], sb3=w3[b].scales[j];
                    hs0 += (sb0&15)*dt0; hm0 += (sb0>>4)*bsv;
                    hs1 += (sb1&15)*dt1; hm1 += (sb1>>4)*bsv;
                    hs2 += (sb2&15)*dt2; hm2 += (sb2>>4)*bsv;
                    hs3 += (sb3&15)*dt3; hm3 += (sb3>>4)*bsv;
                }
                float df = xd[h];
                sd0 += df * (float)hs0; sm0 += df * (float)hm0;
                sd1 += df * (float)hs1; sm1 += df * (float)hm1;
                sd2 += df * (float)hs2; sm2 += df * (float)hm2;
                sd3 += df * (float)hs3; sm3 += df * (float)hm3;
            }
            s0 += d0*sd0 - dm0*sm0; s1 += d1*sd1 - dm1*sm1;
            s2 += d2*sd2 - dm2*sm2; s3 += d3*sd3 - dm3*sm3;
        }
        out[r+0]=s0; out[r+1]=s1; out[r+2]=s2; out[r+3]=s3;
    }
    for (; r < rows; r++) {
        const JTQ2KBlock *w0 = W + (size_t)r * nb;
        float s0 = 0;
        for (uint32_t b = 0; b < nb; b++) {
            float d0 = jtq_f16_lut[w0[b].d], dm0 = jtq_f16_lut[w0[b].dmin];
            float sd0 = 0, sm0 = 0;
            const int8_t *x0 = a->x0 + b * 64u, *x1 = a->x1 + b * 64u;
            const int8_t *x2 = a->x2 + b * 64u, *x3 = a->x3 + b * 64u;
            const int16_t *bs = a->bsum16 + b * 16u;
            const float *xd = a->xd + b * 8u;
            for (int h = 0; h < 8; h++) {
                int32_t hs0 = 0, hm0 = 0;
                for (int hf = 0; hf < 2; hf++) {
                    int j = h * 2 + hf, dt0 = 0;
                    for (int i = 0; i < 4; i++) {
                        int p = j * 4 + i; uint8_t q0 = w0[b].qs[p];
                        dt0 += (int)(q0&3)*x0[p] + (int)((q0>>2)&3)*x1[p] + (int)((q0>>4)&3)*x2[p] + (int)((q0>>6)&3)*x3[p];
                    }
                    uint8_t sb0 = w0[b].scales[j];
                    hs0 += (sb0&15)*dt0; hm0 += (sb0>>4)*bs[j];
                }
                sd0 += xd[h]*(float)hs0; sm0 += xd[h]*(float)hm0;
            }
            s0 += d0*sd0 - dm0*sm0;
        }
        out[r] = s0;
    }
}

__attribute__((target("avx2,fma,f16c")))
static void jtq2k_matvec_v7_avx2(const JTQ2KBlock *W, const JTQV7Act *a, uint32_t rows, uint32_t cols, float *out) {
    uint32_t nb = cols / 256u;
    const __m256i m3 = _mm256_set1_epi8(3);
    const __m256i m15 = _mm256_set1_epi8(15);
    const __m256i ones16 = _mm256_set1_epi16(1);
    uint32_t r = 0;
    for (; r + 4u <= rows; r += 4u) {
        const JTQ2KBlock *wr[4] = { W+(size_t)r*nb, W+(size_t)(r+1)*nb, W+(size_t)(r+2)*nb, W+(size_t)(r+3)*nb };
        float acc[4] = {0,0,0,0};
        for (uint32_t b = 0; b < nb; b++) {
            const int8_t *px0 = a->x0 + b*64u, *px1 = a->x1 + b*64u, *px2 = a->x2 + b*64u, *px3 = a->x3 + b*64u;
            __m256i x0l = _mm256_loadu_si256((const __m256i*)px0), x0h = _mm256_loadu_si256((const __m256i*)(px0+32));
            __m256i x1l = _mm256_loadu_si256((const __m256i*)px1), x1h = _mm256_loadu_si256((const __m256i*)(px1+32));
            __m256i x2l = _mm256_loadu_si256((const __m256i*)px2), x2h = _mm256_loadu_si256((const __m256i*)(px2+32));
            __m256i x3l = _mm256_loadu_si256((const __m256i*)px3), x3h = _mm256_loadu_si256((const __m256i*)(px3+32));
            __m256i bsl = _mm256_cvtepi16_epi32(_mm_loadu_si128((const __m128i*)(a->bsum16 + b*16u)));
            __m256i bsh = _mm256_cvtepi16_epi32(_mm_loadu_si128((const __m128i*)(a->bsum16 + b*16u + 8)));
            __m256 xdl = _mm256_loadu_ps(a->xd16 + b*16u);
            __m256 xdh = _mm256_loadu_ps(a->xd16 + b*16u + 8);
            for (int k = 0; k < 4; k++) {
                const JTQ2KBlock *blk = &wr[k][b];
                __m256i ql = _mm256_loadu_si256((const __m256i*)blk->qs);
                __m256i qh = _mm256_loadu_si256((const __m256i*)(blk->qs+32));
                __m256i dl = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(ql, m3), x0l), ones16);
                dl = _mm256_add_epi32(dl, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(ql,2), m3), x1l), ones16));
                dl = _mm256_add_epi32(dl, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(ql,4), m3), x2l), ones16));
                dl = _mm256_add_epi32(dl, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(ql,6), m3), x3l), ones16));
                __m256i dh = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(qh, m3), x0h), ones16);
                dh = _mm256_add_epi32(dh, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(qh,2), m3), x1h), ones16));
                dh = _mm256_add_epi32(dh, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(qh,4), m3), x2h), ones16));
                dh = _mm256_add_epi32(dh, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(qh,6), m3), x3h), ones16));
                __m128i scb = _mm_loadu_si128((const __m128i*)blk->scales);
                __m256i sc16 = _mm256_cvtepu8_epi32(_mm_and_si128(scb, _mm256_castsi256_si128(m15)));
                __m256i sch  = _mm256_cvtepu8_epi32(_mm_and_si128(_mm_srli_si128(scb, 8), _mm256_castsi256_si128(m15)));
                __m256i mnl  = _mm256_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(scb, 4), _mm256_castsi256_si128(m15)));
                __m256i mnh  = _mm256_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(_mm_srli_si128(scb, 8), 4), _mm256_castsi256_si128(m15)));
                __m256 sd = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_mullo_epi32(dl, sc16)), xdl,
                                            _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_mullo_epi32(dh, sch)), xdh));
                __m256 sm = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_mullo_epi32(bsl, mnl)), xdl,
                                            _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_mullo_epi32(bsh, mnh)), xdh));
                __m256 d_f = _mm256_set1_ps(_cvtsh_ss(blk->d));
                __m256 dm_f = _mm256_set1_ps(_cvtsh_ss(blk->dmin));
                __m256 comb = _mm256_fmsub_ps(d_f, sd, _mm256_mul_ps(dm_f, sm));
                __m128 hi = _mm256_extractf128_ps(comb, 1);
                __m128 s = _mm_add_ps(_mm256_castps256_ps128(comb), hi);
                s = _mm_add_ps(s, _mm_movehl_ps(s, s));
                s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
                acc[k] += _mm_cvtss_f32(s);
            }
        }
        out[r+0]=acc[0]; out[r+1]=acc[1]; out[r+2]=acc[2]; out[r+3]=acc[3];
    }
    for (; r < rows; r++) {
        float tmp[4]; (void)tmp;
        const JTQ2KBlock *blk0 = W + (size_t)r * nb;
        float acc = 0.0f;
        for (uint32_t b = 0; b < nb; b++) {
            const JTQ2KBlock *blk = &blk0[b];
            __m256i ql = _mm256_loadu_si256((const __m256i*)blk->qs);
            __m256i qh = _mm256_loadu_si256((const __m256i*)(blk->qs+32));
            const int8_t *px0 = a->x0 + b*64u, *px1 = a->x1 + b*64u, *px2 = a->x2 + b*64u, *px3 = a->x3 + b*64u;
            __m256i dl = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(ql, m3), _mm256_loadu_si256((const __m256i*)px0)), ones16);
            dl = _mm256_add_epi32(dl, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(ql,2), m3), _mm256_loadu_si256((const __m256i*)px1)), ones16));
            dl = _mm256_add_epi32(dl, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(ql,4), m3), _mm256_loadu_si256((const __m256i*)px2)), ones16));
            dl = _mm256_add_epi32(dl, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(ql,6), m3), _mm256_loadu_si256((const __m256i*)px3)), ones16));
            __m256i dh = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(qh, m3), _mm256_loadu_si256((const __m256i*)(px0+32))), ones16);
            dh = _mm256_add_epi32(dh, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(qh,2), m3), _mm256_loadu_si256((const __m256i*)(px1+32))), ones16));
            dh = _mm256_add_epi32(dh, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(qh,4), m3), _mm256_loadu_si256((const __m256i*)(px2+32))), ones16));
            dh = _mm256_add_epi32(dh, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(qh,6), m3), _mm256_loadu_si256((const __m256i*)(px3+32))), ones16));
            __m128i scb = _mm_loadu_si128((const __m128i*)blk->scales);
            __m256i sc16 = _mm256_cvtepu8_epi32(_mm_and_si128(scb, _mm256_castsi256_si128(m15)));
            __m256i sch  = _mm256_cvtepu8_epi32(_mm_and_si128(_mm_srli_si128(scb, 8), _mm256_castsi256_si128(m15)));
            __m256i mnl  = _mm256_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(scb, 4), _mm256_castsi256_si128(m15)));
            __m256i mnh  = _mm256_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(_mm_srli_si128(scb, 8), 4), _mm256_castsi256_si128(m15)));
            __m256i bsl = _mm256_cvtepi16_epi32(_mm_loadu_si128((const __m128i*)(a->bsum16 + b*16u)));
            __m256i bsh = _mm256_cvtepi16_epi32(_mm_loadu_si128((const __m128i*)(a->bsum16 + b*16u + 8)));
            __m256 xdl = _mm256_loadu_ps(a->xd16 + b*16u);
            __m256 xdh = _mm256_loadu_ps(a->xd16 + b*16u + 8);
            __m256 sd = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_mullo_epi32(dl, sc16)), xdl,
                                        _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_mullo_epi32(dh, sch)), xdh));
            __m256 sm = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_mullo_epi32(bsl, mnl)), xdl,
                                        _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_mullo_epi32(bsh, mnh)), xdh));
            __m256 comb = _mm256_fmsub_ps(_mm256_set1_ps(_cvtsh_ss(blk->d)), sd, _mm256_mul_ps(_mm256_set1_ps(_cvtsh_ss(blk->dmin)), sm));
            __m128 s = _mm_add_ps(_mm256_castps256_ps128(comb), _mm256_extractf128_ps(comb, 1));
            s = _mm_add_ps(s, _mm_movehl_ps(s, s));
            s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
            acc += _mm_cvtss_f32(s);
        }
        out[r] = acc;
    }
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma")))
static void jtq2k_matvec_v7_vnni(const JTQ2KBlock *W, const JTQV7Act *a, uint32_t rows, uint32_t cols, float *out) {
    uint32_t nb = cols / 256u;
    const __m512i m3 = _mm512_set1_epi8(3);
    const __m128i m15 = _mm_set1_epi8(15);
    uint32_t r = 0;
    for (; r + 4u <= rows; r += 4u) {
        const JTQ2KBlock *w0 = W + (size_t)(r+0)*nb;
        const JTQ2KBlock *w1 = W + (size_t)(r+1)*nb;
        const JTQ2KBlock *w2 = W + (size_t)(r+2)*nb;
        const JTQ2KBlock *w3 = W + (size_t)(r+3)*nb;
        __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
        __m512 a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
        for (uint32_t b = 0; b < nb; b++) {
            /* ONE load of all 256 weights' x-lanes + bsum + xd! */
            __m512i x0 = _mm512_loadu_si512(a->x0 + b*64u);
            __m512i x1 = _mm512_loadu_si512(a->x1 + b*64u);
            __m512i x2 = _mm512_loadu_si512(a->x2 + b*64u);
            __m512i x3 = _mm512_loadu_si512(a->x3 + b*64u);
            __m512i bs = _mm512_cvtepi16_epi32(_mm256_loadu_si256((const __m256i*)(a->bsum16 + b*16u)));
            __m512  xd = _mm512_loadu_ps(a->xd16 + b*16u);

            #define JTQ2K_VNNI_STEP(wk, accv) do { \
                __m512i q = _mm512_loadu_si512((wk)[b].qs); \
                __m512i dt = _mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_and_si512(q, m3), x0); \
                dt = _mm512_dpbusd_epi32(dt, _mm512_and_si512(_mm512_srli_epi16(q, 2), m3), x1); \
                dt = _mm512_dpbusd_epi32(dt, _mm512_and_si512(_mm512_srli_epi16(q, 4), m3), x2); \
                dt = _mm512_dpbusd_epi32(dt, _mm512_and_si512(_mm512_srli_epi16(q, 6), m3), x3); \
                __m128i sb = _mm_loadu_si128((const __m128i*)(wk)[b].scales); \
                __m512i sc = _mm512_cvtepu8_epi32(_mm_and_si128(sb, m15)); \
                __m512i mn = _mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(sb, 4), m15)); \
                __m512i pd = _mm512_mullo_epi32(dt, sc); \
                __m512i pm = _mm512_mullo_epi32(bs, mn); \
                __m512  dv = _mm512_set1_ps(_cvtsh_ss((wk)[b].d)); \
                __m512  mv = _mm512_set1_ps(_cvtsh_ss((wk)[b].dmin)); \
                __m512  term = _mm512_fmsub_ps(dv, _mm512_cvtepi32_ps(pd), _mm512_mul_ps(mv, _mm512_cvtepi32_ps(pm))); \
                (accv) = _mm512_fmadd_ps(term, xd, (accv)); \
            } while (0)

            JTQ2K_VNNI_STEP(w0, a0);
            JTQ2K_VNNI_STEP(w1, a1);
            JTQ2K_VNNI_STEP(w2, a2);
            JTQ2K_VNNI_STEP(w3, a3);
            #undef JTQ2K_VNNI_STEP
        }
        out[r+0] = _mm512_reduce_add_ps(a0);
        out[r+1] = _mm512_reduce_add_ps(a1);
        out[r+2] = _mm512_reduce_add_ps(a2);
        out[r+3] = _mm512_reduce_add_ps(a3);
    }
    for (; r < rows; r++) {
        const JTQ2KBlock *w0 = W + (size_t)r * nb;
        __m512 a0 = _mm512_setzero_ps();
        for (uint32_t b = 0; b < nb; b++) {
            __m512i x0 = _mm512_loadu_si512(a->x0 + b*64u);
            __m512i x1 = _mm512_loadu_si512(a->x1 + b*64u);
            __m512i x2 = _mm512_loadu_si512(a->x2 + b*64u);
            __m512i x3 = _mm512_loadu_si512(a->x3 + b*64u);
            __m512i bs = _mm512_cvtepi16_epi32(_mm256_loadu_si256((const __m256i*)(a->bsum16 + b*16u)));
            __m512  xd = _mm512_loadu_ps(a->xd16 + b*16u);
            __m512i q = _mm512_loadu_si512(w0[b].qs);
            __m512i dt = _mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_and_si512(q, m3), x0);
            dt = _mm512_dpbusd_epi32(dt, _mm512_and_si512(_mm512_srli_epi16(q, 2), m3), x1);
            dt = _mm512_dpbusd_epi32(dt, _mm512_and_si512(_mm512_srli_epi16(q, 4), m3), x2);
            dt = _mm512_dpbusd_epi32(dt, _mm512_and_si512(_mm512_srli_epi16(q, 6), m3), x3);
            __m128i sb = _mm_loadu_si128((const __m128i*)w0[b].scales);
            __m512i sc = _mm512_cvtepu8_epi32(_mm_and_si128(sb, m15));
            __m512i mn = _mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(sb, 4), m15));
            __m512 term = _mm512_fmsub_ps(_mm512_set1_ps(_cvtsh_ss(w0[b].d)), _mm512_cvtepi32_ps(_mm512_mullo_epi32(dt, sc)),
                                          _mm512_mul_ps(_mm512_set1_ps(_cvtsh_ss(w0[b].dmin)), _mm512_cvtepi32_ps(_mm512_mullo_epi32(bs, mn))));
            a0 = _mm512_fmadd_ps(term, xd, a0);
        }
        out[r] = _mm512_reduce_add_ps(a0);
    }
}

/* ---------------- JTQ4K v7 Fast Kernels (Zero-Sub bsum fold + 4-row lockstep) ---------------- */
static void jtq4k_matvec_v7_port4(const JTQ4KBlock *W, const JTQV7Act *a, uint32_t rows, uint32_t cols, float *out) {
    uint32_t nb = cols / 32u;
    uint32_t r = 0;
    for (; r + 4u <= rows; r += 4u) {
        const JTQ4KBlock *w0=W+(size_t)r*nb, *w1=W+(size_t)(r+1)*nb, *w2=W+(size_t)(r+2)*nb, *w3=W+(size_t)(r+3)*nb;
        float s0=0,s1=0,s2=0,s3=0;
        for (uint32_t b = 0; b < nb; b++) {
            const int8_t *xl = a->xl + b*16u, *xh = a->xh + b*16u;
            int32_t b8 = a->bsum32[b] * 8;
            float xd = a->xd[b];
            int32_t d0=0,d1=0,d2=0,d3=0;
            for (int i = 0; i < 16; i++) {
                int vl = xl[i], vh = xh[i];
                uint8_t p0=w0[b].qs[i], p1=w1[b].qs[i], p2=w2[b].qs[i], p3=w3[b].qs[i];
                d0 += (int)(p0&15)*vl + (int)(p0>>4)*vh;
                d1 += (int)(p1&15)*vl + (int)(p1>>4)*vh;
                d2 += (int)(p2&15)*vl + (int)(p2>>4)*vh;
                d3 += (int)(p3&15)*vl + (int)(p3>>4)*vh;
            }
            s0 += jtq_f16_lut[w0[b].d] * xd * (float)(d0 - b8);
            s1 += jtq_f16_lut[w1[b].d] * xd * (float)(d1 - b8);
            s2 += jtq_f16_lut[w2[b].d] * xd * (float)(d2 - b8);
            s3 += jtq_f16_lut[w3[b].d] * xd * (float)(d3 - b8);
        }
        out[r+0]=s0; out[r+1]=s1; out[r+2]=s2; out[r+3]=s3;
    }
    for (; r < rows; r++) {
        const JTQ4KBlock *w0 = W + (size_t)r*nb; float s0=0;
        for (uint32_t b = 0; b < nb; b++) {
            const int8_t *xl = a->xl + b*16u, *xh = a->xh + b*16u;
            int32_t d0=0;
            for (int i = 0; i < 16; i++) { uint8_t p0=w0[b].qs[i]; d0 += (int)(p0&15)*xl[i] + (int)(p0>>4)*xh[i]; }
            s0 += jtq_f16_lut[w0[b].d] * a->xd[b] * (float)(d0 - a->bsum32[b]*8);
        }
        out[r]=s0;
    }
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma")))
static void jtq4k_matvec_v7_vnni(const JTQ4KBlock *W, const JTQV7Act *a, uint32_t rows, uint32_t cols, float *out) {
    /* 4 blocks (128 weights) per zmm! Each block gives 4 int32 lanes summed via vpdpbusd -> exact 16 lanes */
    uint32_t nb = cols / 32u;
    const __m512i m15 = _mm512_set1_epi8(15);
    const __m128i m15_128 = _mm_set1_epi8(15);
    const __m512i eight = _mm512_set1_epi32(8);
    uint32_t r = 0;
    for (; r + 4u <= rows; r += 4u) {
        const JTQ4KBlock *w0=W+(size_t)r*nb, *w1=W+(size_t)(r+1)*nb, *w2=W+(size_t)(r+2)*nb, *w3=W+(size_t)(r+3)*nb;
        __m512 a0=_mm512_setzero_ps(), a1=_mm512_setzero_ps(), a2=_mm512_setzero_ps(), a3=_mm512_setzero_ps();
        uint32_t b = 0;
        for (; b + 4u <= nb; b += 4u) {
            __m512i xl = _mm512_loadu_si512(a->xl + b*16u);
            __m512i xh = _mm512_loadu_si512(a->xh + b*16u);
            /* Broadcast each block's xd & bsum32 across its 4 int32 lanes */
            __m128 xdv = _mm_loadu_ps(a->xd + b);
            __m128i bsv = _mm_loadu_si128((const __m128i*)(a->bsum32 + b));
            #define JTQ4K_LOAD4(wk, qv, dv) do { \
                __m128i p0 = _mm_loadu_si128((const __m128i*)(wk)[b+0].qs); \
                __m128i p1 = _mm_loadu_si128((const __m128i*)(wk)[b+1].qs); \
                __m128i p2 = _mm_loadu_si128((const __m128i*)(wk)[b+2].qs); \
                __m128i p3 = _mm_loadu_si128((const __m128i*)(wk)[b+3].qs); \
                __m512i lo = _mm512_inserti32x4(_mm512_inserti32x4(_mm512_castsi128_si512(p0), p1, 1), p2, 2); \
                qv = _mm512_inserti32x4(lo, p3, 3); \
                __m128i dh = _mm_set_epi16(0,0,0,0, (short)(wk)[b+3].d, (short)(wk)[b+2].d, (short)(wk)[b+1].d, (short)(wk)[b+0].d); \
                dv = _mm_cvtph_ps(dh); \
            } while (0)
            #define JTQ4K_VNNI4(wk, accv) do { \
                __m512i q; __m128 wd; \
                JTQ4K_LOAD4(wk, q, wd); \
                __m512i dt = _mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_and_si512(q, m15), xl); \
                dt = _mm512_dpbusd_epi32(dt, _mm512_and_si512(_mm512_srli_epi16(q, 4), m15), xh); \
                /* Reduce 4 lanes per 128-bit chunk to 4 floats! */ \
                __m256i s256 = _mm256_add_epi32(_mm512_castsi512_si256(dt), _mm512_extracti64x4_epi64(dt, 1)); \
                (void)s256; \
                __m128i r0 = _mm512_extracti32x4_epi32(dt, 0); \
                __m128i r1 = _mm512_extracti32x4_epi32(dt, 1); \
                __m128i r2 = _mm512_extracti32x4_epi32(dt, 2); \
                __m128i r3 = _mm512_extracti32x4_epi32(dt, 3); \
                __m128i t01 = _mm_hadd_epi32(r0, r1); \
                __m128i t23 = _mm_hadd_epi32(r2, r3); \
                __m128i sum4 = _mm_hadd_epi32(t01, t23); \
                __m128i corr = _mm_sub_epi32(sum4, _mm_slli_epi32(bsv, 3)); \
                __m128 sc = _mm_mul_ps(wd, xdv); \
                __m128 prod = _mm_mul_ps(sc, _mm_cvtepi32_ps(corr)); \
                (accv) = _mm512_insertf32x4(accv, _mm_add_ps(_mm512_castps512_ps128(accv), prod), 0); \
            } while (0)
            (void)m15_128; (void)eight;
            JTQ4K_VNNI4(w0, a0);
            JTQ4K_VNNI4(w1, a1);
            JTQ4K_VNNI4(w2, a2);
            JTQ4K_VNNI4(w3, a3);
            #undef JTQ4K_LOAD4
            #undef JTQ4K_VNNI4
        }
        float s0 = _mm512_reduce_add_ps(a0), s1 = _mm512_reduce_add_ps(a1);
        float s2 = _mm512_reduce_add_ps(a2), s3 = _mm512_reduce_add_ps(a3);
        for (; b < nb; b++) {
            int32_t b8 = a->bsum32[b] * 8; float xd = a->xd[b];
            const int8_t *xl = a->xl + b*16u, *xh = a->xh + b*16u;
            int d0=0,d1=0,d2=0,d3=0;
            for (int i=0;i<16;i++){
                uint8_t p0=w0[b].qs[i],p1=w1[b].qs[i],p2=w2[b].qs[i],p3=w3[b].qs[i];
                d0+=(p0&15)*xl[i]+(p0>>4)*xh[i]; d1+=(p1&15)*xl[i]+(p1>>4)*xh[i];
                d2+=(p2&15)*xl[i]+(p2>>4)*xh[i]; d3+=(p3&15)*xl[i]+(p3>>4)*xh[i];
            }
            s0+=_cvtsh_ss(w0[b].d)*xd*(float)(d0-b8); s1+=_cvtsh_ss(w1[b].d)*xd*(float)(d1-b8);
            s2+=_cvtsh_ss(w2[b].d)*xd*(float)(d2-b8); s3+=_cvtsh_ss(w3[b].d)*xd*(float)(d3-b8);
        }
        out[r+0]=s0; out[r+1]=s1; out[r+2]=s2; out[r+3]=s3;
    }
    for (; r < rows; r++) {
        const JTQ4KBlock *w0 = W + (size_t)r*nb; float s0=0;
        for (uint32_t b=0;b<nb;b++){
            int d0=0; const int8_t *xl=a->xl+b*16u,*xh=a->xh+b*16u;
            for (int i=0;i<16;i++){ uint8_t p0=w0[b].qs[i]; d0+=(p0&15)*xl[i]+(p0>>4)*xh[i]; }
            s0+=_cvtsh_ss(w0[b].d)*a->xd[b]*(float)(d0-a->bsum32[b]*8);
        }
        out[r]=s0;
    }
}

/* Even cleaner: AVX-512 VNNI 128-bit accumulator-free per-block JTQ4K using 4x128 hadd in registers */
__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma")))
static void jtq4k_matvec_v7_vnni_b(const JTQ4KBlock *W, const JTQV7Act *a, uint32_t rows, uint32_t cols, float *out) {
    uint32_t nb = cols / 32u;
    const __m512i m15 = _mm512_set1_epi8(15);
    const __m512i perm_b = _mm512_set_epi32(15,11,7,3, 14,10,6,2, 13,9,5,1, 12,8,4,0);
    uint32_t r = 0;
    for (; r + 4u <= rows; r += 4u) {
        const JTQ4KBlock *w0=W+(size_t)r*nb, *w1=W+(size_t)(r+1)*nb, *w2=W+(size_t)(r+2)*nb, *w3=W+(size_t)(r+3)*nb;
        __m512 a0=_mm512_setzero_ps(), a1=_mm512_setzero_ps(), a2=_mm512_setzero_ps(), a3=_mm512_setzero_ps();
        uint32_t b = 0;
        for (; b + 4u <= nb; b += 4u) {
            __m512i xl = _mm512_loadu_si512(a->xl + b*16u);
            __m512i xh = _mm512_loadu_si512(a->xh + b*16u);
            __m128 xdv = _mm_loadu_ps(a->xd + b);
            __m128i bsv = _mm_slli_epi32(_mm_loadu_si128((const __m128i*)(a->bsum32 + b)), 3);
            __m128 accs[4];
            const JTQ4KBlock *ws[4] = {w0, w1, w2, w3};
            __m128 *av[4] = {&accs[0], &accs[1], &accs[2], &accs[3]}; (void)av;
            for (int k = 0; k < 4; k++) {
                const JTQ4KBlock *wk = ws[k] + b;
                __m512i q = _mm512_inserti32x4(_mm512_inserti32x4(_mm512_inserti32x4(
                    _mm512_castsi128_si512(_mm_loadu_si128((const __m128i*)wk[0].qs)),
                    _mm_loadu_si128((const __m128i*)wk[1].qs), 1),
                    _mm_loadu_si128((const __m128i*)wk[2].qs), 2),
                    _mm_loadu_si128((const __m128i*)wk[3].qs), 3);
                __m512i dt = _mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_and_si512(q, m15), xl);
                dt = _mm512_dpbusd_epi32(dt, _mm512_and_si512(_mm512_srli_epi16(q, 4), m15), xh);
                /* Transpose 4x4 int32 inside zmm so each 128-bit lane holds 1 position across all 4 blocks! */
                __m512i tp = _mm512_permutexvar_epi32(perm_b, dt);
                __m128i s = _mm_add_epi32(
                    _mm_add_epi32(_mm512_extracti32x4_epi32(tp, 0), _mm512_extracti32x4_epi32(tp, 1)),
                    _mm_add_epi32(_mm512_extracti32x4_epi32(tp, 2), _mm512_extracti32x4_epi32(tp, 3)));
                __m128i corr = _mm_sub_epi32(s, bsv);
                __m128i dh = _mm_set_epi16(0,0,0,0, (short)wk[3].d, (short)wk[2].d, (short)wk[1].d, (short)wk[0].d);
                accs[k] = _mm_mul_ps(_mm_mul_ps(_mm_cvtph_ps(dh), xdv), _mm_cvtepi32_ps(corr));
            }
            a0 = _mm512_castps128_ps512(_mm_add_ps(_mm512_castps512_ps128(a0), accs[0]));
            a1 = _mm512_castps128_ps512(_mm_add_ps(_mm512_castps512_ps128(a1), accs[1]));
            a2 = _mm512_castps128_ps512(_mm_add_ps(_mm512_castps512_ps128(a2), accs[2]));
            a3 = _mm512_castps128_ps512(_mm_add_ps(_mm512_castps512_ps128(a3), accs[3]));
        }
        __m128 s0v = _mm512_castps512_ps128(a0);
        __m128 s1v = _mm512_castps512_ps128(a1);
        __m128 s2v = _mm512_castps512_ps128(a2);
        __m128 s3v = _mm512_castps512_ps128(a3);
        float s0 = _mm512_reduce_add_ps(_mm512_insertf32x4(_mm512_setzero_ps(), s0v, 0));
        float s1 = _mm512_reduce_add_ps(_mm512_insertf32x4(_mm512_setzero_ps(), s1v, 0));
        float s2 = _mm512_reduce_add_ps(_mm512_insertf32x4(_mm512_setzero_ps(), s2v, 0));
        float s3 = _mm512_reduce_add_ps(_mm512_insertf32x4(_mm512_setzero_ps(), s3v, 0));
        for (; b < nb; b++) {
            int32_t b8 = a->bsum32[b] * 8; float xd = a->xd[b];
            const int8_t *xl = a->xl + b*16u, *xh = a->xh + b*16u;
            int d0=0,d1=0,d2=0,d3=0;
            for (int i=0;i<16;i++){
                uint8_t p0=w0[b].qs[i],p1=w1[b].qs[i],p2=w2[b].qs[i],p3=w3[b].qs[i];
                d0+=(p0&15)*xl[i]+(p0>>4)*xh[i]; d1+=(p1&15)*xl[i]+(p1>>4)*xh[i];
                d2+=(p2&15)*xl[i]+(p2>>4)*xh[i]; d3+=(p3&15)*xl[i]+(p3>>4)*xh[i];
            }
            s0+=_cvtsh_ss(w0[b].d)*xd*(float)(d0-b8); s1+=_cvtsh_ss(w1[b].d)*xd*(float)(d1-b8);
            s2+=_cvtsh_ss(w2[b].d)*xd*(float)(d2-b8); s3+=_cvtsh_ss(w3[b].d)*xd*(float)(d3-b8);
        }
        out[r+0]=s0; out[r+1]=s1; out[r+2]=s2; out[r+3]=s3;
    }
    for (; r < rows; r++) {
        const JTQ4KBlock *w0 = W + (size_t)r*nb; float s0=0;
        for (uint32_t b=0;b<nb;b++){
            int d0=0; const int8_t *xl=a->xl+b*16u,*xh=a->xh+b*16u;
            for (int i=0;i<16;i++){ uint8_t p0=w0[b].qs[i]; d0+=(p0&15)*xl[i]+(p0>>4)*xh[i]; }
            s0+=_cvtsh_ss(w0[b].d)*a->xd[b]*(float)(d0-a->bsum32[b]*8);
        }
        out[r]=s0;
    }
}

/* ---------------- JTQ4K v7 AVX-512 4x16-byte direct contiguous load (fastest possible!) ---------------- */
__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma")))
static void jtq4k_matvec_v7_vnni_c(const JTQ4KBlock *W, const JTQV7Act *a, uint32_t rows, uint32_t cols, float *out) {
    /* Accumulate 4 rows using 2-block ymm (64 weights) or 4-block zmm with _mm512_maddubs / vpdpbusd
     * Zero permute! Use _mm512_set_epi32? No, just pack two 32-byte blocks per ymm/zmm and FMADD into 4 float regs */
    uint32_t nb = cols / 32u;
    const __m256i m15 = _mm256_set1_epi8(15);
    uint32_t r = 0;
    for (; r + 4u <= rows; r += 4u) {
        const JTQ4KBlock *w0=W+(size_t)r*nb, *w1=W+(size_t)(r+1)*nb, *w2=W+(size_t)(r+2)*nb, *w3=W+(size_t)(r+3)*nb;
        float s0=0,s1=0,s2=0,s3=0;
        __m256 a0=_mm256_setzero_ps(), a1=_mm256_setzero_ps(), a2=_mm256_setzero_ps(), a3=_mm256_setzero_ps();
        uint32_t b = 0;
        for (; b + 2u <= nb; b += 2u) {
            __m256i xl = _mm256_loadu_si256((const __m256i*)(a->xl + b*16u));
            __m256i xh = _mm256_loadu_si256((const __m256i*)(a->xh + b*16u));
            __m256i bsv = _mm256_set_epi32(
                a->bsum32[b+1]<<3, 0,0,0, a->bsum32[b]<<3, 0,0,0); (void)bsv;
            int32_t b8_0 = a->bsum32[b]<<3, b8_1 = a->bsum32[b+1]<<3;
            float xd0 = a->xd[b], xd1 = a->xd[b+1];
            #define JTQ4K_2B(wk, accs) do { \
                __m256i q = _mm256_set_m128i(_mm_loadu_si128((const __m128i*)(wk)[b+1].qs), _mm_loadu_si128((const __m128i*)(wk)[b].qs)); \
                __m256i dt = _mm256_dpbusd_epi32(_mm256_setzero_si256(), _mm256_and_si256(q, m15), xl); \
                dt = _mm256_dpbusd_epi32(dt, _mm256_and_si256(_mm256_srli_epi16(q, 4), m15), xh); \
                __m128i lo = _mm256_castsi256_si128(dt); \
                __m128i hi = _mm256_extracti128_si256(dt, 1); \
                lo = _mm_add_epi32(lo, _mm_srli_si128(lo, 8)); lo = _mm_add_epi32(lo, _mm_srli_si128(lo, 4)); \
                hi = _mm_add_epi32(hi, _mm_srli_si128(hi, 8)); hi = _mm_add_epi32(hi, _mm_srli_si128(hi, 4)); \
                (accs) += _cvtsh_ss((wk)[b].d) * xd0 * (float)(_mm_cvtsi128_si32(lo) - b8_0) \
                        + _cvtsh_ss((wk)[b+1].d) * xd1 * (float)(_mm_cvtsi128_si32(hi) - b8_1); \
            } while (0)
            (void)a0;(void)a1;(void)a2;(void)a3;
            JTQ4K_2B(w0, s0); JTQ4K_2B(w1, s1); JTQ4K_2B(w2, s2); JTQ4K_2B(w3, s3);
            #undef JTQ4K_2B
        }
        for (; b < nb; b++) {
            int32_t b8 = a->bsum32[b]<<3; float xd = a->xd[b];
            const int8_t *xl=a->xl+b*16u,*xh=a->xh+b*16u;
            int d0=0,d1=0,d2=0,d3=0;
            for (int i=0;i<16;i++){
                uint8_t p0=w0[b].qs[i],p1=w1[b].qs[i],p2=w2[b].qs[i],p3=w3[b].qs[i];
                d0+=(p0&15)*xl[i]+(p0>>4)*xh[i]; d1+=(p1&15)*xl[i]+(p1>>4)*xh[i];
                d2+=(p2&15)*xl[i]+(p2>>4)*xh[i]; d3+=(p3&15)*xl[i]+(p3>>4)*xh[i];
            }
            s0+=_cvtsh_ss(w0[b].d)*xd*(float)(d0-b8); s1+=_cvtsh_ss(w1[b].d)*xd*(float)(d1-b8);
            s2+=_cvtsh_ss(w2[b].d)*xd*(float)(d2-b8); s3+=_cvtsh_ss(w3[b].d)*xd*(float)(d3-b8);
        }
        out[r+0]=s0; out[r+1]=s1; out[r+2]=s2; out[r+3]=s3;
    }
    for (; r < rows; r++) {
        const JTQ4KBlock *w0 = W + (size_t)r*nb; float s0=0;
        for (uint32_t b=0;b<nb;b++){
            int d0=0; const int8_t *xl=a->xl+b*16u,*xh=a->xh+b*16u;
            for (int i=0;i<16;i++){ uint8_t p0=w0[b].qs[i]; d0+=(p0&15)*xl[i]+(p0>>4)*xh[i]; }
            s0+=_cvtsh_ss(w0[b].d)*a->xd[b]*(float)(d0-a->bsum32[b]*8);
        }
        out[r]=s0;
    }
}

/* ---------------- JTQ4K v7 AVX2 (Zero-Sub maddubs + 4-row lockstep) ---------------- */
__attribute__((target("avx2,fma,f16c")))
static void jtq4k_matvec_v7_avx2(const JTQ4KBlock *W, const JTQV7Act *a, uint32_t rows, uint32_t cols, float *out) {
    uint32_t nb = cols / 32u;
    const __m256i m15 = _mm256_set1_epi8(15);
    const __m256i ones = _mm256_set1_epi16(1);
    uint32_t r = 0;
    for (; r + 4u <= rows; r += 4u) {
        const JTQ4KBlock *w0=W+(size_t)r*nb, *w1=W+(size_t)(r+1)*nb, *w2=W+(size_t)(r+2)*nb, *w3=W+(size_t)(r+3)*nb;
        float s0=0,s1=0,s2=0,s3=0;
        uint32_t b = 0;
        for (; b + 2u <= nb; b += 2u) {
            __m256i xl = _mm256_loadu_si256((const __m256i*)(a->xl + b*16u));
            __m256i xh = _mm256_loadu_si256((const __m256i*)(a->xh + b*16u));
            int32_t b8_0 = a->bsum32[b]<<3, b8_1 = a->bsum32[b+1]<<3;
            float xd0 = a->xd[b], xd1 = a->xd[b+1];
            #define JTQ4K_A2(wk, accs) do { \
                __m256i q = _mm256_set_m128i(_mm_loadu_si128((const __m128i*)(wk)[b+1].qs), _mm_loadu_si128((const __m128i*)(wk)[b].qs)); \
                __m256i dt = _mm256_madd_epi16(_mm256_add_epi16( \
                    _mm256_maddubs_epi16(_mm256_and_si256(q, m15), xl), \
                    _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(q, 4), m15), xh)), ones); \
                __m128i lo = _mm256_castsi256_si128(dt), hi = _mm256_extracti128_si256(dt, 1); \
                lo = _mm_add_epi32(lo, _mm_srli_si128(lo, 8)); lo = _mm_add_epi32(lo, _mm_srli_si128(lo, 4)); \
                hi = _mm_add_epi32(hi, _mm_srli_si128(hi, 8)); hi = _mm_add_epi32(hi, _mm_srli_si128(hi, 4)); \
                (accs) += _cvtsh_ss((wk)[b].d) * xd0 * (float)(_mm_cvtsi128_si32(lo) - b8_0) \
                        + _cvtsh_ss((wk)[b+1].d) * xd1 * (float)(_mm_cvtsi128_si32(hi) - b8_1); \
            } while (0)
            JTQ4K_A2(w0, s0); JTQ4K_A2(w1, s1); JTQ4K_A2(w2, s2); JTQ4K_A2(w3, s3);
            #undef JTQ4K_A2
        }
        for (; b < nb; b++) {
            int32_t b8 = a->bsum32[b]<<3; float xd = a->xd[b];
            const int8_t *xl=a->xl+b*16u,*xh=a->xh+b*16u;
            int d0=0,d1=0,d2=0,d3=0;
            for (int i=0;i<16;i++){
                uint8_t p0=w0[b].qs[i],p1=w1[b].qs[i],p2=w2[b].qs[i],p3=w3[b].qs[i];
                d0+=(p0&15)*xl[i]+(p0>>4)*xh[i]; d1+=(p1&15)*xl[i]+(p1>>4)*xh[i];
                d2+=(p2&15)*xl[i]+(p2>>4)*xh[i]; d3+=(p3&15)*xl[i]+(p3>>4)*xh[i];
            }
            s0+=_cvtsh_ss(w0[b].d)*xd*(float)(d0-b8); s1+=_cvtsh_ss(w1[b].d)*xd*(float)(d1-b8);
            s2+=_cvtsh_ss(w2[b].d)*xd*(float)(d2-b8); s3+=_cvtsh_ss(w3[b].d)*xd*(float)(d3-b8);
        }
        out[r+0]=s0; out[r+1]=s1; out[r+2]=s2; out[r+3]=s3;
    }
    for (; r < rows; r++) {
        const JTQ4KBlock *w0 = W + (size_t)r*nb; float s0=0;
        for (uint32_t b=0;b<nb;b++){
            int d0=0; const int8_t *xl=a->xl+b*16u,*xh=a->xh+b*16u;
            for (int i=0;i<16;i++){ uint8_t p0=w0[b].qs[i]; d0+=(p0&15)*xl[i]+(p0>>4)*xh[i]; }
            s0+=_cvtsh_ss(w0[b].d)*a->xd[b]*(float)(d0-a->bsum32[b]*8);
        }
        out[r]=s0;
    }
}

/* ---------------- JTQ8K v7 Fast Kernels (XOR 0x80 zero-sub vpdpbusd + 4-row lockstep) ---------------- */
__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma")))
static void jtq8k_matvec_v7_vnni_fast(const JTQ8KBlock *W, const JTQV7Act *a, uint32_t rows, uint32_t cols, float *out) {
    /* 1-block 256-bit vpdpbusd + branchless 4-block unroll, zero extra shuffles */
    uint32_t nb = cols / 32u;
    const __m512i x80 = _mm512_set1_epi8((char)0x80);
    uint32_t r = 0;
    for (; r + 4u <= rows; r += 4u) {
        const JTQ8KBlock *w0=W+(size_t)r*nb, *w1=W+(size_t)(r+1)*nb, *w2=W+(size_t)(r+2)*nb, *w3=W+(size_t)(r+3)*nb;
        __m128 a0=_mm_setzero_ps(), a1=_mm_setzero_ps(), a2=_mm_setzero_ps(), a3=_mm_setzero_ps();
        uint32_t b = 0;
        for (; b + 4u <= nb; b += 4u) {
            __m512i xv01 = _mm512_loadu_si512(a->xf + b*32u);
            __m512i xv23 = _mm512_loadu_si512(a->xf + (b+2u)*32u);
            __m128 xdv = _mm_loadu_ps(a->xd + b);
            __m128i b128 = _mm_slli_epi32(_mm_loadu_si128((const __m128i*)(a->bsum32 + b)), 7);
            #define JTQ8K_4B(wk, accv) do { \
                __m512i q01 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_loadu_si256((const __m256i*)(wk)[b+0].qs)), _mm256_loadu_si256((const __m256i*)(wk)[b+1].qs), 1); \
                __m512i q23 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_loadu_si256((const __m256i*)(wk)[b+2].qs)), _mm256_loadu_si256((const __m256i*)(wk)[b+3].qs), 1); \
                __m512i d01 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_xor_si512(q01, x80), xv01); \
                __m512i d23 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_xor_si512(q23, x80), xv23); \
                __m256i p01 = _mm256_hadd_epi32(_mm512_castsi512_si256(d01), _mm512_extracti64x4_epi64(d01, 1)); \
                __m256i p23 = _mm256_hadd_epi32(_mm512_castsi512_si256(d23), _mm512_extracti64x4_epi64(d23, 1)); \
                __m256i s01 = _mm256_hadd_epi32(p01, p23); \
                __m128i tot = _mm_add_epi32(_mm256_castsi256_si128(s01), _mm256_extracti128_si256(s01, 1)); \
                /* Reorder: tot holds [d0, d1, d2, d3] -> check lane order! Actually do clean per-256 reduce */ \
                (void)tot; \
                __m256i l01 = _mm512_castsi512_si256(d01), h01 = _mm512_extracti64x4_epi64(d01, 1); \
                __m256i l23 = _mm512_castsi512_si256(d23), h23 = _mm512_extracti64x4_epi64(d23, 1); \
                __m256i m0 = _mm256_hadd_epi32(l01, h01); \
                __m256i m1 = _mm256_hadd_epi32(l23, h23); \
                __m128i c0 = _mm_hadd_epi32(_mm256_castsi256_si128(m0), _mm256_extracti128_si256(m0, 1)); \
                __m128i c1 = _mm_hadd_epi32(_mm256_castsi256_si128(m1), _mm256_extracti128_si256(m1, 1)); \
                __m128i sum4 = _mm_unpacklo_epi32(c0, c1); \
                __m128i s_ok = _mm_set_epi32( \
                    _mm_extract_epi32(c1,1)+_mm_extract_epi32(c1,3), \
                    _mm_extract_epi32(c1,0)+_mm_extract_epi32(c1,2), \
                    _mm_extract_epi32(c0,1)+_mm_extract_epi32(c0,3), \
                    _mm_extract_epi32(c0,0)+_mm_extract_epi32(c0,2)); \
                (void)sum4; \
                __m128i dh = _mm_set_epi16(0,0,0,0, (short)(wk)[b+3].d, (short)(wk)[b+2].d, (short)(wk)[b+1].d, (short)(wk)[b+0].d); \
                (accv) = _mm_fmadd_ps(_mm_mul_ps(_mm_cvtph_ps(dh), xdv), _mm_cvtepi32_ps(_mm_sub_epi32(s_ok, b128)), (accv)); \
            } while (0)
            JTQ8K_4B(w0, a0); JTQ8K_4B(w1, a1); JTQ8K_4B(w2, a2); JTQ8K_4B(w3, a3);
            #undef JTQ8K_4B
        }
        __m128 t;
        t=_mm_add_ps(a0,_mm_movehl_ps(a0,a0)); out[r+0]=_mm_cvtss_f32(_mm_add_ss(t,_mm_shuffle_ps(t,t,1)));
        t=_mm_add_ps(a1,_mm_movehl_ps(a1,a1)); out[r+1]=_mm_cvtss_f32(_mm_add_ss(t,_mm_shuffle_ps(t,t,1)));
        t=_mm_add_ps(a2,_mm_movehl_ps(a2,a2)); out[r+2]=_mm_cvtss_f32(_mm_add_ss(t,_mm_shuffle_ps(t,t,1)));
        t=_mm_add_ps(a3,_mm_movehl_ps(a3,a3)); out[r+3]=_mm_cvtss_f32(_mm_add_ss(t,_mm_shuffle_ps(t,t,1)));
        for (; b < nb; b++) {
            float xd = a->xd[b]; const int8_t *xf = a->xf + b*32u;
            int d0=0,d1=0,d2=0,d3=0;
            for (int i=0;i<32;i++){ d0+=w0[b].qs[i]*xf[i]; d1+=w1[b].qs[i]*xf[i]; d2+=w2[b].qs[i]*xf[i]; d3+=w3[b].qs[i]*xf[i]; }
            out[r+0]+=_cvtsh_ss(w0[b].d)*xd*(float)d0; out[r+1]+=_cvtsh_ss(w1[b].d)*xd*(float)d1;
            out[r+2]+=_cvtsh_ss(w2[b].d)*xd*(float)d2; out[r+3]+=_cvtsh_ss(w3[b].d)*xd*(float)d3;
        }
    }
    for (; r < rows; r++) {
        const JTQ8KBlock *w0 = W + (size_t)r*nb; float s0=0;
        for (uint32_t b=0;b<nb;b++){
            int d0=0; const int8_t *xf=a->xf+b*32u;
            for (int i=0;i<32;i++) d0+=w0[b].qs[i]*xf[i];
            s0+=_cvtsh_ss(w0[b].d)*a->xd[b]*(float)d0;
        }
        out[r]=s0;
    }
}

/* ---------------- JTQ3-ZIdx v4 AVX-512 __mmask64 Direct Ternary Kernel ---------------- */
static int jtq3_zidx_encode_thr(JTQ3ZIdxTensor *t, const float *W, uint32_t rows, uint32_t cols,
                                float delta, float dz, float esc_sigma, uint32_t dense_thr) {
    jtq_init_tables();
    memset(t, 0, sizeof(*t));
    uint32_t cols_pad = (cols + 63u) & ~63u;
    uint32_t nblk = cols_pad / 64u;
    t->hdr.magic = JTQ3_MAGIC; t->hdr.rows = rows; t->hdr.cols = cols;
    t->hdr.cols_pad = cols_pad; t->hdr.n_blocks_row = nblk;
    t->hdr.flags = JTQ2_FLAG_ZIDX;
    t->row_scale = (uint16_t *)malloc((size_t)rows * 2u);
    t->row_off = (uint32_t *)malloc(((size_t)rows + 1u) * 4u);
    size_t blob_cap = (size_t)rows * (size_t)cols_pad / 2u + (size_t)rows * 64u + 64u;
    t->blob = (uint8_t *)malloc(blob_cap);
    float *w_orig = (float *)malloc((size_t)cols_pad * 4u);
    int8_t *qrow = (int8_t *)malloc((size_t)cols_pad);
    uint16_t *erow = (uint16_t *)malloc((size_t)cols_pad * 2u);
    uint8_t *stream = (uint8_t *)malloc((size_t)nblk * 18u + 32u);
    uint16_t *ext_col = (uint16_t *)malloc((size_t)cols_pad * 2u);
    int8_t *ext_q = (int8_t *)malloc((size_t)cols_pad);
    uint16_t *fesc_col = (uint16_t *)malloc((size_t)cols_pad * 2u);
    uint16_t *fesc_val = (uint16_t *)malloc((size_t)cols_pad * 2u);
    size_t bp = 0; uint64_t tot_nnz = 0, tot_f16 = 0;
    for (uint32_t r = 0; r < rows; r++) {
        t->row_off[r] = (uint32_t)bp;
        const float *wr = W + (size_t)r * cols;
        double e = 0.0;
        for (uint32_t c = 0; c < cols; c++) { w_orig[c] = wr[c]; e += (double)wr[c] * wr[c]; }
        for (uint32_t c = cols; c < cols_pad; c++) w_orig[c] = 0.0f;
        float rms = (float)sqrt(e / (double)cols + 1e-24);
        float sc = jtq_f16_rt(rms * delta);
        float inv_s = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        for (uint32_t c = 0; c < cols_pad; c++) {
            float v = w_orig[c], vn = v * inv_s, av = fabsf(vn);
            if (c < cols && esc_sigma > 0.0f && av > esc_sigma) { qrow[c] = JTQ2_ESC_SENT; erow[c] = jtq_f32_to_f16(v); continue; }
            int q = 0;
            if (av >= dz) { int aq = (int)floorf(av - dz + 1.0f); if (aq > 126) aq = 126; q = (vn >= 0.0f) ? aq : -aq; }
            qrow[c] = (int8_t)q; erow[c] = 0u;
        }
        double num = 0.0, den = 0.0;
        for (uint32_t c = 0; c < cols; c++) {
            int8_t qv = qrow[c]; if (qv == JTQ2_ESC_SENT || qv == 0) continue;
            num += (double)w_orig[c] * qv; den += (double)qv * qv;
        }
        if (den > 0.0 && num > 0.0) { uint16_t u = jtq_f32_to_f16((float)(num / den)); if (jtq_f16_lut[u] > 0.0f) sc = jtq_f16_lut[u]; }
        t->row_scale[r] = jtq_f32_to_f16(sc);
        uint32_t ne = 0, nf = 0;
        for (uint32_t c = 0; c < cols; c++) {
            int8_t qv = qrow[c];
            if (qv == JTQ2_ESC_SENT) { fesc_col[nf]=(uint16_t)c; fesc_val[nf]=erow[c]; nf++; tot_nnz++; tot_f16++; }
            else if (qv != 0 && qv != 1 && qv != -1) { ext_col[ne]=(uint16_t)c; ext_q[ne]=qv; ne++; tot_nnz++; }
        }
        uint32_t sp = 0;
        for (uint32_t b = 0; b < nblk; ) {
            uint32_t zrun = 0;
            while (b + zrun < nblk && zrun < 15u && jtq3_zidx_block_is_ternary_zero(qrow + (b+zrun)*64u)) zrun++;
            if (zrun >= 2u) { stream[sp++] = (uint8_t)(JTQ3_HDR_SKIP0 + zrun); b += zrun; continue; }
            if (zrun == 1u) { stream[sp++] = JTQ3_HDR_ZERO; b++; continue; }
            const int8_t *qb = qrow + b*64u;
            uint8_t pp[64], mp[64]; uint32_t np=0, nm=0; uint64_t pm=0, nmk=0;
            for (uint32_t k=0;k<64u;k++){
                int8_t qv=qb[k];
                if (qv==1){ pp[np++]=(uint8_t)k; pm|=1ULL<<k; }
                else if (qv==-1){ mp[nm++]=(uint8_t)k; nmk|=1ULL<<k; }
            }
            uint32_t nnz_t = np + nm; tot_nnz += nnz_t;
            if (nnz_t <= dense_thr && nnz_t <= 15u) {
                stream[sp++] = (uint8_t)((np << 4) | nm);
                if (np) { memcpy(stream + sp, pp, np); sp += np; }
                if (nm) { memcpy(stream + sp, mp, nm); sp += nm; }
            } else {
                stream[sp++] = JTQ3_HDR_DENSE;
                memcpy(stream + sp, &pm, 8u); sp += 8u;
                memcpy(stream + sp, &nmk, 8u); sp += 8u;
            }
            b++;
        }
        uint32_t sp_al = (sp + 1u) & ~1u;
        size_t row_bytes = sizeof(JTQ3RowHdr) + sp_al + (size_t)ne*2u + (size_t)nf*4u + ne;
        size_t row_al = (row_bytes + 3u) & ~3u;
        if (bp + row_al + 16u > blob_cap) { blob_cap = (bp + row_al + 16u)*2u; t->blob = (uint8_t *)realloc(t->blob, blob_cap); }
        uint8_t *dst = t->blob + bp;
        JTQ3RowHdr rh = { (uint16_t)ne, (uint16_t)nf, sp_al };
        memcpy(dst, &rh, sizeof(rh)); dst += sizeof(rh);
        memcpy(dst, stream, sp); dst += sp;
        if (sp & 1u) *dst++ = 0u;
        if (ne) { memcpy(dst, ext_col, (size_t)ne*2u); dst += (size_t)ne*2u; }
        if (nf) { memcpy(dst, fesc_col, (size_t)nf*2u); dst += (size_t)nf*2u; memcpy(dst, fesc_val, (size_t)nf*2u); dst += (size_t)nf*2u; }
        if (ne) { memcpy(dst, ext_q, ne); dst += ne; }
        if (row_al > row_bytes) memset(dst, 0, row_al - row_bytes);
        bp += row_al;
    }
    t->row_off[rows] = (uint32_t)bp; memset(t->blob + bp, 0, 16u);
    t->hdr.blob_bytes = (uint64_t)(bp + 16u); t->hdr.total_nnz = tot_nnz; t->hdr.total_f16 = tot_f16;
    free(w_orig); free(qrow); free(erow); free(stream); free(ext_col); free(ext_q); free(fesc_col); free(fesc_val);
    return 0;
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma")))
static void jtq3_zidx_matvec_v4_avx512(const JTQ3ZIdxTensor *t, const int8_t *x_i8,
                                       float x_scale, const float *x_sc, float *out) {
    uint32_t rows = t->hdr.rows, nblk = t->hdr.n_blocks_row;
    const __m512i v_pos_acc0 = _mm512_setzero_si512();
    const __m512i v_one = _mm512_set1_epi8(1); (void)v_one;
    for (uint32_t r = 0; r < rows; r++) {
        uint16_t rsu = t->row_scale[r];
        if (__builtin_expect(rsu == 0u, 0)) { out[r] = 0.0f; continue; }
        const uint8_t *rp = t->blob + t->row_off[r];
        JTQ3RowHdr rh; memcpy(&rh, rp, sizeof(rh));
        const uint8_t *sp = rp + sizeof(rh);
        uint32_t si = 0;
        int32_t acc = 0;
        __m512i pacc = v_pos_acc0, nacc = v_pos_acc0;
        for (uint32_t b = 0; b < nblk; ) {
            uint8_t op = sp[si++];
            if (op == JTQ3_HDR_ZERO) { b++; continue; }
            const int8_t *xp = x_i8 + b * 64u;
            if (op == JTQ3_HDR_DENSE) {
                uint64_t pm, nm;
                memcpy(&pm, sp + si, 8u); si += 8u;
                memcpy(&nm, sp + si, 8u); si += 8u;
                __m512i xv = _mm512_loadu_si512(xp);
                pacc = _mm512_dpbusd_epi32(pacc, _mm512_maskz_set1_epi8((__mmask64)pm, 1), xv);
                nacc = _mm512_dpbusd_epi32(nacc, _mm512_maskz_set1_epi8((__mmask64)nm, 1), xv);
                b++;
            } else if (op <= 240u) {
                uint32_t np = op >> 4, nm = op & 15u;
                int32_t a0 = 0, a1 = 0;
                uint32_t k = 0;
                for (; k + 4u <= np; k += 4u) {
                    a0 += (int32_t)xp[sp[si+0]] + (int32_t)xp[sp[si+1]];
                    a1 += (int32_t)xp[sp[si+2]] + (int32_t)xp[sp[si+3]];
                    si += 4u;
                }
                for (; k < np; k++) a0 += (int32_t)xp[sp[si++]];
                for (k = 0; k + 4u <= nm; k += 4u) {
                    a0 -= (int32_t)xp[sp[si+0]] + (int32_t)xp[sp[si+1]];
                    a1 -= (int32_t)xp[sp[si+2]] + (int32_t)xp[sp[si+3]];
                    si += 4u;
                }
                for (; k < nm; k++) a0 -= (int32_t)xp[sp[si++]];
                acc += a0 + a1;
                b++;
            } else {
                b += (uint32_t)(op - JTQ3_HDR_SKIP0);
            }
        }
        acc += _mm512_reduce_add_epi32(_mm512_sub_epi32(pacc, nacc));
        float eacc = 0.0f;
        if (rh.n_ext | rh.n_f16) {
            const uint8_t *tail = sp + rh.stream_bytes;
            const uint8_t *ext_col_p = tail;
            const uint8_t *fesc_col_p = ext_col_p + (size_t)rh.n_ext * 2u;
            const uint8_t *fesc_val_p = fesc_col_p + (size_t)rh.n_f16 * 2u;
            const int8_t *ext_q_p = (const int8_t *)(fesc_val_p + (size_t)rh.n_f16 * 2u);
            for (uint32_t k = 0; k < rh.n_ext; k++) {
                uint16_t c; memcpy(&c, ext_col_p + (size_t)k*2u, 2u);
                acc += (int32_t)ext_q_p[k] * (int32_t)x_i8[c];
            }
            for (uint32_t k = 0; k < rh.n_f16; k++) {
                uint16_t c, fv; memcpy(&c, fesc_col_p + (size_t)k*2u, 2u); memcpy(&fv, fesc_val_p + (size_t)k*2u, 2u);
                eacc += _cvtsh_ss(fv) * x_sc[c];
            }
        }
        out[r] = (float)acc * (_cvtsh_ss(rsu) * x_scale) + eacc;
    }
}

/* ---------------- Main A/B Driver ---------------- */
static void bench_jtq2k(void) {
    printf("\n=== [1] JTQ2K (84 B / 256 = 2.625 bpw): v6 vs v7 A/B ===\n");
    const uint32_t R = 3584u, C = 3584u;
    const uint32_t nb = C / 256u;
    const int ITERS = 40;
    float *W = (float *)malloc((size_t)R * C * 4u);
    float *x = (float *)malloc((size_t)C * 4u);
    float *y_ref = (float *)malloc((size_t)R * 4u);
    float *y_got = (float *)malloc((size_t)R * 4u);
    JTQ2KBlock *B = (JTQ2KBlock *)xaligned_alloc(64, (size_t)R * nb * sizeof(JTQ2KBlock));
    JTQ2KQ8G32 *qx = (JTQ2KQ8G32 *)xaligned_alloc(64, (size_t)(C/32u) * sizeof(JTQ2KQ8G32));
    JTQV7Act act = jtq_v7_act_alloc(C);

    fill_outlier(W, R, C);
    for (uint32_t c = 0; c < C; c++) x[c] = rng_gauss();
    for (uint32_t r = 0; r < R; r++) jtq2k_encode_row(W + (size_t)r*C, B + (size_t)r*nb, C, 1);
    jtq2k_quant_x_q8g32(x, qx, C, 1);
    jtq_v7_act_pack(qx, C, &act);

    /* Warm + baseline v6 */
    for (uint32_t r = 0; r < R; r++) y_ref[r] = jtq2k_dot_row_q8g32(B + (size_t)r*nb, qx, C);
    double w0 = now_wall(), c0 = now_cpu();
    for (int it = 0; it < ITERS; it++)
        for (uint32_t r = 0; r < R; r++) y_ref[r] = jtq2k_dot_row_q8g32(B + (size_t)r*nb, qx, C);
    double dw_v6 = (now_wall() - w0) / ITERS, dc_v6 = (now_cpu() - c0) / ITERS;
    double mw = (double)R * C / 1e6;
    printf("  SPEED 3584x3584 (1T, outlier, 2.625 bpw, %d iters):\n", ITERS);
    printf("    v6 scalar      : %7.3f ms wall | %7.3f ms CPU | %8.1f Mw/s | base\n", dw_v6*1e3, dc_v6*1e3, mw/dw_v6);

    /* v7 portable 4-row */
    jtq2k_matvec_v7_port4(B, &act, R, C, y_got);
    double p_port = calc_sqnr_db(y_ref, y_got, R);
    w0 = now_wall(); c0 = now_cpu();
    for (int it = 0; it < ITERS; it++) jtq2k_matvec_v7_port4(B, &act, R, C, y_got);
    double dw_p = (now_wall() - w0) / ITERS, dc_p = (now_cpu() - c0) / ITERS;
    printf("    v7 port4+LUT   : %7.3f ms wall | %7.3f ms CPU | %8.1f Mw/s | %.2fx wall | %.2fx CPU | ParDB=%.1f\n",
           dw_p*1e3, dc_p*1e3, mw/dw_p, dw_v6/dw_p, dc_v6/dc_p, p_port);

    /* v7 AVX2 */
    jtq2k_matvec_v7_avx2(B, &act, R, C, y_got);
    double p_avx2 = calc_sqnr_db(y_ref, y_got, R);
    w0 = now_wall(); c0 = now_cpu();
    for (int it = 0; it < ITERS*3; it++) jtq2k_matvec_v7_avx2(B, &act, R, C, y_got);
    double dw_a2 = (now_wall() - w0) / (ITERS*3), dc_a2 = (now_cpu() - c0) / (ITERS*3);
    printf("    v7 AVX2+4row   : %7.3f ms wall | %7.3f ms CPU | %8.1f Mw/s | %.2fx wall | %.2fx CPU | ParDB=%.1f\n",
           dw_a2*1e3, dc_a2*1e3, mw/dw_a2, dw_v6/dw_a2, dc_v6/dc_a2, p_avx2);

    /* v7 AVX-512 VNNI */
    jtq2k_matvec_v7_vnni(B, &act, R, C, y_got);
    double p_vnni = calc_sqnr_db(y_ref, y_got, R);
    w0 = now_wall(); c0 = now_cpu();
    for (int it = 0; it < ITERS*5; it++) jtq2k_matvec_v7_vnni(B, &act, R, C, y_got);
    double dw_v7 = (now_wall() - w0) / (ITERS*5), dc_v7 = (now_cpu() - c0) / (ITERS*5);
    printf("    v7 AVX512-VNNI : %7.3f ms wall | %7.3f ms CPU | %8.1f Mw/s | %.2fx wall | %.2fx CPU | ParDB=%.1f\n",
           dw_v7*1e3, dc_v7*1e3, mw/dw_v7, dw_v6/dw_v7, dc_v6/dc_v7, p_vnni);

    free(W); free(x); free(y_ref); free(y_got); free(B); free(qx); jtq_v7_act_free(&act);

    /* Quality A/B on 512x1024 */
    const uint32_t qR = 512u, qC = 1024u, qnb = qC / 256u;
    float *qW = (float *)malloc((size_t)qR * qC * 4u);
    float *qWd = (float *)malloc((size_t)qR * qC * 4u);
    float *qX = (float *)malloc((size_t)64u * qC * 4u);
    float *qXt = (float *)malloc((size_t)64u * qC * 4u);
    JTQ2KBlock *qB = (JTQ2KBlock *)malloc((size_t)qR * qnb * sizeof(JTQ2KBlock));
    for (int dist = 0; dist < 3; dist++) {
        const char *dn = (dist==0 ? "Gauss" : dist==1 ? "Outlier" : "QwenCorr");
        if (dist == 0) { fill_gauss(qW, qR, qC); for (size_t i=0;i<64u*qC;i++) qXt[i]=rng_gauss(); }
        else if (dist == 1) { fill_outlier(qW, qR, qC); for (size_t i=0;i<64u*qC;i++) qXt[i]=rng_gauss(); }
        else fill_corr(qW, qX, qXt, qR, qC, 64u, 32u);
        for (int mode = 0; mode < 4; mode++) {
            const char *mn = (mode==0 ? "v6+WHT32" : mode==1 ? "v7+noWHT" : mode==2 ? "v7+WHT32" : "v7+WHT256");
            int wm = (mode==0 ? 1 : mode==1 ? 0 : mode==2 ? 1 : 2);
            double t0 = now_wall();
            for (uint32_t r=0;r<qR;r++) {
                if (mode==0) jtq2k_encode_row(qW+(size_t)r*qC, qB+(size_t)r*qnb, qC, 1);
                else jtq2k_v7_encode_row(qW+(size_t)r*qC, qB+(size_t)r*qnb, qC, wm);
                jtq2k_dequant_row_mode(qB+(size_t)r*qnb, qWd+(size_t)r*qC, qC, wm);
            }
            double enc_ms = (now_wall()-t0)*1e3;
            double wsq = calc_sqnr_db(qW, qWd, (size_t)qR*qC);
            double rel = calc_relerr_pct(qW, qWd, (size_t)qR*qC);
            /* Activation SQNR on 64 vectors */
            double sig=0, err=0;
            for (uint32_t n=0;n<64u;n++){
                const float *xv=qXt+(size_t)n*qC;
                for (uint32_t r=0;r<qR;r+=4u){
                    double yr=0, yq=0;
                    for (uint32_t c=0;c<qC;c++){ yr+=(double)qW[(size_t)r*qC+c]*xv[c]; yq+=(double)qWd[(size_t)r*qC+c]*xv[c]; }
                    sig+=yr*yr; err+=(yr-yq)*(yr-yq);
                }
            }
            double asq = (err>1e-30)?10.0*log10(sig/err):120.0;
            double arel = (sig>1e-30)?100.0*sqrt(err/sig):0.0;
            printf("  QUAL %-8s | %-10s | wSQNR=%5.2f dB (Rel=%5.2f%%) | aSQNR=%5.2f dB (aRel=%5.2f%%) | enc=%5.1f ms\n",
                   dn, mn, wsq, rel, asq, arel, enc_ms);
        }
    }
    free(qW); free(qWd); free(qX); free(qXt); free(qB);
}

static void bench_jtq4k(void) {
    printf("\n=== [2] JTQ4K (18 B / 32 = 4.500 bpw): v6 vs v7 A/B ===\n");
    const uint32_t R = 3584u, C = 3584u, nb = C / 32u;
    const int ITERS = 40;
    float *W = (float *)malloc((size_t)R*C*4u), *x = (float *)malloc((size_t)C*4u);
    float *y_ref = (float *)malloc((size_t)R*4u), *y_got = (float *)malloc((size_t)R*4u);
    JTQ4KBlock *B = (JTQ4KBlock *)xaligned_alloc(64, (size_t)R*nb*sizeof(JTQ4KBlock));
    JTQ2KQ8G32 *qx = (JTQ2KQ8G32 *)xaligned_alloc(64, (size_t)nb*sizeof(JTQ2KQ8G32));
    JTQV7Act act = jtq_v7_act_alloc(C);

    fill_outlier(W, R, C);
    for (uint32_t c=0;c<C;c++) x[c]=rng_gauss();
    for (uint32_t r=0;r<R;r++) jtq4k_encode_row(W+(size_t)r*C, B+(size_t)r*nb, C, 1);
    jtq2k_quant_x_q8g32(x, qx, C, 1);
    jtq_v7_act_pack(qx, C, &act);

    for (uint32_t r=0;r<R;r++) y_ref[r]=jtq4k_dot_row_q8g32(B+(size_t)r*nb, qx, C);
    double w0=now_wall(), c0=now_cpu();
    for (int it=0;it<ITERS;it++) for (uint32_t r=0;r<R;r++) y_ref[r]=jtq4k_dot_row_q8g32(B+(size_t)r*nb, qx, C);
    double dw_v6=(now_wall()-w0)/ITERS, dc_v6=(now_cpu()-c0)/ITERS, mw=(double)R*C/1e6;
    printf("  SPEED 3584x3584 (1T, outlier, 4.500 bpw, %d iters):\n", ITERS);
    printf("    v6 scalar      : %7.3f ms wall | %7.3f ms CPU | %8.1f Mw/s | base\n", dw_v6*1e3, dc_v6*1e3, mw/dw_v6);

    jtq4k_matvec_v7_port4(B, &act, R, C, y_got);
    double p_port = calc_sqnr_db(y_ref, y_got, R);
    w0=now_wall(); c0=now_cpu();
    for (int it=0;it<ITERS;it++) jtq4k_matvec_v7_port4(B, &act, R, C, y_got);
    double dw_p=(now_wall()-w0)/ITERS, dc_p=(now_cpu()-c0)/ITERS;
    printf("    v7 port4+LUT   : %7.3f ms wall | %7.3f ms CPU | %8.1f Mw/s | %.2fx wall | %.2fx CPU | ParDB=%.1f\n",
           dw_p*1e3, dc_p*1e3, mw/dw_p, dw_v6/dw_p, dc_v6/dc_p, p_port);

    jtq4k_matvec_v7_avx2(B, &act, R, C, y_got);
    double p_a2 = calc_sqnr_db(y_ref, y_got, R);
    w0=now_wall(); c0=now_cpu();
    for (int it=0;it<ITERS*3;it++) jtq4k_matvec_v7_avx2(B, &act, R, C, y_got);
    double dw_a2=(now_wall()-w0)/(ITERS*3), dc_a2=(now_cpu()-c0)/(ITERS*3);
    printf("    v7 AVX2+4row   : %7.3f ms wall | %7.3f ms CPU | %8.1f Mw/s | %.2fx wall | %.2fx CPU | ParDB=%.1f\n",
           dw_a2*1e3, dc_a2*1e3, mw/dw_a2, dw_v6/dw_a2, dc_v6/dc_a2, p_a2);

    jtq4k_matvec_v7_vnni_c(B, &act, R, C, y_got);
    double p_vc = calc_sqnr_db(y_ref, y_got, R);
    w0=now_wall(); c0=now_cpu();
    for (int it=0;it<ITERS*3;it++) jtq4k_matvec_v7_vnni_c(B, &act, R, C, y_got);
    double dw_vc=(now_wall()-w0)/(ITERS*3), dc_vc=(now_cpu()-c0)/(ITERS*3);
    printf("    v7 VNNI-2B+4r  : %7.3f ms wall | %7.3f ms CPU | %8.1f Mw/s | %.2fx wall | %.2fx CPU | ParDB=%.1f\n",
           dw_vc*1e3, dc_vc*1e3, mw/dw_vc, dw_v6/dw_vc, dc_v6/dc_vc, p_vc);

    jtq4k_matvec_v7_vnni_b(B, &act, R, C, y_got);
    double p_vb = calc_sqnr_db(y_ref, y_got, R);
    w0=now_wall(); c0=now_cpu();
    for (int it=0;it<ITERS*3;it++) jtq4k_matvec_v7_vnni_b(B, &act, R, C, y_got);
    double dw_vb=(now_wall()-w0)/(ITERS*3), dc_vb=(now_cpu()-c0)/(ITERS*3);
    printf("    v7 VNNI-4B+4r  : %7.3f ms wall | %7.3f ms CPU | %8.1f Mw/s | %.2fx wall | %.2fx CPU | ParDB=%.1f\n",
           dw_vb*1e3, dc_vb*1e3, mw/dw_vb, dw_v6/dw_vb, dc_v6/dc_vb, p_vb);

    free(W); free(x); free(y_ref); free(y_got); free(B); free(qx); jtq_v7_act_free(&act);

    /* Quality A/B on 512x1024 */
    const uint32_t qR = 512u, qC = 1024u, qnb = qC / 32u;
    float *qW=(float*)malloc((size_t)qR*qC*4u), *qWd=(float*)malloc((size_t)qR*qC*4u);
    JTQ4KBlock *qB=(JTQ4KBlock*)malloc((size_t)qR*qnb*sizeof(JTQ4KBlock));
    for (int dist=0;dist<2;dist++){
        const char *dn=(dist==0?"Gauss":"Outlier");
        if (dist==0) fill_gauss(qW,qR,qC); else fill_outlier(qW,qR,qC);
        for (int mode=0;mode<3;mode++){
            const char *mn=(mode==0?"v6+WHT32":mode==1?"v7+WHT32":"v7+WHT256");
            int wm=(mode==2?2:1);
            for (uint32_t r=0;r<qR;r++){
                if (mode==0) jtq4k_encode_row(qW+(size_t)r*qC, qB+(size_t)r*qnb, qC, 1);
                else jtq4k_v7_encode_row(qW+(size_t)r*qC, qB+(size_t)r*qnb, qC, wm);
                if (wm==2) {
                    for (uint32_t b0=0;b0<qnb;b0+=8u){
                        float tmp[256];
                        jtq4k_dequant_row(qB+(size_t)r*qnb+b0, tmp, 256u, 0);
                        jtq_wht256_inv(tmp, qWd+(size_t)r*qC+b0*32u);
                    }
                } else {
                    jtq4k_dequant_row(qB+(size_t)r*qnb, qWd+(size_t)r*qC, qC, 1);
                }
            }
            printf("  QUAL %-8s | %-10s | wSQNR=%5.2f dB (Rel=%5.2f%%)\n",
                   dn, mn, calc_sqnr_db(qW,qWd,(size_t)qR*qC), calc_relerr_pct(qW,qWd,(size_t)qR*qC));
        }
    }
    free(qW); free(qWd); free(qB);
}

static void bench_jtq8k(void) {
    printf("\n=== [3] JTQ8K (34 B / 32 = 8.500 bpw): v6 vs v7 A/B ===\n");
    const uint32_t R = 3584u, C = 3584u, nb = C / 32u;
    const int ITERS = 30;
    float *W=(float*)malloc((size_t)R*C*4u), *x=(float*)malloc((size_t)C*4u);
    float *y_ref=(float*)malloc((size_t)R*4u), *y_got=(float*)malloc((size_t)R*4u);
    JTQ8KBlock *B=(JTQ8KBlock*)xaligned_alloc(64,(size_t)R*nb*sizeof(JTQ8KBlock));
    JTQ2KQ8G32 *qx=(JTQ2KQ8G32*)xaligned_alloc(64,(size_t)nb*sizeof(JTQ2KQ8G32));
    JTQV7Act act=jtq_v7_act_alloc(C);

    fill_outlier(W,R,C);
    for (uint32_t c=0;c<C;c++) x[c]=rng_gauss();
    for (uint32_t r=0;r<R;r++) jtq8k_encode_row(W+(size_t)r*C, B+(size_t)r*nb, C, 1);
    jtq2k_quant_x_q8g32(x, qx, C, 1);
    jtq_v7_act_pack(qx, C, &act);

    for (uint32_t r=0;r<R;r++) y_ref[r]=jtq8k_dot_row_q8g32(B+(size_t)r*nb, qx, C);
    double w0=now_wall(), c0=now_cpu();
    for (int it=0;it<ITERS;it++) for (uint32_t r=0;r<R;r++) y_ref[r]=jtq8k_dot_row_q8g32(B+(size_t)r*nb, qx, C);
    double dw_v6=(now_wall()-w0)/ITERS, dc_v6=(now_cpu()-c0)/ITERS, mw=(double)R*C/1e6;
    printf("  SPEED 3584x3584 (1T, outlier, 8.500 bpw, %d iters):\n", ITERS);
    printf("    v6 scalar      : %7.3f ms wall | %7.3f ms CPU | %8.1f Mw/s | base\n", dw_v6*1e3, dc_v6*1e3, mw/dw_v6);

    jtq8k_matvec_v7_vnni_fast(B, &act, R, C, y_got);
    double p_vf = calc_sqnr_db(y_ref, y_got, R);
    w0=now_wall(); c0=now_cpu();
    for (int it=0;it<ITERS*3;it++) jtq8k_matvec_v7_vnni_fast(B, &act, R, C, y_got);
    double dw_vf=(now_wall()-w0)/(ITERS*3), dc_vf=(now_cpu()-c0)/(ITERS*3);
    printf("    v7 VNNI-4B+4r  : %7.3f ms wall | %7.3f ms CPU | %8.1f Mw/s | %.2fx wall | %.2fx CPU | ParDB=%.1f\n",
           dw_vf*1e3, dc_vf*1e3, mw/dw_vf, dw_v6/dw_vf, dc_v6/dc_vf, p_vf);

    free(W); free(x); free(y_ref); free(y_got); free(B); free(qx); jtq_v7_act_free(&act);
}

static void bench_jtq3(void) {
    printf("\n=== [4] JTQ3-ZIdx: v3 scalar ctzll vs v4 AVX-512 __mmask64 + Unroll ===\n");
    const uint32_t R = 3584u, C = 3584u;
    const int ITERS = 40;
    float *W=(float*)malloc((size_t)R*C*4u), *x=(float*)malloc((size_t)C*4u);
    float *x_sc=(float*)xaligned_alloc(64,(size_t)C*4u);
    int8_t *x_i8=(int8_t*)xaligned_alloc(64,(size_t)C);
    float *y_ref=(float*)malloc((size_t)R*4u), *y_got=(float*)malloc((size_t)R*4u);
    fill_outlier(W, R, C);
    for (uint32_t c=0;c<C;c++) x[c]=rng_gauss();

    const float deltas[3] = {1.5f, 1.35f, 1.0f};
    const float dzs[3]    = {0.8f, 1.0f,  0.5f};
    const char *names[3]  = {"z0.8 (~0.5bpw)", "z1.0 (~0.7bpw)", "z0.5 (~1.5bpw)"};
    double mw = (double)R * C / 1e6;

    for (int cfg = 0; cfg < 3; cfg++) {
        JTQ3ZIdxTensor t15, t10;
        jtq3_zidx_encode_matrix(&t15, W, R, C, deltas[cfg], dzs[cfg], 4.0f, NULL, NULL);
        jtq3_zidx_encode_thr(&t10, W, R, C, deltas[cfg], dzs[cfg], 4.0f, 10u);
        double bpw15 = 8.0 * (double)jtq3_zidx_storage_bytes(&t15) / ((double)R * C);
        double bpw10 = 8.0 * (double)jtq3_zidx_storage_bytes(&t10) / ((double)R * C);
        float xs = jtq3_zidx_prep_x(&t15, x, x_sc, x_i8);

        for (uint32_t r=0;r<R;r++) y_ref[r]=jtq3_zidx_dot_row(&t15, r, x_i8, xs, x_sc);
        double w0=now_wall(), c0=now_cpu();
        for (int it=0;it<ITERS;it++) for (uint32_t r=0;r<R;r++) y_ref[r]=jtq3_zidx_dot_row(&t15, r, x_i8, xs, x_sc);
        double dw_v3=(now_wall()-w0)/ITERS, dc_v3=(now_cpu()-c0)/ITERS;

        jtq3_zidx_matvec_v4_avx512(&t15, x_i8, xs, x_sc, y_got);
        double p15 = calc_sqnr_db(y_ref, y_got, R);
        w0=now_wall(); c0=now_cpu();
        for (int it=0;it<ITERS*2;it++) jtq3_zidx_matvec_v4_avx512(&t15, x_i8, xs, x_sc, y_got);
        double dw_v4=(now_wall()-w0)/(ITERS*2), dc_v4=(now_cpu()-c0)/(ITERS*2);

        jtq3_zidx_matvec_v4_avx512(&t10, x_i8, xs, x_sc, y_got);
        double p10 = calc_sqnr_db(y_ref, y_got, R);
        w0=now_wall(); c0=now_cpu();
        for (int it=0;it<ITERS*2;it++) jtq3_zidx_matvec_v4_avx512(&t10, x_i8, xs, x_sc, y_got);
        double dw_v4t=(now_wall()-w0)/(ITERS*2), dc_v4t=(now_cpu()-c0)/(ITERS*2);

        printf("  %s:\n", names[cfg]);
        printf("    v3 ctzll (thr=15)  : %.3f bpw | %6.3f ms wall | %6.3f ms CPU | %8.1f Mw/s | base\n",
               bpw15, dw_v3*1e3, dc_v3*1e3, mw/dw_v3);
        printf("    v4 AVX512 (thr=15) : %.3f bpw | %6.3f ms wall | %6.3f ms CPU | %8.1f Mw/s | %.2fx wall | %.2fx CPU | ParDB=%.1f\n",
               bpw15, dw_v4*1e3, dc_v4*1e3, mw/dw_v4, dw_v3/dw_v4, dc_v3/dc_v4, p15);
        printf("    v4 AVX512 (thr=10) : %.3f bpw | %6.3f ms wall | %6.3f ms CPU | %8.1f Mw/s | %.2fx wall | %.2fx CPU | ParDB=%.1f\n",
               bpw10, dw_v4t*1e3, dc_v4t*1e3, mw/dw_v4t, dw_v3/dw_v4t, dc_v3/dc_v4t, p10);
        jtq3_zidx_free(&t15); jtq3_zidx_free(&t10);
    }
    free(W); free(x); free(x_sc); free(x_i8); free(y_ref); free(y_got);
}

int main(void) {
    jtq_init_tables();
    printf("JTQ v7 / v4 Side-by-Side A/B Lab (1T, 4-vCPU AVX-512 VNNI host)\n");
    bench_jtq2k();
    bench_jtq4k();
    bench_jtq8k();
    bench_jtq3();
    return 0;
}
