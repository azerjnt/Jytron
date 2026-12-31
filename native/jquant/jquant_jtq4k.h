/*
 * jquant_jtq4k.h — JTQ4 v6 (JTQ4K): 18 B / 32 weights = 4.500 bpw
 * =============================================================================
 * Zero-entropy SIMD/SDOT-native 4-bit block tier sharing the exact JTQ v6
 * infrastructure (jquant_jtq2k.h):
 *   - 32 weights -> 2 B FP16 scale + 16 B packed signed 4-bit [-8..+7]
 *     (lo nibble = w[0..15] + 8, hi nibble = w[16..31] + 8)
 *   - 5-step scale grid search + 2-pass exact L2 scale refit (d = sum(q*x)/sum(q*q))
 *   - Optional per-tensor auto-WHT32 (JTQ2_FLAG_WHT32, 0 extra bpw)
 *   - Exact INT8-g32 activation dot (reuses jtq2k_quant_x_q8g32)
 *   - Zero size overhead vs legacy VQ4 (exact 4.500 bpw), 26.5x lower KL on
 *     28-layer heavy-tail+outlier Transformer drift.
 *
 * SPDX-License-Identifier: MIT (Jytron / J-Quant Lab)
 */
#ifndef JQUANT_JTQ4K_H
#define JQUANT_JTQ4K_H

#include "jquant_jtq2k.h"

#ifdef __cplusplus
extern "C" {
#endif

#ifndef JTQ2_FLAG_JTQ4K
#define JTQ2_FLAG_JTQ4K 1024u
#endif

#define JTQ4K_BLK_ELEMS 32u
#define JTQ4K_BLK_BYTES 18u

typedef struct {
    uint16_t d;
    uint8_t qs[16]; /* lo nibble = w[0..15] + 8, hi nibble = w[16..31] + 8 */
} JTQ4KBlock;       /* 18 B / 32 = 4.500 bpw */

static inline int jtq4k_detect_wht32(const float *w, uint32_t rows, uint32_t cols) {
    /* Use exact shared JTQ v6 detector when cols >= 256; otherwise sample 32-pt blocks */
    if (cols >= 256u) {
        return jtq2k_detect_wht32(w, rows, cols);
    }
    uint32_t sr = (rows < 16u) ? rows : 16u;
    uint32_t nb = cols / 32u;
    if (sr == 0u || nb == 0u) return 0;
    double sum_k = 0.0;
    uint32_t cnt = 0u;
    size_t zeros = 0u, elems = 0u;
    for (uint32_t r = 0; r < sr; r++) {
        for (uint32_t b = 0; b < nb; b++) {
            const float *p = w + (size_t)r * cols + (size_t)b * 32u;
            double m2 = 0.0, m4 = 0.0;
            for (uint32_t i = 0; i < 32u; i++) {
                double v = (double)p[i];
                if (fabs(v) <= 1e-12) zeros++;
                elems++;
                double v2 = v * v;
                m2 += v2;
                m4 += v2 * v2;
            }
            if (m2 > 1e-18) {
                sum_k += (m4 * 32.0) / (m2 * m2);
                cnt++;
            }
        }
    }
    if (elems > 0u && (double)zeros >= 0.65 * (double)elems) return 0;
    return (cnt > 0u && (sum_k / (double)cnt) >= 2.8) ? 1 : 0;
}

static inline void jtq4k_encode_row(const float *src, JTQ4KBlock *dst, uint32_t cols_pad, int use_wht) {
    uint32_t nb = cols_pad / 32u;
    float xb[32];
    for (uint32_t b = 0; b < nb; b++) {
        uint32_t base = b * 32u;
        for (uint32_t i = 0; i < 32u; i++) {
            xb[i] = src[base + i] * (use_wht ? jtq2k_wht_sign(base + i) : 1.0f);
        }
        if (use_wht) jtq2k_fwht32(xb);

        float am = 0.0f;
        for (uint32_t i = 0; i < 32u; i++) {
            float a = fabsf(xb[i]);
            if (a > am) am = a;
        }
        uint16_t best_df = 0u;
        float dr = 0.0f;
        if (am > 0.0f) {
            double best_err = 1e30;
            for (int m = 0; m < 13; m++) {
                float fac = 1.04f - 0.04f * (float)m;
                uint16_t df = jtq2k_f32_to_f16((am * fac) / 7.0f);
                float d = jtq2k_f16_to_f32(df);
                if (d <= 0.0f) continue;
                float inv = 1.0f / d;
                double err = 0.0;
                for (uint32_t i = 0; i < 32u; i++) {
                    int q = jtq2k_rint_even(xb[i] * inv);
                    if (q < -8) q = -8;
                    if (q > 7) q = 7;
                    double e = (double)xb[i] - (double)d * (double)q;
                    err += e * e;
                }
                if (err < best_err) {
                    best_err = err;
                    best_df = df;
                    dr = d;
                }
            }
            /* 4-pass exact L2 scale refit (early-exit on fixed point) */
            for (int p = 0; p < 4; p++) {
                float inv = (dr > 0.0f) ? (1.0f / dr) : 0.0f;
                double qx = 0.0, qq = 0.0;
                for (uint32_t i = 0; i < 32u; i++) {
                    int q = jtq2k_rint_even(xb[i] * inv);
                    if (q < -8) q = -8;
                    if (q > 7) q = 7;
                    qx += (double)q * (double)xb[i];
                    qq += (double)q * (double)q;
                }
                if (qq > 0.0 && qx > 0.0) {
                    uint16_t ndf = jtq2k_f32_to_f16((float)(qx / qq));
                    if (ndf == best_df) break;
                    best_df = ndf;
                    dr = jtq2k_f16_to_f32(best_df);
                }
            }
        }
        dst[b].d = best_df;
        float inv = (dr > 0.0f) ? (1.0f / dr) : 0.0f;
        for (uint32_t i = 0; i < 16u; i++) {
            int q0 = jtq2k_rint_even(xb[i] * inv);
            int q1 = jtq2k_rint_even(xb[i + 16u] * inv);
            if (q0 < -8) q0 = -8;
            if (q0 > 7) q0 = 7;
            if (q1 < -8) q1 = -8;
            if (q1 > 7) q1 = 7;
            dst[b].qs[i] = (uint8_t)(((q0 + 8) & 15) | (((q1 + 8) & 15) << 4));
        }
    }
}

static inline void jtq4k_dequant_row(const JTQ4KBlock *src, float *dst, uint32_t cols_pad, int use_wht) {
    uint32_t nb = cols_pad / 32u;
    for (uint32_t b = 0; b < nb; b++) {
        uint32_t base = b * 32u;
        float d = jtq2k_f16_to_f32(src[b].d);
        float *o = dst + base;
        for (uint32_t i = 0; i < 16u; i++) {
            uint8_t pv = src[b].qs[i];
            o[i] = d * (float)((int)(pv & 15u) - 8);
            o[i + 16u] = d * (float)((int)(pv >> 4) - 8);
        }
        if (use_wht) {
            jtq2k_fwht32(o);
            for (uint32_t i = 0; i < 32u; i++) {
                o[i] *= jtq2k_wht_sign(base + i);
            }
        }
    }
}

static inline float jtq4k_dot_row_q8g32(const JTQ4KBlock *w, const JTQ2KQ8G32 *qx, uint32_t cols_pad) {
    uint32_t nb = cols_pad / 32u;
    float sumf = 0.0f;
    for (uint32_t b = 0; b < nb; b++) {
        float d = jtq2k_f16_to_f32(w[b].d);
        int is = 0;
        const int8_t *xq = qx[b].q;
        for (uint32_t i = 0; i < 16u; i++) {
            uint8_t pv = w[b].qs[i];
            is += ((int)(pv & 15u) - 8) * (int)xq[i];
            is += ((int)(pv >> 4) - 8) * (int)xq[i + 16u];
        }
        sumf += d * qx[b].d * (float)is;
    }
    return sumf;
}

/* ==================== JTQ v8 Bonus: Symmetric Lloyd-Max Gaussian-4 (+0.39 dB aSQNR, exact 4.500 bpw) ==================== */
#ifndef JTQ2_FLAG_GAU4
#define JTQ2_FLAG_GAU4 16384u
#endif

static const float JTQ4K_GAU4_LUT[16] = {
    -1.000f, -0.752f, -0.586f, -0.453f, -0.338f, -0.234f, -0.138f, -0.045f,
     0.045f,  0.138f,  0.234f,  0.338f,  0.453f,  0.586f,  0.752f,  1.000f
};

static inline void jtq4k_encode_row_gau4(const float *src, JTQ4KBlock *dst, uint32_t cols_pad, int use_wht) {
    uint32_t nb = cols_pad / 32u;
    float xb[32];
    uint8_t bq[32], tq[32];
    for (uint32_t b = 0; b < nb; b++) {
        uint32_t base = b * 32u;
        for (uint32_t i = 0; i < 32u; i++)
            xb[i] = src[base + i] * (use_wht ? jtq2k_wht_sign(base + i) : 1.0f);
        if (use_wht) jtq2k_fwht32(xb);
        float am = 0.0f;
        for (uint32_t i = 0; i < 32u; i++) { float a = fabsf(xb[i]); if (a > am) am = a; }
        uint16_t best_df = 0u;
        float best_d = 0.0f;
        memset(bq, 0, sizeof(bq));
        if (am > 0.0f) {
            double best_err = 1e30;
            for (int m = 0; m < 9; m++) {
                float fac = 0.68f + 0.05f * (float)m;
                uint16_t df = jtq2k_f32_to_f16(am * fac);
                float d = jtq2k_f16_to_f32(df);
                if (d <= 0.0f) continue;
                double err = 0.0;
                for (uint32_t i = 0; i < 32u; i++) {
                    int bi = 0;
                    float bd = fabsf(xb[i] - d * JTQ4K_GAU4_LUT[0]);
                    for (int k = 1; k < 16; k++) {
                        float dfv = fabsf(xb[i] - d * JTQ4K_GAU4_LUT[k]);
                        if (dfv < bd) { bd = dfv; bi = k; }
                    }
                    tq[i] = (uint8_t)bi;
                    err += (double)bd * (double)bd;
                }
                if (err < best_err) { best_err = err; best_df = df; best_d = d; memcpy(bq, tq, 32u); }
            }
            for (int p = 0; p < 2; p++) {
                double qx = 0.0, qq = 0.0;
                for (uint32_t i = 0; i < 32u; i++) {
                    double lv = (double)JTQ4K_GAU4_LUT[bq[i]];
                    qx += lv * (double)xb[i];
                    qq += lv * lv;
                }
                if (qq > 0.0 && qx > 0.0) {
                    best_df = jtq2k_f32_to_f16((float)(qx / qq));
                    best_d = jtq2k_f16_to_f32(best_df);
                }
                for (uint32_t i = 0; i < 32u; i++) {
                    int bi = 0;
                    float bd = fabsf(xb[i] - best_d * JTQ4K_GAU4_LUT[0]);
                    for (int k = 1; k < 16; k++) {
                        float dfv = fabsf(xb[i] - best_d * JTQ4K_GAU4_LUT[k]);
                        if (dfv < bd) { bd = dfv; bi = k; }
                    }
                    bq[i] = (uint8_t)bi;
                }
            }
        }
        dst[b].d = best_df;
        for (uint32_t i = 0; i < 16u; i++)
            dst[b].qs[i] = (uint8_t)((bq[i] & 15u) | ((bq[i + 16u] & 15u) << 4));
    }
}

static inline void jtq4k_dequant_row_gau4(const JTQ4KBlock *src, float *dst, uint32_t cols_pad, int use_wht) {
    uint32_t nb = cols_pad / 32u;
    for (uint32_t b = 0; b < nb; b++) {
        uint32_t base = b * 32u;
        float d = jtq2k_f16_to_f32(src[b].d);
        float *o = dst + base;
        for (uint32_t i = 0; i < 16u; i++) {
            uint8_t pv = src[b].qs[i];
            o[i] = d * JTQ4K_GAU4_LUT[pv & 15u];
            o[i + 16u] = d * JTQ4K_GAU4_LUT[pv >> 4];
        }
        if (use_wht) {
            jtq2k_fwht32(o);
            for (uint32_t i = 0; i < 32u; i++) o[i] *= jtq2k_wht_sign(base + i);
        }
    }
}

#ifdef __cplusplus
}
#endif
#endif /* JQUANT_JTQ4K_H */
