/*
 * jquant_v12.h — JTQ v12 Coordinate-Descent MSE Clipping (CD-3) & 3B64 (3.25 bpw) on R16C4
 * =========================================================================================
 * Builds directly on v11's ultra-fast R16C4 SIMD substrate (zero decode overhead!) and closes
 * heavy-tail outlier degradation via closed-form least-squares scale clipping + LSQ refinement:
 *   - Scans outlier-adaptive clip ratios when kurtosis/crest > 3.2x, plus closed-form
 *     d* = sum(w * q) / sum(q^2) before FP16 rounding and final re-assignment.
 *   - Adds V12-3B64 (3.2500 bpw symmetric [-4..+3] g64 on R16C4), bridging 2.56 and 4.25 bpw.
 *   - Zero decode changes vs v11 R16C4 -> inherits 100% of v11 AVX-512 / AVX2 / ARM64 speed!
 *
 * Clean under -Wall -Wextra -Wshadow -Werror on C99/C11/GNU99.
 */
#ifndef JQUANT_V12_H
#define JQUANT_V12_H

#include "jquant_v11_simd.h"

#ifdef __cplusplus
extern "C" {
#endif

static inline void jtq_v12_stats(const float *w, int n, float *out_amax, float *out_rms) {
    float am = 0.0f;
    double ss = 0.0;
    for (int i = 0; i < n; i++) {
        float v = w[i];
        float a = fabsf(v);
        if (a > am) am = a;
        ss += (double)v * (double)v;
    }
    *out_amax = am;
    *out_rms = (float)sqrt(ss / (double)n);
}

static inline void jtq_v12_encode_2q_tile(const float *wr[16], uint32_t tile_idx, V11_2Q_T *t) {
    memset(t, 0, sizeof(*t));
    static const float lv[4] = {
        -126.0f * JTQ_V10_2Q_INV, -37.0f * JTQ_V10_2Q_INV,
          39.0f * JTQ_V10_2Q_INV, 127.0f * JTQ_V10_2Q_INV
    };
    static const float thr[3] = {
        -0.5f * (126.0f + 37.0f) * JTQ_V10_2Q_INV,
         0.5f * (-37.0f + 39.0f) * JTQ_V10_2Q_INV,
         0.5f * (39.0f + 127.0f) * JTQ_V10_2Q_INV
    };
    static const float rmults_ht[5] = { 0.72f, 0.88f, 1.01f, 1.18f, 1.40f };
    static const float rmults_nm[3] = { 0.88f, 1.01f, 1.16f };
    for (int r = 0; r < 16; r++) {
        if (!wr[r]) continue;
        const float *w = wr[r] + (size_t)tile_idx * 256u;
        for (int g64 = 0; g64 < 4; g64++) {
            const float *wg = w + g64 * 64;
            float amax = 0.0f, rms = 0.0f;
            jtq_v12_stats(wg, 64, &amax, &rms);
            if (rms < 1e-12f && amax < 1e-12f) {
                t->d[g64][r] = jtq_v10_f32_to_f16(1e-12f);
                continue;
            }
            int nc = (amax > 3.2f * (rms + 1e-12f)) ? 5 : 3;
            const float *rm = (nc == 5) ? rmults_ht : rmults_nm;
            uint16_t best_dh = jtq_v10_f32_to_f16(rms > 1e-12f ? rms : 1e-12f);
            double best_err = 1e300;
            uint8_t best_q[64];
            memset(best_q, 1, sizeof(best_q));
            for (int ci = 0; ci < nc; ci++) {
                float d0 = rms * rm[ci];
                if (d0 < 1e-12f) d0 = 1e-12f;
                float inv0 = 1.0f / d0;
                double num = 0.0, den = 0.0;
                for (int k = 0; k < 64; k++) {
                    float v = wg[k] * inv0;
                    int idx = (v < thr[0]) ? 0 : (v < thr[1] ? 1 : (v < thr[2] ? 2 : 3));
                    double l = (double)lv[idx];
                    num += (double)wg[k] * l;
                    den += l * l;
                }
                float d_opt = (den > 1e-20) ? (float)(num / den) : d0;
                if (d_opt < 1e-12f) d_opt = 1e-12f;
                uint16_t dh = jtq_v10_f32_to_f16(d_opt);
                float dq = jtq_v10_f16_to_f32(dh);
                float invq = (dq > 1e-30f) ? (1.0f / dq) : 0.0f;
                double err = 0.0;
                uint8_t cur_q[64];
                for (int k = 0; k < 64; k++) {
                    float v = wg[k] * invq;
                    int idx = (v < thr[0]) ? 0 : (v < thr[1] ? 1 : (v < thr[2] ? 2 : 3));
                    cur_q[k] = (uint8_t)idx;
                    double diff = (double)wg[k] - (double)dq * (double)lv[idx];
                    err += diff * diff;
                }
                if (err < best_err) {
                    best_err = err;
                    best_dh = dh;
                    memcpy(best_q, cur_q, 64);
                }
            }
            t->d[g64][r] = best_dh;
            for (int cg = 0; cg < 4; cg++) {
                uint32_t pack = 0u;
                for (int q = 0; q < 4; q++) {
                    for (int k = 0; k < 4; k++) {
                        pack |= ((uint32_t)best_q[cg * 16 + q * 4 + k] << (k * 8 + q * 2));
                    }
                }
                t->qs[g64][cg][r] = pack;
            }
        }
    }
}

static inline void jtq_v12_encode_linear_group(const float *wg, int n, int qmin, int qmax, float clip_div,
                                               uint16_t *out_dh, int8_t *out_q) {
    float amax = 0.0f, rms = 0.0f;
    jtq_v12_stats(wg, n, &amax, &rms);
    if (amax < 1e-12f) {
        *out_dh = jtq_v10_f32_to_f16(1e-12f);
        memset(out_q, 0, (size_t)n);
        return;
    }
    static const float ratios_ht[5] = { 1.00f, 0.80f, 0.64f, 0.50f, 0.38f };
    static const float ratios_nm[3] = { 1.00f, 0.86f, 0.74f };
    int nc = (amax > 3.2f * (rms + 1e-12f)) ? 5 : 3;
    const float *rat = (nc == 5) ? ratios_ht : ratios_nm;
    float d_base = amax / clip_div;
    uint16_t best_dh = jtq_v10_f32_to_f16(d_base > 1e-12f ? d_base : 1e-12f);
    double best_err = 1e300;
    for (int ci = 0; ci < nc; ci++) {
        float d0 = d_base * rat[ci];
        if (d0 < 1e-12f) d0 = 1e-12f;
        float inv0 = 1.0f / d0;
        double num = 0.0, den = 0.0;
        for (int k = 0; k < n; k++) {
            int iv = (int)lrintf(wg[k] * inv0);
            if (iv < qmin) iv = qmin;
            if (iv > qmax) iv = qmax;
            num += (double)wg[k] * (double)iv;
            den += (double)iv * (double)iv;
        }
        float d_opt = (den > 1e-20) ? (float)(num / den) : d0;
        if (d_opt < 1e-12f) d_opt = 1e-12f;
        uint16_t dh = jtq_v10_f32_to_f16(d_opt);
        float dq = jtq_v10_f16_to_f32(dh);
        float invq = (dq > 1e-30f) ? (1.0f / dq) : 0.0f;
        double err = 0.0;
        int8_t cur[256];
        for (int k = 0; k < n; k++) {
            int iv = (int)lrintf(wg[k] * invq);
            if (iv < qmin) iv = qmin;
            if (iv > qmax) iv = qmax;
            cur[k] = (int8_t)iv;
            double diff = (double)wg[k] - (double)dq * (double)iv;
            err += diff * diff;
        }
        if (err < best_err) {
            best_err = err;
            best_dh = dh;
            memcpy(out_q, cur, (size_t)n);
        }
    }
    *out_dh = best_dh;
}

static inline void jtq_v12_encode_3b64_tile(const float *wr[16], uint32_t tile_idx, V12_3B64_T *t) {
    memset(t, 0, sizeof(*t));
    for (int r = 0; r < 16; r++) {
        if (!wr[r]) continue;
        const float *w = wr[r] + (size_t)tile_idx * 256u;
        for (int g64 = 0; g64 < 4; g64++) {
            int8_t qv[64];
            uint16_t dh = 0u;
            jtq_v12_encode_linear_group(w + g64 * 64, 64, -4, 3, 3.5f, &dh, qv);
            t->d[g64][r] = dh;
            for (int hh = 0; hh < 2; hh++) {
                uint32_t hpack = 0u;
                for (int q = 0; q < 8; q++) {
                    int cg = hh * 2 + (q >> 2);
                    int qt = q & 3;
                    for (int k = 0; k < 4; k++) {
                        uint32_t u = (uint32_t)((int)qv[hh * 32 + q * 4 + k] + 4);
                        t->lo2[g64][cg][r] |= ((u & 3u) << (k * 8 + qt * 2));
                        hpack |= (((u >> 2) & 1u) << (k * 8 + q));
                    }
                }
                t->hi1[g64][hh][r] = hpack;
            }
        }
    }
}

static inline void jtq_v12_encode_4b64_tile(const float *wr[16], uint32_t tile_idx, V11_4B64_T *t) {
    memset(t, 0, sizeof(*t));
    for (int r = 0; r < 16; r++) {
        if (!wr[r]) continue;
        const float *w = wr[r] + (size_t)tile_idx * 256u;
        for (int g64 = 0; g64 < 4; g64++) {
            int8_t qv[64];
            uint16_t dh = 0u;
            jtq_v12_encode_linear_group(w + g64 * 64, 64, -8, 7, 7.5f, &dh, qv);
            t->d[g64][r] = dh;
            for (int p = 0; p < 8; p++) {
                uint32_t pack = 0u;
                for (int h = 0; h < 2; h++) {
                    for (int k = 0; k < 4; k++) {
                        uint32_t u = (uint32_t)((int)qv[p * 8 + h * 4 + k] + 8);
                        pack |= (u << (k * 8 + h * 4));
                    }
                }
                t->qs[g64][p][r] = pack;
            }
        }
    }
}

static inline void jtq_v12_encode_5b32_tile(const float *wr[16], uint32_t tile_idx, V11_5B32_T *t) {
    memset(t, 0, sizeof(*t));
    for (int r = 0; r < 16; r++) {
        if (!wr[r]) continue;
        const float *w = wr[r] + (size_t)tile_idx * 256u;
        int8_t qv[256];
        uint16_t dh = 0u;
        jtq_v12_encode_linear_group(w, 256, -16, 15, 15.5f, &dh, qv);
        t->d[r] = dh;
        for (int g64 = 0; g64 < 4; g64++) {
            const int8_t *qg = qv + g64 * 64;
            for (int hh = 0; hh < 2; hh++) {
                uint32_t hpack = 0u;
                for (int q = 0; q < 8; q++) {
                    for (int k = 0; k < 4; k++) {
                        uint32_t u = (uint32_t)((int)qg[hh * 32 + q * 4 + k] + 16);
                        int p = hh * 4 + (q >> 1);
                        int h = q & 1;
                        t->lo4[g64][p][r] |= ((u & 15u) << (k * 8 + h * 4));
                        hpack |= (((u >> 4) & 1u) << (k * 8 + q));
                    }
                }
                t->hi1[g64][hh][r] = hpack;
            }
        }
    }
}

static inline void jtq_v12_encode_6bf_tile(const float *wr[16], uint32_t tile_idx, V11_6BF_T *t) {
    memset(t, 0, sizeof(*t));
    for (int r = 0; r < 16; r++) {
        if (!wr[r]) continue;
        const float *w = wr[r] + (size_t)tile_idx * 256u;
        int8_t qv[256];
        uint16_t dh = 0u;
        jtq_v12_encode_linear_group(w, 256, -32, 31, 31.5f, &dh, qv);
        t->d[r] = dh;
        for (int g64 = 0; g64 < 4; g64++) {
            const int8_t *qg = qv + g64 * 64;
            for (int cg = 0; cg < 4; cg++) {
                uint32_t hpack = 0u;
                for (int q = 0; q < 4; q++) {
                    for (int k = 0; k < 4; k++) {
                        uint32_t u = (uint32_t)((int)qg[cg * 16 + q * 4 + k] + 32);
                        int p = cg * 2 + (q >> 1);
                        int h = q & 1;
                        t->lo4[g64][p][r] |= ((u & 15u) << (k * 8 + h * 4));
                        hpack |= (((u >> 4) & 3u) << (k * 8 + q * 2));
                    }
                }
                t->hi2[g64][cg][r] = hpack;
            }
        }
    }
}

static inline void jtq_v12_encode_2d16_tile(const float *wr[16], uint32_t tile_idx, V11_2D16_T *t) {
    memset(t, 0, sizeof(*t));
    for (int r = 0; r < 16; r++) {
        if (!wr[r]) continue;
        const float *w = wr[r] + (size_t)tile_idx * 256u;
        float amax = 0.0f, rms = 0.0f;
        jtq_v12_stats(w, 256, &amax, &rms);
        if (amax < 1e-12f) { t->d[r] = jtq_v10_f32_to_f16(1e-12f); continue; }
        float cands[4];
        int nc = (amax > 3.2f * (rms + 1e-12f)) ? 4 : 3;
        cands[0] = amax / 1.90f;
        cands[1] = rms * 1.15f;
        cands[2] = rms * 0.90f;
        cands[3] = rms * 1.45f;
        uint16_t best_dh = jtq_v10_f32_to_f16(cands[0]);
        double best_err = 1e300;
        uint8_t best_c[128];
        memset(best_c, 0, sizeof(best_c));
        for (int ci = 0; ci < nc; ci++) {
            float d0 = cands[ci] > 1e-12f ? cands[ci] : 1e-12f;
            float inv0 = 1.0f / d0;
            double num = 0.0, den = 0.0;
            for (int p = 0; p < 128; p++) {
                float w0 = w[p * 2] * inv0, w1 = w[p * 2 + 1] * inv0;
                uint32_t best = 0u;
                float bd = 1e30f;
                for (uint32_t k = 0u; k < 16u; k++) {
                    float c0 = (float)JTQ_V10_V16_EV_S8[k] * JTQ_V10_V16_INV;
                    float c1 = (float)JTQ_V10_V16_OD_S8[k] * JTQ_V10_V16_INV;
                    float d_e = w0 - c0, d_o = w1 - c1;
                    float dist = d_e * d_e + d_o * d_o;
                    if (dist < bd) { bd = dist; best = k; }
                }
                double c0 = (double)JTQ_V10_V16_EV_S8[best] * JTQ_V10_V16_INV;
                double c1 = (double)JTQ_V10_V16_OD_S8[best] * JTQ_V10_V16_INV;
                num += (double)w[p * 2] * c0 + (double)w[p * 2 + 1] * c1;
                den += c0 * c0 + c1 * c1;
            }
            float d_opt = (den > 1e-20) ? (float)(num / den) : d0;
            if (d_opt < 1e-12f) d_opt = 1e-12f;
            uint16_t dh = jtq_v10_f32_to_f16(d_opt);
            float dq = jtq_v10_f16_to_f32(dh);
            float invq = (dq > 1e-30f) ? (1.0f / dq) : 0.0f;
            double err = 0.0;
            uint8_t cur_c[128];
            for (int p = 0; p < 128; p++) {
                float w0 = w[p * 2] * invq, w1 = w[p * 2 + 1] * invq;
                uint32_t best = 0u;
                float bd = 1e30f;
                for (uint32_t k = 0u; k < 16u; k++) {
                    float c0 = (float)JTQ_V10_V16_EV_S8[k] * JTQ_V10_V16_INV;
                    float c1 = (float)JTQ_V10_V16_OD_S8[k] * JTQ_V10_V16_INV;
                    float d_e = w0 - c0, d_o = w1 - c1;
                    float dist = d_e * d_e + d_o * d_o;
                    if (dist < bd) { bd = dist; best = k; }
                }
                cur_c[p] = (uint8_t)best;
                double d_e = (double)w[p * 2]     - (double)dq * (double)JTQ_V10_V16_EV_S8[best] * JTQ_V10_V16_INV;
                double d_o = (double)w[p * 2 + 1] - (double)dq * (double)JTQ_V10_V16_OD_S8[best] * JTQ_V10_V16_INV;
                err += d_e * d_e + d_o * d_o;
            }
            if (err < best_err) { best_err = err; best_dh = dh; memcpy(best_c, cur_c, 128); }
        }
        t->d[r] = best_dh;
        for (int cg = 0; cg < 16; cg++) {
            uint32_t pack = 0u;
            for (int m = 0; m < 4; m++) {
                for (int h = 0; h < 2; h++) {
                    pack |= ((uint32_t)best_c[cg * 8 + m * 2 + h] << (m * 8 + h * 4));
                }
            }
            t->lo4[cg][r] = pack;
        }
    }
}

static inline void jtq_v12_encode_2d32_tile(const float *wr[16], uint32_t tile_idx, V11_2D32_T *t) {
    memset(t, 0, sizeof(*t));
    for (int r = 0; r < 16; r++) {
        if (!wr[r]) continue;
        const float *w = wr[r] + (size_t)tile_idx * 256u;
        float amax = 0.0f, rms = 0.0f;
        jtq_v12_stats(w, 256, &amax, &rms);
        if (amax < 1e-12f) { t->d[r] = jtq_v10_f32_to_f16(1e-12f); continue; }
        float cands[4];
        int nc = (amax > 3.2f * (rms + 1e-12f)) ? 4 : 3;
        cands[0] = amax / 2.25f;
        cands[1] = rms * 1.15f;
        cands[2] = rms * 0.90f;
        cands[3] = rms * 1.45f;
        uint16_t best_dh = jtq_v10_f32_to_f16(cands[0]);
        double best_err = 1e300;
        uint8_t best_c[128];
        memset(best_c, 0, sizeof(best_c));
        for (int ci = 0; ci < nc; ci++) {
            float d0 = cands[ci] > 1e-12f ? cands[ci] : 1e-12f;
            float inv0 = 1.0f / d0;
            double num = 0.0, den = 0.0;
            for (int p = 0; p < 128; p++) {
                float w0 = w[p * 2] * inv0, w1 = w[p * 2 + 1] * inv0;
                uint32_t best = 0u;
                float bd = 1e30f;
                for (uint32_t k = 0u; k < 32u; k++) {
                    uint32_t b = k & 15u;
                    float s = (k >= 16u) ? -JTQ_V10_V32_INV : JTQ_V10_V32_INV;
                    float d_e = w0 - (float)JTQ_V10_V32_EV_S8[b] * s;
                    float d_o = w1 - (float)JTQ_V10_V32_OD_S8[b] * s;
                    float dist = d_e * d_e + d_o * d_o;
                    if (dist < bd) { bd = dist; best = k; }
                }
                uint32_t b = best & 15u;
                double s = (best >= 16u) ? -(double)JTQ_V10_V32_INV : (double)JTQ_V10_V32_INV;
                double c0 = (double)JTQ_V10_V32_EV_S8[b] * s;
                double c1 = (double)JTQ_V10_V32_OD_S8[b] * s;
                num += (double)w[p * 2] * c0 + (double)w[p * 2 + 1] * c1;
                den += c0 * c0 + c1 * c1;
            }
            float d_opt = (den > 1e-20) ? (float)(num / den) : d0;
            if (d_opt < 1e-12f) d_opt = 1e-12f;
            uint16_t dh = jtq_v10_f32_to_f16(d_opt);
            float dq = jtq_v10_f16_to_f32(dh);
            float invq = (dq > 1e-30f) ? (1.0f / dq) : 0.0f;
            double err = 0.0;
            uint8_t cur_c[128];
            for (int p = 0; p < 128; p++) {
                float w0 = w[p * 2] * invq, w1 = w[p * 2 + 1] * invq;
                uint32_t best = 0u;
                float bd = 1e30f;
                for (uint32_t k = 0u; k < 32u; k++) {
                    uint32_t b = k & 15u;
                    float s = (k >= 16u) ? -JTQ_V10_V32_INV : JTQ_V10_V32_INV;
                    float d_e = w0 - (float)JTQ_V10_V32_EV_S8[b] * s;
                    float d_o = w1 - (float)JTQ_V10_V32_OD_S8[b] * s;
                    float dist = d_e * d_e + d_o * d_o;
                    if (dist < bd) { bd = dist; best = k; }
                }
                cur_c[p] = (uint8_t)best;
                uint32_t b = best & 15u;
                double s = (best >= 16u) ? -(double)JTQ_V10_V32_INV : (double)JTQ_V10_V32_INV;
                double d_e = (double)w[p * 2]     - (double)dq * (double)JTQ_V10_V32_EV_S8[b] * s;
                double d_o = (double)w[p * 2 + 1] - (double)dq * (double)JTQ_V10_V32_OD_S8[b] * s;
                err += d_e * d_e + d_o * d_o;
            }
            if (err < best_err) { best_err = err; best_dh = dh; memcpy(best_c, cur_c, 128); }
        }
        t->d[r] = best_dh;
        for (int cg = 0; cg < 16; cg++) {
            uint32_t pack = 0u;
            uint8_t sbyte = 0u;
            for (int m = 0; m < 4; m++) {
                for (int h = 0; h < 2; h++) {
                    uint32_t c = best_c[cg * 8 + m * 2 + h];
                    pack |= ((c & 15u) << (m * 8 + h * 4));
                    if (c >= 16u) sbyte |= (uint8_t)(1u << (h * 4 + m));
                }
            }
            t->lo4[cg][r] = pack;
            t->sg[cg][r] = sbyte;
        }
    }
}

static inline void jtq_v12_encode_row_group(const float *wr[16], uint32_t cols_pad, uint32_t flags, uint8_t *dst_rg) {
    uint32_t n_tpg = cols_pad / 256u;
    size_t tsz = jtq_v11_tile_bytes(flags);
    for (uint32_t tp = 0u; tp < n_tpg; tp++) {
        uint8_t *dp = dst_rg + (size_t)tp * tsz;
        if (flags & JTQ2_FLAG_V12_3B64)      jtq_v12_encode_3b64_tile(wr, tp, (V12_3B64_T *)dp);
        else if (flags & JTQ2_FLAG_V10_2Q)   jtq_v12_encode_2q_tile(wr, tp, (V11_2Q_T *)dp);
        else if (flags & JTQ2_FLAG_V10_2D16) jtq_v12_encode_2d16_tile(wr, tp, (V11_2D16_T *)dp);
        else if (flags & JTQ2_FLAG_V10_2D32) jtq_v12_encode_2d32_tile(wr, tp, (V11_2D32_T *)dp);
        else if (flags & JTQ2_FLAG_V10_4B64) jtq_v12_encode_4b64_tile(wr, tp, (V11_4B64_T *)dp);
        else if (flags & JTQ2_FLAG_V10_5B32) jtq_v12_encode_5b32_tile(wr, tp, (V11_5B32_T *)dp);
        else if (flags & JTQ2_FLAG_V10_6BF)  jtq_v12_encode_6bf_tile(wr, tp, (V11_6BF_T *)dp);
    }
}

#ifdef __cplusplus
}
#endif

#endif /* JQUANT_V12_H */
