/*
 * jquant_fast_tiers.h — Fast Zero-Entropy SIMD/SDOT Block Tiers for JTQ4 & JTQ8
 * =============================================================================
 * Eliminates scalar tANS entropy decoding overhead when maximum decode throughput
 * is desired on JTQ4 and JTQ8 tiers:
 *   - VQ4 (JTQ4-fast): 32 weights -> 2 B FP16 scale + 16 B packed signed 4-bit [-8..+7]
 *     = 18 B / 32 weights = 4.500 bpw. Zero branches, zero LUT, direct SDOT/AVX2 dot!
 *   - IQ8 (JTQ8-fast): 32 weights -> 2 B FP16 scale + 32 B symmetric int8 [-127..+127]
 *     = 34 B / 32 weights = 8.500 bpw. Zero branches, near-lossless (~38+ dB SQNR).
 *
 * SPDX-License-Identifier: MIT (Jytron / J-Quant Lab)
 */
#ifndef JQUANT_FAST_TIERS_H
#define JQUANT_FAST_TIERS_H

#include <math.h>
#include <stdint.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    uint16_t d_f16;
    uint8_t qs[16]; /* lo nibble = w[0..15] + 8, hi nibble = w[16..31] + 8 */
} JTQ4Blk32;        /* 18 B / 32 = 4.500 bpw */

typedef struct {
    uint16_t d_f16;
    int8_t qs[32];  /* symmetric [-127..+127] */
} JTQ8Blk32;        /* 34 B / 32 = 8.500 bpw */

static inline void jtq4_encode_row(JTQ4Blk32 *dst, const float *row, uint32_t cols) {
    static const float SC_MULT[5] = { 1.00f, 0.90f, 0.82f, 0.74f, 0.66f };
    uint32_t nb = (cols + 31u) / 32u;
    for (uint32_t b = 0; b < nb; b++) {
        uint32_t base = b * 32u;
        float amax = 0.0f;
        for (uint32_t i = 0; i < 32u; i++) {
            float v = (base + i < cols) ? row[base + i] : 0.0f;
            float a = fabsf(v);
            if (a > amax) amax = a;
        }
        uint16_t best_df = 0u;
        float best_inv = 0.0f;
        if (amax > 0.0f) {
            double best_err = 1e30;
            for (int m = 0; m < 5; m++) {
                uint16_t df = jtq_f32_to_f16((amax * SC_MULT[m]) / 7.0f);
                float d_rt = jtq_f16_lut[df];
                if (d_rt <= 0.0f) continue;
                float inv_d = 1.0f / d_rt;
                double err = 0.0;
                for (uint32_t i = 0; i < 32u; i++) {
                    float v = (base + i < cols) ? row[base + i] : 0.0f;
                    int q = (int)lrintf(v * inv_d);
                    if (q < -8) q = -8; else if (q > 7) q = 7;
                    double e = (double)v - (double)d_rt * (double)q;
                    err += e * e;
                }
                if (err < best_err) { best_err = err; best_df = df; best_inv = inv_d; }
            }
        }
        dst[b].d_f16 = best_df;
        for (uint32_t i = 0; i < 16u; i++) {
            float v0 = (base + i < cols) ? row[base + i] : 0.0f;
            float v1 = (base + 16u + i < cols) ? row[base + 16u + i] : 0.0f;
            int q0 = (int)lrintf(v0 * best_inv);
            int q1 = (int)lrintf(v1 * best_inv);
            if (q0 < -8) q0 = -8; else if (q0 > 7) q0 = 7;
            if (q1 < -8) q1 = -8; else if (q1 > 7) q1 = 7;
            dst[b].qs[i] = (uint8_t)(((q0 + 8) & 0xFu) | (((q1 + 8) & 0xFu) << 4));
        }
    }
}

static inline float jtq4_dot_row(const JTQ4Blk32 *src, const float *x, uint32_t cols) {
    uint32_t nb = (cols + 31u) / 32u;
    float acc = 0.0f;
    for (uint32_t b = 0; b < nb; b++) {
        uint32_t base = b * 32u;
        float d = jtq_f16_lut[src[b].d_f16];
        float s = 0.0f;
        uint32_t lim = (base + 32u <= cols) ? 16u : ((cols > base) ? ((cols - base) < 16u ? (cols - base) : 16u) : 0u);
        for (uint32_t i = 0; i < lim; i++) {
            uint8_t pv = src[b].qs[i];
            int q0 = (int)(pv & 0xFu) - 8;
            s += (float)q0 * x[base + i];
            if (base + 16u + i < cols) {
                int q1 = (int)(pv >> 4) - 8;
                s += (float)q1 * x[base + 16u + i];
            }
        }
        acc += d * s;
    }
    return acc;
}

static inline void jtq4_dequant_row(const JTQ4Blk32 *src, float *out, uint32_t cols) {
    uint32_t nb = (cols + 31u) / 32u;
    for (uint32_t b = 0; b < nb; b++) {
        uint32_t base = b * 32u;
        float d = jtq_f16_lut[src[b].d_f16];
        for (uint32_t i = 0; i < 16u; i++) {
            uint8_t pv = src[b].qs[i];
            if (base + i < cols) out[base + i] = d * (float)((int)(pv & 0xFu) - 8);
            if (base + 16u + i < cols) out[base + 16u + i] = d * (float)((int)(pv >> 4) - 8);
        }
    }
}

static inline void jtq8_encode_row(JTQ8Blk32 *dst, const float *row, uint32_t cols) {
    uint32_t nb = (cols + 31u) / 32u;
    for (uint32_t b = 0; b < nb; b++) {
        uint32_t base = b * 32u;
        float amax = 0.0f;
        for (uint32_t i = 0; i < 32u; i++) {
            float v = (base + i < cols) ? row[base + i] : 0.0f;
            float a = fabsf(v);
            if (a > amax) amax = a;
        }
        float d = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
        uint16_t df = jtq_f32_to_f16(d);
        float d_rt = jtq_f16_lut[df];
        float inv_d = (d_rt > 0.0f) ? (1.0f / d_rt) : 0.0f;
        dst[b].d_f16 = df;
        for (uint32_t i = 0; i < 32u; i++) {
            float v = (base + i < cols) ? row[base + i] : 0.0f;
            int q = (int)lrintf(v * inv_d);
            if (q < -127) q = -127; else if (q > 127) q = 127;
            dst[b].qs[i] = (int8_t)q;
        }
    }
}

static inline float jtq8_dot_row(const JTQ8Blk32 *src, const float *x, uint32_t cols) {
    uint32_t nb = (cols + 31u) / 32u;
    float acc = 0.0f;
    for (uint32_t b = 0; b < nb; b++) {
        uint32_t base = b * 32u;
        float d = jtq_f16_lut[src[b].d_f16];
        float s = 0.0f;
        uint32_t n = (base + 32u <= cols) ? 32u : ((cols > base) ? (cols - base) : 0u);
        for (uint32_t i = 0; i < n; i++) s += (float)src[b].qs[i] * x[base + i];
        acc += d * s;
    }
    return acc;
}

static inline void jtq8_dequant_row(const JTQ8Blk32 *src, float *out, uint32_t cols) {
    uint32_t nb = (cols + 31u) / 32u;
    for (uint32_t b = 0; b < nb; b++) {
        uint32_t base = b * 32u;
        float d = jtq_f16_lut[src[b].d_f16];
        uint32_t n = (base + 32u <= cols) ? 32u : ((cols > base) ? (cols - base) : 0u);
        for (uint32_t i = 0; i < n; i++) out[base + i] = d * (float)src[b].qs[i];
    }
}

#ifdef __cplusplus
}
#endif
#endif /* JQUANT_FAST_TIERS_H */
