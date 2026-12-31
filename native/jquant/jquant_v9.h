/*
 * jquant_v9.h — JTQ v9 Core Formats, CrossRHT Orthogonal Rotation & Portable C99 Kernels
 * ======================================================================================
 * JTQ v9 replaces scalar/K-block v8 formats as Jytron's primary quantization family:
 *   - JTQ9-2D16-V16 (2.0625 bpw, GGML JTQ2 flag 1<<17): Ultra-compact 2D-16 VQ + CrossRHT
 *   - JTQ9-2D32-V16 (2.5625 bpw, GGML JTQ2 flag 1<<18): Sweet-spot <5% error Antipodal 2D-32 + CrossRHT
 *   - JTQ9-4B-B64   (4.2500 bpw, GGML JTQ2 flag 1<<19): High-precision 4-bit g64 shift-free + CrossRHT
 *   - JTQ9-5B-V16   (5.0625 bpw, GGML JTQ2 flag 1<<20): 5-bit g32 bitmask lo4+hi1 + CrossRHT
 *   - JTQ9-6B-FAST  (6.0625 bpw, GGML JTQ2 flag 1<<21): Near-lossless 6-bit g32 bitmask + CrossRHT
 *
 * Clean under -Wall -Wextra -Wshadow -Werror on C99/C11/GNU99 and x86_64/ARM64/RISC-V.
 */
#ifndef JQUANT_V9_H
#define JQUANT_V9_H

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Bit flags inside JTQ2TensorHdr.flags (bits 16..21; non-overlapping with v3..v8 bits 0..15) */
#define JTQ2_FLAG_V9_CRHT  (1u << 16)
#define JTQ2_FLAG_V9_2D16  (1u << 17)
#define JTQ2_FLAG_V9_2D32  (1u << 18)
#define JTQ2_FLAG_V9_4B64  (1u << 19)
#define JTQ2_FLAG_V9_5B32  (1u << 20)
#define JTQ2_FLAG_V9_6BF   (1u << 21)
#define JTQ2_FLAG_V9_ANY   (JTQ2_FLAG_V9_2D16 | JTQ2_FLAG_V9_2D32 | JTQ2_FLAG_V9_4B64 | \
                            JTQ2_FLAG_V9_5B32 | JTQ2_FLAG_V9_6BF)

/* ==================== V9 Block Layouts (16 rows x 256 cols = 4096 weights per tile) ==================== */
typedef struct {
    uint8_t  nib[16][64]; /* [sg=0..15][r*4+t]: 2x 4-bit 2D-16 pair codes */
    uint16_t d[16];
} V9_2D16_V16; /* 1056 B / 4096 = 2.0625 bpw */

typedef struct {
    uint8_t  lo4[16][64]; /* [sg=0..15][r*4+t]: 2x 4-bit lo indices */
    uint64_t hi_ev[16];   /* [sg=0..15]: sign bit for even pairs */
    uint64_t hi_od[16];   /* [sg=0..15]: sign bit for odd pairs */
    uint16_t d[16];
} V9_2D32_V16; /* 1312 B / 4096 = 2.5625 bpw */

typedef struct {
    uint8_t  qs[32][64];  /* [sg=0..31][r*4+t]: 4-bit low / high nibbles */
    uint16_t d[4][16];    /* 1 FP16 scale per 64 cols x 16 rows */
} V9_4B_B64; /* 2176 B / 4096 = 4.2500 bpw */

typedef struct {
    uint8_t  lo4[32][64]; /* [sg=0..31][r*4+t]: lo 4 bits */
    uint64_t hi_ev[32];   /* [sg=0..31]: bit 4 (+16) for even weights */
    uint64_t hi_od[32];   /* [sg=0..31]: bit 4 (+16) for odd weights */
    uint16_t d[16];       /* 1 FP16 scale per 256 cols */
} V9_5B_V16; /* 2592 B / 4096 = 5.0625 bpw */

typedef struct {
    uint8_t  lo4[32][64]; /* [sg=0..31][r*4+t]: lo 4 bits */
    uint64_t b4_ev[32];   /* [sg=0..31]: bit 4 (+16) for even weights */
    uint64_t b4_od[32];   /* [sg=0..31]: bit 4 (+16) for odd weights */
    uint64_t b5_ev[32];   /* [sg=0..31]: bit 5 (+32) for even weights */
    uint64_t b5_od[32];   /* [sg=0..31]: bit 5 (+32) for odd weights */
    uint16_t d[16];       /* 1 FP16 scale per 256 cols */
} V9_6B_FAST; /* 3104 B / 4096 = 6.0625 bpw */

typedef struct {
    int32_t *x4;
    int32_t *bs64;
    float   *xd64;
} V9Act;

typedef struct {
    int32_t *x4;
    int32_t *bs32;
    float   *xd32;
} V9Act32;

/* ==================== Pre-converged Static Gaussian 2D Codebooks ==================== */
#define JTQ_V9_V32_INV 0.018298017f
#define JTQ_V9_V16_INV 0.015725449f

static const int8_t JTQ_V9_V32_Q8[32][2] = {
    {1,24},{25,5},{64,28},{34,48},{4,68},{-28,37},{-53,11},{91,-4},
    {123,37},{81,77},{40,105},{-13,125},{-35,76},{-80,101},{-70,48},{-127,41},
    {-1,-24},{-25,-5},{-64,-28},{-34,-48},{-4,-68},{28,-37},{53,-11},{-91,4},
    {-123,-37},{-81,-77},{-40,-105},{13,-125},{35,-76},{80,-101},{70,-48},{127,-41}
};

static const uint8_t JTQ_V9_V32_EV_U8[16] = {
    128,152,191,161,131,99,74,218,250,208,167,114,92,47,57,0
};

static const uint8_t JTQ_V9_V32_OD_U8[16] = {
    151,132,155,175,195,164,138,123,164,204,232,252,203,228,175,168
};

static const int8_t JTQ_V9_V16_Q8[16][2] = {
    {1,-1},{60,8},{22,52},{-34,48},{-57,-4},{-25,-53},{33,-47},{127,19},
    {79,88},{0,119},{-79,93},{-116,23},{-103,-58},{-42,-116},{40,-114},{103,-60}
};

static const uint8_t JTQ_V9_V16_EV_U8[16] = {
    128,187,149,93,70,102,160,254,206,127,48,11,24,85,167,230
};

static const uint8_t JTQ_V9_V16_OD_U8[16] = {
    126,135,179,175,123,74,80,146,215,246,220,150,69,11,13,67
};

/* ==================== Self-Contained FP16 Helpers ==================== */
static inline float jtq_v9_f16_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t bits;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            exp = 1u;
            while ((mant & 0x400u) == 0u) { mant <<= 1; exp--; }
            mant &= 0x3FFu;
            bits = sign | ((exp + 112u) << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f;
    memcpy(&f, &bits, 4);
    return f;
}

static inline uint16_t jtq_v9_f32_to_f16(float f) {
    uint32_t bits;
    memcpy(&bits, &f, 4);
    uint16_t sign = (uint16_t)((bits >> 16) & 0x8000u);
    int32_t exp   = (int32_t)((bits >> 23) & 0xFFu) - 127;
    uint32_t mant = bits & 0x7FFFFFu;
    if (exp > 15) return (uint16_t)(sign | 0x7BFFu);
    if (exp < -24) return sign;
    if (exp < -14) {
        uint32_t shift = (uint32_t)(-14 - exp + 13);
        uint32_t sub = (mant | 0x800000u) >> shift;
        return (uint16_t)(sign | (uint16_t)sub);
    }
    uint32_t m10 = (mant + 0x1000u) >> 13;
    int32_t e5 = exp + 15;
    if (m10 >= 0x400u) { m10 = 0u; e5++; if (e5 > 30) return (uint16_t)(sign | 0x7BFFu); }
    return (uint16_t)(sign | ((uint32_t)e5 << 10) | (m10 & 0x3FFu));
}

static inline uint32_t jtq_v9_row_groups(uint32_t rows) { return (rows + 15u) >> 4; }
static inline uint32_t jtq_v9_pad_cols(uint32_t cols)   { return (cols + 255u) & ~255u; }

static inline size_t jtq_v9_block_bytes(uint32_t flags) {
    if (flags & JTQ2_FLAG_V9_2D16) return sizeof(V9_2D16_V16);
    if (flags & JTQ2_FLAG_V9_2D32) return sizeof(V9_2D32_V16);
    if (flags & JTQ2_FLAG_V9_4B64) return sizeof(V9_4B_B64);
    if (flags & JTQ2_FLAG_V9_5B32) return sizeof(V9_5B_V16);
    if (flags & JTQ2_FLAG_V9_6BF)  return sizeof(V9_6B_FAST);
    return 0u;
}

static inline size_t jtq_v9_tensor_bytes(uint32_t flags, uint32_t rows, uint32_t cols_pad) {
    size_t blk = jtq_v9_block_bytes(flags);
    uint32_t nrg = jtq_v9_row_groups(rows);
    uint32_t nb = cols_pad / 256u;
    return (size_t)nrg * (size_t)nb * blk;
}

static inline uint32_t jtq_v9_uses_g32(uint32_t flags) {
    return (flags & (JTQ2_FLAG_V9_4B64 | JTQ2_FLAG_V9_5B32 | JTQ2_FLAG_V9_6BF)) ? 1u : 0u;
}

/* ==================== CrossRHT Deterministic Orthogonal Rotation ==================== */
static inline float jtq_v9_rht_sign(uint32_t pass, uint32_t idx) {
    uint32_t h = (idx + 0x9e3779b9u * (pass + 1u)) * 2654435761u;
    h ^= h >> 16;
    return (h & 1u) ? -1.0f : 1.0f;
}

static inline uint32_t jtq_v9_gcd_u32(uint32_t a, uint32_t b) {
    while (b) { uint32_t t = a % b; a = b; b = t; }
    return a;
}

static inline uint32_t jtq_v9_rht_step(uint32_t cols_pad) {
    uint32_t step = 257u;
    if (cols_pad <= 256u) return 1u;
    while (jtq_v9_gcd_u32(step, cols_pad) != 1u) step += 2u;
    return step;
}

static inline void jtq_v9_fwht256_portable(float *v) {
    for (uint32_t len = 1u; len < 256u; len <<= 1) {
        for (uint32_t i = 0u; i < 256u; i += len << 1) {
            for (uint32_t j = 0u; j < len; j++) {
                float a = v[i + j], b = v[i + j + len];
                v[i + j] = a + b;
                v[i + j + len] = a - b;
            }
        }
    }
    const float inv = 1.0f / 16.0f;
    for (uint32_t i = 0u; i < 256u; i++) v[i] *= inv;
}

static inline void jtq_v9_cross_rht_fwd_portable(float *v, float *tmp, uint32_t cols_pad) {
    for (uint32_t i = 0u; i < cols_pad; i++) v[i] *= jtq_v9_rht_sign(0u, i);
    for (uint32_t c = 0u; c < cols_pad; c += 256u) jtq_v9_fwht256_portable(v + c);
    uint32_t step = jtq_v9_rht_step(cols_pad);
    for (uint32_t i = 0u; i < cols_pad; i++) {
        uint32_t dst = (uint32_t)(((uint64_t)i * step) % cols_pad);
        tmp[dst] = v[i] * jtq_v9_rht_sign(1u, dst);
    }
    memcpy(v, tmp, (size_t)cols_pad * sizeof(float));
    for (uint32_t c = 0u; c < cols_pad; c += 256u) jtq_v9_fwht256_portable(v + c);
}

/* ==================== Activation Quantizers (Portable C99) ==================== */
static inline void jtq_v9_quant_x_g64_portable(const float *x, V9Act *act, uint32_t cols_pad) {
    uint32_t ng = cols_pad / 64u;
    int8_t xf[64];
    for (uint32_t g = 0u; g < ng; g++) {
        const float *xp = x + g * 64u;
        float am = 0.0f;
        for (uint32_t i = 0u; i < 64u; i++) {
            float av = fabsf(xp[i]);
            if (av > am) am = av;
        }
        float d = am * (1.0f / 127.0f);
        float inv = (am > 0.0f) ? (127.0f / am) : 0.0f;
        int32_t bsum = 0;
        for (uint32_t i = 0u; i < 64u; i++) {
            int q = (int)lrintf(xp[i] * inv);
            if (q < -127) q = -127;
            if (q > 127)  q = 127;
            xf[i] = (int8_t)q;
            bsum += q;
        }
        act->bs64[g] = bsum;
        act->xd64[g] = d;
        for (uint32_t s = 0u; s < 4u; s++) {
            uint32_t c16 = g * 4u + s;
            const uint8_t *p = (const uint8_t *)(xf + s * 16u);
            act->x4[c16 * 4u + 0u] = (int32_t)((uint32_t)p[0] | ((uint32_t)p[4] << 8) | ((uint32_t)p[8]  << 16) | ((uint32_t)p[12] << 24));
            act->x4[c16 * 4u + 1u] = (int32_t)((uint32_t)p[1] | ((uint32_t)p[5] << 8) | ((uint32_t)p[9]  << 16) | ((uint32_t)p[13] << 24));
            act->x4[c16 * 4u + 2u] = (int32_t)((uint32_t)p[2] | ((uint32_t)p[6] << 8) | ((uint32_t)p[10] << 16) | ((uint32_t)p[14] << 24));
            act->x4[c16 * 4u + 3u] = (int32_t)((uint32_t)p[3] | ((uint32_t)p[7] << 8) | ((uint32_t)p[11] << 16) | ((uint32_t)p[15] << 24));
        }
    }
}

static inline void jtq_v9_quant_x_g32_portable(const float *x, V9Act32 *act, uint32_t cols_pad) {
    uint32_t ng = cols_pad / 32u;
    int8_t xf[32];
    for (uint32_t g = 0u; g < ng; g++) {
        const float *xp = x + g * 32u;
        float am = 0.0f;
        for (uint32_t i = 0u; i < 32u; i++) {
            float av = fabsf(xp[i]);
            if (av > am) am = av;
        }
        float d = am * (1.0f / 127.0f);
        float inv = (am > 0.0f) ? (127.0f / am) : 0.0f;
        int32_t bsum = 0;
        for (uint32_t i = 0u; i < 32u; i++) {
            int q = (int)lrintf(xp[i] * inv);
            if (q < -127) q = -127;
            if (q > 127)  q = 127;
            xf[i] = (int8_t)q;
            bsum += q;
        }
        act->bs32[g] = bsum;
        act->xd32[g] = d;
        for (uint32_t s = 0u; s < 2u; s++) {
            uint32_t c16 = g * 2u + s;
            const uint8_t *p = (const uint8_t *)(xf + s * 16u);
            act->x4[c16 * 4u + 0u] = (int32_t)((uint32_t)p[0] | ((uint32_t)p[4] << 8) | ((uint32_t)p[8]  << 16) | ((uint32_t)p[12] << 24));
            act->x4[c16 * 4u + 1u] = (int32_t)((uint32_t)p[1] | ((uint32_t)p[5] << 8) | ((uint32_t)p[9]  << 16) | ((uint32_t)p[13] << 24));
            act->x4[c16 * 4u + 2u] = (int32_t)((uint32_t)p[2] | ((uint32_t)p[6] << 8) | ((uint32_t)p[10] << 16) | ((uint32_t)p[14] << 24));
            act->x4[c16 * 4u + 3u] = (int32_t)((uint32_t)p[3] | ((uint32_t)p[7] << 8) | ((uint32_t)p[11] << 16) | ((uint32_t)p[15] << 24));
        }
    }
}

/* ==================== Portable Encoders (1 Row-Group <= 16 Rows x cols) ==================== */
static inline void jtq_v9_encode_rg_2d16_portable(const float *w_rot, uint32_t rlim, uint32_t cols_pad, V9_2D16_V16 *out) {
    uint32_t nb = cols_pad / 256u;
    memset(out, 0, (size_t)nb * sizeof(V9_2D16_V16));
    float cb[16][2], cb_n2[16];
    for (int k = 0; k < 16; k++) {
        cb[k][0] = (float)JTQ_V9_V16_Q8[k][0] * JTQ_V9_V16_INV;
        cb[k][1] = (float)JTQ_V9_V16_Q8[k][1] * JTQ_V9_V16_INV;
        cb_n2[k] = 0.5f * (cb[k][0] * cb[k][0] + cb[k][1] * cb[k][1]);
    }
    for (uint32_t r = 0u; r < rlim; r++) {
        const float *wr = w_rot + (size_t)r * cols_pad;
        for (uint32_t b = 0u; b < nb; b++) {
            const float *wb = wr + (size_t)b * 256u;
            double s2 = 0.0;
            for (uint32_t j = 0u; j < 256u; j++) s2 += (double)wb[j] * (double)wb[j];
            float rms = sqrtf((float)(s2 * (1.0 / 256.0)));
            uint16_t dh = 0u;
            float best_d = 0.0f;
            if (rms > 0.0f) {
                static const float mults[5] = { 0.85f, 0.93f, 1.00f, 1.07f, 1.15f };
                double best_err = 1e30;
                for (int mi = 0; mi < 5; mi++) {
                    uint16_t th = jtq_v9_f32_to_f16(rms * mults[mi]);
                    float td = jtq_v9_f16_to_f32(th);
                    if (td <= 0.0f) continue;
                    double err = 0.0;
                    for (uint32_t j = 0u; j < 256u; j += 2u) {
                        float w0 = wb[j], w1 = wb[j + 1u];
                        float best_sc = -1e30f;
                        int bk = 0;
                        for (int k = 0; k < 16; k++) {
                            float sc = w0 * cb[k][0] + w1 * cb[k][1] - td * cb_n2[k];
                            if (sc > best_sc) { best_sc = sc; bk = k; }
                        }
                        float e0 = w0 - td * cb[bk][0], e1 = w1 - td * cb[bk][1];
                        err += (double)(e0 * e0 + e1 * e1);
                    }
                    if (err < best_err) { best_err = err; dh = th; best_d = td; }
                }
            }
            out[b].d[r] = dh;
            for (int sg = 0; sg < 16; sg++) {
                const float *ws = wb + (uint32_t)sg * 16u;
                for (int t = 0; t < 4; t++) {
                    float x0 = ws[t * 4 + 0], x1 = ws[t * 4 + 1];
                    float x2 = ws[t * 4 + 2], x3 = ws[t * 4 + 3];
                    int bk0 = 0, bk1 = 0;
                    if (best_d > 0.0f) {
                        float s0 = -1e30f, s1 = -1e30f;
                        for (int k = 0; k < 16; k++) {
                            float dn = best_d * cb_n2[k];
                            float a = x0 * cb[k][0] + x1 * cb[k][1] - dn;
                            float c = x2 * cb[k][0] + x3 * cb[k][1] - dn;
                            if (a > s0) { s0 = a; bk0 = k; }
                            if (c > s1) { s1 = c; bk1 = k; }
                        }
                    }
                    out[b].nib[sg][r * 4u + (uint32_t)t] = (uint8_t)((bk0 & 0x0F) | ((bk1 & 0x0F) << 4));
                }
            }
        }
    }
}

static inline void jtq_v9_encode_rg_2d32_portable(const float *w_rot, uint32_t rlim, uint32_t cols_pad, V9_2D32_V16 *out) {
    uint32_t nb = cols_pad / 256u;
    memset(out, 0, (size_t)nb * sizeof(V9_2D32_V16));
    float cb[16][2], cb_n2[16];
    for (int k = 0; k < 16; k++) {
        cb[k][0] = (float)JTQ_V9_V32_Q8[k][0] * JTQ_V9_V32_INV;
        cb[k][1] = (float)JTQ_V9_V32_Q8[k][1] * JTQ_V9_V32_INV;
        cb_n2[k] = 0.5f * (cb[k][0] * cb[k][0] + cb[k][1] * cb[k][1]);
    }
    for (uint32_t r = 0u; r < rlim; r++) {
        const float *wr = w_rot + (size_t)r * cols_pad;
        for (uint32_t b = 0u; b < nb; b++) {
            const float *wb = wr + (size_t)b * 256u;
            double s2 = 0.0;
            for (uint32_t j = 0u; j < 256u; j++) s2 += (double)wb[j] * (double)wb[j];
            float rms = sqrtf((float)(s2 * (1.0 / 256.0)));
            uint16_t dh = 0u;
            float best_d = 0.0f;
            if (rms > 0.0f) {
                static const float mults[5] = { 0.85f, 0.93f, 1.00f, 1.07f, 1.15f };
                double best_err = 1e30;
                for (int mi = 0; mi < 5; mi++) {
                    uint16_t th = jtq_v9_f32_to_f16(rms * mults[mi]);
                    float td = jtq_v9_f16_to_f32(th);
                    if (td <= 0.0f) continue;
                    double err = 0.0;
                    for (uint32_t j = 0u; j < 256u; j += 2u) {
                        float w0 = wb[j], w1 = wb[j + 1u];
                        float best_sc = -1e30f;
                        int bk = 0, sgn = 0;
                        for (int k = 0; k < 16; k++) {
                            float dotp = w0 * cb[k][0] + w1 * cb[k][1];
                            float sc = fabsf(dotp) - td * cb_n2[k];
                            if (sc > best_sc) { best_sc = sc; bk = k; sgn = (dotp < 0.0f); }
                        }
                        float q0 = (sgn ? -cb[bk][0] : cb[bk][0]) * td;
                        float q1 = (sgn ? -cb[bk][1] : cb[bk][1]) * td;
                        float e0 = w0 - q0, e1 = w1 - q1;
                        err += (double)(e0 * e0 + e1 * e1);
                    }
                    if (err < best_err) { best_err = err; dh = th; best_d = td; }
                }
            }
            out[b].d[r] = dh;
            for (int sg = 0; sg < 16; sg++) {
                const float *ws = wb + (uint32_t)sg * 16u;
                for (int t = 0; t < 4; t++) {
                    uint32_t bit = r * 4u + (uint32_t)t;
                    float x0 = ws[t * 4 + 0], x1 = ws[t * 4 + 1];
                    float x2 = ws[t * 4 + 2], x3 = ws[t * 4 + 3];
                    int bk0 = 0, bk1 = 0, sg0 = 0, sg1 = 0;
                    if (best_d > 0.0f) {
                        float bs0 = -1e30f, bs1 = -1e30f;
                        for (int k = 0; k < 16; k++) {
                            float dn = best_d * cb_n2[k];
                            float d0 = x0 * cb[k][0] + x1 * cb[k][1];
                            float d1 = x2 * cb[k][0] + x3 * cb[k][1];
                            float sc0 = fabsf(d0) - dn;
                            float sc1 = fabsf(d1) - dn;
                            if (sc0 > bs0) { bs0 = sc0; bk0 = k; sg0 = (d0 < 0.0f); }
                            if (sc1 > bs1) { bs1 = sc1; bk1 = k; sg1 = (d1 < 0.0f); }
                        }
                    }
                    out[b].lo4[sg][bit] = (uint8_t)((bk0 & 0x0F) | ((bk1 & 0x0F) << 4));
                    if (sg0) out[b].hi_ev[sg] |= (1ULL << bit);
                    if (sg1) out[b].hi_od[sg] |= (1ULL << bit);
                }
            }
        }
    }
}

static inline void jtq_v9_encode_rg_4b64_portable(const float *w_rot, uint32_t rlim, uint32_t cols_pad, V9_4B_B64 *out) {
    uint32_t nb = cols_pad / 256u;
    memset(out, 0, (size_t)nb * sizeof(V9_4B_B64));
    for (uint32_t r = 0u; r < rlim; r++) {
        const float *wr = w_rot + (size_t)r * cols_pad;
        for (uint32_t b = 0u; b < nb; b++) {
            const float *wb = wr + (size_t)b * 256u;
            for (int g = 0; g < 4; g++) {
                const float *wg = wb + (uint32_t)g * 64u;
                float am = 0.0f;
                for (uint32_t j = 0u; j < 64u; j++) {
                    float a = fabsf(wg[j]);
                    if (a > am) am = a;
                }
                uint16_t dh = jtq_v9_f32_to_f16(am * (1.0f / 7.5f));
                float d = jtq_v9_f16_to_f32(dh);
                float inv = (d > 0.0f) ? (1.0f / d) : 0.0f;
                out[b].d[g][r] = dh;
                for (int s = 0; s < 4; s++) {
                    const float *ws = wg + (uint32_t)s * 16u;
                    int sg0 = (g * 4 + s) * 2;
                    int sg1 = sg0 + 1;
                    for (int t = 0; t < 4; t++) {
                        uint8_t qv[4];
                        for (int e = 0; e < 4; e++) {
                            int q = (d > 0.0f) ? (int)lrintf(ws[t * 4 + e] * inv + 7.5f) : 7;
                            if (q < 0) q = 0;
                            if (q > 15) q = 15;
                            qv[e] = (uint8_t)q;
                        }
                        out[b].qs[sg0][r * 4u + (uint32_t)t] = (uint8_t)(qv[0] | (qv[1] << 4));
                        out[b].qs[sg1][r * 4u + (uint32_t)t] = (uint8_t)(qv[2] | (qv[3] << 4));
                    }
                }
            }
        }
    }
}

static inline void jtq_v9_encode_rg_5b32_portable(const float *w_rot, uint32_t rlim, uint32_t cols_pad, V9_5B_V16 *out) {
    uint32_t nb = cols_pad / 256u;
    memset(out, 0, (size_t)nb * sizeof(V9_5B_V16));
    for (uint32_t r = 0u; r < rlim; r++) {
        const float *wr = w_rot + (size_t)r * cols_pad;
        for (uint32_t b = 0u; b < nb; b++) {
            const float *wb = wr + (size_t)b * 256u;
            float am = 0.0f;
            for (uint32_t j = 0u; j < 256u; j++) {
                float a = fabsf(wb[j]);
                if (a > am) am = a;
            }
            uint16_t dh = jtq_v9_f32_to_f16(am * (1.0f / 15.5f));
            float d = jtq_v9_f16_to_f32(dh);
            float inv = (d > 0.0f) ? (1.0f / d) : 0.0f;
            out[b].d[r] = dh;
            for (int sg16 = 0; sg16 < 16; sg16++) {
                const float *ws = wb + (uint32_t)sg16 * 16u;
                int sg0 = sg16 * 2, sg1 = sg0 + 1;
                for (int t = 0; t < 4; t++) {
                    uint32_t bit = r * 4u + (uint32_t)t;
                    uint8_t qv[4];
                    for (int e = 0; e < 4; e++) {
                        int q = (d > 0.0f) ? (int)lrintf(ws[t * 4 + e] * inv + 15.5f) : 15;
                        if (q < 0) q = 0;
                        if (q > 31) q = 31;
                        qv[e] = (uint8_t)q;
                    }
                    out[b].lo4[sg0][bit] = (uint8_t)((qv[0] & 15u) | ((qv[1] & 15u) << 4));
                    out[b].lo4[sg1][bit] = (uint8_t)((qv[2] & 15u) | ((qv[3] & 15u) << 4));
                    if (qv[0] & 16u) out[b].hi_ev[sg0] |= (1ULL << bit);
                    if (qv[1] & 16u) out[b].hi_od[sg0] |= (1ULL << bit);
                    if (qv[2] & 16u) out[b].hi_ev[sg1] |= (1ULL << bit);
                    if (qv[3] & 16u) out[b].hi_od[sg1] |= (1ULL << bit);
                }
            }
        }
    }
}

static inline void jtq_v9_encode_rg_6bf_portable(const float *w_rot, uint32_t rlim, uint32_t cols_pad, V9_6B_FAST *out) {
    uint32_t nb = cols_pad / 256u;
    memset(out, 0, (size_t)nb * sizeof(V9_6B_FAST));
    for (uint32_t r = 0u; r < rlim; r++) {
        const float *wr = w_rot + (size_t)r * cols_pad;
        for (uint32_t b = 0u; b < nb; b++) {
            const float *wb = wr + (size_t)b * 256u;
            float am = 0.0f;
            for (uint32_t j = 0u; j < 256u; j++) {
                float a = fabsf(wb[j]);
                if (a > am) am = a;
            }
            uint16_t dh = jtq_v9_f32_to_f16(am * (1.0f / 31.5f));
            float d = jtq_v9_f16_to_f32(dh);
            float inv = (d > 0.0f) ? (1.0f / d) : 0.0f;
            out[b].d[r] = dh;
            for (int sg16 = 0; sg16 < 16; sg16++) {
                const float *ws = wb + (uint32_t)sg16 * 16u;
                int sg0 = sg16 * 2, sg1 = sg0 + 1;
                for (int t = 0; t < 4; t++) {
                    uint32_t bit = r * 4u + (uint32_t)t;
                    uint8_t qv[4];
                    for (int e = 0; e < 4; e++) {
                        int q = (d > 0.0f) ? (int)lrintf(ws[t * 4 + e] * inv + 31.5f) : 31;
                        if (q < 0) q = 0;
                        if (q > 63) q = 63;
                        qv[e] = (uint8_t)q;
                    }
                    out[b].lo4[sg0][bit] = (uint8_t)((qv[0] & 15u) | ((qv[1] & 15u) << 4));
                    out[b].lo4[sg1][bit] = (uint8_t)((qv[2] & 15u) | ((qv[3] & 15u) << 4));
                    if (qv[0] & 16u) out[b].b4_ev[sg0] |= (1ULL << bit);
                    if (qv[1] & 16u) out[b].b4_od[sg0] |= (1ULL << bit);
                    if (qv[2] & 16u) out[b].b4_ev[sg1] |= (1ULL << bit);
                    if (qv[3] & 16u) out[b].b4_od[sg1] |= (1ULL << bit);
                    if (qv[0] & 32u) out[b].b5_ev[sg0] |= (1ULL << bit);
                    if (qv[1] & 32u) out[b].b5_od[sg0] |= (1ULL << bit);
                    if (qv[2] & 32u) out[b].b5_ev[sg1] |= (1ULL << bit);
                    if (qv[3] & 32u) out[b].b5_od[sg1] |= (1ULL << bit);
                }
            }
        }
    }
}

/* ==================== Portable Row-Group Decoders (Arbitrary Row Range [first_row, end_row)) ==================== */
static inline void jtq_v9_store_rg_range(float *out, uint32_t rg, uint32_t first_row, uint32_t end_row, const float acc[16]) {
    uint32_t r0 = rg * 16u;
    uint32_t l0 = (first_row > r0) ? (first_row - r0) : 0u;
    uint32_t l1 = (end_row - r0 < 16u) ? (end_row - r0) : 16u;
    for (uint32_t lr = l0; lr < l1; lr++) {
        out[(r0 + lr) - first_row] = acc[lr];
    }
}

static inline void jtq_v9_2d16_range_portable(const V9_2D16_V16 *W, const V9Act *act,
                                              uint32_t first_row, uint32_t end_row, uint32_t cols_pad, float *out) {
    uint32_t nb = cols_pad / 256u;
    uint32_t rg0 = first_row >> 4;
    uint32_t rg1 = (end_row + 15u) >> 4;
    for (uint32_t rg = rg0; rg < rg1; rg++) {
        uint32_t r0 = rg * 16u;
        uint32_t l0 = (first_row > r0) ? (first_row - r0) : 0u;
        uint32_t l1 = (end_row - r0 < 16u) ? (end_row - r0) : 16u;
        float acc[16] = {0};
        const V9_2D16_V16 *P = W + (size_t)rg * nb;
        for (uint32_t b = 0u; b < nb; b++) {
            const V9_2D16_V16 *p = &P[b];
            for (uint32_t r = l0; r < l1; r++) {
                float dw = jtq_v9_f16_to_f32(p->d[r]) * JTQ_V9_V16_INV;
                float sum = 0.0f;
                for (int q4 = 0; q4 < 4; q4++) {
                    int32_t dt = 0;
                    for (int s = 0; s < 4; s++) {
                        int sg = q4 * 4 + s;
                        uint32_t c16 = b * 16u + (uint32_t)sg;
                        const int8_t *x0 = (const int8_t *)&act->x4[c16 * 4u + 0u];
                        const int8_t *x1 = (const int8_t *)&act->x4[c16 * 4u + 1u];
                        const int8_t *x2 = (const int8_t *)&act->x4[c16 * 4u + 2u];
                        const int8_t *x3 = (const int8_t *)&act->x4[c16 * 4u + 3u];
                        for (int t = 0; t < 4; t++) {
                            uint8_t byte = p->nib[sg][r * 4u + (uint32_t)t];
                            int p0 = byte & 0x0F, p1 = byte >> 4;
                            dt += (int32_t)JTQ_V9_V16_EV_U8[p0] * x0[t]
                                + (int32_t)JTQ_V9_V16_OD_U8[p0] * x1[t]
                                + (int32_t)JTQ_V9_V16_EV_U8[p1] * x2[t]
                                + (int32_t)JTQ_V9_V16_OD_U8[p1] * x3[t];
                        }
                    }
                    uint32_t g64 = b * 4u + (uint32_t)q4;
                    sum += (float)(dt - 127 * act->bs64[g64]) * act->xd64[g64];
                }
                acc[r] += dw * sum;
            }
        }
        jtq_v9_store_rg_range(out, rg, first_row, end_row, acc);
    }
}

static inline void jtq_v9_2d32_range_portable(const V9_2D32_V16 *W, const V9Act *act,
                                              uint32_t first_row, uint32_t end_row, uint32_t cols_pad, float *out) {
    uint32_t nb = cols_pad / 256u;
    uint32_t rg0 = first_row >> 4;
    uint32_t rg1 = (end_row + 15u) >> 4;
    for (uint32_t rg = rg0; rg < rg1; rg++) {
        uint32_t r0 = rg * 16u;
        uint32_t l0 = (first_row > r0) ? (first_row - r0) : 0u;
        uint32_t l1 = (end_row - r0 < 16u) ? (end_row - r0) : 16u;
        float acc[16] = {0};
        const V9_2D32_V16 *P = W + (size_t)rg * nb;
        for (uint32_t b = 0u; b < nb; b++) {
            const V9_2D32_V16 *p = &P[b];
            for (uint32_t r = l0; r < l1; r++) {
                float dw = jtq_v9_f16_to_f32(p->d[r]) * JTQ_V9_V32_INV;
                float sum = 0.0f;
                for (int q4 = 0; q4 < 4; q4++) {
                    int32_t dt = 0;
                    for (int s = 0; s < 4; s++) {
                        int sg = q4 * 4 + s;
                        uint32_t c16 = b * 16u + (uint32_t)sg;
                        const int8_t *x0 = (const int8_t *)&act->x4[c16 * 4u + 0u];
                        const int8_t *x1 = (const int8_t *)&act->x4[c16 * 4u + 1u];
                        const int8_t *x2 = (const int8_t *)&act->x4[c16 * 4u + 2u];
                        const int8_t *x3 = (const int8_t *)&act->x4[c16 * 4u + 3u];
                        for (int t = 0; t < 4; t++) {
                            uint32_t bit = r * 4u + (uint32_t)t;
                            uint8_t byte = p->lo4[sg][bit];
                            int p0 = byte & 0x0F, p1 = byte >> 4;
                            int u0 = (int)JTQ_V9_V32_EV_U8[p0], u1 = (int)JTQ_V9_V32_OD_U8[p0];
                            int u2 = (int)JTQ_V9_V32_EV_U8[p1], u3 = (int)JTQ_V9_V32_OD_U8[p1];
                            if ((p->hi_ev[sg] >> bit) & 1ULL) { u0 = 254 - u0; u1 = 254 - u1; }
                            if ((p->hi_od[sg] >> bit) & 1ULL) { u2 = 254 - u2; u3 = 254 - u3; }
                            dt += u0 * x0[t] + u1 * x1[t] + u2 * x2[t] + u3 * x3[t];
                        }
                    }
                    uint32_t g64 = b * 4u + (uint32_t)q4;
                    sum += (float)(dt - 127 * act->bs64[g64]) * act->xd64[g64];
                }
                acc[r] += dw * sum;
            }
        }
        jtq_v9_store_rg_range(out, rg, first_row, end_row, acc);
    }
}

static inline void jtq_v9_4b64_range_portable(const V9_4B_B64 *W, const V9Act32 *act,
                                              uint32_t first_row, uint32_t end_row, uint32_t cols_pad, float *out) {
    uint32_t nb = cols_pad / 256u;
    uint32_t rg0 = first_row >> 4;
    uint32_t rg1 = (end_row + 15u) >> 4;
    for (uint32_t rg = rg0; rg < rg1; rg++) {
        uint32_t r0 = rg * 16u;
        uint32_t l0 = (first_row > r0) ? (first_row - r0) : 0u;
        uint32_t l1 = (end_row - r0 < 16u) ? (end_row - r0) : 16u;
        float acc[16] = {0};
        const V9_4B_B64 *P = W + (size_t)rg * nb;
        for (uint32_t b = 0u; b < nb; b++) {
            const V9_4B_B64 *p = &P[b];
            for (uint32_t r = l0; r < l1; r++) {
                float rsum = 0.0f;
                for (int g = 0; g < 4; g++) {
                    float dw = jtq_v9_f16_to_f32(p->d[g][r]) * 0.5f;
                    float gsum = 0.0f;
                    for (int s = 0; s < 2; s++) {
                        int32_t dt = 0;
                        uint32_t g32 = b * 8u + (uint32_t)(g * 2 + s);
                        for (int h = 0; h < 2; h++) {
                            int ch = g * 4 + s * 2 + h;
                            uint32_t c16 = b * 16u + (uint32_t)ch;
                            int sg0 = ch * 2, sg1 = sg0 + 1;
                            const int8_t *x0 = (const int8_t *)&act->x4[c16 * 4u + 0u];
                            const int8_t *x1 = (const int8_t *)&act->x4[c16 * 4u + 1u];
                            const int8_t *x2 = (const int8_t *)&act->x4[c16 * 4u + 2u];
                            const int8_t *x3 = (const int8_t *)&act->x4[c16 * 4u + 3u];
                            for (int t = 0; t < 4; t++) {
                                uint8_t b0 = p->qs[sg0][r * 4u + (uint32_t)t];
                                uint8_t b1 = p->qs[sg1][r * 4u + (uint32_t)t];
                                dt += (int32_t)(b0 & 15u) * x0[t] + (int32_t)(b0 >> 4) * x1[t]
                                    + (int32_t)(b1 & 15u) * x2[t] + (int32_t)(b1 >> 4) * x3[t];
                            }
                        }
                        gsum += (float)(2 * dt - 15 * act->bs32[g32]) * act->xd32[g32];
                    }
                    rsum += dw * gsum;
                }
                acc[r] += rsum;
            }
        }
        jtq_v9_store_rg_range(out, rg, first_row, end_row, acc);
    }
}

static inline void jtq_v9_5b32_range_portable(const V9_5B_V16 *W, const V9Act32 *act,
                                              uint32_t first_row, uint32_t end_row, uint32_t cols_pad, float *out) {
    uint32_t nb = cols_pad / 256u;
    uint32_t rg0 = first_row >> 4;
    uint32_t rg1 = (end_row + 15u) >> 4;
    for (uint32_t rg = rg0; rg < rg1; rg++) {
        uint32_t r0 = rg * 16u;
        uint32_t l0 = (first_row > r0) ? (first_row - r0) : 0u;
        uint32_t l1 = (end_row - r0 < 16u) ? (end_row - r0) : 16u;
        float acc[16] = {0};
        const V9_5B_V16 *P = W + (size_t)rg * nb;
        for (uint32_t b = 0u; b < nb; b++) {
            const V9_5B_V16 *p = &P[b];
            for (uint32_t r = l0; r < l1; r++) {
                float dw = jtq_v9_f16_to_f32(p->d[r]) * 0.5f;
                float sum = 0.0f;
                for (uint32_t g32 = 0u; g32 < 8u; g32++) {
                    int32_t dt = 0;
                    for (int s = 0; s < 2; s++) {
                        uint32_t c16 = b * 16u + g32 * 2u + (uint32_t)s;
                        int sg0 = (int)(g32 * 2u + (uint32_t)s) * 2, sg1 = sg0 + 1;
                        const int8_t *x0 = (const int8_t *)&act->x4[c16 * 4u + 0u];
                        const int8_t *x1 = (const int8_t *)&act->x4[c16 * 4u + 1u];
                        const int8_t *x2 = (const int8_t *)&act->x4[c16 * 4u + 2u];
                        const int8_t *x3 = (const int8_t *)&act->x4[c16 * 4u + 3u];
                        for (int t = 0; t < 4; t++) {
                            uint32_t bit = r * 4u + (uint32_t)t;
                            uint8_t b0 = p->lo4[sg0][bit], b1 = p->lo4[sg1][bit];
                            int q0 = (b0 & 15) | (int)(((p->hi_ev[sg0] >> bit) & 1ULL) << 4);
                            int q1 = (b0 >> 4) | (int)(((p->hi_od[sg0] >> bit) & 1ULL) << 4);
                            int q2 = (b1 & 15) | (int)(((p->hi_ev[sg1] >> bit) & 1ULL) << 4);
                            int q3 = (b1 >> 4) | (int)(((p->hi_od[sg1] >> bit) & 1ULL) << 4);
                            dt += q0 * x0[t] + q1 * x1[t] + q2 * x2[t] + q3 * x3[t];
                        }
                    }
                    uint32_t ig = b * 8u + g32;
                    sum += (float)(2 * dt - 31 * act->bs32[ig]) * act->xd32[ig];
                }
                acc[r] += dw * sum;
            }
        }
        jtq_v9_store_rg_range(out, rg, first_row, end_row, acc);
    }
}

static inline void jtq_v9_6bf_range_portable(const V9_6B_FAST *W, const V9Act32 *act,
                                             uint32_t first_row, uint32_t end_row, uint32_t cols_pad, float *out) {
    uint32_t nb = cols_pad / 256u;
    uint32_t rg0 = first_row >> 4;
    uint32_t rg1 = (end_row + 15u) >> 4;
    for (uint32_t rg = rg0; rg < rg1; rg++) {
        uint32_t r0 = rg * 16u;
        uint32_t l0 = (first_row > r0) ? (first_row - r0) : 0u;
        uint32_t l1 = (end_row - r0 < 16u) ? (end_row - r0) : 16u;
        float acc[16] = {0};
        const V9_6B_FAST *P = W + (size_t)rg * nb;
        for (uint32_t b = 0u; b < nb; b++) {
            const V9_6B_FAST *p = &P[b];
            for (uint32_t r = l0; r < l1; r++) {
                float dw = jtq_v9_f16_to_f32(p->d[r]) * 0.5f;
                float sum = 0.0f;
                for (uint32_t g32 = 0u; g32 < 8u; g32++) {
                    int32_t dt = 0;
                    for (int s = 0; s < 2; s++) {
                        uint32_t c16 = b * 16u + g32 * 2u + (uint32_t)s;
                        int sg0 = (int)(g32 * 2u + (uint32_t)s) * 2, sg1 = sg0 + 1;
                        const int8_t *x0 = (const int8_t *)&act->x4[c16 * 4u + 0u];
                        const int8_t *x1 = (const int8_t *)&act->x4[c16 * 4u + 1u];
                        const int8_t *x2 = (const int8_t *)&act->x4[c16 * 4u + 2u];
                        const int8_t *x3 = (const int8_t *)&act->x4[c16 * 4u + 3u];
                        for (int t = 0; t < 4; t++) {
                            uint32_t bit = r * 4u + (uint32_t)t;
                            uint8_t b0 = p->lo4[sg0][bit], b1 = p->lo4[sg1][bit];
                            int q0 = (b0 & 15) | (int)(((p->b4_ev[sg0] >> bit) & 1ULL) << 4) | (int)(((p->b5_ev[sg0] >> bit) & 1ULL) << 5);
                            int q1 = (b0 >> 4) | (int)(((p->b4_od[sg0] >> bit) & 1ULL) << 4) | (int)(((p->b5_od[sg0] >> bit) & 1ULL) << 5);
                            int q2 = (b1 & 15) | (int)(((p->b4_ev[sg1] >> bit) & 1ULL) << 4) | (int)(((p->b5_ev[sg1] >> bit) & 1ULL) << 5);
                            int q3 = (b1 >> 4) | (int)(((p->b4_od[sg1] >> bit) & 1ULL) << 4) | (int)(((p->b5_od[sg1] >> bit) & 1ULL) << 5);
                            dt += q0 * x0[t] + q1 * x1[t] + q2 * x2[t] + q3 * x3[t];
                        }
                    }
                    uint32_t ig = b * 8u + g32;
                    sum += (float)(2 * dt - 63 * act->bs32[ig]) * act->xd32[ig];
                }
                acc[r] += dw * sum;
            }
        }
        jtq_v9_store_rg_range(out, rg, first_row, end_row, acc);
    }
}

/* ==================== Dequantizers (for SQNR inspection & selftest) ==================== */
static inline void jtq_v9_dequant_row_2d16(const V9_2D16_V16 *rg_blk, uint32_t lr, uint32_t cols_pad, float *out_rot) {
    uint32_t nb = cols_pad / 256u;
    for (uint32_t b = 0u; b < nb; b++) {
        const V9_2D16_V16 *p = &rg_blk[b];
        float dw = jtq_v9_f16_to_f32(p->d[lr]) * JTQ_V9_V16_INV;
        for (int sg = 0; sg < 16; sg++) {
            uint32_t c0 = b * 256u + (uint32_t)sg * 16u;
            for (int t = 0; t < 4; t++) {
                uint8_t byte = p->nib[sg][lr * 4u + (uint32_t)t];
                int p0 = byte & 0x0F, p1 = byte >> 4;
                out_rot[c0 + t * 4 + 0] = (float)JTQ_V9_V16_Q8[p0][0] * dw;
                out_rot[c0 + t * 4 + 1] = (float)JTQ_V9_V16_Q8[p0][1] * dw;
                out_rot[c0 + t * 4 + 2] = (float)JTQ_V9_V16_Q8[p1][0] * dw;
                out_rot[c0 + t * 4 + 3] = (float)JTQ_V9_V16_Q8[p1][1] * dw;
            }
        }
    }
}

static inline void jtq_v9_dequant_row_2d32(const V9_2D32_V16 *rg_blk, uint32_t lr, uint32_t cols_pad, float *out_rot) {
    uint32_t nb = cols_pad / 256u;
    for (uint32_t b = 0u; b < nb; b++) {
        const V9_2D32_V16 *p = &rg_blk[b];
        float dw = jtq_v9_f16_to_f32(p->d[lr]) * JTQ_V9_V32_INV;
        for (int sg = 0; sg < 16; sg++) {
            uint32_t c0 = b * 256u + (uint32_t)sg * 16u;
            for (int t = 0; t < 4; t++) {
                uint32_t bit = lr * 4u + (uint32_t)t;
                uint8_t byte = p->lo4[sg][bit];
                int p0 = (byte & 0x0F) | (((p->hi_ev[sg] >> bit) & 1ULL) ? 16 : 0);
                int p1 = (byte >> 4)   | (((p->hi_od[sg] >> bit) & 1ULL) ? 16 : 0);
                out_rot[c0 + t * 4 + 0] = (float)JTQ_V9_V32_Q8[p0][0] * dw;
                out_rot[c0 + t * 4 + 1] = (float)JTQ_V9_V32_Q8[p0][1] * dw;
                out_rot[c0 + t * 4 + 2] = (float)JTQ_V9_V32_Q8[p1][0] * dw;
                out_rot[c0 + t * 4 + 3] = (float)JTQ_V9_V32_Q8[p1][1] * dw;
            }
        }
    }
}

static inline void jtq_v9_dequant_row_4b64(const V9_4B_B64 *rg_blk, uint32_t lr, uint32_t cols_pad, float *out_rot) {
    uint32_t nb = cols_pad / 256u;
    for (uint32_t b = 0u; b < nb; b++) {
        const V9_4B_B64 *p = &rg_blk[b];
        for (int g = 0; g < 4; g++) {
            float d = jtq_v9_f16_to_f32(p->d[g][lr]);
            for (int s = 0; s < 4; s++) {
                uint32_t c0 = b * 256u + (uint32_t)(g * 4 + s) * 16u;
                int sg0 = (g * 4 + s) * 2, sg1 = sg0 + 1;
                for (int t = 0; t < 4; t++) {
                    uint8_t b0 = p->qs[sg0][lr * 4u + (uint32_t)t];
                    uint8_t b1 = p->qs[sg1][lr * 4u + (uint32_t)t];
                    out_rot[c0 + t * 4 + 0] = ((float)(b0 & 15u) - 7.5f) * d;
                    out_rot[c0 + t * 4 + 1] = ((float)(b0 >> 4)  - 7.5f) * d;
                    out_rot[c0 + t * 4 + 2] = ((float)(b1 & 15u) - 7.5f) * d;
                    out_rot[c0 + t * 4 + 3] = ((float)(b1 >> 4)  - 7.5f) * d;
                }
            }
        }
    }
}

static inline void jtq_v9_dequant_row_5b32(const V9_5B_V16 *rg_blk, uint32_t lr, uint32_t cols_pad, float *out_rot) {
    uint32_t nb = cols_pad / 256u;
    for (uint32_t b = 0u; b < nb; b++) {
        const V9_5B_V16 *p = &rg_blk[b];
        float d = jtq_v9_f16_to_f32(p->d[lr]);
        for (int sg16 = 0; sg16 < 16; sg16++) {
            uint32_t c0 = b * 256u + (uint32_t)sg16 * 16u;
            int sg0 = sg16 * 2, sg1 = sg0 + 1;
            for (int t = 0; t < 4; t++) {
                uint32_t bit = lr * 4u + (uint32_t)t;
                uint8_t b0 = p->lo4[sg0][bit], b1 = p->lo4[sg1][bit];
                int q0 = (b0 & 15) | (int)(((p->hi_ev[sg0] >> bit) & 1ULL) << 4);
                int q1 = (b0 >> 4) | (int)(((p->hi_od[sg0] >> bit) & 1ULL) << 4);
                int q2 = (b1 & 15) | (int)(((p->hi_ev[sg1] >> bit) & 1ULL) << 4);
                int q3 = (b1 >> 4) | (int)(((p->hi_od[sg1] >> bit) & 1ULL) << 4);
                out_rot[c0 + t * 4 + 0] = ((float)q0 - 15.5f) * d;
                out_rot[c0 + t * 4 + 1] = ((float)q1 - 15.5f) * d;
                out_rot[c0 + t * 4 + 2] = ((float)q2 - 15.5f) * d;
                out_rot[c0 + t * 4 + 3] = ((float)q3 - 15.5f) * d;
            }
        }
    }
}

static inline void jtq_v9_dequant_row_6bf(const V9_6B_FAST *rg_blk, uint32_t lr, uint32_t cols_pad, float *out_rot) {
    uint32_t nb = cols_pad / 256u;
    for (uint32_t b = 0u; b < nb; b++) {
        const V9_6B_FAST *p = &rg_blk[b];
        float d = jtq_v9_f16_to_f32(p->d[lr]);
        for (int sg16 = 0; sg16 < 16; sg16++) {
            uint32_t c0 = b * 256u + (uint32_t)sg16 * 16u;
            int sg0 = sg16 * 2, sg1 = sg0 + 1;
            for (int t = 0; t < 4; t++) {
                uint32_t bit = lr * 4u + (uint32_t)t;
                uint8_t b0 = p->lo4[sg0][bit], b1 = p->lo4[sg1][bit];
                int q0 = (b0 & 15) | (int)(((p->b4_ev[sg0] >> bit) & 1ULL) << 4) | (int)(((p->b5_ev[sg0] >> bit) & 1ULL) << 5);
                int q1 = (b0 >> 4) | (int)(((p->b4_od[sg0] >> bit) & 1ULL) << 4) | (int)(((p->b5_od[sg0] >> bit) & 1ULL) << 5);
                int q2 = (b1 & 15) | (int)(((p->b4_ev[sg1] >> bit) & 1ULL) << 4) | (int)(((p->b5_ev[sg1] >> bit) & 1ULL) << 5);
                int q3 = (b1 >> 4) | (int)(((p->b4_od[sg1] >> bit) & 1ULL) << 4) | (int)(((p->b5_od[sg1] >> bit) & 1ULL) << 5);
                out_rot[c0 + t * 4 + 0] = ((float)q0 - 31.5f) * d;
                out_rot[c0 + t * 4 + 1] = ((float)q1 - 31.5f) * d;
                out_rot[c0 + t * 4 + 2] = ((float)q2 - 31.5f) * d;
                out_rot[c0 + t * 4 + 3] = ((float)q3 - 31.5f) * d;
            }
        }
    }
}

#ifdef __cplusplus
}
#endif

#endif /* JQUANT_V9_H */
