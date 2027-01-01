/*
 * jquant_v11.h — JTQ v11 Unified R16C4 (16-Row x 4-Col Cache-Aligned Tiles) + XorRHT-1.5p
 * ==========================================================================================
 * Combines v9's 16-row parallel dpbusd/VNNI throughput with v10's cache-contiguous SDOT/NEON/AVX2
 * memory access and division-free XorRHT-1.5p orthogonal rotation:
 *   - ZERO inner-loop horizontal reduction across AVX-512 VNNI (16 rows/load), AVX2 (8 rows/load),
 *     and ARM64 SDOT.4S / NEON (4 rows/load).
 *   - ZERO strided 1/16th cache-line reads on ARM64/AVX2 (every load is 100% utilized sequential).
 *   - Shared 2Q / 2D16 / 2D32 / 3B64 / 4B64 / 5B32 / 6BF bit-plane & R16C4 nibble layouts.
 *
 * Clean under -Wall -Wextra -Wshadow -Werror on C99/C11/GNU99 and x86_64/ARM64/RISC-V.
 */
#ifndef JQUANT_V11_H
#define JQUANT_V11_H

#include "jquant_v10.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Non-overlapping bits in JTQ2TensorHdr.flags (29..31).
 * V11/V12 reuse bits 22..28 alongside bit 29 (JTQ2_FLAG_V11_R16C4), so dispatch MUST check
 * JTQ2_FLAG_V11_R16C4 (or JTQ2_FLAG_V12_3B64) BEFORE JTQ2_FLAG_V10_ANY. */
#define JTQ2_FLAG_V11_R16C4 (1u << 29) /* Unified R16C4 16-row x 4-col packed SIMD tiles */
#define JTQ2_FLAG_V12_CD    (1u << 30) /* V12 coordinate-descent MSE scale clipping */
#define JTQ2_FLAG_V12_3B64  (1u << 31) /* V12 3.2500 bpw symmetric 3-bit g64 on R16C4 */
#define JTQ2_FLAG_V11_ANY   (JTQ2_FLAG_V11_R16C4 | JTQ2_FLAG_V12_3B64)

/* ==================== V11/V12 R16C4 Block Layouts (16 rows x 256 cols = 4096 weights) ==================== */
typedef struct {
    uint32_t qs[4][4][16]; /* [g64=0..3][cg=0..3][r=0..15]: bit (k*8 + t*2) = 2b index */
    uint16_t d[4][16];     /* 1 FP16 scale per 64 cols per row */
} V11_2Q_T; /* 1152 B / 4096 = 2.2500 bpw */

typedef struct {
    uint32_t lo4[16][16];  /* [cg=0..15][r=0..15]: bit (m*8 + h*4) = 4b pair code (0..15) */
    uint16_t d[16];        /* 1 FP16 scale per 256 cols per row */
} V11_2D16_T; /* 1056 B / 4096 = 2.0625 bpw */

typedef struct {
    uint32_t lo4[16][16];  /* [cg=0..15][r=0..15]: bit (m*8 + h*4) = 4b base pair code (0..15) */
    uint8_t  sg[16][16];   /* [cg=0..15][r=0..15]: bits 0..3 = sign(h=0,m=0..3); bits 4..7 = sign(h=1,m=0..3) */
    uint16_t d[16];        /* 1 FP16 scale per 256 cols per row */
} V11_2D32_T; /* 1312 B / 4096 = 2.5625 bpw */

typedef struct {
    uint32_t lo2[4][4][16]; /* [g64][cg][r]: bits 0..1 of (w+4) packed at bit (k*8 + t*2) */
    uint32_t hi1[4][2][16]; /* [g64][hh=0..1][r]: bit 2 of (w+4) for 8 quads at bit (k*8 + q) */
    uint16_t d[4][16];      /* 1 FP16 scale per 64 cols per row */
} V12_3B64_T; /* 1664 B / 4096 = 3.2500 bpw */

typedef struct {
    uint32_t qs[4][8][16]; /* [g64=0..3][p=0..7][r=0..15]: bit (k*8 + h*4) = (w+8) in 0..15 */
    uint16_t d[4][16];     /* 1 FP16 scale per 64 cols per row */
} V11_4B64_T; /* 2176 B / 4096 = 4.2500 bpw */

typedef struct {
    uint32_t lo4[4][8][16]; /* [g64][p][r]: bits 0..3 of (w+16) in 0..31 */
    uint32_t hi1[4][2][16]; /* [g64][hh=0..1][r]: bit 4 of (w+16) for 8 quads at bit (k*8 + q) */
    uint16_t d[16];         /* 1 FP16 scale per 256 cols per row */
} V11_5B32_T; /* 2592 B / 4096 = 5.0625 bpw */

typedef struct {
    uint32_t lo4[4][8][16]; /* [g64][p][r]: bits 0..3 of (w+32) in 0..63 */
    uint32_t hi2[4][4][16]; /* [g64][cg][r]: bits 4..5 of (w+32) packed at bit (k*8 + t*2) */
    uint16_t d[16];         /* 1 FP16 scale per 256 cols per row */
} V11_6BF_T; /* 3104 B / 4096 = 6.0625 bpw */

/* Prepared activation for R16C4:
 * - Linear formats read xq4[cols_pad/4] (contiguous 4x int8 packed into int32).
 * - 2D formats read x2d[cols_pad/16 * 4] = 4 int32 words per cg=0..15 per tile:
 *     word 0: x_e0 = [p=0.ev, p=2.ev, p=4.ev, p=6.ev]
 *     word 1: x_o0 = [p=0.od, p=2.od, p=4.od, p=6.od]
 *     word 2: x_e1 = [p=1.ev, p=3.ev, p=5.ev, p=7.ev]
 *     word 3: x_o1 = [p=1.od, p=3.od, p=5.od, p=7.od] */
typedef struct {
    int32_t *xq4;   /* [cols_pad / 4] packed contiguous int8x4 */
    int32_t *x2d;   /* [cols_pad / 4] packed [x_e0, x_o0, x_e1, x_o1] per 16 cols */
    float   *xd64;  /* [cols_pad / 64] FP32 scale per 64 cols */
    int32_t *bs64;  /* [cols_pad / 64] sum(int8_t x) per 64 cols (for VNNI unsigned bias correction) */
} V11Act;

static inline size_t jtq_v11_tile_bytes(uint32_t flags) {
    if (flags & JTQ2_FLAG_V12_3B64) return sizeof(V12_3B64_T);
    if (flags & JTQ2_FLAG_V10_2Q)   return sizeof(V11_2Q_T);
    if (flags & JTQ2_FLAG_V10_2D16) return sizeof(V11_2D16_T);
    if (flags & JTQ2_FLAG_V10_2D32) return sizeof(V11_2D32_T);
    if (flags & JTQ2_FLAG_V10_4B64) return sizeof(V11_4B64_T);
    if (flags & JTQ2_FLAG_V10_5B32) return sizeof(V11_5B32_T);
    if (flags & JTQ2_FLAG_V10_6BF)  return sizeof(V11_6BF_T);
    return 0u;
}

static inline size_t jtq_v11_blob_bytes(uint32_t rows, uint32_t cols_pad, uint32_t flags) {
    size_t n_rg = ((size_t)rows + 15u) / 16u;
    size_t n_tpg = (size_t)cols_pad / 256u;
    return n_rg * n_tpg * jtq_v11_tile_bytes(flags);
}

/* ==================== R16C4 Portable Act Prep ==================== */
static inline void jtq_v11_prepare_act_from_rot(const float *xr, uint32_t cols_pad, uint32_t flags, V11Act *act) {
    uint32_t nb64 = cols_pad / 64u;
    int need_2d = (flags & (JTQ2_FLAG_V10_2D16 | JTQ2_FLAG_V10_2D32)) != 0u;
    for (uint32_t g = 0u; g < nb64; g++) {
        const float *xp = xr + (size_t)g * 64u;
        float amax = 0.0f;
        for (int k = 0; k < 64; k++) {
            float a = fabsf(xp[k]);
            if (a > amax) amax = a;
        }
        float xd = amax / 127.0f;
        float id = (xd > 1e-30f) ? (127.0f / amax) : 0.0f;
        act->xd64[g] = xd;
        int8_t tmp[64];
        int32_t s = 0;
        for (int k = 0; k < 64; k++) {
            int iv = (int)lrintf(xp[k] * id);
            if (iv > 127) iv = 127;
            if (iv < -127) iv = -127;
            tmp[k] = (int8_t)iv;
            s += iv;
        }
        act->bs64[g] = s;
        if (!need_2d) {
            for (int q = 0; q < 16; q++) {
                uint32_t w = ((uint32_t)(uint8_t)tmp[q * 4 + 0]) |
                             (((uint32_t)(uint8_t)tmp[q * 4 + 1]) << 8) |
                             (((uint32_t)(uint8_t)tmp[q * 4 + 2]) << 16) |
                             (((uint32_t)(uint8_t)tmp[q * 4 + 3]) << 24);
                act->xq4[(size_t)g * 16u + (size_t)q] = (int32_t)w;
            }
        } else {
            for (int cg = 0; cg < 4; cg++) {
                const int8_t *p = tmp + cg * 16;
                uint32_t e0 = ((uint32_t)(uint8_t)p[0]) | (((uint32_t)(uint8_t)p[4]) << 8) |
                              (((uint32_t)(uint8_t)p[8]) << 16) | (((uint32_t)(uint8_t)p[12]) << 24);
                uint32_t o0 = ((uint32_t)(uint8_t)p[1]) | (((uint32_t)(uint8_t)p[5]) << 8) |
                              (((uint32_t)(uint8_t)p[9]) << 16) | (((uint32_t)(uint8_t)p[13]) << 24);
                uint32_t e1 = ((uint32_t)(uint8_t)p[2]) | (((uint32_t)(uint8_t)p[6]) << 8) |
                              (((uint32_t)(uint8_t)p[10]) << 16) | (((uint32_t)(uint8_t)p[14]) << 24);
                uint32_t o1 = ((uint32_t)(uint8_t)p[3]) | (((uint32_t)(uint8_t)p[7]) << 8) |
                              (((uint32_t)(uint8_t)p[11]) << 16) | (((uint32_t)(uint8_t)p[15]) << 24);
                size_t dst = ((size_t)g * 4u + (size_t)cg) * 4u;
                act->x2d[dst + 0u] = (int32_t)e0;
                act->x2d[dst + 1u] = (int32_t)o0;
                act->x2d[dst + 2u] = (int32_t)e1;
                act->x2d[dst + 3u] = (int32_t)o1;
            }
        }
    }
}

/* ==================== R16C4 Portable Tile Encoders (16 rows x 256 cols) ==================== */
static inline void jtq_v11_encode_2q_tile(const float *wr[16], uint32_t tile_idx, V11_2Q_T *t) {
    memset(t, 0, sizeof(*t));
    for (int r = 0; r < 16; r++) {
        if (!wr[r]) continue;
        const float *w = wr[r] + (size_t)tile_idx * 256u;
        for (int g64 = 0; g64 < 4; g64++) {
            const float *wg = w + g64 * 64;
            double ss = 0.0;
            for (int k = 0; k < 64; k++) ss += (double)wg[k] * (double)wg[k];
            float rms = (float)sqrt(ss / 64.0);
            float scale = rms * 1.01f;
            if (scale < 1e-12f) scale = 1e-12f;
            uint16_t dh = jtq_v10_f32_to_f16(scale);
            float d = jtq_v10_f16_to_f32(dh);
            float inv_d = (d > 1e-30f) ? (1.0f / d) : 0.0f;
            t->d[g64][r] = dh;
            for (int cg = 0; cg < 4; cg++) {
                uint32_t pack = 0u;
                for (int q = 0; q < 4; q++) {
                    for (int k = 0; k < 4; k++) {
                        float v = wg[cg * 16 + q * 4 + k] * inv_d;
                        uint32_t idx = (v < -0.981f) ? 0u : (v < 0.0f ? 1u : (v < 0.981f ? 2u : 3u));
                        pack |= (idx << (k * 8 + q * 2));
                    }
                }
                t->qs[g64][cg][r] = pack;
            }
        }
    }
}

static inline void jtq_v11_encode_2d16_tile(const float *wr[16], uint32_t tile_idx, V11_2D16_T *t) {
    memset(t, 0, sizeof(*t));
    for (int r = 0; r < 16; r++) {
        if (!wr[r]) continue;
        const float *w = wr[r] + (size_t)tile_idx * 256u;
        float amax = 0.0f;
        for (int k = 0; k < 256; k++) {
            float a = fabsf(w[k]);
            if (a > amax) amax = a;
        }
        float d_norm = (amax > 1e-12f) ? (amax / 1.90f) : 1e-12f;
        uint16_t dh = jtq_v10_f32_to_f16(d_norm);
        float d = jtq_v10_f16_to_f32(dh);
        float inv_d = (d > 1e-30f) ? (1.0f / d) : 0.0f;
        t->d[r] = dh;
        for (int cg = 0; cg < 16; cg++) {
            uint32_t pack = 0u;
            for (int m = 0; m < 4; m++) {
                for (int h = 0; h < 2; h++) {
                    int c = cg * 16 + (m * 2 + h) * 2;
                    float w0 = w[c] * inv_d, w1 = w[c + 1] * inv_d;
                    uint32_t best = 0u;
                    float bd = 1e30f;
                    for (uint32_t ci = 0u; ci < 16u; ci++) {
                        float d0 = w0 - (float)JTQ_V10_V16_EV_S8[ci] * JTQ_V10_V16_INV;
                        float d1 = w1 - (float)JTQ_V10_V16_OD_S8[ci] * JTQ_V10_V16_INV;
                        float dist = d0 * d0 + d1 * d1;
                        if (dist < bd) { bd = dist; best = ci; }
                    }
                    pack |= (best << (m * 8 + h * 4));
                }
            }
            t->lo4[cg][r] = pack;
        }
    }
}

static inline void jtq_v11_encode_2d32_tile(const float *wr[16], uint32_t tile_idx, V11_2D32_T *t) {
    memset(t, 0, sizeof(*t));
    for (int r = 0; r < 16; r++) {
        if (!wr[r]) continue;
        const float *w = wr[r] + (size_t)tile_idx * 256u;
        float amax = 0.0f;
        for (int k = 0; k < 256; k++) {
            float a = fabsf(w[k]);
            if (a > amax) amax = a;
        }
        float d_norm = (amax > 1e-12f) ? (amax / 2.25f) : 1e-12f;
        uint16_t dh = jtq_v10_f32_to_f16(d_norm);
        float d = jtq_v10_f16_to_f32(dh);
        float inv_d = (d > 1e-30f) ? (1.0f / d) : 0.0f;
        t->d[r] = dh;
        for (int cg = 0; cg < 16; cg++) {
            uint32_t pack = 0u;
            uint8_t sbyte = 0u;
            for (int m = 0; m < 4; m++) {
                for (int h = 0; h < 2; h++) {
                    int c = cg * 16 + (m * 2 + h) * 2;
                    float w0 = w[c] * inv_d, w1 = w[c + 1] * inv_d;
                    uint32_t best = 0u;
                    float bd = 1e30f;
                    for (uint32_t ci = 0u; ci < 32u; ci++) {
                        uint32_t b = ci & 15u;
                        float s = (ci >= 16u) ? -JTQ_V10_V32_INV : JTQ_V10_V32_INV;
                        float d0 = w0 - (float)JTQ_V10_V32_EV_S8[b] * s;
                        float d1 = w1 - (float)JTQ_V10_V32_OD_S8[b] * s;
                        float dist = d0 * d0 + d1 * d1;
                        if (dist < bd) { bd = dist; best = ci; }
                    }
                    pack |= ((best & 15u) << (m * 8 + h * 4));
                    if (best >= 16u) sbyte |= (uint8_t)(1u << (h * 4 + m));
                }
            }
            t->lo4[cg][r] = pack;
            t->sg[cg][r] = sbyte;
        }
    }
}

static inline void jtq_v11_encode_4b64_tile(const float *wr[16], uint32_t tile_idx, V11_4B64_T *t) {
    memset(t, 0, sizeof(*t));
    for (int r = 0; r < 16; r++) {
        if (!wr[r]) continue;
        const float *w = wr[r] + (size_t)tile_idx * 256u;
        for (int g64 = 0; g64 < 4; g64++) {
            const float *wg = w + g64 * 64;
            float amax = 0.0f;
            for (int k = 0; k < 64; k++) {
                float a = fabsf(wg[k]);
                if (a > amax) amax = a;
            }
            float d_est = (amax > 1e-12f) ? (amax / 7.5f) : 1e-12f;
            uint16_t dh = jtq_v10_f32_to_f16(d_est);
            float d = jtq_v10_f16_to_f32(dh);
            float inv_d = (d > 1e-30f) ? (1.0f / d) : 0.0f;
            t->d[g64][r] = dh;
            for (int p = 0; p < 8; p++) {
                uint32_t pack = 0u;
                for (int h = 0; h < 2; h++) {
                    for (int k = 0; k < 4; k++) {
                        int q = (int)lrintf(wg[p * 8 + h * 4 + k] * inv_d);
                        if (q < -8) q = -8;
                        if (q > 7) q = 7;
                        uint32_t u = (uint32_t)(q + 8);
                        pack |= (u << (k * 8 + h * 4));
                    }
                }
                t->qs[g64][p][r] = pack;
            }
        }
    }
}

static inline void jtq_v11_encode_5b32_tile(const float *wr[16], uint32_t tile_idx, V11_5B32_T *t) {
    memset(t, 0, sizeof(*t));
    for (int r = 0; r < 16; r++) {
        if (!wr[r]) continue;
        const float *w = wr[r] + (size_t)tile_idx * 256u;
        float amax = 0.0f;
        for (int k = 0; k < 256; k++) {
            float a = fabsf(w[k]);
            if (a > amax) amax = a;
        }
        float d_est = (amax > 1e-12f) ? (amax / 15.5f) : 1e-12f;
        uint16_t dh = jtq_v10_f32_to_f16(d_est);
        float d = jtq_v10_f16_to_f32(dh);
        float inv_d = (d > 1e-30f) ? (1.0f / d) : 0.0f;
        t->d[r] = dh;
        for (int g64 = 0; g64 < 4; g64++) {
            const float *wg = w + g64 * 64;
            for (int hh = 0; hh < 2; hh++) {
                uint32_t hpack = 0u;
                for (int q = 0; q < 8; q++) {
                    for (int k = 0; k < 4; k++) {
                        int iv = (int)lrintf(wg[hh * 32 + q * 4 + k] * inv_d);
                        if (iv < -16) iv = -16;
                        if (iv > 15) iv = 15;
                        uint32_t u = (uint32_t)(iv + 16);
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

static inline void jtq_v11_encode_6bf_tile(const float *wr[16], uint32_t tile_idx, V11_6BF_T *t) {
    memset(t, 0, sizeof(*t));
    for (int r = 0; r < 16; r++) {
        if (!wr[r]) continue;
        const float *w = wr[r] + (size_t)tile_idx * 256u;
        float amax = 0.0f;
        for (int k = 0; k < 256; k++) {
            float a = fabsf(w[k]);
            if (a > amax) amax = a;
        }
        float d_est = (amax > 1e-12f) ? (amax / 31.5f) : 1e-12f;
        uint16_t dh = jtq_v10_f32_to_f16(d_est);
        float d = jtq_v10_f16_to_f32(dh);
        float inv_d = (d > 1e-30f) ? (1.0f / d) : 0.0f;
        t->d[r] = dh;
        for (int g64 = 0; g64 < 4; g64++) {
            const float *wg = w + g64 * 64;
            for (int cg = 0; cg < 4; cg++) {
                uint32_t hpack = 0u;
                for (int q = 0; q < 4; q++) {
                    for (int k = 0; k < 4; k++) {
                        int iv = (int)lrintf(wg[cg * 16 + q * 4 + k] * inv_d);
                        if (iv < -32) iv = -32;
                        if (iv > 31) iv = 31;
                        uint32_t u = (uint32_t)(iv + 32);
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

static inline void jtq_v11_encode_row_group(const float *wr[16], uint32_t cols_pad, uint32_t flags, uint8_t *dst_rg) {
    uint32_t n_tpg = cols_pad / 256u;
    size_t tsz = jtq_v11_tile_bytes(flags);
    for (uint32_t tp = 0u; tp < n_tpg; tp++) {
        uint8_t *dp = dst_rg + (size_t)tp * tsz;
        if (flags & JTQ2_FLAG_V10_2Q)        jtq_v11_encode_2q_tile(wr, tp, (V11_2Q_T *)dp);
        else if (flags & JTQ2_FLAG_V10_2D16) jtq_v11_encode_2d16_tile(wr, tp, (V11_2D16_T *)dp);
        else if (flags & JTQ2_FLAG_V10_2D32) jtq_v11_encode_2d32_tile(wr, tp, (V11_2D32_T *)dp);
        else if (flags & JTQ2_FLAG_V10_4B64) jtq_v11_encode_4b64_tile(wr, tp, (V11_4B64_T *)dp);
        else if (flags & JTQ2_FLAG_V10_5B32) jtq_v11_encode_5b32_tile(wr, tp, (V11_5B32_T *)dp);
        else if (flags & JTQ2_FLAG_V10_6BF)  jtq_v11_encode_6bf_tile(wr, tp, (V11_6BF_T *)dp);
    }
}

/* ==================== R16C4 Portable Matrix Dequant (Rot-Space + Inv XorRHT) ==================== */
static inline void jtq_v11_dequant_tile_2q(const V11_2Q_T *t, int r, float *out) {
    for (int g64 = 0; g64 < 4; g64++) {
        float sc = jtq_v10_f16_to_f32(t->d[g64][r]) * JTQ_V10_2Q_INV;
        for (int cg = 0; cg < 4; cg++) {
            uint32_t p = t->qs[g64][cg][r];
            for (int q = 0; q < 4; q++) {
                uint32_t b = (p >> (q * 2)) & 0x03030303u;
                for (int k = 0; k < 4; k++) {
                    out[g64 * 64 + cg * 16 + q * 4 + k] = (float)JTQ_V10_2Q_S8[(b >> (k * 8)) & 3u] * sc;
                }
            }
        }
    }
}

static inline void jtq_v11_dequant_tile_2d16(const V11_2D16_T *t, int r, float *out) {
    float sc = jtq_v10_f16_to_f32(t->d[r]) * JTQ_V10_V16_INV;
    for (int cg = 0; cg < 16; cg++) {
        uint32_t p = t->lo4[cg][r];
        for (int m = 0; m < 4; m++) {
            for (int h = 0; h < 2; h++) {
                uint32_t idx = (p >> (m * 8 + h * 4)) & 15u;
                int c = cg * 16 + (m * 2 + h) * 2;
                out[c]     = (float)JTQ_V10_V16_EV_S8[idx] * sc;
                out[c + 1] = (float)JTQ_V10_V16_OD_S8[idx] * sc;
            }
        }
    }
}

static inline void jtq_v11_dequant_tile_2d32(const V11_2D32_T *t, int r, float *out) {
    float sc = jtq_v10_f16_to_f32(t->d[r]) * JTQ_V10_V32_INV;
    for (int cg = 0; cg < 16; cg++) {
        uint32_t p = t->lo4[cg][r];
        uint8_t sbyte = t->sg[cg][r];
        for (int m = 0; m < 4; m++) {
            for (int h = 0; h < 2; h++) {
                uint32_t idx = (p >> (m * 8 + h * 4)) & 15u;
                float sgn = (sbyte & (1u << (h * 4 + m))) ? -sc : sc;
                int c = cg * 16 + (m * 2 + h) * 2;
                out[c]     = (float)JTQ_V10_V32_EV_S8[idx] * sgn;
                out[c + 1] = (float)JTQ_V10_V32_OD_S8[idx] * sgn;
            }
        }
    }
}

static inline void jtq_v11_dequant_tile_3b64(const V12_3B64_T *t, int r, float *out) {
    for (int g64 = 0; g64 < 4; g64++) {
        float sc = jtq_v10_f16_to_f32(t->d[g64][r]);
        for (int hh = 0; hh < 2; hh++) {
            uint32_t hp = t->hi1[g64][hh][r];
            for (int q = 0; q < 8; q++) {
                int cg = hh * 2 + (q >> 2);
                int qt = q & 3;
                uint32_t lp = t->lo2[g64][cg][r] >> (qt * 2);
                uint32_t hb = hp >> q;
                for (int k = 0; k < 4; k++) {
                    int w = (int)(((lp >> (k * 8)) & 3u) | (((hb >> (k * 8)) & 1u) << 2)) - 4;
                    out[g64 * 64 + hh * 32 + q * 4 + k] = (float)w * sc;
                }
            }
        }
    }
}

static inline void jtq_v11_dequant_tile_4b64(const V11_4B64_T *t, int r, float *out) {
    for (int g64 = 0; g64 < 4; g64++) {
        float sc = jtq_v10_f16_to_f32(t->d[g64][r]);
        for (int p = 0; p < 8; p++) {
            uint32_t pack = t->qs[g64][p][r];
            for (int h = 0; h < 2; h++) {
                for (int k = 0; k < 4; k++) {
                    int w = (int)((pack >> (k * 8 + h * 4)) & 15u) - 8;
                    out[g64 * 64 + p * 8 + h * 4 + k] = (float)w * sc;
                }
            }
        }
    }
}

static inline void jtq_v11_dequant_tile_5b32(const V11_5B32_T *t, int r, float *out) {
    float sc = jtq_v10_f16_to_f32(t->d[r]);
    for (int g64 = 0; g64 < 4; g64++) {
        for (int hh = 0; hh < 2; hh++) {
            uint32_t hp = t->hi1[g64][hh][r];
            for (int q = 0; q < 8; q++) {
                int p = hh * 4 + (q >> 1);
                int h = q & 1;
                uint32_t lp = t->lo4[g64][p][r] >> (h * 4);
                uint32_t hb = hp >> q;
                for (int k = 0; k < 4; k++) {
                    int w = (int)(((lp >> (k * 8)) & 15u) | (((hb >> (k * 8)) & 1u) << 4)) - 16;
                    out[g64 * 64 + hh * 32 + q * 4 + k] = (float)w * sc;
                }
            }
        }
    }
}

static inline void jtq_v11_dequant_tile_6bf(const V11_6BF_T *t, int r, float *out) {
    float sc = jtq_v10_f16_to_f32(t->d[r]);
    for (int g64 = 0; g64 < 4; g64++) {
        for (int cg = 0; cg < 4; cg++) {
            uint32_t hp = t->hi2[g64][cg][r];
            for (int q = 0; q < 4; q++) {
                int p = cg * 2 + (q >> 1);
                int h = q & 1;
                uint32_t lp = t->lo4[g64][p][r] >> (h * 4);
                uint32_t hb = hp >> (q * 2);
                for (int k = 0; k < 4; k++) {
                    int w = (int)(((lp >> (k * 8)) & 15u) | (((hb >> (k * 8)) & 3u) << 4)) - 32;
                    out[g64 * 64 + cg * 16 + q * 4 + k] = (float)w * sc;
                }
            }
        }
    }
}

static inline void jtq_v11_dequant_row(const uint8_t *blob, uint32_t row, uint32_t cols, uint32_t flags, float *out) {
    uint32_t cols_pad = (cols + 255u) & ~255u;
    uint32_t n_tpg = cols_pad / 256u;
    size_t tsz = jtq_v11_tile_bytes(flags);
    uint32_t rg = row >> 4;
    int r = (int)(row & 15u);
    const uint8_t *tp_base = blob + (size_t)rg * (size_t)n_tpg * tsz;
    float *tmp = (float *)malloc((size_t)cols_pad * sizeof(float));
    if (!tmp) return;
    for (uint32_t tp = 0u; tp < n_tpg; tp++) {
        const uint8_t *dp = tp_base + (size_t)tp * tsz;
        float *dst = tmp + (size_t)tp * 256u;
        if (flags & JTQ2_FLAG_V12_3B64)      jtq_v11_dequant_tile_3b64((const V12_3B64_T *)dp, r, dst);
        else if (flags & JTQ2_FLAG_V10_2Q)   jtq_v11_dequant_tile_2q((const V11_2Q_T *)dp, r, dst);
        else if (flags & JTQ2_FLAG_V10_2D16) jtq_v11_dequant_tile_2d16((const V11_2D16_T *)dp, r, dst);
        else if (flags & JTQ2_FLAG_V10_2D32) jtq_v11_dequant_tile_2d32((const V11_2D32_T *)dp, r, dst);
        else if (flags & JTQ2_FLAG_V10_4B64) jtq_v11_dequant_tile_4b64((const V11_4B64_T *)dp, r, dst);
        else if (flags & JTQ2_FLAG_V10_5B32) jtq_v11_dequant_tile_5b32((const V11_5B32_T *)dp, r, dst);
        else if (flags & JTQ2_FLAG_V10_6BF)  jtq_v11_dequant_tile_6bf((const V11_6BF_T *)dp, r, dst);
    }
    if (flags & JTQ2_FLAG_V10_XRHT) {
        const float inv_s2 = 0.7071067811865475244f;
        uint32_t nb = cols_pad >> 8;
        for (uint32_t b = 0u; (b + 1u) < nb; b += 2u) {
            float *a = tmp + b * 256u;
            float *p = tmp + (b + 1u) * 256u;
            for (uint32_t i = 0u; i < 256u; i++) {
                float x = a[i], y = p[i];
                a[i] = (x + y) * inv_s2;
                p[i] = (x - y) * inv_s2;
            }
        }
        for (uint32_t c = 0u; c < cols_pad; c += 256u) {
            jtq_v10_fwht256_portable(tmp + c);
        }
        for (uint32_t i = 0u; i < cols_pad; i++) {
            if (jtq_v10_sign_bit(i)) tmp[i] = -tmp[i];
        }
    }
    memcpy(out, tmp, (size_t)cols * sizeof(float));
    free(tmp);
}

/* ==================== R16C4 Portable Range MatVec (16-Row Cache-Tiled) ==================== */
static inline int32_t jtq_v11_dot4_s8(uint32_t a_s8x4, int32_t b_s8x4) {
    int32_t s = 0;
    s += (int32_t)(int8_t)(a_s8x4 & 0xFFu) * (int32_t)(int8_t)(b_s8x4 & 0xFF);
    s += (int32_t)(int8_t)((a_s8x4 >> 8) & 0xFFu) * (int32_t)(int8_t)((b_s8x4 >> 8) & 0xFF);
    s += (int32_t)(int8_t)((a_s8x4 >> 16) & 0xFFu) * (int32_t)(int8_t)((b_s8x4 >> 16) & 0xFF);
    s += (int32_t)(int8_t)((a_s8x4 >> 24) & 0xFFu) * (int32_t)(int8_t)((b_s8x4 >> 24) & 0xFF);
    return s;
}

static inline void jtq_v11_2q_range_portable(const V11_2Q_T *blob, const V11Act *act,
                                             uint32_t first_row, uint32_t end_row, uint32_t cols_pad, float *out) {
    uint32_t n_tpg = cols_pad / 256u;
    uint32_t rg_b = first_row >> 4, rg_e = (end_row + 15u) >> 4;
    for (uint32_t rg = rg_b; rg < rg_e; rg++) {
        uint32_t rb = (rg == rg_b) ? (first_row & 15u) : 0u;
        uint32_t re = (rg + 1u == rg_e && (end_row & 15u)) ? (end_row & 15u) : 16u;
        float acc[16];
        memset(acc, 0, sizeof(acc));
        const V11_2Q_T *tp_row = blob + (size_t)rg * n_tpg;
        for (uint32_t tp = 0u; tp < n_tpg; tp++) {
            const V11_2Q_T *t = tp_row + tp;
            for (int g64 = 0; g64 < 4; g64++) {
                float xd = act->xd64[tp * 4u + (uint32_t)g64] * JTQ_V10_2Q_INV;
                const int32_t *xp = act->xq4 + (tp * 4u + (uint32_t)g64) * 16u;
                for (uint32_t r = rb; r < re; r++) {
                    int32_t isum = 0;
                    for (int cg = 0; cg < 4; cg++) {
                        uint32_t pk = t->qs[g64][cg][r];
                        for (int q = 0; q < 4; q++) {
                            uint32_t b = (pk >> (q * 2)) & 0x03030303u;
                            uint32_t w4 = ((uint32_t)(uint8_t)JTQ_V10_2Q_S8[b & 3u]) |
                                          (((uint32_t)(uint8_t)JTQ_V10_2Q_S8[(b >> 8) & 3u]) << 8) |
                                          (((uint32_t)(uint8_t)JTQ_V10_2Q_S8[(b >> 16) & 3u]) << 16) |
                                          (((uint32_t)(uint8_t)JTQ_V10_2Q_S8[(b >> 24) & 3u]) << 24);
                            isum += jtq_v11_dot4_s8(w4, xp[cg * 4 + q]);
                        }
                    }
                    acc[r] += (float)isum * (jtq_v10_f16_to_f32(t->d[g64][r]) * xd);
                }
            }
        }
        uint32_t row_base = rg * 16u;
        for (uint32_t r = rb; r < re; r++) out[(row_base + r) - first_row] = acc[r];
    }
}

static inline void jtq_v11_2d16_range_portable(const V11_2D16_T *blob, const V11Act *act,
                                               uint32_t first_row, uint32_t end_row, uint32_t cols_pad, float *out) {
    uint32_t n_tpg = cols_pad / 256u;
    uint32_t rg_b = first_row >> 4, rg_e = (end_row + 15u) >> 4;
    for (uint32_t rg = rg_b; rg < rg_e; rg++) {
        uint32_t rb = (rg == rg_b) ? (first_row & 15u) : 0u;
        uint32_t re = (rg + 1u == rg_e && (end_row & 15u)) ? (end_row & 15u) : 16u;
        float acc[16];
        memset(acc, 0, sizeof(acc));
        const V11_2D16_T *tp_row = blob + (size_t)rg * n_tpg;
        for (uint32_t tp = 0u; tp < n_tpg; tp++) {
            const V11_2D16_T *t = tp_row + tp;
            for (int g64 = 0; g64 < 4; g64++) {
                float xd = act->xd64[tp * 4u + (uint32_t)g64] * JTQ_V10_V16_INV;
                for (uint32_t r = rb; r < re; r++) {
                    int32_t isum = 0;
                    for (int sub = 0; sub < 4; sub++) {
                        int cg = g64 * 4 + sub;
                        uint32_t pk = t->lo4[cg][r];
                        const int32_t *x4 = act->x2d + (tp * 16u + (uint32_t)cg) * 4u;
                        for (int m = 0; m < 4; m++) {
                            uint32_t i0 = (pk >> (m * 8)) & 15u;
                            uint32_t i1 = (pk >> (m * 8 + 4)) & 15u;
                            isum += (int32_t)JTQ_V10_V16_EV_S8[i0] * (int32_t)(int8_t)((x4[0] >> (m * 8)) & 0xFF);
                            isum += (int32_t)JTQ_V10_V16_OD_S8[i0] * (int32_t)(int8_t)((x4[1] >> (m * 8)) & 0xFF);
                            isum += (int32_t)JTQ_V10_V16_EV_S8[i1] * (int32_t)(int8_t)((x4[2] >> (m * 8)) & 0xFF);
                            isum += (int32_t)JTQ_V10_V16_OD_S8[i1] * (int32_t)(int8_t)((x4[3] >> (m * 8)) & 0xFF);
                        }
                    }
                    acc[r] += (float)isum * (jtq_v10_f16_to_f32(t->d[r]) * xd);
                }
            }
        }
        uint32_t row_base = rg * 16u;
        for (uint32_t r = rb; r < re; r++) out[(row_base + r) - first_row] = acc[r];
    }
}

static inline void jtq_v11_2d32_range_portable(const V11_2D32_T *blob, const V11Act *act,
                                               uint32_t first_row, uint32_t end_row, uint32_t cols_pad, float *out) {
    uint32_t n_tpg = cols_pad / 256u;
    uint32_t rg_b = first_row >> 4, rg_e = (end_row + 15u) >> 4;
    for (uint32_t rg = rg_b; rg < rg_e; rg++) {
        uint32_t rb = (rg == rg_b) ? (first_row & 15u) : 0u;
        uint32_t re = (rg + 1u == rg_e && (end_row & 15u)) ? (end_row & 15u) : 16u;
        float acc[16];
        memset(acc, 0, sizeof(acc));
        const V11_2D32_T *tp_row = blob + (size_t)rg * n_tpg;
        for (uint32_t tp = 0u; tp < n_tpg; tp++) {
            const V11_2D32_T *t = tp_row + tp;
            for (int g64 = 0; g64 < 4; g64++) {
                float xd = act->xd64[tp * 4u + (uint32_t)g64] * JTQ_V10_V32_INV;
                for (uint32_t r = rb; r < re; r++) {
                    int32_t isum = 0;
                    for (int sub = 0; sub < 4; sub++) {
                        int cg = g64 * 4 + sub;
                        uint32_t pk = t->lo4[cg][r];
                        uint8_t sb = t->sg[cg][r];
                        const int32_t *x4 = act->x2d + (tp * 16u + (uint32_t)cg) * 4u;
                        for (int m = 0; m < 4; m++) {
                            uint32_t i0 = (pk >> (m * 8)) & 15u;
                            uint32_t i1 = (pk >> (m * 8 + 4)) & 15u;
                            int32_t s0 = (sb & (1u << m)) ? -1 : 1;
                            int32_t s1 = (sb & (1u << (4 + m))) ? -1 : 1;
                            int32_t p0 = (int32_t)JTQ_V10_V32_EV_S8[i0] * (int32_t)(int8_t)((x4[0] >> (m * 8)) & 0xFF) +
                                         (int32_t)JTQ_V10_V32_OD_S8[i0] * (int32_t)(int8_t)((x4[1] >> (m * 8)) & 0xFF);
                            int32_t p1 = (int32_t)JTQ_V10_V32_EV_S8[i1] * (int32_t)(int8_t)((x4[2] >> (m * 8)) & 0xFF) +
                                         (int32_t)JTQ_V10_V32_OD_S8[i1] * (int32_t)(int8_t)((x4[3] >> (m * 8)) & 0xFF);
                            isum += s0 * p0 + s1 * p1;
                        }
                    }
                    acc[r] += (float)isum * (jtq_v10_f16_to_f32(t->d[r]) * xd);
                }
            }
        }
        uint32_t row_base = rg * 16u;
        for (uint32_t r = rb; r < re; r++) out[(row_base + r) - first_row] = acc[r];
    }
}

static inline void jtq_v11_3b64_range_portable(const V12_3B64_T *blob, const V11Act *act,
                                               uint32_t first_row, uint32_t end_row, uint32_t cols_pad, float *out) {
    uint32_t n_tpg = cols_pad / 256u;
    uint32_t rg_b = first_row >> 4, rg_e = (end_row + 15u) >> 4;
    for (uint32_t rg = rg_b; rg < rg_e; rg++) {
        uint32_t rb = (rg == rg_b) ? (first_row & 15u) : 0u;
        uint32_t re = (rg + 1u == rg_e && (end_row & 15u)) ? (end_row & 15u) : 16u;
        float acc[16];
        memset(acc, 0, sizeof(acc));
        const V12_3B64_T *tp_row = blob + (size_t)rg * n_tpg;
        for (uint32_t tp = 0u; tp < n_tpg; tp++) {
            const V12_3B64_T *t = tp_row + tp;
            for (int g64 = 0; g64 < 4; g64++) {
                float xd = act->xd64[tp * 4u + (uint32_t)g64];
                int32_t bs = act->bs64[tp * 4u + (uint32_t)g64];
                const int32_t *xp = act->xq4 + (tp * 4u + (uint32_t)g64) * 16u;
                for (uint32_t r = rb; r < re; r++) {
                    int32_t isum = 0;
                    for (int hh = 0; hh < 2; hh++) {
                        uint32_t hp = t->hi1[g64][hh][r];
                        for (int q = 0; q < 8; q++) {
                            int cg = hh * 2 + (q >> 2);
                            uint32_t lp = t->lo2[g64][cg][r] >> ((q & 3) * 2);
                            uint32_t hb = hp >> q;
                            uint32_t u4 = (lp & 0x03030303u) | ((hb & 0x01010101u) << 2);
                            int32_t xw = xp[hh * 8 + q];
                            isum += (int32_t)(u4 & 0xFFu) * (int32_t)(int8_t)(xw & 0xFF);
                            isum += (int32_t)((u4 >> 8) & 0xFFu) * (int32_t)(int8_t)((xw >> 8) & 0xFF);
                            isum += (int32_t)((u4 >> 16) & 0xFFu) * (int32_t)(int8_t)((xw >> 16) & 0xFF);
                            isum += (int32_t)((u4 >> 24) & 0xFFu) * (int32_t)(int8_t)((xw >> 24) & 0xFF);
                        }
                    }
                    acc[r] += (float)(isum - 4 * bs) * (jtq_v10_f16_to_f32(t->d[g64][r]) * xd);
                }
            }
        }
        uint32_t row_base = rg * 16u;
        for (uint32_t r = rb; r < re; r++) out[(row_base + r) - first_row] = acc[r];
    }
}

static inline void jtq_v11_4b64_range_portable(const V11_4B64_T *blob, const V11Act *act,
                                               uint32_t first_row, uint32_t end_row, uint32_t cols_pad, float *out) {
    uint32_t n_tpg = cols_pad / 256u;
    uint32_t rg_b = first_row >> 4, rg_e = (end_row + 15u) >> 4;
    for (uint32_t rg = rg_b; rg < rg_e; rg++) {
        uint32_t rb = (rg == rg_b) ? (first_row & 15u) : 0u;
        uint32_t re = (rg + 1u == rg_e && (end_row & 15u)) ? (end_row & 15u) : 16u;
        float acc[16];
        memset(acc, 0, sizeof(acc));
        const V11_4B64_T *tp_row = blob + (size_t)rg * n_tpg;
        for (uint32_t tp = 0u; tp < n_tpg; tp++) {
            const V11_4B64_T *t = tp_row + tp;
            for (int g64 = 0; g64 < 4; g64++) {
                float xd = act->xd64[tp * 4u + (uint32_t)g64];
                int32_t bs = act->bs64[tp * 4u + (uint32_t)g64];
                const int32_t *xp = act->xq4 + (tp * 4u + (uint32_t)g64) * 16u;
                for (uint32_t r = rb; r < re; r++) {
                    int32_t isum = 0;
                    for (int p = 0; p < 8; p++) {
                        uint32_t pk = t->qs[g64][p][r];
                        for (int h = 0; h < 2; h++) {
                            uint32_t u4 = (pk >> (h * 4)) & 0x0F0F0F0Fu;
                            int32_t xw = xp[p * 2 + h];
                            isum += (int32_t)(u4 & 0xFFu) * (int32_t)(int8_t)(xw & 0xFF);
                            isum += (int32_t)((u4 >> 8) & 0xFFu) * (int32_t)(int8_t)((xw >> 8) & 0xFF);
                            isum += (int32_t)((u4 >> 16) & 0xFFu) * (int32_t)(int8_t)((xw >> 16) & 0xFF);
                            isum += (int32_t)((u4 >> 24) & 0xFFu) * (int32_t)(int8_t)((xw >> 24) & 0xFF);
                        }
                    }
                    acc[r] += (float)(isum - 8 * bs) * (jtq_v10_f16_to_f32(t->d[g64][r]) * xd);
                }
            }
        }
        uint32_t row_base = rg * 16u;
        for (uint32_t r = rb; r < re; r++) out[(row_base + r) - first_row] = acc[r];
    }
}

static inline void jtq_v11_5b32_range_portable(const V11_5B32_T *blob, const V11Act *act,
                                               uint32_t first_row, uint32_t end_row, uint32_t cols_pad, float *out) {
    uint32_t n_tpg = cols_pad / 256u;
    uint32_t rg_b = first_row >> 4, rg_e = (end_row + 15u) >> 4;
    for (uint32_t rg = rg_b; rg < rg_e; rg++) {
        uint32_t rb = (rg == rg_b) ? (first_row & 15u) : 0u;
        uint32_t re = (rg + 1u == rg_e && (end_row & 15u)) ? (end_row & 15u) : 16u;
        float acc[16];
        memset(acc, 0, sizeof(acc));
        const V11_5B32_T *tp_row = blob + (size_t)rg * n_tpg;
        for (uint32_t tp = 0u; tp < n_tpg; tp++) {
            const V11_5B32_T *t = tp_row + tp;
            for (int g64 = 0; g64 < 4; g64++) {
                float xd = act->xd64[tp * 4u + (uint32_t)g64];
                int32_t bs = act->bs64[tp * 4u + (uint32_t)g64];
                const int32_t *xp = act->xq4 + (tp * 4u + (uint32_t)g64) * 16u;
                for (uint32_t r = rb; r < re; r++) {
                    int32_t isum = 0;
                    for (int hh = 0; hh < 2; hh++) {
                        uint32_t hp = t->hi1[g64][hh][r];
                        for (int q = 0; q < 8; q++) {
                            uint32_t lp = t->lo4[g64][hh * 4 + (q >> 1)][r] >> ((q & 1) * 4);
                            uint32_t u4 = (lp & 0x0F0F0F0Fu) | (((hp >> q) & 0x01010101u) << 4);
                            int32_t xw = xp[hh * 8 + q];
                            isum += (int32_t)(u4 & 0xFFu) * (int32_t)(int8_t)(xw & 0xFF);
                            isum += (int32_t)((u4 >> 8) & 0xFFu) * (int32_t)(int8_t)((xw >> 8) & 0xFF);
                            isum += (int32_t)((u4 >> 16) & 0xFFu) * (int32_t)(int8_t)((xw >> 16) & 0xFF);
                            isum += (int32_t)((u4 >> 24) & 0xFFu) * (int32_t)(int8_t)((xw >> 24) & 0xFF);
                        }
                    }
                    acc[r] += (float)(isum - 16 * bs) * (jtq_v10_f16_to_f32(t->d[r]) * xd);
                }
            }
        }
        uint32_t row_base = rg * 16u;
        for (uint32_t r = rb; r < re; r++) out[(row_base + r) - first_row] = acc[r];
    }
}

static inline void jtq_v11_6bf_range_portable(const V11_6BF_T *blob, const V11Act *act,
                                              uint32_t first_row, uint32_t end_row, uint32_t cols_pad, float *out) {
    uint32_t n_tpg = cols_pad / 256u;
    uint32_t rg_b = first_row >> 4, rg_e = (end_row + 15u) >> 4;
    for (uint32_t rg = rg_b; rg < rg_e; rg++) {
        uint32_t rb = (rg == rg_b) ? (first_row & 15u) : 0u;
        uint32_t re = (rg + 1u == rg_e && (end_row & 15u)) ? (end_row & 15u) : 16u;
        float acc[16];
        memset(acc, 0, sizeof(acc));
        const V11_6BF_T *tp_row = blob + (size_t)rg * n_tpg;
        for (uint32_t tp = 0u; tp < n_tpg; tp++) {
            const V11_6BF_T *t = tp_row + tp;
            for (int g64 = 0; g64 < 4; g64++) {
                float xd = act->xd64[tp * 4u + (uint32_t)g64];
                int32_t bs = act->bs64[tp * 4u + (uint32_t)g64];
                const int32_t *xp = act->xq4 + (tp * 4u + (uint32_t)g64) * 16u;
                for (uint32_t r = rb; r < re; r++) {
                    int32_t isum = 0;
                    for (int cg = 0; cg < 4; cg++) {
                        uint32_t hp = t->hi2[g64][cg][r];
                        for (int q = 0; q < 4; q++) {
                            uint32_t lp = t->lo4[g64][cg * 2 + (q >> 1)][r] >> ((q & 1) * 4);
                            uint32_t u4 = (lp & 0x0F0F0F0Fu) | (((hp >> (q * 2)) & 0x03030303u) << 4);
                            int32_t xw = xp[cg * 4 + q];
                            isum += (int32_t)(u4 & 0xFFu) * (int32_t)(int8_t)(xw & 0xFF);
                            isum += (int32_t)((u4 >> 8) & 0xFFu) * (int32_t)(int8_t)((xw >> 8) & 0xFF);
                            isum += (int32_t)((u4 >> 16) & 0xFFu) * (int32_t)(int8_t)((xw >> 16) & 0xFF);
                            isum += (int32_t)((u4 >> 24) & 0xFFu) * (int32_t)(int8_t)((xw >> 24) & 0xFF);
                        }
                    }
                    acc[r] += (float)(isum - 32 * bs) * (jtq_v10_f16_to_f32(t->d[r]) * xd);
                }
            }
        }
        uint32_t row_base = rg * 16u;
        for (uint32_t r = rb; r < re; r++) out[(row_base + r) - first_row] = acc[r];
    }
}

#ifdef __cplusplus
}
#endif

#endif /* JQUANT_V11_H */
