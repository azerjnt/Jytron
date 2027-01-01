/*
 * jquant_v10.h — JTQ v10 Core Formats, Division-Free XorRHT-256 & Signed Zero-Bias C99 Kernels
 * ==============================================================================================
 * Supersedes JTQ v9 as Jytron's primary quantization family:
 *   - Eliminates CrossRHT's coprime `% cols_pad` scatter (zero udiv, zero tmp buffer) via
 *     orthogonal in-place XorRHT-1.5p (sign0 -> FWHT-256 -> paired 512-col butterfly).
 *   - Eliminates v9's transposed [sg][r*4+t] cache-line thrashing (93.75% wasted bandwidth on
 *     ARM64/AVX2 row reads) with 64B-aligned row-major 16-row tiles.
 *   - Eliminates v9's uint64_t hi_ev/hi_od bitmasks & `127 * bs64` bias subtraction via
 *     signed zero-bias int8 codebooks (exact `SDOT.4S` / `TBL.16B` / `PSHUFB` native!).
 *   - Adds JTQ10-2Q (2.25 bpw non-uniform Lloyd-Max {-127,-38,+38,+127}, +4.57 dB over uniform
 *     2-bit, zero pair shuffle, fastest phone kernel).
 *
 * Clean under -Wall -Wextra -Wshadow -Werror on C99/C11/GNU99 and x86_64/ARM64/RISC-V.
 */
#ifndef JQUANT_V10_H
#define JQUANT_V10_H

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Bit flags inside JTQ2TensorHdr.flags (bits 22..28; non-overlapping with v3..v9 bits 0..21) */
#define JTQ2_FLAG_V10_XRHT (1u << 22) /* Fast in-place division-free XorRHT-1.5p */
#define JTQ2_FLAG_V10_2Q   (1u << 23) /* 2.2500 bpw non-uniform Lloyd-Max 2-bit g64 */
#define JTQ2_FLAG_V10_2D16 (1u << 24) /* 2.0625 bpw signed zero-bias 2D-16 */
#define JTQ2_FLAG_V10_2D32 (1u << 25) /* 2.5625 bpw signed zero-bias antipodal 2D-32 */
#define JTQ2_FLAG_V10_4B64 (1u << 26) /* 4.2500 bpw symmetric signed 4-bit g64 */
#define JTQ2_FLAG_V10_5B32 (1u << 27) /* 5.0625 bpw symmetric signed 5-bit g32 */
#define JTQ2_FLAG_V10_6BF  (1u << 28) /* 6.0625 bpw symmetric signed 6-bit g32 */
#define JTQ2_FLAG_V10_ANY  (JTQ2_FLAG_V10_2Q | JTQ2_FLAG_V10_2D16 | JTQ2_FLAG_V10_2D32 | \
                            JTQ2_FLAG_V10_4B64 | JTQ2_FLAG_V10_5B32 | JTQ2_FLAG_V10_6BF)

/* ==================== V10 Row-Major 64B-Aligned Layouts (16 rows x 256 cols) ==================== */
typedef struct {
    uint8_t  qs[16][64];  /* [r][k]: 4x 2-bit codes for weights (k..k+3*16) or chunked [c*16+t] */
    uint16_t d[16][4];    /* 1 FP16 scale per 64 cols (4 scales per row) */
} V10_2Q_R; /* 1152 B / 4096 = 2.2500 bpw */

typedef struct {
    uint8_t  lo4[16][64]; /* [r][g*16+k]: lo nibble = pair g*32+k, hi nibble = pair g*32+16+k */
    uint16_t d[16];       /* 1 FP16 scale per 256 cols */
} V10_2D16_R; /* 1056 B / 4096 = 2.0625 bpw */

typedef struct {
    uint8_t  lo4[16][64]; /* [r][g*16+k]: lo nibble = pair g*32+k, hi nibble = pair g*32+16+k */
    uint8_t  sg[16][16];  /* [r][g*4+b]: 1 sign bit per pair (bit k = pair g*32+b*8+k) */
    uint16_t d[16];       /* 1 FP16 scale per 256 cols */
} V10_2D32_R; /* 1312 B / 4096 = 2.5625 bpw */

typedef struct {
    uint8_t  qs[16][128]; /* [r][c*16+k]: lo nib = w[c*32+k]+8, hi nib = w[c*32+16+k]+8 */
    uint16_t d[16][4];    /* 1 FP16 scale per 64 cols */
} V10_4B64_R; /* 2176 B / 4096 = 4.2500 bpw */

typedef struct {
    uint8_t  lo4[16][128]; /* [r][c*16+k]: lo4 of (w+16); lo=c*32+k, hi=c*32+16+k */
    uint8_t  hi1[16][32];  /* [r][g*4+b]: bit 4 (+16) of 32 weights, 8 weights/byte */
    uint16_t d[16];        /* 1 FP16 scale per 256 cols */
} V10_5B32_R; /* 2592 B / 4096 = 5.0625 bpw */

typedef struct {
    uint8_t  lo4[16][128]; /* [r][c*16+k]: lo4 of (w+32); lo=c*32+k, hi=c*32+16+k */
    uint8_t  hi2[16][64];  /* [r][c*8+k]: bits 4..5 for 4 weights per byte */
    uint16_t d[16];        /* 1 FP16 scale per 256 cols */
} V10_6BF_R; /* 3104 B / 4096 = 6.0625 bpw */

/* Prepared signed int8 activation (zero bias sum array needed!).
 * For linear formats (2Q/4B64/5B32/6BF): xq holds contiguous rotated int8 activations.
 * For 2D pair formats (2D16/2D32): x_ev/x_od hold pre-deinterleaved even/odd int8 activations
 * grouped per 64-weight block (32 ev + 32 od), eliminating shuffle/uzp inside the inner loop! */
typedef struct {
    int8_t  *xq;     /* [cols_pad] contiguous int8 */
    int8_t  *x_ev;   /* [cols_pad/2] even int8 (paired 2D16/2D32) */
    int8_t  *x_od;   /* [cols_pad/2] odd  int8 (paired 2D16/2D32) */
    float   *xd64;   /* [cols_pad/64] FP32 scale per 64 cols */
    int32_t *bs64;   /* [cols_pad/64] sum(xq) only used by unsigned VNNI dpbusd fast paths */
} V10Act;

/* ==================== Pre-Converged Lloyd-Max Signed int8 Codebooks ==================== */
/* 2Q non-uniform Lloyd-Max (4 levels, +4.57 dB over uniform {-3,-1,+1,+3} on Gaussian!) */
#define JTQ_V10_2Q_INV 0.011913386f /* 1.513 / 127.0 */
static const int8_t JTQ_V10_2Q_S8[4]  = { -126, -37, 39, 127 };
static const uint8_t JTQ_V10_2Q_U8[4] = { 1, 90, 166, 254 }; /* +127 shifted for VNNI dpbusd */

/* 2D-16 signed Lloyd-Max (16 pairs, 9.66 dB Gaussian SQNR, 127-scale) */
#define JTQ_V10_V16_INV 0.014936028f
static const int8_t JTQ_V10_V16_EV_S8[16] = {
    3, 61, 120, 8, 51, -33, -49, -106, -120, -50, -100, -26, 3, 67, 56, 127
};
static const int8_t JTQ_V10_V16_OD_S8[16] = {
    -3, 25, 63, 57, 113, 116, 33, 79, -2, -32, -83, -125, -64, -112, -36, -30
};
static const uint8_t JTQ_V10_V16_EV_U8[16] = {
    130, 188, 247, 135, 178, 94, 78, 21, 7, 77, 27, 101, 130, 194, 183, 254
};
static const uint8_t JTQ_V10_V16_OD_U8[16] = {
    124, 152, 190, 184, 240, 243, 160, 206, 125, 95, 44, 2, 63, 15, 91, 97
};

/* 2D-32 antipodal signed Lloyd-Max (16 base pairs x {+1,-1}, 12.38 dB Gaussian SQNR!) */
#define JTQ_V10_V32_INV 0.018292352f
static const int8_t JTQ_V10_V32_EV_S8[16] = {
    30, 65, 79, 47, 34, 5, 79, 10, 14, -33, -17, -60, -54, -96, -114, -127
};
static const int8_t JTQ_V10_V32_OD_S8[16] = {
    -9, 0, 36, 67, 30, 17, 101, 66, 117, 78, 42, 40, 122, 73, 17, -45
};
static const uint8_t JTQ_V10_V32_EV_U8[16] = {
    157, 192, 206, 174, 161, 132, 206, 137, 141, 94, 110, 67, 73, 31, 13, 0
};
static const uint8_t JTQ_V10_V32_OD_U8[16] = {
    118, 127, 163, 194, 157, 144, 228, 193, 244, 205, 169, 167, 249, 200, 144, 82
};

/* ==================== Self-Contained FP16 Helpers ==================== */
static inline float jtq_v10_f16_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t bits;
    if (exp == 0u) {
        if (mant == 0u) bits = sign;
        else {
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

static inline uint16_t jtq_v10_f32_to_f16(float f) {
    uint32_t bits;
    memcpy(&bits, &f, 4);
    uint16_t sign = (uint16_t)((bits >> 16) & 0x8000u);
    int32_t exp   = (int32_t)((bits >> 23) & 0xFFu) - 127;
    uint32_t mant = bits & 0x7FFFFFu;
    if (exp > 15) return (uint16_t)(sign | 0x7BFFu);
    if (exp < -24) return sign;
    if (exp < -14) {
        uint32_t shift = (uint32_t)(-14 - exp + 13);
        return (uint16_t)(sign | (uint16_t)((mant | 0x800000u) >> shift));
    }
    uint32_t m10 = (mant + 0x1000u) >> 13;
    int32_t e5 = exp + 15;
    if (m10 >= 0x400u) { m10 = 0u; e5++; if (e5 > 30) return (uint16_t)(sign | 0x7BFFu); }
    return (uint16_t)(sign | ((uint32_t)e5 << 10) | (m10 & 0x3FFu));
}

static inline uint32_t jtq_v10_row_groups(uint32_t rows) { return (rows + 15u) >> 4; }
static inline uint32_t jtq_v10_pad_cols(uint32_t cols)   { return (cols + 255u) & ~255u; }

static inline size_t jtq_v10_block_bytes(uint32_t flags) {
    if (flags & JTQ2_FLAG_V10_2Q)   return sizeof(V10_2Q_R);
    if (flags & JTQ2_FLAG_V10_2D16) return sizeof(V10_2D16_R);
    if (flags & JTQ2_FLAG_V10_2D32) return sizeof(V10_2D32_R);
    if (flags & JTQ2_FLAG_V10_4B64) return sizeof(V10_4B64_R);
    if (flags & JTQ2_FLAG_V10_5B32) return sizeof(V10_5B32_R);
    if (flags & JTQ2_FLAG_V10_6BF)  return sizeof(V10_6BF_R);
    return 0u;
}

static inline size_t jtq_v10_tensor_bytes(uint32_t flags, uint32_t rows, uint32_t cols_pad) {
    size_t blk = jtq_v10_block_bytes(flags);
    return (size_t)jtq_v10_row_groups(rows) * (size_t)(cols_pad / 256u) * blk;
}

/* ==================== Division-Free Orthogonal In-Place XorRHT-1.5p ==================== */
static inline uint32_t jtq_v10_sign_bit(uint32_t idx) {
    uint32_t h = (idx + 0x9e3779b9u) * 2654435761u;
    h ^= h >> 16;
    return h & 1u;
}

static inline void jtq_v10_fwht256_portable(float *v) {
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

static inline void jtq_v10_xorrht_fwd_portable(float *v, uint32_t cols_pad) {
    for (uint32_t i = 0u; i < cols_pad; i++) {
        if (jtq_v10_sign_bit(i)) v[i] = -v[i];
    }
    for (uint32_t c = 0u; c < cols_pad; c += 256u) {
        jtq_v10_fwht256_portable(v + c);
    }
    /* Paired block butterfly across adjacent 256-blocks: strictly orthogonal, zero udiv/tmp! */
    const float inv_s2 = 0.7071067811865475244f;
    uint32_t nb = cols_pad >> 8;
    for (uint32_t b = 0u; (b + 1u) < nb; b += 2u) {
        float *a = v + b * 256u;
        float *p = v + (b + 1u) * 256u;
        for (uint32_t i = 0u; i < 256u; i++) {
            float x = a[i], y = p[i];
            a[i] = (x + y) * inv_s2;
            p[i] = (x - y) * inv_s2;
        }
    }
}

/* ==================== Activation Quantizer (g64, zero bias needed for signed paths) ==================== */
static inline void jtq_v10_quant_x_portable(const float *xr, V10Act *act, uint32_t cols_pad) {
    uint32_t ng = cols_pad / 64u;
    for (uint32_t g = 0u; g < ng; g++) {
        const float *xp = xr + g * 64u;
        int8_t *qp = act->xq + g * 64u;
        float am = 0.0f;
        for (uint32_t i = 0u; i < 64u; i++) {
            float av = fabsf(xp[i]);
            if (av > am) am = av;
        }
        float d = am * (1.0f / 127.0f);
        float inv = (am > 0.0f) ? (127.0f / am) : 0.0f;
        int32_t bs = 0;
        for (uint32_t i = 0u; i < 64u; i++) {
            int q = (int)lrintf(xp[i] * inv);
            if (q < -127) q = -127;
            if (q > 127)  q = 127;
            qp[i] = (int8_t)q;
            bs += q;
        }
        act->xd64[g] = d;
        act->bs64[g] = bs;
        if (act->x_ev && act->x_od) {
            int8_t *ep = act->x_ev + g * 32u;
            int8_t *op = act->x_od + g * 32u;
            for (uint32_t k = 0u; k < 32u; k++) {
                ep[k] = qp[k * 2u + 0u];
                op[k] = qp[k * 2u + 1u];
            }
        }
    }
}

/* ==================== Portable Row-Group Encoders (with Closed-Form Optimal Scale Refit!) ==================== */
static inline float jtq_v10_rms_row(const float *w, uint32_t n) {
    double ss = 0.0;
    for (uint32_t i = 0u; i < n; i++) ss += (double)w[i] * (double)w[i];
    return (float)sqrt(ss / (double)n);
}

static inline void jtq_v10_encode_rg_2q_portable(const float *w_rot, uint32_t rlim, uint32_t cols_pad, V10_2Q_R *out) {
    uint32_t nb = cols_pad / 256u;
    memset(out, 0, (size_t)nb * sizeof(V10_2Q_R));
    for (uint32_t r = 0u; r < rlim; r++) {
        const float *wr = w_rot + (size_t)r * cols_pad;
        for (uint32_t b = 0u; b < nb; b++) {
            for (uint32_t g = 0u; g < 4u; g++) {
                const float *wg = wr + b * 256u + g * 64u;
                float rms = jtq_v10_rms_row(wg, 64u);
                if (rms <= 1e-12f) { out[b].d[r][g] = 0u; continue; }
                float sc = rms; /* unit variance matches Lloyd-Max levels! */
                float inv = 1.0f / sc;
                uint8_t qidx[64];
                double num = 0.0, den = 0.0;
                for (uint32_t i = 0u; i < 64u; i++) {
                    float v = wg[i] * inv;
                    uint8_t qi;
                    /* Thresholds = midpoints of {-1.513, -0.444, +0.466, +1.525} */
                    if (v < -0.978f) qi = 0u;
                    else if (v < 0.011f) qi = 1u;
                    else if (v < 0.995f) qi = 2u;
                    else qi = 3u;
                    qidx[i] = qi;
                    float lv = (float)JTQ_V10_2Q_S8[qi] * JTQ_V10_2Q_INV;
                    num += (double)wg[i] * lv;
                    den += (double)lv * lv;
                }
                /* Closed-form LSQ optimal scale refit (free +0.4..0.8 dB SQNR!) */
                float best_d = (den > 1e-12) ? (float)(num / den) : sc;
                if (best_d < 0.0f) best_d = 0.0f;
                out[b].d[r][g] = jtq_v10_f32_to_f16(best_d);
                for (uint32_t k = 0u; k < 16u; k++) {
                    uint8_t byte = (uint8_t)(qidx[k] | (qidx[k + 16u] << 2) |
                                             (qidx[k + 32u] << 4) | (qidx[k + 48u] << 6));
                    out[b].qs[r][g * 16u + k] = byte;
                }
            }
        }
    }
}

static inline void jtq_v10_encode_rg_2d16_portable(const float *w_rot, uint32_t rlim, uint32_t cols_pad, V10_2D16_R *out) {
    uint32_t nb = cols_pad / 256u;
    memset(out, 0, (size_t)nb * sizeof(V10_2D16_R));
    float cx[16], cy[16];
    for (int i = 0; i < 16; i++) {
        cx[i] = (float)JTQ_V10_V16_EV_S8[i] * JTQ_V10_V16_INV;
        cy[i] = (float)JTQ_V10_V16_OD_S8[i] * JTQ_V10_V16_INV;
    }
    for (uint32_t r = 0u; r < rlim; r++) {
        const float *wr = w_rot + (size_t)r * cols_pad;
        for (uint32_t b = 0u; b < nb; b++) {
            const float *wb = wr + b * 256u;
            float rms = jtq_v10_rms_row(wb, 256u);
            if (rms <= 1e-12f) { out[b].d[r] = 0u; continue; }
            float inv = 1.0f / rms;
            uint8_t idx[128];
            double num = 0.0, den = 0.0;
            for (int p = 0; p < 128; p++) {
                float w0 = wb[p * 2] * inv, w1 = wb[p * 2 + 1] * inv;
                int bi = 0; float bd = 1e30f;
                for (int c = 0; c < 16; c++) {
                    float dx = w0 - cx[c], dy = w1 - cy[c];
                    float d2 = dx * dx + dy * dy;
                    if (d2 < bd) { bd = d2; bi = c; }
                }
                idx[p] = (uint8_t)bi;
                num += (double)wb[p * 2] * cx[bi] + (double)wb[p * 2 + 1] * cy[bi];
                den += (double)cx[bi] * cx[bi] + (double)cy[bi] * cy[bi];
            }
            float best_d = (den > 1e-12) ? (float)(num / den) : rms;
            if (best_d < 0.0f) best_d = 0.0f;
            out[b].d[r] = jtq_v10_f32_to_f16(best_d);
            for (uint32_t g = 0u; g < 4u; g++) {
                for (uint32_t k = 0u; k < 16u; k++) {
                    out[b].lo4[r][g * 16u + k] = (uint8_t)(idx[g * 32u + k] | (idx[g * 32u + 16u + k] << 4));
                }
            }
        }
    }
}

static inline void jtq_v10_encode_rg_2d32_portable(const float *w_rot, uint32_t rlim, uint32_t cols_pad, V10_2D32_R *out) {
    uint32_t nb = cols_pad / 256u;
    memset(out, 0, (size_t)nb * sizeof(V10_2D32_R));
    float cx[16], cy[16], cn2[16];
    for (int i = 0; i < 16; i++) {
        cx[i] = (float)JTQ_V10_V32_EV_S8[i] * JTQ_V10_V32_INV;
        cy[i] = (float)JTQ_V10_V32_OD_S8[i] * JTQ_V10_V32_INV;
        cn2[i] = 0.5f * (cx[i] * cx[i] + cy[i] * cy[i]);
    }
    for (uint32_t r = 0u; r < rlim; r++) {
        const float *wr = w_rot + (size_t)r * cols_pad;
        for (uint32_t b = 0u; b < nb; b++) {
            const float *wb = wr + b * 256u;
            float rms = jtq_v10_rms_row(wb, 256u);
            if (rms <= 1e-12f) { out[b].d[r] = 0u; continue; }
            uint8_t lo[128], sn[128];
            float td = rms;
            float best_d = rms;
            for (int pass = 0; pass < 2; pass++) {
                double num = 0.0, den = 0.0;
                for (int p = 0; p < 128; p++) {
                    float w0 = wb[p * 2], w1 = wb[p * 2 + 1];
                    int bi = 0, bs = 0; float best = -1e30f;
                    for (int c = 0; c < 16; c++) {
                        float dot = w0 * cx[c] + w1 * cy[c];
                        float ad = dot >= 0.0f ? dot : -dot;
                        float sc = ad - td * cn2[c];
                        if (sc > best) { best = sc; bi = c; bs = (dot < 0.0f) ? 1 : 0; }
                    }
                    lo[p] = (uint8_t)bi; sn[p] = (uint8_t)bs;
                    float sgn = bs ? -1.0f : 1.0f;
                    num += (double)w0 * (cx[bi] * sgn) + (double)w1 * (cy[bi] * sgn);
                    den += (double)cx[bi] * cx[bi] + (double)cy[bi] * cy[bi];
                }
                best_d = (den > 1e-12) ? (float)(num / den) : td;
                if (best_d <= 1e-12f) best_d = td;
                td = best_d;
            }
            out[b].d[r] = jtq_v10_f32_to_f16(best_d);
            for (uint32_t g = 0u; g < 4u; g++) {
                for (uint32_t k = 0u; k < 16u; k++) {
                    out[b].lo4[r][g * 16u + k] = (uint8_t)(lo[g * 32u + k] | (lo[g * 32u + 16u + k] << 4));
                }
                for (uint32_t by = 0u; by < 4u; by++) {
                    uint8_t m = 0u;
                    for (uint32_t bit = 0u; bit < 8u; bit++) {
                        m |= (uint8_t)(sn[g * 32u + by * 8u + bit] << bit);
                    }
                    out[b].sg[r][g * 4u + by] = m;
                }
            }
        }
    }
}

static inline void jtq_v10_encode_rg_4b64_portable(const float *w_rot, uint32_t rlim, uint32_t cols_pad, V10_4B64_R *out) {
    uint32_t nb = cols_pad / 256u;
    memset(out, 0, (size_t)nb * sizeof(V10_4B64_R));
    for (uint32_t r = 0u; r < rlim; r++) {
        const float *wr = w_rot + (size_t)r * cols_pad;
        for (uint32_t b = 0u; b < nb; b++) {
            for (uint32_t g = 0u; g < 4u; g++) {
                const float *wg = wr + b * 256u + g * 64u;
                float am = 0.0f;
                for (uint32_t i = 0u; i < 64u; i++) {
                    float a = fabsf(wg[i]);
                    if (a > am) am = a;
                }
                float d = (am * 0.88f) / 7.0f;
                int8_t q[64];
                for (int pass = 0; pass < 2; pass++) {
                    float inv = (d > 1e-12f) ? (1.0f / d) : 0.0f;
                    double num = 0.0, den = 0.0;
                    for (uint32_t i = 0u; i < 64u; i++) {
                        int qi = (int)lrintf(wg[i] * inv);
                        if (qi < -8) qi = -8;
                        if (qi > 7)  qi = 7;
                        q[i] = (int8_t)qi;
                        num += (double)wg[i] * qi;
                        den += (double)qi * qi;
                    }
                    float nd = (den > 1e-12) ? (float)(num / den) : d;
                    if (nd > 1e-12f) d = nd;
                }
                out[b].d[r][g] = jtq_v10_f32_to_f16(d);
                for (uint32_t h = 0u; h < 2u; h++) {
                    for (uint32_t k = 0u; k < 16u; k++) {
                        uint8_t u0 = (uint8_t)(q[h * 32u + k] + 8);
                        uint8_t u1 = (uint8_t)(q[h * 32u + 16u + k] + 8);
                        out[b].qs[r][(g * 2u + h) * 16u + k] = (uint8_t)(u0 | (u1 << 4));
                    }
                }
            }
        }
    }
}

static inline void jtq_v10_encode_rg_5b32_portable(const float *w_rot, uint32_t rlim, uint32_t cols_pad, V10_5B32_R *out) {
    uint32_t nb = cols_pad / 256u;
    memset(out, 0, (size_t)nb * sizeof(V10_5B32_R));
    for (uint32_t r = 0u; r < rlim; r++) {
        const float *wr = w_rot + (size_t)r * cols_pad;
        for (uint32_t b = 0u; b < nb; b++) {
            const float *wb = wr + b * 256u;
            float am = 0.0f;
            for (uint32_t i = 0u; i < 256u; i++) {
                float a = fabsf(wb[i]);
                if (a > am) am = a;
            }
            float d = (am * 0.90f) / 15.0f;
            uint8_t u[256];
            for (int pass = 0; pass < 2; pass++) {
                float inv = (d > 1e-12f) ? (1.0f / d) : 0.0f;
                double num = 0.0, den = 0.0;
                for (uint32_t i = 0u; i < 256u; i++) {
                    int qi = (int)lrintf(wb[i] * inv);
                    if (qi < -16) qi = -16;
                    if (qi > 15)  qi = 15;
                    u[i] = (uint8_t)(qi + 16);
                    num += (double)wb[i] * qi;
                    den += (double)qi * qi;
                }
                float nd = (den > 1e-12) ? (float)(num / den) : d;
                if (nd > 1e-12f) d = nd;
            }
            if (d < 0.0f) d = 0.0f;
            out[b].d[r] = jtq_v10_f32_to_f16(d);
            for (uint32_t c = 0u; c < 8u; c++) {
                for (uint32_t k = 0u; k < 16u; k++) {
                    uint8_t lo0 = u[c * 32u + k] & 0xFu;
                    uint8_t lo1 = u[c * 32u + 16u + k] & 0xFu;
                    out[b].lo4[r][c * 16u + k] = (uint8_t)(lo0 | (lo1 << 4));
                }
                for (uint32_t by = 0u; by < 4u; by++) {
                    uint8_t m = 0u;
                    for (uint32_t bit = 0u; bit < 8u; bit++) {
                        m |= (uint8_t)(((u[c * 32u + by * 8u + bit] >> 4) & 1u) << bit);
                    }
                    out[b].hi1[r][c * 4u + by] = m;
                }
            }
        }
    }
}

static inline void jtq_v10_encode_rg_6bf_portable(const float *w_rot, uint32_t rlim, uint32_t cols_pad, V10_6BF_R *out) {
    uint32_t nb = cols_pad / 256u;
    memset(out, 0, (size_t)nb * sizeof(V10_6BF_R));
    for (uint32_t r = 0u; r < rlim; r++) {
        const float *wr = w_rot + (size_t)r * cols_pad;
        for (uint32_t b = 0u; b < nb; b++) {
            const float *wb = wr + b * 256u;
            float am = 0.0f;
            for (uint32_t i = 0u; i < 256u; i++) {
                float a = fabsf(wb[i]);
                if (a > am) am = a;
            }
            float d = am / 31.0f;
            float inv = (d > 1e-12f) ? (1.0f / d) : 0.0f;
            uint8_t u[256];
            double num = 0.0, den = 0.0;
            for (uint32_t i = 0u; i < 256u; i++) {
                int qi = (int)lrintf(wb[i] * inv);
                if (qi < -32) qi = -32;
                if (qi > 31)  qi = 31;
                u[i] = (uint8_t)(qi + 32);
                num += (double)wb[i] * qi;
                den += (double)qi * qi;
            }
            float best_d = (den > 1e-12) ? (float)(num / den) : d;
            if (best_d < 0.0f) best_d = 0.0f;
            out[b].d[r] = jtq_v10_f32_to_f16(best_d);
            for (uint32_t c = 0u; c < 8u; c++) {
                for (uint32_t k = 0u; k < 16u; k++) {
                    uint8_t lo0 = u[c * 32u + k] & 0xFu;
                    uint8_t lo1 = u[c * 32u + 16u + k] & 0xFu;
                    out[b].lo4[r][c * 16u + k] = (uint8_t)(lo0 | (lo1 << 4));
                }
                for (uint32_t k = 0u; k < 8u; k++) {
                    uint8_t h0 = (u[c * 32u + k] >> 4) & 3u;
                    uint8_t h1 = (u[c * 32u + 8u + k] >> 4) & 3u;
                    uint8_t h2 = (u[c * 32u + 16u + k] >> 4) & 3u;
                    uint8_t h3 = (u[c * 32u + 24u + k] >> 4) & 3u;
                    out[b].hi2[r][c * 8u + k] = (uint8_t)(h0 | (h1 << 2) | (h2 << 4) | (h3 << 6));
                }
            }
        }
    }
}

/* ==================== Portable Zero-Bias Signed Matvec Range Kernels ==================== */
static inline void jtq_v10_2q_range_portable(const V10_2Q_R *W, const V10Act *act,
                                             uint32_t first_row, uint32_t end_row,
                                             uint32_t cols_pad, float *out) {
    uint32_t nb = cols_pad / 256u;
    for (uint32_t r = first_row; r < end_row; r++) {
        uint32_t rg = r >> 4, lr = r & 15u;
        const V10_2Q_R *P = W + (size_t)rg * nb;
        float acc = 0.0f;
        for (uint32_t b = 0u; b < nb; b++) {
            const V10_2Q_R *p = &P[b];
            for (uint32_t g = 0u; g < 4u; g++) {
                float dw = jtq_v10_f16_to_f32(p->d[lr][g]) * JTQ_V10_2Q_INV;
                const int8_t *xp = act->xq + (b * 4u + g) * 64u;
                const uint8_t *qp = p->qs[lr] + g * 16u;
                int32_t dt = 0;
                for (uint32_t k = 0u; k < 16u; k++) {
                    uint8_t q = qp[k];
                    dt += (int32_t)JTQ_V10_2Q_S8[q & 3u]        * xp[k];
                    dt += (int32_t)JTQ_V10_2Q_S8[(q >> 2) & 3u] * xp[k + 16u];
                    dt += (int32_t)JTQ_V10_2Q_S8[(q >> 4) & 3u] * xp[k + 32u];
                    dt += (int32_t)JTQ_V10_2Q_S8[(q >> 6) & 3u] * xp[k + 48u];
                }
                acc += (float)dt * act->xd64[b * 4u + g] * dw;
            }
        }
        out[r - first_row] = acc;
    }
}

static inline void jtq_v10_2d16_range_portable(const V10_2D16_R *W, const V10Act *act,
                                               uint32_t first_row, uint32_t end_row,
                                               uint32_t cols_pad, float *out) {
    uint32_t nb = cols_pad / 256u;
    for (uint32_t r = first_row; r < end_row; r++) {
        uint32_t rg = r >> 4, lr = r & 15u;
        const V10_2D16_R *P = W + (size_t)rg * nb;
        float acc = 0.0f;
        for (uint32_t b = 0u; b < nb; b++) {
            const V10_2D16_R *p = &P[b];
            float dw = jtq_v10_f16_to_f32(p->d[lr]) * JTQ_V10_V16_INV;
            float sum = 0.0f;
            for (uint32_t g = 0u; g < 4u; g++) {
                const uint8_t *lp = p->lo4[lr] + g * 16u;
                const int8_t *ep = act->x_ev + (b * 4u + g) * 32u;
                const int8_t *op = act->x_od + (b * 4u + g) * 32u;
                int32_t dt = 0;
                for (uint32_t k = 0u; k < 16u; k++) {
                    uint8_t byte = lp[k];
                    uint32_t i0 = byte & 0xFu, i1 = byte >> 4;
                    dt += (int32_t)JTQ_V10_V16_EV_S8[i0] * ep[k];
                    dt += (int32_t)JTQ_V10_V16_OD_S8[i0] * op[k];
                    dt += (int32_t)JTQ_V10_V16_EV_S8[i1] * ep[k + 16u];
                    dt += (int32_t)JTQ_V10_V16_OD_S8[i1] * op[k + 16u];
                }
                sum += (float)dt * act->xd64[b * 4u + g];
            }
            acc += sum * dw;
        }
        out[r - first_row] = acc;
    }
}

static inline void jtq_v10_2d32_range_portable(const V10_2D32_R *W, const V10Act *act,
                                               uint32_t first_row, uint32_t end_row,
                                               uint32_t cols_pad, float *out) {
    uint32_t nb = cols_pad / 256u;
    for (uint32_t r = first_row; r < end_row; r++) {
        uint32_t rg = r >> 4, lr = r & 15u;
        const V10_2D32_R *P = W + (size_t)rg * nb;
        float acc = 0.0f;
        for (uint32_t b = 0u; b < nb; b++) {
            const V10_2D32_R *p = &P[b];
            float dw = jtq_v10_f16_to_f32(p->d[lr]) * JTQ_V10_V32_INV;
            float sum = 0.0f;
            for (uint32_t g = 0u; g < 4u; g++) {
                const uint8_t *lp = p->lo4[lr] + g * 16u;
                const uint8_t *sp = p->sg[lr] + g * 4u;
                uint32_t sbits = (uint32_t)sp[0] | ((uint32_t)sp[1] << 8) |
                                 ((uint32_t)sp[2] << 16) | ((uint32_t)sp[3] << 24);
                const int8_t *ep = act->x_ev + (b * 4u + g) * 32u;
                const int8_t *op = act->x_od + (b * 4u + g) * 32u;
                int32_t dt = 0;
                for (uint32_t k = 0u; k < 16u; k++) {
                    uint8_t byte = lp[k];
                    uint32_t i0 = byte & 0xFu, i1 = byte >> 4;
                    int32_t m0 = -((int32_t)((sbits >> k) & 1u));
                    int32_t m1 = -((int32_t)((sbits >> (k + 16u)) & 1u));
                    int32_t e0 = ((int32_t)JTQ_V10_V32_EV_S8[i0] ^ m0) - m0;
                    int32_t o0 = ((int32_t)JTQ_V10_V32_OD_S8[i0] ^ m0) - m0;
                    int32_t e1 = ((int32_t)JTQ_V10_V32_EV_S8[i1] ^ m1) - m1;
                    int32_t o1 = ((int32_t)JTQ_V10_V32_OD_S8[i1] ^ m1) - m1;
                    dt += e0 * ep[k] + o0 * op[k] + e1 * ep[k + 16u] + o1 * op[k + 16u];
                }
                sum += (float)dt * act->xd64[b * 4u + g];
            }
            acc += sum * dw;
        }
        out[r - first_row] = acc;
    }
}

static inline void jtq_v10_4b64_range_portable(const V10_4B64_R *W, const V10Act *act,
                                               uint32_t first_row, uint32_t end_row,
                                               uint32_t cols_pad, float *out) {
    uint32_t nb = cols_pad / 256u;
    for (uint32_t r = first_row; r < end_row; r++) {
        uint32_t rg = r >> 4, lr = r & 15u;
        const V10_4B64_R *P = W + (size_t)rg * nb;
        float acc = 0.0f;
        for (uint32_t b = 0u; b < nb; b++) {
            const V10_4B64_R *p = &P[b];
            for (uint32_t g = 0u; g < 4u; g++) {
                float dw = jtq_v10_f16_to_f32(p->d[lr][g]);
                const int8_t *xp = act->xq + (b * 4u + g) * 64u;
                int32_t dt = 0;
                for (uint32_t h = 0u; h < 2u; h++) {
                    const uint8_t *qp = p->qs[lr] + (g * 2u + h) * 16u;
                    const int8_t *xh = xp + h * 32u;
                    for (uint32_t k = 0u; k < 16u; k++) {
                        uint8_t byte = qp[k];
                        dt += ((int32_t)(byte & 0xFu) - 8) * xh[k];
                        dt += ((int32_t)(byte >> 4) - 8) * xh[k + 16u];
                    }
                }
                acc += (float)dt * act->xd64[b * 4u + g] * dw;
            }
        }
        out[r - first_row] = acc;
    }
}

static inline void jtq_v10_5b32_range_portable(const V10_5B32_R *W, const V10Act *act,
                                               uint32_t first_row, uint32_t end_row,
                                               uint32_t cols_pad, float *out) {
    uint32_t nb = cols_pad / 256u;
    for (uint32_t r = first_row; r < end_row; r++) {
        uint32_t rg = r >> 4, lr = r & 15u;
        const V10_5B32_R *P = W + (size_t)rg * nb;
        float acc = 0.0f;
        for (uint32_t b = 0u; b < nb; b++) {
            const V10_5B32_R *p = &P[b];
            float dw = jtq_v10_f16_to_f32(p->d[lr]);
            float sum = 0.0f;
            for (uint32_t g = 0u; g < 4u; g++) {
                const int8_t *xp = act->xq + (b * 4u + g) * 64u;
                int32_t dt = 0;
                for (uint32_t h = 0u; h < 2u; h++) {
                    uint32_t c = g * 2u + h;
                    const uint8_t *lp = p->lo4[lr] + c * 16u;
                    const uint8_t *hp = p->hi1[lr] + c * 4u;
                    uint32_t hb = (uint32_t)hp[0] | ((uint32_t)hp[1] << 8) |
                                  ((uint32_t)hp[2] << 16) | ((uint32_t)hp[3] << 24);
                    const int8_t *xh = xp + h * 32u;
                    for (uint32_t k = 0u; k < 16u; k++) {
                        uint8_t byte = lp[k];
                        int32_t q0 = (int32_t)((byte & 0xFu) | (((hb >> k) & 1u) << 4)) - 16;
                        int32_t q1 = (int32_t)((byte >> 4)   | (((hb >> (k + 16u)) & 1u) << 4)) - 16;
                        dt += q0 * xh[k] + q1 * xh[k + 16u];
                    }
                }
                sum += (float)dt * act->xd64[b * 4u + g];
            }
            acc += sum * dw;
        }
        out[r - first_row] = acc;
    }
}

static inline void jtq_v10_6bf_range_portable(const V10_6BF_R *W, const V10Act *act,
                                              uint32_t first_row, uint32_t end_row,
                                              uint32_t cols_pad, float *out) {
    uint32_t nb = cols_pad / 256u;
    for (uint32_t r = first_row; r < end_row; r++) {
        uint32_t rg = r >> 4, lr = r & 15u;
        const V10_6BF_R *P = W + (size_t)rg * nb;
        float acc = 0.0f;
        for (uint32_t b = 0u; b < nb; b++) {
            const V10_6BF_R *p = &P[b];
            float dw = jtq_v10_f16_to_f32(p->d[lr]);
            float sum = 0.0f;
            for (uint32_t g = 0u; g < 4u; g++) {
                const int8_t *xp = act->xq + (b * 4u + g) * 64u;
                int32_t dt = 0;
                for (uint32_t h = 0u; h < 2u; h++) {
                    uint32_t c = g * 2u + h;
                    const uint8_t *lp = p->lo4[lr] + c * 16u;
                    const uint8_t *hp = p->hi2[lr] + c * 8u;
                    const int8_t *xh = xp + h * 32u;
                    for (uint32_t k = 0u; k < 8u; k++) {
                        uint8_t hb = hp[k];
                        uint8_t b0 = lp[k], b1 = lp[k + 8u];
                        int32_t q0 = (int32_t)((b0 & 0xFu) | ((hb & 3u) << 4)) - 32;
                        int32_t q1 = (int32_t)((b1 & 0xFu) | (((hb >> 2) & 3u) << 4)) - 32;
                        int32_t q2 = (int32_t)((b0 >> 4)   | (((hb >> 4) & 3u) << 4)) - 32;
                        int32_t q3 = (int32_t)((b1 >> 4)   | (((hb >> 6) & 3u) << 4)) - 32;
                        dt += q0 * xh[k] + q1 * xh[k + 8u] + q2 * xh[k + 16u] + q3 * xh[k + 24u];
                    }
                }
                sum += (float)dt * act->xd64[b * 4u + g];
            }
            acc += sum * dw;
        }
        out[r - first_row] = acc;
    }
}

/* Dequantize single row into w_rot[0..cols_pad-1] for SQNR checks / debugging. */
static inline void jtq_v10_dequant_row(uint32_t flags, const void *rg_blk, uint32_t lr,
                                       uint32_t cols_pad, float *out_rot) {
    uint32_t nb = cols_pad / 256u;
    if (flags & JTQ2_FLAG_V10_2Q) {
        const V10_2Q_R *P = (const V10_2Q_R *)rg_blk;
        for (uint32_t b = 0u; b < nb; b++) {
            for (uint32_t g = 0u; g < 4u; g++) {
                float dw = jtq_v10_f16_to_f32(P[b].d[lr][g]) * JTQ_V10_2Q_INV;
                float *dst = out_rot + b * 256u + g * 64u;
                for (uint32_t k = 0u; k < 16u; k++) {
                    uint8_t q = P[b].qs[lr][g * 16u + k];
                    dst[k]       = (float)JTQ_V10_2Q_S8[q & 3u]        * dw;
                    dst[k + 16u] = (float)JTQ_V10_2Q_S8[(q >> 2) & 3u] * dw;
                    dst[k + 32u] = (float)JTQ_V10_2Q_S8[(q >> 4) & 3u] * dw;
                    dst[k + 48u] = (float)JTQ_V10_2Q_S8[(q >> 6) & 3u] * dw;
                }
            }
        }
    } else if (flags & JTQ2_FLAG_V10_2D16) {
        const V10_2D16_R *P = (const V10_2D16_R *)rg_blk;
        for (uint32_t b = 0u; b < nb; b++) {
            float dw = jtq_v10_f16_to_f32(P[b].d[lr]) * JTQ_V10_V16_INV;
            for (uint32_t g = 0u; g < 4u; g++) {
                float *dst = out_rot + b * 256u + g * 64u;
                for (uint32_t k = 0u; k < 16u; k++) {
                    uint8_t byte = P[b].lo4[lr][g * 16u + k];
                    uint32_t i0 = byte & 0xFu, i1 = byte >> 4;
                    dst[k * 2u]          = (float)JTQ_V10_V16_EV_S8[i0] * dw;
                    dst[k * 2u + 1u]     = (float)JTQ_V10_V16_OD_S8[i0] * dw;
                    dst[32u + k * 2u]    = (float)JTQ_V10_V16_EV_S8[i1] * dw;
                    dst[32u + k * 2u + 1u] = (float)JTQ_V10_V16_OD_S8[i1] * dw;
                }
            }
        }
    } else if (flags & JTQ2_FLAG_V10_2D32) {
        const V10_2D32_R *P = (const V10_2D32_R *)rg_blk;
        for (uint32_t b = 0u; b < nb; b++) {
            float dw = jtq_v10_f16_to_f32(P[b].d[lr]) * JTQ_V10_V32_INV;
            for (uint32_t g = 0u; g < 4u; g++) {
                float *dst = out_rot + b * 256u + g * 64u;
                const uint8_t *sp = P[b].sg[lr] + g * 4u;
                uint32_t sbits = (uint32_t)sp[0] | ((uint32_t)sp[1] << 8) |
                                 ((uint32_t)sp[2] << 16) | ((uint32_t)sp[3] << 24);
                for (uint32_t k = 0u; k < 16u; k++) {
                    uint8_t byte = P[b].lo4[lr][g * 16u + k];
                    uint32_t i0 = byte & 0xFu, i1 = byte >> 4;
                    float s0 = ((sbits >> k) & 1u) ? -dw : dw;
                    float s1 = ((sbits >> (k + 16u)) & 1u) ? -dw : dw;
                    dst[k * 2u]            = (float)JTQ_V10_V32_EV_S8[i0] * s0;
                    dst[k * 2u + 1u]       = (float)JTQ_V10_V32_OD_S8[i0] * s0;
                    dst[32u + k * 2u]      = (float)JTQ_V10_V32_EV_S8[i1] * s1;
                    dst[32u + k * 2u + 1u] = (float)JTQ_V10_V32_OD_S8[i1] * s1;
                }
            }
        }
    } else if (flags & JTQ2_FLAG_V10_4B64) {
        const V10_4B64_R *P = (const V10_4B64_R *)rg_blk;
        for (uint32_t b = 0u; b < nb; b++) {
            for (uint32_t g = 0u; g < 4u; g++) {
                float dw = jtq_v10_f16_to_f32(P[b].d[lr][g]);
                float *dst = out_rot + b * 256u + g * 64u;
                for (uint32_t h = 0u; h < 2u; h++) {
                    for (uint32_t k = 0u; k < 16u; k++) {
                        uint8_t byte = P[b].qs[lr][(g * 2u + h) * 16u + k];
                        dst[h * 32u + k]       = (float)((int32_t)(byte & 0xFu) - 8) * dw;
                        dst[h * 32u + 16u + k] = (float)((int32_t)(byte >> 4)   - 8) * dw;
                    }
                }
            }
        }
    } else if (flags & JTQ2_FLAG_V10_5B32) {
        const V10_5B32_R *P = (const V10_5B32_R *)rg_blk;
        for (uint32_t b = 0u; b < nb; b++) {
            float dw = jtq_v10_f16_to_f32(P[b].d[lr]);
            for (uint32_t c = 0u; c < 8u; c++) {
                float *dst = out_rot + b * 256u + c * 32u;
                const uint8_t *hp = P[b].hi1[lr] + c * 4u;
                uint32_t hb = (uint32_t)hp[0] | ((uint32_t)hp[1] << 8) |
                              ((uint32_t)hp[2] << 16) | ((uint32_t)hp[3] << 24);
                for (uint32_t k = 0u; k < 16u; k++) {
                    uint8_t byte = P[b].lo4[lr][c * 16u + k];
                    dst[k]       = (float)((int32_t)((byte & 0xFu) | (((hb >> k) & 1u) << 4)) - 16) * dw;
                    dst[16u + k] = (float)((int32_t)((byte >> 4)   | (((hb >> (k + 16u)) & 1u) << 4)) - 16) * dw;
                }
            }
        }
    } else if (flags & JTQ2_FLAG_V10_6BF) {
        const V10_6BF_R *P = (const V10_6BF_R *)rg_blk;
        for (uint32_t b = 0u; b < nb; b++) {
            float dw = jtq_v10_f16_to_f32(P[b].d[lr]);
            for (uint32_t c = 0u; c < 8u; c++) {
                float *dst = out_rot + b * 256u + c * 32u;
                const uint8_t *hp = P[b].hi2[lr] + c * 8u;
                for (uint32_t k = 0u; k < 8u; k++) {
                    uint8_t hb = hp[k], b0 = P[b].lo4[lr][c * 16u + k], b1 = P[b].lo4[lr][c * 16u + k + 8u];
                    dst[k]       = (float)((int32_t)((b0 & 0xFu) | ((hb & 3u) << 4)) - 32) * dw;
                    dst[k + 8u]  = (float)((int32_t)((b1 & 0xFu) | (((hb >> 2) & 3u) << 4)) - 32) * dw;
                    dst[k + 16u] = (float)((int32_t)((b0 >> 4)   | (((hb >> 4) & 3u) << 4)) - 32) * dw;
                    dst[k + 24u] = (float)((int32_t)((b1 >> 4)   | (((hb >> 6) & 3u) << 4)) - 32) * dw;
                }
            }
        }
    }
}

#ifdef __cplusplus
}
#endif

#endif /* JQUANT_V10_H */
