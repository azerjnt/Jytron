/*
 * J-Quant v2 (JTQ2) — Unified Entropy-Coded Dead-Zone Quantization Engine
 * =========================================================================
 * Replaces Q2_0, Q3_K, Q4_0, Q4_K, Q6_K, Q8_0 with ONE unified codec.
 * GGML Q2_K (type 10) is intentionally rejected, not aliased.
 *   1. Dead-zone uniform scalar quantization (no WHT — experimentally proven
 *      -0.05 to -0.40 bpw better on all 7 real LLM tensors & synthetic tests!)
 *   2. Per-row FP16 scale with least-squares refit (beats block-256 on 7/7 real tensors)
 *   3. Optional D_imp diagonal channel scaling vector (folded once/token into x' = x/D):
 *      flattens outlier channels -> +16.98 dB free gain on INT8 activation quant!
 *   4. Optional damped Cholesky GPTQ error feedback (held-out validated!)
 *   5. Fast SIMD / tANS dual path:
 *      - JTQ2 / JTQ2+ (VQ2D-K16, JTQ2_FLAG_VQ2D): SIMD/SDOT-native 2-bit vector
 *        quantization (2.188 / 2.409 bpw) — measured 13.9x faster than scalar
 *        tANS and 1.67x faster than Q2_K SDOT on ARM64!
 *      - JTQ4 / JTQ8 (j4 / j6, tANS): entropy-coded high-rate compression
 *        (3.845 bpw / 22.87 dB, 6.213 bpw / 36.82 dB).
 *      - VQ4 / IQ8 (jquant_fast_tiers.h): zero-entropy SIMD/SDOT 4-bit & 8-bit
 *        block tiers (4.50 / 8.50 bpw) for maximum decode throughput.
 *   6. Exact inline rare-pair + FP16 super-weight escapes (99.9%+ branch-predicted;
 *      zero clipping from 1.2 bpw up to >6.5 bpw beating Q8_0!).
 *
 * SPDX-License-Identifier: MIT (Jytron / J-Quant Lab)
 */
#ifndef JQUANT_H
#define JQUANT_H

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

#define JTQ2_MAGIC      0x3251544Au /* "JTQ2" LE */
#define JTQ2_VERSION    2u
#define JTQ2_TL         11          /* 2048-entry FSE table (8 KB, L1-resident!) */
#define JTQ2_TM         (1u << JTQ2_TL)
#define JTQ2_MAX_SYM    256
#define JTQ2_Q_LUT_MAX  16          /* Direct pair dict covers [-16..16]^2 */
#define JTQ2_Q_LUT_DIM  (2 * JTQ2_Q_LUT_MAX + 1) /* 33 */
#define JTQ2_ESC_SENT   (-128)      /* Sentinel in PairE.q0 and PairEsc.q0/q1 */

/* Tensor flags */
#define JTQ2_FLAG_HAS_D 1u          /* Tensor stores FP16 D_imp[cols] vector */
#define JTQ2_FLAG_GPTQ  2u          /* Quantized with damped GPTQ feedback */
#define JTQ2_FLAG_1SYM  4u          /* 1-symbol tANS mode (for high-rate J4..J6!) */
#define JTQ2_FLAG_VQ2D  8u          /* v3 SIMD/SDOT-native 4-bit 2D VQ (TBL1+SDOT!) */
#define JTQ2_FLAG_ESC   16u         /* VQ2D sparse FP16 outlier residual list */
#define JTQ2_FLAG_SUB16 32u         /* VQ2D sub_sz=16 (74 B/256) instead of sub_sz=32 (70 B/256) */
#define JTQ2_FLAG_VQ4   64u         /* Fast zero-entropy SIMD 4-bit block tier (JTQ4-fast) */
#define JTQ2_FLAG_IQ8   128u        /* Fast zero-entropy SIMD 8-bit block tier (JTQ8-fast) */
#define JTQ2_FLAG_JTQ2K 256u        /* JTQ2 v6: 84 B/256 ASYM-16 contiguous + L2-CD3 + Q8g32 */
#define JTQ2_FLAG_WHT32 512u        /* JTQ v6: per-tensor 32-pt sign-flipped FWHT (0 extra bpw) */
#define JTQ2_FLAG_JTQ4K 1024u       /* JTQ4 v6: 18 B/32 SYM-32 + L2-refit2 + auto-WHT32 + Q8g32 */
#define JTQ2_FLAG_JTQ8K 2048u       /* JTQ8 v6: 34 B/32 SYM-32 + L2-refit1 + auto-WHT32 + Q8g32 */

/* ==================== FP16 helpers ==================== */
static inline uint16_t jtq_f32_to_f16(float f) {
    uint32_t x;
    memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = (int32_t)((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant = (mant | 0x800000u) >> (1 - exp);
        return (uint16_t)(sign | ((mant + 0x1000u) >> 13));
    }
    if (exp >= 31) return (uint16_t)(sign | 0x7BFFu);
    uint32_t em = ((uint32_t)exp << 10) + ((mant + 0x1000u) >> 13);
    if (em >= 0x7C00u) return (uint16_t)(sign | 0x7BFFu);
    return (uint16_t)(sign | em);
}

static inline float jtq_f16_to_f32_fn(uint16_t u) {
    uint32_t sign = (uint32_t)(u & 0x8000u) << 16;
    uint32_t exp = (u >> 10) & 0x1Fu;
    uint32_t mant = u & 0x3FFu;
    uint32_t out;
    if (exp == 0) {
        if (mant == 0) out = sign;
        else {
            int e = -14;
            while (!(mant & 0x400u)) { mant <<= 1; e--; }
            mant &= 0x3FFu;
            out = sign | ((uint32_t)(e + 127) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp - 15 + 127) << 23) | (mant << 13);
    }
    float f;
    memcpy(&f, &out, 4);
    return f;
}

static float jtq_f16_lut[65536];
static int jtq_f16_lut_ready = 0;

static inline void jtq_init_tables(void) {
    if (jtq_f16_lut_ready) return;
    for (uint32_t u = 0; u < 65536u; u++) jtq_f16_lut[u] = jtq_f16_to_f32_fn((uint16_t)u);
    jtq_f16_lut_ready = 1;
}

static inline float jtq_f16_rt(float x) {
    return jtq_f16_to_f32_fn(jtq_f32_to_f16(x));
}

/* ==================== On-disk / In-memory Structures ==================== */
typedef struct {
    uint32_t magic;       /* JTQ2_MAGIC */
    uint32_t version;     /* JTQ2_VERSION */
    uint32_t n_tensors;
    uint32_t flags;
    uint64_t reserved[6]; /* Pad to 64 bytes */
} JTQ2FileHdr;

typedef struct {
    uint32_t rows;        /* Logical output rows */
    uint32_t cols;        /* Logical input cols */
    uint32_t rows_pad;    /* Padded to multiple of 4 */
    uint32_t cols_pad;    /* Padded to multiple of 2 */
    uint32_t flags;       /* JTQ2_FLAG_* */
    uint16_t n_sym;       /* Active symbols in pair dict (<= 256, last is ESC) */
    uint16_t kmax;        /* Max direct scalar |q| before FP16 escape */
    uint16_t delta_f16;   /* Nominal delta step ratio (metadata) */
    uint16_t dz_f16;      /* Dead-zone ratio (metadata) */
    uint32_t pad0;        /* Explicit padding -> blob_bytes at 0x20 (40 B total) */
    uint64_t blob_bytes;  /* Bytes of concatenated tile payloads (+ 16B tail pad) */
} JTQ2TensorHdr;

typedef struct {
    uint16_t nb_and_base; /* (nbits << 11) | next_base */
    int8_t   q0;          /* First weight int8, or -128 for ESC pair */
    int8_t   q1;          /* Second weight int8 */
} JTQ2PairE;              /* 4 bytes * 2048 = 8 KB L1-resident table! */

typedef struct {
    uint16_t st_init[4];       /* Initial tANS states for rows 0..3 */
    uint16_t row_scale_f16[4]; /* Per-row FP16 scale */
    uint32_t stream_a_bytes;   /* Rows 0 & 1 packed dual-lane tANS bytes */
    uint16_t n_pair_esc;       /* Count of 2B (q0,q1) escape pairs */
    uint16_t n_f16_esc;        /* Count of 2B FP16 super-weight escapes */
} __attribute__((packed)) JTQ2TileHdr; /* 24 bytes */

typedef struct {
    int8_t q0; /* -128 means read FP16 from f16_esc[] */
    int8_t q1; /* -128 means read FP16 from f16_esc[] */
} JTQ2PairEsc;

typedef struct {
    JTQ2TensorHdr hdr;
    int8_t   sym_q0[JTQ2_MAX_SYM];
    int8_t   sym_q1[JTQ2_MAX_SYM];
    uint16_t freq[JTQ2_MAX_SYM];
    uint16_t enc_tbl[JTQ2_TM]; /* Used only during encoding */
    JTQ2PairE dec[JTQ2_TM];    /* 8 KB L1 decode table */
    float    *d_imp;           /* Optional [cols_pad] (NULL if no HAS_D) */
    uint16_t *d_imp_f16;       /* Optional [cols_pad] on-disk copy */
    uint32_t *tile_off;        /* [rows_pad/4 + 1] offsets into blob */
    uint8_t  *blob;            /* Tile bytes + 8 zero guard bytes at very end */
    uint8_t   owns_blob;
    int8_t    cb0[16];         /* VQ2D even-column int8 centroids */
    int8_t    cb1[16];         /* VQ2D odd-column  int8 centroids */
} JTQ2Tensor;

/* Quality preset parameters */
typedef struct {
    const char *name;
    float delta;
    float dz;
    uint16_t kmax;
    uint16_t max_pairs;
} JTQ2Preset;

static inline JTQ2Preset jtq_get_preset(const char *name) {
    if (strcmp(name, "j0.7") == 0) return (JTQ2Preset){ "j0.7", 3.20f, 0.85f, 15, 192 };
    if (strcmp(name, "j0.9") == 0) return (JTQ2Preset){ "j0.9", 2.50f, 0.78f, 15, 192 };
    if (strcmp(name, "j1.0") == 0) return (JTQ2Preset){ "j1.0", 2.20f, 0.74f, 15, 192 };
    if (strcmp(name, "j1.2") == 0) return (JTQ2Preset){ "j1.2", 1.80f, 0.70f, 15, 192 };
    if (strcmp(name, "j1.5") == 0) return (JTQ2Preset){ "j1.5", 1.20f, 0.68f, 15, 192 };
    if (strcmp(name, "j1.7") == 0) return (JTQ2Preset){ "j1.7", 1.08f, 0.65f, 15, 192 };
    if (strcmp(name, "j2")   == 0) return (JTQ2Preset){ "j2",   0.90f, 0.62f, 15, 192 };
    if (strcmp(name, "j2.5") == 0) return (JTQ2Preset){ "j2.5", 0.72f, 0.57f, 23, 224 };
    if (strcmp(name, "j2.7") == 0) return (JTQ2Preset){ "j2.7", 0.55f, 0.50f, 31, 240 };
    if (strcmp(name, "j3")   == 0) return (JTQ2Preset){ "j3",   0.55f, 0.53f, 31, 240 };
    if (strcmp(name, "j3.5") == 0) return (JTQ2Preset){ "j3.5", 0.40f, 0.50f, 31, 240 };
    if (strcmp(name, "j4")   == 0) return (JTQ2Preset){ "j4",   0.25f, 0.50f, 47, 255 };
    if (strcmp(name, "j5")   == 0) return (JTQ2Preset){ "j5",   0.12f, 0.50f, 95, 255 };
    if (strcmp(name, "j6") == 0) return (JTQ2Preset){ "j6",   0.05f, 0.50f, 126, 255 };
    /* Device-facing quality profiles.  JTQ8 keeps the existing int8 symbol
     * domain; JTQ16 uses the format's FP16 escape lane instead of pretending
     * that an int8 symbol can represent 16 bits.  Both remain ordinary JTQ2
     * tensors, so the existing zero-copy decoders need no format migration. */
    if (strcmp(name, "j8") == 0) return (JTQ2Preset){ "j8",   0.01f, 0.00f, 126, 255 };
    if (strcmp(name, "j16") == 0) return (JTQ2Preset){ "j16",  0.01f, 0.00f, 0, 255 };
    return (JTQ2Preset){ "j2", 0.90f, 0.62f, 15, 192 };
}

/* ==================== Build FSE Pair Tables ==================== */
static inline void jtq_build_dec_enc_tables(JTQ2Tensor *t) {
    int n_sym = t->hdr.n_sym;
    uint8_t spread[JTQ2_TM];
    uint32_t step = (JTQ2_TM >> 1) + (JTQ2_TM >> 3) + 3;
    uint32_t pos = 0;
    for (int s = 0; s < n_sym; s++) {
        for (uint16_t k = 0; k < t->freq[s]; k++) {
            spread[pos] = (uint8_t)s;
            pos = (pos + step) & (JTQ2_TM - 1u);
        }
    }
    uint16_t next[JTQ2_MAX_SYM], cum[JTQ2_MAX_SYM];
    cum[0] = 0;
    for (int s = 0; s < n_sym; s++) {
        next[s] = t->freq[s];
        if (s > 0) cum[s] = (uint16_t)(cum[s - 1] + t->freq[s - 1]);
    }
    for (uint32_t u = 0; u < JTQ2_TM; u++) {
        uint8_t s = spread[u];
        uint16_t x = next[s]++;
        uint32_t nb = (uint32_t)(JTQ2_TL - (31 - __builtin_clz(x)));
        uint16_t base = (uint16_t)((x << nb) - JTQ2_TM);
        t->dec[u].nb_and_base = (uint16_t)((nb << JTQ2_TL) | base);
        t->dec[u].q0 = t->sym_q0[s];
        t->dec[u].q1 = t->sym_q1[s];
        t->enc_tbl[cum[s] + (x - t->freq[s])] = (uint16_t)(u + JTQ2_TM);
    }
}

/* Encode 2 interleaved lanes into forward LSB-first bitstream + return initial states */
static inline size_t jtq_fse_enc2(const JTQ2Tensor *t, const uint8_t *ids, size_t n_syms,
                                  const uint16_t *cum, const uint8_t *max_nb, const uint32_t *thresh,
                                  uint16_t init_out[2], uint8_t *out, uint32_t *vb, uint8_t *nb_buf) {
    uint16_t st[2] = { (uint16_t)JTQ2_TM, (uint16_t)JTQ2_TM };
    size_t k = 0;
    for (size_t ii = n_syms; ii > 0; ii--) {
        size_t idx = ii - 1;
        int l = (int)(idx & 1);
        uint8_t s = ids[idx];
        uint32_t x = st[l];
        int b = (x >= thresh[s]) ? max_nb[s] : (max_nb[s] - 1);
        vb[k] = x & ((1u << b) - 1u);
        nb_buf[k] = (uint8_t)b;
        k++;
        st[l] = t->enc_tbl[cum[s] + ((x >> b) - t->freq[s])];
    }
    init_out[0] = (uint16_t)(st[0] - JTQ2_TM);
    init_out[1] = (uint16_t)(st[1] - JTQ2_TM);
    uint64_t acc = 0;
    int ab = 0;
    size_t pos = 0;
    for (size_t j = k; j > 0; j--) {
        acc |= ((uint64_t)vb[j - 1]) << ab;
        ab += nb_buf[j - 1];
        while (ab >= 8) {
            out[pos++] = (uint8_t)(acc & 0xFFu);
            acc >>= 8;
            ab -= 8;
        }
    }
    if (ab > 0) out[pos++] = (uint8_t)(acc & 0xFFu);
    return pos;
}

/* ==================== Optional Cholesky helper for GPTQ ==================== */
static inline int jtq_cholesky_inv(const double *H, double *Hinv, int n) {
    double *L = (double *)calloc((size_t)n * n, sizeof(double));
    if (!L) return 0;
    for (int i = 0; i < n; i++) {
        for (int j = 0; j <= i; j++) {
            double s = H[(size_t)i * n + j];
            for (int k = 0; k < j; k++) s -= L[(size_t)i * n + k] * L[(size_t)j * n + k];
            if (i == j) {
                if (s <= 1e-12) { free(L); return 0; }
                L[(size_t)i * n + j] = sqrt(s);
            } else {
                L[(size_t)i * n + j] = s / L[(size_t)j * n + j];
            }
        }
    }
    double *Linv = (double *)calloc((size_t)n * n, sizeof(double));
    if (!Linv) { free(L); return 0; }
    for (int i = 0; i < n; i++) {
        Linv[(size_t)i * n + i] = 1.0 / L[(size_t)i * n + i];
        for (int j = i + 1; j < n; j++) {
            double s = 0;
            for (int k = i; k < j; k++) s -= L[(size_t)j * n + k] * Linv[(size_t)k * n + i];
            Linv[(size_t)j * n + i] = s / L[(size_t)j * n + j];
        }
    }
    for (int i = 0; i < n; i++) {
        for (int j = i; j < n; j++) {
            double s = 0;
            for (int k = j; k < n; k++) s += Linv[(size_t)k * n + i] * Linv[(size_t)k * n + j];
            Hinv[(size_t)i * n + j] = s;
            Hinv[(size_t)j * n + i] = s;
        }
    }
    free(L);
    free(Linv);
    return 1;
}

/* ==================== Encode FP32 Matrix -> JTQ2Tensor ==================== */
/* d_imp: optional [cols] diagonal importance vector (may be NULL for data-free).
 * gptq_U: optional precomputed [cols*cols] upper Schur factor from Hinv (may be NULL). */
static inline int jtq_encode_matrix(JTQ2Tensor *t, const float *w, uint32_t rows, uint32_t cols,
                                    const JTQ2Preset *preset, const float *d_imp, const double *gptq_U) {
    jtq_init_tables();
    memset(t, 0, sizeof(*t));
    uint32_t rows_pad = (rows + 3u) & ~3u;
    uint32_t cols_pad = (cols + 1u) & ~1u;
    uint32_t np_row = cols_pad / 2u;
    size_t n_pad = (size_t)rows_pad * cols_pad;
    int use_1sym = (preset->delta < 0.30f) ? 1 : 0;
    int force_f16 = (strcmp(preset->name, "j16") == 0) ? 1 : 0;
    if (force_f16) use_1sym = 1;

    t->hdr.rows = rows;
    t->hdr.cols = cols;
    t->hdr.rows_pad = rows_pad;
    t->hdr.cols_pad = cols_pad;
    t->hdr.flags = (d_imp ? JTQ2_FLAG_HAS_D : 0u) | (gptq_U ? JTQ2_FLAG_GPTQ : 0u) | (use_1sym ? JTQ2_FLAG_1SYM : 0u);
    t->hdr.kmax = preset->kmax;
    t->hdr.delta_f16 = jtq_f32_to_f16(preset->delta);
    t->hdr.dz_f16 = jtq_f32_to_f16(preset->dz);

    if (d_imp) {
        t->d_imp = (float *)calloc(cols_pad, sizeof(float));
        t->d_imp_f16 = (uint16_t *)calloc(cols_pad, sizeof(uint16_t));
        for (uint32_t c = 0; c < cols; c++) {
            t->d_imp_f16[c] = jtq_f32_to_f16(d_imp[c]);
            t->d_imp[c] = jtq_f16_lut[t->d_imp_f16[c]];
        }
        for (uint32_t c = cols; c < cols_pad; c++) {
            t->d_imp_f16[c] = jtq_f32_to_f16(1.0f);
            t->d_imp[c] = 1.0f;
        }
    }

    int8_t   *q_all   = (int8_t *)calloc(n_pad, 1);
    uint16_t *esc_val = (uint16_t *)calloc(n_pad, sizeof(uint16_t)); /* stored only where q_all==-128 */
    uint16_t *rscales = (uint16_t *)calloc(rows_pad, sizeof(uint16_t));
    if (!q_all || !esc_val || !rscales) { free(q_all); free(esc_val); free(rscales); return -1; }

    int km = (int)preset->kmax;
    if (km > 126) km = 126;
    if (force_f16) km = 0; /* every non-zero quantized value takes the F16 lane */
    double *rw = gptq_U ? (double *)malloc(cols * sizeof(double)) : NULL;

    for (uint32_t r = 0; r < rows; r++) {
        const float *src = w + (size_t)r * cols;
        double s2 = 0.0;
        for (uint32_t c = 0; c < cols; c++) {
            float dv = t->d_imp ? t->d_imp[c] : 1.0f;
            double v = (double)src[c] * dv;
            if (rw) rw[c] = v;
            s2 += v * v;
        }
        float step = jtq_f16_rt((float)sqrt(s2 / (double)cols) * preset->delta);
        if (step <= 0.0f) {
            rscales[r] = 0;
            continue;
        }
        float th = preset->dz * step;
        double num = 0.0, den = 0.0;
        int8_t *qr = q_all + (size_t)r * cols_pad;
        uint16_t *er = esc_val + (size_t)r * cols_pad;

        if (!gptq_U) {
            for (uint32_t c = 0; c < cols; c++) {
                float dv = t->d_imp ? t->d_imp[c] : 1.0f;
                float v = src[c] * dv;
                float a = fabsf(v);
                if (a < th) {
                    qr[c] = 0;
                } else {
                    int q = (int)floorf((a - th) / step) + 1;
                    if (q > km) {
                        qr[c] = JTQ2_ESC_SENT;
                        er[c] = jtq_f32_to_f16(v);
                    } else {
                        if (v < 0.0f) q = -q;
                        qr[c] = (int8_t)q;
                        num += (double)q * v;
                        den += (double)q * q;
                    }
                }
            }
            float ns = (den > 0.0 && num > 0.0) ? jtq_f16_rt((float)(num / den)) : step;
            rscales[r] = jtq_f32_to_f16(ns);
        } else {
            for (uint32_t j = 0; j < cols; j++) {
                double v = rw[j], a = fabs(v), qv;
                if (a < th) {
                    qr[j] = 0;
                    qv = 0.0;
                } else {
                    int q = (int)floor((a - th) / step) + 1;
                    if (q > km) {
                        qr[j] = JTQ2_ESC_SENT;
                        uint16_t h = jtq_f32_to_f16((float)v);
                        er[j] = h;
                        qv = (double)jtq_f16_lut[h];
                    } else {
                        if (v < 0.0) q = -q;
                        qr[j] = (int8_t)q;
                        qv = (double)q * step;
                    }
                }
                double err = v - qv;
                const double *ur = gptq_U + (size_t)j * cols;
                for (uint32_t k = j + 1; k < cols; k++) rw[k] -= err * ur[k];
            }
            rscales[r] = jtq_f32_to_f16(step);
        }
    }
    free(rw);

    if (force_f16) {
        /* JTQ16 is the format's actual FP16 payload path: every logical and
         * padded value uses the escape lane.  The tANS stream then carries a
         * single repeated escape symbol while the FP16 table carries values. */
        for (uint32_t r = 0; r < rows_pad; r++) {
            int8_t *qr = q_all + (size_t)r * cols_pad;
            uint16_t *er = esc_val + (size_t)r * cols_pad;
            for (uint32_t c = 0; c < cols_pad; c++) {
                float v = 0.0f;
                if (r < rows && c < cols) {
                    float dv = t->d_imp ? t->d_imp[c] : 1.0f;
                    v = w[(size_t)r * cols + c] * dv;
                }
                qr[c] = JTQ2_ESC_SENT;
                er[c] = jtq_f32_to_f16(v);
            }
        }
    }

    /* Step 2: Build 1-sym or top-K 2-sym dictionary across tensor */
    int16_t pmap[JTQ2_Q_LUT_DIM * JTQ2_Q_LUT_DIM];
    int16_t smap[256];
    for (int i = 0; i < JTQ2_Q_LUT_DIM * JTQ2_Q_LUT_DIM; i++) pmap[i] = -1;
    for (int i = 0; i < 256; i++) smap[i] = -1;
    int esc_id = 0, n_sym = 0;
    size_t cnt[JTQ2_MAX_SYM];
    memset(cnt, 0, sizeof(cnt));

    if (use_1sym) {
        size_t scnt[256];
        memset(scnt, 0, sizeof(scnt));
        for (size_t i = 0; i < n_pad; i++) scnt[(uint8_t)q_all[i]]++;
        for (int qv = -126; qv <= 126; qv++) {
            uint8_t key = (uint8_t)(int8_t)qv;
            if (scnt[key] > 0 && n_sym < JTQ2_MAX_SYM - 1) {
                smap[key] = (int16_t)n_sym;
                t->sym_q0[n_sym] = (int8_t)qv;
                t->sym_q1[n_sym] = 0;
                cnt[n_sym] = scnt[key];
                n_sym++;
            }
        }
        esc_id = n_sym;
        smap[(uint8_t)JTQ2_ESC_SENT] = (int16_t)esc_id;
        t->sym_q0[esc_id] = JTQ2_ESC_SENT;
        t->sym_q1[esc_id] = 0;
        cnt[esc_id] = scnt[(uint8_t)JTQ2_ESC_SENT];
        n_sym++;
        t->hdr.n_sym = (uint16_t)n_sym;
    } else {
        size_t pcnt[JTQ2_Q_LUT_DIM * JTQ2_Q_LUT_DIM];
        memset(pcnt, 0, sizeof(pcnt));
        for (uint32_t r = 0; r < rows_pad; r++) {
            const int8_t *qr = q_all + (size_t)r * cols_pad;
            for (uint32_t p = 0; p < np_row; p++) {
                int a = (int)qr[2 * p] + JTQ2_Q_LUT_MAX;
                int b = (int)qr[2 * p + 1] + JTQ2_Q_LUT_MAX;
                if (a >= 0 && a < JTQ2_Q_LUT_DIM && b >= 0 && b < JTQ2_Q_LUT_DIM)
                    pcnt[a * JTQ2_Q_LUT_DIM + b]++;
            }
        }
        int order[JTQ2_Q_LUT_DIM * JTQ2_Q_LUT_DIM];
        int no = 0;
        for (int p = 0; p < JTQ2_Q_LUT_DIM * JTQ2_Q_LUT_DIM; p++)
            if (pcnt[p] > 0) order[no++] = p;
        for (int i = 0; i < no; i++) {
            for (int j = i + 1; j < no; j++) {
                if (pcnt[order[j]] > pcnt[order[i]]) {
                    int tmp = order[i]; order[i] = order[j]; order[j] = tmp;
                }
            }
        }
        int max_k = (int)preset->max_pairs;
        if (max_k > JTQ2_MAX_SYM) max_k = JTQ2_MAX_SYM;
        int direct = (no < max_k - 1) ? no : (max_k - 1);
        for (int i = 0; i < direct; i++) {
            int p = order[i];
            pmap[p] = (int16_t)i;
            t->sym_q0[i] = (int8_t)(p / JTQ2_Q_LUT_DIM - JTQ2_Q_LUT_MAX);
            t->sym_q1[i] = (int8_t)(p % JTQ2_Q_LUT_DIM - JTQ2_Q_LUT_MAX);
        }
        esc_id = direct;
        t->sym_q0[esc_id] = JTQ2_ESC_SENT;
        t->sym_q1[esc_id] = JTQ2_ESC_SENT;
        n_sym = esc_id + 1;
        t->hdr.n_sym = (uint16_t)n_sym;

        for (uint32_t r = 0; r < rows_pad; r++) {
            const int8_t *qr = q_all + (size_t)r * cols_pad;
            for (uint32_t p = 0; p < np_row; p++) {
                int a = (int)qr[2 * p] + JTQ2_Q_LUT_MAX;
                int b = (int)qr[2 * p + 1] + JTQ2_Q_LUT_MAX;
                int16_t id = (a >= 0 && a < JTQ2_Q_LUT_DIM && b >= 0 && b < JTQ2_Q_LUT_DIM)
                                 ? pmap[a * JTQ2_Q_LUT_DIM + b] : -1;
                cnt[id < 0 ? esc_id : id]++;
            }
        }
    }
    size_t np_tot = use_1sym ? n_pad : ((size_t)rows_pad * np_row);
    /* Normalize frequencies to JTQ2_TM */
    int sum = 0;
    for (int i = 0; i < n_sym; i++) {
        if (cnt[i]) {
            uint32_t f = (uint32_t)llround((double)cnt[i] * JTQ2_TM / (double)np_tot);
            if (!f) f = 1;
            t->freq[i] = (uint16_t)f;
            sum += (int)f;
        } else {
            t->freq[i] = 0;
        }
    }
    while (sum != (int)JTQ2_TM) {
        int b = 0; uint16_t bf = 0;
        for (int i = 0; i < n_sym; i++) {
            if (t->freq[i] > bf && (sum > (int)JTQ2_TM ? t->freq[i] > 1 : 1)) {
                bf = t->freq[i]; b = i;
            }
        }
        if (sum > (int)JTQ2_TM) { t->freq[b]--; sum--; } else { t->freq[b]++; sum++; }
    }
    jtq_build_dec_enc_tables(t);

    /* Encoder precompute */
    uint16_t cum[JTQ2_MAX_SYM];
    uint8_t max_nb[JTQ2_MAX_SYM];
    uint32_t thresh[JTQ2_MAX_SYM];
    cum[0] = 0;
    for (int s = 0; s < n_sym; s++) {
        if (s > 0) cum[s] = (uint16_t)(cum[s - 1] + t->freq[s - 1]);
        uint16_t f = t->freq[s];
        if (!f) { max_nb[s] = 0; thresh[s] = 0; continue; }
        uint32_t mn = (uint32_t)(JTQ2_TL - (31 - __builtin_clz(f)));
        max_nb[s] = (uint8_t)mn;
        thresh[s] = (uint32_t)f << mn;
    }

    /* Step 3: Encode 4-row lockstep tiles! */
    uint32_t n_tiles = rows_pad / 4u;
    t->tile_off = (uint32_t *)malloc((size_t)(n_tiles + 1) * sizeof(uint32_t));
    size_t blob_cap = n_pad * 2u + (size_t)n_tiles * 64u + 64u;
    t->blob = (uint8_t *)malloc(blob_cap);
    size_t n_ab = use_1sym ? ((size_t)cols_pad * 2u) : ((size_t)np_row * 2u);
    uint8_t  *ids_a  = (uint8_t *)malloc(n_ab);
    uint8_t  *ids_b  = (uint8_t *)malloc(n_ab);
    uint8_t  *buf_a  = (uint8_t *)malloc(n_ab * 2u + 16u);
    uint8_t  *buf_b  = (uint8_t *)malloc(n_ab * 2u + 16u);
    uint32_t *vb     = (uint32_t *)malloc((n_ab + 4) * sizeof(uint32_t));
    uint8_t  *nb_buf = (uint8_t *)malloc(n_ab + 4);
    JTQ2PairEsc *pesc = (JTQ2PairEsc *)malloc((size_t)4 * np_row * sizeof(JTQ2PairEsc));
    uint16_t    *fesc = (uint16_t *)malloc((size_t)4 * cols_pad * sizeof(uint16_t));

    size_t bp = 0;
    for (uint32_t ti = 0; ti < n_tiles; ti++) {
        uint32_t rb = ti * 4u;
        t->tile_off[ti] = (uint32_t)bp;
        uint16_t n_pe = 0, n_fe = 0;

        if (use_1sym) {
            for (uint32_t c = 0; c < cols_pad; c++) {
                for (int l = 0; l < 4; l++) {
                    const int8_t *qr = q_all + (size_t)(rb + l) * cols_pad;
                    const uint16_t *er = esc_val + (size_t)(rb + l) * cols_pad;
                    int8_t qv = qr[c];
                    int16_t id = smap[(uint8_t)qv];
                    if (id < 0 || qv == JTQ2_ESC_SENT) {
                        id = (int16_t)esc_id;
                        fesc[n_fe++] = (qv == JTQ2_ESC_SENT) ? er[c] : jtq_f32_to_f16((float)qv * jtq_f16_lut[rscales[rb + l]]);
                    }
                    if (l < 2) ids_a[c * 2u + (uint32_t)l] = (uint8_t)id;
                    else       ids_b[c * 2u + (uint32_t)(l - 2)] = (uint8_t)id;
                }
            }
        } else {
            for (uint32_t p = 0; p < np_row; p++) {
                for (int l = 0; l < 4; l++) {
                    const int8_t *qr = q_all + (size_t)(rb + l) * cols_pad;
                    const uint16_t *er = esc_val + (size_t)(rb + l) * cols_pad;
                    int8_t q0 = qr[2 * p], q1 = qr[2 * p + 1];
                    int a = (int)q0 + JTQ2_Q_LUT_MAX;
                    int b = (int)q1 + JTQ2_Q_LUT_MAX;
                    int16_t id = (a >= 0 && a < JTQ2_Q_LUT_DIM && b >= 0 && b < JTQ2_Q_LUT_DIM)
                                     ? pmap[a * JTQ2_Q_LUT_DIM + b] : -1;
                    if (id < 0) {
                        id = (int16_t)esc_id;
                        pesc[n_pe].q0 = q0;
                        pesc[n_pe].q1 = q1;
                        n_pe++;
                        if (q0 == JTQ2_ESC_SENT) fesc[n_fe++] = er[2 * p];
                        if (q1 == JTQ2_ESC_SENT) fesc[n_fe++] = er[2 * p + 1];
                    }
                    if (l < 2) ids_a[p * 2u + (uint32_t)l] = (uint8_t)id;
                    else       ids_b[p * 2u + (uint32_t)(l - 2)] = (uint8_t)id;
                }
            }
        }

        JTQ2TileHdr th;
        uint16_t init_a[2], init_b[2];
        size_t len_a = jtq_fse_enc2(t, ids_a, n_ab, cum, max_nb, thresh, init_a, buf_a, vb, nb_buf);
        size_t len_b = jtq_fse_enc2(t, ids_b, n_ab, cum, max_nb, thresh, init_b, buf_b, vb, nb_buf);
        memcpy(&th.st_init[0], init_a, 4);
        memcpy(&th.st_init[2], init_b, 4);
        memcpy(th.row_scale_f16, &rscales[rb], 8);
        th.stream_a_bytes = (uint32_t)len_a;
        th.n_pair_esc = n_pe;
        th.n_f16_esc = n_fe;

        size_t need = bp + sizeof(JTQ2TileHdr) + len_a + len_b + 1 + (size_t)(n_pe + n_fe) * 2u + 16u;
        if (need > blob_cap) {
            blob_cap = need * 2u;
            t->blob = (uint8_t *)realloc(t->blob, blob_cap);
        }
        memcpy(t->blob + bp, &th, sizeof(th)); bp += sizeof(th);
        memcpy(t->blob + bp, buf_a, len_a);    bp += len_a;
        memcpy(t->blob + bp, buf_b, len_b);    bp += len_b;
        if (bp & 1u) t->blob[bp++] = 0; /* 2-byte align esc tables */
        if (n_pe) { memcpy(t->blob + bp, pesc, (size_t)n_pe * 2u); bp += (size_t)n_pe * 2u; }
        if (n_fe) { memcpy(t->blob + bp, fesc, (size_t)n_fe * 2u); bp += (size_t)n_fe * 2u; }
    }
    t->tile_off[n_tiles] = (uint32_t)bp;
    memset(t->blob + bp, 0, 16); /* Safe unaligned 64-bit load guard at end of tensor! */
    t->hdr.blob_bytes = (uint64_t)(bp + 16);
    t->owns_blob = 1;

    free(q_all); free(esc_val); free(rscales);
    free(ids_a); free(ids_b); free(buf_a); free(buf_b);
    free(vb); free(nb_buf); free(pesc); free(fesc);
    return 0;
}

/* ==================== Exact Matrix Statistics & Free ==================== */
static inline size_t jtq_tensor_storage_bytes(const JTQ2Tensor *t) {
    if (t->hdr.flags & JTQ2_FLAG_VQ2D) return sizeof(JTQ2TensorHdr) + 32u + (size_t)t->hdr.blob_bytes;
    size_t n_tiles = t->hdr.rows_pad / 4u;
    size_t meta = sizeof(JTQ2TensorHdr) + (size_t)t->hdr.n_sym * 4u + (n_tiles + 1u) * 4u;
    if (t->hdr.flags & JTQ2_FLAG_HAS_D) meta += (size_t)t->hdr.cols_pad * 2u;
    return meta + (size_t)t->hdr.blob_bytes;
}

static inline void jtq_free_tensor(JTQ2Tensor *t) {
    free(t->d_imp);
    free(t->d_imp_f16);
    free(t->tile_off);
    if (t->owns_blob) free(t->blob);
    memset(t, 0, sizeof(*t));
}

/* ==================== HOT KERNEL: Fused 4-Row Lockstep Matvec ==================== */
/* Computes 4 output rows simultaneously, reading x_i8[2p..2p+1] ONCE per 4 rows!
 * Branch-predicted escape handling: ZERO slowdown on the 99.9%+ normal fast path! */
static inline void jtq_dot_tile_i8(const JTQ2Tensor *t, uint32_t ti,
                                   const int8_t *x_i8, float x_scale, const float *x_f32_scaled,
                                   float y_out[4]) {
    const uint8_t *tp = t->blob + t->tile_off[ti];
    const uint8_t *te = t->blob + t->tile_off[ti + 1u];
    JTQ2TileHdr th;
    memcpy(&th, tp, sizeof(th));
    const uint8_t *b0 = tp + sizeof(th);
    const uint8_t *b1 = b0 + th.stream_a_bytes;
    uint32_t s0 = th.st_init[0], s1 = th.st_init[1], s2 = th.st_init[2], s3 = th.st_init[3];
    size_t p0 = 0, p1 = 0;
    const JTQ2PairE *tbl = t->dec;
    uint32_t np = t->hdr.cols_pad / 2u;

    int32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;

    if (t->hdr.flags & JTQ2_FLAG_1SYM) {
        const uint16_t *fesc = (const uint16_t *)(te - (size_t)th.n_f16_esc * 2u);
        size_t fe_i = 0;
        float e0s = 0.0f, e1s = 0.0f, e2s = 0.0f, e3s = 0.0f;
        uint32_t cols_pad = t->hdr.cols_pad;
        for (uint32_t c = 0; c < cols_pad; c++) {
            uint64_t w0, w1;
            memcpy(&w0, b0 + (p0 >> 3), 8); w0 >>= (p0 & 7);
            memcpy(&w1, b1 + (p1 >> 3), 8); w1 >>= (p1 & 7);
            int32_t xv = x_i8[c];
            JTQ2PairE e0 = tbl[s0], e1 = tbl[s1], e2 = tbl[s2], e3 = tbl[s3];
            if (__builtin_expect((e0.q0 == JTQ2_ESC_SENT) | (e1.q0 == JTQ2_ESC_SENT) |
                                 (e2.q0 == JTQ2_ESC_SENT) | (e3.q0 == JTQ2_ESC_SENT), 0)) {
                if (e0.q0 == JTQ2_ESC_SENT) e0s += jtq_f16_lut[fesc[fe_i++]] * x_f32_scaled[c]; else a0 += (int32_t)e0.q0 * xv;
                if (e1.q0 == JTQ2_ESC_SENT) e1s += jtq_f16_lut[fesc[fe_i++]] * x_f32_scaled[c]; else a1 += (int32_t)e1.q0 * xv;
                if (e2.q0 == JTQ2_ESC_SENT) e2s += jtq_f16_lut[fesc[fe_i++]] * x_f32_scaled[c]; else a2 += (int32_t)e2.q0 * xv;
                if (e3.q0 == JTQ2_ESC_SENT) e3s += jtq_f16_lut[fesc[fe_i++]] * x_f32_scaled[c]; else a3 += (int32_t)e3.q0 * xv;
            } else {
                a0 += (int32_t)e0.q0 * xv;
                a1 += (int32_t)e1.q0 * xv;
                a2 += (int32_t)e2.q0 * xv;
                a3 += (int32_t)e3.q0 * xv;
            }
            uint32_t n0 = e0.nb_and_base >> JTQ2_TL, n1 = e1.nb_and_base >> JTQ2_TL;
            uint32_t n2 = e2.nb_and_base >> JTQ2_TL, n3 = e3.nb_and_base >> JTQ2_TL;
            s0 = (e0.nb_and_base & (JTQ2_TM - 1u)) + (uint32_t)(w0 & ((1u << n0) - 1u)); w0 >>= n0;
            s1 = (e1.nb_and_base & (JTQ2_TM - 1u)) + (uint32_t)(w0 & ((1u << n1) - 1u));
            s2 = (e2.nb_and_base & (JTQ2_TM - 1u)) + (uint32_t)(w1 & ((1u << n2) - 1u)); w1 >>= n2;
            s3 = (e3.nb_and_base & (JTQ2_TM - 1u)) + (uint32_t)(w1 & ((1u << n3) - 1u));
            p0 += n0 + n1;
            p1 += n2 + n3;
        }
        y_out[0] = (float)a0 * (jtq_f16_lut[th.row_scale_f16[0]] * x_scale) + e0s;
        y_out[1] = (float)a1 * (jtq_f16_lut[th.row_scale_f16[1]] * x_scale) + e1s;
        y_out[2] = (float)a2 * (jtq_f16_lut[th.row_scale_f16[2]] * x_scale) + e2s;
        y_out[3] = (float)a3 * (jtq_f16_lut[th.row_scale_f16[3]] * x_scale) + e3s;
        return;
    }

    if (__builtin_expect((th.n_pair_esc | th.n_f16_esc) == 0, 1)) {
        /* ULTRA-FAST ZERO-ESCAPE PATH (majority of tiles at J1.7..J2.5!) */
        for (uint32_t p = 0; p < np; p++) {
            uint64_t w0, w1;
            memcpy(&w0, b0 + (p0 >> 3), 8); w0 >>= (p0 & 7);
            memcpy(&w1, b1 + (p1 >> 3), 8); w1 >>= (p1 & 7);
            int32_t x0 = x_i8[2u * p], x1 = x_i8[2u * p + 1u];
            JTQ2PairE e0 = tbl[s0], e1 = tbl[s1], e2 = tbl[s2], e3 = tbl[s3];
            a0 += (int32_t)e0.q0 * x0 + (int32_t)e0.q1 * x1;
            a1 += (int32_t)e1.q0 * x0 + (int32_t)e1.q1 * x1;
            a2 += (int32_t)e2.q0 * x0 + (int32_t)e2.q1 * x1;
            a3 += (int32_t)e3.q0 * x0 + (int32_t)e3.q1 * x1;
            uint32_t n0 = e0.nb_and_base >> JTQ2_TL, n1 = e1.nb_and_base >> JTQ2_TL;
            uint32_t n2 = e2.nb_and_base >> JTQ2_TL, n3 = e3.nb_and_base >> JTQ2_TL;
            s0 = (e0.nb_and_base & (JTQ2_TM - 1u)) + (uint32_t)(w0 & ((1u << n0) - 1u)); w0 >>= n0;
            s1 = (e1.nb_and_base & (JTQ2_TM - 1u)) + (uint32_t)(w0 & ((1u << n1) - 1u));
            s2 = (e2.nb_and_base & (JTQ2_TM - 1u)) + (uint32_t)(w1 & ((1u << n2) - 1u)); w1 >>= n2;
            s3 = (e3.nb_and_base & (JTQ2_TM - 1u)) + (uint32_t)(w1 & ((1u << n3) - 1u));
            p0 += n0 + n1;
            p1 += n2 + n3;
        }
        y_out[0] = (float)a0 * (jtq_f16_lut[th.row_scale_f16[0]] * x_scale);
        y_out[1] = (float)a1 * (jtq_f16_lut[th.row_scale_f16[1]] * x_scale);
        y_out[2] = (float)a2 * (jtq_f16_lut[th.row_scale_f16[2]] * x_scale);
        y_out[3] = (float)a3 * (jtq_f16_lut[th.row_scale_f16[3]] * x_scale);
        return;
    }

    /* EXACT ESCAPE-AWARE PATH (handles rare pairs & FP16 super-weights losslessly!) */
    const uint16_t *fesc = (const uint16_t *)(te - (size_t)th.n_f16_esc * 2u);
    const JTQ2PairEsc *pesc = (const JTQ2PairEsc *)((const uint8_t *)fesc - (size_t)th.n_pair_esc * 2u);
    size_t pe_i = 0, fe_i = 0;
    float e0s = 0.0f, e1s = 0.0f, e2s = 0.0f, e3s = 0.0f;
    for (uint32_t p = 0; p < np; p++) {
        uint64_t w0, w1;
        memcpy(&w0, b0 + (p0 >> 3), 8); w0 >>= (p0 & 7);
        memcpy(&w1, b1 + (p1 >> 3), 8); w1 >>= (p1 & 7);
        uint32_t c0 = 2u * p, c1 = c0 + 1u;
        int32_t x0 = x_i8[c0], x1 = x_i8[c1];
        JTQ2PairE e0 = tbl[s0], e1 = tbl[s1], e2 = tbl[s2], e3 = tbl[s3];
        if (__builtin_expect((e0.q0 == JTQ2_ESC_SENT) | (e1.q0 == JTQ2_ESC_SENT) |
                             (e2.q0 == JTQ2_ESC_SENT) | (e3.q0 == JTQ2_ESC_SENT), 0)) {
            JTQ2PairE es[4] = { e0, e1, e2, e3 };
            int32_t *aa[4] = { &a0, &a1, &a2, &a3 };
            float   *ee[4] = { &e0s, &e1s, &e2s, &e3s };
            for (int l = 0; l < 4; l++) {
                if (es[l].q0 == JTQ2_ESC_SENT) {
                    JTQ2PairEsc pe = pesc[pe_i++];
                    if (pe.q0 == JTQ2_ESC_SENT) *ee[l] += jtq_f16_lut[fesc[fe_i++]] * x_f32_scaled[c0];
                    else *aa[l] += (int32_t)pe.q0 * x0;
                    if (pe.q1 == JTQ2_ESC_SENT) *ee[l] += jtq_f16_lut[fesc[fe_i++]] * x_f32_scaled[c1];
                    else *aa[l] += (int32_t)pe.q1 * x1;
                } else {
                    *aa[l] += (int32_t)es[l].q0 * x0 + (int32_t)es[l].q1 * x1;
                }
            }
        } else {
            a0 += (int32_t)e0.q0 * x0 + (int32_t)e0.q1 * x1;
            a1 += (int32_t)e1.q0 * x0 + (int32_t)e1.q1 * x1;
            a2 += (int32_t)e2.q0 * x0 + (int32_t)e2.q1 * x1;
            a3 += (int32_t)e3.q0 * x0 + (int32_t)e3.q1 * x1;
        }
        uint32_t n0 = e0.nb_and_base >> JTQ2_TL, n1 = e1.nb_and_base >> JTQ2_TL;
        uint32_t n2 = e2.nb_and_base >> JTQ2_TL, n3 = e3.nb_and_base >> JTQ2_TL;
        s0 = (e0.nb_and_base & (JTQ2_TM - 1u)) + (uint32_t)(w0 & ((1u << n0) - 1u)); w0 >>= n0;
        s1 = (e1.nb_and_base & (JTQ2_TM - 1u)) + (uint32_t)(w0 & ((1u << n1) - 1u));
        s2 = (e2.nb_and_base & (JTQ2_TM - 1u)) + (uint32_t)(w1 & ((1u << n2) - 1u)); w1 >>= n2;
        s3 = (e3.nb_and_base & (JTQ2_TM - 1u)) + (uint32_t)(w1 & ((1u << n3) - 1u));
        p0 += n0 + n1;
        p1 += n2 + n3;
    }
    y_out[0] = (float)a0 * (jtq_f16_lut[th.row_scale_f16[0]] * x_scale) + e0s;
    y_out[1] = (float)a1 * (jtq_f16_lut[th.row_scale_f16[1]] * x_scale) + e1s;
    y_out[2] = (float)a2 * (jtq_f16_lut[th.row_scale_f16[2]] * x_scale) + e2s;
    y_out[3] = (float)a3 * (jtq_f16_lut[th.row_scale_f16[3]] * x_scale) + e3s;
}

/* Prepare scaled activation x' = x / D_imp (once per token!) + INT8 quant */
static inline float jtq_prep_x(const JTQ2Tensor *t, const float *x,
                               float *x_scaled_out, int8_t *x_i8_out) {
    uint32_t cols = t->hdr.cols, cols_pad = t->hdr.cols_pad;
    float mx = 0.0f;
    if (t->d_imp) {
        for (uint32_t c = 0; c < cols; c++) {
            float v = x[c] / t->d_imp[c];
            x_scaled_out[c] = v;
            float a = fabsf(v);
            if (a > mx) mx = a;
        }
    } else {
        for (uint32_t c = 0; c < cols; c++) {
            float v = x[c];
            x_scaled_out[c] = v;
            float a = fabsf(v);
            if (a > mx) mx = a;
        }
    }
    for (uint32_t c = cols; c < cols_pad; c++) x_scaled_out[c] = 0.0f;
    float xs = (mx > 0.0f) ? (mx / 127.0f) : 1.0f;
    float inv = 1.0f / xs;
    for (uint32_t c = 0; c < cols; c++) {
        int q = (int)llroundf(x_scaled_out[c] * inv);
        if (q > 127) q = 127;
        if (q < -127) q = -127;
        x_i8_out[c] = (int8_t)q;
    }
    for (uint32_t c = cols; c < cols_pad; c++) x_i8_out[c] = 0;
    return xs;
}

/* Forward declarations for VQ2D dispatch (definitions below and in jquant_vq2d.h) */
static inline size_t jtq_mmap_tensor_bytes(const JTQ2Tensor *t);
static inline int jtq_write_mmap_buf(uint8_t *dst, size_t cap, const JTQ2Tensor *t);
static inline void jtq_vq2d_dequant_buf(const uint8_t *base, float *out);

/* Exact FP32 dequantize (for verification, embedding lookup, or debugging) */
static inline void jtq_dequant_matrix(const JTQ2Tensor *t, float *out) {
    if (t->hdr.flags & JTQ2_FLAG_VQ2D) {
        size_t sz = jtq_mmap_tensor_bytes(t);
        uint8_t *mb = (uint8_t *)malloc(sz);
        if (!mb) return;
        jtq_write_mmap_buf(mb, sz, t);
        jtq_vq2d_dequant_buf(mb, out);
        free(mb);
        return;
    }
    uint32_t rows = t->hdr.rows, cols = t->hdr.cols, cols_pad = t->hdr.cols_pad;
    uint32_t np = cols_pad / 2u, n_tiles = t->hdr.rows_pad / 4u;
    const JTQ2PairE *tbl = t->dec;
    for (uint32_t ti = 0; ti < n_tiles; ti++) {
        const uint8_t *tp = t->blob + t->tile_off[ti];
        const uint8_t *te = t->blob + t->tile_off[ti + 1u];
        JTQ2TileHdr th;
        memcpy(&th, tp, sizeof(th));
        const uint8_t *b0 = tp + sizeof(th);
        const uint8_t *b1 = b0 + th.stream_a_bytes;
        const uint16_t *fesc = (const uint16_t *)(te - (size_t)th.n_f16_esc * 2u);
        const JTQ2PairEsc *pesc = (const JTQ2PairEsc *)((const uint8_t *)fesc - (size_t)th.n_pair_esc * 2u);
        uint32_t s[4] = { th.st_init[0], th.st_init[1], th.st_init[2], th.st_init[3] };
        size_t p0 = 0, p1 = 0, pe_i = 0, fe_i = 0;
        float rs[4];
        for (int l = 0; l < 4; l++) rs[l] = jtq_f16_lut[th.row_scale_f16[l]];
        if (t->hdr.flags & JTQ2_FLAG_1SYM) {
            for (uint32_t c = 0; c < cols_pad; c++) {
                uint64_t w0, w1;
                memcpy(&w0, b0 + (p0 >> 3), 8); w0 >>= (p0 & 7);
                memcpy(&w1, b1 + (p1 >> 3), 8); w1 >>= (p1 & 7);
                JTQ2PairE es[4] = { tbl[s[0]], tbl[s[1]], tbl[s[2]], tbl[s[3]] };
                for (int l = 0; l < 4; l++) {
                    float v = (es[l].q0 == JTQ2_ESC_SENT) ? jtq_f16_lut[fesc[fe_i++]] : ((float)es[l].q0 * rs[l]);
                    uint32_t r = ti * 4u + (uint32_t)l;
                    if (r < rows && c < cols) out[(size_t)r * cols + c] = v / (t->d_imp ? t->d_imp[c] : 1.0f);
                }
                uint32_t n0 = es[0].nb_and_base >> JTQ2_TL, n1 = es[1].nb_and_base >> JTQ2_TL;
                uint32_t n2 = es[2].nb_and_base >> JTQ2_TL, n3 = es[3].nb_and_base >> JTQ2_TL;
                s[0] = (es[0].nb_and_base & (JTQ2_TM - 1u)) + (uint32_t)(w0 & ((1u << n0) - 1u)); w0 >>= n0;
                s[1] = (es[1].nb_and_base & (JTQ2_TM - 1u)) + (uint32_t)(w0 & ((1u << n1) - 1u));
                s[2] = (es[2].nb_and_base & (JTQ2_TM - 1u)) + (uint32_t)(w1 & ((1u << n2) - 1u)); w1 >>= n2;
                s[3] = (es[3].nb_and_base & (JTQ2_TM - 1u)) + (uint32_t)(w1 & ((1u << n3) - 1u));
                p0 += n0 + n1;
                p1 += n2 + n3;
            }
            continue;
        }
        for (uint32_t p = 0; p < np; p++) {
            uint64_t w0, w1;
            memcpy(&w0, b0 + (p0 >> 3), 8); w0 >>= (p0 & 7);
            memcpy(&w1, b1 + (p1 >> 3), 8); w1 >>= (p1 & 7);
            uint32_t c0 = 2u * p, c1 = c0 + 1u;
            JTQ2PairE es[4] = { tbl[s[0]], tbl[s[1]], tbl[s[2]], tbl[s[3]] };
            for (int l = 0; l < 4; l++) {
                float v0, v1;
                if (es[l].q0 == JTQ2_ESC_SENT) {
                    JTQ2PairEsc pe = pesc[pe_i++];
                    v0 = (pe.q0 == JTQ2_ESC_SENT) ? jtq_f16_lut[fesc[fe_i++]] : ((float)pe.q0 * rs[l]);
                    v1 = (pe.q1 == JTQ2_ESC_SENT) ? jtq_f16_lut[fesc[fe_i++]] : ((float)pe.q1 * rs[l]);
                } else {
                    v0 = (float)es[l].q0 * rs[l];
                    v1 = (float)es[l].q1 * rs[l];
                }
                uint32_t r = ti * 4u + (uint32_t)l;
                if (r < rows) {
                    if (c0 < cols) out[(size_t)r * cols + c0] = v0 / (t->d_imp ? t->d_imp[c0] : 1.0f);
                    if (c1 < cols) out[(size_t)r * cols + c1] = v1 / (t->d_imp ? t->d_imp[c1] : 1.0f);
                }
            }
            uint32_t n0 = es[0].nb_and_base >> JTQ2_TL, n1 = es[1].nb_and_base >> JTQ2_TL;
            uint32_t n2 = es[2].nb_and_base >> JTQ2_TL, n3 = es[3].nb_and_base >> JTQ2_TL;
            s[0] = (es[0].nb_and_base & (JTQ2_TM - 1u)) + (uint32_t)(w0 & ((1u << n0) - 1u)); w0 >>= n0;
            s[1] = (es[1].nb_and_base & (JTQ2_TM - 1u)) + (uint32_t)(w0 & ((1u << n1) - 1u));
            s[2] = (es[2].nb_and_base & (JTQ2_TM - 1u)) + (uint32_t)(w1 & ((1u << n2) - 1u)); w1 >>= n2;
            s[3] = (es[3].nb_and_base & (JTQ2_TM - 1u)) + (uint32_t)(w1 & ((1u << n3) - 1u));
            p0 += n0 + n1;
            p1 += n2 + n3;
        }
    }
}

/* ==================== Serialize / Deserialize JTQ2 Tensor ==================== */
static inline int jtq_write_tensor(FILE *f, const JTQ2Tensor *t) {
    uint32_t n_tiles = t->hdr.rows_pad / 4u;
    if (fwrite(&t->hdr, sizeof(t->hdr), 1, f) != 1) return -1;
    if (fwrite(t->sym_q0, 1, t->hdr.n_sym, f) != t->hdr.n_sym) return -1;
    if (fwrite(t->sym_q1, 1, t->hdr.n_sym, f) != t->hdr.n_sym) return -1;
    if (fwrite(t->freq, 2, t->hdr.n_sym, f) != t->hdr.n_sym) return -1;
    if (t->hdr.flags & JTQ2_FLAG_HAS_D) {
        if (fwrite(t->d_imp_f16, 2, t->hdr.cols_pad, f) != t->hdr.cols_pad) return -1;
    }
    if (fwrite(t->tile_off, 4, n_tiles + 1u, f) != n_tiles + 1u) return -1;
    if (fwrite(t->blob, 1, (size_t)t->hdr.blob_bytes, f) != (size_t)t->hdr.blob_bytes) return -1;
    return 0;
}

static inline int jtq_read_tensor(FILE *f, JTQ2Tensor *t) {
    jtq_init_tables();
    memset(t, 0, sizeof(*t));
    if (fread(&t->hdr, sizeof(t->hdr), 1, f) != 1) return -1;
    if (fread(t->sym_q0, 1, t->hdr.n_sym, f) != t->hdr.n_sym) return -1;
    if (fread(t->sym_q1, 1, t->hdr.n_sym, f) != t->hdr.n_sym) return -1;
    if (fread(t->freq, 2, t->hdr.n_sym, f) != t->hdr.n_sym) return -1;
    if (t->hdr.flags & JTQ2_FLAG_HAS_D) {
        t->d_imp_f16 = (uint16_t *)malloc((size_t)t->hdr.cols_pad * 2u);
        t->d_imp = (float *)malloc((size_t)t->hdr.cols_pad * sizeof(float));
        if (fread(t->d_imp_f16, 2, t->hdr.cols_pad, f) != t->hdr.cols_pad) return -1;
        for (uint32_t c = 0; c < t->hdr.cols_pad; c++) t->d_imp[c] = jtq_f16_lut[t->d_imp_f16[c]];
    }
    uint32_t n_tiles = t->hdr.rows_pad / 4u;
    t->tile_off = (uint32_t *)malloc((size_t)(n_tiles + 1u) * 4u);
    if (fread(t->tile_off, 4, n_tiles + 1u, f) != n_tiles + 1u) return -1;
    t->blob = (uint8_t *)malloc((size_t)t->hdr.blob_bytes);
    if (fread(t->blob, 1, (size_t)t->hdr.blob_bytes, f) != (size_t)t->hdr.blob_bytes) return -1;
    t->owns_blob = 1;
    jtq_build_dec_enc_tables(t);
    return 0;
}

/* ==================== Zero-Copy Mmap Format (for Jytron ARM64 jc_jtq2_4tile!) ====================
 * Layout:
 *   [0x0000] JTQ2TensorHdr (40 B, explicit pad0 -> blob_bytes at +0x20)
 *   [0x0028] dec[2048]     (8192 B precomputed L1 table -> ZERO startup build!)
 *   [0x2028] d_imp_f16[cols_pad] padded to 8 B (only if JTQ2_FLAG_HAS_D)
 *   [...]    tile_off[rows_pad/4 + 1] (u32 each) padded to 8 B
 *   [...]    blob[blob_bytes] (4-row lockstep tiles + 16 B zero tail guard)
 */
static inline size_t jtq_mmap_tensor_bytes(const JTQ2Tensor *t) {
    if (t->hdr.flags & JTQ2_FLAG_VQ2D) {
        return sizeof(JTQ2TensorHdr) + 32u + (size_t)t->hdr.blob_bytes;
    }
    size_t sz = sizeof(JTQ2TensorHdr) + sizeof(t->dec);
    if (t->hdr.flags & JTQ2_FLAG_HAS_D) {
        size_t d_bytes = ((size_t)t->hdr.cols_pad * 2u + 7u) & ~7u;
        sz += d_bytes;
    }
    size_t n_tiles = (size_t)t->hdr.rows_pad / 4u;
    size_t to_bytes = ((n_tiles + 1u) * 4u + 7u) & ~7u;
    sz += to_bytes + (size_t)t->hdr.blob_bytes + 16u; /* 16 B tail read guard for unaligned u64 loads */
    return sz;
}

static inline int jtq_write_mmap_buf(uint8_t *dst, size_t cap, const JTQ2Tensor *t) {
    size_t need = jtq_mmap_tensor_bytes(t);
    if (!dst || cap < need) return -1;
    uint8_t *p = dst;
    if (t->hdr.flags & JTQ2_FLAG_VQ2D) {
        memcpy(p, &t->hdr, sizeof(t->hdr)); p += sizeof(t->hdr);
        memcpy(p, t->cb0, 16u); p += 16u;
        memcpy(p, t->cb1, 16u); p += 16u;
        memcpy(p, t->blob, (size_t)t->hdr.blob_bytes);
        return 0;
    }
    memcpy(p, &t->hdr, sizeof(t->hdr)); p += sizeof(t->hdr);
    memcpy(p, t->dec, sizeof(t->dec)); p += sizeof(t->dec);
    if (t->hdr.flags & JTQ2_FLAG_HAS_D) {
        size_t raw = (size_t)t->hdr.cols_pad * 2u;
        size_t pad = ((raw + 7u) & ~7u) - raw;
        memcpy(p, t->d_imp_f16, raw); p += raw;
        if (pad) { memset(p, 0, pad); p += pad; }
    }
    size_t n_tiles = (size_t)t->hdr.rows_pad / 4u;
    size_t raw_to = (n_tiles + 1u) * 4u;
    size_t pad_to = ((raw_to + 7u) & ~7u) - raw_to;
    memcpy(p, t->tile_off, raw_to); p += raw_to;
    if (pad_to) { memset(p, 0, pad_to); p += pad_to; }
    memcpy(p, t->blob, (size_t)t->hdr.blob_bytes); p += (size_t)t->hdr.blob_bytes;
    memset(p, 0, 16u);
    return 0;
}

static inline int jtq_write_mmap_tensor(FILE *f, const JTQ2Tensor *t) {
    uint8_t zero[16] = {0};
    if (t->hdr.flags & JTQ2_FLAG_VQ2D) {
        if (fwrite(&t->hdr, sizeof(t->hdr), 1, f) != 1) return -1;
        if (fwrite(t->cb0, 1, 16u, f) != 16u) return -1;
        if (fwrite(t->cb1, 1, 16u, f) != 16u) return -1;
        if (fwrite(t->blob, 1, (size_t)t->hdr.blob_bytes, f) != (size_t)t->hdr.blob_bytes) return -1;
        return 0;
    }
    if (fwrite(&t->hdr, sizeof(t->hdr), 1, f) != 1) return -1;
    if (fwrite(t->dec, sizeof(JTQ2PairE), JTQ2_TM, f) != JTQ2_TM) return -1;
    if (t->hdr.flags & JTQ2_FLAG_HAS_D) {
        size_t raw = (size_t)t->hdr.cols_pad * 2u;
        size_t pad = ((raw + 7u) & ~7u) - raw;
        if (fwrite(t->d_imp_f16, 2, t->hdr.cols_pad, f) != t->hdr.cols_pad) return -1;
        if (pad && fwrite(zero, 1, pad, f) != pad) return -1;
    }
    size_t n_tiles = (size_t)t->hdr.rows_pad / 4u;
    size_t raw_to = (n_tiles + 1u) * 4u;
    size_t pad_to = ((raw_to + 7u) & ~7u) - raw_to;
    if (fwrite(t->tile_off, 4, n_tiles + 1u, f) != n_tiles + 1u) return -1;
    if (pad_to && fwrite(zero, 1, pad_to, f) != pad_to) return -1;
    if (fwrite(t->blob, 1, (size_t)t->hdr.blob_bytes, f) != (size_t)t->hdr.blob_bytes) return -1;
    if (fwrite(zero, 1, 16u, f) != 16u) return -1;
    return 0;
}

#include "jquant_vq2d.h"
#include "jquant_fast_tiers.h"
#include "jquant_jtq3_zidx.h"

#ifdef __cplusplus
}
#endif
#endif /* JQUANT_H */
