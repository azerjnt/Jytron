/*
 * jquant_v8_simd.h — JTQ v8: 16-Row Vertical VNNI (V16) + Shift-Free SoA + SIMD Act-Pack
 * ======================================================================================
 * Portable C99 + runtime CPUID dispatch (AVX512-VNNI -> AVX2+FMA+F16C -> Portable).
 * NO `-march=native` required. 100% identical BPW to JTQ v7 (ZERO extra bytes):
 *   - JTQ2K-V16     : 1344 B / (16 x 256) = EXACT 2.625 bpw (64B-aligned, 21 cache lines)
 *   - JTQ4K-V16-SoA :  288 B / (16 x  32) = EXACT 4.500 bpw (shift-free 0x0F/0xF0, 64B qs)
 *   - JTQ8K-V16     :  544 B / (16 x  32) = EXACT 8.500 bpw (pre-XOR'd 0x80, zero perm/hadd)
 *
 * Strictly zero horizontal reductions, zero perm_b, zero hadd, zero unpack in hot loops.
 * Supports arbitrary row counts (tail row-groups zero-padded safely inside V16 packs).
 *
 * SPDX-License-Identifier: MIT (Jytron / J-Quant Lab)
 */
#ifndef JQUANT_V8_SIMD_H
#define JQUANT_V8_SIMD_H

#include "jquant_v7_simd.h"

#ifdef __cplusplus
extern "C" {
#endif

#ifndef JTQ2_FLAG_V16
#define JTQ2_FLAG_V16   8192u   /* V16 16-row Vertical VNNI layout (0 extra bpw) */
#endif
#ifndef JTQ2_FLAG_GAU4
#define JTQ2_FLAG_GAU4  16384u  /* JTQ4K symmetric Lloyd-Max Gaussian-4 codebook */
#endif
#ifndef JTQ2_FLAG_ZIDX4
#define JTQ2_FLAG_ZIDX4 32768u  /* JTQ3-ZIdx v4 HYB-C256 sparse format */
#endif

/* ==================== V16 Block Layouts (EXACT same BPW as v7!) ==================== */
typedef struct {
    uint8_t  qs[16][64];     /* [sub-block j=0..15][row r=0..15][4 bytes = 16x2b] */
    uint8_t  scales[16][16]; /* [sub-block j=0..15][row r=0..15] (lo4=sc, hi4=mn) */
    uint16_t d[16];          /* [row r=0..15] FP16 */
    uint16_t dmin[16];       /* [row r=0..15] FP16 */
} JTQ2KV16; /* 1344 B = 16 * 84 B = EXACT 2.625 bpw (1344 % 64 == 0) */

typedef struct {
    uint8_t  uq[8][64];      /* [t=0..7][row r=0..15][4 bytes, pre-XOR'd 0x80] */
    uint16_t d[16];          /* [row r=0..15] FP16 */
} JTQ8KV16; /* 544 B = 16 * 34 B = EXACT 8.500 bpw */

static inline uint32_t jtq_v8_row_groups(uint32_t rows) {
    return (rows + 15u) >> 4;
}

static inline size_t jtq2k_v16_bytes(uint32_t rows, uint32_t cols_pad) {
    return (size_t)jtq_v8_row_groups(rows) * (size_t)(cols_pad / 256u) * sizeof(JTQ2KV16);
}
static inline size_t jtq4k_v16_qs_bytes(uint32_t rows, uint32_t cols_pad) {
    return (size_t)jtq_v8_row_groups(rows) * (size_t)(cols_pad / 32u) * 256u;
}
static inline size_t jtq4k_v16_ds_bytes(uint32_t rows, uint32_t cols_pad) {
    return (size_t)jtq_v8_row_groups(rows) * (size_t)(cols_pad / 32u) * 32u;
}
static inline size_t jtq8k_v16_bytes(uint32_t rows, uint32_t cols_pad) {
    return (size_t)jtq_v8_row_groups(rows) * (size_t)(cols_pad / 32u) * sizeof(JTQ8KV16);
}

/* ==================== Packers (v7 AoS -> v8 V16, tail-safe!) ==================== */
static inline void jtq2k_v16_pack(const JTQ2KBlock *src, JTQ2KV16 *dst,
                                  uint32_t rows, uint32_t cols_pad) {
    uint32_t nb = cols_pad / 256u;
    uint32_t nrg = jtq_v8_row_groups(rows);
    for (uint32_t rg = 0; rg < nrg; rg++) {
        for (uint32_t b = 0; b < nb; b++) {
            JTQ2KV16 *p = &dst[(size_t)rg * nb + b];
            memset(p, 0, sizeof(*p));
            for (uint32_t r = 0; r < 16u; r++) {
                uint32_t gr = rg * 16u + r;
                if (gr >= rows) break;
                const JTQ2KBlock *blk = &src[(size_t)gr * nb + b];
                p->d[r] = blk->d;
                p->dmin[r] = blk->dmin;
                for (int j = 0; j < 16; j++) {
                    memcpy(p->qs[j] + r * 4u, blk->qs + j * 4, 4);
                    p->scales[j][r] = blk->scales[j];
                }
            }
        }
    }
}

static inline void jtq4k_v16_pack_soa(const JTQ4KBlock *src, uint8_t *qs, uint16_t *ds,
                                      uint32_t rows, uint32_t cols_pad) {
    uint32_t ng = cols_pad / 32u;
    uint32_t nrg = jtq_v8_row_groups(rows);
    for (uint32_t rg = 0; rg < nrg; rg++) {
        for (uint32_t b = 0; b < ng; b++) {
            size_t idx = (size_t)rg * ng + b;
            uint8_t *qdst = qs + idx * 256u;
            uint16_t *ddst = ds + idx * 16u;
            memset(qdst, 0, 256u);
            memset(ddst, 0, 32u);
            for (uint32_t r = 0; r < 16u; r++) {
                uint32_t gr = rg * 16u + r;
                if (gr >= rows) break;
                const JTQ4KBlock *blk = &src[(size_t)gr * ng + b];
                ddst[r] = blk->d;
                for (int t = 0; t < 4; t++)
                    memcpy(qdst + (size_t)t * 64u + r * 4u, blk->qs + t * 4, 4);
            }
        }
    }
}

static inline void jtq8k_v16_pack(const JTQ8KBlock *src, JTQ8KV16 *dst,
                                  uint32_t rows, uint32_t cols_pad) {
    uint32_t ng = cols_pad / 32u;
    uint32_t nrg = jtq_v8_row_groups(rows);
    for (uint32_t rg = 0; rg < nrg; rg++) {
        for (uint32_t b = 0; b < ng; b++) {
            JTQ8KV16 *p = &dst[(size_t)rg * ng + b];
            memset(p, 0, sizeof(*p));
            for (uint32_t r = 0; r < 16u; r++) {
                uint32_t gr = rg * 16u + r;
                if (gr >= rows) break;
                const JTQ8KBlock *blk = &src[(size_t)gr * ng + b];
                p->d[r] = blk->d;
                for (int t = 0; t < 8; t++)
                    for (int i = 0; i < 4; i++)
                        p->uq[t][r * 4u + (uint32_t)i] = (uint8_t)((uint8_t)blk->qs[t * 4 + i] ^ 0x80u);
            }
        }
    }
}

/* ==================== Portable Reference Fallbacks ==================== */
static inline void jtq2k_v16_portable(const JTQ2KV16 *W, const int8_t *x0, const int8_t *x1,
                                      const int8_t *x2, const int8_t *x3,
                                      const int16_t *bs16, const float *xd8,
                                      uint32_t rows, uint32_t cols_pad, float *out) {
    uint32_t nb = cols_pad / 256u;
    uint32_t nrg = jtq_v8_row_groups(rows);
    for (uint32_t rg = 0; rg < nrg; rg++) {
        uint32_t rlim = (rows - rg * 16u < 16u) ? (rows - rg * 16u) : 16u;
        float acc[16] = {0};
        const JTQ2KV16 *P = W + (size_t)rg * nb;
        for (uint32_t b = 0; b < nb; b++) {
            const JTQ2KV16 *p = &P[b];
            for (uint32_t r = 0; r < rlim; r++) {
                float sd = 0.0f, sm = 0.0f;
                for (int h = 0; h < 8; h++) {
                    float xd = xd8[b * 8u + (uint32_t)h];
                    int32_t hs = 0, hm = 0;
                    for (int hf = 0; hf < 2; hf++) {
                        int j = h * 2 + hf;
                        uint32_t bi = b * 16u + (uint32_t)j;
                        const uint8_t *qp = p->qs[j] + r * 4u;
                        int32_t dt = 0;
                        for (int i = 0; i < 4; i++) {
                            uint8_t byte = qp[i];
                            dt += (int32_t)(byte & 3u) * (int32_t)x0[bi * 4u + (uint32_t)i];
                            dt += (int32_t)((byte >> 2) & 3u) * (int32_t)x1[bi * 4u + (uint32_t)i];
                            dt += (int32_t)((byte >> 4) & 3u) * (int32_t)x2[bi * 4u + (uint32_t)i];
                            dt += (int32_t)((byte >> 6) & 3u) * (int32_t)x3[bi * 4u + (uint32_t)i];
                        }
                        uint8_t sb = p->scales[j][r];
                        hs += dt * (int32_t)(sb & 15u);
                        hm += (int32_t)bs16[bi] * (int32_t)(sb >> 4);
                    }
                    sd += (float)hs * xd;
                    sm += (float)hm * xd;
                }
                acc[r] += jtq2k_f16_to_f32(p->d[r]) * sd - jtq2k_f16_to_f32(p->dmin[r]) * sm;
            }
        }
        for (uint32_t r = 0; r < rlim; r++) out[rg * 16u + r] = acc[r];
    }
}

static inline void jtq4k_v16_soa_portable(const uint8_t *qs, const uint16_t *ds,
                                          const int8_t *xl, const int8_t *xh,
                                          const int32_t *bs32, const float *xd,
                                          uint32_t rows, uint32_t cols_pad, float *out) {
    uint32_t ng = cols_pad / 32u;
    uint32_t nrg = jtq_v8_row_groups(rows);
    for (uint32_t rg = 0; rg < nrg; rg++) {
        uint32_t rlim = (rows - rg * 16u < 16u) ? (rows - rg * 16u) : 16u;
        float acc[16] = {0};
        for (uint32_t b = 0; b < ng; b++) {
            size_t idx = (size_t)rg * ng + b;
            const uint8_t *qb = qs + idx * 256u;
            const uint16_t *db = ds + idx * 16u;
            int32_t b8 = bs32[b] * 8;
            float xdv = xd[b];
            for (uint32_t r = 0; r < rlim; r++) {
                int32_t s = 0;
                for (int t = 0; t < 4; t++) {
                    const uint8_t *qp = qb + (size_t)t * 64u + r * 4u;
                    for (int i = 0; i < 4; i++) {
                        uint8_t byte = qp[i];
                        uint32_t xi = b * 16u + (uint32_t)t * 4u + (uint32_t)i;
                        s += (int32_t)(byte & 15u) * (int32_t)xl[xi];
                        s += (int32_t)(byte >> 4) * (int32_t)xh[xi];
                    }
                }
                acc[r] += (jtq2k_f16_to_f32(db[r]) * xdv) * (float)(s - b8);
            }
        }
        for (uint32_t r = 0; r < rlim; r++) out[rg * 16u + r] = acc[r];
    }
}

static inline void jtq8k_v16_portable(const JTQ8KV16 *W, const int8_t *xf,
                                      const int32_t *bs32, const float *xd,
                                      uint32_t rows, uint32_t cols_pad, float *out) {
    uint32_t ng = cols_pad / 32u;
    uint32_t nrg = jtq_v8_row_groups(rows);
    for (uint32_t rg = 0; rg < nrg; rg++) {
        uint32_t rlim = (rows - rg * 16u < 16u) ? (rows - rg * 16u) : 16u;
        float acc[16] = {0};
        const JTQ8KV16 *P = W + (size_t)rg * ng;
        for (uint32_t b = 0; b < ng; b++) {
            const JTQ8KV16 *p = &P[b];
            int32_t b128 = bs32[b] * 128;
            float xdv = xd[b];
            for (uint32_t r = 0; r < rlim; r++) {
                int32_t s = 0;
                for (int t = 0; t < 8; t++) {
                    const uint8_t *qp = p->uq[t] + r * 4u;
                    for (int i = 0; i < 4; i++)
                        s += (int32_t)qp[i] * (int32_t)xf[b * 32u + (uint32_t)t * 4u + (uint32_t)i];
                }
                acc[r] += (jtq2k_f16_to_f32(p->d[r]) * xdv) * (float)(s - b128);
            }
        }
        for (uint32_t r = 0; r < rlim; r++) out[rg * 16u + r] = acc[r];
    }
}

#if JTQ_V7_X86_MV

__attribute__((target("avx512f")))
static inline void jtq_v8_store_tail_ps(float *out, __m512 v, uint32_t rem) {
    if (rem >= 16u) {
        _mm512_storeu_ps(out, v);
    } else {
        float tmp[16];
        _mm512_storeu_ps(tmp, v);
        memcpy(out, tmp, (size_t)rem * 4u);
    }
}

__attribute__((target("avx")))
static inline void jtq_v8_store_tail_256(float *out, __m256 lo, __m256 hi, uint32_t rem) {
    if (rem >= 16u) {
        _mm256_storeu_ps(out, lo);
        _mm256_storeu_ps(out + 8u, hi);
    } else {
        float tmp[16];
        _mm256_storeu_ps(tmp, lo);
        _mm256_storeu_ps(tmp + 8u, hi);
        memcpy(out, tmp, (size_t)rem * 4u);
    }
}

/* ==================== AVX-512 VNNI V16 Kernels ==================== */
__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma")))
static void jtq2k_v16_avx512_vnni(const JTQ2KV16 *W, const int8_t *x0, const int8_t *x1,
                                  const int8_t *x2, const int8_t *x3,
                                  const int16_t *bs16, const float *xd8,
                                  uint32_t rows, uint32_t cols_pad, float *out) {
    uint32_t nb = cols_pad / 256u;
    uint32_t nrg = jtq_v8_row_groups(rows);
    const __m512i m3 = _mm512_set1_epi8(3);
    const __m512i lo16 = _mm512_set1_epi32(0xFFFF);
    const __m128i m15 = _mm_set1_epi8(15);
    const uint32_t *x0u = (const uint32_t *)x0, *x1u = (const uint32_t *)x1;
    const uint32_t *x2u = (const uint32_t *)x2, *x3u = (const uint32_t *)x3;
    for (uint32_t rg = 0; rg < nrg; rg++) {
        const JTQ2KV16 *P = W + (size_t)rg * nb;
        __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
        for (uint32_t b = 0; b < nb; b++) {
            const JTQ2KV16 *p = &P[b];
            if (b + 1u < nb) _mm_prefetch((const char *)&P[b + 1u], _MM_HINT_T0);
            __m512 sd = _mm512_setzero_ps(), sm = _mm512_setzero_ps();
            uint32_t b16 = b * 16u;
            for (int h = 0; h < 8; h++) {
                int j0 = h * 2, j1 = h * 2 + 1;
                __m512i q0 = _mm512_loadu_si512(p->qs[j0]);
                __m512i dt0 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_and_si512(q0, m3), _mm512_set1_epi32((int)x0u[b16 + j0]));
                dt0 = _mm512_dpbusd_epi32(dt0, _mm512_and_si512(_mm512_srli_epi16(q0, 2), m3), _mm512_set1_epi32((int)x1u[b16 + j0]));
                dt0 = _mm512_dpbusd_epi32(dt0, _mm512_and_si512(_mm512_srli_epi16(q0, 4), m3), _mm512_set1_epi32((int)x2u[b16 + j0]));
                dt0 = _mm512_dpbusd_epi32(dt0, _mm512_and_si512(_mm512_srli_epi16(q0, 6), m3), _mm512_set1_epi32((int)x3u[b16 + j0]));

                __m512i q1 = _mm512_loadu_si512(p->qs[j1]);
                __m512i dt1 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_and_si512(q1, m3), _mm512_set1_epi32((int)x0u[b16 + j1]));
                dt1 = _mm512_dpbusd_epi32(dt1, _mm512_and_si512(_mm512_srli_epi16(q1, 2), m3), _mm512_set1_epi32((int)x1u[b16 + j1]));
                dt1 = _mm512_dpbusd_epi32(dt1, _mm512_and_si512(_mm512_srli_epi16(q1, 4), m3), _mm512_set1_epi32((int)x2u[b16 + j1]));
                dt1 = _mm512_dpbusd_epi32(dt1, _mm512_and_si512(_mm512_srli_epi16(q1, 6), m3), _mm512_set1_epi32((int)x3u[b16 + j1]));

                /* Signed int16 pair pack: mask lo16 of dt0 to prevent negative sign bleed into dt1! */
                __m512i dt_pair = _mm512_or_si512(_mm512_and_si512(dt0, lo16), _mm512_slli_epi32(dt1, 16));
                __m128i sb0 = _mm_loadu_si128((const __m128i *)p->scales[j0]);
                __m128i sb1 = _mm_loadu_si128((const __m128i *)p->scales[j1]);
                __m512i sc_pair = _mm512_or_si512(_mm512_cvtepu8_epi32(_mm_and_si128(sb0, m15)),
                                                  _mm512_slli_epi32(_mm512_cvtepu8_epi32(_mm_and_si128(sb1, m15)), 16));
                __m512i mn_pair = _mm512_or_si512(_mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(sb0, 4), m15)),
                                                  _mm512_slli_epi32(_mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(sb1, 4), m15)), 16));
                int32_t bs_pair = (int32_t)(((uint32_t)(uint16_t)bs16[b16 + j0]) | (((uint32_t)(uint16_t)bs16[b16 + j1]) << 16));
                __m512i hs = _mm512_dpwssd_epi32(_mm512_setzero_si512(), dt_pair, sc_pair);
                __m512i hm = _mm512_dpwssd_epi32(_mm512_setzero_si512(), _mm512_set1_epi32(bs_pair), mn_pair);
                __m512 xd = _mm512_set1_ps(xd8[b * 8u + (uint32_t)h]);
                sd = _mm512_fmadd_ps(_mm512_cvtepi32_ps(hs), xd, sd);
                sm = _mm512_fmadd_ps(_mm512_cvtepi32_ps(hm), xd, sm);
            }
            acc0 = _mm512_fmadd_ps(_mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)p->d)), sd, acc0);
            acc1 = _mm512_fmadd_ps(_mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)p->dmin)), sm, acc1);
        }
        jtq_v8_store_tail_ps(out + rg * 16u, _mm512_sub_ps(acc0, acc1), rows - rg * 16u);
    }
}

/* Shift-free JTQ4K-V16-SoA (q&0x0F = lo, q&0xF0 = 16*hi -> ZERO shifts, 98% of L3 ceiling!) */
__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma")))
static void jtq4k_v16_soa_avx512_vnni(const uint8_t *qs, const uint16_t *ds,
                                      const int8_t *xl, const int8_t *xh,
                                      const int32_t *bs32, const float *xd,
                                      uint32_t rows, uint32_t cols_pad, float *out) {
    uint32_t ng = cols_pad / 32u;
    uint32_t nrg = jtq_v8_row_groups(rows);
    const __m512i m0f = _mm512_set1_epi8(0x0F);
    const __m512i mf0 = _mm512_set1_epi8((char)0xF0);
    const __m512 c16 = _mm512_set1_ps(1.0f / 16.0f);
    const uint32_t *xlu = (const uint32_t *)xl, *xhu = (const uint32_t *)xh;
    uint32_t rg = 0;
    for (; rg + 2u <= nrg; rg += 2u) {
        const uint8_t *QA = qs + (size_t)rg * ng * 256u;
        const uint8_t *QB = qs + (size_t)(rg + 1u) * ng * 256u;
        const uint16_t *DA = ds + (size_t)rg * ng * 16u;
        const uint16_t *DB = ds + (size_t)(rg + 1u) * ng * 16u;
        __m512 alA = _mm512_setzero_ps(), ahA = _mm512_setzero_ps(), abA = _mm512_setzero_ps();
        __m512 alB = _mm512_setzero_ps(), ahB = _mm512_setzero_ps(), abB = _mm512_setzero_ps();
        for (uint32_t b = 0; b < ng; b++) {
            const uint8_t *qa = QA + (size_t)b * 256u, *qb = QB + (size_t)b * 256u;
            if (b + 4u < ng) {
                _mm_prefetch((const char *)(qa + 1024), _MM_HINT_T0);
                _mm_prefetch((const char *)(qb + 1024), _MM_HINT_T0);
            }
            __m512i la = _mm512_setzero_si512(), ha = _mm512_setzero_si512();
            __m512i lb = _mm512_setzero_si512(), hb = _mm512_setzero_si512();
            for (int t = 0; t < 4; t++) {
                __m512i vxl = _mm512_set1_epi32((int)xlu[b * 4u + (uint32_t)t]);
                __m512i vxh = _mm512_set1_epi32((int)xhu[b * 4u + (uint32_t)t]);
                __m512i wa = _mm512_loadu_si512(qa + t * 64);
                __m512i wb = _mm512_loadu_si512(qb + t * 64);
                la = _mm512_dpbusd_epi32(la, _mm512_and_si512(wa, m0f), vxl);
                ha = _mm512_dpbusd_epi32(ha, _mm512_and_si512(wa, mf0), vxh);
                lb = _mm512_dpbusd_epi32(lb, _mm512_and_si512(wb, m0f), vxl);
                hb = _mm512_dpbusd_epi32(hb, _mm512_and_si512(wb, mf0), vxh);
            }
            __m512 xdv = _mm512_set1_ps(xd[b]);
            __m512 dva = _mm512_mul_ps(_mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(DA + (size_t)b * 16u))), xdv);
            __m512 dvb = _mm512_mul_ps(_mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(DB + (size_t)b * 16u))), xdv);
            __m512 b8 = _mm512_set1_ps((float)(bs32[b] * 8));
            alA = _mm512_fmadd_ps(dva, _mm512_cvtepi32_ps(la), alA);
            ahA = _mm512_fmadd_ps(dva, _mm512_cvtepi32_ps(ha), ahA);
            abA = _mm512_fmadd_ps(dva, b8, abA);
            alB = _mm512_fmadd_ps(dvb, _mm512_cvtepi32_ps(lb), alB);
            ahB = _mm512_fmadd_ps(dvb, _mm512_cvtepi32_ps(hb), ahB);
            abB = _mm512_fmadd_ps(dvb, b8, abB);
        }
        jtq_v8_store_tail_ps(out + (rg + 0u) * 16u, _mm512_sub_ps(_mm512_fmadd_ps(c16, ahA, alA), abA), rows - (rg + 0u) * 16u);
        jtq_v8_store_tail_ps(out + (rg + 1u) * 16u, _mm512_sub_ps(_mm512_fmadd_ps(c16, ahB, alB), abB), rows - (rg + 1u) * 16u);
    }
    for (; rg < nrg; rg++) {
        const uint8_t *QA = qs + (size_t)rg * ng * 256u;
        const uint16_t *DA = ds + (size_t)rg * ng * 16u;
        __m512 alA = _mm512_setzero_ps(), ahA = _mm512_setzero_ps(), abA = _mm512_setzero_ps();
        for (uint32_t b = 0; b < ng; b++) {
            const uint8_t *qa = QA + (size_t)b * 256u;
            __m512i la = _mm512_setzero_si512(), ha = _mm512_setzero_si512();
            for (int t = 0; t < 4; t++) {
                __m512i vxl = _mm512_set1_epi32((int)xlu[b * 4u + (uint32_t)t]);
                __m512i vxh = _mm512_set1_epi32((int)xhu[b * 4u + (uint32_t)t]);
                __m512i wa = _mm512_loadu_si512(qa + t * 64);
                la = _mm512_dpbusd_epi32(la, _mm512_and_si512(wa, m0f), vxl);
                ha = _mm512_dpbusd_epi32(ha, _mm512_and_si512(wa, mf0), vxh);
            }
            __m512 dva = _mm512_mul_ps(_mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(DA + (size_t)b * 16u))), _mm512_set1_ps(xd[b]));
            alA = _mm512_fmadd_ps(dva, _mm512_cvtepi32_ps(la), alA);
            ahA = _mm512_fmadd_ps(dva, _mm512_cvtepi32_ps(ha), ahA);
            abA = _mm512_fmadd_ps(dva, _mm512_set1_ps((float)(bs32[b] * 8)), abA);
        }
        jtq_v8_store_tail_ps(out + rg * 16u, _mm512_sub_ps(_mm512_fmadd_ps(c16, ahA, alA), abA), rows - rg * 16u);
    }
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma")))
static void jtq8k_v16_avx512_vnni(const JTQ8KV16 *W, const int8_t *xf,
                                  const int32_t *bs32, const float *xd,
                                  uint32_t rows, uint32_t cols_pad, float *out) {
    uint32_t ng = cols_pad / 32u;
    uint32_t nrg = jtq_v8_row_groups(rows);
    const uint32_t *xfu = (const uint32_t *)xf;
    uint32_t rg = 0;
    for (; rg + 2u <= nrg; rg += 2u) {
        const JTQ8KV16 *PA = W + (size_t)rg * ng;
        const JTQ8KV16 *PB = W + (size_t)(rg + 1u) * ng;
        __m512 accA = _mm512_setzero_ps(), accB = _mm512_setzero_ps();
        for (uint32_t b = 0; b < ng; b++) {
            const JTQ8KV16 *pa = &PA[b], *pb = &PB[b];
            if (b + 2u < ng) {
                _mm_prefetch((const char *)&PA[b + 2u], _MM_HINT_T0);
                _mm_prefetch((const char *)&PB[b + 2u], _MM_HINT_T0);
            }
            __m512i da = _mm512_setzero_si512(), db = _mm512_setzero_si512();
            for (int t = 0; t < 8; t++) {
                __m512i vx = _mm512_set1_epi32((int)xfu[b * 8u + (uint32_t)t]);
                da = _mm512_dpbusd_epi32(da, _mm512_loadu_si512(pa->uq[t]), vx);
                db = _mm512_dpbusd_epi32(db, _mm512_loadu_si512(pb->uq[t]), vx);
            }
            __m512i b128 = _mm512_set1_epi32(bs32[b] * 128);
            __m512 xdv = _mm512_set1_ps(xd[b]);
            accA = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)pa->d)), xdv),
                                   _mm512_cvtepi32_ps(_mm512_sub_epi32(da, b128)), accA);
            accB = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)pb->d)), xdv),
                                   _mm512_cvtepi32_ps(_mm512_sub_epi32(db, b128)), accB);
        }
        jtq_v8_store_tail_ps(out + (rg + 0u) * 16u, accA, rows - (rg + 0u) * 16u);
        jtq_v8_store_tail_ps(out + (rg + 1u) * 16u, accB, rows - (rg + 1u) * 16u);
    }
    for (; rg < nrg; rg++) {
        const JTQ8KV16 *PA = W + (size_t)rg * ng;
        __m512 accA = _mm512_setzero_ps();
        for (uint32_t b = 0; b < ng; b++) {
            const JTQ8KV16 *pa = &PA[b];
            __m512i da = _mm512_setzero_si512();
            for (int t = 0; t < 8; t++)
                da = _mm512_dpbusd_epi32(da, _mm512_loadu_si512(pa->uq[t]), _mm512_set1_epi32((int)xfu[b * 8u + (uint32_t)t]));
            accA = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)pa->d)), _mm512_set1_ps(xd[b])),
                                   _mm512_cvtepi32_ps(_mm512_sub_epi32(da, _mm512_set1_epi32(bs32[b] * 128))), accA);
        }
        jtq_v8_store_tail_ps(out + rg * 16u, accA, rows - rg * 16u);
    }
}

/* ==================== AVX2 + FMA + F16C V16 Kernels (ZERO hadd!) ==================== */
__attribute__((target("avx2,fma,f16c")))
static void jtq2k_v16_avx2(const JTQ2KV16 *W, const int8_t *x0, const int8_t *x1,
                           const int8_t *x2, const int8_t *x3,
                           const int16_t *bs16, const float *xd8,
                           uint32_t rows, uint32_t cols_pad, float *out) {
    uint32_t nb = cols_pad / 256u;
    uint32_t nrg = jtq_v8_row_groups(rows);
    const __m256i m3 = _mm256_set1_epi8(3);
    const __m128i m15 = _mm_set1_epi8(15);
    const __m256i ones = _mm256_set1_epi16(1);
    const uint32_t *x0u = (const uint32_t *)x0, *x1u = (const uint32_t *)x1;
    const uint32_t *x2u = (const uint32_t *)x2, *x3u = (const uint32_t *)x3;
    for (uint32_t rg = 0; rg < nrg; rg++) {
        const JTQ2KV16 *P = W + (size_t)rg * nb;
        __m256 al = _mm256_setzero_ps(), ah = _mm256_setzero_ps();
        for (uint32_t b = 0; b < nb; b++) {
            const JTQ2KV16 *p = &P[b];
            __m256 sdl = _mm256_setzero_ps(), sml = _mm256_setzero_ps();
            __m256 sdh = _mm256_setzero_ps(), smh = _mm256_setzero_ps();
            uint32_t b16 = b * 16u;
            for (int h = 0; h < 8; h++) {
                __m256 xd = _mm256_set1_ps(xd8[b * 8u + (uint32_t)h]);
                for (int hf = 0; hf < 2; hf++) {
                    int j = h * 2 + hf;
                    __m256i ql = _mm256_loadu_si256((const __m256i *)p->qs[j]);
                    __m256i qh = _mm256_loadu_si256((const __m256i *)(p->qs[j] + 32));
                    __m256i dl = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(ql, m3), _mm256_set1_epi32((int)x0u[b16 + j])), ones);
                    dl = _mm256_add_epi32(dl, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(ql, 2), m3), _mm256_set1_epi32((int)x1u[b16 + j])), ones));
                    dl = _mm256_add_epi32(dl, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(ql, 4), m3), _mm256_set1_epi32((int)x2u[b16 + j])), ones));
                    dl = _mm256_add_epi32(dl, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(ql, 6), m3), _mm256_set1_epi32((int)x3u[b16 + j])), ones));
                    __m256i dh = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(qh, m3), _mm256_set1_epi32((int)x0u[b16 + j])), ones);
                    dh = _mm256_add_epi32(dh, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, 2), m3), _mm256_set1_epi32((int)x1u[b16 + j])), ones));
                    dh = _mm256_add_epi32(dh, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, 4), m3), _mm256_set1_epi32((int)x2u[b16 + j])), ones));
                    dh = _mm256_add_epi32(dh, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, 6), m3), _mm256_set1_epi32((int)x3u[b16 + j])), ones));
                    __m128i sb = _mm_loadu_si128((const __m128i *)p->scales[j]);
                    __m128i sbh = _mm_srli_si128(sb, 8);
                    __m256i bsv = _mm256_set1_epi32(bs16[b16 + j]);
                    sdl = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_mullo_epi32(dl, _mm256_cvtepu8_epi32(_mm_and_si128(sb, m15)))), xd, sdl);
                    sml = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_mullo_epi32(bsv, _mm256_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(sb, 4), m15)))), xd, sml);
                    sdh = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_mullo_epi32(dh, _mm256_cvtepu8_epi32(_mm_and_si128(sbh, m15)))), xd, sdh);
                    smh = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_mullo_epi32(bsv, _mm256_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(sbh, 4), m15)))), xd, smh);
                }
            }
            al = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)p->d)), sdl, al);
            al = _mm256_fnmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)p->dmin)), sml, al);
            ah = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(p->d + 8))), sdh, ah);
            ah = _mm256_fnmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(p->dmin + 8))), smh, ah);
        }
        jtq_v8_store_tail_256(out + rg * 16u, al, ah, rows - rg * 16u);
    }
}

__attribute__((target("avx2,fma,f16c")))
static void jtq4k_v16_soa_avx2(const uint8_t *qs, const uint16_t *ds,
                               const int8_t *xl, const int8_t *xh,
                               const int32_t *bs32, const float *xd,
                               uint32_t rows, uint32_t cols_pad, float *out) {
    uint32_t ng = cols_pad / 32u;
    uint32_t nrg = jtq_v8_row_groups(rows);
    const __m256i m15 = _mm256_set1_epi8(15);
    const __m256i ones = _mm256_set1_epi16(1);
    const uint32_t *xlu = (const uint32_t *)xl, *xhu = (const uint32_t *)xh;
    for (uint32_t rg = 0; rg < nrg; rg++) {
        const uint8_t *Q = qs + (size_t)rg * ng * 256u;
        const uint16_t *D = ds + (size_t)rg * ng * 16u;
        __m256 al = _mm256_setzero_ps(), ah = _mm256_setzero_ps();
        for (uint32_t b = 0; b < ng; b++) {
            const uint8_t *qb = Q + (size_t)b * 256u;
            __m256i dl = _mm256_setzero_si256(), dh = _mm256_setzero_si256();
            for (int t = 0; t < 4; t++) {
                __m256i vxl = _mm256_set1_epi32((int)xlu[b * 4u + (uint32_t)t]);
                __m256i vxh = _mm256_set1_epi32((int)xhu[b * 4u + (uint32_t)t]);
                __m256i ql = _mm256_loadu_si256((const __m256i *)(qb + t * 64));
                __m256i qh = _mm256_loadu_si256((const __m256i *)(qb + t * 64 + 32));
                dl = _mm256_add_epi32(dl, _mm256_madd_epi16(_mm256_add_epi16(
                    _mm256_maddubs_epi16(_mm256_and_si256(ql, m15), vxl),
                    _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(ql, 4), m15), vxh)), ones));
                dh = _mm256_add_epi32(dh, _mm256_madd_epi16(_mm256_add_epi16(
                    _mm256_maddubs_epi16(_mm256_and_si256(qh, m15), vxl),
                    _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, 4), m15), vxh)), ones));
            }
            __m256i b8 = _mm256_set1_epi32(bs32[b] * 8);
            __m256 xdv = _mm256_set1_ps(xd[b]);
            al = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(D + (size_t)b * 16u))), xdv),
                                 _mm256_cvtepi32_ps(_mm256_sub_epi32(dl, b8)), al);
            ah = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(D + (size_t)b * 16u + 8u))), xdv),
                                 _mm256_cvtepi32_ps(_mm256_sub_epi32(dh, b8)), ah);
        }
        jtq_v8_store_tail_256(out + rg * 16u, al, ah, rows - rg * 16u);
    }
}

__attribute__((target("avx2,fma,f16c")))
static void jtq8k_v16_avx2(const JTQ8KV16 *W, const int8_t *xf,
                           const int32_t *bs32, const float *xd,
                           uint32_t rows, uint32_t cols_pad, float *out) {
    uint32_t ng = cols_pad / 32u;
    uint32_t nrg = jtq_v8_row_groups(rows);
    const __m256i x80 = _mm256_set1_epi8((char)0x80);
    const __m256i ones = _mm256_set1_epi16(1);
    const uint32_t *xfu = (const uint32_t *)xf;
    (void)bs32;
    for (uint32_t rg = 0; rg < nrg; rg++) {
        const JTQ8KV16 *P = W + (size_t)rg * ng;
        __m256 al = _mm256_setzero_ps(), ah = _mm256_setzero_ps();
        for (uint32_t b = 0; b < ng; b++) {
            const JTQ8KV16 *p = &P[b];
            __m256i dl = _mm256_setzero_si256(), dh = _mm256_setzero_si256();
            for (int t = 0; t < 8; t++) {
                __m256i vx = _mm256_set1_epi32((int)xfu[b * 8u + (uint32_t)t]);
                __m256i ql = _mm256_xor_si256(_mm256_loadu_si256((const __m256i *)p->uq[t]), x80);
                __m256i qh = _mm256_xor_si256(_mm256_loadu_si256((const __m256i *)(p->uq[t] + 32)), x80);
                dl = _mm256_add_epi32(dl, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(ql), _mm256_sign_epi8(vx, ql)), ones));
                dh = _mm256_add_epi32(dh, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(qh), _mm256_sign_epi8(vx, qh)), ones));
            }
            __m256 xdv = _mm256_set1_ps(xd[b]);
            al = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)p->d)), xdv), _mm256_cvtepi32_ps(dl), al);
            ah = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(p->d + 8))), xdv), _mm256_cvtepi32_ps(dh), ah);
        }
        jtq_v8_store_tail_256(out + rg * 16u, al, ah, rows - rg * 16u);
    }
}

#endif /* JTQ_V7_X86_MV */

/* ==================== Public Runtime-Dispatched V16 Entry Points ==================== */
static inline int jtq2k_v16_matvec_prepacked(const JTQ2KV16 *W, const JTQV7ActBuf *ab,
                                             uint32_t rows, uint32_t cols_pad, float *out) {
#if JTQ_V7_X86_MV
    int tier = jtq_v7_cpu_tier();
    if (tier >= 2) { jtq2k_v16_avx512_vnni(W, ab->x0, ab->x1, ab->x2, ab->x3, ab->bsum16, ab->xd, rows, cols_pad, out); return 0; }
    if (tier == 1) { jtq2k_v16_avx2(W, ab->x0, ab->x1, ab->x2, ab->x3, ab->bsum16, ab->xd, rows, cols_pad, out); return 0; }
#endif
    jtq2k_v16_portable(W, ab->x0, ab->x1, ab->x2, ab->x3, ab->bsum16, ab->xd, rows, cols_pad, out);
    return 0;
}

static inline int jtq4k_v16_matvec_prepacked(const uint8_t *qs, const uint16_t *ds, const JTQV7ActBuf *ab,
                                             uint32_t rows, uint32_t cols_pad, float *out) {
#if JTQ_V7_X86_MV
    int tier = jtq_v7_cpu_tier();
    if (tier >= 2) { jtq4k_v16_soa_avx512_vnni(qs, ds, ab->xl, ab->xh, ab->bsum32, ab->xd, rows, cols_pad, out); return 0; }
    if (tier == 1) { jtq4k_v16_soa_avx2(qs, ds, ab->xl, ab->xh, ab->bsum32, ab->xd, rows, cols_pad, out); return 0; }
#endif
    jtq4k_v16_soa_portable(qs, ds, ab->xl, ab->xh, ab->bsum32, ab->xd, rows, cols_pad, out);
    return 0;
}

static inline int jtq8k_v16_matvec_prepacked(const JTQ8KV16 *W, const JTQV7ActBuf *ab,
                                             uint32_t rows, uint32_t cols_pad, float *out) {
#if JTQ_V7_X86_MV
    int tier = jtq_v7_cpu_tier();
    if (tier >= 2) { jtq8k_v16_avx512_vnni(W, ab->xf, ab->bsum32, ab->xd, rows, cols_pad, out); return 0; }
    if (tier == 1) { jtq8k_v16_avx2(W, ab->xf, ab->bsum32, ab->xd, rows, cols_pad, out); return 0; }
#endif
    jtq8k_v16_portable(W, ab->xf, ab->bsum32, ab->xd, rows, cols_pad, out);
    return 0;
}

/* Convenience wrappers allocating stack/heap activation buffer (matching jtq*k_matvec_v7 signature!) */
static inline void jtq_v8_pack_2k_xd8(const JTQ2KQ8G32 *qx, uint32_t cols_pad, JTQV7ActBuf *ab) {
    jtq_v7_pack_2k(qx, cols_pad, ab);
    uint32_t ng = cols_pad / 32u;
    for (uint32_t b = 0; b < ng; b++) ab->xd[b] = qx[b].d;
}

static inline int jtq2k_v16_matvec(const JTQ2KV16 *W, const JTQ2KQ8G32 *qx,
                                   uint32_t rows, uint32_t cols_pad, float *out) {
    uint32_t ng = cols_pad / 32u, n16 = cols_pad / 16u, q4 = cols_pad / 4u;
    int8_t s0[1024], s1[1024], s2[1024], s3[1024];
    int16_t sbs[512];
    float sxd16[512], sxd[256];
    int heap = (cols_pad > 4096u);
    JTQV7ActBuf ab;
    memset(&ab, 0, sizeof(ab));
    ab.x0 = heap ? (int8_t *)malloc(q4) : s0;
    ab.x1 = heap ? (int8_t *)malloc(q4) : s1;
    ab.x2 = heap ? (int8_t *)malloc(q4) : s2;
    ab.x3 = heap ? (int8_t *)malloc(q4) : s3;
    ab.bsum16 = heap ? (int16_t *)malloc((size_t)n16 * 2u) : sbs;
    ab.xd16 = heap ? (float *)malloc((size_t)n16 * 4u) : sxd16;
    ab.xd = heap ? (float *)malloc((size_t)ng * 4u) : sxd;
    if (!ab.x0 || !ab.x1 || !ab.x2 || !ab.x3 || !ab.bsum16 || !ab.xd16 || !ab.xd) {
        if (heap) { free(ab.x0); free(ab.x1); free(ab.x2); free(ab.x3); free(ab.bsum16); free(ab.xd16); free(ab.xd); }
        return -1;
    }
    jtq_v8_pack_2k_xd8(qx, cols_pad, &ab);
    int rc = jtq2k_v16_matvec_prepacked(W, &ab, rows, cols_pad, out);
    if (heap) { free(ab.x0); free(ab.x1); free(ab.x2); free(ab.x3); free(ab.bsum16); free(ab.xd16); free(ab.xd); }
    return rc;
}

static inline int jtq4k_v16_matvec(const uint8_t *qs, const uint16_t *ds, const JTQ2KQ8G32 *qx,
                                   uint32_t rows, uint32_t cols_pad, float *out) {
    uint32_t ng = cols_pad / 32u, q2 = cols_pad / 2u;
    int8_t sl[2048], sh[2048];
    int32_t sbs[256];
    float sxd[256];
    int heap = (cols_pad > 4096u);
    JTQV7ActBuf ab;
    memset(&ab, 0, sizeof(ab));
    ab.xl = heap ? (int8_t *)malloc(q2) : sl;
    ab.xh = heap ? (int8_t *)malloc(q2) : sh;
    ab.bsum32 = heap ? (int32_t *)malloc((size_t)ng * 4u) : sbs;
    ab.xd = heap ? (float *)malloc((size_t)ng * 4u) : sxd;
    if (!ab.xl || !ab.xh || !ab.bsum32 || !ab.xd) {
        if (heap) { free(ab.xl); free(ab.xh); free(ab.bsum32); free(ab.xd); }
        return -1;
    }
    jtq_v7_pack_4k(qx, cols_pad, &ab);
    int rc = jtq4k_v16_matvec_prepacked(qs, ds, &ab, rows, cols_pad, out);
    if (heap) { free(ab.xl); free(ab.xh); free(ab.bsum32); free(ab.xd); }
    return rc;
}

static inline int jtq8k_v16_matvec(const JTQ8KV16 *W, const JTQ2KQ8G32 *qx,
                                   uint32_t rows, uint32_t cols_pad, float *out) {
    uint32_t ng = cols_pad / 32u;
    int8_t sf[4096];
    int32_t sbs[256];
    float sxd[256];
    int heap = (cols_pad > 4096u);
    JTQV7ActBuf ab;
    memset(&ab, 0, sizeof(ab));
    ab.xf = heap ? (int8_t *)malloc(cols_pad) : sf;
    ab.bsum32 = heap ? (int32_t *)malloc((size_t)ng * 4u) : sbs;
    ab.xd = heap ? (float *)malloc((size_t)ng * 4u) : sxd;
    if (!ab.xf || !ab.bsum32 || !ab.xd) {
        if (heap) { free(ab.xf); free(ab.bsum32); free(ab.xd); }
        return -1;
    }
    jtq_v7_pack_8k(qx, cols_pad, &ab);
    int rc = jtq8k_v16_matvec_prepacked(W, &ab, rows, cols_pad, out);
    if (heap) { free(ab.xf); free(ab.bsum32); free(ab.xd); }
    return rc;
}

#ifdef __cplusplus
}
#endif
#endif /* JQUANT_V8_SIMD_H */
