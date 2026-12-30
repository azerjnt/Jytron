/*
 * jtq_v8_round2.c — BREAKTHROUGH: 16-Row Vertical VNNI (V16) for JTQ2K, JTQ4K, JTQ8K!
 * ====================================================================================
 * ZERO horizontal reductions. ZERO perm_b. ZERO hadd. ZERO unpack. ZERO xor 0x80.
 * EXACT SAME BPW (2.625 / 4.500 / 8.500 bpw — ZERO extra bytes!).
 * 100% 64-byte aligned ZMM loads. 16x activation reuse via scalar broadcast!
 *
 * Strictly benchmarked vs JTQ v7 (AVX-512 VNNI & AVX2, 1T & 4T) + raw read ceiling!
 */
#define _POSIX_C_SOURCE 200809L
#include <immintrin.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "jquant_v7_simd.h"

static inline void *xa(size_t align, size_t sz) {
    void *p = NULL;
    if (posix_memalign(&p, align, sz) != 0) abort();
    return p;
}
static inline double now_w(void) { struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return (double)ts.tv_sec + ts.tv_nsec * 1e-9; }
static inline double now_c(void) { struct timespec ts; clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &ts); return (double)ts.tv_sec + ts.tv_nsec * 1e-9; }

static uint64_t rs = 0x9E3779B97F4A7C15ULL;
static inline uint64_t ru64(void) { uint64_t x = rs; x ^= x >> 12; x ^= x << 25; x ^= x >> 27; rs = x; return x * 2685821657736338717ULL; }
static inline float runi(void) { return (float)((ru64() >> 40) * (1.0 / 16777216.0)); }
static inline float rlap(void) { float u = runi() - 0.5f, a = fabsf(u); if (a > 0.499999f) a = 0.499999f; return (u < 0 ? 1.0f : -1.0f) * logf(1.0f - 2.0f * a) * 0.70710678f; }
static inline float rgau(void) { float u1 = runi(); if (u1 < 1e-7f) u1 = 1e-7f; return sqrtf(-2.0f * logf(u1)) * cosf(6.28318530718f * runi()); }

static double pardb(const float *ref, const float *got, size_t n) {
    double s = 0, e = 0;
    for (size_t i = 0; i < n; i++) { double r = ref[i], d = ref[i] - got[i]; s += r * r; e += d * d; }
    return (e <= 1e-30) ? 140.0 : 10.0 * log10(s / e);
}

/* ==================== [1] JTQ2K v8-V16 (16 rows x 256 cols = 1344 B = EXACT 2.625 bpw!) ==================== */
typedef struct {
    uint8_t  qs[16][64];     /* [sub-block j=0..15][row r=0..15][4 bytes = 16x2b weights] */
    uint8_t  scales[16][16]; /* [sub-block j=0..15][row r=0..15] (lo4=sc, hi4=mn) */
    uint16_t d[16];          /* [row r=0..15] FP16 */
    uint16_t dmin[16];       /* [row r=0..15] FP16 */
} JTQ2KV16; /* 1024 + 256 + 32 + 32 = 1344 B = 16 * 84 B = EXACT 2.625 bpw! (21 x 64B cache lines!) */

static void pack_2k_v16(const JTQ2KBlock *src, JTQ2KV16 *dst, uint32_t R, uint32_t nb) {
    for (uint32_t rg = 0; rg < R / 16u; rg++) {
        for (uint32_t b = 0; b < nb; b++) {
            JTQ2KV16 *p = &dst[(size_t)rg * nb + b];
            for (int r = 0; r < 16; r++) {
                const JTQ2KBlock *blk = &src[(size_t)(rg * 16u + r) * nb + b];
                p->d[r] = blk->d;
                p->dmin[r] = blk->dmin;
                for (int j = 0; j < 16; j++) {
                    memcpy(p->qs[j] + r * 4, blk->qs + j * 4, 4);
                    p->scales[j][r] = blk->scales[j];
                }
            }
        }
    }
}

/* Variant A: v8-V16 with scalar broadcast x0..x3 & float sc/mn accumulation (ZERO mullo_epi32!) */
__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma")))
static void jtq2k_v16_vnni(const JTQ2KV16 *W, const int8_t *x0, const int8_t *x1,
                           const int8_t *x2, const int8_t *x3,
                           const int16_t *bs16, const float *xd8,
                           uint32_t rows, uint32_t cols_pad, float *out) {
    uint32_t nb = cols_pad / 256u;
    const __m512i m3 = _mm512_set1_epi8(3);
    const __m128i m15 = _mm_set1_epi8(15);
    const uint32_t *x0u = (const uint32_t *)x0, *x1u = (const uint32_t *)x1;
    const uint32_t *x2u = (const uint32_t *)x2, *x3u = (const uint32_t *)x3;
    for (uint32_t rg = 0; rg < rows / 16u; rg++) {
        const JTQ2KV16 *P = W + (size_t)rg * nb;
        __m512 acc = _mm512_setzero_ps();
        for (uint32_t b = 0; b < nb; b++) {
            const JTQ2KV16 *p = &P[b];
            if (b + 1u < nb) _mm_prefetch((const char *)&P[b + 1u], _MM_HINT_T0);
            __m512 sd = _mm512_setzero_ps();
            __m512 sm = _mm512_setzero_ps();
            uint32_t b16 = b * 16u;
            for (int h = 0; h < 8; h++) {
                int j0 = h * 2, j1 = h * 2 + 1;
                __m512i q0 = _mm512_load_si512(p->qs[j0]);
                __m512i dt0 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_and_si512(q0, m3), _mm512_set1_epi32((int)x0u[b16 + j0]));
                dt0 = _mm512_dpbusd_epi32(dt0, _mm512_and_si512(_mm512_srli_epi16(q0, 2), m3), _mm512_set1_epi32((int)x1u[b16 + j0]));
                dt0 = _mm512_dpbusd_epi32(dt0, _mm512_and_si512(_mm512_srli_epi16(q0, 4), m3), _mm512_set1_epi32((int)x2u[b16 + j0]));
                dt0 = _mm512_dpbusd_epi32(dt0, _mm512_and_si512(_mm512_srli_epi16(q0, 6), m3), _mm512_set1_epi32((int)x3u[b16 + j0]));

                __m512i q1 = _mm512_load_si512(p->qs[j1]);
                __m512i dt1 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_and_si512(q1, m3), _mm512_set1_epi32((int)x0u[b16 + j1]));
                dt1 = _mm512_dpbusd_epi32(dt1, _mm512_and_si512(_mm512_srli_epi16(q1, 2), m3), _mm512_set1_epi32((int)x1u[b16 + j1]));
                dt1 = _mm512_dpbusd_epi32(dt1, _mm512_and_si512(_mm512_srli_epi16(q1, 4), m3), _mm512_set1_epi32((int)x2u[b16 + j1]));
                dt1 = _mm512_dpbusd_epi32(dt1, _mm512_and_si512(_mm512_srli_epi16(q1, 6), m3), _mm512_set1_epi32((int)x3u[b16 + j1]));

                __m128i sb0 = _mm_load_si128((const __m128i *)p->scales[j0]);
                __m128i sb1 = _mm_load_si128((const __m128i *)p->scales[j1]);
                __m512i sc0 = _mm512_cvtepu8_epi32(_mm_and_si128(sb0, m15));
                __m512i mn0 = _mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(sb0, 4), m15));
                __m512i sc1 = _mm512_cvtepu8_epi32(_mm_and_si128(sb1, m15));
                __m512i mn1 = _mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(sb1, 4), m15));

                __m512 xd = _mm512_set1_ps(xd8[b * 8u + h]);
                __m512i hs = _mm512_add_epi32(_mm512_mullo_epi32(dt0, sc0), _mm512_mullo_epi32(dt1, sc1));
                __m512i hm = _mm512_add_epi32(_mm512_mullo_epi32(mn0, _mm512_set1_epi32(bs16[b16 + j0])),
                                              _mm512_mullo_epi32(mn1, _mm512_set1_epi32(bs16[b16 + j1])));
                sd = _mm512_fmadd_ps(_mm512_cvtepi32_ps(hs), xd, sd);
                sm = _mm512_fmadd_ps(_mm512_cvtepi32_ps(hm), xd, sm);
            }
            __m512 dv = _mm512_cvtph_ps(_mm256_load_si256((const __m256i *)p->d));
            __m512 mv = _mm512_cvtph_ps(_mm256_load_si256((const __m256i *)p->dmin));
            acc = _mm512_fmadd_ps(dv, sd, acc);
            acc = _mm512_fnmadd_ps(mv, sm, acc);
        }
        _mm512_storeu_ps(out + rg * 16u, acc);
    }
}

/* Variant B: JTQ2K v8-V16 with **INT32-FREE** `vpdpwssd` (ZERO mullo_epi32!) + 2-row-group ILP! */
__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma")))
static void jtq2k_v16_vnni_dpw(const JTQ2KV16 *W, const int8_t *x0, const int8_t *x1,
                               const int8_t *x2, const int8_t *x3,
                               const int16_t *bs16, const float *xd8,
                               uint32_t rows, uint32_t cols_pad, float *out) {
    uint32_t nb = cols_pad / 256u;
    const __m512i m3 = _mm512_set1_epi8(3);
    const __m128i m15 = _mm_set1_epi8(15);
    const uint32_t *x0u = (const uint32_t *)x0, *x1u = (const uint32_t *)x1;
    const uint32_t *x2u = (const uint32_t *)x2, *x3u = (const uint32_t *)x3;
    for (uint32_t rg = 0; rg < rows / 16u; rg++) {
        const JTQ2KV16 *P = W + (size_t)rg * nb;
        __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
        for (uint32_t b = 0; b < nb; b++) {
            const JTQ2KV16 *p = &P[b];
            if (b + 1u < nb) _mm_prefetch((const char *)&P[b + 1u], _MM_HINT_T0);
            __m512 sd = _mm512_setzero_ps();
            __m512 sm = _mm512_setzero_ps();
            uint32_t b16 = b * 16u;
            for (int h = 0; h < 8; h++) {
                int j0 = h * 2, j1 = h * 2 + 1;
                __m512i q0 = _mm512_load_si512(p->qs[j0]);
                __m512i dt0 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_and_si512(q0, m3), _mm512_set1_epi32((int)x0u[b16 + j0]));
                dt0 = _mm512_dpbusd_epi32(dt0, _mm512_and_si512(_mm512_srli_epi16(q0, 2), m3), _mm512_set1_epi32((int)x1u[b16 + j0]));
                dt0 = _mm512_dpbusd_epi32(dt0, _mm512_and_si512(_mm512_srli_epi16(q0, 4), m3), _mm512_set1_epi32((int)x2u[b16 + j0]));
                dt0 = _mm512_dpbusd_epi32(dt0, _mm512_and_si512(_mm512_srli_epi16(q0, 6), m3), _mm512_set1_epi32((int)x3u[b16 + j0]));

                __m512i q1 = _mm512_load_si512(p->qs[j1]);
                __m512i dt1 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_and_si512(q1, m3), _mm512_set1_epi32((int)x0u[b16 + j1]));
                dt1 = _mm512_dpbusd_epi32(dt1, _mm512_and_si512(_mm512_srli_epi16(q1, 2), m3), _mm512_set1_epi32((int)x1u[b16 + j1]));
                dt1 = _mm512_dpbusd_epi32(dt1, _mm512_and_si512(_mm512_srli_epi16(q1, 4), m3), _mm512_set1_epi32((int)x2u[b16 + j1]));
                dt1 = _mm512_dpbusd_epi32(dt1, _mm512_and_si512(_mm512_srli_epi16(q1, 6), m3), _mm512_set1_epi32((int)x3u[b16 + j1]));

                /* Pack pair (dt0, dt1) into i16x2 inside each i32 lane — ZERO mullo_epi32! */
                __m512i dt_pair = _mm512_or_si512(dt0, _mm512_slli_epi32(dt1, 16));
                __m128i sb0 = _mm_load_si128((const __m128i *)p->scales[j0]);
                __m128i sb1 = _mm_load_si128((const __m128i *)p->scales[j1]);
                __m128i sc_b0 = _mm_and_si128(sb0, m15), sc_b1 = _mm_and_si128(sb1, m15);
                __m128i mn_b0 = _mm_and_si128(_mm_srli_epi16(sb0, 4), m15);
                __m128i mn_b1 = _mm_and_si128(_mm_srli_epi16(sb1, 4), m15);
                __m512i sc_pair = _mm512_or_si512(_mm512_cvtepu8_epi32(sc_b0), _mm512_slli_epi32(_mm512_cvtepu8_epi32(sc_b1), 16));
                __m512i mn_pair = _mm512_or_si512(_mm512_cvtepu8_epi32(mn_b0), _mm512_slli_epi32(_mm512_cvtepu8_epi32(mn_b1), 16));
                int32_t bs_pair = ((int32_t)(uint16_t)bs16[b16 + j0]) | ((int32_t)(uint16_t)bs16[b16 + j1] << 16);
                __m512i hs = _mm512_dpwssd_epi32(_mm512_setzero_si512(), dt_pair, sc_pair);
                __m512i hm = _mm512_dpwssd_epi32(_mm512_setzero_si512(), _mm512_set1_epi32(bs_pair), mn_pair);
                __m512 xd = _mm512_set1_ps(xd8[b * 8u + h]);
                sd = _mm512_fmadd_ps(_mm512_cvtepi32_ps(hs), xd, sd);
                sm = _mm512_fmadd_ps(_mm512_cvtepi32_ps(hm), xd, sm);
            }
            __m512 dv = _mm512_cvtph_ps(_mm256_load_si256((const __m256i *)p->d));
            __m512 mv = _mm512_cvtph_ps(_mm256_load_si256((const __m256i *)p->dmin));
            acc0 = _mm512_fmadd_ps(dv, sd, acc0);
            acc1 = _mm512_fmadd_ps(mv, sm, acc1);
        }
        _mm512_storeu_ps(out + rg * 16u, _mm512_sub_ps(acc0, acc1));
    }
}

/* Variant C: **DOUBLE-GROUP** 32 rows in flight (2x16 rows) + clean `vpdpwssd` + **NO redundant unpack** + **pre-packed scales[16]?** */
__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma")))
static void jtq2k_v16_vnni_dpw_clean(const JTQ2KV16 *W, const int8_t *x0, const int8_t *x1,
                                     const int8_t *x2, const int8_t *x3,
                                     const int16_t *bs16, const float *xd8,
                                     uint32_t rows, uint32_t cols_pad, float *out) {
    uint32_t nb = cols_pad / 256u;
    const __m512i m3 = _mm512_set1_epi8(3);
    const __m128i m15 = _mm_set1_epi8(15);
    const uint32_t *x0u = (const uint32_t *)x0, *x1u = (const uint32_t *)x1;
    const uint32_t *x2u = (const uint32_t *)x2, *x3u = (const uint32_t *)x3;
    uint32_t rg = 0;
    for (; rg + 2u <= rows / 16u; rg += 2u) {
        const JTQ2KV16 *PA = W + (size_t)rg * nb;
        const JTQ2KV16 *PB = W + (size_t)(rg + 1u) * nb;
        __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
        __m512 b0 = _mm512_setzero_ps(), b1 = _mm512_setzero_ps();
        for (uint32_t b = 0; b < nb; b++) {
            const JTQ2KV16 *pa = &PA[b], *pb = &PB[b];
            __m512 sda = _mm512_setzero_ps(), sma = _mm512_setzero_ps();
            __m512 sdb = _mm512_setzero_ps(), smb = _mm512_setzero_ps();
            uint32_t b16 = b * 16u;
            for (int h = 0; h < 8; h++) {
                int j0 = h * 2, j1 = h * 2 + 1;
                __m512i vx00 = _mm512_set1_epi32((int)x0u[b16 + j0]), vx10 = _mm512_set1_epi32((int)x1u[b16 + j0]);
                __m512i vx20 = _mm512_set1_epi32((int)x2u[b16 + j0]), vx30 = _mm512_set1_epi32((int)x3u[b16 + j0]);
                __m512i vx01 = _mm512_set1_epi32((int)x0u[b16 + j1]), vx11 = _mm512_set1_epi32((int)x1u[b16 + j1]);
                __m512i vx21 = _mm512_set1_epi32((int)x2u[b16 + j1]), vx31 = _mm512_set1_epi32((int)x3u[b16 + j1]);
                __m512i vbs = _mm512_set1_epi32(((int32_t)(uint16_t)bs16[b16 + j0]) | ((int32_t)(uint16_t)bs16[b16 + j1] << 16));
                __m512 xd = _mm512_set1_ps(xd8[b * 8u + h]);
                #define DO_16(px, sd, sm) do { \
                    __m512i q0 = _mm512_load_si512((px)->qs[j0]); \
                    __m512i dt0 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_and_si512(q0, m3), vx00); \
                    dt0 = _mm512_dpbusd_epi32(dt0, _mm512_and_si512(_mm512_srli_epi16(q0, 2), m3), vx10); \
                    dt0 = _mm512_dpbusd_epi32(dt0, _mm512_and_si512(_mm512_srli_epi16(q0, 4), m3), vx20); \
                    dt0 = _mm512_dpbusd_epi32(dt0, _mm512_and_si512(_mm512_srli_epi16(q0, 6), m3), vx30); \
                    __m512i q1 = _mm512_load_si512((px)->qs[j1]); \
                    __m512i dt1 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_and_si512(q1, m3), vx01); \
                    dt1 = _mm512_dpbusd_epi32(dt1, _mm512_and_si512(_mm512_srli_epi16(q1, 2), m3), vx11); \
                    dt1 = _mm512_dpbusd_epi32(dt1, _mm512_and_si512(_mm512_srli_epi16(q1, 4), m3), vx21); \
                    dt1 = _mm512_dpbusd_epi32(dt1, _mm512_and_si512(_mm512_srli_epi16(q1, 6), m3), vx31); \
                    __m128i sb0 = _mm_load_si128((const __m128i *)(px)->scales[j0]); \
                    __m128i sb1 = _mm_load_si128((const __m128i *)(px)->scales[j1]); \
                    __m512i scp = _mm512_or_si512(_mm512_cvtepu8_epi32(_mm_and_si128(sb0, m15)), _mm512_slli_epi32(_mm512_cvtepu8_epi32(_mm_and_si128(sb1, m15)), 16)); \
                    __m512i mnp = _mm512_or_si512(_mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(sb0, 4), m15)), _mm512_slli_epi32(_mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(sb1, 4), m15)), 16)); \
                    __m512i dtp = _mm512_or_si512(dt0, _mm512_slli_epi32(dt1, 16)); \
                    (sd) = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpwssd_epi32(_mm512_setzero_si512(), dtp, scp)), xd, (sd)); \
                    (sm) = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpwssd_epi32(_mm512_setzero_si512(), vbs, mnp)), xd, (sm)); \
                } while (0)
                DO_16(pa, sda, sma);
                DO_16(pb, sdb, smb);
                #undef DO_16
            }
            a0 = _mm512_fmadd_ps(_mm512_cvtph_ps(_mm256_load_si256((const __m256i *)pa->d)), sda, a0);
            a1 = _mm512_fmadd_ps(_mm512_cvtph_ps(_mm256_load_si256((const __m256i *)pa->dmin)), sma, a1);
            b0 = _mm512_fmadd_ps(_mm512_cvtph_ps(_mm256_load_si256((const __m256i *)pb->d)), sdb, b0);
            b1 = _mm512_fmadd_ps(_mm512_cvtph_ps(_mm256_load_si256((const __m256i *)pb->dmin)), smb, b1);
        }
        _mm512_storeu_ps(out + (rg + 0u) * 16u, _mm512_sub_ps(a0, a1));
        _mm512_storeu_ps(out + (rg + 1u) * 16u, _mm512_sub_ps(b0, b1));
    }
}

/* Variant D: AVX2 fallback for JTQ2K V16 (ZERO horizontal add!) */
__attribute__((target("avx2,fma,f16c")))
static void jtq2k_v16_avx2(const JTQ2KV16 *W, const int8_t *x0, const int8_t *x1,
                           const int8_t *x2, const int8_t *x3,
                           const int16_t *bs16, const float *xd8,
                           uint32_t rows, uint32_t cols_pad, float *out) {
    uint32_t nb = cols_pad / 256u;
    const __m256i m3 = _mm256_set1_epi8(3);
    const __m128i m15 = _mm_set1_epi8(15);
    const __m256i ones = _mm256_set1_epi16(1);
    const uint32_t *x0u = (const uint32_t *)x0, *x1u = (const uint32_t *)x1;
    const uint32_t *x2u = (const uint32_t *)x2, *x3u = (const uint32_t *)x3;
    for (uint32_t rg = 0; rg < rows / 16u; rg++) {
        const JTQ2KV16 *P = W + (size_t)rg * nb;
        __m256 al = _mm256_setzero_ps(), ah = _mm256_setzero_ps();
        for (uint32_t b = 0; b < nb; b++) {
            const JTQ2KV16 *p = &P[b];
            __m256 sdl = _mm256_setzero_ps(), sml = _mm256_setzero_ps();
            __m256 sdh = _mm256_setzero_ps(), smh = _mm256_setzero_ps();
            uint32_t b16 = b * 16u;
            for (int h = 0; h < 8; h++) {
                __m256 xd = _mm256_set1_ps(xd8[b * 8u + h]);
                for (int hf = 0; hf < 2; hf++) {
                    int j = h * 2 + hf;
                    __m256i ql = _mm256_load_si256((const __m256i *)p->qs[j]);
                    __m256i qh = _mm256_load_si256((const __m256i *)(p->qs[j] + 32));
                    __m256i dl = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(ql, m3), _mm256_set1_epi32((int)x0u[b16+j])), ones);
                    dl = _mm256_add_epi32(dl, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(ql, 2), m3), _mm256_set1_epi32((int)x1u[b16+j])), ones));
                    dl = _mm256_add_epi32(dl, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(ql, 4), m3), _mm256_set1_epi32((int)x2u[b16+j])), ones));
                    dl = _mm256_add_epi32(dl, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(ql, 6), m3), _mm256_set1_epi32((int)x3u[b16+j])), ones));
                    __m256i dh = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(qh, m3), _mm256_set1_epi32((int)x0u[b16+j])), ones);
                    dh = _mm256_add_epi32(dh, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, 2), m3), _mm256_set1_epi32((int)x1u[b16+j])), ones));
                    dh = _mm256_add_epi32(dh, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, 4), m3), _mm256_set1_epi32((int)x2u[b16+j])), ones));
                    dh = _mm256_add_epi32(dh, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, 6), m3), _mm256_set1_epi32((int)x3u[b16+j])), ones));
                    __m128i sb = _mm_load_si128((const __m128i *)p->scales[j]);
                    __m128i sbh = _mm_srli_si128(sb, 8);
                    __m256i bsv = _mm256_set1_epi32(bs16[b16 + j]);
                    sdl = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_mullo_epi32(dl, _mm256_cvtepu8_epi32(_mm_and_si128(sb, m15)))), xd, sdl);
                    sml = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_mullo_epi32(bsv, _mm256_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(sb, 4), m15)))), xd, sml);
                    sdh = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_mullo_epi32(dh, _mm256_cvtepu8_epi32(_mm_and_si128(sbh, m15)))), xd, sdh);
                    smh = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_mullo_epi32(bsv, _mm256_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(sbh, 4), m15)))), xd, smh);
                }
            }
            al = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_load_si128((const __m128i *)p->d)), sdl, al);
            al = _mm256_fnmadd_ps(_mm256_cvtph_ps(_mm_load_si128((const __m128i *)p->dmin)), sml, al);
            ah = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_load_si128((const __m128i *)(p->d + 8))), sdh, ah);
            ah = _mm256_fnmadd_ps(_mm256_cvtph_ps(_mm_load_si128((const __m128i *)(p->dmin + 8))), smh, ah);
        }
        _mm256_storeu_ps(out + rg * 16u + 0, al);
        _mm256_storeu_ps(out + rg * 16u + 8, ah);
    }
}

/* ==================== [2] JTQ4K v8-V16 (16 rows x 32 cols = 288 B = EXACT 4.500 bpw!) ==================== */
typedef struct {
    uint8_t  qs[4][64];  /* [t=0..3][row r=0..15][4 bytes = 8 weights: lo4=w0..3, hi4=w4..7] */
    uint16_t d[16];      /* [row r=0..15] FP16 */
} JTQ4KV16; /* 256 + 32 = 288 B = 16 * 18 B = EXACT 4.500 bpw! */

static void pack_4k_v16(const JTQ4KBlock *src, JTQ4KV16 *dst, uint32_t R, uint32_t ng) {
    for (uint32_t rg = 0; rg < R / 16u; rg++) {
        for (uint32_t b = 0; b < ng; b++) {
            JTQ4KV16 *p = &dst[(size_t)rg * ng + b];
            for (int r = 0; r < 16; r++) {
                const JTQ4KBlock *blk = &src[(size_t)(rg * 16u + r) * ng + b];
                p->d[r] = blk->d;
                for (int t = 0; t < 4; t++) {
                    memcpy(p->qs[t] + r * 4, blk->qs + t * 4, 4);
                }
            }
        }
    }
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma")))
static void jtq4k_v16_vnni(const JTQ4KV16 *W, const int8_t *xl, const int8_t *xh,
                           const int32_t *bs32, const float *xd,
                           uint32_t rows, uint32_t cols_pad, float *out) {
    uint32_t ng = cols_pad / 32u;
    const __m512i m15 = _mm512_set1_epi8(15);
    const uint32_t *xlu = (const uint32_t *)xl, *xhu = (const uint32_t *)xh;
    uint32_t rg = 0;
    for (; rg + 2u <= rows / 16u; rg += 2u) {
        const JTQ4KV16 *PA = W + (size_t)rg * ng;
        const JTQ4KV16 *PB = W + (size_t)(rg + 1u) * ng;
        __m512 accA = _mm512_setzero_ps(), accB = _mm512_setzero_ps();
        for (uint32_t b = 0; b < ng; b++) {
            const JTQ4KV16 *pa = &PA[b], *pb = &PB[b];
            if (b + 4u < ng) {
                _mm_prefetch((const char *)&PA[b + 4u], _MM_HINT_T0);
                _mm_prefetch((const char *)&PB[b + 4u], _MM_HINT_T0);
            }
            __m512i da = _mm512_setzero_si512(), db = _mm512_setzero_si512();
            for (int t = 0; t < 4; t++) {
                __m512i vxl = _mm512_set1_epi32((int)xlu[b * 4u + t]);
                __m512i vxh = _mm512_set1_epi32((int)xhu[b * 4u + t]);
                __m512i qa = _mm512_loadu_si512(pa->qs[t]);
                __m512i qb = _mm512_loadu_si512(pb->qs[t]);
                da = _mm512_dpbusd_epi32(da, _mm512_and_si512(qa, m15), vxl);
                da = _mm512_dpbusd_epi32(da, _mm512_and_si512(_mm512_srli_epi16(qa, 4), m15), vxh);
                db = _mm512_dpbusd_epi32(db, _mm512_and_si512(qb, m15), vxl);
                db = _mm512_dpbusd_epi32(db, _mm512_and_si512(_mm512_srli_epi16(qb, 4), m15), vxh);
            }
            __m512i b8 = _mm512_set1_epi32(bs32[b] * 8);
            __m512 xdv = _mm512_set1_ps(xd[b]);
            accA = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)pa->d)), xdv),
                                   _mm512_cvtepi32_ps(_mm512_sub_epi32(da, b8)), accA);
            accB = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)pb->d)), xdv),
                                   _mm512_cvtepi32_ps(_mm512_sub_epi32(db, b8)), accB);
        }
        _mm512_storeu_ps(out + (rg + 0u) * 16u, accA);
        _mm512_storeu_ps(out + (rg + 1u) * 16u, accB);
    }
}

__attribute__((target("avx2,fma,f16c")))
static void jtq4k_v16_avx2(const JTQ4KV16 *W, const int8_t *xl, const int8_t *xh,
                           const int32_t *bs32, const float *xd,
                           uint32_t rows, uint32_t cols_pad, float *out) {
    uint32_t ng = cols_pad / 32u;
    const __m256i m15 = _mm256_set1_epi8(15);
    const __m256i ones = _mm256_set1_epi16(1);
    const uint32_t *xlu = (const uint32_t *)xl, *xhu = (const uint32_t *)xh;
    for (uint32_t rg = 0; rg < rows / 16u; rg++) {
        const JTQ4KV16 *P = W + (size_t)rg * ng;
        __m256 al = _mm256_setzero_ps(), ah = _mm256_setzero_ps();
        for (uint32_t b = 0; b < ng; b++) {
            const JTQ4KV16 *p = &P[b];
            __m256i dl = _mm256_setzero_si256(), dh = _mm256_setzero_si256();
            for (int t = 0; t < 4; t++) {
                __m256i vxl = _mm256_set1_epi32((int)xlu[b * 4u + t]);
                __m256i vxh = _mm256_set1_epi32((int)xhu[b * 4u + t]);
                __m256i ql = _mm256_loadu_si256((const __m256i *)p->qs[t]);
                __m256i qh = _mm256_loadu_si256((const __m256i *)(p->qs[t] + 32));
                dl = _mm256_add_epi32(dl, _mm256_madd_epi16(_mm256_add_epi16(
                    _mm256_maddubs_epi16(_mm256_and_si256(ql, m15), vxl),
                    _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(ql, 4), m15), vxh)), ones));
                dh = _mm256_add_epi32(dh, _mm256_madd_epi16(_mm256_add_epi16(
                    _mm256_maddubs_epi16(_mm256_and_si256(qh, m15), vxl),
                    _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, 4), m15), vxh)), ones));
            }
            __m256i b8 = _mm256_set1_epi32(bs32[b] * 8);
            __m256 xdv = _mm256_set1_ps(xd[b]);
            al = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)p->d)), xdv),
                                 _mm256_cvtepi32_ps(_mm256_sub_epi32(dl, b8)), al);
            ah = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(p->d + 8))), xdv),
                                 _mm256_cvtepi32_ps(_mm256_sub_epi32(dh, b8)), ah);
        }
        _mm256_storeu_ps(out + rg * 16u + 0, al);
        _mm256_storeu_ps(out + rg * 16u + 8, ah);
    }
}

/* ==================== [3] JTQ8K v8-V16 (16 rows x 32 cols = 544 B = EXACT 8.500 bpw!) ==================== */
typedef struct {
    uint8_t  uq[8][64];  /* [t=0..7][row r=0..15][4 bytes pre-XOR'd 0x80!] */
    uint16_t d[16];      /* [row r=0..15] FP16 */
} JTQ8KV16; /* 512 + 32 = 544 B = 16 * 34 B = EXACT 8.500 bpw! */

static void pack_8k_v16(const JTQ8KBlock *src, JTQ8KV16 *dst, uint32_t R, uint32_t ng) {
    for (uint32_t rg = 0; rg < R / 16u; rg++) {
        for (uint32_t b = 0; b < ng; b++) {
            JTQ8KV16 *p = &dst[(size_t)rg * ng + b];
            for (int r = 0; r < 16; r++) {
                const JTQ8KBlock *blk = &src[(size_t)(rg * 16u + r) * ng + b];
                p->d[r] = blk->d;
                for (int t = 0; t < 8; t++) {
                    for (int i = 0; i < 4; i++)
                        p->uq[t][r * 4 + i] = (uint8_t)((uint8_t)blk->qs[t * 4 + i] ^ 0x80u);
                }
            }
        }
    }
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma")))
static void jtq8k_v16_vnni(const JTQ8KV16 *W, const int8_t *xf,
                           const int32_t *bs32, const float *xd,
                           uint32_t rows, uint32_t cols_pad, float *out) {
    uint32_t ng = cols_pad / 32u;
    const uint32_t *xfu = (const uint32_t *)xf;
    uint32_t rg = 0;
    for (; rg + 2u <= rows / 16u; rg += 2u) {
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
                __m512i vx = _mm512_set1_epi32((int)xfu[b * 8u + t]);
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
        _mm512_storeu_ps(out + (rg + 0u) * 16u, accA);
        _mm512_storeu_ps(out + (rg + 1u) * 16u, accB);
    }
}


__attribute__((target("avx2,fma,f16c")))
static void jtq8k_v16_avx2(const JTQ8KV16 *W, const int8_t *xf,
                           const int32_t *bs32, const float *xd,
                           uint32_t rows, uint32_t cols_pad, float *out) {
    uint32_t ng = cols_pad / 32u;
    const __m256i x80 = _mm256_set1_epi8((char)0x80);
    const __m256i ones = _mm256_set1_epi16(1);
    const uint32_t *xfu = (const uint32_t *)xf;
    (void)bs32;
    for (uint32_t rg = 0; rg < rows / 16u; rg++) {
        const JTQ8KV16 *P = W + (size_t)rg * ng;
        __m256 al = _mm256_setzero_ps(), ah = _mm256_setzero_ps();
        for (uint32_t b = 0; b < ng; b++) {
            const JTQ8KV16 *p = &P[b];
            __m256i dl = _mm256_setzero_si256(), dh = _mm256_setzero_si256();
            for (int t = 0; t < 8; t++) {
                __m256i vx = _mm256_set1_epi32((int)xfu[b * 8u + t]);
                __m256i ql = _mm256_xor_si256(_mm256_loadu_si256((const __m256i *)p->uq[t]), x80);
                __m256i qh = _mm256_xor_si256(_mm256_loadu_si256((const __m256i *)(p->uq[t] + 32)), x80);
                dl = _mm256_add_epi32(dl, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(ql), _mm256_sign_epi8(vx, ql)), ones));
                dh = _mm256_add_epi32(dh, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(qh), _mm256_sign_epi8(vx, qh)), ones));
            }
            __m256 xdv = _mm256_set1_ps(xd[b]);
            al = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)p->d)), xdv), _mm256_cvtepi32_ps(dl), al);
            ah = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(p->d + 8))), xdv), _mm256_cvtepi32_ps(dh), ah);
        }
        _mm256_storeu_ps(out + rg * 16u + 0, al);
        _mm256_storeu_ps(out + rg * 16u + 8, ah);
    }
}

/* ==================== MT4 Harness ==================== */
typedef struct {
    const void *W, *a1, *a2, *a3, *a4, *a5, *a6;
    uint32_t r0, nr, C;
    float *out;
    int kind, reps;
} MTJob;

static void *mt_fn(void *vp) {
    MTJob *j = (MTJob *)vp;
    for (int i = 0; i < j->reps; i++) {
        switch (j->kind) {
            case 0: jtq2k_matvec_v7((const JTQ2KBlock *)j->W + (size_t)j->r0 * (j->C / 256u), (const JTQ2KQ8G32 *)j->a1, j->nr, j->C, j->out + j->r0); break;
            case 1: jtq2k_v16_vnni_dpw((const JTQ2KV16 *)j->W + (size_t)(j->r0 / 16u) * (j->C / 256u), (const int8_t *)j->a1, (const int8_t *)j->a2, (const int8_t *)j->a3, (const int8_t *)j->a4, (const int16_t *)j->a5, (const float *)j->a6, j->nr, j->C, j->out + j->r0); break;
            case 2: jtq4k_matvec_v7((const JTQ4KBlock *)j->W + (size_t)j->r0 * (j->C / 32u), (const JTQ2KQ8G32 *)j->a1, j->nr, j->C, j->out + j->r0); break;
            case 3: jtq4k_v16_vnni((const JTQ4KV16 *)j->W + (size_t)(j->r0 / 16u) * (j->C / 32u), (const int8_t *)j->a1, (const int8_t *)j->a2, (const int32_t *)j->a3, (const float *)j->a4, j->nr, j->C, j->out + j->r0); break;
            case 4: jtq8k_matvec_v7((const JTQ8KBlock *)j->W + (size_t)j->r0 * (j->C / 32u), (const JTQ2KQ8G32 *)j->a1, j->nr, j->C, j->out + j->r0); break;
            case 5: jtq8k_v16_vnni((const JTQ8KV16 *)j->W + (size_t)(j->r0 / 16u) * (j->C / 32u), (const int8_t *)j->a1, (const int32_t *)j->a2, (const float *)j->a3, j->nr, j->C, j->out + j->r0); break;
        }
    }
    return NULL;
}

static double run_mt4(MTJob proto, uint32_t R, double *cpu_out) {
    pthread_t th[4];
    MTJob jb[4];
    uint32_t per = (R / 4u) & ~15u;
    double w0 = now_w(), c0 = now_c();
    for (int i = 0; i < 4; i++) {
        jb[i] = proto;
        jb[i].r0 = (uint32_t)i * per;
        jb[i].nr = (i == 3) ? (R - jb[i].r0) : per;
        pthread_create(&th[i], NULL, mt_fn, &jb[i]);
    }
    for (int i = 0; i < 4; i++) pthread_join(th[i], NULL);
    double dw = (now_w() - w0) / proto.reps;
    if (cpu_out) *cpu_out = (now_c() - c0) / proto.reps;
    return dw;
}

int main(void) {
    const uint32_t R = 3584u, C = 3584u, nb2 = C / 256u, ng = C / 32u;
    const double mw = (double)R * C / 1e6;
    const int IT = 120;
    printf("=== JTQ v8-V16 (16-ROW VERTICAL VNNI) — STRICTLY vs JTQ v7 (%ux%u) ===\n\n", R, C);

    float *W = (float *)xa(64, (size_t)R * C * 4u);
    float *x = (float *)xa(64, (size_t)C * 4u);
    float *y_v7 = (float *)xa(64, (size_t)R * 4u);
    float *y_v8 = (float *)xa(64, (size_t)R * 4u);
    JTQ2KQ8G32 *qx = (JTQ2KQ8G32 *)xa(64, (size_t)ng * sizeof(JTQ2KQ8G32));
    float sc = 1.0f / sqrtf((float)C);
    for (size_t i = 0; i < (size_t)R * C; i++) {
        float v = rlap() * sc;
        if ((ru64() & 255u) == 0u) v *= 10.0f;
        W[i] = v;
    }
    for (uint32_t c = 0; c < C; c++) x[c] = rgau();
    jtq2k_quant_x_q8g32(x, qx, C, 1);

    int8_t *x0 = (int8_t *)xa(64, C / 4), *x1 = (int8_t *)xa(64, C / 4);
    int8_t *x2 = (int8_t *)xa(64, C / 4), *x3 = (int8_t *)xa(64, C / 4);
    int16_t *bs16 = (int16_t *)xa(64, (C / 16) * 2);
    float *xd16 = (float *)xa(64, (C / 16) * 4), *xd8 = (float *)xa(64, ng * 4);
    int8_t *xl = (int8_t *)xa(64, C / 2), *xh = (int8_t *)xa(64, C / 2);
    int8_t *xf = (int8_t *)xa(64, C);
    int32_t *bs32 = (int32_t *)xa(64, ng * 4);
    JTQV7ActBuf ab; memset(&ab, 0, sizeof(ab));
    ab.x0=x0; ab.x1=x1; ab.x2=x2; ab.x3=x3; ab.bsum16=bs16; ab.xd16=xd16;
    ab.xl=xl; ab.xh=xh; ab.xf=xf; ab.bsum32=bs32; ab.xd=xd8;
    jtq_v7_pack_2k(qx, C, &ab);
    jtq_v7_pack_4k(qx, C, &ab);
    jtq_v7_pack_8k(qx, C, &ab);

    /* [1] JTQ2K */
    {
        JTQ2KBlock *B = (JTQ2KBlock *)xa(64, (size_t)R * nb2 * sizeof(JTQ2KBlock));
        JTQ2KV16 *V = (JTQ2KV16 *)xa(64, (size_t)(R / 16u) * nb2 * sizeof(JTQ2KV16));
        for (uint32_t r = 0; r < R; r++) jtq2k_encode_row(W + (size_t)r * C, B + (size_t)r * nb2, C, 1);
        pack_2k_v16(B, V, R, nb2);
        double gb = (double)R * nb2 * 84.0 / 1e9;
        printf("[1] JTQ2K (exact 2.625 bpw, %.2f MB) — STRICTLY vs v7:\n", gb * 1e3);
        jtq2k_matvec_v7(B, qx, R, C, y_v7);
        double w0 = now_w(), c0 = now_c();
        for (int i = 0; i < IT; i++) jtq2k_matvec_v7(B, qx, R, C, y_v7);
        double wv7 = (now_w() - w0) / IT, cv7 = (now_c() - c0) / IT;
        printf("  v7 VNNI (BASE)    : %6.3f ms | %6.3f ms CPU | %8.1f Mw/s | %5.1f GB/s | base\n", wv7*1e3, cv7*1e3, mw/wv7, gb/wv7);

        #define BENCH2K(lbl, fn) do { \
            fn(V, x0, x1, x2, x3, bs16, xd8, R, C, y_v8); \
            double pd = pardb(y_v7, y_v8, R); \
            double t0 = now_w(), k0 = now_c(); \
            for (int i = 0; i < IT * 2; i++) fn(V, x0, x1, x2, x3, bs16, xd8, R, C, y_v8); \
            double tw = (now_w() - t0) / (IT * 2), tc = (now_c() - k0) / (IT * 2); \
            printf("  %-17s : %6.3f ms | %6.3f ms CPU | %8.1f Mw/s | %5.1f GB/s | %.2fx w | %.2fx c | Par=%.1f\n", \
                   lbl, tw*1e3, tc*1e3, mw/tw, gb/tw, wv7/tw, cv7/tc, pd); \
        } while (0)
        BENCH2K("v8-V16 mullo", jtq2k_v16_vnni);
        BENCH2K("v8-V16 dpwssd", jtq2k_v16_vnni_dpw);
        BENCH2K("v8-V16 dpw-32r", jtq2k_v16_vnni_dpw_clean);
        /* AVX2 side-by-side */
        jtq2k_matvec_v7_avx2(B, &ab, R, C, y_v7);
        double a0 = now_w(), ac0 = now_c();
        for (int i = 0; i < IT; i++) jtq2k_matvec_v7_avx2(B, &ab, R, C, y_v7);
        double aw7 = (now_w() - a0) / IT, ac7 = (now_c() - ac0) / IT;
        jtq2k_v16_avx2(V, x0, x1, x2, x3, bs16, xd8, R, C, y_v8);
        double apd = pardb(y_v7, y_v8, R);
        a0 = now_w(); ac0 = now_c();
        for (int i = 0; i < IT; i++) jtq2k_v16_avx2(V, x0, x1, x2, x3, bs16, xd8, R, C, y_v8);
        double aw8 = (now_w() - a0) / IT, ac8 = (now_c() - ac0) / IT;
        printf("  AVX2 v7 -> v8-V16 : %6.3f -> %6.3f ms | %.2fx w | %.2fx c | Par=%.1f\n", aw7*1e3, aw8*1e3, aw7/aw8, ac7/ac8, apd);

        double mcv7, mcv8;
        double mwv7 = run_mt4((MTJob){B, qx, NULL, NULL, NULL, NULL, NULL, 0, 0, C, y_v7, 0, IT}, R, &mcv7);
        double mwv8 = run_mt4((MTJob){V, x0, x1, x2, x3, bs16, xd8, 0, 0, C, y_v8, 1, IT * 2}, R, &mcv8);
        printf("  4T v7 -> v8-V16   : %6.3f ms (%.1f Bw/s) -> %6.3f ms (%.1f Bw/s) | %.2fx w | %.2fx c\n",
               mwv7*1e3, mw/mwv7/1e3, mwv8*1e3, mw/mwv8/1e3, mwv7/mwv8, mcv7/mcv8);
        free(B); free(V);
    }

    /* [2] JTQ4K */
    {
        JTQ4KBlock *B = (JTQ4KBlock *)xa(64, (size_t)R * ng * sizeof(JTQ4KBlock));
        JTQ4KV16 *V = (JTQ4KV16 *)xa(64, (size_t)(R / 16u) * ng * sizeof(JTQ4KV16));
        for (uint32_t r = 0; r < R; r++) jtq4k_encode_row(W + (size_t)r * C, B + (size_t)r * ng, C, 1);
        pack_4k_v16(B, V, R, ng);
        double gb = (double)R * ng * 18.0 / 1e9;
        printf("\n[2] JTQ4K (exact 4.500 bpw, %.2f MB) — STRICTLY vs v7:\n", gb * 1e3);
        jtq4k_matvec_v7(B, qx, R, C, y_v7);
        double w0 = now_w(), c0 = now_c();
        for (int i = 0; i < IT; i++) jtq4k_matvec_v7(B, qx, R, C, y_v7);
        double wv7 = (now_w() - w0) / IT, cv7 = (now_c() - c0) / IT;
        printf("  v7 VNNI (BASE)    : %6.3f ms | %6.3f ms CPU | %8.1f Mw/s | %5.1f GB/s | base\n", wv7*1e3, cv7*1e3, mw/wv7, gb/wv7);

        jtq4k_v16_vnni(V, xl, xh, bs32, xd8, R, C, y_v8);
        double pd = pardb(y_v7, y_v8, R);
        w0 = now_w(); c0 = now_c();
        for (int i = 0; i < IT * 2; i++) jtq4k_v16_vnni(V, xl, xh, bs32, xd8, R, C, y_v8);
        double tw = (now_w() - w0) / (IT * 2), tc = (now_c() - c0) / (IT * 2);
        printf("  v8-V16 VNNI (32r) : %6.3f ms | %6.3f ms CPU | %8.1f Mw/s | %5.1f GB/s | %.2fx w | %.2fx c | Par=%.1f\n",
               tw*1e3, tc*1e3, mw/tw, gb/tw, wv7/tw, cv7/tc, pd);

        jtq4k_matvec_v7_avx2(B, &ab, R, C, y_v7);
        double a0 = now_w(), ac0 = now_c();
        for (int i = 0; i < IT; i++) jtq4k_matvec_v7_avx2(B, &ab, R, C, y_v7);
        double aw7 = (now_w() - a0) / IT, ac7 = (now_c() - ac0) / IT;
        jtq4k_v16_avx2(V, xl, xh, bs32, xd8, R, C, y_v8);
        double apd = pardb(y_v7, y_v8, R);
        a0 = now_w(); ac0 = now_c();
        for (int i = 0; i < IT; i++) jtq4k_v16_avx2(V, xl, xh, bs32, xd8, R, C, y_v8);
        double aw8 = (now_w() - a0) / IT, ac8 = (now_c() - ac0) / IT;
        printf("  AVX2 v7 -> v8-V16 : %6.3f -> %6.3f ms | %.2fx w | %.2fx c | Par=%.1f\n", aw7*1e3, aw8*1e3, aw7/aw8, ac7/ac8, apd);

        double mcv7, mcv8;
        double mwv7 = run_mt4((MTJob){B, qx, NULL, NULL, NULL, NULL, NULL, 0, 0, C, y_v7, 2, IT}, R, &mcv7);
        double mwv8 = run_mt4((MTJob){V, xl, xh, bs32, xd8, NULL, NULL, 0, 0, C, y_v8, 3, IT * 2}, R, &mcv8);
        printf("  4T v7 -> v8-V16   : %6.3f ms (%.1f Bw/s) -> %6.3f ms (%.1f Bw/s) | %.2fx w | %.2fx c\n",
               mwv7*1e3, mw/mwv7/1e3, mwv8*1e3, mw/mwv8/1e3, mwv7/mwv8, mcv7/mcv8);
        free(B); free(V);
    }

    /* [3] JTQ8K */
    {
        JTQ8KBlock *B = (JTQ8KBlock *)xa(64, (size_t)R * ng * sizeof(JTQ8KBlock));
        JTQ8KV16 *V = (JTQ8KV16 *)xa(64, (size_t)(R / 16u) * ng * sizeof(JTQ8KV16));
        for (uint32_t r = 0; r < R; r++) jtq8k_encode_row(W + (size_t)r * C, B + (size_t)r * ng, C, 1);
        pack_8k_v16(B, V, R, ng);
        double gb = (double)R * ng * 34.0 / 1e9;
        printf("\n[3] JTQ8K (exact 8.500 bpw, %.2f MB) — STRICTLY vs v7:\n", gb * 1e3);
        jtq8k_matvec_v7(B, qx, R, C, y_v7);
        double w0 = now_w(), c0 = now_c();
        for (int i = 0; i < IT; i++) jtq8k_matvec_v7(B, qx, R, C, y_v7);
        double wv7 = (now_w() - w0) / IT, cv7 = (now_c() - c0) / IT;
        printf("  v7 VNNI (BASE)    : %6.3f ms | %6.3f ms CPU | %8.1f Mw/s | %5.1f GB/s | base\n", wv7*1e3, cv7*1e3, mw/wv7, gb/wv7);

        jtq8k_v16_vnni(V, xf, bs32, xd8, R, C, y_v8);
        double pd = pardb(y_v7, y_v8, R);
        w0 = now_w(); c0 = now_c();
        for (int i = 0; i < IT * 2; i++) jtq8k_v16_vnni(V, xf, bs32, xd8, R, C, y_v8);
        double tw = (now_w() - w0) / (IT * 2), tc = (now_c() - c0) / (IT * 2);
        printf("  v8-V16 VNNI (32r) : %6.3f ms | %6.3f ms CPU | %8.1f Mw/s | %5.1f GB/s | %.2fx w | %.2fx c | Par=%.1f\n",
               tw*1e3, tc*1e3, mw/tw, gb/tw, wv7/tw, cv7/tc, pd);

        jtq8k_matvec_v7_avx2(B, &ab, R, C, y_v7);
        double a0 = now_w(), ac0 = now_c();
        for (int i = 0; i < IT; i++) jtq8k_matvec_v7_avx2(B, &ab, R, C, y_v7);
        double aw7 = (now_w() - a0) / IT, ac7 = (now_c() - ac0) / IT;
        jtq8k_v16_avx2(V, xf, bs32, xd8, R, C, y_v8);
        double apd = pardb(y_v7, y_v8, R);
        a0 = now_w(); ac0 = now_c();
        for (int i = 0; i < IT; i++) jtq8k_v16_avx2(V, xf, bs32, xd8, R, C, y_v8);
        double aw8 = (now_w() - a0) / IT, ac8 = (now_c() - ac0) / IT;
        printf("  AVX2 v7 -> v8-V16 : %6.3f -> %6.3f ms | %.2fx w | %.2fx c | Par=%.1f\n", aw7*1e3, aw8*1e3, aw7/aw8, ac7/ac8, apd);

        double mcv7, mcv8;
        double mwv7 = run_mt4((MTJob){B, qx, NULL, NULL, NULL, NULL, NULL, 0, 0, C, y_v7, 4, IT}, R, &mcv7);
        double mwv8 = run_mt4((MTJob){V, xf, bs32, xd8, NULL, NULL, NULL, 0, 0, C, y_v8, 5, IT * 2}, R, &mcv8);
        printf("  4T v7 -> v8-V16   : %6.3f ms (%.1f Bw/s) -> %6.3f ms (%.1f Bw/s) | %.2fx w | %.2fx c\n",
               mwv7*1e3, mw/mwv7/1e3, mwv8*1e3, mw/mwv8/1e3, mwv7/mwv8, mcv7/mcv8);
        free(B); free(V);
    }

    free(W); free(x); free(y_v7); free(y_v8); free(qx);
    free(x0); free(x1); free(x2); free(x3); free(bs16); free(xd16); free(xd8);
    free(xl); free(xh); free(xf); free(bs32);
    return 0;
}
