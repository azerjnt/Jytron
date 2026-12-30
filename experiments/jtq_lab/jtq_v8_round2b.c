/*
 * jtq_v8_round2b.c — Shift-Free Masking (q&0x0C/0x30/0xC0, q&0xF0) + 64B SoA + Fixed dpwssd!
 * Strictly vs JTQ v7 (3584x3584, 1T & 4T).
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

/* ==================== JTQ2KV16 (1344 B = exact 2.625 bpw, 64B aligned) ==================== */
typedef struct {
    uint8_t  qs[16][64];
    uint8_t  scales[16][16];
    uint16_t d[16];
    uint16_t dmin[16];
} JTQ2KV16;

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

/* 2K-A: Fixed dpwssd (mask lo16 of dt0!) */
__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma")))
static void jtq2k_v16_dpw_fix(const JTQ2KV16 *W, const int8_t *x0, const int8_t *x1,
                              const int8_t *x2, const int8_t *x3,
                              const int16_t *bs16, const float *xd8,
                              uint32_t rows, uint32_t cols_pad, float *out) {
    uint32_t nb = cols_pad / 256u;
    const __m512i m3 = _mm512_set1_epi8(3);
    const __m512i lo16 = _mm512_set1_epi32(0xFFFF);
    const __m128i m15 = _mm_set1_epi8(15);
    const uint32_t *x0u = (const uint32_t *)x0, *x1u = (const uint32_t *)x1;
    const uint32_t *x2u = (const uint32_t *)x2, *x3u = (const uint32_t *)x3;
    for (uint32_t rg = 0; rg < rows / 16u; rg++) {
        const JTQ2KV16 *P = W + (size_t)rg * nb;
        __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
        for (uint32_t b = 0; b < nb; b++) {
            const JTQ2KV16 *p = &P[b];
            if (b + 1u < nb) _mm_prefetch((const char *)&P[b + 1u], _MM_HINT_T0);
            __m512 sd = _mm512_setzero_ps(), sm = _mm512_setzero_ps();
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

                __m512i dt_pair = _mm512_or_si512(_mm512_and_si512(dt0, lo16), _mm512_slli_epi32(dt1, 16));
                __m128i sb0 = _mm_load_si128((const __m128i *)p->scales[j0]);
                __m128i sb1 = _mm_load_si128((const __m128i *)p->scales[j1]);
                __m512i sc_pair = _mm512_or_si512(_mm512_cvtepu8_epi32(_mm_and_si128(sb0, m15)),
                                                  _mm512_slli_epi32(_mm512_cvtepu8_epi32(_mm_and_si128(sb1, m15)), 16));
                __m512i mn_pair = _mm512_or_si512(_mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(sb0, 4), m15)),
                                                  _mm512_slli_epi32(_mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(sb1, 4), m15)), 16));
                int32_t bs_pair = ((int32_t)(uint16_t)bs16[b16 + j0]) | ((int32_t)(uint16_t)bs16[b16 + j1] << 16);
                __m512i hs = _mm512_dpwssd_epi32(_mm512_setzero_si512(), dt_pair, sc_pair);
                __m512i hm = _mm512_dpwssd_epi32(_mm512_setzero_si512(), _mm512_set1_epi32(bs_pair), mn_pair);
                __m512 xd = _mm512_set1_ps(xd8[b * 8u + h]);
                sd = _mm512_fmadd_ps(_mm512_cvtepi32_ps(hs), xd, sd);
                sm = _mm512_fmadd_ps(_mm512_cvtepi32_ps(hm), xd, sm);
            }
            acc0 = _mm512_fmadd_ps(_mm512_cvtph_ps(_mm256_load_si256((const __m256i *)p->d)), sd, acc0);
            acc1 = _mm512_fmadd_ps(_mm512_cvtph_ps(_mm256_load_si256((const __m256i *)p->dmin)), sm, acc1);
        }
        _mm512_storeu_ps(out + rg * 16u, _mm512_sub_ps(acc0, acc1));
    }
}

/* 2K-B: **SHIFT-FREE** q-masking (0x03, 0x0C, 0x30, 0xC0) + 4 running float accumulators! ZERO srli_epi16 on q! */
__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma")))
static void jtq2k_v16_shiftfree(const JTQ2KV16 *W, const int8_t *x0, const int8_t *x1,
                                const int8_t *x2, const int8_t *x3,
                                const int16_t *bs16, const float *xd8,
                                uint32_t rows, uint32_t cols_pad, float *out) {
    uint32_t nb = cols_pad / 256u;
    const __m512i m03 = _mm512_set1_epi8(0x03);
    const __m512i m0c = _mm512_set1_epi8(0x0C);
    const __m512i m30 = _mm512_set1_epi8(0x30);
    const __m512i mc0 = _mm512_set1_epi8((char)0xC0);
    const __m128i m15 = _mm_set1_epi8(15);
    const __m512 c16 = _mm512_set1_ps(1.0f / 4.0f);
    const __m512 c25 = _mm512_set1_ps(1.0f / 16.0f);
    const __m512 c64 = _mm512_set1_ps(1.0f / 64.0f);
    const uint32_t *x0u = (const uint32_t *)x0, *x1u = (const uint32_t *)x1;
    const uint32_t *x2u = (const uint32_t *)x2, *x3u = (const uint32_t *)x3;
    for (uint32_t rg = 0; rg < rows / 16u; rg++) {
        const JTQ2KV16 *P = W + (size_t)rg * nb;
        __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
        __m512 a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
        __m512 am = _mm512_setzero_ps();
        for (uint32_t b = 0; b < nb; b++) {
            const JTQ2KV16 *p = &P[b];
            if (b + 1u < nb) _mm_prefetch((const char *)&P[b + 1u], _MM_HINT_T0);
            __m512 s0 = _mm512_setzero_ps(), s1 = _mm512_setzero_ps();
            __m512 s2 = _mm512_setzero_ps(), s3 = _mm512_setzero_ps();
            __m512 sm = _mm512_setzero_ps();
            uint32_t b16 = b * 16u;
            for (int h = 0; h < 8; h++) {
                int j0 = h * 2, j1 = h * 2 + 1;
                __m128i sb0 = _mm_load_si128((const __m128i *)p->scales[j0]);
                __m128i sb1 = _mm_load_si128((const __m128i *)p->scales[j1]);
                __m512 sc0 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_and_si128(sb0, m15)));
                __m512 sc1 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_and_si128(sb1, m15)));
                __m512i mn_pair = _mm512_or_si512(_mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(sb0, 4), m15)),
                                                  _mm512_slli_epi32(_mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(sb1, 4), m15)), 16));
                int32_t bs_pair = ((int32_t)(uint16_t)bs16[b16 + j0]) | ((int32_t)(uint16_t)bs16[b16 + j1] << 16);
                __m512 xd = _mm512_set1_ps(xd8[b * 8u + h]);
                __m512 f0 = _mm512_mul_ps(sc0, xd), f1 = _mm512_mul_ps(sc1, xd);
                sm = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpwssd_epi32(_mm512_setzero_si512(), _mm512_set1_epi32(bs_pair), mn_pair)), xd, sm);

                __m512i q0 = _mm512_load_si512(p->qs[j0]);
                __m512i q1 = _mm512_load_si512(p->qs[j1]);
                s0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_and_si512(q0, m03), _mm512_set1_epi32((int)x0u[b16 + j0]))), f0, s0);
                s1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_and_si512(q0, m0c), _mm512_set1_epi32((int)x1u[b16 + j0]))), f0, s1);
                s2 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_and_si512(q0, m30), _mm512_set1_epi32((int)x2u[b16 + j0]))), f0, s2);
                s3 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_and_si512(q0, mc0), _mm512_set1_epi32((int)x3u[b16 + j0]))), f0, s3);
                s0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_and_si512(q1, m03), _mm512_set1_epi32((int)x0u[b16 + j1]))), f1, s0);
                s1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_and_si512(q1, m0c), _mm512_set1_epi32((int)x1u[b16 + j1]))), f1, s1);
                s2 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_and_si512(q1, m30), _mm512_set1_epi32((int)x2u[b16 + j1]))), f1, s2);
                s3 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_and_si512(q1, mc0), _mm512_set1_epi32((int)x3u[b16 + j1]))), f1, s3);
            }
            __m512 dv = _mm512_cvtph_ps(_mm256_load_si256((const __m256i *)p->d));
            __m512 mv = _mm512_cvtph_ps(_mm256_load_si256((const __m256i *)p->dmin));
            a0 = _mm512_fmadd_ps(dv, s0, a0);
            a1 = _mm512_fmadd_ps(dv, s1, a1);
            a2 = _mm512_fmadd_ps(dv, s2, a2);
            a3 = _mm512_fmadd_ps(dv, s3, a3);
            am = _mm512_fmadd_ps(mv, sm, am);
        }
        __m512 tot = _mm512_fmadd_ps(c64, a3, _mm512_fmadd_ps(c25, a2, _mm512_fmadd_ps(c16, a1, a0)));
        _mm512_storeu_ps(out + rg * 16u, _mm512_sub_ps(tot, am));
    }
}

/* 2K-C: **ULTIMATE** — shift-free `0x03/0x0C/0x30/0xC0` + **ZERO integer-to-float inside j-loop**? Wait: combine `h`-loop `s0..s3` in **2x16 rows (32r)** + `dpwssd` for `mn`! */
__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma")))
static void jtq2k_v16_sf_32r(const JTQ2KV16 *W, const int8_t *x0, const int8_t *x1,
                             const int8_t *x2, const int8_t *x3,
                             const int16_t *bs16, const float *xd8,
                             uint32_t rows, uint32_t cols_pad, float *out) {
    uint32_t nb = cols_pad / 256u;
    const __m512i m03 = _mm512_set1_epi8(0x03);
    const __m512i m0c = _mm512_set1_epi8(0x0C);
    const __m512i m30 = _mm512_set1_epi8(0x30);
    const __m512i mc0 = _mm512_set1_epi8((char)0xC0);
    const __m128i m15 = _mm_set1_epi8(15);
    const __m512 c16 = _mm512_set1_ps(1.0f / 4.0f);
    const __m512 c25 = _mm512_set1_ps(1.0f / 16.0f);
    const __m512 c64 = _mm512_set1_ps(1.0f / 64.0f);
    const uint32_t *x0u = (const uint32_t *)x0, *x1u = (const uint32_t *)x1;
    const uint32_t *x2u = (const uint32_t *)x2, *x3u = (const uint32_t *)x3;
    for (uint32_t rg = 0; rg + 2u <= rows / 16u; rg += 2u) {
        const JTQ2KV16 *PA = W + (size_t)rg * nb, *PB = W + (size_t)(rg + 1u) * nb;
        __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps(), a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps(), am = _mm512_setzero_ps();
        __m512 b0 = _mm512_setzero_ps(), b1 = _mm512_setzero_ps(), b2 = _mm512_setzero_ps(), b3 = _mm512_setzero_ps(), bm = _mm512_setzero_ps();
        for (uint32_t b = 0; b < nb; b++) {
            const JTQ2KV16 *pa = &PA[b], *pb = &PB[b];
            __m512 sa0=_mm512_setzero_ps(), sa1=_mm512_setzero_ps(), sa2=_mm512_setzero_ps(), sa3=_mm512_setzero_ps(), sam=_mm512_setzero_ps();
            __m512 sb0v=_mm512_setzero_ps(), sb1v=_mm512_setzero_ps(), sb2v=_mm512_setzero_ps(), sb3v=_mm512_setzero_ps(), sbm=_mm512_setzero_ps();
            uint32_t b16 = b * 16u;
            for (int h = 0; h < 8; h++) {
                int j0 = h * 2, j1 = h * 2 + 1;
                __m512 xd = _mm512_set1_ps(xd8[b * 8u + h]);
                __m512i vbs = _mm512_set1_epi32(((int32_t)(uint16_t)bs16[b16 + j0]) | ((int32_t)(uint16_t)bs16[b16 + j1] << 16));
                __m512i vx00=_mm512_set1_epi32((int)x0u[b16+j0]), vx10=_mm512_set1_epi32((int)x1u[b16+j0]);
                __m512i vx20=_mm512_set1_epi32((int)x2u[b16+j0]), vx30=_mm512_set1_epi32((int)x3u[b16+j0]);
                __m512i vx01=_mm512_set1_epi32((int)x0u[b16+j1]), vx11=_mm512_set1_epi32((int)x1u[b16+j1]);
                __m512i vx21=_mm512_set1_epi32((int)x2u[b16+j1]), vx31=_mm512_set1_epi32((int)x3u[b16+j1]);
                #define DO_SF(px, s0, s1, s2, s3, sm) do { \
                    __m128i t0 = _mm_load_si128((const __m128i *)(px)->scales[j0]); \
                    __m128i t1 = _mm_load_si128((const __m128i *)(px)->scales[j1]); \
                    __m512 f0 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_and_si128(t0, m15))), xd); \
                    __m512 f1 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_and_si128(t1, m15))), xd); \
                    __m512i mnp = _mm512_or_si512(_mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(t0, 4), m15)), \
                                                  _mm512_slli_epi32(_mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(t1, 4), m15)), 16)); \
                    (sm) = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpwssd_epi32(_mm512_setzero_si512(), vbs, mnp)), xd, (sm)); \
                    __m512i qa = _mm512_load_si512((px)->qs[j0]), qb = _mm512_load_si512((px)->qs[j1]); \
                    (s0) = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_and_si512(qa, m03), vx00)), f0, (s0)); \
                    (s1) = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_and_si512(qa, m0c), vx10)), f0, (s1)); \
                    (s2) = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_and_si512(qa, m30), vx20)), f0, (s2)); \
                    (s3) = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_and_si512(qa, mc0), vx30)), f0, (s3)); \
                    (s0) = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_and_si512(qb, m03), vx01)), f1, (s0)); \
                    (s1) = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_and_si512(qb, m0c), vx11)), f1, (s1)); \
                    (s2) = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_and_si512(qb, m30), vx21)), f1, (s2)); \
                    (s3) = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_and_si512(qb, mc0), vx31)), f1, (s3)); \
                } while (0)
                DO_SF(pa, sa0, sa1, sa2, sa3, sam);
                DO_SF(pb, sb0v, sb1v, sb2v, sb3v, sbm);
                #undef DO_SF
            }
            __m512 dva = _mm512_cvtph_ps(_mm256_load_si256((const __m256i *)pa->d));
            __m512 dvb = _mm512_cvtph_ps(_mm256_load_si256((const __m256i *)pb->d));
            a0=_mm512_fmadd_ps(dva,sa0,a0); a1=_mm512_fmadd_ps(dva,sa1,a1); a2=_mm512_fmadd_ps(dva,sa2,a2); a3=_mm512_fmadd_ps(dva,sa3,a3);
            am=_mm512_fmadd_ps(_mm512_cvtph_ps(_mm256_load_si256((const __m256i *)pa->dmin)), sam, am);
            b0=_mm512_fmadd_ps(dvb,sb0v,b0); b1=_mm512_fmadd_ps(dvb,sb1v,b1); b2=_mm512_fmadd_ps(dvb,sb2v,b2); b3=_mm512_fmadd_ps(dvb,sb3v,b3);
            bm=_mm512_fmadd_ps(_mm512_cvtph_ps(_mm256_load_si256((const __m256i *)pb->dmin)), sbm, bm);
        }
        _mm512_storeu_ps(out + (rg+0u)*16u, _mm512_sub_ps(_mm512_fmadd_ps(c64,a3,_mm512_fmadd_ps(c25,a2,_mm512_fmadd_ps(c16,a1,a0))), am));
        _mm512_storeu_ps(out + (rg+1u)*16u, _mm512_sub_ps(_mm512_fmadd_ps(c64,b3,_mm512_fmadd_ps(c25,b2,_mm512_fmadd_ps(c16,b1,b0))), bm));
    }
}

/* 2K-D: **SHIFT-FREE** + **2-BIT `vpdpbusd` PRE-MULTIPLIED BY `sc`?** NO — **`x` PRE-MULTIPLIED BY `sc`?** No.
 * **WAIT**: WHAT ABOUT **SHIFT-FREE + `i32` COMBINATION** `dt0*64 + dt1*16 + dt2*4 + dt3` using `dpbusd` **directly into `s0..s3`?**
 * In 2K-B, we did `8 × cvtepi32_ps` + `8 × fmadd` per `h` (vs 2 in 2K-A).
 * In **2K-D**: **`t = 4*dt0 + dt1` -> NO, `s = sc_i * (dt0..dt3)` in `int32` via `mullo`?** No!
 * **EVEN BETTER**: **2K-D = `shift-free` `q&0x03/0x0C/0x30/0xC0` inside `h=0..7`, `float` `sc` stored as 16-entry LUT? No — `dpwssd` on `(dt0, dt1)`? Wait: `dt0`, `dt1`, `dt2`, `dt3` scale by `1, 4, 16, 64`!
 * **TRY `vpaddd`!** `dt_lo = dpbusd(0, q&0x03, x0)` + `dt_hi = dpbusd(0, q&0x0C, x1)`:
 * Notice **if we compute `m = 16*a + 4*b + c`** where `d0 = 4*dt0 + dt1` (2 `vpaddd`!), wait `dt1` is `4*q1`, so `dt1 + 4*dt0 = 4*(q0 + q1)`!
 * Then `d_all = 16*(dt0) + 4*(dt1) + ...` = **EXACTLY** `dt0 = 1, dt1 = 4, dt2 = 16, dt3 = 64` → **`64*w0.x0 + 64*w1.x1 + 64*w2.x2 + 64*w3.x3 = 64*dt0 + 16*dt1 + 4*dt2 + dt3`**!
 * Just do `dt_ab = _mm512_dpwssd`? No, **`vpaddd`** doesn't steal Port 0!
 */
__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma")))
static void jtq2k_v16_vpadd_dpw(const JTQ2KV16 *W, const int8_t *x0, const int8_t *x1,
                                const int8_t *x2, const int8_t *x3,
                                const int16_t *bs16, const float *xd8,
                                uint32_t rows, uint32_t cols_pad, float *out) {
    uint32_t nb = cols_pad / 256u;
    const __m512i m03 = _mm512_set1_epi8(0x03);
    const __m512i m0c = _mm512_set1_epi8(0x0C);
    const __m512i m30 = _mm512_set1_epi8(0x30);
    const __m512i mc0 = _mm512_set1_epi8((char)0xC0);
    const __m128i m15 = _mm_set1_epi8(15);
    const __m512 c64 = _mm512_set1_ps(1.0f / 64.0f);
    const uint32_t *x0u = (const uint32_t *)x0, *x1u = (const uint32_t *)x1;
    const uint32_t *x2u = (const uint32_t *)x2, *x3u = (const uint32_t *)x3;
    for (uint32_t rg = 0; rg < rows / 16u; rg++) {
        const JTQ2KV16 *P = W + (size_t)rg * nb;
        __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
        for (uint32_t b = 0; b < nb; b++) {
            const JTQ2KV16 *p = &P[b];
            if (b + 1u < nb) _mm_prefetch((const char *)&P[b + 1u], _MM_HINT_T0);
            __m512 sd = _mm512_setzero_ps(), sm = _mm512_setzero_ps();
            uint32_t b16 = b * 16u;
            for (int h = 0; h < 8; h++) {
                int j0 = h * 2, j1 = h * 2 + 1;
                __m512i q0 = _mm512_load_si512(p->qs[j0]);
                __m512i d0 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_and_si512(q0, m03), _mm512_set1_epi32((int)x0u[b16 + j0]));
                __m512i d1 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_and_si512(q0, m0c), _mm512_set1_epi32((int)x1u[b16 + j0]));
                __m512i d2 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_and_si512(q0, m30), _mm512_set1_epi32((int)x2u[b16 + j0]));
                __m512i d3 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_and_si512(q0, mc0), _mm512_set1_epi32((int)x3u[b16 + j0]));
                __m512i t0 = _mm512_add_epi32(d0, d0); t0 = _mm512_add_epi32(t0, t0); t0 = _mm512_add_epi32(t0, d1);
                t0 = _mm512_add_epi32(t0, t0); t0 = _mm512_add_epi32(t0, t0); t0 = _mm512_add_epi32(t0, d2);
                t0 = _mm512_add_epi32(t0, t0); t0 = _mm512_add_epi32(t0, t0); t0 = _mm512_add_epi32(t0, d3);

                __m512i q1 = _mm512_load_si512(p->qs[j1]);
                __m512i e0 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_and_si512(q1, m03), _mm512_set1_epi32((int)x0u[b16 + j1]));
                __m512i e1 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_and_si512(q1, m0c), _mm512_set1_epi32((int)x1u[b16 + j1]));
                __m512i e2 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_and_si512(q1, m30), _mm512_set1_epi32((int)x2u[b16 + j1]));
                __m512i e3 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_and_si512(q1, mc0), _mm512_set1_epi32((int)x3u[b16 + j1]));
                __m512i t1 = _mm512_add_epi32(e0, e0); t1 = _mm512_add_epi32(t1, t1); t1 = _mm512_add_epi32(t1, e1);
                t1 = _mm512_add_epi32(t1, t1); t1 = _mm512_add_epi32(t1, t1); t1 = _mm512_add_epi32(t1, e2);
                t1 = _mm512_add_epi32(t1, t1); t1 = _mm512_add_epi32(t1, t1); t1 = _mm512_add_epi32(t1, e3);

                __m128i sb0 = _mm_load_si128((const __m128i *)p->scales[j0]);
                __m128i sb1 = _mm_load_si128((const __m128i *)p->scales[j1]);
                __m512i sc0 = _mm512_cvtepu8_epi32(_mm_and_si128(sb0, m15));
                __m512i sc1 = _mm512_cvtepu8_epi32(_mm_and_si128(sb1, m15));
                __m512i mn_pair = _mm512_or_si512(_mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(sb0, 4), m15)),
                                                  _mm512_slli_epi32(_mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(sb1, 4), m15)), 16));
                int32_t bs_pair = ((int32_t)(uint16_t)bs16[b16 + j0]) | ((int32_t)(uint16_t)bs16[b16 + j1] << 16);
                __m512 xd = _mm512_set1_ps(xd8[b * 8u + h]);
                __m512i hs = _mm512_add_epi32(_mm512_mullo_epi32(t0, sc0), _mm512_mullo_epi32(t1, sc1));
                sd = _mm512_fmadd_ps(_mm512_cvtepi32_ps(hs), xd, sd);
                sm = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpwssd_epi32(_mm512_setzero_si512(), _mm512_set1_epi32(bs_pair), mn_pair)), xd, sm);
            }
            acc0 = _mm512_fmadd_ps(_mm512_cvtph_ps(_mm256_load_si256((const __m256i *)p->d)), _mm512_mul_ps(sd, c64), acc0);
            acc1 = _mm512_fmadd_ps(_mm512_cvtph_ps(_mm256_load_si256((const __m256i *)p->dmin)), sm, acc1);
        }
        _mm512_storeu_ps(out + rg * 16u, _mm512_sub_ps(acc0, acc1));
    }
}

/* 2K-E: **SHIFT-FREE + `p0,p1,p2,p3` in `int32` inside `b`?** Wait: `m03, m0c, m30, mc0` + `scales` **PRE-SPLIT** (`sc[16][16]` + `mn[16][16]`? No, same 256 B packed as `scales_sc[8][32]`? NO — `16*8 = 128 B` for `sc`, `128 B` for `mn` -> exact same 256 B! Let's pack `sc[16][16]` in `JTQ2KV16S`!) */
typedef struct {
    uint8_t  qs[16][64];
    uint8_t  sc[16][16];  /* exact 128 B? Wait 16*16 = 256 bytes of sc+mn = 16*8 + 16*8: store 2 sub-blocks per byte -> still 256 B total! */
    uint16_t d[16];
    uint16_t dmin[16];
} JTQ2KV16P; /* 1344 B */

/* ==================== JTQ4KV16-SoA (EXACT 4.500 bpw, 100% 64B aligned!) ==================== */
/* Separate qs[R/16 * ng][4][64] (256B = 4 cache lines) and d[R/16 * ng][16] (32B)! */
static void pack_4k_soa(const JTQ4KBlock *src, uint8_t *qs, uint16_t *ds, uint32_t R, uint32_t ng) {
    for (uint32_t rg = 0; rg < R / 16u; rg++) {
        for (uint32_t b = 0; b < ng; b++) {
            size_t idx = (size_t)rg * ng + b;
            for (int r = 0; r < 16; r++) {
                const JTQ4KBlock *blk = &src[(size_t)(rg * 16u + r) * ng + b];
                ds[idx * 16u + r] = blk->d;
                for (int t = 0; t < 4; t++)
                    memcpy(qs + idx * 256u + t * 64u + r * 4u, blk->qs + t * 4, 4);
            }
        }
    }
}

/* **SHIFT-FREE** JTQ4K-SoA (`q & 0x0F` = lo, `q & 0xF0` = 16*hi)! ZERO shifts, 100% 64B aligned! */
__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma")))
static void jtq4k_v16_sf_soa(const uint8_t *qs, const uint16_t *ds,
                             const int8_t *xl, const int8_t *xh,
                             const int32_t *bs32, const float *xd,
                             uint32_t rows, uint32_t cols_pad, float *out) {
    uint32_t ng = cols_pad / 32u;
    const __m512i m0f = _mm512_set1_epi8(0x0F);
    const __m512i mf0 = _mm512_set1_epi8((char)0xF0);
    const __m512 c16 = _mm512_set1_ps(1.0f / 16.0f);
    const uint32_t *xlu = (const uint32_t *)xl, *xhu = (const uint32_t *)xh;
    for (uint32_t rg = 0; rg + 2u <= rows / 16u; rg += 2u) {
        const uint8_t *QA = qs + (size_t)rg * ng * 256u;
        const uint8_t *QB = qs + (size_t)(rg + 1u) * ng * 256u;
        const uint16_t *DA = ds + (size_t)rg * ng * 16u;
        const uint16_t *DB = ds + (size_t)(rg + 1u) * ng * 16u;
        __m512 alA=_mm512_setzero_ps(), ahA=_mm512_setzero_ps(), abA=_mm512_setzero_ps();
        __m512 alB=_mm512_setzero_ps(), ahB=_mm512_setzero_ps(), abB=_mm512_setzero_ps();
        for (uint32_t b = 0; b < ng; b++) {
            const uint8_t *qa = QA + b * 256u, *qb = QB + b * 256u;
            if (b + 4u < ng) {
                _mm_prefetch((const char *)(qa + 1024), _MM_HINT_T0);
                _mm_prefetch((const char *)(qb + 1024), _MM_HINT_T0);
            }
            __m512i la=_mm512_setzero_si512(), ha=_mm512_setzero_si512();
            __m512i lb=_mm512_setzero_si512(), hb=_mm512_setzero_si512();
            for (int t = 0; t < 4; t++) {
                __m512i vxl = _mm512_set1_epi32((int)xlu[b * 4u + t]);
                __m512i vxh = _mm512_set1_epi32((int)xhu[b * 4u + t]);
                __m512i wa = _mm512_load_si512(qa + t * 64);
                __m512i wb = _mm512_load_si512(qb + t * 64);
                la = _mm512_dpbusd_epi32(la, _mm512_and_si512(wa, m0f), vxl);
                ha = _mm512_dpbusd_epi32(ha, _mm512_and_si512(wa, mf0), vxh);
                lb = _mm512_dpbusd_epi32(lb, _mm512_and_si512(wb, m0f), vxl);
                hb = _mm512_dpbusd_epi32(hb, _mm512_and_si512(wb, mf0), vxh);
            }
            __m512 xdv = _mm512_set1_ps(xd[b]);
            __m512 dva = _mm512_mul_ps(_mm512_cvtph_ps(_mm256_load_si256((const __m256i *)(DA + b * 16u))), xdv);
            __m512 dvb = _mm512_mul_ps(_mm512_cvtph_ps(_mm256_load_si256((const __m256i *)(DB + b * 16u))), xdv);
            __m512 b8 = _mm512_set1_ps((float)(bs32[b] * 8));
            alA = _mm512_fmadd_ps(dva, _mm512_cvtepi32_ps(la), alA);
            ahA = _mm512_fmadd_ps(dva, _mm512_cvtepi32_ps(ha), ahA);
            abA = _mm512_fmadd_ps(dva, b8, abA);
            alB = _mm512_fmadd_ps(dvb, _mm512_cvtepi32_ps(lb), alB);
            ahB = _mm512_fmadd_ps(dvb, _mm512_cvtepi32_ps(hb), ahB);
            abB = _mm512_fmadd_ps(dvb, b8, abB);
        }
        _mm512_storeu_ps(out + (rg+0u)*16u, _mm512_sub_ps(_mm512_fmadd_ps(c16, ahA, alA), abA));
        _mm512_storeu_ps(out + (rg+1u)*16u, _mm512_sub_ps(_mm512_fmadd_ps(c16, ahB, alB), abB));
    }
}

/* JTQ4K-SoA shifted (for direct comparison against shift-free!) */
__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma")))
static void jtq4k_v16_soa(const uint8_t *qs, const uint16_t *ds,
                          const int8_t *xl, const int8_t *xh,
                          const int32_t *bs32, const float *xd,
                          uint32_t rows, uint32_t cols_pad, float *out) {
    uint32_t ng = cols_pad / 32u;
    const __m512i m0f = _mm512_set1_epi8(0x0F);
    const uint32_t *xlu = (const uint32_t *)xl, *xhu = (const uint32_t *)xh;
    for (uint32_t rg = 0; rg + 2u <= rows / 16u; rg += 2u) {
        const uint8_t *QA = qs + (size_t)rg * ng * 256u;
        const uint8_t *QB = qs + (size_t)(rg + 1u) * ng * 256u;
        const uint16_t *DA = ds + (size_t)rg * ng * 16u;
        const uint16_t *DB = ds + (size_t)(rg + 1u) * ng * 16u;
        __m512 accA = _mm512_setzero_ps(), accB = _mm512_setzero_ps();
        for (uint32_t b = 0; b < ng; b++) {
            const uint8_t *qa = QA + b * 256u, *qb = QB + b * 256u;
            if (b + 4u < ng) {
                _mm_prefetch((const char *)(qa + 1024), _MM_HINT_T0);
                _mm_prefetch((const char *)(qb + 1024), _MM_HINT_T0);
            }
            __m512i da = _mm512_setzero_si512(), db = _mm512_setzero_si512();
            for (int t = 0; t < 4; t++) {
                __m512i vxl = _mm512_set1_epi32((int)xlu[b * 4u + t]);
                __m512i vxh = _mm512_set1_epi32((int)xhu[b * 4u + t]);
                __m512i wa = _mm512_load_si512(qa + t * 64);
                __m512i wb = _mm512_load_si512(qb + t * 64);
                da = _mm512_dpbusd_epi32(da, _mm512_and_si512(wa, m0f), vxl);
                da = _mm512_dpbusd_epi32(da, _mm512_and_si512(_mm512_srli_epi16(wa, 4), m0f), vxh);
                db = _mm512_dpbusd_epi32(db, _mm512_and_si512(wb, m0f), vxl);
                db = _mm512_dpbusd_epi32(db, _mm512_and_si512(_mm512_srli_epi16(wb, 4), m0f), vxh);
            }
            __m512i b8 = _mm512_set1_epi32(bs32[b] * 8);
            __m512 xdv = _mm512_set1_ps(xd[b]);
            accA = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtph_ps(_mm256_load_si256((const __m256i *)(DA + b * 16u))), xdv),
                                   _mm512_cvtepi32_ps(_mm512_sub_epi32(da, b8)), accA);
            accB = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtph_ps(_mm256_load_si256((const __m256i *)(DB + b * 16u))), xdv),
                                   _mm512_cvtepi32_ps(_mm512_sub_epi32(db, b8)), accB);
        }
        _mm512_storeu_ps(out + (rg + 0u) * 16u, accA);
        _mm512_storeu_ps(out + (rg + 1u) * 16u, accB);
    }
}

/* ==================== JTQ8KV16-SoA (EXACT 8.500 bpw, 100% 64B aligned!) ==================== */
static void pack_8k_soa(const JTQ8KBlock *src, uint8_t *qs, uint16_t *ds, uint32_t R, uint32_t ng) {
    for (uint32_t rg = 0; rg < R / 16u; rg++) {
        for (uint32_t b = 0; b < ng; b++) {
            size_t idx = (size_t)rg * ng + b;
            for (int r = 0; r < 16; r++) {
                const JTQ8KBlock *blk = &src[(size_t)(rg * 16u + r) * ng + b];
                ds[idx * 16u + r] = blk->d;
                for (int t = 0; t < 8; t++)
                    for (int i = 0; i < 4; i++)
                        qs[idx * 512u + t * 64u + r * 4u + i] = (uint8_t)((uint8_t)blk->qs[t * 4 + i] ^ 0x80u);
            }
        }
    }
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma")))
static void jtq8k_v16_soa(const uint8_t *qs, const uint16_t *ds,
                          const int8_t *xf, const int32_t *bs32, const float *xd,
                          uint32_t rows, uint32_t cols_pad, float *out) {
    uint32_t ng = cols_pad / 32u;
    const uint32_t *xfu = (const uint32_t *)xf;
    for (uint32_t rg = 0; rg + 2u <= rows / 16u; rg += 2u) {
        const uint8_t *QA = qs + (size_t)rg * ng * 512u;
        const uint8_t *QB = qs + (size_t)(rg + 1u) * ng * 512u;
        const uint16_t *DA = ds + (size_t)rg * ng * 16u;
        const uint16_t *DB = ds + (size_t)(rg + 1u) * ng * 16u;
        __m512 accA = _mm512_setzero_ps(), accB = _mm512_setzero_ps();
        for (uint32_t b = 0; b < ng; b++) {
            const uint8_t *qa = QA + b * 512u, *qb = QB + b * 512u;
            if (b + 2u < ng) {
                _mm_prefetch((const char *)(qa + 1024), _MM_HINT_T0);
                _mm_prefetch((const char *)(qb + 1024), _MM_HINT_T0);
            }
            __m512i da = _mm512_setzero_si512(), db = _mm512_setzero_si512();
            for (int t = 0; t < 8; t++) {
                __m512i vx = _mm512_set1_epi32((int)xfu[b * 8u + t]);
                da = _mm512_dpbusd_epi32(da, _mm512_load_si512(qa + t * 64), vx);
                db = _mm512_dpbusd_epi32(db, _mm512_load_si512(qb + t * 64), vx);
            }
            __m512i b128 = _mm512_set1_epi32(bs32[b] * 128);
            __m512 xdv = _mm512_set1_ps(xd[b]);
            accA = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtph_ps(_mm256_load_si256((const __m256i *)(DA + b * 16u))), xdv),
                                   _mm512_cvtepi32_ps(_mm512_sub_epi32(da, b128)), accA);
            accB = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtph_ps(_mm256_load_si256((const __m256i *)(DB + b * 16u))), xdv),
                                   _mm512_cvtepi32_ps(_mm512_sub_epi32(db, b128)), accB);
        }
        _mm512_storeu_ps(out + (rg + 0u) * 16u, accA);
        _mm512_storeu_ps(out + (rg + 1u) * 16u, accB);
    }
}

int main(void) {
    const uint32_t R = 3584u, C = 3584u, nb2 = C / 256u, ng = C / 32u;
    const double mw = (double)R * C / 1e6;
    const int IT = 150;
    float *W = (float *)xa(64, (size_t)R * C * 4u);
    float *x = (float *)xa(64, (size_t)C * 4u);
    float *yv7 = (float *)xa(64, (size_t)R * 4u), *yv8 = (float *)xa(64, (size_t)R * 4u);
    JTQ2KQ8G32 *qx = (JTQ2KQ8G32 *)xa(64, (size_t)ng * sizeof(JTQ2KQ8G32));
    float sc = 1.0f / sqrtf((float)C);
    for (size_t i = 0; i < (size_t)R * C; i++) { float v = rlap() * sc; if ((ru64() & 255u) == 0u) v *= 10.0f; W[i] = v; }
    for (uint32_t c = 0; c < C; c++) x[c] = rgau();
    jtq2k_quant_x_q8g32(x, qx, C, 1);

    int8_t *x0=(int8_t*)xa(64,C/4), *x1=(int8_t*)xa(64,C/4), *x2=(int8_t*)xa(64,C/4), *x3=(int8_t*)xa(64,C/4);
    int16_t *bs16=(int16_t*)xa(64,(C/16)*2); float *xd16=(float*)xa(64,(C/16)*4), *xd8=(float*)xa(64,ng*4);
    int8_t *xl=(int8_t*)xa(64,C/2), *xh=(int8_t*)xa(64,C/2), *xf=(int8_t*)xa(64,C); int32_t *bs32=(int32_t*)xa(64,ng*4);
    JTQV7ActBuf ab; memset(&ab, 0, sizeof(ab));
    ab.x0=x0; ab.x1=x1; ab.x2=x2; ab.x3=x3; ab.bsum16=bs16; ab.xd16=xd16; ab.xl=xl; ab.xh=xh; ab.xf=xf; ab.bsum32=bs32; ab.xd=xd8;
    jtq_v7_pack_2k(qx, C, &ab); jtq_v7_pack_4k(qx, C, &ab); jtq_v7_pack_8k(qx, C, &ab);

    printf("=== JTQ v8 ROUND 2B: SHIFT-FREE & 64B-SoA (STRICTLY vs JTQ v7, 3584x3584 1T) ===\n\n");
    {
        JTQ2KBlock *B = (JTQ2KBlock *)xa(64, (size_t)R * nb2 * sizeof(JTQ2KBlock));
        JTQ2KV16 *V = (JTQ2KV16 *)xa(64, (size_t)(R / 16u) * nb2 * sizeof(JTQ2KV16));
        for (uint32_t r = 0; r < R; r++) jtq2k_encode_row(W + (size_t)r * C, B + (size_t)r * nb2, C, 1);
        pack_2k_v16(B, V, R, nb2);
        double gb = (double)R * nb2 * 84.0 / 1e9;
        jtq2k_matvec_v7(B, qx, R, C, yv7);
        double w0=now_w(), c0=now_c(); for (int i=0;i<IT;i++) jtq2k_matvec_v7(B, qx, R, C, yv7);
        double wv7=(now_w()-w0)/IT, cv7=(now_c()-c0)/IT;
        printf("[1] JTQ2K (2.625 bpw, 4.21 MB) | v7: %.3f ms (%.3f cpu) %.1f Mw/s\n", wv7*1e3, cv7*1e3, mw/wv7);
        #define B2(lbl, fn) do { \
            fn(V,x0,x1,x2,x3,bs16,xd8,R,C,yv8); double pd=pardb(yv7,yv8,R); \
            double t0=now_w(), k0=now_c(); for (int i=0;i<IT*2;i++) fn(V,x0,x1,x2,x3,bs16,xd8,R,C,yv8); \
            double tw=(now_w()-t0)/(IT*2), tc=(now_c()-k0)/(IT*2); \
            printf("  %-18s : %.3f ms | %.3f cpu | %8.1f Mw/s | %4.1f GB/s | %.2fx w | %.2fx c | Par=%.1f\n", lbl, tw*1e3, tc*1e3, mw/tw, gb/tw, wv7/tw, cv7/tc, pd); \
        } while (0)
        B2("v8-V16 dpwssd-fix", jtq2k_v16_dpw_fix);
        B2("v8-V16 shiftfree",  jtq2k_v16_shiftfree);
        B2("v8-V16 sf-32r",     jtq2k_v16_sf_32r);
        B2("v8-V16 vpadd+mul",  jtq2k_v16_vpadd_dpw);
        free(B); free(V);
    }
    {
        JTQ4KBlock *B = (JTQ4KBlock *)xa(64, (size_t)R * ng * sizeof(JTQ4KBlock));
        uint8_t *qs = (uint8_t *)xa(64, (size_t)(R/16u) * ng * 256u);
        uint16_t *ds = (uint16_t *)xa(64, (size_t)(R/16u) * ng * 32u);
        for (uint32_t r = 0; r < R; r++) jtq4k_encode_row(W + (size_t)r * C, B + (size_t)r * ng, C, 1);
        pack_4k_soa(B, qs, ds, R, ng);
        double gb = (double)R * ng * 18.0 / 1e9;
        jtq4k_matvec_v7(B, qx, R, C, yv7);
        double w0=now_w(), c0=now_c(); for (int i=0;i<IT;i++) jtq4k_matvec_v7(B, qx, R, C, yv7);
        double wv7=(now_w()-w0)/IT, cv7=(now_c()-c0)/IT;
        printf("\n[2] JTQ4K (4.500 bpw, 7.23 MB) | v7: %.3f ms (%.3f cpu) %.1f Mw/s\n", wv7*1e3, cv7*1e3, mw/wv7);
        #define B4(lbl, fn) do { \
            fn(qs,ds,xl,xh,bs32,xd8,R,C,yv8); double pd=pardb(yv7,yv8,R); \
            double t0=now_w(), k0=now_c(); for (int i=0;i<IT*2;i++) fn(qs,ds,xl,xh,bs32,xd8,R,C,yv8); \
            double tw=(now_w()-t0)/(IT*2), tc=(now_c()-k0)/(IT*2); \
            printf("  %-18s : %.3f ms | %.3f cpu | %8.1f Mw/s | %4.1f GB/s | %.2fx w | %.2fx c | Par=%.1f\n", lbl, tw*1e3, tc*1e3, mw/tw, gb/tw, wv7/tw, cv7/tc, pd); \
        } while (0)
        B4("v8-V16-SoA shift",  jtq4k_v16_soa);
        B4("v8-V16-SoA shfree", jtq4k_v16_sf_soa);
        free(B); free(qs); free(ds);
    }
    {
        JTQ8KBlock *B = (JTQ8KBlock *)xa(64, (size_t)R * ng * sizeof(JTQ8KBlock));
        uint8_t *qs = (uint8_t *)xa(64, (size_t)(R/16u) * ng * 512u);
        uint16_t *ds = (uint16_t *)xa(64, (size_t)(R/16u) * ng * 32u);
        for (uint32_t r = 0; r < R; r++) jtq8k_encode_row(W + (size_t)r * C, B + (size_t)r * ng, C, 1);
        pack_8k_soa(B, qs, ds, R, ng);
        double gb = (double)R * ng * 34.0 / 1e9;
        jtq8k_matvec_v7(B, qx, R, C, yv7);
        double w0=now_w(), c0=now_c(); for (int i=0;i<IT;i++) jtq8k_matvec_v7(B, qx, R, C, yv7);
        double wv7=(now_w()-w0)/IT, cv7=(now_c()-c0)/IT;
        printf("\n[3] JTQ8K (8.500 bpw, 13.65 MB) | v7: %.3f ms (%.3f cpu) %.1f Mw/s\n", wv7*1e3, cv7*1e3, mw/wv7);
        jtq8k_v16_soa(qs,ds,xf,bs32,xd8,R,C,yv8); double pd=pardb(yv7,yv8,R);
        double t0=now_w(), k0=now_c(); for (int i=0;i<IT*2;i++) jtq8k_v16_soa(qs,ds,xf,bs32,xd8,R,C,yv8);
        double tw=(now_w()-t0)/(IT*2), tc=(now_c()-k0)/(IT*2);
        printf("  %-18s : %.3f ms | %.3f cpu | %8.1f Mw/s | %4.1f GB/s | %.2fx w | %.2fx c | Par=%.1f\n", "v8-V16-SoA", tw*1e3, tc*1e3, mw/tw, gb/tw, wv7/tw, cv7/tc, pd);
        free(B); free(qs); free(ds);
    }
    free(W); free(x); free(yv7); free(yv8); free(qx);
    free(x0); free(x1); free(x2); free(x3); free(bs16); free(xd16); free(xd8);
    free(xl); free(xh); free(xf); free(bs32);
    return 0;
}
