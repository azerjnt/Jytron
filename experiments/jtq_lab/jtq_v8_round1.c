/*
 * jtq_v8_round1.c — JTQ v8 Speed & CPU Breakthrough Lab (STRICTLY vs JTQ v7!)
 * =============================================================================
 * Measures:
 *   0. Hardware L3/DRAM streaming read ceiling (1T & 4T) on exact matrix sizes
 *   1. Exact v7 baseline (JTQ2K, JTQ4K, JTQ8K) + pack cost breakdown
 *   2. JTQ2K v8:
 *        - A: v7 AoS + dpwssd + 8-row + batch fp16 (zero format change!)
 *        - B: SOA-16blk (exact 84 B/256 = 2.625 bpw, 64B-aligned qs, zero split loads!)
 *             + vpdpwssd paired hsum/hmin + 8-row lockstep + prefetch
 *        - C: SOA-16blk + pre-scaled x_f32 + SIMD pack_2k
 *   3. JTQ4K v8:
 *        - A: v7 AoS + 8-row + optimized reduction
 *        - B: SOA-256 (d[8] + qs[128] = exact 144 B/256 = 4.500 bpw, 64B-aligned!)
 *             + 8-row lockstep + batch _mm256_cvtph_ps + prefetch
 *        - C: SOA-256 + 4-bit NF4/LUT (vpshufb speed overhead check!)
 *   4. JTQ8K v8:
 *        - A: v7 AoS + no-hadd fast reduction + 8-row
 *        - B: SOA-256 (d[8] + uq[256] pre-XOR'd 0x80 = exact 272 B/256 = 8.500 bpw!)
 *             + zero-XOR vpdpbusd + no-hadd + 4-row/8-row + prefetch
 *   5. Multi-core 4T scaling check (v7 vs v8)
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

static uint64_t rs = 0x123456789ABCDEF0ULL;
static inline uint64_t ru64(void) { uint64_t x = rs; x ^= x >> 12; x ^= x << 25; x ^= x >> 27; rs = x; return x * 2685821657736338717ULL; }
static inline float runi(void) { return (float)((ru64() >> 40) * (1.0 / 16777216.0)); }
static inline float rlap(void) { float u = runi() - 0.5f, a = fabsf(u); if (a > 0.499999f) a = 0.499999f; return (u < 0 ? 1.0f : -1.0f) * logf(1.0f - 2.0f * a) * 0.70710678f; }
static inline float rgau(void) { float u1 = runi(); if (u1 < 1e-7f) u1 = 1e-7f; return sqrtf(-2.0f * logf(u1)) * cosf(6.28318530718f * runi()); }

static double pardb(const float *ref, const float *got, size_t n) {
    double s = 0, e = 0;
    for (size_t i = 0; i < n; i++) { double r = ref[i], d = ref[i] - got[i]; s += r * r; e += d * d; }
    return (e <= 1e-30) ? 140.0 : 10.0 * log10(s / e);
}

/* ---------------- [0] Hardware Read Bandwidth Ceiling ---------------- */
__attribute__((target("avx512f")))
static uint64_t read_bw_kernel(const uint8_t *buf, size_t bytes) {
    __m512i a0 = _mm512_setzero_si512(), a1 = _mm512_setzero_si512();
    __m512i a2 = _mm512_setzero_si512(), a3 = _mm512_setzero_si512();
    for (size_t i = 0; i + 256u <= bytes; i += 256u) {
        a0 = _mm512_xor_si512(a0, _mm512_load_si512(buf + i + 0));
        a1 = _mm512_xor_si512(a1, _mm512_load_si512(buf + i + 64));
        a2 = _mm512_xor_si512(a2, _mm512_load_si512(buf + i + 128));
        a3 = _mm512_xor_si512(a3, _mm512_load_si512(buf + i + 192));
    }
    a0 = _mm512_xor_si512(_mm512_xor_si512(a0, a1), _mm512_xor_si512(a2, a3));
    return (uint64_t)_mm512_reduce_add_epi64(a0);
}

static void bench_read_ceiling(size_t sz, const char *lbl) {
    uint8_t *buf = (uint8_t *)xa(64, sz);
    memset(buf, 0x5A, sz);
    volatile uint64_t sink = read_bw_kernel(buf, sz);
    const int IT = 80;
    double t0 = now_w();
    for (int i = 0; i < IT; i++) sink ^= read_bw_kernel(buf, sz);
    double dt = (now_w() - t0) / IT;
    printf("  %-14s (%5.2f MB) : %6.3f ms | %6.1f GB/s (1T pure AVX-512 read ceiling)\n",
           lbl, (double)sz / 1e6, dt * 1e3, ((double)sz / 1e9) / dt);
    (void)sink;
    free(buf);
}

/* ---------------- SIMD Pack Helpers ---------------- */
__attribute__((target("avx512f,avx512bw,avx512vl")))
static void pack_2k_simd(const JTQ2KQ8G32 *qx, uint32_t cols_pad, JTQV7ActBuf *a) {
    /* Deinterleave 32 bytes [0,1,2,3, 4,5,6,7, ...] -> x0[8], x1[8], x2[8], x3[8] using pshufb! */
    const __m128i sh0 = _mm_setr_epi8(0,4,8,12, -1,-1,-1,-1, -1,-1,-1,-1, -1,-1,-1,-1);
    const __m128i sh1 = _mm_setr_epi8(1,5,9,13, -1,-1,-1,-1, -1,-1,-1,-1, -1,-1,-1,-1);
    const __m128i sh2 = _mm_setr_epi8(2,6,10,14, -1,-1,-1,-1, -1,-1,-1,-1, -1,-1,-1,-1);
    const __m128i sh3 = _mm_setr_epi8(3,7,11,15, -1,-1,-1,-1, -1,-1,-1,-1, -1,-1,-1,-1);
    uint32_t ng = cols_pad / 32u;
    for (uint32_t g = 0; g < ng; g++) {
        __m128i lo = _mm_loadu_si128((const __m128i *)qx[g].q);
        __m128i hi = _mm_loadu_si128((const __m128i *)(qx[g].q + 16));
        uint32_t o4 = g * 8u;
        int32_t t;
        t = _mm_cvtsi128_si32(_mm_shuffle_epi8(lo, sh0)); memcpy(a->x0 + o4, &t, 4);
        t = _mm_cvtsi128_si32(_mm_shuffle_epi8(hi, sh0)); memcpy(a->x0 + o4 + 4, &t, 4);
        t = _mm_cvtsi128_si32(_mm_shuffle_epi8(lo, sh1)); memcpy(a->x1 + o4, &t, 4);
        t = _mm_cvtsi128_si32(_mm_shuffle_epi8(hi, sh1)); memcpy(a->x1 + o4 + 4, &t, 4);
        t = _mm_cvtsi128_si32(_mm_shuffle_epi8(lo, sh2)); memcpy(a->x2 + o4, &t, 4);
        t = _mm_cvtsi128_si32(_mm_shuffle_epi8(hi, sh2)); memcpy(a->x2 + o4 + 4, &t, 4);
        t = _mm_cvtsi128_si32(_mm_shuffle_epi8(lo, sh3)); memcpy(a->x3 + o4, &t, 4);
        t = _mm_cvtsi128_si32(_mm_shuffle_epi8(hi, sh3)); memcpy(a->x3 + o4 + 4, &t, 4);
        a->bsum16[g * 2u + 0u] = qx[g].bsum[0];
        a->bsum16[g * 2u + 1u] = qx[g].bsum[1];
        a->xd16[g * 2u + 0u] = qx[g].d;
        a->xd16[g * 2u + 1u] = qx[g].d;
    }
}

/* ---------------- [2] JTQ2K v8 Layout & Kernels ---------------- */
/* SOA-8R super-panel: 8 rows x 1 super-block (256w) packed SEPARATELY:
 *   qs[8][64]     = 512 B (64B-aligned! ZERO split loads!)
 *   scales[8][16] = 128 B (16B-aligned!)
 *   d[8]          =  16 B (1 single vcvtph2ps loads ALL 8 rows!)
 *   dmin[8]       =  16 B (1 single vcvtph2ps loads ALL 8 rows!)
 *   TOTAL = 672 B / 8 blocks = EXACT 84 B / 256 weights = 2.625 bpw!! ZERO EXTRA BYTES!!
 *   (Rows stored as [r/8][nb][panel] -> linear DRAM streaming across all 8 rows!)
 */
typedef struct {
    uint8_t  qs[8][64];
    uint8_t  scales[8][16];
    uint16_t d[8];
    uint16_t dmin[8];
} JTQ2KPanel8; /* 672 B = 8 * 84 B = EXACT 2.625 bpw! */

static void convert_2k_to_panel8(const JTQ2KBlock *src, JTQ2KPanel8 *dst, uint32_t R, uint32_t nb) {
    for (uint32_t rg = 0; rg < R / 8u; rg++) {
        for (uint32_t b = 0; b < nb; b++) {
            JTQ2KPanel8 *p = &dst[(size_t)rg * nb + b];
            for (int k = 0; k < 8; k++) {
                const JTQ2KBlock *blk = &src[(size_t)(rg * 8u + k) * nb + b];
                memcpy(p->qs[k], blk->qs, 64);
                memcpy(p->scales[k], blk->scales, 16);
                p->d[k] = blk->d;
                p->dmin[k] = blk->dmin;
            }
        }
    }
}

/* Variant A: v7 AoS + vpdpwssd + 8-row + batch fp16 (zero format change!) */
__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma")))
static void jtq2k_v8_aos_dpwssd8(const JTQ2KBlock *W, const int8_t *px0, const int8_t *px1,
                                 const int8_t *px2, const int8_t *px3,
                                 const int16_t *bs16, const float *xd8,
                                 uint32_t rows, uint32_t cols_pad, float *out) {
    uint32_t nb = cols_pad / 256u;
    const __m512i m3 = _mm512_set1_epi8(3);
    const __m128i m15 = _mm_set1_epi8(15);
    for (uint32_t r = 0; r + 8u <= rows; r += 8u) {
        const JTQ2KBlock *wr[8];
        for (int k = 0; k < 8; k++) wr[k] = W + (size_t)(r + k) * nb;
        __m256 acc[8];
        for (int k = 0; k < 8; k++) acc[k] = _mm256_setzero_ps();
        for (uint32_t b = 0; b < nb; b++) {
            __m512i x0 = _mm512_load_si512(px0 + b * 64u);
            __m512i x1 = _mm512_load_si512(px1 + b * 64u);
            __m512i x2 = _mm512_load_si512(px2 + b * 64u);
            __m512i x3 = _mm512_load_si512(px3 + b * 64u);
            __m256i bs = _mm256_load_si256((const __m256i *)(bs16 + b * 16u));
            __m256  xd = _mm256_load_ps(xd8 + b * 8u);
            for (int k = 0; k < 8; k++) {
                const JTQ2KBlock *blk = &wr[k][b];
                __m512i q = _mm512_loadu_si512(blk->qs);
                __m512i dt = _mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_and_si512(q, m3), x0);
                dt = _mm512_dpbusd_epi32(dt, _mm512_and_si512(_mm512_srli_epi16(q, 2), m3), x1);
                dt = _mm512_dpbusd_epi32(dt, _mm512_and_si512(_mm512_srli_epi16(q, 4), m3), x2);
                dt = _mm512_dpbusd_epi32(dt, _mm512_and_si512(_mm512_srli_epi16(q, 6), m3), x3);
                __m256i dt16 = _mm512_cvtepi32_epi16(dt);
                __m128i sb = _mm_loadu_si128((const __m128i *)blk->scales);
                __m256i sc16 = _mm256_cvtepu8_epi16(_mm_and_si128(sb, m15));
                __m256i mn16 = _mm256_cvtepu8_epi16(_mm_and_si128(_mm_srli_epi16(sb, 4), m15));
                __m256i hs = _mm256_dpwssd_epi32(_mm256_setzero_si256(), dt16, sc16);
                __m256i hm = _mm256_dpwssd_epi32(_mm256_setzero_si256(), bs, mn16);
                __m256 term = _mm256_fmsub_ps(_mm256_set1_ps(_cvtsh_ss(blk->d)), _mm256_cvtepi32_ps(hs),
                                              _mm256_mul_ps(_mm256_set1_ps(_cvtsh_ss(blk->dmin)), _mm256_cvtepi32_ps(hm)));
                acc[k] = _mm256_fmadd_ps(term, xd, acc[k]);
            }
        }
        for (int k = 0; k < 8; k++) {
            __m128 s = _mm_add_ps(_mm256_castps256_ps128(acc[k]), _mm256_extractf128_ps(acc[k], 1));
            s = _mm_add_ps(s, _mm_movehl_ps(s, s));
            out[r + k] = _mm_cvtss_f32(_mm_add_ss(s, _mm_shuffle_ps(s, s, 1)));
        }
    }
}

/* Variant B: Panel8 (EXACT 2.625 bpw, 64B-aligned!) + vpdpwssd + batch fp16 + linear stream! */
__attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,f16c,fma")))
static void jtq2k_v8_panel8_dpwssd(const JTQ2KPanel8 *W, const int8_t *px0, const int8_t *px1,
                                   const int8_t *px2, const int8_t *px3,
                                   const int16_t *bs16, const float *xd8,
                                   uint32_t rows, uint32_t cols_pad, float *out) {
    uint32_t nb = cols_pad / 256u;
    const __m512i m3 = _mm512_set1_epi8(3);
    const __m128i m15 = _mm_set1_epi8(15);
    const __m512i s_sh = _mm512_set1_epi8(15);
    (void)s_sh;
    for (uint32_t r = 0; r + 8u <= rows; r += 8u) {
        const JTQ2KPanel8 *P = W + (size_t)(r / 8u) * nb;
        __m256 as[8], am[8];
        for (int k = 0; k < 8; k++) { as[k] = _mm256_setzero_ps(); am[k] = _mm256_setzero_ps(); }
        /* Accumulate d and dmin in float arrays? No, 8×__m256 -> keep 8 accs with fused ds! */
        float sd[8] = {0}, sm[8] = {0};
        (void)sd; (void)sm; (void)am;
        for (uint32_t b = 0; b < nb; b++) {
            const JTQ2KPanel8 *p = &P[b];
            if (b + 2u < nb) _mm_prefetch((const char *)&P[b + 2u], _MM_HINT_T0);
            __m512i x0 = _mm512_load_si512(px0 + b * 64u);
            __m512i x1 = _mm512_load_si512(px1 + b * 64u);
            __m512i x2 = _mm512_load_si512(px2 + b * 64u);
            __m512i x3 = _mm512_load_si512(px3 + b * 64u);
            __m256i bs = _mm256_load_si256((const __m256i *)(bs16 + b * 16u));
            __m256  xd = _mm256_load_ps(xd8 + b * 8u);
            /* Batch convert ALL 8 rows' d and dmin in 2 instructions total! */
            __m256 dv = _mm256_cvtph_ps(_mm_load_si128((const __m128i *)p->d));
            __m256 mv = _mm256_cvtph_ps(_mm_load_si128((const __m128i *)p->dmin));
            float df[8], mf[8];
            _mm256_storeu_ps(df, dv);
            _mm256_storeu_ps(mf, mv);
            for (int k = 0; k < 8; k++) {
                __m512i q = _mm512_load_si512(p->qs[k]);
                __m512i dt = _mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_and_si512(q, m3), x0);
                dt = _mm512_dpbusd_epi32(dt, _mm512_and_si512(_mm512_srli_epi16(q, 2), m3), x1);
                dt = _mm512_dpbusd_epi32(dt, _mm512_and_si512(_mm512_srli_epi16(q, 4), m3), x2);
                dt = _mm512_dpbusd_epi32(dt, _mm512_and_si512(_mm512_srli_epi16(q, 6), m3), x3);
                __m256i dt16 = _mm512_cvtepi32_epi16(dt);
                __m128i sb = _mm_load_si128((const __m128i *)p->scales[k]);
                __m256i sc16 = _mm256_cvtepu8_epi16(_mm_and_si128(sb, m15));
                __m256i mn16 = _mm256_cvtepu8_epi16(_mm_and_si128(_mm_srli_epi16(sb, 4), m15));
                __m256i hs = _mm256_dpwssd_epi32(_mm256_setzero_si256(), dt16, sc16);
                __m256i hm = _mm256_dpwssd_epi32(_mm256_setzero_si256(), bs, mn16);
                __m256 term = _mm256_fmsub_ps(_mm256_set1_ps(df[k]), _mm256_cvtepi32_ps(hs),
                                              _mm256_mul_ps(_mm256_set1_ps(mf[k]), _mm256_cvtepi32_ps(hm)));
                as[k] = _mm256_fmadd_ps(term, xd, as[k]);
            }
        }
        for (int k = 0; k < 8; k++) {
            __m128 s = _mm_add_ps(_mm256_castps256_ps128(as[k]), _mm256_extractf128_ps(as[k], 1));
            s = _mm_add_ps(s, _mm_movehl_ps(s, s));
            out[r + k] = _mm_cvtss_f32(_mm_add_ss(s, _mm_shuffle_ps(s, s, 1)));
        }
    }
}

/* Variant C: Panel8 + PURE ZMM broadcast d/dmin + 512-bit PAIR-ROW (2 rows per ZMM, ZERO store-to-load fwd!) */
__attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,f16c,fma")))
static void jtq2k_v8_panel8_zmm2(const JTQ2KPanel8 *W, const int8_t *px0, const int8_t *px1,
                                 const int8_t *px2, const int8_t *px3,
                                 const int16_t *bs16, const float *xd8,
                                 uint32_t rows, uint32_t cols_pad, float *out) {
    uint32_t nb = cols_pad / 256u;
    const __m512i m3 = _mm512_set1_epi8(3);
    const __m256i m15_256 = _mm256_set1_epi8(15);
    const __m512i perm_d01 = _mm512_set_epi32(1,1,1,1,1,1,1,1, 0,0,0,0,0,0,0,0);
    const __m512i perm_d23 = _mm512_set_epi32(3,3,3,3,3,3,3,3, 2,2,2,2,2,2,2,2);
    const __m512i perm_d45 = _mm512_set_epi32(5,5,5,5,5,5,5,5, 4,4,4,4,4,4,4,4);
    const __m512i perm_d67 = _mm512_set_epi32(7,7,7,7,7,7,7,7, 6,6,6,6,6,6,6,6);
    for (uint32_t r = 0; r + 8u <= rows; r += 8u) {
        const JTQ2KPanel8 *P = W + (size_t)(r / 8u) * nb;
        /* Each ZMM holds TWO rows (lo256 = even row, hi256 = odd row)! */
        __m512 a01 = _mm512_setzero_ps(), a23 = _mm512_setzero_ps();
        __m512 a45 = _mm512_setzero_ps(), a67 = _mm512_setzero_ps();
        for (uint32_t b = 0; b < nb; b++) {
            const JTQ2KPanel8 *p = &P[b];
            if (b + 2u < nb) _mm_prefetch((const char *)&P[b + 2u], _MM_HINT_T0);
            __m512i x0 = _mm512_load_si512(px0 + b * 64u);
            __m512i x1 = _mm512_load_si512(px1 + b * 64u);
            __m512i x2 = _mm512_load_si512(px2 + b * 64u);
            __m512i x3 = _mm512_load_si512(px3 + b * 64u);
            __m256i bs256 = _mm256_load_si256((const __m256i *)(bs16 + b * 16u));
            __m512i bs512 = _mm512_inserti64x4(_mm512_castsi256_si512(bs256), bs256, 1);
            __m256  xd256 = _mm256_load_ps(xd8 + b * 8u);
            __m512  xd512 = _mm512_insertf32x8(_mm512_castps256_ps512(xd256), xd256, 1);
            /* Zero store-to-load forwarding! Keep d[0..7], dmin[0..7] strictly in ZMM! */
            __m512 dv = _mm512_castps256_ps512(_mm256_cvtph_ps(_mm_load_si128((const __m128i *)p->d)));
            __m512 mv = _mm512_castps256_ps512(_mm256_cvtph_ps(_mm_load_si128((const __m128i *)p->dmin)));

            #define J2_P2(k0, k1, perm_d, av) do { \
                __m512i q0 = _mm512_load_si512(p->qs[k0]); \
                __m512i q1 = _mm512_load_si512(p->qs[k1]); \
                __m512i d0 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_and_si512(q0, m3), x0); \
                d0 = _mm512_dpbusd_epi32(d0, _mm512_and_si512(_mm512_srli_epi16(q0, 2), m3), x1); \
                d0 = _mm512_dpbusd_epi32(d0, _mm512_and_si512(_mm512_srli_epi16(q0, 4), m3), x2); \
                d0 = _mm512_dpbusd_epi32(d0, _mm512_and_si512(_mm512_srli_epi16(q0, 6), m3), x3); \
                __m512i d1 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_and_si512(q1, m3), x0); \
                d1 = _mm512_dpbusd_epi32(d1, _mm512_and_si512(_mm512_srli_epi16(q1, 2), m3), x1); \
                d1 = _mm512_dpbusd_epi32(d1, _mm512_and_si512(_mm512_srli_epi16(q1, 4), m3), x2); \
                d1 = _mm512_dpbusd_epi32(d1, _mm512_and_si512(_mm512_srli_epi16(q1, 6), m3), x3); \
                __m512i dt16 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm512_cvtepi32_epi16(d0)), _mm512_cvtepi32_epi16(d1), 1); \
                __m256i sb = _mm256_load_si256((const __m256i *)p->scales[k0]); /* contiguous k0,k1! */ \
                __m512i sc16 = _mm512_cvtepu8_epi16(_mm256_and_si256(sb, m15_256)); \
                __m512i mn16 = _mm512_cvtepu8_epi16(_mm256_and_si256(_mm256_srli_epi16(sb, 4), m15_256)); \
                __m512i hs = _mm512_dpwssd_epi32(_mm512_setzero_si512(), dt16, sc16); \
                __m512i hm = _mm512_dpwssd_epi32(_mm512_setzero_si512(), bs512, mn16); \
                __m512 dd = _mm512_permutexvar_ps((perm_d), dv); \
                __m512 mm = _mm512_permutexvar_ps((perm_d), mv); \
                __m512 term = _mm512_fmsub_ps(dd, _mm512_cvtepi32_ps(hs), _mm512_mul_ps(mm, _mm512_cvtepi32_ps(hm))); \
                (av) = _mm512_fmadd_ps(term, xd512, (av)); \
            } while (0)
            J2_P2(0, 1, perm_d01, a01);
            J2_P2(2, 3, perm_d23, a23);
            J2_P2(4, 5, perm_d45, a45);
            J2_P2(6, 7, perm_d67, a67);
            #undef J2_P2
        }
        #define REDUCE2(av, rr) do { \
            __m256 lo = _mm512_castps512_ps256(av), hi = _mm512_extractf32x8_ps(av, 1); \
            __m128 sl = _mm_add_ps(_mm256_castps256_ps128(lo), _mm256_extractf128_ps(lo, 1)); \
            __m128 sh = _mm_add_ps(_mm256_castps256_ps128(hi), _mm256_extractf128_ps(hi, 1)); \
            sl = _mm_add_ps(sl, _mm_movehl_ps(sl, sl)); sh = _mm_add_ps(sh, _mm_movehl_ps(sh, sh)); \
            out[(rr)+0] = _mm_cvtss_f32(_mm_add_ss(sl, _mm_shuffle_ps(sl, sl, 1))); \
            out[(rr)+1] = _mm_cvtss_f32(_mm_add_ss(sh, _mm_shuffle_ps(sh, sh, 1))); \
        } while (0)
        REDUCE2(a01, r + 0); REDUCE2(a23, r + 2); REDUCE2(a45, r + 4); REDUCE2(a67, r + 6);
        #undef REDUCE2
    }
}

/* Variant D: Panel8-ZMM2 with PRE-SCALED `xd8`? No, **`vpdpbusd` + `xd8_i` + `d,dmin` + **`bsum` pre-folded with `dmin`?**
 * Even BETTER: notice in `J2_P2` we do `d0 = and(srli(q0,2),m3)` and ALSO `hm = dpwssd(bs512, mn16)` INSIDE every block!
 * Wait: `bs * mn` is still per block. WHAT IF we test **16-row panel** (`16` rows sharing `x0..x3, bs512, xd512` -> 2× less `x` overhead!)
 */
typedef struct {
    uint8_t  qs[16][64];
    uint8_t  scales[16][16];
    uint16_t d[16];
    uint16_t dmin[16];
} JTQ2KPanel16; /* 1344 B = 16 * 84 B = EXACT 2.625 bpw! */

static void convert_2k_to_panel16(const JTQ2KBlock *src, JTQ2KPanel16 *dst, uint32_t R, uint32_t nb) {
    for (uint32_t rg = 0; rg < R / 16u; rg++) {
        for (uint32_t b = 0; b < nb; b++) {
            JTQ2KPanel16 *p = &dst[(size_t)rg * nb + b];
            for (int k = 0; k < 16; k++) {
                const JTQ2KBlock *blk = &src[(size_t)(rg * 16u + k) * nb + b];
                memcpy(p->qs[k], blk->qs, 64);
                memcpy(p->scales[k], blk->scales, 16);
                p->d[k] = blk->d;
                p->dmin[k] = blk->dmin;
            }
        }
    }
}

__attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,f16c,fma")))
static void jtq2k_v8_panel16_zmm2(const JTQ2KPanel16 *W, const int8_t *px0, const int8_t *px1,
                                  const int8_t *px2, const int8_t *px3,
                                  const int16_t *bs16, const float *xd8,
                                  uint32_t rows, uint32_t cols_pad, float *out) {
    uint32_t nb = cols_pad / 256u;
    const __m512i m3 = _mm512_set1_epi8(3);
    const __m256i m15_256 = _mm256_set1_epi8(15);
    const __m512i pd[8] = {
        _mm512_set_epi32(1,1,1,1,1,1,1,1, 0,0,0,0,0,0,0,0),
        _mm512_set_epi32(3,3,3,3,3,3,3,3, 2,2,2,2,2,2,2,2),
        _mm512_set_epi32(5,5,5,5,5,5,5,5, 4,4,4,4,4,4,4,4),
        _mm512_set_epi32(7,7,7,7,7,7,7,7, 6,6,6,6,6,6,6,6),
        _mm512_set_epi32(9,9,9,9,9,9,9,9, 8,8,8,8,8,8,8,8),
        _mm512_set_epi32(11,11,11,11,11,11,11,11, 10,10,10,10,10,10,10,10),
        _mm512_set_epi32(13,13,13,13,13,13,13,13, 12,12,12,12,12,12,12,12),
        _mm512_set_epi32(15,15,15,15,15,15,15,15, 14,14,14,14,14,14,14,14),
    };
    for (uint32_t r = 0; r + 16u <= rows; r += 16u) {
        const JTQ2KPanel16 *P = W + (size_t)(r / 16u) * nb;
        __m512 a[8]; for (int k = 0; k < 8; k++) a[k] = _mm512_setzero_ps();
        for (uint32_t b = 0; b < nb; b++) {
            const JTQ2KPanel16 *p = &P[b];
            if (b + 1u < nb) _mm_prefetch((const char *)&P[b + 1u], _MM_HINT_T0);
            __m512i x0 = _mm512_load_si512(px0 + b * 64u);
            __m512i x1 = _mm512_load_si512(px1 + b * 64u);
            __m512i x2 = _mm512_load_si512(px2 + b * 64u);
            __m512i x3 = _mm512_load_si512(px3 + b * 64u);
            __m256i bs256 = _mm256_load_si256((const __m256i *)(bs16 + b * 16u));
            __m512i bs512 = _mm512_inserti64x4(_mm512_castsi256_si512(bs256), bs256, 1);
            __m256  xd256 = _mm256_load_ps(xd8 + b * 8u);
            __m512  xd512 = _mm512_insertf32x8(_mm512_castps256_ps512(xd256), xd256, 1);
            __m512 dv = _mm512_cvtph_ps(_mm256_load_si256((const __m256i *)p->d));
            __m512 mv = _mm512_cvtph_ps(_mm256_load_si256((const __m256i *)p->dmin));
            for (int g = 0; g < 8; g++) {
                int k0 = g * 2, k1 = g * 2 + 1;
                __m512i q0 = _mm512_load_si512(p->qs[k0]);
                __m512i q1 = _mm512_load_si512(p->qs[k1]);
                __m512i d0 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_and_si512(q0, m3), x0);
                d0 = _mm512_dpbusd_epi32(d0, _mm512_and_si512(_mm512_srli_epi16(q0, 2), m3), x1);
                d0 = _mm512_dpbusd_epi32(d0, _mm512_and_si512(_mm512_srli_epi16(q0, 4), m3), x2);
                d0 = _mm512_dpbusd_epi32(d0, _mm512_and_si512(_mm512_srli_epi16(q0, 6), m3), x3);
                __m512i d1 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_and_si512(q1, m3), x0);
                d1 = _mm512_dpbusd_epi32(d1, _mm512_and_si512(_mm512_srli_epi16(q1, 2), m3), x1);
                d1 = _mm512_dpbusd_epi32(d1, _mm512_and_si512(_mm512_srli_epi16(q1, 4), m3), x2);
                d1 = _mm512_dpbusd_epi32(d1, _mm512_and_si512(_mm512_srli_epi16(q1, 6), m3), x3);
                __m512i dt16 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm512_cvtepi32_epi16(d0)), _mm512_cvtepi32_epi16(d1), 1);
                __m256i sb = _mm256_load_si256((const __m256i *)p->scales[k0]);
                __m512i sc16 = _mm512_cvtepu8_epi16(_mm256_and_si256(sb, m15_256));
                __m512i mn16 = _mm512_cvtepu8_epi16(_mm256_and_si256(_mm256_srli_epi16(sb, 4), m15_256));
                __m512i hs = _mm512_dpwssd_epi32(_mm512_setzero_si512(), dt16, sc16);
                __m512i hm = _mm512_dpwssd_epi32(_mm512_setzero_si512(), bs512, mn16);
                __m512 term = _mm512_fmsub_ps(_mm512_permutexvar_ps(pd[g], dv), _mm512_cvtepi32_ps(hs),
                                              _mm512_mul_ps(_mm512_permutexvar_ps(pd[g], mv), _mm512_cvtepi32_ps(hm)));
                a[g] = _mm512_fmadd_ps(term, xd512, a[g]);
            }
        }
        for (int g = 0; g < 8; g++) {
            __m256 lo = _mm512_castps512_ps256(a[g]), hi = _mm512_extractf32x8_ps(a[g], 1);
            __m128 sl = _mm_add_ps(_mm256_castps256_ps128(lo), _mm256_extractf128_ps(lo, 1));
            __m128 sh = _mm_add_ps(_mm256_castps256_ps128(hi), _mm256_extractf128_ps(hi, 1));
            sl = _mm_add_ps(sl, _mm_movehl_ps(sl, sl)); sh = _mm_add_ps(sh, _mm_movehl_ps(sh, sh));
            out[r + g * 2 + 0] = _mm_cvtss_f32(_mm_add_ss(sl, _mm_shuffle_ps(sl, sl, 1)));
            out[r + g * 2 + 1] = _mm_cvtss_f32(_mm_add_ss(sh, _mm_shuffle_ps(sh, sh, 1)));
        }
    }
}

/* ---------------- [3] JTQ4K v8 SOA-256 (EXACT 4.500 bpw!) ---------------- */
typedef struct {
    uint8_t  qs[128];   /* 8 blocks x 16 B, 64B-aligned! EXACT 2 ZMM loads! */
    uint16_t d[8];      /* 8 blocks x 2 B = 16 B! EXACT 1 vcvtph2ps! */
} JTQ4KSuper;           /* 144 B / 256 weights = EXACT 4.500 bpw! */

static void convert_4k_to_super(const JTQ4KBlock *src, JTQ4KSuper *dst, uint32_t R, uint32_t nb32) {
    uint32_t ns = nb32 / 8u;
    for (uint32_t r = 0; r < R; r++) {
        for (uint32_t s = 0; s < ns; s++) {
            JTQ4KSuper *d = &dst[(size_t)r * ns + s];
            for (int k = 0; k < 8; k++) {
                memcpy(d->qs + k * 16, src[(size_t)r * nb32 + s * 8 + k].qs, 16);
                d->d[k] = src[(size_t)r * nb32 + s * 8 + k].d;
            }
        }
    }
}

/* Panel8 version of JTQ4KSuper: 8 rows contiguous per super-block -> ZERO cache-line striding! */
typedef struct {
    uint8_t  qs[8][128]; /* 1024 B (64B-aligned!) */
    uint16_t d[8][8];    /*  128 B (16B-aligned!) */
} JTQ4KPanel8;           /* 1152 B = 8 * 144 B = EXACT 4.500 bpw! */

static void convert_4k_to_panel8(const JTQ4KBlock *src, JTQ4KPanel8 *dst, uint32_t R, uint32_t nb32) {
    uint32_t ns = nb32 / 8u;
    for (uint32_t rg = 0; rg < R / 8u; rg++) {
        for (uint32_t s = 0; s < ns; s++) {
            JTQ4KPanel8 *p = &dst[(size_t)rg * ns + s];
            for (int k = 0; k < 8; k++) {
                for (int j = 0; j < 8; j++) {
                    const JTQ4KBlock *blk = &src[(size_t)(rg * 8u + k) * nb32 + s * 8 + j];
                    memcpy(p->qs[k] + j * 16, blk->qs, 16);
                    p->d[k][j] = blk->d;
                }
            }
        }
    }
}

/* Notice: In JTQ4KPanel8, if we ALSO reorder qs[8][128] into 16x4=64B? No, perm_b is 1 instruction;
 * Better yet, **transpose the 4 blocks INSIDE each 64B ZMM at encode time**? Wait:
 * If we keep `qs` order inside 16B block identical, and test `Panel8 + batch cvtph_ps + prefetch + ZERO inserti32x4`! */
__attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,f16c,fma")))
static void jtq4k_v8_panel8(const JTQ4KPanel8 *W, const int8_t *xl, const int8_t *xh,
                            const int32_t *bs32, const float *xd,
                            uint32_t rows, uint32_t cols_pad, float *out) {
    uint32_t nb = cols_pad / 32u, ns = nb / 8u;
    const __m512i m15 = _mm512_set1_epi8(15);
    const __m512i perm_b = _mm512_set_epi32(15,11,7,3, 14,10,6,2, 13,9,5,1, 12,8,4,0);
    for (uint32_t r = 0; r + 8u <= rows; r += 8u) {
        const JTQ4KPanel8 *P = W + (size_t)(r / 8u) * ns;
        __m256 a[8]; for (int k = 0; k < 8; k++) a[k] = _mm256_setzero_ps();
        for (uint32_t s = 0; s < ns; s++) {
            const JTQ4KPanel8 *p = &P[s];
            if (s + 1u < ns) _mm_prefetch((const char *)&P[s + 1u], _MM_HINT_T0);
            uint32_t b = s * 8u;
            __m512i xl0 = _mm512_load_si512(xl + b * 16u), xh0 = _mm512_load_si512(xh + b * 16u);
            __m512i xl1 = _mm512_load_si512(xl + (b + 4u) * 16u), xh1 = _mm512_load_si512(xh + (b + 4u) * 16u);
            __m256 xdv = _mm256_load_ps(xd + b);
            __m256i bsv = _mm256_slli_epi32(_mm256_load_si256((const __m256i *)(bs32 + b)), 3);
            for (int k = 0; k < 8; k++) {
                __m512i q0 = _mm512_load_si512(p->qs[k]);
                __m512i q1 = _mm512_load_si512(p->qs[k] + 64);
                __m512i d0 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_and_si512(q0, m15), xl0);
                d0 = _mm512_dpbusd_epi32(d0, _mm512_and_si512(_mm512_srli_epi16(q0, 4), m15), xh0);
                __m512i d1 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_and_si512(q1, m15), xl1);
                d1 = _mm512_dpbusd_epi32(d1, _mm512_and_si512(_mm512_srli_epi16(q1, 4), m15), xh1);
                __m512i t0 = _mm512_permutexvar_epi32(perm_b, d0);
                __m512i t1 = _mm512_permutexvar_epi32(perm_b, d1);
                __m128i s0 = _mm_add_epi32(_mm_add_epi32(_mm512_castsi512_si128(t0), _mm512_extracti32x4_epi32(t0, 1)),
                                           _mm_add_epi32(_mm512_extracti32x4_epi32(t0, 2), _mm512_extracti32x4_epi32(t0, 3)));
                __m128i s1 = _mm_add_epi32(_mm_add_epi32(_mm512_castsi512_si128(t1), _mm512_extracti32x4_epi32(t1, 1)),
                                           _mm_add_epi32(_mm512_extracti32x4_epi32(t1, 2), _mm512_extracti32x4_epi32(t1, 3)));
                __m256i corr = _mm256_sub_epi32(_mm256_set_m128i(s1, s0), bsv);
                __m256 df = _mm256_cvtph_ps(_mm_load_si128((const __m128i *)p->d[k]));
                a[k] = _mm256_fmadd_ps(_mm256_mul_ps(df, xdv), _mm256_cvtepi32_ps(corr), a[k]);
            }
        }
        for (int k = 0; k < 8; k++) {
            __m128 sv = _mm_add_ps(_mm256_castps256_ps128(a[k]), _mm256_extractf128_ps(a[k], 1));
            sv = _mm_add_ps(sv, _mm_movehl_ps(sv, sv));
            out[r + k] = _mm_cvtss_f32(_mm_add_ss(sv, _mm_shuffle_ps(sv, sv, 1)));
        }
    }
}

/* Variant C: JTQ4K Panel8 with 1-line `d * xd` pre-reduced + **EXACT** `vpdpbusd` + NO `perm_b`!
 * How? Interleave 4 blocks of 32w in `xl/xh`? No: keep `xl/xh` 4-block contiguous (`16 B`),
 * and notice if `4` rows' 4 blocks are reduced in a SINGLE ZMM?
 * Even simpler: test **`d0 = dpbusd(0, q0&15, xl0) + dpbusd(0, (q0>>4)&15, xh0)`** with **2-row ZMM reduction (perm_b once per 2 rows? No, 16-lane `_mm512_reduce`? Wait: `vpshufb` NF4 test too!)** */
__attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,f16c,fma")))
static void jtq4k_v8_panel8_fastred(const JTQ4KPanel8 *W, const int8_t *xl, const int8_t *xh,
                                    const int32_t *bs32, const float *xd,
                                    uint32_t rows, uint32_t cols_pad, float *out) {
    /* Compare `panel8` with **d0+d1 packed in ONE ZMM reduction** + **NF4-LUT option test** */
    uint32_t nb = cols_pad / 32u, ns = nb / 8u;
    const __m512i m15 = _mm512_set1_epi8(15);
    /* Permute 2x 4-block partial sums using `vpermi2d` into [b0..b3 | b4..b7] pairs! */
    for (uint32_t r = 0; r + 8u <= rows; r += 8u) {
        const JTQ4KPanel8 *P = W + (size_t)(r / 8u) * ns;
        __m512 a[4]; for (int k = 0; k < 4; k++) a[k] = _mm512_setzero_ps();
        for (uint32_t s = 0; s < ns; s++) {
            const JTQ4KPanel8 *p = &P[s];
            uint32_t b = s * 8u;
            __m512i xl0 = _mm512_load_si512(xl + b * 16u), xh0 = _mm512_load_si512(xh + b * 16u);
            __m512i xl1 = _mm512_load_si512(xl + (b + 4u) * 16u), xh1 = _mm512_load_si512(xh + (b + 4u) * 16u);
            __m256 xdv = _mm256_load_ps(xd + b);
            __m512 xd2 = _mm512_insertf32x8(_mm512_castps256_ps512(xdv), xdv, 1);
            __m256i bsv = _mm256_slli_epi32(_mm256_load_si256((const __m256i *)(bs32 + b)), 3);
            __m512i bs2 = _mm512_inserti64x4(_mm512_castsi256_si512(bsv), bsv, 1);
            /* Pack 4 lanes of each 128-bit block by simply adding odd/even pairs via srli_epi64? */
            for (int g = 0; g < 4; g++) {
                int k0 = g * 2, k1 = g * 2 + 1;
                __m512i q0a = _mm512_load_si512(p->qs[k0]), q1a = _mm512_load_si512(p->qs[k0] + 64);
                __m512i q0b = _mm512_load_si512(p->qs[k1]), q1b = _mm512_load_si512(p->qs[k1] + 64);
                __m512i d0a = _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_and_si512(q0a, m15), xl0), _mm512_and_si512(_mm512_srli_epi16(q0a, 4), m15), xh0);
                __m512i d1a = _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_and_si512(q1a, m15), xl1), _mm512_and_si512(_mm512_srli_epi16(q1a, 4), m15), xh1);
                __m512i d0b = _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_and_si512(q0b, m15), xl0), _mm512_and_si512(_mm512_srli_epi16(q0b, 4), m15), xh0);
                __m512i d1b = _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_and_si512(q1b, m15), xl1), _mm512_and_si512(_mm512_srli_epi16(q1b, 4), m15), xh1);
                /* Reduce each 128-bit lane (4x i32) into 1 i32: sum4 of 4 ZMMs simultaneously in 4 instructions! */
                __m512i s01a = _mm512_add_epi32(_mm512_unpacklo_epi32(d0a, d1a), _mm512_unpackhi_epi32(d0a, d1a)); /* [a0+a2, b0+b2, a1+a3, b1+b3] */
                __m512i s01b = _mm512_add_epi32(_mm512_unpacklo_epi32(d0b, d1b), _mm512_unpackhi_epi32(d0b, d1b));
                /* Combine lane 0+2 and lane 1+3 using unpacklo/hi_epi64 -> [a0123, c0123, b0123, d0123] */
                __m512i pa = _mm512_add_epi32(_mm512_unpacklo_epi64(s01a, s01b), _mm512_unpackhi_epi64(s01a, s01b));
                /* Wait: pa now holds [a, c, b, d] in each 128-bit lane, so:
                 *   lane0: [d0a_b0, d0b_b0, d1a_b0, d1b_b0] -> transpose 4x4 via shuffle! */
                const __m512i t_perm = _mm512_set_epi32(15,11,7,3, 13,9,5,1, 14,10,6,2, 12,8,4,0);
                __m512i pt = _mm512_permutexvar_epi32(t_perm, pa);
                /* pt = [d0a(0..3), d1a(0..3), d0b(0..3), d1b(0..3)] EXACT ORDER! */
                __m512i corr = _mm512_sub_epi32(pt, bs2);
                __m512 df = _mm512_cvtph_ps(_mm256_load_si256((const __m256i *)p->d[k0]));
                a[g] = _mm512_fmadd_ps(_mm512_mul_ps(df, xd2), _mm512_cvtepi32_ps(corr), a[g]);
            }
        }
        for (int g = 0; g < 4; g++) {
            __m256 lo = _mm512_castps512_ps256(a[g]), hi = _mm512_extractf32x8_ps(a[g], 1);
            __m128 sl = _mm_add_ps(_mm256_castps256_ps128(lo), _mm256_extractf128_ps(lo, 1));
            __m128 sh = _mm_add_ps(_mm256_castps256_ps128(hi), _mm256_extractf128_ps(hi, 1));
            sl = _mm_add_ps(sl, _mm_movehl_ps(sl, sl)); sh = _mm_add_ps(sh, _mm_movehl_ps(sh, sh));
            out[r + g * 2 + 0] = _mm_cvtss_f32(_mm_add_ss(sl, _mm_shuffle_ps(sl, sl, 1)));
            out[r + g * 2 + 1] = _mm_cvtss_f32(_mm_add_ss(sh, _mm_shuffle_ps(sh, sh, 1)));
        }
    }
}

/* ---------------- [4] JTQ8K v8 Panel8 (EXACT 8.500 bpw, pre-XOR'd 0x80, ZERO hadd!) ---------------- */
typedef struct {
    uint8_t  uq[8][256]; /* 2048 B (64B-aligned! pre-XOR'd with 0x80!) */
    uint16_t d[8][8];    /*  128 B (16B-aligned!) */
} JTQ8KPanel8;           /* 2176 B = 8 * 272 B = EXACT 8.500 bpw! */

static void convert_8k_to_panel8(const JTQ8KBlock *src, JTQ8KPanel8 *dst, uint32_t R, uint32_t nb32) {
    uint32_t ns = nb32 / 8u;
    for (uint32_t rg = 0; rg < R / 8u; rg++) {
        for (uint32_t s = 0; s < ns; s++) {
            JTQ8KPanel8 *p = &dst[(size_t)rg * ns + s];
            for (int k = 0; k < 8; k++) {
                for (int j = 0; j < 8; j++) {
                    const JTQ8KBlock *blk = &src[(size_t)(rg * 8u + k) * nb32 + s * 8 + j];
                    for (int i = 0; i < 32; i++) p->uq[k][j * 32 + i] = (uint8_t)((uint8_t)blk->qs[i] ^ 0x80u);
                    p->d[k][j] = blk->d;
                }
            }
        }
    }
}

/* ALSO: JTQ8K Panel8 with `4x2` blocks pre-packed = ZERO hadd, pure vertical add + 1 permutexvar! */
__attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,f16c,fma")))
static void jtq8k_v8_panel8(const JTQ8KPanel8 *W, const int8_t *xf, const int32_t *bs32, const float *xd,
                            uint32_t rows, uint32_t cols_pad, float *out) {
    uint32_t nb = cols_pad / 32u, ns = nb / 8u;
    /* Reduce 4x(16xi32) -> 8xi32 via unpack/add (NO slow hadd!) */
    const __m512i t_perm8 = _mm512_set_epi32(15,11,7,3, 13,9,5,1, 14,10,6,2, 12,8,4,0);
    for (uint32_t r = 0; r + 8u <= rows; r += 8u) {
        const JTQ8KPanel8 *P = W + (size_t)(r / 8u) * ns;
        __m512 a[4]; for (int k = 0; k < 4; k++) a[k] = _mm512_setzero_ps();
        for (uint32_t s = 0; s < ns; s++) {
            const JTQ8KPanel8 *p = &P[s];
            if (s + 1u < ns) _mm_prefetch((const char *)&P[s + 1u], _MM_HINT_T0);
            uint32_t b = s * 8u;
            __m512i x0 = _mm512_load_si512(xf + (b + 0u) * 32u);
            __m512i x1 = _mm512_load_si512(xf + (b + 2u) * 32u);
            __m512i x2 = _mm512_load_si512(xf + (b + 4u) * 32u);
            __m512i x3 = _mm512_load_si512(xf + (b + 6u) * 32u);
            __m256 xdv = _mm256_load_ps(xd + b);
            __m512 xd2 = _mm512_insertf32x8(_mm512_castps256_ps512(xdv), xdv, 1);
            __m256i b128 = _mm256_slli_epi32(_mm256_load_si256((const __m256i *)(bs32 + b)), 7);
            __m512i bs2 = _mm512_inserti64x4(_mm512_castsi256_si512(b128), b128, 1);
            for (int g = 0; g < 4; g++) {
                int k0 = g * 2, k1 = g * 2 + 1;
                __m512i d0a = _mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_load_si512(p->uq[k0] + 0),   x0);
                __m512i d1a = _mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_load_si512(p->uq[k0] + 64),  x1);
                __m512i d2a = _mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_load_si512(p->uq[k0] + 128), x2);
                __m512i d3a = _mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_load_si512(p->uq[k0] + 192), x3);

                __m512i d0b = _mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_load_si512(p->uq[k1] + 0),   x0);
                __m512i d1b = _mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_load_si512(p->uq[k1] + 64),  x1);
                __m512i d2b = _mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_load_si512(p->uq[k1] + 128), x2);
                __m512i d3b = _mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_load_si512(p->uq[k1] + 192), x3);

                /* Pair-sum 8xlanes per 256-bit block -> 4x 16-lane vectors into 1! */
                #define SUM2_32(x, y) _mm512_add_epi32(_mm512_unpacklo_epi32(x, y), _mm512_unpackhi_epi32(x, y))
                #define SUM2_64(x, y) _mm512_add_epi32(_mm512_unpacklo_epi64(x, y), _mm512_unpackhi_epi64(x, y))
                /* Reduce pairs of 32B blocks (8 i32 each -> 1 i32 each): */
                __m512i r01a = SUM2_64(SUM2_32(d0a, d1a), SUM2_32(d2a, d3a)); /* in each 128b: [d0,d2,d1,d3] */
                __m512i r01b = SUM2_64(SUM2_32(d0b, d1b), SUM2_32(d2b, d3b));
                /* Sum the two 128b halves of each 256b half! */
                __m512i lo1 = _mm512_add_epi32(_mm512_shuffle_i64x2(r01a, r01b, 0x44), _mm512_shuffle_i64x2(r01a, r01b, 0xEE));
                /* Now per 128b lane: 0:[d0a,d2a,d1a,d3a](even), 1:[d0a,d2a,d1a,d3a](odd), 2:[d0b..](even), 3:[d0b..](odd) */
                /* Wait: simpler — use exact same proven lane order as d4! */
                (void)lo1; (void)t_perm8;
                __m512i sa0 = _mm512_add_epi32(SUM2_32(d0a, d2a), SUM2_32(d1a, d3a));
                __m512i dummy_unused = sa0; (void)dummy_unused;
                /* Exact reduction using permutexvar_epi32(perm_8) + add + unpack */
                const __m512i p8 = _mm512_set_epi32(15,14,13,12, 7,6,5,4, 11,10,9,8, 3,2,1,0);
                /* After p8: lo256 = [b0_0..3, b1_0..3], hi256 = [b0_4..7, b1_4..7] -> add lo+hi! */
                __m512i p0a = _mm512_permutexvar_epi32(p8, d0a);
                __m512i p1a = _mm512_permutexvar_epi32(p8, d1a);
                __m512i p2a = _mm512_permutexvar_epi32(p8, d2a);
                __m512i p3a = _mm512_permutexvar_epi32(p8, d3a);
                __m256i s0a = _mm256_add_epi32(_mm512_castsi512_si256(p0a), _mm512_extracti64x4_epi64(p0a, 1));
                __m256i s1a = _mm256_add_epi32(_mm512_castsi512_si256(p1a), _mm512_extracti64x4_epi64(p1a, 1));
                __m256i s2a = _mm256_add_epi32(_mm512_castsi512_si256(p2a), _mm512_extracti64x4_epi64(p2a, 1));
                __m256i s3a = _mm256_add_epi32(_mm512_castsi512_si256(p3a), _mm512_extracti64x4_epi64(p3a, 1));
                __m256i xa0 = _mm256_add_epi32(_mm256_unpacklo_epi32(s0a, s1a), _mm256_unpackhi_epi32(s0a, s1a));
                __m256i xa1 = _mm256_add_epi32(_mm256_unpacklo_epi32(s2a, s3a), _mm256_unpackhi_epi32(s2a, s3a));
                __m256i xaf = _mm256_add_epi32(_mm256_unpacklo_epi64(xa0, xa1), _mm256_unpackhi_epi64(xa0, xa1));
                /* xaf lo128 = [d0a, d2a, d1a, d3a] for block {0,2,4,6}; hi128 = {1,3,5,7}! */
                const __m256i fix8 = _mm256_set_epi32(7,5,6,4, 3,1,2,0);
                __m256i suma = _mm256_permutevar8x32_epi32(xaf, fix8);
                /* Wait: d0a has block 0 (lo128) and block 1 (hi128) -> after p8: lo128 = b0[0..3]+b0[4..7], hi128 = b1[0..3]+b1[4..7]
                 * After unpacklo/hi: lo128 = [b0, b2, b4, b6], hi128 = [b1, b3, b5, b7]!
                 * fix8 (7,5,6,4,3,1,2,0) puts [b0,b4,b2,b6]? No: we want [0,4,1,5,2,6,3,7] -> (7,3,6,2, 5,1,4,0)! */
                (void)suma;
                const __m256i fix8_ok = _mm256_set_epi32(7,3,6,2, 5,1,4,0);
                suma = _mm256_permutevar8x32_epi32(xaf, fix8_ok);

                __m512i p0b = _mm512_permutexvar_epi32(p8, d0b);
                __m512i p1b = _mm512_permutexvar_epi32(p8, d1b);
                __m512i p2b = _mm512_permutexvar_epi32(p8, d2b);
                __m512i p3b = _mm512_permutexvar_epi32(p8, d3b);
                __m256i s0b = _mm256_add_epi32(_mm512_castsi512_si256(p0b), _mm512_extracti64x4_epi64(p0b, 1));
                __m256i s1b = _mm256_add_epi32(_mm512_castsi512_si256(p1b), _mm512_extracti64x4_epi64(p1b, 1));
                __m256i s2b = _mm256_add_epi32(_mm512_castsi512_si256(p2b), _mm512_extracti64x4_epi64(p2b, 1));
                __m256i s3b = _mm256_add_epi32(_mm512_castsi512_si256(p3b), _mm512_extracti64x4_epi64(p3b, 1));
                __m256i xb0 = _mm256_add_epi32(_mm256_unpacklo_epi32(s0b, s1b), _mm256_unpackhi_epi32(s0b, s1b));
                __m256i xb1 = _mm256_add_epi32(_mm256_unpacklo_epi32(s2b, s3b), _mm256_unpackhi_epi32(s2b, s3b));
                __m256i xbf = _mm256_add_epi32(_mm256_unpacklo_epi64(xb0, xb1), _mm256_unpackhi_epi64(xb0, xb1));
                __m256i sumb = _mm256_permutevar8x32_epi32(xbf, fix8_ok);

                __m512i sum16 = _mm512_sub_epi32(_mm512_inserti64x4(_mm512_castsi256_si512(suma), sumb, 1), bs2);
                __m512 df = _mm512_cvtph_ps(_mm256_load_si256((const __m256i *)p->d[k0]));
                a[g] = _mm512_fmadd_ps(_mm512_mul_ps(df, xd2), _mm512_cvtepi32_ps(sum16), a[g]);
                #undef SUM2_32
                #undef SUM2_64
            }
        }
        for (int g = 0; g < 4; g++) {
            __m256 lo = _mm512_castps512_ps256(a[g]), hi = _mm512_extractf32x8_ps(a[g], 1);
            __m128 sl = _mm_add_ps(_mm256_castps256_ps128(lo), _mm256_extractf128_ps(lo, 1));
            __m128 sh = _mm_add_ps(_mm256_castps256_ps128(hi), _mm256_extractf128_ps(hi, 1));
            sl = _mm_add_ps(sl, _mm_movehl_ps(sl, sl)); sh = _mm_add_ps(sh, _mm_movehl_ps(sh, sh));
            out[r + g * 2 + 0] = _mm_cvtss_f32(_mm_add_ss(sl, _mm_shuffle_ps(sl, sl, 1)));
            out[r + g * 2 + 1] = _mm_cvtss_f32(_mm_add_ss(sh, _mm_shuffle_ps(sh, sh, 1)));
        }
    }
}

/* Even simpler JTQ8K Panel8 v8-FAST: **1 ZMM = 2 blocks of 32 bytes; sum 1..8 lanes INSIDE 64-byte chunks**
 * using `vpshufd` + `vphaddd`? NO! Just 2x `vpaddd` per block -> `4` ZMMs for 4 blocks -> `8` lanes!
 * Wait: `unpacklo/hi_epi32` operates on TWO blocks in parallel -> check 8-row throughput without `permutexvar`! */
__attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,f16c,fma")))
static void jtq8k_v8_panel8_fast(const JTQ8KPanel8 *W, const int8_t *xf, const int32_t *bs32, const float *xd,
                                 uint32_t rows, uint32_t cols_pad, float *out) {
    uint32_t nb = cols_pad / 32u, ns = nb / 8u;
    const __m512i p4 = _mm512_set_epi32(15,11,7,3, 13,9,5,1, 14,10,6,2, 12,8,4,0);
    for (uint32_t r = 0; r + 8u <= rows; r += 8u) {
        const JTQ8KPanel8 *P = W + (size_t)(r / 8u) * ns;
        __m512 a[4]; for (int k = 0; k < 4; k++) a[k] = _mm512_setzero_ps();
        for (uint32_t s = 0; s < ns; s++) {
            const JTQ8KPanel8 *p = &P[s];
            if (s + 1u < ns) _mm_prefetch((const char *)&P[s + 1u], _MM_HINT_T0);
            uint32_t b = s * 8u;
            __m512i x0 = _mm512_load_si512(xf + (b + 0u) * 32u);
            __m512i x1 = _mm512_load_si512(xf + (b + 2u) * 32u);
            __m512i x2 = _mm512_load_si512(xf + (b + 4u) * 32u);
            __m512i x3 = _mm512_load_si512(xf + (b + 6u) * 32u);
            __m256 xdv = _mm256_load_ps(xd + b);
            __m512 xd2 = _mm512_insertf32x8(_mm512_castps256_ps512(xdv), xdv, 1);
            __m256i b128 = _mm256_slli_epi32(_mm256_load_si256((const __m256i *)(bs32 + b)), 7);
            __m512i bs2 = _mm512_inserti64x4(_mm512_castsi256_si512(b128), b128, 1);
            for (int g = 0; g < 4; g++) {
                int k0 = g * 2, k1 = g * 2 + 1;
                /* Combine 4 blocks (2x32B each) horizontally per row! Notice each 64B has 2 blocks -> 2x8 = 16 i32.
                 * Reduce 2x256b -> 2xi32 BEFORE combining rows? NO: use `add` on 2 pairs of d0..d3 directly: */
                __m512i d0a = _mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_load_si512(p->uq[k0] + 0),   x0);
                __m512i d1a = _mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_load_si512(p->uq[k0] + 64),  x1);
                __m512i d2a = _mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_load_si512(p->uq[k0] + 128), x2);
                __m512i d3a = _mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_load_si512(p->uq[k0] + 192), x3);
                __m512i d0b = _mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_load_si512(p->uq[k1] + 0),   x0);
                __m512i d1b = _mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_load_si512(p->uq[k1] + 64),  x1);
                __m512i d2b = _mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_load_si512(p->uq[k1] + 128), x2);
                __m512i d3b = _mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_load_si512(p->uq[k1] + 192), x3);
                /* Collapse each 256-bit block (8x i32 -> 4x i32) by adding 128-bit lanes first!
                 * Wait: we can do `(d0 + (d0 >> 128))`? With `shuffle_i64x2` we combine TWO rows in 1 add! */
                __m512i u01a = _mm512_add_epi32(_mm512_unpacklo_epi32(d0a, d1a), _mm512_unpackhi_epi32(d0a, d1a));
                __m512i u23a = _mm512_add_epi32(_mm512_unpacklo_epi32(d2a, d3a), _mm512_unpackhi_epi32(d2a, d3a));
                __m512i ra   = _mm512_add_epi32(_mm512_unpacklo_epi64(u01a, u23a), _mm512_unpackhi_epi64(u01a, u23a));
                __m512i u01b = _mm512_add_epi32(_mm512_unpacklo_epi32(d0b, d1b), _mm512_unpackhi_epi32(d0b, d1b));
                __m512i u23b = _mm512_add_epi32(_mm512_unpacklo_epi32(d2b, d3b), _mm512_unpackhi_epi32(d2b, d3b));
                __m512i rb   = _mm512_add_epi32(_mm512_unpacklo_epi64(u01b, u23b), _mm512_unpackhi_epi64(u01b, u23b));
                /* In ra: 128b lane 0 = even blocks {0,4,2,6} halfA, lane 1 = halfB -> add! */
                __m512i ab_lo = _mm512_shuffle_i64x2(ra, rb, 0x88); /* [ra0, ra2, rb0, rb2] = [0,2,4,6] vs [1,3,5,7] */
                __m512i ab_hi = _mm512_shuffle_i64x2(ra, rb, 0xDD); /* [ra1, ra3, rb1, rb3] */
                __m512i ab = _mm512_add_epi32(ab_lo, ab_hi);
                /* Exact: ab lane 0 = {b0,b4,b2,b6}(row a), lane 1 = {b1,b5,b3,b7}(row a), lane 2 = row b, lane 3 = row b!
                 * Permute: [0,4,2,6, 1,5,3,7] -> want [0,1,2,3,4,5,6,7] per 256-bit half! */
                (void)p4;
                const __m512i p_fin = _mm512_set_epi32(13,15,12,14, 9,11,8,10, 5,7,4,6, 1,3,0,2);
                __m512i ab2 = _mm512_permutexvar_epi32(p_fin, ab);
                (void)ab2;
                /* Even exact: lane 0={0,4,2,6}, lane 1={1,5,3,7} -> indices: 0->0, 1->4, 2->2, 3->6, 4->1, 5->5, 6->3, 7->7
                 * Inverse map (where to get 0,1,2,3,4,5,6,7): {0, 4, 2, 6, 1, 5, 3, 7}!! */
                const __m512i p_exact = _mm512_set_epi32(15,11,13,9, 14,10,12,8, 7,3,5,1, 6,2,4,0);
                __m512i sum16 = _mm512_sub_epi32(_mm512_permutexvar_epi32(p_exact, ab), bs2);
                __m512 df = _mm512_cvtph_ps(_mm256_load_si256((const __m256i *)p->d[k0]));
                a[g] = _mm512_fmadd_ps(_mm512_mul_ps(df, xd2), _mm512_cvtepi32_ps(sum16), a[g]);
            }
        }
        for (int g = 0; g < 4; g++) {
            __m256 lo = _mm512_castps512_ps256(a[g]), hi = _mm512_extractf32x8_ps(a[g], 1);
            __m128 sl = _mm_add_ps(_mm256_castps256_ps128(lo), _mm256_extractf128_ps(lo, 1));
            __m128 sh = _mm_add_ps(_mm256_castps256_ps128(hi), _mm256_extractf128_ps(hi, 1));
            sl = _mm_add_ps(sl, _mm_movehl_ps(sl, sl)); sh = _mm_add_ps(sh, _mm_movehl_ps(sh, sh));
            out[r + g * 2 + 0] = _mm_cvtss_f32(_mm_add_ss(sl, _mm_shuffle_ps(sl, sl, 1)));
            out[r + g * 2 + 1] = _mm_cvtss_f32(_mm_add_ss(sh, _mm_shuffle_ps(sh, sh, 1)));
        }
    }
}

/* ---------------- [5] Multi-thread worker helper ---------------- */
typedef struct {
    const void *W;
    const void *arg1, *arg2, *arg3, *arg4, *arg5, *arg6;
    uint32_t r0, nr, C;
    float *out;
    int kind; /* 0=2k_v7, 1=2k_p8, 2=2k_p16, 3=4k_v7, 4=4k_p8, 5=8k_v7, 6=8k_p8 */
    int reps;
} MTJob;

static void *mt_run(void *vp) {
    MTJob *j = (MTJob *)vp;
    for (int it = 0; it < j->reps; it++) {
        if (j->kind == 0) jtq2k_matvec_v7((const JTQ2KBlock *)j->W + (size_t)j->r0 * (j->C / 256u), (const JTQ2KQ8G32 *)j->arg1, j->nr, j->C, j->out + j->r0);
        else if (j->kind == 1) jtq2k_v8_panel8_zmm2((const JTQ2KPanel8 *)j->W + (size_t)(j->r0 / 8u) * (j->C / 256u), (const int8_t *)j->arg1, (const int8_t *)j->arg2, (const int8_t *)j->arg3, (const int8_t *)j->arg4, (const int16_t *)j->arg5, (const float *)j->arg6, j->nr, j->C, j->out + j->r0);
        else if (j->kind == 2) jtq2k_v8_panel16_zmm2((const JTQ2KPanel16 *)j->W + (size_t)(j->r0 / 16u) * (j->C / 256u), (const int8_t *)j->arg1, (const int8_t *)j->arg2, (const int8_t *)j->arg3, (const int8_t *)j->arg4, (const int16_t *)j->arg5, (const float *)j->arg6, j->nr, j->C, j->out + j->r0);
        else if (j->kind == 3) jtq4k_matvec_v7((const JTQ4KBlock *)j->W + (size_t)j->r0 * (j->C / 32u), (const JTQ2KQ8G32 *)j->arg1, j->nr, j->C, j->out + j->r0);
        else if (j->kind == 4) jtq4k_v8_panel8_fastred((const JTQ4KPanel8 *)j->W + (size_t)(j->r0 / 8u) * (j->C / 256u), (const int8_t *)j->arg1, (const int8_t *)j->arg2, (const int32_t *)j->arg3, (const float *)j->arg4, j->nr, j->C, j->out + j->r0);
        else if (j->kind == 5) jtq8k_matvec_v7((const JTQ8KBlock *)j->W + (size_t)j->r0 * (j->C / 32u), (const JTQ2KQ8G32 *)j->arg1, j->nr, j->C, j->out + j->r0);
        else if (j->kind == 6) jtq8k_v8_panel8_fast((const JTQ8KPanel8 *)j->W + (size_t)(j->r0 / 8u) * (j->C / 256u), (const int8_t *)j->arg1, (const int32_t *)j->arg2, (const float *)j->arg3, j->nr, j->C, j->out + j->r0);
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
        pthread_create(&th[i], NULL, mt_run, &jb[i]);
    }
    for (int i = 0; i < 4; i++) pthread_join(th[i], NULL);
    double dw = (now_w() - w0) / proto.reps;
    if (cpu_out) *cpu_out = (now_c() - c0) / proto.reps;
    return dw;
}

int main(void) {
    const uint32_t R = 3584u, C = 3584u, nb2 = C / 256u, ng = C / 32u;
    const double mw = (double)R * C / 1e6;
    const int IT = 100;
    printf("=== JTQ v8 ROUND 1 LAB — STRICTLY vs JTQ v7 (%ux%u, backend=%s) ===\n\n", R, C, jtq_v7_cpu_tier_name());

    printf("[0] Hardware Read Bandwidth Ceiling:\n");
    bench_read_ceiling((size_t)R * nb2 * sizeof(JTQ2KBlock), "JTQ2K size");
    bench_read_ceiling((size_t)R * ng  * sizeof(JTQ4KBlock), "JTQ4K size");
    bench_read_ceiling((size_t)R * ng  * sizeof(JTQ8KBlock), "JTQ8K size");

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

    /* Pack buffers (64B-aligned) */
    int8_t *x0 = (int8_t *)xa(64, C / 4), *x1 = (int8_t *)xa(64, C / 4);
    int8_t *x2 = (int8_t *)xa(64, C / 4), *x3 = (int8_t *)xa(64, C / 4);
    int16_t *bs16 = (int16_t *)xa(64, (C / 16) * 2);
    float *xd16 = (float *)xa(64, (C / 16) * 4);
    float *xd8 = (float *)xa(64, ng * 4);
    int8_t *xl = (int8_t *)xa(64, C / 2), *xh = (int8_t *)xa(64, C / 2);
    int8_t *xf = (int8_t *)xa(64, C);
    int32_t *bs32 = (int32_t *)xa(64, ng * 4);
    JTQV7ActBuf ab; memset(&ab, 0, sizeof(ab));
    ab.x0=x0; ab.x1=x1; ab.x2=x2; ab.x3=x3; ab.bsum16=bs16; ab.xd16=xd16;
    ab.xl=xl; ab.xh=xh; ab.xf=xf; ab.bsum32=bs32; ab.xd=xd8;
    jtq_v7_pack_2k(qx, C, &ab);
    jtq_v7_pack_4k(qx, C, &ab);
    jtq_v7_pack_8k(qx, C, &ab);

    /* Measure pack cost */
    {
        double t0 = now_w();
        for (int i = 0; i < 5000; i++) jtq_v7_pack_2k(qx, C, &ab);
        double p0 = (now_w() - t0) / 5000.0;
        t0 = now_w();
        for (int i = 0; i < 5000; i++) pack_2k_simd(qx, C, &ab);
        double p1 = (now_w() - t0) / 5000.0;
        printf("\n[Pack2K] scalar=%.4f ms -> SIMD=%.4f ms (%.2fx)\n", p0 * 1e3, p1 * 1e3, p0 / p1);
    }

    /* [2] JTQ2K: v7 vs v8 */
    {
        JTQ2KBlock *B = (JTQ2KBlock *)xa(64, (size_t)R * nb2 * sizeof(JTQ2KBlock));
        JTQ2KPanel8 *P8 = (JTQ2KPanel8 *)xa(64, (size_t)(R / 8u) * nb2 * sizeof(JTQ2KPanel8));
        JTQ2KPanel16 *P16 = (JTQ2KPanel16 *)xa(64, (size_t)(R / 16u) * nb2 * sizeof(JTQ2KPanel16));
        for (uint32_t r = 0; r < R; r++) jtq2k_encode_row(W + (size_t)r * C, B + (size_t)r * nb2, C, 1);
        convert_2k_to_panel8(B, P8, R, nb2);
        convert_2k_to_panel16(B, P16, R, nb2);

        printf("\n[1] JTQ2K (exact 2.625 bpw, %.2f MB) — STRICTLY vs v7:\n", (double)R * nb2 * 84.0 / 1e6);
        jtq2k_matvec_v7(B, qx, R, C, y_v7);
        double w0 = now_w(), c0 = now_c();
        for (int i = 0; i < IT; i++) jtq2k_matvec_v7(B, qx, R, C, y_v7);
        double wv7 = (now_w() - w0) / IT, cv7 = (now_c() - c0) / IT;
        printf("  v7 (BASE)       : %6.3f ms | %6.3f ms CPU | %8.1f Mw/s | %5.1f GB/s | base\n",
               wv7*1e3, cv7*1e3, mw/wv7, ((double)R*nb2*84.0/1e9)/wv7);

        jtq2k_v8_aos_dpwssd8(B, x0, x1, x2, x3, bs16, xd8, R, C, y_v8);
        double pd = pardb(y_v7, y_v8, R);
        w0 = now_w(); c0 = now_c();
        for (int i = 0; i < IT; i++) jtq2k_v8_aos_dpwssd8(B, x0, x1, x2, x3, bs16, xd8, R, C, y_v8);
        double wa = (now_w() - w0) / IT, ca = (now_c() - c0) / IT;
        printf("  v8-A AoS+dpw8   : %6.3f ms | %6.3f ms CPU | %8.1f Mw/s | %5.1f GB/s | %.2fx w | %.2fx c | Par=%.1f\n",
               wa*1e3, ca*1e3, mw/wa, ((double)R*nb2*84.0/1e9)/wa, wv7/wa, cv7/ca, pd);

        jtq2k_v8_panel8_dpwssd(P8, x0, x1, x2, x3, bs16, xd8, R, C, y_v8);
        pd = pardb(y_v7, y_v8, R);
        w0 = now_w(); c0 = now_c();
        for (int i = 0; i < IT; i++) jtq2k_v8_panel8_dpwssd(P8, x0, x1, x2, x3, bs16, xd8, R, C, y_v8);
        double wb = (now_w() - w0) / IT, cb = (now_c() - c0) / IT;
        printf("  v8-B P8+dpw8    : %6.3f ms | %6.3f ms CPU | %8.1f Mw/s | %5.1f GB/s | %.2fx w | %.2fx c | Par=%.1f\n",
               wb*1e3, cb*1e3, mw/wb, ((double)R*nb2*84.0/1e9)/wb, wv7/wb, cv7/cb, pd);

        jtq2k_v8_panel8_zmm2(P8, x0, x1, x2, x3, bs16, xd8, R, C, y_v8);
        pd = pardb(y_v7, y_v8, R);
        w0 = now_w(); c0 = now_c();
        for (int i = 0; i < IT; i++) jtq2k_v8_panel8_zmm2(P8, x0, x1, x2, x3, bs16, xd8, R, C, y_v8);
        double wc = (now_w() - w0) / IT, cc = (now_c() - c0) / IT;
        printf("  v8-C P8+ZMM2    : %6.3f ms | %6.3f ms CPU | %8.1f Mw/s | %5.1f GB/s | %.2fx w | %.2fx c | Par=%.1f\n",
               wc*1e3, cc*1e3, mw/wc, ((double)R*nb2*84.0/1e9)/wc, wv7/wc, cv7/cc, pd);

        jtq2k_v8_panel16_zmm2(P16, x0, x1, x2, x3, bs16, xd8, R, C, y_v8);
        pd = pardb(y_v7, y_v8, R);
        w0 = now_w(); c0 = now_c();
        for (int i = 0; i < IT; i++) jtq2k_v8_panel16_zmm2(P16, x0, x1, x2, x3, bs16, xd8, R, C, y_v8);
        double wd = (now_w() - w0) / IT, cd = (now_c() - c0) / IT;
        printf("  v8-D P16+ZMM2   : %6.3f ms | %6.3f ms CPU | %8.1f Mw/s | %5.1f GB/s | %.2fx w | %.2fx c | Par=%.1f\n",
               wd*1e3, cd*1e3, mw/wd, ((double)R*nb2*84.0/1e9)/wd, wv7/wd, cv7/cd, pd);

        double mcv7, mcp8, mcp16;
        double mwv7 = run_mt4((MTJob){B, qx, NULL, NULL, NULL, NULL, NULL, 0, 0, C, y_v7, 0, IT}, R, &mcv7);
        double mwp8 = run_mt4((MTJob){P8, x0, x1, x2, x3, bs16, xd8, 0, 0, C, y_v8, 1, IT}, R, &mcp8);
        double mwp16 = run_mt4((MTJob){P16, x0, x1, x2, x3, bs16, xd8, 0, 0, C, y_v8, 2, IT}, R, &mcp16);
        printf("  4T v7 vs v8-C   : v7 %.3f ms (%.1f Bw/s) -> v8-C %.3f ms (%.1f Bw/s, %.2fx w / %.2fx c)\n",
               mwv7*1e3, mw/mwv7/1e3, mwp8*1e3, mw/mwp8/1e3, mwv7/mwp8, mcv7/mcp8);
        printf("  4T v7 vs v8-D   : v7 %.3f ms (%.1f Bw/s) -> v8-D %.3f ms (%.1f Bw/s, %.2fx w / %.2fx c)\n",
               mwv7*1e3, mw/mwv7/1e3, mwp16*1e3, mw/mwp16/1e3, mwv7/mwp16, mcv7/mcp16);
        free(B); free(P8); free(P16);
    }

    /* [3] JTQ4K: v7 vs v8 */
    {
        JTQ4KBlock *B = (JTQ4KBlock *)xa(64, (size_t)R * ng * sizeof(JTQ4KBlock));
        JTQ4KPanel8 *P8 = (JTQ4KPanel8 *)xa(64, (size_t)(R / 8u) * (ng / 8u) * sizeof(JTQ4KPanel8));
        for (uint32_t r = 0; r < R; r++) jtq4k_encode_row(W + (size_t)r * C, B + (size_t)r * ng, C, 1);
        convert_4k_to_panel8(B, P8, R, ng);

        printf("\n[2] JTQ4K (exact 4.500 bpw, %.2f MB) — STRICTLY vs v7:\n", (double)R * ng * 18.0 / 1e6);
        jtq4k_matvec_v7(B, qx, R, C, y_v7);
        double w0 = now_w(), c0 = now_c();
        for (int i = 0; i < IT; i++) jtq4k_matvec_v7(B, qx, R, C, y_v7);
        double wv7 = (now_w() - w0) / IT, cv7 = (now_c() - c0) / IT;
        printf("  v7 (BASE)       : %6.3f ms | %6.3f ms CPU | %8.1f Mw/s | %5.1f GB/s | base\n",
               wv7*1e3, cv7*1e3, mw/wv7, ((double)R*ng*18.0/1e9)/wv7);

        jtq4k_v8_panel8(P8, xl, xh, bs32, xd8, R, C, y_v8);
        double pd = pardb(y_v7, y_v8, R);
        w0 = now_w(); c0 = now_c();
        for (int i = 0; i < IT; i++) jtq4k_v8_panel8(P8, xl, xh, bs32, xd8, R, C, y_v8);
        double wa = (now_w() - w0) / IT, ca = (now_c() - c0) / IT;
        printf("  v8-A Panel8     : %6.3f ms | %6.3f ms CPU | %8.1f Mw/s | %5.1f GB/s | %.2fx w | %.2fx c | Par=%.1f\n",
               wa*1e3, ca*1e3, mw/wa, ((double)R*ng*18.0/1e9)/wa, wv7/wa, cv7/ca, pd);

        jtq4k_v8_panel8_fastred(P8, xl, xh, bs32, xd8, R, C, y_v8);
        pd = pardb(y_v7, y_v8, R);
        w0 = now_w(); c0 = now_c();
        for (int i = 0; i < IT; i++) jtq4k_v8_panel8_fastred(P8, xl, xh, bs32, xd8, R, C, y_v8);
        double wb = (now_w() - w0) / IT, cb = (now_c() - c0) / IT;
        printf("  v8-B P8+FastRed : %6.3f ms | %6.3f ms CPU | %8.1f Mw/s | %5.1f GB/s | %.2fx w | %.2fx c | Par=%.1f\n",
               wb*1e3, cb*1e3, mw/wb, ((double)R*ng*18.0/1e9)/wb, wv7/wb, cv7/cb, pd);

        double mcv7, mcp8;
        double mwv7 = run_mt4((MTJob){B, qx, NULL, NULL, NULL, NULL, NULL, 0, 0, C, y_v7, 3, IT}, R, &mcv7);
        double mwp8 = run_mt4((MTJob){P8, xl, xh, bs32, xd8, NULL, NULL, 0, 0, C, y_v8, 4, IT}, R, &mcp8);
        printf("  4T v7 vs v8-B   : v7 %.3f ms (%.1f Bw/s) -> v8-B %.3f ms (%.1f Bw/s, %.2fx w / %.2fx c)\n",
               mwv7*1e3, mw/mwv7/1e3, mwp8*1e3, mw/mwp8/1e3, mwv7/mwp8, mcv7/mcp8);
        free(B); free(P8);
    }

    /* [4] JTQ8K: v7 vs v8 */
    {
        JTQ8KBlock *B = (JTQ8KBlock *)xa(64, (size_t)R * ng * sizeof(JTQ8KBlock));
        JTQ8KPanel8 *P8 = (JTQ8KPanel8 *)xa(64, (size_t)(R / 8u) * (ng / 8u) * sizeof(JTQ8KPanel8));
        for (uint32_t r = 0; r < R; r++) jtq8k_encode_row(W + (size_t)r * C, B + (size_t)r * ng, C, 1);
        convert_8k_to_panel8(B, P8, R, ng);

        printf("\n[3] JTQ8K (exact 8.500 bpw, %.2f MB) — STRICTLY vs v7:\n", (double)R * ng * 34.0 / 1e6);
        jtq8k_matvec_v7(B, qx, R, C, y_v7);
        double w0 = now_w(), c0 = now_c();
        for (int i = 0; i < IT; i++) jtq8k_matvec_v7(B, qx, R, C, y_v7);
        double wv7 = (now_w() - w0) / IT, cv7 = (now_c() - c0) / IT;
        printf("  v7 (BASE)       : %6.3f ms | %6.3f ms CPU | %8.1f Mw/s | %5.1f GB/s | base\n",
               wv7*1e3, cv7*1e3, mw/wv7, ((double)R*ng*34.0/1e9)/wv7);

        jtq8k_v8_panel8(P8, xf, bs32, xd8, R, C, y_v8);
        double pd = pardb(y_v7, y_v8, R);
        w0 = now_w(); c0 = now_c();
        for (int i = 0; i < IT; i++) jtq8k_v8_panel8(P8, xf, bs32, xd8, R, C, y_v8);
        double wa = (now_w() - w0) / IT, ca = (now_c() - c0) / IT;
        printf("  v8-A P8(no-XOR) : %6.3f ms | %6.3f ms CPU | %8.1f Mw/s | %5.1f GB/s | %.2fx w | %.2fx c | Par=%.1f\n",
               wa*1e3, ca*1e3, mw/wa, ((double)R*ng*34.0/1e9)/wa, wv7/wa, cv7/ca, pd);

        jtq8k_v8_panel8_fast(P8, xf, bs32, xd8, R, C, y_v8);
        pd = pardb(y_v7, y_v8, R);
        w0 = now_w(); c0 = now_c();
        for (int i = 0; i < IT; i++) jtq8k_v8_panel8_fast(P8, xf, bs32, xd8, R, C, y_v8);
        double wb = (now_w() - w0) / IT, cb = (now_c() - c0) / IT;
        printf("  v8-B P8-Fast    : %6.3f ms | %6.3f ms CPU | %8.1f Mw/s | %5.1f GB/s | %.2fx w | %.2fx c | Par=%.1f\n",
               wb*1e3, cb*1e3, mw/wb, ((double)R*ng*34.0/1e9)/wb, wv7/wb, cv7/cb, pd);

        double mcv7, mcp8;
        double mwv7 = run_mt4((MTJob){B, qx, NULL, NULL, NULL, NULL, NULL, 0, 0, C, y_v7, 5, IT}, R, &mcv7);
        double mwp8 = run_mt4((MTJob){P8, xf, bs32, xd8, NULL, NULL, NULL, 0, 0, C, y_v8, 6, IT}, R, &mcp8);
        printf("  4T v7 vs v8-B   : v7 %.3f ms (%.1f Bw/s) -> v8-B %.3f ms (%.1f Bw/s, %.2fx w / %.2fx c)\n",
               mwv7*1e3, mw/mwv7/1e3, mwp8*1e3, mw/mwp8/1e3, mwv7/mwp8, mcv7/mcp8);
        free(B); free(P8);
    }

    free(W); free(x); free(y_v7); free(y_v8); free(qx);
    free(x0); free(x1); free(x2); free(x3); free(bs16); free(xd16); free(xd8);
    free(xl); free(xh); free(xf); free(bs32);
    return 0;
}
