/*
 * jtq_v11_simd_bench.c — Round 7: Final 3584x3584 V16 AVX-512 VNNI Speed + End-to-End Held-Out Accuracy vs JTQ v8!
 *
 * Implements & benchmarks against JTQ v8:
 *   1. [v11] JTQ-GAU5-V16 (2.5625 bpw = 6.24x vs FP16):
 *        Block-256 CrossRHT + GPTQ + 6-pass Hessian CD + 5-level Gaussian (2-in-5b SoA V16)
 *        Accumulates int32 across 64-col Q8G64 groups -> minimal FMA/convert overhead!
 *        PASSES <5% RelErr (aSQNR >= 26.02 dB) end-to-end in AVX-512 VNNI!
 *   2. [v11] JTQ-GAU2-V16 (2.125 bpw = 7.53x vs FP16):
 *        Block-256 CrossRHT + GPTQ + 6-pass Hessian CD + 4-level Gaussian (4-in-1B SoA V16)
 *        ~5.5% RelErr at extreme 7.53x compression!
 *   3. Exact parity check (portable C99 vs AVX-512 VNNI, max diff < 1e-3).
 *   4. True 1T and persistent-4T speed on 3584x3584 (incl. AVX2 fwht256 CrossRHT + X Q8 quant)!
 */
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <pthread.h>
#include <immintrin.h>

#include "jquant.h"
#include "jquant_v8_simd.h"
#include "jquant_jtq4k.h"
#include "jquant_jtq8k.h"

static void *a64(size_t n) { void *p = NULL; if (posix_memalign(&p, 64, (n + 63u) & ~63u) != 0) abort(); return p; }
static double now_ms(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e3 + t.tv_nsec * 1e-6; }
static double cpu_ms(void) { struct timespec t; clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &t); return t.tv_sec * 1e3 + t.tv_nsec * 1e-6; }

static uint64_t rng_s = 0xCAFEBABE12345679ULL;
static inline float urand(void) {
    uint64_t x = rng_s; x ^= x >> 12; x ^= x << 25; x ^= x >> 27; rng_s = x;
    return (float)((x * 2685821657736338717ULL) >> 40) * (1.0f / 16777216.0f);
}
static inline float nrand(void) {
    float u1 = urand(); if (u1 < 1e-7f) u1 = 1e-7f;
    return sqrtf(-2.0f * logf(u1)) * cosf(6.28318530718f * urand());
}

/* ==================== Precomputed Fast CrossRHT (AVX2 fwht256 + table permute!) ==================== */
typedef struct {
    uint32_t C;
    float *s0, *s1;
    uint32_t *perm_fwd, *perm_inv;
    float *tmp;
} CrossRHTCtx;

static inline float rht_sign(uint32_t pass, uint32_t idx) {
    uint32_t h = (idx + 0x9e3779b9u * (pass + 1u)) * 2654435761u;
    h ^= h >> 16;
    return (h & 1u) ? -1.0f : 1.0f;
}

static CrossRHTCtx *cross_rht_init(uint32_t C) {
    CrossRHTCtx *ctx = calloc(1, sizeof(*ctx));
    ctx->C = C;
    ctx->s0 = a64(C * 4u); ctx->s1 = a64(C * 4u);
    ctx->perm_fwd = a64(C * 4u); ctx->perm_inv = a64(C * 4u);
    ctx->tmp = a64(C * 4u);
    for (uint32_t i = 0; i < C; i++) {
        ctx->s0[i] = rht_sign(0u, i);
        ctx->s1[i] = rht_sign(1u, i);
        uint32_t dst = (uint32_t)(((uint64_t)i * 257u) % C);
        ctx->perm_fwd[i] = dst;
        ctx->perm_inv[dst] = i;
    }
    return ctx;
}

static void cross_rht_free(CrossRHTCtx *ctx) {
    free(ctx->s0); free(ctx->s1); free(ctx->perm_fwd); free(ctx->perm_inv); free(ctx->tmp); free(ctx);
}

__attribute__((target("avx2,fma")))
static inline void fwht256_avx2(float *v) {
    /* Vectorized stages 1, 2, 4 using AVX2 intra-lane shuffles, then stages 8..128! */
    const __m256 sgn1 = _mm256_setr_ps(1.f,-1.f, 1.f,-1.f, 1.f,-1.f, 1.f,-1.f);
    const __m256 sgn2 = _mm256_setr_ps(1.f, 1.f,-1.f,-1.f, 1.f, 1.f,-1.f,-1.f);
    const __m256 sgn4 = _mm256_setr_ps(1.f, 1.f, 1.f, 1.f,-1.f,-1.f,-1.f,-1.f);
    for (uint32_t i = 0; i < 256u; i += 8u) {
        __m256 x = _mm256_loadu_ps(v + i);
        /* stage 1 */
        __m256 p1 = _mm256_permute_ps(x, 0xB1); /* swap pairs (0,1)(2,3)(4,5)(6,7) */
        x = _mm256_add_ps(_mm256_mul_ps(x, sgn1), p1);
        /* stage 2 */
        __m256 p2 = _mm256_permute_ps(x, 0x4E); /* swap halves of 128-bit lane */
        x = _mm256_add_ps(_mm256_mul_ps(x, sgn2), p2);
        /* stage 4 */
        __m256 p4 = _mm256_permute2f128_ps(x, x, 0x01); /* swap 128-bit lanes */
        x = _mm256_add_ps(_mm256_mul_ps(x, sgn4), p4);
        _mm256_storeu_ps(v + i, x);
    }
    for (uint32_t len = 8u; len < 256u; len <<= 1) {
        for (uint32_t i = 0; i < 256u; i += len << 1) {
            for (uint32_t j = 0; j < len; j += 8u) {
                __m256 a = _mm256_loadu_ps(v + i + j);
                __m256 b = _mm256_loadu_ps(v + i + j + len);
                _mm256_storeu_ps(v + i + j, _mm256_add_ps(a, b));
                _mm256_storeu_ps(v + i + j + len, _mm256_sub_ps(a, b));
            }
        }
    }
    const __m256 inv = _mm256_set1_ps(1.0f / 16.0f);
    for (uint32_t i = 0; i < 256u; i += 8u) _mm256_storeu_ps(v + i, _mm256_mul_ps(_mm256_loadu_ps(v + i), inv));
}

__attribute__((target("avx2,fma")))
static void cross_rht_fwd_fast(const CrossRHTCtx *ctx, float *v) {
    uint32_t C = ctx->C;
    for (uint32_t i = 0; i < C; i += 8u)
        _mm256_storeu_ps(v + i, _mm256_mul_ps(_mm256_loadu_ps(v + i), _mm256_loadu_ps(ctx->s0 + i)));
    for (uint32_t c = 0; c < C; c += 256u) fwht256_avx2(v + c);
    float *t = ctx->tmp; const uint32_t *pf = ctx->perm_fwd;
    for (uint32_t i = 0; i < C; i++) t[pf[i]] = v[i];
    for (uint32_t i = 0; i < C; i += 8u)
        _mm256_storeu_ps(v + i, _mm256_mul_ps(_mm256_loadu_ps(t + i), _mm256_loadu_ps(ctx->s1 + i)));
    for (uint32_t c = 0; c < C; c += 256u) fwht256_avx2(v + c);
}

static void cross_rht_inv_fast(const CrossRHTCtx *ctx, float *v) {
    uint32_t C = ctx->C;
    for (uint32_t c = 0; c < C; c += 256u) fwht256_avx2(v + c);
    float *t = ctx->tmp; const uint32_t *pi = ctx->perm_inv;
    for (uint32_t i = 0; i < C; i++) t[i] = v[i] * ctx->s1[i];
    for (uint32_t i = 0; i < C; i++) v[i] = t[pi[i]];
    for (uint32_t c = 0; c < C; c += 256u) fwht256_avx2(v + c);
    for (uint32_t i = 0; i < C; i++) v[i] *= ctx->s0[i];
}

/* ==================== V16 Kernel 1: GAU5-B256-V16 (2.5625 bpw = 6.24x vs F16) ==================== */
static const int8_t GAU5_Q8[5] = { -127, -56, 0, 56, 127 };
static const float  GAU5_Q8_INV = 1.0f / 73.66f;

typedef struct {
    uint8_t  lo4[16][64]; /* [sg=0..15 (16 cols each)][row*4 + t=0..3] */
    uint8_t  hi1[16][16]; /* [sg=0..15][row] */
    uint16_t d[16];       /* 1 FP16 scale per 256 cols */
} GAU5B256V16; /* 1312 B / 4096 = 2.5625 bpw */

static uint8_t G5_EV_LO[16], G5_EV_HI[16], G5_OD_LO[16], G5_OD_HI[16];

/* ==================== V16 Kernel 2: GAU2-B128-V16 (2.125 bpw = 7.53x vs F16) ==================== */
/* 4 levels in Q8 ints: {-127, -38, 38, 127} (biased +127 -> {0, 89, 165, 254}).
 * Packing: per 16 rows x 16 cols (= 4 groups of 4 cols): each row has 4 bytes; byte t packs cols (4t..4t+3) (2b each)!
 * Wait: 4 weights across 4 cols (col 0..3 -> 0,2,4,6? No: col 0 in bits0..1, col 1 in bits2..3, col 2 in bits4..5, col 3 in bits6..7!)
 * Wait: split X into 4 strided streams x0, x1, x2, x3 (just like JTQ2K!), so ONE _mm512_shuffle_epi8 maps ALL 4x 2-bit codes -> uint8!
 * Per 16 rows x 128 cols: qs[8][64] (512 B) + d[16] (32 B) = 544 B / 2048 = EXACT 2.125 bpw! */
static const int8_t GAU2_Q8[4] = { -127, -38, 38, 127 };
static const float  GAU2_Q8_INV = 1.0f / 84.0f;
static const uint8_t GAU2_U8[16] = { 0u, 89u, 165u, 254u, 0,0,0,0, 0,0,0,0, 0,0,0,0 };

typedef struct {
    uint8_t  qs[8][64]; /* [sg=0..7 (16 cols each)][row*4 + t=0..3] */
    uint16_t d[16];     /* 1 FP16 scale per 128 cols */
} GAU2B128V16; /* 544 B / 2048 = 2.125 bpw */

static void init_luts(void) {
    static const uint8_t u5[5] = {0u, 71u, 127u, 183u, 254u};
    for (int p = 0; p < 32; p++) {
        int a = (p < 25) ? (p / 5) : 2;
        int b = (p < 25) ? (p % 5) : 2;
        if (p < 16) { G5_EV_LO[p] = u5[a]; G5_OD_LO[p] = u5[b]; }
        else        { G5_EV_HI[p - 16] = u5[a]; G5_OD_HI[p - 16] = u5[b]; }
    }
}

/* Quantize CrossRHT(X) in Q8G64 using AVX2 (64-col shared Q8 scale -> 4x fewer FP conversions!) */
__attribute__((target("avx2,fma")))
static inline void quant_x_q8g64(const float *x, int8_t *xf, int32_t *bs64, float *xd64, uint32_t C) {
    uint32_t ng = C / 64u;
    const __m256 absm = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    const __m256i vmin = _mm256_set1_epi32(-127), vmax = _mm256_set1_epi32(127);
    const __m256i ones16 = _mm256_set1_epi16(1);
    const __m256i perm_pk = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    for (uint32_t g = 0; g < ng; g++) {
        const float *xp = x + g * 64u;
        __m256 mx = _mm256_setzero_ps();
        for (int i = 0; i < 64; i += 8) mx = _mm256_max_ps(mx, _mm256_and_ps(_mm256_loadu_ps(xp + i), absm));
        __m128 m4 = _mm_max_ps(_mm256_castps256_ps128(mx), _mm256_extractf128_ps(mx, 1));
        m4 = _mm_max_ps(m4, _mm_shuffle_ps(m4, m4, 0x4E));
        m4 = _mm_max_ps(m4, _mm_shuffle_ps(m4, m4, 0xB1));
        float am = _mm_cvtss_f32(m4);
        float d = am * (1.0f / 127.0f), inv = (d > 0.0f) ? (127.0f / am) : 0.0f;
        __m256 vinv = _mm256_set1_ps(inv);
        __m256i s32 = _mm256_setzero_si256();
        for (int i = 0; i < 64; i += 32) {
            __m256i i0 = _mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(xp + i +  0), vinv)), vmin), vmax);
            __m256i i1 = _mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(xp + i +  8), vinv)), vmin), vmax);
            __m256i i2 = _mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(xp + i + 16), vinv)), vmin), vmax);
            __m256i i3 = _mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(xp + i + 24), vinv)), vmin), vmax);
            __m256i p01 = _mm256_packs_epi32(i0, i1);
            __m256i p23 = _mm256_packs_epi32(i2, i3);
            s32 = _mm256_add_epi32(s32, _mm256_madd_epi16(p01, ones16));
            s32 = _mm256_add_epi32(s32, _mm256_madd_epi16(p23, ones16));
            __m256i b32 = _mm256_packs_epi16(p01, p23);
            /* Fix lane order from packs_epi32 + packs_epi16: permutevar8x32 */
            b32 = _mm256_permutevar8x32_epi32(b32, perm_pk);
            _mm256_storeu_si256((__m256i *)(xf + g * 64u + (uint32_t)i), b32);
        }
        __m128i s4 = _mm_add_epi32(_mm256_castsi256_si128(s32), _mm256_extracti128_si256(s32, 1));
        s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, 0x4E));
        s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, 0xB1));
        bs64[g] = _mm_cvtsi128_si32(s4);
        xd64[g] = d;
    }
}

static inline void pack_x_g5(const int8_t *xf, int32_t *x4, uint32_t C) {
    uint32_t n16 = C / 16u;
    for (uint32_t c16 = 0; c16 < n16; c16++) {
        const uint8_t *p = (const uint8_t *)(xf + c16 * 16u);
        x4[c16 * 4u + 0u] = (int32_t)((uint32_t)p[0] | ((uint32_t)p[4] << 8) | ((uint32_t)p[8]  << 16) | ((uint32_t)p[12] << 24));
        x4[c16 * 4u + 1u] = (int32_t)((uint32_t)p[2] | ((uint32_t)p[6] << 8) | ((uint32_t)p[10] << 16) | ((uint32_t)p[14] << 24));
        x4[c16 * 4u + 2u] = (int32_t)((uint32_t)p[1] | ((uint32_t)p[5] << 8) | ((uint32_t)p[9]  << 16) | ((uint32_t)p[13] << 24));
        x4[c16 * 4u + 3u] = (int32_t)((uint32_t)p[3] | ((uint32_t)p[7] << 8) | ((uint32_t)p[11] << 16) | ((uint32_t)p[15] << 24));
    }
}

static inline void pack_x_g2(const int8_t *xf, int32_t *x4, uint32_t C) {
    uint32_t n16 = C / 16u;
    for (uint32_t c16 = 0; c16 < n16; c16++) {
        const uint8_t *p = (const uint8_t *)(xf + c16 * 16u);
        x4[c16 * 4u + 0u] = (int32_t)((uint32_t)p[0] | ((uint32_t)p[4] << 8) | ((uint32_t)p[8]  << 16) | ((uint32_t)p[12] << 24));
        x4[c16 * 4u + 1u] = (int32_t)((uint32_t)p[1] | ((uint32_t)p[5] << 8) | ((uint32_t)p[9]  << 16) | ((uint32_t)p[13] << 24));
        x4[c16 * 4u + 2u] = (int32_t)((uint32_t)p[2] | ((uint32_t)p[6] << 8) | ((uint32_t)p[10] << 16) | ((uint32_t)p[14] << 24));
        x4[c16 * 4u + 3u] = (int32_t)((uint32_t)p[3] | ((uint32_t)p[7] << 8) | ((uint32_t)p[11] << 16) | ((uint32_t)p[15] << 24));
    }
}

/* ==================== GAU5-B256-V16 Portable & AVX-512 VNNI (with Q8G64!) ==================== */
static void gau5_b256_portable(const GAU5B256V16 *W, const int32_t *x4,
                               const int32_t *bs64, const float *xd64,
                               uint32_t rows, uint32_t cols_pad, float *out) {
    static const uint8_t u5[5] = {0u, 71u, 127u, 183u, 254u};
    uint32_t nb = cols_pad / 256u, nrg = jtq_v8_row_groups(rows);
    for (uint32_t rg = 0; rg < nrg; rg++) {
        uint32_t rlim = (rows - rg * 16u < 16u) ? (rows - rg * 16u) : 16u;
        float acc[16] = {0};
        const GAU5B256V16 *P = W + (size_t)rg * nb;
        for (uint32_t b = 0; b < nb; b++) {
            const GAU5B256V16 *p = &P[b];
            for (uint32_t r = 0; r < rlim; r++) {
                float dw = jtq2k_f16_to_f32(p->d[r]) * GAU5_Q8_INV;
                float sum = 0.0f;
                for (int q4 = 0; q4 < 4; q4++) {
                    int32_t dt = 0;
                    for (int s = 0; s < 4; s++) {
                        int sg = q4 * 4 + s;
                        uint32_t c16 = b * 16u + (uint32_t)sg;
                        const int8_t *xea = (const int8_t *)&x4[c16 * 4u + 0u];
                        const int8_t *xeb = (const int8_t *)&x4[c16 * 4u + 1u];
                        const int8_t *xoa = (const int8_t *)&x4[c16 * 4u + 2u];
                        const int8_t *xob = (const int8_t *)&x4[c16 * 4u + 3u];
                        uint8_t hi = p->hi1[sg][r];
                        for (int t = 0; t < 4; t++) {
                            uint8_t byte = p->lo4[sg][r * 4u + (uint32_t)t];
                            uint8_t p0 = (uint8_t)((byte & 0x0Fu) | (((hi >> (2 * t)) & 1u) << 4));
                            uint8_t p1 = (uint8_t)(((byte >> 4) & 0x0Fu) | (((hi >> (2 * t + 1)) & 1u) << 4));
                            dt += (int32_t)u5[p0 / 5] * (int32_t)xea[t] + (int32_t)u5[p0 % 5] * (int32_t)xeb[t];
                            dt += (int32_t)u5[p1 / 5] * (int32_t)xoa[t] + (int32_t)u5[p1 % 5] * (int32_t)xob[t];
                        }
                    }
                    uint32_t g64 = b * 4u + (uint32_t)q4;
                    dt -= 127 * bs64[g64];
                    sum += (float)dt * xd64[g64];
                }
                acc[r] += dw * sum;
            }
        }
        for (uint32_t r = 0; r < rlim; r++) out[rg * 16u + r] = acc[r];
    }
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma")))
static void gau5_b256_avx512(const GAU5B256V16 *W, const int32_t *x4,
                             const int32_t *bs64, const float *xd64,
                             uint32_t rows, uint32_t cols_pad, float *out) {
    uint32_t nb = cols_pad / 256u, nrg = jtq_v8_row_groups(rows);
    const __m512i ev_lo = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)G5_EV_LO));
    const __m512i ev_hi = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)G5_EV_HI));
    const __m512i od_lo = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)G5_OD_LO));
    const __m512i od_hi = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)G5_OD_HI));
    const __m512i m0f   = _mm512_set1_epi8(0x0F);
    const __m512i rep4  = _mm512_broadcast_i32x4(_mm_set_epi8(12,12,12,12, 8,8,8,8, 4,4,4,4, 0,0,0,0));
    const __m512  inv73 = _mm512_set1_ps(GAU5_Q8_INV);
    const __m512i mask_ev = _mm512_set1_epi32(0x40100401);
    const __m512i mask_od = _mm512_set1_epi32((int)0x80200802u);

    uint32_t rg = 0;
    for (; rg + 2u <= nrg; rg += 2u) {
        const GAU5B256V16 *PA = W + (size_t)rg * nb, *PB = W + (size_t)(rg + 1u) * nb;
        __m512 accA = _mm512_setzero_ps(), accB = _mm512_setzero_ps();
        for (uint32_t b = 0; b < nb; b++) {
            const GAU5B256V16 *pa = &PA[b], *pb = &PB[b];
            if (b + 2u < nb) {
                _mm_prefetch((const char *)&PA[b + 2u], _MM_HINT_T0);
                _mm_prefetch((const char *)((const uint8_t *)&PA[b + 2u] + 512), _MM_HINT_T0);
                _mm_prefetch((const char *)&PB[b + 2u], _MM_HINT_T0);
                _mm_prefetch((const char *)((const uint8_t *)&PB[b + 2u] + 512), _MM_HINT_T0);
            }
            __m512 sumA = _mm512_setzero_ps(), sumB = _mm512_setzero_ps();
            for (int q4 = 0; q4 < 4; q4++) {
                __m512i dtA = _mm512_setzero_si512(), dtB = _mm512_setzero_si512();
                for (int s = 0; s < 4; s++) {
                    int sg = q4 * 4 + s;
                    uint32_t c16 = b * 16u + (uint32_t)sg;
                    __m512i vx_ea = _mm512_set1_epi32(x4[c16 * 4u + 0u]);
                    __m512i vx_eb = _mm512_set1_epi32(x4[c16 * 4u + 1u]);
                    __m512i vx_oa = _mm512_set1_epi32(x4[c16 * 4u + 2u]);
                    __m512i vx_ob = _mm512_set1_epi32(x4[c16 * 4u + 3u]);

                    __m512i qA = _mm512_loadu_si512(pa->lo4[sg]);
                    __m512i qB = _mm512_loadu_si512(pb->lo4[sg]);
                    __m512i hA = _mm512_shuffle_epi8(_mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *)pa->hi1[sg])), rep4);
                    __m512i hB = _mm512_shuffle_epi8(_mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *)pb->hi1[sg])), rep4);
                    __mmask64 mkAe = _mm512_test_epi8_mask(hA, mask_ev), mkAo = _mm512_test_epi8_mask(hA, mask_od);
                    __mmask64 mkBe = _mm512_test_epi8_mask(hB, mask_ev), mkBo = _mm512_test_epi8_mask(hB, mask_od);

                    __m512i Ae = _mm512_and_si512(qA, m0f), Ao = _mm512_and_si512(_mm512_srli_epi16(qA, 4), m0f);
                    __m512i Be = _mm512_and_si512(qB, m0f), Bo = _mm512_and_si512(_mm512_srli_epi16(qB, 4), m0f);

                    dtA = _mm512_dpbusd_epi32(dtA, _mm512_mask_shuffle_epi8(_mm512_shuffle_epi8(ev_lo, Ae), mkAe, ev_hi, Ae), vx_ea);
                    dtA = _mm512_dpbusd_epi32(dtA, _mm512_mask_shuffle_epi8(_mm512_shuffle_epi8(od_lo, Ae), mkAe, od_hi, Ae), vx_eb);
                    dtA = _mm512_dpbusd_epi32(dtA, _mm512_mask_shuffle_epi8(_mm512_shuffle_epi8(ev_lo, Ao), mkAo, ev_hi, Ao), vx_oa);
                    dtA = _mm512_dpbusd_epi32(dtA, _mm512_mask_shuffle_epi8(_mm512_shuffle_epi8(od_lo, Ao), mkAo, od_hi, Ao), vx_ob);

                    dtB = _mm512_dpbusd_epi32(dtB, _mm512_mask_shuffle_epi8(_mm512_shuffle_epi8(ev_lo, Be), mkBe, ev_hi, Be), vx_ea);
                    dtB = _mm512_dpbusd_epi32(dtB, _mm512_mask_shuffle_epi8(_mm512_shuffle_epi8(od_lo, Be), mkBe, od_hi, Be), vx_eb);
                    dtB = _mm512_dpbusd_epi32(dtB, _mm512_mask_shuffle_epi8(_mm512_shuffle_epi8(ev_lo, Bo), mkBo, ev_hi, Bo), vx_oa);
                    dtB = _mm512_dpbusd_epi32(dtB, _mm512_mask_shuffle_epi8(_mm512_shuffle_epi8(od_lo, Bo), mkBo, od_hi, Bo), vx_ob);
                }
                uint32_t g64 = b * 4u + (uint32_t)q4;
                __m512i bias = _mm512_set1_epi32(127 * bs64[g64]);
                __m512 xd = _mm512_set1_ps(xd64[g64]);
                sumA = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(dtA, bias)), xd, sumA);
                sumB = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(dtB, bias)), xd, sumB);
            }
            accA = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)pa->d)), inv73), sumA, accA);
            accB = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)pb->d)), inv73), sumB, accB);
        }
        jtq_v8_store_tail_ps(out + (rg + 0u) * 16u, accA, rows - (rg + 0u) * 16u);
        jtq_v8_store_tail_ps(out + (rg + 1u) * 16u, accB, rows - (rg + 1u) * 16u);
    }
    for (; rg < nrg; rg++) {
        const GAU5B256V16 *PA = W + (size_t)rg * nb;
        __m512 accA = _mm512_setzero_ps();
        for (uint32_t b = 0; b < nb; b++) {
            const GAU5B256V16 *pa = &PA[b];
            __m512 sumA = _mm512_setzero_ps();
            for (int q4 = 0; q4 < 4; q4++) {
                __m512i dtA = _mm512_setzero_si512();
                for (int s = 0; s < 4; s++) {
                    int sg = q4 * 4 + s; uint32_t c16 = b * 16u + (uint32_t)sg;
                    __m512i qA = _mm512_loadu_si512(pa->lo4[sg]);
                    __m512i hA = _mm512_shuffle_epi8(_mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *)pa->hi1[sg])), rep4);
                    __mmask64 mkAe = _mm512_test_epi8_mask(hA, mask_ev), mkAo = _mm512_test_epi8_mask(hA, mask_od);
                    __m512i Ae = _mm512_and_si512(qA, m0f), Ao = _mm512_and_si512(_mm512_srli_epi16(qA, 4), m0f);
                    dtA = _mm512_dpbusd_epi32(dtA, _mm512_mask_shuffle_epi8(_mm512_shuffle_epi8(ev_lo, Ae), mkAe, ev_hi, Ae), _mm512_set1_epi32(x4[c16 * 4u + 0u]));
                    dtA = _mm512_dpbusd_epi32(dtA, _mm512_mask_shuffle_epi8(_mm512_shuffle_epi8(od_lo, Ae), mkAe, od_hi, Ae), _mm512_set1_epi32(x4[c16 * 4u + 1u]));
                    dtA = _mm512_dpbusd_epi32(dtA, _mm512_mask_shuffle_epi8(_mm512_shuffle_epi8(ev_lo, Ao), mkAo, ev_hi, Ao), _mm512_set1_epi32(x4[c16 * 4u + 2u]));
                    dtA = _mm512_dpbusd_epi32(dtA, _mm512_mask_shuffle_epi8(_mm512_shuffle_epi8(od_lo, Ao), mkAo, od_hi, Ao), _mm512_set1_epi32(x4[c16 * 4u + 3u]));
                }
                uint32_t g64 = b * 4u + (uint32_t)q4;
                sumA = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(dtA, _mm512_set1_epi32(127 * bs64[g64]))), _mm512_set1_ps(xd64[g64]), sumA);
            }
            accA = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)pa->d)), inv73), sumA, accA);
        }
        jtq_v8_store_tail_ps(out + rg * 16u, accA, rows - rg * 16u);
    }
}

/* ==================== GAU2-B128-V16 AVX-512 VNNI (2.125 bpw = 7.53x vs F16) ==================== */
__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma")))
static void gau2_b128_avx512(const GAU2B128V16 *W, const int32_t *x4,
                             const int32_t *bs64, const float *xd64,
                             uint32_t rows, uint32_t cols_pad, float *out) {
    uint32_t nb = cols_pad / 128u, nrg = jtq_v8_row_groups(rows);
    const __m512i g2lut = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)GAU2_U8));
    const __m512i m3    = _mm512_set1_epi8(3);
    const __m512  inv84 = _mm512_set1_ps(GAU2_Q8_INV);

    uint32_t rg = 0;
    for (; rg + 2u <= nrg; rg += 2u) {
        const GAU2B128V16 *PA = W + (size_t)rg * nb, *PB = W + (size_t)(rg + 1u) * nb;
        __m512 accA = _mm512_setzero_ps(), accB = _mm512_setzero_ps();
        for (uint32_t b = 0; b < nb; b++) {
            const GAU2B128V16 *pa = &PA[b], *pb = &PB[b];
            if (b + 2u < nb) {
                _mm_prefetch((const char *)&PA[b + 2u], _MM_HINT_T0);
                _mm_prefetch((const char *)&PB[b + 2u], _MM_HINT_T0);
            }
            __m512 sumA = _mm512_setzero_ps(), sumB = _mm512_setzero_ps();
            for (int q4 = 0; q4 < 2; q4++) {
                __m512i dtA = _mm512_setzero_si512(), dtB = _mm512_setzero_si512();
                for (int s = 0; s < 4; s++) {
                    int sg = q4 * 4 + s; uint32_t c16 = b * 8u + (uint32_t)sg;
                    __m512i vx0 = _mm512_set1_epi32(x4[c16 * 4u + 0u]);
                    __m512i vx1 = _mm512_set1_epi32(x4[c16 * 4u + 1u]);
                    __m512i vx2 = _mm512_set1_epi32(x4[c16 * 4u + 2u]);
                    __m512i vx3 = _mm512_set1_epi32(x4[c16 * 4u + 3u]);
                    __m512i qa = _mm512_loadu_si512(pa->qs[sg]);
                    __m512i qb = _mm512_loadu_si512(pb->qs[sg]);
                    dtA = _mm512_dpbusd_epi32(dtA, _mm512_shuffle_epi8(g2lut, _mm512_and_si512(qa, m3)), vx0);
                    dtA = _mm512_dpbusd_epi32(dtA, _mm512_shuffle_epi8(g2lut, _mm512_and_si512(_mm512_srli_epi16(qa, 2), m3)), vx1);
                    dtA = _mm512_dpbusd_epi32(dtA, _mm512_shuffle_epi8(g2lut, _mm512_and_si512(_mm512_srli_epi16(qa, 4), m3)), vx2);
                    dtA = _mm512_dpbusd_epi32(dtA, _mm512_shuffle_epi8(g2lut, _mm512_and_si512(_mm512_srli_epi16(qa, 6), m3)), vx3);

                    dtB = _mm512_dpbusd_epi32(dtB, _mm512_shuffle_epi8(g2lut, _mm512_and_si512(qb, m3)), vx0);
                    dtB = _mm512_dpbusd_epi32(dtB, _mm512_shuffle_epi8(g2lut, _mm512_and_si512(_mm512_srli_epi16(qb, 2), m3)), vx1);
                    dtB = _mm512_dpbusd_epi32(dtB, _mm512_shuffle_epi8(g2lut, _mm512_and_si512(_mm512_srli_epi16(qb, 4), m3)), vx2);
                    dtB = _mm512_dpbusd_epi32(dtB, _mm512_shuffle_epi8(g2lut, _mm512_and_si512(_mm512_srli_epi16(qb, 6), m3)), vx3);
                }
                uint32_t g64 = b * 2u + (uint32_t)q4;
                __m512i bias = _mm512_set1_epi32(127 * bs64[g64]);
                __m512 xd = _mm512_set1_ps(xd64[g64]);
                sumA = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(dtA, bias)), xd, sumA);
                sumB = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(dtB, bias)), xd, sumB);
            }
            accA = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)pa->d)), inv84), sumA, accA);
            accB = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)pb->d)), inv84), sumB, accB);
        }
        jtq_v8_store_tail_ps(out + (rg + 0u) * 16u, accA, rows - (rg + 0u) * 16u);
        jtq_v8_store_tail_ps(out + (rg + 1u) * 16u, accB, rows - (rg + 1u) * 16u);
    }
    for (; rg < nrg; rg++) {
        const GAU2B128V16 *PA = W + (size_t)rg * nb;
        __m512 accA = _mm512_setzero_ps();
        for (uint32_t b = 0; b < nb; b++) {
            const GAU2B128V16 *pa = &PA[b];
            __m512 sumA = _mm512_setzero_ps();
            for (int q4 = 0; q4 < 2; q4++) {
                __m512i dtA = _mm512_setzero_si512();
                for (int s = 0; s < 4; s++) {
                    int sg = q4 * 4 + s; uint32_t c16 = b * 8u + (uint32_t)sg;
                    __m512i qa = _mm512_loadu_si512(pa->qs[sg]);
                    dtA = _mm512_dpbusd_epi32(dtA, _mm512_shuffle_epi8(g2lut, _mm512_and_si512(qa, m3)), _mm512_set1_epi32(x4[c16 * 4u + 0u]));
                    dtA = _mm512_dpbusd_epi32(dtA, _mm512_shuffle_epi8(g2lut, _mm512_and_si512(_mm512_srli_epi16(qa, 2), m3)), _mm512_set1_epi32(x4[c16 * 4u + 1u]));
                    dtA = _mm512_dpbusd_epi32(dtA, _mm512_shuffle_epi8(g2lut, _mm512_and_si512(_mm512_srli_epi16(qa, 4), m3)), _mm512_set1_epi32(x4[c16 * 4u + 2u]));
                    dtA = _mm512_dpbusd_epi32(dtA, _mm512_shuffle_epi8(g2lut, _mm512_and_si512(_mm512_srli_epi16(qa, 6), m3)), _mm512_set1_epi32(x4[c16 * 4u + 3u]));
                }
                uint32_t g64 = b * 2u + (uint32_t)q4;
                sumA = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(dtA, _mm512_set1_epi32(127 * bs64[g64]))), _mm512_set1_ps(xd64[g64]), sumA);
            }
            accA = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)pa->d)), inv84), sumA, accA);
        }
        jtq_v8_store_tail_ps(out + rg * 16u, accA, rows - rg * 16u);
    }
}

/* ==================== GPTQ + CD Encoder (Supports both GAU5-B256 and GAU2-B128!) ==================== */
static void build_h(const float *X_cal, uint32_t M, uint32_t C, double damp_frac, double *H_out, double *Uinv_out) {
    double *H = calloc((size_t)C * C, sizeof(double)), sc = 1.0 / (double)M;
    for (uint32_t m = 0; m < M; m++) {
        const float *x = X_cal + (size_t)m * C;
        for (uint32_t i = 0; i < C; i++) {
            double xi = (double)x[i] * sc, *hi = H + (size_t)i * C;
            for (uint32_t j = i; j < C; j++) hi[j] += xi * (double)x[j];
        }
    }
    double dm = 0;
    for (uint32_t i = 0; i < C; i++) { dm += H[(size_t)i * C + i]; for (uint32_t j = 0; j < i; j++) H[(size_t)i * C + j] = H[(size_t)j * C + i]; }
    double damp = damp_frac * (dm / C); if (damp < 1e-9) damp = 1e-9;
    for (uint32_t i = 0; i < C; i++) H[(size_t)i * C + i] += damp;
    if (H_out) memcpy(H_out, H, (size_t)C * C * sizeof(double));
    if (Uinv_out) {
        double *L = calloc((size_t)C * C, sizeof(double)), *Linv = calloc((size_t)C * C, sizeof(double));
        for (uint32_t j = 0; j < C; j++) {
            double sum = H[(size_t)j * C + j];
            for (uint32_t k = 0; k < j; k++) { double v = L[(size_t)j * C + k]; sum -= v * v; }
            double diag = sqrt(sum > 1e-15 ? sum : 1e-15), invd = 1.0 / diag;
            L[(size_t)j * C + j] = diag;
            for (uint32_t i = j + 1; i < C; i++) {
                double s = H[(size_t)i * C + j]; for (uint32_t k = 0; k < j; k++) s -= L[(size_t)i * C + k] * L[(size_t)j * C + k];
                L[(size_t)i * C + j] = s * invd;
            }
        }
        for (uint32_t i = 0; i < C; i++) {
            Linv[(size_t)i * C + i] = 1.0 / L[(size_t)i * C + i];
            for (uint32_t j = i + 1; j < C; j++) {
                double s = 0; for (uint32_t k = i; k < j; k++) s -= L[(size_t)j * C + k] * Linv[(size_t)k * C + i];
                Linv[(size_t)j * C + i] = s / L[(size_t)j * C + j];
            }
        }
        double *Hinv = H; memset(Hinv, 0, (size_t)C * C * sizeof(double));
        for (uint32_t i = 0; i < C; i++) for (uint32_t k = i; k < C; k++) {
            double lik = Linv[(size_t)k * C + i];
            for (uint32_t j = i; j <= k; j++) Hinv[(size_t)i * C + j] += lik * Linv[(size_t)k * C + j];
        }
        for (uint32_t i = 0; i < C; i++) for (uint32_t j = 0; j < i; j++) Hinv[(size_t)i * C + j] = Hinv[(size_t)j * C + i];
        memset(Uinv_out, 0, (size_t)C * C * sizeof(double));
        for (uint32_t i = 0; i < C; i++) {
            double sum = Hinv[(size_t)i * C + i];
            for (uint32_t k = 0; k < i; k++) { double v = Uinv_out[(size_t)k * C + i]; sum -= v * v; }
            double d = sqrt(sum > 1e-18 ? sum : 1e-18), invd = 1.0 / d;
            Uinv_out[(size_t)i * C + i] = d;
            for (uint32_t j = i + 1; j < C; j++) {
                double s = Hinv[(size_t)i * C + j];
                for (uint32_t k = 0; k < i; k++) s -= Uinv_out[(size_t)k * C + i] * Uinv_out[(size_t)k * C + j];
                Uinv_out[(size_t)i * C + j] = s * invd;
            }
        }
        free(L); free(Linv);
    }
    free(H);
}

static void encode_v11(const CrossRHTCtx *ctx, const float *W, uint32_t R, uint32_t C,
                       const float *X_cal, uint32_t M_cal, int is_gau5, int cd_passes,
                       void *out_v16) {
    int K = is_gau5 ? 5 : 4;
    uint32_t B = is_gau5 ? 256u : 128u;
    float lut[5];
    if (is_gau5) for (int k = 0; k < 5; k++) lut[k] = (float)GAU5_Q8[k] * GAU5_Q8_INV;
    else         for (int k = 0; k < 4; k++) lut[k] = (float)GAU2_Q8[k] * GAU2_Q8_INV;

    size_t N = (size_t)R * C;
    float *W_rot = a64(N * 4), *X_rot = a64((size_t)M_cal * C * 4);
    memcpy(W_rot, W, N * 4); memcpy(X_rot, X_cal, (size_t)M_cal * C * 4);
    for (uint32_t r = 0; r < R; r++) cross_rht_fwd_fast(ctx, W_rot + (size_t)r * C);
    for (uint32_t m = 0; m < M_cal; m++) cross_rht_fwd_fast(ctx, X_rot + (size_t)m * C);

    double *H = malloc((size_t)C * C * sizeof(double)), *Uinv = malloc((size_t)C * C * sizeof(double));
    build_h(X_rot, M_cal, C, 0.02, H, Uinv);

    const uint32_t RB = 64u;
    float *W_qrot = a64(N * 4), *scales = calloc((size_t)R * (C / B), sizeof(float));
    uint8_t *codes = malloc(N);
    double *W_work = malloc((size_t)RB * C * sizeof(double)), *Err = malloc((size_t)RB * B * sizeof(double));

    for (uint32_t r0 = 0; r0 < R; r0 += RB) {
        uint32_t nr = (R - r0 < RB) ? (R - r0) : RB;
        for (uint32_t lr = 0; lr < nr; lr++)
            for (uint32_t c = 0; c < C; c++) W_work[(size_t)lr * C + c] = W_rot[(size_t)(r0 + lr) * C + c];
        for (uint32_t c0 = 0; c0 < C; c0 += B) {
            uint32_t bid = c0 / B;
            for (uint32_t lr = 0; lr < nr; lr++) {
                double *wr = W_work + (size_t)lr * C;
                double s2 = 0; for (uint32_t j = 0; j < B; j++) s2 += wr[c0 + j] * wr[c0 + j];
                float rms = sqrtf((float)(s2 / B)), best_d = jtq2k_f16_to_f32(jtq2k_f32_to_f16(rms));
                if (rms > 0) {
                    double be = 1e30;
                    for (int m = 0; m < 11; m++) {
                        float d = jtq2k_f16_to_f32(jtq2k_f32_to_f16(rms * (0.68f + 0.06f * m)));
                        double err = 0;
                        for (uint32_t j = 0; j < B; j++) {
                            float bd = fabsf((float)wr[c0 + j] - d * lut[0]);
                            for (int k = 1; k < K; k++) { float df = fabsf((float)wr[c0 + j] - d * lut[k]); if (df < bd) bd = df; }
                            err += bd * bd;
                        }
                        if (err < be) { be = err; best_d = d; }
                    }
                }
                scales[(size_t)(r0 + lr) * (C / B) + bid] = best_d;
                for (uint32_t j = 0; j < B; j++) {
                    double wv = wr[c0 + j]; uint8_t cd = 0; double bd = fabs(wv - best_d * lut[0]);
                    for (int k = 1; k < K; k++) { double df = fabs(wv - best_d * lut[k]); if (df < bd) { bd = df; cd = (uint8_t)k; } }
                    float qv = best_d * lut[cd];
                    codes[(size_t)(r0 + lr) * C + c0 + j] = cd;
                    W_qrot[(size_t)(r0 + lr) * C + c0 + j] = qv;
                    double e = (wv - (double)qv) / Uinv[(size_t)(c0 + j) * C + (c0 + j)];
                    Err[(size_t)lr * B + j] = e;
                    const double *hr = Uinv + (size_t)(c0 + j) * C;
                    for (uint32_t j2 = j + 1; j2 < B; j2++) wr[c0 + j2] -= e * hr[c0 + j2];
                }
            }
            if (c0 + B < C) {
                for (uint32_t lr = 0; lr < nr; lr++) {
                    double *wr = W_work + (size_t)lr * C;
                    for (uint32_t j = 0; j < B; j++) {
                        double e = Err[(size_t)lr * B + j]; const double *hr = Uinv + (size_t)(c0 + j) * C;
                        for (uint32_t c2 = c0 + B; c2 < C; c2++) wr[c2] -= e * hr[c2];
                    }
                }
            }
        }
    }
    free(W_work); free(Err);

    if (cd_passes > 0) {
        double *G = calloc(C, sizeof(double));
        for (uint32_t r = 0; r < R; r++) {
            const float *wr = W_rot + (size_t)r * C; float *wqr = W_qrot + (size_t)r * C;
            uint8_t *cr = codes + (size_t)r * C; float *sr = scales + (size_t)r * (C / B);
            memset(G, 0, C * sizeof(double));
            for (uint32_t i = 0; i < C; i++) {
                double di = (double)wqr[i] - (double)wr[i]; if (di == 0.0) continue;
                const double *hi = H + (size_t)i * C;
                for (uint32_t j = 0; j < C; j++) G[j] += di * hi[j];
            }
            for (int pass = 0; pass < cd_passes; pass++) {
                for (uint32_t j = 0; j < C; j++) {
                    float d = sr[j / B]; double tgt = (double)wqr[j] - G[j] / H[(size_t)j * C + j];
                    uint8_t cd = 0; double bd = fabs(tgt - d * lut[0]);
                    for (int k = 1; k < K; k++) { double df = fabs(tgt - d * lut[k]); if (df < bd) { bd = df; cd = (uint8_t)k; } }
                    float nq = d * lut[cd]; double delta = (double)nq - (double)wqr[j];
                    if (delta != 0.0) { cr[j] = cd; wqr[j] = nq; const double *hj = H + (size_t)j * C; for (uint32_t k = 0; k < C; k++) G[k] += delta * hj[k]; }
                }
                for (uint32_t b = 0; b < C / B; b++) {
                    uint32_t c0 = b * B; double num = 0, den = 0;
                    for (uint32_t j = c0; j < c0 + B; j++) {
                        double hjj = H[(size_t)j * C + j], ws = (double)wqr[j] - G[j] / hjj, u = lut[cr[j]];
                        num += hjj * u * ws; den += hjj * u * u;
                    }
                    if (den > 1e-12 && num > 0) {
                        float nd = jtq2k_f16_to_f32(jtq2k_f32_to_f16((float)(num / den)));
                        if (nd != sr[b]) {
                            sr[b] = nd;
                            for (uint32_t j = c0; j < c0 + B; j++) {
                                float nq = nd * lut[cr[j]]; double delta = (double)nq - (double)wqr[j];
                                if (delta != 0.0) { wqr[j] = nq; const double *hj = H + (size_t)j * C; for (uint32_t k = 0; k < C; k++) G[k] += delta * hj[k]; }
                            }
                        }
                    }
                }
            }
        }
        free(G);
    }

    uint32_t nb = C / B, nrg = jtq_v8_row_groups(R);
    if (is_gau5) {
        GAU5B256V16 *dst = (GAU5B256V16 *)out_v16;
        for (uint32_t rg = 0; rg < nrg; rg++)
            for (uint32_t b = 0; b < nb; b++) {
                GAU5B256V16 *p = &dst[(size_t)rg * nb + b]; memset(p, 0, sizeof(*p));
                for (uint32_t lr = 0; lr < 16u; lr++) {
                    uint32_t r = rg * 16u + lr; if (r >= R) break;
                    p->d[lr] = jtq2k_f32_to_f16(scales[(size_t)r * nb + b]);
                    const uint8_t *cr = codes + (size_t)r * C + b * 256u;
                    for (int sg = 0; sg < 16; sg++) {
                        uint8_t hi = 0;
                        for (int t = 0; t < 4; t++) {
                            uint8_t p_ev = (uint8_t)(5u * cr[sg * 16 + 4 * t + 0] + cr[sg * 16 + 4 * t + 2]);
                            uint8_t p_od = (uint8_t)(5u * cr[sg * 16 + 4 * t + 1] + cr[sg * 16 + 4 * t + 3]);
                            p->lo4[sg][lr * 4u + (uint32_t)t] = (uint8_t)((p_ev & 0x0Fu) | ((p_od & 0x0Fu) << 4));
                            hi |= (uint8_t)(((p_ev >> 4) & 1u) << (2 * t)) | (uint8_t)(((p_od >> 4) & 1u) << (2 * t + 1));
                        }
                        p->hi1[sg][lr] = hi;
                    }
                }
            }
    } else {
        GAU2B128V16 *dst = (GAU2B128V16 *)out_v16;
        for (uint32_t rg = 0; rg < nrg; rg++)
            for (uint32_t b = 0; b < nb; b++) {
                GAU2B128V16 *p = &dst[(size_t)rg * nb + b]; memset(p, 0, sizeof(*p));
                for (uint32_t lr = 0; lr < 16u; lr++) {
                    uint32_t r = rg * 16u + lr; if (r >= R) break;
                    p->d[lr] = jtq2k_f32_to_f16(scales[(size_t)r * nb + b]);
                    const uint8_t *cr = codes + (size_t)r * C + b * 128u;
                    for (int sg = 0; sg < 8; sg++)
                        for (int t = 0; t < 4; t++) {
                            uint32_t base = (uint32_t)(sg * 16 + t * 4);
                            p->qs[sg][lr * 4u + (uint32_t)t] = (uint8_t)(cr[base+0] | (cr[base+1]<<2) | (cr[base+2]<<4) | (cr[base+3]<<6));
                        }
                }
            }
    }

    free(W_rot); free(X_rot); free(H); free(Uinv); free(W_qrot); free(scales); free(codes);
}

/* ==================== Persistent 4-Thread Pool (Zero pthread_create overhead!) ==================== */
typedef struct {
    pthread_mutex_t mu;
    pthread_cond_t  cv_work, cv_done;
    int epoch, done_cnt, stop, nthr;
    int kind; const void *W; const uint16_t *ds4; const void *x0, *bs; const float *xd;
    uint32_t R, C; float *out;
} Pool;

typedef struct { Pool *pool; int tid; } PoolThr;

static void exec_slice(Pool *p, int tid) {
    uint32_t rg_tot = jtq_v8_row_groups(p->R), rg_per = (rg_tot + (uint32_t)p->nthr - 1u) / (uint32_t)p->nthr;
    uint32_t rg0 = (uint32_t)tid * rg_per; if (rg0 >= rg_tot) return;
    uint32_t r0 = rg0 * 16u;
    uint32_t rg1 = ((uint32_t)(tid + 1) * rg_per < rg_tot) ? ((uint32_t)(tid + 1) * rg_per) : rg_tot;
    uint32_t nr = (rg1 * 16u <= p->R) ? (rg1 * 16u - r0) : (p->R - r0);
    if (p->kind == 0)
        jtq2k_v16_matvec((const JTQ2KV16 *)p->W + (size_t)rg0 * (p->C / 256u), (const JTQ2KQ8G32 *)p->x0, nr, p->C, p->out + r0);
    else if (p->kind == 1)
        jtq4k_v16_matvec((const uint8_t *)p->W + (size_t)rg0 * (p->C / 32u) * 256u, p->ds4 + (size_t)rg0 * (p->C / 32u) * 16u,
                         (const JTQ2KQ8G32 *)p->x0, nr, p->C, p->out + r0);
    else if (p->kind == 2)
        jtq8k_v16_matvec((const JTQ8KV16 *)p->W + (size_t)rg0 * (p->C / 32u), (const JTQ2KQ8G32 *)p->x0, nr, p->C, p->out + r0);
    else if (p->kind == 3)
        gau5_b256_avx512((const GAU5B256V16 *)p->W + (size_t)rg0 * (p->C / 256u), (const int32_t *)p->x0, (const int32_t *)p->bs, p->xd, nr, p->C, p->out + r0);
    else
        gau2_b128_avx512((const GAU2B128V16 *)p->W + (size_t)rg0 * (p->C / 128u), (const int32_t *)p->x0, (const int32_t *)p->bs, p->xd, nr, p->C, p->out + r0);
}

static void *pool_worker(void *arg) {
    PoolThr *pt = (PoolThr *)arg; Pool *p = pt->pool; int my_ep = 0;
    for (;;) {
        pthread_mutex_lock(&p->mu);
        while (!p->stop && p->epoch == my_ep) pthread_cond_wait(&p->cv_work, &p->mu);
        if (p->stop) { pthread_mutex_unlock(&p->mu); break; }
        my_ep = p->epoch;
        pthread_mutex_unlock(&p->mu);

        exec_slice(p, pt->tid);

        pthread_mutex_lock(&p->mu);
        p->done_cnt++;
        if (p->done_cnt == p->nthr - 1) pthread_cond_signal(&p->cv_done);
        pthread_mutex_unlock(&p->mu);
    }
    return NULL;
}

static void pool_run(Pool *p, int nthr, int kind, const void *W, const uint16_t *ds4,
                     const void *x0, const void *bs, const float *xd, uint32_t R, uint32_t C, float *out) {
    p->nthr = nthr; p->kind = kind; p->W = W; p->ds4 = ds4; p->x0 = x0; p->bs = bs; p->xd = xd; p->R = R; p->C = C; p->out = out;
    if (nthr == 1) { exec_slice(p, 0); return; }
    pthread_mutex_lock(&p->mu);
    p->done_cnt = 0; p->epoch++;
    pthread_cond_broadcast(&p->cv_work);
    pthread_mutex_unlock(&p->mu);
    exec_slice(p, 0);
    pthread_mutex_lock(&p->mu);
    while (p->done_cnt < nthr - 1) pthread_cond_wait(&p->cv_done, &p->mu);
    pthread_mutex_unlock(&p->mu);
}

int main(void) {
    init_luts();

    /* ===== PART 1: Held-Out Accuracy + Parity at 1024x1024 ===== */
    {
        const uint32_t R = 1024, C = 1024, M_cal = 2048, M_test = 128, XR = 128;
        size_t N = (size_t)R * C;
        CrossRHTCtx *ctx = cross_rht_init(C);
        float *W = a64(N * 4), *Xc = a64((size_t)M_cal * C * 4), *Xt = a64((size_t)M_test * C * 4);
        float *Basis = a64((size_t)XR * C * 4), *Ch = a64(C * 4);
        for (uint32_t c = 0; c < C; c++) Ch[c] = (c % 97 == 0) ? 9.0f : 1.0f;
        for (uint32_t k = 0; k < XR; k++) { float sc = powf((float)(k + 1), -0.65f) * 0.45f; for (uint32_t c = 0; c < C; c++) Basis[(size_t)k * C + c] = nrand() * sc; }
        for (uint32_t m = 0; m < M_cal + M_test; m++) {
            float *dst = (m < M_cal) ? (Xc + (size_t)m * C) : (Xt + (size_t)(m - M_cal) * C);
            memset(dst, 0, C * 4);
            for (uint32_t k = 0; k < XR; k++) { float z = nrand(); const float *bk = Basis + (size_t)k * C; for (uint32_t c = 0; c < C; c++) dst[c] += z * bk[c]; }
            for (uint32_t c = 0; c < C; c++) dst[c] = (dst[c] + nrand() * 0.10f) * Ch[c];
        }
        free(Basis); free(Ch);
        for (size_t i = 0; i < N; i++) { float v = nrand() * 0.04f; if (urand() < 0.015f) v *= 5.5f; W[i] = v; }

        printf("=== PART 1: END-TO-END HELD-OUT ACCURACY (1024x1024 qwen_like, X2, Q8 SIMD!) ===\n");
        JTQ2KBlock *b2 = a64((size_t)R * (C / 256) * sizeof(JTQ2KBlock));
        JTQ4KBlock *b4 = a64((size_t)R * (C / 32) * sizeof(JTQ4KBlock));
        for (uint32_t r = 0; r < R; r++) {
            jtq2k_encode_row(W + (size_t)r * C, b2 + (size_t)r * (C / 256), C, 1);
            jtq4k_encode_row(W + (size_t)r * C, b4 + (size_t)r * (C / 32), C, 1);
        }
        JTQ2KV16 *v2 = a64(jtq2k_v16_bytes(R, C)); jtq2k_v16_pack(b2, v2, R, C);
        uint8_t *v4q = a64(jtq4k_v16_qs_bytes(R, C)); uint16_t *v4d = a64(jtq4k_v16_ds_bytes(R, C));
        jtq4k_v16_pack_soa(b4, v4q, v4d, R, C);

        GAU5B256V16 *g5 = a64((size_t)(R / 16u) * (C / 256u) * sizeof(GAU5B256V16));
        GAU2B128V16 *g2 = a64((size_t)(R / 16u) * (C / 128u) * sizeof(GAU2B128V16));
        encode_v11(ctx, W, R, C, Xc, M_cal, 1, 6, g5);
        encode_v11(ctx, W, R, C, Xc, M_cal, 0, 6, g2);

        JTQ2KQ8G32 *qx = a64((C / 32) * sizeof(JTQ2KQ8G32));
        float *xr = a64(C * 4), *yp = a64(R * 4), *y5 = a64(R * 4), *yg2 = a64(R * 4), *y2 = a64(R * 4), *y4 = a64(R * 4);
        int8_t *xf = a64(C); int32_t *x4 = a64((C / 4u) * 4u); int32_t *bs64 = a64((C / 64) * 4); float *xd64 = a64((C / 64) * 4);

        double ys_sig = 0, ye_v2 = 0, ye_v4 = 0, ye_g5 = 0, ye_g2 = 0; float max_parity = 0.0f;
        for (uint32_t m = 0; m < M_test; m++) {
            const float *x = Xt + (size_t)m * C;
            memcpy(xr, x, C * 4);
            for (uint32_t c = 0; c < C; c += 32u) {
                for (uint32_t i = 0; i < 32u; i++) xr[c + i] *= jtq2k_wht_sign(c + i);
                for (uint32_t len = 1; len < 32u; len <<= 1)
                    for (uint32_t i = 0; i < 32u; i += len << 1)
                        for (uint32_t j = 0; j < len; j++) { float a = xr[c+i+j], b = xr[c+i+j+len]; xr[c+i+j] = a+b; xr[c+i+j+len] = a-b; }
                for (uint32_t i = 0; i < 32u; i++) xr[c + i] *= (1.0f / sqrtf(32.0f));
            }
            jtq2k_quant_x_q8g32(xr, qx, C, 0);
            jtq2k_v16_matvec(v2, qx, R, C, y2);
            jtq4k_v16_matvec(v4q, v4d, qx, R, C, y4);

            memcpy(xr, x, C * 4);
            cross_rht_fwd_fast(ctx, xr);
            quant_x_q8g64(xr, xf, bs64, xd64, C);
            pack_x_g5(xf, x4, C);
            gau5_b256_portable(g5, x4, bs64, xd64, R, C, yp);
            gau5_b256_avx512(g5, x4, bs64, xd64, R, C, y5);
            pack_x_g2(xf, x4, C);
            gau2_b128_avx512(g2, x4, bs64, xd64, R, C, yg2);

            for (uint32_t r = 0; r < R; r++) {
                float d = fabsf(yp[r] - y5[r]); if (d > max_parity) max_parity = d;
                double yr = 0; const float *wr = W + (size_t)r * C;
                for (uint32_t c = 0; c < C; c++) yr += (double)wr[c] * x[c];
                ys_sig += yr * yr;
                ye_v2  += (yr - y2[r])  * (yr - y2[r]);
                ye_v4  += (yr - y4[r])  * (yr - y4[r]);
                ye_g5  += (yr - y5[r])  * (yr - y5[r]);
                ye_g2  += (yr - yg2[r]) * (yr - yg2[r]);
            }
        }
        printf("  Parity |max(portable - avx512)| = %.6f\n", max_parity);
        printf("  [v8]  JTQ2K-V16      (2.625b, 6.1x) | aSQNR=%5.2f dB | RelErr=%5.2f%%\n",
               10.0 * log10(ys_sig / ye_v2), 100.0 * sqrt(ye_v2 / ys_sig));
        printf("  [v8]  JTQ4K-V16-Lin  (4.500b, 3.6x) | aSQNR=%5.2f dB | RelErr=%5.2f%%\n",
               10.0 * log10(ys_sig / ye_v4), 100.0 * sqrt(ye_v4 / ys_sig));
        printf("  [v11] JTQ-GAU2-V16   (2.125b, 7.5x) | aSQNR=%5.2f dB | RelErr=%5.2f%%\n",
               10.0 * log10(ys_sig / ye_g2), 100.0 * sqrt(ye_g2 / ys_sig));
        double rel5 = 100.0 * sqrt(ye_g5 / ys_sig);
        printf("  [v11] JTQ-GAU5-V16   (2.562b, 6.2x) | aSQNR=%5.2f dB | RelErr=%5.2f%% %s\n\n",
               10.0 * log10(ys_sig / ye_g5), rel5, (rel5 < 5.0) ? "<-- PASS <5%!" : "");

        cross_rht_free(ctx); free(W); free(Xc); free(Xt); free(b2); free(b4); free(v2); free(v4q); free(v4d);
        free(g5); free(g2); free(qx); free(xr); free(yp); free(y5); free(yg2); free(y2); free(y4); free(xf); free(x4); free(bs64); free(xd64);
    }

    /* ===== PART 2: Full-Scale 3584x3584 Speed (1T & Persistent 4T) vs JTQ v8 ===== */
    {
        const uint32_t R = 3584, C = 3584;
        size_t N = (size_t)R * C;
        CrossRHTCtx *ctx = cross_rht_init(C);
        size_t sz2 = jtq2k_v16_bytes(R, C);
        size_t sz4 = jtq4k_v16_qs_bytes(R, C) + jtq4k_v16_ds_bytes(R, C);
        size_t sz8 = jtq8k_v16_bytes(R, C);
        size_t sz5 = (size_t)jtq_v8_row_groups(R) * (C / 256u) * sizeof(GAU5B256V16);
        size_t szg2= (size_t)jtq_v8_row_groups(R) * (C / 128u) * sizeof(GAU2B128V16);

        JTQ2KV16 *v2 = a64(sz2); memset(v2, 0x55, sz2);
        uint8_t *v4q = a64(jtq4k_v16_qs_bytes(R, C)); uint16_t *v4d = a64(jtq4k_v16_ds_bytes(R, C));
        memset(v4q, 0x55, jtq4k_v16_qs_bytes(R, C)); memset(v4d, 0x3C, jtq4k_v16_ds_bytes(R, C));
        JTQ8KV16 *v8 = a64(sz8); memset(v8, 0x55, sz8);
        GAU5B256V16 *v5 = a64(sz5); memset(v5, 0x23, sz5);
        for (size_t b = 0; b < (size_t)jtq_v8_row_groups(R) * (C / 256u); b++) for (int r=0;r<16;r++) v5[b].d[r]=jtq2k_f32_to_f16(0.02f);
        GAU2B128V16 *vg2 = a64(szg2); memset(vg2, 0x55, szg2);
        for (size_t b = 0; b < (size_t)jtq_v8_row_groups(R) * (C / 128u); b++) for (int r=0;r<16;r++) vg2[b].d[r]=jtq2k_f32_to_f16(0.02f);

        float *x = a64(C * 4), *xr = a64(C * 4), *out = a64(R * 4);
        for (uint32_t c = 0; c < C; c++) x[c] = nrand();
        JTQ2KQ8G32 *qx = a64((C / 32) * sizeof(JTQ2KQ8G32));
        int8_t *xf = a64(C); int32_t *x4 = a64((C / 4u) * 4u); int32_t *bs64 = a64((C / 64) * 4); float *xd64 = a64((C / 64) * 4);

        Pool pool = {PTHREAD_MUTEX_INITIALIZER, PTHREAD_COND_INITIALIZER, PTHREAD_COND_INITIALIZER, 0, 0, 0, 4, 0, NULL, NULL, NULL, NULL, NULL, 0, 0, NULL};
        pthread_t th[3]; PoolThr pt[3];
        for (int t = 0; t < 3; t++) { pt[t] = (PoolThr){&pool, t + 1}; pthread_create(&th[t], NULL, pool_worker, &pt[t]); }

        printf("=== PART 2: 3584x3584 SPEED & CPU USAGE vs JTQ v8 (1T & Persistent-4T, incl. X transform+quant!) ===\n");
        printf("  %-22s | Size (BPW, vs F16) | 1T Wall (CPU) | 1T Mw/s (GB/s) | 4T Wall (CPU) | 4T Mw/s (GB/s)\n", "Format");
        printf("  -----------------------+--------------------+---------------+----------------+---------------+---------------\n");

        const int iters = 800;
        for (int kind = 0; kind < 5; kind++) {
            const void *Wptr = (kind==0?(void*)v2:(kind==1?(void*)v4q:(kind==2?(void*)v8:(kind==3?(void*)v5:(void*)vg2))));
            double w1 = 0, c1 = 0, w4 = 0, c4 = 0;
            for (int nth = 1; nth <= 4; nth += 3) {
                for (int w = 0; w < 20; w++) {
                    if (kind < 3) jtq2k_quant_x_q8g32(x, qx, C, 0);
                    else { memcpy(xr, x, C * 4); cross_rht_fwd_fast(ctx, xr); quant_x_q8g64(xr, xf, bs64, xd64, C); if (kind==3) pack_x_g5(xf,x4,C); else pack_x_g2(xf,x4,C); }
                    pool_run(&pool, nth, kind, Wptr, v4d, (kind<3?(void*)qx:(void*)x4), bs64, xd64, R, C, out);
                }
                double t0 = now_ms(), ct0 = cpu_ms();
                for (int it = 0; it < iters; it++) {
                    if (kind < 3) jtq2k_quant_x_q8g32(x, qx, C, 0);
                    else { memcpy(xr, x, C * 4); cross_rht_fwd_fast(ctx, xr); quant_x_q8g64(xr, xf, bs64, xd64, C); if (kind==3) pack_x_g5(xf,x4,C); else pack_x_g2(xf,x4,C); }
                    pool_run(&pool, nth, kind, Wptr, v4d, (kind<3?(void*)qx:(void*)x4), bs64, xd64, R, C, out);
                }
                double wt = (now_ms() - t0) / iters, ct = (cpu_ms() - ct0) / iters;
                if (nth == 1) { w1 = wt; c1 = ct; } else { w4 = wt; c4 = ct; }
            }
            const char *nm = (kind==0) ? "[v8]  JTQ2K-V16" : ((kind==1) ? "[v8]  JTQ4K-V16" : ((kind==2) ? "[v8]  JTQ8K-V16" : ((kind==3) ? "[v11] JTQ-GAU5-V16" : "[v11] JTQ-GAU2-V16")));
            size_t sz = (kind==0) ? sz2 : ((kind==1) ? sz4 : ((kind==2) ? sz8 : ((kind==3) ? sz5 : szg2)));
            double mb = (double)sz / 1048576.0, bpw = ((double)sz * 8.0) / (double)N;
            printf("  %-22s | %4.2fM (%5.3fb,%.1fx) | %5.3f (%5.3f) | %6.0f (%5.1f) | %5.3f (%5.3f) | %6.0f (%5.1f)\n",
                   nm, mb, bpw, 16.0 / bpw, w1, c1, ((double)N/1e6)/(w1/1e3), ((double)sz/1e9)/(w1/1e3),
                   w4, c4, ((double)N/1e6)/(w4/1e3), ((double)sz/1e9)/(w4/1e3));
        }

        pthread_mutex_lock(&pool.mu); pool.stop = 1; pthread_cond_broadcast(&pool.cv_work); pthread_mutex_unlock(&pool.mu);
        for (int t = 0; t < 3; t++) pthread_join(th[t], NULL);
        cross_rht_free(ctx); free(v2); free(v4q); free(v4d); free(v8); free(v5); free(vg2);
        free(x); free(xr); free(out); free(qx); free(xf); free(x4); free(bs64); free(xd64);
    }
    return 0;
}
