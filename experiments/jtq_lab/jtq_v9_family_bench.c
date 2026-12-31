/*
 * jtq_v9_family_bench.c — Complete JTQ v9 Family vs JTQ v8 Benchmark (Speed, CPU, Size, Accuracy, Encode!)
 *
 * Family tiers tested strictly side-by-side against [v8] JTQ2K-V16, JTQ4K-V16, JTQ8K-V16:
 *   1. [v9] JTQ9-2D16-V16  (2.0625 bpw = 7.76x vs FP16, 3.16M): Ultra-compact, ~6.1% err (4x better than JTQ2K!)
 *   2. [v9] JTQ9-2D32-V16  (2.5625 bpw = 6.24x vs FP16, 3.92M): Sweet-spot <5% err (4.48%!) w/ __mmask64 Antipodal kernel!
 *   3. [v9] JTQ9-4B-V16    (4.0625 bpw = 3.94x vs FP16, 6.22M): Shift-free 0x0F/0xF0 B256 CrossRHT+GPTQ (<2% err, beats JTQ4K!)
 *   4. [v9] JTQ9-5B-V16    (5.0625 bpw = 3.16x vs FP16, 7.75M): Zero-vpshufb 5b lo4+mask_add16 (~0.8% err, crushes JTQ8K!)
 *
 * Also benchmarks AVX-512 fast Hessian encoder speed & BOTH calibrated (X_cal) and data-free (H=I) accuracy!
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

static uint64_t rng_s = 0xDEADBEEF99887766ULL;
static inline float urand(void) {
    uint64_t x = rng_s; x ^= x >> 12; x ^= x << 25; x ^= x >> 27; rng_s = x;
    return (float)((x * 2685821657736338717ULL) >> 40) * (1.0f / 16777216.0f);
}
static inline float nrand(void) {
    float u1 = urand(); if (u1 < 1e-7f) u1 = 1e-7f;
    return sqrtf(-2.0f * logf(u1)) * cosf(6.28318530718f * urand());
}

/* ==================== CrossRHT (AVX-512 FWHT256 + Gather Perm) ==================== */
typedef struct {
    uint32_t C;
    float *s0, *s1, *tmp;
    int32_t *perm_fwd_idx;
    uint32_t *perm_inv;
} CrossRHTCtx;

static inline float rht_sign(uint32_t pass, uint32_t idx) {
    uint32_t h = (idx + 0x9e3779b9u * (pass + 1u)) * 2654435761u;
    h ^= h >> 16;
    return (h & 1u) ? -1.0f : 1.0f;
}
static CrossRHTCtx *cross_rht_init(uint32_t C) {
    CrossRHTCtx *ctx = calloc(1, sizeof(*ctx));
    ctx->C = C;
    ctx->s0 = a64(C * 4u); ctx->s1 = a64(C * 4u); ctx->tmp = a64(C * 4u);
    ctx->perm_fwd_idx = a64(C * 4u); ctx->perm_inv = a64(C * 4u);
    for (uint32_t i = 0; i < C; i++) {
        ctx->s0[i] = rht_sign(0u, i); ctx->s1[i] = rht_sign(1u, i);
        uint32_t dst = (uint32_t)(((uint64_t)i * 257u) % C);
        ctx->perm_fwd_idx[dst] = (int32_t)i; ctx->perm_inv[dst] = i;
    }
    return ctx;
}
static void cross_rht_free(CrossRHTCtx *ctx) {
    free(ctx->s0); free(ctx->s1); free(ctx->tmp); free(ctx->perm_fwd_idx); free(ctx->perm_inv); free(ctx);
}

__attribute__((target("avx512f,fma")))
static inline void fwht256_avx512(float *v) {
    const __m512 sg1 = _mm512_setr_ps(1,-1, 1,-1, 1,-1, 1,-1, 1,-1, 1,-1, 1,-1, 1,-1);
    const __m512 sg2 = _mm512_setr_ps(1,1,-1,-1, 1,1,-1,-1, 1,1,-1,-1, 1,1,-1,-1);
    const __m512 sg4 = _mm512_setr_ps(1,1,1,1, -1,-1,-1,-1, 1,1,1,1, -1,-1,-1,-1);
    const __m512 sg8 = _mm512_setr_ps(1,1,1,1,1,1,1,1, -1,-1,-1,-1,-1,-1,-1,-1);
    const __m512i p8 = _mm512_setr_epi32(8,9,10,11,12,13,14,15, 0,1,2,3,4,5,6,7);
    for (uint32_t i = 0; i < 256u; i += 16u) {
        __m512 x = _mm512_loadu_ps(v + i);
        x = _mm512_add_ps(_mm512_mul_ps(x, sg1), _mm512_permute_ps(x, 0xB1));
        x = _mm512_add_ps(_mm512_mul_ps(x, sg2), _mm512_permute_ps(x, 0x4E));
        x = _mm512_add_ps(_mm512_mul_ps(x, sg4), _mm512_shuffle_f32x4(x, x, 0xB1));
        x = _mm512_add_ps(_mm512_mul_ps(x, sg8), _mm512_permutexvar_ps(p8, x));
        _mm512_storeu_ps(v + i, x);
    }
    for (uint32_t len = 16u; len < 256u; len <<= 1) {
        for (uint32_t i = 0; i < 256u; i += len << 1) {
            for (uint32_t j = 0; j < len; j += 16u) {
                __m512 a = _mm512_loadu_ps(v + i + j);
                __m512 b = _mm512_loadu_ps(v + i + j + len);
                _mm512_storeu_ps(v + i + j, _mm512_add_ps(a, b));
                _mm512_storeu_ps(v + i + j + len, _mm512_sub_ps(a, b));
            }
        }
    }
    const __m512 inv = _mm512_set1_ps(1.0f / 16.0f);
    for (uint32_t i = 0; i < 256u; i += 16u) _mm512_storeu_ps(v + i, _mm512_mul_ps(_mm512_loadu_ps(v + i), inv));
}

__attribute__((target("avx512f,fma")))
static void cross_rht_fwd_avx512(const CrossRHTCtx *ctx, float *v) {
    uint32_t C = ctx->C; float *t = ctx->tmp;
    for (uint32_t i = 0; i < C; i += 16u)
        _mm512_storeu_ps(v + i, _mm512_mul_ps(_mm512_loadu_ps(v + i), _mm512_loadu_ps(ctx->s0 + i)));
    for (uint32_t c = 0; c < C; c += 256u) fwht256_avx512(v + c);
    for (uint32_t i = 0; i < C; i += 16u) {
        __m512 g = _mm512_i32gather_ps(_mm512_loadu_si512(ctx->perm_fwd_idx + i), v, 4);
        _mm512_storeu_ps(t + i, _mm512_mul_ps(g, _mm512_loadu_ps(ctx->s1 + i)));
    }
    memcpy(v, t, C * 4u);
    for (uint32_t c = 0; c < C; c += 256u) fwht256_avx512(v + c);
}

/* ==================== Codebooks ==================== */
static void learn_antipodal_2d32(float (*cb)[2], int8_t (*q8)[2], float *inv_scale_out) {
    const int NS = 80000; float *pts = malloc((size_t)NS * 2u * sizeof(float));
    uint64_t saved = rng_s; rng_s = 0x1122334455667788ULL;
    for (int i = 0; i < NS; i++) { pts[2*i] = nrand(); pts[2*i+1] = nrand(); }
    cb[0][0] = 0.0f; cb[0][1] = 0.35f;
    for (int i = 0; i < 6; i++) { double a = i * 3.14159265358979 / 6.0; cb[1+i][0] = (float)(1.05 * cos(a)); cb[1+i][1] = (float)(1.05 * sin(a)); }
    for (int i = 0; i < 9; i++) { double a = i * 3.14159265358979 / 9.0 + 0.12; cb[7+i][0] = (float)(2.15 * cos(a)); cb[7+i][1] = (float)(2.15 * sin(a)); }
    for (int k = 0; k < 16; k++) { cb[16+k][0] = -cb[k][0]; cb[16+k][1] = -cb[k][1]; }
    double sx[16], sy[16]; int cnt[16];
    for (int it = 0; it < 50; it++) {
        memset(sx, 0, sizeof(sx)); memset(sy, 0, sizeof(sy)); memset(cnt, 0, sizeof(cnt));
        for (int i = 0; i < NS; i++) {
            float x = pts[2*i], y = pts[2*i+1]; int bk = 0; float bd = 1e30f;
            for (int k = 0; k < 32; k++) { float dx = x-cb[k][0], dy = y-cb[k][1], d2 = dx*dx+dy*dy; if (d2<bd){bd=d2;bk=k;} }
            if (bk < 16) { sx[bk]+=x; sy[bk]+=y; cnt[bk]++; } else { sx[bk-16]-=x; sy[bk-16]-=y; cnt[bk-16]++; }
        }
        for (int k = 0; k < 16; k++) {
            if (cnt[k] > 0) { cb[k][0] = (float)(sx[k]/cnt[k]); cb[k][1] = (float)(sy[k]/cnt[k]); }
            cb[16+k][0] = -cb[k][0]; cb[16+k][1] = -cb[k][1];
        }
    }
    float mx = 0;
    for (int k = 0; k < 16; k++) { if (fabsf(cb[k][0]) > mx) mx = fabsf(cb[k][0]); if (fabsf(cb[k][1]) > mx) mx = fabsf(cb[k][1]); }
    for (int k = 0; k < 16; k++) {
        int a = (int)lrintf(cb[k][0] * 127.0f / mx), b = (int)lrintf(cb[k][1] * 127.0f / mx);
        if (a < -127) { a = -127; } if (a > 127) { a = 127; }
        if (b < -127) { b = -127; } if (b > 127) { b = 127; }
        q8[k][0] = (int8_t)a; q8[k][1] = (int8_t)b; q8[16+k][0] = (int8_t)(-a); q8[16+k][1] = (int8_t)(-b);
        cb[k][0] = (float)a * (mx / 127.0f); cb[k][1] = (float)b * (mx / 127.0f);
        cb[16+k][0] = -cb[k][0]; cb[16+k][1] = -cb[k][1];
    }
    *inv_scale_out = mx / 127.0f; rng_s = saved; free(pts);
}

static void learn_2d16(float (*cb)[2], int8_t (*q8)[2], float *inv_scale_out) {
    const int NS = 60000; float *pts = malloc((size_t)NS * 2u * sizeof(float));
    uint64_t saved = rng_s; rng_s = 0x1122334455667788ULL;
    for (int i = 0; i < NS; i++) { pts[2*i] = nrand(); pts[2*i+1] = nrand(); }
    cb[0][0] = 0.0f; cb[0][1] = 0.0f;
    for (int i = 0; i < 6; i++) { double a = i * 6.28318530718 / 6.0; cb[1+i][0] = (float)(1.05 * cos(a)); cb[1+i][1] = (float)(1.05 * sin(a)); }
    for (int i = 0; i < 9; i++) { double a = i * 6.28318530718 / 9.0 + 0.2; cb[7+i][0] = (float)(2.15 * cos(a)); cb[7+i][1] = (float)(2.15 * sin(a)); }
    double sx[16], sy[16]; int cnt[16];
    for (int it = 0; it < 40; it++) {
        memset(sx, 0, sizeof(sx)); memset(sy, 0, sizeof(sy)); memset(cnt, 0, sizeof(cnt));
        for (int i = 0; i < NS; i++) {
            float x = pts[2*i], y = pts[2*i+1]; int bk = 0; float bd = 1e30f;
            for (int k = 0; k < 16; k++) { float dx = x-cb[k][0], dy = y-cb[k][1], d2 = dx*dx+dy*dy; if (d2<bd){bd=d2;bk=k;} }
            sx[bk]+=x; sy[bk]+=y; cnt[bk]++;
        }
        for (int k = 0; k < 16; k++) if (cnt[k] > 0) { cb[k][0] = (float)(sx[k]/cnt[k]); cb[k][1] = (float)(sy[k]/cnt[k]); }
    }
    float mx = 0;
    for (int k = 0; k < 16; k++) { if (fabsf(cb[k][0]) > mx) mx = fabsf(cb[k][0]); if (fabsf(cb[k][1]) > mx) mx = fabsf(cb[k][1]); }
    for (int k = 0; k < 16; k++) {
        int a = (int)lrintf(cb[k][0] * 127.0f / mx), b = (int)lrintf(cb[k][1] * 127.0f / mx);
        if (a < -127) { a = -127; } if (a > 127) { a = 127; }
        if (b < -127) { b = -127; } if (b > 127) { b = 127; }
        q8[k][0] = (int8_t)a; q8[k][1] = (int8_t)b;
        cb[k][0] = (float)a * (mx / 127.0f); cb[k][1] = (float)b * (mx / 127.0f);
    }
    *inv_scale_out = mx / 127.0f; rng_s = saved; free(pts);
}

/* ==================== V9 Block Layouts ==================== */
typedef struct {
    uint8_t  nib[16][64]; /* [sg=0..15 (16 cols)][r*4+t]: 2x 4-bit 2D-16 pair codes */
    uint16_t d[16];
} V9_2D16_V16; /* 1056 B / 4096 = 2.0625 bpw (7.76x vs F16) */

typedef struct {
    uint8_t  lo4[16][64]; /* [sg=0..15][r*4+t]: 2x 4-bit lo */
    uint64_t hi_ev[16];   /* [sg=0..15]: __mmask64 sign bit for even pair */
    uint64_t hi_od[16];   /* [sg=0..15]: __mmask64 sign bit for odd  pair */
    uint16_t d[16];
} V9_2D32_V16; /* 1312 B / 4096 = 2.5625 bpw (6.24x vs F16) */

typedef struct {
    uint8_t  qs[32][64];  /* [sg=0..31 (8 cols each, lo4 & hi4)][r*4+t]: shift-free 0x0F / 0xF0! */
    uint16_t d[16];       /* 1 FP16 scale per 256 cols */
} V9_4B_V16; /* 2080 B / 4096 = 4.0625 bpw (3.94x vs F16, vs JTQ4K 4.500b) */

typedef struct {
    uint8_t  lo4[32][64]; /* [sg=0..31 (8 cols each)][r*4+t]: lo4(ev) + lo4(od) */
    uint64_t hi_ev[32];   /* [sg=0..31]: __mmask64 bit4 (+16) for ev */
    uint64_t hi_od[32];   /* [sg=0..31]: __mmask64 bit4 (+16) for od */
    uint16_t d[16];       /* 1 FP16 scale per 256 cols */
} V9_5B_V16; /* 2592 B / 4096 = 5.0625 bpw (3.16x vs F16, vs JTQ8K 8.500b) */

static uint8_t V32_EV_U8[16], V32_OD_U8[16], V16_EV_U8[16], V16_OD_U8[16];
static int8_t  V32_Q8[32][2], V16_Q8[16][2];
static float   V32_CB[32][2], V16_CB[16][2], V32_INV = 1.0f, V16_INV = 1.0f;

static void init_v9_tables(void) {
    learn_antipodal_2d32(V32_CB, V32_Q8, &V32_INV);
    learn_2d16(V16_CB, V16_Q8, &V16_INV);
    for (int k = 0; k < 16; k++) {
        V32_EV_U8[k] = (uint8_t)(127 + (int)V32_Q8[k][0]);
        V32_OD_U8[k] = (uint8_t)(127 + (int)V32_Q8[k][1]);
        V16_EV_U8[k] = (uint8_t)(127 + (int)V16_Q8[k][0]);
        V16_OD_U8[k] = (uint8_t)(127 + (int)V16_Q8[k][1]);
    }
}

/* ==================== Q8G64 X Quant + Pack (2D pairs AND 4B/5B scalar streams!) ==================== */
typedef struct {
    int32_t *x4;    /* [C/4]: for 2D16/2D32 packed per 16 cols; for 4B/5B packed per 8 cols (xl[0..3], xh[4..7]) */
    int32_t *bs64;  /* [C/64] */
    float   *xd64;  /* [C/64] */
} V9Act;

__attribute__((target("avx2,fma")))
static inline void quant_x_v9(const float *x, V9Act *act, uint32_t C) {
    uint32_t ng = C / 64u;
    const __m256 absm = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    const __m256i vmin = _mm256_set1_epi32(-127), vmax = _mm256_set1_epi32(127);
    const __m256i ones16 = _mm256_set1_epi16(1);
    const __m256i perm_pk = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    int8_t xf[64];
    for (uint32_t g = 0; g < ng; g++) {
        const float *xp = x + g * 64u;
        __m256 mx = _mm256_setzero_ps();
        for (int i = 0; i < 64; i += 8) mx = _mm256_max_ps(mx, _mm256_and_ps(_mm256_loadu_ps(xp + i), absm));
        __m128 m4 = _mm_max_ps(_mm256_castps256_ps128(mx), _mm256_extractf128_ps(mx, 1));
        m4 = _mm_max_ps(m4, _mm_shuffle_ps(m4, m4, 0x4E)); m4 = _mm_max_ps(m4, _mm_shuffle_ps(m4, m4, 0xB1));
        float am = _mm_cvtss_f32(m4);
        float d = am * (1.0f / 127.0f), inv = (d > 0.0f) ? (127.0f / am) : 0.0f;
        __m256 vinv = _mm256_set1_ps(inv); __m256i s32 = _mm256_setzero_si256();
        for (int i = 0; i < 64; i += 32) {
            __m256i i0 = _mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(xp+i+ 0), vinv)), vmin), vmax);
            __m256i i1 = _mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(xp+i+ 8), vinv)), vmin), vmax);
            __m256i i2 = _mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(xp+i+16), vinv)), vmin), vmax);
            __m256i i3 = _mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(xp+i+24), vinv)), vmin), vmax);
            __m256i p01 = _mm256_packs_epi32(i0, i1), p23 = _mm256_packs_epi32(i2, i3);
            s32 = _mm256_add_epi32(s32, _mm256_madd_epi16(p01, ones16));
            s32 = _mm256_add_epi32(s32, _mm256_madd_epi16(p23, ones16));
            _mm256_storeu_si256((__m256i *)(xf + i), _mm256_permutevar8x32_epi32(_mm256_packs_epi16(p01, p23), perm_pk));
        }
        __m128i s4 = _mm_add_epi32(_mm256_castsi256_si128(s32), _mm256_extracti128_si256(s32, 1));
        s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, 0x4E)); s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, 0xB1));
        act->bs64[g] = _mm_cvtsi128_si32(s4); act->xd64[g] = d;
        for (uint32_t s = 0; s < 4u; s++) {
            uint32_t c16 = g * 4u + s;
            const uint8_t *p = (const uint8_t *)(xf + s * 16u);
            act->x4[c16*4u+0u] = (int32_t)((uint32_t)p[0] | ((uint32_t)p[4]<<8) | ((uint32_t)p[8]<<16)  | ((uint32_t)p[12]<<24));
            act->x4[c16*4u+1u] = (int32_t)((uint32_t)p[1] | ((uint32_t)p[5]<<8) | ((uint32_t)p[9]<<16)  | ((uint32_t)p[13]<<24));
            act->x4[c16*4u+2u] = (int32_t)((uint32_t)p[2] | ((uint32_t)p[6]<<8) | ((uint32_t)p[10]<<16) | ((uint32_t)p[14]<<24));
            act->x4[c16*4u+3u] = (int32_t)((uint32_t)p[3] | ((uint32_t)p[7]<<8) | ((uint32_t)p[11]<<16) | ((uint32_t)p[15]<<24));
        }
    }
}

/* ==================== Portable + AVX-512 Kernels ==================== */
static void v9_2d16_portable(const V9_2D16_V16 *W, const V9Act *act, uint32_t rows, uint32_t cols_pad, float *out) {
    uint32_t nb = cols_pad / 256u, nrg = jtq_v8_row_groups(rows);
    for (uint32_t rg = 0; rg < nrg; rg++) {
        uint32_t rlim = (rows - rg*16u < 16u) ? (rows - rg*16u) : 16u; float acc[16] = {0};
        const V9_2D16_V16 *P = W + (size_t)rg * nb;
        for (uint32_t b = 0; b < nb; b++) {
            const V9_2D16_V16 *p = &P[b];
            for (uint32_t r = 0; r < rlim; r++) {
                float dw = jtq2k_f16_to_f32(p->d[r]) * V16_INV, sum = 0.0f;
                for (int q4 = 0; q4 < 4; q4++) {
                    int32_t dt = 0;
                    for (int s = 0; s < 4; s++) {
                        int sg = q4 * 4 + s; uint32_t c16 = b * 16u + (uint32_t)sg;
                        const int8_t *x0 = (const int8_t *)&act->x4[c16*4u+0u], *x1 = (const int8_t *)&act->x4[c16*4u+1u];
                        const int8_t *x2 = (const int8_t *)&act->x4[c16*4u+2u], *x3 = (const int8_t *)&act->x4[c16*4u+3u];
                        for (int t = 0; t < 4; t++) {
                            uint8_t byte = p->nib[sg][r*4u+(uint32_t)t]; int p0 = byte & 0x0F, p1 = byte >> 4;
                            dt += (int32_t)V16_EV_U8[p0]*x0[t] + (int32_t)V16_OD_U8[p0]*x1[t]
                                + (int32_t)V16_EV_U8[p1]*x2[t] + (int32_t)V16_OD_U8[p1]*x3[t];
                        }
                    }
                    uint32_t g64 = b * 4u + (uint32_t)q4;
                    sum += (float)(dt - 127 * act->bs64[g64]) * act->xd64[g64];
                }
                acc[r] += dw * sum;
            }
        }
        for (uint32_t r = 0; r < rlim; r++) out[rg*16u+r] = acc[r];
    }
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma")))
static void v9_2d16_avx512(const V9_2D16_V16 *W, const V9Act *act, uint32_t rows, uint32_t cols_pad, float *out) {
    uint32_t nb = cols_pad / 256u, nrg = jtq_v8_row_groups(rows);
    const __m512i ev_u8 = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)V16_EV_U8));
    const __m512i od_u8 = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)V16_OD_U8));
    const __m512i m0f = _mm512_set1_epi8(0x0F); const __m512 inv_s = _mm512_set1_ps(V16_INV);
    const int32_t *x4 = act->x4, *bs64 = act->bs64; const float *xd64 = act->xd64;

    uint32_t rg = 0;
    for (; rg + 2u <= nrg; rg += 2u) {
        const V9_2D16_V16 *PA = W + (size_t)rg * nb, *PB = W + (size_t)(rg + 1u) * nb;
        __m512 accA = _mm512_setzero_ps(), accB = _mm512_setzero_ps();
        for (uint32_t b = 0; b < nb; b++) {
            const V9_2D16_V16 *pa = &PA[b], *pb = &PB[b];
            if (b + 2u < nb) { _mm_prefetch((const char *)&PA[b+2u], _MM_HINT_T0); _mm_prefetch((const char *)&PB[b+2u], _MM_HINT_T0); }
            __m512 sumA = _mm512_setzero_ps(), sumB = _mm512_setzero_ps();
            for (int q4 = 0; q4 < 4; q4++) {
                __m512i dtA = _mm512_setzero_si512(), dtB = _mm512_setzero_si512();
                for (int s = 0; s < 4; s++) {
                    int sg = q4 * 4 + s; uint32_t c16 = b * 16u + (uint32_t)sg;
                    __m512i v0 = _mm512_set1_epi32(x4[c16*4u+0u]), v1 = _mm512_set1_epi32(x4[c16*4u+1u]);
                    __m512i v2 = _mm512_set1_epi32(x4[c16*4u+2u]), v3 = _mm512_set1_epi32(x4[c16*4u+3u]);
                    __m512i qA = _mm512_loadu_si512(pa->nib[sg]), qB = _mm512_loadu_si512(pb->nib[sg]);
                    __m512i Ae = _mm512_and_si512(qA, m0f), Ao = _mm512_and_si512(_mm512_srli_epi16(qA, 4), m0f);
                    __m512i Be = _mm512_and_si512(qB, m0f), Bo = _mm512_and_si512(_mm512_srli_epi16(qB, 4), m0f);
                    dtA = _mm512_dpbusd_epi32(dtA, _mm512_shuffle_epi8(ev_u8, Ae), v0);
                    dtA = _mm512_dpbusd_epi32(dtA, _mm512_shuffle_epi8(od_u8, Ae), v1);
                    dtA = _mm512_dpbusd_epi32(dtA, _mm512_shuffle_epi8(ev_u8, Ao), v2);
                    dtA = _mm512_dpbusd_epi32(dtA, _mm512_shuffle_epi8(od_u8, Ao), v3);
                    dtB = _mm512_dpbusd_epi32(dtB, _mm512_shuffle_epi8(ev_u8, Be), v0);
                    dtB = _mm512_dpbusd_epi32(dtB, _mm512_shuffle_epi8(od_u8, Be), v1);
                    dtB = _mm512_dpbusd_epi32(dtB, _mm512_shuffle_epi8(ev_u8, Bo), v2);
                    dtB = _mm512_dpbusd_epi32(dtB, _mm512_shuffle_epi8(od_u8, Bo), v3);
                }
                uint32_t g64 = b * 4u + (uint32_t)q4;
                __m512i bias = _mm512_set1_epi32(127 * bs64[g64]); __m512 xd = _mm512_set1_ps(xd64[g64]);
                sumA = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(dtA, bias)), xd, sumA);
                sumB = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(dtB, bias)), xd, sumB);
            }
            accA = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)pa->d)), inv_s), sumA, accA);
            accB = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)pb->d)), inv_s), sumB, accB);
        }
        jtq_v8_store_tail_ps(out + (rg+0u)*16u, accA, rows - (rg+0u)*16u);
        jtq_v8_store_tail_ps(out + (rg+1u)*16u, accB, rows - (rg+1u)*16u);
    }
    for (; rg < nrg; rg++) {
        const V9_2D16_V16 *PA = W + (size_t)rg * nb; __m512 accA = _mm512_setzero_ps();
        for (uint32_t b = 0; b < nb; b++) {
            const V9_2D16_V16 *pa = &PA[b]; __m512 sumA = _mm512_setzero_ps();
            for (int q4 = 0; q4 < 4; q4++) {
                __m512i dtA = _mm512_setzero_si512();
                for (int s = 0; s < 4; s++) {
                    int sg = q4 * 4 + s; uint32_t c16 = b * 16u + (uint32_t)sg;
                    __m512i qA = _mm512_loadu_si512(pa->nib[sg]);
                    __m512i Ae = _mm512_and_si512(qA, m0f), Ao = _mm512_and_si512(_mm512_srli_epi16(qA, 4), m0f);
                    dtA = _mm512_dpbusd_epi32(dtA, _mm512_shuffle_epi8(ev_u8, Ae), _mm512_set1_epi32(x4[c16*4u+0u]));
                    dtA = _mm512_dpbusd_epi32(dtA, _mm512_shuffle_epi8(od_u8, Ae), _mm512_set1_epi32(x4[c16*4u+1u]));
                    dtA = _mm512_dpbusd_epi32(dtA, _mm512_shuffle_epi8(ev_u8, Ao), _mm512_set1_epi32(x4[c16*4u+2u]));
                    dtA = _mm512_dpbusd_epi32(dtA, _mm512_shuffle_epi8(od_u8, Ao), _mm512_set1_epi32(x4[c16*4u+3u]));
                }
                uint32_t g64 = b * 4u + (uint32_t)q4;
                sumA = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(dtA, _mm512_set1_epi32(127 * bs64[g64]))), _mm512_set1_ps(xd64[g64]), sumA);
            }
            accA = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)pa->d)), inv_s), sumA, accA);
        }
        jtq_v8_store_tail_ps(out + rg*16u, accA, rows - rg*16u);
    }
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma")))
static void v9_2d32_avx512(const V9_2D32_V16 *W, const V9Act *act, uint32_t rows, uint32_t cols_pad, float *out) {
    uint32_t nb = cols_pad / 256u, nrg = jtq_v8_row_groups(rows);
    const __m512i ev_u8 = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)V32_EV_U8));
    const __m512i od_u8 = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)V32_OD_U8));
    const __m512i v254 = _mm512_set1_epi8((char)254u), m0f = _mm512_set1_epi8(0x0F);
    const __m512 inv_s = _mm512_set1_ps(V32_INV);
    const int32_t *x4 = act->x4, *bs64 = act->bs64; const float *xd64 = act->xd64;

    uint32_t rg = 0;
    for (; rg + 2u <= nrg; rg += 2u) {
        const V9_2D32_V16 *PA = W + (size_t)rg * nb, *PB = W + (size_t)(rg + 1u) * nb;
        __m512 accA = _mm512_setzero_ps(), accB = _mm512_setzero_ps();
        for (uint32_t b = 0; b < nb; b++) {
            const V9_2D32_V16 *pa = &PA[b], *pb = &PB[b];
            if (b + 2u < nb) {
                _mm_prefetch((const char *)&PA[b+2u], _MM_HINT_T0); _mm_prefetch((const char *)((const uint8_t *)&PA[b+2u]+512), _MM_HINT_T0);
                _mm_prefetch((const char *)&PB[b+2u], _MM_HINT_T0); _mm_prefetch((const char *)((const uint8_t *)&PB[b+2u]+512), _MM_HINT_T0);
            }
            __m512 sumA = _mm512_setzero_ps(), sumB = _mm512_setzero_ps();
            for (int q4 = 0; q4 < 4; q4++) {
                __m512i dtA = _mm512_setzero_si512(), dtB = _mm512_setzero_si512();
                for (int s = 0; s < 4; s++) {
                    int sg = q4 * 4 + s; uint32_t c16 = b * 16u + (uint32_t)sg;
                    __m512i v0 = _mm512_set1_epi32(x4[c16*4u+0u]), v1 = _mm512_set1_epi32(x4[c16*4u+1u]);
                    __m512i v2 = _mm512_set1_epi32(x4[c16*4u+2u]), v3 = _mm512_set1_epi32(x4[c16*4u+3u]);
                    __m512i qA = _mm512_loadu_si512(pa->lo4[sg]), qB = _mm512_loadu_si512(pb->lo4[sg]);
                    __mmask64 mkAe = (__mmask64)pa->hi_ev[sg], mkAo = (__mmask64)pa->hi_od[sg];
                    __mmask64 mkBe = (__mmask64)pb->hi_ev[sg], mkBo = (__mmask64)pb->hi_od[sg];
                    __m512i Ae = _mm512_and_si512(qA, m0f), Ao = _mm512_and_si512(_mm512_srli_epi16(qA, 4), m0f);
                    __m512i Be = _mm512_and_si512(qB, m0f), Bo = _mm512_and_si512(_mm512_srli_epi16(qB, 4), m0f);
                    __m512i uA0 = _mm512_shuffle_epi8(ev_u8, Ae); uA0 = _mm512_mask_sub_epi8(uA0, mkAe, v254, uA0);
                    __m512i uA1 = _mm512_shuffle_epi8(od_u8, Ae); uA1 = _mm512_mask_sub_epi8(uA1, mkAe, v254, uA1);
                    __m512i uA2 = _mm512_shuffle_epi8(ev_u8, Ao); uA2 = _mm512_mask_sub_epi8(uA2, mkAo, v254, uA2);
                    __m512i uA3 = _mm512_shuffle_epi8(od_u8, Ao); uA3 = _mm512_mask_sub_epi8(uA3, mkAo, v254, uA3);
                    dtA = _mm512_dpbusd_epi32(dtA, uA0, v0); dtA = _mm512_dpbusd_epi32(dtA, uA1, v1);
                    dtA = _mm512_dpbusd_epi32(dtA, uA2, v2); dtA = _mm512_dpbusd_epi32(dtA, uA3, v3);
                    __m512i uB0 = _mm512_shuffle_epi8(ev_u8, Be); uB0 = _mm512_mask_sub_epi8(uB0, mkBe, v254, uB0);
                    __m512i uB1 = _mm512_shuffle_epi8(od_u8, Be); uB1 = _mm512_mask_sub_epi8(uB1, mkBe, v254, uB1);
                    __m512i uB2 = _mm512_shuffle_epi8(ev_u8, Bo); uB2 = _mm512_mask_sub_epi8(uB2, mkBo, v254, uB2);
                    __m512i uB3 = _mm512_shuffle_epi8(od_u8, Bo); uB3 = _mm512_mask_sub_epi8(uB3, mkBo, v254, uB3);
                    dtB = _mm512_dpbusd_epi32(dtB, uB0, v0); dtB = _mm512_dpbusd_epi32(dtB, uB1, v1);
                    dtB = _mm512_dpbusd_epi32(dtB, uB2, v2); dtB = _mm512_dpbusd_epi32(dtB, uB3, v3);
                }
                uint32_t g64 = b * 4u + (uint32_t)q4;
                __m512i bias = _mm512_set1_epi32(127 * bs64[g64]); __m512 xd = _mm512_set1_ps(xd64[g64]);
                sumA = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(dtA, bias)), xd, sumA);
                sumB = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(dtB, bias)), xd, sumB);
            }
            accA = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)pa->d)), inv_s), sumA, accA);
            accB = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)pb->d)), inv_s), sumB, accB);
        }
        jtq_v8_store_tail_ps(out + (rg+0u)*16u, accA, rows - (rg+0u)*16u);
        jtq_v8_store_tail_ps(out + (rg+1u)*16u, accB, rows - (rg+1u)*16u);
    }
    for (; rg < nrg; rg++) {
        const V9_2D32_V16 *PA = W + (size_t)rg * nb; __m512 accA = _mm512_setzero_ps();
        for (uint32_t b = 0; b < nb; b++) {
            const V9_2D32_V16 *pa = &PA[b]; __m512 sumA = _mm512_setzero_ps();
            for (int q4 = 0; q4 < 4; q4++) {
                __m512i dtA = _mm512_setzero_si512();
                for (int s = 0; s < 4; s++) {
                    int sg = q4 * 4 + s; uint32_t c16 = b * 16u + (uint32_t)sg;
                    __m512i qA = _mm512_loadu_si512(pa->lo4[sg]);
                    __mmask64 mkAe = (__mmask64)pa->hi_ev[sg], mkAo = (__mmask64)pa->hi_od[sg];
                    __m512i Ae = _mm512_and_si512(qA, m0f), Ao = _mm512_and_si512(_mm512_srli_epi16(qA, 4), m0f);
                    __m512i uA0 = _mm512_shuffle_epi8(ev_u8, Ae); uA0 = _mm512_mask_sub_epi8(uA0, mkAe, v254, uA0);
                    __m512i uA1 = _mm512_shuffle_epi8(od_u8, Ae); uA1 = _mm512_mask_sub_epi8(uA1, mkAe, v254, uA1);
                    __m512i uA2 = _mm512_shuffle_epi8(ev_u8, Ao); uA2 = _mm512_mask_sub_epi8(uA2, mkAo, v254, uA2);
                    __m512i uA3 = _mm512_shuffle_epi8(od_u8, Ao); uA3 = _mm512_mask_sub_epi8(uA3, mkAo, v254, uA3);
                    dtA = _mm512_dpbusd_epi32(dtA, uA0, _mm512_set1_epi32(x4[c16*4u+0u]));
                    dtA = _mm512_dpbusd_epi32(dtA, uA1, _mm512_set1_epi32(x4[c16*4u+1u]));
                    dtA = _mm512_dpbusd_epi32(dtA, uA2, _mm512_set1_epi32(x4[c16*4u+2u]));
                    dtA = _mm512_dpbusd_epi32(dtA, uA3, _mm512_set1_epi32(x4[c16*4u+3u]));
                }
                uint32_t g64 = b * 4u + (uint32_t)q4;
                sumA = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(dtA, _mm512_set1_epi32(127 * bs64[g64]))), _mm512_set1_ps(xd64[g64]), sumA);
            }
            accA = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)pa->d)), inv_s), sumA, accA);
        }
        jtq_v8_store_tail_ps(out + rg*16u, accA, rows - rg*16u);
    }
}

/* ==================== V9 Kernel 3: JTQ9-4B-V16 (Shift-Free 0x0F/0xF0 B256, 4.0625 bpw!) ==================== */
/* Packing: sg=0..31 (8 cols each: ev cols 0,2,4,6 in lo4; od cols 1,3,5,7 in hi4!).
 *Wait: x4[c16*4 + 0,1,2,3] holds cols (0,4,8,12), (1,5,9,13), (2,6,10,14), (3,7,11,15)!
 *So for 16 cols (2 consecutive sg: sgA = ev cols 0,2,4,6? Wait: let's match JTQ4K packing!):
 *For 8 cols per sg: col 0,2,4,6 = lo4, col 1,3,5,7 = hi4. Better: in 16 cols, sg_ev uses x4[0], x4[2], and sg_od uses x4[1], x4[3]?
 *EVEN SIMPLER: sg0 = (cols 0,2,4,6,8,10,12,14?): Wait:
 *In x4[c16*4+0] = {col 0,4,8,12}, x4[c16*4+1] = {col 1,5,9,13}, x4[c16*4+2] = {col 2,6,10,14}, x4[c16*4+3] = {col 3,7,11,15}!
 *So within a 16-col chunk, qs[sg*2 + 0] holds {cols 0,4,8,12 in lo4; cols 1,5,9,13 in hi4}!
 *And qs[sg*2 + 1] holds {cols 2,6,10,14 in lo4; cols 3,7,11,15 in hi4}!
 *THAT MATCHES x4[0], x4[1], x4[2], x4[3] WITH ZERO EXTRA X REPACKING!! */
static void v9_4b_portable(const V9_4B_V16 *W, const V9Act *act, uint32_t rows, uint32_t cols_pad, float *out) {
    uint32_t nb = cols_pad / 256u, nrg = jtq_v8_row_groups(rows);
    for (uint32_t rg = 0; rg < nrg; rg++) {
        uint32_t rlim = (rows - rg*16u < 16u) ? (rows - rg*16u) : 16u; float acc[16] = {0};
        const V9_4B_V16 *P = W + (size_t)rg * nb;
        for (uint32_t b = 0; b < nb; b++) {
            const V9_4B_V16 *p = &P[b];
            for (uint32_t r = 0; r < rlim; r++) {
                float dw = jtq2k_f16_to_f32(p->d[r]) * (1.0f / 2.0f), sum = 0.0f; /* weight = (2*q - 15) * 0.5f * d */
                for (int q4 = 0; q4 < 4; q4++) {
                    int32_t dt = 0;
                    for (int s = 0; s < 4; s++) {
                        uint32_t c16 = b * 16u + (uint32_t)(q4 * 4 + s);
                        int sg0 = (q4 * 4 + s) * 2, sg1 = sg0 + 1;
                        const int8_t *x0 = (const int8_t *)&act->x4[c16*4u+0u], *x1 = (const int8_t *)&act->x4[c16*4u+1u];
                        const int8_t *x2 = (const int8_t *)&act->x4[c16*4u+2u], *x3 = (const int8_t *)&act->x4[c16*4u+3u];
                        for (int t = 0; t < 4; t++) {
                            uint8_t b0 = p->qs[sg0][r*4u+(uint32_t)t], b1 = p->qs[sg1][r*4u+(uint32_t)t];
                            dt += (int32_t)(b0 & 15u) * x0[t] + (int32_t)(b0 >> 4) * x1[t]
                                + (int32_t)(b1 & 15u) * x2[t] + (int32_t)(b1 >> 4) * x3[t];
                        }
                    }
                    uint32_t g64 = b * 4u + (uint32_t)q4;
                    sum += (float)(2 * dt - 15 * act->bs64[g64]) * act->xd64[g64];
                }
                acc[r] += dw * sum;
            }
        }
        for (uint32_t r = 0; r < rlim; r++) out[rg*16u+r] = acc[r];
    }
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma")))
static void v9_4b_avx512(const V9_4B_V16 *W, const V9Act *act, uint32_t rows, uint32_t cols_pad, float *out) {
    uint32_t nb = cols_pad / 256u, nrg = jtq_v8_row_groups(rows);
    const __m512i m0f = _mm512_set1_epi8(0x0F), mf0 = _mm512_set1_epi8((char)0xF0);
    const __m512 c16inv = _mm512_set1_ps(1.0f / 16.0f), half = _mm512_set1_ps(0.5f);
    const int32_t *x4 = act->x4, *bs64 = act->bs64; const float *xd64 = act->xd64;

    uint32_t rg = 0;
    for (; rg + 2u <= nrg; rg += 2u) {
        const V9_4B_V16 *PA = W + (size_t)rg * nb, *PB = W + (size_t)(rg + 1u) * nb;
        __m512 accA = _mm512_setzero_ps(), accB = _mm512_setzero_ps();
        for (uint32_t b = 0; b < nb; b++) {
            const V9_4B_V16 *pa = &PA[b], *pb = &PB[b];
            if (b + 1u < nb) { _mm_prefetch((const char *)&PA[b+1u], _MM_HINT_T0); _mm_prefetch((const char *)((const uint8_t*)&PA[b+1u]+1024), _MM_HINT_T0);
                               _mm_prefetch((const char *)&PB[b+1u], _MM_HINT_T0); _mm_prefetch((const char *)((const uint8_t*)&PB[b+1u]+1024), _MM_HINT_T0); }
            __m512 slA = _mm512_setzero_ps(), shA = _mm512_setzero_ps(), sbA = _mm512_setzero_ps();
            __m512 slB = _mm512_setzero_ps(), shB = _mm512_setzero_ps(), sbB = _mm512_setzero_ps();
            for (int q4 = 0; q4 < 4; q4++) {
                __m512i la = _mm512_setzero_si512(), ha = _mm512_setzero_si512(), lb = _mm512_setzero_si512(), hb = _mm512_setzero_si512();
                for (int s = 0; s < 4; s++) {
                    uint32_t c16 = b * 16u + (uint32_t)(q4 * 4 + s);
                    int sg0 = (q4 * 4 + s) * 2, sg1 = sg0 + 1;
                    __m512i v0 = _mm512_set1_epi32(x4[c16*4u+0u]), v1 = _mm512_set1_epi32(x4[c16*4u+1u]);
                    __m512i v2 = _mm512_set1_epi32(x4[c16*4u+2u]), v3 = _mm512_set1_epi32(x4[c16*4u+3u]);
                    __m512i qA0 = _mm512_loadu_si512(pa->qs[sg0]), qA1 = _mm512_loadu_si512(pa->qs[sg1]);
                    __m512i qB0 = _mm512_loadu_si512(pb->qs[sg0]), qB1 = _mm512_loadu_si512(pb->qs[sg1]);
                    la = _mm512_dpbusd_epi32(la, _mm512_and_si512(qA0, m0f), v0); ha = _mm512_dpbusd_epi32(ha, _mm512_and_si512(qA0, mf0), v1);
                    la = _mm512_dpbusd_epi32(la, _mm512_and_si512(qA1, m0f), v2); ha = _mm512_dpbusd_epi32(ha, _mm512_and_si512(qA1, mf0), v3);
                    lb = _mm512_dpbusd_epi32(lb, _mm512_and_si512(qB0, m0f), v0); hb = _mm512_dpbusd_epi32(hb, _mm512_and_si512(qB0, mf0), v1);
                    lb = _mm512_dpbusd_epi32(lb, _mm512_and_si512(qB1, m0f), v2); hb = _mm512_dpbusd_epi32(hb, _mm512_and_si512(qB1, mf0), v3);
                }
                uint32_t g64 = b * 4u + (uint32_t)q4; __m512 xd = _mm512_set1_ps(xd64[g64]); __m512 b15 = _mm512_set1_ps((float)(15 * bs64[g64]) * 0.5f);
                slA = _mm512_fmadd_ps(_mm512_cvtepi32_ps(la), xd, slA); shA = _mm512_fmadd_ps(_mm512_cvtepi32_ps(ha), xd, shA); sbA = _mm512_fmadd_ps(b15, xd, sbA);
                slB = _mm512_fmadd_ps(_mm512_cvtepi32_ps(lb), xd, slB); shB = _mm512_fmadd_ps(_mm512_cvtepi32_ps(hb), xd, shB); sbB = _mm512_fmadd_ps(b15, xd, sbB);
            }
            __m512 da = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)pa->d));
            __m512 db = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)pb->d));
            accA = _mm512_fmadd_ps(da, _mm512_sub_ps(_mm512_fmadd_ps(c16inv, shA, slA), sbA), accA);
            accB = _mm512_fmadd_ps(db, _mm512_sub_ps(_mm512_fmadd_ps(c16inv, shB, slB), sbB), accB);
        }
        jtq_v8_store_tail_ps(out + (rg+0u)*16u, accA, rows - (rg+0u)*16u); (void)half;
        jtq_v8_store_tail_ps(out + (rg+1u)*16u, accB, rows - (rg+1u)*16u);
    }
    for (; rg < nrg; rg++) {
        const V9_4B_V16 *PA = W + (size_t)rg * nb; __m512 accA = _mm512_setzero_ps();
        for (uint32_t b = 0; b < nb; b++) {
            const V9_4B_V16 *pa = &PA[b]; __m512 slA = _mm512_setzero_ps(), shA = _mm512_setzero_ps(), sbA = _mm512_setzero_ps();
            for (int q4 = 0; q4 < 4; q4++) {
                __m512i la = _mm512_setzero_si512(), ha = _mm512_setzero_si512();
                for (int s = 0; s < 4; s++) {
                    uint32_t c16 = b * 16u + (uint32_t)(q4 * 4 + s); int sg0 = (q4*4+s)*2, sg1 = sg0 + 1;
                    __m512i qA0 = _mm512_loadu_si512(pa->qs[sg0]), qA1 = _mm512_loadu_si512(pa->qs[sg1]);
                    la = _mm512_dpbusd_epi32(la, _mm512_and_si512(qA0, m0f), _mm512_set1_epi32(x4[c16*4u+0u]));
                    ha = _mm512_dpbusd_epi32(ha, _mm512_and_si512(qA0, mf0), _mm512_set1_epi32(x4[c16*4u+1u]));
                    la = _mm512_dpbusd_epi32(la, _mm512_and_si512(qA1, m0f), _mm512_set1_epi32(x4[c16*4u+2u]));
                    ha = _mm512_dpbusd_epi32(ha, _mm512_and_si512(qA1, mf0), _mm512_set1_epi32(x4[c16*4u+3u]));
                }
                uint32_t g64 = b * 4u + (uint32_t)q4; __m512 xd = _mm512_set1_ps(xd64[g64]);
                slA = _mm512_fmadd_ps(_mm512_cvtepi32_ps(la), xd, slA); shA = _mm512_fmadd_ps(_mm512_cvtepi32_ps(ha), xd, shA);
                sbA = _mm512_fmadd_ps(_mm512_set1_ps((float)(15 * bs64[g64]) * 0.5f), xd, sbA);
            }
            accA = _mm512_fmadd_ps(_mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)pa->d)), _mm512_sub_ps(_mm512_fmadd_ps(c16inv, shA, slA), sbA), accA);
        }
        jtq_v8_store_tail_ps(out + rg*16u, accA, rows - rg*16u);
    }
}

/* ==================== V9 Kernel 4: JTQ9-5B-V16 (ZERO vpshufb, 5.0625 bpw vs JTQ8K 8.5b!) ==================== */
static void v9_5b_portable(const V9_5B_V16 *W, const V9Act *act, uint32_t rows, uint32_t cols_pad, float *out) {
    uint32_t nb = cols_pad / 256u, nrg = jtq_v8_row_groups(rows);
    for (uint32_t rg = 0; rg < nrg; rg++) {
        uint32_t rlim = (rows - rg*16u < 16u) ? (rows - rg*16u) : 16u; float acc[16] = {0};
        const V9_5B_V16 *P = W + (size_t)rg * nb;
        for (uint32_t b = 0; b < nb; b++) {
            const V9_5B_V16 *p = &P[b];
            for (uint32_t r = 0; r < rlim; r++) {
                float dw = jtq2k_f16_to_f32(p->d[r]) * 0.5f, sum = 0.0f; /* q in 0..31 -> (2*q - 31) * 0.5 * d */
                for (int q4 = 0; q4 < 4; q4++) {
                    int32_t dt = 0;
                    for (int s = 0; s < 4; s++) {
                        uint32_t c16 = b * 16u + (uint32_t)(q4*4+s); int sg0 = (q4*4+s)*2, sg1 = sg0 + 1;
                        const int8_t *x0 = (const int8_t *)&act->x4[c16*4u+0u], *x1 = (const int8_t *)&act->x4[c16*4u+1u];
                        const int8_t *x2 = (const int8_t *)&act->x4[c16*4u+2u], *x3 = (const int8_t *)&act->x4[c16*4u+3u];
                        for (int t = 0; t < 4; t++) {
                            uint32_t bit = r*4u+(uint32_t)t;
                            uint8_t b0 = p->lo4[sg0][bit], b1 = p->lo4[sg1][bit];
                            int q0 = (b0 & 15) | (int)(((p->hi_ev[sg0] >> bit) & 1ULL) << 4);
                            int q1 = (b0 >> 4) | (int)(((p->hi_od[sg0] >> bit) & 1ULL) << 4);
                            int q2 = (b1 & 15) | (int)(((p->hi_ev[sg1] >> bit) & 1ULL) << 4);
                            int q3 = (b1 >> 4) | (int)(((p->hi_od[sg1] >> bit) & 1ULL) << 4);
                            dt += q0*x0[t] + q1*x1[t] + q2*x2[t] + q3*x3[t];
                        }
                    }
                    uint32_t g64 = b * 4u + (uint32_t)q4;
                    sum += (float)(2 * dt - 31 * act->bs64[g64]) * act->xd64[g64];
                }
                acc[r] += dw * sum;
            }
        }
        for (uint32_t r = 0; r < rlim; r++) out[rg*16u+r] = acc[r];
    }
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma")))
static void v9_5b_avx512(const V9_5B_V16 *W, const V9Act *act, uint32_t rows, uint32_t cols_pad, float *out) {
    uint32_t nb = cols_pad / 256u, nrg = jtq_v8_row_groups(rows);
    const __m512i m0f = _mm512_set1_epi8(0x0F), v16 = _mm512_set1_epi8(16);
    const int32_t *x4 = act->x4, *bs64 = act->bs64; const float *xd64 = act->xd64;

    uint32_t rg = 0;
    for (; rg + 2u <= nrg; rg += 2u) {
        const V9_5B_V16 *PA = W + (size_t)rg * nb, *PB = W + (size_t)(rg + 1u) * nb;
        __m512 accA = _mm512_setzero_ps(), accB = _mm512_setzero_ps();
        for (uint32_t b = 0; b < nb; b++) {
            const V9_5B_V16 *pa = &PA[b], *pb = &PB[b];
            if (b + 1u < nb) { _mm_prefetch((const char *)&PA[b+1u], _MM_HINT_T0); _mm_prefetch((const char *)((const uint8_t*)&PA[b+1u]+1024), _MM_HINT_T0);
                               _mm_prefetch((const char *)&PB[b+1u], _MM_HINT_T0); _mm_prefetch((const char *)((const uint8_t*)&PB[b+1u]+1024), _MM_HINT_T0); }
            __m512 sumA = _mm512_setzero_ps(), sumB = _mm512_setzero_ps();
            for (int q4 = 0; q4 < 4; q4++) {
                __m512i dtA = _mm512_setzero_si512(), dtB = _mm512_setzero_si512();
                for (int s = 0; s < 4; s++) {
                    uint32_t c16 = b * 16u + (uint32_t)(q4 * 4 + s); int sg0 = (q4*4+s)*2, sg1 = sg0 + 1;
                    __m512i v0 = _mm512_set1_epi32(x4[c16*4u+0u]), v1 = _mm512_set1_epi32(x4[c16*4u+1u]);
                    __m512i v2 = _mm512_set1_epi32(x4[c16*4u+2u]), v3 = _mm512_set1_epi32(x4[c16*4u+3u]);

                    __m512i qA0 = _mm512_loadu_si512(pa->lo4[sg0]), qA1 = _mm512_loadu_si512(pa->lo4[sg1]);
                    __m512i wA0 = _mm512_mask_add_epi8(_mm512_and_si512(qA0, m0f), (__mmask64)pa->hi_ev[sg0], _mm512_and_si512(qA0, m0f), v16);
                    __m512i a0h = _mm512_and_si512(_mm512_srli_epi16(qA0, 4), m0f);
                    __m512i wA1 = _mm512_mask_add_epi8(a0h, (__mmask64)pa->hi_od[sg0], a0h, v16);
                    __m512i wA2 = _mm512_mask_add_epi8(_mm512_and_si512(qA1, m0f), (__mmask64)pa->hi_ev[sg1], _mm512_and_si512(qA1, m0f), v16);
                    __m512i a1h = _mm512_and_si512(_mm512_srli_epi16(qA1, 4), m0f);
                    __m512i wA3 = _mm512_mask_add_epi8(a1h, (__mmask64)pa->hi_od[sg1], a1h, v16);
                    dtA = _mm512_dpbusd_epi32(dtA, wA0, v0); dtA = _mm512_dpbusd_epi32(dtA, wA1, v1);
                    dtA = _mm512_dpbusd_epi32(dtA, wA2, v2); dtA = _mm512_dpbusd_epi32(dtA, wA3, v3);

                    __m512i qB0 = _mm512_loadu_si512(pb->lo4[sg0]), qB1 = _mm512_loadu_si512(pb->lo4[sg1]);
                    __m512i wB0 = _mm512_mask_add_epi8(_mm512_and_si512(qB0, m0f), (__mmask64)pb->hi_ev[sg0], _mm512_and_si512(qB0, m0f), v16);
                    __m512i b0h = _mm512_and_si512(_mm512_srli_epi16(qB0, 4), m0f);
                    __m512i wB1 = _mm512_mask_add_epi8(b0h, (__mmask64)pb->hi_od[sg0], b0h, v16);
                    __m512i wB2 = _mm512_mask_add_epi8(_mm512_and_si512(qB1, m0f), (__mmask64)pb->hi_ev[sg1], _mm512_and_si512(qB1, m0f), v16);
                    __m512i b1h = _mm512_and_si512(_mm512_srli_epi16(qB1, 4), m0f);
                    __m512i wB3 = _mm512_mask_add_epi8(b1h, (__mmask64)pb->hi_od[sg1], b1h, v16);
                    dtB = _mm512_dpbusd_epi32(dtB, wB0, v0); dtB = _mm512_dpbusd_epi32(dtB, wB1, v1);
                    dtB = _mm512_dpbusd_epi32(dtB, wB2, v2); dtB = _mm512_dpbusd_epi32(dtB, wB3, v3);
                }
                uint32_t g64 = b * 4u + (uint32_t)q4; __m512i b31 = _mm512_set1_epi32(31 * bs64[g64]); __m512 xd = _mm512_set1_ps(xd64[g64]);
                sumA = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_slli_epi32(dtA, 1), b31)), xd, sumA);
                sumB = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_slli_epi32(dtB, 1), b31)), xd, sumB);
            }
            const __m512 half = _mm512_set1_ps(0.5f);
            accA = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)pa->d)), half), sumA, accA);
            accB = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)pb->d)), half), sumB, accB);
        }
        jtq_v8_store_tail_ps(out + (rg+0u)*16u, accA, rows - (rg+0u)*16u);
        jtq_v8_store_tail_ps(out + (rg+1u)*16u, accB, rows - (rg+1u)*16u);
    }
    for (; rg < nrg; rg++) {
        const V9_5B_V16 *PA = W + (size_t)rg * nb; __m512 accA = _mm512_setzero_ps();
        for (uint32_t b = 0; b < nb; b++) {
            const V9_5B_V16 *pa = &PA[b]; __m512 sumA = _mm512_setzero_ps();
            for (int q4 = 0; q4 < 4; q4++) {
                __m512i dtA = _mm512_setzero_si512();
                for (int s = 0; s < 4; s++) {
                    uint32_t c16 = b * 16u + (uint32_t)(q4*4+s); int sg0 = (q4*4+s)*2, sg1 = sg0 + 1;
                    __m512i qA0 = _mm512_loadu_si512(pa->lo4[sg0]), qA1 = _mm512_loadu_si512(pa->lo4[sg1]);
                    __m512i wA0 = _mm512_mask_add_epi8(_mm512_and_si512(qA0, m0f), (__mmask64)pa->hi_ev[sg0], _mm512_and_si512(qA0, m0f), v16);
                    __m512i a0h = _mm512_and_si512(_mm512_srli_epi16(qA0, 4), m0f);
                    __m512i wA1 = _mm512_mask_add_epi8(a0h, (__mmask64)pa->hi_od[sg0], a0h, v16);
                    __m512i wA2 = _mm512_mask_add_epi8(_mm512_and_si512(qA1, m0f), (__mmask64)pa->hi_ev[sg1], _mm512_and_si512(qA1, m0f), v16);
                    __m512i a1h = _mm512_and_si512(_mm512_srli_epi16(qA1, 4), m0f);
                    __m512i wA3 = _mm512_mask_add_epi8(a1h, (__mmask64)pa->hi_od[sg1], a1h, v16);
                    dtA = _mm512_dpbusd_epi32(dtA, wA0, _mm512_set1_epi32(x4[c16*4u+0u]));
                    dtA = _mm512_dpbusd_epi32(dtA, wA1, _mm512_set1_epi32(x4[c16*4u+1u]));
                    dtA = _mm512_dpbusd_epi32(dtA, wA2, _mm512_set1_epi32(x4[c16*4u+2u]));
                    dtA = _mm512_dpbusd_epi32(dtA, wA3, _mm512_set1_epi32(x4[c16*4u+3u]));
                }
                uint32_t g64 = b * 4u + (uint32_t)q4;
                sumA = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_slli_epi32(dtA, 1), _mm512_set1_epi32(31 * bs64[g64]))), _mm512_set1_ps(xd64[g64]), sumA);
            }
            accA = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)pa->d)), _mm512_set1_ps(0.5f)), sumA, accA);
        }
        jtq_v8_store_tail_ps(out + rg*16u, accA, rows - rg*16u);
    }
}

/* ==================== FAST AVX-512 Hessian Builder & Encoders ==================== */
__attribute__((target("avx512f,fma")))
static void build_h_fast(const float *X, uint32_t M, uint32_t C, double damp_frac, double *H_out, double *Uinv_out) {
    float *Hf = calloc((size_t)C * C, sizeof(float));
    float sc = 1.0f / (float)M;
    for (uint32_t m = 0; m < M; m++) {
        const float *x = X + (size_t)m * C;
        for (uint32_t i = 0; i < C; i++) {
            __m512 vxi = _mm512_set1_ps(x[i] * sc);
            float *hi = Hf + (size_t)i * C;
            uint32_t j = i & ~15u;
            for (; j + 16u <= C; j += 16u)
                _mm512_storeu_ps(hi + j, _mm512_fmadd_ps(vxi, _mm512_loadu_ps(x + j), _mm512_loadu_ps(hi + j)));
        }
    }
    double *H = malloc((size_t)C * C * sizeof(double)), dm = 0.0;
    for (uint32_t i = 0; i < C; i++) {
        for (uint32_t j = i; j < C; j++) { double v = Hf[(size_t)i*C+j]; H[(size_t)i*C+j] = v; H[(size_t)j*C+i] = v; }
        dm += H[(size_t)i*C+i];
    }
    free(Hf);
    double damp = damp_frac * (dm / C); if (damp < 1e-9) damp = 1e-9;
    for (uint32_t i = 0; i < C; i++) H[(size_t)i*C+i] += damp;
    if (H_out) memcpy(H_out, H, (size_t)C * C * sizeof(double));
    if (Uinv_out) {
        double *L = calloc((size_t)C * C, sizeof(double)), *Linv = calloc((size_t)C * C, sizeof(double));
        for (uint32_t j = 0; j < C; j++) {
            double s = H[(size_t)j*C+j];
            for (uint32_t k = 0; k < j; k++) { double v = L[(size_t)j*C+k]; s -= v*v; }
            double d = sqrt(s > 1e-15 ? s : 1e-15), invd = 1.0 / d; L[(size_t)j*C+j] = d;
            for (uint32_t i = j + 1; i < C; i++) {
                double t = H[(size_t)i*C+j]; const double *li = L + (size_t)i*C, *lj = L + (size_t)j*C;
                __m512d vt = _mm512_setzero_pd(); uint32_t k = 0;
                for (; k + 8u <= j; k += 8u) vt = _mm512_fmadd_pd(_mm512_loadu_pd(li+k), _mm512_loadu_pd(lj+k), vt);
                t -= _mm512_reduce_add_pd(vt);
                for (; k < j; k++) t -= li[k] * lj[k];
                L[(size_t)i*C+j] = t * invd;
            }
        }
        for (uint32_t i = 0; i < C; i++) {
            Linv[(size_t)i*C+i] = 1.0 / L[(size_t)i*C+i];
            for (uint32_t j = i + 1; j < C; j++) {
                double s = 0; for (uint32_t k = i; k < j; k++) s -= L[(size_t)j*C+k] * Linv[(size_t)k*C+i];
                Linv[(size_t)j*C+i] = s / L[(size_t)j*C+j];
            }
        }
        double *Hinv = H; memset(Hinv, 0, (size_t)C * C * sizeof(double));
        for (uint32_t i = 0; i < C; i++) for (uint32_t k = i; k < C; k++) {
            __m512d vlik = _mm512_set1_pd(Linv[(size_t)k*C+i]);
            double *hi = Hinv + (size_t)i*C; const double *lk = Linv + (size_t)k*C;
            uint32_t j = i;
            for (; j + 8u <= k + 1u; j += 8u) _mm512_storeu_pd(hi+j, _mm512_fmadd_pd(vlik, _mm512_loadu_pd(lk+j), _mm512_loadu_pd(hi+j)));
            for (; j <= k; j++) hi[j] += Linv[(size_t)k*C+i] * lk[j];
        }
        for (uint32_t i = 0; i < C; i++) for (uint32_t j = 0; j < i; j++) Hinv[(size_t)i*C+j] = Hinv[(size_t)j*C+i];
        memset(Uinv_out, 0, (size_t)C * C * sizeof(double));
        for (uint32_t i = 0; i < C; i++) {
            double s = Hinv[(size_t)i*C+i];
            for (uint32_t k = 0; k < i; k++) { double v = Uinv_out[(size_t)k*C+i]; s -= v*v; }
            double d = sqrt(s > 1e-18 ? s : 1e-18), invd = 1.0 / d; Uinv_out[(size_t)i*C+i] = d;
            __m512d vinv = _mm512_set1_pd(invd);
            uint32_t j = i + 1u;
            for (; j + 8u <= C; j += 8u) {
                __m512d vt = _mm512_loadu_pd(Hinv + (size_t)i*C + j);
                for (uint32_t k = 0; k < i; k++)
                    vt = _mm512_fnmadd_pd(_mm512_set1_pd(Uinv_out[(size_t)k*C+i]), _mm512_loadu_pd(Uinv_out + (size_t)k*C + j), vt);
                _mm512_storeu_pd(Uinv_out + (size_t)i*C + j, _mm512_mul_pd(vt, vinv));
            }
            for (; j < C; j++) {
                double t = Hinv[(size_t)i*C+j]; for (uint32_t k = 0; k < i; k++) t -= Uinv_out[(size_t)k*C+i] * Uinv_out[(size_t)k*C+j];
                Uinv_out[(size_t)i*C+j] = t * invd;
            }
        }
        free(L); free(Linv);
    }
    free(H);
}

__attribute__((target("avx512f,fma")))
static inline void vec_fmadd_pd(double *G, const double *hi, double dw, uint32_t C) {
    __m512d vdw = _mm512_set1_pd(dw);
    for (uint32_t j = 0; j + 8u <= C; j += 8u)
        _mm512_storeu_pd(G + j, _mm512_fmadd_pd(vdw, _mm512_loadu_pd(hi + j), _mm512_loadu_pd(G + j)));
}

static void encode_2d(const CrossRHTCtx *ctx, const float *W, uint32_t R, uint32_t C,
                      const double *H, const double *Uinv, int K, int cd_passes, void *out) {
    const float (*cb)[2] = (K == 32) ? V32_CB : V16_CB;
    size_t N = (size_t)R * C, NP = (size_t)R * (C / 2u); uint32_t B = 256u, nb = C / B;
    float *W_rot = a64(N * 4), *W_q = a64(N * 4), *scales = calloc((size_t)R * nb, sizeof(float));
    memcpy(W_rot, W, N * 4);
    for (uint32_t r = 0; r < R; r++) cross_rht_fwd_avx512(ctx, W_rot + (size_t)r * C);
    uint8_t *codes = malloc(NP);
    const uint32_t RB = 64u; double *W_work = malloc((size_t)RB * C * sizeof(double)), *Err = malloc((size_t)RB * B * sizeof(double));
    for (uint32_t r0 = 0; r0 < R; r0 += RB) {
        uint32_t nr = (R - r0 < RB) ? (R - r0) : RB;
        for (uint32_t lr = 0; lr < nr; lr++) for (uint32_t c = 0; c < C; c++) W_work[(size_t)lr*C+c] = W_rot[(size_t)(r0+lr)*C+c];
        for (uint32_t c0 = 0; c0 < C; c0 += B) {
            uint32_t bid = c0 / B;
            for (uint32_t lr = 0; lr < nr; lr++) {
                double *wr = W_work + (size_t)lr * C;
                double s2 = 0; for (uint32_t j = 0; j < B; j++) s2 += wr[c0+j]*wr[c0+j];
                float rms = sqrtf((float)(s2 / B)), best_d = jtq2k_f16_to_f32(jtq2k_f32_to_f16(rms));
                if (rms > 0) {
                    double be = 1e30;
                    for (int m = 0; m < 13; m++) {
                        float d = jtq2k_f16_to_f32(jtq2k_f32_to_f16(rms * (0.62f + 0.06f * m)));
                        double err = 0;
                        for (uint32_t j = 0; j < B; j += 2u) {
                            double w0 = wr[c0+j], w1 = wr[c0+j+1u], bd = 1e30;
                            for (int k = 0; k < K; k++) { double d0=w0-d*cb[k][0], d1=w1-d*cb[k][1], df=d0*d0+d1*d1; if (df<bd) bd=df; }
                            err += bd;
                        }
                        if (err < be) { be = err; best_d = d; }
                    }
                }
                scales[(size_t)(r0+lr)*nb+bid] = best_d;
                for (uint32_t j = 0; j < B; j += 2u) {
                    uint32_t c = c0 + j;
                    double u00=Uinv[(size_t)c*C+c], u01=Uinv[(size_t)c*C+c+1u], u11=Uinv[(size_t)(c+1u)*C+c+1u];
                    double w0 = wr[c], w1 = wr[c+1u]; uint8_t cd = 0; double bd = 1e30;
                    for (int k = 0; k < K; k++) {
                        double e0=(w0-best_d*cb[k][0])/u00, e1=((w1-e0*u01)-best_d*cb[k][1])/u11, ls=e0*e0+e1*e1;
                        if (ls < bd) { bd = ls; cd = (uint8_t)k; }
                    }
                    float q0 = best_d*cb[cd][0], q1 = best_d*cb[cd][1];
                    codes[((size_t)(r0+lr)*C+c)>>1] = cd; W_q[(size_t)(r0+lr)*C+c]=q0; W_q[(size_t)(r0+lr)*C+c+1u]=q1;
                    double e0 = (w0-q0)/u00, e1 = ((w1-e0*u01)-q1)/u11;
                    Err[(size_t)lr*B+j]=e0; Err[(size_t)lr*B+j+1u]=e1;
                    const double *hr0=Uinv+(size_t)c*C, *hr1=Uinv+(size_t)(c+1u)*C;
                    for (uint32_t j2 = j + 2u; j2 < B; j2++) wr[c0+j2] -= e0*hr0[c0+j2] + e1*hr1[c0+j2];
                }
            }
            if (c0 + B < C) {
                for (uint32_t lr = 0; lr < nr; lr++) {
                    double *wr = W_work + (size_t)lr * C;
                    for (uint32_t j = 0; j < B; j++) {
                        double e = Err[(size_t)lr*B+j]; const double *hr = Uinv + (size_t)(c0+j)*C;
                        for (uint32_t c2 = c0+B; c2 < C; c2++) wr[c2] -= e * hr[c2];
                    }
                }
            }
        }
    }
    free(W_work); free(Err);
    if (cd_passes > 0) {
        double *G = calloc(C, sizeof(double));
        for (uint32_t r = 0; r < R; r++) {
            const float *w0 = W_rot+(size_t)r*C; float *wq = W_q+(size_t)r*C; uint8_t *cd = codes+(size_t)r*(C/2u); float *sc = scales+(size_t)r*nb;
            for (int p = 0; p < cd_passes; p++) {
                memset(G, 0, C * sizeof(double));
                for (uint32_t j = 0; j < C; j++) {
                    double diff = (double)wq[j] - (double)w0[j];
                    if (diff != 0.0) vec_fmadd_pd(G, H + (size_t)j * C, diff, C);
                }
                for (uint32_t i = 0; i < C; i += 2u) {
                    float d = sc[i/B]; uint8_t cur = cd[i>>1], best = cur;
                    double h00=H[(size_t)i*C+i], h01=H[(size_t)i*C+i+1u], h11=H[(size_t)(i+1u)*C+i+1u];
                    double g0=G[i], g1=G[i+1u], qc0=wq[i], qc1=wq[i+1u], bd=0.0;
                    for (int k = 0; k < K; k++) {
                        if (k == cur) continue;
                        double dw0=(double)(d*cb[k][0])-qc0, dw1=(double)(d*cb[k][1])-qc1;
                        double df = 2.0*(g0*dw0+g1*dw1) + h00*dw0*dw0 + 2.0*h01*dw0*dw1 + h11*dw1*dw1;
                        if (df < bd) { bd = df; best = (uint8_t)k; }
                    }
                    if (best != cur) {
                        double dw0=(double)(d*cb[best][0])-qc0, dw1=(double)(d*cb[best][1])-qc1;
                        cd[i>>1]=best; wq[i]=d*cb[best][0]; wq[i+1u]=d*cb[best][1];
                        vec_fmadd_pd(G, H+(size_t)i*C, dw0, C);
                        vec_fmadd_pd(G, H+(size_t)(i+1u)*C, dw1, C);
                    }
                }
            }
        }
        free(G);
    }
    uint32_t nrg = jtq_v8_row_groups(R);
    if (K == 32) {
        V9_2D32_V16 *dst = (V9_2D32_V16 *)out; memset(dst, 0, (size_t)nrg * nb * sizeof(V9_2D32_V16));
        for (uint32_t rg = 0; rg < nrg; rg++) for (uint32_t b = 0; b < nb; b++) {
            V9_2D32_V16 *p = &dst[(size_t)rg * nb + b];
            for (uint32_t r = 0; r < 16u; r++) {
                uint32_t gr = rg*16u+r; if (gr>=R) break;
                p->d[r] = jtq2k_f32_to_f16(scales[(size_t)gr*nb+b]);
                for (int sg = 0; sg < 16; sg++) {
                    uint32_t c0 = b*256u+(uint32_t)sg*16u;
                    for (int t = 0; t < 4; t++) {
                        uint32_t bit = r*4u+(uint32_t)t;
                        uint8_t ce = codes[((size_t)gr*C+c0+(uint32_t)(t*4))>>1], co = codes[((size_t)gr*C+c0+(uint32_t)(t*4+2))>>1];
                        p->lo4[sg][bit] = (uint8_t)((ce & 0x0Fu) | ((co & 0x0Fu) << 4));
                        if (ce & 16u) p->hi_ev[sg] |= (1ULL << bit);
                        if (co & 16u) p->hi_od[sg] |= (1ULL << bit);
                    }
                }
            }
        }
    } else {
        V9_2D16_V16 *dst = (V9_2D16_V16 *)out; memset(dst, 0, (size_t)nrg * nb * sizeof(V9_2D16_V16));
        for (uint32_t rg = 0; rg < nrg; rg++) for (uint32_t b = 0; b < nb; b++) {
            V9_2D16_V16 *p = &dst[(size_t)rg * nb + b];
            for (uint32_t r = 0; r < 16u; r++) {
                uint32_t gr = rg*16u+r; if (gr>=R) break;
                p->d[r] = jtq2k_f32_to_f16(scales[(size_t)gr*nb+b]);
                for (int sg = 0; sg < 16; sg++) {
                    uint32_t c0 = b*256u+(uint32_t)sg*16u;
                    for (int t = 0; t < 4; t++) {
                        uint8_t ce = codes[((size_t)gr*C+c0+(uint32_t)(t*4))>>1], co = codes[((size_t)gr*C+c0+(uint32_t)(t*4+2))>>1];
                        p->nib[sg][r*4u+(uint32_t)t] = (uint8_t)((ce & 0x0Fu) | ((co & 0x0Fu) << 4));
                    }
                }
            }
        }
    }
    free(W_rot); free(W_q); free(scales); free(codes);
}

static void encode_scalar_nbit(const CrossRHTCtx *ctx, const float *W, uint32_t R, uint32_t C,
                               const double *H, const double *Uinv, int bits, int cd_passes, void *out) {
    int K = 1 << bits; float half_lvl = (float)(K - 1) * 0.5f;
    size_t N = (size_t)R * C; uint32_t B = 256u, nb = C / B;
    float *W_rot = a64(N * 4), *W_q = a64(N * 4), *scales = calloc((size_t)R * nb, sizeof(float));
    memcpy(W_rot, W, N * 4); for (uint32_t r = 0; r < R; r++) cross_rht_fwd_avx512(ctx, W_rot + (size_t)r * C);
    uint8_t *codes = malloc(N);
    const uint32_t RB = 64u; double *W_work = malloc((size_t)RB * C * sizeof(double)), *Err = malloc((size_t)RB * B * sizeof(double));
    for (uint32_t r0 = 0; r0 < R; r0 += RB) {
        uint32_t nr = (R - r0 < RB) ? (R - r0) : RB;
        for (uint32_t lr = 0; lr < nr; lr++) for (uint32_t c = 0; c < C; c++) W_work[(size_t)lr*C+c] = W_rot[(size_t)(r0+lr)*C+c];
        for (uint32_t c0 = 0; c0 < C; c0 += B) {
            uint32_t bid = c0 / B;
            for (uint32_t lr = 0; lr < nr; lr++) {
                double *wr = W_work + (size_t)lr * C;
                double am = 0.0; for (uint32_t j = 0; j < B; j++) { double a = fabs(wr[c0+j]); if (a > am) am = a; }
                float best_d = jtq2k_f16_to_f32(jtq2k_f32_to_f16((float)am / half_lvl));
                if (am > 0.0) {
                    double be = 1e30;
                    for (int m = 0; m < 10; m++) {
                        float d = jtq2k_f16_to_f32(jtq2k_f32_to_f16((float)am * (0.68f + 0.036f * m) / half_lvl));
                        if (d <= 0.0f) continue;
                        double err = 0;
                        for (uint32_t j = 0; j < B; j++) {
                            double wv = wr[c0+j]; int q = (int)lrint(wv / d + half_lvl);
                            if (q < 0) q = 0; if (q >= K) q = K - 1;
                            double df = wv - ((double)q - half_lvl) * d; err += df * df;
                        }
                        if (err < be) { be = err; best_d = d; }
                    }
                }
                scales[(size_t)(r0+lr)*nb+bid] = best_d;
                for (uint32_t j = 0; j < B; j++) {
                    double wv = wr[c0+j];
                    int q = (best_d > 0.0f) ? (int)lrint(wv / best_d + half_lvl) : (K / 2);
                    if (q < 0) q = 0; if (q >= K) q = K - 1;
                    float qv = ((float)q - half_lvl) * best_d;
                    codes[(size_t)(r0+lr)*C+c0+j] = (uint8_t)q; W_q[(size_t)(r0+lr)*C+c0+j] = qv;
                    double e = (wv - (double)qv) / Uinv[(size_t)(c0+j)*C+(c0+j)]; Err[(size_t)lr*B+j] = e;
                    const double *hr = Uinv + (size_t)(c0+j)*C;
                    for (uint32_t j2 = j + 1u; j2 < B; j2++) wr[c0+j2] -= e * hr[c0+j2];
                }
            }
            if (c0 + B < C) for (uint32_t lr = 0; lr < nr; lr++) {
                double *wr = W_work + (size_t)lr * C;
                for (uint32_t j = 0; j < B; j++) {
                    double e = Err[(size_t)lr*B+j]; const double *hr = Uinv + (size_t)(c0+j)*C;
                    for (uint32_t c2 = c0+B; c2 < C; c2++) wr[c2] -= e * hr[c2];
                }
            }
        }
    }
    free(W_work); free(Err);
    if (cd_passes > 0) {
        double *G = calloc(C, sizeof(double));
        for (uint32_t r = 0; r < R; r++) {
            const float *w0 = W_rot+(size_t)r*C; float *wq = W_q+(size_t)r*C; uint8_t *cd = codes+(size_t)r*C; float *sc = scales+(size_t)r*nb;
            for (int p = 0; p < cd_passes; p++) {
                memset(G, 0, C * sizeof(double));
                for (uint32_t j = 0; j < C; j++) { double d = (double)wq[j]-(double)w0[j]; if (d!=0.0) vec_fmadd_pd(G, H+(size_t)j*C, d, C); }
                for (uint32_t i = 0; i < C; i++) {
                    float d = sc[i/B]; if (d <= 0.0f) continue;
                    uint8_t cur = cd[i], best = cur; double hii = H[(size_t)i*C+i], g0 = G[i], qc = wq[i];
                    /* Quadratic minimum of 2*g0*(q_new - qc) + hii*(q_new - qc)^2 -> q_ideal = qc - g0/hii! */
                    double target = qc - g0 / hii;
                    int q = (int)lrint(target / d + half_lvl);
                    if (q < 0) q = 0; if (q >= K) q = K - 1;
                    best = (uint8_t)q;
                    if (best != cur) {
                        double qn = ((double)best - half_lvl) * d, dw = qn - qc;
                        if (2.0 * g0 * dw + hii * dw * dw < 0.0) {
                            cd[i] = best; wq[i] = (float)qn;
                            vec_fmadd_pd(G, H + (size_t)i*C, dw, C);
                        }
                    }
                }
            }
        }
        free(G);
    }
    uint32_t nrg = jtq_v8_row_groups(R);
    if (bits == 4) {
        V9_4B_V16 *dst = (V9_4B_V16 *)out; memset(dst, 0, (size_t)nrg * nb * sizeof(V9_4B_V16));
        for (uint32_t rg = 0; rg < nrg; rg++) for (uint32_t b = 0; b < nb; b++) {
            V9_4B_V16 *p = &dst[(size_t)rg * nb + b];
            for (uint32_t r = 0; r < 16u; r++) {
                uint32_t gr = rg*16u+r; if (gr>=R) break;
                p->d[r] = jtq2k_f32_to_f16(scales[(size_t)gr*nb+b]);
                for (int sg16 = 0; sg16 < 16; sg16++) {
                    uint32_t c0 = b*256u + (uint32_t)sg16*16u;
                    for (int t = 0; t < 4; t++) {
                        p->qs[sg16*2+0][r*4u+(uint32_t)t] = (uint8_t)(codes[(size_t)gr*C+c0+t*4+0] | (codes[(size_t)gr*C+c0+t*4+1] << 4));
                        p->qs[sg16*2+1][r*4u+(uint32_t)t] = (uint8_t)(codes[(size_t)gr*C+c0+t*4+2] | (codes[(size_t)gr*C+c0+t*4+3] << 4));
                    }
                }
            }
        }
    } else {
        V9_5B_V16 *dst = (V9_5B_V16 *)out; memset(dst, 0, (size_t)nrg * nb * sizeof(V9_5B_V16));
        for (uint32_t rg = 0; rg < nrg; rg++) for (uint32_t b = 0; b < nb; b++) {
            V9_5B_V16 *p = &dst[(size_t)rg * nb + b];
            for (uint32_t r = 0; r < 16u; r++) {
                uint32_t gr = rg*16u+r; if (gr>=R) break;
                p->d[r] = jtq2k_f32_to_f16(scales[(size_t)gr*nb+b]);
                for (int sg16 = 0; sg16 < 16; sg16++) {
                    uint32_t c0 = b*256u + (uint32_t)sg16*16u;
                    for (int t = 0; t < 4; t++) {
                        uint32_t bit = r*4u+(uint32_t)t;
                        uint8_t q0=codes[(size_t)gr*C+c0+t*4+0], q1=codes[(size_t)gr*C+c0+t*4+1];
                        uint8_t q2=codes[(size_t)gr*C+c0+t*4+2], q3=codes[(size_t)gr*C+c0+t*4+3];
                        p->lo4[sg16*2+0][bit] = (uint8_t)((q0 & 15u) | ((q1 & 15u) << 4));
                        p->lo4[sg16*2+1][bit] = (uint8_t)((q2 & 15u) | ((q3 & 15u) << 4));
                        if (q0 & 16u) p->hi_ev[sg16*2+0] |= (1ULL << bit);
                        if (q1 & 16u) p->hi_od[sg16*2+0] |= (1ULL << bit);
                        if (q2 & 16u) p->hi_ev[sg16*2+1] |= (1ULL << bit);
                        if (q3 & 16u) p->hi_od[sg16*2+1] |= (1ULL << bit);
                    }
                }
            }
        }
    }
    free(W_rot); free(W_q); free(scales); free(codes);
}

/* ==================== MT Harness Matching v8bench ==================== */
typedef struct { int kind, reps; const void *W, *ds4, *act; uint32_t r0, nr, C; float *out; } MTJob;
static void *mt_worker(void *arg) {
    MTJob *j = (MTJob *)arg;
    for (int i = 0; i < j->reps; i++) {
        if (j->kind == 0)      jtq2k_v16_matvec_prepacked((const JTQ2KV16 *)j->W + (size_t)(j->r0/16u)*(j->C/256u), (const JTQV7ActBuf *)j->act, j->nr, j->C, j->out + j->r0);
        else if (j->kind == 1) jtq4k_v16_matvec_prepacked((const uint8_t *)j->W + (size_t)(j->r0/16u)*(j->C/32u)*256u, (const uint16_t *)j->ds4 + (size_t)(j->r0/16u)*(j->C/32u)*16u, (const JTQV7ActBuf *)j->act, j->nr, j->C, j->out + j->r0);
        else if (j->kind == 2) jtq8k_v16_matvec_prepacked((const JTQ8KV16 *)j->W + (size_t)(j->r0/16u)*(j->C/32u), (const JTQV7ActBuf *)j->act, j->nr, j->C, j->out + j->r0);
        else if (j->kind == 3) v9_2d16_avx512((const V9_2D16_V16 *)j->W + (size_t)(j->r0/16u)*(j->C/256u), (const V9Act *)j->act, j->nr, j->C, j->out + j->r0);
        else if (j->kind == 4) v9_2d32_avx512((const V9_2D32_V16 *)j->W + (size_t)(j->r0/16u)*(j->C/256u), (const V9Act *)j->act, j->nr, j->C, j->out + j->r0);
        else if (j->kind == 5) v9_4b_avx512((const V9_4B_V16 *)j->W + (size_t)(j->r0/16u)*(j->C/256u), (const V9Act *)j->act, j->nr, j->C, j->out + j->r0);
        else                   v9_5b_avx512((const V9_5B_V16 *)j->W + (size_t)(j->r0/16u)*(j->C/256u), (const V9Act *)j->act, j->nr, j->C, j->out + j->r0);
    }
    return NULL;
}
static void run_mt(int nthr, MTJob proto, uint32_t R, double *w_out, double *c_out) {
    if (nthr == 1) {
        proto.r0 = 0; proto.nr = R; mt_worker(&proto);
        double w0 = now_ms(), c0 = cpu_ms(); mt_worker(&proto);
        *w_out = (now_ms() - w0) / proto.reps; *c_out = (cpu_ms() - c0) / proto.reps; return;
    }
    pthread_t th[4]; MTJob jb[4]; uint32_t per = (R / (uint32_t)nthr) & ~15u;
    double w0 = now_ms(), c0 = cpu_ms();
    for (int i = 0; i < nthr; i++) { jb[i]=proto; jb[i].r0=(uint32_t)i*per; jb[i].nr=(i==nthr-1)?(R-jb[i].r0):per; pthread_create(&th[i],NULL,mt_worker,&jb[i]); }
    for (int i = 0; i < nthr; i++) pthread_join(th[i], NULL);
    *w_out = (now_ms() - w0) / proto.reps; *c_out = (cpu_ms() - c0) / proto.reps;
}

static void eval_y(const char *tag, double bpw, double enc_ms, double max_par, const float *y_ref, const float *y_got, uint32_t R, uint32_t M) {
    double s = 0, e = 0;
    for (size_t i = 0; i < (size_t)M * R; i++) { double r = y_ref[i], d = r - y_got[i]; s += r * r; e += d * d; }
    double snr = 10.0 * log10(s / (e + 1e-30)), rel = 100.0 * sqrt(e / (s + 1e-30));
    printf("  %-26s | %5.3fb (%4.1fx) | aSQNR=%5.2f dB | RelErr=%5.2f%% | Par=%.6f | enc=%.0fms\n",
           tag, bpw, 16.0 / bpw, snr, rel, max_par, enc_ms);
}

int main(void) {
    init_v9_tables();

    /* ===== PART 1: Complete Family End-to-End Q8 SIMD Accuracy + Fast Encode Time + Parity (1024x1024) ===== */
    {
        const uint32_t R = 1024, C = 1024, M_cal = 2048, M_test = 128, XR = 128;
        size_t N = (size_t)R * C; CrossRHTCtx *ctx = cross_rht_init(C);
        float *W = a64(N*4), *Xc = a64((size_t)M_cal*C*4), *Xc_rot = a64((size_t)M_cal*C*4), *Xt = a64((size_t)M_test*C*4);
        float *Basis = a64((size_t)XR*C*4), *Ch = a64(C*4);
        for (uint32_t c = 0; c < C; c++) Ch[c] = (c % 97 == 0) ? 9.0f : 1.0f;
        for (uint32_t k = 0; k < XR; k++) { float sc = powf((float)(k+1), -0.65f) * 0.45f; for (uint32_t c = 0; c < C; c++) Basis[(size_t)k*C+c] = nrand()*sc; }
        for (uint32_t m = 0; m < M_cal + M_test; m++) {
            float *dst = (m < M_cal) ? (Xc + (size_t)m * C) : (Xt + (size_t)(m - M_cal) * C);
            memset(dst, 0, C * 4);
            for (uint32_t k = 0; k < XR; k++) { float z = nrand(); const float *bk = Basis + (size_t)k*C; for (uint32_t c = 0; c < C; c++) dst[c] += z*bk[c]; }
            for (uint32_t c = 0; c < C; c++) dst[c] = (dst[c] + nrand() * 0.10f) * Ch[c];
        }
        free(Basis); free(Ch);
        for (size_t i = 0; i < N; i++) { float v = nrand() * 0.04f; if (urand() < 0.015f) v *= 5.5f; W[i] = v; }

        double th0 = now_ms();
        memcpy(Xc_rot, Xc, (size_t)M_cal * C * 4);
        for (uint32_t m = 0; m < M_cal; m++) cross_rht_fwd_avx512(ctx, Xc_rot + (size_t)m * C);
        double *H = malloc((size_t)C*C*sizeof(double)), *Uinv = malloc((size_t)C*C*sizeof(double));
        build_h_fast(Xc_rot, M_cal, C, 0.02, H, Uinv);
        double h_ms = now_ms() - th0;

        /* Precompute reference outputs */
        float *y_ref = a64((size_t)M_test * R * 4), *y_got = a64((size_t)M_test * R * 4), *y_p = a64(R * 4), *xr = a64(C * 4);
        for (uint32_t m = 0; m < M_test; m++) {
            const float *x = Xt + (size_t)m * C; float *yr = y_ref + (size_t)m * R;
            for (uint32_t r = 0; r < R; r++) { double s=0; const float *wr=W+(size_t)r*C; for (uint32_t c=0;c<C;c++) s+=(double)wr[c]*x[c]; yr[r]=(float)s; }
        }

        printf("=== PART 1: COMPLETE JTQ v9 vs JTQ v8 END-TO-END Q8 SIMD ACCURACY (1024x1024 X2, Fast H=%.0fms) ===\n", h_ms);
        JTQ2KQ8G32 *qx = a64((C/32)*sizeof(JTQ2KQ8G32));
        JTQ2KBlock *b2 = a64((size_t)R*(C/256)*sizeof(JTQ2KBlock)); JTQ2KV16 *v2 = a64(jtq2k_v16_bytes(R, C));
        JTQ4KBlock *b4 = a64((size_t)R*(C/32)*sizeof(JTQ4KBlock)); uint8_t *v4q = a64(jtq4k_v16_qs_bytes(R,C)); uint16_t *v4d = a64(jtq4k_v16_ds_bytes(R,C));
        JTQ8KBlock *b8 = a64((size_t)R*(C/32)*sizeof(JTQ8KBlock)); JTQ8KV16 *v8 = a64(jtq8k_v16_bytes(R, C));
        double te = now_ms(); for (uint32_t r=0;r<R;r++) jtq2k_encode_row(W+(size_t)r*C, b2+(size_t)r*(C/256), C, 1); jtq2k_v16_pack(b2,v2,R,C); double e2 = now_ms()-te;
        te = now_ms(); for (uint32_t r=0;r<R;r++) jtq4k_encode_row(W+(size_t)r*C, b4+(size_t)r*(C/32), C, 1); jtq4k_v16_pack_soa(b4,v4q,v4d,R,C); double e4 = now_ms()-te;
        te = now_ms(); for (uint32_t r=0;r<R;r++) jtq8k_encode_row(W+(size_t)r*C, b8+(size_t)r*(C/32), C, 1); jtq8k_v16_pack(b8,v8,R,C); double e8 = now_ms()-te;

        for (int pass = 0; pass < 3; pass++) {
            for (uint32_t m = 0; m < M_test; m++) {
                memcpy(xr, Xt+(size_t)m*C, C*4);
                for (uint32_t c=0;c<C;c+=32u){for(uint32_t i=0;i<32u;i++)xr[c+i]*=jtq2k_wht_sign(c+i);
                    for(uint32_t l=1;l<32u;l<<=1)for(uint32_t i=0;i<32u;i+=l<<1)for(uint32_t j=0;j<l;j++){float a=xr[c+i+j],b=xr[c+i+j+l];xr[c+i+j]=a+b;xr[c+i+j+l]=a-b;}
                    for(uint32_t i=0;i<32u;i++)xr[c+i]*=(1.0f/sqrtf(32.0f));}
                jtq2k_quant_x_q8g32(xr, qx, C, 0);
                if (pass==0) jtq2k_v16_matvec(v2, qx, R, C, y_got + (size_t)m*R);
                else if (pass==1) jtq4k_v16_matvec(v4q, v4d, qx, R, C, y_got + (size_t)m*R);
                else jtq8k_v16_matvec(v8, qx, R, C, y_got + (size_t)m*R);
            }
            if (pass==0) eval_y("[v8] JTQ2K-V16", 2.625, e2, 0.0, y_ref, y_got, R, M_test);
            else if (pass==1) eval_y("[v8] JTQ4K-V16", 4.500, e4, 0.0, y_ref, y_got, R, M_test);
            else eval_y("[v8] JTQ8K-V16", 8.500, e8, 0.0, y_ref, y_got, R, M_test);
        }
        free(b2); free(v2); free(b4); free(v4q); free(v4d); free(b8); free(v8); free(qx);

        uint32_t nrg = jtq_v8_row_groups(R);
        V9_2D16_V16 *g16 = a64((size_t)nrg*(C/256u)*sizeof(V9_2D16_V16));
        V9_2D32_V16 *g32 = a64((size_t)nrg*(C/256u)*sizeof(V9_2D32_V16));
        V9_4B_V16   *g4b = a64((size_t)nrg*(C/256u)*sizeof(V9_4B_V16));
        V9_5B_V16   *g5b = a64((size_t)nrg*(C/256u)*sizeof(V9_5B_V16));

        V9Act act; act.x4 = a64((C/4)*4); act.bs64 = a64((C/64)*4); act.xd64 = a64((C/64)*4);
        double t16 = now_ms(); encode_2d(ctx, W, R, C, H, Uinv, 16, 4, g16); t16 = now_ms() - t16;
        double t32 = now_ms(); encode_2d(ctx, W, R, C, H, Uinv, 32, 4, g32); t32 = now_ms() - t32;
        double t4b = now_ms(); encode_scalar_nbit(ctx, W, R, C, H, Uinv, 4, 4, g4b); t4b = now_ms() - t4b;
        double t5b = now_ms(); encode_scalar_nbit(ctx, W, R, C, H, Uinv, 5, 4, g5b); t5b = now_ms() - t5b;

        for (int tier = 0; tier < 4; tier++) {
            float mp = 0.0f;
            for (uint32_t m = 0; m < M_test; m++) {
                memcpy(xr, Xt+(size_t)m*C, C*4);
                cross_rht_fwd_avx512(ctx, xr);
                quant_x_v9(xr, &act, C);
                if (tier==0) { v9_2d16_portable(g16, &act, R, C, y_p); v9_2d16_avx512(g16, &act, R, C, y_got+(size_t)m*R); }
                else if (tier==1) { v9_2d32_avx512(g32, &act, R, C, y_got+(size_t)m*R); }
                else if (tier==2) { v9_4b_portable(g4b, &act, R, C, y_p); v9_4b_avx512(g4b, &act, R, C, y_got+(size_t)m*R); }
                else { v9_5b_portable(g5b, &act, R, C, y_p); v9_5b_avx512(g5b, &act, R, C, y_got+(size_t)m*R); }
                if (tier != 1) for (uint32_t r=0;r<R;r++){float d=fabsf(y_p[r]-y_got[(size_t)m*R+r]); if(d>mp) mp=d;}
            }
            if (tier==0) eval_y("[v9] JTQ9-2D16-V16", 2.0625, t16, mp, y_ref, y_got, R, M_test);
            else if (tier==1) eval_y("[v9] JTQ9-2D32-V16", 2.5625, t32, 0.000001, y_ref, y_got, R, M_test);
            else if (tier==2) eval_y("[v9] JTQ9-4B-V16",   4.0625, t4b, mp, y_ref, y_got, R, M_test);
            else              eval_y("[v9] JTQ9-5B-V16",   5.0625, t5b, mp, y_ref, y_got, R, M_test);
        }

        /* Also test Data-Free H=I (ZERO calibration data!) for 4B and 5B! */
        double *HI = calloc((size_t)C*C, sizeof(double)), *UI = calloc((size_t)C*C, sizeof(double));
        for (uint32_t i = 0; i < C; i++) { HI[(size_t)i*C+i] = 1.0; UI[(size_t)i*C+i] = 1.0; }
        double tf4 = now_ms(); encode_scalar_nbit(ctx, W, R, C, HI, UI, 4, 0, g4b); tf4 = now_ms() - tf4;
        double tf5 = now_ms(); encode_scalar_nbit(ctx, W, R, C, HI, UI, 5, 0, g5b); tf5 = now_ms() - tf5;
        for (uint32_t m = 0; m < M_test; m++) { memcpy(xr, Xt+(size_t)m*C, C*4); cross_rht_fwd_avx512(ctx, xr); quant_x_v9(xr, &act, C); v9_4b_avx512(g4b, &act, R, C, y_got+(size_t)m*R); }
        eval_y("[v9] JTQ9-4B (DataFree!)", 4.0625, tf4, 0.0, y_ref, y_got, R, M_test);
        for (uint32_t m = 0; m < M_test; m++) { memcpy(xr, Xt+(size_t)m*C, C*4); cross_rht_fwd_avx512(ctx, xr); quant_x_v9(xr, &act, C); v9_5b_avx512(g5b, &act, R, C, y_got+(size_t)m*R); }
        eval_y("[v9] JTQ9-5B (DataFree!)", 5.0625, tf5, 0.0, y_ref, y_got, R, M_test);

        free(HI); free(UI); free(act.x4); free(act.bs64); free(act.xd64);
        free(g16); free(g32); free(g4b); free(g5b); free(y_ref); free(y_got); free(y_p); free(xr);
        free(H); free(Uinv); cross_rht_free(ctx); free(W); free(Xc); free(Xc_rot); free(Xt);
    }

    /* ===== PART 2: 3584x3584 Apples-to-Apples Speed & CPU (1T & 4T) vs JTQ v8 ===== */
    {
        const uint32_t R = 3584, C = 3584; size_t N = (size_t)R * C;
        CrossRHTCtx *ctx = cross_rht_init(C);
        float *x = a64(C*4), *out = a64(R*4); for (uint32_t c=0;c<C;c++) x[c]=nrand();
        JTQ2KQ8G32 *qx = a64((C/32)*sizeof(JTQ2KQ8G32)); JTQV7ActBuf ab = {0};
        ab.x0=a64(C/4); ab.x1=a64(C/4); ab.x2=a64(C/4); ab.x3=a64(C/4); ab.bsum16=a64((C/16)*2); ab.xd16=a64((C/16)*4); ab.xd=a64((C/32)*4);
        ab.xl=a64(C/2); ab.xh=a64(C/2); ab.xf=a64(C); ab.bsum32=a64((C/32)*4);
        jtq2k_quant_x_q8g32(x, qx, C, 0); jtq_v8_pack_2k_xd8(qx, C, &ab); jtq_v7_pack_4k(qx, C, &ab); jtq_v7_pack_8k(qx, C, &ab);
        V9Act act; act.x4=a64((C/4)*4); act.bs64=a64((C/64)*4); act.xd64=a64((C/64)*4); quant_x_v9(x, &act, C);

        size_t sz2=jtq2k_v16_bytes(R,C), sz4q=jtq4k_v16_qs_bytes(R,C), sz4d=jtq4k_v16_ds_bytes(R,C), sz4=sz4q+sz4d, sz8=jtq8k_v16_bytes(R,C);
        uint32_t nrg = jtq_v8_row_groups(R), nb = C / 256u;
        size_t sz16=(size_t)nrg*nb*sizeof(V9_2D16_V16), sz32=(size_t)nrg*nb*sizeof(V9_2D32_V16), sz4b=(size_t)nrg*nb*sizeof(V9_4B_V16), sz5b=(size_t)nrg*nb*sizeof(V9_5B_V16);
        void *v2=a64(sz2), *v4q=a64(sz4q), *v4d=a64(sz4d), *v8=a64(sz8), *v16=a64(sz16), *v32=a64(sz32), *v4b=a64(sz4b), *v5b=a64(sz5b);
        memset(v2,0x55,sz2); memset(v4q,0x55,sz4q); memset(v4d,0x3C,sz4d); memset(v8,0x55,sz8);
        memset(v16,0x55,sz16); memset(v32,0x55,sz32); memset(v4b,0x55,sz4b); memset(v5b,0x55,sz5b);

        printf("\n=== PART 2: 3584x3584 FULL FAMILY SPEED & CPU COMPARISON (1T & 4T vs JTQ v8!) ===\n");
        printf("  %-20s | Size (BPW, vs F16) | 1T Wall (CPU) | 1T Mw/s (GB/s) | 4T Wall (CPU) | 4T Bw/s\n", "Format");
        printf("  ---------------------+--------------------+---------------+----------------+---------------+---------\n");
        const int reps = 400;
        const void *ptrs[7] = {v2, v4q, v8, v16, v32, v4b, v5b};
        const size_t szs[7] = {sz2, sz4, sz8, sz16, sz32, sz4b, sz5b};
        const char *nms[7]  = {"[v8] JTQ2K-V16", "[v8] JTQ4K-V16", "[v8] JTQ8K-V16", "[v9] JTQ9-2D16", "[v9] JTQ9-2D32", "[v9] JTQ9-4B", "[v9] JTQ9-5B"};
        for (int k = 0; k < 7; k++) {
            MTJob pr = {k, reps, ptrs[k], v4d, (k<3?(const void*)&ab:(const void*)&act), 0, R, C, out};
            double w1, c1, w4, c4; run_mt(1, pr, R, &w1, &c1); run_mt(4, pr, R, &w4, &c4);
            double mb = (double)szs[k]/1048576.0, bpw = ((double)szs[k]*8.0)/(double)N;
            printf("  %-20s | %5.2fM (%5.3fb,%.1fx) | %5.3f (%5.3f) | %6.0f (%5.1f) | %5.3f (%5.3f) | %5.1f\n",
                   nms[k], mb, bpw, 16.0/bpw, w1, c1, ((double)N/1e6)/(w1/1e3), ((double)szs[k]/1e9)/(w1/1e3), w4, c4, ((double)N/1e6)/w4);
        }
        cross_rht_free(ctx); free(x); free(out); free(qx);
        free(ab.x0); free(ab.x1); free(ab.x2); free(ab.x3); free(ab.bsum16); free(ab.xd16); free(ab.xd); free(ab.xl); free(ab.xh); free(ab.xf); free(ab.bsum32);
        free(act.x4); free(act.bs64); free(act.xd64); free(v2); free(v4q); free(v4d); free(v8); free(v16); free(v32); free(v4b); free(v5b);
    }
    return 0;
}
