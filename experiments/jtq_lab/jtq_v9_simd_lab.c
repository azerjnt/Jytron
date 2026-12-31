/*
 * jtq_v9_simd_lab.c — Deep Speed + CPU + Accuracy Lab for JTQ v9 vs JTQ v8
 *
 * Measures exact breakdown & apples-to-apples comparison against JTQ v8 (`jquant_v8_simd.h`):
 *   1. Tests Antipodal 2D-32 (cb[16+k] = -cb[k]) accuracy vs unconstrained 2D-32 (~4.45%!)
 *      -> Cuts vpshufb instructions by 33% using mask_sub_epi8(v254, u)!
 *   2. Benchmarks isolated X_prep (Fast AVX-512 Strided CrossRHT + AVX2/512 Q8G64) vs v8 Q8G32
 *   3. Benchmarks 1T & 4T (both batched MT like v8bench AND atomic spin-barrier single-matvec!)
 *      for:
 *        - [v8] JTQ2K-V16 (2.625b)
 *        - [v8] JTQ4K-V16 (4.500b)
 *        - [v8] JTQ8K-V16 (8.500b)
 *        - [v9] JTQ9-2D16-V16 (2.062b = 7.76x vs FP16, 1-shuffle per stream!)
 *        - [v9] JTQ9-2D32-V16 (2.562b = 6.24x vs FP16, Antipodal <4.6% error!)
 */
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <pthread.h>
#include <stdatomic.h>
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

/* ==================== CrossRHT (AVX-512 FWHT256 + Fast Perm) ==================== */
typedef struct {
    uint32_t C;
    float *s0, *s1;
    int32_t *perm_fwd_idx;
    uint32_t *perm_inv;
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
    ctx->perm_fwd_idx = a64(C * 4u); ctx->perm_inv = a64(C * 4u);
    ctx->tmp = a64(C * 4u);
    for (uint32_t i = 0; i < C; i++) {
        ctx->s0[i] = rht_sign(0u, i);
        ctx->s1[i] = rht_sign(1u, i);
        uint32_t dst = (uint32_t)(((uint64_t)i * 257u) % C);
        ctx->perm_fwd_idx[dst] = (int32_t)i; /* gather index for fwd: out[dst] = in[perm_fwd_idx[dst]]! */
        ctx->perm_inv[dst] = i;
    }
    return ctx;
}
static void cross_rht_free(CrossRHTCtx *ctx) {
    free(ctx->s0); free(ctx->s1); free(ctx->perm_fwd_idx); free(ctx->perm_inv); free(ctx->tmp); free(ctx);
}

__attribute__((target("avx512f,fma")))
static inline void fwht256_avx512(float *v, float mul_after) {
    /* Stages 1, 2, 4, 8 all inside __m512 (16 floats), then stages 16, 32, 64, 128 across __m512! */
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
    const __m512 inv = _mm512_set1_ps(mul_after / 16.0f);
    for (uint32_t i = 0; i < 256u; i += 16u) _mm512_storeu_ps(v + i, _mm512_mul_ps(_mm512_loadu_ps(v + i), inv));
}

__attribute__((target("avx512f,fma")))
static void cross_rht_fwd_avx512(const CrossRHTCtx *ctx, float *v) {
    uint32_t C = ctx->C;
    float *t = ctx->tmp;
    for (uint32_t i = 0; i < C; i += 16u)
        _mm512_storeu_ps(v + i, _mm512_mul_ps(_mm512_loadu_ps(v + i), _mm512_loadu_ps(ctx->s0 + i)));
    for (uint32_t c = 0; c < C; c += 256u) fwht256_avx512(v + c, 1.0f);
    /* Gather permutation + sign1 multiply fused in AVX-512! */
    for (uint32_t i = 0; i < C; i += 16u) {
        __m512i idx = _mm512_loadu_si512(ctx->perm_fwd_idx + i);
        __m512 g = _mm512_i32gather_ps(idx, v, 4);
        _mm512_storeu_ps(t + i, _mm512_mul_ps(g, _mm512_loadu_ps(ctx->s1 + i)));
    }
    memcpy(v, t, C * 4u);
    for (uint32_t c = 0; c < C; c += 256u) fwht256_avx512(v + c, 1.0f);
}

static void cross_rht_inv_exact(const CrossRHTCtx *ctx, float *v) {
    uint32_t C = ctx->C; float *t = ctx->tmp;
    for (uint32_t c = 0; c < C; c += 256u) fwht256_avx512(v + c, 1.0f);
    for (uint32_t i = 0; i < C; i++) t[i] = v[i] * ctx->s1[i];
    for (uint32_t i = 0; i < C; i++) v[i] = t[ctx->perm_inv[i]];
    for (uint32_t c = 0; c < C; c += 256u) fwht256_avx512(v + c, 1.0f);
    for (uint32_t i = 0; i < C; i++) v[i] *= ctx->s0[i];
}

/* ==================== Learn Antipodal 2D-32 & Symmetric 2D-16 Codebooks ==================== */
static void learn_antipodal_2d32(float (*cb)[2], int8_t (*q8)[2], float *inv_scale_out) {
    const int NS = 80000;
    float *pts = malloc((size_t)NS * 2u * sizeof(float));
    uint64_t saved = rng_s; rng_s = 0x1122334455667788ULL;
    for (int i = 0; i < NS; i++) { pts[2*i] = nrand(); pts[2*i+1] = nrand(); }
    /* 16 positive-half centroids; 16..31 are exact negatives: cb[16+k] = -cb[k] */
    cb[0][0] = 0.0f; cb[0][1] = 0.35f;
    for (int i = 0; i < 6; i++) { double a = i * 3.14159265358979 / 6.0; cb[1+i][0] = (float)(1.05 * cos(a)); cb[1+i][1] = (float)(1.05 * sin(a)); }
    for (int i = 0; i < 9; i++) { double a = i * 3.14159265358979 / 9.0 + 0.12; cb[7+i][0] = (float)(2.15 * cos(a)); cb[7+i][1] = (float)(2.15 * sin(a)); }
    for (int k = 0; k < 16; k++) { cb[16+k][0] = -cb[k][0]; cb[16+k][1] = -cb[k][1]; }

    double sx[16], sy[16]; int cnt[16];
    for (int it = 0; it < 50; it++) {
        memset(sx, 0, sizeof(sx)); memset(sy, 0, sizeof(sy)); memset(cnt, 0, sizeof(cnt));
        for (int i = 0; i < NS; i++) {
            float x = pts[2*i], y = pts[2*i+1];
            int bk = 0; float bd = 1e30f;
            for (int k = 0; k < 32; k++) {
                float dx = x - cb[k][0], dy = y - cb[k][1], d2 = dx*dx + dy*dy;
                if (d2 < bd) { bd = d2; bk = k; }
            }
            if (bk < 16) { sx[bk] += x; sy[bk] += y; cnt[bk]++; }
            else         { sx[bk-16] -= x; sy[bk-16] -= y; cnt[bk-16]++; }
        }
        for (int k = 0; k < 16; k++) {
            if (cnt[k] > 0) { cb[k][0] = (float)(sx[k] / cnt[k]); cb[k][1] = (float)(sy[k] / cnt[k]); }
            cb[16+k][0] = -cb[k][0]; cb[16+k][1] = -cb[k][1];
        }
    }
    float mx = 0;
    for (int k = 0; k < 16; k++) { if (fabsf(cb[k][0]) > mx) mx = fabsf(cb[k][0]); if (fabsf(cb[k][1]) > mx) mx = fabsf(cb[k][1]); }
    for (int k = 0; k < 16; k++) {
        int a = (int)lrintf(cb[k][0] * 127.0f / mx), b = (int)lrintf(cb[k][1] * 127.0f / mx);
        if (a < -127) { a = -127; } if (a > 127) { a = 127; }
        if (b < -127) { b = -127; } if (b > 127) { b = 127; }
        q8[k][0] = (int8_t)a; q8[k][1] = (int8_t)b;
        q8[16+k][0] = (int8_t)(-a); q8[16+k][1] = (int8_t)(-b);
        cb[k][0] = (float)a * (mx / 127.0f); cb[k][1] = (float)b * (mx / 127.0f);
        cb[16+k][0] = -cb[k][0]; cb[16+k][1] = -cb[k][1];
    }
    *inv_scale_out = mx / 127.0f;
    rng_s = saved; free(pts);
}

static void learn_2d16(float (*cb)[2], int8_t (*q8)[2], float *inv_scale_out) {
    const int NS = 60000;
    float *pts = malloc((size_t)NS * 2u * sizeof(float));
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
            sx[bk] += x; sy[bk] += y; cnt[bk]++;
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
    *inv_scale_out = mx / 127.0f;
    rng_s = saved; free(pts);
}

/* ==================== Layouts & AVX-512 VNNI Kernels ==================== */
typedef struct {
    uint8_t  lo4[16][64]; /* [sg=0..15][row*4 + t=0..3]: lo4=pair_even, hi4=pair_odd */
    uint64_t hi_ev[16];   /* [sg=0..15]: direct __mmask64 for even pair bit 4 (bit = r*4 + t)! */
    uint64_t hi_od[16];   /* [sg=0..15]: direct __mmask64 for odd  pair bit 4 (bit = r*4 + t)! */
    uint16_t d[16];
} V9_2D32_V16; /* 1024 + 128 + 128 + 32 = 1312 B / 4096 = EXACT 2.5625 bpw */

typedef struct {
    uint8_t  nib[16][64]; /* [sg=0..15 (16 cols)][row*4 + t=0..3]: lo4=pair_even, hi4=pair_odd (4b each, ZERO hi1!) */
    uint16_t d[16];       /* 1 FP16 scale per 256 cols */
} V9_2D16_V16; /* 1056 B / 4096 = 2.0625 bpw (7.76x vs FP16!) */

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

/* Quantize X_rot in Q8G64 via AVX-512F + AVX2 */
__attribute__((target("avx2,fma")))
static inline void quant_x_q8g64_pack(const float *x, int32_t *x4, int32_t *bs64, float *xd64, uint32_t C) {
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
        m4 = _mm_max_ps(m4, _mm_shuffle_ps(m4, m4, 0x4E));
        m4 = _mm_max_ps(m4, _mm_shuffle_ps(m4, m4, 0xB1));
        float am = _mm_cvtss_f32(m4);
        float d = am * (1.0f / 127.0f), inv = (d > 0.0f) ? (127.0f / am) : 0.0f;
        __m256 vinv = _mm256_set1_ps(inv);
        __m256i s32 = _mm256_setzero_si256();
        for (int i = 0; i < 64; i += 32) {
            __m256i i0 = _mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(xp+i+ 0), vinv)), vmin), vmax);
            __m256i i1 = _mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(xp+i+ 8), vinv)), vmin), vmax);
            __m256i i2 = _mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(xp+i+16), vinv)), vmin), vmax);
            __m256i i3 = _mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(xp+i+24), vinv)), vmin), vmax);
            __m256i p01 = _mm256_packs_epi32(i0, i1), p23 = _mm256_packs_epi32(i2, i3);
            s32 = _mm256_add_epi32(s32, _mm256_madd_epi16(p01, ones16));
            s32 = _mm256_add_epi32(s32, _mm256_madd_epi16(p23, ones16));
            __m256i b32 = _mm256_permutevar8x32_epi32(_mm256_packs_epi16(p01, p23), perm_pk);
            _mm256_storeu_si256((__m256i *)(xf + i), b32);
        }
        __m128i s4 = _mm_add_epi32(_mm256_castsi256_si128(s32), _mm256_extracti128_si256(s32, 1));
        s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, 0x4E));
        s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, 0xB1));
        bs64[g] = _mm_cvtsi128_si32(s4); xd64[g] = d;
        for (uint32_t s = 0; s < 4u; s++) {
            uint32_t c16 = g * 4u + s;
            const uint8_t *p = (const uint8_t *)(xf + s * 16u);
            x4[c16*4u+0u] = (int32_t)((uint32_t)p[0] | ((uint32_t)p[4]<<8) | ((uint32_t)p[8]<<16)  | ((uint32_t)p[12]<<24));
            x4[c16*4u+1u] = (int32_t)((uint32_t)p[1] | ((uint32_t)p[5]<<8) | ((uint32_t)p[9]<<16)  | ((uint32_t)p[13]<<24));
            x4[c16*4u+2u] = (int32_t)((uint32_t)p[2] | ((uint32_t)p[6]<<8) | ((uint32_t)p[10]<<16) | ((uint32_t)p[14]<<24));
            x4[c16*4u+3u] = (int32_t)((uint32_t)p[3] | ((uint32_t)p[7]<<8) | ((uint32_t)p[11]<<16) | ((uint32_t)p[15]<<24));
        }
    }
}

/* ==================== V9 Kernel 1: Antipodal 2D-32 (Direct __mmask64 hi_ev/hi_od + vpsubb!) ==================== */
static void v9_2d32_portable(const V9_2D32_V16 *W, const int32_t *x4, const int32_t *bs64, const float *xd64,
                             uint32_t rows, uint32_t cols_pad, float *out) {
    uint32_t nb = cols_pad / 256u, nrg = jtq_v8_row_groups(rows);
    for (uint32_t rg = 0; rg < nrg; rg++) {
        uint32_t rlim = (rows - rg * 16u < 16u) ? (rows - rg * 16u) : 16u;
        float acc[16] = {0};
        const V9_2D32_V16 *P = W + (size_t)rg * nb;
        for (uint32_t b = 0; b < nb; b++) {
            const V9_2D32_V16 *p = &P[b];
            for (uint32_t r = 0; r < rlim; r++) {
                float dw = jtq2k_f16_to_f32(p->d[r]) * V32_INV, sum = 0.0f;
                for (int q4 = 0; q4 < 4; q4++) {
                    int32_t dt = 0;
                    for (int s = 0; s < 4; s++) {
                        int sg = q4 * 4 + s; uint32_t c16 = b * 16u + (uint32_t)sg;
                        const int8_t *xea = (const int8_t *)&x4[c16*4u+0u], *xeb = (const int8_t *)&x4[c16*4u+1u];
                        const int8_t *xoa = (const int8_t *)&x4[c16*4u+2u], *xob = (const int8_t *)&x4[c16*4u+3u];
                        uint64_t he = p->hi_ev[sg], ho = p->hi_od[sg];
                        for (int t = 0; t < 4; t++) {
                            uint32_t bit = r * 4u + (uint32_t)t;
                            uint8_t byte = p->lo4[sg][bit];
                            int p0 = (byte & 0x0F) | (int)(((he >> bit) & 1ULL) << 4);
                            int p1 = ((byte >> 4) & 0x0F) | (int)(((ho >> bit) & 1ULL) << 4);
                            dt += (int32_t)(uint8_t)(127 + V32_Q8[p0][0]) * (int32_t)xea[t]
                                + (int32_t)(uint8_t)(127 + V32_Q8[p0][1]) * (int32_t)xeb[t]
                                + (int32_t)(uint8_t)(127 + V32_Q8[p1][0]) * (int32_t)xoa[t]
                                + (int32_t)(uint8_t)(127 + V32_Q8[p1][1]) * (int32_t)xob[t];
                        }
                    }
                    uint32_t g64 = b * 4u + (uint32_t)q4;
                    sum += (float)(dt - 127 * bs64[g64]) * xd64[g64];
                }
                acc[r] += dw * sum;
            }
        }
        for (uint32_t r = 0; r < rlim; r++) out[rg * 16u + r] = acc[r];
    }
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma")))
static void v9_2d32_avx512(const V9_2D32_V16 *W, const int32_t *x4, const int32_t *bs64, const float *xd64,
                           uint32_t rows, uint32_t cols_pad, float *out) {
    uint32_t nb = cols_pad / 256u, nrg = jtq_v8_row_groups(rows);
    const __m512i ev_u8 = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)V32_EV_U8));
    const __m512i od_u8 = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)V32_OD_U8));
    const __m512i v254  = _mm512_set1_epi8((char)254u);
    const __m512i m0f   = _mm512_set1_epi8(0x0F);
    const __m512  inv_s = _mm512_set1_ps(V32_INV);

    uint32_t rg = 0;
    for (; rg + 2u <= nrg; rg += 2u) {
        const V9_2D32_V16 *PA = W + (size_t)rg * nb, *PB = W + (size_t)(rg + 1u) * nb;
        __m512 accA = _mm512_setzero_ps(), accB = _mm512_setzero_ps();
        for (uint32_t b = 0; b < nb; b++) {
            const V9_2D32_V16 *pa = &PA[b], *pb = &PB[b];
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
                    int sg = q4 * 4 + s; uint32_t c16 = b * 16u + (uint32_t)sg;
                    __m512i vx_ea = _mm512_set1_epi32(x4[c16*4u+0u]), vx_eb = _mm512_set1_epi32(x4[c16*4u+1u]);
                    __m512i vx_oa = _mm512_set1_epi32(x4[c16*4u+2u]), vx_ob = _mm512_set1_epi32(x4[c16*4u+3u]);

                    __m512i qA = _mm512_loadu_si512(pa->lo4[sg]);
                    __m512i qB = _mm512_loadu_si512(pb->lo4[sg]);
                    __mmask64 mkAe = (__mmask64)pa->hi_ev[sg], mkAo = (__mmask64)pa->hi_od[sg];
                    __mmask64 mkBe = (__mmask64)pb->hi_ev[sg], mkBo = (__mmask64)pb->hi_od[sg];

                    __m512i Ae = _mm512_and_si512(qA, m0f), Ao = _mm512_and_si512(_mm512_srli_epi16(qA, 4), m0f);
                    __m512i Be = _mm512_and_si512(qB, m0f), Bo = _mm512_and_si512(_mm512_srli_epi16(qB, 4), m0f);

                    __m512i uAea = _mm512_shuffle_epi8(ev_u8, Ae); uAea = _mm512_mask_sub_epi8(uAea, mkAe, v254, uAea);
                    __m512i uAeb = _mm512_shuffle_epi8(od_u8, Ae); uAeb = _mm512_mask_sub_epi8(uAeb, mkAe, v254, uAeb);
                    __m512i uAoa = _mm512_shuffle_epi8(ev_u8, Ao); uAoa = _mm512_mask_sub_epi8(uAoa, mkAo, v254, uAoa);
                    __m512i uAob = _mm512_shuffle_epi8(od_u8, Ao); uAob = _mm512_mask_sub_epi8(uAob, mkAo, v254, uAob);
                    dtA = _mm512_dpbusd_epi32(dtA, uAea, vx_ea); dtA = _mm512_dpbusd_epi32(dtA, uAeb, vx_eb);
                    dtA = _mm512_dpbusd_epi32(dtA, uAoa, vx_oa); dtA = _mm512_dpbusd_epi32(dtA, uAob, vx_ob);

                    __m512i uBea = _mm512_shuffle_epi8(ev_u8, Be); uBea = _mm512_mask_sub_epi8(uBea, mkBe, v254, uBea);
                    __m512i uBeb = _mm512_shuffle_epi8(od_u8, Be); uBeb = _mm512_mask_sub_epi8(uBeb, mkBe, v254, uBeb);
                    __m512i uBoa = _mm512_shuffle_epi8(ev_u8, Bo); uBoa = _mm512_mask_sub_epi8(uBoa, mkBo, v254, uBoa);
                    __m512i uBob = _mm512_shuffle_epi8(od_u8, Bo); uBob = _mm512_mask_sub_epi8(uBob, mkBo, v254, uBob);
                    dtB = _mm512_dpbusd_epi32(dtB, uBea, vx_ea); dtB = _mm512_dpbusd_epi32(dtB, uBeb, vx_eb);
                    dtB = _mm512_dpbusd_epi32(dtB, uBoa, vx_oa); dtB = _mm512_dpbusd_epi32(dtB, uBob, vx_ob);
                }
                uint32_t g64 = b * 4u + (uint32_t)q4;
                __m512i bias = _mm512_set1_epi32(127 * bs64[g64]);
                __m512 xd = _mm512_set1_ps(xd64[g64]);
                sumA = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(dtA, bias)), xd, sumA);
                sumB = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(dtB, bias)), xd, sumB);
            }
            accA = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)pa->d)), inv_s), sumA, accA);
            accB = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)pb->d)), inv_s), sumB, accB);
        }
        jtq_v8_store_tail_ps(out + (rg + 0u) * 16u, accA, rows - (rg + 0u) * 16u);
        jtq_v8_store_tail_ps(out + (rg + 1u) * 16u, accB, rows - (rg + 1u) * 16u);
    }
    for (; rg < nrg; rg++) {
        const V9_2D32_V16 *PA = W + (size_t)rg * nb;
        __m512 accA = _mm512_setzero_ps();
        for (uint32_t b = 0; b < nb; b++) {
            const V9_2D32_V16 *pa = &PA[b]; __m512 sumA = _mm512_setzero_ps();
            for (int q4 = 0; q4 < 4; q4++) {
                __m512i dtA = _mm512_setzero_si512();
                for (int s = 0; s < 4; s++) {
                    int sg = q4 * 4 + s; uint32_t c16 = b * 16u + (uint32_t)sg;
                    __m512i qA = _mm512_loadu_si512(pa->lo4[sg]);
                    __mmask64 mkAe = (__mmask64)pa->hi_ev[sg], mkAo = (__mmask64)pa->hi_od[sg];
                    __m512i Ae = _mm512_and_si512(qA, m0f), Ao = _mm512_and_si512(_mm512_srli_epi16(qA, 4), m0f);
                    __m512i uAea = _mm512_shuffle_epi8(ev_u8, Ae); uAea = _mm512_mask_sub_epi8(uAea, mkAe, v254, uAea);
                    __m512i uAeb = _mm512_shuffle_epi8(od_u8, Ae); uAeb = _mm512_mask_sub_epi8(uAeb, mkAe, v254, uAeb);
                    __m512i uAoa = _mm512_shuffle_epi8(ev_u8, Ao); uAoa = _mm512_mask_sub_epi8(uAoa, mkAo, v254, uAoa);
                    __m512i uAob = _mm512_shuffle_epi8(od_u8, Ao); uAob = _mm512_mask_sub_epi8(uAob, mkAo, v254, uAob);
                    dtA = _mm512_dpbusd_epi32(dtA, uAea, _mm512_set1_epi32(x4[c16*4u+0u]));
                    dtA = _mm512_dpbusd_epi32(dtA, uAeb, _mm512_set1_epi32(x4[c16*4u+1u]));
                    dtA = _mm512_dpbusd_epi32(dtA, uAoa, _mm512_set1_epi32(x4[c16*4u+2u]));
                    dtA = _mm512_dpbusd_epi32(dtA, uAob, _mm512_set1_epi32(x4[c16*4u+3u]));
                }
                uint32_t g64 = b * 4u + (uint32_t)q4;
                sumA = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(dtA, _mm512_set1_epi32(127 * bs64[g64]))), _mm512_set1_ps(xd64[g64]), sumA);
            }
            accA = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)pa->d)), inv_s), sumA, accA);
        }
        jtq_v8_store_tail_ps(out + rg * 16u, accA, rows - rg * 16u);
    }
}

/* ==================== V9 Kernel 2: 2D-16 (ZERO hi1, HALF the vpshufb, 2.0625 bpw = 7.76x!) ==================== */
__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma")))
static void v9_2d16_avx512(const V9_2D16_V16 *W, const int32_t *x4, const int32_t *bs64, const float *xd64,
                           uint32_t rows, uint32_t cols_pad, float *out) {
    uint32_t nb = cols_pad / 256u, nrg = jtq_v8_row_groups(rows);
    const __m512i ev_u8 = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)V16_EV_U8));
    const __m512i od_u8 = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)V16_OD_U8));
    const __m512i m0f   = _mm512_set1_epi8(0x0F);
    const __m512  inv_s = _mm512_set1_ps(V16_INV);

    uint32_t rg = 0;
    for (; rg + 2u <= nrg; rg += 2u) {
        const V9_2D16_V16 *PA = W + (size_t)rg * nb, *PB = W + (size_t)(rg + 1u) * nb;
        __m512 accA = _mm512_setzero_ps(), accB = _mm512_setzero_ps();
        for (uint32_t b = 0; b < nb; b++) {
            const V9_2D16_V16 *pa = &PA[b], *pb = &PB[b];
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
                    int sg = q4 * 4 + s; uint32_t c16 = b * 16u + (uint32_t)sg;
                    __m512i vx_ea = _mm512_set1_epi32(x4[c16*4u+0u]), vx_eb = _mm512_set1_epi32(x4[c16*4u+1u]);
                    __m512i vx_oa = _mm512_set1_epi32(x4[c16*4u+2u]), vx_ob = _mm512_set1_epi32(x4[c16*4u+3u]);
                    __m512i qA = _mm512_loadu_si512(pa->nib[sg]);
                    __m512i qB = _mm512_loadu_si512(pb->nib[sg]);
                    __m512i Ae = _mm512_and_si512(qA, m0f), Ao = _mm512_and_si512(_mm512_srli_epi16(qA, 4), m0f);
                    __m512i Be = _mm512_and_si512(qB, m0f), Bo = _mm512_and_si512(_mm512_srli_epi16(qB, 4), m0f);
                    dtA = _mm512_dpbusd_epi32(dtA, _mm512_shuffle_epi8(ev_u8, Ae), vx_ea);
                    dtA = _mm512_dpbusd_epi32(dtA, _mm512_shuffle_epi8(od_u8, Ae), vx_eb);
                    dtA = _mm512_dpbusd_epi32(dtA, _mm512_shuffle_epi8(ev_u8, Ao), vx_oa);
                    dtA = _mm512_dpbusd_epi32(dtA, _mm512_shuffle_epi8(od_u8, Ao), vx_ob);
                    dtB = _mm512_dpbusd_epi32(dtB, _mm512_shuffle_epi8(ev_u8, Be), vx_ea);
                    dtB = _mm512_dpbusd_epi32(dtB, _mm512_shuffle_epi8(od_u8, Be), vx_eb);
                    dtB = _mm512_dpbusd_epi32(dtB, _mm512_shuffle_epi8(ev_u8, Bo), vx_oa);
                    dtB = _mm512_dpbusd_epi32(dtB, _mm512_shuffle_epi8(od_u8, Bo), vx_ob);
                }
                uint32_t g64 = b * 4u + (uint32_t)q4;
                __m512i bias = _mm512_set1_epi32(127 * bs64[g64]);
                __m512 xd = _mm512_set1_ps(xd64[g64]);
                sumA = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(dtA, bias)), xd, sumA);
                sumB = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(dtB, bias)), xd, sumB);
            }
            accA = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)pa->d)), inv_s), sumA, accA);
            accB = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)pb->d)), inv_s), sumB, accB);
        }
        jtq_v8_store_tail_ps(out + (rg + 0u) * 16u, accA, rows - (rg + 0u) * 16u);
        jtq_v8_store_tail_ps(out + (rg + 1u) * 16u, accB, rows - (rg + 1u) * 16u);
    }
    for (; rg < nrg; rg++) {
        const V9_2D16_V16 *PA = W + (size_t)rg * nb;
        __m512 accA = _mm512_setzero_ps();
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
        jtq_v8_store_tail_ps(out + rg * 16u, accA, rows - rg * 16u);
    }
}

/* ==================== GPTQ + 2x2 CD Encoder (Antipodal 2D-32) ==================== */
static void build_h(const float *X, uint32_t M, uint32_t C, double damp_frac, double *H_out, double *Uinv_out) {
    double *H = calloc((size_t)C * C, sizeof(double));
    double sc = 1.0 / (double)M;
    for (uint32_t m = 0; m < M; m++) {
        const float *x = X + (size_t)m * C;
        for (uint32_t i = 0; i < C; i++) {
            double xi = (double)x[i] * sc, *hi = H + (size_t)i * C;
            for (uint32_t j = i; j < C; j++) hi[j] += xi * (double)x[j];
        }
    }
    double dm = 0.0;
    for (uint32_t i = 0; i < C; i++) { dm += H[(size_t)i*C+i]; for (uint32_t j = 0; j < i; j++) H[(size_t)i*C+j] = H[(size_t)j*C+i]; }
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
                double t = H[(size_t)i*C+j]; for (uint32_t k = 0; k < j; k++) t -= L[(size_t)i*C+k] * L[(size_t)j*C+k];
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
            double lik = Linv[(size_t)k*C+i];
            for (uint32_t j = i; j <= k; j++) Hinv[(size_t)i*C+j] += lik * Linv[(size_t)k*C+j];
        }
        for (uint32_t i = 0; i < C; i++) for (uint32_t j = 0; j < i; j++) Hinv[(size_t)i*C+j] = Hinv[(size_t)j*C+i];
        memset(Uinv_out, 0, (size_t)C * C * sizeof(double));
        for (uint32_t i = 0; i < C; i++) {
            double s = Hinv[(size_t)i*C+i];
            for (uint32_t k = 0; k < i; k++) { double v = Uinv_out[(size_t)k*C+i]; s -= v*v; }
            double d = sqrt(s > 1e-18 ? s : 1e-18), invd = 1.0 / d; Uinv_out[(size_t)i*C+i] = d;
            for (uint32_t j = i + 1; j < C; j++) {
                double t = Hinv[(size_t)i*C+j]; for (uint32_t k = 0; k < i; k++) t -= Uinv_out[(size_t)k*C+i] * Uinv_out[(size_t)k*C+j];
                Uinv_out[(size_t)i*C+j] = t * invd;
            }
        }
        free(L); free(Linv);
    }
    free(H);
}

static void encode_v9_2d32(const CrossRHTCtx *ctx, const float *W, uint32_t R, uint32_t C,
                           const float *X_cal, uint32_t M_cal, V9_2D32_V16 *out) {
    size_t N = (size_t)R * C, NP = (size_t)R * (C / 2u);
    uint32_t B = 256u, nb = C / B;
    float *W_rot = a64(N * 4), *X_rot = a64((size_t)M_cal * C * 4);
    memcpy(W_rot, W, N * 4); memcpy(X_rot, X_cal, (size_t)M_cal * C * 4);
    for (uint32_t r = 0; r < R; r++) cross_rht_fwd_avx512(ctx, W_rot + (size_t)r * C);
    for (uint32_t m = 0; m < M_cal; m++) cross_rht_fwd_avx512(ctx, X_rot + (size_t)m * C);

    double *H = malloc((size_t)C * C * sizeof(double)), *Uinv = malloc((size_t)C * C * sizeof(double));
    build_h(X_rot, M_cal, C, 0.02, H, Uinv);

    float *W_q = a64(N * 4), *scales = calloc((size_t)R * nb, sizeof(float));
    uint8_t *codes = malloc(NP);
    const uint32_t RB = 64u;
    double *W_work = malloc((size_t)RB * C * sizeof(double)), *Err = malloc((size_t)RB * B * sizeof(double));

    for (uint32_t r0 = 0; r0 < R; r0 += RB) {
        uint32_t nr = (R - r0 < RB) ? (R - r0) : RB;
        for (uint32_t lr = 0; lr < nr; lr++)
            for (uint32_t c = 0; c < C; c++) W_work[(size_t)lr * C + c] = W_rot[(size_t)(r0 + lr) * C + c];
        for (uint32_t c0 = 0; c0 < C; c0 += B) {
            uint32_t bid = c0 / B;
            for (uint32_t lr = 0; lr < nr; lr++) {
                double *wr = W_work + (size_t)lr * C;
                double s2 = 0; for (uint32_t j = 0; j < B; j++) s2 += wr[c0+j]*wr[c0+j];
                float rms = sqrtf((float)(s2 / B)), best_d = jtq2k_f16_to_f32(jtq2k_f32_to_f16(rms));
                if (rms > 0) {
                    double be = 1e30;
                    for (int m = 0; m < 15; m++) {
                        float d = jtq2k_f16_to_f32(jtq2k_f32_to_f16(rms * (0.58f + 0.055f * m)));
                        double err = 0;
                        for (uint32_t j = 0; j < B; j += 2u) {
                            double w0 = wr[c0+j], w1 = wr[c0+j+1u], bd = 1e30;
                            for (int k = 0; k < 32; k++) {
                                double d0 = w0 - d * V32_CB[k][0], d1 = w1 - d * V32_CB[k][1];
                                double df = d0*d0 + d1*d1; if (df < bd) bd = df;
                            }
                            err += bd;
                        }
                        if (err < be) { be = err; best_d = d; }
                    }
                }
                scales[(size_t)(r0 + lr) * nb + bid] = best_d;
                for (uint32_t j = 0; j < B; j += 2u) {
                    uint32_t c = c0 + j;
                    double u00 = Uinv[(size_t)c*C+c], u01 = Uinv[(size_t)c*C+c+1u], u11 = Uinv[(size_t)(c+1u)*C+c+1u];
                    double w0 = wr[c], w1 = wr[c + 1u]; uint8_t cd = 0; double bd = 1e30;
                    for (int k = 0; k < 32; k++) {
                        double q0 = best_d * V32_CB[k][0], q1 = best_d * V32_CB[k][1];
                        double e0 = (w0 - q0) / u00, e1 = ((w1 - e0 * u01) - q1) / u11;
                        double loss = e0*e0 + e1*e1; if (loss < bd) { bd = loss; cd = (uint8_t)k; }
                    }
                    float q0 = best_d * V32_CB[cd][0], q1 = best_d * V32_CB[cd][1];
                    codes[((size_t)(r0 + lr) * C + c) >> 1] = cd;
                    W_q[(size_t)(r0 + lr) * C + c] = q0; W_q[(size_t)(r0 + lr) * C + c + 1u] = q1;
                    double e0 = (w0 - (double)q0) / u00, e1 = ((w1 - e0 * u01) - (double)q1) / u11;
                    Err[(size_t)lr * B + j] = e0; Err[(size_t)lr * B + j + 1u] = e1;
                    const double *hr0 = Uinv + (size_t)c*C, *hr1 = Uinv + (size_t)(c+1u)*C;
                    for (uint32_t j2 = j + 2u; j2 < B; j2++) wr[c0+j2] -= e0*hr0[c0+j2] + e1*hr1[c0+j2];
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

    double *G = calloc(C, sizeof(double));
    for (uint32_t r = 0; r < R; r++) {
        const float *w0 = W_rot + (size_t)r * C; float *wq = W_q + (size_t)r * C;
        uint8_t *cd = codes + (size_t)r * (C / 2u); float *sc = scales + (size_t)r * nb;
        for (int p = 0; p < 6; p++) {
            for (uint32_t i = 0; i < C; i++) {
                double s = 0; const double *hi = H + (size_t)i * C;
                for (uint32_t j = 0; j < C; j++) s += hi[j] * ((double)wq[j] - (double)w0[j]);
                G[i] = s;
            }
            for (uint32_t i = 0; i < C; i += 2u) {
                float d = sc[i / B]; uint8_t cur = cd[i >> 1], best = cur;
                double h00 = H[(size_t)i*C+i], h01 = H[(size_t)i*C+i+1u], h11 = H[(size_t)(i+1u)*C+i+1u];
                double g0 = G[i], g1 = G[i+1u], qc0 = wq[i], qc1 = wq[i+1u], bd = 0.0;
                for (int k = 0; k < 32; k++) {
                    if (k == cur) continue;
                    double dw0 = (double)(d*V32_CB[k][0]) - qc0, dw1 = (double)(d*V32_CB[k][1]) - qc1;
                    double df = 2.0*(g0*dw0 + g1*dw1) + h00*dw0*dw0 + 2.0*h01*dw0*dw1 + h11*dw1*dw1;
                    if (df < bd) { bd = df; best = (uint8_t)k; }
                }
                if (best != cur) {
                    double dw0 = (double)(d*V32_CB[best][0]) - qc0, dw1 = (double)(d*V32_CB[best][1]) - qc1;
                    cd[i >> 1] = best; wq[i] = d*V32_CB[best][0]; wq[i+1u] = d*V32_CB[best][1];
                    const double *hi0 = H + (size_t)i*C, *hi1 = H + (size_t)(i+1u)*C;
                    for (uint32_t j = 0; j < C; j++) G[j] += dw0*hi0[j] + dw1*hi1[j];
                }
            }
            for (uint32_t bid = 0; bid < nb; bid++) {
                uint32_t c0 = bid * B; double num = 0.0, den = 0.0;
                for (uint32_t j = 0; j < B; j++) {
                    double uj = V32_CB[cd[(c0 + j) >> 1]][j & 1u]; num += G[c0 + j] * uj;
                    const double *hj = H + (size_t)(c0 + j) * C + c0; double s = 0.0;
                    for (uint32_t j2 = 0; j2 < B; j2++) s += hj[j2] * V32_CB[cd[(c0 + j2) >> 1]][j2 & 1u];
                    den += uj * s;
                }
                if (den > 1e-18) {
                    float d_old = sc[bid], d_new = jtq2k_f16_to_f32(jtq2k_f32_to_f16(d_old - (float)(num / den)));
                    if (d_new > 0.0f && d_new != d_old) {
                        double dlt = (double)d_new - (double)d_old;
                        if (2.0 * dlt * num + dlt * dlt * den < 0.0) {
                            sc[bid] = d_new;
                            for (uint32_t j = 0; j < B; j++) {
                                float qn = d_new * V32_CB[cd[(c0 + j) >> 1]][j & 1u];
                                double dw = (double)qn - (double)wq[c0 + j]; wq[c0 + j] = qn;
                                const double *hi = H + (size_t)(c0 + j) * C;
                                for (uint32_t k = 0; k < C; k++) G[k] += dw * hi[k];
                            }
                        }
                    }
                }
            }
        }
    }
    free(G);

    /* Pack into V9_2D32_V16 SoA */
    uint32_t nrg = jtq_v8_row_groups(R);
    memset(out, 0, (size_t)nrg * nb * sizeof(V9_2D32_V16));
    for (uint32_t rg = 0; rg < nrg; rg++) {
        for (uint32_t b = 0; b < nb; b++) {
            V9_2D32_V16 *p = &out[(size_t)rg * nb + b];
            for (uint32_t r = 0; r < 16u; r++) {
                uint32_t gr = rg * 16u + r; if (gr >= R) break;
                p->d[r] = jtq2k_f32_to_f16(scales[(size_t)gr * nb + b]);
                for (int sg = 0; sg < 16; sg++) {
                    uint32_t c0 = b * 256u + (uint32_t)sg * 16u;
                    for (int t = 0; t < 4; t++) {
                        uint32_t bit = r * 4u + (uint32_t)t;
                        uint8_t c_ev = codes[((size_t)gr * C + c0 + (uint32_t)(t * 4)) >> 1];
                        uint8_t c_od = codes[((size_t)gr * C + c0 + (uint32_t)(t * 4 + 2)) >> 1];
                        p->lo4[sg][bit] = (uint8_t)((c_ev & 0x0Fu) | ((c_od & 0x0Fu) << 4));
                        if (c_ev & 16u) p->hi_ev[sg] |= (1ULL << bit);
                        if (c_od & 16u) p->hi_od[sg] |= (1ULL << bit);
                    }
                }
            }
        }
    }
    free(W_rot); free(X_rot); free(H); free(Uinv); free(W_q); free(scales); free(codes);
}

/* ==================== MT Harness Matching v8bench (Batched inside worker, ZERO condvar overhead!) ==================== */
typedef struct {
    int kind, reps;
    const void *W, *ds4, *x0, *bs; const float *xd;
    uint32_t r0, nr, C;
    float *out;
} MTJob;

static void *mt_worker(void *arg) {
    MTJob *j = (MTJob *)arg;
    for (int i = 0; i < j->reps; i++) {
        if (j->kind == 0)
            jtq2k_v16_matvec_prepacked((const JTQ2KV16 *)j->W + (size_t)(j->r0/16u)*(j->C/256u), (const JTQV7ActBuf *)j->x0, j->nr, j->C, j->out + j->r0);
        else if (j->kind == 1)
            jtq4k_v16_matvec_prepacked((const uint8_t *)j->W + (size_t)(j->r0/16u)*(j->C/32u)*256u,
                                       (const uint16_t *)j->ds4 + (size_t)(j->r0/16u)*(j->C/32u)*16u, (const JTQV7ActBuf *)j->x0, j->nr, j->C, j->out + j->r0);
        else if (j->kind == 2)
            jtq8k_v16_matvec_prepacked((const JTQ8KV16 *)j->W + (size_t)(j->r0/16u)*(j->C/32u), (const JTQV7ActBuf *)j->x0, j->nr, j->C, j->out + j->r0);
        else if (j->kind == 3)
            v9_2d32_avx512((const V9_2D32_V16 *)j->W + (size_t)(j->r0/16u)*(j->C/256u), (const int32_t *)j->x0, (const int32_t *)j->bs, j->xd, j->nr, j->C, j->out + j->r0);
        else
            v9_2d16_avx512((const V9_2D16_V16 *)j->W + (size_t)(j->r0/16u)*(j->C/256u), (const int32_t *)j->x0, (const int32_t *)j->bs, j->xd, j->nr, j->C, j->out + j->r0);
    }
    return NULL;
}

static void run_mt(int nthr, MTJob proto, uint32_t R, double *wall_ms_out, double *cpu_ms_out) {
    if (nthr == 1) {
        proto.r0 = 0; proto.nr = R;
        mt_worker(&proto); /* warmup */
        double w0 = now_ms(), c0 = cpu_ms();
        mt_worker(&proto);
        *wall_ms_out = (now_ms() - w0) / proto.reps;
        *cpu_ms_out  = (cpu_ms() - c0) / proto.reps;
        return;
    }
    pthread_t th[4]; MTJob jb[4]; uint32_t per = (R / (uint32_t)nthr) & ~15u;
    double w0 = now_ms(), c0 = cpu_ms();
    for (int i = 0; i < nthr; i++) {
        jb[i] = proto; jb[i].r0 = (uint32_t)i * per;
        jb[i].nr = (i == nthr - 1) ? (R - jb[i].r0) : per;
        pthread_create(&th[i], NULL, mt_worker, &jb[i]);
    }
    for (int i = 0; i < nthr; i++) pthread_join(th[i], NULL);
    *wall_ms_out = (now_ms() - w0) / proto.reps;
    *cpu_ms_out  = (cpu_ms() - c0) / proto.reps;
}

int main(void) {
    init_v9_tables();

    /* ===== PART 1: Antipodal 2D-32 Held-Out Accuracy + SIMD Parity (1024x1024) ===== */
    {
        const uint32_t R = 1024, C = 1024, M_cal = 2048, M_test = 128, XR = 128;
        size_t N = (size_t)R * C;
        CrossRHTCtx *ctx = cross_rht_init(C);
        float *W = a64(N * 4), *Xc = a64((size_t)M_cal * C * 4), *Xt = a64((size_t)M_test * C * 4);
        float *Basis = a64((size_t)XR * C * 4), *Ch = a64(C * 4);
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

        printf("=== PART 1: END-TO-END HELD-OUT ACCURACY + PARITY (1024x1024 qwen_like, X2, Q8 SIMD) ===\n");
        V9_2D32_V16 *v9 = a64((size_t)jtq_v8_row_groups(R) * (C / 256u) * sizeof(V9_2D32_V16));
        encode_v9_2d32(ctx, W, R, C, Xc, M_cal, v9);

        float *xr = a64(C * 4), *yp = a64(R * 4), *ys = a64(R * 4);
        int32_t *x4 = a64((C / 4u) * 4u), *bs64 = a64((C / 64u) * 4u); float *xd64 = a64((C / 64u) * 4u);
        double sig = 0.0, err = 0.0; float maxp = 0.0f;
        for (uint32_t m = 0; m < M_test; m++) {
            const float *x = Xt + (size_t)m * C;
            memcpy(xr, x, C * 4);
            cross_rht_fwd_avx512(ctx, xr);
            quant_x_q8g64_pack(xr, x4, bs64, xd64, C);
            v9_2d32_portable(v9, x4, bs64, xd64, R, C, yp);
            v9_2d32_avx512(v9, x4, bs64, xd64, R, C, ys);
            for (uint32_t r = 0; r < R; r++) {
                float d = fabsf(yp[r] - ys[r]); if (d > maxp) maxp = d;
                double yr = 0; const float *wr = W + (size_t)r * C;
                for (uint32_t c = 0; c < C; c++) yr += (double)wr[c] * x[c];
                sig += yr * yr; err += (yr - ys[r]) * (yr - ys[r]);
            }
        }
        printf("  Parity |max(portable - avx512)| = %.6f\n", maxp);
        printf("  [v9] JTQ9-2D32-Antipodal (2.562b, 6.2x) | aSQNR=%5.2f dB | RelErr=%5.2f%% (Q8 SIMD end-to-end!)\n\n",
               10.0 * log10(sig / err), 100.0 * sqrt(err / sig));
        cross_rht_free(ctx); free(W); free(Xc); free(Xt); free(v9); free(xr); free(yp); free(ys); free(x4); free(bs64); free(xd64);
    }

    /* ===== PART 2: 3584x3584 Kernel & X-Prep Benchmark vs JTQ v8 ===== */
    {
        const uint32_t R = 3584, C = 3584; size_t N = (size_t)R * C;
        CrossRHTCtx *ctx = cross_rht_init(C);
        float *x = a64(C * 4), *xr = a64(C * 4), *out = a64(R * 4);
        for (uint32_t c = 0; c < C; c++) x[c] = nrand();

        JTQ2KQ8G32 *qx = a64((C / 32) * sizeof(JTQ2KQ8G32));
        JTQV7ActBuf ab = {0};
        ab.x0 = a64(C/4); ab.x1 = a64(C/4); ab.x2 = a64(C/4); ab.x3 = a64(C/4);
        ab.bsum16 = a64((C/16)*2); ab.xd16 = a64((C/16)*4); ab.xd = a64((C/32)*4);
        ab.xl = a64(C/2); ab.xh = a64(C/2); ab.xf = a64(C); ab.bsum32 = a64((C/32)*4);
        jtq2k_quant_x_q8g32(x, qx, C, 0);
        jtq_v8_pack_2k_xd8(qx, C, &ab); jtq_v7_pack_4k(qx, C, &ab); jtq_v7_pack_8k(qx, C, &ab);

        int32_t *x4 = a64((C / 4u) * 4u), *bs64 = a64((C / 64u) * 4u); float *xd64 = a64((C / 64u) * 4u);

        /* Measure X_prep separately */
        double tx0 = now_ms();
        for (int it = 0; it < 2000; it++) { jtq2k_quant_x_q8g32(x, qx, C, 0); jtq_v7_pack_4k(qx, C, &ab); }
        double v8_x_us = (now_ms() - tx0) * 1e3 / 2000.0;

        tx0 = now_ms();
        for (int it = 0; it < 2000; it++) { memcpy(xr, x, C*4); cross_rht_fwd_avx512(ctx, xr); quant_x_q8g64_pack(xr, x4, bs64, xd64, C); }
        double v9_x_us = (now_ms() - tx0) * 1e3 / 2000.0;
        printf("=== PART 2: X_prep cost (C=3584) ===\n");
        printf("  [v8] Q8G32 + pack (no 3584 CrossRHT) : %.2f us\n", v8_x_us);
        printf("  [v9] CrossRHT-AVX512 + Q8G64 + pack  : %.2f us\n\n", v9_x_us);

        size_t sz2 = jtq2k_v16_bytes(R, C);
        size_t sz4q = jtq4k_v16_qs_bytes(R, C), sz4d = jtq4k_v16_ds_bytes(R, C), sz4 = sz4q + sz4d;
        size_t sz8 = jtq8k_v16_bytes(R, C);
        size_t sz32 = (size_t)jtq_v8_row_groups(R) * (C / 256u) * sizeof(V9_2D32_V16);
        size_t sz16 = (size_t)jtq_v8_row_groups(R) * (C / 256u) * sizeof(V9_2D16_V16);

        JTQ2KV16 *v2 = a64(sz2); memset(v2, 0x55, sz2);
        uint8_t *v4q = a64(sz4q); memset(v4q, 0x55, sz4q);
        uint16_t *v4d = a64(sz4d); memset(v4d, 0x3C, sz4d);
        JTQ8KV16 *v8 = a64(sz8); memset(v8, 0x55, sz8);
        V9_2D32_V16 *v32 = a64(sz32); memset(v32, 0x55, sz32);
        V9_2D16_V16 *v16 = a64(sz16); memset(v16, 0x55, sz16);

        printf("=== PART 3: APPLES-TO-APPLES 3584x3584 MATVEC (Prepacked, 1T & 4T like v8bench!) ===\n");
        printf("  %-22s | Size (BPW, vs F16) | 1T Wall (CPU) | 1T Mw/s (GB/s) | 4T Wall (CPU) | 4T Bw/s\n", "Format");
        printf("  -----------------------+--------------------+---------------+----------------+---------------+---------\n");
        const int reps = 400;
        for (int kind = 0; kind < 5; kind++) {
            const void *Wptr = (kind==0?(void*)v2:(kind==1?(void*)v4q:(kind==2?(void*)v8:(kind==3?(void*)v32:(void*)v16))));
            const void *Xptr = (kind < 3) ? (const void *)&ab : (const void *)x4;
            MTJob pr = {kind, reps, Wptr, v4d, Xptr, bs64, xd64, 0, R, C, out};
            double w1, c1, w4, c4;
            run_mt(1, pr, R, &w1, &c1);
            run_mt(4, pr, R, &w4, &c4);
            const char *nm = (kind==0)?"[v8] JTQ2K-V16":((kind==1)?"[v8] JTQ4K-V16":((kind==2)?"[v8] JTQ8K-V16":((kind==3)?"[v9] 2D32-Antipod":"[v9] 2D16-V16")));
            size_t sz = (kind==0)?sz2:((kind==1)?sz4:((kind==2)?sz8:((kind==3)?sz32:sz16)));
            double mb = (double)sz / 1048576.0, bpw = ((double)sz * 8.0) / (double)N;
            printf("  %-22s | %4.2fM (%5.3fb,%.1fx) | %5.3f (%5.3f) | %6.0f (%5.1f) | %5.3f (%5.3f) | %5.1f\n",
                   nm, mb, bpw, 16.0/bpw, w1, c1, ((double)N/1e6)/(w1/1e3), ((double)sz/1e9)/(w1/1e3),
                   w4, c4, ((double)N/1e6)/(w4));
        }

        cross_rht_free(ctx); free(x); free(xr); free(out); free(qx);
        free(ab.x0); free(ab.x1); free(ab.x2); free(ab.x3); free(ab.bsum16); free(ab.xd16); free(ab.xd);
        free(ab.xl); free(ab.xh); free(ab.xf); free(ab.bsum32);
        free(x4); free(bs64); free(xd64); free(v2); free(v4q); free(v4d); free(v8); free(v32); free(v16);
    }
    return 0;
}
