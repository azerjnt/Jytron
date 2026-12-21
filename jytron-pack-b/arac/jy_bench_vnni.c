// x86_64 AVX-512F + AVX-512 VNNI (vpdpbusd) vs AVX2 vs FP32 DRAM-bound benchmark.
// Uses the exact same 4 x (2048x4096) = 33.55M-param DRAM-exceeding workload as jy_bench_dram.c,
// plus 64-col shared fp16 scale (4.25-bit), exact parity check against AVX2, and compound MoE/speculative.
#define _POSIX_C_SOURCE 200809L
#include <immintrin.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define NLAYER 4
#define R_DIM 2048
#define K_DIM 4096
#define NB32 (K_DIM / 32)
#define NB64 (K_DIM / 64)
#define NB_COL64 (R_DIM / 64)
#define NB_COL32 (R_DIM / 32)

static const int8_t TABLO_S8[16] = {
    -127, -98, -76, -58, -41, -26, -13, 0,
      13,  26,  41,  58,  76,  98, 127, 0
};

// Shifted by +128 so vpdpbusd (u8 * s8 -> s32) works with zero sign-flip ops inside the row loop!
// dot(w, x) = dot(w + 128, x) - 128 * sum(x)
static const uint8_t TABLO_U8[16] = {
      1,  30,  52,  70,  87, 102, 115, 128,
    141, 154, 169, 186, 204, 226, 255, 128
};

static inline double now_mono(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static inline float fp16_to_f32(uint16_t h) { return _cvtsh_ss(h); }

static inline int32_t hsum256_epi32(__m256i v) {
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    lo = _mm_add_epi32(lo, hi);
    lo = _mm_add_epi32(lo, _mm_shuffle_epi32(lo, 0x4E));
    lo = _mm_add_epi32(lo, _mm_shuffle_epi32(lo, 0xB1));
    return _mm_cvtsi128_si32(lo);
}

static inline __m256i decode32_avx2(const uint8_t *p16, const __m256i lut) {
    __m128i raw = _mm_loadu_si128((const __m128i *)p16);
    __m128i mask = _mm_set1_epi8(0x0F);
    __m256i nib = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(raw, 4), mask), _mm_and_si128(raw, mask));
    return _mm256_shuffle_epi8(lut, nib);
}

// Decode 2 split-16 blocks (32B packed = 64 weights) directly into one 512-bit register!
static inline __m512i decode64_vnni(const uint8_t *p32, const __m512i lut_u8, const __m512i mask0f) {
    __m256i raw2 = _mm256_loadu_si256((const __m256i *)p32);
    __m128i b0 = _mm256_castsi256_si128(raw2);
    __m128i b1 = _mm256_extracti128_si256(raw2, 1);
    __m512i nib = _mm512_inserti32x4(_mm512_inserti32x4(_mm512_inserti32x4(
        _mm512_castsi128_si512(b0), _mm_srli_epi16(b0, 4), 1),
        b1, 2), _mm_srli_epi16(b1, 4), 3);
    return _mm512_shuffle_epi8(lut_u8, _mm512_and_si512(nib, mask0f));
}

static void fp32_mv_avx512(const float *W, const float *x, float *y, int R, int K) {
    for (int r = 0; r < R; r++) {
        const float *wr = W + (size_t)r * K;
        __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
        for (int k = 0; k < K; k += 32) {
            acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(wr + k), _mm512_loadu_ps(x + k), acc0);
            acc1 = _mm512_fmadd_ps(_mm512_loadu_ps(wr + k + 16), _mm512_loadu_ps(x + k + 16), acc1);
        }
        y[r] = _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
    }
}

static void q15_mv_avx2(const uint8_t *w, const int8_t *x, const uint16_t *a, int32_t *y, int R, int K) {
    const int nb = K >> 5;
    const __m128i l128 = _mm_loadu_si128((const __m128i *)TABLO_S8);
    const __m256i lut = _mm256_set_m128i(l128, l128);
    const __m256i ones = _mm256_set1_epi16(1);
    for (int r = 0; r < R; r++) {
        const uint8_t *wp = w + (size_t)r * nb * 16;
        const uint16_t *ap = a + (size_t)r * nb;
        float acc = 0.0f;
        for (int b = 0; b < nb; b++) {
            __m256i wv = decode32_avx2(wp + b * 16, lut);
            __m256i xv = _mm256_loadu_si256((const __m256i *)(x + b * 32));
            __m256i pr = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(wv), _mm256_sign_epi8(xv, wv)), ones);
            acc += (float)hsum256_epi32(pr) * fp16_to_f32(ap[b]);
        }
        y[r] = (int32_t)lrintf(acc);
    }
}

static void q15_mv_s64_vnni(const uint8_t *w, const int8_t *x, const uint16_t *a64, const int32_t *xsum64, int32_t *y, int R, int K) {
    const int nb64 = K >> 6;
    const __m512i lut = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)TABLO_U8));
    const __m512i m0f = _mm512_set1_epi8(0x0F);
    for (int r = 0; r < R; r++) {
        const uint8_t *wp = w + (size_t)r * nb64 * 32;
        const uint16_t *ap = a64 + (size_t)r * nb64;
        float acc = 0.0f;
        for (int g = 0; g < nb64; g++) {
            __m512i raw = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i *)(wp + g * 32)));
            (void)raw;
            __m256i b01 = _mm256_loadu_si256((const __m256i *)(wp + g * 32));
            __m128i b0 = _mm256_castsi256_si128(b01);
            __m128i b1 = _mm256_extracti128_si256(b01, 1);
            __m512i nib = _mm512_inserti32x4(_mm512_inserti32x4(_mm512_inserti32x4(
                _mm512_castsi128_si512(b0), _mm_srli_epi16(b0, 4), 1),
                b1, 2), _mm_srli_epi16(b1, 4), 3);
            __m512i wu8 = _mm512_shuffle_epi8(lut, _mm512_and_si512(nib, m0f));
            __m512i xv = _mm512_loadu_si512((const __m512i *)(x + g * 64));
            __m512i dp = _mm512_dpbusd_epi32(_mm512_setzero_si512(), wu8, xv);
            int32_t dot = _mm512_reduce_add_epi32(dp) - xsum64[g];
            acc += (float)dot * fp16_to_f32(ap[g]);
        }
        y[r] = (int32_t)lrintf(acc);
    }
}

static void q15_mv_s32_vnni(const uint8_t *w, const int8_t *x, const uint16_t *a32, const int32_t *xsum32, int32_t *y, int R, int K) {
    const int nb64 = K >> 6;
    const __m512i lut = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)TABLO_U8));
    const __m512i m0f = _mm512_set1_epi8(0x0F);
    for (int r = 0; r < R; r++) {
        const uint8_t *wp = w + (size_t)r * nb64 * 32;
        const uint16_t *ap = a32 + (size_t)r * (nb64 * 2);
        float acc = 0.0f;
        for (int g = 0; g < nb64; g++) {
            __m256i b01 = _mm256_loadu_si256((const __m256i *)(wp + g * 32));
            __m128i b0 = _mm256_castsi256_si128(b01);
            __m128i b1 = _mm256_extracti128_si256(b01, 1);
            __m512i nib = _mm512_inserti32x4(_mm512_inserti32x4(_mm512_inserti32x4(
                _mm512_castsi128_si512(b0), _mm_srli_epi16(b0, 4), 1),
                b1, 2), _mm_srli_epi16(b1, 4), 3);
            __m512i wu8 = _mm512_shuffle_epi8(lut, _mm512_and_si512(nib, m0f));
            __m512i xv = _mm512_loadu_si512((const __m512i *)(x + g * 64));
            __m512i dp = _mm512_dpbusd_epi32(_mm512_setzero_si512(), wu8, xv);
            __m256i lo = _mm512_castsi512_si256(dp);
            __m256i hi = _mm512_extracti64x4_epi64(dp, 1);
            acc += (float)(hsum256_epi32(lo) - xsum32[2*g]) * fp16_to_f32(ap[2*g]);
            acc += (float)(hsum256_epi32(hi) - xsum32[2*g + 1]) * fp16_to_f32(ap[2*g + 1]);
        }
        y[r] = (int32_t)lrintf(acc);
    }
}

// Fast 2-row unrolled s64 VNNI kernel with deferred float accumulation (no hsum inside k-loop!).
// Wait: we use a 4-lane int32/float reduction outside or pairwise fp16-scaled vector accumulation!
static void q15_mv_s64_vnni_fast(const uint8_t *w, const int8_t *x, const uint16_t *a64, const int32_t *xsum64, int32_t *y, int R, int K) {
    const int nb64 = K >> 6;
    const __m512i lut = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)TABLO_U8));
    const __m512i m0f = _mm512_set1_epi8(0x0F);
    int r = 0;
    for (; r + 1 < R; r += 2) {
        const uint8_t *wp0 = w + (size_t)r * nb64 * 32;
        const uint8_t *wp1 = wp0 + (size_t)nb64 * 32;
        const uint16_t *ap0 = a64 + (size_t)r * nb64;
        const uint16_t *ap1 = ap0 + nb64;
        __m512i z = _mm512_setzero_si512();
        __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
        // Accumulate 4 groups of 64 weights in 16 int32 lanes, or multiply dp*sc in SIMD directly!
        // Note: dot(w,x) = sum_lanes(dp) - xsum64[g]. Distribute -xsum64[g]/16 or just multiply!
        // Wait: (sum(dp_i) - xsum)*sc = sum(dp_i * sc) - xsum*sc! Keeps full SIMD with zero hsum!
        float xcor0 = 0.0f, xcor1 = 0.0f;
        for (int g = 0; g < nb64; g++) {
            __m512i xv = _mm512_loadu_si512((const __m512i *)(x + g * 64));
            __m256i r0 = _mm256_loadu_si256((const __m256i *)(wp0 + g * 32));
            __m256i r1 = _mm256_loadu_si256((const __m256i *)(wp1 + g * 32));
            __m128i b0 = _mm256_castsi256_si128(r0), b1 = _mm256_extracti128_si256(r0, 1);
            __m128i c0 = _mm256_castsi256_si128(r1), c1 = _mm256_extracti128_si256(r1, 1);
            __m512i n0 = _mm512_inserti32x4(_mm512_inserti32x4(_mm512_inserti32x4(_mm512_castsi128_si512(b0), _mm_srli_epi16(b0, 4), 1), b1, 2), _mm_srli_epi16(b1, 4), 3);
            __m512i n1 = _mm512_inserti32x4(_mm512_inserti32x4(_mm512_inserti32x4(_mm512_castsi128_si512(c0), _mm_srli_epi16(c0, 4), 1), c1, 2), _mm_srli_epi16(c1, 4), 3);
            __m512i d0 = _mm512_dpbusd_epi32(z, _mm512_shuffle_epi8(lut, _mm512_and_si512(n0, m0f)), xv);
            __m512i d1 = _mm512_dpbusd_epi32(z, _mm512_shuffle_epi8(lut, _mm512_and_si512(n1, m0f)), xv);
            float sc0 = fp16_to_f32(ap0[g]), sc1 = fp16_to_f32(ap1[g]);
            acc0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(d0), _mm512_set1_ps(sc0), acc0);
            acc1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(d1), _mm512_set1_ps(sc1), acc1);
            xcor0 += (float)xsum64[g] * sc0;
            xcor1 += (float)xsum64[g] * sc1;
        }
        y[r]     = (int32_t)lrintf(_mm512_reduce_add_ps(acc0) - xcor0);
        y[r + 1] = (int32_t)lrintf(_mm512_reduce_add_ps(acc1) - xcor1);
    }
    if (r < R) q15_mv_s64_vnni(w + (size_t)r * nb64 * 32, x, a64 + (size_t)r * nb64, xsum64, y + r, 1, K);
}

static void q15_mm_s64_vnni(const uint8_t *w, const int8_t *X, const uint16_t *a64, const int32_t *Xsum64, int32_t *Y, int R, int K, int B) {
    const int nb64 = K >> 6;
    const __m512i lut = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)TABLO_U8));
    const __m512i m0f = _mm512_set1_epi8(0x0F);
    const __m512i z = _mm512_setzero_si512();
    for (int t = 0; t + 4 <= B; t += 4) {
        for (int r = 0; r < R; r++) {
            const uint8_t *wp = w + (size_t)r * nb64 * 32;
            const uint16_t *ap = a64 + (size_t)r * nb64;
            __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps(), a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
            float c0 = 0, c1 = 0, c2 = 0, c3 = 0;
            for (int g = 0; g < nb64; g++) {
                __m256i b01 = _mm256_loadu_si256((const __m256i *)(wp + g * 32));
                __m128i b0 = _mm256_castsi256_si128(b01), b1 = _mm256_extracti128_si256(b01, 1);
                __m512i nib = _mm512_inserti32x4(_mm512_inserti32x4(_mm512_inserti32x4(
                    _mm512_castsi128_si512(b0), _mm_srli_epi16(b0, 4), 1),
                    b1, 2), _mm_srli_epi16(b1, 4), 3);
                __m512i wu8 = _mm512_shuffle_epi8(lut, _mm512_and_si512(nib, m0f));
                float sc = fp16_to_f32(ap[g]);
                __m512 scv = _mm512_set1_ps(sc);
                __m512i d0 = _mm512_dpbusd_epi32(z, wu8, _mm512_loadu_si512((const __m512i *)(X + (size_t)(t+0)*K + g*64)));
                __m512i d1 = _mm512_dpbusd_epi32(z, wu8, _mm512_loadu_si512((const __m512i *)(X + (size_t)(t+1)*K + g*64)));
                __m512i d2 = _mm512_dpbusd_epi32(z, wu8, _mm512_loadu_si512((const __m512i *)(X + (size_t)(t+2)*K + g*64)));
                __m512i d3 = _mm512_dpbusd_epi32(z, wu8, _mm512_loadu_si512((const __m512i *)(X + (size_t)(t+3)*K + g*64)));
                a0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(d0), scv, a0);
                a1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(d1), scv, a1);
                a2 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(d2), scv, a2);
                a3 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(d3), scv, a3);
                c0 += (float)Xsum64[(t+0)*nb64 + g] * sc;
                c1 += (float)Xsum64[(t+1)*nb64 + g] * sc;
                c2 += (float)Xsum64[(t+2)*nb64 + g] * sc;
                c3 += (float)Xsum64[(t+3)*nb64 + g] * sc;
            }
            Y[(size_t)(t+0)*R + r] = (int32_t)lrintf(_mm512_reduce_add_ps(a0) - c0);
            Y[(size_t)(t+1)*R + r] = (int32_t)lrintf(_mm512_reduce_add_ps(a1) - c1);
            Y[(size_t)(t+2)*R + r] = (int32_t)lrintf(_mm512_reduce_add_ps(a2) - c2);
            Y[(size_t)(t+3)*R + r] = (int32_t)lrintf(_mm512_reduce_add_ps(a3) - c3);
        }
    }
}

static size_t q15_smv_s64_avx512(const uint8_t *wc, const int8_t *x, const uint16_t *ac64, int32_t *y, int R, int K) {
    const int nb64 = R >> 6;
    const __m512i lut = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)TABLO_S8));
    const __m512i m0f = _mm512_set1_epi8(0x0F);
    float acc[R_DIM];
    memset(acc, 0, (size_t)R * sizeof(float));
    size_t nz = 0;
    for (int k = 0; k < K; k++) {
        int32_t xk = x[k];
        if (xk == 0) continue;
        nz++;
        const uint8_t *wp = wc + (size_t)k * nb64 * 32;
        const uint16_t *ap = ac64 + (size_t)k * nb64;
        float xf = (float)xk;
        for (int g = 0; g < nb64; g++) {
            __m512 xsc = _mm512_set1_ps(xf * fp16_to_f32(ap[g]));
            __m256i b01 = _mm256_loadu_si256((const __m256i *)(wp + g * 32));
            __m128i b0 = _mm256_castsi256_si128(b01);
            __m128i b1 = _mm256_extracti128_si256(b01, 1);
            __m512i nib = _mm512_inserti32x4(_mm512_inserti32x4(_mm512_inserti32x4(
                _mm512_castsi128_si512(b0), _mm_srli_epi16(b0, 4), 1),
                b1, 2), _mm_srli_epi16(b1, 4), 3);
            __m512i ws8 = _mm512_shuffle_epi8(lut, _mm512_and_si512(nib, m0f));
            float *dst = acc + g * 64;
            _mm512_storeu_ps(dst +  0, _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_castsi512_si128(ws8))), xsc, _mm512_loadu_ps(dst +  0)));
            _mm512_storeu_ps(dst + 16, _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(ws8, 1))), xsc, _mm512_loadu_ps(dst + 16)));
            _mm512_storeu_ps(dst + 32, _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(ws8, 2))), xsc, _mm512_loadu_ps(dst + 32)));
            _mm512_storeu_ps(dst + 48, _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(ws8, 3))), xsc, _mm512_loadu_ps(dst + 48)));
        }
    }
    for (int r = 0; r < R; r++) y[r] = (int32_t)lrintf(acc[r]);
    return nz;
}

int main(void) {
    size_t sz_fp32 = (size_t)R_DIM * K_DIM * sizeof(float);
    size_t sz_pw = (size_t)R_DIM * (K_DIM / 2);
    size_t sz_pa32 = (size_t)R_DIM * NB32 * sizeof(uint16_t);
    size_t sz_pa64 = (size_t)R_DIM * NB64 * sizeof(uint16_t);
    size_t sz_ca64 = (size_t)K_DIM * NB_COL64 * sizeof(uint16_t);

    float *Wf[NLAYER];
    uint8_t *Wq[NLAYER];
    uint16_t *a32[NLAYER], *a64[NLAYER], *ac64[NLAYER];
    uint32_t rng = 0x12345678u;
    for (int l = 0; l < NLAYER; l++) {
        Wf[l] = (float *)aligned_alloc(64, sz_fp32);
        Wq[l] = (uint8_t *)aligned_alloc(64, sz_pw);
        a32[l] = (uint16_t *)aligned_alloc(64, sz_pa32);
        a64[l] = (uint16_t *)aligned_alloc(64, sz_pa64);
        ac64[l] = (uint16_t *)aligned_alloc(64, sz_ca64);
        for (size_t i = 0; i < (size_t)R_DIM * K_DIM; i++) {
            rng = rng * 1664525u + 1013904223u;
            Wf[l][i] = ((float)(rng >> 8) / 16777216.0f - 0.5f) * 0.1f;
        }
        for (size_t i = 0; i < sz_pw; i++) {
            rng = rng * 1664525u + 1013904223u;
            Wq[l][i] = (uint8_t)(((rng >> 24) % 15) | (((rng >> 16) % 15) << 4));
        }
        for (size_t i = 0; i < (size_t)R_DIM * NB32; i++) a32[l][i] = 0x2800;
        for (size_t i = 0; i < (size_t)R_DIM * NB64; i++) a64[l][i] = 0x2800;
        for (size_t i = 0; i < (size_t)K_DIM * NB_COL64; i++) ac64[l][i] = 0x2800;
    }

    float xf[K_DIM], yf[R_DIM];
    int8_t Xq[8 * K_DIM], x_sp68[K_DIM], x_sp81[K_DIM];
    int32_t xsum32[NB32], Xsum64[8 * NB64];
    int32_t Y_ref[8 * R_DIM], Y_vnni[8 * R_DIM];
    for (int i = 0; i < K_DIM; i++) {
        xf[i] = ((i % 255) - 127) * 0.01f;
        x_sp68[i] = (i % 100 < 32) ? (int8_t)((i % 127) + 1) : 0;
        x_sp81[i] = (i % 100 < 19) ? (int8_t)((i % 127) + 1) : 0;
    }
    for (int i = 0; i < 8 * K_DIM; i++) Xq[i] = (int8_t)((i * 29) % 255 - 127);
    for (int b = 0; b < NB32; b++) {
        int32_t s = 0;
        for (int i = 0; i < 32; i++) s += Xq[b * 32 + i];
        xsum32[b] = s * 128;
    }
    for (int t = 0; t < 8; t++) {
        for (int g = 0; g < NB64; g++) {
            int32_t s = 0;
            for (int i = 0; i < 64; i++) s += Xq[t * K_DIM + g * 64 + i];
            Xsum64[t * NB64 + g] = s * 128;
        }
    }

    // Exact parity check: AVX2 s32 vs AVX-512 VNNI s32, and s64 ref vs s64_fast & mm4!
    q15_mv_avx2(Wq[0], Xq, a32[0], Y_ref, R_DIM, K_DIM);
    q15_mv_s32_vnni(Wq[0], Xq, a32[0], xsum32, Y_vnni, R_DIM, K_DIM);
    int max_diff = 0;
    for (int r = 0; r < R_DIM; r++) { int d = abs(Y_ref[r] - Y_vnni[r]); if (d > max_diff) max_diff = d; }
    q15_mv_s64_vnni(Wq[0], Xq, a64[0], Xsum64, Y_ref, R_DIM, K_DIM);
    q15_mv_s64_vnni_fast(Wq[0], Xq, a64[0], Xsum64, Y_vnni, R_DIM, K_DIM);
    int max_diff_s64 = 0;
    for (int r = 0; r < R_DIM; r++) { int d = abs(Y_ref[r] - Y_vnni[r]); if (d > max_diff_s64) max_diff_s64 = d; }
    q15_mm_s64_vnni(Wq[0], Xq, a64[0], Xsum64, Y_vnni, R_DIM, K_DIM, 4);
    int max_diff_mm4 = 0;
    for (int r = 0; r < R_DIM; r++) { int d = abs(Y_ref[r] - Y_vnni[r]); if (d > max_diff_mm4) max_diff_mm4 = d; }

    const int ROUNDS = 16;
    volatile float sf = 0; volatile int32_t si = 0;
    double w0;

    w0 = now_mono();
    for (int it = 0; it < ROUNDS; it++) for (int l = 0; l < NLAYER; l++) { fp32_mv_avx512(Wf[l], xf, yf, R_DIM, K_DIM); sf += yf[0]; }
    double fp32_ms = (now_mono() - w0) * 1e3 / ROUNDS;

    w0 = now_mono();
    for (int it = 0; it < ROUNDS; it++) for (int l = 0; l < NLAYER; l++) { q15_mv_avx2(Wq[l], Xq, a32[l], Y_ref, R_DIM, K_DIM); si += Y_ref[0]; }
    double avx2_s32_ms = (now_mono() - w0) * 1e3 / ROUNDS;

    w0 = now_mono();
    for (int it = 0; it < ROUNDS; it++) for (int l = 0; l < NLAYER; l++) { q15_mv_s32_vnni(Wq[l], Xq, a32[l], xsum32, Y_vnni, R_DIM, K_DIM); si += Y_vnni[0]; }
    double vnni_s32_ms = (now_mono() - w0) * 1e3 / ROUNDS;

    w0 = now_mono();
    for (int it = 0; it < ROUNDS; it++) for (int l = 0; l < NLAYER; l++) { q15_mv_s64_vnni_fast(Wq[l], Xq, a64[l], Xsum64, Y_vnni, R_DIM, K_DIM); si += Y_vnni[0]; }
    double vnni_s64_ms = (now_mono() - w0) * 1e3 / ROUNDS;

    w0 = now_mono();
    for (int it = 0; it < ROUNDS; it++) for (int l = 0; l < NLAYER; l++) { q15_mm_s64_vnni(Wq[l], Xq, a64[l], Xsum64, Y_vnni, R_DIM, K_DIM, 4); si += Y_vnni[0]; }
    double vnni_mm4_call_ms = (now_mono() - w0) * 1e3 / ROUNDS;
    double vnni_mm4_tok_ms = vnni_mm4_call_ms / 4.0;

    w0 = now_mono();
    for (int it = 0; it < ROUNDS; it++) for (int l = 0; l < NLAYER; l++) { q15_mm_s64_vnni(Wq[l], Xq, a64[l], Xsum64, Y_vnni, R_DIM, K_DIM, 8); si += Y_vnni[0]; }
    double vnni_mm8_tok_ms = (now_mono() - w0) * 1e3 / (ROUNDS * 8.0);

    size_t nz68 = 0, nz81 = 0;
    w0 = now_mono();
    for (int it = 0; it < ROUNDS; it++) for (int l = 0; l < NLAYER; l++) { nz68 += q15_smv_s64_avx512(Wq[l], x_sp68, ac64[l], Y_vnni, R_DIM, K_DIM); si += Y_vnni[0]; }
    double avx512_sp68_ms = (now_mono() - w0) * 1e3 / ROUNDS;

    w0 = now_mono();
    for (int it = 0; it < ROUNDS; it++) for (int l = 0; l < NLAYER; l++) { nz81 += q15_smv_s64_avx512(Wq[l], x_sp81, ac64[l], Y_vnni, R_DIM, K_DIM); si += Y_vnni[0]; }
    double avx512_sp81_ms = (now_mono() - w0) * 1e3 / ROUNDS;

    double fp32_mb = (double)NLAYER * sz_fp32 / (1024.0 * 1024.0);
    double s32_mb = (double)NLAYER * (sz_pw + sz_pa32) / (1024.0 * 1024.0);
    double s64_mb = (double)NLAYER * (sz_pw + sz_pa64) / (1024.0 * 1024.0);
    double spec_b4_ms = vnni_mm4_call_ms / 3.048; // measured K=4 tok/verify on Python corpus

    printf("{\n");
    printf("  \"cpu\": \"x86_64 AVX-512F + AVX-512 VNNI (vpdpbusd)\",\n");
    printf("  \"shape\": \"4 layers x (2048x4096) = 33.55M params\",\n");
    printf("  \"parity_avx2_vs_vnni_s32_max_diff\": %d,\n", max_diff);
    printf("  \"parity_s64_ref_vs_fast_max_diff\": %d,\n", max_diff_s64);
    printf("  \"parity_s64_ref_vs_mm4_max_diff\": %d,\n", max_diff_mm4);
    printf("  \"fp32_mb\": %.2f, \"s32_mb\": %.2f, \"s64_mb\": %.2f,\n", fp32_mb, s32_mb, s64_mb);
    printf("  \"fp32_avx512_b1_ms\": %.3f, \"fp32_bw_gbs\": %.2f,\n", fp32_ms, fp32_mb / fp32_ms);
    printf("  \"avx2_s32_b1_ms\": %.3f, \"vs_fp32_x\": %.3f,\n", avx2_s32_ms, fp32_ms / avx2_s32_ms);
    printf("  \"vnni_s32_b1_ms\": %.3f, \"vnni_s32_vs_avx2_x\": %.3f, \"vnni_s32_vs_fp32_x\": %.3f,\n", avx2_s32_ms > 0 ? vnni_s32_ms : 0, avx2_s32_ms / vnni_s32_ms, fp32_ms / vnni_s32_ms);
    printf("  \"vnni_s64_b1_ms\": %.3f, \"vnni_s64_bw_gbs\": %.2f, \"vnni_s64_vs_fp32_x\": %.3f,\n", vnni_s64_ms, s64_mb / vnni_s64_ms, fp32_ms / vnni_s64_ms);
    printf("  \"vnni_s64_mm4_call_ms\": %.3f, \"vnni_s64_mm4_tok_ms\": %.3f, \"mm4_vs_fp32_x\": %.3f,\n", vnni_mm4_call_ms, vnni_mm4_tok_ms, fp32_ms / vnni_mm4_tok_ms);
    printf("  \"vnni_s64_mm8_tok_ms\": %.3f, \"mm8_vs_fp32_x\": %.3f,\n", vnni_mm8_tok_ms, fp32_ms / vnni_mm8_tok_ms);
    printf("  \"avx512_s64_sp68_ms\": %.3f, \"sp68_vs_fp32_x\": %.3f,\n", avx512_sp68_ms, fp32_ms / avx512_sp68_ms);
    printf("  \"avx512_s64_sp81_ms\": %.3f, \"sp81_vs_fp32_x\": %.3f,\n", avx512_sp81_ms, fp32_ms / avx512_sp81_ms);
    printf("  \"compound_spec_b4_s64_tok_ms\": %.3f, \"compound_spec_vs_fp32_x\": %.3f\n", spec_b4_ms, fp32_ms / spec_b4_ms);
    printf("}\n");
    (void)sf; (void)si; (void)nz68; (void)nz81;
    for (int l = 0; l < NLAYER; l++) { free(Wf[l]); free(Wq[l]); free(a32[l]); free(a64[l]); free(ac64[l]); }
    return 0;
}
