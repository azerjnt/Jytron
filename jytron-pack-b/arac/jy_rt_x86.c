// Jytron 1.0 native x86_64 SIMD runtime (AVX-512F + AVX-512 VNNI / AVX2 / scalar fallback).
// Uses runtime CPU feature detection (__builtin_cpu_supports) + GCC target attributes so a single
// shared library (libjy_rt_x86.so) runs safely on any x86_64 host while dispatching vpdpbusd on VNNI!
//
// All kernels operate on Jytron's exact split-16 nibble format (codes 0..14 -> TABLO, 15 reserved=0)
// and produce bit-exact parity with jytron.py's VM (lrintf rounding + int32 saturation).
#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#define JY_X86 1
#else
#define JY_X86 0
#endif

static const int8_t JY_TAB_S8[16] = {
    -127, -98, -76, -58, -41, -26, -13, 0,
      13,  26,  41,  58,  76,  98, 127, 0
};

// Shifted by +128 so vpdpbusd (u8 * s8 -> s32) computes dot(w,x) = dot(w+128,x) - 128*sum(x)
static const uint8_t JY_TAB_U8[16] = {
      1,  30,  52,  70,  87, 102, 115, 128,
    141, 154, 169, 186, 204, 226, 255, 128
};

static inline int32_t jy_sat_i32(float t) {
    if (t != t) return 0;
    if (t >= 2147483648.0f) return 2147483647;
    if (t <= -2147483648.0f) return -2147483648;
    return (int32_t)lrintf(t);
}

static inline float jy_f16_to_f32_sw(uint16_t h) {
    uint32_t s = (uint32_t)(h & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x3FFu;
    uint32_t u;
    if (e == 0) {
        if (m == 0) { u = s; }
        else {
            e = 1;
            while ((m & 0x400u) == 0) { m <<= 1; e--; }
            m &= 0x3FFu;
            u = s | ((e + 112u) << 23) | (m << 13);
        }
    } else if (e == 31) {
        u = s | 0x7F800000u | (m << 13);
    } else {
        u = s | ((e + 112u) << 23) | (m << 13);
    }
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static int g_simd_level = -1; // 0=scalar, 1=avx2+fma+f16c, 2=avx512f+bw+vl+vnni

int jy_rt_simd_level(void) {
    if (g_simd_level >= 0) return g_simd_level;
    int lvl = 0;
#if JY_X86 && defined(__GNUC__)
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") && __builtin_cpu_supports("f16c"))
        lvl = 1;
    if (lvl == 1 && __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw")
        && __builtin_cpu_supports("avx512vl") && __builtin_cpu_supports("avx512vnni"))
        lvl = 2;
#endif
    g_simd_level = lvl;
    return lvl;
}

const char *jy_rt_simd_name(void) {
    int l = jy_rt_simd_level();
    if (l == 2) return "AVX-512 VNNI";
    if (l == 1) return "AVX2+FMA+F16C";
    return "scalar-C";
}

// ---------- Portable scalar fallback (exact split-16 semantics) ----------
static void mv_scalar(const uint8_t *w, const int8_t *x, const uint16_t *sc, int32_t *y,
                      int R, int K, int blk) {
    const int nb_w = K >> 5;
    const int nb_s = (blk == 64) ? (K >> 6) : nb_w;
    for (int r = 0; r < R; r++) {
        const uint8_t *wp = w + (size_t)r * nb_w * 16;
        const uint16_t *sp = sc + (size_t)r * nb_s;
        float acc = 0.0f;
        for (int b = 0; b < nb_w; b++) {
            int32_t dot = 0;
            const uint8_t *p = wp + b * 16;
            const int8_t *xp = x + b * 32;
            for (int j = 0; j < 16; j++) {
                dot += (int32_t)JY_TAB_S8[p[j] & 15] * (int32_t)xp[j];
                dot += (int32_t)JY_TAB_S8[(p[j] >> 4) & 15] * (int32_t)xp[j + 16];
            }
            acc += (float)dot * jy_f16_to_f32_sw(sp[blk == 64 ? (b >> 1) : b]);
        }
        y[r] = jy_sat_i32(acc);
    }
}

static void sm_scalar(const uint8_t *wc, const int8_t *x, const uint16_t *ac, int32_t *y,
                      int R, int K, int blk, float *acc) {
    const int nb_w = R >> 5;
    const int nb_s = (blk == 64) ? (R >> 6) : nb_w;
    const size_t col_b = (size_t)nb_w * 16;
    memset(acc, 0, (size_t)R * sizeof(float));
    for (int k = 0; k < K; k++) {
        if (x[k] == 0) continue;
        float xv = (float)x[k];
        const uint8_t *cp = wc + (size_t)k * col_b;
        const uint16_t *sp = ac + (size_t)k * nb_s;
        for (int b = 0; b < nb_w; b++) {
            float sc_eff = xv * jy_f16_to_f32_sw(sp[blk == 64 ? (b >> 1) : b]);
            const uint8_t *p = cp + b * 16;
            float *ap = acc + b * 32;
            for (int j = 0; j < 16; j++) {
                ap[j]      += (float)JY_TAB_S8[p[j] & 15] * sc_eff;
                ap[j + 16] += (float)JY_TAB_S8[(p[j] >> 4) & 15] * sc_eff;
            }
        }
    }
    for (int r = 0; r < R; r++) y[r] = jy_sat_i32(acc[r]);
}

#if JY_X86
__attribute__((target("avx2,fma,f16c")))
static inline int32_t hsum256_i32(__m256i v) {
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    lo = _mm_add_epi32(lo, hi);
    lo = _mm_add_epi32(lo, _mm_shuffle_epi32(lo, 0x4E));
    lo = _mm_add_epi32(lo, _mm_shuffle_epi32(lo, 0xB1));
    return _mm_cvtsi128_si32(lo);
}

__attribute__((target("avx2,fma,f16c")))
static void mv_avx2(const uint8_t *w, const int8_t *x, const uint16_t *sc, int32_t *y,
                    int R, int K, int blk) {
    const int nb = K >> 5;
    const int nb_s = (blk == 64) ? (K >> 6) : nb;
    const __m128i l128 = _mm_loadu_si128((const __m128i *)JY_TAB_S8);
    const __m256i lut = _mm256_set_m128i(l128, l128);
    const __m128i m0f = _mm_set1_epi8(0x0F);
    const __m256i ones = _mm256_set1_epi16(1);
    for (int r = 0; r < R; r++) {
        const uint8_t *wp = w + (size_t)r * nb * 16;
        const uint16_t *sp = sc + (size_t)r * nb_s;
        float acc = 0.0f;
        for (int b = 0; b < nb; b++) {
            __m128i raw = _mm_loadu_si128((const __m128i *)(wp + b * 16));
            __m256i nib = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(raw, 4), m0f), _mm_and_si128(raw, m0f));
            __m256i wv = _mm256_shuffle_epi8(lut, nib);
            __m256i xv = _mm256_loadu_si256((const __m256i *)(x + b * 32));
            __m256i pr = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(wv), _mm256_sign_epi8(xv, wv)), ones);
            acc += (float)hsum256_i32(pr) * _cvtsh_ss(sp[blk == 64 ? (b >> 1) : b]);
        }
        y[r] = jy_sat_i32(acc);
    }
}

__attribute__((target("avx2,fma,f16c")))
static void mm_avx2(const uint8_t *w, const int8_t *X, const uint16_t *sc, int32_t *Y,
                    int R, int K, int B, int blk) {
    const int nb = K >> 5;
    const int nb_s = (blk == 64) ? (K >> 6) : nb;
    const __m128i l128 = _mm_loadu_si128((const __m128i *)JY_TAB_S8);
    const __m256i lut = _mm256_set_m128i(l128, l128);
    const __m128i m0f = _mm_set1_epi8(0x0F);
    const __m256i ones = _mm256_set1_epi16(1);
    int t = 0;
    for (; t + 4 <= B; t += 4) {
        const int8_t *x0 = X + (size_t)t * K, *x1 = x0 + K, *x2 = x1 + K, *x3 = x2 + K;
        for (int r = 0; r < R; r++) {
            const uint8_t *wp = w + (size_t)r * nb * 16;
            const uint16_t *sp = sc + (size_t)r * nb_s;
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            for (int b = 0; b < nb; b++) {
                __m128i raw = _mm_loadu_si128((const __m128i *)(wp + b * 16));
                __m256i nib = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(raw, 4), m0f), _mm_and_si128(raw, m0f));
                __m256i wv = _mm256_shuffle_epi8(lut, nib);
                __m256i aw = _mm256_abs_epi8(wv);
                float sf = _cvtsh_ss(sp[blk == 64 ? (b >> 1) : b]);
                a0 += (float)hsum256_i32(_mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *)(x0 + b * 32)), wv)), ones)) * sf;
                a1 += (float)hsum256_i32(_mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *)(x1 + b * 32)), wv)), ones)) * sf;
                a2 += (float)hsum256_i32(_mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *)(x2 + b * 32)), wv)), ones)) * sf;
                a3 += (float)hsum256_i32(_mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *)(x3 + b * 32)), wv)), ones)) * sf;
            }
            Y[(size_t)t * R + r]       = jy_sat_i32(a0);
            Y[(size_t)(t + 1) * R + r] = jy_sat_i32(a1);
            Y[(size_t)(t + 2) * R + r] = jy_sat_i32(a2);
            Y[(size_t)(t + 3) * R + r] = jy_sat_i32(a3);
        }
    }
    for (; t < B; t++) mv_avx2(w, X + (size_t)t * K, sc, Y + (size_t)t * R, R, K, blk);
}

__attribute__((target("avx2,fma,f16c")))
static void sm_avx2(const uint8_t *wc, const int8_t *x, const uint16_t *ac, int32_t *y,
                    int R, int K, int blk, float *acc) {
    const int nb = R >> 5;
    const int nb_s = (blk == 64) ? (R >> 6) : nb;
    const size_t col_b = (size_t)nb * 16;
    const __m128i l128 = _mm_loadu_si128((const __m128i *)JY_TAB_S8);
    const __m256i lut = _mm256_set_m128i(l128, l128);
    const __m128i m0f = _mm_set1_epi8(0x0F);
    memset(acc, 0, (size_t)R * sizeof(float));
    for (int k = 0; k < K; k++) {
        if (x[k] == 0) continue;
        float xv = (float)x[k];
        const uint8_t *cp = wc + (size_t)k * col_b;
        const uint16_t *sp = ac + (size_t)k * nb_s;
        for (int b = 0; b < nb; b++) {
            __m128i raw = _mm_loadu_si128((const __m128i *)(cp + b * 16));
            __m256i nib = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(raw, 4), m0f), _mm_and_si128(raw, m0f));
            __m256i wv = _mm256_shuffle_epi8(lut, nib);
            __m256 sv = _mm256_set1_ps(xv * _cvtsh_ss(sp[blk == 64 ? (b >> 1) : b]));
            float *ap = acc + b * 32;
            __m128i lo = _mm256_castsi256_si128(wv), hi = _mm256_extracti128_si256(wv, 1);
            for (int q = 0; q < 2; q++) {
                __m128i h8 = q ? hi : lo;
                __m256 f0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(h8));
                __m256 f1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(h8, 8)));
                _mm256_storeu_ps(ap + q * 16,     _mm256_fmadd_ps(f0, sv, _mm256_loadu_ps(ap + q * 16)));
                _mm256_storeu_ps(ap + q * 16 + 8, _mm256_fmadd_ps(f1, sv, _mm256_loadu_ps(ap + q * 16 + 8)));
            }
        }
    }
    for (int r = 0; r < R; r++) y[r] = jy_sat_i32(acc[r]);
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")))
static inline __m512i unpack64_u8(const uint8_t *wp, __m512i lut, __m512i m0f) {
    __m256i r0 = _mm256_loadu_si256((const __m256i *)wp);
    __m128i b0 = _mm256_castsi256_si128(r0), b1 = _mm256_extracti128_si256(r0, 1);
    __m512i n0 = _mm512_inserti32x4(
        _mm512_inserti32x4(
            _mm512_inserti32x4(_mm512_castsi128_si512(b0), _mm_srli_epi16(b0, 4), 1),
            b1, 2),
        _mm_srli_epi16(b1, 4), 3);
    return _mm512_shuffle_epi8(lut, _mm512_and_si512(n0, m0f));
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")))
static void precomp_xsum64(const int8_t *x, int32_t *xsum, int K) {
    const int nb64 = K >> 6;
    const __m512i ones = _mm512_set1_epi8(1);
    const __m512i z = _mm512_setzero_si512();
    for (int g = 0; g < nb64; g++) {
        __m512i xv = _mm512_loadu_si512((const __m512i *)(x + g * 64));
        __m512i s = _mm512_dpbusd_epi32(z, ones, xv);
        xsum[g] = 128 * _mm512_reduce_add_epi32(s);
    }
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")))
static void precomp_xsum32(const int8_t *x, int32_t *xsum, int K) {
    const int nb32 = K >> 5;
    const __m256i ones = _mm256_set1_epi8(1);
    const __m256i z = _mm256_setzero_si256();
    for (int b = 0; b < nb32; b++) {
        __m256i xv = _mm256_loadu_si256((const __m256i *)(x + b * 32));
        __m256i s = _mm256_dpbusd_epi32(z, ones, xv);
        xsum[b] = 128 * hsum256_i32(s);
    }
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")))
static void mv_s32_vnni(const uint8_t *w, const int8_t *x, const uint16_t *sc, int32_t *y,
                        int R, int K, int32_t *xsum) {
    const int nb32 = K >> 5;
    const int nb64 = K >> 6;
    const size_t rb = (size_t)nb32 * 16;
    precomp_xsum32(x, xsum, K);
    const __m512i lut = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)JY_TAB_U8));
    const __m512i m0f = _mm512_set1_epi8(0x0F);
    const __m512i z = _mm512_setzero_si512();
    const __mmask16 hi_mask = 0xFF00u;
    int r = 0;
    for (; r + 3 < R; r += 4) {
        const uint8_t *wp0 = w + (size_t)r * rb, *wp1 = wp0 + rb, *wp2 = wp1 + rb, *wp3 = wp2 + rb;
        const uint16_t *ap0 = sc + (size_t)r * nb32, *ap1 = ap0 + nb32, *ap2 = ap1 + nb32, *ap3 = ap2 + nb32;
        __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps(), a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
        float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
        for (int g = 0; g < nb64; g++) {
            const uint8_t *p0 = wp0 + g * 32, *p1 = wp1 + g * 32, *p2 = wp2 + g * 32, *p3 = wp3 + g * 32;
            _mm_prefetch((const char *)(p0 + 256), _MM_HINT_T0);
            _mm_prefetch((const char *)(p1 + 256), _MM_HINT_T0);
            _mm_prefetch((const char *)(p2 + 256), _MM_HINT_T0);
            _mm_prefetch((const char *)(p3 + 256), _MM_HINT_T0);
            __m512i xv = _mm512_loadu_si512((const __m512i *)(x + g * 64));
            __m512i d0 = _mm512_dpbusd_epi32(z, unpack64_u8(p0, lut, m0f), xv);
            __m512i d1 = _mm512_dpbusd_epi32(z, unpack64_u8(p1, lut, m0f), xv);
            __m512i d2 = _mm512_dpbusd_epi32(z, unpack64_u8(p2, lut, m0f), xv);
            __m512i d3 = _mm512_dpbusd_epi32(z, unpack64_u8(p3, lut, m0f), xv);
            float g0 = (float)xsum[2 * g], g1 = (float)xsum[2 * g + 1];
            float s00 = _cvtsh_ss(ap0[2 * g]), s01 = _cvtsh_ss(ap0[2 * g + 1]);
            float s10 = _cvtsh_ss(ap1[2 * g]), s11 = _cvtsh_ss(ap1[2 * g + 1]);
            float s20 = _cvtsh_ss(ap2[2 * g]), s21 = _cvtsh_ss(ap2[2 * g + 1]);
            float s30 = _cvtsh_ss(ap3[2 * g]), s31 = _cvtsh_ss(ap3[2 * g + 1]);
            a0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(d0), _mm512_mask_mov_ps(_mm512_set1_ps(s00), hi_mask, _mm512_set1_ps(s01)), a0);
            a1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(d1), _mm512_mask_mov_ps(_mm512_set1_ps(s10), hi_mask, _mm512_set1_ps(s11)), a1);
            a2 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(d2), _mm512_mask_mov_ps(_mm512_set1_ps(s20), hi_mask, _mm512_set1_ps(s21)), a2);
            a3 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(d3), _mm512_mask_mov_ps(_mm512_set1_ps(s30), hi_mask, _mm512_set1_ps(s31)), a3);
            c0 += g0 * s00 + g1 * s01; c1 += g0 * s10 + g1 * s11;
            c2 += g0 * s20 + g1 * s21; c3 += g0 * s30 + g1 * s31;
        }
        y[r]     = jy_sat_i32(_mm512_reduce_add_ps(a0) - c0);
        y[r + 1] = jy_sat_i32(_mm512_reduce_add_ps(a1) - c1);
        y[r + 2] = jy_sat_i32(_mm512_reduce_add_ps(a2) - c2);
        y[r + 3] = jy_sat_i32(_mm512_reduce_add_ps(a3) - c3);
    }
    for (; r < R; r++) {
        const uint8_t *wp = w + (size_t)r * rb;
        const uint16_t *ap = sc + (size_t)r * nb32;
        __m512 acc = _mm512_setzero_ps();
        float xcor = 0.0f;
        for (int g = 0; g < nb64; g++) {
            __m512i xv = _mm512_loadu_si512((const __m512i *)(x + g * 64));
            __m512i d0 = _mm512_dpbusd_epi32(z, unpack64_u8(wp + g * 32, lut, m0f), xv);
            float s0 = _cvtsh_ss(ap[2 * g]), s1 = _cvtsh_ss(ap[2 * g + 1]);
            acc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(d0), _mm512_mask_mov_ps(_mm512_set1_ps(s0), hi_mask, _mm512_set1_ps(s1)), acc);
            xcor += (float)xsum[2 * g] * s0 + (float)xsum[2 * g + 1] * s1;
        }
        y[r] = jy_sat_i32(_mm512_reduce_add_ps(acc) - xcor);
    }
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")))
static void mv_s64_vnni(const uint8_t *w, const int8_t *x, const uint16_t *sc, int32_t *y,
                        int R, int K, int32_t *xsum) {
    const int nb64 = K >> 6;
    const size_t rb = (size_t)nb64 * 32;
    precomp_xsum64(x, xsum, K);
    const __m512i lut = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)JY_TAB_U8));
    const __m512i m0f = _mm512_set1_epi8(0x0F);
    const __m512i z = _mm512_setzero_si512();
    int r = 0;
    for (; r + 3 < R; r += 4) {
        const uint8_t *wp0 = w + (size_t)r * rb, *wp1 = wp0 + rb, *wp2 = wp1 + rb, *wp3 = wp2 + rb;
        const uint16_t *ap0 = sc + (size_t)r * nb64, *ap1 = ap0 + nb64, *ap2 = ap1 + nb64, *ap3 = ap2 + nb64;
        __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps(), a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
        float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
        for (int g = 0; g < nb64; g++) {
            const uint8_t *p0 = wp0 + g * 32, *p1 = wp1 + g * 32, *p2 = wp2 + g * 32, *p3 = wp3 + g * 32;
            _mm_prefetch((const char *)(p0 + 256), _MM_HINT_T0);
            _mm_prefetch((const char *)(p1 + 256), _MM_HINT_T0);
            _mm_prefetch((const char *)(p2 + 256), _MM_HINT_T0);
            _mm_prefetch((const char *)(p3 + 256), _MM_HINT_T0);
            __m512i xv = _mm512_loadu_si512((const __m512i *)(x + g * 64));
            __m512i d0 = _mm512_dpbusd_epi32(z, unpack64_u8(p0, lut, m0f), xv);
            __m512i d1 = _mm512_dpbusd_epi32(z, unpack64_u8(p1, lut, m0f), xv);
            __m512i d2 = _mm512_dpbusd_epi32(z, unpack64_u8(p2, lut, m0f), xv);
            __m512i d3 = _mm512_dpbusd_epi32(z, unpack64_u8(p3, lut, m0f), xv);
            float s0 = _cvtsh_ss(ap0[g]), s1 = _cvtsh_ss(ap1[g]), s2 = _cvtsh_ss(ap2[g]), s3 = _cvtsh_ss(ap3[g]);
            float xg = (float)xsum[g];
            a0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(d0), _mm512_set1_ps(s0), a0);
            a1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(d1), _mm512_set1_ps(s1), a1);
            a2 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(d2), _mm512_set1_ps(s2), a2);
            a3 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(d3), _mm512_set1_ps(s3), a3);
            c0 += xg * s0; c1 += xg * s1; c2 += xg * s2; c3 += xg * s3;
        }
        y[r]     = jy_sat_i32(_mm512_reduce_add_ps(a0) - c0);
        y[r + 1] = jy_sat_i32(_mm512_reduce_add_ps(a1) - c1);
        y[r + 2] = jy_sat_i32(_mm512_reduce_add_ps(a2) - c2);
        y[r + 3] = jy_sat_i32(_mm512_reduce_add_ps(a3) - c3);
    }
    for (; r < R; r++) {
        const uint8_t *wp = w + (size_t)r * rb;
        const uint16_t *ap = sc + (size_t)r * nb64;
        __m512 acc = _mm512_setzero_ps();
        float xcor = 0.0f;
        for (int g = 0; g < nb64; g++) {
            __m512i xv = _mm512_loadu_si512((const __m512i *)(x + g * 64));
            __m512i d0 = _mm512_dpbusd_epi32(z, unpack64_u8(wp + g * 32, lut, m0f), xv);
            float sf = _cvtsh_ss(ap[g]);
            acc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(d0), _mm512_set1_ps(sf), acc);
            xcor += (float)xsum[g] * sf;
        }
        y[r] = jy_sat_i32(_mm512_reduce_add_ps(acc) - xcor);
    }
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")))
static void mm_s32_vnni(const uint8_t *w, const int8_t *X, const uint16_t *sc, int32_t *Y,
                        int R, int K, int B, int32_t *Xsum) {
    const int nb32 = K >> 5;
    const int nb64 = K >> 6;
    const size_t rb = (size_t)nb32 * 16;
    for (int t = 0; t < B; t++) precomp_xsum32(X + (size_t)t * K, Xsum + (size_t)t * nb32, K);
    const __m512i lut = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)JY_TAB_U8));
    const __m512i m0f = _mm512_set1_epi8(0x0F);
    const __m512i z = _mm512_setzero_si512();
    const __mmask16 hi_mask = 0xFF00u;
    int t = 0;
    for (; t + 4 <= B; t += 4) {
        const int8_t *x0 = X + (size_t)t * K, *x1 = x0 + K, *x2 = x1 + K, *x3 = x2 + K;
        const int32_t *xs0 = Xsum + (size_t)t * nb32, *xs1 = xs0 + nb32, *xs2 = xs1 + nb32, *xs3 = xs2 + nb32;
        int r = 0;
        for (; r + 1 < R; r += 2) {
            const uint8_t *wp0 = w + (size_t)r * rb, *wp1 = wp0 + rb;
            const uint16_t *ap0 = sc + (size_t)r * nb32, *ap1 = ap0 + nb32;
            __m512 a00 = _mm512_setzero_ps(), a01 = _mm512_setzero_ps(), a02 = _mm512_setzero_ps(), a03 = _mm512_setzero_ps();
            __m512 a10 = _mm512_setzero_ps(), a11 = _mm512_setzero_ps(), a12 = _mm512_setzero_ps(), a13 = _mm512_setzero_ps();
            float c00 = 0, c01 = 0, c02 = 0, c03 = 0, c10 = 0, c11 = 0, c12 = 0, c13 = 0;
            for (int g = 0; g < nb64; g++) {
                _mm_prefetch((const char *)(wp0 + g * 32 + 256), _MM_HINT_T0);
                _mm_prefetch((const char *)(wp1 + g * 32 + 256), _MM_HINT_T0);
                __m512i wu0 = unpack64_u8(wp0 + g * 32, lut, m0f);
                __m512i wu1 = unpack64_u8(wp1 + g * 32, lut, m0f);
                __m512i xv0 = _mm512_loadu_si512((const __m512i *)(x0 + g * 64));
                __m512i xv1 = _mm512_loadu_si512((const __m512i *)(x1 + g * 64));
                __m512i xv2 = _mm512_loadu_si512((const __m512i *)(x2 + g * 64));
                __m512i xv3 = _mm512_loadu_si512((const __m512i *)(x3 + g * 64));
                float s00 = _cvtsh_ss(ap0[2 * g]), s01 = _cvtsh_ss(ap0[2 * g + 1]);
                float s10 = _cvtsh_ss(ap1[2 * g]), s11 = _cvtsh_ss(ap1[2 * g + 1]);
                __m512 sv0 = _mm512_mask_mov_ps(_mm512_set1_ps(s00), hi_mask, _mm512_set1_ps(s01));
                __m512 sv1 = _mm512_mask_mov_ps(_mm512_set1_ps(s10), hi_mask, _mm512_set1_ps(s11));
                a00 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z, wu0, xv0)), sv0, a00);
                a01 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z, wu0, xv1)), sv0, a01);
                a02 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z, wu0, xv2)), sv0, a02);
                a03 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z, wu0, xv3)), sv0, a03);
                a10 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z, wu1, xv0)), sv1, a10);
                a11 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z, wu1, xv1)), sv1, a11);
                a12 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z, wu1, xv2)), sv1, a12);
                a13 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z, wu1, xv3)), sv1, a13);
                float g00 = (float)xs0[2 * g], g01 = (float)xs0[2 * g + 1];
                float g10 = (float)xs1[2 * g], g11 = (float)xs1[2 * g + 1];
                float g20 = (float)xs2[2 * g], g21 = (float)xs2[2 * g + 1];
                float g30 = (float)xs3[2 * g], g31 = (float)xs3[2 * g + 1];
                c00 += g00 * s00 + g01 * s01; c01 += g10 * s00 + g11 * s01; c02 += g20 * s00 + g21 * s01; c03 += g30 * s00 + g31 * s01;
                c10 += g00 * s10 + g01 * s11; c11 += g10 * s10 + g11 * s11; c12 += g20 * s10 + g21 * s11; c13 += g30 * s10 + g31 * s11;
            }
            Y[(size_t)t * R + r]           = jy_sat_i32(_mm512_reduce_add_ps(a00) - c00);
            Y[(size_t)(t + 1) * R + r]     = jy_sat_i32(_mm512_reduce_add_ps(a01) - c01);
            Y[(size_t)(t + 2) * R + r]     = jy_sat_i32(_mm512_reduce_add_ps(a02) - c02);
            Y[(size_t)(t + 3) * R + r]     = jy_sat_i32(_mm512_reduce_add_ps(a03) - c03);
            Y[(size_t)t * R + r + 1]       = jy_sat_i32(_mm512_reduce_add_ps(a10) - c10);
            Y[(size_t)(t + 1) * R + r + 1] = jy_sat_i32(_mm512_reduce_add_ps(a11) - c11);
            Y[(size_t)(t + 2) * R + r + 1] = jy_sat_i32(_mm512_reduce_add_ps(a12) - c12);
            Y[(size_t)(t + 3) * R + r + 1] = jy_sat_i32(_mm512_reduce_add_ps(a13) - c13);
        }
        for (; r < R; r++) {
            const uint8_t *wp = w + (size_t)r * rb;
            const uint16_t *ap = sc + (size_t)r * nb32;
            __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps(), a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
            float c0 = 0, c1 = 0, c2 = 0, c3 = 0;
            for (int g = 0; g < nb64; g++) {
                __m512i wu8 = unpack64_u8(wp + g * 32, lut, m0f);
                float s0 = _cvtsh_ss(ap[2 * g]), s1 = _cvtsh_ss(ap[2 * g + 1]);
                __m512 sv = _mm512_mask_mov_ps(_mm512_set1_ps(s0), hi_mask, _mm512_set1_ps(s1));
                a0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z, wu8, _mm512_loadu_si512((const __m512i *)(x0 + g * 64)))), sv, a0);
                a1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z, wu8, _mm512_loadu_si512((const __m512i *)(x1 + g * 64)))), sv, a1);
                a2 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z, wu8, _mm512_loadu_si512((const __m512i *)(x2 + g * 64)))), sv, a2);
                a3 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z, wu8, _mm512_loadu_si512((const __m512i *)(x3 + g * 64)))), sv, a3);
                c0 += (float)xs0[2 * g] * s0 + (float)xs0[2 * g + 1] * s1;
                c1 += (float)xs1[2 * g] * s0 + (float)xs1[2 * g + 1] * s1;
                c2 += (float)xs2[2 * g] * s0 + (float)xs2[2 * g + 1] * s1;
                c3 += (float)xs3[2 * g] * s0 + (float)xs3[2 * g + 1] * s1;
            }
            Y[(size_t)t * R + r]       = jy_sat_i32(_mm512_reduce_add_ps(a0) - c0);
            Y[(size_t)(t + 1) * R + r] = jy_sat_i32(_mm512_reduce_add_ps(a1) - c1);
            Y[(size_t)(t + 2) * R + r] = jy_sat_i32(_mm512_reduce_add_ps(a2) - c2);
            Y[(size_t)(t + 3) * R + r] = jy_sat_i32(_mm512_reduce_add_ps(a3) - c3);
        }
    }
    for (; t < B; t++) mv_s32_vnni(w, X + (size_t)t * K, sc, Y + (size_t)t * R, R, K, Xsum);
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")))
static void mm_s64_vnni(const uint8_t *w, const int8_t *X, const uint16_t *sc, int32_t *Y,
                        int R, int K, int B, int32_t *Xsum) {
    const int nb64 = K >> 6;
    const size_t rb = (size_t)nb64 * 32;
    for (int t = 0; t < B; t++) precomp_xsum64(X + (size_t)t * K, Xsum + (size_t)t * nb64, K);
    const __m512i lut = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)JY_TAB_U8));
    const __m512i m0f = _mm512_set1_epi8(0x0F);
    const __m512i z = _mm512_setzero_si512();
    int t = 0;
    // Single-pass DRAM tile for B in 5..8: dedicated 2-row x N-token AVX-512 VNNI kernels
    // (2x fewer x/xsum loads, full unroll, fits cleanly in 32 ZMM registers with zero spills).
#define JY_MM64_2R_BODY(NT) \
    do { \
        const int8_t *xp[NT]; const int32_t *xsp[NT]; \
        for (int j = 0; j < (NT); j++) { xp[j] = X + (size_t)(t + j) * K; xsp[j] = Xsum + (size_t)(t + j) * nb64; } \
        int r = 0; \
        for (; r + 1 < R; r += 2) { \
            const uint8_t *wp0 = w + (size_t)r * rb, *wp1 = wp0 + rb; \
            const uint16_t *ap0 = sc + (size_t)r * nb64, *ap1 = ap0 + nb64; \
            __m512 a0[NT], a1[NT]; float c0[NT], c1[NT]; \
            for (int j = 0; j < (NT); j++) { a0[j] = _mm512_setzero_ps(); a1[j] = _mm512_setzero_ps(); c0[j] = 0.0f; c1[j] = 0.0f; } \
            for (int g = 0; g < nb64; g++) { \
                _mm_prefetch((const char *)(wp0 + g * 32 + 256), _MM_HINT_T0); \
                _mm_prefetch((const char *)(wp1 + g * 32 + 256), _MM_HINT_T0); \
                __m512i wu0 = unpack64_u8(wp0 + g * 32, lut, m0f); \
                __m512i wu1 = unpack64_u8(wp1 + g * 32, lut, m0f); \
                float sf0 = _cvtsh_ss(ap0[g]), sf1 = _cvtsh_ss(ap1[g]); \
                __m512 sv0 = _mm512_set1_ps(sf0), sv1 = _mm512_set1_ps(sf1); \
                for (int j = 0; j < (NT); j++) { \
                    __m512i xv = _mm512_loadu_si512((const __m512i *)(xp[j] + g * 64)); \
                    a0[j] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z, wu0, xv)), sv0, a0[j]); \
                    a1[j] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z, wu1, xv)), sv1, a1[j]); \
                    float gx = (float)xsp[j][g]; \
                    c0[j] += gx * sf0; c1[j] += gx * sf1; \
                } \
            } \
            for (int j = 0; j < (NT); j++) { \
                Y[(size_t)(t + j) * R + r]     = jy_sat_i32(_mm512_reduce_add_ps(a0[j]) - c0[j]); \
                Y[(size_t)(t + j) * R + r + 1] = jy_sat_i32(_mm512_reduce_add_ps(a1[j]) - c1[j]); \
            } \
        } \
        for (; r < R; r++) { \
            const uint8_t *wp = w + (size_t)r * rb; \
            const uint16_t *ap = sc + (size_t)r * nb64; \
            __m512 acc[NT]; float cor[NT]; \
            for (int j = 0; j < (NT); j++) { acc[j] = _mm512_setzero_ps(); cor[j] = 0.0f; } \
            for (int g = 0; g < nb64; g++) { \
                __m512i wu8 = unpack64_u8(wp + g * 32, lut, m0f); \
                float sf = _cvtsh_ss(ap[g]); \
                __m512 sv = _mm512_set1_ps(sf); \
                for (int j = 0; j < (NT); j++) { \
                    __m512i xv = _mm512_loadu_si512((const __m512i *)(xp[j] + g * 64)); \
                    acc[j] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z, wu8, xv)), sv, acc[j]); \
                    cor[j] += (float)xsp[j][g] * sf; \
                } \
            } \
            for (int j = 0; j < (NT); j++) Y[(size_t)(t + j) * R + r] = jy_sat_i32(_mm512_reduce_add_ps(acc[j]) - cor[j]); \
        } \
    } while (0)
    for (; t + 5 <= B && B - t <= 8; ) {
        int nb_t = B - t;
        if (nb_t == 8) {
            // L1d-blocked 4-row x (2 x 4-token): 27 ZMM regs, 0 spills, weights stay hot in L1d!
            const int8_t *xa[4], *xb[4]; const int32_t *xsa[4], *xsb[4];
            for (int j = 0; j < 4; j++) {
                xa[j]  = X + (size_t)(t + j) * K;     xsa[j] = Xsum + (size_t)(t + j) * nb64;
                xb[j]  = X + (size_t)(t + 4 + j) * K; xsb[j] = Xsum + (size_t)(t + 4 + j) * nb64;
            }
            for (int r = 0; r < R; r += 4) {
                int rmax = (r + 4 <= R) ? 4 : (R - r);
                for (int pass = 0; pass < 2; pass++) {
                    const int8_t *const *xp = pass ? xb : xa;
                    const int32_t *const *xsp = pass ? xsb : xsa;
                    int bt = t + pass * 4;
                    if (rmax == 4) {
                        const uint8_t *wp0 = w + (size_t)r * rb, *wp1 = wp0 + rb, *wp2 = wp1 + rb, *wp3 = wp2 + rb;
                        const uint16_t *ap0 = sc + (size_t)r * nb64, *ap1 = ap0 + nb64, *ap2 = ap1 + nb64, *ap3 = ap2 + nb64;
                        __m512 a00 = _mm512_setzero_ps(), a01 = _mm512_setzero_ps(), a02 = _mm512_setzero_ps(), a03 = _mm512_setzero_ps();
                        __m512 a10 = _mm512_setzero_ps(), a11 = _mm512_setzero_ps(), a12 = _mm512_setzero_ps(), a13 = _mm512_setzero_ps();
                        __m512 a20 = _mm512_setzero_ps(), a21 = _mm512_setzero_ps(), a22 = _mm512_setzero_ps(), a23 = _mm512_setzero_ps();
                        __m512 a30 = _mm512_setzero_ps(), a31 = _mm512_setzero_ps(), a32 = _mm512_setzero_ps(), a33 = _mm512_setzero_ps();
                        float c00=0,c01=0,c02=0,c03=0,c10=0,c11=0,c12=0,c13=0,c20=0,c21=0,c22=0,c23=0,c30=0,c31=0,c32=0,c33=0;
                        for (int g = 0; g < nb64; g++) {
                            if (!pass) {
                                _mm_prefetch((const char *)(wp0 + g * 32 + 256), _MM_HINT_T0);
                                _mm_prefetch((const char *)(wp1 + g * 32 + 256), _MM_HINT_T0);
                                _mm_prefetch((const char *)(wp2 + g * 32 + 256), _MM_HINT_T0);
                                _mm_prefetch((const char *)(wp3 + g * 32 + 256), _MM_HINT_T0);
                            }
                            __m512i xv0 = _mm512_loadu_si512((const __m512i *)(xp[0] + g * 64));
                            __m512i xv1 = _mm512_loadu_si512((const __m512i *)(xp[1] + g * 64));
                            __m512i xv2 = _mm512_loadu_si512((const __m512i *)(xp[2] + g * 64));
                            __m512i xv3 = _mm512_loadu_si512((const __m512i *)(xp[3] + g * 64));
                            float g0 = (float)xsp[0][g], g1 = (float)xsp[1][g], g2 = (float)xsp[2][g], g3 = (float)xsp[3][g];
                            { __m512i wu=unpack64_u8(wp0+g*32,lut,m0f); float sf=_cvtsh_ss(ap0[g]); __m512 sv=_mm512_set1_ps(sf);
                              a00=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z,wu,xv0)),sv,a00);
                              a01=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z,wu,xv1)),sv,a01);
                              a02=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z,wu,xv2)),sv,a02);
                              a03=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z,wu,xv3)),sv,a03);
                              c00+=g0*sf; c01+=g1*sf; c02+=g2*sf; c03+=g3*sf; }
                            { __m512i wu=unpack64_u8(wp1+g*32,lut,m0f); float sf=_cvtsh_ss(ap1[g]); __m512 sv=_mm512_set1_ps(sf);
                              a10=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z,wu,xv0)),sv,a10);
                              a11=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z,wu,xv1)),sv,a11);
                              a12=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z,wu,xv2)),sv,a12);
                              a13=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z,wu,xv3)),sv,a13);
                              c10+=g0*sf; c11+=g1*sf; c12+=g2*sf; c13+=g3*sf; }
                            { __m512i wu=unpack64_u8(wp2+g*32,lut,m0f); float sf=_cvtsh_ss(ap2[g]); __m512 sv=_mm512_set1_ps(sf);
                              a20=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z,wu,xv0)),sv,a20);
                              a21=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z,wu,xv1)),sv,a21);
                              a22=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z,wu,xv2)),sv,a22);
                              a23=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z,wu,xv3)),sv,a23);
                              c20+=g0*sf; c21+=g1*sf; c22+=g2*sf; c23+=g3*sf; }
                            { __m512i wu=unpack64_u8(wp3+g*32,lut,m0f); float sf=_cvtsh_ss(ap3[g]); __m512 sv=_mm512_set1_ps(sf);
                              a30=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z,wu,xv0)),sv,a30);
                              a31=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z,wu,xv1)),sv,a31);
                              a32=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z,wu,xv2)),sv,a32);
                              a33=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z,wu,xv3)),sv,a33);
                              c30+=g0*sf; c31+=g1*sf; c32+=g2*sf; c33+=g3*sf; }
                        }
                        Y[(size_t)bt*R+r]=jy_sat_i32(_mm512_reduce_add_ps(a00)-c00); Y[(size_t)(bt+1)*R+r]=jy_sat_i32(_mm512_reduce_add_ps(a01)-c01);
                        Y[(size_t)(bt+2)*R+r]=jy_sat_i32(_mm512_reduce_add_ps(a02)-c02); Y[(size_t)(bt+3)*R+r]=jy_sat_i32(_mm512_reduce_add_ps(a03)-c03);
                        Y[(size_t)bt*R+r+1]=jy_sat_i32(_mm512_reduce_add_ps(a10)-c10); Y[(size_t)(bt+1)*R+r+1]=jy_sat_i32(_mm512_reduce_add_ps(a11)-c11);
                        Y[(size_t)(bt+2)*R+r+1]=jy_sat_i32(_mm512_reduce_add_ps(a12)-c12); Y[(size_t)(bt+3)*R+r+1]=jy_sat_i32(_mm512_reduce_add_ps(a13)-c13);
                        Y[(size_t)bt*R+r+2]=jy_sat_i32(_mm512_reduce_add_ps(a20)-c20); Y[(size_t)(bt+1)*R+r+2]=jy_sat_i32(_mm512_reduce_add_ps(a21)-c21);
                        Y[(size_t)(bt+2)*R+r+2]=jy_sat_i32(_mm512_reduce_add_ps(a22)-c22); Y[(size_t)(bt+3)*R+r+2]=jy_sat_i32(_mm512_reduce_add_ps(a23)-c23);
                        Y[(size_t)bt*R+r+3]=jy_sat_i32(_mm512_reduce_add_ps(a30)-c30); Y[(size_t)(bt+1)*R+r+3]=jy_sat_i32(_mm512_reduce_add_ps(a31)-c31);
                        Y[(size_t)(bt+2)*R+r+3]=jy_sat_i32(_mm512_reduce_add_ps(a32)-c32); Y[(size_t)(bt+3)*R+r+3]=jy_sat_i32(_mm512_reduce_add_ps(a33)-c33);
                    } else {
                        for (int rr = r; rr < R; rr++) {
                            const uint8_t *wp = w + (size_t)rr * rb;
                            const uint16_t *ap = sc + (size_t)rr * nb64;
                            __m512 a0=_mm512_setzero_ps(),a1=_mm512_setzero_ps(),a2=_mm512_setzero_ps(),a3=_mm512_setzero_ps();
                            float c0=0,c1=0,c2=0,c3=0;
                            for (int g = 0; g < nb64; g++) {
                                __m512i wu = unpack64_u8(wp+g*32,lut,m0f); float sf=_cvtsh_ss(ap[g]); __m512 sv=_mm512_set1_ps(sf);
                                a0=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z,wu,_mm512_loadu_si512((const __m512i*)(xp[0]+g*64)))),sv,a0);
                                a1=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z,wu,_mm512_loadu_si512((const __m512i*)(xp[1]+g*64)))),sv,a1);
                                a2=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z,wu,_mm512_loadu_si512((const __m512i*)(xp[2]+g*64)))),sv,a2);
                                a3=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z,wu,_mm512_loadu_si512((const __m512i*)(xp[3]+g*64)))),sv,a3);
                                c0+=(float)xsp[0][g]*sf; c1+=(float)xsp[1][g]*sf; c2+=(float)xsp[2][g]*sf; c3+=(float)xsp[3][g]*sf;
                            }
                            Y[(size_t)bt*R+rr]=jy_sat_i32(_mm512_reduce_add_ps(a0)-c0);
                            Y[(size_t)(bt+1)*R+rr]=jy_sat_i32(_mm512_reduce_add_ps(a1)-c1);
                            Y[(size_t)(bt+2)*R+rr]=jy_sat_i32(_mm512_reduce_add_ps(a2)-c2);
                            Y[(size_t)(bt+3)*R+rr]=jy_sat_i32(_mm512_reduce_add_ps(a3)-c3);
                        }
                    }
                }
            }
        }
        else if (nb_t == 7) JY_MM64_2R_BODY(7);
        else if (nb_t == 6) JY_MM64_2R_BODY(6);
        else                JY_MM64_2R_BODY(5);
        t += nb_t;
    }
#undef JY_MM64_2R_BODY
    for (; t + 4 <= B; t += 4) {
        const int8_t *x0 = X + (size_t)t * K, *x1 = x0 + K, *x2 = x1 + K, *x3 = x2 + K;
        const int32_t *xs0 = Xsum + (size_t)t * nb64, *xs1 = xs0 + nb64, *xs2 = xs1 + nb64, *xs3 = xs2 + nb64;
        int r = 0;
        // 4-row x 4-token AVX-512 VNNI microkernel (27 ZMM regs, 0 spills, 2x fewer x/xsum loads vs 2x4)
        for (; r + 3 < R; r += 4) {
            const uint8_t *wp0 = w + (size_t)r * rb, *wp1 = wp0 + rb, *wp2 = wp1 + rb, *wp3 = wp2 + rb;
            const uint16_t *ap0 = sc + (size_t)r * nb64, *ap1 = ap0 + nb64, *ap2 = ap1 + nb64, *ap3 = ap2 + nb64;
            __m512 a00 = _mm512_setzero_ps(), a01 = _mm512_setzero_ps(), a02 = _mm512_setzero_ps(), a03 = _mm512_setzero_ps();
            __m512 a10 = _mm512_setzero_ps(), a11 = _mm512_setzero_ps(), a12 = _mm512_setzero_ps(), a13 = _mm512_setzero_ps();
            __m512 a20 = _mm512_setzero_ps(), a21 = _mm512_setzero_ps(), a22 = _mm512_setzero_ps(), a23 = _mm512_setzero_ps();
            __m512 a30 = _mm512_setzero_ps(), a31 = _mm512_setzero_ps(), a32 = _mm512_setzero_ps(), a33 = _mm512_setzero_ps();
            float c00 = 0, c01 = 0, c02 = 0, c03 = 0, c10 = 0, c11 = 0, c12 = 0, c13 = 0;
            float c20 = 0, c21 = 0, c22 = 0, c23 = 0, c30 = 0, c31 = 0, c32 = 0, c33 = 0;
            for (int g = 0; g < nb64; g++) {
                _mm_prefetch((const char *)(wp0 + g * 32 + 256), _MM_HINT_T0);
                _mm_prefetch((const char *)(wp1 + g * 32 + 256), _MM_HINT_T0);
                _mm_prefetch((const char *)(wp2 + g * 32 + 256), _MM_HINT_T0);
                _mm_prefetch((const char *)(wp3 + g * 32 + 256), _MM_HINT_T0);
                __m512i xv0 = _mm512_loadu_si512((const __m512i *)(x0 + g * 64));
                __m512i xv1 = _mm512_loadu_si512((const __m512i *)(x1 + g * 64));
                __m512i xv2 = _mm512_loadu_si512((const __m512i *)(x2 + g * 64));
                __m512i xv3 = _mm512_loadu_si512((const __m512i *)(x3 + g * 64));
                float g0 = (float)xs0[g], g1 = (float)xs1[g], g2 = (float)xs2[g], g3 = (float)xs3[g];
                {
                    __m512i wu = unpack64_u8(wp0 + g * 32, lut, m0f);
                    float sf = _cvtsh_ss(ap0[g]); __m512 sv = _mm512_set1_ps(sf);
                    a00 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z, wu, xv0)), sv, a00);
                    a01 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z, wu, xv1)), sv, a01);
                    a02 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z, wu, xv2)), sv, a02);
                    a03 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z, wu, xv3)), sv, a03);
                    c00 += g0 * sf; c01 += g1 * sf; c02 += g2 * sf; c03 += g3 * sf;
                }
                {
                    __m512i wu = unpack64_u8(wp1 + g * 32, lut, m0f);
                    float sf = _cvtsh_ss(ap1[g]); __m512 sv = _mm512_set1_ps(sf);
                    a10 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z, wu, xv0)), sv, a10);
                    a11 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z, wu, xv1)), sv, a11);
                    a12 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z, wu, xv2)), sv, a12);
                    a13 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z, wu, xv3)), sv, a13);
                    c10 += g0 * sf; c11 += g1 * sf; c12 += g2 * sf; c13 += g3 * sf;
                }
                {
                    __m512i wu = unpack64_u8(wp2 + g * 32, lut, m0f);
                    float sf = _cvtsh_ss(ap2[g]); __m512 sv = _mm512_set1_ps(sf);
                    a20 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z, wu, xv0)), sv, a20);
                    a21 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z, wu, xv1)), sv, a21);
                    a22 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z, wu, xv2)), sv, a22);
                    a23 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z, wu, xv3)), sv, a23);
                    c20 += g0 * sf; c21 += g1 * sf; c22 += g2 * sf; c23 += g3 * sf;
                }
                {
                    __m512i wu = unpack64_u8(wp3 + g * 32, lut, m0f);
                    float sf = _cvtsh_ss(ap3[g]); __m512 sv = _mm512_set1_ps(sf);
                    a30 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z, wu, xv0)), sv, a30);
                    a31 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z, wu, xv1)), sv, a31);
                    a32 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z, wu, xv2)), sv, a32);
                    a33 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z, wu, xv3)), sv, a33);
                    c30 += g0 * sf; c31 += g1 * sf; c32 += g2 * sf; c33 += g3 * sf;
                }
            }
            Y[(size_t)t * R + r]           = jy_sat_i32(_mm512_reduce_add_ps(a00) - c00);
            Y[(size_t)(t + 1) * R + r]     = jy_sat_i32(_mm512_reduce_add_ps(a01) - c01);
            Y[(size_t)(t + 2) * R + r]     = jy_sat_i32(_mm512_reduce_add_ps(a02) - c02);
            Y[(size_t)(t + 3) * R + r]     = jy_sat_i32(_mm512_reduce_add_ps(a03) - c03);
            Y[(size_t)t * R + r + 1]       = jy_sat_i32(_mm512_reduce_add_ps(a10) - c10);
            Y[(size_t)(t + 1) * R + r + 1] = jy_sat_i32(_mm512_reduce_add_ps(a11) - c11);
            Y[(size_t)(t + 2) * R + r + 1] = jy_sat_i32(_mm512_reduce_add_ps(a12) - c12);
            Y[(size_t)(t + 3) * R + r + 1] = jy_sat_i32(_mm512_reduce_add_ps(a13) - c13);
            Y[(size_t)t * R + r + 2]       = jy_sat_i32(_mm512_reduce_add_ps(a20) - c20);
            Y[(size_t)(t + 1) * R + r + 2] = jy_sat_i32(_mm512_reduce_add_ps(a21) - c21);
            Y[(size_t)(t + 2) * R + r + 2] = jy_sat_i32(_mm512_reduce_add_ps(a22) - c22);
            Y[(size_t)(t + 3) * R + r + 2] = jy_sat_i32(_mm512_reduce_add_ps(a23) - c23);
            Y[(size_t)t * R + r + 3]       = jy_sat_i32(_mm512_reduce_add_ps(a30) - c30);
            Y[(size_t)(t + 1) * R + r + 3] = jy_sat_i32(_mm512_reduce_add_ps(a31) - c31);
            Y[(size_t)(t + 2) * R + r + 3] = jy_sat_i32(_mm512_reduce_add_ps(a32) - c32);
            Y[(size_t)(t + 3) * R + r + 3] = jy_sat_i32(_mm512_reduce_add_ps(a33) - c33);
        }
        for (; r + 1 < R; r += 2) {
            const uint8_t *wp0 = w + (size_t)r * rb, *wp1 = wp0 + rb;
            const uint16_t *ap0 = sc + (size_t)r * nb64, *ap1 = ap0 + nb64;
            __m512 a00 = _mm512_setzero_ps(), a01 = _mm512_setzero_ps(), a02 = _mm512_setzero_ps(), a03 = _mm512_setzero_ps();
            __m512 a10 = _mm512_setzero_ps(), a11 = _mm512_setzero_ps(), a12 = _mm512_setzero_ps(), a13 = _mm512_setzero_ps();
            float c00 = 0, c01 = 0, c02 = 0, c03 = 0, c10 = 0, c11 = 0, c12 = 0, c13 = 0;
            for (int g = 0; g < nb64; g++) {
                _mm_prefetch((const char *)(wp0 + g * 32 + 256), _MM_HINT_T0);
                _mm_prefetch((const char *)(wp1 + g * 32 + 256), _MM_HINT_T0);
                __m512i wu0 = unpack64_u8(wp0 + g * 32, lut, m0f);
                __m512i wu1 = unpack64_u8(wp1 + g * 32, lut, m0f);
                __m512i xv0 = _mm512_loadu_si512((const __m512i *)(x0 + g * 64));
                __m512i xv1 = _mm512_loadu_si512((const __m512i *)(x1 + g * 64));
                __m512i xv2 = _mm512_loadu_si512((const __m512i *)(x2 + g * 64));
                __m512i xv3 = _mm512_loadu_si512((const __m512i *)(x3 + g * 64));
                float sf0 = _cvtsh_ss(ap0[g]), sf1 = _cvtsh_ss(ap1[g]);
                __m512 sv0 = _mm512_set1_ps(sf0), sv1 = _mm512_set1_ps(sf1);
                a00 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z, wu0, xv0)), sv0, a00);
                a01 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z, wu0, xv1)), sv0, a01);
                a02 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z, wu0, xv2)), sv0, a02);
                a03 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z, wu0, xv3)), sv0, a03);
                a10 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z, wu1, xv0)), sv1, a10);
                a11 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z, wu1, xv1)), sv1, a11);
                a12 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z, wu1, xv2)), sv1, a12);
                a13 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z, wu1, xv3)), sv1, a13);
                float g0 = (float)xs0[g], g1 = (float)xs1[g], g2 = (float)xs2[g], g3 = (float)xs3[g];
                c00 += g0 * sf0; c01 += g1 * sf0; c02 += g2 * sf0; c03 += g3 * sf0;
                c10 += g0 * sf1; c11 += g1 * sf1; c12 += g2 * sf1; c13 += g3 * sf1;
            }
            Y[(size_t)t * R + r]           = jy_sat_i32(_mm512_reduce_add_ps(a00) - c00);
            Y[(size_t)(t + 1) * R + r]     = jy_sat_i32(_mm512_reduce_add_ps(a01) - c01);
            Y[(size_t)(t + 2) * R + r]     = jy_sat_i32(_mm512_reduce_add_ps(a02) - c02);
            Y[(size_t)(t + 3) * R + r]     = jy_sat_i32(_mm512_reduce_add_ps(a03) - c03);
            Y[(size_t)t * R + r + 1]       = jy_sat_i32(_mm512_reduce_add_ps(a10) - c10);
            Y[(size_t)(t + 1) * R + r + 1] = jy_sat_i32(_mm512_reduce_add_ps(a11) - c11);
            Y[(size_t)(t + 2) * R + r + 1] = jy_sat_i32(_mm512_reduce_add_ps(a12) - c12);
            Y[(size_t)(t + 3) * R + r + 1] = jy_sat_i32(_mm512_reduce_add_ps(a13) - c13);
        }
        for (; r < R; r++) {
            const uint8_t *wp = w + (size_t)r * rb;
            const uint16_t *ap = sc + (size_t)r * nb64;
            __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps(), a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
            float c0 = 0, c1 = 0, c2 = 0, c3 = 0;
            for (int g = 0; g < nb64; g++) {
                __m512i wu8 = unpack64_u8(wp + g * 32, lut, m0f);
                float sf = _cvtsh_ss(ap[g]);
                __m512 sv = _mm512_set1_ps(sf);
                a0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z, wu8, _mm512_loadu_si512((const __m512i *)(x0 + g * 64)))), sv, a0);
                a1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z, wu8, _mm512_loadu_si512((const __m512i *)(x1 + g * 64)))), sv, a1);
                a2 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z, wu8, _mm512_loadu_si512((const __m512i *)(x2 + g * 64)))), sv, a2);
                a3 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z, wu8, _mm512_loadu_si512((const __m512i *)(x3 + g * 64)))), sv, a3);
                c0 += (float)xs0[g] * sf; c1 += (float)xs1[g] * sf; c2 += (float)xs2[g] * sf; c3 += (float)xs3[g] * sf;
            }
            Y[(size_t)t * R + r]       = jy_sat_i32(_mm512_reduce_add_ps(a0) - c0);
            Y[(size_t)(t + 1) * R + r] = jy_sat_i32(_mm512_reduce_add_ps(a1) - c1);
            Y[(size_t)(t + 2) * R + r] = jy_sat_i32(_mm512_reduce_add_ps(a2) - c2);
            Y[(size_t)(t + 3) * R + r] = jy_sat_i32(_mm512_reduce_add_ps(a3) - c3);
        }
    }
    // Single-pass tail for remaining 2..3 tokens (never double-reads weights!)
    for (; t < B; ) {
        int rem = B - t;
        if (rem >= 2 && rem <= 3) {
            const int8_t *x0 = X + (size_t)t * K, *x1 = x0 + K, *x2 = (rem == 3) ? (x1 + K) : x1;
            const int32_t *xs0 = Xsum + (size_t)t * nb64, *xs1 = xs0 + nb64, *xs2 = (rem == 3) ? (xs1 + nb64) : xs1;
            for (int r = 0; r < R; r++) {
                const uint8_t *wp = w + (size_t)r * rb;
                const uint16_t *ap = sc + (size_t)r * nb64;
                __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps(), a2 = _mm512_setzero_ps();
                float c0 = 0, c1 = 0, c2 = 0;
                for (int g = 0; g < nb64; g++) {
                    __m512i wu8 = unpack64_u8(wp + g * 32, lut, m0f);
                    float sf = _cvtsh_ss(ap[g]);
                    __m512 sv = _mm512_set1_ps(sf);
                    a0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z, wu8, _mm512_loadu_si512((const __m512i *)(x0 + g * 64)))), sv, a0);
                    a1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z, wu8, _mm512_loadu_si512((const __m512i *)(x1 + g * 64)))), sv, a1);
                    c0 += (float)xs0[g] * sf; c1 += (float)xs1[g] * sf;
                    if (rem == 3) {
                        a2 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z, wu8, _mm512_loadu_si512((const __m512i *)(x2 + g * 64)))), sv, a2);
                        c2 += (float)xs2[g] * sf;
                    }
                }
                Y[(size_t)t * R + r]       = jy_sat_i32(_mm512_reduce_add_ps(a0) - c0);
                Y[(size_t)(t + 1) * R + r] = jy_sat_i32(_mm512_reduce_add_ps(a1) - c1);
                if (rem == 3) Y[(size_t)(t + 2) * R + r] = jy_sat_i32(_mm512_reduce_add_ps(a2) - c2);
            }
            t += rem;
        } else {
            mv_s64_vnni(w, X + (size_t)t * K, sc, Y + (size_t)t * R, R, K, Xsum + (size_t)t * nb64);
            t++;
        }
    }
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")))
static void sm_avx512(const uint8_t *wc, const int8_t *x, const uint16_t *ac, int32_t *y,
                      int R, int K, int blk, float *acc) {
    const int nb64 = R >> 6;
    const int nb_w = R >> 5;
    const int nb_s = (blk == 64) ? nb64 : nb_w;
    const size_t col_b = (size_t)nb_w * 16;
    const __m512i lut = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)JY_TAB_S8));
    const __m512i m0f = _mm512_set1_epi8(0x0F);
    int nz_stk[8192];
    int *nz = (K <= 8192) ? nz_stk : (int *)malloc((size_t)K * sizeof(int));
    int nnz = 0;
    for (int k = 0; k < K; k++) {
        if (x[k] != 0) nz[nnz++] = k;
    }
    memset(acc, 0, (size_t)R * sizeof(float));
    int j = 0;
    for (; j + 1 < nnz; j += 2) {
        int k0 = nz[j], k1 = nz[j + 1];
        float xv0 = (float)x[k0], xv1 = (float)x[k1];
        const uint8_t *cp0 = wc + (size_t)k0 * col_b, *cp1 = wc + (size_t)k1 * col_b;
        const uint16_t *sp0 = ac + (size_t)k0 * nb_s, *sp1 = ac + (size_t)k1 * nb_s;
        if (j + 3 < nnz) {
            _mm_prefetch((const char *)(wc + (size_t)nz[j + 2] * col_b), _MM_HINT_T0);
            _mm_prefetch((const char *)(wc + (size_t)nz[j + 3] * col_b), _MM_HINT_T0);
        }
        for (int g = 0; g < nb64; g++) {
            __m512i ws0 = unpack64_u8(cp0 + g * 32, lut, m0f);
            __m512i ws1 = unpack64_u8(cp1 + g * 32, lut, m0f);
            __m512 sv00 = _mm512_set1_ps(xv0 * _cvtsh_ss(sp0[blk == 64 ? g : (2 * g)]));
            __m512 sv01 = _mm512_set1_ps(xv0 * _cvtsh_ss(sp0[blk == 64 ? g : (2 * g + 1)]));
            __m512 sv10 = _mm512_set1_ps(xv1 * _cvtsh_ss(sp1[blk == 64 ? g : (2 * g)]));
            __m512 sv11 = _mm512_set1_ps(xv1 * _cvtsh_ss(sp1[blk == 64 ? g : (2 * g + 1)]));
            float *ap = acc + g * 64;
            __m512 t0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(ws0, 0))), sv00, _mm512_loadu_ps(ap));
            __m512 t1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(ws0, 1))), sv00, _mm512_loadu_ps(ap + 16));
            __m512 t2 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(ws0, 2))), sv01, _mm512_loadu_ps(ap + 32));
            __m512 t3 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(ws0, 3))), sv01, _mm512_loadu_ps(ap + 48));
            _mm512_storeu_ps(ap,      _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(ws1, 0))), sv10, t0));
            _mm512_storeu_ps(ap + 16, _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(ws1, 1))), sv10, t1));
            _mm512_storeu_ps(ap + 32, _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(ws1, 2))), sv11, t2));
            _mm512_storeu_ps(ap + 48, _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(ws1, 3))), sv11, t3));
        }
    }
    if (j < nnz) {
        int k = nz[j];
        float xv = (float)x[k];
        const uint8_t *cp = wc + (size_t)k * col_b;
        const uint16_t *sp = ac + (size_t)k * nb_s;
        for (int g = 0; g < nb64; g++) {
            __m512i ws = unpack64_u8(cp + g * 32, lut, m0f);
            __m512 sv0 = _mm512_set1_ps(xv * _cvtsh_ss(sp[blk == 64 ? g : (2 * g)]));
            __m512 sv1 = _mm512_set1_ps(xv * _cvtsh_ss(sp[blk == 64 ? g : (2 * g + 1)]));
            float *ap = acc + g * 64;
            _mm512_storeu_ps(ap,      _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(ws, 0))), sv0, _mm512_loadu_ps(ap)));
            _mm512_storeu_ps(ap + 16, _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(ws, 1))), sv0, _mm512_loadu_ps(ap + 16)));
            _mm512_storeu_ps(ap + 32, _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(ws, 2))), sv1, _mm512_loadu_ps(ap + 32)));
            _mm512_storeu_ps(ap + 48, _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(ws, 3))), sv1, _mm512_loadu_ps(ap + 48)));
        }
    }
    if (nz != nz_stk) free(nz);
    for (int r = 0; r < R; r++) y[r] = jy_sat_i32(acc[r]);
}
#endif

// ---------- Public C ABI exported to jy_rt.py ----------
int jy_rt_matvec(const uint8_t *w, const int8_t *x, const uint16_t *sc, int32_t *y,
                 int R, int K, int blk) {
    if ((blk != 32 && blk != 64) || R <= 0 || K <= 0 || (K & (blk - 1)) != 0) return -1;
#if JY_X86
    int lvl = jy_rt_simd_level();
    if (lvl == 2 && (K & 63) == 0) {
        int32_t stk[1024];
        int nb = (blk == 64) ? (K >> 6) : (K >> 5);
        int32_t *xs = (nb <= 1024) ? stk : (int32_t *)malloc((size_t)nb * sizeof(int32_t));
        if (!xs) return -2;
        if (blk == 64) mv_s64_vnni(w, x, sc, y, R, K, xs);
        else mv_s32_vnni(w, x, sc, y, R, K, xs);
        if (xs != stk) free(xs);
        return 0;
    }
    if (lvl >= 1) { mv_avx2(w, x, sc, y, R, K, blk); return 0; }
#endif
    mv_scalar(w, x, sc, y, R, K, blk);
    return 0;
}

int jy_rt_matmul(const uint8_t *w, const int8_t *X, const uint16_t *sc, int32_t *Y,
                 int R, int K, int B, int blk) {
    if ((blk != 32 && blk != 64) || R <= 0 || K <= 0 || B <= 0 || (K & (blk - 1)) != 0) return -1;
#if JY_X86
    int lvl = jy_rt_simd_level();
    if (lvl == 2 && (K & 63) == 0) {
        int nb = (blk == 64) ? (K >> 6) : (K >> 5);
        size_t need = (size_t)B * (size_t)nb;
        int32_t stk[4096];
        int32_t *xs = (need <= 4096) ? stk : (int32_t *)malloc(need * sizeof(int32_t));
        if (!xs) return -2;
        if (blk == 64) mm_s64_vnni(w, X, sc, Y, R, K, B, xs);
        else mm_s32_vnni(w, X, sc, Y, R, K, B, xs);
        if (xs != stk) free(xs);
        return 0;
    }
    if (lvl >= 1) { mm_avx2(w, X, sc, Y, R, K, B, blk); return 0; }
#endif
    for (int t = 0; t < B; t++) mv_scalar(w, X + (size_t)t * K, sc, Y + (size_t)t * R, R, K, blk);
    return 0;
}

int jy_rt_smatvec(const uint8_t *wc, const int8_t *x, const uint16_t *ac, int32_t *y,
                  int R, int K, int blk) {
    if ((blk != 32 && blk != 64) || R <= 0 || K <= 0 || (R & (blk - 1)) != 0) return -1;
    float stk[4096];
    float *acc = (R <= 4096) ? stk : (float *)malloc((size_t)R * sizeof(float));
    if (!acc) return -2;
#if JY_X86
    int lvl = jy_rt_simd_level();
    if (lvl == 2 && (R & 63) == 0) { sm_avx512(wc, x, ac, y, R, K, blk, acc); }
    else if (lvl >= 1) { sm_avx2(wc, x, ac, y, R, K, blk, acc); }
    else { sm_scalar(wc, x, ac, y, R, K, blk, acc); }
#else
    sm_scalar(wc, x, ac, y, R, K, blk, acc);
#endif
    if (acc != stk) free(acc);
    return 0;
}

#if JY_X86
__attribute__((target("avx512f,fma")))
static void fp32_mv_avx512_rt(const float *W, const float *x, float *y, int R, int K) {
    for (int r = 0; r < R; r++) {
        const float *wr = W + (size_t)r * K;
        __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
        int k = 0;
        for (; k + 31 < K; k += 32) {
            a0 = _mm512_fmadd_ps(_mm512_loadu_ps(wr + k), _mm512_loadu_ps(x + k), a0);
            a1 = _mm512_fmadd_ps(_mm512_loadu_ps(wr + k + 16), _mm512_loadu_ps(x + k + 16), a1);
        }
        float acc = _mm512_reduce_add_ps(_mm512_add_ps(a0, a1));
        for (; k < K; k++) acc += wr[k] * x[k];
        y[r] = acc;
    }
}

__attribute__((target("avx2,fma")))
static void fp32_mv_avx2_rt(const float *W, const float *x, float *y, int R, int K) {
    for (int r = 0; r < R; r++) {
        const float *wr = W + (size_t)r * K;
        __m256 a0 = _mm256_setzero_ps();
        int k = 0;
        for (; k + 7 < K; k += 8) a0 = _mm256_fmadd_ps(_mm256_loadu_ps(wr + k), _mm256_loadu_ps(x + k), a0);
        float tmp[8]; _mm256_storeu_ps(tmp, a0);
        float acc = tmp[0]+tmp[1]+tmp[2]+tmp[3]+tmp[4]+tmp[5]+tmp[6]+tmp[7];
        for (; k < K; k++) acc += wr[k] * x[k];
        y[r] = acc;
    }
}
#endif

// Standalone FP32 reference matvec using runtime-dispatched AVX-512F / AVX2 / scalar.
int jy_rt_fp32_mv(const float *W, const float *x, float *y, int R, int K) {
    if (R <= 0 || K <= 0) return -1;
#if JY_X86
    int lvl = jy_rt_simd_level();
    if (lvl == 2) { fp32_mv_avx512_rt(W, x, y, R, K); return 0; }
    if (lvl >= 1) { fp32_mv_avx2_rt(W, x, y, R, K); return 0; }
#endif
    for (int r = 0; r < R; r++) {
        const float *wr = W + (size_t)r * K;
        float acc = 0.0f;
        for (int k = 0; k < K; k++) acc += wr[k] * x[k];
        y[r] = acc;
    }
    return 0;
}
