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

// ---------- AVX-512F + BW + VL + VNNI (vpdpbusd) fast paths ----------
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

// ---------- Public C ABI exported to jy_rt.py ----------

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")))
static void mv_s64_vnni(const uint8_t *w, const int8_t *x, const uint16_t *sc, int32_t *y,
                        int R, int K, int32_t *xsum) {
    const int nb64 = K >> 6;
    precomp_xsum64(x, xsum, K);
    const __m512i lut = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)JY_TAB_U8));
    const __m512i m0f = _mm512_set1_epi8(0x0F);
    const __m512i z = _mm512_setzero_si512();
    int r = 0;
    for (; r + 1 < R; r += 2) {
        const uint8_t *wp0 = w + (size_t)r * nb64 * 32;
        const uint8_t *wp1 = wp0 + (size_t)nb64 * 32;
        const uint16_t *ap0 = sc + (size_t)r * nb64;
        const uint16_t *ap1 = ap0 + nb64;
        __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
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
            float sc0 = _cvtsh_ss(ap0[g]), sc1 = _cvtsh_ss(ap1[g]);
            acc0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(d0), _mm512_set1_ps(sc0), acc0);
            acc1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(d1), _mm512_set1_ps(sc1), acc1);
            xcor0 += (float)xsum[g] * sc0;
            xcor1 += (float)xsum[g] * sc1;
        }
        y[r]     = jy_sat_i32(_mm512_reduce_add_ps(acc0) - xcor0);
        y[r + 1] = jy_sat_i32(_mm512_reduce_add_ps(acc1) - xcor1);
    }
    if (r < R) {
        const uint8_t *wp = w + (size_t)r * nb64 * 32;
        const uint16_t *ap = sc + (size_t)r * nb64;
        __m512 acc = _mm512_setzero_ps();
        float xcor = 0.0f;
        for (int g = 0; g < nb64; g++) {
            __m512i xv = _mm512_loadu_si512((const __m512i *)(x + g * 64));
            __m256i r0 = _mm256_loadu_si256((const __m256i *)(wp + g * 32));
            __m128i b0 = _mm256_castsi256_si128(r0), b1 = _mm256_extracti128_si256(r0, 1);
            __m512i n0 = _mm512_inserti32x4(_mm512_inserti32x4(_mm512_inserti32x4(_mm512_castsi128_si512(b0), _mm_srli_epi16(b0, 4), 1), b1, 2), _mm_srli_epi16(b1, 4), 3);
            __m512i d0 = _mm512_dpbusd_epi32(z, _mm512_shuffle_epi8(lut, _mm512_and_si512(n0, m0f)), xv);
            float sf = _cvtsh_ss(ap[g]);
            acc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(d0), _mm512_set1_ps(sf), acc);
            xcor += (float)xsum[g] * sf;
        }
        y[r] = jy_sat_i32(_mm512_reduce_add_ps(acc) - xcor);
    }
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")))
static void mm_s64_vnni(const uint8_t *w, const int8_t *X, const uint16_t *sc, int32_t *Y,
                        int R, int K, int B, int32_t *Xsum) {
    const int nb64 = K >> 6;
    for (int t = 0; t < B; t++) precomp_xsum64(X + (size_t)t * K, Xsum + (size_t)t * nb64, K);
    const __m512i lut = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)JY_TAB_U8));
    const __m512i m0f = _mm512_set1_epi8(0x0F);
    const __m512i z = _mm512_setzero_si512();
    int t = 0;
    for (; t + 4 <= B; t += 4) {
        const int8_t *x0 = X + (size_t)t * K, *x1 = x0 + K, *x2 = x1 + K, *x3 = x2 + K;
        const int32_t *xs0 = Xsum + (size_t)t * nb64, *xs1 = xs0 + nb64, *xs2 = xs1 + nb64, *xs3 = xs2 + nb64;
        for (int r = 0; r < R; r++) {
            const uint8_t *wp = w + (size_t)r * nb64 * 32;
            const uint16_t *ap = sc + (size_t)r * nb64;
            __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps(), a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
            float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
            for (int g = 0; g < nb64; g++) {
                __m256i r0 = _mm256_loadu_si256((const __m256i *)(wp + g * 32));
                __m128i b0 = _mm256_castsi256_si128(r0), b1 = _mm256_extracti128_si256(r0, 1);
                __m512i n0 = _mm512_inserti32x4(_mm512_inserti32x4(_mm512_inserti32x4(_mm512_castsi128_si512(b0), _mm_srli_epi16(b0, 4), 1), b1, 2), _mm_srli_epi16(b1, 4), 3);
                __m512i wu8 = _mm512_shuffle_epi8(lut, _mm512_and_si512(n0, m0f));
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
    for (; t < B; t++) mv_s64_vnni(w, X + (size_t)t * K, sc, Y + (size_t)t * R, R, K, Xsum);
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
    memset(acc, 0, (size_t)R * sizeof(float));
    for (int k = 0; k < K; k++) {
        if (x[k] == 0) continue;
        float xv = (float)x[k];
        const uint8_t *cp = wc + (size_t)k * col_b;
        const uint16_t *sp = ac + (size_t)k * nb_s;
        for (int g = 0; g < nb64; g++) {
            __m256i r0 = _mm256_loadu_si256((const __m256i *)(cp + g * 32));
            __m128i b0 = _mm256_castsi256_si128(r0), b1 = _mm256_extracti128_si256(r0, 1);
            __m512i n0 = _mm512_inserti32x4(_mm512_inserti32x4(_mm512_inserti32x4(_mm512_castsi128_si512(b0), _mm_srli_epi16(b0, 4), 1), b1, 2), _mm_srli_epi16(b1, 4), 3);
            __m512i ws = _mm512_shuffle_epi8(lut, _mm512_and_si512(n0, m0f));
            __m512 sv0 = _mm512_set1_ps(xv * _cvtsh_ss(sp[blk == 64 ? g : (2 * g)]));
            __m512 sv1 = _mm512_set1_ps(xv * _cvtsh_ss(sp[blk == 64 ? g : (2 * g + 1)]));
            float *ap = acc + g * 64;
            __m128i q0 = _mm512_extracti32x4_epi32(ws, 0), q1 = _mm512_extracti32x4_epi32(ws, 1);
            __m128i q2 = _mm512_extracti32x4_epi32(ws, 2), q3 = _mm512_extracti32x4_epi32(ws, 3);
            _mm512_storeu_ps(ap,      _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q0)), sv0, _mm512_loadu_ps(ap)));
            _mm512_storeu_ps(ap + 16, _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q1)), sv0, _mm512_loadu_ps(ap + 16)));
            _mm512_storeu_ps(ap + 32, _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q2)), sv1, _mm512_loadu_ps(ap + 32)));
            _mm512_storeu_ps(ap + 48, _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q3)), sv1, _mm512_loadu_ps(ap + 48)));
        }
    }
    for (int r = 0; r < R; r++) y[r] = jy_sat_i32(acc[r]);
}
#endif

// ---------- Public C ABI exported to jy_rt.py ----------
int jy_rt_matvec(const uint8_t *w, const int8_t *x, const uint16_t *sc, int32_t *y,
                 int R, int K, int blk) {
    if ((blk != 32 && blk != 64) || R <= 0 || K <= 0 || (K & (blk - 1)) != 0) return -1;
#if JY_X86
    int lvl = jy_rt_simd_level();
    if (lvl == 2 && blk == 64 && (K & 63) == 0) {
        int32_t stk[512];
        int nb = K >> 6;
        int32_t *xs = (nb <= 512) ? stk : (int32_t *)malloc((size_t)nb * sizeof(int32_t));
        if (!xs) return -2;
        mv_s64_vnni(w, x, sc, y, R, K, xs);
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
    if (lvl == 2 && blk == 64 && (K & 63) == 0) {
        int nb = K >> 6;
        size_t need = (size_t)B * (size_t)nb;
        int32_t stk[2048];
        int32_t *xs = (need <= 2048) ? stk : (int32_t *)malloc(need * sizeof(int32_t));
        if (!xs) return -2;
        mm_s64_vnni(w, X, sc, Y, R, K, B, xs);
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
