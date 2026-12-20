// Jytron 1.0 native x86_64 SIMD runtime (AVX-512F + AVX-512 VNNI / AVX2 / scalar fallback).
// Uses runtime CPU feature detection (__builtin_cpu_supports) + GCC target attributes so a single
// shared library (libjy_rt_x86.so) runs safely on any x86_64 host while dispatching vpdpbusd on VNNI!
//
// All kernels operate on Jytron's exact split-16 nibble format (codes 0..14 -> TABLO, 15 reserved=0)
// and produce bit-exact parity with jytron.py's VM (lrintf rounding + int32 saturation).
#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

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
    // v1.4 U2 unpack: broadcast_i64x4 + shuffle_i64x2 + masked srli_epi16 + and + shuffle_epi8
    // (~21.5% faster B=1 than 3x inserti32x4!)
    __m512i b = _mm512_broadcast_i64x4(_mm256_loadu_si256((const __m256i *)wp));
    __m512i w = _mm512_shuffle_i64x2(b, b, 0x50);
    w = _mm512_mask_srli_epi16(w, 0xFF00FF00u, w, 4);
    return _mm512_shuffle_epi8(lut, _mm512_and_si512(w, m0f));
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")))
static inline __m512i jy_dpbusd0(__m512i wu, __m512i xv) {
    __m512i d;
    __asm__("vpxord %0, %0, %0\n\tvpdpbusd %2, %1, %0"
            : "=&v"(d) : "v"(wu), "v"(xv));
    return d;
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")))
static inline __m512i jy_dpbusd0_m(__m512i wu, const int8_t *xp) {
    __m512i d;
    __asm__("vpxord %0, %0, %0\n\tvpdpbusd %2, %1, %0"
            : "=&v"(d) : "v"(wu), "m"(*(const __m512i *)xp));
    return d;
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")))
static void precomp_xsum64(const int8_t *x, int32_t *xsum, int K) {
    const int nb64 = K >> 6;
    const __m512i ones = _mm512_set1_epi8(1);
    for (int g = 0; g < nb64; g++) {
        __m512i xv = _mm512_loadu_si512((const __m512i *)(x + g * 64));
        xsum[g] = 128 * _mm512_reduce_add_epi32(jy_dpbusd0(ones, xv));
    }
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")))
static void precomp_xsum32(const int8_t *x, int32_t *xsum, int K) {
    const int nb32 = K >> 5;
    const __m256i ones = _mm256_set1_epi8(1);
    const __m256i z = _mm256_setzero_si256();
    for (int b = 0; b < nb32; b++) {
        __m256i xv = _mm256_loadu_si256((const __m256i *)(x + b * 32));
        xsum[b] = 128 * hsum256_i32(_mm256_dpbusd_epi32(z, ones, xv));
    }
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")))
static void pack_x_xsum64_pad(const int8_t *X, int8_t *Xp, float *xsumT, int K, int nt, int pad_nt) {
    const int nb64 = K >> 6;
    const __m512i ones = _mm512_set1_epi8(1);
    const __m512i z = _mm512_setzero_si512();
    for (int g = 0; g < nb64; g++) {
        int8_t *dp = Xp + (size_t)g * pad_nt * 64;
        float *xs = xsumT + (size_t)g * pad_nt;
        int j = 0;
        for (; j < nt; j++) {
            __m512i xv = _mm512_loadu_si512((const __m512i *)(X + (size_t)j * K + g * 64));
            _mm512_store_si512((__m512i *)(dp + j * 64), xv);
            xs[j] = (float)(128 * _mm512_reduce_add_epi32(jy_dpbusd0(ones, xv)));
        }
        for (; j < pad_nt; j++) {
            _mm512_store_si512((__m512i *)(dp + j * 64), z);
            xs[j] = 0.0f;
        }
    }
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")))
static void pack_x_xsum32_pad(const int8_t *X, int8_t *Xp, float *xsumT0, float *xsumT1, int K, int nt, int pad_nt) {
    const int nb64 = K >> 6;
    const __m256i ones = _mm256_set1_epi8(1), z = _mm256_setzero_si256();
    const __m512i z5 = _mm512_setzero_si512();
    for (int g = 0; g < nb64; g++) {
        int8_t *dp = Xp + (size_t)g * pad_nt * 64;
        float *xs0 = xsumT0 + (size_t)g * pad_nt;
        float *xs1 = xsumT1 + (size_t)g * pad_nt;
        int j = 0;
        for (; j < nt; j++) {
            const int8_t *src = X + (size_t)j * K + g * 64;
            _mm512_store_si512((__m512i *)(dp + j * 64), _mm512_loadu_si512((const __m512i *)src));
            xs0[j] = (float)(128 * hsum256_i32(_mm256_dpbusd_epi32(z, ones, _mm256_loadu_si256((const __m256i *)src))));
            xs1[j] = (float)(128 * hsum256_i32(_mm256_dpbusd_epi32(z, ones, _mm256_loadu_si256((const __m256i *)(src + 32)))));
        }
        for (; j < pad_nt; j++) {
            _mm512_store_si512((__m512i *)(dp + j * 64), z5);
            xs0[j] = 0.0f;
            xs1[j] = 0.0f;
        }
    }
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")))
static void pack_x_xsum64_T(const int8_t *X, int8_t *Xp, float *xsumT, int K, int nt) {
    pack_x_xsum64_pad(X, Xp, xsumT, K, nt, nt);
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")))
static void pack_x_xsum32_T(const int8_t *X, int8_t *Xp, float *xsumT0, float *xsumT1, int K, int nt) {
    pack_x_xsum32_pad(X, Xp, xsumT0, xsumT1, K, nt, nt);
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")))
static void mv_s32_vnni_rng(const uint8_t *w, const int8_t *x, const uint16_t *sc, int32_t *y,
                            int K, const int32_t *xsum, int r0, int r1) {
    const int nb32 = K >> 5;
    const int nb64 = K >> 6;
    const size_t rb = (size_t)nb32 * 16;
    const __m512i lut = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)JY_TAB_U8));
    const __m512i m0f = _mm512_set1_epi8(0x0F);
    const __mmask16 hi_mask = 0xFF00u;
    int r = r0;
    for (; r + 3 < r1; r += 4) {
        const uint8_t *wp0 = w + (size_t)r * rb, *wp1 = wp0 + rb, *wp2 = wp1 + rb, *wp3 = wp2 + rb;
        const uint16_t *ap0 = sc + (size_t)r * nb32, *ap1 = ap0 + nb32, *ap2 = ap1 + nb32, *ap3 = ap2 + nb32;
        __m512 a0 = _mm512_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
        __m128 cv = _mm_setzero_ps();
        for (int g = 0; g < nb64; g++) {
            const uint8_t *p0 = wp0 + g * 32, *p1 = wp1 + g * 32, *p2 = wp2 + g * 32, *p3 = wp3 + g * 32;
            _mm_prefetch((const char *)(p0 + 256), _MM_HINT_T0);
            _mm_prefetch((const char *)(p1 + 256), _MM_HINT_T0);
            _mm_prefetch((const char *)(p2 + 256), _MM_HINT_T0);
            _mm_prefetch((const char *)(p3 + 256), _MM_HINT_T0);
            __m512i xv = _mm512_loadu_si512((const __m512i *)(x + g * 64));
            float s00 = _cvtsh_ss(ap0[2 * g]), s01 = _cvtsh_ss(ap0[2 * g + 1]);
            float s10 = _cvtsh_ss(ap1[2 * g]), s11 = _cvtsh_ss(ap1[2 * g + 1]);
            float s20 = _cvtsh_ss(ap2[2 * g]), s21 = _cvtsh_ss(ap2[2 * g + 1]);
            float s30 = _cvtsh_ss(ap3[2 * g]), s31 = _cvtsh_ss(ap3[2 * g + 1]);
            a0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(jy_dpbusd0(unpack64_u8(p0, lut, m0f), xv)), _mm512_mask_mov_ps(_mm512_set1_ps(s00), hi_mask, _mm512_set1_ps(s01)), a0);
            a1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(jy_dpbusd0(unpack64_u8(p1, lut, m0f), xv)), _mm512_mask_mov_ps(_mm512_set1_ps(s10), hi_mask, _mm512_set1_ps(s11)), a1);
            a2 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(jy_dpbusd0(unpack64_u8(p2, lut, m0f), xv)), _mm512_mask_mov_ps(_mm512_set1_ps(s20), hi_mask, _mm512_set1_ps(s21)), a2);
            a3 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(jy_dpbusd0(unpack64_u8(p3, lut, m0f), xv)), _mm512_mask_mov_ps(_mm512_set1_ps(s30), hi_mask, _mm512_set1_ps(s31)), a3);
            cv = _mm_fmadd_ps(_mm_set_ps(s30, s20, s10, s00), _mm_set1_ps((float)xsum[2 * g]), cv);
            cv = _mm_fmadd_ps(_mm_set_ps(s31, s21, s11, s01), _mm_set1_ps((float)xsum[2 * g + 1]), cv);
        }
        float c[4]; _mm_storeu_ps(c, cv);
        y[r]     = jy_sat_i32(_mm512_reduce_add_ps(a0) - c[0]);
        y[r + 1] = jy_sat_i32(_mm512_reduce_add_ps(a1) - c[1]);
        y[r + 2] = jy_sat_i32(_mm512_reduce_add_ps(a2) - c[2]);
        y[r + 3] = jy_sat_i32(_mm512_reduce_add_ps(a3) - c[3]);
    }
    for (; r < r1; r++) {
        const uint8_t *wp = w + (size_t)r * rb;
        const uint16_t *ap = sc + (size_t)r * nb32;
        __m512 acc = _mm512_setzero_ps();
        float xcor = 0.0f;
        for (int g = 0; g < nb64; g++) {
            __m512i xv = _mm512_loadu_si512((const __m512i *)(x + g * 64));
            float s0 = _cvtsh_ss(ap[2 * g]), s1 = _cvtsh_ss(ap[2 * g + 1]);
            acc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(jy_dpbusd0(unpack64_u8(wp + g * 32, lut, m0f), xv)), _mm512_mask_mov_ps(_mm512_set1_ps(s0), hi_mask, _mm512_set1_ps(s1)), acc);
            xcor += (float)xsum[2 * g] * s0 + (float)xsum[2 * g + 1] * s1;
        }
        y[r] = jy_sat_i32(_mm512_reduce_add_ps(acc) - xcor);
    }
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")))
static void mv_s64_vnni_rng(const uint8_t *w, const int8_t *x, const uint16_t *sc, int32_t *y,
                            int K, const int32_t *xsum, int r0, int r1) {
    const int nb64 = K >> 6;
    const size_t rb = (size_t)nb64 * 32;
    const __m512i lut = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)JY_TAB_U8));
    const __m512i m0f = _mm512_set1_epi8(0x0F);
    int r = r0;
    for (; r + 3 < r1; r += 4) {
        const uint8_t *wp0 = w + (size_t)r * rb, *wp1 = wp0 + rb, *wp2 = wp1 + rb, *wp3 = wp2 + rb;
        const uint16_t *ap0 = sc + (size_t)r * nb64, *ap1 = ap0 + nb64, *ap2 = ap1 + nb64, *ap3 = ap2 + nb64;
        __m512 a0 = _mm512_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
        __m128 cv = _mm_setzero_ps();
        for (int g = 0; g < nb64; g++) {
            const uint8_t *p0 = wp0 + g * 32, *p1 = wp1 + g * 32, *p2 = wp2 + g * 32, *p3 = wp3 + g * 32;
            _mm_prefetch((const char *)(p0 + 256), _MM_HINT_T0);
            _mm_prefetch((const char *)(p1 + 256), _MM_HINT_T0);
            _mm_prefetch((const char *)(p2 + 256), _MM_HINT_T0);
            _mm_prefetch((const char *)(p3 + 256), _MM_HINT_T0);
            __m512i xv = _mm512_loadu_si512((const __m512i *)(x + g * 64));
            float s0 = _cvtsh_ss(ap0[g]), s1 = _cvtsh_ss(ap1[g]), s2 = _cvtsh_ss(ap2[g]), s3 = _cvtsh_ss(ap3[g]);
            cv = _mm_fmadd_ps(_mm_set_ps(s3, s2, s1, s0), _mm_set1_ps((float)xsum[g]), cv);
            a0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(jy_dpbusd0(unpack64_u8(p0, lut, m0f), xv)), _mm512_set1_ps(s0), a0);
            a1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(jy_dpbusd0(unpack64_u8(p1, lut, m0f), xv)), _mm512_set1_ps(s1), a1);
            a2 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(jy_dpbusd0(unpack64_u8(p2, lut, m0f), xv)), _mm512_set1_ps(s2), a2);
            a3 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(jy_dpbusd0(unpack64_u8(p3, lut, m0f), xv)), _mm512_set1_ps(s3), a3);
        }
        float c[4]; _mm_storeu_ps(c, cv);
        y[r]     = jy_sat_i32(_mm512_reduce_add_ps(a0) - c[0]);
        y[r + 1] = jy_sat_i32(_mm512_reduce_add_ps(a1) - c[1]);
        y[r + 2] = jy_sat_i32(_mm512_reduce_add_ps(a2) - c[2]);
        y[r + 3] = jy_sat_i32(_mm512_reduce_add_ps(a3) - c[3]);
    }
    for (; r < r1; r++) {
        const uint8_t *wp = w + (size_t)r * rb;
        const uint16_t *ap = sc + (size_t)r * nb64;
        __m512 acc = _mm512_setzero_ps();
        float xcor = 0.0f;
        for (int g = 0; g < nb64; g++) {
            __m512i xv = _mm512_loadu_si512((const __m512i *)(x + g * 64));
            float sf = _cvtsh_ss(ap[g]);
            acc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(jy_dpbusd0(unpack64_u8(wp + g * 32, lut, m0f), xv)), _mm512_set1_ps(sf), acc);
            xcor += (float)xsum[g] * sf;
        }
        y[r] = jy_sat_i32(_mm512_reduce_add_ps(acc) - xcor);
    }
}

// v1.4 s64 packed-X range kernels: 2x8 (B=8), 4x4 (B=4), 2xN (B in {2,3,5,6,7})
#define JY_MM64_2X8_DEF(FN, NTO) \
__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c"))) \
static void FN(const uint8_t *w, const int8_t *Xp, const uint16_t *sc, int32_t *Y, \
               int R, int K, const float *xsumT, int r0, int r1) { \
    const int nb64 = K >> 6; \
    const size_t rb = (size_t)nb64 * 32; \
    const __m512i lut = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)JY_TAB_U8)); \
    const __m512i m0f = _mm512_set1_epi8(0x0F); \
    int r = r0; \
    for (; r + 1 < r1; r += 2) { \
        const uint8_t *wp0 = w + (size_t)r * rb, *wp1 = wp0 + rb; \
        const uint16_t *ap0 = sc + (size_t)r * nb64, *ap1 = ap0 + nb64; \
        const int8_t *xp = Xp; \
        const float *xs = xsumT; \
        __m512 a00=_mm512_setzero_ps(),a01=a00,a02=a00,a03=a00,a04=a00,a05=a00,a06=a00,a07=a00; \
        __m512 a10=a00,a11=a00,a12=a00,a13=a00,a14=a00,a15=a00,a16=a00,a17=a00; \
        __m256 c0 = _mm256_setzero_ps(), c1 = _mm256_setzero_ps(); \
        for (int g = 0; g < nb64; g++) { \
            _mm_prefetch((const char *)(wp0 + g * 32 + 256), _MM_HINT_T0); \
            _mm_prefetch((const char *)(wp1 + g * 32 + 256), _MM_HINT_T0); \
            __m512i wu0 = unpack64_u8(wp0 + g * 32, lut, m0f); \
            __m512i wu1 = unpack64_u8(wp1 + g * 32, lut, m0f); \
            float sf0 = _cvtsh_ss(ap0[g]), sf1 = _cvtsh_ss(ap1[g]); \
            __m512 sv0 = _mm512_set1_ps(sf0), sv1 = _mm512_set1_ps(sf1); \
            __m256 xg = _mm256_loadu_ps(xs); xs += 8; \
            c0 = _mm256_fmadd_ps(xg, _mm256_set1_ps(sf0), c0); \
            c1 = _mm256_fmadd_ps(xg, _mm256_set1_ps(sf1), c1); \
            a00=_mm512_fmadd_ps(_mm512_cvtepi32_ps(jy_dpbusd0_m(wu0,xp+  0)),sv0,a00); a10=_mm512_fmadd_ps(_mm512_cvtepi32_ps(jy_dpbusd0_m(wu1,xp+  0)),sv1,a10); \
            a01=_mm512_fmadd_ps(_mm512_cvtepi32_ps(jy_dpbusd0_m(wu0,xp+ 64)),sv0,a01); a11=_mm512_fmadd_ps(_mm512_cvtepi32_ps(jy_dpbusd0_m(wu1,xp+ 64)),sv1,a11); \
            a02=_mm512_fmadd_ps(_mm512_cvtepi32_ps(jy_dpbusd0_m(wu0,xp+128)),sv0,a02); a12=_mm512_fmadd_ps(_mm512_cvtepi32_ps(jy_dpbusd0_m(wu1,xp+128)),sv1,a12); \
            a03=_mm512_fmadd_ps(_mm512_cvtepi32_ps(jy_dpbusd0_m(wu0,xp+192)),sv0,a03); a13=_mm512_fmadd_ps(_mm512_cvtepi32_ps(jy_dpbusd0_m(wu1,xp+192)),sv1,a13); \
            a04=_mm512_fmadd_ps(_mm512_cvtepi32_ps(jy_dpbusd0_m(wu0,xp+256)),sv0,a04); a14=_mm512_fmadd_ps(_mm512_cvtepi32_ps(jy_dpbusd0_m(wu1,xp+256)),sv1,a14); \
            a05=_mm512_fmadd_ps(_mm512_cvtepi32_ps(jy_dpbusd0_m(wu0,xp+320)),sv0,a05); a15=_mm512_fmadd_ps(_mm512_cvtepi32_ps(jy_dpbusd0_m(wu1,xp+320)),sv1,a15); \
            a06=_mm512_fmadd_ps(_mm512_cvtepi32_ps(jy_dpbusd0_m(wu0,xp+384)),sv0,a06); a16=_mm512_fmadd_ps(_mm512_cvtepi32_ps(jy_dpbusd0_m(wu1,xp+384)),sv1,a16); \
            a07=_mm512_fmadd_ps(_mm512_cvtepi32_ps(jy_dpbusd0_m(wu0,xp+448)),sv0,a07); a17=_mm512_fmadd_ps(_mm512_cvtepi32_ps(jy_dpbusd0_m(wu1,xp+448)),sv1,a17); \
            xp += 512; \
        } \
        float b0[8], b1[8]; _mm256_storeu_ps(b0, c0); _mm256_storeu_ps(b1, c1); \
        Y[0*(size_t)R+r]=jy_sat_i32(_mm512_reduce_add_ps(a00)-b0[0]); Y[0*(size_t)R+r+1]=jy_sat_i32(_mm512_reduce_add_ps(a10)-b1[0]); \
        Y[1*(size_t)R+r]=jy_sat_i32(_mm512_reduce_add_ps(a01)-b0[1]); Y[1*(size_t)R+r+1]=jy_sat_i32(_mm512_reduce_add_ps(a11)-b1[1]); \
        Y[2*(size_t)R+r]=jy_sat_i32(_mm512_reduce_add_ps(a02)-b0[2]); Y[2*(size_t)R+r+1]=jy_sat_i32(_mm512_reduce_add_ps(a12)-b1[2]); \
        Y[3*(size_t)R+r]=jy_sat_i32(_mm512_reduce_add_ps(a03)-b0[3]); Y[3*(size_t)R+r+1]=jy_sat_i32(_mm512_reduce_add_ps(a13)-b1[3]); \
        Y[4*(size_t)R+r]=jy_sat_i32(_mm512_reduce_add_ps(a04)-b0[4]); Y[4*(size_t)R+r+1]=jy_sat_i32(_mm512_reduce_add_ps(a14)-b1[4]); \
        Y[5*(size_t)R+r]=jy_sat_i32(_mm512_reduce_add_ps(a05)-b0[5]); Y[5*(size_t)R+r+1]=jy_sat_i32(_mm512_reduce_add_ps(a15)-b1[5]); \
        Y[6*(size_t)R+r]=jy_sat_i32(_mm512_reduce_add_ps(a06)-b0[6]); Y[6*(size_t)R+r+1]=jy_sat_i32(_mm512_reduce_add_ps(a16)-b1[6]); \
        if ((NTO) >= 8) { Y[7*(size_t)R+r]=jy_sat_i32(_mm512_reduce_add_ps(a07)-b0[7]); Y[7*(size_t)R+r+1]=jy_sat_i32(_mm512_reduce_add_ps(a17)-b1[7]); } \
    } \
    for (; r < r1; r++) { \
        const uint8_t *wp = w + (size_t)r * rb; \
        const uint16_t *ap = sc + (size_t)r * nb64; \
        const int8_t *xp = Xp; \
        __m512 a[8]; __m256 c = _mm256_setzero_ps(); \
        for (int j = 0; j < 8; j++) a[j] = _mm512_setzero_ps(); \
        for (int g = 0; g < nb64; g++, xp += 512) { \
            __m512i wu = unpack64_u8(wp + g * 32, lut, m0f); \
            float sf = _cvtsh_ss(ap[g]); __m512 sv = _mm512_set1_ps(sf); \
            c = _mm256_fmadd_ps(_mm256_loadu_ps(xsumT + g * 8), _mm256_set1_ps(sf), c); \
            for (int j = 0; j < (NTO); j++) \
                a[j] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(jy_dpbusd0_m(wu, xp + j * 64)), sv, a[j]); \
        } \
        float b[8]; _mm256_storeu_ps(b, c); \
        for (int j = 0; j < (NTO); j++) Y[(size_t)j * R + r] = jy_sat_i32(_mm512_reduce_add_ps(a[j]) - b[j]); \
    } \
}
JY_MM64_2X8_DEF(mm64_2x8_rng, 8)
JY_MM64_2X8_DEF(mm64_2x7p_rng, 7)
#undef JY_MM64_2X8_DEF

#define JY_MM64_4X4_DEF(FN, NTO) \
__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c"))) \
static void FN(const uint8_t *w, const int8_t *Xp, const uint16_t *sc, int32_t *Y, \
               int R, int K, const float *xsumT, int r0, int r1) { \
    const int nb64 = K >> 6; \
    const size_t rb = (size_t)nb64 * 32; \
    const __m512i lut = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)JY_TAB_U8)); \
    const __m512i m0f = _mm512_set1_epi8(0x0F); \
    int r = r0; \
    for (; r + 3 < r1; r += 4) { \
        const uint8_t *wp0=w+(size_t)r*rb,*wp1=wp0+rb,*wp2=wp1+rb,*wp3=wp2+rb; \
        const uint16_t *ap0=sc+(size_t)r*nb64,*ap1=ap0+nb64,*ap2=ap1+nb64,*ap3=ap2+nb64; \
        const int8_t *xp = Xp; const float *xs = xsumT; \
        __m512 a00=_mm512_setzero_ps(),a01=a00,a02=a00,a03=a00,a10=a00,a11=a00,a12=a00,a13=a00; \
        __m512 a20=a00,a21=a00,a22=a00,a23=a00,a30=a00,a31=a00,a32=a00,a33=a00; \
        __m128 c0=_mm_setzero_ps(),c1=c0,c2=c0,c3=c0; \
        for (int g = 0; g < nb64; g++) { \
            _mm_prefetch((const char *)(wp0+g*32+256),_MM_HINT_T0); _mm_prefetch((const char *)(wp1+g*32+256),_MM_HINT_T0); \
            _mm_prefetch((const char *)(wp2+g*32+256),_MM_HINT_T0); _mm_prefetch((const char *)(wp3+g*32+256),_MM_HINT_T0); \
            __m512i xv0=_mm512_load_si512((const __m512i*)(xp+  0)), xv1=_mm512_load_si512((const __m512i*)(xp+ 64)); \
            __m512i xv2=_mm512_load_si512((const __m512i*)(xp+128)), xv3=_mm512_load_si512((const __m512i*)(xp+192)); \
            __m128 xg = _mm_loadu_ps(xs); xs += 4; xp += 256; \
            __m512i wu; float sf; __m512 sv; \
            wu=unpack64_u8(wp0+g*32,lut,m0f); sf=_cvtsh_ss(ap0[g]); sv=_mm512_set1_ps(sf); \
            a00=_mm512_fmadd_ps(_mm512_cvtepi32_ps(jy_dpbusd0(wu,xv0)),sv,a00); a01=_mm512_fmadd_ps(_mm512_cvtepi32_ps(jy_dpbusd0(wu,xv1)),sv,a01); \
            a02=_mm512_fmadd_ps(_mm512_cvtepi32_ps(jy_dpbusd0(wu,xv2)),sv,a02); a03=_mm512_fmadd_ps(_mm512_cvtepi32_ps(jy_dpbusd0(wu,xv3)),sv,a03); \
            c0=_mm_fmadd_ps(xg, _mm_set1_ps(sf), c0); \
            wu=unpack64_u8(wp1+g*32,lut,m0f); sf=_cvtsh_ss(ap1[g]); sv=_mm512_set1_ps(sf); \
            a10=_mm512_fmadd_ps(_mm512_cvtepi32_ps(jy_dpbusd0(wu,xv0)),sv,a10); a11=_mm512_fmadd_ps(_mm512_cvtepi32_ps(jy_dpbusd0(wu,xv1)),sv,a11); \
            a12=_mm512_fmadd_ps(_mm512_cvtepi32_ps(jy_dpbusd0(wu,xv2)),sv,a12); a13=_mm512_fmadd_ps(_mm512_cvtepi32_ps(jy_dpbusd0(wu,xv3)),sv,a13); \
            c1=_mm_fmadd_ps(xg, _mm_set1_ps(sf), c1); \
            wu=unpack64_u8(wp2+g*32,lut,m0f); sf=_cvtsh_ss(ap2[g]); sv=_mm512_set1_ps(sf); \
            a20=_mm512_fmadd_ps(_mm512_cvtepi32_ps(jy_dpbusd0(wu,xv0)),sv,a20); a21=_mm512_fmadd_ps(_mm512_cvtepi32_ps(jy_dpbusd0(wu,xv1)),sv,a21); \
            a22=_mm512_fmadd_ps(_mm512_cvtepi32_ps(jy_dpbusd0(wu,xv2)),sv,a22); a23=_mm512_fmadd_ps(_mm512_cvtepi32_ps(jy_dpbusd0(wu,xv3)),sv,a23); \
            c2=_mm_fmadd_ps(xg, _mm_set1_ps(sf), c2); \
            wu=unpack64_u8(wp3+g*32,lut,m0f); sf=_cvtsh_ss(ap3[g]); sv=_mm512_set1_ps(sf); \
            a30=_mm512_fmadd_ps(_mm512_cvtepi32_ps(jy_dpbusd0(wu,xv0)),sv,a30); a31=_mm512_fmadd_ps(_mm512_cvtepi32_ps(jy_dpbusd0(wu,xv1)),sv,a31); \
            a32=_mm512_fmadd_ps(_mm512_cvtepi32_ps(jy_dpbusd0(wu,xv2)),sv,a32); a33=_mm512_fmadd_ps(_mm512_cvtepi32_ps(jy_dpbusd0(wu,xv3)),sv,a33); \
            c3=_mm_fmadd_ps(xg, _mm_set1_ps(sf), c3); \
        } \
        float b0[4],b1[4],b2[4],b3[4]; _mm_storeu_ps(b0,c0); _mm_storeu_ps(b1,c1); _mm_storeu_ps(b2,c2); _mm_storeu_ps(b3,c3); \
        Y[0*(size_t)R+r]=jy_sat_i32(_mm512_reduce_add_ps(a00)-b0[0]); Y[1*(size_t)R+r]=jy_sat_i32(_mm512_reduce_add_ps(a01)-b0[1]); Y[2*(size_t)R+r]=jy_sat_i32(_mm512_reduce_add_ps(a02)-b0[2]); \
        Y[0*(size_t)R+r+1]=jy_sat_i32(_mm512_reduce_add_ps(a10)-b1[0]); Y[1*(size_t)R+r+1]=jy_sat_i32(_mm512_reduce_add_ps(a11)-b1[1]); Y[2*(size_t)R+r+1]=jy_sat_i32(_mm512_reduce_add_ps(a12)-b1[2]); \
        Y[0*(size_t)R+r+2]=jy_sat_i32(_mm512_reduce_add_ps(a20)-b2[0]); Y[1*(size_t)R+r+2]=jy_sat_i32(_mm512_reduce_add_ps(a21)-b2[1]); Y[2*(size_t)R+r+2]=jy_sat_i32(_mm512_reduce_add_ps(a22)-b2[2]); \
        Y[0*(size_t)R+r+3]=jy_sat_i32(_mm512_reduce_add_ps(a30)-b3[0]); Y[1*(size_t)R+r+3]=jy_sat_i32(_mm512_reduce_add_ps(a31)-b3[1]); Y[2*(size_t)R+r+3]=jy_sat_i32(_mm512_reduce_add_ps(a32)-b3[2]); \
        if ((NTO) >= 4) { \
            Y[3*(size_t)R+r]=jy_sat_i32(_mm512_reduce_add_ps(a03)-b0[3]); Y[3*(size_t)R+r+1]=jy_sat_i32(_mm512_reduce_add_ps(a13)-b1[3]); \
            Y[3*(size_t)R+r+2]=jy_sat_i32(_mm512_reduce_add_ps(a23)-b2[3]); Y[3*(size_t)R+r+3]=jy_sat_i32(_mm512_reduce_add_ps(a33)-b3[3]); \
        } \
    } \
    for (; r < r1; r++) { \
        const uint8_t *wp = w + (size_t)r * rb; \
        const uint16_t *ap = sc + (size_t)r * nb64; \
        const int8_t *xp = Xp; \
        __m512 a0=_mm512_setzero_ps(),a1=a0,a2=a0,a3=a0; __m128 c = _mm_setzero_ps(); \
        for (int g = 0; g < nb64; g++, xp += 256) { \
            __m512i wu = unpack64_u8(wp+g*32,lut,m0f); float sf=_cvtsh_ss(ap[g]); __m512 sv=_mm512_set1_ps(sf); \
            c = _mm_fmadd_ps(_mm_loadu_ps(xsumT+g*4), _mm_set1_ps(sf), c); \
            a0=_mm512_fmadd_ps(_mm512_cvtepi32_ps(jy_dpbusd0_m(wu,xp+  0)),sv,a0); \
            a1=_mm512_fmadd_ps(_mm512_cvtepi32_ps(jy_dpbusd0_m(wu,xp+ 64)),sv,a1); \
            a2=_mm512_fmadd_ps(_mm512_cvtepi32_ps(jy_dpbusd0_m(wu,xp+128)),sv,a2); \
            a3=_mm512_fmadd_ps(_mm512_cvtepi32_ps(jy_dpbusd0_m(wu,xp+192)),sv,a3); \
        } \
        float b[4]; _mm_storeu_ps(b, c); \
        Y[0*(size_t)R+r]=jy_sat_i32(_mm512_reduce_add_ps(a0)-b[0]); Y[1*(size_t)R+r]=jy_sat_i32(_mm512_reduce_add_ps(a1)-b[1]); \
        Y[2*(size_t)R+r]=jy_sat_i32(_mm512_reduce_add_ps(a2)-b[2]); \
        if ((NTO) >= 4) Y[3*(size_t)R+r]=jy_sat_i32(_mm512_reduce_add_ps(a3)-b[3]); \
    } \
}
JY_MM64_4X4_DEF(mm64_4x4_rng, 4)
JY_MM64_4X4_DEF(mm64_4x3p_rng, 3)
#undef JY_MM64_4X4_DEF

#define JY_MM64_2XN_DEF(NT) \
__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c"))) \
static void mm64_2x##NT##_rng(const uint8_t *w, const int8_t *Xp, const uint16_t *sc, int32_t *Y, \
                              int R, int K, const float *xsumT, int r0, int r1) { \
    const int nb64 = K >> 6; const size_t rb = (size_t)nb64 * 32; \
    const __m512i lut = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)JY_TAB_U8)); \
    const __m512i m0f = _mm512_set1_epi8(0x0F); \
    int r = r0; \
    for (; r + 1 < r1; r += 2) { \
        const uint8_t *wp0 = w + (size_t)r * rb, *wp1 = wp0 + rb; \
        const uint16_t *ap0 = sc + (size_t)r * nb64, *ap1 = ap0 + nb64; \
        const int8_t *xp = Xp; const float *xs = xsumT; \
        __m512 a0[NT], a1[NT]; float c0[NT], c1[NT]; \
        for (int j = 0; j < (NT); j++) { a0[j]=_mm512_setzero_ps(); a1[j]=_mm512_setzero_ps(); c0[j]=0.0f; c1[j]=0.0f; } \
        for (int g = 0; g < nb64; g++, xp += (NT) * 64, xs += (NT)) { \
            _mm_prefetch((const char *)(wp0+g*32+256),_MM_HINT_T0); _mm_prefetch((const char *)(wp1+g*32+256),_MM_HINT_T0); \
            __m512i wu0 = unpack64_u8(wp0+g*32,lut,m0f), wu1 = unpack64_u8(wp1+g*32,lut,m0f); \
            float sf0=_cvtsh_ss(ap0[g]), sf1=_cvtsh_ss(ap1[g]); \
            __m512 sv0=_mm512_set1_ps(sf0), sv1=_mm512_set1_ps(sf1); \
            for (int j = 0; j < (NT); j++) { \
                __m512i xv = _mm512_load_si512((const __m512i *)(xp + j * 64)); \
                a0[j]=_mm512_fmadd_ps(_mm512_cvtepi32_ps(jy_dpbusd0(wu0,xv)),sv0,a0[j]); \
                a1[j]=_mm512_fmadd_ps(_mm512_cvtepi32_ps(jy_dpbusd0(wu1,xv)),sv1,a1[j]); \
                c0[j] += xs[j] * sf0; c1[j] += xs[j] * sf1; \
            } \
        } \
        for (int j = 0; j < (NT); j++) { \
            Y[(size_t)j*R+r]   = jy_sat_i32(_mm512_reduce_add_ps(a0[j]) - c0[j]); \
            Y[(size_t)j*R+r+1] = jy_sat_i32(_mm512_reduce_add_ps(a1[j]) - c1[j]); \
        } \
    } \
    for (; r < r1; r++) { \
        const uint8_t *wp = w + (size_t)r * rb; \
        const uint16_t *ap = sc + (size_t)r * nb64; \
        const int8_t *xp = Xp; const float *xs = xsumT; \
        __m512 a[NT]; float c[NT]; \
        for (int j = 0; j < (NT); j++) { a[j]=_mm512_setzero_ps(); c[j]=0.0f; } \
        for (int g = 0; g < nb64; g++, xp += (NT) * 64, xs += (NT)) { \
            __m512i wu = unpack64_u8(wp+g*32,lut,m0f); float sf=_cvtsh_ss(ap[g]); __m512 sv=_mm512_set1_ps(sf); \
            for (int j = 0; j < (NT); j++) { \
                a[j]=_mm512_fmadd_ps(_mm512_cvtepi32_ps(jy_dpbusd0_m(wu,xp+j*64)),sv,a[j]); \
                c[j] += xs[j] * sf; \
            } \
        } \
        for (int j = 0; j < (NT); j++) Y[(size_t)j*R+r] = jy_sat_i32(_mm512_reduce_add_ps(a[j]) - c[j]); \
    } \
}
JY_MM64_2XN_DEF(2) JY_MM64_2XN_DEF(3) JY_MM64_2XN_DEF(5) JY_MM64_2XN_DEF(6) JY_MM64_2XN_DEF(7)
#undef JY_MM64_2XN_DEF

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")))
static void mm64_2xN_rng(const uint8_t *w, const int8_t *Xp, const uint16_t *sc, int32_t *Y,
                         int R, int K, const float *xsumT, int nt, int r0, int r1) {
    switch (nt) {
        case 2: mm64_2x2_rng(w, Xp, sc, Y, R, K, xsumT, r0, r1); break;
        case 3: mm64_2x3_rng(w, Xp, sc, Y, R, K, xsumT, r0, r1); break;
        case 5: mm64_2x5_rng(w, Xp, sc, Y, R, K, xsumT, r0, r1); break;
        case 6: mm64_2x6_rng(w, Xp, sc, Y, R, K, xsumT, r0, r1); break;
        case 7: mm64_2x7_rng(w, Xp, sc, Y, R, K, xsumT, r0, r1); break;
        default: break;
    }
}

// v1.4 s32 packed-X range kernels: 2x8 (B=8), 4x4 (B=4), 2xN (B in {2,3,5,6,7})
#define JY_MM32_2X8_DEF(FN, NTO) \
__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c"))) \
static void FN(const uint8_t *w, const int8_t *Xp, const uint16_t *sc, int32_t *Y, \
               int R, int K, const float *xsumT0, const float *xsumT1, int r0, int r1) { \
    const int nb32 = K >> 5, nb64 = K >> 6; \
    const size_t rb = (size_t)nb32 * 16; \
    const __m512i lut = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)JY_TAB_U8)); \
    const __m512i m0f = _mm512_set1_epi8(0x0F); \
    const __mmask16 hi_mask = 0xFF00u; \
    int r = r0; \
    for (; r + 1 < r1; r += 2) { \
        const uint8_t *wp0 = w + (size_t)r * rb, *wp1 = wp0 + rb; \
        const uint16_t *ap0 = sc + (size_t)r * nb32, *ap1 = ap0 + nb32; \
        const int8_t *xp = Xp; const float *xs0 = xsumT0, *xs1 = xsumT1; \
        __m512 a00=_mm512_setzero_ps(),a01=a00,a02=a00,a03=a00,a04=a00,a05=a00,a06=a00,a07=a00; \
        __m512 a10=a00,a11=a00,a12=a00,a13=a00,a14=a00,a15=a00,a16=a00,a17=a00; \
        __m256 c0 = _mm256_setzero_ps(), c1 = _mm256_setzero_ps(); \
        for (int g = 0; g < nb64; g++) { \
            _mm_prefetch((const char *)(wp0+g*32+256),_MM_HINT_T0); _mm_prefetch((const char *)(wp1+g*32+256),_MM_HINT_T0); \
            __m512i wu0 = unpack64_u8(wp0+g*32,lut,m0f), wu1 = unpack64_u8(wp1+g*32,lut,m0f); \
            float s00=_cvtsh_ss(ap0[2*g]), s01=_cvtsh_ss(ap0[2*g+1]); \
            float s10=_cvtsh_ss(ap1[2*g]), s11=_cvtsh_ss(ap1[2*g+1]); \
            __m512 sv0=_mm512_mask_mov_ps(_mm512_set1_ps(s00),hi_mask,_mm512_set1_ps(s01)); \
            __m512 sv1=_mm512_mask_mov_ps(_mm512_set1_ps(s10),hi_mask,_mm512_set1_ps(s11)); \
            __m256 xg0=_mm256_loadu_ps(xs0), xg1=_mm256_loadu_ps(xs1); xs0+=8; xs1+=8; \
            c0=_mm256_fmadd_ps(xg0,_mm256_set1_ps(s00),c0); c0=_mm256_fmadd_ps(xg1,_mm256_set1_ps(s01),c0); \
            c1=_mm256_fmadd_ps(xg0,_mm256_set1_ps(s10),c1); c1=_mm256_fmadd_ps(xg1,_mm256_set1_ps(s11),c1); \
            a00=_mm512_fmadd_ps(_mm512_cvtepi32_ps(jy_dpbusd0_m(wu0,xp+  0)),sv0,a00); a10=_mm512_fmadd_ps(_mm512_cvtepi32_ps(jy_dpbusd0_m(wu1,xp+  0)),sv1,a10); \
            a01=_mm512_fmadd_ps(_mm512_cvtepi32_ps(jy_dpbusd0_m(wu0,xp+ 64)),sv0,a01); a11=_mm512_fmadd_ps(_mm512_cvtepi32_ps(jy_dpbusd0_m(wu1,xp+ 64)),sv1,a11); \
            a02=_mm512_fmadd_ps(_mm512_cvtepi32_ps(jy_dpbusd0_m(wu0,xp+128)),sv0,a02); a12=_mm512_fmadd_ps(_mm512_cvtepi32_ps(jy_dpbusd0_m(wu1,xp+128)),sv1,a12); \
            a03=_mm512_fmadd_ps(_mm512_cvtepi32_ps(jy_dpbusd0_m(wu0,xp+192)),sv0,a03); a13=_mm512_fmadd_ps(_mm512_cvtepi32_ps(jy_dpbusd0_m(wu1,xp+192)),sv1,a13); \
            a04=_mm512_fmadd_ps(_mm512_cvtepi32_ps(jy_dpbusd0_m(wu0,xp+256)),sv0,a04); a14=_mm512_fmadd_ps(_mm512_cvtepi32_ps(jy_dpbusd0_m(wu1,xp+256)),sv1,a14); \
            a05=_mm512_fmadd_ps(_mm512_cvtepi32_ps(jy_dpbusd0_m(wu0,xp+320)),sv0,a05); a15=_mm512_fmadd_ps(_mm512_cvtepi32_ps(jy_dpbusd0_m(wu1,xp+320)),sv1,a15); \
            a06=_mm512_fmadd_ps(_mm512_cvtepi32_ps(jy_dpbusd0_m(wu0,xp+384)),sv0,a06); a16=_mm512_fmadd_ps(_mm512_cvtepi32_ps(jy_dpbusd0_m(wu1,xp+384)),sv1,a16); \
            a07=_mm512_fmadd_ps(_mm512_cvtepi32_ps(jy_dpbusd0_m(wu0,xp+448)),sv0,a07); a17=_mm512_fmadd_ps(_mm512_cvtepi32_ps(jy_dpbusd0_m(wu1,xp+448)),sv1,a17); \
            xp += 512; \
        } \
        float b0[8], b1[8]; _mm256_storeu_ps(b0, c0); _mm256_storeu_ps(b1, c1); \
        Y[0*(size_t)R+r]=jy_sat_i32(_mm512_reduce_add_ps(a00)-b0[0]); Y[0*(size_t)R+r+1]=jy_sat_i32(_mm512_reduce_add_ps(a10)-b1[0]); \
        Y[1*(size_t)R+r]=jy_sat_i32(_mm512_reduce_add_ps(a01)-b0[1]); Y[1*(size_t)R+r+1]=jy_sat_i32(_mm512_reduce_add_ps(a11)-b1[1]); \
        Y[2*(size_t)R+r]=jy_sat_i32(_mm512_reduce_add_ps(a02)-b0[2]); Y[2*(size_t)R+r+1]=jy_sat_i32(_mm512_reduce_add_ps(a12)-b1[2]); \
        Y[3*(size_t)R+r]=jy_sat_i32(_mm512_reduce_add_ps(a03)-b0[3]); Y[3*(size_t)R+r+1]=jy_sat_i32(_mm512_reduce_add_ps(a13)-b1[3]); \
        Y[4*(size_t)R+r]=jy_sat_i32(_mm512_reduce_add_ps(a04)-b0[4]); Y[4*(size_t)R+r+1]=jy_sat_i32(_mm512_reduce_add_ps(a14)-b1[4]); \
        Y[5*(size_t)R+r]=jy_sat_i32(_mm512_reduce_add_ps(a05)-b0[5]); Y[5*(size_t)R+r+1]=jy_sat_i32(_mm512_reduce_add_ps(a15)-b1[5]); \
        Y[6*(size_t)R+r]=jy_sat_i32(_mm512_reduce_add_ps(a06)-b0[6]); Y[6*(size_t)R+r+1]=jy_sat_i32(_mm512_reduce_add_ps(a16)-b1[6]); \
        if ((NTO) >= 8) { Y[7*(size_t)R+r]=jy_sat_i32(_mm512_reduce_add_ps(a07)-b0[7]); Y[7*(size_t)R+r+1]=jy_sat_i32(_mm512_reduce_add_ps(a17)-b1[7]); } \
    } \
    for (; r < r1; r++) { \
        const uint8_t *wp = w + (size_t)r * rb; \
        const uint16_t *ap = sc + (size_t)r * nb32; \
        const int8_t *xp = Xp; \
        __m512 a[8]; __m256 c = _mm256_setzero_ps(); \
        for (int j = 0; j < 8; j++) a[j] = _mm512_setzero_ps(); \
        for (int g = 0; g < nb64; g++, xp += 512) { \
            __m512i wu = unpack64_u8(wp+g*32,lut,m0f); \
            float s0=_cvtsh_ss(ap[2*g]), s1=_cvtsh_ss(ap[2*g+1]); \
            __m512 sv=_mm512_mask_mov_ps(_mm512_set1_ps(s0),hi_mask,_mm512_set1_ps(s1)); \
            c=_mm256_fmadd_ps(_mm256_loadu_ps(xsumT0+g*8),_mm256_set1_ps(s0),c); \
            c=_mm256_fmadd_ps(_mm256_loadu_ps(xsumT1+g*8),_mm256_set1_ps(s1),c); \
            for (int j = 0; j < (NTO); j++) a[j]=_mm512_fmadd_ps(_mm512_cvtepi32_ps(jy_dpbusd0_m(wu,xp+j*64)),sv,a[j]); \
        } \
        float b[8]; _mm256_storeu_ps(b, c); \
        for (int j = 0; j < (NTO); j++) Y[(size_t)j*R+r] = jy_sat_i32(_mm512_reduce_add_ps(a[j]) - b[j]); \
    } \
}
JY_MM32_2X8_DEF(mm32_2x8_rng, 8)
JY_MM32_2X8_DEF(mm32_2x7p_rng, 7)
#undef JY_MM32_2X8_DEF

#define JY_MM32_4X4_DEF(FN, NTO) \
__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c"))) \
static void FN(const uint8_t *w, const int8_t *Xp, const uint16_t *sc, int32_t *Y, \
               int R, int K, const float *xsumT0, const float *xsumT1, int r0, int r1) { \
    const int nb32 = K >> 5, nb64 = K >> 6; \
    const size_t rb = (size_t)nb32 * 16; \
    const __m512i lut = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)JY_TAB_U8)); \
    const __m512i m0f = _mm512_set1_epi8(0x0F); \
    const __mmask16 hi_mask = 0xFF00u; \
    int r = r0; \
    for (; r + 3 < r1; r += 4) { \
        const uint8_t *wp0=w+(size_t)r*rb,*wp1=wp0+rb,*wp2=wp1+rb,*wp3=wp2+rb; \
        const uint16_t *ap0=sc+(size_t)r*nb32,*ap1=ap0+nb32,*ap2=ap1+nb32,*ap3=ap2+nb32; \
        const int8_t *xp = Xp; const float *xs0 = xsumT0, *xs1 = xsumT1; \
        __m512 a00=_mm512_setzero_ps(),a01=a00,a02=a00,a03=a00,a10=a00,a11=a00,a12=a00,a13=a00; \
        __m512 a20=a00,a21=a00,a22=a00,a23=a00,a30=a00,a31=a00,a32=a00,a33=a00; \
        __m128 c0=_mm_setzero_ps(),c1=c0,c2=c0,c3=c0; \
        for (int g = 0; g < nb64; g++) { \
            _mm_prefetch((const char *)(wp0+g*32+256),_MM_HINT_T0); _mm_prefetch((const char *)(wp1+g*32+256),_MM_HINT_T0); \
            _mm_prefetch((const char *)(wp2+g*32+256),_MM_HINT_T0); _mm_prefetch((const char *)(wp3+g*32+256),_MM_HINT_T0); \
            __m512i xv0=_mm512_load_si512((const __m512i*)(xp+  0)), xv1=_mm512_load_si512((const __m512i*)(xp+ 64)); \
            __m512i xv2=_mm512_load_si512((const __m512i*)(xp+128)), xv3=_mm512_load_si512((const __m512i*)(xp+192)); \
            __m128 xg0=_mm_loadu_ps(xs0), xg1=_mm_loadu_ps(xs1); xs0+=4; xs1+=4; xp+=256; \
            __m512i wu; float s0,s1; __m512 sv; \
            wu=unpack64_u8(wp0+g*32,lut,m0f); s0=_cvtsh_ss(ap0[2*g]); s1=_cvtsh_ss(ap0[2*g+1]); sv=_mm512_mask_mov_ps(_mm512_set1_ps(s0),hi_mask,_mm512_set1_ps(s1)); \
            a00=_mm512_fmadd_ps(_mm512_cvtepi32_ps(jy_dpbusd0(wu,xv0)),sv,a00); a01=_mm512_fmadd_ps(_mm512_cvtepi32_ps(jy_dpbusd0(wu,xv1)),sv,a01); \
            a02=_mm512_fmadd_ps(_mm512_cvtepi32_ps(jy_dpbusd0(wu,xv2)),sv,a02); a03=_mm512_fmadd_ps(_mm512_cvtepi32_ps(jy_dpbusd0(wu,xv3)),sv,a03); \
            c0=_mm_fmadd_ps(xg0,_mm_set1_ps(s0),c0); c0=_mm_fmadd_ps(xg1,_mm_set1_ps(s1),c0); \
            wu=unpack64_u8(wp1+g*32,lut,m0f); s0=_cvtsh_ss(ap1[2*g]); s1=_cvtsh_ss(ap1[2*g+1]); sv=_mm512_mask_mov_ps(_mm512_set1_ps(s0),hi_mask,_mm512_set1_ps(s1)); \
            a10=_mm512_fmadd_ps(_mm512_cvtepi32_ps(jy_dpbusd0(wu,xv0)),sv,a10); a11=_mm512_fmadd_ps(_mm512_cvtepi32_ps(jy_dpbusd0(wu,xv1)),sv,a11); \
            a12=_mm512_fmadd_ps(_mm512_cvtepi32_ps(jy_dpbusd0(wu,xv2)),sv,a12); a13=_mm512_fmadd_ps(_mm512_cvtepi32_ps(jy_dpbusd0(wu,xv3)),sv,a13); \
            c1=_mm_fmadd_ps(xg0,_mm_set1_ps(s0),c1); c1=_mm_fmadd_ps(xg1,_mm_set1_ps(s1),c1); \
            wu=unpack64_u8(wp2+g*32,lut,m0f); s0=_cvtsh_ss(ap2[2*g]); s1=_cvtsh_ss(ap2[2*g+1]); sv=_mm512_mask_mov_ps(_mm512_set1_ps(s0),hi_mask,_mm512_set1_ps(s1)); \
            a20=_mm512_fmadd_ps(_mm512_cvtepi32_ps(jy_dpbusd0(wu,xv0)),sv,a20); a21=_mm512_fmadd_ps(_mm512_cvtepi32_ps(jy_dpbusd0(wu,xv1)),sv,a21); \
            a22=_mm512_fmadd_ps(_mm512_cvtepi32_ps(jy_dpbusd0(wu,xv2)),sv,a22); a23=_mm512_fmadd_ps(_mm512_cvtepi32_ps(jy_dpbusd0(wu,xv3)),sv,a23); \
            c2=_mm_fmadd_ps(xg0,_mm_set1_ps(s0),c2); c2=_mm_fmadd_ps(xg1,_mm_set1_ps(s1),c2); \
            wu=unpack64_u8(wp3+g*32,lut,m0f); s0=_cvtsh_ss(ap3[2*g]); s1=_cvtsh_ss(ap3[2*g+1]); sv=_mm512_mask_mov_ps(_mm512_set1_ps(s0),hi_mask,_mm512_set1_ps(s1)); \
            a30=_mm512_fmadd_ps(_mm512_cvtepi32_ps(jy_dpbusd0(wu,xv0)),sv,a30); a31=_mm512_fmadd_ps(_mm512_cvtepi32_ps(jy_dpbusd0(wu,xv1)),sv,a31); \
            a32=_mm512_fmadd_ps(_mm512_cvtepi32_ps(jy_dpbusd0(wu,xv2)),sv,a32); a33=_mm512_fmadd_ps(_mm512_cvtepi32_ps(jy_dpbusd0(wu,xv3)),sv,a33); \
            c3=_mm_fmadd_ps(xg0,_mm_set1_ps(s0),c3); c3=_mm_fmadd_ps(xg1,_mm_set1_ps(s1),c3); \
        } \
        float b0[4],b1[4],b2[4],b3[4]; _mm_storeu_ps(b0,c0); _mm_storeu_ps(b1,c1); _mm_storeu_ps(b2,c2); _mm_storeu_ps(b3,c3); \
        Y[0*(size_t)R+r]=jy_sat_i32(_mm512_reduce_add_ps(a00)-b0[0]); Y[1*(size_t)R+r]=jy_sat_i32(_mm512_reduce_add_ps(a01)-b0[1]); Y[2*(size_t)R+r]=jy_sat_i32(_mm512_reduce_add_ps(a02)-b0[2]); \
        Y[0*(size_t)R+r+1]=jy_sat_i32(_mm512_reduce_add_ps(a10)-b1[0]); Y[1*(size_t)R+r+1]=jy_sat_i32(_mm512_reduce_add_ps(a11)-b1[1]); Y[2*(size_t)R+r+1]=jy_sat_i32(_mm512_reduce_add_ps(a12)-b1[2]); \
        Y[0*(size_t)R+r+2]=jy_sat_i32(_mm512_reduce_add_ps(a20)-b2[0]); Y[1*(size_t)R+r+2]=jy_sat_i32(_mm512_reduce_add_ps(a21)-b2[1]); Y[2*(size_t)R+r+2]=jy_sat_i32(_mm512_reduce_add_ps(a22)-b2[2]); \
        Y[0*(size_t)R+r+3]=jy_sat_i32(_mm512_reduce_add_ps(a30)-b3[0]); Y[1*(size_t)R+r+3]=jy_sat_i32(_mm512_reduce_add_ps(a31)-b3[1]); Y[2*(size_t)R+r+3]=jy_sat_i32(_mm512_reduce_add_ps(a32)-b3[2]); \
        if ((NTO) >= 4) { \
            Y[3*(size_t)R+r]=jy_sat_i32(_mm512_reduce_add_ps(a03)-b0[3]); Y[3*(size_t)R+r+1]=jy_sat_i32(_mm512_reduce_add_ps(a13)-b1[3]); \
            Y[3*(size_t)R+r+2]=jy_sat_i32(_mm512_reduce_add_ps(a23)-b2[3]); Y[3*(size_t)R+r+3]=jy_sat_i32(_mm512_reduce_add_ps(a33)-b3[3]); \
        } \
    } \
    for (; r < r1; r++) { \
        const uint8_t *wp = w + (size_t)r * rb; \
        const uint16_t *ap = sc + (size_t)r * nb32; \
        const int8_t *xp = Xp; \
        __m512 a0=_mm512_setzero_ps(),a1=a0,a2=a0,a3=a0; __m128 c = _mm_setzero_ps(); \
        for (int g = 0; g < nb64; g++, xp += 256) { \
            __m512i wu = unpack64_u8(wp+g*32,lut,m0f); \
            float s0=_cvtsh_ss(ap[2*g]), s1=_cvtsh_ss(ap[2*g+1]); \
            __m512 sv=_mm512_mask_mov_ps(_mm512_set1_ps(s0),hi_mask,_mm512_set1_ps(s1)); \
            c=_mm_fmadd_ps(_mm_loadu_ps(xsumT0+g*4),_mm_set1_ps(s0),c); \
            c=_mm_fmadd_ps(_mm_loadu_ps(xsumT1+g*4),_mm_set1_ps(s1),c); \
            a0=_mm512_fmadd_ps(_mm512_cvtepi32_ps(jy_dpbusd0_m(wu,xp+  0)),sv,a0); \
            a1=_mm512_fmadd_ps(_mm512_cvtepi32_ps(jy_dpbusd0_m(wu,xp+ 64)),sv,a1); \
            a2=_mm512_fmadd_ps(_mm512_cvtepi32_ps(jy_dpbusd0_m(wu,xp+128)),sv,a2); \
            a3=_mm512_fmadd_ps(_mm512_cvtepi32_ps(jy_dpbusd0_m(wu,xp+192)),sv,a3); \
        } \
        float b[4]; _mm_storeu_ps(b, c); \
        Y[0*(size_t)R+r]=jy_sat_i32(_mm512_reduce_add_ps(a0)-b[0]); Y[1*(size_t)R+r]=jy_sat_i32(_mm512_reduce_add_ps(a1)-b[1]); \
        Y[2*(size_t)R+r]=jy_sat_i32(_mm512_reduce_add_ps(a2)-b[2]); \
        if ((NTO) >= 4) Y[3*(size_t)R+r]=jy_sat_i32(_mm512_reduce_add_ps(a3)-b[3]); \
    } \
}
JY_MM32_4X4_DEF(mm32_4x4_rng, 4)
JY_MM32_4X4_DEF(mm32_4x3p_rng, 3)
#undef JY_MM32_4X4_DEF

#define JY_MM32_2XN_DEF(NT) \
__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c"))) \
static void mm32_2x##NT##_rng(const uint8_t *w, const int8_t *Xp, const uint16_t *sc, int32_t *Y, \
                              int R, int K, const float *xsumT0, const float *xsumT1, int r0, int r1) { \
    const int nb32 = K >> 5, nb64 = K >> 6; const size_t rb = (size_t)nb32 * 16; \
    const __m512i lut = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)JY_TAB_U8)); \
    const __m512i m0f = _mm512_set1_epi8(0x0F); const __mmask16 hi_mask = 0xFF00u; \
    int r = r0; \
    for (; r + 1 < r1; r += 2) { \
        const uint8_t *wp0 = w + (size_t)r * rb, *wp1 = wp0 + rb; \
        const uint16_t *ap0 = sc + (size_t)r * nb32, *ap1 = ap0 + nb32; \
        const int8_t *xp = Xp; const float *xs0 = xsumT0, *xs1 = xsumT1; \
        __m512 a0[NT], a1[NT]; float c0[NT], c1[NT]; \
        for (int j = 0; j < (NT); j++) { a0[j]=_mm512_setzero_ps(); a1[j]=_mm512_setzero_ps(); c0[j]=0.0f; c1[j]=0.0f; } \
        for (int g = 0; g < nb64; g++, xp += (NT) * 64, xs0 += (NT), xs1 += (NT)) { \
            _mm_prefetch((const char *)(wp0+g*32+256),_MM_HINT_T0); _mm_prefetch((const char *)(wp1+g*32+256),_MM_HINT_T0); \
            __m512i wu0 = unpack64_u8(wp0+g*32,lut,m0f), wu1 = unpack64_u8(wp1+g*32,lut,m0f); \
            float s00=_cvtsh_ss(ap0[2*g]), s01=_cvtsh_ss(ap0[2*g+1]); \
            float s10=_cvtsh_ss(ap1[2*g]), s11=_cvtsh_ss(ap1[2*g+1]); \
            __m512 sv0=_mm512_mask_mov_ps(_mm512_set1_ps(s00),hi_mask,_mm512_set1_ps(s01)); \
            __m512 sv1=_mm512_mask_mov_ps(_mm512_set1_ps(s10),hi_mask,_mm512_set1_ps(s11)); \
            for (int j = 0; j < (NT); j++) { \
                __m512i xv = _mm512_load_si512((const __m512i *)(xp + j * 64)); \
                a0[j]=_mm512_fmadd_ps(_mm512_cvtepi32_ps(jy_dpbusd0(wu0,xv)),sv0,a0[j]); \
                a1[j]=_mm512_fmadd_ps(_mm512_cvtepi32_ps(jy_dpbusd0(wu1,xv)),sv1,a1[j]); \
                c0[j] += xs0[j] * s00 + xs1[j] * s01; \
                c1[j] += xs0[j] * s10 + xs1[j] * s11; \
            } \
        } \
        for (int j = 0; j < (NT); j++) { \
            Y[(size_t)j*R+r]   = jy_sat_i32(_mm512_reduce_add_ps(a0[j]) - c0[j]); \
            Y[(size_t)j*R+r+1] = jy_sat_i32(_mm512_reduce_add_ps(a1[j]) - c1[j]); \
        } \
    } \
    for (; r < r1; r++) { \
        const uint8_t *wp = w + (size_t)r * rb; \
        const uint16_t *ap = sc + (size_t)r * nb32; \
        const int8_t *xp = Xp; const float *xs0 = xsumT0, *xs1 = xsumT1; \
        __m512 a[NT]; float c[NT]; \
        for (int j = 0; j < (NT); j++) { a[j]=_mm512_setzero_ps(); c[j]=0.0f; } \
        for (int g = 0; g < nb64; g++, xp += (NT) * 64, xs0 += (NT), xs1 += (NT)) { \
            __m512i wu = unpack64_u8(wp+g*32,lut,m0f); \
            float s0=_cvtsh_ss(ap[2*g]), s1=_cvtsh_ss(ap[2*g+1]); \
            __m512 sv=_mm512_mask_mov_ps(_mm512_set1_ps(s0),hi_mask,_mm512_set1_ps(s1)); \
            for (int j = 0; j < (NT); j++) { \
                a[j]=_mm512_fmadd_ps(_mm512_cvtepi32_ps(jy_dpbusd0_m(wu,xp+j*64)),sv,a[j]); \
                c[j] += xs0[j] * s0 + xs1[j] * s1; \
            } \
        } \
        for (int j = 0; j < (NT); j++) Y[(size_t)j*R+r] = jy_sat_i32(_mm512_reduce_add_ps(a[j]) - c[j]); \
    } \
}
JY_MM32_2XN_DEF(2) JY_MM32_2XN_DEF(3) JY_MM32_2XN_DEF(5) JY_MM32_2XN_DEF(6) JY_MM32_2XN_DEF(7)
#undef JY_MM32_2XN_DEF

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")))
static void mm32_2xN_rng(const uint8_t *w, const int8_t *Xp, const uint16_t *sc, int32_t *Y,
                         int R, int K, const float *xsumT0, const float *xsumT1, int nt, int r0, int r1) {
    switch (nt) {
        case 2: mm32_2x2_rng(w, Xp, sc, Y, R, K, xsumT0, xsumT1, r0, r1); break;
        case 3: mm32_2x3_rng(w, Xp, sc, Y, R, K, xsumT0, xsumT1, r0, r1); break;
        case 5: mm32_2x5_rng(w, Xp, sc, Y, R, K, xsumT0, xsumT1, r0, r1); break;
        case 6: mm32_2x6_rng(w, Xp, sc, Y, R, K, xsumT0, xsumT1, r0, r1); break;
        case 7: mm32_2x7_rng(w, Xp, sc, Y, R, K, xsumT0, xsumT1, r0, r1); break;
        default: break;
    }
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")))
static void sm_avx512_rng(const uint8_t *wc, const int8_t *x, const uint16_t *ac, int32_t *y,
                          int R, int blk, float *acc, const int *nz, int nnz, int r0, int r1) {
    const int nb_w = R >> 5;
    const int nb_s = (blk == 64) ? (R >> 6) : nb_w;
    const size_t col_b = (size_t)nb_w * 16;
    const int g0 = r0 >> 6, g1 = r1 >> 6;
    const __m512i lut = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)JY_TAB_S8));
    const __m512i m0f = _mm512_set1_epi8(0x0F);
    memset(acc + r0, 0, (size_t)(r1 - r0) * sizeof(float));
    int j = 0;
    for (; j + 1 < nnz; j += 2) {
        int k0 = nz[j], k1 = nz[j + 1];
        float xv0 = (float)x[k0], xv1 = (float)x[k1];
        const uint8_t *cp0 = wc + (size_t)k0 * col_b, *cp1 = wc + (size_t)k1 * col_b;
        const uint16_t *sp0 = ac + (size_t)k0 * nb_s, *sp1 = ac + (size_t)k1 * nb_s;
        if (j + 3 < nnz) {
            _mm_prefetch((const char *)(wc + (size_t)nz[j + 2] * col_b + (size_t)g0 * 32), _MM_HINT_T0);
            _mm_prefetch((const char *)(wc + (size_t)nz[j + 3] * col_b + (size_t)g0 * 32), _MM_HINT_T0);
        }
        for (int g = g0; g < g1; g++) {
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
        for (int g = g0; g < g1; g++) {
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
    for (int r = r0; r < r1; r++) y[r] = jy_sat_i32(acc[r]);
}

__attribute__((target("avx512f,fma")))
static void fp32_mv_avx512_rng(const float *W, const float *x, float *y, int K, int r0, int r1) {
    int r = r0;
    for (; r + 1 < r1; r += 2) {
        const float *w0 = W + (size_t)r * K, *w1 = w0 + K;
        __m512 a0 = _mm512_setzero_ps(), a1 = a0;
        int k = 0;
        for (; k + 15 < K; k += 16) {
            __m512 xv = _mm512_loadu_ps(x + k);
            a0 = _mm512_fmadd_ps(_mm512_loadu_ps(w0 + k), xv, a0);
            a1 = _mm512_fmadd_ps(_mm512_loadu_ps(w1 + k), xv, a1);
        }
        float s0 = _mm512_reduce_add_ps(a0), s1 = _mm512_reduce_add_ps(a1);
        for (; k < K; k++) { s0 += w0[k] * x[k]; s1 += w1[k] * x[k]; }
        y[r] = s0; y[r + 1] = s1;
    }
    for (; r < r1; r++) {
        const float *wr = W + (size_t)r * K;
        __m512 a0 = _mm512_setzero_ps(), a1 = a0;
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

// ---------- Persistent spin-then-sleep thread pool (up to 8 threads) ----------
#define JY_MAX_THR 8
typedef struct {
    int op; // 1=mv64, 2=mv32, 3=mm64_8, 4=mm64_4, 5=mm64_N, 6=mm32_8, 7=mm32_4, 8=mm32_N, 9=fp32, 10=sm
    const uint8_t *w;
    const int8_t *X;
    const uint16_t *sc;
    int32_t *Y;
    const int32_t *xs_i;
    const float *xs0, *xs1, *fpW, *fpx;
    float *fpy;
    const int *nz;
    int R, K, nt, nthr, align, nnz, blk;
} jy_task_t;

static pthread_mutex_t g_pmx = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t  g_pcv = PTHREAD_COND_INITIALIZER;
static pthread_cond_t  g_dcv = PTHREAD_COND_INITIALIZER;
static pthread_t g_thr[JY_MAX_THR];
static int g_started = 0, g_stopping = 0, g_nworkers = 0;
static volatile int g_gen = 0, g_left = 0;
static int g_sleeping[JY_MAX_THR];
static jy_task_t g_task;
static int g_default_threads = 0; // 0=unset (env JYTRON_THREADS or 1)

static void jy_exec_range(const jy_task_t *t, int r0, int r1) {
    if (r0 >= r1) return;
    switch (t->op) {
        case 1: mv_s64_vnni_rng(t->w, t->X, t->sc, t->Y, t->K, t->xs_i, r0, r1); break;
        case 2: mv_s32_vnni_rng(t->w, t->X, t->sc, t->Y, t->K, t->xs_i, r0, r1); break;
        case 3: mm64_2x8_rng(t->w, t->X, t->sc, t->Y, t->R, t->K, t->xs0, r0, r1); break;
        case 4: mm64_4x4_rng(t->w, t->X, t->sc, t->Y, t->R, t->K, t->xs0, r0, r1); break;
        case 5: mm64_2xN_rng(t->w, t->X, t->sc, t->Y, t->R, t->K, t->xs0, t->nt, r0, r1); break;
        case 6: mm32_2x8_rng(t->w, t->X, t->sc, t->Y, t->R, t->K, t->xs0, t->xs1, r0, r1); break;
        case 7: mm32_4x4_rng(t->w, t->X, t->sc, t->Y, t->R, t->K, t->xs0, t->xs1, r0, r1); break;
        case 8: mm32_2xN_rng(t->w, t->X, t->sc, t->Y, t->R, t->K, t->xs0, t->xs1, t->nt, r0, r1); break;
        case 9: fp32_mv_avx512_rng(t->fpW, t->fpx, t->fpy, t->K, r0, r1); break;
        case 10: sm_avx512_rng(t->w, t->X, t->sc, t->Y, t->R, t->blk, t->fpy, t->nz, t->nnz, r0, r1); break;
        case 11: mm64_2x7p_rng(t->w, t->X, t->sc, t->Y, t->R, t->K, t->xs0, r0, r1); break;
        case 12: mm64_4x3p_rng(t->w, t->X, t->sc, t->Y, t->R, t->K, t->xs0, r0, r1); break;
        case 13: mm32_2x7p_rng(t->w, t->X, t->sc, t->Y, t->R, t->K, t->xs0, t->xs1, r0, r1); break;
        case 14: mm32_4x3p_rng(t->w, t->X, t->sc, t->Y, t->R, t->K, t->xs0, t->xs1, r0, r1); break;
        default: break;
    }
}

static void jy_row_slice(int R, int nthr, int align, int tid, int *r0, int *r1) {
    int nblk = (R + align - 1) / align;
    int per = nblk / nthr;
    int rem = nblk % nthr;
    int b0 = tid * per + (tid < rem ? tid : rem);
    int b1 = b0 + per + (tid < rem ? 1 : 0);
    int s = b0 * align, e = b1 * align;
    if (s > R) s = R;
    if (e > R) e = R;
    *r0 = s; *r1 = e;
}

static void *jy_worker(void *arg) {
    int tid = (int)(intptr_t)arg; // 1..g_nworkers
    int seen = 0;
    for (;;) {
        int spin = 0;
        while (__atomic_load_n(&g_gen, __ATOMIC_ACQUIRE) == seen && !__atomic_load_n(&g_stopping, __ATOMIC_RELAXED)) {
            if (spin < 20000) {
                __asm__ volatile("pause" ::: "memory");
                spin++;
            } else {
                pthread_mutex_lock(&g_pmx);
                if (g_gen == seen && !g_stopping) {
                    g_sleeping[tid] = 1;
                    pthread_cond_wait(&g_pcv, &g_pmx);
                    g_sleeping[tid] = 0;
                }
                pthread_mutex_unlock(&g_pmx);
            }
        }
        if (__atomic_load_n(&g_stopping, __ATOMIC_RELAXED)) break;
        seen = __atomic_load_n(&g_gen, __ATOMIC_ACQUIRE);
        if (tid < g_task.nthr) {
            int r0, r1;
            jy_row_slice(g_task.R, g_task.nthr, g_task.align, tid, &r0, &r1);
            jy_exec_range(&g_task, r0, r1);
            if (__atomic_sub_fetch(&g_left, 1, __ATOMIC_ACQ_REL) == 0) {
                pthread_mutex_lock(&g_pmx);
                pthread_cond_signal(&g_dcv);
                pthread_mutex_unlock(&g_pmx);
            }
        }
    }
    return NULL;
}

static void jy_ensure_pool(int need_threads) {
    if (need_threads <= 1) return;
    if (need_threads > JY_MAX_THR) need_threads = JY_MAX_THR;
    int need_w = need_threads - 1;
    pthread_mutex_lock(&g_pmx);
    if (!g_started) {
        g_started = 1;
        g_stopping = 0;
    }
    while (g_nworkers < need_w) {
        int id = g_nworkers + 1;
        g_sleeping[id] = 0;
        if (pthread_create(&g_thr[id], NULL, jy_worker, (void *)(intptr_t)id) != 0) break;
        g_nworkers++;
    }
    pthread_mutex_unlock(&g_pmx);
}

static int jy_ncpus(void) {
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    if (n < 1) n = 1;
    if (n > JY_MAX_THR) n = JY_MAX_THR;
    return (int)n;
}

static int jy_resolve_threads(int req, size_t macs) {
    if (req <= 0) {
        if (g_default_threads > 0) req = g_default_threads;
        else {
            const char *ev = getenv("JYTRON_THREADS");
            if (ev && ev[0]) req = atoi(ev);
            if (req <= 0) {
                int nc = jy_ncpus();
                req = (nc >= 2 && macs >= 16000000ULL) ? nc : 1;
            }
        }
    }
    if (req < 1) req = 1;
    if (req > JY_MAX_THR) req = JY_MAX_THR;
    return req;
}

static void jy_dispatch(const jy_task_t *task, int req_thr) {
    if (req_thr <= 1 || task->R < task->align * 2) {
        jy_exec_range(task, 0, task->R);
        return;
    }
    jy_ensure_pool(req_thr);
    int nthr = g_nworkers + 1;
    if (nthr > req_thr) nthr = req_thr;
    if (nthr <= 1) { jy_exec_range(task, 0, task->R); return; }
    g_task = *task;
    g_task.nthr = nthr;
    __atomic_store_n(&g_left, nthr - 1, __ATOMIC_RELEASE);
    __atomic_add_fetch(&g_gen, 1, __ATOMIC_SEQ_CST);
    int any_sleep = 0;
    for (int i = 1; i < nthr; i++) if (__atomic_load_n(&g_sleeping[i], __ATOMIC_ACQUIRE)) { any_sleep = 1; break; }
    if (any_sleep) {
        pthread_mutex_lock(&g_pmx);
        pthread_cond_broadcast(&g_pcv);
        pthread_mutex_unlock(&g_pmx);
    }
    int r0, r1;
    jy_row_slice(g_task.R, nthr, g_task.align, 0, &r0, &r1);
    jy_exec_range(&g_task, r0, r1);
    int spin = 0;
    while (__atomic_load_n(&g_left, __ATOMIC_ACQUIRE) > 0) {
        if (spin < 50000) {
            __asm__ volatile("pause" ::: "memory");
            spin++;
        } else {
            pthread_mutex_lock(&g_pmx);
            if (__atomic_load_n(&g_left, __ATOMIC_ACQUIRE) > 0)
                pthread_cond_wait(&g_dcv, &g_pmx);
            pthread_mutex_unlock(&g_pmx);
        }
    }
}
#endif

// ---------- Public C ABI exported to jy_rt.py ----------
int jy_rt_set_threads(int nthreads) {
#if JY_X86
    if (nthreads < 0) nthreads = 0;
    if (nthreads > JY_MAX_THR) nthreads = JY_MAX_THR;
    g_default_threads = nthreads;
    if (nthreads >= 2) jy_ensure_pool(nthreads);
    return g_default_threads;
#else
    (void)nthreads;
    return 1;
#endif
}

int jy_rt_matvec_t(const uint8_t *w, const int8_t *x, const uint16_t *sc, int32_t *y,
                   int R, int K, int blk, int threads) {
    if ((blk != 32 && blk != 64) || R <= 0 || K <= 0 || (K & (blk - 1)) != 0) return -1;
#if JY_X86
    int lvl = jy_rt_simd_level();
    if (lvl == 2 && (K & 63) == 0) {
        int32_t stk[1024];
        int nb = (blk == 64) ? (K >> 6) : (K >> 5);
        int32_t *xs = (nb <= 1024) ? stk : (int32_t *)malloc((size_t)nb * sizeof(int32_t));
        if (!xs) return -2;
        if (blk == 64) precomp_xsum64(x, xs, K);
        else precomp_xsum32(x, xs, K);
        int nt = jy_resolve_threads(threads, (size_t)R * (size_t)K);
        jy_task_t t = { blk == 64 ? 1 : 2, w, x, sc, y, xs, NULL, NULL, NULL, NULL, NULL, NULL, R, K, 1, 1, 4, 0, blk };
        jy_dispatch(&t, nt);
        if (xs != stk) free(xs);
        return 0;
    }
    if (lvl >= 1) { mv_avx2(w, x, sc, y, R, K, blk); return 0; }
#else
    (void)threads;
#endif
    mv_scalar(w, x, sc, y, R, K, blk);
    return 0;
}

int jy_rt_matvec(const uint8_t *w, const int8_t *x, const uint16_t *sc, int32_t *y,
                 int R, int K, int blk) {
    return jy_rt_matvec_t(w, x, sc, y, R, K, blk, 1);
}

int jy_rt_matmul_t(const uint8_t *w, const int8_t *X, const uint16_t *sc, int32_t *Y,
                   int R, int K, int B, int blk, int threads) {
    if ((blk != 32 && blk != 64) || R <= 0 || K <= 0 || B <= 0 || (K & (blk - 1)) != 0) return -1;
#if JY_X86
    int lvl = jy_rt_simd_level();
    if (lvl == 2 && (K & 63) == 0) {
        int nt = jy_resolve_threads(threads, (size_t)R * (size_t)K * (size_t)B);
        if (B == 1) return jy_rt_matvec_t(w, X, sc, Y, R, K, blk, nt);
        const int nb64 = K >> 6;
        size_t xp_bytes = (size_t)8 * (size_t)K;
        static _Thread_local int8_t *tls_xp = NULL;
        static _Thread_local size_t tls_xp_cap = 0;
        if (tls_xp_cap < xp_bytes) {
            int8_t *nbuf = NULL;
            if (posix_memalign((void **)&nbuf, 64, xp_bytes) != 0) return -2;
            free(tls_xp);
            tls_xp = nbuf;
            tls_xp_cap = xp_bytes;
        }
        int8_t *Xp = tls_xp;
        float xs0_stk[2048], xs1_stk[2048];
        size_t xs_need = (size_t)nb64 * 8;
        float *xs0 = (xs_need <= 2048) ? xs0_stk : (float *)malloc(xs_need * sizeof(float));
        float *xs1 = (blk == 32) ? ((xs_need <= 2048) ? xs1_stk : (float *)malloc(xs_need * sizeof(float))) : NULL;
        if (!xs0 || (blk == 32 && !xs1)) { if (xs0 != xs0_stk) free(xs0); if (xs1 && xs1 != xs1_stk) free(xs1); return -2; }
        int t = 0;
        while (t < B) {
            int rem = B - t;
            int chunk = (rem >= 8) ? 8 : rem;
            if (chunk == 1) {
                jy_rt_matvec_t(w, X + (size_t)t * K, sc, Y + (size_t)t * R, R, K, blk, nt);
            } else {
                const int8_t *Xt = X + (size_t)t * K;
                int32_t *Yt = Y + (size_t)t * R;
                if (blk == 64) {
                    // v1.5 optimal dispatch: pad B=7->2x8, pad B=3->4x4; keep zero-spill native 2x5/2x6/4x4/2x8!
                    int op, align;
                    if (chunk == 8) { pack_x_xsum64_T(Xt, Xp, xs0, K, 8); op = 3; align = 2; }
                    else if (chunk == 7) { pack_x_xsum64_pad(Xt, Xp, xs0, K, 7, 8); op = 11; align = 2; }
                    else if (chunk == 4) { pack_x_xsum64_T(Xt, Xp, xs0, K, 4); op = 4; align = 4; }
                    else if (chunk == 3) { pack_x_xsum64_pad(Xt, Xp, xs0, K, 3, 4); op = 12; align = 4; }
                    else { pack_x_xsum64_T(Xt, Xp, xs0, K, chunk); op = 5; align = 2; }
                    jy_task_t task = { op, w, Xp, sc, Yt, NULL, xs0, NULL, NULL, NULL, NULL, NULL, R, K, chunk, 1, align, 0, 64 };
                    jy_dispatch(&task, nt);
                } else {
                    int op, align;
                    if (chunk == 8) { pack_x_xsum32_T(Xt, Xp, xs0, xs1, K, 8); op = 6; align = 2; }
                    else if (chunk == 7) { pack_x_xsum32_pad(Xt, Xp, xs0, xs1, K, 7, 8); op = 13; align = 2; }
                    else if (chunk == 4) { pack_x_xsum32_T(Xt, Xp, xs0, xs1, K, 4); op = 7; align = 4; }
                    else if (chunk == 3) { pack_x_xsum32_pad(Xt, Xp, xs0, xs1, K, 3, 4); op = 14; align = 4; }
                    else { pack_x_xsum32_T(Xt, Xp, xs0, xs1, K, chunk); op = 8; align = 2; }
                    jy_task_t task = { op, w, Xp, sc, Yt, NULL, xs0, xs1, NULL, NULL, NULL, NULL, R, K, chunk, 1, align, 0, 32 };
                    jy_dispatch(&task, nt);
                }
            }
            t += chunk;
        }
        if (xs0 != xs0_stk) free(xs0);
        if (xs1 && xs1 != xs1_stk) free(xs1);
        return 0;
    }
    if (lvl >= 1) { mm_avx2(w, X, sc, Y, R, K, B, blk); return 0; }
#else
    (void)threads;
#endif
    for (int t = 0; t < B; t++) mv_scalar(w, X + (size_t)t * K, sc, Y + (size_t)t * R, R, K, blk);
    return 0;
}

int jy_rt_matmul(const uint8_t *w, const int8_t *X, const uint16_t *sc, int32_t *Y,
                 int R, int K, int B, int blk) {
    return jy_rt_matmul_t(w, X, sc, Y, R, K, B, blk, 1);
}

int jy_rt_smatvec_t(const uint8_t *wc, const int8_t *x, const uint16_t *ac, int32_t *y,
                    int R, int K, int blk, int threads) {
    if ((blk != 32 && blk != 64) || R <= 0 || K <= 0 || (R & (blk - 1)) != 0) return -1;
    float stk[4096];
    float *acc = (R <= 4096) ? stk : (float *)malloc((size_t)R * sizeof(float));
    if (!acc) return -2;
#if JY_X86
    int lvl = jy_rt_simd_level();
    if (lvl == 2 && (R & 63) == 0) {
        int nz_stk[8192];
        int *nz = (K <= 8192) ? nz_stk : (int *)malloc((size_t)K * sizeof(int));
        if (!nz) { if (acc != stk) free(acc); return -2; }
        int nnz = 0;
        for (int k = 0; k < K; k++) if (x[k] != 0) nz[nnz++] = k;
        int nt = jy_resolve_threads(threads, (size_t)R * (size_t)nnz);
        jy_task_t task = { 10, wc, x, ac, y, NULL, NULL, NULL, NULL, NULL, acc, nz, R, K, 1, 1, 64, nnz, blk };
        jy_dispatch(&task, nt);
        if (nz != nz_stk) free(nz);
    }
    else if (lvl >= 1) { sm_avx2(wc, x, ac, y, R, K, blk, acc); }
    else { sm_scalar(wc, x, ac, y, R, K, blk, acc); }
#else
    (void)threads;
    sm_scalar(wc, x, ac, y, R, K, blk, acc);
#endif
    if (acc != stk) free(acc);
    return 0;
}

int jy_rt_smatvec(const uint8_t *wc, const int8_t *x, const uint16_t *ac, int32_t *y,
                  int R, int K, int blk) {
    return jy_rt_smatvec_t(wc, x, ac, y, R, K, blk, 1);
}

int jy_rt_fp32_mv_t(const float *W, const float *x, float *y, int R, int K, int threads) {
    if (R <= 0 || K <= 0) return -1;
#if JY_X86
    int lvl = jy_rt_simd_level();
    if (lvl == 2) {
        int nt = jy_resolve_threads(threads, (size_t)R * (size_t)K);
        jy_task_t task = { 9, NULL, NULL, NULL, NULL, NULL, NULL, NULL, W, x, y, NULL, R, K, 1, 1, 2, 0, 0 };
        jy_dispatch(&task, nt);
        return 0;
    }
    if (lvl >= 1) { fp32_mv_avx2_rt(W, x, y, R, K); return 0; }
#else
    (void)threads;
#endif
    for (int r = 0; r < R; r++) {
        const float *wr = W + (size_t)r * K;
        float acc = 0.0f;
        for (int k = 0; k < K; k++) acc += wr[k] * x[k];
        y[r] = acc;
    }
    return 0;
}

int jy_rt_fp32_mv(const float *W, const float *x, float *y, int R, int K) {
    return jy_rt_fp32_mv_t(W, x, y, R, K, 1);
}
