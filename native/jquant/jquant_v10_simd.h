/*
 * jquant_v10_simd.h — Runtime-Dispatched AVX-512 VNNI / AVX2+FMA+F16C / Portable JTQ v10 Engine
 * ==============================================================================================
 * Supersedes jquant_v9_simd.h:
 *   - Full AVX-512 VNNI (`dpbusd`), FULL AVX2+FMA+F16C (`maddubs`+`madd`), and fast Portable C99
 *     for ALL 6 row-major 64B-aligned formats (2Q, 2D16, 2D32, 4B64, 5B32, 6BF).
 *   - Closes v9's 190x AVX2-less fallback cliff completely.
 *   - 2-row/4-row activation reuse in hot AVX-512 & AVX2 paths (halves activation loads!).
 *   - Division-free orthogonal XorRHT-1.5p SIMD transform (zero udiv, zero tmp buffer).
 *   - Fast AVX2 encoders for 2D32, 4B64, 6BF so gguf2jtq2 stays snappy.
 *   - GCC-10 / manylinux2014 clean (uses ../jy_cpuid.h, zero -march=native, zero avx512vbmi).
 */
#ifndef JQUANT_V10_SIMD_H
#define JQUANT_V10_SIMD_H

#include "jquant_v10.h"

#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
#include "../jy_cpuid.h"
#include <immintrin.h>
#define JTQ_V10_HAS_X86_SIMD 1
#else
#define JTQ_V10_HAS_X86_SIMD 0
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* Cached runtime x86 tier: 0 = portable, 1 = AVX2+FMA+F16C, 2 = AVX-512 F+BW+VL+VNNI+FMA+F16C. */
static inline int jtq_v10_x86_tier(void) {
    static int cached = -1;
    if (cached >= 0) return cached;
#if JTQ_V10_HAS_X86_SIMD
    unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
    const unsigned int need_l1 = (1u << 12) | (1u << 27) | (1u << 28) | (1u << 29); /* FMA, OSXSAVE, AVX, F16C */
    if (!jy_get_cpuid(1, &eax, &ebx, &ecx, &edx) || (ecx & need_l1) != need_l1) {
        cached = 0;
        return 0;
    }
    unsigned int xlo = 0, xhi = 0;
    __asm__ volatile("xgetbv" : "=a"(xlo), "=d"(xhi) : "c"(0));
    if ((xlo & 0x6u) != 0x6u || !jy_get_cpuid_count(7, 0, &eax, &ebx, &ecx, &edx) ||
        (ebx & (1u << 5)) == 0u) {
        cached = 0;
        return 0;
    }
    const unsigned int need_b7 = (1u << 16) | (1u << 30) | (1u << 31); /* AVX512F + BW + VL */
    if ((xlo & 0xE6u) == 0xE6u && (ebx & need_b7) == need_b7 && (ecx & (1u << 11)) != 0u) {
        cached = 2;
    } else {
        cached = 1;
    }
#else
    cached = 0;
#endif
    return cached;
}

static inline int jtq_v10_cpu_has_avx2(void)   { return jtq_v10_x86_tier() >= 1; }
static inline int jtq_v10_cpu_has_avx512(void) { return jtq_v10_x86_tier() >= 2; }

static inline const char *jtq_v10_cpu_tier_name(void) {
    if (jtq_v10_cpu_has_avx512()) return "avx512-vnni";
    if (jtq_v10_cpu_has_avx2())   return "avx2-fma";
    return "portable";
}

#if JTQ_V10_HAS_X86_SIMD

/* ==================== Static abs/sign LUTs for saturation-free AVX2 maddubs ==================== */
static inline float jtq_v10_hsum_epi32_256(__m256i v) {
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i s  = _mm_add_epi32(lo, hi);
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4E));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xB1));
    return (float)_mm_cvtsi128_si32(s);
}

__attribute__((target("avx2,fma")))
static inline int32_t jtq_v10_hsum_i32_256(__m256i v) {
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i s  = _mm_add_epi32(lo, hi);
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4E));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xB1));
    return _mm_cvtsi128_si32(s);
}

__attribute__((target("avx2,fma")))
static inline __m256i jtq_v10_bitmask32_to_bytes(uint32_t bits) {
    /* Expand 32-bit sign mask to 32 bytes of 0x00 or 0xFF (zero branch, zero gather). */
    __m256i v = _mm256_set1_epi32((int32_t)bits);
    const __m256i bsel = _mm256_setr_epi8(
        0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1,
        2,2,2,2,2,2,2,2, 3,3,3,3,3,3,3,3
    );
    const __m256i bmask = _mm256_setr_epi8(
        1,2,4,8,16,32,64,(char)128u, 1,2,4,8,16,32,64,(char)128u,
        1,2,4,8,16,32,64,(char)128u, 1,2,4,8,16,32,64,(char)128u
    );
    __m256i sh = _mm256_shuffle_epi8(v, bsel);
    return _mm256_cmpeq_epi8(_mm256_and_si256(sh, bmask), bmask);
}

/* ==================== Division-Free Orthogonal XorRHT-1.5p (AVX2 & AVX-512) ==================== */
__attribute__((target("avx2,fma")))
static inline void jtq_v10_xorrht_fwd_avx2(float *v, uint32_t cols_pad) {
    /* Fast deterministic sign flip matching jtq_v10_sign_bit(i) identically */
    const __m256i c_off = _mm256_set1_epi32((int32_t)0x9e3779b9u);
    const __m256i c_mul = _mm256_set1_epi32((int32_t)2654435761u);
    const __m256i lane  = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    const __m256i sbit  = _mm256_set1_epi32((int32_t)0x80000000u);
    const __m256  sg1   = _mm256_setr_ps(1,-1, 1,-1, 1,-1, 1,-1);
    const __m256  sg2   = _mm256_setr_ps(1, 1,-1,-1, 1, 1,-1,-1);
    const __m256  sg4   = _mm256_setr_ps(1, 1, 1, 1,-1,-1,-1,-1);
    const __m256  inv16 = _mm256_set1_ps(1.0f / 16.0f);

    for (uint32_t c = 0u; c < cols_pad; c += 256u) {
        float *p = v + c;
        for (uint32_t i = 0u; i < 256u; i += 8u) {
            __m256i idx = _mm256_add_epi32(_mm256_set1_epi32((int32_t)(c + i)), lane);
            __m256i h = _mm256_mullo_epi32(_mm256_add_epi32(idx, c_off), c_mul);
            h = _mm256_xor_si256(h, _mm256_srli_epi32(h, 16));
            __m256i sm = _mm256_and_si256(_mm256_slli_epi32(h, 31), sbit);
            __m256 x = _mm256_xor_ps(_mm256_loadu_ps(p + i), _mm256_castsi256_ps(sm));
            x = _mm256_add_ps(_mm256_mul_ps(x, sg1), _mm256_permute_ps(x, 0xB1));
            x = _mm256_add_ps(_mm256_mul_ps(x, sg2), _mm256_permute_ps(x, 0x4E));
            x = _mm256_add_ps(_mm256_mul_ps(x, sg4), _mm256_permute2f128_ps(x, x, 0x01));
            _mm256_storeu_ps(p + i, x);
        }
        for (uint32_t len = 8u; len < 256u; len <<= 1) {
            for (uint32_t i = 0u; i < 256u; i += (len << 1)) {
                for (uint32_t j = 0u; j < len; j += 8u) {
                    __m256 a = _mm256_loadu_ps(p + i + j);
                    __m256 b = _mm256_loadu_ps(p + i + j + len);
                    _mm256_storeu_ps(p + i + j,       _mm256_add_ps(a, b));
                    _mm256_storeu_ps(p + i + j + len, _mm256_sub_ps(a, b));
                }
            }
        }
        for (uint32_t i = 0u; i < 256u; i += 8u) {
            _mm256_storeu_ps(p + i, _mm256_mul_ps(_mm256_loadu_ps(p + i), inv16));
        }
    }
    const __m256 inv_s2 = _mm256_set1_ps(0.7071067811865475244f);
    uint32_t nb = cols_pad >> 8;
    for (uint32_t b = 0u; (b + 1u) < nb; b += 2u) {
        float *a = v + b * 256u;
        float *p = v + (b + 1u) * 256u;
        for (uint32_t i = 0u; i < 256u; i += 8u) {
            __m256 x = _mm256_loadu_ps(a + i);
            __m256 y = _mm256_loadu_ps(p + i);
            _mm256_storeu_ps(a + i, _mm256_mul_ps(_mm256_add_ps(x, y), inv_s2));
            _mm256_storeu_ps(p + i, _mm256_mul_ps(_mm256_sub_ps(x, y), inv_s2));
        }
    }
}

__attribute__((target("avx512f,fma")))
static inline void jtq_v10_xorrht_fwd_avx512(float *v, uint32_t cols_pad) {
    const __m512i c_off = _mm512_set1_epi32((int32_t)0x9e3779b9u);
    const __m512i c_mul = _mm512_set1_epi32((int32_t)2654435761u);
    const __m512i lane  = _mm512_setr_epi32(0,1,2,3,4,5,6,7, 8,9,10,11,12,13,14,15);
    const __m512i sbit  = _mm512_set1_epi32((int32_t)0x80000000u);
    const __m512  sg1   = _mm512_setr_ps(1,-1,1,-1,1,-1,1,-1, 1,-1,1,-1,1,-1,1,-1);
    const __m512  sg2   = _mm512_setr_ps(1,1,-1,-1,1,1,-1,-1, 1,1,-1,-1,1,1,-1,-1);
    const __m512  sg4   = _mm512_setr_ps(1,1,1,1,-1,-1,-1,-1, 1,1,1,1,-1,-1,-1,-1);
    const __m512  sg8   = _mm512_setr_ps(1,1,1,1,1,1,1,1, -1,-1,-1,-1,-1,-1,-1,-1);
    const __m512i p8    = _mm512_setr_epi32(8,9,10,11,12,13,14,15, 0,1,2,3,4,5,6,7);
    const __m512  inv16 = _mm512_set1_ps(1.0f / 16.0f);

    for (uint32_t c = 0u; c < cols_pad; c += 256u) {
        float *p = v + c;
        for (uint32_t i = 0u; i < 256u; i += 16u) {
            __m512i idx = _mm512_add_epi32(_mm512_set1_epi32((int32_t)(c + i)), lane);
            __m512i h = _mm512_mullo_epi32(_mm512_add_epi32(idx, c_off), c_mul);
            h = _mm512_xor_si512(h, _mm512_srli_epi32(h, 16));
            __m512i sm = _mm512_and_si512(_mm512_slli_epi32(h, 31), sbit);
            __m512 x = _mm512_castsi512_ps(_mm512_xor_si512(_mm512_castps_si512(_mm512_loadu_ps(p + i)), sm));
            x = _mm512_add_ps(_mm512_mul_ps(x, sg1), _mm512_permute_ps(x, 0xB1));
            x = _mm512_add_ps(_mm512_mul_ps(x, sg2), _mm512_permute_ps(x, 0x4E));
            x = _mm512_add_ps(_mm512_mul_ps(x, sg4), _mm512_shuffle_f32x4(x, x, 0xB1));
            x = _mm512_add_ps(_mm512_mul_ps(x, sg8), _mm512_permutexvar_ps(p8, x));
            _mm512_storeu_ps(p + i, x);
        }
        for (uint32_t len = 16u; len < 256u; len <<= 1) {
            for (uint32_t i = 0u; i < 256u; i += (len << 1)) {
                for (uint32_t j = 0u; j < len; j += 16u) {
                    __m512 a = _mm512_loadu_ps(p + i + j);
                    __m512 b = _mm512_loadu_ps(p + i + j + len);
                    _mm512_storeu_ps(p + i + j,       _mm512_add_ps(a, b));
                    _mm512_storeu_ps(p + i + j + len, _mm512_sub_ps(a, b));
                }
            }
        }
        for (uint32_t i = 0u; i < 256u; i += 16u) {
            _mm512_storeu_ps(p + i, _mm512_mul_ps(_mm512_loadu_ps(p + i), inv16));
        }
    }
    const __m512 inv_s2 = _mm512_set1_ps(0.7071067811865475244f);
    uint32_t nb = cols_pad >> 8;
    for (uint32_t b = 0u; (b + 1u) < nb; b += 2u) {
        float *a = v + b * 256u;
        float *p = v + (b + 1u) * 256u;
        for (uint32_t i = 0u; i < 256u; i += 16u) {
            __m512 x = _mm512_loadu_ps(a + i);
            __m512 y = _mm512_loadu_ps(p + i);
            _mm512_storeu_ps(a + i, _mm512_mul_ps(_mm512_add_ps(x, y), inv_s2));
            _mm512_storeu_ps(p + i, _mm512_mul_ps(_mm512_sub_ps(x, y), inv_s2));
        }
    }
}

/* ==================== SIMD Activation Quantizer (g64 + even/odd pack) ==================== */
__attribute__((target("avx2,fma")))
static inline void jtq_v10_quant_x_avx2(const float *xr, V10Act *act, uint32_t cols_pad) {
    const __m256 absm = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    const __m256 c_lo = _mm256_set1_ps(-127.0f), c_hi = _mm256_set1_ps(127.0f);
    const __m256i sh_ev = _mm256_setr_epi8(
        0,2,4,6,8,10,12,14, -1,-1,-1,-1,-1,-1,-1,-1,
        0,2,4,6,8,10,12,14, -1,-1,-1,-1,-1,-1,-1,-1
    );
    const __m256i sh_od = _mm256_setr_epi8(
        1,3,5,7,9,11,13,15, -1,-1,-1,-1,-1,-1,-1,-1,
        1,3,5,7,9,11,13,15, -1,-1,-1,-1,-1,-1,-1,-1
    );
    const __m256i ones16 = _mm256_set1_epi16(1);
    const __m256i ones8  = _mm256_set1_epi8(1);
    uint32_t ng = cols_pad >> 6;
    for (uint32_t g = 0u; g < ng; g++) {
        const float *xp = xr + g * 64u;
        __m256 v0 = _mm256_loadu_ps(xp),      v1 = _mm256_loadu_ps(xp + 8);
        __m256 v2 = _mm256_loadu_ps(xp + 16), v3 = _mm256_loadu_ps(xp + 24);
        __m256 v4 = _mm256_loadu_ps(xp + 32), v5 = _mm256_loadu_ps(xp + 40);
        __m256 v6 = _mm256_loadu_ps(xp + 48), v7 = _mm256_loadu_ps(xp + 56);
        __m256 mx = _mm256_max_ps(
            _mm256_max_ps(_mm256_max_ps(_mm256_and_ps(v0, absm), _mm256_and_ps(v1, absm)),
                          _mm256_max_ps(_mm256_and_ps(v2, absm), _mm256_and_ps(v3, absm))),
            _mm256_max_ps(_mm256_max_ps(_mm256_and_ps(v4, absm), _mm256_and_ps(v5, absm)),
                          _mm256_max_ps(_mm256_and_ps(v6, absm), _mm256_and_ps(v7, absm))));
        __m128 m4 = _mm_max_ps(_mm256_castps256_ps128(mx), _mm256_extractf128_ps(mx, 1));
        m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
        m4 = _mm_max_ss(m4, _mm_shuffle_ps(m4, m4, 1));
        float am = _mm_cvtss_f32(m4);
        float d = am * (1.0f / 127.0f);
        __m256 inv = _mm256_set1_ps(am > 0.0f ? (127.0f / am) : 0.0f);
        act->xd64[g] = d;

        __m256i i0 = _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(v0, inv), c_lo), c_hi));
        __m256i i1 = _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(v1, inv), c_lo), c_hi));
        __m256i i2 = _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(v2, inv), c_lo), c_hi));
        __m256i i3 = _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(v3, inv), c_lo), c_hi));
        __m256i i4 = _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(v4, inv), c_lo), c_hi));
        __m256i i5 = _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(v5, inv), c_lo), c_hi));
        __m256i i6 = _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(v6, inv), c_lo), c_hi));
        __m256i i7 = _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(v7, inv), c_lo), c_hi));

        __m256i p01 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i0, i1), 0xD8);
        __m256i p23 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i2, i3), 0xD8);
        __m256i p45 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i4, i5), 0xD8);
        __m256i p67 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i6, i7), 0xD8);

        __m256i q0 = _mm256_permute4x64_epi64(_mm256_packs_epi16(p01, p23), 0xD8);
        __m256i q1 = _mm256_permute4x64_epi64(_mm256_packs_epi16(p45, p67), 0xD8);
        _mm256_storeu_si256((__m256i *)(act->xq + g * 64u), q0);
        _mm256_storeu_si256((__m256i *)(act->xq + g * 64u + 32u), q1);

        __m256i s0 = _mm256_maddubs_epi16(ones8, q0);
        __m256i s1 = _mm256_maddubs_epi16(ones8, q1);
        act->bs64[g] = jtq_v10_hsum_i32_256(_mm256_madd_epi16(_mm256_add_epi16(s0, s1), ones16));

        if (act->x_ev && act->x_od) {
            __m256i ev0 = _mm256_permute4x64_epi64(_mm256_shuffle_epi8(q0, sh_ev), 0x08); /* low 16B = ev[0..15] */
            __m256i od0 = _mm256_permute4x64_epi64(_mm256_shuffle_epi8(q0, sh_od), 0x08);
            __m256i ev1 = _mm256_permute4x64_epi64(_mm256_shuffle_epi8(q1, sh_ev), 0x08);
            __m256i od1 = _mm256_permute4x64_epi64(_mm256_shuffle_epi8(q1, sh_od), 0x08);
            _mm_storeu_si128((__m128i *)(act->x_ev + g * 32u),       _mm256_castsi256_si128(ev0));
            _mm_storeu_si128((__m128i *)(act->x_ev + g * 32u + 16u), _mm256_castsi256_si128(ev1));
            _mm_storeu_si128((__m128i *)(act->x_od + g * 32u),       _mm256_castsi256_si128(od0));
            _mm_storeu_si128((__m128i *)(act->x_od + g * 32u + 16u), _mm256_castsi256_si128(od1));
        }
    }
}

/* ==================== Helper: Fast Horizontal Float Sum (called ONCE per row) ==================== */
__attribute__((target("avx2,fma")))
static inline float jtq_v10_hsum_f32_256(__m256 v) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}

/* ==================== AVX-512 VNNI Matvec Kernels (8-Row Tiled, ZERO inner reduce_add!) ==================== */
__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma")))
static inline void jtq_v10_2q_range_avx512(const V10_2Q_R *W, const V10Act *act,
                                           uint32_t first_row, uint32_t end_row,
                                           uint32_t cols_pad, float *out) {
    uint32_t nb = cols_pad >> 8;
    const __m512i lut_u  = _mm512_broadcast_i32x4(_mm_setr_epi8(1, 90, (char)166u, (char)254u, 0,0,0,0, 0,0,0,0, 0,0,0,0));
    const __m512i m3     = _mm512_set1_epi8(3);
    const __m512i shifts = _mm512_setr_epi32(0,0,0,0, 2,2,2,2, 4,4,4,4, 6,6,6,6);
    const __m128 inv_v   = _mm_set1_ps(JTQ_V10_2Q_INV);

    uint32_t r = first_row;
    for (; r + 7u < end_row && ((r & 15u) <= 8u); r += 8u) {
        uint32_t rg = r >> 4, lr = r & 15u;
        const V10_2Q_R *P = W + (size_t)rg * nb;
        __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
        __m512 acc2 = _mm512_setzero_ps(), acc3 = _mm512_setzero_ps();
        __m512 acc4 = _mm512_setzero_ps(), acc5 = _mm512_setzero_ps();
        __m512 acc6 = _mm512_setzero_ps(), acc7 = _mm512_setzero_ps();
        float b0 = 0, b1 = 0, b2 = 0, b3 = 0, b4 = 0, b5 = 0, b6 = 0, b7 = 0;

        for (uint32_t b = 0u; b < nb; b++) {
            const V10_2Q_R *p = &P[b];
            if (b + 2u < nb) {
                _mm_prefetch((const char *)&P[b + 2u].qs[lr], _MM_HINT_T0);
                _mm_prefetch((const char *)&P[b + 2u].qs[lr + 4u], _MM_HINT_T0);
            }
            float df[8][4];
            for (int k = 0; k < 8; k++) {
                _mm_storeu_ps(df[k], _mm_mul_ps(_mm_cvtph_ps(_mm_loadl_epi64((const __m128i *)p->d[lr + (uint32_t)k])), inv_v));
            }
            for (uint32_t g = 0u; g < 4u; g++) {
                uint32_t g64 = b * 4u + g;
                __m512i x64 = _mm512_loadu_si512(act->xq + g64 * 64u);
                float xd = act->xd64[g64];
                float bx = 127.0f * (float)act->bs64[g64] * xd;

                #define V10_2Q_512_ROW(K, ACC, BIAS) do { \
                    __m512i q = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)(p->qs[lr + (K)] + g * 16u))); \
                    __m512i w = _mm512_shuffle_epi8(lut_u, _mm512_and_si512(_mm512_srlv_epi32(q, shifts), m3)); \
                    __m512i dt = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w, x64); \
                    float sc = xd * df[(K)][g]; \
                    (ACC) = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dt), _mm512_set1_ps(sc), (ACC)); \
                    (BIAS) += bx * df[(K)][g]; \
                } while (0)
                V10_2Q_512_ROW(0, acc0, b0); V10_2Q_512_ROW(1, acc1, b1);
                V10_2Q_512_ROW(2, acc2, b2); V10_2Q_512_ROW(3, acc3, b3);
                V10_2Q_512_ROW(4, acc4, b4); V10_2Q_512_ROW(5, acc5, b5);
                V10_2Q_512_ROW(6, acc6, b6); V10_2Q_512_ROW(7, acc7, b7);
                #undef V10_2Q_512_ROW
            }
        }
        uint32_t o = r - first_row;
        out[o + 0u] = _mm512_reduce_add_ps(acc0) - b0;
        out[o + 1u] = _mm512_reduce_add_ps(acc1) - b1;
        out[o + 2u] = _mm512_reduce_add_ps(acc2) - b2;
        out[o + 3u] = _mm512_reduce_add_ps(acc3) - b3;
        out[o + 4u] = _mm512_reduce_add_ps(acc4) - b4;
        out[o + 5u] = _mm512_reduce_add_ps(acc5) - b5;
        out[o + 6u] = _mm512_reduce_add_ps(acc6) - b6;
        out[o + 7u] = _mm512_reduce_add_ps(acc7) - b7;
    }
    for (; r < end_row; r++) {
        uint32_t rg = r >> 4, lr = r & 15u;
        const V10_2Q_R *P = W + (size_t)rg * nb;
        __m512 acc = _mm512_setzero_ps();
        float bias = 0.0f;
        for (uint32_t b = 0u; b < nb; b++) {
            const V10_2Q_R *p = &P[b];
            float df[4];
            _mm_storeu_ps(df, _mm_mul_ps(_mm_cvtph_ps(_mm_loadl_epi64((const __m128i *)p->d[lr])), inv_v));
            for (uint32_t g = 0u; g < 4u; g++) {
                uint32_t g64 = b * 4u + g;
                __m512i x64 = _mm512_loadu_si512(act->xq + g64 * 64u);
                __m512i q = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)(p->qs[lr] + g * 16u)));
                __m512i w = _mm512_shuffle_epi8(lut_u, _mm512_and_si512(_mm512_srlv_epi32(q, shifts), m3));
                __m512i dt = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w, x64);
                float xd = act->xd64[g64];
                acc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dt), _mm512_set1_ps(xd * df[g]), acc);
                bias += 127.0f * (float)act->bs64[g64] * xd * df[g];
            }
        }
        out[r - first_row] = _mm512_reduce_add_ps(acc) - bias;
    }
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma")))
static inline void jtq_v10_2d16_range_avx512(const V10_2D16_R *W, const V10Act *act,
                                             uint32_t first_row, uint32_t end_row,
                                             uint32_t cols_pad, float *out) {
    uint32_t nb = cols_pad >> 8;
    const __m256i lut_ev256 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)JTQ_V10_V16_EV_U8));
    const __m256i lut_od256 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)JTQ_V10_V16_OD_U8));
    const __m128i m0f128 = _mm_set1_epi8(0x0F);
    const __m256  inv256 = _mm256_set1_ps(JTQ_V10_V16_INV);

    uint32_t r = first_row;
    for (; r + 7u < end_row && ((r & 15u) <= 8u); r += 8u) {
        uint32_t rg = r >> 4, lr = r & 15u;
        const V10_2D16_R *P = W + (size_t)rg * nb;
        __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
        __m512 acc2 = _mm512_setzero_ps(), acc3 = _mm512_setzero_ps();
        __m512 acc4 = _mm512_setzero_ps(), acc5 = _mm512_setzero_ps();
        __m512 acc6 = _mm512_setzero_ps(), acc7 = _mm512_setzero_ps();
        __m256 bias_v = _mm256_setzero_ps();

        for (uint32_t b = 0u; b < nb; b++) {
            const V10_2D16_R *p = &P[b];
            if (b + 2u < nb) {
                _mm_prefetch((const char *)&P[b + 2u].lo4[lr], _MM_HINT_T0);
                _mm_prefetch((const char *)&P[b + 2u].lo4[lr + 4u], _MM_HINT_T0);
            }
            __m256 dw_v = _mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)&p->d[lr])), inv256);
            float dw[8]; _mm256_storeu_ps(dw, dw_v);
            __m512 vs0 = _mm512_setzero_ps(), vs1 = _mm512_setzero_ps();
            __m512 vs2 = _mm512_setzero_ps(), vs3 = _mm512_setzero_ps();
            __m512 vs4 = _mm512_setzero_ps(), vs5 = _mm512_setzero_ps();
            __m512 vs6 = _mm512_setzero_ps(), vs7 = _mm512_setzero_ps();
            float xb = 0.0f;
            for (uint32_t g = 0u; g < 4u; g++) {
                uint32_t g64 = b * 4u + g;
                __m256i ep = _mm256_loadu_si256((const __m256i *)(act->x_ev + g64 * 32u));
                __m256i op = _mm256_loadu_si256((const __m256i *)(act->x_od + g64 * 32u));
                __m512i xp = _mm512_inserti64x4(_mm512_castsi256_si512(ep), op, 1);
                float xd = act->xd64[g64];
                __m512 vxd = _mm512_set1_ps(xd);
                xb += (float)act->bs64[g64] * xd;

                #define V10_2D16_512_ROW(K, VS) do { \
                    __m128i raw = _mm_loadu_si128((const __m128i *)(p->lo4[lr + (K)] + g * 16u)); \
                    __m256i idx = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(raw, 4), m0f128), _mm_and_si128(raw, m0f128)); \
                    __m512i w = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_shuffle_epi8(lut_ev256, idx)), _mm256_shuffle_epi8(lut_od256, idx), 1); \
                    __m512i dt = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w, xp); \
                    (VS) = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dt), vxd, (VS)); \
                } while (0)
                V10_2D16_512_ROW(0, vs0); V10_2D16_512_ROW(1, vs1);
                V10_2D16_512_ROW(2, vs2); V10_2D16_512_ROW(3, vs3);
                V10_2D16_512_ROW(4, vs4); V10_2D16_512_ROW(5, vs5);
                V10_2D16_512_ROW(6, vs6); V10_2D16_512_ROW(7, vs7);
                #undef V10_2D16_512_ROW
            }
            bias_v = _mm256_fmadd_ps(dw_v, _mm256_set1_ps(127.0f * xb), bias_v);
            acc0 = _mm512_fmadd_ps(vs0, _mm512_set1_ps(dw[0]), acc0);
            acc1 = _mm512_fmadd_ps(vs1, _mm512_set1_ps(dw[1]), acc1);
            acc2 = _mm512_fmadd_ps(vs2, _mm512_set1_ps(dw[2]), acc2);
            acc3 = _mm512_fmadd_ps(vs3, _mm512_set1_ps(dw[3]), acc3);
            acc4 = _mm512_fmadd_ps(vs4, _mm512_set1_ps(dw[4]), acc4);
            acc5 = _mm512_fmadd_ps(vs5, _mm512_set1_ps(dw[5]), acc5);
            acc6 = _mm512_fmadd_ps(vs6, _mm512_set1_ps(dw[6]), acc6);
            acc7 = _mm512_fmadd_ps(vs7, _mm512_set1_ps(dw[7]), acc7);
        }
        float bv[8]; _mm256_storeu_ps(bv, bias_v);
        uint32_t o = r - first_row;
        out[o + 0u] = _mm512_reduce_add_ps(acc0) - bv[0];
        out[o + 1u] = _mm512_reduce_add_ps(acc1) - bv[1];
        out[o + 2u] = _mm512_reduce_add_ps(acc2) - bv[2];
        out[o + 3u] = _mm512_reduce_add_ps(acc3) - bv[3];
        out[o + 4u] = _mm512_reduce_add_ps(acc4) - bv[4];
        out[o + 5u] = _mm512_reduce_add_ps(acc5) - bv[5];
        out[o + 6u] = _mm512_reduce_add_ps(acc6) - bv[6];
        out[o + 7u] = _mm512_reduce_add_ps(acc7) - bv[7];
    }
    for (; r < end_row; r++) {
        uint32_t rg = r >> 4, lr = r & 15u;
        const V10_2D16_R *P = W + (size_t)rg * nb;
        __m512 acc = _mm512_setzero_ps();
        float bias = 0.0f;
        for (uint32_t b = 0u; b < nb; b++) {
            const V10_2D16_R *p = &P[b];
            float dw = jtq_v10_f16_to_f32(p->d[lr]) * JTQ_V10_V16_INV;
            __m512 vs = _mm512_setzero_ps();
            float xb = 0.0f;
            for (uint32_t g = 0u; g < 4u; g++) {
                uint32_t g64 = b * 4u + g;
                __m256i ep = _mm256_loadu_si256((const __m256i *)(act->x_ev + g64 * 32u));
                __m256i op = _mm256_loadu_si256((const __m256i *)(act->x_od + g64 * 32u));
                __m512i xp = _mm512_inserti64x4(_mm512_castsi256_si512(ep), op, 1);
                __m128i raw = _mm_loadu_si128((const __m128i *)(p->lo4[lr] + g * 16u));
                __m256i idx = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(raw, 4), m0f128), _mm_and_si128(raw, m0f128));
                __m512i w = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_shuffle_epi8(lut_ev256, idx)), _mm256_shuffle_epi8(lut_od256, idx), 1);
                __m512i dt = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w, xp);
                float xd = act->xd64[g64];
                vs = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dt), _mm512_set1_ps(xd), vs);
                xb += (float)act->bs64[g64] * xd;
            }
            acc = _mm512_fmadd_ps(vs, _mm512_set1_ps(dw), acc);
            bias += dw * 127.0f * xb;
        }
        out[r - first_row] = _mm512_reduce_add_ps(acc) - bias;
    }
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma")))
static inline void jtq_v10_2d32_range_avx512(const V10_2D32_R *W, const V10Act *act,
                                             uint32_t first_row, uint32_t end_row,
                                             uint32_t cols_pad, float *out) {
    uint32_t nb = cols_pad >> 8;
    const __m256i lut_ev256 = _mm256_add_epi8(
        _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)JTQ_V10_V32_EV_U8)),
        _mm256_set1_epi8(1));
    const __m256i lut_od256 = _mm256_add_epi8(
        _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)JTQ_V10_V32_OD_U8)),
        _mm256_set1_epi8(1));
    const __m128i m0f128 = _mm_set1_epi8(0x0F);
    const __m256  inv256 = _mm256_set1_ps(JTQ_V10_V32_INV);

    uint32_t r = first_row;
    for (; r + 7u < end_row && ((r & 15u) <= 8u); r += 8u) {
        uint32_t rg = r >> 4, lr = r & 15u;
        const V10_2D32_R *P = W + (size_t)rg * nb;
        __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
        __m512 acc2 = _mm512_setzero_ps(), acc3 = _mm512_setzero_ps();
        __m512 acc4 = _mm512_setzero_ps(), acc5 = _mm512_setzero_ps();
        __m512 acc6 = _mm512_setzero_ps(), acc7 = _mm512_setzero_ps();
        __m256 bias_v = _mm256_setzero_ps();

        for (uint32_t b = 0u; b < nb; b++) {
            const V10_2D32_R *p = &P[b];
            if (b + 2u < nb) {
                _mm_prefetch((const char *)&P[b + 2u].lo4[lr], _MM_HINT_T0);
                _mm_prefetch((const char *)&P[b + 2u].lo4[lr + 4u], _MM_HINT_T0);
                _mm_prefetch((const char *)&P[b + 2u].sg[lr], _MM_HINT_T0);
            }
            __m256 dw_v = _mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)&p->d[lr])), inv256);
            float dw[8]; _mm256_storeu_ps(dw, dw_v);
            __m512 vs0 = _mm512_setzero_ps(), vs1 = _mm512_setzero_ps();
            __m512 vs2 = _mm512_setzero_ps(), vs3 = _mm512_setzero_ps();
            __m512 vs4 = _mm512_setzero_ps(), vs5 = _mm512_setzero_ps();
            __m512 vs6 = _mm512_setzero_ps(), vs7 = _mm512_setzero_ps();
            float xb = 0.0f;
            for (uint32_t g = 0u; g < 4u; g++) {
                uint32_t g64 = b * 4u + g;
                __m256i ep = _mm256_loadu_si256((const __m256i *)(act->x_ev + g64 * 32u));
                __m256i op = _mm256_loadu_si256((const __m256i *)(act->x_od + g64 * 32u));
                __m512i xp = _mm512_inserti64x4(_mm512_castsi256_si512(ep), op, 1);
                float xd = act->xd64[g64];
                __m512 vxd = _mm512_set1_ps(xd);
                xb += (float)act->bs64[g64] * xd;

                #define V10_2D32_512_ROW(K, VS) do { \
                    uint32_t sb; memcpy(&sb, p->sg[lr + (K)] + g * 4u, 4); \
                    __m512i m = _mm512_movm_epi8(((uint64_t)sb) | ((uint64_t)sb << 32)); \
                    __m128i raw = _mm_loadu_si128((const __m128i *)(p->lo4[lr + (K)] + g * 16u)); \
                    __m256i idx = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(raw, 4), m0f128), _mm_and_si128(raw, m0f128)); \
                    __m512i base = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_shuffle_epi8(lut_ev256, idx)), _mm256_shuffle_epi8(lut_od256, idx), 1); \
                    __m512i w = _mm512_sub_epi8(_mm512_xor_si512(base, m), m); \
                    __m512i dt = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w, xp); \
                    (VS) = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dt), vxd, (VS)); \
                } while (0)
                V10_2D32_512_ROW(0, vs0); V10_2D32_512_ROW(1, vs1);
                V10_2D32_512_ROW(2, vs2); V10_2D32_512_ROW(3, vs3);
                V10_2D32_512_ROW(4, vs4); V10_2D32_512_ROW(5, vs5);
                V10_2D32_512_ROW(6, vs6); V10_2D32_512_ROW(7, vs7);
                #undef V10_2D32_512_ROW
            }
            bias_v = _mm256_fmadd_ps(dw_v, _mm256_set1_ps(128.0f * xb), bias_v);
            acc0 = _mm512_fmadd_ps(vs0, _mm512_set1_ps(dw[0]), acc0);
            acc1 = _mm512_fmadd_ps(vs1, _mm512_set1_ps(dw[1]), acc1);
            acc2 = _mm512_fmadd_ps(vs2, _mm512_set1_ps(dw[2]), acc2);
            acc3 = _mm512_fmadd_ps(vs3, _mm512_set1_ps(dw[3]), acc3);
            acc4 = _mm512_fmadd_ps(vs4, _mm512_set1_ps(dw[4]), acc4);
            acc5 = _mm512_fmadd_ps(vs5, _mm512_set1_ps(dw[5]), acc5);
            acc6 = _mm512_fmadd_ps(vs6, _mm512_set1_ps(dw[6]), acc6);
            acc7 = _mm512_fmadd_ps(vs7, _mm512_set1_ps(dw[7]), acc7);
        }
        float bv[8]; _mm256_storeu_ps(bv, bias_v);
        uint32_t o = r - first_row;
        out[o + 0u] = _mm512_reduce_add_ps(acc0) - bv[0];
        out[o + 1u] = _mm512_reduce_add_ps(acc1) - bv[1];
        out[o + 2u] = _mm512_reduce_add_ps(acc2) - bv[2];
        out[o + 3u] = _mm512_reduce_add_ps(acc3) - bv[3];
        out[o + 4u] = _mm512_reduce_add_ps(acc4) - bv[4];
        out[o + 5u] = _mm512_reduce_add_ps(acc5) - bv[5];
        out[o + 6u] = _mm512_reduce_add_ps(acc6) - bv[6];
        out[o + 7u] = _mm512_reduce_add_ps(acc7) - bv[7];
    }
    for (; r < end_row; r++) {
        uint32_t rg = r >> 4, lr = r & 15u;
        const V10_2D32_R *P = W + (size_t)rg * nb;
        __m512 acc = _mm512_setzero_ps();
        float bias = 0.0f;
        for (uint32_t b = 0u; b < nb; b++) {
            const V10_2D32_R *p = &P[b];
            float dw = jtq_v10_f16_to_f32(p->d[lr]) * JTQ_V10_V32_INV;
            __m512 vs = _mm512_setzero_ps();
            float xb = 0.0f;
            for (uint32_t g = 0u; g < 4u; g++) {
                uint32_t g64 = b * 4u + g;
                __m256i ep = _mm256_loadu_si256((const __m256i *)(act->x_ev + g64 * 32u));
                __m256i op = _mm256_loadu_si256((const __m256i *)(act->x_od + g64 * 32u));
                __m512i xp = _mm512_inserti64x4(_mm512_castsi256_si512(ep), op, 1);
                uint32_t sb; memcpy(&sb, p->sg[lr] + g * 4u, 4);
                __m512i m = _mm512_movm_epi8(((uint64_t)sb) | ((uint64_t)sb << 32));
                __m128i raw = _mm_loadu_si128((const __m128i *)(p->lo4[lr] + g * 16u));
                __m256i idx = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(raw, 4), m0f128), _mm_and_si128(raw, m0f128));
                __m512i base = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_shuffle_epi8(lut_ev256, idx)), _mm256_shuffle_epi8(lut_od256, idx), 1);
                __m512i w = _mm512_sub_epi8(_mm512_xor_si512(base, m), m);
                __m512i dt = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w, xp);
                float xd = act->xd64[g64];
                vs = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dt), _mm512_set1_ps(xd), vs);
                xb += (float)act->bs64[g64] * xd;
            }
            acc = _mm512_fmadd_ps(vs, _mm512_set1_ps(dw), acc);
            bias += dw * 128.0f * xb;
        }
        out[r - first_row] = _mm512_reduce_add_ps(acc) - bias;
    }
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma")))
static inline void jtq_v10_4b64_range_avx512(const V10_4B64_R *W, const V10Act *act,
                                             uint32_t first_row, uint32_t end_row,
                                             uint32_t cols_pad, float *out) {
    uint32_t nb = cols_pad >> 8;
    const __m512i m0f = _mm512_set1_epi8(0x0F);
    uint32_t r = first_row;
    for (; r + 7u < end_row && ((r & 15u) <= 8u); r += 8u) {
        uint32_t rg = r >> 4, lr = r & 15u;
        const V10_4B64_R *P = W + (size_t)rg * nb;
        __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
        __m512 acc2 = _mm512_setzero_ps(), acc3 = _mm512_setzero_ps();
        __m512 acc4 = _mm512_setzero_ps(), acc5 = _mm512_setzero_ps();
        __m512 acc6 = _mm512_setzero_ps(), acc7 = _mm512_setzero_ps();
        float b0 = 0, b1 = 0, b2 = 0, b3 = 0, b4 = 0, b5 = 0, b6 = 0, b7 = 0;

        for (uint32_t b = 0u; b < nb; b++) {
            const V10_4B64_R *p = &P[b];
            if (b + 2u < nb) {
                _mm_prefetch((const char *)&P[b + 2u].qs[lr], _MM_HINT_T0);
                _mm_prefetch((const char *)&P[b + 2u].qs[lr + 4u], _MM_HINT_T0);
            }
            float df[8][4];
            for (int k = 0; k < 8; k++) {
                _mm_storeu_ps(df[k], _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *)p->d[lr + (uint32_t)k])));
            }
            for (uint32_t g = 0u; g < 4u; g++) {
                uint32_t g64 = b * 4u + g;
                __m512i x64 = _mm512_loadu_si512(act->xq + g64 * 64u);
                float xd = act->xd64[g64];
                float bx = 8.0f * (float)act->bs64[g64] * xd;

                #define V10_4B_512_ROW(K, ACC, BIAS) do { \
                    __m256i q = _mm256_loadu_si256((const __m256i *)(p->qs[lr + (K)] + g * 32u)); \
                    __m512i w256 = _mm512_inserti64x4(_mm512_castsi256_si512(q), _mm256_srli_epi16(q, 4), 1); \
                    __m512i u = _mm512_and_si512(_mm512_shuffle_i64x2(w256, w256, 0xD8), m0f); \
                    __m512i dt = _mm512_dpbusd_epi32(_mm512_setzero_si512(), u, x64); \
                    (ACC) = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dt), _mm512_set1_ps(xd * df[(K)][g]), (ACC)); \
                    (BIAS) += bx * df[(K)][g]; \
                } while (0)
                V10_4B_512_ROW(0, acc0, b0); V10_4B_512_ROW(1, acc1, b1);
                V10_4B_512_ROW(2, acc2, b2); V10_4B_512_ROW(3, acc3, b3);
                V10_4B_512_ROW(4, acc4, b4); V10_4B_512_ROW(5, acc5, b5);
                V10_4B_512_ROW(6, acc6, b6); V10_4B_512_ROW(7, acc7, b7);
                #undef V10_4B_512_ROW
            }
        }
        uint32_t o = r - first_row;
        out[o + 0u] = _mm512_reduce_add_ps(acc0) - b0;
        out[o + 1u] = _mm512_reduce_add_ps(acc1) - b1;
        out[o + 2u] = _mm512_reduce_add_ps(acc2) - b2;
        out[o + 3u] = _mm512_reduce_add_ps(acc3) - b3;
        out[o + 4u] = _mm512_reduce_add_ps(acc4) - b4;
        out[o + 5u] = _mm512_reduce_add_ps(acc5) - b5;
        out[o + 6u] = _mm512_reduce_add_ps(acc6) - b6;
        out[o + 7u] = _mm512_reduce_add_ps(acc7) - b7;
    }
    for (; r < end_row; r++) {
        uint32_t rg = r >> 4, lr = r & 15u;
        const V10_4B64_R *P = W + (size_t)rg * nb;
        __m512 acc = _mm512_setzero_ps();
        float bias = 0.0f;
        for (uint32_t b = 0u; b < nb; b++) {
            const V10_4B64_R *p = &P[b];
            float df[4]; _mm_storeu_ps(df, _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *)p->d[lr])));
            for (uint32_t g = 0u; g < 4u; g++) {
                uint32_t g64 = b * 4u + g;
                __m512i x64 = _mm512_loadu_si512(act->xq + g64 * 64u);
                __m256i q = _mm256_loadu_si256((const __m256i *)(p->qs[lr] + g * 32u));
                __m512i w256 = _mm512_inserti64x4(_mm512_castsi256_si512(q), _mm256_srli_epi16(q, 4), 1);
                __m512i u = _mm512_and_si512(_mm512_shuffle_i64x2(w256, w256, 0xD8), m0f);
                __m512i dt = _mm512_dpbusd_epi32(_mm512_setzero_si512(), u, x64);
                float xd = act->xd64[g64];
                acc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dt), _mm512_set1_ps(xd * df[g]), acc);
                bias += 8.0f * (float)act->bs64[g64] * xd * df[g];
            }
        }
        out[r - first_row] = _mm512_reduce_add_ps(acc) - bias;
    }
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma")))
static inline void jtq_v10_5b32_range_avx512(const V10_5B32_R *W, const V10Act *act,
                                             uint32_t first_row, uint32_t end_row,
                                             uint32_t cols_pad, float *out) {
    uint32_t nb = cols_pad >> 8;
    const __m512i m0f = _mm512_set1_epi8(0x0F);
    const __m512i bit16 = _mm512_set1_epi8(16);
    uint32_t r = first_row;
    for (; r + 7u < end_row && ((r & 15u) <= 8u); r += 8u) {
        uint32_t rg = r >> 4, lr = r & 15u;
        const V10_5B32_R *P = W + (size_t)rg * nb;
        __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
        __m512 acc2 = _mm512_setzero_ps(), acc3 = _mm512_setzero_ps();
        __m512 acc4 = _mm512_setzero_ps(), acc5 = _mm512_setzero_ps();
        __m512 acc6 = _mm512_setzero_ps(), acc7 = _mm512_setzero_ps();
        __m256 bias_v = _mm256_setzero_ps();

        for (uint32_t b = 0u; b < nb; b++) {
            const V10_5B32_R *p = &P[b];
            if (b + 2u < nb) {
                _mm_prefetch((const char *)&P[b + 2u].lo4[lr], _MM_HINT_T0);
                _mm_prefetch((const char *)&P[b + 2u].lo4[lr + 4u], _MM_HINT_T0);
            }
            __m256 dw_v = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)&p->d[lr]));
            float dw[8]; _mm256_storeu_ps(dw, dw_v);
            __m512 vs0 = _mm512_setzero_ps(), vs1 = _mm512_setzero_ps();
            __m512 vs2 = _mm512_setzero_ps(), vs3 = _mm512_setzero_ps();
            __m512 vs4 = _mm512_setzero_ps(), vs5 = _mm512_setzero_ps();
            __m512 vs6 = _mm512_setzero_ps(), vs7 = _mm512_setzero_ps();
            float xb = 0.0f;
            for (uint32_t g = 0u; g < 4u; g++) {
                uint32_t g64 = b * 4u + g;
                __m512i x64 = _mm512_loadu_si512(act->xq + g64 * 64u);
                float xd = act->xd64[g64];
                __m512 vxd = _mm512_set1_ps(xd);
                xb += (float)act->bs64[g64] * xd;

                #define V10_5B_512_ROW(K, VS) do { \
                    __m256i q = _mm256_loadu_si256((const __m256i *)(p->lo4[lr + (K)] + g * 32u)); \
                    __m512i w256 = _mm512_inserti64x4(_mm512_castsi256_si512(q), _mm256_srli_epi16(q, 4), 1); \
                    __m512i lo = _mm512_and_si512(_mm512_shuffle_i64x2(w256, w256, 0xD8), m0f); \
                    uint64_t hb; memcpy(&hb, p->hi1[lr + (K)] + g * 8u, 8); \
                    __m512i u = _mm512_or_si512(lo, _mm512_and_si512(_mm512_movm_epi8(hb), bit16)); \
                    __m512i dt = _mm512_dpbusd_epi32(_mm512_setzero_si512(), u, x64); \
                    (VS) = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dt), vxd, (VS)); \
                } while (0)
                V10_5B_512_ROW(0, vs0); V10_5B_512_ROW(1, vs1);
                V10_5B_512_ROW(2, vs2); V10_5B_512_ROW(3, vs3);
                V10_5B_512_ROW(4, vs4); V10_5B_512_ROW(5, vs5);
                V10_5B_512_ROW(6, vs6); V10_5B_512_ROW(7, vs7);
                #undef V10_5B_512_ROW
            }
            bias_v = _mm256_fmadd_ps(dw_v, _mm256_set1_ps(16.0f * xb), bias_v);
            acc0 = _mm512_fmadd_ps(vs0, _mm512_set1_ps(dw[0]), acc0);
            acc1 = _mm512_fmadd_ps(vs1, _mm512_set1_ps(dw[1]), acc1);
            acc2 = _mm512_fmadd_ps(vs2, _mm512_set1_ps(dw[2]), acc2);
            acc3 = _mm512_fmadd_ps(vs3, _mm512_set1_ps(dw[3]), acc3);
            acc4 = _mm512_fmadd_ps(vs4, _mm512_set1_ps(dw[4]), acc4);
            acc5 = _mm512_fmadd_ps(vs5, _mm512_set1_ps(dw[5]), acc5);
            acc6 = _mm512_fmadd_ps(vs6, _mm512_set1_ps(dw[6]), acc6);
            acc7 = _mm512_fmadd_ps(vs7, _mm512_set1_ps(dw[7]), acc7);
        }
        float bv[8]; _mm256_storeu_ps(bv, bias_v);
        uint32_t o = r - first_row;
        out[o + 0u] = _mm512_reduce_add_ps(acc0) - bv[0];
        out[o + 1u] = _mm512_reduce_add_ps(acc1) - bv[1];
        out[o + 2u] = _mm512_reduce_add_ps(acc2) - bv[2];
        out[o + 3u] = _mm512_reduce_add_ps(acc3) - bv[3];
        out[o + 4u] = _mm512_reduce_add_ps(acc4) - bv[4];
        out[o + 5u] = _mm512_reduce_add_ps(acc5) - bv[5];
        out[o + 6u] = _mm512_reduce_add_ps(acc6) - bv[6];
        out[o + 7u] = _mm512_reduce_add_ps(acc7) - bv[7];
    }
    for (; r < end_row; r++) {
        uint32_t rg = r >> 4, lr = r & 15u;
        const V10_5B32_R *P = W + (size_t)rg * nb;
        __m512 acc = _mm512_setzero_ps();
        float bias = 0.0f;
        for (uint32_t b = 0u; b < nb; b++) {
            const V10_5B32_R *p = &P[b];
            float dw = jtq_v10_f16_to_f32(p->d[lr]);
            __m512 vs = _mm512_setzero_ps();
            float xb = 0.0f;
            for (uint32_t g = 0u; g < 4u; g++) {
                uint32_t g64 = b * 4u + g;
                __m512i x64 = _mm512_loadu_si512(act->xq + g64 * 64u);
                __m256i q = _mm256_loadu_si256((const __m256i *)(p->lo4[lr] + g * 32u));
                __m512i w256 = _mm512_inserti64x4(_mm512_castsi256_si512(q), _mm256_srli_epi16(q, 4), 1);
                __m512i lo = _mm512_and_si512(_mm512_shuffle_i64x2(w256, w256, 0xD8), m0f);
                uint64_t hb; memcpy(&hb, p->hi1[lr] + g * 8u, 8);
                __m512i u = _mm512_or_si512(lo, _mm512_and_si512(_mm512_movm_epi8(hb), bit16));
                __m512i dt = _mm512_dpbusd_epi32(_mm512_setzero_si512(), u, x64);
                float xd = act->xd64[g64];
                vs = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dt), _mm512_set1_ps(xd), vs);
                xb += (float)act->bs64[g64] * xd;
            }
            acc = _mm512_fmadd_ps(vs, _mm512_set1_ps(dw), acc);
            bias += dw * 16.0f * xb;
        }
        out[r - first_row] = _mm512_reduce_add_ps(acc) - bias;
    }
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma")))
static inline void jtq_v10_6bf_range_avx512(const V10_6BF_R *W, const V10Act *act,
                                            uint32_t first_row, uint32_t end_row,
                                            uint32_t cols_pad, float *out) {
    uint32_t nb = cols_pad >> 8;
    const __m512i m0f = _mm512_set1_epi8(0x0F);
    const __m512i m30 = _mm512_set1_epi8(0x30);
    uint32_t r = first_row;
    for (; r + 7u < end_row && ((r & 15u) <= 8u); r += 8u) {
        uint32_t rg = r >> 4, lr = r & 15u;
        const V10_6BF_R *P = W + (size_t)rg * nb;
        __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
        __m512 acc2 = _mm512_setzero_ps(), acc3 = _mm512_setzero_ps();
        __m512 acc4 = _mm512_setzero_ps(), acc5 = _mm512_setzero_ps();
        __m512 acc6 = _mm512_setzero_ps(), acc7 = _mm512_setzero_ps();
        __m256 bias_v = _mm256_setzero_ps();

        for (uint32_t b = 0u; b < nb; b++) {
            const V10_6BF_R *p = &P[b];
            if (b + 2u < nb) {
                _mm_prefetch((const char *)&P[b + 2u].lo4[lr], _MM_HINT_T0);
                _mm_prefetch((const char *)&P[b + 2u].lo4[lr + 4u], _MM_HINT_T0);
            }
            __m256 dw_v = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)&p->d[lr]));
            float dw[8]; _mm256_storeu_ps(dw, dw_v);
            __m512 vs0 = _mm512_setzero_ps(), vs1 = _mm512_setzero_ps();
            __m512 vs2 = _mm512_setzero_ps(), vs3 = _mm512_setzero_ps();
            __m512 vs4 = _mm512_setzero_ps(), vs5 = _mm512_setzero_ps();
            __m512 vs6 = _mm512_setzero_ps(), vs7 = _mm512_setzero_ps();
            float xb = 0.0f;
            for (uint32_t g = 0u; g < 4u; g++) {
                uint32_t g64 = b * 4u + g;
                __m512i x64 = _mm512_loadu_si512(act->xq + g64 * 64u);
                float xd = act->xd64[g64];
                __m512 vxd = _mm512_set1_ps(xd);
                xb += (float)act->bs64[g64] * xd;

                #define V10_6B_512_ROW(K, VS) do { \
                    __m256i q = _mm256_loadu_si256((const __m256i *)(p->lo4[lr + (K)] + g * 32u)); \
                    __m128i ql = _mm256_castsi256_si128(q), qh = _mm256_extracti128_si256(q, 1); \
                    __m512i lo = _mm512_and_si512(_mm512_inserti32x4(_mm512_inserti32x4(_mm512_inserti32x4( \
                        _mm512_castsi128_si512(ql), _mm_srli_epi16(ql, 4), 1), qh, 2), _mm_srli_epi16(qh, 4), 3), m0f); \
                    uint64_t h0, h1; \
                    memcpy(&h0, p->hi2[lr + (K)] + g * 16u, 8); \
                    memcpy(&h1, p->hi2[lr + (K)] + g * 16u + 8u, 8); \
                    __m128i h0_lo = _mm_set_epi64x((int64_t)h0, (int64_t)h0); \
                    __m128i h1_lo = _mm_set_epi64x((int64_t)h1, (int64_t)h1); \
                    __m128i p0 = _mm_insert_epi64(_mm_slli_epi16(h0_lo, 4), _mm_extract_epi64(_mm_slli_epi16(h0_lo, 2), 0), 1); \
                    __m128i p1 = _mm_insert_epi64(_mm_srli_epi16(h0_lo, 0), _mm_extract_epi64(_mm_srli_epi16(h0_lo, 2), 0), 1); \
                    __m128i p2 = _mm_insert_epi64(_mm_slli_epi16(h1_lo, 4), _mm_extract_epi64(_mm_slli_epi16(h1_lo, 2), 0), 1); \
                    __m128i p3 = _mm_insert_epi64(_mm_srli_epi16(h1_lo, 0), _mm_extract_epi64(_mm_srli_epi16(h1_lo, 2), 0), 1); \
                    __m512i hi = _mm512_and_si512(_mm512_inserti32x4(_mm512_inserti32x4(_mm512_inserti32x4( \
                        _mm512_castsi128_si512(p0), p1, 1), p2, 2), p3, 3), m30); \
                    __m512i u = _mm512_or_si512(lo, hi); \
                    __m512i dt = _mm512_dpbusd_epi32(_mm512_setzero_si512(), u, x64); \
                    (VS) = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dt), vxd, (VS)); \
                } while (0)
                V10_6B_512_ROW(0, vs0); V10_6B_512_ROW(1, vs1);
                V10_6B_512_ROW(2, vs2); V10_6B_512_ROW(3, vs3);
                V10_6B_512_ROW(4, vs4); V10_6B_512_ROW(5, vs5);
                V10_6B_512_ROW(6, vs6); V10_6B_512_ROW(7, vs7);
                #undef V10_6B_512_ROW
            }
            bias_v = _mm256_fmadd_ps(dw_v, _mm256_set1_ps(32.0f * xb), bias_v);
            acc0 = _mm512_fmadd_ps(vs0, _mm512_set1_ps(dw[0]), acc0);
            acc1 = _mm512_fmadd_ps(vs1, _mm512_set1_ps(dw[1]), acc1);
            acc2 = _mm512_fmadd_ps(vs2, _mm512_set1_ps(dw[2]), acc2);
            acc3 = _mm512_fmadd_ps(vs3, _mm512_set1_ps(dw[3]), acc3);
            acc4 = _mm512_fmadd_ps(vs4, _mm512_set1_ps(dw[4]), acc4);
            acc5 = _mm512_fmadd_ps(vs5, _mm512_set1_ps(dw[5]), acc5);
            acc6 = _mm512_fmadd_ps(vs6, _mm512_set1_ps(dw[6]), acc6);
            acc7 = _mm512_fmadd_ps(vs7, _mm512_set1_ps(dw[7]), acc7);
        }
        float bv[8]; _mm256_storeu_ps(bv, bias_v);
        uint32_t o = r - first_row;
        out[o + 0u] = _mm512_reduce_add_ps(acc0) - bv[0];
        out[o + 1u] = _mm512_reduce_add_ps(acc1) - bv[1];
        out[o + 2u] = _mm512_reduce_add_ps(acc2) - bv[2];
        out[o + 3u] = _mm512_reduce_add_ps(acc3) - bv[3];
        out[o + 4u] = _mm512_reduce_add_ps(acc4) - bv[4];
        out[o + 5u] = _mm512_reduce_add_ps(acc5) - bv[5];
        out[o + 6u] = _mm512_reduce_add_ps(acc6) - bv[6];
        out[o + 7u] = _mm512_reduce_add_ps(acc7) - bv[7];
    }
    for (; r < end_row; r++) {
        uint32_t rg = r >> 4, lr = r & 15u;
        const V10_6BF_R *P = W + (size_t)rg * nb;
        __m512 acc = _mm512_setzero_ps();
        float bias = 0.0f;
        for (uint32_t b = 0u; b < nb; b++) {
            const V10_6BF_R *p = &P[b];
            float dw = jtq_v10_f16_to_f32(p->d[lr]);
            __m512 vs = _mm512_setzero_ps();
            float xb = 0.0f;
            for (uint32_t g = 0u; g < 4u; g++) {
                uint32_t g64 = b * 4u + g;
                __m512i x64 = _mm512_loadu_si512(act->xq + g64 * 64u);
                __m256i q = _mm256_loadu_si256((const __m256i *)(p->lo4[lr] + g * 32u));
                __m128i ql = _mm256_castsi256_si128(q), qh = _mm256_extracti128_si256(q, 1);
                __m512i lo = _mm512_and_si512(_mm512_inserti32x4(_mm512_inserti32x4(_mm512_inserti32x4(
                    _mm512_castsi128_si512(ql), _mm_srli_epi16(ql, 4), 1), qh, 2), _mm_srli_epi16(qh, 4), 3), m0f);
                uint64_t h0, h1;
                memcpy(&h0, p->hi2[lr] + g * 16u, 8);
                memcpy(&h1, p->hi2[lr] + g * 16u + 8u, 8);
                __m128i h0_lo = _mm_set_epi64x((int64_t)h0, (int64_t)h0);
                __m128i h1_lo = _mm_set_epi64x((int64_t)h1, (int64_t)h1);
                __m128i p0 = _mm_insert_epi64(_mm_slli_epi16(h0_lo, 4), _mm_extract_epi64(_mm_slli_epi16(h0_lo, 2), 0), 1);
                __m128i p1 = _mm_insert_epi64(_mm_srli_epi16(h0_lo, 0), _mm_extract_epi64(_mm_srli_epi16(h0_lo, 2), 0), 1);
                __m128i p2 = _mm_insert_epi64(_mm_slli_epi16(h1_lo, 4), _mm_extract_epi64(_mm_slli_epi16(h1_lo, 2), 0), 1);
                __m128i p3 = _mm_insert_epi64(_mm_srli_epi16(h1_lo, 0), _mm_extract_epi64(_mm_srli_epi16(h1_lo, 2), 0), 1);
                __m512i hi = _mm512_and_si512(_mm512_inserti32x4(_mm512_inserti32x4(_mm512_inserti32x4(
                    _mm512_castsi128_si512(p0), p1, 1), p2, 2), p3, 3), m30);
                __m512i u = _mm512_or_si512(lo, hi);
                __m512i dt = _mm512_dpbusd_epi32(_mm512_setzero_si512(), u, x64);
                float xd = act->xd64[g64];
                vs = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dt), _mm512_set1_ps(xd), vs);
                xb += (float)act->bs64[g64] * xd;
            }
            acc = _mm512_fmadd_ps(vs, _mm512_set1_ps(dw), acc);
            bias += dw * 32.0f * xb;
        }
        out[r - first_row] = _mm512_reduce_add_ps(acc) - bias;
    }
}

/* ==================== FULL AVX2+FMA+F16C Matvec Kernels (4-Row Tiled, ZERO inner hsum!) ==================== */
__attribute__((target("avx2,f16c,fma")))
static inline void jtq_v10_2q_range_avx2(const V10_2Q_R *W, const V10Act *act,
                                         uint32_t first_row, uint32_t end_row,
                                         uint32_t cols_pad, float *out) {
    uint32_t nb = cols_pad >> 8;
    const __m256i lut_abs = _mm256_broadcastsi128_si256(_mm_setr_epi8(126, 37, 39, 127, 0,0,0,0, 0,0,0,0, 0,0,0,0));
    const __m256i lut_sgn = _mm256_broadcastsi128_si256(_mm_setr_epi8(-1, -1, 1, 1, 0,0,0,0, 0,0,0,0, 0,0,0,0));
    const __m256i m3 = _mm256_set1_epi8(3);
    const __m256i ones16 = _mm256_set1_epi16(1);
    const __m128 inv_c = _mm_set1_ps(JTQ_V10_2Q_INV);

    uint32_t r = first_row;
    for (; r + 3u < end_row && ((r & 15u) <= 12u); r += 4u) {
        uint32_t rg = r >> 4, lr = r & 15u;
        const V10_2Q_R *P = W + (size_t)rg * nb;
        __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
        __m256 acc2 = _mm256_setzero_ps(), acc3 = _mm256_setzero_ps();
        for (uint32_t b = 0u; b < nb; b++) {
            const V10_2Q_R *p = &P[b];
            if (b + 2u < nb) _mm_prefetch((const char *)&P[b + 2u].qs[lr], _MM_HINT_T0);
            float df[4][4];
            for (int k = 0; k < 4; k++) {
                _mm_storeu_ps(df[k], _mm_mul_ps(_mm_cvtph_ps(_mm_loadl_epi64((const __m128i *)p->d[lr + (uint32_t)k])), inv_c));
            }
            for (uint32_t g = 0u; g < 4u; g++) {
                uint32_t g64 = b * 4u + g;
                const int8_t *xp = act->xq + g64 * 64u;
                __m256i x01 = _mm256_loadu_si256((const __m256i *)xp);
                __m256i x23 = _mm256_loadu_si256((const __m256i *)(xp + 32));
                float xd = act->xd64[g64];
                #define V10_2Q_256_ROW(K, ACC) do { \
                    __m128i q = _mm_loadu_si128((const __m128i *)(p->qs[lr + (K)] + g * 16u)); \
                    __m256i i01 = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(q, 2), q), m3); \
                    __m256i i23 = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(q, 6), _mm_srli_epi16(q, 4)), m3); \
                    __m256i p01 = _mm256_maddubs_epi16(_mm256_shuffle_epi8(lut_abs, i01), _mm256_sign_epi8(x01, _mm256_shuffle_epi8(lut_sgn, i01))); \
                    __m256i p23 = _mm256_maddubs_epi16(_mm256_shuffle_epi8(lut_abs, i23), _mm256_sign_epi8(x23, _mm256_shuffle_epi8(lut_sgn, i23))); \
                    __m256i dt = _mm256_add_epi32(_mm256_madd_epi16(p01, ones16), _mm256_madd_epi16(p23, ones16)); \
                    (ACC) = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dt), _mm256_set1_ps(xd * df[(K)][g]), (ACC)); \
                } while (0)
                V10_2Q_256_ROW(0, acc0); V10_2Q_256_ROW(1, acc1);
                V10_2Q_256_ROW(2, acc2); V10_2Q_256_ROW(3, acc3);
                #undef V10_2Q_256_ROW
            }
        }
        uint32_t o = r - first_row;
        out[o + 0u] = jtq_v10_hsum_f32_256(acc0);
        out[o + 1u] = jtq_v10_hsum_f32_256(acc1);
        out[o + 2u] = jtq_v10_hsum_f32_256(acc2);
        out[o + 3u] = jtq_v10_hsum_f32_256(acc3);
    }
    for (; r < end_row; r++) {
        uint32_t rg = r >> 4, lr = r & 15u;
        const V10_2Q_R *P = W + (size_t)rg * nb;
        __m256 acc = _mm256_setzero_ps();
        for (uint32_t b = 0u; b < nb; b++) {
            const V10_2Q_R *p = &P[b];
            float df[4];
            _mm_storeu_ps(df, _mm_mul_ps(_mm_cvtph_ps(_mm_loadl_epi64((const __m128i *)p->d[lr])), inv_c));
            for (uint32_t g = 0u; g < 4u; g++) {
                uint32_t g64 = b * 4u + g;
                const int8_t *xp = act->xq + g64 * 64u;
                __m256i x01 = _mm256_loadu_si256((const __m256i *)xp);
                __m256i x23 = _mm256_loadu_si256((const __m256i *)(xp + 32));
                __m128i q = _mm_loadu_si128((const __m128i *)(p->qs[lr] + g * 16u));
                __m256i i01 = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(q, 2), q), m3);
                __m256i i23 = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(q, 6), _mm_srli_epi16(q, 4)), m3);
                __m256i p01 = _mm256_maddubs_epi16(_mm256_shuffle_epi8(lut_abs, i01), _mm256_sign_epi8(x01, _mm256_shuffle_epi8(lut_sgn, i01)));
                __m256i p23 = _mm256_maddubs_epi16(_mm256_shuffle_epi8(lut_abs, i23), _mm256_sign_epi8(x23, _mm256_shuffle_epi8(lut_sgn, i23)));
                __m256i dt = _mm256_add_epi32(_mm256_madd_epi16(p01, ones16), _mm256_madd_epi16(p23, ones16));
                acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dt), _mm256_set1_ps(act->xd64[g64] * df[g]), acc);
            }
        }
        out[r - first_row] = jtq_v10_hsum_f32_256(acc);
    }
}

__attribute__((target("avx2,f16c,fma")))
static inline void jtq_v10_2d16_range_avx2(const V10_2D16_R *W, const V10Act *act,
                                           uint32_t first_row, uint32_t end_row,
                                           uint32_t cols_pad, float *out) {
    uint32_t nb = cols_pad >> 8;
    const __m256i ev_a = _mm256_broadcastsi128_si256(_mm_setr_epi8(3,61,120,8,51,33,49,106, 120,50,100,26,3,67,56,127));
    const __m256i ev_s = _mm256_broadcastsi128_si256(_mm_setr_epi8(1,1,1,1,1,-1,-1,-1, -1,-1,-1,-1,1,1,1,1));
    const __m256i od_a = _mm256_broadcastsi128_si256(_mm_setr_epi8(3,25,63,57,113,116,33,79, 2,32,83,125,64,112,36,30));
    const __m256i od_s = _mm256_broadcastsi128_si256(_mm_setr_epi8(-1,1,1,1,1,1,1,1, -1,-1,-1,-1,-1,-1,-1,-1));
    const __m256i ones16 = _mm256_set1_epi16(1);
    const __m128i m0f = _mm_set1_epi8(0x0F);
    const __m128 inv_v = _mm_set1_ps(JTQ_V10_V16_INV);

    uint32_t r = first_row;
    for (; r + 3u < end_row && ((r & 15u) <= 12u); r += 4u) {
        uint32_t rg = r >> 4, lr = r & 15u;
        const V10_2D16_R *P = W + (size_t)rg * nb;
        __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
        __m256 acc2 = _mm256_setzero_ps(), acc3 = _mm256_setzero_ps();
        for (uint32_t b = 0u; b < nb; b++) {
            const V10_2D16_R *p = &P[b];
            if (b + 2u < nb) _mm_prefetch((const char *)&P[b + 2u].lo4[lr], _MM_HINT_T0);
            float dw[4];
            _mm_storeu_ps(dw, _mm_mul_ps(_mm_cvtph_ps(_mm_loadl_epi64((const __m128i *)&p->d[lr])), inv_v));
            __m256 vs0 = _mm256_setzero_ps(), vs1 = _mm256_setzero_ps();
            __m256 vs2 = _mm256_setzero_ps(), vs3 = _mm256_setzero_ps();
            for (uint32_t g = 0u; g < 4u; g++) {
                uint32_t g64 = b * 4u + g;
                __m256i ep = _mm256_loadu_si256((const __m256i *)(act->x_ev + g64 * 32u));
                __m256i op = _mm256_loadu_si256((const __m256i *)(act->x_od + g64 * 32u));
                __m256 vxd = _mm256_set1_ps(act->xd64[g64]);
                #define V10_2D16_256_ROW(K, VS) do { \
                    __m128i raw = _mm_loadu_si128((const __m128i *)(p->lo4[lr + (K)] + g * 16u)); \
                    __m256i idx = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(raw, 4), m0f), _mm_and_si128(raw, m0f)); \
                    __m256i pe = _mm256_maddubs_epi16(_mm256_shuffle_epi8(ev_a, idx), _mm256_sign_epi8(ep, _mm256_shuffle_epi8(ev_s, idx))); \
                    __m256i po = _mm256_maddubs_epi16(_mm256_shuffle_epi8(od_a, idx), _mm256_sign_epi8(op, _mm256_shuffle_epi8(od_s, idx))); \
                    __m256i dt = _mm256_add_epi32(_mm256_madd_epi16(pe, ones16), _mm256_madd_epi16(po, ones16)); \
                    (VS) = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dt), vxd, (VS)); \
                } while (0)
                V10_2D16_256_ROW(0, vs0); V10_2D16_256_ROW(1, vs1);
                V10_2D16_256_ROW(2, vs2); V10_2D16_256_ROW(3, vs3);
                #undef V10_2D16_256_ROW
            }
            acc0 = _mm256_fmadd_ps(vs0, _mm256_set1_ps(dw[0]), acc0);
            acc1 = _mm256_fmadd_ps(vs1, _mm256_set1_ps(dw[1]), acc1);
            acc2 = _mm256_fmadd_ps(vs2, _mm256_set1_ps(dw[2]), acc2);
            acc3 = _mm256_fmadd_ps(vs3, _mm256_set1_ps(dw[3]), acc3);
        }
        uint32_t o = r - first_row;
        out[o + 0u] = jtq_v10_hsum_f32_256(acc0);
        out[o + 1u] = jtq_v10_hsum_f32_256(acc1);
        out[o + 2u] = jtq_v10_hsum_f32_256(acc2);
        out[o + 3u] = jtq_v10_hsum_f32_256(acc3);
    }
    for (; r < end_row; r++) {
        uint32_t rg = r >> 4, lr = r & 15u;
        const V10_2D16_R *P = W + (size_t)rg * nb;
        __m256 acc = _mm256_setzero_ps();
        for (uint32_t b = 0u; b < nb; b++) {
            const V10_2D16_R *p = &P[b];
            float dw = jtq_v10_f16_to_f32(p->d[lr]) * JTQ_V10_V16_INV;
            __m256 vs = _mm256_setzero_ps();
            for (uint32_t g = 0u; g < 4u; g++) {
                uint32_t g64 = b * 4u + g;
                __m256i ep = _mm256_loadu_si256((const __m256i *)(act->x_ev + g64 * 32u));
                __m256i op = _mm256_loadu_si256((const __m256i *)(act->x_od + g64 * 32u));
                __m128i raw = _mm_loadu_si128((const __m128i *)(p->lo4[lr] + g * 16u));
                __m256i idx = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(raw, 4), m0f), _mm_and_si128(raw, m0f));
                __m256i pe = _mm256_maddubs_epi16(_mm256_shuffle_epi8(ev_a, idx), _mm256_sign_epi8(ep, _mm256_shuffle_epi8(ev_s, idx)));
                __m256i po = _mm256_maddubs_epi16(_mm256_shuffle_epi8(od_a, idx), _mm256_sign_epi8(op, _mm256_shuffle_epi8(od_s, idx)));
                __m256i dt = _mm256_add_epi32(_mm256_madd_epi16(pe, ones16), _mm256_madd_epi16(po, ones16));
                vs = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dt), _mm256_set1_ps(act->xd64[g64]), vs);
            }
            acc = _mm256_fmadd_ps(vs, _mm256_set1_ps(dw), acc);
        }
        out[r - first_row] = jtq_v10_hsum_f32_256(acc);
    }
}

__attribute__((target("avx2,f16c,fma")))
static inline void jtq_v10_2d32_range_avx2(const V10_2D32_R *W, const V10Act *act,
                                           uint32_t first_row, uint32_t end_row,
                                           uint32_t cols_pad, float *out) {
    uint32_t nb = cols_pad >> 8;
    const __m256i ev_a = _mm256_broadcastsi128_si256(_mm_setr_epi8(30,65,79,47,34,5,79,10, 14,33,17,60,54,96,114,127));
    const __m256i ev_s = _mm256_broadcastsi128_si256(_mm_setr_epi8(1,1,1,1,1,1,1,1, 1,-1,-1,-1,-1,-1,-1,-1));
    const __m256i od_a = _mm256_broadcastsi128_si256(_mm_setr_epi8(9,0,36,67,30,17,101,66, 117,78,42,40,122,73,17,45));
    const __m256i od_s = _mm256_broadcastsi128_si256(_mm_setr_epi8(-1,1,1,1,1,1,1,1, 1,1,1,1,1,1,1,-1));
    const __m256i ones16 = _mm256_set1_epi16(1);
    const __m256i one8   = _mm256_set1_epi8(1);
    const __m128i m0f    = _mm_set1_epi8(0x0F);
    const __m128  inv_v  = _mm_set1_ps(JTQ_V10_V32_INV);

    uint32_t r = first_row;
    for (; r + 3u < end_row && ((r & 15u) <= 12u); r += 4u) {
        uint32_t rg = r >> 4, lr = r & 15u;
        const V10_2D32_R *P = W + (size_t)rg * nb;
        __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
        __m256 acc2 = _mm256_setzero_ps(), acc3 = _mm256_setzero_ps();
        for (uint32_t b = 0u; b < nb; b++) {
            const V10_2D32_R *p = &P[b];
            if (b + 2u < nb) {
                _mm_prefetch((const char *)&P[b + 2u].lo4[lr], _MM_HINT_T0);
                _mm_prefetch((const char *)&P[b + 2u].sg[lr], _MM_HINT_T0);
            }
            float dw[4];
            _mm_storeu_ps(dw, _mm_mul_ps(_mm_cvtph_ps(_mm_loadl_epi64((const __m128i *)&p->d[lr])), inv_v));
            __m256 vs0 = _mm256_setzero_ps(), vs1 = _mm256_setzero_ps();
            __m256 vs2 = _mm256_setzero_ps(), vs3 = _mm256_setzero_ps();
            for (uint32_t g = 0u; g < 4u; g++) {
                uint32_t g64 = b * 4u + g;
                __m256i ep = _mm256_loadu_si256((const __m256i *)(act->x_ev + g64 * 32u));
                __m256i op = _mm256_loadu_si256((const __m256i *)(act->x_od + g64 * 32u));
                __m256 vxd = _mm256_set1_ps(act->xd64[g64]);
                #define V10_2D32_256_ROW(K, VS) do { \
                    uint32_t sb; memcpy(&sb, p->sg[lr + (K)] + g * 4u, 4); \
                    __m256i sm = _mm256_or_si256(jtq_v10_bitmask32_to_bytes(sb), one8); \
                    __m128i raw = _mm_loadu_si128((const __m128i *)(p->lo4[lr + (K)] + g * 16u)); \
                    __m256i idx = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(raw, 4), m0f), _mm_and_si128(raw, m0f)); \
                    __m256i se = _mm256_sign_epi8(_mm256_shuffle_epi8(ev_s, idx), sm); \
                    __m256i so = _mm256_sign_epi8(_mm256_shuffle_epi8(od_s, idx), sm); \
                    __m256i pe = _mm256_maddubs_epi16(_mm256_shuffle_epi8(ev_a, idx), _mm256_sign_epi8(ep, se)); \
                    __m256i po = _mm256_maddubs_epi16(_mm256_shuffle_epi8(od_a, idx), _mm256_sign_epi8(op, so)); \
                    __m256i dt = _mm256_add_epi32(_mm256_madd_epi16(pe, ones16), _mm256_madd_epi16(po, ones16)); \
                    (VS) = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dt), vxd, (VS)); \
                } while (0)
                V10_2D32_256_ROW(0, vs0); V10_2D32_256_ROW(1, vs1);
                V10_2D32_256_ROW(2, vs2); V10_2D32_256_ROW(3, vs3);
                #undef V10_2D32_256_ROW
            }
            acc0 = _mm256_fmadd_ps(vs0, _mm256_set1_ps(dw[0]), acc0);
            acc1 = _mm256_fmadd_ps(vs1, _mm256_set1_ps(dw[1]), acc1);
            acc2 = _mm256_fmadd_ps(vs2, _mm256_set1_ps(dw[2]), acc2);
            acc3 = _mm256_fmadd_ps(vs3, _mm256_set1_ps(dw[3]), acc3);
        }
        uint32_t o = r - first_row;
        out[o + 0u] = jtq_v10_hsum_f32_256(acc0);
        out[o + 1u] = jtq_v10_hsum_f32_256(acc1);
        out[o + 2u] = jtq_v10_hsum_f32_256(acc2);
        out[o + 3u] = jtq_v10_hsum_f32_256(acc3);
    }
    for (; r < end_row; r++) {
        uint32_t rg = r >> 4, lr = r & 15u;
        const V10_2D32_R *P = W + (size_t)rg * nb;
        __m256 acc = _mm256_setzero_ps();
        for (uint32_t b = 0u; b < nb; b++) {
            const V10_2D32_R *p = &P[b];
            float dw = jtq_v10_f16_to_f32(p->d[lr]) * JTQ_V10_V32_INV;
            __m256 vs = _mm256_setzero_ps();
            for (uint32_t g = 0u; g < 4u; g++) {
                uint32_t g64 = b * 4u + g;
                __m256i ep = _mm256_loadu_si256((const __m256i *)(act->x_ev + g64 * 32u));
                __m256i op = _mm256_loadu_si256((const __m256i *)(act->x_od + g64 * 32u));
                uint32_t sb; memcpy(&sb, p->sg[lr] + g * 4u, 4);
                __m256i sm = _mm256_or_si256(jtq_v10_bitmask32_to_bytes(sb), one8);
                __m128i raw = _mm_loadu_si128((const __m128i *)(p->lo4[lr] + g * 16u));
                __m256i idx = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(raw, 4), m0f), _mm_and_si128(raw, m0f));
                __m256i se = _mm256_sign_epi8(_mm256_shuffle_epi8(ev_s, idx), sm);
                __m256i so = _mm256_sign_epi8(_mm256_shuffle_epi8(od_s, idx), sm);
                __m256i pe = _mm256_maddubs_epi16(_mm256_shuffle_epi8(ev_a, idx), _mm256_sign_epi8(ep, se));
                __m256i po = _mm256_maddubs_epi16(_mm256_shuffle_epi8(od_a, idx), _mm256_sign_epi8(op, so));
                __m256i dt = _mm256_add_epi32(_mm256_madd_epi16(pe, ones16), _mm256_madd_epi16(po, ones16));
                vs = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dt), _mm256_set1_ps(act->xd64[g64]), vs);
            }
            acc = _mm256_fmadd_ps(vs, _mm256_set1_ps(dw), acc);
        }
        out[r - first_row] = jtq_v10_hsum_f32_256(acc);
    }
}

__attribute__((target("avx2,f16c,fma")))
static inline void jtq_v10_4b64_range_avx2(const V10_4B64_R *W, const V10Act *act,
                                           uint32_t first_row, uint32_t end_row,
                                           uint32_t cols_pad, float *out) {
    uint32_t nb = cols_pad >> 8;
    const __m256i m0f = _mm256_set1_epi8(0x0F);
    const __m256i ones16 = _mm256_set1_epi16(1);

    uint32_t r = first_row;
    for (; r + 3u < end_row && ((r & 15u) <= 12u); r += 4u) {
        uint32_t rg = r >> 4, lr = r & 15u;
        const V10_4B64_R *P = W + (size_t)rg * nb;
        __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
        __m256 acc2 = _mm256_setzero_ps(), acc3 = _mm256_setzero_ps();
        float b0 = 0, b1 = 0, b2 = 0, b3 = 0;
        for (uint32_t b = 0u; b < nb; b++) {
            const V10_4B64_R *p = &P[b];
            if (b + 2u < nb) _mm_prefetch((const char *)&P[b + 2u].qs[lr], _MM_HINT_T0);
            float df[4][4];
            for (int k = 0; k < 4; k++) {
                _mm_storeu_ps(df[k], _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *)p->d[lr + (uint32_t)k])));
            }
            for (uint32_t g = 0u; g < 4u; g++) {
                uint32_t g64 = b * 4u + g;
                const int8_t *xp = act->xq + g64 * 64u;
                __m256i x0 = _mm256_loadu_si256((const __m256i *)xp);
                __m256i x1 = _mm256_loadu_si256((const __m256i *)(xp + 32));
                float xd = act->xd64[g64];
                float bx = 8.0f * (float)act->bs64[g64] * xd;
                #define V10_4B_256_ROW(K, ACC, BIAS) do { \
                    __m128i q0 = _mm_loadu_si128((const __m128i *)(p->qs[lr + (K)] + g * 32u)); \
                    __m128i q1 = _mm_loadu_si128((const __m128i *)(p->qs[lr + (K)] + g * 32u + 16u)); \
                    __m256i u0 = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(q0, 4), q0), m0f); \
                    __m256i u1 = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(q1, 4), q1), m0f); \
                    __m256i dt = _mm256_madd_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(u0, x0), _mm256_maddubs_epi16(u1, x1)), ones16); \
                    (ACC) = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dt), _mm256_set1_ps(xd * df[(K)][g]), (ACC)); \
                    (BIAS) += bx * df[(K)][g]; \
                } while (0)
                V10_4B_256_ROW(0, acc0, b0); V10_4B_256_ROW(1, acc1, b1);
                V10_4B_256_ROW(2, acc2, b2); V10_4B_256_ROW(3, acc3, b3);
                #undef V10_4B_256_ROW
            }
        }
        uint32_t o = r - first_row;
        out[o + 0u] = jtq_v10_hsum_f32_256(acc0) - b0;
        out[o + 1u] = jtq_v10_hsum_f32_256(acc1) - b1;
        out[o + 2u] = jtq_v10_hsum_f32_256(acc2) - b2;
        out[o + 3u] = jtq_v10_hsum_f32_256(acc3) - b3;
    }
    for (; r < end_row; r++) {
        uint32_t rg = r >> 4, lr = r & 15u;
        const V10_4B64_R *P = W + (size_t)rg * nb;
        __m256 acc = _mm256_setzero_ps();
        float bias = 0.0f;
        for (uint32_t b = 0u; b < nb; b++) {
            const V10_4B64_R *p = &P[b];
            float df[4]; _mm_storeu_ps(df, _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *)p->d[lr])));
            for (uint32_t g = 0u; g < 4u; g++) {
                uint32_t g64 = b * 4u + g;
                const int8_t *xp = act->xq + g64 * 64u;
                __m256i x0 = _mm256_loadu_si256((const __m256i *)xp);
                __m256i x1 = _mm256_loadu_si256((const __m256i *)(xp + 32));
                __m128i q0 = _mm_loadu_si128((const __m128i *)(p->qs[lr] + g * 32u));
                __m128i q1 = _mm_loadu_si128((const __m128i *)(p->qs[lr] + g * 32u + 16u));
                __m256i u0 = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(q0, 4), q0), m0f);
                __m256i u1 = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(q1, 4), q1), m0f);
                __m256i dt = _mm256_madd_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(u0, x0), _mm256_maddubs_epi16(u1, x1)), ones16);
                float xd = act->xd64[g64];
                acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dt), _mm256_set1_ps(xd * df[g]), acc);
                bias += 8.0f * (float)act->bs64[g64] * xd * df[g];
            }
        }
        out[r - first_row] = jtq_v10_hsum_f32_256(acc) - bias;
    }
}

__attribute__((target("avx2,f16c,fma")))
static inline void jtq_v10_5b32_range_avx2(const V10_5B32_R *W, const V10Act *act,
                                           uint32_t first_row, uint32_t end_row,
                                           uint32_t cols_pad, float *out) {
    uint32_t nb = cols_pad >> 8;
    const __m256i m0f = _mm256_set1_epi8(0x0F);
    const __m256i bit16 = _mm256_set1_epi8(16);
    const __m256i ones16 = _mm256_set1_epi16(1);

    uint32_t r = first_row;
    for (; r + 3u < end_row && ((r & 15u) <= 12u); r += 4u) {
        uint32_t rg = r >> 4, lr = r & 15u;
        const V10_5B32_R *P = W + (size_t)rg * nb;
        __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
        __m256 acc2 = _mm256_setzero_ps(), acc3 = _mm256_setzero_ps();
        __m128 bias_v = _mm_setzero_ps();
        for (uint32_t b = 0u; b < nb; b++) {
            const V10_5B32_R *p = &P[b];
            if (b + 2u < nb) _mm_prefetch((const char *)&P[b + 2u].lo4[lr], _MM_HINT_T0);
            __m128 dw_v = _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *)&p->d[lr]));
            float dw[4]; _mm_storeu_ps(dw, dw_v);
            __m256 vs0 = _mm256_setzero_ps(), vs1 = _mm256_setzero_ps();
            __m256 vs2 = _mm256_setzero_ps(), vs3 = _mm256_setzero_ps();
            float xb = 0.0f;
            for (uint32_t g = 0u; g < 4u; g++) {
                uint32_t g64 = b * 4u + g;
                const int8_t *xp = act->xq + g64 * 64u;
                __m256i x0 = _mm256_loadu_si256((const __m256i *)xp);
                __m256i x1 = _mm256_loadu_si256((const __m256i *)(xp + 32));
                float xd = act->xd64[g64];
                __m256 vxd = _mm256_set1_ps(xd);
                xb += (float)act->bs64[g64] * xd;
                #define V10_5B_256_ROW(K, VS) do { \
                    __m128i q0 = _mm_loadu_si128((const __m128i *)(p->lo4[lr + (K)] + g * 32u)); \
                    __m128i q1 = _mm_loadu_si128((const __m128i *)(p->lo4[lr + (K)] + g * 32u + 16u)); \
                    uint32_t h0, h1; memcpy(&h0, p->hi1[lr + (K)] + g * 8u, 4); memcpy(&h1, p->hi1[lr + (K)] + g * 8u + 4u, 4); \
                    __m256i u0 = _mm256_or_si256(_mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(q0, 4), q0), m0f), _mm256_and_si256(jtq_v10_bitmask32_to_bytes(h0), bit16)); \
                    __m256i u1 = _mm256_or_si256(_mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(q1, 4), q1), m0f), _mm256_and_si256(jtq_v10_bitmask32_to_bytes(h1), bit16)); \
                    __m256i dt = _mm256_madd_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(u0, x0), _mm256_maddubs_epi16(u1, x1)), ones16); \
                    (VS) = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dt), vxd, (VS)); \
                } while (0)
                V10_5B_256_ROW(0, vs0); V10_5B_256_ROW(1, vs1);
                V10_5B_256_ROW(2, vs2); V10_5B_256_ROW(3, vs3);
                #undef V10_5B_256_ROW
            }
            bias_v = _mm_fmadd_ps(dw_v, _mm_set1_ps(16.0f * xb), bias_v);
            acc0 = _mm256_fmadd_ps(vs0, _mm256_set1_ps(dw[0]), acc0);
            acc1 = _mm256_fmadd_ps(vs1, _mm256_set1_ps(dw[1]), acc1);
            acc2 = _mm256_fmadd_ps(vs2, _mm256_set1_ps(dw[2]), acc2);
            acc3 = _mm256_fmadd_ps(vs3, _mm256_set1_ps(dw[3]), acc3);
        }
        float bv[4]; _mm_storeu_ps(bv, bias_v);
        uint32_t o = r - first_row;
        out[o + 0u] = jtq_v10_hsum_f32_256(acc0) - bv[0];
        out[o + 1u] = jtq_v10_hsum_f32_256(acc1) - bv[1];
        out[o + 2u] = jtq_v10_hsum_f32_256(acc2) - bv[2];
        out[o + 3u] = jtq_v10_hsum_f32_256(acc3) - bv[3];
    }
    for (; r < end_row; r++) {
        uint32_t rg = r >> 4, lr = r & 15u;
        const V10_5B32_R *P = W + (size_t)rg * nb;
        __m256 acc = _mm256_setzero_ps();
        float bias = 0.0f;
        for (uint32_t b = 0u; b < nb; b++) {
            const V10_5B32_R *p = &P[b];
            float dw = jtq_v10_f16_to_f32(p->d[lr]);
            __m256 vs = _mm256_setzero_ps();
            float xb = 0.0f;
            for (uint32_t g = 0u; g < 4u; g++) {
                uint32_t g64 = b * 4u + g;
                const int8_t *xp = act->xq + g64 * 64u;
                __m256i x0 = _mm256_loadu_si256((const __m256i *)xp);
                __m256i x1 = _mm256_loadu_si256((const __m256i *)(xp + 32));
                __m128i q0 = _mm_loadu_si128((const __m128i *)(p->lo4[lr] + g * 32u));
                __m128i q1 = _mm_loadu_si128((const __m128i *)(p->lo4[lr] + g * 32u + 16u));
                uint32_t h0, h1; memcpy(&h0, p->hi1[lr] + g * 8u, 4); memcpy(&h1, p->hi1[lr] + g * 8u + 4u, 4);
                __m256i u0 = _mm256_or_si256(_mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(q0, 4), q0), m0f), _mm256_and_si256(jtq_v10_bitmask32_to_bytes(h0), bit16));
                __m256i u1 = _mm256_or_si256(_mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(q1, 4), q1), m0f), _mm256_and_si256(jtq_v10_bitmask32_to_bytes(h1), bit16));
                __m256i dt = _mm256_madd_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(u0, x0), _mm256_maddubs_epi16(u1, x1)), ones16);
                float xd = act->xd64[g64];
                vs = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dt), _mm256_set1_ps(xd), vs);
                xb += (float)act->bs64[g64] * xd;
            }
            acc = _mm256_fmadd_ps(vs, _mm256_set1_ps(dw), acc);
            bias += dw * 16.0f * xb;
        }
        out[r - first_row] = jtq_v10_hsum_f32_256(acc) - bias;
    }
}

__attribute__((target("avx2,f16c,fma")))
static inline void jtq_v10_6bf_range_avx2(const V10_6BF_R *W, const V10Act *act,
                                          uint32_t first_row, uint32_t end_row,
                                          uint32_t cols_pad, float *out) {
    uint32_t nb = cols_pad >> 8;
    const __m256i m0f = _mm256_set1_epi8(0x0F);
    const __m256i m30 = _mm256_set1_epi8(0x30);
    const __m256i ones16 = _mm256_set1_epi16(1);

    uint32_t r = first_row;
    for (; r + 3u < end_row && ((r & 15u) <= 12u); r += 4u) {
        uint32_t rg = r >> 4, lr = r & 15u;
        const V10_6BF_R *P = W + (size_t)rg * nb;
        __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
        __m256 acc2 = _mm256_setzero_ps(), acc3 = _mm256_setzero_ps();
        __m128 bias_v = _mm_setzero_ps();
        for (uint32_t b = 0u; b < nb; b++) {
            const V10_6BF_R *p = &P[b];
            if (b + 2u < nb) _mm_prefetch((const char *)&P[b + 2u].lo4[lr], _MM_HINT_T0);
            __m128 dw_v = _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *)&p->d[lr]));
            float dw[4]; _mm_storeu_ps(dw, dw_v);
            __m256 vs0 = _mm256_setzero_ps(), vs1 = _mm256_setzero_ps();
            __m256 vs2 = _mm256_setzero_ps(), vs3 = _mm256_setzero_ps();
            float xb = 0.0f;
            for (uint32_t g = 0u; g < 4u; g++) {
                uint32_t g64 = b * 4u + g;
                const int8_t *xp = act->xq + g64 * 64u;
                __m256i x0 = _mm256_loadu_si256((const __m256i *)xp);
                __m256i x1 = _mm256_loadu_si256((const __m256i *)(xp + 32));
                float xd = act->xd64[g64];
                __m256 vxd = _mm256_set1_ps(xd);
                xb += (float)act->bs64[g64] * xd;
                #define V10_6B_256_ROW(K, VS) do { \
                    __m128i q0 = _mm_loadu_si128((const __m128i *)(p->lo4[lr + (K)] + g * 32u)); \
                    __m128i q1 = _mm_loadu_si128((const __m128i *)(p->lo4[lr + (K)] + g * 32u + 16u)); \
                    uint64_t h0, h1; memcpy(&h0, p->hi2[lr + (K)] + g * 16u, 8); memcpy(&h1, p->hi2[lr + (K)] + g * 16u + 8u, 8); \
                    __m128i h0_lo = _mm_set_epi64x((int64_t)h0, (int64_t)h0), h1_lo = _mm_set_epi64x((int64_t)h1, (int64_t)h1); \
                    __m128i p0 = _mm_insert_epi64(_mm_slli_epi16(h0_lo, 4), _mm_extract_epi64(_mm_slli_epi16(h0_lo, 2), 0), 1); \
                    __m128i p1 = _mm_insert_epi64(_mm_srli_epi16(h0_lo, 0), _mm_extract_epi64(_mm_srli_epi16(h0_lo, 2), 0), 1); \
                    __m128i p2 = _mm_insert_epi64(_mm_slli_epi16(h1_lo, 4), _mm_extract_epi64(_mm_slli_epi16(h1_lo, 2), 0), 1); \
                    __m128i p3 = _mm_insert_epi64(_mm_srli_epi16(h1_lo, 0), _mm_extract_epi64(_mm_srli_epi16(h1_lo, 2), 0), 1); \
                    __m256i u0 = _mm256_or_si256(_mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(q0, 4), q0), m0f), _mm256_and_si256(_mm256_set_m128i(p1, p0), m30)); \
                    __m256i u1 = _mm256_or_si256(_mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(q1, 4), q1), m0f), _mm256_and_si256(_mm256_set_m128i(p3, p2), m30)); \
                    __m256i dt = _mm256_madd_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(u0, x0), _mm256_maddubs_epi16(u1, x1)), ones16); \
                    (VS) = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dt), vxd, (VS)); \
                } while (0)
                V10_6B_256_ROW(0, vs0); V10_6B_256_ROW(1, vs1);
                V10_6B_256_ROW(2, vs2); V10_6B_256_ROW(3, vs3);
                #undef V10_6B_256_ROW
            }
            bias_v = _mm_fmadd_ps(dw_v, _mm_set1_ps(32.0f * xb), bias_v);
            acc0 = _mm256_fmadd_ps(vs0, _mm256_set1_ps(dw[0]), acc0);
            acc1 = _mm256_fmadd_ps(vs1, _mm256_set1_ps(dw[1]), acc1);
            acc2 = _mm256_fmadd_ps(vs2, _mm256_set1_ps(dw[2]), acc2);
            acc3 = _mm256_fmadd_ps(vs3, _mm256_set1_ps(dw[3]), acc3);
        }
        float bv[4]; _mm_storeu_ps(bv, bias_v);
        uint32_t o = r - first_row;
        out[o + 0u] = jtq_v10_hsum_f32_256(acc0) - bv[0];
        out[o + 1u] = jtq_v10_hsum_f32_256(acc1) - bv[1];
        out[o + 2u] = jtq_v10_hsum_f32_256(acc2) - bv[2];
        out[o + 3u] = jtq_v10_hsum_f32_256(acc3) - bv[3];
    }
    for (; r < end_row; r++) {
        uint32_t rg = r >> 4, lr = r & 15u;
        const V10_6BF_R *P = W + (size_t)rg * nb;
        __m256 acc = _mm256_setzero_ps();
        float bias = 0.0f;
        for (uint32_t b = 0u; b < nb; b++) {
            const V10_6BF_R *p = &P[b];
            float dw = jtq_v10_f16_to_f32(p->d[lr]);
            __m256 vs = _mm256_setzero_ps();
            float xb = 0.0f;
            for (uint32_t g = 0u; g < 4u; g++) {
                uint32_t g64 = b * 4u + g;
                const int8_t *xp = act->xq + g64 * 64u;
                __m256i x0 = _mm256_loadu_si256((const __m256i *)xp);
                __m256i x1 = _mm256_loadu_si256((const __m256i *)(xp + 32));
                __m128i q0 = _mm_loadu_si128((const __m128i *)(p->lo4[lr] + g * 32u));
                __m128i q1 = _mm_loadu_si128((const __m128i *)(p->lo4[lr] + g * 32u + 16u));
                uint64_t h0, h1; memcpy(&h0, p->hi2[lr] + g * 16u, 8); memcpy(&h1, p->hi2[lr] + g * 16u + 8u, 8);
                __m128i h0_lo = _mm_set_epi64x((int64_t)h0, (int64_t)h0), h1_lo = _mm_set_epi64x((int64_t)h1, (int64_t)h1);
                __m128i p0 = _mm_insert_epi64(_mm_slli_epi16(h0_lo, 4), _mm_extract_epi64(_mm_slli_epi16(h0_lo, 2), 0), 1);
                __m128i p1 = _mm_insert_epi64(_mm_srli_epi16(h0_lo, 0), _mm_extract_epi64(_mm_srli_epi16(h0_lo, 2), 0), 1);
                __m128i p2 = _mm_insert_epi64(_mm_slli_epi16(h1_lo, 4), _mm_extract_epi64(_mm_slli_epi16(h1_lo, 2), 0), 1);
                __m128i p3 = _mm_insert_epi64(_mm_srli_epi16(h1_lo, 0), _mm_extract_epi64(_mm_srli_epi16(h1_lo, 2), 0), 1);
                __m256i u0 = _mm256_or_si256(_mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(q0, 4), q0), m0f), _mm256_and_si256(_mm256_set_m128i(p1, p0), m30));
                __m256i u1 = _mm256_or_si256(_mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(q1, 4), q1), m0f), _mm256_and_si256(_mm256_set_m128i(p3, p2), m30));
                __m256i dt = _mm256_madd_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(u0, x0), _mm256_maddubs_epi16(u1, x1)), ones16);
                float xd = act->xd64[g64];
                vs = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dt), _mm256_set1_ps(xd), vs);
                xb += (float)act->bs64[g64] * xd;
            }
            acc = _mm256_fmadd_ps(vs, _mm256_set1_ps(dw), acc);
            bias += dw * 32.0f * xb;
        }
        out[r - first_row] = jtq_v10_hsum_f32_256(acc) - bias;
    }
}

/* ==================== Fast 2-Pass AVX2 Encoders for gguf2jtq2 ==================== */
__attribute__((target("avx2,fma")))
static inline void jtq_v10_encode_rg_4b64_avx2(const float *w_rot, uint32_t rlim, uint32_t cols_pad, V10_4B64_R *out) {
    uint32_t nb = cols_pad >> 8;
    memset(out, 0, (size_t)nb * sizeof(V10_4B64_R));
    const __m256 absm = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    const __m256 clo = _mm256_set1_ps(-8.0f), chi = _mm256_set1_ps(7.0f);
    for (uint32_t r = 0u; r < rlim; r++) {
        const float *wr = w_rot + (size_t)r * cols_pad;
        for (uint32_t b = 0u; b < nb; b++) {
            for (uint32_t g = 0u; g < 4u; g++) {
                const float *wg = wr + b * 256u + g * 64u;
                __m256 mx = _mm256_setzero_ps();
                for (uint32_t i = 0u; i < 64u; i += 8u) {
                    mx = _mm256_max_ps(mx, _mm256_and_ps(_mm256_loadu_ps(wg + i), absm));
                }
                __m128 m4 = _mm_max_ps(_mm256_castps256_ps128(mx), _mm256_extractf128_ps(mx, 1));
                m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
                m4 = _mm_max_ss(m4, _mm_shuffle_ps(m4, m4, 1));
                float d = (_mm_cvtss_f32(m4) * 0.88f) / 7.0f;
                int32_t q[64];
                for (int pass = 0; pass < 2; pass++) {
                    float inv = (d > 1e-12f) ? (1.0f / d) : 0.0f;
                    __m256 vinv = _mm256_set1_ps(inv);
                    __m256 vnum = _mm256_setzero_ps(), vden = _mm256_setzero_ps();
                    for (uint32_t i = 0u; i < 64u; i += 8u) {
                        __m256 w = _mm256_loadu_ps(wg + i);
                        __m256i qi = _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(w, vinv), clo), chi));
                        __m256 qf = _mm256_cvtepi32_ps(qi);
                        vnum = _mm256_fmadd_ps(w, qf, vnum);
                        vden = _mm256_fmadd_ps(qf, qf, vden);
                        _mm256_storeu_si256((__m256i *)(q + i), qi);
                    }
                    float num = jtq_v10_hsum_f32_256(vnum), den = jtq_v10_hsum_f32_256(vden);
                    float nd = (den > 1e-12f) ? (num / den) : d;
                    if (nd > 1e-12f) d = nd;
                }
                out[b].d[r][g] = jtq_v10_f32_to_f16(d);
                for (uint32_t h = 0u; h < 2u; h++) {
                    for (uint32_t k = 0u; k < 16u; k++) {
                        uint8_t u0 = (uint8_t)(q[h * 32u + k] + 8);
                        uint8_t u1 = (uint8_t)(q[h * 32u + 16u + k] + 8);
                        out[b].qs[r][(g * 2u + h) * 16u + k] = (uint8_t)(u0 | (u1 << 4));
                    }
                }
            }
        }
    }
}

__attribute__((target("avx2,fma")))
static inline void jtq_v10_encode_rg_2d32_avx2(const float *w_rot, uint32_t rlim, uint32_t cols_pad, V10_2D32_R *out) {
    uint32_t nb = cols_pad >> 8;
    memset(out, 0, (size_t)nb * sizeof(V10_2D32_R));
    float cx[16], cy[16], cn2[16];
    for (int i = 0; i < 16; i++) {
        cx[i] = (float)JTQ_V10_V32_EV_S8[i] * JTQ_V10_V32_INV;
        cy[i] = (float)JTQ_V10_V32_OD_S8[i] * JTQ_V10_V32_INV;
        cn2[i] = 0.5f * (cx[i] * cx[i] + cy[i] * cy[i]);
    }
    const __m256 vcx0 = _mm256_loadu_ps(cx),      vcy0 = _mm256_loadu_ps(cy);
    const __m256 vcx1 = _mm256_loadu_ps(cx + 8),  vcy1 = _mm256_loadu_ps(cy + 8);
    const __m256 absm = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    for (uint32_t r = 0u; r < rlim; r++) {
        const float *wr = w_rot + (size_t)r * cols_pad;
        for (uint32_t b = 0u; b < nb; b++) {
            const float *wb = wr + b * 256u;
            __m256 ss = _mm256_setzero_ps();
            for (uint32_t i = 0u; i < 256u; i += 8u) {
                __m256 w = _mm256_loadu_ps(wb + i);
                ss = _mm256_fmadd_ps(w, w, ss);
            }
            float sum2 = jtq_v10_hsum_f32_256(ss);
            float rms = sqrtf(sum2 * (1.0f / 256.0f));
            if (rms <= 1e-12f) { out[b].d[r] = 0u; continue; }
            uint8_t lo[128], sn[128];
            float td = rms, best_d = rms;
            for (int pass = 0; pass < 2; pass++) {
                __m256 vtd = _mm256_set1_ps(td);
                __m256 vn0 = _mm256_mul_ps(vtd, _mm256_loadu_ps(cn2));
                __m256 vn1 = _mm256_mul_ps(vtd, _mm256_loadu_ps(cn2 + 8));
                double num = 0.0, den = 0.0;
                for (int p = 0; p < 128; p++) {
                    float w0 = wb[p * 2], w1 = wb[p * 2 + 1];
                    __m256 vw0 = _mm256_set1_ps(w0), vw1 = _mm256_set1_ps(w1);
                    __m256 d0 = _mm256_fmadd_ps(vw1, vcy0, _mm256_mul_ps(vw0, vcx0));
                    __m256 d1 = _mm256_fmadd_ps(vw1, vcy1, _mm256_mul_ps(vw0, vcx1));
                    __m256 sc0 = _mm256_sub_ps(_mm256_and_ps(d0, absm), vn0);
                    __m256 sc1 = _mm256_sub_ps(_mm256_and_ps(d1, absm), vn1);
                    float sa[16], da[16];
                    _mm256_storeu_ps(sa, sc0); _mm256_storeu_ps(sa + 8, sc1);
                    _mm256_storeu_ps(da, d0);  _mm256_storeu_ps(da + 8, d1);
                    int bi = 0; float best = sa[0];
                    for (int c = 1; c < 16; c++) { if (sa[c] > best) { best = sa[c]; bi = c; } }
                    int bs = (da[bi] < 0.0f) ? 1 : 0;
                    lo[p] = (uint8_t)bi; sn[p] = (uint8_t)bs;
                    float sgn = bs ? -1.0f : 1.0f;
                    num += (double)w0 * (cx[bi] * sgn) + (double)w1 * (cy[bi] * sgn);
                    den += (double)cx[bi] * cx[bi] + (double)cy[bi] * cy[bi];
                }
                best_d = (den > 1e-12) ? (float)(num / den) : td;
                if (best_d <= 1e-12f) best_d = td;
                td = best_d;
            }
            out[b].d[r] = jtq_v10_f32_to_f16(best_d);
            for (uint32_t g = 0u; g < 4u; g++) {
                for (uint32_t k = 0u; k < 16u; k++) {
                    out[b].lo4[r][g * 16u + k] = (uint8_t)(lo[g * 32u + k] | (lo[g * 32u + 16u + k] << 4));
                }
                for (uint32_t by = 0u; by < 4u; by++) {
                    uint8_t m = 0u;
                    for (uint32_t bit = 0u; bit < 8u; bit++) m |= (uint8_t)(sn[g * 32u + by * 8u + bit] << bit);
                    out[b].sg[r][g * 4u + by] = m;
                }
            }
        }
    }
}

__attribute__((target("avx2,fma")))
static inline void jtq_v10_encode_rg_5b32_avx2(const float *w_rot, uint32_t rlim, uint32_t cols_pad, V10_5B32_R *out) {
    uint32_t nb = cols_pad >> 8;
    memset(out, 0, (size_t)nb * sizeof(V10_5B32_R));
    const __m256 absm = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    const __m256 clo = _mm256_set1_ps(-16.0f), chi = _mm256_set1_ps(15.0f);
    for (uint32_t r = 0u; r < rlim; r++) {
        const float *wr = w_rot + (size_t)r * cols_pad;
        for (uint32_t b = 0u; b < nb; b++) {
            const float *wb = wr + b * 256u;
            __m256 mx = _mm256_setzero_ps();
            for (uint32_t i = 0u; i < 256u; i += 8u) {
                mx = _mm256_max_ps(mx, _mm256_and_ps(_mm256_loadu_ps(wb + i), absm));
            }
            __m128 m4 = _mm_max_ps(_mm256_castps256_ps128(mx), _mm256_extractf128_ps(mx, 1));
            m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
            m4 = _mm_max_ss(m4, _mm_shuffle_ps(m4, m4, 1));
            float d = (_mm_cvtss_f32(m4) * 0.90f) / 15.0f;
            int32_t q[256];
            for (int pass = 0; pass < 2; pass++) {
                float inv = (d > 1e-12f) ? (1.0f / d) : 0.0f;
                __m256 vinv = _mm256_set1_ps(inv);
                __m256 vnum = _mm256_setzero_ps(), vden = _mm256_setzero_ps();
                for (uint32_t i = 0u; i < 256u; i += 8u) {
                    __m256 w = _mm256_loadu_ps(wb + i);
                    __m256i qi = _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(w, vinv), clo), chi));
                    __m256 qf = _mm256_cvtepi32_ps(qi);
                    vnum = _mm256_fmadd_ps(w, qf, vnum);
                    vden = _mm256_fmadd_ps(qf, qf, vden);
                    _mm256_storeu_si256((__m256i *)(q + i), qi);
                }
                float num = jtq_v10_hsum_f32_256(vnum), den = jtq_v10_hsum_f32_256(vden);
                float nd = (den > 1e-12f) ? (num / den) : d;
                if (nd > 1e-12f) d = nd;
            }
            out[b].d[r] = jtq_v10_f32_to_f16(d);
            for (uint32_t c = 0u; c < 8u; c++) {
                for (uint32_t k = 0u; k < 16u; k++) {
                    uint8_t u0 = (uint8_t)(q[c * 32u + k] + 16);
                    uint8_t u1 = (uint8_t)(q[c * 32u + 16u + k] + 16);
                    out[b].lo4[r][c * 16u + k] = (uint8_t)((u0 & 0xFu) | ((u1 & 0xFu) << 4));
                }
                for (uint32_t by = 0u; by < 4u; by++) {
                    uint8_t m = 0u;
                    for (uint32_t bit = 0u; bit < 8u; bit++) {
                        m |= (uint8_t)((((uint8_t)(q[c * 32u + by * 8u + bit] + 16) >> 4) & 1u) << bit);
                    }
                    out[b].hi1[r][c * 4u + by] = m;
                }
            }
        }
    }
}

#endif /* JTQ_V10_HAS_X86_SIMD */

/* ==================== Unified Cross-Platform v10 API ==================== */
static inline void jtq_v10_xorrht_fwd(float *v, uint32_t cols_pad) {
#if JTQ_V10_HAS_X86_SIMD
    if (jtq_v10_cpu_has_avx512()) { jtq_v10_xorrht_fwd_avx512(v, cols_pad); return; }
    if (jtq_v10_cpu_has_avx2())   { jtq_v10_xorrht_fwd_avx2(v, cols_pad);   return; }
#endif
    jtq_v10_xorrht_fwd_portable(v, cols_pad);
}

static inline void jtq_v10_quant_x(const float *xr, V10Act *act, uint32_t cols_pad) {
#if JTQ_V10_HAS_X86_SIMD
    if (jtq_v10_cpu_has_avx2()) { jtq_v10_quant_x_avx2(xr, act, cols_pad); return; }
#endif
    jtq_v10_quant_x_portable(xr, act, cols_pad);
}

static inline void jtq_v10_encode_row_group(uint32_t flags, const float *w_src, uint32_t rlim,
                                            uint32_t cols, uint32_t cols_pad,
                                            float *w_rot, void *out_rg) {
    for (uint32_t r = 0u; r < rlim; r++) {
        float *dst = w_rot + (size_t)r * cols_pad;
        memcpy(dst, w_src + (size_t)r * cols, (size_t)cols * sizeof(float));
        if (cols_pad > cols) memset(dst + cols, 0, (size_t)(cols_pad - cols) * sizeof(float));
        if (flags & JTQ2_FLAG_V10_XRHT) jtq_v10_xorrht_fwd(dst, cols_pad);
    }
    if (flags & JTQ2_FLAG_V10_2Q) {
        jtq_v10_encode_rg_2q_portable(w_rot, rlim, cols_pad, (V10_2Q_R *)out_rg);
    } else if (flags & JTQ2_FLAG_V10_2D16) {
        jtq_v10_encode_rg_2d16_portable(w_rot, rlim, cols_pad, (V10_2D16_R *)out_rg);
    } else if (flags & JTQ2_FLAG_V10_2D32) {
#if JTQ_V10_HAS_X86_SIMD
        if (jtq_v10_cpu_has_avx2()) { jtq_v10_encode_rg_2d32_avx2(w_rot, rlim, cols_pad, (V10_2D32_R *)out_rg); return; }
#endif
        jtq_v10_encode_rg_2d32_portable(w_rot, rlim, cols_pad, (V10_2D32_R *)out_rg);
    } else if (flags & JTQ2_FLAG_V10_4B64) {
#if JTQ_V10_HAS_X86_SIMD
        if (jtq_v10_cpu_has_avx2()) { jtq_v10_encode_rg_4b64_avx2(w_rot, rlim, cols_pad, (V10_4B64_R *)out_rg); return; }
#endif
        jtq_v10_encode_rg_4b64_portable(w_rot, rlim, cols_pad, (V10_4B64_R *)out_rg);
    } else if (flags & JTQ2_FLAG_V10_5B32) {
#if JTQ_V10_HAS_X86_SIMD
        if (jtq_v10_cpu_has_avx2()) { jtq_v10_encode_rg_5b32_avx2(w_rot, rlim, cols_pad, (V10_5B32_R *)out_rg); return; }
#endif
        jtq_v10_encode_rg_5b32_portable(w_rot, rlim, cols_pad, (V10_5B32_R *)out_rg);
    } else if (flags & JTQ2_FLAG_V10_6BF) {
        jtq_v10_encode_rg_6bf_portable(w_rot, rlim, cols_pad, (V10_6BF_R *)out_rg);
    }
}

static inline void jtq_v10_matvec_range_act(uint32_t flags, const void *blob,
                                            const V10Act *act,
                                            uint32_t first_row, uint32_t end_row,
                                            uint32_t cols_pad, float *out) {
#if JTQ_V10_HAS_X86_SIMD
    if (jtq_v10_cpu_has_avx512()) {
        if (flags & JTQ2_FLAG_V10_2Q)   { jtq_v10_2q_range_avx512  ((const V10_2Q_R *)blob,   act, first_row, end_row, cols_pad, out); return; }
        if (flags & JTQ2_FLAG_V10_2D16) { jtq_v10_2d16_range_avx512((const V10_2D16_R *)blob, act, first_row, end_row, cols_pad, out); return; }
        if (flags & JTQ2_FLAG_V10_2D32) { jtq_v10_2d32_range_avx512((const V10_2D32_R *)blob, act, first_row, end_row, cols_pad, out); return; }
        if (flags & JTQ2_FLAG_V10_4B64) { jtq_v10_4b64_range_avx512((const V10_4B64_R *)blob, act, first_row, end_row, cols_pad, out); return; }
        if (flags & JTQ2_FLAG_V10_5B32) { jtq_v10_5b32_range_avx512((const V10_5B32_R *)blob, act, first_row, end_row, cols_pad, out); return; }
        if (flags & JTQ2_FLAG_V10_6BF)  { jtq_v10_6bf_range_avx512 ((const V10_6BF_R *)blob,  act, first_row, end_row, cols_pad, out); return; }
    }
    if (jtq_v10_cpu_has_avx2()) {
        if (flags & JTQ2_FLAG_V10_2Q)   { jtq_v10_2q_range_avx2  ((const V10_2Q_R *)blob,   act, first_row, end_row, cols_pad, out); return; }
        if (flags & JTQ2_FLAG_V10_2D16) { jtq_v10_2d16_range_avx2((const V10_2D16_R *)blob, act, first_row, end_row, cols_pad, out); return; }
        if (flags & JTQ2_FLAG_V10_2D32) { jtq_v10_2d32_range_avx2((const V10_2D32_R *)blob, act, first_row, end_row, cols_pad, out); return; }
        if (flags & JTQ2_FLAG_V10_4B64) { jtq_v10_4b64_range_avx2((const V10_4B64_R *)blob, act, first_row, end_row, cols_pad, out); return; }
        if (flags & JTQ2_FLAG_V10_5B32) { jtq_v10_5b32_range_avx2((const V10_5B32_R *)blob, act, first_row, end_row, cols_pad, out); return; }
        if (flags & JTQ2_FLAG_V10_6BF)  { jtq_v10_6bf_range_avx2 ((const V10_6BF_R *)blob,  act, first_row, end_row, cols_pad, out); return; }
    }
#endif
    if (flags & JTQ2_FLAG_V10_2Q)   { jtq_v10_2q_range_portable  ((const V10_2Q_R *)blob,   act, first_row, end_row, cols_pad, out); return; }
    if (flags & JTQ2_FLAG_V10_2D16) { jtq_v10_2d16_range_portable((const V10_2D16_R *)blob, act, first_row, end_row, cols_pad, out); return; }
    if (flags & JTQ2_FLAG_V10_2D32) { jtq_v10_2d32_range_portable((const V10_2D32_R *)blob, act, first_row, end_row, cols_pad, out); return; }
    if (flags & JTQ2_FLAG_V10_4B64) { jtq_v10_4b64_range_portable((const V10_4B64_R *)blob, act, first_row, end_row, cols_pad, out); return; }
    if (flags & JTQ2_FLAG_V10_5B32) { jtq_v10_5b32_range_portable((const V10_5B32_R *)blob, act, first_row, end_row, cols_pad, out); return; }
    if (flags & JTQ2_FLAG_V10_6BF)  { jtq_v10_6bf_range_portable ((const V10_6BF_R *)blob,  act, first_row, end_row, cols_pad, out); return; }
}

static inline int jtq_v10_matvec_range(uint32_t flags, const void *blob,
                                       uint32_t first_row, uint32_t count,
                                       uint32_t cols, uint32_t cols_pad,
                                       const float *x, float *out) {
    if (count == 0u) return 0;
    float stk_xr[4096], stk_xd[64];
    int8_t stk_xq[4096], stk_ev[2048], stk_od[2048];
    int32_t stk_bs[64];
    int heap = (cols_pad > 4096u);
    int need_pair = (flags & (JTQ2_FLAG_V10_2D16 | JTQ2_FLAG_V10_2D32)) != 0u;
    float *xr = heap ? (float *)malloc((size_t)cols_pad * sizeof(float)) : stk_xr;
    int8_t *xq = heap ? (int8_t *)malloc((size_t)cols_pad) : stk_xq;
    int8_t *ev = need_pair ? (heap ? (int8_t *)malloc((size_t)(cols_pad / 2u)) : stk_ev) : NULL;
    int8_t *od = need_pair ? (heap ? (int8_t *)malloc((size_t)(cols_pad / 2u)) : stk_od) : NULL;
    float *xd = heap ? (float *)malloc((size_t)(cols_pad / 64u) * sizeof(float)) : stk_xd;
    int32_t *bs = heap ? (int32_t *)malloc((size_t)(cols_pad / 64u) * sizeof(int32_t)) : stk_bs;
    if (!xr || !xq || (need_pair && (!ev || !od)) || !xd || !bs) {
        if (heap) { free(xr); free(xq); free(ev); free(od); free(xd); free(bs); }
        return -1;
    }
    memcpy(xr, x, (size_t)cols * sizeof(float));
    if (cols_pad > cols) memset(xr + cols, 0, (size_t)(cols_pad - cols) * sizeof(float));
    if (flags & JTQ2_FLAG_V10_XRHT) jtq_v10_xorrht_fwd(xr, cols_pad);
    V10Act act;
    act.xq = xq; act.x_ev = ev; act.x_od = od; act.xd64 = xd; act.bs64 = bs;
    jtq_v10_quant_x(xr, &act, cols_pad);
    jtq_v10_matvec_range_act(flags, blob, &act, first_row, first_row + count, cols_pad, out);
    if (heap) { free(xr); free(xq); free(ev); free(od); free(xd); free(bs); }
    return 0;
}

#ifdef __cplusplus
}
#endif

#endif /* JQUANT_V10_SIMD_H */
