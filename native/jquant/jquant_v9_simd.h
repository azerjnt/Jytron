/*
 * jquant_v9_simd.h — Runtime-Dispatched AVX-512 VNNI / AVX2+FMA+F16C / Portable JTQ v9 Engine
 * ===========================================================================================
 * Zero -march=native, zero AVX-512 VBMI, zero -Wshadow warnings under C99/C11/GNU99.
 */
#ifndef JQUANT_V9_SIMD_H
#define JQUANT_V9_SIMD_H

#include "jquant_v9.h"

#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
#include "../jy_cpuid.h"
#include <immintrin.h>
#define JTQ_V9_HAS_X86_SIMD 1
#else
#define JTQ_V9_HAS_X86_SIMD 0
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* Cached runtime x86 tier: 0 = portable, 1 = AVX2+FMA+F16C, 2 = AVX-512 F+BW+VL+VNNI+FMA+F16C.
 * Uses CPUID + XGETBV(0) directly so GCC 10 (manylinux2014) builds cleanly without
 * __builtin_cpu_supports("avx512vnni") / ("f16c") and avoids repeated runtime probes. */
static inline int jtq_v9_x86_tier(void) {
    static int cached = -1;
    if (cached >= 0) return cached;
#if JTQ_V9_HAS_X86_SIMD
    unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
    const unsigned int need_l1 = (1u << 12) | (1u << 27) | (1u << 28) | (1u << 29); /* FMA, OSXSAVE, AVX, F16C */
    if (!jy_get_cpuid(1, &eax, &ebx, &ecx, &edx) || (ecx & need_l1) != need_l1) {
        cached = 0;
        return 0;
    }
    unsigned int xlo = 0, xhi = 0;
    __asm__ volatile("xgetbv" : "=a"(xlo), "=d"(xhi) : "c"(0));
    if ((xlo & 0x6u) != 0x6u || !jy_get_cpuid_count(7, 0, &eax, &ebx, &ecx, &edx) ||
        (ebx & (1u << 5)) == 0u) { /* XMM+YMM state, AVX2 */
        cached = 0;
        return 0;
    }
    const unsigned int need_b7 = (1u << 16) | (1u << 30) | (1u << 31); /* AVX512F + BW + VL */
    if ((xlo & 0xE6u) == 0xE6u && (ebx & need_b7) == need_b7 && (ecx & (1u << 11)) != 0u) {
        cached = 2; /* + AVX512VNNI + ZMM/opmask OS state */
    } else {
        cached = 1;
    }
#else
    cached = 0;
#endif
    return cached;
}

static inline int jtq_v9_cpu_has_avx2(void) {
    return jtq_v9_x86_tier() >= 1;
}

static inline int jtq_v9_cpu_has_avx512(void) {
    return jtq_v9_x86_tier() >= 2;
}

static inline const char *jtq_v9_cpu_tier_name(void) {
    if (jtq_v9_cpu_has_avx512()) return "avx512-vnni";
    if (jtq_v9_cpu_has_avx2())   return "avx2-fma";
    return "portable";
}

#if JTQ_V9_HAS_X86_SIMD

/* ==================== AVX-512 + AVX2 CrossRHT ==================== */
__attribute__((target("avx2,fma")))
static inline void jtq_v9_fwht256_avx2(float *v) {
    const __m256 sg1 = _mm256_setr_ps(1.0f,-1.0f, 1.0f,-1.0f, 1.0f,-1.0f, 1.0f,-1.0f);
    const __m256 sg2 = _mm256_setr_ps(1.0f, 1.0f,-1.0f,-1.0f, 1.0f, 1.0f,-1.0f,-1.0f);
    const __m256 sg4 = _mm256_setr_ps(1.0f, 1.0f, 1.0f, 1.0f,-1.0f,-1.0f,-1.0f,-1.0f);
    for (uint32_t i = 0u; i < 256u; i += 8u) {
        __m256 x = _mm256_loadu_ps(v + i);
        x = _mm256_add_ps(_mm256_mul_ps(x, sg1), _mm256_permute_ps(x, 0xB1));
        x = _mm256_add_ps(_mm256_mul_ps(x, sg2), _mm256_permute_ps(x, 0x4E));
        __m256 x_hi = _mm256_permute2f128_ps(x, x, 0x01);
        x = _mm256_add_ps(_mm256_mul_ps(x, sg4), x_hi);
        _mm256_storeu_ps(v + i, x);
    }
    for (uint32_t len = 8u; len < 256u; len <<= 1) {
        for (uint32_t i = 0u; i < 256u; i += (len << 1)) {
            for (uint32_t j = 0u; j < len; j += 8u) {
                __m256 a = _mm256_loadu_ps(v + i + j);
                __m256 b = _mm256_loadu_ps(v + i + j + len);
                _mm256_storeu_ps(v + i + j,       _mm256_add_ps(a, b));
                _mm256_storeu_ps(v + i + j + len, _mm256_sub_ps(a, b));
            }
        }
    }
    const __m256 inv = _mm256_set1_ps(1.0f / 16.0f);
    for (uint32_t i = 0u; i < 256u; i += 8u) {
        _mm256_storeu_ps(v + i, _mm256_mul_ps(_mm256_loadu_ps(v + i), inv));
    }
}

__attribute__((target("avx512f,fma")))
static inline void jtq_v9_fwht256_avx512(float *v) {
    const __m512 sg1 = _mm512_setr_ps(1,-1, 1,-1, 1,-1, 1,-1, 1,-1, 1,-1, 1,-1, 1,-1);
    const __m512 sg2 = _mm512_setr_ps(1, 1,-1,-1, 1, 1,-1,-1, 1, 1,-1,-1, 1, 1,-1,-1);
    const __m512 sg4 = _mm512_setr_ps(1, 1, 1, 1,-1,-1,-1,-1, 1, 1, 1, 1,-1,-1,-1,-1);
    const __m512 sg8 = _mm512_setr_ps(1, 1, 1, 1, 1, 1, 1, 1,-1,-1,-1,-1,-1,-1,-1,-1);
    const __m512i p8 = _mm512_setr_epi32(8,9,10,11,12,13,14,15, 0,1,2,3,4,5,6,7);
    for (uint32_t i = 0u; i < 256u; i += 16u) {
        __m512 x = _mm512_loadu_ps(v + i);
        x = _mm512_add_ps(_mm512_mul_ps(x, sg1), _mm512_permute_ps(x, 0xB1));
        x = _mm512_add_ps(_mm512_mul_ps(x, sg2), _mm512_permute_ps(x, 0x4E));
        x = _mm512_add_ps(_mm512_mul_ps(x, sg4), _mm512_shuffle_f32x4(x, x, 0xB1));
        x = _mm512_add_ps(_mm512_mul_ps(x, sg8), _mm512_permutexvar_ps(p8, x));
        _mm512_storeu_ps(v + i, x);
    }
    for (uint32_t len = 16u; len < 256u; len <<= 1) {
        for (uint32_t i = 0u; i < 256u; i += (len << 1)) {
            for (uint32_t j = 0u; j < len; j += 16u) {
                __m512 a = _mm512_loadu_ps(v + i + j);
                __m512 b = _mm512_loadu_ps(v + i + j + len);
                _mm512_storeu_ps(v + i + j,       _mm512_add_ps(a, b));
                _mm512_storeu_ps(v + i + j + len, _mm512_sub_ps(a, b));
            }
        }
    }
    const __m512 inv = _mm512_set1_ps(1.0f / 16.0f);
    for (uint32_t i = 0u; i < 256u; i += 16u) {
        _mm512_storeu_ps(v + i, _mm512_mul_ps(_mm512_loadu_ps(v + i), inv));
    }
}

__attribute__((target("avx512f,fma")))
static inline void jtq_v9_cross_rht_fwd_avx512(float *v, float *tmp, uint32_t cols_pad) {
    const __m512i v_mul = _mm512_set1_epi32((int)2654435761u);
    const __m512i v_off0 = _mm512_setr_epi32(0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15);
    const __m512i v_p0 = _mm512_set1_epi32((int)(0x9e3779b9u * 1u));
    const __m512i v_one = _mm512_set1_epi32(1);
    const __m512 v_pos = _mm512_set1_ps(1.0f), v_neg = _mm512_set1_ps(-1.0f);
    for (uint32_t i = 0u; i < cols_pad; i += 16u) {
        __m512i idx = _mm512_add_epi32(_mm512_set1_epi32((int)i), v_off0);
        __m512i h = _mm512_mullo_epi32(_mm512_add_epi32(idx, v_p0), v_mul);
        h = _mm512_xor_si512(h, _mm512_srli_epi32(h, 16));
        __mmask16 m_neg = _mm512_test_epi32_mask(h, v_one);
        __m512 s = _mm512_mask_mov_ps(v_pos, m_neg, v_neg);
        _mm512_storeu_ps(v + i, _mm512_mul_ps(_mm512_loadu_ps(v + i), s));
    }
    for (uint32_t c = 0u; c < cols_pad; c += 256u) jtq_v9_fwht256_avx512(v + c);

    uint32_t step = jtq_v9_rht_step(cols_pad);
    for (uint32_t i = 0u; i < cols_pad; i++) {
        uint32_t dst = (uint32_t)(((uint64_t)i * step) % cols_pad);
        tmp[dst] = v[i] * jtq_v9_rht_sign(1u, dst);
    }
    memcpy(v, tmp, (size_t)cols_pad * sizeof(float));
    for (uint32_t c = 0u; c < cols_pad; c += 256u) jtq_v9_fwht256_avx512(v + c);
}

__attribute__((target("avx2,fma")))
static inline void jtq_v9_cross_rht_fwd_avx2(float *v, float *tmp, uint32_t cols_pad) {
    const __m256i v_mul = _mm256_set1_epi32((int)2654435761u);
    const __m256i v_off0 = _mm256_setr_epi32(0,1,2,3,4,5,6,7);
    const __m256i v_p0 = _mm256_set1_epi32((int)(0x9e3779b9u * 1u));
    const __m256i v_one = _mm256_set1_epi32(1);
    const __m256i v_sign_bit = _mm256_set1_epi32((int)0x80000000u);
    for (uint32_t i = 0u; i < cols_pad; i += 8u) {
        __m256i idx = _mm256_add_epi32(_mm256_set1_epi32((int)i), v_off0);
        __m256i h = _mm256_mullo_epi32(_mm256_add_epi32(idx, v_p0), v_mul);
        h = _mm256_xor_si256(h, _mm256_srli_epi32(h, 16));
        __m256i sflip = _mm256_slli_epi32(_mm256_and_si256(h, v_one), 31);
        __m256 vx = _mm256_loadu_ps(v + i);
        vx = _mm256_castsi256_ps(_mm256_xor_si256(_mm256_castps_si256(vx), sflip));
        _mm256_storeu_ps(v + i, vx);
    }
    (void)v_sign_bit;
    for (uint32_t c = 0u; c < cols_pad; c += 256u) jtq_v9_fwht256_avx2(v + c);

    uint32_t step = jtq_v9_rht_step(cols_pad);
    for (uint32_t i = 0u; i < cols_pad; i++) {
        uint32_t dst = (uint32_t)(((uint64_t)i * step) % cols_pad);
        tmp[dst] = v[i] * jtq_v9_rht_sign(1u, dst);
    }
    memcpy(v, tmp, (size_t)cols_pad * sizeof(float));
    for (uint32_t c = 0u; c < cols_pad; c += 256u) jtq_v9_fwht256_avx2(v + c);
}

/* ==================== AVX2 Quantizers for Activations ==================== */
__attribute__((target("avx2,fma")))
static inline void jtq_v9_quant_x_g64_avx2(const float *x, V9Act *act, uint32_t cols_pad) {
    uint32_t ng = cols_pad / 64u;
    const __m256 absm = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    const __m256i vmin = _mm256_set1_epi32(-127), vmax = _mm256_set1_epi32(127);
    const __m256i ones16 = _mm256_set1_epi16(1);
    const __m256i perm_pk = _mm256_setr_epi32(0,4,1,5,2,6,3,7);
    int8_t xf[64];
    for (uint32_t g = 0u; g < ng; g++) {
        const float *xp = x + g * 64u;
        __m256 mx = _mm256_setzero_ps();
        for (int i = 0; i < 64; i += 8) mx = _mm256_max_ps(mx, _mm256_and_ps(_mm256_loadu_ps(xp + i), absm));
        __m128 m4 = _mm_max_ps(_mm256_castps256_ps128(mx), _mm256_extractf128_ps(mx, 1));
        m4 = _mm_max_ps(m4, _mm_shuffle_ps(m4, m4, 0x4E));
        m4 = _mm_max_ps(m4, _mm_shuffle_ps(m4, m4, 0xB1));
        float am = _mm_cvtss_f32(m4);
        float d = am * (1.0f / 127.0f), inv = (am > 0.0f) ? (127.0f / am) : 0.0f;
        __m256 vinv = _mm256_set1_ps(inv);
        __m256i s32 = _mm256_setzero_si256();
        for (int i = 0; i < 64; i += 32) {
            __m256i i0 = _mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(xp + i + 0),  vinv)), vmin), vmax);
            __m256i i1 = _mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(xp + i + 8),  vinv)), vmin), vmax);
            __m256i i2 = _mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(xp + i + 16), vinv)), vmin), vmax);
            __m256i i3 = _mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(xp + i + 24), vinv)), vmin), vmax);
            __m256i p01 = _mm256_packs_epi32(i0, i1), p23 = _mm256_packs_epi32(i2, i3);
            s32 = _mm256_add_epi32(s32, _mm256_madd_epi16(p01, ones16));
            s32 = _mm256_add_epi32(s32, _mm256_madd_epi16(p23, ones16));
            _mm256_storeu_si256((__m256i *)(xf + i), _mm256_permutevar8x32_epi32(_mm256_packs_epi16(p01, p23), perm_pk));
        }
        __m128i s4 = _mm_add_epi32(_mm256_castsi256_si128(s32), _mm256_extracti128_si256(s32, 1));
        s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, 0x4E));
        s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, 0xB1));
        act->bs64[g] = _mm_cvtsi128_si32(s4);
        act->xd64[g] = d;
        for (uint32_t s = 0u; s < 4u; s++) {
            uint32_t c16 = g * 4u + s;
            const uint8_t *p = (const uint8_t *)(xf + s * 16u);
            act->x4[c16 * 4u + 0u] = (int32_t)((uint32_t)p[0] | ((uint32_t)p[4] << 8) | ((uint32_t)p[8]  << 16) | ((uint32_t)p[12] << 24));
            act->x4[c16 * 4u + 1u] = (int32_t)((uint32_t)p[1] | ((uint32_t)p[5] << 8) | ((uint32_t)p[9]  << 16) | ((uint32_t)p[13] << 24));
            act->x4[c16 * 4u + 2u] = (int32_t)((uint32_t)p[2] | ((uint32_t)p[6] << 8) | ((uint32_t)p[10] << 16) | ((uint32_t)p[14] << 24));
            act->x4[c16 * 4u + 3u] = (int32_t)((uint32_t)p[3] | ((uint32_t)p[7] << 8) | ((uint32_t)p[11] << 16) | ((uint32_t)p[15] << 24));
        }
    }
}

__attribute__((target("avx2,fma")))
static inline void jtq_v9_quant_x_g32_avx2(const float *x, V9Act32 *act, uint32_t cols_pad) {
    uint32_t ng = cols_pad / 32u;
    const __m256 absm = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    const __m256i vmin = _mm256_set1_epi32(-127), vmax = _mm256_set1_epi32(127);
    const __m256i ones16 = _mm256_set1_epi16(1);
    const __m256i perm_pk = _mm256_setr_epi32(0,4,1,5,2,6,3,7);
    int8_t xf[32];
    for (uint32_t g = 0u; g < ng; g++) {
        const float *xp = x + g * 32u;
        __m256 mx = _mm256_setzero_ps();
        for (int i = 0; i < 32; i += 8) mx = _mm256_max_ps(mx, _mm256_and_ps(_mm256_loadu_ps(xp + i), absm));
        __m128 m4 = _mm_max_ps(_mm256_castps256_ps128(mx), _mm256_extractf128_ps(mx, 1));
        m4 = _mm_max_ps(m4, _mm_shuffle_ps(m4, m4, 0x4E));
        m4 = _mm_max_ps(m4, _mm_shuffle_ps(m4, m4, 0xB1));
        float am = _mm_cvtss_f32(m4);
        float d = am * (1.0f / 127.0f), inv = (am > 0.0f) ? (127.0f / am) : 0.0f;
        __m256 vinv = _mm256_set1_ps(inv);
        __m256i i0 = _mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(xp + 0),  vinv)), vmin), vmax);
        __m256i i1 = _mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(xp + 8),  vinv)), vmin), vmax);
        __m256i i2 = _mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(xp + 16), vinv)), vmin), vmax);
        __m256i i3 = _mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(xp + 24), vinv)), vmin), vmax);
        __m256i p01 = _mm256_packs_epi32(i0, i1), p23 = _mm256_packs_epi32(i2, i3);
        __m256i s32 = _mm256_add_epi32(_mm256_madd_epi16(p01, ones16), _mm256_madd_epi16(p23, ones16));
        _mm256_storeu_si256((__m256i *)xf, _mm256_permutevar8x32_epi32(_mm256_packs_epi16(p01, p23), perm_pk));
        __m128i s4 = _mm_add_epi32(_mm256_castsi256_si128(s32), _mm256_extracti128_si256(s32, 1));
        s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, 0x4E));
        s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, 0xB1));
        act->bs32[g] = _mm_cvtsi128_si32(s4);
        act->xd32[g] = d;
        for (uint32_t s = 0u; s < 2u; s++) {
            uint32_t c16 = g * 2u + s;
            const uint8_t *p = (const uint8_t *)(xf + s * 16u);
            act->x4[c16 * 4u + 0u] = (int32_t)((uint32_t)p[0] | ((uint32_t)p[4] << 8) | ((uint32_t)p[8]  << 16) | ((uint32_t)p[12] << 24));
            act->x4[c16 * 4u + 1u] = (int32_t)((uint32_t)p[1] | ((uint32_t)p[5] << 8) | ((uint32_t)p[9]  << 16) | ((uint32_t)p[13] << 24));
            act->x4[c16 * 4u + 2u] = (int32_t)((uint32_t)p[2] | ((uint32_t)p[6] << 8) | ((uint32_t)p[10] << 16) | ((uint32_t)p[14] << 24));
            act->x4[c16 * 4u + 3u] = (int32_t)((uint32_t)p[3] | ((uint32_t)p[7] << 8) | ((uint32_t)p[11] << 16) | ((uint32_t)p[15] << 24));
        }
    }
}

/* ==================== AVX-512 VNNI Tail Range Store & Matvec Kernels ==================== */
__attribute__((target("avx512f,avx512bw,avx512vl")))
static inline void jtq_v9_store_rg_avx512(float *out, uint32_t rg, uint32_t first_row, uint32_t end_row, __m512 acc) {
    uint32_t r0 = rg * 16u;
    if (r0 >= first_row && r0 + 16u <= end_row) {
        _mm512_storeu_ps(out + (r0 - first_row), acc);
    } else {
        float tmp[16];
        _mm512_storeu_ps(tmp, acc);
        uint32_t l0 = (first_row > r0) ? (first_row - r0) : 0u;
        uint32_t l1 = (end_row - r0 < 16u) ? (end_row - r0) : 16u;
        for (uint32_t lr = l0; lr < l1; lr++) out[(r0 + lr) - first_row] = tmp[lr];
    }
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma")))
static inline void jtq_v9_2d16_range_avx512(const V9_2D16_V16 *W, const V9Act *act,
                                            uint32_t first_row, uint32_t end_row, uint32_t cols_pad, float *out) {
    uint32_t nb = cols_pad / 256u;
    uint32_t rg0 = first_row >> 4;
    uint32_t rg1 = (end_row + 15u) >> 4;
    const __m512i ev_u8 = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)JTQ_V9_V16_EV_U8));
    const __m512i od_u8 = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)JTQ_V9_V16_OD_U8));
    const __m512i m0f = _mm512_set1_epi8(0x0F);
    const __m512 inv_s = _mm512_set1_ps(JTQ_V9_V16_INV);
    const int32_t *x4 = act->x4, *bs64 = act->bs64;
    const float *xd64 = act->xd64;

    uint32_t rg = rg0;
    for (; rg + 2u <= rg1; rg += 2u) {
        const V9_2D16_V16 *PA = W + (size_t)rg * nb, *PB = W + (size_t)(rg + 1u) * nb;
        __m512 accA = _mm512_setzero_ps(), accB = _mm512_setzero_ps();
        for (uint32_t b = 0u; b < nb; b++) {
            const V9_2D16_V16 *pa = &PA[b], *pb = &PB[b];
            if (b + 2u < nb) {
                _mm_prefetch((const char *)&PA[b + 2u], _MM_HINT_T0);
                _mm_prefetch((const char *)&PB[b + 2u], _MM_HINT_T0);
            }
            __m512 sumA = _mm512_setzero_ps(), sumB = _mm512_setzero_ps();
            for (int q4 = 0; q4 < 4; q4++) {
                __m512i dtA = _mm512_setzero_si512(), dtB = _mm512_setzero_si512();
                for (int s = 0; s < 4; s++) {
                    int sg = q4 * 4 + s;
                    uint32_t c16 = b * 16u + (uint32_t)sg;
                    __m512i v0 = _mm512_set1_epi32(x4[c16 * 4u + 0u]);
                    __m512i v1 = _mm512_set1_epi32(x4[c16 * 4u + 1u]);
                    __m512i v2 = _mm512_set1_epi32(x4[c16 * 4u + 2u]);
                    __m512i v3 = _mm512_set1_epi32(x4[c16 * 4u + 3u]);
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
                __m512i bias = _mm512_set1_epi32(127 * bs64[g64]);
                __m512 xd = _mm512_set1_ps(xd64[g64]);
                sumA = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(dtA, bias)), xd, sumA);
                sumB = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(dtB, bias)), xd, sumB);
            }
            accA = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)pa->d)), inv_s), sumA, accA);
            accB = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)pb->d)), inv_s), sumB, accB);
        }
        jtq_v9_store_rg_avx512(out, rg + 0u, first_row, end_row, accA);
        jtq_v9_store_rg_avx512(out, rg + 1u, first_row, end_row, accB);
    }
    for (; rg < rg1; rg++) {
        const V9_2D16_V16 *PA = W + (size_t)rg * nb;
        __m512 accA = _mm512_setzero_ps();
        for (uint32_t b = 0u; b < nb; b++) {
            const V9_2D16_V16 *pa = &PA[b];
            __m512 sumA = _mm512_setzero_ps();
            for (int q4 = 0; q4 < 4; q4++) {
                __m512i dtA = _mm512_setzero_si512();
                for (int s = 0; s < 4; s++) {
                    int sg = q4 * 4 + s;
                    uint32_t c16 = b * 16u + (uint32_t)sg;
                    __m512i qA = _mm512_loadu_si512(pa->nib[sg]);
                    __m512i Ae = _mm512_and_si512(qA, m0f), Ao = _mm512_and_si512(_mm512_srli_epi16(qA, 4), m0f);
                    dtA = _mm512_dpbusd_epi32(dtA, _mm512_shuffle_epi8(ev_u8, Ae), _mm512_set1_epi32(x4[c16 * 4u + 0u]));
                    dtA = _mm512_dpbusd_epi32(dtA, _mm512_shuffle_epi8(od_u8, Ae), _mm512_set1_epi32(x4[c16 * 4u + 1u]));
                    dtA = _mm512_dpbusd_epi32(dtA, _mm512_shuffle_epi8(ev_u8, Ao), _mm512_set1_epi32(x4[c16 * 4u + 2u]));
                    dtA = _mm512_dpbusd_epi32(dtA, _mm512_shuffle_epi8(od_u8, Ao), _mm512_set1_epi32(x4[c16 * 4u + 3u]));
                }
                uint32_t g64 = b * 4u + (uint32_t)q4;
                sumA = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(dtA, _mm512_set1_epi32(127 * bs64[g64]))), _mm512_set1_ps(xd64[g64]), sumA);
            }
            accA = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)pa->d)), inv_s), sumA, accA);
        }
        jtq_v9_store_rg_avx512(out, rg, first_row, end_row, accA);
    }
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma")))
static inline void jtq_v9_2d32_range_avx512(const V9_2D32_V16 *W, const V9Act *act,
                                            uint32_t first_row, uint32_t end_row, uint32_t cols_pad, float *out) {
    uint32_t nb = cols_pad / 256u;
    uint32_t rg0 = first_row >> 4;
    uint32_t rg1 = (end_row + 15u) >> 4;
    const __m512i ev_u8 = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)JTQ_V9_V32_EV_U8));
    const __m512i od_u8 = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)JTQ_V9_V32_OD_U8));
    const __m512i v254 = _mm512_set1_epi8((char)254u), m0f = _mm512_set1_epi8(0x0F);
    const __m512 inv_s = _mm512_set1_ps(JTQ_V9_V32_INV);
    const int32_t *x4 = act->x4, *bs64 = act->bs64;
    const float *xd64 = act->xd64;

    uint32_t rg = rg0;
    for (; rg + 2u <= rg1; rg += 2u) {
        const V9_2D32_V16 *PA = W + (size_t)rg * nb, *PB = W + (size_t)(rg + 1u) * nb;
        __m512 accA = _mm512_setzero_ps(), accB = _mm512_setzero_ps();
        for (uint32_t b = 0u; b < nb; b++) {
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
                    int sg = q4 * 4 + s;
                    uint32_t c16 = b * 16u + (uint32_t)sg;
                    __m512i v0 = _mm512_set1_epi32(x4[c16 * 4u + 0u]);
                    __m512i v1 = _mm512_set1_epi32(x4[c16 * 4u + 1u]);
                    __m512i v2 = _mm512_set1_epi32(x4[c16 * 4u + 2u]);
                    __m512i v3 = _mm512_set1_epi32(x4[c16 * 4u + 3u]);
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
                __m512i bias = _mm512_set1_epi32(127 * bs64[g64]);
                __m512 xd = _mm512_set1_ps(xd64[g64]);
                sumA = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(dtA, bias)), xd, sumA);
                sumB = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(dtB, bias)), xd, sumB);
            }
            accA = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)pa->d)), inv_s), sumA, accA);
            accB = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)pb->d)), inv_s), sumB, accB);
        }
        jtq_v9_store_rg_avx512(out, rg + 0u, first_row, end_row, accA);
        jtq_v9_store_rg_avx512(out, rg + 1u, first_row, end_row, accB);
    }
    for (; rg < rg1; rg++) {
        const V9_2D32_V16 *PA = W + (size_t)rg * nb;
        __m512 accA = _mm512_setzero_ps();
        for (uint32_t b = 0u; b < nb; b++) {
            const V9_2D32_V16 *pa = &PA[b];
            __m512 sumA = _mm512_setzero_ps();
            for (int q4 = 0; q4 < 4; q4++) {
                __m512i dtA = _mm512_setzero_si512();
                for (int s = 0; s < 4; s++) {
                    int sg = q4 * 4 + s;
                    uint32_t c16 = b * 16u + (uint32_t)sg;
                    __m512i qA = _mm512_loadu_si512(pa->lo4[sg]);
                    __mmask64 mkAe = (__mmask64)pa->hi_ev[sg], mkAo = (__mmask64)pa->hi_od[sg];
                    __m512i Ae = _mm512_and_si512(qA, m0f), Ao = _mm512_and_si512(_mm512_srli_epi16(qA, 4), m0f);
                    __m512i uA0 = _mm512_shuffle_epi8(ev_u8, Ae); uA0 = _mm512_mask_sub_epi8(uA0, mkAe, v254, uA0);
                    __m512i uA1 = _mm512_shuffle_epi8(od_u8, Ae); uA1 = _mm512_mask_sub_epi8(uA1, mkAe, v254, uA1);
                    __m512i uA2 = _mm512_shuffle_epi8(ev_u8, Ao); uA2 = _mm512_mask_sub_epi8(uA2, mkAo, v254, uA2);
                    __m512i uA3 = _mm512_shuffle_epi8(od_u8, Ao); uA3 = _mm512_mask_sub_epi8(uA3, mkAo, v254, uA3);
                    dtA = _mm512_dpbusd_epi32(dtA, uA0, _mm512_set1_epi32(x4[c16 * 4u + 0u]));
                    dtA = _mm512_dpbusd_epi32(dtA, uA1, _mm512_set1_epi32(x4[c16 * 4u + 1u]));
                    dtA = _mm512_dpbusd_epi32(dtA, uA2, _mm512_set1_epi32(x4[c16 * 4u + 2u]));
                    dtA = _mm512_dpbusd_epi32(dtA, uA3, _mm512_set1_epi32(x4[c16 * 4u + 3u]));
                }
                uint32_t g64 = b * 4u + (uint32_t)q4;
                sumA = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(dtA, _mm512_set1_epi32(127 * bs64[g64]))), _mm512_set1_ps(xd64[g64]), sumA);
            }
            accA = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)pa->d)), inv_s), sumA, accA);
        }
        jtq_v9_store_rg_avx512(out, rg, first_row, end_row, accA);
    }
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma")))
static inline void jtq_v9_4b64_range_avx512(const V9_4B_B64 *W, const V9Act32 *act,
                                            uint32_t first_row, uint32_t end_row, uint32_t cols_pad, float *out) {
    uint32_t nb = cols_pad / 256u;
    uint32_t rg0 = first_row >> 4;
    uint32_t rg1 = (end_row + 15u) >> 4;
    const __m512i m0f = _mm512_set1_epi8(0x0F), mf0 = _mm512_set1_epi8((char)0xF0);
    const __m512 c16inv = _mm512_set1_ps(1.0f / 16.0f);
    const int32_t *x4 = act->x4, *bs32 = act->bs32;
    const float *xd32 = act->xd32;

    uint32_t rg = rg0;
    for (; rg + 2u <= rg1; rg += 2u) {
        const V9_4B_B64 *PA = W + (size_t)rg * nb, *PB = W + (size_t)(rg + 1u) * nb;
        __m512 accA = _mm512_setzero_ps(), accB = _mm512_setzero_ps();
        for (uint32_t b = 0u; b < nb; b++) {
            const V9_4B_B64 *pa = &PA[b], *pb = &PB[b];
            if (b + 1u < nb) {
                _mm_prefetch((const char *)&PA[b + 1u], _MM_HINT_T0);
                _mm_prefetch((const char *)((const uint8_t *)&PA[b + 1u] + 1024), _MM_HINT_T0);
                _mm_prefetch((const char *)&PB[b + 1u], _MM_HINT_T0);
                _mm_prefetch((const char *)((const uint8_t *)&PB[b + 1u] + 1024), _MM_HINT_T0);
            }
            for (int g = 0; g < 4; g++) {
                __m512 slA = _mm512_setzero_ps(), shA = _mm512_setzero_ps(), sbA = _mm512_setzero_ps();
                __m512 slB = _mm512_setzero_ps(), shB = _mm512_setzero_ps(), sbB = _mm512_setzero_ps();
                for (int s = 0; s < 2; s++) {
                    __m512i la = _mm512_setzero_si512(), ha = _mm512_setzero_si512();
                    __m512i lb = _mm512_setzero_si512(), hb = _mm512_setzero_si512();
                    for (int h = 0; h < 2; h++) {
                        int ch = g * 4 + s * 2 + h;
                        uint32_t c16 = b * 16u + (uint32_t)ch;
                        int sg0 = ch * 2, sg1 = sg0 + 1;
                        __m512i v0 = _mm512_set1_epi32(x4[c16 * 4u + 0u]), v1 = _mm512_set1_epi32(x4[c16 * 4u + 1u]);
                        __m512i v2 = _mm512_set1_epi32(x4[c16 * 4u + 2u]), v3 = _mm512_set1_epi32(x4[c16 * 4u + 3u]);
                        __m512i qA0 = _mm512_loadu_si512(pa->qs[sg0]), qA1 = _mm512_loadu_si512(pa->qs[sg1]);
                        __m512i qB0 = _mm512_loadu_si512(pb->qs[sg0]), qB1 = _mm512_loadu_si512(pb->qs[sg1]);
                        la = _mm512_dpbusd_epi32(la, _mm512_and_si512(qA0, m0f), v0);
                        ha = _mm512_dpbusd_epi32(ha, _mm512_and_si512(qA0, mf0), v1);
                        la = _mm512_dpbusd_epi32(la, _mm512_and_si512(qA1, m0f), v2);
                        ha = _mm512_dpbusd_epi32(ha, _mm512_and_si512(qA1, mf0), v3);
                        lb = _mm512_dpbusd_epi32(lb, _mm512_and_si512(qB0, m0f), v0);
                        hb = _mm512_dpbusd_epi32(hb, _mm512_and_si512(qB0, mf0), v1);
                        lb = _mm512_dpbusd_epi32(lb, _mm512_and_si512(qB1, m0f), v2);
                        hb = _mm512_dpbusd_epi32(hb, _mm512_and_si512(qB1, mf0), v3);
                    }
                    uint32_t g32 = b * 8u + (uint32_t)(g * 2 + s);
                    __m512 xd = _mm512_set1_ps(xd32[g32]);
                    __m512 b15 = _mm512_set1_ps((float)(15 * bs32[g32]) * 0.5f);
                    slA = _mm512_fmadd_ps(_mm512_cvtepi32_ps(la), xd, slA);
                    shA = _mm512_fmadd_ps(_mm512_cvtepi32_ps(ha), xd, shA);
                    sbA = _mm512_fmadd_ps(b15, xd, sbA);
                    slB = _mm512_fmadd_ps(_mm512_cvtepi32_ps(lb), xd, slB);
                    shB = _mm512_fmadd_ps(_mm512_cvtepi32_ps(hb), xd, shB);
                    sbB = _mm512_fmadd_ps(b15, xd, sbB);
                }
                accA = _mm512_fmadd_ps(_mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)pa->d[g])),
                                       _mm512_sub_ps(_mm512_fmadd_ps(c16inv, shA, slA), sbA), accA);
                accB = _mm512_fmadd_ps(_mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)pb->d[g])),
                                       _mm512_sub_ps(_mm512_fmadd_ps(c16inv, shB, slB), sbB), accB);
            }
        }
        jtq_v9_store_rg_avx512(out, rg + 0u, first_row, end_row, accA);
        jtq_v9_store_rg_avx512(out, rg + 1u, first_row, end_row, accB);
    }
    for (; rg < rg1; rg++) {
        const V9_4B_B64 *PA = W + (size_t)rg * nb;
        __m512 accA = _mm512_setzero_ps();
        for (uint32_t b = 0u; b < nb; b++) {
            const V9_4B_B64 *pa = &PA[b];
            for (int g = 0; g < 4; g++) {
                __m512 slA = _mm512_setzero_ps(), shA = _mm512_setzero_ps(), sbA = _mm512_setzero_ps();
                for (int s = 0; s < 2; s++) {
                    __m512i la = _mm512_setzero_si512(), ha = _mm512_setzero_si512();
                    for (int h = 0; h < 2; h++) {
                        int ch = g * 4 + s * 2 + h;
                        uint32_t c16 = b * 16u + (uint32_t)ch;
                        int sg0 = ch * 2, sg1 = sg0 + 1;
                        __m512i qA0 = _mm512_loadu_si512(pa->qs[sg0]), qA1 = _mm512_loadu_si512(pa->qs[sg1]);
                        la = _mm512_dpbusd_epi32(la, _mm512_and_si512(qA0, m0f), _mm512_set1_epi32(x4[c16 * 4u + 0u]));
                        ha = _mm512_dpbusd_epi32(ha, _mm512_and_si512(qA0, mf0), _mm512_set1_epi32(x4[c16 * 4u + 1u]));
                        la = _mm512_dpbusd_epi32(la, _mm512_and_si512(qA1, m0f), _mm512_set1_epi32(x4[c16 * 4u + 2u]));
                        ha = _mm512_dpbusd_epi32(ha, _mm512_and_si512(qA1, mf0), _mm512_set1_epi32(x4[c16 * 4u + 3u]));
                    }
                    uint32_t g32 = b * 8u + (uint32_t)(g * 2 + s);
                    __m512 xd = _mm512_set1_ps(xd32[g32]);
                    slA = _mm512_fmadd_ps(_mm512_cvtepi32_ps(la), xd, slA);
                    shA = _mm512_fmadd_ps(_mm512_cvtepi32_ps(ha), xd, shA);
                    sbA = _mm512_fmadd_ps(_mm512_set1_ps((float)(15 * bs32[g32]) * 0.5f), xd, sbA);
                }
                accA = _mm512_fmadd_ps(_mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)pa->d[g])),
                                       _mm512_sub_ps(_mm512_fmadd_ps(c16inv, shA, slA), sbA), accA);
            }
        }
        jtq_v9_store_rg_avx512(out, rg, first_row, end_row, accA);
    }
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma")))
static inline void jtq_v9_5b32_range_avx512(const V9_5B_V16 *W, const V9Act32 *act,
                                            uint32_t first_row, uint32_t end_row, uint32_t cols_pad, float *out) {
    uint32_t nb = cols_pad / 256u;
    uint32_t rg0 = first_row >> 4;
    uint32_t rg1 = (end_row + 15u) >> 4;
    const __m512i m0f = _mm512_set1_epi8(0x0F), v16 = _mm512_set1_epi8(16);
    const __m512 half = _mm512_set1_ps(0.5f);
    const int32_t *x4 = act->x4, *bs32 = act->bs32;
    const float *xd32 = act->xd32;

    uint32_t rg = rg0;
    for (; rg + 2u <= rg1; rg += 2u) {
        const V9_5B_V16 *PA = W + (size_t)rg * nb, *PB = W + (size_t)(rg + 1u) * nb;
        __m512 accA = _mm512_setzero_ps(), accB = _mm512_setzero_ps();
        for (uint32_t b = 0u; b < nb; b++) {
            const V9_5B_V16 *pa = &PA[b], *pb = &PB[b];
            if (b + 1u < nb) {
                _mm_prefetch((const char *)&PA[b + 1u], _MM_HINT_T0);
                _mm_prefetch((const char *)((const uint8_t *)&PA[b + 1u] + 1024), _MM_HINT_T0);
                _mm_prefetch((const char *)&PB[b + 1u], _MM_HINT_T0);
                _mm_prefetch((const char *)((const uint8_t *)&PB[b + 1u] + 1024), _MM_HINT_T0);
            }
            __m512 sumA = _mm512_setzero_ps(), sumB = _mm512_setzero_ps();
            for (uint32_t g32 = 0u; g32 < 8u; g32++) {
                __m512i dtA = _mm512_setzero_si512(), dtB = _mm512_setzero_si512();
                for (int s = 0; s < 2; s++) {
                    uint32_t c16 = b * 16u + g32 * 2u + (uint32_t)s;
                    int sg0 = (int)(g32 * 2u + (uint32_t)s) * 2, sg1 = sg0 + 1;
                    __m512i v0 = _mm512_set1_epi32(x4[c16 * 4u + 0u]), v1 = _mm512_set1_epi32(x4[c16 * 4u + 1u]);
                    __m512i v2 = _mm512_set1_epi32(x4[c16 * 4u + 2u]), v3 = _mm512_set1_epi32(x4[c16 * 4u + 3u]);
                    __m512i qA0 = _mm512_loadu_si512(pa->lo4[sg0]), qA1 = _mm512_loadu_si512(pa->lo4[sg1]);
                    __m512i a0l = _mm512_and_si512(qA0, m0f), a0h = _mm512_and_si512(_mm512_srli_epi16(qA0, 4), m0f);
                    __m512i a1l = _mm512_and_si512(qA1, m0f), a1h = _mm512_and_si512(_mm512_srli_epi16(qA1, 4), m0f);
                    __m512i wA0 = _mm512_mask_add_epi8(a0l, (__mmask64)pa->hi_ev[sg0], a0l, v16);
                    __m512i wA1 = _mm512_mask_add_epi8(a0h, (__mmask64)pa->hi_od[sg0], a0h, v16);
                    __m512i wA2 = _mm512_mask_add_epi8(a1l, (__mmask64)pa->hi_ev[sg1], a1l, v16);
                    __m512i wA3 = _mm512_mask_add_epi8(a1h, (__mmask64)pa->hi_od[sg1], a1h, v16);
                    dtA = _mm512_dpbusd_epi32(dtA, wA0, v0); dtA = _mm512_dpbusd_epi32(dtA, wA1, v1);
                    dtA = _mm512_dpbusd_epi32(dtA, wA2, v2); dtA = _mm512_dpbusd_epi32(dtA, wA3, v3);
                    __m512i qB0 = _mm512_loadu_si512(pb->lo4[sg0]), qB1 = _mm512_loadu_si512(pb->lo4[sg1]);
                    __m512i b0l = _mm512_and_si512(qB0, m0f), b0h = _mm512_and_si512(_mm512_srli_epi16(qB0, 4), m0f);
                    __m512i b1l = _mm512_and_si512(qB1, m0f), b1h = _mm512_and_si512(_mm512_srli_epi16(qB1, 4), m0f);
                    __m512i wB0 = _mm512_mask_add_epi8(b0l, (__mmask64)pb->hi_ev[sg0], b0l, v16);
                    __m512i wB1 = _mm512_mask_add_epi8(b0h, (__mmask64)pb->hi_od[sg0], b0h, v16);
                    __m512i wB2 = _mm512_mask_add_epi8(b1l, (__mmask64)pb->hi_ev[sg1], b1l, v16);
                    __m512i wB3 = _mm512_mask_add_epi8(b1h, (__mmask64)pb->hi_od[sg1], b1h, v16);
                    dtB = _mm512_dpbusd_epi32(dtB, wB0, v0); dtB = _mm512_dpbusd_epi32(dtB, wB1, v1);
                    dtB = _mm512_dpbusd_epi32(dtB, wB2, v2); dtB = _mm512_dpbusd_epi32(dtB, wB3, v3);
                }
                uint32_t ig = b * 8u + g32;
                __m512i b31 = _mm512_set1_epi32(31 * bs32[ig]);
                __m512 xd = _mm512_set1_ps(xd32[ig]);
                sumA = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_slli_epi32(dtA, 1), b31)), xd, sumA);
                sumB = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_slli_epi32(dtB, 1), b31)), xd, sumB);
            }
            accA = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)pa->d)), half), sumA, accA);
            accB = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)pb->d)), half), sumB, accB);
        }
        jtq_v9_store_rg_avx512(out, rg + 0u, first_row, end_row, accA);
        jtq_v9_store_rg_avx512(out, rg + 1u, first_row, end_row, accB);
    }
    for (; rg < rg1; rg++) {
        const V9_5B_V16 *PA = W + (size_t)rg * nb;
        __m512 accA = _mm512_setzero_ps();
        for (uint32_t b = 0u; b < nb; b++) {
            const V9_5B_V16 *pa = &PA[b];
            __m512 sumA = _mm512_setzero_ps();
            for (uint32_t g32 = 0u; g32 < 8u; g32++) {
                __m512i dtA = _mm512_setzero_si512();
                for (int s = 0; s < 2; s++) {
                    uint32_t c16 = b * 16u + g32 * 2u + (uint32_t)s;
                    int sg0 = (int)(g32 * 2u + (uint32_t)s) * 2, sg1 = sg0 + 1;
                    __m512i qA0 = _mm512_loadu_si512(pa->lo4[sg0]), qA1 = _mm512_loadu_si512(pa->lo4[sg1]);
                    __m512i a0l = _mm512_and_si512(qA0, m0f), a0h = _mm512_and_si512(_mm512_srli_epi16(qA0, 4), m0f);
                    __m512i a1l = _mm512_and_si512(qA1, m0f), a1h = _mm512_and_si512(_mm512_srli_epi16(qA1, 4), m0f);
                    __m512i wA0 = _mm512_mask_add_epi8(a0l, (__mmask64)pa->hi_ev[sg0], a0l, v16);
                    __m512i wA1 = _mm512_mask_add_epi8(a0h, (__mmask64)pa->hi_od[sg0], a0h, v16);
                    __m512i wA2 = _mm512_mask_add_epi8(a1l, (__mmask64)pa->hi_ev[sg1], a1l, v16);
                    __m512i wA3 = _mm512_mask_add_epi8(a1h, (__mmask64)pa->hi_od[sg1], a1h, v16);
                    dtA = _mm512_dpbusd_epi32(dtA, wA0, _mm512_set1_epi32(x4[c16 * 4u + 0u]));
                    dtA = _mm512_dpbusd_epi32(dtA, wA1, _mm512_set1_epi32(x4[c16 * 4u + 1u]));
                    dtA = _mm512_dpbusd_epi32(dtA, wA2, _mm512_set1_epi32(x4[c16 * 4u + 2u]));
                    dtA = _mm512_dpbusd_epi32(dtA, wA3, _mm512_set1_epi32(x4[c16 * 4u + 3u]));
                }
                uint32_t ig = b * 8u + g32;
                sumA = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_slli_epi32(dtA, 1), _mm512_set1_epi32(31 * bs32[ig]))),
                                       _mm512_set1_ps(xd32[ig]), sumA);
            }
            accA = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)pa->d)), half), sumA, accA);
        }
        jtq_v9_store_rg_avx512(out, rg, first_row, end_row, accA);
    }
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma")))
static inline void jtq_v9_6bf_range_avx512(const V9_6B_FAST *W, const V9Act32 *act,
                                           uint32_t first_row, uint32_t end_row, uint32_t cols_pad, float *out) {
    uint32_t nb = cols_pad / 256u;
    uint32_t rg0 = first_row >> 4;
    uint32_t rg1 = (end_row + 15u) >> 4;
    const __m512i m0f = _mm512_set1_epi8(0x0F), v16 = _mm512_set1_epi8(16), v32 = _mm512_set1_epi8(32);
    const __m512 half = _mm512_set1_ps(0.5f);
    const int32_t *x4 = act->x4, *bs32 = act->bs32;
    const float *xd32 = act->xd32;

    uint32_t rg = rg0;
    for (; rg + 2u <= rg1; rg += 2u) {
        const V9_6B_FAST *PA = W + (size_t)rg * nb, *PB = W + (size_t)(rg + 1u) * nb;
        __m512 accA = _mm512_setzero_ps(), accB = _mm512_setzero_ps();
        for (uint32_t b = 0u; b < nb; b++) {
            const V9_6B_FAST *pa = &PA[b], *pb = &PB[b];
            if (b + 1u < nb) {
                _mm_prefetch((const char *)&PA[b + 1u], _MM_HINT_T0);
                _mm_prefetch((const char *)((const uint8_t *)&PA[b + 1u] + 1536), _MM_HINT_T0);
                _mm_prefetch((const char *)&PB[b + 1u], _MM_HINT_T0);
                _mm_prefetch((const char *)((const uint8_t *)&PB[b + 1u] + 1536), _MM_HINT_T0);
            }
            __m512 sumA = _mm512_setzero_ps(), sumB = _mm512_setzero_ps();
            for (uint32_t g32 = 0u; g32 < 8u; g32++) {
                __m512i dtA = _mm512_setzero_si512(), dtB = _mm512_setzero_si512();
                for (int s = 0; s < 2; s++) {
                    uint32_t c16 = b * 16u + g32 * 2u + (uint32_t)s;
                    int sg0 = (int)(g32 * 2u + (uint32_t)s) * 2, sg1 = sg0 + 1;
                    __m512i v0 = _mm512_set1_epi32(x4[c16 * 4u + 0u]), v1 = _mm512_set1_epi32(x4[c16 * 4u + 1u]);
                    __m512i v2 = _mm512_set1_epi32(x4[c16 * 4u + 2u]), v3 = _mm512_set1_epi32(x4[c16 * 4u + 3u]);

                    __m512i qA0 = _mm512_loadu_si512(pa->lo4[sg0]), qA1 = _mm512_loadu_si512(pa->lo4[sg1]);
                    __m512i wA0 = _mm512_and_si512(qA0, m0f);
                    wA0 = _mm512_mask_add_epi8(wA0, (__mmask64)pa->b4_ev[sg0], wA0, v16);
                    wA0 = _mm512_mask_add_epi8(wA0, (__mmask64)pa->b5_ev[sg0], wA0, v32);
                    __m512i wA1 = _mm512_and_si512(_mm512_srli_epi16(qA0, 4), m0f);
                    wA1 = _mm512_mask_add_epi8(wA1, (__mmask64)pa->b4_od[sg0], wA1, v16);
                    wA1 = _mm512_mask_add_epi8(wA1, (__mmask64)pa->b5_od[sg0], wA1, v32);
                    __m512i wA2 = _mm512_and_si512(qA1, m0f);
                    wA2 = _mm512_mask_add_epi8(wA2, (__mmask64)pa->b4_ev[sg1], wA2, v16);
                    wA2 = _mm512_mask_add_epi8(wA2, (__mmask64)pa->b5_ev[sg1], wA2, v32);
                    __m512i wA3 = _mm512_and_si512(_mm512_srli_epi16(qA1, 4), m0f);
                    wA3 = _mm512_mask_add_epi8(wA3, (__mmask64)pa->b4_od[sg1], wA3, v16);
                    wA3 = _mm512_mask_add_epi8(wA3, (__mmask64)pa->b5_od[sg1], wA3, v32);
                    dtA = _mm512_dpbusd_epi32(dtA, wA0, v0); dtA = _mm512_dpbusd_epi32(dtA, wA1, v1);
                    dtA = _mm512_dpbusd_epi32(dtA, wA2, v2); dtA = _mm512_dpbusd_epi32(dtA, wA3, v3);

                    __m512i qB0 = _mm512_loadu_si512(pb->lo4[sg0]), qB1 = _mm512_loadu_si512(pb->lo4[sg1]);
                    __m512i wB0 = _mm512_and_si512(qB0, m0f);
                    wB0 = _mm512_mask_add_epi8(wB0, (__mmask64)pb->b4_ev[sg0], wB0, v16);
                    wB0 = _mm512_mask_add_epi8(wB0, (__mmask64)pb->b5_ev[sg0], wB0, v32);
                    __m512i wB1 = _mm512_and_si512(_mm512_srli_epi16(qB0, 4), m0f);
                    wB1 = _mm512_mask_add_epi8(wB1, (__mmask64)pb->b4_od[sg0], wB1, v16);
                    wB1 = _mm512_mask_add_epi8(wB1, (__mmask64)pb->b5_od[sg0], wB1, v32);
                    __m512i wB2 = _mm512_and_si512(qB1, m0f);
                    wB2 = _mm512_mask_add_epi8(wB2, (__mmask64)pb->b4_ev[sg1], wB2, v16);
                    wB2 = _mm512_mask_add_epi8(wB2, (__mmask64)pb->b5_ev[sg1], wB2, v32);
                    __m512i wB3 = _mm512_and_si512(_mm512_srli_epi16(qB1, 4), m0f);
                    wB3 = _mm512_mask_add_epi8(wB3, (__mmask64)pb->b4_od[sg1], wB3, v16);
                    wB3 = _mm512_mask_add_epi8(wB3, (__mmask64)pb->b5_od[sg1], wB3, v32);
                    dtB = _mm512_dpbusd_epi32(dtB, wB0, v0); dtB = _mm512_dpbusd_epi32(dtB, wB1, v1);
                    dtB = _mm512_dpbusd_epi32(dtB, wB2, v2); dtB = _mm512_dpbusd_epi32(dtB, wB3, v3);
                }
                uint32_t ig = b * 8u + g32;
                __m512i b63 = _mm512_set1_epi32(63 * bs32[ig]);
                __m512 xd = _mm512_set1_ps(xd32[ig]);
                sumA = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_slli_epi32(dtA, 1), b63)), xd, sumA);
                sumB = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_slli_epi32(dtB, 1), b63)), xd, sumB);
            }
            accA = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)pa->d)), half), sumA, accA);
            accB = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)pb->d)), half), sumB, accB);
        }
        jtq_v9_store_rg_avx512(out, rg + 0u, first_row, end_row, accA);
        jtq_v9_store_rg_avx512(out, rg + 1u, first_row, end_row, accB);
    }
    for (; rg < rg1; rg++) {
        const V9_6B_FAST *PA = W + (size_t)rg * nb;
        __m512 accA = _mm512_setzero_ps();
        for (uint32_t b = 0u; b < nb; b++) {
            const V9_6B_FAST *pa = &PA[b];
            __m512 sumA = _mm512_setzero_ps();
            for (uint32_t g32 = 0u; g32 < 8u; g32++) {
                __m512i dtA = _mm512_setzero_si512();
                for (int s = 0; s < 2; s++) {
                    uint32_t c16 = b * 16u + g32 * 2u + (uint32_t)s;
                    int sg0 = (int)(g32 * 2u + (uint32_t)s) * 2, sg1 = sg0 + 1;
                    __m512i qA0 = _mm512_loadu_si512(pa->lo4[sg0]), qA1 = _mm512_loadu_si512(pa->lo4[sg1]);
                    __m512i wA0 = _mm512_and_si512(qA0, m0f);
                    wA0 = _mm512_mask_add_epi8(wA0, (__mmask64)pa->b4_ev[sg0], wA0, v16);
                    wA0 = _mm512_mask_add_epi8(wA0, (__mmask64)pa->b5_ev[sg0], wA0, v32);
                    __m512i wA1 = _mm512_and_si512(_mm512_srli_epi16(qA0, 4), m0f);
                    wA1 = _mm512_mask_add_epi8(wA1, (__mmask64)pa->b4_od[sg0], wA1, v16);
                    wA1 = _mm512_mask_add_epi8(wA1, (__mmask64)pa->b5_od[sg0], wA1, v32);
                    __m512i wA2 = _mm512_and_si512(qA1, m0f);
                    wA2 = _mm512_mask_add_epi8(wA2, (__mmask64)pa->b4_ev[sg1], wA2, v16);
                    wA2 = _mm512_mask_add_epi8(wA2, (__mmask64)pa->b5_ev[sg1], wA2, v32);
                    __m512i wA3 = _mm512_and_si512(_mm512_srli_epi16(qA1, 4), m0f);
                    wA3 = _mm512_mask_add_epi8(wA3, (__mmask64)pa->b4_od[sg1], wA3, v16);
                    wA3 = _mm512_mask_add_epi8(wA3, (__mmask64)pa->b5_od[sg1], wA3, v32);
                    dtA = _mm512_dpbusd_epi32(dtA, wA0, _mm512_set1_epi32(x4[c16 * 4u + 0u]));
                    dtA = _mm512_dpbusd_epi32(dtA, wA1, _mm512_set1_epi32(x4[c16 * 4u + 1u]));
                    dtA = _mm512_dpbusd_epi32(dtA, wA2, _mm512_set1_epi32(x4[c16 * 4u + 2u]));
                    dtA = _mm512_dpbusd_epi32(dtA, wA3, _mm512_set1_epi32(x4[c16 * 4u + 3u]));
                }
                uint32_t ig = b * 8u + g32;
                sumA = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_slli_epi32(dtA, 1), _mm512_set1_epi32(63 * bs32[ig]))),
                                       _mm512_set1_ps(xd32[ig]), sumA);
            }
            accA = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)pa->d)), half), sumA, accA);
        }
        jtq_v9_store_rg_avx512(out, rg, first_row, end_row, accA);
    }
}

/* ==================== Fast AVX2/F16C Data-Free Encoders (14B in seconds!) ==================== */
__attribute__((target("avx2,fma,f16c")))
static inline void jtq_v9_encode_rg_4b64_avx2(const float *w_rot, uint32_t rlim, uint32_t cols_pad, V9_4B_B64 *out) {
    uint32_t nb = cols_pad / 256u;
    memset(out, 0, (size_t)nb * sizeof(V9_4B_B64));
    const __m256 absm = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    const __m256 v75 = _mm256_set1_ps(7.5f);
    const __m256i vmin = _mm256_setzero_si256(), vmax = _mm256_set1_epi32(15);
    const __m256i perm_pk = _mm256_setr_epi32(0,4,1,5,2,6,3,7);
    uint8_t qbuf[64];
    for (uint32_t r = 0u; r < rlim; r++) {
        const float *wr = w_rot + (size_t)r * cols_pad;
        for (uint32_t b = 0u; b < nb; b++) {
            const float *wb = wr + (size_t)b * 256u;
            for (int g = 0; g < 4; g++) {
                const float *wg = wb + (uint32_t)g * 64u;
                __m256 mx = _mm256_setzero_ps();
                for (int i = 0; i < 64; i += 8) mx = _mm256_max_ps(mx, _mm256_and_ps(_mm256_loadu_ps(wg + i), absm));
                __m128 m4 = _mm_max_ps(_mm256_castps256_ps128(mx), _mm256_extractf128_ps(mx, 1));
                m4 = _mm_max_ps(m4, _mm_shuffle_ps(m4, m4, 0x4E));
                m4 = _mm_max_ps(m4, _mm_shuffle_ps(m4, m4, 0xB1));
                float am = _mm_cvtss_f32(m4);
                uint16_t dh = jtq_v9_f32_to_f16(am * (1.0f / 7.5f));
                float d = jtq_v9_f16_to_f32(dh);
                float inv = (d > 0.0f) ? (1.0f / d) : 0.0f;
                out[b].d[g][r] = dh;
                __m256 vinv = _mm256_set1_ps(inv);
                for (int i = 0; i < 64; i += 32) {
                    __m256i i0 = _mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(_mm256_fmadd_ps(_mm256_loadu_ps(wg + i + 0),  vinv, v75)), vmin), vmax);
                    __m256i i1 = _mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(_mm256_fmadd_ps(_mm256_loadu_ps(wg + i + 8),  vinv, v75)), vmin), vmax);
                    __m256i i2 = _mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(_mm256_fmadd_ps(_mm256_loadu_ps(wg + i + 16), vinv, v75)), vmin), vmax);
                    __m256i i3 = _mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(_mm256_fmadd_ps(_mm256_loadu_ps(wg + i + 24), vinv, v75)), vmin), vmax);
                    __m256i p01 = _mm256_packs_epi32(i0, i1), p23 = _mm256_packs_epi32(i2, i3);
                    __m256i b8 = _mm256_permutevar8x32_epi32(_mm256_packus_epi16(p01, p23), perm_pk);
                    _mm256_storeu_si256((__m256i *)(qbuf + i), b8);
                }
                for (int s = 0; s < 4; s++) {
                    const uint8_t *qs = qbuf + s * 16;
                    int sg0 = (g * 4 + s) * 2, sg1 = sg0 + 1;
                    for (int t = 0; t < 4; t++) {
                        out[b].qs[sg0][r * 4u + (uint32_t)t] = (uint8_t)(qs[t * 4 + 0] | (qs[t * 4 + 1] << 4));
                        out[b].qs[sg1][r * 4u + (uint32_t)t] = (uint8_t)(qs[t * 4 + 2] | (qs[t * 4 + 3] << 4));
                    }
                }
            }
        }
    }
}

__attribute__((target("avx2,fma,f16c")))
static inline void jtq_v9_encode_rg_6bf_avx2(const float *w_rot, uint32_t rlim, uint32_t cols_pad, V9_6B_FAST *out) {
    uint32_t nb = cols_pad / 256u;
    memset(out, 0, (size_t)nb * sizeof(V9_6B_FAST));
    const __m256 absm = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    const __m256 v315 = _mm256_set1_ps(31.5f);
    const __m256i vmin = _mm256_setzero_si256(), vmax = _mm256_set1_epi32(63);
    const __m256i perm_pk = _mm256_setr_epi32(0,4,1,5,2,6,3,7);
    uint8_t qbuf[256];
    for (uint32_t r = 0u; r < rlim; r++) {
        const float *wr = w_rot + (size_t)r * cols_pad;
        for (uint32_t b = 0u; b < nb; b++) {
            const float *wb = wr + (size_t)b * 256u;
            __m256 mx = _mm256_setzero_ps();
            for (int i = 0; i < 256; i += 8) mx = _mm256_max_ps(mx, _mm256_and_ps(_mm256_loadu_ps(wb + i), absm));
            __m128 m4 = _mm_max_ps(_mm256_castps256_ps128(mx), _mm256_extractf128_ps(mx, 1));
            m4 = _mm_max_ps(m4, _mm_shuffle_ps(m4, m4, 0x4E));
            m4 = _mm_max_ps(m4, _mm_shuffle_ps(m4, m4, 0xB1));
            float am = _mm_cvtss_f32(m4);
            uint16_t dh = jtq_v9_f32_to_f16(am * (1.0f / 31.5f));
            float d = jtq_v9_f16_to_f32(dh);
            float inv = (d > 0.0f) ? (1.0f / d) : 0.0f;
            out[b].d[r] = dh;
            __m256 vinv = _mm256_set1_ps(inv);
            for (int i = 0; i < 256; i += 32) {
                __m256i i0 = _mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(_mm256_fmadd_ps(_mm256_loadu_ps(wb + i + 0),  vinv, v315)), vmin), vmax);
                __m256i i1 = _mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(_mm256_fmadd_ps(_mm256_loadu_ps(wb + i + 8),  vinv, v315)), vmin), vmax);
                __m256i i2 = _mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(_mm256_fmadd_ps(_mm256_loadu_ps(wb + i + 16), vinv, v315)), vmin), vmax);
                __m256i i3 = _mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(_mm256_fmadd_ps(_mm256_loadu_ps(wb + i + 24), vinv, v315)), vmin), vmax);
                __m256i p01 = _mm256_packs_epi32(i0, i1), p23 = _mm256_packs_epi32(i2, i3);
                _mm256_storeu_si256((__m256i *)(qbuf + i), _mm256_permutevar8x32_epi32(_mm256_packus_epi16(p01, p23), perm_pk));
            }
            for (int sg16 = 0; sg16 < 16; sg16++) {
                const uint8_t *qs = qbuf + sg16 * 16;
                int sg0 = sg16 * 2, sg1 = sg0 + 1;
                for (int t = 0; t < 4; t++) {
                    uint32_t bit = r * 4u + (uint32_t)t;
                    uint8_t q0 = qs[t * 4 + 0], q1 = qs[t * 4 + 1], q2 = qs[t * 4 + 2], q3 = qs[t * 4 + 3];
                    out[b].lo4[sg0][bit] = (uint8_t)((q0 & 15u) | ((q1 & 15u) << 4));
                    out[b].lo4[sg1][bit] = (uint8_t)((q2 & 15u) | ((q3 & 15u) << 4));
                    if (q0 & 16u) out[b].b4_ev[sg0] |= (1ULL << bit);
                    if (q1 & 16u) out[b].b4_od[sg0] |= (1ULL << bit);
                    if (q2 & 16u) out[b].b4_ev[sg1] |= (1ULL << bit);
                    if (q3 & 16u) out[b].b4_od[sg1] |= (1ULL << bit);
                    if (q0 & 32u) out[b].b5_ev[sg0] |= (1ULL << bit);
                    if (q1 & 32u) out[b].b5_od[sg0] |= (1ULL << bit);
                    if (q2 & 32u) out[b].b5_ev[sg1] |= (1ULL << bit);
                    if (q3 & 32u) out[b].b5_od[sg1] |= (1ULL << bit);
                }
            }
        }
    }
}

__attribute__((target("avx2,fma,f16c")))
static inline void jtq_v9_encode_rg_2d32_avx2(const float *w_rot, uint32_t rlim, uint32_t cols_pad, V9_2D32_V16 *out) {
    uint32_t nb = cols_pad / 256u;
    memset(out, 0, (size_t)nb * sizeof(V9_2D32_V16));
    float cx[16], cy[16], cn2[16];
    for (int k = 0; k < 16; k++) {
        cx[k] = (float)JTQ_V9_V32_Q8[k][0] * JTQ_V9_V32_INV;
        cy[k] = (float)JTQ_V9_V32_Q8[k][1] * JTQ_V9_V32_INV;
        cn2[k] = 0.5f * (cx[k] * cx[k] + cy[k] * cy[k]);
    }
    const __m256 absm = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    const __m256 zero = _mm256_setzero_ps();
    for (uint32_t r = 0u; r < rlim; r++) {
        const float *wr = w_rot + (size_t)r * cols_pad;
        for (uint32_t b = 0u; b < nb; b++) {
            const float *wb = wr + (size_t)b * 256u;
            __m256 vs2 = _mm256_setzero_ps();
            for (uint32_t j = 0u; j < 256u; j += 8u) {
                __m256 vw = _mm256_loadu_ps(wb + j);
                vs2 = _mm256_fmadd_ps(vw, vw, vs2);
            }
            __m128 s4 = _mm_add_ps(_mm256_castps256_ps128(vs2), _mm256_extractf128_ps(vs2, 1));
            s4 = _mm_add_ps(s4, _mm_shuffle_ps(s4, s4, 0x4E));
            s4 = _mm_add_ps(s4, _mm_shuffle_ps(s4, s4, 0xB1));
            float rms = sqrtf(_mm_cvtss_f32(s4) * (1.0f / 256.0f));
            /* Pre-deinterleave 128 pairs into ev[128], od[128] using SIMD */
            float ev[128], od[128];
            for (uint32_t p = 0u; p < 128u; p += 8u) {
                __m256 v0 = _mm256_loadu_ps(wb + p * 2u + 0u);
                __m256 v1 = _mm256_loadu_ps(wb + p * 2u + 8u);
                __m256 e_tmp = _mm256_shuffle_ps(v0, v1, 0x88); /* 0,2,8,10, 4,6,12,14? lane-local! */
                __m256 o_tmp = _mm256_shuffle_ps(v0, v1, 0xDD);
                __m256 evv = _mm256_permutevar8x32_ps(e_tmp, _mm256_setr_epi32(0,1,4,5,2,3,6,7));
                __m256 odv = _mm256_permutevar8x32_ps(o_tmp, _mm256_setr_epi32(0,1,4,5,2,3,6,7));
                _mm256_storeu_ps(ev + p, evv);
                _mm256_storeu_ps(od + p, odv);
            }
            static const float mults[3] = { 0.92f, 1.00f, 1.08f };
            uint16_t dh = 0u;
            float best_d = 0.0f;
            if (rms > 0.0f) {
                double best_err = 1e30;
                for (int mi = 0; mi < 3; mi++) {
                    uint16_t th = jtq_v9_f32_to_f16(rms * mults[mi]);
                    float td = jtq_v9_f16_to_f32(th);
                    if (td <= 0.0f) continue;
                    __m256 esum = _mm256_setzero_ps();
                    for (uint32_t p = 0u; p < 128u; p += 8u) {
                        __m256 we = _mm256_loadu_ps(ev + p);
                        __m256 wo = _mm256_loadu_ps(od + p);
                        __m256 best_sc = _mm256_set1_ps(-1e30f);
                        __m256 bqx = zero, bqy = zero;
                        for (int k = 0; k < 16; k++) {
                            __m256 vcx = _mm256_set1_ps(cx[k]), vcy = _mm256_set1_ps(cy[k]);
                            __m256 dp = _mm256_fmadd_ps(we, vcx, _mm256_mul_ps(wo, vcy));
                            __m256 sc = _mm256_sub_ps(_mm256_and_ps(dp, absm), _mm256_set1_ps(td * cn2[k]));
                            __m256 gt = _mm256_cmp_ps(sc, best_sc, _CMP_GT_OQ);
                            best_sc = _mm256_max_ps(best_sc, sc);
                            __m256 neg = _mm256_cmp_ps(dp, zero, _CMP_LT_OQ);
                            __m256 sx = _mm256_set1_ps(td * cx[k]);
                            __m256 sy = _mm256_set1_ps(td * cy[k]);
                            __m256 sign_b = _mm256_and_ps(neg, _mm256_castsi256_ps(_mm256_set1_epi32((int)0x80000000u)));
                            sx = _mm256_xor_ps(sx, sign_b);
                            sy = _mm256_xor_ps(sy, sign_b);
                            bqx = _mm256_blendv_ps(bqx, sx, gt);
                            bqy = _mm256_blendv_ps(bqy, sy, gt);
                        }
                        __m256 de = _mm256_sub_ps(we, bqx);
                        __m256 do_ = _mm256_sub_ps(wo, bqy);
                        esum = _mm256_fmadd_ps(de, de, esum);
                        esum = _mm256_fmadd_ps(do_, do_, esum);
                    }
                    __m128 e4 = _mm_add_ps(_mm256_castps256_ps128(esum), _mm256_extractf128_ps(esum, 1));
                    e4 = _mm_add_ps(e4, _mm_shuffle_ps(e4, e4, 0x4E));
                    e4 = _mm_add_ps(e4, _mm_shuffle_ps(e4, e4, 0xB1));
                    double err = (double)_mm_cvtss_f32(e4);
                    if (err < best_err) { best_err = err; dh = th; best_d = td; }
                }
            }
            out[b].d[r] = dh;
            uint8_t cd[128], sg[128];
            if (best_d > 0.0f) {
                for (uint32_t p = 0u; p < 128u; p += 8u) {
                    __m256 we = _mm256_loadu_ps(ev + p);
                    __m256 wo = _mm256_loadu_ps(od + p);
                    __m256 best_sc = _mm256_set1_ps(-1e30f);
                    __m256i bk = _mm256_setzero_si256(), bneg = _mm256_setzero_si256();
                    for (int k = 0; k < 16; k++) {
                        __m256 dp = _mm256_fmadd_ps(we, _mm256_set1_ps(cx[k]), _mm256_mul_ps(wo, _mm256_set1_ps(cy[k])));
                        __m256 sc = _mm256_sub_ps(_mm256_and_ps(dp, absm), _mm256_set1_ps(best_d * cn2[k]));
                        __m256i gt = _mm256_castps_si256(_mm256_cmp_ps(sc, best_sc, _CMP_GT_OQ));
                        best_sc = _mm256_max_ps(best_sc, sc);
                        __m256i neg = _mm256_castps_si256(_mm256_cmp_ps(dp, zero, _CMP_LT_OQ));
                        bk = _mm256_blendv_epi8(bk, _mm256_set1_epi32(k), gt);
                        bneg = _mm256_blendv_epi8(bneg, neg, gt);
                    }
                    int32_t karr[8], narr[8];
                    _mm256_storeu_si256((__m256i *)karr, bk);
                    _mm256_storeu_si256((__m256i *)narr, bneg);
                    for (int z = 0; z < 8; z++) {
                        cd[p + (uint32_t)z] = (uint8_t)karr[z];
                        sg[p + (uint32_t)z] = narr[z] ? 1u : 0u;
                    }
                }
            } else {
                memset(cd, 0, sizeof(cd));
                memset(sg, 0, sizeof(sg));
            }
            for (int sg_i = 0; sg_i < 16; sg_i++) {
                for (int t = 0; t < 4; t++) {
                    uint32_t bit = r * 4u + (uint32_t)t;
                    uint32_t pi0 = (uint32_t)sg_i * 8u + (uint32_t)t * 2u;
                    uint32_t pi1 = pi0 + 1u;
                    out[b].lo4[sg_i][bit] = (uint8_t)(cd[pi0] | (cd[pi1] << 4));
                    if (sg[pi0]) out[b].hi_ev[sg_i] |= (1ULL << bit);
                    if (sg[pi1]) out[b].hi_od[sg_i] |= (1ULL << bit);
                }
            }
        }
    }
}

#endif /* JTQ_V9_HAS_X86_SIMD */

/* ==================== Unified Cross-Platform v9 API ==================== */
static inline void jtq_v9_cross_rht_fwd(float *v, float *tmp, uint32_t cols_pad) {
#if JTQ_V9_HAS_X86_SIMD
    if (jtq_v9_cpu_has_avx512()) { jtq_v9_cross_rht_fwd_avx512(v, tmp, cols_pad); return; }
    if (jtq_v9_cpu_has_avx2())   { jtq_v9_cross_rht_fwd_avx2(v, tmp, cols_pad);   return; }
#endif
    jtq_v9_cross_rht_fwd_portable(v, tmp, cols_pad);
}

static inline void jtq_v9_quant_x_g64(const float *x, V9Act *act, uint32_t cols_pad) {
#if JTQ_V9_HAS_X86_SIMD
    if (jtq_v9_cpu_has_avx2()) { jtq_v9_quant_x_g64_avx2(x, act, cols_pad); return; }
#endif
    jtq_v9_quant_x_g64_portable(x, act, cols_pad);
}

static inline void jtq_v9_quant_x_g32(const float *x, V9Act32 *act, uint32_t cols_pad) {
#if JTQ_V9_HAS_X86_SIMD
    if (jtq_v9_cpu_has_avx2()) { jtq_v9_quant_x_g32_avx2(x, act, cols_pad); return; }
#endif
    jtq_v9_quant_x_g32_portable(x, act, cols_pad);
}

/* Encode 1 row-group (1..16 rows x cols FP32) -> out_rg.
 * Caller provides w_rot[16 * cols_pad] & tmp[cols_pad]. */
static inline void jtq_v9_encode_row_group(uint32_t flags, const float *w_src, uint32_t rlim,
                                           uint32_t cols, uint32_t cols_pad,
                                           float *w_rot, float *tmp, void *out_rg) {
    for (uint32_t r = 0u; r < rlim; r++) {
        float *dst = w_rot + (size_t)r * cols_pad;
        memcpy(dst, w_src + (size_t)r * cols, (size_t)cols * sizeof(float));
        if (cols_pad > cols) memset(dst + cols, 0, (size_t)(cols_pad - cols) * sizeof(float));
        if (flags & JTQ2_FLAG_V9_CRHT) jtq_v9_cross_rht_fwd(dst, tmp, cols_pad);
    }
    if (flags & JTQ2_FLAG_V9_2D16) {
        jtq_v9_encode_rg_2d16_portable(w_rot, rlim, cols_pad, (V9_2D16_V16 *)out_rg);
    } else if (flags & JTQ2_FLAG_V9_2D32) {
#if JTQ_V9_HAS_X86_SIMD
        if (jtq_v9_cpu_has_avx2()) { jtq_v9_encode_rg_2d32_avx2(w_rot, rlim, cols_pad, (V9_2D32_V16 *)out_rg); return; }
#endif
        jtq_v9_encode_rg_2d32_portable(w_rot, rlim, cols_pad, (V9_2D32_V16 *)out_rg);
    } else if (flags & JTQ2_FLAG_V9_4B64) {
#if JTQ_V9_HAS_X86_SIMD
        if (jtq_v9_cpu_has_avx2()) { jtq_v9_encode_rg_4b64_avx2(w_rot, rlim, cols_pad, (V9_4B_B64 *)out_rg); return; }
#endif
        jtq_v9_encode_rg_4b64_portable(w_rot, rlim, cols_pad, (V9_4B_B64 *)out_rg);
    } else if (flags & JTQ2_FLAG_V9_5B32) {
        jtq_v9_encode_rg_5b32_portable(w_rot, rlim, cols_pad, (V9_5B_V16 *)out_rg);
    } else if (flags & JTQ2_FLAG_V9_6BF) {
#if JTQ_V9_HAS_X86_SIMD
        if (jtq_v9_cpu_has_avx2()) { jtq_v9_encode_rg_6bf_avx2(w_rot, rlim, cols_pad, (V9_6B_FAST *)out_rg); return; }
#endif
        jtq_v9_encode_rg_6bf_portable(w_rot, rlim, cols_pad, (V9_6B_FAST *)out_rg);
    }
}

/* Range matvec on ALREADY prepared V9Act / V9Act32 activations (zero per-thread alloc!). */
static inline void jtq_v9_matvec_range_act(uint32_t flags, const void *blob,
                                           const void *act_ptr,
                                           uint32_t first_row, uint32_t end_row,
                                           uint32_t cols_pad, float *out) {
#if JTQ_V9_HAS_X86_SIMD
    if (jtq_v9_cpu_has_avx512()) {
        if (flags & JTQ2_FLAG_V9_2D16) { jtq_v9_2d16_range_avx512((const V9_2D16_V16 *)blob, (const V9Act *)act_ptr, first_row, end_row, cols_pad, out); return; }
        if (flags & JTQ2_FLAG_V9_2D32) { jtq_v9_2d32_range_avx512((const V9_2D32_V16 *)blob, (const V9Act *)act_ptr, first_row, end_row, cols_pad, out); return; }
        if (flags & JTQ2_FLAG_V9_4B64) { jtq_v9_4b64_range_avx512((const V9_4B_B64 *)blob,   (const V9Act32 *)act_ptr, first_row, end_row, cols_pad, out); return; }
        if (flags & JTQ2_FLAG_V9_5B32) { jtq_v9_5b32_range_avx512((const V9_5B_V16 *)blob,   (const V9Act32 *)act_ptr, first_row, end_row, cols_pad, out); return; }
        if (flags & JTQ2_FLAG_V9_6BF)  { jtq_v9_6bf_range_avx512 ((const V9_6B_FAST *)blob,  (const V9Act32 *)act_ptr, first_row, end_row, cols_pad, out); return; }
    }
#endif
    if (flags & JTQ2_FLAG_V9_2D16) { jtq_v9_2d16_range_portable((const V9_2D16_V16 *)blob, (const V9Act *)act_ptr, first_row, end_row, cols_pad, out); return; }
    if (flags & JTQ2_FLAG_V9_2D32) { jtq_v9_2d32_range_portable((const V9_2D32_V16 *)blob, (const V9Act *)act_ptr, first_row, end_row, cols_pad, out); return; }
    if (flags & JTQ2_FLAG_V9_4B64) { jtq_v9_4b64_range_portable((const V9_4B_B64 *)blob,   (const V9Act32 *)act_ptr, first_row, end_row, cols_pad, out); return; }
    if (flags & JTQ2_FLAG_V9_5B32) { jtq_v9_5b32_range_portable((const V9_5B_V16 *)blob,   (const V9Act32 *)act_ptr, first_row, end_row, cols_pad, out); return; }
    if (flags & JTQ2_FLAG_V9_6BF)  { jtq_v9_6bf_range_portable ((const V9_6B_FAST *)blob,  (const V9Act32 *)act_ptr, first_row, end_row, cols_pad, out); return; }
}

/* Convenience full single-vector matvec (allocates on stack for cols_pad <= 4096). */
static inline int jtq_v9_matvec_range(uint32_t flags, const void *blob,
                                      uint32_t first_row, uint32_t count,
                                      uint32_t cols, uint32_t cols_pad,
                                      const float *x, float *out) {
    if (count == 0u) return 0;
    float stk_xr[4096], stk_tmp[4096], stk_xd[128];
    int32_t stk_x4[1024], stk_bs[128];
    int heap = (cols_pad > 4096u);
    float *xr = heap ? (float *)malloc((size_t)cols_pad * sizeof(float)) : stk_xr;
    float *tmp = heap ? (float *)malloc((size_t)cols_pad * sizeof(float)) : stk_tmp;
    int32_t *x4 = heap ? (int32_t *)malloc((size_t)(cols_pad / 4u) * sizeof(int32_t)) : stk_x4;
    int32_t *bs = heap ? (int32_t *)malloc((size_t)(cols_pad / 32u) * sizeof(int32_t)) : stk_bs;
    float *xd = heap ? (float *)malloc((size_t)(cols_pad / 32u) * sizeof(float)) : stk_xd;
    if (!xr || !tmp || !x4 || !bs || !xd) {
        if (heap) { free(xr); free(tmp); free(x4); free(bs); free(xd); }
        return -1;
    }
    memcpy(xr, x, (size_t)cols * sizeof(float));
    if (cols_pad > cols) memset(xr + cols, 0, (size_t)(cols_pad - cols) * sizeof(float));
    if (flags & JTQ2_FLAG_V9_CRHT) jtq_v9_cross_rht_fwd(xr, tmp, cols_pad);

    if (jtq_v9_uses_g32(flags)) {
        V9Act32 a32; a32.x4 = x4; a32.bs32 = bs; a32.xd32 = xd;
        jtq_v9_quant_x_g32(xr, &a32, cols_pad);
        jtq_v9_matvec_range_act(flags, blob, &a32, first_row, first_row + count, cols_pad, out);
    } else {
        V9Act a64; a64.x4 = x4; a64.bs64 = bs; a64.xd64 = xd;
        jtq_v9_quant_x_g64(xr, &a64, cols_pad);
        jtq_v9_matvec_range_act(flags, blob, &a64, first_row, first_row + count, cols_pad, out);
    }
    if (heap) { free(xr); free(tmp); free(x4); free(bs); free(xd); }
    return 0;
}

#ifdef __cplusplus
}
#endif

#endif /* JQUANT_V9_SIMD_H */
