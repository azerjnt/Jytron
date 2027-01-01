/*
 * jquant_v11_simd.h — AVX-512 VNNI / AVX2+FMA+F16C / Portable Unified R16C4 Engine
 * ====================================================================================
 * Processes ALL 16 rows simultaneously on AVX-512 VNNI (dpbusd) and 2x8 rows on AVX2
 * (maddubs + madd) with ZERO inner-loop horizontal sums and 100% cache-line utilization.
 * Covers all 7 R16C4 formats: 2Q, 2D16, 2D32, 3B64, 4B64, 5B32, 6BF.
 *
 * GCC-10 / manylinux2014 clean (uses ../jy_cpuid.h via jquant_v10_simd.h, zero avx512vbmi).
 */
#ifndef JQUANT_V11_SIMD_H
#define JQUANT_V11_SIMD_H

#include "jquant_v11.h"
#include "jquant_v10_simd.h"

#ifdef __cplusplus
extern "C" {
#endif

#if JTQ_V10_HAS_X86_SIMD

/* ==================== AVX2 Prepare Act ==================== */
__attribute__((target("avx2,fma,f16c")))
static inline void jtq_v11_prepare_act_avx2(const float *xr, uint32_t cols_pad, uint32_t flags, V11Act *act) {
    uint32_t nb64 = cols_pad / 64u;
    int need_2d = (flags & (JTQ2_FLAG_V10_2D16 | JTQ2_FLAG_V10_2D32)) != 0u;
    const __m256i v_abs_mask = _mm256_set1_epi32(0x7FFFFFFF);
    const __m256i v_zero = _mm256_setzero_si256();
    const __m256i v_max127 = _mm256_set1_epi32(127);
    const __m256i v_min127 = _mm256_set1_epi32(-127);
    const __m256i v_one = _mm256_set1_epi8(1);
    const __m256i v_pack_perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    const __m256i v_2d_shuf = _mm256_setr_epi8(
        0, 4, 8, 12,  1, 5, 9, 13,  2, 6, 10, 14,  3, 7, 11, 15,
        0, 4, 8, 12,  1, 5, 9, 13,  2, 6, 10, 14,  3, 7, 11, 15
    );
    for (uint32_t g = 0u; g < nb64; g++) {
        const float *xp = xr + (size_t)g * 64u;
        __m256 mx = _mm256_setzero_ps();
        for (int k = 0; k < 64; k += 8) {
            __m256 v = _mm256_castsi256_ps(_mm256_and_si256(_mm256_castps_si256(_mm256_loadu_ps(xp + k)), v_abs_mask));
            mx = _mm256_max_ps(mx, v);
        }
        __m128 m4 = _mm_max_ps(_mm256_castps256_ps128(mx), _mm256_extractf128_ps(mx, 1));
        m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
        m4 = _mm_max_ss(m4, _mm_shuffle_ps(m4, m4, 0x55));
        float amax = _mm_cvtss_f32(m4);
        act->xd64[g] = amax / 127.0f;
        float id = (amax > 1e-30f) ? (127.0f / amax) : 0.0f;
        __m256 vid = _mm256_set1_ps(id);
        __m256i qlo = v_zero;
        __m256i qhi = v_zero;
        for (int half = 0; half < 2; half++) {
            const float *hp = xp + half * 32;
            __m256i i0 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(hp + 0), vid));
            __m256i i1 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(hp + 8), vid));
            __m256i i2 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(hp + 16), vid));
            __m256i i3 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(hp + 24), vid));
            i0 = _mm256_max_epi32(v_min127, _mm256_min_epi32(v_max127, i0));
            i1 = _mm256_max_epi32(v_min127, _mm256_min_epi32(v_max127, i1));
            i2 = _mm256_max_epi32(v_min127, _mm256_min_epi32(v_max127, i2));
            i3 = _mm256_max_epi32(v_min127, _mm256_min_epi32(v_max127, i3));
            __m256i p01 = _mm256_packs_epi32(i0, i1);
            __m256i p23 = _mm256_packs_epi32(i2, i3);
            __m256i p8 = _mm256_packs_epi16(p01, p23);
            p8 = _mm256_permutevar8x32_epi32(p8, v_pack_perm);
            if (half == 0) qlo = p8;
            else qhi = p8;
        }
        __m256i s0 = _mm256_maddubs_epi16(v_one, qlo);
        __m256i s1 = _mm256_maddubs_epi16(v_one, qhi);
        __m256i sad = _mm256_madd_epi16(_mm256_add_epi16(s0, s1), _mm256_set1_epi16(1));
        act->bs64[g] = jtq_v10_hsum_i32_256(sad);
        if (!need_2d) {
            _mm256_storeu_si256((__m256i *)(act->xq4 + (size_t)g * 16u + 0u), qlo);
            _mm256_storeu_si256((__m256i *)(act->xq4 + (size_t)g * 16u + 8u), qhi);
        } else {
            _mm256_storeu_si256((__m256i *)(act->x2d + (size_t)g * 16u + 0u), _mm256_shuffle_epi8(qlo, v_2d_shuf));
            _mm256_storeu_si256((__m256i *)(act->x2d + (size_t)g * 16u + 8u), _mm256_shuffle_epi8(qhi, v_2d_shuf));
        }
    }
}

/* ==================== AVX-512 VNNI R16C4 Kernels (16 rows/load, 0 horizontal sums) ==================== */
__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,fma")))
static inline void jtq_v11_2q_range_avx512(const V11_2Q_T *blob, const V11Act *act,
                                           uint32_t first_row, uint32_t end_row, uint32_t cols_pad, float *out) {
    uint32_t n_tpg = cols_pad / 256u;
    uint32_t rg_b = first_row >> 4, rg_e = (end_row + 15u) >> 4;
    const __m512i v_m3 = _mm512_set1_epi32(0x03030303);
    const __m512i v_lut = _mm512_broadcast_i32x4(_mm_setr_epi8(
        (char)1, (char)90, (char)166, (char)254, 0,0,0,0, 0,0,0,0, 0,0,0,0
    ));
    const __m512 v_inv = _mm512_set1_ps(JTQ_V10_2Q_INV);
    for (uint32_t rg = rg_b; rg < rg_e; rg++) {
        uint32_t rb = (rg == rg_b) ? (first_row & 15u) : 0u;
        uint32_t re = (rg + 1u == rg_e && (end_row & 15u)) ? (end_row & 15u) : 16u;
        __m512 f_acc = _mm512_setzero_ps();
        const V11_2Q_T *tp_row = blob + (size_t)rg * n_tpg;
        for (uint32_t tp = 0u; tp < n_tpg; tp++) {
            const V11_2Q_T *t = tp_row + tp;
            for (int g64 = 0; g64 < 4; g64++) {
                uint32_t gi = tp * 4u + (uint32_t)g64;
                const int32_t *xp = act->xq4 + (size_t)gi * 16u;
                __m512i acc = _mm512_setzero_si512();
                for (int cg = 0; cg < 4; cg++) {
                    __m512i pk = _mm512_loadu_si512(t->qs[g64][cg]);
                    __m512i i0 = _mm512_and_si512(pk, v_m3);
                    __m512i i1 = _mm512_and_si512(_mm512_srli_epi32(pk, 2), v_m3);
                    __m512i i2 = _mm512_and_si512(_mm512_srli_epi32(pk, 4), v_m3);
                    __m512i i3 = _mm512_and_si512(_mm512_srli_epi32(pk, 6), v_m3);
                    acc = _mm512_dpbusd_epi32(acc, _mm512_shuffle_epi8(v_lut, i0), _mm512_set1_epi32(xp[cg * 4 + 0]));
                    acc = _mm512_dpbusd_epi32(acc, _mm512_shuffle_epi8(v_lut, i1), _mm512_set1_epi32(xp[cg * 4 + 1]));
                    acc = _mm512_dpbusd_epi32(acc, _mm512_shuffle_epi8(v_lut, i2), _mm512_set1_epi32(xp[cg * 4 + 2]));
                    acc = _mm512_dpbusd_epi32(acc, _mm512_shuffle_epi8(v_lut, i3), _mm512_set1_epi32(xp[cg * 4 + 3]));
                }
                acc = _mm512_sub_epi32(acc, _mm512_set1_epi32(127 * act->bs64[gi]));
                __m512 d_vec = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)t->d[g64]));
                __m512 sc = _mm512_mul_ps(d_vec, _mm512_mul_ps(v_inv, _mm512_set1_ps(act->xd64[gi])));
                f_acc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(acc), sc, f_acc);
            }
        }
        float tmp[16];
        _mm512_storeu_ps(tmp, f_acc);
        uint32_t row_base = rg * 16u;
        for (uint32_t r = rb; r < re; r++) out[(row_base + r) - first_row] = tmp[r];
    }
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,fma")))
static inline void jtq_v11_2d16_range_avx512(const V11_2D16_T *blob, const V11Act *act,
                                             uint32_t first_row, uint32_t end_row, uint32_t cols_pad, float *out) {
    uint32_t n_tpg = cols_pad / 256u;
    uint32_t rg_b = first_row >> 4, rg_e = (end_row + 15u) >> 4;
    const __m512i v_m15 = _mm512_set1_epi32(0x0F0F0F0F);
    const __m512i v_ev = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)JTQ_V10_V16_EV_U8));
    const __m512i v_od = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)JTQ_V10_V16_OD_U8));
    const __m512 v_inv = _mm512_set1_ps(JTQ_V10_V16_INV);
    for (uint32_t rg = rg_b; rg < rg_e; rg++) {
        uint32_t rb = (rg == rg_b) ? (first_row & 15u) : 0u;
        uint32_t re = (rg + 1u == rg_e && (end_row & 15u)) ? (end_row & 15u) : 16u;
        __m512 f_acc = _mm512_setzero_ps();
        const V11_2D16_T *tp_row = blob + (size_t)rg * n_tpg;
        for (uint32_t tp = 0u; tp < n_tpg; tp++) {
            const V11_2D16_T *t = tp_row + tp;
            __m512 d_tile = _mm512_mul_ps(_mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)t->d)), v_inv);
            for (int g64 = 0; g64 < 4; g64++) {
                uint32_t gi = tp * 4u + (uint32_t)g64;
                __m512i acc = _mm512_setzero_si512();
                for (int sub = 0; sub < 4; sub++) {
                    int cg = g64 * 4 + sub;
                    __m512i pk = _mm512_loadu_si512(t->lo4[cg]);
                    __m512i lo = _mm512_and_si512(pk, v_m15);
                    __m512i hi = _mm512_and_si512(_mm512_srli_epi32(pk, 4), v_m15);
                    const int32_t *x4 = act->x2d + ((size_t)tp * 16u + (size_t)cg) * 4u;
                    acc = _mm512_dpbusd_epi32(acc, _mm512_shuffle_epi8(v_ev, lo), _mm512_set1_epi32(x4[0]));
                    acc = _mm512_dpbusd_epi32(acc, _mm512_shuffle_epi8(v_od, lo), _mm512_set1_epi32(x4[1]));
                    acc = _mm512_dpbusd_epi32(acc, _mm512_shuffle_epi8(v_ev, hi), _mm512_set1_epi32(x4[2]));
                    acc = _mm512_dpbusd_epi32(acc, _mm512_shuffle_epi8(v_od, hi), _mm512_set1_epi32(x4[3]));
                }
                acc = _mm512_sub_epi32(acc, _mm512_set1_epi32(127 * act->bs64[gi]));
                __m512 sc = _mm512_mul_ps(d_tile, _mm512_set1_ps(act->xd64[gi]));
                f_acc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(acc), sc, f_acc);
            }
        }
        float tmp[16];
        _mm512_storeu_ps(tmp, f_acc);
        uint32_t row_base = rg * 16u;
        for (uint32_t r = rb; r < re; r++) out[(row_base + r) - first_row] = tmp[r];
    }
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,fma")))
static inline void jtq_v11_2d32_range_avx512(const V11_2D32_T *blob, const V11Act *act,
                                             uint32_t first_row, uint32_t end_row, uint32_t cols_pad, float *out) {
    uint32_t n_tpg = cols_pad / 256u;
    uint32_t rg_b = first_row >> 4, rg_e = (end_row + 15u) >> 4;
    const __m512i v_m15 = _mm512_set1_epi32(0x0F0F0F0F);
    const __m512i v_ev = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)JTQ_V10_V32_EV_S8));
    const __m512i v_od = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)JTQ_V10_V32_OD_S8));
    const __m512i v_rep = _mm512_set1_epi32(0x01010101);
    const __m512i v_msk_lo = _mm512_set1_epi32(0x08040201);
    const __m512i v_msk_hi = _mm512_set1_epi32((int)0x80402010u);
    const __m512i v_zero = _mm512_setzero_si512();
    const __m512i v_x80 = _mm512_set1_epi8((char)0x80u);
    const __m512 v_inv = _mm512_set1_ps(JTQ_V10_V32_INV);
    for (uint32_t rg = rg_b; rg < rg_e; rg++) {
        uint32_t rb = (rg == rg_b) ? (first_row & 15u) : 0u;
        uint32_t re = (rg + 1u == rg_e && (end_row & 15u)) ? (end_row & 15u) : 16u;
        __m512 f_acc = _mm512_setzero_ps();
        const V11_2D32_T *tp_row = blob + (size_t)rg * n_tpg;
        for (uint32_t tp = 0u; tp < n_tpg; tp++) {
            const V11_2D32_T *t = tp_row + tp;
            __m512 d_tile = _mm512_mul_ps(_mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)t->d)), v_inv);
            for (int g64 = 0; g64 < 4; g64++) {
                uint32_t gi = tp * 4u + (uint32_t)g64;
                __m512i acc = _mm512_setzero_si512();
                for (int sub = 0; sub < 4; sub++) {
                    int cg = g64 * 4 + sub;
                    __m512i pk = _mm512_loadu_si512(t->lo4[cg]);
                    __m512i lo = _mm512_and_si512(pk, v_m15);
                    __m512i hi = _mm512_and_si512(_mm512_srli_epi32(pk, 4), v_m15);
                    __m512i sg4 = _mm512_mullo_epi32(_mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *)t->sg[cg])), v_rep);
                    __mmask64 km_lo = _mm512_test_epi8_mask(sg4, v_msk_lo);
                    __mmask64 km_hi = _mm512_test_epi8_mask(sg4, v_msk_hi);
                    __m512i we0 = _mm512_shuffle_epi8(v_ev, lo);
                    __m512i wo0 = _mm512_shuffle_epi8(v_od, lo);
                    we0 = _mm512_xor_si512(_mm512_mask_sub_epi8(we0, km_lo, v_zero, we0), v_x80);
                    wo0 = _mm512_xor_si512(_mm512_mask_sub_epi8(wo0, km_lo, v_zero, wo0), v_x80);
                    __m512i we1 = _mm512_shuffle_epi8(v_ev, hi);
                    __m512i wo1 = _mm512_shuffle_epi8(v_od, hi);
                    we1 = _mm512_xor_si512(_mm512_mask_sub_epi8(we1, km_hi, v_zero, we1), v_x80);
                    wo1 = _mm512_xor_si512(_mm512_mask_sub_epi8(wo1, km_hi, v_zero, wo1), v_x80);
                    const int32_t *x4 = act->x2d + ((size_t)tp * 16u + (size_t)cg) * 4u;
                    acc = _mm512_dpbusd_epi32(acc, we0, _mm512_set1_epi32(x4[0]));
                    acc = _mm512_dpbusd_epi32(acc, wo0, _mm512_set1_epi32(x4[1]));
                    acc = _mm512_dpbusd_epi32(acc, we1, _mm512_set1_epi32(x4[2]));
                    acc = _mm512_dpbusd_epi32(acc, wo1, _mm512_set1_epi32(x4[3]));
                }
                acc = _mm512_sub_epi32(acc, _mm512_set1_epi32(act->bs64[gi] << 7));
                __m512 sc = _mm512_mul_ps(d_tile, _mm512_set1_ps(act->xd64[gi]));
                f_acc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(acc), sc, f_acc);
            }
        }
        float tmp[16];
        _mm512_storeu_ps(tmp, f_acc);
        uint32_t row_base = rg * 16u;
        for (uint32_t r = rb; r < re; r++) out[(row_base + r) - first_row] = tmp[r];
    }
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,fma")))
static inline void jtq_v11_3b64_range_avx512(const V12_3B64_T *blob, const V11Act *act,
                                             uint32_t first_row, uint32_t end_row, uint32_t cols_pad, float *out) {
    uint32_t n_tpg = cols_pad / 256u;
    uint32_t rg_b = first_row >> 4, rg_e = (end_row + 15u) >> 4;
    const __m512i v_m3 = _mm512_set1_epi32(0x03030303);
    const __m512i v_m1 = _mm512_set1_epi32(0x01010101);
    for (uint32_t rg = rg_b; rg < rg_e; rg++) {
        uint32_t rb = (rg == rg_b) ? (first_row & 15u) : 0u;
        uint32_t re = (rg + 1u == rg_e && (end_row & 15u)) ? (end_row & 15u) : 16u;
        __m512 f_acc = _mm512_setzero_ps();
        const V12_3B64_T *tp_row = blob + (size_t)rg * n_tpg;
        for (uint32_t tp = 0u; tp < n_tpg; tp++) {
            const V12_3B64_T *t = tp_row + tp;
            for (int g64 = 0; g64 < 4; g64++) {
                uint32_t gi = tp * 4u + (uint32_t)g64;
                const int32_t *xp = act->xq4 + (size_t)gi * 16u;
                __m512i acc = _mm512_setzero_si512();
                for (int hh = 0; hh < 2; hh++) {
                    __m512i hp = _mm512_loadu_si512(t->hi1[g64][hh]);
                    for (int sub = 0; sub < 2; sub++) {
                        int cg = hh * 2 + sub;
                        __m512i lp = _mm512_loadu_si512(t->lo2[g64][cg]);
                        for (int qt = 0; qt < 4; qt++) {
                            int q = sub * 4 + qt;
                            __m512i w = _mm512_or_si512(
                                _mm512_and_si512(_mm512_srli_epi32(lp, qt * 2), v_m3),
                                _mm512_slli_epi32(_mm512_and_si512(_mm512_srli_epi32(hp, q), v_m1), 2)
                            );
                            acc = _mm512_dpbusd_epi32(acc, w, _mm512_set1_epi32(xp[hh * 8 + q]));
                        }
                    }
                }
                acc = _mm512_sub_epi32(acc, _mm512_set1_epi32(4 * act->bs64[gi]));
                __m512 d_vec = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)t->d[g64]));
                __m512 sc = _mm512_mul_ps(d_vec, _mm512_set1_ps(act->xd64[gi]));
                f_acc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(acc), sc, f_acc);
            }
        }
        float tmp[16];
        _mm512_storeu_ps(tmp, f_acc);
        uint32_t row_base = rg * 16u;
        for (uint32_t r = rb; r < re; r++) out[(row_base + r) - first_row] = tmp[r];
    }
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,fma")))
static inline void jtq_v11_4b64_range_avx512(const V11_4B64_T *blob, const V11Act *act,
                                             uint32_t first_row, uint32_t end_row, uint32_t cols_pad, float *out) {
    uint32_t n_tpg = cols_pad / 256u;
    uint32_t rg_b = first_row >> 4, rg_e = (end_row + 15u) >> 4;
    const __m512i v_m15 = _mm512_set1_epi32(0x0F0F0F0F);
    for (uint32_t rg = rg_b; rg < rg_e; rg++) {
        uint32_t rb = (rg == rg_b) ? (first_row & 15u) : 0u;
        uint32_t re = (rg + 1u == rg_e && (end_row & 15u)) ? (end_row & 15u) : 16u;
        __m512 f_acc = _mm512_setzero_ps();
        const V11_4B64_T *tp_row = blob + (size_t)rg * n_tpg;
        for (uint32_t tp = 0u; tp < n_tpg; tp++) {
            const V11_4B64_T *t = tp_row + tp;
            for (int g64 = 0; g64 < 4; g64++) {
                uint32_t gi = tp * 4u + (uint32_t)g64;
                const int32_t *xp = act->xq4 + (size_t)gi * 16u;
                __m512i acc = _mm512_setzero_si512();
                for (int p = 0; p < 8; p++) {
                    __m512i pk = _mm512_loadu_si512(t->qs[g64][p]);
                    __m512i lo = _mm512_and_si512(pk, v_m15);
                    __m512i hi = _mm512_and_si512(_mm512_srli_epi32(pk, 4), v_m15);
                    acc = _mm512_dpbusd_epi32(acc, lo, _mm512_set1_epi32(xp[p * 2 + 0]));
                    acc = _mm512_dpbusd_epi32(acc, hi, _mm512_set1_epi32(xp[p * 2 + 1]));
                }
                acc = _mm512_sub_epi32(acc, _mm512_set1_epi32(8 * act->bs64[gi]));
                __m512 d_vec = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)t->d[g64]));
                __m512 sc = _mm512_mul_ps(d_vec, _mm512_set1_ps(act->xd64[gi]));
                f_acc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(acc), sc, f_acc);
            }
        }
        float tmp[16];
        _mm512_storeu_ps(tmp, f_acc);
        uint32_t row_base = rg * 16u;
        for (uint32_t r = rb; r < re; r++) out[(row_base + r) - first_row] = tmp[r];
    }
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,fma")))
static inline void jtq_v11_5b32_range_avx512(const V11_5B32_T *blob, const V11Act *act,
                                             uint32_t first_row, uint32_t end_row, uint32_t cols_pad, float *out) {
    uint32_t n_tpg = cols_pad / 256u;
    uint32_t rg_b = first_row >> 4, rg_e = (end_row + 15u) >> 4;
    const __m512i v_m15 = _mm512_set1_epi32(0x0F0F0F0F);
    const __m512i v_m1  = _mm512_set1_epi32(0x01010101);
    for (uint32_t rg = rg_b; rg < rg_e; rg++) {
        uint32_t rb = (rg == rg_b) ? (first_row & 15u) : 0u;
        uint32_t re = (rg + 1u == rg_e && (end_row & 15u)) ? (end_row & 15u) : 16u;
        __m512 f_acc = _mm512_setzero_ps();
        const V11_5B32_T *tp_row = blob + (size_t)rg * n_tpg;
        for (uint32_t tp = 0u; tp < n_tpg; tp++) {
            const V11_5B32_T *t = tp_row + tp;
            __m512 d_tile = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)t->d));
            for (int g64 = 0; g64 < 4; g64++) {
                uint32_t gi = tp * 4u + (uint32_t)g64;
                const int32_t *xp = act->xq4 + (size_t)gi * 16u;
                __m512i acc = _mm512_setzero_si512();
                for (int hh = 0; hh < 2; hh++) {
                    __m512i hp = _mm512_loadu_si512(t->hi1[g64][hh]);
                    for (int sub = 0; sub < 4; sub++) {
                        int p = hh * 4 + sub;
                        __m512i lp = _mm512_loadu_si512(t->lo4[g64][p]);
                        __m512i w0 = _mm512_or_si512(
                            _mm512_and_si512(lp, v_m15),
                            _mm512_slli_epi32(_mm512_and_si512(_mm512_srli_epi32(hp, sub * 2), v_m1), 4)
                        );
                        __m512i w1 = _mm512_or_si512(
                            _mm512_and_si512(_mm512_srli_epi32(lp, 4), v_m15),
                            _mm512_slli_epi32(_mm512_and_si512(_mm512_srli_epi32(hp, sub * 2 + 1), v_m1), 4)
                        );
                        acc = _mm512_dpbusd_epi32(acc, w0, _mm512_set1_epi32(xp[p * 2 + 0]));
                        acc = _mm512_dpbusd_epi32(acc, w1, _mm512_set1_epi32(xp[p * 2 + 1]));
                    }
                }
                acc = _mm512_sub_epi32(acc, _mm512_set1_epi32(16 * act->bs64[gi]));
                __m512 sc = _mm512_mul_ps(d_tile, _mm512_set1_ps(act->xd64[gi]));
                f_acc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(acc), sc, f_acc);
            }
        }
        float tmp[16];
        _mm512_storeu_ps(tmp, f_acc);
        uint32_t row_base = rg * 16u;
        for (uint32_t r = rb; r < re; r++) out[(row_base + r) - first_row] = tmp[r];
    }
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,fma")))
static inline void jtq_v11_6bf_range_avx512(const V11_6BF_T *blob, const V11Act *act,
                                            uint32_t first_row, uint32_t end_row, uint32_t cols_pad, float *out) {
    uint32_t n_tpg = cols_pad / 256u;
    uint32_t rg_b = first_row >> 4, rg_e = (end_row + 15u) >> 4;
    const __m512i v_m15 = _mm512_set1_epi32(0x0F0F0F0F);
    const __m512i v_m3  = _mm512_set1_epi32(0x03030303);
    for (uint32_t rg = rg_b; rg < rg_e; rg++) {
        uint32_t rb = (rg == rg_b) ? (first_row & 15u) : 0u;
        uint32_t re = (rg + 1u == rg_e && (end_row & 15u)) ? (end_row & 15u) : 16u;
        __m512 f_acc = _mm512_setzero_ps();
        const V11_6BF_T *tp_row = blob + (size_t)rg * n_tpg;
        for (uint32_t tp = 0u; tp < n_tpg; tp++) {
            const V11_6BF_T *t = tp_row + tp;
            __m512 d_tile = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)t->d));
            for (int g64 = 0; g64 < 4; g64++) {
                uint32_t gi = tp * 4u + (uint32_t)g64;
                const int32_t *xp = act->xq4 + (size_t)gi * 16u;
                __m512i acc = _mm512_setzero_si512();
                for (int cg = 0; cg < 4; cg++) {
                    __m512i hp = _mm512_loadu_si512(t->hi2[g64][cg]);
                    for (int sub = 0; sub < 2; sub++) {
                        int p = cg * 2 + sub;
                        __m512i lp = _mm512_loadu_si512(t->lo4[g64][p]);
                        __m512i w0 = _mm512_or_si512(
                            _mm512_and_si512(lp, v_m15),
                            _mm512_slli_epi32(_mm512_and_si512(_mm512_srli_epi32(hp, sub * 4), v_m3), 4)
                        );
                        __m512i w1 = _mm512_or_si512(
                            _mm512_and_si512(_mm512_srli_epi32(lp, 4), v_m15),
                            _mm512_slli_epi32(_mm512_and_si512(_mm512_srli_epi32(hp, sub * 4 + 2), v_m3), 4)
                        );
                        acc = _mm512_dpbusd_epi32(acc, w0, _mm512_set1_epi32(xp[p * 2 + 0]));
                        acc = _mm512_dpbusd_epi32(acc, w1, _mm512_set1_epi32(xp[p * 2 + 1]));
                    }
                }
                acc = _mm512_sub_epi32(acc, _mm512_set1_epi32(32 * act->bs64[gi]));
                __m512 sc = _mm512_mul_ps(d_tile, _mm512_set1_ps(act->xd64[gi]));
                f_acc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(acc), sc, f_acc);
            }
        }
        float tmp[16];
        _mm512_storeu_ps(tmp, f_acc);
        uint32_t row_base = rg * 16u;
        for (uint32_t r = rb; r < re; r++) out[(row_base + r) - first_row] = tmp[r];
    }
}

/* ==================== AVX2 R16C4 Kernels (2 x 8 rows/load, saturation-free) ==================== */
#define JTQ_V11_AVX2_ACC_ROW(acc32, wu8, xs8) do { \
    __m256i p16 = _mm256_maddubs_epi16((wu8), (xs8)); \
    (acc32) = _mm256_add_epi32((acc32), _mm256_madd_epi16(p16, v_one16)); \
} while (0)

__attribute__((target("avx2,fma,f16c")))
static inline void jtq_v11_2q_range_avx2(const V11_2Q_T *blob, const V11Act *act,
                                         uint32_t first_row, uint32_t end_row, uint32_t cols_pad, float *out) {
    uint32_t n_tpg = cols_pad / 256u;
    uint32_t rg_b = first_row >> 4, rg_e = (end_row + 15u) >> 4;
    const __m256i v_m3 = _mm256_set1_epi32(0x03030303);
    const __m256i v_one16 = _mm256_set1_epi16(1);
    const __m256i v_lut = _mm256_broadcastsi128_si256(_mm_setr_epi8(
        (char)JTQ_V10_2Q_S8[0], (char)JTQ_V10_2Q_S8[1], (char)JTQ_V10_2Q_S8[2], (char)JTQ_V10_2Q_S8[3],
        0,0,0,0, 0,0,0,0, 0,0,0,0
    ));
    const __m256 v_inv = _mm256_set1_ps(JTQ_V10_2Q_INV);
    for (uint32_t rg = rg_b; rg < rg_e; rg++) {
        uint32_t rb = (rg == rg_b) ? (first_row & 15u) : 0u;
        uint32_t re = (rg + 1u == rg_e && (end_row & 15u)) ? (end_row & 15u) : 16u;
        __m256 f_lo = _mm256_setzero_ps(), f_hi = _mm256_setzero_ps();
        const V11_2Q_T *tp_row = blob + (size_t)rg * n_tpg;
        for (uint32_t tp = 0u; tp < n_tpg; tp++) {
            const V11_2Q_T *t = tp_row + tp;
            for (int g64 = 0; g64 < 4; g64++) {
                uint32_t gi = tp * 4u + (uint32_t)g64;
                const int32_t *xp = act->xq4 + (size_t)gi * 16u;
                __m256i a_lo = _mm256_setzero_si256(), a_hi = _mm256_setzero_si256();
                for (int cg = 0; cg < 4; cg++) {
                    __m256i plo = _mm256_loadu_si256((const __m256i *)(t->qs[g64][cg] + 0));
                    __m256i phi = _mm256_loadu_si256((const __m256i *)(t->qs[g64][cg] + 8));
                    for (int qt = 0; qt < 4; qt++) {
                        __m256i xraw = _mm256_set1_epi32(xp[cg * 4 + qt]);
                        __m256i xabs = _mm256_abs_epi8(xraw);
                        if (rb < 8u) {
                            __m256i w = _mm256_shuffle_epi8(v_lut, _mm256_and_si256(_mm256_srli_epi32(plo, qt * 2), v_m3));
                            JTQ_V11_AVX2_ACC_ROW(a_lo, xabs, _mm256_sign_epi8(w, xraw));
                        }
                        if (re > 8u) {
                            __m256i w = _mm256_shuffle_epi8(v_lut, _mm256_and_si256(_mm256_srli_epi32(phi, qt * 2), v_m3));
                            JTQ_V11_AVX2_ACC_ROW(a_hi, xabs, _mm256_sign_epi8(w, xraw));
                        }
                    }
                }
                __m256 v_xd = _mm256_mul_ps(v_inv, _mm256_set1_ps(act->xd64[gi]));
                if (rb < 8u) {
                    __m256 d0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(t->d[g64] + 0)));
                    f_lo = _mm256_fmadd_ps(_mm256_cvtepi32_ps(a_lo), _mm256_mul_ps(d0, v_xd), f_lo);
                }
                if (re > 8u) {
                    __m256 d1 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(t->d[g64] + 8)));
                    f_hi = _mm256_fmadd_ps(_mm256_cvtepi32_ps(a_hi), _mm256_mul_ps(d1, v_xd), f_hi);
                }
            }
        }
        float tmp[16];
        _mm256_storeu_ps(tmp + 0, f_lo);
        _mm256_storeu_ps(tmp + 8, f_hi);
        uint32_t row_base = rg * 16u;
        for (uint32_t r = rb; r < re; r++) out[(row_base + r) - first_row] = tmp[r];
    }
}

__attribute__((target("avx2,fma,f16c")))
static inline void jtq_v11_2d16_range_avx2(const V11_2D16_T *blob, const V11Act *act,
                                           uint32_t first_row, uint32_t end_row, uint32_t cols_pad, float *out) {
    uint32_t n_tpg = cols_pad / 256u;
    uint32_t rg_b = first_row >> 4, rg_e = (end_row + 15u) >> 4;
    const __m256i v_m15 = _mm256_set1_epi32(0x0F0F0F0F);
    const __m256i v_one16 = _mm256_set1_epi16(1);
    const __m256i v_ev = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)JTQ_V10_V16_EV_S8));
    const __m256i v_od = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)JTQ_V10_V16_OD_S8));
    const __m256 v_inv = _mm256_set1_ps(JTQ_V10_V16_INV);
    for (uint32_t rg = rg_b; rg < rg_e; rg++) {
        uint32_t rb = (rg == rg_b) ? (first_row & 15u) : 0u;
        uint32_t re = (rg + 1u == rg_e && (end_row & 15u)) ? (end_row & 15u) : 16u;
        __m256 f_lo = _mm256_setzero_ps(), f_hi = _mm256_setzero_ps();
        const V11_2D16_T *tp_row = blob + (size_t)rg * n_tpg;
        for (uint32_t tp = 0u; tp < n_tpg; tp++) {
            const V11_2D16_T *t = tp_row + tp;
            __m256 d0 = _mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(t->d + 0))), v_inv);
            __m256 d1 = _mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(t->d + 8))), v_inv);
            for (int g64 = 0; g64 < 4; g64++) {
                uint32_t gi = tp * 4u + (uint32_t)g64;
                __m256i a_lo = _mm256_setzero_si256(), a_hi = _mm256_setzero_si256();
                for (int sub = 0; sub < 4; sub++) {
                    int cg = g64 * 4 + sub;
                    const int32_t *x4 = act->x2d + ((size_t)tp * 16u + (size_t)cg) * 4u;
                    __m256i xe0 = _mm256_set1_epi32(x4[0]), xo0 = _mm256_set1_epi32(x4[1]);
                    __m256i xe1 = _mm256_set1_epi32(x4[2]), xo1 = _mm256_set1_epi32(x4[3]);
                    __m256i ae0 = _mm256_abs_epi8(xe0), ao0 = _mm256_abs_epi8(xo0);
                    __m256i ae1 = _mm256_abs_epi8(xe1), ao1 = _mm256_abs_epi8(xo1);
                    if (rb < 8u) {
                        __m256i pk = _mm256_loadu_si256((const __m256i *)(t->lo4[cg] + 0));
                        __m256i lo = _mm256_and_si256(pk, v_m15);
                        __m256i hi = _mm256_and_si256(_mm256_srli_epi32(pk, 4), v_m15);
                        JTQ_V11_AVX2_ACC_ROW(a_lo, ae0, _mm256_sign_epi8(_mm256_shuffle_epi8(v_ev, lo), xe0));
                        JTQ_V11_AVX2_ACC_ROW(a_lo, ao0, _mm256_sign_epi8(_mm256_shuffle_epi8(v_od, lo), xo0));
                        JTQ_V11_AVX2_ACC_ROW(a_lo, ae1, _mm256_sign_epi8(_mm256_shuffle_epi8(v_ev, hi), xe1));
                        JTQ_V11_AVX2_ACC_ROW(a_lo, ao1, _mm256_sign_epi8(_mm256_shuffle_epi8(v_od, hi), xo1));
                    }
                    if (re > 8u) {
                        __m256i pk = _mm256_loadu_si256((const __m256i *)(t->lo4[cg] + 8));
                        __m256i lo = _mm256_and_si256(pk, v_m15);
                        __m256i hi = _mm256_and_si256(_mm256_srli_epi32(pk, 4), v_m15);
                        JTQ_V11_AVX2_ACC_ROW(a_hi, ae0, _mm256_sign_epi8(_mm256_shuffle_epi8(v_ev, lo), xe0));
                        JTQ_V11_AVX2_ACC_ROW(a_hi, ao0, _mm256_sign_epi8(_mm256_shuffle_epi8(v_od, lo), xo0));
                        JTQ_V11_AVX2_ACC_ROW(a_hi, ae1, _mm256_sign_epi8(_mm256_shuffle_epi8(v_ev, hi), xe1));
                        JTQ_V11_AVX2_ACC_ROW(a_hi, ao1, _mm256_sign_epi8(_mm256_shuffle_epi8(v_od, hi), xo1));
                    }
                }
                __m256 v_xd = _mm256_set1_ps(act->xd64[gi]);
                if (rb < 8u) f_lo = _mm256_fmadd_ps(_mm256_cvtepi32_ps(a_lo), _mm256_mul_ps(d0, v_xd), f_lo);
                if (re > 8u) f_hi = _mm256_fmadd_ps(_mm256_cvtepi32_ps(a_hi), _mm256_mul_ps(d1, v_xd), f_hi);
            }
        }
        float tmp[16];
        _mm256_storeu_ps(tmp + 0, f_lo);
        _mm256_storeu_ps(tmp + 8, f_hi);
        uint32_t row_base = rg * 16u;
        for (uint32_t r = rb; r < re; r++) out[(row_base + r) - first_row] = tmp[r];
    }
}

__attribute__((target("avx2,fma,f16c")))
static inline void jtq_v11_2d32_range_avx2(const V11_2D32_T *blob, const V11Act *act,
                                           uint32_t first_row, uint32_t end_row, uint32_t cols_pad, float *out) {
    uint32_t n_tpg = cols_pad / 256u;
    uint32_t rg_b = first_row >> 4, rg_e = (end_row + 15u) >> 4;
    const __m256i v_m15 = _mm256_set1_epi32(0x0F0F0F0F);
    const __m256i v_one16 = _mm256_set1_epi16(1);
    const __m256i v_ev = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)JTQ_V10_V32_EV_S8));
    const __m256i v_od = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)JTQ_V10_V32_OD_S8));
    const __m256i v_rep = _mm256_set1_epi32(0x01010101);
    const __m256i v_mlo = _mm256_set1_epi32(0x08040201);
    const __m256i v_mhi = _mm256_set1_epi32((int)0x80402010u);
    const __m256i v_sneg = _mm256_set1_epi8((char)-1);
    const __m256i v_spos = _mm256_set1_epi8(1);
    const __m256i v_zero = _mm256_setzero_si256();
    const __m256 v_inv = _mm256_set1_ps(JTQ_V10_V32_INV);
    for (uint32_t rg = rg_b; rg < rg_e; rg++) {
        uint32_t rb = (rg == rg_b) ? (first_row & 15u) : 0u;
        uint32_t re = (rg + 1u == rg_e && (end_row & 15u)) ? (end_row & 15u) : 16u;
        __m256 f_lo = _mm256_setzero_ps(), f_hi = _mm256_setzero_ps();
        const V11_2D32_T *tp_row = blob + (size_t)rg * n_tpg;
        for (uint32_t tp = 0u; tp < n_tpg; tp++) {
            const V11_2D32_T *t = tp_row + tp;
            __m256 d0 = _mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(t->d + 0))), v_inv);
            __m256 d1 = _mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(t->d + 8))), v_inv);
            for (int g64 = 0; g64 < 4; g64++) {
                uint32_t gi = tp * 4u + (uint32_t)g64;
                __m256i a_lo = _mm256_setzero_si256(), a_hi = _mm256_setzero_si256();
                for (int sub = 0; sub < 4; sub++) {
                    int cg = g64 * 4 + sub;
                    const int32_t *x4 = act->x2d + ((size_t)tp * 16u + (size_t)cg) * 4u;
                    __m256i xe0 = _mm256_set1_epi32(x4[0]), xo0 = _mm256_set1_epi32(x4[1]);
                    __m256i xe1 = _mm256_set1_epi32(x4[2]), xo1 = _mm256_set1_epi32(x4[3]);
                    __m256i ae0 = _mm256_abs_epi8(xe0), ao0 = _mm256_abs_epi8(xo0);
                    __m256i ae1 = _mm256_abs_epi8(xe1), ao1 = _mm256_abs_epi8(xo1);
                    if (rb < 8u) {
                        __m256i pk = _mm256_loadu_si256((const __m256i *)(t->lo4[cg] + 0));
                        __m256i lo = _mm256_and_si256(pk, v_m15);
                        __m256i hi = _mm256_and_si256(_mm256_srli_epi32(pk, 4), v_m15);
                        __m256i sg4 = _mm256_mullo_epi32(_mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(t->sg[cg] + 0))), v_rep);
                        __m256i ml = _mm256_cmpeq_epi8(_mm256_and_si256(sg4, v_mlo), v_zero);
                        __m256i mh = _mm256_cmpeq_epi8(_mm256_and_si256(sg4, v_mhi), v_zero);
                        __m256i sl = _mm256_blendv_epi8(v_sneg, v_spos, ml);
                        __m256i sh = _mm256_blendv_epi8(v_sneg, v_spos, mh);
                        JTQ_V11_AVX2_ACC_ROW(a_lo, ae0, _mm256_sign_epi8(_mm256_sign_epi8(_mm256_shuffle_epi8(v_ev, lo), sl), xe0));
                        JTQ_V11_AVX2_ACC_ROW(a_lo, ao0, _mm256_sign_epi8(_mm256_sign_epi8(_mm256_shuffle_epi8(v_od, lo), sl), xo0));
                        JTQ_V11_AVX2_ACC_ROW(a_lo, ae1, _mm256_sign_epi8(_mm256_sign_epi8(_mm256_shuffle_epi8(v_ev, hi), sh), xe1));
                        JTQ_V11_AVX2_ACC_ROW(a_lo, ao1, _mm256_sign_epi8(_mm256_sign_epi8(_mm256_shuffle_epi8(v_od, hi), sh), xo1));
                    }
                    if (re > 8u) {
                        __m256i pk = _mm256_loadu_si256((const __m256i *)(t->lo4[cg] + 8));
                        __m256i lo = _mm256_and_si256(pk, v_m15);
                        __m256i hi = _mm256_and_si256(_mm256_srli_epi32(pk, 4), v_m15);
                        __m256i sg4 = _mm256_mullo_epi32(_mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(t->sg[cg] + 8))), v_rep);
                        __m256i ml = _mm256_cmpeq_epi8(_mm256_and_si256(sg4, v_mlo), v_zero);
                        __m256i mh = _mm256_cmpeq_epi8(_mm256_and_si256(sg4, v_mhi), v_zero);
                        __m256i sl = _mm256_blendv_epi8(v_sneg, v_spos, ml);
                        __m256i sh = _mm256_blendv_epi8(v_sneg, v_spos, mh);
                        JTQ_V11_AVX2_ACC_ROW(a_hi, ae0, _mm256_sign_epi8(_mm256_sign_epi8(_mm256_shuffle_epi8(v_ev, lo), sl), xe0));
                        JTQ_V11_AVX2_ACC_ROW(a_hi, ao0, _mm256_sign_epi8(_mm256_sign_epi8(_mm256_shuffle_epi8(v_od, lo), sl), xo0));
                        JTQ_V11_AVX2_ACC_ROW(a_hi, ae1, _mm256_sign_epi8(_mm256_sign_epi8(_mm256_shuffle_epi8(v_ev, hi), sh), xe1));
                        JTQ_V11_AVX2_ACC_ROW(a_hi, ao1, _mm256_sign_epi8(_mm256_sign_epi8(_mm256_shuffle_epi8(v_od, hi), sh), xo1));
                    }
                }
                __m256 v_xd = _mm256_set1_ps(act->xd64[gi]);
                if (rb < 8u) f_lo = _mm256_fmadd_ps(_mm256_cvtepi32_ps(a_lo), _mm256_mul_ps(d0, v_xd), f_lo);
                if (re > 8u) f_hi = _mm256_fmadd_ps(_mm256_cvtepi32_ps(a_hi), _mm256_mul_ps(d1, v_xd), f_hi);
            }
        }
        float tmp[16];
        _mm256_storeu_ps(tmp + 0, f_lo);
        _mm256_storeu_ps(tmp + 8, f_hi);
        uint32_t row_base = rg * 16u;
        for (uint32_t r = rb; r < re; r++) out[(row_base + r) - first_row] = tmp[r];
    }
}

__attribute__((target("avx2,fma,f16c")))
static inline void jtq_v11_3b64_range_avx2(const V12_3B64_T *blob, const V11Act *act,
                                           uint32_t first_row, uint32_t end_row, uint32_t cols_pad, float *out) {
    uint32_t n_tpg = cols_pad / 256u;
    uint32_t rg_b = first_row >> 4, rg_e = (end_row + 15u) >> 4;
    const __m256i v_m3 = _mm256_set1_epi32(0x03030303);
    const __m256i v_m1 = _mm256_set1_epi32(0x01010101);
    const __m256i v_one16 = _mm256_set1_epi16(1);
    for (uint32_t rg = rg_b; rg < rg_e; rg++) {
        uint32_t rb = (rg == rg_b) ? (first_row & 15u) : 0u;
        uint32_t re = (rg + 1u == rg_e && (end_row & 15u)) ? (end_row & 15u) : 16u;
        __m256 f_lo = _mm256_setzero_ps(), f_hi = _mm256_setzero_ps();
        const V12_3B64_T *tp_row = blob + (size_t)rg * n_tpg;
        for (uint32_t tp = 0u; tp < n_tpg; tp++) {
            const V12_3B64_T *t = tp_row + tp;
            for (int g64 = 0; g64 < 4; g64++) {
                uint32_t gi = tp * 4u + (uint32_t)g64;
                const int32_t *xp = act->xq4 + (size_t)gi * 16u;
                __m256i a_lo = _mm256_setzero_si256(), a_hi = _mm256_setzero_si256();
                for (int hh = 0; hh < 2; hh++) {
                    __m256i h_lo = rb < 8u ? _mm256_loadu_si256((const __m256i *)(t->hi1[g64][hh] + 0)) : _mm256_setzero_si256();
                    __m256i h_hi = re > 8u ? _mm256_loadu_si256((const __m256i *)(t->hi1[g64][hh] + 8)) : _mm256_setzero_si256();
                    for (int sub = 0; sub < 2; sub++) {
                        int cg = hh * 2 + sub;
                        __m256i l_lo = rb < 8u ? _mm256_loadu_si256((const __m256i *)(t->lo2[g64][cg] + 0)) : _mm256_setzero_si256();
                        __m256i l_hi = re > 8u ? _mm256_loadu_si256((const __m256i *)(t->lo2[g64][cg] + 8)) : _mm256_setzero_si256();
                        for (int qt = 0; qt < 4; qt++) {
                            int q = sub * 4 + qt;
                            __m256i xraw = _mm256_set1_epi32(xp[hh * 8 + q]);
                            if (rb < 8u) {
                                __m256i w = _mm256_or_si256(
                                    _mm256_and_si256(_mm256_srli_epi32(l_lo, qt * 2), v_m3),
                                    _mm256_slli_epi32(_mm256_and_si256(_mm256_srli_epi32(h_lo, q), v_m1), 2)
                                );
                                JTQ_V11_AVX2_ACC_ROW(a_lo, w, xraw);
                            }
                            if (re > 8u) {
                                __m256i w = _mm256_or_si256(
                                    _mm256_and_si256(_mm256_srli_epi32(l_hi, qt * 2), v_m3),
                                    _mm256_slli_epi32(_mm256_and_si256(_mm256_srli_epi32(h_hi, q), v_m1), 2)
                                );
                                JTQ_V11_AVX2_ACC_ROW(a_hi, w, xraw);
                            }
                        }
                    }
                }
                __m256i v_bs = _mm256_set1_epi32(4 * act->bs64[gi]);
                __m256 v_xd = _mm256_set1_ps(act->xd64[gi]);
                if (rb < 8u) {
                    __m256 d0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(t->d[g64] + 0)));
                    f_lo = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(a_lo, v_bs)), _mm256_mul_ps(d0, v_xd), f_lo);
                }
                if (re > 8u) {
                    __m256 d1 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(t->d[g64] + 8)));
                    f_hi = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(a_hi, v_bs)), _mm256_mul_ps(d1, v_xd), f_hi);
                }
            }
        }
        float tmp[16];
        _mm256_storeu_ps(tmp + 0, f_lo);
        _mm256_storeu_ps(tmp + 8, f_hi);
        uint32_t row_base = rg * 16u;
        for (uint32_t r = rb; r < re; r++) out[(row_base + r) - first_row] = tmp[r];
    }
}

__attribute__((target("avx2,fma,f16c")))
static inline void jtq_v11_4b64_range_avx2(const V11_4B64_T *blob, const V11Act *act,
                                           uint32_t first_row, uint32_t end_row, uint32_t cols_pad, float *out) {
    uint32_t n_tpg = cols_pad / 256u;
    uint32_t rg_b = first_row >> 4, rg_e = (end_row + 15u) >> 4;
    const __m256i v_m15 = _mm256_set1_epi32(0x0F0F0F0F);
    const __m256i v_one16 = _mm256_set1_epi16(1);
    for (uint32_t rg = rg_b; rg < rg_e; rg++) {
        uint32_t rb = (rg == rg_b) ? (first_row & 15u) : 0u;
        uint32_t re = (rg + 1u == rg_e && (end_row & 15u)) ? (end_row & 15u) : 16u;
        __m256 f_lo = _mm256_setzero_ps(), f_hi = _mm256_setzero_ps();
        const V11_4B64_T *tp_row = blob + (size_t)rg * n_tpg;
        for (uint32_t tp = 0u; tp < n_tpg; tp++) {
            const V11_4B64_T *t = tp_row + tp;
            for (int g64 = 0; g64 < 4; g64++) {
                uint32_t gi = tp * 4u + (uint32_t)g64;
                const int32_t *xp = act->xq4 + (size_t)gi * 16u;
                __m256i a_lo = _mm256_setzero_si256(), a_hi = _mm256_setzero_si256();
                for (int p = 0; p < 8; p++) {
                    __m256i x0 = _mm256_set1_epi32(xp[p * 2 + 0]);
                    __m256i x1 = _mm256_set1_epi32(xp[p * 2 + 1]);
                    if (rb < 8u) {
                        __m256i pk = _mm256_loadu_si256((const __m256i *)(t->qs[g64][p] + 0));
                        JTQ_V11_AVX2_ACC_ROW(a_lo, _mm256_and_si256(pk, v_m15), x0);
                        JTQ_V11_AVX2_ACC_ROW(a_lo, _mm256_and_si256(_mm256_srli_epi32(pk, 4), v_m15), x1);
                    }
                    if (re > 8u) {
                        __m256i pk = _mm256_loadu_si256((const __m256i *)(t->qs[g64][p] + 8));
                        JTQ_V11_AVX2_ACC_ROW(a_hi, _mm256_and_si256(pk, v_m15), x0);
                        JTQ_V11_AVX2_ACC_ROW(a_hi, _mm256_and_si256(_mm256_srli_epi32(pk, 4), v_m15), x1);
                    }
                }
                __m256i v_bs = _mm256_set1_epi32(8 * act->bs64[gi]);
                __m256 v_xd = _mm256_set1_ps(act->xd64[gi]);
                if (rb < 8u) {
                    __m256 d0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(t->d[g64] + 0)));
                    f_lo = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(a_lo, v_bs)), _mm256_mul_ps(d0, v_xd), f_lo);
                }
                if (re > 8u) {
                    __m256 d1 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(t->d[g64] + 8)));
                    f_hi = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(a_hi, v_bs)), _mm256_mul_ps(d1, v_xd), f_hi);
                }
            }
        }
        float tmp[16];
        _mm256_storeu_ps(tmp + 0, f_lo);
        _mm256_storeu_ps(tmp + 8, f_hi);
        uint32_t row_base = rg * 16u;
        for (uint32_t r = rb; r < re; r++) out[(row_base + r) - first_row] = tmp[r];
    }
}

__attribute__((target("avx2,fma,f16c")))
static inline void jtq_v11_5b32_range_avx2(const V11_5B32_T *blob, const V11Act *act,
                                           uint32_t first_row, uint32_t end_row, uint32_t cols_pad, float *out) {
    uint32_t n_tpg = cols_pad / 256u;
    uint32_t rg_b = first_row >> 4, rg_e = (end_row + 15u) >> 4;
    const __m256i v_m15 = _mm256_set1_epi32(0x0F0F0F0F);
    const __m256i v_m1  = _mm256_set1_epi32(0x01010101);
    const __m256i v_one16 = _mm256_set1_epi16(1);
    for (uint32_t rg = rg_b; rg < rg_e; rg++) {
        uint32_t rb = (rg == rg_b) ? (first_row & 15u) : 0u;
        uint32_t re = (rg + 1u == rg_e && (end_row & 15u)) ? (end_row & 15u) : 16u;
        __m256 f_lo = _mm256_setzero_ps(), f_hi = _mm256_setzero_ps();
        const V11_5B32_T *tp_row = blob + (size_t)rg * n_tpg;
        for (uint32_t tp = 0u; tp < n_tpg; tp++) {
            const V11_5B32_T *t = tp_row + tp;
            __m256 d0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(t->d + 0)));
            __m256 d1 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(t->d + 8)));
            for (int g64 = 0; g64 < 4; g64++) {
                uint32_t gi = tp * 4u + (uint32_t)g64;
                const int32_t *xp = act->xq4 + (size_t)gi * 16u;
                __m256i a_lo = _mm256_setzero_si256(), a_hi = _mm256_setzero_si256();
                for (int hh = 0; hh < 2; hh++) {
                    __m256i h_lo = rb < 8u ? _mm256_loadu_si256((const __m256i *)(t->hi1[g64][hh] + 0)) : _mm256_setzero_si256();
                    __m256i h_hi = re > 8u ? _mm256_loadu_si256((const __m256i *)(t->hi1[g64][hh] + 8)) : _mm256_setzero_si256();
                    for (int sub = 0; sub < 4; sub++) {
                        int p = hh * 4 + sub;
                        __m256i x0 = _mm256_set1_epi32(xp[p * 2 + 0]);
                        __m256i x1 = _mm256_set1_epi32(xp[p * 2 + 1]);
                        if (rb < 8u) {
                            __m256i lp = _mm256_loadu_si256((const __m256i *)(t->lo4[g64][p] + 0));
                            __m256i w0 = _mm256_or_si256(_mm256_and_si256(lp, v_m15), _mm256_slli_epi32(_mm256_and_si256(_mm256_srli_epi32(h_lo, sub * 2), v_m1), 4));
                            __m256i w1 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi32(lp, 4), v_m15), _mm256_slli_epi32(_mm256_and_si256(_mm256_srli_epi32(h_lo, sub * 2 + 1), v_m1), 4));
                            JTQ_V11_AVX2_ACC_ROW(a_lo, w0, x0);
                            JTQ_V11_AVX2_ACC_ROW(a_lo, w1, x1);
                        }
                        if (re > 8u) {
                            __m256i lp = _mm256_loadu_si256((const __m256i *)(t->lo4[g64][p] + 8));
                            __m256i w0 = _mm256_or_si256(_mm256_and_si256(lp, v_m15), _mm256_slli_epi32(_mm256_and_si256(_mm256_srli_epi32(h_hi, sub * 2), v_m1), 4));
                            __m256i w1 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi32(lp, 4), v_m15), _mm256_slli_epi32(_mm256_and_si256(_mm256_srli_epi32(h_hi, sub * 2 + 1), v_m1), 4));
                            JTQ_V11_AVX2_ACC_ROW(a_hi, w0, x0);
                            JTQ_V11_AVX2_ACC_ROW(a_hi, w1, x1);
                        }
                    }
                }
                __m256i v_bs = _mm256_set1_epi32(16 * act->bs64[gi]);
                __m256 v_xd = _mm256_set1_ps(act->xd64[gi]);
                if (rb < 8u) f_lo = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(a_lo, v_bs)), _mm256_mul_ps(d0, v_xd), f_lo);
                if (re > 8u) f_hi = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(a_hi, v_bs)), _mm256_mul_ps(d1, v_xd), f_hi);
            }
        }
        float tmp[16];
        _mm256_storeu_ps(tmp + 0, f_lo);
        _mm256_storeu_ps(tmp + 8, f_hi);
        uint32_t row_base = rg * 16u;
        for (uint32_t r = rb; r < re; r++) out[(row_base + r) - first_row] = tmp[r];
    }
}

__attribute__((target("avx2,fma,f16c")))
static inline void jtq_v11_6bf_range_avx2(const V11_6BF_T *blob, const V11Act *act,
                                          uint32_t first_row, uint32_t end_row, uint32_t cols_pad, float *out) {
    uint32_t n_tpg = cols_pad / 256u;
    uint32_t rg_b = first_row >> 4, rg_e = (end_row + 15u) >> 4;
    const __m256i v_m15 = _mm256_set1_epi32(0x0F0F0F0F);
    const __m256i v_m3  = _mm256_set1_epi32(0x03030303);
    const __m256i v_one16 = _mm256_set1_epi16(1);
    for (uint32_t rg = rg_b; rg < rg_e; rg++) {
        uint32_t rb = (rg == rg_b) ? (first_row & 15u) : 0u;
        uint32_t re = (rg + 1u == rg_e && (end_row & 15u)) ? (end_row & 15u) : 16u;
        __m256 f_lo = _mm256_setzero_ps(), f_hi = _mm256_setzero_ps();
        const V11_6BF_T *tp_row = blob + (size_t)rg * n_tpg;
        for (uint32_t tp = 0u; tp < n_tpg; tp++) {
            const V11_6BF_T *t = tp_row + tp;
            __m256 d0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(t->d + 0)));
            __m256 d1 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(t->d + 8)));
            for (int g64 = 0; g64 < 4; g64++) {
                uint32_t gi = tp * 4u + (uint32_t)g64;
                const int32_t *xp = act->xq4 + (size_t)gi * 16u;
                __m256i a_lo = _mm256_setzero_si256(), a_hi = _mm256_setzero_si256();
                for (int cg = 0; cg < 4; cg++) {
                    __m256i h_lo = rb < 8u ? _mm256_loadu_si256((const __m256i *)(t->hi2[g64][cg] + 0)) : _mm256_setzero_si256();
                    __m256i h_hi = re > 8u ? _mm256_loadu_si256((const __m256i *)(t->hi2[g64][cg] + 8)) : _mm256_setzero_si256();
                    for (int sub = 0; sub < 2; sub++) {
                        int p = cg * 2 + sub;
                        __m256i x0 = _mm256_set1_epi32(xp[p * 2 + 0]);
                        __m256i x1 = _mm256_set1_epi32(xp[p * 2 + 1]);
                        if (rb < 8u) {
                            __m256i lp = _mm256_loadu_si256((const __m256i *)(t->lo4[g64][p] + 0));
                            __m256i w0 = _mm256_or_si256(_mm256_and_si256(lp, v_m15), _mm256_slli_epi32(_mm256_and_si256(_mm256_srli_epi32(h_lo, sub * 4), v_m3), 4));
                            __m256i w1 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi32(lp, 4), v_m15), _mm256_slli_epi32(_mm256_and_si256(_mm256_srli_epi32(h_lo, sub * 4 + 2), v_m3), 4));
                            JTQ_V11_AVX2_ACC_ROW(a_lo, w0, x0);
                            JTQ_V11_AVX2_ACC_ROW(a_lo, w1, x1);
                        }
                        if (re > 8u) {
                            __m256i lp = _mm256_loadu_si256((const __m256i *)(t->lo4[g64][p] + 8));
                            __m256i w0 = _mm256_or_si256(_mm256_and_si256(lp, v_m15), _mm256_slli_epi32(_mm256_and_si256(_mm256_srli_epi32(h_hi, sub * 4), v_m3), 4));
                            __m256i w1 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi32(lp, 4), v_m15), _mm256_slli_epi32(_mm256_and_si256(_mm256_srli_epi32(h_hi, sub * 4 + 2), v_m3), 4));
                            JTQ_V11_AVX2_ACC_ROW(a_hi, w0, x0);
                            JTQ_V11_AVX2_ACC_ROW(a_hi, w1, x1);
                        }
                    }
                }
                __m256i v_bs = _mm256_set1_epi32(32 * act->bs64[gi]);
                __m256 v_xd = _mm256_set1_ps(act->xd64[gi]);
                if (rb < 8u) f_lo = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(a_lo, v_bs)), _mm256_mul_ps(d0, v_xd), f_lo);
                if (re > 8u) f_hi = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(a_hi, v_bs)), _mm256_mul_ps(d1, v_xd), f_hi);
            }
        }
        float tmp[16];
        _mm256_storeu_ps(tmp + 0, f_lo);
        _mm256_storeu_ps(tmp + 8, f_hi);
        uint32_t row_base = rg * 16u;
        for (uint32_t r = rb; r < re; r++) out[(row_base + r) - first_row] = tmp[r];
    }
}

#endif /* JTQ_V10_HAS_X86_SIMD */

/* ==================== Unified R16C4 Runtime API ==================== */
static inline int jtq_v11_act_alloc(V11Act *act, uint32_t cols_pad) {
    uint32_t nb64 = cols_pad / 64u;
    act->xq4  = (int32_t *)malloc((size_t)(cols_pad / 4u) * sizeof(int32_t) + 64u);
    act->x2d  = (int32_t *)malloc((size_t)(cols_pad / 4u) * sizeof(int32_t) + 64u);
    act->xd64 = (float   *)malloc((size_t)nb64 * sizeof(float) + 32u);
    act->bs64 = (int32_t *)malloc((size_t)nb64 * sizeof(int32_t) + 32u);
    if (!act->xq4 || !act->x2d || !act->xd64 || !act->bs64) {
        free(act->xq4); free(act->x2d); free(act->xd64); free(act->bs64);
        memset(act, 0, sizeof(*act));
        return -1;
    }
    return 0;
}

static inline void jtq_v11_act_free(V11Act *act) {
    free(act->xq4); free(act->x2d); free(act->xd64); free(act->bs64);
    memset(act, 0, sizeof(*act));
}

static inline void jtq_v11_prepare_act(const float *x, float *xr_scratch, uint32_t cols, uint32_t cols_pad,
                                       uint32_t flags, V11Act *act) {
    memcpy(xr_scratch, x, (size_t)cols * sizeof(float));
    if (cols_pad > cols) memset(xr_scratch + cols, 0, (size_t)(cols_pad - cols) * sizeof(float));
    if (flags & JTQ2_FLAG_V10_XRHT) jtq_v10_xorrht_fwd(xr_scratch, cols_pad);
#if JTQ_V10_HAS_X86_SIMD
    if (jtq_v10_cpu_has_avx2()) {
        jtq_v11_prepare_act_avx2(xr_scratch, cols_pad, flags, act);
        return;
    }
#endif
    jtq_v11_prepare_act_from_rot(xr_scratch, cols_pad, flags, act);
}

static inline void jtq_v11_matvec_range_simd(const uint8_t *blob, const V11Act *act, uint32_t flags,
                                             uint32_t first_row, uint32_t end_row, uint32_t cols_pad, float *out) {
#if JTQ_V10_HAS_X86_SIMD
    if (jtq_v10_cpu_has_avx512()) {
        if (flags & JTQ2_FLAG_V12_3B64) { jtq_v11_3b64_range_avx512((const V12_3B64_T *)blob, act, first_row, end_row, cols_pad, out); return; }
        if (flags & JTQ2_FLAG_V10_2Q)   { jtq_v11_2q_range_avx512  ((const V11_2Q_T *)blob,   act, first_row, end_row, cols_pad, out); return; }
        if (flags & JTQ2_FLAG_V10_2D16) { jtq_v11_2d16_range_avx512((const V11_2D16_T *)blob, act, first_row, end_row, cols_pad, out); return; }
        if (flags & JTQ2_FLAG_V10_2D32) { jtq_v11_2d32_range_avx512((const V11_2D32_T *)blob, act, first_row, end_row, cols_pad, out); return; }
        if (flags & JTQ2_FLAG_V10_4B64) { jtq_v11_4b64_range_avx512((const V11_4B64_T *)blob, act, first_row, end_row, cols_pad, out); return; }
        if (flags & JTQ2_FLAG_V10_5B32) { jtq_v11_5b32_range_avx512((const V11_5B32_T *)blob, act, first_row, end_row, cols_pad, out); return; }
        if (flags & JTQ2_FLAG_V10_6BF)  { jtq_v11_6bf_range_avx512 ((const V11_6BF_T *)blob,  act, first_row, end_row, cols_pad, out); return; }
    }
    if (jtq_v10_cpu_has_avx2()) {
        if (flags & JTQ2_FLAG_V12_3B64) { jtq_v11_3b64_range_avx2((const V12_3B64_T *)blob, act, first_row, end_row, cols_pad, out); return; }
        if (flags & JTQ2_FLAG_V10_2Q)   { jtq_v11_2q_range_avx2  ((const V11_2Q_T *)blob,   act, first_row, end_row, cols_pad, out); return; }
        if (flags & JTQ2_FLAG_V10_2D16) { jtq_v11_2d16_range_avx2((const V11_2D16_T *)blob, act, first_row, end_row, cols_pad, out); return; }
        if (flags & JTQ2_FLAG_V10_2D32) { jtq_v11_2d32_range_avx2((const V11_2D32_T *)blob, act, first_row, end_row, cols_pad, out); return; }
        if (flags & JTQ2_FLAG_V10_4B64) { jtq_v11_4b64_range_avx2((const V11_4B64_T *)blob, act, first_row, end_row, cols_pad, out); return; }
        if (flags & JTQ2_FLAG_V10_5B32) { jtq_v11_5b32_range_avx2((const V11_5B32_T *)blob, act, first_row, end_row, cols_pad, out); return; }
        if (flags & JTQ2_FLAG_V10_6BF)  { jtq_v11_6bf_range_avx2 ((const V11_6BF_T *)blob,  act, first_row, end_row, cols_pad, out); return; }
    }
#endif
    if (flags & JTQ2_FLAG_V12_3B64) { jtq_v11_3b64_range_portable((const V12_3B64_T *)blob, act, first_row, end_row, cols_pad, out); return; }
    if (flags & JTQ2_FLAG_V10_2Q)   { jtq_v11_2q_range_portable  ((const V11_2Q_T *)blob,   act, first_row, end_row, cols_pad, out); return; }
    if (flags & JTQ2_FLAG_V10_2D16) { jtq_v11_2d16_range_portable((const V11_2D16_T *)blob, act, first_row, end_row, cols_pad, out); return; }
    if (flags & JTQ2_FLAG_V10_2D32) { jtq_v11_2d32_range_portable((const V11_2D32_T *)blob, act, first_row, end_row, cols_pad, out); return; }
    if (flags & JTQ2_FLAG_V10_4B64) { jtq_v11_4b64_range_portable((const V11_4B64_T *)blob, act, first_row, end_row, cols_pad, out); return; }
    if (flags & JTQ2_FLAG_V10_5B32) { jtq_v11_5b32_range_portable((const V11_5B32_T *)blob, act, first_row, end_row, cols_pad, out); return; }
    if (flags & JTQ2_FLAG_V10_6BF)  { jtq_v11_6bf_range_portable ((const V11_6BF_T *)blob,  act, first_row, end_row, cols_pad, out); return; }
}

#ifdef __cplusplus
}
#endif

#endif /* JQUANT_V11_SIMD_H */
