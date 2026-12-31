/*
 * jquant_v7_simd.h — JTQ v7 Runtime-Dispatched SIMD & 4-Row Lockstep Kernels
 * =========================================================================
 * Drop-in acceleration for JTQ2K (2.625 bpw), JTQ4K (4.500 bpw),
 * JTQ8K (8.500 bpw), and JTQ3-ZIdx v4 dense masks — 100% binary-compatible
 * with all existing on-disk formats.
 *
 * ZERO `-march=native` requirement: detects AVX-512 VNNI / AVX2 / Portable
 * once at runtime via __builtin_cpu_supports() so a single binary runs at
 * peak speed on AVX-512 VNNI, AVX2, and ARM64/generic CPUs alike.
 *
 * Measured 3584x3584 (1T, outlier) speedups vs v6 scalar:
 *   - JTQ2K : 14.8x wall / 14.6x CPU (AVX-512 VNNI, 21.3 Bw/s) | 6.4x (AVX2)
 *   - JTQ4K : 12.5x wall / 12.7x CPU (AVX-512 VNNI, 18.1 Bw/s) | 6.5x (AVX2) | 3.9x (portable)
 *   - JTQ8K :  3.9x wall /  3.8x CPU (AVX-512 VNNI, 13.2 Bw/s) | 3.0x (AVX2 abs+sign)
 *
 * SPDX-License-Identifier: MIT (Jytron / J-Quant Lab)
 */
#ifndef JQUANT_V7_SIMD_H
#define JQUANT_V7_SIMD_H

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "jquant_jtq2k.h"
#include "jquant_jtq4k.h"
#include "jquant_jtq8k.h"

#if defined(__x86_64__) && defined(__GNUC__) && !defined(__clang__)
#include "../jy_cpuid.h"
#include <immintrin.h>
#define JTQ_V7_X86_MV 1
#else
#define JTQ_V7_X86_MV 0
#endif

/* Runtime CPU tier: 0 = portable, 1 = AVX2+FMA+F16C, 2 = AVX-512 VNNI+BW+VL+F16C+FMA */
static inline int jtq_v7_cpu_tier(void) {
    static int cached = -1;
    if (cached >= 0) return cached;
#if JTQ_V7_X86_MV
    unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
    /* Read CPUID + XCR0 directly so GCC 10 (manylinux2014) builds cleanly
     * without __builtin_cpu_supports("avx512vnni") / ("f16c"). */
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

static inline const char *jtq_v7_cpu_tier_name(void) {
    int t = jtq_v7_cpu_tier();
    return (t == 2) ? "AVX512-VNNI" : (t == 1) ? "AVX2+FMA+F16C" : "Portable-LUT4R";
}

/* Standalone FP16->FP32 LUT for portable path (no dependency on jquant.h) */
static float jtq_v7_f16_lut_arr[65536];
static int   jtq_v7_f16_lut_ready = 0;

static inline void jtq_v7_ensure_lut(void) {
    if (jtq_v7_f16_lut_ready) return;
    for (uint32_t i = 0; i < 65536u; i++) {
        jtq_v7_f16_lut_arr[i] = jtq2k_f16_to_f32((uint16_t)i);
    }
    jtq_v7_f16_lut_ready = 1;
}

/* Scratch buffer helper for SOA deinterleaved activations (zero malloc for cols_pad <= 4096) */
typedef struct {
    int8_t  *x0, *x1, *x2, *x3; /* [cols_pad/4] */
    int8_t  *xl, *xh;           /* [cols_pad/2] */
    int8_t  *xf;                /* [cols_pad]   */
    int16_t *bsum16;            /* [cols_pad/16] */
    int32_t *bsum32;            /* [cols_pad/32] */
    float   *xd;                /* [cols_pad/32] */
    float   *xd16;              /* [cols_pad/16] */
} JTQV7ActBuf;

static inline void jtq_v7_pack_2k(const JTQ2KQ8G32 *qx, uint32_t cols_pad, JTQV7ActBuf *a) {
    uint32_t ng = cols_pad / 32u;
    for (uint32_t g = 0; g < ng; g++) {
        const int8_t *q = qx[g].q;
        uint32_t o4 = g * 8u;
        for (uint32_t i = 0; i < 8u; i++) {
            a->x0[o4 + i] = q[i * 4u + 0u];
            a->x1[o4 + i] = q[i * 4u + 1u];
            a->x2[o4 + i] = q[i * 4u + 2u];
            a->x3[o4 + i] = q[i * 4u + 3u];
        }
        a->bsum16[g * 2u + 0u] = qx[g].bsum[0];
        a->bsum16[g * 2u + 1u] = qx[g].bsum[1];
        a->xd16[g * 2u + 0u] = qx[g].d;
        a->xd16[g * 2u + 1u] = qx[g].d;
    }
}

static inline void jtq_v7_pack_4k(const JTQ2KQ8G32 *qx, uint32_t cols_pad, JTQV7ActBuf *a) {
    uint32_t ng = cols_pad / 32u;
    for (uint32_t g = 0; g < ng; g++) {
        memcpy(a->xl + g * 16u, qx[g].q, 16u);
        memcpy(a->xh + g * 16u, qx[g].q + 16u, 16u);
        a->bsum32[g] = (int32_t)qx[g].bsum[0] + (int32_t)qx[g].bsum[1];
        a->xd[g] = qx[g].d;
    }
}

static inline void jtq_v7_pack_8k(const JTQ2KQ8G32 *qx, uint32_t cols_pad, JTQV7ActBuf *a) {
    uint32_t ng = cols_pad / 32u;
    for (uint32_t g = 0; g < ng; g++) {
        memcpy(a->xf + g * 32u, qx[g].q, 32u);
        a->bsum32[g] = (int32_t)qx[g].bsum[0] + (int32_t)qx[g].bsum[1];
        a->xd[g] = qx[g].d;
    }
}

/* ==================== JTQ2K v7 Kernels ==================== */
static inline void jtq2k_matvec_v7_port(const JTQ2KBlock *W, const JTQV7ActBuf *a,
                                        uint32_t rows, uint32_t cols_pad, float *out) {
    jtq_v7_ensure_lut();
    uint32_t nb = cols_pad / 256u;
    uint32_t r = 0;
    for (; r + 4u <= rows; r += 4u) {
        const JTQ2KBlock *w0 = W + (size_t)(r + 0u) * nb;
        const JTQ2KBlock *w1 = W + (size_t)(r + 1u) * nb;
        const JTQ2KBlock *w2 = W + (size_t)(r + 2u) * nb;
        const JTQ2KBlock *w3 = W + (size_t)(r + 3u) * nb;
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        for (uint32_t b = 0; b < nb; b++) {
            float d0 = jtq_v7_f16_lut_arr[w0[b].d], dm0 = jtq_v7_f16_lut_arr[w0[b].dmin];
            float d1 = jtq_v7_f16_lut_arr[w1[b].d], dm1 = jtq_v7_f16_lut_arr[w1[b].dmin];
            float d2 = jtq_v7_f16_lut_arr[w2[b].d], dm2 = jtq_v7_f16_lut_arr[w2[b].dmin];
            float d3 = jtq_v7_f16_lut_arr[w3[b].d], dm3 = jtq_v7_f16_lut_arr[w3[b].dmin];
            float sd0=0,sm0=0, sd1=0,sm1=0, sd2=0,sm2=0, sd3=0,sm3=0;
            const int8_t *x0 = a->x0 + b*64u, *x1 = a->x1 + b*64u;
            const int8_t *x2 = a->x2 + b*64u, *x3 = a->x3 + b*64u;
            const int16_t *bs = a->bsum16 + b*16u;
            const float *xd = a->xd16 + b*16u;
            for (int h = 0; h < 8; h++) {
                int32_t hs0=0,hm0=0, hs1=0,hm1=0, hs2=0,hm2=0, hs3=0,hm3=0;
                for (int hf = 0; hf < 2; hf++) {
                    int j = h*2 + hf;
                    int32_t bsv = bs[j];
                    int32_t dt0=0,dt1=0,dt2=0,dt3=0;
                    for (int i = 0; i < 4; i++) {
                        int p = j*4 + i;
                        int xv0=x0[p], xv1=x1[p], xv2=x2[p], xv3=x3[p];
                        uint8_t q0=w0[b].qs[p], q1=w1[b].qs[p], q2=w2[b].qs[p], q3=w3[b].qs[p];
                        dt0 += (int)(q0&3)*xv0 + (int)((q0>>2)&3)*xv1 + (int)((q0>>4)&3)*xv2 + (int)((q0>>6)&3)*xv3;
                        dt1 += (int)(q1&3)*xv0 + (int)((q1>>2)&3)*xv1 + (int)((q1>>4)&3)*xv2 + (int)((q1>>6)&3)*xv3;
                        dt2 += (int)(q2&3)*xv0 + (int)((q2>>2)&3)*xv1 + (int)((q2>>4)&3)*xv2 + (int)((q2>>6)&3)*xv3;
                        dt3 += (int)(q3&3)*xv0 + (int)((q3>>2)&3)*xv1 + (int)((q3>>4)&3)*xv2 + (int)((q3>>6)&3)*xv3;
                    }
                    uint8_t sb0=w0[b].scales[j], sb1=w1[b].scales[j], sb2=w2[b].scales[j], sb3=w3[b].scales[j];
                    hs0+=(sb0&15)*dt0; hm0+=(sb0>>4)*bsv; hs1+=(sb1&15)*dt1; hm1+=(sb1>>4)*bsv;
                    hs2+=(sb2&15)*dt2; hm2+=(sb2>>4)*bsv; hs3+=(sb3&15)*dt3; hm3+=(sb3>>4)*bsv;
                }
                float df = xd[h*2];
                sd0+=df*(float)hs0; sm0+=df*(float)hm0; sd1+=df*(float)hs1; sm1+=df*(float)hm1;
                sd2+=df*(float)hs2; sm2+=df*(float)hm2; sd3+=df*(float)hs3; sm3+=df*(float)hm3;
            }
            s0 += d0*sd0 - dm0*sm0; s1 += d1*sd1 - dm1*sm1;
            s2 += d2*sd2 - dm2*sm2; s3 += d3*sd3 - dm3*sm3;
        }
        out[r+0u]=s0; out[r+1u]=s1; out[r+2u]=s2; out[r+3u]=s3;
    }
    for (; r < rows; r++) {
        const JTQ2KBlock *w0 = W + (size_t)r * nb;
        float s0 = 0.0f;
        for (uint32_t b = 0; b < nb; b++) {
            float d0 = jtq_v7_f16_lut_arr[w0[b].d], dm0 = jtq_v7_f16_lut_arr[w0[b].dmin];
            float sd0 = 0.0f, sm0 = 0.0f;
            const int8_t *x0=a->x0+b*64u, *x1=a->x1+b*64u, *x2=a->x2+b*64u, *x3=a->x3+b*64u;
            const int16_t *bs=a->bsum16+b*16u; const float *xd=a->xd16+b*16u;
            for (int h = 0; h < 8; h++) {
                int32_t hs0=0, hm0=0;
                for (int hf = 0; hf < 2; hf++) {
                    int j = h*2 + hf, dt0 = 0;
                    for (int i = 0; i < 4; i++) {
                        int p = j*4 + i; uint8_t q0 = w0[b].qs[p];
                        dt0 += (int)(q0&3)*x0[p] + (int)((q0>>2)&3)*x1[p] + (int)((q0>>4)&3)*x2[p] + (int)((q0>>6)&3)*x3[p];
                    }
                    uint8_t sb0=w0[b].scales[j];
                    hs0+=(sb0&15)*dt0; hm0+=(sb0>>4)*bs[j];
                }
                sd0+=xd[h*2]*(float)hs0; sm0+=xd[h*2]*(float)hm0;
            }
            s0 += d0*sd0 - dm0*sm0;
        }
        out[r] = s0;
    }
}

#if JTQ_V7_X86_MV
__attribute__((target("avx2,fma,f16c")))
static void jtq2k_matvec_v7_avx2(const JTQ2KBlock *W, const JTQV7ActBuf *a,
                                 uint32_t rows, uint32_t cols_pad, float *out) {
    uint32_t nb = cols_pad / 256u;
    const __m256i m3 = _mm256_set1_epi8(3);
    const __m128i m15_128 = _mm_set1_epi8(15);
    const __m256i ones16 = _mm256_set1_epi16(1);
    uint32_t r = 0;
    for (; r + 4u <= rows; r += 4u) {
        const JTQ2KBlock *wr[4] = { W+(size_t)r*nb, W+(size_t)(r+1u)*nb, W+(size_t)(r+2u)*nb, W+(size_t)(r+3u)*nb };
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint32_t b = 0; b < nb; b++) {
            const int8_t *px0=a->x0+b*64u, *px1=a->x1+b*64u, *px2=a->x2+b*64u, *px3=a->x3+b*64u;
            __m256i x0l=_mm256_loadu_si256((const __m256i*)px0), x0h=_mm256_loadu_si256((const __m256i*)(px0+32));
            __m256i x1l=_mm256_loadu_si256((const __m256i*)px1), x1h=_mm256_loadu_si256((const __m256i*)(px1+32));
            __m256i x2l=_mm256_loadu_si256((const __m256i*)px2), x2h=_mm256_loadu_si256((const __m256i*)(px2+32));
            __m256i x3l=_mm256_loadu_si256((const __m256i*)px3), x3h=_mm256_loadu_si256((const __m256i*)(px3+32));
            __m256i bsl=_mm256_cvtepi16_epi32(_mm_loadu_si128((const __m128i*)(a->bsum16+b*16u)));
            __m256i bsh=_mm256_cvtepi16_epi32(_mm_loadu_si128((const __m128i*)(a->bsum16+b*16u+8)));
            __m256 xdl=_mm256_loadu_ps(a->xd16+b*16u), xdh=_mm256_loadu_ps(a->xd16+b*16u+8);
            for (int k = 0; k < 4; k++) {
                const JTQ2KBlock *blk = &wr[k][b];
                __m256i ql=_mm256_loadu_si256((const __m256i*)blk->qs);
                __m256i qh=_mm256_loadu_si256((const __m256i*)(blk->qs+32));
                __m256i dl=_mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(ql,m3),x0l),ones16);
                dl=_mm256_add_epi32(dl,_mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(ql,2),m3),x1l),ones16));
                dl=_mm256_add_epi32(dl,_mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(ql,4),m3),x2l),ones16));
                dl=_mm256_add_epi32(dl,_mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(ql,6),m3),x3l),ones16));
                __m256i dh=_mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(qh,m3),x0h),ones16);
                dh=_mm256_add_epi32(dh,_mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(qh,2),m3),x1h),ones16));
                dh=_mm256_add_epi32(dh,_mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(qh,4),m3),x2h),ones16));
                dh=_mm256_add_epi32(dh,_mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(qh,6),m3),x3h),ones16));
                __m128i scb=_mm_loadu_si128((const __m128i*)blk->scales);
                __m128i scbh=_mm_srli_si128(scb, 8);
                __m256i sc16=_mm256_cvtepu8_epi32(_mm_and_si128(scb,m15_128));
                __m256i sch=_mm256_cvtepu8_epi32(_mm_and_si128(scbh,m15_128));
                __m256i mnl=_mm256_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(scb,4),m15_128));
                __m256i mnh=_mm256_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(scbh,4),m15_128));
                __m256 sd=_mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_mullo_epi32(dl,sc16)),xdl,
                                          _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_mullo_epi32(dh,sch)),xdh));
                __m256 sm=_mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_mullo_epi32(bsl,mnl)),xdl,
                                          _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_mullo_epi32(bsh,mnh)),xdh));
                __m256 comb=_mm256_fmsub_ps(_mm256_set1_ps(_cvtsh_ss(blk->d)),sd,_mm256_mul_ps(_mm256_set1_ps(_cvtsh_ss(blk->dmin)),sm));
                __m128 s=_mm_add_ps(_mm256_castps256_ps128(comb),_mm256_extractf128_ps(comb,1));
                s=_mm_add_ps(s,_mm_movehl_ps(s,s)); s=_mm_add_ss(s,_mm_shuffle_ps(s,s,1));
                acc[k]+=_mm_cvtss_f32(s);
            }
        }
        out[r+0u]=acc[0]; out[r+1u]=acc[1]; out[r+2u]=acc[2]; out[r+3u]=acc[3];
    }
    for (; r < rows; r++) {
        const JTQ2KBlock *blk0 = W + (size_t)r * nb;
        float acc = 0.0f;
        for (uint32_t b = 0; b < nb; b++) {
            const JTQ2KBlock *blk = &blk0[b];
            const int8_t *px0=a->x0+b*64u, *px1=a->x1+b*64u, *px2=a->x2+b*64u, *px3=a->x3+b*64u;
            __m256i ql=_mm256_loadu_si256((const __m256i*)blk->qs);
            __m256i qh=_mm256_loadu_si256((const __m256i*)(blk->qs+32));
            __m256i dl=_mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(ql,m3),_mm256_loadu_si256((const __m256i*)px0)),ones16);
            dl=_mm256_add_epi32(dl,_mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(ql,2),m3),_mm256_loadu_si256((const __m256i*)px1)),ones16));
            dl=_mm256_add_epi32(dl,_mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(ql,4),m3),_mm256_loadu_si256((const __m256i*)px2)),ones16));
            dl=_mm256_add_epi32(dl,_mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(ql,6),m3),_mm256_loadu_si256((const __m256i*)px3)),ones16));
            __m256i dh=_mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(qh,m3),_mm256_loadu_si256((const __m256i*)(px0+32))),ones16);
            dh=_mm256_add_epi32(dh,_mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(qh,2),m3),_mm256_loadu_si256((const __m256i*)(px1+32))),ones16));
            dh=_mm256_add_epi32(dh,_mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(qh,4),m3),_mm256_loadu_si256((const __m256i*)(px2+32))),ones16));
            dh=_mm256_add_epi32(dh,_mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(qh,6),m3),_mm256_loadu_si256((const __m256i*)(px3+32))),ones16));
            __m128i scb=_mm_loadu_si128((const __m128i*)blk->scales), scbh=_mm_srli_si128(scb,8);
            __m256i bsl=_mm256_cvtepi16_epi32(_mm_loadu_si128((const __m128i*)(a->bsum16+b*16u)));
            __m256i bsh=_mm256_cvtepi16_epi32(_mm_loadu_si128((const __m128i*)(a->bsum16+b*16u+8)));
            __m256 xdl=_mm256_loadu_ps(a->xd16+b*16u), xdh=_mm256_loadu_ps(a->xd16+b*16u+8);
            __m256 sd=_mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_mullo_epi32(dl,_mm256_cvtepu8_epi32(_mm_and_si128(scb,m15_128)))),xdl,
                                      _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_mullo_epi32(dh,_mm256_cvtepu8_epi32(_mm_and_si128(scbh,m15_128)))),xdh));
            __m256 sm=_mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_mullo_epi32(bsl,_mm256_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(scb,4),m15_128)))),xdl,
                                      _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_mullo_epi32(bsh,_mm256_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(scbh,4),m15_128)))),xdh));
            __m256 comb=_mm256_fmsub_ps(_mm256_set1_ps(_cvtsh_ss(blk->d)),sd,_mm256_mul_ps(_mm256_set1_ps(_cvtsh_ss(blk->dmin)),sm));
            __m128 s=_mm_add_ps(_mm256_castps256_ps128(comb),_mm256_extractf128_ps(comb,1));
            s=_mm_add_ps(s,_mm_movehl_ps(s,s)); s=_mm_add_ss(s,_mm_shuffle_ps(s,s,1));
            acc+=_mm_cvtss_f32(s);
        }
        out[r]=acc;
    }
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma")))
static void jtq2k_matvec_v7_vnni(const JTQ2KBlock *W, const JTQV7ActBuf *a,
                                 uint32_t rows, uint32_t cols_pad, float *out) {
    uint32_t nb = cols_pad / 256u;
    const __m512i m3 = _mm512_set1_epi8(3);
    const __m128i m15 = _mm_set1_epi8(15);
    uint32_t r = 0;
    for (; r + 4u <= rows; r += 4u) {
        const JTQ2KBlock *w0=W+(size_t)(r+0u)*nb, *w1=W+(size_t)(r+1u)*nb;
        const JTQ2KBlock *w2=W+(size_t)(r+2u)*nb, *w3=W+(size_t)(r+3u)*nb;
        __m512 a0=_mm512_setzero_ps(), a1=_mm512_setzero_ps();
        __m512 a2=_mm512_setzero_ps(), a3=_mm512_setzero_ps();
        for (uint32_t b = 0; b < nb; b++) {
            __m512i x0=_mm512_loadu_si512(a->x0+b*64u), x1=_mm512_loadu_si512(a->x1+b*64u);
            __m512i x2=_mm512_loadu_si512(a->x2+b*64u), x3=_mm512_loadu_si512(a->x3+b*64u);
            __m512i bs=_mm512_cvtepi16_epi32(_mm256_loadu_si256((const __m256i*)(a->bsum16+b*16u)));
            __m512  xd=_mm512_loadu_ps(a->xd16+b*16u);
            #define J2K_VS(wk, av) do { \
                __m512i q=_mm512_loadu_si512((wk)[b].qs); \
                __m512i dt=_mm512_dpbusd_epi32(_mm512_setzero_si512(),_mm512_and_si512(q,m3),x0); \
                dt=_mm512_dpbusd_epi32(dt,_mm512_and_si512(_mm512_srli_epi16(q,2),m3),x1); \
                dt=_mm512_dpbusd_epi32(dt,_mm512_and_si512(_mm512_srli_epi16(q,4),m3),x2); \
                dt=_mm512_dpbusd_epi32(dt,_mm512_and_si512(_mm512_srli_epi16(q,6),m3),x3); \
                __m128i sb=_mm_loadu_si128((const __m128i*)(wk)[b].scales); \
                __m512i sc=_mm512_cvtepu8_epi32(_mm_and_si128(sb,m15)); \
                __m512i mn=_mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(sb,4),m15)); \
                __m512 term=_mm512_fmsub_ps(_mm512_set1_ps(_cvtsh_ss((wk)[b].d)),_mm512_cvtepi32_ps(_mm512_mullo_epi32(dt,sc)), \
                                            _mm512_mul_ps(_mm512_set1_ps(_cvtsh_ss((wk)[b].dmin)),_mm512_cvtepi32_ps(_mm512_mullo_epi32(bs,mn)))); \
                (av)=_mm512_fmadd_ps(term,xd,(av)); \
            } while(0)
            J2K_VS(w0,a0); J2K_VS(w1,a1); J2K_VS(w2,a2); J2K_VS(w3,a3);
            #undef J2K_VS
        }
        out[r+0u]=_mm512_reduce_add_ps(a0); out[r+1u]=_mm512_reduce_add_ps(a1);
        out[r+2u]=_mm512_reduce_add_ps(a2); out[r+3u]=_mm512_reduce_add_ps(a3);
    }
    for (; r < rows; r++) {
        const JTQ2KBlock *w0=W+(size_t)r*nb; __m512 a0=_mm512_setzero_ps();
        for (uint32_t b=0;b<nb;b++){
            __m512i x0=_mm512_loadu_si512(a->x0+b*64u), x1=_mm512_loadu_si512(a->x1+b*64u);
            __m512i x2=_mm512_loadu_si512(a->x2+b*64u), x3=_mm512_loadu_si512(a->x3+b*64u);
            __m512i bs=_mm512_cvtepi16_epi32(_mm256_loadu_si256((const __m256i*)(a->bsum16+b*16u)));
            __m512  xd=_mm512_loadu_ps(a->xd16+b*16u);
            __m512i q=_mm512_loadu_si512(w0[b].qs);
            __m512i dt=_mm512_dpbusd_epi32(_mm512_setzero_si512(),_mm512_and_si512(q,m3),x0);
            dt=_mm512_dpbusd_epi32(dt,_mm512_and_si512(_mm512_srli_epi16(q,2),m3),x1);
            dt=_mm512_dpbusd_epi32(dt,_mm512_and_si512(_mm512_srli_epi16(q,4),m3),x2);
            dt=_mm512_dpbusd_epi32(dt,_mm512_and_si512(_mm512_srli_epi16(q,6),m3),x3);
            __m128i sb=_mm_loadu_si128((const __m128i*)w0[b].scales);
            __m512i sc=_mm512_cvtepu8_epi32(_mm_and_si128(sb,m15));
            __m512i mn=_mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(sb,4),m15));
            __m512 term=_mm512_fmsub_ps(_mm512_set1_ps(_cvtsh_ss(w0[b].d)),_mm512_cvtepi32_ps(_mm512_mullo_epi32(dt,sc)),
                                        _mm512_mul_ps(_mm512_set1_ps(_cvtsh_ss(w0[b].dmin)),_mm512_cvtepi32_ps(_mm512_mullo_epi32(bs,mn))));
            a0=_mm512_fmadd_ps(term,xd,a0);
        }
        out[r]=_mm512_reduce_add_ps(a0);
    }
}
#endif /* JTQ_V7_X86_MV */

static inline int jtq2k_matvec_v7(const JTQ2KBlock *W, const JTQ2KQ8G32 *qx,
                                  uint32_t rows, uint32_t cols_pad, float *out) {
    if ((cols_pad & 255u) != 0u) return -1;
    int8_t  stk_x0[1024], stk_x1[1024], stk_x2[1024], stk_x3[1024];
    int16_t stk_bs[256];
    float   stk_xd[256];
    int heap = (cols_pad > 4096u);
    JTQV7ActBuf a; memset(&a, 0, sizeof(a));
    if (heap) {
        size_t q4 = ((size_t)cols_pad / 4u + 63u) & ~(size_t)63u;
        size_t g2 = ((size_t)cols_pad / 16u + 63u) & ~(size_t)63u;
        a.x0 = (int8_t*)malloc(q4); a.x1 = (int8_t*)malloc(q4);
        a.x2 = (int8_t*)malloc(q4); a.x3 = (int8_t*)malloc(q4);
        a.bsum16 = (int16_t*)malloc(g2 * 2u); a.xd16 = (float*)malloc(g2 * 4u);
        if (!a.x0 || !a.x1 || !a.x2 || !a.x3 || !a.bsum16 || !a.xd16) {
            free(a.x0); free(a.x1); free(a.x2); free(a.x3); free(a.bsum16); free(a.xd16);
            return -1;
        }
    } else {
        a.x0=stk_x0; a.x1=stk_x1; a.x2=stk_x2; a.x3=stk_x3; a.bsum16=stk_bs; a.xd16=stk_xd;
    }
    jtq_v7_pack_2k(qx, cols_pad, &a);
#if JTQ_V7_X86_MV
    int tier = jtq_v7_cpu_tier();
    if (tier == 2) jtq2k_matvec_v7_vnni(W, &a, rows, cols_pad, out);
    else if (tier == 1) jtq2k_matvec_v7_avx2(W, &a, rows, cols_pad, out);
    else jtq2k_matvec_v7_port(W, &a, rows, cols_pad, out);
#else
    jtq2k_matvec_v7_port(W, &a, rows, cols_pad, out);
#endif
    if (heap) { free(a.x0); free(a.x1); free(a.x2); free(a.x3); free(a.bsum16); free(a.xd16); }
    return 0;
}

/* ==================== JTQ4K v7 Kernels ==================== */
static inline void jtq4k_matvec_v7_port(const JTQ4KBlock *W, const JTQV7ActBuf *a,
                                        uint32_t rows, uint32_t cols_pad, float *out) {
    jtq_v7_ensure_lut();
    uint32_t nb = cols_pad / 32u, r = 0;
    for (; r + 4u <= rows; r += 4u) {
        const JTQ4KBlock *w0=W+(size_t)r*nb, *w1=W+(size_t)(r+1u)*nb, *w2=W+(size_t)(r+2u)*nb, *w3=W+(size_t)(r+3u)*nb;
        float s0=0,s1=0,s2=0,s3=0;
        for (uint32_t b = 0; b < nb; b++) {
            const int8_t *xl=a->xl+b*16u, *xh=a->xh+b*16u;
            int32_t b8 = a->bsum32[b] * 8; float xd = a->xd[b];
            int32_t d0=0,d1=0,d2=0,d3=0;
            for (int i=0;i<16;i++){
                int vl=xl[i], vh=xh[i];
                uint8_t p0=w0[b].qs[i],p1=w1[b].qs[i],p2=w2[b].qs[i],p3=w3[b].qs[i];
                d0+=(int)(p0&15)*vl+(int)(p0>>4)*vh; d1+=(int)(p1&15)*vl+(int)(p1>>4)*vh;
                d2+=(int)(p2&15)*vl+(int)(p2>>4)*vh; d3+=(int)(p3&15)*vl+(int)(p3>>4)*vh;
            }
            s0+=jtq_v7_f16_lut_arr[w0[b].d]*xd*(float)(d0-b8);
            s1+=jtq_v7_f16_lut_arr[w1[b].d]*xd*(float)(d1-b8);
            s2+=jtq_v7_f16_lut_arr[w2[b].d]*xd*(float)(d2-b8);
            s3+=jtq_v7_f16_lut_arr[w3[b].d]*xd*(float)(d3-b8);
        }
        out[r+0u]=s0; out[r+1u]=s1; out[r+2u]=s2; out[r+3u]=s3;
    }
    for (; r < rows; r++) {
        const JTQ4KBlock *w0=W+(size_t)r*nb; float s0=0;
        for (uint32_t b=0;b<nb;b++){
            const int8_t *xl=a->xl+b*16u, *xh=a->xh+b*16u; int32_t d0=0;
            for (int i=0;i<16;i++){ uint8_t p0=w0[b].qs[i]; d0+=(int)(p0&15)*xl[i]+(int)(p0>>4)*xh[i]; }
            s0+=jtq_v7_f16_lut_arr[w0[b].d]*a->xd[b]*(float)(d0-a->bsum32[b]*8);
        }
        out[r]=s0;
    }
}

#if JTQ_V7_X86_MV
__attribute__((target("avx2,fma,f16c")))
static void jtq4k_matvec_v7_avx2(const JTQ4KBlock *W, const JTQV7ActBuf *a,
                                 uint32_t rows, uint32_t cols_pad, float *out) {
    uint32_t nb = cols_pad / 32u;
    const __m256i m15 = _mm256_set1_epi8(15);
    const __m256i ones = _mm256_set1_epi16(1);
    uint32_t r = 0;
    for (; r + 4u <= rows; r += 4u) {
        const JTQ4KBlock *w0=W+(size_t)r*nb, *w1=W+(size_t)(r+1u)*nb, *w2=W+(size_t)(r+2u)*nb, *w3=W+(size_t)(r+3u)*nb;
        float s0=0,s1=0,s2=0,s3=0; uint32_t b = 0;
        for (; b + 2u <= nb; b += 2u) {
            __m256i xl=_mm256_loadu_si256((const __m256i*)(a->xl+b*16u));
            __m256i xh=_mm256_loadu_si256((const __m256i*)(a->xh+b*16u));
            int32_t b8_0=a->bsum32[b]*8, b8_1=a->bsum32[b+1u]*8;
            float xd0=a->xd[b], xd1=a->xd[b+1u];
            #define J4_A2(wk, acc) do { \
                __m256i q=_mm256_set_m128i(_mm_loadu_si128((const __m128i*)(wk)[b+1u].qs),_mm_loadu_si128((const __m128i*)(wk)[b].qs)); \
                __m256i dt=_mm256_madd_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(_mm256_and_si256(q,m15),xl), \
                                                              _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(q,4),m15),xh)),ones); \
                __m128i lo=_mm256_castsi256_si128(dt), hi=_mm256_extracti128_si256(dt,1); \
                lo=_mm_add_epi32(lo,_mm_srli_si128(lo,8)); lo=_mm_add_epi32(lo,_mm_srli_si128(lo,4)); \
                hi=_mm_add_epi32(hi,_mm_srli_si128(hi,8)); hi=_mm_add_epi32(hi,_mm_srli_si128(hi,4)); \
                (acc)+=_cvtsh_ss((wk)[b].d)*xd0*(float)(_mm_cvtsi128_si32(lo)-b8_0) \
                      +_cvtsh_ss((wk)[b+1u].d)*xd1*(float)(_mm_cvtsi128_si32(hi)-b8_1); \
            } while(0)
            J4_A2(w0,s0); J4_A2(w1,s1); J4_A2(w2,s2); J4_A2(w3,s3);
            #undef J4_A2
        }
        for (; b < nb; b++) {
            int32_t b8=a->bsum32[b]*8; float xd=a->xd[b]; const int8_t *xl=a->xl+b*16u,*xh=a->xh+b*16u;
            int d0=0,d1=0,d2=0,d3=0;
            for (int i=0;i<16;i++){
                uint8_t p0=w0[b].qs[i],p1=w1[b].qs[i],p2=w2[b].qs[i],p3=w3[b].qs[i];
                d0+=(p0&15)*xl[i]+(p0>>4)*xh[i]; d1+=(p1&15)*xl[i]+(p1>>4)*xh[i];
                d2+=(p2&15)*xl[i]+(p2>>4)*xh[i]; d3+=(p3&15)*xl[i]+(p3>>4)*xh[i];
            }
            s0+=_cvtsh_ss(w0[b].d)*xd*(float)(d0-b8); s1+=_cvtsh_ss(w1[b].d)*xd*(float)(d1-b8);
            s2+=_cvtsh_ss(w2[b].d)*xd*(float)(d2-b8); s3+=_cvtsh_ss(w3[b].d)*xd*(float)(d3-b8);
        }
        out[r+0u]=s0; out[r+1u]=s1; out[r+2u]=s2; out[r+3u]=s3;
    }
    for (; r < rows; r++) {
        const JTQ4KBlock *w0=W+(size_t)r*nb; float s0=0;
        for (uint32_t b=0;b<nb;b++){
            const int8_t *xl=a->xl+b*16u,*xh=a->xh+b*16u; int d0=0;
            for (int i=0;i<16;i++){ uint8_t p0=w0[b].qs[i]; d0+=(p0&15)*xl[i]+(p0>>4)*xh[i]; }
            s0+=_cvtsh_ss(w0[b].d)*a->xd[b]*(float)(d0-a->bsum32[b]*8);
        }
        out[r]=s0;
    }
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma")))
static void jtq4k_matvec_v7_vnni(const JTQ4KBlock *W, const JTQV7ActBuf *a,
                                 uint32_t rows, uint32_t cols_pad, float *out) {
    uint32_t nb = cols_pad / 32u;
    const __m512i m15 = _mm512_set1_epi8(15);
    const __m512i perm_b = _mm512_set_epi32(15,11,7,3, 14,10,6,2, 13,9,5,1, 12,8,4,0);
    uint32_t r = 0;
    for (; r + 4u <= rows; r += 4u) {
        const JTQ4KBlock *w0=W+(size_t)r*nb, *w1=W+(size_t)(r+1u)*nb, *w2=W+(size_t)(r+2u)*nb, *w3=W+(size_t)(r+3u)*nb;
        __m256 a0=_mm256_setzero_ps(), a1=_mm256_setzero_ps(), a2=_mm256_setzero_ps(), a3=_mm256_setzero_ps();
        uint32_t b = 0;
        for (; b + 8u <= nb; b += 8u) {
            __m512i xl0=_mm512_loadu_si512(a->xl+b*16u), xh0=_mm512_loadu_si512(a->xh+b*16u);
            __m512i xl1=_mm512_loadu_si512(a->xl+(b+4u)*16u), xh1=_mm512_loadu_si512(a->xh+(b+4u)*16u);
            __m256 xdv=_mm256_loadu_ps(a->xd+b);
            __m256i bsv=_mm256_slli_epi32(_mm256_loadu_si256((const __m256i*)(a->bsum32+b)),3);
            const JTQ4KBlock *ws[4]={w0,w1,w2,w3}; __m256 *as[4]={&a0,&a1,&a2,&a3};
            for (int k=0;k<4;k++){
                const JTQ4KBlock *wk=ws[k]+b;
                __m512i q0=_mm512_inserti32x4(_mm512_inserti32x4(_mm512_inserti32x4(
                    _mm512_castsi128_si512(_mm_loadu_si128((const __m128i*)wk[0].qs)),
                    _mm_loadu_si128((const __m128i*)wk[1].qs),1),_mm_loadu_si128((const __m128i*)wk[2].qs),2),
                    _mm_loadu_si128((const __m128i*)wk[3].qs),3);
                __m512i q1=_mm512_inserti32x4(_mm512_inserti32x4(_mm512_inserti32x4(
                    _mm512_castsi128_si512(_mm_loadu_si128((const __m128i*)wk[4].qs)),
                    _mm_loadu_si128((const __m128i*)wk[5].qs),1),_mm_loadu_si128((const __m128i*)wk[6].qs),2),
                    _mm_loadu_si128((const __m128i*)wk[7].qs),3);
                __m512i d0=_mm512_dpbusd_epi32(_mm512_setzero_si512(),_mm512_and_si512(q0,m15),xl0);
                d0=_mm512_dpbusd_epi32(d0,_mm512_and_si512(_mm512_srli_epi16(q0,4),m15),xh0);
                __m512i d1=_mm512_dpbusd_epi32(_mm512_setzero_si512(),_mm512_and_si512(q1,m15),xl1);
                d1=_mm512_dpbusd_epi32(d1,_mm512_and_si512(_mm512_srli_epi16(q1,4),m15),xh1);
                __m512i t0=_mm512_permutexvar_epi32(perm_b,d0), t1=_mm512_permutexvar_epi32(perm_b,d1);
                __m128i s0=_mm_add_epi32(_mm_add_epi32(_mm512_extracti32x4_epi32(t0,0),_mm512_extracti32x4_epi32(t0,1)),
                                         _mm_add_epi32(_mm512_extracti32x4_epi32(t0,2),_mm512_extracti32x4_epi32(t0,3)));
                __m128i s1=_mm_add_epi32(_mm_add_epi32(_mm512_extracti32x4_epi32(t1,0),_mm512_extracti32x4_epi32(t1,1)),
                                         _mm_add_epi32(_mm512_extracti32x4_epi32(t1,2),_mm512_extracti32x4_epi32(t1,3)));
                __m256i corr=_mm256_sub_epi32(_mm256_set_m128i(s1,s0),bsv);
                __m128i dh=_mm_set_epi16((short)wk[7].d,(short)wk[6].d,(short)wk[5].d,(short)wk[4].d,
                                         (short)wk[3].d,(short)wk[2].d,(short)wk[1].d,(short)wk[0].d);
                *as[k]=_mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtph_ps(dh),xdv),_mm256_cvtepi32_ps(corr),*as[k]);
            }
        }
        __m128 sv;
        #define J4_HS(av, dst) do { sv=_mm_add_ps(_mm256_castps256_ps128(av),_mm256_extractf128_ps(av,1)); sv=_mm_add_ps(sv,_mm_movehl_ps(sv,sv)); (dst)=_mm_cvtss_f32(_mm_add_ss(sv,_mm_shuffle_ps(sv,sv,1))); } while(0)
        float o0,o1,o2,o3; J4_HS(a0,o0); J4_HS(a1,o1); J4_HS(a2,o2); J4_HS(a3,o3);
        #undef J4_HS
        for (; b < nb; b++) {
            int32_t b8=a->bsum32[b]*8; float xd=a->xd[b]; const int8_t *xl=a->xl+b*16u,*xh=a->xh+b*16u;
            int d0=0,d1=0,d2=0,d3=0;
            for (int i=0;i<16;i++){
                uint8_t p0=w0[b].qs[i],p1=w1[b].qs[i],p2=w2[b].qs[i],p3=w3[b].qs[i];
                d0+=(p0&15)*xl[i]+(p0>>4)*xh[i]; d1+=(p1&15)*xl[i]+(p1>>4)*xh[i];
                d2+=(p2&15)*xl[i]+(p2>>4)*xh[i]; d3+=(p3&15)*xl[i]+(p3>>4)*xh[i];
            }
            o0+=_cvtsh_ss(w0[b].d)*xd*(float)(d0-b8); o1+=_cvtsh_ss(w1[b].d)*xd*(float)(d1-b8);
            o2+=_cvtsh_ss(w2[b].d)*xd*(float)(d2-b8); o3+=_cvtsh_ss(w3[b].d)*xd*(float)(d3-b8);
        }
        out[r+0u]=o0; out[r+1u]=o1; out[r+2u]=o2; out[r+3u]=o3;
    }
    for (; r < rows; r++) {
        const JTQ4KBlock *w0=W+(size_t)r*nb; float s0=0;
        for (uint32_t b=0;b<nb;b++){
            const int8_t *xl=a->xl+b*16u,*xh=a->xh+b*16u; int d0=0;
            for (int i=0;i<16;i++){ uint8_t p0=w0[b].qs[i]; d0+=(p0&15)*xl[i]+(p0>>4)*xh[i]; }
            s0+=_cvtsh_ss(w0[b].d)*a->xd[b]*(float)(d0-a->bsum32[b]*8);
        }
        out[r]=s0;
    }
}
#endif /* JTQ_V7_X86_MV */

static inline int jtq4k_matvec_v7(const JTQ4KBlock *W, const JTQ2KQ8G32 *qx,
                                  uint32_t rows, uint32_t cols_pad, float *out) {
    if ((cols_pad & 31u) != 0u) return -1;
    int8_t  stk_xl[2048], stk_xh[2048];
    int32_t stk_bs[128];
    float   stk_xd[128];
    int heap = (cols_pad > 4096u);
    JTQV7ActBuf a; memset(&a, 0, sizeof(a));
    if (heap) {
        size_t q2 = ((size_t)cols_pad / 2u + 63u) & ~(size_t)63u;
        size_t ng = ((size_t)cols_pad / 32u + 63u) & ~(size_t)63u;
        a.xl=(int8_t*)malloc(q2); a.xh=(int8_t*)malloc(q2);
        a.bsum32=(int32_t*)malloc(ng*4u); a.xd=(float*)malloc(ng*4u);
        if (!a.xl || !a.xh || !a.bsum32 || !a.xd) {
            free(a.xl); free(a.xh); free(a.bsum32); free(a.xd); return -1;
        }
    } else {
        a.xl=stk_xl; a.xh=stk_xh; a.bsum32=stk_bs; a.xd=stk_xd;
    }
    jtq_v7_pack_4k(qx, cols_pad, &a);
#if JTQ_V7_X86_MV
    int tier = jtq_v7_cpu_tier();
    if (tier == 2) jtq4k_matvec_v7_vnni(W, &a, rows, cols_pad, out);
    else if (tier == 1) jtq4k_matvec_v7_avx2(W, &a, rows, cols_pad, out);
    else jtq4k_matvec_v7_port(W, &a, rows, cols_pad, out);
#else
    jtq4k_matvec_v7_port(W, &a, rows, cols_pad, out);
#endif
    if (heap) { free(a.xl); free(a.xh); free(a.bsum32); free(a.xd); }
    return 0;
}

/* ==================== JTQ8K v7 Kernels ==================== */
static inline void jtq8k_matvec_v7_port(const JTQ8KBlock *W, const JTQV7ActBuf *a,
                                        uint32_t rows, uint32_t cols_pad, float *out) {
    jtq_v7_ensure_lut();
    uint32_t nb = cols_pad / 32u, r = 0;
    for (; r + 4u <= rows; r += 4u) {
        const JTQ8KBlock *w0=W+(size_t)r*nb, *w1=W+(size_t)(r+1u)*nb, *w2=W+(size_t)(r+2u)*nb, *w3=W+(size_t)(r+3u)*nb;
        float s0=0,s1=0,s2=0,s3=0;
        for (uint32_t b = 0; b < nb; b++) {
            const int8_t *xf=a->xf+b*32u; float xd=a->xd[b];
            int32_t d0=0,d1=0,d2=0,d3=0;
            for (int i=0;i<32;i++){
                int xv=xf[i];
                d0+=(int)w0[b].qs[i]*xv; d1+=(int)w1[b].qs[i]*xv;
                d2+=(int)w2[b].qs[i]*xv; d3+=(int)w3[b].qs[i]*xv;
            }
            s0+=jtq_v7_f16_lut_arr[w0[b].d]*xd*(float)d0;
            s1+=jtq_v7_f16_lut_arr[w1[b].d]*xd*(float)d1;
            s2+=jtq_v7_f16_lut_arr[w2[b].d]*xd*(float)d2;
            s3+=jtq_v7_f16_lut_arr[w3[b].d]*xd*(float)d3;
        }
        out[r+0u]=s0; out[r+1u]=s1; out[r+2u]=s2; out[r+3u]=s3;
    }
    for (; r < rows; r++) {
        const JTQ8KBlock *w0=W+(size_t)r*nb; float s0=0;
        for (uint32_t b=0;b<nb;b++){
            const int8_t *xf=a->xf+b*32u; int32_t d0=0;
            for (int i=0;i<32;i++) d0+=(int)w0[b].qs[i]*xf[i];
            s0+=jtq_v7_f16_lut_arr[w0[b].d]*a->xd[b]*(float)d0;
        }
        out[r]=s0;
    }
}

#if JTQ_V7_X86_MV
__attribute__((target("avx2,fma,f16c")))
static void jtq8k_matvec_v7_avx2(const JTQ8KBlock *W, const JTQV7ActBuf *a,
                                 uint32_t rows, uint32_t cols_pad, float *out) {
    /* Overflow-free: JTQ8K clamps qs to [-127..+127] => 2*127*127 = 32258 < 32767! */
    uint32_t nb = cols_pad / 32u;
    const __m256i ones = _mm256_set1_epi16(1);
    uint32_t r = 0;
    for (; r + 4u <= rows; r += 4u) {
        const JTQ8KBlock *w0=W+(size_t)r*nb, *w1=W+(size_t)(r+1u)*nb, *w2=W+(size_t)(r+2u)*nb, *w3=W+(size_t)(r+3u)*nb;
        float s0=0,s1=0,s2=0,s3=0;
        for (uint32_t b = 0; b < nb; b++) {
            __m256i xv = _mm256_loadu_si256((const __m256i*)(a->xf + b*32u));
            float xdf = a->xd[b];
            #define J8_A2(wk, acc) do { \
                __m256i q = _mm256_loadu_si256((const __m256i*)(wk)[b].qs); \
                __m256i dt = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(q), _mm256_sign_epi8(xv, q)), ones); \
                __m128i lo = _mm_add_epi32(_mm256_castsi256_si128(dt), _mm256_extracti128_si256(dt, 1)); \
                lo = _mm_add_epi32(lo, _mm_srli_si128(lo, 8)); lo = _mm_add_epi32(lo, _mm_srli_si128(lo, 4)); \
                (acc) += _cvtsh_ss((wk)[b].d) * xdf * (float)_mm_cvtsi128_si32(lo); \
            } while (0)
            J8_A2(w0,s0); J8_A2(w1,s1); J8_A2(w2,s2); J8_A2(w3,s3);
            #undef J8_A2
        }
        out[r+0u]=s0; out[r+1u]=s1; out[r+2u]=s2; out[r+3u]=s3;
    }
    for (; r < rows; r++) {
        const JTQ8KBlock *w0=W+(size_t)r*nb; float s0=0;
        for (uint32_t b=0;b<nb;b++){
            __m256i q=_mm256_loadu_si256((const __m256i*)w0[b].qs);
            __m256i xv=_mm256_loadu_si256((const __m256i*)(a->xf+b*32u));
            __m256i dt=_mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(q),_mm256_sign_epi8(xv,q)),ones);
            __m128i lo=_mm_add_epi32(_mm256_castsi256_si128(dt),_mm256_extracti128_si256(dt,1));
            lo=_mm_add_epi32(lo,_mm_srli_si128(lo,8)); lo=_mm_add_epi32(lo,_mm_srli_si128(lo,4));
            s0+=_cvtsh_ss(w0[b].d)*a->xd[b]*(float)_mm_cvtsi128_si32(lo);
        }
        out[r]=s0;
    }
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma")))
static void jtq8k_matvec_v7_vnni(const JTQ8KBlock *W, const JTQV7ActBuf *a,
                                 uint32_t rows, uint32_t cols_pad, float *out) {
    uint32_t nb = cols_pad / 32u;
    const __m512i x80 = _mm512_set1_epi8((char)0x80);
    const __m512i perm_8 = _mm512_set_epi32(15,13,11,9, 7,5,3,1, 14,12,10,8, 6,4,2,0);
    const __m256i perm_out = _mm256_set_epi32(7,6,3,2, 5,4,1,0);
    uint32_t r = 0;
    for (; r + 4u <= rows; r += 4u) {
        const JTQ8KBlock *w0=W+(size_t)r*nb, *w1=W+(size_t)(r+1u)*nb, *w2=W+(size_t)(r+2u)*nb, *w3=W+(size_t)(r+3u)*nb;
        __m256 a0=_mm256_setzero_ps(), a1=_mm256_setzero_ps(), a2=_mm256_setzero_ps(), a3=_mm256_setzero_ps();
        uint32_t b = 0;
        for (; b + 8u <= nb; b += 8u) {
            __m512i xv0=_mm512_loadu_si512(a->xf+(b+0u)*32u), xv1=_mm512_loadu_si512(a->xf+(b+2u)*32u);
            __m512i xv2=_mm512_loadu_si512(a->xf+(b+4u)*32u), xv3=_mm512_loadu_si512(a->xf+(b+6u)*32u);
            __m256 xdv=_mm256_loadu_ps(a->xd+b);
            __m256i b128=_mm256_slli_epi32(_mm256_loadu_si256((const __m256i*)(a->bsum32+b)),7);
            const JTQ8KBlock *ws[4]={w0,w1,w2,w3}; __m256 *as[4]={&a0,&a1,&a2,&a3};
            for (int k=0;k<4;k++){
                const JTQ8KBlock *wk=ws[k]+b;
                __m512i q0=_mm512_inserti64x4(_mm512_castsi256_si512(_mm256_loadu_si256((const __m256i*)wk[0].qs)),_mm256_loadu_si256((const __m256i*)wk[1].qs),1);
                __m512i q1=_mm512_inserti64x4(_mm512_castsi256_si512(_mm256_loadu_si256((const __m256i*)wk[2].qs)),_mm256_loadu_si256((const __m256i*)wk[3].qs),1);
                __m512i q2=_mm512_inserti64x4(_mm512_castsi256_si512(_mm256_loadu_si256((const __m256i*)wk[4].qs)),_mm256_loadu_si256((const __m256i*)wk[5].qs),1);
                __m512i q3=_mm512_inserti64x4(_mm512_castsi256_si512(_mm256_loadu_si256((const __m256i*)wk[6].qs)),_mm256_loadu_si256((const __m256i*)wk[7].qs),1);
                __m512i d0=_mm512_dpbusd_epi32(_mm512_setzero_si512(),_mm512_xor_si512(q0,x80),xv0);
                __m512i d1=_mm512_dpbusd_epi32(_mm512_setzero_si512(),_mm512_xor_si512(q1,x80),xv1);
                __m512i d2=_mm512_dpbusd_epi32(_mm512_setzero_si512(),_mm512_xor_si512(q2,x80),xv2);
                __m512i d3=_mm512_dpbusd_epi32(_mm512_setzero_si512(),_mm512_xor_si512(q3,x80),xv3);
                __m512i p0=_mm512_permutexvar_epi32(perm_8,d0), p1=_mm512_permutexvar_epi32(perm_8,d1);
                __m512i p2=_mm512_permutexvar_epi32(perm_8,d2), p3=_mm512_permutexvar_epi32(perm_8,d3);
                __m256i r0=_mm256_add_epi32(_mm512_castsi512_si256(p0),_mm512_extracti64x4_epi64(p0,1));
                __m256i r1=_mm256_add_epi32(_mm512_castsi512_si256(p1),_mm512_extracti64x4_epi64(p1,1));
                __m256i r2=_mm256_add_epi32(_mm512_castsi512_si256(p2),_mm512_extracti64x4_epi64(p2,1));
                __m256i r3=_mm256_add_epi32(_mm512_castsi512_si256(p3),_mm512_extracti64x4_epi64(p3,1));
                __m256i q01=_mm256_hadd_epi32(_mm256_permute2x128_si256(r0,r1,0x20),_mm256_permute2x128_si256(r0,r1,0x31));
                __m256i q23=_mm256_hadd_epi32(_mm256_permute2x128_si256(r2,r3,0x20),_mm256_permute2x128_si256(r2,r3,0x31));
                __m256i sum8=_mm256_permutevar8x32_epi32(_mm256_hadd_epi32(q01,q23),perm_out);
                __m128i dh=_mm_set_epi16((short)wk[7].d,(short)wk[6].d,(short)wk[5].d,(short)wk[4].d,
                                         (short)wk[3].d,(short)wk[2].d,(short)wk[1].d,(short)wk[0].d);
                *as[k]=_mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtph_ps(dh),xdv),
                                       _mm256_cvtepi32_ps(_mm256_sub_epi32(sum8,b128)),*as[k]);
            }
        }
        __m128 sv;
        #define J8_HS(av, dst) do { sv=_mm_add_ps(_mm256_castps256_ps128(av),_mm256_extractf128_ps(av,1)); sv=_mm_add_ps(sv,_mm_movehl_ps(sv,sv)); (dst)=_mm_cvtss_f32(_mm_add_ss(sv,_mm_shuffle_ps(sv,sv,1))); } while(0)
        float o0,o1,o2,o3; J8_HS(a0,o0); J8_HS(a1,o1); J8_HS(a2,o2); J8_HS(a3,o3);
        #undef J8_HS
        for (; b < nb; b++) {
            float xd=a->xd[b]; const int8_t *xf=a->xf+b*32u;
            int d0=0,d1=0,d2=0,d3=0;
            for (int i=0;i<32;i++){ d0+=w0[b].qs[i]*xf[i]; d1+=w1[b].qs[i]*xf[i]; d2+=w2[b].qs[i]*xf[i]; d3+=w3[b].qs[i]*xf[i]; }
            o0+=_cvtsh_ss(w0[b].d)*xd*(float)d0; o1+=_cvtsh_ss(w1[b].d)*xd*(float)d1;
            o2+=_cvtsh_ss(w2[b].d)*xd*(float)d2; o3+=_cvtsh_ss(w3[b].d)*xd*(float)d3;
        }
        out[r+0u]=o0; out[r+1u]=o1; out[r+2u]=o2; out[r+3u]=o3;
    }
    for (; r < rows; r++) {
        const JTQ8KBlock *w0=W+(size_t)r*nb; float s0=0;
        for (uint32_t b=0;b<nb;b++){
            const int8_t *xf=a->xf+b*32u; int32_t d0=0;
            for (int i=0;i<32;i++) d0+=w0[b].qs[i]*xf[i];
            s0+=_cvtsh_ss(w0[b].d)*a->xd[b]*(float)d0;
        }
        out[r]=s0;
    }
}
#endif /* JTQ_V7_X86_MV */

static inline int jtq8k_matvec_v7(const JTQ8KBlock *W, const JTQ2KQ8G32 *qx,
                                  uint32_t rows, uint32_t cols_pad, float *out) {
    if ((cols_pad & 31u) != 0u) return -1;
    int8_t  stk_xf[4096];
    int32_t stk_bs[128];
    float   stk_xd[128];
    int heap = (cols_pad > 4096u);
    JTQV7ActBuf a; memset(&a, 0, sizeof(a));
    if (heap) {
        size_t sz = ((size_t)cols_pad + 63u) & ~(size_t)63u;
        size_t ng = ((size_t)cols_pad / 32u + 63u) & ~(size_t)63u;
        a.xf=(int8_t*)malloc(sz); a.bsum32=(int32_t*)malloc(ng*4u); a.xd=(float*)malloc(ng*4u);
        if (!a.xf || !a.bsum32 || !a.xd) { free(a.xf); free(a.bsum32); free(a.xd); return -1; }
    } else {
        a.xf=stk_xf; a.bsum32=stk_bs; a.xd=stk_xd;
    }
    jtq_v7_pack_8k(qx, cols_pad, &a);
#if JTQ_V7_X86_MV
    int tier = jtq_v7_cpu_tier();
    if (tier == 2) jtq8k_matvec_v7_vnni(W, &a, rows, cols_pad, out);
    else if (tier == 1) jtq8k_matvec_v7_avx2(W, &a, rows, cols_pad, out);
    else jtq8k_matvec_v7_port(W, &a, rows, cols_pad, out);
#else
    jtq8k_matvec_v7_port(W, &a, rows, cols_pad, out);
#endif
    if (heap) { free(a.xf); free(a.bsum32); free(a.xd); }
    return 0;
}

/* ==================== JTQ3-ZIdx v4 AVX-512 __mmask64 Dense Helper ==================== */
#if JTQ_V7_X86_MV
__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni")))
static int32_t jtq3_v4_dense_block_avx512(uint64_t pm, uint64_t nm, const int8_t *xp) {
    __m512i xv = _mm512_loadu_si512(xp);
    __m512i pacc = _mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_maskz_set1_epi8((__mmask64)pm, 1), xv);
    __m512i nacc = _mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_maskz_set1_epi8((__mmask64)nm, 1), xv);
    return _mm512_reduce_add_epi32(_mm512_sub_epi32(pacc, nacc));
}
#endif

static inline int32_t jtq3_v4_dense_block(uint64_t pm, uint64_t nm, const int8_t *xp) {
#if JTQ_V7_X86_MV
    if (jtq_v7_cpu_tier() == 2) return jtq3_v4_dense_block_avx512(pm, nm, xp);
#endif
    int32_t acc = 0;
    while (pm) { acc += (int32_t)xp[__builtin_ctzll(pm)]; pm &= pm - 1ULL; }
    while (nm) { acc -= (int32_t)xp[__builtin_ctzll(nm)]; nm &= nm - 1ULL; }
    return acc;
}

#endif /* JQUANT_V7_SIMD_H */
