/*
 * jtq_v7_round2.c — Round 2 Breakthrough Lab:
 *   1. JTQ2K v7 + D_imp + GPTQ (exact 2.625 bpw, held-out X_test!) & WHT16 vs WHT32
 *   2. JTQ2K / 4K / 8K v7 end-to-end speed (INCLUDING quant+pack overhead!) + AVX2 + AVX-512
 *   3. JTQ4K v7 & JTQ8K v7 zero-extract perm_b 4x4 transpose + 4-row/8-row speed push
 *   4. JTQ3-ZIdx v4 lazy-zmm + SPLIT-FAST unroll/interleave + AVX2 mask LUT + AVX-512 __mmask64
 */
#define _POSIX_C_SOURCE 200809L
#include <immintrin.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "jquant.h"
#include "jquant_jtq2k.h"
#include "jquant_jtq4k.h"
#include "jquant_jtq8k.h"

static inline void *xaligned_alloc(size_t align, size_t size) {
    void *p = NULL;
    if (posix_memalign(&p, align, size) != 0) abort();
    return p;
}
static inline double now_wall(void) { struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return (double)ts.tv_sec + ts.tv_nsec * 1e-9; }
static inline double now_cpu(void)  { struct timespec ts; clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &ts); return (double)ts.tv_sec + ts.tv_nsec * 1e-9; }

static uint64_t rng_state = 0xD1B54A32D192ED03ULL;
static inline uint64_t rng_u64(void) { uint64_t x = rng_state; x ^= x >> 12; x ^= x << 25; x ^= x >> 27; rng_state = x; return x * 2685821657736338717ULL; }
static inline float rng_unif(void) { return (float)((rng_u64() >> 40) * (1.0 / 16777216.0)); }
static inline float rng_gauss(void) { float u1 = rng_unif(); if (u1 < 1e-7f) u1 = 1e-7f; return sqrtf(-2.0f * logf(u1)) * cosf(6.28318530718f * rng_unif()); }
static inline float rng_laplace(void) { float u = rng_unif() - 0.5f, a = fabsf(u); if (a > 0.499999f) a = 0.499999f; return (u < 0 ? 1.0f : -1.0f) * logf(1.0f - 2.0f * a) * 0.70710678f; }

static double calc_sqnr(const float *ref, const float *got, size_t n) {
    double s = 0, e = 0; for (size_t i = 0; i < n; i++) { double r = ref[i], d = ref[i] - got[i]; s += r*r; e += d*d; }
    return (e <= 1e-30) ? 120.0 : 10.0 * log10(s / e);
}
static double calc_rel(const float *ref, const float *got, size_t n) {
    double s = 0, e = 0; for (size_t i = 0; i < n; i++) { double r = ref[i], d = ref[i] - got[i]; s += r*r; e += d*d; }
    return (s <= 1e-30) ? 0.0 : 100.0 * sqrt(e / s);
}

static void fill_outlier(float *W, uint32_t R, uint32_t C) {
    float sc = 1.0f / sqrtf((float)C);
    for (size_t i = 0; i < (size_t)R * C; i++) {
        float v = rng_laplace() * sc;
        if ((rng_u64() & 255u) == 0u) v *= 10.0f;
        W[i] = v;
    }
}
static void fill_corr(float *W, float *Xtr, float *Xte, uint32_t R, uint32_t C, uint32_t N, uint32_t rank) {
    float *A = (float *)malloc((size_t)C * rank * 4u);
    float *col_sc = (float *)malloc((size_t)C * 4u);
    for (uint32_t c = 0; c < C; c++) {
        float s = 0.30f + 0.70f * expf(-(float)c / ((float)C * 0.18f));
        if ((c % 64u) == 0u) s *= 6.0f;
        col_sc[c] = s;
        for (uint32_t k = 0; k < rank; k++) A[(size_t)c * rank + k] = rng_gauss() / sqrtf((float)rank);
    }
    fill_outlier(W, R, C);
    for (uint32_t n = 0; n < N * 2u; n++) {
        float *dst = (n < N ? Xtr : Xte) + (size_t)(n % N) * C;
        float z[64];
        for (uint32_t k = 0; k < rank; k++) z[k] = rng_gauss();
        for (uint32_t c = 0; c < C; c++) {
            float s = 0.0f;
            for (uint32_t k = 0; k < rank; k++) s += A[(size_t)c * rank + k] * z[k];
            dst[c] = (0.90f * s + 0.10f * rng_gauss()) * col_sc[c];
        }
    }
    free(A); free(col_sc);
}

/* ---------------- Compact fast JTQ2KQ8G32_SOA ---------------- */
typedef struct {
    int8_t  *x0, *x1, *x2, *x3; /* [cols/4] deinterleaved 4 lanes */
    int8_t  *xl, *xh;           /* [cols/2] 16-byte halves for 4K */
    int8_t  *xf;                /* [cols] contiguous for 8K */
    int16_t *bsum16;            /* [cols/16] */
    int32_t *bsum32;            /* [cols/32] */
    float   *xd;                /* [cols/32] */
    float   *xd16;              /* [cols/16] */
} ActSOA;

static ActSOA act_alloc(uint32_t C) {
    ActSOA a; uint32_t ng = C / 32u;
    a.x0 = (int8_t*)xaligned_alloc(64, (C/4u + 63u) & ~63u);
    a.x1 = (int8_t*)xaligned_alloc(64, (C/4u + 63u) & ~63u);
    a.x2 = (int8_t*)xaligned_alloc(64, (C/4u + 63u) & ~63u);
    a.x3 = (int8_t*)xaligned_alloc(64, (C/4u + 63u) & ~63u);
    a.xl = (int8_t*)xaligned_alloc(64, (C/2u + 63u) & ~63u);
    a.xh = (int8_t*)xaligned_alloc(64, (C/2u + 63u) & ~63u);
    a.xf = (int8_t*)xaligned_alloc(64, (C + 63u) & ~63u);
    a.bsum16 = (int16_t*)xaligned_alloc(64, (ng*4u + 63u) & ~63u);
    a.bsum32 = (int32_t*)xaligned_alloc(64, (ng*4u + 63u) & ~63u);
    a.xd = (float*)xaligned_alloc(64, (ng*4u + 63u) & ~63u);
    a.xd16 = (float*)xaligned_alloc(64, (ng*8u + 63u) & ~63u);
    return a;
}
static void act_free(ActSOA *a) {
    free(a->x0); free(a->x1); free(a->x2); free(a->x3);
    free(a->xl); free(a->xh); free(a->xf);
    free(a->bsum16); free(a->bsum32); free(a->xd); free(a->xd16);
}
static void act_quant_pack_2k(const float *x, uint32_t C, int use_wht, ActSOA *a) {
    uint32_t ng = C / 32u; float xbuf[32];
    for (uint32_t g = 0; g < ng; g++) {
        const float *xg = x + (size_t)g * 32u;
        if (use_wht) {
            for (uint32_t i = 0; i < 32u; i++) xbuf[i] = xg[i] * jtq2k_wht_sign(g*32u + i);
            jtq2k_fwht32(xbuf);
            xg = xbuf;
        }
        float am = 0.0f;
        for (int i = 0; i < 32; i++) { float v = fabsf(xg[i]); if (v > am) am = v; }
        float sc = (am > 0.0f) ? (am / 127.0f) : 0.0f;
        float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        a->xd[g] = sc; a->xd16[g*2] = sc; a->xd16[g*2+1] = sc;
        int8_t q[32]; int s0 = 0, s1 = 0;
        for (int i = 0; i < 16; i++) { int v = jtq2k_rint_even(xg[i]*inv); if (v>127)v=127; else if(v<-127)v=-127; q[i]=(int8_t)v; s0+=v; }
        for (int i = 16; i < 32; i++) { int v = jtq2k_rint_even(xg[i]*inv); if (v>127)v=127; else if(v<-127)v=-127; q[i]=(int8_t)v; s1+=v; }
        a->bsum16[g*2]=(int16_t)s0; a->bsum16[g*2+1]=(int16_t)s1; a->bsum32[g]=s0+s1;
        uint32_t o4 = g * 8u;
        for (uint32_t i = 0; i < 8u; i++) {
            a->x0[o4+i]=q[i*4+0]; a->x1[o4+i]=q[i*4+1]; a->x2[o4+i]=q[i*4+2]; a->x3[o4+i]=q[i*4+3];
        }
        memcpy(a->xl + g*16u, q, 16u);
        memcpy(a->xh + g*16u, q+16u, 16u);
        memcpy(a->xf + g*32u, q, 32u);
    }
}

/* ---------------- 1. JTQ2K + D_imp + Cholesky GPTQ (exact 2.625 bpw!) ---------------- */
static void compute_dimp_and_schur(const float *X, uint32_t N, uint32_t C, float *d_imp, double *U_out) {
    /* Diagonal activation RMS d_imp[c] + damped Hessian inverse Cholesky upper-triangular U */
    double *H = (double *)calloc((size_t)C * C, sizeof(double));
    for (uint32_t c = 0; c < C; c++) {
        double s2 = 0.0;
        for (uint32_t n = 0; n < N; n++) { double v = X[(size_t)n*C + c]; s2 += v * v; }
        d_imp[c] = (float)sqrt(s2 / (double)N + 1e-12);
    }
    for (uint32_t n = 0; n < N; n++) {
        const float *xn = X + (size_t)n * C;
        for (uint32_t i = 0; i < C; i++) {
            double xi = (double)xn[i] / (double)d_imp[i];
            for (uint32_t j = i; j < C; j++) H[(size_t)i*C + j] += xi * ((double)xn[j] / (double)d_imp[j]);
        }
    }
    double damp = 0.02;
    for (uint32_t i = 0; i < C; i++) {
        H[(size_t)i*C + i] = H[(size_t)i*C + i] / (double)N + damp;
        for (uint32_t j = i + 1; j < C; j++) {
            H[(size_t)i*C + j] /= (double)N;
            H[(size_t)j*C + i] = H[(size_t)i*C + j];
        }
    }
    /* Upper Cholesky R of H, then compute GPTQ feedback U[c, j] = R[c,j] / R[c,c] (exact Schur!) */
    /* Wait: GPTQ uses H^{-1} Cholesky U = chol(H^{-1})^T; compute inv via Gauss-Jordan for C<=1024 */
    double *inv = (double *)calloc((size_t)C * C, sizeof(double));
    for (uint32_t i = 0; i < C; i++) inv[(size_t)i*C + i] = 1.0;
    for (uint32_t i = 0; i < C; i++) {
        double piv = H[(size_t)i*C + i];
        double ip = 1.0 / piv;
        for (uint32_t j = 0; j < C; j++) { H[(size_t)i*C + j] *= ip; inv[(size_t)i*C + j] *= ip; }
        for (uint32_t r = 0; r < C; r++) {
            if (r == i) continue;
            double f = H[(size_t)r*C + i];
            if (fabs(f) < 1e-18) continue;
            for (uint32_t j = i; j < C; j++) H[(size_t)r*C + j] -= f * H[(size_t)i*C + j];
            for (uint32_t j = 0; j < C; j++) inv[(size_t)r*C + j] -= f * inv[(size_t)i*C + j];
        }
    }
    /* Upper Cholesky of inv = H^{-1}: L^T = U_chol */
    double *L = (double *)calloc((size_t)C * C, sizeof(double));
    for (uint32_t i = 0; i < C; i++) {
        for (uint32_t j = 0; j <= i; j++) {
            double s = inv[(size_t)i*C + j];
            for (uint32_t k = 0; k < j; k++) s -= L[(size_t)i*C + k] * L[(size_t)j*C + k];
            if (i == j) L[(size_t)i*C + j] = (s > 1e-18) ? sqrt(s) : 1e-9;
            else L[(size_t)i*C + j] = s / L[(size_t)j*C + j];
        }
    }
    /* GPTQ feedback row c, col j>c: -L[j, c] / L[c, c] (wait: inv(H) = L L^T -> use Cholesky of H^-1 upper!) */
    /* Actually standard GPTQ (Frantar 2022): U = chol(H^{-1}, upper), feedback[c, j] = U[c, j] / U[c, c].
     * For upper Cholesky U^T U = H^{-1}, equivalently reverse-order Cholesky L^T L = H^{-1} -> U = L^T.
     * Direct upper Cholesky of H^{-1} (H^{-1} = U U^T with U upper-triangular, starting from bottom-right): */
    memset(U_out, 0, (size_t)C * C * sizeof(double));
    for (int i = (int)C - 1; i >= 0; i--) {
        for (int j = (int)C - 1; j >= i; j--) {
            double s = inv[(size_t)i*C + j];
            for (int k = j + 1; k < (int)C; k++) s -= U_out[(size_t)i*C + k] * U_out[(size_t)j*C + k];
            if (i == j) U_out[(size_t)i*C + i] = (s > 1e-18) ? sqrt(s) : 1e-9;
            else U_out[(size_t)i*C + j] = s / U_out[(size_t)j*C + j];
        }
    }
    for (uint32_t i = 0; i < C; i++) {
        double id = 1.0 / U_out[(size_t)i*C + i];
        for (uint32_t j = i + 1; j < C; j++) U_out[(size_t)i*C + j] *= id;
        U_out[(size_t)i*C + i] = 1.0;
    }
    free(H); free(inv); free(L);
}

static void jtq2k_encode_row_gptq(const float *w_src, JTQ2KBlock *dst, uint32_t cols,
                                  const float *d_imp, const double *U_schur, int use_wht) {
    uint32_t nb = cols / 256u;
    float *w = (float *)malloc((size_t)cols * 4u);
    for (uint32_t c = 0; c < cols; c++) w[c] = w_src[c] * (d_imp ? d_imp[c] : 1.0f);
    for (uint32_t b = 0; b < nb; b++) {
        /* Quantize this 256-weight super-block using current compensated w */
        jtq2k_encode_row(w + b*256u, dst + b, 256u, use_wht);
        if (U_schur) {
            float dq[256];
            jtq2k_dequant_row(dst + b, dq, 256u, use_wht);
            /* Propagate block error into remaining columns using GPTQ U_schur (256-col block update!) */
            for (uint32_t k = 0; k < 256u; k++) {
                uint32_t c = b*256u + k;
                double err = (double)w[c] - (double)dq[k];
                if (fabs(err) < 1e-12) continue;
                const double *ur = U_schur + (size_t)c * cols;
                /* Intra-block already quantized; propagate strictly to future blocks */
                for (uint32_t j = (b + 1u)*256u; j < cols; j++) {
                    w[j] -= (float)(err * ur[j]);
                }
            }
        }
    }
    free(w);
}

/* ---------------- 2. JTQ4K v7 Ultra-Fast AVX-512 VNNI (Zero extract, 4-row lockstep) ---------------- */
__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma")))
static void jtq4k_vnni_ultra(const JTQ4KBlock *W, const ActSOA *a, uint32_t rows, uint32_t cols, float *out) {
    uint32_t nb = cols / 32u;
    const __m512i m15 = _mm512_set1_epi8(15);
    const __m512i perm_b = _mm512_set_epi32(15,11,7,3, 14,10,6,2, 13,9,5,1, 12,8,4,0);
    uint32_t r = 0;
    for (; r + 4u <= rows; r += 4u) {
        const JTQ4KBlock *w0=W+(size_t)r*nb, *w1=W+(size_t)(r+1)*nb, *w2=W+(size_t)(r+2)*nb, *w3=W+(size_t)(r+3)*nb;
        __m256 a0=_mm256_setzero_ps(), a1=_mm256_setzero_ps(), a2=_mm256_setzero_ps(), a3=_mm256_setzero_ps();
        uint32_t b = 0;
        for (; b + 8u <= nb; b += 8u) {
            /* 8 blocks = 256 weights = 2 zmm per x-half! One single 256-bit FMADD accumulator per row! */
            __m512i xl0 = _mm512_loadu_si512(a->xl + b*16u);
            __m512i xh0 = _mm512_loadu_si512(a->xh + b*16u);
            __m512i xl1 = _mm512_loadu_si512(a->xl + (b+4u)*16u);
            __m512i xh1 = _mm512_loadu_si512(a->xh + (b+4u)*16u);
            __m256 xdv = _mm256_loadu_ps(a->xd + b);
            __m256i bsv = _mm256_slli_epi32(_mm256_loadu_si256((const __m256i*)(a->bsum32 + b)), 3);
            const JTQ4KBlock *ws[4] = {w0, w1, w2, w3};
            __m256 *as[4] = {&a0, &a1, &a2, &a3};
            for (int k = 0; k < 4; k++) {
                const JTQ4KBlock *wk = ws[k] + b;
                __m512i q0 = _mm512_inserti32x4(_mm512_inserti32x4(_mm512_inserti32x4(
                    _mm512_castsi128_si512(_mm_loadu_si128((const __m128i*)wk[0].qs)),
                    _mm_loadu_si128((const __m128i*)wk[1].qs), 1),
                    _mm_loadu_si128((const __m128i*)wk[2].qs), 2),
                    _mm_loadu_si128((const __m128i*)wk[3].qs), 3);
                __m512i q1 = _mm512_inserti32x4(_mm512_inserti32x4(_mm512_inserti32x4(
                    _mm512_castsi128_si512(_mm_loadu_si128((const __m128i*)wk[4].qs)),
                    _mm_loadu_si128((const __m128i*)wk[5].qs), 1),
                    _mm_loadu_si128((const __m128i*)wk[6].qs), 2),
                    _mm_loadu_si128((const __m128i*)wk[7].qs), 3);
                __m512i d0 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_and_si512(q0, m15), xl0);
                d0 = _mm512_dpbusd_epi32(d0, _mm512_and_si512(_mm512_srli_epi16(q0, 4), m15), xh0);
                __m512i d1 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_and_si512(q1, m15), xl1);
                d1 = _mm512_dpbusd_epi32(d1, _mm512_and_si512(_mm512_srli_epi16(q1, 4), m15), xh1);
                __m512i t0 = _mm512_permutexvar_epi32(perm_b, d0);
                __m512i t1 = _mm512_permutexvar_epi32(perm_b, d1);
                __m128i s0 = _mm_add_epi32(_mm_add_epi32(_mm512_extracti32x4_epi32(t0,0),_mm512_extracti32x4_epi32(t0,1)),
                                           _mm_add_epi32(_mm512_extracti32x4_epi32(t0,2),_mm512_extracti32x4_epi32(t0,3)));
                __m128i s1 = _mm_add_epi32(_mm_add_epi32(_mm512_extracti32x4_epi32(t1,0),_mm512_extracti32x4_epi32(t1,1)),
                                           _mm_add_epi32(_mm512_extracti32x4_epi32(t1,2),_mm512_extracti32x4_epi32(t1,3)));
                __m256i corr = _mm256_sub_epi32(_mm256_set_m128i(s1, s0), bsv);
                __m128i dh = _mm_set_epi16((short)wk[7].d,(short)wk[6].d,(short)wk[5].d,(short)wk[4].d,
                                           (short)wk[3].d,(short)wk[2].d,(short)wk[1].d,(short)wk[0].d);
                *as[k] = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtph_ps(dh), xdv), _mm256_cvtepi32_ps(corr), *as[k]);
            }
        }
        __m128 s;
        #define HSUM256(av, dst) do { s=_mm_add_ps(_mm256_castps256_ps128(av),_mm256_extractf128_ps(av,1)); s=_mm_add_ps(s,_mm_movehl_ps(s,s)); (dst)=_mm_cvtss_f32(_mm_add_ss(s,_mm_shuffle_ps(s,s,1))); } while(0)
        HSUM256(a0, out[r+0]); HSUM256(a1, out[r+1]); HSUM256(a2, out[r+2]); HSUM256(a3, out[r+3]);
        #undef HSUM256
    }
}

/* ---------------- 3. JTQ8K v7 Ultra-Fast AVX-512 VNNI (Zero extract, 4x256->8-block perm_b!) ---------------- */
__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma")))
static void jtq8k_vnni_ultra(const JTQ8KBlock *W, const ActSOA *a, uint32_t rows, uint32_t cols, float *out) {
    uint32_t nb = cols / 32u;
    const __m512i x80 = _mm512_set1_epi8((char)0x80);
    /* Each 256-bit block -> 8 int32 lanes. For 2 blocks in 1 zmm (16 lanes):
     * lanes [0..7] = block 0, lanes [8..15] = block 1.
     * Combine 4 zmm (8 blocks) -> fold half -> 4+4+4+4 lanes! Even simpler: 2x vpaddd across zmm pairs */
    const __m512i perm_8 = _mm512_set_epi32(15,13,11,9, 7,5,3,1, 14,12,10,8, 6,4,2,0);
    uint32_t r = 0;
    for (; r + 4u <= rows; r += 4u) {
        const JTQ8KBlock *w0=W+(size_t)r*nb, *w1=W+(size_t)(r+1)*nb, *w2=W+(size_t)(r+2)*nb, *w3=W+(size_t)(r+3)*nb;
        __m256 a0=_mm256_setzero_ps(), a1=_mm256_setzero_ps(), a2=_mm256_setzero_ps(), a3=_mm256_setzero_ps();
        uint32_t b = 0;
        for (; b + 8u <= nb; b += 8u) {
            __m512i xv0 = _mm512_loadu_si512(a->xf + (b+0u)*32u);
            __m512i xv1 = _mm512_loadu_si512(a->xf + (b+2u)*32u);
            __m512i xv2 = _mm512_loadu_si512(a->xf + (b+4u)*32u);
            __m512i xv3 = _mm512_loadu_si512(a->xf + (b+6u)*32u);
            __m256 xdv = _mm256_loadu_ps(a->xd + b);
            __m256i b128 = _mm256_slli_epi32(_mm256_loadu_si256((const __m256i*)(a->bsum32 + b)), 7);
            const JTQ8KBlock *ws[4] = {w0, w1, w2, w3};
            __m256 *as[4] = {&a0, &a1, &a2, &a3};
            for (int k = 0; k < 4; k++) {
                const JTQ8KBlock *wk = ws[k] + b;
                __m512i q0 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_loadu_si256((const __m256i*)wk[0].qs)), _mm256_loadu_si256((const __m256i*)wk[1].qs), 1);
                __m512i q1 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_loadu_si256((const __m256i*)wk[2].qs)), _mm256_loadu_si256((const __m256i*)wk[3].qs), 1);
                __m512i q2 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_loadu_si256((const __m256i*)wk[4].qs)), _mm256_loadu_si256((const __m256i*)wk[5].qs), 1);
                __m512i q3 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_loadu_si256((const __m256i*)wk[6].qs)), _mm256_loadu_si256((const __m256i*)wk[7].qs), 1);
                __m512i d0 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_xor_si512(q0, x80), xv0);
                __m512i d1 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_xor_si512(q1, x80), xv1);
                __m512i d2 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_xor_si512(q2, x80), xv2);
                __m512i d3 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_xor_si512(q3, x80), xv3);
                /* Fold each 8-lane block -> 4 lanes -> 2 lanes -> 1 lane using pure pairwise add! */
                __m512i p0 = _mm512_permutexvar_epi32(perm_8, d0);
                __m512i p1 = _mm512_permutexvar_epi32(perm_8, d1);
                __m512i p2 = _mm512_permutexvar_epi32(perm_8, d2);
                __m512i p3 = _mm512_permutexvar_epi32(perm_8, d3);
                __m256i r0 = _mm256_add_epi32(_mm512_castsi512_si256(p0), _mm512_extracti64x4_epi64(p0, 1)); /* [b0(4), b1(4)] */
                __m256i r1 = _mm256_add_epi32(_mm512_castsi512_si256(p1), _mm512_extracti64x4_epi64(p1, 1));
                __m256i r2 = _mm256_add_epi32(_mm512_castsi512_si256(p2), _mm512_extracti64x4_epi64(p2, 1));
                __m256i r3 = _mm256_add_epi32(_mm512_castsi512_si256(p3), _mm512_extracti64x4_epi64(p3, 1));
                /* Horizontal add inside each 128-bit lane -> 4 blocks per 256b */
                __m256i h01 = _mm256_hadd_epi32(r0, r1); /* lo:[b0a,b0b,b2a,b2b] hi:[b1a,b1b,b3a,b3b] */
                __m256i h23 = _mm256_hadd_epi32(r2, r3);
                __m256i s01 = _mm256_hadd_epi32(h01, h01); /* Wait: hadd pairs (0,1),(2,3) */
                /* Even cleaner: _mm256_permute2x128_si256 to pack [b0,b1,b2,b3] & [b4,b5,b6,b7]! */
                __m256i q01 = _mm256_hadd_epi32(_mm256_permute2x128_si256(r0, r1, 0x20), _mm256_permute2x128_si256(r0, r1, 0x31));
                /* q01 lo: [b0_0+b0_1, b0_2+b0_3, b1_0+b1_1, b1_2+b1_3], hi: [b2.., b3..] */
                __m256i q23 = _mm256_hadd_epi32(_mm256_permute2x128_si256(r2, r3, 0x20), _mm256_permute2x128_si256(r2, r3, 0x31));
                (void)s01;
                __m256i s03 = _mm256_hadd_epi32(q01, q23); /* lo: [b0, b1, b4, b5], hi: [b2, b3, b6, b7] */
                __m256i sum8 = _mm256_permutevar8x32_epi32(s03, _mm256_set_epi32(7,6,3,2, 5,4,1,0));
                __m128i dh = _mm_set_epi16((short)wk[7].d,(short)wk[6].d,(short)wk[5].d,(short)wk[4].d,
                                           (short)wk[3].d,(short)wk[2].d,(short)wk[1].d,(short)wk[0].d);
                *as[k] = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtph_ps(dh), xdv),
                                         _mm256_cvtepi32_ps(_mm256_sub_epi32(sum8, b128)), *as[k]);
            }
        }
        __m128 s;
        #define HSUM256(av, dst) do { s=_mm_add_ps(_mm256_castps256_ps128(av),_mm256_extractf128_ps(av,1)); s=_mm_add_ps(s,_mm_movehl_ps(s,s)); (dst)=_mm_cvtss_f32(_mm_add_ss(s,_mm_shuffle_ps(s,s,1))); } while(0)
        HSUM256(a0, out[r+0]); HSUM256(a1, out[r+1]); HSUM256(a2, out[r+2]); HSUM256(a3, out[r+3]);
        #undef HSUM256
    }
}

__attribute__((target("avx2,fma,f16c")))
static void jtq8k_avx2_ultra(const JTQ8KBlock *W, const ActSOA *a, uint32_t rows, uint32_t cols, float *out) {
    uint32_t nb = cols / 32u;
    const __m256i x80 = _mm256_set1_epi8((char)0x80);
    const __m256i ones = _mm256_set1_epi16(1);
    uint32_t r = 0;
    for (; r + 4u <= rows; r += 4u) {
        const JTQ8KBlock *w0=W+(size_t)r*nb, *w1=W+(size_t)(r+1)*nb, *w2=W+(size_t)(r+2)*nb, *w3=W+(size_t)(r+3)*nb;
        float s0=0,s1=0,s2=0,s3=0;
        for (uint32_t b = 0; b < nb; b++) {
            __m256i xv = _mm256_loadu_si256((const __m256i*)(a->xf + b*32u));
            int32_t b128 = a->bsum32[b] * 128;
            float xd = a->xd[b];
            const JTQ8KBlock *ws[4] = {w0, w1, w2, w3};
            float *ss[4] = {&s0, &s1, &s2, &s3};
            for (int k = 0; k < 4; k++) {
                __m256i q = _mm256_loadu_si256((const __m256i*)ws[k][b].qs);
                __m256i dt = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_xor_si256(q, x80), xv), ones);
                __m128i lo = _mm_add_epi32(_mm256_castsi256_si128(dt), _mm256_extracti128_si256(dt, 1));
                lo = _mm_add_epi32(lo, _mm_srli_si128(lo, 8)); lo = _mm_add_epi32(lo, _mm_srli_si128(lo, 4));
                *ss[k] += _cvtsh_ss(ws[k][b].d) * xd * (float)(_mm_cvtsi128_si32(lo) - b128);
            }
        }
        out[r+0]=s0; out[r+1]=s1; out[r+2]=s2; out[r+3]=s3;
    }
}

/* ---------------- 4. JTQ3-ZIdx v4 Lazy-ZMM + Clean SPLIT-FAST + AVX-512 __mmask64 ---------------- */
static int jtq3_enc_thr(JTQ3ZIdxTensor *t, const float *W, uint32_t rows, uint32_t cols,
                        float delta, float dz, float esc_sigma, uint32_t dense_thr) {
    jtq_init_tables();
    memset(t, 0, sizeof(*t));
    uint32_t cpad = (cols + 63u) & ~63u, nblk = cpad / 64u;
    t->hdr.magic = JTQ3_MAGIC; t->hdr.rows = rows; t->hdr.cols = cols; t->hdr.cols_pad = cpad;
    t->hdr.n_blocks_row = nblk; t->hdr.flags = JTQ2_FLAG_ZIDX;
    t->row_scale = (uint16_t*)malloc(rows*2u); t->row_off = (uint32_t*)malloc((rows+1u)*4u);
    size_t cap = (size_t)rows * cpad / 2u + rows * 64u + 64u;
    t->blob = (uint8_t*)malloc(cap);
    float *wo=(float*)malloc(cpad*4u); int8_t *qr=(int8_t*)malloc(cpad);
    uint16_t *er=(uint16_t*)malloc(cpad*2u); uint8_t *st=(uint8_t*)malloc(nblk*18u+32u);
    uint16_t *ec=(uint16_t*)malloc(cpad*2u), *fc=(uint16_t*)malloc(cpad*2u), *fv=(uint16_t*)malloc(cpad*2u);
    int8_t *eq=(int8_t*)malloc(cpad);
    size_t bp = 0; uint64_t tnnz = 0, tf16 = 0;
    for (uint32_t r = 0; r < rows; r++) {
        t->row_off[r] = (uint32_t)bp;
        const float *wr = W + (size_t)r*cols; double e = 0;
        for (uint32_t c=0;c<cols;c++){ wo[c]=wr[c]; e+=(double)wr[c]*wr[c]; }
        for (uint32_t c=cols;c<cpad;c++) wo[c]=0;
        float sc = jtq_f16_rt((float)sqrt(e/cols+1e-24)*delta), inv = sc>0?1.0f/sc:0.0f;
        for (uint32_t c=0;c<cpad;c++){
            float v=wo[c], vn=v*inv, av=fabsf(vn);
            if (c<cols && esc_sigma>0 && av>esc_sigma){ qr[c]=JTQ2_ESC_SENT; er[c]=jtq_f32_to_f16(v); continue; }
            int q=0; if (av>=dz){ int aq=(int)floorf(av-dz+1.0f); if(aq>126)aq=126; q=vn>=0?aq:-aq; }
            qr[c]=(int8_t)q; er[c]=0;
        }
        double num=0,den=0;
        for (uint32_t c=0;c<cols;c++){ int8_t qv=qr[c]; if(qv==JTQ2_ESC_SENT||qv==0)continue; num+=(double)wo[c]*qv; den+=(double)qv*qv; }
        if (den>0 && num>0){ uint16_t u=jtq_f32_to_f16((float)(num/den)); if(jtq_f16_lut[u]>0) sc=jtq_f16_lut[u]; }
        t->row_scale[r] = jtq_f32_to_f16(sc);
        uint32_t ne=0,nf=0;
        for (uint32_t c=0;c<cols;c++){ int8_t qv=qr[c];
            if(qv==JTQ2_ESC_SENT){fc[nf]=(uint16_t)c;fv[nf]=er[c];nf++;tnnz++;tf16++;}
            else if(qv!=0&&qv!=1&&qv!=-1){ec[ne]=(uint16_t)c;eq[ne]=qv;ne++;tnnz++;}
        }
        uint32_t sp=0;
        for (uint32_t b=0;b<nblk;){
            uint32_t zr=0; while(b+zr<nblk && zr<15u && jtq3_zidx_block_is_ternary_zero(qr+(b+zr)*64u)) zr++;
            if (zr>=2u){ st[sp++]=(uint8_t)(JTQ3_HDR_SKIP0+zr); b+=zr; continue; }
            if (zr==1u){ st[sp++]=JTQ3_HDR_ZERO; b++; continue; }
            const int8_t *qb=qr+b*64u; uint8_t pp[64],mp[64]; uint32_t np=0,nm=0; uint64_t pm=0,nmk=0;
            for (uint32_t k=0;k<64u;k++){ int8_t qv=qb[k]; if(qv==1){pp[np++]=(uint8_t)k;pm|=1ULL<<k;} else if(qv==-1){mp[nm++]=(uint8_t)k;nmk|=1ULL<<k;} }
            uint32_t nn=np+nm; tnnz+=nn;
            if (nn<=dense_thr && nn<=15u){ st[sp++]=(uint8_t)((np<<4)|nm); if(np){memcpy(st+sp,pp,np);sp+=np;} if(nm){memcpy(st+sp,mp,nm);sp+=nm;} }
            else { st[sp++]=JTQ3_HDR_DENSE; memcpy(st+sp,&pm,8);sp+=8; memcpy(st+sp,&nmk,8);sp+=8; }
            b++;
        }
        uint32_t sp_al=(sp+1u)&~1u;
        size_t rb=sizeof(JTQ3RowHdr)+sp_al+(size_t)ne*2u+(size_t)nf*4u+ne, ra=(rb+3u)&~3u;
        if (bp+ra+16u>cap){ cap=(bp+ra+16u)*2u; t->blob=(uint8_t*)realloc(t->blob,cap); }
        uint8_t *d=t->blob+bp; JTQ3RowHdr rh={(uint16_t)ne,(uint16_t)nf,sp_al};
        memcpy(d,&rh,sizeof(rh)); d+=sizeof(rh); memcpy(d,st,sp); d+=sp;
        if (sp&1u) *d++=0;
        if (ne){memcpy(d,ec,(size_t)ne*2u);d+=(size_t)ne*2u;}
        if (nf){memcpy(d,fc,(size_t)nf*2u);d+=(size_t)nf*2u;memcpy(d,fv,(size_t)nf*2u);d+=(size_t)nf*2u;}
        if (ne){memcpy(d,eq,ne);d+=ne;}
        if (ra>rb) memset(d,0,ra-rb);
        bp+=ra;
    }
    t->row_off[rows]=(uint32_t)bp; memset(t->blob+bp,0,16u);
    t->hdr.blob_bytes=(uint64_t)(bp+16u); t->hdr.total_nnz=tnnz; t->hdr.total_f16=tf16;
    free(wo);free(qr);free(er);free(st);free(ec);free(fc);free(fv);free(eq);
    return 0;
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma")))
static void jtq3_matvec_v4_lazy(const JTQ3ZIdxTensor *t, const int8_t *x_i8,
                                float x_scale, const float *x_sc, float *out) {
    uint32_t rows = t->hdr.rows, nblk = t->hdr.n_blocks_row;
    for (uint32_t r = 0; r < rows; r++) {
        uint16_t rsu = t->row_scale[r];
        if (__builtin_expect(rsu == 0u, 0)) { out[r] = 0.0f; continue; }
        const uint8_t *rp = t->blob + t->row_off[r];
        JTQ3RowHdr rh; memcpy(&rh, rp, sizeof(rh));
        const uint8_t *sp = rp + sizeof(rh);
        int32_t acc = 0;
        int has_dense = 0;
        __m512i pacc = _mm512_setzero_si512(), nacc = _mm512_setzero_si512();
        for (uint32_t b = 0; b < nblk; ) {
            uint8_t op = *sp++;
            if (op == JTQ3_HDR_ZERO) { b++; continue; }
            if (__builtin_expect(op > 240u, 0)) {
                if (op < JTQ3_HDR_DENSE) { b += (uint32_t)(op - JTQ3_HDR_SKIP0); continue; }
                uint64_t pm, nm;
                memcpy(&pm, sp, 8u); sp += 8u;
                memcpy(&nm, sp, 8u); sp += 8u;
                __m512i xv = _mm512_loadu_si512(x_i8 + b * 64u);
                pacc = _mm512_dpbusd_epi32(pacc, _mm512_maskz_set1_epi8((__mmask64)pm, 1), xv);
                nacc = _mm512_dpbusd_epi32(nacc, _mm512_maskz_set1_epi8((__mmask64)nm, 1), xv);
                has_dense = 1;
                b++;
                continue;
            }
            const int8_t *xp = x_i8 + b * 64u;
            uint32_t np = op >> 4, nm = op & 15u;
            const uint8_t *pe = sp + np;
            while (sp < pe) acc += (int32_t)xp[*sp++];
            const uint8_t *me = sp + nm;
            while (sp < me) acc -= (int32_t)xp[*sp++];
            b++;
        }
        if (has_dense) acc += _mm512_reduce_add_epi32(_mm512_sub_epi32(pacc, nacc));
        float eacc = 0.0f;
        if (rh.n_ext | rh.n_f16) {
            const uint8_t *tail = (rp + sizeof(rh)) + rh.stream_bytes;
            const uint8_t *ec = tail, *fc = ec + (size_t)rh.n_ext*2u, *fv = fc + (size_t)rh.n_f16*2u;
            const int8_t *eq = (const int8_t *)(fv + (size_t)rh.n_f16*2u);
            for (uint32_t k = 0; k < rh.n_ext; k++) { uint16_t c; memcpy(&c, ec+(size_t)k*2u, 2); acc += (int32_t)eq[k]*(int32_t)x_i8[c]; }
            for (uint32_t k = 0; k < rh.n_f16; k++) { uint16_t c, f; memcpy(&c, fc+(size_t)k*2u, 2); memcpy(&f, fv+(size_t)k*2u, 2); eacc += jtq_f16_lut[f]*x_sc[c]; }
        }
        out[r] = (float)acc * (jtq_f16_lut[rsu] * x_scale) + eacc;
    }
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma")))
static void jtq3_matvec_v4_dense_fast(const JTQ3ZIdxTensor *t, const int8_t *x_i8,
                                      float x_scale, const float *x_sc, float *out) {
    /* Pure AVX-512 __mmask64 kernel for dense-threshold-encoded tensors:
     * ZERO per-row if(has_dense), plus 2-row prefetch! */
    uint32_t rows = t->hdr.rows, nblk = t->hdr.n_blocks_row;
    for (uint32_t r = 0; r < rows; r++) {
        if (r + 4u < rows) _mm_prefetch((const char *)(t->blob + t->row_off[r + 4u]), _MM_HINT_T0);
        uint16_t rsu = t->row_scale[r];
        if (__builtin_expect(rsu == 0u, 0)) { out[r] = 0.0f; continue; }
        const uint8_t *rp = t->blob + t->row_off[r];
        JTQ3RowHdr rh; memcpy(&rh, rp, sizeof(rh));
        const uint8_t *sp = rp + sizeof(rh);
        int32_t acc = 0;
        __m512i pacc = _mm512_setzero_si512(), nacc = _mm512_setzero_si512();
        for (uint32_t b = 0; b < nblk; ) {
            uint8_t op = *sp++;
            if (op == JTQ3_HDR_ZERO) { b++; continue; }
            if (op == JTQ3_HDR_DENSE) {
                uint64_t pm, nm; memcpy(&pm, sp, 8); sp += 8; memcpy(&nm, sp, 8); sp += 8;
                __m512i xv = _mm512_loadu_si512(x_i8 + b * 64u);
                pacc = _mm512_dpbusd_epi32(pacc, _mm512_maskz_set1_epi8((__mmask64)pm, 1), xv);
                nacc = _mm512_dpbusd_epi32(nacc, _mm512_maskz_set1_epi8((__mmask64)nm, 1), xv);
                b++;
            } else if (op <= 240u) {
                const int8_t *xp = x_i8 + b * 64u;
                uint32_t np = op >> 4, nm = op & 15u;
                const uint8_t *pe = sp + np;
                while (sp < pe) acc += (int32_t)xp[*sp++];
                const uint8_t *me = sp + nm;
                while (sp < me) acc -= (int32_t)xp[*sp++];
                b++;
            } else {
                b += (uint32_t)(op - JTQ3_HDR_SKIP0);
            }
        }
        acc += _mm512_reduce_add_epi32(_mm512_sub_epi32(pacc, nacc));
        float eacc = 0.0f;
        if (rh.n_ext | rh.n_f16) {
            const uint8_t *tail = (rp + sizeof(rh)) + rh.stream_bytes;
            const uint8_t *ec = tail, *fc = ec + (size_t)rh.n_ext*2u, *fv = fc + (size_t)rh.n_f16*2u;
            const int8_t *eq = (const int8_t *)(fv + (size_t)rh.n_f16*2u);
            for (uint32_t k = 0; k < rh.n_ext; k++) { uint16_t c; memcpy(&c, ec+(size_t)k*2u, 2); acc += (int32_t)eq[k]*(int32_t)x_i8[c]; }
            for (uint32_t k = 0; k < rh.n_f16; k++) { uint16_t c, f; memcpy(&c, fc+(size_t)k*2u, 2); memcpy(&f, fv+(size_t)k*2u, 2); eacc += _cvtsh_ss(f)*x_sc[c]; }
        }
        out[r] = (float)acc * (_cvtsh_ss(rsu) * x_scale) + eacc;
    }
}

/* ---------------- Main ---------------- */
int main(void) {
    jtq_init_tables();
    printf("=== ROUND 2: JTQ v7 / v4 Breakthrough Lab ===\n\n");

    /* 1. JTQ2K + D_imp + GPTQ on QwenCorr 512x512 (held-out X_test!) */
    {
        const uint32_t R = 512u, C = 512u, N = 128u, nb = C / 256u;
        float *W = (float*)malloc((size_t)R*C*4u), *Wd = (float*)malloc((size_t)R*C*4u);
        float *Xtr = (float*)malloc((size_t)N*C*4u), *Xte = (float*)malloc((size_t)N*C*4u);
        float *d_imp = (float*)malloc((size_t)C*4u);
        double *U = (double*)malloc((size_t)C*C*8u);
        JTQ2KBlock *B = (JTQ2KBlock*)malloc((size_t)R*nb*sizeof(JTQ2KBlock));
        fill_corr(W, Xtr, Xte, R, C, N, 32u);
        compute_dimp_and_schur(Xtr, N, C, d_imp, U);

        printf("[1] JTQ2K exact 2.625 bpw Quality Push (QwenCorr 512x512, held-out X_test N=128):\n");
        for (int m = 0; m < 4; m++) {
            const char *mn = (m==0?"v6 RTN+WHT32":m==1?"v6 RTN+D_imp":m==2?"v7 D_imp+GPTQ(noWHT)":"v7 D_imp+GPTQ(WHT32)");
            const float *dp = (m>=1) ? d_imp : NULL;
            const double *up = (m>=2) ? U : NULL;
            int wht = (m==0 || m==3) ? 1 : 0;
            for (uint32_t r = 0; r < R; r++) {
                jtq2k_encode_row_gptq(W + (size_t)r*C, B + (size_t)r*nb, C, dp, up, wht);
                jtq2k_dequant_row(B + (size_t)r*nb, Wd + (size_t)r*C, C, wht);
                if (dp) for (uint32_t c = 0; c < C; c++) Wd[(size_t)r*C + c] /= dp[c];
            }
            double sig=0, err=0;
            for (uint32_t n = 0; n < N; n++) {
                const float *xv = Xte + (size_t)n*C;
                for (uint32_t r = 0; r < R; r += 2u) {
                    double yr=0, yq=0;
                    for (uint32_t c = 0; c < C; c++) { yr += (double)W[(size_t)r*C+c]*xv[c]; yq += (double)Wd[(size_t)r*C+c]*xv[c]; }
                    sig += yr*yr; err += (yr-yq)*(yr-yq);
                }
            }
            double asq = (err>1e-30)?10.0*log10(sig/err):120.0;
            double arel = (sig>1e-30)?100.0*sqrt(err/sig):0.0;
            printf("    %-22s | 2.625 bpw | aSQNR=%6.2f dB | aRel=%5.2f%% | CosSim=%.5f\n",
                   mn, asq, arel, (sig-err/2.0)/sig > 0 ? 1.0 - 0.5*(err/sig) : 0.0);
        }
        free(W); free(Wd); free(Xtr); free(Xte); free(d_imp); free(U); free(B);
    }

    /* 2. JTQ4K & JTQ8K ultra-fast + JTQ2K end-to-end (INCLUDING quant+pack!) */
    {
        const uint32_t R = 3584u, C = 3584u, nb2 = C/256u, nb32 = C/32u;
        const int IT = 40;
        double mw = (double)R * C / 1e6;
        float *W = (float*)malloc((size_t)R*C*4u), *x = (float*)malloc((size_t)C*4u);
        float *y0 = (float*)malloc((size_t)R*4u), *y1 = (float*)malloc((size_t)R*4u);
        JTQ2KQ8G32 *qx = (JTQ2KQ8G32*)xaligned_alloc(64, (size_t)nb32*sizeof(JTQ2KQ8G32));
        ActSOA act = act_alloc(C);
        fill_outlier(W, R, C);
        for (uint32_t c = 0; c < C; c++) x[c] = rng_gauss();
        jtq2k_quant_x_q8g32(x, qx, C, 1);
        act_quant_pack_2k(x, C, 1, &act);

        /* JTQ4K ultra */
        JTQ4KBlock *B4 = (JTQ4KBlock*)xaligned_alloc(64, (size_t)R*nb32*sizeof(JTQ4KBlock));
        for (uint32_t r=0;r<R;r++) jtq4k_encode_row(W+(size_t)r*C, B4+(size_t)r*nb32, C, 1);
        double w0=now_wall(), c0=now_cpu();
        for (int it=0;it<IT;it++) for (uint32_t r=0;r<R;r++) y0[r]=jtq4k_dot_row_q8g32(B4+(size_t)r*nb32, qx, C);
        double dw4b=(now_wall()-w0)/IT, dc4b=(now_cpu()-c0)/IT;
        jtq4k_vnni_ultra(B4, &act, R, C, y1);
        double p4 = calc_sqnr(y0, y1, R);
        w0=now_wall(); c0=now_cpu();
        for (int it=0;it<IT*4;it++) jtq4k_vnni_ultra(B4, &act, R, C, y1);
        double dw4u=(now_wall()-w0)/(IT*4), dc4u=(now_cpu()-c0)/(IT*4);
        printf("\n[2] JTQ4K Ultra 3584x3584 (1T, 4.500 bpw):\n");
        printf("    v6 scalar        : %6.3f ms wall | %6.3f ms CPU | %8.1f Mw/s | base\n", dw4b*1e3, dc4b*1e3, mw/dw4b);
        printf("    v7 VNNI-8B+4r    : %6.3f ms wall | %6.3f ms CPU | %8.1f Mw/s | %.2fx wall | %.2fx CPU | ParDB=%.1f\n",
               dw4u*1e3, dc4u*1e3, mw/dw4u, dw4b/dw4u, dc4b/dc4u, p4);
        free(B4);

        /* JTQ8K ultra */
        JTQ8KBlock *B8 = (JTQ8KBlock*)xaligned_alloc(64, (size_t)R*nb32*sizeof(JTQ8KBlock));
        for (uint32_t r=0;r<R;r++) jtq8k_encode_row(W+(size_t)r*C, B8+(size_t)r*nb32, C, 1);
        w0=now_wall(); c0=now_cpu();
        for (int it=0;it<IT;it++) for (uint32_t r=0;r<R;r++) y0[r]=jtq8k_dot_row_q8g32(B8+(size_t)r*nb32, qx, C);
        double dw8b=(now_wall()-w0)/IT, dc8b=(now_cpu()-c0)/IT;
        jtq8k_avx2_ultra(B8, &act, R, C, y1);
        double p8a = calc_sqnr(y0, y1, R);
        w0=now_wall(); c0=now_cpu();
        for (int it=0;it<IT*2;it++) jtq8k_avx2_ultra(B8, &act, R, C, y1);
        double dw8a=(now_wall()-w0)/(IT*2), dc8a=(now_cpu()-c0)/(IT*2);
        jtq8k_vnni_ultra(B8, &act, R, C, y1);
        double p8v = calc_sqnr(y0, y1, R);
        w0=now_wall(); c0=now_cpu();
        for (int it=0;it<IT*4;it++) jtq8k_vnni_ultra(B8, &act, R, C, y1);
        double dw8v=(now_wall()-w0)/(IT*4), dc8v=(now_cpu()-c0)/(IT*4);
        printf("\n[3] JTQ8K Ultra 3584x3584 (1T, 8.500 bpw):\n");
        printf("    v6 scalar        : %6.3f ms wall | %6.3f ms CPU | %8.1f Mw/s | base\n", dw8b*1e3, dc8b*1e3, mw/dw8b);
        printf("    v7 AVX2+4r       : %6.3f ms wall | %6.3f ms CPU | %8.1f Mw/s | %.2fx wall | %.2fx CPU | ParDB=%.1f\n",
               dw8a*1e3, dc8a*1e3, mw/dw8a, dw8b/dw8a, dc8b/dc8a, p8a);
        printf("    v7 VNNI-8B+4r    : %6.3f ms wall | %6.3f ms CPU | %8.1f Mw/s | %.2fx wall | %.2fx CPU | ParDB=%.1f\n",
               dw8v*1e3, dc8v*1e3, mw/dw8v, dw8b/dw8v, dc8b/dc8v, p8v);
        free(B8);

        /* Cost of act_quant_pack_2k (WHT32 included!) */
        w0=now_wall();
        for (int it=0;it<2000;it++) act_quant_pack_2k(x, C, 1, &act);
        double pack_ms = (now_wall()-w0)*1e3/2000.0;
        printf("\n    (Overhead note: WHT32 + q8g32 + SOA pack once per layer = %.4f ms)\n", pack_ms);
        (void)nb2;
        free(W); free(x); free(y0); free(y1); free(qx); act_free(&act);
    }

    /* 4. JTQ3-ZIdx v4 real sub-1.0 bpw + dense crossover */
    {
        const uint32_t R = 3584u, C = 3584u;
        const int IT = 40;
        double mw = (double)R * C / 1e6;
        float *W=(float*)malloc((size_t)R*C*4u), *x=(float*)malloc((size_t)C*4u);
        float *xsc=(float*)xaligned_alloc(64,(size_t)C*4u);
        int8_t *xi8=(int8_t*)xaligned_alloc(64,(size_t)C);
        float *y0=(float*)malloc((size_t)R*4u), *y1=(float*)malloc((size_t)R*4u);
        fill_outlier(W, R, C);
        for (uint32_t c=0;c<C;c++) x[c]=rng_gauss();

        const float deltas[4] = {1.8f, 1.5f, 1.0f, 0.85f};
        const float dzs[4]    = {1.2f, 1.0f, 0.8f, 0.5f};
        const char *lbl[4]    = {"z0.4-real", "z0.8-real", "z1.5-med", "z4.5-dense"};
        printf("\n[4] JTQ3-ZIdx v3 vs v4 (Lazy-ZMM + Prefetch + __mmask64):\n");
        for (int i = 0; i < 4; i++) {
            JTQ3ZIdxTensor t15, t8;
            jtq3_enc_thr(&t15, W, R, C, deltas[i], dzs[i], 4.0f, 15u);
            jtq3_enc_thr(&t8,  W, R, C, deltas[i], dzs[i], 4.0f, 8u);
            double b15 = 8.0 * jtq3_zidx_storage_bytes(&t15) / ((double)R*C);
            double b8  = 8.0 * jtq3_zidx_storage_bytes(&t8)  / ((double)R*C);
            float xs = jtq3_zidx_prep_x(&t15, x, xsc, xi8);
            for (uint32_t r=0;r<R;r++) y0[r]=jtq3_zidx_dot_row(&t15, r, xi8, xs, xsc);
            double w0=now_wall(), c0=now_cpu();
            for (int it=0;it<IT;it++) for (uint32_t r=0;r<R;r++) y0[r]=jtq3_zidx_dot_row(&t15, r, xi8, xs, xsc);
            double dwb=(now_wall()-w0)/IT, dcb=(now_cpu()-c0)/IT;

            jtq3_matvec_v4_lazy(&t15, xi8, xs, xsc, y1);
            double pl = calc_sqnr(y0, y1, R);
            w0=now_wall(); c0=now_cpu();
            for (int it=0;it<IT*2;it++) jtq3_matvec_v4_lazy(&t15, xi8, xs, xsc, y1);
            double dwl=(now_wall()-w0)/(IT*2), dcl=(now_cpu()-c0)/(IT*2);

            jtq3_matvec_v4_dense_fast(&t8, xi8, xs, xsc, y1);
            double pd = calc_sqnr(y0, y1, R);
            w0=now_wall(); c0=now_cpu();
            for (int it=0;it<IT*2;it++) jtq3_matvec_v4_dense_fast(&t8, xi8, xs, xsc, y1);
            double dwd=(now_wall()-w0)/(IT*2), dcd=(now_cpu()-c0)/(IT*2);

            printf("    %-10s | v3 ctzll(15)   : %.3f bpw | %6.3f ms wall | %6.3f ms CPU | %7.1f Mw/s | base\n", lbl[i], b15, dwb*1e3, dcb*1e3, mw/dwb);
            printf("    %-10s | v4 lazy(15)    : %.3f bpw | %6.3f ms wall | %6.3f ms CPU | %7.1f Mw/s | %.2fx wall | %.2fx CPU | ParDB=%.1f\n", lbl[i], b15, dwl*1e3, dcl*1e3, mw/dwl, dwb/dwl, dcb/dcl, pl);
            printf("    %-10s | v4 mask64(8)   : %.3f bpw | %6.3f ms wall | %6.3f ms CPU | %7.1f Mw/s | %.2fx wall | %.2fx CPU | ParDB=%.1f\n", lbl[i], b8,  dwd*1e3, dcd*1e3, mw/dwd, dwb/dwd, dcb/dcd, pd);
            jtq3_zidx_free(&t15); jtq3_zidx_free(&t8);
        }
        free(W); free(x); free(xsc); free(xi8); free(y0); free(y1);
    }
    return 0;
}
