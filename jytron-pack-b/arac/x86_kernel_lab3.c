// Jytron v1.4 x86_64 AVX-512 VNNI Kernel Lab v3
// Fixes discovered from x86_lab2_ni.s disassembly:
//  1) Pack X interleaved by group [g * B * 64 + tok * 64] -> 1 single pointer `xp` (no 8-ptr GP spill!)
//  2) `vpxord` zero-idiom inline asm (renamed away at 0 ports vs GCC's `vmovdqa32` copy!)
//  3) Exact register budget: 16 accs + wu0/1 + sv0/1 + lut + m0f + xv + d0/1 + c0/1 + xg = 28 regs (0 spills!)
//  4) Compare s64 + s32, 1-thread + 2-thread persistent pool, PLUS fair 1t & 2t L3/DRAM/FP32 roofs!
#define _POSIX_C_SOURCE 200809L
#include <immintrin.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static const uint8_t JY_TAB_U8[16] = {
      1,  30,  52,  70,  87, 102, 115, 128,
    141, 154, 169, 186, 204, 226, 255, 128
};
static const int8_t JY_TAB_S8[16] = {
    -127, -98, -76, -58, -41, -26, -13, 0,
      13,  26,  41,  58,  76,  98, 127, 0
};
#define GF_LO_MAT 0x0102040800000000ULL
#define GF_HI_MAT 0x1020408000000000ULL

static inline double now_ms(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}
static inline int32_t sat_i32(float t) {
    if (t != t) return 0;
    if (t >= 2147483648.0f) return 2147483647;
    if (t <= -2147483648.0f) return -2147483648;
    return (int32_t)lrintf(t);
}
static inline int cmp_d(const void *a, const void *b) {
    double da = *(const double *)a, db = *(const double *)b;
    return (da > db) - (da < db);
}

static inline __m512i dpbusd0(__m512i wu, __m512i xv) {
    __m512i d;
    __asm__("vpxord %0, %0, %0\n\tvpdpbusd %2, %1, %0"
            : "=&v"(d) : "v"(wu), "v"(xv));
    return d;
}
static inline __m512i dpbusd0_m(__m512i wu, const int8_t *xp) {
    __m512i d;
    __asm__("vpxord %0, %0, %0\n\tvpdpbusd %2, %1, %0"
            : "=&v"(d) : "v"(wu), "m"(*(const __m512i *)xp));
    return d;
}
static inline __m512i unpack_U2(const uint8_t *wp, __m512i lut, __m512i m0f) {
    __m512i b = _mm512_broadcast_i64x4(_mm256_loadu_si256((const __m256i *)wp));
    __m512i w = _mm512_shuffle_i64x2(b, b, 0x50);
    w = _mm512_mask_srli_epi16(w, 0xFF00FF00u, w, 4);
    return _mm512_shuffle_epi8(lut, _mm512_and_si512(w, m0f));
}
static inline __m512i unpack_GFNI2(const uint8_t *wp, __m512i lut, __m512i gf_lo, __m512i gf_hi) {
    __m512i b = _mm512_broadcast_i64x4(_mm256_loadu_si256((const __m256i *)wp));
    __m512i w = _mm512_shuffle_i64x2(b, b, 0x50);
    w = _mm512_mask_gf2p8affine_epi64_epi8(w, 0x0000FFFF0000FFFFULL, w, gf_lo, 0);
    w = _mm512_mask_gf2p8affine_epi64_epi8(w, 0xFFFF0000FFFF0000ULL, w, gf_hi, 0);
    return _mm512_shuffle_epi8(lut, w);
}

static void pack_x_and_xsum64(const int8_t *X, int8_t *Xp, float *xsumT, int K, int B) {
    const int nb64 = K >> 6;
    const __m512i ones = _mm512_set1_epi8(1), z = _mm512_setzero_si512();
    for (int g = 0; g < nb64; g++) {
        int8_t *dp = Xp + (size_t)g * B * 64;
        float *xs = xsumT + g * B;
        for (int t = 0; t < B; t++) {
            __m512i xv = _mm512_loadu_si512((const __m512i *)(X + (size_t)t * K + g * 64));
            _mm512_store_si512((__m512i *)(dp + t * 64), xv);
            xs[t] = (float)(128 * _mm512_reduce_add_epi32(_mm512_dpbusd_epi32(z, ones, xv)));
        }
    }
}

static void ref_s64(const uint8_t *w, const int8_t *X, const uint16_t *sc, int32_t *Y, int R, int K, int B) {
    const int nb = K >> 5, nb64 = K >> 6;
    for (int t = 0; t < B; t++) for (int r = 0; r < R; r++) {
        float acc = 0.0f;
        for (int b = 0; b < nb; b++) {
            int32_t dot = 0;
            const uint8_t *p = w + ((size_t)r * nb + b) * 16;
            const int8_t *xp = X + (size_t)t * K + b * 32;
            for (int j = 0; j < 16; j++) {
                dot += (int32_t)JY_TAB_S8[p[j] & 15] * xp[j];
                dot += (int32_t)JY_TAB_S8[(p[j] >> 4) & 15] * xp[j + 16];
            }
            acc += (float)dot * _cvtsh_ss(sc[(size_t)r * nb64 + (b >> 1)]);
        }
        Y[(size_t)t * R + r] = sat_i32(acc);
    }
}

// 2-row x 8-tok with packed X (1 pointer!), vpxord zero-idiom, 0 spills!
#define STEP_2X8_ONE(USE_DP, UEXPR, g_idx) do { \
    __m512i wu0 = UEXPR(wp0 + (g_idx)*32); \
    __m512i wu1 = UEXPR(wp1 + (g_idx)*32); \
    float sf0 = _cvtsh_ss(ap0[g_idx]), sf1 = _cvtsh_ss(ap1[g_idx]); \
    __m512 sv0 = _mm512_set1_ps(sf0), sv1 = _mm512_set1_ps(sf1); \
    __m256 xg = _mm256_load_ps(xs); xs += 8; \
    c0 = _mm256_fmadd_ps(xg, _mm256_set1_ps(sf0), c0); \
    c1 = _mm256_fmadd_ps(xg, _mm256_set1_ps(sf1), c1); \
    __m512i xv; \
    xv = _mm512_load_si512((const __m512i*)(xp +   0)); a00 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(USE_DP(wu0,xv)), sv0, a00); a10 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(USE_DP(wu1,xv)), sv1, a10); \
    xv = _mm512_load_si512((const __m512i*)(xp +  64)); a01 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(USE_DP(wu0,xv)), sv0, a01); a11 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(USE_DP(wu1,xv)), sv1, a11); \
    xv = _mm512_load_si512((const __m512i*)(xp + 128)); a02 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(USE_DP(wu0,xv)), sv0, a02); a12 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(USE_DP(wu1,xv)), sv1, a12); \
    xv = _mm512_load_si512((const __m512i*)(xp + 192)); a03 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(USE_DP(wu0,xv)), sv0, a03); a13 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(USE_DP(wu1,xv)), sv1, a13); \
    xv = _mm512_load_si512((const __m512i*)(xp + 256)); a04 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(USE_DP(wu0,xv)), sv0, a04); a14 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(USE_DP(wu1,xv)), sv1, a14); \
    xv = _mm512_load_si512((const __m512i*)(xp + 320)); a05 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(USE_DP(wu0,xv)), sv0, a05); a15 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(USE_DP(wu1,xv)), sv1, a15); \
    xv = _mm512_load_si512((const __m512i*)(xp + 384)); a06 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(USE_DP(wu0,xv)), sv0, a06); a16 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(USE_DP(wu1,xv)), sv1, a16); \
    xv = _mm512_load_si512((const __m512i*)(xp + 448)); a07 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(USE_DP(wu0,xv)), sv0, a07); a17 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(USE_DP(wu1,xv)), sv1, a17); \
    xp += 512; \
} while (0)

#define UP2(p)  unpack_U2(p, lut, m0f)
#define UPG2(p) unpack_GFNI2(p, lut, gf_lo, gf_hi)
#define DPI(w, x) _mm512_dpbusd_epi32(_mm512_setzero_si512(), w, x)

static __attribute__((noinline)) void mm8_2x8_U2_P(const uint8_t *w, const int8_t *Xp, const uint16_t *sc, int32_t *Y, int R, int K, const float *xsumT, int r0, int r1) {
    const int nb64 = K >> 6; const size_t rb = (size_t)nb64 * 32;
    const __m512i lut = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)JY_TAB_U8));
    const __m512i m0f = _mm512_set1_epi8(0x0F);
    for (int r = r0; r < r1; r += 2) {
        const uint8_t *wp0 = w + (size_t)r * rb, *wp1 = wp0 + rb;
        const uint16_t *ap0 = sc + (size_t)r * nb64, *ap1 = ap0 + nb64;
        const int8_t *xp = Xp; const float *xs = xsumT;
        __m512 a00=_mm512_setzero_ps(),a01=a00,a02=a00,a03=a00,a04=a00,a05=a00,a06=a00,a07=a00;
        __m512 a10=a00,a11=a00,a12=a00,a13=a00,a14=a00,a15=a00,a16=a00,a17=a00;
        __m256 c0 = _mm256_setzero_ps(), c1 = _mm256_setzero_ps();
        for (int g = 0; g < nb64; g++) {
            _mm_prefetch((const char*)(wp0+g*32+256),_MM_HINT_T0); _mm_prefetch((const char*)(wp1+g*32+256),_MM_HINT_T0);
            STEP_2X8_ONE(DPI, UP2, g);
        }
        float b0[8], b1[8]; _mm256_storeu_ps(b0, c0); _mm256_storeu_ps(b1, c1);
        Y[0*(size_t)R+r]=sat_i32(_mm512_reduce_add_ps(a00)-b0[0]); Y[0*(size_t)R+r+1]=sat_i32(_mm512_reduce_add_ps(a10)-b1[0]);
        Y[1*(size_t)R+r]=sat_i32(_mm512_reduce_add_ps(a01)-b0[1]); Y[1*(size_t)R+r+1]=sat_i32(_mm512_reduce_add_ps(a11)-b1[1]);
        Y[2*(size_t)R+r]=sat_i32(_mm512_reduce_add_ps(a02)-b0[2]); Y[2*(size_t)R+r+1]=sat_i32(_mm512_reduce_add_ps(a12)-b1[2]);
        Y[3*(size_t)R+r]=sat_i32(_mm512_reduce_add_ps(a03)-b0[3]); Y[3*(size_t)R+r+1]=sat_i32(_mm512_reduce_add_ps(a13)-b1[3]);
        Y[4*(size_t)R+r]=sat_i32(_mm512_reduce_add_ps(a04)-b0[4]); Y[4*(size_t)R+r+1]=sat_i32(_mm512_reduce_add_ps(a14)-b1[4]);
        Y[5*(size_t)R+r]=sat_i32(_mm512_reduce_add_ps(a05)-b0[5]); Y[5*(size_t)R+r+1]=sat_i32(_mm512_reduce_add_ps(a15)-b1[5]);
        Y[6*(size_t)R+r]=sat_i32(_mm512_reduce_add_ps(a06)-b0[6]); Y[6*(size_t)R+r+1]=sat_i32(_mm512_reduce_add_ps(a16)-b1[6]);
        Y[7*(size_t)R+r]=sat_i32(_mm512_reduce_add_ps(a07)-b0[7]); Y[7*(size_t)R+r+1]=sat_i32(_mm512_reduce_add_ps(a17)-b1[7]);
    }
}

static __attribute__((noinline)) void mm8_2x8_U2_P_asm(const uint8_t *w, const int8_t *Xp, const uint16_t *sc, int32_t *Y, int R, int K, const float *xsumT, int r0, int r1) {
    const int nb64 = K >> 6; const size_t rb = (size_t)nb64 * 32;
    const __m512i lut = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)JY_TAB_U8));
    const __m512i m0f = _mm512_set1_epi8(0x0F);
    for (int r = r0; r < r1; r += 2) {
        const uint8_t *wp0 = w + (size_t)r * rb, *wp1 = wp0 + rb;
        const uint16_t *ap0 = sc + (size_t)r * nb64, *ap1 = ap0 + nb64;
        const int8_t *xp = Xp; const float *xs = xsumT;
        __m512 a00=_mm512_setzero_ps(),a01=a00,a02=a00,a03=a00,a04=a00,a05=a00,a06=a00,a07=a00;
        __m512 a10=a00,a11=a00,a12=a00,a13=a00,a14=a00,a15=a00,a16=a00,a17=a00;
        __m256 c0 = _mm256_setzero_ps(), c1 = _mm256_setzero_ps();
        for (int g = 0; g < nb64; g++) {
            _mm_prefetch((const char*)(wp0+g*32+256),_MM_HINT_T0); _mm_prefetch((const char*)(wp1+g*32+256),_MM_HINT_T0);
            STEP_2X8_ONE(dpbusd0, UP2, g);
        }
        float b0[8], b1[8]; _mm256_storeu_ps(b0, c0); _mm256_storeu_ps(b1, c1);
        Y[0*(size_t)R+r]=sat_i32(_mm512_reduce_add_ps(a00)-b0[0]); Y[0*(size_t)R+r+1]=sat_i32(_mm512_reduce_add_ps(a10)-b1[0]);
        Y[1*(size_t)R+r]=sat_i32(_mm512_reduce_add_ps(a01)-b0[1]); Y[1*(size_t)R+r+1]=sat_i32(_mm512_reduce_add_ps(a11)-b1[1]);
        Y[2*(size_t)R+r]=sat_i32(_mm512_reduce_add_ps(a02)-b0[2]); Y[2*(size_t)R+r+1]=sat_i32(_mm512_reduce_add_ps(a12)-b1[2]);
        Y[3*(size_t)R+r]=sat_i32(_mm512_reduce_add_ps(a03)-b0[3]); Y[3*(size_t)R+r+1]=sat_i32(_mm512_reduce_add_ps(a13)-b1[3]);
        Y[4*(size_t)R+r]=sat_i32(_mm512_reduce_add_ps(a04)-b0[4]); Y[4*(size_t)R+r+1]=sat_i32(_mm512_reduce_add_ps(a14)-b1[4]);
        Y[5*(size_t)R+r]=sat_i32(_mm512_reduce_add_ps(a05)-b0[5]); Y[5*(size_t)R+r+1]=sat_i32(_mm512_reduce_add_ps(a15)-b1[5]);
        Y[6*(size_t)R+r]=sat_i32(_mm512_reduce_add_ps(a06)-b0[6]); Y[6*(size_t)R+r+1]=sat_i32(_mm512_reduce_add_ps(a16)-b1[6]);
        Y[7*(size_t)R+r]=sat_i32(_mm512_reduce_add_ps(a07)-b0[7]); Y[7*(size_t)R+r+1]=sat_i32(_mm512_reduce_add_ps(a17)-b1[7]);
    }
}

static __attribute__((noinline)) void mm8_2x8_U2_P_mem(const uint8_t *w, const int8_t *Xp, const uint16_t *sc, int32_t *Y, int R, int K, const float *xsumT, int r0, int r1) {
    // Memory-operand vpdpbusd (%xp), %wu, %d + vpxord! No xv register at all!
    const int nb64 = K >> 6; const size_t rb = (size_t)nb64 * 32;
    const __m512i lut = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)JY_TAB_U8));
    const __m512i m0f = _mm512_set1_epi8(0x0F);
    for (int r = r0; r < r1; r += 2) {
        const uint8_t *wp0 = w + (size_t)r * rb, *wp1 = wp0 + rb;
        const uint16_t *ap0 = sc + (size_t)r * nb64, *ap1 = ap0 + nb64;
        const int8_t *xp = Xp; const float *xs = xsumT;
        __m512 a00=_mm512_setzero_ps(),a01=a00,a02=a00,a03=a00,a04=a00,a05=a00,a06=a00,a07=a00;
        __m512 a10=a00,a11=a00,a12=a00,a13=a00,a14=a00,a15=a00,a16=a00,a17=a00;
        __m256 c0 = _mm256_setzero_ps(), c1 = _mm256_setzero_ps();
        for (int g = 0; g < nb64; g++) {
            _mm_prefetch((const char*)(wp0+g*32+256),_MM_HINT_T0); _mm_prefetch((const char*)(wp1+g*32+256),_MM_HINT_T0);
            __m512i wu0 = UP2(wp0+g*32), wu1 = UP2(wp1+g*32);
            float sf0 = _cvtsh_ss(ap0[g]), sf1 = _cvtsh_ss(ap1[g]);
            __m512 sv0 = _mm512_set1_ps(sf0), sv1 = _mm512_set1_ps(sf1);
            __m256 xg = _mm256_load_ps(xs); xs += 8;
            c0 = _mm256_fmadd_ps(xg, _mm256_set1_ps(sf0), c0);
            c1 = _mm256_fmadd_ps(xg, _mm256_set1_ps(sf1), c1);
            a00=_mm512_fmadd_ps(_mm512_cvtepi32_ps(dpbusd0_m(wu0,xp+  0)),sv0,a00); a10=_mm512_fmadd_ps(_mm512_cvtepi32_ps(dpbusd0_m(wu1,xp+  0)),sv1,a10);
            a01=_mm512_fmadd_ps(_mm512_cvtepi32_ps(dpbusd0_m(wu0,xp+ 64)),sv0,a01); a11=_mm512_fmadd_ps(_mm512_cvtepi32_ps(dpbusd0_m(wu1,xp+ 64)),sv1,a11);
            a02=_mm512_fmadd_ps(_mm512_cvtepi32_ps(dpbusd0_m(wu0,xp+128)),sv0,a02); a12=_mm512_fmadd_ps(_mm512_cvtepi32_ps(dpbusd0_m(wu1,xp+128)),sv1,a12);
            a03=_mm512_fmadd_ps(_mm512_cvtepi32_ps(dpbusd0_m(wu0,xp+192)),sv0,a03); a13=_mm512_fmadd_ps(_mm512_cvtepi32_ps(dpbusd0_m(wu1,xp+192)),sv1,a13);
            a04=_mm512_fmadd_ps(_mm512_cvtepi32_ps(dpbusd0_m(wu0,xp+256)),sv0,a04); a14=_mm512_fmadd_ps(_mm512_cvtepi32_ps(dpbusd0_m(wu1,xp+256)),sv1,a14);
            a05=_mm512_fmadd_ps(_mm512_cvtepi32_ps(dpbusd0_m(wu0,xp+320)),sv0,a05); a15=_mm512_fmadd_ps(_mm512_cvtepi32_ps(dpbusd0_m(wu1,xp+320)),sv1,a15);
            a06=_mm512_fmadd_ps(_mm512_cvtepi32_ps(dpbusd0_m(wu0,xp+384)),sv0,a06); a16=_mm512_fmadd_ps(_mm512_cvtepi32_ps(dpbusd0_m(wu1,xp+384)),sv1,a16);
            a07=_mm512_fmadd_ps(_mm512_cvtepi32_ps(dpbusd0_m(wu0,xp+448)),sv0,a07); a17=_mm512_fmadd_ps(_mm512_cvtepi32_ps(dpbusd0_m(wu1,xp+448)),sv1,a17);
            xp += 512;
        }
        float b0[8], b1[8]; _mm256_storeu_ps(b0, c0); _mm256_storeu_ps(b1, c1);
        Y[0*(size_t)R+r]=sat_i32(_mm512_reduce_add_ps(a00)-b0[0]); Y[0*(size_t)R+r+1]=sat_i32(_mm512_reduce_add_ps(a10)-b1[0]);
        Y[1*(size_t)R+r]=sat_i32(_mm512_reduce_add_ps(a01)-b0[1]); Y[1*(size_t)R+r+1]=sat_i32(_mm512_reduce_add_ps(a11)-b1[1]);
        Y[2*(size_t)R+r]=sat_i32(_mm512_reduce_add_ps(a02)-b0[2]); Y[2*(size_t)R+r+1]=sat_i32(_mm512_reduce_add_ps(a12)-b1[2]);
        Y[3*(size_t)R+r]=sat_i32(_mm512_reduce_add_ps(a03)-b0[3]); Y[3*(size_t)R+r+1]=sat_i32(_mm512_reduce_add_ps(a13)-b1[3]);
        Y[4*(size_t)R+r]=sat_i32(_mm512_reduce_add_ps(a04)-b0[4]); Y[4*(size_t)R+r+1]=sat_i32(_mm512_reduce_add_ps(a14)-b1[4]);
        Y[5*(size_t)R+r]=sat_i32(_mm512_reduce_add_ps(a05)-b0[5]); Y[5*(size_t)R+r+1]=sat_i32(_mm512_reduce_add_ps(a15)-b1[5]);
        Y[6*(size_t)R+r]=sat_i32(_mm512_reduce_add_ps(a06)-b0[6]); Y[6*(size_t)R+r+1]=sat_i32(_mm512_reduce_add_ps(a16)-b1[6]);
        Y[7*(size_t)R+r]=sat_i32(_mm512_reduce_add_ps(a07)-b0[7]); Y[7*(size_t)R+r+1]=sat_i32(_mm512_reduce_add_ps(a17)-b1[7]);
    }
}

static __attribute__((noinline)) void mm8_2x8_U2_P_b2(const uint8_t *w, const int8_t *Xp, const uint16_t *sc, int32_t *Y, int R, int K, const float *xsumT, int r0, int r1) {
    const int nb64 = K >> 6; const size_t rb = (size_t)nb64 * 32;
    const __m512i lut = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)JY_TAB_U8));
    const __m512i m0f = _mm512_set1_epi8(0x0F);
    for (int r = r0; r < r1; r += 2) {
        const uint8_t *wp0 = w + (size_t)r * rb, *wp1 = wp0 + rb;
        const uint16_t *ap0 = sc + (size_t)r * nb64, *ap1 = ap0 + nb64;
        const int8_t *xp = Xp; const float *xs = xsumT;
        __m512 a00=_mm512_setzero_ps(),a01=a00,a02=a00,a03=a00,a04=a00,a05=a00,a06=a00,a07=a00;
        __m512 a10=a00,a11=a00,a12=a00,a13=a00,a14=a00,a15=a00,a16=a00,a17=a00;
        __m256 c0 = _mm256_setzero_ps(), c1 = _mm256_setzero_ps();
        int g = 0;
        for (; g + 1 < nb64; g += 2) {
            _mm_prefetch((const char*)(wp0+g*32+256),_MM_HINT_T0); _mm_prefetch((const char*)(wp1+g*32+256),_MM_HINT_T0);
            STEP_2X8_ONE(dpbusd0, UP2, g);
            STEP_2X8_ONE(dpbusd0, UP2, g + 1);
        }
        for (; g < nb64; g++) STEP_2X8_ONE(dpbusd0, UP2, g);
        float b0[8], b1[8]; _mm256_storeu_ps(b0, c0); _mm256_storeu_ps(b1, c1);
        Y[0*(size_t)R+r]=sat_i32(_mm512_reduce_add_ps(a00)-b0[0]); Y[0*(size_t)R+r+1]=sat_i32(_mm512_reduce_add_ps(a10)-b1[0]);
        Y[1*(size_t)R+r]=sat_i32(_mm512_reduce_add_ps(a01)-b0[1]); Y[1*(size_t)R+r+1]=sat_i32(_mm512_reduce_add_ps(a11)-b1[1]);
        Y[2*(size_t)R+r]=sat_i32(_mm512_reduce_add_ps(a02)-b0[2]); Y[2*(size_t)R+r+1]=sat_i32(_mm512_reduce_add_ps(a12)-b1[2]);
        Y[3*(size_t)R+r]=sat_i32(_mm512_reduce_add_ps(a03)-b0[3]); Y[3*(size_t)R+r+1]=sat_i32(_mm512_reduce_add_ps(a13)-b1[3]);
        Y[4*(size_t)R+r]=sat_i32(_mm512_reduce_add_ps(a04)-b0[4]); Y[4*(size_t)R+r+1]=sat_i32(_mm512_reduce_add_ps(a14)-b1[4]);
        Y[5*(size_t)R+r]=sat_i32(_mm512_reduce_add_ps(a05)-b0[5]); Y[5*(size_t)R+r+1]=sat_i32(_mm512_reduce_add_ps(a15)-b1[5]);
        Y[6*(size_t)R+r]=sat_i32(_mm512_reduce_add_ps(a06)-b0[6]); Y[6*(size_t)R+r+1]=sat_i32(_mm512_reduce_add_ps(a16)-b1[6]);
        Y[7*(size_t)R+r]=sat_i32(_mm512_reduce_add_ps(a07)-b0[7]); Y[7*(size_t)R+r+1]=sat_i32(_mm512_reduce_add_ps(a17)-b1[7]);
    }
}

static __attribute__((noinline)) void mm8_2x8_GFNI2_P_b2(const uint8_t *w, const int8_t *Xp, const uint16_t *sc, int32_t *Y, int R, int K, const float *xsumT, int r0, int r1) {
    const int nb64 = K >> 6; const size_t rb = (size_t)nb64 * 32;
    const __m512i lut = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)JY_TAB_U8));
    const __m512i gf_lo = _mm512_set1_epi64(GF_LO_MAT), gf_hi = _mm512_set1_epi64(GF_HI_MAT);
    for (int r = r0; r < r1; r += 2) {
        const uint8_t *wp0 = w + (size_t)r * rb, *wp1 = wp0 + rb;
        const uint16_t *ap0 = sc + (size_t)r * nb64, *ap1 = ap0 + nb64;
        const int8_t *xp = Xp; const float *xs = xsumT;
        __m512 a00=_mm512_setzero_ps(),a01=a00,a02=a00,a03=a00,a04=a00,a05=a00,a06=a00,a07=a00;
        __m512 a10=a00,a11=a00,a12=a00,a13=a00,a14=a00,a15=a00,a16=a00,a17=a00;
        __m256 c0 = _mm256_setzero_ps(), c1 = _mm256_setzero_ps();
        int g = 0;
        for (; g + 1 < nb64; g += 2) {
            _mm_prefetch((const char*)(wp0+g*32+256),_MM_HINT_T0); _mm_prefetch((const char*)(wp1+g*32+256),_MM_HINT_T0);
            STEP_2X8_ONE(dpbusd0, UPG2, g);
            STEP_2X8_ONE(dpbusd0, UPG2, g + 1);
        }
        for (; g < nb64; g++) STEP_2X8_ONE(dpbusd0, UPG2, g);
        float b0[8], b1[8]; _mm256_storeu_ps(b0, c0); _mm256_storeu_ps(b1, c1);
        Y[0*(size_t)R+r]=sat_i32(_mm512_reduce_add_ps(a00)-b0[0]); Y[0*(size_t)R+r+1]=sat_i32(_mm512_reduce_add_ps(a10)-b1[0]);
        Y[1*(size_t)R+r]=sat_i32(_mm512_reduce_add_ps(a01)-b0[1]); Y[1*(size_t)R+r+1]=sat_i32(_mm512_reduce_add_ps(a11)-b1[1]);
        Y[2*(size_t)R+r]=sat_i32(_mm512_reduce_add_ps(a02)-b0[2]); Y[2*(size_t)R+r+1]=sat_i32(_mm512_reduce_add_ps(a12)-b1[2]);
        Y[3*(size_t)R+r]=sat_i32(_mm512_reduce_add_ps(a03)-b0[3]); Y[3*(size_t)R+r+1]=sat_i32(_mm512_reduce_add_ps(a13)-b1[3]);
        Y[4*(size_t)R+r]=sat_i32(_mm512_reduce_add_ps(a04)-b0[4]); Y[4*(size_t)R+r+1]=sat_i32(_mm512_reduce_add_ps(a14)-b1[4]);
        Y[5*(size_t)R+r]=sat_i32(_mm512_reduce_add_ps(a05)-b0[5]); Y[5*(size_t)R+r+1]=sat_i32(_mm512_reduce_add_ps(a15)-b1[5]);
        Y[6*(size_t)R+r]=sat_i32(_mm512_reduce_add_ps(a06)-b0[6]); Y[6*(size_t)R+r+1]=sat_i32(_mm512_reduce_add_ps(a16)-b1[6]);
        Y[7*(size_t)R+r]=sat_i32(_mm512_reduce_add_ps(a07)-b0[7]); Y[7*(size_t)R+r+1]=sat_i32(_mm512_reduce_add_ps(a17)-b1[7]);
    }
}

// 4-row x 4-tok with packed X (1 ptr!) + vpxord!
static __attribute__((noinline)) void mm4_4x4_U2_P_asm(const uint8_t *w, const int8_t *Xp, const uint16_t *sc, int32_t *Y, int R, int K, const float *xsumT, int r0, int r1) {
    const int nb64 = K >> 6; const size_t rb = (size_t)nb64 * 32;
    const __m512i lut = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)JY_TAB_U8));
    const __m512i m0f = _mm512_set1_epi8(0x0F);
    for (int r = r0; r < r1; r += 4) {
        const uint8_t *wp0=w+(size_t)r*rb,*wp1=wp0+rb,*wp2=wp1+rb,*wp3=wp2+rb;
        const uint16_t *ap0=sc+(size_t)r*nb64,*ap1=ap0+nb64,*ap2=ap1+nb64,*ap3=ap2+nb64;
        const int8_t *xp = Xp; const float *xs = xsumT;
        __m512 a00=_mm512_setzero_ps(),a01=a00,a02=a00,a03=a00,a10=a00,a11=a00,a12=a00,a13=a00;
        __m512 a20=a00,a21=a00,a22=a00,a23=a00,a30=a00,a31=a00,a32=a00,a33=a00;
        __m128 c0=_mm_setzero_ps(),c1=c0,c2=c0,c3=c0;
        for (int g = 0; g < nb64; g++) {
            _mm_prefetch((const char*)(wp0+g*32+256),_MM_HINT_T0); _mm_prefetch((const char*)(wp1+g*32+256),_MM_HINT_T0);
            _mm_prefetch((const char*)(wp2+g*32+256),_MM_HINT_T0); _mm_prefetch((const char*)(wp3+g*32+256),_MM_HINT_T0);
            __m512i xv0=_mm512_load_si512((const __m512i*)(xp+  0)), xv1=_mm512_load_si512((const __m512i*)(xp+ 64));
            __m512i xv2=_mm512_load_si512((const __m512i*)(xp+128)), xv3=_mm512_load_si512((const __m512i*)(xp+192));
            __m128 xg = _mm_load_ps(xs); xs += 4; xp += 256;
            #define R4(ri, wp, ap, a0, a1, a2, a3, cc) do { \
                __m512i wu = UP2(wp+g*32); float sf = _cvtsh_ss(ap[g]); __m512 sv = _mm512_set1_ps(sf); \
                a0=_mm512_fmadd_ps(_mm512_cvtepi32_ps(dpbusd0(wu,xv0)),sv,a0); \
                a1=_mm512_fmadd_ps(_mm512_cvtepi32_ps(dpbusd0(wu,xv1)),sv,a1); \
                a2=_mm512_fmadd_ps(_mm512_cvtepi32_ps(dpbusd0(wu,xv2)),sv,a2); \
                a3=_mm512_fmadd_ps(_mm512_cvtepi32_ps(dpbusd0(wu,xv3)),sv,a3); \
                cc=_mm_fmadd_ps(xg, _mm_set1_ps(sf), cc); } while(0)
            R4(0,wp0,ap0,a00,a01,a02,a03,c0); R4(1,wp1,ap1,a10,a11,a12,a13,c1);
            R4(2,wp2,ap2,a20,a21,a22,a23,c2); R4(3,wp3,ap3,a30,a31,a32,a33,c3);
            #undef R4
        }
        float b0[4],b1[4],b2[4],b3[4]; _mm_storeu_ps(b0,c0); _mm_storeu_ps(b1,c1); _mm_storeu_ps(b2,c2); _mm_storeu_ps(b3,c3);
        Y[0*(size_t)R+r]=sat_i32(_mm512_reduce_add_ps(a00)-b0[0]); Y[1*(size_t)R+r]=sat_i32(_mm512_reduce_add_ps(a01)-b0[1]); Y[2*(size_t)R+r]=sat_i32(_mm512_reduce_add_ps(a02)-b0[2]); Y[3*(size_t)R+r]=sat_i32(_mm512_reduce_add_ps(a03)-b0[3]);
        Y[0*(size_t)R+r+1]=sat_i32(_mm512_reduce_add_ps(a10)-b1[0]); Y[1*(size_t)R+r+1]=sat_i32(_mm512_reduce_add_ps(a11)-b1[1]); Y[2*(size_t)R+r+1]=sat_i32(_mm512_reduce_add_ps(a12)-b1[2]); Y[3*(size_t)R+r+1]=sat_i32(_mm512_reduce_add_ps(a13)-b1[3]);
        Y[0*(size_t)R+r+2]=sat_i32(_mm512_reduce_add_ps(a20)-b2[0]); Y[1*(size_t)R+r+2]=sat_i32(_mm512_reduce_add_ps(a21)-b2[1]); Y[2*(size_t)R+r+2]=sat_i32(_mm512_reduce_add_ps(a22)-b2[2]); Y[3*(size_t)R+r+2]=sat_i32(_mm512_reduce_add_ps(a23)-b2[3]);
        Y[0*(size_t)R+r+3]=sat_i32(_mm512_reduce_add_ps(a30)-b3[0]); Y[1*(size_t)R+r+3]=sat_i32(_mm512_reduce_add_ps(a31)-b3[1]); Y[2*(size_t)R+r+3]=sat_i32(_mm512_reduce_add_ps(a32)-b3[2]); Y[3*(size_t)R+r+3]=sat_i32(_mm512_reduce_add_ps(a33)-b3[3]);
    }
}

static __attribute__((noinline)) void mv_4r_U2_asm(const uint8_t *w, const int8_t *x, const uint16_t *sc, int32_t *y, int K, const float *xsum, int r0, int r1) {
    const int nb64 = K >> 6; const size_t rb = (size_t)nb64 * 32;
    const __m512i lut = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)JY_TAB_U8));
    const __m512i m0f = _mm512_set1_epi8(0x0F);
    for (int r = r0; r < r1; r += 4) {
        const uint8_t *wp0=w+(size_t)r*rb,*wp1=wp0+rb,*wp2=wp1+rb,*wp3=wp2+rb;
        const uint16_t *ap0=sc+(size_t)r*nb64,*ap1=ap0+nb64,*ap2=ap1+nb64,*ap3=ap2+nb64;
        __m512 a0=_mm512_setzero_ps(),a1=a0,a2=a0,a3=a0;
        __m128 cv = _mm_setzero_ps();
        for (int g = 0; g < nb64; g++) {
            _mm_prefetch((const char*)(wp0+g*32+256),_MM_HINT_T0); _mm_prefetch((const char*)(wp1+g*32+256),_MM_HINT_T0);
            _mm_prefetch((const char*)(wp2+g*32+256),_MM_HINT_T0); _mm_prefetch((const char*)(wp3+g*32+256),_MM_HINT_T0);
            __m512i xv = _mm512_loadu_si512((const __m512i*)(x+g*64));
            float s0=_cvtsh_ss(ap0[g]), s1=_cvtsh_ss(ap1[g]), s2=_cvtsh_ss(ap2[g]), s3=_cvtsh_ss(ap3[g]);
            cv = _mm_fmadd_ps(_mm_set_ps(s3,s2,s1,s0), _mm_set1_ps(xsum[g]), cv);
            a0=_mm512_fmadd_ps(_mm512_cvtepi32_ps(dpbusd0(UP2(wp0+g*32),xv)),_mm512_set1_ps(s0),a0);
            a1=_mm512_fmadd_ps(_mm512_cvtepi32_ps(dpbusd0(UP2(wp1+g*32),xv)),_mm512_set1_ps(s1),a1);
            a2=_mm512_fmadd_ps(_mm512_cvtepi32_ps(dpbusd0(UP2(wp2+g*32),xv)),_mm512_set1_ps(s2),a2);
            a3=_mm512_fmadd_ps(_mm512_cvtepi32_ps(dpbusd0(UP2(wp3+g*32),xv)),_mm512_set1_ps(s3),a3);
        }
        float c[4]; _mm_storeu_ps(c, cv);
        y[r]=sat_i32(_mm512_reduce_add_ps(a0)-c[0]); y[r+1]=sat_i32(_mm512_reduce_add_ps(a1)-c[1]);
        y[r+2]=sat_i32(_mm512_reduce_add_ps(a2)-c[2]); y[r+3]=sat_i32(_mm512_reduce_add_ps(a3)-c[3]);
    }
}

// Compute throughput floor: ONLY dpbusd0 + cvt + fmadd (no unpack, no scale load, no xsum)
static __attribute__((noinline)) void peak_2x8(const int8_t *Xp, float *out, int R, int K) {
    const int nb64 = K >> 6;
    __m512i wu0 = _mm512_set1_epi8(1), wu1 = _mm512_set1_epi8(2);
    __m512 sv = _mm512_set1_ps(0.125f);
    for (int r = 0; r < R; r += 2) {
        const int8_t *xp = Xp;
        __m512 a00=_mm512_setzero_ps(),a01=a00,a02=a00,a03=a00,a04=a00,a05=a00,a06=a00,a07=a00;
        __m512 a10=a00,a11=a00,a12=a00,a13=a00,a14=a00,a15=a00,a16=a00,a17=a00;
        for (int g = 0; g < nb64; g++, xp += 512) {
            __m512i xv;
            xv=_mm512_load_si512((const __m512i*)(xp+  0)); a00=_mm512_fmadd_ps(_mm512_cvtepi32_ps(dpbusd0(wu0,xv)),sv,a00); a10=_mm512_fmadd_ps(_mm512_cvtepi32_ps(dpbusd0(wu1,xv)),sv,a10);
            xv=_mm512_load_si512((const __m512i*)(xp+ 64)); a01=_mm512_fmadd_ps(_mm512_cvtepi32_ps(dpbusd0(wu0,xv)),sv,a01); a11=_mm512_fmadd_ps(_mm512_cvtepi32_ps(dpbusd0(wu1,xv)),sv,a11);
            xv=_mm512_load_si512((const __m512i*)(xp+128)); a02=_mm512_fmadd_ps(_mm512_cvtepi32_ps(dpbusd0(wu0,xv)),sv,a02); a12=_mm512_fmadd_ps(_mm512_cvtepi32_ps(dpbusd0(wu1,xv)),sv,a12);
            xv=_mm512_load_si512((const __m512i*)(xp+192)); a03=_mm512_fmadd_ps(_mm512_cvtepi32_ps(dpbusd0(wu0,xv)),sv,a03); a13=_mm512_fmadd_ps(_mm512_cvtepi32_ps(dpbusd0(wu1,xv)),sv,a13);
            xv=_mm512_load_si512((const __m512i*)(xp+256)); a04=_mm512_fmadd_ps(_mm512_cvtepi32_ps(dpbusd0(wu0,xv)),sv,a04); a14=_mm512_fmadd_ps(_mm512_cvtepi32_ps(dpbusd0(wu1,xv)),sv,a14);
            xv=_mm512_load_si512((const __m512i*)(xp+320)); a05=_mm512_fmadd_ps(_mm512_cvtepi32_ps(dpbusd0(wu0,xv)),sv,a05); a15=_mm512_fmadd_ps(_mm512_cvtepi32_ps(dpbusd0(wu1,xv)),sv,a15);
            xv=_mm512_load_si512((const __m512i*)(xp+384)); a06=_mm512_fmadd_ps(_mm512_cvtepi32_ps(dpbusd0(wu0,xv)),sv,a06); a16=_mm512_fmadd_ps(_mm512_cvtepi32_ps(dpbusd0(wu1,xv)),sv,a16);
            xv=_mm512_load_si512((const __m512i*)(xp+448)); a07=_mm512_fmadd_ps(_mm512_cvtepi32_ps(dpbusd0(wu0,xv)),sv,a07); a17=_mm512_fmadd_ps(_mm512_cvtepi32_ps(dpbusd0(wu1,xv)),sv,a17);
        }
        out[0] += _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(a00,a01),_mm512_add_ps(a02,a03)));
        out[1] += _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(a04,a05),_mm512_add_ps(a06,a07)));
        out[2] += _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(a10,a11),_mm512_add_ps(a12,a13)));
        out[3] += _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(a14,a15),_mm512_add_ps(a16,a17)));
    }
}

// Persistent 2-thread pool for L3/DRAM/FP32/s64 fair 1t vs 2t comparison
static volatile int g_gen = 0, g_done = 0, g_stop = 0, g_mode = 0;
static const uint8_t *g_w; static const int8_t *g_X; static const uint16_t *g_sc;
static int32_t *g_Y; static const float *g_xs, *g_fp; static float *g_fy; static int g_R, g_K;
static void fp32_mv_avx(const float *W, const float *x, float *y, int K, int r0, int r1) {
    for (int r = r0; r < r1; r += 2) {
        const float *w0 = W + (size_t)r * K, *w1 = w0 + K;
        __m512 a0 = _mm512_setzero_ps(), a1 = a0;
        for (int k = 0; k < K; k += 16) {
            __m512 xv = _mm512_loadu_ps(x + k);
            a0 = _mm512_fmadd_ps(_mm512_loadu_ps(w0 + k), xv, a0);
            a1 = _mm512_fmadd_ps(_mm512_loadu_ps(w1 + k), xv, a1);
        }
        y[r] = _mm512_reduce_add_ps(a0); y[r + 1] = _mm512_reduce_add_ps(a1);
    }
}
static void *worker(void *u) { (void)u; int seen = 0;
    while (!g_stop) {
        while (g_gen == seen && !g_stop) _mm_pause();
        if (g_stop) break; seen = g_gen;
        if (g_mode == 1) mv_4r_U2_asm(g_w, g_X, g_sc, g_Y, g_K, g_xs, g_R/2, g_R);
        else if (g_mode == 4) mm4_4x4_U2_P_asm(g_w, g_X, g_sc, g_Y, g_R, g_K, g_xs, g_R/2, g_R);
        else if (g_mode == 8) mm8_2x8_U2_P_asm(g_w, g_X, g_sc, g_Y, g_R, g_K, g_xs, g_R/2, g_R);
        else if (g_mode == 9) fp32_mv_avx(g_fp, g_xs, g_fy, g_K, g_R/2, g_R);
        __atomic_store_n(&g_done, 1, __ATOMIC_RELEASE);
    } return NULL;
}
static void pool_do(int m, const uint8_t *w, const int8_t *X, const uint16_t *sc, int32_t *Y, const float *xs, const float *fp, float *fy, int R, int K) {
    g_mode=m; g_w=w; g_X=X; g_sc=sc; g_Y=Y; g_xs=xs; g_fp=fp; g_fy=fy; g_R=R; g_K=K;
    __atomic_store_n(&g_done, 0, __ATOMIC_RELAXED); __atomic_add_fetch(&g_gen, 1, __ATOMIC_RELEASE);
    if (m == 1) mv_4r_U2_asm(w, X, sc, Y, K, xs, 0, R/2);
    else if (m == 4) mm4_4x4_U2_P_asm(w, X, sc, Y, R, K, xs, 0, R/2);
    else if (m == 8) mm8_2x8_U2_P_asm(w, X, sc, Y, R, K, xs, 0, R/2);
    else if (m == 9) fp32_mv_avx(fp, xs, fy, K, 0, R/2);
    while (!__atomic_load_n(&g_done, __ATOMIC_ACQUIRE)) _mm_pause();
}

int main(void) {
    const int L = 4, R = 2048, K = 4096;
    const size_t w_l = (size_t)R * (K / 2), s_l = (size_t)R * (K / 64);
    uint8_t *W = aligned_alloc(64, L * w_l);
    uint16_t *S = aligned_alloc(64, L * s_l * 2);
    int8_t *X = aligned_alloc(64, 8 * (size_t)K);
    int8_t *Xp4 = aligned_alloc(64, 4 * (size_t)K);
    int8_t *Xp8 = aligned_alloc(64, 8 * (size_t)K);
    float *xs1 = aligned_alloc(64, (K/64)*4), *xs4 = aligned_alloc(64, 4*(K/64)*4), *xs8 = aligned_alloc(64, 8*(K/64)*4);
    int32_t *Y = aligned_alloc(64, 8 * (size_t)R * 4), *Yref = aligned_alloc(64, 8 * (size_t)R * 4);
    for (size_t i = 0; i < L * w_l; i++) W[i] = (uint8_t)(((i*7+3)%15) | (((i*11+5)%15) << 4));
    float sf[4] = {0.0625f, 0.125f, -0.09375f, 0.15625f};
    uint16_t sv[4]; for (int i = 0; i < 4; i++) sv[i] = _cvtss_sh(sf[i], 0);
    for (size_t i = 0; i < L * s_l; i++) S[i] = sv[i & 3];
    for (int i = 0; i < 8 * K; i++) X[i] = (int8_t)(((i*17+3)%127) - 63);

    ref_s64(W, X, S, Yref, 64, 512, 8);
    pack_x_and_xsum64(X, Xp4, xs1, 512, 1);
    pack_x_and_xsum64(X, Xp4, xs4, 512, 4);
    pack_x_and_xsum64(X, Xp8, xs8, 512, 8);
    mv_4r_U2_asm(W,X,S,Y,512,xs1,0,64); for(int i=0;i<64;i++) if(Y[i]!=Yref[i]){printf("FAIL mv i=%d\n",i);return 1;}
    mm4_4x4_U2_P_asm(W,Xp4,S,Y,64,512,xs4,0,64); for(int i=0;i<4*64;i++) if(Y[i]!=Yref[i]){printf("FAIL mm4 i=%d\n",i);return 1;}
    mm8_2x8_U2_P(W,Xp8,S,Y,64,512,xs8,0,64); for(int i=0;i<8*64;i++) if(Y[i]!=Yref[i]){printf("FAIL mm8_P i=%d\n",i);return 1;}
    mm8_2x8_U2_P_asm(W,Xp8,S,Y,64,512,xs8,0,64); for(int i=0;i<8*64;i++) if(Y[i]!=Yref[i]){printf("FAIL mm8_asm i=%d\n",i);return 1;}
    mm8_2x8_U2_P_mem(W,Xp8,S,Y,64,512,xs8,0,64); for(int i=0;i<8*64;i++) if(Y[i]!=Yref[i]){printf("FAIL mm8_mem i=%d\n",i);return 1;}
    mm8_2x8_U2_P_b2(W,Xp8,S,Y,64,512,xs8,0,64); for(int i=0;i<8*64;i++) if(Y[i]!=Yref[i]){printf("FAIL mm8_b2 i=%d\n",i);return 1;}
    mm8_2x8_GFNI2_P_b2(W,Xp8,S,Y,64,512,xs8,0,64); for(int i=0;i<8*64;i++) if(Y[i]!=Yref[i]){printf("FAIL mm8_gfni2_b2 i=%d\n",i);return 1;}
    printf("ALL V3 PARITY OK\n");

    pack_x_and_xsum64(X, Xp4, xs1, K, 1);
    pack_x_and_xsum64(X, Xp4, xs4, K, 4);
    pack_x_and_xsum64(X, Xp8, xs8, K, 8);
    float *fpW = aligned_alloc(64, (size_t)L * R * K * 4);
    float *fpx = aligned_alloc(64, K * 4), *fpy = aligned_alloc(64, R * 4);
    for (int i = 0; i < K; i++) fpx[i] = (float)X[i];
    for (size_t i = 0; i < (size_t)L * R * K; i += 64) fpW[i] = 0.01f;
    float dummy[4] = {0};

    pthread_t th; pthread_create(&th, NULL, worker, NULL);
    const int NRUN = 15; double ts[15];
    #define B(lbl, Bsz, ...) do { \
        for (int _w=0;_w<3;_w++) { __VA_ARGS__; } \
        for (int _i=0;_i<NRUN;_i++) { double _t=now_ms(); __VA_ARGS__; ts[_i]=now_ms()-_t; } \
        qsort(ts, NRUN, sizeof(double), cmp_d); \
        printf("%-22s B=%d: %6.3f ms [%5.3f,%5.3f]  %5.3f/tok  (%5.2f GB/s)\n", lbl, Bsz, ts[NRUN/2], ts[0], ts[NRUN-1], ts[NRUN/2]/(Bsz), (L*w_l/1e9)/(ts[NRUN/2]/1e3)); \
    } while(0)

    B("peak_2x8_1t",       8, for(int l=0;l<L;l++) peak_2x8(Xp8, dummy, R, K));
    B("fp32_134M_1t",      1, for(int l=0;l<L;l++) fp32_mv_avx(fpW+(size_t)l*R*K, fpx, fpy, K, 0, R));
    B("fp32_134M_2t",      1, for(int l=0;l<L;l++) pool_do(9,NULL,NULL,NULL,NULL,fpx,fpW+(size_t)l*R*K,fpy,R,K));
    B("mv_4r_U2_asm_1t",   1, for(int l=0;l<L;l++) mv_4r_U2_asm(W+l*w_l,X,S+l*s_l,Y,K,xs1,0,R));
    B("mv_4r_U2_asm_2t",   1, for(int l=0;l<L;l++) pool_do(1,W+l*w_l,X,S+l*s_l,Y,xs1,NULL,NULL,R,K));
    B("mm4_4x4_U2_P_1t",   4, for(int l=0;l<L;l++) mm4_4x4_U2_P_asm(W+l*w_l,Xp4,S+l*s_l,Y,R,K,xs4,0,R));
    B("mm4_4x4_U2_P_2t",   4, for(int l=0;l<L;l++) pool_do(4,W+l*w_l,Xp4,S+l*s_l,Y,xs4,NULL,NULL,R,K));
    B("mm8_2x8_U2_P_1t",   8, for(int l=0;l<L;l++) mm8_2x8_U2_P(W+l*w_l,Xp8,S+l*s_l,Y,R,K,xs8,0,R));
    B("mm8_2x8_U2_P_asm",  8, for(int l=0;l<L;l++) mm8_2x8_U2_P_asm(W+l*w_l,Xp8,S+l*s_l,Y,R,K,xs8,0,R));
    B("mm8_2x8_U2_P_mem",  8, for(int l=0;l<L;l++) mm8_2x8_U2_P_mem(W+l*w_l,Xp8,S+l*s_l,Y,R,K,xs8,0,R));
    B("mm8_2x8_U2_P_b2",   8, for(int l=0;l<L;l++) mm8_2x8_U2_P_b2(W+l*w_l,Xp8,S+l*s_l,Y,R,K,xs8,0,R));
    B("mm8_2x8_GFNI2_b2",  8, for(int l=0;l<L;l++) mm8_2x8_GFNI2_P_b2(W+l*w_l,Xp8,S+l*s_l,Y,R,K,xs8,0,R));
    B("mm8_2x8_U2_P_2t",   8, for(int l=0;l<L;l++) pool_do(8,W+l*w_l,Xp8,S+l*s_l,Y,xs8,NULL,NULL,R,K));

    // Also measure Cold-DRAM (130 MiB weights > 54 MiB L3!)
    const int LC = 32; // 32 * 4 MiB = 128 MiB weights!
    uint8_t *WC = aligned_alloc(64, (size_t)LC * w_l);
    uint16_t *SC = aligned_alloc(64, (size_t)LC * s_l * 2);
    float *fpWC = aligned_alloc(64, (size_t)LC * R * K * 4);
    memset(WC, 0x35, (size_t)LC * w_l); memset(SC, 0x38, (size_t)LC * s_l * 2);
    memset(fpWC, 0, (size_t)LC * R * K * 4);
    printf("--- COLD DRAM 128 MiB s64 vs 1024 MiB FP32 ---\n");
    double _tc[5];
    #define BC(lbl, Bsz, ...) do { \
        for (int _i=0;_i<5;_i++) { double _t=now_ms(); __VA_ARGS__; _tc[_i]=now_ms()-_t; } \
        qsort(_tc, 5, sizeof(double), cmp_d); \
        printf("%-22s B=%d: %7.3f ms  %5.3f/tok  (%5.2f GB/s)\n", lbl, Bsz, _tc[2], _tc[2]/(Bsz), ((double)LC*w_l/1e9)/(_tc[2]/1e3)); \
    } while(0)
    BC("COLD_fp32_1t", 1, for(int l=0;l<LC;l++) fp32_mv_avx(fpWC+(size_t)l*R*K, fpx, fpy, K, 0, R));
    BC("COLD_fp32_2t", 1, for(int l=0;l<LC;l++) pool_do(9,NULL,NULL,NULL,NULL,fpx,fpWC+(size_t)l*R*K,fpy,R,K));
    BC("COLD_mv_1t",   1, for(int l=0;l<LC;l++) mv_4r_U2_asm(WC+(size_t)l*w_l,X,SC+(size_t)l*s_l,Y,K,xs1,0,R));
    BC("COLD_mv_2t",   1, for(int l=0;l<LC;l++) pool_do(1,WC+(size_t)l*w_l,X,SC+(size_t)l*s_l,Y,xs1,NULL,NULL,R,K));
    BC("COLD_mm4_1t",  4, for(int l=0;l<LC;l++) mm4_4x4_U2_P_asm(WC+(size_t)l*w_l,Xp4,SC+(size_t)l*s_l,Y,R,K,xs4,0,R));
    BC("COLD_mm4_2t",  4, for(int l=0;l<LC;l++) pool_do(4,WC+(size_t)l*w_l,Xp4,SC+(size_t)l*s_l,Y,xs4,NULL,NULL,R,K));
    BC("COLD_mm8_1t",  8, for(int l=0;l<LC;l++) mm8_2x8_U2_P_asm(WC+(size_t)l*w_l,Xp8,SC+(size_t)l*s_l,Y,R,K,xs8,0,R));
    BC("COLD_mm8_2t",  8, for(int l=0;l<LC;l++) pool_do(8,WC+(size_t)l*w_l,Xp8,SC+(size_t)l*s_l,Y,xs8,NULL,NULL,R,K));

    g_stop = 1; __atomic_add_fetch(&g_gen, 1, __ATOMIC_RELEASE); pthread_join(th, NULL);
    free(WC); free(SC); free(fpWC); free(fpW); free(fpx); free(fpy);
    free(W); free(S); free(X); free(Xp4); free(Xp8); free(xs1); free(xs4); free(xs8); free(Y); free(Yref);
    printf("sink=%f\n", dummy[0]+dummy[1]+dummy[2]+dummy[3]);
    return 0;
}
