// Jytron v1.4 x86_64 AVX-512 VNNI Kernel Lab v2 — pushing toward hardware compute roof!
// Tests:
//  - unpack_U2 vs unpack_U2V (VBMI vpermb) vs unpack_GFNI (shift+mask in 1 op!)
//  - transposed XsumT[g*8+j] as __m256 (1 load + 2 ymm FMA vs 8 strided loads + 16 scalar FMAs!)
//  - B=1: mv_U2 vs mv_8r_U2 vs mv_U2V vs mv_GFNI vs mv_no_pf vs mv_2thr
//  - B=4: mm4_4x4_U2 vs mm4_4x4_U2_xsumT vs mm4_4x4_U2V vs mm4_4x4_GFNI vs mm4_2x4_U2 vs mm4_4x4_2thr
//  - B=8: mm8_2x8_U2 vs mm8_2x8_U2_xsumT vs mm8_2x8_U2V vs mm8_2x8_GFNI vs mm8_2x8_U2_pf512 vs mm8_2x8_2thr
//  - B=8: mm8_4x2x4_U2 vs mm8_2x8_U2_unroll2 (K unroll 2) vs mm8_2x8_U2_i32_acc? (1 group = 1 scale)
//  - B=5,6,7: mm_2xN_U2_xsumT
//  - s32: old mm_s32 2x4 vs new 4x4_U2 vs 2x8_U2!
//  - 2-thread persistent pthread pool (NO pthread_create per call!)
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

static inline __m512i unpack_U2(const uint8_t *wp, __m512i lut, __m512i m0f) {
    __m512i b = _mm512_broadcast_i64x4(_mm256_loadu_si256((const __m256i *)wp));
    __m512i w = _mm512_shuffle_i64x2(b, b, 0x50);
    w = _mm512_mask_srli_epi16(w, 0xFF00FF00u, w, 4);
    return _mm512_shuffle_epi8(lut, _mm512_and_si512(w, m0f));
}
static inline __m512i unpack_U2V(const uint8_t *wp, __m512i lut, __m512i m0f) {
    __m512i b = _mm512_broadcast_i64x4(_mm256_loadu_si256((const __m256i *)wp));
    __m512i w = _mm512_shuffle_i64x2(b, b, 0x50);
    w = _mm512_mask_srli_epi16(w, 0xFF00FF00u, w, 4);
    return _mm512_permutexvar_epi8(_mm512_and_si512(w, m0f), lut);
}
static inline __m512i unpack_GFNI(const uint8_t *wp, __m512i lut, __m512i m0f, __m512i gf_sr4) {
    __m512i b = _mm512_broadcast_i64x4(_mm256_loadu_si256((const __m256i *)wp));
    __m512i w = _mm512_shuffle_i64x2(b, b, 0x50);
    // Shift+mask high nibble lanes (bytes 16..31 and 48..63 -> mask 0xFFFF0000FFFF0000ULL) in ONE GFNI op!
    w = _mm512_mask_gf2p8affine_epi64_epi8(w, 0xFFFF0000FFFF0000ULL, w, gf_sr4, 0);
    return _mm512_shuffle_epi8(lut, _mm512_and_si512(w, m0f));
}
// Even better GFNI: test GFNI directly replacing (mask_srli + and) using TWO masks! No, and m0f stays 1 op.
// Wait: what about _mm512_mask_gf2p8affine_epi64_epi8 for LOW nibble too? Then 2 GFNI ops, 0 shift, 0 and, 0 m0f reg!
static inline __m512i unpack_GFNI2(const uint8_t *wp, __m512i lut, __m512i gf_lo, __m512i gf_hi) {
    __m512i b = _mm512_broadcast_i64x4(_mm256_loadu_si256((const __m256i *)wp));
    __m512i w = _mm512_shuffle_i64x2(b, b, 0x50);
    w = _mm512_mask_gf2p8affine_epi64_epi8(w, 0x0000FFFF0000FFFFULL, w, gf_lo, 0);
    w = _mm512_mask_gf2p8affine_epi64_epi8(w, 0xFFFF0000FFFF0000ULL, w, gf_hi, 0);
    return _mm512_shuffle_epi8(lut, w);
}
// GFNI matrix: row 0 = out bit 7 ... row 7 = out bit 0; byte r encodes which input bits XOR to out bit (7-r).
// Little-endian uint64: byte 0 is MSB (row 0 = bit 7), byte 7 is LSB (row 7 = bit 0)?
// Intel SDM: qword[63:56] = row 0 (out bit 7), ..., qword[7:0] = row 7 (out bit 0). Let's verify in parity!
// Intel SDM GF2P8AFFINEQB: byte i (bits 8i..8i+7) computes out bit (7-i).
// Bytes 0..3 -> out bits 7..4 (0x00); bytes 4..7 -> out bits 3..0.
#define GF_LO_MAT 0x0102040800000000ULL
#define GF_HI_MAT 0x1020408000000000ULL

static void precomp_xsum64_T(const int8_t *X, float *xsumT, int K, int B, int strideB) {
    const int nb64 = K >> 6;
    const __m512i ones = _mm512_set1_epi8(1), z = _mm512_setzero_si512();
    for (int g = 0; g < nb64; g++) {
        float *dst = xsumT + g * strideB;
        for (int t = 0; t < B; t++) {
            __m512i xv = _mm512_loadu_si512((const __m512i *)(X + (size_t)t * K + g * 64));
            dst[t] = (float)(128 * _mm512_reduce_add_epi32(_mm512_dpbusd_epi32(z, ones, xv)));
        }
    }
}

static void ref_s64(const uint8_t *w, const int8_t *X, const uint16_t *sc, int32_t *Y, int R, int K, int B) {
    const int nb = K >> 5, nb64 = K >> 6;
    for (int t = 0; t < B; t++) {
        for (int r = 0; r < R; r++) {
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
}

#define UP2(p)  unpack_U2(p, lut, m0f)
#define UP2V(p) unpack_U2V(p, lut, m0f)
#define UPG(p)  unpack_GFNI(p, lut, m0f, gf_hi)
#define UPG2(p) unpack_GFNI2(p, lut, gf_lo, gf_hi)

// B=1 4-row & 8-row with different unpacks + prefetch
static void mv_4r_U2(const uint8_t *w, const int8_t *x, const uint16_t *sc, int32_t *y, int R, int K, const float *xsum, int r0, int r1) {
    const int nb64 = K >> 6; const size_t rb = (size_t)nb64 * 32;
    const __m512i lut = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)JY_TAB_U8));
    const __m512i m0f = _mm512_set1_epi8(0x0F), z = _mm512_setzero_si512();
    for (int r = r0; r < r1; r += 4) {
        const uint8_t *wp0=w+(size_t)r*rb, *wp1=wp0+rb, *wp2=wp1+rb, *wp3=wp2+rb;
        const uint16_t *ap0=sc+(size_t)r*nb64, *ap1=ap0+nb64, *ap2=ap1+nb64, *ap3=ap2+nb64;
        __m512 a0=_mm512_setzero_ps(),a1=a0,a2=a0,a3=a0;
        __m128 cv = _mm_setzero_ps();
        for (int g = 0; g < nb64; g++) {
            _mm_prefetch((const char*)(wp0+g*32+256),_MM_HINT_T0); _mm_prefetch((const char*)(wp1+g*32+256),_MM_HINT_T0);
            _mm_prefetch((const char*)(wp2+g*32+256),_MM_HINT_T0); _mm_prefetch((const char*)(wp3+g*32+256),_MM_HINT_T0);
            __m512i xv = _mm512_loadu_si512((const __m512i*)(x+g*64));
            float s0=_cvtsh_ss(ap0[g]), s1=_cvtsh_ss(ap1[g]), s2=_cvtsh_ss(ap2[g]), s3=_cvtsh_ss(ap3[g]);
            __m128 sv4 = _mm_set_ps(s3, s2, s1, s0);
            cv = _mm_fmadd_ps(sv4, _mm_set1_ps(xsum[g]), cv);
            a0=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z,UP2(wp0+g*32),xv)),_mm512_set1_ps(s0),a0);
            a1=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z,UP2(wp1+g*32),xv)),_mm512_set1_ps(s1),a1);
            a2=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z,UP2(wp2+g*32),xv)),_mm512_set1_ps(s2),a2);
            a3=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z,UP2(wp3+g*32),xv)),_mm512_set1_ps(s3),a3);
        }
        float c[4]; _mm_storeu_ps(c, cv);
        y[r]=sat_i32(_mm512_reduce_add_ps(a0)-c[0]); y[r+1]=sat_i32(_mm512_reduce_add_ps(a1)-c[1]);
        y[r+2]=sat_i32(_mm512_reduce_add_ps(a2)-c[2]); y[r+3]=sat_i32(_mm512_reduce_add_ps(a3)-c[3]);
    }
}

static void mv_4r_GFNI(const uint8_t *w, const int8_t *x, const uint16_t *sc, int32_t *y, int R, int K, const float *xsum, int r0, int r1) {
    const int nb64 = K >> 6; const size_t rb = (size_t)nb64 * 32;
    const __m512i lut = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)JY_TAB_U8));
    const __m512i m0f = _mm512_set1_epi8(0x0F), z = _mm512_setzero_si512();
    const __m512i gf_hi = _mm512_set1_epi64(GF_HI_MAT);
    for (int r = r0; r < r1; r += 4) {
        const uint8_t *wp0=w+(size_t)r*rb, *wp1=wp0+rb, *wp2=wp1+rb, *wp3=wp2+rb;
        const uint16_t *ap0=sc+(size_t)r*nb64, *ap1=ap0+nb64, *ap2=ap1+nb64, *ap3=ap2+nb64;
        __m512 a0=_mm512_setzero_ps(),a1=a0,a2=a0,a3=a0;
        float c0=0,c1=0,c2=0,c3=0;
        for (int g = 0; g < nb64; g++) {
            _mm_prefetch((const char*)(wp0+g*32+256),_MM_HINT_T0); _mm_prefetch((const char*)(wp1+g*32+256),_MM_HINT_T0);
            _mm_prefetch((const char*)(wp2+g*32+256),_MM_HINT_T0); _mm_prefetch((const char*)(wp3+g*32+256),_MM_HINT_T0);
            __m512i xv = _mm512_loadu_si512((const __m512i*)(x+g*64));
            float s0=_cvtsh_ss(ap0[g]), s1=_cvtsh_ss(ap1[g]), s2=_cvtsh_ss(ap2[g]), s3=_cvtsh_ss(ap3[g]), xg=xsum[g];
            a0=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z,UPG(wp0+g*32),xv)),_mm512_set1_ps(s0),a0);
            a1=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z,UPG(wp1+g*32),xv)),_mm512_set1_ps(s1),a1);
            a2=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z,UPG(wp2+g*32),xv)),_mm512_set1_ps(s2),a2);
            a3=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z,UPG(wp3+g*32),xv)),_mm512_set1_ps(s3),a3);
            c0+=xg*s0; c1+=xg*s1; c2+=xg*s2; c3+=xg*s3;
        }
        y[r]=sat_i32(_mm512_reduce_add_ps(a0)-c0); y[r+1]=sat_i32(_mm512_reduce_add_ps(a1)-c1);
        y[r+2]=sat_i32(_mm512_reduce_add_ps(a2)-c2); y[r+3]=sat_i32(_mm512_reduce_add_ps(a3)-c3);
    }
}

static void mv_4r_GFNI2(const uint8_t *w, const int8_t *x, const uint16_t *sc, int32_t *y, int R, int K, const float *xsum, int r0, int r1) {
    const int nb64 = K >> 6; const size_t rb = (size_t)nb64 * 32;
    const __m512i lut = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)JY_TAB_U8));
    const __m512i z = _mm512_setzero_si512();
    const __m512i gf_lo = _mm512_set1_epi64(GF_LO_MAT), gf_hi = _mm512_set1_epi64(GF_HI_MAT);
    for (int r = r0; r < r1; r += 4) {
        const uint8_t *wp0=w+(size_t)r*rb, *wp1=wp0+rb, *wp2=wp1+rb, *wp3=wp2+rb;
        const uint16_t *ap0=sc+(size_t)r*nb64, *ap1=ap0+nb64, *ap2=ap1+nb64, *ap3=ap2+nb64;
        __m512 a0=_mm512_setzero_ps(),a1=a0,a2=a0,a3=a0;
        float c0=0,c1=0,c2=0,c3=0;
        for (int g = 0; g < nb64; g++) {
            _mm_prefetch((const char*)(wp0+g*32+256),_MM_HINT_T0); _mm_prefetch((const char*)(wp1+g*32+256),_MM_HINT_T0);
            _mm_prefetch((const char*)(wp2+g*32+256),_MM_HINT_T0); _mm_prefetch((const char*)(wp3+g*32+256),_MM_HINT_T0);
            __m512i xv = _mm512_loadu_si512((const __m512i*)(x+g*64));
            float s0=_cvtsh_ss(ap0[g]), s1=_cvtsh_ss(ap1[g]), s2=_cvtsh_ss(ap2[g]), s3=_cvtsh_ss(ap3[g]), xg=xsum[g];
            a0=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z,UPG2(wp0+g*32),xv)),_mm512_set1_ps(s0),a0);
            a1=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z,UPG2(wp1+g*32),xv)),_mm512_set1_ps(s1),a1);
            a2=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z,UPG2(wp2+g*32),xv)),_mm512_set1_ps(s2),a2);
            a3=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z,UPG2(wp3+g*32),xv)),_mm512_set1_ps(s3),a3);
            c0+=xg*s0; c1+=xg*s1; c2+=xg*s2; c3+=xg*s3;
        }
        y[r]=sat_i32(_mm512_reduce_add_ps(a0)-c0); y[r+1]=sat_i32(_mm512_reduce_add_ps(a1)-c1);
        y[r+2]=sat_i32(_mm512_reduce_add_ps(a2)-c2); y[r+3]=sat_i32(_mm512_reduce_add_ps(a3)-c3);
    }
}

// B=4 4x4 with U2 + transposed xsumT (__m128) + optional GFNI / VBMI
#define DEF_MM4_4X4(NAME, UNPACK_EXPR, EXTRAS) \
static void NAME(const uint8_t *w, const int8_t *X, const uint16_t *sc, int32_t *Y, int R, int K, const float *xsumT, int r0, int r1) { \
    const int nb64 = K >> 6; const size_t rb = (size_t)nb64 * 32; \
    const __m512i lut = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)JY_TAB_U8)); \
    const __m512i m0f = _mm512_set1_epi8(0x0F), z = _mm512_setzero_si512(); (void)m0f; EXTRAS \
    const int8_t *x0=X, *x1=x0+K, *x2=x1+K, *x3=x2+K; \
    for (int r = r0; r < r1; r += 4) { \
        const uint8_t *wp0=w+(size_t)r*rb,*wp1=wp0+rb,*wp2=wp1+rb,*wp3=wp2+rb; \
        const uint16_t *ap0=sc+(size_t)r*nb64,*ap1=ap0+nb64,*ap2=ap1+nb64,*ap3=ap2+nb64; \
        __m512 a00=_mm512_setzero_ps(),a01=a00,a02=a00,a03=a00,a10=a00,a11=a00,a12=a00,a13=a00; \
        __m512 a20=a00,a21=a00,a22=a00,a23=a00,a30=a00,a31=a00,a32=a00,a33=a00; \
        __m128 c0=_mm_setzero_ps(),c1=c0,c2=c0,c3=c0; \
        for (int g = 0; g < nb64; g++) { \
            _mm_prefetch((const char*)(wp0+g*32+256),_MM_HINT_T0); _mm_prefetch((const char*)(wp1+g*32+256),_MM_HINT_T0); \
            _mm_prefetch((const char*)(wp2+g*32+256),_MM_HINT_T0); _mm_prefetch((const char*)(wp3+g*32+256),_MM_HINT_T0); \
            __m512i xv0=_mm512_loadu_si512((const __m512i*)(x0+g*64)), xv1=_mm512_loadu_si512((const __m512i*)(x1+g*64)); \
            __m512i xv2=_mm512_loadu_si512((const __m512i*)(x2+g*64)), xv3=_mm512_loadu_si512((const __m512i*)(x3+g*64)); \
            __m128 xg = _mm_loadu_ps(xsumT + g * 4); \
            { __m512i wu=UNPACK_EXPR(wp0+g*32); __m512 sv=_mm512_set1_ps(_cvtsh_ss(ap0[g])); \
              a00=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z,wu,xv0)),sv,a00); \
              a01=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z,wu,xv1)),sv,a01); \
              a02=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z,wu,xv2)),sv,a02); \
              a03=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z,wu,xv3)),sv,a03); \
              c0=_mm_fmadd_ps(xg, _mm_set1_ps(_cvtsh_ss(ap0[g])), c0); } \
            { __m512i wu=UNPACK_EXPR(wp1+g*32); __m512 sv=_mm512_set1_ps(_cvtsh_ss(ap1[g])); \
              a10=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z,wu,xv0)),sv,a10); \
              a11=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z,wu,xv1)),sv,a11); \
              a12=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z,wu,xv2)),sv,a12); \
              a13=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z,wu,xv3)),sv,a13); \
              c1=_mm_fmadd_ps(xg, _mm_set1_ps(_cvtsh_ss(ap1[g])), c1); } \
            { __m512i wu=UNPACK_EXPR(wp2+g*32); __m512 sv=_mm512_set1_ps(_cvtsh_ss(ap2[g])); \
              a20=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z,wu,xv0)),sv,a20); \
              a21=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z,wu,xv1)),sv,a21); \
              a22=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z,wu,xv2)),sv,a22); \
              a23=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z,wu,xv3)),sv,a23); \
              c2=_mm_fmadd_ps(xg, _mm_set1_ps(_cvtsh_ss(ap2[g])), c2); } \
            { __m512i wu=UNPACK_EXPR(wp3+g*32); __m512 sv=_mm512_set1_ps(_cvtsh_ss(ap3[g])); \
              a30=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z,wu,xv0)),sv,a30); \
              a31=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z,wu,xv1)),sv,a31); \
              a32=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z,wu,xv2)),sv,a32); \
              a33=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z,wu,xv3)),sv,a33); \
              c3=_mm_fmadd_ps(xg, _mm_set1_ps(_cvtsh_ss(ap3[g])), c3); } \
        } \
        float b0[4],b1[4],b2[4],b3[4]; _mm_storeu_ps(b0,c0); _mm_storeu_ps(b1,c1); _mm_storeu_ps(b2,c2); _mm_storeu_ps(b3,c3); \
        Y[r]=sat_i32(_mm512_reduce_add_ps(a00)-b0[0]); Y[R+r]=sat_i32(_mm512_reduce_add_ps(a01)-b0[1]); \
        Y[2*R+r]=sat_i32(_mm512_reduce_add_ps(a02)-b0[2]); Y[3*R+r]=sat_i32(_mm512_reduce_add_ps(a03)-b0[3]); \
        Y[r+1]=sat_i32(_mm512_reduce_add_ps(a10)-b1[0]); Y[R+r+1]=sat_i32(_mm512_reduce_add_ps(a11)-b1[1]); \
        Y[2*R+r+1]=sat_i32(_mm512_reduce_add_ps(a12)-b1[2]); Y[3*R+r+1]=sat_i32(_mm512_reduce_add_ps(a13)-b1[3]); \
        Y[r+2]=sat_i32(_mm512_reduce_add_ps(a20)-b2[0]); Y[R+r+2]=sat_i32(_mm512_reduce_add_ps(a21)-b2[1]); \
        Y[2*R+r+2]=sat_i32(_mm512_reduce_add_ps(a22)-b2[2]); Y[3*R+r+2]=sat_i32(_mm512_reduce_add_ps(a23)-b2[3]); \
        Y[r+3]=sat_i32(_mm512_reduce_add_ps(a30)-b3[0]); Y[R+r+3]=sat_i32(_mm512_reduce_add_ps(a31)-b3[1]); \
        Y[2*R+r+3]=sat_i32(_mm512_reduce_add_ps(a32)-b3[2]); Y[3*R+r+3]=sat_i32(_mm512_reduce_add_ps(a33)-b3[3]); \
    } \
}

DEF_MM4_4X4(mm4_4x4_U2T, UP2, )
DEF_MM4_4X4(mm4_4x4_U2VT, UP2V, )
DEF_MM4_4X4(mm4_4x4_GFNI, UPG, const __m512i gf_hi = _mm512_set1_epi64(GF_HI_MAT);)
DEF_MM4_4X4(mm4_4x4_GFNI2, UPG2, const __m512i gf_lo = _mm512_set1_epi64(GF_LO_MAT); const __m512i gf_hi = _mm512_set1_epi64(GF_HI_MAT);)

// B=8 2x8 with U2 / U2V / GFNI / GFNI2 + transposed __m256 xsumT!
#define DEF_MM8_2X8(NAME, UNPACK_EXPR, EXTRAS, PF_OFF) \
static void NAME(const uint8_t *w, const int8_t *X, const uint16_t *sc, int32_t *Y, int R, int K, const float *xsumT, int r0, int r1) { \
    const int nb64 = K >> 6; const size_t rb = (size_t)nb64 * 32; \
    const __m512i lut = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)JY_TAB_U8)); \
    const __m512i m0f = _mm512_set1_epi8(0x0F), z = _mm512_setzero_si512(); (void)m0f; EXTRAS \
    const int8_t *xp0=X, *xp1=X+K, *xp2=X+2*K, *xp3=X+3*K, *xp4=X+4*K, *xp5=X+5*K, *xp6=X+6*K, *xp7=X+7*K; \
    for (int r = r0; r < r1; r += 2) { \
        const uint8_t *wp0 = w + (size_t)r * rb, *wp1 = wp0 + rb; \
        const uint16_t *ap0 = sc + (size_t)r * nb64, *ap1 = ap0 + nb64; \
        __m512 a00=_mm512_setzero_ps(),a01=a00,a02=a00,a03=a00,a04=a00,a05=a00,a06=a00,a07=a00; \
        __m512 a10=a00,a11=a00,a12=a00,a13=a00,a14=a00,a15=a00,a16=a00,a17=a00; \
        __m256 c0 = _mm256_setzero_ps(), c1 = _mm256_setzero_ps(); \
        for (int g = 0; g < nb64; g++) { \
            if (PF_OFF) { _mm_prefetch((const char*)(wp0+g*32+PF_OFF),_MM_HINT_T0); _mm_prefetch((const char*)(wp1+g*32+PF_OFF),_MM_HINT_T0); } \
            __m512i wu0 = UNPACK_EXPR(wp0 + g * 32), wu1 = UNPACK_EXPR(wp1 + g * 32); \
            __m512 sv0 = _mm512_set1_ps(_cvtsh_ss(ap0[g])), sv1 = _mm512_set1_ps(_cvtsh_ss(ap1[g])); \
            __m256 xg = _mm256_loadu_ps(xsumT + g * 8); \
            c0 = _mm256_fmadd_ps(xg, _mm256_set1_ps(_cvtsh_ss(ap0[g])), c0); \
            c1 = _mm256_fmadd_ps(xg, _mm256_set1_ps(_cvtsh_ss(ap1[g])), c1); \
            __m512i xv; \
            xv=_mm512_loadu_si512((const __m512i*)(xp0+g*64)); a00=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z,wu0,xv)),sv0,a00); a10=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z,wu1,xv)),sv1,a10); \
            xv=_mm512_loadu_si512((const __m512i*)(xp1+g*64)); a01=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z,wu0,xv)),sv0,a01); a11=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z,wu1,xv)),sv1,a11); \
            xv=_mm512_loadu_si512((const __m512i*)(xp2+g*64)); a02=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z,wu0,xv)),sv0,a02); a12=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z,wu1,xv)),sv1,a12); \
            xv=_mm512_loadu_si512((const __m512i*)(xp3+g*64)); a03=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z,wu0,xv)),sv0,a03); a13=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z,wu1,xv)),sv1,a13); \
            xv=_mm512_loadu_si512((const __m512i*)(xp4+g*64)); a04=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z,wu0,xv)),sv0,a04); a14=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z,wu1,xv)),sv1,a14); \
            xv=_mm512_loadu_si512((const __m512i*)(xp5+g*64)); a05=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z,wu0,xv)),sv0,a05); a15=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z,wu1,xv)),sv1,a15); \
            xv=_mm512_loadu_si512((const __m512i*)(xp6+g*64)); a06=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z,wu0,xv)),sv0,a06); a16=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z,wu1,xv)),sv1,a16); \
            xv=_mm512_loadu_si512((const __m512i*)(xp7+g*64)); a07=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z,wu0,xv)),sv0,a07); a17=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z,wu1,xv)),sv1,a17); \
        } \
        float b0[8], b1[8]; _mm256_storeu_ps(b0, c0); _mm256_storeu_ps(b1, c1); \
        Y[0*(size_t)R+r]=sat_i32(_mm512_reduce_add_ps(a00)-b0[0]); Y[0*(size_t)R+r+1]=sat_i32(_mm512_reduce_add_ps(a10)-b1[0]); \
        Y[1*(size_t)R+r]=sat_i32(_mm512_reduce_add_ps(a01)-b0[1]); Y[1*(size_t)R+r+1]=sat_i32(_mm512_reduce_add_ps(a11)-b1[1]); \
        Y[2*(size_t)R+r]=sat_i32(_mm512_reduce_add_ps(a02)-b0[2]); Y[2*(size_t)R+r+1]=sat_i32(_mm512_reduce_add_ps(a12)-b1[2]); \
        Y[3*(size_t)R+r]=sat_i32(_mm512_reduce_add_ps(a03)-b0[3]); Y[3*(size_t)R+r+1]=sat_i32(_mm512_reduce_add_ps(a13)-b1[3]); \
        Y[4*(size_t)R+r]=sat_i32(_mm512_reduce_add_ps(a04)-b0[4]); Y[4*(size_t)R+r+1]=sat_i32(_mm512_reduce_add_ps(a14)-b1[4]); \
        Y[5*(size_t)R+r]=sat_i32(_mm512_reduce_add_ps(a05)-b0[5]); Y[5*(size_t)R+r+1]=sat_i32(_mm512_reduce_add_ps(a15)-b1[5]); \
        Y[6*(size_t)R+r]=sat_i32(_mm512_reduce_add_ps(a06)-b0[6]); Y[6*(size_t)R+r+1]=sat_i32(_mm512_reduce_add_ps(a16)-b1[6]); \
        Y[7*(size_t)R+r]=sat_i32(_mm512_reduce_add_ps(a07)-b0[7]); Y[7*(size_t)R+r+1]=sat_i32(_mm512_reduce_add_ps(a17)-b1[7]); \
    } \
}

DEF_MM8_2X8(mm8_2x8_U2,    UP2,  , 256)
DEF_MM8_2X8(mm8_2x8_U2_p0, UP2,  , 0)
DEF_MM8_2X8(mm8_2x8_U2_p5, UP2,  , 512)
DEF_MM8_2X8(mm8_2x8_U2V,   UP2V, , 256)
DEF_MM8_2X8(mm8_2x8_GFNI,  UPG,  const __m512i gf_hi = _mm512_set1_epi64(GF_HI_MAT);, 256)
DEF_MM8_2X8(mm8_2x8_GFNI2, UPG2, const __m512i gf_lo = _mm512_set1_epi64(GF_LO_MAT); const __m512i gf_hi = _mm512_set1_epi64(GF_HI_MAT);, 256)

// Test keeping X interleaved in 2x4x64? Also test PERSISTENT 2-thread worker!
// Test fp32_mv_avx512 2-thread vs 1-thread too so any 2-thread claim is apples-to-apples!
static void mm8_2x8_U2_b2(const uint8_t *w, const int8_t *X, const uint16_t *sc, int32_t *Y, int R, int K, const float *xsumT, int r0, int r1) {
    // Same as mm8_2x8_U2, but batch `g` in K-tiles of 16 (16*64=1024B x per tok = 8KB hot in L1d)
    const int nb64 = K >> 6; const size_t rb = (size_t)nb64 * 32;
    const __m512i lut = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)JY_TAB_U8));
    const __m512i m0f = _mm512_set1_epi8(0x0F), z = _mm512_setzero_si512();
    const int8_t *xp0=X, *xp1=X+K, *xp2=X+2*K, *xp3=X+3*K, *xp4=X+4*K, *xp5=X+5*K, *xp6=X+6*K, *xp7=X+7*K;
    for (int r = r0; r < r1; r += 2) {
        const uint8_t *wp0 = w + (size_t)r * rb, *wp1 = wp0 + rb;
        const uint16_t *ap0 = sc + (size_t)r * nb64, *ap1 = ap0 + nb64;
        __m512 a00=_mm512_setzero_ps(),a01=a00,a02=a00,a03=a00,a04=a00,a05=a00,a06=a00,a07=a00;
        __m512 a10=a00,a11=a00,a12=a00,a13=a00,a14=a00,a15=a00,a16=a00,a17=a00;
        __m256 c0 = _mm256_setzero_ps(), c1 = _mm256_setzero_ps();
        // Split loop: unroll 2 in g to overlap unpack(g+1) with dpbusd(g)
        int g = 0;
        for (; g + 1 < nb64; g += 2) {
            _mm_prefetch((const char*)(wp0+g*32+256),_MM_HINT_T0); _mm_prefetch((const char*)(wp1+g*32+256),_MM_HINT_T0);
            for (int u = 0; u < 2; u++) {
                int gg = g + u;
                __m512i wu0 = UP2(wp0 + gg * 32), wu1 = UP2(wp1 + gg * 32);
                __m512 sv0 = _mm512_set1_ps(_cvtsh_ss(ap0[gg])), sv1 = _mm512_set1_ps(_cvtsh_ss(ap1[gg]));
                __m256 xg = _mm256_loadu_ps(xsumT + gg * 8);
                c0 = _mm256_fmadd_ps(xg, _mm256_set1_ps(_cvtsh_ss(ap0[gg])), c0);
                c1 = _mm256_fmadd_ps(xg, _mm256_set1_ps(_cvtsh_ss(ap1[gg])), c1);
                __m512i xv;
                xv=_mm512_loadu_si512((const __m512i*)(xp0+gg*64)); a00=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z,wu0,xv)),sv0,a00); a10=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z,wu1,xv)),sv1,a10);
                xv=_mm512_loadu_si512((const __m512i*)(xp1+gg*64)); a01=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z,wu0,xv)),sv0,a01); a11=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z,wu1,xv)),sv1,a11);
                xv=_mm512_loadu_si512((const __m512i*)(xp2+gg*64)); a02=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z,wu0,xv)),sv0,a02); a12=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z,wu1,xv)),sv1,a12);
                xv=_mm512_loadu_si512((const __m512i*)(xp3+gg*64)); a03=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z,wu0,xv)),sv0,a03); a13=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z,wu1,xv)),sv1,a13);
                xv=_mm512_loadu_si512((const __m512i*)(xp4+gg*64)); a04=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z,wu0,xv)),sv0,a04); a14=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z,wu1,xv)),sv1,a14);
                xv=_mm512_loadu_si512((const __m512i*)(xp5+gg*64)); a05=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z,wu0,xv)),sv0,a05); a15=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z,wu1,xv)),sv1,a15);
                xv=_mm512_loadu_si512((const __m512i*)(xp6+gg*64)); a06=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z,wu0,xv)),sv0,a06); a16=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z,wu1,xv)),sv1,a16);
                xv=_mm512_loadu_si512((const __m512i*)(xp7+gg*64)); a07=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z,wu0,xv)),sv0,a07); a17=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z,wu1,xv)),sv1,a17);
            }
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

// Persistent 2-thread spin pool for realistic per-call latency measurement!
typedef struct {
    volatile int gen; volatile int done;
    int mode; // 1=mv, 4=mm4, 8=mm8
    const uint8_t *w; const int8_t *X; const uint16_t *sc; int32_t *Y; const float *xsumT; int R, K;
} pool_t;
static pool_t g_pool;
static pthread_t g_th;
static volatile int g_stop = 0;
static void *pool_worker(void *unused) {
    (void)unused;
    int seen = 0;
    while (!g_stop) {
        while (g_pool.gen == seen && !g_stop) _mm_pause();
        if (g_stop) break;
        seen = g_pool.gen;
        if (g_pool.mode == 1) mv_4r_U2(g_pool.w, g_pool.X, g_pool.sc, g_pool.Y, g_pool.R, g_pool.K, g_pool.xsumT, g_pool.R/2, g_pool.R);
        else if (g_pool.mode == 4) mm4_4x4_U2T(g_pool.w, g_pool.X, g_pool.sc, g_pool.Y, g_pool.R, g_pool.K, g_pool.xsumT, g_pool.R/2, g_pool.R);
        else mm8_2x8_U2(g_pool.w, g_pool.X, g_pool.sc, g_pool.Y, g_pool.R, g_pool.K, g_pool.xsumT, g_pool.R/2, g_pool.R);
        __atomic_store_n(&g_pool.done, 1, __ATOMIC_RELEASE);
    }
    return NULL;
}
static inline void pool_run(int mode, const uint8_t *w, const int8_t *X, const uint16_t *sc, int32_t *Y, const float *xsumT, int R, int K) {
    g_pool.mode = mode; g_pool.w = w; g_pool.X = X; g_pool.sc = sc; g_pool.Y = Y; g_pool.xsumT = xsumT; g_pool.R = R; g_pool.K = K;
    __atomic_store_n(&g_pool.done, 0, __ATOMIC_RELAXED);
    __atomic_add_fetch(&g_pool.gen, 1, __ATOMIC_RELEASE);
    if (mode == 1) mv_4r_U2(w, X, sc, Y, R, K, xsumT, 0, R/2);
    else if (mode == 4) mm4_4x4_U2T(w, X, sc, Y, R, K, xsumT, 0, R/2);
    else mm8_2x8_U2(w, X, sc, Y, R, K, xsumT, 0, R/2);
    while (!__atomic_load_n(&g_pool.done, __ATOMIC_ACQUIRE)) _mm_pause();
}

int main(void) {
    const int L = 4, R = 2048, K = 4096;
    const size_t w_l = (size_t)R * (K / 2), s_l = (size_t)R * (K / 64);
    uint8_t *W = aligned_alloc(64, L * w_l);
    uint16_t *S = aligned_alloc(64, L * s_l * 2);
    int8_t *X = aligned_alloc(64, 8 * (size_t)K);
    float *xs1 = aligned_alloc(64, (K / 64) * 4);
    float *xs4 = aligned_alloc(64, 4 * (K / 64) * 4);
    float *xs8 = aligned_alloc(64, 8 * (K / 64) * 4);
    int32_t *Y = aligned_alloc(64, 8 * (size_t)R * 4);
    int32_t *Yref = aligned_alloc(64, 8 * (size_t)R * 4);
    for (size_t i = 0; i < L * w_l; i++) W[i] = (uint8_t)(((i*7+3)%15) | (((i*11+5)%15) << 4));
    float sf[4] = {0.0625f, 0.125f, -0.09375f, 0.15625f};
    uint16_t sv[4]; for (int i = 0; i < 4; i++) sv[i] = _cvtss_sh(sf[i], 0);
    for (size_t i = 0; i < L * s_l; i++) S[i] = sv[i & 3];
    for (int i = 0; i < 8 * K; i++) X[i] = (int8_t)(((i*17+3)%127) - 63);

    ref_s64(W, X, S, Yref, 64, 512, 8);
    precomp_xsum64_T(X, xs1, 512, 1, 1);
    precomp_xsum64_T(X, xs4, 512, 4, 4);
    precomp_xsum64_T(X, xs8, 512, 8, 8);
    #define CHK1(fn) do { fn(W,X,S,Y,64,512,xs1,0,64); for(int i=0;i<64;i++) if(Y[i]!=Yref[i]){printf("FAIL %s i=%d %d!=%d\n",#fn,i,Y[i],Yref[i]);return 1;} } while(0)
    #define CHK4(fn) do { fn(W,X,S,Y,64,512,xs4,0,64); for(int i=0;i<4*64;i++) if(Y[i]!=Yref[i]){printf("FAIL %s i=%d %d!=%d\n",#fn,i,Y[i],Yref[i]);return 1;} } while(0)
    #define CHK8(fn) do { fn(W,X,S,Y,64,512,xs8,0,64); for(int i=0;i<8*64;i++) if(Y[i]!=Yref[i]){printf("FAIL %s i=%d %d!=%d\n",#fn,i,Y[i],Yref[i]);return 1;} } while(0)
    CHK1(mv_4r_U2); CHK1(mv_4r_GFNI); CHK1(mv_4r_GFNI2);
    CHK4(mm4_4x4_U2T); CHK4(mm4_4x4_U2VT); CHK4(mm4_4x4_GFNI); CHK4(mm4_4x4_GFNI2);
    CHK8(mm8_2x8_U2); CHK8(mm8_2x8_U2V); CHK8(mm8_2x8_GFNI); CHK8(mm8_2x8_GFNI2); CHK8(mm8_2x8_U2_b2);
    printf("ALL V2 PARITY OK (including GFNI + GFNI2 + VBMI + xsumT!)\n");

    precomp_xsum64_T(X, xs1, K, 1, 1);
    precomp_xsum64_T(X, xs4, K, 4, 4);
    precomp_xsum64_T(X, xs8, K, 8, 8);
    pthread_create(&g_th, NULL, pool_worker, NULL);
    const int NRUN = 15; double ts[15];
    #define B(lbl, Bsz, ...) do { \
        for (int _w=0;_w<3;_w++) { __VA_ARGS__; } \
        for (int _i=0;_i<NRUN;_i++) { double _t=now_ms(); __VA_ARGS__; ts[_i]=now_ms()-_t; } \
        qsort(ts, NRUN, sizeof(double), cmp_d); \
        printf("%-22s B=%d: %6.3f ms [%5.3f,%5.3f]  %5.3f/tok  (%5.2f GB/s)\n", lbl, Bsz, ts[NRUN/2], ts[0], ts[NRUN-1], ts[NRUN/2]/(Bsz), (L*w_l/1e9)/(ts[NRUN/2]/1e3)); \
    } while(0)

    B("mv_4r_U2",       1, for(int l=0;l<L;l++) mv_4r_U2(W+l*w_l,X,S+l*s_l,Y,R,K,xs1,0,R));
    B("mv_4r_GFNI",     1, for(int l=0;l<L;l++) mv_4r_GFNI(W+l*w_l,X,S+l*s_l,Y,R,K,xs1,0,R));
    B("mv_4r_GFNI2",    1, for(int l=0;l<L;l++) mv_4r_GFNI2(W+l*w_l,X,S+l*s_l,Y,R,K,xs1,0,R));
    B("mv_4r_U2_2thr",  1, for(int l=0;l<L;l++) pool_run(1,W+l*w_l,X,S+l*s_l,Y,xs1,R,K));
    B("mm4_4x4_U2T",    4, for(int l=0;l<L;l++) mm4_4x4_U2T(W+l*w_l,X,S+l*s_l,Y,R,K,xs4,0,R));
    B("mm4_4x4_U2VT",   4, for(int l=0;l<L;l++) mm4_4x4_U2VT(W+l*w_l,X,S+l*s_l,Y,R,K,xs4,0,R));
    B("mm4_4x4_GFNI",   4, for(int l=0;l<L;l++) mm4_4x4_GFNI(W+l*w_l,X,S+l*s_l,Y,R,K,xs4,0,R));
    B("mm4_4x4_GFNI2",  4, for(int l=0;l<L;l++) mm4_4x4_GFNI2(W+l*w_l,X,S+l*s_l,Y,R,K,xs4,0,R));
    B("mm4_4x4_2thr",   4, for(int l=0;l<L;l++) pool_run(4,W+l*w_l,X,S+l*s_l,Y,xs4,R,K));
    B("mm8_2x8_U2",     8, for(int l=0;l<L;l++) mm8_2x8_U2(W+l*w_l,X,S+l*s_l,Y,R,K,xs8,0,R));
    B("mm8_2x8_U2_p0",  8, for(int l=0;l<L;l++) mm8_2x8_U2_p0(W+l*w_l,X,S+l*s_l,Y,R,K,xs8,0,R));
    B("mm8_2x8_U2_p5",  8, for(int l=0;l<L;l++) mm8_2x8_U2_p5(W+l*w_l,X,S+l*s_l,Y,R,K,xs8,0,R));
    B("mm8_2x8_U2V",    8, for(int l=0;l<L;l++) mm8_2x8_U2V(W+l*w_l,X,S+l*s_l,Y,R,K,xs8,0,R));
    B("mm8_2x8_GFNI",   8, for(int l=0;l<L;l++) mm8_2x8_GFNI(W+l*w_l,X,S+l*s_l,Y,R,K,xs8,0,R));
    B("mm8_2x8_GFNI2",  8, for(int l=0;l<L;l++) mm8_2x8_GFNI2(W+l*w_l,X,S+l*s_l,Y,R,K,xs8,0,R));
    B("mm8_2x8_U2_b2",  8, for(int l=0;l<L;l++) mm8_2x8_U2_b2(W+l*w_l,X,S+l*s_l,Y,R,K,xs8,0,R));
    B("mm8_2x8_2thr",   8, for(int l=0;l<L;l++) pool_run(8,W+l*w_l,X,S+l*s_l,Y,xs8,R,K));

    g_stop = 1; __atomic_add_fetch(&g_pool.gen, 1, __ATOMIC_RELEASE); pthread_join(g_th, NULL);
    free(W); free(S); free(X); free(xs1); free(xs4); free(xs8); free(Y); free(Yref);
    return 0;
}
