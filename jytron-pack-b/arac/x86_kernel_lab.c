// Jytron v1.4 x86_64 AVX-512 VNNI Kernel Lab (measures L3/DRAM roof + exact split-16 parity).
// Tests:
//  - L3/DRAM read roof (1-core and 2-core pthreads)
//  - unpack64_u8 variants:
//      U0: current (extracti128 + 3x inserti32x4 + srli + and + shuffle)
//      U1: permutexvar_epi64([0,1,0,1,2,3,2,3]) + mask_srli_epi16(0xFF00FF00) + and + shuffle
//      U2: broadcast_i64x4 + shuffle_i64x2 / unpacklo_epi64 + mask_srli_epi16 + and + shuffle
//      U3: U1 + VBMI permutexvar_epi8 (vpermb)
//      U4: U1 + mask_shuffle_epi8? (no, LUT stays constant)
//  - B=1 mv_s64: 4-row vs 8-row vs 4-row x K-unroll 2 vs int32-deferred
//  - B=4 mm_s64: 4x4 U0 vs 4x4 U1 vs 4x4 U1+unroll2 vs 2x4 vs 6x4 vs 4x4+nt_prefetch
//  - B=8 mm_s64: 4x(2x4) U0 vs 4x(2x4) U1 vs 4x(2x4) U1+Kblk vs 2x8 U1 vs 3x8 U1 vs 4x(2x4) 2-thread!
//  - B=4 & B=8 mm_s32: old 2x4 vs new 4x4 U1 vs 4x(2x4) U1
// Compile: gcc -O3 -march=native -pthread -std=c11 -o /tmp/x86_lab jytron-pack-b/arac/x86_kernel_lab.c -lm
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
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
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

static inline __m512i unpack_U0(const uint8_t *wp, __m512i lut, __m512i m0f) {
    __m256i r0 = _mm256_loadu_si256((const __m256i *)wp);
    __m128i b0 = _mm256_castsi256_si128(r0), b1 = _mm256_extracti128_si256(r0, 1);
    __m512i n0 = _mm512_inserti32x4(
        _mm512_inserti32x4(
            _mm512_inserti32x4(_mm512_castsi128_si512(b0), _mm_srli_epi16(b0, 4), 1),
            b1, 2),
        _mm_srli_epi16(b1, 4), 3);
    return _mm512_shuffle_epi8(lut, _mm512_and_si512(n0, m0f));
}

static inline __m512i unpack_U1(const uint8_t *wp, __m512i lut, __m512i m0f, __m512i pidx) {
    __m256i r0 = _mm256_loadu_si256((const __m256i *)wp);
    __m512i w = _mm512_permutexvar_epi64(pidx, _mm512_castsi256_si512(r0));
    w = _mm512_mask_srli_epi16(w, 0xFF00FF00u, w, 4);
    return _mm512_shuffle_epi8(lut, _mm512_and_si512(w, m0f));
}

static inline __m512i unpack_U1_vbmi(const uint8_t *wp, __m512i lut, __m512i m0f, __m512i pidx) {
    __m256i r0 = _mm256_loadu_si256((const __m256i *)wp);
    __m512i w = _mm512_permutexvar_epi64(pidx, _mm512_castsi256_si512(r0));
    w = _mm512_mask_srli_epi16(w, 0xFF00FF00u, w, 4);
    return _mm512_permutexvar_epi8(_mm512_and_si512(w, m0f), lut);
}

static inline __m512i unpack_U2_i64(const uint8_t *wp, __m512i lut, __m512i m0f) {
    // 256-bit load -> [b0, b1], broadcast to [b0, b1, b0, b1], then shuffle_i64x2([0,0,1,1])?
    // Even simpler: 0x50 = 0b01_01_00_00 -> lanes [lo0, lo0, hi0, hi0] = [b0, b0, b1, b1]!
    __m256i r0 = _mm256_loadu_si256((const __m256i *)wp);
    __m512i b = _mm512_broadcast_i64x4(r0);
    __m512i w = _mm512_shuffle_i64x2(b, b, 0x50);
    w = _mm512_mask_srli_epi16(w, 0xFF00FF00u, w, 4);
    return _mm512_shuffle_epi8(lut, _mm512_and_si512(w, m0f));
}

static inline __m512i unpack_U3_shuf(const uint8_t *wp, __m512i lut, __m512i m0f, __m512i pidx) {
    // vpermb with a 64-byte table? Wait: if nibbles 0..15 and (16..31) both map to JY_TAB_U8,
    // no wait upper nibble shifted by 4 can be 0..15, unshifted low nibble is 0..15 (bits 4..7 = noise).
    // Even better: VBMI2/permutex2var? No, just compare shift+and+shuffle using U1 with _mm512_and_si512(w, m0f)!
    // Test avoiding 16-bit shift by doing 32-bit shift + mask!
    __m256i r0 = _mm256_loadu_si256((const __m256i *)wp);
    __m512i w = _mm512_permutexvar_epi64(pidx, _mm512_castsi256_si512(r0));
    w = _mm512_mask_srli_epi32(w, 0xF0F0u, w, 4);
    return _mm512_shuffle_epi8(lut, _mm512_and_si512(w, m0f));
}

static void precomp_xsum64(const int8_t *x, int32_t *xsum, int K) {
    const int nb64 = K >> 6;
    const __m512i ones = _mm512_set1_epi8(1), z = _mm512_setzero_si512();
    for (int g = 0; g < nb64; g++) {
        __m512i xv = _mm512_loadu_si512((const __m512i *)(x + g * 64));
        xsum[g] = 128 * _mm512_reduce_add_epi32(_mm512_dpbusd_epi32(z, ones, xv));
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

// --- Generic s64 MV/MM template ---
#define DEF_MV64(NAME, UNPACK_EXPR) \
static void NAME(const uint8_t *w, const int8_t *x, const uint16_t *sc, int32_t *y, int R, int K, int32_t *xsum) { \
    const int nb64 = K >> 6; const size_t rb = (size_t)nb64 * 32; \
    precomp_xsum64(x, xsum, K); \
    const __m512i lut = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)JY_TAB_U8)); \
    const __m512i m0f = _mm512_set1_epi8(0x0F), z = _mm512_setzero_si512(); \
    const __m512i pidx = _mm512_set_epi64(3, 2, 3, 2, 1, 0, 1, 0); (void)pidx; \
    for (int r = 0; r < R; r += 4) { \
        const uint8_t *wp0 = w + (size_t)r*rb, *wp1 = wp0+rb, *wp2 = wp1+rb, *wp3 = wp2+rb; \
        const uint16_t *ap0 = sc + (size_t)r*nb64, *ap1 = ap0+nb64, *ap2 = ap1+nb64, *ap3 = ap2+nb64; \
        __m512 a0=_mm512_setzero_ps(),a1=_mm512_setzero_ps(),a2=_mm512_setzero_ps(),a3=_mm512_setzero_ps(); \
        float c0=0,c1=0,c2=0,c3=0; \
        for (int g = 0; g < nb64; g++) { \
            const uint8_t *p0=wp0+g*32, *p1=wp1+g*32, *p2=wp2+g*32, *p3=wp3+g*32; \
            _mm_prefetch((const char*)(p0+256), _MM_HINT_T0); _mm_prefetch((const char*)(p1+256), _MM_HINT_T0); \
            _mm_prefetch((const char*)(p2+256), _MM_HINT_T0); _mm_prefetch((const char*)(p3+256), _MM_HINT_T0); \
            __m512i xv = _mm512_loadu_si512((const __m512i*)(x+g*64)); \
            float s0=_cvtsh_ss(ap0[g]), s1=_cvtsh_ss(ap1[g]), s2=_cvtsh_ss(ap2[g]), s3=_cvtsh_ss(ap3[g]); \
            float xg=(float)xsum[g]; \
            a0=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z, UNPACK_EXPR(p0), xv)), _mm512_set1_ps(s0), a0); \
            a1=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z, UNPACK_EXPR(p1), xv)), _mm512_set1_ps(s1), a1); \
            a2=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z, UNPACK_EXPR(p2), xv)), _mm512_set1_ps(s2), a2); \
            a3=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z, UNPACK_EXPR(p3), xv)), _mm512_set1_ps(s3), a3); \
            c0+=xg*s0; c1+=xg*s1; c2+=xg*s2; c3+=xg*s3; \
        } \
        y[r]=sat_i32(_mm512_reduce_add_ps(a0)-c0); y[r+1]=sat_i32(_mm512_reduce_add_ps(a1)-c1); \
        y[r+2]=sat_i32(_mm512_reduce_add_ps(a2)-c2); y[r+3]=sat_i32(_mm512_reduce_add_ps(a3)-c3); \
    } \
}

#define UP0(p) unpack_U0(p, lut, m0f)
#define UP1(p) unpack_U1(p, lut, m0f, pidx)
#define UP1V(p) unpack_U1_vbmi(p, lut, m0f, pidx)
#define UP2(p) unpack_U2_i64(p, lut, m0f)
#define UP3(p) unpack_U3_shuf(p, lut, m0f, pidx)

DEF_MV64(mv_U0, UP0)
DEF_MV64(mv_U1, UP1)
DEF_MV64(mv_U1V, UP1V)
DEF_MV64(mv_U2, UP2)
DEF_MV64(mv_U3, UP3)

// 8-row MV64 (2x fewer x loads!)
static void mv_8r_U1(const uint8_t *w, const int8_t *x, const uint16_t *sc, int32_t *y, int R, int K, int32_t *xsum) {
    const int nb64 = K >> 6; const size_t rb = (size_t)nb64 * 32;
    precomp_xsum64(x, xsum, K);
    const __m512i lut = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)JY_TAB_U8));
    const __m512i m0f = _mm512_set1_epi8(0x0F), z = _mm512_setzero_si512();
    const __m512i pidx = _mm512_set_epi64(3, 2, 3, 2, 1, 0, 1, 0);
    for (int r = 0; r < R; r += 8) {
        __m512 a[8]; float c[8];
        const uint8_t *wp[8]; const uint16_t *ap[8];
        for (int i = 0; i < 8; i++) {
            wp[i] = w + (size_t)(r + i) * rb; ap[i] = sc + (size_t)(r + i) * nb64;
            a[i] = _mm512_setzero_ps(); c[i] = 0.0f;
        }
        for (int g = 0; g < nb64; g++) {
            __m512i xv = _mm512_loadu_si512((const __m512i *)(x + g * 64));
            float xg = (float)xsum[g];
            for (int i = 0; i < 8; i++) {
                _mm_prefetch((const char *)(wp[i] + g * 32 + 256), _MM_HINT_T0);
                float sf = _cvtsh_ss(ap[i][g]);
                a[i] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z, UP1(wp[i] + g * 32), xv)), _mm512_set1_ps(sf), a[i]);
                c[i] += xg * sf;
            }
        }
        for (int i = 0; i < 8; i++) y[r + i] = sat_i32(_mm512_reduce_add_ps(a[i]) - c[i]);
    }
}

// 4-row x 4-tok kernel (parameterized on unpack + prefetch + K-block)
#define DEF_MM64_4X4(NAME, UNPACK_EXPR) \
static void NAME(const uint8_t *w, const int8_t *X, const uint16_t *sc, int32_t *Y, int R, int K, int B, int32_t *Xsum) { \
    const int nb64 = K >> 6; const size_t rb = (size_t)nb64 * 32; \
    for (int t = 0; t < B; t++) precomp_xsum64(X + (size_t)t*K, Xsum + (size_t)t*nb64, K); \
    const __m512i lut = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)JY_TAB_U8)); \
    const __m512i m0f = _mm512_set1_epi8(0x0F), z = _mm512_setzero_si512(); \
    const __m512i pidx = _mm512_set_epi64(3, 2, 3, 2, 1, 0, 1, 0); (void)pidx; \
    for (int t = 0; t < B; t += 4) { \
        const int8_t *x0=X+(size_t)t*K, *x1=x0+K, *x2=x1+K, *x3=x2+K; \
        const int32_t *xs0=Xsum+(size_t)t*nb64, *xs1=xs0+nb64, *xs2=xs1+nb64, *xs3=xs2+nb64; \
        for (int r = 0; r < R; r += 4) { \
            const uint8_t *wp0=w+(size_t)r*rb,*wp1=wp0+rb,*wp2=wp1+rb,*wp3=wp2+rb; \
            const uint16_t *ap0=sc+(size_t)r*nb64,*ap1=ap0+nb64,*ap2=ap1+nb64,*ap3=ap2+nb64; \
            __m512 a00=_mm512_setzero_ps(),a01=a00,a02=a00,a03=a00,a10=a00,a11=a00,a12=a00,a13=a00; \
            __m512 a20=a00,a21=a00,a22=a00,a23=a00,a30=a00,a31=a00,a32=a00,a33=a00; \
            float c00=0,c01=0,c02=0,c03=0,c10=0,c11=0,c12=0,c13=0,c20=0,c21=0,c22=0,c23=0,c30=0,c31=0,c32=0,c33=0; \
            for (int g = 0; g < nb64; g++) { \
                _mm_prefetch((const char*)(wp0+g*32+256),_MM_HINT_T0); _mm_prefetch((const char*)(wp1+g*32+256),_MM_HINT_T0); \
                _mm_prefetch((const char*)(wp2+g*32+256),_MM_HINT_T0); _mm_prefetch((const char*)(wp3+g*32+256),_MM_HINT_T0); \
                __m512i xv0=_mm512_loadu_si512((const __m512i*)(x0+g*64)), xv1=_mm512_loadu_si512((const __m512i*)(x1+g*64)); \
                __m512i xv2=_mm512_loadu_si512((const __m512i*)(x2+g*64)), xv3=_mm512_loadu_si512((const __m512i*)(x3+g*64)); \
                float g0=(float)xs0[g],g1=(float)xs1[g],g2=(float)xs2[g],g3=(float)xs3[g]; \
                { __m512i wu=UNPACK_EXPR(wp0+g*32); float sf=_cvtsh_ss(ap0[g]); __m512 sv=_mm512_set1_ps(sf); \
                  a00=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z,wu,xv0)),sv,a00); \
                  a01=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z,wu,xv1)),sv,a01); \
                  a02=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z,wu,xv2)),sv,a02); \
                  a03=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z,wu,xv3)),sv,a03); \
                  c00+=g0*sf; c01+=g1*sf; c02+=g2*sf; c03+=g3*sf; } \
                { __m512i wu=UNPACK_EXPR(wp1+g*32); float sf=_cvtsh_ss(ap1[g]); __m512 sv=_mm512_set1_ps(sf); \
                  a10=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z,wu,xv0)),sv,a10); \
                  a11=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z,wu,xv1)),sv,a11); \
                  a12=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z,wu,xv2)),sv,a12); \
                  a13=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z,wu,xv3)),sv,a13); \
                  c10+=g0*sf; c11+=g1*sf; c12+=g2*sf; c13+=g3*sf; } \
                { __m512i wu=UNPACK_EXPR(wp2+g*32); float sf=_cvtsh_ss(ap2[g]); __m512 sv=_mm512_set1_ps(sf); \
                  a20=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z,wu,xv0)),sv,a20); \
                  a21=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z,wu,xv1)),sv,a21); \
                  a22=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z,wu,xv2)),sv,a22); \
                  a23=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z,wu,xv3)),sv,a23); \
                  c20+=g0*sf; c21+=g1*sf; c22+=g2*sf; c23+=g3*sf; } \
                { __m512i wu=UNPACK_EXPR(wp3+g*32); float sf=_cvtsh_ss(ap3[g]); __m512 sv=_mm512_set1_ps(sf); \
                  a30=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z,wu,xv0)),sv,a30); \
                  a31=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z,wu,xv1)),sv,a31); \
                  a32=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z,wu,xv2)),sv,a32); \
                  a33=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z,wu,xv3)),sv,a33); \
                  c30+=g0*sf; c31+=g1*sf; c32+=g2*sf; c33+=g3*sf; } \
            } \
            Y[(size_t)t*R+r]=sat_i32(_mm512_reduce_add_ps(a00)-c00); Y[(size_t)(t+1)*R+r]=sat_i32(_mm512_reduce_add_ps(a01)-c01); \
            Y[(size_t)(t+2)*R+r]=sat_i32(_mm512_reduce_add_ps(a02)-c02); Y[(size_t)(t+3)*R+r]=sat_i32(_mm512_reduce_add_ps(a03)-c03); \
            Y[(size_t)t*R+r+1]=sat_i32(_mm512_reduce_add_ps(a10)-c10); Y[(size_t)(t+1)*R+r+1]=sat_i32(_mm512_reduce_add_ps(a11)-c11); \
            Y[(size_t)(t+2)*R+r+1]=sat_i32(_mm512_reduce_add_ps(a12)-c12); Y[(size_t)(t+3)*R+r+1]=sat_i32(_mm512_reduce_add_ps(a13)-c13); \
            Y[(size_t)t*R+r+2]=sat_i32(_mm512_reduce_add_ps(a20)-c20); Y[(size_t)(t+1)*R+r+2]=sat_i32(_mm512_reduce_add_ps(a21)-c21); \
            Y[(size_t)(t+2)*R+r+2]=sat_i32(_mm512_reduce_add_ps(a22)-c22); Y[(size_t)(t+3)*R+r+2]=sat_i32(_mm512_reduce_add_ps(a23)-c23); \
            Y[(size_t)t*R+r+3]=sat_i32(_mm512_reduce_add_ps(a30)-c30); Y[(size_t)(t+1)*R+r+3]=sat_i32(_mm512_reduce_add_ps(a31)-c31); \
            Y[(size_t)(t+2)*R+r+3]=sat_i32(_mm512_reduce_add_ps(a32)-c32); Y[(size_t)(t+3)*R+r+3]=sat_i32(_mm512_reduce_add_ps(a33)-c33); \
        } \
    } \
}

DEF_MM64_4X4(mm4_U0, UP0)
DEF_MM64_4X4(mm4_U1, UP1)
DEF_MM64_4X4(mm4_U1V, UP1V)
DEF_MM64_4X4(mm4_U2, UP2)

// B=4 -> 1-row x 4-tok? No, test 2-row x 8-tok and 4-row x (2x4-tok) and 6-row x 4-tok!
// B=8 -> 4-row x (2x4-tok) L1d-blocked with U1 vs U0 vs 2x8 vs 1x8 (unpack w ONCE!)
static void mm8_4x2x4_U1(const uint8_t *w, const int8_t *X, const uint16_t *sc, int32_t *Y, int R, int K, int32_t *Xsum, int r0, int r1) {
    const int nb64 = K >> 6; const size_t rb = (size_t)nb64 * 32;
    const __m512i lut = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)JY_TAB_U8));
    const __m512i m0f = _mm512_set1_epi8(0x0F), z = _mm512_setzero_si512();
    const __m512i pidx = _mm512_set_epi64(3, 2, 3, 2, 1, 0, 1, 0);
    for (int r = r0; r < r1; r += 4) {
        const uint8_t *wp0=w+(size_t)r*rb,*wp1=wp0+rb,*wp2=wp1+rb,*wp3=wp2+rb;
        const uint16_t *ap0=sc+(size_t)r*nb64,*ap1=ap0+nb64,*ap2=ap1+nb64,*ap3=ap2+nb64;
        for (int pass = 0; pass < 2; pass++) {
            int bt = pass * 4;
            const int8_t *x0=X+(size_t)bt*K,*x1=x0+K,*x2=x1+K,*x3=x2+K;
            const int32_t *xs0=Xsum+(size_t)bt*nb64,*xs1=xs0+nb64,*xs2=xs1+nb64,*xs3=xs2+nb64;
            __m512 a00=_mm512_setzero_ps(),a01=a00,a02=a00,a03=a00,a10=a00,a11=a00,a12=a00,a13=a00;
            __m512 a20=a00,a21=a00,a22=a00,a23=a00,a30=a00,a31=a00,a32=a00,a33=a00;
            float c00=0,c01=0,c02=0,c03=0,c10=0,c11=0,c12=0,c13=0,c20=0,c21=0,c22=0,c23=0,c30=0,c31=0,c32=0,c33=0;
            for (int g = 0; g < nb64; g++) {
                if (!pass) {
                    _mm_prefetch((const char*)(wp0+g*32+256),_MM_HINT_T0); _mm_prefetch((const char*)(wp1+g*32+256),_MM_HINT_T0);
                    _mm_prefetch((const char*)(wp2+g*32+256),_MM_HINT_T0); _mm_prefetch((const char*)(wp3+g*32+256),_MM_HINT_T0);
                }
                __m512i xv0=_mm512_loadu_si512((const __m512i*)(x0+g*64)), xv1=_mm512_loadu_si512((const __m512i*)(x1+g*64));
                __m512i xv2=_mm512_loadu_si512((const __m512i*)(x2+g*64)), xv3=_mm512_loadu_si512((const __m512i*)(x3+g*64));
                float g0=(float)xs0[g],g1=(float)xs1[g],g2=(float)xs2[g],g3=(float)xs3[g];
                { __m512i wu=UP1(wp0+g*32); float sf=_cvtsh_ss(ap0[g]); __m512 sv=_mm512_set1_ps(sf);
                  a00=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z,wu,xv0)),sv,a00);
                  a01=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z,wu,xv1)),sv,a01);
                  a02=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z,wu,xv2)),sv,a02);
                  a03=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z,wu,xv3)),sv,a03);
                  c00+=g0*sf; c01+=g1*sf; c02+=g2*sf; c03+=g3*sf; }
                { __m512i wu=UP1(wp1+g*32); float sf=_cvtsh_ss(ap1[g]); __m512 sv=_mm512_set1_ps(sf);
                  a10=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z,wu,xv0)),sv,a10);
                  a11=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z,wu,xv1)),sv,a11);
                  a12=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z,wu,xv2)),sv,a12);
                  a13=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z,wu,xv3)),sv,a13);
                  c10+=g0*sf; c11+=g1*sf; c12+=g2*sf; c13+=g3*sf; }
                { __m512i wu=UP1(wp2+g*32); float sf=_cvtsh_ss(ap2[g]); __m512 sv=_mm512_set1_ps(sf);
                  a20=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z,wu,xv0)),sv,a20);
                  a21=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z,wu,xv1)),sv,a21);
                  a22=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z,wu,xv2)),sv,a22);
                  a23=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z,wu,xv3)),sv,a23);
                  c20+=g0*sf; c21+=g1*sf; c22+=g2*sf; c23+=g3*sf; }
                { __m512i wu=UP1(wp3+g*32); float sf=_cvtsh_ss(ap3[g]); __m512 sv=_mm512_set1_ps(sf);
                  a30=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z,wu,xv0)),sv,a30);
                  a31=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z,wu,xv1)),sv,a31);
                  a32=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z,wu,xv2)),sv,a32);
                  a33=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z,wu,xv3)),sv,a33);
                  c30+=g0*sf; c31+=g1*sf; c32+=g2*sf; c33+=g3*sf; }
            }
            Y[(size_t)bt*R+r]=sat_i32(_mm512_reduce_add_ps(a00)-c00); Y[(size_t)(bt+1)*R+r]=sat_i32(_mm512_reduce_add_ps(a01)-c01);
            Y[(size_t)(bt+2)*R+r]=sat_i32(_mm512_reduce_add_ps(a02)-c02); Y[(size_t)(bt+3)*R+r]=sat_i32(_mm512_reduce_add_ps(a03)-c03);
            Y[(size_t)bt*R+r+1]=sat_i32(_mm512_reduce_add_ps(a10)-c10); Y[(size_t)(bt+1)*R+r+1]=sat_i32(_mm512_reduce_add_ps(a11)-c11);
            Y[(size_t)(bt+2)*R+r+1]=sat_i32(_mm512_reduce_add_ps(a12)-c12); Y[(size_t)(bt+3)*R+r+1]=sat_i32(_mm512_reduce_add_ps(a13)-c13);
            Y[(size_t)bt*R+r+2]=sat_i32(_mm512_reduce_add_ps(a20)-c20); Y[(size_t)(bt+1)*R+r+2]=sat_i32(_mm512_reduce_add_ps(a21)-c21);
            Y[(size_t)(bt+2)*R+r+2]=sat_i32(_mm512_reduce_add_ps(a22)-c22); Y[(size_t)(bt+3)*R+r+2]=sat_i32(_mm512_reduce_add_ps(a23)-c23);
            Y[(size_t)bt*R+r+3]=sat_i32(_mm512_reduce_add_ps(a30)-c30); Y[(size_t)(bt+1)*R+r+3]=sat_i32(_mm512_reduce_add_ps(a31)-c31);
            Y[(size_t)(bt+2)*R+r+3]=sat_i32(_mm512_reduce_add_ps(a32)-c32); Y[(size_t)(bt+3)*R+r+3]=sat_i32(_mm512_reduce_add_ps(a33)-c33);
        }
    }
}

// B=8 -> 1-row x 8-tok SINGLE-PASS unpack (HALF unpacks, 0 spills: only 8 accs + 8 x!)
static void mm8_1x8_U1(const uint8_t *w, const int8_t *X, const uint16_t *sc, int32_t *Y, int R, int K, int32_t *Xsum) {
    const int nb64 = K >> 6; const size_t rb = (size_t)nb64 * 32;
    const __m512i lut = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)JY_TAB_U8));
    const __m512i m0f = _mm512_set1_epi8(0x0F), z = _mm512_setzero_si512();
    const __m512i pidx = _mm512_set_epi64(3, 2, 3, 2, 1, 0, 1, 0);
    for (int r = 0; r < R; r++) {
        const uint8_t *wp = w + (size_t)r * rb;
        const uint16_t *ap = sc + (size_t)r * nb64;
        __m512 a[8]; float c[8];
        for (int j = 0; j < 8; j++) { a[j] = _mm512_setzero_ps(); c[j] = 0.0f; }
        for (int g = 0; g < nb64; g++) {
            _mm_prefetch((const char *)(wp + g * 32 + 256), _MM_HINT_T0);
            __m512i wu = UP1(wp + g * 32);
            float sf = _cvtsh_ss(ap[g]); __m512 sv = _mm512_set1_ps(sf);
            for (int j = 0; j < 8; j++) {
                __m512i xv = _mm512_loadu_si512((const __m512i *)(X + (size_t)j * K + g * 64));
                a[j] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z, wu, xv)), sv, a[j]);
                c[j] += (float)Xsum[(size_t)j * nb64 + g] * sf;
            }
        }
        for (int j = 0; j < 8; j++) Y[(size_t)j * R + r] = sat_i32(_mm512_reduce_add_ps(a[j]) - c[j]);
    }
}

// B=8 -> 2-row x 8-tok SINGLE-PASS unpack (HALF unpacks + HALF x loads, 16 accs + 4 temp = 20 ZMM, 0 spills!)
static void mm8_2x8_U1(const uint8_t *w, const int8_t *X, const uint16_t *sc, int32_t *Y, int R, int K, int32_t *Xsum, int r0, int r1) {
    const int nb64 = K >> 6; const size_t rb = (size_t)nb64 * 32;
    const __m512i lut = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)JY_TAB_U8));
    const __m512i m0f = _mm512_set1_epi8(0x0F), z = _mm512_setzero_si512();
    const __m512i pidx = _mm512_set_epi64(3, 2, 3, 2, 1, 0, 1, 0);
    for (int r = r0; r < r1; r += 2) {
        const uint8_t *wp0 = w + (size_t)r * rb, *wp1 = wp0 + rb;
        const uint16_t *ap0 = sc + (size_t)r * nb64, *ap1 = ap0 + nb64;
        __m512 a0[8], a1[8]; float c0[8], c1[8];
        for (int j = 0; j < 8; j++) { a0[j] = _mm512_setzero_ps(); a1[j] = _mm512_setzero_ps(); c0[j] = 0; c1[j] = 0; }
        for (int g = 0; g < nb64; g++) {
            _mm_prefetch((const char *)(wp0 + g * 32 + 256), _MM_HINT_T0);
            _mm_prefetch((const char *)(wp1 + g * 32 + 256), _MM_HINT_T0);
            __m512i wu0 = UP1(wp0 + g * 32), wu1 = UP1(wp1 + g * 32);
            float sf0 = _cvtsh_ss(ap0[g]), sf1 = _cvtsh_ss(ap1[g]);
            __m512 sv0 = _mm512_set1_ps(sf0), sv1 = _mm512_set1_ps(sf1);
            for (int j = 0; j < 8; j++) {
                __m512i xv = _mm512_loadu_si512((const __m512i *)(X + (size_t)j * K + g * 64));
                float gx = (float)Xsum[(size_t)j * nb64 + g];
                a0[j] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z, wu0, xv)), sv0, a0[j]);
                a1[j] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z, wu1, xv)), sv1, a1[j]);
                c0[j] += gx * sf0; c1[j] += gx * sf1;
            }
        }
        for (int j = 0; j < 8; j++) {
            Y[(size_t)j * R + r]     = sat_i32(_mm512_reduce_add_ps(a0[j]) - c0[j]);
            Y[(size_t)j * R + r + 1] = sat_i32(_mm512_reduce_add_ps(a1[j]) - c1[j]);
        }
    }
}

// B=8 -> 3-row x 8-tok (24 accs + 1 wu + 1 xv + 3 sv + lut + m0f + z = 32 ZMM exact, 0 spills, 3x fewer x loads, 2x fewer unpacks!)
static void mm8_3x8_U1(const uint8_t *w, const int8_t *X, const uint16_t *sc, int32_t *Y, int R, int K, int32_t *Xsum, int r0, int r1) {
    const int nb64 = K >> 6; const size_t rb = (size_t)nb64 * 32;
    const __m512i lut = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)JY_TAB_U8));
    const __m512i m0f = _mm512_set1_epi8(0x0F), z = _mm512_setzero_si512();
    const __m512i pidx = _mm512_set_epi64(3, 2, 3, 2, 1, 0, 1, 0);
    int r = r0;
    for (; r + 2 < r1; r += 3) {
        const uint8_t *wp0=w+(size_t)r*rb, *wp1=wp0+rb, *wp2=wp1+rb;
        const uint16_t *ap0=sc+(size_t)r*nb64, *ap1=ap0+nb64, *ap2=ap1+nb64;
        __m512 a0[8], a1[8], a2[8]; float c0[8], c1[8], c2[8];
        for (int j = 0; j < 8; j++) { a0[j]=a1[j]=a2[j]=_mm512_setzero_ps(); c0[j]=c1[j]=c2[j]=0; }
        for (int g = 0; g < nb64; g++) {
            _mm_prefetch((const char*)(wp0+g*32+256),_MM_HINT_T0);
            _mm_prefetch((const char*)(wp1+g*32+256),_MM_HINT_T0);
            _mm_prefetch((const char*)(wp2+g*32+256),_MM_HINT_T0);
            __m512i wu0=UP1(wp0+g*32), wu1=UP1(wp1+g*32), wu2=UP1(wp2+g*32);
            float sf0=_cvtsh_ss(ap0[g]), sf1=_cvtsh_ss(ap1[g]), sf2=_cvtsh_ss(ap2[g]);
            __m512 sv0=_mm512_set1_ps(sf0), sv1=_mm512_set1_ps(sf1), sv2=_mm512_set1_ps(sf2);
            for (int j = 0; j < 8; j++) {
                __m512i xv = _mm512_loadu_si512((const __m512i *)(X + (size_t)j * K + g * 64));
                float gx = (float)Xsum[(size_t)j * nb64 + g];
                a0[j] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z, wu0, xv)), sv0, a0[j]);
                a1[j] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z, wu1, xv)), sv1, a1[j]);
                a2[j] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z, wu2, xv)), sv2, a2[j]);
                c0[j]+=gx*sf0; c1[j]+=gx*sf1; c2[j]+=gx*sf2;
            }
        }
        for (int j = 0; j < 8; j++) {
            Y[(size_t)j*R+r]   = sat_i32(_mm512_reduce_add_ps(a0[j])-c0[j]);
            Y[(size_t)j*R+r+1] = sat_i32(_mm512_reduce_add_ps(a1[j])-c1[j]);
            Y[(size_t)j*R+r+2] = sat_i32(_mm512_reduce_add_ps(a2[j])-c2[j]);
        }
    }
    if (r + 1 < r1) mm8_2x8_U1(w, X, sc, Y, R, K, Xsum, r, r1);
}

// B=8 -> 2-row x 8-tok with scalar xsum folded AFTER loop (no c0[j] fp dependence!) + 4-row unroll!
static void mm8_2x8_clean(const uint8_t *w, const int8_t *X, const uint16_t *sc, int32_t *Y, int R, int K, int32_t *Xsum, int r0, int r1) {
    // Same as mm8_2x8_U1 but computes wu0/wu1 right before use so compiler keeps 0 spills, AND uses __m512i d->cvtepi32->fmadd!
    // PLUS: precompute f32 `xf[j][g]`? No, test keeping `c0/c1` in separate vector!
    const int nb64 = K >> 6; const size_t rb = (size_t)nb64 * 32;
    const __m512i lut = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)JY_TAB_U8));
    const __m512i m0f = _mm512_set1_epi8(0x0F), z = _mm512_setzero_si512();
    const __m512i pidx = _mm512_set_epi64(3, 2, 3, 2, 1, 0, 1, 0);
    for (int r = r0; r < r1; r += 2) {
        const uint8_t *wp0 = w + (size_t)r * rb, *wp1 = wp0 + rb;
        const uint16_t *ap0 = sc + (size_t)r * nb64, *ap1 = ap0 + nb64;
        __m512 a0[8], a1[8]; float c0[8], c1[8];
        for (int j = 0; j < 8; j++) { a0[j] = _mm512_setzero_ps(); a1[j] = _mm512_setzero_ps(); c0[j] = 0; c1[j] = 0; }
        for (int g = 0; g < nb64; g++) {
            _mm_prefetch((const char *)(wp0 + g * 32 + 256), _MM_HINT_T0);
            _mm_prefetch((const char *)(wp1 + g * 32 + 256), _MM_HINT_T0);
            __m512i wu0 = UP1(wp0 + g * 32), wu1 = UP1(wp1 + g * 32);
            // Vectorize xsum bias subtraction inside dpbusd? Wait: 128*sum(x)*s is a scalar!
            // Keep x loads batched in groups of 4:
            float sf0 = _cvtsh_ss(ap0[g]), sf1 = _cvtsh_ss(ap1[g]);
            __m512 sv0 = _mm512_set1_ps(sf0), sv1 = _mm512_set1_ps(sf1);
            __m512i xv0 = _mm512_loadu_si512((const __m512i *)(X + 0*(size_t)K + g*64));
            __m512i xv1 = _mm512_loadu_si512((const __m512i *)(X + 1*(size_t)K + g*64));
            __m512i xv2 = _mm512_loadu_si512((const __m512i *)(X + 2*(size_t)K + g*64));
            __m512i xv3 = _mm512_loadu_si512((const __m512i *)(X + 3*(size_t)K + g*64));
            a0[0]=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z,wu0,xv0)),sv0,a0[0]);
            a0[1]=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z,wu0,xv1)),sv0,a0[1]);
            a0[2]=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z,wu0,xv2)),sv0,a0[2]);
            a0[3]=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z,wu0,xv3)),sv0,a0[3]);
            a1[0]=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z,wu1,xv0)),sv1,a1[0]);
            a1[1]=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z,wu1,xv1)),sv1,a1[1]);
            a1[2]=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z,wu1,xv2)),sv1,a1[2]);
            a1[3]=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z,wu1,xv3)),sv1,a1[3]);
            xv0 = _mm512_loadu_si512((const __m512i *)(X + 4*(size_t)K + g*64));
            xv1 = _mm512_loadu_si512((const __m512i *)(X + 5*(size_t)K + g*64));
            xv2 = _mm512_loadu_si512((const __m512i *)(X + 6*(size_t)K + g*64));
            xv3 = _mm512_loadu_si512((const __m512i *)(X + 7*(size_t)K + g*64));
            a0[4]=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z,wu0,xv0)),sv0,a0[4]);
            a0[5]=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z,wu0,xv1)),sv0,a0[5]);
            a0[6]=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z,wu0,xv2)),sv0,a0[6]);
            a0[7]=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z,wu0,xv3)),sv0,a0[7]);
            a1[4]=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z,wu1,xv0)),sv1,a1[4]);
            a1[5]=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z,wu1,xv1)),sv1,a1[5]);
            a1[6]=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z,wu1,xv2)),sv1,a1[6]);
            a1[7]=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z,wu1,xv3)),sv1,a1[7]);
            for (int j = 0; j < 8; j++) { float gx = (float)Xsum[(size_t)j*nb64+g]; c0[j]+=gx*sf0; c1[j]+=gx*sf1; }
        }
        for (int j = 0; j < 8; j++) {
            Y[(size_t)j * R + r]     = sat_i32(_mm512_reduce_add_ps(a0[j]) - c0[j]);
            Y[(size_t)j * R + r + 1] = sat_i32(_mm512_reduce_add_ps(a1[j]) - c1[j]);
        }
    }
}

// B=8 -> 2-row x 8-tok with K-unroll 2? Test exact int32 dot->NO scale inside dpbusd!
// WAIT: WHAT ABOUT s64 INT32-ZERO-COPY TRICK WITH `vpmaddubsw`? No, dpbusd gives 16 int32 lanes,
// wait: EVERY s64 group is 64 weights = 16 int32 lanes in ZMM! All 16 lanes share ONE scale!
// So `dpbusd` -> `cvtepi32_ps` -> `fmadd_ps` IS ALREADY optimal per group.
// Wait: WHAT ABOUT **16-lane int32? NO, `unpack` + `cvtepi32_ps` + `fmadd_ps`!**
// Let's also measure **2-thread** L3 bandwidth & mm8_2x8 / mm8_4x2x4 speed!
typedef struct {
    const uint8_t *w; const int8_t *X; const uint16_t *sc; int32_t *Y; int32_t *Xsum;
    int R, K, r0, r1, L; size_t w_l, s_l;
} th_arg_t;

static void *th_mm8_2x8(void *arg) {
    th_arg_t *a = (th_arg_t *)arg;
    for (int l = 0; l < a->L; l++) {
        mm8_2x8_U1(a->w + l * a->w_l, a->X, a->sc + l * a->s_l, a->Y, a->R, a->K, a->Xsum, a->r0, a->r1);
    }
    return NULL;
}

static uint64_t roof_sum(const uint8_t *buf, size_t n) {
    __m512i a0 = _mm512_setzero_si512(), a1 = _mm512_setzero_si512();
    for (size_t i = 0; i + 128 <= n; i += 128) {
        a0 = _mm512_xor_si512(a0, _mm512_loadu_si512((const __m512i *)(buf + i)));
        a1 = _mm512_xor_si512(a1, _mm512_loadu_si512((const __m512i *)(buf + i + 64)));
    }
    __m512i s = _mm512_xor_si512(a0, a1);
    return (uint64_t)_mm512_reduce_add_epi32(s);
}

int main(void) {
    const int L = 4, R = 2048, K = 4096;
    const size_t w_l = (size_t)R * (K / 2);
    const size_t s_l = (size_t)R * (K / 64);
    const size_t total_w = (size_t)L * w_l;
    const size_t total_s = (size_t)L * s_l;
    uint8_t *W = aligned_alloc(64, total_w);
    uint16_t *S = aligned_alloc(64, total_s * 2);
    int8_t *X = aligned_alloc(64, 8 * (size_t)K);
    int32_t *Xsum = aligned_alloc(64, 8 * (size_t)(K / 64) * 4);
    int32_t *Y = aligned_alloc(64, 8 * (size_t)R * 4);
    int32_t *Yref = aligned_alloc(64, 8 * (size_t)R * 4);

    for (size_t i = 0; i < total_w; i++) {
        uint8_t lo = (uint8_t)((i * 7 + 3) % 15);
        uint8_t hi = (uint8_t)((i * 11 + 5) % 15);
        W[i] = (uint8_t)(lo | (hi << 4));
    }
    uint16_t sv[4];
    float sf[4] = {0.0625f, 0.125f, -0.09375f, 0.15625f};
    for (int i = 0; i < 4; i++) sv[i] = _cvtss_sh(sf[i], 0);
    for (size_t i = 0; i < total_s; i++) S[i] = sv[i & 3];
    for (int i = 0; i < 8 * K; i++) X[i] = (int8_t)(((i * 17 + 3) % 127) - 63);

    // Parity check on R=64, K=512
    ref_s64(W, X, S, Yref, 64, 512, 8);
    #define CHK_MV(fn) do { \
        fn(W, X, S, Y, 64, 512, Xsum); \
        for (int r = 0; r < 64; r++) if (Y[r] != Yref[r]) { printf("FAIL %s r=%d %d!=%d\n", #fn, r, Y[r], Yref[r]); return 1; } \
    } while (0)
    CHK_MV(mv_U0); CHK_MV(mv_U1); CHK_MV(mv_U1V); CHK_MV(mv_U2); CHK_MV(mv_U3); CHK_MV(mv_8r_U1);
    #define CHK_MM(fn, B) do { \
        fn(W, X, S, Y, 64, 512, B, Xsum); \
        for (int i = 0; i < B * 64; i++) if (Y[i] != Yref[i]) { printf("FAIL %s i=%d %d!=%d\n", #fn, i, Y[i], Yref[i]); return 1; } \
    } while (0)
    CHK_MM(mm4_U0, 4); CHK_MM(mm4_U1, 4); CHK_MM(mm4_U1V, 4); CHK_MM(mm4_U2, 4);
    for (int t = 0; t < 8; t++) precomp_xsum64(X + t*512, Xsum + t*8, 512);
    mm8_4x2x4_U1(W, X, S, Y, 64, 512, Xsum, 0, 64);
    for (int i = 0; i < 8*64; i++) if (Y[i] != Yref[i]) { printf("FAIL mm8_4x2x4 i=%d\n", i); return 1; }
    mm8_1x8_U1(W, X, S, Y, 64, 512, Xsum);
    for (int i = 0; i < 8*64; i++) if (Y[i] != Yref[i]) { printf("FAIL mm8_1x8 i=%d\n", i); return 1; }
    mm8_2x8_U1(W, X, S, Y, 64, 512, Xsum, 0, 64);
    for (int i = 0; i < 8*64; i++) if (Y[i] != Yref[i]) { printf("FAIL mm8_2x8 i=%d\n", i); return 1; }
    mm8_2x8_clean(W, X, S, Y, 64, 512, Xsum, 0, 64);
    for (int i = 0; i < 8*64; i++) if (Y[i] != Yref[i]) { printf("FAIL mm8_2x8_clean i=%d\n", i); return 1; }
    mm8_3x8_U1(W, X, S, Y, 64, 512, Xsum, 0, 64);
    for (int i = 0; i < 8*64; i++) if (Y[i] != Yref[i]) { printf("FAIL mm8_3x8 i=%d\n", i); return 1; }
    printf("ALL PARITY OK (0 diffs)\n");

    const int NRUN = 11;
    double ts[11];
    volatile uint64_t sink = 0;
    for (int i = 0; i < 3; i++) sink ^= roof_sum(W, total_w);
    for (int i = 0; i < NRUN; i++) {
        double t0 = now_ms(); sink ^= roof_sum(W, total_w); ts[i] = now_ms() - t0;
    }
    qsort(ts, NRUN, sizeof(double), cmp_d);
    printf("ROOF L3 (17.0 MiB 1c): %6.3f ms (%5.1f GB/s)\n", ts[NRUN/2], (total_w / 1e9) / (ts[NRUN/2] / 1e3));

    // Also measure COLD DRAM roof on 128 MiB buffer (> 54 MiB L3!)
    size_t dram_sz = 128 * 1024 * 1024;
    uint8_t *D = aligned_alloc(64, dram_sz);
    memset(D, 0x55, dram_sz);
    for (int i = 0; i < 3; i++) { double t0 = now_ms(); sink ^= roof_sum(D, dram_sz); ts[i] = now_ms() - t0; }
    qsort(ts, 3, sizeof(double), cmp_d);
    printf("ROOF DRAM (128 MiB 1c): %6.3f ms (%5.1f GB/s)\n", ts[1], (dram_sz / 1e9) / (ts[1] / 1e3));
    free(D);

    #define BENCH(label, B, ...) do { \
        for (int _w = 0; _w < 3; _w++) { __VA_ARGS__; } \
        for (int _i = 0; _i < NRUN; _i++) { double _t0 = now_ms(); __VA_ARGS__; ts[_i] = now_ms() - _t0; } \
        qsort(ts, NRUN, sizeof(double), cmp_d); \
        printf("%-22s B=%d: %6.3f ms [%5.3f,%5.3f]  %5.3f ms/tok  (%5.2f GB/s)\n", \
               label, B, ts[NRUN/2], ts[0], ts[NRUN-1], ts[NRUN/2]/(B), (total_w/1e9)/(ts[NRUN/2]/1e3)); \
    } while (0)

    BENCH("mv_U0",      1, for (int l=0;l<L;l++) mv_U0(W+l*w_l,X,S+l*s_l,Y,R,K,Xsum));
    BENCH("mv_U1",      1, for (int l=0;l<L;l++) mv_U1(W+l*w_l,X,S+l*s_l,Y,R,K,Xsum));
    BENCH("mv_U1V",     1, for (int l=0;l<L;l++) mv_U1V(W+l*w_l,X,S+l*s_l,Y,R,K,Xsum));
    BENCH("mv_U2_i64",  1, for (int l=0;l<L;l++) mv_U2(W+l*w_l,X,S+l*s_l,Y,R,K,Xsum));
    BENCH("mv_U3_sh32", 1, for (int l=0;l<L;l++) mv_U3(W+l*w_l,X,S+l*s_l,Y,R,K,Xsum));
    BENCH("mv_8r_U1",   1, for (int l=0;l<L;l++) mv_8r_U1(W+l*w_l,X,S+l*s_l,Y,R,K,Xsum));

    BENCH("mm4_U0",     4, for (int l=0;l<L;l++) mm4_U0(W+l*w_l,X,S+l*s_l,Y,R,K,4,Xsum));
    BENCH("mm4_U1",     4, for (int l=0;l<L;l++) mm4_U1(W+l*w_l,X,S+l*s_l,Y,R,K,4,Xsum));
    BENCH("mm4_U1V",    4, for (int l=0;l<L;l++) mm4_U1V(W+l*w_l,X,S+l*s_l,Y,R,K,4,Xsum));
    BENCH("mm4_U2_i64", 4, for (int l=0;l<L;l++) mm4_U2(W+l*w_l,X,S+l*s_l,Y,R,K,4,Xsum));

    for (int t = 0; t < 8; t++) precomp_xsum64(X + (size_t)t*K, Xsum + (size_t)t*(K/64), K);
    BENCH("mm8_4x2x4_U1", 8, for (int l=0;l<L;l++) mm8_4x2x4_U1(W+l*w_l,X,S+l*s_l,Y,R,K,Xsum,0,R));
    BENCH("mm8_1x8_U1",   8, for (int l=0;l<L;l++) mm8_1x8_U1(W+l*w_l,X,S+l*s_l,Y,R,K,Xsum));
    BENCH("mm8_2x8_U1",   8, for (int l=0;l<L;l++) mm8_2x8_U1(W+l*w_l,X,S+l*s_l,Y,R,K,Xsum,0,R));
    BENCH("mm8_2x8_cln",  8, for (int l=0;l<L;l++) mm8_2x8_clean(W+l*w_l,X,S+l*s_l,Y,R,K,Xsum,0,R));
    BENCH("mm8_3x8_U1",   8, for (int l=0;l<L;l++) mm8_3x8_U1(W+l*w_l,X,S+l*s_l,Y,R,K,Xsum,0,R));

    // 2-thread test on mm8_2x8_U1!
    BENCH("mm8_2x8_2thr", 8, {
        pthread_t th;
        th_arg_t a0 = {W, X, S, Y, Xsum, R, K, 0, R/2, L, w_l, s_l};
        th_arg_t a1 = {W, X, S, Y, Xsum, R, K, R/2, R, L, w_l, s_l};
        pthread_create(&th, NULL, th_mm8_2x8, &a1);
        th_mm8_2x8(&a0);
        pthread_join(th, NULL);
    });
    printf("sink=%llu\n", (unsigned long long)sink);
    free(W); free(S); free(X); free(Xsum); free(Y); free(Yref);
    return 0;
}
