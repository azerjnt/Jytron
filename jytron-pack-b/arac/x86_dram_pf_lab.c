// Quick cold-DRAM (136 MiB s64+half / 1 GiB FP32) prefetch & kernel sweep on Xeon Ice Lake
#define _POSIX_C_SOURCE 200809L
#include <immintrin.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_ms(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e3 + ts.tv_nsec * 1e-6;
}
static const uint8_t TAB_U8[16] = {
    0, 29, 51, 69, 86, 101, 114, 127, 140, 153, 168, 185, 203, 225, 254, 127
};
static inline __m512i dpbusd0_m(__m512i wu, const int8_t *p) {
    __m512i z; __asm__("vpxord %0, %0, %0" : "=v"(z));
    return _mm512_dpbusd_epi32(z, wu, _mm512_loadu_si512((const __m512i *)p));
}
static inline __m512i unpack64_exact(const uint8_t *p, __m512i lut, __m512i m0f) {
    __m128i r0 = _mm_loadu_si128((const __m128i *)p);
    __m128i r1 = _mm_loadu_si128((const __m128i *)(p + 16));
    __m256i lo256 = _mm256_inserti128_si256(_mm256_castsi128_si256(r0), _mm_srli_epi16(r0, 4), 1);
    __m256i hi256 = _mm256_inserti128_si256(_mm256_castsi128_si256(r1), _mm_srli_epi16(r1, 4), 1);
    __m512i packed = _mm512_inserti64x4(_mm512_castsi256_si512(lo256), hi256, 1);
    return _mm512_shuffle_epi8(lut, _mm512_and_si512(packed, m0f));
}

#define DEF_MV(NAME, PF_MODE, PF_DIST, ROWS) \
static void NAME(const uint8_t *w, const int8_t *x, const uint16_t *sc, float *out, int R, int K) { \
    const int nb64 = K >> 6; const size_t rb = (size_t)nb64 * 32; \
    const __m512i lut = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)TAB_U8)); \
    const __m512i m0f = _mm512_set1_epi8(0x0F); \
    for (int r = 0; r < R; r += ROWS) { \
        __m512 a[ROWS]; for (int i = 0; i < ROWS; i++) a[i] = _mm512_setzero_ps(); \
        for (int g = 0; g < nb64; g++) { \
            const int8_t *xp = x + g * 64; \
            for (int i = 0; i < ROWS; i++) { \
                const uint8_t *wp = w + (size_t)(r + i) * rb + g * 32; \
                if (PF_MODE == 1) _mm_prefetch((const char *)(wp + PF_DIST), _MM_HINT_T0); \
                else if (PF_MODE == 2) _mm_prefetch((const char *)(wp + PF_DIST), _MM_HINT_NTA); \
                else if (PF_MODE == 3) _mm_prefetch((const char *)(wp + PF_DIST), _MM_HINT_T1); \
                __m512i wu = unpack64_exact(wp, lut, m0f); \
                __m512 sv = _mm512_set1_ps(_cvtsh_ss(sc[(size_t)(r + i) * nb64 + g])); \
                a[i] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dpbusd0_m(wu, xp)), sv, a[i]); \
            } \
        } \
        for (int i = 0; i < ROWS; i++) out[r + i] = _mm512_reduce_add_ps(a[i]); \
    } \
}

DEF_MV(mv_4r_t0_256,  1, 256,  4)
DEF_MV(mv_4r_t0_512,  1, 512,  4)
DEF_MV(mv_4r_t0_1024, 1, 1024, 4)
DEF_MV(mv_4r_nta_256, 2, 256,  4)
DEF_MV(mv_4r_nta_512, 2, 512,  4)
DEF_MV(mv_4r_nta_1024,2, 1024, 4)
DEF_MV(mv_4r_nopf,    0, 0,    4)
DEF_MV(mv_8r_t0_512,  1, 512,  8)
DEF_MV(mv_8r_nta_512, 2, 512,  8)
DEF_MV(mv_2r_nta_512, 2, 512,  2)
DEF_MV(mv_4r_t1_512,  3, 512,  4)

static void bw_roof(const uint8_t *w, size_t nbytes, volatile uint64_t *sink) {
    __m512i acc = _mm512_setzero_si512();
    for (size_t i = 0; i < nbytes; i += 64)
        acc = _mm512_add_epi64(acc, _mm512_load_si512((const __m512i *)(w + i)));
    *sink = (uint64_t)_mm512_reduce_add_epi64(acc);
}

int main(void) {
    const int L = 32, R = 2048, K = 4096;
    const size_t wl = (size_t)R * K / 2, sl = (size_t)R * (K / 64);
    uint8_t *W; uint16_t *S; int8_t *X; float *Y;
    if (posix_memalign((void **)&W, 64, L * wl)) return 1;
    if (posix_memalign((void **)&S, 64, L * sl * 2)) return 1;
    if (posix_memalign((void **)&X, 64, K)) return 1;
    if (posix_memalign((void **)&Y, 64, R * 4)) return 1;
    memset(W, 0x35, L * wl); memset(S, 0x2C, L * sl * 2); memset(X, 17, K);
    volatile uint64_t sink = 0;
    double bytes = (double)L * (wl + sl * 2);
    // Roofline read
    bw_roof(W, L * wl, &sink);
    double ts[7];
    for (int it = 0; it < 7; it++) {
        double t0 = now_ms(); bw_roof(W, L * wl, &sink); ts[it] = now_ms() - t0;
    }
    for (int i = 0; i < 6; i++) for (int j = i + 1; j < 7; j++) if (ts[j] < ts[i]) { double t = ts[i]; ts[i] = ts[j]; ts[j] = t; }
    printf("1t STREAM ROOF (128 MiB): %.3f ms (%.2f GB/s)\n", ts[3], ((double)L * wl / 1e9) / (ts[3] / 1e3));

    struct { const char *n; void (*fn)(const uint8_t*,const int8_t*,const uint16_t*,float*,int,int); } cs[] = {
        {"mv_4r_nopf",     mv_4r_nopf},
        {"mv_4r_t0_256",   mv_4r_t0_256},
        {"mv_4r_t0_512",   mv_4r_t0_512},
        {"mv_4r_t0_1024",  mv_4r_t0_1024},
        {"mv_4r_t1_512",   mv_4r_t1_512},
        {"mv_4r_nta_256",  mv_4r_nta_256},
        {"mv_4r_nta_512",  mv_4r_nta_512},
        {"mv_4r_nta_1024", mv_4r_nta_1024},
        {"mv_2r_nta_512",  mv_2r_nta_512},
        {"mv_8r_t0_512",   mv_8r_t0_512},
        {"mv_8r_nta_512",  mv_8r_nta_512},
    };
    for (size_t c = 0; c < sizeof(cs) / sizeof(cs[0]); c++) {
        for (int l = 0; l < L; l++) cs[c].fn(W + l * wl, X, S + l * sl, Y, R, K);
        for (int it = 0; it < 7; it++) {
            double t0 = now_ms();
            for (int l = 0; l < L; l++) cs[c].fn(W + l * wl, X, S + l * sl, Y, R, K);
            ts[it] = now_ms() - t0;
        }
        for (int i = 0; i < 6; i++) for (int j = i + 1; j < 7; j++) if (ts[j] < ts[i]) { double t = ts[i]; ts[i] = ts[j]; ts[j] = t; }
        printf("  %-16s: %6.3f ms (%.2f GB/s)\n", cs[c].n, ts[3], (bytes / 1e9) / (ts[3] / 1e3));
    }
    return sink == 42;
}
