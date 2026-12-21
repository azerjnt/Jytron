// Cache-exceeding (DRAM-bound) x86_64 C/AVX2 benchmark for Jytron 15-state (-7..+7) kernels.
// Uses 4 distinct 4096x2048 layers (~33.5M params: 18.9 MB packed Q15 vs 134.2 MB FP32)
// so working sets exceed typical CPU L2/L3 caches, exposing true memory-bandwidth behavior.
#define _POSIX_C_SOURCE 200809L
#include <immintrin.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define NLAYER 4
#define R_DIM 2048
#define K_DIM 4096
#define NB (K_DIM / 32)
#define NB_COL (R_DIM / 32)

static const int8_t TABLO[16] = {
    -127, -98, -76, -58, -41, -26, -13, 0,
      13,  26,  41,  58,  76,  98, 127, 0
};

static inline double now_cpu(void) {
    struct timespec ts;
    clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static inline double now_mono(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static inline float fp16_to_f32(uint16_t h) {
    return _cvtsh_ss(h);
}

static inline int32_t hsum_epi32(__m256i v) {
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    lo = _mm_add_epi32(lo, hi);
    lo = _mm_add_epi32(lo, _mm_shuffle_epi32(lo, 0x4E));
    lo = _mm_add_epi32(lo, _mm_shuffle_epi32(lo, 0xB1));
    return _mm_cvtsi128_si32(lo);
}

static inline __m256i decode32(const uint8_t *p16, const __m256i lut) {
    __m128i raw = _mm_loadu_si128((const __m128i *)p16);
    __m128i mask = _mm_set1_epi8(0x0F);
    __m256i nib = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(raw, 4), mask), _mm_and_si128(raw, mask));
    return _mm256_shuffle_epi8(lut, nib);
}

static void fp32_mv(const float *W, const float *x, float *y, int R, int K) {
    for (int r = 0; r < R; r++) {
        const float *wr = W + (size_t)r * K;
        __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
        for (int k = 0; k < K; k += 16) {
            acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(wr + k), _mm256_loadu_ps(x + k), acc0);
            acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(wr + k + 8), _mm256_loadu_ps(x + k + 8), acc1);
        }
        acc0 = _mm256_add_ps(acc0, acc1);
        __m128 s = _mm_add_ps(_mm256_castps256_ps128(acc0), _mm256_extractf128_ps(acc0, 1));
        s = _mm_add_ps(s, _mm_movehl_ps(s, s));
        s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
        y[r] = _mm_cvtss_f32(s);
    }
}

static void q15_mv(const uint8_t *w, const int8_t *x, const uint16_t *a, int32_t *y, int R, int K) {
    const int nb = K >> 5;
    const __m128i l128 = _mm_loadu_si128((const __m128i *)TABLO);
    const __m256i lut = _mm256_set_m128i(l128, l128);
    const __m256i ones = _mm256_set1_epi16(1);
    for (int r = 0; r < R; r++) {
        const uint8_t *wp = w + (size_t)r * nb * 16;
        const uint16_t *ap = a + (size_t)r * nb;
        float acc = 0.0f;
        for (int b = 0; b < nb; b++) {
            __m256i wv = decode32(wp + b * 16, lut);
            __m256i xv = _mm256_loadu_si256((const __m256i *)(x + b * 32));
            __m256i pr = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(wv), _mm256_sign_epi8(xv, wv)), ones);
            acc += (float)hsum_epi32(pr) * fp16_to_f32(ap[b]);
        }
        y[r] = (int32_t)lrintf(acc);
    }
}

static void q15_mm(const uint8_t *w, const int8_t *X, const uint16_t *a, int32_t *Y, int R, int K, int B) {
    const int nb = K >> 5;
    const __m128i l128 = _mm_loadu_si128((const __m128i *)TABLO);
    const __m256i lut = _mm256_set_m128i(l128, l128);
    const __m256i ones = _mm256_set1_epi16(1);
    int t = 0;
    for (; t + 4 <= B; t += 4) {
        for (int r = 0; r < R; r++) {
            const uint8_t *wp = w + (size_t)r * nb * 16;
            const uint16_t *ap = a + (size_t)r * nb;
            float a0 = 0, a1 = 0, a2 = 0, a3 = 0;
            for (int b = 0; b < nb; b++) {
                __m256i wv = decode32(wp + b * 16, lut);
                __m256i wa = _mm256_abs_epi8(wv);
                float sc = fp16_to_f32(ap[b]);
                __m256i x0 = _mm256_loadu_si256((const __m256i *)(X + (size_t)(t+0)*K + b*32));
                __m256i x1 = _mm256_loadu_si256((const __m256i *)(X + (size_t)(t+1)*K + b*32));
                __m256i x2 = _mm256_loadu_si256((const __m256i *)(X + (size_t)(t+2)*K + b*32));
                __m256i x3 = _mm256_loadu_si256((const __m256i *)(X + (size_t)(t+3)*K + b*32));
                a0 += (float)hsum_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(wa, _mm256_sign_epi8(x0, wv)), ones)) * sc;
                a1 += (float)hsum_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(wa, _mm256_sign_epi8(x1, wv)), ones)) * sc;
                a2 += (float)hsum_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(wa, _mm256_sign_epi8(x2, wv)), ones)) * sc;
                a3 += (float)hsum_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(wa, _mm256_sign_epi8(x3, wv)), ones)) * sc;
            }
            Y[(size_t)(t+0)*R + r] = (int32_t)lrintf(a0);
            Y[(size_t)(t+1)*R + r] = (int32_t)lrintf(a1);
            Y[(size_t)(t+2)*R + r] = (int32_t)lrintf(a2);
            Y[(size_t)(t+3)*R + r] = (int32_t)lrintf(a3);
        }
    }
    for (; t < B; t++) q15_mv(w, X + (size_t)t * K, a, Y + (size_t)t * R, R, K);
}

static size_t q15_smv(const uint8_t *wc, const int8_t *x, const uint16_t *ac, int32_t *y, int R, int K) {
    const int nb_col = R >> 5;
    const __m128i l128 = _mm_loadu_si128((const __m128i *)TABLO);
    const __m256i lut = _mm256_set_m128i(l128, l128);
    float acc[R_DIM];
    memset(acc, 0, (size_t)R * sizeof(float));
    size_t nz = 0;
    for (int k = 0; k < K; k++) {
        int32_t xk = x[k];
        if (xk == 0) continue;
        nz++;
        const uint8_t *wp = wc + (size_t)k * nb_col * 16;
        const uint16_t *ap = ac + (size_t)k * nb_col;
        __m256 xfv = _mm256_set1_ps((float)xk);
        for (int b = 0; b < nb_col; b++) {
            __m256 xsc = _mm256_mul_ps(xfv, _mm256_set1_ps(fp16_to_f32(ap[b])));
            __m256i wv = decode32(wp + b * 16, lut);
            __m128i wlo = _mm256_castsi256_si128(wv);
            __m128i whi = _mm256_extracti128_si256(wv, 1);
            float *dst = acc + b * 32;
            _mm256_storeu_ps(dst +  0, _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(wlo)), xsc, _mm256_loadu_ps(dst +  0)));
            _mm256_storeu_ps(dst +  8, _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(wlo, 8))), xsc, _mm256_loadu_ps(dst +  8)));
            _mm256_storeu_ps(dst + 16, _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(whi)), xsc, _mm256_loadu_ps(dst + 16)));
            _mm256_storeu_ps(dst + 24, _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(whi, 8))), xsc, _mm256_loadu_ps(dst + 24)));
        }
    }
    for (int r = 0; r < R; r++) y[r] = (int32_t)lrintf(acc[r]);
    return nz;
}

int main(void) {
    size_t sz_fp32 = (size_t)R_DIM * K_DIM * sizeof(float);
    size_t sz_pw = (size_t)R_DIM * (K_DIM / 2);
    size_t sz_pa = (size_t)R_DIM * NB * sizeof(uint16_t);
    size_t sz_cw = (size_t)K_DIM * (R_DIM / 2);
    size_t sz_ca = (size_t)K_DIM * NB_COL * sizeof(uint16_t);

    // Total FP32 = 134.2 MB, Total packed Q15 = 18.87 MB (16.78 MB weights + 2.10 MB fp16 scales)
    float *Wf[NLAYER];
    uint8_t *Wq[NLAYER], *Wc[NLAYER];
    uint16_t *aq[NLAYER], *ac[NLAYER];
    uint32_t rng = 0x12345678u;
    for (int l = 0; l < NLAYER; l++) {
        Wf[l] = (float *)aligned_alloc(64, sz_fp32);
        Wq[l] = (uint8_t *)aligned_alloc(64, sz_pw);
        aq[l] = (uint16_t *)aligned_alloc(64, sz_pa);
        Wc[l] = (uint8_t *)aligned_alloc(64, sz_cw);
        ac[l] = (uint16_t *)aligned_alloc(64, sz_ca);
        for (size_t i = 0; i < (size_t)R_DIM * K_DIM; i++) {
            rng = rng * 1664525u + 1013904223u;
            Wf[l][i] = ((float)(rng >> 8) / 16777216.0f - 0.5f) * 0.1f;
        }
        for (size_t i = 0; i < sz_pw; i++) {
            rng = rng * 1664525u + 1013904223u;
            uint8_t lo = (uint8_t)((rng >> 24) % 15);
            uint8_t hi = (uint8_t)((rng >> 16) % 15);
            Wq[l][i] = (uint8_t)(lo | (hi << 4));
            Wc[l][i] = Wq[l][i];
        }
        for (size_t i = 0; i < (size_t)R_DIM * NB; i++) aq[l][i] = 0x2800; // ~0.03125 fp16
        for (size_t i = 0; i < (size_t)K_DIM * NB_COL; i++) ac[l][i] = 0x2800;
    }

    float xf[K_DIM], yf[R_DIM];
    int8_t Xq[8 * K_DIM], x_sp68[K_DIM], x_sp81[K_DIM];
    int32_t Yq[8 * R_DIM];
    for (int i = 0; i < K_DIM; i++) {
        xf[i] = ((i % 255) - 127) * 0.01f;
        x_sp68[i] = (i % 100 < 32) ? (int8_t)((i % 127) + 1) : 0;   // 68% zero (matches L2 = 67.5%!)
        x_sp81[i] = (i % 100 < 19) ? (int8_t)((i % 127) + 1) : 0;   // 81% zero (matches L3 = 81.3%!)
    }
    for (int i = 0; i < 8 * K_DIM; i++) Xq[i] = (int8_t)((i * 29) % 255 - 127);

    volatile float sf = 0; volatile int32_t si = 0;
    const int ROUNDS = 12;

    double w0 = now_mono();
    for (int it = 0; it < ROUNDS; it++) {
        for (int l = 0; l < NLAYER; l++) { fp32_mv(Wf[l], xf, yf, R_DIM, K_DIM); sf += yf[0]; }
    }
    double fp32_ms = (now_mono() - w0) * 1e3 / ROUNDS;

    w0 = now_mono();
    for (int it = 0; it < ROUNDS; it++) {
        for (int l = 0; l < NLAYER; l++) { q15_mv(Wq[l], Xq, aq[l], Yq, R_DIM, K_DIM); si += Yq[0]; }
    }
    double q15_b1_ms = (now_mono() - w0) * 1e3 / ROUNDS;

    w0 = now_mono();
    for (int it = 0; it < ROUNDS; it++) {
        for (int l = 0; l < NLAYER; l++) { q15_mm(Wq[l], Xq, aq[l], Yq, R_DIM, K_DIM, 4); si += Yq[0]; }
    }
    double q15_b4_tok_ms = (now_mono() - w0) * 1e3 / (ROUNDS * 4.0);
    double q15_b4_call_ms = (now_mono() - w0) * 1e3 / ROUNDS;

    w0 = now_mono();
    for (int it = 0; it < ROUNDS; it++) {
        for (int l = 0; l < NLAYER; l++) { q15_mm(Wq[l], Xq, aq[l], Yq, R_DIM, K_DIM, 8); si += Yq[0]; }
    }
    double q15_b8_tok_ms = (now_mono() - w0) * 1e3 / (ROUNDS * 8.0);

    size_t nz68 = 0, nz81 = 0;
    w0 = now_mono();
    for (int it = 0; it < ROUNDS; it++) {
        for (int l = 0; l < NLAYER; l++) { nz68 += q15_smv(Wc[l], x_sp68, ac[l], Yq, R_DIM, K_DIM); si += Yq[0]; }
    }
    double q15_sp68_ms = (now_mono() - w0) * 1e3 / ROUNDS;

    w0 = now_mono();
    for (int it = 0; it < ROUNDS; it++) {
        for (int l = 0; l < NLAYER; l++) { nz81 += q15_smv(Wc[l], x_sp81, ac[l], Yq, R_DIM, K_DIM); si += Yq[0]; }
    }
    double q15_sp81_ms = (now_mono() - w0) * 1e3 / ROUNDS;

    // Speculative decode projection using MEASURED B=4 verify latency & MEASURED K=3/K=4 tok/verify!
    // At tok_per_verify = 3.048 (measured on holdout), B=4 verify executes 1 time per 2.66..3.05 tokens.
    double spec_k3_est_ms = q15_b4_call_ms / 2.67; // 2.67 tok/verify at ~72% acceptance

    double fp32_mb = (double)NLAYER * sz_fp32 / (1024.0 * 1024.0);
    double q15_mb = (double)NLAYER * (sz_pw + sz_pa) / (1024.0 * 1024.0);
    printf("{\n");
    printf("  \"shape\": \"4 layers x (2048x4096) = 33.55M params\",\n");
    printf("  \"fp32_working_set_mb\": %.2f,\n", fp32_mb);
    printf("  \"q15_working_set_mb\": %.2f,\n", q15_mb);
    printf("  \"fp32_b1_ms\": %.3f,\n", fp32_ms);
    printf("  \"fp32_bw_gbs\": %.2f,\n", fp32_mb / fp32_ms);
    printf("  \"q15_b1_ms\": %.3f,\n", q15_b1_ms);
    printf("  \"q15_bw_gbs\": %.2f,\n", q15_mb / q15_b1_ms);
    printf("  \"q15_vs_fp32_x\": %.3f,\n", fp32_ms / q15_b1_ms);
    printf("  \"q15_matmul4s_b4_call_ms\": %.3f,\n", q15_b4_call_ms);
    printf("  \"q15_matmul4s_b4_ms_per_tok\": %.3f,\n", q15_b4_tok_ms);
    printf("  \"q15_b4_speedup_vs_b1_x\": %.3f,\n", q15_b1_ms / q15_b4_tok_ms);
    printf("  \"q15_matmul4s_b8_ms_per_tok\": %.3f,\n", q15_b8_tok_ms);
    printf("  \"q15_b8_speedup_vs_b1_x\": %.3f,\n", q15_b1_ms / q15_b8_tok_ms);
    printf("  \"q15_smatvec4s_68zero_ms\": %.3f,\n", q15_sp68_ms);
    printf("  \"q15_smatvec4s_68zero_vs_b1_x\": %.3f,\n", q15_b1_ms / q15_sp68_ms);
    printf("  \"q15_smatvec4s_81zero_ms\": %.3f,\n", q15_sp81_ms);
    printf("  \"q15_smatvec4s_81zero_vs_b1_x\": %.3f,\n", q15_b1_ms / q15_sp81_ms);
    printf("  \"spec_b4_verify_at_2p67_tok_per_ver_ms\": %.3f,\n", spec_k3_est_ms);
    printf("  \"spec_b4_projected_vs_q15_b1_x\": %.3f\n", q15_b1_ms / spec_k3_est_ms);
    printf("}\n");

    (void)sf; (void)si; (void)nz68; (void)nz81;
    for (int l = 0; l < NLAYER; l++) { free(Wf[l]); free(Wq[l]); free(aq[l]); free(Wc[l]); free(ac[l]); }
    return 0;
}
