// Standalone x86_64 C/AVX2 benchmark harness for Jytron 15-state (-7..+7) kernels.
// Explicitly measures x86_64 Xeon (AVX2/FMA/F16C) — strictly separate from historical ARM64 BQ phone logs!
//
// Benchmarks:
//   1. Exact bit-parity check against testler/t25.beklenen (256/256 logits)
//   2. fp32_dense_matvec (B=1, independent C/AVX2 dense baseline)
//   3. q15_matvec4s (B=1, row-major 4-bit TABLO x int8, fp16 block scales)
//   4. q15_matmul4s (B=2, 4, 8 — shared weight decode & scale load across B tokens)
//   5. q15_smatvec4s (hybrid: L1 dense + L2/L3 column-major sparse skipping x[k]==0)
//   6. End-to-end lossless speculative decoding (4-gram+3-gram draft + matmul4s batch verify, K=1,2,4,8)
//   7. MoE top-2 expert routing (8 experts, K=512, R=512: top-2 active vs all 8 dense)
#define _POSIX_C_SOURCE 200809L
#include <immintrin.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define C_CTX 16
#define D_EMB 32
#define H_HID 512
#define V_VOC 256
#define K1 (C_CTX * D_EMB) /* 512 */

static const int8_t TABLO[16] = {
    -127, -98, -76, -58, -41, -26, -13, 0,
      13,  26,  41,  58,  76,  98, 127, 0
};

static inline double now_mono(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static inline double now_cpu(void) {
    struct timespec ts;
    clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static uint8_t *read_all(const char *path, size_t *out_sz) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); exit(1); }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    uint8_t *buf = (uint8_t *)aligned_alloc(64, ((size_t)sz + 63) & ~63ULL);
    if (!buf) { perror("alloc"); exit(1); }
    if (fread(buf, 1, (size_t)sz, f) != (size_t)sz) { perror("fread"); exit(1); }
    fclose(f);
    if (out_sz) *out_sz = (size_t)sz;
    return buf;
}

static inline float fp16_bits_to_f32(uint32_t u) {
#ifdef __F16C__
    return _cvtsh_ss((uint16_t)u);
#else
    uint16_t h = (uint16_t)u;
    uint32_t sign = ((uint32_t)(h & 0x8000)) << 16;
    uint32_t exp = (h >> 10) & 0x1F;
    uint32_t mant = h & 0x3FF;
    uint32_t res;
    if (exp == 0) {
        if (mant == 0) res = sign;
        else {
            exp = 1;
            while ((mant & 0x400) == 0) { mant <<= 1; exp--; }
            mant &= 0x3FF;
            res = sign | ((exp + 127 - 15) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        res = sign | 0x7F800000 | (mant << 13);
    } else {
        res = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float out;
    memcpy(&out, &res, 4);
    return out;
#endif
}

typedef struct {
    const uint8_t *w1, *w2, *w3;
    const uint32_t *a1, *a2, *a3;
    const int32_t *b1, *b2, *b3;
    const int32_t *em;
    // Column-major sparse pack
    const uint8_t *w1c, *w2c, *w3c;
    const uint32_t *a1c, *a2c, *a3c;
    // Float32 dense copy for independent baseline
    const float *fE, *fW1, *fb1, *fW2, *fb2, *fW3, *fb3;
    // Draft tables
    const uint32_t *d4;
    const uint8_t *d3;
} Model;

static inline float bits_to_f32(int32_t b) {
    float f;
    memcpy(&f, &b, 4);
    return f;
}

static inline int32_t f32_to_bits(float f) {
    int32_t b;
    memcpy(&b, &f, 4);
    return b;
}

static inline void nicemle4f(const int32_t *in_bits, int8_t *out, int32_t *sc_out, int n) {
    float mx = 0.0f;
    for (int i = 0; i < n; i++) {
        float a = fabsf(bits_to_f32(in_bits[i]));
        if (a > mx) mx = a;
    }
    float s = mx / 127.0f;
    if (s == 0.0f) s = 1.0f;
    for (int i = 0; i < n; i++) {
        int32_t q = (int32_t)lrintf(bits_to_f32(in_bits[i]) / s);
        if (q > 127) q = 127;
        if (q < -127) q = -127;
        out[i] = (int8_t)q;
    }
    *sc_out = f32_to_bits(s);
}

static inline void katman4f(const int32_t *y, const int32_t *bias_bits, int32_t *act_sc_bits, int8_t *xo, int n) {
    float s_norm = bits_to_f32(*act_sc_bits) / 127.0f;
    float r[512];
    float mx = 0.0f;
    for (int i = 0; i < n; i++) {
        float v = (float)y[i] * s_norm + bits_to_f32(bias_bits[i]);
        if (v < 0.0f) v = 0.0f;
        r[i] = v;
        if (v > mx) mx = v;
    }
    float so = mx / 127.0f;
    if (so == 0.0f) so = 1.0f;
    for (int i = 0; i < n; i++) {
        int32_t q = (int32_t)lrintf(r[i] / so);
        if (q > 127) q = 127;
        if (q < -127) q = -127;
        xo[i] = (int8_t)q;
    }
    *act_sc_bits = f32_to_bits(so);
}

static inline void cikti4f(const int32_t *y, const int32_t *bias_bits, int32_t act_sc_bits, int32_t *out_bits, int n) {
    float s_norm = bits_to_f32(act_sc_bits) / 127.0f;
    for (int i = 0; i < n; i++) {
        float v = (float)y[i] * s_norm + bits_to_f32(bias_bits[i]);
        out_bits[i] = f32_to_bits(v);
    }
}

// Fast horizontal sum of __m256i (8 int32 lanes)
static inline int32_t hsum_epi32(__m256i v) {
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    lo = _mm_add_epi32(lo, hi);
    lo = _mm_add_epi32(lo, _mm_shuffle_epi32(lo, 0x4E));
    lo = _mm_add_epi32(lo, _mm_shuffle_epi32(lo, 0xB1));
    return _mm_cvtsi128_si32(lo);
}

// Decode 32 packed 4-bit weights (16 bytes) -> 32 int8 via SSSE3/AVX2 LUT!
static inline __m256i decode_blk32_avx2(const uint8_t *p16, const __m256i lut_256) {
    __m128i raw = _mm_loadu_si128((const __m128i *)p16);
    __m128i mask = _mm_set1_epi8(0x0F);
    __m128i lo = _mm_and_si128(raw, mask);
    __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 4), mask);
    __m256i nib = _mm256_set_m128i(hi, lo);
    return _mm256_shuffle_epi8(lut_256, nib);
}

// Exact dot product of 32 int8 weights x 32 int8 activations -> int32
static inline int32_t dot32_avx2(__m256i w, __m256i x) {
    // No native int8xint8 signed dot in plain AVX2 -> split sign using abs(w) & sign(x)!
    // Wait: exact trick: abs(w) is in [0..127] (unsigned!), sign_epi8(x, w) applies w's sign to x!
    __m256i w_abs = _mm256_abs_epi8(w);        // u8 in [0..127]
    __m256i x_sgn = _mm256_sign_epi8(x, w);    // if w<0 -> -x, if w==0 -> 0, if w>0 -> x (note x in [-127..127] so -x never overflows!)
    __m256i prod16 = _mm256_maddubs_epi16(w_abs, x_sgn);
    __m256i ones = _mm256_set1_epi16(1);
    __m256i prod32 = _mm256_madd_epi16(prod16, ones);
    return hsum_epi32(prod32);
}

// Row-major q15 matvec4s (B=1)
static void matvec4s_avx2(const uint8_t *w, const int8_t *x, const uint32_t *a, int32_t *y, int R, int K) {
    const int nb = K >> 5;
    const __m128i l128 = _mm_loadu_si128((const __m128i *)TABLO);
    const __m256i lut = _mm256_set_m128i(l128, l128);
    for (int r = 0; r < R; r++) {
        const uint8_t *wp = w + (size_t)r * nb * 16;
        const uint32_t *ap = a + (size_t)r * nb;
        float acc = 0.0f;
        for (int b = 0; b < nb; b++) {
            __m256i wv = decode_blk32_avx2(wp + b * 16, lut);
            __m256i xv = _mm256_loadu_si256((const __m256i *)(x + b * 32));
            int32_t d = dot32_avx2(wv, xv);
            float sc = fp16_bits_to_f32(ap[b]);
            acc += (float)d * sc;
        }
        y[r] = (int32_t)lrintf(acc);
    }
}

// Row-major q15 matmul4s (shared weight decode & fp16 scale load across B tokens, tiled by 4!)
static void matmul4s_avx2(const uint8_t *w, const int8_t *X, const uint32_t *a, int32_t *Y, int R, int K, int B) {
    const int nb = K >> 5;
    const __m128i l128 = _mm_loadu_si128((const __m128i *)TABLO);
    const __m256i lut = _mm256_set_m128i(l128, l128);
    int t = 0;
    for (; t + 4 <= B; t += 4) {
        const int8_t *x0 = X + (size_t)(t + 0) * K;
        const int8_t *x1 = X + (size_t)(t + 1) * K;
        const int8_t *x2 = X + (size_t)(t + 2) * K;
        const int8_t *x3 = X + (size_t)(t + 3) * K;
        int32_t *y0 = Y + (size_t)(t + 0) * R;
        int32_t *y1 = Y + (size_t)(t + 1) * R;
        int32_t *y2 = Y + (size_t)(t + 2) * R;
        int32_t *y3 = Y + (size_t)(t + 3) * R;
        for (int r = 0; r < R; r++) {
            const uint8_t *wp = w + (size_t)r * nb * 16;
            const uint32_t *ap = a + (size_t)r * nb;
            float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
            for (int b = 0; b < nb; b++) {
                // DECODE WEIGHTS & LOAD SCALE ONCE, REUSE ACROSS 4 TOKENS!
                __m256i wv = decode_blk32_avx2(wp + b * 16, lut);
                __m256i w_abs = _mm256_abs_epi8(wv);
                __m256i ones = _mm256_set1_epi16(1);
                float sc = fp16_bits_to_f32(ap[b]);

                __m256i xv0 = _mm256_loadu_si256((const __m256i *)(x0 + b * 32));
                __m256i xv1 = _mm256_loadu_si256((const __m256i *)(x1 + b * 32));
                __m256i xv2 = _mm256_loadu_si256((const __m256i *)(x2 + b * 32));
                __m256i xv3 = _mm256_loadu_si256((const __m256i *)(x3 + b * 32));

                int32_t d0 = hsum_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(w_abs, _mm256_sign_epi8(xv0, wv)), ones));
                int32_t d1 = hsum_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(w_abs, _mm256_sign_epi8(xv1, wv)), ones));
                int32_t d2 = hsum_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(w_abs, _mm256_sign_epi8(xv2, wv)), ones));
                int32_t d3 = hsum_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(w_abs, _mm256_sign_epi8(xv3, wv)), ones));

                acc0 += (float)d0 * sc;
                acc1 += (float)d1 * sc;
                acc2 += (float)d2 * sc;
                acc3 += (float)d3 * sc;
            }
            y0[r] = (int32_t)lrintf(acc0);
            y1[r] = (int32_t)lrintf(acc1);
            y2[r] = (int32_t)lrintf(acc2);
            y3[r] = (int32_t)lrintf(acc3);
        }
    }
    for (; t < B; t++) {
        matvec4s_avx2(w, X + (size_t)t * K, a, Y + (size_t)t * R, R, K);
    }
}

// Column-major sparse matvec4s: ZERO weight/scale bytes read when x[k] == 0!
static size_t smatvec4s_avx2(const uint8_t *wc, const int8_t *x, const uint32_t *ac, int32_t *y, int R, int K) {
    const int nb_col = R >> 5;
    const __m128i l128 = _mm_loadu_si128((const __m128i *)TABLO);
    const __m256i lut = _mm256_set_m128i(l128, l128);
    float acc[512];
    memset(acc, 0, (size_t)R * sizeof(float));
    size_t nz = 0;
    for (int k = 0; k < K; k++) {
        int32_t xk = x[k];
        if (xk == 0) continue; // <-- skips entire column's weights AND scales!
        nz++;
        const uint8_t *wp = wc + (size_t)k * nb_col * 16;
        const uint32_t *ap = ac + (size_t)k * nb_col;
        __m256 xfv = _mm256_set1_ps((float)xk);
        for (int b = 0; b < nb_col; b++) {
            float sc = fp16_bits_to_f32(ap[b]);
            __m256 xsc = _mm256_mul_ps(xfv, _mm256_set1_ps(sc));
            __m256i wv = decode_blk32_avx2(wp + b * 16, lut);
            __m128i wlo = _mm256_castsi256_si128(wv);
            __m128i whi = _mm256_extracti128_si256(wv, 1);
            float *dst = acc + b * 32;
            __m256 f0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(wlo));
            __m256 f1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(wlo, 8)));
            __m256 f2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(whi));
            __m256 f3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(whi, 8)));
            _mm256_storeu_ps(dst +  0, _mm256_fmadd_ps(f0, xsc, _mm256_loadu_ps(dst +  0)));
            _mm256_storeu_ps(dst +  8, _mm256_fmadd_ps(f1, xsc, _mm256_loadu_ps(dst +  8)));
            _mm256_storeu_ps(dst + 16, _mm256_fmadd_ps(f2, xsc, _mm256_loadu_ps(dst + 16)));
            _mm256_storeu_ps(dst + 24, _mm256_fmadd_ps(f3, xsc, _mm256_loadu_ps(dst + 24)));
        }
    }
    for (int r = 0; r < R; r++) y[r] = (int32_t)lrintf(acc[r]);
    return nz;
}

// Independent dense FP32 AVX2 forward pass (single token)
static void forward_fp32_c(const Model *m, const uint8_t *ctx, float *out_logits) {
    float x[512], z1[512], z2[512];
    for (int i = 0; i < C_CTX; i++) {
        memcpy(x + i * D_EMB, m->fE + (size_t)ctx[i] * D_EMB, D_EMB * sizeof(float));
    }
    for (int r = 0; r < H_HID; r++) z1[r] = m->fb1[r];
    for (int k = 0; k < K1; k++) {
        __m256 xv = _mm256_set1_ps(x[k]);
        const float *wr = m->fW1 + (size_t)k * H_HID;
        for (int r = 0; r < H_HID; r += 8) {
            _mm256_storeu_ps(z1 + r, _mm256_fmadd_ps(xv, _mm256_loadu_ps(wr + r), _mm256_loadu_ps(z1 + r)));
        }
    }
    for (int r = 0; r < H_HID; r++) z1[r] = z1[r] > 0.0f ? z1[r] : 0.0f;

    for (int r = 0; r < H_HID; r++) z2[r] = m->fb2[r];
    for (int k = 0; k < H_HID; k++) {
        __m256 xv = _mm256_set1_ps(z1[k]);
        const float *wr = m->fW2 + (size_t)k * H_HID;
        for (int r = 0; r < H_HID; r += 8) {
            _mm256_storeu_ps(z2 + r, _mm256_fmadd_ps(xv, _mm256_loadu_ps(wr + r), _mm256_loadu_ps(z2 + r)));
        }
    }
    for (int r = 0; r < H_HID; r++) z2[r] = z2[r] > 0.0f ? z2[r] : 0.0f;

    for (int r = 0; r < V_VOC; r++) out_logits[r] = m->fb3[r];
    for (int k = 0; k < H_HID; k++) {
        __m256 xv = _mm256_set1_ps(z2[k]);
        const float *wr = m->fW3 + (size_t)k * V_VOC;
        for (int r = 0; r < V_VOC; r += 8) {
            _mm256_storeu_ps(out_logits + r, _mm256_fmadd_ps(xv, _mm256_loadu_ps(wr + r), _mm256_loadu_ps(out_logits + r)));
        }
    }
}

// Q15 single-token forward (row-major dense)
static void forward_q15_dense(const Model *m, const uint8_t *ctx, int32_t *logits) {
    int32_t emb[512], y1[512], y2[512], y3[256];
    int8_t xq[512];
    int32_t sc;
    for (int i = 0; i < C_CTX; i++) {
        memcpy(emb + i * D_EMB, m->em + (size_t)ctx[i] * D_EMB, D_EMB * sizeof(int32_t));
    }
    nicemle4f(emb, xq, &sc, 512);
    matvec4s_avx2(m->w1, xq, m->a1, y1, 512, 512);
    katman4f(y1, m->b1, &sc, xq, 512);
    matvec4s_avx2(m->w2, xq, m->a2, y2, 512, 512);
    katman4f(y2, m->b2, &sc, xq, 512);
    matvec4s_avx2(m->w3, xq, m->a3, y3, 256, 512);
    cikti4f(y3, m->b3, sc, logits, 256);
}

// Q15 batch forward (matmul4s weight reuse across B tokens)
static void forward_q15_batch(const Model *m, const uint8_t *ctxs, int B, int32_t *logits_out) {
    int32_t emb[512], y1[16 * 512], y2[16 * 512], y3[16 * 256];
    int8_t Xq[16 * 512] = {0};
    int32_t sc[16];
    for (int t = 0; t < B; t++) {
        const uint8_t *c = ctxs + (size_t)t * C_CTX;
        for (int i = 0; i < C_CTX; i++) memcpy(emb + i * D_EMB, m->em + (size_t)c[i] * D_EMB, D_EMB * sizeof(int32_t));
        nicemle4f(emb, Xq + t * 512, &sc[t], 512);
    }
    matmul4s_avx2(m->w1, Xq, m->a1, y1, 512, 512, B);
    for (int t = 0; t < B; t++) {
        katman4f(y1 + t * 512, m->b1, &sc[t], Xq + t * 512, 512);
    }
    matmul4s_avx2(m->w2, Xq, m->a2, y2, 512, 512, B);
    for (int t = 0; t < B; t++) {
        katman4f(y2 + t * 512, m->b2, &sc[t], Xq + t * 512, 512);
    }
    matmul4s_avx2(m->w3, Xq, m->a3, y3, 256, 512, B);
    for (int t = 0; t < B; t++) {
        cikti4f(y3 + t * 256, m->b3, sc[t], logits_out + t * 256, 256);
    }
}

// Hybrid sparse forward: L1 dense row-major (0.6% zero), L2/L3 column-major sparse (67.5% & 81.3% zero!)
static size_t forward_q15_hybrid_sparse(const Model *m, const uint8_t *ctx, int32_t *logits, size_t *bytes_read) {
    int32_t emb[512], y1[512], y2[512], y3[256];
    int8_t xq[512];
    int32_t sc;
    for (int i = 0; i < C_CTX; i++) memcpy(emb + i * D_EMB, m->em + (size_t)ctx[i] * D_EMB, D_EMB * sizeof(int32_t));
    nicemle4f(emb, xq, &sc, 512);
    matvec4s_avx2(m->w1, xq, m->a1, y1, 512, 512);
    katman4f(y1, m->b1, &sc, xq, 512);
    size_t nz2 = smatvec4s_avx2(m->w2c, xq, m->a2c, y2, 512, 512);
    katman4f(y2, m->b2, &sc, xq, 512);
    size_t nz3 = smatvec4s_avx2(m->w3c, xq, m->a3c, y3, 256, 512);
    cikti4f(y3, m->b3, sc, logits, 256);
    // Count real packed weight + fp16 scale bytes read (16B/blk + 2B/blk = 18B per 32 weights)
    if (bytes_read) *bytes_read += (512 * 16 * 18) + (nz2 * 16 * 18) + (nz3 * 8 * 18);
    return nz2 + nz3;
}

static inline int argmax_i32(const int32_t *v_bits, int n) {
    int bi = 0;
    float bv = bits_to_f32(v_bits[0]);
    for (int i = 1; i < n; i++) {
        float cv = bits_to_f32(v_bits[i]);
        if (cv > bv) { bv = cv; bi = i; }
    }
    return bi;
}

static inline uint8_t draft_predict(const Model *m, const uint8_t *buf, int pos) {
    uint32_t k4 = ((uint32_t)buf[pos - 3] << 16) | ((uint32_t)buf[pos - 2] << 8) | buf[pos - 1];
    uint32_t h = ((k4 * 2654435761u) >> 14) & ((1u << 18) - 1);
    uint32_t tag = (k4 + 1u) << 8;
    for (int p = 0; p < 64; p++) {
        uint32_t e = m->d4[(h + p) & ((1u << 18) - 1)];
        if (e == 0) break;
        if ((e & 0xFFFFFF00u) == tag) return (uint8_t)(e & 0xFFu);
    }
    uint32_t k3 = ((uint32_t)buf[pos - 2] << 8) | buf[pos - 1];
    return m->d3[k3];
}

int main(void) {
    size_t sz_q, sz_c, sz_f, sz_p, sz_d4, sz_d3, sz_tc, sz_te;
    uint8_t *mq = read_all("model.q15", &sz_q);
    uint8_t *mc = read_all("sonuc/model_col.q15", &sz_c);
    uint8_t *mf = read_all("sonuc/_bench_fixtures/model_q_fp32.bin", &sz_f);
    uint8_t *prompts = read_all("sonuc/_bench_fixtures/prompts.u8", &sz_p);
    uint8_t *d4b = read_all("sonuc/_bench_fixtures/draft4g.u32", &sz_d4);
    uint8_t *d3b = read_all("sonuc/_bench_fixtures/draft3g.u8", &sz_d3);
    uint8_t *t25_ctx = read_all("sonuc/_bench_fixtures/t25_ctx.u8", &sz_tc);
    int32_t *t25_exp = (int32_t *)read_all("sonuc/_bench_fixtures/t25_expected.i32", &sz_te);

    // Offsets matching t25.jy / disa.py layout
    Model M = {0};
    M.w1 = mq + 0;      M.a1 = (const uint32_t *)(mq + 131072);
    M.w2 = mq + 163840; M.a2 = (const uint32_t *)(mq + 294912);
    M.w3 = mq + 327680; M.a3 = (const uint32_t *)(mq + 393216);
    M.b1 = (const int32_t *)(mq + 409600);
    M.b2 = (const int32_t *)(mq + 411648);
    M.b3 = (const int32_t *)(mq + 413696);
    M.em = (const int32_t *)(mq + 414720);

    M.w1c = mc + 0;      M.a1c = (const uint32_t *)(mc + 131072);
    M.w2c = mc + 163840; M.a2c = (const uint32_t *)(mc + 294912);
    M.w3c = mc + 327680; M.a3c = (const uint32_t *)(mc + 393216);

    const float *fp = (const float *)mf;
    M.fE  = fp; fp += V_VOC * D_EMB;
    M.fW1 = fp; fp += K1 * H_HID;
    M.fb1 = fp; fp += H_HID;
    M.fW2 = fp; fp += H_HID * H_HID;
    M.fb2 = fp; fp += H_HID;
    M.fW3 = fp; fp += H_HID * V_VOC;
    M.fb3 = fp;

    M.d4 = (const uint32_t *)d4b;
    M.d3 = d3b;

    // 1. Exact t25.jy parity check!
    int32_t lg[256];
    forward_q15_dense(&M, t25_ctx, lg);
    int mismatches = 0;
    for (int i = 0; i < 256; i++) if (lg[i] != t25_exp[i]) mismatches++;
    if (mismatches != 0) {
        fprintf(stderr, "FATAL: t25 C/AVX2 parity failed: %d mismatches!\n", mismatches);
        return 1;
    }

    // 2. Benchmark fp32 dense (B=1)
    const int ITERS = 1000;
    float flg[256];
    volatile float sink_f = 0.0f;
    for (int i = 0; i < 50; i++) forward_fp32_c(&M, prompts + (i % 16) * 128, flg);
    double c0 = now_cpu(), w0 = now_mono();
    for (int i = 0; i < ITERS; i++) {
        forward_fp32_c(&M, prompts + (i % 16) * 128, flg);
        sink_f += flg[0];
    }
    double fp32_us = (now_cpu() - c0) * 1e6 / ITERS;
    double fp32_wall_us = (now_mono() - w0) * 1e6 / ITERS;

    // 3. Benchmark q15_matvec4s (B=1)
    volatile int32_t sink_i = 0;
    for (int i = 0; i < 50; i++) forward_q15_dense(&M, prompts + (i % 16) * 128, lg);
    c0 = now_cpu(); w0 = now_mono();
    for (int i = 0; i < ITERS; i++) {
        forward_q15_dense(&M, prompts + (i % 16) * 128, lg);
        sink_i += lg[0];
    }
    double q15_b1_us = (now_cpu() - c0) * 1e6 / ITERS;
    double q15_b1_wall_us = (now_mono() - w0) * 1e6 / ITERS;

    // 4. Benchmark q15_matmul4s (B=2, 4, 8) — shared weight decode & scale load!
    int Bs[3] = {2, 4, 8};
    double matmul_us_tok[3];
    for (int bi = 0; bi < 3; bi++) {
        int B = Bs[bi];
        uint8_t ctxs[8 * C_CTX];
        int32_t blg[8 * 256];
        for (int t = 0; t < B; t++) memcpy(ctxs + t * C_CTX, prompts + ((t * 3) % 16) * 128, C_CTX);
        for (int i = 0; i < 20; i++) forward_q15_batch(&M, ctxs, B, blg);
        int rounds = ITERS / B;
        c0 = now_cpu();
        for (int i = 0; i < rounds; i++) {
            forward_q15_batch(&M, ctxs, B, blg);
            sink_i += blg[0];
        }
        matmul_us_tok[bi] = (now_cpu() - c0) * 1e6 / (double)(rounds * B);
    }

    // 5. Benchmark hybrid sparse (L1 dense + L2/L3 column-major smatvec4s!)
    size_t sp_bytes = 0;
    for (int i = 0; i < 50; i++) forward_q15_hybrid_sparse(&M, prompts + (i % 16) * 128, lg, NULL);
    c0 = now_cpu();
    for (int i = 0; i < ITERS; i++) {
        forward_q15_hybrid_sparse(&M, prompts + (i % 16) * 128, lg, &sp_bytes);
        sink_i += lg[0];
    }
    double sp_us = (now_cpu() - c0) * 1e6 / ITERS;
    double sp_bytes_tok = (double)sp_bytes / ITERS;

    // 6. Speculative decoding end-to-end inside C/AVX2 (16 prompts x 64 tokens = 1024 tokens!)
    const int NP = 16, GL = 64, TOTAL_TOK = NP * GL;
    uint8_t base_seq[16][64];
    double base_gen_cpu = 0.0;
    c0 = now_cpu();
    for (int p = 0; p < NP; p++) {
        uint8_t buf[128];
        memcpy(buf, prompts + p * 128, C_CTX);
        for (int g = 0; g < GL; g++) {
            forward_q15_dense(&M, buf + g, lg);
            uint8_t tok = (uint8_t)argmax_i32(lg, 256);
            buf[C_CTX + g] = tok;
            base_seq[p][g] = tok;
        }
    }
    base_gen_cpu = now_cpu() - c0;

    int Ks[4] = {1, 2, 4, 8};
    double spec_cpu[4], spec_bpt[4], spec_tpv[4], spec_acc[4];
    int spec_exact[4];
    for (int ki = 0; ki < 4; ki++) {
        int K = Ks[ki];
        int ver_calls = 0, prop = 0, acc = 0, exact = 1;
        c0 = now_cpu();
        for (int p = 0; p < NP; p++) {
            uint8_t buf[128];
            memcpy(buf, prompts + p * 128, C_CTX);
            int emitted = 0;
            while (emitted < GL) {
                int kk = K;
                if (kk > GL - emitted - 1) kk = GL - emitted - 1;
                uint8_t tmp[128];
                memcpy(tmp, buf, (size_t)(C_CTX + emitted));
                uint8_t dtoks[8];
                for (int j = 0; j < kk; j++) {
                    dtoks[j] = draft_predict(&M, tmp, C_CTX + emitted + j);
                    tmp[C_CTX + emitted + j] = dtoks[j];
                }
                uint8_t ctxs[9 * C_CTX];
                for (int j = 0; j <= kk; j++) memcpy(ctxs + j * C_CTX, tmp + emitted + j, C_CTX);
                int32_t blg[9 * 256];
                forward_q15_batch(&M, ctxs, kk + 1, blg);
                ver_calls++;
                int all_ok = 1;
                for (int j = 0; j < kk; j++) {
                    int pred = argmax_i32(blg + j * 256, 256);
                    prop++;
                    if (pred == dtoks[j]) {
                        buf[C_CTX + emitted++] = dtoks[j];
                        acc++;
                    } else {
                        buf[C_CTX + emitted++] = (uint8_t)pred;
                        all_ok = 0;
                        break;
                    }
                }
                if (all_ok) {
                    buf[C_CTX + emitted++] = (uint8_t)argmax_i32(blg + kk * 256, 256);
                }
            }
            if (memcmp(buf + C_CTX, base_seq[p], GL) != 0) exact = 0;
        }
        spec_cpu[ki] = now_cpu() - c0;
        spec_exact[ki] = exact;
        spec_acc[ki] = prop > 0 ? (double)acc / (double)prop : 0.0;
        spec_tpv[ki] = (double)TOTAL_TOK / (double)ver_calls;
        spec_bpt[ki] = ((double)ver_calls * 368640.0) / (double)TOTAL_TOK;
    }

    // 7. MoE microbench: 8 experts, each 512x512 packed 4-bit (~1.18 MB total), route top-2 vs all 8 dense!
    const int NE = 8, RE = 512, KE = 512;
    size_t ew_sz = (size_t)RE * (KE / 2);
    size_t ea_sz = (size_t)RE * (KE / 32);
    uint8_t *moe_w = (uint8_t *)malloc((size_t)NE * ew_sz);
    uint32_t *moe_a = (uint32_t *)malloc((size_t)NE * ea_sz * 4);
    memcpy(moe_w, mq, ew_sz);
    for (int e = 1; e < NE; e++) memcpy(moe_w + e * ew_sz, mq, ew_sz);
    for (int e = 0; e < NE; e++) memcpy(moe_a + e * ea_sz, M.a1, ea_sz * 4);
    int8_t moe_x[512];
    for (int i = 0; i < 512; i++) moe_x[i] = (int8_t)((i * 37) % 255 - 127);
    int32_t moe_y[512];
    c0 = now_cpu();
    for (int it = 0; it < 200; it++) {
        for (int e = 0; e < NE; e++) {
            matvec4s_avx2(moe_w + e * ew_sz, moe_x, moe_a + e * ea_sz, moe_y, RE, KE);
            sink_i += moe_y[0];
        }
    }
    double moe_dense_us = (now_cpu() - c0) * 1e6 / 200.0;
    c0 = now_cpu();
    for (int it = 0; it < 200; it++) {
        // top-2 expert selection: only read 2 of 8 experts!
        int e0 = it & 7, e1 = (it + 3) & 7;
        matvec4s_avx2(moe_w + e0 * ew_sz, moe_x, moe_a + e0 * ea_sz, moe_y, RE, KE);
        sink_i += moe_y[0];
        matvec4s_avx2(moe_w + e1 * ew_sz, moe_x, moe_a + e1 * ea_sz, moe_y, RE, KE);
        sink_i += moe_y[0];
    }
    double moe_top2_us = (now_cpu() - c0) * 1e6 / 200.0;

    // Emit clean JSON report!
    printf("{\n");
    printf("  \"platform\": \"x86_64 C/AVX2/FMA/F16C (gcc -O3)\",\n");
    printf("  \"t25_mismatches\": %d,\n", mismatches);
    printf("  \"fp32_dense_b1_us\": %.2f,\n", fp32_us);
    printf("  \"fp32_dense_b1_wall_us\": %.2f,\n", fp32_wall_us);
    printf("  \"q15_matvec4s_b1_us\": %.2f,\n", q15_b1_us);
    printf("  \"q15_matvec4s_b1_wall_us\": %.2f,\n", q15_b1_wall_us);
    printf("  \"q15_speedup_vs_fp32_x\": %.3f,\n", fp32_us / q15_b1_us);
    printf("  \"q15_matmul4s_us_per_tok\": {\n");
    for (int bi = 0; bi < 3; bi++) {
        printf("    \"B%d\": {\"us_per_tok\": %.2f, \"speedup_vs_b1_x\": %.3f, \"weight_bytes_per_tok\": %.1f}%s\n",
               Bs[bi], matmul_us_tok[bi], q15_b1_us / matmul_us_tok[bi], 368640.0 / Bs[bi], bi < 2 ? "," : "");
    }
    printf("  },\n");
    printf("  \"q15_hybrid_sparse\": {\n");
    printf("    \"us_per_tok\": %.2f,\n", sp_us);
    printf("    \"speedup_vs_q15_b1_x\": %.3f,\n", q15_b1_us / sp_us);
    printf("    \"speedup_vs_fp32_x\": %.3f,\n", fp32_us / sp_us);
    printf("    \"avg_weight_scale_bytes_per_tok\": %.1f,\n", sp_bytes_tok);
    printf("    \"dense_weight_scale_bytes\": 368640,\n");
    printf("    \"byte_reduction_x\": %.3f\n", 368640.0 / sp_bytes_tok);
    printf("  },\n");
    printf("  \"speculative_end_to_end\": {\n");
    printf("    \"baseline_1024tok_cpu_s\": %.4f,\n", base_gen_cpu);
    printf("    \"runs\": [\n");
    for (int ki = 0; ki < 4; ki++) {
        printf("      {\"K\": %d, \"exact\": %s, \"acc_rate\": %.4f, \"tok_per_verify\": %.3f, \"target_bytes_per_tok\": %.1f, \"cpu_s\": %.4f, \"speedup_vs_b1_x\": %.3f}%s\n",
               Ks[ki], spec_exact[ki] ? "true" : "false", spec_acc[ki], spec_tpv[ki], spec_bpt[ki], spec_cpu[ki], base_gen_cpu / spec_cpu[ki], ki < 3 ? "," : "");
    }
    printf("    ]\n");
    printf("  },\n");
    printf("  \"moe_8experts_512x512\": {\n");
    printf("    \"dense_all8_us\": %.2f,\n", moe_dense_us);
    printf("    \"top2_active_us\": %.2f,\n", moe_top2_us);
    printf("    \"speedup_x\": %.3f,\n", moe_dense_us / moe_top2_us);
    printf("    \"dense_bytes\": %zu,\n", (size_t)NE * (RE * KE * 9 / 16));
    printf("    \"top2_bytes\": %zu\n", (size_t)2 * (RE * KE * 9 / 16));
    printf("  }\n");
    printf("}\n");

    (void)sink_f; (void)sink_i;
    free(mq); free(mc); free(mf); free(prompts); free(d4b); free(d3b); free(t25_ctx); free(t25_exp);
    free(moe_w); free(moe_a);
    return 0;
}
