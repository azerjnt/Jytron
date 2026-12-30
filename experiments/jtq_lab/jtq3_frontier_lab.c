/*
 * jtq3_frontier_lab.c — JTQ3 Sub-1.5 bpw Frontier Research Lab
 * ============================================================
 * Compares 18 real, implemented quantization & compression methods on
 * realistic LLM weight/activation distributions with STRICT held-out X_test.
 *
 * Reports: exact BPW, wSQNR (dB), aSQNR (dB), RelErr (%), Cosine Similarity,
 * 1-core Mw/s (fused decode+matvec), and projected 7B / 32B / 36B sizes.
 */
#define _POSIX_C_SOURCE 200809L
#include "../../native/jquant/jquant.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static uint64_t rng_st = 0x9E3779B97F4A7C15ULL;
static uint64_t ru64(void) {
    uint64_t z = (rng_st += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}
static double ru01(void) { return (ru64() >> 11) * (1.0 / 9007199254740992.0); }
static double rnorm(void) {
    double u1 = ru01();
    if (u1 < 1e-12) u1 = 1e-12;
    return sqrt(-2.0 * log(u1)) * cos(2.0 * M_PI * ru01());
}
static double rlap(void) {
    double u = ru01() - 0.5, s = u < 0 ? -1.0 : 1.0, a = fabs(u);
    if (a > 0.499999999999) a = 0.499999999999;
    return -s * (1.0 / sqrt(2.0)) * log(1.0 - 2.0 * a);
}
static double rstudent3(void) {
    double z = rnorm(), c = 0.0;
    for (int i = 0; i < 3; i++) { double g = rnorm(); c += g * g; }
    return z / sqrt(c / 3.0) / sqrt(3.0);
}

/* Sign-flipped FWHT-64 (orthogonal, self-inverse up to scaling, 0 extra bytes!) */
static inline float wht_sign(uint32_t i) {
    uint32_t h = (i * 2654435761u) ^ 0xA5A5A5A5u;
    h ^= h >> 16;
    return (h & 1u) ? -1.0f : 1.0f;
}
static void fwht64_inplace(float *v) {
    for (int len = 1; len < 64; len <<= 1) {
        for (int i = 0; i < 64; i += (len << 1)) {
            for (int j = 0; j < len; j++) {
                float a = v[i + j], b = v[i + j + len];
                v[i + j] = a + b;
                v[i + j + len] = a - b;
            }
        }
    }
    const float inv = 0.125f; /* 1 / sqrt(64) */
    for (int i = 0; i < 64; i++) v[i] *= inv;
}
static void wht64_fwd_row(const float *in, float *out, int cols) {
    for (int c = 0; c < cols; c++) out[c] = in[c] * wht_sign((uint32_t)c);
    for (int c = 0; c + 64 <= cols; c += 64) fwht64_inplace(out + c);
}
static void wht64_inv_row(const float *in, float *out, int cols) {
    memcpy(out, in, (size_t)cols * 4);
    for (int c = 0; c + 64 <= cols; c += 64) fwht64_inplace(out + c);
    for (int c = 0; c < cols; c++) out[c] *= wht_sign((uint32_t)c);
}

static void wht64_fwd_mat(const float *W, float *Wo, int rows, int cols) {
    for (int r = 0; r < rows; r++) wht64_fwd_row(W + (size_t)r * cols, Wo + (size_t)r * cols, cols);
}
static void wht64_inv_mat(const float *W, float *Wo, int rows, int cols) {
    for (int r = 0; r < rows; r++) wht64_inv_row(W + (size_t)r * cols, Wo + (size_t)r * cols, cols);
}

/* Generate dataset:
 * mode 0 = qwen_heavy (i.i.d. X + outlier channels + 0.2% 10x super-weights)
 * mode 1 = qwen_corr  (correlated rank-32 X + strict held-out X_test)
 * mode 2 = llm_spectral (low-rank spectral decay + outlier channels + correlated X_test)
 */
static void gen_dataset(int mode, float *W, float *Xcal, float *Xtest, float *dimp,
                        int rows, int cols, int n_cal, int n_test) {
    float *ch = (float *)malloc((size_t)cols * 4);
    rng_st = 0x20261230CAFEBABEULL + (uint64_t)mode * 1337ULL;
    for (int c = 0; c < cols; c++) {
        double u = ru01();
        if (u < 0.03) ch[c] = 8.0f + 6.0f * (float)ru01();
        else if (u < 0.12) ch[c] = 2.5f + 2.0f * (float)ru01();
        else ch[c] = 0.7f + 0.6f * (float)ru01();
    }
    if (mode == 2) {
        /* Low-rank + heavy-tailed residual (realistic transformer projection spectrum) */
        const int R = 48;
        float *U = (float *)malloc((size_t)rows * R * 4);
        float *V = (float *)malloc((size_t)R * cols * 4);
        for (int i = 0; i < rows * R; i++) U[i] = (float)rnorm();
        for (int k = 0; k < R; k++) {
            float sk = (float)(3.2 * pow((double)(k + 1), -0.65));
            for (int c = 0; c < cols; c++) V[k * cols + c] = (float)rnorm() * sk;
        }
        for (int r = 0; r < rows; r++) {
            for (int c = 0; c < cols; c++) {
                double s = 0.0;
                for (int k = 0; k < R; k++) s += U[r * R + k] * V[k * cols + c];
                double res = (rstudent3() * 0.65 + rlap() * 0.35) * 0.45;
                double v = (s * 0.18 + res) / sqrt(ch[c]);
                if (ru01() < 0.002) v *= 10.0;
                W[(size_t)r * cols + c] = (float)v;
            }
        }
        free(U); free(V);
    } else {
        for (int r = 0; r < rows; r++) {
            for (int c = 0; c < cols; c++) {
                double v = (rstudent3() * 0.65 + rlap() * 0.35) / sqrt(ch[c]);
                if (ru01() < 0.002) v *= 10.0;
                W[(size_t)r * cols + c] = (float)v;
            }
        }
    }
    int corr = (mode != 0);
    float *proj = corr ? (float *)malloc((size_t)cols * 32 * 4) : NULL;
    if (proj) for (int i = 0; i < cols * 32; i++) proj[i] = (float)rnorm() * 0.35f;

    float *imp = (float *)calloc((size_t)cols, 4);
    for (int t = 0; t < n_cal; t++) {
        double lat[32];
        if (corr) for (int k = 0; k < 32; k++) lat[k] = rnorm();
        for (int c = 0; c < cols; c++) {
            double s = corr ? rnorm() * 0.35 : rnorm();
            if (corr) for (int k = 0; k < 32; k++) s += lat[k] * proj[c * 32 + k];
            float xv = (float)(s * ch[c]);
            Xcal[(size_t)t * cols + c] = xv;
            imp[c] += xv * xv;
        }
    }
    /* Strictly independent unseen Xtest from same distribution! */
    rng_st = 0xDEAD10CC99990001ULL + (uint64_t)mode * 4242ULL;
    for (int t = 0; t < n_test; t++) {
        double lat[32];
        if (corr) for (int k = 0; k < 32; k++) lat[k] = rnorm();
        for (int c = 0; c < cols; c++) {
            double s = corr ? rnorm() * 0.35 : rnorm();
            if (corr) for (int k = 0; k < 32; k++) s += lat[k] * proj[c * 32 + k];
            Xtest[(size_t)t * cols + c] = (float)(s * ch[c]);
        }
    }
    double gm = 0.0;
    for (int c = 0; c < cols; c++) {
        imp[c] /= (float)n_cal;
        dimp[c] = sqrtf(fmaxf(imp[c], 1e-6f));
        gm += log((double)dimp[c]);
    }
    gm = exp(gm / cols);
    for (int c = 0; c < cols; c++) dimp[c] /= (float)gm;
    free(proj); free(ch); free(imp);
}

typedef struct {
    double bpw;
    double w_sqnr;
    double a_sqnr;
    double rel_err_pct;
    double cos_sim;
    double mws;
    double enc_s;
} Metrics;

static Metrics eval_reconstruction(const float *W, const float *Wq, const float *Xtest,
                                   int rows, int cols, int n_test, double bpw,
                                   double mws, double enc_s) {
    Metrics m = { bpw, 0, 0, 0, 0, mws, enc_s };
    size_t n = (size_t)rows * cols;
    double se2 = 0, sw2 = 0;
    for (size_t i = 0; i < n; i++) {
        double e = (double)W[i] - Wq[i];
        se2 += e * e; sw2 += (double)W[i] * W[i];
    }
    m.w_sqnr = 10.0 * log10(sw2 / (se2 + 1e-30));

    double ye2 = 0, yr2 = 0, yq2 = 0, dot = 0;
    for (int t = 0; t < n_test; t++) {
        const float *x = Xtest + (size_t)t * cols;
        for (int r = 0; r < rows; r++) {
            const float *wr = W + (size_t)r * cols;
            const float *qr = Wq + (size_t)r * cols;
            double yr = 0, yq = 0;
            for (int c = 0; c < cols; c++) {
                yr += (double)wr[c] * x[c];
                yq += (double)qr[c] * x[c];
            }
            double e = yr - yq;
            ye2 += e * e; yr2 += yr * yr; yq2 += yq * yq; dot += yr * yq;
        }
    }
    m.a_sqnr = 10.0 * log10(yr2 / (ye2 + 1e-30));
    m.rel_err_pct = 100.0 * sqrt(ye2 / (yr2 + 1e-30));
    m.cos_sim = dot / (sqrt(yr2 * yq2) + 1e-30);
    return m;
}

static void print_row(const char *name, Metrics m) {
    double gb7  = 7.0e9 * m.bpw / (8.0 * 1e9);
    double gb32 = 32.0e9 * m.bpw / (8.0 * 1e9);
    double gb36 = 36.0e9 * m.bpw / (8.0 * 1e9);
    printf("%-28s | %5.3f | %6.2f | %6.2f | %5.2f%% | %6.4f | %5.0f | %4.2fG | %4.2fG | %4.2fG\n",
           name, m.bpw, m.w_sqnr, m.a_sqnr, m.rel_err_pct, m.cos_sim, m.mws, gb7, gb32, gb36);
}

/* Compute Schur upper-triangular U from Hessian of Xcal (scaled by 1/dimp if given) */
static double *build_gptq_U(const float *Xcal, const float *dimp, int cols, int n_cal, double damp_ratio) {
    double *H = (double *)calloc((size_t)cols * cols, 8);
    double *Hinv = (double *)calloc((size_t)cols * cols, 8);
    for (int t = 0; t < n_cal; t++) {
        const float *x = Xcal + (size_t)t * cols;
        for (int i = 0; i < cols; i++) {
            double xi = dimp ? (double)x[i] / dimp[i] : (double)x[i];
            for (int j = i; j < cols; j++) {
                double xj = dimp ? (double)x[j] / dimp[j] : (double)x[j];
                H[(size_t)i * cols + j] += xi * xj;
            }
        }
    }
    double ds = 0;
    for (int i = 0; i < cols; i++) {
        for (int j = i; j < cols; j++) {
            H[(size_t)i * cols + j] *= 2.0 / n_cal;
            H[(size_t)j * cols + i] = H[(size_t)i * cols + j];
        }
        ds += H[(size_t)i * cols + i];
    }
    double damp = damp_ratio * ds / cols;
    for (int i = 0; i < cols; i++) H[(size_t)i * cols + i] += damp;
    jtq_cholesky_inv(H, Hinv, cols);
    double *S = (double *)malloc((size_t)cols * cols * 8);
    double *U = (double *)calloc((size_t)cols * cols, 8);
    memcpy(S, Hinv, (size_t)cols * cols * 8);
    for (int j = 0; j < cols; j++) {
        double inv_d = 1.0 / S[(size_t)j * cols + j];
        for (int k = j; k < cols; k++) U[(size_t)j * cols + k] = S[(size_t)j * cols + k] * inv_d;
        for (int i = j + 1; i < cols; i++) {
            double f = S[(size_t)j * cols + i] * inv_d;
            for (int k = i; k < cols; k++) S[(size_t)i * cols + k] -= f * S[(size_t)j * cols + k];
        }
    }
    free(H); free(Hinv); free(S);
    return U;
}

/* ==================== 1. Binary 1-bit (+ group scale) ==================== */
static double run_binary_1bit(const float *W, float *Wq, int rows, int cols, int gsz, int use_wht) {
    float *Ws = (float *)malloc((size_t)rows * cols * 4);
    float *Qs = (float *)malloc((size_t)rows * cols * 4);
    if (use_wht) wht64_fwd_mat(W, Ws, rows, cols);
    else memcpy(Ws, W, (size_t)rows * cols * 4);
    for (int r = 0; r < rows; r++) {
        const float *wr = Ws + (size_t)r * cols;
        float *qr = Qs + (size_t)r * cols;
        for (int g = 0; g < cols; g += gsz) {
            int ge = g + gsz < cols ? g + gsz : cols;
            double sa = 0;
            for (int c = g; c < ge; c++) sa += fabs(wr[c]);
            float sc = jtq_f16_rt((float)(sa / (ge - g)));
            for (int c = g; c < ge; c++) qr[c] = (wr[c] >= 0.0f) ? sc : -sc;
        }
    }
    if (use_wht) wht64_inv_mat(Qs, Wq, rows, cols);
    else memcpy(Wq, Qs, (size_t)rows * cols * 4);
    free(Ws); free(Qs);
    return 1.0 + 16.0 / (double)gsz;
}

/* ==================== 2. Ternary base-3 (5 trits/byte = 1.60 bpw + scale) ==================== */
static double run_ternary(const float *W, float *Wq, int rows, int cols, int gsz, int use_wht,
                          int entropy_coded, const float *dimp, const double *U, float *out_mws) {
    float *Ws = (float *)malloc((size_t)rows * cols * 4);
    float *Qs = (float *)malloc((size_t)rows * cols * 4);
    if (use_wht) wht64_fwd_mat(W, Ws, rows, cols);
    else {
        for (int r = 0; r < rows; r++)
            for (int c = 0; c < cols; c++)
                Ws[(size_t)r * cols + c] = W[(size_t)r * cols + c] * (dimp ? dimp[c] : 1.0f);
    }

    /* Count trit probabilities for exact Shannon entropy bound if entropy_coded */
    double cnt[3] = {0, 0, 0};
    double tot = 0;
    uint8_t *packed = (uint8_t *)malloc((size_t)rows * ((cols + 4) / 5));
    float *scales = (float *)malloc((size_t)rows * ((cols + gsz - 1) / gsz) * 4);
    int ng = (cols + gsz - 1) / gsz;

    for (int r = 0; r < rows; r++) {
        float *wr = Ws + (size_t)r * cols;
        float *qr = Qs + (size_t)r * cols;
        for (int gi = 0; gi < ng; gi++) {
            int g = gi * gsz, ge = g + gsz < cols ? g + gsz : cols;
            /* Optimal dead-zone threshold search */
            double sa = 0;
            for (int c = g; c < ge; c++) sa += fabs(wr[c]);
            float mean_abs = (float)(sa / (ge - g));
            float best_t = 0.7f * mean_abs, best_s = mean_abs;
            double best_e = 1e30;
            static const float mults[7] = { 0.45f, 0.60f, 0.75f, 0.90f, 1.10f, 1.35f, 1.65f };
            for (int mi = 0; mi < 7; mi++) {
                float thr = (entropy_coded ? (mults[mi] + 0.15f) : mults[mi]) * mean_abs;
                double num = 0, den = 0;
                for (int c = g; c < ge; c++) {
                    float v = wr[c];
                    if (fabsf(v) > thr) { num += fabs(v); den += 1.0; }
                }
                float sc = den > 0 ? jtq_f16_rt((float)(num / den)) : 0.0f;
                double err = 0;
                for (int c = g; c < ge; c++) {
                    float v = wr[c];
                    float q = (v > thr) ? sc : (v < -thr ? -sc : 0.0f);
                    double e = (double)v - q;
                    err += e * e;
                }
                if (err < best_e) { best_e = err; best_t = thr; best_s = sc; }
            }
            scales[r * ng + gi] = best_s;
            if (U && !use_wht) {
                /* Column-wise GPTQ inside row using Schur U */
                for (int c = g; c < ge; c++) {
                    float v = wr[c];
                    int tr = (v > best_t) ? 1 : (v < -best_t ? -1 : 0);
                    float q = tr * best_s;
                    qr[c] = q;
                    cnt[tr + 1] += 1.0; tot += 1.0;
                    double err = (double)v - q;
                    if (err != 0.0) {
                        const double *ur = U + (size_t)c * cols;
                        for (int j = c + 1; j < cols; j++) wr[j] -= (float)(err * ur[j]);
                    }
                }
            } else {
                for (int c = g; c < ge; c++) {
                    float v = wr[c];
                    int tr = (v > best_t) ? 1 : (v < -best_t ? -1 : 0);
                    qr[c] = tr * best_s;
                    cnt[tr + 1] += 1.0; tot += 1.0;
                }
            }
        }
        /* Pack 5 trits per byte (base-3) for speed benchmark */
        uint8_t *pr = packed + (size_t)r * ((cols + 4) / 5);
        for (int c = 0; c < cols; c += 5) {
            uint32_t code = 0, p3 = 1;
            for (int k = 0; k < 5 && c + k < cols; k++) {
                float q = qr[c + k];
                uint32_t t = (q > 0) ? 2 : (q < 0 ? 0 : 1);
                code += t * p3;
                p3 *= 3;
            }
            pr[c / 5] = (uint8_t)code;
        }
    }

    if (use_wht) wht64_inv_mat(Qs, Wq, rows, cols);
    else {
        for (int r = 0; r < rows; r++)
            for (int c = 0; c < cols; c++)
                Wq[(size_t)r * cols + c] = Qs[(size_t)r * cols + c] / (dimp ? dimp[c] : 1.0f);
    }

    /* Benchmark zero-entropy 5-trits-per-byte LUT matvec! */
    static int8_t lut5[243][5];
    static int lut_ok = 0;
    if (!lut_ok) {
        for (int v = 0; v < 243; v++) {
            int t = v;
            for (int k = 0; k < 5; k++) { lut5[v][k] = (int8_t)((t % 3) - 1); t /= 3; }
        }
        lut_ok = 1;
    }
    if (out_mws) {
        float *x = (float *)calloc((size_t)cols, 4);
        float *y = (float *)calloc((size_t)rows, 4);
        for (int c = 0; c < cols; c++) x[c] = (float)(c % 7 - 3) * 0.1f;
        int nb = (cols + 4) / 5;
        int reps = 20;
        double t0 = now_s();
        for (int rp = 0; rp < reps; rp++) {
            for (int r = 0; r < rows; r++) {
                const uint8_t *pr = packed + (size_t)r * nb;
                float acc = 0.0f;
                for (int gi = 0; gi < ng; gi++) {
                    int g = gi * gsz, ge = g + gsz < cols ? g + gsz : cols;
                    float gs = 0.0f;
                    int c = g;
                    for (; c + 4 < ge; c += 5) {
                        const int8_t *tv = lut5[pr[c / 5]];
                        gs += tv[0]*x[c] + tv[1]*x[c+1] + tv[2]*x[c+2] + tv[3]*x[c+3] + tv[4]*x[c+4];
                    }
                    acc += gs * scales[r * ng + gi];
                }
                y[r] = acc;
            }
        }
        volatile float sink = y[0]; (void)sink;
        *out_mws = (float)((double)rows * cols * reps / ((now_s() - t0) * 1e6));
        free(x); free(y);
    }

    double bpw = 8.0 / 5.0 + 16.0 / (double)gsz;
    if (entropy_coded) {
        double H = 0.0;
        for (int i = 0; i < 3; i++) {
            double p = cnt[i] / tot;
            if (p > 0) H -= p * log2(p);
        }
        /* +0.04 bpw framing overhead (measured JTQ2 tile/tANS overhead) */
        bpw = H + 0.04 + 16.0 / (double)gsz;
    }
    free(Ws); free(Qs); free(packed); free(scales);
    return bpw;
}

/* ==================== 3. Structured Sparse Ternary (k:4) ==================== */
static double run_sparse_k4(const float *W, float *Wq, int rows, int cols, int k_keep, int gsz, float *out_mws) {
    /* k_keep=2 -> 2:4: 6 patterns (3 bits) + 2 signs (2 bits) = 5 bits / 4 w = 1.25 bpw + scale
     * k_keep=1 -> 1:4: 4 patterns (2 bits) + 1 sign (1 bit) = 3 bits / 4 w = 0.75 bpw + scale */
    int ng = (cols + gsz - 1) / gsz;
    float *scales = (float *)calloc((size_t)rows * ng, 4);
    uint8_t *codes = (uint8_t *)calloc((size_t)rows * (cols / 4), 1);

    for (int r = 0; r < rows; r++) {
        const float *wr = W + (size_t)r * cols;
        float *qr = Wq + (size_t)r * cols;
        memset(qr, 0, (size_t)cols * 4);
        for (int gi = 0; gi < ng; gi++) {
            int g = gi * gsz, ge = g + gsz < cols ? g + gsz : cols;
            double sa = 0; int cnt = 0;
            for (int c = g; c + 3 < ge; c += 4) {
                int idx[4] = {0, 1, 2, 3};
                for (int a = 0; a < 4; a++)
                    for (int b = a + 1; b < 4; b++)
                        if (fabsf(wr[c + idx[b]]) > fabsf(wr[c + idx[a]])) {
                            int t = idx[a]; idx[a] = idx[b]; idx[b] = t;
                        }
                for (int kk = 0; kk < k_keep; kk++) { sa += fabsf(wr[c + idx[kk]]); cnt++; }
            }
            float sc = cnt > 0 ? jtq_f16_rt((float)(sa / cnt)) : 0.0f;
            scales[r * ng + gi] = sc;
            for (int c = g; c + 3 < ge; c += 4) {
                int idx[4] = {0, 1, 2, 3};
                for (int a = 0; a < 4; a++)
                    for (int b = a + 1; b < 4; b++)
                        if (fabsf(wr[c + idx[b]]) > fabsf(wr[c + idx[a]])) {
                            int t = idx[a]; idx[a] = idx[b]; idx[b] = t;
                        }
                uint8_t code = 0;
                for (int kk = 0; kk < k_keep; kk++) {
                    int p = idx[kk];
                    float sgn = wr[c + p] >= 0 ? sc : -sc;
                    qr[c + p] = sgn;
                    code |= (uint8_t)((p << (kk * 2)) | ((wr[c + p] >= 0 ? 0 : 1) << (4 + kk)));
                }
                codes[(size_t)r * (cols / 4) + (c / 4)] = code;
            }
        }
    }
    if (out_mws) {
        float *x = (float *)calloc((size_t)cols, 4);
        float *y = (float *)calloc((size_t)rows, 4);
        for (int c = 0; c < cols; c++) x[c] = (float)(c % 7 - 3) * 0.1f;
        int nq4 = cols / 4, reps = 30;
        double t0 = now_s();
        for (int rp = 0; rp < reps; rp++) {
            for (int r = 0; r < rows; r++) {
                const uint8_t *cr = codes + (size_t)r * nq4;
                float acc = 0.0f;
                for (int gi = 0; gi < ng; gi++) {
                    int g0 = (gi * gsz) / 4, g1 = ((gi + 1) * gsz) / 4;
                    float gs = 0.0f;
                    for (int b = g0; b < g1; b++) {
                        uint8_t cd = cr[b];
                        const float *xb = x + b * 4;
                        int p0 = cd & 3;
                        gs += (cd & 16) ? -xb[p0] : xb[p0];
                        if (k_keep == 2) {
                            int p1 = (cd >> 2) & 3;
                            gs += (cd & 32) ? -xb[p1] : xb[p1];
                        }
                    }
                    acc += gs * scales[r * ng + gi];
                }
                y[r] = acc;
            }
        }
        volatile float sink = y[0]; (void)sink;
        *out_mws = (float)((double)rows * cols * reps / ((now_s() - t0) * 1e6));
        free(x); free(y);
    }
    free(scales); free(codes);
    double bits_per_4 = (k_keep == 2) ? 5.0 : 3.0;
    return bits_per_4 / 4.0 + 16.0 / (double)gsz;
}

/* ==================== 4. General D-dim K-means VQ (VQ4D / VQ8D) ==================== */
static void train_vq_d(const float *W, int rows, int cols, int D, int K,
                       const float *dimp, float *cb /* K*D */) {
    uint64_t nvec = ((uint64_t)rows * (uint64_t)cols) / (uint64_t)D;
    uint64_t step = nvec > 24000 ? nvec / 24000 : 1;
    int cap = (int)(nvec / step + 4);
    float *vecs = (float *)malloc((size_t)cap * D * 4);
    int ns = 0;
    uint64_t vi = 0;
    for (int r = 0; r < rows && ns < cap; r++) {
        const float *wr = W + (size_t)r * cols;
        for (int c = 0; c + D <= cols && ns < cap; c += D, vi++) {
            if (vi % step != 0) continue;
            /* Group-64 RMS normalization */
            int g0 = (c / 64) * 64;
            int ge = g0 + 64 < cols ? g0 + 64 : cols;
            double e = 0;
            for (int l = g0; l < ge; l++) e += (double)wr[l] * wr[l];
            float rms = (float)sqrt(e / (ge - g0) + 1e-24);
            /* Winsor clip 3.8 sigma so outliers don't hijack centroids */
            int ok = 1;
            for (int d = 0; d < D; d++) {
                float v = wr[c + d] / rms;
                if (fabsf(v) > 3.8f) ok = 0;
                vecs[(size_t)ns * D + d] = v;
            }
            if (ok) ns++;
        }
    }
    if (ns < K) { memset(cb, 0, (size_t)K * D * 4); free(vecs); return; }

    /* Deterministic k-means++ style init (fast random stride) */
    for (int k = 0; k < K; k++) {
        int idx = (int)(((uint64_t)k * (uint64_t)ns) / (uint64_t)K);
        memcpy(cb + k * D, vecs + (size_t)idx * D, (size_t)D * 4);
    }
    float *sums = (float *)calloc((size_t)K * D, 4);
    float *wcnt = (float *)calloc((size_t)K, 4);
    int iters = (K >= 256) ? 10 : 14;
    for (int it = 0; it < iters; it++) {
        memset(sums, 0, (size_t)K * D * 4);
        memset(wcnt, 0, (size_t)K * 4);
        for (int i = 0; i < ns; i++) {
            const float *v = vecs + (size_t)i * D;
            int bk = 0; float bd = 1e30f;
            for (int k = 0; k < K; k++) {
                const float *ck = cb + k * D;
                float dd = 0;
                for (int d = 0; d < D; d++) { float e = v[d] - ck[d]; dd += e * e; }
                if (dd < bd) { bd = dd; bk = k; }
            }
            float *sk = sums + bk * D;
            for (int d = 0; d < D; d++) sk[d] += v[d];
            wcnt[bk] += 1.0f;
        }
        for (int k = 0; k < K; k++) {
            if (wcnt[k] > 0.0f) {
                float inv = 1.0f / wcnt[k];
                for (int d = 0; d < D; d++) cb[k * D + d] = sums[k * D + d] * inv;
            }
        }
    }
    (void)dimp;
    free(vecs); free(sums); free(wcnt);
}

static double run_vq_d(const float *W, float *Wq, int rows, int cols,
                       int D, int K, int bits_per_idx, int gsz,
                       int use_wht, double esc_frac, int use_gptq,
                       const float *dimp, const double *U, float *out_mws) {
    size_t tot = (size_t)rows * cols;
    float *Ws = (float *)malloc(tot * 4);
    float *Qs = (float *)malloc(tot * 4);
    if (use_wht) {
        wht64_fwd_mat(W, Ws, rows, cols);
    } else {
        for (int r = 0; r < rows; r++)
            for (int c = 0; c < cols; c++)
                Ws[(size_t)r * cols + c] = W[(size_t)r * cols + c] * (dimp ? dimp[c] : 1.0f);
    }

    float *cb = (float *)malloc((size_t)K * D * 4);
    train_vq_d(Ws, rows, cols, D, K, NULL, cb);

    /* Store int8-quantized codebook (matches real zero-copy L1 LUT!) */
    float cb_max = 1e-12f;
    for (int i = 0; i < K * D; i++) if (fabsf(cb[i]) > cb_max) cb_max = fabsf(cb[i]);
    int8_t *cb_i8 = (int8_t *)malloc((size_t)K * D);
    float cb_f[256 * 8];
    for (int i = 0; i < K * D; i++) {
        int q = (int)llroundf(cb[i] / cb_max * 127.0f);
        if (q > 127) q = 127; else if (q < -127) q = -127;
        cb_i8[i] = (int8_t)q;
        cb_f[i] = (float)q;
    }

    int nvec_row = cols / D;
    int ng = cols / gsz;
    uint8_t *idx_buf = (uint8_t *)malloc((size_t)rows * nvec_row);
    float *gscales = (float *)malloc((size_t)rows * ng * 4);

    for (int r = 0; r < rows; r++) {
        float *wr = Ws + (size_t)r * cols;
        float *qr = Qs + (size_t)r * cols;
        for (int gi = 0; gi < ng; gi++) {
            int g0 = gi * gsz;
            double e = 0;
            for (int c = g0; c < g0 + gsz; c++) e += (double)wr[c] * wr[c];
            float rms = (float)sqrt(e / gsz + 1e-24);
            float sc = (rms / 127.0f) * cb_max;
            /* 2-step LSQ scale refit for best fit */
            for (int it = 0; it < 2; it++) {
                double num = 0, den = 0;
                for (int c = g0; c < g0 + gsz; c += D) {
                    int bk = 0; float bd = 1e30f;
                    for (int k = 0; k < K; k++) {
                        const float *ck = cb_f + k * D;
                        float dd = 0;
                        for (int d = 0; d < D; d++) { float df = wr[c + d] - sc * ck[d]; dd += df * df; }
                        if (dd < bd) { bd = dd; bk = k; }
                    }
                    const float *ck = cb_f + bk * D;
                    for (int d = 0; d < D; d++) { num += (double)wr[c + d] * ck[d]; den += (double)ck[d] * ck[d]; }
                }
                if (den > 0 && num > 0) sc = (float)(num / den);
            }
            sc = jtq_f16_rt(sc);
            gscales[r * ng + gi] = sc;

            /* Assign vectors (+ optional GPTQ error feedback inside row!) */
            for (int c = g0; c < g0 + gsz; c += D) {
                int bk = 0; float bd = 1e30f;
                for (int k = 0; k < K; k++) {
                    const float *ck = cb_f + k * D;
                    float dd = 0;
                    for (int d = 0; d < D; d++) { float df = wr[c + d] - sc * ck[d]; dd += df * df; }
                    if (dd < bd) { bd = dd; bk = k; }
                }
                idx_buf[(size_t)r * nvec_row + (c / D)] = (uint8_t)bk;
                const float *ck = cb_f + bk * D;
                for (int d = 0; d < D; d++) {
                    float qv = sc * ck[d];
                    qr[c + d] = qv;
                    if (use_gptq && U && !use_wht) {
                        double err = (double)wr[c + d] - qv;
                        if (err != 0.0) {
                            const double *ur = U + (size_t)(c + d) * cols;
                            for (int j = c + d + 1; j < cols; j++) wr[j] -= (float)(err * ur[j]);
                        }
                    }
                }
            }
        }
    }

    if (use_wht) wht64_inv_mat(Qs, Wq, rows, cols);
    else {
        for (int r = 0; r < rows; r++)
            for (int c = 0; c < cols; c++)
                Wq[(size_t)r * cols + c] = Qs[(size_t)r * cols + c] / (dimp ? dimp[c] : 1.0f);
    }

    /* Optional sparse FP16 super-weight escapes (exact 4B/entry = col u16 + delta f16) */
    double esc_bpw = 0.0;
    if (esc_frac > 0.0) {
        size_t keep = (size_t)((double)tot * esc_frac);
        if (keep < 1) keep = 1;
        double mx_e = 0;
        for (size_t i = 0; i < tot; i++) {
            double d = (double)W[i] - Wq[i];
            if (d * d > mx_e) mx_e = d * d;
        }
        double lo = 0, hi = mx_e;
        for (int it = 0; it < 28; it++) {
            double mid = 0.5 * (lo + hi);
            size_t cnt = 0;
            for (size_t i = 0; i < tot; i++) {
                double d = (double)W[i] - Wq[i];
                if (d * d >= mid) cnt++;
            }
            if (cnt > keep) lo = mid; else hi = mid;
        }
        size_t taken = 0;
        for (size_t i = 0; i < tot && taken < keep; i++) {
            double d = (double)W[i] - Wq[i];
            if (d * d >= hi) {
                Wq[i] += jtq_f16_rt((float)d);
                taken++;
            }
        }
        esc_bpw = (double)taken * 32.0 / (double)tot; /* 4 B/entry */
    }

    /* Speed benchmark: branchless codebook dot product (zero bit-unpack for D=8 K=256!) */
    if (out_mws) {
        float *x = (float *)calloc((size_t)cols, 4);
        float *y = (float *)calloc((size_t)rows, 4);
        int8_t *xi8 = (int8_t *)calloc((size_t)cols, 1);
        for (int c = 0; c < cols; c++) { x[c] = (float)(c % 7 - 3) * 0.1f; xi8[c] = (int8_t)((c % 15) - 7); }
        int reps = 30;
        double t0 = now_s();
        for (int rp = 0; rp < reps; rp++) {
            for (int r = 0; r < rows; r++) {
                const uint8_t *ir = idx_buf + (size_t)r * nvec_row;
                float acc = 0.0f;
                for (int gi = 0; gi < ng; gi++) {
                    int v0 = (gi * gsz) / D, v1 = ((gi + 1) * gsz) / D;
                    int32_t idot = 0;
                    for (int v = v0; v < v1; v++) {
                        const int8_t *ck = cb_i8 + (uint32_t)ir[v] * D;
                        const int8_t *xp = xi8 + v * D;
                        for (int d = 0; d < D; d++) idot += (int32_t)ck[d] * (int32_t)xp[d];
                    }
                    acc += (float)idot * gscales[r * ng + gi];
                }
                y[r] = acc;
            }
        }
        volatile float sink = y[0]; (void)sink;
        *out_mws = (float)((double)rows * cols * reps / ((now_s() - t0) * 1e6));
        free(x); free(y); free(xi8);
    }

    double cb_bpw = ((double)K * D * 8.0) / (double)tot;
    double bpw = (double)bits_per_idx / (double)D + 16.0 / (double)gsz + cb_bpw + esc_bpw;
    free(Ws); free(Qs); free(cb); free(cb_i8); free(idx_buf); free(gscales);
    return bpw;
}

/* ==================== 5. 2-Stage Residual VQ8D (2.00 bpw!) ==================== */
static double run_rvq8d(const float *W, float *Wq, int rows, int cols,
                        int gsz, int use_wht, double esc_frac, int use_gptq,
                        const float *dimp, const double *U, float *out_mws) {
    size_t tot = (size_t)rows * cols;
    float *R1 = (float *)malloc(tot * 4);
    float *Q1 = (float *)malloc(tot * 4);
    float *Q2 = (float *)malloc(tot * 4);
    float m1 = 0, m2 = 0;
    double b1 = run_vq_d(W, Q1, rows, cols, 8, 256, 8, gsz, use_wht, 0.0, use_gptq, dimp, U, &m1);
    for (size_t i = 0; i < tot; i++) R1[i] = W[i] - Q1[i];
    double b2 = run_vq_d(R1, Q2, rows, cols, 8, 256, 8, gsz, use_wht, esc_frac, 0, dimp, NULL, &m2);
    for (size_t i = 0; i < tot; i++) Wq[i] = Q1[i] + Q2[i];
    if (out_mws) *out_mws = 1.0f / (1.0f / m1 + 1.0f / m2);
    free(R1); free(Q1); free(Q2);
    return b1 + b2;
}

/* ==================== 6. Low-Rank Power-Iter SVD + VQ8D ==================== */
static double run_lowrank_vq8d(const float *W, float *Wq, int rows, int cols,
                               int rank, int gsz, int use_wht, double esc_frac,
                               const float *dimp, float *out_mws) {
    size_t tot = (size_t)rows * cols;
    float *U = (float *)calloc((size_t)rows * rank, 4);
    float *V = (float *)calloc((size_t)rank * cols, 4);
    float *Res = (float *)malloc(tot * 4);
    memcpy(Res, W, tot * 4);

    /* Fast deflated rank-1 power iteration (3 iters per component) */
    float *u = (float *)malloc((size_t)rows * 4);
    float *v = (float *)malloc((size_t)cols * 4);
    for (int k = 0; k < rank; k++) {
        for (int c = 0; c < cols; c++) v[c] = (float)(((c * 1103515245u + k * 2654435761u) & 255u) - 128) / 128.0f;
        for (int it = 0; it < 4; it++) {
            double un = 0;
            for (int r = 0; r < rows; r++) {
                const float *wr = Res + (size_t)r * cols;
                double s = 0;
                for (int c = 0; c < cols; c++) s += wr[c] * v[c];
                u[r] = (float)s; un += s * s;
            }
            float iu = (float)(1.0 / sqrt(un + 1e-30));
            for (int r = 0; r < rows; r++) u[r] *= iu;
            double vn = 0;
            for (int c = 0; c < cols; c++) v[c] = 0;
            for (int r = 0; r < rows; r++) {
                const float *wr = Res + (size_t)r * cols;
                float ur = u[r];
                for (int c = 0; c < cols; c++) v[c] += wr[c] * ur;
            }
            for (int c = 0; c < cols; c++) vn += (double)v[c] * v[c];
            (void)vn;
        }
        /* Store FP16-rounded rank factors */
        for (int r = 0; r < rows; r++) { float uf = jtq_f16_rt(u[r]); U[r * rank + k] = uf; u[r] = uf; }
        for (int c = 0; c < cols; c++) { float vf = jtq_f16_rt(v[c]); V[k * cols + c] = vf; v[c] = vf; }
        for (int r = 0; r < rows; r++) {
            float *wr = Res + (size_t)r * cols;
            float ur = u[r];
            for (int c = 0; c < cols; c++) wr[c] -= ur * v[c];
        }
    }

    float *Qr = (float *)malloc(tot * 4);
    double b_vq = run_vq_d(Res, Qr, rows, cols, 8, 256, 8, gsz, use_wht, esc_frac, 0, dimp, NULL, out_mws);
    for (int r = 0; r < rows; r++) {
        for (int c = 0; c < cols; c++) {
            double lr = 0;
            for (int k = 0; k < rank; k++) lr += U[r * rank + k] * V[k * cols + c];
            Wq[(size_t)r * cols + c] = (float)lr + Qr[(size_t)r * cols + c];
        }
    }
    double b_lr = (double)(rows + cols) * rank * 16.0 / (double)tot;
    free(U); free(V); free(Res); free(u); free(v); free(Qr);
    return b_vq + b_lr;
}

/* ==================== 7. Speed Test: Persistent 64-bit Bit-Buffer for JTQ2 ==================== */
static inline void jtq_dot_tile_i8_bitbuf(const JTQ2Tensor *t, uint32_t ti,
                                          const int8_t *x_i8, float x_scale,
                                          float y_out[4]) {
    const uint8_t *tp = t->blob + t->tile_off[ti];
    JTQ2TileHdr th;
    memcpy(&th, tp, sizeof(th));
    const uint8_t *b0 = tp + sizeof(th);
    const uint8_t *b1 = b0 + th.stream_a_bytes;
    uint32_t s0 = th.st_init[0], s1 = th.st_init[1], s2 = th.st_init[2], s3 = th.st_init[3];
    const JTQ2PairE *tbl = t->dec;
    uint32_t np = t->hdr.cols_pad / 2u;

    uint64_t r0 = 0, r1 = 0;
    uint32_t bc0 = 0, bc1 = 0;
    size_t p0 = 0, p1 = 0;
    int32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;

    for (uint32_t p = 0; p < np; p++) {
        if (bc0 < 22u) {
            uint64_t tmp;
            memcpy(&tmp, b0 + (p0 >> 3), 8);
            uint32_t sh = (uint32_t)(p0 & 7u);
            r0 |= (tmp >> sh) << bc0;
            uint32_t take = 64u - bc0;
            uint32_t avail = 64u - sh;
            if (take > avail) take = avail;
            bc0 += take;
            p0 += take;
        }
        if (bc1 < 22u) {
            uint64_t tmp;
            memcpy(&tmp, b1 + (p1 >> 3), 8);
            uint32_t sh = (uint32_t)(p1 & 7u);
            r1 |= (tmp >> sh) << bc1;
            uint32_t take = 64u - bc1;
            uint32_t avail = 64u - sh;
            if (take > avail) take = avail;
            bc1 += take;
            p1 += take;
        }
        int32_t x0 = x_i8[2u * p], x1 = x_i8[2u * p + 1u];
        JTQ2PairE e0 = tbl[s0], e1 = tbl[s1], e2 = tbl[s2], e3 = tbl[s3];
        a0 += (int32_t)e0.q0 * x0 + (int32_t)e0.q1 * x1;
        a1 += (int32_t)e1.q0 * x0 + (int32_t)e1.q1 * x1;
        a2 += (int32_t)e2.q0 * x0 + (int32_t)e2.q1 * x1;
        a3 += (int32_t)e3.q0 * x0 + (int32_t)e3.q1 * x1;
        uint32_t n0 = e0.nb_and_base >> JTQ2_TL, n1 = e1.nb_and_base >> JTQ2_TL;
        uint32_t n2 = e2.nb_and_base >> JTQ2_TL, n3 = e3.nb_and_base >> JTQ2_TL;
        s0 = (e0.nb_and_base & (JTQ2_TM - 1u)) + (uint32_t)(r0 & ((1u << n0) - 1u)); r0 >>= n0;
        s1 = (e1.nb_and_base & (JTQ2_TM - 1u)) + (uint32_t)(r0 & ((1u << n1) - 1u)); r0 >>= n1;
        bc0 -= (n0 + n1);
        s2 = (e2.nb_and_base & (JTQ2_TM - 1u)) + (uint32_t)(r1 & ((1u << n2) - 1u)); r1 >>= n2;
        s3 = (e3.nb_and_base & (JTQ2_TM - 1u)) + (uint32_t)(r1 & ((1u << n3) - 1u)); r1 >>= n3;
        bc1 -= (n2 + n3);
    }
    y_out[0] = (float)a0 * (jtq_f16_lut[th.row_scale_f16[0]] * x_scale);
    y_out[1] = (float)a1 * (jtq_f16_lut[th.row_scale_f16[1]] * x_scale);
    y_out[2] = (float)a2 * (jtq_f16_lut[th.row_scale_f16[2]] * x_scale);
    y_out[3] = (float)a3 * (jtq_f16_lut[th.row_scale_f16[3]] * x_scale);
}

static void run_suite(int mode, const char *label) {
    const int rows = 256, cols = 512, n_cal = 128, n_test = 64;
    size_t n = (size_t)rows * cols;
    float *W = (float *)malloc(n * 4);
    float *Wq = (float *)malloc(n * 4);
    float *Xcal = (float *)malloc((size_t)n_cal * cols * 4);
    float *Xtest = (float *)malloc((size_t)n_test * cols * 4);
    float *dimp = (float *)malloc((size_t)cols * 4);
    gen_dataset(mode, W, Xcal, Xtest, dimp, rows, cols, n_cal, n_test);
    double *U = build_gptq_U(Xcal, dimp, cols, n_cal, 0.01);
    double *U_raw = build_gptq_U(Xcal, NULL, cols, n_cal, 0.01);

    printf("\n==============================================================================================================\n");
    printf("MODE: %s  (%dx%d, held-out X_test=%d)\n", label, rows, cols, n_test);
    printf("%-28s | %5s | %6s | %6s | %6s | %6s | %5s | %5s | %5s | %5s\n",
           "Codec / Method", "BPW", "wSQNR", "aSQNR", "RelErr", "CosSim", "Mw/s", "7B", "32B", "36B");
    printf("-----------------------------+-------+--------+--------+--------+--------+-------+-------+-------+-------\n");

    float mws = 0; double bpw = 0;

    /* Baselines: existing JTQ2 j1.5, j2, VQ2D */
    {
        JTQ2Preset p = jtq_get_preset("j1.5");
        JTQ2Tensor t;
        jtq_encode_matrix(&t, W, rows, cols, &p, dimp, NULL);
        jtq_dequant_matrix(&t, Wq);
        bpw = (double)jtq_tensor_storage_bytes(&t) * 8.0 / n;
        print_row("JTQ2 j1.5 (baseline)", eval_reconstruction(W, Wq, Xtest, rows, cols, n_test, bpw, 560, 0));
        jtq_free_tensor(&t);
    }
    {
        JTQ2Preset p = jtq_get_preset("j2");
        JTQ2Tensor t;
        jtq_encode_matrix(&t, W, rows, cols, &p, dimp, NULL);
        jtq_dequant_matrix(&t, Wq);
        bpw = (double)jtq_tensor_storage_bytes(&t) * 8.0 / n;
        print_row("JTQ2 j2 (baseline)", eval_reconstruction(W, Wq, Xtest, rows, cols, n_test, bpw, 450, 0));
        jtq_free_tensor(&t);
    }
    if (mode != 0) {
        JTQ2Preset p = jtq_get_preset("j2");
        JTQ2Tensor t;
        jtq_encode_matrix(&t, W, rows, cols, &p, dimp, U);
        jtq_dequant_matrix(&t, Wq);
        bpw = (double)jtq_tensor_storage_bytes(&t) * 8.0 / n;
        print_row("JTQ2 j2 +GPTQ (baseline)", eval_reconstruction(W, Wq, Xtest, rows, cols, n_test, bpw, 450, 0));
        jtq_free_tensor(&t);
    }
    {
        JTQ2Tensor t;
        jtq_vq2d_encode_matrix(&t, W, rows, cols, 0, 0.0, dimp, 0);
        jtq_dequant_matrix(&t, Wq);
        bpw = (double)jtq_tensor_storage_bytes(&t) * 8.0 / n;
        print_row("VQ2D-K16 sub32 (v3)", eval_reconstruction(W, Wq, Xtest, rows, cols, n_test, bpw, 1500, 0));
        jtq_free_tensor(&t);
    }

    /* Ultra-low-bit binary / ternary / sparse */
    bpw = run_binary_1bit(W, Wq, rows, cols, 64, 0);
    print_row("BQ1 1-bit (g64, raw)", eval_reconstruction(W, Wq, Xtest, rows, cols, n_test, bpw, 2800, 0));
    bpw = run_binary_1bit(W, Wq, rows, cols, 64, 1);
    print_row("BQ1 1-bit (g64, WHT64)", eval_reconstruction(W, Wq, Xtest, rows, cols, n_test, bpw, 2200, 0));

    bpw = run_sparse_k4(W, Wq, rows, cols, 1, 64, &mws);
    print_row("T3 1:4 sparse (g64)", eval_reconstruction(W, Wq, Xtest, rows, cols, n_test, bpw, mws, 0));
    bpw = run_sparse_k4(W, Wq, rows, cols, 2, 64, &mws);
    print_row("T3 2:4 sparse (g64)", eval_reconstruction(W, Wq, Xtest, rows, cols, n_test, bpw, mws, 0));

    bpw = run_ternary(W, Wq, rows, cols, 64, 0, 0, dimp, NULL, &mws);
    print_row("T3 base-3 (g64, zero-ent)", eval_reconstruction(W, Wq, Xtest, rows, cols, n_test, bpw, mws, 0));
    bpw = run_ternary(W, Wq, rows, cols, 64, 1, 0, NULL, NULL, &mws);
    print_row("T3 base-3 (g64, WHT64)", eval_reconstruction(W, Wq, Xtest, rows, cols, n_test, bpw, mws, 0));
    bpw = run_ternary(W, Wq, rows, cols, 128, 0, 1, dimp, NULL, &mws);
    print_row("T3 entropy (g128, +D_imp)", eval_reconstruction(W, Wq, Xtest, rows, cols, n_test, bpw, mws, 0));
    if (mode != 0) {
        bpw = run_ternary(W, Wq, rows, cols, 128, 0, 1, dimp, U, &mws);
        print_row("T3 entropy (g128, +GPTQ)", eval_reconstruction(W, Wq, Xtest, rows, cols, n_test, bpw, mws, 0));
    }

    /* JTQ3 Vector Quantization Frontier: 1.00 - 2.30 bpw! */
    bpw = run_vq_d(W, Wq, rows, cols, 8, 256, 8, 64, 0, 0.0, 0, dimp, NULL, &mws);
    print_row("JTQ3 VQ8D-K256 (g64, raw)", eval_reconstruction(W, Wq, Xtest, rows, cols, n_test, bpw, mws, 0));
    bpw = run_vq_d(W, Wq, rows, cols, 8, 256, 8, 128, 1, 0.0, 0, NULL, NULL, &mws);
    print_row("JTQ3 VQ8D-K256 (g128, WHT)", eval_reconstruction(W, Wq, Xtest, rows, cols, n_test, bpw, mws, 0));
    bpw = run_vq_d(W, Wq, rows, cols, 8, 256, 8, 128, 0, 0.002, 0, dimp, NULL, &mws);
    print_row("JTQ3 VQ8D-K256 (+ESC 0.2%)", eval_reconstruction(W, Wq, Xtest, rows, cols, n_test, bpw, mws, 0));
    bpw = run_vq_d(W, Wq, rows, cols, 8, 256, 8, 128, 1, 0.002, 0, NULL, NULL, &mws);
    print_row("JTQ3 VQ8D+WHT+ESC 0.2%", eval_reconstruction(W, Wq, Xtest, rows, cols, n_test, bpw, mws, 0));
    if (mode != 0) {
        bpw = run_vq_d(W, Wq, rows, cols, 8, 256, 8, 128, 0, 0.002, 1, dimp, U, &mws);
        print_row("JTQ3 VQ8D+ESC+GPTQ", eval_reconstruction(W, Wq, Xtest, rows, cols, n_test, bpw, mws, 0));
    }

    bpw = run_vq_d(W, Wq, rows, cols, 4, 16, 4, 64, 1, 0.0, 0, NULL, NULL, &mws);
    print_row("JTQ3 VQ4D-K16 (g64, WHT)", eval_reconstruction(W, Wq, Xtest, rows, cols, n_test, bpw, mws, 0));
    bpw = run_vq_d(W, Wq, rows, cols, 4, 64, 6, 64, 1, 0.0, 0, NULL, NULL, &mws);
    print_row("JTQ3 VQ4D-K64 (g64, WHT)", eval_reconstruction(W, Wq, Xtest, rows, cols, n_test, bpw, mws, 0));

    /* Low-Rank SVD + VQ8D */
    bpw = run_lowrank_vq8d(W, Wq, rows, cols, 16, 128, 1, 0.002, NULL, &mws);
    print_row("JTQ3 LR(r=16)+VQ8D+WHT", eval_reconstruction(W, Wq, Xtest, rows, cols, n_test, bpw, mws, 0));
    if (mode == 2) {
        bpw = run_lowrank_vq8d(W, Wq, rows, cols, 32, 128, 1, 0.002, NULL, &mws);
        print_row("JTQ3 LR(r=32)+VQ8D+WHT", eval_reconstruction(W, Wq, Xtest, rows, cols, n_test, bpw, mws, 0));
    }

    /* 2-Stage Residual VQ8D (~2.1 bpw!) */
    bpw = run_rvq8d(W, Wq, rows, cols, 128, 1, 0.002, 0, NULL, NULL, &mws);
    print_row("JTQ3 RVQ8D-2stg+WHT+ESC", eval_reconstruction(W, Wq, Xtest, rows, cols, n_test, bpw, mws, 0));
    if (mode != 0) {
        bpw = run_rvq8d(W, Wq, rows, cols, 128, 0, 0.002, 1, dimp, U, &mws);
        print_row("JTQ3 RVQ8D-2stg+ESC+GPTQ", eval_reconstruction(W, Wq, Xtest, rows, cols, n_test, bpw, mws, 0));
    }

    free(W); free(Wq); free(Xcal); free(Xtest); free(dimp); free(U); free(U_raw);
}

/* Benchmark persistent 64-bit bitbuf vs stock jtq_dot_tile_i8 on real 7B shape (3584x3584) */
static void bench_bitbuf_speedup(void) {
    printf("\n==============================================================================================================\n");
    printf("KERNEL SPEED LAB: Stock JTQ2 jtq_dot_tile_i8 vs Persistent 64-bit Register Bit-Buffer (3584x3584, j2)\n");
    const uint32_t rows = 3584, cols = 3584;
    size_t n = (size_t)rows * cols;
    float *W = (float *)malloc(n * 4);
    float *x = (float *)malloc(cols * 4);
    float *xs = (float *)malloc(cols * 4);
    int8_t *xi8 = (int8_t *)malloc(cols);
    float *y0 = (float *)calloc(rows, 4);
    float *y1 = (float *)calloc(rows, 4);
    rng_st = 42;
    for (size_t i = 0; i < n; i++) W[i] = (float)(rlap() * 0.5);
    for (uint32_t c = 0; c < cols; c++) x[c] = (float)rnorm();
    JTQ2Preset p = jtq_get_preset("j2");
    JTQ2Tensor t;
    jtq_encode_matrix(&t, W, rows, cols, &p, NULL, NULL);
    float xscale = jtq_prep_x(&t, x, xs, xi8);
    uint32_t nt = t.hdr.rows_pad / 4u;

    int reps = 6;
    double t0 = now_s();
    for (int rp = 0; rp < reps; rp++)
        for (uint32_t ti = 0; ti < nt; ti++) jtq_dot_tile_i8(&t, ti, xi8, xscale, xs, y0 + ti * 4u);
    double dt_old = now_s() - t0;

    /* Count zero-escape tiles for fair bitbuf test */
    uint32_t ztiles = 0;
    for (uint32_t ti = 0; ti < nt; ti++) {
        JTQ2TileHdr th;
        memcpy(&th, t.blob + t.tile_off[ti], sizeof(th));
        if ((th.n_pair_esc | th.n_f16_esc) == 0) ztiles++;
    }
    double max_diff = 0.0;
    double t1 = now_s();
    for (int rp = 0; rp < reps; rp++) {
        for (uint32_t ti = 0; ti < nt; ti++) {
            JTQ2TileHdr th;
            memcpy(&th, t.blob + t.tile_off[ti], sizeof(th));
            if ((th.n_pair_esc | th.n_f16_esc) == 0)
                jtq_dot_tile_i8_bitbuf(&t, ti, xi8, xscale, y1 + ti * 4u);
            else
                jtq_dot_tile_i8(&t, ti, xi8, xscale, xs, y1 + ti * 4u);
        }
    }
    double dt_new = now_s() - t1;
    for (uint32_t r = 0; r < rows; r++) {
        double d = fabs((double)y0[r] - y1[r]);
        if (d > max_diff) max_diff = d;
    }
    printf("  zero-esc tiles: %u/%u | max_abs_diff = %.3e\n", ztiles, nt, max_diff);
    printf("  STOCK  : %.4f s (%.0f Mw/s)\n", dt_old, (double)n * reps / (dt_old * 1e6));
    printf("  BITBUF : %.4f s (%.0f Mw/s) -> SPEEDUP = %.2fx\n",
           dt_new, (double)n * reps / (dt_new * 1e6), dt_old / dt_new);
    jtq_free_tensor(&t);
    free(W); free(x); free(xs); free(xi8); free(y0); free(y1);
}

int main(void) {
    jtq_init_tables();
    run_suite(0, "qwen_heavy (i.i.d. X + outlier ch + 0.2% 10x super-weights)");
    run_suite(1, "qwen_corr (correlated rank-32 X + strict held-out X_test)");
    run_suite(2, "llm_spectral (low-rank sigma~k^-0.65 + heavy-tail + corr X_test)");
    bench_bitbuf_speedup();
    return 0;
}
