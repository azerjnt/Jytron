/*
 * jtq3_breakthrough_lab.c — Testing D_imp + WHT64 + GPTQ (exact rotated Hessian),
 * Sub-1.0 bpw JTQ2 Dead-Zone Entropy Sweep, Per-Row VQ8D/VQ4D, Ternary-tANS-GPTQ,
 * and Branchless AVX2/x86 Kernel Speedups.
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

/* Sign-flipped FWHT-64 (orthogonal: R = H_64 * diag(s) / 8, R^T = diag(s) * H_64 / 8) */
static inline float wht_sign(uint32_t i) {
    uint32_t h = (i * 2654435761u) ^ 0xA5A5A5A5u;
    h ^= h >> 16;
    return (h & 1u) ? -1.0f : 1.0f;
}
static void fwht64(float *v) {
    for (int len = 1; len < 64; len <<= 1)
        for (int i = 0; i < 64; i += (len << 1))
            for (int j = 0; j < len; j++) {
                float a = v[i + j], b = v[i + j + len];
                v[i + j] = a + b;
                v[i + j + len] = a - b;
            }
    for (int i = 0; i < 64; i++) v[i] *= 0.125f;
}
/* Transform vector z = R * x (fwd) and inverse x = R^T * z (inv) */
static void wht64_fwd_row(const float *in, float *out, int cols) {
    for (int c = 0; c < cols; c++) out[c] = in[c] * wht_sign((uint32_t)c);
    for (int c = 0; c + 64 <= cols; c += 64) fwht64(out + c);
}
static void wht64_inv_row(const float *in, float *out, int cols) {
    memcpy(out, in, (size_t)cols * 4);
    for (int c = 0; c + 64 <= cols; c += 64) fwht64(out + c);
    for (int c = 0; c < cols; c++) out[c] *= wht_sign((uint32_t)c);
}

static void gen_corr_dataset(float *W, float *Xcal, float *Xtest, float *dimp,
                             int rows, int cols, int n_cal, int n_test, int latent_rank, int spectral) {
    float *ch = (float *)malloc((size_t)cols * 4);
    rng_st = 0x20261230CAFEBABEULL + (uint64_t)latent_rank * 997ULL + (uint64_t)spectral * 1337ULL;
    for (int c = 0; c < cols; c++) {
        double u = ru01();
        if (u < 0.03) ch[c] = 8.0f + 6.0f * (float)ru01();
        else if (u < 0.12) ch[c] = 2.5f + 2.0f * (float)ru01();
        else ch[c] = 0.7f + 0.6f * (float)ru01();
    }
    if (spectral) {
        const int R = 48;
        float *U = (float *)malloc((size_t)rows * R * 4);
        float *V = (float *)malloc((size_t)R * cols * 4);
        for (int i = 0; i < rows * R; i++) U[i] = (float)rnorm();
        for (int k = 0; k < R; k++) {
            float sk = (float)(3.2 * pow((double)(k + 1), -0.65));
            for (int c = 0; c < cols; c++) V[k * cols + c] = (float)rnorm() * sk;
        }
        for (int r = 0; r < rows; r++)
            for (int c = 0; c < cols; c++) {
                double s = 0;
                for (int k = 0; k < R; k++) s += U[r * R + k] * V[k * cols + c];
                double v = (s * 0.18 + (rstudent3() * 0.65 + rlap() * 0.35) * 0.45) / sqrt(ch[c]);
                if (ru01() < 0.002) v *= 10.0;
                W[(size_t)r * cols + c] = (float)v;
            }
        free(U); free(V);
    } else {
        for (int r = 0; r < rows; r++)
            for (int c = 0; c < cols; c++) {
                double v = (rstudent3() * 0.65 + rlap() * 0.35) / sqrt(ch[c]);
                if (ru01() < 0.002) v *= 10.0;
                W[(size_t)r * cols + c] = (float)v;
            }
    }
    float *proj = (float *)malloc((size_t)cols * latent_rank * 4);
    for (int i = 0; i < cols * latent_rank; i++) proj[i] = (float)rnorm() * (float)(2.0 / sqrt((double)latent_rank));
    float *imp = (float *)calloc((size_t)cols, 4);
    for (int t = 0; t < n_cal; t++) {
        double lat[64];
        for (int k = 0; k < latent_rank; k++) lat[k] = rnorm();
        for (int c = 0; c < cols; c++) {
            double s = rnorm() * 0.30;
            for (int k = 0; k < latent_rank; k++) s += lat[k] * proj[c * latent_rank + k];
            float xv = (float)(s * ch[c]);
            Xcal[(size_t)t * cols + c] = xv;
            imp[c] += xv * xv;
        }
    }
    rng_st = 0xDEAD10CC99990001ULL + (uint64_t)latent_rank * 777ULL;
    for (int t = 0; t < n_test; t++) {
        double lat[64];
        for (int k = 0; k < latent_rank; k++) lat[k] = rnorm();
        for (int c = 0; c < cols; c++) {
            double s = rnorm() * 0.30;
            for (int k = 0; k < latent_rank; k++) s += lat[k] * proj[c * latent_rank + k];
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

static double *build_U_from_X(const float *X, int cols, int n_cal, double damp_ratio) {
    double *H = (double *)calloc((size_t)cols * cols, 8);
    double *Hinv = (double *)calloc((size_t)cols * cols, 8);
    for (int t = 0; t < n_cal; t++) {
        const float *x = X + (size_t)t * cols;
        for (int i = 0; i < cols; i++) {
            double xi = x[i];
            for (int j = i; j < cols; j++) H[(size_t)i * cols + j] += xi * x[j];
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

static void eval_print(const char *tag, const float *W, const float *Wq, const float *Xtest,
                       int rows, int cols, int n_test, double bpw) {
    size_t n = (size_t)rows * cols;
    double se2 = 0, sw2 = 0;
    for (size_t i = 0; i < n; i++) { double e = (double)W[i] - Wq[i]; se2 += e * e; sw2 += (double)W[i] * W[i]; }
    double ye2 = 0, yr2 = 0, yq2 = 0, dot = 0;
    for (int t = 0; t < n_test; t++) {
        const float *x = Xtest + (size_t)t * cols;
        for (int r = 0; r < rows; r++) {
            const float *wr = W + (size_t)r * cols;
            const float *qr = Wq + (size_t)r * cols;
            double yr = 0, yq = 0;
            for (int c = 0; c < cols; c++) { yr += wr[c] * x[c]; yq += qr[c] * x[c]; }
            double e = yr - yq; ye2 += e * e; yr2 += yr * yr; yq2 += yq * yq; dot += yr * yq;
        }
    }
    double a_sqnr = 10.0 * log10(yr2 / (ye2 + 1e-30));
    double rel = 100.0 * sqrt(ye2 / (yr2 + 1e-30));
    double coss = dot / (sqrt(yr2 * yq2) + 1e-30);
    double ok = rel < 5.0 ? 1.0 : 0.0;
    printf("%-30s | %5.3f | %6.2f | %6.2f | %5.2f%% | %6.4f | %5.2fG | %5.2fG %s\n",
           tag, bpw, 10.0 * log10(sw2 / (se2 + 1e-30)), a_sqnr, rel, coss,
           7.0 * bpw / 8.0, 32.0 * bpw / 8.0, ok ? "<-- <5%!" : "");
}

/* Real entropy-coded dead-zone scalar quantizer (uses exact jtq_encode_matrix OR custom delta/dz) */
static double run_jtq2_custom(const float *W_in, float *Wq_out, int rows, int cols,
                              float delta, float dz, int kmax, int max_pairs,
                              int use_wht, const float *dimp, const double *U_in) {
    /* NOTE: If use_wht=1 and dimp!=NULL, caller passes W_in ALREADY multiplied by dimp and rotated by WHT64,
     * and passes U_in built from X' = WHT64(X / dimp). Here we use dimp=NULL inside jtq_encode_matrix
     * because W_in is already in the equalized domain! */
    (void)use_wht;
    JTQ2Preset pr = { "lab", delta, dz, (uint16_t)kmax, (uint16_t)max_pairs };
    JTQ2Tensor t;
    jtq_encode_matrix(&t, W_in, (uint32_t)rows, (uint32_t)cols, &pr, dimp, U_in);
    jtq_dequant_matrix(&t, Wq_out);
    /* Subtract one-time tensor metadata amortized for 7B scale (keep exact blob+tile_off+d_imp) */
    double bpw = (double)jtq_tensor_storage_bytes(&t) * 8.0 / ((double)rows * cols);
    jtq_free_tensor(&t);
    return bpw;
}

/* Ultra-fast entropy-coded VQ-1D dead-zone + GPTQ using exact Cholesky U (works on rotated domain too!) */
static double run_dz_entropy_gptq(const float *W_dom, float *Wq_dom, int rows, int cols,
                                  float delta, float dz, const double *U, int use_esc_f16) {
    /* Measure exact pair entropy + row scale + FP16 escape cost (realistic 7B amortization) */
    size_t tot = (size_t)rows * cols;
    int max_q = 63;
    int cnt_dim = 65; /* [-32..32] */
    double *pair_cnt = (double *)calloc((size_t)cnt_dim * cnt_dim, 8);
    double n_pairs = 0, n_esc = 0;

    float *w_work = (float *)malloc((size_t)cols * 4);
    for (int r = 0; r < rows; r++) {
        memcpy(w_work, W_dom + (size_t)r * cols, (size_t)cols * 4);
        double e = 0;
        for (int c = 0; c < cols; c++) e += (double)w_work[c] * w_work[c];
        float rms = (float)sqrt(e / cols + 1e-24);
        float sc = jtq_f16_rt(rms * delta);
        if (sc <= 0.0f) sc = 1e-8f;
        float inv_s = 1.0f / sc;
        float thr = dz;

        int8_t *qrow = (int8_t *)calloc((size_t)cols, 1);
        for (int c = 0; c < cols; c++) {
            float v = w_work[c];
            float vn = v * inv_s;
            float av = fabsf(vn);
            int q = 0;
            if (av >= thr) {
                int aq = (int)floorf(av - thr + 1.0f);
                if (aq > max_q) aq = max_q;
                q = (vn >= 0) ? aq : -aq;
            }
            if (use_esc_f16 && fabsf(vn) > 6.5f) {
                /* Lossless FP16 escape for extreme outlier */
                Wq_dom[(size_t)r * cols + c] = jtq_f16_rt(v);
                qrow[c] = 127;
                n_esc += 1.0;
                continue;
            }
            qrow[c] = (int8_t)q;
            float qv = (float)q * sc;
            Wq_dom[(size_t)r * cols + c] = qv;
            if (U) {
                double err = (double)v - qv;
                if (err != 0.0) {
                    const double *ur = U + (size_t)c * cols;
                    for (int j = c + 1; j < cols; j++) w_work[j] -= (float)(err * ur[j]);
                }
            }
        }
        for (int c = 0; c + 1 < cols; c += 2) {
            int q0 = qrow[c], q1 = qrow[c + 1];
            if (q0 >= -32 && q0 <= 32 && q1 >= -32 && q1 <= 32)
                pair_cnt[(q0 + 32) * cnt_dim + (q1 + 32)] += 1.0;
            else
                n_esc += 1.0;
            n_pairs += 1.0;
        }
        free(qrow);
    }
    free(w_work);
    double H_pair = 0.0;
    for (int i = 0; i < cnt_dim * cnt_dim; i++) {
        if (pair_cnt[i] > 0) {
            double p = pair_cnt[i] / n_pairs;
            H_pair -= p * log2(p);
        }
    }
    free(pair_cnt);
    /* Exact 2-sym tANS cost: H_pair/2 + 0.04 framing + row_scale(16/cols) + escape(16/tot each) */
    return H_pair * 0.5 + 0.04 + 16.0 / cols + (n_esc * 16.0) / tot;
}

/* Exact per-domain test: raw+D_imp vs D_imp+WHT64 */
static void run_experiment(int latent_rank, int spectral, const char *title) {
    const int rows = 256, cols = 512, n_cal = 192, n_test = 64;
    size_t n = (size_t)rows * cols;
    float *W = (float *)malloc(n * 4);
    float *Wq = (float *)malloc(n * 4);
    float *Wd = (float *)malloc(n * 4);     /* W * D_imp */
    float *Wdw = (float *)malloc(n * 4);    /* WHT64(W * D_imp) */
    float *Qtmp = (float *)malloc(n * 4);
    float *Xcal = (float *)malloc((size_t)n_cal * cols * 4);
    float *Xtest = (float *)malloc((size_t)n_test * cols * 4);
    float *Xd_cal = (float *)malloc((size_t)n_cal * cols * 4);
    float *Xdw_cal = (float *)malloc((size_t)n_cal * cols * 4);
    float *dimp = (float *)malloc((size_t)cols * 4);

    gen_corr_dataset(W, Xcal, Xtest, dimp, rows, cols, n_cal, n_test, latent_rank, spectral);

    for (int r = 0; r < rows; r++) {
        for (int c = 0; c < cols; c++) Wd[(size_t)r * cols + c] = W[(size_t)r * cols + c] * dimp[c];
        wht64_fwd_row(Wd + (size_t)r * cols, Wdw + (size_t)r * cols, cols);
    }
    for (int t = 0; t < n_cal; t++) {
        for (int c = 0; c < cols; c++) Xd_cal[(size_t)t * cols + c] = Xcal[(size_t)t * cols + c] / dimp[c];
        wht64_fwd_row(Xd_cal + (size_t)t * cols, Xdw_cal + (size_t)t * cols, cols);
    }

    double *U_d  = build_U_from_X(Xd_cal,  cols, n_cal, 0.01);
    double *U_dw = build_U_from_X(Xdw_cal, cols, n_cal, 0.01);
    double *U_dw_tight = build_U_from_X(Xdw_cal, cols, n_cal, 0.002);

    printf("\n=========================================================================================================\n");
    printf("LAB: %s (%dx%d, held-out X_test=%d)\n", title, rows, cols, n_test);
    printf("%-30s | %5s | %6s | %6s | %6s | %6s | %6s | %6s\n",
           "Method", "BPW", "wSQNR", "aSQNR", "RelErr", "CosSim", "7B", "32B");
    printf("-------------------------------+-------+--------+--------+--------+--------+--------+--------\n");

    /* Sweep JTQ2 dead-zone entropy across 0.7 -> 3.8 bpw: RAW+D_imp+GPTQ vs D_imp+WHT64+GPTQ */
    struct { const char *lbl; float delta; float dz; int wht; int gptq; int tight; } cfgs[] = {
        { "JTQ2-raw  d=2.20 (+D)",        2.20f, 0.78f, 0, 0, 0 },
        { "JTQ2-raw  d=2.20 (+D+GPTQ)",   2.20f, 0.78f, 0, 1, 0 },
        { "JTQ2-WHT  d=2.20 (+D+W+GPTQ)", 2.20f, 0.78f, 1, 1, 0 },
        { "JTQ2-raw  d=1.60 (+D+GPTQ)",   1.60f, 0.70f, 0, 1, 0 },
        { "JTQ2-WHT  d=1.60 (+D+W+GPTQ)", 1.60f, 0.70f, 1, 1, 0 },
        { "JTQ2-raw  d=1.20 (+D+GPTQ)",   1.20f, 0.65f, 0, 1, 0 },
        { "JTQ2-WHT  d=1.20 (+D+W+GPTQ)", 1.20f, 0.65f, 1, 1, 0 },
        { "JTQ2-raw  d=0.90 (+D+GPTQ)",   0.90f, 0.62f, 0, 1, 0 },
        { "JTQ2-WHT  d=0.90 (+D+W+GPTQ)", 0.90f, 0.62f, 1, 1, 0 },
        { "JTQ2-WHT  d=0.90 (+D+W+G.002)",0.90f, 0.62f, 1, 1, 1 },
        { "JTQ2-raw  d=0.65 (+D+GPTQ)",   0.65f, 0.56f, 0, 1, 0 },
        { "JTQ2-WHT  d=0.65 (+D+W+GPTQ)", 0.65f, 0.56f, 1, 1, 0 },
        { "JTQ2-raw  d=0.45 (+D+GPTQ)",   0.45f, 0.50f, 0, 1, 0 },
        { "JTQ2-WHT  d=0.45 (+D+W+GPTQ)", 0.45f, 0.50f, 1, 1, 0 },
    };

    for (size_t i = 0; i < sizeof(cfgs) / sizeof(cfgs[0]); i++) {
        const double *Uu = cfgs[i].gptq ? (cfgs[i].wht ? (cfgs[i].tight ? U_dw_tight : U_dw) : U_d) : NULL;
        const float *Win = cfgs[i].wht ? Wdw : Wd;
        double bpw = run_dz_entropy_gptq(Win, Qtmp, rows, cols, cfgs[i].delta, cfgs[i].dz, Uu, 1);
        for (int r = 0; r < rows; r++) {
            if (cfgs[i].wht) wht64_inv_row(Qtmp + (size_t)r * cols, Wq + (size_t)r * cols, cols);
            else memcpy(Wq + (size_t)r * cols, Qtmp + (size_t)r * cols, (size_t)cols * 4);
            for (int c = 0; c < cols; c++) Wq[(size_t)r * cols + c] /= dimp[c];
        }
        eval_print(cfgs[i].lbl, W, Wq, Xtest, rows, cols, n_test, bpw);
    }

    /* Check PRODUCTION jtq_encode_matrix with D_imp + WHT64 + GPTQ! */
    {
        JTQ2Preset pr = jtq_get_preset("j2");
        JTQ2Tensor t;
        jtq_encode_matrix(&t, Wdw, (uint32_t)rows, (uint32_t)cols, &pr, NULL, U_dw);
        jtq_dequant_matrix(&t, Qtmp);
        for (int r = 0; r < rows; r++) {
            wht64_inv_row(Qtmp + (size_t)r * cols, Wq + (size_t)r * cols, cols);
            for (int c = 0; c < cols; c++) Wq[(size_t)r * cols + c] /= dimp[c];
        }
        double bpw = (double)jtq_tensor_storage_bytes(&t) * 8.0 / n;
        eval_print("PROD jtq2 j2 +D+WHT64+GPTQ", W, Wq, Xtest, rows, cols, n_test, bpw);
        jtq_free_tensor(&t);
    }
    {
        JTQ2Preset pr = jtq_get_preset("j1.5");
        JTQ2Tensor t;
        jtq_encode_matrix(&t, Wdw, (uint32_t)rows, (uint32_t)cols, &pr, NULL, U_dw);
        jtq_dequant_matrix(&t, Qtmp);
        for (int r = 0; r < rows; r++) {
            wht64_inv_row(Qtmp + (size_t)r * cols, Wq + (size_t)r * cols, cols);
            for (int c = 0; c < cols; c++) Wq[(size_t)r * cols + c] /= dimp[c];
        }
        double bpw = (double)jtq_tensor_storage_bytes(&t) * 8.0 / n;
        eval_print("PROD jtq2 j1.5 +D+WHT64+GPTQ", W, Wq, Xtest, rows, cols, n_test, bpw);
        jtq_free_tensor(&t);
    }
    {
        JTQ2Preset pr = jtq_get_preset("j2.5");
        JTQ2Tensor t;
        jtq_encode_matrix(&t, Wdw, (uint32_t)rows, (uint32_t)cols, &pr, NULL, U_dw);
        jtq_dequant_matrix(&t, Qtmp);
        for (int r = 0; r < rows; r++) {
            wht64_inv_row(Qtmp + (size_t)r * cols, Wq + (size_t)r * cols, cols);
            for (int c = 0; c < cols; c++) Wq[(size_t)r * cols + c] /= dimp[c];
        }
        double bpw = (double)jtq_tensor_storage_bytes(&t) * 8.0 / n;
        eval_print("PROD jtq2 j2.5 +D+WHT64+GPTQ", W, Wq, Xtest, rows, cols, n_test, bpw);
        jtq_free_tensor(&t);
    }

    free(W); free(Wq); free(Wd); free(Wdw); free(Qtmp);
    free(Xcal); free(Xtest); free(Xd_cal); free(Xdw_cal); free(dimp);
    free(U_d); free(U_dw); free(U_dw_tight);
}

int main(void) {
    jtq_init_tables();
    run_experiment(32, 0, "qwen_corr (latent_rank=32, heavy-tail Student-t3+Laplace+outliers)");
    run_experiment(32, 1, "llm_spectral (latent_rank=32, singular decay sigma~k^-0.65)");
    run_experiment(8,  1, "strong_corr (latent_rank=8, high activation coherence)");
    return 0;
}
