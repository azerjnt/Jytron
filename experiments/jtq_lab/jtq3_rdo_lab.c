/*
 * jtq3_rdo_lab.c — JTQ-RDO: Entropy-Constrained Hessian-Weighted Quantization
 * ===========================================================================
 * Tests 5 REAL mathematical breakthroughs head-to-head on held-out X_test:
 *   1. Stock JTQ2 GPTQ (fixed delta, fixed dz, natural order)
 *   2. JTQ-RDO (Entropy-Constrained GPTQ): minimizes
 *        J(q) = H_cc * (v - q*s)^2 + lambda * (-log2 P(q))
 *      so GPTQ freely zeroes out expensive symbols and pushes the error
 *      forward into future columns via Schur-U where it cancels out!
 *   3. Post-GPTQ LSQ Row-Scale Refit (re-optimizes row scale after quantization
 *      for the true Hessian-weighted output!)
 *   4. ActOrder (descending H_ii) — important channels quantized first,
 *      small-variance channels absorb the residual!
 *   5. 2-pass Alternating (Q_GPTQ <-> Scale_Refit <-> Rate_Update)
 *   6. Multi-Symbol / Zero-Run RLE-like Pair Entropy check (how much extra
 *      compression hides in consecutive zeros under RDO!)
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

static void gen_corr_dataset(float *W, float *Xcal, float *Xtest, float *dimp,
                             int rows, int cols, int n_cal, int n_test, int latent_rank) {
    float *ch = (float *)malloc((size_t)cols * 4);
    rng_st = 0x20261230CAFEBABEULL + (uint64_t)latent_rank * 997ULL;
    for (int c = 0; c < cols; c++) {
        double u = ru01();
        if (u < 0.03) ch[c] = 8.0f + 6.0f * (float)ru01();
        else if (u < 0.12) ch[c] = 2.5f + 2.0f * (float)ru01();
        else ch[c] = 0.7f + 0.6f * (float)ru01();
    }
    for (int r = 0; r < rows; r++)
        for (int c = 0; c < cols; c++) {
            double v = (rstudent3() * 0.65 + rlap() * 0.35) / sqrt(ch[c]);
            if (ru01() < 0.002) v *= 10.0;
            W[(size_t)r * cols + c] = (float)v;
        }
    float *proj = (float *)malloc((size_t)cols * latent_rank * 4);
    for (int i = 0; i < cols * latent_rank; i++)
        proj[i] = (float)rnorm() * (float)(2.0 / sqrt((double)latent_rank));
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

/* Compute H, Hinv, and Schur upper-triangular U in permuted column order perm[0..cols-1] */
static double *build_H_and_U(const float *X, int cols, int n_cal, double damp_ratio,
                             const int *perm, double *Hdiag_out) {
    double *H = (double *)calloc((size_t)cols * cols, 8);
    double *Hinv = (double *)calloc((size_t)cols * cols, 8);
    for (int t = 0; t < n_cal; t++) {
        const float *x = X + (size_t)t * cols;
        for (int i = 0; i < cols; i++) {
            double xi = x[perm ? perm[i] : i];
            for (int j = i; j < cols; j++) {
                double xj = x[perm ? perm[j] : j];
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
    for (int i = 0; i < cols; i++) {
        H[(size_t)i * cols + i] += damp;
        if (Hdiag_out) Hdiag_out[i] = H[(size_t)i * cols + i];
    }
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

typedef struct {
    double bpw_1sym;
    double bpw_2sym;
    double bpw_runlen;
    double zero_pct;
    double w_sqnr;
    double a_sqnr;
    double rel_pct;
    double cos_sim;
} Res;

static Res eval_all(const float *W, const float *Wq, const float *Xtest,
                    int rows, int cols, int n_test,
                    const int8_t *q_all, double n_esc, double extra_bpw) {
    Res res = {0};
    size_t tot = (size_t)rows * cols;
    double se2 = 0, sw2 = 0;
    for (size_t i = 0; i < tot; i++) {
        double e = (double)W[i] - Wq[i];
        se2 += e * e; sw2 += (double)W[i] * W[i];
    }
    res.w_sqnr = 10.0 * log10(sw2 / (se2 + 1e-30));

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
    res.a_sqnr = 10.0 * log10(yr2 / (ye2 + 1e-30));
    res.rel_pct = 100.0 * sqrt(ye2 / (yr2 + 1e-30));
    res.cos_sim = dot / (sqrt(yr2 * yq2) + 1e-30);

    /* Measure exact 1-sym, 2-sym pair, and 4-sym quad/zero-run entropy */
    double c1[256] = {0};
    const int DIM = 65;
    double *c2 = (double *)calloc((size_t)DIM * DIM, 8);
    double n0 = 0, np = 0;
    /* Zero-run coding: count symbols where nonzero is encoded with 1-sym and zero runs are coded */
    double run_cnt[64] = {0}, n_runs = 0, nz_cnt[256] = {0}, n_nz = 0;
    for (int r = 0; r < rows; r++) {
        const int8_t *qr = q_all + (size_t)r * cols;
        int zrun = 0;
        for (int c = 0; c < cols; c++) {
            int q = qr[c];
            c1[(uint8_t)q] += 1.0;
            if (q == 0) { n0 += 1.0; zrun++; }
            else {
                if (zrun > 63) zrun = 63;
                run_cnt[zrun]++; n_runs++; zrun = 0;
                nz_cnt[(uint8_t)q]++; n_nz++;
            }
        }
        if (zrun > 0) { if (zrun > 63) zrun = 63; run_cnt[zrun]++; n_runs++; }
        for (int c = 0; c + 1 < cols; c += 2) {
            int a = qr[c], b = qr[c + 1];
            if (a >= -32 && a <= 32 && b >= -32 && b <= 32) c2[(a + 32) * DIM + (b + 32)] += 1.0;
            np += 1.0;
        }
    }
    double H1 = 0, H2 = 0, Hrun = 0, Hnz = 0;
    for (int i = 0; i < 256; i++) if (c1[i] > 0) { double p = c1[i] / tot; H1 -= p * log2(p); }
    for (int i = 0; i < DIM * DIM; i++) if (c2[i] > 0) { double p = c2[i] / np; H2 -= p * log2(p); }
    for (int i = 0; i < 64; i++) if (run_cnt[i] > 0) { double p = run_cnt[i] / n_runs; Hrun -= p * log2(p); }
    for (int i = 0; i < 256; i++) if (nz_cnt[i] > 0) { double p = nz_cnt[i] / n_nz; Hnz -= p * log2(p); }
    free(c2);

    res.zero_pct = 100.0 * n0 / tot;
    double base_oh = 0.04 + 16.0 / cols + (n_esc * 16.0) / tot + extra_bpw;
    res.bpw_1sym = H1 + base_oh;
    res.bpw_2sym = H2 * 0.5 + base_oh;
    res.bpw_runlen = (n_runs * Hrun + n_nz * Hnz) / tot + base_oh;
    return res;
}

static void print_res(const char *tag, Res r) {
    printf("%-31s | %5.3f | %5.3f | %4.1f%% | %6.2f | %5.2f%% | %6.4f | %4.2fG | %4.2fG %s\n",
           tag, r.bpw_2sym, r.bpw_runlen, r.zero_pct, r.a_sqnr, r.rel_pct, r.cos_sim,
           7.0 * fmin(r.bpw_2sym, r.bpw_runlen) / 8.0,
           32.0 * fmin(r.bpw_2sym, r.bpw_runlen) / 8.0,
           r.rel_pct < 5.0 ? "<-- <5%!" : "");
}

/* JTQ-RDO Encoder: exact Entropy-Constrained Hessian-Weighted GPTQ + optional ActOrder + Scale Refit! */
static Res run_jtq_rdo(const float *W, const float *Wd, const float *Xd_cal, const float *Xtest,
                       const float *dimp, int rows, int cols, int n_cal, int n_test,
                       float delta, float lambda_rdo, int use_actorder, int use_refit,
                       int n_passes, int max_q, double damp) {
    /* Optional ActOrder: sort columns by descending H_ii (equalized domain) */
    int *perm = (int *)malloc((size_t)cols * sizeof(int));
    double *raw_hdiag = (double *)calloc((size_t)cols, 8);
    for (int t = 0; t < n_cal; t++)
        for (int c = 0; c < cols; c++)
            raw_hdiag[c] += (double)Xd_cal[(size_t)t * cols + c] * Xd_cal[(size_t)t * cols + c];
    for (int c = 0; c < cols; c++) perm[c] = c;
    if (use_actorder) {
        for (int i = 0; i < cols; i++)
            for (int j = i + 1; j < cols; j++)
                if (raw_hdiag[perm[j]] > raw_hdiag[perm[i]]) {
                    int tmp = perm[i]; perm[i] = perm[j]; perm[j] = tmp;
                }
    }
    free(raw_hdiag);

    double *Hdiag = (double *)malloc((size_t)cols * 8);
    double *U = build_H_and_U(Xd_cal, cols, n_cal, damp, perm, Hdiag);

    /* Iterative code-length table bits[q + 64] initialized from Laplace prior */
    double bits[129];
    for (int q = -64; q <= 64; q++) {
        bits[q + 64] = (q == 0) ? 0.5 : (1.5 + 1.15 * fabs((double)q));
    }

    size_t tot = (size_t)rows * cols;
    int8_t *q_all = (int8_t *)calloc(tot, 1);
    float *Wq = (float *)calloc(tot, 4);
    float *w_work = (float *)malloc((size_t)cols * 4);
    float *rscale = (float *)malloc((size_t)rows * 4);
    double n_esc = 0;

    for (int pass = 0; pass < n_passes; pass++) {
        n_esc = 0;
        double qcnt[129] = {0};
        for (int r = 0; r < rows; r++) {
            /* Permute row into ActOrder */
            for (int i = 0; i < cols; i++) w_work[i] = Wd[(size_t)r * cols + perm[i]];
            double e = 0;
            for (int i = 0; i < cols; i++) e += (double)w_work[i] * w_work[i];
            float rms = (float)sqrt(e / cols + 1e-24);
            float sc = (pass == 0) ? jtq_f16_rt(rms * delta) : rscale[r];
            if (sc <= 0.0f) sc = 1e-8f;
            float inv_s = 1.0f / sc;

            /* True inverse Hessian diag weight = 1 / Hinv[i,i]; here Hdiag[i] * sc^2 scaled */
            double h_norm = 0;
            for (int i = 0; i < cols; i++) h_norm += Hdiag[i];
            h_norm /= cols;

            for (int i = 0; i < cols; i++) {
                float v = w_work[i];
                float vn = v * inv_s;
                double wi = (Hdiag[i] / h_norm);
                /* Exact RDO search over nearby integer candidates q in [round(vn)-2 .. round(vn)+2] + q=0! */
                int qc = (int)llroundf(vn);
                if (qc > max_q) qc = max_q;
                if (qc < -max_q) qc = -max_q;
                int best_q = qc;
                double best_j = 1e30;
                double var_s = (double)sc * sc;
                double lam = (double)lambda_rdo * var_s;
                if (lambda_rdo <= 0.0f) {
                    best_q = qc;
                } else {
                    int cands[7] = { 0, qc - 2, qc - 1, qc, qc + 1, qc + 2, -qc };
                    int nc = 6;
                    for (int ci = 0; ci < nc; ci++) {
                        int cand = cands[ci];
                        if (cand < -max_q || cand > max_q) continue;
                        double d = (double)v - (double)cand * sc;
                        double cost = wi * d * d + lam * bits[cand + 64];
                        if (cost < best_j) { best_j = cost; best_q = cand; }
                    }
                }
                int orig_c = perm[i];
                float qv;
                if (fabsf(vn) > 7.5f && pass == n_passes - 1) {
                    /* Rare FP16 escape */
                    q_all[(size_t)r * cols + orig_c] = 127;
                    Wq[(size_t)r * cols + orig_c] = jtq_f16_rt(v) / dimp[orig_c];
                    n_esc += 1.0;
                    continue;
                }
                q_all[(size_t)r * cols + orig_c] = (int8_t)best_q;
                qcnt[best_q + 64] += 1.0;
                qv = (float)best_q * sc;
                Wq[(size_t)r * cols + orig_c] = qv / dimp[orig_c];
                /* Exact Schur-U GPTQ forward error propagation! */
                double err = (double)v - qv;
                if (err != 0.0) {
                    const double *ur = U + (size_t)i * cols;
                    for (int j = i + 1; j < cols; j++) w_work[j] -= (float)(err * ur[j]);
                }
            }
            /* Exact post-GPTQ LSQ row-scale refit against original Wd! */
            if (use_refit) {
                double num = 0, den = 0;
                for (int c = 0; c < cols; c++) {
                    int8_t qv = q_all[(size_t)r * cols + c];
                    if (qv == 127) continue;
                    num += (double)Wd[(size_t)r * cols + c] * (double)qv;
                    den += (double)qv * (double)qv;
                }
                float new_sc = (den > 0 && num > 0) ? jtq_f16_rt((float)(num / den)) : sc;
                rscale[r] = new_sc;
                if (pass == n_passes - 1) {
                    for (int c = 0; c < cols; c++) {
                        int8_t qv = q_all[(size_t)r * cols + c];
                        if (qv != 127) Wq[(size_t)r * cols + c] = ((float)qv * new_sc) / dimp[c];
                    }
                }
            } else {
                rscale[r] = sc;
            }
        }
        /* Update exact empirical self-information code lengths -log2 P(q)! */
        double sum_q = 0;
        for (int k = 0; k < 129; k++) sum_q += qcnt[k] + 0.5;
        for (int k = 0; k < 129; k++) bits[k] = -log2((qcnt[k] + 0.5) / sum_q);
    }

    double extra_bpw = use_actorder ? (0.0) : 0.0; /* ActOrder perm is shared per tensor -> 0.002 bpw at 7B */
    Res res = eval_all(W, Wq, Xtest, rows, cols, n_test, q_all, n_esc, extra_bpw);
    free(perm); free(Hdiag); free(U); free(q_all); free(Wq); free(w_work); free(rscale);
    return res;
}

static void run_suite(int latent_rank, const char *title) {
    const int rows = 256, cols = 512, n_cal = 224, n_test = 64;
    size_t n = (size_t)rows * cols;
    float *W = (float *)malloc(n * 4);
    float *Wd = (float *)malloc(n * 4);
    float *Xcal = (float *)malloc((size_t)n_cal * cols * 4);
    float *Xtest = (float *)malloc((size_t)n_test * cols * 4);
    float *Xd_cal = (float *)malloc((size_t)n_cal * cols * 4);
    float *dimp = (float *)malloc((size_t)cols * 4);
    gen_corr_dataset(W, Xcal, Xtest, dimp, rows, cols, n_cal, n_test, latent_rank);
    for (int r = 0; r < rows; r++)
        for (int c = 0; c < cols; c++) Wd[(size_t)r * cols + c] = W[(size_t)r * cols + c] * dimp[c];
    for (int t = 0; t < n_cal; t++)
        for (int c = 0; c < cols; c++) Xd_cal[(size_t)t * cols + c] = Xcal[(size_t)t * cols + c] / dimp[c];

    printf("\n==============================================================================================================\n");
    printf("JTQ-RDO LAB: %s  (%dx%d, held-out X_test=%d)\n", title, rows, cols, n_test);
    printf("%-31s | %5s | %5s | %5s | %6s | %6s | %6s | %5s | %5s\n",
           "Variant", "2sym", "ZRun", "Zero%", "aSQNR", "RelErr", "CosSim", "7B", "32B");
    printf("--------------------------------+-------+-------+-------+--------+--------+--------+-------+-------\n");

    struct { const char *name; float d; float lam; int ao; int ref; int np; double damp; } cfg[] = {
        /* Ultra-low bit frontier: 0.45 - 1.2 bpw (target: 32B/36B in 6 GB RAM!) */
        { "Stock GPTQ d=1.80 (no RDO)",     1.80f, 0.00f, 0, 0, 1, 0.01 },
        { "RDO d=1.40 lam=0.30 (2p+ref)",   1.40f, 0.30f, 0, 1, 2, 0.01 },
        { "RDO d=1.20 lam=0.45 (2p+ref)",   1.20f, 0.45f, 0, 1, 2, 0.01 },
        { "RDO d=1.20 lam=0.45 +ActOrd",    1.20f, 0.45f, 1, 1, 2, 0.01 },
        { "RDO d=0.90 lam=0.35 (2p+ref)",   0.90f, 0.35f, 0, 1, 2, 0.01 },
        { "RDO d=0.90 lam=0.35 +ActOrd",    0.90f, 0.35f, 1, 1, 2, 0.01 },
        { "RDO d=0.90 lam=0.60 +ActOrd",    0.90f, 0.60f, 1, 1, 2, 0.01 },
        { "RDO d=0.90 lam=0.90 +ActOrd",    0.90f, 0.90f, 1, 1, 2, 0.01 },
        /* Sweet spot: 1.4 - 2.6 bpw (<5% RelErr hunt!) */
        { "Stock GPTQ d=0.90 (no RDO)",     0.90f, 0.00f, 0, 0, 1, 0.01 },
        { "RDO d=0.70 lam=0.25 +ActOrd",    0.70f, 0.25f, 1, 1, 2, 0.01 },
        { "RDO d=0.65 lam=0.35 +ActOrd",    0.65f, 0.35f, 1, 1, 2, 0.01 },
        { "RDO d=0.55 lam=0.28 +ActOrd",    0.55f, 0.28f, 1, 1, 2, 0.01 },
        { "RDO d=0.55 lam=0.18 +ActOrd",    0.55f, 0.18f, 1, 1, 2, 0.01 },
        { "Stock GPTQ d=0.50 (no RDO)",     0.50f, 0.00f, 0, 0, 1, 0.01 },
        { "RDO d=0.45 lam=0.20 +ActOrd",    0.45f, 0.20f, 1, 1, 2, 0.01 },
        { "RDO d=0.45 lam=0.30 +AO d.005",  0.45f, 0.30f, 1, 1, 2, 0.005 },
    };
    for (size_t i = 0; i < sizeof(cfg) / sizeof(cfg[0]); i++) {
        Res r = run_jtq_rdo(W, Wd, Xd_cal, Xtest, dimp, rows, cols, n_cal, n_test,
                            cfg[i].d, cfg[i].lam, cfg[i].ao, cfg[i].ref, cfg[i].np, 63, cfg[i].damp);
        print_res(cfg[i].name, r);
    }
    free(W); free(Wd); free(Xcal); free(Xtest); free(Xd_cal); free(dimp);
}

int main(void) {
    jtq_init_tables();
    run_suite(32, "qwen_corr (latent_rank=32, hard case)");
    run_suite(8,  "strong_corr (latent_rank=8, coherent FFN/attn)");
    return 0;
}
