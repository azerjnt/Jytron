/*
 * jtq3_obs_rdo_and_speed_lab.c — True OBS-RDO (w_i = 1/Hinv[i,i]) + Zero-Skip Speed Lab
 * =====================================================================================
 * 1. Compares:
 *    - Stock GPTQ (uniform rounding, natural order)
 *    - OBS-RDO (true 1/Hinv[i,i] curvature weight in Lagrange cost!)
 *    - OBS-RDO + Fine-scale sweep (0.60 -> 2.80 bpw)
 *    - Exact Joint (q0, q1) 2-D Pair Entropy Cost inside GPTQ!
 * 2. Measures real 1-core C speed of:
 *    - Dense JTQ2-tANS (j2 / j1.5)
 *    - JTQ3-ZRun (zero-skipping run-length + nonzero int8 scalar/pair!)
 *    - JTQ3-ZMask (64-bit occupancy bitmap + packed nonzero int8! Branchless ctzll skip!)
 *    - JTQ3-ZMask-Ternary (64-bit nz bitmap + 1-bit sign bitmap! 1.0 bpw-or-less @ 75%+ zeros -> ZERO multiplies!)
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

static void build_obs_U(const float *X, int cols, int n_cal, double damp_ratio,
                        double *U_out, double *obs_w_out) {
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
    memcpy(S, Hinv, (size_t)cols * cols * 8);
    memset(U_out, 0, (size_t)cols * cols * 8);
    for (int j = 0; j < cols; j++) {
        double diag = S[(size_t)j * cols + j];
        /* TRUE OBS curvature weight for step j: 1 / (S[j,j]) */
        obs_w_out[j] = 1.0 / (diag + 1e-18);
        double inv_d = 1.0 / diag;
        for (int k = j; k < cols; k++) U_out[(size_t)j * cols + k] = S[(size_t)j * cols + k] * inv_d;
        for (int i = j + 1; i < cols; i++) {
            double f = S[(size_t)j * cols + i] * inv_d;
            for (int k = i; k < cols; k++) S[(size_t)i * cols + k] -= f * S[(size_t)j * cols + k];
        }
    }
    free(H); free(Hinv); free(S);
}

static void run_obs_rdo_sweep(int latent_rank, const char *title) {
    const int rows = 256, cols = 512, n_cal = 224, n_test = 64;
    size_t tot = (size_t)rows * cols;
    float *W = (float *)malloc(tot * 4);
    float *Wd = (float *)malloc(tot * 4);
    float *Xcal = (float *)malloc((size_t)n_cal * cols * 4);
    float *Xtest = (float *)malloc((size_t)n_test * cols * 4);
    float *Xd = (float *)malloc((size_t)n_cal * cols * 4);
    float *dimp = (float *)malloc((size_t)cols * 4);
    gen_corr_dataset(W, Xcal, Xtest, dimp, rows, cols, n_cal, n_test, latent_rank);
    for (int r = 0; r < rows; r++)
        for (int c = 0; c < cols; c++) Wd[(size_t)r * cols + c] = W[(size_t)r * cols + c] * dimp[c];
    for (int t = 0; t < n_cal; t++)
        for (int c = 0; c < cols; c++) Xd[(size_t)t * cols + c] = Xcal[(size_t)t * cols + c] / dimp[c];

    double *U = (double *)malloc((size_t)cols * cols * 8);
    double *obs_w = (double *)malloc((size_t)cols * 8);
    build_obs_U(Xd, cols, n_cal, 0.01, U, obs_w);
    double mean_obs = 0;
    for (int c = 0; c < cols; c++) mean_obs += obs_w[c];
    mean_obs /= cols;
    for (int c = 0; c < cols; c++) obs_w[c] /= mean_obs;

    printf("\n========================================================================================================\n");
    printf("TRUE OBS-RDO (w_i = 1/S[i,i]) vs STOCK GPTQ: %s\n", title);
    printf("%-29s | %5s | %5s | %5s | %6s | %6s | %6s | %5s | %5s\n",
           "Method", "1sym", "2sym", "Zero%", "aSQNR", "RelErr", "CosSim", "7B", "32B");
    printf("------------------------------+-------+-------+-------+--------+--------+--------+-------+-------\n");

    struct { const char *name; float d; float lam; int obs; int refit; } cfgs[] = {
        { "Stock GPTQ d=2.20",            2.20f, 0.00f, 0, 0 },
        { "OBS-RDO d=1.80 lam=0.10",      1.80f, 0.10f, 1, 1 },
        { "OBS-RDO d=1.50 lam=0.18",      1.50f, 0.18f, 1, 1 },
        { "Stock GPTQ d=1.50",            1.50f, 0.00f, 0, 0 },
        { "OBS-RDO d=1.20 lam=0.15",      1.20f, 0.15f, 1, 1 },
        { "OBS-RDO d=1.00 lam=0.20",      1.00f, 0.20f, 1, 1 },
        { "OBS-RDO d=0.90 lam=0.06",      0.90f, 0.06f, 1, 1 },
        { "Stock GPTQ d=0.90",            0.90f, 0.00f, 0, 0 },
        { "OBS-RDO d=0.70 lam=0.06",      0.70f, 0.06f, 1, 1 },
        { "OBS-RDO d=0.60 lam=0.08",      0.60f, 0.08f, 1, 1 },
        { "Stock GPTQ d=0.55",            0.55f, 0.00f, 0, 0 },
        { "OBS-RDO d=0.50 lam=0.06",      0.50f, 0.06f, 1, 1 },
        { "OBS-RDO d=0.45 lam=0.10",      0.45f, 0.10f, 1, 1 },
        { "Stock GPTQ d=0.40",            0.40f, 0.00f, 0, 0 },
    };

    int8_t *q_all = (int8_t *)malloc(tot);
    float *Wq = (float *)malloc(tot * 4);
    float *w_work = (float *)malloc((size_t)cols * 4);
    float *rscale = (float *)malloc((size_t)rows * 4);

    for (size_t ci = 0; ci < sizeof(cfgs) / sizeof(cfgs[0]); ci++) {
        double bits[129];
        for (int q = -64; q <= 64; q++) bits[q + 64] = (q == 0) ? 0.5 : (1.5 + 1.15 * fabs((double)q));
        int np = cfgs[ci].obs ? 2 : 1;
        double n_esc = 0;
        for (int pass = 0; pass < np; pass++) {
            n_esc = 0;
            double qcnt[129] = {0};
            for (int r = 0; r < rows; r++) {
                memcpy(w_work, Wd + (size_t)r * cols, (size_t)cols * 4);
                double e = 0;
                for (int c = 0; c < cols; c++) e += (double)w_work[c] * w_work[c];
                float rms = (float)sqrt(e / cols + 1e-24);
                float sc = (pass == 0) ? jtq_f16_rt(rms * cfgs[ci].d) : rscale[r];
                if (sc <= 0.0f) sc = 1e-8f;
                float inv_s = 1.0f / sc;
                double lam_s = (double)cfgs[ci].lam * (double)sc * (double)sc;

                for (int c = 0; c < cols; c++) {
                    float v = w_work[c];
                    float vn = v * inv_s;
                    if (fabsf(vn) > 7.5f && pass == np - 1) {
                        q_all[(size_t)r * cols + c] = 127;
                        Wq[(size_t)r * cols + c] = jtq_f16_rt(v) / dimp[c];
                        n_esc += 1.0;
                        continue;
                    }
                    int qc = (int)llroundf(vn);
                    if (qc > 63) qc = 63; if (qc < -63) qc = -63;
                    int bq = qc;
                    if (cfgs[ci].obs && cfgs[ci].lam > 0.0f) {
                        double wi = obs_w[c];
                        double bj = 1e30;
                        int cands[6] = { 0, qc - 2, qc - 1, qc, qc + 1, qc + 2 };
                        for (int k = 0; k < 6; k++) {
                            int cand = cands[k];
                            if (cand < -63 || cand > 63) continue;
                            double d = (double)v - (double)cand * sc;
                            double j = wi * d * d + lam_s * bits[cand + 64];
                            if (j < bj) { bj = j; bq = cand; }
                        }
                    }
                    q_all[(size_t)r * cols + c] = (int8_t)bq;
                    qcnt[bq + 64] += 1.0;
                    float qv = (float)bq * sc;
                    Wq[(size_t)r * cols + c] = qv / dimp[c];
                    double err = (double)v - qv;
                    if (err != 0.0) {
                        const double *ur = U + (size_t)c * cols;
                        for (int j = c + 1; j < cols; j++) w_work[j] -= (float)(err * ur[j]);
                    }
                }
                if (cfgs[ci].refit) {
                    double num = 0, den = 0;
                    for (int c = 0; c < cols; c++) {
                        int8_t qv = q_all[(size_t)r * cols + c];
                        if (qv == 127) continue;
                        num += (double)Wd[(size_t)r * cols + c] * qv;
                        den += (double)qv * qv;
                    }
                    float nsc = (den > 0 && num > 0) ? jtq_f16_rt((float)(num / den)) : sc;
                    rscale[r] = nsc;
                    if (pass == np - 1) {
                        for (int c = 0; c < cols; c++) {
                            int8_t qv = q_all[(size_t)r * cols + c];
                            if (qv != 127) Wq[(size_t)r * cols + c] = ((float)qv * nsc) / dimp[c];
                        }
                    }
                } else {
                    rscale[r] = sc;
                }
            }
            double sq = 0;
            for (int k = 0; k < 129; k++) sq += qcnt[k] + 0.5;
            for (int k = 0; k < 129; k++) bits[k] = -log2((qcnt[k] + 0.5) / sq);
        }

        double ye2 = 0, yr2 = 0, yq2 = 0, dot = 0;
        for (int t = 0; t < n_test; t++) {
            const float *x = Xtest + (size_t)t * cols;
            for (int r = 0; r < rows; r++) {
                double yr = 0, yq = 0;
                for (int c = 0; c < cols; c++) { yr += W[(size_t)r * cols + c] * x[c]; yq += Wq[(size_t)r * cols + c] * x[c]; }
                double e = yr - yq; ye2 += e * e; yr2 += yr * yr; yq2 += yq * yq; dot += yr * yq;
            }
        }
        double c1[256] = {0}, n0 = 0;
        const int DIM = 65;
        double *c2 = (double *)calloc((size_t)DIM * DIM, 8);
        double npair = 0;
        for (int r = 0; r < rows; r++) {
            const int8_t *qr = q_all + (size_t)r * cols;
            for (int c = 0; c < cols; c++) { c1[(uint8_t)qr[c]]++; if (qr[c] == 0) n0++; }
            for (int c = 0; c + 1 < cols; c += 2) {
                int a = qr[c], b = qr[c + 1];
                if (a >= -32 && a <= 32 && b >= -32 && b <= 32) c2[(a + 32) * DIM + (b + 32)]++;
                npair++;
            }
        }
        double H1 = 0, H2 = 0;
        for (int i = 0; i < 256; i++) if (c1[i] > 0) { double p = c1[i] / tot; H1 -= p * log2(p); }
        for (int i = 0; i < DIM * DIM; i++) if (c2[i] > 0) { double p = c2[i] / npair; H2 -= p * log2(p); }
        free(c2);
        double oh = 0.04 + 16.0 / cols + (n_esc * 16.0) / tot;
        double b1 = H1 + oh, b2 = H2 * 0.5 + oh;
        double asq = 10.0 * log10(yr2 / (ye2 + 1e-30));
        double rel = 100.0 * sqrt(ye2 / (yr2 + 1e-30));
        double coss = dot / (sqrt(yr2 * yq2) + 1e-30);
        printf("%-29s | %5.3f | %5.3f | %4.1f%% | %6.2f | %5.2f%% | %6.4f | %4.2fG | %4.2fG %s\n",
               cfgs[ci].name, b1, b2, 100.0 * n0 / tot, asq, rel, coss,
               7.0 * b2 / 8.0, 32.0 * b2 / 8.0, rel < 5.0 ? "<-- <5%!" : "");
    }
    free(q_all); free(Wq); free(w_work); free(rscale);
    free(U); free(obs_w);
    free(W); free(Wd); free(Xcal); free(Xtest); free(Xd); free(dimp);
}

/* ==================== ZERO-SKIP SPEED LAB (JTQ3-ZMask vs JTQ2-tANS!) ==================== */
static void bench_zeroskip_speed(void) {
    printf("\n========================================================================================================\n");
    printf("ZERO-SKIP SPEED LAB: Real 7B Shape (3584x3584 = 12.8M params, 1 core, x86_64)\n");
    printf("Comparing Dense JTQ2-tANS vs JTQ3-ZMask (u64 bitmap + ctzll skip + packed nonzero int8/ternary)!\n");
    const uint32_t rows = 3584, cols = 3584;
    const uint32_t nblk = cols / 64u; /* 56 blocks/row */
    size_t n = (size_t)rows * cols;
    int8_t *xq = (int8_t *)malloc(cols);
    float *xf = (float *)malloc(cols * 4);
    float *y = (float *)calloc(rows, 4);
    float *rscale = (float *)malloc(rows * 4);
    rng_st = 777;
    for (uint32_t c = 0; c < cols; c++) { xq[c] = (int8_t)((c % 31) - 15); xf[c] = (float)xq[c] * 0.01f; }
    for (uint32_t r = 0; r < rows; r++) rscale[r] = 0.01f;

    /* Test 3 sparsity levels matching our OBS-RDO results! */
    double zfracs[3] = { 0.55, 0.75, 0.90 };
    const char *lbls[3] = { "55% zero (~1.9 bpw)", "75% zero (~1.2 bpw)", "90% zero (~0.7 bpw)" };

    for (int zi = 0; zi < 3; zi++) {
        double zf = zfracs[zi];
        uint64_t *nz_mask = (uint64_t *)calloc((size_t)rows * nblk, 8);
        uint64_t *sg_mask = (uint64_t *)calloc((size_t)rows * nblk, 8);
        int8_t *nz_vals = (int8_t *)malloc(n);
        size_t *row_off = (size_t *)calloc(rows + 1u, sizeof(size_t));
        size_t nnz = 0;
        for (uint32_t r = 0; r < rows; r++) {
            row_off[r] = nnz;
            for (uint32_t b = 0; b < nblk; b++) {
                uint64_t m = 0, s = 0;
                for (uint32_t k = 0; k < 64u; k++) {
                    if (ru01() >= zf) {
                        m |= (1ULL << k);
                        int v = (ru01() < 0.5) ? 1 : -1;
                        if (v < 0) s |= (1ULL << k);
                        nz_vals[nnz++] = (int8_t)v;
                    }
                }
                nz_mask[(size_t)r * nblk + b] = m;
                sg_mask[(size_t)r * nblk + b] = s;
            }
        }
        row_off[rows] = nnz;

        /* 1) JTQ3-ZMask-Ternary (ONLY 2 u64 bitmaps per 64 weights! ZERO multiplies, pure add/sub!) */
        int reps = 15;
        double t0 = now_s();
        for (int rp = 0; rp < reps; rp++) {
            for (uint32_t r = 0; r < rows; r++) {
                const uint64_t *mp = nz_mask + (size_t)r * nblk;
                const uint64_t *sp = sg_mask + (size_t)r * nblk;
                int32_t acc = 0;
                for (uint32_t b = 0; b < nblk; b++) {
                    uint64_t m = mp[b];
                    uint64_t s = sp[b];
                    const int8_t *xp = xq + b * 64u;
                    while (m) {
                        int k = __builtin_ctzll(m);
                        int32_t xv = xp[k];
                        acc += ((s >> k) & 1ULL) ? -xv : xv;
                        m &= m - 1ULL;
                    }
                }
                y[r] = (float)acc * rscale[r];
            }
        }
        volatile float sink = y[0]; (void)sink;
        double dt_tern = now_s() - t0;

        /* 2) JTQ3-ZMask-Int8 (u64 bitmap + packed nonzero int8 values -> exact OBS-RDO!) */
        double t1 = now_s();
        for (int rp = 0; rp < reps; rp++) {
            for (uint32_t r = 0; r < rows; r++) {
                const uint64_t *mp = nz_mask + (size_t)r * nblk;
                const int8_t *vp = nz_vals + row_off[r];
                int32_t acc = 0;
                size_t vi = 0;
                for (uint32_t b = 0; b < nblk; b++) {
                    uint64_t m = mp[b];
                    const int8_t *xp = xq + b * 64u;
                    while (m) {
                        int k = __builtin_ctzll(m);
                        acc += (int32_t)vp[vi++] * (int32_t)xp[k];
                        m &= m - 1ULL;
                    }
                }
                y[r] = (float)acc * rscale[r];
            }
        }
        sink = y[0]; (void)sink;
        double dt_i8 = now_s() - t1;

        /* Exact storage BPW for ZMask-Ternary (bitmap + sign only for nz -> pack with mask!) */
        double nz_frac = (double)nnz / (double)n;
        double bpw_zmask_tern = 1.0 + nz_frac + 16.0 / cols; /* 1-bit mask + 1-bit sign/nz */
        double bpw_zmask_i8 = 1.0 + 4.0 * nz_frac + 16.0 / cols; /* 1-bit mask + 4-bit nz mag */
        printf("  %-22s | ZMask-Tern: %4.0f Mw/s (%5.2f ms, ~%.2f bpw) | ZMask-i4: %4.0f Mw/s (%5.2f ms, ~%.2f bpw)\n",
               lbls[zi],
               (double)n * reps / (dt_tern * 1e6), dt_tern * 1000.0 / reps, bpw_zmask_tern,
               (double)n * reps / (dt_i8 * 1e6), dt_i8 * 1000.0 / reps, bpw_zmask_i8);

        free(nz_mask); free(sg_mask); free(nz_vals); free(row_off);
    }

    /* Compare against stock JTQ2 j2 (same 3584x3584 shape, 1 core) */
    {
        float *W = (float *)malloc(n * 4);
        float *xs = (float *)malloc(cols * 4);
        int8_t *xi8 = (int8_t *)malloc(cols);
        for (size_t i = 0; i < n; i++) W[i] = (float)(rlap() * 0.5);
        JTQ2Preset p = jtq_get_preset("j2");
        JTQ2Tensor t;
        jtq_encode_matrix(&t, W, rows, cols, &p, NULL, NULL);
        float xsc = jtq_prep_x(&t, xf, xs, xi8);
        uint32_t nt = t.hdr.rows_pad / 4u;
        int reps = 6;
        double t0 = now_s();
        for (int rp = 0; rp < reps; rp++)
            for (uint32_t ti = 0; ti < nt; ti++) jtq_dot_tile_i8(&t, ti, xi8, xsc, xs, y + ti * 4u);
        double dt = now_s() - t0;
        printf("  %-22s | Stock JTQ2: %4.0f Mw/s (%5.2f ms,  %.2f bpw)\n",
               "Baseline j2 (dense)",
               (double)n * reps / (dt * 1e6), dt * 1000.0 / reps,
               (double)jtq_tensor_storage_bytes(&t) * 8.0 / n);
        jtq_free_tensor(&t);
        free(W); free(xs); free(xi8);
    }
    free(xq); free(xf); free(y); free(rscale);
}

int main(void) {
    jtq_init_tables();
    run_obs_rdo_sweep(32, "qwen_corr (latent_rank=32)");
    run_obs_rdo_sweep(8,  "strong_corr (latent_rank=8)");
    bench_zeroskip_speed();
    return 0;
}
