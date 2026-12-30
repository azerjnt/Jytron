/*
 * jtq3_zidx_bench.c — Full Validation & Benchmark of JTQ3-ZIdx vs JTQ2 / VQ2D / JTQ4-fast
 */
#define _POSIX_C_SOURCE 200809L
#include "../../native/jquant/jquant.h"
#include "../../native/jquant/jquant_jtq3_zidx.h"
#include <pthread.h>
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

static double *build_U(const float *Xcal, const float *dimp, int cols, int n_cal, double damp_ratio) {
    double *H = (double *)calloc((size_t)cols * cols, 8);
    double *Hinv = (double *)calloc((size_t)cols * cols, 8);
    for (int t = 0; t < n_cal; t++) {
        const float *x = Xcal + (size_t)t * cols;
        for (int i = 0; i < cols; i++) {
            double xi = dimp ? x[i] / dimp[i] : x[i];
            for (int j = i; j < cols; j++) H[(size_t)i * cols + j] += xi * (dimp ? x[j] / dimp[j] : x[j]);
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

typedef struct {
    const JTQ3ZIdxTensor *t;
    const int8_t *x_i8;
    float x_scale;
    const float *x_scaled;
    float *y;
    uint32_t r0, r1;
    int reps;
} ZIdxWorker;

static void *zidx_worker(void *arg) {
    ZIdxWorker *a = (ZIdxWorker *)arg;
    for (int rp = 0; rp < a->reps; rp++)
        for (uint32_t r = a->r0; r < a->r1; r++)
            a->y[r] = jtq3_zidx_dot_row(a->t, r, a->x_i8, a->x_scale, a->x_scaled);
    return NULL;
}

static void run_quality_suite(int latent_rank, const char *title) {
    const int rows = 256, cols = 512, n_cal = 224, n_test = 64;
    size_t n = (size_t)rows * cols;
    float *W = (float *)malloc(n * 4);
    float *Wq = (float *)malloc(n * 4);
    float *Xcal = (float *)malloc((size_t)n_cal * cols * 4);
    float *Xtest = (float *)malloc((size_t)n_test * cols * 4);
    float *dimp = (float *)malloc((size_t)cols * 4);
    float *xsc = (float *)malloc((size_t)cols * 4);
    int8_t *xi8 = (int8_t *)malloc((size_t)cols);
    float *yf = (float *)malloc((size_t)rows * 4);

    gen_corr_dataset(W, Xcal, Xtest, dimp, rows, cols, n_cal, n_test, latent_rank);
    double *U = build_U(Xcal, dimp, cols, n_cal, 0.01);

    printf("\n===================================================================================================================\n");
    printf("JTQ3-ZIdx REAL CODEC VALIDATION: %s (%dx%d, held-out X_test=%d)\n", title, rows, cols, n_test);
    printf("%-28s | %5s | %5s | %6s | %6s | %6s | %5s | %5s | %5s | %5s\n",
           "Preset (real bytes!)", "BPW", "Zero%", "aSQNR", "RelErr", "CosSim", "ParDB", "Mw/s", "7B", "32B");
    printf("-----------------------------+-------+-------+--------+--------+--------+-------+-------+-------+-------\n");

    struct { const char *name; float d; float dz; float esc; } ps[] = {
        { "JTQ3 z0.8 (d=2.8, dz=.85)",  2.80f, 0.85f, 8.5f },
        { "JTQ3 z1.0 (d=2.3, dz=.72)",  2.30f, 0.72f, 8.0f },
        { "JTQ3 z1.2 (d=1.9, dz=.65)",  1.90f, 0.65f, 7.8f },
        { "JTQ3 z1.5 (d=1.5, dz=.60)",  1.50f, 0.60f, 7.5f },
        { "JTQ3 z2.0 (d=1.1, dz=.55)",  1.10f, 0.55f, 7.2f },
        { "JTQ3 z2.5 (d=0.75,dz=.50)",  0.75f, 0.50f, 7.0f },
        { "JTQ3 z2.8 (d=0.55,dz=.50)",  0.55f, 0.50f, 7.0f },
        { "JTQ3 z3.2 (d=0.42,dz=.50)",  0.42f, 0.50f, 7.0f },
    };

    for (size_t i = 0; i < sizeof(ps) / sizeof(ps[0]); i++) {
        JTQ3ZIdxTensor t;
        jtq3_zidx_encode_matrix(&t, W, rows, cols, ps[i].d, ps[i].dz, ps[i].esc, dimp, U);
        jtq3_zidx_dequant(&t, Wq);

        double ye2 = 0, yr2 = 0, yq2 = 0, dot = 0;
        for (int tk = 0; tk < n_test; tk++) {
            const float *x = Xtest + (size_t)tk * cols;
            for (int r = 0; r < rows; r++) {
                double yr = 0, yq = 0;
                for (int c = 0; c < cols; c++) { yr += W[(size_t)r * cols + c] * x[c]; yq += Wq[(size_t)r * cols + c] * x[c]; }
                double e = yr - yq; ye2 += e * e; yr2 += yr * yr; yq2 += yq * yq; dot += yr * yq;
            }
        }
        float xs = jtq3_zidx_prep_x(&t, Xtest, xsc, xi8);
        double fe2 = 0, fy2 = 0;
        for (int r = 0; r < rows; r++) {
            yf[r] = jtq3_zidx_dot_row(&t, r, xi8, xs, xsc);
            double yq = 0;
            for (int c = 0; c < cols; c++) yq += Wq[(size_t)r * cols + c] * Xtest[c];
            double e = yq - yf[r]; fe2 += e * e; fy2 += yq * yq;
        }
        int reps = 60;
        double t0 = now_s();
        for (int rp = 0; rp < reps; rp++)
            for (int r = 0; r < rows; r++) yf[r] = jtq3_zidx_dot_row(&t, r, xi8, xs, xsc);
        volatile float sink = yf[0]; (void)sink;
        double mws = (double)n * reps / ((now_s() - t0) * 1e6);

        double bpw = (double)jtq3_zidx_storage_bytes(&t) * 8.0 / n;
        double zpct = 100.0 * (1.0 - (double)t.hdr.total_nnz / n);
        double asq = 10.0 * log10(yr2 / (ye2 + 1e-30));
        double rel = 100.0 * sqrt(ye2 / (yr2 + 1e-30));
        double coss = dot / (sqrt(yr2 * yq2) + 1e-30);
        double pdb = 10.0 * log10(fy2 / (fe2 + 1e-30));
        printf("%-28s | %5.3f | %4.1f%% | %6.2f | %5.2f%% | %6.4f | %5.1f | %5.0f | %4.2fG | %4.2fG %s\n",
               ps[i].name, bpw, zpct, asq, rel, coss, pdb, mws,
               7.0 * bpw / 8.0, 32.0 * bpw / 8.0, rel < 5.0 ? "<5%!" : "");
        jtq3_zidx_free(&t);
    }

    /* Compare stock JTQ2 j2 + GPTQ on exact same matrix */
    {
        JTQ2Preset pr = jtq_get_preset("j2");
        JTQ2Tensor t;
        jtq_encode_matrix(&t, W, rows, cols, &pr, dimp, U);
        jtq_dequant_matrix(&t, Wq);
        double ye2 = 0, yr2 = 0, yq2 = 0, dot = 0;
        for (int tk = 0; tk < n_test; tk++) {
            const float *x = Xtest + (size_t)tk * cols;
            for (int r = 0; r < rows; r++) {
                double yr = 0, yq = 0;
                for (int c = 0; c < cols; c++) { yr += W[(size_t)r * cols + c] * x[c]; yq += Wq[(size_t)r * cols + c] * x[c]; }
                double e = yr - yq; ye2 += e * e; yr2 += yr * yr; yq2 += yq * yq; dot += yr * yq;
            }
        }
        float xs = jtq_prep_x(&t, Xtest, xsc, xi8);
        uint32_t nt = t.hdr.rows_pad / 4u;
        int reps = 20;
        double t0 = now_s();
        for (int rp = 0; rp < reps; rp++)
            for (uint32_t ti = 0; ti < nt; ti++) jtq_dot_tile_i8(&t, ti, xi8, xs, xsc, yf + ti * 4u);
        double mws = (double)n * reps / ((now_s() - t0) * 1e6);
        double bpw = (double)jtq_tensor_storage_bytes(&t) * 8.0 / n;
        double asq = 10.0 * log10(yr2 / (ye2 + 1e-30));
        double rel = 100.0 * sqrt(ye2 / (yr2 + 1e-30));
        double coss = dot / (sqrt(yr2 * yq2) + 1e-30);
        printf("%-28s | %5.3f | %5s | %6.2f | %5.2f%% | %6.4f | %5s | %5.0f | %4.2fG | %4.2fG\n",
               "Baseline JTQ2 j2 +GPTQ", bpw, "  -  ", asq, rel, coss, "  -  ", mws,
               7.0 * bpw / 8.0, 32.0 * bpw / 8.0);
        jtq_free_tensor(&t);
    }

    free(W); free(Wq); free(Xcal); free(Xtest); free(dimp); free(xsc); free(xi8); free(yf); free(U);
}

static void run_7b_shape_bench(void) {
    printf("\n===================================================================================================================\n");
    printf("REAL 7B PROJECTION SPEED BENCH (3584x3584 = 12.845M params, 1T & 4T pthreads, x86_64)\n");
    const uint32_t rows = 3584, cols = 3584;
    size_t n = (size_t)rows * cols;
    float *W = (float *)malloc(n * 4);
    float *x = (float *)malloc(cols * 4);
    float *xsc = (float *)malloc(cols * 4);
    int8_t *xi8 = (int8_t *)malloc(cols);
    float *y = (float *)calloc(rows, 4);
    rng_st = 424242;
    for (size_t i = 0; i < n; i++) W[i] = (float)(rstudent3() * 0.65 + rlap() * 0.35);
    for (uint32_t c = 0; c < cols; c++) x[c] = (float)rnorm();

    struct { const char *name; float d; float dz; } cfgs[] = {
        { "JTQ3 z0.8 (ultra-sparse)", 2.80f, 0.85f },
        { "JTQ3 z1.0 (sub-1.2 bpw)",  2.30f, 0.72f },
        { "JTQ3 z1.5 (balanced)",     1.65f, 0.62f },
        { "JTQ3 z2.0 (dense-hybrid)", 1.15f, 0.55f },
    };

    for (size_t i = 0; i < sizeof(cfgs) / sizeof(cfgs[0]); i++) {
        JTQ3ZIdxTensor t;
        double te0 = now_s();
        jtq3_zidx_encode_matrix(&t, W, rows, cols, cfgs[i].d, cfgs[i].dz, 8.0f, NULL, NULL);
        double te = now_s() - te0;
        float xs = jtq3_zidx_prep_x(&t, x, xsc, xi8);
        double bpw = (double)jtq3_zidx_storage_bytes(&t) * 8.0 / n;
        double zpct = 100.0 * (1.0 - (double)t.hdr.total_nnz / n);

        int reps = 10;
        double t1 = now_s();
        for (int rp = 0; rp < reps; rp++)
            for (uint32_t r = 0; r < rows; r++) y[r] = jtq3_zidx_dot_row(&t, r, xi8, xs, xsc);
        double dt1 = now_s() - t1;

        pthread_t th[4];
        ZIdxWorker wa[4];
        double t4 = now_s();
        for (int k = 0; k < 4; k++) {
            wa[k] = (ZIdxWorker){ &t, xi8, xs, xsc, y, (rows * k) / 4, (rows * (k + 1)) / 4, reps };
            pthread_create(&th[k], NULL, zidx_worker, &wa[k]);
        }
        for (int k = 0; k < 4; k++) pthread_join(th[k], NULL);
        double dt4 = now_s() - t4;

        printf("  %-24s | %.3f bpw (%4.1f%% z) | enc=%.2fs | 1T=%4.0f Mw/s (%5.2f ms) | 4T=%4.0f Mw/s (%5.2f ms) | %.2f MiB\n",
               cfgs[i].name, bpw, zpct, te,
               (double)n * reps / (dt1 * 1e6), dt1 * 1000.0 / reps,
               (double)n * reps / (dt4 * 1e6), dt4 * 1000.0 / reps,
               (double)jtq3_zidx_storage_bytes(&t) / (1024.0 * 1024.0));
        jtq3_zidx_free(&t);
    }

    /* Stock JTQ2 j2 baseline */
    {
        JTQ2Preset pr = jtq_get_preset("j2");
        JTQ2Tensor t;
        double te0 = now_s();
        jtq_encode_matrix(&t, W, rows, cols, &pr, NULL, NULL);
        double te = now_s() - te0;
        float xs = jtq_prep_x(&t, x, xsc, xi8);
        uint32_t nt = t.hdr.rows_pad / 4u;
        int reps = 6;
        double t1 = now_s();
        for (int rp = 0; rp < reps; rp++)
            for (uint32_t ti = 0; ti < nt; ti++) jtq_dot_tile_i8(&t, ti, xi8, xs, xsc, y + ti * 4u);
        double dt1 = now_s() - t1;
        double bpw = (double)jtq_tensor_storage_bytes(&t) * 8.0 / n;
        printf("  %-24s | %.3f bpw (dense  ) | enc=%.2fs | 1T=%4.0f Mw/s (%5.2f ms) | %.2f MiB\n",
               "Baseline JTQ2 j2", bpw, te,
               (double)n * reps / (dt1 * 1e6), dt1 * 1000.0 / reps,
               (double)jtq_tensor_storage_bytes(&t) / (1024.0 * 1024.0));
        jtq_free_tensor(&t);
    }

    /* Edge cases */
    {
        float odd[13 * 37];
        for (int i = 0; i < 13 * 37; i++) odd[i] = (float)rnorm() * 0.1f;
        odd[5] = 123.0f;
        JTQ3ZIdxTensor t;
        jtq3_zidx_encode_matrix(&t, odd, 13, 37, 2.0f, 0.7f, 8.0f, NULL, NULL);
        float out[13 * 37];
        jtq3_zidx_dequant(&t, out);
        printf("  Edge odd (13x37 + 123.0 escape): %s (got %.3f)\n",
               fabsf(out[5] - 123.0f) < 0.2f ? "OK" : "FAIL", out[5]);
        jtq3_zidx_free(&t);

        float z[64 * 64]; memset(z, 0, sizeof(z));
        jtq3_zidx_encode_matrix(&t, z, 64, 64, 2.0f, 0.7f, 8.0f, NULL, NULL);
        float zo[64 * 64];
        jtq3_zidx_dequant(&t, zo);
        int ok = 1;
        for (int i = 0; i < 64 * 64; i++) if (zo[i] != 0.0f) ok = 0;
        printf("  Edge all-zero (64x64): %s (bpw=%.3f)\n",
               ok ? "OK" : "FAIL", (double)jtq3_zidx_storage_bytes(&t) * 8.0 / (64 * 64));
        jtq3_zidx_free(&t);
    }
    free(W); free(x); free(xsc); free(xi8); free(y);
}

static void print_6gb_phone_matrix(void) {
    printf("\n===================================================================================================================\n");
    printf("6 GB RAM PHONE FEASIBILITY MATRIX (real bq-uni-termux I/O: 444 MB/s seq, 903 MB/s mmap, 3.5 GB safe RAM budget)\n");
    printf("%-16s | %-18s | %6s | %7s | %8s | %11s | %10s\n",
           "Model (params)", "JTQ Strategy", "BPW", "Disk", "Mode", "Active RAM", "I/O bound");
    printf("-----------------+--------------------+--------+---------+----------+-------------+-----------\n");
    struct { const char *m; double p; const char *s; double bpw; } rows[] = {
        { "Qwen2.5-7B",  7.6e9,  "JTQ3 z0.8 (sparse)",  0.78 },
        { "Qwen2.5-7B",  7.6e9,  "JTQ3 z1.0 (sparse)",  1.05 },
        { "Qwen2.5-7B",  7.6e9,  "JTQ2 j2 +GPTQ",       2.08 },
        { "Qwen2.5-7B",  7.6e9,  "JTQ2 d=.55 (<5%!)",   2.72 },
        { "Qwen2.5-14B", 14.8e9, "JTQ3 z1.0 (sparse)",  1.05 },
        { "Qwen2.5-14B", 14.8e9, "JTQ2 j2 +GPTQ",       2.08 },
        { "Qwen2.5-32B", 32.8e9, "JTQ3 z0.8 (sparse)",  0.78 },
        { "Qwen2.5-32B", 32.8e9, "JTQ3 z1.0 (sparse)",  1.05 },
        { "Qwen2.5-32B", 32.8e9, "JTQ2 j2 +GPTQ",       2.08 },
        { "Qwen2.5-32B", 32.8e9, "JTQ2 d=.55 (<5%!)",   2.72 },
        { "Q/L-36B",     36.2e9, "JTQ3 z0.8 (sparse)",  0.78 },
        { "Q/L-36B",     36.2e9, "JTQ2 d=.55 (<5%!)",   2.72 },
    };
    for (size_t i = 0; i < sizeof(rows) / sizeof(rows[0]); i++) {
        double gb = rows[i].p * rows[i].bpw / (8.0 * 1e9);
        const char *mode = (gb + 0.35 <= 3.5) ? "RESIDENT" : "STREAM";
        double act_ram = (gb + 0.35 <= 3.5) ? (gb + 0.30) : 0.45; /* 2-layer mmap ring + Q4 KV + scratch */
        double tok_s = (gb + 0.35 <= 3.5) ? (12.0 / gb) : (0.903 / gb); /* 0.903 GB/s mmap phone reading */
        printf("%-16s | %-18s | %6.2f | %5.2f GB | %-8s | %6.2f GB   | ~%4.2f t/s\n",
               rows[i].m, rows[i].s, rows[i].bpw, gb, mode, act_ram, tok_s);
    }
    printf("Note: RESIDENT speed assumes DRAM bandwidth ~12 GB/s (LPDDR4X phone); STREAM speed uses measured 903 MB/s mmap.\n");
}

int main(void) {
    jtq_init_tables();
    run_quality_suite(32, "qwen_corr (rank=32, hard)");
    run_quality_suite(8,  "strong_corr (rank=8, coherent FFN/attn)");
    run_7b_shape_bench();
    print_6gb_phone_matrix();
    return 0;
}
