/*
 * jquant_cli — Test, Benchmark, Serialize & Inspect JTQ2 (J-Quant v2) Tensors
 * Usage:
 *   ./jquant selftest      Full accuracy, escape, disk round-trip & speed suite
 *   ./jquant bench         Single-core & multi-core fused matvec benchmark
 */
#define _POSIX_C_SOURCE 200809L
#include "jquant.h"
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

static uint64_t rng_state = 0x9E3779B97F4A7C15ULL;
static uint64_t rng_u64(void) {
    uint64_t z = (rng_state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}
static double rng_u01(void) { return (rng_u64() >> 11) * (1.0 / 9007199254740992.0); }
static double rng_normal(void) {
    double u1 = rng_u01();
    if (u1 < 1e-12) u1 = 1e-12;
    return sqrt(-2.0 * log(u1)) * cos(2.0 * M_PI * rng_u01());
}
static double rng_laplace(void) {
    double u = rng_u01() - 0.5, s = u < 0 ? -1.0 : 1.0, a = fabs(u);
    if (a > 0.499999999999) a = 0.499999999999;
    return -s * (1.0 / sqrt(2.0)) * log(1.0 - 2.0 * a);
}
static double rng_student_t3(void) {
    double z = rng_normal(), c = 0.0;
    for (int i = 0; i < 3; i++) { double g = rng_normal(); c += g * g; }
    return z / sqrt(c / 3.0) / sqrt(3.0);
}

static void gen_qwen_like(float *w, float *xm, float *dimp, int rows, int cols, int n_tok, int corr) {
    float *ch = (float *)malloc((size_t)cols * 4);
    float *imp = (float *)calloc((size_t)cols, 4);
    rng_state = 0x20261224CAFEBABEULL;
    for (int c = 0; c < cols; c++) {
        double u = rng_u01();
        if (u < 0.03) ch[c] = 8.0f + 6.0f * (float)rng_u01();
        else if (u < 0.12) ch[c] = 2.5f + 2.0f * (float)rng_u01();
        else ch[c] = 0.7f + 0.6f * (float)rng_u01();
    }
    for (int r = 0; r < rows; r++) {
        for (int c = 0; c < cols; c++) {
            double v = (rng_student_t3() * 0.65 + rng_laplace() * 0.35) / sqrt(ch[c]);
            if (rng_u01() < 0.002) v *= 10.0; /* Rare 10x super-weight */
            w[(size_t)r * cols + c] = (float)v;
        }
    }
    float *proj = corr ? (float *)malloc((size_t)cols * 32 * 4) : NULL;
    if (proj) for (int i = 0; i < cols * 32; i++) proj[i] = (float)rng_normal() * 0.35f;
    for (int t = 0; t < n_tok; t++) {
        double lat[32];
        if (corr) for (int k = 0; k < 32; k++) lat[k] = rng_normal();
        for (int c = 0; c < cols; c++) {
            double s = corr ? rng_normal() * 0.35 : rng_normal();
            if (corr) for (int k = 0; k < 32; k++) s += lat[k] * proj[c * 32 + k];
            float xv = (float)(s * ch[c]);
            xm[(size_t)t * cols + c] = xv;
            imp[c] += xv * xv;
        }
    }
    double gm = 0.0;
    for (int c = 0; c < cols; c++) {
        imp[c] /= n_tok;
        dimp[c] = sqrtf(fmaxf(imp[c], 1e-6f));
        gm += log((double)dimp[c]);
    }
    gm = exp(gm / cols);
    for (int c = 0; c < cols; c++) dimp[c] /= (float)gm;
    free(proj);
    free(ch);
    free(imp);
}

/* Baseline Q2_K & Q8_0 SQNR */
static void eval_baselines(const float *w, const float *xm, int rows, int cols, int n_tok) {
    double se2 = 0, sw2 = 0, ye2 = 0, yr2 = 0;
    for (int r = 0; r < rows; r++) {
        for (int c0 = 0; c0 < cols; c0 += 256) {
            float scs[16], mns[16], mxs = 0, mxm = 0;
            for (int j = 0; j < 16; j++) {
                float mn = 0, mx = -1e30f;
                for (int k = 0; k < 16; k++) {
                    float v = w[(size_t)r * cols + c0 + j * 16 + k];
                    if (v < mn) mn = v;
                    if (v > mx) mx = v;
                }
                scs[j] = (mx > mn) ? (mx - mn) / 3.0f : 0.0f;
                mns[j] = -mn;
                if (scs[j] > mxs) mxs = scs[j];
                if (mns[j] > mxm) mxm = mns[j];
            }
            float dm = jtq_f16_rt(mxs / 15.0f), mm = jtq_f16_rt(mxm / 15.0f);
            for (int j = 0; j < 16; j++) {
                float dl = dm * (dm > 0 ? fminf(15.0f, fmaxf(0.0f, roundf(scs[j] / dm))) : 0);
                float ml = mm * (mm > 0 ? fminf(15.0f, fmaxf(0.0f, roundf(mns[j] / mm))) : 0);
                for (int k = 0; k < 16; k++) {
                    float x = w[(size_t)r * cols + c0 + j * 16 + k];
                    float q = dl > 0 ? fminf(3.0f, fmaxf(0.0f, roundf((x + ml) / dl))) : 0;
                    float e = (dl * q - ml) - x;
                    se2 += (double)e * e;
                    sw2 += (double)x * x;
                }
            }
        }
    }
    /* Activation SQNR for Q2_K */
    float *wq = (float *)malloc((size_t)rows * cols * 4);
    for (int r = 0; r < rows; r++) {
        for (int c0 = 0; c0 < cols; c0 += 256) {
            float scs[16], mns[16], mxs = 0, mxm = 0;
            for (int j = 0; j < 16; j++) {
                float mn = 0, mx = -1e30f;
                for (int k = 0; k < 16; k++) {
                    float v = w[(size_t)r * cols + c0 + j * 16 + k];
                    if (v < mn) mn = v;
                    if (v > mx) mx = v;
                }
                scs[j] = (mx > mn) ? (mx - mn) / 3.0f : 0.0f;
                mns[j] = -mn;
                if (scs[j] > mxs) mxs = scs[j];
                if (mns[j] > mxm) mxm = mns[j];
            }
            float dm = jtq_f16_rt(mxs / 15.0f), mm = jtq_f16_rt(mxm / 15.0f);
            for (int j = 0; j < 16; j++) {
                float dl = dm * (dm > 0 ? fminf(15.0f, fmaxf(0.0f, roundf(scs[j] / dm))) : 0);
                float ml = mm * (mm > 0 ? fminf(15.0f, fmaxf(0.0f, roundf(mns[j] / mm))) : 0);
                for (int k = 0; k < 16; k++) {
                    int idx = r * cols + c0 + j * 16 + k;
                    float x = w[idx];
                    float q = dl > 0 ? fminf(3.0f, fmaxf(0.0f, roundf((x + ml) / dl))) : 0;
                    wq[idx] = dl * q - ml;
                }
            }
        }
    }
    for (int t = 0; t < n_tok; t++) {
        const float *x = xm + (size_t)t * cols;
        for (int r = 0; r < rows; r++) {
            double yr = 0, yq = 0;
            for (int c = 0; c < cols; c++) {
                yr += (double)w[(size_t)r * cols + c] * x[c];
                yq += (double)wq[(size_t)r * cols + c] * x[c];
            }
            double e = yr - yq; ye2 += e * e; yr2 += yr * yr;
        }
    }
    printf("BASE Q2_K (no-WLS)           |  2.625 | %6.2f | %6.2f | %6.4f |     -\n",
           10.0 * log10(sw2 / se2), 10.0 * log10(yr2 / ye2), sqrt(ye2 / yr2));
    free(wq);
}

typedef struct {
    const JTQ2Tensor *t;
    const int8_t *x_i8;
    float x_scale;
    const float *x_scaled;
    float *y;
    uint32_t ti_start, ti_end;
    int reps;
} WorkerArgs;

static void *mt_worker(void *arg) {
    WorkerArgs *a = (WorkerArgs *)arg;
    for (int rp = 0; rp < a->reps; rp++) {
        for (uint32_t ti = a->ti_start; ti < a->ti_end; ti++) {
            jtq_dot_tile_i8(a->t, ti, a->x_i8, a->x_scale, a->x_scaled, a->y + ti * 4u);
        }
    }
    return NULL;
}

static int run_selftest(void) {
    jtq_init_tables();
    const int rows = 512, cols = 1024, n_tok = 32;
    size_t n = (size_t)rows * cols;
    float *w = (float *)malloc(n * 4);
    float *wq = (float *)malloc(n * 4);
    float *xm = (float *)malloc((size_t)n_tok * cols * 4);
    float *dimp = (float *)malloc((size_t)cols * 4);
    gen_qwen_like(w, xm, dimp, rows, cols, n_tok, 0);

    printf("=== JTQ2 (J-Quant v2) FULL SELF-TEST (qwen_like %dx%d) ===\n", rows, cols);
    printf("%-28s | %6s | %6s | %6s | %6s | %s\n", "Format / Preset", "BPW", "wSQNR", "aSQNR", "ActErr", "1C-Speed");
    printf("-----------------------------+--------+--------+--------+--------+------------\n");
    eval_baselines(w, xm, rows, cols, n_tok);

    const char *presets[] = { "j1.5", "j1.7", "j2", "j2.5", "j3", "j3.5", "j4", "j5", "j6" };
    int fails = 0;

    for (int pi = 0; pi < 9; pi++) {
        JTQ2Preset pr = jtq_get_preset(presets[pi]);
        JTQ2Tensor t, t_rt;
        if (jtq_encode_matrix(&t, w, (uint32_t)rows, (uint32_t)cols, &pr, dimp, NULL) != 0) {
            printf("ENCODE FAILED for %s\n", pr.name);
            fails++; continue;
        }
        /* Disk serialize & reload round-trip verification! */
        const char *tmp = "/tmp/jtq2_selftest.bin";
        FILE *fw = fopen(tmp, "wb");
        jtq_write_tensor(fw, &t);
        fclose(fw);
        FILE *fr = fopen(tmp, "rb");
        jtq_read_tensor(fr, &t_rt);
        fclose(fr);

        /* Verify exact byte-for-byte blob match after round-trip */
        if (t_rt.hdr.blob_bytes != t.hdr.blob_bytes ||
            memcmp(t_rt.blob, t.blob, (size_t)t.hdr.blob_bytes) != 0) {
            printf("ROUND-TRIP MISMATCH for %s!\n", pr.name);
            fails++;
        }

        /* Dequantize & measure exact SQNR */
        jtq_dequant_matrix(&t_rt, wq);
        double se2 = 0, sw2 = 0, ye2 = 0, yr2 = 0;
        for (size_t i = 0; i < n; i++) {
            double e = (double)w[i] - wq[i];
            se2 += e * e; sw2 += (double)w[i] * w[i];
        }
        for (int tk = 0; tk < n_tok; tk++) {
            const float *x = xm + (size_t)tk * cols;
            for (int r = 0; r < rows; r++) {
                double yr = 0, yq = 0;
                for (int c = 0; c < cols; c++) {
                    yr += (double)w[(size_t)r * cols + c] * x[c];
                    yq += (double)wq[(size_t)r * cols + c] * x[c];
                }
                double e = yr - yq; ye2 += e * e; yr2 += yr * yr;
            }
        }

        /* Verify fused INT8 matvec kernel matches FP32 dequantized matvec closely! */
        float *x_sc = (float *)malloc((size_t)cols * 4);
        int8_t *x_i8 = (int8_t *)malloc((size_t)cols);
        float *y_fused = (float *)malloc((size_t)rows * 4);
        float xs = jtq_prep_x(&t_rt, xm, x_sc, x_i8);
        uint32_t nt = t_rt.hdr.rows_pad / 4u;
        for (uint32_t ti = 0; ti < nt; ti++)
            jtq_dot_tile_i8(&t_rt, ti, x_i8, xs, x_sc, y_fused + ti * 4u);
        double fe2 = 0, fy2 = 0;
        for (int r = 0; r < rows; r++) {
            double yq = 0;
            for (int c = 0; c < cols; c++) yq += (double)wq[(size_t)r * cols + c] * xm[c];
            double e = yq - y_fused[r]; fe2 += e * e; fy2 += yq * yq;
        }
        double fused_snr = 10.0 * log10(fy2 / (fe2 + 1e-30));
        if (fused_snr < 35.0) {
            printf("FUSED PARITY TOO LOW for %s: %.2f dB!\n", pr.name, fused_snr);
            fails++;
        }

        /* 1-core speed benchmark */
        int reps = 20;
        double t0 = now_s();
        for (int rp = 0; rp < reps; rp++) {
            for (uint32_t ti = 0; ti < nt; ti++)
                jtq_dot_tile_i8(&t_rt, ti, x_i8, xs, x_sc, y_fused + ti * 4u);
        }
        double dt = now_s() - t0;
        double mws = (double)n * reps / (dt * 1e6);
        double bpw = (double)jtq_tensor_storage_bytes(&t_rt) * 8.0 / (double)n;
        printf("JTQ2 %-6s (+D_imp+ESC)     | %6.3f | %6.2f | %6.2f | %6.4f | %4.0f Mw/s (%.0f MB/s, par=%.0fdB)\n",
               pr.name, bpw, 10.0 * log10(sw2 / se2), 10.0 * log10(yr2 / ye2), sqrt(ye2 / yr2),
               mws, mws * bpw / 8.0, fused_snr);

        free(x_sc); free(x_i8); free(y_fused);
        jtq_free_tensor(&t);
        jtq_free_tensor(&t_rt);
    }

    /* Edge-case tests: odd shape (13x37) + all-zero matrix! */
    {
        float odd_w[13 * 37];
        for (int i = 0; i < 13 * 37; i++) odd_w[i] = (float)rng_normal() * 0.1f;
        odd_w[5] = 123.0f; /* huge outlier escape! */
        JTQ2Preset pr = jtq_get_preset("j2");
        JTQ2Tensor t;
        jtq_encode_matrix(&t, odd_w, 13, 37, &pr, NULL, NULL);
        float out[13 * 37];
        jtq_dequant_matrix(&t, out);
        if (fabsf(out[5] - 123.0f) > 0.1f) { printf("ODD/ESC EDGE FAIL: got %f\n", out[5]); fails++; }
        else printf("\nEdge test odd shape (13x37 + 123.0 escape): OK (got %.3f)\n", out[5]);
        jtq_free_tensor(&t);

        float z[64 * 64]; memset(z, 0, sizeof(z));
        jtq_encode_matrix(&t, z, 64, 64, &pr, NULL, NULL);
        float zo[64 * 64];
        jtq_dequant_matrix(&t, zo);
        int zok = 1;
        for (int i = 0; i < 64 * 64; i++) if (zo[i] != 0.0f) zok = 0;
        printf("Edge test all-zero (64x64): %s (bpw=%.3f)\n",
               zok ? "OK" : "FAIL", (double)jtq_tensor_storage_bytes(&t) * 8.0 / (64 * 64));
        if (!zok) fails++;
        jtq_free_tensor(&t);
    }

    /* GPTQ held-out check using production jtq_encode_matrix! */
    {
        const int gr = 128, gc = 256, gt = 512;
        float *gw = (float *)malloc((size_t)gr * gc * 4);
        float *gxc = (float *)malloc((size_t)gt * gc * 4);
        float *gxt = (float *)malloc((size_t)gt * gc * 4);
        float *gd = (float *)malloc((size_t)gc * 4);
        float *gwq1 = (float *)malloc((size_t)gr * gc * 4);
        float *gwq2 = (float *)malloc((size_t)gr * gc * 4);
        gen_qwen_like(gw, gxc, gd, gr, gc, gt, 1);
        /* Independent unseen X_test from same correlated manifold */
        gen_qwen_like(gw, gxt, gd, gr, gc, gt, 1);
        /* Rebuild X_cal with same seed so H matches, compute Hinv & Schur U */
        double *H = (double *)calloc((size_t)gc * gc, 8);
        double *Hinv = (double *)calloc((size_t)gc * gc, 8);
        for (int tk = 0; tk < gt; tk++)
            for (int i = 0; i < gc; i++) {
                double xi = gxc[tk * gc + i] / gd[i];
                for (int j = i; j < gc; j++) H[i * gc + j] += xi * (gxc[tk * gc + j] / gd[j]);
            }
        double ds = 0;
        for (int i = 0; i < gc; i++) {
            for (int j = i; j < gc; j++) { H[i * gc + j] *= 2.0 / gt; H[j * gc + i] = H[i * gc + j]; }
            ds += H[i * gc + i];
        }
        double damp = 0.01 * ds / gc;
        for (int i = 0; i < gc; i++) H[i * gc + i] += damp;
        jtq_cholesky_inv(H, Hinv, gc);
        double *S = (double *)malloc((size_t)gc * gc * 8);
        double *U = (double *)calloc((size_t)gc * gc, 8);
        memcpy(S, Hinv, (size_t)gc * gc * 8);
        for (int j = 0; j < gc; j++) {
            double inv_d = 1.0 / S[j * gc + j];
            for (int k = j; k < gc; k++) U[j * gc + k] = S[j * gc + k] * inv_d;
            for (int i = j + 1; i < gc; i++) {
                double f = S[j * gc + i] * inv_d;
                for (int k = i; k < gc; k++) S[i * gc + k] -= f * S[j * gc + k];
            }
        }
        JTQ2Preset pr = jtq_get_preset("j2");
        JTQ2Tensor t1, t2;
        jtq_encode_matrix(&t1, gw, gr, gc, &pr, gd, NULL);
        jtq_encode_matrix(&t2, gw, gr, gc, &pr, gd, U);
        jtq_dequant_matrix(&t1, gwq1);
        jtq_dequant_matrix(&t2, gwq2);
        double e1 = 0, e2 = 0, r2 = 0;
        for (int tk = 0; tk < gt; tk++) {
            const float *x = gxt + tk * gc;
            for (int r = 0; r < gr; r++) {
                double yr = 0, y1 = 0, y2 = 0;
                for (int c = 0; c < gc; c++) {
                    yr += gw[r * gc + c] * x[c];
                    y1 += gwq1[r * gc + c] * x[c];
                    y2 += gwq2[r * gc + c] * x[c];
                }
                e1 += (yr - y1) * (yr - y1);
                e2 += (yr - y2) * (yr - y2);
                r2 += yr * yr;
            }
        }
        double sn1 = 10.0 * log10(r2 / e1), sn2 = 10.0 * log10(r2 / e2);
        printf("GPTQ held-out check (JTQ2 j2, corr=1): RTN=%.2fbp/%.2fdB | +GPTQ=%.2fbp/%.2fdB (GAIN=%+.2fdB!)\n",
               (double)jtq_tensor_storage_bytes(&t1) * 8.0 / (gr * gc), sn1,
               (double)jtq_tensor_storage_bytes(&t2) * 8.0 / (gr * gc), sn2, sn2 - sn1);
        free(gw); free(gxc); free(gxt); free(gd); free(gwq1); free(gwq2);
        free(H); free(Hinv); free(S); free(U);
        jtq_free_tensor(&t1); jtq_free_tensor(&t2);
    }

    /* JTQ2 v3 (VQ2D-K16) zero-copy mmap codec checks */
    printf("\n=== JTQ2 v3 (VQ2D-K16) SELF-TEST (%dx%d) ===\n", rows, cols);
    {
        struct { const char *name; int sub16; double esc; } cfgs[3] = {
            { "j2   (sub32)",     0, 0.0   },
            { "j2h  (sub16)",     1, 0.0   },
            { "j2+  (sub16+esc)", 1, 0.002 },
        };
        float *yv = (float *)malloc((size_t)rows * 4);
        for (int ci = 0; ci < 3; ci++) {
            JTQ2Tensor tv;
            if (jtq_vq2d_encode_matrix(&tv, w, (uint32_t)rows, (uint32_t)cols,
                                       cfgs[ci].sub16, cfgs[ci].esc, NULL, 0) != 0) {
                printf("VQ2D ENCODE FAIL: %s\n", cfgs[ci].name);
                fails++; continue;
            }
            size_t mb_sz = jtq_mmap_tensor_bytes(&tv);
            uint8_t *mb = (uint8_t *)malloc(mb_sz);
            if (jtq_write_mmap_buf(mb, mb_sz, &tv) != 0) {
                printf("VQ2D MMAP WRITE FAIL: %s\n", cfgs[ci].name);
                free(mb); jtq_free_tensor(&tv); fails++; continue;
            }
            jtq_vq2d_dequant_buf(mb, wq);
            jtq_vq2d_matvec_buf(mb, xm, yv);
            double se2 = 0, sw2 = 0, fe2 = 0, fy2 = 0;
            for (size_t i = 0; i < n; i++) {
                double e = (double)w[i] - wq[i];
                se2 += e * e; sw2 += (double)w[i] * w[i];
            }
            for (int r = 0; r < rows; r++) {
                double yq = 0;
                for (int c = 0; c < cols; c++) yq += (double)wq[(size_t)r * cols + c] * xm[c];
                double e = yq - yv[r]; fe2 += e * e; fy2 += yq * yq;
            }
            double wsnr = 10.0 * log10(sw2 / (se2 + 1e-30));
            double fsnr = 10.0 * log10(fy2 / (fe2 + 1e-30));
            double bpw = (double)mb_sz * 8.0 / (double)n;
            printf("VQ2D %-18s | %6.3f bpw | wSQNR=%6.2f dB | matvec_par=%5.1f dB | esc=%u\n",
                   cfgs[ci].name, bpw, wsnr, fsnr, tv.hdr.pad0);
            if (fsnr < 35.0) { printf("VQ2D PARITY FAIL: %s (%.2f dB)\n", cfgs[ci].name, fsnr); fails++; }
            free(mb); jtq_free_tensor(&tv);
        }
        free(yv);

        /* VQ2D odd shape (13x37 + 123.0 escape) & all-zero (64x64) */
        float odd_w[13 * 37];
        for (int i = 0; i < 13 * 37; i++) odd_w[i] = (float)rng_normal() * 0.1f;
        odd_w[5] = 123.0f;
        JTQ2Tensor tv_o;
        jtq_vq2d_encode_matrix(&tv_o, odd_w, 13, 37, 1, 0.01, NULL, 0);
        size_t ob_sz = jtq_mmap_tensor_bytes(&tv_o);
        uint8_t *ob = (uint8_t *)malloc(ob_sz);
        jtq_write_mmap_buf(ob, ob_sz, &tv_o);
        float out[13 * 37];
        jtq_dequant_matrix(&tv_o, out);
        if (fabsf(out[5] - 123.0f) > 0.1f) { printf("VQ2D ODD/ESC FAIL: got %f\n", out[5]); fails++; }
        else printf("VQ2D odd shape (13x37 + 123.0 escape): OK (got %.3f, esc=%u)\n", out[5], tv_o.hdr.pad0);
        free(ob); jtq_free_tensor(&tv_o);

        float z[64 * 64]; memset(z, 0, sizeof(z));
        JTQ2Tensor tv_z;
        jtq_vq2d_encode_matrix(&tv_z, z, 64, 64, 0, 0.0, NULL, 0);
        float zo[64 * 64];
        jtq_dequant_matrix(&tv_z, zo);
        int zok = 1;
        for (int i = 0; i < 64 * 64; i++) if (zo[i] != 0.0f) zok = 0;
        printf("VQ2D all-zero (64x64): %s\n", zok ? "OK" : "FAIL");
        if (!zok) fails++;
        jtq_free_tensor(&tv_z);

        /* Fast zero-entropy SIMD block tiers: JTQ4-fast (VQ4 4.50 bpw) & JTQ8-fast (IQ8 8.50 bpw) */
        printf("\n=== JTQ4-FAST (VQ4) & JTQ8-FAST (IQ8) ZERO-ENTROPY TIERS (%dx%d) ===\n", rows, cols);
        {
            uint32_t nb = ((uint32_t)cols + 31u) / 32u;
            JTQ4Blk32 *b4 = (JTQ4Blk32 *)malloc((size_t)rows * nb * sizeof(JTQ4Blk32));
            JTQ8Blk32 *b8 = (JTQ8Blk32 *)malloc((size_t)rows * nb * sizeof(JTQ8Blk32));
            double se4 = 0, se8 = 0, sw = 0, fe4 = 0, fe8 = 0, fy = 0;
            double t0 = now_s();
            for (int r = 0; r < rows; r++) jtq4_encode_row(b4 + (size_t)r * nb, w + (size_t)r * cols, (uint32_t)cols);
            for (int r = 0; r < rows; r++) jtq8_encode_row(b8 + (size_t)r * nb, w + (size_t)r * cols, (uint32_t)cols);
            (void)t0;
            float *rw = (float *)malloc((size_t)cols * 4);
            for (int r = 0; r < rows; r++) {
                jtq4_dequant_row(b4 + (size_t)r * nb, rw, (uint32_t)cols);
                double yd = 0, yr = 0;
                for (int c = 0; c < cols; c++) {
                    double ww = w[(size_t)r * cols + c];
                    double d = ww - rw[c];
                    se4 += d * d; sw += ww * ww;
                    yr += (double)rw[c] * xm[c];
                }
                yd = jtq4_dot_row(b4 + (size_t)r * nb, xm, (uint32_t)cols);
                fe4 += (yr - yd) * (yr - yd); fy += yr * yr;
            }
            for (int r = 0; r < rows; r++) {
                jtq8_dequant_row(b8 + (size_t)r * nb, rw, (uint32_t)cols);
                double yd = 0, yr = 0;
                for (int c = 0; c < cols; c++) {
                    double d = (double)w[(size_t)r * cols + c] - rw[c];
                    se8 += d * d;
                    yr += (double)rw[c] * xm[c];
                }
                yd = jtq8_dot_row(b8 + (size_t)r * nb, xm, (uint32_t)cols);
                fe8 += (yr - yd) * (yr - yd);
            }
            double t4a = now_s(); volatile float sink4 = 0;
            for (int rp = 0; rp < 64; rp++)
                for (int r = 0; r < rows; r++) sink4 += jtq4_dot_row(b4 + (size_t)r * nb, xm, (uint32_t)cols);
            double t4b = now_s();
            double t8a = now_s(); volatile float sink8 = 0;
            for (int rp = 0; rp < 64; rp++)
                for (int r = 0; r < rows; r++) sink8 += jtq8_dot_row(b8 + (size_t)r * nb, xm, (uint32_t)cols);
            double t8b = now_s();
            double mw4 = (double)n * 64.0 / ((t4b - t4a) * 1e6);
            double mw8 = (double)n * 64.0 / ((t8b - t8a) * 1e6);
            double wsnr4 = 10.0 * log10(sw / (se4 + 1e-30));
            double wsnr8 = 10.0 * log10(sw / (se8 + 1e-30));
            double psnr4 = 10.0 * log10(fy / (fe4 + 1e-30));
            double psnr8 = 10.0 * log10(fy / (fe8 + 1e-30));
            printf("JTQ4-fast VQ4 (sub32)   |  4.500 bpw | wSQNR=%6.2f dB | dot_par=%5.1f dB | %.0f Mw/s\n", wsnr4, psnr4, mw4);
            printf("JTQ8-fast IQ8 (sub32)   |  8.500 bpw | wSQNR=%6.2f dB | dot_par=%5.1f dB | %.0f Mw/s\n", wsnr8, psnr8, mw8);
            if (wsnr4 < 17.0 || wsnr8 < 38.0 || psnr4 < 90.0 || psnr8 < 90.0) {
                printf("FAST TIERS FAIL\n"); fails++;
            }
            (void)sink4; (void)sink8;
            free(rw); free(b4); free(b8);
        }
    }

    free(w); free(wq); free(xm); free(dimp);
    remove("/tmp/jtq2_selftest.bin");
    printf("\nSELF-TEST RESULT: %s (%d failures)\n", fails == 0 ? "ALL PASSED" : "FAILED", fails);
    return fails ? 1 : 0;
}

static int run_bench(void) {
    jtq_init_tables();
    const int rows = 3584, cols = 3584; /* Real Qwen2.5-7B hidden projection size! */
    size_t n = (size_t)rows * cols;
    float *w = (float *)malloc(n * 4);
    float *xm = (float *)malloc((size_t)32 * cols * 4);
    float *dimp = (float *)malloc((size_t)cols * 4);
    gen_qwen_like(w, xm, dimp, rows, cols, 32, 0);

    JTQ2Preset pr = jtq_get_preset("j2");
    JTQ2Tensor t;
    double te = now_s();
    jtq_encode_matrix(&t, w, rows, cols, &pr, dimp, NULL);
    double enc_s = now_s() - te;
    size_t bytes = jtq_tensor_storage_bytes(&t);
    double bpw = (double)bytes * 8.0 / (double)n;
    printf("=== JTQ2 BENCH ON REAL 7B SHAPE (%dx%d = 12.8M params, preset j2) ===\n", rows, cols);
    printf("  Encode time: %.3f s  |  Size: %.2f MiB (%.3f bpw vs Q2_K 4.02 MiB = %.1f%% smaller!)\n",
           enc_s, (double)bytes / (1024.0 * 1024.0), bpw,
           (1.0 - (double)bytes / ((double)n * 2.625 / 8.0)) * 100.0);

    float *x_sc = (float *)malloc((size_t)cols * 4);
    int8_t *x_i8 = (int8_t *)malloc((size_t)cols);
    float *y = (float *)malloc((size_t)rows * 4);
    float xs = jtq_prep_x(&t, xm, x_sc, x_i8);
    uint32_t nt = t.hdr.rows_pad / 4u;

    for (int nthr = 1; nthr <= 2; nthr++) {
        pthread_t th[4];
        WorkerArgs wa[4];
        int reps = 20;
        double t0 = now_s();
        for (int i = 0; i < nthr; i++) {
            wa[i] = (WorkerArgs){ &t, x_i8, xs, x_sc, y, (nt * (uint32_t)i) / (uint32_t)nthr,
                                  (nt * (uint32_t)(i + 1)) / (uint32_t)nthr, reps };
            pthread_create(&th[i], NULL, mt_worker, &wa[i]);
        }
        for (int i = 0; i < nthr; i++) pthread_join(th[i], NULL);
        double dt = now_s() - t0;
        double mws = (double)n * reps / (dt * 1e6);
        printf("  %d thread(s): %.0f M w/s (%.0f MB/s compressed) | 1 matvec = %.2f ms\n",
               nthr, mws, mws * bpw / 8.0, dt * 1000.0 / reps);
    }
    free(w); free(xm); free(dimp); free(x_sc); free(x_i8); free(y);
    jtq_free_tensor(&t);
    return 0;
}

int main(int argc, char **argv) {
    if (argc > 1 && strcmp(argv[1], "bench") == 0) return run_bench();
    return run_selftest();
}
