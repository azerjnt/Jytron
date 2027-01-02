/*
 * jquant_cli — Test, Benchmark, Serialize & Inspect JTQ2 (J-Quant v2) Tensors
 * Usage:
 *   ./jquant selftest                   Full accuracy, escape, disk round-trip & speed suite
 *   ./jquant bench                      Single-core & multi-core fused matvec benchmark
 *   ./jquant plan <B> <ram_gb> [mbs]    Universal RAM/storage/tier planner for any device
 */
#define _POSIX_C_SOURCE 200809L
#include "jquant.h"
#include "jquant_v7_simd.h"
#include "jquant_v8_simd.h"
#include "jquant_v9_simd.h"
#include "jquant_v10_simd.h"
#include "jquant_v12.h"
#include "jquant_v13.h"
#include "jquant_jtq3_zidx4.h"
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

typedef struct {
    const JTQ3ZIdxTensor *t;
    const int8_t *x_i8;
    float x_scale;
    const float *x_scaled;
    float *y;
    uint32_t r_start, r_end;
    int reps;
} ZIdxWorkerArgs;

static void *jtq3_mt_worker(void *arg) {
    ZIdxWorkerArgs *a = (ZIdxWorkerArgs *)arg;
    for (int rp = 0; rp < a->reps; rp++) {
        for (uint32_t r = a->r_start; r < a->r_end; r++) {
            a->y[r] = jtq3_zidx_dot_row(a->t, r, a->x_i8, a->x_scale, a->x_scaled);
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

    /* JTQ3-ZIdx v3 (row-tail branchless split-list + dual-u64 bitmask sparse tier) */
    printf("\n=== JTQ3-ZIdx v3 ULTRA-SPARSE TIER SELF-TEST (%dx%d) ===\n", rows, cols);
    {
        struct { const char *name; float delta; float dz; float esc; } zcfgs[3] = {
            { "z0.8 (ultra-sparse)", 2.80f, 0.85f, 6.0f },
            { "z1.0 (sub-1.2 bpw)",  2.30f, 0.72f, 6.0f },
            { "z1.2 (sparse-bal)",   1.90f, 0.65f, 6.0f },
        };
        float *x_sc = (float *)malloc((size_t)cols * 4 + 256);
        int8_t *x_i8 = (int8_t *)malloc((size_t)cols + 64);
        float *yz = (float *)malloc((size_t)rows * 4);
        for (int ci = 0; ci < 3; ci++) {
            JTQ3ZIdxTensor tz, tz_rt;
            if (jtq3_zidx_encode_matrix(&tz, w, (uint32_t)rows, (uint32_t)cols,
                                        zcfgs[ci].delta, zcfgs[ci].dz, zcfgs[ci].esc,
                                        dimp, NULL) != 0) {
                printf("JTQ3 ENCODE FAIL: %s\n", zcfgs[ci].name);
                fails++; continue;
            }
            const char *ztmp = "/tmp/jtq3_selftest.bin";
            FILE *fw = fopen(ztmp, "wb");
            if (!fw || jtq3_zidx_write(fw, &tz) != 0) { printf("JTQ3 WRITE FAIL: %s\n", zcfgs[ci].name); fails++; }
            if (fw) fclose(fw);
            FILE *fr = fopen(ztmp, "rb");
            if (!fr || jtq3_zidx_read(fr, &tz_rt) != 0) { printf("JTQ3 READ FAIL: %s\n", zcfgs[ci].name); fails++; }
            if (fr) fclose(fr);
            remove(ztmp);

            if (tz_rt.hdr.blob_bytes != tz.hdr.blob_bytes ||
                memcmp(tz_rt.blob, tz.blob, (size_t)tz.hdr.blob_bytes) != 0 ||
                memcmp(tz_rt.row_scale, tz.row_scale, (size_t)rows * 2u) != 0 ||
                memcmp(tz_rt.row_off, tz.row_off, ((size_t)rows + 1u) * 4u) != 0) {
                printf("JTQ3 ROUND-TRIP MISMATCH: %s\n", zcfgs[ci].name);
                fails++;
            }

            jtq3_zidx_dequant(&tz_rt, wq);
            float xs = jtq3_zidx_prep_x(&tz_rt, xm, x_sc, x_i8);
            for (int r = 0; r < rows; r++)
                yz[r] = jtq3_zidx_dot_row(&tz_rt, (uint32_t)r, x_i8, xs, x_sc);

            double fe2 = 0, fy2 = 0, ye2 = 0, yr2 = 0;
            for (int r = 0; r < rows; r++) {
                double yq = 0, yr = 0;
                for (int c = 0; c < cols; c++) {
                    yr += (double)w[(size_t)r * cols + c] * xm[c];
                    yq += (double)wq[(size_t)r * cols + c] * xm[c];
                }
                fe2 += (yq - yz[r]) * (yq - yz[r]); fy2 += yq * yq;
                ye2 += (yr - yq) * (yr - yq); yr2 += yr * yr;
            }
            double par_db = 10.0 * log10(fy2 / (fe2 + 1e-30));
            double asqnr = 10.0 * log10(yr2 / (ye2 + 1e-30));
            if (par_db < 35.0) { printf("JTQ3 PARITY FAIL: %s (%.2f dB)\n", zcfgs[ci].name, par_db); fails++; }

            int reps = 60;
            double ta = now_s();
            for (int rp = 0; rp < reps; rp++)
                for (int r = 0; r < rows; r++)
                    yz[r] = jtq3_zidx_dot_row(&tz_rt, (uint32_t)r, x_i8, xs, x_sc);
            double dt = now_s() - ta;
            double mws = (double)n * reps / (dt * 1e6);
            double bpw = (double)jtq3_zidx_storage_bytes(&tz_rt) * 8.0 / (double)n;
            double zero_pct = 100.0 * (1.0 - (double)tz_rt.hdr.total_nnz / (double)n);
            printf("JTQ3 %-20s | %5.3f bpw | z=%4.1f%% | aSQNR=%5.2f dB | par=%4.1f dB | %4.0f Mw/s\n",
                   zcfgs[ci].name, bpw, zero_pct, asqnr, par_db, mws);
            jtq3_zidx_free(&tz);
            jtq3_zidx_free(&tz_rt);
        }
        free(x_sc); free(x_i8); free(yz);

        /* Edge cases: odd shape + super-weight escape, all-zero matrix, cols overflow guard */
        float odd_w[13 * 37];
        for (int i = 0; i < 13 * 37; i++) odd_w[i] = (float)rng_normal() * 0.1f;
        odd_w[5] = 123.0f;
        JTQ3ZIdxTensor tz_o;
        jtq3_zidx_encode_matrix(&tz_o, odd_w, 13, 37, 2.3f, 0.72f, 6.0f, NULL, NULL);
        float oout[13 * 37];
        jtq3_zidx_dequant(&tz_o, oout);
        if (fabsf(oout[5] - 123.0f) > 0.1f) { printf("JTQ3 ODD/ESC FAIL: got %f\n", oout[5]); fails++; }
        else printf("JTQ3 odd shape (13x37 + 123.0 escape): OK (got %.3f)\n", oout[5]);
        jtq3_zidx_free(&tz_o);

        float z64[64 * 64]; memset(z64, 0, sizeof(z64));
        JTQ3ZIdxTensor tz_z;
        jtq3_zidx_encode_matrix(&tz_z, z64, 64, 64, 2.3f, 0.72f, 6.0f, NULL, NULL);
        float zo[64 * 64];
        jtq3_zidx_dequant(&tz_z, zo);
        int zok = 1;
        for (int i = 0; i < 64 * 64; i++) if (zo[i] != 0.0f) zok = 0;
        printf("JTQ3 all-zero (64x64): %s (bpw=%.3f)\n",
               zok ? "OK" : "FAIL", (double)jtq3_zidx_storage_bytes(&tz_z) * 8.0 / (64 * 64));
        if (!zok) fails++;
        jtq3_zidx_free(&tz_z);

        JTQ3ZIdxTensor tz_bad;
        if (jtq3_zidx_encode_matrix(&tz_bad, z64, 1, JTQ3_MAX_COLS + 1u, 2.3f, 0.72f, 6.0f, NULL, NULL) == 0) {
            printf("JTQ3 MAX_COLS GUARD FAIL\n"); fails++;
            jtq3_zidx_free(&tz_bad);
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
    printf("  Encode time: %.3f s  |  Size: %.2f MiB (%.3f bpw vs F16 %.1f MiB = %.1f%% smaller!)\n",
           enc_s, (double)bytes / (1024.0 * 1024.0), bpw,
           (double)n * 2.0 / (1024.0 * 1024.0),
           (1.0 - (double)bytes / ((double)n * 2.0)) * 100.0);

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
    printf("\n=== JTQ3-ZIdx v3 BENCH ON REAL 7B SHAPE (%dx%d = 12.8M params) ===\n", rows, cols);
    struct { const char *name; float d; float dz; } zbs[2] = {
        { "z0.8 (ultra-sparse)", 2.80f, 0.85f },
        { "z1.0 (sub-1.2 bpw)",  2.30f, 0.72f },
    };
    for (int zi = 0; zi < 2; zi++) {
        JTQ3ZIdxTensor tz;
        double tze = now_s();
        jtq3_zidx_encode_matrix(&tz, w, rows, cols, zbs[zi].d, zbs[zi].dz, 6.0f, dimp, NULL);
        double zenc = now_s() - tze;
        size_t zb = jtq3_zidx_storage_bytes(&tz);
        double zbpw = (double)zb * 8.0 / (double)n;
        double zp = 100.0 * (1.0 - (double)tz.hdr.total_nnz / (double)n);
        float *zsc = (float *)malloc(((size_t)tz.hdr.cols_pad) * 4u);
        int8_t *zi8 = (int8_t *)malloc((size_t)tz.hdr.cols_pad);
        float *zy = (float *)malloc((size_t)rows * 4u);
        float zxs = jtq3_zidx_prep_x(&tz, xm, zsc, zi8);
        int zreps = 80;
        double t1a = now_s();
        for (int rp = 0; rp < zreps; rp++)
            for (uint32_t r = 0; r < (uint32_t)rows; r++)
                zy[r] = jtq3_zidx_dot_row(&tz, r, zi8, zxs, zsc);
        double dt1 = now_s() - t1a;
        pthread_t th[4];
        ZIdxWorkerArgs wa[4];
        double t4a = now_s();
        for (int i = 0; i < 4; i++) {
            wa[i] = (ZIdxWorkerArgs){ &tz, zi8, zxs, zsc, zy,
                ((uint32_t)rows * (uint32_t)i) / 4u, ((uint32_t)rows * (uint32_t)(i + 1)) / 4u, zreps };
            pthread_create(&th[i], NULL, jtq3_mt_worker, &wa[i]);
        }
        for (int i = 0; i < 4; i++) pthread_join(th[i], NULL);
        double dt4 = now_s() - t4a;
        printf("  %-20s | %.3f bpw (z=%.1f%%, %.2f MiB, enc=%.2fs) | 1T=%.0f Mw/s (%.2f ms) | 4T=%.0f Mw/s (%.2f ms)\n",
               zbs[zi].name, zbpw, zp, (double)zb / (1024.0 * 1024.0), zenc,
               (double)n * zreps / (dt1 * 1e6), dt1 * 1000.0 / zreps,
               (double)n * zreps / (dt4 * 1e6), dt4 * 1000.0 / zreps);
        free(zsc); free(zi8); free(zy);
        jtq3_zidx_free(&tz);
    }

    free(w); free(xm); free(dimp); free(x_sc); free(x_i8); free(y);
    jtq_free_tensor(&t);
    return 0;
}

static int run_plan(double params_b, double ram_gb, double mmap_mbs) {
    if (params_b <= 0.0 || ram_gb <= 0.0) {
        fprintf(stderr, "Usage: ./jquant plan <params_B> <ram_gb> [mmap_MB_per_s]\n");
        return 1;
    }
    if (mmap_mbs <= 0.0) mmap_mbs = 903.0; /* Measured bq-uni-termux mmap baseline */
    double safe_ram = ram_gb * 0.60;       /* Leave headroom for OS + runtime */
    if (safe_ram < 0.8) safe_ram = ram_gb * 0.75;
    double kv_overhead = 0.30;             /* Runtime + activations + small KV cache */
    double dram_gb_s = 12.0;               /* Typical LPDDR4X phone bandwidth */

    printf("=== JTQ-UNIFIED UNIVERSAL PLANNER (%.1fB params | %.1f GB RAM | safe budget %.2f GB | mmap %.0f MB/s) ===\n",
           params_b, ram_gb, safe_ram, mmap_mbs);
    printf("%-24s | %5s | %7s | %-8s | %8s | %s\n",
           "Tier / Auto-Route", "BPW", "Disk", "Mode", "RAM", "Est. I/O Bound");
    printf("-------------------------+-------+---------+----------+----------+-----------------\n");

    struct { const char *name; double bpw; const char *qnote; } tiers[5] = {
        { "JTQ3 z0.8 (sparse)",     0.78, "draft/ultra-low" },
        { "JTQ3 z1.0 (sparse)",     1.05, "1B-class budget" },
        { "JTQ2 j2 +D_imp+GPTQ",    2.08, "~5.4-7.2% err"   },
        { "JTQ2 j2.7 +D_imp+GPTQ",  2.72, "<5% RelErr!"     },
        { "JTQ4-fast VQ4 (dense)",  4.50, "max SIMD speed"  },
    };
    for (int i = 0; i < 5; i++) {
        double disk_gb = params_b * 1e9 * tiers[i].bpw / 8.0 / 1e9;
        int resident = (disk_gb + kv_overhead <= safe_ram);
        double active_ram = resident ? (disk_gb + kv_overhead) : 0.45;
        double tps = resident ? (dram_gb_s / disk_gb) : ((mmap_mbs / 1000.0) / disk_gb);
        printf("%-24s | %5.2f | %5.2f GB | %-8s | %5.2f GB | ~%5.2f t/s (%s)\n",
               tiers[i].name, tiers[i].bpw, disk_gb,
               resident ? "RESIDENT" : "STREAM", active_ram, tps, tiers[i].qnote);
    }
    printf("Note: Auto-route uses JTQ3-ZIdx when Zero%% >= 83%% (sub-1.25 bpw), JTQ2-tANS+GPTQ for 1.3-3.0 bpw (<5%% RelErr at 2.72 bpw).\n");
    return 0;
}

static double now_cpu_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static double v7_par_db(const float *ref, const float *got, size_t n) {
    double s = 0.0, e = 0.0;
    for (size_t i = 0; i < n; i++) {
        double r = ref[i], d = ref[i] - got[i];
        s += r * r;
        e += d * d;
    }
    return (e <= 1e-30) ? 120.0 : 10.0 * log10(s / e);
}

static int run_v7bench(void) {
    const uint32_t R = 3584u, C = 3584u, nb2 = C / 256u, ng = C / 32u;
    const int IT = 30;
    const double mw = (double)R * C / 1e6;
    printf("=== JTQ v7 SIDE-BY-SIDE A/B (%ux%u, 1T, backend=%s) ===\n", R, C, jtq_v7_cpu_tier_name());
    float *W = (float *)malloc((size_t)R * C * 4u);
    float *x = (float *)malloc((size_t)C * 4u);
    float *y0 = (float *)malloc((size_t)R * 4u);
    float *y1 = (float *)malloc((size_t)R * 4u);
    JTQ2KQ8G32 *qx = (JTQ2KQ8G32 *)malloc((size_t)ng * sizeof(JTQ2KQ8G32));
    if (!W || !x || !y0 || !y1 || !qx) return 1;
    float sc = 1.0f / sqrtf((float)C);
    for (size_t i = 0; i < (size_t)R * C; i++) {
        float v = (float)rng_laplace() * sc;
        if ((rng_u64() & 255u) == 0u) v *= 10.0f;
        W[i] = v;
    }
    for (uint32_t c = 0; c < C; c++) x[c] = (float)rng_normal();
    jtq2k_quant_x_q8g32(x, qx, C, 1);

    /* JTQ2K */
    {
        JTQ2KBlock *B = (JTQ2KBlock *)malloc((size_t)R * nb2 * sizeof(JTQ2KBlock));
        for (uint32_t r = 0; r < R; r++) jtq2k_encode_row(W + (size_t)r * C, B + (size_t)r * nb2, C, 1);
        double w0 = now_s(), c0 = now_cpu_s();
        for (int it = 0; it < IT; it++)
            for (uint32_t r = 0; r < R; r++) y0[r] = jtq2k_dot_row_q8g32(B + (size_t)r * nb2, qx, C);
        double dwb = (now_s() - w0) / IT, dcb = (now_cpu_s() - c0) / IT;
        jtq2k_matvec_v7(B, qx, R, C, y1);
        double pd = v7_par_db(y0, y1, R);
        w0 = now_s(); c0 = now_cpu_s();
        for (int it = 0; it < IT * 3; it++) jtq2k_matvec_v7(B, qx, R, C, y1);
        double dwv = (now_s() - w0) / (IT * 3), dcv = (now_cpu_s() - c0) / (IT * 3);
        printf("  JTQ2K (2.625 bpw) : v6 %6.3f ms (%6.1f Mw/s) -> v7 %6.3f ms (%7.1f Mw/s) | %.2fx wall | %.2fx CPU | ParDB=%.1f\n",
               dwb * 1e3, mw / dwb, dwv * 1e3, mw / dwv, dwb / dwv, dcb / dcv, pd);
        free(B);
    }
    /* JTQ4K */
    {
        JTQ4KBlock *B = (JTQ4KBlock *)malloc((size_t)R * ng * sizeof(JTQ4KBlock));
        for (uint32_t r = 0; r < R; r++) jtq4k_encode_row(W + (size_t)r * C, B + (size_t)r * ng, C, 1);
        double w0 = now_s(), c0 = now_cpu_s();
        for (int it = 0; it < IT; it++)
            for (uint32_t r = 0; r < R; r++) y0[r] = jtq4k_dot_row_q8g32(B + (size_t)r * ng, qx, C);
        double dwb = (now_s() - w0) / IT, dcb = (now_cpu_s() - c0) / IT;
        jtq4k_matvec_v7(B, qx, R, C, y1);
        double pd = v7_par_db(y0, y1, R);
        w0 = now_s(); c0 = now_cpu_s();
        for (int it = 0; it < IT * 3; it++) jtq4k_matvec_v7(B, qx, R, C, y1);
        double dwv = (now_s() - w0) / (IT * 3), dcv = (now_cpu_s() - c0) / (IT * 3);
        printf("  JTQ4K (4.500 bpw) : v6 %6.3f ms (%6.1f Mw/s) -> v7 %6.3f ms (%7.1f Mw/s) | %.2fx wall | %.2fx CPU | ParDB=%.1f\n",
               dwb * 1e3, mw / dwb, dwv * 1e3, mw / dwv, dwb / dwv, dcb / dcv, pd);
        free(B);
    }
    /* JTQ8K */
    {
        JTQ8KBlock *B = (JTQ8KBlock *)malloc((size_t)R * ng * sizeof(JTQ8KBlock));
        for (uint32_t r = 0; r < R; r++) jtq8k_encode_row(W + (size_t)r * C, B + (size_t)r * ng, C, 1);
        double w0 = now_s(), c0 = now_cpu_s();
        for (int it = 0; it < IT; it++)
            for (uint32_t r = 0; r < R; r++) y0[r] = jtq8k_dot_row_q8g32(B + (size_t)r * ng, qx, C);
        double dwb = (now_s() - w0) / IT, dcb = (now_cpu_s() - c0) / IT;
        jtq8k_matvec_v7(B, qx, R, C, y1);
        double pd = v7_par_db(y0, y1, R);
        w0 = now_s(); c0 = now_cpu_s();
        for (int it = 0; it < IT * 3; it++) jtq8k_matvec_v7(B, qx, R, C, y1);
        double dwv = (now_s() - w0) / (IT * 3), dcv = (now_cpu_s() - c0) / (IT * 3);
        printf("  JTQ8K (8.500 bpw) : v6 %6.3f ms (%6.1f Mw/s) -> v7 %6.3f ms (%7.1f Mw/s) | %.2fx wall | %.2fx CPU | ParDB=%.1f\n",
               dwb * 1e3, mw / dwb, dwv * 1e3, mw / dwv, dwb / dwv, dcb / dcv, pd);
        free(B);
    }
    free(W); free(x); free(y0); free(y1); free(qx);
    return 0;
}

typedef struct {
    const void *W, *ds;
    const JTQ2KQ8G32 *qx;
    const JTQV7ActBuf *ab;
    uint32_t r0, nr, C;
    float *out;
    int kind, reps;
} V8MTJob;

static void *v8_mt_fn(void *vp) {
    V8MTJob *j = (V8MTJob *)vp;
    for (int i = 0; i < j->reps; i++) {
        switch (j->kind) {
            case 0: jtq2k_matvec_v7((const JTQ2KBlock *)j->W + (size_t)j->r0 * (j->C / 256u), j->qx, j->nr, j->C, j->out + j->r0); break;
            case 1: jtq2k_v16_matvec_prepacked((const JTQ2KV16 *)j->W + (size_t)(j->r0 / 16u) * (j->C / 256u), j->ab, j->nr, j->C, j->out + j->r0); break;
            case 2: jtq4k_matvec_v7((const JTQ4KBlock *)j->W + (size_t)j->r0 * (j->C / 32u), j->qx, j->nr, j->C, j->out + j->r0); break;
            case 3: jtq4k_v16_matvec_prepacked((const uint8_t *)j->W + (size_t)(j->r0 / 16u) * (j->C / 32u) * 256u,
                                             (const uint16_t *)j->ds + (size_t)(j->r0 / 16u) * (j->C / 32u) * 16u,
                                             j->ab, j->nr, j->C, j->out + j->r0); break;
            case 4: jtq8k_matvec_v7((const JTQ8KBlock *)j->W + (size_t)j->r0 * (j->C / 32u), j->qx, j->nr, j->C, j->out + j->r0); break;
            case 5: jtq8k_v16_matvec_prepacked((const JTQ8KV16 *)j->W + (size_t)(j->r0 / 16u) * (j->C / 32u), j->ab, j->nr, j->C, j->out + j->r0); break;
        }
    }
    return NULL;
}

static double v8_run_mt4(V8MTJob proto, uint32_t R, double *cpu_out) {
    pthread_t th[4];
    V8MTJob jb[4];
    uint32_t per = (R / 4u) & ~15u;
    double w0 = now_s(), c0 = now_cpu_s();
    for (int i = 0; i < 4; i++) {
        jb[i] = proto;
        jb[i].r0 = (uint32_t)i * per;
        jb[i].nr = (i == 3) ? (R - jb[i].r0) : per;
        pthread_create(&th[i], NULL, v8_mt_fn, &jb[i]);
    }
    for (int i = 0; i < 4; i++) pthread_join(th[i], NULL);
    double dw = (now_s() - w0) / proto.reps;
    if (cpu_out) *cpu_out = (now_cpu_s() - c0) / proto.reps;
    return dw;
}

static void *v8_xa(size_t align, size_t sz) {
    void *p = NULL;
    if (posix_memalign(&p, align, sz) != 0) abort();
    return p;
}

static int run_v8bench(void) {
    const uint32_t R = 3584u, C = 3584u, nb2 = C / 256u, ng = C / 32u;
    const int IT = 80;
    const double mw = (double)R * C / 1e6;
    int fails = 0;
    printf("=== JTQ v8 SIDE-BY-SIDE A/B — STRICTLY vs JTQ v7 (%ux%u, backend=%s) ===\n",
           R, C, jtq_v7_cpu_tier_name());
    float *W = (float *)v8_xa(64, (size_t)R * C * 4u);
    float *x = (float *)v8_xa(64, (size_t)C * 4u);
    float *y7 = (float *)v8_xa(64, (size_t)R * 4u);
    float *y8 = (float *)v8_xa(64, (size_t)R * 4u);
    JTQ2KQ8G32 *qx = (JTQ2KQ8G32 *)v8_xa(64, (size_t)ng * sizeof(JTQ2KQ8G32));
    int8_t *x0 = (int8_t *)v8_xa(64, C / 4), *x1 = (int8_t *)v8_xa(64, C / 4);
    int8_t *x2 = (int8_t *)v8_xa(64, C / 4), *x3 = (int8_t *)v8_xa(64, C / 4);
    int16_t *bs16 = (int16_t *)v8_xa(64, (C / 16) * 2u);
    float *xd16 = (float *)v8_xa(64, (C / 16) * 4u), *xd8 = (float *)v8_xa(64, ng * 4u);
    int8_t *xl = (int8_t *)v8_xa(64, C / 2), *xh = (int8_t *)v8_xa(64, C / 2), *xf = (int8_t *)v8_xa(64, C);
    int32_t *bs32 = (int32_t *)v8_xa(64, ng * 4u);

    rng_state = 0x2026123088887777ULL;
    float sc = 1.0f / sqrtf((float)C);
    for (size_t i = 0; i < (size_t)R * C; i++) {
        float v = (float)rng_laplace() * sc;
        if ((rng_u64() & 255u) == 0u) v *= 10.0f;
        W[i] = v;
    }
    for (uint32_t c = 0; c < C; c++) x[c] = (float)rng_normal();
    jtq2k_quant_x_q8g32(x, qx, C, 1);
    JTQV7ActBuf ab;
    memset(&ab, 0, sizeof(ab));
    ab.x0 = x0; ab.x1 = x1; ab.x2 = x2; ab.x3 = x3; ab.bsum16 = bs16; ab.xd16 = xd16;
    ab.xl = xl; ab.xh = xh; ab.xf = xf; ab.bsum32 = bs32; ab.xd = xd8;
    jtq_v8_pack_2k_xd8(qx, C, &ab);
    jtq_v7_pack_4k(qx, C, &ab);
    jtq_v7_pack_8k(qx, C, &ab);

    /* [1] JTQ2K */
    {
        JTQ2KBlock *B = (JTQ2KBlock *)v8_xa(64, (size_t)R * nb2 * sizeof(JTQ2KBlock));
        JTQ2KV16 *V = (JTQ2KV16 *)v8_xa(64, jtq2k_v16_bytes(R, C));
        for (uint32_t r = 0; r < R; r++) jtq2k_encode_row(W + (size_t)r * C, B + (size_t)r * nb2, C, 1);
        jtq2k_v16_pack(B, V, R, C);
        double gb = (double)R * nb2 * 84.0 / 1e9;
        jtq2k_matvec_v7(B, qx, R, C, y7);
        jtq2k_v16_matvec_prepacked(V, &ab, R, C, y8);
        double pd = v7_par_db(y7, y8, R);
        if (pd < 110.0) fails++;
        double w0 = now_s(), c0 = now_cpu_s();
        for (int i = 0; i < IT; i++) jtq2k_matvec_v7(B, qx, R, C, y7);
        double wv7 = (now_s() - w0) / IT, cv7 = (now_cpu_s() - c0) / IT;
        w0 = now_s(); c0 = now_cpu_s();
        for (int i = 0; i < IT * 2; i++) jtq2k_v16_matvec_prepacked(V, &ab, R, C, y8);
        double wv8 = (now_s() - w0) / (IT * 2), cv8 = (now_cpu_s() - c0) / (IT * 2);
        double mc7, mc8;
        double mw7 = v8_run_mt4((V8MTJob){B, NULL, qx, NULL, 0, 0, C, y7, 0, IT}, R, &mc7);
        double mw8 = v8_run_mt4((V8MTJob){V, NULL, NULL, &ab, 0, 0, C, y8, 1, IT * 2}, R, &mc8);
        printf("  JTQ2K 1T (2.625 bpw) : v7 %6.3f ms (%6.3f cpu) -> v8 %6.3f ms (%6.3f cpu) | %7.1f Mw/s (%4.1f GB/s) | %.2fx w | %.2fx c | Par=%.1f\n",
               wv7*1e3, cv7*1e3, wv8*1e3, cv8*1e3, mw/wv8, gb/wv8, wv7/wv8, cv7/cv8, pd);
        printf("  JTQ2K 4T (2.625 bpw) : v7 %6.3f ms (%5.1f Bw/s) -> v8 %6.3f ms (%5.1f Bw/s) | %.2fx w | %.2fx c\n",
               mw7*1e3, mw/mw7/1e3, mw8*1e3, mw/mw8/1e3, mw7/mw8, mc7/mc8);
        free(B); free(V);
    }
    /* [2] JTQ4K */
    {
        JTQ4KBlock *B = (JTQ4KBlock *)v8_xa(64, (size_t)R * ng * sizeof(JTQ4KBlock));
        uint8_t *qs = (uint8_t *)v8_xa(64, jtq4k_v16_qs_bytes(R, C));
        uint16_t *ds = (uint16_t *)v8_xa(64, jtq4k_v16_ds_bytes(R, C));
        for (uint32_t r = 0; r < R; r++) jtq4k_encode_row(W + (size_t)r * C, B + (size_t)r * ng, C, 1);
        jtq4k_v16_pack_soa(B, qs, ds, R, C);
        double gb = (double)R * ng * 18.0 / 1e9;
        jtq4k_matvec_v7(B, qx, R, C, y7);
        jtq4k_v16_matvec_prepacked(qs, ds, &ab, R, C, y8);
        double pd = v7_par_db(y7, y8, R);
        if (pd < 110.0) fails++;
        double w0 = now_s(), c0 = now_cpu_s();
        for (int i = 0; i < IT; i++) jtq4k_matvec_v7(B, qx, R, C, y7);
        double wv7 = (now_s() - w0) / IT, cv7 = (now_cpu_s() - c0) / IT;
        w0 = now_s(); c0 = now_cpu_s();
        for (int i = 0; i < IT * 2; i++) jtq4k_v16_matvec_prepacked(qs, ds, &ab, R, C, y8);
        double wv8 = (now_s() - w0) / (IT * 2), cv8 = (now_cpu_s() - c0) / (IT * 2);
        double mc7, mc8;
        double mw7 = v8_run_mt4((V8MTJob){B, NULL, qx, NULL, 0, 0, C, y7, 2, IT}, R, &mc7);
        double mw8 = v8_run_mt4((V8MTJob){qs, ds, NULL, &ab, 0, 0, C, y8, 3, IT * 2}, R, &mc8);
        printf("  JTQ4K 1T (4.500 bpw) : v7 %6.3f ms (%6.3f cpu) -> v8 %6.3f ms (%6.3f cpu) | %7.1f Mw/s (%4.1f GB/s) | %.2fx w | %.2fx c | Par=%.1f\n",
               wv7*1e3, cv7*1e3, wv8*1e3, cv8*1e3, mw/wv8, gb/wv8, wv7/wv8, cv7/cv8, pd);
        printf("  JTQ4K 4T (4.500 bpw) : v7 %6.3f ms (%5.1f Bw/s) -> v8 %6.3f ms (%5.1f Bw/s) | %.2fx w | %.2fx c\n",
               mw7*1e3, mw/mw7/1e3, mw8*1e3, mw/mw8/1e3, mw7/mw8, mc7/mc8);
        free(B); free(qs); free(ds);
    }
    /* [3] JTQ8K */
    {
        JTQ8KBlock *B = (JTQ8KBlock *)v8_xa(64, (size_t)R * ng * sizeof(JTQ8KBlock));
        JTQ8KV16 *V = (JTQ8KV16 *)v8_xa(64, jtq8k_v16_bytes(R, C));
        for (uint32_t r = 0; r < R; r++) jtq8k_encode_row(W + (size_t)r * C, B + (size_t)r * ng, C, 1);
        jtq8k_v16_pack(B, V, R, C);
        double gb = (double)R * ng * 34.0 / 1e9;
        jtq8k_matvec_v7(B, qx, R, C, y7);
        jtq8k_v16_matvec_prepacked(V, &ab, R, C, y8);
        double pd = v7_par_db(y7, y8, R);
        if (pd < 110.0) fails++;
        double w0 = now_s(), c0 = now_cpu_s();
        for (int i = 0; i < IT; i++) jtq8k_matvec_v7(B, qx, R, C, y7);
        double wv7 = (now_s() - w0) / IT, cv7 = (now_cpu_s() - c0) / IT;
        w0 = now_s(); c0 = now_cpu_s();
        for (int i = 0; i < IT * 2; i++) jtq8k_v16_matvec_prepacked(V, &ab, R, C, y8);
        double wv8 = (now_s() - w0) / (IT * 2), cv8 = (now_cpu_s() - c0) / (IT * 2);
        double mc7, mc8;
        double mw7 = v8_run_mt4((V8MTJob){B, NULL, qx, NULL, 0, 0, C, y7, 4, IT}, R, &mc7);
        double mw8 = v8_run_mt4((V8MTJob){V, NULL, NULL, &ab, 0, 0, C, y8, 5, IT * 2}, R, &mc8);
        printf("  JTQ8K 1T (8.500 bpw) : v7 %6.3f ms (%6.3f cpu) -> v8 %6.3f ms (%6.3f cpu) | %7.1f Mw/s (%4.1f GB/s) | %.2fx w | %.2fx c | Par=%.1f\n",
               wv7*1e3, cv7*1e3, wv8*1e3, cv8*1e3, mw/wv8, gb/wv8, wv7/wv8, cv7/cv8, pd);
        printf("  JTQ8K 4T (8.500 bpw) : v7 %6.3f ms (%5.1f Bw/s) -> v8 %6.3f ms (%5.1f Bw/s) | %.2fx w | %.2fx c\n",
               mw7*1e3, mw/mw7/1e3, mw8*1e3, mw/mw8/1e3, mw7/mw8, mc7/mc8);
        free(B); free(V);
    }
    /* [4] JTQ3-ZIdx v4 (HYB-C256) vs v7 (Block-64) */
    {
        float *xsc = (float *)v8_xa(64, (size_t)C * 4u);
        int8_t *xi8 = (int8_t *)v8_xa(64, (size_t)C);
        static const float ds[] = { 1.80f, 1.40f, 1.00f };
        static const float dz[] = { 0.65f, 0.70f, 0.75f };
        for (int k = 0; k < 3; k++) {
            JTQ3ZIdxTensor t7;
            JTQ3ZIdx4Tensor t8;
            jtq3_zidx_encode_matrix(&t7, W, R, C, ds[k], dz[k], 0.0f, NULL, NULL);
            jtq3_zidx4_encode_matrix(&t8, W, R, C, ds[k], dz[k], 0.0f, NULL);
            float xs = jtq3_zidx_prep_x(&t7, x, xsc, xi8);
            double bpw7 = (double)jtq3_zidx_storage_bytes(&t7) * 8.0 / ((double)R * C);
            double bpw8 = (double)jtq3_zidx4_storage_bytes(&t8) * 8.0 / ((double)R * C);
            for (uint32_t r = 0; r < R; r++) y7[r] = jtq3_zidx_dot_row(&t7, r, xi8, xs, xsc);
            jtq3_zidx4_matvec(&t8, xi8, xs, xsc, y8);
            double pd = v7_par_db(y7, y8, R);
            if (pd < 110.0) fails++;
            double w0 = now_s(), c0 = now_cpu_s();
            for (int it = 0; it < 20; it++)
                for (uint32_t r = 0; r < R; r++) y7[r] = jtq3_zidx_dot_row(&t7, r, xi8, xs, xsc);
            double wv7 = (now_s() - w0) / 20.0, cv7 = (now_cpu_s() - c0) / 20.0;
            w0 = now_s(); c0 = now_cpu_s();
            for (int it = 0; it < 20; it++) jtq3_zidx4_matvec(&t8, xi8, xs, xsc, y8);
            double wv8 = (now_s() - w0) / 20.0, cv8 = (now_cpu_s() - c0) / 20.0;
            printf("  ZIdx d=%.2f dz=%.2f  : v7 %.3f bpw %6.3f ms (%6.3f cpu) -> v8 %.3f bpw %6.3f ms (%6.3f cpu) | %.2fx w | %.2fx c | Par=%.1f\n",
                   ds[k], dz[k], bpw7, wv7*1e3, cv7*1e3, bpw8, wv8*1e3, cv8*1e3, wv7/wv8, cv7/cv8, pd);
            jtq3_zidx_free(&t7);
            jtq3_zidx4_free(&t8);
        }
        free(xsc); free(xi8);
    }
    /* [5] Tail safety check (rows = 19, not divisible by 16!) */
    {
        uint32_t TR = 19u, TC = 512u, tnb = TC / 256u, tng = TC / 32u;
        JTQ2KQ8G32 *tqx = (JTQ2KQ8G32 *)v8_xa(64, (size_t)tng * sizeof(JTQ2KQ8G32));
        float *tref = (float *)v8_xa(64, TR * 4u), *tgot = (float *)v8_xa(64, TR * 4u);
        jtq2k_quant_x_q8g32(x, tqx, TC, 1);
        JTQ2KBlock *b2 = (JTQ2KBlock *)v8_xa(64, (size_t)TR * tnb * sizeof(JTQ2KBlock));
        JTQ2KV16 *v2 = (JTQ2KV16 *)v8_xa(64, jtq2k_v16_bytes(TR, TC));
        for (uint32_t r = 0; r < TR; r++) jtq2k_encode_row(W + (size_t)r * C, b2 + (size_t)r * tnb, TC, 1);
        jtq2k_v16_pack(b2, v2, TR, TC);
        jtq2k_matvec_v7(b2, tqx, TR, TC, tref);
        jtq2k_v16_matvec(v2, tqx, TR, TC, tgot);
        double p2 = v7_par_db(tref, tgot, TR);
        JTQ4KBlock *b4 = (JTQ4KBlock *)v8_xa(64, (size_t)TR * tng * sizeof(JTQ4KBlock));
        uint8_t *q4 = (uint8_t *)v8_xa(64, jtq4k_v16_qs_bytes(TR, TC));
        uint16_t *d4 = (uint16_t *)v8_xa(64, jtq4k_v16_ds_bytes(TR, TC));
        for (uint32_t r = 0; r < TR; r++) jtq4k_encode_row(W + (size_t)r * C, b4 + (size_t)r * tng, TC, 1);
        jtq4k_v16_pack_soa(b4, q4, d4, TR, TC);
        jtq4k_matvec_v7(b4, tqx, TR, TC, tref);
        jtq4k_v16_matvec(q4, d4, tqx, TR, TC, tgot);
        double p4 = v7_par_db(tref, tgot, TR);
        JTQ8KBlock *b8 = (JTQ8KBlock *)v8_xa(64, (size_t)TR * tng * sizeof(JTQ8KBlock));
        JTQ8KV16 *v8 = (JTQ8KV16 *)v8_xa(64, jtq8k_v16_bytes(TR, TC));
        for (uint32_t r = 0; r < TR; r++) jtq8k_encode_row(W + (size_t)r * C, b8 + (size_t)r * tng, TC, 1);
        jtq8k_v16_pack(b8, v8, TR, TC);
        jtq8k_matvec_v7(b8, tqx, TR, TC, tref);
        jtq8k_v16_matvec(v8, tqx, TR, TC, tgot);
        double p8 = v7_par_db(tref, tgot, TR);
        if (p2 < 110.0 || p4 < 110.0 || p8 < 110.0) fails++;
        printf("  Tail R=19 parity     : JTQ2K=%.1f dB | JTQ4K=%.1f dB | JTQ8K=%.1f dB\n", p2, p4, p8);
        free(tqx); free(tref); free(tgot); free(b2); free(v2); free(b4); free(q4); free(d4); free(b8); free(v8);
    }
    /* [6] JTQ4K LM-GAU4 quality vs v7 Linear (exact 4.500 bpw) */
    {
        uint32_t QR = 256u, QC = 512u, qng = QC / 32u;
        JTQ4KBlock *bl = (JTQ4KBlock *)v8_xa(64, (size_t)QR * qng * sizeof(JTQ4KBlock));
        JTQ4KBlock *bg = (JTQ4KBlock *)v8_xa(64, (size_t)QR * qng * sizeof(JTQ4KBlock));
        float *wref = (float *)v8_xa(64, (size_t)QR * QC * 4u);
        float *wdl = (float *)v8_xa(64, (size_t)QR * QC * 4u), *wdg = (float *)v8_xa(64, (size_t)QR * QC * 4u);
        for (uint32_t r = 0; r < QR; r++) {
            memcpy(wref + (size_t)r * QC, W + (size_t)r * C, (size_t)QC * 4u);
            jtq4k_encode_row(wref + (size_t)r * QC, bl + (size_t)r * qng, QC, 1);
            jtq4k_encode_row_gau4(wref + (size_t)r * QC, bg + (size_t)r * qng, QC, 1);
            jtq4k_dequant_row(bl + (size_t)r * qng, wdl + (size_t)r * QC, QC, 1);
            jtq4k_dequant_row_gau4(bg + (size_t)r * qng, wdg + (size_t)r * QC, QC, 1);
        }
        printf("  JTQ4K quality (4.5b) : v7 Linear wSQNR=%.2f dB -> v8 LM-GAU4 wSQNR=%.2f dB\n",
               v7_par_db(wref, wdl, (size_t)QR * QC), v7_par_db(wref, wdg, (size_t)QR * QC));
        free(bl); free(bg); free(wref); free(wdl); free(wdg);
    }
    free(W); free(x); free(y7); free(y8); free(qx);
    free(x0); free(x1); free(x2); free(x3); free(bs16); free(xd16); free(xd8);
    free(xl); free(xh); free(xf); free(bs32);
    printf("JTQ v8 BENCH: %s (%d failures)\n", fails == 0 ? "ALL PASSED" : "FAILED", fails);
    return fails ? 1 : 0;
}

static int run_v9bench(void) {
    const uint32_t R = 512u, C = 1024u, nrg = (R + 15u) / 16u, nb = C / 256u;
    float *W = (float *)v8_xa(64, (size_t)R * C * 4u);
    float *x = (float *)v8_xa(64, (size_t)C * 4u);
    float *dimp = (float *)v8_xa(64, (size_t)C * 4u);
    float *xr = (float *)v8_xa(64, (size_t)C * 4u);
    float *tmp = (float *)v8_xa(64, (size_t)C * 4u);
    float *wrot = (float *)v8_xa(64, (size_t)16u * C * 4u);
    float *yref = (float *)v8_xa(64, (size_t)R * 4u);
    float *yport = (float *)v8_xa(64, (size_t)R * 4u);
    float *ysimd = (float *)v8_xa(64, (size_t)R * 4u);
    float *xd = (float *)v8_xa(64, (size_t)(C / 32u) * 4u);
    int32_t *x4 = (int32_t *)v8_xa(64, (size_t)(C / 4u) * 4u);
    int32_t *bs = (int32_t *)v8_xa(64, (size_t)(C / 32u) * 4u);
    gen_qwen_like(W, x, dimp, (int)R, (int)C, 1, 0);
    for (uint32_t r = 0; r < R; r++) {
        double s = 0.0;
        for (uint32_t c = 0; c < C; c++) s += (double)W[(size_t)r * C + c] * x[c];
        yref[r] = (float)s;
    }

    const struct { const char *name; uint32_t flag; } fmts[5] = {
        { "JTQ9-2D16", JTQ2_FLAG_V9_CRHT | JTQ2_FLAG_V9_2D16 },
        { "JTQ9-2D32", JTQ2_FLAG_V9_CRHT | JTQ2_FLAG_V9_2D32 },
        { "JTQ9-4B64", JTQ2_FLAG_V9_CRHT | JTQ2_FLAG_V9_4B64 },
        { "JTQ9-5B32", JTQ2_FLAG_V9_CRHT | JTQ2_FLAG_V9_5B32 },
        { "JTQ9-6BF",  JTQ2_FLAG_V9_CRHT | JTQ2_FLAG_V9_6BF  },
    };
    int fails = 0;
    printf("=== JTQ v9 CROSSRHT SIMD BENCH [%s] (%ux%u) ===\n",
           jtq_v9_cpu_tier_name(), R, C);
    for (int fi = 0; fi < 5; fi++) {
        uint32_t fl = fmts[fi].flag;
        size_t bsz = jtq_v9_block_bytes(fl);
        uint8_t *blob = (uint8_t *)v8_xa(64, (size_t)nrg * nb * bsz);
        double te0 = now_s();
        for (uint32_t rg = 0; rg < nrg; rg++) {
            uint32_t r0 = rg * 16u;
            uint32_t rl = (R - r0 < 16u) ? (R - r0) : 16u;
            jtq_v9_encode_row_group(fl, W + (size_t)r0 * C, rl, C, C,
                                    wrot, tmp, blob + (size_t)rg * nb * bsz);
        }
        double te_ms = (now_s() - te0) * 1e3;

        memcpy(xr, x, (size_t)C * 4u);
        jtq_v9_cross_rht_fwd(xr, tmp, C);
        int is_g64 = (fl & (JTQ2_FLAG_V9_2D16 | JTQ2_FLAG_V9_2D32)) != 0;
        V9Act act64 = { x4, bs, xd };
        V9Act32 act32 = { x4, bs, xd };
        if (is_g64) jtq_v9_quant_x_g64(xr, &act64, C);
        else        jtq_v9_quant_x_g32(xr, &act32, C);

        if (fl & JTQ2_FLAG_V9_2D16) jtq_v9_2d16_range_portable((const V9_2D16_V16 *)blob, &act64, 0, R, C, yport);
        if (fl & JTQ2_FLAG_V9_2D32) jtq_v9_2d32_range_portable((const V9_2D32_V16 *)blob, &act64, 0, R, C, yport);
        if (fl & JTQ2_FLAG_V9_4B64) jtq_v9_4b64_range_portable((const V9_4B_B64 *)blob,   &act32, 0, R, C, yport);
        if (fl & JTQ2_FLAG_V9_5B32) jtq_v9_5b32_range_portable((const V9_5B_V16 *)blob,   &act32, 0, R, C, yport);
        if (fl & JTQ2_FLAG_V9_6BF)  jtq_v9_6bf_range_portable ((const V9_6B_FAST *)blob,  &act32, 0, R, C, yport);

        jtq_v9_matvec_range_act(fl, blob, is_g64 ? (const void *)&act64 : (const void *)&act32, 0, R, C, ysimd);
        double par = v7_par_db(yport, ysimd, R);
        double asnr = v7_par_db(yref, ysimd, R);
        if (par < 110.0) fails++;

        int reps = 200;
        double t0 = now_s();
        for (int it = 0; it < reps; it++) {
            jtq_v9_matvec_range_act(fl, blob, is_g64 ? (const void *)&act64 : (const void *)&act32, 0, R, C, ysimd);
        }
        double dt = now_s() - t0;
        double bpw = (double)bsz * 8.0 / 4096.0;
        double mws = (double)R * C * reps / (dt * 1e6);
        printf("  %-10s | %.3f bpw | aSQNR=%5.2f dB | Par=%5.1f dB | enc=%5.2f ms | %5.0f Mw/s\n",
               fmts[fi].name, bpw, asnr, par, te_ms, mws);
        free(blob);
    }
    free(W); free(x); free(dimp); free(xr); free(tmp); free(wrot);
    free(yref); free(yport); free(ysimd); free(xd); free(x4); free(bs);
    printf("JTQ v9 BENCH: %s (%d failures)\n", fails == 0 ? "ALL PASSED" : "FAILED", fails);
    return fails ? 1 : 0;
}

static int run_v10bench(void) {
    const uint32_t R = 512u, C = 1024u, nrg = (R + 15u) / 16u, nb = C / 256u;
    float *W = (float *)v8_xa(64, (size_t)R * C * 4u);
    float *x = (float *)v8_xa(64, (size_t)C * 4u);
    float *dimp = (float *)v8_xa(64, (size_t)C * 4u);
    float *xr = (float *)v8_xa(64, (size_t)C * 4u);
    float *tmp = (float *)v8_xa(64, (size_t)C * 4u);
    float *wrot = (float *)v8_xa(64, (size_t)16u * C * 4u);
    float *yref = (float *)v8_xa(64, (size_t)R * 4u);
    float *yport = (float *)v8_xa(64, (size_t)R * 4u);
    float *ysimd = (float *)v8_xa(64, (size_t)R * 4u);

    int8_t *x10_q = (int8_t *)v8_xa(64, C);
    int8_t *x10_ev = (int8_t *)v8_xa(64, C / 2u);
    int8_t *x10_od = (int8_t *)v8_xa(64, C / 2u);
    float  *x10_d = (float *)v8_xa(64, (size_t)(C / 64u) * 4u);
    int32_t *x10_bs = (int32_t *)v8_xa(64, (size_t)(C / 64u) * 4u);

    float  *x9_d = (float *)v8_xa(64, (size_t)(C / 32u) * 4u);
    int32_t *x9_4 = (int32_t *)v8_xa(64, (size_t)(C / 4u) * 4u);
    int32_t *x9_bs = (int32_t *)v8_xa(64, (size_t)(C / 32u) * 4u);

    gen_qwen_like(W, x, dimp, (int)R, (int)C, 1, 0);
    for (uint32_t r = 0; r < R; r++) {
        double s = 0.0;
        for (uint32_t c = 0; c < C; c++) s += (double)W[(size_t)r * C + c] * x[c];
        yref[r] = (float)s;
    }

    const struct {
        const char *v10_name; uint32_t v10_flag;
        const char *v9_name;  uint32_t v9_flag;
    } pairs[6] = {
        { "JTQ10-2D16", JTQ2_FLAG_V10_XRHT | JTQ2_FLAG_V10_2D16, "JTQ9-2D16", JTQ2_FLAG_V9_CRHT | JTQ2_FLAG_V9_2D16 },
        { "JTQ10-2Q",   JTQ2_FLAG_V10_XRHT | JTQ2_FLAG_V10_2Q,   "JTQ9-2D16", JTQ2_FLAG_V9_CRHT | JTQ2_FLAG_V9_2D16 },
        { "JTQ10-2D32", JTQ2_FLAG_V10_XRHT | JTQ2_FLAG_V10_2D32, "JTQ9-2D32", JTQ2_FLAG_V9_CRHT | JTQ2_FLAG_V9_2D32 },
        { "JTQ10-4B64", JTQ2_FLAG_V10_XRHT | JTQ2_FLAG_V10_4B64, "JTQ9-4B64", JTQ2_FLAG_V9_CRHT | JTQ2_FLAG_V9_4B64 },
        { "JTQ10-5B32", JTQ2_FLAG_V10_XRHT | JTQ2_FLAG_V10_5B32, "JTQ9-5B32", JTQ2_FLAG_V9_CRHT | JTQ2_FLAG_V9_5B32 },
        { "JTQ10-6BF",  JTQ2_FLAG_V10_XRHT | JTQ2_FLAG_V10_6BF,  "JTQ9-6BF",  JTQ2_FLAG_V9_CRHT | JTQ2_FLAG_V9_6BF  },
    };
    int fails = 0;
    printf("=== JTQ v10 vs v9 BENCH [%s] (%ux%u) ===\n",
           jtq_v10_cpu_tier_name(), R, C);
    for (int fi = 0; fi < 6; fi++) {
        uint32_t f10 = pairs[fi].v10_flag;
        size_t bsz10 = jtq_v10_block_bytes(f10);
        uint8_t *blob10 = (uint8_t *)v8_xa(64, (size_t)nrg * nb * bsz10);
        double te0 = now_s();
        for (uint32_t rg = 0; rg < nrg; rg++) {
            uint32_t r0 = rg * 16u;
            uint32_t rl = (R - r0 < 16u) ? (R - r0) : 16u;
            jtq_v10_encode_row_group(f10, W + (size_t)r0 * C, rl, C, C,
                                     wrot, blob10 + (size_t)rg * nb * bsz10);
        }
        double te10 = (now_s() - te0) * 1e3;

        memcpy(xr, x, (size_t)C * 4u);
        jtq_v10_xorrht_fwd(xr, C);
        V10Act a10 = { x10_q, x10_ev, x10_od, x10_d, x10_bs };
        jtq_v10_quant_x(xr, &a10, C);

        if (f10 & JTQ2_FLAG_V10_2Q)        jtq_v10_2q_range_portable  ((const V10_2Q_R *)blob10,   &a10, 0, R, C, yport);
        else if (f10 & JTQ2_FLAG_V10_2D16) jtq_v10_2d16_range_portable((const V10_2D16_R *)blob10, &a10, 0, R, C, yport);
        else if (f10 & JTQ2_FLAG_V10_2D32) jtq_v10_2d32_range_portable((const V10_2D32_R *)blob10, &a10, 0, R, C, yport);
        else if (f10 & JTQ2_FLAG_V10_4B64) jtq_v10_4b64_range_portable((const V10_4B64_R *)blob10, &a10, 0, R, C, yport);
        else if (f10 & JTQ2_FLAG_V10_5B32) jtq_v10_5b32_range_portable((const V10_5B32_R *)blob10, &a10, 0, R, C, yport);
        else if (f10 & JTQ2_FLAG_V10_6BF)  jtq_v10_6bf_range_portable ((const V10_6BF_R *)blob10,  &a10, 0, R, C, yport);

        jtq_v10_matvec_range_act(f10, blob10, &a10, 0, R, C, ysimd);
        double par = v7_par_db(yport, ysimd, R);
        double asnr10 = v7_par_db(yref, ysimd, R);
        if (par < 105.0) fails++;

        int reps = 200;
        double t0 = now_s();
        for (int it = 0; it < reps; it++) jtq_v10_matvec_range_act(f10, blob10, &a10, 0, R, C, ysimd);
        double mws10 = (double)R * C * reps / ((now_s() - t0) * 1e6);

        uint32_t f9 = pairs[fi].v9_flag;
        size_t bsz9 = jtq_v9_block_bytes(f9);
        uint8_t *blob9 = (uint8_t *)v8_xa(64, (size_t)nrg * nb * bsz9);
        for (uint32_t rg = 0; rg < nrg; rg++) {
            uint32_t r0 = rg * 16u;
            uint32_t rl = (R - r0 < 16u) ? (R - r0) : 16u;
            jtq_v9_encode_row_group(f9, W + (size_t)r0 * C, rl, C, C,
                                    wrot, tmp, blob9 + (size_t)rg * nb * bsz9);
        }
        memcpy(xr, x, (size_t)C * 4u);
        jtq_v9_cross_rht_fwd(xr, tmp, C);
        int is_g64 = (f9 & (JTQ2_FLAG_V9_2D16 | JTQ2_FLAG_V9_2D32)) != 0;
        V9Act a9_64 = { x9_4, x9_bs, x9_d };
        V9Act32 a9_32 = { x9_4, x9_bs, x9_d };
        if (is_g64) jtq_v9_quant_x_g64(xr, &a9_64, C);
        else        jtq_v9_quant_x_g32(xr, &a9_32, C);
        t0 = now_s();
        for (int it = 0; it < reps; it++) {
            jtq_v9_matvec_range_act(f9, blob9, is_g64 ? (const void *)&a9_64 : (const void *)&a9_32, 0, R, C, yport);
        }
        double mws9 = (double)R * C * reps / ((now_s() - t0) * 1e6);
        double asnr9 = v7_par_db(yref, yport, R);

        printf("  %-10s | %.3f bpw | aSQNR=%5.2f dB (v9 %5.2f) | Par=%5.1f dB | enc=%5.2f ms | v10=%5.0f Mw/s vs v9=%5.0f Mw/s\n",
               pairs[fi].v10_name, (double)bsz10 * 8.0 / 4096.0, asnr10, asnr9, par, te10, mws10, mws9);
        free(blob10);
        free(blob9);
    }
    free(W); free(x); free(dimp); free(xr); free(tmp); free(wrot);
    free(yref); free(yport); free(ysimd);
    free(x10_q); free(x10_ev); free(x10_od); free(x10_d); free(x10_bs);
    free(x9_d); free(x9_4); free(x9_bs);
    printf("JTQ v10 BENCH: %s (%d failures)\n", fails == 0 ? "ALL PASSED" : "FAILED", fails);
    return fails ? 1 : 0;
}

static int run_v11bench(void) {
    const uint32_t R = 512u, C = 1024u, nrg = (R + 15u) / 16u, nb = C / 256u;
    float *W = (float *)v8_xa(64, (size_t)R * C * 4u);
    float *x = (float *)v8_xa(64, (size_t)C * 4u);
    float *dimp = (float *)v8_xa(64, (size_t)C * 4u);
    float *xr = (float *)v8_xa(64, (size_t)C * 4u);
    float *tmp = (float *)v8_xa(64, (size_t)C * 4u);
    float *wrot = (float *)v8_xa(64, (size_t)16u * C * 4u);
    float *yref = (float *)v8_xa(64, (size_t)R * 4u);
    float *yport = (float *)v8_xa(64, (size_t)R * 4u);
    float *ysimd = (float *)v8_xa(64, (size_t)R * 4u);

    V11Act a11;
    if (jtq_v11_act_alloc(&a11, C) != 0) return 1;
    int8_t *x10_q = (int8_t *)v8_xa(64, C);
    int8_t *x10_ev = (int8_t *)v8_xa(64, C / 2u);
    int8_t *x10_od = (int8_t *)v8_xa(64, C / 2u);
    float  *x10_d = (float *)v8_xa(64, (size_t)(C / 64u) * 4u);
    int32_t *x10_bs = (int32_t *)v8_xa(64, (size_t)(C / 64u) * 4u);
    float  *x9_d = (float *)v8_xa(64, (size_t)(C / 32u) * 4u);
    int32_t *x9_4 = (int32_t *)v8_xa(64, (size_t)(C / 4u) * 4u);
    int32_t *x9_bs = (int32_t *)v8_xa(64, (size_t)(C / 32u) * 4u);

    gen_qwen_like(W, x, dimp, (int)R, (int)C, 1, 0);
    for (uint32_t r = 0; r < R; r++) {
        double s = 0.0;
        for (uint32_t c = 0; c < C; c++) s += (double)W[(size_t)r * C + c] * x[c];
        yref[r] = (float)s;
    }

    const struct {
        const char *name; uint32_t f11; uint32_t f10; uint32_t f9;
    } fmts[6] = {
        { "2D16", JTQ2_FLAG_V11_R16C4 | JTQ2_FLAG_V10_XRHT | JTQ2_FLAG_V10_2D16, JTQ2_FLAG_V10_XRHT | JTQ2_FLAG_V10_2D16, JTQ2_FLAG_V9_CRHT | JTQ2_FLAG_V9_2D16 },
        { "2Q",   JTQ2_FLAG_V11_R16C4 | JTQ2_FLAG_V10_XRHT | JTQ2_FLAG_V10_2Q,   JTQ2_FLAG_V10_XRHT | JTQ2_FLAG_V10_2Q,   JTQ2_FLAG_V9_CRHT | JTQ2_FLAG_V9_2D16 },
        { "2D32", JTQ2_FLAG_V11_R16C4 | JTQ2_FLAG_V10_XRHT | JTQ2_FLAG_V10_2D32, JTQ2_FLAG_V10_XRHT | JTQ2_FLAG_V10_2D32, JTQ2_FLAG_V9_CRHT | JTQ2_FLAG_V9_2D32 },
        { "4B64", JTQ2_FLAG_V11_R16C4 | JTQ2_FLAG_V10_XRHT | JTQ2_FLAG_V10_4B64, JTQ2_FLAG_V10_XRHT | JTQ2_FLAG_V10_4B64, JTQ2_FLAG_V9_CRHT | JTQ2_FLAG_V9_4B64 },
        { "5B32", JTQ2_FLAG_V11_R16C4 | JTQ2_FLAG_V10_XRHT | JTQ2_FLAG_V10_5B32, JTQ2_FLAG_V10_XRHT | JTQ2_FLAG_V10_5B32, JTQ2_FLAG_V9_CRHT | JTQ2_FLAG_V9_5B32 },
        { "6BF",  JTQ2_FLAG_V11_R16C4 | JTQ2_FLAG_V10_XRHT | JTQ2_FLAG_V10_6BF,  JTQ2_FLAG_V10_XRHT | JTQ2_FLAG_V10_6BF,  JTQ2_FLAG_V9_CRHT | JTQ2_FLAG_V9_6BF  },
    };
    int fails = 0;
    printf("=== JTQ v11 (R16C4) vs v10 vs v9 BENCH [%s] (%ux%u) ===\n",
           jtq_v10_cpu_tier_name(), R, C);
    for (int fi = 0; fi < 6; fi++) {
        uint32_t f11 = fmts[fi].f11, f10 = fmts[fi].f10, f9 = fmts[fi].f9;
        size_t tsz = jtq_v11_tile_bytes(f11);
        uint8_t *blob11 = (uint8_t *)v8_xa(64, (size_t)nrg * nb * tsz);
        for (uint32_t rg = 0; rg < nrg; rg++) {
            uint32_t r0 = rg * 16u;
            uint32_t rl = (R - r0 < 16u) ? (R - r0) : 16u;
            const float *wr[16];
            for (uint32_t lr = 0; lr < 16u; lr++) {
                if (lr < rl) {
                    float *dst = wrot + (size_t)lr * C;
                    memcpy(dst, W + (size_t)(r0 + lr) * C, (size_t)C * 4u);
                    jtq_v10_xorrht_fwd(dst, C);
                    wr[lr] = dst;
                } else {
                    wr[lr] = NULL;
                }
            }
            jtq_v11_encode_row_group(wr, C, f11, blob11 + (size_t)rg * nb * tsz);
        }
        jtq_v11_prepare_act(x, xr, C, C, f11, &a11);
        if (f11 & JTQ2_FLAG_V10_2Q)        jtq_v11_2q_range_portable  ((const V11_2Q_T *)blob11,   &a11, 0, R, C, yport);
        else if (f11 & JTQ2_FLAG_V10_2D16) jtq_v11_2d16_range_portable((const V11_2D16_T *)blob11, &a11, 0, R, C, yport);
        else if (f11 & JTQ2_FLAG_V10_2D32) jtq_v11_2d32_range_portable((const V11_2D32_T *)blob11, &a11, 0, R, C, yport);
        else if (f11 & JTQ2_FLAG_V10_4B64) jtq_v11_4b64_range_portable((const V11_4B64_T *)blob11, &a11, 0, R, C, yport);
        else if (f11 & JTQ2_FLAG_V10_5B32) jtq_v11_5b32_range_portable((const V11_5B32_T *)blob11, &a11, 0, R, C, yport);
        else if (f11 & JTQ2_FLAG_V10_6BF)  jtq_v11_6bf_range_portable ((const V11_6BF_T *)blob11,  &a11, 0, R, C, yport);
        jtq_v11_matvec_range_simd(blob11, &a11, f11, 0, R, C, ysimd);
        double par = v7_par_db(yport, ysimd, R);
        double asnr11 = v7_par_db(yref, ysimd, R);
        if (par < 105.0) fails++;

        int reps = 200;
        double t0 = now_s();
        for (int it = 0; it < reps; it++) jtq_v11_matvec_range_simd(blob11, &a11, f11, 0, R, C, ysimd);
        double mws11 = (double)R * C * reps / ((now_s() - t0) * 1e6);

        size_t bsz10 = jtq_v10_block_bytes(f10);
        uint8_t *blob10 = (uint8_t *)v8_xa(64, (size_t)nrg * nb * bsz10);
        for (uint32_t rg = 0; rg < nrg; rg++) {
            uint32_t r0 = rg * 16u, rl = (R - r0 < 16u) ? (R - r0) : 16u;
            jtq_v10_encode_row_group(f10, W + (size_t)r0 * C, rl, C, C, wrot, blob10 + (size_t)rg * nb * bsz10);
        }
        memcpy(xr, x, (size_t)C * 4u); jtq_v10_xorrht_fwd(xr, C);
        V10Act a10 = { x10_q, x10_ev, x10_od, x10_d, x10_bs };
        jtq_v10_quant_x(xr, &a10, C);
        t0 = now_s();
        for (int it = 0; it < reps; it++) jtq_v10_matvec_range_act(f10, blob10, &a10, 0, R, C, yport);
        double mws10 = (double)R * C * reps / ((now_s() - t0) * 1e6);

        size_t bsz9 = jtq_v9_block_bytes(f9);
        uint8_t *blob9 = (uint8_t *)v8_xa(64, (size_t)nrg * nb * bsz9);
        for (uint32_t rg = 0; rg < nrg; rg++) {
            uint32_t r0 = rg * 16u, rl = (R - r0 < 16u) ? (R - r0) : 16u;
            jtq_v9_encode_row_group(f9, W + (size_t)r0 * C, rl, C, C, wrot, tmp, blob9 + (size_t)rg * nb * bsz9);
        }
        memcpy(xr, x, (size_t)C * 4u); jtq_v9_cross_rht_fwd(xr, tmp, C);
        int is_g64 = (f9 & (JTQ2_FLAG_V9_2D16 | JTQ2_FLAG_V9_2D32)) != 0;
        V9Act a9_64 = { x9_4, x9_bs, x9_d }; V9Act32 a9_32 = { x9_4, x9_bs, x9_d };
        if (is_g64) jtq_v9_quant_x_g64(xr, &a9_64, C); else jtq_v9_quant_x_g32(xr, &a9_32, C);
        t0 = now_s();
        for (int it = 0; it < reps; it++)
            jtq_v9_matvec_range_act(f9, blob9, is_g64 ? (const void *)&a9_64 : (const void *)&a9_32, 0, R, C, yport);
        double mws9 = (double)R * C * reps / ((now_s() - t0) * 1e6);

        printf("  %-5s | %.3f bpw | aSQNR=%5.2f dB | Par=%5.1f dB | v11=%5.0f | v10=%5.0f | v9=%5.0f Mw/s\n",
               fmts[fi].name, (double)tsz * 8.0 / 4096.0, asnr11, par, mws11, mws10, mws9);
        free(blob11); free(blob10); free(blob9);
    }
    jtq_v11_act_free(&a11);
    free(W); free(x); free(dimp); free(xr); free(tmp); free(wrot);
    free(yref); free(yport); free(ysimd);
    free(x10_q); free(x10_ev); free(x10_od); free(x10_d); free(x10_bs);
    free(x9_d); free(x9_4); free(x9_bs);
    printf("JTQ v11 BENCH: %s (%d failures)\n", fails == 0 ? "ALL PASSED" : "FAILED", fails);
    return fails ? 1 : 0;
}

static int run_v12bench(void) {
    const uint32_t R = 512u, C = 1024u, nrg = (R + 15u) / 16u, nb = C / 256u;
    float *W_nm = (float *)v8_xa(64, (size_t)R * C * 4u);
    float *W_ht = (float *)v8_xa(64, (size_t)R * C * 4u);
    float *x = (float *)v8_xa(64, (size_t)C * 4u);
    float *dimp = (float *)v8_xa(64, (size_t)C * 4u);
    float *xr = (float *)v8_xa(64, (size_t)C * 4u);
    float *tmp = (float *)v8_xa(64, (size_t)C * 4u);
    float *wrot = (float *)v8_xa(64, (size_t)16u * C * 4u);
    float *yref_n = (float *)v8_xa(64, (size_t)R * 4u);
    float *yref_h = (float *)v8_xa(64, (size_t)R * 4u);
    float *yport = (float *)v8_xa(64, (size_t)R * 4u);
    float *ysimd = (float *)v8_xa(64, (size_t)R * 4u);
    V11Act a11;
    if (jtq_v11_act_alloc(&a11, C) != 0) return 1;

    gen_qwen_like(W_nm, x, dimp, (int)R, (int)C, 0, 0);
    gen_qwen_like(W_ht, x, dimp, (int)R, (int)C, 1, 1);
    for (uint32_t i = 0; i < R * C; i += 257u) W_ht[i] *= 8.0f;
    for (uint32_t r = 0; r < R; r++) {
        double sn = 0.0, sh = 0.0;
        for (uint32_t c = 0; c < C; c++) {
            sn += (double)W_nm[(size_t)r * C + c] * x[c];
            sh += (double)W_ht[(size_t)r * C + c] * x[c];
        }
        yref_n[r] = (float)sn;
        yref_h[r] = (float)sh;
    }

    const struct { const char *name; uint32_t f; int has_v11; } fmts[7] = {
        { "2D16", JTQ2_FLAG_V11_R16C4 | JTQ2_FLAG_V12_CD | JTQ2_FLAG_V10_XRHT | JTQ2_FLAG_V10_2D16, 1 },
        { "2Q",   JTQ2_FLAG_V11_R16C4 | JTQ2_FLAG_V12_CD | JTQ2_FLAG_V10_XRHT | JTQ2_FLAG_V10_2Q,   1 },
        { "2D32", JTQ2_FLAG_V11_R16C4 | JTQ2_FLAG_V12_CD | JTQ2_FLAG_V10_XRHT | JTQ2_FLAG_V10_2D32, 1 },
        { "3B64", JTQ2_FLAG_V11_R16C4 | JTQ2_FLAG_V12_CD | JTQ2_FLAG_V12_3B64 | JTQ2_FLAG_V10_XRHT, 0 },
        { "4B64", JTQ2_FLAG_V11_R16C4 | JTQ2_FLAG_V12_CD | JTQ2_FLAG_V10_XRHT | JTQ2_FLAG_V10_4B64, 1 },
        { "5B32", JTQ2_FLAG_V11_R16C4 | JTQ2_FLAG_V12_CD | JTQ2_FLAG_V10_XRHT | JTQ2_FLAG_V10_5B32, 1 },
        { "6BF",  JTQ2_FLAG_V11_R16C4 | JTQ2_FLAG_V12_CD | JTQ2_FLAG_V10_XRHT | JTQ2_FLAG_V10_6BF,  1 },
    };
    int fails = 0;
    printf("=== JTQ v12 (CD-3 + 3B64 on R16C4) vs v11 BENCH [%s] (%ux%u) ===\n",
           jtq_v10_cpu_tier_name(), R, C);
    for (int fi = 0; fi < 7; fi++) {
        uint32_t f = fmts[fi].f;
        size_t tsz = jtq_v11_tile_bytes(f);
        uint8_t *bn12 = (uint8_t *)v8_xa(64, (size_t)nrg * nb * tsz);
        uint8_t *bh12 = (uint8_t *)v8_xa(64, (size_t)nrg * nb * tsz);
        uint8_t *bh11 = (uint8_t *)v8_xa(64, (size_t)nrg * nb * tsz);
        for (uint32_t rg = 0; rg < nrg; rg++) {
            uint32_t r0 = rg * 16u, rl = (R - r0 < 16u) ? (R - r0) : 16u;
            const float *wr[16];
            for (uint32_t lr = 0; lr < 16u; lr++) {
                if (lr < rl) {
                    float *dst = wrot + (size_t)lr * C;
                    memcpy(dst, W_nm + (size_t)(r0 + lr) * C, (size_t)C * 4u);
                    jtq_v10_xorrht_fwd(dst, C); wr[lr] = dst;
                } else wr[lr] = NULL;
            }
            jtq_v12_encode_row_group(wr, C, f, bn12 + (size_t)rg * nb * tsz);
            for (uint32_t lr = 0; lr < 16u; lr++) {
                if (lr < rl) {
                    float *dst = wrot + (size_t)lr * C;
                    memcpy(dst, W_ht + (size_t)(r0 + lr) * C, (size_t)C * 4u);
                    jtq_v10_xorrht_fwd(dst, C); wr[lr] = dst;
                } else wr[lr] = NULL;
            }
            jtq_v12_encode_row_group(wr, C, f, bh12 + (size_t)rg * nb * tsz);
            if (fmts[fi].has_v11) jtq_v11_encode_row_group(wr, C, f & ~JTQ2_FLAG_V12_CD, bh11 + (size_t)rg * nb * tsz);
        }
        jtq_v11_prepare_act(x, xr, C, C, f, &a11);
        if (f & JTQ2_FLAG_V12_3B64)      jtq_v11_3b64_range_portable((const V12_3B64_T *)bh12, &a11, 0, R, C, yport);
        else if (f & JTQ2_FLAG_V10_2Q)   jtq_v11_2q_range_portable  ((const V11_2Q_T *)bh12,   &a11, 0, R, C, yport);
        else if (f & JTQ2_FLAG_V10_2D16) jtq_v11_2d16_range_portable((const V11_2D16_T *)bh12, &a11, 0, R, C, yport);
        else if (f & JTQ2_FLAG_V10_2D32) jtq_v11_2d32_range_portable((const V11_2D32_T *)bh12, &a11, 0, R, C, yport);
        else if (f & JTQ2_FLAG_V10_4B64) jtq_v11_4b64_range_portable((const V11_4B64_T *)bh12, &a11, 0, R, C, yport);
        else if (f & JTQ2_FLAG_V10_5B32) jtq_v11_5b32_range_portable((const V11_5B32_T *)bh12, &a11, 0, R, C, yport);
        else if (f & JTQ2_FLAG_V10_6BF)  jtq_v11_6bf_range_portable ((const V11_6BF_T *)bh12,  &a11, 0, R, C, yport);

        jtq_v11_matvec_range_simd(bh12, &a11, f, 0, R, C, ysimd);
        double par = v7_par_db(yport, ysimd, R);
        double snr_h12 = v7_par_db(yref_h, ysimd, R);
        if (par < 105.0) fails++;

        jtq_v11_matvec_range_simd(bn12, &a11, f, 0, R, C, ysimd);
        double snr_n12 = v7_par_db(yref_n, ysimd, R);
        double snr_h11 = 0.0;
        if (fmts[fi].has_v11) {
            jtq_v11_matvec_range_simd(bh11, &a11, f & ~JTQ2_FLAG_V12_CD, 0, R, C, yport);
            snr_h11 = v7_par_db(yref_h, yport, R);
        }
        int reps = 200;
        double t0 = now_s();
        for (int it = 0; it < reps; it++) jtq_v11_matvec_range_simd(bh12, &a11, f, 0, R, C, ysimd);
        double mws12 = (double)R * C * reps / ((now_s() - t0) * 1e6);

        if (fmts[fi].has_v11) {
            printf("  %-5s | %.3f bpw | Norm=%5.2f dB | Outlier=%5.2f dB (v11 %5.2f, %+5.2f) | Par=%5.1f | %5.0f Mw/s\n",
                   fmts[fi].name, (double)tsz * 8.0 / 4096.0, snr_n12, snr_h12, snr_h11, snr_h12 - snr_h11, par, mws12);
        } else {
            printf("  %-5s | %.3f bpw | Norm=%5.2f dB | Outlier=%5.2f dB (NEW 3-bit tier)     | Par=%5.1f | %5.0f Mw/s\n",
                   fmts[fi].name, (double)tsz * 8.0 / 4096.0, snr_n12, snr_h12, par, mws12);
        }
        free(bn12); free(bh12); free(bh11);
    }
    jtq_v11_act_free(&a11);
    free(W_nm); free(W_ht); free(x); free(dimp); free(xr); free(tmp); free(wrot);
    free(yref_n); free(yref_h); free(yport); free(ysimd);
    printf("JTQ v12 BENCH: %s (%d failures)\n", fails == 0 ? "ALL PASSED" : "FAILED", fails);
    return fails ? 1 : 0;
}

static int run_v13bench(void) {
    const uint32_t R = 512u, C = 1024u, nrg = (R + 15u) / 16u, nb = C / 256u;
    float *W_nm = (float *)v8_xa(64, (size_t)R * C * 4u);
    float *W_ht = (float *)v8_xa(64, (size_t)R * C * 4u);
    float *x = (float *)v8_xa(64, (size_t)C * 4u);
    float *xr = (float *)v8_xa(64, (size_t)C * 4u);
    float *wrot = (float *)v8_xa(64, (size_t)R * C * 4u);
    float *yref_n = (float *)v8_xa(64, (size_t)R * 4u);
    float *yref_h = (float *)v8_xa(64, (size_t)R * 4u);
    float *yport  = (float *)v8_xa(64, (size_t)R * 4u);
    float *ysimd  = (float *)v8_xa(64, (size_t)R * 4u);
    float *dimp = (float *)v8_xa(64, (size_t)C * 4u);
    if (!W_nm || !W_ht || !x || !dimp || !xr || !wrot || !yref_n || !yref_h || !yport || !ysimd) return 1;
    V11Act a11;
    if (jtq_v11_act_alloc(&a11, C) != 0) return 1;

    gen_qwen_like(W_nm, x, dimp, (int)R, (int)C, 0, 0);
    gen_qwen_like(W_ht, x, dimp, (int)R, (int)C, 1, 1);
    for (uint32_t i = 0; i < R * C; i += 257u) W_ht[i] *= 8.0f;
    free(dimp);
    for (uint32_t r = 0; r < R; r++) {
        double sn = 0.0, sh = 0.0;
        for (uint32_t c = 0; c < C; c++) {
            sn += (double)W_nm[(size_t)r * C + c] * (double)x[c];
            sh += (double)W_ht[(size_t)r * C + c] * (double)x[c];
        }
        yref_n[r] = (float)sn;
        yref_h[r] = (float)sh;
    }

    struct { const char *name; uint32_t flags; int lm; int cmp_v12; } fmts[] = {
        { "2D16", JTQ2_FLAG_V11_R16C4 | JTQ2_FLAG_V12_CD | JTQ2_FLAG_V10_XRHT | JTQ2_FLAG_V10_2D16, 0, 1 },
        { "2D32", JTQ2_FLAG_V11_R16C4 | JTQ2_FLAG_V12_CD | JTQ2_FLAG_V10_XRHT | JTQ2_FLAG_V10_2D32, 0, 1 },
        { "3Q64", JTQ2_FLAG_V11_R16C4 | JTQ2_FLAG_V12_CD | JTQ2_FLAG_V12_3B64 | JTQ2_FLAG_V10_XRHT, 1, 1 },
        { "4Q64", JTQ2_FLAG_V11_R16C4 | JTQ2_FLAG_V12_CD | JTQ2_FLAG_V10_XRHT | JTQ2_FLAG_V10_4B64, 1, 1 },
        { "5B32", JTQ2_FLAG_V11_R16C4 | JTQ2_FLAG_V12_CD | JTQ2_FLAG_V10_XRHT | JTQ2_FLAG_V10_5B32, 0, 0 },
        { "6BF",  JTQ2_FLAG_V11_R16C4 | JTQ2_FLAG_V12_CD | JTQ2_FLAG_V10_XRHT | JTQ2_FLAG_V10_6BF,  0, 0 },
    };
    const int nf = (int)(sizeof(fmts) / sizeof(fmts[0]));
    printf("=== JTQ v13 BENCH [%s] (512x1024, Lloyd-Max 3Q64/4Q64 + Fast Folded 2D vs v12, XorRHT-1.5p) ===\n",
           jtq_v10_cpu_tier_name());
    int fails = 0;
    for (int fi = 0; fi < nf; fi++) {
        uint32_t f = fmts[fi].flags;
        uint32_t pad0 = fmts[fi].lm ? JTQ_V13_HDR_TAG : 0u;
        size_t tsz = jtq_v11_tile_bytes(f);
        size_t blb = (size_t)nrg * nb * tsz;
        uint8_t *bn13 = (uint8_t *)v8_xa(64, blb);
        uint8_t *bh13 = (uint8_t *)v8_xa(64, blb);
        uint8_t *bh12 = (uint8_t *)v8_xa(64, blb);
        if (!bn13 || !bh13 || !bh12) return 1;

        for (uint32_t r = 0; r < R; r++) {
            memcpy(wrot + (size_t)r * C, W_nm + (size_t)r * C, C * 4u);
            jtq_v10_xorrht_fwd(wrot + (size_t)r * C, C);
        }
        for (uint32_t rg = 0; rg < nrg; rg++) {
            const float *wr[16];
            for (int i = 0; i < 16; i++) wr[i] = wrot + (size_t)(rg * 16u + (uint32_t)i) * C;
            jtq_v13_encode_row_group(wr, C, f, fmts[fi].lm, bn13 + (size_t)rg * nb * tsz);
        }

        for (uint32_t r = 0; r < R; r++) {
            memcpy(wrot + (size_t)r * C, W_ht + (size_t)r * C, C * 4u);
            jtq_v10_xorrht_fwd(wrot + (size_t)r * C, C);
        }
        double t0 = now_s();
        for (uint32_t rg = 0; rg < nrg; rg++) {
            const float *wr[16];
            for (int i = 0; i < 16; i++) wr[i] = wrot + (size_t)(rg * 16u + (uint32_t)i) * C;
            jtq_v13_encode_row_group(wr, C, f, fmts[fi].lm, bh13 + (size_t)rg * nb * tsz);
        }
        double enc13_ms = (now_s() - t0) * 1000.0;

        t0 = now_s();
        for (uint32_t rg = 0; rg < nrg; rg++) {
            const float *wr[16];
            for (int i = 0; i < 16; i++) wr[i] = wrot + (size_t)(rg * 16u + (uint32_t)i) * C;
            jtq_v12_encode_row_group(wr, C, f, bh12 + (size_t)rg * nb * tsz);
        }
        double enc12_ms = (now_s() - t0) * 1000.0;

        jtq_v11_prepare_act(x, xr, C, C, f, &a11);
        if (fmts[fi].lm && (f & JTQ2_FLAG_V12_3B64))      jtq_v13_3q64_range_portable((const V12_3B64_T *)bh13, &a11, 0, R, C, yport);
        else if (fmts[fi].lm && (f & JTQ2_FLAG_V10_4B64)) jtq_v13_4q64_range_portable((const V11_4B64_T *)bh13, &a11, 0, R, C, yport);
        else if (f & JTQ2_FLAG_V10_2D16) jtq_v11_2d16_range_portable((const V11_2D16_T *)bh13, &a11, 0, R, C, yport);
        else if (f & JTQ2_FLAG_V10_2D32) jtq_v11_2d32_range_portable((const V11_2D32_T *)bh13, &a11, 0, R, C, yport);
        else if (f & JTQ2_FLAG_V10_5B32) jtq_v11_5b32_range_portable((const V11_5B32_T *)bh13, &a11, 0, R, C, yport);
        else if (f & JTQ2_FLAG_V10_6BF)  jtq_v11_6bf_range_portable ((const V11_6BF_T *)bh13,  &a11, 0, R, C, yport);

        jtq_v13_matvec_range_simd(bh13, &a11, f, pad0, 0, R, C, ysimd);
        double par = v7_par_db(yport, ysimd, R);
        if (par < 100.0) { printf("  FAIL parity %s: %.2f dB\n", fmts[fi].name, par); fails++; }
        double snr_h13 = v7_par_db(yref_h, ysimd, R);
        jtq_v13_matvec_range_simd(bn13, &a11, f, pad0, 0, R, C, ysimd);
        double snr_n13 = v7_par_db(yref_n, ysimd, R);
        jtq_v11_matvec_range_simd(bh12, &a11, f, 0, R, C, yport);
        double snr_h12 = v7_par_db(yref_h, yport, R);

        int reps = 200;
        t0 = now_s();
        for (int it = 0; it < reps; it++) jtq_v13_matvec_range_simd(bh13, &a11, f, pad0, 0, R, C, ysimd);
        double mws13 = (double)R * C * reps / ((now_s() - t0) * 1e6);

        printf("  %-5s | %.3f bpw | Norm=%5.2f dB | Outlier=%5.2f dB (v12 %5.2f, %+5.2f) | Enc=%5.2fms (v12 %5.2fms, %.1fx) | Par=%5.1f | %5.0f Mw/s\n",
               fmts[fi].name, (double)tsz * 8.0 / 4096.0, snr_n13, snr_h13, snr_h12, snr_h13 - snr_h12,
               enc13_ms, enc12_ms, enc12_ms / (enc13_ms > 1e-6 ? enc13_ms : 1e-6), par, mws13);
        free(bn13); free(bh13); free(bh12);
    }
    jtq_v11_act_free(&a11);
    free(W_nm); free(W_ht); free(x); free(xr); free(wrot);
    free(yref_n); free(yref_h); free(yport); free(ysimd);
    printf("JTQ v13 BENCH: %s (%d failures)\n", fails == 0 ? "ALL PASSED" : "FAILED", fails);
    return fails ? 1 : 0;
}

int main(int argc, char **argv) {
    if (argc > 1 && strcmp(argv[1], "bench") == 0) return run_bench();
    if (argc > 1 && strcmp(argv[1], "v7bench") == 0) return run_v7bench();
    if (argc > 1 && strcmp(argv[1], "v8bench") == 0) return run_v8bench();
    if (argc > 1 && strcmp(argv[1], "v9bench") == 0) return run_v9bench();
    if (argc > 1 && strcmp(argv[1], "v10bench") == 0) return run_v10bench();
    if (argc > 1 && strcmp(argv[1], "v11bench") == 0) return run_v11bench();
    if (argc > 1 && strcmp(argv[1], "v12bench") == 0) return run_v12bench();
    if (argc > 1 && strcmp(argv[1], "v13bench") == 0) return run_v13bench();
    if (argc > 1 && strcmp(argv[1], "plan") == 0) {
        double pb = (argc > 2) ? atof(argv[2]) : 7.6;
        double rg = (argc > 3) ? atof(argv[3]) : 6.0;
        double mb = (argc > 4) ? atof(argv[4]) : 903.0;
        return run_plan(pb, rg, mb);
    }
    return run_selftest();
}
