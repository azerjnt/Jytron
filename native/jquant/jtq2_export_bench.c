/*
 * jtq2_export_bench.c — Exports a single 8-byte-aligned mmap benchmark pack
 * containing head-to-head F16 vs JTQ2 zero-copy mmap tensors plus parity cases:
 *   - 3584x3584 (Qwen2.5-7B hidden shape) in F16 and JTQ2 j2
 *   - 512x1024  j2 (+D_imp + pair_esc + FP16 escapes)
 *   - 512x1024  j6 (JTQ2_FLAG_1SYM + D_imp + FP16 escapes)
 *   - 13x37     odd shape (+123.0 outlier escape)
 */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include "jquant.h"

static uint64_t rng_s = 0x51A7C0DECAFEBABEULL;
static uint64_t rng_u64(void) {
    uint64_t x = rng_s;
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
    rng_s = x;
    return x * 0x2545F4914F6CDD1DULL;
}
static float rng_u01(void) {
    return (float)((rng_u64() >> 40) & 0xFFFFFFu) / (float)0x1000000u;
}
static float rng_norm(void) {
    float u1 = rng_u01(); if (u1 < 1e-7f) u1 = 1e-7f;
    float u2 = rng_u01();
    return sqrtf(-2.0f * logf(u1)) * cosf(6.283185307f * u2);
}

static size_t align8(size_t x) { return (x + 7u) & ~7u; }

/* F16 reference used because removed GGML Q2_K/type 10 is not an input format. */
static void f16_ref_mv(const uint8_t *base, int rows, int cols, const float *x, float *y) {
    for (int r = 0; r < rows; r++) {
        float acc = 0.0f;
        const uint8_t *rp = base + (size_t)r * cols * 2u;
        for (int c = 0; c < cols; c++) {
            uint16_t h;
            memcpy(&h, rp + (size_t)c * 2u, 2);
            acc += jtq_f16_to_f32_fn(h) * x[c];
        }
        y[r] = acc;
    }
}

static void fill_qwen_like(float *W, int rows, int cols) {
    for (int r = 0; r < rows; r++) {
        float rsc = 0.7f + 0.6f * rng_u01();
        for (int c = 0; c < cols; c++) {
            float v = rng_norm() * 0.025f * rsc;
            float u = rng_u01();
            if (u < 0.0005f) v *= 6.0f;
            W[(size_t)r * cols + c] = v;
        }
    }
}

static void append_pad(uint8_t **buf, size_t *sz, size_t *cap, const void *data, size_t n, uint64_t *off_out) {
    size_t off = align8(*sz);
    size_t need = off + n;
    if (need > *cap) {
        size_t ncap = (*cap == 0) ? (1u << 22) : *cap;
        while (ncap < need) ncap *= 2;
        *buf = (uint8_t *)realloc(*buf, ncap);
        if (!*buf) { fprintf(stderr, "oom\n"); exit(1); }
        *cap = ncap;
    }
    if (off > *sz) memset(*buf + *sz, 0, off - *sz);
    memcpy(*buf + off, data, n);
    *sz = need;
    *off_out = (uint64_t)off;
}

static void jtq_ref_mv(const JTQ2Tensor *t, const float *x, float *y) {
    int8_t *xi8 = (int8_t *)calloc((size_t)t->hdr.cols_pad, 1);
    float *xsc = (float *)calloc((size_t)t->hdr.cols_pad, sizeof(float));
    float xs = jtq_prep_x(t, x, xsc, xi8);
    uint32_t nt = t->hdr.rows_pad / 4u;
    for (uint32_t ti = 0; ti < nt; ti++) {
        float oy[4];
        jtq_dot_tile_i8(t, ti, xi8, xs, xsc, oy);
        for (int l = 0; l < 4; l++) {
            uint32_t r = ti * 4u + (uint32_t)l;
            if (r < t->hdr.rows) y[r] = oy[l];
        }
    }
    free(xi8);
    free(xsc);
}

int main(int argc, char **argv) {
    const char *out_path = (argc > 1) ? argv[1] : "/tmp/jtq2_bench_pack.bin";
    uint64_t hdr[32];
    memset(hdr, 0, sizeof(hdr));
    uint8_t *pack = (uint8_t *)calloc(1, 256);
    size_t sz = 256, cap = 256;

    /* 1. 3584 x 3584 real 7B hidden projection shape */
    const int BR = 3584, BC = 3584;
    float *Wb = (float *)malloc((size_t)BR * BC * 4);
    float *xb = (float *)malloc((size_t)BC * 4);
    float *y_f16 = (float *)malloc((size_t)BR * 4);
    float *y_j2b = (float *)malloc((size_t)BR * 4);
    fill_qwen_like(Wb, BR, BC);
    for (int c = 0; c < BC; c++) {
        float xv = rng_norm();
        if (c % 256 == 7) xv *= 8.0f;
        xb[c] = xv;
    }
    size_t f16_bytes = (size_t)BR * BC * 2u;
    uint8_t *f16_buf = (uint8_t *)malloc(f16_bytes);
    for (size_t i = 0; i < (size_t)BR * BC; i++) {
        uint16_t h = jtq_f32_to_f16(Wb[i]);
        memcpy(f16_buf + i * 2u, &h, 2);
    }
    f16_ref_mv(f16_buf, BR, BC, xb, y_f16);

    JTQ2Preset pr2 = jtq_get_preset("j2");
    JTQ2Tensor tb;
    jtq_encode_matrix(&tb, Wb, BR, BC, &pr2, NULL, NULL);
    size_t j2b_bytes = jtq_mmap_tensor_bytes(&tb);
    uint8_t *j2b_buf = (uint8_t *)malloc(j2b_bytes);
    jtq_write_mmap_buf(j2b_buf, j2b_bytes, &tb);
    jtq_ref_mv(&tb, xb, y_j2b);
    printf("[big 3584x3584] F16=%zu B (16 bpw) | JTQ2 j2=%zu B (%.3f bpw, %.1f%% smaller) | flags=0x%x\n",
           f16_bytes, j2b_bytes, (double)j2b_bytes * 8.0 / ((double)BR * BC),
           (1.0 - (double)j2b_bytes / (double)f16_bytes) * 100.0, tb.hdr.flags);
    append_pad(&pack, &sz, &cap, f16_buf, f16_bytes, &hdr[0]); hdr[1] = f16_bytes;
    append_pad(&pack, &sz, &cap, j2b_buf, j2b_bytes, &hdr[2]); hdr[3] = j2b_bytes;
    append_pad(&pack, &sz, &cap, xb, (size_t)BC * 4, &hdr[4]);
    append_pad(&pack, &sz, &cap, y_f16, (size_t)BR * 4, &hdr[5]);
    append_pad(&pack, &sz, &cap, y_j2b, (size_t)BR * 4, &hdr[6]);

    /* 1b. JTQ2 v3 VQ2D-K16 (sub32 + sub16+0.2%esc) at 3584x3584 */
    JTQ2Tensor tv32, tv16;
    jtq_vq2d_encode_matrix(&tv32, Wb, BR, BC, 0, 0.0, NULL, 0);
    size_t v32_bytes = jtq_mmap_tensor_bytes(&tv32);
    uint8_t *v32_buf = (uint8_t *)malloc(v32_bytes);
    jtq_write_mmap_buf(v32_buf, v32_bytes, &tv32);
    float *y_v32 = (float *)malloc((size_t)BR * 4);
    jtq_vq2d_matvec_buf(v32_buf, xb, y_v32);
    printf("[big 3584x3584] VQ2D sub32=%zu B (%.3f bpw) | flags=0x%x\n",
           v32_bytes, (double)v32_bytes * 8.0 / ((double)BR * BC), tv32.hdr.flags);
    append_pad(&pack, &sz, &cap, v32_buf, v32_bytes, &hdr[19]); hdr[20] = v32_bytes;
    append_pad(&pack, &sz, &cap, y_v32, (size_t)BR * 4, &hdr[21]);

    jtq_vq2d_encode_matrix(&tv16, Wb, BR, BC, 1, 0.002, NULL, 0);
    size_t v16_bytes = jtq_mmap_tensor_bytes(&tv16);
    uint8_t *v16_buf = (uint8_t *)malloc(v16_bytes);
    jtq_write_mmap_buf(v16_buf, v16_bytes, &tv16);
    float *y_v16 = (float *)malloc((size_t)BR * 4);
    jtq_vq2d_matvec_buf(v16_buf, xb, y_v16);
    printf("[big 3584x3584] VQ2D sub16+esc=%zu B (%.3f bpw, esc=%u) | flags=0x%x\n",
           v16_bytes, (double)v16_bytes * 8.0 / ((double)BR * BC), tv16.hdr.pad0, tv16.hdr.flags);
    append_pad(&pack, &sz, &cap, v16_buf, v16_bytes, &hdr[22]); hdr[23] = v16_bytes;
    append_pad(&pack, &sz, &cap, y_v16, (size_t)BR * 4, &hdr[24]);

    jtq_free_tensor(&tv32); free(v32_buf); free(y_v32);
    jtq_free_tensor(&tv16); free(v16_buf); free(y_v16);
    jtq_free_tensor(&tb); free(f16_buf); free(j2b_buf); free(Wb); free(xb); free(y_f16); free(y_j2b);

    /* 2. 512 x 1024 j2 + D_imp + escapes (exercises j2t_2esc!) */
    const int PR = 512, PC = 1024;
    float *Wp = (float *)malloc((size_t)PR * PC * 4);
    float *xp = (float *)malloc((size_t)PC * 4);
    float *dimp = (float *)malloc((size_t)PC * 4);
    float *yp2 = (float *)malloc((size_t)PR * 4);
    float *yp6 = (float *)malloc((size_t)PR * 4);
    fill_qwen_like(Wp, PR, PC);
    for (int c = 0; c < PC; c++) {
        float sc = 1.0f + ((c % 64 == 3) ? 7.0f : 0.0f);
        dimp[c] = sc;
        xp[c] = rng_norm() * sc;
    }
    Wp[5 * PC + 17] = 1.85f;
    Wp[6 * PC + 18] = -2.10f;
    JTQ2Tensor tp2, tp6;
    jtq_encode_matrix(&tp2, Wp, PR, PC, &pr2, dimp, NULL);
    size_t p2_bytes = jtq_mmap_tensor_bytes(&tp2);
    uint8_t *p2_buf = (uint8_t *)malloc(p2_bytes);
    jtq_write_mmap_buf(p2_buf, p2_bytes, &tp2);
    jtq_ref_mv(&tp2, xp, yp2);
    JTQ2TileHdr th2; memcpy(&th2, p2_buf + (p2_bytes - tp2.hdr.blob_bytes - 16u), sizeof(th2));
    printf("[p2 512x1024 j2+D_imp+ESC] %zu B | flags=0x%x | tile0 pe=%u fe=%u\n",
           p2_bytes, tp2.hdr.flags, th2.n_pair_esc, th2.n_f16_esc);

    /* 3. 512 x 1024 j6 + D_imp + escapes (exercises j2t_1sym!) */
    JTQ2Preset pr6 = jtq_get_preset("j6");
    jtq_encode_matrix(&tp6, Wp, PR, PC, &pr6, dimp, NULL);
    size_t p6_bytes = jtq_mmap_tensor_bytes(&tp6);
    uint8_t *p6_buf = (uint8_t *)malloc(p6_bytes);
    jtq_write_mmap_buf(p6_buf, p6_bytes, &tp6);
    jtq_ref_mv(&tp6, xp, yp6);
    JTQ2TileHdr th6; memcpy(&th6, p6_buf + (p6_bytes - tp6.hdr.blob_bytes - 16u), sizeof(th6));
    printf("[p6 512x1024 j6+D_imp+ESC] %zu B | flags=0x%x | tile0 fe=%u\n",
           p6_bytes, tp6.hdr.flags, th6.n_f16_esc);
    append_pad(&pack, &sz, &cap, p2_buf, p2_bytes, &hdr[7]); hdr[8] = p2_bytes;
    append_pad(&pack, &sz, &cap, xp, (size_t)PC * 4, &hdr[9]);
    append_pad(&pack, &sz, &cap, yp2, (size_t)PR * 4, &hdr[10]);
    append_pad(&pack, &sz, &cap, p6_buf, p6_bytes, &hdr[11]); hdr[12] = p6_bytes;
    append_pad(&pack, &sz, &cap, yp6, (size_t)PR * 4, &hdr[13]);
    jtq_free_tensor(&tp2); jtq_free_tensor(&tp6); free(p2_buf); free(p6_buf); free(Wp); free(xp); free(dimp); free(yp2); free(yp6);

    /* 4. Odd shape 13 x 37 + 123.0 escape */
    const int OR = 13, OC = 37;
    float *Wo = (float *)calloc((size_t)OR * OC, 4);
    float *xo = (float *)calloc((size_t)OC, 4);
    float *yo = (float *)calloc((size_t)OR, 4);
    for (int i = 0; i < OR * OC; i++) Wo[i] = rng_norm() * 0.05f;
    Wo[12 * OC + 5] = 123.0f;
    xo[5] = 1.0f;
    JTQ2Tensor to;
    jtq_encode_matrix(&to, Wo, OR, OC, &pr2, NULL, NULL);
    size_t odd_bytes = jtq_mmap_tensor_bytes(&to);
    uint8_t *odd_buf = (uint8_t *)malloc(odd_bytes);
    jtq_write_mmap_buf(odd_buf, odd_bytes, &to);
    jtq_ref_mv(&to, xo, yo);
    printf("[odd 13x37+123.0] %zu B | flags=0x%x | y[12]=%.3f\n", odd_bytes, to.hdr.flags, yo[12]);
    append_pad(&pack, &sz, &cap, odd_buf, odd_bytes, &hdr[14]); hdr[15] = odd_bytes;
    append_pad(&pack, &sz, &cap, xo, (size_t)OC * 4, &hdr[16]);
    append_pad(&pack, &sz, &cap, yo, (size_t)OR * 4, &hdr[17]);
    jtq_free_tensor(&to); free(odd_buf); free(Wo); free(xo); free(yo);

    hdr[18] = (uint64_t)sz;
    memcpy(pack, hdr, sizeof(hdr));
    FILE *fp = fopen(out_path, "wb");
    if (!fp) { perror("fopen"); return 1; }
    fwrite(pack, 1, sz, fp);
    fclose(fp);
    printf("Wrote %s (%zu bytes = %.2f MiB)\n", out_path, sz, (double)sz / (1024.0 * 1024.0));
    free(pack);
    return 0;
}
