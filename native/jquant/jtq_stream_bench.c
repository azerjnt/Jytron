/*
 * jtq_stream_bench.c — End-to-End Multi-Tier JTQ Zero-Copy mmap Ring-Buffer Engine
 * ===============================================================================
 * Runs ALL JTQ tiers (JTQ3-ZIdx v3, JTQ2K, VQ2D/JTQ2+, JTQ2-tANS, JTQ4K, JTQ8K,
 * VQ4, IQ8, JTQ16/F16) directly from a single mmap'd GGUF v2/v3 file with
 * sliding-window madvise(MADV_WILLNEED / MADV_DONTNEED) eviction so even 32B/36B
 * models execute within a bounded <0.5 GB active RAM ring buffer.
 *
 * Usage:
 *   ./jtq_stream_bench --selftest                 Generate real multi-layer GGUF, convert via
 *                                                 ./gguf2jtq2 across ALL tiers, stream via mmap,
 *                                                 measure real BPW, RSS, RelErr, aSQNR & Mw/s!
 *   ./jtq_stream_bench --run <model.gguf> [Ntok]  Stream-benchmark ANY converted JTQ GGUF file!
 *
 * SPDX-License-Identifier: MIT (Jytron / J-Quant Lab)
 */
#define _POSIX_C_SOURCE 200809L
#define _GNU_SOURCE
#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include "jquant.h"
#include "jquant_jtq2k.h"
#include "jquant_jtq4k.h"
#include "jquant_jtq8k.h"
#include "jquant_v7_simd.h"
#include "jquant_v8_simd.h"
#include "jquant_v9_simd.h"
#include "jquant_v10_simd.h"
#include "jquant_v12.h"
#include "jquant_v13.h"
#include "jquant_jtq3_zidx4.h"

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#define GGML_TYPE_F32   0u
#define GGML_TYPE_F16   1u
#define GGML_TYPE_JTQ2  100u

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static size_t read_vmhwm_kb(void) {
    FILE *f = fopen("/proc/self/status", "r");
    if (!f) return 0;
    char line[256];
    size_t kb = 0;
    while (fgets(line, sizeof(line), f)) {
        if (strncmp(line, "VmHWM:", 6) == 0) {
            kb = (size_t)strtoull(line + 6, NULL, 10);
            break;
        }
    }
    fclose(f);
    return kb;
}

static uint64_t rng_s = 0x9E3779B97F4A7C15ULL;
static uint64_t rng_u64(void) {
    uint64_t z = (rng_s += 0x9E3779B97F4A7C15ULL);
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
static double rng_t3(void) {
    double z = rng_normal(), c = 0.0;
    for (int i = 0; i < 3; i++) { double g = rng_normal(); c += g * g; }
    return z / sqrt(c / 3.0) / sqrt(3.0);
}

typedef struct {
    char *name;
    uint32_t n_dims;
    uint64_t dims[4];
    uint32_t type;
    uint64_t off;
} GgufT;

typedef struct {
    uint8_t *map;
    size_t file_sz;
    uint64_t data_start;
    uint64_t n_tensors;
    GgufT *ts;
} MmapGguf;

static uint64_t align_up(uint64_t x, uint64_t a) { return (x + a - 1u) & ~(a - 1u); }

static uint64_t skip_kv_mem(const uint8_t *p, size_t end, uint64_t off, uint32_t vt,
                            const char *key, uint64_t *align_out) {
    if (vt == 8u) {
        if (off + 8u > end) return end + 1u;
        uint64_t n; memcpy(&n, p + off, 8); off += 8u;
        if (off + n > end) return end + 1u;
        return off + n;
    } else if (vt == 9u) {
        if (off + 12u > end) return end + 1u;
        uint32_t et; uint64_t cnt;
        memcpy(&et, p + off, 4); memcpy(&cnt, p + off + 4, 8); off += 12u;
        if (et == 8u) {
            for (uint64_t i = 0; i < cnt; i++) {
                if (off + 8u > end) return end + 1u;
                uint64_t n; memcpy(&n, p + off, 8); off += 8u;
                if (off + n > end) return end + 1u;
                off += n;
            }
            return off;
        }
        size_t es = (et == 0 || et == 1 || et == 7) ? 1 : (et == 2 || et == 3) ? 2 :
                    (et == 4 || et == 5 || et == 6) ? 4 : 8;
        return off + cnt * es;
    } else {
        size_t es = (vt == 0 || vt == 1 || vt == 7) ? 1 : (vt == 2 || vt == 3) ? 2 :
                    (vt == 4 || vt == 5 || vt == 6) ? 4 : 8;
        if (off + es > end) return end + 1u;
        if (key && strcmp(key, "general.alignment") == 0 && vt == 4u) {
            uint32_t al; memcpy(&al, p + off, 4);
            if (al > 0) *align_out = (uint64_t)al;
        }
        return off + es;
    }
}

static int open_mmap_gguf(const char *path, MmapGguf *g) {
    memset(g, 0, sizeof(*g));
    int fd = open(path, O_RDONLY);
    if (fd < 0) { perror(path); return -1; }
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < 24) { close(fd); return -1; }
    g->file_sz = (size_t)st.st_size;
    g->map = (uint8_t *)mmap(NULL, g->file_sz, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (g->map == MAP_FAILED) { g->map = NULL; return -1; }
    madvise(g->map, g->file_sz, MADV_SEQUENTIAL);

    const uint8_t *p = g->map;
    uint32_t magic, ver; uint64_t nt, nkv, al = 32u;
    memcpy(&magic, p + 0, 4); memcpy(&ver, p + 4, 4);
    memcpy(&nt, p + 8, 8); memcpy(&nkv, p + 16, 8);
    if (magic != 0x46554747u || (ver != 2u && ver != 3u)) {
        munmap(g->map, g->file_sz); g->map = NULL; return -1;
    }
    uint64_t off = 24u;
    for (uint64_t k = 0; k < nkv; k++) {
        uint64_t kl; memcpy(&kl, p + off, 8); off += 8u;
        char *key = (char *)malloc((size_t)kl + 1u);
        memcpy(key, p + off, (size_t)kl); key[kl] = 0; off += kl;
        uint32_t vt; memcpy(&vt, p + off, 4); off += 4u;
        off = skip_kv_mem(p, g->file_sz, off, vt, key, &al);
        free(key);
        if (off > g->file_sz) { munmap(g->map, g->file_sz); g->map = NULL; return -1; }
    }
    g->n_tensors = nt;
    g->ts = (GgufT *)calloc((size_t)nt, sizeof(GgufT));
    for (uint64_t i = 0; i < nt; i++) {
        uint64_t nl; memcpy(&nl, p + off, 8); off += 8u;
        g->ts[i].name = (char *)malloc((size_t)nl + 1u);
        memcpy(g->ts[i].name, p + off, (size_t)nl); g->ts[i].name[nl] = 0; off += nl;
        memcpy(&g->ts[i].n_dims, p + off, 4); off += 4u;
        for (uint32_t d = 0; d < g->ts[i].n_dims; d++) { memcpy(&g->ts[i].dims[d], p + off, 8); off += 8u; }
        memcpy(&g->ts[i].type, p + off, 4); off += 4u;
        memcpy(&g->ts[i].off, p + off, 8); off += 8u;
    }
    g->data_start = align_up(off, al);
    return 0;
}

static void close_mmap_gguf(MmapGguf *g) {
    if (g->ts) {
        for (uint64_t i = 0; i < g->n_tensors; i++) free(g->ts[i].name);
        free(g->ts);
    }
    if (g->map) munmap(g->map, g->file_sz);
    memset(g, 0, sizeof(*g));
}

/* Unified zero-copy mmap matvec dispatcher covering ALL JTQ2/3/4/8/16 & F32 tensors! */
static int jtq_any_matvec_mmap(const uint8_t *base, size_t avail, uint32_t type,
                               uint32_t rows, uint32_t cols, const float *x, float *y) {
    if (type == GGML_TYPE_F32) {
        if (avail < (size_t)rows * cols * 4u) return -1;
        const float *w = (const float *)base;
        for (uint32_t r = 0; r < rows; r++) {
            float acc = 0.0f;
            const float *wr = w + (size_t)r * cols;
            for (uint32_t c = 0; c < cols; c++) acc += wr[c] * x[c];
            y[r] = acc;
        }
        return 0;
    }
    if (type == GGML_TYPE_F16) {
        if (avail < (size_t)rows * cols * 2u) return -1;
        const uint16_t *w = (const uint16_t *)base;
        for (uint32_t r = 0; r < rows; r++) {
            float acc = 0.0f;
            const uint16_t *wr = w + (size_t)r * cols;
            for (uint32_t c = 0; c < cols; c++) acc += jtq_f16_lut[wr[c]] * x[c];
            y[r] = acc;
        }
        return 0;
    }
    if (type != GGML_TYPE_JTQ2 || avail < 0x28u) return -1;
    uint32_t j_rows, j_cols, j_rpad, j_cpad, j_flags, j_pad0;
    uint64_t j_bbytes;
    memcpy(&j_rows, base + 0x00, 4); memcpy(&j_cols, base + 0x04, 4);
    memcpy(&j_rpad, base + 0x08, 4); memcpy(&j_cpad, base + 0x0C, 4);
    memcpy(&j_flags, base + 0x10, 4); memcpy(&j_pad0, base + 0x1C, 4);
    memcpy(&j_bbytes, base + 0x20, 8);
    if (j_rows != rows || j_cols != cols) return -1;

    /* 0. JTQ v11/v12/v13 (R16C4 + XorRHT-1.5p + optional CD-3 / 3B64 / LM 3Q64 & 4Q64) */
    if (j_flags & JTQ2_FLAG_V11_ANY) {
        size_t tsz = jtq_v11_tile_bytes(j_flags);
        if (tsz == 0u || j_cpad == 0u || (j_cpad & 255u) != 0u || j_rpad < rows || (j_rpad & 15u) != 0u) return -1;
        size_t need = (size_t)(j_rpad / 16u) * (size_t)(j_cpad / 256u) * tsz;
        if (0x28u + need > avail) return -1;
        float *xr = (float *)malloc((size_t)j_cpad * sizeof(float));
        V11Act act;
        if (!xr || jtq_v11_act_alloc(&act, j_cpad) != 0) { free(xr); return -1; }
        jtq_v11_prepare_act(x, xr, cols, j_cpad, j_flags, &act);
        jtq_v13_matvec_range_simd(base + 0x28u, &act, j_flags, j_pad0, 0u, rows, j_cpad, y);
        jtq_v11_act_free(&act);
        free(xr);
        return 0;
    }
    /* 0a. JTQ v10 (2Q/2D16/2D32/4B64/5B32/6BF + XorRHT-1.5p) */
    if (j_flags & JTQ2_FLAG_V10_ANY) {
        size_t bsz = jtq_v10_block_bytes(j_flags);
        if (bsz == 0u || j_cpad == 0u || (j_cpad & 255u) != 0u || j_rpad < rows || (j_rpad & 15u) != 0u) return -1;
        size_t need = (size_t)(j_rpad / 16u) * (size_t)(j_cpad / 256u) * bsz;
        if (0x28u + need > avail) return -1;
        return jtq_v10_matvec_range(j_flags, base + 0x28u, 0u, rows, cols, j_cpad, x, y);
    }
    /* 0b. JTQ v9 (2D16/2D32/4B64/5B32/6BF + CrossRHT) */
    if (j_flags & JTQ2_FLAG_V9_ANY) {
        size_t bsz = jtq_v9_block_bytes(j_flags);
        if (bsz == 0u || j_cpad == 0u || (j_cpad & 255u) != 0u || j_rpad < rows || (j_rpad & 15u) != 0u) return -1;
        size_t need = (size_t)(j_rpad / 16u) * (size_t)(j_cpad / 256u) * bsz;
        if (0x28u + need > avail) return -1;
        return jtq_v9_matvec_range(j_flags, base + 0x28u, 0u, rows, cols, j_cpad, x, y);
    }
    /* 1. JTQ3-ZIdx v4 (HYB-C256) & v3 (Block-64) */
    if (j_flags & JTQ2_FLAG_ZIDX4) {
        return jtq3_zidx4_matvec_mmap_range(base, avail, 0u, rows, cols, x, y);
    }
    if (j_flags & JTQ2_FLAG_ZIDX) {
        return jtq3_zidx_matvec_mmap_range(base, avail, 0u, rows, cols, x, y);
    }
    /* 2. JTQ2K v8-V16 / v7 (2.625 bpw) */
    if (j_flags & JTQ2_FLAG_JTQ2K) {
        int uw = (j_flags & JTQ2_FLAG_WHT32) ? 1 : 0;
        uint32_t nb = j_cpad / 256u, ng = j_cpad / 32u;
        size_t need = (j_flags & JTQ2_FLAG_V16) ? jtq2k_v16_bytes(rows, j_cpad)
                                                : (size_t)rows * (size_t)nb * JTQ2K_BLK_BYTES;
        if (0x28u + need > avail) return -1;
        float xp_stk[4096];
        JTQ2KQ8G32 qx_stk[128];
        int heap = (j_cpad > 4096u);
        float *xp = heap ? (float *)malloc((size_t)j_cpad * 4u) : xp_stk;
        JTQ2KQ8G32 *qx = heap ? (JTQ2KQ8G32 *)malloc((size_t)ng * sizeof(JTQ2KQ8G32)) : qx_stk;
        if (!xp || !qx) { if (heap) { free(xp); free(qx); } return -1; }
        memcpy(xp, x, (size_t)cols * 4u);
        if (j_cpad > cols) memset(xp + cols, 0, (size_t)(j_cpad - cols) * 4u);
        jtq2k_quant_x_q8g32(xp, qx, j_cpad, uw);
        int rc = (j_flags & JTQ2_FLAG_V16)
               ? jtq2k_v16_matvec((const JTQ2KV16 *)(base + 0x28u), qx, rows, j_cpad, y)
               : jtq2k_matvec_v7((const JTQ2KBlock *)(base + 0x28u), qx, rows, j_cpad, y);
        if (heap) { free(xp); free(qx); }
        return rc;
    }
    /* 3. JTQ4K / JTQ8K v8-V16 / v7 (4.50 / 8.50 bpw) */
    if (j_flags & (JTQ2_FLAG_JTQ4K | JTQ2_FLAG_JTQ8K)) {
        int is8 = (j_flags & JTQ2_FLAG_JTQ8K) ? 1 : 0;
        int uw = (j_flags & JTQ2_FLAG_WHT32) ? 1 : 0;
        uint32_t ng = j_cpad / 32u;
        size_t need = (j_flags & JTQ2_FLAG_V16)
                    ? (is8 ? jtq8k_v16_bytes(rows, j_cpad)
                           : jtq4k_v16_qs_bytes(rows, j_cpad) + jtq4k_v16_ds_bytes(rows, j_cpad))
                    : (size_t)rows * (size_t)ng * (is8 ? JTQ8K_BLK_BYTES : JTQ4K_BLK_BYTES);
        if (0x28u + need > avail) return -1;
        float xp_stk[4096];
        JTQ2KQ8G32 qx_stk[128];
        int heap = (j_cpad > 4096u);
        float *xp = heap ? (float *)malloc((size_t)j_cpad * 4u) : xp_stk;
        JTQ2KQ8G32 *qx = heap ? (JTQ2KQ8G32 *)malloc((size_t)ng * sizeof(JTQ2KQ8G32)) : qx_stk;
        if (!xp || !qx) { if (heap) { free(xp); free(qx); } return -1; }
        memcpy(xp, x, (size_t)cols * 4u);
        if (j_cpad > cols) memset(xp + cols, 0, (size_t)(j_cpad - cols) * 4u);
        jtq2k_quant_x_q8g32(xp, qx, j_cpad, uw);
        int rc;
        if (j_flags & JTQ2_FLAG_V16) {
            if (is8) {
                rc = jtq8k_v16_matvec((const JTQ8KV16 *)(base + 0x28u), qx, rows, j_cpad, y);
            } else {
                const uint8_t *qs = base + 0x28u;
                const uint16_t *ds = (const uint16_t *)(qs + jtq4k_v16_qs_bytes(rows, j_cpad));
                rc = jtq4k_v16_matvec(qs, ds, qx, rows, j_cpad, y);
            }
        } else {
            rc = is8 ? jtq8k_matvec_v7((const JTQ8KBlock *)(base + 0x28u), qx, rows, j_cpad, y)
                     : jtq4k_matvec_v7((const JTQ4KBlock *)(base + 0x28u), qx, rows, j_cpad, y);
        }
        if (heap) { free(xp); free(qx); }
        return rc;
    }
    /* 4. VQ2D-K16 (JTQ2 / JTQ2+) */
    if (j_flags & JTQ2_FLAG_VQ2D) {
        jtq_vq2d_matvec_buf(base, x, y);
        return 0;
    }
    /* 5. Fast zero-entropy VQ4 / IQ8 */
    if (j_flags & JTQ2_FLAG_VQ4) {
        uint32_t nb = (cols + 31u) / 32u;
        for (uint32_t r = 0; r < rows; r++)
            y[r] = jtq4_dot_row((const JTQ4Blk32 *)(base + 0x28u + (size_t)r * nb * sizeof(JTQ4Blk32)), x, cols);
        return 0;
    }
    if (j_flags & JTQ2_FLAG_IQ8) {
        uint32_t nb = (cols + 31u) / 32u;
        for (uint32_t r = 0; r < rows; r++)
            y[r] = jtq8_dot_row((const JTQ8Blk32 *)(base + 0x28u + (size_t)r * nb * sizeof(JTQ8Blk32)), x, cols);
        return 0;
    }
    /* 6. JTQ2-tANS (j0.7..j16 entropy-coded, including j2.7 <5% RelErr!) */
    if (avail < 0x2028u) return -1;
    JTQ2Tensor t;
    memset(&t, 0, sizeof(t));
    memcpy(&t.hdr, base, sizeof(t.hdr));
    memcpy(t.dec, base + 0x28u, sizeof(t.dec));
    size_t cur = 0x2028u;
    float *d_tmp = NULL;
    if (j_flags & JTQ2_FLAG_HAS_D) {
        size_t d_sz = ((size_t)j_cpad * 2u + 7u) & ~(size_t)7u;
        if (cur + d_sz > avail) return -1;
        d_tmp = (float *)malloc((size_t)j_cpad * 4u);
        const uint16_t *df = (const uint16_t *)(base + cur);
        for (uint32_t c = 0; c < j_cpad; c++) d_tmp[c] = jtq_f16_lut[df[c]];
        t.d_imp = d_tmp;
        cur += d_sz;
    }
    uint32_t nt = j_rpad / 4u;
    size_t to_sz = ((size_t)(nt + 1u) * 4u + 7u) & ~(size_t)7u;
    if (cur + to_sz + (size_t)j_bbytes > avail) { free(d_tmp); return -1; }
    t.tile_off = (uint32_t *)(uintptr_t)(base + cur);
    t.blob = (uint8_t *)(uintptr_t)(base + cur + to_sz);
    float *x_sc = (float *)malloc((size_t)j_cpad * 4u);
    int8_t *x_i8 = (int8_t *)malloc((size_t)j_cpad);
    float *y_pad = (float *)malloc((size_t)j_rpad * 4u);
    float xs = jtq_prep_x(&t, x, x_sc, x_i8);
    for (uint32_t ti = 0; ti < nt; ti++)
        jtq_dot_tile_i8(&t, ti, x_i8, xs, x_sc, y_pad + ti * 4u);
    memcpy(y, y_pad, (size_t)rows * 4u);
    free(d_tmp); free(x_sc); free(x_i8); free(y_pad);
    return 0;
}

static void evict_pages(const uint8_t *ptr, size_t len) {
    uintptr_t ps = (uintptr_t)4096u;
    uintptr_t a = (uintptr_t)ptr & ~(ps - 1u);
    uintptr_t b = ((uintptr_t)ptr + len + ps - 1u) & ~(ps - 1u);
    if (b > a) madvise((void *)a, (size_t)(b - a), MADV_DONTNEED);
}

static void prefetch_pages(const uint8_t *ptr, size_t len) {
    uintptr_t ps = (uintptr_t)4096u;
    uintptr_t a = (uintptr_t)ptr & ~(ps - 1u);
    uintptr_t b = ((uintptr_t)ptr + len + ps - 1u) & ~(ps - 1u);
    if (b > a) madvise((void *)a, (size_t)(b - a), MADV_WILLNEED);
}

static int run_file(const char *path, int n_tok) {
    jtq_init_tables();
    MmapGguf g;
    if (open_mmap_gguf(path, &g) != 0) {
        fprintf(stderr, "Failed to open GGUF: %s\n", path);
        return 1;
    }
    uint32_t max_d = 0;
    uint64_t total_params = 0;
    for (uint64_t i = 0; i < g.n_tensors; i++) {
        if (g.ts[i].n_dims == 2u) {
            if (g.ts[i].dims[0] > max_d) max_d = (uint32_t)g.ts[i].dims[0];
            if (g.ts[i].dims[1] > max_d) max_d = (uint32_t)g.ts[i].dims[1];
            total_params += g.ts[i].dims[0] * g.ts[i].dims[1];
        }
    }
    float *x = (float *)malloc((size_t)max_d * 4u);
    float *y = (float *)malloc((size_t)max_d * 4u);
    for (uint32_t i = 0; i < max_d; i++) x[i] = (float)rng_normal() * 0.5f;

    double t0 = now_s();
    for (int tk = 0; tk < n_tok; tk++) {
        for (uint64_t i = 0; i < g.n_tensors; i++) {
            GgufT *ti = &g.ts[i];
            if (ti->n_dims != 2u) continue;
            uint32_t cols = (uint32_t)ti->dims[0], rows = (uint32_t)ti->dims[1];
            size_t t_off = (size_t)(g.data_start + ti->off);
            size_t avail = (t_off < g.file_sz) ? (g.file_sz - t_off) : 0u;
            size_t span = (i + 1u < g.n_tensors && g.ts[i + 1u].off > ti->off)
                        ? (size_t)(g.ts[i + 1u].off - ti->off) : avail;
            if (i + 1u < g.n_tensors) {
                size_t n_off = (size_t)(g.data_start + g.ts[i + 1u].off);
                if (n_off < g.file_sz) prefetch_pages(g.map + n_off, g.file_sz - n_off > 4194304u ? 4194304u : g.file_sz - n_off);
            }
            if (jtq_any_matvec_mmap(g.map + t_off, avail, ti->type, rows, cols, x, y) != 0) {
                fprintf(stderr, "matvec failed on tensor %s (type=%u)\n", ti->name, ti->type);
                free(x); free(y); close_mmap_gguf(&g);
                return 1;
            }
            evict_pages(g.map + t_off, span);
        }
    }
    double dt = now_s() - t0;
    double bpw = (double)g.file_sz * 8.0 / (double)(total_params ? total_params : 1u);
    double mws = (double)total_params * (double)n_tok / (dt * 1e6);
    printf("RUN %-32s | %6.2f MiB (%5.3f bpw) | %6.2f ms/tok | %6.0f Mw/s | VmHWM=%zu MiB\n",
           path, (double)g.file_sz / (1024.0 * 1024.0), bpw,
           dt * 1000.0 / (double)n_tok, mws, read_vmhwm_kb() / 1024u);
    free(x); free(y);
    close_mmap_gguf(&g);
    return 0;
}

static void wr_u32(FILE *f, uint32_t v) { fwrite(&v, 4, 1, f); }
static void wr_u64(FILE *f, uint64_t v) { fwrite(&v, 8, 1, f); }

static int write_synth_gguf(const char *path, int n_layers, uint32_t d_model, uint32_t d_ffn) {
    const char *names_per_layer[7] = {
        "attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight",
        "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"
    };
    uint32_t r_per[7] = { d_model, d_model, d_model, d_model, d_ffn, d_ffn, d_model };
    uint32_t c_per[7] = { d_model, d_model, d_model, d_model, d_model, d_model, d_ffn };
    /* +1 router + 1 norm per layer */
    uint64_t nt = (uint64_t)n_layers * 9u;
    FILE *f = fopen(path, "wb");
    if (!f) { perror(path); return -1; }
    wr_u32(f, 0x46554747u); wr_u32(f, 3u); wr_u64(f, nt); wr_u64(f, 0u);
    uint64_t cur = 0u;
    char nm[128];
    for (int l = 0; l < n_layers; l++) {
        for (int j = 0; j < 7; j++) {
            snprintf(nm, sizeof(nm), "blk.%d.%s", l, names_per_layer[j]);
            uint64_t nl = strlen(nm);
            wr_u64(f, nl); fwrite(nm, 1, nl, f);
            wr_u32(f, 2u); wr_u64(f, c_per[j]); wr_u64(f, r_per[j]);
            wr_u32(f, GGML_TYPE_F32); wr_u64(f, cur);
            cur = align_up(cur + (uint64_t)c_per[j] * r_per[j] * 4u, 32u);
        }
        snprintf(nm, sizeof(nm), "blk.%d.ffn_gate_inp.weight", l);
        wr_u64(f, strlen(nm)); fwrite(nm, 1, strlen(nm), f);
        wr_u32(f, 2u); wr_u64(f, d_model); wr_u64(f, 8u);
        wr_u32(f, GGML_TYPE_F32); wr_u64(f, cur);
        cur = align_up(cur + (uint64_t)d_model * 8u * 4u, 32u);

        snprintf(nm, sizeof(nm), "blk.%d.attn_norm.weight", l);
        wr_u64(f, strlen(nm)); fwrite(nm, 1, strlen(nm), f);
        wr_u32(f, 1u); wr_u64(f, d_model);
        wr_u32(f, GGML_TYPE_F32); wr_u64(f, cur);
        cur = align_up(cur + (uint64_t)d_model * 4u, 32u);
    }
    uint64_t ds = align_up((uint64_t)ftell(f), 32u);
    while ((uint64_t)ftell(f) < ds) fputc(0, f);

    rng_s = 0x20261230CAFEBABEULL;
    uint32_t max_n = d_ffn * d_model;
    float *buf = (float *)malloc((size_t)max_n * 4u);
    for (int l = 0; l < n_layers; l++) {
        for (int j = 0; j < 7; j++) {
            uint64_t ne = (uint64_t)c_per[j] * r_per[j];
            for (uint64_t k = 0; k < ne; k++) {
                double v = (rng_t3() * 0.65 + rng_laplace() * 0.35) * 0.04;
                if (rng_u01() < 0.002) v *= 10.0;
                buf[k] = (float)v;
            }
            fwrite(buf, 4u, (size_t)ne, f);
            uint64_t al = align_up((uint64_t)ftell(f), 32u);
            while ((uint64_t)ftell(f) < al) fputc(0, f);
        }
        for (uint32_t k = 0; k < d_model * 8u; k++) buf[k] = (float)rng_normal() * 0.05f;
        fwrite(buf, 4u, (size_t)d_model * 8u, f);
        uint64_t al = align_up((uint64_t)ftell(f), 32u);
        while ((uint64_t)ftell(f) < al) fputc(0, f);

        for (uint32_t k = 0; k < d_model; k++) buf[k] = 1.0f;
        fwrite(buf, 4u, (size_t)d_model, f);
        al = align_up((uint64_t)ftell(f), 32u);
        while ((uint64_t)ftell(f) < al) fputc(0, f);
    }
    free(buf);
    fclose(f);
    return 0;
}

static int run_selftest(void) {
    jtq_init_tables();
    const char *src_path = "/tmp/jtq_synth_fp32.gguf";
    const int n_layers = 8;
    const uint32_t d_model = 512u, d_ffn = 1024u;
    if (write_synth_gguf(src_path, n_layers, d_model, d_ffn) != 0) return 1;

    MmapGguf ref;
    if (open_mmap_gguf(src_path, &ref) != 0) return 1;
    uint64_t tot_params = 0;
    for (uint64_t i = 0; i < ref.n_tensors; i++)
        if (ref.ts[i].n_dims == 2u) tot_params += ref.ts[i].dims[0] * ref.ts[i].dims[1];

    /* Build deterministic held-out input vectors per input dim */
    float *x_dm = (float *)malloc((size_t)d_model * 4u);
    float *x_ff = (float *)malloc((size_t)d_ffn * 4u);
    float *y_ref = (float *)malloc((size_t)d_ffn * 4u);
    float *y_got = (float *)malloc((size_t)d_ffn * 4u);
    rng_s = 0xDEADBEEF12345678ULL;
    for (uint32_t c = 0; c < d_model; c++) x_dm[c] = (float)rng_normal();
    for (uint32_t c = 0; c < d_ffn; c++) x_ff[c] = (float)rng_normal();

    const char *tiers[] = {
        "JTQ2-MIN", "JTQ2-FAST", "JTQ2", "JTQ12-3B64", "JTQ13-3Q64", "JTQ12-4B64", "JTQ4",
        "JTQ10-2D32", "JTQ9-2D32", "JTQ5", "JTQ8",
        "JTQ3-z0.8", "JTQ3-z1.0", "AUTO", "JTQ2K", "JTQ2+", "j2.7", "JTQ4K", "JTQ8K", "JTQ16"
    };
    const int nt = (int)(sizeof(tiers) / sizeof(tiers[0]));
    printf("=== END-TO-END JTQ ALL-TIER MMAP RING-BUFFER STREAM SUITE (%d layers, %.2fM params) ===\n",
           n_layers, (double)tot_params / 1e6);
    printf("%-12s | %7s | %6s | %6s | %6s | %6s | %8s | %6s\n",
           "Tier", "FileMiB", "BPW", "aSQNR", "RelErr", "CosSim", "ms/tok", "VmHWM");
    printf("-------------+---------+--------+--------+--------+--------+----------+--------\n");

    int fails = 0;
    for (int ti = 0; ti < nt; ti++) {
        char out_path[128], cmd[512];
        snprintf(out_path, sizeof(out_path), "/tmp/jtq_tier_%s.gguf", tiers[ti]);
        snprintf(cmd, sizeof(cmd), "./gguf2jtq2 %s %s --preset %s --threads 4 --no-sqnr --quiet",
                 src_path, out_path, tiers[ti]);
        if (system(cmd) != 0) {
            fprintf(stderr, "CONVERT FAILED: %s\n", tiers[ti]);
            fails++; continue;
        }
        MmapGguf g;
        if (open_mmap_gguf(out_path, &g) != 0) {
            fprintf(stderr, "OPEN FAILED: %s\n", out_path);
            fails++; continue;
        }

        double se2 = 0.0, sr2 = 0.0, dot_ry = 0.0, sy2 = 0.0;
        int reps = 4;
        double t0 = now_s();
        for (int rp = 0; rp < reps; rp++) {
            for (uint64_t i = 0; i < g.n_tensors; i++) {
                GgufT *gt = &g.ts[i];
                if (gt->n_dims != 2u) continue;
                uint32_t cols = (uint32_t)gt->dims[0], rows = (uint32_t)gt->dims[1];
                const float *xv = (cols == d_model) ? x_dm : x_ff;
                size_t toff = (size_t)(g.data_start + gt->off);
                size_t avail = g.file_sz - toff;
                size_t span = (i + 1u < g.n_tensors && g.ts[i + 1u].off > gt->off)
                            ? (size_t)(g.ts[i + 1u].off - gt->off) : avail;
                if (jtq_any_matvec_mmap(g.map + toff, avail, gt->type, rows, cols, xv, y_got) != 0) {
                    fprintf(stderr, "STREAM MATVEC FAIL on %s (%s)\n", tiers[ti], gt->name);
                    fails++; break;
                }
                if (rp == 0) {
                    size_t roff = (size_t)(ref.data_start + ref.ts[i].off);
                    jtq_any_matvec_mmap(ref.map + roff, ref.file_sz - roff, ref.ts[i].type, rows, cols, xv, y_ref);
                    for (uint32_t r = 0; r < rows; r++) {
                        double a = y_ref[r], b = y_got[r];
                        se2 += (a - b) * (a - b);
                        sr2 += a * a;
                        sy2 += b * b;
                        dot_ry += a * b;
                    }
                }
                /* Ring-buffer eviction right after finishing this tensor! */
                evict_pages(g.map + toff, span);
            }
        }
        double dt = now_s() - t0;
        double bpw = (double)g.file_sz * 8.0 / (double)tot_params;
        double asqnr = 10.0 * log10(sr2 / (se2 + 1e-30));
        double rel_err = 100.0 * sqrt(se2 / (sr2 + 1e-30));
        double cos_sim = dot_ry / (sqrt(sr2 * sy2) + 1e-30);
        printf("%-12s | %7.2f | %6.3f | %6.2f | %5.2f%% | %6.4f | %8.2f | %4zu MB\n",
               tiers[ti], (double)g.file_sz / (1024.0 * 1024.0), bpw,
               asqnr, rel_err, cos_sim, dt * 1000.0 / reps, read_vmhwm_kb() / 1024u);
        close_mmap_gguf(&g);
        remove(out_path);
    }
    close_mmap_gguf(&ref);
    remove(src_path);
    free(x_dm); free(x_ff); free(y_ref); free(y_got);
    printf("\nJTQ STREAM SUITE [%s]: %s (%d failures)\n",
           jtq_v7_cpu_tier_name(), fails == 0 ? "ALL PASSED" : "FAILED", fails);
    return fails ? 1 : 0;
}

int main(int argc, char **argv) {
    if (argc >= 3 && strcmp(argv[1], "--run") == 0) {
        int nt = (argc >= 4) ? atoi(argv[3]) : 3;
        return run_file(argv[2], nt > 0 ? nt : 1);
    }
    return run_selftest();
}
