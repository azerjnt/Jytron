/*
 * Jytron Standalone Native Runtime & VM (C11, zero Python, zero external deps).
 * Implements the full English Jytron 2.0 language: lexer, bytecode compiler,
 * stack VM, interactive REPL, inline `-c`, FIPS 180-4 SHA-256, IEEE-754 binary32
 * Transformer kernels (`quality("lossless" | "fast")`), and the standalone
 * zero-libc ARM64 Linux ELF64 AOT compiler (`jytron build` / `jytronc`).
 */
#define _POSIX_C_SOURCE 200809L
#define _DEFAULT_SOURCE
#define _BSD_SOURCE
#ifdef __APPLE__
#define _DARWIN_C_SOURCE
#endif

#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <fenv.h>
#include <inttypes.h>
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <poll.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>
#include "jy_iq3_tables.h"
#if defined(__linux__)
#include <sys/syscall.h>
#endif
#if defined(__linux__) && defined(__aarch64__)
#include <sys/auxv.h>
#elif defined(__APPLE__) && defined(__aarch64__)
#include <sys/types.h>
#include <sys/sysctl.h>
#endif

#include "sha256.h"
#include "sha256_x86.h"
#include "jy_progress.h"
#include "jquant/jquant_v9_simd.h"
#include "jquant/jquant_v10_simd.h"
#include "jquant/jquant_v12.h"
#include "jquant/jquant_v13.h"

#define JYTRON_VERSION "3.0.0"

static int g_prog_argc = 0;
static int g_cpu_spin_budget = 64;
#define JY_CALL_SHA256_ALIAS 0x40

static int64_t jy_detect_cpu_caps(void) {
    int64_t caps = 0;
#if defined(__linux__) && defined(__aarch64__)
    unsigned long hw = getauxval(AT_HWCAP);
    caps |= 2; /* NEON mandatory on AArch64 */
    if (hw & (1UL << 20)) caps |= 1; /* HWCAP_ASIMDDP (SDOT.4s) */
    if (hw & (1UL << 9))  caps |= 4; /* HWCAP_FPHP */
#elif defined(__APPLE__) && defined(__aarch64__)
    caps |= 2 | 4;
    int v = 0;
    size_t sz = sizeof(v);
    if (sysctlbyname("hw.optional.arm.FEAT_DotProd", &v, &sz, NULL, 0) == 0 && v) caps |= 1;
#elif (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx2")) caps |= 8;
#endif
    return caps;
}
static char **g_prog_argv = NULL;

/* ---------------- Opcodes ---------------- */
enum Op {
    OP_PUSH = 0, OP_LOAD, OP_STORE, OP_ADD, OP_SUB, OP_MUL, OP_DIV, OP_VEC,
    OP_CALL, OP_PRINT, OP_NEG, OP_JMP, OP_JZ, OP_LT, OP_GT, OP_EQ, OP_LE,
    OP_GE, OP_NE, OP_RET, OP_DIM, OP_ALOAD, OP_ASTORE, OP_PDIM, OP_I8DIM,
    OP_DOT4, OP_MATVEC4, OP_LAYER4F, OP_LAYER2, OP_LOAD_BIN, OP_PRINTS, OP_PUTB,
    OP_MATMUL4, OP_SMATVEC4, OP_TOPK, OP_MATVEC4E, OP_HDIM, OP_P8DIM,
    OP_MATVEC8, OP_MATMUL8, OP_FDIM, OP_TR_OP, OP_TR_EXPR,
    OP_MOD, OP_SHL, OP_SHR, OP_BAND, OP_BXOR, OP_BOR, OP_POP,
    OP_STR_EQ, OP_STR_PUT
};

static const char *OP_NAMES[] = {
    "PUSH","LOAD","STORE","ADD","SUB","MUL","DIV","VEC","CALL","PRINT","NEG",
    "JMP","JZ","LT","GT","EQ","LE","GE","NE","RET","DIM","ALOAD","ASTORE",
    "PDIM","I8DIM","DOT4","MATVEC4","LAYER4F","LAYER2","LOAD_BIN","PRINTS",
    "PUTB","MATMUL4","SMATVEC4","TOPK","MATVEC4E","HDIM","P8DIM","MATVEC8",
    "MATMUL8","FDIM","TR_OP","TR_EXPR",
    "MOD","SHL","SHR","BAND","BXOR","BOR","POP","STR_EQ","STR_PUT"
};

static const int8_t JY_TABLO[16] = {
    -127, -98, -76, -58, -41, -26, -13, 0,
      13,  26,  41,  58,  76,  98, 127, 0
};

/* ---------------- Helpers ---------------- */
static void die(int code, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vfprintf(stderr, fmt, ap);
    va_end(ap);
    fputc('\n', stderr);
    exit(code);
}

static void *xmalloc(size_t n) {
    void *p = malloc(n ? n : 1);
    if (!p) die(2, "out of memory (%zu bytes)", n);
    return p;
}

static void *xcalloc(size_t cnt, size_t sz) {
    void *p = calloc(cnt ? cnt : 1, sz ? sz : 1);
    if (!p) die(2, "out of memory (%zu x %zu bytes)", cnt, sz);
    return p;
}

static void *xrealloc(void *ptr, size_t n) {
    void *p = realloc(ptr, n ? n : 1);
    if (!p) die(2, "out of memory (%zu bytes)", n);
    return p;
}

static char *xstrdup(const char *s) {
    size_t n = strlen(s) + 1;
    char *p = xmalloc(n);
    memcpy(p, s, n);
    return p;
}

static size_t pack_bytes(int64_t n) {
    int64_t blk = n / 32;
    int64_t rem = n % 32;
    return (size_t)(blk * 16 + (rem < 16 ? rem : 16));
}

static uint16_t read_u16_le(const uint8_t *p) {
    return (uint16_t)p[0] | ((uint16_t)p[1] << 8);
}

static uint32_t read_u32_le(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static uint64_t read_u64_le(const uint8_t *p) {
    return (uint64_t)read_u32_le(p) | ((uint64_t)read_u32_le(p + 4) << 32);
}

static void write_u32_le(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFU);
    p[1] = (uint8_t)((v >> 8) & 0xFFU);
    p[2] = (uint8_t)((v >> 16) & 0xFFU);
    p[3] = (uint8_t)((v >> 24) & 0xFFU);
}

static void write_u64_le(uint8_t *p, uint64_t v) {
    write_u32_le(p, (uint32_t)(v & 0xFFFFFFFFULL));
    write_u32_le(p + 4, (uint32_t)(v >> 32));
}

static float jy_f16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000U) << 16;
    uint32_t exp  = (h >> 10) & 0x1FU;
    uint32_t mant = h & 0x03FFU;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400U) == 0) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x03FFU;
            bits = sign | ((exp + 127 - 15) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000U | (mant << 13);
    } else {
        bits = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float out;
    memcpy(&out, &bits, 4);
    return out;
}

/* Exact JTQ v11/v12 (R16C4 + XorRHT-1.5p + optional CD-3) zero-copy mmap matvec / GEMM helper. */
static int jy_jtq11_gemm_range(const uint8_t *base, int64_t avail, int64_t first_row, int64_t rows,
                               int64_t cols, int64_t m_tok, const float *xp, float *outp) {
    if (avail < 0x28) return -1;
    uint32_t j_rows, j_cols, j_rpad, j_cpad, j_flags, j_pad0;
    uint64_t j_bbytes;
    memcpy(&j_rows, base + 0x00, 4);
    memcpy(&j_cols, base + 0x04, 4);
    memcpy(&j_rpad, base + 0x08, 4);
    memcpy(&j_cpad, base + 0x0C, 4);
    memcpy(&j_flags, base + 0x10, 4);
    memcpy(&j_pad0, base + 0x1C, 4);
    memcpy(&j_bbytes, base + 0x20, 8);
    uint32_t blk_sz = (uint32_t)jtq_v11_tile_bytes(j_flags);
    if (blk_sz == 0u) return -1;
    if (first_row < 0 || rows < 0 || first_row > (int64_t)j_rows ||
        rows > (int64_t)j_rows - first_row || (int64_t)j_cols != cols ||
        j_cpad == 0u || (j_cpad & 255u) != 0u || j_cpad < j_cols || j_cpad > 32768u) return -1;
    if (j_rpad < j_rows || (j_rpad & 15u) != 0u) return -1;
    uint64_t nrg = (uint64_t)(j_rpad / 16u);
    uint64_t nb = (uint64_t)(j_cpad / 256u);
    uint64_t need = nrg * nb * (uint64_t)blk_sz;
    if (need > j_bbytes || j_bbytes > (uint64_t)(avail - 0x28)) return -1;
    const uint8_t *blob = base + 0x28;
    float *xr_scratch = (float *)malloc((size_t)j_cpad * sizeof(float));
    uint32_t end_row = (uint32_t)(first_row + rows);
    if (m_tok <= 1) {
        V11Act act;
        if (jtq_v11_act_alloc(&act, j_cpad) != 0) {
            free(xr_scratch);
            return -1;
        }
        if (m_tok == 1) {
            jtq_v11_prepare_act(xp, xr_scratch, (uint32_t)cols, j_cpad, j_flags, &act);
            jtq_v13_matvec_range_simd(blob, &act, j_flags, j_pad0, (uint32_t)first_row, end_row, j_cpad, outp);
        }
        jtq_v11_act_free(&act);
        free(xr_scratch);
        return 1;
    }
    int64_t batch_cap = (m_tok < 8) ? m_tok : 8;
    V11Act acts[8];
    memset(acts, 0, sizeof(acts));
    for (int64_t b = 0; b < batch_cap; b++) {
        if (jtq_v11_act_alloc(&acts[b], j_cpad) != 0) {
            for (int64_t j = 0; j < b; j++) jtq_v11_act_free(&acts[j]);
            free(xr_scratch);
            return -1;
        }
    }
    for (int64_t m0 = 0; m0 < m_tok; m0 += batch_cap) {
        int64_t mb = (m_tok - m0 < batch_cap) ? (m_tok - m0) : batch_cap;
        for (int64_t b = 0; b < mb; b++) {
            jtq_v11_prepare_act(xp + (m0 + b) * cols, xr_scratch, (uint32_t)cols, j_cpad, j_flags, &acts[b]);
        }
        jtq_v13_gemm_range_simd(blob, acts, (uint32_t)mb, j_flags, j_pad0,
                                (uint32_t)first_row, end_row, j_cpad,
                                outp + m0 * rows, (uint32_t)rows);
    }
    for (int64_t b = 0; b < batch_cap; b++) jtq_v11_act_free(&acts[b]);
    free(xr_scratch);
    return 1;
}

/* Exact JTQ v10 (2Q/2D16/2D32/4B64/5B32/6BF + XorRHT-1.5p) zero-copy mmap matvec / GEMM helper. */
static int jy_jtq10_gemm_range(const uint8_t *base, int64_t avail, int64_t first_row, int64_t rows,
                               int64_t cols, int64_t m_tok, const float *xp, float *outp) {
    if (avail < 0x28) return -1;
    uint32_t j_rows, j_cols, j_rpad, j_cpad, j_flags;
    uint64_t j_bbytes;
    memcpy(&j_rows, base + 0x00, 4);
    memcpy(&j_cols, base + 0x04, 4);
    memcpy(&j_rpad, base + 0x08, 4);
    memcpy(&j_cpad, base + 0x0C, 4);
    memcpy(&j_flags, base + 0x10, 4);
    memcpy(&j_bbytes, base + 0x20, 8);
    uint32_t blk_sz = (uint32_t)jtq_v10_block_bytes(j_flags);
    if (blk_sz == 0u) return -1;
    if (first_row < 0 || rows < 0 || first_row > (int64_t)j_rows ||
        rows > (int64_t)j_rows - first_row || (int64_t)j_cols != cols ||
        j_cpad == 0u || (j_cpad & 255u) != 0u || j_cpad < j_cols || j_cpad > 32768u) return -1;
    if (j_rpad < j_rows || (j_rpad & 15u) != 0u) return -1;
    uint64_t nrg = (uint64_t)(j_rpad / 16u);
    uint64_t nb = (uint64_t)(j_cpad / 256u);
    uint64_t need = nrg * nb * (uint64_t)blk_sz;
    if (need > j_bbytes || j_bbytes > (uint64_t)(avail - 0x28)) return -1;
    const void *blob = (const void *)(base + 0x28);
    for (int64_t m = 0; m < m_tok; m++) {
        if (jtq_v10_matvec_range(j_flags, blob, (uint32_t)first_row, (uint32_t)rows,
                                 (uint32_t)cols, j_cpad,
                                 xp + m * cols, outp + m * rows) != 0) {
            return -1;
        }
    }
    return 1;
}

/* Exact JTQ v9 (2D16/2D32/4B64/5B32/6BF + CrossRHT) zero-copy mmap matvec / GEMM helper. */
static int jy_jtq9_gemm_range(const uint8_t *base, int64_t avail, int64_t first_row, int64_t rows,
                              int64_t cols, int64_t m_tok, const float *xp, float *outp) {
    if (avail < 0x28) return -1;
    uint32_t j_rows, j_cols, j_rpad, j_cpad, j_flags;
    uint64_t j_bbytes;
    memcpy(&j_rows, base + 0x00, 4);
    memcpy(&j_cols, base + 0x04, 4);
    memcpy(&j_rpad, base + 0x08, 4);
    memcpy(&j_cpad, base + 0x0C, 4);
    memcpy(&j_flags, base + 0x10, 4);
    memcpy(&j_bbytes, base + 0x20, 8);
    uint32_t blk_sz = (uint32_t)jtq_v9_block_bytes(j_flags);
    if (blk_sz == 0u) return -1;
    if (first_row < 0 || rows < 0 || first_row > (int64_t)j_rows ||
        rows > (int64_t)j_rows - first_row || (int64_t)j_cols != cols ||
        j_cpad == 0u || (j_cpad & 255u) != 0u || j_cpad < j_cols || j_cpad > 32768u) return -1;
    if (j_rpad < j_rows || (j_rpad & 15u) != 0u) return -1;
    uint64_t nrg = (uint64_t)(j_rpad / 16u);
    uint64_t nb = (uint64_t)(j_cpad / 256u);
    uint64_t need = nrg * nb * (uint64_t)blk_sz;
    if (need > j_bbytes || j_bbytes > (uint64_t)(avail - 0x28)) return -1;
    const void *blob = (const void *)(base + 0x28);
    for (int64_t m = 0; m < m_tok; m++) {
        if (jtq_v9_matvec_range(j_flags, blob, (uint32_t)first_row, (uint32_t)rows,
                                (uint32_t)cols, j_cpad,
                                xp + m * cols, outp + m * rows) != 0) {
            return -1;
        }
    }
    return 1;
}

/* Exact JTQ2 v6 (JTQ2K: 84 B/256 ASYM-16 + L2-CD3 + auto-WHT32 + Q8g32) zero-copy mmap
 * matvec / batched GEMM helper (VM reference; matches ARM64 jc_jtq2k_* bit-for-bit!). */
static int jy_jtq2k_gemm_range(const uint8_t *base, int64_t avail, int64_t first_row, int64_t rows,
                               int64_t cols, int64_t m_tok, const float *xp, float *outp) {
    if (avail < 0x28) return -1;
    uint32_t j_rows, j_cols, j_rpad, j_cpad, j_flags;
    uint64_t j_bbytes;
    memcpy(&j_rows, base + 0x00, 4);
    memcpy(&j_cols, base + 0x04, 4);
    memcpy(&j_rpad, base + 0x08, 4);
    memcpy(&j_cpad, base + 0x0C, 4);
    memcpy(&j_flags, base + 0x10, 4);
    memcpy(&j_bbytes, base + 0x20, 8);
    if (!(j_flags & 256u)) return -1;
    if (first_row < 0 || rows < 0 || first_row > (int64_t)j_rows ||
        rows > (int64_t)j_rows - first_row || (int64_t)j_cols != cols ||
        j_cpad == 0 || (j_cpad & 255u) != 0 || j_cpad < j_cols || j_cpad > 28672u) return -1;
    if (j_rpad < j_rows || (j_rpad & 3u) != 0) return -1;
    uint32_t nb = j_cpad / 256u;
    uint64_t row_bytes = (uint64_t)nb * 84u;
    if ((uint64_t)j_rpad * row_bytes > j_bbytes) return -1;
    if (j_bbytes > (uint64_t)(avail - 0x28)) return -1;
    int use_wht = (j_flags & 512u) ? 1 : 0;
    const uint8_t *blks = base + 0x28;
    uint32_t ng = j_cpad / 32u;

    int8_t *aq = (int8_t *)calloc((size_t)m_tok * j_cpad, 1);
    int16_t *abs_sum = (int16_t *)calloc((size_t)m_tok * ng * 2u, sizeof(int16_t));
    float *xd = (float *)malloc((size_t)m_tok * ng * sizeof(float));
    float *xpad = (float *)calloc(j_cpad, sizeof(float));
    if (!aq || !abs_sum || !xd || !xpad) { free(aq); free(abs_sum); free(xd); free(xpad); return -1; }

    for (int64_t m = 0; m < m_tok; m++) {
        memcpy(xpad, xp + m * cols, (size_t)cols * sizeof(float));
        if (j_cpad > (uint32_t)cols) memset(xpad + cols, 0, (size_t)(j_cpad - (uint32_t)cols) * sizeof(float));
        int8_t *qm = aq + m * j_cpad;
        int16_t *bm = abs_sum + m * ng * 2u;
        float *dm = xd + m * ng;
        float xbuf[32];
        for (uint32_t g = 0; g < ng; g++) {
            const float *xg = xpad + (size_t)g * 32u;
            if (use_wht) {
                for (uint32_t i = 0; i < 32u; i++) {
                    uint32_t h = ((g * 32u + i) & 255u) * 2654435761u;
                    h ^= h >> 16;
                    xbuf[i] = (h & 1u) ? -xg[i] : xg[i];
                }
                for (int len = 1; len < 32; len <<= 1) {
                    for (int i = 0; i < 32; i += len << 1) {
                        for (int j = 0; j < len; j++) {
                            float a = xbuf[i + j], b = xbuf[i + j + len];
                            xbuf[i + j] = a + b;
                            xbuf[i + j + len] = a - b;
                        }
                    }
                }
                const float inv_sq32 = 0.1767766952966369f;
                for (int i = 0; i < 32; i++) xbuf[i] *= inv_sq32;
                xg = xbuf;
            }
            float amax = 0.0f;
            for (int i = 0; i < 32; i++) {
                float a = fabsf(xg[i]);
                if (a > amax) amax = a;
            }
            float sc = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
            float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
            dm[g] = sc;
            int s0 = 0, s1 = 0;
            for (int i = 0; i < 32; i++) {
                float fv = xg[i] * inv;
                int v = (int)nearbyintf(fv);
                if (v > 127) v = 127;
                if (v < -127) v = -127;
                qm[g * 32u + (uint32_t)i] = (int8_t)v;
                if (i < 16) s0 += v; else s1 += v;
            }
            bm[g * 2u] = (int16_t)s0;
            bm[g * 2u + 1u] = (int16_t)s1;
        }
    }

    for (int64_t m = 0; m < m_tok; m++) {
        const int8_t *qm = aq + m * j_cpad;
        const int16_t *bm = abs_sum + m * ng * 2u;
        const float *dm = xd + m * ng;
        float *ym = outp + m * rows;
        for (int64_t rr = 0; rr < rows; rr++) {
            const uint8_t *rp = blks + (size_t)(first_row + rr) * (size_t)row_bytes;
            float sumf = 0.0f;
            for (uint32_t b = 0; b < nb; b++) {
                const uint8_t *bp = rp + (size_t)b * 84u;
                uint16_t d16, dm16;
                memcpy(&d16, bp + 80, 2);
                memcpy(&dm16, bp + 82, 2);
                float d = jy_f16_to_f32(d16);
                float dmin = jy_f16_to_f32(dm16);
                float sd = 0.0f, sm = 0.0f;
                const uint8_t *qp = bp + 16;
                for (int h = 0; h < 8; h++) {
                    uint32_t g = b * 8u + (uint32_t)h;
                    int32_t hsum = 0, hmin = 0;
                    for (int hf = 0; hf < 2; hf++) {
                        uint8_t scb = bp[h * 2 + hf];
                        int32_t sc = scb & 0xF, mn = scb >> 4;
                        const uint8_t *qb = qp + hf * 4;
                        const int8_t *xb = qm + g * 32u + (uint32_t)(hf * 16);
                        int32_t dot = 0;
                        for (int i = 0; i < 4; i++) {
                            uint8_t bt = qb[i];
                            dot += (int32_t)(bt & 3) * xb[i * 4]
                                 + (int32_t)((bt >> 2) & 3) * xb[i * 4 + 1]
                                 + (int32_t)((bt >> 4) & 3) * xb[i * 4 + 2]
                                 + (int32_t)((bt >> 6) & 3) * xb[i * 4 + 3];
                        }
                        hsum += sc * dot;
                        hmin += mn * (int32_t)bm[g * 2u + (uint32_t)hf];
                    }
                    sd += dm[g] * (float)hsum;
                    sm += dm[g] * (float)hmin;
                    qp += 8;
                }
                sumf += d * sd - dmin * sm;
            }
            ym[rr] = sumf;
        }
    }
    free(aq); free(abs_sum); free(xd); free(xpad);
    return 1;
}

/* Exact JTQ2 v3 (VQ2D-K16) zero-copy mmap matvec / batched GEMM helper (VM reference).
 * Matches ARM64 TBL1 + SDOT.4s + fcvtns (round-half-to-even) bit-for-bit in integer dot! */
/* Exact JTQ4 v6 (JTQ4K: 1024u, 18 B/32) & JTQ8 v6 (JTQ8K: 2048u, 34 B/32) zero-copy mmap
 * matvec / batched GEMM helper (VM reference; matches ARM64 jc_jtq4k/8k_* bit-for-bit!). */
static int jy_jtq48k_gemm_range(const uint8_t *base, int64_t avail, int64_t first_row, int64_t rows,
                                int64_t cols, int64_t m_tok, const float *xp, float *outp) {
    if (avail < 0x28) return -1;
    uint32_t j_rows, j_cols, j_rpad, j_cpad, j_flags;
    uint64_t j_bbytes;
    memcpy(&j_rows, base + 0x00, 4);
    memcpy(&j_cols, base + 0x04, 4);
    memcpy(&j_rpad, base + 0x08, 4);
    memcpy(&j_cpad, base + 0x0C, 4);
    memcpy(&j_flags, base + 0x10, 4);
    memcpy(&j_bbytes, base + 0x20, 8);
    int is_8k = (j_flags & 2048u) ? 1 : 0;
    if (!(j_flags & (1024u | 2048u))) return -1;
    if (first_row < 0 || rows < 0 || first_row > (int64_t)j_rows ||
        rows > (int64_t)j_rows - first_row || (int64_t)j_cols != cols ||
        j_cpad == 0 || (j_cpad & 31u) != 0 || j_cpad < j_cols || j_cpad > 28672u) return -1;
    if (j_rpad < j_rows || (j_rpad & 3u) != 0) return -1;
    uint32_t nb = j_cpad / 32u;
    uint32_t blk_b = is_8k ? 34u : 18u;
    uint64_t row_bytes = (uint64_t)nb * blk_b;
    if ((uint64_t)j_rpad * row_bytes > j_bbytes) return -1;
    if (j_bbytes > (uint64_t)(avail - 0x28)) return -1;
    int use_wht = (j_flags & 512u) ? 1 : 0;
    const uint8_t *blks = base + 0x28;

    int8_t *aq = (int8_t *)calloc((size_t)m_tok * j_cpad, 1);
    float *xd = (float *)malloc((size_t)m_tok * nb * sizeof(float));
    float *xpad = (float *)calloc(j_cpad, sizeof(float));
    if (!aq || !xd || !xpad) { free(aq); free(xd); free(xpad); return -1; }

    for (int64_t m = 0; m < m_tok; m++) {
        memcpy(xpad, xp + m * cols, (size_t)cols * sizeof(float));
        if (j_cpad > (uint32_t)cols) memset(xpad + cols, 0, (size_t)(j_cpad - (uint32_t)cols) * sizeof(float));
        int8_t *qm = aq + m * j_cpad;
        float *dm = xd + m * nb;
        float xbuf[32];
        for (uint32_t g = 0; g < nb; g++) {
            const float *xg = xpad + (size_t)g * 32u;
            if (use_wht) {
                for (uint32_t i = 0; i < 32u; i++) {
                    uint32_t h = ((g * 32u + i) & 255u) * 2654435761u;
                    h ^= h >> 16;
                    xbuf[i] = (h & 1u) ? -xg[i] : xg[i];
                }
                for (int len = 1; len < 32; len <<= 1) {
                    for (int i = 0; i < 32; i += len << 1) {
                        for (int j = 0; j < len; j++) {
                            float a = xbuf[i + j], b = xbuf[i + j + len];
                            xbuf[i + j] = a + b; xbuf[i + j + len] = a - b;
                        }
                    }
                }
                const float inv_sq = 0.176776695f;
                for (uint32_t i = 0; i < 32u; i++) xbuf[i] *= inv_sq;
            } else {
                memcpy(xbuf, xg, 32u * sizeof(float));
            }
            float am = 0.0f;
            for (uint32_t i = 0; i < 32u; i++) {
                float a = fabsf(xbuf[i]);
                if (a > am) am = a;
            }
            float sc = (am > 0.0f) ? (am * (1.0f / 127.0f)) : 0.0f;
            float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
            dm[g] = sc;
            for (uint32_t i = 0; i < 32u; i++) {
                float v = xbuf[i] * inv;
                int q = (int)rintf(v);
                if (q < -127) q = -127;
                if (q > 127) q = 127;
                qm[g * 32u + i] = (int8_t)q;
            }
        }
    }

    for (int64_t m = 0; m < m_tok; m++) {
        const int8_t *qm = aq + m * j_cpad;
        const float *dm = xd + m * nb;
        float *om = outp + m * rows;
        for (int64_t r = 0; r < rows; r++) {
            const uint8_t *rp = blks + (uint64_t)(first_row + r) * row_bytes;
            float acc = 0.0f;
            for (uint32_t b = 0; b < nb; b++) {
                const uint8_t *bp = rp + (uint64_t)b * blk_b;
                uint16_t dh = (uint16_t)bp[0] | ((uint16_t)bp[1] << 8);
                uint32_t sign = (uint32_t)(dh & 0x8000u) << 16;
                uint32_t exp = (dh >> 10) & 0x1Fu;
                uint32_t mant = dh & 0x3FFu;
                uint32_t fb;
                if (exp == 0) {
                    if (mant == 0) fb = sign;
                    else {
                        exp = 1;
                        while (!(mant & 0x400u)) { mant <<= 1; exp--; }
                        mant &= 0x3FFu;
                        fb = sign | ((exp + 112u) << 23) | (mant << 13);
                    }
                } else if (exp == 31) {
                    fb = sign | 0x7F800000u | (mant << 13);
                } else {
                    fb = sign | ((exp + 112u) << 23) | (mant << 13);
                }
                float d; memcpy(&d, &fb, 4);
                const int8_t *qb = qm + b * 32u;
                int32_t isum = 0;
                if (is_8k) {
                    const int8_t *qs = (const int8_t *)(bp + 2);
                    for (int i = 0; i < 32; i++) isum += (int32_t)qs[i] * (int32_t)qb[i];
                } else {
                    const uint8_t *qs = bp + 2;
                    for (int i = 0; i < 16; i++) {
                        int32_t q0 = (int32_t)(qs[i] & 15u) - 8;
                        int32_t q1 = (int32_t)(qs[i] >> 4) - 8;
                        isum += q0 * (int32_t)qb[i] + q1 * (int32_t)qb[i + 16];
                    }
                }
                acc += (d * dm[b]) * (float)isum;
            }
            om[r] = acc;
        }
    }

    free(aq); free(xd); free(xpad);
    return 1;
}

/* JTQ3-ZIdx v3 (JTQ2_FLAG_ZIDX = 4096u): row-tail branchless split-list + dual-u64 bitmask sparse */
static int jy_jtq3_zidx_gemm_range(const uint8_t *base, int64_t avail, int64_t first_row, int64_t rows,
                                   int64_t cols, int64_t m_tok, const float *xp, float *outp) {
    if (!base || avail < 0x28 || first_row < 0 || rows < 0 || cols <= 0 || m_tok <= 0) return -1;
    uint32_t j_rows, j_cols, j_cpad, j_flags;
    uint64_t j_bbytes;
    memcpy(&j_rows, base + 0x00, 4);
    memcpy(&j_cols, base + 0x04, 4);
    memcpy(&j_cpad, base + 0x0C, 4);
    memcpy(&j_flags, base + 0x10, 4);
    memcpy(&j_bbytes, base + 0x20, 8);
    if (!(j_flags & 4096u) || j_rows == 0u || j_cols == 0u || j_cols > 65535u) return -1;
    if (first_row > (int64_t)j_rows || rows > (int64_t)j_rows - first_row || (int64_t)j_cols != cols) return -1;
    if (j_cpad < j_cols || (j_cpad & 63u) != 0u || j_bbytes > (uint64_t)(avail - 0x28)) return -1;

    size_t cur = 0x28u, end = 0x28u + (size_t)j_bbytes;
    const uint16_t *dimp = NULL;
    if (j_flags & 1u) {
        size_t al = ((size_t)j_cpad * 2u + 7u) & ~(size_t)7u;
        if (cur + al > end) return -1;
        dimp = (const uint16_t *)(base + cur);
        cur += al;
    }
    size_t rs_al = ((size_t)j_rows * 2u + 7u) & ~(size_t)7u;
    if (cur + rs_al > end) return -1;
    const uint16_t *rscale = (const uint16_t *)(base + cur);
    cur += rs_al;
    size_t ro_al = (((size_t)j_rows + 1u) * 4u + 7u) & ~(size_t)7u;
    if (cur + ro_al > end) return -1;
    const uint32_t *roff = (const uint32_t *)(base + cur);
    cur += ro_al;
    if (end - cur < 16u) return -1;
    const uint8_t *blob = base + cur;
    size_t blob_avail = end - cur;

    float *x_sc = (float *)malloc((size_t)j_cpad * sizeof(float));
    int8_t *x_i8 = (int8_t *)malloc((size_t)j_cpad);
    if (!x_sc || !x_i8) { free(x_sc); free(x_i8); return -1; }

    uint32_t nblk = j_cpad / 64u;
    int rc = 1;
    for (int64_t m = 0; m < m_tok && rc == 1; m++) {
        const float *xm = xp + (size_t)m * (size_t)cols;
        float *om = outp + (size_t)m * (size_t)rows;
        float mx = 0.0f;
        if (dimp) {
            for (int64_t c = 0; c < cols; c++) {
                uint16_t du; memcpy(&du, dimp + c, 2);
                float v = xm[c] / jy_f16_to_f32(du);
                x_sc[c] = v;
                float a = fabsf(v);
                if (a > mx) mx = a;
            }
        } else {
            for (int64_t c = 0; c < cols; c++) {
                float v = xm[c];
                x_sc[c] = v;
                float a = fabsf(v);
                if (a > mx) mx = a;
            }
        }
        for (uint32_t c = (uint32_t)cols; c < j_cpad; c++) x_sc[c] = 0.0f;
        float xs = (mx > 0.0f) ? (mx / 127.0f) : 1.0f;
        float inv = 1.0f / xs;
        for (int64_t c = 0; c < cols; c++) {
            int q = (int)llroundf(x_sc[c] * inv);
            if (q > 127) q = 127; else if (q < -127) q = -127;
            x_i8[c] = (int8_t)q;
        }
        for (uint32_t c = (uint32_t)cols; c < j_cpad; c++) x_i8[c] = 0;

        for (int64_t ri = 0; ri < rows; ri++) {
            uint32_t r = (uint32_t)(first_row + ri);
            uint16_t rsu; memcpy(&rsu, rscale + r, 2);
            if (rsu == 0u) { om[ri] = 0.0f; continue; }
            uint32_t off0, off1;
            memcpy(&off0, roff + r, 4);
            memcpy(&off1, roff + r + 1u, 4);
            if (off0 > off1 || (size_t)off1 > blob_avail || (size_t)(off1 - off0) < 8u) { rc = -1; break; }
            const uint8_t *rp = blob + off0;
            uint16_t n_ext, n_f16; uint32_t stream_bytes;
            memcpy(&n_ext, rp + 0, 2);
            memcpy(&n_f16, rp + 2, 2);
            memcpy(&stream_bytes, rp + 4, 4);
            if (8u + (size_t)stream_bytes + (size_t)n_ext * 3u + (size_t)n_f16 * 4u > (size_t)(off1 - off0)) {
                rc = -1; break;
            }
            const uint8_t *sp = rp + 8u;
            uint32_t si = 0;
            int32_t acc = 0;
            for (uint32_t b = 0; b < nblk; ) {
                if (si >= stream_bytes) { rc = -1; break; }
                uint8_t op = sp[si++];
                if (op == 0u) { b++; continue; }
                const int8_t *xb = x_i8 + b * 64u;
                if (op <= 240u) {
                    uint32_t np = op >> 4, nm = op & 15u;
                    if (si + np + nm > stream_bytes) { rc = -1; break; }
                    for (uint32_t k = 0; k < np; k++) {
                        uint8_t idx = sp[si++];
                        if (idx >= 64u) { rc = -1; break; }
                        acc += (int32_t)xb[idx];
                    }
                    for (uint32_t k = 0; k < nm && rc == 1; k++) {
                        uint8_t idx = sp[si++];
                        if (idx >= 64u) { rc = -1; break; }
                        acc -= (int32_t)xb[idx];
                    }
                    if (rc != 1) break;
                } else if (op < 255u) {
                    b += (uint32_t)(op - 239u);
                    continue;
                } else {
                    if (si + 16u > stream_bytes) { rc = -1; break; }
                    uint64_t pm, nm;
                    memcpy(&pm, sp + si, 8u); si += 8u;
                    memcpy(&nm, sp + si, 8u); si += 8u;
                    while (pm) { acc += (int32_t)xb[__builtin_ctzll(pm)]; pm &= pm - 1ULL; }
                    while (nm) { acc -= (int32_t)xb[__builtin_ctzll(nm)]; nm &= nm - 1ULL; }
                }
                b++;
            }
            if (rc != 1) break;
            float eacc = 0.0f;
            if (n_ext | n_f16) {
                const uint8_t *ext_col_p = sp + stream_bytes;
                const uint8_t *fesc_col_p = ext_col_p + (size_t)n_ext * 2u;
                const uint8_t *fesc_val_p = fesc_col_p + (size_t)n_f16 * 2u;
                const int8_t *ext_q_p = (const int8_t *)(fesc_val_p + (size_t)n_f16 * 2u);
                for (uint32_t k = 0; k < n_ext; k++) {
                    uint16_t c; memcpy(&c, ext_col_p + (size_t)k * 2u, 2u);
                    if (c >= j_cols) { rc = -1; break; }
                    acc += (int32_t)ext_q_p[k] * (int32_t)x_i8[c];
                }
                for (uint32_t k = 0; k < n_f16 && rc == 1; k++) {
                    uint16_t c, fv;
                    memcpy(&c, fesc_col_p + (size_t)k * 2u, 2u);
                    memcpy(&fv, fesc_val_p + (size_t)k * 2u, 2u);
                    if (c >= j_cols) { rc = -1; break; }
                    eacc += jy_f16_to_f32(fv) * x_sc[c];
                }
                if (rc != 1) break;
            }
            om[ri] = (float)acc * (jy_f16_to_f32(rsu) * xs) + eacc;
        }
    }
    free(x_sc); free(x_i8);
    return rc;
}

static int jy_jtq2_vq2d_gemm_range(const uint8_t *base, int64_t avail, int64_t first_row, int64_t rows,
                                   int64_t cols, int64_t m_tok, const float *xp, float *outp,
                                   int allow_legacy_skip) {
    if (avail >= 0x28) {
        uint32_t fl_chk;
        memcpy(&fl_chk, base + 0x10, 4);
        if (fl_chk & JTQ2_FLAG_V11_ANY) {
            return jy_jtq11_gemm_range(base, avail, first_row, rows, cols, m_tok, xp, outp);
        }
        if (fl_chk & JTQ2_FLAG_V10_ANY) {
            return jy_jtq10_gemm_range(base, avail, first_row, rows, cols, m_tok, xp, outp);
        }
        if (fl_chk & JTQ2_FLAG_V9_ANY) {
            return jy_jtq9_gemm_range(base, avail, first_row, rows, cols, m_tok, xp, outp);
        }
        if (fl_chk & 256u) {
            return jy_jtq2k_gemm_range(base, avail, first_row, rows, cols, m_tok, xp, outp);
        }
        if (fl_chk & (1024u | 2048u)) {
            return jy_jtq48k_gemm_range(base, avail, first_row, rows, cols, m_tok, xp, outp);
        }
        if (fl_chk & 4096u) {
            return jy_jtq3_zidx_gemm_range(base, avail, first_row, rows, cols, m_tok, xp, outp);
        }
    }
    if (avail < 0x48) return -1;
    uint32_t j_rows, j_cols, j_rpad, j_cpad, j_flags, j_nesc;
    uint64_t j_bbytes;
    memcpy(&j_rows, base + 0x00, 4);
    memcpy(&j_cols, base + 0x04, 4);
    memcpy(&j_rpad, base + 0x08, 4);
    memcpy(&j_cpad, base + 0x0C, 4);
    memcpy(&j_flags, base + 0x10, 4);
    memcpy(&j_nesc, base + 0x1C, 4);
    memcpy(&j_bbytes, base + 0x20, 8);
    if (!(j_flags & 8u)) return allow_legacy_skip ? 0 : -1;
    if (first_row < 0 || rows < 0 || first_row > (int64_t)j_rows ||
        rows > (int64_t)j_rows - first_row || (int64_t)j_cols != cols ||
        j_cpad == 0 || (j_cpad & 255u) != 0 || j_cpad < j_cols) return -1;
    if (j_rpad < j_rows || (j_rpad & 3u) != 0) return -1;
    if (j_bbytes > (uint64_t)(avail - 0x48)) return -1;
    int sub16 = (j_flags & 32u) ? 1 : 0;
    int has_esc = (j_flags & 16u) ? 1 : 0;
    uint32_t blk_bytes = sub16 ? 74u : 70u;
    uint32_t nb = j_cpad / 256u;
    size_t row_bytes = (size_t)nb * blk_bytes;
    size_t esc_rel = ((size_t)j_rpad * row_bytes + 7u) & ~(size_t)7u;
    if (esc_rel + 16u > (size_t)j_bbytes) return -1;
    const uint32_t *esc_roff = NULL;
    const uint8_t *esc_ents = NULL;
    if (has_esc) {
        size_t roff_b = (((size_t)j_rpad + 1u) * 4u + 7u) & ~(size_t)7u;
        if (esc_rel + roff_b + (size_t)j_nesc * 4u + 16u > (size_t)j_bbytes) return -1;
        esc_roff = (const uint32_t *)(base + 0x48 + esc_rel);
        esc_ents = base + 0x48 + esc_rel + roff_b;
    }
    const int8_t *cb0 = (const int8_t *)(base + 0x28);
    const int8_t *cb1 = (const int8_t *)(base + 0x38);
    const uint8_t *blks = base + 0x48;

    uint32_t n_grp = j_cpad / 32u;
    int8_t *ae = (int8_t *)calloc((size_t)m_tok * (j_cpad / 2u), 1);
    int8_t *ao = (int8_t *)calloc((size_t)m_tok * (j_cpad / 2u), 1);
    float *xsc = (float *)malloc((size_t)m_tok * n_grp * sizeof(float));
    if (!ae || !ao || !xsc) { free(ae); free(ao); free(xsc); return -1; }
    for (int64_t m = 0; m < m_tok; m++) {
        const float *xm = xp + m * cols;
        int8_t *aem = ae + m * (j_cpad / 2u);
        int8_t *aom = ao + m * (j_cpad / 2u);
        float *xsm = xsc + m * n_grp;
        for (uint32_t g = 0; g < n_grp; g++) {
            uint32_t c0 = g * 32u;
            float amax = 0.0f;
            for (uint32_t i = 0; i < 32u; i++) {
                uint32_t c = c0 + i;
                if (c < j_cols) {
                    float a = fabsf(xm[c]);
                    if (a > amax) amax = a;
                }
            }
            float sc = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;
            float inv = 1.0f / sc;
            xsm[g] = sc;
            for (uint32_t p = 0; p < 16u; p++) {
                uint32_t ce = c0 + p * 2u, co = ce + 1u;
                int qe = 0, qo = 0;
                if (ce < j_cols) { qe = (int)nearbyintf(xm[ce] * inv); if (qe > 127) qe = 127; else if (qe < -127) qe = -127; }
                if (co < j_cols) { qo = (int)nearbyintf(xm[co] * inv); if (qo > 127) qo = 127; else if (qo < -127) qo = -127; }
                aem[g * 16u + p] = (int8_t)qe;
                aom[g * 16u + p] = (int8_t)qo;
            }
        }
    }
    for (int64_t ri = 0; ri < rows; ri++) {
        int64_t r = first_row + ri;
        const uint8_t *rp = blks + (size_t)r * row_bytes;
        uint32_t es = 0, ee = 0;
        if (has_esc) {
            es = esc_roff[r]; ee = esc_roff[r + 1];
            if (ee > j_nesc) ee = j_nesc;
        }
        for (int64_t m = 0; m < m_tok; m++) {
            const int8_t *aem = ae + m * (j_cpad / 2u);
            const int8_t *aom = ao + m * (j_cpad / 2u);
            const float *xsm = xsc + m * n_grp;
            const float *xm = xp + m * cols;
            float total = 0.0f;
            for (uint32_t b = 0; b < nb; b++) {
                const uint8_t *bp = rp + (size_t)b * blk_bytes;
                uint16_t d16; memcpy(&d16, bp + (sub16 ? 72u : 68u), 2);
                float bd = jy_f16_to_f32(d16);
                uint64_t sc64 = 0u;
                if (sub16) memcpy(&sc64, bp + 64u, 8);
                else { uint32_t s32; memcpy(&s32, bp + 64u, 4); sc64 = s32; }
                float sqf = 0.0f;
                for (uint32_t ck = 0; ck < 4u; ck++) {
                    for (uint32_t hi = 0; hi < 2u; hi++) {
                        uint32_t g = b * 8u + ck * 2u + hi;
                        const int8_t *ep = aem + g * 16u;
                        const int8_t *op = aom + g * 16u;
                        if (sub16) {
                            int32_t d0 = 0, d1 = 0;
                            for (uint32_t j = 0; j < 8u; j++) {
                                uint32_t idx = (bp[ck * 16u + j] >> (hi * 4u)) & 0xFu;
                                d0 += (int32_t)cb0[idx] * (int32_t)ep[j] + (int32_t)cb1[idx] * (int32_t)op[j];
                            }
                            for (uint32_t j = 8u; j < 16u; j++) {
                                uint32_t idx = (bp[ck * 16u + j] >> (hi * 4u)) & 0xFu;
                                d1 += (int32_t)cb0[idx] * (int32_t)ep[j] + (int32_t)cb1[idx] * (int32_t)op[j];
                            }
                            int32_t s0 = (int32_t)((sc64 >> ((ck * 4u + hi * 2u) * 4u)) & 0xFu);
                            int32_t s1 = (int32_t)((sc64 >> ((ck * 4u + hi * 2u + 1u) * 4u)) & 0xFu);
                            sqf += (float)(d0 * s0 + d1 * s1) * xsm[g];
                        } else {
                            int32_t dot = 0;
                            for (uint32_t j = 0; j < 16u; j++) {
                                uint32_t idx = (bp[ck * 16u + j] >> (hi * 4u)) & 0xFu;
                                dot += (int32_t)cb0[idx] * (int32_t)ep[j] + (int32_t)cb1[idx] * (int32_t)op[j];
                            }
                            int32_t sc = (int32_t)((sc64 >> ((ck * 2u + hi) * 4u)) & 0xFu);
                            sqf += (float)(dot * sc) * xsm[g];
                        }
                    }
                }
                total += bd * sqf;
            }
            if (has_esc) {
                for (uint32_t ei = es; ei < ee; ei++) {
                    uint16_t col_i, d16;
                    memcpy(&col_i, esc_ents + (size_t)ei * 4u, 2);
                    memcpy(&d16,   esc_ents + (size_t)ei * 4u + 2u, 2);
                    if (col_i < j_cols) total += jy_f16_to_f32(d16) * xm[col_i];
                }
            }
            outp[m * rows + ri] = total;
        }
    }
    free(ae); free(ao); free(xsc);
    return 1;
}

static int jy_jtq2_vq2d_gemm(const uint8_t *base, int64_t avail, int64_t rows, int64_t cols,
                             int64_t m_tok, const float *xp, float *outp, int allow_legacy_skip) {
    return jy_jtq2_vq2d_gemm_range(base, avail, 0, rows, cols, m_tok, xp, outp, allow_legacy_skip);
}

static int jy_ttype_info(int ttype, int *blk_n, int *blk_b) {
    switch (ttype) {
        case 1:  *blk_n = 16;  *blk_b = 32;  return 1; /* F16 (16 elems chunked) */
        case 2:  *blk_n = 32;  *blk_b = 18;  return 1; /* Q4_0 */
        case 3:  *blk_n = 32;  *blk_b = 20;  return 1; /* Q4_1 */
        case 6:  *blk_n = 32;  *blk_b = 22;  return 1; /* Q5_0 */
        case 7:  *blk_n = 32;  *blk_b = 24;  return 1; /* Q5_1 */
        case 8:  *blk_n = 32;  *blk_b = 34;  return 1; /* Q8_0 */
        case 11: *blk_n = 256; *blk_b = 110; return 1; /* Q3_K */
        case 12: *blk_n = 256; *blk_b = 144; return 1; /* Q4_K */
        case 13: *blk_n = 256; *blk_b = 176; return 1; /* Q5_K */
        case 14: *blk_n = 256; *blk_b = 210; return 1; /* Q6_K */
        case 18: *blk_n = 256; *blk_b = 98;  return 1; /* IQ3_XXS */
        case 20: *blk_n = 32;  *blk_b = 18;  return 1; /* IQ4_NL */
        case 23: *blk_n = 256; *blk_b = 136; return 1; /* IQ4_XS */
        default: return 0;
    }
}

static void jy_dequant_blk_f32(int ttype, const uint8_t *bp, float *wb) {
    static const int8_t kv_iq4nl[16] = {
        -127, -104, -83, -65, -49, -35, -22, -10,
           1,   13,  25,  38,  53,  69,  89, 113
    };
    if (ttype == 1) { /* F16 x16 */
        for (int j = 0; j < 16; j++) {
            wb[j] = jy_f16_to_f32((uint16_t)bp[j * 2] | ((uint16_t)bp[j * 2 + 1] << 8));
        }
    } else if (ttype == 2) { /* Q4_0 */
        float d = jy_f16_to_f32((uint16_t)bp[0] | ((uint16_t)bp[1] << 8));
        for (int j = 0; j < 16; j++) {
            uint8_t bv = bp[2 + j];
            wb[j]      = d * (float)((int)(bv & 15U) - 8);
            wb[j + 16] = d * (float)((int)(bv >> 4) - 8);
        }
    } else if (ttype == 3) { /* Q4_1 */
        float d = jy_f16_to_f32((uint16_t)bp[0] | ((uint16_t)bp[1] << 8));
        float m = jy_f16_to_f32((uint16_t)bp[2] | ((uint16_t)bp[3] << 8));
        for (int j = 0; j < 16; j++) {
            uint8_t bv = bp[4 + j];
            wb[j]      = d * (float)(bv & 15U) + m;
            wb[j + 16] = d * (float)(bv >> 4) + m;
        }
    } else if (ttype == 6) { /* Q5_0 */
        float d = jy_f16_to_f32((uint16_t)bp[0] | ((uint16_t)bp[1] << 8));
        uint32_t qh = 0;
        memcpy(&qh, bp + 2, 4);
        for (int j = 0; j < 16; j++) {
            uint8_t bv = bp[6 + j];
            int q0 = (int)((bv & 15U) | (((qh >> j) & 1U) << 4)) - 16;
            int q1 = (int)((bv >> 4)  | (((qh >> (j + 16)) & 1U) << 4)) - 16;
            wb[j]      = d * (float)q0;
            wb[j + 16] = d * (float)q1;
        }
    } else if (ttype == 7) { /* Q5_1 */
        float d = jy_f16_to_f32((uint16_t)bp[0] | ((uint16_t)bp[1] << 8));
        float m = jy_f16_to_f32((uint16_t)bp[2] | ((uint16_t)bp[3] << 8));
        uint32_t qh = 0;
        memcpy(&qh, bp + 4, 4);
        for (int j = 0; j < 16; j++) {
            uint8_t bv = bp[8 + j];
            int q0 = (int)((bv & 15U) | (((qh >> j) & 1U) << 4));
            int q1 = (int)((bv >> 4)  | (((qh >> (j + 16)) & 1U) << 4));
            wb[j]      = d * (float)q0 + m;
            wb[j + 16] = d * (float)q1 + m;
        }
    } else if (ttype == 8) { /* Q8_0 */
        float d = jy_f16_to_f32((uint16_t)bp[0] | ((uint16_t)bp[1] << 8));
        for (int j = 0; j < 32; j++) wb[j] = d * (float)((int8_t)bp[2 + j]);
    } else if (ttype == 20) { /* IQ4_NL */
        float d = jy_f16_to_f32((uint16_t)bp[0] | ((uint16_t)bp[1] << 8));
        for (int j = 0; j < 16; j++) {
            uint8_t bv = bp[2 + j];
            wb[j]      = d * (float)kv_iq4nl[bv & 15U];
            wb[j + 16] = d * (float)kv_iq4nl[bv >> 4];
        }
    } else if (ttype == 11) { /* Q3_K */
        const uint8_t *hm = bp;
        const uint8_t *qs = bp + 32;
        uint32_t a0 = 0, a1 = 0, a2 = 0;
        memcpy(&a0, bp + 96, 4); memcpy(&a1, bp + 100, 4); memcpy(&a2, bp + 104, 4);
        const uint32_t km1 = 0x03030303U, km2 = 0x0F0F0F0FU;
        uint32_t aux[4] = {
            (a0 & km2) | (((a2 >> 0) & km1) << 4),
            (a1 & km2) | (((a2 >> 2) & km1) << 4),
            ((a0 >> 4) & km2) | (((a2 >> 4) & km1) << 4),
            ((a1 >> 4) & km2) | (((a2 >> 6) & km1) << 4),
        };
        int sc_i[16];
        for (int k = 0; k < 16; k++) sc_i[k] = (int)((aux[k >> 2] >> ((k & 3) * 8)) & 0xFFU) - 32;
        float d = jy_f16_to_f32((uint16_t)bp[108] | ((uint16_t)bp[109] << 8));
        int is = 0, wo = 0;
        uint8_t m = 1;
        for (int n = 0; n < 2; n++) {
            const uint8_t *qp = qs + n * 32;
            for (int shift = 0; shift < 8; shift += 2) {
                float dl = d * (float)sc_i[is++];
                for (int l = 0; l < 16; l++) wb[wo + l] = dl * (float)((int)((qp[l] >> shift) & 3U) - ((hm[l] & m) ? 0 : 4));
                dl = d * (float)sc_i[is++];
                for (int l = 0; l < 16; l++) wb[wo + 16 + l] = dl * (float)((int)((qp[16 + l] >> shift) & 3U) - ((hm[16 + l] & m) ? 0 : 4));
                m = (uint8_t)(m << 1);
                wo += 32;
            }
        }
    } else if (ttype == 12) { /* Q4_K */
        float d = jy_f16_to_f32((uint16_t)bp[0] | ((uint16_t)bp[1] << 8));
        float dmin = jy_f16_to_f32((uint16_t)bp[2] | ((uint16_t)bp[3] << 8));
        const uint8_t *sc = bp + 4, *qs = bp + 16;
        int isb = 0;
        for (int ch = 0; ch < 4; ch++) {
            uint8_t s1, m1, s2, m2;
            if (isb < 4) { s1 = sc[isb] & 63; m1 = sc[isb + 4] & 63; }
            else { s1 = (uint8_t)((sc[isb + 4] & 0xF) | ((sc[isb - 4] >> 6) << 4)); m1 = (uint8_t)((sc[isb + 4] >> 4) | ((sc[isb] >> 6) << 4)); }
            if (isb + 1 < 4) { s2 = sc[isb + 1] & 63; m2 = sc[isb + 5] & 63; }
            else { s2 = (uint8_t)((sc[isb + 5] & 0xF) | ((sc[isb - 3] >> 6) << 4)); m2 = (uint8_t)((sc[isb + 5] >> 4) | ((sc[isb + 1] >> 6) << 4)); }
            float ds1 = d * (float)s1, dm1 = dmin * (float)m1, ds2 = d * (float)s2, dm2 = dmin * (float)m2;
            const uint8_t *qp = qs + ch * 32;
            float *wo = wb + ch * 64;
            for (int l = 0; l < 32; l++) {
                uint8_t bv = qp[l];
                wo[l]      = ds1 * (float)(bv & 15) - dm1;
                wo[32 + l] = ds2 * (float)(bv >> 4) - dm2;
            }
            isb += 2;
        }
    } else if (ttype == 13) { /* Q5_K */
        float d = jy_f16_to_f32((uint16_t)bp[0] | ((uint16_t)bp[1] << 8));
        float dmin = jy_f16_to_f32((uint16_t)bp[2] | ((uint16_t)bp[3] << 8));
        const uint8_t *scales = bp + 4, *qh = bp + 16, *ql = bp + 48;
        uint8_t u1 = 1, u2 = 2;
        int isb = 0;
        for (int j = 0; j < 256; j += 64) {
            uint8_t s1, m1, s2, m2;
            if (isb < 4) { s1 = scales[isb] & 63; m1 = scales[isb + 4] & 63; s2 = scales[isb + 1] & 63; m2 = scales[isb + 5] & 63; }
            else {
                s1 = (uint8_t)((scales[isb + 4] & 0xF) | ((scales[isb - 4] >> 6) << 4));
                m1 = (uint8_t)((scales[isb + 4] >> 4) | ((scales[isb] >> 6) << 4));
                s2 = (uint8_t)((scales[isb + 5] & 0xF) | ((scales[isb - 3] >> 6) << 4));
                m2 = (uint8_t)((scales[isb + 5] >> 4) | ((scales[isb + 1] >> 6) << 4));
            }
            float d1 = d * (float)s1, mn1 = dmin * (float)m1, d2 = d * (float)s2, mn2 = dmin * (float)m2;
            for (int l = 0; l < 32; l++) {
                int q0 = (int)(ql[l] & 0x0F) + ((qh[l] & u1) ? 16 : 0);
                int q1 = (int)(ql[l] >> 4)   + ((qh[l] & u2) ? 16 : 0);
                wb[j + l]      = d1 * (float)q0 - mn1;
                wb[j + l + 32] = d2 * (float)q1 - mn2;
            }
            ql += 32; isb += 2; u1 = (uint8_t)(u1 << 2); u2 = (uint8_t)(u2 << 2);
        }
    } else if (ttype == 14) { /* Q6_K */
        float d = jy_f16_to_f32((uint16_t)bp[208] | ((uint16_t)bp[209] << 8));
        for (int half_i = 0; half_i < 2; half_i++) {
            const uint8_t *ql = bp + half_i * 64, *qh = bp + 128 + half_i * 32;
            const int8_t *sc = (const int8_t *)(bp + 192 + half_i * 8);
            float *wo = wb + half_i * 128;
            for (int l = 0; l < 32; l++) {
                int is_b = l >> 4;
                uint8_t ql0 = ql[l], ql1 = ql[l + 32], qhv = qh[l];
                int q1 = (int)((ql0 & 15U) | (((qhv >> 0) & 3U) << 4)) - 32;
                int q2 = (int)((ql1 & 15U) | (((qhv >> 2) & 3U) << 4)) - 32;
                int q3 = (int)((ql0 >> 4)  | (((qhv >> 4) & 3U) << 4)) - 32;
                int q4 = (int)((ql1 >> 4)  | (((qhv >> 6) & 3U) << 4)) - 32;
                wo[l]      = d * (float)(sc[is_b + 0] * q1);
                wo[l + 32] = d * (float)(sc[is_b + 2] * q2);
                wo[l + 64] = d * (float)(sc[is_b + 4] * q3);
                wo[l + 96] = d * (float)(sc[is_b + 6] * q4);
            }
        }
    } else if (ttype == 18) { /* IQ3_XXS */
        float d = jy_f16_to_f32((uint16_t)bp[0] | ((uint16_t)bp[1] << 8));
        const uint8_t *qs = bp + 2, *scs = qs + 64;
        for (int ib32 = 0; ib32 < 8; ib32++) {
            uint32_t aux32 = 0;
            memcpy(&aux32, scs + 4 * ib32, 4);
            float db = d * (0.5f + (float)(aux32 >> 28)) * 0.5f;
            float *wo = wb + ib32 * 32;
            for (int l = 0; l < 4; l++) {
                uint8_t signs = jy_ksigns_iq2xs[(aux32 >> (7 * l)) & 127U];
                uint32_t g1 = jy_iq3xxs_grid[qs[ib32 * 8 + 2 * l + 0]];
                uint32_t g2 = jy_iq3xxs_grid[qs[ib32 * 8 + 2 * l + 1]];
                for (int j = 0; j < 4; j++) {
                    float w0 = (float)((g1 >> (8 * j)) & 0xFFU);
                    float w1 = (float)((g2 >> (8 * j)) & 0xFFU);
                    if (signs & (1U << j)) w0 = -w0;
                    if (signs & (1U << (j + 4))) w1 = -w1;
                    wo[l * 8 + j]     = db * w0;
                    wo[l * 8 + j + 4] = db * w1;
                }
            }
        }
    } else if (ttype == 23) { /* IQ4_XS */
        float d = jy_f16_to_f32((uint16_t)bp[0] | ((uint16_t)bp[1] << 8));
        uint16_t sc_h = (uint16_t)bp[2] | ((uint16_t)bp[3] << 8);
        const uint8_t *sc_l = bp + 4, *qs = bp + 8;
        for (int ib = 0; ib < 8; ib++) {
            int ls = (int)((sc_l[ib >> 1] >> (4 * (ib & 1))) & 15U) | (int)(((sc_h >> (2 * ib)) & 3U) << 4);
            float dl = d * (float)(ls - 32);
            const uint8_t *qp = qs + ib * 16;
            float *wo = wb + ib * 32;
            for (int j = 0; j < 16; j++) {
                uint8_t bv = qp[j];
                wo[j]      = dl * (float)kv_iq4nl[bv & 15U];
                wo[j + 16] = dl * (float)kv_iq4nl[bv >> 4];
            }
        }
    }
}

static void jy_gqa_attn_core(
    float *att, const float *q,
    const uint8_t *kp, int64_t k_sz,
    const uint8_t *vp, int64_t v_sz,
    const float *ksc, int64_t ksc_n,
    const float *vsc, int64_t vsc_n,
    float *sc, int64_t sc_n,
    const int64_t *st, int64_t layer, int64_t pos
) {
    int64_t d = st[9], nh = st[11], nkv = st[12], ms = st[20];
    int64_t kv_mode = st[30], kv_win = st[31], ngrp = st[53];
    if (d <= 0 || nh <= 0 || nkv <= 0 || (nh % nkv) != 0 || (d % nh) != 0 || ms <= 0 || layer < 0 || pos < 0) {
        die(2, "gqa_attn: invalid dimensions");
    }
    int64_t hd = d / nh;
    int64_t kv_dim = nkv * hd;
    if (ngrp < 1) ngrp = (kv_dim + 31) / 32;
    int64_t t_start = 0;
    if (kv_win == 1 && pos >= ms) t_start = pos - ms + 1;
    int64_t span = pos - t_start + 1;
    if (span > sc_n) die(2, "gqa_attn: scores buffer too small");
    int64_t max_slot = layer * ms + (ms - 1);
    int64_t bps = (kv_mode == 2) ? ((kv_dim + 1) / 2) : ((kv_mode == 1) ? kv_dim : (kv_dim * 2));
    if (max_slot < 0 || (max_slot + 1) > k_sz / bps || (max_slot + 1) > v_sz / bps) {
        die(2, "gqa_attn: kv buffer out of bounds");
    }
    if (kv_mode > 0) {
        if ((max_slot + 1) > ksc_n / ngrp || (max_slot + 1) > vsc_n / ngrp) {
            die(2, "gqa_attn: scale buffer out of bounds");
        }
    }
    int64_t grp = nh / nkv;
    float inv_sq = 1.0f / sqrtf((float)hd);
    for (int64_t h = 0; h < nh; h++) {
        int64_t kh = h / grp;
        const float *qh = q + h * hd;
        int64_t kvh_off = kh * hd;
        float mx = -1e30f;
        for (int64_t t = t_start; t <= pos; t++) {
            int64_t tp = (kv_win == 1) ? (t % ms) : t;
            int64_t sidx = layer * ms + tp;
            float dotv = 0.0f;
            if (kv_mode == 2) {
                const uint8_t *krow = kp + sidx * bps;
                const float *ksr = ksc + sidx * ngrp;
                for (int64_t j = 0; j < hd; j++) {
                    int64_t elem = kvh_off + j;
                    uint8_t bv = krow[elem >> 1];
                    int qv = ((elem & 1) ? ((bv >> 4) & 15) : (bv & 15)) - 8;
                    dotv += qh[j] * ((float)qv * ksr[elem >> 5]);
                }
            } else if (kv_mode == 1) {
                const uint8_t *krow = kp + sidx * kv_dim;
                const float *ksr = ksc + sidx * ngrp;
                for (int64_t j = 0; j < hd; j++) {
                    int64_t elem = kvh_off + j;
                    dotv += qh[j] * ((float)((int8_t)krow[elem]) * ksr[elem >> 5]);
                }
            } else {
                const uint8_t *krow = kp + (sidx * kv_dim + kvh_off) * 2;
                for (int64_t j = 0; j < hd; j++) {
                    uint16_t hv = (uint16_t)krow[j * 2] | ((uint16_t)krow[j * 2 + 1] << 8);
                    dotv += qh[j] * jy_f16_to_f32(hv);
                }
            }
            float s = dotv * inv_sq;
            sc[t - t_start] = s;
            if (s > mx) mx = s;
        }
        float sum_e = 0.0f;
        for (int64_t t = 0; t < span; t++) {
            float ev = expf(sc[t] - mx);
            sc[t] = ev;
            sum_e += ev;
        }
        float inv_se = (sum_e > 0.0f) ? (1.0f / sum_e) : 0.0f;
        float *ah = att + h * hd;
        for (int64_t j = 0; j < hd; j++) ah[j] = 0.0f;
        for (int64_t t = t_start; t <= pos; t++) {
            float w = sc[t - t_start] * inv_se;
            int64_t tp = (kv_win == 1) ? (t % ms) : t;
            int64_t sidx = layer * ms + tp;
            if (kv_mode == 2) {
                const uint8_t *vrow = vp + sidx * bps;
                const float *vsr = vsc + sidx * ngrp;
                for (int64_t j = 0; j < hd; j++) {
                    int64_t elem = kvh_off + j;
                    uint8_t bv = vrow[elem >> 1];
                    int qv = ((elem & 1) ? ((bv >> 4) & 15) : (bv & 15)) - 8;
                    ah[j] += w * ((float)qv * vsr[elem >> 5]);
                }
            } else if (kv_mode == 1) {
                const uint8_t *vrow = vp + sidx * kv_dim;
                const float *vsr = vsc + sidx * ngrp;
                for (int64_t j = 0; j < hd; j++) {
                    int64_t elem = kvh_off + j;
                    ah[j] += w * ((float)((int8_t)vrow[elem]) * vsr[elem >> 5]);
                }
            } else {
                const uint8_t *vrow = vp + (sidx * kv_dim + kvh_off) * 2;
                for (int64_t j = 0; j < hd; j++) {
                    uint16_t hv = (uint16_t)vrow[j * 2] | ((uint16_t)vrow[j * 2 + 1] << 8);
                    ah[j] += w * jy_f16_to_f32(hv);
                }
            }
        }
    }
}

static int64_t jy_pin_big_cores(int64_t n_threads) {
#if defined(__linux__)
    if (n_threads <= 0) return 0;
    long freqs[16] = {0};
    long fmax = 0;
    int n_total = 0;
    for (int i = 0; i < 16; i++) {
        char path[80];
        snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/cpufreq/cpuinfo_max_freq", i);
        FILE *f = fopen(path, "r");
        if (!f) continue;
        long fv = 0;
        if (fscanf(f, "%ld", &fv) == 1 && fv > 0) {
            freqs[i] = fv;
            if (fv > fmax) fmax = fv;
            n_total++;
        }
        fclose(f);
    }
    if (n_total < 2 || fmax <= 0) return 0;
    unsigned long mask[2] = {0, 0};
    int n_big = 0;
    for (int i = 0; i < 16; i++) {
        if (freqs[i] > 0 && freqs[i] * 100L >= fmax * 85L) {
            mask[0] |= (1UL << i);
            n_big++;
        }
    }
    if (n_big >= n_threads && n_big < n_total) {
        if (syscall(SYS_sched_setaffinity, 0, sizeof(mask), mask) == 0) return (int64_t)n_big;
    }
    return 0;
#else
    (void)n_threads;
    return 0;
#endif
}

/* Phase 4 (P2.4): persistent 1-slot async L+1 prefetch worker (madvise MADV_WILLNEED) */
typedef struct {
    pthread_mutex_t mu;
    pthread_cond_t cv_req;
    pthread_cond_t cv_done;
    pthread_t th;
    int started;
    int stop;
    int in_flight;
    uint64_t req_seq;
    uint64_t done_seq;
    uintptr_t addr;
    size_t len;
    int op;         /* 0 = madvise(MADV_WILLNEED), 1 = pread64(fd, addr, len, off) */
    int fd;
    int64_t off;
    int64_t last_ret;
} JyPrefetchState;

static JyPrefetchState g_pf = {
    .mu = PTHREAD_MUTEX_INITIALIZER,
    .cv_req = PTHREAD_COND_INITIALIZER,
    .cv_done = PTHREAD_COND_INITIALIZER,
    .fd = -1,
};

static void *jy_pf_worker(void *arg) {
    (void)arg;
    for (;;) {
        pthread_mutex_lock(&g_pf.mu);
        while (!g_pf.stop && g_pf.done_seq == g_pf.req_seq) {
            pthread_cond_wait(&g_pf.cv_req, &g_pf.mu);
        }
        if (g_pf.stop) {
            pthread_mutex_unlock(&g_pf.mu);
            return NULL;
        }
        uint64_t cur = g_pf.req_seq;
        uintptr_t s = g_pf.addr;
        size_t len = g_pf.len;
        int op = g_pf.op;
        int fd = g_pf.fd;
        int64_t off = g_pf.off;
        g_pf.in_flight = 1;
        pthread_mutex_unlock(&g_pf.mu);
        int64_t ret = 0;
        if (op == 1) {
            if (fd >= 0 && s != 0 && len > 0 && off >= 0) {
                size_t got = 0;
                uint8_t *dst = (uint8_t *)s;
                while (got < len) {
                    ssize_t r = pread(fd, dst + got, len - got, (off_t)(off + (int64_t)got));
                    if (r < 0) {
                        if (errno == EINTR) continue;
                        ret = -1;
                        break;
                    }
                    if (r == 0) break;
                    got += (size_t)r;
                }
                if (ret == 0) ret = (int64_t)got;
            } else {
                ret = -1;
            }
        } else {
#ifdef MADV_WILLNEED
            if (s != 0 && len > 0) (void)madvise((void *)s, len, MADV_WILLNEED);
#else
            (void)s; (void)len;
#endif
            ret = 0;
        }
        pthread_mutex_lock(&g_pf.mu);
        g_pf.in_flight = 0;
        g_pf.last_ret = ret;
        if (cur > g_pf.done_seq) g_pf.done_seq = cur;
        pthread_cond_broadcast(&g_pf.cv_done);
        pthread_mutex_unlock(&g_pf.mu);
    }
}

static int64_t jy_pf_sync(void) {
    int64_t ret = 0;
    pthread_mutex_lock(&g_pf.mu);
    if (g_pf.started == 1) {
        while (g_pf.in_flight || g_pf.done_seq != g_pf.req_seq) {
            pthread_cond_wait(&g_pf.cv_done, &g_pf.mu);
        }
    }
    ret = g_pf.last_ret;
    pthread_mutex_unlock(&g_pf.mu);
    return ret;
}

static void jy_pf_shutdown(void) {
    pthread_t th;
    int do_join = 0;
    pthread_mutex_lock(&g_pf.mu);
    if (g_pf.started == 1) {
        g_pf.stop = 1;
        th = g_pf.th;
        do_join = 1;
        pthread_cond_broadcast(&g_pf.cv_req);
    }
    pthread_mutex_unlock(&g_pf.mu);
    if (do_join) (void)pthread_join(th, NULL);
}

static int64_t jy_pf_submit_op(uintptr_t s, size_t len, int op, int fd, int64_t off) {
    if (s == 0 || len == 0) return -1;
    pthread_mutex_lock(&g_pf.mu);
    if (g_pf.started == 0) {
        if (pthread_create(&g_pf.th, NULL, jy_pf_worker, NULL) == 0) {
            g_pf.started = 1;
            (void)atexit(jy_pf_shutdown);
        } else {
            g_pf.started = -1;
        }
    }
    if (g_pf.started != 1 || g_pf.stop) {
        pthread_mutex_unlock(&g_pf.mu);
        if (op == 1) {
            if (fd < 0 || off < 0) return -1;
            size_t got = 0;
            uint8_t *dst = (uint8_t *)s;
            while (got < len) {
                ssize_t r = pread(fd, dst + got, len - got, (off_t)(off + (int64_t)got));
                if (r < 0) {
                    if (errno == EINTR) continue;
                    g_pf.last_ret = -1;
                    return -1;
                }
                if (r == 0) break;
                got += (size_t)r;
            }
            g_pf.last_ret = (int64_t)got;
            return 0;
        }
#ifdef MADV_WILLNEED
        return (int64_t)madvise((void *)s, len, MADV_WILLNEED);
#else
        return 0;
#endif
    }
    while (g_pf.in_flight || g_pf.done_seq != g_pf.req_seq) {
        pthread_cond_wait(&g_pf.cv_done, &g_pf.mu);
    }
    g_pf.op = op;
    g_pf.addr = s;
    g_pf.len = len;
    g_pf.fd = fd;
    g_pf.off = off;
    g_pf.req_seq++;
    pthread_cond_signal(&g_pf.cv_req);
    pthread_mutex_unlock(&g_pf.mu);
    return 0;
}

static int64_t jy_pf_submit(uintptr_t s, size_t len) {
    return jy_pf_submit_op(s, len, 0, -1, 0);
}

static inline uint8_t jy_q8_round_u8(float fv) {
    int q = (int)fv;
    if (fv - (float)q >= 0.5f) q++;
    if ((float)q - fv >= 0.5f) q--;
    if (q > 127) q = 127;
    if (q < -127) q = -127;
    return (uint8_t)(q & 0xFF);
}

static float jy_f32_round(double x) {
    return (float)x;
}

static int32_t jy_sat_i32(float t) {
    if (isnan(t)) return 0;
    if (t >= 2147483648.0f) return 2147483647;
    if (t <= -2147483648.0f) return (int32_t)-2147483648LL;
    return (int32_t)nearbyintf(t);
}

static int jy_is_hex64(const char *s) {
    if (!s || strlen(s) != 64) return 0;
    for (int i = 0; i < 64; i++) {
        char c = s[i];
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return 0;
    }
    return 1;
}

static int64_t jy_monotonic_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (int64_t)ts.tv_sec * 1000000000LL + (int64_t)ts.tv_nsec;
}

static const char *tr_alias(const char *id) { return id; }

static bool is_builtin_name(const char *id) {
    static const char *const names[] = {
        "sum", "dot", "len", "int", "float",
        "matmul", "quant", "bytes", "size16", "random", "error"
    };
    for (size_t i = 0; i < sizeof(names) / sizeof(names[0]); i++) {
        if (strcmp(id, names[i]) == 0) return true;
    }
    return false;
}

typedef struct {
    const char *name;
    int n_str, n_id, n_ex;
} TrSpec;

static const TrSpec TR_STMTS[] = {
    {"read_bin",      1, 1, 2},
    {"read_bin_sha",  2, 1, 2},
    {"write_bin",     1, 1, 1},
    {"quality",       1, 0, 0},
    {"embed8",        0, 2, 5},
    {"rmsnorm",       0, 3, 4},
    {"rmsnorm_e",     0, 3, 5},
    {"quant8",        0, 3, 3},
    {"lin8",          0, 4, 7},
    {"rope",          0, 3, 4},
    {"kv_write",      0, 4, 4},
    {"gqa",           0, 5, 6},
    {"silu_mul",      0, 2, 1},
    {"softmax",       0, 2, 1},
    {"add_f",         0, 2, 1},
    {"topk_f",        0, 3, 2},
    {"u8_write",      0, 1, 2},
    {"u32_write",     0, 1, 2},
    {"u64_write",     0, 1, 2},
    {"buf_copy",      0, 2, 3},
    {"buf_fill",      0, 1, 3},
    {"chmod_exec",    0, 1, 1},
    {NULL, 0, 0, 0}
};

static const TrSpec *find_tr_stmt(const char *name) {
    for (int i = 0; TR_STMTS[i].name; i++) {
        if (strcmp(TR_STMTS[i].name, name) == 0) return &TR_STMTS[i];
    }
    return NULL;
}

static const TrSpec TR_EXPRS[] = {
    {"argmax_f",   0, 1, 1},
    {"clock_ns",   0, 0, 0},
    {"u8_read",    0, 1, 1},
    {"u32_read",   0, 1, 1},
    {"u64_read",   0, 1, 1},
    {"argc",       0, 0, 0},
    {"argv",       0, 1, 1},
    {"read_file",  0, 2, 2},
    {"write_file", 0, 2, 2},
    {"execve",     0, 2, 2},
    {"spawn",      0, 2, 2},
    {"buf_eq",       0, 2, 3},
    {"f64_bits",     0, 0, 1},
    {"bits_f64",     0, 0, 1},
    {"file_open",    0, 1, 1},
    {"file_open_wr", 0, 1, 1},
    {"file_read_at", 0, 1, 3},
    {"file_write_at", 0, 1, 3},
    {"file_size",    0, 0, 1},
    {"file_close",   0, 0, 1},
    {"stdin_line",   0, 1, 1},
    {"dot_i8",       0, 2, 3},
    {"dot_i8_mt",    0, 2, 4},
    {"dot_i8_mt_rep", 0, 2, 5},
    {"nproc",        0, 0, 0},
    {"arena_alloc",    0, 0, 1},
    {"arena_mark",     0, 0, 0},
    {"arena_reset",    0, 0, 1},
    {"arena_cap",      0, 0, 0},
    {"arena_u8_read",  0, 0, 1},
    {"arena_u8_write", 0, 0, 2},
    {"arena_i64_read", 0, 0, 1},
    {"arena_i64_write",0, 0, 2},
    {"file_mmap_open",   0, 2, 1},
    {"file_mmap_close",  0, 1, 0},
    {"mmap_u8_read",     0, 1, 1},
    {"mmap_copy",        0, 2, 3},
    {"q8_0_matvec_mmap", 0, 4, 4},
    {"q4_k_matvec_mmap", 0, 3, 4},
    {"f16_matvec_mmap",  0, 3, 4},
    {"q5_0_matvec_mmap", 0, 3, 4},
    {"q6_k_matvec_mmap", 0, 3, 4},
    {"q4_0_matvec_mmap", 0, 3, 4},
    {"q3_k_matvec_mmap", 0, 3, 4},
    {"iq4_xs_matvec_mmap", 0, 3, 4},
    {"iq4_nl_matvec_mmap", 0, 3, 4},
    {"q4_1_matvec_mmap", 0, 3, 4},
    {"q5_1_matvec_mmap", 0, 3, 4},
    {"q5_k_matvec_mmap", 0, 3, 4},
    {"iq3_xxs_matvec_mmap", 0, 3, 4},
    {"jtq2_matvec_mmap", 0, 3, 4},
    {"jtq2_matvec_range_mmap", 0, 3, 5},
    {"mm_alloc_rw",      0, 1, 1},
    {"mm_free",          0, 1, 0},
    {"mm_u8_read",       0, 1, 1},
    {"mm_u8_write",      0, 1, 2},
    {"mm_f32_read",      0, 1, 1},
    {"mm_f32_write",     0, 1, 2},
    {"file_madvise",     0, 1, 3},
    {"file_prefetch",    0, 1, 2},
    {"file_prefetch_sync", 0, 0, 0},
    {"file_pread_async", 0, 2, 2},
    {"file_pread_wait",  0, 0, 0},
    {"cpu_caps",         0, 0, 0},
    {"set_cpu_mode",     0, 0, 1},
    {"gemm_mmap",        0, 3, 5},
    {"qkv_mmap",         0, 8, 0},
    {"rmsnorm_q8",       0, 5, 5},
    {"swiglu_q8",        0, 4, 2},
    {"gqa_attn_kv",      0, 8, 2},
    {"gqa_attn_mm",      0, 8, 2},
    {"pin_big_cores",    0, 0, 1},
    {NULL, 0, 0, 0}
};

static const TrSpec *find_tr_expr(const char *name) {
    for (int i = 0; TR_EXPRS[i].name; i++) {
        if (strcmp(TR_EXPRS[i].name, name) == 0) return &TR_EXPRS[i];
    }
    return NULL;
}

/* ---------------- Tokens & Lexer ---------------- */
typedef enum { TOK_END = 0, TOK_NUM, TOK_ID, TOK_STR, TOK_SYM } TokKind;

typedef struct {
    TokKind kind;
    bool is_flt;
    int64_t ival;
    double fval;
    char *text;
} Token;

typedef struct {
    Token *items;
    size_t len, cap;
} TokList;

static void toklist_free(TokList *tl) {
    for (size_t i = 0; i < tl->len; i++) free(tl->items[i].text);
    free(tl->items);
    tl->items = NULL;
    tl->len = tl->cap = 0;
}

static void toklist_push(TokList *tl, Token t) {
    if (tl->len == tl->cap) {
        tl->cap = tl->cap ? tl->cap * 2 : 16;
        tl->items = xrealloc(tl->items, tl->cap * sizeof(Token));
    }
    tl->items[tl->len++] = t;
}

static void lex_line(const char *line, TokList *out) {
    size_t raw_len = strlen(line);
    char *buf = xmalloc(raw_len + 1);
    bool in_str = false, in_chr = false, esc = false;
    size_t cut = raw_len;
    for (size_t i = 0; i < raw_len; i++) {
        char ch = line[i];
        if (in_str) {
            if (esc) esc = false;
            else if (ch == '\\') esc = true;
            else if (ch == '"') in_str = false;
        } else if (in_chr) {
            if (esc) esc = false;
            else if (ch == '\\') esc = true;
            else if (ch == '\'') in_chr = false;
        } else {
            if (ch == '"') in_str = true;
            else if (ch == '\'') in_chr = true;
            else if (ch == '#') { cut = i; break; }
        }
    }
    memcpy(buf, line, cut);
    buf[cut] = '\0';
    char *p = buf;
    while (*p && isspace((unsigned char)*p)) p++;
    size_t plen = strlen(p);
    while (plen > 0 && isspace((unsigned char)p[plen - 1])) p[--plen] = '\0';

    while (*p) {
        while (*p && isspace((unsigned char)*p)) p++;
        if (!*p) break;
        if (p[0] == '0' && (p[1] == 'x' || p[1] == 'X')) {
            p += 2;
            char *start = p;
            while (isxdigit((unsigned char)*p)) p++;
            size_t n = (size_t)(p - start);
            char *num = xmalloc(n + 1);
            memcpy(num, start, n);
            num[n] = '\0';
            Token t = {0};
            t.kind = TOK_NUM;
            t.is_flt = false;
            t.ival = (int64_t)strtoull(num, NULL, 16);
            free(num);
            toklist_push(out, t);
        } else if (isdigit((unsigned char)*p)) {
            char *start = p;
            bool is_flt = false;
            while (isdigit((unsigned char)*p)) p++;
            if (*p == '.') {
                is_flt = true;
                p++;
                while (isdigit((unsigned char)*p)) p++;
            }
            size_t n = (size_t)(p - start);
            char *num = xmalloc(n + 1);
            memcpy(num, start, n);
            num[n] = '\0';
            Token t = {0};
            t.kind = TOK_NUM;
            t.is_flt = is_flt;
            if (is_flt) t.fval = strtod(num, NULL);
            else t.ival = strtoll(num, NULL, 10);
            free(num);
            toklist_push(out, t);
        } else if (*p == '\'') {
            p++;
            unsigned char ch = 0;
            if (*p == '\\' && p[1]) {
                p++;
                if (*p == 'n') ch = '\n';
                else if (*p == 't') ch = '\t';
                else if (*p == 'r') ch = '\r';
                else if (*p == '0') ch = '\0';
                else ch = (unsigned char)*p;
                p++;
            } else if (*p) {
                ch = (unsigned char)*p++;
            }
            if (*p == '\'') p++;
            Token t = {0};
            t.kind = TOK_NUM;
            t.is_flt = false;
            t.ival = (int64_t)ch;
            toklist_push(out, t);
        } else if (isalpha((unsigned char)*p) || *p == '_') {
            char *start = p;
            while (isalnum((unsigned char)*p) || *p == '_') p++;
            size_t n = (size_t)(p - start);
            char *id = xmalloc(n + 1);
            memcpy(id, start, n);
            id[n] = '\0';
            const char *canon = tr_alias(id);
            Token t = {0};
            t.kind = TOK_ID;
            t.text = xstrdup(canon);
            free(id);
            toklist_push(out, t);
        } else if (*p == '"') {
            p++;
            size_t cap_s = 32, len_s = 0;
            char *st = xmalloc(cap_s);
            while (*p && *p != '"') {
                char ch = *p++;
                if (ch == '\\' && *p) {
                    char e = *p++;
                    if (e == 'n') ch = '\n';
                    else if (e == 't') ch = '\t';
                    else if (e == 'r') ch = '\r';
                    else if (e == '0') ch = '\0';
                    else ch = e;
                }
                if (len_s + 2 >= cap_s) { cap_s *= 2; st = xrealloc(st, cap_s); }
                st[len_s++] = ch;
            }
            st[len_s] = '\0';
            if (*p == '"') p++;
            Token t = {0};
            t.kind = TOK_STR;
            t.text = st;
            toklist_push(out, t);
        } else {
            char sym[3] = {0};
            if (((p[0] == '=' || p[0] == '!' || p[0] == '<' || p[0] == '>') && p[1] == '=') ||
                (p[0] == '<' && p[1] == '<') || (p[0] == '>' && p[1] == '>')) {
                sym[0] = p[0]; sym[1] = p[1];
                p += 2;
            } else {
                sym[0] = p[0];
                p += 1;
            }
            Token t = {0};
            t.kind = TOK_SYM;
            t.text = xstrdup(sym);
            toklist_push(out, t);
        }
    }
    free(buf);
}

/* ---------------- Bytecode IR ---------------- */
typedef struct {
    enum Op op;
    bool is_flt;
    int64_t ival;
    double fval;
    int64_t n_arg;
    int64_t n_arg2;
    int flags; /* bit0: flt('f'), bit1: prs('s'), bit2: s64('64'), bit3: row('r'), bit4: kat2 'c' */
    char *s0;
    char *s1;
    char **names;
    size_t n_names;
    /* VM-only lookup cache; ignored by the AOT compiler. */
    void *cache_arr;
    uint64_t cache_arr_gen;
    void *cache_env;
    void *cache_var;
    uint64_t cache_env_gen;
} Instr;

typedef struct {
    char *name;
    size_t entry;
    size_t end;
    char **params;
    size_t n_params;
} FuncDef;

typedef enum { BLK_IF = 0, BLK_ELSE, BLK_WHILE, BLK_FN } BlockKind;

typedef struct {
    BlockKind kind;
    size_t start;
    size_t jmp_idx;
    size_t *end_jmps;
    size_t end_len, end_cap;
    size_t *breaks;
    size_t brk_len, brk_cap;
    size_t *conts;
    size_t cnt_len, cnt_cap;
} Block;

static void blk_push(size_t **arr, size_t *len, size_t *cap, size_t v) {
    if (*len == *cap) {
        *cap = *cap ? (*cap * 2) : 8;
        *arr = xrealloc(*arr, (*cap) * sizeof(size_t));
    }
    (*arr)[(*len)++] = v;
}

static void block_free(Block *b) {
    free(b->end_jmps);
    free(b->breaks);
    free(b->conts);
    b->end_jmps = b->breaks = b->conts = NULL;
    b->end_len = b->end_cap = b->brk_len = b->brk_cap = b->cnt_len = b->cnt_cap = 0;
}

typedef struct {
    Instr *code;
    size_t code_len, code_cap;
    FuncDef *funcs;
    size_t func_len, func_cap;
    Block *blocks;
    size_t block_len, block_cap;
    bool repl_mode;
    char err[256];
} Prog;

static void prog_init(Prog *pr) {
    memset(pr, 0, sizeof(*pr));
}

static size_t prog_emit(Prog *pr, Instr ins) {
    if (pr->code_len == pr->code_cap) {
        pr->code_cap = pr->code_cap ? pr->code_cap * 2 : 64;
        pr->code = xrealloc(pr->code, pr->code_cap * sizeof(Instr));
    }
    pr->code[pr->code_len] = ins;
    return pr->code_len++;
}

static void prog_patch(Prog *pr, size_t idx) {
    pr->code[idx].ival = (int64_t)pr->code_len;
}

static FuncDef *prog_find_func(Prog *pr, const char *name) {
    for (size_t i = 0; i < pr->func_len; i++) {
        if (strcmp(pr->funcs[i].name, name) == 0) return &pr->funcs[i];
    }
    return NULL;
}

static void prog_free(Prog *pr) {
    for (size_t i = 0; i < pr->code_len; i++) {
        free(pr->code[i].s0);
        free(pr->code[i].s1);
        for (size_t j = 0; j < pr->code[i].n_names; j++) free(pr->code[i].names[j]);
        free(pr->code[i].names);
    }
    free(pr->code);
    for (size_t i = 0; i < pr->func_len; i++) {
        free(pr->funcs[i].name);
        for (size_t j = 0; j < pr->funcs[i].n_params; j++) free(pr->funcs[i].params[j]);
        free(pr->funcs[i].params);
    }
    free(pr->funcs);
    for (size_t i = 0; i < pr->block_len; i++) block_free(&pr->blocks[i]);
    free(pr->blocks);
    memset(pr, 0, sizeof(*pr));
}

/* ---------------- Parser ---------------- */
typedef struct {
    const TokList *tl;
    size_t pos;
    Prog *pr;
    bool failed;
    bool sha_module;
} Parser;

static void p_err(Parser *ps, const char *fmt, ...) {
    if (ps->failed) return;
    ps->failed = true;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(ps->pr->err, sizeof(ps->pr->err), fmt, ap);
    va_end(ap);
}

static Token p_peek(const Parser *ps, size_t off) {
    if (ps->pos + off < ps->tl->len) return ps->tl->items[ps->pos + off];
    Token end = {0};
    end.kind = TOK_END;
    return end;
}

static Token p_next(Parser *ps) {
    Token t = p_peek(ps, 0);
    if (ps->pos < ps->tl->len) ps->pos++;
    return t;
}

static bool p_is_sym(Token t, const char *s) {
    return t.kind == TOK_SYM && t.text && strcmp(t.text, s) == 0;
}

static bool p_is_id(Token t, const char *s) {
    return t.kind == TOK_ID && t.text && strcmp(t.text, s) == 0;
}

static bool p_expect_sym(Parser *ps, const char *s) {
    Token t = p_next(ps);
    if (!p_is_sym(t, s)) {
        p_err(ps, "expected '%s', got '%s'", s, t.text ? t.text : "END");
        return false;
    }
    return true;
}

static char *p_expect_id(Parser *ps, const char *ctx) {
    Token t = p_next(ps);
    if (t.kind != TOK_ID) {
        p_err(ps, "%s: expected identifier", ctx);
        return NULL;
    }
    return xstrdup(t.text);
}

static void p_cond(Parser *ps);
static void p_expr(Parser *ps);

static int p_args(Parser *ps, const char *closer) {
    int n = 0;
    if (!p_is_sym(p_peek(ps, 0), closer)) {
        p_cond(ps);
        if (ps->failed) return 0;
        n = 1;
        while (p_is_sym(p_peek(ps, 0), ",")) {
            p_next(ps);
            p_cond(ps);
            if (ps->failed) return 0;
            n++;
        }
    }
    p_expect_sym(ps, closer);
    return n;
}

static void p_atom(Parser *ps) {
    if (ps->failed) return;
    Token t = p_next(ps);
    if (t.kind == TOK_NUM) {
        Instr ins = {0};
        ins.op = OP_PUSH;
        ins.is_flt = t.is_flt;
        ins.ival = t.ival;
        ins.fval = t.fval;
        prog_emit(ps->pr, ins);
    } else if (t.kind == TOK_ID) {
        if (p_is_sym(p_peek(ps, 0), "(")) {
            p_next(ps);
            if (strcmp(t.text, "str_eq") == 0) {
                char *buf_nm = p_expect_id(ps, "str_eq");
                p_expect_sym(ps, ",");
                p_cond(ps);
                p_expect_sym(ps, ",");
                p_cond(ps);
                p_expect_sym(ps, ",");
                Token st = p_next(ps);
                if (st.kind != TOK_STR) { p_err(ps, "str_eq: expected string literal"); free(buf_nm); return; }
                p_expect_sym(ps, ")");
                if (ps->failed) { free(buf_nm); return; }
                Instr ins = {0}; ins.op = OP_STR_EQ; ins.s0 = buf_nm; ins.s1 = xstrdup(st.text);
                prog_emit(ps->pr, ins);
            } else if (strcmp(t.text, "str_put") == 0) {
                char *buf_nm = p_expect_id(ps, "str_put");
                p_expect_sym(ps, ",");
                p_cond(ps);
                p_expect_sym(ps, ",");
                Token st = p_next(ps);
                if (st.kind != TOK_STR) { p_err(ps, "str_put: expected string literal"); free(buf_nm); return; }
                p_expect_sym(ps, ")");
                if (ps->failed) { free(buf_nm); return; }
                Instr ins = {0}; ins.op = OP_STR_PUT; ins.s0 = buf_nm; ins.s1 = xstrdup(st.text);
                prog_emit(ps->pr, ins);
            } else if (strcmp(t.text, "dot4") == 0) {
                char *w = p_expect_id(ps, "dot4");
                p_expect_sym(ps, ",");
                char *x = p_expect_id(ps, "dot4");
                p_expect_sym(ps, ",");
                p_cond(ps);
                if (p_is_sym(p_peek(ps, 0), ",")) {
                    p_next(ps);
                    p_cond(ps);
                    if (p_is_sym(p_peek(ps, 0), ",")) {
                        p_next(ps);
                        p_cond(ps);
                    } else {
                        Instr z = {0}; z.op = OP_PUSH; prog_emit(ps->pr, z);
                    }
                } else {
                    Instr z = {0}; z.op = OP_PUSH; prog_emit(ps->pr, z); prog_emit(ps->pr, z);
                }
                p_expect_sym(ps, ")");
                if (ps->failed) { free(w); free(x); return; }
                Instr ins = {0};
                ins.op = OP_DOT4;
                ins.s0 = w; ins.s1 = x;
                prog_emit(ps->pr, ins);
            } else if (strcmp(t.text, "sha256_block_native") == 0 &&
                       p_is_sym(p_peek(ps, 0), ")")) {
                /* Reserved zero-argument intrinsic used by the internal
                   batch wrapper.  Other arities remain ordinary calls. */
                p_expect_sym(ps, ")");
                Instr ins = {0};
                ins.op = OP_CALL;
                ins.n_arg = 0;
                ins.flags = 1 | JY_CALL_SHA256_ALIAS;
                ins.s0 = xstrdup("sha256_block_native");
                ins.s1 = xstrdup("sha256_block");
                prog_emit(ps->pr, ins);
            } else {
                const TrSpec *sp = find_tr_expr(t.text);
                if (sp) {
                    Instr ins = {0};
                    ins.op = OP_TR_EXPR;
                    ins.s0 = xstrdup(t.text);
                    ins.n_arg = sp->n_ex;
                    if (sp->n_id > 0) {
                        ins.names = xcalloc((size_t)sp->n_id, sizeof(char *));
                        ins.n_names = (size_t)sp->n_id;
                        for (int j = 0; j < sp->n_id; j++) {
                            if (j) p_expect_sym(ps, ",");
                            ins.names[j] = p_expect_id(ps, t.text);
                        }
                    }
                    for (int j = 0; j < sp->n_ex; j++) {
                        if (sp->n_id || j) p_expect_sym(ps, ",");
                        p_cond(ps);
                    }
                    p_expect_sym(ps, ")");
                    if (ps->failed) {
                        free(ins.s0);
                        for (size_t j = 0; j < ins.n_names; j++) free(ins.names[j]);
                        free(ins.names);
                        return;
                    }
                    prog_emit(ps->pr, ins);
                } else {
                    int n = p_args(ps, ")");
                    if (ps->failed) return;
                    int expected_arity = -1;
                    if (strcmp(t.text, "sum") == 0 || strcmp(t.text, "len") == 0 ||
                        strcmp(t.text, "int") == 0 || strcmp(t.text, "float") == 0) expected_arity = 1;
                    else if (strcmp(t.text, "dot") == 0) expected_arity = 2;
                    if (expected_arity >= 0 && n != expected_arity) {
                        p_err(ps, "built-in '%s' expects %d arguments, got %d", t.text, expected_arity, n);
                        return;
                    }
                    Instr ins = {0};
                    ins.op = OP_CALL;
                    ins.s0 = xstrdup(t.text);
                    ins.n_arg = n;
                    /* Only calls from the internal SHA module may use the
                       native transform.  A same-named user function must
                       retain ordinary function-call semantics. */
                    if (ps->sha_module && n == 0 && strcmp(t.text, "sha256_block") == 0)
                        ins.flags = 1;
                    prog_emit(ps->pr, ins);
                }
            }
        } else if (p_is_sym(p_peek(ps, 0), "[")) {
            p_next(ps);
            p_cond(ps);
            p_expect_sym(ps, "]");
            Instr ins = {0};
            ins.op = OP_ALOAD;
            ins.s0 = xstrdup(t.text);
            prog_emit(ps->pr, ins);
        } else {
            Instr ins = {0};
            ins.op = OP_LOAD;
            ins.s0 = xstrdup(t.text);
            prog_emit(ps->pr, ins);
        }
    } else if (p_is_sym(t, "(")) {
        p_cond(ps);
        p_expect_sym(ps, ")");
    } else if (p_is_sym(t, "[")) {
        int n = p_args(ps, "]");
        Instr ins = {0};
        ins.op = OP_VEC;
        ins.n_arg = n;
        prog_emit(ps->pr, ins);
    } else if (p_is_sym(t, "-")) {
        p_atom(ps);
        Instr ins = {0};
        ins.op = OP_NEG;
        prog_emit(ps->pr, ins);
    } else {
        p_err(ps, "unexpected '%s'", t.text ? t.text : "END");
    }
}

static void p_term(Parser *ps) {
    p_atom(ps);
    while (!ps->failed && (p_is_sym(p_peek(ps, 0), "*") || p_is_sym(p_peek(ps, 0), "/") || p_is_sym(p_peek(ps, 0), "%"))) {
        Token op = p_next(ps);
        p_atom(ps);
        Instr ins = {0};
        ins.op = (op.text[0] == '*') ? OP_MUL : (op.text[0] == '/' ? OP_DIV : OP_MOD);
        prog_emit(ps->pr, ins);
    }
}

static void p_expr(Parser *ps) {
    p_term(ps);
    while (!ps->failed && (p_is_sym(p_peek(ps, 0), "+") || p_is_sym(p_peek(ps, 0), "-"))) {
        Token op = p_next(ps);
        p_term(ps);
        Instr ins = {0};
        ins.op = (op.text[0] == '+') ? OP_ADD : OP_SUB;
        prog_emit(ps->pr, ins);
    }
}

static void p_shift(Parser *ps) {
    p_expr(ps);
    while (!ps->failed && (p_is_sym(p_peek(ps, 0), "<<") || p_is_sym(p_peek(ps, 0), ">>"))) {
        Token op = p_next(ps);
        p_expr(ps);
        Instr ins = {0};
        ins.op = (op.text[0] == '<') ? OP_SHL : OP_SHR;
        prog_emit(ps->pr, ins);
    }
}

static void p_band(Parser *ps) {
    p_shift(ps);
    while (!ps->failed && p_is_sym(p_peek(ps, 0), "&")) {
        p_next(ps);
        p_shift(ps);
        Instr ins = {0}; ins.op = OP_BAND;
        prog_emit(ps->pr, ins);
    }
}

static void p_bxor(Parser *ps) {
    p_band(ps);
    while (!ps->failed && p_is_sym(p_peek(ps, 0), "^")) {
        p_next(ps);
        p_band(ps);
        Instr ins = {0}; ins.op = OP_BXOR;
        prog_emit(ps->pr, ins);
    }
}

static void p_bor(Parser *ps) {
    p_bxor(ps);
    while (!ps->failed && p_is_sym(p_peek(ps, 0), "|")) {
        p_next(ps);
        p_bxor(ps);
        Instr ins = {0}; ins.op = OP_BOR;
        prog_emit(ps->pr, ins);
    }
}

static void p_cond(Parser *ps) {
    p_bor(ps);
    if (ps->failed) return;
    Token t = p_peek(ps, 0);
    if (t.kind == TOK_SYM && t.text) {
        enum Op cmp = OP_PUSH;
        if (strcmp(t.text, "<") == 0) cmp = OP_LT;
        else if (strcmp(t.text, ">") == 0) cmp = OP_GT;
        else if (strcmp(t.text, "==") == 0) cmp = OP_EQ;
        else if (strcmp(t.text, "<=") == 0) cmp = OP_LE;
        else if (strcmp(t.text, ">=") == 0) cmp = OP_GE;
        else if (strcmp(t.text, "!=") == 0) cmp = OP_NE;
        if (cmp != OP_PUSH) {
            p_next(ps);
            p_bor(ps);
            Instr ins = {0};
            ins.op = cmp;
            prog_emit(ps->pr, ins);
        }
    }
}

static void push_block(Prog *pr, Block b) {
    if (pr->block_len == pr->block_cap) {
        pr->block_cap = pr->block_cap ? pr->block_cap * 2 : 16;
        pr->blocks = xrealloc(pr->blocks, pr->block_cap * sizeof(Block));
    }
    pr->blocks[pr->block_len++] = b;
}

static void emit_names_instr(Parser *ps, enum Op op, int n_ids, int flags, int64_t n_arg) {
    p_next(ps); p_next(ps);
    Instr ins = {0};
    ins.op = op;
    ins.flags = flags;
    ins.n_arg = n_arg;
    ins.names = xcalloc((size_t)n_ids, sizeof(char *));
    ins.n_names = (size_t)n_ids;
    for (int i = 0; i < n_ids; i++) {
        if (i) p_expect_sym(ps, ",");
        ins.names[i] = p_expect_id(ps, OP_NAMES[op]);
    }
    for (int i = 0; i < (int)n_arg; i++) {
        p_expect_sym(ps, ",");
        p_cond(ps);
    }
    p_expect_sym(ps, ")");
    if (ps->failed) {
        for (size_t i = 0; i < ins.n_names; i++) free(ins.names[i]);
        free(ins.names);
        return;
    }
    prog_emit(ps->pr, ins);
}

static void parse_dim(Parser *ps, enum Op op, int64_t max_n, int64_t mult, const char *label) {
    p_next(ps);
    char *name = p_expect_id(ps, label);
    p_expect_sym(ps, "[");
    Token nt = p_next(ps);
    if (nt.kind != TOK_NUM || nt.is_flt || nt.ival <= 0 || nt.ival > max_n || (mult > 1 && (nt.ival % mult) != 0)) {
        free(name);
        p_err(ps, "%s name[N]: invalid size", label);
        return;
    }
    p_expect_sym(ps, "]");
    if (ps->failed) { free(name); return; }
    Instr ins = {0};
    ins.op = op;
    ins.s0 = name;
    ins.ival = nt.ival;
    prog_emit(ps->pr, ins);
}

static bool parse_statement(Parser *ps) {
    Token t = p_peek(ps, 0);
    Token nxt = p_peek(ps, 1);
    Prog *pr = ps->pr;

    if (p_is_id(t, "if")) {
        p_next(ps);
        p_cond(ps);
        Instr jz = {0}; jz.op = OP_JZ;
        size_t j = prog_emit(pr, jz);
        Block b = {0}; b.kind = BLK_IF; b.jmp_idx = j;
        push_block(pr, b);
    } else if (p_is_id(t, "elif")) {
        p_next(ps);
        if (pr->block_len == 0 || pr->blocks[pr->block_len - 1].kind != BLK_IF) {
            p_err(ps, "elif without matching if");
            return false;
        }
        Block *bp = &pr->blocks[pr->block_len - 1];
        Instr jmp = {0}; jmp.op = OP_JMP;
        size_t je = prog_emit(pr, jmp);
        blk_push(&bp->end_jmps, &bp->end_len, &bp->end_cap, je);
        prog_patch(pr, bp->jmp_idx);
        p_cond(ps);
        Instr jz = {0}; jz.op = OP_JZ;
        bp->jmp_idx = prog_emit(pr, jz);
    } else if (p_is_id(t, "while")) {
        p_next(ps);
        size_t start = pr->code_len;
        p_cond(ps);
        Instr jz = {0}; jz.op = OP_JZ;
        size_t j = prog_emit(pr, jz);
        Block b = {0}; b.kind = BLK_WHILE; b.start = start; b.jmp_idx = j;
        push_block(pr, b);
    } else if (p_is_id(t, "break")) {
        p_next(ps);
        int wi = (int)pr->block_len - 1;
        while (wi >= 0 && pr->blocks[wi].kind != BLK_WHILE) {
            if (pr->blocks[wi].kind == BLK_FN) { wi = -1; break; }
            wi--;
        }
        if (wi < 0) {
            p_err(ps, "break outside of while loop");
            return false;
        }
        Instr jmp = {0}; jmp.op = OP_JMP;
        size_t jb = prog_emit(pr, jmp);
        blk_push(&pr->blocks[wi].breaks, &pr->blocks[wi].brk_len, &pr->blocks[wi].brk_cap, jb);
    } else if (p_is_id(t, "continue")) {
        p_next(ps);
        int wi = (int)pr->block_len - 1;
        while (wi >= 0 && pr->blocks[wi].kind != BLK_WHILE) {
            if (pr->blocks[wi].kind == BLK_FN) { wi = -1; break; }
            wi--;
        }
        if (wi < 0) {
            p_err(ps, "continue outside of while loop");
            return false;
        }
        Instr jmp = {0}; jmp.op = OP_JMP; jmp.ival = (int64_t)pr->blocks[wi].start;
        prog_emit(pr, jmp);
    } else if (p_is_id(t, "else")) {
        p_next(ps);
        if (pr->block_len == 0 || pr->blocks[pr->block_len - 1].kind != BLK_IF) {
            p_err(ps, "else without matching if");
            return false;
        }
        Block b = pr->blocks[--pr->block_len];
        Instr jmp = {0}; jmp.op = OP_JMP;
        size_t j2 = prog_emit(pr, jmp);
        prog_patch(pr, b.jmp_idx);
        Block eb = {0}; eb.kind = BLK_ELSE; eb.jmp_idx = j2;
        eb.end_jmps = b.end_jmps; eb.end_len = b.end_len; eb.end_cap = b.end_cap;
        free(b.breaks); free(b.conts);
        push_block(pr, eb);
    } else if (p_is_id(t, "end")) {
        p_next(ps);
        if (pr->block_len == 0) {
            p_err(ps, "end without open block");
            return false;
        }
        Block b = pr->blocks[--pr->block_len];
        if (b.kind == BLK_FN) {
            Instr z = {0}; z.op = OP_PUSH; prog_emit(pr, z);
            Instr r = {0}; r.op = OP_RET; prog_emit(pr, r);
            if (pr->func_len > 0) pr->funcs[pr->func_len - 1].end = pr->code_len;
            prog_patch(pr, b.jmp_idx);
        } else if (b.kind == BLK_WHILE) {
            Instr jmp = {0}; jmp.op = OP_JMP; jmp.ival = (int64_t)b.start;
            prog_emit(pr, jmp);
            prog_patch(pr, b.jmp_idx);
            for (size_t bi = 0; bi < b.brk_len; bi++) prog_patch(pr, b.breaks[bi]);
        } else {
            prog_patch(pr, b.jmp_idx);
            for (size_t ei = 0; ei < b.end_len; ei++) prog_patch(pr, b.end_jmps[ei]);
        }
        block_free(&b);
    } else if (p_is_id(t, "fn")) {
        if (pr->block_len != 0) {
            p_err(ps, "fn definitions must be at top level");
            return false;
        }
        p_next(ps);
        char *fname = p_expect_id(ps, "fn");
        if (ps->failed) return false;
        if (is_builtin_name(fname)) {
            free(fname);
            p_err(ps, "built-in function name is reserved");
            return false;
        }
        if (prog_find_func(pr, fname)) {
            free(fname);
            p_err(ps, "function already defined");
            return false;
        }
        p_expect_sym(ps, "(");
        char **params = NULL;
        size_t np = 0;
        if (!p_is_sym(p_peek(ps, 0), ")")) {
            for (;;) {
                char *pn = p_expect_id(ps, "fn param");
                if (ps->failed) {
                    for (size_t i = 0; i < np; i++) free(params[i]);
                    free(params); free(fname);
                    return false;
                }
                for (size_t i = 0; i < np; i++) {
                    if (strcmp(params[i], pn) == 0) {
                        free(pn);
                        for (size_t k = 0; k < np; k++) free(params[k]);
                        free(params); free(fname);
                        p_err(ps, "duplicate function parameter");
                        return false;
                    }
                }
                params = xrealloc(params, (np + 1) * sizeof(char *));
                params[np++] = pn;
                if (!p_is_sym(p_peek(ps, 0), ",")) break;
                p_next(ps);
            }
        }
        p_expect_sym(ps, ")");
        if (ps->failed) {
            for (size_t i = 0; i < np; i++) free(params[i]);
            free(params); free(fname);
            return false;
        }
        Instr jmp = {0}; jmp.op = OP_JMP;
        size_t j = prog_emit(pr, jmp);
        if (pr->func_len == pr->func_cap) {
            pr->func_cap = pr->func_cap ? pr->func_cap * 2 : 16;
            pr->funcs = xrealloc(pr->funcs, pr->func_cap * sizeof(FuncDef));
        }
        pr->funcs[pr->func_len++] = (FuncDef){fname, pr->code_len, pr->code_len, params, np};
        Block fb = {0}; fb.kind = BLK_FN; fb.jmp_idx = j;
        push_block(pr, fb);
    } else if (p_is_id(t, "return")) {
        p_next(ps);
        if (p_peek(ps, 0).kind == TOK_END) {
            p_err(ps, "return: expected expression");
            return false;
        }
        p_cond(ps);
        Instr r = {0}; r.op = OP_RET; prog_emit(pr, r);
    } else if (p_is_id(t, "print") && p_is_sym(nxt, "(") && p_peek(ps, 2).kind == TOK_STR) {
        p_next(ps); p_next(ps);
        Token st = p_next(ps);
        p_expect_sym(ps, ")");
        if (!ps->failed) {
            size_t l = strlen(st.text);
            char *s = xmalloc(l + 2);
            memcpy(s, st.text, l);
            s[l] = '\n'; s[l + 1] = '\0';
            Instr ins = {0}; ins.op = OP_PRINTS; ins.s0 = s;
            prog_emit(pr, ins);
        }
    } else if (p_is_id(t, "print") && p_is_sym(nxt, "(")) {
        p_next(ps); p_next(ps);
        p_cond(ps);
        p_expect_sym(ps, ")");
        Instr ins = {0}; ins.op = OP_PRINT; prog_emit(pr, ins);
    } else if (p_is_id(t, "putb") && p_is_sym(nxt, "(")) {
        p_next(ps); p_next(ps);
        p_cond(ps);
        p_expect_sym(ps, ")");
        Instr ins = {0}; ins.op = OP_PUTB; prog_emit(pr, ins);
    } else if (p_is_id(t, "quant4f") && p_is_sym(nxt, "(")) {
        emit_names_instr(ps, OP_LAYER2, 3, 0, 1);
    } else if (p_is_id(t, "out4f") && p_is_sym(nxt, "(")) {
        emit_names_instr(ps, OP_LAYER2, 4, 16, 1);
    } else if (p_is_id(t, "layer4f") && p_is_sym(nxt, "(")) {
        emit_names_instr(ps, OP_LAYER4F, 4, 0, 1);
    } else if (p_is_id(t, "load") && p_is_sym(nxt, "(")) {
        p_next(ps); p_next(ps);
        Token ft = p_next(ps);
        p_expect_sym(ps, ",");
        Token ht = p_next(ps);
        if (ft.kind != TOK_STR || ht.kind != TOK_STR) {
            p_err(ps, "load: file path and hash must be strings");
            return false;
        }
        Instr ins = {0};
        ins.op = OP_LOAD_BIN;
        ins.s0 = xstrdup(ft.text);
        ins.s1 = xstrdup(ht.text);
        while (p_is_sym(p_peek(ps, 0), ",")) {
            p_next(ps);
            char *nm = p_expect_id(ps, "load");
            if (ps->failed) break;
            ins.names = xrealloc(ins.names, (ins.n_names + 1) * sizeof(char *));
            ins.names[ins.n_names++] = nm;
        }
        p_expect_sym(ps, ")");
        if (ins.n_names == 0) p_err(ps, "load: at least one target buffer is required");
        if (ps->failed) {
            free(ins.s0); free(ins.s1);
            for (size_t i = 0; i < ins.n_names; i++) free(ins.names[i]);
            free(ins.names);
            return false;
        }
        prog_emit(pr, ins);
    } else if (t.kind == TOK_ID && p_is_sym(nxt, "(") &&
               (strcmp(t.text, "matvec4") == 0 || strcmp(t.text, "matvec4f") == 0 ||
                strcmp(t.text, "matvec4s") == 0 || strcmp(t.text, "matvec4f64") == 0 ||
                strcmp(t.text, "matvec4s64") == 0)) {
        int fl = 0;
        if (strstr(t.text, "4s")) fl |= 3;
        else if (strstr(t.text, "4f")) fl |= 1;
        if (strstr(t.text, "64")) fl |= 4;
        p_next(ps); p_next(ps);
        Instr ins = {0}; ins.op = OP_MATVEC4; ins.flags = fl;
        ins.names = xcalloc(4, sizeof(char *)); ins.n_names = 4;
        for (int i = 0; i < 4; i++) { ins.names[i] = p_expect_id(ps, t.text); p_expect_sym(ps, ","); }
        p_cond(ps); p_expect_sym(ps, ","); p_cond(ps);
        if (p_is_sym(p_peek(ps, 0), ",")) { p_next(ps); p_cond(ps); }
        else { Instr one = {0}; one.op = OP_PUSH; one.ival = 1; prog_emit(pr, one); }
        p_expect_sym(ps, ")");
        prog_emit(pr, ins);
    } else if (t.kind == TOK_ID && p_is_sym(nxt, "(") &&
               (strcmp(t.text, "matmul4f") == 0 || strcmp(t.text, "matmul4s") == 0 ||
                strcmp(t.text, "matmul4f64") == 0 || strcmp(t.text, "matmul4s64") == 0)) {
        int fl = strstr(t.text, "4s") ? 3 : 1;
        if (strstr(t.text, "64")) fl |= 4;
        p_next(ps); p_next(ps);
        Instr ins = {0}; ins.op = OP_MATMUL4; ins.flags = fl;
        ins.names = xcalloc(4, sizeof(char *)); ins.n_names = 4;
        for (int i = 0; i < 4; i++) { ins.names[i] = p_expect_id(ps, t.text); p_expect_sym(ps, ","); }
        p_cond(ps); p_expect_sym(ps, ","); p_cond(ps); p_expect_sym(ps, ","); p_cond(ps);
        if (p_is_sym(p_peek(ps, 0), ",")) { p_next(ps); p_cond(ps); }
        else { Instr one = {0}; one.op = OP_PUSH; one.ival = 1; prog_emit(pr, one); }
        p_expect_sym(ps, ")");
        prog_emit(pr, ins);
    } else if (t.kind == TOK_ID && p_is_sym(nxt, "(") &&
               (strcmp(t.text, "smatvec4s") == 0 || strcmp(t.text, "smatvec4s64") == 0)) {
        int fl = strstr(t.text, "64") ? 4 : 0;
        emit_names_instr(ps, OP_SMATVEC4, 4, fl, 2);
    } else if (t.kind == TOK_ID && p_is_sym(nxt, "(") &&
               (strcmp(t.text, "topk") == 0 || strcmp(t.text, "topkf") == 0)) {
        int fl = (strcmp(t.text, "topkf") == 0) ? 1 : 0;
        emit_names_instr(ps, OP_TOPK, 3, fl, 2);
    } else if (t.kind == TOK_ID && p_is_sym(nxt, "(") &&
               (strcmp(t.text, "matvec4e") == 0 || strcmp(t.text, "matvec4e64") == 0)) {
        int fl = strstr(t.text, "64") ? 4 : 0;
        emit_names_instr(ps, OP_MATVEC4E, 4, fl, 4);
    } else if (t.kind == TOK_ID && p_is_sym(nxt, "(") &&
               (strcmp(t.text, "matvec8s64") == 0 || strcmp(t.text, "matvec8r") == 0)) {
        int fl = (strcmp(t.text, "matvec8r") == 0) ? 8 : 4;
        p_next(ps); p_next(ps);
        Instr ins = {0}; ins.op = OP_MATVEC8; ins.flags = fl;
        ins.names = xcalloc(4, sizeof(char *)); ins.n_names = 4;
        for (int i = 0; i < 4; i++) { ins.names[i] = p_expect_id(ps, t.text); p_expect_sym(ps, ","); }
        p_cond(ps); p_expect_sym(ps, ","); p_cond(ps);
        if (p_is_sym(p_peek(ps, 0), ",")) { p_next(ps); p_cond(ps); }
        else { Instr one = {0}; one.op = OP_PUSH; one.ival = 1; prog_emit(pr, one); }
        p_expect_sym(ps, ")");
        prog_emit(pr, ins);
    } else if (t.kind == TOK_ID && p_is_sym(nxt, "(") &&
               (strcmp(t.text, "matmul8s64") == 0 || strcmp(t.text, "matmul8r") == 0)) {
        int fl = (strcmp(t.text, "matmul8r") == 0) ? 8 : 4;
        p_next(ps); p_next(ps);
        Instr ins = {0}; ins.op = OP_MATMUL8; ins.flags = fl;
        ins.names = xcalloc(4, sizeof(char *)); ins.n_names = 4;
        for (int i = 0; i < 4; i++) { ins.names[i] = p_expect_id(ps, t.text); p_expect_sym(ps, ","); }
        p_cond(ps); p_expect_sym(ps, ","); p_cond(ps); p_expect_sym(ps, ","); p_cond(ps);
        if (p_is_sym(p_peek(ps, 0), ",")) { p_next(ps); p_cond(ps); }
        else { Instr one = {0}; one.op = OP_PUSH; one.ival = 1; prog_emit(pr, one); }
        p_expect_sym(ps, ")");
        prog_emit(pr, ins);
    } else if (p_is_id(t, "pack8")) {
        parse_dim(ps, OP_P8DIM, 200000000LL, 16, "pack8");
    } else if (p_is_id(t, "f32")) {
        parse_dim(ps, OP_FDIM, 200000000LL, 1, "f32");
    } else if (p_is_id(t, "pack")) {
        parse_dim(ps, OP_PDIM, 100000000LL, 1, "pack");
    } else if (p_is_id(t, "int8")) {
        parse_dim(ps, OP_I8DIM, 100000000LL, 16, "int8");
    } else if (p_is_id(t, "half")) {
        parse_dim(ps, OP_HDIM, 100000000LL, 1, "half");
    } else if (p_is_id(t, "array")) {
        parse_dim(ps, OP_DIM, 1000000LL, 1, "array");
    } else if (t.kind == TOK_ID && p_is_sym(nxt, "(") && find_tr_stmt(t.text)) {
        const TrSpec *sp = find_tr_stmt(t.text);
        p_next(ps); p_next(ps);
        Instr ins = {0};
        ins.op = OP_TR_OP;
        ins.s0 = xstrdup(t.text);
        ins.n_arg = sp->n_ex;
        char *strs[2] = {NULL, NULL};
        for (int j = 0; j < sp->n_str; j++) {
            if (j) p_expect_sym(ps, ",");
            Token st = p_next(ps);
            if (st.kind != TOK_STR) { p_err(ps, "%s: expected string argument", t.text); return false; }
            strs[j] = xstrdup(st.text);
        }
        if (sp->n_str > 0) ins.s1 = strs[0];
        if (sp->n_id > 0) {
            ins.names = xcalloc((size_t)(sp->n_id + (sp->n_str > 1 ? 1 : 0)), sizeof(char *));
            ins.n_names = (size_t)sp->n_id;
            for (int j = 0; j < sp->n_id; j++) {
                if (sp->n_str || j) p_expect_sym(ps, ",");
                ins.names[j] = p_expect_id(ps, t.text);
            }
            if (sp->n_str > 1) {
                ins.names[ins.n_names++] = strs[1]; /* second string stored cleanly after ids */
            }
        }
        for (int j = 0; j < sp->n_ex; j++) {
            if (sp->n_str || sp->n_id || j) p_expect_sym(ps, ",");
            p_cond(ps);
        }
        p_expect_sym(ps, ")");
        if (ps->failed) {
            free(ins.s0); free(ins.s1);
            for (size_t i = 0; i < ins.n_names; i++) free(ins.names[i]);
            free(ins.names);
            return false;
        }
        prog_emit(pr, ins);
    } else if (t.kind == TOK_ID && p_is_sym(nxt, "[")) {
        char *name = xstrdup(t.text);
        p_next(ps); p_next(ps);
        p_cond(ps);
        p_expect_sym(ps, "]");
        p_expect_sym(ps, "=");
        p_cond(ps);
        if (ps->failed) { free(name); return false; }
        Instr ins = {0}; ins.op = OP_ASTORE; ins.s0 = name;
        prog_emit(pr, ins);
    } else if (t.kind == TOK_ID && p_is_sym(nxt, "=")) {
        char *name = xstrdup(t.text);
        p_next(ps); p_next(ps);
        p_cond(ps);
        if (ps->failed) { free(name); return false; }
        Instr ins = {0}; ins.op = OP_STORE; ins.s0 = name;
        prog_emit(pr, ins);
    } else if (t.kind == TOK_ID && p_is_sym(nxt, "(")) {
        /* Bare function or expression-intrinsic call statement (discards return value). */
        p_atom(ps);
        if (ps->failed) return false;
        Instr pop_ins = {0}; pop_ins.op = OP_POP;
        prog_emit(pr, pop_ins);
    } else if (pr->repl_mode && pr->block_len == 0) {
        /* Convenience in interactive REPL: allow evaluating bare expressions */
        p_cond(ps);
        if (!ps->failed && p_peek(ps, 0).kind == TOK_END) {
            Instr prn = {0}; prn.op = OP_PRINT; prog_emit(pr, prn);
            return true;
        }
        p_err(ps, "unrecognized statement or expression");
        return false;
    } else {
        p_err(ps, "unrecognized statement or expression");
        return false;
    }
    if (!ps->failed && p_peek(ps, 0).kind != TOK_END) {
        p_err(ps, "unexpected '%s'", p_peek(ps, 0).text ? p_peek(ps, 0).text : "TOK");
        return false;
    }
    return !ps->failed;
}

/* ---------------- Runtime Values & Environments ---------------- */
typedef enum { VAL_INT = 0, VAL_FLT, VAL_VEC } ValKind;

struct Vec;
typedef struct {
    ValKind kind;
    int64_t i;
    double f;
    struct Vec *v;
} Val;

typedef struct Vec {
    Val *data;
    size_t len;
    int refs;
} Vec;

static Vec *vec_new(size_t n) {
    Vec *v = xmalloc(sizeof(Vec));
    v->data = n ? xcalloc(n, sizeof(Val)) : NULL;
    v->len = n;
    v->refs = 1;
    return v;
}

static inline Val val_int(int64_t i) { Val v = {0}; v.kind = VAL_INT; v.i = i; return v; }
static inline Val val_flt(double f)  { Val v = {0}; v.kind = VAL_FLT; v.f = f; return v; }
static Val val_vec(Vec *vc)   { Val v = {0}; v.kind = VAL_VEC; v.v = vc; return v; }

static Val val_retain(Val x) {
    if (x.kind == VAL_VEC && x.v) x.v->refs++;
    return x;
}

static inline void val_release(Val x) {
    if (x.kind == VAL_VEC && x.v) {
        x.v->refs--;
        if (x.v->refs <= 0) {
            for (size_t i = 0; i < x.v->len; i++) val_release(x.v->data[i]);
            free(x.v->data);
            free(x.v);
        }
    }
}

static double val_as_dbl(Val x) {
    if (x.kind == VAL_INT) return (double)x.i;
    if (x.kind == VAL_FLT) return x.f;
    die(2, "expected numeric value");
    return 0.0;
}

static inline int64_t val_as_i64(Val x) {
    if (x.kind == VAL_INT) return x.i;
    die(2, "expected integer value");
    return 0;
}

static bool val_truthy(Val x) {
    if (x.kind == VAL_INT) return x.i != 0;
    if (x.kind == VAL_FLT) return x.f != 0.0;
    return x.v && x.v->len > 0;
}

typedef struct {
    char *name;
    Val val;
} VarEntry;

typedef struct {
    VarEntry *items;
    size_t len, cap;
} Env;

static uint64_t g_env_generation = 1;

static inline VarEntry *env_find(Env *e, const char *name) {
    for (size_t i = 0; i < e->len; i++) {
        if (strcmp(e->items[i].name, name) == 0) return &e->items[i];
    }
    return NULL;
}

static inline void env_assign(VarEntry *ve, Val v) {
    Val old = ve->val;
    ve->val = v.kind == VAL_VEC ? val_retain(v) : v;
    if (old.kind == VAL_VEC) val_release(old);
}

static VarEntry *env_set(Env *e, const char *name, Val v) {
    VarEntry *ve = env_find(e, name);
    if (ve) {
        env_assign(ve, v);
        return ve;
    }
    if (e->len == e->cap) {
        e->cap = e->cap ? e->cap * 2 : 16;
        e->items = xrealloc(e->items, e->cap * sizeof(VarEntry));
    }
    e->items[e->len].name = xstrdup(name);
    e->items[e->len].val = v.kind == VAL_VEC ? val_retain(v) : v;
    e->len++;
    g_env_generation++;
    return &e->items[e->len - 1];
}

static void env_free(Env *e) {
    g_env_generation++;
    for (size_t i = 0; i < e->len; i++) {
        free(e->items[i].name);
        val_release(e->items[i].val);
    }
    free(e->items);
    e->items = NULL;
    e->len = e->cap = 0;
}

typedef enum { ARR_I64 = 0, ARR_I8, ARR_HALF, ARR_F32, ARR_PAK, ARR_PAK8 } ArrKind;

typedef struct {
    char *name;
    ArrKind kind;
    int64_t len;     /* logical element count */
    size_t nbytes;   /* backing buffer byte size */
    void *data;
} ArrayBuf;

typedef struct {
    size_t pc;
    Env env;
} Frame;

typedef struct {
    const char *name;
    uint64_t count;
} KernelCall;

typedef struct {
    Prog *pr;
    size_t pc;
    Val *st;
    size_t st_len, st_cap;
    Env glob;
    Env *cur_env;
    Frame *frames;
    size_t fr_len, fr_cap;
    int exit_status; /* top-level return <status> */
    ArrayBuf *arrs;
    size_t arr_len, arr_cap;
    uint64_t arr_generation;
    int quality; /* 1 = lossless (default), 0 = fast */
    /* Metrics */
    uint64_t m_w_read, m_w_skip, m_s_read, m_s_skip, m_a_read, m_a_write;
    uint64_t m_mac, m_mac_skip, m_nz, m_tot;
    KernelCall *kcalls;
    size_t kc_len, kc_cap;
    uint8_t *dyn_arena;
    size_t dyn_arena_cap;
    size_t dyn_arena_cur;
} VM;

static void vm_bump(VM *vm, const char *name) {
    for (size_t i = 0; i < vm->kc_len; i++) {
        if (strcmp(vm->kcalls[i].name, name) == 0) {
            vm->kcalls[i].count++;
            return;
        }
    }
    if (vm->kc_len == vm->kc_cap) {
        vm->kc_cap = vm->kc_cap ? vm->kc_cap * 2 : 16;
        vm->kcalls = xrealloc(vm->kcalls, vm->kc_cap * sizeof(KernelCall));
    }
    vm->kcalls[vm->kc_len++] = (KernelCall){name, 1};
}

static inline void vm_push(VM *vm, Val v) {
    if (vm->st_len == vm->st_cap) {
        vm->st_cap = vm->st_cap ? vm->st_cap * 2 : 64;
        vm->st = xrealloc(vm->st, vm->st_cap * sizeof(Val));
    }
    vm->st[vm->st_len++] = v;
}

static inline Val vm_pop(VM *vm) {
    if (vm->st_len == 0) die(2, "stack underflow");
    return vm->st[--vm->st_len];
}

static inline ArrayBuf *vm_find_arr(VM *vm, const char *name) {
    for (size_t i = 0; i < vm->arr_len; i++) {
        if (strcmp(vm->arrs[i].name, name) == 0) return &vm->arrs[i];
    }
    return NULL;
}

static void vm_alloc_arr(VM *vm, const char *name, ArrKind kind, int64_t len) {
    ArrayBuf *existing = vm_find_arr(vm, name);
    size_t nb = 0;
    if (kind == ARR_I64) nb = (size_t)len * 8;
    else if (kind == ARR_I8) nb = (size_t)len;
    else if (kind == ARR_HALF) nb = (size_t)len * 2;
    else if (kind == ARR_F32) nb = (size_t)len * 4;
    else if (kind == ARR_PAK) nb = pack_bytes(len);
    else if (kind == ARR_PAK8) nb = (size_t)len;
    void *mem = xcalloc(nb, 1);
    if (kind == ARR_PAK) memset(mem, 0x77, nb);
    if (existing) {
        free(existing->data);
        existing->kind = kind;
        existing->len = len;
        existing->nbytes = nb;
        existing->data = mem;
        return;
    }
    if (vm->arr_len == vm->arr_cap) {
        vm->arr_cap = vm->arr_cap ? vm->arr_cap * 2 : 16;
        vm->arrs = xrealloc(vm->arrs, vm->arr_cap * sizeof(ArrayBuf));
    }
    vm->arrs[vm->arr_len++] = (ArrayBuf){xstrdup(name), kind, len, nb, mem};
    vm->arr_generation++;
}

static ArrayBuf *vm_req_arr(VM *vm, const char *name, ArrKind kind, const char *ctx) {
    ArrayBuf *a = vm_find_arr(vm, name);
    if (!a || a->kind != kind) die(2, "%s: invalid buffer '%s'", ctx, name);
    return a;
}

static inline ArrayBuf *vm_cached_arr(VM *vm, Instr *ins) {
    if (ins->cache_arr && ins->cache_arr_gen == vm->arr_generation)
        return (ArrayBuf *)ins->cache_arr;
    ArrayBuf *a = vm_find_arr(vm, ins->s0);
    if (a) {
        ins->cache_arr = a;
        ins->cache_arr_gen = vm->arr_generation;
    }
    return a;
}

static inline VarEntry *vm_cached_load(VM *vm, Instr *ins) {
    Env *e = vm->cur_env;
    if (ins->cache_var && ins->cache_env_gen == g_env_generation &&
        ins->cache_env == e)
        return (VarEntry *)ins->cache_var;
    VarEntry *ve = env_find(e, ins->s0);
    Env *found = e;
    if (!ve && e != &vm->glob) {
        ve = env_find(&vm->glob, ins->s0);
        found = &vm->glob;
    }
    if (ve) {
        ins->cache_env = found;
        ins->cache_var = ve;
        ins->cache_env_gen = g_env_generation;
    }
    return ve;
}

static inline void vm_cached_store(VM *vm, Instr *ins, Val v) {
    Env *e = vm->cur_env;
    VarEntry *ve = NULL;
    if (ins->cache_var && ins->cache_env_gen == g_env_generation &&
        ins->cache_env == e)
        ve = (VarEntry *)ins->cache_var;
    if (ve) {
        env_assign(ve, v);
    } else {
        ve = env_set(e, ins->s0, v);
        ins->cache_env = e;
        ins->cache_var = ve;
        ins->cache_env_gen = g_env_generation;
    }
}

/* ---------------- Binary / File Helpers ---------------- */
static void read_exact_at(const char *path, uint8_t *dst, size_t n_bytes, int64_t off, int rc_open, int rc_short) {
    if (off < 0) die(rc_open, "negative file offset");
    FILE *f = fopen(path, "rb");
    if (!f) die(rc_open, "cannot open file: %s", path);
    if (off > 0 && fseeko(f, (off_t)off, SEEK_SET) != 0) {
        fclose(f);
        die(rc_open, "seek error: %s", path);
    }
    size_t got = 0;
    while (got < n_bytes) {
        size_t r = fread(dst + got, 1, n_bytes - got, f);
        if (r == 0) {
            if (ferror(f)) { fclose(f); die(rc_open, "read error: %s", path); }
            break;
        }
        got += r;
    }
    fclose(f);
    if (got < n_bytes) die(rc_short, "short read: %s (%zu < %zu)", path, got, n_bytes);
}

static void write_all_file(const char *path, const uint8_t *src, size_t n_bytes) {
    FILE *f = fopen(path, "wb");
    if (!f) die(2, "cannot write file: %s", path);
    if (n_bytes > 0 && fwrite(src, 1, n_bytes, f) != n_bytes) {
        fclose(f);
        die(2, "write error: %s", path);
    }
    if (fclose(f) != 0) die(2, "close error: %s", path);
}

/* execve(path_buf, argv_buf, path_len, argv_len).  argv_buf contains
 * NUL-terminated argument strings, with no extra terminator required.  The
 * environment is inherited, matching execv and the AOT initial-stack envp. */
static int64_t vm_execve_buffers(ArrayBuf *pbuf, ArrayBuf *abuf, int64_t plen, int64_t alen) {
    if (pbuf->kind != ARR_PAK8 || abuf->kind != ARR_PAK8) die(2, "execve: expected pack8 buffers");
    if (plen < 0 || plen > 4095 || (size_t)plen > pbuf->nbytes ||
        alen <= 0 || alen > 4095 || (size_t)alen > abuf->nbytes) die(2, "execve: out of bounds");
    char path[4096];
    memcpy(path, pbuf->data, (size_t)plen);
    path[plen] = '\0';
    /* Empty arguments are valid, so the worst case is one argument per byte. */
    char **args = xcalloc((size_t)alen + 1, sizeof(char *));
    size_t count = 0, pos = 0;
    while (pos < (size_t)alen) {
        size_t start = pos;
        while (pos < (size_t)alen && ((uint8_t *)abuf->data)[pos] != 0) pos++;
        if (pos >= (size_t)alen) {
            free(args);
            die(2, "execve: unterminated argument buffer");
        }
        args[count++] = (char *)abuf->data + start;
        pos++;
    }
    args[count] = NULL;
    execv(path, args);
    int err = errno;
    free(args);
    return -(int64_t)err;
}

/* Spawn a child and wait for it, returning its exit status.  Unlike
 * vm_execve_buffers, this never replaces the caller and is therefore suitable
 * for download/run commands which must verify or use the child's result. */
static int64_t vm_spawn_buffers(ArrayBuf *pbuf, ArrayBuf *abuf, int64_t plen, int64_t alen) {
    if (pbuf->kind != ARR_PAK8 || abuf->kind != ARR_PAK8) die(2, "spawn: expected pack8 buffers");
    if (plen < 0 || plen > 4095 || (size_t)plen > pbuf->nbytes ||
        alen <= 0 || alen > 4095 || (size_t)alen > abuf->nbytes) die(2, "spawn: out of bounds");
    char path[4096];
    memcpy(path, pbuf->data, (size_t)plen);
    path[plen] = '\0';
    char **args = xcalloc((size_t)alen + 1, sizeof(char *));
    size_t count = 0, pos = 0;
    while (pos < (size_t)alen) {
        size_t start = pos;
        while (pos < (size_t)alen && ((uint8_t *)abuf->data)[pos] != 0) pos++;
        if (pos >= (size_t)alen) {
            free(args);
            die(2, "spawn: unterminated argument buffer");
        }
        args[count++] = (char *)abuf->data + start;
        pos++;
    }
    args[count] = NULL;
    pid_t pid = fork();
    if (pid < 0) {
        int err = errno;
        free(args);
        return -(int64_t)err;
    }
    if (pid == 0) {
        execv(path, args);
        _exit(127);
    }
    free(args);
    int status = 0;
    pid_t got;
    do {
        got = waitpid(pid, &status, 0);
    } while (got < 0 && errno == EINTR);
    if (got < 0) return -(int64_t)errno;
    if (WIFEXITED(status)) return (int64_t)WEXITSTATUS(status);
    if (WIFSIGNALED(status)) return (int64_t)(128 + WTERMSIG(status));
    return -1;
}

/* ---------------- Numeric / AI Kernels ---------------- */
static int64_t idiv_i64(int64_t a, int64_t b) {
    if (b == 0) die(2, "division by zero");
    if (a == INT64_MIN && b == -1) return INT64_MIN;
    return a / b;
}

static int64_t imod_i64(int64_t a, int64_t b) {
    if (b == 0) die(2, "division by zero");
    if (a == INT64_MIN && b == -1) return 0;
    return a % b;
}

static Val scalar_op(enum Op op, Val a, Val b) {
    if (op == OP_MOD) return val_int(imod_i64(val_as_i64(a), val_as_i64(b)));
    if (op == OP_SHL) return val_int((int64_t)((uint64_t)val_as_i64(a) << (val_as_i64(b) & 63)));
    if (op == OP_SHR) return val_int((int64_t)((uint64_t)val_as_i64(a) >> (val_as_i64(b) & 63)));
    if (op == OP_BAND) return val_int(val_as_i64(a) & val_as_i64(b));
    if (op == OP_BXOR) return val_int(val_as_i64(a) ^ val_as_i64(b));
    if (op == OP_BOR) return val_int(val_as_i64(a) | val_as_i64(b));
    if (a.kind == VAL_INT && b.kind == VAL_INT) {
        if (op == OP_ADD) return val_int((int64_t)((uint64_t)a.i + (uint64_t)b.i));
        if (op == OP_SUB) return val_int((int64_t)((uint64_t)a.i - (uint64_t)b.i));
        if (op == OP_MUL) return val_int((int64_t)((uint64_t)a.i * (uint64_t)b.i));
        if (op == OP_DIV) return val_int(idiv_i64(a.i, b.i));
    }
    double da = val_as_dbl(a), db = val_as_dbl(b);
    if (op == OP_ADD) return val_flt(da + db);
    if (op == OP_SUB) return val_flt(da - db);
    if (op == OP_MUL) return val_flt(da * db);
    if (op == OP_DIV) {
        if (db == 0.0) die(2, "division by zero");
        return val_flt(da / db);
    }
    die(2, "unknown op");
    return val_int(0);
}

static Val bc_op(enum Op op, Val a, Val b) {
    if (a.kind == VAL_VEC && b.kind == VAL_VEC) {
        if (a.v->len != b.v->len) die(2, "vector length mismatch");
        Vec *o = vec_new(a.v->len);
        for (size_t i = 0; i < a.v->len; i++) o->data[i] = bc_op(op, a.v->data[i], b.v->data[i]);
        return val_vec(o);
    }
    if (a.kind == VAL_VEC) {
        Vec *o = vec_new(a.v->len);
        for (size_t i = 0; i < a.v->len; i++) o->data[i] = bc_op(op, a.v->data[i], b);
        return val_vec(o);
    }
    if (b.kind == VAL_VEC) {
        Vec *o = vec_new(b.v->len);
        for (size_t i = 0; i < b.v->len; i++) o->data[i] = bc_op(op, a, b.v->data[i]);
        return val_vec(o);
    }
    return scalar_op(op, a, b);
}


/* Fast integer path for the VM's hot scalar operations.  Vector and mixed
   numeric values retain the existing generic semantics. */
static inline bool scalar_int_op(enum Op op, int64_t a, int64_t b, int64_t *out) {
    switch (op) {
        case OP_ADD: *out = (int64_t)((uint64_t)a + (uint64_t)b); return true;
        case OP_SUB: *out = (int64_t)((uint64_t)a - (uint64_t)b); return true;
        case OP_MUL: *out = (int64_t)((uint64_t)a * (uint64_t)b); return true;
        case OP_DIV: *out = idiv_i64(a, b); return true;
        case OP_MOD: *out = imod_i64(a, b); return true;
        case OP_SHL: *out = (int64_t)((uint64_t)a << (b & 63)); return true;
        case OP_SHR: *out = (int64_t)((uint64_t)a >> (b & 63)); return true;
        case OP_BAND: *out = a & b; return true;
        case OP_BXOR: *out = a ^ b; return true;
        case OP_BOR: *out = a | b; return true;
        case OP_LT: *out = a < b; return true;
        case OP_GT: *out = a > b; return true;
        case OP_EQ: *out = a == b; return true;
        case OP_LE: *out = a <= b; return true;
        case OP_GE: *out = a >= b; return true;
        case OP_NE: *out = a != b; return true;
        default: return false;
    }
}

static int64_t cmp_val(enum Op op, Val a, Val b) {
    if (a.kind == VAL_INT && b.kind == VAL_INT) {
        switch (op) {
            case OP_LT: return a.i < b.i;
            case OP_GT: return a.i > b.i;
            case OP_EQ: return a.i == b.i;
            case OP_LE: return a.i <= b.i;
            case OP_GE: return a.i >= b.i;
            case OP_NE: return a.i != b.i;
            default: break;
        }
    }
    double da = val_as_dbl(a), db = val_as_dbl(b);
    switch (op) {
        case OP_LT: return da < db;
        case OP_GT: return da > db;
        case OP_EQ: return da == db;
        case OP_LE: return da <= db;
        case OP_GE: return da >= db;
        case OP_NE: return da != db;
        default: break;
    }
    return 0;
}

static void mv4_float_core(
    const uint8_t *pw, const int8_t *xs, const int64_t *ss, int64_t *ys,
    int64_t rr, int64_t kk, int64_t bb, bool prs, int64_t blk,
    size_t w_off, size_t x_off, size_t s_off, size_t y_off
) {
    int64_t nb = kk / 32;
    int64_t nb_s = kk / blk;
    int64_t rep = blk / 32;
    int64_t qn = nb / 4;
    float *acc = xmalloc((size_t)4 * 4 * sizeof(float));

    for (int64_t t = 0; t < bb; t++) {
        const int8_t *xt = xs + x_off + (size_t)(t * kk);
        for (int64_t r = 0; r < rr; r++) {
            memset(acc, 0, 16 * sizeof(float));
            const uint8_t *wr = pw + w_off + (size_t)(r * (kk / 2));
            for (int64_t b = 0; b < nb; b++) {
                int64_t sb = b / rep;
                size_t si = prs ? (s_off + (size_t)(r * nb_s + sb)) : (s_off + (size_t)sb);
                float sc = jy_f16_to_f32((uint16_t)(ss[si] & 0xFFFF));
                const uint8_t *wb = wr + (size_t)(b * 16);
                const int8_t *xb = xt + (size_t)(b * 32);
                int32_t lane[4] = {0, 0, 0, 0};
                for (int c = 0; c < 16; c++) {
                    int ln = c / 4;
                    int lo = JY_TABLO[wb[c] & 15];
                    int hi = JY_TABLO[(wb[c] >> 4) & 15];
                    lane[ln] += lo * xb[c] + hi * xb[16 + c];
                }
                int64_t slot = (b < 4 * qn) ? (b % 4) : 0;
                for (int ln = 0; ln < 4; ln++) {
                    acc[slot * 4 + ln] += (float)lane[ln] * sc;
                }
            }
            float v[4];
            for (int ln = 0; ln < 4; ln++) {
                v[ln] = (acc[0 * 4 + ln] + acc[1 * 4 + ln]) + (acc[2 * 4 + ln] + acc[3 * 4 + ln]);
            }
            float tot = (v[0] + v[1]) + (v[2] + v[3]);
            ys[y_off + (size_t)(t * rr + r)] = (int64_t)jy_sat_i32(tot);
        }
    }
    free(acc);
}

static void op_quant_i8(const float *x, int64_t x_off, int8_t *xq, float *xsc, int64_t xsc_off, int64_t n) {
    float mx = 0.0f;
    for (int64_t i = 0; i < n; i++) {
        float a = fabsf(x[x_off + i]);
        if (a > mx) mx = a;
    }
    float sc = (mx > 0.0f) ? (mx / 127.0f) : 1.0f;
    float inv = (mx > 0.0f) ? (127.0f / mx) : 0.0f;
    xsc[xsc_off] = sc;
    for (int64_t i = 0; i < n; i++) {
        float v = x[x_off + i] * inv;
        int q = (int)nearbyintf(v);
        if (q < -127) q = -127;
        if (q > 127) q = 127;
        xq[i] = (int8_t)q;
    }
}

static void op_quant_i8_g64(const float *x, int64_t x_off, int8_t *xq, float *xsc, int64_t tok_idx, int64_t n) {
    if (n < 64 || (n % 64) != 0) {
        op_quant_i8(x, x_off, xq, xsc, tok_idx, n);
        return;
    }
    int64_t ng = n / 64;
    for (int64_t g = 0; g < ng; g++) {
        int64_t base = x_off + g * 64;
        float mx = 0.0f;
        for (int k = 0; k < 64; k++) {
            float a = fabsf(x[base + k]);
            if (a > mx) mx = a;
        }
        float sc = (mx > 0.0f) ? (mx / 127.0f) : 1.0f;
        float inv = (mx > 0.0f) ? (127.0f / mx) : 0.0f;
        xsc[tok_idx * ng + g] = sc;
        for (int k = 0; k < 64; k++) {
            float v = x[base + k] * inv;
            if (v > 127.0f) v = 127.0f;
            if (v < -127.0f) v = -127.0f;
            xq[g * 64 + k] = (int8_t)nearbyintf(v);
        }
    }
}

static void op_lin_p8_g64(
    const uint8_t *p8, int64_t w_off, int64_t s_off,
    const int8_t *xq, const float *xsc, float *y, int64_t y_off,
    int64_t R, int64_t K, int64_t B, bool row_mode
) {
    int64_t ng = K / 64;
    for (int64_t t = 0; t < B; t++) {
        const int8_t *xt = xq + t * K;
        for (int64_t r = 0; r < R; r++) {
            const uint8_t *rb = p8 + w_off + r * K;
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float wsc_row = row_mode ? jy_f16_to_f32(read_u16_le(p8 + s_off + r * 2)) : 0.0f;
            for (int64_t g = 0; g < ng; g++) {
                float wsc = row_mode ? wsc_row : jy_f16_to_f32(read_u16_le(p8 + s_off + (r * ng + g) * 2));
                int32_t lanes[4] = {0, 0, 0, 0};
                const int8_t *gb_w = (const int8_t *)(rb + g * 64);
                const int8_t *gb_x = xt + g * 64;
                for (int c = 0; c < 4; c++) {
                    const int8_t *cw = gb_w + c * 16;
                    const int8_t *cx = gb_x + c * 16;
                    for (int ln = 0; ln < 4; ln++) {
                        int lb = ln * 4;
                        lanes[ln] += (int32_t)cw[lb] * cx[lb] + (int32_t)cw[lb + 1] * cx[lb + 1]
                                   + (int32_t)cw[lb + 2] * cx[lb + 2] + (int32_t)cw[lb + 3] * cx[lb + 3];
                    }
                }
                float sc = xsc[t * ng + g] * wsc;
                for (int ln = 0; ln < 4; ln++) {
                    acc[ln] = fmaf((float)lanes[ln], sc, acc[ln]);
                }
            }
            float p0 = acc[0] + acc[1];
            float p1 = acc[2] + acc[3];
            y[y_off + t * R + r] = p0 + p1;
        }
    }
}

static void op_lin_p8_fast(
    const uint8_t *p8, int64_t w_off, int64_t s_off,
    const int8_t *xq, const float *xsc, float *y, int64_t y_off,
    int64_t R, int64_t K, int64_t B, bool row_mode
) {
    for (int64_t t = 0; t < B; t++) {
        const int8_t *xt = xq + t * K;
        float xs = xsc[t];
        for (int64_t r = 0; r < R; r++) {
            const int8_t *rb = (const int8_t *)(p8 + w_off + r * K);
            if (row_mode) {
                float ws = jy_f16_to_f32(read_u16_le(p8 + s_off + r * 2));
                int32_t acc = 0;
                for (int64_t k = 0; k < K; k++) acc += (int32_t)rb[k] * xt[k];
                float sc = ws * xs;
                y[y_off + t * R + r] = (float)acc * sc;
            } else {
                int64_t ng = K / 64;
                float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                const uint8_t *sb = p8 + s_off + r * ng * 2;
                for (int64_t g = 0; g < ng; g++) {
                    float ws = jy_f16_to_f32(read_u16_le(sb + g * 2));
                    int32_t lanes[4] = {0, 0, 0, 0};
                    const int8_t *gb_w = rb + g * 64;
                    const int8_t *gb_x = xt + g * 64;
                    for (int c = 0; c < 4; c++) {
                        const int8_t *cw = gb_w + c * 16;
                        const int8_t *cx = gb_x + c * 16;
                        for (int ln = 0; ln < 4; ln++) {
                            int lb = ln * 4;
                            lanes[ln] += (int32_t)cw[lb] * cx[lb] + (int32_t)cw[lb + 1] * cx[lb + 1]
                                       + (int32_t)cw[lb + 2] * cx[lb + 2] + (int32_t)cw[lb + 3] * cx[lb + 3];
                        }
                    }
                    for (int ln = 0; ln < 4; ln++) {
                        acc[ln] = fmaf((float)lanes[ln], ws, acc[ln]);
                    }
                }
                float p0 = acc[0] + acc[1];
                float p1 = acc[2] + acc[3];
                y[y_off + t * R + r] = (p0 + p1) * xs;
            }
        }
    }
}

/* ---------------- VM Execution ---------------- */
typedef struct {
    bool is_flt;
    double key_f;
    int64_t key_i;
    int64_t idx;
    int64_t raw;
} TopkItem;

static int cmp_topk_f(const void *a, const void *b) {
    const TopkItem *x = a, *y = b;
    if (x->key_f > y->key_f) return -1;
    if (x->key_f < y->key_f) return 1;
    return (x->idx < y->idx) ? -1 : (x->idx > y->idx);
}

static int cmp_topk_i(const void *a, const void *b) {
    const TopkItem *x = a, *y = b;
    if (x->key_i > y->key_i) return -1;
    if (x->key_i < y->key_i) return 1;
    return (x->idx < y->idx) ? -1 : (x->idx > y->idx);
}

static void vm_print_val(Val v) {
    if (v.kind == VAL_INT) {
        printf("%" PRId64 "\n", v.i);
    } else if (v.kind == VAL_FLT) {
        printf("%.6f\n", v.f);
    } else if (v.kind == VAL_VEC) {
        putchar('[');
        for (size_t i = 0; i < v.v->len; i++) {
            if (i) fputs(", ", stdout);
            if (v.v->data[i].kind == VAL_INT) printf("%" PRId64, v.v->data[i].i);
            else if (v.v->data[i].kind == VAL_FLT) printf("%.6f", v.v->data[i].f);
            else fputs("[...]", stdout);
        }
        puts("]");
    }
}

static void vm_prezero_globals(VM *vm, size_t start_pc) {
    Prog *pr = vm->pr;
    size_t n = pr->code_len;
    bool *in_fn = xcalloc(n + 1, sizeof(bool));
    for (size_t i = 0; i < pr->func_len; i++) {
        size_t entry = pr->funcs[i].entry;
        if (entry > 0 && entry <= n && pr->code[entry - 1].op == OP_JMP) {
            size_t end = (size_t)pr->code[entry - 1].ival;
            if (end > entry && end <= n) {
                for (size_t k = entry - 1; k < end; k++) in_fn[k] = true;
            }
        }
    }
    for (size_t i = start_pc; i < n; i++) {
        if (!in_fn[i] && pr->code[i].op == OP_STORE) {
            if (!env_find(&vm->glob, pr->code[i].s0)) {
                env_set(&vm->glob, pr->code[i].s0, val_int(0));
            }
        }
    }
    free(in_fn);
}

static void vm_exec_builtin(VM *vm, const char *name, Val *args, int nargs) {
    if (strcmp(name, "sum") == 0 && nargs == 1 && args[0].kind == VAL_VEC) {
        bool any_flt = false;
        int64_t si = 0; double sd = 0.0;
        for (size_t i = 0; i < args[0].v->len; i++) {
            Val e = args[0].v->data[i];
            if (e.kind == VAL_FLT) {
                if (!any_flt) { sd = (double)si; any_flt = true; }
                sd += e.f;
            } else if (e.kind == VAL_INT) {
                if (any_flt) sd += (double)e.i;
                else si += e.i;
            } else die(2, "sum: expected numeric vector");
        }
        vm_push(vm, any_flt ? val_flt(sd) : val_int(si));
    } else if (strcmp(name, "dot") == 0 && nargs == 2 && args[0].kind == VAL_VEC && args[1].kind == VAL_VEC) {
        if (args[0].v->len != args[1].v->len) die(2, "vector length mismatch");
        bool any_flt = false;
        int64_t si = 0; double sd = 0.0;
        for (size_t i = 0; i < args[0].v->len; i++) {
            Val p = scalar_op(OP_MUL, args[0].v->data[i], args[1].v->data[i]);
            if (p.kind == VAL_FLT) {
                if (!any_flt) { sd = (double)si; any_flt = true; }
                sd += p.f;
            } else {
                if (any_flt) sd += (double)p.i;
                else si += p.i;
            }
        }
        vm_push(vm, any_flt ? val_flt(sd) : val_int(si));
    } else if (strcmp(name, "len") == 0 && nargs == 1 && args[0].kind == VAL_VEC) {
        vm_push(vm, val_int((int64_t)args[0].v->len));
    } else if (strcmp(name, "int") == 0 && nargs == 1) {
        vm_push(vm, val_int(args[0].kind == VAL_INT ? args[0].i : (int64_t)val_as_dbl(args[0])));
    } else if (strcmp(name, "float") == 0 && nargs == 1) {
        vm_push(vm, val_flt(val_as_dbl(args[0])));
    } else {
        die(2, "built-in '%s' is unsupported or called with wrong argument count (%d)", name, nargs);
    }
}

static void vm_exec_load(VM *vm, const Instr *ins) {
    if (!jy_is_hex64(ins->s1)) die(2, "load: hash must be 64 lowercase hex sha256 digits");
    for (size_t i = 0; i < ins->n_names; i++) {
        for (size_t j = i + 1; j < ins->n_names; j++) {
            if (strcmp(ins->names[i], ins->names[j]) == 0) die(2, "load: duplicate target buffer");
        }
    }
    size_t *sizes = xcalloc(ins->n_names, sizeof(size_t));
    ArrayBuf **dsts = xcalloc(ins->n_names, sizeof(ArrayBuf *));
    size_t total = 0;
    for (size_t i = 0; i < ins->n_names; i++) {
        ArrayBuf *a = vm_find_arr(vm, ins->names[i]);
        if (!a || a->kind == ARR_I8 || a->kind == ARR_F32) die(2, "load: invalid target '%s'", ins->names[i]);
        dsts[i] = a;
        if (a->kind == ARR_PAK || a->kind == ARR_PAK8) sizes[i] = a->nbytes;
        else if (a->kind == ARR_HALF) sizes[i] = (size_t)a->len * 2;
        else sizes[i] = (size_t)a->len * 4;
        total += sizes[i];
    }
    FILE *f = fopen(ins->s0, "rb");
    if (!f) die(4, "load: cannot open file: %s", ins->s0);
    uint8_t *buf = xmalloc(total + 1);
    size_t got = 0;
    while (got < total + 1) {
        size_t r = fread(buf + got, 1, (total + 1) - got, f);
        if (r == 0) break;
        got += r;
    }
    fclose(f);
    if (got != total) die(5, "load: size mismatch (%zu != %zu)", got, total);
    char hex[65];
    jy_sha256_hex(buf, total, hex);
    if (strcmp(hex, ins->s1) != 0) die(6, "load: sha256 mismatch");

    size_t off = 0;
    for (size_t i = 0; i < ins->n_names; i++) {
        if (dsts[i]->kind == ARR_PAK) {
            for (size_t k = 0; k < sizes[i]; k++) {
                uint8_t b = buf[off + k];
                if ((b & 15) == 15 || (b >> 4) == 15) die(7, "load: packed payload contains reserved code 15");
            }
        }
        off += sizes[i];
    }
    off = 0;
    for (size_t i = 0; i < ins->n_names; i++) {
        ArrayBuf *a = dsts[i];
        if (a->kind == ARR_PAK || a->kind == ARR_PAK8) {
            memcpy(a->data, buf + off, sizes[i]);
        } else if (a->kind == ARR_HALF) {
            uint16_t *hd = a->data;
            for (int64_t k = 0; k < a->len; k++) hd[k] = read_u16_le(buf + off + (size_t)k * 2);
        } else {
            int64_t *id = a->data;
            for (int64_t k = 0; k < a->len; k++) {
                int32_t sv = (int32_t)read_u32_le(buf + off + (size_t)k * 4);
                id[k] = (int64_t)sv;
            }
        }
        off += sizes[i];
    }
    free(buf);
    free(sizes);
    free(dsts);
}

typedef struct {
    const int8_t *a;
    const int8_t *b;
    size_t len;
    int64_t sum;
} JyDotWorker;

static void *jy_dot_i8_worker(void *arg) {
    JyDotWorker *w = (JyDotWorker *)arg;
    int64_t acc = 0;
    for (size_t i = 0; i < w->len; i++) {
        acc += (int64_t)w->a[i] * (int64_t)w->b[i];
    }
    w->sum = acc;
    return NULL;
}

static int64_t jy_dot_i8_mt_run(const int8_t *a, const int8_t *b, size_t n, int threads) {
    if (threads < 1) threads = 1;
    if (threads > 16) threads = 16;
    if (threads == 1 || n < 4096) {
        int64_t acc = 0;
        for (size_t i = 0; i < n; i++) acc += (int64_t)a[i] * (int64_t)b[i];
        return acc;
    }
    pthread_t th[16];
    JyDotWorker ws[16];
    size_t chunk = (n + (size_t)threads - 1) / (size_t)threads;
    int used = 0;
    for (int t = 0; t < threads; t++) {
        size_t s = (size_t)t * chunk;
        if (s >= n) break;
        size_t len = (s + chunk <= n) ? chunk : (n - s);
        ws[used].a = a + s;
        ws[used].b = b + s;
        ws[used].len = len;
        ws[used].sum = 0;
        if (pthread_create(&th[used], NULL, jy_dot_i8_worker, &ws[used]) != 0) {
            int64_t total = 0;
            for (int k = 0; k < used; k++) {
                pthread_join(th[k], NULL);
                total += ws[k].sum;
            }
            for (size_t r = s; r < n; r++) total += (int64_t)a[r] * (int64_t)b[r];
            return total;
        }
        used++;
    }
    int64_t total = 0;
    for (int t = 0; t < used; t++) {
        pthread_join(th[t], NULL);
        total += ws[t].sum;
    }
    return total;
}

static void vm_exec_tr_op(VM *vm, const Instr *ins) {
    const char *op = ins->s0;
    int64_t vals[8] = {0};
    for (int i = (int)ins->n_arg - 1; i >= 0; i--) {
        vals[i] = val_as_i64(vm_pop(vm));
    }
    if (strcmp(op, "quality") == 0) {
        const char *m = ins->s1;
        if (strcmp(m, "lossless") == 0) vm->quality = 1;
        else if (strcmp(m, "fast") == 0) vm->quality = 0;
        else die(1, "quality: invalid mode '%s' (expected 'lossless' or 'fast')", m);
    } else if (strcmp(op, "read_bin") == 0 || strcmp(op, "read_bin_sha") == 0) {
        bool is_sha = (strcmp(op, "read_bin_sha") == 0);
        int rc_open = is_sha ? 4 : 2;
        int rc_short = is_sha ? 5 : 2;
        int64_t n_b = vals[0], off_b = vals[1];
        if (n_b < 0 || off_b < 0) die(rc_open, "%s: negative size or offset", op);
        const char *sha_exp = NULL;
        if (is_sha) {
            sha_exp = ins->names[1];
            if (!jy_is_hex64(sha_exp)) die(4, "read_bin_sha: hash must be 64 lowercase hex sha256 digits");
        }
        ArrayBuf *a = vm_find_arr(vm, ins->names[0]);
        if (!a) die(rc_open, "%s: unknown buffer '%s'", op, ins->names[0]);
        uint8_t *tmp = xmalloc((size_t)n_b);
        read_exact_at(ins->s1, tmp, (size_t)n_b, off_b, rc_open, rc_short);
        if (is_sha) {
            char hex[65];
            jy_sha256_hex(tmp, (size_t)n_b, hex);
            if (strcmp(hex, sha_exp) != 0) {
                free(tmp);
                die(6, "read_bin_sha: sha256 mismatch");
            }
        }
        if (a->kind == ARR_PAK8) {
            if ((size_t)n_b > a->nbytes) { free(tmp); die(2, "%s: out of bounds", op); }
            memcpy(a->data, tmp, (size_t)n_b);
        } else if (a->kind == ARR_F32) {
            if ((n_b % 4) != 0 || (n_b / 4) > a->len) { free(tmp); die(2, "%s: f32 out of bounds", op); }
            memcpy(a->data, tmp, (size_t)n_b);
        } else if (a->kind == ARR_I8) {
            if (n_b > a->len) { free(tmp); die(2, "%s: int8 out of bounds", op); }
            int8_t *d = a->data;
            for (int64_t i = 0; i < n_b; i++) d[i] = (int8_t)tmp[i];
        } else if (a->kind == ARR_HALF) {
            if ((n_b % 2) != 0 || (n_b / 2) > a->len) { free(tmp); die(2, "%s: half out of bounds", op); }
            memcpy(a->data, tmp, (size_t)n_b);
        } else if (a->kind == ARR_I64) {
            if (is_sha) {
                if ((n_b % 4) != 0 || (n_b / 4) > a->len) { free(tmp); die(2, "%s: array out of bounds", op); }
                int64_t *d = a->data;
                for (int64_t i = 0; i < n_b / 4; i++) d[i] = (int64_t)(int32_t)read_u32_le(tmp + i * 4);
            } else {
                if ((n_b % 8) != 0 || (n_b / 8) > a->len) { free(tmp); die(2, "%s: array out of bounds", op); }
                memcpy(a->data, tmp, (size_t)n_b);
            }
        } else {
            free(tmp);
            die(2, "%s: unsupported buffer kind", op);
        }
        free(tmp);
    } else if (strcmp(op, "write_bin") == 0) {
        int64_t n_b = vals[0];
        if (n_b < 0) die(2, "write_bin: negative size");
        ArrayBuf *a = vm_find_arr(vm, ins->names[0]);
        if (!a) die(2, "write_bin: unknown buffer '%s'", ins->names[0]);
        if ((size_t)n_b > a->nbytes) die(2, "write_bin: out of bounds");
        write_all_file(ins->s1, (const uint8_t *)a->data, (size_t)n_b);
    } else if (strcmp(op, "embed8") == 0) {
        ArrayBuf *w = vm_req_arr(vm, ins->names[0], ARR_PAK8, "embed8");
        ArrayBuf *x = vm_req_arr(vm, ins->names[1], ARR_F32, "embed8");
        int64_t tok = vals[0], w_off = vals[1], s_off = vals[2], d = vals[3], mod = vals[4];
        const uint8_t *p8 = w->data;
        float *xf = x->data;
        int64_t base = w_off + tok * d;
        if (mod == 1) {
            float sc = jy_f16_to_f32(read_u16_le(p8 + s_off + tok * 2));
            for (int64_t i = 0; i < d; i++) xf[i] = (float)((int8_t)p8[base + i]) * sc;
        } else {
            int64_t ng = d / 64;
            const uint8_t *sb = p8 + s_off + tok * ng * 2;
            for (int64_t g = 0; g < ng; g++) {
                float sc = jy_f16_to_f32(read_u16_le(sb + g * 2));
                for (int k = 0; k < 64; k++) xf[g * 64 + k] = (float)((int8_t)p8[base + g * 64 + k]) * sc;
            }
        }
    } else if (strcmp(op, "rmsnorm") == 0 || strcmp(op, "rmsnorm_e") == 0) {
        ArrayBuf *xa = vm_req_arr(vm, ins->names[0], ARR_F32, op);
        ArrayBuf *wa = vm_req_arr(vm, ins->names[1], ARR_PAK8, op);
        ArrayBuf *oa = vm_req_arr(vm, ins->names[2], ARR_F32, op);
        int64_t x_off = vals[0], w_off = vals[1], o_off = vals[2], n = vals[3];
        double eps = (strcmp(op, "rmsnorm_e") == 0) ? ((double)vals[4] * 1e-6) : 1e-5;
        const float *x = xa->data;
        const uint8_t *p8 = wa->data;
        float *o = oa->data;
        double s2 = 0.0;
        for (int64_t i = 0; i < n; i++) {
            double v = (double)x[x_off + i];
            s2 += v * v;
        }
        double inv = 1.0 / sqrt(s2 / (double)n + eps);
        for (int64_t i = 0; i < n; i++) {
            float wf;
            memcpy(&wf, p8 + w_off + i * 4, 4);
            o[o_off + i] = jy_f32_round((double)x[x_off + i] * inv * (double)wf);
        }
    } else if (strcmp(op, "quant8") == 0) {
        ArrayBuf *xa = vm_req_arr(vm, ins->names[0], ARR_F32, "quant8");
        ArrayBuf *xqa = vm_req_arr(vm, ins->names[1], ARR_I8, "quant8");
        ArrayBuf *xsa = vm_req_arr(vm, ins->names[2], ARR_F32, "quant8");
        int64_t x_off = vals[0], n = vals[1], B = vals[2];
        for (int64_t t = 0; t < B; t++) {
            int8_t *dst = (int8_t *)xqa->data + t * n;
            if (vm->quality == 1 && n >= 64 && (n % 64) == 0) {
                op_quant_i8_g64((const float *)xa->data, x_off + t * n, dst, (float *)xsa->data, t, n);
            } else {
                op_quant_i8((const float *)xa->data, x_off + t * n, dst, (float *)xsa->data, t, n);
            }
        }
    } else if (strcmp(op, "lin8") == 0) {
        ArrayBuf *wa = vm_req_arr(vm, ins->names[0], ARR_PAK8, "lin8");
        ArrayBuf *xqa = vm_req_arr(vm, ins->names[1], ARR_I8, "lin8");
        ArrayBuf *xsa = vm_req_arr(vm, ins->names[2], ARR_F32, "lin8");
        ArrayBuf *ya = vm_req_arr(vm, ins->names[3], ARR_F32, "lin8");
        int64_t w_off = vals[0], s_off = vals[1], y_off = vals[2];
        int64_t R = vals[3], K = vals[4], B = vals[5], mod = vals[6];
        if (vm->quality == 1 && K >= 64 && (K % 64) == 0) {
            op_lin_p8_g64(wa->data, w_off, s_off, xqa->data, xsa->data, ya->data, y_off, R, K, B, mod == 1);
        } else {
            op_lin_p8_fast(wa->data, w_off, s_off, xqa->data, xsa->data, ya->data, y_off, R, K, B, mod == 1);
        }
    } else if (strcmp(op, "rope") == 0) {
        ArrayBuf *qka = vm_req_arr(vm, ins->names[0], ARR_F32, "rope");
        ArrayBuf *ca = vm_req_arr(vm, ins->names[1], ARR_F32, "rope");
        ArrayBuf *sa = vm_req_arr(vm, ins->names[2], ARR_F32, "rope");
        int64_t qk_off = vals[0], pos = vals[1], n_h = vals[2], hd = vals[3];
        int64_t half = hd / 2, cb = pos * half;
        float *qk = qka->data; const float *cs = ca->data, *sn = sa->data;
        for (int64_t h = 0; h < n_h; h++) {
            int64_t hb = qk_off + h * hd;
            for (int64_t k = 0; k < half; k++) {
                double x0 = qk[hb + 2 * k], x1 = qk[hb + 2 * k + 1];
                double c = cs[cb + k], s = sn[cb + k];
                qk[hb + 2 * k] = (float)(x0 * c - x1 * s);
                qk[hb + 2 * k + 1] = (float)(x0 * s + x1 * c);
            }
        }
    } else if (strcmp(op, "kv_write") == 0) {
        ArrayBuf *ka = vm_req_arr(vm, ins->names[0], ARR_F32, "kv_write");
        ArrayBuf *va = vm_req_arr(vm, ins->names[1], ARR_F32, "kv_write");
        ArrayBuf *kca = vm_req_arr(vm, ins->names[2], ARR_F32, "kv_write");
        ArrayBuf *vca = vm_req_arr(vm, ins->names[3], ARR_F32, "kv_write");
        int64_t layer = vals[0], pos = vals[1], max_ctx = vals[2], kv_dim = vals[3];
        int64_t off = (layer * max_ctx + pos) * kv_dim;
        memcpy((float *)kca->data + off, ka->data, (size_t)kv_dim * 4);
        memcpy((float *)vca->data + off, va->data, (size_t)kv_dim * 4);
    } else if (strcmp(op, "gqa") == 0) {
        ArrayBuf *qa = vm_req_arr(vm, ins->names[0], ARR_F32, "gqa");
        ArrayBuf *kca = vm_req_arr(vm, ins->names[1], ARR_F32, "gqa");
        ArrayBuf *vca = vm_req_arr(vm, ins->names[2], ARR_F32, "gqa");
        ArrayBuf *oa = vm_req_arr(vm, ins->names[3], ARR_F32, "gqa");
        ArrayBuf *atta = vm_req_arr(vm, ins->names[4], ARR_F32, "gqa");
        int64_t layer = vals[0], pos = vals[1], max_ctx = vals[2], n_h = vals[3], n_kv = vals[4], hd = vals[5];
        int64_t kv_dim = n_kv * hd, grp = n_h / n_kv;
        double inv_sqrt = 1.0 / sqrt((double)hd);
        int64_t lbase = layer * max_ctx * kv_dim;
        const float *q = qa->data, *kc = kca->data, *vc = vca->data;
        float *o = oa->data, *att = atta->data;
        for (int64_t h = 0; h < n_h; h++) {
            int64_t kvh = h / grp, qb = h * hd;
            double mx = -1e30;
            for (int64_t t = 0; t <= pos; t++) {
                int64_t kb = lbase + t * kv_dim + kvh * hd;
                double dot = 0.0;
                for (int64_t i = 0; i < hd; i++) dot += (double)q[qb + i] * (double)kc[kb + i];
                double sc = dot * inv_sqrt;
                att[t] = (float)sc;
                if (sc > mx) mx = sc;
            }
            double sm = 0.0;
            for (int64_t t = 0; t <= pos; t++) {
                double d = (double)att[t] - mx;
                if (d < -88.0) d = -88.0;
                if (d > 88.0) d = 88.0;
                double e = exp(d);
                att[t] = (float)e;
                sm += e;
            }
            double inv = 1.0 / sm;
            int64_t ob = h * hd;
            for (int64_t i = 0; i < hd; i++) o[ob + i] = 0.0f;
            for (int64_t t = 0; t <= pos; t++) {
                double w = (double)att[t] * inv;
                int64_t vb = lbase + t * kv_dim + kvh * hd;
                for (int64_t i = 0; i < hd; i++) o[ob + i] = (float)((double)o[ob + i] + w * (double)vc[vb + i]);
            }
        }
    } else if (strcmp(op, "silu_mul") == 0) {
        ArrayBuf *ga = vm_req_arr(vm, ins->names[0], ARR_F32, "silu_mul");
        ArrayBuf *ua = vm_req_arr(vm, ins->names[1], ARR_F32, "silu_mul");
        int64_t n = vals[0];
        if (n < 0 || n > ga->len || n > ua->len) die(2, "silu_mul: out of bounds");
        float *g = ga->data; const float *u = ua->data;
        for (int64_t i = 0; i < n; i++) {
            double gv = (double)g[i];
            double cl = gv < -88.0 ? -88.0 : (gv > 88.0 ? 88.0 : gv);
            g[i] = (float)((gv / (1.0 + exp(-cl))) * (double)u[i]);
        }
    } else if (strcmp(op, "softmax") == 0) {
        ArrayBuf *xa = vm_req_arr(vm, ins->names[0], ARR_F32, "softmax");
        ArrayBuf *oa = vm_req_arr(vm, ins->names[1], ARR_F32, "softmax");
        int64_t n = vals[0];
        if (n < 0 || n > xa->len || n > oa->len) die(2, "softmax: out of bounds");
        const float *x = xa->data; float *o = oa->data;
        float mx = x[0];
        for (int64_t i = 1; i < n; i++) if (x[i] > mx) mx = x[i];
        double sm = 0.0;
        double *ex = xmalloc((size_t)n * sizeof(double));
        for (int64_t i = 0; i < n; i++) {
            double d = (double)(x[i] - mx);
            if (d < -88.0) d = -88.0;
            if (d > 88.0) d = 88.0;
            ex[i] = exp(d);
            sm += ex[i];
        }
        for (int64_t i = 0; i < n; i++) o[i] = (float)(ex[i] / sm);
        free(ex);
    } else if (strcmp(op, "add_f") == 0) {
        ArrayBuf *aa = vm_req_arr(vm, ins->names[0], ARR_F32, "add_f");
        ArrayBuf *ba = vm_req_arr(vm, ins->names[1], ARR_F32, "add_f");
        int64_t n = vals[0];
        if (n < 0 || n > aa->len || n > ba->len) die(2, "add_f: out of bounds");
        float *a = aa->data; const float *b = ba->data;
        for (int64_t i = 0; i < n; i++) a[i] = a[i] + b[i];
    } else if (strcmp(op, "topk_f") == 0) {
        ArrayBuf *sa = vm_req_arr(vm, ins->names[0], ARR_F32, "topk_f");
        ArrayBuf *ia = vm_req_arr(vm, ins->names[1], ARR_I64, "topk_f");
        ArrayBuf *va = vm_req_arr(vm, ins->names[2], ARR_F32, "topk_f");
        int64_t n = vals[0], k = vals[1];
        if (sa == va) die(2, "topk_f: score and value buffers must be distinct");
        if (n <= 0 || n > sa->len || k <= 0 || k > 32 || k > n || k > ia->len || k > va->len) {
            die(2, "topk_f: out of bounds");
        }
        const float *sc = sa->data;
        int64_t *ix = ia->data;
        float *vo = va->data;
        TopkItem *it = xmalloc((size_t)n * sizeof(TopkItem));
        for (int64_t i = 0; i < n; i++) {
            if (!isfinite(sc[i])) { free(it); die(2, "topk_f: non-finite value"); }
            it[i] = (TopkItem){true, (double)sc[i], 0, i, 0};
        }
        qsort(it, (size_t)n, sizeof(TopkItem), cmp_topk_f);
        for (int64_t j = 0; j < k; j++) {
            ix[j] = it[j].idx;
            vo[j] = (float)it[j].key_f;
        }
        free(it);
    } else if (strcmp(op, "u8_write") == 0) {
        ArrayBuf *p = vm_req_arr(vm, ins->names[0], ARR_PAK8, "u8_write");
        int64_t bo = vals[0];
        if (bo < 0 || (size_t)bo >= p->nbytes) die(2, "u8_write: out of bounds");
        ((uint8_t *)p->data)[bo] = (uint8_t)(vals[1] & 0xFF);
    } else if (strcmp(op, "u32_write") == 0) {
        ArrayBuf *p = vm_req_arr(vm, ins->names[0], ARR_PAK8, "u32_write");
        int64_t bo = vals[0];
        if (bo < 0 || (size_t)bo + 4 > p->nbytes) die(2, "u32_write: out of bounds");
        write_u32_le((uint8_t *)p->data + bo, (uint32_t)(vals[1] & 0xFFFFFFFFULL));
    } else if (strcmp(op, "u64_write") == 0) {
        ArrayBuf *p = vm_req_arr(vm, ins->names[0], ARR_PAK8, "u64_write");
        int64_t bo = vals[0];
        if (bo < 0 || (size_t)bo + 8 > p->nbytes) die(2, "u64_write: out of bounds");
        write_u64_le((uint8_t *)p->data + bo, (uint64_t)vals[1]);
    } else if (strcmp(op, "buf_copy") == 0) {
        ArrayBuf *dst = vm_req_arr(vm, ins->names[0], ARR_PAK8, "buf_copy");
        ArrayBuf *src = vm_req_arr(vm, ins->names[1], ARR_PAK8, "buf_copy");
        int64_t doff = vals[0], soff = vals[1], n = vals[2];
        if (doff < 0 || soff < 0 || n < 0 || (size_t)(doff + n) > dst->nbytes || (size_t)(soff + n) > src->nbytes) {
            die(2, "buf_copy: out of bounds");
        }
        if (n > 0) memmove((uint8_t *)dst->data + doff, (const uint8_t *)src->data + soff, (size_t)n);
    } else if (strcmp(op, "buf_fill") == 0) {
        ArrayBuf *dst = vm_req_arr(vm, ins->names[0], ARR_PAK8, "buf_fill");
        int64_t off = vals[0], n = vals[1], val = vals[2];
        if (off < 0 || n < 0 || (size_t)(off + n) > dst->nbytes) die(2, "buf_fill: out of bounds");
        if (n > 0) memset((uint8_t *)dst->data + off, (int)(val & 0xFF), (size_t)n);
    } else if (strcmp(op, "chmod_exec") == 0) {
        ArrayBuf *pbuf = vm_req_arr(vm, ins->names[0], ARR_PAK8, "chmod_exec");
        int64_t plen = vals[0];
        if (plen < 0 || plen > 4095 || (size_t)plen > pbuf->nbytes) die(2, "chmod_exec: out of bounds");
        char path[4096];
        memcpy(path, pbuf->data, (size_t)plen);
        path[plen] = '\0';
        chmod(path, 0755);
    } else {
        die(2, "unknown TR_OP: %s", op);
    }
    vm_bump(vm, op);
}

static void vm_run_from(VM *vm, size_t start_pc) {
    Prog *pr = vm->pr;
    vm->pc = start_pc;
    vm_prezero_globals(vm, start_pc);
    while (vm->pc < pr->code_len) {
        Instr *ins = &pr->code[vm->pc++];
        switch (ins->op) {
            case OP_PUSH: {
                if (!ins->is_flt && pr->code_len - vm->pc >= 2) {
                    Instr *second = &pr->code[vm->pc];
                    Instr *arith = &pr->code[vm->pc + 1];
                    int64_t ri;
                    if (second->op == OP_PUSH && !second->is_flt &&
                        scalar_int_op(arith->op, ins->ival, second->ival, &ri)) {
                        vm_push(vm, val_int(ri));
                        vm->pc += 2;
                        break;
                    }
                    if (second->op == OP_LOAD) {
                        VarEntry *ve = vm_cached_load(vm, second);
                        if (ve && ve->val.kind == VAL_INT &&
                            scalar_int_op(arith->op, ins->ival, ve->val.i, &ri)) {
                            vm_push(vm, val_int(ri));
                            vm->pc += 2;
                            break;
                        }
                    }
                }
                vm_push(vm, ins->is_flt ? val_flt(ins->fval) : val_int(ins->ival));
                break;
            }
            case OP_LOAD: {
                VarEntry *ve = vm_cached_load(vm, ins);
                if (!ve) die(2, "undefined variable '%s'", ins->s0);
                /* Fuse integer LOAD/constant/load pairs without changing
                   bytecode.  Other value types retain the generic path. */
                if (pr->code_len - vm->pc >= 2) {
                    Instr *second = &pr->code[vm->pc];
                    Instr *arith = &pr->code[vm->pc + 1];
                    int64_t ri;
                    if (second->op == OP_LOAD && ve->val.kind == VAL_INT) {
                        VarEntry *ve2 = vm_cached_load(vm, second);
                        if (ve2 && ve2->val.kind == VAL_INT &&
                            scalar_int_op(arith->op, ve->val.i, ve2->val.i, &ri)) {
                            vm_push(vm, val_int(ri));
                            vm->pc += 2;
                            break;
                        }
                    }
                    if (second->op == OP_PUSH && !second->is_flt && ve->val.kind == VAL_INT &&
                        scalar_int_op(arith->op, ve->val.i, second->ival, &ri)) {
                        vm_push(vm, val_int(ri));
                        vm->pc += 2;
                        break;
                    }
                }
                Val v = ve->val;
                vm_push(vm, v.kind == VAL_VEC ? val_retain(v) : v);
                break;
            }
            case OP_STORE: {
                Val v = vm_pop(vm);
                vm_cached_store(vm, ins, v);
                if (v.kind == VAL_VEC) val_release(v);
                break;
            }
            case OP_ADD: case OP_SUB: case OP_MUL: case OP_DIV:
            case OP_MOD: case OP_SHL: case OP_SHR: case OP_BAND: case OP_BXOR: case OP_BOR: {
                Val b = vm_pop(vm), a = vm_pop(vm);
                int64_t ri;
                if (a.kind == VAL_INT && b.kind == VAL_INT &&
                    scalar_int_op(ins->op, a.i, b.i, &ri)) {
                    vm_push(vm, val_int(ri));
                } else {
                    Val r = bc_op(ins->op, a, b);
                    if (a.kind == VAL_VEC) val_release(a);
                    if (b.kind == VAL_VEC) val_release(b);
                    vm_push(vm, r);
                }
                break;
            }
            case OP_POP: {
                Val v = vm_pop(vm);
                val_release(v);
                break;
            }
            case OP_STR_EQ: {
                int64_t ln = val_as_i64(vm_pop(vm));
                int64_t off = val_as_i64(vm_pop(vm));
                ArrayBuf *p = vm_req_arr(vm, ins->s0, ARR_PAK8, "str_eq");
                size_t slen = strlen(ins->s1);
                if (off < 0 || ln < 0 || (size_t)(off + ln) > p->nbytes) die(2, "str_eq: out of bounds");
                int64_t eq = ((size_t)ln == slen && memcmp((const uint8_t *)p->data + off, ins->s1, slen) == 0) ? 1 : 0;
                vm_push(vm, val_int(eq));
                break;
            }
            case OP_STR_PUT: {
                int64_t off = val_as_i64(vm_pop(vm));
                ArrayBuf *p = vm_req_arr(vm, ins->s0, ARR_PAK8, "str_put");
                size_t slen = strlen(ins->s1);
                if (off < 0 || (size_t)off + slen > p->nbytes) die(2, "str_put: out of bounds");
                if (slen > 0) memcpy((uint8_t *)p->data + off, ins->s1, slen);
                vm_push(vm, val_int((int64_t)slen));
                break;
            }
            case OP_NEG: {
                Val a = vm_pop(vm);
                if (a.kind == VAL_INT) {
                    vm_push(vm, val_int((int64_t)(0ULL - (uint64_t)a.i)));
                } else {
                    Val r = bc_op(OP_MUL, a, val_int(-1));
                    val_release(a);
                    vm_push(vm, r);
                }
                break;
            }
            case OP_VEC: {
                size_t n = (size_t)ins->n_arg;
                Vec *vc = vec_new(n);
                for (size_t i = n; i > 0; i--) vc->data[i - 1] = vm_pop(vm);
                vm_push(vm, val_vec(vc));
                break;
            }
            case OP_LT: case OP_GT: case OP_EQ: case OP_LE: case OP_GE: case OP_NE: {
                Val b = vm_pop(vm), a = vm_pop(vm);
                if (a.kind == VAL_INT && b.kind == VAL_INT) {
                    int64_t r;
                    switch (ins->op) {
                        case OP_LT: r = a.i < b.i; break;
                        case OP_GT: r = a.i > b.i; break;
                        case OP_EQ: r = a.i == b.i; break;
                        case OP_LE: r = a.i <= b.i; break;
                        case OP_GE: r = a.i >= b.i; break;
                        default: r = a.i != b.i; break;
                    }
                    vm_push(vm, val_int(r));
                } else {
                    int64_t r = cmp_val(ins->op, a, b);
                    if (a.kind == VAL_VEC) val_release(a);
                    if (b.kind == VAL_VEC) val_release(b);
                    vm_push(vm, val_int(r));
                }
                break;
            }
            case OP_JMP:
                vm->pc = (size_t)ins->ival;
                break;
            case OP_JZ: {
                Val c = vm_pop(vm);
                bool t = val_truthy(c);
                val_release(c);
                if (!t) vm->pc = (size_t)ins->ival;
                break;
            }
            case OP_CALL: {
                int n = (int)ins->n_arg;
                /* Internal SHA hook.  A marked call or the explicit reserved
                   alias uses the native transform only when its target is a
                   real zero-argument function and the contract is valid.
                   Otherwise the ordinary call (including its errors) is kept;
                   sh_meta[2] is the contiguous block count in sh_block. */
                const char *call_name = ins->s0;
                if (n == 0 && (ins->flags & 1) && ins->s0 &&
                    (strcmp(ins->s0, "sha256_block") == 0 ||
                     ((ins->flags & JY_CALL_SHA256_ALIAS) && ins->s1 &&
                      strcmp(ins->s0, "sha256_block_native") == 0 &&
                      strcmp(ins->s1, "sha256_block") == 0))) {
                    bool sha_alias = (ins->flags & JY_CALL_SHA256_ALIAS) &&
                        strcmp(ins->s0, "sha256_block_native") == 0;
                    bool sha_marked = strcmp(ins->s0, "sha256_block") == 0;
                    FuncDef *sha_user_alias = sha_alias ? prog_find_func(pr, ins->s0) : NULL;
                    FuncDef *sha_fallback = sha_alias ? prog_find_func(pr, ins->s1) : NULL;
                    bool sha_alias_fallback = sha_alias && !sha_user_alias && sha_fallback;
                    FuncDef *sha_target = sha_alias_fallback ? sha_fallback :
                        (sha_marked ? prog_find_func(pr, ins->s0) : NULL);
                    ArrayBuf *state = vm_find_arr(vm, "sh_state_buf");
                    ArrayBuf *block = vm_find_arr(vm, "sh_block");
                    ArrayBuf *meta = vm_find_arr(vm, "sh_meta");
                    bool sha_arrays_ok = state && block && meta &&
                        meta->kind == ARR_I64 && meta->len >= 3 &&
                        state->kind == ARR_PAK8 && block->kind == ARR_PAK8 &&
                        state->nbytes >= 32 && block->nbytes >= 64;
                    bool sha_native_call = sha_target && sha_target->n_params == 0 && sha_arrays_ok;
                    if (sha_native_call) {
                        int64_t count = 1;
                        if (meta && meta->kind == ARR_I64 && meta->len >= 3) {
                            count = ((const int64_t *)meta->data)[2];
                            if (count <= 0) count = 1;
                        }
                        if (count > 0 &&
                            (uint64_t)count <= (uint64_t)(block->nbytes / 64)) {
                            JySha256 ctx;
                            memset(&ctx, 0, sizeof(ctx));
                            for (int i = 0; i < 8; i++)
                                ctx.state[i] = read_u32_le((const uint8_t *)state->data + i * 4);
                            jy_sha256_transform_batch(&ctx, (const uint8_t *)block->data, (size_t)count);
                            for (int i = 0; i < 8; i++)
                                write_u32_le((uint8_t *)state->data + i * 4, ctx.state[i]);
                            vm_push(vm, val_int(0));
                            break;
                        }
                    }
                    if (sha_alias_fallback) call_name = ins->s1;
                }
                Val *args = n ? xcalloc((size_t)n, sizeof(Val)) : NULL;
                for (int i = n - 1; i >= 0; i--) args[i] = vm_pop(vm);
                if (is_builtin_name(call_name)) {
                    vm_exec_builtin(vm, call_name, args, n);
                    for (int i = 0; i < n; i++) val_release(args[i]);
                    free(args);
                    break;
                }
                FuncDef *fd = prog_find_func(pr, call_name);
                if (!fd) die(2, "undefined function '%s'", call_name);
                if ((int)fd->n_params != n) die(2, "function '%s' expects %zu arguments, got %d", call_name, fd->n_params, n);
                if (vm->fr_len > 500) die(2, "cok derin ozyineleme");
                if (vm->fr_len == vm->fr_cap) {
                    vm->fr_cap = vm->fr_cap ? vm->fr_cap * 2 : 32;
                    vm->frames = xrealloc(vm->frames, vm->fr_cap * sizeof(Frame));
                }
                Frame *fr = &vm->frames[vm->fr_len++];
                fr->pc = vm->pc;
                fr->env = (Env){NULL, 0, 0};
                for (int i = 0; i < n; i++) {
                    env_set(&fr->env, fd->params[i], args[i]);
                    val_release(args[i]);
                }
                free(args);
                vm->cur_env = &fr->env;
                vm->pc = fd->entry;
                break;
            }
            case OP_RET: {
                if (vm->fr_len == 0) {
                    Val status = vm_pop(vm);
                    vm->exit_status = (int)(val_as_i64(status) & 255);
                    val_release(status);
                    vm->pc = pr->code_len;
                    break;
                }
                Frame *fr = &vm->frames[--vm->fr_len];
                vm->pc = fr->pc;
                env_free(&fr->env);
                vm->cur_env = vm->fr_len ? &vm->frames[vm->fr_len - 1].env : &vm->glob;
                break;
            }
            case OP_PRINT: {
                Val v = vm_pop(vm);
                vm_print_val(v);
                val_release(v);
                break;
            }
            case OP_PRINTS:
                fputs(ins->s0, stdout);
                break;
            case OP_PUTB: {
                int64_t v = val_as_i64(vm_pop(vm));
                if (v < 0 || v > 255) die(2, "putb: value must be in 0..255");
                fflush(stdout);
                unsigned char b = (unsigned char)v;
                if (fwrite(&b, 1, 1, stdout) != 1) die(2, "putb: write error");
                fflush(stdout);
                break;
            }
            case OP_DIM:   vm_alloc_arr(vm, ins->s0, ARR_I64,  ins->ival); break;
            case OP_I8DIM: vm_alloc_arr(vm, ins->s0, ARR_I8,   ins->ival); break;
            case OP_HDIM:  vm_alloc_arr(vm, ins->s0, ARR_HALF, ins->ival); break;
            case OP_FDIM:  vm_alloc_arr(vm, ins->s0, ARR_F32,  ins->ival); break;
            case OP_PDIM:  vm_alloc_arr(vm, ins->s0, ARR_PAK,  ins->ival); break;
            case OP_P8DIM: vm_alloc_arr(vm, ins->s0, ARR_PAK8, ins->ival); break;
            case OP_ALOAD: {
                int64_t idx = val_as_i64(vm_pop(vm));
                ArrayBuf *a = vm_cached_arr(vm, ins);
                if (!a) die(2, "not an array: %s", ins->s0);
                if (idx < 0 || idx >= a->len) die(2, "index out of bounds: %s[%" PRId64 "]", ins->s0, idx);
                if (a->kind == ARR_PAK) {
                    const uint8_t *p = a->data;
                    size_t byte_i = (size_t)((idx >> 5) * 16 + (idx & 15));
                    int sh = (int)(4 * ((idx >> 4) & 1));
                    int q = (p[byte_i] >> sh) & 15;
                    if (q == 15) die(2, "packed read: reserved code 15 is invalid");
                    vm_push(vm, val_int(q - 7));
                } else if (a->kind == ARR_PAK8) {
                    vm_push(vm, val_int((int64_t)((const int8_t *)a->data)[idx]));
                } else if (a->kind == ARR_F32) {
                    vm_push(vm, val_flt((double)((const float *)a->data)[idx]));
                } else if (a->kind == ARR_I8) {
                    vm_push(vm, val_int((int64_t)((const int8_t *)a->data)[idx]));
                } else if (a->kind == ARR_HALF) {
                    vm_push(vm, val_int((int64_t)((const uint16_t *)a->data)[idx]));
                } else {
                    vm_push(vm, val_int(((const int64_t *)a->data)[idx]));
                }
                break;
            }
            case OP_ASTORE: {
                Val v = vm_pop(vm);
                int64_t idx = val_as_i64(vm_pop(vm));
                ArrayBuf *a = vm_cached_arr(vm, ins);
                if (!a) die(2, "not an array: %s", ins->s0);
                if (idx < 0 || idx >= a->len) die(2, "index out of bounds: %s[%" PRId64 "]", ins->s0, idx);
                if (a->kind == ARR_PAK) {
                    int64_t iv = val_as_i64(v);
                    if (iv < -7 || iv > 7) die(2, "pack value must be in -7..+7");
                    uint8_t *p = a->data;
                    size_t byte_i = (size_t)((idx >> 5) * 16 + (idx & 15));
                    int sh = (int)(4 * ((idx >> 4) & 1));
                    p[byte_i] = (uint8_t)((p[byte_i] & (0xF0U >> sh)) | ((uint8_t)(iv + 7) << sh));
                } else if (a->kind == ARR_PAK8) {
                    int64_t iv = val_as_i64(v);
                    if (iv < -128 || iv > 127) die(2, "pack8 value must be in -128..127");
                    ((uint8_t *)a->data)[idx] = (uint8_t)(iv & 255);
                } else if (a->kind == ARR_F32) {
                    ((float *)a->data)[idx] = (float)val_as_dbl(v);
                } else if (a->kind == ARR_I8) {
                    int64_t iv = val_as_i64(v);
                    if (iv < -128 || iv > 127) die(2, "int8 value must be in -128..127");
                    ((int8_t *)a->data)[idx] = (int8_t)iv;
                } else if (a->kind == ARR_HALF) {
                    int64_t iv = val_as_i64(v);
                    if (iv < 0 || iv > 65535) die(2, "half value must be in 0..65535");
                    ((uint16_t *)a->data)[idx] = (uint16_t)iv;
                } else {
                    ((int64_t *)a->data)[idx] = val_as_i64(v);
                }
                val_release(v);
                break;
            }
            case OP_LOAD_BIN:
                vm_exec_load(vm, ins);
                break;
            case OP_DOT4: {
                int64_t xo = val_as_i64(vm_pop(vm));
                int64_t o = val_as_i64(vm_pop(vm));
                int64_t n = val_as_i64(vm_pop(vm));
                ArrayBuf *w = vm_req_arr(vm, ins->s0, ARR_PAK, "dot4");
                ArrayBuf *x = vm_req_arr(vm, ins->s1, ARR_I8, "dot4");
                if (n <= 0 || (n % 32) || n > x->len || n > 1048576 || o < 0 || (o % 32) || o + n > w->len || xo < 0 || xo + n > x->len) {
                    die(2, "dot4: n out of bounds");
                }
                const uint8_t *pw = w->data;
                const int8_t *xs = x->data;
                int64_t t = 0;
                for (int64_t i = 0; i < n; i++) {
                    int64_t j = o + i;
                    int q = (pw[(j >> 5) * 16 + (j & 15)] >> (4 * ((j >> 4) & 1))) & 15;
                    t += (int64_t)JY_TABLO[q] * xs[xo + i];
                }
                vm_bump(vm, "dot4");
                vm->m_w_read += (uint64_t)(n / 2);
                vm->m_a_read += (uint64_t)n;
                vm->m_mac += (uint64_t)n;
                vm_push(vm, val_int(t));
                break;
            }
            case OP_MATVEC4: {
                int64_t tt = val_as_i64(vm_pop(vm));
                int64_t kk = val_as_i64(vm_pop(vm));
                int64_t rr = val_as_i64(vm_pop(vm));
                bool flt = (ins->flags & 1) != 0, prs = (ins->flags & 2) != 0, s64 = (ins->flags & 4) != 0;
                int64_t blk = s64 ? 64 : 32;
                ArrayBuf *w = vm_req_arr(vm, ins->names[0], ARR_PAK, "matvec4");
                ArrayBuf *x = vm_req_arr(vm, ins->names[1], ARR_I8, "matvec4");
                ArrayBuf *sc = vm_req_arr(vm, ins->names[2], ARR_I64, "matvec4");
                ArrayBuf *y = vm_req_arr(vm, ins->names[3], ARR_I64, "matvec4");
                if (rr <= 0 || rr > 1048576 || kk <= 0 || (kk % blk) || kk > 1048576 || kk > x->len ||
                    kk > blk * sc->len || rr > y->len || rr * kk > w->len || rr * kk > 0x7FFFFFFFLL || tt < 0 || tt > 8 ||
                    (prs && rr * kk > blk * sc->len)) {
                    die(2, "matvec4: out of bounds");
                }
                vm_bump(vm, prs ? (s64 ? "matvec4s64" : "matvec4s") : (flt ? (s64 ? "matvec4f64" : "matvec4f") : "matvec4"));
                int64_t nb = kk / blk;
                vm->m_w_read += (uint64_t)(rr * kk / 2);
                vm->m_s_read += (uint64_t)((prs ? rr * nb : nb) * (flt ? 2 : 8));
                vm->m_a_read += (uint64_t)kk;
                vm->m_mac += (uint64_t)(rr * kk);
                vm->m_tot += (uint64_t)kk;
                for (int64_t i = 0; i < kk; i++) if (((int8_t *)x->data)[i] != 0) vm->m_nz++;
                if (flt) {
                    mv4_float_core(w->data, x->data, sc->data, y->data, rr, kk, 1, prs, blk, 0, 0, 0, 0);
                } else {
                    const uint8_t *pw = w->data; const int8_t *xs = x->data;
                    const int64_t *ss = sc->data; int64_t *ys = y->data;
                    for (int64_t r = 0; r < rr; r++) {
                        int64_t acc = 0;
                        for (int64_t b = 0; b < kk / 32; b++) {
                            int64_t q = 0;
                            for (int i = 0; i < 32; i++) {
                                int64_t j = r * kk + b * 32 + i;
                                int c = (pw[(j >> 5) * 16 + (j & 15)] >> (4 * ((j >> 4) & 1))) & 15;
                                q += (int64_t)JY_TABLO[c] * xs[b * 32 + i];
                            }
                            acc += ss[b] * q;
                        }
                        ys[r] = (int64_t)(int32_t)(acc & 0xFFFFFFFFLL);
                    }
                }
                break;
            }
            case OP_MATMUL4: {
                int64_t tt = val_as_i64(vm_pop(vm));
                int64_t bb = val_as_i64(vm_pop(vm));
                int64_t kk = val_as_i64(vm_pop(vm));
                int64_t rr = val_as_i64(vm_pop(vm));
                bool prs = (ins->flags & 2) != 0, s64 = (ins->flags & 4) != 0;
                int64_t blk = s64 ? 64 : 32;
                ArrayBuf *w = vm_req_arr(vm, ins->names[0], ARR_PAK, "matmul4");
                ArrayBuf *x = vm_req_arr(vm, ins->names[1], ARR_I8, "matmul4");
                ArrayBuf *sc = vm_req_arr(vm, ins->names[2], ARR_I64, "matmul4");
                ArrayBuf *y = vm_req_arr(vm, ins->names[3], ARR_I64, "matmul4");
                if (rr <= 0 || rr > 1048576 || kk <= 0 || (kk % blk) || kk > 1048576 || bb <= 0 || bb > 1024 ||
                    tt < 0 || tt > 8 || rr * kk > w->len || rr * kk > 0x7FFFFFFFLL || bb * kk > x->len ||
                    bb * rr > y->len || (prs && rr * (kk / blk) > sc->len) || (!prs && (kk / blk) > sc->len)) {
                    die(2, "matmul4: out of bounds");
                }
                vm_bump(vm, prs ? (s64 ? "matmul4s64" : "matmul4s") : (s64 ? "matmul4f64" : "matmul4f"));
                mv4_float_core(w->data, x->data, sc->data, y->data, rr, kk, bb, prs, blk, 0, 0, 0, 0);
                break;
            }
            case OP_SMATVEC4: {
                int64_t kk = val_as_i64(vm_pop(vm));
                int64_t rr = val_as_i64(vm_pop(vm));
                int64_t blk = (ins->flags & 4) ? 64 : 32;
                ArrayBuf *w = vm_req_arr(vm, ins->names[0], ARR_PAK, "smatvec4s");
                ArrayBuf *x = vm_req_arr(vm, ins->names[1], ARR_I8, "smatvec4s");
                ArrayBuf *sc = vm_req_arr(vm, ins->names[2], ARR_I64, "smatvec4s");
                ArrayBuf *y = vm_req_arr(vm, ins->names[3], ARR_I64, "smatvec4s");
                if (rr <= 0 || (rr % blk) || rr > 1048576 || kk <= 0 || kk > 1048576 || rr * kk > w->len ||
                    kk > x->len || rr > y->len || kk * (rr / blk) > sc->len) {
                    die(2, "smatvec4s: out of bounds");
                }
                int64_t nb_col = rr / 32, nb_s = rr / blk, rep = blk / 32, col_bytes = rr / 2;
                float *acc = xcalloc((size_t)rr, sizeof(float));
                const uint8_t *pw = w->data; const int8_t *xs = x->data; const int64_t *ss = sc->data;
                for (int64_t k = 0; k < kk; k++) {
                    int8_t xv = xs[k];
                    if (xv == 0) continue;
                    const uint8_t *cb = pw + (size_t)(k * col_bytes);
                    const int64_t *sb = ss + (size_t)(k * nb_s);
                    for (int64_t b = 0; b < nb_col; b++) {
                        float scv = jy_f16_to_f32((uint16_t)(sb[b / rep] & 0xFFFF));
                        float sce = (float)xv * scv;
                        for (int i = 0; i < 16; i++) {
                            uint8_t bt = cb[b * 16 + i];
                            acc[b * 32 + i]      += (float)JY_TABLO[bt & 15] * sce;
                            acc[b * 32 + 16 + i] += (float)JY_TABLO[(bt >> 4) & 15] * sce;
                        }
                    }
                }
                int64_t *ys = y->data;
                for (int64_t r = 0; r < rr; r++) ys[r] = (int64_t)jy_sat_i32(acc[r]);
                free(acc);
                vm_bump(vm, (ins->flags & 4) ? "smatvec4s64" : "smatvec4s");
                break;
            }
            case OP_MATVEC4E: {
                int64_t ne = val_as_i64(vm_pop(vm));
                int64_t eid = val_as_i64(vm_pop(vm));
                int64_t kk = val_as_i64(vm_pop(vm));
                int64_t rr = val_as_i64(vm_pop(vm));
                int64_t blk = (ins->flags & 4) ? 64 : 32;
                ArrayBuf *w = vm_req_arr(vm, ins->names[0], ARR_PAK, "matvec4e");
                ArrayBuf *x = vm_req_arr(vm, ins->names[1], ARR_I8, "matvec4e");
                ArrayBuf *sc = vm_req_arr(vm, ins->names[2], ARR_I64, "matvec4e");
                ArrayBuf *y = vm_req_arr(vm, ins->names[3], ARR_I64, "matvec4e");
                if (rr <= 0 || rr > 1048576 || kk <= 0 || (kk % blk) || kk > 1048576 || ne <= 0 ||
                    eid < 0 || eid >= ne || kk > x->len || rr > y->len || ne * rr * kk > w->len ||
                    ne * rr * (kk / blk) > sc->len) {
                    die(2, "matvec4e: out of bounds");
                }
                size_t exp_wb = (size_t)(rr * kk / 2);
                size_t exp_sc = (size_t)(rr * (kk / blk));
                mv4_float_core(w->data, x->data, sc->data, y->data, rr, kk, 1, true, blk,
                               (size_t)eid * exp_wb, 0, (size_t)eid * exp_sc, 0);
                vm_bump(vm, (ins->flags & 4) ? "matvec4e64" : "matvec4e");
                break;
            }
            case OP_LAYER4F: {
                int64_t rr = val_as_i64(vm_pop(vm));
                ArrayBuf *ya = vm_req_arr(vm, ins->names[0], ARR_I64, "layer4f");
                ArrayBuf *ba = vm_req_arr(vm, ins->names[1], ARR_I64, "layer4f");
                ArrayBuf *sa = vm_req_arr(vm, ins->names[2], ARR_I64, "layer4f");
                ArrayBuf *xa = vm_req_arr(vm, ins->names[3], ARR_I8, "layer4f");
                if (rr <= 0 || (rr % 16) || rr > ya->len || rr > ba->len || rr > xa->len || sa->len < 1) {
                    die(2, "layer4f: out of bounds");
                }
                uint32_t sib = (uint32_t)(((int64_t *)sa->data)[0] & 0xFFFFFFFFULL);
                float si; memcpy(&si, &sib, 4);
                if (!isfinite(si)) die(2, "layer4f: non-finite value");
                float *rv = xmalloc((size_t)rr * sizeof(float));
                float mx = 0.0f;
                for (int64_t i = 0; i < rr; i++) {
                    uint32_t bb = (uint32_t)(((int64_t *)ba->data)[i] & 0xFFFFFFFFULL);
                    float bi; memcpy(&bi, &bb, 4);
                    float yv = (float)(int32_t)(((int64_t *)ya->data)[i]);
                    float v = yv * (si / 127.0f) + bi;
                    if (!isfinite(v)) { free(rv); die(2, "layer4f: non-finite value"); }
                    rv[i] = v > 0.0f ? v : 0.0f;
                    if (rv[i] > mx) mx = rv[i];
                }
                float so = mx / 127.0f;
                if (so == 0.0f) so = 1.0f;
                int8_t *xo = xa->data;
                for (int64_t i = 0; i < rr; i++) {
                    int q = (int)nearbyintf(rv[i] / so);
                    if (q < -127) q = -127;
                    if (q > 127) q = 127;
                    xo[i] = (int8_t)q;
                }
                int32_t sob; memcpy(&sob, &so, 4);
                ((int64_t *)sa->data)[0] = (int64_t)sob;
                free(rv);
                vm_bump(vm, "layer4f");
                break;
            }
            case OP_LAYER2: {
                int64_t rr = val_as_i64(vm_pop(vm));
                if ((ins->flags & 16) == 0) {
                    /* quant4f */
                    ArrayBuf *xa = vm_req_arr(vm, ins->names[0], ARR_I64, "quant4f");
                    ArrayBuf *sa = vm_req_arr(vm, ins->names[1], ARR_I64, "quant4f");
                    ArrayBuf *oa = vm_req_arr(vm, ins->names[2], ARR_I8, "quant4f");
                    if (rr <= 0 || (rr % 16) || rr > xa->len || rr > oa->len || sa->len < 1) die(2, "quant4f: out of bounds");
                    float *xv = xmalloc((size_t)rr * sizeof(float));
                    float mx = 0.0f;
                    for (int64_t i = 0; i < rr; i++) {
                        uint32_t xb = (uint32_t)(((int64_t *)xa->data)[i] & 0xFFFFFFFFULL);
                        memcpy(&xv[i], &xb, 4);
                        if (!isfinite(xv[i])) { free(xv); die(2, "quant4f: non-finite value"); }
                        float a = fabsf(xv[i]);
                        if (a > mx) mx = a;
                    }
                    float so = mx / 127.0f;
                    if (so == 0.0f) so = 1.0f;
                    for (int64_t i = 0; i < rr; i++) {
                        int q = (int)nearbyintf(xv[i] / so);
                        if (q < -127) q = -127;
                        if (q > 127) q = 127;
                        ((int8_t *)oa->data)[i] = (int8_t)q;
                    }
                    int32_t sob; memcpy(&sob, &so, 4);
                    ((int64_t *)sa->data)[0] = (int64_t)sob;
                    free(xv);
                    vm_bump(vm, "quant4f");
                } else {
                    /* out4f */
                    ArrayBuf *ya = vm_req_arr(vm, ins->names[0], ARR_I64, "out4f");
                    ArrayBuf *ba = vm_req_arr(vm, ins->names[1], ARR_I64, "out4f");
                    ArrayBuf *sa = vm_req_arr(vm, ins->names[2], ARR_I64, "out4f");
                    ArrayBuf *la = vm_req_arr(vm, ins->names[3], ARR_I64, "out4f");
                    if (rr <= 0 || (rr % 16) || rr > ya->len || rr > ba->len || rr > la->len || sa->len < 1) die(2, "out4f: out of bounds");
                    uint32_t sib = (uint32_t)(((int64_t *)sa->data)[0] & 0xFFFFFFFFULL);
                    float si; memcpy(&si, &sib, 4);
                    if (!isfinite(si)) die(2, "out4f: non-finite value");
                    for (int64_t i = 0; i < rr; i++) {
                        uint32_t bb = (uint32_t)(((int64_t *)ba->data)[i] & 0xFFFFFFFFULL);
                        float bi; memcpy(&bi, &bb, 4);
                        float yv = (float)(int32_t)(((int64_t *)ya->data)[i]);
                        float v = yv * (si / 127.0f) + bi;
                        if (!isfinite(v)) die(2, "out4f: non-finite value");
                        int32_t vb; memcpy(&vb, &v, 4);
                        ((int64_t *)la->data)[i] = (int64_t)vb;
                    }
                    vm_bump(vm, "out4f");
                }
                break;
            }
            case OP_TOPK: {
                int64_t kk = val_as_i64(vm_pop(vm));
                int64_t nn = val_as_i64(vm_pop(vm));
                ArrayBuf *sc = vm_req_arr(vm, ins->names[0], ARR_I64, "topk");
                ArrayBuf *ix = vm_req_arr(vm, ins->names[1], ARR_I64, "topk");
                ArrayBuf *vl = vm_req_arr(vm, ins->names[2], ARR_I64, "topk");
                if (nn <= 0 || nn > 1048576 || nn > sc->len || kk <= 0 || kk > 32 || kk > nn || kk > ix->len || kk > vl->len) {
                    die(2, "topk: out of bounds");
                }
                bool is_f = (ins->flags & 1) != 0;
                TopkItem *it = xmalloc((size_t)nn * sizeof(TopkItem));
                for (int64_t i = 0; i < nn; i++) {
                    int64_t raw = ((int64_t *)sc->data)[i];
                    if (is_f) {
                        uint32_t u = (uint32_t)(raw & 0xFFFFFFFFULL);
                        float f; memcpy(&f, &u, 4);
                        if (isnan(f)) { free(it); die(2, "topkf: non-finite value"); }
                        it[i] = (TopkItem){true, (double)f, 0, i, raw};
                    } else {
                        it[i] = (TopkItem){false, 0.0, raw, i, raw};
                    }
                }
                qsort(it, (size_t)nn, sizeof(TopkItem), is_f ? cmp_topk_f : cmp_topk_i);
                for (int64_t j = 0; j < kk; j++) {
                    ((int64_t *)ix->data)[j] = it[j].idx;
                    ((int64_t *)vl->data)[j] = it[j].raw;
                }
                free(it);
                vm_bump(vm, is_f ? "topkf" : "topk");
                break;
            }
            case OP_MATVEC8: case OP_MATMUL8: {
                int64_t tt = val_as_i64(vm_pop(vm));
                int64_t bb = (ins->op == OP_MATMUL8) ? val_as_i64(vm_pop(vm)) : 1;
                int64_t kk = val_as_i64(vm_pop(vm));
                int64_t rr = val_as_i64(vm_pop(vm));
                bool row_sc = (ins->flags & 8) != 0;
                ArrayBuf *w = vm_req_arr(vm, ins->names[0], ARR_PAK8, "matvec8");
                ArrayBuf *x = vm_req_arr(vm, ins->names[1], ARR_I8, "matvec8");
                ArrayBuf *sc = vm_find_arr(vm, ins->names[2]);
                ArrayBuf *y = vm_req_arr(vm, ins->names[3], ARR_I64, "matvec8");
                if (!sc || (sc->kind != ARR_I64 && sc->kind != ARR_HALF)) die(2, "matvec8: invalid scale array");
                int64_t need_s = row_sc ? rr : rr * (kk / 64);
                if (bb <= 0 || bb > 1024 || rr <= 0 || rr > 1048576 || kk <= 0 || (kk % 64) || kk > 1048576 ||
                    bb * kk > x->len || bb * rr > y->len || rr * kk > w->len || need_s > sc->len || tt < 0 || tt > 8) {
                    die(2, "matvec8: out of bounds");
                }
                const int8_t *pw = w->data, *px = x->data; int64_t *ys = y->data;
                int64_t ng = kk / 64;
                for (int64_t t = 0; t < bb; t++) {
                    const int8_t *xt = px + t * kk;
                    for (int64_t r = 0; r < rr; r++) {
                        if (row_sc) {
                            uint16_t hb = (sc->kind == ARR_HALF) ? ((uint16_t *)sc->data)[r] : (uint16_t)(((int64_t *)sc->data)[r] & 0xFFFF);
                            float sf = jy_f16_to_f32(hb);
                            int32_t acc = 0;
                            for (int64_t k = 0; k < kk; k++) acc += (int32_t)pw[r * kk + k] * xt[k];
                            ys[t * rr + r] = (int64_t)jy_sat_i32((float)acc * sf);
                        } else {
                            float acc4[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                            for (int64_t g = 0; g < ng; g++) {
                                size_t si = (size_t)(r * ng + g);
                                uint16_t hb = (sc->kind == ARR_HALF) ? ((uint16_t *)sc->data)[si] : (uint16_t)(((int64_t *)sc->data)[si] & 0xFFFF);
                                double sf = (double)jy_f16_to_f32(hb);
                                int32_t d4[4] = {0, 0, 0, 0};
                                const int8_t *gw = pw + r * kk + g * 64;
                                const int8_t *gx = xt + g * 64;
                                for (int c = 0; c < 4; c++) {
                                    for (int ln = 0; ln < 4; ln++) {
                                        int lb = c * 16 + ln * 4;
                                        d4[ln] += (int32_t)gw[lb] * gx[lb] + (int32_t)gw[lb + 1] * gx[lb + 1]
                                                + (int32_t)gw[lb + 2] * gx[lb + 2] + (int32_t)gw[lb + 3] * gx[lb + 3];
                                    }
                                }
                                for (int ln = 0; ln < 4; ln++) acc4[ln] = (float)((double)acc4[ln] + (double)d4[ln] * sf);
                            }
                            float vf = (acc4[0] + acc4[1]) + (acc4[2] + acc4[3]);
                            ys[t * rr + r] = (int64_t)jy_sat_i32(vf);
                        }
                    }
                }
                break;
            }
            case OP_TR_OP:
                vm_exec_tr_op(vm, ins);
                break;
            case OP_TR_EXPR: {
                const char *op = ins->s0;
                if (strcmp(op, "f64_bits") == 0) {
                    Val v = vm_pop(vm);
                    double d = val_as_dbl(v);
                    val_release(v);
                    int64_t bits;
                    memcpy(&bits, &d, 8);
                    vm_push(vm, val_int(bits));
                    break;
                }
                if (strcmp(op, "mm_f32_write") == 0) {
                    Val vv = vm_pop(vm);
                    Val vi = vm_pop(vm);
                    double fv_d = val_as_dbl(vv);
                    int64_t idx = val_as_i64(vi);
                    val_release(vv);
                    val_release(vi);
                    ArrayBuf *ma = vm_req_arr(vm, ins->names[0], ARR_I64, "mm_f32_write");
                    if (ma->len < 3) die(2, "mm_f32_write: bad meta");
                    int64_t sz = ((int64_t *)ma->data)[1];
                    int64_t ad = ((int64_t *)ma->data)[2];
                    if (ad == 0 || idx < 0 || (idx + 1) > sz / 4) die(2, "mm_f32_write: out of bounds");
                    ((float *)(uintptr_t)ad)[idx] = (float)fv_d;
                    vm_push(vm, val_int(0));
                    break;
                }
                int64_t vals[8] = {0};
                for (int i = (int)ins->n_arg - 1; i >= 0; i--) vals[i] = val_as_i64(vm_pop(vm));
                if (strcmp(op, "argmax_f") == 0) {
                    ArrayBuf *xa = vm_req_arr(vm, ins->names[0], ARR_F32, "argmax_f");
                    int64_t n = vals[0];
                    if (n <= 0 || n > xa->len) die(2, "argmax_f: out of bounds");
                    const float *x = xa->data;
                    int64_t bi = 0; float bv = x[0];
                    for (int64_t i = 1; i < n; i++) if (x[i] > bv) { bv = x[i]; bi = i; }
                    vm_push(vm, val_int(bi));
                } else if (strcmp(op, "clock_ns") == 0) {
                    vm_push(vm, val_int(jy_monotonic_ns()));
                } else if (strcmp(op, "u8_read") == 0) {
                    ArrayBuf *p = vm_req_arr(vm, ins->names[0], ARR_PAK8, "u8_read");
                    int64_t bo = vals[0];
                    if (bo < 0 || (size_t)bo >= p->nbytes) die(2, "u8_read: out of bounds");
                    vm_push(vm, val_int((int64_t)((const uint8_t *)p->data)[bo]));
                } else if (strcmp(op, "u32_read") == 0) {
                    ArrayBuf *p = vm_req_arr(vm, ins->names[0], ARR_PAK8, "u32_read");
                    int64_t bo = vals[0];
                    if (bo < 0 || (size_t)bo + 4 > p->nbytes) die(2, "u32_read: out of bounds");
                    vm_push(vm, val_int((int64_t)read_u32_le((const uint8_t *)p->data + bo)));
                } else if (strcmp(op, "u64_read") == 0) {
                    ArrayBuf *p = vm_req_arr(vm, ins->names[0], ARR_PAK8, "u64_read");
                    int64_t bo = vals[0];
                    if (bo < 0 || (size_t)bo + 8 > p->nbytes) die(2, "u64_read: out of bounds");
                    vm_push(vm, val_int((int64_t)read_u64_le((const uint8_t *)p->data + bo)));
                } else if (strcmp(op, "argc") == 0) {
                    vm_push(vm, val_int((int64_t)g_prog_argc));
                } else if (strcmp(op, "argv") == 0) {
                    ArrayBuf *dst = vm_req_arr(vm, ins->names[0], ARR_PAK8, "argv");
                    int64_t idx = vals[0];
                    if (idx < 0 || idx >= g_prog_argc || !g_prog_argv) {
                        vm_push(vm, val_int(-1));
                    } else {
                        size_t slen = strlen(g_prog_argv[idx]);
                        if (slen > dst->nbytes) die(2, "argv: buffer too small");
                        memcpy(dst->data, g_prog_argv[idx], slen);
                        vm_push(vm, val_int((int64_t)slen));
                    }
                } else if (strcmp(op, "read_file") == 0) {
                    ArrayBuf *pbuf = vm_req_arr(vm, ins->names[0], ARR_PAK8, "read_file");
                    ArrayBuf *dst = vm_req_arr(vm, ins->names[1], ARR_PAK8, "read_file");
                    int64_t plen = vals[0], max_n = vals[1];
                    if (plen < 0 || plen > 4095 || (size_t)plen > pbuf->nbytes || max_n < 0 || (size_t)max_n > dst->nbytes) {
                        die(2, "read_file: out of bounds");
                    }
                    char fpath[4096];
                    memcpy(fpath, pbuf->data, (size_t)plen);
                    fpath[plen] = '\0';
                    int fd = open(fpath, O_RDONLY);
                    if (fd < 0) { vm_push(vm, val_int(-1)); break; }
                    int64_t total = 0;
                    while (total < max_n) {
                        ssize_t r = read(fd, (uint8_t *)dst->data + total, (size_t)(max_n - total));
                        if (r <= 0) break;
                        total += (int64_t)r;
                    }
                    close(fd);
                    vm_push(vm, val_int(total));
                } else if (strcmp(op, "write_file") == 0) {
                    ArrayBuf *pbuf = vm_req_arr(vm, ins->names[0], ARR_PAK8, "write_file");
                    ArrayBuf *src = vm_req_arr(vm, ins->names[1], ARR_PAK8, "write_file");
                    int64_t plen = vals[0], n = vals[1];
                    if (plen < 0 || plen > 4095 || (size_t)plen > pbuf->nbytes || n < 0 || (size_t)n > src->nbytes) {
                        die(2, "write_file: out of bounds");
                    }
                    char fpath[4096];
                    memcpy(fpath, pbuf->data, (size_t)plen);
                    fpath[plen] = '\0';
                    int fd = open(fpath, O_WRONLY | O_CREAT | O_TRUNC, 0644);
                    if (fd < 0) { vm_push(vm, val_int(-1)); break; }
                    int64_t total = 0;
                    while (total < n) {
                        ssize_t w = write(fd, (const uint8_t *)src->data + total, (size_t)(n - total));
                        if (w <= 0) { close(fd); vm_push(vm, val_int(-1)); goto wf_done; }
                        total += (int64_t)w;
                    }
                    close(fd);
                    vm_push(vm, val_int(total));
                wf_done:;
                } else if (strcmp(op, "execve") == 0) {
                    ArrayBuf *pbuf = vm_req_arr(vm, ins->names[0], ARR_PAK8, "execve");
                    ArrayBuf *abuf = vm_req_arr(vm, ins->names[1], ARR_PAK8, "execve");
                    vm_push(vm, val_int(vm_execve_buffers(pbuf, abuf, vals[0], vals[1])));
                } else if (strcmp(op, "spawn") == 0) {
                    ArrayBuf *pbuf = vm_req_arr(vm, ins->names[0], ARR_PAK8, "spawn");
                    ArrayBuf *abuf = vm_req_arr(vm, ins->names[1], ARR_PAK8, "spawn");
                    vm_push(vm, val_int(vm_spawn_buffers(pbuf, abuf, vals[0], vals[1])));
                } else if (strcmp(op, "buf_eq") == 0) {
                    ArrayBuf *a = vm_req_arr(vm, ins->names[0], ARR_PAK8, "buf_eq");
                    ArrayBuf *b = vm_req_arr(vm, ins->names[1], ARR_PAK8, "buf_eq");
                    int64_t aoff = vals[0], boff = vals[1], n = vals[2];
                    if (aoff < 0 || boff < 0 || n < 0 || (size_t)n > a->nbytes || (size_t)aoff > a->nbytes - (size_t)n ||
                        (size_t)n > b->nbytes || (size_t)boff > b->nbytes - (size_t)n) {
                        die(2, "buf_eq: out of bounds");
                    }
                    int64_t eq = (n == 0 || memcmp((const uint8_t *)a->data + aoff, (const uint8_t *)b->data + boff, (size_t)n) == 0) ? 1 : 0;
                    vm_push(vm, val_int(eq));
                } else if (strcmp(op, "bits_f64") == 0) {
                    double d;
                    uint64_t bits = (uint64_t)vals[0];
                    memcpy(&d, &bits, 8);
                    vm_push(vm, val_flt(d));
                } else if (strcmp(op, "file_open") == 0) {
                    ArrayBuf *pbuf = vm_req_arr(vm, ins->names[0], ARR_PAK8, "file_open");
                    int64_t plen = vals[0];
                    if (plen < 0 || plen > 4095 || (size_t)plen > pbuf->nbytes) die(2, "file_open: out of bounds");
                    char fpath[4096];
                    memcpy(fpath, pbuf->data, (size_t)plen);
                    fpath[plen] = '\0';
                    int fd = open(fpath, O_RDONLY);
                    vm_push(vm, val_int((int64_t)fd));
                } else if (strcmp(op, "file_open_wr") == 0) {
                    ArrayBuf *pbuf = vm_req_arr(vm, ins->names[0], ARR_PAK8, "file_open_wr");
                    int64_t plen = vals[0];
                    if (plen < 0 || plen > 4095 || (size_t)plen > pbuf->nbytes) die(2, "file_open_wr: out of bounds");
                    char fpath[4096];
                    memcpy(fpath, pbuf->data, (size_t)plen);
                    fpath[plen] = '\0';
                    int fd = open(fpath, O_WRONLY | O_CREAT | O_TRUNC, 0644);
                    vm_push(vm, val_int((int64_t)fd));
                } else if (strcmp(op, "file_read_at") == 0) {
                    ArrayBuf *dst = vm_req_arr(vm, ins->names[0], ARR_PAK8, "file_read_at");
                    int64_t fd = vals[0], off = vals[1], max_n = vals[2];
                    if (off < 0 || max_n < 0 || (size_t)max_n > dst->nbytes) die(2, "file_read_at: out of bounds");
                    if (fd < 0) { vm_push(vm, val_int(-1)); break; }
                    int64_t total = 0;
                    while (total < max_n) {
                        ssize_t r = pread((int)fd, (uint8_t *)dst->data + total, (size_t)(max_n - total), (off_t)(off + total));
                        if (r < 0) { if (errno == EINTR) continue; total = -1; break; }
                        if (r == 0) break;
                        total += (int64_t)r;
                    }
                    vm_push(vm, val_int(total));
                } else if (strcmp(op, "file_write_at") == 0) {
                    ArrayBuf *src = vm_req_arr(vm, ins->names[0], ARR_PAK8, "file_write_at");
                    int64_t fd = vals[0], off = vals[1], len_n = vals[2];
                    if (off < 0 || len_n < 0 || (size_t)len_n > src->nbytes) die(2, "file_write_at: out of bounds");
                    if (fd < 0) { vm_push(vm, val_int(-1)); break; }
                    int64_t total = 0;
                    while (total < len_n) {
                        ssize_t w = pwrite((int)fd, (const uint8_t *)src->data + total, (size_t)(len_n - total), (off_t)(off + total));
                        if (w < 0) { if (errno == EINTR) continue; total = -1; break; }
                        if (w == 0) break;
                        total += (int64_t)w;
                    }
                    vm_push(vm, val_int(total));
                } else if (strcmp(op, "file_size") == 0) {
                    int64_t fd = vals[0];
                    if (fd < 0) { vm_push(vm, val_int(-1)); break; }
                    off_t sz = lseek((int)fd, 0, SEEK_END);
                    if (sz >= 0) (void)lseek((int)fd, 0, SEEK_SET);
                    vm_push(vm, val_int((int64_t)sz));
                } else if (strcmp(op, "file_close") == 0) {
                    int64_t fd = vals[0];
                    if (fd < 0) { vm_push(vm, val_int(-1)); break; }
                    vm_push(vm, val_int(close((int)fd) == 0 ? 0 : -1));
                } else if (strcmp(op, "stdin_line") == 0) {
                    ArrayBuf *dst = vm_req_arr(vm, ins->names[0], ARR_PAK8, "stdin_line");
                    int64_t max_n = vals[0];
                    if (max_n < 0 || (size_t)max_n > dst->nbytes) die(2, "stdin_line: out of bounds");
                    int64_t n = 0;
                    int eof = 0;
                    int is_tty = isatty(STDIN_FILENO);
                    while (n < max_n) {
                        unsigned char ch = 0;
                        ssize_t r = read(STDIN_FILENO, &ch, 1);
                        if (r < 0) {
                            if (errno == EINTR) continue;
                            eof = 1;
                            break;
                        }
                        if (r == 0) { eof = 1; break; }
                        if (ch == '\n') {
                            if (is_tty && n > 0 && n + 1 < max_n) {
                                struct pollfd pfd;
                                pfd.fd = STDIN_FILENO;
                                pfd.events = POLLIN;
                                pfd.revents = 0;
                                if (poll(&pfd, 1, 15) > 0 && (pfd.revents & POLLIN)) {
                                    while (n > 0 && ((uint8_t *)dst->data)[n - 1] == '\r') n--;
                                    ((uint8_t *)dst->data)[n++] = ' ';
                                    continue;
                                }
                            }
                            break;
                        }
                        ((uint8_t *)dst->data)[n++] = ch;
                    }
                    if (n == max_n) {
                        /* Discard rest of overlong line up to '\n' or EOF so next turn stays aligned */
                        unsigned char ch = 0;
                        for (;;) {
                            ssize_t r = read(STDIN_FILENO, &ch, 1);
                            if (r < 0) { if (errno == EINTR) continue; break; }
                            if (r == 0 || ch == '\n') break;
                        }
                    }
                    while (n > 0 && ((uint8_t *)dst->data)[n - 1] == '\r') n--;
                    vm_push(vm, val_int((n == 0 && eof) ? -1 : n));
                } else if (strcmp(op, "dot_i8") == 0) {
                    ArrayBuf *a = vm_req_arr(vm, ins->names[0], ARR_PAK8, "dot_i8");
                    ArrayBuf *b = vm_req_arr(vm, ins->names[1], ARR_PAK8, "dot_i8");
                    int64_t aoff = vals[0], boff = vals[1], n = vals[2];
                    if (aoff < 0 || boff < 0 || n < 0 || (size_t)n > a->nbytes || (size_t)aoff > a->nbytes - (size_t)n ||
                        (size_t)n > b->nbytes || (size_t)boff > b->nbytes - (size_t)n) {
                        die(2, "dot_i8: out of bounds");
                    }
                    const int8_t *pa = (const int8_t *)a->data + aoff;
                    const int8_t *pb = (const int8_t *)b->data + boff;
                    int64_t acc = 0;
                    for (int64_t i = 0; i < n; i++) acc += (int64_t)pa[i] * (int64_t)pb[i];
                    vm_push(vm, val_int(acc));
                } else if (strcmp(op, "dot_i8_mt") == 0) {
                    ArrayBuf *a = vm_req_arr(vm, ins->names[0], ARR_PAK8, "dot_i8_mt");
                    ArrayBuf *b = vm_req_arr(vm, ins->names[1], ARR_PAK8, "dot_i8_mt");
                    int64_t aoff = vals[0], boff = vals[1], n = vals[2], nt = vals[3];
                    if (aoff < 0 || boff < 0 || n < 0 || (size_t)n > a->nbytes || (size_t)aoff > a->nbytes - (size_t)n ||
                        (size_t)n > b->nbytes || (size_t)boff > b->nbytes - (size_t)n) {
                        die(2, "dot_i8_mt: out of bounds");
                    }
                    const int8_t *pa = (const int8_t *)a->data + aoff;
                    const int8_t *pb = (const int8_t *)b->data + boff;
                    vm_push(vm, val_int(jy_dot_i8_mt_run(pa, pb, (size_t)n, (int)nt)));
                } else if (strcmp(op, "dot_i8_mt_rep") == 0) {
                    ArrayBuf *a = vm_req_arr(vm, ins->names[0], ARR_PAK8, "dot_i8_mt_rep");
                    ArrayBuf *b = vm_req_arr(vm, ins->names[1], ARR_PAK8, "dot_i8_mt_rep");
                    int64_t aoff = vals[0], boff = vals[1], n = vals[2], nt = vals[3], reps = vals[4];
                    if (aoff < 0 || boff < 0 || n < 0 || (size_t)n > a->nbytes || (size_t)aoff > a->nbytes - (size_t)n ||
                        (size_t)n > b->nbytes || (size_t)boff > b->nbytes - (size_t)n) {
                        die(2, "dot_i8_mt_rep: out of bounds");
                    }
                    int64_t total = 0;
                    if (reps > 0 && n > 0) {
                        const int8_t *pa = (const int8_t *)a->data + aoff;
                        const int8_t *pb = (const int8_t *)b->data + boff;
                        int64_t one = jy_dot_i8_mt_run(pa, pb, (size_t)n, (int)nt);
                        total = one * reps;
                    }
                    vm_push(vm, val_int(total));
                } else if (strcmp(op, "nproc") == 0) {
                    long np = sysconf(_SC_NPROCESSORS_ONLN);
                    vm_push(vm, val_int(np > 0 ? (int64_t)np : 1));
                } else if (strcmp(op, "arena_alloc") == 0) {
                    int64_t req = vals[0];
                    if (req < 0) die(2, "arena_alloc: negative size");
                    size_t aligned = ((size_t)req + 15u) & ~(size_t)15u;
                    if (aligned > SIZE_MAX - vm->dyn_arena_cur) die(2, "arena_alloc: overflow");
                    size_t need = vm->dyn_arena_cur + aligned;
                    if (need > vm->dyn_arena_cap) {
                        size_t ncap = vm->dyn_arena_cap ? vm->dyn_arena_cap : (1024u * 1024u);
                        while (ncap < need) {
                            if (ncap > SIZE_MAX / 2u) die(2, "arena_alloc: out of memory");
                            ncap *= 2u;
                        }
                        uint8_t *nb = (uint8_t *)calloc(ncap, 1);
                        if (!nb) die(2, "arena_alloc: out of memory");
                        if (vm->dyn_arena && vm->dyn_arena_cur > 0) {
                            memcpy(nb, vm->dyn_arena, vm->dyn_arena_cur);
                        }
                        free(vm->dyn_arena);
                        vm->dyn_arena = nb;
                        vm->dyn_arena_cap = ncap;
                    }
                    size_t off = vm->dyn_arena_cur;
                    vm->dyn_arena_cur = need;
                    vm_push(vm, val_int((int64_t)off));
                } else if (strcmp(op, "arena_mark") == 0) {
                    vm_push(vm, val_int((int64_t)vm->dyn_arena_cur));
                } else if (strcmp(op, "arena_reset") == 0) {
                    int64_t m = vals[0];
                    if (m < 0 || (size_t)m > vm->dyn_arena_cur) die(2, "arena_reset: out of bounds");
                    vm->dyn_arena_cur = (size_t)m;
                    vm_push(vm, val_int(m));
                } else if (strcmp(op, "arena_cap") == 0) {
                    vm_push(vm, val_int((int64_t)vm->dyn_arena_cap));
                } else if (strcmp(op, "arena_u8_read") == 0) {
                    int64_t off = vals[0];
                    if (off < 0 || (size_t)off >= vm->dyn_arena_cur || !vm->dyn_arena) {
                        die(2, "arena_u8_read: out of bounds");
                    }
                    vm_push(vm, val_int((int64_t)vm->dyn_arena[off]));
                } else if (strcmp(op, "arena_u8_write") == 0) {
                    int64_t off = vals[0], v = vals[1];
                    if (off < 0 || (size_t)off >= vm->dyn_arena_cur || !vm->dyn_arena) {
                        die(2, "arena_u8_write: out of bounds");
                    }
                    vm->dyn_arena[off] = (uint8_t)(v & 0xFF);
                    vm_push(vm, val_int(v & 0xFF));
                } else if (strcmp(op, "arena_i64_read") == 0) {
                    int64_t off = vals[0];
                    if (off < 0 || (size_t)off + 8u > vm->dyn_arena_cur || (size_t)off > vm->dyn_arena_cur || !vm->dyn_arena) {
                        die(2, "arena_i64_read: out of bounds");
                    }
                    int64_t out = 0;
                    memcpy(&out, vm->dyn_arena + off, 8);
                    vm_push(vm, val_int(out));
                } else if (strcmp(op, "arena_i64_write") == 0) {
                    int64_t off = vals[0], v = vals[1];
                    if (off < 0 || (size_t)off + 8u > vm->dyn_arena_cur || (size_t)off > vm->dyn_arena_cur || !vm->dyn_arena) {
                        die(2, "arena_i64_write: out of bounds");
                    }
                    memcpy(vm->dyn_arena + off, &v, 8);
                    vm_push(vm, val_int(v));
                } else if (strcmp(op, "file_mmap_open") == 0) {
                    ArrayBuf *pb = vm_req_arr(vm, ins->names[0], ARR_PAK8, "file_mmap_open");
                    ArrayBuf *ma = vm_req_arr(vm, ins->names[1], ARR_I64, "file_mmap_open");
                    int64_t plen = vals[0];
                    if (ma->len < 3) die(2, "file_mmap_open: meta array needs >= 3 elements");
                    if (plen <= 0 || (size_t)plen > pb->nbytes || plen >= 4096) {
                        ((int64_t *)ma->data)[0] = -1;
                        ((int64_t *)ma->data)[1] = 0;
                        ((int64_t *)ma->data)[2] = 0;
                        vm_push(vm, val_int(-1));
                    } else {
                        char pbuf[4096];
                        memcpy(pbuf, pb->data, (size_t)plen);
                        pbuf[plen] = '\0';
                        int fd = open(pbuf, O_RDONLY);
                        if (fd < 0) {
                            vm_push(vm, val_int(-2));
                        } else {
                            struct stat st;
                            if (fstat(fd, &st) != 0 || st.st_size <= 0) {
                                close(fd);
                                vm_push(vm, val_int(-3));
                            } else {
                                void *mm = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
                                if (mm == MAP_FAILED) {
                                    close(fd);
                                    vm_push(vm, val_int(-4));
                                } else {
                                    ((int64_t *)ma->data)[0] = (int64_t)fd;
                                    ((int64_t *)ma->data)[1] = (int64_t)st.st_size;
                                    ((int64_t *)ma->data)[2] = (int64_t)(uintptr_t)mm;
                                    vm_push(vm, val_int(0));
                                }
                            }
                        }
                    }
                } else if (strcmp(op, "file_mmap_close") == 0) {
                    ArrayBuf *ma = vm_req_arr(vm, ins->names[0], ARR_I64, "file_mmap_close");
                    if (ma->len < 3) die(2, "file_mmap_close: meta array needs >= 3 elements");
                    jy_pf_sync();
                    int64_t fd = ((int64_t *)ma->data)[0];
                    int64_t sz = ((int64_t *)ma->data)[1];
                    int64_t addr = ((int64_t *)ma->data)[2];
                    if (addr != 0 && sz > 0) munmap((void *)(uintptr_t)addr, (size_t)sz);
                    if (fd >= 0) close((int)fd);
                    ((int64_t *)ma->data)[0] = -1;
                    ((int64_t *)ma->data)[1] = 0;
                    ((int64_t *)ma->data)[2] = 0;
                    vm_push(vm, val_int(0));
                } else if (strcmp(op, "file_madvise") == 0) {
                    ArrayBuf *ma = vm_req_arr(vm, ins->names[0], ARR_I64, "file_madvise");
                    int64_t off = vals[0], len = vals[1], adv_id = vals[2];
                    if (ma->len < 3) die(2, "file_madvise: meta array needs >= 3 elements");
                    int64_t sz = ((int64_t *)ma->data)[1];
                    int64_t addr = ((int64_t *)ma->data)[2];
                    if (addr == 0 || sz <= 0 || off < 0 || off >= sz || len <= 0) {
                        vm_push(vm, val_int(-1));
                    } else {
                        if (len > sz - off) len = sz - off;
                        long pgl = sysconf(_SC_PAGESIZE);
                        uintptr_t pg = (pgl > 0) ? (uintptr_t)pgl : 4096U;
                        uintptr_t s = ((uintptr_t)addr + (uintptr_t)off) & ~(pg - 1U);
                        uintptr_t e = ((uintptr_t)addr + (uintptr_t)off + (uintptr_t)len + pg - 1U) & ~(pg - 1U);
                        int rc = 0;
#ifdef MADV_SEQUENTIAL
                        int madv = MADV_NORMAL;
                        if (adv_id == 1) madv = MADV_RANDOM;
                        else if (adv_id == 2) madv = MADV_SEQUENTIAL;
                        else if (adv_id == 3) madv = MADV_WILLNEED;
                        else if (adv_id == 4) madv = MADV_DONTNEED;
                        rc = madvise((void *)s, (size_t)(e - s), madv);
#else
                        (void)s; (void)e; (void)adv_id;
#endif
                        vm_push(vm, val_int((int64_t)rc));
                    }
                } else if (strcmp(op, "file_prefetch") == 0) {
                    ArrayBuf *ma = vm_req_arr(vm, ins->names[0], ARR_I64, "file_prefetch");
                    int64_t off = vals[0], len = vals[1];
                    if (ma->len < 3) die(2, "file_prefetch: meta array needs >= 3 elements");
                    int64_t sz = ((int64_t *)ma->data)[1];
                    int64_t addr = ((int64_t *)ma->data)[2];
                    if (addr == 0 || sz <= 0 || off < 0 || off >= sz || len <= 0) {
                        vm_push(vm, val_int(-1));
                    } else {
                        if (len > sz - off) len = sz - off;
                        long pgl = sysconf(_SC_PAGESIZE);
                        uintptr_t pg = (pgl > 0) ? (uintptr_t)pgl : 4096U;
                        uintptr_t s = ((uintptr_t)addr + (uintptr_t)off) & ~(pg - 1U);
                        uintptr_t e = ((uintptr_t)addr + (uintptr_t)off + (uintptr_t)len + pg - 1U) & ~(pg - 1U);
                        vm_push(vm, val_int(jy_pf_submit(s, (size_t)(e - s))));
                    }
                } else if (strcmp(op, "file_prefetch_sync") == 0) {
                    (void)jy_pf_sync();
                    vm_push(vm, val_int(0));
                } else if (strcmp(op, "file_pread_async") == 0) {
                    ArrayBuf *ba = vm_req_arr(vm, ins->names[0], ARR_PAK8, "file_pread_async");
                    ArrayBuf *ma = vm_req_arr(vm, ins->names[1], ARR_I64, "file_pread_async");
                    int64_t off = vals[0], len = vals[1];
                    if (ma->len < 2) die(2, "file_pread_async: meta array needs >= 2 elements");
                    int64_t fd = ((int64_t *)ma->data)[0];
                    int64_t sz = ((int64_t *)ma->data)[1];
                    if (fd < 0 || sz <= 0 || off < 0 || off >= sz || len <= 0 || len > sz - off || (size_t)len > ba->nbytes) {
                        vm_push(vm, val_int(-1));
                    } else {
                        vm_push(vm, val_int(jy_pf_submit_op((uintptr_t)ba->data, (size_t)len, 1, (int)fd, off)));
                    }
                } else if (strcmp(op, "file_pread_wait") == 0) {
                    vm_push(vm, val_int(jy_pf_sync()));
                } else if (strcmp(op, "rmsnorm_q8") == 0) {
                    ArrayBuf *oa = vm_req_arr(vm, ins->names[0], ARR_F32, "rmsnorm_q8");
                    ArrayBuf *qa = vm_req_arr(vm, ins->names[1], ARR_PAK8, "rmsnorm_q8");
                    ArrayBuf *sa = vm_req_arr(vm, ins->names[2], ARR_F32, "rmsnorm_q8");
                    ArrayBuf *xa = vm_req_arr(vm, ins->names[3], ARR_F32, "rmsnorm_q8");
                    ArrayBuf *ma = vm_req_arr(vm, ins->names[4], ARR_I64, "rmsnorm_q8");
                    int64_t off = vals[0], typ = vals[1], d = vals[2], do_q8 = vals[4];
                    double eps = 1e-5;
                    uint64_t ebits = (uint64_t)vals[3];
                    memcpy(&eps, &ebits, 8);
                    if (ma->len < 3) die(2, "rmsnorm_q8: meta array needs >= 3 elements");
                    int64_t sz = ((int64_t *)ma->data)[1];
                    int64_t addr = ((int64_t *)ma->data)[2];
                    int64_t esz = (typ == 0) ? 4 : ((typ == 1) ? 2 : 0);
                    int64_t nb = (d > 0) ? ((d + 31) / 32) : 0;
                    if (addr == 0 || esz == 0 || d <= 0 || off < 0 || off > sz || d > (sz - off) / esz ||
                        d > oa->len || d > xa->len || (do_q8 == 1 && ((size_t)d > qa->nbytes || nb > sa->len))) {
                        vm_push(vm, val_int(-1));
                    } else {
                        const float *xp = (const float *)xa->data;
                        float *op_f = (float *)oa->data;
                        uint8_t *qp = (uint8_t *)qa->data;
                        float *sp = (float *)sa->data;
                        const uint8_t *wp = (const uint8_t *)(uintptr_t)addr + off;
                        double ss = 0.0;
                        for (int64_t i = 0; i < d; i++) {
                            double v = (double)xp[i];
                            ss += v * v;
                        }
                        float inv = (float)(1.0 / sqrt(ss / (double)d + eps));
                        if (do_q8 == 1) {
                            for (int64_t b = 0; b < d; b += 32) {
                                int64_t lim = (b + 32 < d) ? (b + 32) : d;
                                float amax = 0.0f;
                                for (int64_t i = b; i < lim; i++) {
                                    float w = 1.0f;
                                    if (typ == 0) {
                                        memcpy(&w, wp + i * 4, 4);
                                    } else {
                                        uint16_t h;
                                        memcpy(&h, wp + i * 2, 2);
                                        w = jy_f16_to_f32(h);
                                    }
                                    float y = xp[i] * inv * w;
                                    op_f[i] = y;
                                    float ay = (y < 0.0f) ? -y : y;
                                    if (ay > amax) amax = ay;
                                }
                                int64_t bi = b >> 5;
                                if (amax == 0.0f) {
                                    sp[bi] = 0.0f;
                                    for (int64_t i = b; i < lim; i++) qp[i] = 0;
                                } else {
                                    float sc = amax / 127.0f;
                                    float iv = 1.0f / sc;
                                    sp[bi] = sc;
                                    for (int64_t i = b; i < lim; i++) qp[i] = jy_q8_round_u8(op_f[i] * iv);
                                }
                            }
                        } else {
                            for (int64_t i = 0; i < d; i++) {
                                float w = 1.0f;
                                if (typ == 0) {
                                    memcpy(&w, wp + i * 4, 4);
                                } else {
                                    uint16_t h;
                                    memcpy(&h, wp + i * 2, 2);
                                    w = jy_f16_to_f32(h);
                                }
                                op_f[i] = xp[i] * inv * w;
                            }
                        }
                        vm_push(vm, val_int(0));
                    }
                } else if (strcmp(op, "swiglu_q8") == 0) {
                    ArrayBuf *ga = vm_req_arr(vm, ins->names[0], ARR_F32, "swiglu_q8");
                    ArrayBuf *ua = vm_req_arr(vm, ins->names[1], ARR_F32, "swiglu_q8");
                    ArrayBuf *qa = vm_req_arr(vm, ins->names[2], ARR_PAK8, "swiglu_q8");
                    ArrayBuf *sa = vm_req_arr(vm, ins->names[3], ARR_F32, "swiglu_q8");
                    int64_t n = vals[0], flags = vals[1];
                    int do_q8 = (int)(flags & 1);
                    int do_silu = (int)((flags >> 1) & 1);
                    int64_t nb = (n > 0) ? ((n + 31) / 32) : 0;
                    if (n < 0 || n > ga->len || n > ua->len || (do_q8 && ((size_t)n > qa->nbytes || nb > sa->len))) {
                        vm_push(vm, val_int(-1));
                    } else {
                        float *gp = (float *)ga->data;
                        const float *up = (const float *)ua->data;
                        uint8_t *qp = (uint8_t *)qa->data;
                        float *sp = (float *)sa->data;
                        if (do_q8) {
                            for (int64_t b = 0; b < n; b += 32) {
                                int64_t lim = (b + 32 < n) ? (b + 32) : n;
                                float amax = 0.0f;
                                for (int64_t i = b; i < lim; i++) {
                                    float g = gp[i];
                                    if (do_silu) g = g / (1.0f + expf(-g));
                                    float y = g * up[i];
                                    gp[i] = y;
                                    float ay = (y < 0.0f) ? -y : y;
                                    if (ay > amax) amax = ay;
                                }
                                int64_t bi = b >> 5;
                                if (amax == 0.0f) {
                                    sp[bi] = 0.0f;
                                    for (int64_t i = b; i < lim; i++) qp[i] = 0;
                                } else {
                                    float sc = amax / 127.0f;
                                    float iv = 1.0f / sc;
                                    sp[bi] = sc;
                                    for (int64_t i = b; i < lim; i++) qp[i] = jy_q8_round_u8(gp[i] * iv);
                                }
                            }
                        } else {
                            for (int64_t i = 0; i < n; i++) {
                                float g = gp[i];
                                if (do_silu) g = g / (1.0f + expf(-g));
                                gp[i] = g * up[i];
                            }
                        }
                        vm_push(vm, val_int(0));
                    }
                } else if (strcmp(op, "cpu_caps") == 0) {
                    vm_push(vm, val_int(jy_detect_cpu_caps()));
                } else if (strcmp(op, "set_cpu_mode") == 0) {
                    int64_t m = vals[0];
                    if (m == 1) g_cpu_spin_budget = 0;
                    else if (m == 2) g_cpu_spin_budget = 512;
                    else g_cpu_spin_budget = 64;
                    vm_push(vm, val_int((int64_t)g_cpu_spin_budget));
                } else if (strcmp(op, "pin_big_cores") == 0) {
                    vm_push(vm, val_int(jy_pin_big_cores(vals[0])));
                } else if (strcmp(op, "gemm_mmap") == 0) {
                    ArrayBuf *outa = vm_req_arr(vm, ins->names[0], ARR_F32, "gemm_mmap");
                    ArrayBuf *ma   = vm_req_arr(vm, ins->names[1], ARR_I64, "gemm_mmap");
                    ArrayBuf *xa   = vm_req_arr(vm, ins->names[2], ARR_F32, "gemm_mmap");
                    int64_t aoff = vals[0], rows = vals[1], cols = vals[2], m_tok = vals[3], ttype = vals[4];
                    if (ma->len < 3) die(2, "gemm_mmap: bad meta");
                    int blk_n = 0, blk_b = 0;
                    if (ttype == 100) {
                        int64_t sz = ((int64_t *)ma->data)[1];
                        int64_t addr = ((int64_t *)ma->data)[2];
                        if (rows < 0 || cols <= 0 || m_tok < 1 || m_tok > 32 || aoff < 0 ||
                            rows > outa->len / m_tok || cols > xa->len / m_tok || addr == 0 || aoff > sz) {
                            die(2, "gemm_mmap: invalid jtq2 args");
                        }
                        int r = jy_jtq2_vq2d_gemm((const uint8_t *)(uintptr_t)addr + aoff, sz - aoff,
                                                  rows, cols, m_tok,
                                                  (const float *)xa->data, (float *)outa->data, 1);
                        if (r < 0) die(2, "gemm_mmap: bad jtq2 vq2d tensor");
                        vm_push(vm, val_int(r));
                    } else if (!jy_ttype_info((int)ttype, &blk_n, &blk_b)) {
                        vm_push(vm, val_int(0));
                    } else {
                        int64_t sz = ((int64_t *)ma->data)[1];
                        int64_t addr = ((int64_t *)ma->data)[2];
                        if (rows < 0 || cols <= 0 || m_tok < 1 || m_tok > 32 || (cols % blk_n) != 0 || aoff < 0) {
                            die(2, "gemm_mmap: invalid dims");
                        }
                        if (rows > outa->len / m_tok || cols > xa->len / m_tok) {
                            die(2, "gemm_mmap: buffer out of bounds");
                        }
                        int64_t nb = cols / blk_n;
                        int64_t rb = nb * blk_b;
                        if (addr == 0 || aoff > sz || (rows > 0 && rb > (sz - aoff) / rows)) {
                            die(2, "gemm_mmap: mmap range out of bounds");
                        }
                        const uint8_t *base = (const uint8_t *)(uintptr_t)addr + aoff;
                        const float *xp = (const float *)xa->data;
                        float *outp = (float *)outa->data;
                        float wb[256];
                        for (int64_t r = 0; r < rows; r++) {
                            const uint8_t *rp = base + r * rb;
                            float acc[32] = {0};
                            for (int64_t b = 0; b < nb; b++) {
                                jy_dequant_blk_f32((int)ttype, rp + b * blk_b, wb);
                                int64_t co = b * blk_n;
                                for (int64_t m = 0; m < m_tok; m++) {
                                    const float *xb = xp + m * cols + co;
                                    float s = acc[m];
                                    for (int j = 0; j < blk_n; j++) s += wb[j] * xb[j];
                                    acc[m] = s;
                                }
                            }
                            for (int64_t m = 0; m < m_tok; m++) outp[m * rows + r] = acc[m];
                        }
                        vm_push(vm, val_int(1));
                    }
                } else if (strcmp(op, "qkv_mmap") == 0) {
                    ArrayBuf *oqa = vm_req_arr(vm, ins->names[0], ARR_F32, "qkv_mmap");
                    ArrayBuf *oka = vm_req_arr(vm, ins->names[1], ARR_F32, "qkv_mmap");
                    ArrayBuf *ova = vm_req_arr(vm, ins->names[2], ARR_F32, "qkv_mmap");
                    ArrayBuf *da  = vm_req_arr(vm, ins->names[3], ARR_I64, "qkv_mmap");
                    ArrayBuf *ma  = vm_req_arr(vm, ins->names[4], ARR_I64, "qkv_mmap");
                    ArrayBuf *xa  = vm_req_arr(vm, ins->names[5], ARR_F32, "qkv_mmap");
                    ArrayBuf *qa8 = vm_req_arr(vm, ins->names[6], ARR_PAK8, "qkv_mmap");
                    ArrayBuf *sca = vm_req_arr(vm, ins->names[7], ARR_F32, "qkv_mmap");
                    if (da->len < 11 || ma->len < 3) die(2, "qkv_mmap: bad desc/meta");
                    const int64_t *dc = (const int64_t *)da->data;
                    int64_t cols = dc[9], use_q8 = dc[10];
                    int64_t sz = ((int64_t *)ma->data)[1];
                    int64_t addr = ((int64_t *)ma->data)[2];
                    if (cols <= 0 || cols > xa->len) die(2, "qkv_mmap: invalid cols");
                    int64_t offs[3] = { dc[0], dc[3], dc[6] };
                    int64_t typs[3] = { dc[1], dc[4], dc[7] };
                    int64_t rows[3] = { dc[2], dc[5], dc[8] };
                    ArrayBuf *outs[3] = { oqa, oka, ova };
                    int bns[3] = {0}, bbs[3] = {0};
                    int ok_all = (addr != 0);
                    for (int s = 0; s < 3; s++) {
                        if (rows[s] < 0 || offs[s] < 0) die(2, "qkv_mmap: negative off/rows");
                        if (rows[s] > outs[s]->len) die(2, "qkv_mmap: out buffer too small");
                        if (!jy_ttype_info((int)typs[s], &bns[s], &bbs[s]) || (cols % bns[s]) != 0) {
                            ok_all = 0;
                        } else if (rows[s] > 0) {
                            int64_t nb = cols / bns[s], rb = nb * bbs[s];
                            if (addr == 0 || offs[s] > sz || rb > (sz - offs[s]) / rows[s]) {
                                die(2, "qkv_mmap: mmap range out of bounds");
                            }
                        }
                        if (typs[s] == 8 && use_q8 == 1) {
                            if (cols > qa8->len || (cols / 32) > sca->len) {
                                die(2, "qkv_mmap: q8 act buffer too small");
                            }
                        }
                    }
                    if (!ok_all) {
                        vm_push(vm, val_int(0));
                    } else {
                        const float *xp = (const float *)xa->data;
                        const int8_t *ax = (const int8_t *)qa8->data;
                        const float *asc = (const float *)sca->data;
                        float wb[256];
                        for (int s = 0; s < 3; s++) {
                            int tt = (int)typs[s];
                            int64_t nb = cols / bns[s], rb = nb * bbs[s];
                            const uint8_t *base = (const uint8_t *)(uintptr_t)addr + offs[s];
                            float *optr = (float *)outs[s]->data;
                            for (int64_t r = 0; r < rows[s]; r++) {
                                const uint8_t *rp = base + r * rb;
                                float acc = 0.0f;
                                if (tt == 8 && use_q8 == 1) {
                                    for (int64_t b = 0; b < nb; b++) {
                                        const uint8_t *bp = rp + b * 34;
                                        float wsc = jy_f16_to_f32((uint16_t)bp[0] | ((uint16_t)bp[1] << 8));
                                        int32_t dp = 0;
                                        const int8_t *wq = (const int8_t *)(bp + 2);
                                        const int8_t *xq = ax + b * 32;
                                        for (int j = 0; j < 32; j++) dp += (int32_t)wq[j] * (int32_t)xq[j];
                                        acc += (wsc * asc[b]) * (float)dp;
                                    }
                                } else {
                                    for (int64_t b = 0; b < nb; b++) {
                                        jy_dequant_blk_f32(tt, rp + b * bbs[s], wb);
                                        const float *xb = xp + b * bns[s];
                                        for (int j = 0; j < bns[s]; j++) acc += wb[j] * xb[j];
                                    }
                                }
                                optr[r] = acc;
                            }
                        }
                        vm_push(vm, val_int(1));
                    }
                } else if (strcmp(op, "gqa_attn_kv") == 0) {
                    ArrayBuf *atta = vm_req_arr(vm, ins->names[0], ARR_F32, "gqa_attn_kv");
                    ArrayBuf *qa   = vm_req_arr(vm, ins->names[1], ARR_F32, "gqa_attn_kv");
                    ArrayBuf *ka   = vm_req_arr(vm, ins->names[2], ARR_PAK8, "gqa_attn_kv");
                    ArrayBuf *va   = vm_req_arr(vm, ins->names[3], ARR_PAK8, "gqa_attn_kv");
                    ArrayBuf *ksa  = vm_req_arr(vm, ins->names[4], ARR_F32, "gqa_attn_kv");
                    ArrayBuf *vsa  = vm_req_arr(vm, ins->names[5], ARR_F32, "gqa_attn_kv");
                    ArrayBuf *sca  = vm_req_arr(vm, ins->names[6], ARR_F32, "gqa_attn_kv");
                    ArrayBuf *sta  = vm_req_arr(vm, ins->names[7], ARR_I64, "gqa_attn_kv");
                    if (sta->len < 54) die(2, "gqa_attn_kv: state too short");
                    const int64_t *st = (const int64_t *)sta->data;
                    if (st[9] <= 0 || st[9] > atta->len || st[9] > qa->len) die(2, "gqa_attn_kv: d out of bounds");
                    jy_gqa_attn_core(
                        (float *)atta->data, (const float *)qa->data,
                        (const uint8_t *)ka->data, ka->len,
                        (const uint8_t *)va->data, va->len,
                        (const float *)ksa->data, ksa->len,
                        (const float *)vsa->data, vsa->len,
                        (float *)sca->data, sca->len,
                        st, vals[0], vals[1]
                    );
                    vm_push(vm, val_int(0));
                } else if (strcmp(op, "gqa_attn_mm") == 0) {
                    ArrayBuf *atta = vm_req_arr(vm, ins->names[0], ARR_F32, "gqa_attn_mm");
                    ArrayBuf *qa   = vm_req_arr(vm, ins->names[1], ARR_F32, "gqa_attn_mm");
                    ArrayBuf *km   = vm_req_arr(vm, ins->names[2], ARR_I64, "gqa_attn_mm");
                    ArrayBuf *vm_a = vm_req_arr(vm, ins->names[3], ARR_I64, "gqa_attn_mm");
                    ArrayBuf *ksm  = vm_req_arr(vm, ins->names[4], ARR_I64, "gqa_attn_mm");
                    ArrayBuf *vsm  = vm_req_arr(vm, ins->names[5], ARR_I64, "gqa_attn_mm");
                    ArrayBuf *scm  = vm_req_arr(vm, ins->names[6], ARR_I64, "gqa_attn_mm");
                    ArrayBuf *sta  = vm_req_arr(vm, ins->names[7], ARR_I64, "gqa_attn_mm");
                    if (sta->len < 54 || km->len < 3 || vm_a->len < 3 || ksm->len < 3 || vsm->len < 3 || scm->len < 3) {
                        die(2, "gqa_attn_mm: bad meta");
                    }
                    const int64_t *st = (const int64_t *)sta->data;
                    const int64_t *kd = (const int64_t *)km->data;
                    const int64_t *vd = (const int64_t *)vm_a->data;
                    const int64_t *ksd = (const int64_t *)ksm->data;
                    const int64_t *vsd = (const int64_t *)vsm->data;
                    const int64_t *sd = (const int64_t *)scm->data;
                    if (!kd[2] || !vd[2] || !sd[2]) die(2, "gqa_attn_mm: inactive kv/sc slab");
                    if (st[30] > 0 && (!ksd[2] || !vsd[2])) die(2, "gqa_attn_mm: inactive scale slab");
                    if (st[9] <= 0 || st[9] > atta->len || st[9] > qa->len) die(2, "gqa_attn_mm: d out of bounds");
                    jy_gqa_attn_core(
                        (float *)atta->data, (const float *)qa->data,
                        (const uint8_t *)(uintptr_t)kd[2], kd[1],
                        (const uint8_t *)(uintptr_t)vd[2], vd[1],
                        (const float *)(uintptr_t)ksd[2], ksd[1] / 4,
                        (const float *)(uintptr_t)vsd[2], vsd[1] / 4,
                        (float *)(uintptr_t)sd[2], sd[1] / 4,
                        st, vals[0], vals[1]
                    );
                    vm_push(vm, val_int(0));
                } else if (strcmp(op, "mmap_u8_read") == 0) {
                    ArrayBuf *ma = vm_req_arr(vm, ins->names[0], ARR_I64, "mmap_u8_read");
                    int64_t off = vals[0];
                    if (ma->len < 3) die(2, "mmap_u8_read: meta array needs >= 3 elements");
                    int64_t sz = ((int64_t *)ma->data)[1];
                    int64_t addr = ((int64_t *)ma->data)[2];
                    if (addr == 0 || off < 0 || off >= sz) die(2, "mmap_u8_read: out of bounds");
                    vm_push(vm, val_int((int64_t)((const uint8_t *)(uintptr_t)addr)[off]));
                } else if (strcmp(op, "mmap_copy") == 0) {
                    ArrayBuf *dst = vm_req_arr(vm, ins->names[0], ARR_PAK8, "mmap_copy");
                    ArrayBuf *ma = vm_req_arr(vm, ins->names[1], ARR_I64, "mmap_copy");
                    int64_t doff = vals[0], off = vals[1], n = vals[2];
                    if (ma->len < 3) die(2, "mmap_copy: meta array needs >= 3 elements");
                    int64_t sz = ((int64_t *)ma->data)[1];
                    int64_t addr = ((int64_t *)ma->data)[2];
                    if (addr == 0 || doff < 0 || off < 0 || n < 0 ||
                        (size_t)n > dst->nbytes || (size_t)doff > dst->nbytes - (size_t)n ||
                        off > sz || n > sz - off) {
                        die(2, "mmap_copy: out of bounds");
                    }
                    if (n > 0) memcpy(dst->data + doff, (const uint8_t *)(uintptr_t)addr + off, (size_t)n);
                    vm_push(vm, val_int(n));
                } else if (strcmp(op, "q8_0_matvec_mmap") == 0) {
                    ArrayBuf *outa = vm_req_arr(vm, ins->names[0], ARR_F32, "q8_0_matvec_mmap");
                    ArrayBuf *ma = vm_req_arr(vm, ins->names[1], ARR_I64, "q8_0_matvec_mmap");
                    ArrayBuf *acta = vm_req_arr(vm, ins->names[2], ARR_PAK8, "q8_0_matvec_mmap");
                    ArrayBuf *sca = vm_req_arr(vm, ins->names[3], ARR_F32, "q8_0_matvec_mmap");
                    int64_t aoff = vals[0], rows = vals[1], cols = vals[2];
                    (void)vals[3];
                    if (ma->len < 3) die(2, "q8_0_matvec_mmap: bad meta");
                    int64_t sz = ((int64_t *)ma->data)[1];
                    int64_t addr = ((int64_t *)ma->data)[2];
                    if (rows < 0 || cols <= 0 || (cols % 32) != 0 || aoff < 0 ||
                        rows > outa->len || (size_t)cols > acta->nbytes || (cols / 32) > sca->len) {
                        die(2, "q8_0_matvec_mmap: out of bounds");
                    }
                    int64_t nb = cols / 32;
                    int64_t rb = nb * 34;
                    if (addr == 0 || aoff > sz || (rows > 0 && rb > (sz - aoff) / rows)) {
                        die(2, "q8_0_matvec_mmap: mmap range out of bounds");
                    }
                    const uint8_t *base = (const uint8_t *)(uintptr_t)addr + aoff;
                    const int8_t *ax = (const int8_t *)acta->data;
                    const float *asc = (const float *)sca->data;
                    float *outp = (float *)outa->data;
                    for (int64_t r = 0; r < rows; r++) {
                        const uint8_t *rp = base + r * rb;
                        float acc = 0.0f;
                        for (int64_t b = 0; b < nb; b++) {
                            const uint8_t *bp = rp + b * 34;
                            uint16_t h = (uint16_t)bp[0] | ((uint16_t)bp[1] << 8);
                            float wsc = jy_f16_to_f32(h);
                            int32_t dp = 0;
                            const int8_t *wq = (const int8_t *)(bp + 2);
                            const int8_t *xq = ax + b * 32;
                            for (int j = 0; j < 32; j++) dp += (int32_t)wq[j] * (int32_t)xq[j];
                            acc += (wsc * asc[b]) * (float)dp;
                        }
                        outp[r] = acc;
                    }
                    vm_push(vm, val_int(rows));
                } else if (strcmp(op, "q4_k_matvec_mmap") == 0) {
                    ArrayBuf *outa = vm_req_arr(vm, ins->names[0], ARR_F32, "q4_k_matvec_mmap");
                    ArrayBuf *ma = vm_req_arr(vm, ins->names[1], ARR_I64, "q4_k_matvec_mmap");
                    ArrayBuf *xa = vm_req_arr(vm, ins->names[2], ARR_F32, "q4_k_matvec_mmap");
                    int64_t aoff = vals[0], rows = vals[1], cols = vals[2];
                    (void)vals[3];
                    if (ma->len < 3) die(2, "q4_k_matvec_mmap: bad meta");
                    int64_t sz = ((int64_t *)ma->data)[1];
                    int64_t addr = ((int64_t *)ma->data)[2];
                    if (rows < 0 || cols <= 0 || (cols % 256) != 0 || aoff < 0 ||
                        rows > outa->len || cols > xa->len) {
                        die(2, "q4_k_matvec_mmap: out of bounds");
                    }
                    int64_t nb = cols / 256;
                    int64_t rb = nb * 144;
                    if (addr == 0 || aoff > sz || (rows > 0 && rb > (sz - aoff) / rows)) {
                        die(2, "q4_k_matvec_mmap: mmap range out of bounds");
                    }
                    const uint8_t *base = (const uint8_t *)(uintptr_t)addr + aoff;
                    const float *xp = (const float *)xa->data;
                    float *outp = (float *)outa->data;
                    for (int64_t r = 0; r < rows; r++) {
                        const uint8_t *rp = base + r * rb;
                        float acc = 0.0f;
                        for (int64_t b = 0; b < nb; b++) {
                            const uint8_t *bp = rp + b * 144;
                            float d = jy_f16_to_f32((uint16_t)bp[0] | ((uint16_t)bp[1] << 8));
                            float dmin = jy_f16_to_f32((uint16_t)bp[2] | ((uint16_t)bp[3] << 8));
                            const uint8_t *sc = bp + 4;
                            const uint8_t *qs = bp + 16;
                            int isb = 0;
                            for (int ch = 0; ch < 4; ch++) {
                                uint8_t s1, m1, s2, m2;
                                if (isb < 4) {
                                    s1 = sc[isb] & 63; m1 = sc[isb + 4] & 63;
                                } else {
                                    s1 = (uint8_t)((sc[isb + 4] & 0xF) | ((sc[isb - 4] >> 6) << 4));
                                    m1 = (uint8_t)((sc[isb + 4] >> 4) | ((sc[isb] >> 6) << 4));
                                }
                                if (isb + 1 < 4) {
                                    s2 = sc[isb + 1] & 63; m2 = sc[isb + 5] & 63;
                                } else {
                                    s2 = (uint8_t)((sc[isb + 5] & 0xF) | ((sc[isb - 3] >> 6) << 4));
                                    m2 = (uint8_t)((sc[isb + 5] >> 4) | ((sc[isb + 1] >> 6) << 4));
                                }
                                float ds1 = d * (float)s1, dm1 = dmin * (float)m1;
                                float ds2 = d * (float)s2, dm2 = dmin * (float)m2;
                                const float *xb = xp + b * 256 + ch * 64;
                                const uint8_t *qp = qs + ch * 32;
                                for (int l = 0; l < 32; l++) {
                                    uint8_t bv = qp[l];
                                    acc += (ds1 * (float)(bv & 15) - dm1) * xb[l];
                                    acc += (ds2 * (float)(bv >> 4) - dm2) * xb[32 + l];
                                }
                                isb += 2;
                            }
                        }
                        outp[r] = acc;
                    }
                    vm_push(vm, val_int(rows));
                } else if (strcmp(op, "f16_matvec_mmap") == 0) {
                    ArrayBuf *outa = vm_req_arr(vm, ins->names[0], ARR_F32, "f16_matvec_mmap");
                    ArrayBuf *ma = vm_req_arr(vm, ins->names[1], ARR_I64, "f16_matvec_mmap");
                    ArrayBuf *xa = vm_req_arr(vm, ins->names[2], ARR_F32, "f16_matvec_mmap");
                    int64_t aoff = vals[0], rows = vals[1], cols = vals[2];
                    (void)vals[3];
                    if (ma->len < 3) die(2, "f16_matvec_mmap: bad meta");
                    int64_t sz = ((int64_t *)ma->data)[1];
                    int64_t addr = ((int64_t *)ma->data)[2];
                    if (rows < 0 || cols <= 0 || aoff < 0 || rows > outa->len || cols > xa->len) {
                        die(2, "f16_matvec_mmap: out of bounds");
                    }
                    int64_t rb = cols * 2;
                    if (addr == 0 || aoff > sz || (rows > 0 && rb > (sz - aoff) / rows)) {
                        die(2, "f16_matvec_mmap: mmap range out of bounds");
                    }
                    const uint8_t *base = (const uint8_t *)(uintptr_t)addr + aoff;
                    const float *xp = (const float *)xa->data;
                    float *outp = (float *)outa->data;
                    for (int64_t r = 0; r < rows; r++) {
                        const uint8_t *rp = base + r * rb;
                        float acc = 0.0f;
                        for (int64_t c = 0; c < cols; c++) {
                            uint16_t h = (uint16_t)rp[c * 2] | ((uint16_t)rp[c * 2 + 1] << 8);
                            acc += jy_f16_to_f32(h) * xp[c];
                        }
                        outp[r] = acc;
                    }
                    vm_push(vm, val_int(rows));
                } else if (strcmp(op, "q5_0_matvec_mmap") == 0) {
                    ArrayBuf *outa = vm_req_arr(vm, ins->names[0], ARR_F32, "q5_0_matvec_mmap");
                    ArrayBuf *ma = vm_req_arr(vm, ins->names[1], ARR_I64, "q5_0_matvec_mmap");
                    ArrayBuf *xa = vm_req_arr(vm, ins->names[2], ARR_F32, "q5_0_matvec_mmap");
                    int64_t aoff = vals[0], rows = vals[1], cols = vals[2];
                    (void)vals[3];
                    if (ma->len < 3) die(2, "q5_0_matvec_mmap: bad meta");
                    int64_t sz = ((int64_t *)ma->data)[1];
                    int64_t addr = ((int64_t *)ma->data)[2];
                    if (rows < 0 || cols <= 0 || (cols & 31) != 0 || aoff < 0 || rows > outa->len || cols > xa->len) {
                        die(2, "q5_0_matvec_mmap: out of bounds");
                    }
                    int64_t nb = cols / 32;
                    int64_t rb = nb * 22;
                    if (addr == 0 || aoff > sz || (rows > 0 && rb > (sz - aoff) / rows)) {
                        die(2, "q5_0_matvec_mmap: mmap range out of bounds");
                    }
                    const uint8_t *base = (const uint8_t *)(uintptr_t)addr + aoff;
                    const float *xp = (const float *)xa->data;
                    float *outp = (float *)outa->data;
                    for (int64_t r = 0; r < rows; r++) {
                        const uint8_t *rp = base + r * rb;
                        float acc = 0.0f;
                        for (int64_t b = 0; b < nb; b++) {
                            const uint8_t *bp = rp + b * 22;
                            float d = jy_f16_to_f32((uint16_t)bp[0] | ((uint16_t)bp[1] << 8));
                            uint32_t qh = (uint32_t)bp[2] | ((uint32_t)bp[3] << 8) | ((uint32_t)bp[4] << 16) | ((uint32_t)bp[5] << 24);
                            float bsum = 0.0f;
                            const float *xb = xp + b * 32;
                            for (int j = 0; j < 16; j++) {
                                uint8_t bv = bp[6 + j];
                                int x0 = (int)(bv & 15U) | (int)(((qh >> j) & 1U) << 4);
                                int x1 = (int)(bv >> 4) | (int)(((qh >> (j + 16)) & 1U) << 4);
                                bsum += (float)(x0 - 16) * xb[j];
                                bsum += (float)(x1 - 16) * xb[j + 16];
                            }
                            acc += d * bsum;
                        }
                        outp[r] = acc;
                    }
                    vm_push(vm, val_int(rows));
                } else if (strcmp(op, "q6_k_matvec_mmap") == 0) {
                    ArrayBuf *outa = vm_req_arr(vm, ins->names[0], ARR_F32, "q6_k_matvec_mmap");
                    ArrayBuf *ma = vm_req_arr(vm, ins->names[1], ARR_I64, "q6_k_matvec_mmap");
                    ArrayBuf *xa = vm_req_arr(vm, ins->names[2], ARR_F32, "q6_k_matvec_mmap");
                    int64_t aoff = vals[0], rows = vals[1], cols = vals[2];
                    (void)vals[3];
                    if (ma->len < 3) die(2, "q6_k_matvec_mmap: bad meta");
                    int64_t sz = ((int64_t *)ma->data)[1];
                    int64_t addr = ((int64_t *)ma->data)[2];
                    if (rows < 0 || cols <= 0 || (cols & 255) != 0 || aoff < 0 || rows > outa->len || cols > xa->len) {
                        die(2, "q6_k_matvec_mmap: out of bounds");
                    }
                    int64_t nb = cols / 256;
                    int64_t rb = nb * 210;
                    if (addr == 0 || aoff > sz || (rows > 0 && rb > (sz - aoff) / rows)) {
                        die(2, "q6_k_matvec_mmap: mmap range out of bounds");
                    }
                    const uint8_t *base = (const uint8_t *)(uintptr_t)addr + aoff;
                    const float *xp = (const float *)xa->data;
                    float *outp = (float *)outa->data;
                    for (int64_t r = 0; r < rows; r++) {
                        const uint8_t *rp = base + r * rb;
                        float acc = 0.0f;
                        for (int64_t b = 0; b < nb; b++) {
                            const uint8_t *bp = rp + b * 210;
                            float d = jy_f16_to_f32((uint16_t)bp[208] | ((uint16_t)bp[209] << 8));
                            for (int half_i = 0; half_i < 2; half_i++) {
                                const uint8_t *ql = bp + half_i * 64;
                                const uint8_t *qh = bp + 128 + half_i * 32;
                                const int8_t *sc = (const int8_t *)(bp + 192 + half_i * 8);
                                const float *xh = xp + b * 256 + half_i * 128;
                                for (int l = 0; l < 32; l++) {
                                    int is_b = l >> 4;
                                    uint8_t ql0 = ql[l], ql1 = ql[l + 32], qhv = qh[l];
                                    int q1 = (int)((ql0 & 15U) | (((qhv >> 0) & 3U) << 4)) - 32;
                                    int q2 = (int)((ql1 & 15U) | (((qhv >> 2) & 3U) << 4)) - 32;
                                    int q3 = (int)((ql0 >> 4)  | (((qhv >> 4) & 3U) << 4)) - 32;
                                    int q4 = (int)((ql1 >> 4)  | (((qhv >> 6) & 3U) << 4)) - 32;
                                    acc += d * ((float)(sc[is_b + 0] * q1) * xh[l]);
                                    acc += d * ((float)(sc[is_b + 2] * q2) * xh[l + 32]);
                                    acc += d * ((float)(sc[is_b + 4] * q3) * xh[l + 64]);
                                    acc += d * ((float)(sc[is_b + 6] * q4) * xh[l + 96]);
                                }
                            }
                        }
                        outp[r] = acc;
                    }
                    vm_push(vm, val_int(rows));
                } else if (strcmp(op, "q4_0_matvec_mmap") == 0) {
                    ArrayBuf *outa = vm_req_arr(vm, ins->names[0], ARR_F32, "q4_0_matvec_mmap");
                    ArrayBuf *ma = vm_req_arr(vm, ins->names[1], ARR_I64, "q4_0_matvec_mmap");
                    ArrayBuf *xa = vm_req_arr(vm, ins->names[2], ARR_F32, "q4_0_matvec_mmap");
                    int64_t aoff = vals[0], rows = vals[1], cols = vals[2];
                    (void)vals[3];
                    if (ma->len < 3) die(2, "q4_0_matvec_mmap: bad meta");
                    int64_t sz = ((int64_t *)ma->data)[1];
                    int64_t addr = ((int64_t *)ma->data)[2];
                    if (rows < 0 || cols <= 0 || (cols & 31) != 0 || aoff < 0 || rows > outa->len || cols > xa->len) {
                        die(2, "q4_0_matvec_mmap: out of bounds");
                    }
                    int64_t nb = cols / 32;
                    int64_t rb = nb * 18;
                    if (addr == 0 || aoff > sz || (rows > 0 && rb > (sz - aoff) / rows)) {
                        die(2, "q4_0_matvec_mmap: mmap range out of bounds");
                    }
                    const uint8_t *base = (const uint8_t *)(uintptr_t)addr + aoff;
                    const float *xp = (const float *)xa->data;
                    float *outp = (float *)outa->data;
                    for (int64_t r = 0; r < rows; r++) {
                        const uint8_t *rp = base + r * rb;
                        float acc = 0.0f;
                        for (int64_t b = 0; b < nb; b++) {
                            const uint8_t *bp = rp + b * 18;
                            float d = jy_f16_to_f32((uint16_t)bp[0] | ((uint16_t)bp[1] << 8));
                            float bsum = 0.0f;
                            const float *xb = xp + b * 32;
                            for (int j = 0; j < 16; j++) {
                                uint8_t bv = bp[2 + j];
                                bsum += (float)((int)(bv & 15U) - 8) * xb[j];
                                bsum += (float)((int)(bv >> 4) - 8) * xb[j + 16];
                            }
                            acc += d * bsum;
                        }
                        outp[r] = acc;
                    }
                    vm_push(vm, val_int(rows));
                } else if (strcmp(op, "jtq2_matvec_mmap") == 0 || strcmp(op, "jtq2_matvec_range_mmap") == 0) {
                    int is_range = (strcmp(op, "jtq2_matvec_range_mmap") == 0);
                    ArrayBuf *outa = vm_req_arr(vm, ins->names[0], ARR_F32, op);
                    ArrayBuf *ma = vm_req_arr(vm, ins->names[1], ARR_I64, op);
                    ArrayBuf *xa = vm_req_arr(vm, ins->names[2], ARR_F32, op);
                    int64_t aoff = vals[0];
                    int64_t first_row = is_range ? vals[1] : 0;
                    int64_t rows = is_range ? vals[2] : vals[1];
                    int64_t cols = is_range ? vals[3] : vals[2];
                    (void)(is_range ? vals[4] : vals[3]);
                    if (ma->len < 3) die(2, "jtq2_matvec_mmap: bad meta");
                    int64_t sz = ((int64_t *)ma->data)[1];
                    int64_t addr = ((int64_t *)ma->data)[2];
                    if (first_row < 0 || rows < 0 || cols <= 0 || aoff < 0 || rows > outa->len || cols > xa->len ||
                        addr == 0 || aoff + 0x28 > sz) {
                        die(2, "jtq2_matvec_mmap: out of bounds");
                    }
                    const uint8_t *base = (const uint8_t *)(uintptr_t)addr + aoff;
                    uint32_t j_rows, j_cols, j_rpad, j_cpad, j_flags;
                    uint64_t j_bbytes;
                    memcpy(&j_rows, base + 0x00, 4);
                    memcpy(&j_cols, base + 0x04, 4);
                    memcpy(&j_rpad, base + 0x08, 4);
                    memcpy(&j_cpad, base + 0x0C, 4);
                    memcpy(&j_flags, base + 0x10, 4);
                    memcpy(&j_bbytes, base + 0x20, 8);
                    int64_t end_row = first_row + rows;
                    if (first_row > (int64_t)j_rows || rows > (int64_t)j_rows - first_row || (int64_t)j_cols != cols) {
                        die(2, "jtq2_matvec_mmap: shape mismatch");
                    }
                    if (j_flags & (8u | 256u | 1024u | 2048u | 4096u | JTQ2_FLAG_V9_ANY | JTQ2_FLAG_V10_ANY | JTQ2_FLAG_V11_ANY)) {
                        if (jy_jtq2_vq2d_gemm_range(base, sz - aoff, first_row, rows, cols, 1,
                                                    (const float *)xa->data, (float *)outa->data, 0) != 1) {
                            die(2, (j_flags & JTQ2_FLAG_V11_ANY) ? "jtq2_matvec_mmap: bad jtq11/12 tensor" :
                                   (j_flags & JTQ2_FLAG_V10_ANY) ? "jtq2_matvec_mmap: bad jtq10 tensor" :
                                   (j_flags & JTQ2_FLAG_V9_ANY) ? "jtq2_matvec_mmap: bad jtq9 tensor" :
                                   (j_flags & 4096u) ? "jtq2_matvec_mmap: bad jtq3 zidx tensor" :
                                   (j_flags & 2048u) ? "jtq2_matvec_mmap: bad jtq8k tensor" :
                                   (j_flags & 1024u) ? "jtq2_matvec_mmap: bad jtq4k tensor" :
                                   (j_flags & 256u)  ? "jtq2_matvec_mmap: bad jtq2k tensor" :
                                                       "jtq2_matvec_mmap: bad vq2d tensor");
                        }
                        vm_push(vm, val_int(rows));
                    } else if (j_flags & 64u) {
                        /* Fast zero-entropy JTQ4 (VQ4, 18 B/32 weights = 4.500 bpw) */
                        uint32_t nb = j_cpad / 32u;
                        size_t row_b = (size_t)nb * 18u;
                        if (aoff + 0x28 + end_row * (int64_t)row_b > sz) {
                            die(2, "jtq2_matvec_mmap: bad vq4 tensor");
                        }
                        const float *xp = (const float *)xa->data;
                        float *outp = (float *)outa->data;
                        const uint8_t *bp0 = base + 0x28;
                        for (int64_t ri = 0; ri < rows; ri++) {
                            int64_t r = first_row + ri;
                            const uint8_t *rp = bp0 + (size_t)r * row_b;
                            float acc = 0.0f;
                            for (uint32_t b = 0; b < nb; b++) {
                                const uint8_t *bp = rp + (size_t)b * 18u;
                                uint16_t df; memcpy(&df, bp, 2);
                                float d = jy_f16_to_f32(df);
                                uint32_t cbase = b * 32u;
                                float s = 0.0f;
                                for (uint32_t i = 0; i < 16u; i++) {
                                    uint8_t pv = bp[2u + i];
                                    if (cbase + i < (uint32_t)cols)
                                        s += (float)((int)(pv & 0xFu) - 8) * xp[cbase + i];
                                    if (cbase + 16u + i < (uint32_t)cols)
                                        s += (float)((int)(pv >> 4) - 8) * xp[cbase + 16u + i];
                                }
                                acc += d * s;
                            }
                            outp[ri] = acc;
                        }
                        vm_push(vm, val_int(rows));
                    } else if (j_flags & 128u) {
                        /* Fast zero-entropy JTQ8 (IQ8, 34 B/32 weights = 8.500 bpw) */
                        uint32_t nb = j_cpad / 32u;
                        size_t row_b = (size_t)nb * 34u;
                        if (aoff + 0x28 + end_row * (int64_t)row_b > sz) {
                            die(2, "jtq2_matvec_mmap: bad iq8 tensor");
                        }
                        const float *xp = (const float *)xa->data;
                        float *outp = (float *)outa->data;
                        const uint8_t *bp0 = base + 0x28;
                        for (int64_t ri = 0; ri < rows; ri++) {
                            int64_t r = first_row + ri;
                            const uint8_t *rp = bp0 + (size_t)r * row_b;
                            float acc = 0.0f;
                            for (uint32_t b = 0; b < nb; b++) {
                                const uint8_t *bp = rp + (size_t)b * 34u;
                                uint16_t df; memcpy(&df, bp, 2);
                                float d = jy_f16_to_f32(df);
                                uint32_t cbase = b * 32u;
                                float s = 0.0f;
                                for (uint32_t i = 0; i < 32u; i++) {
                                    if (cbase + i < (uint32_t)cols)
                                        s += (float)((int8_t)bp[2u + i]) * xp[cbase + i];
                                }
                                acc += d * s;
                            }
                            outp[ri] = acc;
                        }
                        vm_push(vm, val_int(rows));
                    } else {
                    if (aoff + 0x2028 > sz) die(2, "jtq2_matvec_mmap: out of bounds");
                    if ((int64_t)j_rows < rows || (int64_t)j_cols != cols) {
                        die(2, "jtq2_matvec_mmap: shape mismatch");
                    }
                    const uint32_t *j_tbl = (const uint32_t *)(base + 0x28);
                    size_t j_cur = 0x2028u;
                    const uint16_t *j_dimp = NULL;
                    if (j_flags & 1u) {
                        size_t d_sz = ((size_t)j_cpad * 2u + 7u) & ~7u;
                        if (aoff + (int64_t)(j_cur + d_sz) > sz) die(2, "jtq2_matvec_mmap: bad d_imp");
                        j_dimp = (const uint16_t *)(base + j_cur);
                        j_cur += d_sz;
                    }
                    uint32_t j_nt = j_rpad / 4u;
                    size_t to_sz = ((size_t)(j_nt + 1u) * 4u + 7u) & ~7u;
                    if (aoff + (int64_t)(j_cur + to_sz + j_bbytes) > sz) {
                        die(2, "jtq2_matvec_mmap: truncated tensor");
                    }
                    const uint32_t *j_toff = (const uint32_t *)(base + j_cur);
                    const uint8_t *j_blob = base + j_cur + to_sz;
                    const float *xp = (const float *)xa->data;
                    float *outp = (float *)outa->data;
                    int8_t *j_xi8 = (int8_t *)calloc(j_cpad, 1);
                    if (!j_xi8) die(2, "jtq2_matvec_mmap: oom");
                    float j_mx = 0.0f;
                    for (uint32_t jc = 0; jc < j_cols; jc++) {
                        float jv = xp[jc];
                        if (j_dimp) {
                            float jd = jy_f16_to_f32(j_dimp[jc]);
                            if (jd != 0.0f) jv /= jd;
                        }
                        float ja = fabsf(jv);
                        if (ja > j_mx) j_mx = ja;
                    }
                    float j_xs = (j_mx > 0.0f) ? (j_mx / 127.0f) : 1.0f;
                    float j_inv = 1.0f / j_xs;
                    for (uint32_t jc = 0; jc < j_cols; jc++) {
                        float jv = xp[jc];
                        if (j_dimp) {
                            float jd = jy_f16_to_f32(j_dimp[jc]);
                            if (jd != 0.0f) jv /= jd;
                        }
                        int jq = (int)lrintf(jv * j_inv);
                        if (jq > 127) jq = 127;
                        if (jq < -127) jq = -127;
                        j_xi8[jc] = (int8_t)jq;
                    }
                    uint32_t j_np = j_cpad / 2u;
                    uint32_t j_ti0 = (uint32_t)(first_row / 4);
                    uint32_t j_tie = (uint32_t)((end_row + 3) / 4);
                    if (j_tie > j_nt) j_tie = j_nt;
                    for (uint32_t jti = j_ti0; jti < j_tie; jti++) {
                        const uint8_t *jtp = j_blob + j_toff[jti];
                        const uint8_t *jte = j_blob + j_toff[jti + 1u];
                        uint16_t js[4], jrs[4], jnpe, jnfe;
                        uint32_t jsa;
                        memcpy(js, jtp, 8);
                        memcpy(jrs, jtp + 8, 8);
                        memcpy(&jsa, jtp + 16, 4);
                        memcpy(&jnpe, jtp + 20, 2);
                        memcpy(&jnfe, jtp + 22, 2);
                        const uint8_t *jb0 = jtp + 24;
                        const uint8_t *jb1 = jb0 + jsa;
                        const uint16_t *jfesc = (const uint16_t *)(jte - (size_t)jnfe * 2u);
                        const int8_t *jpesc = (const int8_t *)((const uint8_t *)jfesc - (size_t)jnpe * 2u);
                        size_t jp0 = 0, jp1 = 0, jpei = 0, jfei = 0;
                        int32_t jacc[4] = {0, 0, 0, 0};
                        float je[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                        if (j_flags & 4u) {
                            for (uint32_t jc = 0; jc < j_cpad; jc++) {
                                uint64_t jw0, jw1;
                                memcpy(&jw0, jb0 + (jp0 >> 3), 8); jw0 >>= (jp0 & 7);
                                memcpy(&jw1, jb1 + (jp1 >> 3), 8); jw1 >>= (jp1 & 7);
                                int32_t jxv = (int32_t)j_xi8[jc];
                                uint32_t je_raw[4] = { j_tbl[js[0]], j_tbl[js[1]], j_tbl[js[2]], j_tbl[js[3]] };
                                for (int jl = 0; jl < 4; jl++) {
                                    int8_t jq0 = (int8_t)((je_raw[jl] >> 16) & 0xFFu);
                                    if (jq0 == -128) {
                                        float jxf = (jc < j_cols) ? xp[jc] : 0.0f;
                                        if (j_dimp) {
                                            float jd = jy_f16_to_f32(j_dimp[jc]);
                                            if (jd != 0.0f) jxf /= jd;
                                        }
                                        je[jl] += jy_f16_to_f32(jfesc[jfei++]) * jxf;
                                    } else {
                                        jacc[jl] += (int32_t)jq0 * jxv;
                                    }
                                    uint32_t jnb = (je_raw[jl] >> 11) & 15u;
                                    uint32_t jbs = je_raw[jl] & 2047u;
                                    uint64_t jw = (jl < 2) ? jw0 : jw1;
                                    js[jl] = (uint16_t)(jbs + (uint32_t)(jw & ((1u << jnb) - 1u)));
                                    if (jl == 0) { jw0 >>= jnb; jp0 += jnb; }
                                    else if (jl == 1) { jp0 += jnb; }
                                    else if (jl == 2) { jw1 >>= jnb; jp1 += jnb; }
                                    else { jp1 += jnb; }
                                }
                            }
                        } else {
                            for (uint32_t jp = 0; jp < j_np; jp++) {
                                uint64_t jw0, jw1;
                                memcpy(&jw0, jb0 + (jp0 >> 3), 8); jw0 >>= (jp0 & 7);
                                memcpy(&jw1, jb1 + (jp1 >> 3), 8); jw1 >>= (jp1 & 7);
                                uint32_t jc0 = jp * 2u, jc1 = jc0 + 1u;
                                int32_t jx0 = (int32_t)j_xi8[jc0], jx1 = (int32_t)j_xi8[jc1];
                                uint32_t je_raw[4] = { j_tbl[js[0]], j_tbl[js[1]], j_tbl[js[2]], j_tbl[js[3]] };
                                for (int jl = 0; jl < 4; jl++) {
                                    int8_t jq0 = (int8_t)((je_raw[jl] >> 16) & 0xFFu);
                                    int8_t jq1 = (int8_t)((je_raw[jl] >> 24) & 0xFFu);
                                    if (jq0 == -128) {
                                        int8_t pq0 = jpesc[jpei * 2u], pq1 = jpesc[jpei * 2u + 1u];
                                        jpei++;
                                        if (pq0 == -128) {
                                            float jxf = (jc0 < j_cols) ? xp[jc0] : 0.0f;
                                            if (j_dimp) { float jd = jy_f16_to_f32(j_dimp[jc0]); if (jd != 0.0f) jxf /= jd; }
                                            je[jl] += jy_f16_to_f32(jfesc[jfei++]) * jxf;
                                        } else jacc[jl] += (int32_t)pq0 * jx0;
                                        if (pq1 == -128) {
                                            float jxf = (jc1 < j_cols) ? xp[jc1] : 0.0f;
                                            if (j_dimp) { float jd = jy_f16_to_f32(j_dimp[jc1]); if (jd != 0.0f) jxf /= jd; }
                                            je[jl] += jy_f16_to_f32(jfesc[jfei++]) * jxf;
                                        } else jacc[jl] += (int32_t)pq1 * jx1;
                                    } else {
                                        jacc[jl] += (int32_t)jq0 * jx0 + (int32_t)jq1 * jx1;
                                    }
                                    uint32_t jnb = (je_raw[jl] >> 11) & 15u;
                                    uint32_t jbs = je_raw[jl] & 2047u;
                                    uint64_t jw = (jl < 2) ? jw0 : jw1;
                                    js[jl] = (uint16_t)(jbs + (uint32_t)(jw & ((1u << jnb) - 1u)));
                                    if (jl == 0) { jw0 >>= jnb; jp0 += jnb; }
                                    else if (jl == 1) { jp0 += jnb; }
                                    else if (jl == 2) { jw1 >>= jnb; jp1 += jnb; }
                                    else { jp1 += jnb; }
                                }
                            }
                        }
                        for (int jl = 0; jl < 4; jl++) {
                            int64_t jr = (int64_t)jti * 4 + jl;
                            if (jr >= first_row && jr < end_row) {
                                outp[jr - first_row] = (float)jacc[jl] * (jy_f16_to_f32(jrs[jl]) * j_xs) + je[jl];
                            }
                        }
                    }
                    free(j_xi8);
                    vm_push(vm, val_int(rows));
                    }
                } else if (strcmp(op, "q3_k_matvec_mmap") == 0) {
                    ArrayBuf *outa = vm_req_arr(vm, ins->names[0], ARR_F32, "q3_k_matvec_mmap");
                    ArrayBuf *ma = vm_req_arr(vm, ins->names[1], ARR_I64, "q3_k_matvec_mmap");
                    ArrayBuf *xa = vm_req_arr(vm, ins->names[2], ARR_F32, "q3_k_matvec_mmap");
                    int64_t aoff = vals[0], rows = vals[1], cols = vals[2];
                    (void)vals[3];
                    if (ma->len < 3) die(2, "q3_k_matvec_mmap: bad meta");
                    int64_t sz = ((int64_t *)ma->data)[1];
                    int64_t addr = ((int64_t *)ma->data)[2];
                    if (rows < 0 || cols <= 0 || (cols & 255) != 0 || aoff < 0 || rows > outa->len || cols > xa->len) {
                        die(2, "q3_k_matvec_mmap: out of bounds");
                    }
                    int64_t nb = cols / 256;
                    int64_t rb = nb * 110;
                    if (addr == 0 || aoff > sz || (rows > 0 && rb > (sz - aoff) / rows)) {
                        die(2, "q3_k_matvec_mmap: mmap range out of bounds");
                    }
                    const uint8_t *base = (const uint8_t *)(uintptr_t)addr + aoff;
                    const float *xp = (const float *)xa->data;
                    float *outp = (float *)outa->data;
                    for (int64_t r = 0; r < rows; r++) {
                        const uint8_t *rp = base + r * rb;
                        float acc = 0.0f;
                        for (int64_t b = 0; b < nb; b++) {
                            const uint8_t *bp = rp + b * 110;
                            const uint8_t *hm = bp;
                            const uint8_t *qs = bp + 32;
                            uint32_t a0 = (uint32_t)bp[96]  | ((uint32_t)bp[97]  << 8) | ((uint32_t)bp[98]  << 16) | ((uint32_t)bp[99]  << 24);
                            uint32_t a1 = (uint32_t)bp[100] | ((uint32_t)bp[101] << 8) | ((uint32_t)bp[102] << 16) | ((uint32_t)bp[103] << 24);
                            uint32_t a2 = (uint32_t)bp[104] | ((uint32_t)bp[105] << 8) | ((uint32_t)bp[106] << 16) | ((uint32_t)bp[107] << 24);
                            const uint32_t km1 = 0x03030303U, km2 = 0x0F0F0F0FU;
                            uint32_t aux[4];
                            aux[0] = (a0 & km2) | (((a2 >> 0) & km1) << 4);
                            aux[1] = (a1 & km2) | (((a2 >> 2) & km1) << 4);
                            aux[2] = ((a0 >> 4) & km2) | (((a2 >> 4) & km1) << 4);
                            aux[3] = ((a1 >> 4) & km2) | (((a2 >> 6) & km1) << 4);
                            int sc_i[16];
                            for (int k = 0; k < 16; k++) sc_i[k] = (int)((aux[k >> 2] >> ((k & 3) * 8)) & 0xFFU) - 32;
                            float d = jy_f16_to_f32((uint16_t)bp[108] | ((uint16_t)bp[109] << 8));
                            int is = 0;
                            uint8_t m = 1;
                            const float *xb = xp + b * 256;
                            for (int n = 0; n < 2; n++) {
                                const uint8_t *qp = qs + n * 32;
                                for (int shift = 0; shift < 8; shift += 2) {
                                    float dl = d * (float)sc_i[is++];
                                    for (int l = 0; l < 16; l++) {
                                        int qv = (int)((qp[l] >> shift) & 3U) - ((hm[l] & m) ? 0 : 4);
                                        acc += dl * (float)qv * xb[l];
                                    }
                                    dl = d * (float)sc_i[is++];
                                    for (int l = 0; l < 16; l++) {
                                        int qv = (int)((qp[16 + l] >> shift) & 3U) - ((hm[16 + l] & m) ? 0 : 4);
                                        acc += dl * (float)qv * xb[16 + l];
                                    }
                                    m = (uint8_t)(m << 1);
                                    xb += 32;
                                }
                            }
                        }
                        outp[r] = acc;
                    }
                    vm_push(vm, val_int(rows));
                } else if (strcmp(op, "iq4_xs_matvec_mmap") == 0) {
                    static const int8_t kv_iq4nl[16] = {
                        -127, -104, -83, -65, -49, -35, -22, -10,
                           1,   13,  25,  38,  53,  69,  89, 113
                    };
                    ArrayBuf *outa = vm_req_arr(vm, ins->names[0], ARR_F32, "iq4_xs_matvec_mmap");
                    ArrayBuf *ma = vm_req_arr(vm, ins->names[1], ARR_I64, "iq4_xs_matvec_mmap");
                    ArrayBuf *xa = vm_req_arr(vm, ins->names[2], ARR_F32, "iq4_xs_matvec_mmap");
                    int64_t aoff = vals[0], rows = vals[1], cols = vals[2];
                    (void)vals[3];
                    if (ma->len < 3) die(2, "iq4_xs_matvec_mmap: bad meta");
                    int64_t sz = ((int64_t *)ma->data)[1];
                    int64_t addr = ((int64_t *)ma->data)[2];
                    if (rows < 0 || cols <= 0 || (cols & 255) != 0 || aoff < 0 || rows > outa->len || cols > xa->len) {
                        die(2, "iq4_xs_matvec_mmap: out of bounds");
                    }
                    int64_t nb = cols / 256;
                    int64_t rb = nb * 136;
                    if (addr == 0 || aoff > sz || (rows > 0 && rb > (sz - aoff) / rows)) {
                        die(2, "iq4_xs_matvec_mmap: mmap range out of bounds");
                    }
                    const uint8_t *base = (const uint8_t *)(uintptr_t)addr + aoff;
                    const float *xp = (const float *)xa->data;
                    float *outp = (float *)outa->data;
                    for (int64_t r = 0; r < rows; r++) {
                        const uint8_t *rp = base + r * rb;
                        float acc = 0.0f;
                        for (int64_t b = 0; b < nb; b++) {
                            const uint8_t *bp = rp + b * 136;
                            float d = jy_f16_to_f32((uint16_t)bp[0] | ((uint16_t)bp[1] << 8));
                            uint16_t sc_h = (uint16_t)bp[2] | ((uint16_t)bp[3] << 8);
                            const uint8_t *sc_l = bp + 4;
                            const uint8_t *qs = bp + 8;
                            for (int ib = 0; ib < 8; ib++) {
                                int ls = (int)((sc_l[ib >> 1] >> (4 * (ib & 1))) & 15U) | (int)(((sc_h >> (2 * ib)) & 3U) << 4);
                                float dl = d * (float)(ls - 32);
                                const uint8_t *qp = qs + ib * 16;
                                const float *xb = xp + b * 256 + ib * 32;
                                float bsum = 0.0f;
                                for (int j = 0; j < 16; j++) {
                                    uint8_t bv = qp[j];
                                    bsum += (float)kv_iq4nl[bv & 15U] * xb[j];
                                    bsum += (float)kv_iq4nl[bv >> 4] * xb[j + 16];
                                }
                                acc += dl * bsum;
                            }
                        }
                        outp[r] = acc;
                    }
                    vm_push(vm, val_int(rows));
                } else if (strcmp(op, "iq4_nl_matvec_mmap") == 0) {
                    static const int8_t kv_iq4nl[16] = {
                        -127, -104, -83, -65, -49, -35, -22, -10,
                           1,   13,  25,  38,  53,  69,  89, 113
                    };
                    ArrayBuf *outa = vm_req_arr(vm, ins->names[0], ARR_F32, "iq4_nl_matvec_mmap");
                    ArrayBuf *ma = vm_req_arr(vm, ins->names[1], ARR_I64, "iq4_nl_matvec_mmap");
                    ArrayBuf *xa = vm_req_arr(vm, ins->names[2], ARR_F32, "iq4_nl_matvec_mmap");
                    int64_t aoff = vals[0], rows = vals[1], cols = vals[2];
                    (void)vals[3];
                    if (ma->len < 3) die(2, "iq4_nl_matvec_mmap: bad meta");
                    int64_t sz = ((int64_t *)ma->data)[1];
                    int64_t addr = ((int64_t *)ma->data)[2];
                    if (rows < 0 || cols <= 0 || (cols & 31) != 0 || aoff < 0 || rows > outa->len || cols > xa->len) {
                        die(2, "iq4_nl_matvec_mmap: out of bounds");
                    }
                    int64_t nb = cols / 32;
                    int64_t rb = nb * 18;
                    if (addr == 0 || aoff > sz || (rows > 0 && rb > (sz - aoff) / rows)) {
                        die(2, "iq4_nl_matvec_mmap: mmap range out of bounds");
                    }
                    const uint8_t *base = (const uint8_t *)(uintptr_t)addr + aoff;
                    const float *xp = (const float *)xa->data;
                    float *outp = (float *)outa->data;
                    for (int64_t r = 0; r < rows; r++) {
                        const uint8_t *rp = base + r * rb;
                        float acc = 0.0f;
                        for (int64_t b = 0; b < nb; b++) {
                            const uint8_t *bp = rp + b * 18;
                            float d = jy_f16_to_f32((uint16_t)bp[0] | ((uint16_t)bp[1] << 8));
                            const float *xb = xp + b * 32;
                            float bsum = 0.0f;
                            for (int j = 0; j < 16; j++) {
                                uint8_t bv = bp[2 + j];
                                bsum += (float)kv_iq4nl[bv & 15U] * xb[j];
                                bsum += (float)kv_iq4nl[bv >> 4] * xb[j + 16];
                            }
                            acc += d * bsum;
                        }
                        outp[r] = acc;
                    }
                    vm_push(vm, val_int(rows));
                } else if (strcmp(op, "q4_1_matvec_mmap") == 0) {
                    ArrayBuf *outa = vm_req_arr(vm, ins->names[0], ARR_F32, "q4_1_matvec_mmap");
                    ArrayBuf *ma = vm_req_arr(vm, ins->names[1], ARR_I64, "q4_1_matvec_mmap");
                    ArrayBuf *xa = vm_req_arr(vm, ins->names[2], ARR_F32, "q4_1_matvec_mmap");
                    int64_t aoff = vals[0], rows = vals[1], cols = vals[2];
                    (void)vals[3];
                    if (ma->len < 3) die(2, "q4_1_matvec_mmap: bad meta");
                    int64_t sz = ((int64_t *)ma->data)[1];
                    int64_t addr = ((int64_t *)ma->data)[2];
                    if (rows < 0 || cols <= 0 || (cols & 31) != 0 || aoff < 0 || rows > outa->len || cols > xa->len) {
                        die(2, "q4_1_matvec_mmap: out of bounds");
                    }
                    int64_t nb = cols / 32;
                    int64_t rb = nb * 20;
                    if (addr == 0 || aoff > sz || (rows > 0 && rb > (sz - aoff) / rows)) {
                        die(2, "q4_1_matvec_mmap: mmap range out of bounds");
                    }
                    const uint8_t *base = (const uint8_t *)(uintptr_t)addr + aoff;
                    const float *xp = (const float *)xa->data;
                    float *outp = (float *)outa->data;
                    for (int64_t r = 0; r < rows; r++) {
                        const uint8_t *rp = base + r * rb;
                        float acc = 0.0f;
                        for (int64_t b = 0; b < nb; b++) {
                            const uint8_t *bp = rp + b * 20;
                            float d = jy_f16_to_f32((uint16_t)bp[0] | ((uint16_t)bp[1] << 8));
                            float m = jy_f16_to_f32((uint16_t)bp[2] | ((uint16_t)bp[3] << 8));
                            const float *xb = xp + b * 32;
                            float bsum = 0.0f, xsum = 0.0f;
                            for (int j = 0; j < 16; j++) {
                                uint8_t bv = bp[4 + j];
                                bsum += (float)(bv & 15U) * xb[j];
                                bsum += (float)(bv >> 4) * xb[j + 16];
                                xsum += xb[j] + xb[j + 16];
                            }
                            acc += d * bsum + m * xsum;
                        }
                        outp[r] = acc;
                    }
                    vm_push(vm, val_int(rows));
                } else if (strcmp(op, "q5_1_matvec_mmap") == 0) {
                    ArrayBuf *outa = vm_req_arr(vm, ins->names[0], ARR_F32, "q5_1_matvec_mmap");
                    ArrayBuf *ma = vm_req_arr(vm, ins->names[1], ARR_I64, "q5_1_matvec_mmap");
                    ArrayBuf *xa = vm_req_arr(vm, ins->names[2], ARR_F32, "q5_1_matvec_mmap");
                    int64_t aoff = vals[0], rows = vals[1], cols = vals[2];
                    (void)vals[3];
                    if (ma->len < 3) die(2, "q5_1_matvec_mmap: bad meta");
                    int64_t sz = ((int64_t *)ma->data)[1];
                    int64_t addr = ((int64_t *)ma->data)[2];
                    if (rows < 0 || cols <= 0 || (cols & 31) != 0 || aoff < 0 || rows > outa->len || cols > xa->len) {
                        die(2, "q5_1_matvec_mmap: out of bounds");
                    }
                    int64_t nb = cols / 32;
                    int64_t rb = nb * 24;
                    if (addr == 0 || aoff > sz || (rows > 0 && rb > (sz - aoff) / rows)) {
                        die(2, "q5_1_matvec_mmap: mmap range out of bounds");
                    }
                    const uint8_t *base = (const uint8_t *)(uintptr_t)addr + aoff;
                    const float *xp = (const float *)xa->data;
                    float *outp = (float *)outa->data;
                    for (int64_t r = 0; r < rows; r++) {
                        const uint8_t *rp = base + r * rb;
                        float acc = 0.0f;
                        for (int64_t b = 0; b < nb; b++) {
                            const uint8_t *bp = rp + b * 24;
                            float d = jy_f16_to_f32((uint16_t)bp[0] | ((uint16_t)bp[1] << 8));
                            float m = jy_f16_to_f32((uint16_t)bp[2] | ((uint16_t)bp[3] << 8));
                            uint32_t qh = (uint32_t)bp[4] | ((uint32_t)bp[5] << 8) | ((uint32_t)bp[6] << 16) | ((uint32_t)bp[7] << 24);
                            const float *xb = xp + b * 32;
                            float bsum = 0.0f, xsum = 0.0f;
                            for (int j = 0; j < 16; j++) {
                                uint8_t bv = bp[8 + j];
                                int q0 = (int)(bv & 15U) | (int)(((qh >> j) & 1U) << 4);
                                int q1 = (int)(bv >> 4) | (int)(((qh >> (j + 16)) & 1U) << 4);
                                bsum += (float)q0 * xb[j];
                                bsum += (float)q1 * xb[j + 16];
                                xsum += xb[j] + xb[j + 16];
                            }
                            acc += d * bsum + m * xsum;
                        }
                        outp[r] = acc;
                    }
                    vm_push(vm, val_int(rows));
                } else if (strcmp(op, "q5_k_matvec_mmap") == 0) {
                    ArrayBuf *outa = vm_req_arr(vm, ins->names[0], ARR_F32, "q5_k_matvec_mmap");
                    ArrayBuf *ma = vm_req_arr(vm, ins->names[1], ARR_I64, "q5_k_matvec_mmap");
                    ArrayBuf *xa = vm_req_arr(vm, ins->names[2], ARR_F32, "q5_k_matvec_mmap");
                    int64_t aoff = vals[0], rows = vals[1], cols = vals[2];
                    (void)vals[3];
                    if (ma->len < 3) die(2, "q5_k_matvec_mmap: bad meta");
                    int64_t sz = ((int64_t *)ma->data)[1];
                    int64_t addr = ((int64_t *)ma->data)[2];
                    if (rows < 0 || cols <= 0 || (cols & 255) != 0 || aoff < 0 || rows > outa->len || cols > xa->len) {
                        die(2, "q5_k_matvec_mmap: out of bounds");
                    }
                    int64_t nb = cols / 256;
                    int64_t rb = nb * 176;
                    if (addr == 0 || aoff > sz || (rows > 0 && rb > (sz - aoff) / rows)) {
                        die(2, "q5_k_matvec_mmap: mmap range out of bounds");
                    }
                    const uint8_t *base = (const uint8_t *)(uintptr_t)addr + aoff;
                    const float *xp = (const float *)xa->data;
                    float *outp = (float *)outa->data;
                    for (int64_t r = 0; r < rows; r++) {
                        const uint8_t *rp = base + r * rb;
                        float acc = 0.0f;
                        for (int64_t b = 0; b < nb; b++) {
                            const uint8_t *bp = rp + b * 176;
                            float d = jy_f16_to_f32((uint16_t)bp[0] | ((uint16_t)bp[1] << 8));
                            float dmin = jy_f16_to_f32((uint16_t)bp[2] | ((uint16_t)bp[3] << 8));
                            const uint8_t *scales = bp + 4;
                            const uint8_t *qh = bp + 16;
                            const uint8_t *ql = bp + 48;
                            uint8_t u1 = 1, u2 = 2;
                            int isb = 0;
                            for (int j = 0; j < 256; j += 64) {
                                uint8_t s1, m1, s2, m2;
                                if (isb < 4) {
                                    s1 = scales[isb] & 63; m1 = scales[isb + 4] & 63;
                                    s2 = scales[isb + 1] & 63; m2 = scales[isb + 5] & 63;
                                } else {
                                    s1 = (uint8_t)((scales[isb + 4] & 0xF) | ((scales[isb - 4] >> 6) << 4));
                                    m1 = (uint8_t)((scales[isb + 4] >> 4) | ((scales[isb] >> 6) << 4));
                                    s2 = (uint8_t)((scales[isb + 5] & 0xF) | ((scales[isb - 3] >> 6) << 4));
                                    m2 = (uint8_t)((scales[isb + 5] >> 4) | ((scales[isb + 1] >> 6) << 4));
                                }
                                float d1 = d * (float)s1, mn1 = dmin * (float)m1;
                                float d2 = d * (float)s2, mn2 = dmin * (float)m2;
                                const float *xb = xp + b * 256 + j;
                                for (int l = 0; l < 32; l++) {
                                    int q0 = (int)(ql[l] & 0x0F) + ((qh[l] & u1) ? 16 : 0);
                                    int q1 = (int)(ql[l] >> 4) + ((qh[l] & u2) ? 16 : 0);
                                    acc += (d1 * (float)q0 - mn1) * xb[l];
                                    acc += (d2 * (float)q1 - mn2) * xb[l + 32];
                                }
                                ql += 32;
                                isb += 2;
                                u1 = (uint8_t)(u1 << 2);
                                u2 = (uint8_t)(u2 << 2);
                            }
                        }
                        outp[r] = acc;
                    }
                    vm_push(vm, val_int(rows));
                } else if (strcmp(op, "iq3_xxs_matvec_mmap") == 0) {
                    ArrayBuf *outa = vm_req_arr(vm, ins->names[0], ARR_F32, "iq3_xxs_matvec_mmap");
                    ArrayBuf *ma = vm_req_arr(vm, ins->names[1], ARR_I64, "iq3_xxs_matvec_mmap");
                    ArrayBuf *xa = vm_req_arr(vm, ins->names[2], ARR_F32, "iq3_xxs_matvec_mmap");
                    int64_t aoff = vals[0], rows = vals[1], cols = vals[2];
                    (void)vals[3];
                    if (ma->len < 3) die(2, "iq3_xxs_matvec_mmap: bad meta");
                    int64_t sz = ((int64_t *)ma->data)[1];
                    int64_t addr = ((int64_t *)ma->data)[2];
                    if (rows < 0 || cols <= 0 || (cols & 255) != 0 || aoff < 0 || rows > outa->len || cols > xa->len) {
                        die(2, "iq3_xxs_matvec_mmap: out of bounds");
                    }
                    int64_t nb = cols / 256;
                    int64_t rb = nb * 98;
                    if (addr == 0 || aoff > sz || (rows > 0 && rb > (sz - aoff) / rows)) {
                        die(2, "iq3_xxs_matvec_mmap: mmap range out of bounds");
                    }
                    const uint8_t *base = (const uint8_t *)(uintptr_t)addr + aoff;
                    const float *xp = (const float *)xa->data;
                    float *outp = (float *)outa->data;
                    for (int64_t r = 0; r < rows; r++) {
                        const uint8_t *rp = base + r * rb;
                        float acc = 0.0f;
                        for (int64_t b = 0; b < nb; b++) {
                            const uint8_t *bp = rp + b * 98;
                            float d = jy_f16_to_f32((uint16_t)bp[0] | ((uint16_t)bp[1] << 8));
                            const uint8_t *qs = bp + 2;
                            const uint8_t *scs = qs + 64;
                            for (int ib32 = 0; ib32 < 8; ib32++) {
                                uint32_t aux32 = 0;
                                memcpy(&aux32, scs + 4 * ib32, 4);
                                float db = d * (0.5f + (float)(aux32 >> 28)) * 0.5f;
                                const float *xb = xp + b * 256 + ib32 * 32;
                                float bsum = 0.0f;
                                for (int l = 0; l < 4; l++) {
                                    uint8_t signs = jy_ksigns_iq2xs[(aux32 >> (7 * l)) & 127U];
                                    uint32_t g1 = jy_iq3xxs_grid[qs[ib32 * 8 + 2 * l + 0]];
                                    uint32_t g2 = jy_iq3xxs_grid[qs[ib32 * 8 + 2 * l + 1]];
                                    for (int j = 0; j < 4; j++) {
                                        float w0 = (float)((g1 >> (8 * j)) & 0xFFU);
                                        float w1 = (float)((g2 >> (8 * j)) & 0xFFU);
                                        if (signs & (1U << j)) w0 = -w0;
                                        if (signs & (1U << (j + 4))) w1 = -w1;
                                        bsum += w0 * xb[l * 8 + j];
                                        bsum += w1 * xb[l * 8 + j + 4];
                                    }
                                }
                                acc += db * bsum;
                            }
                        }
                        outp[r] = acc;
                    }
                    vm_push(vm, val_int(rows));
                } else if (strcmp(op, "mm_alloc_rw") == 0) {
                    ArrayBuf *ma = vm_req_arr(vm, ins->names[0], ARR_I64, "mm_alloc_rw");
                    if (ma->len < 3) die(2, "mm_alloc_rw: meta array needs >= 3 elements");
                    int64_t nbytes = vals[0];
                    int64_t old_sz = ((int64_t *)ma->data)[1];
                    int64_t old_ad = ((int64_t *)ma->data)[2];
                    if (old_ad != 0 && old_sz > 0) munmap((void *)(uintptr_t)old_ad, (size_t)old_sz);
                    ((int64_t *)ma->data)[0] = -1;
                    ((int64_t *)ma->data)[1] = 0;
                    ((int64_t *)ma->data)[2] = 0;
                    if (nbytes <= 0) {
                        vm_push(vm, val_int(-1));
                    } else {
                        size_t pg = 4096U;
                        size_t al = ((size_t)nbytes + pg - 1U) & ~(pg - 1U);
                        void *mm = mmap(NULL, al, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
                        if (mm == MAP_FAILED) {
                            vm_push(vm, val_int(-1));
                        } else {
                            ((int64_t *)ma->data)[0] = 0;
                            ((int64_t *)ma->data)[1] = (int64_t)al;
                            ((int64_t *)ma->data)[2] = (int64_t)(uintptr_t)mm;
                            vm_push(vm, val_int(0));
                        }
                    }
                } else if (strcmp(op, "mm_free") == 0) {
                    ArrayBuf *ma = vm_req_arr(vm, ins->names[0], ARR_I64, "mm_free");
                    if (ma->len < 3) die(2, "mm_free: meta array needs >= 3 elements");
                    int64_t sz = ((int64_t *)ma->data)[1];
                    int64_t ad = ((int64_t *)ma->data)[2];
                    if (ad != 0 && sz > 0) munmap((void *)(uintptr_t)ad, (size_t)sz);
                    ((int64_t *)ma->data)[0] = -1;
                    ((int64_t *)ma->data)[1] = 0;
                    ((int64_t *)ma->data)[2] = 0;
                    vm_push(vm, val_int(0));
                } else if (strcmp(op, "mm_u8_read") == 0) {
                    ArrayBuf *ma = vm_req_arr(vm, ins->names[0], ARR_I64, "mm_u8_read");
                    if (ma->len < 3) die(2, "mm_u8_read: bad meta");
                    int64_t sz = ((int64_t *)ma->data)[1];
                    int64_t ad = ((int64_t *)ma->data)[2];
                    int64_t idx = vals[0];
                    if (ad == 0 || idx < 0 || idx >= sz) die(2, "mm_u8_read: out of bounds");
                    vm_push(vm, val_int((int64_t)((const uint8_t *)(uintptr_t)ad)[idx]));
                } else if (strcmp(op, "mm_u8_write") == 0) {
                    ArrayBuf *ma = vm_req_arr(vm, ins->names[0], ARR_I64, "mm_u8_write");
                    if (ma->len < 3) die(2, "mm_u8_write: bad meta");
                    int64_t sz = ((int64_t *)ma->data)[1];
                    int64_t ad = ((int64_t *)ma->data)[2];
                    int64_t idx = vals[0], bv = vals[1];
                    if (ad == 0 || idx < 0 || idx >= sz) die(2, "mm_u8_write: out of bounds");
                    ((uint8_t *)(uintptr_t)ad)[idx] = (uint8_t)(bv & 255);
                    vm_push(vm, val_int(0));
                } else if (strcmp(op, "mm_f32_read") == 0) {
                    ArrayBuf *ma = vm_req_arr(vm, ins->names[0], ARR_I64, "mm_f32_read");
                    if (ma->len < 3) die(2, "mm_f32_read: bad meta");
                    int64_t sz = ((int64_t *)ma->data)[1];
                    int64_t ad = ((int64_t *)ma->data)[2];
                    int64_t idx = vals[0];
                    if (ad == 0 || idx < 0 || (idx + 1) > sz / 4) die(2, "mm_f32_read: out of bounds");
                    vm_push(vm, val_flt((double)((const float *)(uintptr_t)ad)[idx]));
                } else {
                    die(2, "unknown TR_EXPR: %s", op);
                }
                break;
            }
        }
    }
}

static void vm_init(VM *vm, Prog *pr) {
    memset(vm, 0, sizeof(*vm));
    vm->pr = pr;
    for (size_t i = 0; i < pr->code_len; i++) {
        pr->code[i].cache_arr = NULL;
        pr->code[i].cache_arr_gen = 0;
        pr->code[i].cache_env = NULL;
        pr->code[i].cache_var = NULL;
        pr->code[i].cache_env_gen = 0;
    }
    vm->cur_env = &vm->glob;
    vm->quality = 1; /* default "lossless" (act_g64=1) */
}

static void vm_free(VM *vm) {
    for (size_t i = 0; i < vm->st_len; i++) val_release(vm->st[i]);
    free(vm->st);
    env_free(&vm->glob);
    for (size_t i = 0; i < vm->fr_len; i++) env_free(&vm->frames[i].env);
    free(vm->frames);
    for (size_t i = 0; i < vm->arr_len; i++) {
        free(vm->arrs[i].name);
        free(vm->arrs[i].data);
    }
    free(vm->arrs);
    free(vm->kcalls);
    free(vm->dyn_arena);
    memset(vm, 0, sizeof(*vm));
}

static void vm_print_metrics(const VM *vm) {
    fprintf(stderr,
        "{\"act_bytes_read\": %" PRIu64 ", \"act_bytes_written\": %" PRIu64
        ", \"kernel_calls\": {",
        vm->m_a_read, vm->m_a_write);
    for (size_t i = 0; i < vm->kc_len; i++) {
        if (i) fputs(", ", stderr);
        fprintf(stderr, "\"%s\": %" PRIu64, vm->kcalls[i].name, vm->kcalls[i].count);
    }
    fprintf(stderr,
        "}, \"mac_ops\": %" PRIu64 ", \"mac_ops_skipped\": %" PRIu64
        ", \"nonzero_acts\": %" PRIu64 ", \"scale_bytes_read\": %" PRIu64
        ", \"scale_bytes_skipped\": %" PRIu64 ", \"total_acts\": %" PRIu64
        ", \"weight_bytes_read\": %" PRIu64 ", \"weight_bytes_skipped\": %" PRIu64 "}\n",
        vm->m_mac, vm->m_mac_skip, vm->m_nz, vm->m_s_read, vm->m_s_skip,
        vm->m_tot, vm->m_w_read, vm->m_w_skip);
}

static void print_bytecode(const Prog *pr) {
    for (size_t i = 0; i < pr->code_len; i++) {
        const Instr *in = &pr->code[i];
        printf("%zu %s", i, OP_NAMES[in->op]);
        if (in->op == OP_PUSH) {
            if (in->is_flt) printf(" %g", in->fval);
            else printf(" %" PRId64, in->ival);
        } else if (in->op == OP_JMP || in->op == OP_JZ) {
            printf(" %" PRId64, in->ival);
        } else if (in->s0) {
            printf(" %s", in->s0);
        }
        putchar('\n');
    }
}

static bool parse_line(Prog *pr, const char *line, int lineno, bool sha_module) {
    TokList tl = {0};
    lex_line(line, &tl);
    if (tl.len == 0) {
        toklist_free(&tl);
        return true;
    }
    Parser ps = {&tl, 0, pr, false, sha_module};
    bool ok = parse_statement(&ps);
    toklist_free(&tl);
    if (!ok) {
        if (lineno > 0) fprintf(stderr, "Line %d: syntax error: %s\n", lineno, pr->err);
        else fprintf(stderr, "Syntax error: %s\n", pr->err);
    }
    return ok;
}

#include "jytronc.h"

static int run_repl(void) {
    Prog pr; prog_init(&pr);
    pr.repl_mode = true;
    VM vm; vm_init(&vm, &pr);
    bool tty = isatty(STDIN_FILENO);
    if (tty) puts("Jytron " JYTRON_VERSION " (standalone native runtime; type 'exit' or Ctrl-D to quit)");
    char *line = NULL;
    size_t cap = 0;
    size_t exec_pc = 0;
    for (;;) {
        if (tty) {
            fputs(pr.block_len ? "... " : "jytron> ", stdout);
            fflush(stdout);
        }
        ssize_t r = getline(&line, &cap, stdin);
        if (r < 0) break;
        /* Strip trailing newline */
        while (r > 0 && (line[r - 1] == '\n' || line[r - 1] == '\r')) line[--r] = '\0';
        if (pr.block_len == 0) {
            const char *s = line;
            while (*s && isspace((unsigned char)*s)) s++;
            if (strcmp(s, "exit") == 0 || strcmp(s, "quit") == 0) break;
        }
        size_t saved_code = pr.code_len;
        size_t saved_blocks = pr.block_len;
        if (!parse_line(&pr, line, 0, false)) {
            pr.code_len = saved_code;
            pr.block_len = saved_blocks;
            continue;
        }
        if (pr.block_len == 0 && pr.code_len > exec_pc) {
            vm_run_from(&vm, exec_pc);
            exec_pc = pr.code_len;
        }
    }
    if (tty) putchar('\n');
    free(line);
    vm_free(&vm);
    prog_free(&pr);
    return 0;
}

static void print_usage(void) {
    puts("usage: jytron [options] [-c \"code\" | file.jy | build file.jy [-o out]]");
    puts("  (run with no arguments to start the interactive REPL)");
    puts("commands:");
    puts("  build <file.jy> [-o <out>]   compile to a zero-libc ARM64 Linux ELF64 binary");
    puts("  run <model> [question...]    auto-download & run LLM chat (or 1-shot answer)");
    puts("  ask <model> <question...>    single-shot LLM answer (auto-download + auto-tune)");
    puts("  pull <model|hf://...|url>    download & verify a GGUF model into the local cache");
    puts("  models | list                show available aliases, cached models & RAM fit");
    puts("  rm <alias|filename>          remove a model from the local cache");
    puts("  check <file.jy>              parse/validate syntax and includes without running");
    puts("  fmt [--check | -w] <file.jy> canonical 2-space Jytron formatter");
    puts("  test [path]                  run test_*.jy files (checks exit code 0)");
    puts("options:");
    puts("  -c \"code\"                   execute inline Jytron code");
    puts("  --bytecode                   print compiled bytecode and exit");
    puts("  --metrics                    print runtime kernel metrics as JSON to stderr");
    puts("  --profile                    print wall time and peak RSS as JSON to stderr");
    puts("  -V, --version                show version and exit");
    puts("  -h, --help                   show this help message and exit");
}

static void print_compiler_usage(void) {
    puts("usage: jytronc <file.jy> [-o <output>]");
    puts("  compiles Jytron source directly to a zero-libc ARM64 Linux ELF64 binary.");
    puts("  (100% standalone C11 compiler - zero Python required)");
}

typedef struct {
    char *stack[32];
    int depth;
    char **seen;
    size_t seen_len, seen_cap;
} IncCtx;

static void jy_norm_path(const char *raw, char *out, size_t out_sz) {
    int is_abs = (raw[0] == '/');
    char tmp[4096];
    size_t rlen = strlen(raw);
    if (rlen >= sizeof(tmp)) rlen = sizeof(tmp) - 1;
    memcpy(tmp, raw, rlen);
    tmp[rlen] = '\0';

    char *parts[256];
    int n = 0;
    char *save = NULL;
    for (char *tok = strtok_r(tmp, "/", &save); tok; tok = strtok_r(NULL, "/", &save)) {
        if (strcmp(tok, ".") == 0 || tok[0] == '\0') continue;
        if (strcmp(tok, "..") == 0) {
            if (n > 0 && strcmp(parts[n - 1], "..") != 0) {
                n--;
            } else if (!is_abs && n < 256) {
                parts[n++] = tok;
            }
        } else if (n < 256) {
            parts[n++] = tok;
        }
    }
    size_t pos = 0;
    if (is_abs && pos + 1 < out_sz) out[pos++] = '/';
    for (int i = 0; i < n; i++) {
        if (i > 0 && pos + 1 < out_sz) out[pos++] = '/';
        size_t l = strlen(parts[i]);
        if (pos + l >= out_sz) l = out_sz - 1 - pos;
        memcpy(out + pos, parts[i], l);
        pos += l;
    }
    if (pos == 0 && out_sz > 1) out[pos++] = '.';
    out[pos] = '\0';
}

static bool jy_parse_include_line(const char *line, char *rel_out, size_t rel_sz) {
    const char *p = line;
    while (*p == ' ' || *p == '\t') p++;
    if (strncmp(p, "include", 7) != 0) return false;
    if (p[7] != ' ' && p[7] != '\t') return false;
    p += 7;
    while (*p == ' ' || *p == '\t') p++;
    if (*p != '"') return false;
    p++;
    size_t n = 0;
    while (*p && *p != '"' && *p != '\n' && *p != '\r') {
        if (n + 1 >= rel_sz) return false;
        rel_out[n++] = *p++;
    }
    if (*p != '"' || n == 0) return false;
    rel_out[n] = '\0';
    p++;
    while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') p++;
    return (*p == '\0' || *p == '#');
}

/* The native SHA transform is an explicit opt-in for the internal module,
   not a property of a user-controlled path.  The marker is a comment so it
   has no runtime or language-semantic effect. */
static bool jy_is_sha_hook_marker(const char *line) {
    static const char marker[] = "# @jytron-native-sha256-block";
    const char *p = line;
    while (*p == ' ' || *p == '\t') p++;
    size_t n = sizeof(marker) - 1;
    if (strncmp(p, marker, n) != 0) return false;
    return p[n] == '\0' || p[n] == '\r' || p[n] == '\n' ||
           p[n] == ' ' || p[n] == '\t';
}

static bool jy_file_has_sha_hook_marker(FILE *f) {
    char *line = NULL;
    size_t cap = 0;
    bool found = false;
    while (getline(&line, &cap, f) >= 0) {
        if (jy_is_sha_hook_marker(line)) {
            found = true;
            break;
        }
    }
    free(line);
    rewind(f);
    return found;
}

static bool parse_source_file_rec(Prog *pr, const char *path, IncCtx *inc) {
    char norm[4096];
    jy_norm_path(path, norm, sizeof(norm));
    if (inc->depth >= 16) die(1, "Error: include depth limit (16) exceeded at %s", norm);
    for (int i = 0; i < inc->depth; i++) {
        if (strcmp(inc->stack[i], norm) == 0) {
            die(1, "Error: circular include detected: %s", norm);
        }
    }
    for (size_t i = 0; i < inc->seen_len; i++) {
        if (strcmp(inc->seen[i], norm) == 0) return true; /* include-once */
    }
    FILE *f = fopen(path, "r");
    if (!f) die(1, "Error: cannot open file: %s (%s)", path, strerror(errno));
    inc->stack[inc->depth++] = xstrdup(norm);

    const char *slash = strrchr(norm, '/');
    size_t dlen = slash ? (size_t)(slash - norm) : 0;
    bool sha_module = jy_file_has_sha_hook_marker(f);

    char *line = NULL;
    size_t cap = 0;
    int ln = 1;
    bool ok = true;
    while (getline(&line, &cap, f) >= 0) {
        char rel[4096];
        if (jy_parse_include_line(line, rel, sizeof(rel))) {
            char next_path[4096];
            if (rel[0] == '/') {
                snprintf(next_path, sizeof(next_path), "%s", rel);
            } else if (slash) {
                size_t rlen = strlen(rel);
                if (dlen + 1 + rlen >= sizeof(next_path)) {
                    die(1, "Error: include path too long: %s", rel);
                }
                if (dlen == 0) {
                    next_path[0] = '/';
                    memcpy(next_path + 1, rel, rlen + 1);
                } else {
                    memcpy(next_path, norm, dlen);
                    next_path[dlen] = '/';
                    memcpy(next_path + dlen + 1, rel, rlen + 1);
                }
            } else {
                snprintf(next_path, sizeof(next_path), "%s", rel);
            }
            if (!parse_source_file_rec(pr, next_path, inc)) { ok = false; break; }
            ln++;
            continue;
        }
        if (!parse_line(pr, line, ln++, sha_module)) { ok = false; break; }
    }
    free(line);
    fclose(f);
    free(inc->stack[--inc->depth]);
    if (ok) {
        if (inc->seen_len == inc->seen_cap) {
            inc->seen_cap = inc->seen_cap ? inc->seen_cap * 2 : 16;
            inc->seen = (char **)xrealloc(inc->seen, inc->seen_cap * sizeof(char *));
        }
        inc->seen[inc->seen_len++] = xstrdup(norm);
    }
    return ok;
}

static bool parse_source_file(Prog *pr, const char *path) {
    IncCtx inc;
    memset(&inc, 0, sizeof(inc));
    bool ok = parse_source_file_rec(pr, path, &inc);
    for (int i = 0; i < inc.depth; i++) free(inc.stack[i]);
    for (size_t i = 0; i < inc.seen_len; i++) free(inc.seen[i]);
    free(inc.seen);
    return ok;
}

static int run_compiler_cli(int argc, char **argv) {
    if (argc == 0) {
        print_compiler_usage();
        return 0;
    }
    const char *src_path = NULL;
    const char *out_path = NULL;
    for (int i = 0; i < argc; i++) {
        if (strcmp(argv[i], "--version") == 0 || strcmp(argv[i], "-V") == 0) {
            puts("jytronc " JYTRON_VERSION " (standalone C11 ARM64 AOT ELF64 compiler)");
            return 0;
        } else if (strcmp(argv[i], "--help") == 0 || strcmp(argv[i], "-h") == 0) {
            print_compiler_usage();
            return 0;
        } else if (strcmp(argv[i], "-o") == 0) {
            if (i + 1 >= argc) die(1, "Error: -o expects an output file path");
            out_path = argv[++i];
        } else if (argv[i][0] == '-' && argv[i][1] != '\0') {
            die(1, "Error: unknown option: %s", argv[i]);
        } else if (!src_path) {
            src_path = argv[i];
        } else {
            die(1, "Error: unexpected argument: %s", argv[i]);
        }
    }
    if (!src_path) die(1, "Error: no source file specified");

    Prog pr;
    prog_init(&pr);
    if (!parse_source_file(&pr, src_path)) {
        prog_free(&pr);
        return 1;
    }
    if (pr.block_len != 0) {
        fprintf(stderr, "Error: unclosed block (missing 'end')\n");
        prog_free(&pr);
        return 1;
    }

    char *default_out = NULL;
    if (!out_path) {
        size_t n = strlen(src_path);
        if (n > 3 && strcmp(src_path + n - 3, ".jy") == 0) {
            default_out = xmalloc(n - 2);
            memcpy(default_out, src_path, n - 3);
            default_out[n - 3] = '\0';
        } else {
            default_out = xmalloc(n + 5);
            memcpy(default_out, src_path, n);
            memcpy(default_out + n, ".elf", 5);
        }
        out_path = default_out;
    }

    char err[256] = {0};
    if (jytronc_compile_prog(&pr, out_path, err, sizeof(err)) != 0) {
        fprintf(stderr, "Compile error: %s\n", err);
        free(default_out);
        prog_free(&pr);
        return 1;
    }
    FILE *chk = fopen(out_path, "rb");
    long sz = 0;
    if (chk) { fseek(chk, 0, SEEK_END); sz = ftell(chk); fclose(chk); }
    printf("%s written: %ld bytes (standalone ARM64 Linux ELF64)\n", out_path, sz);
    free(default_out);
    prog_free(&pr);
    return 0;
}

static bool invoked_as_jytronc(const char *argv0) {
    if (!argv0) return false;
    const char *base = strrchr(argv0, '/');
    base = base ? base + 1 : argv0;
    return strcmp(base, "jytronc") == 0 || strcmp(base, "jytronc.exe") == 0;
}

static bool jy_starts_kw(const char *s, const char *kw) {
    size_t n = strlen(kw);
    return strncmp(s, kw, n) == 0 && (s[n] == '\0' || s[n] == ' ' || s[n] == '\t' || s[n] == '(' || s[n] == '#');
}

static int run_fmt_cli(int argc, char **argv) {
    bool check = false, write_in = false;
    const char *path = NULL;
    for (int i = 0; i < argc; i++) {
        if (strcmp(argv[i], "--check") == 0) check = true;
        else if (strcmp(argv[i], "-w") == 0) write_in = true;
        else path = argv[i];
    }
    if (!path) {
        fprintf(stderr, "usage: jytron fmt [--check | -w] <file.jy>\n");
        return 1;
    }
    FILE *fp = fopen(path, "rb");
    if (!fp) { fprintf(stderr, "jytron fmt: cannot open '%s'\n", path); return 1; }
    fseek(fp, 0, SEEK_END);
    long sz = ftell(fp);
    if (sz < 0 || sz > 4 * 1024 * 1024) { fclose(fp); fprintf(stderr, "jytron fmt: invalid size\n"); return 1; }
    fseek(fp, 0, SEEK_SET);
    char *src = xmalloc((size_t)sz + 1);
    size_t rd = fread(src, 1, (size_t)sz, fp);
    fclose(fp);
    src[rd] = '\0';

    size_t cap = rd * 2 + 64, olen = 0;
    char *out = xmalloc(cap);
    int indent = 0, blank = 0;
    size_t pos = 0;
    while (pos <= rd) {
        size_t eol = pos;
        while (eol < rd && src[eol] != '\n' && src[eol] != '\r') eol++;
        size_t s = pos, e = eol;
        while (s < e && (src[s] == ' ' || src[s] == '\t')) s++;
        while (e > s && (src[e - 1] == ' ' || src[e - 1] == '\t')) e--;
        if (s == e) {
            if (olen > 0 && blank == 0) {
                if (olen + 2 > cap) { cap *= 2; out = xrealloc(out, cap); }
                out[olen++] = '\n';
                blank = 1;
            }
        } else {
            blank = 0;
            size_t tlen = e - s;
            char *tmp = xmalloc(tlen + 1);
            memcpy(tmp, src + s, tlen);
            tmp[tlen] = '\0';
            if (jy_starts_kw(tmp, "end") || jy_starts_kw(tmp, "else") || jy_starts_kw(tmp, "elif")) {
                if (indent > 0) indent--;
            }
            size_t pad = (size_t)indent * 2;
            while (olen + pad + tlen + 2 > cap) { cap *= 2; out = xrealloc(out, cap); }
            memset(out + olen, ' ', pad); olen += pad;
            memcpy(out + olen, tmp, tlen); olen += tlen;
            out[olen++] = '\n';
            if (jy_starts_kw(tmp, "fn") || jy_starts_kw(tmp, "if") || jy_starts_kw(tmp, "while") ||
                jy_starts_kw(tmp, "else") || jy_starts_kw(tmp, "elif")) {
                indent++;
            }
            free(tmp);
        }
        if (eol >= rd) break;
        pos = eol + 1;
        if (pos < rd && src[eol] == '\r' && src[pos] == '\n') pos++;
    }
    while (olen > 1 && out[olen - 1] == '\n' && out[olen - 2] == '\n') olen--;
    out[olen] = '\0';

    bool same = (olen == rd && memcmp(out, src, rd) == 0);
    if (check) {
        free(src); free(out);
        if (!same) fprintf(stderr, "jytron fmt: '%s' is not formatted\n", path);
        return same ? 0 : 1;
    }
    if (write_in) {
        FILE *wf = fopen(path, "wb");
        if (!wf) { free(src); free(out); fprintf(stderr, "jytron fmt: cannot write '%s'\n", path); return 1; }
        fwrite(out, 1, olen, wf);
        fclose(wf);
    } else {
        fwrite(out, 1, olen, stdout);
    }
    free(src); free(out);
    return 0;
}

static int run_one_test_file(const char *path) {
    Prog pr; prog_init(&pr);
    if (!parse_source_file(&pr, path) || pr.block_len != 0) {
        if (pr.block_len != 0) fprintf(stderr, "FAIL %s: unclosed block\n", path);
        else fprintf(stderr, "FAIL %s: parse error\n", path);
        prog_free(&pr);
        return 1;
    }
    VM vm; vm_init(&vm, &pr);
    vm_run_from(&vm, 0);
    int rc = vm.exit_status;
    vm_free(&vm);
    prog_free(&pr);
    if (rc == 0) printf("PASS %s\n", path);
    return rc == 0 ? 0 : 1;
}

static int run_test_cli(int argc, char **argv) {
    const char *target = (argc >= 1) ? argv[0] : ".";
    struct stat st;
    if (stat(target, &st) != 0) {
        fprintf(stderr, "jytron test: cannot access '%s'\n", target);
        return 1;
    }
    if (!S_ISDIR(st.st_mode)) {
        int f = run_one_test_file(target);
        printf("jytron test: %d passed, %d failed\n", f ? 0 : 1, f);
        return f ? 1 : 0;
    }
    DIR *dp = opendir(target);
    if (!dp) { fprintf(stderr, "jytron test: cannot open dir '%s'\n", target); return 1; }
    int passed = 0, failed = 0;
    struct dirent *de;
    while ((de = readdir(dp)) != NULL) {
        size_t nl = strlen(de->d_name);
        if (nl > 8 && strncmp(de->d_name, "test_", 5) == 0 && strcmp(de->d_name + nl - 3, ".jy") == 0) {
            char full[4096];
            snprintf(full, sizeof(full), "%s/%s", target, de->d_name);
            if (run_one_test_file(full) == 0) passed++;
            else failed++;
        }
    }
    closedir(dp);
    printf("jytron test: %d passed, %d failed\n", passed, failed);
    return failed ? 1 : 0;
}

#include "jytron_models.h"

int main(int argc, char **argv) {
    fesetround(FE_TONEAREST);
    if (invoked_as_jytronc(argv[0])) {
        return run_compiler_cli(argc - 1, argv + 1);
    }
    if (argc >= 2 && strcmp(argv[1], "run") == 0) {
        return run_models_run_cli(argv[0], argc - 2, argv + 2, false);
    }
    if (argc >= 2 && strcmp(argv[1], "ask") == 0) {
        return run_models_run_cli(argv[0], argc - 2, argv + 2, true);
    }
    if (argc >= 2 && strcmp(argv[1], "pull") == 0) {
        return run_models_pull_cli(argv[0], argc - 2, argv + 2);
    }
    if (argc >= 2 && (strcmp(argv[1], "models") == 0 || strcmp(argv[1], "list") == 0)) {
        return run_models_list_cli();
    }
    if (argc >= 2 && strcmp(argv[1], "rm") == 0) {
        return run_models_rm_cli(argc - 2, argv + 2);
    }
    if (argc >= 2 && strcmp(argv[1], "jtq-plan") == 0) {
        return run_jtq_plan_cli(argc - 2, argv + 2);
    }
    if (argc >= 2 && strcmp(argv[1], "build") == 0) {
        return run_compiler_cli(argc - 2, argv + 2);
    }
    if (argc >= 2 && strcmp(argv[1], "fmt") == 0) {
        return run_fmt_cli(argc - 2, argv + 2);
    }
    if (argc >= 2 && strcmp(argv[1], "test") == 0) {
        return run_test_cli(argc - 2, argv + 2);
    }
    if (argc >= 2 && strcmp(argv[1], "check") == 0) {
        if (argc < 3) { fprintf(stderr, "usage: jytron check <file.jy>\n"); return 1; }
        Prog cp; prog_init(&cp);
        bool ok = parse_source_file(&cp, argv[2]);
        if (ok && cp.block_len != 0) {
            fprintf(stderr, "Error: %s: unclosed block (missing 'end')\n", argv[2]);
            ok = false;
        }
        prog_free(&cp);
        if (ok) printf("check ok: %s\n", argv[2]);
        return ok ? 0 : 1;
    }

    bool show_bc = false, show_metrics = false, show_profile = false;
    const char *inline_code = NULL;
    const char *path = NULL;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--version") == 0 || strcmp(argv[i], "-V") == 0) {
            puts("jytron " JYTRON_VERSION " (standalone C11 runtime + ARM64 AOT compiler)");
            return 0;
        } else if (strcmp(argv[i], "--help") == 0 || strcmp(argv[i], "-h") == 0) {
            print_usage();
            return 0;
        } else if (strcmp(argv[i], "--bytecode") == 0) {
            show_bc = true;
        } else if (strcmp(argv[i], "--metrics") == 0) {
            show_metrics = true;
        } else if (strcmp(argv[i], "--profile") == 0) {
            show_profile = true;
        } else if (strcmp(argv[i], "-c") == 0) {
            if (i + 1 >= argc) die(1, "Error: -c expects a code string");
            inline_code = argv[++i];
        } else if (!path && argv[i][0] == '-' && argv[i][1] != '\0') {
            die(1, "Error: unknown option: %s", argv[i]);
        } else {
            path = argv[i];
            g_prog_argc = argc - i;
            g_prog_argv = &argv[i];
            break;
        }
    }

    if (!path && !inline_code) {
        return run_repl();
    }

    Prog pr; prog_init(&pr);
    if (inline_code) {
        char *dup = xstrdup(inline_code);
        char *save = NULL;
        int ln = 1;
        for (char *tok = strtok_r(dup, "\n;", &save); tok; tok = strtok_r(NULL, "\n;", &save), ln++) {
            if (!parse_line(&pr, tok, ln, false)) { free(dup); prog_free(&pr); return 1; }
        }
        free(dup);
    } else {
        if (!parse_source_file(&pr, path)) {
            prog_free(&pr);
            return 1;
        }
    }

    if (pr.block_len != 0) {
        fprintf(stderr, "Error: unclosed block (missing 'end')\n");
        prog_free(&pr);
        return 1;
    }
    if (show_bc) {
        print_bytecode(&pr);
        prog_free(&pr);
        return 0;
    }

    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    VM vm; vm_init(&vm, &pr);
    vm_run_from(&vm, 0);
    clock_gettime(CLOCK_MONOTONIC, &t1);
    if (show_metrics) vm_print_metrics(&vm);
    if (show_profile) {
        double ms = (double)(t1.tv_sec - t0.tv_sec) * 1000.0 + (double)(t1.tv_nsec - t0.tv_nsec) / 1e6;
        struct rusage ru;
        getrusage(RUSAGE_SELF, &ru);
        fprintf(stderr, "{\"wall_ms\":%.3f,\"max_rss_kb\":%ld,\"bytecode_ops\":%zu,\"funcs\":%zu}\n",
                ms, ru.ru_maxrss, pr.code_len, pr.func_len);
    }
    int rc = vm.exit_status;
    vm_free(&vm);
    prog_free(&pr);
    return rc;
}
