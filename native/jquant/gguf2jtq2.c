/*
 * gguf2jtq2.c — Standalone multi-threaded GGUF v2/v3 -> zero-copy mmap JTQ2 converter.
 *
 * Preserves ALL GGUF metadata, tokenizer, norms, biases, and (by default) token_embd.
 * Re-quantizes 2D matvec weight tensors (F32, F16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0,
 * Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, IQ4_NL, IQ4_XS) into GGML_TYPE_JTQ2 = 100 in the
 * exact zero-copy mmap layout consumed by Jytron's `jtq2_matvec_mmap` VM & ARM64 kernel.
 *
 * Usage:
 *   ./gguf2jtq2 <in.gguf> <out.gguf> [--preset j1.5|j1.7|j2|j2.5|j3|j3.5|j4|j5|j6]
 *                                    [--threads N] [--keep-embd | --quant-embd]
 *                                    [--dimp <flat_f32_path>]
 */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <pthread.h>
#include <unistd.h>
#include "jquant.h"

#define GGML_TYPE_F32    0u
#define GGML_TYPE_F16    1u
#define GGML_TYPE_Q4_0   2u
#define GGML_TYPE_Q4_1   3u
#define GGML_TYPE_Q5_0   6u
#define GGML_TYPE_Q5_1   7u
#define GGML_TYPE_Q8_0   8u
#define GGML_TYPE_Q2_K   10u
#define GGML_TYPE_Q3_K   11u
#define GGML_TYPE_Q4_K   12u
#define GGML_TYPE_Q5_K   13u
#define GGML_TYPE_Q6_K   14u
#define GGML_TYPE_IQ4_NL 20u
#define GGML_TYPE_IQ4_XS 23u
#define GGML_TYPE_JTQ2   100u

static const int8_t KV_IQ4NL[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113
};

static uint64_t rd_u64(FILE *f) { uint64_t v = 0; if (fread(&v, 8, 1, f) != 1) { fprintf(stderr, "eof u64\n"); exit(1); } return v; }
static uint32_t rd_u32(FILE *f) { uint32_t v = 0; if (fread(&v, 4, 1, f) != 1) { fprintf(stderr, "eof u32\n"); exit(1); } return v; }
static void wr_u64(FILE *f, uint64_t v) { if (fwrite(&v, 8, 1, f) != 1) { perror("wr_u64"); exit(1); } }
static void wr_u32(FILE *f, uint32_t v) { if (fwrite(&v, 4, 1, f) != 1) { perror("wr_u32"); exit(1); } }

static uint64_t align_up(uint64_t x, uint64_t a) { return (x + a - 1u) & ~(a - 1u); }

static size_t gguf_val_size(uint32_t vt) {
    switch (vt) {
        case 0: case 1: case 7: return 1;
        case 2: case 3: return 2;
        case 4: case 5: case 6: return 4;
        case 10: case 11: case 12: return 8;
        default: fprintf(stderr, "unsupported scalar kv type %u\n", vt); exit(1);
    }
}

static void skip_gguf_val(FILE *f, uint32_t vt, uint64_t *align_out, const char *key) {
    if (vt == 8) {
        uint64_t n = rd_u64(f);
        if (fseek(f, (long)n, SEEK_CUR) != 0) { perror("fseek str"); exit(1); }
    } else if (vt == 9) {
        uint32_t et = rd_u32(f);
        uint64_t cnt = rd_u64(f);
        if (et == 8) {
            for (uint64_t i = 0; i < cnt; i++) {
                uint64_t n = rd_u64(f);
                if (fseek(f, (long)n, SEEK_CUR) != 0) { perror("fseek arr str"); exit(1); }
            }
        } else {
            size_t es = gguf_val_size(et);
            if (fseek(f, (long)(cnt * es), SEEK_CUR) != 0) { perror("fseek arr"); exit(1); }
        }
    } else {
        size_t s = gguf_val_size(vt);
        uint8_t buf[8];
        if (fread(buf, 1, s, f) != s) { fprintf(stderr, "eof kv val\n"); exit(1); }
        if (key && strcmp(key, "general.alignment") == 0 && vt == 4) {
            uint32_t al = 0; memcpy(&al, buf, 4);
            if (al > 0) *align_out = (uint64_t)al;
        }
    }
}

typedef struct {
    char *name;
    uint32_t n_dims;
    uint64_t dims[4];
    uint32_t type;
    uint64_t orig_off;
    uint64_t orig_bytes;
    uint32_t new_type;
    uint64_t new_off;
    uint64_t new_bytes;
    int convert;
    uint8_t *raw_in;
    uint8_t *encoded;
    size_t encoded_len;
    double sqnr;
} TensorInfo;

static uint64_t ggml_tensor_bytes(uint32_t type, uint64_t nelem) {
    switch (type) {
        case GGML_TYPE_F32:    return nelem * 4u;
        case GGML_TYPE_F16:    return nelem * 2u;
        case GGML_TYPE_Q4_0:   return (nelem / 32u) * 18u;
        case GGML_TYPE_Q4_1:   return (nelem / 32u) * 20u;
        case GGML_TYPE_Q5_0:   return (nelem / 32u) * 22u;
        case GGML_TYPE_Q5_1:   return (nelem / 32u) * 24u;
        case GGML_TYPE_Q8_0:   return (nelem / 32u) * 34u;
        case GGML_TYPE_Q2_K:   return (nelem / 256u) * 84u;
        case GGML_TYPE_Q3_K:   return (nelem / 256u) * 110u;
        case GGML_TYPE_Q4_K:   return (nelem / 256u) * 144u;
        case GGML_TYPE_Q5_K:   return (nelem / 256u) * 176u;
        case GGML_TYPE_Q6_K:   return (nelem / 256u) * 210u;
        case GGML_TYPE_IQ4_NL: return (nelem / 32u) * 18u;
        case GGML_TYPE_IQ4_XS: return (nelem / 256u) * 136u;
        default: return 0;
    }
}

static int dequant_supported(uint32_t t) {
    return t == GGML_TYPE_F32 || t == GGML_TYPE_F16 ||
           t == GGML_TYPE_Q4_0 || t == GGML_TYPE_Q4_1 ||
           t == GGML_TYPE_Q5_0 || t == GGML_TYPE_Q5_1 ||
           t == GGML_TYPE_Q8_0 || t == GGML_TYPE_Q2_K ||
           t == GGML_TYPE_Q3_K || t == GGML_TYPE_Q4_K ||
           t == GGML_TYPE_Q5_K || t == GGML_TYPE_Q6_K ||
           t == GGML_TYPE_IQ4_NL || t == GGML_TYPE_IQ4_XS;
}

static void dequant_row(uint32_t type, const uint8_t *rp, uint32_t cols, float *out) {
    if (type == GGML_TYPE_F32) {
        memcpy(out, rp, (size_t)cols * 4u);
    } else if (type == GGML_TYPE_F16) {
        for (uint32_t i = 0; i < cols; i++) {
            uint16_t h; memcpy(&h, rp + i * 2u, 2);
            out[i] = jtq_f16_to_f32_fn(h);
        }
    } else if (type == GGML_TYPE_Q8_0) {
        uint32_t nb = cols / 32u;
        for (uint32_t b = 0; b < nb; b++) {
            const uint8_t *bp = rp + b * 34u;
            uint16_t d16; memcpy(&d16, bp, 2);
            float d = jtq_f16_to_f32_fn(d16);
            const int8_t *q = (const int8_t *)(bp + 2);
            for (int l = 0; l < 32; l++) out[b * 32u + l] = d * (float)q[l];
        }
    } else if (type == GGML_TYPE_Q4_0) {
        uint32_t nb = cols / 32u;
        for (uint32_t b = 0; b < nb; b++) {
            const uint8_t *bp = rp + b * 18u;
            uint16_t d16; memcpy(&d16, bp, 2);
            float d = jtq_f16_to_f32_fn(d16);
            for (int l = 0; l < 16; l++) {
                out[b * 32u + l]      = d * (float)((int)(bp[2 + l] & 0xFu) - 8);
                out[b * 32u + l + 16] = d * (float)((int)(bp[2 + l] >> 4) - 8);
            }
        }
    } else if (type == GGML_TYPE_Q4_1) {
        uint32_t nb = cols / 32u;
        for (uint32_t b = 0; b < nb; b++) {
            const uint8_t *bp = rp + b * 20u;
            uint16_t d16, m16; memcpy(&d16, bp, 2); memcpy(&m16, bp + 2, 2);
            float d = jtq_f16_to_f32_fn(d16), m = jtq_f16_to_f32_fn(m16);
            for (int l = 0; l < 16; l++) {
                out[b * 32u + l]      = d * (float)(bp[4 + l] & 0xFu) + m;
                out[b * 32u + l + 16] = d * (float)(bp[4 + l] >> 4) + m;
            }
        }
    } else if (type == GGML_TYPE_Q5_0) {
        uint32_t nb = cols / 32u;
        for (uint32_t b = 0; b < nb; b++) {
            const uint8_t *bp = rp + b * 22u;
            uint16_t d16; memcpy(&d16, bp, 2);
            uint32_t qh; memcpy(&qh, bp + 2, 4);
            float d = jtq_f16_to_f32_fn(d16);
            for (int l = 0; l < 16; l++) {
                int xh0 = (int)(((qh >> l) & 1u) << 4);
                int xh1 = (int)(((qh >> (l + 16)) & 1u) << 4);
                out[b * 32u + l]      = d * (float)((int)((bp[6 + l] & 0xFu) | xh0) - 16);
                out[b * 32u + l + 16] = d * (float)((int)((bp[6 + l] >> 4) | xh1) - 16);
            }
        }
    } else if (type == GGML_TYPE_Q5_1) {
        uint32_t nb = cols / 32u;
        for (uint32_t b = 0; b < nb; b++) {
            const uint8_t *bp = rp + b * 24u;
            uint16_t d16, m16; memcpy(&d16, bp, 2); memcpy(&m16, bp + 2, 2);
            uint32_t qh; memcpy(&qh, bp + 4, 4);
            float d = jtq_f16_to_f32_fn(d16), m = jtq_f16_to_f32_fn(m16);
            for (int l = 0; l < 16; l++) {
                int q0 = (int)(bp[8 + l] & 0xFu) | (int)(((qh >> l) & 1u) << 4);
                int q1 = (int)(bp[8 + l] >> 4) | (int)(((qh >> (l + 16)) & 1u) << 4);
                out[b * 32u + l]      = d * (float)q0 + m;
                out[b * 32u + l + 16] = d * (float)q1 + m;
            }
        }
    } else if (type == GGML_TYPE_IQ4_NL) {
        uint32_t nb = cols / 32u;
        for (uint32_t b = 0; b < nb; b++) {
            const uint8_t *bp = rp + b * 18u;
            uint16_t d16; memcpy(&d16, bp, 2);
            float d = jtq_f16_to_f32_fn(d16);
            for (int l = 0; l < 16; l++) {
                uint8_t bv = bp[2 + l];
                out[b * 32u + l]      = d * (float)KV_IQ4NL[bv & 0xFu];
                out[b * 32u + l + 16] = d * (float)KV_IQ4NL[bv >> 4];
            }
        }
    } else if (type == GGML_TYPE_IQ4_XS) {
        uint32_t nb = cols / 256u;
        for (uint32_t b = 0; b < nb; b++) {
            const uint8_t *bp = rp + b * 136u;
            uint16_t d16, sc_h; memcpy(&d16, bp, 2); memcpy(&sc_h, bp + 2, 2);
            float d = jtq_f16_to_f32_fn(d16);
            const uint8_t *sc_l = bp + 4;
            const uint8_t *qs = bp + 8;
            for (int ib = 0; ib < 8; ib++) {
                int ls = (int)((sc_l[ib >> 1] >> (4 * (ib & 1))) & 0xFu) | (int)(((sc_h >> (2 * ib)) & 3u) << 4);
                float dl = d * (float)(ls - 32);
                const uint8_t *qp = qs + ib * 16;
                float *ob = out + b * 256u + ib * 32;
                for (int l = 0; l < 16; l++) {
                    uint8_t bv = qp[l];
                    ob[l]      = dl * (float)KV_IQ4NL[bv & 0xFu];
                    ob[l + 16] = dl * (float)KV_IQ4NL[bv >> 4];
                }
            }
        }
    } else if (type == GGML_TYPE_Q2_K) {
        uint32_t nb = cols / 256u;
        for (uint32_t b = 0; b < nb; b++) {
            const uint8_t *bp = rp + b * 84u;
            uint16_t d16, m16; memcpy(&d16, bp + 80, 2); memcpy(&m16, bp + 82, 2);
            float d = jtq_f16_to_f32_fn(d16), dm = jtq_f16_to_f32_fn(m16);
            int is = 0;
            float *ob = out + b * 256u;
            for (int n = 0; n < 2; n++) {
                const uint8_t *qp = bp + 16 + n * 32;
                for (int sh = 0; sh < 8; sh += 2) {
                    uint8_t sc = bp[is++];
                    float dl = d * (float)(sc & 15u), ml = dm * (float)(sc >> 4);
                    for (int l = 0; l < 16; l++) ob[l] = dl * (float)((qp[l] >> sh) & 3u) - ml;
                    sc = bp[is++];
                    dl = d * (float)(sc & 15u); ml = dm * (float)(sc >> 4);
                    for (int l = 0; l < 16; l++) ob[16 + l] = dl * (float)((qp[16 + l] >> sh) & 3u) - ml;
                    ob += 32;
                }
            }
        }
    } else if (type == GGML_TYPE_Q3_K) {
        uint32_t nb = cols / 256u;
        for (uint32_t b = 0; b < nb; b++) {
            const uint8_t *bp = rp + b * 110u;
            const uint8_t *hm = bp, *qs = bp + 32;
            uint32_t a0, a1, a2;
            memcpy(&a0, bp + 96, 4); memcpy(&a1, bp + 100, 4); memcpy(&a2, bp + 104, 4);
            const uint32_t km1 = 0x03030303u, km2 = 0x0F0F0F0Fu;
            uint32_t aux[4];
            aux[0] = (a0 & km2) | (((a2 >> 0) & km1) << 4);
            aux[1] = (a1 & km2) | (((a2 >> 2) & km1) << 4);
            aux[2] = ((a0 >> 4) & km2) | (((a2 >> 4) & km1) << 4);
            aux[3] = ((a1 >> 4) & km2) | (((a2 >> 6) & km1) << 4);
            int sc_i[16];
            for (int k = 0; k < 16; k++) sc_i[k] = (int)((aux[k >> 2] >> ((k & 3) * 8)) & 0xFFu) - 32;
            uint16_t d16; memcpy(&d16, bp + 108, 2);
            float d = jtq_f16_to_f32_fn(d16);
            int is = 0; uint8_t m = 1;
            float *ob = out + b * 256u;
            for (int n = 0; n < 2; n++) {
                const uint8_t *qp = qs + n * 32;
                for (int sh = 0; sh < 8; sh += 2) {
                    float dl = d * (float)sc_i[is++];
                    for (int l = 0; l < 16; l++) ob[l] = dl * (float)((int)((qp[l] >> sh) & 3u) - ((hm[l] & m) ? 0 : 4));
                    dl = d * (float)sc_i[is++];
                    for (int l = 0; l < 16; l++) ob[16 + l] = dl * (float)((int)((qp[16 + l] >> sh) & 3u) - ((hm[16 + l] & m) ? 0 : 4));
                    m = (uint8_t)(m << 1); ob += 32;
                }
            }
        }
    } else if (type == GGML_TYPE_Q4_K) {
        uint32_t nb = cols / 256u;
        for (uint32_t b = 0; b < nb; b++) {
            const uint8_t *bp = rp + b * 144u;
            uint16_t d16, m16; memcpy(&d16, bp, 2); memcpy(&m16, bp + 2, 2);
            float d = jtq_f16_to_f32_fn(d16), dm = jtq_f16_to_f32_fn(m16);
            const uint8_t *sc = bp + 4, *qs = bp + 16;
            int is = 0;
            float *ob = out + b * 256u;
            for (int j = 0; j < 256; j += 64) {
                uint8_t s0, m0, s1, m1;
                if (is < 4) { s0 = sc[is] & 63u; m0 = sc[is + 4] & 63u; }
                else { s0 = (uint8_t)((sc[is + 4] & 0xFu) | ((sc[is - 4] >> 6) << 4)); m0 = (uint8_t)((sc[is + 4] >> 4) | ((sc[is] >> 6) << 4)); }
                is++;
                if (is < 4) { s1 = sc[is] & 63u; m1 = sc[is + 4] & 63u; }
                else { s1 = (uint8_t)((sc[is + 4] & 0xFu) | ((sc[is - 4] >> 6) << 4)); m1 = (uint8_t)((sc[is + 4] >> 4) | ((sc[is] >> 6) << 4)); }
                is++;
                float d1 = d * (float)s0, mm1 = dm * (float)m0;
                float d2 = d * (float)s1, mm2 = dm * (float)m1;
                for (int l = 0; l < 32; l++) ob[j + l]      = d1 * (float)(qs[l] & 0xFu) - mm1;
                for (int l = 0; l < 32; l++) ob[j + 32 + l] = d2 * (float)(qs[l] >> 4) - mm2;
                qs += 32;
            }
        }
    } else if (type == GGML_TYPE_Q5_K) {
        uint32_t nb = cols / 256u;
        for (uint32_t b = 0; b < nb; b++) {
            const uint8_t *bp = rp + b * 176u;
            uint16_t d16, m16; memcpy(&d16, bp, 2); memcpy(&m16, bp + 2, 2);
            float d = jtq_f16_to_f32_fn(d16), dm = jtq_f16_to_f32_fn(m16);
            const uint8_t *sc = bp + 4, *qh = bp + 16, *ql = bp + 48;
            uint8_t u1 = 1, u2 = 2;
            int isb = 0;
            float *ob = out + b * 256u;
            for (int j = 0; j < 256; j += 64) {
                uint8_t s1, m1, s2, m2;
                if (isb < 4) {
                    s1 = sc[isb] & 63u; m1 = sc[isb + 4] & 63u;
                    s2 = sc[isb + 1] & 63u; m2 = sc[isb + 5] & 63u;
                } else {
                    s1 = (uint8_t)((sc[isb + 4] & 0xFu) | ((sc[isb - 4] >> 6) << 4));
                    m1 = (uint8_t)((sc[isb + 4] >> 4) | ((sc[isb] >> 6) << 4));
                    s2 = (uint8_t)((sc[isb + 5] & 0xFu) | ((sc[isb - 3] >> 6) << 4));
                    m2 = (uint8_t)((sc[isb + 5] >> 4) | ((sc[isb + 1] >> 6) << 4));
                }
                float d1 = d * (float)s1, mn1 = dm * (float)m1;
                float d2 = d * (float)s2, mn2 = dm * (float)m2;
                for (int l = 0; l < 32; l++) {
                    int q0 = (int)(ql[l] & 0xFu) + ((qh[l] & u1) ? 16 : 0);
                    int q1 = (int)(ql[l] >> 4) + ((qh[l] & u2) ? 16 : 0);
                    ob[j + l]      = d1 * (float)q0 - mn1;
                    ob[j + 32 + l] = d2 * (float)q1 - mn2;
                }
                ql += 32; isb += 2; u1 = (uint8_t)(u1 << 2); u2 = (uint8_t)(u2 << 2);
            }
        }
    } else if (type == GGML_TYPE_Q6_K) {
        uint32_t nb = cols / 256u;
        for (uint32_t b = 0; b < nb; b++) {
            const uint8_t *bp = rp + b * 210u;
            uint16_t d16; memcpy(&d16, bp + 208, 2);
            float d = jtq_f16_to_f32_fn(d16);
            for (int h = 0; h < 2; h++) {
                const uint8_t *ql = bp + h * 64;
                const uint8_t *qh = bp + 128 + h * 32;
                const int8_t *sc = (const int8_t *)(bp + 192 + h * 8);
                float *oh = out + b * 256u + h * 128;
                for (int l = 0; l < 32; l++) {
                    int is_b = l >> 4;
                    uint8_t ql0 = ql[l], ql1 = ql[l + 32], qhv = qh[l];
                    int q1 = (int)((ql0 & 15u) | (((qhv >> 0) & 3u) << 4)) - 32;
                    int q2 = (int)((ql1 & 15u) | (((qhv >> 2) & 3u) << 4)) - 32;
                    int q3 = (int)((ql0 >> 4)  | (((qhv >> 4) & 3u) << 4)) - 32;
                    int q4 = (int)((ql1 >> 4)  | (((qhv >> 6) & 3u) << 4)) - 32;
                    oh[l]      = d * (float)(sc[is_b + 0] * q1);
                    oh[l + 32] = d * (float)(sc[is_b + 2] * q2);
                    oh[l + 64] = d * (float)(sc[is_b + 4] * q3);
                    oh[l + 96] = d * (float)(sc[is_b + 6] * q4);
                }
            }
        }
    }
}

static int should_convert(const TensorInfo *ti, int quant_embd) {
    if (ti->n_dims != 2) return 0;
    if (!dequant_supported(ti->type)) return 0;
    if (ti->dims[0] == 0 || ti->dims[1] == 0 || ti->dims[0] > 28672) return 0;
    if (!quant_embd && strcmp(ti->name, "token_embd.weight") == 0) return 0;
    return 1;
}

typedef struct {
    TensorInfo *tis;
    uint64_t start_idx;
    uint64_t count;
    const JTQ2Preset *preset;
    const float *dimp;
    uint32_t dimp_cols;
    int err;
} WorkBatch;

static void *worker_encode(void *arg) {
    WorkBatch *wb = (WorkBatch *)arg;
    for (uint64_t off = 0; off < wb->count; off++) {
        TensorInfo *ti = &wb->tis[wb->start_idx + off];
        if (!ti->convert || !ti->raw_in) continue;
        uint32_t cols = (uint32_t)ti->dims[0];
        uint32_t rows = (uint32_t)ti->dims[1];
        uint64_t rb = ti->orig_bytes / rows;
        float *W = (float *)malloc((size_t)rows * cols * sizeof(float));
        if (!W) { wb->err = 1; return NULL; }
        for (uint32_t r = 0; r < rows; r++) {
            dequant_row(ti->type, ti->raw_in + (size_t)r * rb, cols, W + (size_t)r * cols);
        }
        free(ti->raw_in);
        ti->raw_in = NULL;
        const float *dp = (wb->dimp && wb->dimp_cols == cols) ? wb->dimp : NULL;
        JTQ2Tensor jt;
        if (jtq_encode_matrix(&jt, W, rows, cols, wb->preset, dp, NULL) != 0) {
            free(W); wb->err = 1; return NULL;
        }
        size_t jbytes = jtq_mmap_tensor_bytes(&jt);
        uint8_t *enc = (uint8_t *)malloc(jbytes);
        if (!enc || jtq_write_mmap_buf(enc, jbytes, &jt) != 0) {
            free(enc); jtq_free_tensor(&jt); free(W); wb->err = 1; return NULL;
        }
        float *Wr = (float *)malloc((size_t)rows * cols * sizeof(float));
        double sqnr = 0.0;
        if (Wr) {
            jtq_dequant_matrix(&jt, Wr);
            double sig = 0.0, err = 0.0;
            for (size_t k = 0; k < (size_t)rows * cols; k++) {
                double d = (double)W[k] - (double)Wr[k];
                sig += (double)W[k] * (double)W[k];
                err += d * d;
            }
            sqnr = (err > 0.0) ? (10.0 * log10(sig / err)) : 99.9;
            free(Wr);
        }
        jtq_free_tensor(&jt);
        free(W);
        ti->encoded = enc;
        ti->encoded_len = jbytes;
        ti->new_type = GGML_TYPE_JTQ2;
        ti->new_bytes = (uint64_t)jbytes;
        ti->sqnr = sqnr;
    }
    return NULL;
}

static void copy_bytes(FILE *src, FILE *dst, uint64_t n) {
    uint8_t buf[65536];
    while (n > 0) {
        size_t chunk = (n > sizeof(buf)) ? sizeof(buf) : (size_t)n;
        if (fread(buf, 1, chunk, src) != chunk) { fprintf(stderr, "copy read err\n"); exit(1); }
        if (fwrite(buf, 1, chunk, dst) != chunk) { perror("copy write err"); exit(1); }
        n -= chunk;
    }
}

static float *load_dimp(const char *path, uint32_t *out_cols) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); exit(1); }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (sz <= 0 || (sz & 3) != 0) { fprintf(stderr, "bad dimp file size: %ld\n", sz); exit(1); }
    float *d = (float *)malloc((size_t)sz);
    if (!d || fread(d, 1, (size_t)sz, f) != (size_t)sz) { fprintf(stderr, "dimp read err\n"); exit(1); }
    fclose(f);
    *out_cols = (uint32_t)(sz / 4);
    return d;
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s <in.gguf> <out.gguf> [--preset j2] [--threads N] [--keep-embd|--quant-embd] [--dimp file.f32]\n", argv[0]);
        return 1;
    }
    const char *in_path = argv[1], *out_path = argv[2], *preset_name = "j2", *dimp_path = NULL;
    int quant_embd = 0;
    long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
    int n_threads = (ncpu > 0) ? (int)(ncpu > 8 ? 8 : ncpu) : 1;
    for (int i = 3; i < argc; i++) {
        if (strcmp(argv[i], "--preset") == 0 && i + 1 < argc) preset_name = argv[++i];
        else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) n_threads = atoi(argv[++i]);
        else if (strcmp(argv[i], "--dimp") == 0 && i + 1 < argc) dimp_path = argv[++i];
        else if (strcmp(argv[i], "--quant-embd") == 0) quant_embd = 1;
        else if (strcmp(argv[i], "--keep-embd") == 0) quant_embd = 0;
        else { fprintf(stderr, "unknown flag: %s\n", argv[i]); return 1; }
    }
    if (n_threads < 1) n_threads = 1;
    if (n_threads > 16) n_threads = 16;

    JTQ2Preset preset = jtq_get_preset(preset_name);
    float *dimp = NULL;
    uint32_t dimp_cols = 0;
    if (dimp_path) dimp = load_dimp(dimp_path, &dimp_cols);

    FILE *fin = fopen(in_path, "rb");
    if (!fin) { perror(in_path); free(dimp); return 1; }
    uint32_t magic = rd_u32(fin), version = rd_u32(fin);
    if (magic != 0x46554747u || (version != 2u && version != 3u)) {
        fprintf(stderr, "not a GGUF v2/v3 file (magic=0x%x ver=%u)\n", magic, version);
        free(dimp); return 1;
    }
    uint64_t n_tensors = rd_u64(fin), n_kv = rd_u64(fin), align = 32u;
    for (uint64_t k = 0; k < n_kv; k++) {
        uint64_t kl = rd_u64(fin);
        char *key = (char *)malloc((size_t)kl + 1u);
        if (fread(key, 1, (size_t)kl, fin) != kl) { fprintf(stderr, "eof key\n"); free(dimp); return 1; }
        key[kl] = 0;
        uint32_t vt = rd_u32(fin);
        skip_gguf_val(fin, vt, &align, key);
        free(key);
    }
    long kv_end = ftell(fin);
    TensorInfo *tis = (TensorInfo *)calloc((size_t)n_tensors, sizeof(TensorInfo));
    for (uint64_t i = 0; i < n_tensors; i++) {
        uint64_t nl = rd_u64(fin);
        tis[i].name = (char *)malloc((size_t)nl + 1u);
        if (fread(tis[i].name, 1, (size_t)nl, fin) != nl) { fprintf(stderr, "eof tname\n"); return 1; }
        tis[i].name[nl] = 0;
        tis[i].n_dims = rd_u32(fin);
        uint64_t nelem = 1u;
        for (uint32_t d = 0; d < tis[i].n_dims; d++) { tis[i].dims[d] = rd_u64(fin); nelem *= tis[i].dims[d]; }
        tis[i].type = rd_u32(fin);
        tis[i].orig_off = rd_u64(fin);
        tis[i].orig_bytes = ggml_tensor_bytes(tis[i].type, nelem);
        if (tis[i].orig_bytes == 0) {
            fprintf(stderr, "unsupported tensor %s type=%u\n", tis[i].name, tis[i].type);
            return 1;
        }
        tis[i].new_type = tis[i].type;
        tis[i].new_bytes = tis[i].orig_bytes;
        tis[i].convert = should_convert(&tis[i], quant_embd);
    }
    uint64_t data_start = align_up((uint64_t)ftell(fin), align);

    FILE *fout = fopen(out_path, "wb");
    if (!fout) { perror(out_path); return 1; }
    if (fseek(fin, 0, SEEK_SET) != 0) { perror("fseek 0"); return 1; }
    copy_bytes(fin, fout, (uint64_t)kv_end);
    long tinfo_pos = ftell(fout);
    for (uint64_t i = 0; i < n_tensors; i++) {
        uint64_t nl = (uint64_t)strlen(tis[i].name);
        wr_u64(fout, nl); fwrite(tis[i].name, 1, (size_t)nl, fout);
        wr_u32(fout, tis[i].n_dims);
        for (uint32_t d = 0; d < tis[i].n_dims; d++) wr_u64(fout, tis[i].dims[d]);
        wr_u32(fout, tis[i].new_type);
        wr_u64(fout, 0u);
    }
    uint64_t out_data_start = align_up((uint64_t)ftell(fout), align);
    for (uint64_t p = (uint64_t)ftell(fout); p < out_data_start; p++) fputc(0, fout);

    /* Process in bounded batches of n_threads tensors to keep peak RAM low even on 7B+ models! */
    uint64_t cur_off = 0u, tot_orig = 0u, tot_new = 0u, converted = 0u;
    for (uint64_t base = 0; base < n_tensors; base += (uint64_t)n_threads) {
        uint64_t batch_n = n_tensors - base;
        if (batch_n > (uint64_t)n_threads) batch_n = (uint64_t)n_threads;
        for (uint64_t j = 0; j < batch_n; j++) {
            TensorInfo *ti = &tis[base + j];
            if (ti->convert) {
                if (fseek(fin, (long)(data_start + ti->orig_off), SEEK_SET) != 0) { perror("fseek data"); return 1; }
                ti->raw_in = (uint8_t *)malloc((size_t)ti->orig_bytes);
                if (!ti->raw_in || fread(ti->raw_in, 1, (size_t)ti->orig_bytes, fin) != ti->orig_bytes) {
                    fprintf(stderr, "read err %s\n", ti->name); return 1;
                }
            }
        }
        if (n_threads > 1 && batch_n > 1) {
            pthread_t th[16];
            WorkBatch wb[16];
            for (uint64_t j = 0; j < batch_n; j++) {
                wb[j].tis = tis; wb[j].start_idx = base + j; wb[j].count = 1;
                wb[j].preset = &preset; wb[j].dimp = dimp; wb[j].dimp_cols = dimp_cols; wb[j].err = 0;
                pthread_create(&th[j], NULL, worker_encode, &wb[j]);
            }
            for (uint64_t j = 0; j < batch_n; j++) {
                pthread_join(th[j], NULL);
                if (wb[j].err) { fprintf(stderr, "encode error on %s\n", tis[base + j].name); return 1; }
            }
        } else {
            WorkBatch wb = { tis, base, batch_n, &preset, dimp, dimp_cols, 0 };
            worker_encode(&wb);
            if (wb.err) { fprintf(stderr, "encode error in batch starting %llu\n", (unsigned long long)base); return 1; }
        }
        for (uint64_t j = 0; j < batch_n; j++) {
            TensorInfo *ti = &tis[base + j];
            uint64_t aligned = align_up(cur_off, align);
            for (uint64_t p = cur_off; p < aligned; p++) fputc(0, fout);
            cur_off = aligned;
            ti->new_off = cur_off;
            tot_orig += ti->orig_bytes;
            if (ti->convert) {
                if (fwrite(ti->encoded, 1, ti->encoded_len, fout) != ti->encoded_len) { perror("write jtq2"); return 1; }
                uint32_t cols = (uint32_t)ti->dims[0], rows = (uint32_t)ti->dims[1];
                printf("  [JTQ2 %-6s] %-36s %4ux%-5u | %8llu -> %8llu B (%.3f bpw) | SQNR=%5.2f dB\n",
                       preset_name, ti->name, rows, cols,
                       (unsigned long long)ti->orig_bytes, (unsigned long long)ti->encoded_len,
                       (double)ti->encoded_len * 8.0 / ((double)rows * cols), ti->sqnr);
                free(ti->encoded); ti->encoded = NULL;
                converted++;
            } else {
                if (fseek(fin, (long)(data_start + ti->orig_off), SEEK_SET) != 0) { perror("fseek copy"); return 1; }
                copy_bytes(fin, fout, ti->orig_bytes);
            }
            cur_off += ti->new_bytes;
            tot_new += ti->new_bytes;
        }
    }

    if (fseek(fout, tinfo_pos, SEEK_SET) != 0) { perror("fseek patch"); return 1; }
    for (uint64_t i = 0; i < n_tensors; i++) {
        uint64_t nl = (uint64_t)strlen(tis[i].name);
        wr_u64(fout, nl); fwrite(tis[i].name, 1, (size_t)nl, fout);
        wr_u32(fout, tis[i].n_dims);
        for (uint32_t d = 0; d < tis[i].n_dims; d++) wr_u64(fout, tis[i].dims[d]);
        wr_u32(fout, tis[i].new_type);
        wr_u64(fout, tis[i].new_off);
    }
    fclose(fin); fclose(fout);
    printf("DONE %s -> %s | preset=%s | threads=%d | converted=%llu/%llu | payload %.2f -> %.2f MiB (%.1f%% smaller)\n",
           in_path, out_path, preset_name, n_threads,
           (unsigned long long)converted, (unsigned long long)n_tensors,
           (double)tot_orig / (1024.0 * 1024.0), (double)tot_new / (1024.0 * 1024.0),
           tot_orig ? (1.0 - (double)tot_new / (double)tot_orig) * 100.0 : 0.0);
    for (uint64_t i = 0; i < n_tensors; i++) free(tis[i].name);
    free(tis); free(dimp);
    return 0;
}
