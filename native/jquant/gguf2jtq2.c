/*
 * gguf2jtq2.c — Standalone multi-threaded GGUF v2/v3 -> zero-copy mmap JTQ2 converter.
 *
 * Preserves ALL GGUF metadata, tokenizer, norms, biases, and (by default) token_embd.
 * Re-quantizes 2D matvec weight tensors (F32, F16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0,
 * Q3_K, Q4_K, Q5_K, Q6_K, IQ4_NL, IQ4_XS) into GGML_TYPE_JTQ2 = 100 in the
 * exact zero-copy mmap layout consumed by Jytron's `jtq2_matvec_mmap` VM & ARM64 kernel.
 *
 * Usage:
 *   ./gguf2jtq2 <in.gguf> <out.gguf> [--preset AUTO|JTQ3|JTQ3-z0.8|JTQ3-z1.0|JTQ3-z1.2|JTQ2K|JTQ2|JTQ2+|JTQ4|JTQ8|JTQ16|j0.7..j16]
 *                                    [--threads N] [--keep-embd | --quant-embd] [--edge-boost]
 *                                    [--dimp <flat_f32_path>]
 */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <strings.h>
#include <math.h>
#include <pthread.h>
#include <unistd.h>
#include "../jy_progress.h"
#include "jquant.h"
#include "jquant_v9_simd.h"
#include "jquant_v10_simd.h"
#include "jquant_v12.h"
#include "jquant_v13.h"
#include "jquant_jtq2k.h"
#include "jquant_jtq4k.h"
#include "jquant_jtq8k.h"

#define GGML_TYPE_F32    0u
#define GGML_TYPE_F16    1u
#define GGML_TYPE_Q4_0   2u
#define GGML_TYPE_Q4_1   3u
#define GGML_TYPE_Q5_0   6u
#define GGML_TYPE_Q5_1   7u
#define GGML_TYPE_Q8_0   8u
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
           t == GGML_TYPE_Q8_0 ||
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

/* Tensor role classifier (hybrid precision protection for MoE/JoE models):
 *   - NORM_BIAS: 1D, *norm*, *bias* -> always verbatim
 *   - ROUTER:    *gate_inp*, *router* -> ALWAYS protected at JTQ16 (FP16/F32, never 2-bit!)
 *   - SHARED:    *shexp*, *shared_expert* -> minimum JTQ8 precision floor
 *   - EMBED:     token_embd.weight -> kept unless --quant-embd
 *   - ROUTED:    *ffn_*_exps*, *_exps*, *expert* -> safe down to JTQ2
 *   - DENSE:     all other 2D weight tensors -> target tier
 */
enum {
    JTQ_ROLE_NORM_BIAS = 0,
    JTQ_ROLE_ROUTER = 1,
    JTQ_ROLE_SHARED_EXPERT = 2,
    JTQ_ROLE_EMBED = 3,
    JTQ_ROLE_ROUTED_EXPERT = 4,
    JTQ_ROLE_ATTN_DENSE = 5
};

static int jtq_tensor_role(const TensorInfo *ti) {
    if (ti->n_dims != 2) return JTQ_ROLE_NORM_BIAS;
    if (strstr(ti->name, "norm") || strstr(ti->name, "bias")) return JTQ_ROLE_NORM_BIAS;
    if (strstr(ti->name, "gate_inp") || strstr(ti->name, "router")) return JTQ_ROLE_ROUTER;
    if (strstr(ti->name, "shexp") || strstr(ti->name, "shared_expert")) return JTQ_ROLE_SHARED_EXPERT;
    if (strcmp(ti->name, "token_embd.weight") == 0) return JTQ_ROLE_EMBED;
    if (strstr(ti->name, "_exps") || strstr(ti->name, "expert")) return JTQ_ROLE_ROUTED_EXPERT;
    return JTQ_ROLE_ATTN_DENSE;
}

static int should_convert(const TensorInfo *ti, int quant_embd) {
    int role = jtq_tensor_role(ti);
    if (role == JTQ_ROLE_NORM_BIAS || role == JTQ_ROLE_ROUTER) return 0;
    if (!dequant_supported(ti->type)) return 0;
    if (ti->dims[0] == 0 || ti->dims[1] == 0 || ti->dims[0] > 32768) return 0;
    if (role == JTQ_ROLE_EMBED && !quant_embd) return 0;
    return 1;
}

/* Streaming multi-threaded JTQ2 v6 (JTQ2K: 84 B/256 ASYM-16 + L2-CD3 + auto-WHT32 + Q8g32) writer.
 * Emits 40-byte JTQ2TensorHdr with JTQ2_FLAG_JTQ2K (256) and optional JTQ2_FLAG_WHT32 (512).
 * Uses bounded row bands (<16 MB peak RAM even for 32-36B models!). */
typedef struct {
    const float *w_band;
    uint8_t *enc_band;
    uint32_t cols, cols_pad, row_start, row_end;
    uint64_t row_enc_b;
    int use_wht, calc_sqnr;
    double sig, err;
} JTQ2KJob;

static void *jtq2k_band_worker(void *arg) {
    JTQ2KJob *j = (JTQ2KJob *)arg;
    float *w_pad = (float *)calloc((size_t)j->cols_pad, 4u);
    float *w_rec = j->calc_sqnr ? (float *)malloc((size_t)j->cols_pad * 4u) : NULL;
    if (!w_pad || (j->calc_sqnr && !w_rec)) { free(w_pad); free(w_rec); return NULL; }
    double sig = 0.0, err = 0.0;
    for (uint32_t lr = j->row_start; lr < j->row_end; lr++) {
        const float *src = j->w_band + (size_t)lr * j->cols;
        memcpy(w_pad, src, (size_t)j->cols * 4u);
        if (j->cols_pad > j->cols) memset(w_pad + j->cols, 0, (size_t)(j->cols_pad - j->cols) * 4u);
        JTQ2KBlock *dst = (JTQ2KBlock *)(j->enc_band + (size_t)lr * j->row_enc_b);
        jtq2k_encode_row(w_pad, dst, j->cols_pad, j->use_wht);
        if (j->calc_sqnr) {
            jtq2k_dequant_row(dst, w_rec, j->cols_pad, j->use_wht);
            for (uint32_t c = 0; c < j->cols; c++) {
                double d = (double)src[c] - (double)w_rec[c];
                sig += (double)src[c] * (double)src[c];
                err += d * d;
            }
        }
    }
    free(w_pad);
    free(w_rec);
    j->sig = sig;
    j->err = err;
    return NULL;
}

static int stream_encode_jtq2k(FILE *fin, FILE *fout, uint64_t data_start, TensorInfo *ti,
                               int calc_sqnr, int n_threads, int *out_use_wht) {
    uint32_t cols = (uint32_t)ti->dims[0];
    uint32_t rows = (uint32_t)ti->dims[1];
    uint32_t rows_pad = (rows + 3u) & ~3u;
    uint32_t cols_pad = (cols + 255u) & ~255u;
    uint32_t nb = cols_pad / 256u;
    uint64_t row_enc_b = (uint64_t)nb * JTQ2K_BLK_BYTES;
    uint64_t rb = ti->orig_bytes / rows;

    /* Pass 1: fast sampled auto-WHT32 detection (up to 16 rows across tensor) */
    int use_wht = 0;
    {
        uint8_t *raw = (uint8_t *)malloc((size_t)rb);
        float *w_row = (float *)malloc((size_t)cols * 4u);
        if (!raw || !w_row) { free(raw); free(w_row); return -1; }
        uint32_t rstep = (rows > 16u) ? (rows / 16u) : 1u;
        double sum_m2 = 0.0, sum_v = 0.0;
        size_t cnt = 0;
        for (uint32_t r = 0; r < rows; r += rstep) {
            if (fseek(fin, (long)(data_start + ti->orig_off + (uint64_t)r * rb), SEEK_SET) != 0 ||
                fread(raw, 1, (size_t)rb, fin) != rb) {
                free(raw); free(w_row); return -1;
            }
            dequant_row(ti->type, raw, cols, w_row);
            for (uint32_t b = 0; b + 16u <= cols; b += 16u) {
                double m = 0.0, e = 0.0;
                for (int l = 0; l < 16; l++) {
                    double v = (double)w_row[b + l];
                    m += v; e += v * v;
                }
                m /= 16.0;
                sum_m2 += m * m;
                sum_v += e / 16.0;
                cnt++;
            }
        }
        if (cnt > 0 && sum_v > 0.0 && (sum_m2 / sum_v) < 0.22) use_wht = 1;
        free(raw); free(w_row);
    }
    if (out_use_wht) *out_use_wht = use_wht;

    JTQ2TensorHdr hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.rows = rows;
    hdr.cols = cols;
    hdr.rows_pad = rows_pad;
    hdr.cols_pad = cols_pad;
    hdr.flags = JTQ2_FLAG_JTQ2K | (use_wht ? JTQ2_FLAG_WHT32 : 0u);
    hdr.n_sym = 4u;
    hdr.kmax = 256u;
    hdr.blob_bytes = (uint64_t)rows_pad * row_enc_b;
    if (fwrite(&hdr, sizeof(hdr), 1, fout) != 1) return -1;

    uint32_t band_rows = (uint32_t)(8u * 1024u * 1024u / ((size_t)cols * 4u + 1u));
    if (band_rows < 4u) band_rows = 4u;
    if (band_rows > 256u) band_rows = 256u;
    if (band_rows > rows) band_rows = rows;

    uint8_t *raw = (uint8_t *)malloc((size_t)rb);
    float *w_band = (float *)malloc((size_t)band_rows * cols * 4u);
    uint8_t *enc_band = (uint8_t *)malloc((size_t)band_rows * (size_t)row_enc_b);
    if (!raw || !w_band || !enc_band) { free(raw); free(w_band); free(enc_band); return -1; }
    if (fseek(fin, (long)(data_start + ti->orig_off), SEEK_SET) != 0) {
        free(raw); free(w_band); free(enc_band); return -1;
    }

    double sig = 0.0, err = 0.0;
    for (uint32_t r0 = 0; r0 < rows; r0 += band_rows) {
        uint32_t bn = rows - r0;
        if (bn > band_rows) bn = band_rows;
        for (uint32_t lr = 0; lr < bn; lr++) {
            if (fread(raw, 1, (size_t)rb, fin) != rb) {
                free(raw); free(w_band); free(enc_band); return -1;
            }
            dequant_row(ti->type, raw, cols, w_band + (size_t)lr * cols);
        }
        int nt = n_threads;
        if (nt > (int)bn) nt = (int)bn;
        if (nt <= 1) {
            JTQ2KJob job = { w_band, enc_band, cols, cols_pad, 0, bn, row_enc_b, use_wht, calc_sqnr, 0.0, 0.0 };
            jtq2k_band_worker(&job);
            sig += job.sig; err += job.err;
        } else {
            pthread_t th[16];
            JTQ2KJob jobs[16];
            uint32_t per = (bn + (uint32_t)nt - 1u) / (uint32_t)nt;
            int spawned = 0;
            for (int t = 0; t < nt; t++) {
                uint32_t rs = (uint32_t)t * per;
                uint32_t re = rs + per;
                if (rs >= bn) break;
                if (re > bn) re = bn;
                jobs[spawned] = (JTQ2KJob){ w_band, enc_band, cols, cols_pad, rs, re, row_enc_b, use_wht, calc_sqnr, 0.0, 0.0 };
                pthread_create(&th[spawned], NULL, jtq2k_band_worker, &jobs[spawned]);
                spawned++;
            }
            for (int t = 0; t < spawned; t++) {
                pthread_join(th[t], NULL);
                sig += jobs[t].sig; err += jobs[t].err;
            }
        }
        size_t wr_b = (size_t)bn * (size_t)row_enc_b;
        if (fwrite(enc_band, 1, wr_b, fout) != wr_b) {
            free(raw); free(w_band); free(enc_band); return -1;
        }
    }
    /* Zero-pad rows_pad - rows trailing rows for 4-row tile alignment */
    if (rows_pad > rows) {
        memset(enc_band, 0, (size_t)row_enc_b);
        for (uint32_t r = rows; r < rows_pad; r++) {
            if (fwrite(enc_band, 1, (size_t)row_enc_b, fout) != (size_t)row_enc_b) {
                free(raw); free(w_band); free(enc_band); return -1;
            }
        }
    }
    free(raw); free(w_band); free(enc_band);
    ti->encoded_len = sizeof(JTQ2TensorHdr) + (size_t)hdr.blob_bytes;
    ti->new_type = GGML_TYPE_JTQ2;
    ti->new_bytes = (uint64_t)ti->encoded_len;
    ti->sqnr = (calc_sqnr && err > 0.0) ? (10.0 * log10(sig / err)) : (calc_sqnr ? 99.9 : 0.0);
    return 0;
}

/* Streaming multi-threaded JTQ4K (1024u, 18 B/32) or JTQ8K (2048u, 34 B/32) v6 writer.
 * Uses auto-WHT32 (flag 512u), exact L2 scale refit, and INT8-g32 activations. */
typedef struct {
    const float *w_band;
    uint8_t     *enc_band;
    uint32_t     cols;
    uint32_t     cols_pad;
    uint32_t     r_start;
    uint32_t     r_end;
    uint64_t     row_enc_b;
    int          is_8k;
    int          use_wht;
    int          calc_sqnr;
    double       sig;
    double       err;
} JTQ48KJob;

static void *jtq48k_band_worker(void *arg) {
    JTQ48KJob *j = (JTQ48KJob *)arg;
    float *w_pad = (float *)calloc((size_t)j->cols_pad, 4u);
    float *w_rec = j->calc_sqnr ? (float *)malloc((size_t)j->cols_pad * 4u) : NULL;
    if (!w_pad || (j->calc_sqnr && !w_rec)) { free(w_pad); free(w_rec); return NULL; }
    double sig = 0.0, err = 0.0;
    for (uint32_t r = j->r_start; r < j->r_end; r++) {
        memcpy(w_pad, j->w_band + (size_t)r * j->cols, (size_t)j->cols * 4u);
        if (j->cols_pad > j->cols)
            memset(w_pad + j->cols, 0, (size_t)(j->cols_pad - j->cols) * 4u);
        uint8_t *dst = j->enc_band + (size_t)r * (size_t)j->row_enc_b;
        if (j->is_8k) {
            jtq8k_encode_row(w_pad, (JTQ8KBlock *)dst, (int)j->cols_pad, j->use_wht);
            if (j->calc_sqnr) jtq8k_dequant_row((const JTQ8KBlock *)dst, w_rec, (int)j->cols_pad, j->use_wht);
        } else {
            jtq4k_encode_row(w_pad, (JTQ4KBlock *)dst, (int)j->cols_pad, j->use_wht);
            if (j->calc_sqnr) jtq4k_dequant_row((const JTQ4KBlock *)dst, w_rec, (int)j->cols_pad, j->use_wht);
        }
        if (j->calc_sqnr) {
            for (uint32_t c = 0; c < j->cols; c++) {
                double wv = (double)w_pad[c], d = wv - (double)w_rec[c];
                sig += wv * wv; err += d * d;
            }
        }
    }
    free(w_pad); free(w_rec);
    j->sig = sig; j->err = err;
    return NULL;
}

static int stream_encode_jtq48k(FILE *fin, FILE *fout, uint64_t data_start, TensorInfo *ti,
                                int is_8k, int calc_sqnr, int n_threads, int *out_use_wht) {
    uint32_t cols = (uint32_t)ti->dims[0];
    uint32_t rows = (uint32_t)ti->dims[1];
    uint32_t rows_pad = (rows + 3u) & ~3u;
    uint32_t cols_pad = (cols + 31u) & ~31u;
    uint32_t nb = cols_pad / 32u;
    uint32_t blk_b = is_8k ? 34u : 18u;
    uint64_t row_enc_b = (uint64_t)nb * blk_b;
    uint64_t rb = ti->orig_bytes / rows;

    /* Auto-detect WHT32 on up to 64 sampled rows (identical to JTQ2K) */
    uint32_t sample_rows = rows < 64u ? rows : 64u;
    float *w_samp = (float *)calloc((size_t)sample_rows * cols_pad, 4u);
    uint8_t *raw_s = (uint8_t *)malloc((size_t)rb);
    if (!w_samp || !raw_s) { free(w_samp); free(raw_s); return -1; }
    if (fseek(fin, (long)(data_start + ti->orig_off), SEEK_SET) != 0) {
        free(w_samp); free(raw_s); return -1;
    }
    uint32_t step = (sample_rows < rows) ? (rows / sample_rows) : 1u;
    for (uint32_t s = 0; s < sample_rows; s++) {
        uint32_t r = s * step;
        if (r >= rows) r = rows - 1u;
        if (fseek(fin, (long)(data_start + ti->orig_off + (uint64_t)r * rb), SEEK_SET) != 0 ||
            fread(raw_s, 1, (size_t)rb, fin) != rb) {
            free(w_samp); free(raw_s); return -1;
        }
        dequant_row(ti->type, raw_s, cols, w_samp + (size_t)s * cols_pad);
    }
    int use_wht = jtq2k_detect_wht32(w_samp, (int)sample_rows, (int)cols_pad);
    free(w_samp); free(raw_s);
    if (out_use_wht) *out_use_wht = use_wht;

    JTQ2TensorHdr hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.rows = rows;
    hdr.cols = cols;
    hdr.rows_pad = rows_pad;
    hdr.cols_pad = cols_pad;
    hdr.flags = (is_8k ? JTQ2_FLAG_JTQ8K : JTQ2_FLAG_JTQ4K) | (use_wht ? JTQ2_FLAG_WHT32 : 0u);
    hdr.n_sym = is_8k ? 255u : 16u;
    hdr.kmax = 32u;
    hdr.blob_bytes = (uint64_t)rows_pad * row_enc_b;
    if (fwrite(&hdr, sizeof(hdr), 1, fout) != 1) return -1;

    uint32_t band_rows = (n_threads > 1) ? (uint32_t)(n_threads * 16) : 32u;
    if (band_rows > 256u) band_rows = 256u;
    if (band_rows > rows) band_rows = rows;

    uint8_t *raw = (uint8_t *)malloc((size_t)rb);
    float *w_band = (float *)malloc((size_t)band_rows * cols * 4u);
    uint8_t *enc_band = (uint8_t *)malloc((size_t)band_rows * (size_t)row_enc_b);
    if (!raw || !w_band || !enc_band) { free(raw); free(w_band); free(enc_band); return -1; }
    if (fseek(fin, (long)(data_start + ti->orig_off), SEEK_SET) != 0) {
        free(raw); free(w_band); free(enc_band); return -1;
    }

    double sig = 0.0, err = 0.0;
    for (uint32_t r0 = 0; r0 < rows; r0 += band_rows) {
        uint32_t bn = rows - r0;
        if (bn > band_rows) bn = band_rows;
        for (uint32_t lr = 0; lr < bn; lr++) {
            if (fread(raw, 1, (size_t)rb, fin) != rb) {
                free(raw); free(w_band); free(enc_band); return -1;
            }
            dequant_row(ti->type, raw, cols, w_band + (size_t)lr * cols);
        }
        int nt = n_threads;
        if (nt > (int)bn) nt = (int)bn;
        if (nt <= 1) {
            JTQ48KJob job = { w_band, enc_band, cols, cols_pad, 0, bn, row_enc_b, is_8k, use_wht, calc_sqnr, 0.0, 0.0 };
            jtq48k_band_worker(&job);
            sig += job.sig; err += job.err;
        } else {
            pthread_t th[16];
            JTQ48KJob jobs[16];
            uint32_t per = (bn + (uint32_t)nt - 1u) / (uint32_t)nt;
            int spawned = 0;
            for (int t = 0; t < nt; t++) {
                uint32_t rs = (uint32_t)t * per;
                uint32_t re = rs + per;
                if (rs >= bn) break;
                if (re > bn) re = bn;
                jobs[spawned] = (JTQ48KJob){ w_band, enc_band, cols, cols_pad, rs, re, row_enc_b, is_8k, use_wht, calc_sqnr, 0.0, 0.0 };
                pthread_create(&th[spawned], NULL, jtq48k_band_worker, &jobs[spawned]);
                spawned++;
            }
            for (int t = 0; t < spawned; t++) {
                pthread_join(th[t], NULL);
                sig += jobs[t].sig; err += jobs[t].err;
            }
        }
        size_t wr_b = (size_t)bn * (size_t)row_enc_b;
        if (fwrite(enc_band, 1, wr_b, fout) != wr_b) {
            free(raw); free(w_band); free(enc_band); return -1;
        }
    }
    if (rows_pad > rows) {
        memset(enc_band, 0, (size_t)row_enc_b);
        for (uint32_t r = rows; r < rows_pad; r++) {
            if (fwrite(enc_band, 1, (size_t)row_enc_b, fout) != (size_t)row_enc_b) {
                free(raw); free(w_band); free(enc_band); return -1;
            }
        }
    }
    free(raw); free(w_band); free(enc_band);
    ti->encoded_len = sizeof(JTQ2TensorHdr) + (size_t)hdr.blob_bytes;
    ti->new_type = GGML_TYPE_JTQ2;
    ti->new_bytes = (uint64_t)ti->encoded_len;
    ti->sqnr = (calc_sqnr && err > 0.0) ? (10.0 * log10(sig / err)) : (calc_sqnr ? 99.9 : 0.0);
    return 0;
}

/* Streaming zero-entropy SIMD VQ4 (JTQ4, 4.50 bpw) or IQ8 (JTQ8, 8.50 bpw) writer.
 * Emits 40-byte JTQ2TensorHdr with JTQ2_FLAG_VQ4 (64) or JTQ2_FLAG_IQ8 (128),
 * directly executable by Jytron's C11 VM and standalone ARM64 ELF64 AOT runtime! */
static int stream_encode_fast_block(FILE *fin, FILE *fout, uint64_t data_start, TensorInfo *ti,
                                    int is_iq8, int calc_sqnr) {
    uint32_t cols = (uint32_t)ti->dims[0];
    uint32_t rows = (uint32_t)ti->dims[1];
    uint32_t cols_pad = (cols + 31u) & ~31u;
    uint32_t nb = cols_pad / 32u;
    uint32_t blk_bytes = is_iq8 ? (uint32_t)sizeof(JTQ8Blk32) : (uint32_t)sizeof(JTQ4Blk32);
    size_t row_enc_b = (size_t)nb * blk_bytes;
    uint64_t rb = ti->orig_bytes / rows;

    JTQ2TensorHdr hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.rows = rows;
    hdr.cols = cols;
    hdr.rows_pad = (rows + 3u) & ~3u;
    hdr.cols_pad = cols_pad;
    hdr.flags = is_iq8 ? JTQ2_FLAG_IQ8 : JTQ2_FLAG_VQ4;
    hdr.n_sym = is_iq8 ? 255u : 16u;
    hdr.kmax = 32u;
    hdr.blob_bytes = (uint64_t)rows * (uint64_t)row_enc_b;
    if (fwrite(&hdr, sizeof(hdr), 1, fout) != 1) return -1;

    uint8_t *raw = (uint8_t *)malloc((size_t)rb);
    float *w_row = (float *)malloc((size_t)cols * 4u);
    float *w_rec = calc_sqnr ? (float *)malloc((size_t)cols * 4u) : NULL;
    uint8_t *enc = (uint8_t *)malloc(row_enc_b);
    if (!raw || !w_row || !enc || (calc_sqnr && !w_rec)) {
        free(raw); free(w_row); free(w_rec); free(enc);
        return -1;
    }
    if (fseek(fin, (long)(data_start + ti->orig_off), SEEK_SET) != 0) {
        free(raw); free(w_row); free(w_rec); free(enc);
        return -1;
    }
    double sig = 0.0, err = 0.0;
    for (uint32_t r = 0; r < rows; r++) {
        if (fread(raw, 1, (size_t)rb, fin) != rb) {
            free(raw); free(w_row); free(w_rec); free(enc);
            return -1;
        }
        dequant_row(ti->type, raw, cols, w_row);
        if (is_iq8) {
            jtq8_encode_row((JTQ8Blk32 *)enc, w_row, cols);
            if (calc_sqnr) jtq8_dequant_row((const JTQ8Blk32 *)enc, w_rec, cols);
        } else {
            jtq4_encode_row((JTQ4Blk32 *)enc, w_row, cols);
            if (calc_sqnr) jtq4_dequant_row((const JTQ4Blk32 *)enc, w_rec, cols);
        }
        if (calc_sqnr) {
            for (uint32_t c = 0; c < cols; c++) {
                double d = (double)w_row[c] - (double)w_rec[c];
                sig += (double)w_row[c] * (double)w_row[c];
                err += d * d;
            }
        }
        if (fwrite(enc, 1, row_enc_b, fout) != row_enc_b) {
            free(raw); free(w_row); free(w_rec); free(enc);
            return -1;
        }
    }
    free(raw); free(w_row); free(w_rec); free(enc);
    ti->encoded_len = sizeof(JTQ2TensorHdr) + (size_t)hdr.blob_bytes;
    ti->new_type = GGML_TYPE_JTQ2;
    ti->new_bytes = (uint64_t)ti->encoded_len;
    ti->sqnr = (calc_sqnr && err > 0.0) ? (10.0 * log10(sig / err)) : (calc_sqnr ? 99.9 : 0.0);
    return 0;
}

/* Streaming IEEE-754 FP16 converter (JTQ16 lossless-range tier + router upgrade from Q2_K/etc.) */
static int stream_encode_f16(FILE *fin, FILE *fout, uint64_t data_start, TensorInfo *ti, int calc_sqnr) {
    uint32_t cols = (uint32_t)ti->dims[0];
    uint32_t rows = (uint32_t)ti->dims[1];
    uint64_t rb = ti->orig_bytes / rows;
    uint8_t *raw = (uint8_t *)malloc((size_t)rb);
    float *w_row = (float *)malloc((size_t)cols * 4u);
    uint16_t *h_row = (uint16_t *)malloc((size_t)cols * 2u);
    if (!raw || !w_row || !h_row) { free(raw); free(w_row); free(h_row); return -1; }
    if (fseek(fin, (long)(data_start + ti->orig_off), SEEK_SET) != 0) {
        free(raw); free(w_row); free(h_row); return -1;
    }
    double sig = 0.0, err = 0.0;
    for (uint32_t r = 0; r < rows; r++) {
        if (fread(raw, 1, (size_t)rb, fin) != rb) { free(raw); free(w_row); free(h_row); return -1; }
        dequant_row(ti->type, raw, cols, w_row);
        for (uint32_t c = 0; c < cols; c++) {
            uint16_t h = jtq_f32_to_f16(w_row[c]);
            h_row[c] = h;
            if (calc_sqnr) {
                double d = (double)w_row[c] - (double)jtq_f16_lut[h];
                sig += (double)w_row[c] * (double)w_row[c];
                err += d * d;
            }
        }
        if (fwrite(h_row, 2u, cols, fout) != cols) { free(raw); free(w_row); free(h_row); return -1; }
    }
    free(raw); free(w_row); free(h_row);
    ti->encoded_len = (size_t)rows * (size_t)cols * 2u;
    ti->new_type = GGML_TYPE_F16;
    ti->new_bytes = (uint64_t)ti->encoded_len;
    ti->sqnr = (calc_sqnr && err > 0.0) ? (10.0 * log10(sig / err)) : (calc_sqnr ? 99.9 : 0.0);
    return 0;
}

/* Streaming low-RAM multi-threaded VQ2D tensor encoder (<16 MB RAM even on 7B output.weight!) */
typedef struct {
    FILE *fin;
    uint64_t data_start;
    const TensorInfo *ti;
    uint32_t r0, r1;
    uint32_t cols, cols_pad;
    int sub16, use_gptq, calc_sqnr;
    uint32_t k_esc;
    const int8_t *cb0, *cb1;
    const float *dimp;
    uint8_t *raw_band;
    uint8_t *enc_band;
    JTQ2VqEsc *esc_band;
    uint32_t *esc_cnt_band;
    double sig, err;
} VqRowJob;

static void *vq_row_worker(void *arg) {
    VqRowJob *j = (VqRowJob *)arg;
    uint32_t blk_bytes = j->sub16 ? 74u : 70u;
    uint32_t nb = j->cols_pad / 256u;
    uint32_t row_enc_b = nb * blk_bytes;
    uint64_t rb = j->ti->orig_bytes / j->ti->dims[1];
    float *w_orig = (float *)malloc((size_t)j->cols * 4u);
    float *w_work = (float *)malloc((size_t)j->cols_pad * 4u);
    float *w_rec  = (j->calc_sqnr || j->k_esc > 0) ? (float *)malloc((size_t)j->cols * 4u) : NULL;
    double *top_e2 = (j->k_esc > 0) ? (double *)malloc((size_t)j->k_esc * sizeof(double)) : NULL;
    uint16_t *top_c = (j->k_esc > 0) ? (uint16_t *)malloc((size_t)j->k_esc * 2u) : NULL;
    float *top_d = (j->k_esc > 0) ? (float *)malloc((size_t)j->k_esc * 4u) : NULL;
    if (!w_orig || !w_work) { free(w_orig); free(w_work); free(w_rec); free(top_e2); free(top_c); free(top_d); return (void *)1; }

    double sig = 0.0, err = 0.0;
    for (uint32_t r = j->r0; r < j->r1; r++) {
        uint32_t lr = r - j->r0;
        dequant_row(j->ti->type, j->raw_band + (size_t)lr * rb, j->cols, w_orig);
        jtq_vq2d_encode_row(j->enc_band + (size_t)lr * row_enc_b,
                            w_orig, j->cols, j->cols_pad, j->cb0, j->cb1, j->dimp,
                            j->sub16, j->use_gptq, w_work, w_rec);
        if (j->k_esc > 0 && w_rec && top_e2 && top_c && top_d) {
            uint32_t kn = 0, min_i = 0;
            for (uint32_t c = 0; c < j->cols; c++) {
                double wi = j->dimp ? ((double)j->dimp[c] * j->dimp[c]) : 1.0;
                double d = (double)w_orig[c] - (double)w_rec[c];
                double e2 = wi * d * d;
                if (e2 <= 0.0) continue;
                if (kn < j->k_esc) {
                    top_e2[kn] = e2; top_c[kn] = (uint16_t)c; top_d[kn] = (float)d;
                    if (kn == 0 || e2 < top_e2[min_i]) min_i = kn;
                    kn++;
                } else if (e2 > top_e2[min_i]) {
                    top_e2[min_i] = e2; top_c[min_i] = (uint16_t)c; top_d[min_i] = (float)d;
                    min_i = 0;
                    for (uint32_t m = 1; m < j->k_esc; m++) if (top_e2[m] < top_e2[min_i]) min_i = m;
                }
            }
            for (uint32_t a = 0; a < kn; a++) {
                for (uint32_t b = a + 1; b < kn; b++) {
                    if (top_c[b] < top_c[a]) {
                        uint16_t tc = top_c[a]; top_c[a] = top_c[b]; top_c[b] = tc;
                        float td = top_d[a]; top_d[a] = top_d[b]; top_d[b] = td;
                    }
                }
            }
            JTQ2VqEsc *ed = j->esc_band + (size_t)lr * j->k_esc;
            for (uint32_t m = 0; m < kn; m++) {
                uint16_t df16 = jtq_f32_to_f16(top_d[m]);
                ed[m].col = top_c[m];
                ed[m].delta_f16 = df16;
                w_rec[top_c[m]] += jtq_f16_lut[df16];
            }
            j->esc_cnt_band[lr] = kn;
        }
        if (j->calc_sqnr && w_rec) {
            for (uint32_t c = 0; c < j->cols; c++) {
                double wv = (double)w_orig[c], d = wv - (double)w_rec[c];
                sig += wv * wv; err += d * d;
            }
        }
    }
    j->sig = sig; j->err = err;
    free(w_orig); free(w_work); free(w_rec); free(top_e2); free(top_c); free(top_d);
    return NULL;
}

static int stream_encode_vq2d(FILE *fin, FILE *fout, uint64_t data_start, TensorInfo *ti,
                              int sub16, double esc_frac, int use_gptq, int calc_sqnr,
                              int n_threads, const float *dimp) {
    uint32_t cols = (uint32_t)ti->dims[0];
    uint32_t rows = (uint32_t)ti->dims[1];
    uint32_t rows_pad = (rows + 3u) & ~3u;
    uint32_t cols_pad = (cols + 255u) & ~255u;
    uint32_t flags = JTQ2_FLAG_VQ2D | (sub16 ? JTQ2_FLAG_SUB16 : 0u) | (use_gptq ? JTQ2_FLAG_GPTQ : 0u);
    uint32_t blk_bytes = jtq_vq2d_blk_bytes(flags);
    uint32_t nb = cols_pad / 256u;
    uint32_t row_enc_b = nb * blk_bytes;
    uint64_t rb = ti->orig_bytes / rows;
    uint32_t k_esc = (esc_frac > 0.0 && cols <= 65536u) ? (uint32_t)((double)cols * esc_frac) : 0u;
    if (esc_frac > 0.0 && cols <= 65536u && k_esc == 0u) k_esc = 1u;
    if (k_esc > 0u) flags |= JTQ2_FLAG_ESC;

    uint32_t s_rows = rows < 64u ? rows : 64u;
    float *samp_W = (float *)malloc((size_t)s_rows * cols * 4u);
    uint8_t *raw_row = (uint8_t *)malloc((size_t)rb);
    if (!samp_W || !raw_row) { free(samp_W); free(raw_row); return -1; }
    for (uint32_t si = 0; si < s_rows; si++) {
        uint32_t r = (uint32_t)(((uint64_t)si * rows) / s_rows);
        if (fseek(fin, (long)(data_start + ti->orig_off + (uint64_t)r * rb), SEEK_SET) != 0) {
            free(samp_W); free(raw_row); return -1;
        }
        if (fread(raw_row, 1, (size_t)rb, fin) != rb) { free(samp_W); free(raw_row); return -1; }
        dequant_row(ti->type, raw_row, cols, samp_W + (size_t)si * cols);
    }
    free(raw_row);
    int8_t cb0[16], cb1[16];
    jtq_vq2d_train_cb(samp_W, s_rows, cols, dimp, cb0, cb1);
    free(samp_W);

    long hdr_pos = ftell(fout);
    JTQ2TensorHdr hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.rows = rows; hdr.cols = cols; hdr.rows_pad = rows_pad; hdr.cols_pad = cols_pad;
    hdr.flags = flags; hdr.n_sym = 16u; hdr.kmax = sub16 ? 16u : 32u;
    if (fwrite(&hdr, sizeof(hdr), 1, fout) != 1 ||
        fwrite(cb0, 1, 16u, fout) != 16u ||
        fwrite(cb1, 1, 16u, fout) != 16u) return -1;

    uint32_t band_rows = 256u;
    if (band_rows > rows) band_rows = rows;
    size_t per_row_est = (size_t)rb + (size_t)row_enc_b + (size_t)k_esc * sizeof(JTQ2VqEsc);
    while (band_rows > 16u && (size_t)band_rows * per_row_est > 16u * 1024u * 1024u) band_rows >>= 1;
    uint8_t *raw_band = (uint8_t *)malloc((size_t)band_rows * rb);
    uint8_t *enc_band = (uint8_t *)malloc((size_t)band_rows * row_enc_b);
    JTQ2VqEsc *esc_band = (k_esc > 0u) ? (JTQ2VqEsc *)malloc((size_t)band_rows * k_esc * sizeof(JTQ2VqEsc)) : NULL;
    uint32_t *esc_cnt_band = (k_esc > 0u) ? (uint32_t *)malloc((size_t)band_rows * 4u) : NULL;
    uint32_t *all_roff = (k_esc > 0u) ? (uint32_t *)calloc((size_t)rows_pad + 1u, 4u) : NULL;
    JTQ2VqEsc *all_esc = NULL;
    size_t all_esc_n = 0;
    if (!raw_band || !enc_band || (k_esc > 0u && (!esc_band || !esc_cnt_band || !all_roff))) {
        free(raw_band); free(enc_band); free(esc_band); free(esc_cnt_band); free(all_roff);
        return -1;
    }
    if (k_esc > 0u) {
        all_esc = (JTQ2VqEsc *)malloc((size_t)rows * k_esc * sizeof(JTQ2VqEsc));
        if (!all_esc) { free(raw_band); free(enc_band); free(esc_band); free(esc_cnt_band); free(all_roff); return -1; }
    }

    double tot_sig = 0.0, tot_err = 0.0;
    for (uint32_t base = 0; base < rows; base += band_rows) {
        uint32_t nr = rows - base;
        if (nr > band_rows) nr = band_rows;
        if (fseek(fin, (long)(data_start + ti->orig_off + (uint64_t)base * rb), SEEK_SET) != 0) return -1;
        if (fread(raw_band, 1, (size_t)nr * rb, fin) != (size_t)nr * rb) return -1;

        int nt = n_threads;
        if ((uint32_t)nt > nr) nt = (int)nr;
        if (nt < 1) nt = 1;
        pthread_t th[16];
        VqRowJob jb[16];
        for (int t = 0; t < nt; t++) {
            uint32_t a = base + (uint32_t)(((uint64_t)t * nr) / (uint64_t)nt);
            uint32_t b = base + (uint32_t)(((uint64_t)(t + 1) * nr) / (uint64_t)nt);
            jb[t].fin = fin; jb[t].data_start = data_start; jb[t].ti = ti;
            jb[t].r0 = a; jb[t].r1 = b; jb[t].cols = cols; jb[t].cols_pad = cols_pad;
            jb[t].sub16 = sub16; jb[t].use_gptq = use_gptq; jb[t].calc_sqnr = calc_sqnr;
            jb[t].k_esc = k_esc; jb[t].cb0 = cb0; jb[t].cb1 = cb1; jb[t].dimp = dimp;
            jb[t].raw_band = raw_band + (size_t)(a - base) * rb;
            jb[t].enc_band = enc_band + (size_t)(a - base) * row_enc_b;
            jb[t].esc_band = (k_esc > 0u) ? (esc_band + (size_t)(a - base) * k_esc) : NULL;
            jb[t].esc_cnt_band = (k_esc > 0u) ? (esc_cnt_band + (size_t)(a - base)) : NULL;
            jb[t].sig = 0.0; jb[t].err = 0.0;
        }
        if (nt == 1) {
            if (vq_row_worker(&jb[0]) != NULL) return -1;
        } else {
            for (int t = 0; t < nt; t++) pthread_create(&th[t], NULL, vq_row_worker, &jb[t]);
            for (int t = 0; t < nt; t++) {
                void *ret = NULL; pthread_join(th[t], &ret);
                if (ret != NULL) return -1;
            }
        }
        for (int t = 0; t < nt; t++) { tot_sig += jb[t].sig; tot_err += jb[t].err; }
        if (fwrite(enc_band, 1, (size_t)nr * row_enc_b, fout) != (size_t)nr * row_enc_b) return -1;
        if (k_esc > 0u) {
            for (uint32_t lr = 0; lr < nr; lr++) {
                all_roff[base + lr] = (uint32_t)all_esc_n;
                uint32_t kn = esc_cnt_band[lr];
                if (kn > 0u) {
                    memcpy(all_esc + all_esc_n, esc_band + (size_t)lr * k_esc, (size_t)kn * sizeof(JTQ2VqEsc));
                    all_esc_n += kn;
                }
            }
        }
    }
    free(raw_band); free(enc_band); free(esc_band); free(esc_cnt_band);

    uint8_t zero[16] = {0};
    size_t raw_blks = (size_t)rows * row_enc_b;
    size_t esc_rel = jtq_vq2d_esc_rel_off(rows_pad, cols_pad, flags);
    size_t pad_blks = esc_rel - raw_blks;
    while (pad_blks > 0u) {
        size_t c = pad_blks > 16u ? 16u : pad_blks;
        if (fwrite(zero, 1, c, fout) != c) return -1;
        pad_blks -= c;
    }

    size_t esc_bytes = 0u;
    if (k_esc > 0u) {
        for (uint32_t r = rows; r <= rows_pad; r++) all_roff[r] = (uint32_t)all_esc_n;
        size_t roff_bytes = (((size_t)rows_pad + 1u) * 4u + 7u) & ~(size_t)7u;
        size_t raw_roff = ((size_t)rows_pad + 1u) * 4u;
        if (fwrite(all_roff, 1, raw_roff, fout) != raw_roff) return -1;
        if (roff_bytes > raw_roff && fwrite(zero, 1, roff_bytes - raw_roff, fout) != roff_bytes - raw_roff) return -1;
        if (all_esc_n > 0u && fwrite(all_esc, sizeof(JTQ2VqEsc), all_esc_n, fout) != all_esc_n) return -1;
        esc_bytes = roff_bytes + all_esc_n * sizeof(JTQ2VqEsc);
        hdr.pad0 = (uint32_t)all_esc_n;
        if (all_esc_n == 0u) hdr.flags &= ~JTQ2_FLAG_ESC;
        free(all_roff); free(all_esc);
    }
    if (fwrite(zero, 1, 16u, fout) != 16u) return -1;
    long end_pos = ftell(fout);

    hdr.blob_bytes = (uint64_t)(esc_rel + esc_bytes + 16u);
    if (fseek(fout, hdr_pos, SEEK_SET) != 0) return -1;
    if (fwrite(&hdr, sizeof(hdr), 1, fout) != 1) return -1;
    if (fseek(fout, end_pos, SEEK_SET) != 0) return -1;

    ti->encoded_len = sizeof(JTQ2TensorHdr) + 32u + (size_t)hdr.blob_bytes;
    ti->new_type = GGML_TYPE_JTQ2;
    ti->new_bytes = (uint64_t)ti->encoded_len;
    ti->sqnr = (calc_sqnr && tot_err > 0.0) ? (10.0 * log10(tot_sig / tot_err)) : (calc_sqnr ? 99.9 : 0.0);
    return 0;
}

typedef struct {
    const uint8_t *raw_band;
    uint8_t *enc_band;
    uint32_t type;
    uint64_t rb;
    uint32_t rows, cols, cols_pad;
    uint32_t r_start;
    uint32_t rg_start, rg_end;
    size_t rg_enc_b;
    uint32_t v9_flags;
    int calc_sqnr;
    double sig, err;
} V9RgJob;

static void *v9_rg_band_worker(void *arg) {
    V9RgJob *jb = (V9RgJob *)arg;
    float *w_src = (float *)malloc(16u * (size_t)jb->cols * sizeof(float));
    float *w_rot = (float *)malloc(16u * (size_t)jb->cols_pad * sizeof(float));
    float *tmp = (float *)malloc((size_t)jb->cols_pad * sizeof(float));
    float *w_rec = jb->calc_sqnr ? (float *)malloc((size_t)jb->cols_pad * sizeof(float)) : NULL;
    if (!w_src || !w_rot || !tmp || (jb->calc_sqnr && !w_rec)) {
        free(w_src); free(w_rot); free(tmp); free(w_rec);
        return (void *)(intptr_t)-1;
    }
    double sig = 0.0, err = 0.0;
    for (uint32_t lrg = jb->rg_start; lrg < jb->rg_end; lrg++) {
        uint32_t gr = jb->r_start + lrg * 16u;
        uint32_t rlim = (jb->rows - gr < 16u) ? (jb->rows - gr) : 16u;
        for (uint32_t lr = 0u; lr < rlim; lr++) {
            uint32_t band_row = lrg * 16u + lr;
            dequant_row(jb->type, jb->raw_band + (size_t)band_row * (size_t)jb->rb,
                        jb->cols, w_src + (size_t)lr * jb->cols);
        }
        uint8_t *dst_rg = jb->enc_band + (size_t)lrg * jb->rg_enc_b;
        jtq_v9_encode_row_group(jb->v9_flags, w_src, rlim, jb->cols, jb->cols_pad,
                                w_rot, tmp, dst_rg);
        if (jb->calc_sqnr) {
            for (uint32_t lr = 0u; lr < rlim; lr++) {
                const float *orig_rot = w_rot + (size_t)lr * jb->cols_pad;
                if (jb->v9_flags & JTQ2_FLAG_V9_2D16)
                    jtq_v9_dequant_row_2d16((const V9_2D16_V16 *)dst_rg, lr, jb->cols_pad, w_rec);
                else if (jb->v9_flags & JTQ2_FLAG_V9_2D32)
                    jtq_v9_dequant_row_2d32((const V9_2D32_V16 *)dst_rg, lr, jb->cols_pad, w_rec);
                else if (jb->v9_flags & JTQ2_FLAG_V9_4B64)
                    jtq_v9_dequant_row_4b64((const V9_4B_B64 *)dst_rg, lr, jb->cols_pad, w_rec);
                else if (jb->v9_flags & JTQ2_FLAG_V9_5B32)
                    jtq_v9_dequant_row_5b32((const V9_5B_V16 *)dst_rg, lr, jb->cols_pad, w_rec);
                else if (jb->v9_flags & JTQ2_FLAG_V9_6BF)
                    jtq_v9_dequant_row_6bf((const V9_6B_FAST *)dst_rg, lr, jb->cols_pad, w_rec);
                for (uint32_t c = 0u; c < jb->cols_pad; c++) {
                    double df = (double)orig_rot[c] - (double)w_rec[c];
                    sig += (double)orig_rot[c] * (double)orig_rot[c];
                    err += df * df;
                }
            }
        }
    }
    free(w_src); free(w_rot); free(tmp); free(w_rec);
    jb->sig = sig;
    jb->err = err;
    return NULL;
}

static const char *v9_tag_name(uint32_t v9_flags) {
    if (v9_flags & JTQ2_FLAG_V9_2D16) return "V9-2D16";
    if (v9_flags & JTQ2_FLAG_V9_2D32) return "V9-2D32";
    if (v9_flags & JTQ2_FLAG_V9_4B64) return "V9-4B64";
    if (v9_flags & JTQ2_FLAG_V9_5B32) return "V9-5B32";
    if (v9_flags & JTQ2_FLAG_V9_6BF)  return "V9-6BF ";
    return "V9     ";
}

static int stream_encode_v9(FILE *fin, FILE *fout, uint64_t data_start, TensorInfo *ti,
                            uint32_t v9_flags, int calc_sqnr, int n_threads) {
    uint32_t cols = (uint32_t)ti->dims[0];
    uint32_t rows = (uint32_t)ti->dims[1];
    uint32_t rows_pad = (rows + 15u) & ~15u;
    uint32_t cols_pad = (cols + 255u) & ~255u;
    uint32_t n_rg = (rows + 15u) >> 4;
    size_t blk_bytes = jtq_v9_block_bytes(v9_flags);
    if (blk_bytes == 0u || cols_pad == 0u || rows == 0u) return -1;
    uint32_t nb = cols_pad / 256u;
    size_t rg_enc_b = (size_t)nb * blk_bytes;
    size_t blob_bytes = jtq_v9_tensor_bytes(v9_flags, rows, cols_pad);
    uint64_t rb = ti->orig_bytes / rows;

    JTQ2TensorHdr hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.rows = rows;
    hdr.cols = cols;
    hdr.rows_pad = rows_pad;
    hdr.cols_pad = cols_pad;
    hdr.flags = v9_flags;
    hdr.n_sym = (v9_flags & (JTQ2_FLAG_V9_2D16 | JTQ2_FLAG_V9_4B64)) ? 16u :
                ((v9_flags & (JTQ2_FLAG_V9_2D32 | JTQ2_FLAG_V9_5B32)) ? 32u : 64u);
    hdr.kmax = (v9_flags & JTQ2_FLAG_V9_6BF) ? 64u : 32u;
    hdr.blob_bytes = (uint64_t)blob_bytes;
    if (fwrite(&hdr, sizeof(hdr), 1, fout) != 1) return -1;

    uint32_t band_rgs = 32u;
    if (band_rgs > n_rg) band_rgs = n_rg;
    size_t per_rg_est = (size_t)(16u * rb) + rg_enc_b;
    while (band_rgs > 1u && (size_t)band_rgs * per_rg_est > 16u * 1024u * 1024u) band_rgs >>= 1;

    uint8_t *raw_band = (uint8_t *)malloc((size_t)band_rgs * 16u * (size_t)rb);
    uint8_t *enc_band = (uint8_t *)malloc((size_t)band_rgs * rg_enc_b);
    if (!raw_band || !enc_band) { free(raw_band); free(enc_band); return -1; }

    double tot_sig = 0.0, tot_err = 0.0;
    for (uint32_t rg0 = 0u; rg0 < n_rg; rg0 += band_rgs) {
        uint32_t nrgs = n_rg - rg0;
        if (nrgs > band_rgs) nrgs = band_rgs;
        uint32_t r_start = rg0 * 16u;
        uint32_t r_rem = rows - r_start;
        uint32_t r_cnt = (r_rem < nrgs * 16u) ? r_rem : (nrgs * 16u);
        if (fseek(fin, (long)(data_start + ti->orig_off + (uint64_t)r_start * rb), SEEK_SET) != 0) {
            free(raw_band); free(enc_band); return -1;
        }
        if (fread(raw_band, 1, (size_t)r_cnt * (size_t)rb, fin) != (size_t)r_cnt * (size_t)rb) {
            free(raw_band); free(enc_band); return -1;
        }

        int nt = n_threads;
        if ((uint32_t)nt > nrgs) nt = (int)nrgs;
        if (nt < 1) nt = 1;
        pthread_t th[16];
        V9RgJob jb[16];
        for (int t = 0; t < nt; t++) {
            uint32_t ga = (uint32_t)(((uint64_t)t * nrgs) / (uint64_t)nt);
            uint32_t gb = (uint32_t)(((uint64_t)(t + 1) * nrgs) / (uint64_t)nt);
            jb[t].raw_band = raw_band;
            jb[t].enc_band = enc_band;
            jb[t].type = ti->type;
            jb[t].rb = rb;
            jb[t].rows = rows;
            jb[t].cols = cols;
            jb[t].cols_pad = cols_pad;
            jb[t].r_start = r_start;
            jb[t].rg_start = ga;
            jb[t].rg_end = gb;
            jb[t].rg_enc_b = rg_enc_b;
            jb[t].v9_flags = v9_flags;
            jb[t].calc_sqnr = calc_sqnr;
            jb[t].sig = 0.0;
            jb[t].err = 0.0;
        }
        if (nt == 1) {
            if (v9_rg_band_worker(&jb[0]) != NULL) { free(raw_band); free(enc_band); return -1; }
        } else {
            for (int t = 0; t < nt; t++) pthread_create(&th[t], NULL, v9_rg_band_worker, &jb[t]);
            for (int t = 0; t < nt; t++) {
                void *ret = NULL;
                pthread_join(th[t], &ret);
                if (ret != NULL) { free(raw_band); free(enc_band); return -1; }
            }
        }
        for (int t = 0; t < nt; t++) { tot_sig += jb[t].sig; tot_err += jb[t].err; }
        if (fwrite(enc_band, 1, (size_t)nrgs * rg_enc_b, fout) != (size_t)nrgs * rg_enc_b) {
            free(raw_band); free(enc_band); return -1;
        }
    }
    free(raw_band);
    free(enc_band);
    ti->encoded_len = sizeof(JTQ2TensorHdr) + blob_bytes;
    ti->new_type = GGML_TYPE_JTQ2;
    ti->new_bytes = (uint64_t)ti->encoded_len;
    ti->sqnr = (calc_sqnr && tot_err > 0.0) ? (10.0 * log10(tot_sig / tot_err)) : (calc_sqnr ? 99.9 : 0.0);
    return 0;
}

typedef struct {
    const uint8_t *raw_band;
    uint8_t *enc_band;
    uint32_t type;
    uint64_t rb;
    uint32_t rows, cols, cols_pad;
    uint32_t r_start;
    uint32_t rg_start, rg_end;
    size_t rg_enc_b;
    uint32_t v10_flags;
    int calc_sqnr;
    double sig, err;
} V10RgJob;

static void *v10_rg_band_worker(void *arg) {
    V10RgJob *jb = (V10RgJob *)arg;
    float *w_src = (float *)malloc(16u * (size_t)jb->cols * sizeof(float));
    float *w_rot = (float *)malloc(16u * (size_t)jb->cols_pad * sizeof(float));
    float *w_rec = jb->calc_sqnr ? (float *)malloc((size_t)jb->cols_pad * sizeof(float)) : NULL;
    if (!w_src || !w_rot || (jb->calc_sqnr && !w_rec)) {
        free(w_src); free(w_rot); free(w_rec);
        return (void *)(intptr_t)-1;
    }
    double sig = 0.0, err = 0.0;
    for (uint32_t lrg = jb->rg_start; lrg < jb->rg_end; lrg++) {
        uint32_t gr = jb->r_start + lrg * 16u;
        uint32_t rlim = (jb->rows - gr < 16u) ? (jb->rows - gr) : 16u;
        for (uint32_t lr = 0u; lr < rlim; lr++) {
            uint32_t band_row = lrg * 16u + lr;
            dequant_row(jb->type, jb->raw_band + (size_t)band_row * (size_t)jb->rb,
                        jb->cols, w_src + (size_t)lr * jb->cols);
        }
        uint8_t *dst_rg = jb->enc_band + (size_t)lrg * jb->rg_enc_b;
        jtq_v10_encode_row_group(jb->v10_flags, w_src, rlim, jb->cols, jb->cols_pad,
                                 w_rot, dst_rg);
        if (jb->calc_sqnr) {
            for (uint32_t lr = 0u; lr < rlim; lr++) {
                const float *orig_rot = w_rot + (size_t)lr * jb->cols_pad;
                jtq_v10_dequant_row(jb->v10_flags, dst_rg, lr, jb->cols_pad, w_rec);
                for (uint32_t c = 0u; c < jb->cols_pad; c++) {
                    double df = (double)orig_rot[c] - (double)w_rec[c];
                    sig += (double)orig_rot[c] * (double)orig_rot[c];
                    err += df * df;
                }
            }
        }
    }
    free(w_src); free(w_rot); free(w_rec);
    jb->sig = sig;
    jb->err = err;
    return NULL;
}

static const char *v10_tag_name(uint32_t v10_flags) {
    if (v10_flags & JTQ2_FLAG_V10_2Q)   return "V10-2Q  ";
    if (v10_flags & JTQ2_FLAG_V10_2D16) return "V10-2D16";
    if (v10_flags & JTQ2_FLAG_V10_2D32) return "V10-2D32";
    if (v10_flags & JTQ2_FLAG_V10_4B64) return "V10-4B64";
    if (v10_flags & JTQ2_FLAG_V10_5B32) return "V10-5B32";
    if (v10_flags & JTQ2_FLAG_V10_6BF)  return "V10-6BF ";
    return "V10     ";
}

static int stream_encode_v10(FILE *fin, FILE *fout, uint64_t data_start, TensorInfo *ti,
                             uint32_t v10_flags, int calc_sqnr, int n_threads) {
    uint32_t cols = (uint32_t)ti->dims[0];
    uint32_t rows = (uint32_t)ti->dims[1];
    uint32_t rows_pad = (rows + 15u) & ~15u;
    uint32_t cols_pad = (cols + 255u) & ~255u;
    uint32_t n_rg = (rows + 15u) >> 4;
    size_t blk_bytes = jtq_v10_block_bytes(v10_flags);
    if (blk_bytes == 0u || cols_pad == 0u || rows == 0u) return -1;
    uint32_t nb = cols_pad / 256u;
    size_t rg_enc_b = (size_t)nb * blk_bytes;
    size_t blob_bytes = jtq_v10_tensor_bytes(v10_flags, rows, cols_pad);
    uint64_t rb = ti->orig_bytes / rows;

    JTQ2TensorHdr hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.rows = rows;
    hdr.cols = cols;
    hdr.rows_pad = rows_pad;
    hdr.cols_pad = cols_pad;
    hdr.flags = v10_flags;
    hdr.n_sym = (v10_flags & JTQ2_FLAG_V10_2Q) ? 4u :
                ((v10_flags & (JTQ2_FLAG_V10_2D16 | JTQ2_FLAG_V10_4B64)) ? 16u :
                 ((v10_flags & (JTQ2_FLAG_V10_2D32 | JTQ2_FLAG_V10_5B32)) ? 32u : 64u));
    hdr.kmax = (v10_flags & JTQ2_FLAG_V10_6BF) ? 64u : ((v10_flags & JTQ2_FLAG_V10_2Q) ? 64u : 32u);
    hdr.blob_bytes = (uint64_t)blob_bytes;
    if (fwrite(&hdr, sizeof(hdr), 1, fout) != 1) return -1;

    uint32_t band_rgs = 32u;
    if (band_rgs > n_rg) band_rgs = n_rg;
    size_t per_rg_est = (size_t)(16u * rb) + rg_enc_b;
    while (band_rgs > 1u && (size_t)band_rgs * per_rg_est > 16u * 1024u * 1024u) band_rgs >>= 1;

    uint8_t *raw_band = (uint8_t *)malloc((size_t)band_rgs * 16u * (size_t)rb);
    uint8_t *enc_band = (uint8_t *)malloc((size_t)band_rgs * rg_enc_b);
    if (!raw_band || !enc_band) { free(raw_band); free(enc_band); return -1; }

    double tot_sig = 0.0, tot_err = 0.0;
    for (uint32_t rg0 = 0u; rg0 < n_rg; rg0 += band_rgs) {
        uint32_t nrgs = n_rg - rg0;
        if (nrgs > band_rgs) nrgs = band_rgs;
        uint32_t r_start = rg0 * 16u;
        uint32_t r_rem = rows - r_start;
        uint32_t r_cnt = (r_rem < nrgs * 16u) ? r_rem : (nrgs * 16u);
        if (fseek(fin, (long)(data_start + ti->orig_off + (uint64_t)r_start * rb), SEEK_SET) != 0) {
            free(raw_band); free(enc_band); return -1;
        }
        if (fread(raw_band, 1, (size_t)r_cnt * (size_t)rb, fin) != (size_t)r_cnt * (size_t)rb) {
            free(raw_band); free(enc_band); return -1;
        }

        int nt = n_threads;
        if ((uint32_t)nt > nrgs) nt = (int)nrgs;
        if (nt < 1) nt = 1;
        pthread_t th[16];
        V10RgJob jb[16];
        for (int t = 0; t < nt; t++) {
            uint32_t ga = (uint32_t)(((uint64_t)t * nrgs) / (uint64_t)nt);
            uint32_t gb = (uint32_t)(((uint64_t)(t + 1) * nrgs) / (uint64_t)nt);
            jb[t].raw_band = raw_band;
            jb[t].enc_band = enc_band;
            jb[t].type = ti->type;
            jb[t].rb = rb;
            jb[t].rows = rows;
            jb[t].cols = cols;
            jb[t].cols_pad = cols_pad;
            jb[t].r_start = r_start;
            jb[t].rg_start = ga;
            jb[t].rg_end = gb;
            jb[t].rg_enc_b = rg_enc_b;
            jb[t].v10_flags = v10_flags;
            jb[t].calc_sqnr = calc_sqnr;
            jb[t].sig = 0.0;
            jb[t].err = 0.0;
        }
        if (nt == 1) {
            if (v10_rg_band_worker(&jb[0]) != NULL) { free(raw_band); free(enc_band); return -1; }
        } else {
            for (int t = 0; t < nt; t++) pthread_create(&th[t], NULL, v10_rg_band_worker, &jb[t]);
            for (int t = 0; t < nt; t++) {
                void *ret = NULL;
                pthread_join(th[t], &ret);
                if (ret != NULL) { free(raw_band); free(enc_band); return -1; }
            }
        }
        for (int t = 0; t < nt; t++) { tot_sig += jb[t].sig; tot_err += jb[t].err; }
        if (fwrite(enc_band, 1, (size_t)nrgs * rg_enc_b, fout) != (size_t)nrgs * rg_enc_b) {
            free(raw_band); free(enc_band); return -1;
        }
    }
    free(raw_band);
    free(enc_band);
    ti->encoded_len = sizeof(JTQ2TensorHdr) + blob_bytes;
    ti->new_type = GGML_TYPE_JTQ2;
    ti->new_bytes = (uint64_t)ti->encoded_len;
    ti->sqnr = (calc_sqnr && tot_err > 0.0) ? (10.0 * log10(tot_sig / tot_err)) : (calc_sqnr ? 99.9 : 0.0);
    return 0;
}

typedef struct {
    const uint8_t *raw_band;
    uint8_t *enc_band;
    uint32_t type;
    uint64_t rb;
    uint32_t rows, cols, cols_pad;
    uint32_t r_start;
    uint32_t rg_start, rg_end;
    size_t rg_enc_b;
    uint32_t v11_flags;
    int use_v12_cd;
    int use_v13;
    int use_v13_lm;
    int calc_sqnr;
    double sig, err;
} V11RgJob;

static void *v11_rg_band_worker(void *arg) {
    V11RgJob *jb = (V11RgJob *)arg;
    float *w_rot = (float *)malloc(16u * (size_t)jb->cols_pad * sizeof(float));
    float *w_rec = jb->calc_sqnr ? (float *)malloc(256u * sizeof(float)) : NULL;
    if (!w_rot || (jb->calc_sqnr && !w_rec)) {
        free(w_rot); free(w_rec);
        return (void *)(intptr_t)-1;
    }
    size_t tsz = jtq_v11_tile_bytes(jb->v11_flags);
    uint32_t n_tpg = jb->cols_pad / 256u;
    double sig = 0.0, err = 0.0;
    for (uint32_t lrg = jb->rg_start; lrg < jb->rg_end; lrg++) {
        uint32_t gr = jb->r_start + lrg * 16u;
        uint32_t rlim = (jb->rows - gr < 16u) ? (jb->rows - gr) : 16u;
        const float *wr[16];
        for (uint32_t lr = 0u; lr < 16u; lr++) {
            if (lr < rlim) {
                float *dst = w_rot + (size_t)lr * jb->cols_pad;
                uint32_t band_row = lrg * 16u + lr;
                dequant_row(jb->type, jb->raw_band + (size_t)band_row * (size_t)jb->rb,
                            jb->cols, dst);
                if (jb->cols_pad > jb->cols) {
                    memset(dst + jb->cols, 0, (size_t)(jb->cols_pad - jb->cols) * sizeof(float));
                }
                if (jb->v11_flags & JTQ2_FLAG_V10_XRHT) {
                    jtq_v10_xorrht_fwd(dst, jb->cols_pad);
                }
                wr[lr] = dst;
            } else {
                wr[lr] = NULL;
            }
        }
        uint8_t *dst_rg = jb->enc_band + (size_t)lrg * jb->rg_enc_b;
        if (jb->use_v13) {
            jtq_v13_encode_row_group(wr, jb->cols_pad, jb->v11_flags, jb->use_v13_lm, dst_rg);
        } else if (jb->use_v12_cd || (jb->v11_flags & JTQ2_FLAG_V12_3B64)) {
            jtq_v12_encode_row_group(wr, jb->cols_pad, jb->v11_flags, dst_rg);
        } else {
            jtq_v11_encode_row_group(wr, jb->cols_pad, jb->v11_flags, dst_rg);
        }
        if (jb->calc_sqnr) {
            for (uint32_t lr = 0u; lr < rlim; lr++) {
                const float *orig_rot = wr[lr];
                for (uint32_t tp = 0u; tp < n_tpg; tp++) {
                    const uint8_t *dp = dst_rg + (size_t)tp * tsz;
                    if (jb->use_v13_lm && (jb->v11_flags & JTQ2_FLAG_V12_3B64))      jtq_v13_dequant_tile_3q64((const V12_3B64_T *)dp, (int)lr, w_rec);
                    else if (jb->use_v13_lm && (jb->v11_flags & JTQ2_FLAG_V10_4B64)) jtq_v13_dequant_tile_4q64((const V11_4B64_T *)dp, (int)lr, w_rec);
                    else if (jb->v11_flags & JTQ2_FLAG_V12_3B64) jtq_v11_dequant_tile_3b64((const V12_3B64_T *)dp, (int)lr, w_rec);
                    else if (jb->v11_flags & JTQ2_FLAG_V10_2Q)   jtq_v11_dequant_tile_2q  ((const V11_2Q_T *)dp,   (int)lr, w_rec);
                    else if (jb->v11_flags & JTQ2_FLAG_V10_2D16) jtq_v11_dequant_tile_2d16((const V11_2D16_T *)dp, (int)lr, w_rec);
                    else if (jb->v11_flags & JTQ2_FLAG_V10_2D32) jtq_v11_dequant_tile_2d32((const V11_2D32_T *)dp, (int)lr, w_rec);
                    else if (jb->v11_flags & JTQ2_FLAG_V10_4B64) jtq_v11_dequant_tile_4b64((const V11_4B64_T *)dp, (int)lr, w_rec);
                    else if (jb->v11_flags & JTQ2_FLAG_V10_5B32) jtq_v11_dequant_tile_5b32((const V11_5B32_T *)dp, (int)lr, w_rec);
                    else if (jb->v11_flags & JTQ2_FLAG_V10_6BF)  jtq_v11_dequant_tile_6bf ((const V11_6BF_T *)dp,  (int)lr, w_rec);
                    const float *ot = orig_rot + (size_t)tp * 256u;
                    for (uint32_t c = 0u; c < 256u; c++) {
                        double df = (double)ot[c] - (double)w_rec[c];
                        sig += (double)ot[c] * (double)ot[c];
                        err += df * df;
                    }
                }
            }
        }
    }
    free(w_rot); free(w_rec);
    jb->sig = sig;
    jb->err = err;
    return NULL;
}

static const char *v11_tag_name(uint32_t v11_flags, int use_v13_lm) {
    if (v11_flags & JTQ2_FLAG_V12_3B64) return use_v13_lm ? "3Q64" : "3B64";
    if (v11_flags & JTQ2_FLAG_V10_2Q)   return "2Q  ";
    if (v11_flags & JTQ2_FLAG_V10_2D16) return "2D16";
    if (v11_flags & JTQ2_FLAG_V10_2D32) return "2D32";
    if (v11_flags & JTQ2_FLAG_V10_4B64) return use_v13_lm ? "4Q64" : "4B64";
    if (v11_flags & JTQ2_FLAG_V10_5B32) return "5B32";
    if (v11_flags & JTQ2_FLAG_V10_6BF)  return "6BF ";
    return "R16C4";
}

static int stream_encode_v11(FILE *fin, FILE *fout, uint64_t data_start, TensorInfo *ti,
                             uint32_t v11_flags, int use_v12_cd, int use_v13, int use_v13_lm,
                             int calc_sqnr, int n_threads) {
    uint32_t cols = (uint32_t)ti->dims[0];
    uint32_t rows = (uint32_t)ti->dims[1];
    uint32_t rows_pad = (rows + 15u) & ~15u;
    uint32_t cols_pad = (cols + 255u) & ~255u;
    uint32_t n_rg = (rows + 15u) >> 4;
    size_t blk_bytes = jtq_v11_tile_bytes(v11_flags);
    if (blk_bytes == 0u || cols_pad == 0u || rows == 0u) return -1;
    uint32_t nb = cols_pad / 256u;
    size_t rg_enc_b = (size_t)nb * blk_bytes;
    size_t blob_bytes = jtq_v11_blob_bytes(rows, cols_pad, v11_flags);
    uint64_t rb = ti->orig_bytes / rows;
    int eff_lm = (use_v13 && use_v13_lm && (v11_flags & (JTQ2_FLAG_V12_3B64 | JTQ2_FLAG_V10_4B64))) ? 1 : 0;

    JTQ2TensorHdr hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.rows = rows;
    hdr.cols = cols;
    hdr.rows_pad = rows_pad;
    hdr.cols_pad = cols_pad;
    hdr.flags = v11_flags;
    if (use_v12_cd) hdr.flags |= JTQ2_FLAG_V12_CD;
    hdr.n_sym = (v11_flags & JTQ2_FLAG_V12_3B64) ? 8u :
                ((v11_flags & JTQ2_FLAG_V10_2Q) ? 4u :
                 ((v11_flags & (JTQ2_FLAG_V10_2D16 | JTQ2_FLAG_V10_4B64)) ? 16u :
                  ((v11_flags & (JTQ2_FLAG_V10_2D32 | JTQ2_FLAG_V10_5B32)) ? 32u : 64u)));
    hdr.kmax = (v11_flags & (JTQ2_FLAG_V10_6BF | JTQ2_FLAG_V10_2Q | JTQ2_FLAG_V12_3B64)) ? 64u : 32u;
    hdr.pad0 = eff_lm ? JTQ_V13_HDR_TAG : 0u;
    hdr.blob_bytes = (uint64_t)blob_bytes;
    if (fwrite(&hdr, sizeof(hdr), 1, fout) != 1) return -1;

    uint32_t band_rgs = 32u;
    if (band_rgs > n_rg) band_rgs = n_rg;
    size_t per_rg_est = (size_t)(16u * rb) + rg_enc_b;
    while (band_rgs > 1u && (size_t)band_rgs * per_rg_est > 16u * 1024u * 1024u) band_rgs >>= 1;

    uint8_t *raw_band = (uint8_t *)malloc((size_t)band_rgs * 16u * (size_t)rb);
    uint8_t *enc_band = (uint8_t *)malloc((size_t)band_rgs * rg_enc_b);
    if (!raw_band || !enc_band) { free(raw_band); free(enc_band); return -1; }

    double tot_sig = 0.0, tot_err = 0.0;
    for (uint32_t rg0 = 0u; rg0 < n_rg; rg0 += band_rgs) {
        uint32_t nrgs = n_rg - rg0;
        if (nrgs > band_rgs) nrgs = band_rgs;
        uint32_t r_start = rg0 * 16u;
        uint32_t r_rem = rows - r_start;
        uint32_t r_cnt = (r_rem < nrgs * 16u) ? r_rem : (nrgs * 16u);
        if (fseek(fin, (long)(data_start + ti->orig_off + (uint64_t)r_start * rb), SEEK_SET) != 0) {
            free(raw_band); free(enc_band); return -1;
        }
        if (fread(raw_band, 1, (size_t)r_cnt * (size_t)rb, fin) != (size_t)r_cnt * (size_t)rb) {
            free(raw_band); free(enc_band); return -1;
        }

        int nt = n_threads;
        if ((uint32_t)nt > nrgs) nt = (int)nrgs;
        if (nt < 1) nt = 1;
        pthread_t th[16];
        V11RgJob jb[16];
        for (int t = 0; t < nt; t++) {
            uint32_t ga = (uint32_t)(((uint64_t)t * nrgs) / (uint64_t)nt);
            uint32_t gb = (uint32_t)(((uint64_t)(t + 1) * nrgs) / (uint64_t)nt);
            jb[t].raw_band = raw_band;
            jb[t].enc_band = enc_band;
            jb[t].type = ti->type;
            jb[t].rb = rb;
            jb[t].rows = rows;
            jb[t].cols = cols;
            jb[t].cols_pad = cols_pad;
            jb[t].r_start = r_start;
            jb[t].rg_start = ga;
            jb[t].rg_end = gb;
            jb[t].rg_enc_b = rg_enc_b;
            jb[t].v11_flags = hdr.flags;
            jb[t].use_v12_cd = use_v12_cd;
            jb[t].use_v13 = use_v13;
            jb[t].use_v13_lm = eff_lm;
            jb[t].calc_sqnr = calc_sqnr;
            jb[t].sig = 0.0;
            jb[t].err = 0.0;
        }
        if (nt == 1) {
            if (v11_rg_band_worker(&jb[0]) != NULL) { free(raw_band); free(enc_band); return -1; }
        } else {
            for (int t = 0; t < nt; t++) pthread_create(&th[t], NULL, v11_rg_band_worker, &jb[t]);
            for (int t = 0; t < nt; t++) {
                void *ret = NULL;
                pthread_join(th[t], &ret);
                if (ret != NULL) { free(raw_band); free(enc_band); return -1; }
            }
        }
        for (int t = 0; t < nt; t++) { tot_sig += jb[t].sig; tot_err += jb[t].err; }
        if (fwrite(enc_band, 1, (size_t)nrgs * rg_enc_b, fout) != (size_t)nrgs * rg_enc_b) {
            free(raw_band); free(enc_band); return -1;
        }
    }
    free(raw_band);
    free(enc_band);
    ti->encoded_len = sizeof(JTQ2TensorHdr) + blob_bytes;
    ti->new_type = GGML_TYPE_JTQ2;
    ti->new_bytes = (uint64_t)ti->encoded_len;
    ti->sqnr = (calc_sqnr && tot_err > 0.0) ? (10.0 * log10(tot_sig / tot_err)) : (calc_sqnr ? 99.9 : 0.0);
    return 0;
}

static int jtq_parse_layer_idx(const char *name) {
    const char *p = strstr(name, "blk.");
    if (!p) return -1;
    p += 4;
    if (*p < '0' || *p > '9') return -1;
    return atoi(p);
}

static int jtq_is_edge_layer(const char *name, int max_layer) {
    if (max_layer < 3) return 0;
    int l = jtq_parse_layer_idx(name);
    if (l < 0) return 0;
    int edge_w = (max_layer >= 12) ? 2 : 1;
    return (l < edge_w || l > max_layer - edge_w) ? 1 : 0;
}

static int jtq_is_attn_tensor(const char *name) {
    if (!name) return 0;
    return (strstr(name, "attn_") != NULL || strstr(name, ".attention.") != NULL) ? 1 : 0;
}

/* Streaming JTQ3-ZIdx v3 encoder (zero-copy JTQ2TensorHdr mmap layout, <16 MB band RAM!) */
static int stream_encode_jtq3_zidx(FILE *fin, FILE *fout, uint64_t data_start, TensorInfo *ti,
                                   float delta, float dz, float esc_sigma,
                                   int calc_sqnr, const float *dimp) {
    uint32_t cols = (uint32_t)ti->dims[0];
    uint32_t rows = (uint32_t)ti->dims[1];
    if (cols == 0u || rows == 0u || cols > JTQ3_MAX_COLS) return -1;
    uint32_t cols_pad = (cols + 63u) & ~63u;
    uint64_t rb = ti->orig_bytes / rows;
    const float *dp = dimp;

    uint8_t *raw_row = (uint8_t *)malloc((size_t)rb);
    float *w_orig = (float *)malloc((size_t)cols * 4u);
    float *W_all = (float *)malloc((size_t)rows * (size_t)cols * 4u);
    if (!raw_row || !w_orig || !W_all) { free(raw_row); free(w_orig); free(W_all); return -1; }
    for (uint32_t r = 0; r < rows; r++) {
        if (fseek(fin, (long)(data_start + ti->orig_off + (uint64_t)r * rb), SEEK_SET) != 0 ||
            fread(raw_row, 1, (size_t)rb, fin) != rb) {
            free(raw_row); free(w_orig); free(W_all); return -1;
        }
        dequant_row(ti->type, raw_row, cols, W_all + (size_t)r * cols);
    }
    free(raw_row); free(w_orig);

    JTQ3ZIdxTensor tz;
    if (jtq3_zidx_encode_matrix(&tz, W_all, rows, cols, delta, dz, esc_sigma, dp, NULL) != 0) {
        free(W_all); return -1;
    }
    if (jtq3_zidx_write_mmap_file(fout, &tz, delta, dz) != 0) {
        jtq3_zidx_free(&tz); free(W_all); return -1;
    }
    size_t enc_len = jtq3_zidx_mmap_bytes(&tz);
    double sqnr = 0.0;
    if (calc_sqnr) {
        float *Wr = (float *)malloc((size_t)rows * (size_t)cols * 4u);
        if (Wr) {
            jtq3_zidx_dequant(&tz, Wr);
            double sig = 0.0, err = 0.0;
            for (size_t k = 0; k < (size_t)rows * (size_t)cols; k++) {
                double d = (double)W_all[k] - (double)Wr[k];
                sig += (double)W_all[k] * (double)W_all[k];
                err += d * d;
            }
            sqnr = (err > 0.0) ? (10.0 * log10(sig / err)) : 99.9;
            free(Wr);
        }
    }
    jtq3_zidx_free(&tz);
    free(W_all);
    ti->encoded_len = enc_len;
    ti->new_type = GGML_TYPE_JTQ2;
    ti->new_bytes = (uint64_t)enc_len;
    ti->sqnr = sqnr;
    (void)cols_pad;
    return 0;
}

typedef struct {
    TensorInfo *tis;
    uint64_t start_idx;
    uint64_t count;
    const JTQ2Preset *preset;
    const JTQ2Preset *edge_preset;
    int edge_boost;
    int max_layer;
    int use_gptq;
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
        const JTQ2Preset *use_pr = wb->preset;
        if (wb->edge_boost && wb->edge_preset && jtq_is_edge_layer(ti->name, wb->max_layer)) {
            if (wb->edge_preset->delta < use_pr->delta) use_pr = wb->edge_preset;
        }
        /* When --gptq is enabled on tANS presets, pass a damped banded upper-tri feedback U
         * (zero-calibration safe fallback when no Hessian matrix file is supplied). */
        double *gptq_U = NULL;
        if (wb->use_gptq && cols <= 2048u) {
            gptq_U = (double *)calloc((size_t)cols * cols, sizeof(double));
            if (gptq_U) {
                for (uint32_t c = 0; c < cols; c++) {
                    gptq_U[(size_t)c * cols + c] = 1.0;
                    if (c + 1u < cols) gptq_U[(size_t)c * cols + (c + 1u)] = 0.06;
                }
            }
        }
        JTQ2Tensor jt;
        if (jtq_encode_matrix(&jt, W, rows, cols, use_pr, dp, gptq_U) != 0) {
            free(gptq_U); free(W); wb->err = 1; return NULL;
        }
        free(gptq_U);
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
        fprintf(stderr, "usage: %s <in.gguf> <out.gguf> [--preset j2] [--threads N] [--keep-embd|--quant-embd] [--dimp file.f32] [--quiet]\n", argv[0]);
        return 1;
    }
    const char *in_path = argv[1], *out_path = argv[2], *preset_name = "JTQ2K", *dimp_path = NULL;
    int quant_embd = 0, use_gptq = 0, calc_sqnr = 1, edge_boost = 0, quiet = 0;
    double esc_override = -1.0;
    long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
    int n_threads = (ncpu > 0) ? (int)(ncpu > 8 ? 8 : ncpu) : 1;
    for (int i = 3; i < argc; i++) {
        if (strcmp(argv[i], "--preset") == 0 && i + 1 < argc) preset_name = argv[++i];
        else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) n_threads = atoi(argv[++i]);
        else if (strcmp(argv[i], "--dimp") == 0 && i + 1 < argc) dimp_path = argv[++i];
        else if (strcmp(argv[i], "--esc") == 0 && i + 1 < argc) esc_override = atof(argv[++i]);
        else if (strcmp(argv[i], "--gptq") == 0) use_gptq = 1;
        else if (strcmp(argv[i], "--edge-boost") == 0) edge_boost = 1;
        else if (strcmp(argv[i], "--no-sqnr") == 0) calc_sqnr = 0;
        else if (strcmp(argv[i], "--quiet") == 0 || strcmp(argv[i], "-q") == 0) quiet = 1;
        else if (strcmp(argv[i], "--quant-embd") == 0) quant_embd = 1;
        else if (strcmp(argv[i], "--keep-embd") == 0) quant_embd = 0;
        else { fprintf(stderr, "unknown flag: %s\n", argv[i]); return 1; }
    }
    if (n_threads < 1) n_threads = 1;
    if (n_threads > 16) n_threads = 16;
    if (quiet) calc_sqnr = 0;

    int use_vq2d = 0, vq_sub16 = 0, use_jtq16 = 0, use_fast_blk = 0, fast_is_iq8 = 0, use_jtq2k = 0;
    int use_jtq4k = 0, use_jtq8k = 0, use_jtq3 = 0, use_auto = 0, use_v9 = 0, use_v10 = 0, use_v11 = 0, v12_cd = 0;
    int use_v13 = 0, use_v13_lm = 0;
    uint32_t v9_flags = 0u, v10_flags = 0u, v11_flags = 0u;
    float jtq3_delta = 2.30f, jtq3_dz = 0.72f, jtq3_esc = 6.0f;
    double vq_esc = 0.0;
    const char *jtq_pname = preset_name;
    /* JTQ v13 primary presets (R16C4 + XorRHT-1.5p + fast folded VQ + Lloyd-Max 3Q64/4Q64):
     *   JTQ2-MIN / JTQ13-2D16    -> V13 2D16 (2.0625 bpw, fast folded encoder)
     *   JTQ2-FAST / JTQ13-2Q     -> V13 2Q   (2.2500 bpw, Lloyd-Max 4-level, zero shuffle)
     *   JTQ2 / JTQ13 / JTQ13-2D32-> V13 2D32 (2.5625 bpw, fast folded encoder)
     *   JTQ13-3Q64 / JTQ3B       -> V13 3Q64 (3.2500 bpw, Lloyd-Max 3-bit g64, pad0 tag)
     *   JTQ4 / JTQ13-4Q64        -> V13 4Q64 (4.2500 bpw, Lloyd-Max 4-bit g64, pad0 tag)
     *   JTQ5 / JTQ13-5B32        -> V13 5B32 (5.0625 bpw)
     *   JTQ8 / JTQ13-6BF         -> V13 6BF  (6.0625 bpw)
     *   JTQ12-* / JTQ11-* / JTQ10-* / JTQ9-* -> explicit legacy presets for A/B comparison
     *   JTQ2K / JTQ4K / JTQ8K    -> legacy v6/v8 compatible presets
     *   JTQ16                    -> F16 lossless-tier */
    if (strcasecmp(preset_name, "AUTO") == 0 || strcasecmp(preset_name, "JTQ-UNIFIED") == 0 ||
        strcasecmp(preset_name, "UNIFIED") == 0) {
        use_auto = 1; edge_boost = 1;
        jtq3_delta = 2.30f; jtq3_dz = 0.72f; jtq3_esc = 6.0f;
    } else if (strcasecmp(preset_name, "JTQ3") == 0 || strcasecmp(preset_name, "JTQ3-z1.0") == 0 ||
               strcasecmp(preset_name, "z1.0") == 0 || strcasecmp(preset_name, "j3z") == 0) {
        use_jtq3 = 1; jtq3_delta = 2.30f; jtq3_dz = 0.72f; jtq3_esc = 6.0f;
    } else if (strcasecmp(preset_name, "JTQ3-z0.8") == 0 || strcasecmp(preset_name, "z0.8") == 0) {
        use_jtq3 = 1; jtq3_delta = 2.80f; jtq3_dz = 0.85f; jtq3_esc = 6.0f;
    } else if (strcasecmp(preset_name, "JTQ3-z1.2") == 0 || strcasecmp(preset_name, "z1.2") == 0) {
        use_jtq3 = 1; jtq3_delta = 1.90f; jtq3_dz = 0.65f; jtq3_esc = 6.0f;
    } else if (strcasecmp(preset_name, "JTQ2-MIN") == 0 || strcasecmp(preset_name, "JTQ13-2D16") == 0 ||
               strcasecmp(preset_name, "j13-2d16") == 0) {
        use_v11 = 1; v12_cd = 1; use_v13 = 1; use_v13_lm = 1;
        v11_flags = JTQ2_FLAG_V11_R16C4 | JTQ2_FLAG_V12_CD | JTQ2_FLAG_V10_XRHT | JTQ2_FLAG_V10_2D16;
    } else if (strcasecmp(preset_name, "JTQ2-FAST") == 0 || strcasecmp(preset_name, "JTQ13-2Q") == 0 ||
               strcasecmp(preset_name, "j13-2q") == 0 || strcasecmp(preset_name, "j2q") == 0) {
        use_v11 = 1; v12_cd = 1; use_v13 = 1; use_v13_lm = 1;
        v11_flags = JTQ2_FLAG_V11_R16C4 | JTQ2_FLAG_V12_CD | JTQ2_FLAG_V10_XRHT | JTQ2_FLAG_V10_2Q;
    } else if (strcasecmp(preset_name, "JTQ2") == 0 || strcasecmp(preset_name, "JTQ13") == 0 ||
               strcasecmp(preset_name, "JTQ13-2D32") == 0 || strcasecmp(preset_name, "j13-2d32") == 0) {
        use_v11 = 1; v12_cd = 1; use_v13 = 1; use_v13_lm = 1;
        v11_flags = JTQ2_FLAG_V11_R16C4 | JTQ2_FLAG_V12_CD | JTQ2_FLAG_V10_XRHT | JTQ2_FLAG_V10_2D32;
    } else if (strcasecmp(preset_name, "JTQ13-3Q64") == 0 || strcasecmp(preset_name, "JTQ3-3Q64") == 0 ||
               strcasecmp(preset_name, "JTQ3B") == 0 || strcasecmp(preset_name, "j13-3q64") == 0) {
        use_v11 = 1; v12_cd = 1; use_v13 = 1; use_v13_lm = 1;
        v11_flags = JTQ2_FLAG_V11_R16C4 | JTQ2_FLAG_V12_CD | JTQ2_FLAG_V12_3B64 | JTQ2_FLAG_V10_XRHT;
    } else if (strcasecmp(preset_name, "JTQ4") == 0 || strcasecmp(preset_name, "JTQ13-4Q64") == 0 ||
               strcasecmp(preset_name, "j13-4q64") == 0) {
        use_v11 = 1; v12_cd = 1; use_v13 = 1; use_v13_lm = 1;
        v11_flags = JTQ2_FLAG_V11_R16C4 | JTQ2_FLAG_V12_CD | JTQ2_FLAG_V10_XRHT | JTQ2_FLAG_V10_4B64;
    } else if (strcasecmp(preset_name, "JTQ5") == 0 || strcasecmp(preset_name, "JTQ13-5B32") == 0 ||
               strcasecmp(preset_name, "j13-5b32") == 0) {
        use_v11 = 1; v12_cd = 1; use_v13 = 1; use_v13_lm = 0;
        v11_flags = JTQ2_FLAG_V11_R16C4 | JTQ2_FLAG_V12_CD | JTQ2_FLAG_V10_XRHT | JTQ2_FLAG_V10_5B32;
    } else if (strcasecmp(preset_name, "JTQ8") == 0 || strcasecmp(preset_name, "JTQ13-6BF") == 0 ||
               strcasecmp(preset_name, "j13-6bf") == 0) {
        use_v11 = 1; v12_cd = 1; use_v13 = 1; use_v13_lm = 0;
        v11_flags = JTQ2_FLAG_V11_R16C4 | JTQ2_FLAG_V12_CD | JTQ2_FLAG_V10_XRHT | JTQ2_FLAG_V10_6BF;
    } else if (strcasecmp(preset_name, "JTQ12-2D16") == 0 || strcasecmp(preset_name, "j12-2d16") == 0) {
        use_v11 = 1; v12_cd = 1; use_v13 = 0; use_v13_lm = 0;
        v11_flags = JTQ2_FLAG_V11_R16C4 | JTQ2_FLAG_V12_CD | JTQ2_FLAG_V10_XRHT | JTQ2_FLAG_V10_2D16;
    } else if (strcasecmp(preset_name, "JTQ12-2Q") == 0 || strcasecmp(preset_name, "j12-2q") == 0) {
        use_v11 = 1; v12_cd = 1; use_v13 = 0; use_v13_lm = 0;
        v11_flags = JTQ2_FLAG_V11_R16C4 | JTQ2_FLAG_V12_CD | JTQ2_FLAG_V10_XRHT | JTQ2_FLAG_V10_2Q;
    } else if (strcasecmp(preset_name, "JTQ12") == 0 || strcasecmp(preset_name, "JTQ12-2D32") == 0 ||
               strcasecmp(preset_name, "j12-2d32") == 0) {
        use_v11 = 1; v12_cd = 1; use_v13 = 0; use_v13_lm = 0;
        v11_flags = JTQ2_FLAG_V11_R16C4 | JTQ2_FLAG_V12_CD | JTQ2_FLAG_V10_XRHT | JTQ2_FLAG_V10_2D32;
    } else if (strcasecmp(preset_name, "JTQ12-3B64") == 0 || strcasecmp(preset_name, "JTQ3-3B64") == 0 ||
               strcasecmp(preset_name, "j12-3b64") == 0) {
        use_v11 = 1; v12_cd = 1; use_v13 = 0; use_v13_lm = 0;
        v11_flags = JTQ2_FLAG_V11_R16C4 | JTQ2_FLAG_V12_CD | JTQ2_FLAG_V12_3B64 | JTQ2_FLAG_V10_XRHT;
    } else if (strcasecmp(preset_name, "JTQ12-4B64") == 0 || strcasecmp(preset_name, "j12-4b64") == 0) {
        use_v11 = 1; v12_cd = 1; use_v13 = 0; use_v13_lm = 0;
        v11_flags = JTQ2_FLAG_V11_R16C4 | JTQ2_FLAG_V12_CD | JTQ2_FLAG_V10_XRHT | JTQ2_FLAG_V10_4B64;
    } else if (strcasecmp(preset_name, "JTQ12-5B32") == 0 || strcasecmp(preset_name, "j12-5b32") == 0) {
        use_v11 = 1; v12_cd = 1; use_v13 = 0; use_v13_lm = 0;
        v11_flags = JTQ2_FLAG_V11_R16C4 | JTQ2_FLAG_V12_CD | JTQ2_FLAG_V10_XRHT | JTQ2_FLAG_V10_5B32;
    } else if (strcasecmp(preset_name, "JTQ12-6BF") == 0 || strcasecmp(preset_name, "j12-6bf") == 0) {
        use_v11 = 1; v12_cd = 1; use_v13 = 0; use_v13_lm = 0;
        v11_flags = JTQ2_FLAG_V11_R16C4 | JTQ2_FLAG_V12_CD | JTQ2_FLAG_V10_XRHT | JTQ2_FLAG_V10_6BF;
    } else if (strcasecmp(preset_name, "JTQ11-2D16") == 0 || strcasecmp(preset_name, "j11-2d16") == 0) {
        use_v11 = 1; v12_cd = 0; v11_flags = JTQ2_FLAG_V11_R16C4 | JTQ2_FLAG_V10_XRHT | JTQ2_FLAG_V10_2D16;
    } else if (strcasecmp(preset_name, "JTQ11-2Q") == 0 || strcasecmp(preset_name, "j11-2q") == 0) {
        use_v11 = 1; v12_cd = 0; v11_flags = JTQ2_FLAG_V11_R16C4 | JTQ2_FLAG_V10_XRHT | JTQ2_FLAG_V10_2Q;
    } else if (strcasecmp(preset_name, "JTQ11") == 0 || strcasecmp(preset_name, "JTQ11-2D32") == 0 ||
               strcasecmp(preset_name, "j11-2d32") == 0) {
        use_v11 = 1; v12_cd = 0; v11_flags = JTQ2_FLAG_V11_R16C4 | JTQ2_FLAG_V10_XRHT | JTQ2_FLAG_V10_2D32;
    } else if (strcasecmp(preset_name, "JTQ11-4B64") == 0 || strcasecmp(preset_name, "j11-4b64") == 0) {
        use_v11 = 1; v12_cd = 0; v11_flags = JTQ2_FLAG_V11_R16C4 | JTQ2_FLAG_V10_XRHT | JTQ2_FLAG_V10_4B64;
    } else if (strcasecmp(preset_name, "JTQ11-5B32") == 0 || strcasecmp(preset_name, "j11-5b32") == 0) {
        use_v11 = 1; v12_cd = 0; v11_flags = JTQ2_FLAG_V11_R16C4 | JTQ2_FLAG_V10_XRHT | JTQ2_FLAG_V10_5B32;
    } else if (strcasecmp(preset_name, "JTQ11-6BF") == 0 || strcasecmp(preset_name, "j11-6bf") == 0) {
        use_v11 = 1; v12_cd = 0; v11_flags = JTQ2_FLAG_V11_R16C4 | JTQ2_FLAG_V10_XRHT | JTQ2_FLAG_V10_6BF;
    } else if (strcasecmp(preset_name, "JTQ10-2D16") == 0 || strcasecmp(preset_name, "j10-2d16") == 0) {
        use_v10 = 1; v10_flags = JTQ2_FLAG_V10_XRHT | JTQ2_FLAG_V10_2D16;
    } else if (strcasecmp(preset_name, "JTQ10-2Q") == 0 || strcasecmp(preset_name, "j10-2q") == 0) {
        use_v10 = 1; v10_flags = JTQ2_FLAG_V10_XRHT | JTQ2_FLAG_V10_2Q;
    } else if (strcasecmp(preset_name, "JTQ10") == 0 || strcasecmp(preset_name, "JTQ10-2D32") == 0 ||
               strcasecmp(preset_name, "j10-2d32") == 0) {
        use_v10 = 1; v10_flags = JTQ2_FLAG_V10_XRHT | JTQ2_FLAG_V10_2D32;
    } else if (strcasecmp(preset_name, "JTQ10-4B64") == 0 || strcasecmp(preset_name, "j10-4b64") == 0) {
        use_v10 = 1; v10_flags = JTQ2_FLAG_V10_XRHT | JTQ2_FLAG_V10_4B64;
    } else if (strcasecmp(preset_name, "JTQ10-5B32") == 0 || strcasecmp(preset_name, "j10-5b32") == 0) {
        use_v10 = 1; v10_flags = JTQ2_FLAG_V10_XRHT | JTQ2_FLAG_V10_5B32;
    } else if (strcasecmp(preset_name, "JTQ10-6BF") == 0 || strcasecmp(preset_name, "j10-6bf") == 0) {
        use_v10 = 1; v10_flags = JTQ2_FLAG_V10_XRHT | JTQ2_FLAG_V10_6BF;
    } else if (strcasecmp(preset_name, "JTQ9-2D16") == 0 || strcasecmp(preset_name, "j9-2d16") == 0) {
        use_v9 = 1; v9_flags = JTQ2_FLAG_V9_CRHT | JTQ2_FLAG_V9_2D16;
    } else if (strcasecmp(preset_name, "JTQ9") == 0 || strcasecmp(preset_name, "JTQ9-2D32") == 0 ||
               strcasecmp(preset_name, "j9-2d32") == 0) {
        use_v9 = 1; v9_flags = JTQ2_FLAG_V9_CRHT | JTQ2_FLAG_V9_2D32;
    } else if (strcasecmp(preset_name, "JTQ9-4B64") == 0 || strcasecmp(preset_name, "j9-4b64") == 0) {
        use_v9 = 1; v9_flags = JTQ2_FLAG_V9_CRHT | JTQ2_FLAG_V9_4B64;
    } else if (strcasecmp(preset_name, "JTQ9-5B32") == 0 || strcasecmp(preset_name, "j9-5b32") == 0) {
        use_v9 = 1; v9_flags = JTQ2_FLAG_V9_CRHT | JTQ2_FLAG_V9_5B32;
    } else if (strcasecmp(preset_name, "JTQ9-6BF") == 0 || strcasecmp(preset_name, "j9-6bf") == 0) {
        use_v9 = 1; v9_flags = JTQ2_FLAG_V9_CRHT | JTQ2_FLAG_V9_6BF;
    } else if (strcasecmp(preset_name, "JTQ2K") == 0 || strcasecmp(preset_name, "j2k") == 0 ||
               strcasecmp(preset_name, "JTQ2-v6") == 0 || strcasecmp(preset_name, "jtq2v6") == 0) {
        use_jtq2k = 1;
    } else if (strcmp(preset_name, "j2") == 0 ||
        strcmp(preset_name, "j2vq") == 0 || strcmp(preset_name, "vq2d32") == 0) {
        use_vq2d = 1; vq_sub16 = 0; vq_esc = 0.0;
    } else if (strcasecmp(preset_name, "JTQ2+") == 0 || strcmp(preset_name, "j2+") == 0 ||
               strcmp(preset_name, "j2vq+") == 0) {
        use_vq2d = 1; vq_sub16 = 1; vq_esc = 0.002;
    } else if (strcmp(preset_name, "j2vq16") == 0 || strcmp(preset_name, "j2h") == 0) {
        use_vq2d = 1; vq_sub16 = 1; vq_esc = 0.0;
    } else if (strcasecmp(preset_name, "JTQ4K") == 0 || strcasecmp(preset_name, "j4k") == 0 ||
               strcasecmp(preset_name, "JTQ4-v6") == 0 || strcasecmp(preset_name, "jtq4v6") == 0) {
        use_jtq4k = 1;
    } else if (strcasecmp(preset_name, "JTQ8K") == 0 || strcasecmp(preset_name, "j8k") == 0 ||
               strcasecmp(preset_name, "JTQ8-v6") == 0 || strcasecmp(preset_name, "jtq8v6") == 0) {
        use_jtq8k = 1;
    } else if (strcasecmp(preset_name, "vq4") == 0) {
        use_fast_blk = 1; fast_is_iq8 = 0;
    } else if (strcasecmp(preset_name, "iq8") == 0) {
        use_fast_blk = 1; fast_is_iq8 = 1;
    } else if (strcasecmp(preset_name, "JTQ4-tans") == 0) {
        jtq_pname = "j4";
    } else if (strcasecmp(preset_name, "JTQ8-tans") == 0) {
        jtq_pname = "j6";
    } else if (strcasecmp(preset_name, "JTQ16") == 0 || strcasecmp(preset_name, "f16") == 0) {
        use_jtq16 = 1;
    } else if (strcmp(preset_name, "j2-tans") == 0) {
        jtq_pname = "j2";
    } else if (strcmp(preset_name, "j0.7") == 0 || strcmp(preset_name, "j0.9") == 0 ||
               strcmp(preset_name, "j1.0") == 0 || strcmp(preset_name, "j1.2") == 0 ||
               strcmp(preset_name, "j1.5") == 0 || strcmp(preset_name, "j1.7") == 0 ||
               strcmp(preset_name, "j2.5") == 0 || strcmp(preset_name, "j2.7") == 0 ||
               strcmp(preset_name, "j3") == 0 ||
               strcmp(preset_name, "j3.5") == 0 || strcmp(preset_name, "j4") == 0 ||
               strcmp(preset_name, "j5") == 0 || strcmp(preset_name, "j6") == 0 ||
               strcmp(preset_name, "j8") == 0 || strcmp(preset_name, "j16") == 0) {
        /* Explicit tANS quality presets; jtq_get_preset handles these names. */
    } else {
        fprintf(stderr, "unsupported preset: %s\n", preset_name);
        return 1;
    }
    if (esc_override >= 0.0) vq_esc = esc_override;
    JTQ2Preset preset = jtq_get_preset(jtq_pname);
    JTQ2Preset shared_preset = jtq_get_preset("j6"); /* JTQ8 floor for always-active shared experts */
    JTQ2Preset edge_preset = jtq_get_preset("j5");   /* --edge-boost upgrade for first/last 2 layers */
    jtq_init_tables();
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

    int max_layer = -1;
    for (uint64_t i = 0; i < n_tensors; i++) {
        int li = jtq_parse_layer_idx(tis[i].name);
        if (li > max_layer) max_layer = li;
    }

    /* Process in bounded batches (V9, VQ2D, JTQ2K, VQ4, IQ8 & JTQ16 stream row bands in <16 MB peak RAM!) */
    uint64_t total_conv = 0u;
    for (uint64_t i = 0; i < n_tensors; i++) {
        if (tis[i].convert) total_conv++;
    }
    if (total_conv == 0u) total_conv = n_tensors ? n_tensors : 1u;
    char prog_label[48];
    snprintf(prog_label, sizeof(prog_label), "build %s", preset_name);
    double prog_ts = 0.0;

    uint64_t cur_off = 0u, tot_orig = 0u, tot_new = 0u, converted = 0u;
    uint64_t prot_routers = 0u, prot_shared = 0u, prot_norms = 0u, edge_upgraded = 0u;
    if (use_v11 || use_v10 || use_v9 || use_vq2d || use_jtq2k || use_jtq4k || use_jtq8k || use_fast_blk || use_jtq16 || use_jtq3 || use_auto) {
        for (uint64_t i = 0; i < n_tensors; i++) {
            TensorInfo *ti = &tis[i];
            int role = jtq_tensor_role(ti);
            uint64_t aligned = align_up(cur_off, align);
            for (uint64_t p = cur_off; p < aligned; p++) fputc(0, fout);
            cur_off = aligned;
            ti->new_off = cur_off;
            tot_orig += ti->orig_bytes;
            if (role == JTQ_ROLE_ROUTER) {
                /* NEVER quantize MoE/JoE routers below JTQ16 (FP16/F32)!
                 * If upstream router was quantized (e.g. Q2_K/Q4_K/Q8_0), promote it to F16. */
                prot_routers++;
                if (ti->type != GGML_TYPE_F32 && ti->type != GGML_TYPE_F16 && dequant_supported(ti->type)) {
                    if (stream_encode_f16(fin, fout, data_start, ti, calc_sqnr) != 0) {
                        fprintf(stderr, "router f16 promote error on %s\n", ti->name);
                        return 1;
                    }
                    if (!quiet) {
                        printf("  [JTQ16 RTR ] %-36s %4llux%-5llu | %8llu -> %8llu B (protected router)\n",
                               ti->name, (unsigned long long)ti->dims[1], (unsigned long long)ti->dims[0],
                               (unsigned long long)ti->orig_bytes, (unsigned long long)ti->new_bytes);
                    }
                } else {
                    if (fseek(fin, (long)(data_start + ti->orig_off), SEEK_SET) != 0) { perror("fseek copy"); return 1; }
                    copy_bytes(fin, fout, ti->orig_bytes);
                }
            } else if (role == JTQ_ROLE_NORM_BIAS) {
                prot_norms++;
                if (fseek(fin, (long)(data_start + ti->orig_off), SEEK_SET) != 0) { perror("fseek copy"); return 1; }
                copy_bytes(fin, fout, ti->orig_bytes);
            } else if (ti->convert && use_jtq16) {
                if (stream_encode_f16(fin, fout, data_start, ti, calc_sqnr) != 0) {
                    fprintf(stderr, "jtq16 encode error on %s\n", ti->name);
                    return 1;
                }
                uint32_t cols = (uint32_t)ti->dims[0], rows = (uint32_t)ti->dims[1];
                converted++;
                if (quiet) {
                    jy_prog_draw(prog_label, converted < total_conv ? converted : total_conv - 1u, total_conv, NULL, &prog_ts);
                } else {
                    printf("  [JTQ16 F16 ] %-36s %4ux%-5u | %8llu -> %8llu B (16.000 bpw) | SQNR=%5.2f dB\n",
                           ti->name, rows, cols,
                           (unsigned long long)ti->orig_bytes, (unsigned long long)ti->encoded_len, ti->sqnr);
                }
            } else if (ti->convert && role == JTQ_ROLE_SHARED_EXPERT) {
                /* Upgrade always-active heavy-tailed shared experts to 6BF (v12/v11/v10/v9) or JTQ8K (v6) floor! */
                prot_shared++;
                if (use_v11) {
                    uint32_t sh_flags = JTQ2_FLAG_V11_R16C4 | JTQ2_FLAG_V10_XRHT | JTQ2_FLAG_V10_6BF | (v12_cd ? JTQ2_FLAG_V12_CD : 0u);
                    if (stream_encode_v11(fin, fout, data_start, ti, sh_flags, v12_cd, use_v13, 0, calc_sqnr, n_threads) != 0) {
                        fprintf(stderr, "shared expert v11/12/13-6bf encode error on %s\n", ti->name); return 1;
                    }
                    uint32_t cols = (uint32_t)ti->dims[0], rows = (uint32_t)ti->dims[1];
                    converted++;
                    if (quiet) {
                        jy_prog_draw(prog_label, converted < total_conv ? converted : total_conv - 1u, total_conv, NULL, &prog_ts);
                    } else {
                        printf("  [JTQ%d %s] %-36s %4ux%-5u | %8llu -> %8llu B (%.3f bpw) | SQNR=%5.2f dB [shared]\n",
                               use_v13 ? 13 : (v12_cd ? 12 : 11), v11_tag_name(sh_flags, 0), ti->name, rows, cols,
                               (unsigned long long)ti->orig_bytes, (unsigned long long)ti->encoded_len,
                               (double)ti->encoded_len * 8.0 / ((double)rows * cols), ti->sqnr);
                    }
                } else if (use_v10) {
                    uint32_t sh_flags = JTQ2_FLAG_V10_XRHT | JTQ2_FLAG_V10_6BF;
                    if (stream_encode_v10(fin, fout, data_start, ti, sh_flags, calc_sqnr, n_threads) != 0) {
                        fprintf(stderr, "shared expert v10-6bf encode error on %s\n", ti->name); return 1;
                    }
                    uint32_t cols = (uint32_t)ti->dims[0], rows = (uint32_t)ti->dims[1];
                    converted++;
                    if (quiet) {
                        jy_prog_draw(prog_label, converted < total_conv ? converted : total_conv - 1u, total_conv, NULL, &prog_ts);
                    } else {
                        printf("  [JTQ10 %s] %-35s %4ux%-5u | %8llu -> %8llu B (%.3f bpw) | SQNR=%5.2f dB [shared]\n",
                               v10_tag_name(sh_flags), ti->name, rows, cols,
                               (unsigned long long)ti->orig_bytes, (unsigned long long)ti->encoded_len,
                               (double)ti->encoded_len * 8.0 / ((double)rows * cols), ti->sqnr);
                    }
                } else if (use_v9) {
                    uint32_t sh_flags = JTQ2_FLAG_V9_CRHT | JTQ2_FLAG_V9_6BF;
                    if (stream_encode_v9(fin, fout, data_start, ti, sh_flags, calc_sqnr, n_threads) != 0) {
                        fprintf(stderr, "shared expert v9-6bf encode error on %s\n", ti->name); return 1;
                    }
                    uint32_t cols = (uint32_t)ti->dims[0], rows = (uint32_t)ti->dims[1];
                    converted++;
                    if (quiet) {
                        jy_prog_draw(prog_label, converted < total_conv ? converted : total_conv - 1u, total_conv, NULL, &prog_ts);
                    } else {
                        printf("  [JTQ9 %s] %-36s %4ux%-5u | %8llu -> %8llu B (%.3f bpw) | SQNR=%5.2f dB [shared]\n",
                               v9_tag_name(sh_flags), ti->name, rows, cols,
                               (unsigned long long)ti->orig_bytes, (unsigned long long)ti->encoded_len,
                               (double)ti->encoded_len * 8.0 / ((double)rows * cols), ti->sqnr);
                    }
                } else if (use_jtq2k || use_jtq4k || use_jtq8k || use_jtq3 || use_auto) {
                    int uw = 0;
                    if (stream_encode_jtq48k(fin, fout, data_start, ti, 1, calc_sqnr, n_threads, &uw) != 0) {
                        fprintf(stderr, "shared expert jtq8k encode error on %s\n", ti->name); return 1;
                    }
                    uint32_t cols = (uint32_t)ti->dims[0], rows = (uint32_t)ti->dims[1];
                    converted++;
                    if (quiet) {
                        jy_prog_draw(prog_label, converted < total_conv ? converted : total_conv - 1u, total_conv, NULL, &prog_ts);
                    } else {
                        printf("  [JTQ8K %s] %-36s %4ux%-5u | %8llu -> %8llu B (%.3f bpw) | SQNR=%5.2f dB [shared]\n",
                               uw ? "W32" : "RAW", ti->name, rows, cols,
                               (unsigned long long)ti->orig_bytes, (unsigned long long)ti->encoded_len,
                               (double)ti->encoded_len * 8.0 / ((double)rows * cols), ti->sqnr);
                    }
                } else {
                    if (stream_encode_fast_block(fin, fout, data_start, ti, 1, calc_sqnr) != 0) {
                        fprintf(stderr, "shared expert jtq8 encode error on %s\n", ti->name); return 1;
                    }
                    uint32_t cols = (uint32_t)ti->dims[0], rows = (uint32_t)ti->dims[1];
                    converted++;
                    if (quiet) {
                        jy_prog_draw(prog_label, converted < total_conv ? converted : total_conv - 1u, total_conv, NULL, &prog_ts);
                    } else {
                        printf("  [JTQ8  IQ8 ] %-36s %4ux%-5u | %8llu -> %8llu B (%.3f bpw) | SQNR=%5.2f dB [shared]\n",
                               ti->name, rows, cols,
                               (unsigned long long)ti->orig_bytes, (unsigned long long)ti->encoded_len,
                               (double)ti->encoded_len * 8.0 / ((double)rows * cols), ti->sqnr);
                    }
                }
            } else if (ti->convert && use_v11) {
                uint32_t t_flags = v11_flags;
                int t_lm = use_v13_lm;
                int boosted = 0;
                if (edge_boost && (v11_flags & (JTQ2_FLAG_V10_2Q | JTQ2_FLAG_V10_2D16 | JTQ2_FLAG_V10_2D32 | JTQ2_FLAG_V12_3B64)) &&
                    jtq_is_edge_layer(ti->name, max_layer)) {
                    t_flags = JTQ2_FLAG_V11_R16C4 | JTQ2_FLAG_V10_XRHT | JTQ2_FLAG_V10_4B64 | (v12_cd ? JTQ2_FLAG_V12_CD : 0u);
                    t_lm = use_v13 ? 1 : 0;
                    boosted = 1;
                    edge_upgraded++;
                }
                if (stream_encode_v11(fin, fout, data_start, ti, t_flags, v12_cd, use_v13, t_lm, calc_sqnr, n_threads) != 0) {
                    fprintf(stderr, "v11/12/13 stream encode error on %s\n", ti->name);
                    return 1;
                }
                uint32_t cols = (uint32_t)ti->dims[0], rows = (uint32_t)ti->dims[1];
                converted++;
                if (quiet) {
                    jy_prog_draw(prog_label, converted < total_conv ? converted : total_conv - 1u, total_conv, NULL, &prog_ts);
                } else {
                    int eff_lm_tag = (use_v13 && t_lm && (t_flags & (JTQ2_FLAG_V12_3B64 | JTQ2_FLAG_V10_4B64))) ? 1 : 0;
                    printf("  [JTQ%d %s] %-36s %4ux%-5u | %8llu -> %8llu B (%.3f bpw) | SQNR=%5.2f dB%s\n",
                           use_v13 ? 13 : (v12_cd ? 12 : 11), v11_tag_name(t_flags, eff_lm_tag), ti->name, rows, cols,
                           (unsigned long long)ti->orig_bytes, (unsigned long long)ti->encoded_len,
                           (double)ti->encoded_len * 8.0 / ((double)rows * cols), ti->sqnr,
                           boosted ? " [edge-boost]" : "");
                }
            } else if (ti->convert && use_v10) {
                uint32_t t_flags = v10_flags;
                int boosted = 0;
                if (edge_boost && (v10_flags & (JTQ2_FLAG_V10_2Q | JTQ2_FLAG_V10_2D16 | JTQ2_FLAG_V10_2D32)) &&
                    jtq_is_edge_layer(ti->name, max_layer)) {
                    t_flags = JTQ2_FLAG_V10_XRHT | JTQ2_FLAG_V10_4B64;
                    boosted = 1;
                    edge_upgraded++;
                }
                if (stream_encode_v10(fin, fout, data_start, ti, t_flags, calc_sqnr, n_threads) != 0) {
                    fprintf(stderr, "v10 stream encode error on %s\n", ti->name);
                    return 1;
                }
                uint32_t cols = (uint32_t)ti->dims[0], rows = (uint32_t)ti->dims[1];
                converted++;
                if (quiet) {
                    jy_prog_draw(prog_label, converted < total_conv ? converted : total_conv - 1u, total_conv, NULL, &prog_ts);
                } else {
                    printf("  [JTQ10 %s] %-35s %4ux%-5u | %8llu -> %8llu B (%.3f bpw) | SQNR=%5.2f dB%s\n",
                           v10_tag_name(t_flags), ti->name, rows, cols,
                           (unsigned long long)ti->orig_bytes, (unsigned long long)ti->encoded_len,
                           (double)ti->encoded_len * 8.0 / ((double)rows * cols), ti->sqnr,
                           boosted ? " [edge-boost]" : "");
                }
            } else if (ti->convert && use_v9) {
                uint32_t t_flags = v9_flags;
                int boosted = 0;
                if (edge_boost && (v9_flags & (JTQ2_FLAG_V9_2D16 | JTQ2_FLAG_V9_2D32)) &&
                    jtq_is_edge_layer(ti->name, max_layer)) {
                    t_flags = JTQ2_FLAG_V9_CRHT | JTQ2_FLAG_V9_4B64;
                    boosted = 1;
                    edge_upgraded++;
                }
                if (stream_encode_v9(fin, fout, data_start, ti, t_flags, calc_sqnr, n_threads) != 0) {
                    fprintf(stderr, "v9 stream encode error on %s\n", ti->name);
                    return 1;
                }
                uint32_t cols = (uint32_t)ti->dims[0], rows = (uint32_t)ti->dims[1];
                converted++;
                if (quiet) {
                    jy_prog_draw(prog_label, converted < total_conv ? converted : total_conv - 1u, total_conv, NULL, &prog_ts);
                } else {
                    printf("  [JTQ9 %s] %-36s %4ux%-5u | %8llu -> %8llu B (%.3f bpw) | SQNR=%5.2f dB%s\n",
                           v9_tag_name(t_flags), ti->name, rows, cols,
                           (unsigned long long)ti->orig_bytes, (unsigned long long)ti->encoded_len,
                           (double)ti->encoded_len * 8.0 / ((double)rows * cols), ti->sqnr,
                           boosted ? " [edge-boost]" : "");
                }
            } else if (ti->convert && (use_jtq3 || use_auto)) {
                uint32_t cols = (uint32_t)ti->dims[0], rows = (uint32_t)ti->dims[1];
                const float *dp = (dimp && dimp_cols == cols) ? dimp : NULL;
                int uw = 0;
                int is_edge = edge_boost && jtq_is_edge_layer(ti->name, max_layer);
                int is_attn = jtq_is_attn_tensor(ti->name);
                if (is_edge) {
                    edge_upgraded++;
                    if (stream_encode_jtq48k(fin, fout, data_start, ti, 0, calc_sqnr, n_threads, &uw) != 0) {
                        fprintf(stderr, "jtq4k edge-boost encode error on %s\n", ti->name); return 1;
                    }
                    converted++;
                    if (!quiet) printf("  [JTQ4K %s] %-36s %4ux%-5u | %8llu -> %8llu B (%.3f bpw) | SQNR=%5.2f dB [edge-boost]\n",
                                       uw ? "W32" : "RAW", ti->name, rows, cols,
                                       (unsigned long long)ti->orig_bytes, (unsigned long long)ti->encoded_len,
                                       (double)ti->encoded_len * 8.0 / ((double)rows * cols), ti->sqnr);
                } else if ((use_auto && is_attn) || cols > JTQ3_MAX_COLS) {
                    if (stream_encode_jtq2k(fin, fout, data_start, ti, calc_sqnr, n_threads, &uw) != 0) {
                        fprintf(stderr, "jtq2k encode error on %s\n", ti->name); return 1;
                    }
                    converted++;
                    if (!quiet) printf("  [JTQ2K %s] %-36s %4ux%-5u | %8llu -> %8llu B (%.3f bpw) | SQNR=%5.2f dB [%s]\n",
                                       uw ? "W32" : "RAW", ti->name, rows, cols,
                                       (unsigned long long)ti->orig_bytes, (unsigned long long)ti->encoded_len,
                                       (double)ti->encoded_len * 8.0 / ((double)rows * cols), ti->sqnr,
                                       use_auto ? "auto-attn" : "cols>65535");
                } else {
                    if (stream_encode_jtq3_zidx(fin, fout, data_start, ti, jtq3_delta, jtq3_dz, jtq3_esc, calc_sqnr, dp) != 0) {
                        fprintf(stderr, "jtq3 zidx encode error on %s\n", ti->name); return 1;
                    }
                    converted++;
                    if (!quiet) printf("  [JTQ3  Z3 ] %-36s %4ux%-5u | %8llu -> %8llu B (%.3f bpw) | SQNR=%5.2f dB%s\n",
                                       ti->name, rows, cols,
                                       (unsigned long long)ti->orig_bytes, (unsigned long long)ti->encoded_len,
                                       (double)ti->encoded_len * 8.0 / ((double)rows * cols), ti->sqnr,
                                       use_auto ? " [auto-ffn]" : "");
                }
                if (quiet) {
                    jy_prog_draw(prog_label, converted < total_conv ? converted : total_conv - 1u, total_conv, NULL, &prog_ts);
                }
            } else if (ti->convert && (use_jtq4k || use_jtq8k)) {
                int is_8k_t = use_jtq8k;
                int boosted = 0;
                if (edge_boost && !is_8k_t && jtq_is_edge_layer(ti->name, max_layer)) {
                    is_8k_t = 1;
                    boosted = 1;
                    edge_upgraded++;
                }
                int uw = 0;
                if (stream_encode_jtq48k(fin, fout, data_start, ti, is_8k_t, calc_sqnr, n_threads, &uw) != 0) {
                    fprintf(stderr, "jtq4k/8k stream encode error on %s\n", ti->name);
                    return 1;
                }
                uint32_t cols = (uint32_t)ti->dims[0], rows = (uint32_t)ti->dims[1];
                converted++;
                if (quiet) {
                    jy_prog_draw(prog_label, converted < total_conv ? converted : total_conv - 1u, total_conv, NULL, &prog_ts);
                } else {
                    printf("  [%s %s] %-36s %4ux%-5u | %8llu -> %8llu B (%.3f bpw) | SQNR=%5.2f dB%s\n",
                           is_8k_t ? "JTQ8K" : "JTQ4K", uw ? "W32" : "RAW",
                           ti->name, rows, cols,
                           (unsigned long long)ti->orig_bytes, (unsigned long long)ti->encoded_len,
                           (double)ti->encoded_len * 8.0 / ((double)rows * cols), ti->sqnr,
                           boosted ? " [edge-boost]" : "");
                }
            } else if (ti->convert && use_fast_blk) {
                int is_iq8_t = fast_is_iq8;
                int boosted = 0;
                if (edge_boost && !is_iq8_t && jtq_is_edge_layer(ti->name, max_layer)) {
                    is_iq8_t = 1;
                    boosted = 1;
                    edge_upgraded++;
                }
                if (stream_encode_fast_block(fin, fout, data_start, ti, is_iq8_t, calc_sqnr) != 0) {
                    fprintf(stderr, "fast block encode error on %s\n", ti->name);
                    return 1;
                }
                uint32_t cols = (uint32_t)ti->dims[0], rows = (uint32_t)ti->dims[1];
                converted++;
                if (quiet) {
                    jy_prog_draw(prog_label, converted < total_conv ? converted : total_conv - 1u, total_conv, NULL, &prog_ts);
                } else {
                    printf("  [%s %-4s] %-36s %4ux%-5u | %8llu -> %8llu B (%.3f bpw) | SQNR=%5.2f dB%s\n",
                           is_iq8_t ? "JTQ8" : "JTQ4", is_iq8_t ? "IQ8" : "VQ4",
                           ti->name, rows, cols,
                           (unsigned long long)ti->orig_bytes, (unsigned long long)ti->encoded_len,
                           (double)ti->encoded_len * 8.0 / ((double)rows * cols), ti->sqnr,
                           boosted ? " [edge-boost]" : "");
                }
            } else if (ti->convert && use_jtq2k) {
                int uw = 0;
                int boosted = 0;
                if (edge_boost && jtq_is_edge_layer(ti->name, max_layer)) {
                    boosted = 1;
                    edge_upgraded++;
                    if (stream_encode_jtq48k(fin, fout, data_start, ti, 0, calc_sqnr, n_threads, &uw) != 0) {
                        fprintf(stderr, "jtq4k edge-boost encode error on %s\n", ti->name);
                        return 1;
                    }
                } else {
                    if (stream_encode_jtq2k(fin, fout, data_start, ti, calc_sqnr, n_threads, &uw) != 0) {
                        fprintf(stderr, "jtq2k stream encode error on %s\n", ti->name);
                        return 1;
                    }
                }
                uint32_t cols = (uint32_t)ti->dims[0], rows = (uint32_t)ti->dims[1];
                converted++;
                if (quiet) {
                    jy_prog_draw(prog_label, converted < total_conv ? converted : total_conv - 1u, total_conv, NULL, &prog_ts);
                } else {
                    printf("  [%s %s] %-36s %4ux%-5u | %8llu -> %8llu B (%.3f bpw) | SQNR=%5.2f dB%s\n",
                           boosted ? "JTQ4K" : "JTQ2K", uw ? "W32" : "RAW", ti->name, rows, cols,
                           (unsigned long long)ti->orig_bytes, (unsigned long long)ti->encoded_len,
                           (double)ti->encoded_len * 8.0 / ((double)rows * cols), ti->sqnr,
                           boosted ? " [edge-boost]" : "");
                }
            } else if (ti->convert) {
                uint32_t cols = (uint32_t)ti->dims[0], rows = (uint32_t)ti->dims[1];
                const float *dp = (dimp && dimp_cols == cols) ? dimp : NULL;
                int sub16_t = vq_sub16;
                double esc_t = vq_esc;
                int boosted = 0;
                if (edge_boost && jtq_is_edge_layer(ti->name, max_layer) && (!sub16_t || esc_t <= 0.0)) {
                    sub16_t = 1;
                    esc_t = (esc_override >= 0.0) ? esc_override : 0.002;
                    boosted = 1;
                    edge_upgraded++;
                }
                if (stream_encode_vq2d(fin, fout, data_start, ti, sub16_t, esc_t, use_gptq, calc_sqnr, n_threads, dp) != 0) {
                    fprintf(stderr, "vq2d stream encode error on %s\n", ti->name);
                    return 1;
                }
                converted++;
                if (quiet) {
                    jy_prog_draw(prog_label, converted < total_conv ? converted : total_conv - 1u, total_conv, NULL, &prog_ts);
                } else {
                    printf("  [VQ2D %-6s] %-36s %4ux%-5u | %8llu -> %8llu B (%.3f bpw) | SQNR=%5.2f dB%s\n",
                           boosted ? "JTQ2+" : preset_name, ti->name, rows, cols,
                           (unsigned long long)ti->orig_bytes, (unsigned long long)ti->encoded_len,
                           (double)ti->encoded_len * 8.0 / ((double)rows * cols), ti->sqnr,
                           boosted ? " [edge-boost]" : "");
                }
            } else {
                if (fseek(fin, (long)(data_start + ti->orig_off), SEEK_SET) != 0) { perror("fseek copy"); return 1; }
                copy_bytes(fin, fout, ti->orig_bytes);
            }
            cur_off += ti->new_bytes;
            tot_new += ti->new_bytes;
        }
    } else for (uint64_t base = 0; base < n_tensors; base += (uint64_t)n_threads) {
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
                int role = jtq_tensor_role(&tis[base + j]);
                wb[j].tis = tis; wb[j].start_idx = base + j; wb[j].count = 1;
                wb[j].preset = (role == JTQ_ROLE_SHARED_EXPERT && preset.delta > shared_preset.delta)
                               ? &shared_preset : &preset;
                wb[j].edge_preset = &edge_preset;
                wb[j].edge_boost = edge_boost;
                wb[j].max_layer = max_layer;
                wb[j].use_gptq = use_gptq;
                if (role == JTQ_ROLE_SHARED_EXPERT && preset.delta > shared_preset.delta) prot_shared++;
                if (edge_boost && jtq_is_edge_layer(tis[base + j].name, max_layer) && edge_preset.delta < wb[j].preset->delta) {
                    edge_upgraded++;
                }
                wb[j].dimp = dimp; wb[j].dimp_cols = dimp_cols; wb[j].err = 0;
                pthread_create(&th[j], NULL, worker_encode, &wb[j]);
            }
            for (uint64_t j = 0; j < batch_n; j++) {
                pthread_join(th[j], NULL);
                if (wb[j].err) { fprintf(stderr, "encode error on %s\n", tis[base + j].name); return 1; }
            }
        } else {
            int role = jtq_tensor_role(&tis[base]);
            const JTQ2Preset *up = (role == JTQ_ROLE_SHARED_EXPERT && preset.delta > shared_preset.delta)
                                   ? &shared_preset : &preset;
            if (role == JTQ_ROLE_SHARED_EXPERT && preset.delta > shared_preset.delta) prot_shared++;
            if (edge_boost && jtq_is_edge_layer(tis[base].name, max_layer) && edge_preset.delta < up->delta) {
                edge_upgraded++;
            }
            WorkBatch wb = { tis, base, batch_n, up, &edge_preset, edge_boost, max_layer, use_gptq, dimp, dimp_cols, 0 };
            worker_encode(&wb);
            if (wb.err) { fprintf(stderr, "encode error in batch starting %llu\n", (unsigned long long)base); return 1; }
        }
        for (uint64_t j = 0; j < batch_n; j++) {
            TensorInfo *ti = &tis[base + j];
            int role = jtq_tensor_role(ti);
            uint64_t aligned = align_up(cur_off, align);
            for (uint64_t p = cur_off; p < aligned; p++) fputc(0, fout);
            cur_off = aligned;
            ti->new_off = cur_off;
            tot_orig += ti->orig_bytes;
            if (role == JTQ_ROLE_ROUTER) {
                prot_routers++;
                if (ti->type != GGML_TYPE_F32 && ti->type != GGML_TYPE_F16 && dequant_supported(ti->type)) {
                    if (stream_encode_f16(fin, fout, data_start, ti, calc_sqnr) != 0) {
                        fprintf(stderr, "router f16 promote error on %s\n", ti->name);
                        return 1;
                    }
                    if (!quiet) {
                        printf("  [JTQ16 RTR ] %-36s %4llux%-5llu | %8llu -> %8llu B (protected router)\n",
                               ti->name, (unsigned long long)ti->dims[1], (unsigned long long)ti->dims[0],
                               (unsigned long long)ti->orig_bytes, (unsigned long long)ti->new_bytes);
                    }
                } else {
                    if (fseek(fin, (long)(data_start + ti->orig_off), SEEK_SET) != 0) { perror("fseek copy"); return 1; }
                    copy_bytes(fin, fout, ti->orig_bytes);
                }
            } else if (role == JTQ_ROLE_NORM_BIAS) {
                prot_norms++;
                if (fseek(fin, (long)(data_start + ti->orig_off), SEEK_SET) != 0) { perror("fseek copy"); return 1; }
                copy_bytes(fin, fout, ti->orig_bytes);
            } else if (ti->convert) {
                if (fwrite(ti->encoded, 1, ti->encoded_len, fout) != ti->encoded_len) { perror("write jtq2"); return 1; }
                uint32_t cols = (uint32_t)ti->dims[0], rows = (uint32_t)ti->dims[1];
                free(ti->encoded); ti->encoded = NULL;
                converted++;
                if (quiet) {
                    jy_prog_draw(prog_label, converted < total_conv ? converted : total_conv - 1u, total_conv, NULL, &prog_ts);
                } else {
                    printf("  [JTQ2 %-6s] %-36s %4ux%-5u | %8llu -> %8llu B (%.3f bpw) | SQNR=%5.2f dB\n",
                           preset_name, ti->name, rows, cols,
                           (unsigned long long)ti->orig_bytes, (unsigned long long)ti->encoded_len,
                           (double)ti->encoded_len * 8.0 / ((double)rows * cols), ti->sqnr);
                }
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
    if (quiet) {
        char done_suf[64];
        snprintf(done_suf, sizeof(done_suf), "(%.1f MiB)", (double)tot_new / (1024.0 * 1024.0));
        jy_prog_draw(prog_label, total_conv, total_conv, done_suf, &prog_ts);
    } else {
        printf("DONE %s -> %s | preset=%s | threads=%d | converted=%llu/%llu | protected routers=%llu shared_jtq8=%llu norms=%llu edge_boost=%llu | payload %.2f -> %.2f MiB (%.1f%% smaller)\n",
               in_path, out_path, preset_name, n_threads,
               (unsigned long long)converted, (unsigned long long)n_tensors,
               (unsigned long long)prot_routers, (unsigned long long)prot_shared, (unsigned long long)prot_norms,
               (unsigned long long)edge_upgraded,
               (double)tot_orig / (1024.0 * 1024.0), (double)tot_new / (1024.0 * 1024.0),
               tot_orig ? (1.0 - (double)tot_new / (double)tot_orig) * 100.0 : 0.0);
    }
    for (uint64_t i = 0; i < n_tensors; i++) free(tis[i].name);
    free(tis); free(dimp);
    return 0;
}
