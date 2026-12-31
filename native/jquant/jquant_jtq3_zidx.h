/*
 * jquant_jtq3_zidx.h — JTQ3-ZIdx v3: Row-Tail Branchless Split-List + Bitmask Codec
 * =================================================================================
 * Engineered for sub-1.5 bpw ultra-low-RAM inference (7B resident in ~0.7-1.2 GB,
 * 32B/36B streamed on 6 GB RAM phones) with:
 *   - ZERO entropy decoder
 *   - ZERO ext/f16 checks inside the 64-weight block hot loop (rare |q|>=2 and
 *     FP16 super-weights are hoisted into a compact row-level tail!)
 *   - ZERO multiplies for +-1 weights (pure integer gather-add / gather-sub!)
 *   - Single-byte multi-block zero skip (2..15 consecutive zero blocks = 128..960
 *     zeros in 1 byte -> 0.0083 bpw on zero runs!)
 *   - 16-byte dual-uint64 bitmask fallback (DENSE_MASK) decoded via ctzll when
 *     a 64-weight block has >= 16 ternary nonzeros (no 2-bit unpack loop!)
 *   - Exact disk serialize/deserialize round-trip & 44+ dB fused int8 parity
 *
 * Per-64-weight block opcode (`u8 op`), pure ternary {-1, 0, +1}:
 *   - 0        : ZERO (1 all-zero block = 64 zeros in 1 B)
 *   - 1..240   : SPLIT-FAST (`np = op >> 4`, `nm = op & 15`, guaranteed np+nm <= 15):
 *                `u8 p_pos[np]` -> `acc += xp[p_pos[k]]`
 *                `u8 m_pos[nm]` -> `acc -= xp[m_pos[k]]`
 *                (1 B header + np+nm bytes <= 16 B, always smaller than DENSE_MASK!)
 *   - 241..254 : SKIP(op - 239) = 2..15 consecutive all-zero blocks in 1 B!
 *   - 255      : DENSE_MASK (`u64 pos_mask`, `u64 neg_mask` = 16 B, ctzll decode!)
 *
 * Row payload (4-byte aligned start):
 *   - JTQ3RowHdr (8 B): { u16 n_ext, u16 n_f16, u32 stream_bytes }
 *   - stream[stream_bytes] (2-byte aligned)
 *   - u16 ext_col[n_ext]   (optional, rare |q|>=2)
 *   - u16 fesc_col[n_f16]  (optional, rare FP16 super-weights)
 *   - u16 fesc_val[n_f16]  (optional)
 *   - i8  ext_q[n_ext]     (optional, padded to 4 B boundary)
 *
 * SPDX-License-Identifier: MIT (Jytron / J-Quant Lab)
 */
#ifndef JQUANT_JTQ3_ZIDX_H
#define JQUANT_JTQ3_ZIDX_H

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef JTQ2_FLAG_ZIDX
#define JTQ2_FLAG_ZIDX  4096u  /* JTQ3-ZIdx v3 row-tail split-list + bitmask sparse */
#endif

#if defined(__x86_64__) && defined(__GNUC__) && !defined(__clang__)
#include "../jy_cpuid.h"
#include <immintrin.h>
#define JTQ3_HAS_X86_MV 1
static inline int jtq3_has_avx512_vnni(void) {
    static int c = -1;
    if (c >= 0) return c;
    unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
    /* Read CPUID + XCR0 directly because GCC 10 (manylinux2014) rejects
     * __builtin_cpu_supports("avx512vnni"). */
    if (!jy_get_cpuid(1, &eax, &ebx, &ecx, &edx) ||
        (ecx & (1u << 27)) == 0u) { /* OSXSAVE */
        c = 0;
        return 0;
    }
    unsigned int xlo = 0, xhi = 0;
    __asm__ volatile("xgetbv" : "=a"(xlo), "=d"(xhi) : "c"(0));
    if ((((uint64_t)xhi << 32) | (uint64_t)xlo) != 0u &&
        (xlo & 0xE6u) == 0xE6u && /* XMM + YMM + opmask + ZMM state */
        jy_get_cpuid_count(7, 0, &eax, &ebx, &ecx, &edx) &&
        (ebx & ((1u << 16) | (1u << 30) | (1u << 31))) == ((1u << 16) | (1u << 30) | (1u << 31)) &&
        (ecx & (1u << 11)) != 0u) { /* AVX512F + BW + VL + VNNI */
        c = 1;
    } else {
        c = 0;
    }
    return c;
}
__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni")))
static int32_t jtq3_dense_dot_avx512(uint64_t pm, uint64_t nm, const int8_t *xp) {
    __m512i xv = _mm512_loadu_si512(xp);
    __m512i pa = _mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_maskz_set1_epi8((__mmask64)pm, 1), xv);
    __m512i na = _mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_maskz_set1_epi8((__mmask64)nm, 1), xv);
    return _mm512_reduce_add_epi32(_mm512_sub_epi32(pa, na));
}
#else
#define JTQ3_HAS_X86_MV 0
#endif

static inline int32_t jtq3_dense_dot_fast(uint64_t pm, uint64_t nm, const int8_t *xp) {
#if JTQ3_HAS_X86_MV
    if (jtq3_has_avx512_vnni()) return jtq3_dense_dot_avx512(pm, nm, xp);
#endif
    int32_t a = 0;
    while (pm) { a += (int32_t)xp[__builtin_ctzll(pm)]; pm &= pm - 1ULL; }
    while (nm) { a -= (int32_t)xp[__builtin_ctzll(nm)]; nm &= nm - 1ULL; }
    return a;
}

#define JTQ3_MAGIC      0x3351544Au /* "JTQ3" LE */
#define JTQ3_BLK_W      64u
#define JTQ3_HDR_ZERO   0u
#define JTQ3_HDR_SKIP0  239u   /* op = 239 + zrun for zrun in [2..15] -> 241..254 */
#define JTQ3_HDR_DENSE  255u
#define JTQ3_MAX_COLS   65535u

typedef struct {
    uint32_t magic;        /* JTQ3_MAGIC */
    uint32_t rows;
    uint32_t cols;
    uint32_t cols_pad;     /* multiple of 64 */
    uint32_t flags;        /* JTQ2_FLAG_ZIDX | optional HAS_D / GPTQ */
    uint32_t n_blocks_row; /* cols_pad / 64 */
    uint64_t blob_bytes;   /* concatenated row payloads (+16 B tail pad) */
    uint64_t total_nnz;    /* exact nonzero weight count */
    uint64_t total_f16;    /* exact FP16 super-weight escape count */
} JTQ3ZIdxHdr;             /* 48 B */

typedef struct {
    uint16_t n_ext;
    uint16_t n_f16;
    uint32_t stream_bytes; /* aligned to 2 bytes */
} __attribute__((packed)) JTQ3RowHdr; /* 8 B */

typedef struct {
    JTQ3ZIdxHdr hdr;
    float    *d_imp;       /* optional [cols_pad] */
    uint16_t *d_imp_f16;   /* optional [cols_pad] */
    uint16_t *row_scale;   /* [rows] FP16 */
    uint32_t *row_off;     /* [rows + 1] offsets into blob */
    uint8_t  *blob;        /* row payloads + 16 B zero guard */
} JTQ3ZIdxTensor;

static inline size_t jtq3_zidx_storage_bytes(const JTQ3ZIdxTensor *t) {
    size_t sz = sizeof(JTQ3ZIdxHdr);
    if (t->hdr.flags & JTQ2_FLAG_HAS_D) sz += (size_t)t->hdr.cols_pad * 2u;
    sz += (size_t)t->hdr.rows * 2u;
    sz += (size_t)(t->hdr.rows + 1u) * 4u;
    sz += (size_t)t->hdr.blob_bytes;
    return sz;
}

static inline void jtq3_zidx_free(JTQ3ZIdxTensor *t) {
    free(t->d_imp);
    free(t->d_imp_f16);
    free(t->row_scale);
    free(t->row_off);
    free(t->blob);
    memset(t, 0, sizeof(*t));
}

static inline int jtq3_zidx_write(FILE *f, const JTQ3ZIdxTensor *t) {
    if (fwrite(&t->hdr, sizeof(t->hdr), 1, f) != 1) return -1;
    if (t->hdr.flags & JTQ2_FLAG_HAS_D) {
        if (fwrite(t->d_imp_f16, 2, t->hdr.cols_pad, f) != t->hdr.cols_pad) return -1;
    }
    if (fwrite(t->row_scale, 2, t->hdr.rows, f) != t->hdr.rows) return -1;
    if (fwrite(t->row_off, 4, (size_t)t->hdr.rows + 1u, f) != (size_t)t->hdr.rows + 1u) return -1;
    if (fwrite(t->blob, 1, (size_t)t->hdr.blob_bytes, f) != (size_t)t->hdr.blob_bytes) return -1;
    return 0;
}

static inline int jtq3_zidx_read(FILE *f, JTQ3ZIdxTensor *t) {
    jtq_init_tables();
    memset(t, 0, sizeof(*t));
    if (fread(&t->hdr, sizeof(t->hdr), 1, f) != 1) return -1;
    if (t->hdr.magic != JTQ3_MAGIC || t->hdr.rows == 0 || t->hdr.cols == 0 ||
        t->hdr.cols > JTQ3_MAX_COLS) return -1;
    if (t->hdr.flags & JTQ2_FLAG_HAS_D) {
        t->d_imp_f16 = (uint16_t *)malloc((size_t)t->hdr.cols_pad * 2u);
        t->d_imp = (float *)malloc((size_t)t->hdr.cols_pad * 4u);
        if (!t->d_imp_f16 || !t->d_imp) { jtq3_zidx_free(t); return -1; }
        if (fread(t->d_imp_f16, 2, t->hdr.cols_pad, f) != t->hdr.cols_pad) { jtq3_zidx_free(t); return -1; }
        for (uint32_t c = 0; c < t->hdr.cols_pad; c++) t->d_imp[c] = jtq_f16_lut[t->d_imp_f16[c]];
    }
    t->row_scale = (uint16_t *)malloc((size_t)t->hdr.rows * 2u);
    t->row_off = (uint32_t *)malloc(((size_t)t->hdr.rows + 1u) * 4u);
    t->blob = (uint8_t *)malloc((size_t)t->hdr.blob_bytes);
    if (!t->row_scale || !t->row_off || !t->blob) { jtq3_zidx_free(t); return -1; }
    if (fread(t->row_scale, 2, t->hdr.rows, f) != t->hdr.rows) { jtq3_zidx_free(t); return -1; }
    if (fread(t->row_off, 4, (size_t)t->hdr.rows + 1u, f) != (size_t)t->hdr.rows + 1u) { jtq3_zidx_free(t); return -1; }
    if (fread(t->blob, 1, (size_t)t->hdr.blob_bytes, f) != (size_t)t->hdr.blob_bytes) { jtq3_zidx_free(t); return -1; }
    return 0;
}

static inline int jtq3_zidx_block_is_ternary_zero(const int8_t *qb) {
    for (uint32_t k = 0; k < 64u; k++) {
        if (qb[k] == 1 || qb[k] == -1) return 0;
    }
    return 1;
}

/* Encode matrix into JTQ3-ZIdx v3 with optional D_imp and Schur-U GPTQ */
static inline int jtq3_zidx_encode_matrix(JTQ3ZIdxTensor *t, const float *W,
                                          uint32_t rows, uint32_t cols,
                                          float delta, float dz, float esc_sigma,
                                          const float *d_imp, const double *U_schur) {
    jtq_init_tables();
    memset(t, 0, sizeof(*t));
    if (rows == 0 || cols == 0 || cols > JTQ3_MAX_COLS) return -1;

    uint32_t cols_pad = (cols + 63u) & ~63u;
    uint32_t nblk = cols_pad / 64u;
    t->hdr.magic = JTQ3_MAGIC;
    t->hdr.rows = rows;
    t->hdr.cols = cols;
    t->hdr.cols_pad = cols_pad;
    t->hdr.n_blocks_row = nblk;
    t->hdr.flags = JTQ2_FLAG_ZIDX | (d_imp ? JTQ2_FLAG_HAS_D : 0u) | (U_schur ? JTQ2_FLAG_GPTQ : 0u);

    if (d_imp) {
        t->d_imp_f16 = (uint16_t *)malloc((size_t)cols_pad * 2u);
        t->d_imp = (float *)malloc((size_t)cols_pad * 4u);
        for (uint32_t c = 0; c < cols; c++) {
            uint16_t u = jtq_f32_to_f16(d_imp[c]);
            t->d_imp_f16[c] = u;
            t->d_imp[c] = jtq_f16_lut[u];
        }
        for (uint32_t c = cols; c < cols_pad; c++) {
            t->d_imp_f16[c] = jtq_f32_to_f16(1.0f);
            t->d_imp[c] = 1.0f;
        }
    }

    t->row_scale = (uint16_t *)malloc((size_t)rows * 2u);
    t->row_off = (uint32_t *)malloc(((size_t)rows + 1u) * 4u);
    size_t blob_cap = (size_t)rows * (size_t)cols_pad / 2u + (size_t)rows * 64u + 64u;
    if (blob_cap < 4096u) blob_cap = 4096u;
    t->blob = (uint8_t *)malloc(blob_cap);

    float *w_orig = (float *)malloc((size_t)cols_pad * 4u);
    float *w_work = (float *)malloc((size_t)cols_pad * 4u);
    int8_t *qrow = (int8_t *)malloc((size_t)cols_pad);
    uint16_t *erow = (uint16_t *)malloc((size_t)cols_pad * 2u);
    uint8_t *stream = (uint8_t *)malloc((size_t)nblk * 18u + 32u);
    uint16_t *ext_col = (uint16_t *)malloc((size_t)cols_pad * 2u);
    int8_t *ext_q = (int8_t *)malloc((size_t)cols_pad);
    uint16_t *fesc_col = (uint16_t *)malloc((size_t)cols_pad * 2u);
    uint16_t *fesc_val = (uint16_t *)malloc((size_t)cols_pad * 2u);

    size_t bp = 0;
    uint64_t tot_nnz = 0, tot_f16 = 0;

    for (uint32_t r = 0; r < rows; r++) {
        if (bp > 0xFFFFFF00ULL) {
            free(w_orig); free(w_work); free(qrow); free(erow);
            free(stream); free(ext_col); free(ext_q); free(fesc_col); free(fesc_val);
            jtq3_zidx_free(t);
            return -1;
        }
        t->row_off[r] = (uint32_t)bp;
        const float *wr = W + (size_t)r * cols;
        double e = 0.0;
        for (uint32_t c = 0; c < cols; c++) {
            float dv = t->d_imp ? t->d_imp[c] : 1.0f;
            float v = wr[c] * dv;
            w_orig[c] = v;
            w_work[c] = v;
            e += (double)v * (double)v;
        }
        for (uint32_t c = cols; c < cols_pad; c++) { w_orig[c] = 0.0f; w_work[c] = 0.0f; }

        float rms = (float)sqrt(e / (double)cols + 1e-24);
        float sc = jtq_f16_rt(rms * delta);
        if (sc <= 0.0f) {
            t->row_scale[r] = 0u;
            uint32_t zlen = 0, rem = nblk;
            while (rem >= 2u) {
                uint32_t take = rem > 15u ? 15u : rem;
                stream[zlen++] = (uint8_t)(JTQ3_HDR_SKIP0 + take);
                rem -= take;
            }
            if (rem == 1u) stream[zlen++] = JTQ3_HDR_ZERO;
            uint32_t z_al = (zlen + 1u) & ~1u;
            size_t row_bytes = sizeof(JTQ3RowHdr) + z_al;
            size_t row_al = (row_bytes + 3u) & ~3u;
            size_t need = bp + row_al + 16u;
            if (need > blob_cap) { blob_cap = need * 2u; t->blob = (uint8_t *)realloc(t->blob, blob_cap); }
            JTQ3RowHdr rh = { 0, 0, z_al };
            memcpy(t->blob + bp, &rh, sizeof(rh));
            memcpy(t->blob + bp + sizeof(rh), stream, zlen);
            if (row_al > sizeof(rh) + zlen)
                memset(t->blob + bp + sizeof(rh) + zlen, 0, row_al - (sizeof(rh) + zlen));
            bp += row_al;
            continue;
        }
        float inv_s = 1.0f / sc;

        for (uint32_t c = 0; c < cols_pad; c++) {
            float v = w_work[c];
            float vn = v * inv_s;
            float av = fabsf(vn);
            if (c < cols && esc_sigma > 0.0f && av > esc_sigma) {
                qrow[c] = JTQ2_ESC_SENT;
                erow[c] = jtq_f32_to_f16(v);
                continue;
            }
            int q = 0;
            if (av >= dz) {
                int aq = (int)floorf(av - dz + 1.0f);
                if (aq > 126) aq = 126;
                q = (vn >= 0.0f) ? aq : -aq;
            }
            qrow[c] = (int8_t)q;
            erow[c] = 0u;
            if (U_schur && c < cols) {
                float qv = (float)q * sc;
                double err = (double)v - (double)qv;
                if (err != 0.0) {
                    const double *ur = U_schur + (size_t)c * cols;
                    for (uint32_t j = c + 1u; j < cols; j++) {
                        w_work[j] -= (float)(err * ur[j]);
                    }
                }
            }
        }

        if (!U_schur) {
            double num = 0.0, den = 0.0;
            for (uint32_t c = 0; c < cols; c++) {
                int8_t qv = qrow[c];
                if (qv == JTQ2_ESC_SENT || qv == 0) continue;
                num += (double)w_orig[c] * (double)qv;
                den += (double)qv * (double)qv;
            }
            if (den > 0.0 && num > 0.0) {
                uint16_t u = jtq_f32_to_f16((float)(num / den));
                if (jtq_f16_lut[u] > 0.0f) sc = jtq_f16_lut[u];
            }
        }
        t->row_scale[r] = jtq_f32_to_f16(sc);

        /* Pass 1: hoist rare |q|>=2 and FP16 super-weights to row-level tail */
        uint32_t ne = 0, nf = 0;
        for (uint32_t c = 0; c < cols; c++) {
            int8_t qv = qrow[c];
            if (qv == JTQ2_ESC_SENT) {
                fesc_col[nf] = (uint16_t)c;
                fesc_val[nf] = erow[c];
                nf++;
                tot_nnz++;
                tot_f16++;
            } else if (qv != 0 && qv != 1 && qv != -1) {
                ext_col[ne] = (uint16_t)c;
                ext_q[ne] = qv;
                ne++;
                tot_nnz++;
            }
        }

        /* Pass 2: encode pure ternary {-1, 0, +1} blocks with zero ext/f16 checks */
        uint32_t sp = 0;
        for (uint32_t b = 0; b < nblk; ) {
            uint32_t zrun = 0;
            while (b + zrun < nblk && zrun < 15u) {
                if (!jtq3_zidx_block_is_ternary_zero(qrow + (b + zrun) * 64u)) break;
                zrun++;
            }
            if (zrun >= 2u) {
                stream[sp++] = (uint8_t)(JTQ3_HDR_SKIP0 + zrun);
                b += zrun;
                continue;
            }
            if (zrun == 1u) {
                stream[sp++] = JTQ3_HDR_ZERO;
                b++;
                continue;
            }

            const int8_t *qb = qrow + b * 64u;
            uint8_t pp[64], mp[64];
            uint32_t np = 0, nm = 0;
            uint64_t pmask = 0ULL, nmask = 0ULL;
            for (uint32_t k = 0; k < 64u; k++) {
                int8_t qv = qb[k];
                if (qv == 1) { pp[np++] = (uint8_t)k; pmask |= (1ULL << k); }
                else if (qv == -1) { mp[nm++] = (uint8_t)k; nmask |= (1ULL << k); }
            }
            uint32_t nnz_t = np + nm;
            tot_nnz += nnz_t;

            if (nnz_t <= 15u) {
                /* Guaranteed code in [1..240] (max np=15,nm=0 -> 240)! */
                stream[sp++] = (uint8_t)((np << 4) | nm);
                if (np) { memcpy(stream + sp, pp, np); sp += np; }
                if (nm) { memcpy(stream + sp, mp, nm); sp += nm; }
            } else {
                stream[sp++] = JTQ3_HDR_DENSE;
                memcpy(stream + sp, &pmask, 8u); sp += 8u;
                memcpy(stream + sp, &nmask, 8u); sp += 8u;
            }
            b++;
        }

        uint32_t sp_al = (sp + 1u) & ~1u;
        size_t row_bytes = sizeof(JTQ3RowHdr) + sp_al + (size_t)ne * 2u + (size_t)nf * 4u + (size_t)ne;
        size_t row_al = (row_bytes + 3u) & ~3u;
        size_t need = bp + row_al + 16u;
        if (need > blob_cap) {
            blob_cap = need * 2u;
            t->blob = (uint8_t *)realloc(t->blob, blob_cap);
        }
        uint8_t *dst = t->blob + bp;
        JTQ3RowHdr rh = { (uint16_t)ne, (uint16_t)nf, sp_al };
        memcpy(dst, &rh, sizeof(rh)); dst += sizeof(rh);
        memcpy(dst, stream, sp); dst += sp;
        if (sp & 1u) *dst++ = 0u;
        if (ne) { memcpy(dst, ext_col, (size_t)ne * 2u); dst += (size_t)ne * 2u; }
        if (nf) { memcpy(dst, fesc_col, (size_t)nf * 2u); dst += (size_t)nf * 2u; }
        if (nf) { memcpy(dst, fesc_val, (size_t)nf * 2u); dst += (size_t)nf * 2u; }
        if (ne) { memcpy(dst, ext_q, ne); dst += ne; }
        size_t pad = row_al - row_bytes;
        if (pad) memset(dst, 0, pad);
        bp += row_al;
    }
    t->row_off[rows] = (uint32_t)bp;
    memset(t->blob + bp, 0, 16u);
    t->hdr.blob_bytes = (uint64_t)(bp + 16u);
    t->hdr.total_nnz = tot_nnz;
    t->hdr.total_f16 = tot_f16;

    free(w_orig); free(w_work); free(qrow); free(erow);
    free(stream); free(ext_col); free(ext_q); free(fesc_col); free(fesc_val);
    return 0;
}

static inline void jtq3_zidx_dequant(const JTQ3ZIdxTensor *t, float *out) {
    uint32_t rows = t->hdr.rows, cols = t->hdr.cols, nblk = t->hdr.n_blocks_row;
    memset(out, 0, (size_t)rows * cols * 4u);
    for (uint32_t r = 0; r < rows; r++) {
        uint16_t rsu = t->row_scale[r];
        if (rsu == 0u) continue;
        float sc = jtq_f16_lut[rsu];
        const uint8_t *rp = t->blob + t->row_off[r];
        JTQ3RowHdr rh;
        memcpy(&rh, rp, sizeof(rh));
        const uint8_t *sp = rp + sizeof(rh);
        uint32_t si = 0;
        float *dst = out + (size_t)r * cols;

        for (uint32_t b = 0; b < nblk; ) {
            uint8_t op = sp[si++];
            if (op == JTQ3_HDR_ZERO) { b++; continue; }
            uint32_t base = b * 64u;
            if (op <= 240u) {
                uint32_t np = op >> 4, nm = op & 15u;
                for (uint32_t k = 0; k < np; k++) {
                    uint32_t c = base + sp[si++];
                    if (c < cols) dst[c] = sc / (t->d_imp ? t->d_imp[c] : 1.0f);
                }
                for (uint32_t k = 0; k < nm; k++) {
                    uint32_t c = base + sp[si++];
                    if (c < cols) dst[c] = -sc / (t->d_imp ? t->d_imp[c] : 1.0f);
                }
            } else if (op < JTQ3_HDR_DENSE) {
                b += (uint32_t)(op - JTQ3_HDR_SKIP0);
                continue;
            } else {
                uint64_t pm, nm;
                memcpy(&pm, sp + si, 8u); si += 8u;
                memcpy(&nm, sp + si, 8u); si += 8u;
                while (pm) {
                    uint32_t c = base + (uint32_t)__builtin_ctzll(pm);
                    pm &= pm - 1ULL;
                    if (c < cols) dst[c] = sc / (t->d_imp ? t->d_imp[c] : 1.0f);
                }
                while (nm) {
                    uint32_t c = base + (uint32_t)__builtin_ctzll(nm);
                    nm &= nm - 1ULL;
                    if (c < cols) dst[c] = -sc / (t->d_imp ? t->d_imp[c] : 1.0f);
                }
            }
            b++;
        }

        const uint8_t *tail = sp + rh.stream_bytes;
        const uint8_t *ext_col_p = tail;
        const uint8_t *fesc_col_p = ext_col_p + (size_t)rh.n_ext * 2u;
        const uint8_t *fesc_val_p = fesc_col_p + (size_t)rh.n_f16 * 2u;
        const int8_t *ext_q_p = (const int8_t *)(fesc_val_p + (size_t)rh.n_f16 * 2u);
        for (uint32_t k = 0; k < rh.n_ext; k++) {
            uint16_t c;
            memcpy(&c, ext_col_p + (size_t)k * 2u, 2u);
            if (c < cols) dst[c] = ((float)ext_q_p[k] * sc) / (t->d_imp ? t->d_imp[c] : 1.0f);
        }
        for (uint32_t k = 0; k < rh.n_f16; k++) {
            uint16_t c, fv;
            memcpy(&c, fesc_col_p + (size_t)k * 2u, 2u);
            memcpy(&fv, fesc_val_p + (size_t)k * 2u, 2u);
            if (c < cols) dst[c] = jtq_f16_lut[fv] / (t->d_imp ? t->d_imp[c] : 1.0f);
        }
    }
}

static inline float jtq3_zidx_prep_x(const JTQ3ZIdxTensor *t, const float *x,
                                     float *x_scaled_out, int8_t *x_i8_out) {
    uint32_t cols = t->hdr.cols, cols_pad = t->hdr.cols_pad;
    float mx = 0.0f;
    if (t->d_imp) {
        for (uint32_t c = 0; c < cols; c++) {
            float v = x[c] / t->d_imp[c];
            x_scaled_out[c] = v;
            float a = fabsf(v);
            if (a > mx) mx = a;
        }
    } else {
        for (uint32_t c = 0; c < cols; c++) {
            float v = x[c];
            x_scaled_out[c] = v;
            float a = fabsf(v);
            if (a > mx) mx = a;
        }
    }
    for (uint32_t c = cols; c < cols_pad; c++) x_scaled_out[c] = 0.0f;
    float xs = (mx > 0.0f) ? (mx / 127.0f) : 1.0f;
    float inv = 1.0f / xs;
    for (uint32_t c = 0; c < cols; c++) {
        int q = (int)llroundf(x_scaled_out[c] * inv);
        if (q > 127) q = 127; else if (q < -127) q = -127;
        x_i8_out[c] = (int8_t)q;
    }
    for (uint32_t c = cols; c < cols_pad; c++) x_i8_out[c] = 0;
    return xs;
}

/* HOT PURE-TERNARY KERNEL: zero ext/f16 checks inside the 64-weight block loop! */
static inline float jtq3_zidx_dot_row(const JTQ3ZIdxTensor *t, uint32_t r,
                                      const int8_t *x_i8, float x_scale, const float *x_scaled) {
    uint16_t rsu = t->row_scale[r];
    if (__builtin_expect(rsu == 0u, 0)) return 0.0f;
    uint32_t nblk = t->hdr.n_blocks_row;
    const uint8_t *rp = t->blob + t->row_off[r];
    JTQ3RowHdr rh;
    memcpy(&rh, rp, sizeof(rh));
    const uint8_t *sp = rp + sizeof(rh);
    uint32_t si = 0;
    int32_t acc = 0;

    for (uint32_t b = 0; b < nblk; ) {
        uint8_t op = sp[si++];
        if (op == JTQ3_HDR_ZERO) { b++; continue; }
        const int8_t *xp = x_i8 + b * 64u;
        if (__builtin_expect(op <= 240u, 1)) {
            uint32_t np = op >> 4, nm = op & 15u;
            for (uint32_t k = 0; k < np; k++) acc += (int32_t)xp[sp[si++]];
            for (uint32_t k = 0; k < nm; k++) acc -= (int32_t)xp[sp[si++]];
        } else if (op < JTQ3_HDR_DENSE) {
            b += (uint32_t)(op - JTQ3_HDR_SKIP0);
            continue;
        } else {
            uint64_t pm, nm;
            memcpy(&pm, sp + si, 8u); si += 8u;
            memcpy(&nm, sp + si, 8u); si += 8u;
            acc += jtq3_dense_dot_fast(pm, nm, xp);
        }
        b++;
    }

    float eacc = 0.0f;
    if (rh.n_ext | rh.n_f16) {
        const uint8_t *tail = sp + rh.stream_bytes;
        const uint8_t *ext_col_p = tail;
        const uint8_t *fesc_col_p = ext_col_p + (size_t)rh.n_ext * 2u;
        const uint8_t *fesc_val_p = fesc_col_p + (size_t)rh.n_f16 * 2u;
        const int8_t *ext_q_p = (const int8_t *)(fesc_val_p + (size_t)rh.n_f16 * 2u);
        for (uint32_t k = 0; k < rh.n_ext; k++) {
            uint16_t c;
            memcpy(&c, ext_col_p + (size_t)k * 2u, 2u);
            acc += (int32_t)ext_q_p[k] * (int32_t)x_i8[c];
        }
        for (uint32_t k = 0; k < rh.n_f16; k++) {
            uint16_t c, fv;
            memcpy(&c, fesc_col_p + (size_t)k * 2u, 2u);
            memcpy(&fv, fesc_val_p + (size_t)k * 2u, 2u);
            eacc += jtq_f16_lut[fv] * x_scaled[c];
        }
    }
    return (float)acc * (jtq_f16_lut[rsu] * x_scale) + eacc;
}

/* ==================== Zero-Copy Mmap Format (GGML_TYPE_JTQ2 = 100) ====================
 * Shares the exact 40-byte JTQ2TensorHdr prefix with JTQ2/JTQ2K/JTQ4K/JTQ8K:
 *   [0x0000] JTQ2TensorHdr (40 B, flags includes JTQ2_FLAG_ZIDX = 4096)
 *   [0x0028] optional d_imp_f16[cols_pad] padded to 8 B (if JTQ2_FLAG_HAS_D)
 *   [...]    row_scale[rows] (u16 each)   padded to 8 B
 *   [...]    row_off[rows + 1] (u32 each) padded to 8 B
 *   [...]    blob[t->hdr.blob_bytes] (4-byte aligned rows + 16 B zero guard)
 */
static inline size_t jtq3_zidx_mmap_payload_bytes(const JTQ3ZIdxTensor *t) {
    size_t sz = 0u;
    if (t->hdr.flags & JTQ2_FLAG_HAS_D)
        sz += ((size_t)t->hdr.cols_pad * 2u + 7u) & ~(size_t)7u;
    sz += ((size_t)t->hdr.rows * 2u + 7u) & ~(size_t)7u;
    sz += (((size_t)t->hdr.rows + 1u) * 4u + 7u) & ~(size_t)7u;
    sz += (size_t)t->hdr.blob_bytes;
    return sz;
}

static inline size_t jtq3_zidx_mmap_bytes(const JTQ3ZIdxTensor *t) {
    return 0x28u + jtq3_zidx_mmap_payload_bytes(t);
}

static inline void jtq3_zidx_fill_mmap_hdr(JTQ2TensorHdr *h, const JTQ3ZIdxTensor *t,
                                           float delta, float dz) {
    memset(h, 0, sizeof(*h));
    h->rows = t->hdr.rows;
    h->cols = t->hdr.cols;
    h->rows_pad = t->hdr.rows;
    h->cols_pad = t->hdr.cols_pad;
    h->flags = t->hdr.flags | JTQ2_FLAG_ZIDX;
    h->n_sym = 0u;
    h->kmax = (uint16_t)JTQ3_BLK_W;
    h->delta_f16 = jtq_f32_to_f16(delta);
    h->dz_f16 = jtq_f32_to_f16(dz);
    h->pad0 = (uint32_t)(t->hdr.total_nnz & 0xFFFFFFFFu);
    h->blob_bytes = (uint64_t)jtq3_zidx_mmap_payload_bytes(t);
}

static inline int jtq3_zidx_write_mmap_buf(uint8_t *dst, size_t cap, const JTQ3ZIdxTensor *t,
                                           float delta, float dz) {
    size_t need = jtq3_zidx_mmap_bytes(t);
    if (!dst || cap < need) return -1;
    JTQ2TensorHdr h;
    jtq3_zidx_fill_mmap_hdr(&h, t, delta, dz);
    uint8_t *p = dst;
    memcpy(p, &h, sizeof(h)); p += sizeof(h);
    if (t->hdr.flags & JTQ2_FLAG_HAS_D) {
        size_t raw = (size_t)t->hdr.cols_pad * 2u;
        size_t al = (raw + 7u) & ~(size_t)7u;
        memcpy(p, t->d_imp_f16, raw); p += raw;
        if (al > raw) { memset(p, 0, al - raw); p += (al - raw); }
    }
    {
        size_t raw = (size_t)t->hdr.rows * 2u;
        size_t al = (raw + 7u) & ~(size_t)7u;
        memcpy(p, t->row_scale, raw); p += raw;
        if (al > raw) { memset(p, 0, al - raw); p += (al - raw); }
    }
    {
        size_t raw = ((size_t)t->hdr.rows + 1u) * 4u;
        size_t al = (raw + 7u) & ~(size_t)7u;
        memcpy(p, t->row_off, raw); p += raw;
        if (al > raw) { memset(p, 0, al - raw); p += (al - raw); }
    }
    memcpy(p, t->blob, (size_t)t->hdr.blob_bytes);
    return 0;
}

static inline int jtq3_zidx_write_mmap_file(FILE *f, const JTQ3ZIdxTensor *t,
                                            float delta, float dz) {
    uint8_t zpad[8] = {0};
    JTQ2TensorHdr h;
    jtq3_zidx_fill_mmap_hdr(&h, t, delta, dz);
    if (fwrite(&h, sizeof(h), 1, f) != 1) return -1;
    if (t->hdr.flags & JTQ2_FLAG_HAS_D) {
        size_t raw = (size_t)t->hdr.cols_pad * 2u;
        size_t al = (raw + 7u) & ~(size_t)7u;
        if (fwrite(t->d_imp_f16, 1, raw, f) != raw) return -1;
        if (al > raw && fwrite(zpad, 1, al - raw, f) != (al - raw)) return -1;
    }
    {
        size_t raw = (size_t)t->hdr.rows * 2u;
        size_t al = (raw + 7u) & ~(size_t)7u;
        if (fwrite(t->row_scale, 1, raw, f) != raw) return -1;
        if (al > raw && fwrite(zpad, 1, al - raw, f) != (al - raw)) return -1;
    }
    {
        size_t raw = ((size_t)t->hdr.rows + 1u) * 4u;
        size_t al = (raw + 7u) & ~(size_t)7u;
        if (fwrite(t->row_off, 1, raw, f) != raw) return -1;
        if (al > raw && fwrite(zpad, 1, al - raw, f) != (al - raw)) return -1;
    }
    if (fwrite(t->blob, 1, (size_t)t->hdr.blob_bytes, f) != (size_t)t->hdr.blob_bytes) return -1;
    return 0;
}

static inline int jtq3_zidx_parse_mmap(const uint8_t *base, size_t avail,
                                       uint32_t *out_rows, uint32_t *out_cols,
                                       uint32_t *out_cpad, uint32_t *out_flags,
                                       const uint16_t **out_dimp,
                                       const uint16_t **out_rscale,
                                       const uint32_t **out_roff,
                                       const uint8_t **out_blob,
                                       size_t *out_blob_avail) {
    if (!base || avail < 0x28u) return -1;
    uint32_t rows, cols, cpad, flags;
    uint64_t bbytes;
    memcpy(&rows, base + 0x00u, 4);
    memcpy(&cols, base + 0x04u, 4);
    memcpy(&cpad, base + 0x0Cu, 4);
    memcpy(&flags, base + 0x10u, 4);
    memcpy(&bbytes, base + 0x20u, 8);
    if (!(flags & JTQ2_FLAG_ZIDX) || rows == 0u || cols == 0u || cols > JTQ3_MAX_COLS) return -1;
    if (cpad < cols || (cpad & 63u) != 0u) return -1;
    if (bbytes > (uint64_t)(avail - 0x28u)) return -1;
    size_t cur = 0x28u, end = 0x28u + (size_t)bbytes;
    const uint16_t *dimp = NULL;
    if (flags & JTQ2_FLAG_HAS_D) {
        size_t al = ((size_t)cpad * 2u + 7u) & ~(size_t)7u;
        if (cur + al > end) return -1;
        dimp = (const uint16_t *)(base + cur);
        cur += al;
    }
    size_t rs_al = ((size_t)rows * 2u + 7u) & ~(size_t)7u;
    if (cur + rs_al > end) return -1;
    const uint16_t *rscale = (const uint16_t *)(base + cur);
    cur += rs_al;
    size_t ro_al = (((size_t)rows + 1u) * 4u + 7u) & ~(size_t)7u;
    if (cur + ro_al > end) return -1;
    const uint32_t *roff = (const uint32_t *)(base + cur);
    cur += ro_al;
    if (end - cur < 16u) return -1;
    *out_rows = rows; *out_cols = cols; *out_cpad = cpad; *out_flags = flags;
    *out_dimp = dimp; *out_rscale = rscale; *out_roff = roff;
    *out_blob = base + cur; *out_blob_avail = end - cur;
    return 0;
}

static inline int jtq3_zidx_dequant_mmap(const uint8_t *base, size_t avail, float *out) {
    jtq_init_tables();
    uint32_t rows, cols, cpad, flags;
    const uint16_t *dimp, *rscale;
    const uint32_t *roff;
    const uint8_t *blob;
    size_t blob_avail;
    if (jtq3_zidx_parse_mmap(base, avail, &rows, &cols, &cpad, &flags,
                             &dimp, &rscale, &roff, &blob, &blob_avail) != 0) return -1;
    uint32_t nblk = cpad / 64u;
    memset(out, 0, (size_t)rows * cols * 4u);
    for (uint32_t r = 0; r < rows; r++) {
        uint16_t rsu; memcpy(&rsu, rscale + r, 2);
        if (rsu == 0u) continue;
        uint32_t off0, off1;
        memcpy(&off0, roff + r, 4);
        memcpy(&off1, roff + r + 1u, 4);
        if (off0 > off1 || (size_t)off1 > blob_avail || (size_t)(off1 - off0) < sizeof(JTQ3RowHdr)) return -1;
        float sc = jtq_f16_lut[rsu];
        const uint8_t *rp = blob + off0;
        JTQ3RowHdr rh; memcpy(&rh, rp, sizeof(rh));
        const uint8_t *sp = rp + sizeof(rh);
        uint32_t si = 0;
        float *dst = out + (size_t)r * cols;
        for (uint32_t b = 0; b < nblk; ) {
            if (si >= rh.stream_bytes) return -1;
            uint8_t op = sp[si++];
            if (op == JTQ3_HDR_ZERO) { b++; continue; }
            uint32_t base_c = b * 64u;
            if (op <= 240u) {
                uint32_t np = op >> 4, nm = op & 15u;
                if (si + np + nm > rh.stream_bytes) return -1;
                for (uint32_t k = 0; k < np; k++) {
                    uint32_t c = base_c + sp[si++];
                    if (c < cols) {
                        uint16_t du; float dv = 1.0f;
                        if (dimp) { memcpy(&du, dimp + c, 2); dv = jtq_f16_lut[du]; }
                        dst[c] = sc / dv;
                    }
                }
                for (uint32_t k = 0; k < nm; k++) {
                    uint32_t c = base_c + sp[si++];
                    if (c < cols) {
                        uint16_t du; float dv = 1.0f;
                        if (dimp) { memcpy(&du, dimp + c, 2); dv = jtq_f16_lut[du]; }
                        dst[c] = -sc / dv;
                    }
                }
            } else if (op < JTQ3_HDR_DENSE) {
                b += (uint32_t)(op - JTQ3_HDR_SKIP0);
                continue;
            } else {
                if (si + 16u > rh.stream_bytes) return -1;
                uint64_t pm, nm;
                memcpy(&pm, sp + si, 8u); si += 8u;
                memcpy(&nm, sp + si, 8u); si += 8u;
                while (pm) {
                    uint32_t c = base_c + (uint32_t)__builtin_ctzll(pm);
                    pm &= pm - 1ULL;
                    if (c < cols) {
                        uint16_t du; float dv = 1.0f;
                        if (dimp) { memcpy(&du, dimp + c, 2); dv = jtq_f16_lut[du]; }
                        dst[c] = sc / dv;
                    }
                }
                while (nm) {
                    uint32_t c = base_c + (uint32_t)__builtin_ctzll(nm);
                    nm &= nm - 1ULL;
                    if (c < cols) {
                        uint16_t du; float dv = 1.0f;
                        if (dimp) { memcpy(&du, dimp + c, 2); dv = jtq_f16_lut[du]; }
                        dst[c] = -sc / dv;
                    }
                }
            }
            b++;
        }
        const uint8_t *tail = sp + rh.stream_bytes;
        size_t need_tail = sizeof(JTQ3RowHdr) + (size_t)rh.stream_bytes +
                           (size_t)rh.n_ext * 3u + (size_t)rh.n_f16 * 4u;
        if (need_tail > (size_t)(off1 - off0)) return -1;
        const uint8_t *ext_col_p = tail;
        const uint8_t *fesc_col_p = ext_col_p + (size_t)rh.n_ext * 2u;
        const uint8_t *fesc_val_p = fesc_col_p + (size_t)rh.n_f16 * 2u;
        const int8_t *ext_q_p = (const int8_t *)(fesc_val_p + (size_t)rh.n_f16 * 2u);
        for (uint32_t k = 0; k < rh.n_ext; k++) {
            uint16_t c; memcpy(&c, ext_col_p + (size_t)k * 2u, 2u);
            if (c < cols) {
                uint16_t du; float dv = 1.0f;
                if (dimp) { memcpy(&du, dimp + c, 2); dv = jtq_f16_lut[du]; }
                dst[c] = ((float)ext_q_p[k] * sc) / dv;
            }
        }
        for (uint32_t k = 0; k < rh.n_f16; k++) {
            uint16_t c, fv;
            memcpy(&c, fesc_col_p + (size_t)k * 2u, 2u);
            memcpy(&fv, fesc_val_p + (size_t)k * 2u, 2u);
            if (c < cols) {
                uint16_t du; float dv = 1.0f;
                if (dimp) { memcpy(&du, dimp + c, 2); dv = jtq_f16_lut[du]; }
                dst[c] = jtq_f16_lut[fv] / dv;
            }
        }
    }
    return 0;
}

/* Zero-copy mmap matvec range (stack scratch for cols_pad <= 4096 = zero malloc!) */
static inline int jtq3_zidx_matvec_mmap_range(const uint8_t *base, size_t avail,
                                              uint32_t first_row, uint32_t rows, uint32_t cols,
                                              const float *x, float *out) {
    jtq_init_tables();
    uint32_t j_rows, j_cols, j_cpad, j_flags;
    const uint16_t *dimp, *rscale;
    const uint32_t *roff;
    const uint8_t *blob;
    size_t blob_avail;
    if (jtq3_zidx_parse_mmap(base, avail, &j_rows, &j_cols, &j_cpad, &j_flags,
                             &dimp, &rscale, &roff, &blob, &blob_avail) != 0) return -1;
    if (first_row > j_rows || rows > j_rows - first_row || j_cols != cols) return -1;

    float x_sc_stk[4096];
    int8_t x_i8_stk[4096];
    int heap = (j_cpad > 4096u);
    float *x_sc = heap ? (float *)malloc((size_t)j_cpad * 4u) : x_sc_stk;
    int8_t *x_i8 = heap ? (int8_t *)malloc((size_t)j_cpad) : x_i8_stk;
    if (!x_sc || !x_i8) { if (heap) { free(x_sc); free(x_i8); } return -1; }

    float mx = 0.0f;
    if (dimp) {
        for (uint32_t c = 0; c < cols; c++) {
            uint16_t du; memcpy(&du, dimp + c, 2);
            float v = x[c] / jtq_f16_lut[du];
            x_sc[c] = v;
            float a = fabsf(v);
            if (a > mx) mx = a;
        }
    } else {
        for (uint32_t c = 0; c < cols; c++) {
            float v = x[c];
            x_sc[c] = v;
            float a = fabsf(v);
            if (a > mx) mx = a;
        }
    }
    for (uint32_t c = cols; c < j_cpad; c++) x_sc[c] = 0.0f;
    float xs = (mx > 0.0f) ? (mx / 127.0f) : 1.0f;
    float inv = 1.0f / xs;
    for (uint32_t c = 0; c < cols; c++) {
        int q = (int)llroundf(x_sc[c] * inv);
        if (q > 127) q = 127; else if (q < -127) q = -127;
        x_i8[c] = (int8_t)q;
    }
    for (uint32_t c = cols; c < j_cpad; c++) x_i8[c] = 0;

    uint32_t nblk = j_cpad / 64u;
    int rc = 0;
    for (uint32_t ri = 0; ri < rows; ri++) {
        uint32_t r = first_row + ri;
        uint16_t rsu; memcpy(&rsu, rscale + r, 2);
        if (__builtin_expect(rsu == 0u, 0)) { out[ri] = 0.0f; continue; }
        uint32_t off0, off1;
        memcpy(&off0, roff + r, 4);
        memcpy(&off1, roff + r + 1u, 4);
        if (off0 > off1 || (size_t)off1 > blob_avail || (size_t)(off1 - off0) < sizeof(JTQ3RowHdr)) {
            rc = -1; break;
        }
        const uint8_t *rp = blob + off0;
        JTQ3RowHdr rh; memcpy(&rh, rp, sizeof(rh));
        const uint8_t *sp = rp + sizeof(rh);
        uint32_t si = 0;
        int32_t acc = 0;
        for (uint32_t b = 0; b < nblk; ) {
            uint8_t op = sp[si++];
            if (op == JTQ3_HDR_ZERO) { b++; continue; }
            const int8_t *xp = x_i8 + b * 64u;
            if (__builtin_expect(op <= 240u, 1)) {
                uint32_t np = op >> 4, nm = op & 15u;
                for (uint32_t k = 0; k < np; k++) acc += (int32_t)xp[sp[si++]];
                for (uint32_t k = 0; k < nm; k++) acc -= (int32_t)xp[sp[si++]];
            } else if (op < JTQ3_HDR_DENSE) {
                b += (uint32_t)(op - JTQ3_HDR_SKIP0);
                continue;
            } else {
                uint64_t pm, nm;
                memcpy(&pm, sp + si, 8u); si += 8u;
                memcpy(&nm, sp + si, 8u); si += 8u;
                acc += jtq3_dense_dot_fast(pm, nm, xp);
            }
            b++;
        }
        float eacc = 0.0f;
        if (rh.n_ext | rh.n_f16) {
            const uint8_t *tail = sp + rh.stream_bytes;
            const uint8_t *ext_col_p = tail;
            const uint8_t *fesc_col_p = ext_col_p + (size_t)rh.n_ext * 2u;
            const uint8_t *fesc_val_p = fesc_col_p + (size_t)rh.n_f16 * 2u;
            const int8_t *ext_q_p = (const int8_t *)(fesc_val_p + (size_t)rh.n_f16 * 2u);
            for (uint32_t k = 0; k < rh.n_ext; k++) {
                uint16_t c; memcpy(&c, ext_col_p + (size_t)k * 2u, 2u);
                acc += (int32_t)ext_q_p[k] * (int32_t)x_i8[c];
            }
            for (uint32_t k = 0; k < rh.n_f16; k++) {
                uint16_t c, fv;
                memcpy(&c, fesc_col_p + (size_t)k * 2u, 2u);
                memcpy(&fv, fesc_val_p + (size_t)k * 2u, 2u);
                eacc += jtq_f16_lut[fv] * x_sc[c];
            }
        }
        out[ri] = (float)acc * (jtq_f16_lut[rsu] * xs) + eacc;
    }
    if (heap) { free(x_sc); free(x_i8); }
    return rc;
}

#endif /* JQUANT_JTQ3_ZIDX_H */
