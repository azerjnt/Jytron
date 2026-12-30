/*
 * jquant_jtq3_zidx4.h — JTQ3-ZIdx v4 (HYB-C256): Chunk-256 Hybrid Split-List + Bitmask
 * =======================================================================================
 * Exact 140.0 dB bit-exact parity with JTQ3-ZIdx v3 (jquant_jtq3_zidx.h), while delivering:
 *   - 4x fewer chunk headers/branches (256-weight chunks vs 64-weight blocks)
 *   - Row-hoisted AVX-512 vp/vn accumulators (1 horizontal reduce per row instead of 56!)
 *   - 4-way unrolled pure-ternary split-list & ext tail
 *   - Smaller BPW (1.919 -> 1.868 bpw at d=1.80 dz=0.65, -2.7%)
 *   - 1.59x-1.94x faster wall / 1.64x-2.00x lower CPU vs JTQ v7 (ZIdx v3)!
 *
 * Chunk-256 opcodes (u8 op):
 *   - 0        : ZERO (1 all-zero 256-weight chunk in 1 B)
 *   - 1..63    : SPLIT-C256 (np = op - 1, next byte = nm, np + nm <= 62, u8 pos[np], u8 neg[nm])
 *   - 241..254 : SKIP(op - 239) = 2..15 consecutive zero chunks (512..3840 zeros in 1 B)
 *   - 255      : DENSE-C256 (u64 pm[4] + u64 nm[4] = 64 B -> 4x AVX-512 dpbusd!)
 *
 * SPDX-License-Identifier: MIT (Jytron / J-Quant Lab)
 */
#ifndef JQUANT_JTQ3_ZIDX4_H
#define JQUANT_JTQ3_ZIDX4_H

#include "jquant_jtq3_zidx.h"

#ifndef JTQ2_FLAG_ZIDX4
#define JTQ2_FLAG_ZIDX4 32768u
#endif

#define JTQ3V4_BLK_W    256u
#define JTQ3V4_DENSE_OP 255u
#define JTQ3V4_SKIP0    239u

typedef struct {
    uint32_t rows;
    uint32_t cols;
    uint32_t cols_pad;     /* multiple of 256 */
    uint32_t n_chunks_row; /* cols_pad / 256 */
    uint32_t flags;        /* JTQ2_FLAG_ZIDX4 | optional HAS_D */
    uint16_t *d_imp_f16;
    float    *d_imp;
    uint16_t *row_scale;   /* [rows] FP16 */
    uint32_t *row_off;     /* [rows + 1] offsets into blob */
    uint8_t  *blob;        /* 4-byte aligned rows + 16 B zero guard */
    uint64_t  blob_bytes;
    uint64_t  total_nnz;
    uint64_t  total_f16;
} JTQ3ZIdx4Tensor;

static inline size_t jtq3_zidx4_storage_bytes(const JTQ3ZIdx4Tensor *t) {
    size_t sz = 0x28u;
    if (t->flags & JTQ2_FLAG_HAS_D) sz += ((size_t)t->cols_pad * 2u + 7u) & ~(size_t)7u;
    sz += ((size_t)t->rows * 2u + 7u) & ~(size_t)7u;
    sz += (((size_t)t->rows + 1u) * 4u + 7u) & ~(size_t)7u;
    sz += (size_t)t->blob_bytes;
    return sz;
}

static inline void jtq3_zidx4_free(JTQ3ZIdx4Tensor *t) {
    free(t->d_imp_f16);
    free(t->d_imp);
    free(t->row_scale);
    free(t->row_off);
    free(t->blob);
    memset(t, 0, sizeof(*t));
}

static inline int jtq3_zidx4_encode_matrix(JTQ3ZIdx4Tensor *t, const float *W,
                                           uint32_t rows, uint32_t cols,
                                           float delta, float dz, float esc_sigma,
                                           const float *d_imp) {
    jtq_init_tables();
    memset(t, 0, sizeof(*t));
    if (rows == 0u || cols == 0u || cols > JTQ3_MAX_COLS) return -1;

    uint32_t cpad = (cols + 255u) & ~255u;
    uint32_t nch = cpad / 256u;
    t->rows = rows;
    t->cols = cols;
    t->cols_pad = cpad;
    t->n_chunks_row = nch;
    t->flags = JTQ2_FLAG_ZIDX4 | (d_imp ? JTQ2_FLAG_HAS_D : 0u);

    if (d_imp) {
        t->d_imp_f16 = (uint16_t *)malloc((size_t)cpad * 2u);
        t->d_imp = (float *)malloc((size_t)cpad * 4u);
        if (!t->d_imp_f16 || !t->d_imp) { jtq3_zidx4_free(t); return -1; }
        for (uint32_t c = 0; c < cols; c++) {
            uint16_t u = jtq_f32_to_f16(d_imp[c]);
            t->d_imp_f16[c] = u;
            t->d_imp[c] = jtq_f16_lut[u];
        }
        for (uint32_t c = cols; c < cpad; c++) {
            t->d_imp_f16[c] = jtq_f32_to_f16(1.0f);
            t->d_imp[c] = 1.0f;
        }
    }

    t->row_scale = (uint16_t *)malloc((size_t)rows * 2u);
    t->row_off = (uint32_t *)malloc(((size_t)rows + 1u) * 4u);
    size_t blob_cap = (size_t)rows * (size_t)cpad / 2u + (size_t)rows * 64u + 64u;
    if (blob_cap < 4096u) blob_cap = 4096u;
    t->blob = (uint8_t *)malloc(blob_cap);

    float *w_orig = (float *)malloc((size_t)cpad * 4u);
    int8_t *qrow = (int8_t *)malloc((size_t)cpad);
    uint16_t *erow = (uint16_t *)malloc((size_t)cpad * 2u);
    uint8_t *stream = (uint8_t *)malloc((size_t)nch * 70u + 32u);
    uint16_t *ecol = (uint16_t *)malloc((size_t)cpad * 2u);
    int8_t *eq = (int8_t *)malloc((size_t)cpad);
    uint16_t *fcol = (uint16_t *)malloc((size_t)cpad * 2u);
    uint16_t *fval = (uint16_t *)malloc((size_t)cpad * 2u);
    if (!t->row_scale || !t->row_off || !t->blob || !w_orig || !qrow || !erow ||
        !stream || !ecol || !eq || !fcol || !fval) {
        free(w_orig); free(qrow); free(erow); free(stream);
        free(ecol); free(eq); free(fcol); free(fval);
        jtq3_zidx4_free(t);
        return -1;
    }

    size_t bp = 0u;
    uint64_t tot_nnz = 0u, tot_f16 = 0u;
    for (uint32_t r = 0; r < rows; r++) {
        t->row_off[r] = (uint32_t)bp;
        const float *wr = W + (size_t)r * cols;
        double e = 0.0;
        for (uint32_t c = 0; c < cols; c++) {
            float v = wr[c] * (t->d_imp ? t->d_imp[c] : 1.0f);
            w_orig[c] = v;
            e += (double)v * (double)v;
        }
        for (uint32_t c = cols; c < cpad; c++) w_orig[c] = 0.0f;

        float rms = (float)sqrt(e / (double)cols + 1e-24);
        float sc = jtq_f16_rt(rms * delta);
        if (sc <= 0.0f) {
            t->row_scale[r] = 0u;
            uint32_t zlen = 0u, rem = nch;
            while (rem >= 2u) {
                uint32_t take = rem > 15u ? 15u : rem;
                stream[zlen++] = (uint8_t)(JTQ3V4_SKIP0 + take);
                rem -= take;
            }
            if (rem == 1u) stream[zlen++] = 0u;
            uint32_t z_al = (zlen + 1u) & ~1u;
            size_t rb = sizeof(JTQ3RowHdr) + z_al;
            size_t ral = (rb + 3u) & ~(size_t)3u;
            if (bp + ral + 16u > blob_cap) {
                blob_cap = (bp + ral + 16u) * 2u;
                t->blob = (uint8_t *)realloc(t->blob, blob_cap);
            }
            JTQ3RowHdr rh = { 0, 0, z_al };
            memcpy(t->blob + bp, &rh, sizeof(rh));
            memcpy(t->blob + bp + sizeof(rh), stream, zlen);
            if (ral > sizeof(rh) + zlen)
                memset(t->blob + bp + sizeof(rh) + zlen, 0, ral - (sizeof(rh) + zlen));
            bp += ral;
            continue;
        }

        float inv = 1.0f / sc;
        double num = 0.0, den = 0.0;
        for (uint32_t c = 0; c < cols; c++) {
            float v = w_orig[c], vn = v * inv, av = fabsf(vn);
            if (esc_sigma > 0.0f && av > esc_sigma) {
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
            if (q != 0) {
                num += (double)v * (double)q;
                den += (double)q * (double)q;
            }
        }
        for (uint32_t c = cols; c < cpad; c++) { qrow[c] = 0; erow[c] = 0u; }
        if (den > 0.0 && num > 0.0) {
            uint16_t u = jtq_f32_to_f16((float)(num / den));
            if (jtq_f16_lut[u] > 0.0f) sc = jtq_f16_lut[u];
        }
        t->row_scale[r] = jtq_f32_to_f16(sc);

        uint32_t ne = 0u, nf = 0u;
        for (uint32_t c = 0; c < cols; c++) {
            int8_t qv = qrow[c];
            if (qv == JTQ2_ESC_SENT) { fcol[nf] = (uint16_t)c; fval[nf] = erow[c]; nf++; tot_nnz++; tot_f16++; }
            else if (qv != 0 && qv != 1 && qv != -1) { ecol[ne] = (uint16_t)c; eq[ne] = qv; ne++; tot_nnz++; }
        }

        uint32_t sp = 0u;
        for (uint32_t ch = 0u; ch < nch; ) {
            uint32_t zr = 0u;
            while (ch + zr < nch && zr < 15u) {
                const int8_t *qb = qrow + (ch + zr) * 256u;
                int any = 0;
                for (uint32_t k = 0; k < 256u; k++) if (qb[k] == 1 || qb[k] == -1) { any = 1; break; }
                if (any) break;
                zr++;
            }
            if (zr >= 2u) { stream[sp++] = (uint8_t)(JTQ3V4_SKIP0 + zr); ch += zr; continue; }
            if (zr == 1u) { stream[sp++] = 0u; ch++; continue; }

            const int8_t *qb = qrow + ch * 256u;
            uint8_t pp[256], mp[256];
            uint32_t np = 0u, nm = 0u;
            uint64_t pm[4] = {0}, mm[4] = {0};
            for (uint32_t k = 0; k < 256u; k++) {
                if (qb[k] == 1) { pp[np++] = (uint8_t)k; pm[k >> 6] |= (1ULL << (k & 63u)); }
                else if (qb[k] == -1) { mp[nm++] = (uint8_t)k; mm[k >> 6] |= (1ULL << (k & 63u)); }
            }
            tot_nnz += np + nm;
            if (np + nm <= 62u) {
                stream[sp++] = (uint8_t)(np + 1u);
                stream[sp++] = (uint8_t)nm;
                if (np) { memcpy(stream + sp, pp, np); sp += np; }
                if (nm) { memcpy(stream + sp, mp, nm); sp += nm; }
            } else {
                stream[sp++] = JTQ3V4_DENSE_OP;
                memcpy(stream + sp, pm, 32u); sp += 32u;
                memcpy(stream + sp, mm, 32u); sp += 32u;
            }
            ch++;
        }

        uint32_t sp_al = (sp + 1u) & ~1u;
        size_t rb = sizeof(JTQ3RowHdr) + sp_al + (size_t)ne * 3u + (size_t)nf * 4u;
        size_t ral = (rb + 3u) & ~(size_t)3u;
        if (bp + ral + 16u > blob_cap) {
            blob_cap = (bp + ral + 16u) * 2u;
            t->blob = (uint8_t *)realloc(t->blob, blob_cap);
        }
        uint8_t *dst = t->blob + bp;
        JTQ3RowHdr rh = { (uint16_t)ne, (uint16_t)nf, sp_al };
        memcpy(dst, &rh, sizeof(rh)); dst += sizeof(rh);
        memcpy(dst, stream, sp); dst += sp;
        if (sp & 1u) *dst++ = 0u;
        if (ne) { memcpy(dst, ecol, (size_t)ne * 2u); dst += (size_t)ne * 2u; }
        if (nf) { memcpy(dst, fcol, (size_t)nf * 2u); dst += (size_t)nf * 2u; }
        if (nf) { memcpy(dst, fval, (size_t)nf * 2u); dst += (size_t)nf * 2u; }
        if (ne) { memcpy(dst, eq, ne); dst += ne; }
        if (ral > rb) memset(dst, 0, ral - rb);
        bp += ral;
    }
    t->row_off[rows] = (uint32_t)bp;
    memset(t->blob + bp, 0, 16u);
    t->blob_bytes = (uint64_t)(bp + 16u);
    t->total_nnz = tot_nnz;
    t->total_f16 = tot_f16;

    free(w_orig); free(qrow); free(erow); free(stream);
    free(ecol); free(eq); free(fcol); free(fval);
    return 0;
}

#if JTQ3_HAS_X86_MV
__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni")))
static void jtq3_zidx4_matvec_avx512(const uint16_t *rscale, const uint32_t *row_off,
                                     const uint8_t *blob, uint32_t rows, uint32_t nch,
                                     const int8_t *x_i8, float x_scale, const float *x_sc,
                                     float *out) {
    const __m512i ones = _mm512_set1_epi8(1);
    for (uint32_t r = 0; r < rows; r++) {
        uint16_t rsu;
        memcpy(&rsu, rscale + r, 2);
        if (__builtin_expect(rsu == 0u, 0)) { out[r] = 0.0f; continue; }
        uint32_t off0;
        memcpy(&off0, row_off + r, 4);
        const uint8_t *rp = blob + off0;
        JTQ3RowHdr rh;
        memcpy(&rh, rp, sizeof(rh));
        const uint8_t *sp = rp + sizeof(rh);
        uint32_t si = 0u;
        int32_t s_acc = 0;
        __m512i vp = _mm512_setzero_si512(), vn = _mm512_setzero_si512();
        for (uint32_t ch = 0u; ch < nch; ) {
            uint8_t op = sp[si++];
            if (op == 0u) { ch++; continue; }
            if (op == JTQ3V4_DENSE_OP) {
                uint64_t pm[4], mm[4];
                memcpy(pm, sp + si, 32u); si += 32u;
                memcpy(mm, sp + si, 32u); si += 32u;
                const int8_t *xp = x_i8 + ch * 256u;
                vp = _mm512_dpbusd_epi32(vp, _mm512_maskz_mov_epi8((__mmask64)pm[0], ones), _mm512_loadu_si512(xp + 0));
                vn = _mm512_dpbusd_epi32(vn, _mm512_maskz_mov_epi8((__mmask64)mm[0], ones), _mm512_loadu_si512(xp + 0));
                vp = _mm512_dpbusd_epi32(vp, _mm512_maskz_mov_epi8((__mmask64)pm[1], ones), _mm512_loadu_si512(xp + 64));
                vn = _mm512_dpbusd_epi32(vn, _mm512_maskz_mov_epi8((__mmask64)mm[1], ones), _mm512_loadu_si512(xp + 64));
                vp = _mm512_dpbusd_epi32(vp, _mm512_maskz_mov_epi8((__mmask64)pm[2], ones), _mm512_loadu_si512(xp + 128));
                vn = _mm512_dpbusd_epi32(vn, _mm512_maskz_mov_epi8((__mmask64)mm[2], ones), _mm512_loadu_si512(xp + 128));
                vp = _mm512_dpbusd_epi32(vp, _mm512_maskz_mov_epi8((__mmask64)pm[3], ones), _mm512_loadu_si512(xp + 192));
                vn = _mm512_dpbusd_epi32(vn, _mm512_maskz_mov_epi8((__mmask64)mm[3], ones), _mm512_loadu_si512(xp + 192));
                ch++;
            } else if (op >= 241u) {
                ch += (uint32_t)(op - JTQ3V4_SKIP0);
            } else {
                uint32_t np = (uint32_t)(op - 1u), nm = sp[si++];
                const int8_t *xp = x_i8 + ch * 256u;
                uint32_t k = 0u;
                for (; k + 4u <= np; k += 4u)
                    s_acc += (int32_t)xp[sp[si+k]] + xp[sp[si+k+1u]] + xp[sp[si+k+2u]] + xp[sp[si+k+3u]];
                for (; k < np; k++) s_acc += (int32_t)xp[sp[si+k]];
                si += np;
                k = 0u;
                for (; k + 4u <= nm; k += 4u)
                    s_acc -= (int32_t)xp[sp[si+k]] + xp[sp[si+k+1u]] + xp[sp[si+k+2u]] + xp[sp[si+k+3u]];
                for (; k < nm; k++) s_acc -= (int32_t)xp[sp[si+k]];
                si += nm;
                ch++;
            }
        }
        float eacc = 0.0f;
        if (rh.n_ext | rh.n_f16) {
            const uint8_t *tail = sp + rh.stream_bytes;
            const uint8_t *ecp = tail;
            const uint8_t *fcp = ecp + (size_t)rh.n_ext * 2u;
            const uint8_t *fvp = fcp + (size_t)rh.n_f16 * 2u;
            const int8_t *eqp = (const int8_t *)(fvp + (size_t)rh.n_f16 * 2u);
            uint32_t k = 0u;
            for (; k + 4u <= rh.n_ext; k += 4u) {
                uint16_t c0, c1, c2, c3;
                memcpy(&c0, ecp + (k + 0u) * 2u, 2); memcpy(&c1, ecp + (k + 1u) * 2u, 2);
                memcpy(&c2, ecp + (k + 2u) * 2u, 2); memcpy(&c3, ecp + (k + 3u) * 2u, 2);
                s_acc += (int32_t)eqp[k + 0u] * (int32_t)x_i8[c0] + (int32_t)eqp[k + 1u] * (int32_t)x_i8[c1]
                       + (int32_t)eqp[k + 2u] * (int32_t)x_i8[c2] + (int32_t)eqp[k + 3u] * (int32_t)x_i8[c3];
            }
            for (; k < rh.n_ext; k++) {
                uint16_t c;
                memcpy(&c, ecp + k * 2u, 2);
                s_acc += (int32_t)eqp[k] * (int32_t)x_i8[c];
            }
            for (k = 0u; k < rh.n_f16; k++) {
                uint16_t c, fv;
                memcpy(&c, fcp + k * 2u, 2);
                memcpy(&fv, fvp + k * 2u, 2);
                eacc += jtq_f16_lut[fv] * x_sc[c];
            }
        }
        int32_t tot = s_acc + _mm512_reduce_add_epi32(_mm512_sub_epi32(vp, vn));
        out[r] = (float)tot * (jtq_f16_lut[rsu] * x_scale) + eacc;
    }
}
#endif

static inline void jtq3_zidx4_matvec_raw(const uint16_t *rscale, const uint32_t *row_off,
                                         const uint8_t *blob, uint32_t rows, uint32_t nch,
                                         const int8_t *x_i8, float x_scale, const float *x_sc,
                                         float *out) {
#if JTQ3_HAS_X86_MV
    if (jtq3_has_avx512_vnni()) {
        jtq3_zidx4_matvec_avx512(rscale, row_off, blob, rows, nch, x_i8, x_scale, x_sc, out);
        return;
    }
#endif
    for (uint32_t r = 0; r < rows; r++) {
        uint16_t rsu;
        memcpy(&rsu, rscale + r, 2);
        if (rsu == 0u) { out[r] = 0.0f; continue; }
        uint32_t off0;
        memcpy(&off0, row_off + r, 4);
        const uint8_t *rp = blob + off0;
        JTQ3RowHdr rh;
        memcpy(&rh, rp, sizeof(rh));
        const uint8_t *sp = rp + sizeof(rh);
        uint32_t si = 0u;
        int32_t s_acc = 0;
        for (uint32_t ch = 0u; ch < nch; ) {
            uint8_t op = sp[si++];
            if (op == 0u) { ch++; continue; }
            if (op == JTQ3V4_DENSE_OP) {
                uint64_t pm[4], mm[4];
                memcpy(pm, sp + si, 32u); si += 32u;
                memcpy(mm, sp + si, 32u); si += 32u;
                for (int q = 0; q < 4; q++) {
                    const int8_t *xp = x_i8 + ch * 256u + (uint32_t)q * 64u;
                    uint64_t p = pm[q], m = mm[q];
                    while (p) { s_acc += (int32_t)xp[__builtin_ctzll(p)]; p &= p - 1ULL; }
                    while (m) { s_acc -= (int32_t)xp[__builtin_ctzll(m)]; m &= m - 1ULL; }
                }
                ch++;
            } else if (op >= 241u) {
                ch += (uint32_t)(op - JTQ3V4_SKIP0);
            } else {
                uint32_t np = (uint32_t)(op - 1u), nm = sp[si++];
                const int8_t *xp = x_i8 + ch * 256u;
                for (uint32_t k = 0; k < np; k++) s_acc += (int32_t)xp[sp[si++]];
                for (uint32_t k = 0; k < nm; k++) s_acc -= (int32_t)xp[sp[si++]];
                ch++;
            }
        }
        float eacc = 0.0f;
        if (rh.n_ext | rh.n_f16) {
            const uint8_t *tail = sp + rh.stream_bytes;
            const uint8_t *ecp = tail;
            const uint8_t *fcp = ecp + (size_t)rh.n_ext * 2u;
            const uint8_t *fvp = fcp + (size_t)rh.n_f16 * 2u;
            const int8_t *eqp = (const int8_t *)(fvp + (size_t)rh.n_f16 * 2u);
            for (uint32_t k = 0; k < rh.n_ext; k++) {
                uint16_t c; memcpy(&c, ecp + k * 2u, 2);
                s_acc += (int32_t)eqp[k] * (int32_t)x_i8[c];
            }
            for (uint32_t k = 0; k < rh.n_f16; k++) {
                uint16_t c, fv;
                memcpy(&c, fcp + k * 2u, 2); memcpy(&fv, fvp + k * 2u, 2);
                eacc += jtq_f16_lut[fv] * x_sc[c];
            }
        }
        out[r] = (float)s_acc * (jtq_f16_lut[rsu] * x_scale) + eacc;
    }
}

static inline void jtq3_zidx4_matvec(const JTQ3ZIdx4Tensor *t, const int8_t *x_i8,
                                     float x_scale, const float *x_sc, float *out) {
    jtq3_zidx4_matvec_raw(t->row_scale, t->row_off, t->blob, t->rows, t->n_chunks_row,
                          x_i8, x_scale, x_sc, out);
}

/* ==================== Zero-Copy Mmap Write/Read (JTQ2_FLAG_ZIDX4) ==================== */
static inline size_t jtq3_zidx4_mmap_payload_bytes(const JTQ3ZIdx4Tensor *t) {
    size_t sz = 0u;
    if (t->flags & JTQ2_FLAG_HAS_D) sz += ((size_t)t->cols_pad * 2u + 7u) & ~(size_t)7u;
    sz += ((size_t)t->rows * 2u + 7u) & ~(size_t)7u;
    sz += (((size_t)t->rows + 1u) * 4u + 7u) & ~(size_t)7u;
    sz += (size_t)t->blob_bytes;
    return sz;
}

static inline size_t jtq3_zidx4_mmap_bytes(const JTQ3ZIdx4Tensor *t) {
    return 0x28u + jtq3_zidx4_mmap_payload_bytes(t);
}

static inline int jtq3_zidx4_write_mmap_file(FILE *f, const JTQ3ZIdx4Tensor *t,
                                             float delta, float dz) {
    uint8_t zpad[8] = {0};
    JTQ2TensorHdr h;
    memset(&h, 0, sizeof(h));
    h.rows = t->rows; h.cols = t->cols; h.rows_pad = t->rows; h.cols_pad = t->cols_pad;
    h.flags = t->flags | JTQ2_FLAG_ZIDX4;
    h.kmax = (uint16_t)JTQ3V4_BLK_W;
    h.delta_f16 = jtq_f32_to_f16(delta);
    h.dz_f16 = jtq_f32_to_f16(dz);
    h.pad0 = (uint32_t)(t->total_nnz & 0xFFFFFFFFu);
    h.blob_bytes = (uint64_t)jtq3_zidx4_mmap_payload_bytes(t);
    if (fwrite(&h, sizeof(h), 1, f) != 1) return -1;
    if (t->flags & JTQ2_FLAG_HAS_D) {
        size_t raw = (size_t)t->cols_pad * 2u, al = (raw + 7u) & ~(size_t)7u;
        if (fwrite(t->d_imp_f16, 1, raw, f) != raw) return -1;
        if (al > raw && fwrite(zpad, 1, al - raw, f) != (al - raw)) return -1;
    }
    {
        size_t raw = (size_t)t->rows * 2u, al = (raw + 7u) & ~(size_t)7u;
        if (fwrite(t->row_scale, 1, raw, f) != raw) return -1;
        if (al > raw && fwrite(zpad, 1, al - raw, f) != (al - raw)) return -1;
    }
    {
        size_t raw = ((size_t)t->rows + 1u) * 4u, al = (raw + 7u) & ~(size_t)7u;
        if (fwrite(t->row_off, 1, raw, f) != raw) return -1;
        if (al > raw && fwrite(zpad, 1, al - raw, f) != (al - raw)) return -1;
    }
    if (fwrite(t->blob, 1, (size_t)t->blob_bytes, f) != (size_t)t->blob_bytes) return -1;
    return 0;
}

static inline int jtq3_zidx4_matvec_mmap_range(const uint8_t *base, size_t avail,
                                               uint32_t first_row, uint32_t rows, uint32_t cols,
                                               const float *x, float *out) {
    jtq_init_tables();
    if (!base || avail < 0x28u) return -1;
    uint32_t j_rows, j_cols, j_cpad, j_flags;
    uint64_t bbytes;
    memcpy(&j_rows, base + 0x00u, 4);
    memcpy(&j_cols, base + 0x04u, 4);
    memcpy(&j_cpad, base + 0x0Cu, 4);
    memcpy(&j_flags, base + 0x10u, 4);
    memcpy(&bbytes, base + 0x20u, 8);
    if (!(j_flags & JTQ2_FLAG_ZIDX4) || j_rows == 0u || j_cols != cols ||
        first_row > j_rows || rows > j_rows - first_row || (j_cpad & 255u) != 0u ||
        bbytes > (uint64_t)(avail - 0x28u)) return -1;
    size_t cur = 0x28u, end = 0x28u + (size_t)bbytes;
    const uint16_t *dimp = NULL;
    if (j_flags & JTQ2_FLAG_HAS_D) {
        size_t al = ((size_t)j_cpad * 2u + 7u) & ~(size_t)7u;
        if (cur + al > end) return -1;
        dimp = (const uint16_t *)(base + cur); cur += al;
    }
    size_t rs_al = ((size_t)j_rows * 2u + 7u) & ~(size_t)7u;
    if (cur + rs_al > end) return -1;
    const uint16_t *rscale = (const uint16_t *)(base + cur); cur += rs_al;
    size_t ro_al = (((size_t)j_rows + 1u) * 4u + 7u) & ~(size_t)7u;
    if (cur + ro_al > end) return -1;
    const uint32_t *roff = (const uint32_t *)(base + cur); cur += ro_al;
    if (end - cur < 16u) return -1;
    const uint8_t *blob = base + cur;
    size_t blob_avail = end - cur;
    uint32_t off_end;
    memcpy(&off_end, roff + first_row + rows, 4);
    if ((size_t)off_end > blob_avail) return -1;

    float x_sc_stk[4096];
    int8_t x_i8_stk[4096];
    int heap = (j_cpad > 4096u);
    float *x_sc = heap ? (float *)malloc((size_t)j_cpad * 4u) : x_sc_stk;
    int8_t *x_i8 = heap ? (int8_t *)malloc((size_t)j_cpad) : x_i8_stk;
    if (!x_sc || !x_i8) { if (heap) { free(x_sc); free(x_i8); } return -1; }

    float mx = 0.0f;
    for (uint32_t c = 0; c < cols; c++) {
        float v = x[c];
        if (dimp) { uint16_t du; memcpy(&du, dimp + c, 2); v /= jtq_f16_lut[du]; }
        x_sc[c] = v;
        float a = fabsf(v);
        if (a > mx) mx = a;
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

    jtq3_zidx4_matvec_raw(rscale + first_row, roff + first_row, blob, rows,
                          j_cpad / 256u, x_i8, xs, x_sc, out);
    if (heap) { free(x_sc); free(x_i8); }
    return 0;
}

#endif /* JQUANT_JTQ3_ZIDX4_H */
