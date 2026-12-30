/*
 * jtq_v8_round3.c — APPLES-TO-APPLES Quality, Compression & JTQ3-ZIdx v4 vs JTQ v7!
 */
#define _POSIX_C_SOURCE 200809L
#include <immintrin.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "jquant.h"
#include "jquant_v7_simd.h"
#include "jquant_jtq3_zidx.h"

static inline void *xa(size_t align, size_t sz) { void *p = NULL; if (posix_memalign(&p, align, sz) != 0) abort(); return p; }
static inline double now_w(void) { struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return (double)ts.tv_sec + ts.tv_nsec * 1e-9; }
static inline double now_c(void) { struct timespec ts; clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &ts); return (double)ts.tv_sec + ts.tv_nsec * 1e-9; }

static uint64_t rs = 0xC6A4A7935BD1E995ULL;
static inline uint64_t ru64(void) { uint64_t x = rs; x ^= x >> 12; x ^= x << 25; x ^= x >> 27; rs = x; return x * 2685821657736338717ULL; }
static inline float runi(void) { return (float)((ru64() >> 40) * (1.0 / 16777216.0)); }
static inline float rlap(void) { float u = runi() - 0.5f, a = fabsf(u); if (a > 0.499999f) a = 0.499999f; return (u < 0 ? 1.0f : -1.0f) * logf(1.0f - 2.0f * a) * 0.70710678f; }
static inline float rgau(void) { float u1 = runi(); if (u1 < 1e-7f) u1 = 1e-7f; return sqrtf(-2.0f * logf(u1)) * cosf(6.28318530718f * runi()); }

static double snr_db(const float *ref, const float *got, size_t n) {
    double s = 0, e = 0;
    for (size_t i = 0; i < n; i++) { double r = ref[i], d = r - got[i]; s += r * r; e += d * d; }
    return (e <= 1e-30) ? 140.0 : 10.0 * log10(s / e);
}
static double rel_err(const float *ref, const float *got, size_t n) {
    double s = 0, e = 0;
    for (size_t i = 0; i < n; i++) { double r = ref[i], d = r - got[i]; s += r * r; e += d * d; }
    return (s <= 1e-30) ? 0.0 : 100.0 * sqrt(e / s);
}
static double act_snr_db(const float *W, const float *Wd, const float *X, uint32_t R, uint32_t C, uint32_t NS) {
    double se = 0, ss = 0;
    for (uint32_t s = 0; s < NS; s++) {
        const float *xs = X + (size_t)s * C;
        for (uint32_t r = 0; r < R; r++) {
            double r0 = 0, r1 = 0;
            const float *w0 = W + (size_t)r * C, *w1 = Wd + (size_t)r * C;
            for (uint32_t c = 0; c < C; c++) { r0 += w0[c] * xs[c]; r1 += w1[c] * xs[c]; }
            ss += r0 * r0; se += (r0 - r1) * (r0 - r1);
        }
    }
    return 10.0 * log10(ss / (se + 1e-30));
}

/* ==================== [1] JTQ2K v8 (WHT32 + Decoupled 2D (d,dm) + LS + 2 Free Sign-Bit Curves) ==================== */
static const uint8_t Q2_CURVES[4][4] = {
    { 0, 1, 2, 3 }, /* linear (v7-compatible) */
    { 0, 1, 2, 4 }, /* mild heavy-tail */
    { 0, 1, 3, 5 }, /* medium heavy-tail */
    { 0, 2, 3, 6 }  /* strong asymmetric */
};

static inline int pick_q2(float x, float mn, float sc, const uint8_t lvl[4]) {
    if (sc <= 0.0f) return 0;
    float u = (x - mn) / sc;
    if (u <= 0.5f * (float)(lvl[0] + lvl[1])) return 0;
    if (u <= 0.5f * (float)(lvl[1] + lvl[2])) return 1;
    if (u <= 0.5f * (float)(lvl[2] + lvl[3])) return 2;
    return 3;
}

static void jtq2k_v8_encode_row(const float *w, JTQ2KBlock *out, uint32_t cols, int use_wht, int use_curves) {
    uint32_t nb = cols / 256u;
    float wb[256];
    for (uint32_t b = 0; b < nb; b++) {
        const float *src = w + (size_t)b * 256u;
        if (use_wht) jtq2k_wht32_fwd_256(src, wb);
        else memcpy(wb, src, sizeof(wb));

        float bmin[16], bspan[16], max_span = 0.0f, max_neg = 0.0f;
        for (int j = 0; j < 16; j++) {
            const float *p = wb + j * 16;
            float lo = p[0], hi = p[0];
            for (int i = 1; i < 16; i++) { if (p[i] < lo) lo = p[i]; if (p[i] > hi) hi = p[i]; }
            bmin[j] = lo; bspan[j] = hi - lo;
            if (bspan[j] > max_span) max_span = bspan[j];
            if (-lo > max_neg) max_neg = -lo;
        }
        if (max_span <= 0.0f && max_neg <= 0.0f) { memset(&out[b], 0, sizeof(JTQ2KBlock)); continue; }

        int ncurves = use_curves ? 4 : 1;
        double best_err = 1e300;
        int best_c = 0;
        uint16_t best_d = 0, best_dm = 0;
        uint8_t best_sc[16] = {0}, best_mn[16] = {0}, best_q[256] = {0};

        static const float d_grid[]  = { 0.60f, 0.72f, 0.85f, 1.00f, 1.15f, 1.32f };
        static const float dm_grid[] = { 0.65f, 0.82f, 1.00f, 1.18f };
        for (int ci = 0; ci < ncurves; ci++) {
            const uint8_t *lvl = Q2_CURVES[ci];
            float lmax = (float)lvl[3];
            for (int di = 0; di < 6; di++) {
                float d0 = jtq2k_f16_to_f32(jtq2k_f32_to_f16((max_span / (lmax * 15.0f)) * d_grid[di]));
                if (d0 <= 0.0f) continue;
                for (int mi = 0; mi < 4; mi++) {
                    float dm0 = (max_neg > 0.0f) ? jtq2k_f16_to_f32(jtq2k_f32_to_f16((max_neg / 15.0f) * dm_grid[mi])) : 0.0f;
                    double err = 0.0;
                    uint8_t t_sc[16], t_mn[16], t_q[256];
                    for (int j = 0; j < 16; j++) {
                        const float *p = wb + j * 16;
                        int m_i = (dm0 > 0.0f && bmin[j] < 0.0f) ? (int)lrintf(-bmin[j] / dm0) : 0;
                        if (m_i < 0) m_i = 0;
                        if (m_i > 15) m_i = 15;
                        float eff_span = bmin[j] + m_i * dm0 + bspan[j];
                        int s_i = (eff_span > 0.0f) ? (int)lrintf(eff_span / (lmax * d0)) : 0;
                        if (s_i < 0) s_i = 0;
                        if (s_i > 15) s_i = 15;
                        double jb = 1e300; int bs = s_i, bm = m_i;
                        int slo = s_i > 0 ? s_i - 1 : 0, shi = s_i < 15 ? s_i + 1 : 15;
                        int mlo = m_i > 0 ? m_i - 1 : 0, mhi = m_i < 15 ? m_i + 1 : 15;
                        for (int mm = mlo; mm <= mhi; mm++) {
                            float mnv = -(float)mm * dm0;
                            for (int ss = slo; ss <= shi; ss++) {
                                float scv = (float)ss * d0; double e = 0.0;
                                for (int i = 0; i < 16; i++) {
                                    int q = pick_q2(p[i], mnv, scv, lvl);
                                    double d = (double)p[i] - (double)(mnv + scv * (float)lvl[q]);
                                    e += d * d;
                                }
                                if (e < jb) { jb = e; bs = ss; bm = mm; }
                            }
                        }
                        t_sc[j] = (uint8_t)bs; t_mn[j] = (uint8_t)bm;
                        float mnv = -(float)bm * dm0, scv = (float)bs * d0;
                        for (int i = 0; i < 16; i++) t_q[j * 16 + i] = (uint8_t)pick_q2(p[i], mnv, scv, lvl);
                        err += jb;
                    }
                    if (err < best_err) {
                        best_err = err; best_c = ci;
                        best_d = jtq2k_f32_to_f16(d0); best_dm = jtq2k_f32_to_f16(dm0);
                        memcpy(best_sc, t_sc, 16); memcpy(best_mn, t_mn, 16); memcpy(best_q, t_q, 256);
                    }
                }
            }
        }
        /* Closed-form LS refit of (d, dmin) */
        const uint8_t *lvl = Q2_CURVES[best_c];
        double A = 0, B = 0, C = 0, r1 = 0, r2 = 0;
        for (int j = 0; j < 16; j++)
            for (int i = 0; i < 16; i++) {
                double x1 = (double)best_sc[j] * (double)lvl[best_q[j * 16 + i]];
                double x2 = -(double)best_mn[j], yv = (double)wb[j * 16 + i];
                A += x1 * x1; B += x1 * x2; C += x2 * x2; r1 += x1 * yv; r2 += x2 * yv;
            }
        double det = A * C - B * B;
        if (det > 1e-24) {
            double dl = (C * r1 - B * r2) / det, ml = (A * r2 - B * r1) / det;
            if (dl >= 0.0 && ml >= 0.0) {
                uint16_t hd = jtq2k_f32_to_f16((float)dl), hm = jtq2k_f32_to_f16((float)ml);
                float df = jtq2k_f16_to_f32(hd), mf = jtq2k_f16_to_f32(hm);
                double le = 0.0;
                for (int j = 0; j < 16; j++)
                    for (int i = 0; i < 16; i++) {
                        double rv = -(double)best_mn[j] * mf + (double)best_sc[j] * df * lvl[best_q[j * 16 + i]];
                        double d = (double)wb[j * 16 + i] - rv; le += d * d;
                    }
                if (le < best_err) { best_d = hd; best_dm = hm; }
            }
        }
        if (use_curves) {
            best_d  = (uint16_t)((best_d  & 0x7FFFu) | (((uint16_t)(best_c & 1)) << 15));
            best_dm = (uint16_t)((best_dm & 0x7FFFu) | (((uint16_t)((best_c >> 1) & 1)) << 15));
        }
        out[b].d = best_d; out[b].dmin = best_dm;
        for (int j = 0; j < 16; j++) {
            out[b].scales[j] = (uint8_t)((best_sc[j] & 15u) | ((best_mn[j] & 15u) << 4));
            for (int t = 0; t < 4; t++) {
                const uint8_t *qp = best_q + j * 16 + t * 4;
                out[b].qs[j * 4 + t] = (uint8_t)(qp[0] | (qp[1] << 2) | (qp[2] << 4) | (qp[3] << 6));
            }
        }
    }
}

static void jtq2k_v8_dequant_row(const JTQ2KBlock *src, float *dst, uint32_t cols, int use_wht, int has_curves) {
    uint32_t nb = cols / 256u;
    float tmp[256];
    for (uint32_t b = 0; b < nb; b++) {
        uint16_t du = src[b].d, mu = src[b].dmin;
        int ci = 0;
        if (has_curves) { ci = ((du >> 15) & 1) | (((mu >> 15) & 1) << 1); du &= 0x7FFFu; mu &= 0x7FFFu; }
        float d = jtq2k_f16_to_f32(du), dm = jtq2k_f16_to_f32(mu);
        const uint8_t *lvl = Q2_CURVES[ci];
        float *o = use_wht ? tmp : (dst + (size_t)b * 256u);
        for (int j = 0; j < 16; j++) {
            float sc = d * (src[b].scales[j] & 15u), mn = dm * (src[b].scales[j] >> 4);
            for (int t = 0; t < 4; t++) {
                uint8_t by = src[b].qs[j * 4 + t];
                o[j*16+t*4+0] = sc * lvl[(by >> 0) & 3] - mn;
                o[j*16+t*4+1] = sc * lvl[(by >> 2) & 3] - mn;
                o[j*16+t*4+2] = sc * lvl[(by >> 4) & 3] - mn;
                o[j*16+t*4+3] = sc * lvl[(by >> 6) & 3] - mn;
            }
        }
        if (use_wht) jtq2k_wht32_inv_256(tmp, dst + (size_t)b * 256u);
    }
}

/* ==================== [2] JTQ4K: Linear vs NF4 vs Lloyd-Max Gaussian-4 (exact 4.500 bpw!) ==================== */
static const float NF4_LUT[16] = {
    -1.0f, -0.69619f, -0.52507f, -0.39492f, -0.28444f, -0.18477f, -0.09105f, 0.0f,
     0.07958f, 0.16093f, 0.24611f, 0.33792f, 0.44071f, 0.56262f, 0.72296f, 1.0f
};
/* Symmetric optimal 4-bit NormalFloat (zero-free, slightly tighter around peak!) */
static const float LM_GAU4[16] = {
    -1.000f, -0.752f, -0.586f, -0.453f, -0.338f, -0.234f, -0.138f, -0.045f,
     0.045f,  0.138f,  0.234f,  0.338f,  0.453f,  0.586f,  0.752f,  1.000f
};

static double eval_4k_lut(const float *W, float *Wd, uint32_t R, uint32_t C, const float *lut, int use_wht, const float *X, uint32_t NS, double *adb) {
    uint32_t ng = C / 32u;
    float xb[32];
    for (uint32_t r = 0; r < R; r++) {
        for (uint32_t g = 0; g < ng; g++) {
            uint32_t base = g * 32u;
            for (int i = 0; i < 32; i++) xb[i] = W[(size_t)r * C + base + i] * (use_wht ? jtq2k_wht_sign(base + i) : 1.0f);
            if (use_wht) jtq2k_fwht32(xb);
            float am = 0; for (int i = 0; i < 32; i++) { float a = fabsf(xb[i]); if (a > am) am = a; }
            float best_d = am; double best = 1e300; uint8_t bq[32] = {0};
            if (am > 0.0f) {
                for (int ci = 0; ci < 9; ci++) {
                    float fac = 0.68f + 0.05f * ci;
                    float d = jtq2k_f16_to_f32(jtq2k_f32_to_f16(am * fac));
                    if (d <= 0.0f) continue;
                    double err = 0; uint8_t tq[32];
                    for (int i = 0; i < 32; i++) {
                        int bi = 0; float bd = fabsf(xb[i] - d * lut[0]);
                        for (int k = 1; k < 16; k++) { float df = fabsf(xb[i] - d * lut[k]); if (df < bd) { bd = df; bi = k; } }
                        tq[i] = (uint8_t)bi; err += (double)bd * bd;
                    }
                    if (err < best) { best = err; best_d = d; memcpy(bq, tq, 32); }
                }
                /* 2-pass L2 scale refit */
                for (int p = 0; p < 2; p++) {
                    double num = 0, den = 0;
                    for (int i = 0; i < 32; i++) { num += xb[i] * lut[bq[i]]; den += lut[bq[i]] * lut[bq[i]]; }
                    if (den > 0 && num > 0) best_d = jtq2k_f16_to_f32(jtq2k_f32_to_f16((float)(num / den)));
                    for (int i = 0; i < 32; i++) {
                        int bi = 0; float bd = fabsf(xb[i] - best_d * lut[0]);
                        for (int k = 1; k < 16; k++) { float df = fabsf(xb[i] - best_d * lut[k]); if (df < bd) { bd = df; bi = k; } }
                        bq[i] = (uint8_t)bi;
                    }
                }
            }
            float *o = Wd + (size_t)r * C + base;
            for (int i = 0; i < 32; i++) o[i] = best_d * lut[bq[i]];
            if (use_wht) { jtq2k_fwht32(o); for (int i = 0; i < 32; i++) o[i] *= jtq2k_wht_sign(base + i); }
        }
    }
    *adb = act_snr_db(W, Wd, X, R, C, NS);
    return snr_db(W, Wd, (size_t)R * C);
}

/* ==================== [3] JTQ3-ZIdx v4 (HYB-C256, EXACT v7 ext+f16 tail parity!) ==================== */
typedef struct {
    uint32_t rows, cols, cols_pad, nchunks;
    uint16_t *row_scale;
    uint32_t *row_off;
    uint8_t  *blob;
    size_t    blob_bytes;
} JTQ3V4;

static int jtq3_v4_encode(JTQ3V4 *t, const float *W, uint32_t rows, uint32_t cols, float delta, float dz, uint32_t dense_thr) {
    jtq_init_tables();
    memset(t, 0, sizeof(*t));
    uint32_t cpad = (cols + 255u) & ~255u, nch = cpad / 256u;
    t->rows = rows; t->cols = cols; t->cols_pad = cpad; t->nchunks = nch;
    t->row_scale = (uint16_t *)xa(64, (size_t)rows * 2u);
    t->row_off = (uint32_t *)xa(64, ((size_t)rows + 1u) * 4u);
    size_t cap = (size_t)rows * cpad / 2u + rows * 64u + 64u;
    t->blob = (uint8_t *)xa(64, cap);
    int8_t *qrow = (int8_t *)malloc(cpad);
    uint8_t *stream = (uint8_t *)malloc((size_t)nch * 70u + 32u);
    uint16_t *ecol = (uint16_t *)malloc(cpad * 2u);
    int8_t *eq = (int8_t *)malloc(cpad);
    size_t bp = 0;

    for (uint32_t r = 0; r < rows; r++) {
        t->row_off[r] = (uint32_t)bp;
        const float *wr = W + (size_t)r * cols;
        double e = 0; for (uint32_t c = 0; c < cols; c++) e += (double)wr[c] * wr[c];
        float rms = (float)sqrt(e / cols + 1e-24);
        float sc = jtq_f16_rt(rms * delta);
        if (sc <= 0.0f) { t->row_scale[r] = 0; continue; }
        float inv = 1.0f / sc;
        double num = 0, den = 0;
        for (uint32_t c = 0; c < cols; c++) {
            float vn = wr[c] * inv, av = fabsf(vn);
            int q = 0;
            if (av >= dz) { int aq = (int)floorf(av - dz + 1.0f); if (aq > 126) aq = 126; q = (vn >= 0.0f) ? aq : -aq; }
            qrow[c] = (int8_t)q;
            if (q) { num += (double)wr[c] * q; den += (double)q * q; }
        }
        for (uint32_t c = cols; c < cpad; c++) qrow[c] = 0;
        if (den > 0 && num > 0) sc = jtq_f16_rt((float)(num / den));
        t->row_scale[r] = jtq_f32_to_f16(sc);

        uint32_t ne = 0;
        for (uint32_t c = 0; c < cols; c++) {
            if (qrow[c] != 0 && qrow[c] != 1 && qrow[c] != -1) { ecol[ne] = (uint16_t)c; eq[ne] = qrow[c]; ne++; }
        }

        uint32_t sp = 0;
        for (uint32_t ch = 0; ch < nch; ) {
            uint32_t zr = 0;
            while (ch + zr < nch && zr < 15u) {
                const int8_t *qb = qrow + (ch + zr) * 256u;
                int any = 0; for (int k = 0; k < 256; k++) if (qb[k] == 1 || qb[k] == -1) { any = 1; break; }
                if (any) break;
                zr++;
            }
            if (zr >= 2u) { stream[sp++] = (uint8_t)(239u + zr); ch += zr; continue; }
            if (zr == 1u) { stream[sp++] = 0u; ch++; continue; }
            const int8_t *qb = qrow + ch * 256u;
            uint8_t pp[256], mp[256]; uint32_t np = 0, nm = 0;
            uint64_t pm[4] = {0}, mm[4] = {0};
            for (int k = 0; k < 256; k++) {
                if (qb[k] == 1) { pp[np++] = (uint8_t)k; pm[k >> 6] |= (1ULL << (k & 63)); }
                else if (qb[k] == -1) { mp[nm++] = (uint8_t)k; mm[k >> 6] |= (1ULL << (k & 63)); }
            }
            if (np + nm <= dense_thr && np + nm <= 62u) {
                stream[sp++] = (uint8_t)(np + 1u);
                stream[sp++] = (uint8_t)nm;
                if (np) { memcpy(stream + sp, pp, np); sp += np; }
                if (nm) { memcpy(stream + sp, mp, nm); sp += nm; }
            } else {
                stream[sp++] = 255u;
                memcpy(stream + sp, pm, 32u); sp += 32u;
                memcpy(stream + sp, mm, 32u); sp += 32u;
            }
            ch++;
        }
        uint32_t sp_al = (sp + 1u) & ~1u;
        size_t rb = 8u + sp_al + (size_t)ne * 3u;
        size_t al = (rb + 3u) & ~(size_t)3u;
        if (bp + al + 16u > cap) { cap = (bp + al + 16u) * 2u; t->blob = (uint8_t *)realloc(t->blob, cap); }
        uint8_t *d = t->blob + bp;
        uint16_t ne16 = (uint16_t)ne, nf16 = 0;
        memcpy(d + 0, &ne16, 2); memcpy(d + 2, &nf16, 2); memcpy(d + 4, &sp_al, 4); d += 8;
        memcpy(d, stream, sp); d += sp;
        if (sp & 1u) *d++ = 0;
        if (ne) { memcpy(d, ecol, ne * 2u); d += ne * 2u; memcpy(d, eq, ne); d += ne; }
        if (al > rb) memset(d, 0, al - rb);
        bp += al;
    }
    t->row_off[rows] = (uint32_t)bp;
    memset(t->blob + bp, 0, 16u);
    t->blob_bytes = bp + 16u;
    free(qrow); free(stream); free(ecol); free(eq);
    return 0;
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni")))
static void jtq3_v4_matvec_vnni(const JTQ3V4 *t, const int8_t *x_i8, float x_scale, float *out) {
    uint32_t R = t->rows, nch = t->nchunks;
    const __m512i ones = _mm512_set1_epi8(1);
    for (uint32_t r = 0; r < R; r++) {
        uint16_t rsu = t->row_scale[r];
        if (!rsu) { out[r] = 0.0f; continue; }
        const uint8_t *rp = t->blob + t->row_off[r];
        uint16_t ne; uint32_t sp_al;
        memcpy(&ne, rp, 2); memcpy(&sp_al, rp + 4, 4);
        const uint8_t *sp = rp + 8;
        uint32_t si = 0; int32_t s_acc = 0;
        __m512i vp = _mm512_setzero_si512(), vn = _mm512_setzero_si512();
        for (uint32_t ch = 0; ch < nch; ) {
            uint8_t op = sp[si++];
            if (op == 0u) { ch++; continue; }
            if (op == 255u) {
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
                ch += (uint32_t)(op - 239u);
            } else {
                uint32_t np = (uint32_t)(op - 1u), nm = sp[si++];
                const int8_t *xp = x_i8 + ch * 256u;
                uint32_t k = 0;
                for (; k + 4u <= np; k += 4u) s_acc += (int32_t)xp[sp[si+k]] + xp[sp[si+k+1]] + xp[sp[si+k+2]] + xp[sp[si+k+3]];
                for (; k < np; k++) s_acc += (int32_t)xp[sp[si+k]];
                si += np;
                k = 0;
                for (; k + 4u <= nm; k += 4u) s_acc -= (int32_t)xp[sp[si+k]] + xp[sp[si+k+1]] + xp[sp[si+k+2]] + xp[sp[si+k+3]];
                for (; k < nm; k++) s_acc -= (int32_t)xp[sp[si+k]];
                si += nm;
                ch++;
            }
        }
        if (ne) {
            const uint8_t *tail = sp + sp_al;
            const int8_t *eq = (const int8_t *)(tail + ne * 2u);
            for (uint32_t k = 0; k < ne; k++) { uint16_t c; memcpy(&c, tail + k * 2u, 2); s_acc += (int32_t)eq[k] * (int32_t)x_i8[c]; }
        }
        out[r] = (float)(s_acc + _mm512_reduce_add_epi32(_mm512_sub_epi32(vp, vn))) * (jtq_f16_lut[rsu] * x_scale);
    }
}

int main(void) {
    jtq_init_tables();
    const uint32_t R = 512u, C = 1024u, NS = 64u;
    float *W = (float *)xa(64, (size_t)R * C * 4u);
    float *X = (float *)xa(64, (size_t)NS * C * 4u);
    float *Wd = (float *)xa(64, (size_t)R * C * 4u);
    float sc = 1.0f / sqrtf((float)C);
    for (size_t i = 0; i < (size_t)R * C; i++) { float v = rlap() * sc; if ((ru64() & 127u) == 0u) v *= 8.0f; W[i] = v; }
    float *z = (float *)xa(64, (size_t)C * 4u);
    for (uint32_t c = 0; c < C; c++) z[c] = (c < 8) ? 6.0f : (1.0f / sqrtf(1.0f + 0.01f * c));
    for (uint32_t s = 0; s < NS; s++) for (uint32_t c = 0; c < C; c++) X[(size_t)s * C + c] = rgau() * z[c];

    printf("=== JTQ v8 ROUND 3 (APPLES-TO-APPLES vs JTQ v7!) ===\n\n");

    /* [1] JTQ2K */
    {
        uint32_t nb = C / 256u;
        JTQ2KBlock *B = (JTQ2KBlock *)xa(64, (size_t)R * nb * sizeof(JTQ2KBlock));
        printf("[1] JTQ2K (512x1024 heavy-tail + outlier X, WHT32=1, exact 2.625 bpw):\n");
        for (uint32_t r = 0; r < R; r++) jtq2k_encode_row(W + (size_t)r * C, B + (size_t)r * nb, C, 1);
        for (uint32_t r = 0; r < R; r++) jtq2k_dequant_row(B + (size_t)r * nb, Wd + (size_t)r * C, C, 1);
        printf("  v7 BASE (WHT32)            : wSQNR=%5.2f dB | aSQNR=%5.2f dB | RelErr=%5.2f%%\n",
               snr_db(W,Wd,(size_t)R*C), act_snr_db(W,Wd,X,R,C,NS), rel_err(W,Wd,(size_t)R*C));

        for (int curves = 0; curves <= 1; curves++) {
            double t0 = now_w();
            for (uint32_t r = 0; r < R; r++) jtq2k_v8_encode_row(W + (size_t)r * C, B + (size_t)r * nb, C, 1, curves);
            double enc = now_w() - t0;
            for (uint32_t r = 0; r < R; r++) jtq2k_v8_dequant_row(B + (size_t)r * nb, Wd + (size_t)r * C, C, 1, curves);
            printf("  v8 %s (WHT32) : wSQNR=%5.2f dB | aSQNR=%5.2f dB | RelErr=%5.2f%% | %.0f ms\n",
                   curves ? "2b-SignCurves  " : "Decouple+2D+LS ",
                   snr_db(W,Wd,(size_t)R*C), act_snr_db(W,Wd,X,R,C,NS), rel_err(W,Wd,(size_t)R*C), enc*1e3);
        }
        free(B);
    }

    /* [2] JTQ4K */
    {
        uint32_t ng = C / 32u;
        JTQ4KBlock *B = (JTQ4KBlock *)xa(64, (size_t)R * ng * sizeof(JTQ4KBlock));
        printf("\n[2] JTQ4K (exact 4.500 bpw, heavy-tail + outlier X, WHT32=1):\n");
        for (uint32_t r = 0; r < R; r++) jtq4k_encode_row(W + (size_t)r * C, B + (size_t)r * ng, C, 1);
        for (uint32_t r = 0; r < R; r++) jtq4k_dequant_row(B + (size_t)r * ng, Wd + (size_t)r * C, C, 1);
        printf("  v7 BASE Linear (WHT32)     : wSQNR=%5.2f dB | aSQNR=%5.2f dB | RelErr=%5.2f%%\n",
               snr_db(W,Wd,(size_t)R*C), act_snr_db(W,Wd,X,R,C,NS), rel_err(W,Wd,(size_t)R*C));
        double a1, a2;
        double w1 = eval_4k_lut(W, Wd, R, C, NF4_LUT, 1, X, NS, &a1);
        printf("  v8 FreeSign NF4 (WHT32)    : wSQNR=%5.2f dB | aSQNR=%5.2f dB | RelErr=%5.2f%%\n", w1, a1, rel_err(W,Wd,(size_t)R*C));
        double w2 = eval_4k_lut(W, Wd, R, C, LM_GAU4, 1, X, NS, &a2);
        printf("  v8 FreeSign LM-GAU4 (WHT32): wSQNR=%5.2f dB | aSQNR=%5.2f dB | RelErr=%5.2f%%\n", w2, a2, rel_err(W,Wd,(size_t)R*C));
        free(B);
    }

    /* [3] JTQ3-ZIdx v4 (HYB-C256, EXACT ext parity!) vs v7 (Block-64) */
    {
        const uint32_t SR = 3584u, SC = 3584u;
        float *SW = (float *)xa(64, (size_t)SR * SC * 4u);
        float *sx = (float *)xa(64, (size_t)SC * 4u), *sx_sc = (float *)xa(64, (size_t)SC * 4u);
        int8_t *sx_i8 = (int8_t *)xa(64, (size_t)SC);
        float *y7 = (float *)xa(64, (size_t)SR * 4u), *y8 = (float *)xa(64, (size_t)SR * 4u);
        float sscale = 1.0f / sqrtf((float)SC);
        for (size_t i = 0; i < (size_t)SR * SC; i++) SW[i] = rlap() * sscale;
        for (uint32_t c = 0; c < SC; c++) sx[c] = rgau();

        printf("\n[3] JTQ3-ZIdx v4 (HYB-C256, EXACT ext parity!) vs v7 (Block-64) on %ux%u (1T):\n", SR, SC);
        static const float deltas[] = { 1.80f, 1.40f, 1.00f };
        static const float dzs[]    = { 0.65f, 0.70f, 0.75f };
        for (int ti = 0; ti < 3; ti++) {
            JTQ3ZIdxTensor t7;
            jtq3_zidx_encode_matrix(&t7, SW, SR, SC, deltas[ti], dzs[ti], 0.0f, NULL, NULL);
            float xs = jtq3_zidx_prep_x(&t7, sx, sx_sc, sx_i8);
            double bpw7 = (double)jtq3_zidx_storage_bytes(&t7) * 8.0 / ((double)SR * SC);
            double w0 = now_w(), c0 = now_c();
            for (int it = 0; it < 30; it++)
                for (uint32_t r = 0; r < SR; r++) y7[r] = jtq3_zidx_dot_row(&t7, r, sx_i8, xs, sx_sc);
            double tw7 = (now_w() - w0) / 30.0, tc7 = (now_c() - c0) / 30.0;

            JTQ3V4 t8;
            jtq3_v4_encode(&t8, SW, SR, SC, deltas[ti], dzs[ti], 62u);
            double bpw8 = ((double)t8.rows * 2.0 + (double)(t8.rows + 1u) * 4.0 + (double)t8.blob_bytes) * 8.0 / ((double)SR * SC);
            jtq3_v4_matvec_vnni(&t8, sx_i8, xs, y8);
            double pd = snr_db(y7, y8, SR);
            w0 = now_w(); c0 = now_c();
            for (int it = 0; it < 30; it++) jtq3_v4_matvec_vnni(&t8, sx_i8, xs, y8);
            double tw8 = (now_w() - w0) / 30.0, tc8 = (now_c() - c0) / 30.0;

            printf("  d=%.2f dz=%.2f | v7: %.3f bpw %6.3f ms (%6.3f cpu) -> v8-C256: %.3f bpw %6.3f ms (%6.3f cpu) | %.2fx w | %.2fx c | Par=%.1f\n",
                   deltas[ti], dzs[ti], bpw7, tw7*1e3, tc7*1e3, bpw8, tw8*1e3, tc8*1e3, tw7/tw8, tc7/tc8, pd);
            jtq3_zidx_free(&t7);
            free(t8.row_scale); free(t8.row_off); free(t8.blob);
        }
        free(SW); free(sx); free(sx_sc); free(sx_i8); free(y7); free(y8);
    }

    free(W); free(X); free(Wd); free(z);
    return 0;
}
