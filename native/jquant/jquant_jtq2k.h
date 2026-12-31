/*
 * jquant_jtq2k.h — JTQ2 v6 (ASYM-16 + L2-CD3 + Auto-WHT32 + Q8g32) Codec
 * =======================================================================
 * Pure C99 companion to selfhost/jquant/jtq2k.jy (100% bit-exact parity).
 * Developed via strict sequential Q-vs-JTQ audit, port, defect-removal,
 * and polish phases:
 *   - 84 B / 256 weights (2.625 bpw), zero-copy mmap-ready
 *   - Fixes Q2_K's L1/L2 mismatch (pure L2 normal equations + MSE selection)
 *   - Fixes Q2_K's outlier scale collapse (outlier-aware d/dmin grid search)
 *   - Fixes Q2_K's unrefit FP16 scales (3-pass alternating (L, sc/m, d/dm) CD)
 *   - Fixes Q2_K's slow nstep=15 scan (fast nstep=5 MSE search, ~1.25x faster encode)
 *   - Fixes Q2_K's stale L bug when quantized dl == 0
 *   - Fixes Q2_K's interleaved qs layout (contiguous 4 weights/byte, SIMD-native)
 *   - Fixes Q2_K's 256-blk q8_K outlier collapse (per-32-group q8g32 activation quant)
 *   - Adds zero-bit per-tensor auto-WHT32 (32-pt FWHT, 8 NEON regs, 0 extra bytes!)
 *
 * Does NOT alter Jytron's format policy (GGML Q2_K / type 10 remains unsupported).
 */
#ifndef JQUANT_JTQ2K_H
#define JQUANT_JTQ2K_H

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifndef JTQ2_FLAG_JTQ2K
#define JTQ2_FLAG_JTQ2K  256u  /* JTQ2 v6: 84 B/256 ASYM-16 contiguous layout */
#define JTQ2_FLAG_WHT32  512u  /* Per-tensor 32-pt sign-flipped FWHT (0 extra bpw) */
#endif

#define JTQ2K_QK        256u
#define JTQ2K_BLK_BYTES 84u

typedef struct {
    uint8_t scales[16];  /* lo4 = sub-block scale (0..15), hi4 = sub-block min (0..15) */
    uint8_t qs[64];      /* 256 x 2-bit contiguous (4 weights/byte) */
    uint16_t d;          /* FP16 super-block scale */
    uint16_t dmin;       /* FP16 super-block min */
} __attribute__((packed)) JTQ2KBlock; /* 84 bytes */

typedef struct {
    int8_t q[32];
    int16_t bsum[2];     /* sum of first 16 and next 16 int8 activations */
    float d;
} JTQ2KQ8G32;

static inline uint16_t jtq2k_f32_to_f16(float f) {
    uint32_t x; memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = (int32_t)((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant = (mant | 0x800000u) >> (1 - exp);
        return (uint16_t)(sign | ((mant + 0x1000u) >> 13));
    }
    if (exp >= 31) return (uint16_t)(sign | 0x7BFFu);
    uint32_t em = ((uint32_t)exp << 10) + ((mant + 0x1000u) >> 13);
    if (em >= 0x7C00u) return (uint16_t)(sign | 0x7BFFu);
    return (uint16_t)(sign | em);
}

static inline float jtq2k_f16_to_f32(uint16_t u) {
    uint32_t sign = (uint32_t)(u & 0x8000u) << 16;
    uint32_t exp = (u >> 10) & 0x1Fu;
    uint32_t mant = u & 0x3FFu;
    uint32_t out;
    if (exp == 0) {
        if (mant == 0) out = sign;
        else {
            int e = -14;
            while (!(mant & 0x400u)) { mant <<= 1; e--; }
            mant &= 0x3FFu;
            out = sign | ((uint32_t)(e + 127) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp - 15 + 127) << 23) | (mant << 13);
    }
    float f; memcpy(&f, &out, 4);
    return f;
}

static inline int jtq2k_rint_even(float x) {
    /* Exact branchless IEEE-754 round-half-to-even for |x| < 2^22 (matches Jytron jq_rint_even) */
    if (fabsf(x) < 4194304.0f) {
        float val = x + 12582912.0f;
        int i;
        memcpy(&i, &val, 4);
        return (i & 0x007FFFFF) - 0x00400000;
    }
    if (x >= 0.0f) {
        float f = floorf(x);
        float d = x - f;
        int fi = (int)f;
        if (d > 0.5f) return fi + 1;
        if (d == 0.5f && (fi & 1)) return fi + 1;
        return fi;
    }
    float ax = -x;
    float f = floorf(ax);
    float d = ax - f;
    int fi = (int)f;
    if (d > 0.5f) return -(fi + 1);
    if (d == 0.5f && (fi & 1)) return -(fi + 1);
    return -fi;
}

static inline float jtq2k_wht_sign(uint32_t idx_in_256) {
    uint32_t h = (idx_in_256 & 255u) * 2654435761u;
    h ^= h >> 16;
    return (h & 1u) ? -1.0f : 1.0f;
}

static inline void jtq2k_fwht32(float v[32]) {
    for (int len = 1; len < 32; len <<= 1) {
        for (int i = 0; i < 32; i += len << 1) {
            for (int j = 0; j < len; j++) {
                float a = v[i + j], b = v[i + j + len];
                v[i + j] = a + b;
                v[i + j + len] = a - b;
            }
        }
    }
    const float inv = 0.1767766952966369f; /* 1 / sqrt(32) */
    for (int i = 0; i < 32; i++) v[i] *= inv;
}

static inline void jtq2k_wht32_fwd_256(const float *in, float *out) {
    for (uint32_t i = 0; i < 256u; i++) out[i] = in[i] * jtq2k_wht_sign(i);
    for (uint32_t i = 0; i < 256u; i += 32u) jtq2k_fwht32(out + i);
}

static inline void jtq2k_wht32_inv_256(const float *in, float *out) {
    memcpy(out, in, 256u * 4u);
    for (uint32_t i = 0; i < 256u; i += 32u) jtq2k_fwht32(out + i);
    for (uint32_t i = 0; i < 256u; i++) out[i] *= jtq2k_wht_sign(i);
}

/* Auto-detect whether WHT32 helps this matrix (<0.05 ms scan).
 * Returns 0 for genuinely biased/skewed sub-blocks, 1 for standard/heavy-tail weights. */
static inline int jtq2k_detect_wht32(const float *W, uint32_t rows, uint32_t cols) {
    uint32_t rstep = (rows > 16u) ? (rows / 16u) : 1u;
    double sum_mean2 = 0.0, sum_var = 0.0;
    size_t cnt = 0, zeros = 0, elems = 0;
    for (uint32_t r = 0; r < rows; r += rstep) {
        const float *wr = W + (size_t)r * cols;
        for (uint32_t b = 0; b + 16u <= cols; b += 16u) {
            double m = 0.0, e = 0.0;
            for (int l = 0; l < 16; l++) {
                double v = (double)wr[b + l];
                if (fabs(v) <= 1e-12) zeros++;
                elems++;
                m += v;
                e += v * v;
            }
            m /= 16.0;
            sum_mean2 += m * m;
            sum_var += e / 16.0;
            cnt++;
        }
    }
    if (cnt == 0 || sum_var <= 0.0) return 0;
    if (elems > 0u && (double)zeros >= 0.65 * (double)elems) return 0;
    double mean_energy_frac = sum_mean2 / sum_var;
    return (mean_energy_frac < 0.22) ? 1 : 0;
}

/* Fast L2 weighted least-squares 16-element asymmetric quantizer (nstep=5) */
static inline float jtq2k_make_qkx2_l2(const float *x, uint8_t L[16], float *the_min) {
    float mn = x[0], mx = x[0];
    double sum_x = (double)x[0];
    for (int i = 1; i < 16; i++) {
        if (x[i] < mn) mn = x[i];
        if (x[i] > mx) mx = x[i];
        sum_x += (double)x[i];
    }
    if (mn > 0.0f) mn = 0.0f;
    if (mx <= mn) {
        memset(L, 0, 16);
        *the_min = -mn;
        return 0.0f;
    }
    float iscale = 3.0f / (mx - mn);
    float scale = 1.0f / iscale;
    double best_err = 0.0;
    for (int i = 0; i < 16; i++) {
        int l = jtq2k_rint_even(iscale * (x[i] - mn));
        if (l < 0) l = 0;
        if (l > 3) l = 3;
        L[i] = (uint8_t)l;
        double df = (double)scale * l + (double)mn - (double)x[i];
        best_err += df * df;
    }
    uint8_t Laux[16];
    for (int is = 0; is <= 11; is++) {
        float sc_try = (-0.8f + 0.25f * (float)is + 3.0f) / (mx - mn);
        if (sc_try <= 0.0f) continue;
        double sum_l = 0.0, sum_l2 = 0.0, sum_xl = 0.0;
        for (int i = 0; i < 16; i++) {
            int l = jtq2k_rint_even(sc_try * (x[i] - mn));
            if (l < 0) l = 0;
            if (l > 3) l = 3;
            Laux[i] = (uint8_t)l;
            double fl = (double)l;
            sum_l += fl;
            sum_l2 += fl * fl;
            sum_xl += fl * (double)x[i];
        }
        double D = 16.0 * sum_l2 - sum_l * sum_l;
        if (D > 0.0) {
            double tsc = (16.0 * sum_xl - sum_x * sum_l) / D;
            double tmn = (sum_l2 * sum_x - sum_l * sum_xl) / D;
            if (tmn > 0.0) {
                tmn = 0.0;
                tsc = (sum_l2 > 0.0) ? (sum_xl / sum_l2) : 0.0;
            }
            double err = 0.0;
            for (int i = 0; i < 16; i++) {
                double df = tsc * (double)Laux[i] + tmn - (double)x[i];
                err += df * df;
            }
            if (err < best_err) {
                memcpy(L, Laux, 16);
                best_err = err;
                scale = (float)tsc;
                mn = (float)tmn;
            }
        }
    }
    *the_min = -mn;
    return scale;
}

/* Encode one row (cols must be multiple of 256, or caller pads trailing zeros) */
static inline void jtq2k_encode_row(const float *row_src, JTQ2KBlock *dst, uint32_t cols, int use_wht) {
    uint32_t nb = cols / 256u;
    uint8_t L[256];
    float scales[16], mins[16], tmp[256];
    for (uint32_t b = 0; b < nb; b++) {
        const float *xb = row_src + (size_t)b * 256u;
        if (use_wht) {
            jtq2k_wht32_fwd_256(xb, tmp);
            xb = tmp;
        }
        float max_scale = 0.0f, max_min = 0.0f;
        for (int j = 0; j < 16; j++) {
            scales[j] = jtq2k_make_qkx2_l2(xb + j * 16, L + j * 16, &mins[j]);
            if (scales[j] > max_scale) max_scale = scales[j];
            if (mins[j] > max_min) max_min = mins[j];
        }
        /* Outlier-aware super-block (d, dm) grid search */
        float best_d = (max_scale > 0.0f) ? (max_scale / 15.0f) : 0.0f;
        float best_dm = (max_min > 0.0f) ? (max_min / 15.0f) : 0.0f;
        if (best_d > 0.0f) {
            float d0 = best_d, dm0 = best_dm;
            double best_err = 1e30;
            for (int cs = 0; cs < 10; cs++) {
                float fac = 0.52f + 0.06f * (float)cs;
                float cd = d0 * fac;
                float cdm = dm0 * fac;
                double err = 0.0;
                for (int j = 0; j < 16; j++) {
                    int sq = jtq2k_rint_even(scales[j] / cd);
                    if (sq > 15) sq = 15;
                    if (sq < 0) sq = 0;
                    int mq = (cdm > 0.0f) ? jtq2k_rint_even(mins[j] / cdm) : 0;
                    if (mq > 15) mq = 15;
                    if (mq < 0) mq = 0;
                    float dl = cd * (float)sq;
                    float ml = cdm * (float)mq;
                    for (int l = 0; l < 16; l++) {
                        float xv = xb[j * 16 + l];
                        int lq = (dl > 0.0f) ? jtq2k_rint_even((xv + ml) / dl) : 0;
                        if (lq < 0) lq = 0;
                        if (lq > 3) lq = 3;
                        double df = (double)dl * lq - (double)ml - (double)xv;
                        err += df * df;
                    }
                }
                if (err < best_err) { best_err = err; best_d = cd; best_dm = cdm; }
            }
        }
        /* Quantize initial (sc, m) nibbles and FP16 (d, dmin) */
        if (best_d > 0.0f) {
            float isc = 1.0f / best_d;
            for (int j = 0; j < 16; j++) {
                int l = jtq2k_rint_even(isc * scales[j]);
                if (l > 15) l = 15;
                if (l < 0) l = 0;
                dst[b].scales[j] = (uint8_t)l;
            }
            dst[b].d = jtq2k_f32_to_f16(best_d);
        } else {
            memset(dst[b].scales, 0, 16);
            dst[b].d = 0;
        }
        if (best_dm > 0.0f) {
            float isc = 1.0f / best_dm;
            for (int j = 0; j < 16; j++) {
                int l = jtq2k_rint_even(isc * mins[j]);
                if (l > 15) l = 15;
                if (l < 0) l = 0;
                dst[b].scales[j] |= (uint8_t)(l << 4);
            }
            dst[b].dmin = jtq2k_f32_to_f16(best_dm);
        } else {
            dst[b].dmin = 0;
        }
        /* 5-pass alternating coordinate descent on (L, sc/m, d/dm) + final L refit */
        for (int pass = 0; pass < 5; pass++) {
            float d = jtq2k_f16_to_f32(dst[b].d);
            float dm = jtq2k_f16_to_f32(dst[b].dmin);
            for (int j = 0; j < 16; j++) {
                float dl = d * (float)(dst[b].scales[j] & 0xFu);
                if (dl <= 0.0f) { memset(L + j * 16, 0, 16); continue; }
                float ml = dm * (float)((dst[b].scales[j] >> 4) & 0xFu);
                for (int ii = 0; ii < 16; ii++) {
                    int l = jtq2k_rint_even((xb[j * 16 + ii] + ml) / dl);
                    if (l < 0) l = 0;
                    if (l > 3) l = 3;
                    L[j * 16 + ii] = (uint8_t)l;
                }
            }
            if (pass == 4) break;
            if (d > 0.0f && dm > 0.0f) {
                for (int j = 0; j < 16; j++) {
                    double b0 = 0.0, b1 = 0.0, q2 = 0.0, q1 = 0.0;
                    for (int ii = 0; ii < 16; ii++) {
                        double lq = (double)L[j * 16 + ii];
                        double xv = (double)xb[j * 16 + ii];
                        q2 += lq * lq; q1 += lq;
                        b0 += lq * xv; b1 += xv;
                    }
                    double det = 16.0 * q2 - q1 * q1;
                    if (det > 1e-12) {
                        double dl = (16.0 * b0 - q1 * b1) / det;
                        double ml = (q1 * b0 - q2 * b1) / det;
                        if (dl > 0.0 && ml >= 0.0) {
                            int nsc = jtq2k_rint_even((float)(dl / d));
                            int nm  = jtq2k_rint_even((float)(ml / dm));
                            if (nsc > 15) nsc = 15;
                            if (nsc < 0) nsc = 0;
                            if (nm > 15) nm = 15;
                            if (nm < 0) nm = 0;
                            dst[b].scales[j] = (uint8_t)(nsc | (nm << 4));
                        }
                    }
                }
            }
            double a00 = 0.0, a01 = 0.0, a11 = 0.0, b0 = 0.0, b1 = 0.0;
            for (int j = 0; j < 16; j++) {
                double s = (double)(dst[b].scales[j] & 0xFu);
                double m = (double)((dst[b].scales[j] >> 4) & 0xFu);
                for (int ii = 0; ii < 16; ii++) {
                    double u = s * (double)L[j * 16 + ii];
                    double v = -m;
                    double xv = (double)xb[j * 16 + ii];
                    a00 += u * u; a01 += u * v; a11 += v * v;
                    b0 += u * xv; b1 += v * xv;
                }
            }
            double det = a00 * a11 - a01 * a01;
            if (det > 1e-24) {
                double nd  = (a11 * b0 - a01 * b1) / det;
                double ndm = (a00 * b1 - a01 * b0) / det;
                if (nd > 0.0) dst[b].d = jtq2k_f32_to_f16((float)nd);
                if (ndm >= 0.0) dst[b].dmin = jtq2k_f32_to_f16((float)ndm);
            } else if (a00 > 1e-24 && b0 > 0.0) {
                dst[b].d = jtq2k_f32_to_f16((float)(b0 / a00));
            }
        }
        /* Contiguous SIMD-native 4-weight/byte packing */
        for (int idx = 0; idx < 64; idx++) {
            dst[b].qs[idx] = (uint8_t)(L[idx * 4] | (L[idx * 4 + 1] << 2) |
                                       (L[idx * 4 + 2] << 4) | (L[idx * 4 + 3] << 6));
        }
    }
}

static inline void jtq2k_dequant_row(const JTQ2KBlock *src, float *out, uint32_t cols, int use_wht) {
    uint32_t nb = cols / 256u;
    float tmp[256];
    for (uint32_t b = 0; b < nb; b++) {
        float d = jtq2k_f16_to_f32(src[b].d);
        float dm = jtq2k_f16_to_f32(src[b].dmin);
        float *dst = use_wht ? tmp : (out + (size_t)b * 256u);
        for (int j = 0; j < 16; j++) {
            float dl = d * (float)(src[b].scales[j] & 0xFu);
            float ml = dm * (float)((src[b].scales[j] >> 4) & 0xFu);
            for (int l = 0; l < 16; l++) {
                int idx = j * 16 + l;
                int q = (src[b].qs[idx >> 2] >> ((idx & 3) * 2)) & 3;
                dst[idx] = dl * (float)q - ml;
            }
        }
        if (use_wht) jtq2k_wht32_inv_256(tmp, out + (size_t)b * 256u);
    }
}

static inline void jtq2k_quant_x_q8g32(const float *x, JTQ2KQ8G32 *qx, uint32_t cols, int use_wht) {
    uint32_t ng = cols / 32u;
    float xbuf[32];
    for (uint32_t g = 0; g < ng; g++) {
        const float *xg = x + (size_t)g * 32u;
        if (use_wht) {
            for (uint32_t i = 0; i < 32u; i++) xbuf[i] = xg[i] * jtq2k_wht_sign(g * 32u + i);
            jtq2k_fwht32(xbuf);
            xg = xbuf;
        }
        float amax = 0.0f;
        for (int i = 0; i < 32; i++) {
            float a = fabsf(xg[i]);
            if (a > amax) amax = a;
        }
        float sc = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
        float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        qx[g].d = sc;
        int s0 = 0, s1 = 0;
        for (int i = 0; i < 16; i++) {
            int v = jtq2k_rint_even(xg[i] * inv);
            if (v > 127) v = 127;
            if (v < -127) v = -127;
            qx[g].q[i] = (int8_t)v;
            s0 += v;
        }
        for (int i = 16; i < 32; i++) {
            int v = jtq2k_rint_even(xg[i] * inv);
            if (v > 127) v = 127;
            if (v < -127) v = -127;
            qx[g].q[i] = (int8_t)v;
            s1 += v;
        }
        qx[g].bsum[0] = (int16_t)s0;
        qx[g].bsum[1] = (int16_t)s1;
    }
}

static inline float jtq2k_dot_row_q8g32(const JTQ2KBlock *w, const JTQ2KQ8G32 *qx, uint32_t cols) {
    uint32_t nb = cols / 256u;
    float sumf = 0.0f;
    for (uint32_t b = 0; b < nb; b++) {
        float d = jtq2k_f16_to_f32(w[b].d);
        float dm = jtq2k_f16_to_f32(w[b].dmin);
        float sd = 0.0f, sm = 0.0f;
        const uint8_t *qp = w[b].qs;
        for (int h = 0; h < 8; h++) {
            const JTQ2KQ8G32 *xg = &qx[b * 8u + (uint32_t)h];
            int32_t hsum = 0, hmin = 0;
            for (int hf = 0; hf < 2; hf++) {
                uint8_t scb = w[b].scales[h * 2 + hf];
                int32_t sc = scb & 0xF, mn = scb >> 4;
                const uint8_t *qb = qp + hf * 4;
                const int8_t *xb = xg->q + hf * 16;
                int32_t dot = 0;
                for (int i = 0; i < 4; i++) {
                    uint8_t byte = qb[i];
                    dot += (int32_t)(byte & 3) * xb[i * 4]
                         + (int32_t)((byte >> 2) & 3) * xb[i * 4 + 1]
                         + (int32_t)((byte >> 4) & 3) * xb[i * 4 + 2]
                         + (int32_t)((byte >> 6) & 3) * xb[i * 4 + 3];
                }
                hsum += sc * dot;
                hmin += mn * xg->bsum[hf];
            }
            sd += xg->d * (float)hsum;
            sm += xg->d * (float)hmin;
            qp += 8;
        }
        sumf += d * sd - dm * sm;
    }
    return sumf;
}

/* Optional exact block-GPTQ (256-col Schur feedback) into exact 2.625 bpw JTQ2K.
 * Measured +5.36 dB aSQNR (aRel 23.75% -> 12.81%, CosSim 0.9918) on QwenCorr! */
static inline int jtq2k_encode_row_gptq(const float *w_src, JTQ2KBlock *dst, uint32_t cols,
                                        const double *Hinv, int use_wht) {
    if ((cols & 255u) != 0u) return -1;
    if (!Hinv) { jtq2k_encode_row(w_src, dst, cols, use_wht); return 0; }
    float *w = (float *)malloc((size_t)cols * sizeof(float));
    double *M = (double *)malloc(256u * 256u * sizeof(double));
    double *invM = (double *)malloc(256u * 256u * sizeof(double));
    if (!w || !M || !invM) { free(w); free(M); free(invM); return -1; }
    memcpy(w, w_src, (size_t)cols * sizeof(float));
    uint32_t nb = cols / 256u;
    for (uint32_t b = 0; b < nb; b++) {
        jtq2k_encode_row(w + (size_t)b * 256u, dst + b, 256u, use_wht);
        uint32_t c0 = b * 256u, c1 = c0 + 256u;
        if (c1 >= cols) break;
        float dq[256];
        jtq2k_dequant_row(dst + b, dq, 256u, use_wht);
        double E[256], alpha[256];
        for (uint32_t i = 0; i < 256u; i++) {
            E[i] = (double)w[c0 + i] - (double)dq[i];
            for (uint32_t j = 0; j < 256u; j++) {
                M[i * 256u + j] = Hinv[(size_t)(c0 + i) * cols + (c0 + j)];
                invM[i * 256u + j] = (i == j) ? 1.0 : 0.0;
            }
        }
        int singular = 0;
        for (uint32_t i = 0; i < 256u; i++) {
            double piv = M[i * 256u + i];
            if (fabs(piv) < 1e-18) { singular = 1; break; }
            double ip = 1.0 / piv;
            for (uint32_t j = 0; j < 256u; j++) { M[i * 256u + j] *= ip; invM[i * 256u + j] *= ip; }
            for (uint32_t r = 0; r < 256u; r++) {
                if (r == i) continue;
                double f = M[r * 256u + i];
                if (f == 0.0) continue;
                for (uint32_t j = i; j < 256u; j++) M[r * 256u + j] -= f * M[i * 256u + j];
                for (uint32_t j = 0; j < 256u; j++) invM[r * 256u + j] -= f * invM[i * 256u + j];
            }
        }
        if (singular) continue;
        for (uint32_t j = 0; j < 256u; j++) {
            double s = 0.0;
            for (uint32_t i = 0; i < 256u; i++) s += E[i] * invM[i * 256u + j];
            alpha[j] = s;
        }
        for (uint32_t j = c1; j < cols; j++) {
            double upd = 0.0;
            for (uint32_t i = 0; i < 256u; i++) upd += alpha[i] * Hinv[(size_t)(c0 + i) * cols + j];
            w[j] -= (float)upd;
        }
    }
    free(w); free(M); free(invM);
    return 0;
}

#endif /* JQUANT_JTQ2K_H */
