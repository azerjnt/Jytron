/*
 * Jytron AArch64 Assembler & W^X ELF64 Writer (pure C11, zero dependencies).
 */
#ifndef JYASM_H
#define JYASM_H

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

typedef struct {
    char *name;
    size_t pos;
} JyLabel;

typedef struct {
    size_t idx;
    char *target;
    int kind; /* 26 = b/bl, 19 = bcond/cbz/cbnz */
} JyFixup;

typedef struct {
    uint32_t *w;
    size_t len, cap;
    JyLabel *labels;
    size_t n_labels, cap_labels;
    size_t *lbl_ht;       /* open-addressed hash table of indices into labels[]; SIZE_MAX = empty */
    size_t lbl_ht_cap;    /* power of two */
    JyFixup *fixups;
    size_t n_fixups, cap_fixups;
    uint8_t *ro;
    size_t ro_len, ro_cap;
    int has_ro_patch;
    size_t ro_patch_idx;
    int ro_patch_reg;
    char err[256];
    int failed;
} JyAsm;

static inline void ja_init(JyAsm *a) {
    memset(a, 0, sizeof(*a));
}

static inline void ja_free(JyAsm *a) {
    free(a->w);
    for (size_t i = 0; i < a->n_labels; i++) free(a->labels[i].name);
    free(a->labels);
    free(a->lbl_ht);
    for (size_t i = 0; i < a->n_fixups; i++) free(a->fixups[i].target);
    free(a->fixups);
    free(a->ro);
    memset(a, 0, sizeof(*a));
}

static inline void ja_fail(JyAsm *a, const char *msg) {
    if (!a->failed) {
        a->failed = 1;
        snprintf(a->err, sizeof(a->err), "%s", msg);
    }
}

static inline char *ja_strdup(const char *s) {
    size_t n = strlen(s) + 1;
    char *p = (char *)malloc(n);
    if (!p) abort();
    memcpy(p, s, n);
    return p;
}

static inline void ja_e(JyAsm *a, uint32_t ins) {
    if (a->len == a->cap) {
        a->cap = a->cap ? a->cap * 2 : 512;
        a->w = (uint32_t *)realloc(a->w, a->cap * sizeof(uint32_t));
        if (!a->w) abort();
    }
    a->w[a->len++] = ins;
}

static inline uint64_t ja_fnv1a(const char *s) {
    uint64_t h = 14695981039346656037ULL;
    for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
        h ^= (uint64_t)(*p);
        h *= 1099511628211ULL;
    }
    return h;
}

static inline void ja_lbl_ht_grow(JyAsm *a) {
    size_t ncap = a->lbl_ht_cap ? a->lbl_ht_cap * 2 : 256;
    size_t *ht = (size_t *)malloc(ncap * sizeof(size_t));
    if (!ht) abort();
    for (size_t i = 0; i < ncap; i++) ht[i] = SIZE_MAX;
    size_t mask = ncap - 1;
    for (size_t i = 0; i < a->n_labels; i++) {
        size_t slot = (size_t)ja_fnv1a(a->labels[i].name) & mask;
        while (ht[slot] != SIZE_MAX) slot = (slot + 1) & mask;
        ht[slot] = i;
    }
    free(a->lbl_ht);
    a->lbl_ht = ht;
    a->lbl_ht_cap = ncap;
}

static inline int ja_find_label(const JyAsm *a, const char *name, size_t *out_pos) {
    if (!a->lbl_ht_cap) return 0;
    size_t mask = a->lbl_ht_cap - 1;
    size_t slot = (size_t)ja_fnv1a(name) & mask;
    while (a->lbl_ht[slot] != SIZE_MAX) {
        size_t idx = a->lbl_ht[slot];
        if (strcmp(a->labels[idx].name, name) == 0) {
            if (out_pos) *out_pos = a->labels[idx].pos;
            return 1;
        }
        slot = (slot + 1) & mask;
    }
    return 0;
}

static inline void ja_label(JyAsm *a, const char *name) {
    size_t dummy = 0;
    if (ja_find_label(a, name, &dummy)) {
        ja_fail(a, "duplicate internal label");
        return;
    }
    if ((a->n_labels + 1) * 2 > a->lbl_ht_cap) {
        ja_lbl_ht_grow(a);
    }
    if (a->n_labels == a->cap_labels) {
        a->cap_labels = a->cap_labels ? a->cap_labels * 2 : 128;
        a->labels = (JyLabel *)realloc(a->labels, a->cap_labels * sizeof(JyLabel));
        if (!a->labels) abort();
    }
    size_t idx = a->n_labels++;
    a->labels[idx].name = ja_strdup(name);
    a->labels[idx].pos = a->len;
    size_t mask = a->lbl_ht_cap - 1;
    size_t slot = (size_t)ja_fnv1a(name) & mask;
    while (a->lbl_ht[slot] != SIZE_MAX) slot = (slot + 1) & mask;
    a->lbl_ht[slot] = idx;
}

static inline void ja_br(JyAsm *a, uint32_t base, const char *target, int kind) {
    if (a->n_fixups == a->cap_fixups) {
        a->cap_fixups = a->cap_fixups ? a->cap_fixups * 2 : 128;
        a->fixups = (JyFixup *)realloc(a->fixups, a->cap_fixups * sizeof(JyFixup));
        if (!a->fixups) abort();
    }
    a->fixups[a->n_fixups].idx = a->len;
    a->fixups[a->n_fixups].target = ja_strdup(target);
    a->fixups[a->n_fixups].kind = kind;
    a->n_fixups++;
    ja_e(a, base);
}

static inline int ja_link(JyAsm *a) {
    if (a->failed) return 0;
    for (size_t i = 0; i < a->n_fixups; i++) {
        size_t pos = 0;
        if (!ja_find_label(a, a->fixups[i].target, &pos)) {
            snprintf(a->err, sizeof(a->err), "unresolved label: %s", a->fixups[i].target);
            a->failed = 1;
            return 0;
        }
        int64_t off = (int64_t)pos - (int64_t)a->fixups[i].idx;
        if (a->fixups[i].kind == 26) {
            if (off < -(1LL << 25) || off >= (1LL << 25)) {
                ja_fail(a, "branch target out of 26-bit range");
                return 0;
            }
            a->w[a->fixups[i].idx] |= (uint32_t)(off & 0x3FFFFFFLL);
        } else {
            if (off < -(1LL << 18) || off >= (1LL << 18)) {
                snprintf(a->err, sizeof(a->err), "conditional branch target out of 19-bit range: %s (%lld words)", a->fixups[i].target, (long long)off);
                a->failed = 1;
                return 0;
            }
            a->w[a->fixups[i].idx] |= (uint32_t)((off & 0x7FFFFLL) << 5);
        }
    }
    return 1;
}

static inline size_t ja_ro_append(JyAsm *a, const void *data, size_t n, size_t align) {
    if (align < 1) align = 1;
    size_t pad = (align - (a->ro_len % align)) % align;
    size_t need = a->ro_len + pad + n;
    if (need > a->ro_cap) {
        size_t nc = a->ro_cap ? a->ro_cap : 256;
        while (nc < need) nc *= 2;
        a->ro = (uint8_t *)realloc(a->ro, nc);
        if (!a->ro) abort();
        a->ro_cap = nc;
    }
    if (pad) memset(a->ro + a->ro_len, 0, pad);
    size_t off = a->ro_len + pad;
    if (n) memcpy(a->ro + off, data, n);
    a->ro_len = off + n;
    return off;
}

static inline size_t ja_ro_cstr(JyAsm *a, const char *s) {
    return ja_ro_append(a, s, strlen(s) + 1, 1);
}

/* ---------------- Condition codes ---------------- */
enum {
    JA_EQ = 0, JA_NE = 1, JA_HS = 2, JA_LO = 3,
    JA_MI = 4, JA_PL = 5, JA_VS = 6, JA_VC = 7,
    JA_HI = 8, JA_LS = 9, JA_GE = 10, JA_LT = 11,
    JA_GT = 12, JA_LE = 13
};

/* ---------------- Core integer encoders ---------------- */
static inline uint32_t ja_movz(int r, uint16_t imm, int hw) {
    return 0xD2800000U | ((uint32_t)hw << 21) | ((uint32_t)imm << 5) | (uint32_t)r;
}
static inline uint32_t ja_movk(int r, uint16_t imm, int hw) {
    return 0xF2800000U | ((uint32_t)hw << 21) | ((uint32_t)imm << 5) | (uint32_t)r;
}
static inline uint32_t ja_movn(int r, uint16_t imm, int hw) {
    return 0x92800000U | ((uint32_t)hw << 21) | ((uint32_t)imm << 5) | (uint32_t)r;
}
static inline void ja_load_u64(JyAsm *a, int r, uint64_t v) {
    if (v <= 0xFFFFULL) {
        ja_e(a, ja_movz(r, (uint16_t)v, 0));
        return;
    }
    int first = 1;
    for (int hw = 0; hw < 4; hw++) {
        uint16_t part = (uint16_t)((v >> (hw * 16)) & 0xFFFFU);
        if (part != 0) {
            if (first) { ja_e(a, ja_movz(r, part, hw)); first = 0; }
            else ja_e(a, ja_movk(r, part, hw));
        }
    }
    if (first) ja_e(a, ja_movz(r, 0, 0));
}
static inline void ja_load_i64(JyAsm *a, int r, int64_t v) {
    if (v >= 0 && v <= 0xFFFFLL) {
        ja_e(a, ja_movz(r, (uint16_t)v, 0));
    } else if (v < 0 && ~v <= 0xFFFFLL) {
        ja_e(a, ja_movn(r, (uint16_t)(~v), 0));
    } else {
        ja_load_u64(a, r, (uint64_t)v);
    }
}

static inline uint32_t ja_mov(int d, int m) { return 0xAA0003E0U | ((uint32_t)m << 16) | (uint32_t)d; }
static inline uint32_t ja_add_r(int d, int n, int m) { return 0x8B000000U | ((uint32_t)m << 16) | ((uint32_t)n << 5) | (uint32_t)d; }
static inline uint32_t ja_sub_r(int d, int n, int m) { return 0xCB000000U | ((uint32_t)m << 16) | ((uint32_t)n << 5) | (uint32_t)d; }
static inline uint32_t ja_add_i(int d, int n, uint32_t imm) { return 0x91000000U | ((imm & 0xFFFU) << 10) | ((uint32_t)n << 5) | (uint32_t)d; }
static inline uint32_t ja_sub_i(int d, int n, uint32_t imm) { return 0xD1000000U | ((imm & 0xFFFU) << 10) | ((uint32_t)n << 5) | (uint32_t)d; }
static inline uint32_t ja_add_i_lsl12(int d, int n, uint32_t imm) { return 0x91400000U | ((imm & 0xFFFU) << 10) | ((uint32_t)n << 5) | (uint32_t)d; }
static inline uint32_t ja_sub_i_lsl12(int d, int n, uint32_t imm) { return 0xD1400000U | ((imm & 0xFFFU) << 10) | ((uint32_t)n << 5) | (uint32_t)d; }
static inline uint32_t ja_mul(int d, int n, int m) { return 0x9B007C00U | ((uint32_t)m << 16) | ((uint32_t)n << 5) | (uint32_t)d; }
static inline uint32_t ja_sdiv(int d, int n, int m) { return 0x9AC00C00U | ((uint32_t)m << 16) | ((uint32_t)n << 5) | (uint32_t)d; }
static inline uint32_t ja_udiv(int d, int n, int m) { return 0x9AC00800U | ((uint32_t)m << 16) | ((uint32_t)n << 5) | (uint32_t)d; }
static inline uint32_t ja_msub(int d, int n, int m, int a) { return 0x9B008000U | ((uint32_t)m << 16) | ((uint32_t)a << 10) | ((uint32_t)n << 5) | (uint32_t)d; }
static inline uint32_t ja_cmp_r(int n, int m) { return 0xEB00001FU | ((uint32_t)m << 16) | ((uint32_t)n << 5); }
static inline uint32_t ja_cmp_i(int n, uint32_t imm) { return 0xF100001FU | ((imm & 0xFFFU) << 10) | ((uint32_t)n << 5); }
static inline uint32_t ja_cset(int d, int c) { return 0x9A9F07E0U | ((uint32_t)(c ^ 1) << 12) | (uint32_t)d; }
static inline uint32_t ja_lsl_i(int d, int n, int sh) {
    return 0xD3400000U | ((uint32_t)((64 - sh) & 63) << 16) | ((uint32_t)(63 - sh) << 10) | ((uint32_t)n << 5) | (uint32_t)d;
}
static inline uint32_t ja_lsr_i(int d, int n, int sh) {
    return 0xD340FC00U | ((uint32_t)sh << 16) | ((uint32_t)n << 5) | (uint32_t)d;
}
static inline uint32_t ja_asr_i(int d, int n, int sh) {
    return 0x9340FC00U | ((uint32_t)sh << 16) | ((uint32_t)n << 5) | (uint32_t)d;
}
static inline uint32_t ja_and_63(int d, int n) { return 0x92401400U | ((uint32_t)n << 5) | (uint32_t)d; }
static inline uint32_t ja_and_31(int d, int n) { return 0x92401000U | ((uint32_t)n << 5) | (uint32_t)d; }
static inline uint32_t ja_and_15(int d, int n) { return 0x92400C00U | ((uint32_t)n << 5) | (uint32_t)d; }
static inline uint32_t ja_and_1(int d, int n)  { return 0x92400000U | ((uint32_t)n << 5) | (uint32_t)d; }
static inline uint32_t ja_and_ff(int d, int n) { return 0x92401C00U | ((uint32_t)n << 5) | (uint32_t)d; }
static inline uint32_t ja_and_r(int d, int n, int m) { return 0x8A000000U | ((uint32_t)m << 16) | ((uint32_t)n << 5) | (uint32_t)d; }
static inline uint32_t ja_orr_r(int d, int n, int m) { return 0xAA000000U | ((uint32_t)m << 16) | ((uint32_t)n << 5) | (uint32_t)d; }
static inline uint32_t ja_eor_r(int d, int n, int m) { return 0xCA000000U | ((uint32_t)m << 16) | ((uint32_t)n << 5) | (uint32_t)d; }
static inline uint32_t ja_bic_r(int d, int n, int m) { return 0x8A200000U | ((uint32_t)m << 16) | ((uint32_t)n << 5) | (uint32_t)d; }
static inline uint32_t ja_lslv(int d, int n, int m) { return 0x9AC02000U | ((uint32_t)m << 16) | ((uint32_t)n << 5) | (uint32_t)d; }
static inline uint32_t ja_lsrv(int d, int n, int m) { return 0x9AC02400U | ((uint32_t)m << 16) | ((uint32_t)n << 5) | (uint32_t)d; }
static inline uint32_t ja_rev_x(int d, int n) { return 0xDAC00C00U | ((uint32_t)n << 5) | (uint32_t)d; }
static inline uint32_t ja_sxtw(int d, int n) { return 0x93407C00U | ((uint32_t)n << 5) | (uint32_t)d; }

/* ---------------- Memory encoders ---------------- */
static inline uint32_t ja_ldr_o(int t, int n, uint32_t off) { return 0xF9400000U | ((off / 8U) << 10) | ((uint32_t)n << 5) | (uint32_t)t; }
static inline uint32_t ja_str_o(int t, int n, uint32_t off) { return 0xF9000000U | ((off / 8U) << 10) | ((uint32_t)n << 5) | (uint32_t)t; }
static inline uint32_t ja_ldr_w_o(int t, int n, uint32_t off) { return 0xB9400000U | ((off / 4U) << 10) | ((uint32_t)n << 5) | (uint32_t)t; }
static inline uint32_t ja_str_w_o(int t, int n, uint32_t off) { return 0xB9000000U | ((off / 4U) << 10) | ((uint32_t)n << 5) | (uint32_t)t; }
static inline uint32_t ja_ldr_h_o(int t, int n, uint32_t off) { return 0x7D400000U | ((off / 2U) << 10) | ((uint32_t)n << 5) | (uint32_t)t; }
static inline uint32_t ja_ldr_x_r(int t, int n, int m) { return 0xF8606800U | ((uint32_t)m << 16) | ((uint32_t)n << 5) | (uint32_t)t; }
static inline uint32_t ja_str_x_r(int t, int n, int m) { return 0xF8206800U | ((uint32_t)m << 16) | ((uint32_t)n << 5) | (uint32_t)t; }
static inline uint32_t ja_ldr_x_s(int t, int n, int m) { return 0xF8607800U | ((uint32_t)m << 16) | ((uint32_t)n << 5) | (uint32_t)t; }
static inline uint32_t ja_str_x_s(int t, int n, int m) { return 0xF8207800U | ((uint32_t)m << 16) | ((uint32_t)n << 5) | (uint32_t)t; }
static inline uint32_t ja_ldr_w_r(int t, int n, int m) { return 0xB8606800U | ((uint32_t)m << 16) | ((uint32_t)n << 5) | (uint32_t)t; }
static inline uint32_t ja_str_w_r(int t, int n, int m) { return 0xB8206800U | ((uint32_t)m << 16) | ((uint32_t)n << 5) | (uint32_t)t; }
static inline uint32_t ja_ldar_w(int t, int n) { return 0x88DFFC00U | ((uint32_t)n << 5) | (uint32_t)t; }
static inline uint32_t ja_stlr_w(int t, int n) { return 0x889FFC00U | ((uint32_t)n << 5) | (uint32_t)t; }
static inline uint32_t ja_ldrh_s(int t, int n, int m) { return 0x78607800U | ((uint32_t)m << 16) | ((uint32_t)n << 5) | (uint32_t)t; }
static inline uint32_t ja_strh_s(int t, int n, int m) { return 0x78207800U | ((uint32_t)m << 16) | ((uint32_t)n << 5) | (uint32_t)t; }
static inline uint32_t ja_ldrb_r(int t, int n, int m) { return 0x38606800U | ((uint32_t)m << 16) | ((uint32_t)n << 5) | (uint32_t)t; }
static inline uint32_t ja_ldrsb_r(int t, int n, int m) { return 0x38A06800U | ((uint32_t)m << 16) | ((uint32_t)n << 5) | (uint32_t)t; }
static inline uint32_t ja_ldrsb_o(int t, int n, uint32_t off) { return 0x39800000U | (off << 10) | ((uint32_t)n << 5) | (uint32_t)t; }
static inline uint32_t ja_strb_r(int t, int n, int m) { return 0x38206800U | ((uint32_t)m << 16) | ((uint32_t)n << 5) | (uint32_t)t; }
static inline uint32_t ja_strb(int t, int n) { return 0x39000000U | ((uint32_t)n << 5) | (uint32_t)t; }
static inline uint32_t ja_stp_pre(int t1, int t2, int n, int off) {
    return 0xA9800000U | ((uint32_t)((off >> 3) & 0x7F) << 15) | ((uint32_t)t2 << 10) | ((uint32_t)n << 5) | (uint32_t)t1;
}
static inline uint32_t ja_ldp_post(int t1, int t2, int n, int off) {
    return 0xA8C00000U | ((uint32_t)((off >> 3) & 0x7F) << 15) | ((uint32_t)t2 << 10) | ((uint32_t)n << 5) | (uint32_t)t1;
}
static inline uint32_t ja_stp_x(int t1, int t2, int n, int off) {
    return 0xA9000000U | ((uint32_t)((off >> 3) & 0x7F) << 15) | ((uint32_t)t2 << 10) | ((uint32_t)n << 5) | (uint32_t)t1;
}
static inline uint32_t ja_ldp_x(int t1, int t2, int n, int off) {
    return 0xA9400000U | ((uint32_t)((off >> 3) & 0x7F) << 15) | ((uint32_t)t2 << 10) | ((uint32_t)n << 5) | (uint32_t)t1;
}
static inline uint32_t ja_ldr_q(int t, int n, uint32_t off) { return 0x3DC00000U | ((off / 16U) << 10) | ((uint32_t)n << 5) | (uint32_t)t; }
static inline uint32_t ja_str_q(int t, int n, uint32_t off) { return 0x3D800000U | ((off / 16U) << 10) | ((uint32_t)n << 5) | (uint32_t)t; }
static inline uint32_t ja_ldr_q_r(int t, int n, int m) { return 0x3CE06800U | ((uint32_t)m << 16) | ((uint32_t)n << 5) | (uint32_t)t; }
static inline uint32_t ja_str_q_r(int t, int n, int m) { return 0x3CA06800U | ((uint32_t)m << 16) | ((uint32_t)n << 5) | (uint32_t)t; }
static inline uint32_t ja_dup_4s_w(int d, int n) { return 0x4E040C00U | ((uint32_t)n << 5) | (uint32_t)d; }
static inline uint32_t ja_sdot_4s(int d, int n, int m) { return 0x4E809400U | ((uint32_t)m << 16) | ((uint32_t)n << 5) | (uint32_t)d; }
static inline uint32_t ja_umov_w_s(int d, int n, int lane) {
    static const uint32_t ops[4] = {0x0E043C00U, 0x0E0C3C00U, 0x0E143C00U, 0x0E1C3C00U};
    return ops[lane & 3] | ((uint32_t)n << 5) | (uint32_t)d;
}
static inline uint32_t ja_ldr_s_o(int t, int n, uint32_t off) { return 0xBD400000U | ((off / 4U) << 10) | ((uint32_t)n << 5) | (uint32_t)t; }
static inline uint32_t ja_str_s_o(int t, int n, uint32_t off) { return 0xBD000000U | ((off / 4U) << 10) | ((uint32_t)n << 5) | (uint32_t)t; }
static inline uint32_t ja_ldr_s_r(int t, int n, int m) { return 0xBC606800U | ((uint32_t)m << 16) | ((uint32_t)n << 5) | (uint32_t)t; }
static inline uint32_t ja_str_s_r(int t, int n, int m) { return 0xBC206800U | ((uint32_t)m << 16) | ((uint32_t)n << 5) | (uint32_t)t; }
static inline uint32_t ja_ldr_d_o(int t, int n, uint32_t off) { return 0xFD400000U | ((off / 8U) << 10) | ((uint32_t)n << 5) | (uint32_t)t; }

/* ---------------- Scalar FP32/FP64 encoders ---------------- */
static inline uint32_t ja_fadd_s(int d, int n, int m) { return 0x1E202800U | ((uint32_t)m << 16) | ((uint32_t)n << 5) | (uint32_t)d; }
static inline uint32_t ja_fsub_s(int d, int n, int m) { return 0x1E203800U | ((uint32_t)m << 16) | ((uint32_t)n << 5) | (uint32_t)d; }
static inline uint32_t ja_fmul_s(int d, int n, int m) { return 0x1E200800U | ((uint32_t)m << 16) | ((uint32_t)n << 5) | (uint32_t)d; }
static inline uint32_t ja_fdiv_s(int d, int n, int m) { return 0x1E201800U | ((uint32_t)m << 16) | ((uint32_t)n << 5) | (uint32_t)d; }
static inline uint32_t ja_fmax_s(int d, int n, int m) { return 0x1E204800U | ((uint32_t)m << 16) | ((uint32_t)n << 5) | (uint32_t)d; }
static inline uint32_t ja_fmin_s(int d, int n, int m) { return 0x1E205800U | ((uint32_t)m << 16) | ((uint32_t)n << 5) | (uint32_t)d; }
static inline uint32_t ja_fabs_s(int d, int n) { return 0x1E20C000U | ((uint32_t)n << 5) | (uint32_t)d; }
static inline uint32_t ja_fneg_s(int d, int n) { return 0x1E214000U | ((uint32_t)n << 5) | (uint32_t)d; }
static inline uint32_t ja_fsqrt_s(int d, int n) { return 0x1E21C000U | ((uint32_t)n << 5) | (uint32_t)d; }
static inline uint32_t ja_fmov_s(int d, int n) { return 0x1E204000U | ((uint32_t)n << 5) | (uint32_t)d; }
static inline uint32_t ja_fcmp_s(int n, int m) { return 0x1E202000U | ((uint32_t)m << 16) | ((uint32_t)n << 5); }
static inline uint32_t ja_fcmp0_s(int n) { return 0x1E202008U | ((uint32_t)n << 5); }
static inline uint32_t ja_fmov_sw(int d, int n) { return 0x1E270000U | ((uint32_t)n << 5) | (uint32_t)d; }
static inline uint32_t ja_fmov_ws(int d, int n) { return 0x1E260000U | ((uint32_t)n << 5) | (uint32_t)d; }
static inline uint32_t ja_scvtf_sw(int d, int n) { return 0x1E220000U | ((uint32_t)n << 5) | (uint32_t)d; }
static inline uint32_t ja_scvtf_sx(int d, int n) { return 0x9E220000U | ((uint32_t)n << 5) | (uint32_t)d; }
static inline uint32_t ja_fcvtzs_ws(int d, int n) { return 0x1E380000U | ((uint32_t)n << 5) | (uint32_t)d; }
static inline uint32_t ja_fcvtns_ws(int d, int n) { return 0x1E200000U | ((uint32_t)n << 5) | (uint32_t)d; }
static inline uint32_t ja_fcvts_h(int d, int n) { return 0x1EE24000U | ((uint32_t)n << 5) | (uint32_t)d; }
static inline uint32_t ja_fcvt_ds(int d, int n) { return 0x1E22C000U | ((uint32_t)n << 5) | (uint32_t)d; }
static inline uint32_t ja_fcvt_sd(int d, int n) { return 0x1E624000U | ((uint32_t)n << 5) | (uint32_t)d; }

static inline uint32_t ja_fadd_d(int d, int n, int m) { return 0x1E602800U | ((uint32_t)m << 16) | ((uint32_t)n << 5) | (uint32_t)d; }
static inline uint32_t ja_fsub_d(int d, int n, int m) { return 0x1E603800U | ((uint32_t)m << 16) | ((uint32_t)n << 5) | (uint32_t)d; }
static inline uint32_t ja_fmul_d(int d, int n, int m) { return 0x1E600800U | ((uint32_t)m << 16) | ((uint32_t)n << 5) | (uint32_t)d; }
static inline uint32_t ja_fdiv_d(int d, int n, int m) { return 0x1E601800U | ((uint32_t)m << 16) | ((uint32_t)n << 5) | (uint32_t)d; }
static inline uint32_t ja_fneg_d(int d, int n) { return 0x1E614000U | ((uint32_t)n << 5) | (uint32_t)d; }
static inline uint32_t ja_fabs_d(int d, int n) { return 0x1E60C000U | ((uint32_t)n << 5) | (uint32_t)d; }
static inline uint32_t ja_fcmp_d(int n, int m) { return 0x1E602000U | ((uint32_t)m << 16) | ((uint32_t)n << 5); }
static inline uint32_t ja_fcmp0_d(int n) { return 0x1E602008U | ((uint32_t)n << 5); }
static inline uint32_t ja_fmov_dx(int d, int n) { return 0x9E670000U | ((uint32_t)n << 5) | (uint32_t)d; }
static inline uint32_t ja_fmov_xd(int d, int n) { return 0x9E660000U | ((uint32_t)n << 5) | (uint32_t)d; }
static inline uint32_t ja_scvtf_dx(int d, int n) { return 0x9E620000U | ((uint32_t)n << 5) | (uint32_t)d; }
static inline uint32_t ja_fcvtzs_xd(int d, int n) { return 0x9E780000U | ((uint32_t)n << 5) | (uint32_t)d; }
static inline uint32_t ja_fcvtns_xd(int d, int n) { return 0x9E600000U | ((uint32_t)n << 5) | (uint32_t)d; }

/* ---------------- NEON & ARMv8 Crypto SHA-256 encoders ---------------- */
static inline uint32_t ja_add4s(int d, int n, int m) { return 0x4EA08400U | ((uint32_t)m << 16) | ((uint32_t)n << 5) | (uint32_t)d; }
static inline uint32_t ja_addv_4s(int d, int n) { return 0x4EB1B800U | ((uint32_t)n << 5) | (uint32_t)d; }
static inline uint32_t ja_smull_8h(int d, int n, int m) { return 0x0E20C000U | ((uint32_t)m << 16) | ((uint32_t)n << 5) | (uint32_t)d; }
static inline uint32_t ja_smull2_8h(int d, int n, int m) { return 0x4E20C000U | ((uint32_t)m << 16) | ((uint32_t)n << 5) | (uint32_t)d; }
static inline uint32_t ja_saddlp_8h(int d, int n) { return 0x4E202800U | ((uint32_t)n << 5) | (uint32_t)d; }
static inline uint32_t ja_saddlp_4s(int d, int n) { return 0x4E602800U | ((uint32_t)n << 5) | (uint32_t)d; }
static inline uint32_t ja_tbl_16b(int d, int n, int m) { return 0x4E000000U | ((uint32_t)m << 16) | ((uint32_t)n << 5) | (uint32_t)d; }
static inline uint32_t ja_and_16b(int d, int n, int m) { return 0x4E201C00U | ((uint32_t)m << 16) | ((uint32_t)n << 5) | (uint32_t)d; }
static inline uint32_t ja_orr_16b(int d, int n, int m) { return 0x4EA01C00U | ((uint32_t)m << 16) | ((uint32_t)n << 5) | (uint32_t)d; }
static inline uint32_t ja_eor_16b(int d, int n, int m) { return 0x6E201C00U | ((uint32_t)m << 16) | ((uint32_t)n << 5) | (uint32_t)d; }
static inline uint32_t ja_sub_16b(int d, int n, int m) { return 0x6E208400U | ((uint32_t)m << 16) | ((uint32_t)n << 5) | (uint32_t)d; }
static inline uint32_t ja_cmtst_16b(int d, int n, int m) { return 0x4E208C00U | ((uint32_t)m << 16) | ((uint32_t)n << 5) | (uint32_t)d; }
static inline uint32_t ja_ushr_16b(int d, int n, int shift) { return 0x6F000400U | ((uint32_t)(16 - shift) << 16) | ((uint32_t)n << 5) | (uint32_t)d; }
static inline uint32_t ja_shl_16b(int d, int n, int shift) { return 0x4F085400U | ((uint32_t)shift << 16) | ((uint32_t)n << 5) | (uint32_t)d; }
static inline uint32_t ja_uzp1_16b(int d, int n, int m) { return 0x4E001800U | ((uint32_t)m << 16) | ((uint32_t)n << 5) | (uint32_t)d; }
static inline uint32_t ja_uzp2_16b(int d, int n, int m) { return 0x4E005800U | ((uint32_t)m << 16) | ((uint32_t)n << 5) | (uint32_t)d; }
static inline uint32_t ja_uzp1_8h(int d, int n, int m) { return 0x4E401800U | ((uint32_t)m << 16) | ((uint32_t)n << 5) | (uint32_t)d; }
static inline uint32_t ja_smax_4s(int d, int n, int m) { return 0x4EA06400U | ((uint32_t)m << 16) | ((uint32_t)n << 5) | (uint32_t)d; }
static inline uint32_t ja_smin_4s(int d, int n, int m) { return 0x4EA06C00U | ((uint32_t)m << 16) | ((uint32_t)n << 5) | (uint32_t)d; }
static inline uint32_t ja_dup_16b_w(int d, int n) { return 0x4E010C00U | ((uint32_t)n << 5) | (uint32_t)d; }
static inline uint32_t ja_dup_2d_x(int d, int n) { return 0x4E080C00U | ((uint32_t)n << 5) | (uint32_t)d; }
static inline uint32_t ja_movi_16b(int d, uint32_t imm8) { return 0x4F00E400U | (((imm8 >> 5) & 7U) << 16) | ((imm8 & 31U) << 5) | (uint32_t)d; }
static inline uint32_t ja_ext_16b(int d, int n, int m, int imm4) { return 0x6E000000U | ((uint32_t)m << 16) | ((uint32_t)(imm4 & 15) << 11) | ((uint32_t)n << 5) | (uint32_t)d; }
static inline uint32_t ja_fcvtl_4s(int d, int n) { return 0x0E217800U | ((uint32_t)n << 5) | (uint32_t)d; }
static inline uint32_t ja_fcvtl2_4s(int d, int n) { return 0x4E217800U | ((uint32_t)n << 5) | (uint32_t)d; }
static inline uint32_t ja_fmla_4s(int d, int n, int m) { return 0x4E20CC00U | ((uint32_t)m << 16) | ((uint32_t)n << 5) | (uint32_t)d; }
static inline uint32_t ja_fadd_4s(int d, int n, int m) { return 0x4E20D400U | ((uint32_t)m << 16) | ((uint32_t)n << 5) | (uint32_t)d; }
static inline uint32_t ja_fsub_4s(int d, int n, int m) { return 0x4EA0D400U | ((uint32_t)m << 16) | ((uint32_t)n << 5) | (uint32_t)d; }
static inline uint32_t ja_fmul_4s(int d, int n, int m) { return 0x6E20DC00U | ((uint32_t)m << 16) | ((uint32_t)n << 5) | (uint32_t)d; }
static inline uint32_t ja_fabs_4s(int d, int n) { return 0x4EA0F800U | ((uint32_t)n << 5) | (uint32_t)d; }
static inline uint32_t ja_fneg_4s(int d, int n) { return 0x6EA0F800U | ((uint32_t)n << 5) | (uint32_t)d; }
static inline uint32_t ja_fmax_4s(int d, int n, int m) { return 0x4E20F400U | ((uint32_t)m << 16) | ((uint32_t)n << 5) | (uint32_t)d; }
static inline uint32_t ja_fmaxv_4s(int d, int n) { return 0x6E30F800U | ((uint32_t)n << 5) | (uint32_t)d; }
static inline uint32_t ja_fcvtns_4s(int d, int n) { return 0x4E21A800U | ((uint32_t)n << 5) | (uint32_t)d; }
static inline uint32_t ja_addp_4s(int d, int n, int m) { return 0x4EA0BC00U | ((uint32_t)m << 16) | ((uint32_t)n << 5) | (uint32_t)d; }
static inline uint32_t ja_mul_4s(int d, int n, int m) { return 0x4EA09C00U | ((uint32_t)m << 16) | ((uint32_t)n << 5) | (uint32_t)d; }
static inline uint32_t ja_mla_4s(int d, int n, int m) { return 0x4EA09400U | ((uint32_t)m << 16) | ((uint32_t)n << 5) | (uint32_t)d; }
static inline uint32_t ja_scvtf_4s(int d, int n) { return 0x4E21D800U | ((uint32_t)n << 5) | (uint32_t)d; }
static inline uint32_t ja_dup_4s_s0(int d, int n) { return 0x4E040400U | ((uint32_t)n << 5) | (uint32_t)d; }
static inline uint32_t ja_ins_s_w(int d, int n, int lane) { return 0x4E041C00U | ((uint32_t)(lane & 3) << 19) | ((uint32_t)n << 5) | (uint32_t)d; }
static inline uint32_t ja_ins_s_s(int d, int n, int dst, int src) { return 0x6E040400U | ((uint32_t)(dst & 3) << 19) | ((uint32_t)(src & 3) << 13) | ((uint32_t)n << 5) | (uint32_t)d; }
static inline uint32_t ja_ldr_w_r_s(int t, int n, int m) { return 0xB8606800U | ((uint32_t)m << 16) | ((uint32_t)n << 5) | (uint32_t)t; }
static inline uint32_t ja_str_s_r2(int t, int n, int m) { return 0xBC206800U | ((uint32_t)m << 16) | ((uint32_t)n << 5) | (uint32_t)t; }
static inline uint32_t ja_mov16b(int d, int n) { return 0x4EA01C00U | ((uint32_t)n << 16) | ((uint32_t)n << 5) | (uint32_t)d; }
static inline uint32_t ja_rev32_16b(int d, int n) { return 0x6E200800U | ((uint32_t)n << 5) | (uint32_t)d; }
static inline uint32_t ja_sha256h(int d, int n, int m) { return 0x5E004000U | ((uint32_t)m << 16) | ((uint32_t)n << 5) | (uint32_t)d; }
static inline uint32_t ja_sha256h2(int d, int n, int m) { return 0x5E005000U | ((uint32_t)m << 16) | ((uint32_t)n << 5) | (uint32_t)d; }
static inline uint32_t ja_sha256su0(int d, int n) { return 0x5E282800U | ((uint32_t)n << 5) | (uint32_t)d; }
static inline uint32_t ja_sha256su1(int d, int n, int m) { return 0x5E006000U | ((uint32_t)m << 16) | ((uint32_t)n << 5) | (uint32_t)d; }

/* ---------------- System & Branch ---------------- */
#define JA_SVC 0xD4000001U
#define JA_RET 0xD65F03C0U

static inline void ja_b(JyAsm *a, const char *lbl) { ja_br(a, 0x14000000U, lbl, 26); }
static inline void ja_bl(JyAsm *a, const char *lbl) { ja_br(a, 0x94000000U, lbl, 26); }
static inline void ja_bcond(JyAsm *a, int cond, const char *lbl) {
    if ((strcmp(lbl, "jc_oob") == 0 || strncmp(lbl, "jc_err_", 7) == 0) && (cond & 0xF) < 14) {
        ja_e(a, 0x54000040U | (uint32_t)(cond ^ 1)); /* b.<inv> +8 */
        ja_b(a, lbl);
        return;
    }
    ja_br(a, 0x54000000U | (uint32_t)cond, lbl, 19);
}
static inline void ja_cbz(JyAsm *a, int r, const char *lbl) {
    if (strcmp(lbl, "jc_oob") == 0 || strncmp(lbl, "jc_err_", 7) == 0) {
        ja_e(a, 0xB5000040U | (uint32_t)r); /* cbnz r, +8 */
        ja_b(a, lbl);
        return;
    }
    ja_br(a, 0xB4000000U | (uint32_t)r, lbl, 19);
}
static inline void ja_cbnz(JyAsm *a, int r, const char *lbl) {
    if (strcmp(lbl, "jc_oob") == 0 || strncmp(lbl, "jc_err_", 7) == 0) {
        ja_e(a, 0xB4000040U | (uint32_t)r); /* cbz r, +8 */
        ja_b(a, lbl);
        return;
    }
    ja_br(a, 0xB5000000U | (uint32_t)r, lbl, 19);
}

static inline void ja_mov_f32(JyAsm *a, int sreg, float val, int tmp) {
    uint32_t bits;
    memcpy(&bits, &val, 4);
    ja_load_u64(a, tmp, bits);
    ja_e(a, ja_fmov_sw(sreg, tmp));
}
static inline void ja_mov_f64(JyAsm *a, int dreg, double val, int tmp) {
    uint64_t bits;
    memcpy(&bits, &val, 8);
    ja_load_u64(a, tmp, bits);
    ja_e(a, ja_fmov_dx(dreg, tmp));
}

static inline void ja_emit_ro_base(JyAsm *a, int r) {
    a->has_ro_patch = 1;
    a->ro_patch_idx = a->len;
    a->ro_patch_reg = r;
    ja_e(a, ja_movz(r, 0, 0));
    ja_e(a, ja_movk(r, 0, 1));
    ja_e(a, ja_movk(r, 0, 2));
    ja_e(a, ja_movk(r, 0, 3));
}

static inline void ja_add_imm_any(JyAsm *a, int d, int n, uint64_t imm, int tmp) {
    if (imm <= 4095ULL) {
        ja_e(a, ja_add_i(d, n, (uint32_t)imm));
    } else if (imm <= 0xFFFFFFULL && (imm & 0xFFFULL) == 0) {
        ja_e(a, ja_add_i_lsl12(d, n, (uint32_t)(imm >> 12)));
    } else {
        ja_load_u64(a, tmp, imm);
        ja_e(a, ja_add_r(d, n, tmp));
    }
}

/* ---------------- Little-endian ELF64 writer (W^X) ---------------- */
static inline void ja_w16(uint8_t *p, uint16_t v) {
    p[0] = (uint8_t)(v & 0xFFU); p[1] = (uint8_t)((v >> 8) & 0xFFU);
}
static inline void ja_w32(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFU); p[1] = (uint8_t)((v >> 8) & 0xFFU);
    p[2] = (uint8_t)((v >> 16) & 0xFFU); p[3] = (uint8_t)((v >> 24) & 0xFFU);
}
static inline void ja_w64(uint8_t *p, uint64_t v) {
    ja_w32(p, (uint32_t)(v & 0xFFFFFFFFULL));
    ja_w32(p + 4, (uint32_t)(v >> 32));
}

/* Returns 0 on success, -1 on error (a->err populated). */
static inline int ja_write_elf(JyAsm *a, const char *path, uint64_t *out_ro_va) {
    if (!ja_link(a)) return -1;
    const uint64_t BASE = 0x400000ULL;
    int has_ro = (a->ro_len > 0);
    uint64_t n_ph = has_ro ? 2ULL : 1ULL;
    uint64_t hdr_sz = 64ULL + 56ULL * n_ph;
    uint64_t code_bytes = (uint64_t)a->len * 4ULL;
    uint64_t code_end = hdr_sz + code_bytes;
    uint64_t ro_off = (code_end + 0xFFFULL) & ~0xFFFULL;
    uint64_t ro_va = BASE + ro_off;
    if (out_ro_va) *out_ro_va = ro_va;
    if (a->has_ro_patch) {
        size_t p = a->ro_patch_idx;
        int r = a->ro_patch_reg;
        a->w[p + 0] = ja_movz(r, (uint16_t)(ro_va & 0xFFFFULL), 0);
        a->w[p + 1] = ja_movk(r, (uint16_t)((ro_va >> 16) & 0xFFFFULL), 1);
        a->w[p + 2] = ja_movk(r, (uint16_t)((ro_va >> 32) & 0xFFFFULL), 2);
        a->w[p + 3] = ja_movk(r, (uint16_t)((ro_va >> 48) & 0xFFFFULL), 3);
    }

    uint8_t eh[64];
    memset(eh, 0, sizeof(eh));
    eh[0] = 0x7F; eh[1] = 'E'; eh[2] = 'L'; eh[3] = 'F';
    eh[4] = 2; eh[5] = 1; eh[6] = 1; eh[7] = 0;
    ja_w16(eh + 16, 2);             /* ET_EXEC */
    ja_w16(eh + 18, 183);           /* EM_AARCH64 */
    ja_w32(eh + 20, 1);             /* EV_CURRENT */
    ja_w64(eh + 24, BASE + hdr_sz); /* e_entry */
    ja_w64(eh + 32, 64);            /* e_phoff */
    ja_w16(eh + 52, 64);            /* e_ehsize */
    ja_w16(eh + 54, 56);            /* e_phentsize */
    ja_w16(eh + 56, (uint16_t)n_ph);/* e_phnum */
    ja_w16(eh + 58, 64);            /* e_shentsize */

    uint8_t ph_rx[56];
    memset(ph_rx, 0, sizeof(ph_rx));
    ja_w32(ph_rx + 0, 1);           /* PT_LOAD */
    ja_w32(ph_rx + 4, 5);           /* PF_R | PF_X */
    ja_w64(ph_rx + 8, 0);
    ja_w64(ph_rx + 16, BASE);
    ja_w64(ph_rx + 24, BASE);
    ja_w64(ph_rx + 32, code_end);
    ja_w64(ph_rx + 40, code_end);
    ja_w64(ph_rx + 48, 0x1000);

    FILE *f = fopen(path, "wb");
    if (!f) {
        snprintf(a->err, sizeof(a->err), "cannot open output file: %s", path);
        a->failed = 1;
        return -1;
    }
    int ok = (fwrite(eh, 1, 64, f) == 64 && fwrite(ph_rx, 1, 56, f) == 56);
    if (ok && has_ro) {
        uint8_t ph_ro[56];
        memset(ph_ro, 0, sizeof(ph_ro));
        ja_w32(ph_ro + 0, 1);       /* PT_LOAD */
        ja_w32(ph_ro + 4, 4);       /* PF_R */
        ja_w64(ph_ro + 8, ro_off);
        ja_w64(ph_ro + 16, ro_va);
        ja_w64(ph_ro + 24, ro_va);
        ja_w64(ph_ro + 32, (uint64_t)a->ro_len);
        ja_w64(ph_ro + 40, (uint64_t)a->ro_len);
        ja_w64(ph_ro + 48, 0x1000);
        ok = (fwrite(ph_ro, 1, 56, f) == 56);
    }
    if (ok) {
        for (size_t i = 0; i < a->len; i++) {
            uint8_t b[4];
            ja_w32(b, a->w[i]);
            if (fwrite(b, 1, 4, f) != 4) { ok = 0; break; }
        }
    }
    if (ok && has_ro) {
        uint64_t pad = ro_off - code_end;
        uint8_t zero[256] = {0};
        while (pad > 0) {
            size_t chunk = pad > sizeof(zero) ? sizeof(zero) : (size_t)pad;
            if (fwrite(zero, 1, chunk, f) != chunk) { ok = 0; break; }
            pad -= chunk;
        }
        if (ok && fwrite(a->ro, 1, a->ro_len, f) != a->ro_len) ok = 0;
    }
    if (fclose(f) != 0) ok = 0;
    if (!ok) {
        snprintf(a->err, sizeof(a->err), "write error: %s", path);
        a->failed = 1;
        return -1;
    }
    chmod(path, 0755);
    return 0;
}

#endif /* JYASM_H */
