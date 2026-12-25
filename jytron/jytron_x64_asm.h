/*
 * jytron_x64_asm.h — Pure C11 x86_64 assembler + strict W^X zero-libc ELF64 writer.
 * Mirrors native/jyasm.h: PT_LOAD #1 PF_R|PF_X, PT_LOAD #2 PF_R (optional rodata).
 * No PT_INTERP, no PF_W|PF_X, no libc.
 */
#ifndef JYTRON_X64_ASM_H
#define JYTRON_X64_ASM_H

#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <sys/stat.h>

enum {
    X_RAX=0, X_RCX=1, X_RDX=2, X_RBX=3, X_RSP=4, X_RBP=5, X_RSI=6, X_RDI=7,
    X_R8=8,  X_R9=9,  X_R10=10, X_R11=11, X_R12=12, X_R13=13, X_R14=14, X_R15=15
};

enum {
    XC_O=0x0, XC_B=0x2, XC_AE=0x3, XC_E=0x4, XC_NE=0x5, XC_BE=0x6, XC_A=0x7,
    XC_S=0x8, XC_L=0xC, XC_GE=0xD, XC_LE=0xE, XC_G=0xF
};

typedef struct { char name[64]; size_t off; } X64Label;
typedef struct { size_t off; char target[64]; int is_ro_imm64; size_t ro_off; } X64Fix;

typedef struct {
    uint8_t *code;
    size_t len, cap;
    uint8_t *ro;
    size_t ro_len, ro_cap;
    X64Label *labels;
    int n_labels, cap_labels;
    X64Fix *fixes;
    int n_fixes, cap_fixes;
    char err[256];
} X64Asm;

static inline void xa_init(X64Asm *a) { memset(a, 0, sizeof(*a)); }
static inline void xa_free(X64Asm *a) {
    free(a->code); free(a->ro); free(a->labels); free(a->fixes);
    memset(a, 0, sizeof(*a));
}

static inline void xa_b(X64Asm *a, uint8_t b) {
    if (a->len + 1 > a->cap) {
        size_t nc = a->cap ? a->cap * 2 : 4096;
        a->code = (uint8_t *)realloc(a->code, nc);
        a->cap = nc;
    }
    a->code[a->len++] = b;
}
static inline void xa_bytes(X64Asm *a, const void *p, size_t n) {
    const uint8_t *s = (const uint8_t *)p;
    for (size_t i = 0; i < n; i++) xa_b(a, s[i]);
}
static inline void xa_u32(X64Asm *a, uint32_t v) { xa_bytes(a, &v, 4); }
static inline void xa_u64(X64Asm *a, uint64_t v) { xa_bytes(a, &v, 8); }
static inline void xa_i32(X64Asm *a, int32_t v)  { xa_bytes(a, &v, 4); }

static inline size_t xa_ro_add(X64Asm *a, const void *p, size_t n, size_t align) {
    if (align > 1) {
        size_t pad = (align - (a->ro_len % align)) % align;
        for (size_t i = 0; i < pad; i++) {
            if (a->ro_len + 1 > a->ro_cap) {
                a->ro_cap = a->ro_cap ? a->ro_cap * 2 : 1024;
                a->ro = (uint8_t *)realloc(a->ro, a->ro_cap);
            }
            a->ro[a->ro_len++] = 0;
        }
    }
    size_t off = a->ro_len;
    while (a->ro_len + n > a->ro_cap) {
        a->ro_cap = a->ro_cap ? a->ro_cap * 2 : 1024;
        a->ro = (uint8_t *)realloc(a->ro, a->ro_cap);
    }
    if (n > 0) memcpy(a->ro + off, p, n);
    a->ro_len += n;
    return off;
}

static inline void xa_label(X64Asm *a, const char *name) {
    if (a->n_labels + 1 > a->cap_labels) {
        a->cap_labels = a->cap_labels ? a->cap_labels * 2 : 64;
        a->labels = (X64Label *)realloc(a->labels, (size_t)a->cap_labels * sizeof(X64Label));
    }
    X64Label *l = &a->labels[a->n_labels++];
    strncpy(l->name, name, 63); l->name[63] = 0;
    l->off = a->len;
}

static inline void xa_add_fix(X64Asm *a, size_t off, const char *target, int is_ro, size_t ro_off) {
    if (a->n_fixes + 1 > a->cap_fixes) {
        a->cap_fixes = a->cap_fixes ? a->cap_fixes * 2 : 128;
        a->fixes = (X64Fix *)realloc(a->fixes, (size_t)a->cap_fixes * sizeof(X64Fix));
    }
    X64Fix *f = &a->fixes[a->n_fixes++];
    f->off = off; f->is_ro_imm64 = is_ro; f->ro_off = ro_off;
    if (target) { strncpy(f->target, target, 63); f->target[63] = 0; }
    else f->target[0] = 0;
}

static inline void xa_rex(X64Asm *a, int w, int reg, int rm, int force) {
    uint8_t r = 0x40u | (w ? 8u : 0u) | ((reg >> 3) ? 4u : 0u) | ((rm >> 3) ? 1u : 0u);
    if (r != 0x40u || force) xa_b(a, r);
}
static inline uint8_t xa_mrm(int mod, int reg, int rm) {
    return (uint8_t)(((mod & 3) << 6) | ((reg & 7) << 3) | (rm & 7));
}
static inline void xa_disp_rm(X64Asm *a, int reg, int base, int32_t disp) {
    xa_b(a, xa_mrm(2, reg, base));
    if ((base & 7) == 4) xa_b(a, 0x24u); /* SIB for RSP/R12 */
    xa_i32(a, disp);
}

static inline void xa_mov_r64_imm(X64Asm *a, int dst, uint64_t imm) {
    if (imm == 0) {
        xa_rex(a, 0, dst, dst, 0); xa_b(a, 0x31); xa_b(a, xa_mrm(3, dst, dst));
    } else if (imm <= 0xFFFFFFFFULL) {
        if (dst >= 8) xa_b(a, 0x41);
        xa_b(a, (uint8_t)(0xB8 + (dst & 7))); xa_u32(a, (uint32_t)imm);
    } else {
        xa_rex(a, 1, 0, dst, 0);
        xa_b(a, (uint8_t)(0xB8 + (dst & 7))); xa_u64(a, imm);
    }
}
static inline void xa_mov_r64_ro(X64Asm *a, int dst, size_t ro_off) {
    xa_rex(a, 1, 0, dst, 0);
    xa_b(a, (uint8_t)(0xB8 + (dst & 7)));
    xa_add_fix(a, a->len, NULL, 1, ro_off);
    xa_u64(a, 0);
}
static inline void xa_mov_r64_r64(X64Asm *a, int dst, int src) {
    if (dst == src) return;
    xa_rex(a, 1, src, dst, 0); xa_b(a, 0x89); xa_b(a, xa_mrm(3, src, dst));
}
static inline void xa_add_r64_r64(X64Asm *a, int dst, int src) {
    xa_rex(a, 1, src, dst, 0); xa_b(a, 0x01); xa_b(a, xa_mrm(3, src, dst));
}
static inline void xa_sub_r64_r64(X64Asm *a, int dst, int src) {
    xa_rex(a, 1, src, dst, 0); xa_b(a, 0x29); xa_b(a, xa_mrm(3, src, dst));
}
static inline void xa_and_r64_r64(X64Asm *a, int dst, int src) {
    xa_rex(a, 1, src, dst, 0); xa_b(a, 0x21); xa_b(a, xa_mrm(3, src, dst));
}
static inline void xa_or_r64_r64(X64Asm *a, int dst, int src) {
    xa_rex(a, 1, src, dst, 0); xa_b(a, 0x09); xa_b(a, xa_mrm(3, src, dst));
}
static inline void xa_xor_r64_r64(X64Asm *a, int dst, int src) {
    xa_rex(a, 1, src, dst, 0); xa_b(a, 0x31); xa_b(a, xa_mrm(3, src, dst));
}
static inline void xa_add_r64_imm(X64Asm *a, int dst, int32_t imm) {
    if (imm == 0) return;
    xa_rex(a, 1, 0, dst, 0); xa_b(a, 0x81); xa_b(a, xa_mrm(3, 0, dst)); xa_i32(a, imm);
}
static inline void xa_sub_r64_imm(X64Asm *a, int dst, int32_t imm) {
    if (imm == 0) return;
    xa_rex(a, 1, 0, dst, 0); xa_b(a, 0x81); xa_b(a, xa_mrm(3, 5, dst)); xa_i32(a, imm);
}
static inline void xa_and_r64_imm(X64Asm *a, int dst, int32_t imm) {
    xa_rex(a, 1, 0, dst, 0); xa_b(a, 0x81); xa_b(a, xa_mrm(3, 4, dst)); xa_i32(a, imm);
}
static inline void xa_shl_r64_imm(X64Asm *a, int dst, uint8_t sh) {
    xa_rex(a, 1, 0, dst, 0); xa_b(a, 0xC1); xa_b(a, xa_mrm(3, 4, dst)); xa_b(a, sh);
}
static inline void xa_shr_r64_imm(X64Asm *a, int dst, uint8_t sh) {
    xa_rex(a, 1, 0, dst, 0); xa_b(a, 0xC1); xa_b(a, xa_mrm(3, 5, dst)); xa_b(a, sh);
}
static inline void xa_shr_r32_imm(X64Asm *a, int dst, uint8_t sh) {
    xa_rex(a, 0, 0, dst, 0); xa_b(a, 0xC1); xa_b(a, xa_mrm(3, 5, dst)); xa_b(a, sh);
}
static inline void xa_ror_r32_imm(X64Asm *a, int dst, uint8_t sh) {
    xa_rex(a, 0, 0, dst, 0); xa_b(a, 0xC1); xa_b(a, xa_mrm(3, 1, dst)); xa_b(a, sh);
}
static inline void xa_add_r32_r32(X64Asm *a, int dst, int src) {
    xa_rex(a, 0, src, dst, 0); xa_b(a, 0x01); xa_b(a, xa_mrm(3, src, dst));
}
static inline void xa_xor_r32_r32(X64Asm *a, int dst, int src) {
    xa_rex(a, 0, src, dst, 0); xa_b(a, 0x31); xa_b(a, xa_mrm(3, src, dst));
}
static inline void xa_and_r32_r32(X64Asm *a, int dst, int src) {
    xa_rex(a, 0, src, dst, 0); xa_b(a, 0x21); xa_b(a, xa_mrm(3, src, dst));
}
static inline void xa_not_r32(X64Asm *a, int dst) {
    xa_rex(a, 0, 0, dst, 0); xa_b(a, 0xF7); xa_b(a, xa_mrm(3, 2, dst));
}
static inline void xa_imul_r64_r64(X64Asm *a, int dst, int src) {
    xa_rex(a, 1, dst, src, 0); xa_b(a, 0x0F); xa_b(a, 0xAF); xa_b(a, xa_mrm(3, dst, src));
}
static inline void xa_neg_r64(X64Asm *a, int dst) {
    xa_rex(a, 1, 0, dst, 0); xa_b(a, 0xF7); xa_b(a, xa_mrm(3, 3, dst));
}
static inline void xa_cqo(X64Asm *a) { xa_b(a, 0x48); xa_b(a, 0x99); }
static inline void xa_idiv_r64(X64Asm *a, int rm) {
    xa_rex(a, 1, 0, rm, 0); xa_b(a, 0xF7); xa_b(a, xa_mrm(3, 7, rm));
}
static inline void xa_div_r64(X64Asm *a, int rm) {
    xa_rex(a, 1, 0, rm, 0); xa_b(a, 0xF7); xa_b(a, xa_mrm(3, 6, rm));
}
static inline void xa_cmp_r64_r64(X64Asm *a, int lhs, int rhs) {
    xa_rex(a, 1, rhs, lhs, 0); xa_b(a, 0x39); xa_b(a, xa_mrm(3, rhs, lhs));
}
static inline void xa_cmp_r64_imm(X64Asm *a, int lhs, int32_t imm) {
    xa_rex(a, 1, 0, lhs, 0); xa_b(a, 0x81); xa_b(a, xa_mrm(3, 7, lhs)); xa_i32(a, imm);
}
static inline void xa_test_r64(X64Asm *a, int r) {
    xa_rex(a, 1, r, r, 0); xa_b(a, 0x85); xa_b(a, xa_mrm(3, r, r));
}
static inline void xa_cmov(X64Asm *a, int cc, int dst, int src) {
    xa_rex(a, 1, dst, src, 0); xa_b(a, 0x0F); xa_b(a, (uint8_t)(0x40 + cc)); xa_b(a, xa_mrm(3, dst, src));
}
static inline void xa_push(X64Asm *a, int r) {
    if (r >= 8) xa_b(a, 0x41);
    xa_b(a, (uint8_t)(0x50 + (r & 7)));
}
static inline void xa_pop(X64Asm *a, int r) {
    if (r >= 8) xa_b(a, 0x41);
    xa_b(a, (uint8_t)(0x58 + (r & 7)));
}
static inline void xa_ret(X64Asm *a) { xa_b(a, 0xC3); }
static inline void xa_syscall(X64Asm *a) { xa_b(a, 0x0F); xa_b(a, 0x05); }
static inline void xa_lea(X64Asm *a, int dst, int base, int32_t disp) {
    xa_rex(a, 1, dst, base, 0); xa_b(a, 0x8D); xa_disp_rm(a, dst, base, disp);
}
static inline void xa_load64(X64Asm *a, int dst, int base, int32_t disp) {
    xa_rex(a, 1, dst, base, 0); xa_b(a, 0x8B); xa_disp_rm(a, dst, base, disp);
}
static inline void xa_store64(X64Asm *a, int base, int32_t disp, int src) {
    xa_rex(a, 1, src, base, 0); xa_b(a, 0x89); xa_disp_rm(a, src, base, disp);
}
static inline void xa_load32u(X64Asm *a, int dst, int base, int32_t disp) {
    xa_rex(a, 0, dst, base, 0); xa_b(a, 0x8B); xa_disp_rm(a, dst, base, disp);
}
static inline void xa_store32(X64Asm *a, int base, int32_t disp, int src) {
    xa_rex(a, 0, src, base, 0); xa_b(a, 0x89); xa_disp_rm(a, src, base, disp);
}
static inline void xa_load8u(X64Asm *a, int dst, int base, int32_t disp) {
    xa_rex(a, 0, dst, base, 0); xa_b(a, 0x0F); xa_b(a, 0xB6); xa_disp_rm(a, dst, base, disp);
}
static inline void xa_load8s(X64Asm *a, int dst, int base, int32_t disp) {
    xa_rex(a, 1, dst, base, 0); xa_b(a, 0x0F); xa_b(a, 0xBE); xa_disp_rm(a, dst, base, disp);
}
static inline void xa_store8(X64Asm *a, int base, int32_t disp, int src) {
    int force = (src >= 4 && src <= 7);
    xa_rex(a, 0, src, base, force); xa_b(a, 0x88); xa_disp_rm(a, src, base, disp);
}
static inline void xa_store16(X64Asm *a, int base, int32_t disp, int src) {
    xa_b(a, 0x66); xa_rex(a, 0, src, base, 0); xa_b(a, 0x89); xa_disp_rm(a, src, base, disp);
}
static inline void xa_jmp(X64Asm *a, const char *lbl) {
    xa_b(a, 0xE9); xa_add_fix(a, a->len, lbl, 0, 0); xa_u32(a, 0);
}
static inline void xa_call(X64Asm *a, const char *lbl) {
    xa_b(a, 0xE8); xa_add_fix(a, a->len, lbl, 0, 0); xa_u32(a, 0);
}
static inline void xa_jcc(X64Asm *a, int cc, const char *lbl) {
    xa_b(a, 0x0F); xa_b(a, (uint8_t)(0x80 + cc)); xa_add_fix(a, a->len, lbl, 0, 0); xa_u32(a, 0);
}
/* SSE2 scalar double helpers (xmm0 = dst, xmm1 = src) */
static inline void xa_movq_xmm_r64(X64Asm *a, int xmm, int gpr) {
    xa_b(a, 0x66); xa_rex(a, 1, xmm, gpr, 0); xa_b(a, 0x0F); xa_b(a, 0x6E); xa_b(a, xa_mrm(3, xmm, gpr));
}
static inline void xa_movq_r64_xmm(X64Asm *a, int gpr, int xmm) {
    xa_b(a, 0x66); xa_rex(a, 1, xmm, gpr, 0); xa_b(a, 0x0F); xa_b(a, 0x7E); xa_b(a, xa_mrm(3, xmm, gpr));
}
static inline void xa_sd_op(X64Asm *a, uint8_t op, int dst, int src) {
    /* F2 0F op modrm (58=add, 5C=sub, 59=mul, 5E=div) */
    xa_b(a, 0xF2); xa_rex(a, 0, dst, src, 0); xa_b(a, 0x0F); xa_b(a, op); xa_b(a, xa_mrm(3, dst, src));
}
static inline void xa_cvtsi2sd(X64Asm *a, int xmm, int gpr) {
    xa_b(a, 0xF2); xa_rex(a, 1, xmm, gpr, 0); xa_b(a, 0x0F); xa_b(a, 0x2A); xa_b(a, xa_mrm(3, xmm, gpr));
}
static inline void xa_cvttsd2si(X64Asm *a, int gpr, int xmm) {
    xa_b(a, 0xF2); xa_rex(a, 1, gpr, xmm, 0); xa_b(a, 0x0F); xa_b(a, 0x2C); xa_b(a, xa_mrm(3, gpr, xmm));
}
static inline void xa_comisd(X64Asm *a, int x1, int x2) {
    xa_b(a, 0x66); xa_rex(a, 0, x1, x2, 0); xa_b(a, 0x0F); xa_b(a, 0x2F); xa_b(a, xa_mrm(3, x1, x2));
}
static inline void xa_bswap32(X64Asm *a, int r) {
    xa_rex(a, 0, 0, r, 0); xa_b(a, 0x0F); xa_b(a, (uint8_t)(0xC8 + (r & 7)));
}
/* v2.0.0 SSE2/SSE4.1/AVX2/system helpers (all objdump-verified!) */
static inline void xa_sar_r64_imm(X64Asm *a, int dst, uint8_t sh) {
    xa_rex(a, 1, 0, dst, 0); xa_b(a, 0xC1); xa_b(a, xa_mrm(3, 7, dst)); xa_b(a, sh);
}
static inline void xa_movsxd(X64Asm *a, int dst, int src) {
    xa_rex(a, 1, dst, src, 0); xa_b(a, 0x63); xa_b(a, xa_mrm(3, dst, src));
}
static inline void xa_pause(X64Asm *a) { xa_b(a, 0xF3); xa_b(a, 0x90); }
static inline void xa_mfence(X64Asm *a) { xa_b(a, 0x0F); xa_b(a, 0xAE); xa_b(a, 0xF0); }
static inline void xa_rep_stosq(X64Asm *a) { xa_b(a, 0xF3); xa_b(a, 0x48); xa_b(a, 0xAB); }
static inline void xa_rep_stosb(X64Asm *a) { xa_b(a, 0xF3); xa_b(a, 0xAA); }
static inline void xa_cpuid(X64Asm *a) { xa_b(a, 0x0F); xa_b(a, 0xA2); }
static inline void xa_xgetbv(X64Asm *a) { xa_b(a, 0x0F); xa_b(a, 0x01); xa_b(a, 0xD0); }
static inline void xa_sqrtsd(X64Asm *a, int dst, int src) {
    xa_b(a, 0xF2); xa_rex(a, 0, dst, src, 0); xa_b(a, 0x0F); xa_b(a, 0x51); xa_b(a, xa_mrm(3, dst, src));
}
static inline void xa_minsd(X64Asm *a, int dst, int src) {
    xa_b(a, 0xF2); xa_rex(a, 0, dst, src, 0); xa_b(a, 0x0F); xa_b(a, 0x5D); xa_b(a, xa_mrm(3, dst, src));
}
static inline void xa_maxsd(X64Asm *a, int dst, int src) {
    xa_b(a, 0xF2); xa_rex(a, 0, dst, src, 0); xa_b(a, 0x0F); xa_b(a, 0x5F); xa_b(a, xa_mrm(3, dst, src));
}
static inline void xa_cvtsd2si(X64Asm *a, int gpr, int xmm) {
    xa_b(a, 0xF2); xa_rex(a, 1, gpr, xmm, 0); xa_b(a, 0x0F); xa_b(a, 0x2D); xa_b(a, xa_mrm(3, gpr, xmm));
}
static inline void xa_load8u_idx(X64Asm *a, int dst, int base, int idx) {
    /* movzx dst, byte [base + idx] */
    uint8_t rex = 0x40u | ((dst >> 3) ? 4u : 0u) | ((idx >> 3) ? 2u : 0u) | ((base >> 3) ? 1u : 0u);
    if (rex != 0x40u) xa_b(a, rex);
    xa_b(a, 0x0F); xa_b(a, 0xB6);
    int mod = ((base & 7) == 5) ? 1 : 0;
    xa_b(a, xa_mrm(mod, dst, 4));
    xa_b(a, (uint8_t)(((idx & 7) << 3) | (base & 7)));
    if (mod == 1) xa_b(a, 0);
}
static inline void xa_store8_idx(X64Asm *a, int base, int idx, int src) {
    uint8_t rex = 0x40u | ((src >> 3) ? 4u : 0u) | ((idx >> 3) ? 2u : 0u) | ((base >> 3) ? 1u : 0u);
    if (rex != 0x40u || (src >= 4 && src <= 7)) xa_b(a, rex);
    xa_b(a, 0x88);
    int mod = ((base & 7) == 5) ? 1 : 0;
    xa_b(a, xa_mrm(mod, src, 4));
    xa_b(a, (uint8_t)(((idx & 7) << 3) | (base & 7)));
    if (mod == 1) xa_b(a, 0);
}
static inline void xa_load32u_s4(X64Asm *a, int dst, int base, int idx) {
    /* mov dst32, [base + idx*4] */
    uint8_t rex = 0x40u | ((dst >> 3) ? 4u : 0u) | ((idx >> 3) ? 2u : 0u) | ((base >> 3) ? 1u : 0u);
    if (rex != 0x40u) xa_b(a, rex);
    xa_b(a, 0x8B);
    int mod = ((base & 7) == 5) ? 1 : 0;
    xa_b(a, xa_mrm(mod, dst, 4));
    xa_b(a, (uint8_t)(0x80u | ((idx & 7) << 3) | (base & 7)));
    if (mod == 1) xa_b(a, 0);
}
/* Atomic xchg dword [base], src32 (release store) */
static inline void xa_xchg32_mem(X64Asm *a, int base, int src) {
    xa_rex(a, 0, src, base, 0);
    xa_b(a, 0x87); xa_disp_rm(a, src, base, 0);
}
/* AVX2 verified dot-product kernel emitters (objdump-verified encodings!) */
static inline void xa_avx2_zero_ymm0(X64Asm *a) {
    static const uint8_t b[] = {0xC5, 0xFD, 0xEF, 0xC0}; /* vpxor ymm0,ymm0,ymm0 */
    xa_bytes(a, b, sizeof(b));
}
static inline void xa_avx2_ones_ymm6(X64Asm *a) {
    static const uint8_t b[] = {
        0xC5, 0xCD, 0x75, 0xF6,       /* vpcmpeqw ymm6,ymm6,ymm6 */
        0xC5, 0xCD, 0x71, 0xD6, 0x0F  /* vpsrlw ymm6,ymm6,15 -> 16 x i16(1) */
    };
    xa_bytes(a, b, sizeof(b));
}
static inline void xa_avx2_s4_mac32_rsi_rdi(X64Asm *a) {
    /* Loads 32 bytes from [rsi] and [rdi], accumulates signed s4 dot into ymm0 (8 x i32). */
    static const uint8_t b[] = {
        0xC5, 0xFE, 0x6F, 0x0E,       /* vmovdqu ymm1, [rsi] */
        0xC5, 0xFE, 0x6F, 0x17,       /* vmovdqu ymm2, [rdi] */
        0xC4, 0xE2, 0x7D, 0x1C, 0xD9, /* vpabsb ymm3, ymm1 */
        0xC4, 0xE2, 0x6D, 0x08, 0xE1, /* vpsignb ymm4, ymm2, ymm1 */
        0xC4, 0xE2, 0x65, 0x04, 0xDC, /* vpmaddubsw ymm3, ymm3, ymm4 */
        0xC5, 0xE5, 0xF5, 0xDE,       /* vpmaddwd ymm3, ymm3, ymm6 */
        0xC5, 0xFD, 0xFE, 0xC3        /* vpaddd ymm0, ymm0, ymm3 */
    };
    xa_bytes(a, b, sizeof(b));
}
static inline void xa_avx2_hsum_ymm0_to_rax(X64Asm *a) {
    static const uint8_t b[] = {
        0xC4, 0xE3, 0x7D, 0x39, 0xC1, 0x01, /* vextracti128 xmm1, ymm0, 1 */
        0xC5, 0xF9, 0xFE, 0xC1,             /* vpaddd xmm0, xmm0, xmm1 */
        0xC4, 0xE2, 0x79, 0x02, 0xC0,       /* vphaddd xmm0, xmm0, xmm0 */
        0xC4, 0xE2, 0x79, 0x02, 0xC0,       /* vphaddd xmm0, xmm0, xmm0 */
        0xC5, 0xF9, 0x7E, 0xC0,             /* vmovd eax, xmm0 */
        0xC5, 0xF8, 0x77,                   /* vzeroupper */
        0x48, 0x63, 0xC0                    /* movsxd rax, eax */
    };
    xa_bytes(a, b, sizeof(b));
}
static inline void xa_vzeroupper(X64Asm *a) {
    xa_b(a, 0xC5); xa_b(a, 0xF8); xa_b(a, 0x77);
}

static inline int xa_write_elf(X64Asm *a, const char *path) {
    uint64_t base_va = 0x400000ULL;
    int has_ro = (a->ro_len > 0);
    uint64_t phnum = has_ro ? 2ULL : 1ULL;
    uint64_t hdr_sz = 64ULL + phnum * 56ULL;
    uint64_t text_foff = hdr_sz;
    uint64_t text_va = base_va + text_foff;
    uint64_t ro_foff = (text_foff + a->len + 0xFFFULL) & ~0xFFFULL;
    uint64_t ro_va = base_va + ro_foff;

    /* Resolve fixes */
    for (int i = 0; i < a->n_fixes; i++) {
        X64Fix *f = &a->fixes[i];
        if (f->is_ro_imm64) {
            uint64_t addr = ro_va + f->ro_off;
            memcpy(a->code + f->off, &addr, 8);
        } else {
            int found = 0;
            for (int j = 0; j < a->n_labels; j++) {
                if (strcmp(a->labels[j].name, f->target) == 0) {
                    int32_t rel = (int32_t)((int64_t)a->labels[j].off - (int64_t)(f->off + 4));
                    memcpy(a->code + f->off, &rel, 4);
                    found = 1; break;
                }
            }
            if (!found) {
                snprintf(a->err, sizeof(a->err), "x86_64 unresolved label '%s'", f->target);
                return -1;
            }
        }
    }

    uint64_t total_sz = has_ro ? (ro_foff + a->ro_len) : (text_foff + a->len);
    uint8_t *buf = (uint8_t *)calloc(1, total_sz);
    if (!buf) { snprintf(a->err, sizeof(a->err), "oom"); return -1; }

    /* ELF64 Header */
    buf[0] = 0x7F; buf[1] = 'E'; buf[2] = 'L'; buf[3] = 'F';
    buf[4] = 2; buf[5] = 1; buf[6] = 1;
    uint16_t e_type = 2, e_machine = 62 /* EM_X86_64 */;
    uint32_t e_ver = 1;
    uint64_t e_entry = text_va, e_phoff = 64ULL;
    uint16_t e_ehsize = 64, e_phentsize = 56, e_phnum = (uint16_t)phnum;
    memcpy(buf + 16, &e_type, 2); memcpy(buf + 18, &e_machine, 2);
    memcpy(buf + 20, &e_ver, 4); memcpy(buf + 24, &e_entry, 8);
    memcpy(buf + 32, &e_phoff, 8); memcpy(buf + 52, &e_ehsize, 2);
    memcpy(buf + 54, &e_phentsize, 2); memcpy(buf + 56, &e_phnum, 2);

    /* PT_LOAD #1: R|X (header + code) */
    uint32_t pt_load = 1, p_rx = 5; /* PF_R|PF_X */
    uint64_t seg1_off = 0, seg1_va = base_va, seg1_sz = text_foff + a->len, seg_align = 0x1000ULL;
    uint8_t *ph = buf + 64;
    memcpy(ph + 0, &pt_load, 4); memcpy(ph + 4, &p_rx, 4);
    memcpy(ph + 8, &seg1_off, 8); memcpy(ph + 16, &seg1_va, 8); memcpy(ph + 24, &seg1_va, 8);
    memcpy(ph + 32, &seg1_sz, 8); memcpy(ph + 40, &seg1_sz, 8); memcpy(ph + 48, &seg_align, 8);

    /* PT_LOAD #2: R only (rodata, strict W^X) */
    if (has_ro) {
        uint32_t p_r = 4; /* PF_R */
        uint64_t rsz = a->ro_len;
        uint8_t *ph2 = buf + 64 + 56;
        memcpy(ph2 + 0, &pt_load, 4); memcpy(ph2 + 4, &p_r, 4);
        memcpy(ph2 + 8, &ro_foff, 8); memcpy(ph2 + 16, &ro_va, 8); memcpy(ph2 + 24, &ro_va, 8);
        memcpy(ph2 + 32, &rsz, 8); memcpy(ph2 + 40, &rsz, 8); memcpy(ph2 + 48, &seg_align, 8);
        memcpy(buf + ro_foff, a->ro, a->ro_len);
    }
    memcpy(buf + text_foff, a->code, a->len);

    FILE *fp = fopen(path, "wb");
    if (!fp) { free(buf); snprintf(a->err, sizeof(a->err), "cannot open %s", path); return -1; }
    size_t nw = fwrite(buf, 1, total_sz, fp);
    fclose(fp); free(buf);
    if (nw != total_sz) { snprintf(a->err, sizeof(a->err), "short write"); return -1; }
    chmod(path, 0755);
    return 0;
}

#endif /* JYTRON_X64_ASM_H */
