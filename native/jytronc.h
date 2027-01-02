/*
 * Jytron Standalone AOT Compiler: Prog IR -> zero-libc AArch64 Linux ELF64.
 * Pure C11, zero Python, zero external dependencies.
 *
 * Runtime register convention:
 *   x19 : global variable table (16-byte tagged slots: [0]=tag, [8]=payload)
 *   x20 : eval stack pointer (grows UP by 16 bytes per tagged value)
 *   x21 : current function locals table (16-byte tagged slots on sp frame)
 *   x22 : quality mode (1 = "lossless" g64, 0 = "fast" per-token)
 *   x23 : read-only data segment VA (patched automatically by ja_write_elf)
 *   x28 : RW MAP_ANONYMOUS mmap arena base (zero-initialized)
 *
 * Tagged value representation (16 bytes):
 *   tag == 0 : signed 64-bit integer in payload
 *   tag == 1 : IEEE-754 binary64 double bits in payload
 */
#ifndef JYTRONC_H
#define JYTRONC_H

#include "jyasm.h"
#include "sha256.h"

/* Forward declarations provided by jytron.c before #include "jytronc.h". */
/* Uses: enum Op, Instr, FuncDef, Prog, OP_NAMES, jy_is_hex64, die, xcalloc, xrealloc, xstrdup */

typedef struct {
    char *name;
    enum { JC_I64 = 0, JC_F32, JC_PAK8, JC_I8, JC_HALF, JC_PAK } kind;
    int64_t len;
    uint64_t off;
    uint64_t nbytes;
} JcArr;

typedef struct {
    char *name;
    uint64_t off;
} JcSlot;

typedef struct {
    JcArr *arrs;
    size_t n_arrs, cap_arrs;
    JcSlot *globs;
    size_t n_globs, cap_globs;
    JcSlot *locals;
    size_t n_locals, cap_locals;
    int in_fn;
    int cur_fn_idx;
    int lbl_seq;
    uint64_t arena_cursor;
    uint64_t stack_off;
    uint64_t stack_bytes;
    uint64_t scratch_off; /* small scratch buffer for f32/i64/sha256 */
    int need_sha;
    int need_tr;
    int need_mt_dot;
    int need_arena;
    int need_vec;
    int need_mv;
    int need_p2;
    int need_pf;
    int need_fuse;
    int need_print_int;
    int need_print_flt;
    int need_print_str;
    uint64_t sha_k_ro_off;
    const Prog *pr;
    JyAsm *a;
    char err[256];
    int failed;
} JcCtx;

static inline void jc_fail(JcCtx *c, const char *fmt, ...) {
    if (c->failed) return;
    c->failed = 1;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(c->err, sizeof(c->err), fmt, ap);
    va_end(ap);
}

/* Emit a diagnostic to stderr and terminate with the VM's runtime status.
   The message is built backwards on the stack, so no libc or rodata relocation
   is needed in generated programs. */
static inline void jc_emit_error_text(JyAsm *a, const char *msg) {
    size_t n = strlen(msg);
    /* All built-in diagnostics and source identifiers fit in this frame. */
    if (n > 900) n = 900;
    ja_e(a, ja_sub_i(31, 31, 1024));
    ja_e(a, ja_add_i(9, 31, (uint32_t)(n - 1)));
    for (size_t i = n; i > 0; i--) {
        ja_e(a, ja_movz(2, (unsigned char)msg[i - 1], 0));
        ja_e(a, ja_strb(2, 9));
        ja_e(a, ja_sub_i(9, 9, 1));
    }
    ja_e(a, ja_add_i(1, 9, 1));
    ja_e(a, ja_movz(0, 2, 0));
    ja_e(a, ja_movz(2, (uint32_t)n, 0));
    ja_e(a, ja_movz(8, 64, 0));       /* SYS_write */
    ja_e(a, JA_SVC);
    ja_e(a, ja_add_i(31, 31, 1024));
    ja_e(a, ja_movz(0, 2, 0));
    ja_e(a, ja_movz(8, 94, 0));       /* SYS_exit_group */
    ja_e(a, JA_SVC);
}

static inline void jc_emit_cond_error(JyAsm *a, int cond, const char *msg) {
    size_t id = a->len;
    char le[48], lok[48];
    snprintf(le, sizeof(le), "jc_cond_err_%zu", id);
    snprintf(lok, sizeof(lok), "jc_cond_ok_%zu", id);
    ja_bcond(a, cond, le);
    ja_b(a, lok);
    ja_label(a, le);
    jc_emit_error_text(a, msg);
    ja_label(a, lok);
}

static inline void jc_emit_error_handler(JyAsm *a, const char *label, const char *msg) {
    ja_label(a, label);
    jc_emit_error_text(a, msg);
}

static inline uint64_t jc_align16(uint64_t x) { return (x + 15ULL) & ~15ULL; }

static inline uint64_t jc_pack_bytes(int64_t n) {
    int64_t blk = n / 32;
    int64_t rem = n % 32;
    return (uint64_t)(blk * 16 + (rem < 16 ? rem : 16));
}

static inline int jc_find_arr(const JcCtx *c, const char *name) {
    for (size_t i = 0; i < c->n_arrs; i++) {
        if (strcmp(c->arrs[i].name, name) == 0) return (int)i;
    }
    return -1;
}

static inline void jc_add_arr(JcCtx *c, const char *name, int kind, int64_t len) {
    if (len <= 0) { jc_fail(c, "invalid array size for '%s'", name); return; }
    if (jc_find_arr(c, name) >= 0) return;
    uint64_t nb = 0;
    switch (kind) {
        case JC_I64:  nb = (uint64_t)len * 8ULL; break;
        case JC_F32:  nb = (uint64_t)len * 4ULL; break;
        case JC_PAK8: nb = (uint64_t)len; break;
        case JC_I8:   nb = (uint64_t)len; break;
        case JC_HALF: nb = (uint64_t)len * 2ULL; break;
        case JC_PAK:  nb = jc_pack_bytes(len); break;
        default: jc_fail(c, "unknown array kind"); return;
    }
    if (c->n_arrs == c->cap_arrs) {
        c->cap_arrs = c->cap_arrs ? c->cap_arrs * 2 : 16;
        c->arrs = (JcArr *)xrealloc(c->arrs, c->cap_arrs * sizeof(JcArr));
    }
    JcArr *ar = &c->arrs[c->n_arrs++];
    ar->name = xstrdup(name);
    ar->kind = kind;
    ar->len = len;
    ar->off = c->arena_cursor;
    ar->nbytes = nb;
    c->arena_cursor = jc_align16(c->arena_cursor + nb);
}

static inline int jc_find_slot(const JcSlot *s, size_t n, const char *name) {
    for (size_t i = 0; i < n; i++) {
        if (strcmp(s[i].name, name) == 0) return (int)i;
    }
    return -1;
}

static inline uint64_t jc_get_or_add_glob(JcCtx *c, const char *name) {
    int idx = jc_find_slot(c->globs, c->n_globs, name);
    if (idx >= 0) return c->globs[idx].off;
    if (c->n_globs == c->cap_globs) {
        c->cap_globs = c->cap_globs ? c->cap_globs * 2 : 32;
        c->globs = (JcSlot *)xrealloc(c->globs, c->cap_globs * sizeof(JcSlot));
    }
    uint64_t off = (uint64_t)c->n_globs * 16ULL;
    c->globs[c->n_globs].name = xstrdup(name);
    c->globs[c->n_globs].off = off;
    c->n_globs++;
    return off;
}

static inline uint64_t jc_get_or_add_local(JcCtx *c, const char *name) {
    int idx = jc_find_slot(c->locals, c->n_locals, name);
    if (idx >= 0) return c->locals[idx].off;
    if (c->n_locals == c->cap_locals) {
        c->cap_locals = c->cap_locals ? c->cap_locals * 2 : 16;
        c->locals = (JcSlot *)xrealloc(c->locals, c->cap_locals * sizeof(JcSlot));
    }
    uint64_t off = (uint64_t)c->n_locals * 16ULL;
    c->locals[c->n_locals].name = xstrdup(name);
    c->locals[c->n_locals].off = off;
    c->n_locals++;
    return off;
}

static inline void jc_clear_locals(JcCtx *c) {
    for (size_t i = 0; i < c->n_locals; i++) free(c->locals[i].name);
    c->n_locals = 0;
}

static inline void jc_free_ctx(JcCtx *c) {
    for (size_t i = 0; i < c->n_arrs; i++) free(c->arrs[i].name);
    free(c->arrs);
    for (size_t i = 0; i < c->n_globs; i++) free(c->globs[i].name);
    free(c->globs);
    jc_clear_locals(c);
    free(c->locals);
}

/* ---------------- Low-level stack & memory helpers ---------------- */
static inline void jc_push_tagged(JyAsm *a, int r_tag, int r_val) {
    ja_e(a, ja_str_o(r_tag, 20, 0));
    ja_e(a, ja_str_o(r_val, 20, 8));
    ja_e(a, ja_add_i(20, 20, 16));
}

static inline void jc_pop_tagged(JyAsm *a, int r_tag, int r_val) {
    ja_e(a, ja_sub_i(20, 20, 16));
    ja_e(a, ja_ldr_o(r_tag, 20, 0));
    ja_e(a, ja_ldr_o(r_val, 20, 8));
}

static inline void jc_push_i64_reg(JyAsm *a, int r_val) {
    ja_e(a, ja_str_o(31, 20, 0));
    ja_e(a, ja_str_o(r_val, 20, 8));
    ja_e(a, ja_add_i(20, 20, 16));
}

static inline void jc_push_f64_reg(JyAsm *a, int r_bits) {
    ja_e(a, ja_movz(17, 1, 0));
    ja_e(a, ja_str_o(17, 20, 0));
    ja_e(a, ja_str_o(r_bits, 20, 8));
    ja_e(a, ja_add_i(20, 20, 16));
}

/* Pop top tagged value, convert to int64 in rd (clobbers x16, x17, d15). */
static inline void jc_pop_as_i64_with_error(JcCtx *c, int rd, const char *vec_error) {
    JyAsm *a = c->a;
    char l_int[48], l_done[48];
    int id = c->lbl_seq++;
    snprintf(l_int, sizeof(l_int), "pi_i_%d", id);
    snprintf(l_done, sizeof(l_done), "pi_d_%d", id);
    jc_pop_tagged(a, 16, rd);
    if (c->need_vec) {
        ja_e(a, ja_cmp_i(16, 2));
        ja_bcond(a, JA_EQ, vec_error);
    }
    ja_cbz(a, 16, l_int);
    ja_e(a, ja_fmov_dx(15, rd));
    ja_e(a, ja_fcvtzs_xd(rd, 15));
    ja_b(a, l_done);
    ja_label(a, l_int);
    ja_label(a, l_done);
}

static inline void jc_pop_as_i64(JcCtx *c, int rd) {
    jc_pop_as_i64_with_error(c, rd, "jc_err_integer");
}

/* Pop top tagged value, convert to IEEE-754 double in dd (clobbers x16, x17). */
static inline void jc_pop_as_f64(JcCtx *c, int dd) {
    JyAsm *a = c->a;
    char l_flt[48], l_done[48];
    int id = c->lbl_seq++;
    snprintf(l_flt, sizeof(l_flt), "pf_f_%d", id);
    snprintf(l_done, sizeof(l_done), "pf_d_%d", id);
    jc_pop_tagged(a, 16, 17);
    if (c->need_vec) {
        ja_e(a, ja_cmp_i(16, 2));
        ja_bcond(a, JA_EQ, "jc_err_numeric");
    }
    ja_cbnz(a, 16, l_flt);
    ja_e(a, ja_scvtf_dx(dd, 17));
    ja_b(a, l_done);
    ja_label(a, l_flt);
    ja_e(a, ja_fmov_dx(dd, 17));
    ja_label(a, l_done);
}

static inline void jc_load_slot(JyAsm *a, int base_reg, uint64_t off, int r_tag, int r_val) {
    if (off <= 32760ULL && (off % 8ULL) == 0) {
        ja_e(a, ja_ldr_o(r_tag, base_reg, (uint32_t)off));
        ja_e(a, ja_ldr_o(r_val, base_reg, (uint32_t)(off + 8)));
    } else {
        ja_load_u64(a, 15, off);
        ja_e(a, ja_add_r(15, base_reg, 15));
        ja_e(a, ja_ldr_o(r_tag, 15, 0));
        ja_e(a, ja_ldr_o(r_val, 15, 8));
    }
}

static inline void jc_store_slot(JyAsm *a, int base_reg, uint64_t off, int r_tag, int r_val) {
    if (off <= 32760ULL && (off % 8ULL) == 0) {
        ja_e(a, ja_str_o(r_tag, base_reg, (uint32_t)off));
        ja_e(a, ja_str_o(r_val, base_reg, (uint32_t)(off + 8)));
    } else {
        ja_load_u64(a, 15, off);
        ja_e(a, ja_add_r(15, base_reg, 15));
        ja_e(a, ja_str_o(r_tag, 15, 0));
        ja_e(a, ja_str_o(r_val, 15, 8));
    }
}

static inline void jc_arr_base(JyAsm *a, int rd, uint64_t off) {
    ja_add_imm_any(a, rd, 28, off, rd);
}

static inline void jc_ro_addr(JyAsm *a, int rd, size_t ro_off) {
    ja_add_imm_any(a, rd, 23, (uint64_t)ro_off, rd);
}

/* Compute packed-4bit byte offset and shift into x13 (byte off) and x15 (shift 0/4). */
static inline void jc_pack4_idx(JyAsm *a, int r_idx, uint64_t arr_off) {
    ja_e(a, ja_lsr_i(13, r_idx, 5));      /* blk = idx >> 5 */
    ja_e(a, ja_lsl_i(13, 13, 4));         /* blk * 16 */
    ja_e(a, ja_and_31(14, r_idx));        /* rem = idx & 31 */
    ja_e(a, ja_and_15(15, 14));           /* rem & 15 */
    ja_e(a, ja_add_r(13, 13, 15));        /* byte offset within array */
    ja_add_imm_any(a, 14, 28, arr_off, 14);
    /* Wait: recompute rem & 16 bit for shift (0 or 4) cleanly */
    ja_e(a, ja_and_31(15, r_idx));
    ja_e(a, ja_lsr_i(15, 15, 4));
    ja_e(a, ja_lsl_i(15, 15, 2));         /* (rem >= 16) ? 4 : 0 */
}

static inline void jc_v10_load_v16(JyAsm *a, int vreg, const void *b16, uint32_t sp_off) {
    uint64_t lo, hi;
    memcpy(&lo, (const uint8_t *)b16, 8);
    memcpy(&hi, (const uint8_t *)b16 + 8, 8);
    ja_load_u64(a, 10, lo);
    ja_load_u64(a, 11, hi);
    ja_e(a, ja_stp_x(10, 11, 31, (int)sp_off));
    ja_e(a, ja_ldr_q(vreg, 31, sp_off));
}

/* Dot 64 signed int8 weights (v3..v6) with activations (v16..v19) -> (float)dt in s0.
 * Preserves x12..x17, x19..x30, v3..v6, v22..v30; uses v0, v1, v20 and x9, x10, x11. */
static inline void jc_v10_emit_dot64(JyAsm *a, int reg_has_sdot, int id) {
    char l_v80[32], l_dn[32];
    snprintf(l_v80, sizeof(l_v80), "j10d_v80_%d", id);
    snprintf(l_dn, sizeof(l_dn), "j10d_dn_%d", id);
    ja_cbz(a, reg_has_sdot, l_v80);
    ja_e(a, ja_movi_16b(0, 0));
    ja_e(a, ja_sdot_4s(0, 3, 16));
    ja_e(a, ja_sdot_4s(0, 4, 17));
    ja_e(a, ja_sdot_4s(0, 5, 18));
    ja_e(a, ja_sdot_4s(0, 6, 19));
    ja_e(a, ja_addv_4s(0, 0));
    ja_b(a, l_dn);
    ja_label(a, l_v80);
    ja_e(a, ja_smull_8h(0, 3, 16));
    ja_e(a, ja_smull2_8h(1, 3, 16));
    ja_e(a, ja_saddlp_4s(0, 0));
    ja_e(a, ja_saddlp_4s(1, 1));
    ja_e(a, ja_add4s(20, 0, 1));
    for (int k = 1; k < 4; k++) {
        ja_e(a, ja_smull_8h(0, 3 + k, 16 + k));
        ja_e(a, ja_smull2_8h(1, 3 + k, 16 + k));
        ja_e(a, ja_saddlp_4s(0, 0));
        ja_e(a, ja_saddlp_4s(1, 1));
        ja_e(a, ja_add4s(20, 20, 0));
        ja_e(a, ja_add4s(20, 20, 1));
    }
    ja_e(a, ja_addv_4s(0, 20));
    ja_label(a, l_dn);
    ja_e(a, ja_fmov_ws(9, 0));
    ja_e(a, ja_scvtf_sw(0, 9));
}

/* Dot 4 rows x 4 cols of signed int8 weights (v_w) with broadcast activation (v_x) into v_acc.4S.
 * ZERO ADDV, preserves row alignment [r0, r1, r2, r3] in both SDOT.4S and ARMv8.0 NEON! */
static inline void jc_v11_emit_dot16(JyAsm *a, int reg_has_sdot, int v_acc, int v_w, int v_x,
                                     int v_t0, int v_t1, int id) {
    char l_v80[32], l_dn[32];
    snprintf(l_v80, sizeof(l_v80), "j11d_v80_%d", id);
    snprintf(l_dn, sizeof(l_dn), "j11d_dn_%d", id);
    ja_cbz(a, reg_has_sdot, l_v80);
    ja_e(a, ja_sdot_4s(v_acc, v_w, v_x));
    ja_b(a, l_dn);
    ja_label(a, l_v80);
    ja_e(a, ja_smull_8h(v_t0, v_w, v_x));
    ja_e(a, ja_smull2_8h(v_t1, v_w, v_x));
    ja_e(a, ja_saddlp_4s(v_t0, v_t0));
    ja_e(a, ja_saddlp_4s(v_t1, v_t1));
    ja_e(a, ja_addp_4s(v_t0, v_t0, v_t1));
    ja_e(a, ja_add4s(v_acc, v_acc, v_t0));
    ja_label(a, l_dn);
}

static inline void jc_emit_f16_to_f32_fn(JyAsm *a) {
    /* Input: w0 = uint16 f16 bits. Output: s0 = float32. */
    ja_label(a, "jc_f16_to_f32");
    ja_e(a, ja_fmov_sw(0, 0));
    ja_e(a, ja_fcvts_h(0, 0));
    ja_e(a, JA_RET);
}

/* ---------------- Runtime Helper Subroutines ---------------- */
static inline void jc_emit_print_int(JyAsm *a) {
    /* x0 = signed int64 */
    ja_label(a, "jc_print_int");
    ja_e(a, ja_sub_i(31, 31, 48));
    ja_e(a, ja_add_i(9, 31, 47));
    ja_e(a, ja_movz(10, 10, 0));
    ja_e(a, ja_strb(10, 9));          /* '\n' */
    ja_e(a, ja_mov(12, 9));           /* cursor */
    ja_e(a, ja_movz(13, 0, 0));       /* neg flag */
    ja_e(a, ja_cmp_i(0, 0));
    ja_bcond(a, JA_GE, "jpi_pos");
    ja_e(a, ja_movz(13, 1, 0));
    ja_e(a, ja_movz(14, 0, 0));
    ja_e(a, ja_sub_r(0, 14, 0));
    ja_label(a, "jpi_pos");
    ja_e(a, ja_movz(11, 10, 0));
    ja_label(a, "jpi_lp");
    ja_e(a, ja_udiv(1, 0, 11));
    ja_e(a, ja_msub(2, 1, 11, 0));
    ja_e(a, ja_mov(0, 1));
    ja_e(a, ja_add_i(2, 2, '0'));
    ja_e(a, ja_sub_i(12, 12, 1));
    ja_e(a, ja_strb(2, 12));
    ja_cbnz(a, 0, "jpi_lp");
    ja_cbz(a, 13, "jpi_wr");
    ja_e(a, ja_movz(2, '-', 0));
    ja_e(a, ja_sub_i(12, 12, 1));
    ja_e(a, ja_strb(2, 12));
    ja_label(a, "jpi_wr");
    ja_e(a, ja_movz(0, 1, 0));
    ja_e(a, ja_mov(1, 12));
    ja_e(a, ja_sub_r(2, 9, 12));
    ja_cbz(a, 18, "jpi_with_nl");
    ja_b(a, "jpi_write_len");
    ja_label(a, "jpi_with_nl");
    ja_e(a, ja_add_i(2, 2, 1));
    ja_label(a, "jpi_write_len");
    ja_e(a, ja_movz(8, 64, 0));       /* SYS_write */
    ja_e(a, JA_SVC);
    ja_e(a, ja_add_i(31, 31, 48));
    ja_e(a, JA_RET);
}

static const uint32_t jc_float_exact_words[] = {
    0xD12003FFU, 0xA90053F3U, 0xA9015BF5U, 0xA90263F7U, 0xA9036BF9U, 0xA90473FBU,
    0xAA0003F3U, 0xD37FFE74U, 0x910403FAU, 0x910703FBU, 0xD2800000U, 0xD2800019U,
    0xB8396B40U, 0xB8396B60U, 0x91001339U, 0xF102833FU, 0x54FFFF81U, 0xD374FE75U,
    0xD280FFE0U, 0x8A0002B5U, 0xD29FFFE0U, 0xF2BFFFE0U, 0xF2DFFFE0U, 0xF2E001E0U,
    0x8A000276U, 0xF11FFEBFU, 0x54001C40U, 0xF10002BFU, 0x540000A0U, 0xD110CEB7U,
    0xD2E00200U, 0xAA0002D6U, 0x14000002U, 0x92808637U, 0xD2884818U, 0xF2A001F8U,
    0xD29FFFE1U, 0xF2BFFFE1U, 0x8A0102C0U, 0xD360FEC1U, 0x9B187C02U, 0xD360FC43U,
    0xB9000342U, 0x9B187C24U, 0x8B030084U, 0xB9000744U, 0xD360FC85U, 0xB9000B45U,
    0xF10002FFU, 0x540004CBU, 0xB4000497U, 0xD345FEF5U, 0x924012F6U, 0xD2800417U,
    0xCB1602F7U, 0xD37EF6B8U, 0xD29FFFEEU, 0xF2BFFFEEU, 0xD2800019U, 0xD280007CU,
    0xB4000256U, 0xB8796B40U, 0x8B190302U, 0x9AD62001U, 0x8A0E0021U, 0xB8626B64U,
    0xAA010084U, 0xB8226B64U, 0x9AD72401U, 0x8A0E0021U, 0x91001045U, 0xB8656B64U,
    0xAA010084U, 0xB8256B64U, 0x91001339U, 0xD100079CU, 0xB5FFFE3CU, 0x14000007U,
    0xB8796B40U, 0x8B190302U, 0xB8226B60U, 0x91001339U, 0xD100079CU, 0xB5FFFF7CU,
    0xAA1B03FAU, 0x1400005DU, 0x1400005CU, 0xCB1703F7U, 0xF1012AFFU, 0x54000AEAU,
    0xD345FEF5U, 0xD37EF6B5U, 0x924012F6U, 0xD2800418U, 0xCB160318U, 0xD29FFFEEU,
    0xF2BFFFEEU, 0xD2800013U, 0xB40002B6U, 0x8B150279U, 0xF100333FU, 0x540001CAU,
    0xB8796B40U, 0x9AD62401U, 0x91001322U, 0xF100305FU, 0x540000EAU, 0xB8626B42U,
    0x9AD82042U, 0x8A0E0042U, 0xAA020021U, 0x8A0E0021U, 0x14000002U, 0x8A0E0021U,
    0xB8336B61U, 0x91001273U, 0xF100327FU, 0x54FFFDCBU, 0x14000009U, 0x8B150279U,
    0xF100333FU, 0x5400006AU, 0xB8796B40U, 0xB8336B60U, 0x91001273U, 0xF100327FU,
    0x54FFFF2BU, 0xD10006F5U, 0xD280001CU, 0xD2800019U, 0xD2800018U, 0xCB1802B6U,
    0xF10002DFU, 0x5400020BU, 0xF10082DFU, 0x5400012AU, 0xD2800037U, 0x9AD622F7U,
    0xD10006F7U, 0x8B190341U, 0xB87F6820U, 0x8A170000U, 0xB50000C0U, 0x14000006U,
    0x8B190341U, 0xB87F6820U, 0xB5000040U, 0x14000002U, 0xD280003CU, 0x91001339U,
    0x91008318U, 0xF100333FU, 0x54FFFD6BU, 0xD345FEB6U, 0x924012B7U, 0xD37EF6D6U,
    0x8B160341U, 0xB87F6820U, 0x9AD72400U, 0x92400000U, 0xB40001C0U, 0xB500009CU,
    0xB9400363U, 0x92400063U, 0xB4000143U, 0xD2800019U, 0xB8796B60U, 0x91000400U,
    0xB8396B60U, 0xD360FC01U, 0xB4000081U, 0x91001339U, 0xF100433FU, 0x54FFFF2BU,
    0xAA1B03FAU, 0x14000003U, 0xAA1B03FAU, 0x14000001U, 0xD2884818U, 0xF2A001F8U,
    0xD280000FU, 0xD2801399U, 0xD3607DE0U, 0xB8796B41U, 0xAA010000U, 0x9AD80803U,
    0x9B188064U, 0xB8396B43U, 0xAA0403EFU, 0xD1001339U, 0xF100033FU, 0x54FFFEEAU,
    0xAA0F03FCU, 0x910A03F3U, 0xAA1303FBU, 0xD280014EU, 0xD280000DU, 0xD280000FU,
    0xD2801399U, 0xD3607DE0U, 0xB8796B41U, 0xAA010000U, 0x9ACE0803U, 0x9B0E8064U,
    0xB8396B43U, 0xAA0301ADU, 0xAA0403EFU, 0xD1001339U, 0xF100033FU, 0x54FFFECAU,
    0x9100C1E0U, 0x383F6A60U, 0x91000673U, 0xB400004DU, 0x17FFFFEEU, 0xAA1303EDU,
    0x910F5BF3U, 0xD28000D0U, 0xD280014EU, 0x9ACE0B83U, 0x9B0EF064U, 0xAA0303FCU,
    0x9100C080U, 0xD1000673U, 0x383F6A60U, 0xD1000610U, 0xB5FFFF30U, 0x911003F1U,
    0xB4000094U, 0xD28005A0U, 0x383F6A20U, 0x91000631U, 0xEB1B01BFU, 0x540000E0U,
    0xD10005ADU, 0x387F69A0U, 0x383F6A20U, 0x91000631U, 0xEB1B01BFU, 0x54FFFF61U,
    0xD28005C0U, 0x383F6A20U, 0x91000631U, 0x910F43F3U, 0xD28000D0U, 0x387F6A60U,
    0x383F6A20U, 0x91000673U, 0x91000631U, 0xD1000610U, 0xB5FFFF70U, 0x14000020U,
    0xB4000216U, 0x911003F1U, 0xB4000094U, 0xD28005A0U, 0x383F6A20U, 0x91000631U,
    0xD2800DC0U, 0x383F6A20U, 0x91000631U, 0xD2800C20U, 0x383F6A20U, 0x91000631U,
    0xD2800DC0U, 0x383F6A20U, 0x91000631U, 0x14000010U, 0x911003F1U, 0xB4000094U,
    0xD28005A0U, 0x383F6A20U, 0x91000631U, 0xD2800D20U, 0x383F6A20U, 0x91000631U,
    0xD2800DC0U, 0x383F6A20U, 0x91000631U, 0xD2800CC0U, 0x383F6A20U, 0x91000631U,
    0x14000001U, 0xB5000092U, 0xD2800140U, 0x383F6A20U, 0x91000631U, 0xD2800020U,
    0x911003E1U, 0xCB010222U, 0xD2800808U, 0xD4000001U, 0xA94053F3U, 0xA9415BF5U,
    0xA94263F7U, 0xA9436BF9U, 0xA94473FBU, 0x912003FFU, 0xD65F03C0U,
};

static inline void jc_emit_print_flt(JyAsm *a) {
    /* x0 = IEEE-754 double bits */
    ja_label(a, "jc_print_flt");
    ja_e(a, ja_sub_i(31, 31, 16));
    ja_e(a, ja_str_o(30, 31, 8));
    ja_bl(a, "jc_print_flt_exact");
    ja_e(a, ja_ldr_o(30, 31, 8));
    ja_e(a, ja_add_i(31, 31, 16));
    ja_e(a, JA_RET);
    ja_e(a, ja_sub_i(31, 31, 64));
    ja_e(a, ja_add_i(9, 31, 63));
    ja_e(a, ja_movz(10, 10, 0));
    ja_e(a, ja_strb(10, 9));
    ja_e(a, ja_fmov_dx(0, 0));
    ja_e(a, ja_movz(13, 0, 0));
    ja_e(a, ja_fcmp_d(0, 0));
    ja_bcond(a, JA_VS, "jpf_nan");
    ja_e(a, ja_lsr_i(13, 0, 63));
    ja_e(a, ja_fabs_d(0, 0));
    ja_mov_f64(a, 1, 1e15, 10);
    ja_e(a, ja_fcmp_d(0, 1));
    ja_bcond(a, JA_GT, "jpf_inf");
    ja_e(a, ja_fcvtzs_xd(14, 0));
    ja_e(a, ja_scvtf_dx(1, 14));
    ja_e(a, ja_fsub_d(2, 0, 1));
    ja_mov_f64(a, 3, 1000000.0, 10);
    ja_e(a, ja_fmul_d(2, 2, 3));
    ja_e(a, ja_fcvtns_xd(15, 2));
    ja_load_u64(a, 10, 1000000ULL);
    ja_e(a, ja_cmp_r(15, 10));
    ja_bcond(a, JA_LO, "jpf_nc");
    ja_e(a, ja_add_i(14, 14, 1));
    ja_e(a, ja_movz(15, 0, 0));
    ja_label(a, "jpf_nc");
    ja_e(a, ja_mov(12, 9));
    ja_e(a, ja_movz(11, 10, 0));
    ja_e(a, ja_movz(16, 6, 0));
    ja_label(a, "jpf_fl");
    ja_e(a, ja_udiv(1, 15, 11));
    ja_e(a, ja_msub(2, 1, 11, 15));
    ja_e(a, ja_mov(15, 1));
    /* Native VM and the self-host compiler always print six fractional
       digits, including trailing zeroes. */
    ja_e(a, ja_add_i(2, 2, '0'));
    ja_e(a, ja_sub_i(12, 12, 1));
    ja_e(a, ja_strb(2, 12));
    ja_e(a, ja_sub_i(16, 16, 1));
    ja_cbnz(a, 16, "jpf_fl");
    ja_e(a, ja_movz(2, '.', 0));
    ja_e(a, ja_sub_i(12, 12, 1));
    ja_e(a, ja_strb(2, 12));
    ja_label(a, "jpf_il");
    ja_e(a, ja_udiv(1, 14, 11));
    ja_e(a, ja_msub(2, 1, 11, 14));
    ja_e(a, ja_mov(14, 1));
    ja_e(a, ja_add_i(2, 2, '0'));
    ja_e(a, ja_sub_i(12, 12, 1));
    ja_e(a, ja_strb(2, 12));
    ja_cbnz(a, 14, "jpf_il");
    ja_cbz(a, 13, "jpf_wr");
    ja_e(a, ja_movz(2, '-', 0));
    ja_e(a, ja_sub_i(12, 12, 1));
    ja_e(a, ja_strb(2, 12));
    ja_label(a, "jpf_wr");
    ja_e(a, ja_movz(0, 1, 0));
    ja_e(a, ja_mov(1, 12));
    ja_e(a, ja_sub_r(2, 9, 12));
    ja_cbz(a, 18, "jpf_with_nl");
    ja_b(a, "jpf_write_len");
    ja_label(a, "jpf_with_nl");
    ja_e(a, ja_add_i(2, 2, 1));
    ja_label(a, "jpf_write_len");
    ja_e(a, ja_movz(8, 64, 0));
    ja_e(a, JA_SVC);
    ja_e(a, ja_add_i(31, 31, 64));
    ja_e(a, JA_RET);
    ja_label(a, "jpf_nan");
    ja_e(a, ja_movz(2, 'n', 0)); ja_e(a, ja_sub_i(12, 9, 1)); ja_e(a, ja_strb(2, 12));
    ja_e(a, ja_movz(2, 'a', 0)); ja_e(a, ja_sub_i(12, 12, 1)); ja_e(a, ja_strb(2, 12));
    ja_e(a, ja_movz(2, 'n', 0)); ja_e(a, ja_sub_i(12, 12, 1)); ja_e(a, ja_strb(2, 12));
    ja_b(a, "jpf_wr");
    ja_label(a, "jpf_inf");
    ja_e(a, ja_mov(12, 9));
    ja_e(a, ja_movz(2, 'f', 0)); ja_e(a, ja_sub_i(12, 12, 1)); ja_e(a, ja_strb(2, 12));
    ja_e(a, ja_movz(2, 'n', 0)); ja_e(a, ja_sub_i(12, 12, 1)); ja_e(a, ja_strb(2, 12));
    ja_e(a, ja_movz(2, 'i', 0)); ja_e(a, ja_sub_i(12, 12, 1)); ja_e(a, ja_strb(2, 12));
    ja_cbz(a, 13, "jpf_wr");
    ja_e(a, ja_movz(2, '-', 0)); ja_e(a, ja_sub_i(12, 12, 1)); ja_e(a, ja_strb(2, 12));
    ja_b(a, "jpf_wr");
    ja_label(a, "jc_print_flt_exact");
    for (size_t i = 0; i < sizeof(jc_float_exact_words) / sizeof(jc_float_exact_words[0]); i++) {
        ja_e(a, jc_float_exact_words[i]);
    }
}

static inline void jc_emit_sha_block(JyAsm *a) {
    /* x0 = state (32B), x1 = block (64B), x2 = K (256B), x3 = block count.
       Clobbers v0-v7, v16-v19.  The count is one for legacy read_sha calls. */
    ja_label(a, "jc_sha_block");
    ja_cbz(a, 3, "jc_sha_block_done");
    ja_label(a, "jc_sha_block_loop");
    ja_e(a, ja_ldr_q(16, 0, 0));
    ja_e(a, ja_ldr_q(17, 0, 16));
    ja_e(a, ja_mov16b(18, 16));
    ja_e(a, ja_mov16b(19, 17));
    for (int k = 0; k < 4; k++) {
        ja_e(a, ja_ldr_q(k, 1, (uint32_t)(16 * k)));
        ja_e(a, ja_rev32_16b(k, k));
    }
    for (int i = 0; i < 16; i++) {
        int w = i % 4;
        ja_e(a, ja_ldr_q(6, 2, (uint32_t)(16 * i)));
        ja_e(a, ja_add4s(4, w, 6));
        ja_e(a, ja_mov16b(5, 16));
        ja_e(a, ja_sha256h(16, 17, 4));
        ja_e(a, ja_sha256h2(17, 5, 4));
        if (i < 12) {
            ja_e(a, ja_sha256su0(w, (i + 1) % 4));
            ja_e(a, ja_sha256su1(w, (i + 2) % 4, (i + 3) % 4));
        }
    }
    ja_e(a, ja_add4s(16, 16, 18));
    ja_e(a, ja_add4s(17, 17, 19));
    ja_e(a, ja_str_q(16, 0, 0));
    ja_e(a, ja_str_q(17, 0, 16));
    ja_e(a, ja_add_i(1, 1, 64));
    ja_e(a, ja_sub_i(3, 3, 1));
    ja_cbnz(a, 3, "jc_sha_block_loop");
    ja_label(a, "jc_sha_block_done");
    ja_e(a, ja_movz(0, 0, 0));
    ja_e(a, JA_RET);
}

static inline void jc_emit_io_helpers(JyAsm *a, int with_sha) {
    /* jc_read_off(path=x0, dst=x1, n=x2, off=x3) -> exits 4/5 on error */
    ja_label(a, "jc_read_off");
    ja_e(a, ja_stp_pre(29, 30, 31, -48));
    ja_e(a, ja_stp_x(24, 25, 31, 16));
    ja_e(a, ja_stp_x(26, 27, 31, 32));
    ja_e(a, ja_mov(24, 1));
    ja_e(a, ja_mov(25, 2));
    ja_e(a, ja_mov(27, 3));
    ja_load_i64(a, 10, -100LL);
    ja_e(a, ja_mov(1, 0));
    ja_e(a, ja_mov(0, 10));
    ja_e(a, ja_movz(2, 0, 0));
    ja_e(a, ja_movz(3, 0, 0));
    ja_e(a, ja_movz(8, 56, 0));       /* openat */
    ja_e(a, JA_SVC);
    ja_e(a, ja_cmp_i(0, 0));
    ja_bcond(a, JA_MI, "jro_e4");
    ja_e(a, ja_mov(26, 0));           /* fd */
    ja_e(a, ja_mov(0, 26));
    ja_e(a, ja_mov(1, 27));
    ja_e(a, ja_movz(2, 0, 0));        /* SEEK_SET */
    ja_e(a, ja_movz(8, 62, 0));       /* lseek */
    ja_e(a, JA_SVC);
    ja_e(a, ja_cmp_i(0, 0));
    ja_bcond(a, JA_MI, "jro_e4");
    ja_cbz(a, 25, "jro_done");
    ja_label(a, "jro_lp");
    ja_e(a, ja_mov(0, 26));
    ja_e(a, ja_mov(1, 24));
    ja_e(a, ja_mov(2, 25));
    ja_e(a, ja_movz(8, 63, 0));       /* read */
    ja_e(a, JA_SVC);
    ja_e(a, ja_cmp_i(0, 0));
    ja_bcond(a, JA_MI, "jro_e4");
    ja_cbz(a, 0, "jro_e5");
    ja_e(a, ja_add_r(24, 24, 0));
    ja_e(a, ja_sub_r(25, 25, 0));
    ja_cbnz(a, 25, "jro_lp");
    ja_label(a, "jro_done");
    ja_e(a, ja_mov(0, 26));
    ja_e(a, ja_movz(8, 57, 0));       /* close */
    ja_e(a, JA_SVC);
    ja_e(a, ja_ldp_x(26, 27, 31, 32));
    ja_e(a, ja_ldp_x(24, 25, 31, 16));
    ja_e(a, ja_ldp_post(29, 30, 31, 48));
    ja_e(a, JA_RET);
    ja_label(a, "jro_e4");
    ja_e(a, ja_movz(0, 4, 0)); ja_e(a, ja_movz(8, 94, 0)); ja_e(a, JA_SVC);
    ja_label(a, "jro_e5");
    ja_e(a, ja_movz(0, 5, 0)); ja_e(a, ja_movz(8, 94, 0)); ja_e(a, JA_SVC);

    /* jc_write_all(path=x0, src=x1, n=x2) -> exits 2 on error */
    ja_label(a, "jc_write_all");
    ja_e(a, ja_stp_pre(29, 30, 31, -48));
    ja_e(a, ja_stp_x(24, 25, 31, 16));
    ja_e(a, ja_stp_x(26, 27, 31, 32));
    ja_e(a, ja_mov(24, 1));
    ja_e(a, ja_mov(25, 2));
    ja_load_i64(a, 10, -100LL);
    ja_e(a, ja_mov(1, 0));
    ja_e(a, ja_mov(0, 10));
    ja_e(a, ja_movz(2, 0x241, 0));    /* O_WRONLY | O_CREAT | O_TRUNC (Linux) */
    ja_e(a, ja_movz(3, 0644, 0));
    ja_e(a, ja_movz(8, 56, 0));
    ja_e(a, JA_SVC);
    ja_e(a, ja_cmp_i(0, 0));
    ja_bcond(a, JA_MI, "jwa_err");
    ja_e(a, ja_mov(26, 0));
    ja_cbz(a, 25, "jwa_done");
    ja_label(a, "jwa_lp");
    ja_e(a, ja_mov(0, 26));
    ja_e(a, ja_mov(1, 24));
    ja_e(a, ja_mov(2, 25));
    ja_e(a, ja_movz(8, 64, 0));
    ja_e(a, JA_SVC);
    ja_e(a, ja_cmp_i(0, 0));
    ja_bcond(a, JA_MI, "jwa_err");
    ja_cbz(a, 0, "jwa_err");
    ja_e(a, ja_add_r(24, 24, 0));
    ja_e(a, ja_sub_r(25, 25, 0));
    ja_cbnz(a, 25, "jwa_lp");
    ja_label(a, "jwa_done");
    ja_e(a, ja_mov(0, 26));
    ja_e(a, ja_movz(8, 57, 0));
    ja_e(a, JA_SVC);
    ja_e(a, ja_ldp_x(26, 27, 31, 32));
    ja_e(a, ja_ldp_x(24, 25, 31, 16));
    ja_e(a, ja_ldp_post(29, 30, 31, 48));
    ja_e(a, JA_RET);
    ja_label(a, "jwa_err");
    ja_e(a, ja_movz(0, 2, 0)); ja_e(a, ja_movz(8, 94, 0)); ja_e(a, JA_SVC);

    if (!with_sha) return;

    jc_emit_sha_block(a);

    /* jc_read_sha(path=x0, exp_dig=x1, dst=x2, n=x3, off=x4, k_ptr=x5) -> exits 4/5/6 */
    ja_label(a, "jc_read_sha");
    ja_e(a, ja_stp_pre(29, 30, 31, -240));
    ja_e(a, ja_stp_x(19, 20, 31, 16));
    ja_e(a, ja_stp_x(21, 22, 31, 32));
    ja_e(a, ja_stp_x(23, 24, 31, 48));
    ja_e(a, ja_stp_x(25, 26, 31, 64));
    ja_e(a, ja_str_o(27, 31, 80));
    ja_e(a, ja_sub_i(31, 31, 128));
    ja_e(a, ja_mov(19, 1));           /* expected digest ptr (32B) */
    ja_e(a, ja_mov(20, 2));           /* dst */
    ja_e(a, ja_mov(21, 3));           /* n */
    ja_e(a, ja_mov(22, 5));           /* SHA-256 K ptr */
    ja_e(a, ja_mov(27, 4));           /* off */
    ja_load_i64(a, 10, -100LL);
    ja_e(a, ja_mov(1, 0));
    ja_e(a, ja_mov(0, 10));
    ja_e(a, ja_movz(2, 0, 0));
    ja_e(a, ja_movz(3, 0, 0));
    ja_e(a, ja_movz(8, 56, 0));
    ja_e(a, JA_SVC);
    ja_e(a, ja_cmp_i(0, 0));
    ja_bcond(a, JA_MI, "jrs_e4");
    ja_e(a, ja_mov(23, 0));
    ja_e(a, ja_mov(1, 27));
    ja_e(a, ja_movz(2, 0, 0));
    ja_e(a, ja_movz(8, 62, 0));
    ja_e(a, JA_SVC);
    ja_e(a, ja_cmp_i(0, 0));
    ja_bcond(a, JA_MI, "jrs_e4");
    ja_e(a, ja_mov(24, 20));
    ja_e(a, ja_mov(25, 21));
    ja_cbz(a, 25, "jrs_rdone");
    ja_label(a, "jrs_rlp");
    ja_e(a, ja_mov(0, 23));
    ja_e(a, ja_mov(1, 24));
    ja_e(a, ja_mov(2, 25));
    ja_e(a, ja_movz(8, 63, 0));
    ja_e(a, JA_SVC);
    ja_e(a, ja_cmp_i(0, 0));
    ja_bcond(a, JA_MI, "jrs_e4");
    ja_cbz(a, 0, "jrs_e5");
    ja_e(a, ja_add_r(24, 24, 0));
    ja_e(a, ja_sub_r(25, 25, 0));
    ja_cbnz(a, 25, "jrs_rlp");
    ja_label(a, "jrs_rdone");
    ja_e(a, ja_mov(0, 23));
    ja_e(a, ja_movz(8, 57, 0));
    ja_e(a, JA_SVC);
    ja_e(a, ja_add_i(26, 31, 224));   /* state[8] (32B) */
    static const uint32_t h0[8] = {
        0x6A09E667U, 0xBB67AE85U, 0x3C6EF372U, 0xA54FF53AU,
        0x510E527FU, 0x9B05688CU, 0x1F83D9ABU, 0x5BE0CD19U
    };
    for (int j = 0; j < 4; j++) {
        uint64_t pair = (uint64_t)h0[2 * j] | ((uint64_t)h0[2 * j + 1] << 32);
        ja_load_u64(a, 9, pair);
        ja_e(a, ja_str_o(9, 26, (uint32_t)(j * 8)));
    }
    ja_e(a, ja_mov(24, 20));
    ja_e(a, ja_lsr_i(25, 21, 6));
    ja_cbz(a, 25, "jrs_tail");
    ja_label(a, "jrs_blk");
    ja_e(a, ja_mov(0, 26));
    ja_e(a, ja_mov(1, 24));
    ja_e(a, ja_mov(2, 22));
    ja_e(a, ja_movz(3, 1, 0));
    ja_bl(a, "jc_sha_block");
    ja_e(a, ja_add_i(24, 24, 64));
    ja_e(a, ja_sub_i(25, 25, 1));
    ja_cbnz(a, 25, "jrs_blk");
    ja_label(a, "jrs_tail");
    ja_e(a, ja_add_i(27, 31, 0));     /* mov x27, sp */
    for (int j = 0; j < 16; j++) ja_e(a, ja_str_o(31, 27, (uint32_t)(j * 8)));
    /* Wait: ja_str_o(31) stores XZR (good!) */
    ja_e(a, ja_and_63(25, 21));
    ja_e(a, ja_movz(9, 0, 0));
    ja_cbz(a, 25, "jrs_pad");
    ja_label(a, "jrs_cp");
    ja_e(a, ja_ldrb_r(10, 24, 9));
    ja_e(a, ja_strb_r(10, 27, 9));
    ja_e(a, ja_add_i(9, 9, 1));
    ja_e(a, ja_cmp_r(9, 25));
    ja_bcond(a, JA_LO, "jrs_cp");
    ja_label(a, "jrs_pad");
    ja_e(a, ja_movz(10, 0x80, 0));
    ja_e(a, ja_strb_r(10, 27, 25));
    ja_e(a, ja_cmp_i(25, 56));
    ja_bcond(a, JA_HS, "jrs_two");
    ja_e(a, ja_lsl_i(10, 21, 3));
    ja_e(a, ja_rev_x(10, 10));
    ja_e(a, ja_str_o(10, 27, 56));
    ja_e(a, ja_mov(0, 26));
    ja_e(a, ja_mov(1, 27));
    ja_e(a, ja_mov(2, 22));
    ja_e(a, ja_movz(3, 1, 0));
    ja_bl(a, "jc_sha_block");
    ja_b(a, "jrs_cmp");
    ja_label(a, "jrs_two");
    ja_e(a, ja_lsl_i(10, 21, 3));
    ja_e(a, ja_rev_x(10, 10));
    ja_e(a, ja_str_o(10, 27, 120));
    ja_e(a, ja_mov(0, 26));
    ja_e(a, ja_mov(1, 27));
    ja_e(a, ja_mov(2, 22));
    ja_e(a, ja_movz(3, 1, 0));
    ja_bl(a, "jc_sha_block");
    ja_e(a, ja_add_i(1, 27, 64));
    ja_e(a, ja_mov(0, 26));
    ja_e(a, ja_mov(2, 22));
    ja_e(a, ja_movz(3, 1, 0));
    ja_bl(a, "jc_sha_block");
    ja_label(a, "jrs_cmp");
    for (int j = 0; j < 4; j++) {
        ja_e(a, ja_ldr_o(9, 26, (uint32_t)(j * 8)));
        ja_e(a, ja_ldr_o(10, 19, (uint32_t)(j * 8)));
        ja_e(a, ja_cmp_r(9, 10));
        ja_bcond(a, JA_NE, "jrs_e6");
    }
    ja_e(a, ja_add_i(31, 31, 128));
    ja_e(a, ja_ldr_o(27, 31, 80));
    ja_e(a, ja_ldp_x(25, 26, 31, 64));
    ja_e(a, ja_ldp_x(23, 24, 31, 48));
    ja_e(a, ja_ldp_x(21, 22, 31, 32));
    ja_e(a, ja_ldp_x(19, 20, 31, 16));
    ja_e(a, ja_ldp_post(29, 30, 31, 240));
    ja_e(a, JA_RET);
    ja_label(a, "jrs_e4");
    ja_e(a, ja_movz(0, 4, 0)); ja_e(a, ja_movz(8, 94, 0)); ja_e(a, JA_SVC);
    ja_label(a, "jrs_e5");
    ja_e(a, ja_movz(0, 5, 0)); ja_e(a, ja_movz(8, 94, 0)); ja_e(a, JA_SVC);
    ja_label(a, "jrs_e6");
    ja_e(a, ja_movz(0, 6, 0)); ja_e(a, ja_movz(8, 94, 0)); ja_e(a, JA_SVC);
}

/* ---------------- Scalar Transformer kernels (ARMv8.0-A portable) ---------------- */
static inline void jc_emit_tr_helpers(JyAsm *a) {
    /* jc_exp_s(s0) -> s0. Uses s1..s5, w16. ARMv8.0-A + arm64_emu compatible. */
    ja_label(a, "jc_exp_s");
    ja_mov_f32(a, 1, -88.0f, 16); ja_e(a, ja_fmax_s(0, 0, 1));
    ja_mov_f32(a, 1,  88.0f, 16); ja_e(a, ja_fmin_s(0, 0, 1));
    ja_mov_f32(a, 1, 1.4426950408889634f, 16);
    ja_e(a, ja_fmul_s(2, 0, 1));
    ja_e(a, ja_fcvtns_ws(16, 2));          /* k = round-half-even(x * log2e) */
    ja_e(a, ja_scvtf_sw(2, 16));
    ja_mov_f32(a, 1, 0.693359375f, 16);
    ja_e(a, ja_fmul_s(3, 2, 1)); ja_e(a, ja_fsub_s(0, 0, 3));
    ja_mov_f32(a, 1, -2.12194440e-4f, 16);
    ja_e(a, ja_fmul_s(3, 2, 1)); ja_e(a, ja_fsub_s(0, 0, 3));
    ja_mov_f32(a, 3, 1.38888889e-3f, 16);
    static const float cs[6] = {
        8.33333333e-3f, 4.16666667e-2f, 1.66666667e-1f, 0.5f, 1.0f, 1.0f
    };
    for (int i = 0; i < 6; i++) {
        ja_mov_f32(a, 4, cs[i], 16);
        ja_e(a, ja_fmul_s(3, 3, 0));
        ja_e(a, ja_fadd_s(3, 3, 4));
    }
    ja_e(a, ja_fcvtzs_ws(16, 2));
    ja_e(a, ja_add_i(16, 16, 127));
    ja_e(a, ja_lsl_i(16, 16, 23));
    ja_e(a, ja_fmov_sw(5, 16));
    ja_e(a, ja_fmul_s(0, 3, 5));
    ja_e(a, JA_RET);

    /* jc_embed8(wq=x0, ws=x1, out=x2, tok=x3, d=x4, mod=x5) */
    ja_label(a, "jc_embed8");
    ja_e(a, ja_mul(9, 3, 4));
    ja_e(a, ja_add_r(9, 0, 9));          /* wq + tok*d */
    ja_cbz(a, 5, "jem_s64");
    /* mod=1 (row): single f16 scale at ws[tok*2] */
    ja_e(a, ja_lsl_i(10, 3, 1));
    ja_e(a, ja_add_r(10, 1, 10));
    ja_e(a, ja_ldr_h_o(1, 10, 0));
    ja_e(a, ja_fcvts_h(1, 1));
    ja_e(a, ja_movz(11, 0, 0));
    ja_label(a, "jem_rl");
    ja_e(a, ja_cmp_r(11, 4));
    ja_bcond(a, JA_GE, "jem_done");
    ja_e(a, ja_ldrsb_r(12, 9, 11));
    ja_e(a, ja_scvtf_sw(0, 12));
    ja_e(a, ja_fmul_s(0, 0, 1));
    ja_e(a, ja_lsl_i(13, 11, 2));
    ja_e(a, ja_str_s_r(0, 2, 13));
    ja_e(a, ja_add_i(11, 11, 1));
    ja_b(a, "jem_rl");
    /* mod=0 (s64): 1 f16 scale per 64 cols */
    ja_label(a, "jem_s64");
    ja_e(a, ja_lsr_i(14, 4, 6));         /* nb = d >> 6 */
    ja_e(a, ja_mul(10, 3, 14));
    ja_e(a, ja_lsl_i(10, 10, 1));
    ja_e(a, ja_add_r(10, 1, 10));
    ja_e(a, ja_movz(11, 0, 0));
    ja_label(a, "jem_sl");
    ja_e(a, ja_cmp_r(11, 4));
    ja_bcond(a, JA_GE, "jem_done");
    ja_e(a, ja_lsr_i(15, 11, 6));
    ja_e(a, ja_lsl_i(15, 15, 1));
    ja_e(a, ja_add_r(15, 10, 15));
    ja_e(a, ja_ldr_h_o(1, 15, 0));
    ja_e(a, ja_fcvts_h(1, 1));
    ja_e(a, ja_ldrsb_r(12, 9, 11));
    ja_e(a, ja_scvtf_sw(0, 12));
    ja_e(a, ja_fmul_s(0, 0, 1));
    ja_e(a, ja_lsl_i(13, 11, 2));
    ja_e(a, ja_str_s_r(0, 2, 13));
    ja_e(a, ja_add_i(11, 11, 1));
    ja_b(a, "jem_sl");
    ja_label(a, "jem_done");
    ja_e(a, JA_RET);

    /* jc_rmsnorm(x=x0, w=x1, out=x2, n=x3, eps_bits=x4) */
    ja_label(a, "jc_rmsnorm");
    ja_e(a, ja_fmov_sw(4, 31));          /* sum = 0.0 */
    ja_e(a, ja_movz(9, 0, 0));
    ja_label(a, "jrn_s1");
    ja_e(a, ja_cmp_r(9, 3));
    ja_bcond(a, JA_GE, "jrn_m");
    ja_e(a, ja_lsl_i(10, 9, 2));
    ja_e(a, ja_ldr_s_r(0, 0, 10));
    ja_e(a, ja_fmul_s(0, 0, 0));
    ja_e(a, ja_fadd_s(4, 4, 0));
    ja_e(a, ja_add_i(9, 9, 1));
    ja_b(a, "jrn_s1");
    ja_label(a, "jrn_m");
    ja_e(a, ja_scvtf_sw(1, 3));
    ja_e(a, ja_fdiv_s(4, 4, 1));
    ja_e(a, ja_fmov_sw(2, 4));
    ja_e(a, ja_fadd_s(4, 4, 2));
    ja_e(a, ja_fsqrt_s(4, 4));
    ja_mov_f32(a, 1, 1.0f, 16);
    ja_e(a, ja_fdiv_s(4, 1, 4));         /* inv = 1 / sqrt(mean + eps) */
    ja_e(a, ja_movz(9, 0, 0));
    ja_label(a, "jrn_s2");
    ja_e(a, ja_cmp_r(9, 3));
    ja_bcond(a, JA_GE, "jrn_done");
    ja_e(a, ja_lsl_i(10, 9, 2));
    ja_e(a, ja_ldr_s_r(0, 0, 10));
    ja_e(a, ja_add_r(11, 1, 10));
    ja_e(a, ja_ldr_s_o(1, 11, 0));
    ja_e(a, ja_fmul_s(0, 0, 4));
    ja_e(a, ja_fmul_s(0, 0, 1));
    ja_e(a, ja_str_s_r(0, 2, 10));
    ja_e(a, ja_add_i(9, 9, 1));
    ja_b(a, "jrn_s2");
    ja_label(a, "jrn_done");
    ja_e(a, JA_RET);

    /* jc_quant8(x=x0, xq=x1, xsc=x2, n=x3, B=x4, quality=x5) */
    /* lossless (quality=1 && n>=64 && n%64==0): per-64-element scale; else per-token scale */
    ja_label(a, "jc_quant8");
    ja_e(a, ja_movz(9, 0, 0));           /* tok = 0 */
    ja_cbz(a, 5, "jq8_fast");
    ja_e(a, ja_cmp_i(3, 64));
    ja_bcond(a, JA_LT, "jq8_fast");
    ja_e(a, ja_and_63(10, 3));
    ja_cbnz(a, 10, "jq8_fast");
    /* g64 path: nb = n >> 6 */
    ja_e(a, ja_lsr_i(14, 3, 6));
    ja_label(a, "jq8_gt");
    ja_e(a, ja_cmp_r(9, 4));
    ja_bcond(a, JA_GE, "jq8_done");
    ja_e(a, ja_movz(11, 0, 0));       /* g = 0 */
    ja_label(a, "jq8_gg");
    ja_e(a, ja_cmp_r(11, 14));
    ja_bcond(a, JA_GE, "jq8_gn");
    ja_e(a, ja_mul(12, 9, 3));        /* tok*n */
    ja_e(a, ja_lsl_i(13, 11, 6));     /* g*64 */
    ja_e(a, ja_add_r(12, 12, 13));    /* base idx */
    ja_e(a, ja_fmov_sw(3, 31));       /* amax = 0 */
    ja_e(a, ja_movz(15, 0, 0));
    ja_label(a, "jq8_gm");
    ja_e(a, ja_cmp_i(15, 64));
    ja_bcond(a, JA_GE, "jq8_gq");
    ja_e(a, ja_add_r(16, 12, 15));
    ja_e(a, ja_lsl_i(16, 16, 2));
    ja_e(a, ja_ldr_s_r(0, 0, 16));
    ja_e(a, ja_fabs_s(0, 0));
    ja_e(a, ja_fmax_s(3, 3, 0));
    ja_e(a, ja_add_i(15, 15, 1));
    ja_b(a, "jq8_gm");
    ja_label(a, "jq8_gq");
    ja_e(a, ja_fcmp0_s(3));
    ja_bcond(a, JA_GT, "jq8_gz1");
    ja_mov_f32(a, 1, 1.0f, 16);       /* sc = 1.0, inv = 0.0 */
    ja_e(a, ja_fmov_sw(2, 31));
    ja_b(a, "jq8_gz2");
    ja_label(a, "jq8_gz1");
    ja_mov_f32(a, 5, 127.0f, 16);
    ja_e(a, ja_fdiv_s(1, 3, 5));
    ja_e(a, ja_fdiv_s(2, 5, 3));
    ja_label(a, "jq8_gz2");
    ja_e(a, ja_mul(16, 9, 14));
    ja_e(a, ja_add_r(16, 16, 11));
    ja_e(a, ja_lsl_i(16, 16, 2));
    ja_e(a, ja_str_s_r(1, 2, 16));
    ja_e(a, ja_movz(15, 0, 0));
    ja_label(a, "jq8_gw");
    ja_e(a, ja_cmp_i(15, 64));
    ja_bcond(a, JA_GE, "jq8_gn2");
    ja_e(a, ja_add_r(16, 12, 15));
    ja_e(a, ja_lsl_i(17, 16, 2));
    ja_e(a, ja_ldr_s_r(0, 0, 17));
    ja_e(a, ja_fmul_s(0, 0, 2));
    ja_e(a, ja_fcvtns_ws(17, 0));
    ja_e(a, ja_sxtw(17, 17));
    ja_load_i64(a, 13, 127);
    ja_e(a, ja_cmp_r(17, 13)); ja_bcond(a, JA_LE, "jq8_c1"); ja_e(a, ja_mov(17, 13));
    ja_label(a, "jq8_c1");
    ja_load_i64(a, 13, -127);
    ja_e(a, ja_cmp_r(17, 13)); ja_bcond(a, JA_GE, "jq8_c2"); ja_e(a, ja_mov(17, 13));
    ja_label(a, "jq8_c2");
    ja_e(a, ja_strb_r(17, 1, 16));
    ja_e(a, ja_add_i(15, 15, 1));
    ja_b(a, "jq8_gw");
    ja_label(a, "jq8_gn2");
    ja_e(a, ja_add_i(11, 11, 1));
    ja_b(a, "jq8_gg");
    ja_label(a, "jq8_gn");
    ja_e(a, ja_add_i(9, 9, 1));
    ja_b(a, "jq8_gt");

    /* fast per-token path */
    ja_label(a, "jq8_fast");
    ja_e(a, ja_cmp_r(9, 4));
    ja_bcond(a, JA_GE, "jq8_done");
    ja_e(a, ja_mul(12, 9, 3));
    ja_e(a, ja_fmov_sw(3, 31));
    ja_e(a, ja_movz(15, 0, 0));
    ja_label(a, "jq8_fm");
    ja_e(a, ja_cmp_r(15, 3));
    ja_bcond(a, JA_GE, "jq8_fq");
    ja_e(a, ja_add_r(16, 12, 15));
    ja_e(a, ja_lsl_i(16, 16, 2));
    ja_e(a, ja_ldr_s_r(0, 0, 16));
    ja_e(a, ja_fabs_s(0, 0));
    ja_e(a, ja_fmax_s(3, 3, 0));
    ja_e(a, ja_add_i(15, 15, 1));
    ja_b(a, "jq8_fm");
    ja_label(a, "jq8_fq");
    ja_e(a, ja_fcmp0_s(3));
    ja_bcond(a, JA_GT, "jq8_fz1");
    ja_mov_f32(a, 1, 1.0f, 16);
    ja_e(a, ja_fmov_sw(2, 31));
    ja_b(a, "jq8_fz2");
    ja_label(a, "jq8_fz1");
    ja_mov_f32(a, 5, 127.0f, 16);
    ja_e(a, ja_fdiv_s(1, 3, 5));
    ja_e(a, ja_fdiv_s(2, 5, 3));
    ja_label(a, "jq8_fz2");
    ja_e(a, ja_lsl_i(16, 9, 2));
    ja_e(a, ja_str_s_r(1, 2, 16));
    ja_e(a, ja_movz(15, 0, 0));
    ja_label(a, "jq8_fw");
    ja_e(a, ja_cmp_r(15, 3));
    ja_bcond(a, JA_GE, "jq8_fn");
    ja_e(a, ja_add_r(16, 12, 15));
    ja_e(a, ja_lsl_i(17, 16, 2));
    ja_e(a, ja_ldr_s_r(0, 0, 17));
    ja_e(a, ja_fmul_s(0, 0, 2));
    ja_e(a, ja_fcvtns_ws(17, 0));
    ja_e(a, ja_sxtw(17, 17));
    ja_load_i64(a, 13, 127);
    ja_e(a, ja_cmp_r(17, 13)); ja_bcond(a, JA_LE, "jq8_fc1"); ja_e(a, ja_mov(17, 13));
    ja_label(a, "jq8_fc1");
    ja_load_i64(a, 13, -127);
    ja_e(a, ja_cmp_r(17, 13)); ja_bcond(a, JA_GE, "jq8_fc2"); ja_e(a, ja_mov(17, 13));
    ja_label(a, "jq8_fc2");
    ja_e(a, ja_strb_r(17, 1, 16));
    ja_e(a, ja_add_i(15, 15, 1));
    ja_b(a, "jq8_fw");
    ja_label(a, "jq8_fn");
    ja_e(a, ja_add_i(9, 9, 1));
    ja_b(a, "jq8_fast");
    ja_label(a, "jq8_done");
    ja_e(a, JA_RET);

    /* jc_lin8(wq=x0, ws=x1, xq=x2, xsc=x3, y=x4, R=x5, K=x6, B=x7, mod=x8, quality=x9) */
    ja_label(a, "jc_lin8");
    ja_e(a, ja_stp_pre(29, 30, 31, -96));
    ja_e(a, ja_stp_x(19, 20, 31, 16));
    ja_e(a, ja_stp_x(21, 22, 31, 32));
    ja_e(a, ja_stp_x(23, 24, 31, 48));
    ja_e(a, ja_stp_x(25, 26, 31, 64));
    ja_e(a, ja_str_o(27, 31, 80));
    ja_e(a, ja_mov(19, 0)); /* wq */
    ja_e(a, ja_mov(20, 1)); /* ws */
    ja_e(a, ja_mov(21, 2)); /* xq */
    ja_e(a, ja_mov(22, 3)); /* xsc */
    ja_e(a, ja_mov(23, 4)); /* y */
    ja_e(a, ja_mov(24, 5)); /* R */
    ja_e(a, ja_mov(25, 6)); /* K */
    ja_e(a, ja_mov(26, 7)); /* B */
    ja_e(a, ja_mov(27, 8)); /* mod: 0=s64, 1=row */
    /* Decide g64: quality==1 && K>=64 && (K&63)==0 -> w10=1 else 0 */
    ja_e(a, ja_movz(10, 0, 0));
    ja_cbz(a, 9, "jl8_mset");
    ja_e(a, ja_cmp_i(25, 64));
    ja_bcond(a, JA_LT, "jl8_mset");
    ja_e(a, ja_and_63(11, 25));
    ja_cbnz(a, 11, "jl8_mset");
    ja_e(a, ja_movz(10, 1, 0));
    ja_label(a, "jl8_mset");
    ja_e(a, ja_lsr_i(11, 25, 6));        /* nb = K >> 6 */
    ja_e(a, ja_movz(12, 0, 0));          /* t = 0 */
    ja_label(a, "jl8_t");
    ja_e(a, ja_cmp_r(12, 26));
    ja_bcond(a, JA_GE, "jl8_done");
    ja_e(a, ja_movz(13, 0, 0));          /* r = 0 */
    ja_label(a, "jl8_r");
    ja_e(a, ja_cmp_r(13, 24));
    ja_bcond(a, JA_GE, "jl8_tn");
    ja_e(a, ja_mul(14, 13, 25));         /* r * K */
    ja_e(a, ja_add_r(14, 19, 14));       /* wrow */
    ja_e(a, ja_mul(15, 12, 25));         /* t * K */
    ja_e(a, ja_add_r(15, 21, 15));       /* xrow */
    ja_cbz(a, 10, "jl8_fast");
    /* g64 dot product */
    ja_e(a, ja_fmov_sw(0, 31));          /* acc = 0.0 */
    ja_e(a, ja_movz(16, 0, 0));          /* g = 0 */
    ja_label(a, "jl8_gg");
    ja_e(a, ja_cmp_r(16, 11));
    ja_bcond(a, JA_GE, "jl8_store");
    ja_e(a, ja_movz(0, 0, 0));           /* isum = 0 */
    ja_e(a, ja_movz(17, 0, 0));          /* j = 0 */
    ja_e(a, ja_lsl_i(1, 16, 6));         /* g * 64 */
    ja_label(a, "jl8_gj");
    ja_e(a, ja_cmp_i(17, 64));
    ja_bcond(a, JA_GE, "jl8_ge");
    ja_e(a, ja_add_r(2, 1, 17));
    ja_e(a, ja_ldrsb_r(3, 14, 2));
    ja_e(a, ja_ldrsb_r(4, 15, 2));
    ja_e(a, ja_mul(3, 3, 4));
    ja_e(a, ja_add_r(0, 0, 3));
    ja_e(a, ja_add_i(17, 17, 1));
    ja_b(a, "jl8_gj");
    ja_label(a, "jl8_ge");
    ja_e(a, ja_scvtf_sw(1, 0));
    /* sw: mod==1 -> ws[r*2], mod==0 -> ws[(r*nb + g)*2] */
    ja_cbz(a, 27, "jl8_ws0");
    ja_e(a, ja_lsl_i(2, 13, 1));
    ja_b(a, "jl8_ws_ld");
    ja_label(a, "jl8_ws0");
    ja_e(a, ja_mul(2, 13, 11));
    ja_e(a, ja_add_r(2, 2, 16));
    ja_e(a, ja_lsl_i(2, 2, 1));
    ja_label(a, "jl8_ws_ld");
    ja_e(a, ja_add_r(2, 20, 2));
    ja_e(a, ja_ldr_h_o(2, 2, 0));
    ja_e(a, ja_fcvts_h(2, 2));
    /* xsc[t*nb + g] */
    ja_e(a, ja_mul(3, 12, 11));
    ja_e(a, ja_add_r(3, 3, 16));
    ja_e(a, ja_lsl_i(3, 3, 2));
    ja_e(a, ja_ldr_s_r(3, 22, 3));
    ja_e(a, ja_fmul_s(1, 1, 2));
    ja_e(a, ja_fmul_s(1, 1, 3));
    ja_e(a, ja_fadd_s(0, 0, 1));
    ja_e(a, ja_add_i(16, 16, 1));
    ja_b(a, "jl8_gg");

    /* fast per-token path */
    ja_label(a, "jl8_fast");
    ja_cbz(a, 27, "jl8_fs64");
    /* mod==1 row */
    ja_e(a, ja_movz(0, 0, 0));
    ja_e(a, ja_movz(17, 0, 0));
    ja_label(a, "jl8_frl");
    ja_e(a, ja_cmp_r(17, 25));
    ja_bcond(a, JA_GE, "jl8_fre");
    ja_e(a, ja_ldrsb_r(3, 14, 17));
    ja_e(a, ja_ldrsb_r(4, 15, 17));
    ja_e(a, ja_mul(3, 3, 4));
    ja_e(a, ja_add_r(0, 0, 3));
    ja_e(a, ja_add_i(17, 17, 1));
    ja_b(a, "jl8_frl");
    ja_label(a, "jl8_fre");
    ja_e(a, ja_scvtf_sw(0, 0));
    ja_e(a, ja_lsl_i(2, 13, 1));
    ja_e(a, ja_add_r(2, 20, 2));
    ja_e(a, ja_ldr_h_o(2, 2, 0));
    ja_e(a, ja_fcvts_h(2, 2));
    ja_e(a, ja_lsl_i(3, 12, 2));
    ja_e(a, ja_ldr_s_r(3, 22, 3));
    ja_e(a, ja_fmul_s(0, 0, 2));
    ja_e(a, ja_fmul_s(0, 0, 3));
    ja_b(a, "jl8_store");

    ja_label(a, "jl8_fs64");
    ja_e(a, ja_fmov_sw(0, 31));
    ja_e(a, ja_movz(16, 0, 0));
    ja_label(a, "jl8_fsg");
    ja_e(a, ja_cmp_r(16, 11));
    ja_bcond(a, JA_GE, "jl8_fsx");
    ja_e(a, ja_movz(0, 0, 0));
    ja_e(a, ja_movz(17, 0, 0));
    ja_e(a, ja_lsl_i(1, 16, 6));
    ja_label(a, "jl8_fsj");
    ja_e(a, ja_cmp_i(17, 64));
    ja_bcond(a, JA_GE, "jl8_fse");
    ja_e(a, ja_add_r(2, 1, 17));
    ja_e(a, ja_ldrsb_r(3, 14, 2));
    ja_e(a, ja_ldrsb_r(4, 15, 2));
    ja_e(a, ja_mul(3, 3, 4));
    ja_e(a, ja_add_r(0, 0, 3));
    ja_e(a, ja_add_i(17, 17, 1));
    ja_b(a, "jl8_fsj");
    ja_label(a, "jl8_fse");
    ja_e(a, ja_scvtf_sw(1, 0));
    ja_e(a, ja_mul(2, 13, 11));
    ja_e(a, ja_add_r(2, 2, 16));
    ja_e(a, ja_lsl_i(2, 2, 1));
    ja_e(a, ja_add_r(2, 20, 2));
    ja_e(a, ja_ldr_h_o(2, 2, 0));
    ja_e(a, ja_fcvts_h(2, 2));
    ja_e(a, ja_fmul_s(1, 1, 2));
    ja_e(a, ja_fadd_s(0, 0, 1));
    ja_e(a, ja_add_i(16, 16, 1));
    ja_b(a, "jl8_fsg");
    ja_label(a, "jl8_fsx");
    ja_e(a, ja_lsl_i(3, 12, 2));
    ja_e(a, ja_ldr_s_r(3, 22, 3));
    ja_e(a, ja_fmul_s(0, 0, 3));

    ja_label(a, "jl8_store");
    ja_e(a, ja_mul(2, 12, 24));
    ja_e(a, ja_add_r(2, 2, 13));
    ja_e(a, ja_lsl_i(2, 2, 2));
    ja_e(a, ja_str_s_r(0, 23, 2));
    ja_e(a, ja_add_i(13, 13, 1));
    ja_b(a, "jl8_r");
    ja_label(a, "jl8_tn");
    ja_e(a, ja_add_i(12, 12, 1));
    ja_b(a, "jl8_t");
    ja_label(a, "jl8_done");
    ja_e(a, ja_ldr_o(27, 31, 80));
    ja_e(a, ja_ldp_x(25, 26, 31, 64));
    ja_e(a, ja_ldp_x(23, 24, 31, 48));
    ja_e(a, ja_ldp_x(21, 22, 31, 32));
    ja_e(a, ja_ldp_x(19, 20, 31, 16));
    ja_e(a, ja_ldp_post(29, 30, 31, 96));
    ja_e(a, JA_RET);

    /* jc_rope(qk=x0, cos=x1, sin=x2, pos=x3, n_h=x4, hd=x5) */
    ja_label(a, "jc_rope");
    ja_e(a, ja_lsr_i(6, 5, 1));
    ja_e(a, ja_lsl_i(7, 6, 2));
    ja_e(a, ja_mul(7, 3, 7));
    ja_e(a, ja_add_r(1, 1, 7));
    ja_e(a, ja_add_r(2, 2, 7));
    ja_e(a, ja_movz(10, 0, 0));
    ja_label(a, "jrp_h");
    ja_e(a, ja_cmp_r(10, 4));
    ja_bcond(a, JA_GE, "jrp_done");
    ja_e(a, ja_mov(7, 1));
    ja_e(a, ja_mov(8, 2));
    ja_e(a, ja_movz(9, 0, 0));
    ja_label(a, "jrp_k");
    ja_e(a, ja_cmp_r(9, 6));
    ja_bcond(a, JA_GE, "jrp_hn");
    ja_e(a, ja_ldr_s_o(0, 0, 0));
    ja_e(a, ja_ldr_s_o(1, 0, 4));
    ja_e(a, ja_ldr_s_o(2, 7, 0));
    ja_e(a, ja_ldr_s_o(3, 8, 0));
    ja_e(a, ja_fmul_s(4, 0, 2));
    ja_e(a, ja_fmul_s(5, 1, 3));
    ja_e(a, ja_fsub_s(4, 4, 5));
    ja_e(a, ja_fmul_s(5, 0, 3));
    ja_e(a, ja_fmul_s(6, 1, 2));
    ja_e(a, ja_fadd_s(5, 5, 6));
    ja_e(a, ja_str_s_o(4, 0, 0));
    ja_e(a, ja_str_s_o(5, 0, 4));
    ja_e(a, ja_add_i(0, 0, 8));
    ja_e(a, ja_add_i(7, 7, 4));
    ja_e(a, ja_add_i(8, 8, 4));
    ja_e(a, ja_add_i(9, 9, 1));
    ja_b(a, "jrp_k");
    ja_label(a, "jrp_hn");
    ja_e(a, ja_add_i(10, 10, 1));
    ja_b(a, "jrp_h");
    ja_label(a, "jrp_done");
    ja_e(a, JA_RET);

    /* jc_kv_write(k=x0, v=x1, kc=x2, vc=x3, layer=x4, pos=x5, max_ctx=x6, kv_dim=x7) */
    ja_label(a, "jc_kv_write");
    ja_e(a, ja_mul(9, 4, 6));
    ja_e(a, ja_add_r(9, 9, 5));
    ja_e(a, ja_mul(9, 9, 7));
    ja_e(a, ja_lsl_i(9, 9, 2));
    ja_e(a, ja_add_r(2, 2, 9));
    ja_e(a, ja_add_r(3, 3, 9));
    ja_e(a, ja_movz(10, 0, 0));
    ja_label(a, "jkv_lp");
    ja_e(a, ja_cmp_r(10, 7));
    ja_bcond(a, JA_GE, "jkv_done");
    ja_e(a, ja_lsl_i(11, 10, 2));
    ja_e(a, ja_ldr_s_r(0, 0, 11));
    ja_e(a, ja_str_s_r(0, 2, 11));
    ja_e(a, ja_ldr_s_r(1, 1, 11));
    ja_e(a, ja_str_s_r(1, 3, 11));
    ja_e(a, ja_add_i(10, 10, 1));
    ja_b(a, "jkv_lp");
    ja_label(a, "jkv_done");
    ja_e(a, JA_RET);

    /* jc_gqa(q=x0, kc=x1, vc=x2, out=x3, att=x4, layer=x5, pos=x6, max_ctx=x7, n_h=x8, n_kv=x9, hd=x10) */
    ja_label(a, "jc_gqa");
    ja_e(a, ja_stp_pre(29, 30, 31, -96));
    ja_e(a, ja_stp_x(19, 20, 31, 16));
    ja_e(a, ja_stp_x(21, 22, 31, 32));
    ja_e(a, ja_stp_x(23, 24, 31, 48));
    ja_e(a, ja_stp_x(25, 26, 31, 64));
    ja_e(a, ja_str_o(27, 31, 80));
    ja_e(a, ja_mov(19, 0)); /* q */
    ja_e(a, ja_mul(11, 5, 7));
    ja_e(a, ja_mul(12, 9, 10));          /* kv_dim = n_kv * hd */
    ja_e(a, ja_mul(11, 11, 12));
    ja_e(a, ja_lsl_i(11, 11, 2));
    ja_e(a, ja_add_r(20, 1, 11));        /* kc_layer */
    ja_e(a, ja_add_r(21, 2, 11));        /* vc_layer */
    ja_e(a, ja_mov(22, 3));              /* out */
    ja_e(a, ja_mov(23, 4));              /* att */
    ja_e(a, ja_mov(24, 6));              /* pos */
    ja_e(a, ja_mov(25, 8));              /* n_h */
    ja_e(a, ja_udiv(26, 8, 9));          /* grp = n_h / n_kv */
    ja_e(a, ja_mov(27, 10));             /* hd */
    ja_e(a, ja_mov(13, 12));             /* kv_dim preserved? Save in stack? Caller uses x11..x15! Use s14/s15! No, save kv_dim in [sp+88]! */
    ja_e(a, ja_str_o(12, 31, 88));
    ja_e(a, ja_scvtf_sw(12, 27));
    ja_e(a, ja_fsqrt_s(12, 12));
    ja_mov_f32(a, 13, 1.0f, 16);
    ja_e(a, ja_fdiv_s(12, 13, 12));      /* s12 = 1/sqrt(hd) */
    ja_e(a, ja_movz(14, 0, 0));          /* h = 0 */
    ja_label(a, "jgq_h");
    ja_e(a, ja_cmp_r(14, 25));
    ja_bcond(a, JA_GE, "jgq_done");
    ja_e(a, ja_udiv(15, 14, 26));        /* kvh = h / grp */
    ja_e(a, ja_mul(16, 14, 27));         /* h * hd */
    ja_e(a, ja_lsl_i(16, 16, 2));
    ja_e(a, ja_add_r(16, 19, 16));       /* qh ptr */
    ja_e(a, ja_ldr_o(13, 31, 88));       /* kv_dim */
    ja_mov_f32(a, 10, -1e30f, 17);    /* max score */
    ja_e(a, ja_movz(17, 0, 0));          /* t = 0 */
    ja_label(a, "jgq_s");
    ja_e(a, ja_cmp_r(17, 24));
    ja_bcond(a, JA_GT, "jgq_soft");
    ja_e(a, ja_mul(11, 17, 13));
    ja_e(a, ja_mul(12, 15, 27));
    ja_e(a, ja_add_r(11, 11, 12));
    ja_e(a, ja_lsl_i(11, 11, 2));
    ja_e(a, ja_add_r(11, 20, 11));       /* k_ptr */
    ja_e(a, ja_fmov_sw(0, 31));
    ja_e(a, ja_movz(12, 0, 0));          /* j = 0 */
    ja_label(a, "jgq_d");
    ja_e(a, ja_cmp_r(12, 27));
    ja_bcond(a, JA_GE, "jgq_de");
    ja_e(a, ja_lsl_i(9, 12, 2));
    ja_e(a, ja_ldr_s_r(1, 16, 9));
    ja_e(a, ja_ldr_s_r(2, 11, 9));
    ja_e(a, ja_fmul_s(1, 1, 2));
    ja_e(a, ja_fadd_s(0, 0, 1));
    ja_e(a, ja_add_i(12, 12, 1));
    ja_b(a, "jgq_d");
    ja_label(a, "jgq_de");
    ja_e(a, ja_fmul_s(0, 0, 12));
    ja_e(a, ja_lsl_i(9, 17, 2));
    ja_e(a, ja_str_s_r(0, 23, 9));
    ja_e(a, ja_fmax_s(10, 10, 0));
    ja_e(a, ja_add_i(17, 17, 1));
    ja_b(a, "jgq_s");
    ja_label(a, "jgq_soft");
    /* Preserve h(14), kvh(15), qh(16) across bl jc_exp_s — jc_exp_s only touches s0..s5, w16! Save x16 in sp+8? No, save x14/x15/x16 in tmp regs? We use x14/x15/x16 across bl -> store x14/x15/x17 in unused frame! Allocate extra 32B below sp. */
    ja_e(a, ja_sub_i(31, 31, 32));
    ja_e(a, ja_stp_x(14, 15, 31, 0));
    ja_e(a, ja_fmov_sw(11, 31));         /* sum = 0.0 */
    ja_e(a, ja_movz(17, 0, 0));
    ja_label(a, "jgq_e");
    ja_e(a, ja_cmp_r(17, 24));
    ja_bcond(a, JA_GT, "jgq_en");
    ja_e(a, ja_lsl_i(9, 17, 2));
    ja_e(a, ja_ldr_s_r(0, 23, 9));
    ja_e(a, ja_fsub_s(0, 0, 10));
    ja_bl(a, "jc_exp_s");
    ja_e(a, ja_lsl_i(9, 17, 2));
    ja_e(a, ja_str_s_r(0, 23, 9));
    ja_e(a, ja_fadd_s(11, 11, 0));
    ja_e(a, ja_add_i(17, 17, 1));
    ja_b(a, "jgq_e");
    ja_label(a, "jgq_en");
    ja_e(a, ja_ldp_x(14, 15, 31, 0));
    ja_e(a, ja_add_i(31, 31, 32));
    ja_mov_f32(a, 1, 1.0f, 16);
    ja_e(a, ja_fdiv_s(11, 1, 11));       /* inv_sum */
    ja_e(a, ja_ldr_o(13, 31, 88));       /* kv_dim */
    ja_e(a, ja_mul(16, 14, 27));
    ja_e(a, ja_lsl_i(16, 16, 2));
    ja_e(a, ja_add_r(16, 22, 16));       /* oh ptr */
    ja_e(a, ja_movz(12, 0, 0));
    ja_label(a, "jgq_z");
    ja_e(a, ja_cmp_r(12, 27));
    ja_bcond(a, JA_GE, "jgq_v0");
    ja_e(a, ja_lsl_i(9, 12, 2));
    ja_e(a, ja_fmov_sw(0, 31));
    ja_e(a, ja_str_s_r(0, 16, 9));
    ja_e(a, ja_add_i(12, 12, 1));
    ja_b(a, "jgq_z");
    ja_label(a, "jgq_v0");
    ja_e(a, ja_movz(17, 0, 0));
    ja_label(a, "jgq_v");
    ja_e(a, ja_cmp_r(17, 24));
    ja_bcond(a, JA_GT, "jgq_hn");
    ja_e(a, ja_lsl_i(9, 17, 2));
    ja_e(a, ja_ldr_s_r(7, 23, 9));
    ja_e(a, ja_fmul_s(7, 7, 11));
    ja_e(a, ja_mul(11, 17, 13));
    ja_e(a, ja_mul(12, 15, 27));
    ja_e(a, ja_add_r(11, 11, 12));
    ja_e(a, ja_lsl_i(11, 11, 2));
    ja_e(a, ja_add_r(11, 21, 11));       /* v_ptr */
    ja_e(a, ja_movz(12, 0, 0));
    ja_label(a, "jgq_a");
    ja_e(a, ja_cmp_r(12, 27));
    ja_bcond(a, JA_GE, "jgq_vn");
    ja_e(a, ja_lsl_i(9, 12, 2));
    ja_e(a, ja_ldr_s_r(1, 16, 9));
    ja_e(a, ja_ldr_s_r(2, 11, 9));
    ja_e(a, ja_fmul_s(2, 2, 7));
    ja_e(a, ja_fadd_s(1, 1, 2));
    ja_e(a, ja_str_s_r(1, 16, 9));
    ja_e(a, ja_add_i(12, 12, 1));
    ja_b(a, "jgq_a");
    ja_label(a, "jgq_vn");
    ja_e(a, ja_add_i(17, 17, 1));
    ja_b(a, "jgq_v");
    ja_label(a, "jgq_hn");
    ja_e(a, ja_add_i(14, 14, 1));
    ja_b(a, "jgq_h");
    ja_label(a, "jgq_done");
    ja_e(a, ja_ldr_o(27, 31, 80));
    ja_e(a, ja_ldp_x(25, 26, 31, 64));
    ja_e(a, ja_ldp_x(23, 24, 31, 48));
    ja_e(a, ja_ldp_x(21, 22, 31, 32));
    ja_e(a, ja_ldp_x(19, 20, 31, 16));
    ja_e(a, ja_ldp_post(29, 30, 31, 96));
    ja_e(a, JA_RET);

    /* jc_silu_mul(gate=x0, up=x1, n=x2) */
    ja_label(a, "jc_silu_mul");
    ja_e(a, ja_stp_pre(29, 30, 31, -48));
    ja_e(a, ja_stp_x(24, 25, 31, 16));
    ja_e(a, ja_stp_x(26, 27, 31, 32));
    ja_e(a, ja_mov(24, 0)); ja_e(a, ja_mov(25, 1)); ja_e(a, ja_mov(26, 2)); ja_e(a, ja_movz(27, 0, 0));
    ja_label(a, "jsm_lp");
    ja_e(a, ja_cmp_r(27, 26));
    ja_bcond(a, JA_GE, "jsm_done");
    ja_e(a, ja_lsl_i(9, 27, 2));
    ja_e(a, ja_ldr_s_r(6, 24, 9));       /* g */
    ja_e(a, ja_ldr_s_r(7, 25, 9));       /* u */
    ja_e(a, ja_fmov_sw(0, 31));
    ja_e(a, ja_fsub_s(0, 0, 6));         /* -g */
    ja_bl(a, "jc_exp_s");
    ja_mov_f32(a, 1, 1.0f, 16);
    ja_e(a, ja_fadd_s(0, 1, 0));
    ja_e(a, ja_fdiv_s(0, 6, 0));         /* g / (1 + exp(-g)) */
    ja_e(a, ja_fmul_s(0, 0, 7));
    ja_e(a, ja_lsl_i(9, 27, 2));
    ja_e(a, ja_str_s_r(0, 24, 9));
    ja_e(a, ja_add_i(27, 27, 1));
    ja_b(a, "jsm_lp");
    ja_label(a, "jsm_done");
    ja_e(a, ja_ldp_x(26, 27, 31, 32));
    ja_e(a, ja_ldp_x(24, 25, 31, 16));
    ja_e(a, ja_ldp_post(29, 30, 31, 48));
    ja_e(a, JA_RET);

    /* jc_softmax(x=x0, out=x1, n=x2) */
    ja_label(a, "jc_softmax");
    ja_e(a, ja_stp_pre(29, 30, 31, -48));
    ja_e(a, ja_stp_x(24, 25, 31, 16));
    ja_e(a, ja_stp_x(26, 27, 31, 32));
    ja_e(a, ja_mov(24, 0)); ja_e(a, ja_mov(25, 1)); ja_e(a, ja_mov(26, 2));
    ja_mov_f32(a, 6, -1e30f, 16);
    ja_e(a, ja_movz(27, 0, 0));
    ja_label(a, "jsx_m");
    ja_e(a, ja_cmp_r(27, 26));
    ja_bcond(a, JA_GE, "jsx_e0");
    ja_e(a, ja_lsl_i(9, 27, 2));
    ja_e(a, ja_ldr_s_r(0, 24, 9));
    ja_e(a, ja_fmax_s(6, 6, 0));
    ja_e(a, ja_add_i(27, 27, 1));
    ja_b(a, "jsx_m");
    ja_label(a, "jsx_e0");
    ja_e(a, ja_fmov_sw(7, 31));
    ja_e(a, ja_movz(27, 0, 0));
    ja_label(a, "jsx_e");
    ja_e(a, ja_cmp_r(27, 26));
    ja_bcond(a, JA_GE, "jsx_n0");
    ja_e(a, ja_lsl_i(9, 27, 2));
    ja_e(a, ja_ldr_s_r(0, 24, 9));
    ja_e(a, ja_fsub_s(0, 0, 6));
    ja_bl(a, "jc_exp_s");
    ja_e(a, ja_lsl_i(9, 27, 2));
    ja_e(a, ja_str_s_r(0, 25, 9));
    ja_e(a, ja_fadd_s(7, 7, 0));
    ja_e(a, ja_add_i(27, 27, 1));
    ja_b(a, "jsx_e");
    ja_label(a, "jsx_n0");
    ja_mov_f32(a, 1, 1.0f, 16);
    ja_e(a, ja_fdiv_s(7, 1, 7));
    ja_e(a, ja_movz(27, 0, 0));
    ja_label(a, "jsx_n");
    ja_e(a, ja_cmp_r(27, 26));
    ja_bcond(a, JA_GE, "jsx_done");
    ja_e(a, ja_lsl_i(9, 27, 2));
    ja_e(a, ja_ldr_s_r(0, 25, 9));
    ja_e(a, ja_fmul_s(0, 0, 7));
    ja_e(a, ja_str_s_r(0, 25, 9));
    ja_e(a, ja_add_i(27, 27, 1));
    ja_b(a, "jsx_n");
    ja_label(a, "jsx_done");
    ja_e(a, ja_ldp_x(26, 27, 31, 32));
    ja_e(a, ja_ldp_x(24, 25, 31, 16));
    ja_e(a, ja_ldp_post(29, 30, 31, 48));
    ja_e(a, JA_RET);

    /* jc_add_f(a=x0, b=x1, n=x2) */
    ja_label(a, "jc_add_f");
    ja_e(a, ja_movz(9, 0, 0));
    ja_label(a, "jaf_lp");
    ja_e(a, ja_cmp_r(9, 2));
    ja_bcond(a, JA_GE, "jaf_done");
    ja_e(a, ja_lsl_i(10, 9, 2));
    ja_e(a, ja_ldr_s_r(0, 0, 10));
    ja_e(a, ja_ldr_s_r(1, 1, 10));
    ja_e(a, ja_fadd_s(0, 0, 1));
    ja_e(a, ja_str_s_r(0, 0, 10));
    ja_e(a, ja_add_i(9, 9, 1));
    ja_b(a, "jaf_lp");
    ja_label(a, "jaf_done");
    ja_e(a, JA_RET);

    /* jc_argmax_f(x=x0, n=x1) -> x0=idx */
    ja_label(a, "jc_argmax_f");
    ja_e(a, ja_ldr_s_o(0, 0, 0));
    ja_e(a, ja_movz(9, 0, 0));
    ja_e(a, ja_movz(10, 1, 0));
    ja_label(a, "jam_lp");
    ja_e(a, ja_cmp_r(10, 1));
    ja_bcond(a, JA_GE, "jam_done");
    ja_e(a, ja_lsl_i(11, 10, 2));
    ja_e(a, ja_ldr_s_r(1, 0, 11));
    ja_e(a, ja_fcmp_s(1, 0));
    ja_bcond(a, JA_LE, "jam_sk");
    ja_e(a, ja_fmov_s(0, 1));
    ja_e(a, ja_mov(9, 10));
    ja_label(a, "jam_sk");
    ja_e(a, ja_add_i(10, 10, 1));
    ja_b(a, "jam_lp");
    ja_label(a, "jam_done");
    ja_e(a, ja_mov(0, 9));
    ja_e(a, JA_RET);

    /* jc_topk_f(scores=x0, idx_out=x1, val_out=x2, n=x3, k=x4) */
    /* Selection top-k without mutating scores (O(n*k), tiny & exact tie-break by lower index). */
    ja_label(a, "jc_topk_f");
    ja_e(a, ja_movz(9, 0, 0));           /* j = 0..k-1 */
    ja_label(a, "jtk_o");
    ja_e(a, ja_cmp_r(9, 4));
    ja_bcond(a, JA_GE, "jtk_done");
    ja_mov_f32(a, 0, -3.4e38f, 16);   /* best_v = -inf-ish */
    ja_load_i64(a, 10, -1);           /* best_i = -1 */
    ja_e(a, ja_movz(11, 0, 0));          /* i = 0..n-1 */
    ja_label(a, "jtk_i");
    ja_e(a, ja_cmp_r(11, 3));
    ja_bcond(a, JA_GE, "jtk_st");
    /* Check if i was already picked in idx_out[0..j-1] */
    ja_e(a, ja_movz(12, 0, 0));
    ja_label(a, "jtk_c");
    ja_e(a, ja_cmp_r(12, 9));
    ja_bcond(a, JA_GE, "jtk_ok");
    ja_e(a, ja_ldr_x_s(13, 1, 12));
    ja_e(a, ja_cmp_r(13, 11));
    ja_bcond(a, JA_EQ, "jtk_nx");
    ja_e(a, ja_add_i(12, 12, 1));
    ja_b(a, "jtk_c");
    ja_label(a, "jtk_ok");
    ja_e(a, ja_lsl_i(13, 11, 2));
    ja_e(a, ja_ldr_s_r(1, 0, 13));
    ja_e(a, ja_cmp_i(10, 0));
    ja_bcond(a, JA_MI, "jtk_take");
    ja_e(a, ja_fcmp_s(1, 0));
    ja_bcond(a, JA_LE, "jtk_nx");
    ja_label(a, "jtk_take");
    ja_e(a, ja_fmov_s(0, 1));
    ja_e(a, ja_mov(10, 11));
    ja_label(a, "jtk_nx");
    ja_e(a, ja_add_i(11, 11, 1));
    ja_b(a, "jtk_i");
    ja_label(a, "jtk_st");
    ja_e(a, ja_str_x_s(10, 1, 9));
    ja_e(a, ja_lsl_i(13, 9, 2));
    ja_e(a, ja_str_s_r(0, 2, 13));
    ja_e(a, ja_add_i(9, 9, 1));
    ja_b(a, "jtk_o");
    ja_label(a, "jtk_done");
    ja_e(a, JA_RET);
}

/* Vector values use tag 2 and a dynamic-arena offset in the payload.
 * A vector block is [u64 length][u64 reserved][tagged element 0]...
 * Offsets, rather than absolute pointers, keep values valid across arena growth. */
static inline void jc_emit_vector_helpers(JyAsm *a) {
    /* jc_vec_from_stack(x0=n) -> x0=2, x1=arena offset. */
    ja_label(a, "jc_vec_from_stack");
    ja_e(a, ja_stp_pre(29, 30, 31, -64));
    ja_e(a, ja_add_i(29, 31, 0));
    ja_e(a, ja_stp_x(24, 25, 31, 16));
    ja_e(a, ja_mov(24, 0));
    ja_e(a, ja_add_i(0, 24, 1));
    ja_e(a, ja_lsl_i(0, 0, 4));
    ja_bl(a, "jc_arena_alloc");
    ja_e(a, ja_mov(25, 0));
    ja_e(a, ja_str_o(25, 31, 40));
    ja_e(a, ja_ldr_o(5, 28, 16));
    ja_e(a, ja_add_r(6, 5, 25));
    ja_e(a, ja_str_o(24, 6, 0));
    ja_e(a, ja_mov(13, 24));
    ja_label(a, "jvf_loop");
    ja_cbz(a, 13, "jvf_done");
    ja_e(a, ja_sub_i(13, 13, 1));
    jc_pop_tagged(a, 2, 3);
    ja_e(a, ja_add_i(7, 6, 16));
    ja_e(a, ja_lsl_i(8, 13, 4));
    ja_e(a, ja_add_r(7, 7, 8));
    ja_e(a, ja_stp_x(2, 3, 7, 0));
    ja_b(a, "jvf_loop");
    ja_label(a, "jvf_done");
    ja_e(a, ja_movz(0, 2, 0));
    ja_e(a, ja_ldr_o(1, 31, 40));
    ja_e(a, ja_ldp_x(24, 25, 31, 16));
    ja_e(a, ja_ldp_post(29, 30, 31, 64));
    ja_e(a, JA_RET);

    /* jc_vec_arith(a_tag=x0,a_val=x1,b_tag=x2,b_val=x3,op=x4)
     * op: 0=add, 1=sub, 2=mul, 3=div. At least one operand is a vector. */
    ja_label(a, "jc_vec_arith");
    ja_e(a, ja_stp_pre(29, 30, 31, -96));
    ja_e(a, ja_add_i(29, 31, 0));
    ja_e(a, ja_stp_x(24, 25, 31, 16));
    ja_e(a, ja_stp_x(26, 27, 31, 32));
    ja_e(a, ja_str_o(4, 31, 48));
    ja_e(a, ja_mov(24, 0));
    ja_e(a, ja_mov(25, 1));
    ja_e(a, ja_mov(26, 2));
    ja_e(a, ja_mov(27, 3));
    ja_e(a, ja_cmp_i(24, 2));
    ja_bcond(a, JA_EQ, "jva_a_vec");
    ja_e(a, ja_cmp_i(26, 2));
    ja_bcond(a, JA_EQ, "jva_b_vec");
    ja_b(a, "jc_oob");
    ja_label(a, "jva_a_vec");
    ja_e(a, ja_ldr_o(5, 28, 16));
    ja_e(a, ja_add_r(5, 5, 25));
    ja_e(a, ja_ldr_o(7, 5, 0));
    ja_e(a, ja_cmp_i(26, 2));
    ja_bcond(a, JA_NE, "jva_have_n");
    ja_e(a, ja_ldr_o(8, 28, 16));
    ja_e(a, ja_add_r(8, 8, 27));
    ja_e(a, ja_ldr_o(9, 8, 0));
    ja_e(a, ja_cmp_r(7, 9));
    ja_bcond(a, JA_NE, "jc_err_length");
    ja_b(a, "jva_have_n");
    ja_label(a, "jva_b_vec");
    ja_e(a, ja_ldr_o(5, 28, 16));
    ja_e(a, ja_add_r(5, 5, 27));
    ja_e(a, ja_ldr_o(7, 5, 0));
    ja_label(a, "jva_have_n");
    ja_e(a, ja_str_o(7, 31, 56));
    ja_e(a, ja_add_i(0, 7, 1));
    ja_e(a, ja_lsl_i(0, 0, 4));
    ja_bl(a, "jc_arena_alloc");
    ja_e(a, ja_mov(15, 0));
    ja_e(a, ja_str_o(15, 31, 64));
    ja_e(a, ja_ldr_o(5, 28, 16));
    ja_e(a, ja_add_r(6, 5, 15));
    ja_e(a, ja_str_o(6, 31, 80));
    ja_e(a, ja_ldr_o(7, 31, 56));
    ja_e(a, ja_str_o(7, 6, 0));
    ja_e(a, ja_movz(13, 0, 0));
    ja_e(a, ja_ldr_o(14, 31, 56));
    ja_label(a, "jva_loop");
    ja_e(a, ja_ldr_o(14, 31, 56));
    ja_e(a, ja_cmp_r(13, 14));
    ja_bcond(a, JA_GE, "jva_done");
    /* Left element: x8=tag, x9=payload. */
    ja_e(a, ja_cmp_i(24, 2));
    ja_bcond(a, JA_NE, "jva_left_scalar");
    ja_e(a, ja_ldr_o(10, 28, 16));
    ja_e(a, ja_add_r(10, 10, 25));
    ja_e(a, ja_lsl_i(11, 13, 4));
    ja_e(a, ja_add_r(10, 10, 11));
    ja_e(a, ja_add_i(10, 10, 16));
    ja_e(a, ja_ldp_x(8, 9, 10, 0));
    ja_b(a, "jva_left_ready");
    ja_label(a, "jva_left_scalar");
    ja_e(a, ja_mov(8, 24));
    ja_e(a, ja_mov(9, 25));
    ja_label(a, "jva_left_ready");
    /* Right element: x10=tag, x11=payload. */
    ja_e(a, ja_cmp_i(26, 2));
    ja_bcond(a, JA_NE, "jva_right_scalar");
    ja_e(a, ja_ldr_o(12, 28, 16));
    ja_e(a, ja_add_r(12, 12, 27));
    ja_e(a, ja_lsl_i(16, 13, 4));
    ja_e(a, ja_add_r(12, 12, 16));
    ja_e(a, ja_add_i(12, 12, 16));
    ja_e(a, ja_ldp_x(10, 11, 12, 0));
    ja_b(a, "jva_right_ready");
    ja_label(a, "jva_right_scalar");
    ja_e(a, ja_mov(10, 26));
    ja_e(a, ja_mov(11, 27));
    ja_label(a, "jva_right_ready");
    ja_e(a, ja_cmp_i(8, 2));
    ja_bcond(a, JA_EQ, "jva_nested");
    ja_e(a, ja_cmp_i(10, 2));
    ja_bcond(a, JA_NE, "jva_not_nested");
    ja_label(a, "jva_nested");
    ja_e(a, ja_ldr_o(12, 29, 48));
    ja_e(a, ja_str_o(13, 29, 72));
    ja_e(a, ja_mov(0, 8));
    ja_e(a, ja_mov(1, 9));
    ja_e(a, ja_mov(2, 10));
    ja_e(a, ja_mov(3, 11));
    ja_e(a, ja_mov(4, 12));
    ja_bl(a, "jc_vec_arith");
    ja_e(a, ja_ldr_o(13, 29, 72));
    ja_e(a, ja_mov(8, 0));
    ja_e(a, ja_mov(9, 1));
    ja_b(a, "jva_store");
    ja_label(a, "jva_not_nested");
    ja_e(a, ja_orr_r(16, 8, 10));
    ja_cbnz(a, 16, "jva_float");
    ja_e(a, ja_ldr_o(12, 29, 48));
    /* Operations 4..9 are integer-only modulo/shift/bitwise operations. */
    ja_e(a, ja_cmp_i(12, 4));
    ja_bcond(a, JA_GE, "jva_int_bit");
    ja_e(a, ja_cmp_i(12, 0));
    ja_bcond(a, JA_EQ, "jva_i_add");
    ja_e(a, ja_cmp_i(12, 1));
    ja_bcond(a, JA_EQ, "jva_i_sub");
    ja_e(a, ja_cmp_i(12, 2));
    ja_bcond(a, JA_EQ, "jva_i_mul");
    ja_cbz(a, 11, "jc_err_divzero");
    ja_e(a, ja_sdiv(9, 9, 11));
    ja_b(a, "jva_i_done");
    ja_label(a, "jva_i_add");
    ja_e(a, ja_add_r(9, 9, 11));
    ja_b(a, "jva_i_done");
    ja_label(a, "jva_i_sub");
    ja_e(a, ja_sub_r(9, 9, 11));
    ja_b(a, "jva_i_done");
    ja_label(a, "jva_i_mul");
    ja_e(a, ja_mul(9, 9, 11));
    ja_b(a, "jva_i_done");
    ja_label(a, "jva_int_bit");
    ja_e(a, ja_cmp_i(12, 4));
    ja_bcond(a, JA_EQ, "jva_mod");
    ja_e(a, ja_cmp_i(12, 5));
    ja_bcond(a, JA_EQ, "jva_shl");
    ja_e(a, ja_cmp_i(12, 6));
    ja_bcond(a, JA_EQ, "jva_shr");
    ja_e(a, ja_cmp_i(12, 7));
    ja_bcond(a, JA_EQ, "jva_band");
    ja_e(a, ja_cmp_i(12, 8));
    ja_bcond(a, JA_EQ, "jva_bxor");
    ja_e(a, ja_orr_r(9, 9, 11));
    ja_b(a, "jva_i_done");
    ja_label(a, "jva_mod");
    ja_cbz(a, 11, "jc_err_divzero");
    ja_e(a, ja_sdiv(16, 9, 11));
    ja_e(a, ja_msub(9, 16, 11, 9));
    ja_b(a, "jva_i_done");
    ja_label(a, "jva_shl");
    ja_e(a, ja_and_63(11, 11));
    ja_e(a, ja_lslv(9, 9, 11));
    ja_b(a, "jva_i_done");
    ja_label(a, "jva_shr");
    ja_e(a, ja_and_63(11, 11));
    ja_e(a, ja_lsrv(9, 9, 11));
    ja_b(a, "jva_i_done");
    ja_label(a, "jva_band");
    ja_e(a, ja_and_r(9, 9, 11));
    ja_b(a, "jva_i_done");
    ja_label(a, "jva_bxor");
    ja_e(a, ja_eor_r(9, 9, 11));
    ja_label(a, "jva_i_done");
    ja_e(a, ja_movz(8, 0, 0));
    ja_b(a, "jva_store");
    ja_label(a, "jva_float");
    /* The native VM rejects non-integral operands for these operations. */
    ja_e(a, ja_ldr_o(12, 29, 48));
    ja_e(a, ja_cmp_i(12, 4));
    ja_bcond(a, JA_GE, "jc_err_integer");
    ja_e(a, ja_cmp_i(8, 2));
    ja_bcond(a, JA_EQ, "jc_err_numeric");
    ja_e(a, ja_cmp_i(10, 2));
    ja_bcond(a, JA_EQ, "jc_err_numeric");
    ja_cbnz(a, 8, "jva_left_float");
    ja_e(a, ja_scvtf_dx(0, 9));
    ja_b(a, "jva_left_ready_f");
    ja_label(a, "jva_left_float");
    ja_e(a, ja_fmov_dx(0, 9));
    ja_label(a, "jva_left_ready_f");
    ja_cbnz(a, 10, "jva_right_float");
    ja_e(a, ja_scvtf_dx(1, 11));
    ja_b(a, "jva_right_ready_f");
    ja_label(a, "jva_right_float");
    ja_e(a, ja_fmov_dx(1, 11));
    ja_label(a, "jva_right_ready_f");
    ja_e(a, ja_ldr_o(12, 29, 48));
    ja_e(a, ja_cmp_i(12, 0));
    ja_bcond(a, JA_EQ, "jva_f_add");
    ja_e(a, ja_cmp_i(12, 1));
    ja_bcond(a, JA_EQ, "jva_f_sub");
    ja_e(a, ja_cmp_i(12, 2));
    ja_bcond(a, JA_EQ, "jva_f_mul");
    ja_e(a, ja_fcmp0_d(1));
    ja_bcond(a, JA_EQ, "jc_err_divzero");
    ja_e(a, ja_fdiv_d(0, 0, 1));
    ja_b(a, "jva_f_done");
    ja_label(a, "jva_f_add");
    ja_e(a, ja_fadd_d(0, 0, 1));
    ja_b(a, "jva_f_done");
    ja_label(a, "jva_f_sub");
    ja_e(a, ja_fsub_d(0, 0, 1));
    ja_b(a, "jva_f_done");
    ja_label(a, "jva_f_mul");
    ja_e(a, ja_fmul_d(0, 0, 1));
    ja_label(a, "jva_f_done");
    ja_e(a, ja_fmov_xd(9, 0));
    ja_e(a, ja_movz(8, 1, 0));
    ja_label(a, "jva_store");
    ja_e(a, ja_ldr_o(16, 31, 80));
    ja_e(a, ja_lsl_i(17, 13, 4));
    ja_e(a, ja_add_r(16, 16, 17));
    ja_e(a, ja_add_i(16, 16, 16));
    ja_e(a, ja_stp_x(8, 9, 16, 0));
    ja_e(a, ja_add_i(13, 13, 1));
    ja_b(a, "jva_loop");
    ja_label(a, "jva_done");
    ja_e(a, ja_movz(0, 2, 0));
    ja_e(a, ja_ldr_o(1, 31, 64));
    ja_e(a, ja_ldp_x(24, 25, 31, 16));
    ja_e(a, ja_ldp_x(26, 27, 31, 32));
    ja_e(a, ja_ldp_post(29, 30, 31, 96));
    ja_e(a, JA_RET);

    /* jc_vec_reduce(a_tag=x0,a_val=x1,b_tag=x2,b_val=x3,mode=x4)
     * mode 0=sum(a), mode 1=dot(a,b). Returns a tagged scalar. */
    ja_label(a, "jc_vec_reduce");
    ja_e(a, ja_cmp_i(0, 2));
    ja_bcond(a, JA_NE, "jc_oob");
    ja_e(a, ja_cmp_i(4, 1));
    ja_bcond(a, JA_NE, "jvr_sum_mode");
    ja_e(a, ja_cmp_i(2, 2));
    ja_bcond(a, JA_NE, "jc_oob");
    ja_label(a, "jvr_sum_mode");
    ja_e(a, ja_ldr_o(5, 28, 16));
    ja_e(a, ja_add_r(5, 5, 1));
    ja_e(a, ja_ldr_o(6, 5, 0));
    ja_e(a, ja_cmp_i(4, 1));
    ja_bcond(a, JA_NE, "jvr_have_len");
    ja_e(a, ja_ldr_o(7, 28, 16));
    ja_e(a, ja_add_r(7, 7, 3));
    ja_e(a, ja_ldr_o(8, 7, 0));
    ja_e(a, ja_cmp_r(6, 8));
    ja_bcond(a, JA_NE, "jc_err_length");
    ja_label(a, "jvr_have_len");
    ja_e(a, ja_movz(9, 0, 0));
    ja_e(a, ja_movz(10, 0, 0));
    ja_e(a, ja_movz(11, 0, 0));
    ja_label(a, "jvr_loop");
    ja_e(a, ja_cmp_r(11, 6));
    ja_bcond(a, JA_GE, "jvr_done");
    ja_e(a, ja_lsl_i(12, 11, 4));
    ja_e(a, ja_add_r(12, 5, 12));
    ja_e(a, ja_add_i(12, 12, 16));
    ja_e(a, ja_ldp_x(13, 14, 12, 0));
    ja_e(a, ja_cmp_i(4, 1));
    ja_bcond(a, JA_NE, "jvr_sum_product");
    ja_e(a, ja_lsl_i(15, 11, 4));
    ja_e(a, ja_ldr_o(16, 28, 16));
    ja_e(a, ja_add_r(16, 16, 3));
    ja_e(a, ja_add_r(16, 16, 15));
    ja_e(a, ja_add_i(16, 16, 16));
    ja_e(a, ja_ldp_x(15, 16, 16, 0));
    ja_e(a, ja_orr_r(12, 13, 15));
    ja_cbnz(a, 12, "jvr_product_float");
    ja_e(a, ja_mul(18, 14, 16));
    ja_e(a, ja_movz(17, 0, 0));
    ja_b(a, "jvr_accumulate");
    ja_label(a, "jvr_product_float");
    ja_e(a, ja_cmp_i(13, 2));
    ja_bcond(a, JA_EQ, "jc_err_numeric");
    ja_e(a, ja_cmp_i(15, 2));
    ja_bcond(a, JA_EQ, "jc_err_numeric");
    ja_cbnz(a, 13, "jvr_pa_float");
    ja_e(a, ja_scvtf_dx(0, 14));
    ja_b(a, "jvr_pa_ready");
    ja_label(a, "jvr_pa_float");
    ja_e(a, ja_fmov_dx(0, 14));
    ja_label(a, "jvr_pa_ready");
    ja_cbnz(a, 15, "jvr_pb_float");
    ja_e(a, ja_scvtf_dx(1, 16));
    ja_b(a, "jvr_pb_ready");
    ja_label(a, "jvr_pb_float");
    ja_e(a, ja_fmov_dx(1, 16));
    ja_label(a, "jvr_pb_ready");
    ja_e(a, ja_fmul_d(2, 0, 1));
    ja_e(a, ja_fmov_xd(18, 2));
    ja_e(a, ja_movz(17, 1, 0));
    ja_b(a, "jvr_accumulate");
    ja_label(a, "jvr_sum_product");
    ja_e(a, ja_mov(17, 13));
    ja_e(a, ja_mov(18, 14));
    ja_label(a, "jvr_accumulate");
    ja_e(a, ja_cmp_i(17, 2));
    ja_bcond(a, JA_NE, "jvr_tag_ok");
    ja_e(a, ja_cmp_i(4, 0));
    ja_bcond(a, JA_EQ, "jc_err_sum_type");
    ja_b(a, "jc_err_numeric");
    ja_label(a, "jvr_tag_ok");
    ja_cbnz(a, 10, "jvr_existing_float");
    ja_e(a, ja_cmp_i(17, 0));
    ja_bcond(a, JA_NE, "jvr_first_float");
    ja_e(a, ja_add_r(9, 9, 18));
    ja_b(a, "jvr_next");
    ja_label(a, "jvr_first_float");
    ja_e(a, ja_scvtf_dx(3, 9));
    ja_e(a, ja_movz(10, 1, 0));
    ja_e(a, ja_fmov_dx(0, 18));
    ja_e(a, ja_fadd_d(3, 3, 0));
    ja_b(a, "jvr_next");
    ja_label(a, "jvr_existing_float");
    ja_e(a, ja_cmp_i(17, 0));
    ja_bcond(a, JA_NE, "jvr_existing_float_value");
    ja_e(a, ja_scvtf_dx(0, 18));
    ja_b(a, "jvr_add_float");
    ja_label(a, "jvr_existing_float_value");
    ja_e(a, ja_fmov_dx(0, 18));
    ja_label(a, "jvr_add_float");
    ja_e(a, ja_fadd_d(3, 3, 0));
    ja_label(a, "jvr_next");
    ja_e(a, ja_add_i(11, 11, 1));
    ja_b(a, "jvr_loop");
    ja_label(a, "jvr_done");
    ja_cbnz(a, 10, "jvr_return_float");
    ja_e(a, ja_movz(0, 0, 0));
    ja_e(a, ja_mov(1, 9));
    ja_e(a, JA_RET);
    ja_label(a, "jvr_return_float");
    ja_e(a, ja_movz(0, 1, 0));
    ja_e(a, ja_fmov_xd(1, 3));
    ja_e(a, JA_RET);

    /* jc_vec_print(x0=arena offset), x18=1 suppresses helper newlines. */
    ja_label(a, "jc_vec_print");
    ja_e(a, ja_stp_pre(29, 30, 31, -96));
    ja_e(a, ja_add_i(29, 31, 0));
    ja_e(a, ja_stp_x(24, 25, 31, 16));
    ja_e(a, ja_stp_x(26, 27, 31, 32));
    ja_e(a, ja_ldr_o(27, 28, 16));
    ja_e(a, ja_add_r(24, 27, 0));
    ja_e(a, ja_ldr_o(25, 24, 0));
    ja_e(a, ja_movz(26, 0, 0));
    ja_e(a, ja_movz(1, '[', 0));
    ja_e(a, 0x39000000U | (64U << 10) | (29U << 5) | 1U);
    ja_e(a, ja_movz(0, 1, 0));
    ja_e(a, ja_add_i(1, 29, 64));
    ja_e(a, ja_movz(2, 1, 0));
    ja_e(a, ja_movz(8, 64, 0));
    ja_e(a, JA_SVC);
    ja_label(a, "jvp_loop");
    ja_e(a, ja_cmp_r(26, 25));
    ja_bcond(a, JA_GE, "jvp_done");
    ja_cbnz(a, 26, "jvp_separator");
    ja_b(a, "jvp_element");
    ja_label(a, "jvp_separator");
    ja_e(a, ja_movz(1, ',', 0));
    ja_e(a, 0x39000000U | (64U << 10) | (29U << 5) | 1U);
    ja_e(a, ja_movz(1, ' ', 0));
    ja_e(a, 0x39000000U | (65U << 10) | (29U << 5) | 1U);
    ja_e(a, ja_movz(0, 1, 0));
    ja_e(a, ja_add_i(1, 29, 64));
    ja_e(a, ja_movz(2, 2, 0));
    ja_e(a, ja_movz(8, 64, 0));
    ja_e(a, JA_SVC);
    ja_label(a, "jvp_element");
    ja_e(a, ja_lsl_i(1, 26, 4));
    ja_e(a, ja_add_r(12, 24, 1));
    ja_e(a, ja_add_i(12, 12, 16));
    ja_e(a, ja_ldp_x(0, 1, 12, 0));
    ja_e(a, ja_cmp_i(0, 0));
    ja_bcond(a, JA_EQ, "jvp_int");
    ja_e(a, ja_cmp_i(0, 1));
    ja_bcond(a, JA_EQ, "jvp_float");
    ja_e(a, ja_cmp_i(0, 2));
    ja_bcond(a, JA_NE, "jc_oob");
    ja_load_u64(a, 1, 0x00005d2e2e2e5bULL);
    ja_e(a, ja_str_o(1, 29, 64));
    ja_e(a, ja_movz(0, 1, 0));
    ja_e(a, ja_add_i(1, 29, 64));
    ja_e(a, ja_movz(2, 5, 0));
    ja_e(a, ja_movz(8, 64, 0));
    ja_e(a, JA_SVC);
    ja_b(a, "jvp_next");
    ja_label(a, "jvp_int");
    ja_e(a, ja_mov(0, 1));
    ja_e(a, ja_movz(18, 1, 0));
    ja_bl(a, "jc_print_int");
    ja_b(a, "jvp_next");
    ja_label(a, "jvp_float");
    ja_e(a, ja_mov(0, 1));
    ja_e(a, ja_movz(18, 1, 0));
    ja_bl(a, "jc_print_flt");
    ja_label(a, "jvp_next");
    ja_e(a, ja_add_i(26, 26, 1));
    ja_b(a, "jvp_loop");
    ja_label(a, "jvp_done");
    ja_e(a, ja_movz(1, ']', 0));
    ja_e(a, 0x39000000U | (64U << 10) | (29U << 5) | 1U);
    ja_e(a, ja_movz(10, 10, 0));
    ja_e(a, 0x39000000U | (65U << 10) | (29U << 5) | 10U);
    ja_e(a, ja_movz(0, 1, 0));
    ja_e(a, ja_add_i(1, 29, 64));
    ja_e(a, ja_movz(2, 2, 0));
    ja_e(a, ja_movz(8, 64, 0));
    ja_e(a, JA_SVC);
    ja_e(a, ja_ldp_x(24, 25, 31, 16));
    ja_e(a, ja_ldp_x(26, 27, 31, 32));
    ja_e(a, ja_ldp_post(29, 30, 31, 96));
    ja_e(a, JA_RET);
}

static inline void jc_emit_oob_handlers(JyAsm *a) {
    ja_label(a, "jc_oob");
    jc_emit_error_text(a, "[jytron] runtime bounds error\n");
    /* Vector errors have stable VM-compatible diagnostics.  Keep the old
       generic handler for pre-existing array/system error paths. */
    jc_emit_error_handler(a, "jc_err_numeric", "expected numeric value\n");
    jc_emit_error_handler(a, "jc_err_integer", "expected integer value\n");
    jc_emit_error_handler(a, "jc_err_length", "vector length mismatch\n");
    jc_emit_error_handler(a, "jc_err_divzero", "division by zero\n");
    jc_emit_error_handler(a, "jc_err_sum_type", "sum: expected numeric vector\n");
    jc_emit_error_handler(a, "jc_err_sum_call", "built-in 'sum' is unsupported or called with wrong argument count (1)\n");
    jc_emit_error_handler(a, "jc_err_dot_call", "built-in 'dot' is unsupported or called with wrong argument count (2)\n");
    jc_emit_error_handler(a, "jc_err_len_call", "built-in 'len' is unsupported or called with wrong argument count (1)\n");
}

/* ---------------- Pre-scan Prog for arrays, globals, helper flags ---------------- */
static inline void jc_prescan(JcCtx *c) {
    const Prog *pr = c->pr;
    for (size_t i = 0; i < pr->code_len; i++) {
        const Instr *ins = &pr->code[i];
        switch (ins->op) {
            case OP_DIM:   jc_add_arr(c, ins->s0, JC_I64,  ins->ival); break;
            case OP_FDIM:  jc_add_arr(c, ins->s0, JC_F32,  ins->ival); break;
            case OP_P8DIM: jc_add_arr(c, ins->s0, JC_PAK8, ins->ival); break;
            case OP_I8DIM: jc_add_arr(c, ins->s0, JC_I8,   ins->ival); break;
            case OP_HDIM:  jc_add_arr(c, ins->s0, JC_HALF, ins->ival); break;
            case OP_PDIM:  jc_add_arr(c, ins->s0, JC_PAK,  ins->ival); break;
            case OP_PRINT: c->need_print_int = 1; c->need_print_flt = 1; break;
            case OP_CALL:
                if ((ins->flags & 1) &&
                    (strcmp(ins->s0, "sha256_block") == 0 ||
                     ((ins->flags & JY_CALL_SHA256_ALIAS) && ins->s1 &&
                      strcmp(ins->s1, "sha256_block") == 0))) c->need_sha = 1;
                if (strcmp(ins->s0, "sum") == 0 || strcmp(ins->s0, "dot") == 0 ||
                    strcmp(ins->s0, "len") == 0) {
                    c->need_vec = 1;
                    c->need_arena = 1;
                    c->need_print_int = 1;
                    c->need_print_flt = 1;
                }
                break;
            case OP_VEC:
                c->need_vec = 1;
                c->need_arena = 1;
                c->need_print_int = 1;
                c->need_print_flt = 1;
                break;
            case OP_PRINTS: c->need_print_str = 1; break;
            case OP_LOAD_BIN: c->need_sha = 1; break;
            case OP_TR_OP:
                if (strcmp(ins->s0, "read_bin_sha") == 0) c->need_sha = 1;
                else if (strcmp(ins->s0, "read_bin") != 0 &&
                         strcmp(ins->s0, "write_bin") != 0 &&
                         strcmp(ins->s0, "quality") != 0 &&
                         strcmp(ins->s0, "u8_write") != 0 &&
                         strcmp(ins->s0, "u32_write") != 0 &&
                         strcmp(ins->s0, "u64_write") != 0) c->need_tr = 1;
                break;
            case OP_TR_EXPR:
                if (strcmp(ins->s0, "argmax_f") == 0) c->need_tr = 1;
                if (strcmp(ins->s0, "file_prefetch") == 0 || strcmp(ins->s0, "file_prefetch_sync") == 0 ||
                    strcmp(ins->s0, "file_pread_async") == 0 || strcmp(ins->s0, "file_pread_wait") == 0) c->need_pf = 1;
                if (strcmp(ins->s0, "rmsnorm_q8") == 0 || strcmp(ins->s0, "swiglu_q8") == 0) {
                    c->need_fuse = 1;
                    c->need_tr = 1; /* jc_exp_s */
                }
                break;
            default: break;
        }
        if (c->failed) return;
    }
    /* Collect global names (top-level STORE outside function bodies) */
    for (size_t i = 0; i < pr->code_len; i++) {
        int in_fn = 0;
        for (size_t f = 0; f < pr->func_len; f++) {
            if (i >= pr->funcs[f].entry && i < pr->funcs[f].end) { in_fn = 1; break; }
        }
        if (!in_fn && pr->code[i].op == OP_STORE) {
            jc_get_or_add_glob(c, pr->code[i].s0);
        }
    }
}

static inline int jc_is_in_fn(const Prog *pr, size_t pc, size_t *out_fidx) {
    for (size_t f = 0; f < pr->func_len; f++) {
        if (pc >= pr->funcs[f].entry && pc < pr->funcs[f].end) {
            if (out_fidx) *out_fidx = f;
            return 1;
        }
    }
    return 0;
}

static inline int jc_parse_hex_digest(const char *hex, uint32_t out[8]) {
    if (!hex || strlen(hex) != 64) return 0;
    for (int i = 0; i < 8; i++) {
        uint32_t w = 0;
        for (int j = 0; j < 8; j++) {
            char ch = hex[i * 8 + j];
            uint32_t d;
            if (ch >= '0' && ch <= '9') d = (uint32_t)(ch - '0');
            else if (ch >= 'a' && ch <= 'f') d = (uint32_t)(ch - 'a' + 10);
            else return 0;
            w = (w << 4) | d;
        }
        out[i] = w;
    }
    return 1;
}

static inline void jc_emit_tr_op(JcCtx *c, const Instr *ins) {
    JyAsm *a = c->a;
    const char *op = ins->s0;
    if (strcmp(op, "quality") == 0) {
        if (strcmp(ins->s1, "lossless") == 0) ja_e(a, ja_movz(22, 1, 0));
        else if (strcmp(ins->s1, "fast") == 0) ja_e(a, ja_movz(22, 0, 0));
        else jc_fail(c, "quality: invalid mode '%s' (expected 'lossless' or 'fast')", ins->s1);
        return;
    }
    if (strcmp(op, "read_bin") == 0 || strcmp(op, "read_bin_sha") == 0) {
        int is_sha = (strcmp(op, "read_bin_sha") == 0);
        int ai = jc_find_arr(c, ins->names[0]);
        if (ai < 0) { jc_fail(c, "%s: unknown buffer '%s'", op, ins->names[0]); return; }
        const JcArr *ar = &c->arrs[ai];
        jc_pop_as_i64(c, 3); /* off */
        jc_pop_as_i64(c, 2); /* nbytes */
        /* Check 0 <= off and 0 <= nbytes <= ar->nbytes */
        ja_e(a, ja_cmp_i(3, 0)); ja_bcond(a, JA_LT, "jro_e4");
        ja_e(a, ja_cmp_i(2, 0)); ja_bcond(a, JA_LT, "jro_e4");
        ja_load_u64(a, 10, ar->nbytes);
        ja_e(a, ja_cmp_r(2, 10)); ja_bcond(a, JA_HI, "jc_oob");
        jc_arr_base(a, 1, ar->off);
        size_t p_off = ja_ro_cstr(a, ins->s1);
        jc_ro_addr(a, 0, p_off);
        if (!is_sha) {
            ja_bl(a, "jc_read_off");
        } else {
            uint32_t dig[8];
            if (!jc_parse_hex_digest(ins->names[1], dig)) {
                jc_fail(c, "read_bin_sha: hash must be 64 lowercase hex sha256 digits");
                return;
            }
            size_t d_off = ja_ro_append(a, dig, 32, 8);
            ja_e(a, ja_mov(4, 3)); /* off */
            ja_e(a, ja_mov(3, 2)); /* nbytes */
            ja_e(a, ja_mov(2, 1)); /* dst */
            jc_ro_addr(a, 1, d_off);
            jc_ro_addr(a, 5, c->sha_k_ro_off);
            ja_bl(a, "jc_read_sha");
        }
        return;
    }
    if (strcmp(op, "write_bin") == 0) {
        int ai = jc_find_arr(c, ins->names[0]);
        if (ai < 0) { jc_fail(c, "write_bin: unknown buffer '%s'", ins->names[0]); return; }
        const JcArr *ar = &c->arrs[ai];
        jc_pop_as_i64(c, 2);
        ja_e(a, ja_cmp_i(2, 0)); ja_bcond(a, JA_LT, "jc_oob");
        ja_load_u64(a, 10, ar->nbytes);
        ja_e(a, ja_cmp_r(2, 10)); ja_bcond(a, JA_HI, "jc_oob");
        jc_arr_base(a, 1, ar->off);
        size_t p_off = ja_ro_cstr(a, ins->s1);
        jc_ro_addr(a, 0, p_off);
        ja_bl(a, "jc_write_all");
        return;
    }
    if (strcmp(op, "u8_write") == 0 || strcmp(op, "u32_write") == 0 || strcmp(op, "u64_write") == 0) {
        int ai = jc_find_arr(c, ins->names[0]);
        if (ai < 0 || c->arrs[ai].kind != JC_PAK8) { jc_fail(c, "%s: expected pack8 buffer", op); return; }
        const JcArr *ar = &c->arrs[ai];
        jc_pop_as_i64(c, 1); /* val */
        jc_pop_as_i64(c, 0); /* byte off */
        uint64_t width = strcmp(op, "u8_write") == 0 ? 1ULL : (strcmp(op, "u32_write") == 0 ? 4ULL : 8ULL);
        ja_e(a, ja_cmp_i(0, 0)); ja_bcond(a, JA_LT, "jc_oob");
        ja_load_u64(a, 10, ar->nbytes - width);
        ja_e(a, ja_cmp_r(0, 10)); ja_bcond(a, JA_HI, "jc_oob");
        jc_arr_base(a, 2, ar->off);
        if (width == 1) ja_e(a, ja_strb_r(1, 2, 0));
        else if (width == 4) ja_e(a, ja_str_w_r(1, 2, 0));
        else ja_e(a, ja_str_x_r(1, 2, 0));
        return;
    }
    if (strcmp(op, "buf_copy") == 0) {
        int idst = jc_find_arr(c, ins->names[0]);
        int isrc = jc_find_arr(c, ins->names[1]);
        if (idst < 0 || isrc < 0 || c->arrs[idst].kind != JC_PAK8 || c->arrs[isrc].kind != JC_PAK8) {
            jc_fail(c, "buf_copy: expected pack8 buffers"); return;
        }
        int id = c->lbl_seq++;
        char l_lp[48], l_dn[48], l_bk[48], l_blp[48];
        snprintf(l_lp, sizeof(l_lp), "bc_f_%d", id);
        snprintf(l_blp, sizeof(l_blp), "bc_b_%d", id);
        snprintf(l_bk, sizeof(l_bk), "bc_k_%d", id);
        snprintf(l_dn, sizeof(l_dn), "bc_d_%d", id);
        jc_pop_as_i64(c, 3); /* n */
        jc_pop_as_i64(c, 2); /* soff */
        jc_pop_as_i64(c, 1); /* doff */
        ja_e(a, ja_cmp_i(1, 0)); ja_bcond(a, JA_LT, "jc_oob");
        ja_e(a, ja_cmp_i(2, 0)); ja_bcond(a, JA_LT, "jc_oob");
        ja_e(a, ja_cmp_i(3, 0)); ja_bcond(a, JA_LT, "jc_oob");
        ja_e(a, ja_add_r(4, 1, 3)); ja_load_u64(a, 10, c->arrs[idst].nbytes); ja_e(a, ja_cmp_r(4, 10)); ja_bcond(a, JA_HI, "jc_oob");
        ja_e(a, ja_add_r(4, 2, 3)); ja_load_u64(a, 10, c->arrs[isrc].nbytes); ja_e(a, ja_cmp_r(4, 10)); ja_bcond(a, JA_HI, "jc_oob");
        jc_arr_base(a, 4, c->arrs[idst].off); ja_e(a, ja_add_r(4, 4, 1));
        jc_arr_base(a, 5, c->arrs[isrc].off); ja_e(a, ja_add_r(5, 5, 2));
        ja_e(a, ja_cmp_r(4, 5)); ja_bcond(a, JA_HI, l_bk);
        ja_e(a, ja_movz(6, 0, 0));
        ja_label(a, l_lp);
        ja_e(a, ja_cmp_r(6, 3)); ja_bcond(a, JA_GE, l_dn);
        ja_e(a, ja_ldrb_r(7, 5, 6));
        ja_e(a, ja_strb_r(7, 4, 6));
        ja_e(a, ja_add_i(6, 6, 1));
        ja_b(a, l_lp);
        ja_label(a, l_bk);
        ja_e(a, ja_mov(6, 3));
        ja_label(a, l_blp);
        ja_cbz(a, 6, l_dn);
        ja_e(a, ja_sub_i(6, 6, 1));
        ja_e(a, ja_ldrb_r(7, 5, 6));
        ja_e(a, ja_strb_r(7, 4, 6));
        ja_b(a, l_blp);
        ja_label(a, l_dn);
        return;
    }
    if (strcmp(op, "buf_fill") == 0) {
        int idst = jc_find_arr(c, ins->names[0]);
        if (idst < 0 || c->arrs[idst].kind != JC_PAK8) { jc_fail(c, "buf_fill: expected pack8 buffer"); return; }
        int id = c->lbl_seq++;
        char l_lp[48], l_dn[48];
        snprintf(l_lp, sizeof(l_lp), "bf_l_%d", id);
        snprintf(l_dn, sizeof(l_dn), "bf_d_%d", id);
        jc_pop_as_i64(c, 3); /* val */
        jc_pop_as_i64(c, 2); /* n */
        jc_pop_as_i64(c, 1); /* off */
        ja_e(a, ja_cmp_i(1, 0)); ja_bcond(a, JA_LT, "jc_oob");
        ja_e(a, ja_cmp_i(2, 0)); ja_bcond(a, JA_LT, "jc_oob");
        ja_e(a, ja_add_r(4, 1, 2)); ja_load_u64(a, 10, c->arrs[idst].nbytes); ja_e(a, ja_cmp_r(4, 10)); ja_bcond(a, JA_HI, "jc_oob");
        jc_arr_base(a, 4, c->arrs[idst].off); ja_e(a, ja_add_r(4, 4, 1));
        ja_e(a, ja_movz(6, 0, 0));
        ja_label(a, l_lp);
        ja_e(a, ja_cmp_r(6, 2)); ja_bcond(a, JA_GE, l_dn);
        ja_e(a, ja_strb_r(3, 4, 6));
        ja_e(a, ja_add_i(6, 6, 1));
        ja_b(a, l_lp);
        ja_label(a, l_dn);
        return;
    }
    if (strcmp(op, "chmod_exec") == 0) {
        int ip = jc_find_arr(c, ins->names[0]);
        if (ip < 0 || c->arrs[ip].kind != JC_PAK8) { jc_fail(c, "chmod_exec: expected pack8 buffer"); return; }
        int id = c->lbl_seq++;
        char l_cp[48], l_cpd[48];
        snprintf(l_cp, sizeof(l_cp), "cx_cp_%d", id);
        snprintf(l_cpd, sizeof(l_cpd), "cx_cd_%d", id);
        jc_pop_as_i64(c, 12); /* plen */
        ja_e(a, ja_cmp_i(12, 0)); ja_bcond(a, JA_LT, "jc_oob");
        ja_load_u64(a, 10, 4095ULL); ja_e(a, ja_cmp_r(12, 10)); ja_bcond(a, JA_HI, "jc_oob");
        ja_load_u64(a, 10, c->arrs[ip].nbytes); ja_e(a, ja_cmp_r(12, 10)); ja_bcond(a, JA_HI, "jc_oob");
        ja_e(a, ja_sub_i_lsl12(31, 31, 1));
        jc_arr_base(a, 9, c->arrs[ip].off);
        ja_e(a, ja_add_i(1, 31, 0));
        ja_e(a, ja_movz(14, 0, 0));
        ja_label(a, l_cp);
        ja_e(a, ja_cmp_r(14, 12)); ja_bcond(a, JA_GE, l_cpd);
        ja_e(a, ja_ldrb_r(15, 9, 14));
        ja_e(a, ja_strb_r(15, 1, 14));
        ja_e(a, ja_add_i(14, 14, 1));
        ja_b(a, l_cp);
        ja_label(a, l_cpd);
        ja_e(a, ja_strb_r(31, 1, 12));
        /* fchmodat(-100, sp, 0755=493, 0) */
        ja_load_i64(a, 0, -100LL);
        ja_e(a, ja_add_i(1, 31, 0));
        ja_e(a, ja_movz(2, 493, 0));
        ja_e(a, ja_movz(3, 0, 0));
        ja_e(a, ja_movz(8, 53, 0)); /* SYS_fchmodat */
        ja_e(a, JA_SVC);
        ja_e(a, ja_add_i_lsl12(31, 31, 1));
        return;
    }
    if (strcmp(op, "embed8") == 0) {
        int iw = jc_find_arr(c, ins->names[0]);
        int ix = jc_find_arr(c, ins->names[1]);
        if (iw < 0 || ix < 0) { jc_fail(c, "embed8: unknown buffer"); return; }
        jc_pop_as_i64(c, 5); /* mod */
        jc_pop_as_i64(c, 4); /* d */
        jc_pop_as_i64(c, 1); /* ws_off */
        jc_pop_as_i64(c, 0); /* wq_off */
        jc_pop_as_i64(c, 3); /* tok */
        jc_arr_base(a, 9, c->arrs[iw].off);
        ja_e(a, ja_add_r(0, 9, 0));
        ja_e(a, ja_add_r(1, 9, 1));
        jc_arr_base(a, 2, c->arrs[ix].off);
        ja_bl(a, "jc_embed8");
        return;
    }
    if (strcmp(op, "rmsnorm") == 0 || strcmp(op, "rmsnorm_e") == 0) {
        int ix = jc_find_arr(c, ins->names[0]);
        int iw = jc_find_arr(c, ins->names[1]);
        int io = jc_find_arr(c, ins->names[2]);
        if (ix < 0 || iw < 0 || io < 0) { jc_fail(c, "%s: unknown buffer", op); return; }
        if (strcmp(op, "rmsnorm_e") == 0) {
            jc_pop_as_i64(c, 4);
            ja_e(a, ja_scvtf_dx(0, 4));
            { uint64_t b; double u = 1e-6; memcpy(&b, &u, 8); ja_load_u64(a, 15, b); }
            ja_e(a, ja_fmov_dx(1, 15));
            ja_e(a, ja_fmul_d(0, 0, 1));
            ja_e(a, ja_fcvt_sd(0, 0));
            ja_e(a, ja_fmov_ws(4, 0));
        } else {
            ja_load_u64(a, 4, 0x3727C5ACU); /* 1e-5f */
        }
        jc_pop_as_i64(c, 3); /* n */
        jc_pop_as_i64(c, 7); /* o_off */
        jc_pop_as_i64(c, 6); /* w_off */
        jc_pop_as_i64(c, 5); /* x_off */
        jc_arr_base(a, 0, c->arrs[ix].off); ja_e(a, ja_lsl_i(5, 5, 2)); ja_e(a, ja_add_r(0, 0, 5));
        jc_arr_base(a, 1, c->arrs[iw].off); ja_e(a, ja_add_r(1, 1, 6));
        jc_arr_base(a, 2, c->arrs[io].off); ja_e(a, ja_lsl_i(7, 7, 2)); ja_e(a, ja_add_r(2, 2, 7));
        ja_bl(a, "jc_rmsnorm");
        return;
    }
    if (strcmp(op, "quant8") == 0) {
        int ix = jc_find_arr(c, ins->names[0]);
        int iq = jc_find_arr(c, ins->names[1]);
        int is = jc_find_arr(c, ins->names[2]);
        if (ix < 0 || iq < 0 || is < 0) { jc_fail(c, "quant8: unknown buffer"); return; }
        jc_pop_as_i64(c, 4); /* B */
        jc_pop_as_i64(c, 3); /* n */
        jc_pop_as_i64(c, 6); /* x_off */
        jc_arr_base(a, 0, c->arrs[ix].off); ja_e(a, ja_lsl_i(6, 6, 2)); ja_e(a, ja_add_r(0, 0, 6));
        jc_arr_base(a, 1, c->arrs[iq].off);
        jc_arr_base(a, 2, c->arrs[is].off);
        ja_e(a, ja_mov(5, 22)); /* quality */
        ja_bl(a, "jc_quant8");
        return;
    }
    if (strcmp(op, "lin8") == 0) {
        int iw = jc_find_arr(c, ins->names[0]);
        int iq = jc_find_arr(c, ins->names[1]);
        int is = jc_find_arr(c, ins->names[2]);
        int iy = jc_find_arr(c, ins->names[3]);
        if (iw < 0 || iq < 0 || is < 0 || iy < 0) { jc_fail(c, "lin8: unknown buffer"); return; }
        jc_pop_as_i64(c, 8);  /* mod */
        jc_pop_as_i64(c, 7);  /* B */
        jc_pop_as_i64(c, 6);  /* K */
        jc_pop_as_i64(c, 5);  /* R */
        jc_pop_as_i64(c, 12); /* y_off */
        jc_pop_as_i64(c, 11); /* ws_off */
        jc_pop_as_i64(c, 10); /* wq_off */
        jc_arr_base(a, 9, c->arrs[iw].off);
        ja_e(a, ja_add_r(0, 9, 10));
        ja_e(a, ja_add_r(1, 9, 11));
        jc_arr_base(a, 2, c->arrs[iq].off);
        jc_arr_base(a, 3, c->arrs[is].off);
        jc_arr_base(a, 4, c->arrs[iy].off);
        ja_e(a, ja_lsl_i(12, 12, 2)); ja_e(a, ja_add_r(4, 4, 12));
        ja_e(a, ja_mov(9, 22));
        ja_bl(a, "jc_lin8");
        return;
    }
    if (strcmp(op, "rope") == 0) {
        int iq = jc_find_arr(c, ins->names[0]);
        int ic = jc_find_arr(c, ins->names[1]);
        int is = jc_find_arr(c, ins->names[2]);
        if (iq < 0 || ic < 0 || is < 0) { jc_fail(c, "rope: unknown buffer"); return; }
        jc_pop_as_i64(c, 5); /* hd */
        jc_pop_as_i64(c, 4); /* n_h */
        jc_pop_as_i64(c, 3); /* pos */
        jc_pop_as_i64(c, 6); /* qk_off */
        jc_arr_base(a, 0, c->arrs[iq].off); ja_e(a, ja_lsl_i(6, 6, 2)); ja_e(a, ja_add_r(0, 0, 6));
        jc_arr_base(a, 1, c->arrs[ic].off);
        jc_arr_base(a, 2, c->arrs[is].off);
        ja_bl(a, "jc_rope");
        return;
    }
    if (strcmp(op, "kv_write") == 0) {
        int ik = jc_find_arr(c, ins->names[0]);
        int iv = jc_find_arr(c, ins->names[1]);
        int ikc = jc_find_arr(c, ins->names[2]);
        int ivc = jc_find_arr(c, ins->names[3]);
        if (ik < 0 || iv < 0 || ikc < 0 || ivc < 0) { jc_fail(c, "kv_write: unknown buffer"); return; }
        jc_pop_as_i64(c, 7); /* kv_dim */
        jc_pop_as_i64(c, 6); /* max_ctx */
        jc_pop_as_i64(c, 5); /* pos */
        jc_pop_as_i64(c, 4); /* layer */
        jc_arr_base(a, 0, c->arrs[ik].off);
        jc_arr_base(a, 1, c->arrs[iv].off);
        jc_arr_base(a, 2, c->arrs[ikc].off);
        jc_arr_base(a, 3, c->arrs[ivc].off);
        ja_bl(a, "jc_kv_write");
        return;
    }
    if (strcmp(op, "gqa") == 0) {
        int iq = jc_find_arr(c, ins->names[0]);
        int ikc = jc_find_arr(c, ins->names[1]);
        int ivc = jc_find_arr(c, ins->names[2]);
        int io = jc_find_arr(c, ins->names[3]);
        int ia = jc_find_arr(c, ins->names[4]);
        if (iq < 0 || ikc < 0 || ivc < 0 || io < 0 || ia < 0) { jc_fail(c, "gqa: unknown buffer"); return; }
        jc_pop_as_i64(c, 10); /* hd */
        jc_pop_as_i64(c, 9);  /* n_kv */
        jc_pop_as_i64(c, 8);  /* n_h */
        jc_pop_as_i64(c, 7);  /* max_ctx */
        jc_pop_as_i64(c, 6);  /* pos */
        jc_pop_as_i64(c, 5);  /* layer */
        jc_arr_base(a, 0, c->arrs[iq].off);
        jc_arr_base(a, 1, c->arrs[ikc].off);
        jc_arr_base(a, 2, c->arrs[ivc].off);
        jc_arr_base(a, 3, c->arrs[io].off);
        jc_arr_base(a, 4, c->arrs[ia].off);
        ja_bl(a, "jc_gqa");
        return;
    }
    if (strcmp(op, "silu_mul") == 0 || strcmp(op, "softmax") == 0 || strcmp(op, "add_f") == 0) {
        int ia = jc_find_arr(c, ins->names[0]);
        int ib = jc_find_arr(c, ins->names[1]);
        if (ia < 0 || ib < 0) { jc_fail(c, "%s: unknown buffer", op); return; }
        jc_pop_as_i64(c, 2); /* n */
        /* The elementwise kernels use n as an element count.  Reject negative
           counts and counts beyond either input/output buffer before entering
           the native loop; otherwise a malformed program can access memory
           outside the statically allocated arena arrays. */
        ja_e(a, ja_cmp_i(2, 0)); ja_bcond(a, JA_LT, "jc_oob");
        ja_load_u64(a, 10, (uint64_t)c->arrs[ia].len);
        ja_e(a, ja_cmp_r(2, 10)); ja_bcond(a, JA_HI, "jc_oob");
        ja_load_u64(a, 10, (uint64_t)c->arrs[ib].len);
        ja_e(a, ja_cmp_r(2, 10)); ja_bcond(a, JA_HI, "jc_oob");
        jc_arr_base(a, 0, c->arrs[ia].off);
        jc_arr_base(a, 1, c->arrs[ib].off);
        if (strcmp(op, "silu_mul") == 0) ja_bl(a, "jc_silu_mul");
        else if (strcmp(op, "softmax") == 0) ja_bl(a, "jc_softmax");
        else ja_bl(a, "jc_add_f");
        return;
    }
    if (strcmp(op, "topk_f") == 0) {
        int is = jc_find_arr(c, ins->names[0]);
        int ii = jc_find_arr(c, ins->names[1]);
        int iv = jc_find_arr(c, ins->names[2]);
        if (is < 0 || ii < 0 || iv < 0) { jc_fail(c, "topk_f: unknown buffer"); return; }
        jc_pop_as_i64(c, 4); /* k */
        jc_pop_as_i64(c, 3); /* n */
        jc_arr_base(a, 0, c->arrs[is].off);
        jc_arr_base(a, 1, c->arrs[ii].off);
        jc_arr_base(a, 2, c->arrs[iv].off);
        ja_bl(a, "jc_topk_f");
        return;
    }
    jc_fail(c, "unsupported AOT operation '%s'", op);
}

static inline void jc_emit_instr(JcCtx *c, size_t pc, const Instr *ins) {
    JyAsm *a = c->a;
    char lbl[48];
    snprintf(lbl, sizeof(lbl), "L_%zu", pc);
    ja_label(a, lbl);

    switch (ins->op) {
        case OP_DIM: case OP_FDIM: case OP_P8DIM: case OP_I8DIM: case OP_HDIM:
            /* Allocated statically in mmap arena (already zero-initialized). */
            break;

        case OP_PDIM: {
            int ai = jc_find_arr(c, ins->s0);
            if (ai < 0) { jc_fail(c, "pack '%s' missing", ins->s0); return; }
            if (c->arrs[ai].nbytes > 0) {
                char lp[48];
                snprintf(lp, sizeof(lp), "pdim_%d", c->lbl_seq++);
                jc_arr_base(a, 9, c->arrs[ai].off);
                ja_load_u64(a, 10, c->arrs[ai].nbytes);
                ja_e(a, ja_movz(11, 0x77, 0));
                ja_label(a, lp);
                ja_e(a, ja_sub_i(10, 10, 1));
                ja_e(a, ja_strb_r(11, 9, 10));
                ja_cbnz(a, 10, lp);
            }
            break;
        }

        case OP_PUSH:
            if (ins->is_flt) {
                uint64_t bits;
                memcpy(&bits, &ins->fval, 8);
                ja_load_u64(a, 0, bits);
                jc_push_f64_reg(a, 0);
            } else {
                ja_load_i64(a, 0, ins->ival);
                jc_push_i64_reg(a, 0);
            }
            break;

        case OP_LOAD: {
            if (c->in_fn) {
                int li = jc_find_slot(c->locals, c->n_locals, ins->s0);
                if (li >= 0) {
                    jc_load_slot(a, 21, c->locals[li].off, 0, 1);
                    jc_push_tagged(a, 0, 1);
                    break;
                }
            }
            int gi = jc_find_slot(c->globs, c->n_globs, ins->s0);
            if (gi < 0) { jc_fail(c, "undefined variable '%s'", ins->s0); return; }
            jc_load_slot(a, 19, c->globs[gi].off, 0, 1);
            jc_push_tagged(a, 0, 1);
            break;
        }

        case OP_STORE: {
            jc_pop_tagged(a, 0, 1);
            if (c->in_fn) {
                uint64_t off = jc_get_or_add_local(c, ins->s0);
                jc_store_slot(a, 21, off, 0, 1);
            } else {
                uint64_t off = jc_get_or_add_glob(c, ins->s0);
                jc_store_slot(a, 19, off, 0, 1);
            }
            break;
        }

        case OP_NEG: {
            char lf[48], ld[48], lv[48], la[48];
            int id = c->lbl_seq++;
            snprintf(lf, sizeof(lf), "neg_f_%d", id);
            snprintf(ld, sizeof(ld), "neg_d_%d", id);
            snprintf(lv, sizeof(lv), "neg_v_%d", id);
            snprintf(la, sizeof(la), "neg_a_%d", id);
            jc_pop_tagged(a, 0, 1);
            if (c->need_vec) {
                ja_e(a, ja_cmp_i(0, 2));
                ja_bcond(a, JA_NE, lv);
                ja_e(a, ja_movz(2, 0, 0));
                ja_load_i64(a, 3, -1LL);
                ja_e(a, ja_movz(4, 2, 0));
                ja_bl(a, "jc_vec_arith");
                jc_push_tagged(a, 0, 1);
                ja_b(a, la);
                ja_label(a, lv);
            }
            ja_cbnz(a, 0, lf);
            ja_e(a, ja_movz(2, 0, 0));
            ja_e(a, ja_sub_r(1, 2, 1));
            ja_b(a, ld);
            ja_label(a, lf);
            ja_e(a, ja_fmov_dx(0, 1));
            ja_e(a, ja_fneg_d(0, 0));
            ja_e(a, ja_fmov_xd(1, 0));
            ja_label(a, ld);
            jc_push_tagged(a, 0, 1);
            if (c->need_vec) ja_label(a, la);
            break;
        }

        case OP_ADD: case OP_SUB: case OP_MUL: case OP_DIV:
        case OP_LT: case OP_GT: case OP_EQ: case OP_LE: case OP_GE: case OP_NE: {
            int id = c->lbl_seq++;
            char l_flt[48], l_done[48], l_bflt[48], l_go[48];
            char l_vec[48], l_all[48];
            snprintf(l_flt, sizeof(l_flt), "bo_f_%d", id);
            snprintf(l_done, sizeof(l_done), "bo_d_%d", id);
            snprintf(l_bflt, sizeof(l_bflt), "bo_bf_%d", id);
            snprintf(l_go, sizeof(l_go), "bo_go_%d", id);
            snprintf(l_vec, sizeof(l_vec), "bo_v_%d", id);
            snprintf(l_all, sizeof(l_all), "bo_a_%d", id);
            jc_pop_tagged(a, 2, 3); /* b: tag=x2, val=x3 */
            jc_pop_tagged(a, 0, 1); /* a: tag=x0, val=x1 */
            if (c->need_vec && ins->op >= OP_LT && ins->op <= OP_NE) {
                /* The VM's comparison operators are numeric-scalar only. */
                ja_e(a, ja_cmp_i(0, 2));
                ja_bcond(a, JA_EQ, "jc_err_numeric");
                ja_e(a, ja_cmp_i(2, 2));
                ja_bcond(a, JA_EQ, "jc_err_numeric");
            }
            if (c->need_vec && ins->op >= OP_ADD && ins->op <= OP_DIV) {
                ja_e(a, ja_cmp_i(0, 2));
                ja_bcond(a, JA_EQ, l_vec);
                ja_e(a, ja_cmp_i(2, 2));
                ja_bcond(a, JA_EQ, l_vec);
            }
            ja_e(a, ja_orr_r(4, 0, 2));
            ja_cbnz(a, 4, l_flt);
            /* Integer fast path */
            if (ins->op == OP_ADD) ja_e(a, ja_add_r(1, 1, 3));
            else if (ins->op == OP_SUB) ja_e(a, ja_sub_r(1, 1, 3));
            else if (ins->op == OP_MUL) ja_e(a, ja_mul(1, 1, 3));
            else if (ins->op == OP_DIV) {
                ja_cbz(a, 3, "jc_err_divzero");
                ja_e(a, ja_sdiv(1, 1, 3));
            } else {
                int cond = JA_EQ;
                if (ins->op == OP_LT) cond = JA_LT;
                else if (ins->op == OP_GT) cond = JA_GT;
                else if (ins->op == OP_EQ) cond = JA_EQ;
                else if (ins->op == OP_LE) cond = JA_LE;
                else if (ins->op == OP_GE) cond = JA_GE;
                else cond = JA_NE;
                ja_e(a, ja_cmp_r(1, 3));
                ja_e(a, ja_cset(1, cond));
            }
            ja_e(a, ja_movz(0, 0, 0));
            ja_b(a, l_done);
            /* Float path */
            char l_aok[48], l_bok[48];
            snprintf(l_aok, sizeof(l_aok), "bo_ao_%d", id);
            snprintf(l_bok, sizeof(l_bok), "bo_bo_%d", id);
            ja_label(a, l_flt);
            ja_cbnz(a, 0, l_bflt);
            ja_e(a, ja_scvtf_dx(0, 1));
            ja_b(a, l_aok);
            ja_label(a, l_bflt);
            ja_e(a, ja_fmov_dx(0, 1));
            ja_label(a, l_aok);
            ja_cbnz(a, 2, l_go);
            ja_e(a, ja_scvtf_dx(1, 3));
            ja_b(a, l_bok);
            ja_label(a, l_go);
            ja_e(a, ja_fmov_dx(1, 3));
            ja_label(a, l_bok);
            if (ins->op == OP_ADD) { ja_e(a, ja_fadd_d(0, 0, 1)); ja_e(a, ja_fmov_xd(1, 0)); ja_e(a, ja_movz(0, 1, 0)); }
            else if (ins->op == OP_SUB) { ja_e(a, ja_fsub_d(0, 0, 1)); ja_e(a, ja_fmov_xd(1, 0)); ja_e(a, ja_movz(0, 1, 0)); }
            else if (ins->op == OP_MUL) { ja_e(a, ja_fmul_d(0, 0, 1)); ja_e(a, ja_fmov_xd(1, 0)); ja_e(a, ja_movz(0, 1, 0)); }
            else if (ins->op == OP_DIV) {
                ja_e(a, ja_fcmp0_d(1));
                ja_bcond(a, JA_EQ, "jc_err_divzero");
                ja_e(a, ja_fdiv_d(0, 0, 1));
                ja_e(a, ja_fmov_xd(1, 0));
                ja_e(a, ja_movz(0, 1, 0));
            } else {
                int cond = JA_EQ;
                if (ins->op == OP_LT) cond = JA_LT;
                else if (ins->op == OP_GT) cond = JA_GT;
                else if (ins->op == OP_EQ) cond = JA_EQ;
                else if (ins->op == OP_LE) cond = JA_LE;
                else if (ins->op == OP_GE) cond = JA_GE;
                else cond = JA_NE;
                ja_e(a, ja_fcmp_d(0, 1));
                ja_e(a, ja_cset(1, cond));
                ja_e(a, ja_movz(0, 0, 0));
            }
            ja_label(a, l_done);
            jc_push_tagged(a, 0, 1);
            if (c->need_vec && ins->op >= OP_ADD && ins->op <= OP_DIV) {
                ja_b(a, l_all);
                ja_label(a, l_vec);
                if (ins->op == OP_ADD) ja_e(a, ja_movz(4, 0, 0));
                else if (ins->op == OP_SUB) ja_e(a, ja_movz(4, 1, 0));
                else if (ins->op == OP_MUL) ja_e(a, ja_movz(4, 2, 0));
                else ja_e(a, ja_movz(4, 3, 0));
                ja_bl(a, "jc_vec_arith");
                jc_push_tagged(a, 0, 1);
                ja_label(a, l_all);
            }
            break;
        }

        case OP_JMP: {
            char tgt[48];
            snprintf(tgt, sizeof(tgt), "L_%" PRId64, ins->ival);
            ja_b(a, tgt);
            break;
        }

        case OP_JZ: {
            char tgt[48];
            snprintf(tgt, sizeof(tgt), "L_%" PRId64, ins->ival);
            char lf[48], ld[48], lv[48];
            int id = c->lbl_seq++;
            snprintf(lf, sizeof(lf), "jz_f_%d", id);
            snprintf(ld, sizeof(ld), "jz_d_%d", id);
            snprintf(lv, sizeof(lv), "jz_v_%d", id);
            jc_pop_tagged(a, 0, 1);
            if (c->need_vec) {
                ja_e(a, ja_cmp_i(0, 2));
                ja_bcond(a, JA_EQ, lv);
            }
            ja_cbnz(a, 0, lf);
            ja_cbz(a, 1, tgt);
            ja_b(a, ld);
            ja_label(a, lf);
            ja_e(a, ja_fmov_dx(0, 1));
            ja_e(a, ja_fcmp0_d(0));
            ja_bcond(a, JA_EQ, tgt);
            ja_b(a, ld);
            if (c->need_vec) {
                ja_label(a, lv);
                ja_e(a, ja_ldr_o(2, 28, 16));
                ja_e(a, ja_add_r(2, 2, 1));
                ja_e(a, ja_ldr_o(2, 2, 0));
                ja_cbz(a, 2, tgt);
            }
            ja_label(a, ld);
            break;
        }

        case OP_PRINT: {
            int id = c->lbl_seq++;
            char li[48], lf[48], ld[48];
            snprintf(li, sizeof(li), "pr_i_%d", id);
            snprintf(lf, sizeof(lf), "pr_f_%d", id);
            snprintf(ld, sizeof(ld), "pr_d_%d", id);
            jc_pop_tagged(a, 1, 0);
            if (c->need_vec) {
                ja_e(a, ja_cmp_i(1, 0));
                ja_bcond(a, JA_EQ, li);
                ja_e(a, ja_cmp_i(1, 1));
                ja_bcond(a, JA_EQ, lf);
                ja_e(a, ja_cmp_i(1, 2));
                ja_bcond(a, JA_NE, "jc_oob");
                ja_bl(a, "jc_vec_print");
                ja_b(a, ld);
            } else {
                ja_cbnz(a, 1, lf);
            }
            ja_label(a, li);
            ja_e(a, ja_movz(18, 0, 0));
            ja_bl(a, "jc_print_int");
            ja_b(a, ld);
            ja_label(a, lf);
            ja_e(a, ja_movz(18, 0, 0));
            ja_bl(a, "jc_print_flt");
            ja_label(a, ld);
            break;
        }

        case OP_PRINTS: {
            /* OP_PRINTS strings from parser already end with '\n'. */
            size_t slen = strlen(ins->s0);
            size_t soff = ja_ro_append(a, ins->s0, slen, 1);
            ja_e(a, ja_movz(0, 1, 0));
            jc_ro_addr(a, 1, soff);
            ja_load_u64(a, 2, (uint64_t)slen);
            ja_e(a, ja_movz(8, 64, 0));
            ja_e(a, JA_SVC);
            break;
        }

        case OP_PUTB: {
            jc_pop_as_i64(c, 0);
            ja_e(a, ja_cmp_i(0, 0)); ja_bcond(a, JA_LT, "jc_oob");
            ja_e(a, ja_cmp_i(0, 255)); ja_bcond(a, JA_GT, "jc_oob");
            ja_e(a, ja_sub_i(31, 31, 16));
            ja_e(a, ja_strb(0, 31));
            ja_e(a, ja_movz(0, 1, 0));
            ja_e(a, ja_add_i(1, 31, 0));
            ja_e(a, ja_movz(2, 1, 0));
            ja_e(a, ja_movz(8, 64, 0));
            ja_e(a, JA_SVC);
            ja_e(a, ja_add_i(31, 31, 16));
            break;
        }

        case OP_VEC:
            ja_load_u64(a, 0, (uint64_t)ins->n_arg);
            ja_bl(a, "jc_vec_from_stack");
            jc_push_tagged(a, 0, 1);
            break;

        case OP_CALL: {
            int nargs = (int)ins->n_arg;
            bool sha_alias = (ins->flags & JY_CALL_SHA256_ALIAS) && nargs == 0 &&
                strcmp(ins->s0, "sha256_block_native") == 0 && ins->s1 &&
                strcmp(ins->s1, "sha256_block") == 0;
            bool sha_marked = (ins->flags & 1) && nargs == 0 &&
                strcmp(ins->s0, "sha256_block") == 0;
            const FuncDef *sha_alias_fd = NULL;
            const FuncDef *sha_marked_fd = NULL;
            bool sha_alias_user = false;
            if (sha_alias) {
                for (size_t f = 0; f < c->pr->func_len; f++) {
                    if (strcmp(c->pr->funcs[f].name, ins->s0) == 0) sha_alias_user = true;
                    if (strcmp(c->pr->funcs[f].name, ins->s1) == 0) sha_alias_fd = &c->pr->funcs[f];
                }
            }
            if (sha_marked) {
                for (size_t f = 0; f < c->pr->func_len; f++) {
                    if (strcmp(c->pr->funcs[f].name, ins->s0) == 0) {
                        sha_marked_fd = &c->pr->funcs[f];
                        break;
                    }
                }
            }
            bool sha_alias_fallback = sha_alias && !sha_alias_user && sha_alias_fd;
            const FuncDef *sha_fd = sha_alias_fallback ? sha_alias_fd : sha_marked_fd;
            int si = jc_find_arr(c, "sh_state_buf");
            int bi = jc_find_arr(c, "sh_block");
            int mi = jc_find_arr(c, "sh_meta");
            bool sha_arrays_ok = si >= 0 && bi >= 0 && mi >= 0 &&
                c->arrs[si].kind == JC_PAK8 && c->arrs[bi].kind == JC_PAK8 &&
                c->arrs[mi].kind == JC_I64 && c->arrs[si].nbytes >= 32 &&
                c->arrs[bi].nbytes >= 64 && c->arrs[mi].len >= 3;
            bool sha_native_call = sha_fd && sha_fd->n_params == 0 && sha_arrays_ok;
            if (sha_native_call) {
                jc_arr_base(a, 0, c->arrs[si].off);
                jc_arr_base(a, 1, c->arrs[bi].off);
                jc_ro_addr(a, 2, c->sha_k_ro_off);
                jc_arr_base(a, 4, c->arrs[mi].off);
                ja_e(a, ja_ldr_o(3, 4, 16)); /* sh_meta[2] */
                /* Match the VM's count<=0 convention.  An invalid count
                   falls back to the ordinary function just as the VM does;
                   it must never drive the native helper out of sh_block. */
                int cid = c->lbl_seq++;
                char lc[48], lf[48], ld[48];
                snprintf(lc, sizeof(lc), "jc_sha_count_%d", cid);
                snprintf(lf, sizeof(lf), "jc_sha_fallback_%d", cid);
                snprintf(ld, sizeof(ld), "jc_sha_done_%d", cid);
                ja_e(a, ja_cmp_i(3, 1));
                ja_bcond(a, JA_GE, lc);
                ja_e(a, ja_movz(3, 1, 0));
                ja_label(a, lc);
                ja_load_u64(a, 5, (uint64_t)(c->arrs[bi].nbytes / 64));
                ja_e(a, ja_cmp_r(3, 5));
                ja_bcond(a, JA_HI, lf);
                ja_bl(a, "jc_sha_block");
                jc_push_i64_reg(a, 0);
                ja_b(a, ld);
                ja_label(a, lf);
                if (sha_fd && sha_fd->n_params == 0) {
                    char fn_lbl[128];
                    snprintf(fn_lbl, sizeof(fn_lbl), "FN_%s", sha_fd->name);
                    ja_bl(a, fn_lbl);
                    jc_push_tagged(a, 0, 1);
                } else {
                    /* The VM would report an undefined/wrong-arity call. */
                    ja_e(a, ja_movz(0, 2, 0));
                    ja_e(a, ja_movz(8, 94, 0));
                    ja_e(a, JA_SVC);
                }
                ja_label(a, ld);
                break;
            }
            const char *call_name = sha_alias_fallback ? ins->s1 : ins->s0;
            if (strcmp(call_name, "sum") == 0 && nargs == 1) {
                jc_pop_tagged(a, 0, 1);
                ja_e(a, ja_cmp_i(0, 2));
                ja_bcond(a, JA_NE, "jc_err_sum_call");
                ja_e(a, ja_movz(2, 0, 0));
                ja_e(a, ja_movz(3, 0, 0));
                ja_e(a, ja_movz(4, 0, 0));
                ja_bl(a, "jc_vec_reduce");
                jc_push_tagged(a, 0, 1);
                break;
            }
            if (strcmp(call_name, "dot") == 0 && nargs == 2) {
                jc_pop_tagged(a, 2, 3);
                jc_pop_tagged(a, 0, 1);
                ja_e(a, ja_cmp_i(0, 2));
                ja_bcond(a, JA_NE, "jc_err_dot_call");
                ja_e(a, ja_cmp_i(2, 2));
                ja_bcond(a, JA_NE, "jc_err_dot_call");
                ja_e(a, ja_movz(4, 1, 0));
                ja_bl(a, "jc_vec_reduce");
                jc_push_tagged(a, 0, 1);
                break;
            }
            if (strcmp(call_name, "len") == 0 && nargs == 1) {
                jc_pop_tagged(a, 0, 1);
                ja_e(a, ja_cmp_i(0, 2));
                ja_bcond(a, JA_NE, "jc_err_len_call");
                ja_e(a, ja_ldr_o(2, 28, 16));
                ja_e(a, ja_add_r(2, 2, 1));
                ja_e(a, ja_ldr_o(0, 2, 0));
                jc_push_i64_reg(a, 0);
                break;
            }
            if (strcmp(call_name, "int") == 0 && nargs == 1) {
                jc_pop_as_i64_with_error(c, 0, "jc_err_numeric");
                jc_push_i64_reg(a, 0);
                break;
            }
            if (strcmp(call_name, "float") == 0 && nargs == 1) {
                jc_pop_as_f64(c, 0);
                ja_e(a, ja_fmov_xd(0, 0));
                jc_push_f64_reg(a, 0);
                break;
            }
            const FuncDef *fd = NULL;
            for (size_t f = 0; f < c->pr->func_len; f++) {
                if (strcmp(c->pr->funcs[f].name, call_name) == 0) { fd = &c->pr->funcs[f]; break; }
            }
            if (!fd) { jc_fail(c, "unsupported AOT call '%s'", call_name); return; }
            if ((int)fd->n_params != nargs) { jc_fail(c, "function '%s' expects %zu arguments, got %d", call_name, fd->n_params, nargs); return; }
            char fn_lbl[128];
            snprintf(fn_lbl, sizeof(fn_lbl), "FN_%s", fd->name);
            ja_bl(a, fn_lbl);
            jc_push_tagged(a, 0, 1);
            break;
        }

        case OP_RET:
            if (c->in_fn) {
                jc_pop_tagged(a, 0, 1);
                char epi[128];
                snprintf(epi, sizeof(epi), "FNEPI_%s", c->pr->funcs[c->cur_fn_idx].name);
                ja_b(a, epi);
            } else {
                jc_pop_as_i64(c, 0);
                ja_e(a, ja_and_ff(0, 0));
                ja_e(a, ja_movz(8, 94, 0));
                ja_e(a, JA_SVC);
            }
            break;

        case OP_ALOAD: {
            int ai = jc_find_arr(c, ins->s0);
            if (ai < 0) {
                int known_value = jc_find_slot(c->globs, c->n_globs, ins->s0) >= 0;
                if (c->in_fn && jc_find_slot(c->locals, c->n_locals, ins->s0) >= 0) known_value = 1;
                if (known_value) {
                    /* A vector/scalar variable is not indexable.  Preserve the
                       VM's runtime type error instead of rejecting the build. */
                    jc_pop_as_i64(c, 0);
                    char msg[256];
                    snprintf(msg, sizeof(msg), "not an array: %s\n", ins->s0);
                    jc_emit_error_text(a, msg);
                    break;
                }
                jc_fail(c, "'%s' is not a declared array", ins->s0);
                return;
            }
            const JcArr *ar = &c->arrs[ai];
            jc_pop_as_i64(c, 0); /* idx */
            ja_load_u64(a, 12, (uint64_t)ar->len);
            ja_e(a, ja_cmp_r(0, 12));
            ja_bcond(a, JA_HS, "jc_oob");
            if (ar->kind == JC_I64) {
                jc_arr_base(a, 9, ar->off);
                ja_e(a, ja_ldr_x_s(1, 9, 0));
                jc_push_i64_reg(a, 1);
            } else if (ar->kind == JC_F32) {
                jc_arr_base(a, 9, ar->off);
                ja_e(a, ja_lsl_i(0, 0, 2));
                ja_e(a, ja_ldr_s_r(0, 9, 0));
                ja_e(a, ja_fcvt_ds(0, 0));
                ja_e(a, ja_fmov_xd(1, 0));
                jc_push_f64_reg(a, 1);
            } else if (ar->kind == JC_PAK8) {
                jc_arr_base(a, 9, ar->off);
                ja_e(a, ja_ldrb_r(1, 9, 0));
                jc_push_i64_reg(a, 1);
            } else if (ar->kind == JC_I8) {
                jc_arr_base(a, 9, ar->off);
                ja_e(a, ja_ldrsb_r(1, 9, 0));
                jc_push_i64_reg(a, 1);
            } else if (ar->kind == JC_HALF) {
                jc_arr_base(a, 9, ar->off);
                ja_e(a, ja_ldrh_s(1, 9, 0));
                jc_push_i64_reg(a, 1);
            } else if (ar->kind == JC_PAK) {
                jc_pack4_idx(a, 0, ar->off);
                ja_e(a, ja_ldrb_r(1, 14, 13));
                ja_e(a, ja_lsrv(1, 1, 15));
                ja_e(a, ja_and_15(1, 1));
                ja_e(a, ja_cmp_i(1, 15));
                ja_bcond(a, JA_EQ, "jc_oob");
                ja_e(a, ja_sub_i(1, 1, 7));
                jc_push_i64_reg(a, 1);
            }
            break;
        }

        case OP_ASTORE: {
            int ai = jc_find_arr(c, ins->s0);
            if (ai < 0) { jc_fail(c, "'%s' is not a declared array", ins->s0); return; }
            const JcArr *ar = &c->arrs[ai];
            if (ar->kind == JC_F32) {
                jc_pop_as_f64(c, 0);
                ja_e(a, ja_fcvt_sd(0, 0));
                jc_pop_as_i64(c, 2); /* idx */
                ja_load_u64(a, 12, (uint64_t)ar->len);
                ja_e(a, ja_cmp_r(2, 12));
                ja_bcond(a, JA_HS, "jc_oob");
                jc_arr_base(a, 9, ar->off);
                ja_e(a, ja_lsl_i(2, 2, 2));
                ja_e(a, ja_str_s_r(0, 9, 2));
            } else {
                jc_pop_as_i64(c, 1); /* val */
                jc_pop_as_i64(c, 0); /* idx */
                ja_load_u64(a, 12, (uint64_t)ar->len);
                ja_e(a, ja_cmp_r(0, 12));
                ja_bcond(a, JA_HS, "jc_oob");
                jc_arr_base(a, 9, ar->off);
                if (ar->kind == JC_I64) {
                    ja_e(a, ja_str_x_s(1, 9, 0));
                } else if (ar->kind == JC_PAK8 || ar->kind == JC_I8) {
                    ja_load_i64(a, 12, -128);
                    ja_e(a, ja_cmp_r(1, 12)); ja_bcond(a, JA_LT, "jc_oob");
                    ja_load_i64(a, 12, 127);
                    ja_e(a, ja_cmp_r(1, 12)); ja_bcond(a, JA_GT, "jc_oob");
                    ja_e(a, ja_strb_r(1, 9, 0));
                } else if (ar->kind == JC_HALF) {
                    ja_load_u64(a, 12, 65535ULL);
                    ja_e(a, ja_cmp_r(1, 12)); ja_bcond(a, JA_HI, "jc_oob");
                    ja_e(a, ja_strh_s(1, 9, 0));
                } else if (ar->kind == JC_PAK) {
                    ja_e(a, ja_add_i(10, 1, 7));
                    ja_e(a, ja_cmp_i(10, 15));
                    ja_bcond(a, JA_HS, "jc_oob");
                    jc_pack4_idx(a, 0, ar->off);
                    ja_e(a, ja_ldrb_r(12, 14, 13));
                    ja_e(a, ja_movz(9, 15, 0));
                    ja_e(a, ja_lslv(9, 9, 15));
                    ja_e(a, ja_bic_r(12, 12, 9));
                    ja_e(a, ja_lslv(10, 10, 15));
                    ja_e(a, ja_orr_r(12, 12, 10));
                    ja_e(a, ja_strb_r(12, 14, 13));
                }
            }
            break;
        }

        case OP_LOAD_BIN: {
            uint32_t dig[8];
            if (!jc_parse_hex_digest(ins->s1, dig)) {
                jc_fail(c, "load: hash must be 64 lowercase hex sha256 digits");
                return;
            }
            size_t total = 0;
            uint64_t off_acc = 0;
            for (size_t k = 0; k < ins->n_names; k++) {
                int ai = jc_find_arr(c, ins->names[k]);
                if (ai < 0 || c->arrs[ai].kind == JC_I8 || c->arrs[ai].kind == JC_F32) {
                    jc_fail(c, "load: invalid target '%s'", ins->names[k]);
                    return;
                }
                total += c->arrs[ai].nbytes;
            }
            /* Exact file-size check (rc=4 open fail, rc=5 size mismatch) before SHA-256 verification */
            {
                int lbid = c->lbl_seq++;
                char lb_ok[48], lb_e4[48], lb_e5[48];
                snprintf(lb_ok, sizeof(lb_ok), "lbsz_ok_%d", lbid);
                snprintf(lb_e4, sizeof(lb_e4), "lbsz_e4_%d", lbid);
                snprintf(lb_e5, sizeof(lb_e5), "lbsz_e5_%d", lbid);
                size_t sp_off = ja_ro_cstr(a, ins->s0);
                ja_load_i64(a, 0, -100LL);
                jc_ro_addr(a, 1, sp_off);
                ja_e(a, ja_movz(2, 0, 0));
                ja_e(a, ja_movz(3, 0, 0));
                ja_e(a, ja_movz(8, 56, 0));
                ja_e(a, JA_SVC);
                ja_e(a, ja_cmp_i(0, 0));
                ja_bcond(a, JA_MI, lb_e4);
                ja_e(a, ja_mov(11, 0)); /* fd */
                ja_e(a, ja_movz(1, 0, 0));
                ja_e(a, ja_movz(2, 2, 0)); /* SEEK_END */
                ja_e(a, ja_movz(8, 62, 0));
                ja_e(a, JA_SVC);
                ja_e(a, ja_mov(12, 0)); /* file size */
                ja_e(a, ja_mov(0, 11));
                ja_e(a, ja_movz(8, 57, 0));
                ja_e(a, JA_SVC);
                ja_load_u64(a, 13, total);
                ja_e(a, ja_cmp_r(12, 13));
                ja_bcond(a, JA_EQ, lb_ok);
                ja_label(a, lb_e5);
                ja_e(a, ja_movz(0, 5, 0));
                ja_e(a, ja_movz(8, 94, 0));
                ja_e(a, JA_SVC);
                ja_label(a, lb_e4);
                ja_e(a, ja_movz(0, 4, 0));
                ja_e(a, ja_movz(8, 94, 0));
                ja_e(a, JA_SVC);
                ja_label(a, lb_ok);
            }
            /* Read contiguous block into first target if single target, else verify sequentially via scratch */
            if (ins->n_names == 1) {
                int ai = jc_find_arr(c, ins->names[0]);
                size_t p_off = ja_ro_cstr(a, ins->s0);
                size_t d_off = ja_ro_append(a, dig, 32, 8);
                jc_ro_addr(a, 0, p_off);
                jc_ro_addr(a, 1, d_off);
                jc_arr_base(a, 2, c->arrs[ai].off);
                ja_load_u64(a, 3, c->arrs[ai].nbytes);
                ja_e(a, ja_movz(4, 0, 0));
                jc_ro_addr(a, 5, c->sha_k_ro_off);
                ja_bl(a, "jc_read_sha");
            } else {
                /* Multi-target load: read each slice cleanly at cumulative offset and verify file SHA via single temp slice */
                uint64_t tmp_off = c->arena_cursor;
                c->arena_cursor = jc_align16(c->arena_cursor + total);
                size_t p_off = ja_ro_cstr(a, ins->s0);
                size_t d_off = ja_ro_append(a, dig, 32, 8);
                jc_ro_addr(a, 0, p_off);
                jc_ro_addr(a, 1, d_off);
                jc_arr_base(a, 2, tmp_off);
                ja_load_u64(a, 3, total);
                ja_e(a, ja_movz(4, 0, 0));
                jc_ro_addr(a, 5, c->sha_k_ro_off);
                ja_bl(a, "jc_read_sha");
                for (size_t k = 0; k < ins->n_names; k++) {
                    int ai = jc_find_arr(c, ins->names[k]);
                    jc_arr_base(a, 10, tmp_off + off_acc);
                    jc_arr_base(a, 11, c->arrs[ai].off);
                    ja_load_u64(a, 12, c->arrs[ai].nbytes);
                    char cp[48], cd[48];
                    int id = c->lbl_seq++;
                    snprintf(cp, sizeof(cp), "ldcp_%d", id);
                    snprintf(cd, sizeof(cd), "ldcd_%d", id);
                    ja_label(a, cp);
                    ja_cbz(a, 12, cd);
                    ja_e(a, ja_sub_i(12, 12, 1));
                    ja_e(a, ja_ldrb_r(13, 10, 12));
                    ja_e(a, ja_strb_r(13, 11, 12));
                    ja_b(a, cp);
                    ja_label(a, cd);
                    off_acc += c->arrs[ai].nbytes;
                }
            }
            break;
        }

        case OP_MOD: case OP_SHL: case OP_SHR: case OP_BAND: case OP_BXOR: case OP_BOR: {
            int id = c->lbl_seq++;
            char l_vec[48], l_done[48], l_af[48], l_ar[48], l_bf[48], l_br[48];
            snprintf(l_vec, sizeof(l_vec), "bit_v_%d", id);
            snprintf(l_done, sizeof(l_done), "bit_d_%d", id);
            snprintf(l_af, sizeof(l_af), "bit_af_%d", id);
            snprintf(l_ar, sizeof(l_ar), "bit_ar_%d", id);
            snprintf(l_bf, sizeof(l_bf), "bit_bf_%d", id);
            snprintf(l_br, sizeof(l_br), "bit_br_%d", id);
            jc_pop_tagged(a, 2, 3); /* b: tag=x2, value=x3 */
            jc_pop_tagged(a, 0, 1); /* a: tag=x0, value=x1 */
            if (c->need_vec) {
                ja_e(a, ja_cmp_i(0, 2));
                ja_bcond(a, JA_EQ, l_vec);
                ja_e(a, ja_cmp_i(2, 2));
                ja_bcond(a, JA_EQ, l_vec);
            }
            /* The VM requires integer operands for these scalar operations. */
            ja_e(a, ja_orr_r(4, 0, 2));
            ja_cbnz(a, 4, "jc_err_integer");
            ja_cbnz(a, 0, l_af);
            ja_b(a, l_ar);
            ja_label(a, l_af);
            ja_e(a, ja_fmov_dx(15, 1));
            ja_e(a, ja_fcvtzs_xd(1, 15));
            ja_label(a, l_ar);
            ja_cbnz(a, 2, l_bf);
            ja_b(a, l_br);
            ja_label(a, l_bf);
            ja_e(a, ja_fmov_dx(15, 3));
            ja_e(a, ja_fcvtzs_xd(3, 15));
            ja_label(a, l_br);
            if (ins->op == OP_MOD) {
                ja_cbz(a, 3, "jc_err_divzero");
                ja_e(a, ja_sdiv(4, 1, 3));
                ja_e(a, ja_msub(1, 4, 3, 1));
            } else if (ins->op == OP_SHL) {
                ja_e(a, ja_and_63(3, 3));
                ja_e(a, ja_lslv(1, 1, 3));
            } else if (ins->op == OP_SHR) {
                ja_e(a, ja_and_63(3, 3));
                ja_e(a, ja_lsrv(1, 1, 3));
            } else if (ins->op == OP_BAND) {
                ja_e(a, ja_and_r(1, 1, 3));
            } else if (ins->op == OP_BXOR) {
                ja_e(a, ja_eor_r(1, 1, 3));
            } else {
                ja_e(a, ja_orr_r(1, 1, 3));
            }
            jc_push_i64_reg(a, 1);
            ja_b(a, l_done);
            if (c->need_vec) {
                ja_label(a, l_vec);
                ja_e(a, ja_movz(4, 4 + (int)(ins->op - OP_MOD), 0));
                ja_bl(a, "jc_vec_arith");
                jc_push_tagged(a, 0, 1);
            }
            ja_label(a, l_done);
            break;
        }

        case OP_POP: {
            jc_pop_tagged(a, 0, 1);
            break;
        }

        case OP_STR_EQ: {
            int ai = jc_find_arr(c, ins->s0);
            if (ai < 0 || c->arrs[ai].kind != JC_PAK8) { jc_fail(c, "str_eq: expected pack8 buffer"); return; }
            size_t slen = strlen(ins->s1);
            int id = c->lbl_seq++;
            char l_lp[48], l_no[48], l_done[48];
            snprintf(l_lp, sizeof(l_lp), "seq_l_%d", id);
            snprintf(l_no, sizeof(l_no), "seq_n_%d", id);
            snprintf(l_done, sizeof(l_done), "seq_d_%d", id);
            jc_pop_as_i64(c, 1); /* ln */
            jc_pop_as_i64(c, 0); /* off */
            ja_e(a, ja_cmp_i(0, 0)); ja_bcond(a, JA_LT, "jc_oob");
            ja_e(a, ja_cmp_i(1, 0)); ja_bcond(a, JA_LT, "jc_oob");
            ja_e(a, ja_add_r(2, 0, 1));
            ja_load_u64(a, 10, c->arrs[ai].nbytes);
            ja_e(a, ja_cmp_r(2, 10)); ja_bcond(a, JA_HI, "jc_oob");
            ja_load_u64(a, 3, (uint64_t)slen);
            ja_e(a, ja_cmp_r(1, 3));
            ja_bcond(a, JA_NE, l_no);
            if (slen > 0) {
                size_t ro_off = ja_ro_append(a, ins->s1, slen, 1);
                jc_arr_base(a, 4, c->arrs[ai].off);
                ja_e(a, ja_add_r(4, 4, 0));
                jc_ro_addr(a, 5, ro_off);
                ja_e(a, ja_movz(6, 0, 0));
                ja_label(a, l_lp);
                ja_e(a, ja_cmp_r(6, 3));
                ja_bcond(a, JA_GE, l_done);
                ja_e(a, ja_ldrb_r(7, 4, 6));
                ja_e(a, ja_ldrb_r(8, 5, 6));
                ja_e(a, ja_cmp_r(7, 8));
                ja_bcond(a, JA_NE, l_no);
                ja_e(a, ja_add_i(6, 6, 1));
                ja_b(a, l_lp);
            }
            ja_label(a, l_done);
            ja_e(a, ja_movz(0, 1, 0));
            jc_push_i64_reg(a, 0);
            char l_end[48];
            snprintf(l_end, sizeof(l_end), "seq_e_%d", id);
            ja_b(a, l_end);
            ja_label(a, l_no);
            ja_e(a, ja_movz(0, 0, 0));
            jc_push_i64_reg(a, 0);
            ja_label(a, l_end);
            break;
        }

        case OP_STR_PUT: {
            int ai = jc_find_arr(c, ins->s0);
            if (ai < 0 || c->arrs[ai].kind != JC_PAK8) { jc_fail(c, "str_put: expected pack8 buffer"); return; }
            size_t slen = strlen(ins->s1);
            int id = c->lbl_seq++;
            char l_lp[48], l_dn[48];
            snprintf(l_lp, sizeof(l_lp), "spt_l_%d", id);
            snprintf(l_dn, sizeof(l_dn), "spt_d_%d", id);
            jc_pop_as_i64(c, 0); /* off */
            ja_e(a, ja_cmp_i(0, 0)); ja_bcond(a, JA_LT, "jc_oob");
            ja_load_u64(a, 3, (uint64_t)slen);
            ja_e(a, ja_add_r(2, 0, 3));
            ja_load_u64(a, 10, c->arrs[ai].nbytes);
            ja_e(a, ja_cmp_r(2, 10)); ja_bcond(a, JA_HI, "jc_oob");
            if (slen > 0) {
                size_t ro_off = ja_ro_append(a, ins->s1, slen, 1);
                jc_arr_base(a, 4, c->arrs[ai].off);
                ja_e(a, ja_add_r(4, 4, 0));
                jc_ro_addr(a, 5, ro_off);
                ja_e(a, ja_movz(6, 0, 0));
                ja_label(a, l_lp);
                ja_e(a, ja_cmp_r(6, 3));
                ja_bcond(a, JA_GE, l_dn);
                ja_e(a, ja_ldrb_r(7, 5, 6));
                ja_e(a, ja_strb_r(7, 4, 6));
                ja_e(a, ja_add_i(6, 6, 1));
                ja_b(a, l_lp);
                ja_label(a, l_dn);
            }
            jc_push_i64_reg(a, 3);
            break;
        }

        case OP_TR_OP:
            jc_emit_tr_op(c, ins);
            break;

        case OP_TR_EXPR: {
            const char *op = ins->s0;
            if (strcmp(op, "clock_ns") == 0) {
                ja_e(a, ja_sub_i(31, 31, 32));
                ja_e(a, ja_movz(0, 1, 0));     /* CLOCK_MONOTONIC */
                ja_e(a, ja_add_i(1, 31, 0));
                ja_e(a, ja_movz(8, 113, 0));   /* SYS_clock_gettime */
                ja_e(a, JA_SVC);
                ja_e(a, ja_ldr_o(0, 31, 0));
                ja_e(a, ja_ldr_o(1, 31, 8));
                ja_load_u64(a, 2, 1000000000ULL);
                ja_e(a, ja_mul(0, 0, 2));
                ja_e(a, ja_add_r(0, 0, 1));
                ja_e(a, ja_add_i(31, 31, 32));
                jc_push_i64_reg(a, 0);
            } else if (strcmp(op, "argmax_f") == 0) {
                int ai = jc_find_arr(c, ins->names[0]);
                if (ai < 0 || c->arrs[ai].kind != JC_F32) { jc_fail(c, "argmax_f: expected f32 buffer"); return; }
                jc_pop_as_i64(c, 1);
                ja_e(a, ja_cmp_i(1, 0)); ja_bcond(a, JA_LE, "jc_oob");
                ja_load_u64(a, 10, (uint64_t)c->arrs[ai].len);
                ja_e(a, ja_cmp_r(1, 10)); ja_bcond(a, JA_GT, "jc_oob");
                jc_arr_base(a, 0, c->arrs[ai].off);
                ja_bl(a, "jc_argmax_f");
                jc_push_i64_reg(a, 0);
            } else if (strcmp(op, "u8_read") == 0 || strcmp(op, "u32_read") == 0 || strcmp(op, "u64_read") == 0) {
                int ai = jc_find_arr(c, ins->names[0]);
                if (ai < 0 || c->arrs[ai].kind != JC_PAK8) { jc_fail(c, "%s: expected pack8 buffer", op); return; }
                uint64_t width = strcmp(op, "u8_read") == 0 ? 1ULL : (strcmp(op, "u32_read") == 0 ? 4ULL : 8ULL);
                jc_pop_as_i64(c, 0);
                ja_e(a, ja_cmp_i(0, 0)); ja_bcond(a, JA_LT, "jc_oob");
                ja_load_u64(a, 10, c->arrs[ai].nbytes - width);
                ja_e(a, ja_cmp_r(0, 10)); ja_bcond(a, JA_HI, "jc_oob");
                jc_arr_base(a, 2, c->arrs[ai].off);
                if (width == 1) ja_e(a, ja_ldrb_r(1, 2, 0));
                else if (width == 4) ja_e(a, ja_ldr_w_r(1, 2, 0));
                else ja_e(a, ja_ldr_x_r(1, 2, 0));
                jc_push_i64_reg(a, 1);
            } else if (strcmp(op, "argc") == 0) {
                ja_e(a, ja_ldr_o(0, 28, 0)); /* initial sp */
                ja_e(a, ja_ldr_o(1, 0, 0));  /* argc */
                jc_push_i64_reg(a, 1);
            } else if (strcmp(op, "argv") == 0) {
                int ai = jc_find_arr(c, ins->names[0]);
                if (ai < 0 || c->arrs[ai].kind != JC_PAK8) { jc_fail(c, "argv: expected pack8 buffer"); return; }
                int id = c->lbl_seq++;
                char l_bad[48], l_lp[48], l_dn[48];
                snprintf(l_bad, sizeof(l_bad), "av_b_%d", id);
                snprintf(l_lp, sizeof(l_lp), "av_l_%d", id);
                snprintf(l_dn, sizeof(l_dn), "av_d_%d", id);
                jc_pop_as_i64(c, 1);         /* idx */
                ja_e(a, ja_ldr_o(0, 28, 0)); /* initial sp */
                ja_e(a, ja_ldr_o(2, 0, 0));  /* argc */
                ja_e(a, ja_cmp_i(1, 0)); ja_bcond(a, JA_LT, l_bad);
                ja_e(a, ja_cmp_r(1, 2)); ja_bcond(a, JA_GE, l_bad);
                ja_e(a, ja_add_i(0, 0, 8));
                ja_e(a, ja_lsl_i(3, 1, 3));
                ja_e(a, ja_ldr_x_r(4, 0, 3)); /* argv[idx] cstr ptr */
                jc_arr_base(a, 5, c->arrs[ai].off);
                ja_load_u64(a, 6, c->arrs[ai].nbytes);
                ja_e(a, ja_movz(7, 0, 0));
                ja_label(a, l_lp);
                ja_e(a, ja_ldrb_r(8, 4, 7));
                ja_cbz(a, 8, l_dn);
                ja_e(a, ja_cmp_r(7, 6)); ja_bcond(a, JA_GE, "jc_oob");
                ja_e(a, ja_strb_r(8, 5, 7));
                ja_e(a, ja_add_i(7, 7, 1));
                ja_b(a, l_lp);
                ja_label(a, l_bad);
                ja_load_i64(a, 7, -1LL);
                ja_label(a, l_dn);
                jc_push_i64_reg(a, 7);
            } else if (strcmp(op, "read_file") == 0) {
                int ip = jc_find_arr(c, ins->names[0]);
                int ib = jc_find_arr(c, ins->names[1]);
                if (ip < 0 || ib < 0 || c->arrs[ip].kind != JC_PAK8 || c->arrs[ib].kind != JC_PAK8) {
                    jc_fail(c, "read_file: expected pack8 buffers"); return;
                }
                int id = c->lbl_seq++;
                char l_cp[48], l_cpd[48], l_rl[48], l_rd[48], l_err[48], l_ex[48];
                snprintf(l_cp, sizeof(l_cp), "rf_cp_%d", id);
                snprintf(l_cpd, sizeof(l_cpd), "rf_cd_%d", id);
                snprintf(l_rl, sizeof(l_rl), "rf_rl_%d", id);
                snprintf(l_rd, sizeof(l_rd), "rf_rd_%d", id);
                snprintf(l_err, sizeof(l_err), "rf_er_%d", id);
                snprintf(l_ex, sizeof(l_ex), "rf_ex_%d", id);
                jc_pop_as_i64(c, 13); /* max_n */
                jc_pop_as_i64(c, 12); /* plen */
                ja_e(a, ja_cmp_i(12, 0)); ja_bcond(a, JA_LT, "jc_oob");
                ja_load_u64(a, 10, 4095ULL); ja_e(a, ja_cmp_r(12, 10)); ja_bcond(a, JA_HI, "jc_oob");
                ja_load_u64(a, 10, c->arrs[ip].nbytes); ja_e(a, ja_cmp_r(12, 10)); ja_bcond(a, JA_HI, "jc_oob");
                ja_e(a, ja_cmp_i(13, 0)); ja_bcond(a, JA_LT, "jc_oob");
                ja_load_u64(a, 10, c->arrs[ib].nbytes); ja_e(a, ja_cmp_r(13, 10)); ja_bcond(a, JA_HI, "jc_oob");
                /* sub sp, sp, #4096 (shifted imm12=1) */
                ja_e(a, ja_sub_i_lsl12(31, 31, 1));
                jc_arr_base(a, 9, c->arrs[ip].off);
                ja_e(a, ja_add_i(1, 31, 0));
                ja_e(a, ja_movz(14, 0, 0));
                ja_label(a, l_cp);
                ja_e(a, ja_cmp_r(14, 12)); ja_bcond(a, JA_GE, l_cpd);
                ja_e(a, ja_ldrb_r(15, 9, 14));
                ja_e(a, ja_strb_r(15, 1, 14));
                ja_e(a, ja_add_i(14, 14, 1));
                ja_b(a, l_cp);
                ja_label(a, l_cpd);
                ja_e(a, ja_strb_r(31, 1, 12));
                /* openat(-100, sp, O_RDONLY=0, 0) */
                ja_load_i64(a, 0, -100LL);
                ja_e(a, ja_add_i(1, 31, 0));
                ja_e(a, ja_movz(2, 0, 0));
                ja_e(a, ja_movz(3, 0, 0));
                ja_e(a, ja_movz(8, 56, 0));
                ja_e(a, JA_SVC);
                ja_e(a, ja_add_i_lsl12(31, 31, 1));
                ja_e(a, ja_cmp_i(0, 0)); ja_bcond(a, JA_MI, l_err);
                ja_e(a, ja_mov(11, 0)); /* fd */
                jc_arr_base(a, 9, c->arrs[ib].off);
                ja_e(a, ja_movz(14, 0, 0)); /* total */
                ja_label(a, l_rl);
                ja_e(a, ja_cmp_r(14, 13)); ja_bcond(a, JA_GE, l_rd);
                ja_e(a, ja_mov(0, 11));
                ja_e(a, ja_add_r(1, 9, 14));
                ja_e(a, ja_sub_r(2, 13, 14));
                ja_e(a, ja_movz(8, 63, 0)); /* SYS_read */
                ja_e(a, JA_SVC);
                ja_e(a, ja_cmp_i(0, 0)); ja_bcond(a, JA_LE, l_rd);
                ja_e(a, ja_add_r(14, 14, 0));
                ja_b(a, l_rl);
                ja_label(a, l_rd);
                ja_e(a, ja_mov(0, 11));
                ja_e(a, ja_movz(8, 57, 0)); /* SYS_close */
                ja_e(a, JA_SVC);
                ja_e(a, ja_mov(0, 14));
                ja_b(a, l_ex);
                ja_label(a, l_err);
                ja_load_i64(a, 0, -1LL);
                ja_label(a, l_ex);
                jc_push_i64_reg(a, 0);
            } else if (strcmp(op, "write_file") == 0) {
                int ip = jc_find_arr(c, ins->names[0]);
                int ib = jc_find_arr(c, ins->names[1]);
                if (ip < 0 || ib < 0 || c->arrs[ip].kind != JC_PAK8 || c->arrs[ib].kind != JC_PAK8) {
                    jc_fail(c, "write_file: expected pack8 buffers"); return;
                }
                int id = c->lbl_seq++;
                char l_cp[48], l_cpd[48], l_wl[48], l_wd[48], l_we[48], l_err[48], l_ex[48];
                snprintf(l_cp, sizeof(l_cp), "wf_cp_%d", id);
                snprintf(l_cpd, sizeof(l_cpd), "wf_cd_%d", id);
                snprintf(l_wl, sizeof(l_wl), "wf_wl_%d", id);
                snprintf(l_wd, sizeof(l_wd), "wf_wd_%d", id);
                snprintf(l_we, sizeof(l_we), "wf_we_%d", id);
                snprintf(l_err, sizeof(l_err), "wf_er_%d", id);
                snprintf(l_ex, sizeof(l_ex), "wf_ex_%d", id);
                jc_pop_as_i64(c, 13); /* n */
                jc_pop_as_i64(c, 12); /* plen */
                ja_e(a, ja_cmp_i(12, 0)); ja_bcond(a, JA_LT, "jc_oob");
                ja_load_u64(a, 10, 4095ULL); ja_e(a, ja_cmp_r(12, 10)); ja_bcond(a, JA_HI, "jc_oob");
                ja_load_u64(a, 10, c->arrs[ip].nbytes); ja_e(a, ja_cmp_r(12, 10)); ja_bcond(a, JA_HI, "jc_oob");
                ja_e(a, ja_cmp_i(13, 0)); ja_bcond(a, JA_LT, "jc_oob");
                ja_load_u64(a, 10, c->arrs[ib].nbytes); ja_e(a, ja_cmp_r(13, 10)); ja_bcond(a, JA_HI, "jc_oob");
                ja_e(a, ja_sub_i_lsl12(31, 31, 1));
                jc_arr_base(a, 9, c->arrs[ip].off);
                ja_e(a, ja_add_i(1, 31, 0));
                ja_e(a, ja_movz(14, 0, 0));
                ja_label(a, l_cp);
                ja_e(a, ja_cmp_r(14, 12)); ja_bcond(a, JA_GE, l_cpd);
                ja_e(a, ja_ldrb_r(15, 9, 14));
                ja_e(a, ja_strb_r(15, 1, 14));
                ja_e(a, ja_add_i(14, 14, 1));
                ja_b(a, l_cp);
                ja_label(a, l_cpd);
                ja_e(a, ja_strb_r(31, 1, 12));
                /* openat(-100, sp, 577=O_WRONLY|O_CREAT|O_TRUNC, 0644=420) */
                ja_load_i64(a, 0, -100LL);
                ja_e(a, ja_add_i(1, 31, 0));
                ja_e(a, ja_movz(2, 577, 0));
                ja_e(a, ja_movz(3, 420, 0));
                ja_e(a, ja_movz(8, 56, 0));
                ja_e(a, JA_SVC);
                ja_e(a, ja_add_i_lsl12(31, 31, 1));
                ja_e(a, ja_cmp_i(0, 0)); ja_bcond(a, JA_MI, l_err);
                ja_e(a, ja_mov(11, 0));
                jc_arr_base(a, 9, c->arrs[ib].off);
                ja_e(a, ja_movz(14, 0, 0));
                ja_label(a, l_wl);
                ja_e(a, ja_cmp_r(14, 13)); ja_bcond(a, JA_GE, l_wd);
                ja_e(a, ja_mov(0, 11));
                ja_e(a, ja_add_r(1, 9, 14));
                ja_e(a, ja_sub_r(2, 13, 14));
                ja_e(a, ja_movz(8, 64, 0)); /* SYS_write */
                ja_e(a, JA_SVC);
                ja_e(a, ja_cmp_i(0, 0)); ja_bcond(a, JA_LE, l_we);
                ja_e(a, ja_add_r(14, 14, 0));
                ja_b(a, l_wl);
                ja_label(a, l_we);
                ja_e(a, ja_mov(0, 11));
                ja_e(a, ja_movz(8, 57, 0));
                ja_e(a, JA_SVC);
                ja_label(a, l_err);
                ja_load_i64(a, 0, -1LL);
                ja_b(a, l_ex);
                ja_label(a, l_wd);
                ja_e(a, ja_mov(0, 11));
                ja_e(a, ja_movz(8, 57, 0));
                ja_e(a, JA_SVC);
                ja_e(a, ja_mov(0, 14));
                ja_label(a, l_ex);
                jc_push_i64_reg(a, 0);
            } else if ((strcmp(op, "execve") == 0) || (strcmp(op, "spawn") == 0)) {
                int spawn_mode = (strcmp(op, "spawn") == 0);
                int ip = jc_find_arr(c, ins->names[0]);
                int ib = jc_find_arr(c, ins->names[1]);
                if (ip < 0 || ib < 0 || c->arrs[ip].kind != JC_PAK8 || c->arrs[ib].kind != JC_PAK8) {
                    jc_fail(c, "execve: expected pack8 buffers"); return;
                }
                int id = c->lbl_seq++;
                char l_cp[48], l_cpd[48], l_ac[48], l_acd[48], l_aout[48];
                char l_ascan[48], l_afound[48], l_adone[48];
                char l_sp_child[48], l_sp_fork_err[48], l_sp_wait_err[48];
                char l_sp_signal[48], l_sp_have[48], l_sp_done[48];
                snprintf(l_cp, sizeof(l_cp), "ex_cp_%d", id);
                snprintf(l_cpd, sizeof(l_cpd), "ex_cd_%d", id);
                snprintf(l_ac, sizeof(l_ac), "ex_ac_%d", id);
                snprintf(l_acd, sizeof(l_acd), "ex_ad_%d", id);
                snprintf(l_aout, sizeof(l_aout), "ex_ao_%d", id);
                snprintf(l_ascan, sizeof(l_ascan), "ex_as_%d", id);
                snprintf(l_afound, sizeof(l_afound), "ex_af_%d", id);
                snprintf(l_adone, sizeof(l_adone), "ex_adone_%d", id);
                snprintf(l_sp_child, sizeof(l_sp_child), "sp_child_%d", id);
                snprintf(l_sp_fork_err, sizeof(l_sp_fork_err), "sp_fork_err_%d", id);
                snprintf(l_sp_wait_err, sizeof(l_sp_wait_err), "sp_wait_err_%d", id);
                snprintf(l_sp_signal, sizeof(l_sp_signal), "sp_signal_%d", id);
                snprintf(l_sp_have, sizeof(l_sp_have), "sp_have_%d", id);
                snprintf(l_sp_done, sizeof(l_sp_done), "sp_done_%d", id);
                jc_pop_as_i64(c, 13); /* argv_len */
                jc_pop_as_i64(c, 12); /* path_len */
                ja_e(a, ja_cmp_i(13, 0)); ja_bcond(a, JA_LE, "jc_oob");
                ja_load_u64(a, 10, 4095ULL); ja_e(a, ja_cmp_r(13, 10)); ja_bcond(a, JA_HI, "jc_oob");
                ja_load_u64(a, 10, c->arrs[ib].nbytes); ja_e(a, ja_cmp_r(13, 10)); ja_bcond(a, JA_HI, "jc_oob");
                ja_e(a, ja_cmp_i(12, 0)); ja_bcond(a, JA_LT, "jc_oob");
                ja_load_u64(a, 10, 4095ULL); ja_e(a, ja_cmp_r(12, 10)); ja_bcond(a, JA_HI, "jc_oob");
                ja_load_u64(a, 10, c->arrs[ip].nbytes); ja_e(a, ja_cmp_r(12, 10)); ja_bcond(a, JA_HI, "jc_oob");
                /* Copy the path to a temporary page below the original SP. */
                ja_e(a, ja_sub_i_lsl12(31, 31, 1));
                jc_arr_base(a, 9, c->arrs[ip].off);
                ja_e(a, ja_add_i(1, 31, 0));
                ja_e(a, ja_movz(14, 0, 0));
                ja_label(a, l_cp);
                ja_e(a, ja_cmp_r(14, 12)); ja_bcond(a, JA_GE, l_cpd);
                ja_e(a, ja_ldrb_r(15, 9, 14));
                ja_e(a, ja_strb_r(15, 1, 14));
                ja_e(a, ja_add_i(14, 14, 1));
                ja_b(a, l_cp);
                ja_label(a, l_cpd);
                ja_e(a, ja_strb_r(31, 1, 12));
                /* Reserve argv bytes (one page) and an 8-page pointer vector.
                 * 4095 empty arguments plus NULL need 4096 pointers (32 KiB). */
                ja_e(a, ja_sub_i_lsl12(31, 31, 9));
                jc_arr_base(a, 9, c->arrs[ib].off);
                ja_e(a, ja_add_i(15, 31, 0));
                ja_e(a, ja_movz(10, 0, 0));
                ja_label(a, l_ac);
                ja_e(a, ja_cmp_r(10, 13)); ja_bcond(a, JA_GE, l_acd);
                ja_e(a, ja_ldrb_r(14, 9, 10));
                ja_e(a, ja_strb_r(14, 15, 10));
                ja_e(a, ja_add_i(10, 10, 1));
                ja_b(a, l_ac);
                ja_label(a, l_acd);
                ja_e(a, ja_add_i_lsl12(14, 31, 1));
                /* x10 is already argv_len; x11 is the current byte offset. */
                ja_e(a, ja_movz(11, 0, 0));
                ja_label(a, l_aout);
                ja_e(a, ja_cmp_r(11, 10)); ja_bcond(a, JA_GE, l_adone);
                ja_e(a, ja_mov(12, 11));
                ja_label(a, l_ascan);
                ja_e(a, ja_cmp_r(12, 10)); ja_bcond(a, JA_GE, "jc_oob");
                ja_e(a, ja_ldrb_r(6, 15, 12));
                ja_cbz(a, 6, l_afound);
                ja_e(a, ja_add_i(12, 12, 1));
                ja_b(a, l_ascan);
                ja_label(a, l_afound);
                ja_e(a, ja_add_r(16, 15, 11));
                ja_e(a, ja_str_o(16, 14, 0));
                ja_e(a, ja_add_i(14, 14, 8));
                ja_e(a, ja_add_i(11, 12, 1));
                ja_b(a, l_aout);
                ja_label(a, l_adone);
                ja_e(a, ja_movz(6, 0, 0));
                ja_e(a, ja_str_o(6, 14, 0));
                /* Path: final SP+36864; argv[]: final SP+4096. */
                ja_e(a, ja_add_i_lsl12(0, 31, 9));
                ja_e(a, ja_add_i_lsl12(1, 31, 1));
                if (spawn_mode) {
                    /* Linux AArch64 has no separate fork syscall: clone with
                     * SIGCHLD and a null stack is the process-fork operation. */
                    ja_e(a, ja_movz(0, 17, 0));
                    ja_e(a, ja_movz(1, 0, 0));
                    ja_e(a, ja_movz(2, 0, 0));
                    ja_e(a, ja_movz(3, 0, 0));
                    ja_e(a, ja_movz(4, 0, 0));
                    ja_e(a, ja_movz(8, 220, 0)); /* SYS_clone */
                    ja_e(a, JA_SVC);
                    ja_cbz(a, 0, l_sp_child);
                    ja_e(a, ja_cmp_i(0, 0));
                    ja_bcond(a, JA_LT, l_sp_fork_err);
                    /* Parent: wait4(pid, &status, 0, NULL). */
                    ja_e(a, ja_sub_i(31, 31, 16));
                    ja_e(a, ja_add_i(1, 31, 0));
                    ja_e(a, ja_movz(2, 0, 0));
                    ja_e(a, ja_movz(3, 0, 0));
                    ja_e(a, ja_movz(8, 260, 0)); /* SYS_wait4 */
                    ja_e(a, JA_SVC);
                    ja_e(a, ja_cmp_i(0, 0));
                    ja_bcond(a, JA_LT, l_sp_wait_err);
                    ja_e(a, ja_ldr_w_o(1, 31, 0));
                    ja_load_i64(a, 3, 127);
                    ja_e(a, ja_and_r(2, 1, 3));
                    ja_cbnz(a, 2, l_sp_signal);
                    ja_e(a, ja_lsr_i(0, 1, 8));
                    ja_e(a, ja_and_ff(0, 0));
                    ja_b(a, l_sp_have);
                    ja_label(a, l_sp_signal);
                    ja_e(a, ja_add_i(0, 2, 128));
                    ja_label(a, l_sp_wait_err);
                    ja_label(a, l_sp_have);
                    ja_e(a, ja_add_i(31, 31, 16));
                    ja_e(a, ja_add_i_lsl12(31, 31, 10));
                    jc_push_i64_reg(a, 0);
                    ja_b(a, l_sp_done);
                    ja_label(a, l_sp_child);
                }
                /* envp = sp_init + (argc + 2) * 8 (argv NULL then envp). */
                ja_e(a, ja_ldr_o(4, 28, 0));
                ja_e(a, ja_ldr_o(5, 4, 0));
                ja_e(a, ja_add_i(5, 5, 2));
                ja_e(a, ja_lsl_i(5, 5, 3));
                ja_e(a, ja_add_r(2, 4, 5));
                ja_e(a, ja_movz(8, 221, 0)); /* SYS_execve */
                ja_e(a, JA_SVC);
                if (spawn_mode) {
                    /* execve returns only in the child on failure. */
                    ja_e(a, ja_movz(0, 127, 0));
                    ja_e(a, ja_movz(8, 93, 0)); /* SYS_exit */
                    ja_e(a, JA_SVC);
                    ja_label(a, l_sp_fork_err);
                    ja_e(a, ja_add_i_lsl12(31, 31, 10));
                    jc_push_i64_reg(a, 0);
                    ja_label(a, l_sp_done);
                } else {
                    ja_e(a, ja_add_i_lsl12(31, 31, 10));
                    jc_push_i64_reg(a, 0);
                }
            } else if (strcmp(op, "buf_eq") == 0) {
                int ia = jc_find_arr(c, ins->names[0]);
                int ib = jc_find_arr(c, ins->names[1]);
                if (ia < 0 || ib < 0 || c->arrs[ia].kind != JC_PAK8 || c->arrs[ib].kind != JC_PAK8) {
                    jc_fail(c, "buf_eq: expected pack8 buffers"); return;
                }
                int id = c->lbl_seq++;
                char l_lp[48], l_no[48], l_ok[48], l_ex[48];
                snprintf(l_lp, sizeof(l_lp), "beq_l_%d", id);
                snprintf(l_no, sizeof(l_no), "beq_n_%d", id);
                snprintf(l_ok, sizeof(l_ok), "beq_y_%d", id);
                snprintf(l_ex, sizeof(l_ex), "beq_e_%d", id);
                jc_pop_as_i64(c, 3); /* n */
                jc_pop_as_i64(c, 2); /* boff */
                jc_pop_as_i64(c, 1); /* aoff */
                ja_e(a, ja_cmp_i(1, 0)); ja_bcond(a, JA_LT, "jc_oob");
                ja_e(a, ja_cmp_i(2, 0)); ja_bcond(a, JA_LT, "jc_oob");
                ja_e(a, ja_cmp_i(3, 0)); ja_bcond(a, JA_LT, "jc_oob");
                ja_e(a, ja_add_r(4, 1, 3)); ja_load_u64(a, 10, c->arrs[ia].nbytes); ja_e(a, ja_cmp_r(4, 10)); ja_bcond(a, JA_HI, "jc_oob");
                ja_e(a, ja_add_r(4, 2, 3)); ja_load_u64(a, 10, c->arrs[ib].nbytes); ja_e(a, ja_cmp_r(4, 10)); ja_bcond(a, JA_HI, "jc_oob");
                jc_arr_base(a, 4, c->arrs[ia].off); ja_e(a, ja_add_r(4, 4, 1));
                jc_arr_base(a, 5, c->arrs[ib].off); ja_e(a, ja_add_r(5, 5, 2));
                ja_e(a, ja_movz(6, 0, 0));
                ja_label(a, l_lp);
                ja_e(a, ja_cmp_r(6, 3)); ja_bcond(a, JA_GE, l_ok);
                ja_e(a, ja_ldrb_r(7, 4, 6));
                ja_e(a, ja_ldrb_r(8, 5, 6));
                ja_e(a, ja_cmp_r(7, 8)); ja_bcond(a, JA_NE, l_no);
                ja_e(a, ja_add_i(6, 6, 1));
                ja_b(a, l_lp);
                ja_label(a, l_ok);
                ja_e(a, ja_movz(0, 1, 0));
                ja_b(a, l_ex);
                ja_label(a, l_no);
                ja_e(a, ja_movz(0, 0, 0));
                ja_label(a, l_ex);
                jc_push_i64_reg(a, 0);
            } else if (strcmp(op, "f64_bits") == 0) {
                jc_pop_as_f64(c, 0);
                ja_e(a, ja_fmov_xd(0, 0));
                jc_push_i64_reg(a, 0);
            } else if (strcmp(op, "bits_f64") == 0) {
                jc_pop_as_i64(c, 0);
                ja_e(a, ja_fmov_dx(0, 0));
                ja_e(a, ja_fmov_xd(0, 0));
                jc_push_f64_reg(a, 0);
            } else if (strcmp(op, "file_mmap_open") == 0) {
                int ip = jc_find_arr(c, ins->names[0]);
                int im = jc_find_arr(c, ins->names[1]);
                if (ip < 0 || c->arrs[ip].kind != JC_PAK8 || im < 0 || c->arrs[im].kind != JC_I64 || c->arrs[im].len < 3) {
                    jc_fail(c, "file_mmap_open: expected (pack8 path, array meta[>=3], plen)"); return;
                }
                int id = c->lbl_seq++;
                char l_cp[48], l_cd[48], l_ef[48], l_es[48], l_em[48], l_dn[48];
                snprintf(l_cp, sizeof(l_cp), "fmo_cp_%d", id);
                snprintf(l_cd, sizeof(l_cd), "fmo_cd_%d", id);
                snprintf(l_ef, sizeof(l_ef), "fmo_ef_%d", id);
                snprintf(l_es, sizeof(l_es), "fmo_es_%d", id);
                snprintf(l_em, sizeof(l_em), "fmo_em_%d", id);
                snprintf(l_dn, sizeof(l_dn), "fmo_dn_%d", id);
                jc_pop_as_i64(c, 12); /* plen */
                ja_e(a, ja_sub_i(31, 31, 32));
                ja_e(a, ja_stp_x(19, 20, 31, 0));
                ja_e(a, ja_str_o(21, 31, 16));
                jc_arr_base(a, 19, c->arrs[im].off);
                ja_load_i64(a, 10, -1LL);
                ja_e(a, ja_str_o(10, 19, 0));
                ja_e(a, ja_str_o(31, 19, 8));
                ja_e(a, ja_str_o(31, 19, 16));
                ja_e(a, ja_cmp_i(12, 0)); ja_bcond(a, JA_LE, l_ef);
                ja_load_u64(a, 10, 4095);
                ja_e(a, ja_cmp_r(12, 10)); ja_bcond(a, JA_GT, l_ef);
                ja_load_u64(a, 10, c->arrs[ip].nbytes);
                ja_e(a, ja_cmp_r(12, 10)); ja_bcond(a, JA_GT, l_ef);
                ja_e(a, ja_sub_i_lsl12(31, 31, 1));
                jc_arr_base(a, 9, c->arrs[ip].off);
                ja_e(a, ja_add_i(1, 31, 0));
                ja_e(a, ja_movz(14, 0, 0));
                ja_label(a, l_cp);
                ja_e(a, ja_cmp_r(14, 12)); ja_bcond(a, JA_GE, l_cd);
                ja_e(a, ja_ldrb_r(15, 9, 14));
                ja_e(a, ja_strb_r(15, 1, 14));
                ja_e(a, ja_add_i(14, 14, 1));
                ja_b(a, l_cp);
                ja_label(a, l_cd);
                ja_e(a, ja_strb_r(31, 1, 12));
                ja_load_i64(a, 0, -100LL);
                ja_e(a, ja_add_i(1, 31, 0));
                ja_e(a, ja_movz(2, 0, 0));
                ja_e(a, ja_movz(3, 0, 0));
                ja_e(a, ja_movz(8, 56, 0)); /* SYS_openat */
                ja_e(a, JA_SVC);
                ja_e(a, ja_add_i_lsl12(31, 31, 1));
                ja_e(a, ja_cmp_i(0, 0)); ja_bcond(a, JA_LT, l_ef);
                ja_e(a, ja_mov(20, 0)); /* fd */
                ja_e(a, ja_mov(0, 20));
                ja_e(a, ja_movz(1, 0, 0));
                ja_e(a, ja_movz(2, 2, 0)); /* SEEK_END */
                ja_e(a, ja_movz(8, 62, 0)); /* SYS_lseek */
                ja_e(a, JA_SVC);
                ja_e(a, ja_cmp_i(0, 0)); ja_bcond(a, JA_LE, l_es);
                ja_e(a, ja_mov(21, 0)); /* size */
                ja_e(a, ja_movz(0, 0, 0));
                ja_e(a, ja_mov(1, 21));
                ja_e(a, ja_movz(2, 1, 0)); /* PROT_READ */
                ja_e(a, ja_movz(3, 2, 0)); /* MAP_PRIVATE */
                ja_e(a, ja_mov(4, 20));
                ja_e(a, ja_movz(5, 0, 0));
                ja_e(a, ja_movz(8, 222, 0)); /* SYS_mmap */
                ja_e(a, JA_SVC);
                ja_e(a, ja_cmp_i(0, 0)); ja_bcond(a, JA_LT, l_em);
                ja_e(a, ja_str_o(20, 19, 0));
                ja_e(a, ja_str_o(21, 19, 8));
                ja_e(a, ja_str_o(0, 19, 16));
                ja_e(a, ja_movz(0, 0, 0));
                ja_b(a, l_dn);
                ja_label(a, l_em);
                ja_e(a, ja_mov(0, 20));
                ja_e(a, ja_movz(8, 57, 0));
                ja_e(a, JA_SVC);
                ja_load_i64(a, 0, -4LL);
                ja_b(a, l_dn);
                ja_label(a, l_es);
                ja_e(a, ja_mov(0, 20));
                ja_e(a, ja_movz(8, 57, 0));
                ja_e(a, JA_SVC);
                ja_load_i64(a, 0, -3LL);
                ja_b(a, l_dn);
                ja_label(a, l_ef);
                ja_load_i64(a, 0, -2LL);
                ja_label(a, l_dn);
                ja_e(a, ja_ldr_o(21, 31, 16));
                ja_e(a, ja_ldp_x(19, 20, 31, 0));
                ja_e(a, ja_add_i(31, 31, 32));
                jc_push_i64_reg(a, 0);
            } else if (strcmp(op, "file_mmap_close") == 0) {
                int im = jc_find_arr(c, ins->names[0]);
                if (im < 0 || c->arrs[im].kind != JC_I64 || c->arrs[im].len < 3) {
                    jc_fail(c, "file_mmap_close: expected array meta[>=3]"); return;
                }
                int id = c->lbl_seq++;
                char l_nu[48], l_nc[48];
                snprintf(l_nu, sizeof(l_nu), "fmc_nu_%d", id);
                snprintf(l_nc, sizeof(l_nc), "fmc_nc_%d", id);
                ja_e(a, ja_sub_i(31, 31, 32));
                ja_e(a, ja_stp_x(19, 20, 31, 0));
                if (c->need_pf) {
                    ja_e(a, ja_str_o(30, 31, 16));
                    ja_bl(a, "jc_pf_sync");
                    ja_e(a, ja_ldr_o(30, 31, 16));
                }
                jc_arr_base(a, 19, c->arrs[im].off);
                ja_e(a, ja_ldr_o(20, 19, 0)); /* fd */
                ja_e(a, ja_ldr_o(1, 19, 8));  /* sz */
                ja_e(a, ja_ldr_o(0, 19, 16)); /* addr */
                ja_cbz(a, 0, l_nu);
                ja_e(a, ja_cmp_i(1, 0)); ja_bcond(a, JA_LE, l_nu);
                ja_e(a, ja_movz(8, 215, 0)); /* SYS_munmap */
                ja_e(a, JA_SVC);
                ja_label(a, l_nu);
                ja_e(a, ja_cmp_i(20, 0)); ja_bcond(a, JA_LT, l_nc);
                ja_e(a, ja_mov(0, 20));
                ja_e(a, ja_movz(8, 57, 0)); /* SYS_close */
                ja_e(a, JA_SVC);
                ja_label(a, l_nc);
                ja_load_i64(a, 10, -1LL);
                ja_e(a, ja_str_o(10, 19, 0));
                ja_e(a, ja_str_o(31, 19, 8));
                ja_e(a, ja_str_o(31, 19, 16));
                ja_e(a, ja_ldp_x(19, 20, 31, 0));
                ja_e(a, ja_add_i(31, 31, 32));
                ja_e(a, ja_movz(0, 0, 0));
                jc_push_i64_reg(a, 0);
            } else if (strcmp(op, "mm_alloc_rw") == 0) {
                int im = jc_find_arr(c, ins->names[0]);
                if (im < 0 || c->arrs[im].kind != JC_I64 || c->arrs[im].len < 3) {
                    jc_fail(c, "mm_alloc_rw: expected array meta[>=3]"); return;
                }
                int id = c->lbl_seq++;
                char l_nu[48], l_ef[48], l_dn[48];
                snprintf(l_nu, sizeof(l_nu), "mma_nu_%d", id);
                snprintf(l_ef, sizeof(l_ef), "mma_ef_%d", id);
                snprintf(l_dn, sizeof(l_dn), "mma_dn_%d", id);
                jc_pop_as_i64(c, 12); /* nbytes */
                ja_e(a, ja_sub_i(31, 31, 32));
                ja_e(a, ja_stp_x(19, 20, 31, 0));
                ja_e(a, ja_str_o(21, 31, 16));
                jc_arr_base(a, 19, c->arrs[im].off);
                ja_e(a, ja_mov(20, 12));
                ja_e(a, ja_ldr_o(1, 19, 8));
                ja_e(a, ja_ldr_o(0, 19, 16));
                ja_cbz(a, 0, l_nu);
                ja_e(a, ja_cmp_i(1, 0)); ja_bcond(a, JA_LE, l_nu);
                ja_e(a, ja_movz(8, 215, 0)); /* SYS_munmap */
                ja_e(a, JA_SVC);
                ja_label(a, l_nu);
                ja_load_i64(a, 10, -1LL);
                ja_e(a, ja_str_o(10, 19, 0));
                ja_e(a, ja_str_o(31, 19, 8));
                ja_e(a, ja_str_o(31, 19, 16));
                ja_e(a, ja_cmp_i(20, 0)); ja_bcond(a, JA_LE, l_ef);
                ja_e(a, ja_add_i(21, 20, 4095));
                ja_e(a, ja_lsr_i(21, 21, 12));
                ja_e(a, ja_lsl_i(21, 21, 12));
                ja_e(a, ja_movz(0, 0, 0));
                ja_e(a, ja_mov(1, 21));
                ja_e(a, ja_movz(2, 3, 0));     /* PROT_READ|PROT_WRITE */
                ja_e(a, ja_movz(3, 0x22, 0));  /* MAP_PRIVATE|MAP_ANONYMOUS */
                ja_load_i64(a, 4, -1LL);
                ja_e(a, ja_movz(5, 0, 0));
                ja_e(a, ja_movz(8, 222, 0));   /* SYS_mmap */
                ja_e(a, JA_SVC);
                ja_load_i64(a, 10, -4095LL);
                ja_e(a, ja_cmp_r(0, 10)); ja_bcond(a, JA_HS, l_ef);
                ja_e(a, ja_str_o(31, 19, 0));
                ja_e(a, ja_str_o(21, 19, 8));
                ja_e(a, ja_str_o(0, 19, 16));
                ja_e(a, ja_movz(0, 0, 0));
                ja_b(a, l_dn);
                ja_label(a, l_ef);
                ja_load_i64(a, 0, -1LL);
                ja_label(a, l_dn);
                ja_e(a, ja_ldr_o(21, 31, 16));
                ja_e(a, ja_ldp_x(19, 20, 31, 0));
                ja_e(a, ja_add_i(31, 31, 32));
                jc_push_i64_reg(a, 0);
            } else if (strcmp(op, "mm_free") == 0) {
                int im = jc_find_arr(c, ins->names[0]);
                if (im < 0 || c->arrs[im].kind != JC_I64 || c->arrs[im].len < 3) {
                    jc_fail(c, "mm_free: expected array meta[>=3]"); return;
                }
                int id = c->lbl_seq++;
                char l_nu[48];
                snprintf(l_nu, sizeof(l_nu), "mmf_nu_%d", id);
                ja_e(a, ja_sub_i(31, 31, 16));
                ja_e(a, ja_str_o(19, 31, 0));
                jc_arr_base(a, 19, c->arrs[im].off);
                ja_e(a, ja_ldr_o(1, 19, 8));
                ja_e(a, ja_ldr_o(0, 19, 16));
                ja_cbz(a, 0, l_nu);
                ja_e(a, ja_cmp_i(1, 0)); ja_bcond(a, JA_LE, l_nu);
                ja_e(a, ja_movz(8, 215, 0)); /* SYS_munmap */
                ja_e(a, JA_SVC);
                ja_label(a, l_nu);
                ja_load_i64(a, 10, -1LL);
                ja_e(a, ja_str_o(10, 19, 0));
                ja_e(a, ja_str_o(31, 19, 8));
                ja_e(a, ja_str_o(31, 19, 16));
                ja_e(a, ja_ldr_o(19, 31, 0));
                ja_e(a, ja_add_i(31, 31, 16));
                ja_e(a, ja_movz(0, 0, 0));
                jc_push_i64_reg(a, 0);
            } else if (strcmp(op, "mm_u8_read") == 0) {
                int im = jc_find_arr(c, ins->names[0]);
                if (im < 0 || c->arrs[im].kind != JC_I64 || c->arrs[im].len < 3) {
                    jc_fail(c, "mm_u8_read: bad meta"); return;
                }
                jc_pop_as_i64(c, 9);
                jc_arr_base(a, 10, c->arrs[im].off);
                ja_e(a, ja_ldr_o(11, 10, 8));
                ja_e(a, ja_ldr_o(12, 10, 16));
                ja_cbz(a, 12, "jc_oob");
                ja_e(a, ja_cmp_i(9, 0)); ja_bcond(a, JA_LT, "jc_oob");
                ja_e(a, ja_cmp_r(9, 11)); ja_bcond(a, JA_GE, "jc_oob");
                ja_e(a, ja_ldrb_r(0, 12, 9));
                jc_push_i64_reg(a, 0);
            } else if (strcmp(op, "mm_u8_write") == 0) {
                int im = jc_find_arr(c, ins->names[0]);
                if (im < 0 || c->arrs[im].kind != JC_I64 || c->arrs[im].len < 3) {
                    jc_fail(c, "mm_u8_write: bad meta"); return;
                }
                jc_pop_as_i64(c, 13);
                jc_pop_as_i64(c, 9);
                jc_arr_base(a, 10, c->arrs[im].off);
                ja_e(a, ja_ldr_o(11, 10, 8));
                ja_e(a, ja_ldr_o(12, 10, 16));
                ja_cbz(a, 12, "jc_oob");
                ja_e(a, ja_cmp_i(9, 0)); ja_bcond(a, JA_LT, "jc_oob");
                ja_e(a, ja_cmp_r(9, 11)); ja_bcond(a, JA_GE, "jc_oob");
                ja_e(a, ja_strb_r(13, 12, 9));
                ja_e(a, ja_movz(0, 0, 0));
                jc_push_i64_reg(a, 0);
            } else if (strcmp(op, "mm_f32_read") == 0) {
                int im = jc_find_arr(c, ins->names[0]);
                if (im < 0 || c->arrs[im].kind != JC_I64 || c->arrs[im].len < 3) {
                    jc_fail(c, "mm_f32_read: bad meta"); return;
                }
                jc_pop_as_i64(c, 9);
                jc_arr_base(a, 10, c->arrs[im].off);
                ja_e(a, ja_ldr_o(11, 10, 8));
                ja_e(a, ja_ldr_o(12, 10, 16));
                ja_cbz(a, 12, "jc_oob");
                ja_e(a, ja_lsr_i(11, 11, 2));
                ja_e(a, ja_cmp_i(9, 0)); ja_bcond(a, JA_LT, "jc_oob");
                ja_e(a, ja_cmp_r(9, 11)); ja_bcond(a, JA_GE, "jc_oob");
                ja_e(a, ja_lsl_i(9, 9, 2));
                ja_e(a, ja_ldr_s_r(0, 12, 9));
                ja_e(a, 0x1E22C000U); /* fcvt d0, s0 */
                ja_e(a, ja_fmov_xd(0, 0));
                jc_push_f64_reg(a, 0);
            } else if (strcmp(op, "mm_f32_write") == 0) {
                int im = jc_find_arr(c, ins->names[0]);
                if (im < 0 || c->arrs[im].kind != JC_I64 || c->arrs[im].len < 3) {
                    jc_fail(c, "mm_f32_write: bad meta"); return;
                }
                jc_pop_as_f64(c, 0);
                jc_pop_as_i64(c, 9);
                jc_arr_base(a, 10, c->arrs[im].off);
                ja_e(a, ja_ldr_o(11, 10, 8));
                ja_e(a, ja_ldr_o(12, 10, 16));
                ja_cbz(a, 12, "jc_oob");
                ja_e(a, ja_lsr_i(11, 11, 2));
                ja_e(a, ja_cmp_i(9, 0)); ja_bcond(a, JA_LT, "jc_oob");
                ja_e(a, ja_cmp_r(9, 11)); ja_bcond(a, JA_GE, "jc_oob");
                ja_e(a, 0x1E624000U); /* fcvt s0, d0 */
                ja_e(a, ja_lsl_i(9, 9, 2));
                ja_e(a, ja_str_s_r2(0, 12, 9));
                ja_e(a, ja_movz(0, 0, 0));
                jc_push_i64_reg(a, 0);
            } else if (strcmp(op, "file_madvise") == 0) {
                int im = jc_find_arr(c, ins->names[0]);
                if (im < 0 || c->arrs[im].kind != JC_I64 || c->arrs[im].len < 3) {
                    jc_fail(c, "file_madvise: expected array meta[>=3]"); return;
                }
                int id = c->lbl_seq++;
                char l_bad[48], l_dn[48], l_cl[48];
                snprintf(l_bad, sizeof(l_bad), "fmad_b_%d", id);
                snprintf(l_dn, sizeof(l_dn), "fmad_d_%d", id);
                snprintf(l_cl, sizeof(l_cl), "fmad_c_%d", id);
                jc_pop_as_i64(c, 2); /* advice */
                jc_pop_as_i64(c, 1); /* len */
                jc_pop_as_i64(c, 9); /* off */
                jc_arr_base(a, 10, c->arrs[im].off);
                ja_e(a, ja_ldr_o(11, 10, 8));  /* sz */
                ja_e(a, ja_ldr_o(12, 10, 16)); /* addr */
                ja_cbz(a, 12, l_bad);
                ja_e(a, ja_cmp_i(11, 0)); ja_bcond(a, JA_LE, l_bad);
                ja_e(a, ja_cmp_i(9, 0)); ja_bcond(a, JA_LT, l_bad);
                ja_e(a, ja_cmp_r(9, 11)); ja_bcond(a, JA_GE, l_bad);
                ja_e(a, ja_cmp_i(1, 0)); ja_bcond(a, JA_LE, l_bad);
                ja_e(a, ja_sub_r(13, 11, 9)); /* rem = sz - off */
                ja_e(a, ja_cmp_r(1, 13)); ja_bcond(a, JA_LE, l_cl);
                ja_e(a, ja_mov(1, 13));
                ja_label(a, l_cl);
                ja_e(a, ja_add_r(0, 12, 9));      /* start_raw = addr + off */
                ja_e(a, ja_add_r(1, 0, 1));       /* end_raw */
                ja_load_i64(a, 14, -4096LL);
                ja_e(a, ja_and_r(0, 0, 14));      /* start = align_down(start_raw, 4096) */
                ja_load_u64(a, 15, 4095ULL);
                ja_e(a, ja_add_r(1, 1, 15));
                ja_e(a, ja_and_r(1, 1, 14));      /* end = align_up(end_raw, 4096) */
                ja_e(a, ja_sub_r(1, 1, 0));       /* aligned len */
                ja_e(a, ja_movz(8, 233, 0));      /* SYS_madvise (AArch64 Linux) */
                ja_e(a, JA_SVC);
                ja_b(a, l_dn);
                ja_label(a, l_bad);
                ja_load_i64(a, 0, -1LL);
                ja_label(a, l_dn);
                jc_push_i64_reg(a, 0);
            } else if (strcmp(op, "file_prefetch") == 0) {
                int im = jc_find_arr(c, ins->names[0]);
                if (im < 0 || c->arrs[im].kind != JC_I64 || c->arrs[im].len < 3) {
                    jc_fail(c, "file_prefetch: expected array meta[>=3]"); return;
                }
                c->need_pf = 1;
                int id = c->lbl_seq++;
                char l_bad[48], l_dn[48], l_cl[48];
                snprintf(l_bad, sizeof(l_bad), "fpf_b_%d", id);
                snprintf(l_dn, sizeof(l_dn), "fpf_d_%d", id);
                snprintf(l_cl, sizeof(l_cl), "fpf_c_%d", id);
                jc_pop_as_i64(c, 1); /* len */
                jc_pop_as_i64(c, 9); /* off */
                jc_arr_base(a, 10, c->arrs[im].off);
                ja_e(a, ja_ldr_o(11, 10, 8));  /* sz */
                ja_e(a, ja_ldr_o(12, 10, 16)); /* addr */
                ja_cbz(a, 12, l_bad);
                ja_e(a, ja_cmp_i(11, 0)); ja_bcond(a, JA_LE, l_bad);
                ja_e(a, ja_cmp_i(9, 0)); ja_bcond(a, JA_LT, l_bad);
                ja_e(a, ja_cmp_r(9, 11)); ja_bcond(a, JA_GE, l_bad);
                ja_e(a, ja_cmp_i(1, 0)); ja_bcond(a, JA_LE, l_bad);
                ja_e(a, ja_sub_r(13, 11, 9));
                ja_e(a, ja_cmp_r(1, 13)); ja_bcond(a, JA_LE, l_cl);
                ja_e(a, ja_mov(1, 13));
                ja_label(a, l_cl);
                ja_e(a, ja_add_r(0, 12, 9));
                ja_e(a, ja_add_r(1, 0, 1));
                ja_load_i64(a, 14, -4096LL);
                ja_e(a, ja_and_r(0, 0, 14));
                ja_load_u64(a, 15, 4095ULL);
                ja_e(a, ja_add_r(1, 1, 15));
                ja_e(a, ja_and_r(1, 1, 14));
                ja_e(a, ja_sub_r(1, 1, 0));
                ja_bl(a, "jc_pf_submit");
                ja_b(a, l_dn);
                ja_label(a, l_bad);
                ja_load_i64(a, 0, -1LL);
                ja_label(a, l_dn);
                jc_push_i64_reg(a, 0);
            } else if (strcmp(op, "file_prefetch_sync") == 0) {
                c->need_pf = 1;
                ja_bl(a, "jc_pf_sync");
                ja_e(a, ja_movz(0, 0, 0));
                jc_push_i64_reg(a, 0);
            } else if (strcmp(op, "file_pread_async") == 0) {
                int ib = jc_find_arr(c, ins->names[0]);
                int im = jc_find_arr(c, ins->names[1]);
                if (ib < 0 || c->arrs[ib].kind != JC_PAK8 || im < 0 || c->arrs[im].kind != JC_I64 || c->arrs[im].len < 2) {
                    jc_fail(c, "file_pread_async: expected (pack8 buf, array meta[>=2], off, len)"); return;
                }
                c->need_pf = 1;
                int id = c->lbl_seq++;
                char l_bad[48], l_dn[48];
                snprintf(l_bad, sizeof(l_bad), "fpa_b_%d", id);
                snprintf(l_dn, sizeof(l_dn), "fpa_d_%d", id);
                jc_pop_as_i64(c, 1); /* len */
                jc_pop_as_i64(c, 3); /* off */
                jc_arr_base(a, 10, c->arrs[im].off);
                ja_e(a, ja_ldr_o(2, 10, 0));  /* fd */
                ja_e(a, ja_ldr_o(11, 10, 8)); /* sz */
                ja_e(a, ja_cmp_i(2, 0)); ja_bcond(a, JA_LT, l_bad);
                ja_e(a, ja_cmp_i(11, 0)); ja_bcond(a, JA_LE, l_bad);
                ja_e(a, ja_cmp_i(3, 0)); ja_bcond(a, JA_LT, l_bad);
                ja_e(a, ja_cmp_r(3, 11)); ja_bcond(a, JA_GE, l_bad);
                ja_e(a, ja_cmp_i(1, 0)); ja_bcond(a, JA_LE, l_bad);
                ja_e(a, ja_sub_r(12, 11, 3));
                ja_e(a, ja_cmp_r(1, 12)); ja_bcond(a, JA_GT, l_bad);
                ja_load_u64(a, 13, (uint64_t)c->arrs[ib].nbytes);
                ja_e(a, ja_cmp_r(1, 13)); ja_bcond(a, JA_GT, l_bad);
                jc_arr_base(a, 0, c->arrs[ib].off);
                ja_bl(a, "jc_pf_pread_submit");
                ja_b(a, l_dn);
                ja_label(a, l_bad);
                ja_load_i64(a, 0, -1LL);
                ja_label(a, l_dn);
                jc_push_i64_reg(a, 0);
            } else if (strcmp(op, "file_pread_wait") == 0) {
                c->need_pf = 1;
                ja_bl(a, "jc_pf_sync");
                jc_push_i64_reg(a, 0);
            } else if (strcmp(op, "rmsnorm_q8") == 0) {
                int io = jc_find_arr(c, ins->names[0]);
                int iq = jc_find_arr(c, ins->names[1]);
                int is = jc_find_arr(c, ins->names[2]);
                int ix = jc_find_arr(c, ins->names[3]);
                int im = jc_find_arr(c, ins->names[4]);
                if (io < 0 || c->arrs[io].kind != JC_F32 || iq < 0 || c->arrs[iq].kind != JC_PAK8 ||
                    is < 0 || c->arrs[is].kind != JC_F32 || ix < 0 || c->arrs[ix].kind != JC_F32 ||
                    im < 0 || c->arrs[im].kind != JC_I64 || c->arrs[im].len < 3) {
                    jc_fail(c, "rmsnorm_q8: bad array types"); return;
                }
                c->need_fuse = 1;
                c->need_tr = 1;
                int id = c->lbl_seq++;
                char l_bad[48], l_f16[48], l_chk[48], l_go[48], l_dn[48];
                snprintf(l_bad, sizeof(l_bad), "rnq_b_%d", id);
                snprintf(l_f16, sizeof(l_f16), "rnq_h_%d", id);
                snprintf(l_chk, sizeof(l_chk), "rnq_c_%d", id);
                snprintf(l_go,  sizeof(l_go),  "rnq_g_%d", id);
                snprintf(l_dn,  sizeof(l_dn),  "rnq_d_%d", id);
                jc_pop_as_i64(c, 10); /* do_q8 */
                jc_pop_as_i64(c, 7);  /* eps_bits */
                jc_pop_as_i64(c, 6);  /* d */
                jc_pop_as_i64(c, 5);  /* typ */
                jc_pop_as_i64(c, 9);  /* off */
                ja_e(a, ja_cmp_i(6, 0)); ja_bcond(a, JA_LE, l_bad);
                ja_e(a, ja_cmp_i(9, 0)); ja_bcond(a, JA_LT, l_bad);
                ja_e(a, ja_cmp_i(5, 0)); ja_bcond(a, JA_EQ, l_chk);
                ja_e(a, ja_cmp_i(5, 1)); ja_bcond(a, JA_EQ, l_f16);
                ja_b(a, l_bad);
                ja_label(a, l_f16);
                ja_e(a, ja_lsl_i(11, 6, 1)); /* d * 2 */
                ja_b(a, l_go);
                ja_label(a, l_chk);
                ja_e(a, ja_lsl_i(11, 6, 2)); /* d * 4 */
                ja_label(a, l_go);
                jc_arr_base(a, 12, c->arrs[im].off);
                ja_e(a, ja_ldr_o(13, 12, 8));  /* sz */
                ja_e(a, ja_ldr_o(4, 12, 16));  /* addr */
                ja_cbz(a, 4, l_bad);
                ja_e(a, ja_add_r(14, 9, 11));
                ja_e(a, ja_cmp_r(14, 9)); ja_bcond(a, JA_LT, l_bad);
                ja_e(a, ja_cmp_r(14, 13)); ja_bcond(a, JA_GT, l_bad);
                ja_load_u64(a, 13, (uint64_t)c->arrs[io].len);
                ja_e(a, ja_cmp_r(6, 13)); ja_bcond(a, JA_GT, l_bad);
                ja_load_u64(a, 13, (uint64_t)c->arrs[ix].len);
                ja_e(a, ja_cmp_r(6, 13)); ja_bcond(a, JA_GT, l_bad);
                ja_e(a, ja_cmp_i(10, 1));
                {
                    char l_call[48];
                    snprintf(l_call, sizeof(l_call), "rnq_cl_%d", id);
                    ja_bcond(a, JA_NE, l_call);
                    ja_load_u64(a, 13, (uint64_t)c->arrs[iq].nbytes);
                    ja_e(a, ja_cmp_r(6, 13)); ja_bcond(a, JA_GT, l_bad);
                    ja_e(a, ja_add_i(14, 6, 31));
                    ja_e(a, ja_lsr_i(14, 14, 5));
                    ja_load_u64(a, 13, (uint64_t)c->arrs[is].len);
                    ja_e(a, ja_cmp_r(14, 13)); ja_bcond(a, JA_GT, l_bad);
                    ja_e(a, ja_add_i(5, 5, 16)); /* bit4 = do_q8=1 (typ is 0 or 1) */
                    ja_label(a, l_call);
                }
                ja_e(a, ja_add_r(4, 4, 9)); /* w_ptr = addr + off */
                jc_arr_base(a, 0, c->arrs[io].off);
                jc_arr_base(a, 1, c->arrs[iq].off);
                jc_arr_base(a, 2, c->arrs[is].off);
                jc_arr_base(a, 3, c->arrs[ix].off);
                ja_bl(a, "jc_rmsnorm_q8");
                ja_e(a, ja_movz(0, 0, 0));
                ja_b(a, l_dn);
                ja_label(a, l_bad);
                ja_load_i64(a, 0, -1LL);
                ja_label(a, l_dn);
                jc_push_i64_reg(a, 0);
            } else if (strcmp(op, "swiglu_q8") == 0) {
                int ig = jc_find_arr(c, ins->names[0]);
                int iu = jc_find_arr(c, ins->names[1]);
                int iq = jc_find_arr(c, ins->names[2]);
                int is = jc_find_arr(c, ins->names[3]);
                if (ig < 0 || c->arrs[ig].kind != JC_F32 || iu < 0 || c->arrs[iu].kind != JC_F32 ||
                    iq < 0 || c->arrs[iq].kind != JC_PAK8 || is < 0 || c->arrs[is].kind != JC_F32) {
                    jc_fail(c, "swiglu_q8: bad array types"); return;
                }
                c->need_fuse = 1;
                c->need_tr = 1;
                int id = c->lbl_seq++;
                char l_bad[48], l_call[48], l_dn[48];
                snprintf(l_bad, sizeof(l_bad), "swq_b_%d", id);
                snprintf(l_call, sizeof(l_call), "swq_c_%d", id);
                snprintf(l_dn, sizeof(l_dn), "swq_d_%d", id);
                jc_pop_as_i64(c, 5); /* flags */
                jc_pop_as_i64(c, 4); /* n */
                ja_e(a, ja_cmp_i(4, 0)); ja_bcond(a, JA_LT, l_bad);
                ja_load_u64(a, 13, (uint64_t)c->arrs[ig].len);
                ja_e(a, ja_cmp_r(4, 13)); ja_bcond(a, JA_GT, l_bad);
                ja_load_u64(a, 13, (uint64_t)c->arrs[iu].len);
                ja_e(a, ja_cmp_r(4, 13)); ja_bcond(a, JA_GT, l_bad);
                ja_e(a, ja_and_1(10, 5));
                ja_cbz(a, 10, l_call);
                ja_load_u64(a, 13, (uint64_t)c->arrs[iq].nbytes);
                ja_e(a, ja_cmp_r(4, 13)); ja_bcond(a, JA_GT, l_bad);
                ja_e(a, ja_add_i(14, 4, 31));
                ja_e(a, ja_lsr_i(14, 14, 5));
                ja_load_u64(a, 13, (uint64_t)c->arrs[is].len);
                ja_e(a, ja_cmp_r(14, 13)); ja_bcond(a, JA_GT, l_bad);
                ja_label(a, l_call);
                jc_arr_base(a, 0, c->arrs[ig].off);
                jc_arr_base(a, 1, c->arrs[iu].off);
                jc_arr_base(a, 2, c->arrs[iq].off);
                jc_arr_base(a, 3, c->arrs[is].off);
                ja_bl(a, "jc_swiglu_q8");
                ja_e(a, ja_movz(0, 0, 0));
                ja_b(a, l_dn);
                ja_label(a, l_bad);
                ja_load_i64(a, 0, -1LL);
                ja_label(a, l_dn);
                jc_push_i64_reg(a, 0);
            } else if (strcmp(op, "cpu_caps") == 0) {
                char l_ndp[48], l_nfp[48];
                int id = c->lbl_seq++;
                snprintf(l_ndp, sizeof(l_ndp), "cc_ndp_%d", id);
                snprintf(l_nfp, sizeof(l_nfp), "cc_nfp_%d", id);
                ja_e(a, ja_ldr_o(9, 28, 40)); /* hwcap */
                ja_e(a, ja_movz(0, 2, 0));    /* bit1: NEON (mandatory on AArch64) */
                ja_e(a, ja_lsr_i(10, 9, 20)); /* HWCAP_ASIMDDP */
                ja_e(a, ja_and_1(10, 10));
                ja_cbz(a, 10, l_ndp);
                ja_e(a, ja_add_i(0, 0, 1));   /* bit0: SDOT.4s */
                ja_label(a, l_ndp);
                ja_e(a, ja_lsr_i(10, 9, 9));  /* HWCAP_FPHP */
                ja_e(a, ja_and_1(10, 10));
                ja_cbz(a, 10, l_nfp);
                ja_e(a, ja_add_i(0, 0, 4));   /* bit2: FP16 */
                ja_label(a, l_nfp);
                jc_push_i64_reg(a, 0);
            } else if (strcmp(op, "set_cpu_mode") == 0) {
                int id = c->lbl_seq++;
                char l_eco[48], l_trb[48], l_st[48];
                snprintf(l_eco, sizeof(l_eco), "scm_e_%d", id);
                snprintf(l_trb, sizeof(l_trb), "scm_t_%d", id);
                snprintf(l_st, sizeof(l_st), "scm_s_%d", id);
                jc_pop_as_i64(c, 9);
                ja_e(a, ja_cmp_i(9, 1)); ja_bcond(a, JA_EQ, l_eco);
                ja_e(a, ja_cmp_i(9, 2)); ja_bcond(a, JA_EQ, l_trb);
                ja_e(a, ja_movz(0, 64, 0));   /* balanced */
                ja_b(a, l_st);
                ja_label(a, l_eco);
                ja_e(a, ja_movz(0, 0, 0));    /* eco: zero spin, direct futex wait */
                ja_b(a, l_st);
                ja_label(a, l_trb);
                ja_e(a, ja_movz(0, 512, 0));  /* turbo */
                ja_label(a, l_st);
                ja_e(a, ja_str_o(0, 28, 48));
                jc_push_i64_reg(a, 0);
            } else if (strcmp(op, "pin_big_cores") == 0) {
                c->need_p2 = 1;
                jc_pop_as_i64(c, 0); /* n_threads */
                ja_bl(a, "jc_pin_big_cores");
                jc_push_i64_reg(a, 0);
            } else if (strcmp(op, "gemm_mmap") == 0) {
                int io = jc_find_arr(c, ins->names[0]);
                int im = jc_find_arr(c, ins->names[1]);
                int ix = jc_find_arr(c, ins->names[2]);
                if (io < 0 || c->arrs[io].kind != JC_F32 || im < 0 || c->arrs[im].kind != JC_I64 || c->arrs[im].len < 3 ||
                    ix < 0 || c->arrs[ix].kind != JC_F32) {
                    jc_fail(c, "gemm_mmap: bad array types"); return;
                }
                c->need_mt_dot = 1; c->need_mv = 1;
                int id = c->lbl_seq++;
                char l_f16[48], l_q4[48], l_q8[48], l_q4k[48], l_q6k[48], l_q3k[48], l_q5k[48], l_q50[48], l_iq4[48], l_q41[48], l_q51[48], l_i4x[48], l_i3x[48], l_jtq2[48], l_unsup[48], l_go[48], l_dn[48];
                snprintf(l_f16, sizeof(l_f16), "gm_f16_%d", id);
                snprintf(l_q4, sizeof(l_q4), "gm_q4_%d", id);
                snprintf(l_q8, sizeof(l_q8), "gm_q8_%d", id);
                snprintf(l_q4k, sizeof(l_q4k), "gm_q4k_%d", id);
                snprintf(l_q6k, sizeof(l_q6k), "gm_q6k_%d", id);
                snprintf(l_q3k, sizeof(l_q3k), "gm_q3k_%d", id);
                snprintf(l_q5k, sizeof(l_q5k), "gm_q5k_%d", id);
                snprintf(l_q50, sizeof(l_q50), "gm_q50_%d", id);
                snprintf(l_iq4, sizeof(l_iq4), "gm_iq4_%d", id);
                snprintf(l_q41, sizeof(l_q41), "gm_q41_%d", id);
                snprintf(l_q51, sizeof(l_q51), "gm_q51_%d", id);
                snprintf(l_i4x, sizeof(l_i4x), "gm_i4x_%d", id);
                snprintf(l_i3x, sizeof(l_i3x), "gm_i3x_%d", id);
                snprintf(l_jtq2, sizeof(l_jtq2), "gm_j2_%d", id);
                snprintf(l_unsup, sizeof(l_unsup), "gm_un_%d", id);
                snprintf(l_go, sizeof(l_go), "gm_go_%d", id);
                snprintf(l_dn, sizeof(l_dn), "gm_dn_%d", id);
                jc_pop_as_i64(c, 8); /* ttype */
                jc_pop_as_i64(c, 3); /* m_tok */
                jc_pop_as_i64(c, 5); /* cols */
                jc_pop_as_i64(c, 4); /* rows */
                jc_pop_as_i64(c, 9); /* abs_off */
                /* Check m_tok in 1..8 and the supported non-legacy GGUF types. */
                ja_e(a, ja_cmp_i(3, 1)); ja_bcond(a, JA_LT, l_unsup);
                ja_e(a, ja_cmp_i(3, 8)); ja_bcond(a, JA_GT, l_unsup);
                ja_e(a, ja_cmp_i(8, 1));  ja_bcond(a, JA_EQ, l_f16);
                ja_e(a, ja_cmp_i(8, 2));  ja_bcond(a, JA_EQ, l_q4);
                ja_e(a, ja_cmp_i(8, 3));  ja_bcond(a, JA_EQ, l_q41);
                ja_e(a, ja_cmp_i(8, 6));  ja_bcond(a, JA_EQ, l_q50);
                ja_e(a, ja_cmp_i(8, 7));  ja_bcond(a, JA_EQ, l_q51);
                ja_e(a, ja_cmp_i(8, 8));  ja_bcond(a, JA_EQ, l_q8);
                ja_e(a, ja_cmp_i(8, 11)); ja_bcond(a, JA_EQ, l_q3k);
                ja_e(a, ja_cmp_i(8, 12)); ja_bcond(a, JA_EQ, l_q4k);
                ja_e(a, ja_cmp_i(8, 13)); ja_bcond(a, JA_EQ, l_q5k);
                ja_e(a, ja_cmp_i(8, 14)); ja_bcond(a, JA_EQ, l_q6k);
                ja_e(a, ja_cmp_i(8, 18)); ja_bcond(a, JA_EQ, l_i3x);
                ja_e(a, ja_cmp_i(8, 20)); ja_bcond(a, JA_EQ, l_iq4);
                ja_e(a, ja_cmp_i(8, 23)); ja_bcond(a, JA_EQ, l_i4x);
                ja_e(a, ja_cmp_i(8, 100)); ja_bcond(a, JA_EQ, l_jtq2);
                ja_b(a, l_unsup);
                /* JTQ2 v3 VQ2D batched GEMM (ttype==100, m_tok in 1..8) */
                ja_label(a, l_jtq2);
                ja_e(a, ja_cmp_i(3, 0)); ja_bcond(a, JA_LE, l_unsup);
                ja_e(a, ja_cmp_i(3, 8)); ja_bcond(a, JA_GT, l_unsup);
                ja_e(a, ja_cmp_i(4, 0)); ja_bcond(a, JA_LT, "jc_oob");
                ja_e(a, ja_cmp_i(5, 0)); ja_bcond(a, JA_LE, "jc_oob");
                ja_e(a, ja_cmp_i(9, 0)); ja_bcond(a, JA_LT, "jc_oob");
                ja_e(a, ja_mul(10, 4, 3));
                ja_load_u64(a, 11, (uint64_t)c->arrs[io].len);
                ja_e(a, ja_cmp_r(10, 11)); ja_bcond(a, JA_GT, "jc_oob");
                ja_e(a, ja_mul(10, 5, 3));
                ja_load_u64(a, 11, (uint64_t)c->arrs[ix].len);
                ja_e(a, ja_cmp_r(10, 11)); ja_bcond(a, JA_GT, "jc_oob");
                jc_arr_base(a, 10, c->arrs[im].off);
                ja_e(a, ja_ldr_o(11, 10, 8));  /* file size */
                ja_e(a, ja_ldr_o(1, 10, 16));  /* mmap addr */
                ja_cbz(a, 1, "jc_oob");
                ja_e(a, ja_cmp_r(9, 11)); ja_bcond(a, JA_GT, "jc_oob");
                ja_e(a, ja_sub_r(11, 11, 9));
                ja_load_u64(a, 13, 0x28ULL);
                ja_e(a, ja_cmp_r(13, 11)); ja_bcond(a, JA_GT, "jc_oob");
                ja_e(a, ja_add_r(1, 1, 9));    /* base = addr + aoff */
                ja_e(a, ja_ldr_w_o(16, 1, 0x10)); /* j_flags */
                {
                    char l_j2k_ok[40];
                    snprintf(l_j2k_ok, sizeof(l_j2k_ok), "jg_j2k_ok_%d", c->lbl_seq++);
                    /* Unified JTQ v12/v11 (0xE0000000), v10 (0x1FC00000), v9 (0x3E0000) & v6 (0xD00): hdr is 0x28 B */
                    ja_load_u64(a, 17, 0xFFBE0D00ULL);
                    ja_e(a, 0x8A110211U);       /* and x17, x16, x17 */
                    ja_cbnz(a, 17, l_j2k_ok);
                    ja_load_u64(a, 13, 0x48ULL);
                    ja_e(a, ja_cmp_r(13, 11)); ja_bcond(a, JA_GT, "jc_oob");
                    ja_e(a, ja_lsr_i(17, 16, 3));
                    ja_e(a, ja_and_1(17, 17));
                    ja_cbz(a, 17, l_unsup);     /* legacy tANS falls back cleanly to matvec */
                    ja_label(a, l_j2k_ok);
                }
                ja_e(a, ja_ldr_w_o(14, 1, 0x00)); ja_e(a, ja_cmp_r(4, 14)); ja_bcond(a, JA_GT, "jc_oob");
                ja_e(a, ja_ldr_w_o(14, 1, 0x04)); ja_e(a, ja_cmp_r(5, 14)); ja_bcond(a, JA_NE, "jc_oob");
                ja_e(a, ja_ldr_w_o(14, 1, 0x08)); ja_e(a, ja_cmp_r(14, 4)); ja_bcond(a, JA_LT, "jc_oob");
                ja_e(a, ja_ldr_w_o(15, 1, 0x0C));
                ja_cbz(a, 15, "jc_oob");
                /* JTQ4K/8K require cols_pad % 32 == 0; VQ2D/JTQ2K require % 256 == 0 */
                ja_load_u64(a, 17, 0xC00ULL);
                ja_e(a, 0x8A110211U);           /* and x17, x16, x17 */
                ja_e(a, ja_movz(14, 255, 0));
                ja_e(a, ja_movz(18, 31, 0));
                ja_e(a, ja_cmp_i(17, 0));
                ja_e(a, 0x9A8E124EU);           /* csel x14, x18, x14, ne */
                ja_e(a, 0x8A0E01F1U);           /* and x17, x15, x14 */
                ja_cbnz(a, 17, "jc_oob");
                ja_e(a, ja_cmp_r(15, 5)); ja_bcond(a, JA_LT, "jc_oob");
                ja_load_u64(a, 17, 32768ULL);
                ja_load_u64(a, 14, 0xD00ULL);
                ja_e(a, 0x8A0E020EU);           /* and x14, x16, x14 */
                ja_load_u64(a, 16, 28672ULL);
                ja_e(a, ja_cmp_i(14, 0));
                ja_e(a, 0x9A911211U);           /* csel x17, x16, x17, ne (JTQ v6 max 28672) */
                ja_e(a, ja_cmp_r(15, 17)); ja_bcond(a, JA_GT, "jc_oob");
                ja_e(a, ja_ldr_o(6, 1, 0x20)); /* j_bbytes */
                ja_e(a, ja_sub_r(17, 11, 13));
                ja_e(a, ja_cmp_r(6, 17)); ja_bcond(a, JA_HI, "jc_oob");
                jc_arr_base(a, 0, c->arrs[io].off);
                jc_arr_base(a, 2, c->arrs[ix].off);
                /* x0=out, x1=base, x2=x_mat, x3=m_tok, x4=rows, x5=cols, x6=j_bbytes */
                ja_bl(a, "jc_jtq2_vq2d_gemm_run");
                ja_e(a, ja_movz(0, 1, 0));
                ja_b(a, l_dn);
                /* Set mode=16..25 and rb = (cols/blk_n)*blk_b + alignment check */
                ja_label(a, l_f16);
                ja_e(a, ja_movz(15, 15, 0)); ja_e(a, ja_and_r(15, 5, 15)); ja_cbnz(a, 15, l_unsup);
                ja_e(a, ja_lsl_i(6, 5, 1)); /* cols * 2 */
                ja_e(a, ja_movz(8, 16, 0));
                ja_b(a, l_go);
                ja_label(a, l_q4);
                ja_e(a, ja_and_31(15, 5)); ja_cbnz(a, 15, l_unsup);
                ja_e(a, ja_lsr_i(11, 5, 5)); ja_e(a, ja_movz(12, 18, 0)); ja_e(a, ja_mul(6, 11, 12));
                ja_e(a, ja_movz(8, 17, 0));
                ja_b(a, l_go);
                ja_label(a, l_q8);
                ja_e(a, ja_and_31(15, 5)); ja_cbnz(a, 15, l_unsup);
                ja_e(a, ja_lsr_i(11, 5, 5)); ja_e(a, ja_movz(12, 34, 0)); ja_e(a, ja_mul(6, 11, 12));
                ja_e(a, ja_movz(8, 18, 0));
                ja_b(a, l_go);
                ja_label(a, l_q4k);
                ja_e(a, ja_and_ff(15, 5)); ja_cbnz(a, 15, l_unsup);
                ja_e(a, ja_lsr_i(11, 5, 8)); ja_e(a, ja_movz(12, 144, 0)); ja_e(a, ja_mul(6, 11, 12));
                ja_e(a, ja_movz(8, 20, 0));
                ja_b(a, l_go);
                ja_label(a, l_q6k);
                ja_e(a, ja_and_ff(15, 5)); ja_cbnz(a, 15, l_unsup);
                ja_e(a, ja_lsr_i(11, 5, 8)); ja_e(a, ja_movz(12, 210, 0)); ja_e(a, ja_mul(6, 11, 12));
                ja_e(a, ja_movz(8, 21, 0));
                ja_b(a, l_go);
                ja_label(a, l_q3k);
                ja_e(a, ja_and_ff(15, 5)); ja_cbnz(a, 15, l_unsup);
                ja_e(a, ja_lsr_i(11, 5, 8)); ja_e(a, ja_movz(12, 110, 0)); ja_e(a, ja_mul(6, 11, 12));
                ja_e(a, ja_movz(8, 22, 0));
                ja_b(a, l_go);
                ja_label(a, l_q5k);
                ja_e(a, ja_and_ff(15, 5)); ja_cbnz(a, 15, l_unsup);
                ja_e(a, ja_lsr_i(11, 5, 8)); ja_e(a, ja_movz(12, 176, 0)); ja_e(a, ja_mul(6, 11, 12));
                ja_e(a, ja_movz(8, 23, 0));
                ja_b(a, l_go);
                ja_label(a, l_q50);
                ja_e(a, ja_and_31(15, 5)); ja_cbnz(a, 15, l_unsup);
                ja_e(a, ja_lsr_i(11, 5, 5)); ja_e(a, ja_movz(12, 22, 0)); ja_e(a, ja_mul(6, 11, 12));
                ja_e(a, ja_movz(8, 24, 0));
                ja_b(a, l_go);
                ja_label(a, l_iq4);
                ja_e(a, ja_and_31(15, 5)); ja_cbnz(a, 15, l_unsup);
                ja_e(a, ja_lsr_i(11, 5, 5)); ja_e(a, ja_movz(12, 18, 0)); ja_e(a, ja_mul(6, 11, 12));
                ja_e(a, ja_movz(8, 25, 0));
                ja_b(a, l_go);
                ja_label(a, l_q41);
                ja_e(a, ja_and_31(15, 5)); ja_cbnz(a, 15, l_unsup);
                ja_e(a, ja_lsr_i(11, 5, 5)); ja_e(a, ja_movz(12, 20, 0)); ja_e(a, ja_mul(6, 11, 12));
                ja_e(a, ja_movz(8, 26, 0));
                ja_b(a, l_go);
                ja_label(a, l_q51);
                ja_e(a, ja_and_31(15, 5)); ja_cbnz(a, 15, l_unsup);
                ja_e(a, ja_lsr_i(11, 5, 5)); ja_e(a, ja_movz(12, 24, 0)); ja_e(a, ja_mul(6, 11, 12));
                ja_e(a, ja_movz(8, 27, 0));
                ja_b(a, l_go);
                ja_label(a, l_i4x);
                ja_e(a, ja_and_ff(15, 5)); ja_cbnz(a, 15, l_unsup);
                ja_e(a, ja_lsr_i(11, 5, 8)); ja_e(a, ja_movz(12, 136, 0)); ja_e(a, ja_mul(6, 11, 12));
                ja_e(a, ja_movz(8, 28, 0));
                ja_b(a, l_go);
                ja_label(a, l_i3x);
                ja_e(a, ja_and_ff(15, 5)); ja_cbnz(a, 15, l_unsup);
                ja_e(a, ja_lsr_i(11, 5, 8)); ja_e(a, ja_movz(12, 98, 0)); ja_e(a, ja_mul(6, 11, 12));
                ja_e(a, ja_movz(8, 29, 0));
                ja_label(a, l_go);
                ja_e(a, ja_cmp_i(4, 0)); ja_bcond(a, JA_LT, "jc_oob");
                ja_e(a, ja_cmp_i(5, 0)); ja_bcond(a, JA_LE, "jc_oob");
                ja_e(a, ja_cmp_i(9, 0)); ja_bcond(a, JA_LT, "jc_oob");
                ja_e(a, ja_mul(10, 4, 3)); /* rows * m_tok */
                ja_load_u64(a, 11, (uint64_t)c->arrs[io].len);
                ja_e(a, ja_cmp_r(10, 11)); ja_bcond(a, JA_GT, "jc_oob");
                ja_e(a, ja_mul(10, 5, 3)); /* cols * m_tok */
                ja_load_u64(a, 11, (uint64_t)c->arrs[ix].len);
                ja_e(a, ja_cmp_r(10, 11)); ja_bcond(a, JA_GT, "jc_oob");
                jc_arr_base(a, 10, c->arrs[im].off);
                ja_e(a, ja_ldr_o(11, 10, 8));  /* file size */
                ja_e(a, ja_ldr_o(1, 10, 16));  /* mmap addr */
                ja_cbz(a, 1, "jc_oob");
                ja_e(a, ja_mul(12, 4, 6));     /* rows * rb */
                ja_e(a, ja_add_r(13, 9, 12));
                ja_e(a, ja_cmp_r(13, 9)); ja_bcond(a, JA_LT, "jc_oob");
                ja_e(a, ja_cmp_r(13, 11)); ja_bcond(a, JA_GT, "jc_oob");
                ja_e(a, ja_add_r(1, 1, 9));    /* base = addr + aoff */
                jc_arr_base(a, 0, c->arrs[io].off); /* out */
                jc_arr_base(a, 2, c->arrs[ix].off); /* x_mat */
                /* x3 already = m_tok, x4 = rows, x5 = cols, x6 = rb, x7 = 8 (pool cap), x8 = mode 16..19 */
                ja_e(a, ja_movz(7, 8, 0));
                ja_bl(a, "jc_mv_pool_run");
                ja_e(a, ja_movz(0, 1, 0));
                ja_b(a, l_dn);
                ja_label(a, l_unsup);
                ja_e(a, ja_movz(0, 0, 0));
                ja_label(a, l_dn);
                jc_push_i64_reg(a, 0);
            } else if (strcmp(op, "gqa_attn_kv") == 0 || strcmp(op, "gqa_attn_mm") == 0) {
                int is_mm = (strcmp(op, "gqa_attn_mm") == 0);
                c->need_tr = 1; c->need_p2 = 1;
                int ia = jc_find_arr(c, ins->names[0]);
                int iq = jc_find_arr(c, ins->names[1]);
                int ik = jc_find_arr(c, ins->names[2]);
                int iv = jc_find_arr(c, ins->names[3]);
                int iks = jc_find_arr(c, ins->names[4]);
                int ivs = jc_find_arr(c, ins->names[5]);
                int isc = jc_find_arr(c, ins->names[6]);
                int ist = jc_find_arr(c, ins->names[7]);
                if (ia < 0 || iq < 0 || ik < 0 || iv < 0 || iks < 0 || ivs < 0 || isc < 0 || ist < 0 ||
                    c->arrs[ia].kind != JC_F32 || c->arrs[iq].kind != JC_F32 ||
                    c->arrs[ist].kind != JC_I64 || c->arrs[ist].len < 54) {
                    jc_fail(c, "gqa_attn: bad array types"); return;
                }
                if (is_mm) {
                    if (c->arrs[ik].kind != JC_I64 || c->arrs[iv].kind != JC_I64 ||
                        c->arrs[iks].kind != JC_I64 || c->arrs[ivs].kind != JC_I64 ||
                        c->arrs[isc].kind != JC_I64) {
                        jc_fail(c, "gqa_attn_mm: expected i64 mm handles"); return;
                    }
                } else {
                    if (c->arrs[ik].kind != JC_PAK8 || c->arrs[iv].kind != JC_PAK8 ||
                        c->arrs[iks].kind != JC_F32 || c->arrs[ivs].kind != JC_F32 ||
                        c->arrs[isc].kind != JC_F32) {
                        jc_fail(c, "gqa_attn_kv: expected static kv/sc arrays"); return;
                    }
                }
                jc_pop_as_i64(c, 15); /* pos */
                jc_pop_as_i64(c, 14); /* layer */
                ja_e(a, ja_sub_i(31, 31, 96));
                jc_arr_base(a, 9, c->arrs[ia].off);  ja_e(a, ja_str_o(9, 31, 0x00));
                jc_arr_base(a, 9, c->arrs[iq].off);  ja_e(a, ja_str_o(9, 31, 0x08));
                if (is_mm) {
                    jc_arr_base(a, 9, c->arrs[ik].off);  ja_e(a, ja_ldr_o(10, 9, 16)); ja_e(a, ja_str_o(10, 31, 0x10));
                    ja_e(a, ja_ldr_o(11, 9, 8));         ja_cbz(a, 10, "jc_oob");     ja_e(a, ja_str_o(11, 31, 0x50));
                    jc_arr_base(a, 9, c->arrs[iv].off);  ja_e(a, ja_ldr_o(10, 9, 16)); ja_e(a, ja_str_o(10, 31, 0x18));
                    ja_cbz(a, 10, "jc_oob");
                    jc_arr_base(a, 9, c->arrs[iks].off); ja_e(a, ja_ldr_o(10, 9, 16)); ja_e(a, ja_str_o(10, 31, 0x20));
                    jc_arr_base(a, 9, c->arrs[ivs].off); ja_e(a, ja_ldr_o(10, 9, 16)); ja_e(a, ja_str_o(10, 31, 0x28));
                    jc_arr_base(a, 9, c->arrs[isc].off); ja_e(a, ja_ldr_o(10, 9, 16)); ja_e(a, ja_str_o(10, 31, 0x30));
                    ja_e(a, ja_ldr_o(11, 9, 8)); ja_e(a, ja_lsr_i(11, 11, 2)); ja_e(a, ja_str_o(11, 31, 0x58)); /* sc_n */
                    ja_cbz(a, 10, "jc_oob");
                } else {
                    jc_arr_base(a, 9, c->arrs[ik].off);  ja_e(a, ja_str_o(9, 31, 0x10));
                    ja_load_u64(a, 11, (uint64_t)c->arrs[ik].nbytes); ja_e(a, ja_str_o(11, 31, 0x50));
                    jc_arr_base(a, 9, c->arrs[iv].off);  ja_e(a, ja_str_o(9, 31, 0x18));
                    jc_arr_base(a, 9, c->arrs[iks].off); ja_e(a, ja_str_o(9, 31, 0x20));
                    jc_arr_base(a, 9, c->arrs[ivs].off); ja_e(a, ja_str_o(9, 31, 0x28));
                    jc_arr_base(a, 9, c->arrs[isc].off); ja_e(a, ja_str_o(9, 31, 0x30));
                    ja_load_u64(a, 11, (uint64_t)c->arrs[isc].len); ja_e(a, ja_str_o(11, 31, 0x58));
                }
                jc_arr_base(a, 9, c->arrs[ist].off); ja_e(a, ja_str_o(9, 31, 0x38));
                ja_e(a, ja_str_o(14, 31, 0x40)); /* layer */
                ja_e(a, ja_str_o(15, 31, 0x48)); /* pos */
                ja_e(a, ja_add_i(0, 31, 0)); /* x0 = sp (mov 0,31 copies xzr!) */
                ja_bl(a, "jc_gqa_attn_core");
                ja_e(a, ja_add_i(31, 31, 96));
                ja_e(a, ja_movz(0, 0, 0));
                jc_push_i64_reg(a, 0);
            } else if (strcmp(op, "qkv_mmap") == 0) {
                int ioq = jc_find_arr(c, ins->names[0]);
                int iok = jc_find_arr(c, ins->names[1]);
                int iov = jc_find_arr(c, ins->names[2]);
                int idc = jc_find_arr(c, ins->names[3]);
                int im  = jc_find_arr(c, ins->names[4]);
                int ix  = jc_find_arr(c, ins->names[5]);
                int iq8 = jc_find_arr(c, ins->names[6]);
                int isc = jc_find_arr(c, ins->names[7]);
                if (ioq < 0 || c->arrs[ioq].kind != JC_F32 ||
                    iok < 0 || c->arrs[iok].kind != JC_F32 ||
                    iov < 0 || c->arrs[iov].kind != JC_F32 ||
                    idc < 0 || c->arrs[idc].kind != JC_I64 || c->arrs[idc].len < 11 ||
                    im  < 0 || c->arrs[im].kind  != JC_I64 || c->arrs[im].len < 3 ||
                    ix  < 0 || c->arrs[ix].kind  != JC_F32 ||
                    iq8 < 0 || c->arrs[iq8].kind != JC_PAK8 ||
                    isc < 0 || c->arrs[isc].kind != JC_F32) {
                    jc_fail(c, "qkv_mmap: bad array types"); return;
                }
                c->need_mt_dot = 1; c->need_mv = 1;
                ja_e(a, ja_sub_i(31, 31, 128));
                jc_arr_base(a, 9, c->arrs[ioq].off); ja_e(a, ja_str_o(9, 31, 0x00));
                jc_arr_base(a, 9, c->arrs[iok].off); ja_e(a, ja_str_o(9, 31, 0x08));
                jc_arr_base(a, 9, c->arrs[iov].off); ja_e(a, ja_str_o(9, 31, 0x10));
                jc_arr_base(a, 9, c->arrs[idc].off); ja_e(a, ja_str_o(9, 31, 0x18));
                jc_arr_base(a, 9, c->arrs[im].off);  ja_e(a, ja_str_o(9, 31, 0x20));
                jc_arr_base(a, 9, c->arrs[ix].off);  ja_e(a, ja_str_o(9, 31, 0x28));
                jc_arr_base(a, 9, c->arrs[iq8].off); ja_e(a, ja_str_o(9, 31, 0x30));
                jc_arr_base(a, 9, c->arrs[isc].off); ja_e(a, ja_str_o(9, 31, 0x38));
                ja_load_u64(a, 9, (uint64_t)c->arrs[ioq].len); ja_e(a, ja_str_o(9, 31, 0x40));
                ja_load_u64(a, 9, (uint64_t)c->arrs[iok].len); ja_e(a, ja_str_o(9, 31, 0x48));
                ja_load_u64(a, 9, (uint64_t)c->arrs[iov].len); ja_e(a, ja_str_o(9, 31, 0x50));
                ja_load_u64(a, 9, (uint64_t)c->arrs[idc].len); ja_e(a, ja_str_o(9, 31, 0x58));
                ja_load_u64(a, 9, (uint64_t)c->arrs[ix].len);  ja_e(a, ja_str_o(9, 31, 0x60));
                ja_load_u64(a, 9, (uint64_t)c->arrs[iq8].len); ja_e(a, ja_str_o(9, 31, 0x68));
                ja_load_u64(a, 9, (uint64_t)c->arrs[isc].len); ja_e(a, ja_str_o(9, 31, 0x70));
                ja_e(a, ja_str_o(22, 31, 0x78)); /* quality: 1=lossless, 0=fast */
                ja_e(a, ja_add_i(0, 31, 0));
                ja_bl(a, "jc_qkv_mmap");
                ja_e(a, ja_add_i(31, 31, 128));
                jc_push_i64_reg(a, 0);
            } else if (strcmp(op, "mmap_u8_read") == 0) {
                int im = jc_find_arr(c, ins->names[0]);
                if (im < 0 || c->arrs[im].kind != JC_I64 || c->arrs[im].len < 3) {
                    jc_fail(c, "mmap_u8_read: expected array meta[>=3]"); return;
                }
                jc_pop_as_i64(c, 9);
                jc_arr_base(a, 10, c->arrs[im].off);
                ja_e(a, ja_ldr_o(11, 10, 8));
                ja_e(a, ja_ldr_o(12, 10, 16));
                ja_cbz(a, 12, "jc_oob");
                ja_e(a, ja_cmp_i(9, 0)); ja_bcond(a, JA_LT, "jc_oob");
                ja_e(a, ja_cmp_r(9, 11)); ja_bcond(a, JA_GE, "jc_oob");
                ja_e(a, ja_ldrb_r(0, 12, 9));
                jc_push_i64_reg(a, 0);
            } else if (strcmp(op, "mmap_copy") == 0) {
                int idst = jc_find_arr(c, ins->names[0]);
                int im = jc_find_arr(c, ins->names[1]);
                if (idst < 0 || c->arrs[idst].kind != JC_PAK8 || im < 0 || c->arrs[im].kind != JC_I64 || c->arrs[im].len < 3) {
                    jc_fail(c, "mmap_copy: expected (pack8 dst, array meta[>=3], doff, off, len)"); return;
                }
                int id = c->lbl_seq++;
                char l_lp[48], l_dn[48];
                snprintf(l_lp, sizeof(l_lp), "mmc_lp_%d", id);
                snprintf(l_dn, sizeof(l_dn), "mmc_dn_%d", id);
                jc_pop_as_i64(c, 3); /* n */
                jc_pop_as_i64(c, 2); /* off */
                jc_pop_as_i64(c, 1); /* doff */
                ja_e(a, ja_cmp_i(1, 0)); ja_bcond(a, JA_LT, "jc_oob");
                ja_e(a, ja_cmp_i(2, 0)); ja_bcond(a, JA_LT, "jc_oob");
                ja_e(a, ja_cmp_i(3, 0)); ja_bcond(a, JA_LT, "jc_oob");
                ja_load_u64(a, 10, c->arrs[idst].nbytes);
                ja_e(a, ja_cmp_r(3, 10)); ja_bcond(a, JA_GT, "jc_oob");
                ja_e(a, ja_sub_r(10, 10, 3));
                ja_e(a, ja_cmp_r(1, 10)); ja_bcond(a, JA_GT, "jc_oob");
                jc_arr_base(a, 10, c->arrs[im].off);
                ja_e(a, ja_ldr_o(11, 10, 8));
                ja_e(a, ja_ldr_o(12, 10, 16));
                ja_cbz(a, 12, "jc_oob");
                ja_e(a, ja_cmp_r(2, 11)); ja_bcond(a, JA_GT, "jc_oob");
                ja_e(a, ja_sub_r(11, 11, 2));
                ja_e(a, ja_cmp_r(3, 11)); ja_bcond(a, JA_GT, "jc_oob");
                jc_arr_base(a, 4, c->arrs[idst].off);
                ja_e(a, ja_add_r(4, 4, 1));
                ja_e(a, ja_add_r(5, 12, 2));
                ja_e(a, ja_movz(6, 0, 0));
                ja_label(a, l_lp);
                ja_e(a, ja_cmp_r(6, 3)); ja_bcond(a, JA_GE, l_dn);
                ja_e(a, ja_ldrb_r(7, 5, 6));
                ja_e(a, ja_strb_r(7, 4, 6));
                ja_e(a, ja_add_i(6, 6, 1));
                ja_b(a, l_lp);
                ja_label(a, l_dn);
                jc_push_i64_reg(a, 3);
            } else if (strcmp(op, "q8_0_matvec_mmap") == 0) {
                int io = jc_find_arr(c, ins->names[0]);
                int im = jc_find_arr(c, ins->names[1]);
                int ia = jc_find_arr(c, ins->names[2]);
                int isc = jc_find_arr(c, ins->names[3]);
                if (io < 0 || c->arrs[io].kind != JC_F32 || im < 0 || c->arrs[im].kind != JC_I64 || c->arrs[im].len < 3 ||
                    ia < 0 || c->arrs[ia].kind != JC_PAK8 || isc < 0 || c->arrs[isc].kind != JC_F32) {
                    jc_fail(c, "q8_0_matvec_mmap: bad array types"); return;
                }
                c->need_mt_dot = 1; c->need_mv = 1;
                jc_pop_as_i64(c, 7); /* nt */
                jc_pop_as_i64(c, 5); /* cols */
                jc_pop_as_i64(c, 4); /* rows */
                jc_pop_as_i64(c, 9); /* abs_off */
                ja_e(a, ja_cmp_i(4, 0)); ja_bcond(a, JA_LT, "jc_oob");
                ja_e(a, ja_cmp_i(5, 0)); ja_bcond(a, JA_LE, "jc_oob");
                ja_e(a, 0x924010AFU); /* and x15, x5, #31 */
                ja_cbnz(a, 15, "jc_oob");
                ja_e(a, ja_cmp_i(9, 0)); ja_bcond(a, JA_LT, "jc_oob");
                ja_load_u64(a, 10, (uint64_t)c->arrs[io].len);
                ja_e(a, ja_cmp_r(4, 10)); ja_bcond(a, JA_GT, "jc_oob");
                ja_load_u64(a, 10, c->arrs[ia].nbytes);
                ja_e(a, ja_cmp_r(5, 10)); ja_bcond(a, JA_GT, "jc_oob");
                ja_e(a, ja_lsr_i(11, 5, 5)); /* nb */
                ja_load_u64(a, 10, (uint64_t)c->arrs[isc].len);
                ja_e(a, ja_cmp_r(11, 10)); ja_bcond(a, JA_GT, "jc_oob");
                ja_e(a, ja_movz(12, 34, 0));
                ja_e(a, ja_mul(6, 11, 12)); /* rb = nb * 34 */
                jc_arr_base(a, 10, c->arrs[im].off);
                ja_e(a, ja_ldr_o(11, 10, 8));  /* sz */
                ja_e(a, ja_ldr_o(12, 10, 16)); /* addr */
                ja_cbz(a, 12, "jc_oob");
                ja_e(a, ja_cmp_r(9, 11)); ja_bcond(a, JA_GT, "jc_oob");
                ja_e(a, ja_sub_r(11, 11, 9));
                ja_e(a, ja_mul(13, 4, 6));
                ja_e(a, ja_cmp_r(13, 11)); ja_bcond(a, JA_GT, "jc_oob");
                ja_e(a, ja_add_r(1, 12, 9)); /* w_ptr */
                jc_arr_base(a, 0, c->arrs[io].off);
                jc_arr_base(a, 2, c->arrs[ia].off);
                jc_arr_base(a, 3, c->arrs[isc].off);
                ja_e(a, ja_movz(8, 2, 0)); /* mode = 2 (q8_0) */
                ja_bl(a, "jc_mv_pool_run");
                jc_push_i64_reg(a, 4);
            } else if (strcmp(op, "q4_k_matvec_mmap") == 0 || strcmp(op, "f16_matvec_mmap") == 0 ||
                       strcmp(op, "q5_0_matvec_mmap") == 0 || strcmp(op, "q6_k_matvec_mmap") == 0 ||
                       strcmp(op, "q4_0_matvec_mmap") == 0 ||
                       strcmp(op, "q3_k_matvec_mmap") == 0 || strcmp(op, "iq4_xs_matvec_mmap") == 0 ||
                       strcmp(op, "iq4_nl_matvec_mmap") == 0 || strcmp(op, "q4_1_matvec_mmap") == 0 ||
                       strcmp(op, "q5_1_matvec_mmap") == 0 || strcmp(op, "q5_k_matvec_mmap") == 0 ||
                       strcmp(op, "iq3_xxs_matvec_mmap") == 0 || strcmp(op, "jtq2_matvec_mmap") == 0 ||
                       strcmp(op, "jtq2_matvec_range_mmap") == 0) {
                int mv_mode = 4;
                if (strcmp(op, "q4_k_matvec_mmap") == 0) mv_mode = 3;
                else if (strcmp(op, "q5_0_matvec_mmap") == 0) mv_mode = 5;
                else if (strcmp(op, "q6_k_matvec_mmap") == 0) mv_mode = 6;
                else if (strcmp(op, "q4_0_matvec_mmap") == 0) mv_mode = 7;
                else if (strcmp(op, "q3_k_matvec_mmap") == 0) mv_mode = 9;
                else if (strcmp(op, "iq4_xs_matvec_mmap") == 0) mv_mode = 10;
                else if (strcmp(op, "iq4_nl_matvec_mmap") == 0) mv_mode = 11;
                else if (strcmp(op, "q4_1_matvec_mmap") == 0) mv_mode = 12;
                else if (strcmp(op, "q5_1_matvec_mmap") == 0) mv_mode = 13;
                else if (strcmp(op, "q5_k_matvec_mmap") == 0) mv_mode = 14;
                else if (strcmp(op, "iq3_xxs_matvec_mmap") == 0) mv_mode = 15;
                else if (strcmp(op, "jtq2_matvec_mmap") == 0) mv_mode = 31;
                else if (strcmp(op, "jtq2_matvec_range_mmap") == 0) mv_mode = 33;
                int io = jc_find_arr(c, ins->names[0]);
                int im = jc_find_arr(c, ins->names[1]);
                int ix = jc_find_arr(c, ins->names[2]);
                if (io < 0 || c->arrs[io].kind != JC_F32 || im < 0 || c->arrs[im].kind != JC_I64 || c->arrs[im].len < 3 ||
                    ix < 0 || c->arrs[ix].kind != JC_F32) {
                    jc_fail(c, "matvec_mmap: bad array types"); return;
                }
                c->need_mt_dot = 1; c->need_mv = 1;
                jc_pop_as_i64(c, 7); /* nt */
                jc_pop_as_i64(c, 5); /* cols */
                jc_pop_as_i64(c, 4); /* rows */
                if (mv_mode == 33) {
                    jc_pop_as_i64(c, 15); /* first_row */
                    ja_e(a, ja_cmp_i(15, 0)); ja_bcond(a, JA_LT, "jc_oob");
                    ja_e(a, ja_sub_i(31, 31, 16));
                    ja_e(a, ja_str_o(15, 31, 0));
                }
                jc_pop_as_i64(c, 9); /* abs_off */
                ja_e(a, ja_cmp_i(4, 0)); ja_bcond(a, JA_LT, "jc_oob");
                ja_e(a, ja_cmp_i(5, 0)); ja_bcond(a, JA_LE, "jc_oob");
                if (mv_mode == 3 || mv_mode == 6 || mv_mode == 9 || mv_mode == 10 || mv_mode == 14 || mv_mode == 15) {
                    ja_e(a, 0x92401CAFU); /* and x15, x5, #255 */
                    ja_cbnz(a, 15, "jc_oob");
                } else if (mv_mode == 5 || mv_mode == 7 || mv_mode == 11 || mv_mode == 12 || mv_mode == 13) {
                    ja_e(a, ja_and_31(15, 5));
                    ja_cbnz(a, 15, "jc_oob");
                }
                ja_e(a, ja_cmp_i(9, 0)); ja_bcond(a, JA_LT, "jc_oob");
                ja_load_u64(a, 10, (uint64_t)c->arrs[io].len);
                ja_e(a, ja_cmp_r(4, 10)); ja_bcond(a, JA_GT, "jc_oob");
                ja_load_u64(a, 10, (uint64_t)c->arrs[ix].len);
                ja_e(a, ja_cmp_r(5, 10)); ja_bcond(a, JA_GT, "jc_oob");
                if (mv_mode == 3) {
                    ja_e(a, ja_lsr_i(11, 5, 8));
                    ja_e(a, ja_movz(12, 144, 0));
                    ja_e(a, ja_mul(6, 11, 12));
                } else if (mv_mode == 5) {
                    ja_e(a, ja_lsr_i(11, 5, 5));
                    ja_e(a, ja_movz(12, 22, 0));
                    ja_e(a, ja_mul(6, 11, 12));
                } else if (mv_mode == 6) {
                    ja_e(a, ja_lsr_i(11, 5, 8));
                    ja_e(a, ja_movz(12, 210, 0));
                    ja_e(a, ja_mul(6, 11, 12));
                } else if (mv_mode == 7) {
                    ja_e(a, ja_lsr_i(11, 5, 5));
                    ja_e(a, ja_movz(12, 18, 0));
                    ja_e(a, ja_mul(6, 11, 12));
                } else if (mv_mode == 9) {
                    ja_e(a, ja_lsr_i(11, 5, 8));
                    ja_e(a, ja_movz(12, 110, 0));
                    ja_e(a, ja_mul(6, 11, 12));
                } else if (mv_mode == 10) {
                    ja_e(a, ja_lsr_i(11, 5, 8));
                    ja_e(a, ja_movz(12, 136, 0));
                    ja_e(a, ja_mul(6, 11, 12));
                } else if (mv_mode == 11) {
                    ja_e(a, ja_lsr_i(11, 5, 5));
                    ja_e(a, ja_movz(12, 18, 0));
                    ja_e(a, ja_mul(6, 11, 12));
                } else if (mv_mode == 12) {
                    ja_e(a, ja_lsr_i(11, 5, 5));
                    ja_e(a, ja_movz(12, 20, 0));
                    ja_e(a, ja_mul(6, 11, 12));
                } else if (mv_mode == 13) {
                    ja_e(a, ja_lsr_i(11, 5, 5));
                    ja_e(a, ja_movz(12, 24, 0));
                    ja_e(a, ja_mul(6, 11, 12));
                } else if (mv_mode == 14) {
                    ja_e(a, ja_lsr_i(11, 5, 8));
                    ja_e(a, ja_movz(12, 176, 0));
                    ja_e(a, ja_mul(6, 11, 12));
                } else if (mv_mode == 15) {
                    ja_e(a, ja_lsr_i(11, 5, 8));
                    ja_e(a, ja_movz(12, 98, 0));
                    ja_e(a, ja_mul(6, 11, 12));
                } else if (mv_mode == 31 || mv_mode == 33) {
                    ja_e(a, ja_movz(6, 0, 0));
                } else {
                    ja_e(a, ja_lsl_i(6, 5, 1));
                }
                jc_arr_base(a, 10, c->arrs[im].off);
                ja_e(a, ja_ldr_o(11, 10, 8));
                ja_e(a, ja_ldr_o(12, 10, 16));
                ja_cbz(a, 12, "jc_oob");
                ja_e(a, ja_cmp_r(9, 11)); ja_bcond(a, JA_GT, "jc_oob");
                ja_e(a, ja_sub_r(11, 11, 9));
                if (mv_mode == 31 || mv_mode == 33) {
                    /* Verify zero-copy JTQ2 (v3 VQ2D or legacy tANS) fits inside mmap */
                    int jbid = c->lbl_seq++;
                    char l_vq[40], l_fb[40], l_ok[40];
                    snprintf(l_vq, sizeof(l_vq), "j2b_vq_%d", jbid);
                    snprintf(l_fb, sizeof(l_fb), "j2b_fb_%d", jbid);
                    snprintf(l_ok, sizeof(l_ok), "j2b_ok_%d", jbid);
                    ja_load_u64(a, 13, 0x28ULL);
                    ja_e(a, ja_cmp_r(13, 11)); ja_bcond(a, JA_GT, "jc_oob");
                    ja_e(a, ja_add_r(1, 12, 9));
                    ja_e(a, ja_ldr_w_o(14, 1, 0x00)); /* j_rows */
                    if (mv_mode == 33) {
                        ja_e(a, ja_ldr_o(15, 31, 0)); /* first_row */
                        ja_e(a, ja_cmp_r(15, 14)); ja_bcond(a, JA_HI, "jc_oob");
                        ja_e(a, ja_sub_r(16, 14, 15));
                        ja_e(a, ja_cmp_r(4, 16)); ja_bcond(a, JA_HI, "jc_oob");
                        ja_e(a, ja_add_r(16, 15, 4)); /* end_row for rpad check */
                        ja_e(a, ja_ldr_w_o(14, 1, 0x04)); /* j_cols */
                        ja_e(a, ja_cmp_r(5, 14)); ja_bcond(a, JA_NE, "jc_oob");
                        ja_e(a, ja_ldr_w_o(14, 1, 0x08)); /* j_rpad */
                        ja_e(a, ja_cmp_r(14, 16)); ja_bcond(a, JA_LT, "jc_oob");
                    } else {
                        ja_e(a, ja_cmp_r(4, 14)); ja_bcond(a, JA_GT, "jc_oob");
                        ja_e(a, ja_ldr_w_o(14, 1, 0x04)); /* j_cols */
                        ja_e(a, ja_cmp_r(5, 14)); ja_bcond(a, JA_NE, "jc_oob");
                        ja_e(a, ja_ldr_w_o(14, 1, 0x08)); /* j_rpad */
                    }
                    ja_e(a, ja_ldr_w_o(15, 1, 0x0C)); /* j_cpad */
                    ja_e(a, ja_ldr_w_o(16, 1, 0x10)); /* j_flags */
                    ja_e(a, ja_ldr_o(6, 1, 0x20));    /* x6 = j_bbytes (used for >=1 MiB MT check!) */
                    ja_load_u64(a, 17, 32768ULL);
                    ja_e(a, ja_cmp_r(15, 17)); ja_bcond(a, JA_GT, "jc_oob");
                    ja_load_u64(a, 17, 0xFFBE0000ULL);
                    ja_e(a, 0x8A110211U);       /* and x17, x16, x17 (JTQ v12 | v11 | v10 | v9) */
                    ja_cbnz(a, 17, l_vq);
                    ja_e(a, ja_lsr_i(17, 16, 3));
                    ja_e(a, ja_and_1(17, 17));
                    ja_cbnz(a, 17, l_vq);
                    ja_e(a, ja_lsr_i(17, 16, 8));
                    ja_e(a, ja_and_1(17, 17));
                    ja_cbnz(a, 17, l_fb);
                    ja_e(a, ja_lsr_i(17, 16, 10));
                    ja_e(a, ja_and_1(17, 17));
                    ja_cbnz(a, 17, l_fb);
                    ja_e(a, ja_lsr_i(17, 16, 11));
                    ja_e(a, ja_and_1(17, 17));
                    ja_cbnz(a, 17, l_fb);
                    ja_e(a, ja_lsr_i(17, 16, 6));
                    ja_e(a, ja_and_1(17, 17));
                    ja_cbnz(a, 17, l_fb);
                    ja_e(a, ja_lsr_i(17, 16, 7));
                    ja_e(a, ja_and_1(17, 17));
                    ja_cbnz(a, 17, l_fb);
                    /* Legacy tANS layout check */
                    ja_load_u64(a, 13, 0x2028ULL);
                    ja_e(a, ja_cmp_r(13, 11)); ja_bcond(a, JA_GT, "jc_oob");
                    ja_e(a, ja_and_1(16, 16));
                    ja_e(a, ja_lsl_i(15, 15, 1)); ja_e(a, ja_add_i(15, 15, 7)); ja_e(a, 0x927DF1EFU); /* and x15,x15,#~7 */
                    ja_e(a, ja_cmp_i(16, 0));
                    ja_e(a, 0x9A9F11EFU); /* csel x15, x15, xzr, ne */
                    ja_e(a, ja_add_r(13, 13, 15));
                    ja_e(a, ja_lsr_i(14, 14, 2)); ja_e(a, ja_add_i(14, 14, 1));
                    ja_e(a, ja_lsl_i(14, 14, 2)); ja_e(a, ja_add_i(14, 14, 7)); ja_e(a, 0x927DF1CEU); /* and x14,x14,#~7 */
                    ja_e(a, ja_add_r(13, 13, 14));
                    ja_e(a, ja_cmp_r(13, 11)); ja_bcond(a, JA_GT, "jc_oob");
                    ja_e(a, ja_sub_r(17, 11, 13));
                    ja_e(a, ja_cmp_r(6, 17)); ja_bcond(a, JA_HI, "jc_oob");
                    ja_b(a, l_ok);
                    /* VQ2D v3 (0x48 hdr) & JTQ v9/v10/v11/v12 (0x28 hdr) layout check (cols_pad % 256 == 0) */
                    ja_label(a, l_vq);
                    ja_load_u64(a, 17, 0xFFBE0000ULL);
                    ja_e(a, 0x8A110211U);
                    ja_e(a, ja_movz(13, 0x48, 0));
                    ja_e(a, ja_movz(18, 0x28, 0));
                    ja_e(a, ja_cmp_i(17, 0));
                    ja_e(a, 0x9A8D124DU);       /* csel x13, x18, x13, ne */
                    ja_e(a, ja_cmp_r(13, 11)); ja_bcond(a, JA_GT, "jc_oob");
                    ja_cbz(a, 15, "jc_oob");
                    ja_e(a, ja_and_ff(17, 15)); ja_cbnz(a, 17, "jc_oob");
                    ja_e(a, ja_cmp_r(15, 5)); ja_bcond(a, JA_LT, "jc_oob");
                    ja_e(a, ja_cmp_r(14, 4)); ja_bcond(a, JA_LT, "jc_oob");
                    ja_e(a, ja_sub_r(17, 11, 13));
                    ja_e(a, ja_cmp_r(6, 17)); ja_bcond(a, JA_HI, "jc_oob");
                    ja_b(a, l_ok);
                    /* Fast zero-entropy VQ4/IQ8 layout check (0x28 hdr, cols_pad % 32 == 0) */
                    ja_label(a, l_fb);
                    ja_cbz(a, 15, "jc_oob");
                    ja_e(a, ja_movz(17, 31, 0));
                    ja_e(a, 0x8A1101F1U); /* and x17, x15, x17 */
                    ja_cbnz(a, 17, "jc_oob");
                    ja_e(a, ja_cmp_r(15, 5)); ja_bcond(a, JA_LT, "jc_oob");
                    ja_e(a, ja_cmp_r(14, 4)); ja_bcond(a, JA_LT, "jc_oob");
                    ja_e(a, ja_sub_r(17, 11, 13));
                    ja_e(a, ja_cmp_r(6, 17)); ja_bcond(a, JA_HI, "jc_oob");
                    ja_label(a, l_ok);
                } else {
                    ja_e(a, ja_mul(13, 4, 6));
                    ja_e(a, ja_cmp_r(13, 11)); ja_bcond(a, JA_GT, "jc_oob");
                    ja_e(a, ja_add_r(1, 12, 9));
                }
                jc_arr_base(a, 0, c->arrs[io].off);
                jc_arr_base(a, 2, c->arrs[ix].off);
                ja_e(a, ja_movz(3, 0, 0));
                if (mv_mode == 33) {
                    ja_e(a, ja_ldr_o(15, 31, 0)); /* restore first_row */
                    ja_e(a, ja_add_i(31, 31, 16));
                }
                ja_e(a, ja_movz(8, (uint16_t)mv_mode, 0));
                ja_bl(a, "jc_mv_pool_run");
                jc_push_i64_reg(a, 4);
            } else if (strcmp(op, "file_open") == 0 || strcmp(op, "file_open_wr") == 0) {
                int is_wr = (strcmp(op, "file_open_wr") == 0);
                int ip = jc_find_arr(c, ins->names[0]);
                if (ip < 0 || c->arrs[ip].kind != JC_PAK8) {
                    jc_fail(c, "file_open: expected pack8 path buffer"); return;
                }
                int id = c->lbl_seq++;
                char l_cp[48], l_cd[48];
                snprintf(l_cp, sizeof(l_cp), "fo_cp_%d", id);
                snprintf(l_cd, sizeof(l_cd), "fo_cd_%d", id);
                jc_pop_as_i64(c, 12); /* plen */
                ja_e(a, ja_cmp_i(12, 0)); ja_bcond(a, JA_LT, "jc_oob");
                ja_load_u64(a, 10, 4095);
                ja_e(a, ja_cmp_r(12, 10)); ja_bcond(a, JA_GT, "jc_oob");
                ja_load_u64(a, 10, c->arrs[ip].nbytes);
                ja_e(a, ja_cmp_r(12, 10)); ja_bcond(a, JA_GT, "jc_oob");
                ja_e(a, ja_sub_i_lsl12(31, 31, 1));
                jc_arr_base(a, 9, c->arrs[ip].off);
                ja_e(a, ja_add_i(1, 31, 0));
                ja_e(a, ja_movz(14, 0, 0));
                ja_label(a, l_cp);
                ja_e(a, ja_cmp_r(14, 12)); ja_bcond(a, JA_GE, l_cd);
                ja_e(a, ja_ldrb_r(15, 9, 14));
                ja_e(a, ja_strb_r(15, 1, 14));
                ja_e(a, ja_add_i(14, 14, 1));
                ja_b(a, l_cp);
                ja_label(a, l_cd);
                ja_e(a, ja_strb_r(31, 1, 12));
                ja_load_i64(a, 0, -100LL);
                ja_e(a, ja_add_i(1, 31, 0));
                ja_e(a, ja_movz(2, is_wr ? 0x241 : 0, 0)); /* O_WRONLY|O_CREAT|O_TRUNC */
                ja_e(a, ja_movz(3, is_wr ? 0644 : 0, 0));
                ja_e(a, ja_movz(8, 56, 0));
                ja_e(a, JA_SVC);
                ja_e(a, ja_add_i_lsl12(31, 31, 1));
                ja_e(a, ja_cmp_i(0, 0));
                char l_ok[48];
                snprintf(l_ok, sizeof(l_ok), "fo_ok_%d", id);
                ja_bcond(a, JA_GE, l_ok);
                ja_load_i64(a, 0, -1LL);
                ja_label(a, l_ok);
                jc_push_i64_reg(a, 0);
            } else if (strcmp(op, "file_read_at") == 0 || strcmp(op, "file_write_at") == 0) {
                int is_wr = (strcmp(op, "file_write_at") == 0);
                int ib = jc_find_arr(c, ins->names[0]);
                if (ib < 0 || c->arrs[ib].kind != JC_PAK8) {
                    jc_fail(c, "file_io_at: expected pack8 buffer"); return;
                }
                int id = c->lbl_seq++;
                char l_lp[48], l_rd[48], l_er[48], l_ex[48];
                snprintf(l_lp, sizeof(l_lp), "fra_l_%d", id);
                snprintf(l_rd, sizeof(l_rd), "fra_d_%d", id);
                snprintf(l_er, sizeof(l_er), "fra_e_%d", id);
                snprintf(l_ex, sizeof(l_ex), "fra_x_%d", id);
                jc_pop_as_i64(c, 13); /* max_n */
                jc_pop_as_i64(c, 12); /* off */
                jc_pop_as_i64(c, 11); /* fd */
                ja_e(a, ja_cmp_i(12, 0)); ja_bcond(a, JA_LT, "jc_oob");
                ja_e(a, ja_cmp_i(13, 0)); ja_bcond(a, JA_LT, "jc_oob");
                ja_load_u64(a, 10, c->arrs[ib].nbytes);
                ja_e(a, ja_cmp_r(13, 10)); ja_bcond(a, JA_GT, "jc_oob");
                ja_e(a, ja_cmp_i(11, 0)); ja_bcond(a, JA_MI, l_er);
                jc_arr_base(a, 9, c->arrs[ib].off);
                ja_e(a, ja_movz(14, 0, 0)); /* total */
                ja_label(a, l_lp);
                ja_e(a, ja_cmp_r(14, 13)); ja_bcond(a, JA_GE, l_rd);
                ja_e(a, ja_mov(0, 11));
                ja_e(a, ja_add_r(1, 9, 14));
                ja_e(a, ja_sub_r(2, 13, 14));
                ja_e(a, ja_add_r(3, 12, 14));
                ja_e(a, ja_movz(8, is_wr ? 68 : 67, 0)); /* SYS_pwrite64 / SYS_pread64 */
                ja_e(a, JA_SVC);
                ja_e(a, ja_cmp_i(0, 0)); ja_bcond(a, JA_MI, l_er);
                ja_cbz(a, 0, l_rd);
                ja_e(a, ja_add_r(14, 14, 0));
                ja_b(a, l_lp);
                ja_label(a, l_rd);
                ja_e(a, ja_mov(0, 14));
                ja_b(a, l_ex);
                ja_label(a, l_er);
                ja_load_i64(a, 0, -1LL);
                ja_label(a, l_ex);
                jc_push_i64_reg(a, 0);
            } else if (strcmp(op, "file_size") == 0) {
                int id = c->lbl_seq++;
                char l_er[48], l_ex[48];
                snprintf(l_er, sizeof(l_er), "fsz_e_%d", id);
                snprintf(l_ex, sizeof(l_ex), "fsz_x_%d", id);
                jc_pop_as_i64(c, 11);
                ja_e(a, ja_cmp_i(11, 0)); ja_bcond(a, JA_MI, l_er);
                ja_e(a, ja_mov(0, 11));
                ja_e(a, ja_movz(1, 0, 0));
                ja_e(a, ja_movz(2, 2, 0)); /* SEEK_END */
                ja_e(a, ja_movz(8, 62, 0));
                ja_e(a, JA_SVC);
                ja_e(a, ja_cmp_i(0, 0)); ja_bcond(a, JA_MI, l_er);
                ja_e(a, ja_mov(12, 0));
                ja_e(a, ja_mov(0, 11));
                ja_e(a, ja_movz(1, 0, 0));
                ja_e(a, ja_movz(2, 0, 0)); /* SEEK_SET */
                ja_e(a, ja_movz(8, 62, 0));
                ja_e(a, JA_SVC);
                ja_e(a, ja_mov(0, 12));
                ja_b(a, l_ex);
                ja_label(a, l_er);
                ja_load_i64(a, 0, -1LL);
                ja_label(a, l_ex);
                jc_push_i64_reg(a, 0);
            } else if (strcmp(op, "file_close") == 0) {
                int id = c->lbl_seq++;
                char l_er[48], l_ex[48];
                snprintf(l_er, sizeof(l_er), "fcl_e_%d", id);
                snprintf(l_ex, sizeof(l_ex), "fcl_x_%d", id);
                jc_pop_as_i64(c, 11);
                ja_e(a, ja_cmp_i(11, 0)); ja_bcond(a, JA_MI, l_er);
                ja_e(a, ja_mov(0, 11));
                ja_e(a, ja_movz(8, 57, 0));
                ja_e(a, JA_SVC);
                ja_e(a, ja_cmp_i(0, 0)); ja_bcond(a, JA_MI, l_er);
                ja_e(a, ja_movz(0, 0, 0));
                ja_b(a, l_ex);
                ja_label(a, l_er);
                ja_load_i64(a, 0, -1LL);
                ja_label(a, l_ex);
                jc_push_i64_reg(a, 0);
            } else if (strcmp(op, "stdin_line") == 0) {
                int ib = jc_find_arr(c, ins->names[0]);
                if (ib < 0 || c->arrs[ib].kind != JC_PAK8) {
                    jc_fail(c, "stdin_line: expected pack8 buffer"); return;
                }
                int id = c->lbl_seq++;
                char l_lp[48], l_dr[48], l_drc[48], l_tr[48], l_ex[48], l_eof[48], l_dn[48], l_ret[48], l_nl[48], l_notty[48];
                snprintf(l_lp, sizeof(l_lp), "stl_l_%d", id);
                snprintf(l_dr, sizeof(l_dr), "stl_dr_%d", id);
                snprintf(l_drc, sizeof(l_drc), "stl_drc_%d", id);
                snprintf(l_tr, sizeof(l_tr), "stl_tr_%d", id);
                snprintf(l_ex, sizeof(l_ex), "stl_x_%d", id);
                snprintf(l_eof, sizeof(l_eof), "stl_e_%d", id);
                snprintf(l_dn, sizeof(l_dn), "stl_d_%d", id);
                snprintf(l_ret, sizeof(l_ret), "stl_r_%d", id);
                snprintf(l_nl, sizeof(l_nl), "stl_nl_%d", id);
                snprintf(l_notty, sizeof(l_notty), "stl_nt_%d", id);
                jc_pop_as_i64(c, 13); /* max_n */
                ja_e(a, ja_cmp_i(13, 0)); ja_bcond(a, JA_LT, "jc_oob");
                ja_load_u64(a, 10, c->arrs[ib].nbytes);
                ja_e(a, ja_cmp_r(13, 10)); ja_bcond(a, JA_GT, "jc_oob");
                jc_arr_base(a, 9, c->arrs[ib].off);
                ja_e(a, ja_movz(14, 0, 0)); /* n = 0 */
                ja_e(a, ja_movz(15, 0, 0)); /* eof = 0 */
                ja_e(a, ja_sub_i(31, 31, 96));
                /* Detect TTY once via ioctl(0, TCGETS=0x5401, sp+16); store flag at [sp+8] */
                ja_e(a, ja_movz(0, 0, 0));
                ja_load_u64(a, 1, 0x5401ULL);
                ja_e(a, ja_add_i(2, 31, 16));
                ja_e(a, ja_movz(8, 29, 0)); /* SYS_ioctl */
                ja_e(a, JA_SVC);
                ja_e(a, ja_movz(10, 0, 0));
                ja_cbnz(a, 0, l_notty);
                ja_e(a, ja_movz(10, 1, 0));
                ja_label(a, l_notty);
                ja_e(a, ja_str_w_o(10, 31, 8));
                ja_label(a, l_lp);
                ja_e(a, ja_cmp_r(14, 13)); ja_bcond(a, JA_GE, l_dr);
                ja_e(a, ja_movz(0, 0, 0));
                ja_e(a, ja_add_i(1, 31, 0));
                ja_e(a, ja_movz(2, 1, 0));
                ja_e(a, ja_movz(8, 63, 0)); /* SYS_read */
                ja_e(a, JA_SVC);
                ja_e(a, ja_cmp_i(0, 0)); ja_bcond(a, JA_GT, l_dn);
                ja_load_i64(a, 10, -4LL); /* -EINTR */
                ja_e(a, ja_cmp_r(0, 10)); ja_bcond(a, JA_EQ, l_lp);
                ja_e(a, ja_movz(15, 1, 0)); /* eof = 1 */
                ja_b(a, l_tr);
                ja_label(a, l_dn);
                ja_e(a, ja_add_i(10, 31, 0));
                ja_e(a, ja_movz(12, 0, 0));
                ja_e(a, ja_ldrb_r(11, 10, 12));
                ja_e(a, ja_cmp_i(11, 10)); ja_bcond(a, JA_EQ, l_nl); /* '\n' */
                ja_e(a, ja_strb_r(11, 9, 14));
                ja_e(a, ja_add_i(14, 14, 1));
                ja_b(a, l_lp);
                ja_label(a, l_nl);
                /* Coalesce multi-line TTY paste: only when is_tty==1, n>0, n+1<max_n, and ppoll(POLLIN, 15ms) > 0 */
                ja_e(a, ja_ldr_w_o(10, 31, 8));
                ja_cbz(a, 10, l_tr);
                ja_cbz(a, 14, l_tr);
                ja_e(a, ja_add_i(10, 14, 1));
                ja_e(a, ja_cmp_r(10, 13)); ja_bcond(a, JA_GE, l_tr);
                ja_load_u64(a, 10, 0x0000000100000000ULL); /* {fd=0, events=POLLIN, revents=0} */
                ja_e(a, ja_str_o(10, 31, 16));
                ja_e(a, ja_movz(10, 0, 0));
                ja_e(a, ja_str_o(10, 31, 24)); /* tv_sec = 0 */
                ja_load_u64(a, 10, 15000000ULL); /* tv_nsec = 15ms */
                ja_e(a, ja_str_o(10, 31, 32));
                ja_e(a, ja_add_i(0, 31, 16)); /* fds */
                ja_e(a, ja_movz(1, 1, 0));    /* nfds = 1 */
                ja_e(a, ja_add_i(2, 31, 24)); /* tmo */
                ja_e(a, ja_movz(3, 0, 0));    /* sigmask = NULL */
                ja_e(a, ja_movz(4, 8, 0));    /* sigsetsize = 8 */
                ja_e(a, ja_movz(8, 73, 0));   /* SYS_ppoll */
                ja_e(a, JA_SVC);
                ja_e(a, ja_cmp_i(0, 0)); ja_bcond(a, JA_LE, l_tr);
                ja_e(a, ja_ldr_o(10, 31, 16));
                ja_e(a, ja_lsr_i(10, 10, 48));
                ja_e(a, ja_and_1(10, 10));
                ja_cbz(a, 10, l_tr);
                /* Strip trailing '\r' before appending space separator for pasted line */
                ja_e(a, ja_sub_i(10, 14, 1));
                ja_e(a, ja_ldrb_r(11, 9, 10));
                ja_e(a, ja_cmp_i(11, 13)); ja_bcond(a, JA_NE, l_eof);
                ja_e(a, ja_sub_i(14, 14, 1));
                ja_label(a, l_eof);
                ja_e(a, ja_movz(11, 32, 0)); /* ' ' */
                ja_e(a, ja_strb_r(11, 9, 14));
                ja_e(a, ja_add_i(14, 14, 1));
                ja_b(a, l_lp);
                ja_label(a, l_dr);
                /* Drain rest of line past max_n up to '\n' or EOF */
                ja_e(a, ja_movz(0, 0, 0));
                ja_e(a, ja_add_i(1, 31, 0));
                ja_e(a, ja_movz(2, 1, 0));
                ja_e(a, ja_movz(8, 63, 0));
                ja_e(a, JA_SVC);
                ja_e(a, ja_cmp_i(0, 0)); ja_bcond(a, JA_GT, l_drc);
                ja_load_i64(a, 10, -4LL);
                ja_e(a, ja_cmp_r(0, 10)); ja_bcond(a, JA_EQ, l_dr);
                ja_b(a, l_tr);
                ja_label(a, l_drc);
                ja_e(a, ja_add_i(10, 31, 0));
                ja_e(a, ja_movz(12, 0, 0));
                ja_e(a, ja_ldrb_r(11, 10, 12));
                ja_e(a, ja_cmp_i(11, 10)); ja_bcond(a, JA_NE, l_dr);
                ja_label(a, l_tr);
                /* Strip trailing '\r' */
                ja_cbz(a, 14, l_ex);
                ja_e(a, ja_sub_i(10, 14, 1));
                ja_e(a, ja_ldrb_r(11, 9, 10));
                ja_e(a, ja_cmp_i(11, 13)); ja_bcond(a, JA_NE, l_ex);
                ja_e(a, ja_sub_i(14, 14, 1));
                ja_b(a, l_tr);
                ja_label(a, l_ex);
                ja_e(a, ja_add_i(31, 31, 96));
                ja_e(a, ja_mov(0, 14));
                ja_cbnz(a, 14, l_ret);
                ja_cbz(a, 15, l_ret);
                ja_load_i64(a, 0, -1LL);
                ja_label(a, l_ret);
                jc_push_i64_reg(a, 0);
            } else if (strcmp(op, "arena_alloc") == 0) {
                c->need_arena = 1;
                jc_pop_as_i64(c, 0);
                ja_bl(a, "jc_arena_alloc");
                jc_push_i64_reg(a, 0);
            } else if (strcmp(op, "arena_mark") == 0) {
                c->need_arena = 1;
                ja_e(a, ja_ldr_o(0, 28, 32));
                jc_push_i64_reg(a, 0);
            } else if (strcmp(op, "arena_cap") == 0) {
                c->need_arena = 1;
                ja_e(a, ja_ldr_o(0, 28, 24));
                jc_push_i64_reg(a, 0);
            } else if (strcmp(op, "arena_reset") == 0) {
                c->need_arena = 1;
                jc_pop_as_i64(c, 9);
                ja_e(a, ja_cmp_i(9, 0)); ja_bcond(a, JA_LT, "jc_oob");
                ja_e(a, ja_ldr_o(10, 28, 32));
                ja_e(a, ja_cmp_r(9, 10)); ja_bcond(a, JA_GT, "jc_oob");
                ja_e(a, ja_str_o(9, 28, 32));
                jc_push_i64_reg(a, 9);
            } else if (strcmp(op, "arena_u8_read") == 0) {
                c->need_arena = 1;
                jc_pop_as_i64(c, 9);
                ja_e(a, ja_cmp_i(9, 0)); ja_bcond(a, JA_LT, "jc_oob");
                ja_e(a, ja_ldr_o(10, 28, 32));
                ja_e(a, ja_cmp_r(9, 10)); ja_bcond(a, JA_GE, "jc_oob");
                ja_e(a, ja_ldr_o(11, 28, 16));
                ja_e(a, ja_ldrb_r(0, 11, 9));
                jc_push_i64_reg(a, 0);
            } else if (strcmp(op, "arena_u8_write") == 0) {
                c->need_arena = 1;
                jc_pop_as_i64(c, 12);
                jc_pop_as_i64(c, 9);
                ja_e(a, ja_cmp_i(9, 0)); ja_bcond(a, JA_LT, "jc_oob");
                ja_e(a, ja_ldr_o(10, 28, 32));
                ja_e(a, ja_cmp_r(9, 10)); ja_bcond(a, JA_GE, "jc_oob");
                ja_e(a, ja_ldr_o(11, 28, 16));
                ja_e(a, ja_and_ff(12, 12));
                ja_e(a, ja_strb_r(12, 11, 9));
                jc_push_i64_reg(a, 12);
            } else if (strcmp(op, "arena_i64_read") == 0) {
                c->need_arena = 1;
                jc_pop_as_i64(c, 9);
                ja_e(a, ja_cmp_i(9, 0)); ja_bcond(a, JA_LT, "jc_oob");
                ja_e(a, ja_ldr_o(10, 28, 32));
                ja_e(a, ja_add_i(13, 9, 8));
                ja_e(a, ja_cmp_r(13, 10)); ja_bcond(a, JA_GT, "jc_oob");
                ja_e(a, ja_ldr_o(11, 28, 16));
                ja_e(a, ja_ldr_x_r(0, 11, 9));
                jc_push_i64_reg(a, 0);
            } else if (strcmp(op, "arena_i64_write") == 0) {
                c->need_arena = 1;
                jc_pop_as_i64(c, 12);
                jc_pop_as_i64(c, 9);
                ja_e(a, ja_cmp_i(9, 0)); ja_bcond(a, JA_LT, "jc_oob");
                ja_e(a, ja_ldr_o(10, 28, 32));
                ja_e(a, ja_add_i(13, 9, 8));
                ja_e(a, ja_cmp_r(13, 10)); ja_bcond(a, JA_GT, "jc_oob");
                ja_e(a, ja_ldr_o(11, 28, 16));
                ja_e(a, ja_str_x_r(12, 11, 9));
                jc_push_i64_reg(a, 12);
            } else if (strcmp(op, "dot_i8") == 0 || strcmp(op, "dot_i8_mt") == 0 || strcmp(op, "dot_i8_mt_rep") == 0) {
                int ia = jc_find_arr(c, ins->names[0]);
                int ib = jc_find_arr(c, ins->names[1]);
                if (ia < 0 || ib < 0 || c->arrs[ia].kind != JC_PAK8 || c->arrs[ib].kind != JC_PAK8) {
                    jc_fail(c, "dot_i8: expected pack8 buffers"); return;
                }
                int id = c->lbl_seq++;
                int is_rep = (strcmp(op, "dot_i8_mt_rep") == 0);
                int is_mt = is_rep || (strcmp(op, "dot_i8_mt") == 0);
                char l_out[48], l_in[48], l_tl[48], l_dn[48], l_cm[48], l_sgl[48];
                snprintf(l_out, sizeof(l_out), "di8_o_%d", id);
                snprintf(l_in, sizeof(l_in), "di8_i_%d", id);
                snprintf(l_tl, sizeof(l_tl), "di8_t_%d", id);
                snprintf(l_dn, sizeof(l_dn), "di8_d_%d", id);
                snprintf(l_cm, sizeof(l_cm), "di8_c_%d", id);
                snprintf(l_sgl, sizeof(l_sgl), "di8_s_%d", id);
                if (is_rep) jc_pop_as_i64(c, 8);  /* reps (x16 clobbered by jc_pop_as_i64 tag) */
                if (is_mt) jc_pop_as_i64(c, 15);  /* threads */
                jc_pop_as_i64(c, 3); /* n */
                jc_pop_as_i64(c, 2); /* boff */
                jc_pop_as_i64(c, 1); /* aoff */
                ja_e(a, ja_cmp_i(1, 0)); ja_bcond(a, JA_LT, "jc_oob");
                ja_e(a, ja_cmp_i(2, 0)); ja_bcond(a, JA_LT, "jc_oob");
                ja_e(a, ja_cmp_i(3, 0)); ja_bcond(a, JA_LT, "jc_oob");
                ja_load_u64(a, 10, c->arrs[ia].nbytes);
                ja_e(a, ja_cmp_r(3, 10)); ja_bcond(a, JA_GT, "jc_oob");
                ja_e(a, ja_sub_r(10, 10, 3));
                ja_e(a, ja_cmp_r(1, 10)); ja_bcond(a, JA_GT, "jc_oob");
                ja_load_u64(a, 10, c->arrs[ib].nbytes);
                ja_e(a, ja_cmp_r(3, 10)); ja_bcond(a, JA_GT, "jc_oob");
                ja_e(a, ja_sub_r(10, 10, 3));
                ja_e(a, ja_cmp_r(2, 10)); ja_bcond(a, JA_GT, "jc_oob");
                jc_arr_base(a, 4, c->arrs[ia].off); ja_e(a, ja_add_r(4, 4, 1));
                jc_arr_base(a, 5, c->arrs[ib].off); ja_e(a, ja_add_r(5, 5, 2));
                if (is_mt) {
                    /* Dispatch to zero-libc clone/futex worker pool for threads >= 2 && n >= 4096 */
                    c->need_mt_dot = 1;
                    if (!is_rep) {
                        ja_e(a, ja_movz(16, 0, 0));
                    } else {
                        ja_e(a, ja_mov(16, 8));
                        ja_e(a, ja_movz(0, 0, 0));
                        ja_e(a, ja_cmp_i(16, 0)); ja_bcond(a, JA_LE, l_dn);
                        ja_e(a, ja_cmp_i(3, 0));  ja_bcond(a, JA_EQ, l_dn);
                    }
                    ja_e(a, ja_cmp_i(15, 2)); ja_bcond(a, JA_LT, l_sgl);
                    ja_e(a, ja_movz(10, 4096, 0));
                    ja_e(a, ja_cmp_r(3, 10)); ja_bcond(a, JA_LT, l_sgl);
                    ja_bl(a, "jc_mt_dot_i8");
                    ja_b(a, l_dn);
                }
                ja_label(a, l_sgl);
                if (is_rep) {
                    /* Single-thread / small-n loop reusing hwcap-dispatched jc_dot_slice */
                    char l_rl[48];
                    snprintf(l_rl, sizeof(l_rl), "di8_rl_%d", id);
                    ja_e(a, ja_sub_i(31, 31, 160));
                    ja_e(a, ja_stp_x(22, 23, 31, 128));
                    ja_e(a, ja_movz(13, 0, 0));
                    ja_e(a, ja_str_o(4, 31, 0x00));
                    ja_e(a, ja_str_o(5, 31, 0x08));
                    ja_e(a, ja_str_o(13, 31, 0x10));
                    ja_e(a, ja_str_o(3, 31, 0x18));
                    ja_e(a, ja_ldr_o(13, 28, 40));
                    ja_e(a, ja_str_o(13, 31, 0x70));
                    ja_e(a, ja_add_i(14, 31, 0)); /* mov x14, sp (NOT orr xzr!) */
                    ja_e(a, ja_mov(23, 16));
                    ja_e(a, ja_movz(22, 0, 0));
                    ja_label(a, l_rl);
                    ja_bl(a, "jc_dot_slice");
                    ja_e(a, ja_add_r(22, 22, 0));
                    ja_e(a, ja_sub_i(23, 23, 1));
                    ja_cbnz(a, 23, l_rl);
                    ja_e(a, ja_mov(0, 22));
                    ja_e(a, ja_ldp_x(22, 23, 31, 128));
                    ja_e(a, ja_add_i(31, 31, 160));
                    ja_b(a, l_dn);
                }
                {
                    char l_v8[48], l_v8i[48], l_red[48];
                    snprintf(l_v8, sizeof(l_v8), "di8_v8_%d", id);
                    snprintf(l_v8i, sizeof(l_v8i), "di8_v8i_%d", id);
                    snprintf(l_red, sizeof(l_red), "di8_rd_%d", id);
                    ja_e(a, ja_ldr_o(14, 28, 40));  /* hwcap */
                    ja_e(a, ja_lsr_i(14, 14, 20));  /* HWCAP_ASIMDDP */
                    ja_e(a, ja_and_1(14, 14));
                    ja_e(a, ja_movz(0, 0, 0));       /* 64-bit accumulator */
                    ja_e(a, ja_movz(6, 0, 0));       /* index */
                    ja_e(a, ja_lsr_i(7, 3, 4));
                    ja_e(a, ja_lsl_i(7, 7, 4));      /* vec_end = n & ~15 */
                    /* Chunked NEON (1024B/chunk => zero i32 lane overflow), SDOT.4s or ARMv8.0 SMULL/SADDLP */
                    ja_label(a, l_out);
                    ja_e(a, ja_cmp_r(6, 7)); ja_bcond(a, JA_GE, l_tl);
                    ja_e(a, ja_add_i(11, 6, 1024));
                    ja_e(a, ja_cmp_r(11, 7)); ja_bcond(a, JA_LE, l_cm);
                    ja_e(a, ja_mov(11, 7));
                    ja_label(a, l_cm);
                    ja_e(a, ja_dup_4s_w(0, 31));     /* v0.4s = 0 */
                    ja_cbz(a, 14, l_v8i);
                    ja_label(a, l_in);
                    ja_e(a, ja_ldr_q_r(1, 4, 6));
                    ja_e(a, ja_ldr_q_r(2, 5, 6));
                    ja_e(a, ja_sdot_4s(0, 1, 2));
                    ja_e(a, ja_add_i(6, 6, 16));
                    ja_e(a, ja_cmp_r(6, 11)); ja_bcond(a, JA_LT, l_in);
                    ja_b(a, l_red);
                    ja_label(a, l_v8i);
                    ja_e(a, ja_ldr_q_r(1, 4, 6));
                    ja_e(a, ja_ldr_q_r(2, 5, 6));
                    ja_e(a, ja_smull_8h(3, 1, 2));
                    ja_e(a, ja_smull2_8h(4, 1, 2));
                    ja_e(a, ja_saddlp_4s(5, 3));
                    ja_e(a, ja_saddlp_4s(6, 4));
                    ja_e(a, ja_add4s(0, 0, 5));
                    ja_e(a, ja_add4s(0, 0, 6));
                    ja_e(a, ja_add_i(6, 6, 16));
                    ja_e(a, ja_cmp_r(6, 11)); ja_bcond(a, JA_LT, l_v8i);
                    ja_label(a, l_red);
                    (void)l_v8;
                    for (int ln = 0; ln < 4; ln++) {
                        ja_e(a, ja_umov_w_s(12, 0, ln));
                        ja_e(a, ja_sxtw(12, 12));
                        ja_e(a, ja_add_r(0, 0, 12));
                    }
                    ja_b(a, l_out);
                }
                /* Scalar signed int8 tail */
                ja_label(a, l_tl);
                ja_e(a, ja_cmp_r(6, 3)); ja_bcond(a, JA_GE, l_dn);
                ja_e(a, ja_ldrsb_r(12, 4, 6));
                ja_e(a, ja_ldrsb_r(13, 5, 6));
                ja_e(a, ja_mul(12, 12, 13));
                ja_e(a, ja_add_r(0, 0, 12));
                ja_e(a, ja_add_i(6, 6, 1));
                ja_b(a, l_tl);
                ja_label(a, l_dn);
                jc_push_i64_reg(a, 0);
            } else if (strcmp(op, "nproc") == 0) {
                /* SYS_sched_getaffinity(0, 16, sp) + popcount; fallback 1 on error */
                char l_l1[32], l_l2[32], l_chk[32], l_one[32], l_dn[32];
                int lid = c->lbl_seq++;
                snprintf(l_l1, sizeof(l_l1), "jc_np1_%d", lid);
                snprintf(l_l2, sizeof(l_l2), "jc_np2_%d", lid);
                snprintf(l_chk, sizeof(l_chk), "jc_npc_%d", lid);
                snprintf(l_one, sizeof(l_one), "jc_npone_%d", lid);
                snprintf(l_dn, sizeof(l_dn), "jc_npdn_%d", lid);
                ja_e(a, ja_sub_i(31, 31, 16));
                ja_e(a, ja_str_o(31, 31, 0));
                ja_e(a, ja_str_o(31, 31, 8));
                ja_e(a, ja_movz(0, 0, 0));
                ja_e(a, ja_movz(1, 16, 0));
                ja_e(a, ja_add_i(2, 31, 0));
                ja_e(a, ja_movz(8, 123, 0));
                ja_e(a, JA_SVC);
                ja_e(a, ja_cmp_i(0, 0));
                ja_bcond(a, JA_LE, l_one);
                ja_e(a, ja_ldr_o(9, 31, 0));
                ja_e(a, ja_ldr_o(10, 31, 8));
                ja_e(a, ja_movz(0, 0, 0));
                ja_label(a, l_l1);
                ja_cbz(a, 9, l_l2);
                ja_e(a, ja_sub_i(11, 9, 1));
                ja_e(a, ja_and_r(9, 9, 11));
                ja_e(a, ja_add_i(0, 0, 1));
                ja_b(a, l_l1);
                ja_label(a, l_l2);
                ja_cbz(a, 10, l_chk);
                ja_e(a, ja_sub_i(11, 10, 1));
                ja_e(a, ja_and_r(10, 10, 11));
                ja_e(a, ja_add_i(0, 0, 1));
                ja_b(a, l_l2);
                ja_label(a, l_chk);
                ja_e(a, ja_cmp_i(0, 1));
                ja_bcond(a, JA_GE, l_dn);
                ja_label(a, l_one);
                ja_e(a, ja_movz(0, 1, 0));
                ja_label(a, l_dn);
                ja_e(a, ja_add_i(31, 31, 16));
                jc_push_i64_reg(a, 0);
            } else {
                jc_fail(c, "unsupported AOT expression '%s'", op);
            }
            break;
        }

        default:
            jc_fail(c, "unsupported AOT opcode '%s'", OP_NAMES[ins->op]);
            break;
    }
}

static inline int jytronc_compile_prog(const Prog *pr, const char *out_path, char *err_buf, size_t err_sz) {
    JyAsm asm_obj;
    ja_init(&asm_obj);
    JcCtx ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.pr = pr;
    ctx.a = &asm_obj;
    ctx.arena_cursor = 64; /* [x28+0]=sp_init, [x28+8]=mt_ptr, [x28+16..39]=dyn_arena, [x28+40]=hwcap, [x28+48]=spin_budget */

    jc_prescan(&ctx);
    if (ctx.failed) {
        snprintf(err_buf, err_sz, "%s", ctx.err);
        jc_free_ctx(&ctx);
        ja_free(&asm_obj);
        return -1;
    }

    if (ctx.need_sha) {
        ctx.sha_k_ro_off = ja_ro_append(&asm_obj, JY_SHA_K, sizeof(JY_SHA_K), 16);
    }

    /* Reserve globals + eval stack (64 KB default) in arena */
    uint64_t globs_off = ctx.arena_cursor;
    uint64_t globs_bytes = jc_align16((uint64_t)(ctx.n_globs ? ctx.n_globs : 1) * 16ULL);
    ctx.arena_cursor += globs_bytes;
    ctx.stack_off = ctx.arena_cursor;
    ctx.stack_bytes = 65536ULL;
    ctx.arena_cursor += ctx.stack_bytes;

    /* Reserve any multi-target OP_LOAD_BIN scratch dynamically during emit; patch mmap size after! */
    size_t mmap_patch_idx = 0;

    /* Entry point _start */
    ja_label(&asm_obj, "_start");
    ja_e(&asm_obj, ja_add_i(24, 31, 0)); /* save kernel sp (argc/argv) across mmap syscall */
    ja_emit_ro_base(&asm_obj, 23);

    /* mmap(NULL, arena_size, PROT_READ|PROT_WRITE=3, MAP_PRIVATE|MAP_ANONYMOUS=0x22, -1, 0) */
    ja_e(&asm_obj, ja_movz(0, 0, 0));
    mmap_patch_idx = asm_obj.len;
    ja_e(&asm_obj, ja_movz(1, 0, 0));
    ja_e(&asm_obj, ja_movk(1, 0, 1));
    ja_e(&asm_obj, ja_movk(1, 0, 2));
    ja_e(&asm_obj, ja_movk(1, 0, 3));
    ja_e(&asm_obj, ja_movz(2, 3, 0));
    ja_e(&asm_obj, ja_movz(3, 0x22, 0));
    ja_load_i64(&asm_obj, 4, -1LL);
    ja_e(&asm_obj, ja_movz(5, 0, 0));
    ja_e(&asm_obj, ja_movz(8, 222, 0)); /* SYS_mmap */
    ja_e(&asm_obj, JA_SVC);
    ja_e(&asm_obj, ja_cmp_i(0, 0));
    ja_bcond(&asm_obj, JA_MI, "jc_oob");
    ja_e(&asm_obj, ja_mov(28, 0));
    ja_e(&asm_obj, ja_str_o(24, 28, 0)); /* store initial kernel sp at [x28 + 0] */
    ja_e(&asm_obj, ja_movz(9, 64, 0));
    ja_e(&asm_obj, ja_str_o(9, 28, 48)); /* default balanced spin_budget = 64 (low-CPU) */
    /* Zero-libc Linux auxv walk: read AT_HWCAP (16) into [x28 + 40] */
    ja_cbz(&asm_obj, 24, "aux_done");
    ja_e(&asm_obj, ja_ldr_o(9, 24, 0));  /* argc */
    ja_e(&asm_obj, ja_movz(10, 4096, 0));
    ja_e(&asm_obj, ja_cmp_r(9, 10));
    ja_bcond(&asm_obj, JA_HI, "aux_done");
    ja_e(&asm_obj, ja_add_i(9, 9, 1));
    ja_e(&asm_obj, ja_lsl_i(9, 9, 3));
    ja_e(&asm_obj, ja_add_i(10, 24, 8));
    ja_e(&asm_obj, ja_add_r(10, 10, 9)); /* x10 = &envp[0] */
    ja_e(&asm_obj, ja_movz(11, 1024, 0));
    ja_label(&asm_obj, "aux_env");
    ja_e(&asm_obj, ja_ldr_o(12, 10, 0));
    ja_e(&asm_obj, ja_add_i(10, 10, 8));
    ja_cbz(&asm_obj, 12, "aux_lp_init");
    ja_e(&asm_obj, ja_sub_i(11, 11, 1));
    ja_cbnz(&asm_obj, 11, "aux_env");
    ja_b(&asm_obj, "aux_done");
    ja_label(&asm_obj, "aux_lp_init");
    ja_e(&asm_obj, ja_movz(11, 256, 0));
    ja_label(&asm_obj, "aux_lp");
    ja_e(&asm_obj, ja_ldr_o(12, 10, 0)); /* a_type */
    ja_e(&asm_obj, ja_ldr_o(13, 10, 8)); /* a_val */
    ja_e(&asm_obj, ja_add_i(10, 10, 16));
    ja_cbz(&asm_obj, 12, "aux_done");
    ja_e(&asm_obj, ja_cmp_i(12, 16));    /* AT_HWCAP */
    ja_bcond(&asm_obj, JA_EQ, "aux_hit");
    ja_e(&asm_obj, ja_sub_i(11, 11, 1));
    ja_cbnz(&asm_obj, 11, "aux_lp");
    ja_b(&asm_obj, "aux_done");
    ja_label(&asm_obj, "aux_hit");
    ja_e(&asm_obj, ja_str_o(13, 28, 40));
    ja_label(&asm_obj, "aux_done");
    ja_add_imm_any(&asm_obj, 19, 28, globs_off, 19);
    ja_add_imm_any(&asm_obj, 20, 28, ctx.stack_off, 20);
    ja_e(&asm_obj, ja_movz(21, 0, 0));
    ja_e(&asm_obj, ja_movz(22, 1, 0)); /* default quality("lossless") */

    /* Emit top-level code (skipping function bodies) */
    ctx.in_fn = 0;
    for (size_t i = 0; i < pr->code_len && !ctx.failed; i++) {
        if (jc_is_in_fn(pr, i, NULL)) {
            continue;
        }
        jc_emit_instr(&ctx, i, &pr->code[i]);
    }
    /* End label for any JMP to code_len */
    {
        char end_lbl[48];
        snprintf(end_lbl, sizeof(end_lbl), "L_%zu", pr->code_len);
        size_t dummy = 0;
        if (!ja_find_label(&asm_obj, end_lbl, &dummy)) ja_label(&asm_obj, end_lbl);
    }
    /* Exit 0 (SYS_exit_group so persistent dot_i8_mt worker threads terminate cleanly) */
    ja_e(&asm_obj, ja_movz(0, 0, 0));
    ja_e(&asm_obj, ja_movz(8, 94, 0));
    ja_e(&asm_obj, JA_SVC);

    /* Emit user functions */
    for (size_t f = 0; f < pr->func_len && !ctx.failed; f++) {
        const FuncDef *fd = &pr->funcs[f];
        ctx.in_fn = 1;
        ctx.cur_fn_idx = (int)f;
        jc_clear_locals(&ctx);
        /* Register parameters first, then all STORE targets in function body */
        for (size_t p = 0; p < fd->n_params; p++) jc_get_or_add_local(&ctx, fd->params[p]);
        for (size_t i = fd->entry; i < fd->end; i++) {
            if (pr->code[i].op == OP_STORE) jc_get_or_add_local(&ctx, pr->code[i].s0);
        }
        uint64_t loc_bytes = jc_align16((uint64_t)(ctx.n_locals ? ctx.n_locals : 1) * 16ULL);
        uint64_t frame_sz = 32ULL + loc_bytes;
        char fn_lbl[128], epi_lbl[128];
        snprintf(fn_lbl, sizeof(fn_lbl), "FN_%s", fd->name);
        snprintf(epi_lbl, sizeof(epi_lbl), "FNEPI_%s", fd->name);
        ja_label(&asm_obj, fn_lbl);
        ja_e(&asm_obj, ja_stp_pre(29, 30, 31, -32));
        ja_e(&asm_obj, ja_str_o(21, 31, 16));
        ja_e(&asm_obj, ja_add_i(29, 31, 0));
        if (loc_bytes <= 4095ULL) ja_e(&asm_obj, ja_sub_i(31, 31, (uint32_t)loc_bytes));
        else { ja_load_u64(&asm_obj, 15, loc_bytes); ja_e(&asm_obj, 0xCB206000U | (15U << 16) | (31U << 5) | 31U); }
        ja_e(&asm_obj, ja_add_i(21, 31, 0));
        (void)frame_sz;
        /* Pop args in reverse order into locals[0..n_params-1] */
        for (int p = (int)fd->n_params - 1; p >= 0; p--) {
            jc_pop_tagged(&asm_obj, 0, 1);
            jc_store_slot(&asm_obj, 21, (uint64_t)p * 16ULL, 0, 1);
        }
        for (size_t i = fd->entry; i < fd->end && !ctx.failed; i++) {
            jc_emit_instr(&ctx, i, &pr->code[i]);
        }
        /* Implicit return 0 if execution falls off end */
        {
            char fend_lbl[48];
            snprintf(fend_lbl, sizeof(fend_lbl), "L_%zu", fd->end);
            /* Only emit if not already defined by another block */
            size_t dummy = 0;
            if (!ja_find_label(&asm_obj, fend_lbl, &dummy)) ja_label(&asm_obj, fend_lbl);
        }
        ja_e(&asm_obj, ja_movz(0, 0, 0));
        ja_e(&asm_obj, ja_movz(1, 0, 0));
        ja_label(&asm_obj, epi_lbl);
        ja_e(&asm_obj, ja_add_i(31, 29, 0));
        ja_e(&asm_obj, ja_ldr_o(21, 31, 16));
        ja_e(&asm_obj, ja_ldp_post(29, 30, 31, 32));
        ja_e(&asm_obj, JA_RET);
    }

    /* Emit runtime helpers */
    jc_emit_oob_handlers(&asm_obj);
    if (ctx.need_print_int) jc_emit_print_int(&asm_obj);
    if (ctx.need_print_flt) jc_emit_print_flt(&asm_obj);
    jc_emit_io_helpers(&asm_obj, ctx.need_sha);
    if (ctx.need_tr) jc_emit_tr_helpers(&asm_obj);
    if (ctx.need_mt_dot) {
        JyAsm *a = &asm_obj;
        /* Leaf helper: jc_dot_slice(x14=slot{a,b,start,end,sum,done}) -> x0=sum; preserves x14..x30 */
        ja_label(a, "jc_dot_slice");
        ja_e(a, ja_ldr_o(4, 14, 0x00));
        ja_e(a, ja_ldr_o(5, 14, 0x08));
        ja_e(a, ja_ldr_o(6, 14, 0x10));
        ja_e(a, ja_ldr_o(3, 14, 0x18));
        ja_e(a, ja_ldr_o(15, 14, 0x70)); /* hwcap */
        ja_e(a, ja_lsr_i(15, 15, 20));   /* HWCAP_ASIMDDP */
        ja_e(a, ja_and_1(15, 15));
        ja_e(a, ja_movz(0, 0, 0));
        ja_e(a, ja_lsr_i(7, 3, 4));
        ja_e(a, ja_lsl_i(7, 7, 4));
        ja_label(a, "ds_out");
        ja_e(a, ja_cmp_r(6, 7)); ja_bcond(a, JA_GE, "ds_tail");
        ja_e(a, ja_add_i_lsl12(11, 6, 16)); /* 65536 B chunk: max 268M/lane << INT32_MAX */
        ja_e(a, ja_cmp_r(11, 7)); ja_bcond(a, JA_LE, "ds_cm");
        ja_e(a, ja_mov(11, 7));
        ja_label(a, "ds_cm");
        ja_e(a, ja_dup_4s_w(0, 31));
        ja_e(a, ja_dup_4s_w(1, 31));
        ja_e(a, ja_dup_4s_w(2, 31));
        ja_e(a, ja_dup_4s_w(3, 31));
        ja_cbz(a, 15, "ds_v8");
        ja_e(a, ja_sub_i(13, 11, 48)); /* safe limit for 64B unroll */
        ja_label(a, "ds_in64");
        ja_e(a, ja_cmp_r(6, 13)); ja_bcond(a, JA_GE, "ds_in16");
        ja_e(a, ja_ldr_q_r(4, 4, 6)); ja_e(a, ja_ldr_q_r(5, 5, 6)); ja_e(a, ja_sdot_4s(0, 4, 5));
        ja_e(a, ja_add_i(12, 6, 16));
        ja_e(a, ja_ldr_q_r(4, 4, 12)); ja_e(a, ja_ldr_q_r(5, 5, 12)); ja_e(a, ja_sdot_4s(1, 4, 5));
        ja_e(a, ja_add_i(12, 6, 32));
        ja_e(a, ja_ldr_q_r(4, 4, 12)); ja_e(a, ja_ldr_q_r(5, 5, 12)); ja_e(a, ja_sdot_4s(2, 4, 5));
        ja_e(a, ja_add_i(12, 6, 48));
        ja_e(a, ja_ldr_q_r(4, 4, 12)); ja_e(a, ja_ldr_q_r(5, 5, 12)); ja_e(a, ja_sdot_4s(3, 4, 5));
        ja_e(a, ja_add_i(6, 6, 64));
        ja_b(a, "ds_in64");
        ja_label(a, "ds_in16");
        ja_e(a, ja_cmp_r(6, 11)); ja_bcond(a, JA_GE, "ds_red");
        ja_e(a, ja_ldr_q_r(4, 4, 6));
        ja_e(a, ja_ldr_q_r(5, 5, 6));
        ja_e(a, ja_sdot_4s(0, 4, 5));
        ja_e(a, ja_add_i(6, 6, 16));
        ja_b(a, "ds_in16");
        /* Pure ARMv8.0 mandatory NEON fallback (overflow-safe for -128 * -128) */
        ja_label(a, "ds_v8");
        ja_e(a, ja_cmp_r(6, 11)); ja_bcond(a, JA_GE, "ds_red");
        ja_e(a, ja_ldr_q_r(4, 4, 6));
        ja_e(a, ja_ldr_q_r(5, 5, 6));
        ja_e(a, ja_smull_8h(6, 4, 5));
        ja_e(a, ja_smull2_8h(7, 4, 5));
        ja_e(a, ja_saddlp_4s(16, 6));
        ja_e(a, ja_saddlp_4s(17, 7));
        ja_e(a, ja_add4s(0, 0, 16));
        ja_e(a, ja_add4s(1, 1, 17));
        ja_e(a, ja_add_i(6, 6, 16));
        ja_b(a, "ds_v8");
        ja_label(a, "ds_red");
        ja_e(a, ja_add4s(0, 0, 1));
        ja_e(a, ja_add4s(2, 2, 3));
        ja_e(a, ja_add4s(0, 0, 2));
        for (int ln = 0; ln < 4; ln++) {
            ja_e(a, ja_umov_w_s(12, 0, ln));
            ja_e(a, ja_sxtw(12, 12));
            ja_e(a, ja_add_r(0, 0, 12));
        }
        ja_b(a, "ds_out");
        ja_label(a, "ds_tail");
        ja_e(a, ja_cmp_r(6, 3)); ja_bcond(a, JA_GE, "ds_done");
        ja_e(a, ja_ldrsb_r(12, 4, 6));
        ja_e(a, ja_ldrsb_r(13, 5, 6));
        ja_e(a, ja_mul(12, 12, 13));
        ja_e(a, ja_add_r(0, 0, 12));
        ja_e(a, ja_add_i(6, 6, 1));
        ja_b(a, "ds_tail");
        ja_label(a, "ds_done");
        ja_e(a, ja_str_o(0, 14, 0x20));
        ja_e(a, JA_RET);

        /* Persistent 8-slot hybrid spin+futex zero-libc clone/SDOT.4s worker pool:
         * in: x4=a_ptr, x5=b_ptr, x3=n, x15=threads (>=2, n>=4096) -> out: x0=sum
         * Slot layout (16 KB each x 8 = 128 KB slab cached at [x28+8]):
         *   +0x00 a_ptr, +0x08 b_ptr, +0x10 start, +0x18 end, +0x20 sum
         *   +0x28 epoch(u32), +0x2C done_epoch(u32), +0x30 sleeping(u32)
         *   +0x34 spawned(u32), +0x38 parent_waiting(u32), +0x3FF0 stack top */
        /* Dynamic LDAXR/STLXR work-stealing loop: x14=slot (pool_base at +0x40, iters_left at pool+0x48) -> x0=partial sum */
        ja_label(a, "jc_dot_dyn");
        ja_e(a, ja_sub_i(31, 31, 32));
        ja_e(a, ja_stp_x(22, 23, 31, 0));
        ja_e(a, ja_str_o(30, 31, 16));
        ja_e(a, ja_ldr_o(10, 14, 0x40));
        ja_e(a, ja_add_i(23, 10, 0x48));
        ja_e(a, ja_movz(22, 0, 0));
        ja_label(a, "dd_grab");
        ja_e(a, 0xC85FFC00U | (23U << 5) | 9U);        /* ldaxr x9, [x23] */
        ja_cbz(a, 9, "dd_clrex");
        ja_e(a, ja_sub_i(10, 9, 1));
        ja_e(a, 0xC800FC00U | (11U << 16) | (23U << 5) | 10U); /* stlxr w11, x10, [x23] */
        ja_cbnz(a, 11, "dd_grab");
        ja_bl(a, "jc_dot_slice");
        ja_e(a, ja_add_r(22, 22, 0));
        ja_b(a, "dd_grab");
        ja_label(a, "dd_clrex");
        ja_e(a, 0xD5033F5FU);                           /* clrex */
        ja_e(a, ja_mov(0, 22));
        ja_e(a, ja_str_o(22, 14, 0x20));
        ja_e(a, ja_ldr_o(30, 31, 16));
        ja_e(a, ja_ldp_x(22, 23, 31, 0));
        ja_e(a, ja_add_i(31, 31, 32));
        ja_e(a, JA_RET);

        /* Persistent 8-slot hybrid spin+futex zero-libc pool: x4=a, x5=b, x3=n, x15=threads, x16=reps(0=static) -> x0=sum
         * Slot layout (16384 B stride):
         *   +0x00 a_ptr, +0x08 b_ptr, +0x10 start, +0x18 end, +0x20 sum
         *   +0x28 epoch(u32), +0x2C done_epoch(u32), +0x30 sleeping(u32)
         *   +0x34 spawned(u32), +0x38 parent_waiting(u32)
         *   +0x40 pool_base(u64), +0x48 iters_left(u64, slot 0 only), +0x50 reps_mode(u64), +0x3FF0 stack top */
        ja_label(a, "jc_mt_dot_i8");
        ja_e(a, ja_sub_i(31, 31, 48));
        ja_e(a, ja_stp_x(24, 25, 31, 0));
        ja_e(a, ja_stp_x(26, 27, 31, 16));
        ja_e(a, ja_stp_x(29, 30, 31, 32));
        ja_e(a, ja_ldr_o(24, 28, 8));
        ja_cbnz(a, 24, "mt_have_slab");
        ja_e(a, ja_sub_i(31, 31, 48));
        ja_e(a, ja_stp_x(3, 4, 31, 0));
        ja_e(a, ja_stp_x(5, 15, 31, 16));
        ja_e(a, ja_str_o(16, 31, 32));
        ja_e(a, ja_movz(0, 0, 0));
        ja_load_u64(a, 1, 458752ULL);   /* 8 x 16 KB slots + 40 KB act + 256 KB v9 scratch */
        ja_e(a, ja_movz(2, 3, 0));      /* PROT_READ|PROT_WRITE */
        ja_e(a, ja_movz(3, 0x22, 0));   /* MAP_PRIVATE|MAP_ANONYMOUS */
        ja_load_i64(a, 4, -1LL);
        ja_e(a, ja_movz(5, 0, 0));
        ja_e(a, ja_movz(8, 222, 0));    /* SYS_mmap */
        ja_e(a, JA_SVC);
        ja_e(a, ja_ldp_x(3, 4, 31, 0));
        ja_e(a, ja_ldp_x(5, 15, 31, 16));
        ja_e(a, ja_ldr_o(16, 31, 32));
        ja_e(a, ja_add_i(31, 31, 48));
        ja_e(a, ja_cmp_i(0, 0)); ja_bcond(a, JA_LT, "mt_oom");
        ja_e(a, ja_mov(24, 0));
        ja_e(a, ja_str_o(24, 28, 8));
        ja_label(a, "mt_have_slab");
        ja_e(a, ja_mov(25, 15));
        ja_e(a, ja_cmp_i(25, 8)); ja_bcond(a, JA_LE, "mt_k_ok");
        ja_e(a, ja_movz(25, 8, 0));
        ja_label(a, "mt_k_ok");
        ja_cbz(a, 16, "mt_static_prep");
        ja_e(a, ja_str_o(16, 24, 0x48));
        ja_e(a, ja_movz(26, 0, 0));
        ja_label(a, "mt_fill_rep");
        ja_e(a, ja_cmp_r(26, 25)); ja_bcond(a, JA_GE, "mt_fill_done");
        ja_e(a, ja_lsl_i(11, 26, 14));
        ja_e(a, ja_add_r(27, 24, 11));
        ja_e(a, ja_movz(13, 0, 0));
        ja_e(a, ja_movz(12, 1, 0));
        ja_e(a, ja_str_o(4, 27, 0x00));
        ja_e(a, ja_str_o(5, 27, 0x08));
        ja_e(a, ja_str_o(13, 27, 0x10));
        ja_e(a, ja_str_o(3, 27, 0x18));
        ja_e(a, ja_str_o(13, 27, 0x20));
        ja_e(a, ja_str_o(24, 27, 0x40));
        ja_e(a, ja_str_o(12, 27, 0x50));
        ja_e(a, ja_ldr_o(12, 28, 40));
        ja_e(a, ja_str_o(12, 27, 0x70));
        ja_e(a, ja_ldr_o(12, 28, 48));
        ja_e(a, ja_str_o(12, 27, 0x78));
        ja_e(a, ja_add_i(26, 26, 1));
        ja_b(a, "mt_fill_rep");
        ja_label(a, "mt_static_prep");
        /* chunk_bytes (x10) = ceil((n >> 4) / k) << 4 */
        ja_e(a, ja_lsr_i(9, 3, 4));
        ja_e(a, ja_add_r(9, 9, 25));
        ja_e(a, ja_sub_i(9, 9, 1));
        ja_e(a, ja_udiv(10, 9, 25));
        ja_e(a, ja_lsl_i(10, 10, 4));
        /* Loop 1: Populate ALL slots 0..k-1 (never clobbers x3=n, x4=a, x5=b!) */
        ja_e(a, ja_movz(26, 0, 0));
        ja_label(a, "mt_fill");
        ja_e(a, ja_cmp_r(26, 25)); ja_bcond(a, JA_GE, "mt_fill_done");
        ja_e(a, ja_lsl_i(11, 26, 14));
        ja_e(a, ja_add_r(27, 24, 11));
        ja_e(a, ja_mul(6, 26, 10));
        ja_e(a, ja_cmp_r(6, 3)); ja_bcond(a, JA_LE, "mt_st_ok");
        ja_e(a, ja_mov(6, 3));
        ja_label(a, "mt_st_ok");
        ja_e(a, ja_sub_i(12, 25, 1));
        ja_e(a, ja_cmp_r(26, 12)); ja_bcond(a, JA_EQ, "mt_end_last");
        ja_e(a, ja_add_r(7, 6, 10));
        ja_e(a, ja_cmp_r(7, 3)); ja_bcond(a, JA_LE, "mt_end_ok");
        ja_label(a, "mt_end_last");
        ja_e(a, ja_mov(7, 3));
        ja_label(a, "mt_end_ok");
        ja_e(a, ja_str_o(4, 27, 0x00));
        ja_e(a, ja_str_o(5, 27, 0x08));
        ja_e(a, ja_str_o(6, 27, 0x10));
        ja_e(a, ja_str_o(7, 27, 0x18));
        ja_e(a, ja_movz(13, 0, 0));
        ja_e(a, ja_str_o(13, 27, 0x20)); /* zero sum */
        ja_e(a, ja_str_o(24, 27, 0x40)); /* pool_base */
        ja_e(a, ja_str_o(13, 27, 0x50)); /* reps_mode = 0 */
        ja_e(a, ja_ldr_o(13, 28, 40));
        ja_e(a, ja_str_o(13, 27, 0x70)); /* hwcap */
        ja_e(a, ja_ldr_o(13, 28, 48));
        ja_e(a, ja_str_o(13, 27, 0x78)); /* spin_budget */
        ja_e(a, ja_add_i(26, 26, 1));
        ja_b(a, "mt_fill");

        /* Loop 2: Dispatch persistent workers 1..k-1 (x3/x4/x5 no longer needed!) */
        ja_label(a, "mt_fill_done");
        ja_e(a, ja_movz(26, 1, 0));
        ja_label(a, "mt_spawn");
        ja_e(a, ja_cmp_r(26, 25)); ja_bcond(a, JA_GE, "mt_spawn_done");
        ja_e(a, ja_lsl_i(11, 26, 14));
        ja_e(a, ja_add_r(27, 24, 11));
        ja_e(a, ja_ldr_o(6, 27, 0x10));
        ja_e(a, ja_ldr_o(7, 27, 0x18));
        ja_e(a, ja_cmp_r(6, 7)); ja_bcond(a, JA_GE, "mt_next");
        /* Clear parent_waiting=0, bump epoch = epoch + 1 with release store */
        ja_e(a, ja_movz(13, 0, 0));
        ja_e(a, ja_add_i(2, 27, 0x38));
        ja_e(a, ja_stlr_w(13, 2));
        ja_e(a, ja_add_i(2, 27, 0x28));
        ja_e(a, ja_ldar_w(1, 2));
        ja_e(a, ja_add_i(1, 1, 1));
        ja_e(a, ja_stlr_w(1, 2));
        /* Spawn persistent worker once per slot */
        ja_e(a, ja_add_i(12, 27, 0x34));
        ja_e(a, ja_ldar_w(13, 12));
        ja_cbnz(a, 13, "mt_wake_chk");
        ja_e(a, ja_movz(13, 1, 0));
        ja_e(a, ja_stlr_w(13, 12));
        ja_e(a, ja_mov(14, 27));         /* child inherits x14 = slot */
        ja_e(a, ja_movz(0, 0x0F00, 0));  /* CLONE_VM|FS|FILES|SIGHAND */
        ja_e(a, ja_movk(0, 0x0005, 1));  /* |CLONE_THREAD|CLONE_SYSVSEM = 0x00050F00 */
        ja_e(a, ja_movz(1, 0x3FF0, 0));
        ja_e(a, ja_add_r(1, 27, 1));     /* 16B-aligned child stack */
        ja_e(a, ja_movz(2, 0, 0));
        ja_e(a, ja_movz(3, 0, 0));
        ja_e(a, ja_movz(4, 0, 0));
        ja_e(a, ja_movz(8, 220, 0));     /* SYS_clone */
        ja_e(a, JA_SVC);
        ja_cbz(a, 0, "mt_worker");
        ja_e(a, ja_cmp_i(0, 0)); ja_bcond(a, JA_GE, "mt_next");
        /* clone failed: mark spawned=0, run inline (static or dyn), latch done_epoch */
        ja_e(a, ja_add_i(12, 27, 0x34));
        ja_e(a, ja_movz(13, 0, 0));
        ja_e(a, ja_stlr_w(13, 12));
        ja_e(a, ja_mov(14, 27));
        ja_e(a, ja_ldr_o(9, 14, 0x50));
        ja_cbnz(a, 9, "mt_cf_dyn");
        ja_bl(a, "jc_dot_slice");
        ja_b(a, "mt_cf_pub");
        ja_label(a, "mt_cf_dyn");
        ja_bl(a, "jc_dot_dyn");
        ja_label(a, "mt_cf_pub");
        ja_e(a, ja_add_i(2, 27, 0x28));
        ja_e(a, ja_ldar_w(1, 2));
        ja_e(a, ja_add_i(2, 27, 0x2C));
        ja_e(a, ja_stlr_w(1, 2));
        ja_b(a, "mt_next");
        /* Already spawned: FUTEX_WAKE only if sleeping != 0 */
        ja_label(a, "mt_wake_chk");
        ja_e(a, ja_add_i(12, 27, 0x30));
        ja_e(a, ja_ldar_w(13, 12));
        ja_cbz(a, 13, "mt_next");
        ja_e(a, ja_add_i(0, 27, 0x28));
        ja_e(a, ja_movz(1, 129, 0));     /* FUTEX_WAKE_PRIVATE */
        ja_e(a, ja_movz(2, 1, 0));
        ja_e(a, ja_movz(3, 0, 0));
        ja_e(a, ja_movz(4, 0, 0));
        ja_e(a, ja_movz(5, 0, 0));
        ja_e(a, ja_movz(8, 98, 0));      /* SYS_futex */
        ja_e(a, JA_SVC);
        ja_label(a, "mt_next");
        ja_e(a, ja_add_i(26, 26, 1));
        ja_b(a, "mt_spawn");

        /* Persistent worker thread loop (x14 = slot, x20 = my_epoch) */
        ja_label(a, "mt_worker");
        ja_e(a, ja_movz(20, 0, 0));
        ja_label(a, "mw_loop");
        ja_e(a, ja_ldr_o(21, 14, 0x78)); /* adaptive spin budget (0=eco, 64=balanced, 512=turbo) */
        ja_cbz(a, 21, "mw_sleep");
        ja_label(a, "mw_spin");
        ja_e(a, ja_add_i(2, 14, 0x28));
        ja_e(a, ja_ldar_w(1, 2));
        ja_e(a, ja_cmp_r(1, 20)); ja_bcond(a, JA_NE, "mw_run");
        ja_e(a, 0xD503203FU);            /* YIELD */
        ja_e(a, ja_sub_i(21, 21, 1));
        ja_cbnz(a, 21, "mw_spin");
        /* Mark sleeping=1, re-check epoch, sleep on futex */
        ja_label(a, "mw_sleep");
        ja_e(a, ja_add_i(2, 14, 0x30));
        ja_e(a, ja_movz(9, 1, 0));
        ja_e(a, ja_stlr_w(9, 2));
        ja_e(a, ja_add_i(2, 14, 0x28));
        ja_e(a, ja_ldar_w(1, 2));
        ja_e(a, ja_cmp_r(1, 20)); ja_bcond(a, JA_NE, "mw_run");
        ja_e(a, ja_mov(0, 2));
        ja_e(a, ja_movz(1, 128, 0));     /* FUTEX_WAIT_PRIVATE */
        ja_e(a, ja_mov(2, 20));
        ja_e(a, ja_movz(3, 0, 0));
        ja_e(a, ja_movz(4, 0, 0));
        ja_e(a, ja_movz(5, 0, 0));
        ja_e(a, ja_movz(8, 98, 0));      /* SYS_futex */
        ja_e(a, JA_SVC);
        ja_e(a, ja_add_i(2, 14, 0x30));
        ja_e(a, ja_stlr_w(31, 2));       /* sleeping = 0 */
        ja_b(a, "mw_loop");
        ja_label(a, "mw_run");
        ja_e(a, ja_mov(20, 1));
        ja_e(a, ja_add_i(2, 14, 0x30));
        ja_e(a, ja_movz(9, 0, 0));
        ja_e(a, ja_stlr_w(9, 2));        /* sleeping = 0 */
        ja_e(a, ja_ldr_o(9, 14, 0x50));
        ja_cbnz(a, 9, "mw_run_dyn");
        ja_bl(a, "jc_dot_slice");
        ja_b(a, "mw_run_pub");
        ja_label(a, "mw_run_dyn");
        ja_e(a, ja_cmp_i(9, 1)); ja_bcond(a, JA_NE, "mw_run_mv");
        ja_bl(a, "jc_dot_dyn");
        ja_b(a, "mw_run_pub");
        ja_label(a, "mw_run_mv");
        if (ctx.need_mv) {
            ja_bl(a, "jc_mv_dyn");
        }
        ja_label(a, "mw_run_pub");
        ja_e(a, ja_add_i(2, 14, 0x2C));
        ja_e(a, ja_stlr_w(20, 2));       /* done_epoch = my_epoch */
        /* Wake parent ONLY if parent_waiting != 0 */
        ja_e(a, ja_add_i(2, 14, 0x38));
        ja_e(a, ja_ldar_w(9, 2));
        ja_cbz(a, 9, "mw_loop");
        ja_e(a, ja_add_i(0, 14, 0x2C));
        ja_e(a, ja_movz(1, 129, 0));     /* FUTEX_WAKE_PRIVATE */
        ja_e(a, ja_movz(2, 1, 0));
        ja_e(a, ja_movz(3, 0, 0));
        ja_e(a, ja_movz(4, 0, 0));
        ja_e(a, ja_movz(5, 0, 0));
        ja_e(a, ja_movz(8, 98, 0));      /* SYS_futex */
        ja_e(a, JA_SVC);
        ja_b(a, "mw_loop");

        /* Parent computes slice 0 (or steals fused iterations) inline, then hybrid spin+futex waits for 1..k-1 */
        ja_label(a, "mt_spawn_done");
        ja_e(a, ja_mov(14, 24));
        ja_e(a, ja_ldr_o(9, 14, 0x50));
        ja_cbnz(a, 9, "mt_p_dyn");
        ja_bl(a, "jc_dot_slice");
        ja_b(a, "mt_p_join");
        ja_label(a, "mt_p_dyn");
        ja_bl(a, "jc_dot_dyn");
        ja_label(a, "mt_p_join");
        ja_e(a, ja_movz(26, 1, 0));
        ja_label(a, "mt_join");
        ja_e(a, ja_cmp_r(26, 25)); ja_bcond(a, JA_GE, "mt_sum");
        ja_e(a, ja_lsl_i(11, 26, 14));
        ja_e(a, ja_add_r(27, 24, 11));
        ja_e(a, ja_ldr_o(9, 27, 0x50));
        ja_cbnz(a, 9, "mt_join_wait");
        ja_e(a, ja_ldr_o(6, 27, 0x10));
        ja_e(a, ja_ldr_o(7, 27, 0x18));
        ja_e(a, ja_cmp_r(6, 7)); ja_bcond(a, JA_GE, "mt_w_done");
        ja_label(a, "mt_join_wait");
        ja_e(a, ja_add_i(2, 27, 0x28));
        ja_e(a, ja_ldar_w(13, 2));       /* target epoch */
        ja_e(a, ja_ldr_o(12, 27, 0x78)); /* adaptive spin budget */
        ja_cbz(a, 12, "mt_wait");
        ja_label(a, "mt_spin");
        ja_e(a, ja_add_i(2, 27, 0x2C));
        ja_e(a, ja_ldar_w(1, 2));
        ja_e(a, ja_cmp_r(1, 13)); ja_bcond(a, JA_EQ, "mt_w_done");
        ja_e(a, 0xD503203FU);            /* YIELD */
        ja_e(a, ja_sub_i(12, 12, 1));
        ja_cbnz(a, 12, "mt_spin");
        ja_label(a, "mt_wait");
        ja_e(a, ja_add_i(2, 27, 0x38));
        ja_e(a, ja_movz(9, 1, 0));
        ja_e(a, ja_stlr_w(9, 2));        /* parent_waiting = 1 */
        ja_e(a, ja_add_i(2, 27, 0x2C));
        ja_e(a, ja_ldar_w(1, 2));
        ja_e(a, ja_cmp_r(1, 13)); ja_bcond(a, JA_EQ, "mt_w_done");
        ja_e(a, ja_mov(0, 2));
        ja_e(a, ja_mov(2, 1));           /* expected = actual done_epoch */
        ja_e(a, ja_movz(1, 128, 0));     /* FUTEX_WAIT_PRIVATE */
        ja_e(a, ja_movz(3, 0, 0));
        ja_e(a, ja_movz(4, 0, 0));
        ja_e(a, ja_movz(5, 0, 0));
        ja_e(a, ja_movz(8, 98, 0));      /* SYS_futex */
        ja_e(a, JA_SVC);
        ja_b(a, "mt_wait");
        ja_label(a, "mt_w_done");
        ja_e(a, ja_add_i(26, 26, 1));
        ja_b(a, "mt_join");

        ja_label(a, "mt_sum");
        ja_e(a, ja_movz(0, 0, 0));
        ja_e(a, ja_movz(26, 0, 0));
        ja_label(a, "mt_sum_lp");
        ja_e(a, ja_cmp_r(26, 25)); ja_bcond(a, JA_GE, "mt_ret");
        ja_e(a, ja_lsl_i(11, 26, 14));
        ja_e(a, ja_add_r(27, 24, 11));
        ja_e(a, ja_ldr_o(12, 27, 0x20));
        ja_e(a, ja_add_r(0, 0, 12));
        ja_e(a, ja_add_i(26, 26, 1));
        ja_b(a, "mt_sum_lp");

        /* OOM fallback: compute on stack slot without mmap */
        ja_label(a, "mt_oom");
        ja_e(a, ja_sub_i(31, 31, 64));
        ja_e(a, ja_stp_x(22, 23, 31, 32));
        ja_e(a, ja_movz(13, 0, 0));
        ja_e(a, ja_str_o(4, 31, 0x00));
        ja_e(a, ja_str_o(5, 31, 0x08));
        ja_e(a, ja_str_o(13, 31, 0x10));
        ja_e(a, ja_str_o(3, 31, 0x18));
        ja_e(a, ja_str_o(13, 31, 0x20));
        ja_e(a, ja_add_i(14, 31, 0)); /* mov x14, sp (NOT orr xzr!) */
        ja_cbz(a, 16, "mt_oom_sgl");
        ja_e(a, ja_mov(23, 16));
        ja_e(a, ja_movz(22, 0, 0));
        ja_label(a, "mt_oom_lp");
        ja_bl(a, "jc_dot_slice");
        ja_e(a, ja_add_r(22, 22, 0));
        ja_e(a, ja_sub_i(23, 23, 1));
        ja_cbnz(a, 23, "mt_oom_lp");
        ja_e(a, ja_mov(0, 22));
        ja_b(a, "mt_oom_done");
        ja_label(a, "mt_oom_sgl");
        ja_bl(a, "jc_dot_slice");
        ja_label(a, "mt_oom_done");
        ja_e(a, ja_ldp_x(22, 23, 31, 32));
        ja_e(a, ja_add_i(31, 31, 64));

        ja_label(a, "mt_ret");
        ja_e(a, ja_ldp_x(24, 25, 31, 0));
        ja_e(a, ja_ldp_x(26, 27, 31, 16));
        ja_e(a, ja_ldp_x(29, 30, 31, 32));
        ja_e(a, ja_add_i(31, 31, 48));
        ja_e(a, JA_RET);
    }

    if (ctx.need_mv) {
        JyAsm *a = &asm_obj;
        /* Helper: quantize x_f32[0..cols-1] -> act_i8[cols], act_sc[cols/32], act_sum[cols/32]
         * in: x0=x_f32, x1=act_i8, x2=act_sc, x3=act_sum, x4=cols (cols % 32 == 0).
         * Uses x5..x15, s24..s29. Preserves x19..x30. */
        ja_label(a, "jc_quant_x_for_mv");
        ja_e(a, ja_lsr_i(5, 4, 5));         /* nb = cols / 32 */
        ja_e(a, ja_movz(6, 0, 0));          /* b = 0 */
        ja_mov_f32(a, 29, 127.0f, 12);      /* s29 = 127.0f */
        ja_label(a, "qxm_blk");
        ja_e(a, ja_cmp_r(6, 5)); ja_bcond(a, JA_GE, "qxm_done");
        ja_e(a, ja_lsl_i(7, 6, 7));
        ja_e(a, ja_add_r(7, 0, 7));         /* x7 = x_f32 + b*128 */
        ja_e(a, ja_lsl_i(8, 6, 5));
        ja_e(a, ja_add_r(8, 1, 8));         /* x8 = act_i8 + b*32 */
        ja_e(a, ja_fmov_sw(24, 31));        /* s24 = absmax = 0.0f */
        ja_e(a, ja_movz(9, 0, 0));          /* j = 0..31 */
        ja_label(a, "qxm_mx");
        ja_e(a, ja_lsl_i(10, 9, 2));
        ja_e(a, ja_ldr_s_r(25, 7, 10));
        ja_e(a, ja_fabs_s(25, 25));
        ja_e(a, ja_fmax_s(24, 24, 25));
        ja_e(a, ja_add_i(9, 9, 1));
        ja_e(a, ja_cmp_i(9, 32)); ja_bcond(a, JA_LT, "qxm_mx");
        ja_e(a, ja_fcmp0_s(24)); ja_bcond(a, JA_NE, "qxm_nz");
        ja_e(a, ja_lsl_i(10, 6, 2));
        ja_e(a, ja_fmov_sw(25, 31));
        ja_e(a, ja_str_s_r2(25, 2, 10));    /* act_sc[b] = 0.0f */
        ja_e(a, ja_str_w_r(31, 3, 10));     /* act_sum[b] = 0 */
        ja_e(a, ja_add_i_lsl12(10, 3, 1));  /* act_sum16 base = act_sum + 0x1000 */
        ja_e(a, ja_lsl_i(12, 6, 3));        /* b * 8 */
        ja_e(a, ja_add_r(10, 10, 12));
        ja_e(a, ja_str_o(31, 10, 0));       /* act_sum16[2b] = act_sum16[2b+1] = 0 */
        ja_e(a, ja_str_o(31, 8, 0));
        ja_e(a, ja_str_o(31, 8, 8));
        ja_e(a, ja_str_o(31, 8, 16));
        ja_e(a, ja_str_o(31, 8, 24));
        ja_b(a, "qxm_nxt");
        ja_label(a, "qxm_nz");
        ja_e(a, ja_fdiv_s(25, 24, 29));     /* s25 = scale = absmax / 127.0f */
        ja_e(a, ja_fdiv_s(26, 29, 24));     /* s26 = inv = 127.0f / absmax */
        ja_e(a, ja_lsl_i(10, 6, 2));
        ja_e(a, ja_str_s_r2(25, 2, 10));    /* act_sc[b] = scale */
        ja_e(a, ja_movz(11, 0, 0));         /* sum_lo = 0 (j=0..15) */
        ja_e(a, ja_movz(15, 0, 0));         /* sum_hi = 0 (j=16..31) */
        ja_e(a, ja_movz(9, 0, 0));          /* j = 0..31 */
        ja_e(a, ja_movz(13, 127, 0));
        ja_load_i64(a, 14, -127LL);
        ja_label(a, "qxm_q");
        ja_e(a, ja_lsl_i(10, 9, 2));
        ja_e(a, ja_ldr_s_r(27, 7, 10));
        ja_e(a, ja_fmul_s(27, 27, 26));
        ja_e(a, ja_fcvtns_ws(12, 27));
        ja_e(a, ja_sxtw(12, 12));
        ja_e(a, ja_cmp_r(12, 13)); ja_bcond(a, JA_LE, "qxm_lo");
        ja_e(a, ja_mov(12, 13));
        ja_label(a, "qxm_lo");
        ja_e(a, ja_cmp_r(12, 14)); ja_bcond(a, JA_GE, "qxm_st");
        ja_e(a, ja_mov(12, 14));
        ja_label(a, "qxm_st");
        ja_e(a, ja_strb_r(12, 8, 9));
        ja_e(a, ja_cmp_i(9, 16)); ja_bcond(a, JA_GE, "qxm_shi");
        ja_e(a, ja_add_r(11, 11, 12));
        ja_b(a, "qxm_snx");
        ja_label(a, "qxm_shi");
        ja_e(a, ja_add_r(15, 15, 12));
        ja_label(a, "qxm_snx");
        ja_e(a, ja_add_i(9, 9, 1));
        ja_e(a, ja_cmp_i(9, 32)); ja_bcond(a, JA_LT, "qxm_q");
        ja_e(a, ja_add_r(12, 11, 15));      /* sum32 = sum_lo + sum_hi */
        ja_e(a, ja_lsl_i(10, 6, 2));
        ja_e(a, ja_str_w_r(12, 3, 10));     /* act_sum[b] = sum32 */
        ja_e(a, ja_add_i_lsl12(10, 3, 1));  /* act_sum16 base = act_sum + 0x1000 */
        ja_e(a, ja_lsl_i(12, 6, 3));        /* b * 8 */
        ja_e(a, ja_add_r(10, 10, 12));
        ja_e(a, ja_str_w_o(11, 10, 0));     /* act_sum16[2b] */
        ja_e(a, ja_str_w_o(15, 10, 4));     /* act_sum16[2b+1] */
        ja_label(a, "qxm_nxt");
        ja_e(a, ja_add_i(6, 6, 1));
        ja_b(a, "qxm_blk");
        ja_label(a, "qxm_done");
        ja_e(a, JA_RET);

        /* x0=out_f32, x1=w_row, x2=act_i8, x3=act_sc_f32, x4=cols, x5=row_idx, x7=hwcap */
        ja_label(a, "jc_q8_0_row");
        ja_e(a, ja_lsr_i(6, 4, 5));         /* nb = cols / 32 */
        ja_e(a, ja_lsr_i(12, 7, 20));
        ja_e(a, ja_and_1(12, 12));          /* has_sdot */
        ja_e(a, ja_fmov_sw(24, 31));        /* s24 = 0.0f (acc) */
        ja_cbz(a, 6, "q8r_done");
        ja_label(a, "q8r_blk");
        ja_e(a, ja_ldr_h_o(25, 1, 0));      /* h25 = wsc_f16 */
        ja_e(a, ja_fcvts_h(25, 25));        /* s25 = (float)wsc_f16 */
        ja_e(a, ja_add_i(8, 1, 2));
        ja_e(a, ja_ldr_q(0, 8, 0));
        ja_e(a, ja_ldr_q(1, 8, 16));
        ja_e(a, ja_ldr_q(2, 2, 0));
        ja_e(a, ja_ldr_q(3, 2, 16));
        ja_cbz(a, 12, "q8r_v8");
        ja_e(a, ja_dup_4s_w(16, 31));
        ja_e(a, ja_sdot_4s(16, 0, 2));
        ja_e(a, ja_sdot_4s(16, 1, 3));
        ja_b(a, "q8r_red");
        ja_label(a, "q8r_v8");
        ja_e(a, ja_smull_8h(16, 0, 2));
        ja_e(a, ja_smull2_8h(17, 0, 2));
        ja_e(a, ja_saddlp_4s(18, 16));
        ja_e(a, ja_saddlp_4s(19, 17));
        ja_e(a, ja_add4s(16, 18, 19));
        ja_e(a, ja_smull_8h(17, 1, 3));
        ja_e(a, ja_smull2_8h(18, 1, 3));
        ja_e(a, ja_saddlp_4s(19, 17));
        ja_e(a, ja_saddlp_4s(20, 18));
        ja_e(a, ja_add4s(16, 16, 19));
        ja_e(a, ja_add4s(16, 16, 20));
        ja_label(a, "q8r_red");
        ja_e(a, ja_addv_4s(16, 16));
        ja_e(a, ja_umov_w_s(10, 16, 0));
        ja_e(a, ja_scvtf_sw(26, 10));       /* s26 = (float)(int32_t)dp */
        ja_e(a, ja_ldr_s_o(27, 3, 0));      /* s27 = act_sc[b] */
        ja_e(a, ja_fmul_s(25, 25, 27));
        ja_e(a, ja_fmul_s(25, 25, 26));
        ja_e(a, ja_fadd_s(24, 24, 25));
        ja_e(a, ja_add_i(1, 1, 34));
        ja_e(a, ja_add_i(2, 2, 32));
        ja_e(a, ja_add_i(3, 3, 4));
        ja_e(a, ja_sub_i(6, 6, 1));
        ja_cbnz(a, 6, "q8r_blk");
        ja_label(a, "q8r_done");
        ja_e(a, ja_lsl_i(11, 5, 2));
        ja_e(a, ja_str_s_r2(24, 0, 11));
        ja_e(a, JA_RET);

        /* x0=out_f32, x1=w_row, x2=x_f32, x4=cols, x5=row_idx (pure ARMv8.0 NEON FCVTL+FMLA) */
        ja_label(a, "jc_f16_row");
        ja_e(a, ja_lsr_i(6, 4, 3));         /* n8 = cols / 8 */
        ja_e(a, ja_dup_4s_w(24, 31));       /* v24.4s = 0 */
        ja_e(a, ja_dup_4s_w(25, 31));       /* v25.4s = 0 */
        ja_cbz(a, 6, "f16r_red");
        ja_label(a, "f16r_v8");
        ja_e(a, ja_ldr_q(0, 1, 0));         /* 8 x f16 */
        ja_e(a, ja_fcvtl_4s(1, 0));         /* lo 4 -> f32 */
        ja_e(a, ja_fcvtl2_4s(2, 0));        /* hi 4 -> f32 */
        ja_e(a, ja_ldr_q(3, 2, 0));         /* x[0..3] */
        ja_e(a, ja_ldr_q(4, 2, 16));        /* x[4..7] */
        ja_e(a, ja_fmla_4s(24, 1, 3));
        ja_e(a, ja_fmla_4s(25, 2, 4));
        ja_e(a, ja_add_i(1, 1, 16));
        ja_e(a, ja_add_i(2, 2, 32));
        ja_e(a, ja_sub_i(6, 6, 1));
        ja_cbnz(a, 6, "f16r_v8");
        ja_label(a, "f16r_red");
        ja_e(a, ja_fadd_4s(24, 24, 25));
        ja_e(a, ja_fmov_sw(26, 31));        /* s26 = acc = 0.0f */
        for (int ln = 0; ln < 4; ln++) {
            ja_e(a, ja_umov_w_s(10, 24, ln));
            ja_e(a, ja_fmov_sw(27, 10));
            ja_e(a, ja_fadd_s(26, 26, 27));
        }
        ja_e(a, ja_movz(10, 7, 0));
        ja_e(a, ja_and_r(6, 4, 10));
        ja_cbz(a, 6, "f16r_done");
        ja_label(a, "f16r_tl");
        ja_e(a, ja_ldr_h_o(27, 1, 0));
        ja_e(a, ja_fcvts_h(27, 27));
        ja_e(a, ja_ldr_s_o(28, 2, 0));
        ja_e(a, ja_fmul_s(27, 27, 28));
        ja_e(a, ja_fadd_s(26, 26, 27));
        ja_e(a, ja_add_i(1, 1, 2));
        ja_e(a, ja_add_i(2, 2, 4));
        ja_e(a, ja_sub_i(6, 6, 1));
        ja_cbnz(a, 6, "f16r_tl");
        ja_label(a, "f16r_done");
        ja_e(a, ja_lsl_i(11, 5, 2));
        ja_e(a, ja_str_s_r2(26, 0, 11));
        ja_e(a, JA_RET);

        /* x0=out_f32, x1=w_row, x2=act_i8 (or x_f32 if x6==0), x3=act_sc, x4=cols, x5=row_idx, x6=act_sum, x7=hwcap */
        ja_label(a, "jc_q4_k_row");
        ja_cbz(a, 6, "q4r_scl");
        ja_e(a, ja_lsr_i(17, 7, 20));
        ja_e(a, ja_and_1(17, 17));
        ja_cbz(a, 17, "q4v8_entry");
        /* Dedicated SDOT.4s hot path: hoisted has_sdot, branchless 3-word scale unpack,
         * 4-chunk unroll, 2 independent SDOT accumulators, d/dmin factored per 256-elem block. */
        ja_e(a, ja_movi_16b(14, 0x0FU));
        ja_e(a, ja_lsr_i(8, 4, 8));         /* nb = cols / 256 */
        ja_e(a, ja_fmov_sw(24, 31));        /* s24 = acc */
        ja_cbz(a, 8, "q4s_done");
        ja_label(a, "q4s_blk");
        ja_e(a, ja_ldr_h_o(25, 1, 0)); ja_e(a, ja_fcvts_h(25, 25)); /* s25 = d */
        ja_e(a, ja_ldr_h_o(26, 1, 2)); ja_e(a, ja_fcvts_h(26, 26)); /* s26 = dmin */
        /* Branchless unpack of scales[12] into 4 packed u32 words (x12=sc0..3, x13=m0..3, x14=sc4..7, x15=m4..7) */
        ja_e(a, ja_ldr_w_o(9,  1, 4));      /* w_lo  = scales[0..3] */
        ja_e(a, ja_ldr_w_o(10, 1, 8));      /* w_mid = scales[4..7] */
        ja_e(a, ja_ldr_w_o(11, 1, 12));     /* w_hi  = scales[8..11] */
        ja_e(a, ja_movz(16, 0x3F3F, 0)); ja_e(a, ja_movk(16, 0x3F3F, 1));
        ja_e(a, ja_and_r(12, 9, 16));       /* sc0..3 */
        ja_e(a, ja_and_r(13, 10, 16));      /* m0..3 */
        ja_e(a, ja_movz(16, 0x0F0F, 0)); ja_e(a, ja_movk(16, 0x0F0F, 1));
        ja_e(a, ja_movz(17, 0xC0C0, 0)); ja_e(a, ja_movk(17, 0xC0C0, 1));
        ja_e(a, ja_and_r(14, 11, 16));
        ja_e(a, ja_and_r(9,  9,  17)); ja_e(a, ja_lsr_i(9, 9, 2));
        ja_e(a, ja_orr_r(14, 14, 9));       /* sc4..7 */
        ja_e(a, ja_lsr_i(15, 11, 4)); ja_e(a, ja_and_r(15, 15, 16));
        ja_e(a, ja_and_r(10, 10, 17)); ja_e(a, ja_lsr_i(10, 10, 2));
        ja_e(a, ja_orr_r(15, 15, 10));      /* m4..7 */
        ja_e(a, ja_fmov_sw(22, 31));        /* s22 = bq */
        ja_e(a, ja_fmov_sw(23, 31));        /* s23 = bm */
        for (int ch = 0; ch < 4; ch++) {
            int scw = (ch < 2) ? 12 : 14;
            int mw  = (ch < 2) ? 13 : 15;
            int sh0 = (ch & 1) * 16;
            int sh1 = sh0 + 8;
            ja_e(a, ja_ldr_q(0, 1, (uint32_t)(16 + ch * 32)));
            ja_e(a, ja_ldr_q(1, 1, (uint32_t)(32 + ch * 32)));
            ja_e(a, ja_and_16b(2, 0, 14));
            ja_e(a, ja_and_16b(3, 1, 14));
            ja_e(a, ja_ushr_16b(4, 0, 4));
            ja_e(a, ja_ushr_16b(5, 1, 4));
            ja_e(a, ja_ldr_q(6, 2, (uint32_t)(ch * 64 + 0)));
            ja_e(a, ja_ldr_q(7, 2, (uint32_t)(ch * 64 + 16)));
            ja_e(a, ja_ldr_q(8, 2, (uint32_t)(ch * 64 + 32)));
            ja_e(a, ja_ldr_q(9, 2, (uint32_t)(ch * 64 + 48)));
            ja_e(a, ja_dup_4s_w(16, 31));
            ja_e(a, ja_dup_4s_w(17, 31));
            ja_e(a, ja_sdot_4s(16, 2, 6));
            ja_e(a, ja_sdot_4s(17, 4, 8));
            ja_e(a, ja_sdot_4s(16, 3, 7));
            ja_e(a, ja_sdot_4s(17, 5, 9));
            ja_e(a, ja_addv_4s(16, 16));
            ja_e(a, ja_addv_4s(17, 17));
            /* sub-block a */
            ja_e(a, ja_umov_w_s(9, 16, 0)); ja_e(a, ja_sxtw(9, 9));
            if (sh0) ja_e(a, ja_lsr_i(10, scw, sh0)); else ja_e(a, ja_mov(10, scw));
            ja_e(a, 0x92401D4AU); /* and x10, x10, #255 */
            ja_e(a, ja_mul(9, 9, 10));
            ja_e(a, ja_scvtf_sw(27, 9));
            ja_e(a, ja_ldr_s_o(28, 3, (uint32_t)(ch * 8 + 0)));
            ja_e(a, ja_fmul_s(27, 27, 28));
            ja_e(a, ja_fadd_s(22, 22, 27));
            ja_e(a, ja_ldr_w_o(9, 6, (uint32_t)(ch * 8 + 0))); ja_e(a, ja_sxtw(9, 9));
            if (sh0) ja_e(a, ja_lsr_i(10, mw, sh0)); else ja_e(a, ja_mov(10, mw));
            ja_e(a, 0x92401D4AU);
            ja_e(a, ja_mul(9, 9, 10));
            ja_e(a, ja_scvtf_sw(27, 9));
            ja_e(a, ja_fmul_s(27, 27, 28));
            ja_e(a, ja_fadd_s(23, 23, 27));
            /* sub-block b */
            ja_e(a, ja_umov_w_s(9, 17, 0)); ja_e(a, ja_sxtw(9, 9));
            ja_e(a, ja_lsr_i(10, scw, sh1));
            ja_e(a, 0x92401D4AU);
            ja_e(a, ja_mul(9, 9, 10));
            ja_e(a, ja_scvtf_sw(27, 9));
            ja_e(a, ja_ldr_s_o(28, 3, (uint32_t)(ch * 8 + 4)));
            ja_e(a, ja_fmul_s(27, 27, 28));
            ja_e(a, ja_fadd_s(22, 22, 27));
            ja_e(a, ja_ldr_w_o(9, 6, (uint32_t)(ch * 8 + 4))); ja_e(a, ja_sxtw(9, 9));
            ja_e(a, ja_lsr_i(10, mw, sh1));
            ja_e(a, 0x92401D4AU);
            ja_e(a, ja_mul(9, 9, 10));
            ja_e(a, ja_scvtf_sw(27, 9));
            ja_e(a, ja_fmul_s(27, 27, 28));
            ja_e(a, ja_fadd_s(23, 23, 27));
        }
        ja_e(a, ja_fmul_s(22, 22, 25));
        ja_e(a, ja_fmul_s(23, 23, 26));
        ja_e(a, ja_fsub_s(22, 22, 23));
        ja_e(a, ja_fadd_s(24, 24, 22));
        ja_e(a, ja_add_i(1, 1, 144));
        ja_e(a, ja_add_i(2, 2, 256));
        ja_e(a, ja_add_i(3, 3, 32));
        ja_e(a, ja_add_i(6, 6, 32));
        ja_e(a, ja_sub_i(8, 8, 1));
        ja_cbnz(a, 8, "q4s_blk");
        ja_label(a, "q4s_done");
        ja_e(a, ja_lsl_i(11, 5, 2));
        ja_e(a, ja_str_s_r2(24, 0, 11));
        ja_e(a, JA_RET);

        /* ARMv8.0 fallback (SMULL) for Q4_K — exact same float reduction order as q4s_blk */
        ja_label(a, "q4v8_entry");
        ja_e(a, ja_movi_16b(14, 0x0FU));
        ja_e(a, ja_lsr_i(8, 4, 8));
        ja_e(a, ja_fmov_sw(24, 31));
        ja_cbz(a, 8, "q4v_done");
        ja_label(a, "q4v_blk");
        ja_e(a, ja_ldr_h_o(25, 1, 0)); ja_e(a, ja_fcvts_h(25, 25));
        ja_e(a, ja_ldr_h_o(26, 1, 2)); ja_e(a, ja_fcvts_h(26, 26));
        ja_e(a, ja_ldr_w_o(9,  1, 4));
        ja_e(a, ja_ldr_w_o(10, 1, 8));
        ja_e(a, ja_ldr_w_o(11, 1, 12));
        ja_e(a, ja_movz(16, 0x3F3F, 0)); ja_e(a, ja_movk(16, 0x3F3F, 1));
        ja_e(a, ja_and_r(12, 9, 16));
        ja_e(a, ja_and_r(13, 10, 16));
        ja_e(a, ja_movz(16, 0x0F0F, 0)); ja_e(a, ja_movk(16, 0x0F0F, 1));
        ja_e(a, ja_movz(17, 0xC0C0, 0)); ja_e(a, ja_movk(17, 0xC0C0, 1));
        ja_e(a, ja_and_r(14, 11, 16));
        ja_e(a, ja_and_r(9,  9,  17)); ja_e(a, ja_lsr_i(9, 9, 2)); ja_e(a, ja_orr_r(14, 14, 9));
        ja_e(a, ja_lsr_i(15, 11, 4)); ja_e(a, ja_and_r(15, 15, 16));
        ja_e(a, ja_and_r(10, 10, 17)); ja_e(a, ja_lsr_i(10, 10, 2)); ja_e(a, ja_orr_r(15, 15, 10));
        ja_e(a, ja_fmov_sw(22, 31));
        ja_e(a, ja_fmov_sw(23, 31));
        for (int ch = 0; ch < 4; ch++) {
            int scw = (ch < 2) ? 12 : 14;
            int mw  = (ch < 2) ? 13 : 15;
            int sh0 = (ch & 1) * 16;
            int sh1 = sh0 + 8;
            ja_e(a, ja_ldr_q(0, 1, (uint32_t)(16 + ch * 32)));
            ja_e(a, ja_ldr_q(1, 1, (uint32_t)(32 + ch * 32)));
            ja_e(a, ja_and_16b(2, 0, 14));
            ja_e(a, ja_and_16b(3, 1, 14));
            ja_e(a, ja_ushr_16b(4, 0, 4));
            ja_e(a, ja_ushr_16b(5, 1, 4));
            ja_e(a, ja_ldr_q(6, 2, (uint32_t)(ch * 64 + 0)));
            ja_e(a, ja_ldr_q(7, 2, (uint32_t)(ch * 64 + 16)));
            ja_e(a, ja_ldr_q(8, 2, (uint32_t)(ch * 64 + 32)));
            ja_e(a, ja_ldr_q(9, 2, (uint32_t)(ch * 64 + 48)));
            ja_e(a, ja_smull_8h(16, 2, 6)); ja_e(a, ja_smull2_8h(18, 2, 6));
            ja_e(a, ja_saddlp_4s(16, 16)); ja_e(a, ja_saddlp_4s(18, 18)); ja_e(a, ja_add4s(16, 16, 18));
            ja_e(a, ja_smull_8h(18, 3, 7)); ja_e(a, ja_smull2_8h(19, 3, 7));
            ja_e(a, ja_saddlp_4s(18, 18)); ja_e(a, ja_saddlp_4s(19, 19)); ja_e(a, ja_add4s(18, 18, 19));
            ja_e(a, ja_add4s(16, 16, 18)); ja_e(a, ja_addv_4s(16, 16));
            ja_e(a, ja_smull_8h(17, 4, 8)); ja_e(a, ja_smull2_8h(18, 4, 8));
            ja_e(a, ja_saddlp_4s(17, 17)); ja_e(a, ja_saddlp_4s(18, 18)); ja_e(a, ja_add4s(17, 17, 18));
            ja_e(a, ja_smull_8h(18, 5, 9)); ja_e(a, ja_smull2_8h(19, 5, 9));
            ja_e(a, ja_saddlp_4s(18, 18)); ja_e(a, ja_saddlp_4s(19, 19)); ja_e(a, ja_add4s(18, 18, 19));
            ja_e(a, ja_add4s(17, 17, 18)); ja_e(a, ja_addv_4s(17, 17));
            ja_e(a, ja_umov_w_s(9, 16, 0)); ja_e(a, ja_sxtw(9, 9));
            if (sh0) ja_e(a, ja_lsr_i(10, scw, sh0)); else ja_e(a, ja_mov(10, scw));
            ja_e(a, 0x92401D4AU); ja_e(a, ja_mul(9, 9, 10));
            ja_e(a, ja_scvtf_sw(27, 9)); ja_e(a, ja_ldr_s_o(28, 3, (uint32_t)(ch * 8 + 0)));
            ja_e(a, ja_fmul_s(27, 27, 28)); ja_e(a, ja_fadd_s(22, 22, 27));
            ja_e(a, ja_ldr_w_o(9, 6, (uint32_t)(ch * 8 + 0))); ja_e(a, ja_sxtw(9, 9));
            if (sh0) ja_e(a, ja_lsr_i(10, mw, sh0)); else ja_e(a, ja_mov(10, mw));
            ja_e(a, 0x92401D4AU); ja_e(a, ja_mul(9, 9, 10));
            ja_e(a, ja_scvtf_sw(27, 9)); ja_e(a, ja_fmul_s(27, 27, 28)); ja_e(a, ja_fadd_s(23, 23, 27));
            ja_e(a, ja_umov_w_s(9, 17, 0)); ja_e(a, ja_sxtw(9, 9));
            ja_e(a, ja_lsr_i(10, scw, sh1)); ja_e(a, 0x92401D4AU); ja_e(a, ja_mul(9, 9, 10));
            ja_e(a, ja_scvtf_sw(27, 9)); ja_e(a, ja_ldr_s_o(28, 3, (uint32_t)(ch * 8 + 4)));
            ja_e(a, ja_fmul_s(27, 27, 28)); ja_e(a, ja_fadd_s(22, 22, 27));
            ja_e(a, ja_ldr_w_o(9, 6, (uint32_t)(ch * 8 + 4))); ja_e(a, ja_sxtw(9, 9));
            ja_e(a, ja_lsr_i(10, mw, sh1)); ja_e(a, 0x92401D4AU); ja_e(a, ja_mul(9, 9, 10));
            ja_e(a, ja_scvtf_sw(27, 9)); ja_e(a, ja_fmul_s(27, 27, 28)); ja_e(a, ja_fadd_s(23, 23, 27));
        }
        ja_e(a, ja_fmul_s(22, 22, 25));
        ja_e(a, ja_fmul_s(23, 23, 26));
        ja_e(a, ja_fsub_s(22, 22, 23));
        ja_e(a, ja_fadd_s(24, 24, 22));
        ja_e(a, ja_add_i(1, 1, 144));
        ja_e(a, ja_add_i(2, 2, 256));
        ja_e(a, ja_add_i(3, 3, 32));
        ja_e(a, ja_add_i(6, 6, 32));
        ja_e(a, ja_sub_i(8, 8, 1));
        ja_cbnz(a, 8, "q4v_blk");
        ja_label(a, "q4v_done");
        ja_e(a, ja_lsl_i(11, 5, 2));
        ja_e(a, ja_str_s_r2(24, 0, 11));
        ja_e(a, JA_RET);

        /* 4-row SDOT.4s Q4_K kernel: 4-lane NEON-transposed (ADDP.4S -> MUL.4S -> SCVTF.4S -> FMUL/FADD.4S),
         * zero ADDV/UMOV/SXTW, d/dmin loaded once per block, bit-exact with q4s_blk/q4v8_entry.
         * x0=out, x1=w0, x2=act_i8, x3=act_sc, x4=cols, x5=row0, x6=act_sum, x7=rb */
        ja_label(a, "jc_q4_k_4row");
        ja_e(a, ja_sub_i(31, 31, 112));
        ja_e(a, ja_stp_x(19, 20, 31, 0));
        ja_e(a, ja_stp_x(21, 22, 31, 16));
        ja_e(a, ja_stp_x(23, 24, 31, 32));
        ja_e(a, ja_mov(19, 1));
        ja_e(a, ja_add_r(20, 19, 7));
        ja_e(a, ja_add_r(21, 20, 7));
        ja_e(a, ja_add_r(22, 21, 7));
        ja_e(a, ja_lsr_i(23, 4, 8));        /* nb = cols / 256 */
        ja_e(a, ja_mov(24, 6));             /* act_sum */
        ja_e(a, ja_movi_16b(27, 0x0FU));
        ja_e(a, ja_movi_16b(24, 0));        /* v24.4s = [acc0, acc1, acc2, acc3] */
        ja_cbz(a, 23, "q4f_done");
        ja_label(a, "q4f_blk");
        /* Pre-decode scales[12] for all 4 rows into [sp+48..sp+111] (16 B/row) */
        ja_e(a, ja_movz(16, 0x3F3F, 0)); ja_e(a, ja_movk(16, 0x3F3F, 1));
        ja_e(a, ja_movz(17, 0x0F0F, 0)); ja_e(a, ja_movk(17, 0x0F0F, 1));
        ja_e(a, ja_movz(8,  0xC0C0, 0)); ja_e(a, ja_movk(8,  0xC0C0, 1));
        for (int r = 0; r < 4; r++) {
            int wr = 19 + r;
            uint32_t off = (uint32_t)(48 + r * 16);
            ja_e(a, ja_ldr_w_o(9,  wr, 4));
            ja_e(a, ja_ldr_w_o(10, wr, 8));
            ja_e(a, ja_ldr_w_o(11, wr, 12));
            ja_e(a, ja_and_r(12, 9, 16));
            ja_e(a, ja_str_w_o(12, 31, off + 0));   /* sc0..3 */
            ja_e(a, ja_and_r(13, 10, 16));
            ja_e(a, ja_str_w_o(13, 31, off + 4));   /* m0..3 */
            ja_e(a, ja_and_r(14, 11, 17));
            ja_e(a, ja_lsr_i(15, 11, 4)); ja_e(a, ja_and_r(15, 15, 17));
            ja_e(a, ja_and_r(9, 9, 8));   ja_e(a, ja_lsr_i(9, 9, 2));   ja_e(a, ja_orr_r(14, 14, 9));
            ja_e(a, ja_and_r(10, 10, 8)); ja_e(a, ja_lsr_i(10, 10, 2)); ja_e(a, ja_orr_r(15, 15, 10));
            ja_e(a, ja_str_w_o(14, 31, off + 8));   /* sc4..7 */
            ja_e(a, ja_str_w_o(15, 31, off + 12));  /* m4..7 */
            /* Pack d (v25.4s) and dmin (v26.4s) ONCE per 256-elem block */
            ja_e(a, ja_ldr_h_o(28, wr, 0)); ja_e(a, ja_fcvts_h(28, 28)); ja_e(a, ja_ins_s_s(25, 28, r, 0));
            ja_e(a, ja_ldr_h_o(28, wr, 2)); ja_e(a, ja_fcvts_h(28, 28)); ja_e(a, ja_ins_s_s(26, 28, r, 0));
        }
        ja_e(a, ja_movi_16b(22, 0));        /* v22.4s = bq */
        ja_e(a, ja_movi_16b(23, 0));        /* v23.4s = bm */
        for (int ch = 0; ch < 4; ch++) {
            uint32_t qoff = (uint32_t)(16 + ch * 32);
            int sh0 = (ch & 1) * 16;
            int sh1 = sh0 + 8;
            uint32_t wsc_off = (ch < 2) ? 0U : 8U;
            /* Load act_i8[64] ONCE for all 4 rows */
            ja_e(a, ja_ldr_q(0, 2, (uint32_t)(ch * 64 + 0)));
            ja_e(a, ja_ldr_q(1, 2, (uint32_t)(ch * 64 + 16)));
            ja_e(a, ja_ldr_q(2, 2, (uint32_t)(ch * 64 + 32)));
            ja_e(a, ja_ldr_q(3, 2, (uint32_t)(ch * 64 + 48)));
            /* 8 independent SDOT accumulators: v8..v15 */
            for (int r = 0; r < 4; r++) {
                int wr = 19 + r;
                ja_e(a, ja_ldr_q(4, wr, qoff));
                ja_e(a, ja_ldr_q(5, wr, qoff + 16));
                ja_e(a, ja_and_16b(6, 4, 27));
                ja_e(a, ja_and_16b(7, 5, 27));
                ja_e(a, ja_ushr_16b(4, 4, 4));
                ja_e(a, ja_ushr_16b(5, 5, 4));
                ja_e(a, ja_dup_4s_w(8 + r * 2, 31));
                ja_e(a, ja_dup_4s_w(9 + r * 2, 31));
                ja_e(a, ja_sdot_4s(8 + r * 2, 6, 0));
                ja_e(a, ja_sdot_4s(9 + r * 2, 4, 2));
                ja_e(a, ja_sdot_4s(8 + r * 2, 7, 1));
                ja_e(a, ja_sdot_4s(9 + r * 2, 5, 3));
            }
            /* Transpose to 4-row vectors: v16=dots_a, v17=dots_b */
            ja_e(a, ja_addp_4s(16, 8, 10));
            ja_e(a, ja_addp_4s(17, 12, 14));
            ja_e(a, ja_addp_4s(16, 16, 17));
            ja_e(a, ja_addp_4s(17, 9, 11));
            ja_e(a, ja_addp_4s(18, 13, 15));
            ja_e(a, ja_addp_4s(17, 17, 18));
            /* Pack sc_a(v18), m_a(v19), sc_b(v20), m_b(v21) */
            for (int r = 0; r < 4; r++) {
                uint32_t boff = (uint32_t)(48 + r * 16) + wsc_off;
                ja_e(a, ja_ldr_w_o(14, 31, boff + 0));
                ja_e(a, ja_ldr_w_o(15, 31, boff + 4));
                if (sh0) ja_e(a, ja_lsr_i(10, 14, sh0)); else ja_e(a, ja_mov(10, 14));
                ja_e(a, 0x92401D4AU); ja_e(a, ja_ins_s_w(18, 10, r));
                if (sh0) ja_e(a, ja_lsr_i(10, 15, sh0)); else ja_e(a, ja_mov(10, 15));
                ja_e(a, 0x92401D4AU); ja_e(a, ja_ins_s_w(19, 10, r));
                ja_e(a, ja_lsr_i(10, 14, sh1)); ja_e(a, 0x92401D4AU); ja_e(a, ja_ins_s_w(20, 10, r));
                ja_e(a, ja_lsr_i(10, 15, sh1)); ja_e(a, 0x92401D4AU); ja_e(a, ja_ins_s_w(21, 10, r));
            }
            /* sub-block a */
            ja_e(a, ja_mul_4s(16, 16, 18)); ja_e(a, ja_scvtf_4s(16, 16));
            ja_e(a, ja_ldr_s_o(28, 3, (uint32_t)(ch * 8 + 0))); ja_e(a, ja_dup_4s_s0(28, 28));
            ja_e(a, ja_fmul_4s(16, 16, 28)); ja_e(a, ja_fadd_4s(22, 22, 16));
            ja_e(a, ja_ldr_w_o(12, 24, (uint32_t)(ch * 8 + 0))); ja_e(a, ja_dup_4s_w(29, 12));
            ja_e(a, ja_mul_4s(19, 19, 29)); ja_e(a, ja_scvtf_4s(19, 19));
            ja_e(a, ja_fmul_4s(19, 19, 28)); ja_e(a, ja_fadd_4s(23, 23, 19));
            /* sub-block b */
            ja_e(a, ja_mul_4s(17, 17, 20)); ja_e(a, ja_scvtf_4s(17, 17));
            ja_e(a, ja_ldr_s_o(28, 3, (uint32_t)(ch * 8 + 4))); ja_e(a, ja_dup_4s_s0(28, 28));
            ja_e(a, ja_fmul_4s(17, 17, 28)); ja_e(a, ja_fadd_4s(22, 22, 17));
            ja_e(a, ja_ldr_w_o(12, 24, (uint32_t)(ch * 8 + 4))); ja_e(a, ja_dup_4s_w(29, 12));
            ja_e(a, ja_mul_4s(21, 21, 29)); ja_e(a, ja_scvtf_4s(21, 21));
            ja_e(a, ja_fmul_4s(21, 21, 28)); ja_e(a, ja_fadd_4s(23, 23, 21));
        }
        ja_e(a, ja_fmul_4s(22, 22, 25));
        ja_e(a, ja_fmul_4s(23, 23, 26));
        ja_e(a, ja_fsub_4s(22, 22, 23));
        ja_e(a, ja_fadd_4s(24, 24, 22));
        ja_e(a, ja_add_i(19, 19, 144));
        ja_e(a, ja_add_i(20, 20, 144));
        ja_e(a, ja_add_i(21, 21, 144));
        ja_e(a, ja_add_i(22, 22, 144));
        ja_e(a, ja_add_i(2, 2, 256));
        ja_e(a, ja_add_i(3, 3, 32));
        ja_e(a, ja_add_i(24, 24, 32));
        ja_e(a, ja_sub_i(23, 23, 1));
        ja_cbnz(a, 23, "q4f_blk");
        ja_label(a, "q4f_done");
        ja_e(a, ja_lsl_i(11, 5, 2));
        ja_e(a, ja_add_r(11, 0, 11));
        ja_e(a, ja_str_q(24, 11, 0));
        ja_e(a, ja_ldp_x(23, 24, 31, 32));
        ja_e(a, ja_ldp_x(21, 22, 31, 16));
        ja_e(a, ja_ldp_x(19, 20, 31, 0));
        ja_e(a, ja_add_i(31, 31, 112));
        ja_e(a, JA_RET);

        /* Scalar fallback for Q4_K when cols > 32768 (x6 == 0, x2 = x_f32) */
        ja_label(a, "q4r_scl");
        ja_e(a, ja_lsr_i(6, 4, 8));
        ja_e(a, ja_fmov_sw(0, 31));
        ja_cbz(a, 6, "q4r_done");
        ja_label(a, "q4r_blk");
        ja_e(a, ja_ldr_h_o(1, 1, 0));
        ja_e(a, ja_fcvts_h(1, 1));
        ja_e(a, ja_ldr_h_o(2, 1, 2));
        ja_e(a, ja_fcvts_h(2, 2));
        ja_e(a, ja_add_i(7, 1, 4));
        ja_e(a, ja_add_i(8, 1, 16));
        ja_e(a, ja_movz(9, 0, 0));
        ja_label(a, "q4r_ch");
        ja_e(a, ja_cmp_i(9, 4)); ja_bcond(a, JA_GE, "q4r_hi");
        ja_e(a, ja_ldrb_r(12, 7, 9)); ja_e(a, 0x9240158CU);
        ja_e(a, ja_add_i(10, 9, 4)); ja_e(a, ja_ldrb_r(13, 7, 10)); ja_e(a, 0x924015ADU);
        ja_e(a, ja_add_i(10, 9, 1)); ja_e(a, ja_ldrb_r(14, 7, 10)); ja_e(a, 0x924015CEU);
        ja_e(a, ja_add_i(10, 9, 5)); ja_e(a, ja_ldrb_r(15, 7, 10)); ja_e(a, 0x924015EFU);
        ja_b(a, "q4r_sc_ok");
        ja_label(a, "q4r_hi");
        ja_e(a, ja_add_i(10, 9, 4)); ja_e(a, ja_ldrb_r(11, 7, 10)); ja_e(a, 0x92400D6CU);
        ja_e(a, ja_sub_i(10, 9, 4)); ja_e(a, ja_ldrb_r(16, 7, 10)); ja_e(a, ja_lsr_i(16, 16, 6)); ja_e(a, ja_lsl_i(16, 16, 4)); ja_e(a, ja_orr_r(12, 12, 16));
        ja_e(a, ja_lsr_i(13, 11, 4)); ja_e(a, ja_ldrb_r(16, 7, 9)); ja_e(a, ja_lsr_i(16, 16, 6)); ja_e(a, ja_lsl_i(16, 16, 4)); ja_e(a, ja_orr_r(13, 13, 16));
        ja_e(a, ja_add_i(10, 9, 5)); ja_e(a, ja_ldrb_r(11, 7, 10)); ja_e(a, 0x92400D6EU);
        ja_e(a, ja_sub_i(10, 9, 3)); ja_e(a, ja_ldrb_r(16, 7, 10)); ja_e(a, ja_lsr_i(16, 16, 6)); ja_e(a, ja_lsl_i(16, 16, 4)); ja_e(a, ja_orr_r(14, 14, 16));
        ja_e(a, ja_lsr_i(15, 11, 4)); ja_e(a, ja_add_i(10, 9, 1)); ja_e(a, ja_ldrb_r(16, 7, 10)); ja_e(a, ja_lsr_i(16, 16, 6)); ja_e(a, ja_lsl_i(16, 16, 4)); ja_e(a, ja_orr_r(15, 15, 16));
        ja_label(a, "q4r_sc_ok");
        ja_e(a, ja_scvtf_sw(3, 12)); ja_e(a, ja_fmul_s(3, 1, 3));
        ja_e(a, ja_scvtf_sw(4, 13)); ja_e(a, ja_fmul_s(4, 2, 4));
        ja_e(a, ja_scvtf_sw(5, 14)); ja_e(a, ja_fmul_s(5, 1, 5));
        ja_e(a, ja_scvtf_sw(6, 15)); ja_e(a, ja_fmul_s(6, 2, 6));
        ja_e(a, ja_movz(10, 0, 0));
        ja_label(a, "q4r_l");
        ja_e(a, ja_ldrb_r(11, 8, 10));
        ja_e(a, 0x92400D6CU); ja_e(a, ja_lsr_i(13, 11, 4));
        ja_e(a, ja_scvtf_sw(7, 12)); ja_e(a, ja_fmul_s(7, 3, 7)); ja_e(a, ja_fsub_s(7, 7, 4));
        ja_e(a, ja_lsl_i(16, 10, 2)); ja_e(a, ja_ldr_s_r(16, 2, 16)); ja_e(a, ja_fmul_s(7, 7, 16)); ja_e(a, ja_fadd_s(0, 0, 7));
        ja_e(a, ja_scvtf_sw(7, 13)); ja_e(a, ja_fmul_s(7, 5, 7)); ja_e(a, ja_fsub_s(7, 7, 6));
        ja_e(a, ja_add_i(16, 10, 32)); ja_e(a, ja_lsl_i(16, 16, 2)); ja_e(a, ja_ldr_s_r(16, 2, 16)); ja_e(a, ja_fmul_s(7, 7, 16)); ja_e(a, ja_fadd_s(0, 0, 7));
        ja_e(a, ja_add_i(10, 10, 1)); ja_e(a, ja_cmp_i(10, 32)); ja_bcond(a, JA_LT, "q4r_l");
        ja_e(a, ja_add_i(8, 8, 32)); ja_e(a, ja_add_i(2, 2, 256));
        ja_e(a, ja_add_i(9, 9, 2)); ja_e(a, ja_cmp_i(9, 8)); ja_bcond(a, JA_LT, "q4r_ch");
        ja_e(a, ja_add_i(1, 1, 144)); ja_e(a, ja_sub_i(6, 6, 1)); ja_cbnz(a, 6, "q4r_blk");
        ja_label(a, "q4r_done");
        ja_e(a, ja_lsl_i(11, 5, 2));
        ja_e(a, ja_str_s_r2(0, 0, 11));
        ja_e(a, JA_RET);

        /* x0=out_f32, x1=w_row, x2=act_i8 (or x_f32 if x6==0), x3=act_sc, x4=cols, x5=row_idx, x6=act_sum, x7=hwcap */
        ja_label(a, "jc_q5_0_row");
        ja_cbz(a, 6, "q5r_scl");
        ja_e(a, ja_lsr_i(14, 7, 20));
        ja_e(a, ja_and_1(14, 14));
        ja_cbz(a, 14, "q5v8_entry");
        ja_e(a, ja_lsr_i(9, 4, 5));
        ja_e(a, ja_movi_16b(14, 0x0FU));
        ja_load_u64(a, 16, 0x8040201008040201ULL);
        ja_e(a, ja_dup_2d_x(15, 16));
        ja_e(a, ja_movi_16b(16, 0x10U));
        ja_e(a, ja_fmov_sw(24, 31));
        ja_cbz(a, 9, "q5s_done");
        ja_label(a, "q5s_blk");
        ja_e(a, ja_ldr_h_o(25, 1, 0)); ja_e(a, ja_fcvts_h(25, 25));
        ja_e(a, ja_movz(15, 2, 0)); ja_e(a, ja_ldr_w_r_s(8, 1, 15));
        ja_e(a, ja_add_i(10, 1, 6)); ja_e(a, ja_ldr_q(0, 10, 0));
        ja_e(a, ja_and_16b(1, 0, 14));
        ja_e(a, ja_ushr_16b(2, 0, 4));
        ja_e(a, ja_lsr_i(12, 8, 8));
        ja_e(a, ja_dup_16b_w(8, 8)); ja_e(a, ja_dup_16b_w(9, 12));
        ja_e(a, ja_ext_16b(8, 8, 9, 8));
        ja_e(a, ja_cmtst_16b(8, 8, 15)); ja_e(a, ja_and_16b(8, 8, 16));
        ja_e(a, ja_orr_16b(1, 1, 8)); ja_e(a, ja_sub_16b(1, 1, 16));
        ja_e(a, ja_lsr_i(12, 8, 16)); ja_e(a, ja_lsr_i(13, 8, 24));
        ja_e(a, ja_dup_16b_w(8, 12)); ja_e(a, ja_dup_16b_w(9, 13));
        ja_e(a, ja_ext_16b(8, 8, 9, 8));
        ja_e(a, ja_cmtst_16b(8, 8, 15)); ja_e(a, ja_and_16b(8, 8, 16));
        ja_e(a, ja_orr_16b(2, 2, 8)); ja_e(a, ja_sub_16b(2, 2, 16));
        ja_e(a, ja_ldr_q(6, 2, 0)); ja_e(a, ja_ldr_q(7, 2, 16));
        ja_e(a, ja_dup_4s_w(17, 31));
        ja_e(a, ja_sdot_4s(17, 1, 6));
        ja_e(a, ja_sdot_4s(17, 2, 7));
        ja_e(a, ja_addv_4s(17, 17));
        ja_e(a, ja_umov_w_s(10, 17, 0));
        ja_e(a, ja_scvtf_sw(26, 10));
        ja_e(a, ja_ldr_s_o(27, 3, 0));
        ja_e(a, ja_fmul_s(26, 26, 25));
        ja_e(a, ja_fmul_s(26, 26, 27));
        ja_e(a, ja_fadd_s(24, 24, 26));
        ja_e(a, ja_add_i(1, 1, 22));
        ja_e(a, ja_add_i(2, 2, 32));
        ja_e(a, ja_add_i(3, 3, 4));
        ja_e(a, ja_sub_i(9, 9, 1));
        ja_cbnz(a, 9, "q5s_blk");
        ja_label(a, "q5s_done");
        ja_e(a, ja_lsl_i(11, 5, 2));
        ja_e(a, ja_str_s_r2(24, 0, 11));
        ja_e(a, JA_RET);

        /* ARMv8.0 fallback (SMULL) for Q5_0 */
        ja_label(a, "q5v8_entry");
        ja_e(a, ja_lsr_i(9, 4, 5));
        ja_e(a, ja_movi_16b(14, 0x0FU));
        ja_load_u64(a, 16, 0x8040201008040201ULL);
        ja_e(a, ja_dup_2d_x(15, 16));
        ja_e(a, ja_movi_16b(16, 0x10U));
        ja_e(a, ja_fmov_sw(24, 31));
        ja_cbz(a, 9, "q5v_done");
        ja_label(a, "q5v_blk");
        ja_e(a, ja_ldr_h_o(25, 1, 0)); ja_e(a, ja_fcvts_h(25, 25));
        ja_e(a, ja_movz(15, 2, 0)); ja_e(a, ja_ldr_w_r_s(8, 1, 15));
        ja_e(a, ja_add_i(10, 1, 6)); ja_e(a, ja_ldr_q(0, 10, 0));
        ja_e(a, ja_and_16b(1, 0, 14));
        ja_e(a, ja_ushr_16b(2, 0, 4));
        ja_e(a, ja_lsr_i(12, 8, 8));
        ja_e(a, ja_dup_16b_w(8, 8)); ja_e(a, ja_dup_16b_w(9, 12));
        ja_e(a, ja_ext_16b(8, 8, 9, 8));
        ja_e(a, ja_cmtst_16b(8, 8, 15)); ja_e(a, ja_and_16b(8, 8, 16));
        ja_e(a, ja_orr_16b(1, 1, 8)); ja_e(a, ja_sub_16b(1, 1, 16));
        ja_e(a, ja_lsr_i(12, 8, 16)); ja_e(a, ja_lsr_i(13, 8, 24));
        ja_e(a, ja_dup_16b_w(8, 12)); ja_e(a, ja_dup_16b_w(9, 13));
        ja_e(a, ja_ext_16b(8, 8, 9, 8));
        ja_e(a, ja_cmtst_16b(8, 8, 15)); ja_e(a, ja_and_16b(8, 8, 16));
        ja_e(a, ja_orr_16b(2, 2, 8)); ja_e(a, ja_sub_16b(2, 2, 16));
        ja_e(a, ja_ldr_q(6, 2, 0)); ja_e(a, ja_ldr_q(7, 2, 16));
        ja_e(a, ja_smull_8h(17, 1, 6));
        ja_e(a, ja_smull2_8h(18, 1, 6));
        ja_e(a, ja_saddlp_4s(19, 17));
        ja_e(a, ja_saddlp_4s(20, 18));
        ja_e(a, ja_add4s(17, 19, 20));
        ja_e(a, ja_smull_8h(18, 2, 7));
        ja_e(a, ja_smull2_8h(19, 2, 7));
        ja_e(a, ja_saddlp_4s(20, 18));
        ja_e(a, ja_saddlp_4s(21, 19));
        ja_e(a, ja_add4s(17, 17, 20));
        ja_e(a, ja_add4s(17, 17, 21));
        ja_e(a, ja_addv_4s(17, 17));
        ja_e(a, ja_umov_w_s(10, 17, 0));
        ja_e(a, ja_scvtf_sw(26, 10));
        ja_e(a, ja_ldr_s_o(27, 3, 0));
        ja_e(a, ja_fmul_s(26, 26, 25));
        ja_e(a, ja_fmul_s(26, 26, 27));
        ja_e(a, ja_fadd_s(24, 24, 26));
        ja_e(a, ja_add_i(1, 1, 22));
        ja_e(a, ja_add_i(2, 2, 32));
        ja_e(a, ja_add_i(3, 3, 4));
        ja_e(a, ja_sub_i(9, 9, 1));
        ja_cbnz(a, 9, "q5v_blk");
        ja_label(a, "q5v_done");
        ja_e(a, ja_lsl_i(11, 5, 2));
        ja_e(a, ja_str_s_r2(24, 0, 11));
        ja_e(a, JA_RET);

        /* 4-row SDOT.4s Q5_0 kernel: 4-lane NEON-transposed (ADDP.4S -> SCVTF.4S -> FMUL/FADD.4S),
         * bit-exact with q5s_blk/q5v8_entry. */
        ja_label(a, "jc_q5_0_4row");
        ja_e(a, ja_sub_i(31, 31, 48));
        ja_e(a, ja_stp_x(19, 20, 31, 0));
        ja_e(a, ja_stp_x(21, 22, 31, 16));
        ja_e(a, ja_str_o(23, 31, 32));
        ja_e(a, ja_mov(19, 1));
        ja_e(a, ja_add_r(20, 19, 7));
        ja_e(a, ja_add_r(21, 20, 7));
        ja_e(a, ja_add_r(22, 21, 7));
        ja_e(a, ja_lsr_i(23, 4, 5));
        ja_e(a, ja_movi_16b(14, 0x0FU));
        ja_load_u64(a, 16, 0x8040201008040201ULL);
        ja_e(a, ja_dup_2d_x(15, 16));
        ja_e(a, ja_movi_16b(16, 0x10U));
        ja_e(a, ja_movz(15, 2, 0));
        ja_e(a, ja_movi_16b(24, 0));
        ja_cbz(a, 23, "q5f_done");
        ja_label(a, "q5f_blk");
        ja_e(a, ja_ldr_q(6, 2, 0));
        ja_e(a, ja_ldr_q(7, 2, 16));
        for (int r = 0; r < 4; r++) {
            int wr = 19 + r;
            ja_e(a, ja_ldr_w_r_s(8, wr, 15));
            ja_e(a, ja_add_i(10, wr, 6)); ja_e(a, ja_ldr_q(0, 10, 0));
            ja_e(a, ja_and_16b(1, 0, 14));
            ja_e(a, ja_ushr_16b(2, 0, 4));
            ja_e(a, ja_lsr_i(12, 8, 8));
            ja_e(a, ja_dup_16b_w(8, 8)); ja_e(a, ja_dup_16b_w(9, 12));
            ja_e(a, ja_ext_16b(8, 8, 9, 8));
            ja_e(a, ja_cmtst_16b(8, 8, 15)); ja_e(a, ja_and_16b(8, 8, 16));
            ja_e(a, ja_orr_16b(1, 1, 8)); ja_e(a, ja_sub_16b(1, 1, 16));
            ja_e(a, ja_lsr_i(12, 8, 16)); ja_e(a, ja_lsr_i(13, 8, 24));
            ja_e(a, ja_dup_16b_w(8, 12)); ja_e(a, ja_dup_16b_w(9, 13));
            ja_e(a, ja_ext_16b(8, 8, 9, 8));
            ja_e(a, ja_cmtst_16b(8, 8, 15)); ja_e(a, ja_and_16b(8, 8, 16));
            ja_e(a, ja_orr_16b(2, 2, 8)); ja_e(a, ja_sub_16b(2, 2, 16));
            ja_e(a, ja_dup_4s_w(17 + r, 31));
            ja_e(a, ja_sdot_4s(17 + r, 1, 6));
            ja_e(a, ja_sdot_4s(17 + r, 2, 7));
        }
        /* Transpose to v0.4s = [dot_r0..dot_r3], pack d_r into v1.4s */
        ja_e(a, ja_addp_4s(0, 17, 18));
        ja_e(a, ja_addp_4s(1, 19, 20));
        ja_e(a, ja_addp_4s(0, 0, 1));
        ja_e(a, ja_scvtf_4s(0, 0));
        for (int r = 0; r < 4; r++) {
            int wr = 19 + r;
            ja_e(a, ja_ldr_h_o(2, wr, 0)); ja_e(a, ja_fcvts_h(2, 2)); ja_e(a, ja_ins_s_s(1, 2, r, 0));
            ja_e(a, ja_add_i(wr, wr, 22));
        }
        ja_e(a, ja_ldr_s_o(2, 3, 0)); ja_e(a, ja_dup_4s_s0(2, 2));
        ja_e(a, ja_fmul_4s(0, 0, 1));
        ja_e(a, ja_fmul_4s(0, 0, 2));
        ja_e(a, ja_fadd_4s(24, 24, 0));
        ja_e(a, ja_add_i(2, 2, 32));
        ja_e(a, ja_add_i(3, 3, 4));
        ja_e(a, ja_sub_i(23, 23, 1));
        ja_cbnz(a, 23, "q5f_blk");
        ja_label(a, "q5f_done");
        ja_e(a, ja_lsl_i(11, 5, 2));
        ja_e(a, ja_add_r(11, 0, 11));
        ja_e(a, ja_str_q(24, 11, 0));
        ja_e(a, ja_ldr_o(23, 31, 32));
        ja_e(a, ja_ldp_x(21, 22, 31, 16));
        ja_e(a, ja_ldp_x(19, 20, 31, 0));
        ja_e(a, ja_add_i(31, 31, 48));
        ja_e(a, JA_RET);

        /* Scalar fallback for Q5_0 when x6 == 0 */
        ja_label(a, "q5r_scl");
        ja_e(a, ja_lsr_i(6, 4, 5));
        ja_e(a, ja_fmov_sw(0, 31));
        ja_cbz(a, 6, "q5r_done");
        ja_label(a, "q5r_blk");
        ja_e(a, ja_ldr_h_o(1, 1, 0)); ja_e(a, ja_fcvts_h(1, 1));
        ja_e(a, ja_movz(15, 2, 0)); ja_e(a, ja_ldr_w_r_s(8, 1, 15));
        ja_e(a, ja_add_i(7, 1, 6)); ja_e(a, ja_fmov_sw(2, 31));
        ja_e(a, ja_movz(9, 0, 0));
        ja_label(a, "q5r_j");
        ja_e(a, ja_ldrb_r(10, 7, 9));
        ja_e(a, ja_and_15(11, 10)); ja_e(a, ja_lsrv(12, 8, 9)); ja_e(a, ja_and_1(12, 12));
        ja_e(a, ja_lsl_i(12, 12, 4)); ja_e(a, ja_orr_r(11, 11, 12)); ja_e(a, ja_sub_i(11, 11, 16));
        ja_e(a, ja_scvtf_sw(3, 11)); ja_e(a, ja_lsl_i(16, 9, 2)); ja_e(a, ja_ldr_s_r(4, 2, 16));
        ja_e(a, ja_fmul_s(3, 3, 4)); ja_e(a, ja_fadd_s(2, 2, 3));
        ja_e(a, ja_lsr_i(11, 10, 4)); ja_e(a, ja_add_i(13, 9, 16)); ja_e(a, ja_lsrv(12, 8, 13)); ja_e(a, ja_and_1(12, 12));
        ja_e(a, ja_lsl_i(12, 12, 4)); ja_e(a, ja_orr_r(11, 11, 12)); ja_e(a, ja_sub_i(11, 11, 16));
        ja_e(a, ja_scvtf_sw(3, 11)); ja_e(a, ja_lsl_i(16, 13, 2)); ja_e(a, ja_ldr_s_r(4, 2, 16));
        ja_e(a, ja_fmul_s(3, 3, 4)); ja_e(a, ja_fadd_s(2, 2, 3));
        ja_e(a, ja_add_i(9, 9, 1)); ja_e(a, ja_cmp_i(9, 16)); ja_bcond(a, JA_LT, "q5r_j");
        ja_e(a, ja_fmul_s(2, 1, 2)); ja_e(a, ja_fadd_s(0, 0, 2));
        ja_e(a, ja_add_i(1, 1, 22)); ja_e(a, ja_add_i(2, 2, 128));
        ja_e(a, ja_sub_i(6, 6, 1)); ja_cbnz(a, 6, "q5r_blk");
        ja_label(a, "q5r_done");
        ja_e(a, ja_lsl_i(11, 5, 2));
        ja_e(a, ja_str_s_r2(0, 0, 11));
        ja_e(a, JA_RET);

        /* x0=out_f32, x1=w_row, x2=act_i8 (or x_f32 if x6==0), x3=act_sc, x4=cols, x5=row_idx, x6=act_sum, x7=hwcap */
        ja_label(a, "jc_q6_k_row");
        ja_cbz(a, 6, "q6r_scl");
        ja_e(a, ja_lsr_i(17, 7, 20));
        ja_e(a, ja_and_1(17, 17));
        ja_cbz(a, 17, "q6v8_entry");
        /* Dedicated SDOT.4s hot path: hoisted has_sdot, unrolled half/l0, 8 independent accumulators,
         * 32-elem int32 pair fusion (sc[2g]*dot_a + sc[2g+1]*dot_b) cuts scvtf/fmul/fadd in half. */
        ja_e(a, ja_movi_16b(14, 0x0FU));
        ja_e(a, ja_movi_16b(15, 0x03U));
        ja_e(a, ja_movi_16b(16, 0x20U));
        ja_e(a, ja_lsr_i(9, 4, 8));         /* nb = cols / 256 */
        ja_e(a, ja_fmov_sw(24, 31));
        ja_cbz(a, 9, "q6s_done");
        ja_label(a, "q6s_blk");
        ja_e(a, ja_ldr_h_o(25, 1, 208)); ja_e(a, ja_fcvts_h(25, 25)); /* d */
        ja_e(a, ja_fmov_sw(26, 31));        /* bsum */
        for (int half = 0; half < 2; half++) {
            uint32_t ql_base = (uint32_t)(half * 64);
            uint32_t qh_base = (uint32_t)(128 + half * 32);
            uint32_t sc_base = (uint32_t)(192 + half * 8);
            uint32_t act_base = (uint32_t)(half * 128);
            /* l0=0 -> v17..v20, l0=16 -> v8..v11 */
            for (int l0i = 0; l0i < 2; l0i++) {
                uint32_t l0 = (uint32_t)(l0i * 16);
                int acc0 = (l0i == 0) ? 17 : 8;
                ja_e(a, ja_ldr_q(0, 1, ql_base + l0));
                ja_e(a, ja_ldr_q(1, 1, ql_base + l0 + 32));
                ja_e(a, ja_ldr_q(2, 1, qh_base + l0));
                ja_e(a, ja_and_16b(4, 0, 14));
                ja_e(a, ja_and_16b(3, 2, 15)); ja_e(a, ja_shl_16b(3, 3, 4));
                ja_e(a, ja_orr_16b(4, 4, 3)); ja_e(a, ja_sub_16b(4, 4, 16));
                ja_e(a, ja_and_16b(5, 1, 14));
                ja_e(a, ja_ushr_16b(3, 2, 2)); ja_e(a, ja_and_16b(3, 3, 15)); ja_e(a, ja_shl_16b(3, 3, 4));
                ja_e(a, ja_orr_16b(5, 5, 3)); ja_e(a, ja_sub_16b(5, 5, 16));
                ja_e(a, ja_ushr_16b(6, 0, 4));
                ja_e(a, ja_ushr_16b(3, 2, 4)); ja_e(a, ja_and_16b(3, 3, 15)); ja_e(a, ja_shl_16b(3, 3, 4));
                ja_e(a, ja_orr_16b(6, 6, 3)); ja_e(a, ja_sub_16b(6, 6, 16));
                ja_e(a, ja_ushr_16b(7, 1, 4));
                ja_e(a, ja_ushr_16b(3, 2, 6)); ja_e(a, ja_and_16b(3, 3, 15)); ja_e(a, ja_shl_16b(3, 3, 4));
                ja_e(a, ja_orr_16b(7, 7, 3)); ja_e(a, ja_sub_16b(7, 7, 16));
                for (int g = 0; g < 4; g++) {
                    ja_e(a, ja_ldr_q(3, 2, act_base + l0 + (uint32_t)(g * 32)));
                    ja_e(a, ja_dup_4s_w(acc0 + g, 31));
                    ja_e(a, ja_sdot_4s(acc0 + g, 4 + g, 3));
                }
            }
            for (int g = 0; g < 4; g++) {
                ja_e(a, ja_addv_4s(17 + g, 17 + g));
                ja_e(a, ja_addv_4s(8 + g, 8 + g));
                ja_e(a, ja_umov_w_s(10, 17 + g, 0)); ja_e(a, ja_sxtw(10, 10));
                ja_e(a, ja_umov_w_s(11, 8 + g, 0));  ja_e(a, ja_sxtw(11, 11));
                ja_e(a, ja_ldrsb_o(12, 1, sc_base + (uint32_t)(g * 2 + 0)));
                ja_e(a, ja_ldrsb_o(13, 1, sc_base + (uint32_t)(g * 2 + 1)));
                ja_e(a, ja_mul(10, 10, 12));
                ja_e(a, ja_mul(11, 11, 13));
                ja_e(a, ja_add_r(10, 10, 11));
                ja_e(a, ja_scvtf_sw(27, 10));
                ja_e(a, ja_ldr_s_o(28, 3, (uint32_t)(half * 16 + g * 4)));
                ja_e(a, ja_fmul_s(27, 27, 28));
                ja_e(a, ja_fadd_s(26, 26, 27));
            }
        }
        ja_e(a, ja_fmul_s(26, 26, 25));
        ja_e(a, ja_fadd_s(24, 24, 26));
        ja_e(a, ja_add_i(1, 1, 210));
        ja_e(a, ja_add_i(2, 2, 256));
        ja_e(a, ja_add_i(3, 3, 32));
        ja_e(a, ja_sub_i(9, 9, 1));
        ja_cbnz(a, 9, "q6s_blk");
        ja_label(a, "q6s_done");
        ja_e(a, ja_lsl_i(11, 5, 2));
        ja_e(a, ja_str_s_r2(24, 0, 11));
        ja_e(a, JA_RET);

        /* ARMv8.0 fallback (SMULL) for Q6_K — exact same 32-elem pair fusion as q6s_blk */
        ja_label(a, "q6v8_entry");
        ja_e(a, ja_movi_16b(14, 0x0FU));
        ja_e(a, ja_movi_16b(15, 0x03U));
        ja_e(a, ja_movi_16b(16, 0x20U));
        ja_e(a, ja_lsr_i(9, 4, 8));
        ja_e(a, ja_fmov_sw(24, 31));
        ja_cbz(a, 9, "q6v_done");
        ja_label(a, "q6v_blk");
        ja_e(a, ja_ldr_h_o(25, 1, 208)); ja_e(a, ja_fcvts_h(25, 25));
        ja_e(a, ja_fmov_sw(26, 31));
        for (int half = 0; half < 2; half++) {
            uint32_t ql_base = (uint32_t)(half * 64);
            uint32_t qh_base = (uint32_t)(128 + half * 32);
            uint32_t sc_base = (uint32_t)(192 + half * 8);
            uint32_t act_base = (uint32_t)(half * 128);
            for (int l0i = 0; l0i < 2; l0i++) {
                uint32_t l0 = (uint32_t)(l0i * 16);
                int acc0 = (l0i == 0) ? 17 : 8;
                ja_e(a, ja_ldr_q(0, 1, ql_base + l0));
                ja_e(a, ja_ldr_q(1, 1, ql_base + l0 + 32));
                ja_e(a, ja_ldr_q(2, 1, qh_base + l0));
                ja_e(a, ja_and_16b(4, 0, 14));
                ja_e(a, ja_and_16b(3, 2, 15)); ja_e(a, ja_shl_16b(3, 3, 4));
                ja_e(a, ja_orr_16b(4, 4, 3)); ja_e(a, ja_sub_16b(4, 4, 16));
                ja_e(a, ja_and_16b(5, 1, 14));
                ja_e(a, ja_ushr_16b(3, 2, 2)); ja_e(a, ja_and_16b(3, 3, 15)); ja_e(a, ja_shl_16b(3, 3, 4));
                ja_e(a, ja_orr_16b(5, 5, 3)); ja_e(a, ja_sub_16b(5, 5, 16));
                ja_e(a, ja_ushr_16b(6, 0, 4));
                ja_e(a, ja_ushr_16b(3, 2, 4)); ja_e(a, ja_and_16b(3, 3, 15)); ja_e(a, ja_shl_16b(3, 3, 4));
                ja_e(a, ja_orr_16b(6, 6, 3)); ja_e(a, ja_sub_16b(6, 6, 16));
                ja_e(a, ja_ushr_16b(7, 1, 4));
                ja_e(a, ja_ushr_16b(3, 2, 6)); ja_e(a, ja_and_16b(3, 3, 15)); ja_e(a, ja_shl_16b(3, 3, 4));
                ja_e(a, ja_orr_16b(7, 7, 3)); ja_e(a, ja_sub_16b(7, 7, 16));
                for (int g = 0; g < 4; g++) {
                    ja_e(a, ja_ldr_q(3, 2, act_base + l0 + (uint32_t)(g * 32)));
                    ja_e(a, ja_smull_8h(acc0 + g, 4 + g, 3));
                    ja_e(a, ja_smull2_8h(21, 4 + g, 3));
                    ja_e(a, ja_saddlp_4s(acc0 + g, acc0 + g));
                    ja_e(a, ja_saddlp_4s(21, 21));
                    ja_e(a, ja_add4s(acc0 + g, acc0 + g, 21));
                }
            }
            for (int g = 0; g < 4; g++) {
                ja_e(a, ja_addv_4s(17 + g, 17 + g));
                ja_e(a, ja_addv_4s(8 + g, 8 + g));
                ja_e(a, ja_umov_w_s(10, 17 + g, 0)); ja_e(a, ja_sxtw(10, 10));
                ja_e(a, ja_umov_w_s(11, 8 + g, 0));  ja_e(a, ja_sxtw(11, 11));
                ja_e(a, ja_ldrsb_o(12, 1, sc_base + (uint32_t)(g * 2 + 0)));
                ja_e(a, ja_ldrsb_o(13, 1, sc_base + (uint32_t)(g * 2 + 1)));
                ja_e(a, ja_mul(10, 10, 12)); ja_e(a, ja_mul(11, 11, 13));
                ja_e(a, ja_add_r(10, 10, 11));
                ja_e(a, ja_scvtf_sw(27, 10));
                ja_e(a, ja_ldr_s_o(28, 3, (uint32_t)(half * 16 + g * 4)));
                ja_e(a, ja_fmul_s(27, 27, 28));
                ja_e(a, ja_fadd_s(26, 26, 27));
            }
        }
        ja_e(a, ja_fmul_s(26, 26, 25));
        ja_e(a, ja_fadd_s(24, 24, 26));
        ja_e(a, ja_add_i(1, 1, 210));
        ja_e(a, ja_add_i(2, 2, 256));
        ja_e(a, ja_add_i(3, 3, 32));
        ja_e(a, ja_sub_i(9, 9, 1));
        ja_cbnz(a, 9, "q6v_blk");
        ja_label(a, "q6v_done");
        ja_e(a, ja_lsl_i(11, 5, 2));
        ja_e(a, ja_str_s_r2(24, 0, 11));
        ja_e(a, JA_RET);

        /* 4-row SDOT.4s Q6_K kernel: 4-lane NEON-transposed (ADDP.4S -> MUL.4S -> 32-elem pair fusion
         * via [sp+48..111] -> SCVTF.4S -> FMUL/FADD.4S), d_r loaded once per block, bit-exact with q6s_blk/q6v8_entry. */
        ja_label(a, "jc_q6_k_4row");
        ja_e(a, ja_sub_i(31, 31, 112));
        ja_e(a, ja_stp_x(19, 20, 31, 0));
        ja_e(a, ja_stp_x(21, 22, 31, 16));
        ja_e(a, ja_str_o(23, 31, 32));
        ja_e(a, ja_mov(19, 1));
        ja_e(a, ja_add_r(20, 19, 7));
        ja_e(a, ja_add_r(21, 20, 7));
        ja_e(a, ja_add_r(22, 21, 7));
        ja_e(a, ja_lsr_i(23, 4, 8));
        ja_e(a, ja_movi_16b(28, 0x0FU));
        ja_e(a, ja_movi_16b(29, 0x03U));
        ja_e(a, ja_movi_16b(30, 0x20U));
        ja_e(a, ja_movi_16b(24, 0));
        ja_cbz(a, 23, "q6f_done");
        ja_label(a, "q6f_blk");
        /* Pack d_r (v25.4s) ONCE per 256-elem block */
        for (int r = 0; r < 4; r++) {
            ja_e(a, ja_ldr_h_o(27, 19 + r, 208)); ja_e(a, ja_fcvts_h(27, 27)); ja_e(a, ja_ins_s_s(25, 27, r, 0));
        }
        ja_e(a, ja_movi_16b(26, 0));        /* v26.4s = bsum */
        for (int half = 0; half < 2; half++) {
            uint32_t ql_base = (uint32_t)(half * 64);
            uint32_t qh_base = (uint32_t)(128 + half * 32);
            uint32_t sc_base = (uint32_t)(192 + half * 8);
            uint32_t act_base = (uint32_t)(half * 128);
            for (int l0i = 0; l0i < 2; l0i++) {
                uint32_t l0 = (uint32_t)(l0i * 16);
                for (int g = 0; g < 4; g++) {
                    ja_e(a, ja_ldr_q(g, 2, act_base + l0 + (uint32_t)(g * 32)));
                }
                for (int r = 0; r < 4; r++) {
                    int wr = 19 + r;
                    int acc_b = 8 + r * 4;
                    ja_e(a, ja_ldr_q(4, wr, ql_base + l0));
                    ja_e(a, ja_ldr_q(6, wr, qh_base + l0));
                    /* g=0 */
                    ja_e(a, ja_and_16b(5, 4, 28));
                    ja_e(a, ja_and_16b(7, 6, 29)); ja_e(a, ja_shl_16b(7, 7, 4));
                    ja_e(a, ja_orr_16b(5, 5, 7)); ja_e(a, ja_sub_16b(5, 5, 30));
                    ja_e(a, ja_dup_4s_w(acc_b + 0, 31));
                    ja_e(a, ja_sdot_4s(acc_b + 0, 5, 0));
                    /* g=2 */
                    ja_e(a, ja_ushr_16b(5, 4, 4));
                    ja_e(a, ja_ushr_16b(7, 6, 4)); ja_e(a, ja_and_16b(7, 7, 29)); ja_e(a, ja_shl_16b(7, 7, 4));
                    ja_e(a, ja_orr_16b(5, 5, 7)); ja_e(a, ja_sub_16b(5, 5, 30));
                    ja_e(a, ja_dup_4s_w(acc_b + 2, 31));
                    ja_e(a, ja_sdot_4s(acc_b + 2, 5, 2));
                    /* ql1 */
                    ja_e(a, ja_ldr_q(4, wr, ql_base + l0 + 32));
                    /* g=1 */
                    ja_e(a, ja_and_16b(5, 4, 28));
                    ja_e(a, ja_ushr_16b(7, 6, 2)); ja_e(a, ja_and_16b(7, 7, 29)); ja_e(a, ja_shl_16b(7, 7, 4));
                    ja_e(a, ja_orr_16b(5, 5, 7)); ja_e(a, ja_sub_16b(5, 5, 30));
                    ja_e(a, ja_dup_4s_w(acc_b + 1, 31));
                    ja_e(a, ja_sdot_4s(acc_b + 1, 5, 1));
                    /* g=3 */
                    ja_e(a, ja_ushr_16b(5, 4, 4));
                    ja_e(a, ja_ushr_16b(7, 6, 6)); ja_e(a, ja_and_16b(7, 7, 29)); ja_e(a, ja_shl_16b(7, 7, 4));
                    ja_e(a, ja_orr_16b(5, 5, 7)); ja_e(a, ja_sub_16b(5, 5, 30));
                    ja_e(a, ja_dup_4s_w(acc_b + 3, 31));
                    ja_e(a, ja_sdot_4s(acc_b + 3, 5, 3));
                }
                /* Transpose & fuse 32-elem int32 pairs for all 4 rows in NEON (v0..v7 free) */
                for (int g = 0; g < 4; g++) {
                    ja_e(a, ja_addp_4s(4, 8 + g, 12 + g));
                    ja_e(a, ja_addp_4s(5, 16 + g, 20 + g));
                    ja_e(a, ja_addp_4s(4, 4, 5));
                    for (int r = 0; r < 4; r++) {
                        ja_e(a, ja_ldrsb_o(10 + r, 19 + r, sc_base + (uint32_t)(l0i + g * 2)));
                        ja_e(a, ja_ins_s_w(5, 10 + r, r));
                    }
                    ja_e(a, ja_mul_4s(4, 4, 5));
                    if (l0i == 0) {
                        ja_e(a, ja_str_q(4, 31, (uint32_t)(48 + g * 16)));
                    } else {
                        ja_e(a, ja_ldr_q(6, 31, (uint32_t)(48 + g * 16)));
                        ja_e(a, ja_add4s(4, 6, 4));
                        ja_e(a, ja_scvtf_4s(4, 4));
                        ja_e(a, ja_ldr_s_o(7, 3, (uint32_t)(half * 16 + g * 4)));
                        ja_e(a, ja_dup_4s_s0(7, 7));
                        ja_e(a, ja_fmul_4s(4, 4, 7));
                        ja_e(a, ja_fadd_4s(26, 26, 4));
                    }
                }
            }
        }
        ja_e(a, ja_fmul_4s(26, 26, 25));
        ja_e(a, ja_fadd_4s(24, 24, 26));
        ja_e(a, ja_add_i(19, 19, 210));
        ja_e(a, ja_add_i(20, 20, 210));
        ja_e(a, ja_add_i(21, 21, 210));
        ja_e(a, ja_add_i(22, 22, 210));
        ja_e(a, ja_add_i(2, 2, 256));
        ja_e(a, ja_add_i(3, 3, 32));
        ja_e(a, ja_sub_i(23, 23, 1));
        ja_cbnz(a, 23, "q6f_blk");
        ja_label(a, "q6f_done");
        ja_e(a, ja_lsl_i(11, 5, 2));
        ja_e(a, ja_add_r(11, 0, 11));
        ja_e(a, ja_str_q(24, 11, 0));
        ja_e(a, ja_ldr_o(23, 31, 32));
        ja_e(a, ja_ldp_x(21, 22, 31, 16));
        ja_e(a, ja_ldp_x(19, 20, 31, 0));
        ja_e(a, ja_add_i(31, 31, 112));
        ja_e(a, JA_RET);

        /* Scalar fallback for Q6_K when x6 == 0 */
        ja_label(a, "q6r_scl");
        ja_e(a, ja_lsr_i(6, 4, 8));
        ja_e(a, ja_fmov_sw(0, 31));
        ja_e(a, ja_movz(17, 3, 0));
        ja_cbz(a, 6, "q6r_done");
        ja_label(a, "q6r_blk");
        ja_e(a, ja_ldr_h_o(1, 1, 208)); ja_e(a, ja_fcvts_h(1, 1));
        ja_e(a, ja_movz(7, 0, 0));
        ja_label(a, "q6r_half");
        ja_e(a, ja_lsl_i(8, 7, 6)); ja_e(a, ja_add_r(8, 1, 8));
        ja_e(a, ja_lsl_i(9, 7, 5)); ja_e(a, ja_add_r(9, 1, 9)); ja_e(a, ja_add_i(9, 9, 128));
        ja_e(a, ja_lsl_i(10, 7, 3)); ja_e(a, ja_add_r(10, 1, 10)); ja_e(a, ja_add_i(10, 10, 192));
        ja_e(a, ja_movz(11, 0, 0));
        ja_label(a, "q6r_l");
        ja_e(a, ja_lsr_i(12, 11, 4));
        ja_e(a, ja_ldrb_r(13, 8, 11));
        ja_e(a, ja_add_i(16, 11, 32)); ja_e(a, ja_ldrb_r(14, 8, 16));
        ja_e(a, ja_ldrb_r(15, 9, 11));
        ja_e(a, ja_and_15(16, 13)); ja_e(a, ja_and_r(3, 15, 17)); ja_e(a, ja_lsl_i(3, 3, 4)); ja_e(a, ja_orr_r(16, 16, 3)); ja_e(a, ja_sub_i(16, 16, 32));
        ja_e(a, ja_ldrsb_r(3, 10, 12)); ja_e(a, ja_mul(16, 16, 3)); ja_e(a, ja_scvtf_sw(2, 16));
        ja_e(a, ja_lsl_i(3, 11, 2)); ja_e(a, ja_ldr_s_r(3, 2, 3)); ja_e(a, ja_fmul_s(2, 2, 3)); ja_e(a, ja_fmul_s(2, 1, 2)); ja_e(a, ja_fadd_s(0, 0, 2));
        ja_e(a, ja_and_15(16, 14)); ja_e(a, ja_lsr_i(3, 15, 2)); ja_e(a, ja_and_r(3, 3, 17)); ja_e(a, ja_lsl_i(3, 3, 4)); ja_e(a, ja_orr_r(16, 16, 3)); ja_e(a, ja_sub_i(16, 16, 32));
        ja_e(a, ja_add_i(4, 12, 2)); ja_e(a, ja_ldrsb_r(3, 10, 4)); ja_e(a, ja_mul(16, 16, 3)); ja_e(a, ja_scvtf_sw(2, 16));
        ja_e(a, ja_add_i(4, 11, 32)); ja_e(a, ja_lsl_i(3, 4, 2)); ja_e(a, ja_ldr_s_r(3, 2, 3)); ja_e(a, ja_fmul_s(2, 2, 3)); ja_e(a, ja_fmul_s(2, 1, 2)); ja_e(a, ja_fadd_s(0, 0, 2));
        ja_e(a, ja_lsr_i(16, 13, 4)); ja_e(a, ja_lsr_i(3, 15, 4)); ja_e(a, ja_and_r(3, 3, 17)); ja_e(a, ja_lsl_i(3, 3, 4)); ja_e(a, ja_orr_r(16, 16, 3)); ja_e(a, ja_sub_i(16, 16, 32));
        ja_e(a, ja_add_i(4, 12, 4)); ja_e(a, ja_ldrsb_r(3, 10, 4)); ja_e(a, ja_mul(16, 16, 3)); ja_e(a, ja_scvtf_sw(2, 16));
        ja_e(a, ja_add_i(4, 11, 64)); ja_e(a, ja_lsl_i(3, 4, 2)); ja_e(a, ja_ldr_s_r(3, 2, 3)); ja_e(a, ja_fmul_s(2, 2, 3)); ja_e(a, ja_fmul_s(2, 1, 2)); ja_e(a, ja_fadd_s(0, 0, 2));
        ja_e(a, ja_lsr_i(16, 14, 4)); ja_e(a, ja_lsr_i(3, 15, 6)); ja_e(a, ja_and_r(3, 3, 17)); ja_e(a, ja_lsl_i(3, 3, 4)); ja_e(a, ja_orr_r(16, 16, 3)); ja_e(a, ja_sub_i(16, 16, 32));
        ja_e(a, ja_add_i(4, 12, 6)); ja_e(a, ja_ldrsb_r(3, 10, 4)); ja_e(a, ja_mul(16, 16, 3)); ja_e(a, ja_scvtf_sw(2, 16));
        ja_e(a, ja_add_i(4, 11, 96)); ja_e(a, ja_lsl_i(3, 4, 2)); ja_e(a, ja_ldr_s_r(3, 2, 3)); ja_e(a, ja_fmul_s(2, 2, 3)); ja_e(a, ja_fmul_s(2, 1, 2)); ja_e(a, ja_fadd_s(0, 0, 2));
        ja_e(a, ja_add_i(11, 11, 1)); ja_e(a, ja_cmp_i(11, 32)); ja_bcond(a, JA_LT, "q6r_l");
        ja_e(a, ja_add_i(2, 2, 512)); ja_e(a, ja_add_i(7, 7, 1)); ja_e(a, ja_cmp_i(7, 2)); ja_bcond(a, JA_LT, "q6r_half");
        ja_e(a, ja_add_i(1, 1, 210)); ja_e(a, ja_sub_i(6, 6, 1)); ja_cbnz(a, 6, "q6r_blk");
        ja_label(a, "q6r_done");
        ja_e(a, ja_lsl_i(11, 5, 2));
        ja_e(a, ja_str_s_r2(0, 0, 11));
        ja_e(a, JA_RET);

        /* ===== Wave 9: Q4_0 (mode 7), Q3_K (mode 9), IQ4_XS (mode 10) ===== */
        /* x0=out_f32, x1=w_row, x2=act_i8 (or x_f32 if x6==0), x3=act_sc, x4=cols, x5=row_idx, x6=act_sum, x7=hwcap */
        ja_label(a, "jc_q4_0_row");
        ja_cbz(a, 6, "q40r_scl");
        ja_e(a, ja_lsr_i(14, 7, 20));
        ja_e(a, ja_and_1(14, 14));          /* x14 = has_sdot */
        ja_e(a, ja_lsr_i(9, 4, 5));         /* nb = cols / 32 */
        ja_e(a, ja_movi_16b(14, 0x0FU));
        ja_e(a, ja_movi_16b(15, 0x08U));
        ja_e(a, ja_fmov_sw(24, 31));        /* s24 = acc */
        ja_cbz(a, 9, "q40v_done");
        ja_label(a, "q40v_blk");
        ja_e(a, ja_ldr_h_o(25, 1, 0));
        ja_e(a, ja_fcvts_h(25, 25));        /* s25 = d */
        ja_e(a, ja_add_i(10, 1, 2));
        ja_e(a, ja_ldr_q(0, 10, 0));        /* qs[16] */
        ja_e(a, ja_and_16b(1, 0, 14));
        ja_e(a, ja_sub_16b(1, 1, 15));      /* lo - 8 */
        ja_e(a, ja_ushr_16b(2, 0, 4));
        ja_e(a, ja_sub_16b(2, 2, 15));      /* hi - 8 */
        ja_e(a, ja_ldr_q(6, 2, 0));
        ja_e(a, ja_ldr_q(7, 2, 16));
        ja_cbz(a, 14, "q40v_v8");
        ja_e(a, ja_dup_4s_w(17, 31));
        ja_e(a, ja_sdot_4s(17, 1, 6));
        ja_e(a, ja_sdot_4s(17, 2, 7));
        ja_b(a, "q40v_red");
        ja_label(a, "q40v_v8");
        ja_e(a, ja_smull_8h(17, 1, 6));
        ja_e(a, ja_smull2_8h(18, 1, 6));
        ja_e(a, ja_saddlp_4s(19, 17));
        ja_e(a, ja_saddlp_4s(20, 18));
        ja_e(a, ja_add4s(17, 19, 20));
        ja_e(a, ja_smull_8h(18, 2, 7));
        ja_e(a, ja_smull2_8h(19, 2, 7));
        ja_e(a, ja_saddlp_4s(20, 18));
        ja_e(a, ja_saddlp_4s(21, 19));
        ja_e(a, ja_add4s(17, 17, 20));
        ja_e(a, ja_add4s(17, 17, 21));
        ja_label(a, "q40v_red");
        ja_e(a, ja_addv_4s(17, 17));
        ja_e(a, ja_umov_w_s(10, 17, 0));
        ja_e(a, ja_sxtw(10, 10));
        ja_e(a, ja_scvtf_sw(26, 10));
        ja_e(a, ja_ldr_s_o(27, 3, 0));
        ja_e(a, ja_fmul_s(26, 26, 25));
        ja_e(a, ja_fmul_s(26, 26, 27));
        ja_e(a, ja_fadd_s(24, 24, 26));
        ja_e(a, ja_add_i(1, 1, 18));
        ja_e(a, ja_add_i(2, 2, 32));
        ja_e(a, ja_add_i(3, 3, 4));
        ja_e(a, ja_sub_i(9, 9, 1));
        ja_cbnz(a, 9, "q40v_blk");
        ja_label(a, "q40v_done");
        ja_e(a, ja_lsl_i(11, 5, 2));
        ja_e(a, ja_str_s_r2(24, 0, 11));
        ja_e(a, JA_RET);

        ja_label(a, "q40r_scl");
        ja_e(a, ja_lsr_i(6, 4, 5));
        ja_e(a, ja_fmov_sw(0, 31));
        ja_cbz(a, 6, "q40r_done");
        ja_label(a, "q40r_blk");
        ja_e(a, ja_ldr_h_o(1, 1, 0)); ja_e(a, ja_fcvts_h(1, 1));
        ja_e(a, ja_add_i(7, 1, 2)); ja_e(a, ja_fmov_sw(2, 31));
        ja_e(a, ja_movz(9, 0, 0));
        ja_label(a, "q40r_j");
        ja_e(a, ja_ldrb_r(10, 7, 9));
        ja_e(a, ja_and_15(11, 10)); ja_e(a, ja_sub_i(11, 11, 8));
        ja_e(a, ja_scvtf_sw(3, 11)); ja_e(a, ja_lsl_i(16, 9, 2)); ja_e(a, ja_ldr_s_r(4, 2, 16));
        ja_e(a, ja_fmul_s(3, 3, 4)); ja_e(a, ja_fadd_s(2, 2, 3));
        ja_e(a, ja_lsr_i(11, 10, 4)); ja_e(a, ja_sub_i(11, 11, 8));
        ja_e(a, ja_add_i(13, 9, 16)); ja_e(a, ja_lsl_i(16, 13, 2)); ja_e(a, ja_ldr_s_r(4, 2, 16));
        ja_e(a, ja_scvtf_sw(3, 11));
        ja_e(a, ja_fmul_s(3, 3, 4)); ja_e(a, ja_fadd_s(2, 2, 3));
        ja_e(a, ja_add_i(9, 9, 1)); ja_e(a, ja_cmp_i(9, 16)); ja_bcond(a, JA_LT, "q40r_j");
        ja_e(a, ja_fmul_s(2, 1, 2)); ja_e(a, ja_fadd_s(0, 0, 2));
        ja_e(a, ja_add_i(1, 1, 18)); ja_e(a, ja_add_i(2, 2, 128));
        ja_e(a, ja_sub_i(6, 6, 1)); ja_cbnz(a, 6, "q40r_blk");
        ja_label(a, "q40r_done");
        ja_e(a, ja_lsl_i(11, 5, 2));
        ja_e(a, ja_str_s_r2(0, 0, 11));
        ja_e(a, JA_RET);

        /* v2 NEON-transposed 4-row Q4_0 kernel (mode 7, 32 elems / 18 B):
         * act_i8[32] + act_sc loaded once for 4 rows; ADDP transpose kills ADDV/UMOV.
         * x0=out, x1=w0, x2=act_i8, x3=act_sc, x4=cols, x5=row0, x6=act_sum, x7=rb */
        ja_label(a, "jc_q4_0_4row");
        ja_e(a, ja_sub_i(31, 31, 48));
        ja_e(a, ja_stp_x(19, 20, 31, 0));
        ja_e(a, ja_stp_x(21, 22, 31, 16));
        ja_e(a, ja_stp_x(23, 24, 31, 32));
        ja_e(a, ja_mov(19, 1));
        ja_e(a, ja_add_r(20, 19, 7));
        ja_e(a, ja_add_r(21, 20, 7));
        ja_e(a, ja_add_r(22, 21, 7));
        ja_e(a, ja_lsr_i(23, 4, 5));         /* nb = cols / 32 */
        ja_e(a, ja_movi_16b(14, 0x0FU));
        ja_e(a, ja_movi_16b(15, 0x08U));
        ja_e(a, ja_movi_16b(24, 0));         /* v24.4s = acc */
        ja_cbz(a, 23, "q40f_done");
        ja_label(a, "q40f_blk");
        ja_e(a, ja_ldr_q(6, 2, 0));
        ja_e(a, ja_ldr_q(7, 2, 16));
        for (int r = 0; r < 4; r++) {
            int wr = 19 + r;
            ja_e(a, ja_ldr_h_o(25, wr, 0)); ja_e(a, ja_fcvts_h(25, 25)); ja_e(a, ja_ins_s_s(26, 25, r, 0));
            ja_e(a, ja_add_i(10, wr, 2));
            ja_e(a, ja_ldr_q(0, 10, 0));
            ja_e(a, ja_and_16b(1, 0, 14)); ja_e(a, ja_sub_16b(1, 1, 15));
            ja_e(a, ja_ushr_16b(2, 0, 4)); ja_e(a, ja_sub_16b(2, 2, 15));
            ja_e(a, ja_dup_4s_w(16 + r, 31));
            ja_e(a, ja_sdot_4s(16 + r, 1, 6));
            ja_e(a, ja_sdot_4s(16 + r, 2, 7));
        }
        ja_e(a, ja_addp_4s(28, 16, 17));
        ja_e(a, ja_addp_4s(29, 18, 19));
        ja_e(a, ja_addp_4s(28, 28, 29));
        ja_e(a, ja_scvtf_4s(28, 28));
        ja_e(a, ja_ldr_s_o(27, 3, 0)); ja_e(a, ja_dup_4s_s0(27, 27));
        ja_e(a, ja_fmul_4s(28, 28, 26));
        ja_e(a, ja_fmul_4s(28, 28, 27));
        ja_e(a, ja_fadd_4s(24, 24, 28));
        ja_e(a, ja_add_i(19, 19, 18));
        ja_e(a, ja_add_i(20, 20, 18));
        ja_e(a, ja_add_i(21, 21, 18));
        ja_e(a, ja_add_i(22, 22, 18));
        ja_e(a, ja_add_i(2, 2, 32));
        ja_e(a, ja_add_i(3, 3, 4));
        ja_e(a, ja_sub_i(23, 23, 1));
        ja_cbnz(a, 23, "q40f_blk");
        ja_label(a, "q40f_done");
        ja_e(a, ja_lsl_i(11, 5, 2));
        ja_e(a, ja_add_r(11, 0, 11));
        ja_e(a, ja_str_q(24, 11, 0));
        ja_e(a, ja_ldp_x(23, 24, 31, 32));
        ja_e(a, ja_ldp_x(21, 22, 31, 16));
        ja_e(a, ja_ldp_x(19, 20, 31, 0));
        ja_e(a, ja_add_i(31, 31, 48));
        ja_e(a, JA_RET);

        /* Q3_K (mode 9): 256 elems / 110 B (hmask[32], qs[64], scales[12], d f16) */
        ja_label(a, "jc_q3_k_row");
        ja_cbz(a, 6, "q3r_scl");
        ja_e(a, ja_sub_i(31, 31, 48));
        ja_e(a, ja_stp_x(19, 20, 31, 0));
        ja_e(a, ja_stp_x(21, 22, 31, 16));
        ja_e(a, ja_lsr_i(22, 7, 20));
        ja_e(a, ja_and_1(22, 22));          /* x22 = has_sdot */
        ja_e(a, ja_movi_16b(14, 0x03U));
        ja_e(a, ja_movi_16b(15, 0x04U));
        ja_e(a, ja_lsr_i(19, 4, 8));        /* nb = cols / 256 */
        ja_e(a, ja_fmov_sw(24, 31));        /* s24 = acc */
        ja_cbz(a, 19, "q3v_done");
        ja_label(a, "q3v_blk");
        /* Unpack 12 bytes scales[96..107] -> 16 bytes at [sp+32..47] */
        ja_e(a, ja_ldr_w_o(8, 1, 96));      /* a0 */
        ja_e(a, ja_ldr_w_o(9, 1, 100));     /* a1 */
        ja_e(a, ja_ldr_w_o(10, 1, 104));    /* a2 */
        ja_load_u64(a, 11, 0x03030303ULL);  /* km1 */
        ja_load_u64(a, 12, 0x0F0F0F0FULL);  /* km2 */
        ja_e(a, ja_and_r(13, 8, 12));
        ja_e(a, ja_and_r(15, 10, 11)); ja_e(a, ja_lsl_i(15, 15, 4)); ja_e(a, ja_orr_r(13, 13, 15));
        ja_e(a, ja_str_w_o(13, 31, 32));
        ja_e(a, ja_and_r(13, 9, 12));
        ja_e(a, ja_lsr_i(15, 10, 2)); ja_e(a, ja_and_r(15, 15, 11)); ja_e(a, ja_lsl_i(15, 15, 4)); ja_e(a, ja_orr_r(13, 13, 15));
        ja_e(a, ja_str_w_o(13, 31, 36));
        ja_e(a, ja_lsr_i(13, 8, 4)); ja_e(a, ja_and_r(13, 13, 12));
        ja_e(a, ja_lsr_i(15, 10, 4)); ja_e(a, ja_and_r(15, 15, 11)); ja_e(a, ja_lsl_i(15, 15, 4)); ja_e(a, ja_orr_r(13, 13, 15));
        ja_e(a, ja_str_w_o(13, 31, 40));
        ja_e(a, ja_lsr_i(13, 9, 4)); ja_e(a, ja_and_r(13, 13, 12));
        ja_e(a, ja_lsr_i(15, 10, 6)); ja_e(a, ja_and_r(15, 15, 11)); ja_e(a, ja_lsl_i(15, 15, 4)); ja_e(a, ja_orr_r(13, 13, 15));
        ja_e(a, ja_str_w_o(13, 31, 44));
        ja_e(a, ja_ldr_h_o(25, 1, 108));
        ja_e(a, ja_fcvts_h(25, 25));        /* s25 = d */
        ja_e(a, ja_ldr_q(2, 1, 0));         /* hmask[0..15] */
        ja_e(a, ja_ldr_q(3, 1, 16));        /* hmask[16..31] */
        ja_e(a, ja_movz(20, 0, 0));         /* is = 0..15 */
        ja_e(a, ja_movz(21, 0, 0));         /* n = 0..1 */
        ja_label(a, "q3v_n");
        ja_e(a, ja_lsl_i(8, 21, 5)); ja_e(a, ja_add_i(8, 8, 32)); ja_e(a, ja_add_r(8, 1, 8));
        ja_e(a, ja_ldr_q(0, 8, 0));         /* qp[0..15] */
        ja_e(a, ja_ldr_q(1, 8, 16));        /* qp[16..31] */
        for (int sh = 0; sh < 8; sh += 2) {
            if (sh == 0) {
                ja_e(a, ja_and_16b(4, 0, 14));
                ja_e(a, ja_and_16b(5, 1, 14));
            } else {
                ja_e(a, ja_ushr_16b(4, 0, sh));
                ja_e(a, ja_and_16b(4, 4, 14));
                ja_e(a, ja_ushr_16b(5, 1, sh));
                ja_e(a, ja_and_16b(5, 5, 14));
            }
            /* m = 1 << (n*4 + sh/2) -> x13 = (21 << 2) + (sh/2); x13 = 1 << x13 */
            ja_e(a, ja_lsl_i(13, 21, 2));
            ja_e(a, ja_add_i(13, 13, (uint32_t)(sh >> 1)));
            ja_e(a, ja_movz(12, 1, 0));
            ja_e(a, ja_lslv(13, 12, 13));
            ja_e(a, ja_dup_16b_w(16, 13));
            for (int hf = 0; hf < 2; hf++) {
                char lv8[48], lrd[48];
                snprintf(lv8, sizeof(lv8), "q3v_s%d_h%d_v8", sh, hf);
                snprintf(lrd, sizeof(lrd), "q3v_s%d_h%d_rd", sh, hf);
                /* v17 = (hmask & m) ? 4 : 0; v18 = 4 - v17; v_q = v_q - v18 */
                ja_e(a, ja_cmtst_16b(17, 2 + hf, 16));
                ja_e(a, ja_and_16b(17, 17, 15));
                ja_e(a, ja_sub_16b(17, 15, 17));
                ja_e(a, ja_sub_16b(4 + hf, 4 + hf, 17));
                ja_e(a, ja_ldr_q(6, 2, (uint32_t)(hf * 16)));
                ja_cbz(a, 22, lv8);
                ja_e(a, ja_dup_4s_w(17, 31));
                ja_e(a, ja_sdot_4s(17, 4 + hf, 6));
                ja_b(a, lrd);
                ja_label(a, lv8);
                ja_e(a, ja_smull_8h(17, 4 + hf, 6));
                ja_e(a, ja_smull2_8h(18, 4 + hf, 6));
                ja_e(a, ja_saddlp_4s(17, 17));
                ja_e(a, ja_saddlp_4s(18, 18));
                ja_e(a, ja_add4s(17, 17, 18));
                ja_label(a, lrd);
                ja_e(a, ja_addv_4s(17, 17));
                ja_e(a, ja_umov_w_s(10, 17, 0));
                ja_e(a, ja_sxtw(10, 10));
                ja_e(a, ja_add_i(11, 31, 32));
                ja_e(a, ja_ldrb_r(11, 11, 20));
                ja_e(a, ja_sub_i(11, 11, 32)); /* sc_i8 */
                ja_e(a, ja_mul(10, 10, 11));
                ja_e(a, ja_scvtf_sw(27, 10));
                ja_e(a, ja_lsr_i(15, 20, 1));
                ja_e(a, ja_lsl_i(15, 15, 2));
                ja_e(a, ja_ldr_s_r(28, 3, 15)); /* act_sc[is >> 1] */
                ja_e(a, ja_fmul_s(27, 27, 28));
                ja_e(a, ja_fmul_s(27, 27, 25));
                ja_e(a, ja_fadd_s(24, 24, 27));
                ja_e(a, ja_add_i(20, 20, 1));
            }
            ja_e(a, ja_add_i(2, 2, 32));
        }
        ja_e(a, ja_add_i(21, 21, 1));
        ja_e(a, ja_cmp_i(21, 2)); ja_bcond(a, JA_LT, "q3v_n");
        ja_e(a, ja_add_i(1, 1, 110));
        ja_e(a, ja_add_i(3, 3, 32));
        ja_e(a, ja_sub_i(19, 19, 1));
        ja_cbnz(a, 19, "q3v_blk");
        ja_label(a, "q3v_done");
        ja_e(a, ja_lsl_i(11, 5, 2));
        ja_e(a, ja_str_s_r2(24, 0, 11));
        ja_e(a, ja_ldp_x(21, 22, 31, 16));
        ja_e(a, ja_ldp_x(19, 20, 31, 0));
        ja_e(a, ja_add_i(31, 31, 48));
        ja_e(a, JA_RET);

        /* v2 NEON-transposed 4-row Q3_K kernel (mode 9, 256 elems / 110 B):
         * Pre-decodes scales[12] -> 16 B/row at [sp+48..111], loads act_i8/act_sc ONCE
         * for 4 rows, ADDP transpose kills 16x ADDV/UMOV/SXTW per block. */
        ja_label(a, "jc_q3_k_4row");
        ja_e(a, ja_sub_i(31, 31, 112));
        ja_e(a, ja_stp_x(19, 20, 31, 0));
        ja_e(a, ja_stp_x(21, 22, 31, 16));
        ja_e(a, ja_stp_x(23, 24, 31, 32));
        ja_e(a, ja_mov(19, 1));
        ja_e(a, ja_add_r(20, 19, 7));
        ja_e(a, ja_add_r(21, 20, 7));
        ja_e(a, ja_add_r(22, 21, 7));
        ja_e(a, ja_lsr_i(23, 4, 8));         /* nb = cols / 256 */
        ja_e(a, ja_movi_16b(26, 0x03U));
        ja_e(a, ja_movi_16b(27, 0x04U));
        ja_e(a, ja_movi_16b(24, 0));         /* v24.4s = acc */
        ja_cbz(a, 23, "q3f_done");
        ja_label(a, "q3f_blk");
        ja_load_u64(a, 11, 0x03030303ULL);
        ja_load_u64(a, 12, 0x0F0F0F0FULL);
        for (int r = 0; r < 4; r++) {
            int wr = 19 + r;
            uint32_t soff = (uint32_t)(48 + r * 16);
            ja_e(a, ja_ldr_w_o(8,  wr, 96));
            ja_e(a, ja_ldr_w_o(9,  wr, 100));
            ja_e(a, ja_ldr_w_o(10, wr, 104));
            ja_e(a, ja_and_r(13, 8, 12));
            ja_e(a, ja_and_r(15, 10, 11)); ja_e(a, ja_lsl_i(15, 15, 4)); ja_e(a, ja_orr_r(13, 13, 15));
            ja_e(a, ja_str_w_o(13, 31, soff + 0));
            ja_e(a, ja_and_r(13, 9, 12));
            ja_e(a, ja_lsr_i(15, 10, 2)); ja_e(a, ja_and_r(15, 15, 11)); ja_e(a, ja_lsl_i(15, 15, 4)); ja_e(a, ja_orr_r(13, 13, 15));
            ja_e(a, ja_str_w_o(13, 31, soff + 4));
            ja_e(a, ja_lsr_i(13, 8, 4)); ja_e(a, ja_and_r(13, 13, 12));
            ja_e(a, ja_lsr_i(15, 10, 4)); ja_e(a, ja_and_r(15, 15, 11)); ja_e(a, ja_lsl_i(15, 15, 4)); ja_e(a, ja_orr_r(13, 13, 15));
            ja_e(a, ja_str_w_o(13, 31, soff + 8));
            ja_e(a, ja_lsr_i(13, 9, 4)); ja_e(a, ja_and_r(13, 13, 12));
            ja_e(a, ja_lsr_i(15, 10, 6)); ja_e(a, ja_and_r(15, 15, 11)); ja_e(a, ja_lsl_i(15, 15, 4)); ja_e(a, ja_orr_r(13, 13, 15));
            ja_e(a, ja_str_w_o(13, 31, soff + 12));
            ja_e(a, ja_ldr_h_o(28, wr, 108)); ja_e(a, ja_fcvts_h(28, 28)); ja_e(a, ja_ins_s_s(25, 28, r, 0));
        }
        for (int n = 0; n < 2; n++) {
            uint32_t qp_off = (uint32_t)(32 + n * 32);
            for (int sh = 0; sh < 8; sh += 2) {
                int g = n * 4 + (sh >> 1);
                int is0 = n * 8 + sh;
                ja_e(a, ja_movz(12, (uint16_t)(1U << g), 0));
                ja_e(a, ja_dup_16b_w(28, 12));
                ja_e(a, ja_ldr_q(0, 2, (uint32_t)(g * 32 + 0)));
                ja_e(a, ja_ldr_q(1, 2, (uint32_t)(g * 32 + 16)));
                for (int r = 0; r < 4; r++) {
                    int wr = 19 + r;
                    ja_e(a, ja_ldr_q(4, wr, qp_off));
                    ja_e(a, ja_ldr_q(5, wr, qp_off + 16));
                    if (sh == 0) {
                        ja_e(a, ja_and_16b(4, 4, 26));
                        ja_e(a, ja_and_16b(5, 5, 26));
                    } else {
                        ja_e(a, ja_ushr_16b(4, 4, sh)); ja_e(a, ja_and_16b(4, 4, 26));
                        ja_e(a, ja_ushr_16b(5, 5, sh)); ja_e(a, ja_and_16b(5, 5, 26));
                    }
                    ja_e(a, ja_ldr_q(6, wr, 0));
                    ja_e(a, ja_ldr_q(7, wr, 16));
                    ja_e(a, ja_cmtst_16b(16, 6, 28)); ja_e(a, ja_and_16b(16, 16, 27)); ja_e(a, ja_sub_16b(16, 27, 16)); ja_e(a, ja_sub_16b(4, 4, 16));
                    ja_e(a, ja_cmtst_16b(17, 7, 28)); ja_e(a, ja_and_16b(17, 17, 27)); ja_e(a, ja_sub_16b(17, 27, 17)); ja_e(a, ja_sub_16b(5, 5, 17));
                    ja_e(a, ja_dup_4s_w(8 + r * 2, 31));
                    ja_e(a, ja_dup_4s_w(9 + r * 2, 31));
                    ja_e(a, ja_sdot_4s(8 + r * 2, 4, 0));
                    ja_e(a, ja_sdot_4s(9 + r * 2, 5, 1));
                }
                ja_e(a, ja_addp_4s(29, 8, 10));
                ja_e(a, ja_addp_4s(30, 12, 14));
                ja_e(a, ja_addp_4s(29, 29, 30));
                ja_e(a, ja_addp_4s(30, 9, 11));
                ja_e(a, ja_addp_4s(31, 13, 15));
                ja_e(a, ja_addp_4s(30, 30, 31));
                ja_e(a, ja_add_i(14, 31, 48));
                for (int r = 0; r < 4; r++) {
                    ja_e(a, ja_movz(17, (uint16_t)(r * 16 + is0 + 0), 0)); ja_e(a, ja_ldrb_r(10, 14, 17));
                    ja_e(a, ja_movz(17, (uint16_t)(r * 16 + is0 + 1), 0)); ja_e(a, ja_ldrb_r(11, 14, 17));
                    ja_e(a, ja_sub_i(10, 10, 32));
                    ja_e(a, ja_sub_i(11, 11, 32));
                    ja_e(a, ja_ins_s_w(16, 10, r));
                    ja_e(a, ja_ins_s_w(17, 11, r));
                }
                ja_e(a, ja_ldr_s_o(18, 3, (uint32_t)(g * 4))); ja_e(a, ja_dup_4s_s0(18, 18));
                ja_e(a, ja_mul_4s(29, 29, 16));
                ja_e(a, ja_scvtf_4s(29, 29));
                ja_e(a, ja_fmul_4s(29, 29, 18));
                ja_e(a, ja_fmul_4s(29, 29, 25));
                ja_e(a, ja_fadd_4s(24, 24, 29));
                ja_e(a, ja_mul_4s(30, 30, 17));
                ja_e(a, ja_scvtf_4s(30, 30));
                ja_e(a, ja_fmul_4s(30, 30, 18));
                ja_e(a, ja_fmul_4s(30, 30, 25));
                ja_e(a, ja_fadd_4s(24, 24, 30));
            }
        }
        ja_e(a, ja_add_i(19, 19, 110));
        ja_e(a, ja_add_i(20, 20, 110));
        ja_e(a, ja_add_i(21, 21, 110));
        ja_e(a, ja_add_i(22, 22, 110));
        ja_e(a, ja_add_i(2, 2, 256));
        ja_e(a, ja_add_i(3, 3, 32));
        ja_e(a, ja_sub_i(23, 23, 1));
        ja_cbnz(a, 23, "q3f_blk");
        ja_label(a, "q3f_done");
        ja_e(a, ja_lsl_i(11, 5, 2));
        ja_e(a, ja_add_r(11, 0, 11));
        ja_e(a, ja_str_q(24, 11, 0));
        ja_e(a, ja_ldp_x(23, 24, 31, 32));
        ja_e(a, ja_ldp_x(21, 22, 31, 16));
        ja_e(a, ja_ldp_x(19, 20, 31, 0));
        ja_e(a, ja_add_i(31, 31, 112));
        ja_e(a, JA_RET);

        ja_label(a, "q3r_scl");
        ja_e(a, ja_sub_i(31, 31, 48));
        ja_e(a, ja_stp_x(19, 20, 31, 0));
        ja_e(a, ja_stp_x(21, 22, 31, 16));
        ja_e(a, ja_lsr_i(19, 4, 8));
        ja_e(a, ja_fmov_sw(24, 31));
        ja_cbz(a, 19, "q3r_done");
        ja_label(a, "q3r_blk");
        ja_e(a, ja_ldr_w_o(8, 1, 96));
        ja_e(a, ja_ldr_w_o(9, 1, 100));
        ja_e(a, ja_ldr_w_o(10, 1, 104));
        ja_load_u64(a, 11, 0x03030303ULL);
        ja_load_u64(a, 12, 0x0F0F0F0FULL);
        ja_e(a, ja_and_r(13, 8, 12));
        ja_e(a, ja_and_r(15, 10, 11)); ja_e(a, ja_lsl_i(15, 15, 4)); ja_e(a, ja_orr_r(13, 13, 15));
        ja_e(a, ja_str_w_o(13, 31, 32));
        ja_e(a, ja_and_r(13, 9, 12));
        ja_e(a, ja_lsr_i(15, 10, 2)); ja_e(a, ja_and_r(15, 15, 11)); ja_e(a, ja_lsl_i(15, 15, 4)); ja_e(a, ja_orr_r(13, 13, 15));
        ja_e(a, ja_str_w_o(13, 31, 36));
        ja_e(a, ja_lsr_i(13, 8, 4)); ja_e(a, ja_and_r(13, 13, 12));
        ja_e(a, ja_lsr_i(15, 10, 4)); ja_e(a, ja_and_r(15, 15, 11)); ja_e(a, ja_lsl_i(15, 15, 4)); ja_e(a, ja_orr_r(13, 13, 15));
        ja_e(a, ja_str_w_o(13, 31, 40));
        ja_e(a, ja_lsr_i(13, 9, 4)); ja_e(a, ja_and_r(13, 13, 12));
        ja_e(a, ja_lsr_i(15, 10, 6)); ja_e(a, ja_and_r(15, 15, 11)); ja_e(a, ja_lsl_i(15, 15, 4)); ja_e(a, ja_orr_r(13, 13, 15));
        ja_e(a, ja_str_w_o(13, 31, 44));
        ja_e(a, ja_ldr_h_o(25, 1, 108)); ja_e(a, ja_fcvts_h(25, 25));
        ja_e(a, ja_movz(20, 0, 0)); /* is */
        ja_e(a, ja_movz(21, 0, 0)); /* n */
        ja_label(a, "q3r_n");
        ja_e(a, ja_lsl_i(8, 21, 5)); ja_e(a, ja_add_i(8, 8, 32)); ja_e(a, ja_add_r(8, 1, 8));
        ja_e(a, ja_movz(22, 0, 0)); /* sh */
        ja_label(a, "q3r_sh");
        ja_e(a, ja_lsl_i(13, 21, 2));
        ja_e(a, ja_lsr_i(14, 22, 1));
        ja_e(a, ja_add_r(13, 13, 14));
        ja_e(a, ja_movz(12, 1, 0));
        ja_e(a, ja_lslv(13, 12, 13)); /* m */
        for (int hf = 0; hf < 2; hf++) {
            char ll[32], lhm[32];
            snprintf(ll, sizeof(ll), "q3r_h%d_l", hf);
            snprintf(lhm, sizeof(lhm), "q3r_h%d_hm", hf);
            ja_e(a, ja_add_i(11, 31, 32));
            ja_e(a, ja_ldrb_r(11, 11, 20));
            ja_e(a, ja_sub_i(11, 11, 32));
            ja_e(a, ja_scvtf_sw(27, 11)); ja_e(a, ja_fmul_s(27, 25, 27)); /* dl */
            ja_e(a, ja_add_i(20, 20, 1));
            ja_e(a, ja_movz(9, 0, 0));
            ja_label(a, ll);
            ja_e(a, ja_add_i(14, 9, (uint32_t)(hf * 16)));
            ja_e(a, ja_ldrb_r(15, 8, 14));
            ja_e(a, ja_lsrv(15, 15, 22));
            ja_e(a, ja_movz(16, 3, 0));
            ja_e(a, ja_and_r(15, 15, 16));
            ja_e(a, ja_ldrb_r(16, 1, 14)); /* hm[14] */
            ja_e(a, ja_and_r(16, 16, 13));
            ja_cbnz(a, 16, lhm);
            ja_e(a, ja_sub_i(15, 15, 4));
            ja_label(a, lhm);
            ja_e(a, ja_scvtf_sw(28, 15));
            ja_e(a, ja_fmul_s(28, 27, 28));
            ja_e(a, ja_lsl_i(16, 14, 2));
            ja_e(a, ja_ldr_s_r(29, 2, 16));
            ja_e(a, ja_fmul_s(28, 28, 29));
            ja_e(a, ja_fadd_s(24, 24, 28));
            ja_e(a, ja_add_i(9, 9, 1));
            ja_e(a, ja_cmp_i(9, 16)); ja_bcond(a, JA_LT, ll);
        }
        ja_e(a, ja_add_i(2, 2, 128));
        ja_e(a, ja_add_i(22, 22, 2));
        ja_e(a, ja_cmp_i(22, 8)); ja_bcond(a, JA_LT, "q3r_sh");
        ja_e(a, ja_add_i(21, 21, 1));
        ja_e(a, ja_cmp_i(21, 2)); ja_bcond(a, JA_LT, "q3r_n");
        ja_e(a, ja_add_i(1, 1, 110));
        ja_e(a, ja_sub_i(19, 19, 1)); ja_cbnz(a, 19, "q3r_blk");
        ja_label(a, "q3r_done");
        ja_e(a, ja_lsl_i(11, 5, 2));
        ja_e(a, ja_str_s_r2(24, 0, 11));
        ja_e(a, ja_ldp_x(21, 22, 31, 16));
        ja_e(a, ja_ldp_x(19, 20, 31, 0));
        ja_e(a, ja_add_i(31, 31, 48));
        ja_e(a, JA_RET);

        /* IQ4_XS (mode 10): 256 elems / 136 B (d f16, scales_h u16, scales_l[4], qs[128]) */
        {
            static const int8_t kv_nl[16] = {
                -127, -104, -83, -65, -49, -35, -22, -10,
                   1,   13,  25,  38,  53,  69,  89, 113
            };
            uint64_t lut_lo = 0, lut_hi = 0;
            memcpy(&lut_lo, kv_nl, 8);
            memcpy(&lut_hi, kv_nl + 8, 8);
            ja_label(a, "jc_iq4_xs_row");
            ja_cbz(a, 6, "iq4r_scl");
            ja_e(a, ja_sub_i(31, 31, 48));
            ja_e(a, ja_stp_x(19, 20, 31, 0));
            ja_e(a, ja_stp_x(21, 22, 31, 16));
            ja_load_u64(a, 10, lut_lo);
            ja_load_u64(a, 11, lut_hi);
            ja_e(a, ja_stp_x(10, 11, 31, 32));
            ja_e(a, ja_ldr_q(15, 31, 32));     /* v15 = kvalues_iq4nl[16] */
            ja_e(a, ja_movi_16b(14, 0x0FU));
            ja_e(a, ja_lsr_i(22, 7, 20));
            ja_e(a, ja_and_1(22, 22));         /* x22 = has_sdot */
            ja_e(a, ja_lsr_i(19, 4, 8));       /* nb = cols / 256 */
            ja_e(a, ja_fmov_sw(24, 31));       /* s24 = acc */
            ja_cbz(a, 19, "iq4v_done");
            ja_label(a, "iq4v_blk");
            ja_e(a, ja_ldr_h_o(25, 1, 0));
            ja_e(a, ja_fcvts_h(25, 25));       /* s25 = d */
            ja_e(a, ja_movz(10, 2, 0)); ja_e(a, ja_ldrb_r(21, 1, 10));
            ja_e(a, ja_movz(10, 3, 0)); ja_e(a, ja_ldrb_r(11, 1, 10));
            ja_e(a, ja_lsl_i(11, 11, 8)); ja_e(a, ja_orr_r(21, 21, 11)); /* x21 = scales_h */
            ja_e(a, ja_movz(20, 0, 0));        /* ib = 0..7 */
            ja_label(a, "iq4v_ib");
            ja_e(a, ja_lsr_i(10, 20, 1));
            ja_e(a, ja_add_i(10, 10, 4));
            ja_e(a, ja_ldrb_r(10, 1, 10));     /* scales_l[ib>>1] */
            ja_e(a, ja_and_1(11, 20));
            ja_e(a, ja_lsl_i(11, 11, 2));
            ja_e(a, ja_lsrv(10, 10, 11));
            ja_e(a, ja_and_15(10, 10));
            ja_e(a, ja_lsl_i(11, 20, 1));
            ja_e(a, ja_lsrv(11, 21, 11));      /* x21 = scales_h */
            ja_e(a, ja_movz(12, 3, 0));
            ja_e(a, ja_and_r(11, 11, 12));
            ja_e(a, ja_lsl_i(11, 11, 4));
            ja_e(a, ja_orr_r(10, 10, 11));
            ja_e(a, ja_sub_i(10, 10, 32));     /* ls - 32 */
            ja_e(a, ja_scvtf_sw(26, 10));
            ja_e(a, ja_fmul_s(26, 25, 26));    /* dl */
            ja_e(a, ja_lsl_i(12, 20, 4));
            ja_e(a, ja_add_i(12, 12, 8));
            ja_e(a, ja_ldr_q_r(0, 1, 12));     /* qs[ib*16..+15] */
            ja_e(a, ja_and_16b(1, 0, 14));
            ja_e(a, ja_ushr_16b(2, 0, 4));
            ja_e(a, ja_tbl_16b(4, 15, 1));     /* w_lo[16] */
            ja_e(a, ja_tbl_16b(5, 15, 2));     /* w_hi[16] */
            ja_e(a, ja_ldr_q(6, 2, 0));
            ja_e(a, ja_ldr_q(7, 2, 16));
            ja_cbz(a, 22, "iq4v_v8");
            ja_e(a, ja_dup_4s_w(17, 31));
            ja_e(a, ja_sdot_4s(17, 4, 6));
            ja_e(a, ja_sdot_4s(17, 5, 7));
            ja_b(a, "iq4v_rd");
            ja_label(a, "iq4v_v8");
            ja_e(a, ja_smull_8h(17, 4, 6));
            ja_e(a, ja_smull2_8h(18, 4, 6));
            ja_e(a, ja_saddlp_4s(17, 17));
            ja_e(a, ja_saddlp_4s(18, 18));
            ja_e(a, ja_add4s(17, 17, 18));
            ja_e(a, ja_smull_8h(18, 5, 7));
            ja_e(a, ja_smull2_8h(19, 5, 7));
            ja_e(a, ja_saddlp_4s(18, 18));
            ja_e(a, ja_saddlp_4s(19, 19));
            ja_e(a, ja_add4s(17, 17, 18));
            ja_e(a, ja_add4s(17, 17, 19));
            ja_label(a, "iq4v_rd");
            ja_e(a, ja_addv_4s(17, 17));
            ja_e(a, ja_umov_w_s(10, 17, 0));
            ja_e(a, ja_sxtw(10, 10));
            ja_e(a, ja_scvtf_sw(27, 10));
            ja_e(a, ja_fmul_s(27, 27, 26));
            ja_e(a, ja_ldr_s_o(28, 3, 0));
            ja_e(a, ja_fmul_s(27, 27, 28));
            ja_e(a, ja_fadd_s(24, 24, 27));
            ja_e(a, ja_add_i(2, 2, 32));
            ja_e(a, ja_add_i(3, 3, 4));
            ja_e(a, ja_add_i(20, 20, 1));
            ja_e(a, ja_cmp_i(20, 8)); ja_bcond(a, JA_LT, "iq4v_ib");
            ja_e(a, ja_add_i(1, 1, 136));
            ja_e(a, ja_sub_i(19, 19, 1));
            ja_cbnz(a, 19, "iq4v_blk");
            ja_label(a, "iq4v_done");
            ja_e(a, ja_lsl_i(11, 5, 2));
            ja_e(a, ja_str_s_r2(24, 0, 11));
            ja_e(a, ja_ldp_x(21, 22, 31, 16));
            ja_e(a, ja_ldp_x(19, 20, 31, 0));
            ja_e(a, ja_add_i(31, 31, 48));
            ja_e(a, JA_RET);

            ja_label(a, "iq4r_scl");
            ja_e(a, ja_sub_i(31, 31, 48));
            ja_e(a, ja_stp_x(19, 20, 31, 0));
            ja_e(a, ja_stp_x(21, 22, 31, 16));
            ja_load_u64(a, 10, lut_lo);
            ja_load_u64(a, 11, lut_hi);
            ja_e(a, ja_stp_x(10, 11, 31, 32));
            ja_e(a, ja_lsr_i(19, 4, 8));
            ja_e(a, ja_fmov_sw(24, 31));
            ja_cbz(a, 19, "iq4r_done");
            ja_label(a, "iq4r_blk");
            ja_e(a, ja_ldr_h_o(25, 1, 0)); ja_e(a, ja_fcvts_h(25, 25));
            ja_e(a, ja_movz(10, 2, 0)); ja_e(a, ja_ldrb_r(21, 1, 10));
            ja_e(a, ja_movz(10, 3, 0)); ja_e(a, ja_ldrb_r(11, 1, 10));
            ja_e(a, ja_lsl_i(11, 11, 8)); ja_e(a, ja_orr_r(21, 21, 11)); /* x21 = scales_h */
            ja_e(a, ja_movz(20, 0, 0)); /* ib */
            ja_label(a, "iq4r_ib");
            ja_e(a, ja_lsr_i(10, 20, 1)); ja_e(a, ja_add_i(10, 10, 4)); ja_e(a, ja_ldrb_r(10, 1, 10));
            ja_e(a, ja_and_1(11, 20)); ja_e(a, ja_lsl_i(11, 11, 2)); ja_e(a, ja_lsrv(10, 10, 11)); ja_e(a, ja_and_15(10, 10));
            ja_e(a, ja_lsl_i(11, 20, 1)); ja_e(a, ja_lsrv(11, 21, 11));
            ja_e(a, ja_movz(12, 3, 0)); ja_e(a, ja_and_r(11, 11, 12)); ja_e(a, ja_lsl_i(11, 11, 4));
            ja_e(a, ja_orr_r(10, 10, 11)); ja_e(a, ja_sub_i(10, 10, 32));
            ja_e(a, ja_scvtf_sw(26, 10)); ja_e(a, ja_fmul_s(26, 25, 26));
            ja_e(a, ja_lsl_i(12, 20, 4)); ja_e(a, ja_add_i(12, 12, 8)); ja_e(a, ja_add_r(12, 1, 12)); /* qp */
            ja_e(a, ja_fmov_sw(27, 31)); /* bsum */
            ja_e(a, ja_movz(9, 0, 0));
            ja_e(a, ja_add_i(13, 31, 32)); /* lut */
            ja_label(a, "iq4r_j");
            ja_e(a, ja_ldrb_r(14, 12, 9));
            ja_e(a, ja_and_15(15, 14)); ja_e(a, ja_ldrsb_r(15, 13, 15));
            ja_e(a, ja_scvtf_sw(28, 15)); ja_e(a, ja_lsl_i(16, 9, 2)); ja_e(a, ja_ldr_s_r(29, 2, 16));
            ja_e(a, ja_fmul_s(28, 28, 29)); ja_e(a, ja_fadd_s(27, 27, 28));
            ja_e(a, ja_lsr_i(15, 14, 4)); ja_e(a, ja_ldrsb_r(15, 13, 15));
            ja_e(a, ja_scvtf_sw(28, 15)); ja_e(a, ja_add_i(16, 9, 16)); ja_e(a, ja_lsl_i(16, 16, 2)); ja_e(a, ja_ldr_s_r(29, 2, 16));
            ja_e(a, ja_fmul_s(28, 28, 29)); ja_e(a, ja_fadd_s(27, 27, 28));
            ja_e(a, ja_add_i(9, 9, 1)); ja_e(a, ja_cmp_i(9, 16)); ja_bcond(a, JA_LT, "iq4r_j");
            ja_e(a, ja_fmul_s(27, 26, 27)); ja_e(a, ja_fadd_s(24, 24, 27));
            ja_e(a, ja_add_i(2, 2, 128));
            ja_e(a, ja_add_i(20, 20, 1)); ja_e(a, ja_cmp_i(20, 8)); ja_bcond(a, JA_LT, "iq4r_ib");
            ja_e(a, ja_add_i(1, 1, 136));
            ja_e(a, ja_sub_i(19, 19, 1)); ja_cbnz(a, 19, "iq4r_blk");
            ja_label(a, "iq4r_done");
            ja_e(a, ja_lsl_i(11, 5, 2));
            ja_e(a, ja_str_s_r2(24, 0, 11));
            ja_e(a, ja_ldp_x(21, 22, 31, 16));
            ja_e(a, ja_ldp_x(19, 20, 31, 0));
            ja_e(a, ja_add_i(31, 31, 48));
            ja_e(a, JA_RET);

            /* IQ4_NL (mode 11, GGUF typ=20): 32 elems / 18 B (d f16, qs[16]) */
            ja_label(a, "jc_iq4_nl_row");
            ja_cbz(a, 6, "inlr_scl");
            ja_e(a, ja_sub_i(31, 31, 16));
            ja_load_u64(a, 10, lut_lo);
            ja_load_u64(a, 11, lut_hi);
            ja_e(a, ja_stp_x(10, 11, 31, 0));
            ja_e(a, ja_ldr_q(15, 31, 0));      /* v15 = kvalues_iq4nl[16] */
            ja_e(a, ja_movi_16b(14, 0x0FU));
            ja_e(a, ja_lsr_i(13, 7, 20));
            ja_e(a, ja_and_1(13, 13));         /* x13 = has_sdot */
            ja_e(a, ja_lsr_i(9, 4, 5));        /* nb = cols / 32 */
            ja_e(a, ja_fmov_sw(24, 31));
            ja_cbz(a, 9, "inlv_done");
            ja_label(a, "inlv_blk");
            ja_e(a, ja_ldr_h_o(25, 1, 0));
            ja_e(a, ja_fcvts_h(25, 25));
            ja_e(a, ja_add_i(10, 1, 2));
            ja_e(a, ja_ldr_q(0, 10, 0));
            ja_e(a, ja_and_16b(1, 0, 14));
            ja_e(a, ja_ushr_16b(2, 0, 4));
            ja_e(a, ja_tbl_16b(4, 15, 1));
            ja_e(a, ja_tbl_16b(5, 15, 2));
            ja_e(a, ja_ldr_q(6, 2, 0));
            ja_e(a, ja_ldr_q(7, 2, 16));
            ja_cbz(a, 13, "inlv_v8");
            ja_e(a, ja_dup_4s_w(17, 31));
            ja_e(a, ja_sdot_4s(17, 4, 6));
            ja_e(a, ja_sdot_4s(17, 5, 7));
            ja_b(a, "inlv_rd");
            ja_label(a, "inlv_v8");
            ja_e(a, ja_smull_8h(17, 4, 6));
            ja_e(a, ja_smull2_8h(18, 4, 6));
            ja_e(a, ja_saddlp_4s(17, 17));
            ja_e(a, ja_saddlp_4s(18, 18));
            ja_e(a, ja_add4s(17, 17, 18));
            ja_e(a, ja_smull_8h(18, 5, 7));
            ja_e(a, ja_smull2_8h(19, 5, 7));
            ja_e(a, ja_saddlp_4s(18, 18));
            ja_e(a, ja_saddlp_4s(19, 19));
            ja_e(a, ja_add4s(17, 17, 18));
            ja_e(a, ja_add4s(17, 17, 19));
            ja_label(a, "inlv_rd");
            ja_e(a, ja_addv_4s(17, 17));
            ja_e(a, ja_umov_w_s(10, 17, 0));
            ja_e(a, ja_sxtw(10, 10));
            ja_e(a, ja_scvtf_sw(26, 10));
            ja_e(a, ja_ldr_s_o(27, 3, 0));
            ja_e(a, ja_fmul_s(26, 26, 25));
            ja_e(a, ja_fmul_s(26, 26, 27));
            ja_e(a, ja_fadd_s(24, 24, 26));
            ja_e(a, ja_add_i(1, 1, 18));
            ja_e(a, ja_add_i(2, 2, 32));
            ja_e(a, ja_add_i(3, 3, 4));
            ja_e(a, ja_sub_i(9, 9, 1));
            ja_cbnz(a, 9, "inlv_blk");
            ja_label(a, "inlv_done");
            ja_e(a, ja_lsl_i(11, 5, 2));
            ja_e(a, ja_str_s_r2(24, 0, 11));
            ja_e(a, ja_add_i(31, 31, 16));
            ja_e(a, JA_RET);

            ja_label(a, "inlr_scl");
            ja_e(a, ja_sub_i(31, 31, 16));
            ja_load_u64(a, 10, lut_lo);
            ja_load_u64(a, 11, lut_hi);
            ja_e(a, ja_stp_x(10, 11, 31, 0));
            ja_e(a, ja_lsr_i(9, 4, 5));
            ja_e(a, ja_fmov_sw(24, 31));
            ja_cbz(a, 9, "inlr_done");
            ja_label(a, "inlr_blk");
            ja_e(a, ja_ldr_h_o(25, 1, 0)); ja_e(a, ja_fcvts_h(25, 25));
            ja_e(a, ja_fmov_sw(26, 31));
            ja_e(a, ja_add_i(12, 1, 2));
            ja_e(a, ja_add_i(10, 31, 0)); /* x10 = SP (LDRSB rn=31 means XZR!) */
            ja_e(a, ja_movz(13, 0, 0));
            ja_label(a, "inlr_j");
            ja_e(a, ja_ldrb_r(14, 12, 13));
            ja_e(a, ja_and_15(15, 14)); ja_e(a, ja_ldrsb_r(15, 10, 15));
            ja_e(a, ja_scvtf_sw(27, 15)); ja_e(a, ja_lsl_i(16, 13, 2)); ja_e(a, ja_ldr_s_r(28, 2, 16));
            ja_e(a, ja_fmul_s(27, 27, 28)); ja_e(a, ja_fadd_s(26, 26, 27));
            ja_e(a, ja_lsr_i(15, 14, 4)); ja_e(a, ja_ldrsb_r(15, 10, 15));
            ja_e(a, ja_scvtf_sw(27, 15)); ja_e(a, ja_add_i(16, 13, 16)); ja_e(a, ja_lsl_i(16, 16, 2)); ja_e(a, ja_ldr_s_r(28, 2, 16));
            ja_e(a, ja_fmul_s(27, 27, 28)); ja_e(a, ja_fadd_s(26, 26, 27));
            ja_e(a, ja_add_i(13, 13, 1)); ja_e(a, ja_cmp_i(13, 16)); ja_bcond(a, JA_LT, "inlr_j");
            ja_e(a, ja_fmul_s(26, 25, 26)); ja_e(a, ja_fadd_s(24, 24, 26));
            ja_e(a, ja_add_i(1, 1, 18)); ja_e(a, ja_add_i(2, 2, 128));
            ja_e(a, ja_sub_i(9, 9, 1)); ja_cbnz(a, 9, "inlr_blk");
            ja_label(a, "inlr_done");
            ja_e(a, ja_lsl_i(11, 5, 2));
            ja_e(a, ja_str_s_r2(24, 0, 11));
            ja_e(a, ja_add_i(31, 31, 16));
            ja_e(a, JA_RET);

            /* v2 NEON-transposed 4-row IQ4_NL kernel (mode 11, 32 elems / 18 B) */
            ja_label(a, "jc_iq4_nl_4row");
            ja_e(a, ja_sub_i(31, 31, 64));
            ja_e(a, ja_stp_x(19, 20, 31, 0));
            ja_e(a, ja_stp_x(21, 22, 31, 16));
            ja_e(a, ja_stp_x(23, 24, 31, 32));
            ja_load_u64(a, 10, lut_lo);
            ja_load_u64(a, 11, lut_hi);
            ja_e(a, ja_stp_x(10, 11, 31, 48));
            ja_e(a, ja_ldr_q(15, 31, 48));      /* v15 = kvalues_iq4nl[16] */
            ja_e(a, ja_mov(19, 1));
            ja_e(a, ja_add_r(20, 19, 7));
            ja_e(a, ja_add_r(21, 20, 7));
            ja_e(a, ja_add_r(22, 21, 7));
            ja_e(a, ja_lsr_i(23, 4, 5));         /* nb = cols / 32 */
            ja_e(a, ja_movi_16b(14, 0x0FU));
            ja_e(a, ja_movi_16b(24, 0));         /* v24.4s = acc */
            ja_cbz(a, 23, "inlf_done");
            ja_label(a, "inlf_blk");
            ja_e(a, ja_ldr_q(6, 2, 0));
            ja_e(a, ja_ldr_q(7, 2, 16));
            for (int r = 0; r < 4; r++) {
                int wr = 19 + r;
                ja_e(a, ja_ldr_h_o(25, wr, 0)); ja_e(a, ja_fcvts_h(25, 25)); ja_e(a, ja_ins_s_s(26, 25, r, 0));
                ja_e(a, ja_add_i(10, wr, 2));
                ja_e(a, ja_ldr_q(0, 10, 0));
                ja_e(a, ja_and_16b(1, 0, 14));
                ja_e(a, ja_ushr_16b(2, 0, 4));
                ja_e(a, ja_tbl_16b(4, 15, 1));
                ja_e(a, ja_tbl_16b(5, 15, 2));
                ja_e(a, ja_dup_4s_w(16 + r, 31));
                ja_e(a, ja_sdot_4s(16 + r, 4, 6));
                ja_e(a, ja_sdot_4s(16 + r, 5, 7));
            }
            ja_e(a, ja_addp_4s(28, 16, 17));
            ja_e(a, ja_addp_4s(29, 18, 19));
            ja_e(a, ja_addp_4s(28, 28, 29));
            ja_e(a, ja_scvtf_4s(28, 28));
            ja_e(a, ja_ldr_s_o(27, 3, 0)); ja_e(a, ja_dup_4s_s0(27, 27));
            ja_e(a, ja_fmul_4s(28, 28, 26));
            ja_e(a, ja_fmul_4s(28, 28, 27));
            ja_e(a, ja_fadd_4s(24, 24, 28));
            ja_e(a, ja_add_i(19, 19, 18));
            ja_e(a, ja_add_i(20, 20, 18));
            ja_e(a, ja_add_i(21, 21, 18));
            ja_e(a, ja_add_i(22, 22, 18));
            ja_e(a, ja_add_i(2, 2, 32));
            ja_e(a, ja_add_i(3, 3, 4));
            ja_e(a, ja_sub_i(23, 23, 1));
            ja_cbnz(a, 23, "inlf_blk");
            ja_label(a, "inlf_done");
            ja_e(a, ja_lsl_i(11, 5, 2));
            ja_e(a, ja_add_r(11, 0, 11));
            ja_e(a, ja_str_q(24, 11, 0));
            ja_e(a, ja_ldp_x(23, 24, 31, 32));
            ja_e(a, ja_ldp_x(21, 22, 31, 16));
            ja_e(a, ja_ldp_x(19, 20, 31, 0));
            ja_e(a, ja_add_i(31, 31, 64));
            ja_e(a, JA_RET);
        }

        /* Q4_1 (mode 12, GGUF typ=3): 32 elems / 20 B (d f16, m f16, qs[16]) */
        ja_label(a, "jc_q4_1_row");
        ja_cbz(a, 6, "q41r_scl");
        ja_e(a, ja_lsr_i(13, 7, 20));
        ja_e(a, ja_and_1(13, 13));             /* x13 = has_sdot */
        ja_e(a, ja_lsr_i(9, 4, 5));            /* nb = cols / 32 */
        ja_e(a, ja_movi_16b(14, 0x0FU));
        ja_e(a, ja_fmov_sw(24, 31));
        ja_cbz(a, 9, "q41v_done");
        ja_label(a, "q41v_blk");
        ja_e(a, ja_ldr_h_o(25, 1, 0)); ja_e(a, ja_fcvts_h(25, 25)); /* d */
        ja_e(a, ja_ldr_h_o(26, 1, 2)); ja_e(a, ja_fcvts_h(26, 26)); /* m */
        ja_e(a, ja_add_i(10, 1, 4));
        ja_e(a, ja_ldr_q(0, 10, 0));
        ja_e(a, ja_and_16b(1, 0, 14));         /* lo 0..15 */
        ja_e(a, ja_ushr_16b(2, 0, 4));         /* hi 0..15 */
        ja_e(a, ja_ldr_q(6, 2, 0));
        ja_e(a, ja_ldr_q(7, 2, 16));
        ja_cbz(a, 13, "q41v_v8");
        ja_e(a, ja_dup_4s_w(17, 31));
        ja_e(a, ja_sdot_4s(17, 1, 6));
        ja_e(a, ja_sdot_4s(17, 2, 7));
        ja_b(a, "q41v_rd");
        ja_label(a, "q41v_v8");
        ja_e(a, ja_smull_8h(17, 1, 6));
        ja_e(a, ja_smull2_8h(18, 1, 6));
        ja_e(a, ja_saddlp_4s(17, 17));
        ja_e(a, ja_saddlp_4s(18, 18));
        ja_e(a, ja_add4s(17, 17, 18));
        ja_e(a, ja_smull_8h(18, 2, 7));
        ja_e(a, ja_smull2_8h(19, 2, 7));
        ja_e(a, ja_saddlp_4s(18, 18));
        ja_e(a, ja_saddlp_4s(19, 19));
        ja_e(a, ja_add4s(17, 17, 18));
        ja_e(a, ja_add4s(17, 17, 19));
        ja_label(a, "q41v_rd");
        ja_e(a, ja_addv_4s(17, 17));
        ja_e(a, ja_umov_w_s(10, 17, 0));
        ja_e(a, ja_sxtw(10, 10));
        ja_e(a, ja_scvtf_sw(27, 10));
        ja_e(a, ja_fmul_s(27, 27, 25));        /* d * dot */
        ja_e(a, ja_ldr_w_o(11, 6, 0));         /* act_sum[b] */
        ja_e(a, ja_sxtw(11, 11));
        ja_e(a, ja_scvtf_sw(28, 11));
        ja_e(a, ja_fmul_s(28, 28, 26));        /* m * act_sum */
        ja_e(a, ja_fadd_s(27, 27, 28));
        ja_e(a, ja_ldr_s_o(28, 3, 0));         /* act_sc[b] */
        ja_e(a, ja_fmul_s(27, 27, 28));
        ja_e(a, ja_fadd_s(24, 24, 27));
        ja_e(a, ja_add_i(1, 1, 20));
        ja_e(a, ja_add_i(2, 2, 32));
        ja_e(a, ja_add_i(3, 3, 4));
        ja_e(a, ja_add_i(6, 6, 4));
        ja_e(a, ja_sub_i(9, 9, 1));
        ja_cbnz(a, 9, "q41v_blk");
        ja_label(a, "q41v_done");
        ja_e(a, ja_lsl_i(11, 5, 2));
        ja_e(a, ja_str_s_r2(24, 0, 11));
        ja_e(a, JA_RET);

        ja_label(a, "q41r_scl");
        ja_e(a, ja_lsr_i(9, 4, 5));
        ja_e(a, ja_fmov_sw(24, 31));
        ja_cbz(a, 9, "q41r_done");
        ja_label(a, "q41r_blk");
        ja_e(a, ja_ldr_h_o(25, 1, 0)); ja_e(a, ja_fcvts_h(25, 25));
        ja_e(a, ja_ldr_h_o(26, 1, 2)); ja_e(a, ja_fcvts_h(26, 26));
        ja_e(a, ja_fmov_sw(27, 31));           /* bsum */
        ja_e(a, ja_fmov_sw(28, 31));           /* xsum */
        ja_e(a, ja_add_i(12, 1, 4));
        ja_e(a, ja_movz(13, 0, 0));
        ja_label(a, "q41r_j");
        ja_e(a, ja_ldrb_r(14, 12, 13));
        ja_e(a, ja_and_15(15, 14)); ja_e(a, ja_scvtf_sw(29, 15));
        ja_e(a, ja_lsl_i(16, 13, 2)); ja_e(a, ja_ldr_s_r(30, 2, 16));
        ja_e(a, ja_fadd_s(28, 28, 30)); ja_e(a, ja_fmul_s(29, 29, 30)); ja_e(a, ja_fadd_s(27, 27, 29));
        ja_e(a, ja_lsr_i(15, 14, 4)); ja_e(a, ja_scvtf_sw(29, 15));
        ja_e(a, ja_add_i(16, 13, 16)); ja_e(a, ja_lsl_i(16, 16, 2)); ja_e(a, ja_ldr_s_r(30, 2, 16));
        ja_e(a, ja_fadd_s(28, 28, 30)); ja_e(a, ja_fmul_s(29, 29, 30)); ja_e(a, ja_fadd_s(27, 27, 29));
        ja_e(a, ja_add_i(13, 13, 1)); ja_e(a, ja_cmp_i(13, 16)); ja_bcond(a, JA_LT, "q41r_j");
        ja_e(a, ja_fmul_s(27, 25, 27)); ja_e(a, ja_fmul_s(28, 26, 28));
        ja_e(a, ja_fadd_s(27, 27, 28)); ja_e(a, ja_fadd_s(24, 24, 27));
        ja_e(a, ja_add_i(1, 1, 20)); ja_e(a, ja_add_i(2, 2, 128));
        ja_e(a, ja_sub_i(9, 9, 1)); ja_cbnz(a, 9, "q41r_blk");
        ja_label(a, "q41r_done");
        ja_e(a, ja_lsl_i(11, 5, 2));
        ja_e(a, ja_str_s_r2(24, 0, 11));
        ja_e(a, JA_RET);

        /* Q5_1 (mode 13, GGUF typ=7): 32 elems / 24 B (d f16, m f16, qh u32, qs[16]) */
        ja_label(a, "jc_q5_1_row");
        ja_cbz(a, 6, "q51r_scl");
        ja_e(a, ja_sub_i(31, 31, 64));
        ja_load_u64(a, 10, 0x8040201008040201ULL);
        ja_e(a, ja_stp_x(10, 10, 31, 32));
        ja_e(a, ja_ldr_q(13, 31, 32));         /* v13 = bit masks [1,2,4,8,16,32,64,128]x2 */
        ja_e(a, ja_movi_16b(14, 0x0FU));
        ja_e(a, ja_movi_16b(15, 0x10U));
        ja_load_u64(a, 17, 0x0101010101010101ULL);
        ja_e(a, ja_lsr_i(13, 7, 20));
        ja_e(a, ja_and_1(13, 13));             /* x13 = has_sdot */
        ja_e(a, ja_lsr_i(9, 4, 5));
        ja_e(a, ja_fmov_sw(24, 31));
        ja_cbz(a, 9, "q51v_done");
        ja_label(a, "q51v_blk");
        ja_e(a, ja_ldr_h_o(25, 1, 0)); ja_e(a, ja_fcvts_h(25, 25)); /* d */
        ja_e(a, ja_ldr_h_o(26, 1, 2)); ja_e(a, ja_fcvts_h(26, 26)); /* m */
        ja_e(a, ja_ldr_w_o(10, 1, 4));         /* qh u32 */
        ja_e(a, ja_and_ff(11, 10)); ja_e(a, ja_mul(11, 11, 17));
        ja_e(a, ja_lsr_i(12, 10, 8)); ja_e(a, ja_and_ff(12, 12)); ja_e(a, ja_mul(12, 12, 17));
        ja_e(a, ja_stp_x(11, 12, 31, 0));
        ja_e(a, ja_lsr_i(11, 10, 16)); ja_e(a, ja_and_ff(11, 11)); ja_e(a, ja_mul(11, 11, 17));
        ja_e(a, ja_lsr_i(12, 10, 24)); ja_e(a, ja_and_ff(12, 12)); ja_e(a, ja_mul(12, 12, 17));
        ja_e(a, ja_stp_x(11, 12, 31, 16));
        ja_e(a, ja_ldr_q(8, 31, 0));
        ja_e(a, ja_cmtst_16b(8, 8, 13));
        ja_e(a, ja_and_16b(8, 8, 15));
        ja_e(a, ja_ldr_q(9, 31, 16));
        ja_e(a, ja_cmtst_16b(9, 9, 13));
        ja_e(a, ja_and_16b(9, 9, 15));
        ja_e(a, ja_add_i(10, 1, 8));
        ja_e(a, ja_ldr_q(0, 10, 0));
        ja_e(a, ja_and_16b(1, 0, 14));
        ja_e(a, ja_orr_16b(1, 1, 8));          /* lo 0..31 */
        ja_e(a, ja_ushr_16b(2, 0, 4));
        ja_e(a, ja_orr_16b(2, 2, 9));          /* hi 0..31 */
        ja_e(a, ja_ldr_q(6, 2, 0));
        ja_e(a, ja_ldr_q(7, 2, 16));
        ja_cbz(a, 13, "q51v_v8");
        ja_e(a, ja_dup_4s_w(17, 31));
        ja_e(a, ja_sdot_4s(17, 1, 6));
        ja_e(a, ja_sdot_4s(17, 2, 7));
        ja_b(a, "q51v_rd");
        ja_label(a, "q51v_v8");
        ja_e(a, ja_smull_8h(17, 1, 6));
        ja_e(a, ja_smull2_8h(18, 1, 6));
        ja_e(a, ja_saddlp_4s(17, 17));
        ja_e(a, ja_saddlp_4s(18, 18));
        ja_e(a, ja_add4s(17, 17, 18));
        ja_e(a, ja_smull_8h(18, 2, 7));
        ja_e(a, ja_smull2_8h(19, 2, 7));
        ja_e(a, ja_saddlp_4s(18, 18));
        ja_e(a, ja_saddlp_4s(19, 19));
        ja_e(a, ja_add4s(17, 17, 18));
        ja_e(a, ja_add4s(17, 17, 19));
        ja_label(a, "q51v_rd");
        ja_e(a, ja_addv_4s(17, 17));
        ja_e(a, ja_umov_w_s(10, 17, 0));
        ja_e(a, ja_sxtw(10, 10));
        ja_e(a, ja_scvtf_sw(27, 10));
        ja_e(a, ja_fmul_s(27, 27, 25));
        ja_e(a, ja_ldr_w_o(11, 6, 0));
        ja_e(a, ja_sxtw(11, 11));
        ja_e(a, ja_scvtf_sw(28, 11));
        ja_e(a, ja_fmul_s(28, 28, 26));
        ja_e(a, ja_fadd_s(27, 27, 28));
        ja_e(a, ja_ldr_s_o(28, 3, 0));
        ja_e(a, ja_fmul_s(27, 27, 28));
        ja_e(a, ja_fadd_s(24, 24, 27));
        ja_e(a, ja_add_i(1, 1, 24));
        ja_e(a, ja_add_i(2, 2, 32));
        ja_e(a, ja_add_i(3, 3, 4));
        ja_e(a, ja_add_i(6, 6, 4));
        ja_e(a, ja_sub_i(9, 9, 1));
        ja_cbnz(a, 9, "q51v_blk");
        ja_label(a, "q51v_done");
        ja_e(a, ja_lsl_i(11, 5, 2));
        ja_e(a, ja_str_s_r2(24, 0, 11));
        ja_e(a, ja_add_i(31, 31, 64));
        ja_e(a, JA_RET);

        ja_label(a, "q51r_scl");
        ja_e(a, ja_lsr_i(9, 4, 5));
        ja_e(a, ja_fmov_sw(24, 31));
        ja_cbz(a, 9, "q51r_done");
        ja_label(a, "q51r_blk");
        ja_e(a, ja_ldr_h_o(25, 1, 0)); ja_e(a, ja_fcvts_h(25, 25));
        ja_e(a, ja_ldr_h_o(26, 1, 2)); ja_e(a, ja_fcvts_h(26, 26));
        ja_e(a, ja_ldr_w_o(10, 1, 4));         /* qh */
        ja_e(a, ja_fmov_sw(27, 31));
        ja_e(a, ja_fmov_sw(28, 31));
        ja_e(a, ja_add_i(12, 1, 8));
        ja_e(a, ja_movz(13, 0, 0));
        ja_label(a, "q51r_j");
        ja_e(a, ja_ldrb_r(14, 12, 13));
        ja_e(a, ja_and_15(15, 14));
        ja_e(a, ja_lsrv(11, 10, 13)); ja_e(a, ja_and_1(11, 11)); ja_e(a, ja_lsl_i(11, 11, 4));
        ja_e(a, ja_orr_r(15, 15, 11)); ja_e(a, ja_scvtf_sw(29, 15));
        ja_e(a, ja_lsl_i(16, 13, 2)); ja_e(a, ja_ldr_s_r(30, 2, 16));
        ja_e(a, ja_fadd_s(28, 28, 30)); ja_e(a, ja_fmul_s(29, 29, 30)); ja_e(a, ja_fadd_s(27, 27, 29));
        ja_e(a, ja_lsr_i(15, 14, 4));
        ja_e(a, ja_add_i(16, 13, 16));
        ja_e(a, ja_lsrv(11, 10, 16)); ja_e(a, ja_and_1(11, 11)); ja_e(a, ja_lsl_i(11, 11, 4));
        ja_e(a, ja_orr_r(15, 15, 11)); ja_e(a, ja_scvtf_sw(29, 15));
        ja_e(a, ja_lsl_i(16, 16, 2)); ja_e(a, ja_ldr_s_r(30, 2, 16));
        ja_e(a, ja_fadd_s(28, 28, 30)); ja_e(a, ja_fmul_s(29, 29, 30)); ja_e(a, ja_fadd_s(27, 27, 29));
        ja_e(a, ja_add_i(13, 13, 1)); ja_e(a, ja_cmp_i(13, 16)); ja_bcond(a, JA_LT, "q51r_j");
        ja_e(a, ja_fmul_s(27, 25, 27)); ja_e(a, ja_fmul_s(28, 26, 28));
        ja_e(a, ja_fadd_s(27, 27, 28)); ja_e(a, ja_fadd_s(24, 24, 27));
        ja_e(a, ja_add_i(1, 1, 24)); ja_e(a, ja_add_i(2, 2, 128));
        ja_e(a, ja_sub_i(9, 9, 1)); ja_cbnz(a, 9, "q51r_blk");
        ja_label(a, "q51r_done");
        ja_e(a, ja_lsl_i(11, 5, 2));
        ja_e(a, ja_str_s_r2(24, 0, 11));
        ja_e(a, JA_RET);

        /* Q5_K (mode 14, GGUF typ=13): 256 elems / 176 B (d f16, dmin f16, scales[12], qh[32], qs[128]) */
        ja_label(a, "jc_q5_k_row");
        ja_cbz(a, 6, "q5kr_scl");
        ja_e(a, ja_sub_i(31, 31, 32));
        ja_e(a, ja_stp_x(19, 20, 31, 0));
        ja_e(a, ja_stp_x(21, 22, 31, 16));
        ja_e(a, ja_lsr_i(22, 7, 20));
        ja_e(a, ja_and_1(22, 22));             /* x22 = has_sdot */
        ja_e(a, ja_movi_16b(14, 0x0FU));
        ja_e(a, ja_movi_16b(15, 0x10U));
        ja_e(a, ja_lsr_i(8, 4, 8));            /* nb = cols / 256 */
        ja_e(a, ja_fmov_sw(24, 31));
        ja_cbz(a, 8, "q5kv_done");
        ja_label(a, "q5kv_blk");
        ja_e(a, ja_ldr_h_o(25, 1, 0)); ja_e(a, ja_fcvts_h(25, 25)); /* d */
        ja_e(a, ja_ldr_h_o(26, 1, 2)); ja_e(a, ja_fcvts_h(26, 26)); /* dmin */
        ja_e(a, ja_add_i(19, 1, 4));           /* scales[12] */
        ja_e(a, ja_ldr_q(10, 1, 16));          /* qh[0..15] */
        ja_e(a, ja_ldr_q(11, 1, 32));          /* qh[16..31] */
        ja_e(a, ja_add_i(20, 1, 48));          /* ql = qs[128] */
        ja_e(a, ja_movz(21, 0, 0));            /* isb = 0,2,4,6 */
        ja_label(a, "q5kv_ch");
        ja_e(a, ja_cmp_i(21, 4)); ja_bcond(a, JA_GE, "q5kv_hi");
        ja_e(a, ja_ldrb_r(12, 19, 21)); ja_e(a, 0x9240158CU);
        ja_e(a, ja_add_i(10, 21, 4)); ja_e(a, ja_ldrb_r(13, 19, 10)); ja_e(a, 0x924015ADU);
        ja_e(a, ja_add_i(10, 21, 1)); ja_e(a, ja_ldrb_r(14, 19, 10)); ja_e(a, 0x924015CEU);
        ja_e(a, ja_add_i(10, 21, 5)); ja_e(a, ja_ldrb_r(15, 19, 10)); ja_e(a, 0x924015EFU);
        ja_b(a, "q5kv_sc_ok");
        ja_label(a, "q5kv_hi");
        ja_e(a, ja_add_i(10, 21, 4)); ja_e(a, ja_ldrb_r(11, 19, 10));
        ja_e(a, 0x92400D6CU); /* x12 = sc[isb+4] & 15 */
        ja_e(a, ja_sub_i(10, 21, 4)); ja_e(a, ja_ldrb_r(16, 19, 10));
        ja_e(a, ja_lsr_i(16, 16, 6)); ja_e(a, ja_lsl_i(16, 16, 4)); ja_e(a, ja_orr_r(12, 12, 16));
        ja_e(a, ja_lsr_i(13, 11, 4));
        ja_e(a, ja_ldrb_r(16, 19, 21));
        ja_e(a, ja_lsr_i(16, 16, 6)); ja_e(a, ja_lsl_i(16, 16, 4)); ja_e(a, ja_orr_r(13, 13, 16));
        ja_e(a, ja_add_i(10, 21, 5)); ja_e(a, ja_ldrb_r(11, 19, 10));
        ja_e(a, 0x92400D6EU);
        ja_e(a, ja_sub_i(10, 21, 3)); ja_e(a, ja_ldrb_r(16, 19, 10));
        ja_e(a, ja_lsr_i(16, 16, 6)); ja_e(a, ja_lsl_i(16, 16, 4)); ja_e(a, ja_orr_r(14, 14, 16));
        ja_e(a, ja_lsr_i(15, 11, 4));
        ja_e(a, ja_add_i(10, 21, 1)); ja_e(a, ja_ldrb_r(16, 19, 10));
        ja_e(a, ja_lsr_i(16, 16, 6)); ja_e(a, ja_lsl_i(16, 16, 4)); ja_e(a, ja_orr_r(15, 15, 16));
        ja_label(a, "q5kv_sc_ok");
        /* u1 = 1 << isb, u2 = 2 << isb */
        ja_e(a, ja_movz(11, 1, 0)); ja_e(a, ja_lslv(10, 11, 21));
        ja_e(a, ja_dup_16b_w(8, 10));          /* v8 = u1 */
        ja_e(a, ja_lsl_i(10, 10, 1));
        ja_e(a, ja_dup_16b_w(9, 10));          /* v9 = u2 */
        ja_e(a, ja_ldr_q(0, 20, 0));
        ja_e(a, ja_ldr_q(1, 20, 16));
        ja_e(a, ja_and_16b(2, 0, 14));
        ja_e(a, ja_cmtst_16b(12, 10, 8)); ja_e(a, ja_and_16b(12, 12, 15)); ja_e(a, ja_orr_16b(2, 2, 12));
        ja_e(a, ja_and_16b(3, 1, 14));
        ja_e(a, ja_cmtst_16b(12, 11, 8)); ja_e(a, ja_and_16b(12, 12, 15)); ja_e(a, ja_orr_16b(3, 3, 12));
        ja_e(a, ja_ushr_16b(4, 0, 4));
        ja_e(a, ja_cmtst_16b(12, 10, 9)); ja_e(a, ja_and_16b(12, 12, 15)); ja_e(a, ja_orr_16b(4, 4, 12));
        ja_e(a, ja_ushr_16b(5, 1, 4));
        ja_e(a, ja_cmtst_16b(12, 11, 9)); ja_e(a, ja_and_16b(12, 12, 15)); ja_e(a, ja_orr_16b(5, 5, 12));
        /* Sub-block isb: act[0..31] */
        ja_e(a, ja_ldr_q(6, 2, 0));
        ja_e(a, ja_ldr_q(7, 2, 16));
        ja_cbz(a, 22, "q5kv_a_v8");
        ja_e(a, ja_dup_4s_w(16, 31));
        ja_e(a, ja_sdot_4s(16, 2, 6));
        ja_e(a, ja_sdot_4s(16, 3, 7));
        ja_b(a, "q5kv_a_red");
        ja_label(a, "q5kv_a_v8");
        ja_e(a, ja_smull_8h(16, 2, 6));
        ja_e(a, ja_smull2_8h(17, 2, 6));
        ja_e(a, ja_saddlp_4s(18, 16));
        ja_e(a, ja_saddlp_4s(19, 17));
        ja_e(a, ja_add4s(16, 18, 19));
        ja_e(a, ja_smull_8h(17, 3, 7));
        ja_e(a, ja_smull2_8h(18, 3, 7));
        ja_e(a, ja_saddlp_4s(19, 17));
        ja_e(a, ja_saddlp_4s(20, 18));
        ja_e(a, ja_add4s(16, 16, 19));
        ja_e(a, ja_add4s(16, 16, 20));
        ja_label(a, "q5kv_a_red");
        ja_e(a, ja_addv_4s(16, 16));
        ja_e(a, ja_umov_w_s(10, 16, 0));
        ja_e(a, ja_sxtw(10, 10));
        ja_e(a, ja_mul(10, 12, 10));
        ja_e(a, ja_scvtf_sw(27, 10));
        ja_e(a, ja_fmul_s(27, 27, 25));
        ja_e(a, ja_ldr_w_o(11, 6, 0));
        ja_e(a, ja_sxtw(11, 11));
        ja_e(a, ja_mul(11, 13, 11));
        ja_e(a, ja_scvtf_sw(28, 11));
        ja_e(a, ja_fmul_s(28, 28, 26));
        ja_e(a, ja_fsub_s(27, 27, 28));
        ja_e(a, ja_ldr_s_o(28, 3, 0));
        ja_e(a, ja_fmul_s(27, 27, 28));
        ja_e(a, ja_fadd_s(24, 24, 27));
        /* Sub-block isb+1: act[32..63] */
        ja_e(a, ja_ldr_q(6, 2, 32));
        ja_e(a, ja_ldr_q(7, 2, 48));
        ja_cbz(a, 22, "q5kv_b_v8");
        ja_e(a, ja_dup_4s_w(16, 31));
        ja_e(a, ja_sdot_4s(16, 4, 6));
        ja_e(a, ja_sdot_4s(16, 5, 7));
        ja_b(a, "q5kv_b_red");
        ja_label(a, "q5kv_b_v8");
        ja_e(a, ja_smull_8h(16, 4, 6));
        ja_e(a, ja_smull2_8h(17, 4, 6));
        ja_e(a, ja_saddlp_4s(18, 16));
        ja_e(a, ja_saddlp_4s(19, 17));
        ja_e(a, ja_add4s(16, 18, 19));
        ja_e(a, ja_smull_8h(17, 5, 7));
        ja_e(a, ja_smull2_8h(18, 5, 7));
        ja_e(a, ja_saddlp_4s(19, 17));
        ja_e(a, ja_saddlp_4s(20, 18));
        ja_e(a, ja_add4s(16, 16, 19));
        ja_e(a, ja_add4s(16, 16, 20));
        ja_label(a, "q5kv_b_red");
        ja_e(a, ja_addv_4s(16, 16));
        ja_e(a, ja_umov_w_s(10, 16, 0));
        ja_e(a, ja_sxtw(10, 10));
        ja_e(a, ja_mul(10, 14, 10));
        ja_e(a, ja_scvtf_sw(27, 10));
        ja_e(a, ja_fmul_s(27, 27, 25));
        ja_e(a, ja_ldr_w_o(11, 6, 4));
        ja_e(a, ja_sxtw(11, 11));
        ja_e(a, ja_mul(11, 15, 11));
        ja_e(a, ja_scvtf_sw(28, 11));
        ja_e(a, ja_fmul_s(28, 28, 26));
        ja_e(a, ja_fsub_s(27, 27, 28));
        ja_e(a, ja_ldr_s_o(28, 3, 4));
        ja_e(a, ja_fmul_s(27, 27, 28));
        ja_e(a, ja_fadd_s(24, 24, 27));
        ja_e(a, ja_add_i(20, 20, 32));
        ja_e(a, ja_add_i(2, 2, 64));
        ja_e(a, ja_add_i(3, 3, 8));
        ja_e(a, ja_add_i(6, 6, 8));
        ja_e(a, ja_add_i(21, 21, 2));
        ja_e(a, ja_cmp_i(21, 8)); ja_bcond(a, JA_LT, "q5kv_ch");
        ja_e(a, ja_add_i(1, 1, 176));
        ja_e(a, ja_sub_i(8, 8, 1));
        ja_cbnz(a, 8, "q5kv_blk");
        ja_label(a, "q5kv_done");
        ja_e(a, ja_lsl_i(11, 5, 2));
        ja_e(a, ja_str_s_r2(24, 0, 11));
        ja_e(a, ja_ldp_x(21, 22, 31, 16));
        ja_e(a, ja_ldp_x(19, 20, 31, 0));
        ja_e(a, ja_add_i(31, 31, 32));
        ja_e(a, JA_RET);

        /* v2 NEON-transposed 4-row Q5_K kernel (mode 14, 256 elems / 176 B) */
        ja_label(a, "jc_q5_k_4row");
        ja_e(a, ja_sub_i(31, 31, 112));
        ja_e(a, ja_stp_x(19, 20, 31, 0));
        ja_e(a, ja_stp_x(21, 22, 31, 16));
        ja_e(a, ja_stp_x(23, 24, 31, 32));
        ja_e(a, ja_mov(19, 1));
        ja_e(a, ja_add_r(20, 19, 7));
        ja_e(a, ja_add_r(21, 20, 7));
        ja_e(a, ja_add_r(22, 21, 7));
        ja_e(a, ja_lsr_i(23, 4, 8));         /* nb = cols / 256 */
        ja_e(a, ja_mov(24, 6));              /* act_sum (8 x i32 per block) */
        ja_e(a, ja_movi_16b(27, 0x0FU));
        ja_e(a, ja_movi_16b(28, 0x10U));
        ja_e(a, ja_movi_16b(24, 0));         /* v24.4s = acc */
        ja_cbz(a, 23, "q5kf_done");
        ja_label(a, "q5kf_blk");
        ja_e(a, ja_movz(16, 0x3F3F, 0)); ja_e(a, ja_movk(16, 0x3F3F, 1));
        ja_e(a, ja_movz(17, 0x0F0F, 0)); ja_e(a, ja_movk(17, 0x0F0F, 1));
        ja_e(a, ja_movz(8,  0xC0C0, 0)); ja_e(a, ja_movk(8,  0xC0C0, 1));
        for (int r = 0; r < 4; r++) {
            int wr = 19 + r;
            uint32_t off = (uint32_t)(48 + r * 16);
            ja_e(a, ja_ldr_w_o(9,  wr, 4));
            ja_e(a, ja_ldr_w_o(10, wr, 8));
            ja_e(a, ja_ldr_w_o(11, wr, 12));
            ja_e(a, ja_and_r(12, 9, 16));
            ja_e(a, ja_str_w_o(12, 31, off + 0));
            ja_e(a, ja_and_r(13, 10, 16));
            ja_e(a, ja_str_w_o(13, 31, off + 4));
            ja_e(a, ja_and_r(14, 11, 17));
            ja_e(a, ja_lsr_i(15, 11, 4)); ja_e(a, ja_and_r(15, 15, 17));
            ja_e(a, ja_and_r(9, 9, 8));   ja_e(a, ja_lsr_i(9, 9, 2));   ja_e(a, ja_orr_r(14, 14, 9));
            ja_e(a, ja_and_r(10, 10, 8)); ja_e(a, ja_lsr_i(10, 10, 2)); ja_e(a, ja_orr_r(15, 15, 10));
            ja_e(a, ja_str_w_o(14, 31, off + 8));
            ja_e(a, ja_str_w_o(15, 31, off + 12));
            ja_e(a, ja_ldr_h_o(29, wr, 0)); ja_e(a, ja_fcvts_h(29, 29)); ja_e(a, ja_ins_s_s(25, 29, r, 0));
            ja_e(a, ja_ldr_h_o(29, wr, 2)); ja_e(a, ja_fcvts_h(29, 29)); ja_e(a, ja_ins_s_s(26, 29, r, 0));
        }
        for (int ch = 0; ch < 4; ch++) {
            int isb = ch * 2;
            uint32_t qoff = (uint32_t)(48 + ch * 32);
            uint32_t wsc_off = (ch < 2) ? 0U : 8U;
            int sh0 = (ch & 1) * 16;
            int sh1 = sh0 + 8;
            ja_e(a, ja_movz(12, (uint16_t)(1U << isb), 0)); ja_e(a, ja_dup_16b_w(29, 12));
            ja_e(a, ja_movz(12, (uint16_t)(2U << isb), 0)); ja_e(a, ja_dup_16b_w(30, 12));
            ja_e(a, ja_ldr_q(0, 2, (uint32_t)(ch * 64 + 0)));
            ja_e(a, ja_ldr_q(1, 2, (uint32_t)(ch * 64 + 16)));
            ja_e(a, ja_ldr_q(2, 2, (uint32_t)(ch * 64 + 32)));
            ja_e(a, ja_ldr_q(3, 2, (uint32_t)(ch * 64 + 48)));
            for (int r = 0; r < 4; r++) {
                int wr = 19 + r;
                ja_e(a, ja_ldr_q(4, wr, qoff));
                ja_e(a, ja_ldr_q(5, wr, qoff + 16));
                ja_e(a, ja_ldr_q(6, wr, 16));
                ja_e(a, ja_ldr_q(7, wr, 32));
                ja_e(a, ja_and_16b(16, 4, 27));
                ja_e(a, ja_cmtst_16b(18, 6, 29)); ja_e(a, ja_and_16b(18, 18, 28)); ja_e(a, ja_orr_16b(16, 16, 18));
                ja_e(a, ja_and_16b(17, 5, 27));
                ja_e(a, ja_cmtst_16b(18, 7, 29)); ja_e(a, ja_and_16b(18, 18, 28)); ja_e(a, ja_orr_16b(17, 17, 18));
                ja_e(a, ja_ushr_16b(4, 4, 4));
                ja_e(a, ja_cmtst_16b(18, 6, 30)); ja_e(a, ja_and_16b(18, 18, 28)); ja_e(a, ja_orr_16b(4, 4, 18));
                ja_e(a, ja_ushr_16b(5, 5, 4));
                ja_e(a, ja_cmtst_16b(18, 7, 30)); ja_e(a, ja_and_16b(18, 18, 28)); ja_e(a, ja_orr_16b(5, 5, 18));
                ja_e(a, ja_dup_4s_w(8 + r * 2, 31));
                ja_e(a, ja_dup_4s_w(9 + r * 2, 31));
                ja_e(a, ja_sdot_4s(8 + r * 2, 16, 0));
                ja_e(a, ja_sdot_4s(8 + r * 2, 17, 1));
                ja_e(a, ja_sdot_4s(9 + r * 2, 4, 2));
                ja_e(a, ja_sdot_4s(9 + r * 2, 5, 3));
            }
            ja_e(a, ja_addp_4s(20, 8, 10));
            ja_e(a, ja_addp_4s(21, 12, 14));
            ja_e(a, ja_addp_4s(20, 20, 21));   /* dots0 */
            ja_e(a, ja_addp_4s(21, 9, 11));
            ja_e(a, ja_addp_4s(22, 13, 15));
            ja_e(a, ja_addp_4s(21, 21, 22));   /* dots1 */
            for (int r = 0; r < 4; r++) {
                uint32_t off = (uint32_t)(48 + r * 16 + wsc_off);
                ja_e(a, ja_ldr_w_o(9,  31, off));
                ja_e(a, ja_ldr_w_o(10, 31, off + 4));
                if (sh0) ja_e(a, ja_lsr_i(11, 9, sh0)); else ja_e(a, ja_mov(11, 9));
                ja_e(a, 0x92401C00U | (11U << 5) | 11U);
                if (sh0) ja_e(a, ja_lsr_i(12, 10, sh0)); else ja_e(a, ja_mov(12, 10));
                ja_e(a, 0x92401C00U | (12U << 5) | 12U);
                ja_e(a, ja_lsr_i(13, 9, sh1));  ja_e(a, 0x92401C00U | (13U << 5) | 13U);
                ja_e(a, ja_lsr_i(14, 10, sh1)); ja_e(a, 0x92401C00U | (14U << 5) | 14U);
                ja_e(a, ja_ins_s_w(16, 11, r));
                ja_e(a, ja_ins_s_w(17, 12, r));
                ja_e(a, ja_ins_s_w(18, 13, r));
                ja_e(a, ja_ins_s_w(19, 14, r));
            }
            /* sub-block isb */
            ja_e(a, ja_mul_4s(20, 20, 16)); ja_e(a, ja_scvtf_4s(20, 20)); ja_e(a, ja_fmul_4s(20, 20, 25));
            ja_e(a, ja_ldr_w_o(15, 24, (uint32_t)(isb * 4))); ja_e(a, ja_dup_4s_w(22, 15));
            ja_e(a, ja_mul_4s(17, 17, 22)); ja_e(a, ja_scvtf_4s(17, 17)); ja_e(a, ja_fmul_4s(17, 17, 26));
            ja_e(a, ja_fsub_4s(20, 20, 17));
            ja_e(a, ja_ldr_s_o(23, 3, (uint32_t)(isb * 4))); ja_e(a, ja_dup_4s_s0(23, 23));
            ja_e(a, ja_fmul_4s(20, 20, 23)); ja_e(a, ja_fadd_4s(24, 24, 20));
            /* sub-block isb+1 */
            ja_e(a, ja_mul_4s(21, 21, 18)); ja_e(a, ja_scvtf_4s(21, 21)); ja_e(a, ja_fmul_4s(21, 21, 25));
            ja_e(a, ja_ldr_w_o(15, 24, (uint32_t)((isb + 1) * 4))); ja_e(a, ja_dup_4s_w(22, 15));
            ja_e(a, ja_mul_4s(19, 19, 22)); ja_e(a, ja_scvtf_4s(19, 19)); ja_e(a, ja_fmul_4s(19, 19, 26));
            ja_e(a, ja_fsub_4s(21, 21, 19));
            ja_e(a, ja_ldr_s_o(23, 3, (uint32_t)((isb + 1) * 4))); ja_e(a, ja_dup_4s_s0(23, 23));
            ja_e(a, ja_fmul_4s(21, 21, 23)); ja_e(a, ja_fadd_4s(24, 24, 21));
        }
        ja_e(a, ja_add_i(19, 19, 176));
        ja_e(a, ja_add_i(20, 20, 176));
        ja_e(a, ja_add_i(21, 21, 176));
        ja_e(a, ja_add_i(22, 22, 176));
        ja_e(a, ja_add_i(2, 2, 256));
        ja_e(a, ja_add_i(3, 3, 32));
        ja_e(a, ja_add_i(24, 24, 32));
        ja_e(a, ja_sub_i(23, 23, 1));
        ja_cbnz(a, 23, "q5kf_blk");
        ja_label(a, "q5kf_done");
        ja_e(a, ja_lsl_i(11, 5, 2));
        ja_e(a, ja_add_r(11, 0, 11));
        ja_e(a, ja_str_q(24, 11, 0));
        ja_e(a, ja_ldp_x(23, 24, 31, 32));
        ja_e(a, ja_ldp_x(21, 22, 31, 16));
        ja_e(a, ja_ldp_x(19, 20, 31, 0));
        ja_e(a, ja_add_i(31, 31, 112));
        ja_e(a, JA_RET);

        ja_label(a, "q5kr_scl");
        ja_e(a, ja_sub_i(31, 31, 32));
        ja_e(a, ja_stp_x(19, 20, 31, 0));
        ja_e(a, ja_stp_x(21, 22, 31, 16));
        ja_e(a, ja_lsr_i(8, 4, 8));
        ja_e(a, ja_fmov_sw(24, 31));
        ja_cbz(a, 8, "q5kr_done");
        ja_label(a, "q5kr_blk");
        ja_e(a, ja_ldr_h_o(25, 1, 0)); ja_e(a, ja_fcvts_h(25, 25));
        ja_e(a, ja_ldr_h_o(26, 1, 2)); ja_e(a, ja_fcvts_h(26, 26));
        ja_e(a, ja_add_i(19, 1, 4));           /* scales */
        ja_e(a, ja_add_i(6, 1, 16));           /* qh */
        ja_e(a, ja_add_i(20, 1, 48));          /* ql */
        ja_e(a, ja_movz(21, 0, 0));            /* isb */
        ja_label(a, "q5kr_ch");
        ja_e(a, ja_cmp_i(21, 4)); ja_bcond(a, JA_GE, "q5kr_hi");
        ja_e(a, ja_ldrb_r(12, 19, 21)); ja_e(a, 0x9240158CU);
        ja_e(a, ja_add_i(10, 21, 4)); ja_e(a, ja_ldrb_r(13, 19, 10)); ja_e(a, 0x924015ADU);
        ja_e(a, ja_add_i(10, 21, 1)); ja_e(a, ja_ldrb_r(14, 19, 10)); ja_e(a, 0x924015CEU);
        ja_e(a, ja_add_i(10, 21, 5)); ja_e(a, ja_ldrb_r(15, 19, 10)); ja_e(a, 0x924015EFU);
        ja_b(a, "q5kr_sc_ok");
        ja_label(a, "q5kr_hi");
        ja_e(a, ja_add_i(10, 21, 4)); ja_e(a, ja_ldrb_r(11, 19, 10));
        ja_e(a, 0x92400D6CU);
        ja_e(a, ja_sub_i(10, 21, 4)); ja_e(a, ja_ldrb_r(16, 19, 10));
        ja_e(a, ja_lsr_i(16, 16, 6)); ja_e(a, ja_lsl_i(16, 16, 4)); ja_e(a, ja_orr_r(12, 12, 16));
        ja_e(a, ja_lsr_i(13, 11, 4));
        ja_e(a, ja_ldrb_r(16, 19, 21));
        ja_e(a, ja_lsr_i(16, 16, 6)); ja_e(a, ja_lsl_i(16, 16, 4)); ja_e(a, ja_orr_r(13, 13, 16));
        ja_e(a, ja_add_i(10, 21, 5)); ja_e(a, ja_ldrb_r(11, 19, 10));
        ja_e(a, 0x92400D6EU);
        ja_e(a, ja_sub_i(10, 21, 3)); ja_e(a, ja_ldrb_r(16, 19, 10));
        ja_e(a, ja_lsr_i(16, 16, 6)); ja_e(a, ja_lsl_i(16, 16, 4)); ja_e(a, ja_orr_r(14, 14, 16));
        ja_e(a, ja_lsr_i(15, 11, 4));
        ja_e(a, ja_add_i(10, 21, 1)); ja_e(a, ja_ldrb_r(16, 19, 10));
        ja_e(a, ja_lsr_i(16, 16, 6)); ja_e(a, ja_lsl_i(16, 16, 4)); ja_e(a, ja_orr_r(15, 15, 16));
        ja_label(a, "q5kr_sc_ok");
        ja_e(a, ja_scvtf_sw(27, 12)); ja_e(a, ja_fmul_s(27, 25, 27)); /* d1 */
        ja_e(a, ja_scvtf_sw(28, 13)); ja_e(a, ja_fmul_s(28, 26, 28)); /* m1 */
        ja_e(a, ja_scvtf_sw(29, 14)); ja_e(a, ja_fmul_s(29, 25, 29)); /* d2 */
        ja_e(a, ja_scvtf_sw(30, 15)); ja_e(a, ja_fmul_s(30, 26, 30)); /* m2 */
        ja_e(a, ja_movz(11, 1, 0)); ja_e(a, ja_lslv(17, 11, 21)); /* u1 = 1 << isb */
        ja_e(a, ja_movz(22, 0, 0)); /* l = 0..31 */
        ja_label(a, "q5kr_l");
        ja_e(a, ja_ldrb_r(12, 20, 22));
        ja_e(a, ja_ldrb_r(13, 6, 22));
        /* q0 */
        ja_e(a, ja_and_15(14, 12));
        ja_e(a, ja_and_r(15, 13, 17)); ja_cbz(a, 15, "q5kr_q0n");
        ja_e(a, ja_add_i(14, 14, 16));
        ja_label(a, "q5kr_q0n");
        ja_e(a, ja_scvtf_sw(16, 14)); ja_e(a, ja_fmul_s(16, 27, 16)); ja_e(a, ja_fsub_s(16, 16, 28));
        ja_e(a, ja_lsl_i(16, 22, 2)); ja_e(a, ja_ldr_s_r(17, 2, 16));
        ja_e(a, ja_fmul_s(16, 16, 17)); ja_e(a, ja_fadd_s(24, 24, 16));
        /* q1 */
        ja_e(a, ja_lsr_i(14, 12, 4));
        ja_e(a, ja_lsl_i(10, 17, 1));
        ja_e(a, ja_and_r(15, 13, 10)); ja_cbz(a, 15, "q5kr_q1n");
        ja_e(a, ja_add_i(14, 14, 16));
        ja_label(a, "q5kr_q1n");
        ja_e(a, ja_scvtf_sw(16, 14)); ja_e(a, ja_fmul_s(16, 29, 16)); ja_e(a, ja_fsub_s(16, 16, 30));
        ja_e(a, ja_add_i(16, 22, 32)); ja_e(a, ja_lsl_i(16, 16, 2)); ja_e(a, ja_ldr_s_r(17, 2, 16));
        ja_e(a, ja_fmul_s(16, 16, 17)); ja_e(a, ja_fadd_s(24, 24, 16));
        ja_e(a, ja_add_i(22, 22, 1)); ja_e(a, ja_cmp_i(22, 32)); ja_bcond(a, JA_LT, "q5kr_l");
        ja_e(a, ja_add_i(20, 20, 32));
        ja_e(a, ja_add_i(2, 2, 256));
        ja_e(a, ja_add_i(21, 21, 2)); ja_e(a, ja_cmp_i(21, 8)); ja_bcond(a, JA_LT, "q5kr_ch");
        ja_e(a, ja_add_i(1, 1, 176));
        ja_e(a, ja_sub_i(8, 8, 1)); ja_cbnz(a, 8, "q5kr_blk");
        ja_label(a, "q5kr_done");
        ja_e(a, ja_lsl_i(11, 5, 2));
        ja_e(a, ja_str_s_r2(24, 0, 11));
        ja_e(a, ja_ldp_x(21, 22, 31, 16));
        ja_e(a, ja_ldp_x(19, 20, 31, 0));
        ja_e(a, ja_add_i(31, 31, 32));
        ja_e(a, JA_RET);

        /* IQ3_XXS (mode 15, GGUF typ=18): 256 elems / 98 B (d f16, qs[64], scales_and_signs[32]) */
        ja_label(a, "jc_iq3_xxs_row");
        /* Position-independent embedded lookup tables (skip over 256+32=288 words) */
        ja_e(a, 0x14000121U); /* b +1156 */
        for (int ti = 0; ti < 256; ti++) {
            ja_e(a, jy_iq3xxs_grid[ti]);
        }
        for (int ti = 0; ti < 32; ti++) {
            uint32_t wv = 0;
            memcpy(&wv, jy_ksigns_iq2xs + ti * 4, 4);
            ja_e(a, wv);
        }
        /* adr x14, #-1152 -> x14=&jy_iq3xxs_grid[0], x15=&jy_ksigns_iq2xs[0] */
        ja_e(a, 0x10000000U | (0x7FEE0U << 5) | 14U);
        ja_e(a, ja_add_i(15, 14, 1024));
        ja_cbz(a, 6, "iq3r_scl");
        ja_e(a, ja_sub_i(31, 31, 80));
        ja_e(a, ja_stp_x(19, 20, 31, 0));
        ja_e(a, ja_stp_x(21, 22, 31, 16));
        ja_e(a, ja_lsr_i(22, 7, 20));
        ja_e(a, ja_and_1(22, 22));             /* x22 = has_sdot */
        ja_e(a, ja_lsr_i(19, 4, 8));           /* nb = cols / 256 */
        ja_e(a, ja_fmov_sw(24, 31));           /* s24 = acc */
        ja_cbz(a, 19, "iq3v_done");
        ja_label(a, "iq3v_blk");
        ja_e(a, ja_ldr_h_o(25, 1, 0));
        ja_e(a, ja_fcvts_h(25, 25));           /* s25 = d */
        ja_e(a, ja_movz(20, 0, 0));            /* ib32 = 0..7 */
        ja_label(a, "iq3v_ib");
        /* aux32 = *(u32*)(x1 + 66 + ib32*4) (unaligned byte offset 66) */
        ja_e(a, ja_lsl_i(10, 20, 2));
        ja_e(a, ja_add_i(10, 10, 66));
        ja_e(a, ja_ldr_w_r(16, 1, 10));        /* x16 = aux32 */
        ja_e(a, ja_lsr_i(10, 16, 28));
        ja_e(a, ja_lsl_i(10, 10, 1));
        ja_e(a, ja_add_i(10, 10, 1));          /* 2*(aux32>>28) + 1 */
        ja_e(a, ja_scvtf_sw(26, 10));
        ja_e(a, ja_movz(10, 0x3E80, 1));       /* 0.25f */
        ja_e(a, ja_fmov_sw(27, 10));
        ja_e(a, ja_fmul_s(26, 26, 27));
        ja_e(a, ja_fmul_s(26, 25, 26));        /* s26 = db */
        ja_e(a, ja_lsl_i(8, 20, 3));
        ja_e(a, ja_add_i(8, 8, 2));
        ja_e(a, ja_add_r(8, 1, 8));            /* x8 = qs + ib32*8 */
        ja_e(a, ja_add_i(11, 31, 32));         /* x11 = w_buf[32] at [sp+32..63] */
        ja_e(a, ja_movz(21, 0, 0));            /* l = 0..3 */
        ja_label(a, "iq3v_l");
        ja_e(a, ja_movz(10, 7, 0));
        ja_e(a, ja_mul(10, 21, 10));
        ja_e(a, ja_lsrv(10, 16, 10));
        ja_e(a, 0x9240194AU);                  /* and x10, x10, #127 */
        ja_e(a, ja_ldrb_r(17, 15, 10));        /* x17 = signs */
        ja_e(a, ja_lsl_i(10, 21, 1));
        ja_e(a, ja_ldrb_r(12, 8, 10));         /* qs[2*l] */
        ja_e(a, ja_lsl_i(12, 12, 2));
        ja_e(a, ja_ldr_w_r(12, 14, 12));       /* g1 */
        ja_e(a, ja_add_i(10, 10, 1));
        ja_e(a, ja_ldrb_r(13, 8, 10));         /* qs[2*l+1] */
        ja_e(a, ja_lsl_i(13, 13, 2));
        ja_e(a, ja_ldr_w_r(13, 14, 13));       /* g2 */
        ja_e(a, ja_lsl_i(9, 21, 3));
        ja_e(a, ja_add_r(9, 11, 9));           /* x9 = w_buf + l*8 */
        for (int j = 0; j < 4; j++) {
            char ln0[32], ln1[32];
            snprintf(ln0, sizeof(ln0), "iq3v_p%d", j);
            snprintf(ln1, sizeof(ln1), "iq3v_q%d", j);
            ja_e(a, ja_lsr_i(10, 12, (uint8_t)(j * 8)));
            ja_e(a, 0x92401D4AU); /* and x10, x10, #255 */
            ja_e(a, ja_movz(18, (uint16_t)(1U << j), 0));
            ja_e(a, ja_and_r(18, 17, 18));
            ja_cbz(a, 18, ln0);
            ja_e(a, ja_sub_r(10, 31, 10));
            ja_label(a, ln0);
            ja_e(a, ja_movz(18, (uint16_t)j, 0));
            ja_e(a, ja_strb_r(10, 9, 18));
            ja_e(a, ja_lsr_i(10, 13, (uint8_t)(j * 8)));
            ja_e(a, 0x92401D4AU);
            ja_e(a, ja_movz(18, (uint16_t)(1U << (j + 4)), 0));
            ja_e(a, ja_and_r(18, 17, 18));
            ja_cbz(a, 18, ln1);
            ja_e(a, ja_sub_r(10, 31, 10));
            ja_label(a, ln1);
            ja_e(a, ja_movz(18, (uint16_t)(j + 4), 0));
            ja_e(a, ja_strb_r(10, 9, 18));
        }
        ja_e(a, ja_add_i(21, 21, 1));
        ja_e(a, ja_cmp_i(21, 4)); ja_bcond(a, JA_LT, "iq3v_l");
        ja_e(a, ja_ldr_q(4, 11, 0));
        ja_e(a, ja_ldr_q(5, 11, 16));
        ja_e(a, ja_ldr_q(6, 2, 0));
        ja_e(a, ja_ldr_q(7, 2, 16));
        ja_cbz(a, 22, "iq3v_v8");
        ja_e(a, ja_dup_4s_w(17, 31));
        ja_e(a, ja_sdot_4s(17, 4, 6));
        ja_e(a, ja_sdot_4s(17, 5, 7));
        ja_b(a, "iq3v_rd");
        ja_label(a, "iq3v_v8");
        ja_e(a, ja_smull_8h(17, 4, 6));
        ja_e(a, ja_smull2_8h(18, 4, 6));
        ja_e(a, ja_saddlp_4s(17, 17));
        ja_e(a, ja_saddlp_4s(18, 18));
        ja_e(a, ja_add4s(17, 17, 18));
        ja_e(a, ja_smull_8h(18, 5, 7));
        ja_e(a, ja_smull2_8h(19, 5, 7));
        ja_e(a, ja_saddlp_4s(18, 18));
        ja_e(a, ja_saddlp_4s(19, 19));
        ja_e(a, ja_add4s(17, 17, 18));
        ja_e(a, ja_add4s(17, 17, 19));
        ja_label(a, "iq3v_rd");
        ja_e(a, ja_addv_4s(17, 17));
        ja_e(a, ja_umov_w_s(10, 17, 0));
        ja_e(a, ja_sxtw(10, 10));
        ja_e(a, ja_scvtf_sw(27, 10));
        ja_e(a, ja_fmul_s(27, 27, 26));
        ja_e(a, ja_ldr_s_o(28, 3, 0));
        ja_e(a, ja_fmul_s(27, 27, 28));
        ja_e(a, ja_fadd_s(24, 24, 27));
        ja_e(a, ja_add_i(2, 2, 32));
        ja_e(a, ja_add_i(3, 3, 4));
        ja_e(a, ja_add_i(20, 20, 1));
        ja_e(a, ja_cmp_i(20, 8)); ja_bcond(a, JA_LT, "iq3v_ib");
        ja_e(a, ja_add_i(1, 1, 98));
        ja_e(a, ja_sub_i(19, 19, 1));
        ja_cbnz(a, 19, "iq3v_blk");
        ja_label(a, "iq3v_done");
        ja_e(a, ja_lsl_i(11, 5, 2));
        ja_e(a, ja_str_s_r2(24, 0, 11));
        ja_e(a, ja_ldp_x(21, 22, 31, 16));
        ja_e(a, ja_ldp_x(19, 20, 31, 0));
        ja_e(a, ja_add_i(31, 31, 80));
        ja_e(a, JA_RET);

        ja_label(a, "iq3r_scl");
        ja_e(a, ja_sub_i(31, 31, 32));
        ja_e(a, ja_stp_x(19, 20, 31, 0));
        ja_e(a, ja_stp_x(21, 22, 31, 16));
        ja_e(a, ja_lsr_i(19, 4, 8));
        ja_e(a, ja_fmov_sw(24, 31));
        ja_cbz(a, 19, "iq3r_done");
        ja_label(a, "iq3r_blk");
        ja_e(a, ja_ldr_h_o(25, 1, 0)); ja_e(a, ja_fcvts_h(25, 25));
        ja_e(a, ja_movz(20, 0, 0));
        ja_label(a, "iq3r_ib");
        ja_e(a, ja_lsl_i(10, 20, 2)); ja_e(a, ja_add_i(10, 10, 66)); ja_e(a, ja_ldr_w_r(16, 1, 10));
        ja_e(a, ja_lsr_i(10, 16, 28)); ja_e(a, ja_lsl_i(10, 10, 1)); ja_e(a, ja_add_i(10, 10, 1));
        ja_e(a, ja_scvtf_sw(26, 10));
        ja_e(a, ja_movz(10, 0x3E80, 1)); ja_e(a, ja_fmov_sw(27, 10));
        ja_e(a, ja_fmul_s(26, 26, 27)); ja_e(a, ja_fmul_s(26, 25, 26));
        ja_e(a, ja_lsl_i(8, 20, 3)); ja_e(a, ja_add_i(8, 8, 2)); ja_e(a, ja_add_r(8, 1, 8));
        ja_e(a, ja_fmov_sw(28, 31));
        ja_e(a, ja_movz(21, 0, 0));
        ja_label(a, "iq3r_l");
        ja_e(a, ja_movz(10, 7, 0)); ja_e(a, ja_mul(10, 21, 10)); ja_e(a, ja_lsrv(10, 16, 10));
        ja_e(a, 0x9240194AU); ja_e(a, ja_ldrb_r(17, 15, 10));
        ja_e(a, ja_lsl_i(10, 21, 1));
        ja_e(a, ja_ldrb_r(12, 8, 10)); ja_e(a, ja_lsl_i(12, 12, 2)); ja_e(a, ja_ldr_w_r(12, 14, 12));
        ja_e(a, ja_add_i(10, 10, 1));
        ja_e(a, ja_ldrb_r(13, 8, 10)); ja_e(a, ja_lsl_i(13, 13, 2)); ja_e(a, ja_ldr_w_r(13, 14, 13));
        for (int j = 0; j < 4; j++) {
            char ln0[32], ln1[32];
            snprintf(ln0, sizeof(ln0), "iq3r_p%d", j);
            snprintf(ln1, sizeof(ln1), "iq3r_q%d", j);
            ja_e(a, ja_lsr_i(10, 12, (uint8_t)(j * 8))); ja_e(a, 0x92401D4AU);
            ja_e(a, ja_scvtf_sw(29, 10));
            ja_e(a, ja_movz(18, (uint16_t)(1U << j), 0)); ja_e(a, ja_and_r(18, 17, 18));
            ja_cbz(a, 18, ln0);
            ja_e(a, 0x1E214000U | (29U << 5) | 29U); /* fneg s29, s29 */
            ja_label(a, ln0);
            ja_e(a, ja_lsl_i(10, 21, 3)); ja_e(a, ja_add_i(10, 10, (uint16_t)j)); ja_e(a, ja_lsl_i(10, 10, 2));
            ja_e(a, ja_ldr_s_r(30, 2, 10)); ja_e(a, ja_fmul_s(29, 29, 30)); ja_e(a, ja_fadd_s(28, 28, 29));
            ja_e(a, ja_lsr_i(10, 13, (uint8_t)(j * 8))); ja_e(a, 0x92401D4AU);
            ja_e(a, ja_scvtf_sw(29, 10));
            ja_e(a, ja_movz(18, (uint16_t)(1U << (j + 4)), 0)); ja_e(a, ja_and_r(18, 17, 18));
            ja_cbz(a, 18, ln1);
            ja_e(a, 0x1E214000U | (29U << 5) | 29U); /* fneg s29, s29 */
            ja_label(a, ln1);
            ja_e(a, ja_lsl_i(10, 21, 3)); ja_e(a, ja_add_i(10, 10, (uint16_t)(j + 4))); ja_e(a, ja_lsl_i(10, 10, 2));
            ja_e(a, ja_ldr_s_r(30, 2, 10)); ja_e(a, ja_fmul_s(29, 29, 30)); ja_e(a, ja_fadd_s(28, 28, 29));
        }
        ja_e(a, ja_add_i(21, 21, 1)); ja_e(a, ja_cmp_i(21, 4)); ja_bcond(a, JA_LT, "iq3r_l");
        ja_e(a, ja_fmul_s(28, 26, 28)); ja_e(a, ja_fadd_s(24, 24, 28));
        ja_e(a, ja_add_i(2, 2, 128));
        ja_e(a, ja_add_i(20, 20, 1)); ja_e(a, ja_cmp_i(20, 8)); ja_bcond(a, JA_LT, "iq3r_ib");
        ja_e(a, ja_add_i(1, 1, 98));
        ja_e(a, ja_sub_i(19, 19, 1)); ja_cbnz(a, 19, "iq3r_blk");
        ja_label(a, "iq3r_done");
        ja_e(a, ja_lsl_i(11, 5, 2));
        ja_e(a, ja_str_s_r2(24, 0, 11));
        ja_e(a, ja_ldp_x(21, 22, 31, 16));
        ja_e(a, ja_ldp_x(19, 20, 31, 0));
        ja_e(a, ja_add_i(31, 31, 32));
        ja_e(a, JA_RET);

        /* Dynamic row-stealing worker: x14 = slot */
        ja_label(a, "jc_mv_dyn");
        ja_e(a, ja_sub_i(31, 31, 80));
        ja_e(a, ja_stp_x(19, 20, 31, 0));
        ja_e(a, ja_stp_x(21, 22, 31, 16));
        ja_e(a, ja_stp_x(23, 24, 31, 32));
        ja_e(a, ja_stp_x(25, 26, 31, 48));
        ja_e(a, ja_stp_x(27, 30, 31, 64));
        ja_e(a, ja_mov(19, 14));          /* slot */
        ja_e(a, ja_ldr_o(10, 19, 0x40));  /* pool_base */
        ja_e(a, ja_add_i(20, 10, 0x48));  /* &rows_left */
        ja_e(a, ja_ldr_o(21, 19, 0x58));  /* total rows */
        ja_e(a, ja_ldr_o(22, 19, 0x60));  /* cols */
        ja_e(a, ja_ldr_o(23, 19, 0x68));  /* rb */
        ja_e(a, ja_ldr_o(24, 19, 0x50));  /* mode: 2=q8, 3=q4k, 4=f16, 5=q5_0, 6=q6_k, 16..29=gemm, 30=qkv, 31=jtq2 */
        ja_e(a, ja_cmp_i(24, 31)); ja_bcond(a, JA_GE, "mvd_jtq2");
        ja_e(a, ja_movz(25, 64, 0));
        ja_e(a, ja_cmp_i(21, 512)); ja_bcond(a, JA_GE, "mvd_grab");
        ja_e(a, ja_movz(25, 16, 0));
        ja_e(a, ja_cmp_i(21, 64)); ja_bcond(a, JA_GT, "mvd_grab");
        ja_e(a, ja_movz(25, 1, 0));
        ja_label(a, "mvd_grab");
        ja_e(a, 0xC85FFC00U | (20U << 5) | 9U);        /* ldaxr x9, [x20] */
        ja_cbz(a, 9, "mvd_clrex");
        ja_e(a, ja_cmp_r(9, 25));
        ja_e(a, ja_sub_r(10, 9, 25));
        ja_e(a, 0x9A9FC14AU); /* csel x10, x10, xzr, gt */
        ja_e(a, 0xC800FC00U | (11U << 16) | (20U << 5) | 10U); /* stlxr w11, x10, [x20] */
        ja_cbnz(a, 11, "mvd_grab");
        ja_e(a, ja_sub_r(26, 21, 9));
        ja_e(a, ja_sub_r(27, 21, 10));
        ja_label(a, "mvd_row");
        ja_e(a, ja_cmp_r(26, 27)); ja_bcond(a, JA_GE, "mvd_grab");
        ja_e(a, ja_ldr_o(0, 19, 0x00));
        ja_e(a, ja_ldr_o(1, 19, 0x08));
        ja_e(a, ja_mul(12, 26, 23));
        ja_e(a, ja_add_r(1, 1, 12));
        ja_e(a, ja_ldr_o(2, 19, 0x10));
        ja_e(a, ja_ldr_o(3, 19, 0x18));
        ja_e(a, ja_mov(4, 22));
        ja_e(a, ja_mov(5, 26));
        ja_e(a, ja_ldr_o(6, 19, 0x80));   /* act_sum_ptr */
        ja_e(a, ja_ldr_o(7, 19, 0x70));   /* hwcap */
        ja_e(a, ja_cmp_i(24, 2)); ja_bcond(a, JA_NE, "mvd_m3");
        ja_bl(a, "jc_q8_0_row");
        ja_b(a, "mvd_nxt");
        ja_label(a, "mvd_m3");
        ja_e(a, ja_cmp_i(24, 3)); ja_bcond(a, JA_NE, "mvd_m4");
        ja_cbz(a, 6, "mvd_m3_1");
        ja_e(a, ja_lsr_i(12, 7, 20)); ja_e(a, ja_and_1(12, 12)); ja_cbz(a, 12, "mvd_m3_1");
        ja_e(a, ja_sub_r(12, 27, 26)); ja_e(a, ja_cmp_i(12, 4)); ja_bcond(a, JA_LT, "mvd_m3_1");
        ja_e(a, ja_mov(7, 23)); ja_bl(a, "jc_q4_k_4row");
        ja_e(a, ja_add_i(26, 26, 4)); ja_b(a, "mvd_row");
        ja_label(a, "mvd_m3_1");
        ja_bl(a, "jc_q4_k_row");
        ja_b(a, "mvd_nxt");
        ja_label(a, "mvd_m4");
        ja_e(a, ja_cmp_i(24, 4)); ja_bcond(a, JA_NE, "mvd_m5");
        ja_bl(a, "jc_f16_row");
        ja_b(a, "mvd_nxt");
        ja_label(a, "mvd_m5");
        ja_e(a, ja_cmp_i(24, 5)); ja_bcond(a, JA_NE, "mvd_m6");
        ja_cbz(a, 6, "mvd_m5_1");
        ja_e(a, ja_lsr_i(12, 7, 20)); ja_e(a, ja_and_1(12, 12)); ja_cbz(a, 12, "mvd_m5_1");
        ja_e(a, ja_sub_r(12, 27, 26)); ja_e(a, ja_cmp_i(12, 4)); ja_bcond(a, JA_LT, "mvd_m5_1");
        ja_e(a, ja_mov(7, 23)); ja_bl(a, "jc_q5_0_4row");
        ja_e(a, ja_add_i(26, 26, 4)); ja_b(a, "mvd_row");
        ja_label(a, "mvd_m5_1");
        ja_bl(a, "jc_q5_0_row");
        ja_b(a, "mvd_nxt");
        ja_label(a, "mvd_m6");
        ja_e(a, ja_cmp_i(24, 6)); ja_bcond(a, JA_NE, "mvd_m7");
        ja_cbz(a, 6, "mvd_m6_1");
        ja_e(a, ja_lsr_i(12, 7, 20)); ja_e(a, ja_and_1(12, 12)); ja_cbz(a, 12, "mvd_m6_1");
        ja_e(a, ja_sub_r(12, 27, 26)); ja_e(a, ja_cmp_i(12, 4)); ja_bcond(a, JA_LT, "mvd_m6_1");
        ja_e(a, ja_mov(7, 23)); ja_bl(a, "jc_q6_k_4row");
        ja_e(a, ja_add_i(26, 26, 4)); ja_b(a, "mvd_row");
        ja_label(a, "mvd_m6_1");
        ja_bl(a, "jc_q6_k_row");
        ja_b(a, "mvd_nxt");
        ja_label(a, "mvd_m7");
        ja_e(a, ja_cmp_i(24, 7)); ja_bcond(a, JA_NE, "mvd_m9");
        ja_cbz(a, 6, "mvd_m7_1");
        ja_e(a, ja_lsr_i(12, 7, 20)); ja_e(a, ja_and_1(12, 12)); ja_cbz(a, 12, "mvd_m7_1");
        ja_e(a, ja_sub_r(12, 27, 26)); ja_e(a, ja_cmp_i(12, 4)); ja_bcond(a, JA_LT, "mvd_m7_1");
        ja_e(a, ja_mov(7, 23)); ja_bl(a, "jc_q4_0_4row");
        ja_e(a, ja_add_i(26, 26, 4)); ja_b(a, "mvd_row");
        ja_label(a, "mvd_m7_1");
        ja_bl(a, "jc_q4_0_row");
        ja_b(a, "mvd_nxt");
        ja_label(a, "mvd_m9");
        ja_e(a, ja_cmp_i(24, 9)); ja_bcond(a, JA_NE, "mvd_m10");
        ja_cbz(a, 6, "mvd_m9_1");
        ja_e(a, ja_lsr_i(12, 7, 20)); ja_e(a, ja_and_1(12, 12)); ja_cbz(a, 12, "mvd_m9_1");
        ja_e(a, ja_sub_r(12, 27, 26)); ja_e(a, ja_cmp_i(12, 4)); ja_bcond(a, JA_LT, "mvd_m9_1");
        ja_e(a, ja_mov(7, 23)); ja_bl(a, "jc_q3_k_4row");
        ja_e(a, ja_add_i(26, 26, 4)); ja_b(a, "mvd_row");
        ja_label(a, "mvd_m9_1");
        ja_bl(a, "jc_q3_k_row");
        ja_b(a, "mvd_nxt");
        ja_label(a, "mvd_m10");
        ja_e(a, ja_cmp_i(24, 10)); ja_bcond(a, JA_NE, "mvd_m11");
        ja_bl(a, "jc_iq4_xs_row");
        ja_b(a, "mvd_nxt");
        ja_label(a, "mvd_m11");
        ja_e(a, ja_cmp_i(24, 11)); ja_bcond(a, JA_NE, "mvd_m12");
        ja_cbz(a, 6, "mvd_m11_1");
        ja_e(a, ja_lsr_i(12, 7, 20)); ja_e(a, ja_and_1(12, 12)); ja_cbz(a, 12, "mvd_m11_1");
        ja_e(a, ja_sub_r(12, 27, 26)); ja_e(a, ja_cmp_i(12, 4)); ja_bcond(a, JA_LT, "mvd_m11_1");
        ja_e(a, ja_mov(7, 23)); ja_bl(a, "jc_iq4_nl_4row");
        ja_e(a, ja_add_i(26, 26, 4)); ja_b(a, "mvd_row");
        ja_label(a, "mvd_m11_1");
        ja_bl(a, "jc_iq4_nl_row");
        ja_b(a, "mvd_nxt");
        ja_label(a, "mvd_m12");
        ja_e(a, ja_cmp_i(24, 12)); ja_bcond(a, JA_NE, "mvd_m13");
        ja_bl(a, "jc_q4_1_row");
        ja_b(a, "mvd_nxt");
        ja_label(a, "mvd_m13");
        ja_e(a, ja_cmp_i(24, 13)); ja_bcond(a, JA_NE, "mvd_m14");
        ja_bl(a, "jc_q5_1_row");
        ja_b(a, "mvd_nxt");
        ja_label(a, "mvd_m14");
        ja_e(a, ja_cmp_i(24, 14)); ja_bcond(a, JA_NE, "mvd_m15");
        ja_cbz(a, 6, "mvd_m14_1");
        ja_e(a, ja_lsr_i(12, 7, 20)); ja_e(a, ja_and_1(12, 12)); ja_cbz(a, 12, "mvd_m14_1");
        ja_e(a, ja_sub_r(12, 27, 26)); ja_e(a, ja_cmp_i(12, 4)); ja_bcond(a, JA_LT, "mvd_m14_1");
        ja_e(a, ja_mov(7, 23)); ja_bl(a, "jc_q5_k_4row");
        ja_e(a, ja_add_i(26, 26, 4)); ja_b(a, "mvd_row");
        ja_label(a, "mvd_m14_1");
        ja_bl(a, "jc_q5_k_row");
        ja_b(a, "mvd_nxt");
        ja_label(a, "mvd_m15");
        ja_e(a, ja_cmp_i(24, 15)); ja_bcond(a, JA_NE, "mvd_m30");
        ja_bl(a, "jc_iq3_xxs_row");
        ja_b(a, "mvd_nxt");
        ja_label(a, "mvd_m30");
        ja_e(a, ja_cmp_i(24, 30)); ja_bcond(a, JA_NE, "mvd_m16");
        /* Single-barrier QKV dispatch: x0=slot, x1=row, x2=end -> x0=next_row */
        ja_e(a, ja_mov(0, 19));
        ja_e(a, ja_mov(1, 26));
        ja_e(a, ja_mov(2, 27));
        ja_bl(a, "jc_qkv_step");
        ja_e(a, ja_mov(26, 0));
        ja_b(a, "mvd_row");
        ja_label(a, "mvd_m16");
        /* Modes 16=F16, 17=Q4_0, 18=Q8_0 batched GEMM (x3=m_tok in 1..8, x6=rows, x7=gm_id) */
        ja_e(a, ja_mov(6, 21));
        ja_e(a, ja_sub_i(7, 24, 16));
        ja_bl(a, "jc_gemm_row");
        ja_label(a, "mvd_nxt");
        ja_e(a, ja_add_i(26, 26, 1));
        ja_b(a, "mvd_row");
        ja_label(a, "mvd_clrex");
        ja_e(a, 0xD5033F5FU);
        ja_e(a, ja_mov(14, 19));
        ja_e(a, ja_ldp_x(27, 30, 31, 64));
        ja_e(a, ja_ldp_x(25, 26, 31, 48));
        ja_e(a, ja_ldp_x(23, 24, 31, 32));
        ja_e(a, ja_ldp_x(21, 22, 31, 16));
        ja_e(a, ja_ldp_x(19, 20, 31, 0));
        ja_e(a, ja_add_i(31, 31, 80));
        ja_e(a, JA_RET);

        /* ---- JTQ2 dynamic tile-stealing worker (mode == 31/32/33) ---- */
        ja_label(a, "mvd_jtq2");
        ja_e(a, ja_ldr_o(12, 19, 0x88));        /* x12 = first_row (0 for 31/32, first_row for 33) */
        ja_e(a, ja_lsr_i(12, 12, 2));           /* x12 = first_ti = first_row >> 2 */
        ja_e(a, ja_add_i(22, 21, 3));
        ja_e(a, ja_lsr_i(22, 22, 2));           /* x22 = end_ti = (end_row+3)>>2 */
        ja_e(a, ja_sub_r(22, 22, 12));          /* x22 = n_tiles = end_ti - first_ti */
        ja_e(a, ja_movz(25, 16, 0));
        ja_e(a, ja_cmp_i(22, 128)); ja_bcond(a, JA_GE, "mvd_j2_grab");
        ja_e(a, ja_movz(25, 4, 0));
        ja_e(a, ja_cmp_i(22, 32)); ja_bcond(a, JA_GE, "mvd_j2_grab");
        ja_e(a, ja_movz(25, 1, 0));
        ja_label(a, "mvd_j2_grab");
        ja_e(a, 0xC85FFC00U | (20U << 5) | 9U);               /* ldaxr x9, [x20] */
        ja_cbz(a, 9, "mvd_clrex");
        ja_e(a, ja_cmp_r(9, 25));
        ja_e(a, ja_sub_r(10, 9, 25));
        ja_e(a, 0x9A9FC14AU);                                 /* csel x10, x10, xzr, gt */
        ja_e(a, 0xC800FC00U | (11U << 16) | (20U << 5) | 10U);/* stlxr w11, x10, [x20] */
        ja_cbnz(a, 11, "mvd_j2_grab");
        ja_e(a, ja_ldr_o(12, 19, 0x88));        /* reload first_row (clobber-safe) */
        ja_e(a, ja_lsr_i(12, 12, 2));           /* first_ti */
        ja_e(a, ja_sub_r(26, 22, 9));
        ja_e(a, ja_add_r(26, 26, 12));          /* start_ti */
        ja_e(a, ja_sub_r(27, 22, 10));
        ja_e(a, ja_add_r(27, 27, 12));          /* end_ti */
        ja_label(a, "mvd_j2_loop");
        ja_e(a, ja_cmp_r(26, 27)); ja_bcond(a, JA_GE, "mvd_j2_grab");
        ja_e(a, ja_ldr_o(0, 19, 0x00));        /* out */
        ja_e(a, ja_ldr_o(1, 19, 0x08));        /* w_ptr */
        ja_e(a, ja_ldr_o(2, 19, 0x10));        /* act_i8 */
        ja_e(a, ja_ldr_o(3, 19, 0x18));        /* xsc_ptr */
        ja_e(a, ja_mov(4, 21));                /* end_row */
        ja_e(a, ja_mov(5, 26));                /* ti */
        ja_e(a, ja_ldr_o(6, 19, 0x80));        /* orig_x */
        ja_e(a, ja_ldr_o(7, 19, 0x70));        /* hwcap */
        ja_e(a, ja_ldr_o(8, 19, 0x88));        /* first_row */
        ja_e(a, ja_cmp_i(24, 32)); ja_bcond(a, JA_EQ, "mvd_j2_gm");
        ja_bl(a, "jc_jtq2_4tile");
        ja_e(a, ja_add_i(26, 26, 1));
        ja_b(a, "mvd_j2_loop");
        ja_label(a, "mvd_j2_gm");
        ja_bl(a, "jc_jtq2_vq2d_gemm_4tile");
        ja_e(a, ja_add_i(26, 26, 1));
        ja_b(a, "mvd_j2_loop");

        /* ---- JTQ2 v3 VQ2D batched GEMM driver (ttype==100, m_tok in 1..8) ----
         * x0=out, x1=w_ptr, x2=x_mat, x3=m_tok, x4=rows, x5=cols, x6=j_bbytes */
        ja_label(a, "jc_jtq2_vq2d_gemm_run");
        ja_e(a, ja_sub_i(31, 31, 80));
        ja_e(a, ja_stp_x(19, 20, 31, 0));
        ja_e(a, ja_stp_x(21, 22, 31, 16));
        ja_e(a, ja_stp_x(23, 24, 31, 32));
        ja_e(a, ja_stp_x(25, 26, 31, 48));
        ja_e(a, ja_stp_x(27, 30, 31, 64));
        ja_e(a, ja_mov(19, 0));  /* out */
        ja_e(a, ja_mov(20, 1));  /* w_ptr */
        ja_e(a, ja_mov(21, 2));  /* x_mat */
        ja_e(a, ja_mov(22, 3));  /* m_tok */
        ja_e(a, ja_mov(23, 4));  /* rows */
        ja_e(a, ja_mov(24, 5));  /* cols */
        ja_e(a, ja_mov(25, 6));  /* j_bbytes */
        /* mmap(NULL, 0x92000, PROT_RW=3, MAP_PRIVATE|MAP_ANON=0x22, -1, 0) */
        ja_e(a, ja_movz(0, 0, 0));
        ja_load_u64(a, 1, 0x92000ULL);
        ja_e(a, ja_movz(2, 3, 0));
        ja_e(a, ja_movz(3, 0x22, 0));
        ja_load_u64(a, 4, 0xFFFFFFFFFFFFFFFFULL);
        ja_e(a, ja_movz(5, 0, 0));
        ja_e(a, ja_movz(8, 222, 0));
        ja_e(a, JA_SVC);
        ja_e(a, ja_cmp_i(0, 0)); ja_bcond(a, JA_LT, "jc_oob");
        ja_e(a, ja_mov(26, 0));  /* x26 = buf */
        ja_load_u64(a, 9, 0x50000ULL);
        ja_e(a, ja_add_r(9, 26, 9));
        ja_e(a, ja_str_o(22, 9, 0));           /* *(buf+0x50000) = m_tok */
        /* Quantize each token m = 0..m_tok-1 into buf + m*0xA000 */
        ja_e(a, ja_movz(27, 0, 0));
        ja_label(a, "vqgr_p");
        ja_e(a, ja_cmp_r(27, 22)); ja_bcond(a, JA_GE, "vqgr_go");
        ja_e(a, ja_mul(9, 27, 24));
        ja_e(a, ja_lsl_i(9, 9, 2));
        ja_e(a, ja_add_r(0, 21, 9));           /* orig_x = x_mat + m*cols*4 */
        ja_e(a, ja_mov(1, 20));                /* w_ptr */
        ja_load_u64(a, 10, 0xA000ULL);
        ja_e(a, ja_mul(10, 27, 10));
        ja_e(a, ja_add_r(2, 26, 10));          /* act_even = buf + m*0xA000 */
        ja_load_u64(a, 11, 0x8000ULL);
        ja_e(a, ja_add_r(3, 2, 11));           /* xsc = act_even + 0x8000 (act_bs = +0x9000) */
        ja_e(a, ja_mov(4, 24));                /* cols */
        ja_e(a, ja_ldr_w_o(5, 20, 0x0C));      /* cols_pad */
        ja_load_u64(a, 6, 0x51000ULL);
        ja_e(a, ja_add_r(6, 26, 6));           /* scratch (xr + tmp, 0x40000 B) */
        ja_bl(a, "jc_jtq2_prep_x");
        ja_e(a, ja_add_i(27, 27, 1));
        ja_b(a, "vqgr_p");
        ja_label(a, "vqgr_go");
        /* Run dynamic 4-row tile stealing pool in mode 32 */
        ja_e(a, ja_mov(0, 19));                /* out */
        ja_e(a, ja_mov(1, 20));                /* w_ptr */
        ja_e(a, ja_mov(2, 26));                /* buf */
        ja_e(a, ja_mov(3, 21));                /* x_mat */
        ja_e(a, ja_mov(4, 23));                /* rows */
        ja_e(a, ja_mov(5, 24));                /* cols */
        ja_e(a, ja_mov(6, 25));                /* j_bbytes */
        ja_e(a, ja_movz(7, 8, 0));             /* max 8 threads */
        ja_e(a, ja_movz(8, 32, 0));            /* mv_mode = 32 */
        ja_bl(a, "jc_mv_pool_run");
        /* munmap(buf, 0x92000) */
        ja_e(a, ja_mov(0, 26));
        ja_load_u64(a, 1, 0x92000ULL);
        ja_e(a, ja_movz(8, 215, 0));
        ja_e(a, JA_SVC);
        ja_e(a, ja_ldp_x(27, 30, 31, 64));
        ja_e(a, ja_ldp_x(25, 26, 31, 48));
        ja_e(a, ja_ldp_x(23, 24, 31, 32));
        ja_e(a, ja_ldp_x(21, 22, 31, 16));
        ja_e(a, ja_ldp_x(19, 20, 31, 0));
        ja_e(a, ja_add_i(31, 31, 80));
        ja_e(a, JA_RET);

        /* ---- JTQ2 v3 VQ2D batched 4-row tile kernel (decode weights ONCE across m_tok=1..8!) ----
         * x0=out, x1=w_ptr, x2=buf (m_tok at +0x50000), x3=x_mat, x4=rows, x5=ti, x7=hwcap */
        ja_label(a, "jc_jtq2_vq2d_gemm_4tile");
        ja_e(a, ja_ldr_w_o(9, 1, 0x10));       /* flags */
        ja_load_u64(a, 10, 0xA0000000ULL);
        ja_e(a, 0x8A0A012AU);                  /* and x10, x9, x10 (JTQ v11/v12 R16C4) */
        ja_cbnz(a, 10, "jc_jtq11_gemm_4tile");
        ja_load_u64(a, 10, 0x1F800000ULL);
        ja_e(a, 0x8A0A012AU);                  /* and x10, x9, x10 (JTQ v10) */
        ja_cbnz(a, 10, "jc_jtq10_gemm_4tile");
        ja_load_u64(a, 10, 0x3E0D00ULL);
        ja_e(a, 0x8A0A012AU);                  /* and x10, x9, x10 (V9_ANY | JTQ2K | JTQ4K | JTQ8K) */
        ja_cbnz(a, 10, "jc_jtq2k_gemm_4tile");
        ja_e(a, ja_sub_i(31, 31, 240));
        ja_e(a, ja_stp_x(19, 20, 31, 0));
        ja_e(a, ja_stp_x(21, 22, 31, 16));
        ja_e(a, ja_stp_x(23, 24, 31, 32));
        ja_e(a, ja_stp_x(25, 26, 31, 48));
        ja_e(a, ja_stp_x(27, 28, 31, 64));
        ja_e(a, ja_stp_x(29, 30, 31, 80));
        ja_e(a, ja_str_q(8,  31, 96));
        ja_e(a, ja_str_q(9,  31, 112));
        ja_e(a, ja_str_q(10, 31, 128));
        ja_e(a, ja_str_q(11, 31, 144));
        ja_e(a, ja_mov(19, 0));                /* x19 = out */
        ja_e(a, ja_mov(20, 1));                /* x20 = w_ptr */
        ja_e(a, ja_mov(21, 2));                /* x21 = buf */
        ja_e(a, ja_mov(22, 3));                /* x22 = x_mat */
        ja_load_u64(a, 9, 0x50000ULL);
        ja_e(a, ja_add_r(9, 21, 9));
        ja_e(a, ja_ldr_o(23, 9, 0));           /* x23 = m_tok (1..8) */
        ja_e(a, ja_lsl_i(24, 5, 2));           /* x24 = r = ti * 4 */
        ja_e(a, ja_add_i(25, 24, 4));
        ja_e(a, ja_mov(26, 4));                /* x26 = rows */
        ja_e(a, ja_cmp_r(25, 26));
        ja_e(a, 0x9A9AB339U);                  /* csel x25, x25, x26, lt (r_end = min(r0+4, rows)) */
        ja_e(a, ja_ldr_w_o(8, 20, 0x10));      /* flags */
        ja_e(a, ja_str_o(8, 31, 208));
        ja_e(a, ja_lsr_i(9, 7, 20));
        ja_e(a, ja_and_1(9, 9));
        ja_e(a, ja_str_o(9, 31, 192));         /* has_sdot */
        ja_e(a, ja_lsr_i(10, 8, 5));
        ja_e(a, ja_and_1(10, 10));
        ja_e(a, ja_str_o(10, 31, 200));        /* sub16 */
        ja_e(a, ja_ldr_w_o(9, 20, 0x04));
        ja_e(a, ja_str_o(9, 31, 216));         /* cols */
        ja_e(a, ja_ldr_w_o(27, 20, 0x0C));
        ja_e(a, ja_lsr_i(27, 27, 8));          /* x27 = nb = cols_pad / 256 */
        ja_e(a, ja_movz(11, 70, 0));
        ja_e(a, ja_movz(12, 74, 0));
        ja_e(a, ja_cmp_i(10, 0));
        ja_e(a, 0x9A8C016BU);                  /* csel x11, x11, x12, eq (blk_bytes) */
        ja_e(a, ja_mul(28, 27, 11));           /* x28 = row_bytes */
        /* Pin cb0, cb1, 0x0F mask in v24, v25, v26 */
        ja_e(a, ja_add_i(9, 20, 0x28));
        ja_e(a, ja_ldr_q(24, 9, 0));
        ja_e(a, ja_ldr_q(25, 9, 16));
        ja_e(a, ja_movi_16b(26, 0x0F));

        ja_label(a, "vqg_row");
        ja_e(a, ja_cmp_r(24, 25)); ja_bcond(a, JA_GE, "vqg_done");
        /* Zero acc[0..7] in v20.4s (m=0..3), v21.4s (m=4..7) — zero stack spills! */
        ja_e(a, ja_movi_16b(20, 0));
        ja_e(a, ja_movi_16b(21, 0));
        ja_e(a, ja_add_i(29, 20, 0x48));
        ja_e(a, ja_mul(9, 24, 28));
        ja_e(a, ja_add_r(29, 29, 9));          /* rp = blks + r * row_bytes */
        ja_e(a, ja_movz(9, 0, 0));
        ja_e(a, ja_str_o(9, 31, 224));         /* b = 0 */

        ja_label(a, "vqg_blk");
        ja_e(a, ja_ldr_o(9, 31, 224));
        ja_e(a, ja_cmp_r(9, 27)); ja_bcond(a, JA_GE, "vqg_esc");
        /* Prefetch ~2 blocks ahead */
        ja_e(a, 0xF9800000U | (21U << 10) | (29U << 5));
        /* Also initialize [sp, 160..191] sq[0..7] = 0 inside vqg_blk, remove dead scvtf/v16,v17 */
        ja_e(a, ja_ldr_o(10, 31, 200));        /* sub16 */
        ja_e(a, ja_str_o(31, 31, 160));
        ja_e(a, ja_str_o(31, 31, 168));
        ja_e(a, ja_str_o(31, 31, 176));
        ja_e(a, ja_str_o(31, 31, 184));
        ja_cbnz(a, 10, "vqg_ld64");
        ja_e(a, ja_ldr_w_o(9, 29, 64));
        ja_b(a, "vqg_sc_ok");
        ja_label(a, "vqg_ld64");
        ja_e(a, ja_ldr_o(9, 29, 64));
        ja_label(a, "vqg_sc_ok");
        ja_e(a, ja_movz(8, 0, 0));             /* ck = 0..3 */

        ja_label(a, "vqg_ck");
        ja_e(a, ja_cmp_i(8, 4)); ja_bcond(a, JA_GE, "vqg_bd");
        /* Decode 16-byte chunk ONCE into v3=w0_lo, v4=w1_lo, v5=w0_hi, v6=w1_hi! */
        ja_e(a, ja_lsl_i(11, 8, 4));
        ja_e(a, ja_ldr_q_r(0, 29, 11));
        ja_e(a, ja_and_16b(1, 0, 26));
        ja_e(a, ja_ushr_16b(2, 0, 4));
        ja_e(a, ja_tbl_16b(3, 24, 1));
        ja_e(a, ja_tbl_16b(4, 25, 1));
        ja_e(a, ja_tbl_16b(5, 24, 2));
        ja_e(a, ja_tbl_16b(6, 25, 2));
        /* Compute tok0 act_even pointer (x14) and tok0 xsc pointer (x17) ONCE per ck! */
        ja_e(a, ja_ldr_o(11, 31, 224));        /* b */
        ja_e(a, ja_lsl_i(12, 11, 7));          /* b*128 */
        ja_e(a, ja_lsl_i(13, 8, 5));           /* ck*32 */
        ja_e(a, ja_add_r(12, 12, 13));         /* x12 = act_off */
        ja_e(a, ja_lsl_i(13, 11, 5));          /* b*32 */
        ja_e(a, ja_lsl_i(14, 8, 3));           /* ck*8 */
        ja_e(a, ja_add_r(13, 13, 14));         /* x13 = xsc_off */
        ja_e(a, ja_add_r(14, 21, 12));         /* x14 = buf + act_off (stepped by +0x9000!) */
        ja_load_u64(a, 15, 0x8000ULL);
        ja_e(a, ja_add_r(17, 21, 15));
        ja_e(a, ja_add_r(17, 17, 13));         /* x17 = buf + 0x8000 + xsc_off (stepped by +0x9000!) */
        /* Precompute sc shift base for this ck into x12, save sub16/has_sdot */
        ja_e(a, ja_ldr_o(16, 31, 200));        /* sub16 */
        ja_e(a, ja_ldr_o(13, 31, 192));        /* has_sdot */
        ja_e(a, ja_movz(10, 0, 0));            /* m = 0..m_tok-1 */
        ja_cbnz(a, 16, "vqg_m16");
        /* ==== sub32 fast token loop (zero stack spills, no mul, precomputed sc!) ==== */
        ja_e(a, ja_lsl_i(11, 8, 3));           /* ck*8 */
        ja_e(a, ja_lsrv(4, 9, 11)); ja_e(a, ja_and_15(4, 4)); /* w4 = sc_lo */
        ja_e(a, ja_add_i(11, 11, 4));
        ja_e(a, ja_lsrv(5, 9, 11)); ja_e(a, ja_and_15(5, 5)); /* w5 = sc_hi */
        ja_e(a, ja_scvtf_sw(18, 4));           /* s18 = (float)sc_lo */
        ja_e(a, ja_scvtf_sw(19, 5));           /* s19 = (float)sc_hi */
        ja_cbz(a, 13, "vqg_m32_v80");
        ja_label(a, "vqg_m32");
        ja_e(a, ja_cmp_r(10, 23)); ja_bcond(a, JA_GE, "vqg_ck_nxt");
        ja_e(a, ja_ldr_q(9, 14, 0));           /* ae_lo */
        ja_e(a, ja_ldr_q(11, 14, 16));         /* ae_hi */
        ja_e(a, ja_add_i_lsl12(15, 14, 4));    /* ao_ptr (+0x4000) */
        ja_e(a, ja_ldr_q(10, 15, 0));          /* ao_lo */
        ja_e(a, ja_ldr_q(27, 15, 16));         /* ao_hi */
        ja_e(a, ja_ldr_s_o(28, 17, 0));        /* s28 = xsc_lo */
        ja_e(a, ja_ldr_s_o(29, 17, 4));        /* s29 = xsc_hi */
        ja_e(a, ja_movi_16b(7, 0)); ja_e(a, ja_movi_16b(8, 0));
        ja_e(a, ja_sdot_4s(7, 3, 9)); ja_e(a, ja_sdot_4s(7, 4, 10));
        ja_e(a, ja_sdot_4s(8, 5, 11)); ja_e(a, ja_sdot_4s(8, 6, 27));
        ja_e(a, ja_addv_4s(7, 7)); ja_e(a, ja_addv_4s(8, 8));
        ja_e(a, ja_fmov_ws(15, 7)); ja_e(a, ja_scvtf_sw(30, 15));
        ja_e(a, ja_fmul_s(30, 30, 18)); ja_e(a, ja_fmul_s(30, 30, 28));
        ja_e(a, ja_fmov_ws(15, 8)); ja_e(a, ja_scvtf_sw(31, 15));
        ja_e(a, ja_fmul_s(31, 31, 19)); ja_e(a, ja_fmul_s(31, 31, 29));
        ja_e(a, ja_fadd_s(30, 30, 31));
        /* Accumulate s30 into sq[m] directly in v22 (m<4) or v23 (m>=4) */
        ja_e(a, ja_add_i(15, 31, 160));
        ja_e(a, ja_lsl_i(12, 10, 2));
        ja_e(a, ja_ldr_s_r(31, 15, 12));
        ja_e(a, ja_fadd_s(31, 31, 30));
        ja_e(a, ja_str_s_r(31, 15, 12));
        ja_e(a, ja_add_i_lsl12(14, 14, 10));   /* tok_buf += 0xA000 */
        ja_e(a, ja_add_i_lsl12(17, 17, 10));
        ja_e(a, ja_add_i(10, 10, 1));
        ja_b(a, "vqg_m32");
        ja_label(a, "vqg_m32_v80");
        ja_e(a, ja_cmp_r(10, 23)); ja_bcond(a, JA_GE, "vqg_ck_nxt");
        ja_e(a, ja_ldr_q(9, 14, 0)); ja_e(a, ja_ldr_q(11, 14, 16));
        ja_e(a, ja_add_i_lsl12(15, 14, 4));
        ja_e(a, ja_ldr_q(10, 15, 0)); ja_e(a, ja_ldr_q(27, 15, 16));
        ja_e(a, ja_ldr_s_o(28, 17, 0)); ja_e(a, ja_ldr_s_o(29, 17, 4));
        ja_e(a, ja_smull_8h(7, 3, 9)); ja_e(a, ja_smull2_8h(30, 3, 9));
        ja_e(a, ja_saddlp_4s(7, 7)); ja_e(a, ja_saddlp_4s(30, 30));
        ja_e(a, ja_addp_4s(7, 7, 30));
        ja_e(a, ja_smull_8h(30, 4, 10)); ja_e(a, ja_smull2_8h(31, 4, 10));
        ja_e(a, ja_saddlp_4s(30, 30)); ja_e(a, ja_saddlp_4s(31, 31));
        ja_e(a, ja_addp_4s(30, 30, 31));
        ja_e(a, ja_add4s(7, 7, 30));
        ja_e(a, ja_smull_8h(8, 5, 11)); ja_e(a, ja_smull2_8h(30, 5, 11));
        ja_e(a, ja_saddlp_4s(8, 8)); ja_e(a, ja_saddlp_4s(30, 30));
        ja_e(a, ja_addp_4s(8, 8, 30));
        ja_e(a, ja_smull_8h(30, 6, 27)); ja_e(a, ja_smull2_8h(31, 6, 27));
        ja_e(a, ja_saddlp_4s(30, 30)); ja_e(a, ja_saddlp_4s(31, 31));
        ja_e(a, ja_addp_4s(30, 30, 31));
        ja_e(a, ja_add4s(8, 8, 30));
        ja_e(a, ja_addv_4s(7, 7)); ja_e(a, ja_addv_4s(8, 8));
        ja_e(a, ja_fmov_ws(15, 7)); ja_e(a, ja_scvtf_sw(30, 15));
        ja_e(a, ja_fmul_s(30, 30, 18)); ja_e(a, ja_fmul_s(30, 30, 28));
        ja_e(a, ja_fmov_ws(15, 8)); ja_e(a, ja_scvtf_sw(31, 15));
        ja_e(a, ja_fmul_s(31, 31, 19)); ja_e(a, ja_fmul_s(31, 31, 29));
        ja_e(a, ja_fadd_s(30, 30, 31));
        ja_e(a, ja_add_i(15, 31, 160));
        ja_e(a, ja_lsl_i(12, 10, 2));
        ja_e(a, ja_ldr_s_r(31, 15, 12));
        ja_e(a, ja_fadd_s(31, 31, 30));
        ja_e(a, ja_str_s_r(31, 15, 12));
        ja_e(a, ja_add_i_lsl12(14, 14, 10));
        ja_e(a, ja_add_i_lsl12(17, 17, 10));
        ja_e(a, ja_add_i(10, 10, 1));
        ja_b(a, "vqg_m32_v80");

        /* ==== sub16 token loop (hoisted sc & has_sdot, no mul!) ==== */
        ja_label(a, "vqg_m16");
        ja_e(a, ja_lsl_i(11, 8, 4));           /* ck*16 */
        ja_e(a, ja_lsrv(4, 9, 11)); ja_e(a, ja_and_15(4, 4));
        ja_e(a, ja_add_i(11, 11, 4));
        ja_e(a, ja_lsrv(5, 9, 11)); ja_e(a, ja_and_15(5, 5));
        ja_e(a, ja_add_i(11, 11, 4));
        ja_e(a, ja_lsrv(6, 9, 11)); ja_e(a, ja_and_15(6, 6));
        ja_e(a, ja_add_i(11, 11, 4));
        ja_e(a, ja_lsrv(7, 9, 11)); ja_e(a, ja_and_15(7, 7));
        ja_label(a, "vqg_m16_lp");
        ja_e(a, ja_cmp_r(10, 23)); ja_bcond(a, JA_GE, "vqg_ck_nxt");
        ja_e(a, ja_ldr_q(9, 14, 0)); ja_e(a, ja_ldr_q(11, 14, 16));
        ja_e(a, ja_add_i_lsl12(15, 14, 4));
        ja_e(a, ja_ldr_q(10, 15, 0)); ja_e(a, ja_ldr_q(27, 15, 16));
        ja_e(a, ja_ldr_s_o(28, 17, 0)); ja_e(a, ja_ldr_s_o(29, 17, 4));
        ja_cbz(a, 13, "vqg_m16_v80");
        ja_e(a, ja_movi_16b(7, 0)); ja_e(a, ja_movi_16b(8, 0));
        ja_e(a, ja_sdot_4s(7, 3, 9)); ja_e(a, ja_sdot_4s(7, 4, 10));
        ja_e(a, ja_sdot_4s(8, 5, 11)); ja_e(a, ja_sdot_4s(8, 6, 27));
        ja_b(a, "vqg_m16_red");
        ja_label(a, "vqg_m16_v80");
        ja_e(a, ja_smull_8h(7, 3, 9)); ja_e(a, ja_smull2_8h(30, 3, 9));
        ja_e(a, ja_saddlp_4s(7, 7)); ja_e(a, ja_saddlp_4s(30, 30));
        ja_e(a, ja_addp_4s(7, 7, 30));
        ja_e(a, ja_smull_8h(30, 4, 10)); ja_e(a, ja_smull2_8h(31, 4, 10));
        ja_e(a, ja_saddlp_4s(30, 30)); ja_e(a, ja_saddlp_4s(31, 31));
        ja_e(a, ja_addp_4s(30, 30, 31));
        ja_e(a, ja_add4s(7, 7, 30));
        ja_e(a, ja_smull_8h(8, 5, 11)); ja_e(a, ja_smull2_8h(30, 5, 11));
        ja_e(a, ja_saddlp_4s(8, 8)); ja_e(a, ja_saddlp_4s(30, 30));
        ja_e(a, ja_addp_4s(8, 8, 30));
        ja_e(a, ja_smull_8h(30, 6, 27)); ja_e(a, ja_smull2_8h(31, 6, 27));
        ja_e(a, ja_saddlp_4s(30, 30)); ja_e(a, ja_saddlp_4s(31, 31));
        ja_e(a, ja_addp_4s(30, 30, 31));
        ja_e(a, ja_add4s(8, 8, 30));
        ja_label(a, "vqg_m16_red");
        ja_e(a, ja_addp_4s(7, 7, 7)); ja_e(a, ja_addp_4s(8, 8, 8));
        ja_e(a, ja_umov_w_s(15, 7, 0)); ja_e(a, ja_umov_w_s(16, 7, 1));
        ja_e(a, ja_mul(15, 15, 4)); ja_e(a, ja_mul(16, 16, 5));
        ja_e(a, ja_add_r(15, 15, 16));
        ja_e(a, ja_scvtf_sw(30, 15)); ja_e(a, ja_fmul_s(30, 30, 28));
        ja_e(a, ja_umov_w_s(15, 8, 0)); ja_e(a, ja_umov_w_s(16, 8, 1));
        ja_e(a, ja_mul(15, 15, 6)); ja_e(a, ja_mul(16, 16, 7));
        ja_e(a, ja_add_r(15, 15, 16));
        ja_e(a, ja_scvtf_sw(31, 15)); ja_e(a, ja_fmul_s(31, 31, 29));
        ja_e(a, ja_fadd_s(30, 30, 31));
        ja_e(a, ja_add_i(15, 31, 160));
        ja_e(a, ja_lsl_i(12, 10, 2));
        ja_e(a, ja_ldr_s_r(31, 15, 12));
        ja_e(a, ja_fadd_s(31, 31, 30));
        ja_e(a, ja_str_s_r(31, 15, 12));
        ja_e(a, ja_add_i_lsl12(14, 14, 10));
        ja_e(a, ja_add_i_lsl12(17, 17, 10));
        ja_e(a, ja_add_i(10, 10, 1));
        ja_b(a, "vqg_m16_lp");
        ja_label(a, "vqg_ck_nxt");
        ja_e(a, ja_add_i(8, 8, 1));
        ja_b(a, "vqg_ck");
        /* Multiply sq[m] by block d_f16 and accumulate into s16..s23; advance rp */
        ja_label(a, "vqg_bd");
        ja_e(a, ja_ldr_o(10, 31, 200));        /* sub16 */
        ja_cbnz(a, 10, "vqg_bd16");
        ja_e(a, 0x79400000U | (34U << 10) | (29U << 5) | 9U); /* ldrh w9, [rp, #68] */
        ja_e(a, ja_add_i(29, 29, 70));
        ja_b(a, "vqg_bda");
        ja_label(a, "vqg_bd16");
        ja_e(a, 0x79400000U | (36U << 10) | (29U << 5) | 9U); /* ldrh w9, [rp, #72] */
        ja_e(a, ja_add_i(29, 29, 74));
        ja_label(a, "vqg_bda");
        ja_e(a, ja_fmov_sw(30, 9));
        ja_e(a, ja_fcvts_h(30, 30));
        ja_e(a, ja_dup_4s_s0(30, 30));
        ja_e(a, ja_ldr_q(31, 31, 160));
        ja_e(a, ja_fmla_4s(20, 31, 30));
        ja_e(a, ja_ldr_q(31, 31, 176));
        ja_e(a, ja_fmla_4s(21, 31, 30));
        ja_e(a, ja_ldr_o(9, 31, 224));
        ja_e(a, ja_add_i(9, 9, 1));
        ja_e(a, ja_str_o(9, 31, 224));
        ja_b(a, "vqg_blk");

        /* ESC tail for row r across all m_tok tokens: unpack v20/v21 -> s16..s23 */
        ja_label(a, "vqg_esc");
        ja_e(a, ja_ins_s_s(16, 20, 0, 0));
        ja_e(a, ja_ins_s_s(17, 20, 0, 1));
        ja_e(a, ja_ins_s_s(18, 20, 0, 2));
        ja_e(a, ja_ins_s_s(19, 20, 0, 3));
        ja_e(a, ja_ins_s_s(20, 21, 0, 0));
        ja_e(a, ja_ins_s_s(22, 21, 0, 2));
        ja_e(a, ja_ins_s_s(23, 21, 0, 3));
        ja_e(a, ja_ins_s_s(21, 21, 0, 1));
        ja_e(a, ja_ldr_o(8, 31, 208));         /* flags */
        ja_e(a, ja_lsr_i(9, 8, 4));
        ja_e(a, ja_and_1(9, 9));
        ja_cbz(a, 9, "vqg_st");
        ja_e(a, ja_ldr_w_o(10, 20, 0x08));     /* rows_pad */
        ja_e(a, ja_mul(11, 10, 28));
        ja_e(a, ja_add_i(11, 11, 7)); ja_e(a, 0x927DF16BU);
        ja_e(a, ja_add_i(12, 20, 0x48));
        ja_e(a, ja_add_r(12, 12, 11));         /* esc_roff */
        ja_e(a, ja_add_i(13, 10, 1));
        ja_e(a, ja_lsl_i(13, 13, 2));
        ja_e(a, ja_add_i(13, 13, 7)); ja_e(a, 0x927DF1ADU);
        ja_e(a, ja_add_r(13, 12, 13));         /* esc_ents */
        ja_e(a, ja_ldr_o(14, 31, 216));        /* cols */
        ja_e(a, ja_ldr_w_o(15, 20, 0x1C));     /* n_esc (pad0 at 0x1C!) */
        ja_e(a, ja_lsl_i(17, 24, 2));
        ja_e(a, ja_ldr_w_r(4, 12, 17));
        ja_e(a, ja_add_i(17, 17, 4));
        ja_e(a, ja_ldr_w_r(5, 12, 17));
        ja_e(a, ja_cmp_r(5, 15));
        ja_e(a, 0x1A8F90A5U);                  /* csel w5, w5, w15, ls */
        ja_label(a, "vqg_el");
        ja_e(a, ja_cmp_r(4, 5)); ja_bcond(a, JA_GE, "vqg_st");
        ja_e(a, ja_lsl_i(6, 4, 2));
        ja_e(a, ja_add_r(6, 13, 6));
        ja_e(a, 0x79400000U | (0U << 10) | (6U << 5) | 7U); /* col */
        ja_e(a, ja_cmp_r(7, 14)); ja_bcond(a, JA_GE, "vqg_st");
        ja_e(a, 0x79400000U | (1U << 10) | (6U << 5) | 9U); /* delta_f16 */
        ja_e(a, ja_fmov_sw(30, 9));
        ja_e(a, ja_fcvts_h(30, 30));
        for (int mm = 0; mm < 8; mm++) {
            char l_esk[24]; snprintf(l_esk, sizeof(l_esk), "vqg_es_%d", mm);
            ja_e(a, ja_cmp_i(23, mm)); ja_bcond(a, JA_LE, l_esk);
            ja_e(a, ja_movz(10, mm, 0));
            ja_e(a, ja_mul(10, 10, 14));
            ja_e(a, ja_add_r(10, 10, 7));
            ja_e(a, ja_lsl_i(10, 10, 2));
            ja_e(a, ja_ldr_s_r(31, 22, 10));
            ja_e(a, ja_fmul_s(31, 31, 30));
            ja_e(a, ja_fadd_s(16 + mm, 16 + mm, 31));
            ja_label(a, l_esk);
        }
        ja_e(a, ja_add_i(4, 4, 1));
        ja_b(a, "vqg_el");

        /* Store out[m * rows + r] = s16..s23 for m = 0..m_tok-1 */
        ja_label(a, "vqg_st");
        for (int mm = 0; mm < 8; mm++) {
            char l_sk[24]; snprintf(l_sk, sizeof(l_sk), "vqg_ss_%d", mm);
            ja_e(a, ja_cmp_i(23, mm)); ja_bcond(a, JA_LE, l_sk);
            ja_e(a, ja_movz(10, mm, 0));
            ja_e(a, ja_mul(10, 10, 26));
            ja_e(a, ja_add_r(10, 10, 24));
            ja_e(a, ja_lsl_i(10, 10, 2));
            ja_e(a, ja_str_s_r(16 + mm, 19, 10));
            ja_label(a, l_sk);
        }
        ja_e(a, ja_add_i(24, 24, 1));
        ja_b(a, "vqg_row");

        ja_label(a, "vqg_done");
        ja_e(a, ja_ldr_q(8,  31, 96));
        ja_e(a, ja_ldr_q(9,  31, 112));
        ja_e(a, ja_ldr_q(10, 31, 128));
        ja_e(a, ja_ldr_q(11, 31, 144));
        ja_e(a, ja_ldp_x(29, 30, 31, 80));
        ja_e(a, ja_ldp_x(27, 28, 31, 64));
        ja_e(a, ja_ldp_x(25, 26, 31, 48));
        ja_e(a, ja_ldp_x(23, 24, 31, 32));
        ja_e(a, ja_ldp_x(21, 22, 31, 16));
        ja_e(a, ja_ldp_x(19, 20, 31, 0));
        ja_e(a, ja_add_i(31, 31, 240));
        ja_e(a, JA_RET);

        /* ---- JTQ2 v6 (JTQ2K) activation quantizer (Q8g32 + optional WHT32) ----
         * x0=orig_x, x1=w_ptr, x2=act_i8, x3=xsc_ptr, x4=cols, x5=cols_pad
         * Layout: act_i8[0..cols_pad-1] = int8 q, act_i8+0x7000 = int16 bsum[2*ng], xsc[0..ng-1] = float d.
         * Zero-libc, preserves x28. */
        ja_label(a, "jc_jtq2k_prep_x");
        ja_e(a, ja_sub_i(31, 31, 240));
        ja_e(a, ja_stp_x(19, 20, 31, 0));
        ja_e(a, ja_stp_x(21, 22, 31, 16));
        ja_e(a, ja_stp_x(23, 24, 31, 32));
        ja_e(a, ja_stp_x(25, 26, 31, 48));
        ja_e(a, ja_stp_x(27, 29, 31, 64));
        ja_e(a, ja_str_o(30, 31, 80));
        ja_e(a, ja_mov(19, 0));                /* x19 = orig_x */
        ja_e(a, ja_mov(20, 1));                /* x20 = w_ptr */
        ja_e(a, ja_mov(21, 2));                /* x21 = act_i8 */
        ja_e(a, ja_mov(22, 3));                /* x22 = xsc_ptr */
        ja_e(a, ja_mov(23, 4));                /* x23 = cols */
        ja_e(a, ja_mov(24, 5));                /* x24 = cols_pad */
        ja_e(a, ja_ldr_w_o(9, 20, 0x10));      /* flags */
        ja_e(a, ja_lsr_i(25, 9, 9));
        ja_e(a, ja_and_1(25, 25));             /* x25 = use_wht */
        ja_e(a, ja_lsr_i(26, 24, 5));          /* x26 = ng = cols_pad >> 5 */
        ja_e(a, ja_movz(27, 0, 0));            /* x27 = g */
        ja_e(a, ja_add_i(29, 31, 96));         /* x29 = &xbuf[0] (128 B) */

        ja_label(a, "j2kp_g");
        ja_e(a, ja_cmp_r(27, 26)); ja_bcond(a, JA_GE, "j2kp_done");
        /* Copy 32 floats (zero-padded past cols), optional WHT32 sign flip */
        ja_e(a, ja_lsl_i(10, 27, 5));          /* x10 = g * 32 */
        ja_e(a, ja_movz(11, 0, 0));            /* i = 0 */
        ja_label(a, "j2kp_cp");
        ja_e(a, ja_cmp_i(11, 32)); ja_bcond(a, JA_GE, "j2kp_wht");
        ja_e(a, ja_add_r(12, 10, 11));         /* c = g*32 + i */
        ja_e(a, ja_fmov_sw(0, 31));            /* s0 = 0.0f */
        ja_e(a, ja_cmp_r(12, 23)); ja_bcond(a, JA_GE, "j2kp_stx");
        ja_e(a, ja_lsl_i(13, 12, 2));
        ja_e(a, ja_ldr_s_r(0, 19, 13));        /* s0 = orig_x[c] */
        ja_cbz(a, 25, "j2kp_stx");
        /* h = ((c & 255) * 0x9E3779B1u); h ^= h >> 16; if (h & 1) s0 = -s0 */
        ja_e(a, ja_and_ff(14, 12));
        ja_load_u64(a, 15, 0x9E3779B1ULL);
        ja_e(a, ja_mul(14, 14, 15));
        ja_load_u64(a, 15, 0xFFFFFFFFULL);
        ja_e(a, ja_and_r(14, 14, 15));         /* uint32_t h */
        ja_e(a, ja_lsr_i(15, 14, 16));
        ja_e(a, ja_eor_r(14, 14, 15));
        ja_e(a, ja_and_1(14, 14));
        ja_cbz(a, 14, "j2kp_stx");
        ja_e(a, ja_fneg_s(0, 0));
        ja_label(a, "j2kp_stx");
        ja_e(a, ja_lsl_i(13, 11, 2));
        ja_e(a, ja_str_s_r(0, 29, 13));
        ja_e(a, ja_add_i(11, 11, 1));
        ja_b(a, "j2kp_cp");

        ja_label(a, "j2kp_wht");
        ja_cbz(a, 25, "j2kp_amax");
        /* 5-stage FWHT32 in-place on xbuf[0..31] */
        ja_e(a, ja_movz(12, 1, 0));            /* len = 1 */
        ja_label(a, "j2kp_wl");
        ja_e(a, ja_cmp_i(12, 32)); ja_bcond(a, JA_GE, "j2kp_wsc");
        ja_e(a, ja_lsl_i(13, 12, 1));          /* step = len * 2 */
        ja_e(a, ja_movz(14, 0, 0));            /* i = 0 */
        ja_label(a, "j2kp_wi");
        ja_e(a, ja_cmp_i(14, 32)); ja_bcond(a, JA_GE, "j2kp_wln");
        ja_e(a, ja_movz(15, 0, 0));            /* j = 0 */
        ja_label(a, "j2kp_wj");
        ja_e(a, ja_cmp_r(15, 12)); ja_bcond(a, JA_GE, "j2kp_win");
        ja_e(a, ja_add_r(16, 14, 15));
        ja_e(a, ja_lsl_i(16, 16, 2));          /* off_a */
        ja_e(a, ja_add_r(17, 14, 15));
        ja_e(a, ja_add_r(17, 17, 12));
        ja_e(a, ja_lsl_i(17, 17, 2));          /* off_b */
        ja_e(a, ja_ldr_s_r(0, 29, 16));
        ja_e(a, ja_ldr_s_r(1, 29, 17));
        ja_e(a, ja_fadd_s(2, 0, 1));
        ja_e(a, ja_fsub_s(3, 0, 1));
        ja_e(a, ja_str_s_r(2, 29, 16));
        ja_e(a, ja_str_s_r(3, 29, 17));
        ja_e(a, ja_add_i(15, 15, 1));
        ja_b(a, "j2kp_wj");
        ja_label(a, "j2kp_win");
        ja_e(a, ja_add_r(14, 14, 13));
        ja_b(a, "j2kp_wi");
        ja_label(a, "j2kp_wln");
        ja_e(a, ja_mov(12, 13));
        ja_b(a, "j2kp_wl");

        ja_label(a, "j2kp_wsc");
        ja_load_u64(a, 12, 0x3E3504F3ULL);     /* 1 / sqrt(32) */
        ja_e(a, ja_fmov_sw(4, 12));
        ja_e(a, ja_movz(11, 0, 0));
        ja_label(a, "j2kp_wscl");
        ja_e(a, ja_cmp_i(11, 32)); ja_bcond(a, JA_GE, "j2kp_amax");
        ja_e(a, ja_lsl_i(13, 11, 2));
        ja_e(a, ja_ldr_s_r(0, 29, 13));
        ja_e(a, ja_fmul_s(0, 0, 4));
        ja_e(a, ja_str_s_r(0, 29, 13));
        ja_e(a, ja_add_i(11, 11, 1));
        ja_b(a, "j2kp_wscl");

        /* amax over xbuf[0..31] */
        ja_label(a, "j2kp_amax");
        ja_e(a, ja_fmov_sw(3, 31));            /* s3 = amax = 0.0f */
        ja_e(a, ja_movz(11, 0, 0));
        ja_label(a, "j2kp_amx");
        ja_e(a, ja_cmp_i(11, 32)); ja_bcond(a, JA_GE, "j2kp_sc");
        ja_e(a, ja_lsl_i(13, 11, 2));
        ja_e(a, ja_ldr_s_r(0, 29, 13));
        ja_e(a, ja_fabs_s(0, 0));
        ja_e(a, ja_fmax_s(3, 3, 0));
        ja_e(a, ja_add_i(11, 11, 1));
        ja_b(a, "j2kp_amx");

        ja_label(a, "j2kp_sc");
        ja_e(a, ja_fmov_sw(4, 31));            /* s4 = sc = 0.0f */
        ja_e(a, ja_fmov_sw(5, 31));            /* s5 = inv = 0.0f */
        ja_e(a, ja_fcmp0_s(3)); ja_bcond(a, JA_EQ, "j2kp_sc_st");
        ja_load_u64(a, 12, 0x42FE0000ULL);     /* 127.0f */
        ja_e(a, ja_fmov_sw(6, 12));
        ja_e(a, ja_fdiv_s(4, 3, 6));           /* sc = amax / 127.0f */
        ja_load_u64(a, 12, 0x3F800000ULL);     /* 1.0f */
        ja_e(a, ja_fmov_sw(6, 12));
        ja_e(a, ja_fdiv_s(5, 6, 4));           /* inv = 1.0f / sc */
        ja_label(a, "j2kp_sc_st");
        ja_e(a, ja_lsl_i(13, 27, 2));
        ja_e(a, ja_str_s_r(4, 22, 13));        /* xsc[g] = sc */

        /* Quantize 32 values (round-half-even, clamp [-127, 127]) and accumulate bsum[0], bsum[1] */
        ja_e(a, ja_movz(14, 0, 0));            /* s0 = 0 */
        ja_e(a, ja_movz(15, 0, 0));            /* s1 = 0 */
        ja_e(a, ja_movz(11, 0, 0));            /* i = 0 */
        ja_e(a, ja_lsl_i(10, 27, 5));          /* g * 32 */
        ja_label(a, "j2kp_q");
        ja_e(a, ja_cmp_i(11, 32)); ja_bcond(a, JA_GE, "j2kp_bs");
        ja_e(a, ja_lsl_i(13, 11, 2));
        ja_e(a, ja_ldr_s_r(0, 29, 13));
        ja_e(a, ja_fmul_s(0, 0, 5));
        ja_e(a, ja_fcvtns_ws(16, 0));          /* w16 = rint_even */
        ja_e(a, ja_sxtw(16, 16));
        ja_e(a, ja_cmp_i(16, 127)); ja_bcond(a, JA_LE, "j2kp_clo");
        ja_e(a, ja_movz(16, 127, 0));
        ja_label(a, "j2kp_clo");
        ja_e(a, ja_movn(17, 126, 0));          /* x17 = -127 */
        ja_e(a, ja_cmp_r(16, 17)); ja_bcond(a, JA_GE, "j2kp_qst");
        ja_e(a, ja_mov(16, 17));
        ja_label(a, "j2kp_qst");
        ja_e(a, ja_add_r(13, 10, 11));
        ja_e(a, ja_strb_r(16, 21, 13));        /* act_i8[g*32 + i] = (int8)q */
        ja_e(a, ja_cmp_i(11, 16)); ja_bcond(a, JA_GE, "j2kp_bs1");
        ja_e(a, ja_add_r(14, 14, 16));
        ja_b(a, "j2kp_qn");
        ja_label(a, "j2kp_bs1");
        ja_e(a, ja_add_r(15, 15, 16));
        ja_label(a, "j2kp_qn");
        ja_e(a, ja_add_i(11, 11, 1));
        ja_b(a, "j2kp_q");

        ja_label(a, "j2kp_bs");
        ja_e(a, ja_add_i_lsl12(13, 21, 7));    /* act_i8 + 0x7000 */
        ja_e(a, ja_lsl_i(17, 27, 1));          /* g * 2 (uint16 idx) */
        ja_e(a, ja_strh_s(14, 13, 17));        /* bsum[g*2] = (int16)s0 */
        ja_e(a, ja_add_i(17, 17, 1));
        ja_e(a, ja_strh_s(15, 13, 17));        /* bsum[g*2+1] = (int16)s1 */
        ja_e(a, ja_add_i(27, 27, 1));
        ja_b(a, "j2kp_g");

        ja_label(a, "j2kp_done");
        ja_e(a, ja_ldr_o(30, 31, 80));
        ja_e(a, ja_ldp_x(27, 29, 31, 64));
        ja_e(a, ja_ldp_x(25, 26, 31, 48));
        ja_e(a, ja_ldp_x(23, 24, 31, 32));
        ja_e(a, ja_ldp_x(21, 22, 31, 16));
        ja_e(a, ja_ldp_x(19, 20, 31, 0));
        ja_e(a, ja_add_i(31, 31, 240));
        ja_e(a, JA_RET);

        /* ---- JTQ2 v6 (JTQ2K) 4-row tile kernel (exact Q8g32 + ASYM-16 + d/dmin) ----
         * x0=out, x1=w_ptr, x2=act_i8, x3=xsc_ptr, x4=end_row, x5=ti, x7=hwcap, x8=first_row */
        ja_label(a, "jc_jtq2k_4tile");
        ja_e(a, ja_sub_i(31, 31, 128));
        ja_e(a, ja_stp_x(19, 20, 31, 0));
        ja_e(a, ja_stp_x(21, 22, 31, 16));
        ja_e(a, ja_stp_x(23, 24, 31, 32));
        ja_e(a, ja_stp_x(25, 26, 31, 48));
        ja_e(a, ja_stp_x(27, 29, 31, 64));
        ja_e(a, ja_str_o(30, 31, 80));
        ja_e(a, ja_str_o(8, 31, 88));          /* first_row */
        ja_e(a, ja_mov(19, 0));                /* out */
        ja_e(a, ja_mov(20, 1));                /* w_ptr */
        ja_e(a, ja_mov(21, 2));                /* act_i8 */
        ja_e(a, ja_mov(22, 3));                /* xsc_ptr */
        ja_e(a, ja_mov(23, 4));                /* end_row */
        ja_e(a, ja_lsl_i(24, 5, 2));           /* r = ti * 4 */
        ja_e(a, ja_add_i(25, 24, 4));          /* r_end = min(r+4, end_row) */
        ja_e(a, ja_cmp_r(25, 23)); ja_bcond(a, JA_LE, "j2k4_rend");
        ja_e(a, ja_mov(25, 23));
        ja_label(a, "j2k4_rend");
        ja_e(a, ja_cmp_r(24, 8)); ja_bcond(a, JA_GE, "j2k4_rlo");
        ja_e(a, ja_mov(24, 8));                /* r = max(r, first_row) */
        ja_label(a, "j2k4_rlo");
        ja_e(a, ja_ldr_w_o(26, 20, 0x0C));     /* cols_pad */
        ja_e(a, ja_lsr_i(26, 26, 8));          /* nb = cols_pad >> 8 */
        ja_e(a, ja_add_i_lsl12(29, 21, 7));    /* x29 = bsum = act_i8 + 0x7000 */

        ja_label(a, "j2k4_r");
        ja_e(a, ja_cmp_r(24, 25)); ja_bcond(a, JA_GE, "j2k4_done");
        /* rp = w_ptr + 0x28 + (r * nb) * 84 */
        ja_e(a, ja_mul(9, 24, 26));
        ja_e(a, ja_movz(10, 84, 0));
        ja_e(a, ja_mul(9, 9, 10));
        ja_e(a, ja_add_i(9, 9, 0x28));
        ja_e(a, ja_add_r(9, 20, 9));           /* x9 = bp (row block ptr) */
        ja_e(a, ja_fmov_sw(0, 31));            /* s0 = sumf = 0.0f */
        ja_e(a, ja_movz(27, 0, 0));            /* x27 = b */

        ja_label(a, "j2k4_b");
        ja_e(a, ja_cmp_r(27, 26)); ja_bcond(a, JA_GE, "j2k4_rst");
        /* d = f16(*(bp+80)), dm = f16(*(bp+82)) */
        ja_e(a, ja_movz(10, 40, 0));           /* uint16 idx 40 = byte 80 */
        ja_e(a, ja_ldrh_s(11, 9, 10));
        ja_e(a, ja_fmov_sw(1, 11));
        ja_e(a, ja_fcvts_h(1, 1));             /* s1 = d */
        ja_e(a, ja_movz(10, 41, 0));           /* uint16 idx 41 = byte 82 */
        ja_e(a, ja_ldrh_s(11, 9, 10));
        ja_e(a, ja_fmov_sw(2, 11));
        ja_e(a, ja_fcvts_h(2, 2));             /* s2 = dmin */
        ja_e(a, ja_fmov_sw(3, 31));            /* s3 = sd = 0.0f */
        ja_e(a, ja_fmov_sw(4, 31));            /* s4 = sm = 0.0f */

        ja_e(a, ja_movz(10, 0, 0));            /* x10 = h (0..7) */
        ja_label(a, "j2k4_h");
        ja_e(a, ja_cmp_i(10, 8)); ja_bcond(a, JA_GE, "j2k4_bn");
        ja_e(a, ja_lsl_i(11, 27, 3));
        ja_e(a, ja_add_r(11, 11, 10));         /* x11 = g = b*8 + h */
        ja_e(a, ja_movz(12, 0, 0));            /* w12 = hsum = 0 */
        ja_e(a, ja_movz(13, 0, 0));            /* w13 = hmin = 0 */

        ja_e(a, ja_movz(14, 0, 0));            /* x14 = hf (0..1) */
        ja_label(a, "j2k4_hf");
        ja_e(a, ja_cmp_i(14, 2)); ja_bcond(a, JA_GE, "j2k4_hacc");
        ja_e(a, ja_lsl_i(15, 10, 1));
        ja_e(a, ja_add_r(15, 15, 14));         /* h*2 + hf */
        ja_e(a, ja_ldrb_r(15, 9, 15));         /* scb */
        ja_e(a, ja_and_15(16, 15));            /* x16 = sc */
        ja_e(a, ja_lsr_i(15, 15, 4));
        ja_e(a, ja_and_15(15, 15));            /* x15 = mn */
        /* bsum[g*2 + hf] (int16) */
        ja_e(a, ja_lsl_i(17, 11, 1));
        ja_e(a, ja_add_r(17, 17, 14));
        ja_e(a, ja_ldrh_s(17, 29, 17));
        ja_e(a, 0x13003C00U | (17U << 5) | 17U); /* sxth w17, w17 */
        ja_e(a, ja_sxtw(17, 17));
        ja_e(a, ja_mul(17, 15, 17));
        ja_e(a, ja_add_r(13, 13, 17));         /* hmin += mn * bsum */

        /* 4-byte dot loop (16 weights x 16 int8 activations) */
        ja_e(a, ja_lsl_i(15, 10, 3));          /* h*8 */
        ja_e(a, ja_lsl_i(17, 14, 2));          /* hf*4 */
        ja_e(a, ja_add_r(15, 15, 17));
        ja_e(a, ja_add_i(15, 15, 16));
        ja_e(a, ja_add_r(15, 9, 15));          /* x15 = qb */
        ja_e(a, ja_lsl_i(17, 11, 5));          /* g*32 */
        ja_e(a, ja_lsl_i(8, 14, 4));           /* hf*16 */
        ja_e(a, ja_add_r(17, 17, 8));
        ja_e(a, ja_add_r(17, 21, 17));         /* x17 = xb */
        ja_e(a, ja_movz(8, 0, 0));             /* dot = 0 */
        ja_e(a, ja_str_o(10, 31, 96));         /* save h */
        ja_e(a, ja_str_o(11, 31, 104));        /* save g */
        ja_e(a, ja_str_o(14, 31, 112));        /* save hf */
        ja_e(a, ja_movz(10, 0, 0));            /* i = 0..3 */
        ja_label(a, "j2k4_d");
        ja_e(a, ja_cmp_i(10, 4)); ja_bcond(a, JA_GE, "j2k4_dn");
        ja_e(a, ja_ldrb_r(11, 15, 10));        /* bt */
        ja_e(a, ja_lsl_i(14, 10, 2));          /* i*4 */
        /* q0 */
        ja_e(a, 0x92400400U | (11U << 5) | 0U); /* and x0, x11, #3 */
        ja_e(a, ja_ldrsb_r(1, 17, 14));
        ja_e(a, ja_mul(0, 0, 1));
        ja_e(a, ja_add_r(8, 8, 0));
        /* q1 */
        ja_e(a, ja_lsr_i(0, 11, 2));
        ja_e(a, 0x92400400U | (0U << 5) | 0U);
        ja_e(a, ja_add_i(2, 14, 1));
        ja_e(a, ja_ldrsb_r(1, 17, 2));
        ja_e(a, ja_mul(0, 0, 1));
        ja_e(a, ja_add_r(8, 8, 0));
        /* q2 */
        ja_e(a, ja_lsr_i(0, 11, 4));
        ja_e(a, 0x92400400U | (0U << 5) | 0U);
        ja_e(a, ja_add_i(2, 14, 2));
        ja_e(a, ja_ldrsb_r(1, 17, 2));
        ja_e(a, ja_mul(0, 0, 1));
        ja_e(a, ja_add_r(8, 8, 0));
        /* q3 */
        ja_e(a, ja_lsr_i(0, 11, 6));
        ja_e(a, 0x92400400U | (0U << 5) | 0U);
        ja_e(a, ja_add_i(2, 14, 3));
        ja_e(a, ja_ldrsb_r(1, 17, 2));
        ja_e(a, ja_mul(0, 0, 1));
        ja_e(a, ja_add_r(8, 8, 0));
        ja_e(a, ja_add_i(10, 10, 1));
        ja_b(a, "j2k4_d");
        ja_label(a, "j2k4_dn");
        ja_e(a, ja_ldr_o(10, 31, 96));         /* restore h */
        ja_e(a, ja_ldr_o(11, 31, 104));        /* restore g */
        ja_e(a, ja_ldr_o(14, 31, 112));        /* restore hf */
        ja_e(a, ja_sxtw(8, 8));
        ja_e(a, ja_mul(8, 16, 8));
        ja_e(a, ja_add_r(12, 12, 8));          /* hsum += sc * dot */
        ja_e(a, ja_add_i(14, 14, 1));
        ja_b(a, "j2k4_hf");

        ja_label(a, "j2k4_hacc");
        ja_e(a, ja_lsl_i(14, 11, 2));
        ja_e(a, ja_ldr_s_r(5, 22, 14));        /* s5 = xd = xsc[g] */
        ja_e(a, ja_scvtf_sw(6, 12));           /* s6 = float(hsum) */
        ja_e(a, ja_fmul_s(6, 6, 5));
        ja_e(a, ja_fadd_s(3, 3, 6));           /* sd += xd * hsum */
        ja_e(a, ja_scvtf_sw(6, 13));           /* s6 = float(hmin) */
        ja_e(a, ja_fmul_s(6, 6, 5));
        ja_e(a, ja_fadd_s(4, 4, 6));           /* sm += xd * hmin */
        ja_e(a, ja_add_i(10, 10, 1));
        ja_b(a, "j2k4_h");

        ja_label(a, "j2k4_bn");
        ja_e(a, ja_fmul_s(3, 3, 1));           /* d * sd */
        ja_e(a, ja_fmul_s(4, 4, 2));           /* dm * sm */
        ja_e(a, ja_fsub_s(3, 3, 4));
        ja_e(a, ja_fadd_s(0, 0, 3));           /* sumf += d*sd - dm*sm */
        ja_e(a, ja_add_i(9, 9, 84));           /* bp += 84 */
        ja_e(a, ja_add_i(27, 27, 1));
        ja_b(a, "j2k4_b");

        ja_label(a, "j2k4_rst");
        ja_e(a, ja_ldr_o(10, 31, 88));         /* first_row */
        ja_e(a, ja_sub_r(10, 24, 10));         /* r - first_row */
        ja_e(a, ja_lsl_i(10, 10, 2));
        ja_e(a, ja_str_s_r(0, 19, 10));        /* out[r - first_row] = sumf */
        ja_e(a, ja_add_i(24, 24, 1));
        ja_b(a, "j2k4_r");

        ja_label(a, "j2k4_done");
        ja_e(a, ja_ldr_o(30, 31, 80));
        ja_e(a, ja_ldp_x(27, 29, 31, 64));
        ja_e(a, ja_ldp_x(25, 26, 31, 48));
        ja_e(a, ja_ldp_x(23, 24, 31, 32));
        ja_e(a, ja_ldp_x(21, 22, 31, 16));
        ja_e(a, ja_ldp_x(19, 20, 31, 0));
        ja_e(a, ja_add_i(31, 31, 128));
        ja_e(a, JA_RET);

        /* ---- JTQ4 v6 (JTQ4K: 1024u, 18 B/32, INT8-g32 + auto-WHT32) 4-row tile kernel ----
         * x0=out, x1=w_ptr, x2=act_i8, x3=xsc_ptr, x4=end_row, x5=ti, x7=hwcap, x8=first_row */
        ja_label(a, "jc_jtq4k_4tile");
        ja_e(a, ja_sub_i(31, 31, 96));
        ja_e(a, ja_stp_x(19, 20, 31, 0));
        ja_e(a, ja_stp_x(21, 22, 31, 16));
        ja_e(a, ja_stp_x(23, 24, 31, 32));
        ja_e(a, ja_stp_x(25, 26, 31, 48));
        ja_e(a, ja_stp_x(27, 30, 31, 64));
        ja_e(a, ja_str_o(8, 31, 80));           /* first_row */
        ja_e(a, ja_mov(19, 0));                /* out */
        ja_e(a, ja_add_i(20, 1, 0x28));        /* bp0 */
        ja_e(a, ja_mov(21, 2));                /* act_i8 */
        ja_e(a, ja_mov(22, 3));                /* xsc_ptr */
        ja_e(a, ja_ldr_w_o(23, 1, 0x0C));      /* cols_pad */
        ja_e(a, ja_lsr_i(23, 23, 5));          /* nb = cols_pad >> 5 */
        ja_e(a, ja_movz(24, 18, 0));
        ja_e(a, ja_mul(24, 23, 24));           /* row_bytes = nb * 18 */
        ja_e(a, ja_lsl_i(25, 5, 2));           /* r = ti * 4 */
        ja_e(a, ja_cmp_r(25, 8));
        ja_e(a, 0x9A88A339U);                  /* csel x25, x25, x8, ge (clamp >= first_row) */
        ja_e(a, ja_lsl_i(26, 5, 2));
        ja_e(a, ja_add_i(26, 26, 4));
        ja_e(a, ja_cmp_r(26, 4));
        ja_e(a, 0x9A84B35AU);                  /* csel x26, x26, x4, lt */
        ja_label(a, "j4k_row");
        ja_e(a, ja_cmp_r(25, 26)); ja_bcond(a, JA_GE, "j4k_done");
        ja_e(a, ja_mul(9, 25, 24));
        ja_e(a, ja_add_r(9, 20, 9));           /* rp = bp0 + r * row_bytes */
        ja_e(a, ja_fmov_sw(0, 31));            /* s0 = acc = 0.0f */
        ja_e(a, ja_movz(10, 0, 0));            /* b = 0 */
        ja_label(a, "j4k_blk");
        ja_e(a, ja_cmp_r(10, 23)); ja_bcond(a, JA_GE, "j4k_st");
        ja_e(a, ja_movz(11, 18, 0));
        ja_e(a, ja_mul(11, 10, 11));
        ja_e(a, ja_add_r(11, 9, 11));          /* bp = rp + b * 18 */
        ja_e(a, ja_movz(12, 0, 0));
        ja_e(a, ja_ldrh_s(13, 11, 12));        /* d_f16 */
        ja_e(a, ja_fmov_sw(1, 13));
        ja_e(a, ja_fcvts_h(1, 1));             /* s1 = d */
        ja_e(a, ja_lsl_i(12, 10, 2));
        ja_e(a, ja_ldr_s_r(2, 22, 12));        /* s2 = xd[b] */
        ja_e(a, ja_fmul_s(1, 1, 2));           /* s1 = d * xd[b] */
        ja_e(a, ja_lsl_i(14, 10, 5));          /* base = b * 32 */
        ja_e(a, ja_movz(15, 0, 0));            /* isum = 0 */
        ja_e(a, ja_movz(16, 0, 0));            /* i = 0 */
        ja_label(a, "j4k_i");
        ja_e(a, ja_cmp_i(16, 16)); ja_bcond(a, JA_GE, "j4k_bnxt");
        ja_e(a, ja_add_i(12, 16, 2));
        ja_e(a, ja_ldrb_r(13, 11, 12));        /* pv = bp[2 + i] */
        ja_e(a, ja_movz(17, 15, 0));
        ja_e(a, 0x8A1101B1U);                  /* and x17, x13, x17 (#0xf) */
        ja_e(a, ja_sub_i(17, 17, 8));
        ja_e(a, ja_add_r(12, 14, 16));
        ja_e(a, ja_ldrsb_r(12, 21, 12));       /* qx[base + i] */
        ja_e(a, ja_mul(17, 17, 12));
        ja_e(a, ja_add_r(15, 15, 17));
        ja_e(a, ja_lsr_i(13, 13, 4));
        ja_e(a, ja_sub_i(13, 13, 8));
        ja_e(a, ja_add_r(12, 14, 16));
        ja_e(a, ja_add_i(12, 12, 16));
        ja_e(a, ja_ldrsb_r(12, 21, 12));       /* qx[base + i + 16] */
        ja_e(a, ja_mul(13, 13, 12));
        ja_e(a, ja_add_r(15, 15, 13));
        ja_e(a, ja_add_i(16, 16, 1));
        ja_b(a, "j4k_i");
        ja_label(a, "j4k_bnxt");
        ja_e(a, ja_scvtf_sw(3, 15));
        ja_e(a, ja_fmul_s(3, 1, 3));
        ja_e(a, ja_fadd_s(0, 0, 3));
        ja_e(a, ja_add_i(10, 10, 1));
        ja_b(a, "j4k_blk");
        ja_label(a, "j4k_st");
        ja_e(a, ja_ldr_o(12, 31, 80));
        ja_e(a, ja_sub_r(12, 25, 12));
        ja_e(a, ja_lsl_i(12, 12, 2));
        ja_e(a, ja_str_s_r(0, 19, 12));
        ja_e(a, ja_add_i(25, 25, 1));
        ja_b(a, "j4k_row");
        ja_label(a, "j4k_done");
        ja_e(a, ja_ldp_x(27, 30, 31, 64));
        ja_e(a, ja_ldp_x(25, 26, 31, 48));
        ja_e(a, ja_ldp_x(23, 24, 31, 32));
        ja_e(a, ja_ldp_x(21, 22, 31, 16));
        ja_e(a, ja_ldp_x(19, 20, 31, 0));
        ja_e(a, ja_add_i(31, 31, 96));
        ja_e(a, JA_RET);

        /* ---- JTQ8 v6 (JTQ8K: 2048u, 34 B/32, INT8-g32 + auto-WHT32) 4-row tile kernel ----
         * x0=out, x1=w_ptr, x2=act_i8, x3=xsc_ptr, x4=end_row, x5=ti, x7=hwcap, x8=first_row */
        ja_label(a, "jc_jtq8k_4tile");
        ja_e(a, ja_sub_i(31, 31, 96));
        ja_e(a, ja_stp_x(19, 20, 31, 0));
        ja_e(a, ja_stp_x(21, 22, 31, 16));
        ja_e(a, ja_stp_x(23, 24, 31, 32));
        ja_e(a, ja_stp_x(25, 26, 31, 48));
        ja_e(a, ja_stp_x(27, 30, 31, 64));
        ja_e(a, ja_str_o(8, 31, 80));           /* first_row */
        ja_e(a, ja_mov(19, 0));                /* out */
        ja_e(a, ja_add_i(20, 1, 0x28));        /* bp0 */
        ja_e(a, ja_mov(21, 2));                /* act_i8 */
        ja_e(a, ja_mov(22, 3));                /* xsc_ptr */
        ja_e(a, ja_ldr_w_o(23, 1, 0x0C));      /* cols_pad */
        ja_e(a, ja_lsr_i(23, 23, 5));          /* nb = cols_pad >> 5 */
        ja_e(a, ja_movz(24, 34, 0));
        ja_e(a, ja_mul(24, 23, 24));           /* row_bytes = nb * 34 */
        ja_e(a, ja_lsl_i(25, 5, 2));           /* r = ti * 4 */
        ja_e(a, ja_cmp_r(25, 8));
        ja_e(a, 0x9A88A339U);                  /* csel x25, x25, x8, ge */
        ja_e(a, ja_lsl_i(26, 5, 2));
        ja_e(a, ja_add_i(26, 26, 4));
        ja_e(a, ja_cmp_r(26, 4));
        ja_e(a, 0x9A84B35AU);                  /* csel x26, x26, x4, lt */
        ja_label(a, "j8k_row");
        ja_e(a, ja_cmp_r(25, 26)); ja_bcond(a, JA_GE, "j8k_done");
        ja_e(a, ja_mul(9, 25, 24));
        ja_e(a, ja_add_r(9, 20, 9));           /* rp */
        ja_e(a, ja_fmov_sw(0, 31));            /* s0 = acc = 0.0f */
        ja_e(a, ja_movz(10, 0, 0));            /* b = 0 */
        ja_label(a, "j8k_blk");
        ja_e(a, ja_cmp_r(10, 23)); ja_bcond(a, JA_GE, "j8k_st");
        ja_e(a, ja_movz(11, 34, 0));
        ja_e(a, ja_mul(11, 10, 11));
        ja_e(a, ja_add_r(11, 9, 11));          /* bp */
        ja_e(a, ja_movz(12, 0, 0));
        ja_e(a, ja_ldrh_s(13, 11, 12));        /* d_f16 */
        ja_e(a, ja_fmov_sw(1, 13));
        ja_e(a, ja_fcvts_h(1, 1));             /* s1 = d */
        ja_e(a, ja_lsl_i(12, 10, 2));
        ja_e(a, ja_ldr_s_r(2, 22, 12));        /* s2 = xd[b] */
        ja_e(a, ja_fmul_s(1, 1, 2));           /* s1 = d * xd[b] */
        ja_e(a, ja_lsl_i(14, 10, 5));          /* base = b * 32 */
        ja_e(a, ja_movz(15, 0, 0));            /* isum = 0 */
        ja_e(a, ja_movz(16, 0, 0));            /* i = 0 */
        ja_label(a, "j8k_i");
        ja_e(a, ja_cmp_i(16, 32)); ja_bcond(a, JA_GE, "j8k_bnxt");
        ja_e(a, ja_add_i(12, 16, 2));
        ja_e(a, ja_ldrsb_r(13, 11, 12));       /* qs[i] */
        ja_e(a, ja_add_r(12, 14, 16));
        ja_e(a, ja_ldrsb_r(12, 21, 12));       /* qx[base + i] */
        ja_e(a, ja_mul(13, 13, 12));
        ja_e(a, ja_add_r(15, 15, 13));
        ja_e(a, ja_add_i(16, 16, 1));
        ja_b(a, "j8k_i");
        ja_label(a, "j8k_bnxt");
        ja_e(a, ja_scvtf_sw(3, 15));
        ja_e(a, ja_fmul_s(3, 1, 3));
        ja_e(a, ja_fadd_s(0, 0, 3));
        ja_e(a, ja_add_i(10, 10, 1));
        ja_b(a, "j8k_blk");
        ja_label(a, "j8k_st");
        ja_e(a, ja_ldr_o(12, 31, 80));
        ja_e(a, ja_sub_r(12, 25, 12));
        ja_e(a, ja_lsl_i(12, 12, 2));
        ja_e(a, ja_str_s_r(0, 19, 12));
        ja_e(a, ja_add_i(25, 25, 1));
        ja_b(a, "j8k_row");
        ja_label(a, "j8k_done");
        ja_e(a, ja_ldp_x(27, 30, 31, 64));
        ja_e(a, ja_ldp_x(25, 26, 31, 48));
        ja_e(a, ja_ldp_x(23, 24, 31, 32));
        ja_e(a, ja_ldp_x(21, 22, 31, 16));
        ja_e(a, ja_ldp_x(19, 20, 31, 0));
        ja_e(a, ja_add_i(31, 31, 96));
        ja_e(a, JA_RET);

        /* ---- JTQ2 v6 (JTQ2K) batched 4-row tile kernel (reuses jc_jtq2k_4tile per token) ----
         * x0=out, x1=w_ptr, x2=buf (m_tok at +0x50000), x3=x_mat, x4=rows, x5=ti, x7=hwcap */
        ja_label(a, "jc_jtq2k_gemm_4tile");
        ja_e(a, ja_sub_i(31, 31, 80));
        ja_e(a, ja_stp_x(19, 20, 31, 0));
        ja_e(a, ja_stp_x(21, 22, 31, 16));
        ja_e(a, ja_stp_x(23, 24, 31, 32));
        ja_e(a, ja_stp_x(25, 26, 31, 48));
        ja_e(a, ja_stp_x(27, 30, 31, 64));
        ja_e(a, ja_mov(19, 0));                /* out */
        ja_e(a, ja_mov(20, 1));                /* w_ptr */
        ja_e(a, ja_mov(21, 2));                /* buf */
        ja_e(a, ja_mov(22, 4));                /* rows */
        ja_e(a, ja_mov(23, 5));                /* ti */
        ja_e(a, ja_mov(24, 7));                /* hwcap */
        ja_load_u64(a, 9, 0x50000ULL);
        ja_e(a, ja_add_r(9, 21, 9));
        ja_e(a, ja_ldr_o(25, 9, 0));           /* m_tok */
        ja_e(a, ja_ldr_w_o(27, 20, 0x10));     /* x27 = flags (preserved across bl!) */
        ja_e(a, ja_movz(26, 0, 0));            /* m = 0 */
        ja_label(a, "j2kg_m");
        ja_e(a, ja_cmp_r(26, 25)); ja_bcond(a, JA_GE, "j2kg_done");
        ja_e(a, ja_mul(9, 26, 22));
        ja_e(a, ja_lsl_i(9, 9, 2));
        ja_e(a, ja_add_r(0, 19, 9));           /* out + m*rows*4 */
        ja_e(a, ja_mov(1, 20));                /* w_ptr */
        ja_load_u64(a, 10, 0xA000ULL);
        ja_e(a, ja_mul(10, 26, 10));
        ja_e(a, ja_add_r(2, 21, 10));          /* act_m = buf + m*0xA000 */
        ja_e(a, ja_add_i_lsl12(3, 2, 8));      /* xsc_m = act_m + 0x8000 */
        ja_e(a, ja_mov(4, 22));                /* end_row = rows */
        ja_e(a, ja_mov(5, 23));                /* ti */
        ja_e(a, ja_mov(7, 24));                /* hwcap */
        ja_e(a, ja_movz(8, 0, 0));             /* first_row = 0 */
        ja_load_u64(a, 10, 0x3E0000ULL);
        ja_e(a, 0x8A0A036AU);                  /* and x10, x27, x10 (JTQ v9) */
        ja_cbnz(a, 10, "j2kg_v9");
        ja_e(a, ja_lsr_i(10, 27, 11));
        ja_e(a, ja_and_1(10, 10));
        ja_cbnz(a, 10, "j2kg_8k");
        ja_e(a, ja_lsr_i(10, 27, 10));
        ja_e(a, ja_and_1(10, 10));
        ja_cbnz(a, 10, "j2kg_4k");
        ja_bl(a, "jc_jtq2k_4tile");
        ja_b(a, "j2kg_nxt");
        ja_label(a, "j2kg_v9");
        ja_bl(a, "jc_jtq9_4tile");
        ja_b(a, "j2kg_nxt");
        ja_label(a, "j2kg_4k");
        ja_bl(a, "jc_jtq4k_4tile");
        ja_b(a, "j2kg_nxt");
        ja_label(a, "j2kg_8k");
        ja_bl(a, "jc_jtq8k_4tile");
        ja_label(a, "j2kg_nxt");
        ja_e(a, ja_add_i(26, 26, 1));
        ja_b(a, "j2kg_m");
        ja_label(a, "j2kg_done");
        ja_e(a, ja_ldp_x(27, 30, 31, 64));
        ja_e(a, ja_ldp_x(25, 26, 31, 48));
        ja_e(a, ja_ldp_x(23, 24, 31, 32));
        ja_e(a, ja_ldp_x(21, 22, 31, 16));
        ja_e(a, ja_ldp_x(19, 20, 31, 0));
        ja_e(a, ja_add_i(31, 31, 80));
        ja_e(a, JA_RET);

        /* ---- JTQ v9 FWHT-256 (in-place, scaled by 1/16) ----
         * x0 = float v[256]; caller-saved only, zero-libc, ARMv8.0 safe. */
        ja_label(a, "jc_jtq9_fwht256");
        ja_e(a, ja_movz(9, 1, 0));             /* len = 1 */
        ja_label(a, "j9fw_len");
        ja_e(a, ja_cmp_i(9, 256)); ja_bcond(a, JA_GE, "j9fw_sc");
        ja_e(a, ja_lsl_i(10, 9, 1));           /* step = len << 1 */
        ja_e(a, ja_movz(11, 0, 0));            /* i = 0 */
        ja_label(a, "j9fw_i");
        ja_e(a, ja_cmp_i(11, 256)); ja_bcond(a, JA_GE, "j9fw_lnxt");
        ja_e(a, ja_movz(12, 0, 0));            /* j = 0 */
        ja_label(a, "j9fw_j");
        ja_e(a, ja_cmp_r(12, 9)); ja_bcond(a, JA_GE, "j9fw_inxt");
        ja_e(a, ja_add_r(13, 11, 12));
        ja_e(a, ja_lsl_i(13, 13, 2));          /* (i+j)*4 */
        ja_e(a, ja_add_r(14, 11, 12));
        ja_e(a, ja_add_r(14, 14, 9));
        ja_e(a, ja_lsl_i(14, 14, 2));          /* (i+j+len)*4 */
        ja_e(a, ja_ldr_s_r(0, 0, 13));         /* a */
        ja_e(a, ja_ldr_s_r(1, 0, 14));         /* b */
        ja_e(a, ja_fadd_s(2, 0, 1));
        ja_e(a, ja_fsub_s(3, 0, 1));
        ja_e(a, ja_str_s_r(2, 0, 13));
        ja_e(a, ja_str_s_r(3, 0, 14));
        ja_e(a, ja_add_i(12, 12, 1));
        ja_b(a, "j9fw_j");
        ja_label(a, "j9fw_inxt");
        ja_e(a, ja_add_r(11, 11, 10));
        ja_b(a, "j9fw_i");
        ja_label(a, "j9fw_lnxt");
        ja_e(a, ja_mov(9, 10));
        ja_b(a, "j9fw_len");
        ja_label(a, "j9fw_sc");
        ja_load_u64(a, 10, 0x3D800000ULL);     /* 1.0f / 16.0f */
        ja_e(a, ja_fmov_sw(1, 10));
        ja_e(a, ja_movz(11, 0, 0));
        ja_label(a, "j9fw_slp");
        ja_e(a, ja_cmp_i(11, 256)); ja_bcond(a, JA_GE, "j9fw_ret");
        ja_e(a, ja_lsl_i(13, 11, 2));
        ja_e(a, ja_ldr_s_r(0, 0, 13));
        ja_e(a, ja_fmul_s(0, 0, 1));
        ja_e(a, ja_str_s_r(0, 0, 13));
        ja_e(a, ja_add_i(11, 11, 1));
        ja_b(a, "j9fw_slp");
        ja_label(a, "j9fw_ret");
        ja_e(a, JA_RET);

        /* ---- JTQ v9 activation transform + quantizer (CrossRHT + g64/g32 x4 pack) ----
         * x0=orig_x, x1=w_ptr, x2=act_x4, x3=act_xd (act_bs = x3+0x1000),
         * x4=cols, x5=cols_pad, x6=scratch (xr at +0, tmp at +0x20000) */
        ja_label(a, "jc_jtq9_prep_x");
        ja_e(a, ja_sub_i(31, 31, 192));
        ja_e(a, ja_stp_x(19, 20, 31, 0));
        ja_e(a, ja_stp_x(21, 22, 31, 16));
        ja_e(a, ja_stp_x(23, 24, 31, 32));
        ja_e(a, ja_stp_x(25, 26, 31, 48));
        ja_e(a, ja_stp_x(27, 30, 31, 64));
        ja_e(a, ja_mov(19, 0));                /* orig_x */
        ja_e(a, ja_ldr_w_o(20, 1, 0x10));      /* flags */
        ja_e(a, ja_mov(21, 2));                /* act_x4 */
        ja_e(a, ja_mov(22, 3));                /* act_xd */
        ja_e(a, ja_add_i_lsl12(23, 3, 1));     /* act_bs = act_xd + 0x1000 */
        ja_e(a, ja_mov(24, 4));                /* cols */
        ja_e(a, ja_mov(25, 5));                /* cols_pad */
        ja_e(a, ja_mov(26, 6));                /* xr = scratch */
        ja_load_u64(a, 9, 0x20000ULL);
        ja_e(a, ja_add_r(27, 6, 9));           /* tmp = scratch + 0x20000 */
        /* copy orig_x[0..cols-1] -> xr, zero-fill [cols..cols_pad-1] */
        ja_e(a, ja_movz(9, 0, 0));
        ja_label(a, "j9p_cp");
        ja_e(a, ja_cmp_r(9, 24)); ja_bcond(a, JA_GE, "j9p_zf");
        ja_e(a, ja_lsl_i(10, 9, 2));
        ja_e(a, ja_ldr_s_r(0, 19, 10));
        ja_e(a, ja_str_s_r(0, 26, 10));
        ja_e(a, ja_add_i(9, 9, 1));
        ja_b(a, "j9p_cp");
        ja_label(a, "j9p_zf");
        ja_e(a, ja_fmov_sw(0, 31));
        ja_label(a, "j9p_zlp");
        ja_e(a, ja_cmp_r(9, 25)); ja_bcond(a, JA_GE, "j9p_rht_chk");
        ja_e(a, ja_lsl_i(10, 9, 2));
        ja_e(a, ja_str_s_r(0, 26, 10));
        ja_e(a, ja_add_i(9, 9, 1));
        ja_b(a, "j9p_zlp");
        ja_label(a, "j9p_rht_chk");
        ja_e(a, ja_lsr_i(9, 20, 16));
        ja_e(a, ja_and_1(9, 9));
        ja_cbz(a, 9, "j9p_quant");
        /* pass 0 random signs */
        ja_load_u64(a, 14, 0x9E3779B9ULL);
        ja_load_u64(a, 15, 2654435761ULL);
        ja_e(a, ja_movz(9, 0, 0));
        ja_label(a, "j9p_s0");
        ja_e(a, ja_cmp_r(9, 25)); ja_bcond(a, JA_GE, "j9p_fw0");
        ja_e(a, ja_add_r(11, 9, 14));
        ja_e(a, ja_mul(11, 11, 15));
        ja_e(a, ja_lsl_i(11, 11, 32)); ja_e(a, ja_lsr_i(11, 11, 32));
        ja_e(a, ja_lsr_i(12, 11, 16));
        ja_e(a, ja_eor_r(11, 11, 12));
        ja_e(a, ja_and_1(11, 11));
        ja_cbz(a, 11, "j9p_s0n");
        ja_e(a, ja_lsl_i(10, 9, 2));
        ja_e(a, ja_ldr_s_r(0, 26, 10));
        ja_e(a, ja_fneg_s(0, 0));
        ja_e(a, ja_str_s_r(0, 26, 10));
        ja_label(a, "j9p_s0n");
        ja_e(a, ja_add_i(9, 9, 1));
        ja_b(a, "j9p_s0");
        /* pass 0 FWHT-256 blocks */
        ja_label(a, "j9p_fw0");
        ja_e(a, ja_movz(19, 0, 0));
        ja_label(a, "j9p_fw0l");
        ja_e(a, ja_cmp_r(19, 25)); ja_bcond(a, JA_GE, "j9p_step");
        ja_e(a, ja_lsl_i(10, 19, 2));
        ja_e(a, ja_add_r(0, 26, 10));
        ja_bl(a, "jc_jtq9_fwht256");
        ja_e(a, ja_add_i(19, 19, 256));
        ja_b(a, "j9p_fw0l");
        /* coprime permutation step */
        ja_label(a, "j9p_step");
        ja_e(a, ja_movz(19, 1, 0));            /* step = 1 */
        ja_e(a, ja_cmp_i(25, 256)); ja_bcond(a, JA_LE, "j9p_perm");
        ja_e(a, ja_movz(19, 257, 0));
        ja_label(a, "j9p_sgcd");
        ja_e(a, ja_mov(9, 19));
        ja_e(a, ja_mov(10, 25));
        ja_label(a, "j9p_glp");
        ja_cbz(a, 10, "j9p_gdone");
        ja_e(a, ja_udiv(11, 9, 10));
        ja_e(a, ja_msub(12, 11, 10, 9));
        ja_e(a, ja_mov(9, 10));
        ja_e(a, ja_mov(10, 12));
        ja_b(a, "j9p_glp");
        ja_label(a, "j9p_gdone");
        ja_e(a, ja_cmp_i(9, 1)); ja_bcond(a, JA_EQ, "j9p_perm");
        ja_e(a, ja_add_i(19, 19, 2));
        ja_b(a, "j9p_sgcd");
        /* scatter tmp[dst] = xr[i] * sign(1, dst) without udiv */
        ja_label(a, "j9p_perm");
        ja_load_u64(a, 14, 0x3C6EF372ULL);     /* 0x9e3779b9u * 2u */
        ja_load_u64(a, 15, 2654435761ULL);
        ja_e(a, ja_movz(9, 0, 0));
        ja_e(a, ja_movz(13, 0, 0));            /* dst = 0 */
        ja_label(a, "j9p_plp");
        ja_e(a, ja_cmp_r(9, 25)); ja_bcond(a, JA_GE, "j9p_cpb");
        ja_e(a, ja_lsl_i(10, 9, 2));
        ja_e(a, ja_ldr_s_r(0, 26, 10));
        ja_e(a, ja_add_r(11, 13, 14));
        ja_e(a, ja_mul(11, 11, 15));
        ja_e(a, ja_lsl_i(11, 11, 32)); ja_e(a, ja_lsr_i(11, 11, 32));
        ja_e(a, ja_lsr_i(12, 11, 16));
        ja_e(a, ja_eor_r(11, 11, 12));
        ja_e(a, ja_and_1(11, 11));
        ja_cbz(a, 11, "j9p_pst");
        ja_e(a, ja_fneg_s(0, 0));
        ja_label(a, "j9p_pst");
        ja_e(a, ja_lsl_i(10, 13, 2));
        ja_e(a, ja_str_s_r(0, 27, 10));
        ja_e(a, ja_add_r(13, 13, 19));
        ja_e(a, ja_cmp_r(13, 25)); ja_bcond(a, JA_LT, "j9p_pnxt");
        ja_e(a, ja_sub_r(13, 13, 25));
        ja_label(a, "j9p_pnxt");
        ja_e(a, ja_add_i(9, 9, 1));
        ja_b(a, "j9p_plp");
        /* copy tmp -> xr */
        ja_label(a, "j9p_cpb");
        ja_e(a, ja_movz(9, 0, 0));
        ja_label(a, "j9p_cpbl");
        ja_e(a, ja_cmp_r(9, 25)); ja_bcond(a, JA_GE, "j9p_fw1");
        ja_e(a, ja_lsl_i(10, 9, 2));
        ja_e(a, ja_ldr_s_r(0, 27, 10));
        ja_e(a, ja_str_s_r(0, 26, 10));
        ja_e(a, ja_add_i(9, 9, 1));
        ja_b(a, "j9p_cpbl");
        /* pass 1 FWHT-256 blocks */
        ja_label(a, "j9p_fw1");
        ja_e(a, ja_movz(19, 0, 0));
        ja_label(a, "j9p_fw1l");
        ja_e(a, ja_cmp_r(19, 25)); ja_bcond(a, JA_GE, "j9p_quant");
        ja_e(a, ja_lsl_i(10, 19, 2));
        ja_e(a, ja_add_r(0, 26, 10));
        ja_bl(a, "jc_jtq9_fwht256");
        ja_e(a, ja_add_i(19, 19, 256));
        ja_b(a, "j9p_fw1l");
        /* quantize xr -> x4 (x21), xd (x22), bs (x23); gsize=64 for 2D16/2D32 else 32 */
        ja_label(a, "j9p_quant");
        ja_load_u64(a, 9, 0x60000ULL);
        ja_e(a, 0x8A090289U);                  /* and x9, x20, x9 */
        ja_e(a, ja_movz(19, 32, 0));
        ja_cbz(a, 9, "j9p_gset");
        ja_e(a, ja_movz(19, 64, 0));
        ja_label(a, "j9p_gset");
        ja_e(a, ja_udiv(20, 25, 19));          /* ng = cols_pad / gsize */
        ja_e(a, ja_lsr_i(24, 19, 4));          /* nsub = gsize / 16 (4 or 2) */
        ja_e(a, ja_add_i(27, 31, 96));         /* xf[64] on stack [sp+96..159] */
        ja_load_u64(a, 14, 0x3C010204ULL);     /* 1.0f / 127.0f */
        ja_e(a, ja_fmov_sw(5, 14));
        ja_load_u64(a, 14, 0x42FE0000ULL);     /* 127.0f */
        ja_e(a, ja_fmov_sw(6, 14));
        ja_load_i64(a, 15, -127LL);
        ja_e(a, ja_movz(9, 0, 0));             /* g = 0 */
        ja_label(a, "j9p_gl");
        ja_e(a, ja_cmp_r(9, 20)); ja_bcond(a, JA_GE, "j9p_done");
        ja_e(a, ja_mul(10, 9, 19));
        ja_e(a, ja_lsl_i(10, 10, 2));
        ja_e(a, ja_add_r(10, 26, 10));         /* xp = xr + g*gsize */
        ja_e(a, ja_fmov_sw(0, 31));            /* am = 0.0f */
        ja_e(a, ja_movz(11, 0, 0));
        ja_label(a, "j9p_am");
        ja_e(a, ja_cmp_r(11, 19)); ja_bcond(a, JA_GE, "j9p_qd");
        ja_e(a, ja_lsl_i(12, 11, 2));
        ja_e(a, ja_ldr_s_r(1, 10, 12));
        ja_e(a, ja_fabs_s(1, 1));
        ja_e(a, ja_fmax_s(0, 0, 1));
        ja_e(a, ja_add_i(11, 11, 1));
        ja_b(a, "j9p_am");
        ja_label(a, "j9p_qd");
        ja_e(a, ja_fmul_s(2, 0, 5));           /* d = am * (1/127) */
        ja_e(a, ja_fmov_sw(3, 31));            /* inv = 0.0f */
        ja_e(a, ja_fcmp0_s(0));
        ja_bcond(a, JA_LE, "j9p_qgo");
        ja_e(a, ja_fdiv_s(3, 6, 0));           /* inv = 127.0f / am */
        ja_label(a, "j9p_qgo");
        ja_e(a, ja_lsl_i(12, 9, 2));
        ja_e(a, ja_str_s_r(2, 22, 12));        /* xd[g] = d */
        ja_e(a, ja_movz(13, 0, 0));            /* bsum = 0 */
        ja_e(a, ja_movz(11, 0, 0));
        ja_label(a, "j9p_ql");
        ja_e(a, ja_cmp_r(11, 19)); ja_bcond(a, JA_GE, "j9p_qst");
        ja_e(a, ja_lsl_i(12, 11, 2));
        ja_e(a, ja_ldr_s_r(1, 10, 12));
        ja_e(a, ja_fmul_s(1, 1, 3));
        ja_e(a, ja_fcvtns_ws(14, 1));
        ja_e(a, ja_sxtw(14, 14));
        ja_e(a, ja_cmp_r(14, 15)); ja_bcond(a, JA_GE, "j9p_qc1");
        ja_e(a, ja_mov(14, 15));
        ja_label(a, "j9p_qc1");
        ja_e(a, ja_cmp_i(14, 127)); ja_bcond(a, JA_LE, "j9p_qc2");
        ja_e(a, ja_movz(14, 127, 0));
        ja_label(a, "j9p_qc2");
        ja_e(a, ja_strb_r(14, 27, 11));
        ja_e(a, ja_add_r(13, 13, 14));
        ja_e(a, ja_add_i(11, 11, 1));
        ja_b(a, "j9p_ql");
        ja_label(a, "j9p_qst");
        ja_e(a, ja_lsl_i(12, 9, 2));
        ja_e(a, ja_str_w_r(13, 23, 12));       /* bs[g] = bsum */
        /* pack nsub x 16-byte chunks into x4 */
        ja_e(a, ja_movz(11, 0, 0));            /* s = 0 */
        ja_label(a, "j9p_pk");
        ja_e(a, ja_cmp_r(11, 24)); ja_bcond(a, JA_GE, "j9p_gnxt");
        ja_e(a, ja_mul(12, 9, 24));
        ja_e(a, ja_add_r(12, 12, 11));         /* c16 = g*nsub + s */
        ja_e(a, ja_lsl_i(12, 12, 4));          /* c16 * 16 bytes */
        ja_e(a, ja_add_r(12, 21, 12));         /* dst_x4 */
        ja_e(a, ja_lsl_i(13, 11, 4));
        ja_e(a, ja_add_r(13, 27, 13));         /* p = xf + s*16 */
        ja_e(a, ja_movz(14, 0, 0));            /* k = 0..3 */
        ja_label(a, "j9p_pkl");
        ja_e(a, ja_cmp_i(14, 4)); ja_bcond(a, JA_GE, "j9p_pkn");
        ja_e(a, ja_ldrb_r(16, 13, 14));
        ja_e(a, ja_add_i(17, 14, 4));  ja_e(a, ja_ldrb_r(17, 13, 17)); ja_e(a, ja_lsl_i(17, 17, 8));  ja_e(a, ja_orr_r(16, 16, 17));
        ja_e(a, ja_add_i(17, 14, 8));  ja_e(a, ja_ldrb_r(17, 13, 17)); ja_e(a, ja_lsl_i(17, 17, 16)); ja_e(a, ja_orr_r(16, 16, 17));
        ja_e(a, ja_add_i(17, 14, 12)); ja_e(a, ja_ldrb_r(17, 13, 17)); ja_e(a, ja_lsl_i(17, 17, 24)); ja_e(a, ja_orr_r(16, 16, 17));
        ja_e(a, ja_lsl_i(17, 14, 2));
        ja_e(a, ja_str_w_r(16, 12, 17));
        ja_e(a, ja_add_i(14, 14, 1));
        ja_b(a, "j9p_pkl");
        ja_label(a, "j9p_pkn");
        ja_e(a, ja_add_i(11, 11, 1));
        ja_b(a, "j9p_pk");
        ja_label(a, "j9p_gnxt");
        ja_e(a, ja_add_i(9, 9, 1));
        ja_b(a, "j9p_gl");
        ja_label(a, "j9p_done");
        ja_e(a, ja_ldp_x(27, 30, 31, 64));
        ja_e(a, ja_ldp_x(25, 26, 31, 48));
        ja_e(a, ja_ldp_x(23, 24, 31, 32));
        ja_e(a, ja_ldp_x(21, 22, 31, 16));
        ja_e(a, ja_ldp_x(19, 20, 31, 0));
        ja_e(a, ja_add_i(31, 31, 192));
        ja_e(a, JA_RET);

        /* ---- JTQ v9 4-row tile kernel (2D16/2D32/4B64/5B32/6BF, exact portable match) ----
         * x0=out, x1=w_ptr, x2=act_x4, x3=act_xd (act_bs=x3+0x1000),
         * x4=end_row, x5=ti, x6=orig_x, x7=hwcap, x8=first_row */
        ja_label(a, "jc_jtq9_4tile");
        ja_e(a, ja_sub_i(31, 31, 208));
        ja_e(a, ja_stp_x(19, 20, 31, 0));
        ja_e(a, ja_stp_x(21, 22, 31, 16));
        ja_e(a, ja_stp_x(23, 24, 31, 32));
        ja_e(a, ja_stp_x(25, 26, 31, 48));
        ja_e(a, ja_stp_x(27, 28, 31, 64));
        ja_e(a, ja_stp_x(29, 30, 31, 80));
        ja_e(a, ja_lsl_i(9, 5, 2));            /* r0 = ti * 4 */
        ja_e(a, ja_add_i(10, 9, 4));           /* r1 = r0 + 4 */
        ja_e(a, ja_cmp_r(9, 8)); ja_bcond(a, JA_GE, "j9t_rs");
        ja_e(a, ja_mov(9, 8));
        ja_label(a, "j9t_rs");
        ja_e(a, ja_cmp_r(10, 4)); ja_bcond(a, JA_LE, "j9t_re");
        ja_e(a, ja_mov(10, 4));
        ja_label(a, "j9t_re");
        ja_e(a, ja_cmp_r(9, 10)); ja_bcond(a, JA_GE, "j9t_done");
        ja_e(a, ja_str_o(0, 31, 96));          /* out */
        ja_e(a, ja_str_o(8, 31, 104));         /* first_row */
        ja_e(a, ja_str_o(10, 31, 112));        /* r_end */
        ja_e(a, ja_mov(19, 9));                /* x19 = r */
        ja_e(a, ja_add_i(20, 1, 0x28));        /* x20 = blob */
        ja_e(a, ja_mov(21, 2));                /* x21 = act_x4 */
        ja_e(a, ja_mov(22, 3));                /* x22 = act_xd */
        ja_e(a, ja_add_i_lsl12(23, 3, 1));     /* x23 = act_bs */
        ja_e(a, ja_ldr_w_o(24, 1, 0x10));      /* x24 = flags */
        ja_e(a, ja_ldr_w_o(25, 1, 0x0C));
        ja_e(a, ja_lsr_i(25, 25, 8));          /* x25 = nb = cols_pad / 256 */
        /* Determine blk_sz, inv, and EV/OD tables */
        ja_e(a, ja_lsr_i(11, 24, 17)); ja_e(a, ja_and_1(11, 11)); ja_cbnz(a, 11, "j9t_s16");
        ja_e(a, ja_lsr_i(11, 24, 18)); ja_e(a, ja_and_1(11, 11)); ja_cbnz(a, 11, "j9t_s32");
        ja_e(a, ja_lsr_i(11, 24, 19)); ja_e(a, ja_and_1(11, 11)); ja_cbnz(a, 11, "j9t_s4b");
        ja_e(a, ja_lsr_i(11, 24, 20)); ja_e(a, ja_and_1(11, 11)); ja_cbnz(a, 11, "j9t_s5b");
        ja_e(a, ja_lsr_i(11, 24, 21)); ja_e(a, ja_and_1(11, 11)); ja_cbnz(a, 11, "j9t_s6b");
        ja_b(a, "j9t_done");
        ja_label(a, "j9t_s16");
        ja_load_u64(a, 26, 1056ULL);
        ja_load_u64(a, 11, 0x3C80D2A8ULL); ja_e(a, ja_str_o(11, 31, 120));
        ja_load_u64(a, 11, 0xFEA066465D95BB80ULL); ja_e(a, ja_str_o(11, 31, 128));
        ja_load_u64(a, 11, 0xE6A755180B307FCEULL); ja_e(a, ja_str_o(11, 31, 136));
        ja_load_u64(a, 11, 0x92504A7BAFB3877EULL); ja_e(a, ja_str_o(11, 31, 144));
        ja_load_u64(a, 11, 0x430D0B4596DCF6D7ULL); ja_e(a, ja_str_o(11, 31, 152));
        ja_e(a, ja_movz(12, 0, 0)); ja_e(a, ja_str_o(12, 31, 160)); /* kind=0 (2D16) */
        ja_b(a, "j9t_rlp");
        ja_label(a, "j9t_s32");
        ja_load_u64(a, 26, 1312ULL);
        ja_load_u64(a, 11, 0x3C95E5B9ULL); ja_e(a, ja_str_o(11, 31, 120));
        ja_load_u64(a, 11, 0xDA4A6383A1BF9880ULL); ja_e(a, ja_str_o(11, 31, 128));
        ja_load_u64(a, 11, 0x00392F5C72A7D0FAULL); ja_e(a, ja_str_o(11, 31, 136));
        ja_load_u64(a, 11, 0x7B8AA4C3AF9B8497ULL); ja_e(a, ja_str_o(11, 31, 144));
        ja_load_u64(a, 11, 0xA8AFE4CBFCE8CCA4ULL); ja_e(a, ja_str_o(11, 31, 152));
        ja_e(a, ja_movz(12, 1, 0)); ja_e(a, ja_str_o(12, 31, 160)); /* kind=1 (2D32) */
        ja_b(a, "j9t_rlp");
        ja_label(a, "j9t_s4b");
        ja_load_u64(a, 26, 2176ULL);
        ja_load_u64(a, 11, 0x3F000000ULL); ja_e(a, ja_str_o(11, 31, 120));
        ja_e(a, ja_movz(12, 2, 0)); ja_e(a, ja_str_o(12, 31, 160)); /* kind=2 (4B64) */
        ja_b(a, "j9t_rlp");
        ja_label(a, "j9t_s5b");
        ja_load_u64(a, 26, 2592ULL);
        ja_load_u64(a, 11, 0x3F000000ULL); ja_e(a, ja_str_o(11, 31, 120));
        ja_e(a, ja_movz(12, 3, 0)); ja_e(a, ja_str_o(12, 31, 160)); /* kind=3 (5B32) */
        ja_b(a, "j9t_rlp");
        ja_label(a, "j9t_s6b");
        ja_load_u64(a, 26, 3104ULL);
        ja_load_u64(a, 11, 0x3F000000ULL); ja_e(a, ja_str_o(11, 31, 120));
        ja_e(a, ja_movz(12, 4, 0)); ja_e(a, ja_str_o(12, 31, 160)); /* kind=4 (6BF) */

        /* Row loop: x19 = r */
        ja_label(a, "j9t_rlp");
        ja_e(a, ja_ldr_o(10, 31, 112));
        ja_e(a, ja_cmp_r(19, 10)); ja_bcond(a, JA_GE, "j9t_done");
        ja_e(a, ja_lsr_i(11, 19, 4));          /* rg = r >> 4 */
        ja_e(a, ja_and_15(27, 19));            /* lr = r & 15 */
        ja_e(a, ja_mul(11, 11, 25));
        ja_e(a, ja_mul(11, 11, 26));
        ja_e(a, ja_add_r(28, 20, 11));         /* P = blob + rg * nb * blk_sz */
        ja_e(a, ja_fmov_sw(16, 31));           /* s16 = acc = 0.0f */
        ja_e(a, ja_ldr_o(12, 31, 120));        /* inv_bits */
        ja_e(a, ja_fmov_sw(17, 12));           /* s17 = inv */
        ja_e(a, ja_movz(29, 0, 0));            /* x29 = b = 0 */
        ja_label(a, "j9t_blp");
        ja_e(a, ja_cmp_r(29, 25)); ja_bcond(a, JA_GE, "j9t_rst");
        ja_e(a, ja_mul(11, 29, 26));
        ja_e(a, ja_add_r(24, 28, 11));         /* x24 = p = P + b * blk_sz */
        ja_e(a, ja_ldr_o(12, 31, 160));        /* kind */
        ja_e(a, ja_cmp_i(12, 2)); ja_bcond(a, JA_GE, "j9t_g32");

        /* ---- 2D16 / 2D32 (g64) ---- */
        ja_e(a, ja_movz(13, 0x400, 0));
        ja_cbz(a, 12, "j9t_2do");
        ja_e(a, ja_movz(13, 0x500, 0));
        ja_label(a, "j9t_2do");
        ja_e(a, ja_add_r(13, 24, 13));
        ja_e(a, ja_lsl_i(14, 27, 1));
        ja_e(a, ja_add_r(13, 13, 14));
        ja_e(a, ja_ldr_h_o(18, 13, 0));
        ja_e(a, ja_fcvts_h(18, 18));
        ja_e(a, ja_fmul_s(18, 18, 17));        /* s18 = dw */
        ja_e(a, ja_fmov_sw(19, 31));           /* s19 = sum = 0.0f */
        ja_e(a, ja_str_o(29, 31, 168));        /* save b */
        ja_e(a, ja_movz(6, 0, 0));             /* q4 = 0..3 */
        ja_label(a, "j9t_q4");
        ja_e(a, ja_cmp_i(6, 4)); ja_bcond(a, JA_GE, "j9t_2da");
        ja_e(a, ja_movz(7, 0, 0));             /* dt = 0 */
        ja_e(a, ja_movz(8, 0, 0));             /* s = 0..3 */
        ja_label(a, "j9t_2ds");
        ja_e(a, ja_cmp_i(8, 4)); ja_bcond(a, JA_GE, "j9t_q4d");
        ja_e(a, ja_lsl_i(9, 6, 2)); ja_e(a, ja_add_r(9, 9, 8)); /* sg = q4*4+s */
        ja_e(a, ja_ldr_o(10, 31, 168));        /* b */
        ja_e(a, ja_lsl_i(10, 10, 4)); ja_e(a, ja_add_r(10, 10, 9)); /* c16 */
        ja_e(a, ja_lsl_i(10, 10, 4)); ja_e(a, ja_add_r(10, 21, 10)); /* x0 ptr */
        ja_e(a, ja_movz(11, 0, 0));            /* t = 0..3 */
        ja_label(a, "j9t_2dt");
        ja_e(a, ja_cmp_i(11, 4)); ja_bcond(a, JA_GE, "j9t_2dsn");
        ja_e(a, ja_lsl_i(12, 27, 2)); ja_e(a, ja_add_r(12, 12, 11)); /* bit = lr*4+t */
        ja_e(a, ja_lsl_i(13, 9, 6)); ja_e(a, ja_add_r(13, 13, 12));
        ja_e(a, ja_ldrb_r(13, 24, 13));        /* byte */
        ja_e(a, ja_and_15(14, 13));            /* p0 */
        ja_e(a, ja_lsr_i(15, 13, 4));          /* p1 */
        ja_e(a, ja_add_i(16, 31, 128));        /* EV_U8 */
        ja_e(a, ja_ldrb_r(0, 16, 14));         /* u0 */
        ja_e(a, ja_ldrb_r(2, 16, 15));         /* u2 */
        ja_e(a, ja_add_i(16, 31, 144));        /* OD_U8 */
        ja_e(a, ja_ldrb_r(1, 16, 14));         /* u1 */
        ja_e(a, ja_ldrb_r(3, 16, 15));         /* u3 */
        ja_e(a, ja_ldr_o(17, 31, 160));        /* kind */
        ja_cbz(a, 17, "j9t_2dm");
        /* 2D32 sign flip */
        ja_e(a, ja_lsl_i(14, 9, 3));
        ja_e(a, ja_add_r(15, 24, 14));
        ja_e(a, ja_add_i(16, 15, 0x400)); ja_e(a, ja_ldr_o(16, 16, 0)); /* hi_ev */
        ja_e(a, ja_lsrv(16, 16, 12)); ja_e(a, ja_and_1(16, 16));
        ja_cbz(a, 16, "j9t_2dh1");
        ja_e(a, ja_movz(17, 254, 0));
        ja_e(a, ja_sub_r(0, 17, 0));
        ja_e(a, ja_sub_r(1, 17, 1));
        ja_label(a, "j9t_2dh1");
        ja_e(a, ja_add_i(16, 15, 0x480)); ja_e(a, ja_ldr_o(16, 16, 0)); /* hi_od */
        ja_e(a, ja_lsrv(16, 16, 12)); ja_e(a, ja_and_1(16, 16));
        ja_cbz(a, 16, "j9t_2dm");
        ja_e(a, ja_movz(17, 254, 0));
        ja_e(a, ja_sub_r(2, 17, 2));
        ja_e(a, ja_sub_r(3, 17, 3));
        ja_label(a, "j9t_2dm");
        ja_e(a, ja_ldrsb_r(14, 10, 11)); ja_e(a, ja_mul(14, 0, 14)); ja_e(a, ja_add_r(7, 7, 14));
        ja_e(a, ja_add_i(15, 11, 4));  ja_e(a, ja_ldrsb_r(14, 10, 15)); ja_e(a, ja_mul(14, 1, 14)); ja_e(a, ja_add_r(7, 7, 14));
        ja_e(a, ja_add_i(15, 11, 8));  ja_e(a, ja_ldrsb_r(14, 10, 15)); ja_e(a, ja_mul(14, 2, 14)); ja_e(a, ja_add_r(7, 7, 14));
        ja_e(a, ja_add_i(15, 11, 12)); ja_e(a, ja_ldrsb_r(14, 10, 15)); ja_e(a, ja_mul(14, 3, 14)); ja_e(a, ja_add_r(7, 7, 14));
        ja_e(a, ja_add_i(11, 11, 1));
        ja_b(a, "j9t_2dt");
        ja_label(a, "j9t_2dsn");
        ja_e(a, ja_add_i(8, 8, 1));
        ja_b(a, "j9t_2ds");
        ja_label(a, "j9t_q4d");
        ja_e(a, ja_ldr_o(10, 31, 168));        /* b */
        ja_e(a, ja_lsl_i(10, 10, 2)); ja_e(a, ja_add_r(10, 10, 6)); /* g64 = b*4+q4 */
        ja_e(a, ja_lsl_i(10, 10, 2));
        ja_e(a, ja_ldr_w_r(11, 23, 10)); ja_e(a, ja_sxtw(11, 11)); /* bs64 */
        ja_e(a, ja_movz(12, 127, 0));
        ja_e(a, ja_mul(11, 11, 12));
        ja_e(a, ja_sub_r(7, 7, 11));
        ja_e(a, ja_scvtf_sw(20, 7));
        ja_e(a, ja_ldr_s_r(21, 22, 10));       /* xd64 */
        ja_e(a, ja_fmul_s(20, 20, 21));
        ja_e(a, ja_fadd_s(19, 19, 20));
        ja_e(a, ja_add_i(6, 6, 1));
        ja_b(a, "j9t_q4");
        ja_label(a, "j9t_2da");
        ja_e(a, ja_ldr_o(29, 31, 168));        /* restore b */
        ja_e(a, ja_fmul_s(19, 19, 18));
        ja_e(a, ja_fadd_s(16, 16, 19));
        ja_b(a, "j9t_bnxt");

        /* ---- 4B64 / 5B32 / 6BF (g32) ---- */
        ja_label(a, "j9t_g32");
        ja_e(a, ja_str_o(29, 31, 168));        /* save b */
        ja_e(a, ja_cmp_i(12, 2)); ja_bcond(a, JA_NE, "j9t_56");
        /* 4B64: 4 groups x 2 sub x 2 half x 4 t */
        ja_e(a, ja_movz(6, 0, 0));             /* g = 0..3 */
        ja_label(a, "j9t_4g");
        ja_e(a, ja_cmp_i(6, 4)); ja_bcond(a, JA_GE, "j9t_g32d");
        ja_e(a, ja_lsl_i(13, 6, 4)); ja_e(a, ja_add_r(13, 13, 27));
        ja_e(a, ja_lsl_i(13, 13, 1)); ja_e(a, ja_add_i(13, 13, 0x800));
        ja_e(a, ja_add_r(13, 24, 13));
        ja_e(a, ja_ldr_h_o(18, 13, 0)); ja_e(a, ja_fcvts_h(18, 18));
        ja_e(a, ja_fmul_s(18, 18, 17));        /* dw = d[g][lr] * 0.5f */
        ja_e(a, ja_fmov_sw(19, 31));           /* gsum = 0.0f */
        ja_e(a, ja_movz(8, 0, 0));             /* s = 0..1 */
        ja_label(a, "j9t_4s");
        ja_e(a, ja_cmp_i(8, 2)); ja_bcond(a, JA_GE, "j9t_4gd");
        ja_e(a, ja_movz(7, 0, 0));             /* dt = 0 */
        ja_e(a, ja_movz(9, 0, 0));             /* h = 0..1 */
        ja_label(a, "j9t_4h");
        ja_e(a, ja_cmp_i(9, 2)); ja_bcond(a, JA_GE, "j9t_4sd");
        ja_e(a, ja_lsl_i(10, 6, 2)); ja_e(a, ja_lsl_i(11, 8, 1));
        ja_e(a, ja_add_r(10, 10, 11)); ja_e(a, ja_add_r(10, 10, 9)); /* ch = g*4+s*2+h */
        ja_e(a, ja_lsl_i(12, 10, 1));          /* sg0 = ch*2 */
        ja_e(a, ja_ldr_o(11, 31, 168));        /* b */
        ja_e(a, ja_lsl_i(11, 11, 4)); ja_e(a, ja_add_r(11, 11, 10)); /* c16 */
        ja_e(a, ja_lsl_i(11, 11, 4)); ja_e(a, ja_add_r(11, 21, 11)); /* x0 ptr */
        ja_e(a, ja_movz(14, 0, 0));            /* t = 0..3 */
        ja_label(a, "j9t_4t");
        ja_e(a, ja_cmp_i(14, 4)); ja_bcond(a, JA_GE, "j9t_4hn");
        ja_e(a, ja_lsl_i(15, 27, 2)); ja_e(a, ja_add_r(15, 15, 14)); /* r*4+t */
        ja_e(a, ja_lsl_i(16, 12, 6)); ja_e(a, ja_add_r(16, 16, 15));
        ja_e(a, ja_ldrb_r(0, 24, 16));         /* b0 */
        ja_e(a, ja_add_i(16, 16, 64));
        ja_e(a, ja_ldrb_r(1, 24, 16));         /* b1 */
        ja_e(a, ja_and_15(2, 0)); ja_e(a, ja_lsr_i(3, 0, 4));
        ja_e(a, ja_and_15(4, 1)); ja_e(a, ja_lsr_i(5, 1, 4));
        ja_e(a, ja_ldrsb_r(16, 11, 14)); ja_e(a, ja_mul(16, 2, 16)); ja_e(a, ja_add_r(7, 7, 16));
        ja_e(a, ja_add_i(17, 14, 4));  ja_e(a, ja_ldrsb_r(16, 11, 17)); ja_e(a, ja_mul(16, 3, 16)); ja_e(a, ja_add_r(7, 7, 16));
        ja_e(a, ja_add_i(17, 14, 8));  ja_e(a, ja_ldrsb_r(16, 11, 17)); ja_e(a, ja_mul(16, 4, 16)); ja_e(a, ja_add_r(7, 7, 16));
        ja_e(a, ja_add_i(17, 14, 12)); ja_e(a, ja_ldrsb_r(16, 11, 17)); ja_e(a, ja_mul(16, 5, 16)); ja_e(a, ja_add_r(7, 7, 16));
        ja_e(a, ja_add_i(14, 14, 1));
        ja_b(a, "j9t_4t");
        ja_label(a, "j9t_4hn");
        ja_e(a, ja_add_i(9, 9, 1));
        ja_b(a, "j9t_4h");
        ja_label(a, "j9t_4sd");
        ja_e(a, ja_ldr_o(10, 31, 168));        /* b */
        ja_e(a, ja_lsl_i(10, 10, 3));
        ja_e(a, ja_lsl_i(11, 6, 1)); ja_e(a, ja_add_r(10, 10, 11)); ja_e(a, ja_add_r(10, 10, 8));
        ja_e(a, ja_lsl_i(10, 10, 2));
        ja_e(a, ja_ldr_w_r(11, 23, 10)); ja_e(a, ja_sxtw(11, 11));
        ja_e(a, ja_lsl_i(7, 7, 1));
        ja_e(a, ja_movz(12, 15, 0)); ja_e(a, ja_mul(11, 11, 12));
        ja_e(a, ja_sub_r(7, 7, 11));
        ja_e(a, ja_scvtf_sw(20, 7));
        ja_e(a, ja_ldr_s_r(21, 22, 10));
        ja_e(a, ja_fmul_s(20, 20, 21));
        ja_e(a, ja_fadd_s(19, 19, 20));
        ja_e(a, ja_add_i(8, 8, 1));
        ja_b(a, "j9t_4s");
        ja_label(a, "j9t_4gd");
        ja_e(a, ja_fmul_s(19, 19, 18));
        ja_e(a, ja_fadd_s(16, 16, 19));
        ja_e(a, ja_add_i(6, 6, 1));
        ja_b(a, "j9t_4g");

        /* 5B32 (kind=3) / 6BF (kind=4) */
        ja_label(a, "j9t_56");
        ja_e(a, ja_movz(13, 0xA00, 0));
        ja_e(a, ja_cmp_i(12, 3)); ja_bcond(a, JA_EQ, "j9t_56d");
        ja_e(a, ja_movz(13, 0xC00, 0));
        ja_label(a, "j9t_56d");
        ja_e(a, ja_add_r(13, 24, 13));
        ja_e(a, ja_lsl_i(14, 27, 1)); ja_e(a, ja_add_r(13, 13, 14));
        ja_e(a, ja_ldr_h_o(18, 13, 0)); ja_e(a, ja_fcvts_h(18, 18));
        ja_e(a, ja_fmul_s(18, 18, 17));        /* dw = d[lr] * 0.5f */
        ja_e(a, ja_fmov_sw(19, 31));           /* sum = 0.0f */
        ja_e(a, ja_movz(6, 0, 0));             /* g32 = 0..7 */
        ja_label(a, "j9t_5g");
        ja_e(a, ja_cmp_i(6, 8)); ja_bcond(a, JA_GE, "j9t_56a");
        ja_e(a, ja_movz(7, 0, 0));             /* dt = 0 */
        ja_e(a, ja_movz(8, 0, 0));             /* s = 0..1 */
        ja_label(a, "j9t_5s");
        ja_e(a, ja_cmp_i(8, 2)); ja_bcond(a, JA_GE, "j9t_5gd");
        ja_e(a, ja_lsl_i(10, 6, 1)); ja_e(a, ja_add_r(10, 10, 8)); /* ch = g32*2+s */
        ja_e(a, ja_lsl_i(12, 10, 1));          /* sg0 = ch*2 */
        ja_e(a, ja_ldr_o(11, 31, 168));        /* b */
        ja_e(a, ja_lsl_i(11, 11, 4)); ja_e(a, ja_add_r(11, 11, 10)); /* c16 */
        ja_e(a, ja_lsl_i(11, 11, 4)); ja_e(a, ja_add_r(11, 21, 11)); /* x0 ptr */
        ja_e(a, ja_movz(14, 0, 0));            /* t = 0..3 */
        ja_label(a, "j9t_5t");
        ja_e(a, ja_cmp_i(14, 4)); ja_bcond(a, JA_GE, "j9t_5sn");
        ja_e(a, ja_lsl_i(15, 27, 2)); ja_e(a, ja_add_r(15, 15, 14)); /* bit */
        ja_e(a, ja_lsl_i(16, 12, 6)); ja_e(a, ja_add_r(16, 16, 15));
        ja_e(a, ja_ldrb_r(0, 24, 16));
        ja_e(a, ja_add_i(16, 16, 64));
        ja_e(a, ja_ldrb_r(1, 24, 16));
        ja_e(a, ja_and_15(2, 0)); ja_e(a, ja_lsr_i(3, 0, 4));
        ja_e(a, ja_and_15(4, 1)); ja_e(a, ja_lsr_i(5, 1, 4));
        /* bit 4 from hi_ev/hi_od (+0x800/+0x900) */
        ja_e(a, ja_lsl_i(16, 12, 3)); ja_e(a, ja_add_r(16, 24, 16));
        ja_e(a, ja_add_i(17, 16, 0x800));
        ja_e(a, ja_ldr_o(9, 17, 0)); ja_e(a, ja_lsrv(9, 9, 15)); ja_e(a, ja_and_1(9, 9)); ja_e(a, ja_lsl_i(9, 9, 4)); ja_e(a, ja_orr_r(2, 2, 9));
        ja_e(a, ja_ldr_o(9, 17, 8)); ja_e(a, ja_lsrv(9, 9, 15)); ja_e(a, ja_and_1(9, 9)); ja_e(a, ja_lsl_i(9, 9, 4)); ja_e(a, ja_orr_r(4, 4, 9));
        ja_e(a, ja_add_i(17, 16, 0x900));
        ja_e(a, ja_ldr_o(9, 17, 0)); ja_e(a, ja_lsrv(9, 9, 15)); ja_e(a, ja_and_1(9, 9)); ja_e(a, ja_lsl_i(9, 9, 4)); ja_e(a, ja_orr_r(3, 3, 9));
        ja_e(a, ja_ldr_o(9, 17, 8)); ja_e(a, ja_lsrv(9, 9, 15)); ja_e(a, ja_and_1(9, 9)); ja_e(a, ja_lsl_i(9, 9, 4)); ja_e(a, ja_orr_r(5, 5, 9));
        /* bit 5 if 6BF (+0xA00/+0xB00) */
        ja_e(a, ja_ldr_o(9, 31, 160));
        ja_e(a, ja_cmp_i(9, 4)); ja_bcond(a, JA_NE, "j9t_5m");
        ja_e(a, ja_add_i(17, 16, 0xA00));
        ja_e(a, ja_ldr_o(9, 17, 0)); ja_e(a, ja_lsrv(9, 9, 15)); ja_e(a, ja_and_1(9, 9)); ja_e(a, ja_lsl_i(9, 9, 5)); ja_e(a, ja_orr_r(2, 2, 9));
        ja_e(a, ja_ldr_o(9, 17, 8)); ja_e(a, ja_lsrv(9, 9, 15)); ja_e(a, ja_and_1(9, 9)); ja_e(a, ja_lsl_i(9, 9, 5)); ja_e(a, ja_orr_r(4, 4, 9));
        ja_e(a, ja_add_i(17, 16, 0xB00));
        ja_e(a, ja_ldr_o(9, 17, 0)); ja_e(a, ja_lsrv(9, 9, 15)); ja_e(a, ja_and_1(9, 9)); ja_e(a, ja_lsl_i(9, 9, 5)); ja_e(a, ja_orr_r(3, 3, 9));
        ja_e(a, ja_ldr_o(9, 17, 8)); ja_e(a, ja_lsrv(9, 9, 15)); ja_e(a, ja_and_1(9, 9)); ja_e(a, ja_lsl_i(9, 9, 5)); ja_e(a, ja_orr_r(5, 5, 9));
        ja_label(a, "j9t_5m");
        ja_e(a, ja_ldrsb_r(16, 11, 14)); ja_e(a, ja_mul(16, 2, 16)); ja_e(a, ja_add_r(7, 7, 16));
        ja_e(a, ja_add_i(17, 14, 4));  ja_e(a, ja_ldrsb_r(16, 11, 17)); ja_e(a, ja_mul(16, 3, 16)); ja_e(a, ja_add_r(7, 7, 16));
        ja_e(a, ja_add_i(17, 14, 8));  ja_e(a, ja_ldrsb_r(16, 11, 17)); ja_e(a, ja_mul(16, 4, 16)); ja_e(a, ja_add_r(7, 7, 16));
        ja_e(a, ja_add_i(17, 14, 12)); ja_e(a, ja_ldrsb_r(16, 11, 17)); ja_e(a, ja_mul(16, 5, 16)); ja_e(a, ja_add_r(7, 7, 16));
        ja_e(a, ja_add_i(14, 14, 1));
        ja_b(a, "j9t_5t");
        ja_label(a, "j9t_5sn");
        ja_e(a, ja_add_i(8, 8, 1));
        ja_b(a, "j9t_5s");
        ja_label(a, "j9t_5gd");
        ja_e(a, ja_ldr_o(10, 31, 168));
        ja_e(a, ja_lsl_i(10, 10, 3)); ja_e(a, ja_add_r(10, 10, 6));
        ja_e(a, ja_lsl_i(10, 10, 2));
        ja_e(a, ja_ldr_w_r(11, 23, 10)); ja_e(a, ja_sxtw(11, 11));
        ja_e(a, ja_lsl_i(7, 7, 1));
        ja_e(a, ja_ldr_o(9, 31, 160));
        ja_e(a, ja_movz(12, 31, 0));
        ja_e(a, ja_cmp_i(9, 4)); ja_bcond(a, JA_NE, "j9t_5bi");
        ja_e(a, ja_movz(12, 63, 0));
        ja_label(a, "j9t_5bi");
        ja_e(a, ja_mul(11, 11, 12));
        ja_e(a, ja_sub_r(7, 7, 11));
        ja_e(a, ja_scvtf_sw(20, 7));
        ja_e(a, ja_ldr_s_r(21, 22, 10));
        ja_e(a, ja_fmul_s(20, 20, 21));
        ja_e(a, ja_fadd_s(19, 19, 20));
        ja_e(a, ja_add_i(6, 6, 1));
        ja_b(a, "j9t_5g");
        ja_label(a, "j9t_56a");
        ja_e(a, ja_fmul_s(19, 19, 18));
        ja_e(a, ja_fadd_s(16, 16, 19));

        ja_label(a, "j9t_g32d");
        ja_e(a, ja_ldr_o(29, 31, 168));        /* restore b */
        ja_label(a, "j9t_bnxt");
        ja_e(a, ja_add_i(29, 29, 1));
        ja_b(a, "j9t_blp");
        ja_label(a, "j9t_rst");
        ja_e(a, ja_ldr_o(0, 31, 96));          /* out */
        ja_e(a, ja_ldr_o(8, 31, 104));         /* first_row */
        ja_e(a, ja_sub_r(11, 19, 8));
        ja_e(a, ja_lsl_i(11, 11, 2));
        ja_e(a, ja_str_s_r(16, 0, 11));        /* out[r - first_row] = acc */
        ja_e(a, ja_add_i(19, 19, 1));
        ja_b(a, "j9t_rlp");
        ja_label(a, "j9t_done");
        ja_e(a, ja_ldp_x(29, 30, 31, 80));
        ja_e(a, ja_ldp_x(27, 28, 31, 64));
        ja_e(a, ja_ldp_x(25, 26, 31, 48));
        ja_e(a, ja_ldp_x(23, 24, 31, 32));
        ja_e(a, ja_ldp_x(21, 22, 31, 16));
        ja_e(a, ja_ldp_x(19, 20, 31, 0));
        ja_e(a, ja_add_i(31, 31, 208));
        ja_e(a, JA_RET);

        /* ---- JTQ v10 NEON FWHT-256 (in-place, scaled by 1/16) ----
         * x0 = float v[256]; caller-saved only, ARMv8.0 safe. */
        ja_label(a, "jc_jtq10_fwht256");
        /* Pass 0 (len = 1) & Pass 1 (len = 2) scalar, then len = 4..128 in NEON 4s! */
        ja_e(a, ja_movz(9, 1, 0));             /* len = 1 */
        ja_label(a, "j10fw_s");
        ja_e(a, ja_cmp_i(9, 4)); ja_bcond(a, JA_GE, "j10fw_v");
        ja_e(a, ja_lsl_i(10, 9, 1));
        ja_e(a, ja_movz(11, 0, 0));
        ja_label(a, "j10fw_si");
        ja_e(a, ja_cmp_i(11, 256)); ja_bcond(a, JA_GE, "j10fw_sn");
        ja_e(a, ja_movz(12, 0, 0));
        ja_label(a, "j10fw_sj");
        ja_e(a, ja_cmp_r(12, 9)); ja_bcond(a, JA_GE, "j10fw_sin");
        ja_e(a, ja_add_r(13, 11, 12)); ja_e(a, ja_lsl_i(13, 13, 2));
        ja_e(a, ja_add_r(14, 11, 12)); ja_e(a, ja_add_r(14, 14, 9)); ja_e(a, ja_lsl_i(14, 14, 2));
        ja_e(a, ja_ldr_s_r(0, 0, 13)); ja_e(a, ja_ldr_s_r(1, 0, 14));
        ja_e(a, ja_fadd_s(2, 0, 1));   ja_e(a, ja_fsub_s(3, 0, 1));
        ja_e(a, ja_str_s_r(2, 0, 13)); ja_e(a, ja_str_s_r(3, 0, 14));
        ja_e(a, ja_add_i(12, 12, 1));
        ja_b(a, "j10fw_sj");
        ja_label(a, "j10fw_sin");
        ja_e(a, ja_add_r(11, 11, 10));
        ja_b(a, "j10fw_si");
        ja_label(a, "j10fw_sn");
        ja_e(a, ja_mov(9, 10));
        ja_b(a, "j10fw_s");

        ja_label(a, "j10fw_v");
        ja_e(a, ja_cmp_i(9, 256)); ja_bcond(a, JA_GE, "j10fw_sc");
        ja_e(a, ja_lsl_i(10, 9, 1));           /* step = len << 1 */
        ja_e(a, ja_movz(11, 0, 0));            /* i = 0 */
        ja_label(a, "j10fw_vi");
        ja_e(a, ja_cmp_i(11, 256)); ja_bcond(a, JA_GE, "j10fw_vn");
        ja_e(a, ja_movz(12, 0, 0));            /* j = 0 */
        ja_label(a, "j10fw_vj");
        ja_e(a, ja_cmp_r(12, 9)); ja_bcond(a, JA_GE, "j10fw_vin");
        ja_e(a, ja_add_r(13, 11, 12)); ja_e(a, ja_lsl_i(13, 13, 2));
        ja_e(a, ja_add_r(14, 11, 12)); ja_e(a, ja_add_r(14, 14, 9)); ja_e(a, ja_lsl_i(14, 14, 2));
        ja_e(a, ja_ldr_q_r(0, 0, 13)); ja_e(a, ja_ldr_q_r(1, 0, 14));
        ja_e(a, ja_fadd_4s(2, 0, 1)); ja_e(a, ja_fsub_4s(3, 0, 1));
        ja_e(a, ja_str_q_r(2, 0, 13)); ja_e(a, ja_str_q_r(3, 0, 14));
        ja_e(a, ja_add_i(12, 12, 4));
        ja_b(a, "j10fw_vj");
        ja_label(a, "j10fw_vin");
        ja_e(a, ja_add_r(11, 11, 10));
        ja_b(a, "j10fw_vi");
        ja_label(a, "j10fw_vn");
        ja_e(a, ja_mov(9, 10));
        ja_b(a, "j10fw_v");

        ja_label(a, "j10fw_sc");
        ja_load_u64(a, 10, 0x3D800000ULL);     /* 1.0f / 16.0f */
        ja_e(a, ja_dup_4s_w(1, 10));
        ja_e(a, ja_movz(11, 0, 0));
        ja_label(a, "j10fw_slp");
        ja_e(a, ja_cmp_i(11, 1024)); ja_bcond(a, JA_GE, "j10fw_ret");
        ja_e(a, ja_ldr_q_r(0, 0, 11));
        ja_e(a, ja_fmul_4s(0, 0, 1));
        ja_e(a, ja_str_q_r(0, 0, 11));
        ja_e(a, ja_add_i(11, 11, 16));
        ja_b(a, "j10fw_slp");
        ja_label(a, "j10fw_ret");
        ja_e(a, JA_RET);

        /* ---- JTQ v10 activation transform + NEON quantizer (XorRHT-1.5p, zero udiv, zero tmp) ----
         * x0=orig_x, x1=w_ptr, x2=act_buf, x3=xsc_ptr, x4=cols, x5=cols_pad, x6=scratch */
        ja_label(a, "jc_jtq10_prep_x");
        ja_e(a, ja_sub_i(31, 31, 96));
        ja_e(a, ja_stp_x(19, 20, 31, 0));
        ja_e(a, ja_stp_x(21, 22, 31, 16));
        ja_e(a, ja_stp_x(23, 24, 31, 32));
        ja_e(a, ja_stp_x(25, 26, 31, 48));
        ja_e(a, ja_stp_x(27, 30, 31, 64));
        ja_e(a, ja_mov(19, 0));                /* orig_x */
        ja_e(a, ja_ldr_w_o(20, 1, 0x10));      /* flags */
        ja_e(a, ja_mov(21, 2));                /* act_buf */
        ja_e(a, ja_mov(22, 3));                /* xsc_ptr */
        ja_e(a, ja_mov(23, 4));                /* cols */
        ja_e(a, ja_mov(24, 5));                /* cols_pad */
        ja_e(a, ja_mov(25, 6));                /* xr = scratch */
        /* copy orig_x[0..cols-1] -> xr, zero-fill [cols..cols_pad-1] */
        ja_e(a, ja_movz(9, 0, 0));
        ja_label(a, "j10p_cp");
        ja_e(a, ja_cmp_r(9, 23)); ja_bcond(a, JA_GE, "j10p_zf");
        ja_e(a, ja_lsl_i(10, 9, 2));
        ja_e(a, ja_ldr_s_r(0, 19, 10));
        ja_e(a, ja_str_s_r(0, 25, 10));
        ja_e(a, ja_add_i(9, 9, 1));
        ja_b(a, "j10p_cp");
        ja_label(a, "j10p_zf");
        ja_e(a, ja_fmov_sw(0, 31));
        ja_label(a, "j10p_zlp");
        ja_e(a, ja_cmp_r(9, 24)); ja_bcond(a, JA_GE, "j10p_xrht");
        ja_e(a, ja_lsl_i(10, 9, 2));
        ja_e(a, ja_str_s_r(0, 25, 10));
        ja_e(a, ja_add_i(9, 9, 1));
        ja_b(a, "j10p_zlp");
        /* XorRHT-1.5p if bit 22 set */
        ja_label(a, "j10p_xrht");
        ja_e(a, ja_lsr_i(9, 20, 22));
        ja_e(a, ja_and_1(9, 9));
        ja_cbz(a, 9, "j10p_quant");
        /* sign flip 0..cols_pad-1 */
        ja_load_u64(a, 14, 0x9E3779B9ULL);
        ja_load_u64(a, 15, 2654435761ULL);
        ja_e(a, ja_movz(9, 0, 0));
        ja_label(a, "j10p_s0");
        ja_e(a, ja_cmp_r(9, 24)); ja_bcond(a, JA_GE, "j10p_fw0");
        ja_e(a, ja_add_r(11, 9, 14));
        ja_e(a, ja_mul(11, 11, 15));
        ja_e(a, ja_lsl_i(11, 11, 32)); ja_e(a, ja_lsr_i(11, 11, 32));
        ja_e(a, ja_lsr_i(12, 11, 16));
        ja_e(a, ja_eor_r(11, 11, 12));
        ja_e(a, ja_and_1(11, 11));
        ja_cbz(a, 11, "j10p_s0n");
        ja_e(a, ja_lsl_i(10, 9, 2));
        ja_e(a, ja_ldr_s_r(0, 25, 10));
        ja_e(a, ja_fneg_s(0, 0));
        ja_e(a, ja_str_s_r(0, 25, 10));
        ja_label(a, "j10p_s0n");
        ja_e(a, ja_add_i(9, 9, 1));
        ja_b(a, "j10p_s0");
        /* FWHT-256 over all 256-blocks */
        ja_label(a, "j10p_fw0");
        ja_e(a, ja_movz(19, 0, 0));
        ja_label(a, "j10p_fw0l");
        ja_e(a, ja_cmp_r(19, 24)); ja_bcond(a, JA_GE, "j10p_pair");
        ja_e(a, ja_lsl_i(10, 19, 2));
        ja_e(a, ja_add_r(0, 25, 10));
        ja_bl(a, "jc_jtq10_fwht256");
        ja_e(a, ja_add_i(19, 19, 256));
        ja_b(a, "j10p_fw0l");
        /* Paired 256-block orthogonal butterfly (b = 0; b + 1 < nb; b += 2) */
        ja_label(a, "j10p_pair");
        ja_e(a, ja_lsr_i(19, 24, 8));          /* x19 = nb */
        ja_e(a, ja_sub_i(19, 19, 1));          /* x19 = nb - 1 */
        ja_load_u64(a, 10, 0x3F3504F3ULL);     /* 0.70710678f (exact inv sqrt 2) */
        ja_e(a, ja_dup_4s_w(4, 10));           /* v4 = inv_s2 */
        ja_e(a, ja_movz(9, 0, 0));             /* b = 0 */
        ja_label(a, "j10p_blp");
        ja_e(a, ja_cmp_r(9, 19)); ja_bcond(a, JA_GE, "j10p_quant");
        ja_e(a, ja_lsl_i(10, 9, 10));
        ja_e(a, ja_add_r(11, 25, 10));         /* pa = xr + b*1024 */
        ja_e(a, ja_add_i(12, 11, 1024));       /* pb = pa + 1024 */
        ja_e(a, ja_movz(13, 0, 0));
        ja_label(a, "j10p_bilp");
        ja_e(a, ja_cmp_i(13, 1024)); ja_bcond(a, JA_GE, "j10p_bnxt");
        ja_e(a, ja_ldr_q_r(0, 11, 13));
        ja_e(a, ja_ldr_q_r(1, 12, 13));
        ja_e(a, ja_fadd_4s(2, 0, 1));
        ja_e(a, ja_fsub_4s(3, 0, 1));
        ja_e(a, ja_fmul_4s(2, 2, 4));
        ja_e(a, ja_fmul_4s(3, 3, 4));
        ja_e(a, ja_str_q_r(2, 11, 13));
        ja_e(a, ja_str_q_r(3, 12, 13));
        ja_e(a, ja_add_i(13, 13, 16));
        ja_b(a, "j10p_bilp");
        ja_label(a, "j10p_bnxt");
        ja_e(a, ja_add_i(9, 9, 2));
        ja_b(a, "j10p_blp");

        /* NEON g64 quantizer -> xq (+0) or x_ev/x_od (+0/+0x4000) & xd64 (x22) */
        ja_label(a, "j10p_quant");
        ja_load_u64(a, 9, 0x03000000ULL);
        ja_e(a, 0x8A090289U);                  /* and x9, x20, x9 (2D16 | 2D32) */
        ja_e(a, ja_cmp_i(9, 0));
        ja_e(a, ja_cset(26, JA_NE));           /* x26 = is_paired */
        ja_e(a, ja_lsr_i(27, 24, 6));          /* x27 = ng = cols_pad / 64 */
        ja_load_u64(a, 10, 0x3C010204ULL); ja_e(a, ja_fmov_sw(24, 10)); /* s24 = 1/127 */
        ja_load_u64(a, 10, 0x42FE0000ULL); ja_e(a, ja_fmov_sw(25, 10)); /* s25 = 127.0f */
        ja_e(a, ja_movz(10, 127, 0));      ja_e(a, ja_dup_4s_w(26, 10)); /* v26 = +127 */
        ja_load_i64(a, 10, -127LL);        ja_e(a, ja_dup_4s_w(27, 10)); /* v27 = -127 */
        {
            static const uint8_t T_2D_SHUF_V11[16] = { 0,4,8,12, 1,5,9,13, 2,6,10,14, 3,7,11,15 };
            ja_e(a, ja_lsr_i(15, 20, 29)); ja_e(a, ja_and_1(15, 15)); /* x15 = is_v11_r16c4 */
            ja_cbz(a, 15, "j10p_nov11");
            jc_v10_load_v16(a, 29, T_2D_SHUF_V11, 80);
            ja_label(a, "j10p_nov11");
        }
        ja_e(a, ja_movz(9, 0, 0));             /* g = 0 */
        ja_label(a, "j10p_gl");
        ja_e(a, ja_cmp_r(9, 27)); ja_bcond(a, JA_GE, "j10p_done");
        ja_e(a, ja_lsl_i(10, 9, 8));
        ja_e(a, ja_add_r(10, 25, 10));         /* xp = xr + g*256 */
        ja_e(a, ja_movi_16b(0, 0));
        for (int k = 0; k < 4; k++) {
            uint32_t off = (uint32_t)(k * 64);
            ja_e(a, ja_ldr_q(1, 10, off + 0));  ja_e(a, ja_fabs_4s(1, 1)); ja_e(a, ja_fmax_4s(0, 0, 1));
            ja_e(a, ja_ldr_q(2, 10, off + 16)); ja_e(a, ja_fabs_4s(2, 2)); ja_e(a, ja_fmax_4s(0, 0, 2));
            ja_e(a, ja_ldr_q(3, 10, off + 32)); ja_e(a, ja_fabs_4s(3, 3)); ja_e(a, ja_fmax_4s(0, 0, 3));
            ja_e(a, ja_ldr_q(4, 10, off + 48)); ja_e(a, ja_fabs_4s(4, 4)); ja_e(a, ja_fmax_4s(0, 0, 4));
        }
        ja_e(a, ja_fmaxv_4s(0, 0));            /* s0 = amax */
        ja_e(a, ja_fmul_s(1, 0, 24));          /* s1 = d = amax / 127 */
        ja_e(a, ja_fmov_sw(2, 31));            /* s2 = inv = 0.0f */
        ja_e(a, ja_fcmp0_s(0)); ja_bcond(a, JA_LE, "j10p_sd");
        ja_e(a, ja_fdiv_s(2, 25, 0));          /* inv = 127.0f / amax */
        ja_label(a, "j10p_sd");
        ja_e(a, ja_lsl_i(11, 9, 2));
        ja_e(a, ja_str_s_r(1, 22, 11));        /* xd64[g] = d */
        ja_e(a, ja_dup_4s_s0(28, 2));          /* v28 = dup(inv) */
        for (int h = 0; h < 2; h++) {
            uint32_t off = (uint32_t)(h * 128);
            for (int q = 0; q < 8; q++) {
                ja_e(a, ja_ldr_q(q, 10, off + (uint32_t)(q * 16)));
                ja_e(a, ja_fmul_4s(q, q, 28));
                ja_e(a, ja_fcvtns_4s(q, q));
                ja_e(a, ja_smax_4s(q, q, 27));
                ja_e(a, ja_smin_4s(q, q, 26));
            }
            ja_e(a, ja_uzp1_8h(0, 0, 1)); ja_e(a, ja_uzp1_8h(2, 2, 3)); ja_e(a, ja_uzp1_16b(0, 0, 2));
            ja_e(a, ja_uzp1_8h(4, 4, 5)); ja_e(a, ja_uzp1_8h(6, 6, 7)); ja_e(a, ja_uzp1_16b(4, 4, 6));
            char l_lin[24], l_hdone[24], l_v10p[24];
            snprintf(l_lin, sizeof(l_lin), "j10p_lin_%d", h);
            snprintf(l_hdone, sizeof(l_hdone), "j10p_hd_%d", h);
            snprintf(l_v10p, sizeof(l_v10p), "j10p_v10p_%d", h);
            ja_cbz(a, 26, l_lin);
            ja_cbz(a, 15, l_v10p);
            ja_e(a, ja_tbl_16b(0, 0, 29));
            ja_e(a, ja_tbl_16b(4, 4, 29));
            ja_b(a, l_lin);
            ja_label(a, l_v10p);
            ja_e(a, ja_uzp1_16b(16, 0, 4));
            ja_e(a, ja_uzp2_16b(17, 0, 4));
            ja_e(a, ja_lsl_i(12, 9, 5));
            ja_e(a, ja_add_i(12, 12, (uint32_t)(h * 16)));
            ja_e(a, ja_str_q_r(16, 21, 12));
            ja_e(a, ja_add_i_lsl12(13, 12, 4));
            ja_e(a, ja_str_q_r(17, 21, 13));
            ja_b(a, l_hdone);
            ja_label(a, l_lin);
            ja_e(a, ja_lsl_i(12, 9, 6));
            ja_e(a, ja_add_i(12, 12, (uint32_t)(h * 32)));
            ja_e(a, ja_str_q_r(0, 21, 12));
            ja_e(a, ja_add_i(13, 12, 16));
            ja_e(a, ja_str_q_r(4, 21, 13));
            ja_label(a, l_hdone);
        }
        ja_e(a, ja_add_i(9, 9, 1));
        ja_b(a, "j10p_gl");
        ja_label(a, "j10p_done");
        ja_e(a, ja_ldp_x(27, 30, 31, 64));
        ja_e(a, ja_ldp_x(25, 26, 31, 48));
        ja_e(a, ja_ldp_x(23, 24, 31, 32));
        ja_e(a, ja_ldp_x(21, 22, 31, 16));
        ja_e(a, ja_ldp_x(19, 20, 31, 0));
        ja_e(a, ja_add_i(31, 31, 96));
        ja_e(a, JA_RET);

        /* ---- JTQ v10 Unified ARM64 NEON + SDOT.4S Kernel (m_tok = 1..8, all 6 formats) ----
         * Single-token entry: x0=out, x1=w_ptr, x2=act_buf, x3=xsc_ptr, x4=end_row, x5=ti, x7=hwcap, x8=first_row */
        ja_label(a, "jc_jtq10_4tile");
        ja_e(a, ja_lsl_i(9, 5, 2));
        ja_e(a, ja_add_i(10, 9, 4));
        ja_e(a, ja_cmp_r(9, 8)); ja_bcond(a, JA_GE, "j10s_rs");
        ja_e(a, ja_mov(9, 8));
        ja_label(a, "j10s_rs");
        ja_e(a, ja_cmp_r(10, 4)); ja_bcond(a, JA_LE, "j10s_re");
        ja_e(a, ja_mov(10, 4));
        ja_label(a, "j10s_re");
        ja_e(a, ja_cmp_r(9, 10)); ja_bcond(a, JA_LT, "j10s_go");
        ja_e(a, JA_RET);
        ja_label(a, "j10s_go");
        ja_e(a, ja_mov(4, 10));
        ja_e(a, ja_mov(5, 8));
        ja_e(a, ja_movz(6, 0, 0));
        ja_e(a, ja_movz(10, 1, 0));
        ja_b(a, "jc_jtq10_core");

        /* Batched GEMM entry: x0=out, x1=w_ptr, x2=buf, x4=rows, x5=ti, x7=hwcap */
        ja_label(a, "jc_jtq10_gemm_4tile");
        ja_e(a, ja_lsl_i(9, 5, 2));
        ja_e(a, ja_add_i(10, 9, 4));
        ja_e(a, ja_cmp_r(10, 4)); ja_bcond(a, JA_LE, "j10g_re");
        ja_e(a, ja_mov(10, 4));
        ja_label(a, "j10g_re");
        ja_e(a, ja_cmp_r(9, 10)); ja_bcond(a, JA_LT, "j10g_go");
        ja_e(a, JA_RET);
        ja_label(a, "j10g_go");
        ja_e(a, ja_mov(6, 4));
        ja_e(a, ja_mov(4, 10));
        ja_e(a, ja_movz(5, 0, 0));
        ja_load_u64(a, 11, 0x50000ULL);
        ja_e(a, ja_add_r(11, 2, 11));
        ja_e(a, ja_ldr_o(10, 11, 0));          /* m_tok */
        ja_e(a, ja_add_i_lsl12(3, 2, 8));      /* xsc0 = buf + 0x8000 */

        /* Core: x0=out, x1=w_ptr, x2=act0, x3=xsc0, x4=r_end, x5=first_row, x6=rows_stride, x7=hwcap, x9=r_start, x10=m_tok */
        ja_label(a, "jc_jtq10_core");
        ja_e(a, ja_sub_i(31, 31, 256));
        ja_e(a, ja_stp_x(19, 20, 31, 0));
        ja_e(a, ja_stp_x(21, 22, 31, 16));
        ja_e(a, ja_stp_x(23, 24, 31, 32));
        ja_e(a, ja_stp_x(25, 26, 31, 48));
        ja_e(a, ja_stp_x(27, 30, 31, 64));
        ja_e(a, ja_str_o(29, 31, 80));
        ja_e(a, ja_str_o(0, 31, 160));         /* out */
        ja_e(a, ja_str_o(5, 31, 168));         /* first_row */
        ja_e(a, ja_str_o(6, 31, 176));         /* rows_stride */
        ja_e(a, ja_str_o(4, 31, 184));         /* r_end */
        ja_e(a, ja_lsr_i(11, 7, 20));
        ja_e(a, ja_and_1(11, 11));
        ja_e(a, ja_str_o(11, 31, 192));        /* has_sdot */
        ja_e(a, ja_str_o(10, 31, 208));        /* m_tok */
        ja_e(a, ja_mov(19, 2));                /* x19 = act0 */
        ja_e(a, ja_add_i(20, 1, 0x28));        /* x20 = blob */
        ja_e(a, ja_mov(21, 3));                /* x21 = xsc0 */
        ja_e(a, ja_mov(25, 9));                /* x25 = r = r_start */
        ja_e(a, ja_ldr_w_o(24, 1, 0x0C));
        ja_e(a, ja_lsr_i(24, 24, 8));          /* x24 = nb = cols_pad / 256 */
        ja_e(a, ja_ldr_w_o(12, 1, 0x10));      /* flags */

        {
            static const int8_t T_2Q[16]     = { -126, -37, 39, 127, 0,0,0,0, 0,0,0,0, 0,0,0,0 };
            static const int8_t T_V16_EV[16] = { 3, 61, 120, 8, 51, -33, -49, -106, -120, -50, -100, -26, 3, 67, 56, 127 };
            static const int8_t T_V16_OD[16] = { -3, 25, 63, 57, 113, 116, 33, 79, -2, -32, -83, -125, -64, -112, -36, -30 };
            static const int8_t T_V32_EV[16] = { 30, 65, 79, 47, 34, 5, 79, 10, 14, -33, -17, -60, -54, -96, -114, -127 };
            static const int8_t T_V32_OD[16] = { -9, 0, 36, 67, 30, 17, 101, 66, 117, 78, 42, 40, 122, 73, 17, -45 };
            static const uint8_t T_SHUF0[16] = { 0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1 };
            static const uint8_t T_SHUF1[16] = { 2,2,2,2,2,2,2,2, 3,3,3,3,3,3,3,3 };
            static const uint8_t T_BMASK[16] = { 1,2,4,8,16,32,64,128, 1,2,4,8,16,32,64,128 };
            static const uint8_t T_DUP6[16]  = { 0,1,2,3,4,5,6,7, 0,1,2,3,4,5,6,7 };

            ja_e(a, ja_lsr_i(13, 12, 23)); ja_e(a, ja_and_1(13, 13)); ja_cbnz(a, 13, "j10c_k2q");
            ja_e(a, ja_lsr_i(13, 12, 24)); ja_e(a, ja_and_1(13, 13)); ja_cbnz(a, 13, "j10c_k16");
            ja_e(a, ja_lsr_i(13, 12, 25)); ja_e(a, ja_and_1(13, 13)); ja_cbnz(a, 13, "j10c_k32");
            ja_e(a, ja_lsr_i(13, 12, 26)); ja_e(a, ja_and_1(13, 13)); ja_cbnz(a, 13, "j10c_k4b");
            ja_e(a, ja_lsr_i(13, 12, 27)); ja_e(a, ja_and_1(13, 13)); ja_cbnz(a, 13, "j10c_k5b");
            ja_e(a, ja_lsr_i(13, 12, 28)); ja_e(a, ja_and_1(13, 13)); ja_cbnz(a, 13, "j10c_k6b");
            ja_b(a, "j10c_done");

            ja_label(a, "j10c_k2q");
            ja_e(a, ja_movz(12, 0, 0)); ja_e(a, ja_movz(22, 0, 0)); ja_load_u64(a, 23, 1152ULL);
            jc_v10_load_v16(a, 24, T_2Q, 240);
            ja_e(a, ja_movi_16b(25, 3));
            {
                uint32_t inv_bits;
                float inv_f = 0.011913386f;
                memcpy(&inv_bits, &inv_f, 4);
                ja_load_u64(a, 10, inv_bits);
            }
            ja_b(a, "j10c_kset");

            ja_label(a, "j10c_k16");
            ja_e(a, ja_movz(12, 1, 0)); ja_e(a, ja_movz(22, 1, 0)); ja_load_u64(a, 23, 1056ULL);
            jc_v10_load_v16(a, 24, T_V16_EV, 240);
            jc_v10_load_v16(a, 25, T_V16_OD, 240);
            ja_e(a, ja_movi_16b(26, 0x0F));
            {
                uint32_t inv_bits;
                float inv_f = 0.014936028f;
                memcpy(&inv_bits, &inv_f, 4);
                ja_load_u64(a, 10, inv_bits);
            }
            ja_b(a, "j10c_kset");

            ja_label(a, "j10c_k32");
            ja_e(a, ja_movz(12, 2, 0)); ja_e(a, ja_movz(22, 1, 0)); ja_load_u64(a, 23, 1312ULL);
            jc_v10_load_v16(a, 24, T_V32_EV, 240);
            jc_v10_load_v16(a, 25, T_V32_OD, 240);
            ja_e(a, ja_movi_16b(26, 0x0F));
            jc_v10_load_v16(a, 27, T_SHUF0, 240);
            jc_v10_load_v16(a, 28, T_SHUF1, 240);
            jc_v10_load_v16(a, 29, T_BMASK, 240);
            {
                uint32_t inv_bits;
                float inv_f = 0.018292352f;
                memcpy(&inv_bits, &inv_f, 4);
                ja_load_u64(a, 10, inv_bits);
            }
            ja_b(a, "j10c_kset");

            ja_label(a, "j10c_k4b");
            ja_e(a, ja_movz(12, 3, 0)); ja_e(a, ja_movz(22, 0, 0)); ja_load_u64(a, 23, 2176ULL);
            ja_e(a, ja_movi_16b(24, 8));
            ja_e(a, ja_movi_16b(26, 0x0F));
            ja_load_u64(a, 10, 0x3F800000ULL);
            ja_b(a, "j10c_kset");

            ja_label(a, "j10c_k5b");
            ja_e(a, ja_movz(12, 4, 0)); ja_e(a, ja_movz(22, 0, 0)); ja_load_u64(a, 23, 2592ULL);
            ja_e(a, ja_movi_16b(24, 16));
            ja_e(a, ja_movi_16b(26, 0x0F));
            jc_v10_load_v16(a, 27, T_SHUF0, 240);
            jc_v10_load_v16(a, 28, T_SHUF1, 240);
            jc_v10_load_v16(a, 29, T_BMASK, 240);
            ja_load_u64(a, 10, 0x3F800000ULL);
            ja_b(a, "j10c_kset");

            ja_label(a, "j10c_k6b");
            ja_e(a, ja_movz(12, 5, 0)); ja_e(a, ja_movz(22, 0, 0)); ja_load_u64(a, 23, 3104ULL);
            ja_e(a, ja_movi_16b(24, 32));
            jc_v10_load_v16(a, 25, T_DUP6, 240);
            ja_e(a, ja_movi_16b(26, 0x0F));
            ja_e(a, ja_movi_16b(27, 0x03));
            ja_e(a, ja_movi_16b(28, 0x0C));
            ja_e(a, ja_movi_16b(29, 0x30));
            ja_e(a, ja_movi_16b(30, 0xC0));
            ja_load_u64(a, 10, 0x3F800000ULL);

            ja_label(a, "j10c_kset");
            ja_e(a, ja_str_o(12, 31, 200));        /* kind */
            ja_e(a, ja_str_w_o(10, 31, 224));      /* inv_bits */
        }

        /* Row loop: x25 = r */
        ja_label(a, "j10c_rlp");
        ja_e(a, ja_ldr_o(10, 31, 184));
        ja_e(a, ja_cmp_r(25, 10)); ja_bcond(a, JA_GE, "j10c_done");
        ja_e(a, ja_lsr_i(11, 25, 4));
        ja_e(a, ja_mul(11, 11, 24));
        ja_e(a, ja_mul(11, 11, 23));
        ja_e(a, ja_add_r(27, 20, 11));         /* P = blob + rg * nb * blk_sz */
        ja_e(a, ja_movi_16b(0, 0));
        ja_e(a, ja_str_q(0, 31, 96));          /* acc_f[0..3] = 0 */
        ja_e(a, ja_str_q(0, 31, 112));         /* acc_f[4..7] = 0 */
        ja_e(a, ja_movz(9, 0, 0));
        ja_e(a, ja_str_o(9, 31, 216));         /* b = 0 */

        /* Block loop */
        ja_label(a, "j10c_blp");
        ja_e(a, ja_ldr_o(9, 31, 216));
        ja_e(a, ja_cmp_r(9, 24)); ja_bcond(a, JA_GE, "j10c_rst");
        ja_e(a, ja_mul(10, 9, 23));
        ja_e(a, ja_add_r(29, 27, 10));         /* p = P + b * blk_sz */
        ja_e(a, ja_ldr_o(12, 31, 200));        /* kind */
        /* For per_b formats (1,2,4,5), zero sum_f[0..7] and load s23 = dw_b */
        ja_e(a, ja_cmp_i(12, 0)); ja_bcond(a, JA_EQ, "j10c_g0");
        ja_e(a, ja_cmp_i(12, 3)); ja_bcond(a, JA_EQ, "j10c_g0");
        ja_e(a, ja_movi_16b(0, 0));
        ja_e(a, ja_str_q(0, 31, 128));
        ja_e(a, ja_str_q(0, 31, 144));
        ja_e(a, ja_movz(13, 0x400, 0));
        ja_e(a, ja_cmp_i(12, 1)); ja_bcond(a, JA_EQ, "j10c_bdo");
        ja_e(a, ja_movz(13, 0x500, 0));
        ja_e(a, ja_cmp_i(12, 2)); ja_bcond(a, JA_EQ, "j10c_bdo");
        ja_e(a, ja_movz(13, 0xA00, 0));
        ja_e(a, ja_cmp_i(12, 4)); ja_bcond(a, JA_EQ, "j10c_bdo");
        ja_e(a, ja_movz(13, 0xC00, 0));
        ja_label(a, "j10c_bdo");
        ja_e(a, ja_and_15(14, 25));            /* lr */
        ja_e(a, ja_lsl_i(14, 14, 1));
        ja_e(a, ja_add_r(13, 13, 14));
        ja_e(a, ja_add_r(13, 29, 13));
        ja_e(a, ja_ldr_h_o(23, 13, 0));
        ja_e(a, ja_fcvts_h(23, 23));
        ja_e(a, ja_ldr_s_o(0, 31, 224));
        ja_e(a, ja_fmul_s(23, 23, 0));         /* s23 = dw_b */

        ja_label(a, "j10c_g0");
        ja_e(a, ja_movz(26, 0, 0));            /* x26 = g = 0..3 */
        ja_label(a, "j10c_glp");
        ja_e(a, ja_cmp_i(26, 4)); ja_bcond(a, JA_GE, "j10c_bnxt");
        ja_e(a, ja_and_15(11, 25));            /* x11 = lr */
        ja_e(a, ja_ldr_o(12, 31, 200));        /* kind */
        ja_e(a, ja_cmp_i(12, 0)); ja_bcond(a, JA_EQ, "j10d_2q");
        ja_e(a, ja_cmp_i(12, 1)); ja_bcond(a, JA_EQ, "j10d_16");
        ja_e(a, ja_cmp_i(12, 2)); ja_bcond(a, JA_EQ, "j10d_32");
        ja_e(a, ja_cmp_i(12, 3)); ja_bcond(a, JA_EQ, "j10d_4b");
        ja_e(a, ja_cmp_i(12, 4)); ja_bcond(a, JA_EQ, "j10d_5b");
        ja_b(a, "j10d_6b");

        /* decode 2Q -> v3..v6 + s22 = dw_g */
        ja_label(a, "j10d_2q");
        ja_e(a, ja_lsl_i(9, 11, 3)); ja_e(a, ja_lsl_i(10, 26, 1)); ja_e(a, ja_add_r(9, 9, 10));
        ja_e(a, ja_add_i(9, 9, 1024)); ja_e(a, ja_add_r(9, 29, 9));
        ja_e(a, ja_ldr_h_o(22, 9, 0)); ja_e(a, ja_fcvts_h(22, 22));
        ja_e(a, ja_ldr_s_o(0, 31, 224)); ja_e(a, ja_fmul_s(22, 22, 0));
        ja_e(a, ja_lsl_i(9, 11, 6)); ja_e(a, ja_lsl_i(10, 26, 4)); ja_e(a, ja_add_r(9, 9, 10));
        ja_e(a, ja_ldr_q_r(0, 29, 9));
        ja_e(a, ja_and_16b(1, 0, 25)); ja_e(a, ja_tbl_16b(3, 24, 1));
        ja_e(a, ja_ushr_16b(1, 0, 2)); ja_e(a, ja_and_16b(1, 1, 25)); ja_e(a, ja_tbl_16b(4, 24, 1));
        ja_e(a, ja_ushr_16b(1, 0, 4)); ja_e(a, ja_and_16b(1, 1, 25)); ja_e(a, ja_tbl_16b(5, 24, 1));
        ja_e(a, ja_ushr_16b(1, 0, 6)); ja_e(a, ja_tbl_16b(6, 24, 1));
        ja_b(a, "j10c_mdo");

        /* decode 2D16 -> v3..v6 */
        ja_label(a, "j10d_16");
        ja_e(a, ja_lsl_i(9, 11, 6)); ja_e(a, ja_lsl_i(10, 26, 4)); ja_e(a, ja_add_r(9, 9, 10));
        ja_e(a, ja_ldr_q_r(0, 29, 9));
        ja_e(a, ja_and_16b(1, 0, 26));
        ja_e(a, ja_ushr_16b(2, 0, 4));
        ja_e(a, ja_tbl_16b(3, 24, 1)); ja_e(a, ja_tbl_16b(4, 25, 1));
        ja_e(a, ja_tbl_16b(5, 24, 2)); ja_e(a, ja_tbl_16b(6, 25, 2));
        ja_b(a, "j10c_mdo");

        /* decode 2D32 -> v3..v6 */
        ja_label(a, "j10d_32");
        ja_e(a, ja_lsl_i(9, 11, 6)); ja_e(a, ja_lsl_i(10, 26, 4)); ja_e(a, ja_add_r(9, 9, 10));
        ja_e(a, ja_ldr_q_r(0, 29, 9));
        ja_e(a, ja_and_16b(1, 0, 26));
        ja_e(a, ja_ushr_16b(2, 0, 4));
        ja_e(a, ja_tbl_16b(3, 24, 1)); ja_e(a, ja_tbl_16b(4, 25, 1));
        ja_e(a, ja_tbl_16b(5, 24, 2)); ja_e(a, ja_tbl_16b(6, 25, 2));
        ja_e(a, ja_lsl_i(9, 11, 4)); ja_e(a, ja_lsl_i(10, 26, 2)); ja_e(a, ja_add_r(9, 9, 10));
        ja_e(a, ja_add_i(9, 9, 1024));
        ja_e(a, ja_ldr_w_r(9, 29, 9));
        ja_e(a, ja_dup_4s_w(0, 9));
        ja_e(a, ja_tbl_16b(1, 0, 27)); ja_e(a, ja_tbl_16b(2, 0, 28));
        ja_e(a, ja_cmtst_16b(1, 1, 29)); ja_e(a, ja_cmtst_16b(2, 2, 29));
        ja_e(a, ja_eor_16b(3, 3, 1)); ja_e(a, ja_sub_16b(3, 3, 1));
        ja_e(a, ja_eor_16b(4, 4, 1)); ja_e(a, ja_sub_16b(4, 4, 1));
        ja_e(a, ja_eor_16b(5, 5, 2)); ja_e(a, ja_sub_16b(5, 5, 2));
        ja_e(a, ja_eor_16b(6, 6, 2)); ja_e(a, ja_sub_16b(6, 6, 2));
        ja_b(a, "j10c_mdo");

        /* decode 4B64 -> v3..v6 + s22 = dw_g */
        ja_label(a, "j10d_4b");
        ja_e(a, ja_lsl_i(9, 11, 3)); ja_e(a, ja_lsl_i(10, 26, 1)); ja_e(a, ja_add_r(9, 9, 10));
        ja_e(a, ja_add_i(9, 9, 2048)); ja_e(a, ja_add_r(9, 29, 9));
        ja_e(a, ja_ldr_h_o(22, 9, 0)); ja_e(a, ja_fcvts_h(22, 22));
        ja_e(a, ja_lsl_i(9, 11, 7)); ja_e(a, ja_lsl_i(10, 26, 5)); ja_e(a, ja_add_r(9, 9, 10));
        ja_e(a, ja_add_r(9, 29, 9));
        ja_e(a, ja_ldr_q(0, 9, 0)); ja_e(a, ja_ldr_q(1, 9, 16));
        ja_e(a, ja_and_16b(2, 0, 26)); ja_e(a, ja_sub_16b(3, 2, 24));
        ja_e(a, ja_ushr_16b(2, 0, 4)); ja_e(a, ja_sub_16b(4, 2, 24));
        ja_e(a, ja_and_16b(2, 1, 26)); ja_e(a, ja_sub_16b(5, 2, 24));
        ja_e(a, ja_ushr_16b(2, 1, 4)); ja_e(a, ja_sub_16b(6, 2, 24));
        ja_b(a, "j10c_mdo");

        /* decode 5B32 -> v3..v6 */
        ja_label(a, "j10d_5b");
        ja_e(a, ja_lsl_i(9, 11, 7)); ja_e(a, ja_lsl_i(10, 26, 5)); ja_e(a, ja_add_r(9, 9, 10));
        ja_e(a, ja_add_r(14, 29, 9));         /* x14 = lo4 */
        ja_e(a, ja_lsl_i(9, 11, 5)); ja_e(a, ja_lsl_i(10, 26, 3)); ja_e(a, ja_add_r(9, 9, 10));
        ja_e(a, ja_add_i(9, 9, 2048)); ja_e(a, ja_add_r(15, 29, 9)); /* x15 = hi1 */
        for (int h = 0; h < 2; h++) {
            int w0 = 3 + h * 2, w1 = 4 + h * 2;
            ja_e(a, ja_ldr_q(0, 14, (uint32_t)(h * 16)));
            ja_e(a, ja_ldr_w_o(9, 15, (uint32_t)(h * 4)));
            ja_e(a, ja_dup_4s_w(20, 9));
            ja_e(a, ja_tbl_16b(1, 20, 27)); ja_e(a, ja_tbl_16b(2, 20, 28));
            ja_e(a, ja_cmtst_16b(1, 1, 29)); ja_e(a, ja_cmtst_16b(2, 2, 29));
            ja_e(a, ja_and_16b(1, 1, 24)); ja_e(a, ja_and_16b(2, 2, 24));
            ja_e(a, ja_and_16b(7, 0, 26)); ja_e(a, ja_orr_16b(7, 7, 1)); ja_e(a, ja_sub_16b(w0, 7, 24));
            ja_e(a, ja_ushr_16b(7, 0, 4)); ja_e(a, ja_orr_16b(7, 7, 2)); ja_e(a, ja_sub_16b(w1, 7, 24));
        }
        ja_b(a, "j10c_mdo");

        /* decode 6BF -> v3..v6 */
        ja_label(a, "j10d_6b");
        ja_e(a, ja_lsl_i(9, 11, 7)); ja_e(a, ja_lsl_i(10, 26, 5)); ja_e(a, ja_add_r(9, 9, 10));
        ja_e(a, ja_add_r(14, 29, 9));         /* x14 = lo4 */
        ja_e(a, ja_lsl_i(9, 11, 6)); ja_e(a, ja_lsl_i(10, 26, 4)); ja_e(a, ja_add_r(9, 9, 10));
        ja_e(a, ja_add_i(9, 9, 2048)); ja_e(a, ja_add_r(15, 29, 9)); /* x15 = hi2 */
        for (int h = 0; h < 2; h++) {
            int w0 = 3 + h * 2, w1 = 4 + h * 2;
            ja_e(a, ja_ldr_q(0, 14, (uint32_t)(h * 16)));
            ja_e(a, ja_ldr_d_o(7, 15, (uint32_t)(h * 8)));
            ja_e(a, ja_tbl_16b(7, 7, 25));     /* [hb[0..7], hb[0..7]] */
            ja_e(a, ja_and_16b(1, 7, 27)); ja_e(a, ja_shl_16b(1, 1, 4));
            ja_e(a, ja_and_16b(2, 7, 28)); ja_e(a, ja_shl_16b(2, 2, 2));
            ja_e(a, ja_ext_16b(1, 1, 2, 8));
            ja_e(a, ja_and_16b(20, 0, 26)); ja_e(a, ja_orr_16b(20, 20, 1)); ja_e(a, ja_sub_16b(w0, 20, 24));
            ja_e(a, ja_and_16b(1, 7, 29));
            ja_e(a, ja_and_16b(2, 7, 30)); ja_e(a, ja_ushr_16b(2, 2, 2));
            ja_e(a, ja_ext_16b(1, 1, 2, 8));
            ja_e(a, ja_ushr_16b(20, 0, 4)); ja_e(a, ja_orr_16b(20, 20, 1)); ja_e(a, ja_sub_16b(w1, 20, 24));
        }

        /* Compute dot product over m = 0..m_tok-1 reusing decoded v3..v6! */
        ja_label(a, "j10c_mdo");
        ja_e(a, ja_ldr_o(9, 31, 216));         /* b */
        ja_e(a, ja_lsl_i(9, 9, 2));
        ja_e(a, ja_add_r(9, 9, 26));           /* g64 = b*4 + g */
        ja_e(a, ja_lsl_i(15, 9, 2));
        ja_e(a, ja_add_r(15, 21, 15));         /* x15 = xd_0 ptr */
        ja_e(a, ja_lsl_i(14, 9, 6));
        ja_cbz(a, 22, "j10c_alin");
        ja_e(a, ja_lsl_i(14, 9, 5));
        ja_label(a, "j10c_alin");
        ja_e(a, ja_add_r(14, 19, 14));         /* x14 = act_0 ptr */
        ja_e(a, ja_ldr_o(13, 31, 208));        /* x13 = m_tok */
        ja_e(a, ja_movz(12, 0, 0));            /* x12 = m */
        ja_e(a, ja_ldr_o(16, 31, 192));        /* x16 = has_sdot */
        ja_e(a, ja_ldr_o(17, 31, 200));        /* x17 = kind */

        ja_label(a, "j10c_mlp");
        ja_e(a, ja_cmp_r(12, 13)); ja_bcond(a, JA_GE, "j10c_gnxt");
        ja_cbnz(a, 22, "j10c_ap");
        ja_e(a, ja_ldr_q(16, 14, 0));
        ja_e(a, ja_ldr_q(17, 14, 16));
        ja_e(a, ja_ldr_q(18, 14, 32));
        ja_e(a, ja_ldr_q(19, 14, 48));
        ja_b(a, "j10c_dp");
        ja_label(a, "j10c_ap");
        ja_e(a, ja_ldr_q(16, 14, 0));
        ja_e(a, ja_ldr_q(18, 14, 16));
        ja_e(a, ja_add_i_lsl12(9, 14, 4));     /* +0x4000 */
        ja_e(a, ja_ldr_q(17, 9, 0));
        ja_e(a, ja_ldr_q(19, 9, 16));
        ja_label(a, "j10c_dp");
        ja_e(a, ja_ldr_o(16, 31, 192));        /* restore x16 = has_sdot before dot64 */
        jc_v10_emit_dot64(a, 16, 0);           /* s0 = (float)dt */
        ja_e(a, ja_ldr_s_o(1, 15, 0));         /* s1 = xd64[b*4+g] */
        ja_e(a, ja_fmul_s(0, 0, 1));
        ja_e(a, ja_ldr_o(17, 31, 200));        /* kind */
        ja_e(a, ja_cmp_i(17, 0)); ja_bcond(a, JA_EQ, "j10c_pg");
        ja_e(a, ja_cmp_i(17, 3)); ja_bcond(a, JA_EQ, "j10c_pg");
        ja_e(a, ja_add_i(9, 31, 128));         /* sum_f */
        ja_b(a, "j10c_upd");
        ja_label(a, "j10c_pg");
        ja_e(a, ja_fmul_s(0, 0, 22));          /* * dw_g */
        ja_e(a, ja_add_i(9, 31, 96));          /* acc_f */
        ja_label(a, "j10c_upd");
        ja_e(a, ja_lsl_i(10, 12, 2));
        ja_e(a, ja_ldr_s_r(1, 9, 10));
        ja_e(a, ja_fadd_s(1, 1, 0));
        ja_e(a, ja_str_s_r(1, 9, 10));
        ja_e(a, ja_add_i_lsl12(14, 14, 10));   /* act_m += 0xA000 */
        ja_e(a, ja_add_i_lsl12(15, 15, 10));   /* xsc_m += 0xA000 */
        ja_e(a, ja_add_i(12, 12, 1));
        ja_b(a, "j10c_mlp");

        ja_label(a, "j10c_gnxt");
        ja_e(a, ja_add_i(26, 26, 1));
        ja_b(a, "j10c_glp");

        ja_label(a, "j10c_bnxt");
        ja_e(a, ja_ldr_o(12, 31, 200));
        ja_e(a, ja_cmp_i(12, 0)); ja_bcond(a, JA_EQ, "j10c_bi");
        ja_e(a, ja_cmp_i(12, 3)); ja_bcond(a, JA_EQ, "j10c_bi");
        ja_e(a, ja_ldr_o(13, 31, 208));        /* m_tok */
        ja_e(a, ja_movz(12, 0, 0));
        ja_e(a, ja_add_i(14, 31, 128));
        ja_e(a, ja_add_i(15, 31, 96));
        ja_label(a, "j10c_bacc");
        ja_e(a, ja_cmp_r(12, 13)); ja_bcond(a, JA_GE, "j10c_bi");
        ja_e(a, ja_lsl_i(10, 12, 2));
        ja_e(a, ja_ldr_s_r(0, 14, 10));
        ja_e(a, ja_fmul_s(0, 0, 23));          /* sum_f[m] * dw_b */
        ja_e(a, ja_ldr_s_r(1, 15, 10));
        ja_e(a, ja_fadd_s(1, 1, 0));
        ja_e(a, ja_str_s_r(1, 15, 10));
        ja_e(a, ja_add_i(12, 12, 1));
        ja_b(a, "j10c_bacc");
        ja_label(a, "j10c_bi");
        ja_e(a, ja_ldr_o(9, 31, 216));
        ja_e(a, ja_add_i(9, 9, 1));
        ja_e(a, ja_str_o(9, 31, 216));
        ja_b(a, "j10c_blp");

        /* Store out[m * rows_stride + (r - first_row)] = acc_f[m] */
        ja_label(a, "j10c_rst");
        ja_e(a, ja_ldr_o(0, 31, 160));         /* out */
        ja_e(a, ja_ldr_o(9, 31, 168));         /* first_row */
        ja_e(a, ja_ldr_o(10, 31, 176));        /* rows_stride */
        ja_e(a, ja_sub_r(11, 25, 9));          /* r - first_row */
        ja_e(a, ja_ldr_o(13, 31, 208));        /* m_tok */
        ja_e(a, ja_movz(12, 0, 0));
        ja_e(a, ja_add_i(14, 31, 96));
        ja_label(a, "j10c_stlp");
        ja_e(a, ja_cmp_r(12, 13)); ja_bcond(a, JA_GE, "j10c_rnxt");
        ja_e(a, ja_lsl_i(15, 12, 2));
        ja_e(a, ja_ldr_s_r(0, 14, 15));
        ja_e(a, ja_mul(15, 12, 10));
        ja_e(a, ja_add_r(15, 15, 11));
        ja_e(a, ja_lsl_i(15, 15, 2));
        ja_e(a, ja_str_s_r(0, 0, 15));
        ja_e(a, ja_add_i(12, 12, 1));
        ja_b(a, "j10c_stlp");
        ja_label(a, "j10c_rnxt");
        ja_e(a, ja_add_i(25, 25, 1));
        ja_b(a, "j10c_rlp");

        ja_label(a, "j10c_done");
        ja_e(a, ja_ldr_o(29, 31, 80));
        ja_e(a, ja_ldp_x(27, 30, 31, 64));
        ja_e(a, ja_ldp_x(25, 26, 31, 48));
        ja_e(a, ja_ldp_x(23, 24, 31, 32));
        ja_e(a, ja_ldp_x(21, 22, 31, 16));
        ja_e(a, ja_ldp_x(19, 20, 31, 0));
        ja_e(a, ja_add_i(31, 31, 256));
        ja_e(a, JA_RET);

        /* ---- JTQ v11 / v12 Unified R16C4 4-Row-Parallel SDOT.4S + NEON Kernel (ZERO ADDV!) ----
         * Processes 4 rows (r_sub..r_sub+3) simultaneously inside v_acc.4S!
         * Single-token entry: x0=out, x1=w_ptr, x2=act_buf, x3=xsc_ptr, x4=end_row, x5=ti, x7=hwcap, x8=first_row */
        ja_label(a, "jc_jtq11_4tile");
        ja_e(a, ja_lsl_i(9, 5, 2));            /* x9 = ti * 4 */
        ja_e(a, ja_add_i(10, 9, 4));           /* x10 = ti * 4 + 4 */
        ja_e(a, ja_cmp_r(9, 8)); ja_bcond(a, JA_GE, "j11s_rs");
        ja_e(a, ja_mov(9, 8));
        ja_label(a, "j11s_rs");
        ja_e(a, ja_cmp_r(10, 4)); ja_bcond(a, JA_LE, "j11s_re");
        ja_e(a, ja_mov(10, 4));
        ja_label(a, "j11s_re");
        ja_e(a, ja_cmp_r(9, 10)); ja_bcond(a, JA_LT, "j11s_go");
        ja_e(a, JA_RET);
        ja_label(a, "j11s_go");
        ja_e(a, ja_mov(4, 10));                /* x4 = r_end */
        ja_e(a, ja_mov(5, 8));                 /* x5 = first_row */
        ja_e(a, ja_movz(6, 0, 0));             /* x6 = rows_stride */
        ja_e(a, ja_movz(10, 1, 0));            /* x10 = m_tok = 1 */
        ja_b(a, "jc_jtq11_core");

        /* Batched GEMM entry: x0=out, x1=w_ptr, x2=buf, x4=rows, x5=ti, x7=hwcap */
        ja_label(a, "jc_jtq11_gemm_4tile");
        ja_e(a, ja_lsl_i(9, 5, 2));
        ja_e(a, ja_add_i(10, 9, 4));
        ja_e(a, ja_cmp_r(10, 4)); ja_bcond(a, JA_LE, "j11g_re");
        ja_e(a, ja_mov(10, 4));
        ja_label(a, "j11g_re");
        ja_e(a, ja_cmp_r(9, 10)); ja_bcond(a, JA_LT, "j11g_go");
        ja_e(a, JA_RET);
        ja_label(a, "j11g_go");
        ja_e(a, ja_mov(6, 4));                 /* rows_stride */
        ja_e(a, ja_mov(4, 10));                /* r_end */
        ja_e(a, ja_movz(5, 0, 0));             /* first_row = 0 */
        ja_load_u64(a, 11, 0x50000ULL);
        ja_e(a, ja_add_r(11, 2, 11));
        ja_e(a, ja_ldr_o(10, 11, 0));          /* m_tok */
        ja_e(a, ja_add_i_lsl12(3, 2, 8));      /* xsc0 = buf + 0x8000 */

        /* Core: x0=out, x1=w_ptr, x2=act0, x3=xsc0, x4=r_end, x5=first_row, x6=rows_stride, x7=hwcap, x9=r_start, x10=m_tok */
        ja_label(a, "jc_jtq11_core");
        ja_e(a, ja_sub_i(31, 31, 704));
        ja_e(a, ja_stp_x(19, 20, 31, 0));
        ja_e(a, ja_stp_x(21, 22, 31, 16));
        ja_e(a, ja_stp_x(23, 24, 31, 32));
        ja_e(a, ja_stp_x(25, 26, 31, 48));
        ja_e(a, ja_stp_x(27, 30, 31, 64));
        ja_e(a, ja_str_o(29, 31, 80));
        ja_e(a, ja_str_o(0, 31, 368));         /* out */
        ja_e(a, ja_str_o(5, 31, 376));         /* first_row */
        ja_e(a, ja_str_o(6, 31, 384));         /* rows_stride */
        ja_e(a, ja_str_o(4, 31, 392));         /* r_end */
        ja_e(a, ja_str_o(9, 31, 432));         /* r_start */
        ja_e(a, ja_lsr_i(11, 7, 20));
        ja_e(a, ja_and_1(11, 11));
        ja_e(a, ja_str_o(11, 31, 400));        /* has_sdot */
        ja_e(a, ja_str_o(10, 31, 416));        /* m_tok */

        ja_e(a, ja_mov(19, 2));                /* x19 = act0 */
        ja_e(a, ja_mov(21, 3));                /* x21 = xsc0 */
        ja_e(a, ja_ldr_w_o(22, 1, 0x0C));
        ja_e(a, ja_lsr_i(22, 22, 8));          /* x22 = nb = cols_pad / 256 */
        ja_e(a, ja_mov(27, 10));               /* x27 = m_tok */
        ja_e(a, ja_ldr_w_o(12, 1, 0x10));      /* flags */

        {
            static const int8_t T11_2Q[16]      = { -126, -37, 39, 127, 0,0,0,0, 0,0,0,0, 0,0,0,0 };
            static const int8_t T11_V16_EV[16]  = { 3, 61, 120, 8, 51, -33, -49, -106, -120, -50, -100, -26, 3, 67, 56, 127 };
            static const int8_t T11_V16_OD[16]  = { -3, 25, 63, 57, 113, 116, 33, 79, -2, -32, -83, -125, -64, -112, -36, -30 };
            static const int8_t T11_V32_EV[16]  = { 30, 65, 79, 47, 34, 5, 79, 10, 14, -33, -17, -60, -54, -96, -114, -127 };
            static const int8_t T11_V32_OD[16]  = { -9, 0, 36, 67, 30, 17, 101, 66, 117, 78, 42, 40, 122, 73, 17, -45 };
            static const int8_t T13_3Q_S8[16]   = { -127, -80, -45, -15, 15, 45, 80, 127, 0,0,0,0, 0,0,0,0 };
            static const int8_t T13_4Q_S8[16]   = { -127, -97, -76, -59, -45, -31, -19, -6, 6, 19, 31, 45, 59, 76, 97, 127 };
            static const uint8_t T11_SG_SHUF[16]= { 0,0,0,0, 1,1,1,1, 2,2,2,2, 3,3,3,3 };
            static const uint8_t T11_BMSK_LO[16]= { 1,2,4,8, 1,2,4,8, 1,2,4,8, 1,2,4,8 };
            static const uint8_t T11_BMSK_HI[16]= { 16,32,64,128, 16,32,64,128, 16,32,64,128, 16,32,64,128 };

            /* Load pad0 (offset 0x1C) to detect JTQ v13 Lloyd-Max 3Q64/4Q64 (0x56313301u) */
            ja_e(a, ja_ldr_w_o(14, 1, 0x1C));
            ja_load_u64(a, 15, 0x56313301ULL);

            /* Dispatch priority: check V12_3B64 (bit 31) before V10_2Q..6BF (bits 23..28)! */
            ja_e(a, ja_lsr_i(13, 12, 31)); ja_e(a, ja_and_1(13, 13)); ja_cbnz(a, 13, "j11c_k3b_chk");
            ja_e(a, ja_lsr_i(13, 12, 23)); ja_e(a, ja_and_1(13, 13)); ja_cbnz(a, 13, "j11c_k2q");
            ja_e(a, ja_lsr_i(13, 12, 24)); ja_e(a, ja_and_1(13, 13)); ja_cbnz(a, 13, "j11c_k16");
            ja_e(a, ja_lsr_i(13, 12, 25)); ja_e(a, ja_and_1(13, 13)); ja_cbnz(a, 13, "j11c_k32");
            ja_e(a, ja_lsr_i(13, 12, 26)); ja_e(a, ja_and_1(13, 13)); ja_cbnz(a, 13, "j11c_k4b_chk");
            ja_e(a, ja_lsr_i(13, 12, 27)); ja_e(a, ja_and_1(13, 13)); ja_cbnz(a, 13, "j11c_k5b");
            ja_e(a, ja_lsr_i(13, 12, 28)); ja_e(a, ja_and_1(13, 13)); ja_cbnz(a, 13, "j11c_k6b");
            ja_b(a, "j11c_done");

            ja_label(a, "j11c_k3b_chk");
            ja_e(a, ja_cmp_r(14, 15)); ja_bcond(a, JA_EQ, "j11c_k3q");
            ja_b(a, "j11c_k3b");

            ja_label(a, "j11c_k4b_chk");
            ja_e(a, ja_cmp_r(14, 15)); ja_bcond(a, JA_EQ, "j11c_k4q");
            ja_b(a, "j11c_k4b");

            ja_label(a, "j11c_k2q");
            ja_e(a, ja_movz(12, 0, 0)); ja_load_u64(a, 23, 1152ULL);
            jc_v10_load_v16(a, 24, T11_2Q, 96);
            ja_e(a, ja_movi_16b(25, 3));
            { uint32_t ib; float inf = 0.011913386f; memcpy(&ib, &inf, 4); ja_load_u64(a, 10, ib); }
            ja_b(a, "j11c_kset");

            ja_label(a, "j11c_k16");
            ja_e(a, ja_movz(12, 1, 0)); ja_load_u64(a, 23, 1056ULL);
            jc_v10_load_v16(a, 24, T11_V16_EV, 96);
            jc_v10_load_v16(a, 25, T11_V16_OD, 96);
            ja_e(a, ja_movi_16b(26, 0x0F));
            { uint32_t ib; float inf = 0.014936028f; memcpy(&ib, &inf, 4); ja_load_u64(a, 10, ib); }
            ja_b(a, "j11c_kset");

            ja_label(a, "j11c_k32");
            ja_e(a, ja_movz(12, 2, 0)); ja_load_u64(a, 23, 1312ULL);
            jc_v10_load_v16(a, 24, T11_V32_EV, 96);
            jc_v10_load_v16(a, 25, T11_V32_OD, 96);
            ja_e(a, ja_movi_16b(26, 0x0F));
            jc_v10_load_v16(a, 27, T11_SG_SHUF, 96);
            jc_v10_load_v16(a, 28, T11_BMSK_LO, 96);
            jc_v10_load_v16(a, 29, T11_BMSK_HI, 96);
            { uint32_t ib; float inf = 0.018292352f; memcpy(&ib, &inf, 4); ja_load_u64(a, 10, ib); }
            ja_b(a, "j11c_kset");

            ja_label(a, "j11c_k3b");
            ja_e(a, ja_movz(12, 3, 0)); ja_load_u64(a, 23, 1664ULL);
            ja_e(a, ja_movi_16b(24, 4));
            ja_e(a, ja_movi_16b(25, 3));
            ja_load_u64(a, 10, 0x3F800000ULL);
            ja_b(a, "j11c_kset");

            ja_label(a, "j11c_k3q");
            ja_e(a, ja_movz(12, 7, 0)); ja_load_u64(a, 23, 1664ULL);
            jc_v10_load_v16(a, 24, T13_3Q_S8, 96);
            ja_e(a, ja_movi_16b(25, 3));
            ja_e(a, ja_movi_16b(26, 4));
            { uint32_t ib; float inf = 0.016992721f; memcpy(&ib, &inf, 4); ja_load_u64(a, 10, ib); }
            ja_b(a, "j11c_kset");

            ja_label(a, "j11c_k4b");
            ja_e(a, ja_movz(12, 4, 0)); ja_load_u64(a, 23, 2176ULL);
            ja_e(a, ja_movi_16b(24, 8));
            ja_e(a, ja_movi_16b(25, 0x0F));
            ja_load_u64(a, 10, 0x3F800000ULL);
            ja_b(a, "j11c_kset");

            ja_label(a, "j11c_k4q");
            ja_e(a, ja_movz(12, 8, 0)); ja_load_u64(a, 23, 2176ULL);
            jc_v10_load_v16(a, 24, T13_4Q_S8, 96);
            ja_e(a, ja_movi_16b(25, 0x0F));
            { uint32_t ib; float inf = 0.021724321f; memcpy(&ib, &inf, 4); ja_load_u64(a, 10, ib); }
            ja_b(a, "j11c_kset");

            ja_label(a, "j11c_k5b");
            ja_e(a, ja_movz(12, 5, 0)); ja_load_u64(a, 23, 2592ULL);
            ja_e(a, ja_movi_16b(24, 16));
            ja_e(a, ja_movi_16b(25, 0x0F));
            ja_load_u64(a, 10, 0x3F800000ULL);
            ja_b(a, "j11c_kset");

            ja_label(a, "j11c_k6b");
            ja_e(a, ja_movz(12, 6, 0)); ja_load_u64(a, 23, 3104ULL);
            ja_e(a, ja_movi_16b(24, 32));
            ja_e(a, ja_movi_16b(25, 0x0F));
            ja_e(a, ja_movi_16b(26, 0x30));
            ja_load_u64(a, 10, 0x3F800000ULL);

            ja_label(a, "j11c_kset");
            ja_e(a, ja_str_o(12, 31, 408));        /* kind */
            ja_e(a, ja_str_w_o(10, 31, 424));      /* inv_bits */
        }

        /* Compute x20 = blob + rg * nb * blk_sz, x24 = r_sub = (r_start & 12) */
        ja_e(a, ja_ldr_o(9, 31, 432));         /* r_start */
        ja_e(a, ja_lsr_i(11, 9, 4));           /* rg */
        ja_e(a, ja_mul(11, 11, 22));
        ja_e(a, ja_mul(11, 11, 23));
        ja_e(a, ja_add_i(20, 1, 0x28));        /* blob */
        ja_e(a, ja_add_r(20, 20, 11));         /* P_rg */
        ja_e(a, ja_movz(10, 12, 0));
        ja_e(a, ja_and_r(24, 9, 10));          /* x24 = r_sub (0,4,8,12) */

        /* Zero acc_f: m=1 keeps in v6, m>1 clears [sp+112..239] */
        ja_e(a, ja_movi_16b(6, 0));
        ja_e(a, ja_cmp_i(27, 1)); ja_bcond(a, JA_EQ, "j11c_zdone");
        for (int m = 0; m < 8; m++) ja_e(a, ja_str_q(6, 31, (uint32_t)(112 + m * 16)));
        ja_label(a, "j11c_zdone");
        ja_e(a, ja_ldr_o(16, 31, 400));        /* x16 = has_sdot (preserved across m=1 loops!) */
        ja_e(a, ja_movz(25, 0, 0));            /* tp = 0 */

        /* Tile loop (tp = 0 .. nb - 1) */
        ja_label(a, "j11c_tplp");
        ja_e(a, ja_cmp_r(25, 22)); ja_bcond(a, JA_GE, "j11c_store");
        ja_e(a, ja_add_i(10, 25, 1));
        ja_e(a, ja_cmp_r(10, 22)); ja_bcond(a, JA_GE, "j11c_noprfm");
        ja_e(a, ja_add_r(10, 20, 23));
        ja_e(a, 0xF9800000U | (0U << 10) | (10U << 5));
        ja_e(a, 0xF9800000U | (8U << 10) | (10U << 5));
        ja_e(a, 0xF9800000U | (16U << 10) | (10U << 5));
        ja_e(a, 0xF9800000U | (24U << 10) | (10U << 5));
        ja_label(a, "j11c_noprfm");
        /* Zero sum_f for per-tile formats (1=2D16, 2=2D32, 5=5B32, 6=6BF) */
        ja_e(a, ja_ldr_o(12, 31, 408));
        ja_e(a, ja_cmp_i(12, 0)); ja_bcond(a, JA_EQ, "j11c_gstart");
        ja_e(a, ja_cmp_i(12, 3)); ja_bcond(a, JA_EQ, "j11c_gstart");
        ja_e(a, ja_cmp_i(12, 4)); ja_bcond(a, JA_EQ, "j11c_gstart");
        ja_e(a, ja_cmp_i(12, 7)); ja_bcond(a, JA_EQ, "j11c_gstart");
        ja_e(a, ja_cmp_i(12, 8)); ja_bcond(a, JA_EQ, "j11c_gstart");
        ja_e(a, ja_movi_16b(5, 0));
        ja_e(a, ja_cmp_i(27, 1)); ja_bcond(a, JA_EQ, "j11c_gstart");
        for (int m = 0; m < 8; m++) ja_e(a, ja_str_q(5, 31, (uint32_t)(240 + m * 16)));

        ja_label(a, "j11c_gstart");
        ja_e(a, ja_movz(26, 0, 0));            /* g64 = 0..3 */
        ja_label(a, "j11c_glp");
        ja_e(a, ja_cmp_i(26, 4)); ja_bcond(a, JA_GE, "j11c_tpend");
        /* Activation offsets for m=0: gi = tp*4 + g64 */
        ja_e(a, ja_lsl_i(10, 25, 2));
        ja_e(a, ja_add_r(10, 10, 26));         /* gi */
        ja_e(a, ja_lsl_i(14, 10, 6));
        ja_e(a, ja_add_r(14, 19, 14));         /* x14 = act_0 + gi * 64 */
        ja_e(a, ja_lsl_i(15, 10, 2));
        ja_e(a, ja_add_r(15, 21, 15));         /* x15 = xsc_0 + gi * 4 */

        /* Dispatch decode+dot (for m_tok==1 vs m_tok>1 cleanly) */
        ja_e(a, ja_ldr_o(12, 31, 408));        /* kind */
        ja_e(a, ja_cmp_i(27, 1)); ja_bcond(a, JA_GT, "j11m_disp");

        /* ---- FAST M=1 PATH (ZERO STACK TRAFFIC, ZERO ADDV!) ---- */
        ja_e(a, ja_movi_16b(7, 0));            /* v7 = acc_i */
        ja_e(a, ja_cmp_i(12, 0)); ja_bcond(a, JA_EQ, "j11s_2q");
        ja_e(a, ja_cmp_i(12, 1)); ja_bcond(a, JA_EQ, "j11s_2d16");
        ja_e(a, ja_cmp_i(12, 2)); ja_bcond(a, JA_EQ, "j11s_2d32");
        ja_e(a, ja_cmp_i(12, 3)); ja_bcond(a, JA_EQ, "j11s_3b64");
        ja_e(a, ja_cmp_i(12, 4)); ja_bcond(a, JA_EQ, "j11s_4b64");
        ja_e(a, ja_cmp_i(12, 5)); ja_bcond(a, JA_EQ, "j11s_5b32");
        ja_e(a, ja_cmp_i(12, 7)); ja_bcond(a, JA_EQ, "j11s_3q64");
        ja_e(a, ja_cmp_i(12, 8)); ja_bcond(a, JA_EQ, "j11s_4q64");
        ja_b(a, "j11s_6bf");

        {
            int did = 0;

            /* 2Q m=1 */
            ja_label(a, "j11s_2q");
            ja_e(a, ja_lsl_i(9, 26, 8)); ja_e(a, ja_add_r(9, 20, 9));
            ja_e(a, ja_lsl_i(10, 24, 2)); ja_e(a, ja_add_r(9, 9, 10));
            for (int cg = 0; cg < 4; cg++) {
                ja_e(a, ja_ldr_q(0, 9, (uint32_t)(cg * 64)));
                for (int qt = 0; qt < 4; qt++) {
                    if (qt == 0) ja_e(a, ja_and_16b(1, 0, 25));
                    else if (qt < 3) { ja_e(a, ja_ushr_16b(1, 0, qt * 2)); ja_e(a, ja_and_16b(1, 1, 25)); }
                    else ja_e(a, ja_ushr_16b(1, 0, 6));
                    ja_e(a, ja_tbl_16b(1, 24, 1));
                    ja_e(a, ja_ldr_w_o(12, 14, (uint32_t)((cg * 4 + qt) * 4)));
                    ja_e(a, ja_dup_4s_w(20, 12));
                    jc_v11_emit_dot16(a, 16, 7, 1, 20, 21, 22, did++);
                }
            }
            ja_e(a, ja_add_i(10, 20, 1024));
            ja_e(a, ja_lsl_i(11, 26, 5)); ja_e(a, ja_add_r(10, 10, 11));
            ja_e(a, ja_lsl_i(11, 24, 1)); ja_e(a, ja_add_r(10, 10, 11));
            ja_b(a, "j11s_g_scale_perg");

            /* 2D16 m=1 */
            ja_label(a, "j11s_2d16");
            ja_e(a, ja_lsl_i(9, 26, 8)); ja_e(a, ja_add_r(9, 20, 9));
            ja_e(a, ja_lsl_i(10, 24, 2)); ja_e(a, ja_add_r(9, 9, 10));
            for (int sub = 0; sub < 4; sub++) {
                ja_e(a, ja_ldr_q(0, 9, (uint32_t)(sub * 64)));
                ja_e(a, ja_and_16b(1, 0, 26));
                ja_e(a, ja_ushr_16b(2, 0, 4));
                ja_e(a, ja_tbl_16b(3, 24, 1));
                ja_e(a, ja_ldr_w_o(12, 14, (uint32_t)(sub * 16 + 0)));
                ja_e(a, ja_dup_4s_w(20, 12));
                jc_v11_emit_dot16(a, 16, 7, 3, 20, 21, 22, did++);
                ja_e(a, ja_tbl_16b(3, 25, 1));
                ja_e(a, ja_ldr_w_o(12, 14, (uint32_t)(sub * 16 + 4)));
                ja_e(a, ja_dup_4s_w(20, 12));
                jc_v11_emit_dot16(a, 16, 7, 3, 20, 21, 22, did++);
                ja_e(a, ja_tbl_16b(3, 24, 2));
                ja_e(a, ja_ldr_w_o(12, 14, (uint32_t)(sub * 16 + 8)));
                ja_e(a, ja_dup_4s_w(20, 12));
                jc_v11_emit_dot16(a, 16, 7, 3, 20, 21, 22, did++);
                ja_e(a, ja_tbl_16b(3, 25, 2));
                ja_e(a, ja_ldr_w_o(12, 14, (uint32_t)(sub * 16 + 12)));
                ja_e(a, ja_dup_4s_w(20, 12));
                jc_v11_emit_dot16(a, 16, 7, 3, 20, 21, 22, did++);
            }
            ja_b(a, "j11s_g_scale_perb");

            /* 2D32 m=1 */
            ja_label(a, "j11s_2d32");
            ja_e(a, ja_lsl_i(9, 26, 8)); ja_e(a, ja_add_r(9, 20, 9));
            ja_e(a, ja_lsl_i(10, 24, 2)); ja_e(a, ja_add_r(9, 9, 10));
            ja_e(a, ja_add_i(10, 20, 1024));
            ja_e(a, ja_lsl_i(11, 26, 6)); ja_e(a, ja_add_r(10, 10, 11));
            ja_e(a, ja_add_r(10, 10, 24));
            for (int sub = 0; sub < 4; sub++) {
                ja_e(a, ja_ldr_w_o(11, 10, (uint32_t)(sub * 16)));
                ja_e(a, ja_fmov_sw(1, 11));
                ja_e(a, ja_tbl_16b(1, 1, 27));
                ja_e(a, ja_cmtst_16b(17, 1, 28)); /* ml */
                ja_e(a, ja_cmtst_16b(18, 1, 29)); /* mh */
                ja_e(a, ja_ldr_q(0, 9, (uint32_t)(sub * 64)));
                ja_e(a, ja_and_16b(19, 0, 26));
                ja_e(a, ja_tbl_16b(2, 24, 19)); ja_e(a, ja_eor_16b(2, 2, 17)); ja_e(a, ja_sub_16b(2, 2, 17));
                ja_e(a, ja_ldr_w_o(12, 14, (uint32_t)(sub * 16 + 0)));
                ja_e(a, ja_dup_4s_w(20, 12));
                jc_v11_emit_dot16(a, 16, 7, 2, 20, 21, 22, did++);
                ja_e(a, ja_tbl_16b(2, 25, 19)); ja_e(a, ja_eor_16b(2, 2, 17)); ja_e(a, ja_sub_16b(2, 2, 17));
                ja_e(a, ja_ldr_w_o(12, 14, (uint32_t)(sub * 16 + 4)));
                ja_e(a, ja_dup_4s_w(20, 12));
                jc_v11_emit_dot16(a, 16, 7, 2, 20, 21, 22, did++);
                ja_e(a, ja_ushr_16b(19, 0, 4));
                ja_e(a, ja_tbl_16b(2, 24, 19)); ja_e(a, ja_eor_16b(2, 2, 18)); ja_e(a, ja_sub_16b(2, 2, 18));
                ja_e(a, ja_ldr_w_o(12, 14, (uint32_t)(sub * 16 + 8)));
                ja_e(a, ja_dup_4s_w(20, 12));
                jc_v11_emit_dot16(a, 16, 7, 2, 20, 21, 22, did++);
                ja_e(a, ja_tbl_16b(2, 25, 19)); ja_e(a, ja_eor_16b(2, 2, 18)); ja_e(a, ja_sub_16b(2, 2, 18));
                ja_e(a, ja_ldr_w_o(12, 14, (uint32_t)(sub * 16 + 12)));
                ja_e(a, ja_dup_4s_w(20, 12));
                jc_v11_emit_dot16(a, 16, 7, 2, 20, 21, 22, did++);
            }
            ja_b(a, "j11s_g_scale_perb");

            /* 3B64 m=1 */
            ja_label(a, "j11s_3b64");
            ja_e(a, ja_lsl_i(9, 26, 8)); ja_e(a, ja_add_r(9, 20, 9));
            ja_e(a, ja_lsl_i(10, 24, 2)); ja_e(a, ja_add_r(9, 9, 10));
            ja_e(a, ja_add_i(10, 20, 1024));
            ja_e(a, ja_lsl_i(11, 26, 7)); ja_e(a, ja_add_r(10, 10, 11));
            ja_e(a, ja_lsl_i(11, 24, 2)); ja_e(a, ja_add_r(10, 10, 11));
            for (int hh = 0; hh < 2; hh++) {
                ja_e(a, ja_ldr_q(16, 10, (uint32_t)(hh * 64)));
                for (int sub = 0; sub < 2; sub++) {
                    int cg = hh * 2 + sub;
                    ja_e(a, ja_ldr_q(0, 9, (uint32_t)(cg * 64)));
                    for (int qt = 0; qt < 4; qt++) {
                        int q = sub * 4 + qt;
                        if (qt == 0) ja_e(a, ja_and_16b(1, 0, 25));
                        else { ja_e(a, ja_ushr_16b(1, 0, qt * 2)); ja_e(a, ja_and_16b(1, 1, 25)); }
                        if (q < 2) ja_e(a, ja_shl_16b(2, 16, 2 - q));
                        else if (q == 2) ja_e(a, ja_mov16b(2, 16));
                        else ja_e(a, ja_ushr_16b(2, 16, q - 2));
                        ja_e(a, ja_and_16b(2, 2, 24));
                        ja_e(a, ja_orr_16b(1, 1, 2));
                        ja_e(a, ja_sub_16b(1, 1, 24));
                        ja_e(a, ja_ldr_w_o(12, 14, (uint32_t)((hh * 8 + q) * 4)));
                        ja_e(a, ja_dup_4s_w(20, 12));
                        jc_v11_emit_dot16(a, 16, 7, 1, 20, 21, 22, did++);
                    }
                }
            }
            ja_e(a, ja_add_i(10, 20, 1536));
            ja_e(a, ja_lsl_i(11, 26, 5)); ja_e(a, ja_add_r(10, 10, 11));
            ja_e(a, ja_lsl_i(11, 24, 1)); ja_e(a, ja_add_r(10, 10, 11));
            ja_b(a, "j11s_g_scale_perg");

            /* 3Q64 m=1 (V13 N(0,1) Lloyd-Max TBL.16B, zero bias sub!) */
            ja_label(a, "j11s_3q64");
            ja_e(a, ja_lsl_i(9, 26, 8)); ja_e(a, ja_add_r(9, 20, 9));
            ja_e(a, ja_lsl_i(10, 24, 2)); ja_e(a, ja_add_r(9, 9, 10));
            ja_e(a, ja_add_i(10, 20, 1024));
            ja_e(a, ja_lsl_i(11, 26, 7)); ja_e(a, ja_add_r(10, 10, 11));
            ja_e(a, ja_lsl_i(11, 24, 2)); ja_e(a, ja_add_r(10, 10, 11));
            for (int hh = 0; hh < 2; hh++) {
                ja_e(a, ja_ldr_q(16, 10, (uint32_t)(hh * 64)));
                for (int sub = 0; sub < 2; sub++) {
                    int cg = hh * 2 + sub;
                    ja_e(a, ja_ldr_q(0, 9, (uint32_t)(cg * 64)));
                    for (int qt = 0; qt < 4; qt++) {
                        int q = sub * 4 + qt;
                        if (qt == 0) ja_e(a, ja_and_16b(1, 0, 25));
                        else { ja_e(a, ja_ushr_16b(1, 0, qt * 2)); ja_e(a, ja_and_16b(1, 1, 25)); }
                        if (q < 2) ja_e(a, ja_shl_16b(2, 16, 2 - q));
                        else if (q == 2) ja_e(a, ja_mov16b(2, 16));
                        else ja_e(a, ja_ushr_16b(2, 16, q - 2));
                        ja_e(a, ja_and_16b(2, 2, 26));
                        ja_e(a, ja_orr_16b(1, 1, 2));
                        ja_e(a, ja_tbl_16b(1, 24, 1));
                        ja_e(a, ja_ldr_w_o(12, 14, (uint32_t)((hh * 8 + q) * 4)));
                        ja_e(a, ja_dup_4s_w(20, 12));
                        jc_v11_emit_dot16(a, 16, 7, 1, 20, 21, 22, did++);
                    }
                }
            }
            ja_e(a, ja_add_i(10, 20, 1536));
            ja_e(a, ja_lsl_i(11, 26, 5)); ja_e(a, ja_add_r(10, 10, 11));
            ja_e(a, ja_lsl_i(11, 24, 1)); ja_e(a, ja_add_r(10, 10, 11));
            ja_b(a, "j11s_g_scale_perg");

            /* 4B64 m=1 */
            ja_label(a, "j11s_4b64");
            ja_e(a, ja_lsl_i(9, 26, 9)); ja_e(a, ja_add_r(9, 20, 9));
            ja_e(a, ja_lsl_i(10, 24, 2)); ja_e(a, ja_add_r(9, 9, 10));
            for (int p = 0; p < 8; p++) {
                ja_e(a, ja_ldr_q(0, 9, (uint32_t)(p * 64)));
                ja_e(a, ja_and_16b(1, 0, 25)); ja_e(a, ja_sub_16b(1, 1, 24));
                ja_e(a, ja_ldr_w_o(12, 14, (uint32_t)((p * 2 + 0) * 4)));
                ja_e(a, ja_dup_4s_w(20, 12));
                jc_v11_emit_dot16(a, 16, 7, 1, 20, 21, 22, did++);
                ja_e(a, ja_ushr_16b(1, 0, 4)); ja_e(a, ja_sub_16b(1, 1, 24));
                ja_e(a, ja_ldr_w_o(12, 14, (uint32_t)((p * 2 + 1) * 4)));
                ja_e(a, ja_dup_4s_w(20, 12));
                jc_v11_emit_dot16(a, 16, 7, 1, 20, 21, 22, did++);
            }
            ja_e(a, ja_add_i(10, 20, 2048));
            ja_e(a, ja_lsl_i(11, 26, 5)); ja_e(a, ja_add_r(10, 10, 11));
            ja_e(a, ja_lsl_i(11, 24, 1)); ja_e(a, ja_add_r(10, 10, 11));
            ja_b(a, "j11s_g_scale_perg");

            /* 4Q64 m=1 (V13 N(0,1) Lloyd-Max TBL.16B, zero bias sub!) */
            ja_label(a, "j11s_4q64");
            ja_e(a, ja_lsl_i(9, 26, 9)); ja_e(a, ja_add_r(9, 20, 9));
            ja_e(a, ja_lsl_i(10, 24, 2)); ja_e(a, ja_add_r(9, 9, 10));
            for (int p = 0; p < 8; p++) {
                ja_e(a, ja_ldr_q(0, 9, (uint32_t)(p * 64)));
                ja_e(a, ja_and_16b(1, 0, 25)); ja_e(a, ja_tbl_16b(1, 24, 1));
                ja_e(a, ja_ldr_w_o(12, 14, (uint32_t)((p * 2 + 0) * 4)));
                ja_e(a, ja_dup_4s_w(20, 12));
                jc_v11_emit_dot16(a, 16, 7, 1, 20, 21, 22, did++);
                ja_e(a, ja_ushr_16b(1, 0, 4)); ja_e(a, ja_tbl_16b(1, 24, 1));
                ja_e(a, ja_ldr_w_o(12, 14, (uint32_t)((p * 2 + 1) * 4)));
                ja_e(a, ja_dup_4s_w(20, 12));
                jc_v11_emit_dot16(a, 16, 7, 1, 20, 21, 22, did++);
            }
            ja_e(a, ja_add_i(10, 20, 2048));
            ja_e(a, ja_lsl_i(11, 26, 5)); ja_e(a, ja_add_r(10, 10, 11));
            ja_e(a, ja_lsl_i(11, 24, 1)); ja_e(a, ja_add_r(10, 10, 11));
            ja_b(a, "j11s_g_scale_perg");

            /* 5B32 m=1 */
            ja_label(a, "j11s_5b32");
            ja_e(a, ja_lsl_i(9, 26, 9)); ja_e(a, ja_add_r(9, 20, 9));
            ja_e(a, ja_lsl_i(10, 24, 2)); ja_e(a, ja_add_r(9, 9, 10));
            ja_e(a, ja_add_i(10, 20, 2048));
            ja_e(a, ja_lsl_i(11, 26, 7)); ja_e(a, ja_add_r(10, 10, 11));
            ja_e(a, ja_lsl_i(11, 24, 2)); ja_e(a, ja_add_r(10, 10, 11));
            for (int hh = 0; hh < 2; hh++) {
                ja_e(a, ja_ldr_q(16, 10, (uint32_t)(hh * 64)));
                for (int sub = 0; sub < 4; sub++) {
                    int p = hh * 4 + sub;
                    int q0 = sub * 2, q1 = sub * 2 + 1;
                    ja_e(a, ja_ldr_q(0, 9, (uint32_t)(p * 64)));
                    ja_e(a, ja_and_16b(1, 0, 25));
                    if (q0 < 4) ja_e(a, ja_shl_16b(2, 16, 4 - q0));
                    else if (q0 == 4) ja_e(a, ja_mov16b(2, 16));
                    else ja_e(a, ja_ushr_16b(2, 16, q0 - 4));
                    ja_e(a, ja_and_16b(2, 2, 24));
                    ja_e(a, ja_orr_16b(1, 1, 2));
                    ja_e(a, ja_sub_16b(1, 1, 24));
                    ja_e(a, ja_ldr_w_o(12, 14, (uint32_t)((p * 2 + 0) * 4)));
                    ja_e(a, ja_dup_4s_w(20, 12));
                    jc_v11_emit_dot16(a, 16, 7, 1, 20, 21, 22, did++);

                    ja_e(a, ja_ushr_16b(1, 0, 4));
                    if (q1 < 4) ja_e(a, ja_shl_16b(2, 16, 4 - q1));
                    else ja_e(a, ja_ushr_16b(2, 16, q1 - 4));
                    ja_e(a, ja_and_16b(2, 2, 24));
                    ja_e(a, ja_orr_16b(1, 1, 2));
                    ja_e(a, ja_sub_16b(1, 1, 24));
                    ja_e(a, ja_ldr_w_o(12, 14, (uint32_t)((p * 2 + 1) * 4)));
                    ja_e(a, ja_dup_4s_w(20, 12));
                    jc_v11_emit_dot16(a, 16, 7, 1, 20, 21, 22, did++);
                }
            }
            ja_b(a, "j11s_g_scale_perb");

            /* 6BF m=1 */
            ja_label(a, "j11s_6bf");
            ja_e(a, ja_lsl_i(9, 26, 9)); ja_e(a, ja_add_r(9, 20, 9));
            ja_e(a, ja_lsl_i(10, 24, 2)); ja_e(a, ja_add_r(9, 9, 10));
            ja_e(a, ja_add_i(10, 20, 2048));
            ja_e(a, ja_lsl_i(11, 26, 8)); ja_e(a, ja_add_r(10, 10, 11));
            ja_e(a, ja_lsl_i(11, 24, 2)); ja_e(a, ja_add_r(10, 10, 11));
            for (int cg = 0; cg < 4; cg++) {
                ja_e(a, ja_ldr_q(16, 10, (uint32_t)(cg * 64)));
                for (int sub = 0; sub < 2; sub++) {
                    int p = cg * 2 + sub;
                    ja_e(a, ja_ldr_q(0, 9, (uint32_t)(p * 64)));
                    ja_e(a, ja_and_16b(1, 0, 25));
                    if (sub == 0) ja_e(a, ja_shl_16b(2, 16, 4));
                    else ja_e(a, ja_mov16b(2, 16));
                    ja_e(a, ja_and_16b(2, 2, 26));
                    ja_e(a, ja_orr_16b(1, 1, 2));
                    ja_e(a, ja_sub_16b(1, 1, 24));
                    ja_e(a, ja_ldr_w_o(12, 14, (uint32_t)((p * 2 + 0) * 4)));
                    ja_e(a, ja_dup_4s_w(20, 12));
                    jc_v11_emit_dot16(a, 16, 7, 1, 20, 21, 22, did++);

                    ja_e(a, ja_ushr_16b(1, 0, 4));
                    if (sub == 0) ja_e(a, ja_shl_16b(2, 16, 2));
                    else ja_e(a, ja_ushr_16b(2, 16, 2));
                    ja_e(a, ja_and_16b(2, 2, 26));
                    ja_e(a, ja_orr_16b(1, 1, 2));
                    ja_e(a, ja_sub_16b(1, 1, 24));
                    ja_e(a, ja_ldr_w_o(12, 14, (uint32_t)((p * 2 + 1) * 4)));
                    ja_e(a, ja_dup_4s_w(20, 12));
                    jc_v11_emit_dot16(a, 16, 7, 1, 20, 21, 22, did++);
                }
            }

            /* g64 scale & accumulate (m == 1) */
            ja_label(a, "j11s_g_scale_perb");
            ja_e(a, ja_scvtf_4s(7, 7));
            ja_e(a, ja_ldr_s_o(0, 15, 0));
            ja_e(a, ja_dup_4s_s0(0, 0));
            ja_e(a, ja_fmla_4s(5, 7, 0));
            ja_b(a, "j11c_gnxt");

            ja_label(a, "j11s_g_scale_perg"); /* x10 = ptr to 4x FP16 scales */
            ja_e(a, ja_ldr_d_o(1, 10, 0));
            ja_e(a, ja_fcvtl_4s(1, 1));
            ja_e(a, ja_ldr_w_o(11, 31, 424));
            ja_e(a, ja_dup_4s_w(2, 11));
            ja_e(a, ja_fmul_4s(1, 1, 2));
            ja_e(a, ja_ldr_s_o(0, 15, 0));
            ja_e(a, ja_dup_4s_s0(0, 0));
            ja_e(a, ja_fmul_4s(0, 0, 1));
            ja_e(a, ja_scvtf_4s(7, 7));
            ja_e(a, ja_fmla_4s(6, 7, 0));
            ja_b(a, "j11c_gnxt");

            /* ---- BATCHED M > 1 PATH (decode 16 quads ONCE into sp+448..703, reuse m_tok times!) ---- */
            ja_label(a, "j11m_disp");
            ja_e(a, ja_cmp_i(12, 0)); ja_bcond(a, JA_EQ, "j11m_2q");
            ja_e(a, ja_cmp_i(12, 1)); ja_bcond(a, JA_EQ, "j11m_2d16");
            ja_e(a, ja_cmp_i(12, 2)); ja_bcond(a, JA_EQ, "j11m_2d32");
            ja_e(a, ja_cmp_i(12, 3)); ja_bcond(a, JA_EQ, "j11m_3b64");
            ja_e(a, ja_cmp_i(12, 4)); ja_bcond(a, JA_EQ, "j11m_4b64");
            ja_e(a, ja_cmp_i(12, 5)); ja_bcond(a, JA_EQ, "j11m_5b32");
            ja_e(a, ja_cmp_i(12, 7)); ja_bcond(a, JA_EQ, "j11m_3q64");
            ja_e(a, ja_cmp_i(12, 8)); ja_bcond(a, JA_EQ, "j11m_4q64");
            ja_b(a, "j11m_6bf");

            /* 2Q decode-once */
            ja_label(a, "j11m_2q");
            ja_e(a, ja_lsl_i(9, 26, 8)); ja_e(a, ja_add_r(9, 20, 9));
            ja_e(a, ja_lsl_i(10, 24, 2)); ja_e(a, ja_add_r(9, 9, 10));
            for (int cg = 0; cg < 4; cg++) {
                ja_e(a, ja_ldr_q(0, 9, (uint32_t)(cg * 64)));
                for (int qt = 0; qt < 4; qt++) {
                    if (qt == 0) ja_e(a, ja_and_16b(1, 0, 25));
                    else if (qt < 3) { ja_e(a, ja_ushr_16b(1, 0, qt * 2)); ja_e(a, ja_and_16b(1, 1, 25)); }
                    else ja_e(a, ja_ushr_16b(1, 0, 6));
                    ja_e(a, ja_tbl_16b(1, 24, 1));
                    ja_e(a, ja_str_q(1, 31, (uint32_t)(448 + (cg * 4 + qt) * 16)));
                }
            }
            ja_e(a, ja_add_i(10, 20, 1024));
            ja_e(a, ja_lsl_i(11, 26, 5)); ja_e(a, ja_add_r(10, 10, 11));
            ja_e(a, ja_lsl_i(11, 24, 1)); ja_e(a, ja_add_r(10, 10, 11));
            ja_b(a, "j11m_exec_perg");

            /* 2D16 decode-once */
            ja_label(a, "j11m_2d16");
            ja_e(a, ja_lsl_i(9, 26, 8)); ja_e(a, ja_add_r(9, 20, 9));
            ja_e(a, ja_lsl_i(10, 24, 2)); ja_e(a, ja_add_r(9, 9, 10));
            for (int sub = 0; sub < 4; sub++) {
                ja_e(a, ja_ldr_q(0, 9, (uint32_t)(sub * 64)));
                ja_e(a, ja_and_16b(1, 0, 26));
                ja_e(a, ja_ushr_16b(2, 0, 4));
                ja_e(a, ja_tbl_16b(3, 24, 1)); ja_e(a, ja_str_q(3, 31, (uint32_t)(448 + (sub * 4 + 0) * 16)));
                ja_e(a, ja_tbl_16b(3, 25, 1)); ja_e(a, ja_str_q(3, 31, (uint32_t)(448 + (sub * 4 + 1) * 16)));
                ja_e(a, ja_tbl_16b(3, 24, 2)); ja_e(a, ja_str_q(3, 31, (uint32_t)(448 + (sub * 4 + 2) * 16)));
                ja_e(a, ja_tbl_16b(3, 25, 2)); ja_e(a, ja_str_q(3, 31, (uint32_t)(448 + (sub * 4 + 3) * 16)));
            }
            ja_b(a, "j11m_exec_perb");

            /* 2D32 decode-once */
            ja_label(a, "j11m_2d32");
            ja_e(a, ja_lsl_i(9, 26, 8)); ja_e(a, ja_add_r(9, 20, 9));
            ja_e(a, ja_lsl_i(10, 24, 2)); ja_e(a, ja_add_r(9, 9, 10));
            ja_e(a, ja_add_i(10, 20, 1024));
            ja_e(a, ja_lsl_i(11, 26, 6)); ja_e(a, ja_add_r(10, 10, 11));
            ja_e(a, ja_add_r(10, 10, 24));
            for (int sub = 0; sub < 4; sub++) {
                ja_e(a, ja_ldr_w_o(11, 10, (uint32_t)(sub * 16)));
                ja_e(a, ja_fmov_sw(1, 11));
                ja_e(a, ja_tbl_16b(1, 1, 27));
                ja_e(a, ja_cmtst_16b(17, 1, 28));
                ja_e(a, ja_cmtst_16b(18, 1, 29));
                ja_e(a, ja_ldr_q(0, 9, (uint32_t)(sub * 64)));
                ja_e(a, ja_and_16b(19, 0, 26));
                ja_e(a, ja_tbl_16b(2, 24, 19)); ja_e(a, ja_eor_16b(2, 2, 17)); ja_e(a, ja_sub_16b(2, 2, 17));
                ja_e(a, ja_str_q(2, 31, (uint32_t)(448 + (sub * 4 + 0) * 16)));
                ja_e(a, ja_tbl_16b(2, 25, 19)); ja_e(a, ja_eor_16b(2, 2, 17)); ja_e(a, ja_sub_16b(2, 2, 17));
                ja_e(a, ja_str_q(2, 31, (uint32_t)(448 + (sub * 4 + 1) * 16)));
                ja_e(a, ja_ushr_16b(19, 0, 4));
                ja_e(a, ja_tbl_16b(2, 24, 19)); ja_e(a, ja_eor_16b(2, 2, 18)); ja_e(a, ja_sub_16b(2, 2, 18));
                ja_e(a, ja_str_q(2, 31, (uint32_t)(448 + (sub * 4 + 2) * 16)));
                ja_e(a, ja_tbl_16b(2, 25, 19)); ja_e(a, ja_eor_16b(2, 2, 18)); ja_e(a, ja_sub_16b(2, 2, 18));
                ja_e(a, ja_str_q(2, 31, (uint32_t)(448 + (sub * 4 + 3) * 16)));
            }
            ja_b(a, "j11m_exec_perb");

            /* 3B64 decode-once */
            ja_label(a, "j11m_3b64");
            ja_e(a, ja_lsl_i(9, 26, 8)); ja_e(a, ja_add_r(9, 20, 9));
            ja_e(a, ja_lsl_i(10, 24, 2)); ja_e(a, ja_add_r(9, 9, 10));
            ja_e(a, ja_add_i(10, 20, 1024));
            ja_e(a, ja_lsl_i(11, 26, 7)); ja_e(a, ja_add_r(10, 10, 11));
            ja_e(a, ja_lsl_i(11, 24, 2)); ja_e(a, ja_add_r(10, 10, 11));
            for (int hh = 0; hh < 2; hh++) {
                ja_e(a, ja_ldr_q(16, 10, (uint32_t)(hh * 64)));
                for (int sub = 0; sub < 2; sub++) {
                    int cg = hh * 2 + sub;
                    ja_e(a, ja_ldr_q(0, 9, (uint32_t)(cg * 64)));
                    for (int qt = 0; qt < 4; qt++) {
                        int q = sub * 4 + qt;
                        if (qt == 0) ja_e(a, ja_and_16b(1, 0, 25));
                        else { ja_e(a, ja_ushr_16b(1, 0, qt * 2)); ja_e(a, ja_and_16b(1, 1, 25)); }
                        if (q < 2) ja_e(a, ja_shl_16b(2, 16, 2 - q));
                        else if (q == 2) ja_e(a, ja_mov16b(2, 16));
                        else ja_e(a, ja_ushr_16b(2, 16, q - 2));
                        ja_e(a, ja_and_16b(2, 2, 24));
                        ja_e(a, ja_orr_16b(1, 1, 2));
                        ja_e(a, ja_sub_16b(1, 1, 24));
                        ja_e(a, ja_str_q(1, 31, (uint32_t)(448 + (hh * 8 + q) * 16)));
                    }
                }
            }
            ja_e(a, ja_add_i(10, 20, 1536));
            ja_e(a, ja_lsl_i(11, 26, 5)); ja_e(a, ja_add_r(10, 10, 11));
            ja_e(a, ja_lsl_i(11, 24, 1)); ja_e(a, ja_add_r(10, 10, 11));
            ja_b(a, "j11m_exec_perg");

            /* 3Q64 decode-once */
            ja_label(a, "j11m_3q64");
            ja_e(a, ja_lsl_i(9, 26, 8)); ja_e(a, ja_add_r(9, 20, 9));
            ja_e(a, ja_lsl_i(10, 24, 2)); ja_e(a, ja_add_r(9, 9, 10));
            ja_e(a, ja_add_i(10, 20, 1024));
            ja_e(a, ja_lsl_i(11, 26, 7)); ja_e(a, ja_add_r(10, 10, 11));
            ja_e(a, ja_lsl_i(11, 24, 2)); ja_e(a, ja_add_r(10, 10, 11));
            for (int hh = 0; hh < 2; hh++) {
                ja_e(a, ja_ldr_q(16, 10, (uint32_t)(hh * 64)));
                for (int sub = 0; sub < 2; sub++) {
                    int cg = hh * 2 + sub;
                    ja_e(a, ja_ldr_q(0, 9, (uint32_t)(cg * 64)));
                    for (int qt = 0; qt < 4; qt++) {
                        int q = sub * 4 + qt;
                        if (qt == 0) ja_e(a, ja_and_16b(1, 0, 25));
                        else { ja_e(a, ja_ushr_16b(1, 0, qt * 2)); ja_e(a, ja_and_16b(1, 1, 25)); }
                        if (q < 2) ja_e(a, ja_shl_16b(2, 16, 2 - q));
                        else if (q == 2) ja_e(a, ja_mov16b(2, 16));
                        else ja_e(a, ja_ushr_16b(2, 16, q - 2));
                        ja_e(a, ja_and_16b(2, 2, 26));
                        ja_e(a, ja_orr_16b(1, 1, 2));
                        ja_e(a, ja_tbl_16b(1, 24, 1));
                        ja_e(a, ja_str_q(1, 31, (uint32_t)(448 + (hh * 8 + q) * 16)));
                    }
                }
            }
            ja_e(a, ja_add_i(10, 20, 1536));
            ja_e(a, ja_lsl_i(11, 26, 5)); ja_e(a, ja_add_r(10, 10, 11));
            ja_e(a, ja_lsl_i(11, 24, 1)); ja_e(a, ja_add_r(10, 10, 11));
            ja_b(a, "j11m_exec_perg");

            /* 4B64 decode-once */
            ja_label(a, "j11m_4b64");
            ja_e(a, ja_lsl_i(9, 26, 9)); ja_e(a, ja_add_r(9, 20, 9));
            ja_e(a, ja_lsl_i(10, 24, 2)); ja_e(a, ja_add_r(9, 9, 10));
            for (int p = 0; p < 8; p++) {
                ja_e(a, ja_ldr_q(0, 9, (uint32_t)(p * 64)));
                ja_e(a, ja_and_16b(1, 0, 25)); ja_e(a, ja_sub_16b(1, 1, 24));
                ja_e(a, ja_str_q(1, 31, (uint32_t)(448 + (p * 2 + 0) * 16)));
                ja_e(a, ja_ushr_16b(1, 0, 4)); ja_e(a, ja_sub_16b(1, 1, 24));
                ja_e(a, ja_str_q(1, 31, (uint32_t)(448 + (p * 2 + 1) * 16)));
            }
            ja_e(a, ja_add_i(10, 20, 2048));
            ja_e(a, ja_lsl_i(11, 26, 5)); ja_e(a, ja_add_r(10, 10, 11));
            ja_e(a, ja_lsl_i(11, 24, 1)); ja_e(a, ja_add_r(10, 10, 11));
            ja_b(a, "j11m_exec_perg");

            /* 4Q64 decode-once */
            ja_label(a, "j11m_4q64");
            ja_e(a, ja_lsl_i(9, 26, 9)); ja_e(a, ja_add_r(9, 20, 9));
            ja_e(a, ja_lsl_i(10, 24, 2)); ja_e(a, ja_add_r(9, 9, 10));
            for (int p = 0; p < 8; p++) {
                ja_e(a, ja_ldr_q(0, 9, (uint32_t)(p * 64)));
                ja_e(a, ja_and_16b(1, 0, 25)); ja_e(a, ja_tbl_16b(1, 24, 1));
                ja_e(a, ja_str_q(1, 31, (uint32_t)(448 + (p * 2 + 0) * 16)));
                ja_e(a, ja_ushr_16b(1, 0, 4)); ja_e(a, ja_tbl_16b(1, 24, 1));
                ja_e(a, ja_str_q(1, 31, (uint32_t)(448 + (p * 2 + 1) * 16)));
            }
            ja_e(a, ja_add_i(10, 20, 2048));
            ja_e(a, ja_lsl_i(11, 26, 5)); ja_e(a, ja_add_r(10, 10, 11));
            ja_e(a, ja_lsl_i(11, 24, 1)); ja_e(a, ja_add_r(10, 10, 11));
            ja_b(a, "j11m_exec_perg");

            /* 5B32 decode-once */
            ja_label(a, "j11m_5b32");
            ja_e(a, ja_lsl_i(9, 26, 9)); ja_e(a, ja_add_r(9, 20, 9));
            ja_e(a, ja_lsl_i(10, 24, 2)); ja_e(a, ja_add_r(9, 9, 10));
            ja_e(a, ja_add_i(10, 20, 2048));
            ja_e(a, ja_lsl_i(11, 26, 7)); ja_e(a, ja_add_r(10, 10, 11));
            ja_e(a, ja_lsl_i(11, 24, 2)); ja_e(a, ja_add_r(10, 10, 11));
            for (int hh = 0; hh < 2; hh++) {
                ja_e(a, ja_ldr_q(16, 10, (uint32_t)(hh * 64)));
                for (int sub = 0; sub < 4; sub++) {
                    int p = hh * 4 + sub;
                    int q0 = sub * 2, q1 = sub * 2 + 1;
                    ja_e(a, ja_ldr_q(0, 9, (uint32_t)(p * 64)));
                    ja_e(a, ja_and_16b(1, 0, 25));
                    if (q0 < 4) ja_e(a, ja_shl_16b(2, 16, 4 - q0));
                    else if (q0 == 4) ja_e(a, ja_mov16b(2, 16));
                    else ja_e(a, ja_ushr_16b(2, 16, q0 - 4));
                    ja_e(a, ja_and_16b(2, 2, 24)); ja_e(a, ja_orr_16b(1, 1, 2)); ja_e(a, ja_sub_16b(1, 1, 24));
                    ja_e(a, ja_str_q(1, 31, (uint32_t)(448 + (p * 2 + 0) * 16)));
                    ja_e(a, ja_ushr_16b(1, 0, 4));
                    if (q1 < 4) ja_e(a, ja_shl_16b(2, 16, 4 - q1));
                    else ja_e(a, ja_ushr_16b(2, 16, q1 - 4));
                    ja_e(a, ja_and_16b(2, 2, 24)); ja_e(a, ja_orr_16b(1, 1, 2)); ja_e(a, ja_sub_16b(1, 1, 24));
                    ja_e(a, ja_str_q(1, 31, (uint32_t)(448 + (p * 2 + 1) * 16)));
                }
            }
            ja_b(a, "j11m_exec_perb");

            /* 6BF decode-once */
            ja_label(a, "j11m_6bf");
            ja_e(a, ja_lsl_i(9, 26, 9)); ja_e(a, ja_add_r(9, 20, 9));
            ja_e(a, ja_lsl_i(10, 24, 2)); ja_e(a, ja_add_r(9, 9, 10));
            ja_e(a, ja_add_i(10, 20, 2048));
            ja_e(a, ja_lsl_i(11, 26, 8)); ja_e(a, ja_add_r(10, 10, 11));
            ja_e(a, ja_lsl_i(11, 24, 2)); ja_e(a, ja_add_r(10, 10, 11));
            for (int cg = 0; cg < 4; cg++) {
                ja_e(a, ja_ldr_q(16, 10, (uint32_t)(cg * 64)));
                for (int sub = 0; sub < 2; sub++) {
                    int p = cg * 2 + sub;
                    ja_e(a, ja_ldr_q(0, 9, (uint32_t)(p * 64)));
                    ja_e(a, ja_and_16b(1, 0, 25));
                    if (sub == 0) ja_e(a, ja_shl_16b(2, 16, 4));
                    else ja_e(a, ja_mov16b(2, 16));
                    ja_e(a, ja_and_16b(2, 2, 26)); ja_e(a, ja_orr_16b(1, 1, 2)); ja_e(a, ja_sub_16b(1, 1, 24));
                    ja_e(a, ja_str_q(1, 31, (uint32_t)(448 + (p * 2 + 0) * 16)));
                    ja_e(a, ja_ushr_16b(1, 0, 4));
                    if (sub == 0) ja_e(a, ja_shl_16b(2, 16, 2));
                    else ja_e(a, ja_ushr_16b(2, 16, 2));
                    ja_e(a, ja_and_16b(2, 2, 26)); ja_e(a, ja_orr_16b(1, 1, 2)); ja_e(a, ja_sub_16b(1, 1, 24));
                    ja_e(a, ja_str_q(1, 31, (uint32_t)(448 + (p * 2 + 1) * 16)));
                }
            }

            /* Shared m_tok > 1 dot runner across sp+448..703 */
            ja_label(a, "j11m_exec_perb");
            ja_load_u64(a, 11, 0x3F800000ULL);
            ja_e(a, ja_dup_4s_w(23, 11));       /* v23 = 1.0f */
            ja_e(a, ja_add_i(13, 31, 240));    /* sum_f */
            ja_b(a, "j11m_mlp_init");

            ja_label(a, "j11m_exec_perg");
            ja_e(a, ja_ldr_d_o(23, 10, 0));
            ja_e(a, ja_fcvtl_4s(23, 23));
            ja_e(a, ja_ldr_w_o(11, 31, 424));
            ja_e(a, ja_dup_4s_w(2, 11));
            ja_e(a, ja_fmul_4s(23, 23, 2));    /* v23 = d[g64] * inv */
            ja_e(a, ja_add_i(13, 31, 112));    /* acc_f */

            ja_label(a, "j11m_mlp_init");
            ja_e(a, ja_movz(9, 0, 0));         /* m = 0 */
            /* 4-token batched loop: load decoded weights [sp+448+q*16] ONCE per 4 tokens */
            ja_label(a, "j11m_mlp4");
            ja_e(a, ja_add_i(10, 9, 3));
            ja_e(a, ja_cmp_r(10, 27)); ja_bcond(a, JA_GE, "j11m_mlp2_chk");
            ja_e(a, ja_add_i_lsl12(0, 14, 10)); /* act_{m+1} */
            ja_e(a, ja_add_i_lsl12(2, 0, 10));  /* act_{m+2} */
            ja_e(a, ja_add_i_lsl12(3, 2, 10));  /* act_{m+3} */
            ja_e(a, ja_add_i_lsl12(1, 15, 10)); /* xsc_{m+1} */
            ja_e(a, ja_add_i_lsl12(4, 1, 10));  /* xsc_{m+2} */
            ja_e(a, ja_add_i_lsl12(5, 4, 10));  /* xsc_{m+3} */
            ja_e(a, ja_movi_16b(7, 0));
            ja_e(a, ja_movi_16b(3, 0));
            ja_e(a, ja_movi_16b(6, 0));
            ja_e(a, ja_movi_16b(17, 0));
            for (int q = 0; q < 16; q++) {
                ja_e(a, ja_ldr_q(18, 31, (uint32_t)(448 + q * 16)));
                ja_e(a, ja_ldr_w_o(12, 14, (uint32_t)(q * 4))); ja_e(a, ja_dup_4s_w(20, 12));
                jc_v11_emit_dot16(a, 16, 7, 18, 20, 21, 22, did++);
                ja_e(a, ja_ldr_w_o(12, 0,  (uint32_t)(q * 4))); ja_e(a, ja_dup_4s_w(20, 12));
                jc_v11_emit_dot16(a, 16, 3, 18, 20, 21, 22, did++);
                ja_e(a, ja_ldr_w_o(12, 2,  (uint32_t)(q * 4))); ja_e(a, ja_dup_4s_w(20, 12));
                jc_v11_emit_dot16(a, 16, 6, 18, 20, 21, 22, did++);
                ja_e(a, ja_ldr_w_o(12, 3,  (uint32_t)(q * 4))); ja_e(a, ja_dup_4s_w(20, 12));
                jc_v11_emit_dot16(a, 16, 17, 18, 20, 21, 22, did++);
            }
            {
                const int av[4] = { 7, 3, 6, 17 };
                const int xr[4] = { 15, 1, 4, 5 };
                for (int k = 0; k < 4; k++) {
                    ja_e(a, ja_scvtf_4s(av[k], av[k]));
                    ja_e(a, ja_ldr_s_o(0, xr[k], 0));
                    ja_e(a, ja_dup_4s_s0(0, 0));
                    ja_e(a, ja_fmul_4s(0, 0, 23));
                    if (k == 0) ja_e(a, ja_mov(10, 9));
                    else ja_e(a, ja_add_i(10, 9, (uint32_t)k));
                    ja_e(a, ja_lsl_i(11, 10, 4));
                    ja_e(a, ja_ldr_q_r(19, 13, 11));
                    ja_e(a, ja_fmla_4s(19, av[k], 0));
                    ja_e(a, ja_str_q_r(19, 13, 11));
                }
            }
            ja_e(a, ja_add_i_lsl12(14, 14, 40)); /* act_m += 4 * 0xA000 */
            ja_e(a, ja_add_i_lsl12(15, 15, 40)); /* xsc_m += 4 * 0xA000 */
            ja_e(a, ja_add_i(9, 9, 4));
            ja_b(a, "j11m_mlp4");

            /* 2-token pair fallback */
            ja_label(a, "j11m_mlp2_chk");
            ja_e(a, ja_add_i(10, 9, 1));
            ja_e(a, ja_cmp_r(10, 27)); ja_bcond(a, JA_GE, "j11m_mlp");
            ja_e(a, ja_add_i_lsl12(0, 14, 10));
            ja_e(a, ja_add_i_lsl12(1, 15, 10));
            ja_e(a, ja_movi_16b(7, 0));
            ja_e(a, ja_movi_16b(3, 0));
            for (int q = 0; q < 16; q++) {
                ja_e(a, ja_ldr_q(18, 31, (uint32_t)(448 + q * 16)));
                ja_e(a, ja_ldr_w_o(12, 14, (uint32_t)(q * 4))); ja_e(a, ja_dup_4s_w(20, 12));
                jc_v11_emit_dot16(a, 16, 7, 18, 20, 21, 22, did++);
                ja_e(a, ja_ldr_w_o(12, 0,  (uint32_t)(q * 4))); ja_e(a, ja_dup_4s_w(20, 12));
                jc_v11_emit_dot16(a, 16, 3, 18, 20, 21, 22, did++);
            }
            ja_e(a, ja_scvtf_4s(7, 7));
            ja_e(a, ja_ldr_s_o(0, 15, 0)); ja_e(a, ja_dup_4s_s0(0, 0)); ja_e(a, ja_fmul_4s(0, 0, 23));
            ja_e(a, ja_lsl_i(11, 9, 4));
            ja_e(a, ja_ldr_q_r(19, 13, 11)); ja_e(a, ja_fmla_4s(19, 7, 0)); ja_e(a, ja_str_q_r(19, 13, 11));
            ja_e(a, ja_scvtf_4s(3, 3));
            ja_e(a, ja_ldr_s_o(0, 1, 0)); ja_e(a, ja_dup_4s_s0(0, 0)); ja_e(a, ja_fmul_4s(0, 0, 23));
            ja_e(a, ja_add_i(10, 9, 1)); ja_e(a, ja_lsl_i(11, 10, 4));
            ja_e(a, ja_ldr_q_r(19, 13, 11)); ja_e(a, ja_fmla_4s(19, 3, 0)); ja_e(a, ja_str_q_r(19, 13, 11));
            ja_e(a, ja_add_i_lsl12(14, 14, 20)); /* act_m += 2 * 0xA000 */
            ja_e(a, ja_add_i_lsl12(15, 15, 20)); /* xsc_m += 2 * 0xA000 */
            ja_e(a, ja_add_i(9, 9, 2));

            /* Trailing 1-token path */
            ja_label(a, "j11m_mlp");
            ja_e(a, ja_cmp_r(9, 27)); ja_bcond(a, JA_GE, "j11c_gnxt");
            ja_e(a, ja_movi_16b(7, 0));
            for (int q = 0; q < 16; q++) {
                ja_e(a, ja_ldr_q(1, 31, (uint32_t)(448 + q * 16)));
                ja_e(a, ja_ldr_w_o(12, 14, (uint32_t)(q * 4)));
                ja_e(a, ja_dup_4s_w(20, 12));
                jc_v11_emit_dot16(a, 16, 7, 1, 20, 21, 22, did++);
            }
            ja_e(a, ja_scvtf_4s(7, 7));
            ja_e(a, ja_ldr_s_o(0, 15, 0));
            ja_e(a, ja_dup_4s_s0(0, 0));
            ja_e(a, ja_fmul_4s(0, 0, 23));     /* xd64 * d_g */
            ja_e(a, ja_lsl_i(11, 9, 4));
            ja_e(a, ja_ldr_q_r(1, 13, 11));
            ja_e(a, ja_fmla_4s(1, 7, 0));
            ja_e(a, ja_str_q_r(1, 13, 11));
            ja_e(a, ja_add_i_lsl12(14, 14, 10)); /* act_m += 0xA000 */
            ja_e(a, ja_add_i_lsl12(15, 15, 10)); /* xsc_m += 0xA000 */
            ja_e(a, ja_add_i(9, 9, 1));
            ja_b(a, "j11m_mlp");
        }

        ja_label(a, "j11c_gnxt");
        ja_e(a, ja_add_i(26, 26, 1));
        ja_b(a, "j11c_glp");

        /* End of tile tp: fold per_b scale if kind in {1,2,5,6} */
        ja_label(a, "j11c_tpend");
        ja_e(a, ja_ldr_o(12, 31, 408));
        ja_e(a, ja_cmp_i(12, 0)); ja_bcond(a, JA_EQ, "j11c_tpnxt");
        ja_e(a, ja_cmp_i(12, 3)); ja_bcond(a, JA_EQ, "j11c_tpnxt");
        ja_e(a, ja_cmp_i(12, 4)); ja_bcond(a, JA_EQ, "j11c_tpnxt");
        ja_e(a, ja_cmp_i(12, 7)); ja_bcond(a, JA_EQ, "j11c_tpnxt");
        ja_e(a, ja_cmp_i(12, 8)); ja_bcond(a, JA_EQ, "j11c_tpnxt");
        ja_e(a, ja_movz(13, 1024, 0));
        ja_e(a, ja_cmp_i(12, 1)); ja_bcond(a, JA_EQ, "j11c_doff");
        ja_e(a, ja_movz(13, 1280, 0));
        ja_e(a, ja_cmp_i(12, 2)); ja_bcond(a, JA_EQ, "j11c_doff");
        ja_e(a, ja_movz(13, 2560, 0));
        ja_e(a, ja_cmp_i(12, 5)); ja_bcond(a, JA_EQ, "j11c_doff");
        ja_e(a, ja_movz(13, 3072, 0));
        ja_label(a, "j11c_doff");
        ja_e(a, ja_lsl_i(11, 24, 1));
        ja_e(a, ja_add_r(13, 13, 11));
        ja_e(a, ja_add_r(13, 20, 13));
        ja_e(a, ja_ldr_d_o(1, 13, 0));
        ja_e(a, ja_fcvtl_4s(1, 1));
        ja_e(a, ja_ldr_w_o(11, 31, 424));
        ja_e(a, ja_dup_4s_w(2, 11));
        ja_e(a, ja_fmul_4s(1, 1, 2));        /* v1 = d_tile * inv */
        ja_e(a, ja_cmp_i(27, 1)); ja_bcond(a, JA_GT, "j11c_mfold");
        ja_e(a, ja_fmla_4s(6, 5, 1));
        ja_b(a, "j11c_tpnxt");

        ja_label(a, "j11c_mfold");
        ja_e(a, ja_movz(9, 0, 0));
        ja_e(a, ja_add_i(14, 31, 240));
        ja_e(a, ja_add_i(15, 31, 112));
        ja_label(a, "j11c_mflp");
        ja_e(a, ja_cmp_r(9, 27)); ja_bcond(a, JA_GE, "j11c_tpnxt");
        ja_e(a, ja_lsl_i(11, 9, 4));
        ja_e(a, ja_ldr_q_r(5, 14, 11));
        ja_e(a, ja_ldr_q_r(0, 15, 11));
        ja_e(a, ja_fmla_4s(0, 5, 1));
        ja_e(a, ja_str_q_r(0, 15, 11));
        ja_e(a, ja_add_i(9, 9, 1));
        ja_b(a, "j11c_mflp");

        ja_label(a, "j11c_tpnxt");
        ja_e(a, ja_add_r(20, 20, 23));        /* tp_ptr += blk_sz */
        ja_e(a, ja_add_i(25, 25, 1));
        ja_b(a, "j11c_tplp");

        /* Store active lanes in [r_start .. r_end-1] from v6 (m==1) or [sp+112] (m>1) */
        ja_label(a, "j11c_store");
        ja_e(a, ja_ldr_o(0, 31, 368));         /* out */
        ja_e(a, ja_ldr_o(9, 31, 376));         /* first_row */
        ja_e(a, ja_ldr_o(10, 31, 384));        /* rows_stride */
        ja_e(a, ja_ldr_o(11, 31, 392));        /* r_end */
        ja_e(a, ja_ldr_o(12, 31, 432));        /* r_start */
        ja_e(a, ja_movz(13, 3, 0));
        ja_e(a, 0x8A2D018DU);                  /* bic x13, x12, x13 -> x13 = r_base = r_start & ~3 */
        ja_e(a, ja_cmp_i(27, 1)); ja_bcond(a, JA_GT, "j11c_mst");
        ja_e(a, ja_str_q(6, 31, 112));         /* unify store via [sp+112] for partial check */
        ja_label(a, "j11c_mst");
        ja_e(a, ja_sub_r(14, 12, 13));         /* l_beg = r_start - r_base (0..3) */
        ja_e(a, ja_sub_r(15, 11, 13));         /* l_end = r_end - r_base (1..4) */
        ja_e(a, ja_add_i(16, 31, 112));        /* src = &acc_f[0] */
        ja_e(a, ja_movz(17, 0, 0));            /* m = 0 */
        ja_label(a, "j11c_mslp");
        ja_e(a, ja_cmp_r(17, 27)); ja_bcond(a, JA_GE, "j11c_done");
        ja_e(a, ja_mul(2, 17, 10));
        ja_e(a, ja_sub_r(3, 13, 9));
        ja_e(a, ja_add_r(2, 2, 3));
        ja_e(a, ja_lsl_i(2, 2, 2));
        ja_e(a, ja_add_r(2, 0, 2));            /* dst = out + (m * rows_stride + (r_base - first_row)) * 4 */
        /* Fast 4-float store when l_beg == 0 && l_end == 4 */
        ja_e(a, ja_lsl_i(3, 17, 4));
        ja_e(a, ja_add_r(3, 16, 3));           /* src_m */
        ja_cbnz(a, 14, "j11c_ps");
        ja_e(a, ja_cmp_i(15, 4)); ja_bcond(a, JA_NE, "j11c_ps");
        ja_e(a, ja_ldr_q(0, 3, 0));
        ja_e(a, ja_str_q(0, 2, 0));
        ja_b(a, "j11c_msnxt");
        ja_label(a, "j11c_ps");
        ja_e(a, ja_mov(4, 14));
        ja_label(a, "j11c_pslp");
        ja_e(a, ja_cmp_r(4, 15)); ja_bcond(a, JA_GE, "j11c_msnxt");
        ja_e(a, ja_lsl_i(5, 4, 2));
        ja_e(a, ja_ldr_s_r(0, 3, 5));
        ja_e(a, ja_str_s_r(0, 2, 5));
        ja_e(a, ja_add_i(4, 4, 1));
        ja_b(a, "j11c_pslp");
        ja_label(a, "j11c_msnxt");
        ja_e(a, ja_add_i(17, 17, 1));
        ja_b(a, "j11c_mslp");

        ja_label(a, "j11c_done");
        ja_e(a, ja_ldr_o(29, 31, 80));
        ja_e(a, ja_ldp_x(27, 30, 31, 64));
        ja_e(a, ja_ldp_x(25, 26, 31, 48));
        ja_e(a, ja_ldp_x(23, 24, 31, 32));
        ja_e(a, ja_ldp_x(21, 22, 31, 16));
        ja_e(a, ja_ldp_x(19, 20, 31, 0));
        ja_e(a, ja_add_i(31, 31, 704));
        ja_e(a, JA_RET);

        /* ---- JTQ2 activation quantizer ----
         * x0=orig_x, x1=w_ptr, x2=act_i8, x3=xsc_ptr, x4=cols, x5=cols_pad, x6=scratch
         * Zero-libc, optional D_imp division, round-half-even clamped to [-127, 127]. */
        ja_label(a, "jc_jtq2_prep_x");
        ja_e(a, ja_ldr_w_o(9, 1, 0x10));       /* flags (preserve x6=scratch!) */
        ja_load_u64(a, 7, 0xBF800000ULL);
        ja_e(a, 0x8A070127U);                  /* and x7, x9, x7 (JTQ v12 | v11 | v10) */
        ja_cbnz(a, 7, "jc_jtq10_prep_x");
        ja_load_u64(a, 7, 0x3E0000ULL);
        ja_e(a, 0x8A070127U);                  /* and x7, x9, x7 (JTQ v9) */
        ja_cbnz(a, 7, "jc_jtq9_prep_x");
        ja_e(a, ja_mov(6, 9));
        ja_load_u64(a, 7, 0xD00ULL);
        ja_e(a, 0x8A0700C7U);                  /* and x7, x6, x7 (JTQ2K | JTQ4K | JTQ8K) */
        ja_cbnz(a, 7, "jc_jtq2k_prep_x");
        ja_e(a, ja_lsr_i(7, 6, 3));
        ja_e(a, ja_and_1(7, 7));
        ja_cbnz(a, 7, "jc_jtq2_vq2d_prep_x");
        ja_e(a, ja_lsr_i(7, 6, 6));
        ja_e(a, ja_and_1(7, 7));
        ja_cbnz(a, 7, "j2p_fast_ret");
        ja_e(a, ja_lsr_i(7, 6, 7));
        ja_e(a, ja_and_1(7, 7));
        ja_cbnz(a, 7, "j2p_fast_ret");
        ja_e(a, ja_and_1(6, 6));               /* flags & 1 (D_imp) */
        ja_e(a, ja_add_i_lsl12(7, 1, 2));
        ja_e(a, ja_add_i(7, 7, 0x28));         /* w_ptr + 0x2028 */
        ja_e(a, ja_cmp_i(6, 0));
        ja_e(a, 0x9A9F10E7U);                  /* csel x7, x7, xzr, ne (d_imp ptr or NULL) */
        ja_e(a, ja_fmov_sw(3, 31));            /* s3 = amax = 0.0f */
        ja_e(a, ja_movz(8, 0, 0));             /* c = 0 */
        ja_label(a, "j2p_max");
        ja_e(a, ja_cmp_r(8, 4)); ja_bcond(a, JA_GE, "j2p_sc");
        ja_e(a, ja_lsl_i(9, 8, 2));
        ja_e(a, ja_ldr_s_r(4, 0, 9));          /* s4 = orig_x[c] */
        ja_cbz(a, 7, "j2p_mnd");
        ja_e(a, ja_ldrh_s(10, 7, 8));          /* w10 = d_imp_f16[c] */
        ja_e(a, ja_fmov_sw(5, 10));
        ja_e(a, ja_fcvts_h(5, 5));
        ja_e(a, ja_fcmp0_s(5)); ja_bcond(a, JA_EQ, "j2p_mnd");
        ja_e(a, ja_fdiv_s(4, 4, 5));
        ja_label(a, "j2p_mnd");
        ja_e(a, ja_fabs_s(4, 4));
        ja_e(a, ja_fmax_s(3, 3, 4));
        ja_e(a, ja_add_i(8, 8, 1));
        ja_b(a, "j2p_max");
        ja_label(a, "j2p_sc");
        ja_e(a, 0x1E2E1001U);                  /* fmov s1, #1.0f */
        ja_e(a, ja_fcmp0_s(3)); ja_bcond(a, JA_EQ, "j2p_sc_ok");
        ja_e(a, ja_movz(10, 127, 0));
        ja_e(a, ja_scvtf_sw(5, 10));           /* s5 = 127.0f */
        ja_e(a, ja_fdiv_s(1, 3, 5));           /* s1 = amax / 127.0f */
        ja_label(a, "j2p_sc_ok");
        ja_e(a, ja_str_s_o(1, 3, 0));          /* *xsc_ptr = x_scale */
        ja_e(a, 0x1E2E1002U);                  /* fmov s2, #1.0f */
        ja_e(a, ja_fdiv_s(2, 2, 1));           /* s2 = inv_x_scale */
        ja_e(a, ja_movz(8, 0, 0));
        ja_label(a, "j2p_q");
        ja_e(a, ja_cmp_r(8, 4)); ja_bcond(a, JA_GE, "j2p_pad");
        ja_e(a, ja_lsl_i(9, 8, 2));
        ja_e(a, ja_ldr_s_r(4, 0, 9));          /* s4 = orig_x[c] */
        ja_cbz(a, 7, "j2p_qnd");
        ja_e(a, ja_ldrh_s(10, 7, 8));
        ja_e(a, ja_fmov_sw(5, 10));
        ja_e(a, ja_fcvts_h(5, 5));
        ja_e(a, ja_fcmp0_s(5)); ja_bcond(a, JA_EQ, "j2p_qnd");
        ja_e(a, ja_fdiv_s(4, 4, 5));
        ja_label(a, "j2p_qnd");
        ja_e(a, ja_fmul_s(4, 4, 2));
        ja_e(a, ja_fcvtns_ws(10, 4));          /* w10 = round_half_even(x*inv) */
        ja_e(a, 0x93407D4AU);                  /* sxtw x10, w10 */
        ja_e(a, ja_cmp_i(10, 127));
        ja_e(a, ja_movz(11, 127, 0));
        ja_e(a, 0x9A8AC16AU);                  /* csel x10, x11, x10, gt */
        ja_e(a, 0xB101FD5FU);                  /* cmn x10, #127 */
        ja_e(a, 0x92800FCBU);                  /* movn x11, #126 (=-127) */
        ja_e(a, 0x9A8AB16AU);                  /* csel x10, x11, x10, lt */
        ja_e(a, 0x38206800U | (8U << 16) | (2U << 5) | 10U); /* strb w10, [x2, x8] */
        ja_e(a, ja_add_i(8, 8, 1));
        ja_b(a, "j2p_q");
        ja_label(a, "j2p_pad");
        ja_e(a, ja_cmp_r(8, 5)); ja_bcond(a, JA_GE, "j2p_done");
        ja_e(a, 0x38206800U | (8U << 16) | (2U << 5) | 31U); /* strb wzr, [x2, x8] */
        ja_e(a, ja_add_i(8, 8, 1));
        ja_b(a, "j2p_pad");
        ja_label(a, "j2p_done");
        ja_e(a, JA_RET);

        /* ---- JTQ2 v3 (VQ2D-K16) per-32 INT8 activation quantizer ----
         * x0=orig_x, x1=w_ptr, x2=act_even (odd at x2+0x4000), x3=xsc_ptr, x4=cols, x5=cols_pad
         * Zero-libc, exact fcvtns (round-half-even) clamped [-127, 127]. */
        ja_label(a, "jc_jtq2_vq2d_prep_x");
        ja_e(a, ja_add_i_lsl12(13, 2, 4));     /* x13 = act_odd = act_even + 0x4000 */
        ja_e(a, ja_lsr_i(6, 5, 5));            /* x6 = n_grp = cols_pad / 32 */
        ja_e(a, ja_movz(7, 0, 0));             /* g = 0 */
        ja_e(a, ja_movz(14, 127, 0));
        ja_e(a, ja_scvtf_sw(7, 14));           /* s7 = 127.0f */
        ja_e(a, ja_movz(14, 1, 0));
        ja_e(a, ja_scvtf_sw(6, 14));           /* s6 = 1.0f */
        ja_e(a, ja_movz(14, 0, 0));
        ja_e(a, ja_scvtf_sw(5, 14));           /* s5 = 0.0f */
        ja_e(a, ja_movz(15, 0x7F, 0));
        ja_e(a, ja_movz(16, 0xFF81, 0));
        ja_e(a, ja_movk(16, 0xFFFF, 1));
        ja_e(a, ja_sxtw(16, 16));              /* x16 = -127 sign-extended to 64-bit! */
        ja_label(a, "vqp_g");
        ja_e(a, ja_cmp_r(7, 6)); ja_bcond(a, JA_GE, "vqp_done");
        ja_e(a, ja_lsl_i(8, 7, 5));            /* c0 = g * 32 */
        ja_e(a, ja_fmov_s(0, 5));              /* amax = 0.0f */
        ja_e(a, ja_movz(9, 0, 0));             /* i = 0 */
        ja_label(a, "vqp_max");
        ja_e(a, ja_cmp_i(9, 32)); ja_bcond(a, JA_GE, "vqp_max_done");
        ja_e(a, ja_add_r(10, 8, 9));
        ja_e(a, ja_cmp_r(10, 4)); ja_bcond(a, JA_GE, "vqp_max_done");
        ja_e(a, ja_lsl_i(11, 10, 2));
        ja_e(a, ja_ldr_s_r(1, 0, 11));
        ja_e(a, ja_fabs_s(1, 1));
        ja_e(a, ja_fmax_s(0, 0, 1));
        ja_e(a, ja_add_i(9, 9, 1));
        ja_b(a, "vqp_max");
        ja_label(a, "vqp_max_done");
        ja_e(a, ja_fcmp0_s(0));
        ja_bcond(a, JA_GT, "vqp_sc_pos");
        ja_e(a, ja_fmov_s(2, 6));              /* sc = 1.0f */
        ja_b(a, "vqp_sc_ok");
        ja_label(a, "vqp_sc_pos");
        ja_e(a, ja_fdiv_s(2, 0, 7));           /* sc = amax / 127.0f */
        ja_label(a, "vqp_sc_ok");
        ja_e(a, ja_lsl_i(11, 7, 2));
        ja_e(a, ja_str_s_r(2, 3, 11));         /* xsc[g] = sc */
        ja_e(a, ja_fdiv_s(3, 6, 2));           /* inv = 1.0f / sc */
        ja_e(a, ja_lsl_i(12, 7, 4));           /* g * 16 */
        ja_e(a, ja_movz(9, 0, 0));             /* p = 0..15 */
        ja_label(a, "vqp_q");
        ja_e(a, ja_cmp_i(9, 16)); ja_bcond(a, JA_GE, "vqp_g_nxt");
        ja_e(a, ja_lsl_i(10, 9, 1));
        ja_e(a, ja_add_r(10, 8, 10));          /* ce = c0 + p*2 */
        ja_e(a, ja_movz(14, 0, 0));            /* qe = 0 */
        ja_e(a, ja_cmp_r(10, 4)); ja_bcond(a, JA_GE, "vqp_qe_st");
        ja_e(a, ja_lsl_i(11, 10, 2));
        ja_e(a, ja_ldr_s_r(1, 0, 11));
        ja_e(a, ja_fmul_s(1, 1, 3));
        ja_e(a, ja_fcvtns_ws(14, 1));
        ja_e(a, ja_sxtw(14, 14));              /* sign-extend before 64-bit cmp_r! */
        ja_e(a, ja_cmp_r(14, 15));
        ja_e(a, 0x1A8FD1CEU);                  /* csel w14, w14, w15, le (clamp <= 127) */
        ja_e(a, ja_cmp_r(14, 16));
        ja_e(a, 0x1A90A1CEU);                  /* csel w14, w14, w16, ge (clamp >= -127) */
        ja_label(a, "vqp_qe_st");
        ja_e(a, ja_add_r(11, 12, 9));
        ja_e(a, ja_strb_r(14, 2, 11));
        ja_e(a, ja_add_i(10, 10, 1));          /* co = ce + 1 */
        ja_e(a, ja_movz(14, 0, 0));            /* qo = 0 */
        ja_e(a, ja_cmp_r(10, 4)); ja_bcond(a, JA_GE, "vqp_qo_st");
        ja_e(a, ja_lsl_i(11, 10, 2));
        ja_e(a, ja_ldr_s_r(1, 0, 11));
        ja_e(a, ja_fmul_s(1, 1, 3));
        ja_e(a, ja_fcvtns_ws(14, 1));
        ja_e(a, ja_sxtw(14, 14));              /* sign-extend before 64-bit cmp_r! */
        ja_e(a, ja_cmp_r(14, 15));
        ja_e(a, 0x1A8FD1CEU);                  /* csel w14, w14, w15, le */
        ja_e(a, ja_cmp_r(14, 16));
        ja_e(a, 0x1A90A1CEU);                  /* csel w14, w14, w16, ge */
        ja_label(a, "vqp_qo_st");
        ja_e(a, ja_add_r(11, 12, 9));
        ja_e(a, ja_strb_r(14, 13, 11));
        ja_e(a, ja_add_i(9, 9, 1));
        ja_b(a, "vqp_q");
        ja_label(a, "vqp_g_nxt");
        ja_e(a, ja_add_i(7, 7, 1));
        ja_b(a, "vqp_g");
        ja_label(a, "vqp_done");
        ja_e(a, JA_RET);

        /* ---- JTQ2 v3 (VQ2D-K16) 4-row lockstep TBL1 + SDOT.4s kernel ----
         * x0=out, x1=w_ptr, x2=act_even (odd at x2+0x4000), x3=xsc_ptr,
         * x4=rows, x5=ti, x6=orig_x, x7=hwcap.
         * Supports sub32 (70 B/256, ~18 GW/s), sub16 (74 B/256), ESC FP16 outliers,
         * and ARMv8.0 fallback (smull+saddlp+addp). */
        ja_label(a, "jc_jtq2_vq2d_4tile");
        ja_e(a, ja_sub_i(31, 31, 176));
        ja_e(a, ja_stp_x(19, 20, 31, 0));
        ja_e(a, ja_stp_x(21, 22, 31, 16));
        ja_e(a, ja_stp_x(23, 24, 31, 32));
        ja_e(a, ja_stp_x(25, 26, 31, 48));
        ja_e(a, ja_stp_x(27, 28, 31, 64));
        ja_e(a, ja_stp_x(29, 30, 31, 80));
        /* Save v8..v15 (callee-saved low 64 bits? Save full q to be safe!) */
        ja_e(a, ja_str_q(8,  31, 96));
        ja_e(a, ja_str_q(9,  31, 112));
        ja_e(a, ja_str_q(10, 31, 128));
        ja_e(a, ja_str_q(11, 31, 144));
        ja_e(a, ja_str_o(8,  31, 160));        /* first_row */
        /* Note: keep v12..v15 untouched so we don't need extra stack! Wait use v16..v31 + v0..v11! */
        ja_e(a, ja_mov(19, 0));                /* x19 = out */
        ja_e(a, ja_mov(20, 1));                /* x20 = w_ptr */
        ja_e(a, ja_mov(21, 2));                /* x21 = act_even */
        ja_e(a, ja_add_i_lsl12(22, 2, 4));     /* x22 = act_odd (+0x4000) */
        ja_e(a, ja_mov(23, 3));                /* x23 = xsc_ptr */
        ja_e(a, ja_mov(24, 6));                /* x24 = orig_x */
        ja_e(a, ja_lsl_i(25, 5, 2));           /* x25 = r0 = ti * 4 */
        ja_e(a, ja_mov(26, 4));                /* x26 = rows */
        ja_e(a, ja_ldr_w_o(8, 20, 0x10));      /* w8  = flags */
        ja_e(a, ja_ldr_w_o(27, 20, 0x0C));     /* w27 = cols_pad */
        ja_e(a, ja_lsr_i(27, 27, 8));          /* x27 = nb = cols_pad / 256 */
        ja_e(a, ja_lsr_i(9, 7, 20));
        ja_e(a, ja_and_1(9, 9));               /* x9  = has_sdot */
        /* blk_bytes: 74 if sub16 (flags & 32) else 70 */
        ja_e(a, ja_lsr_i(10, 8, 5));
        ja_e(a, ja_and_1(10, 10));             /* x10 = sub16 */
        ja_e(a, ja_movz(11, 70, 0));
        ja_e(a, ja_movz(29, 74, 0));
        ja_e(a, ja_cmp_i(10, 0));
        ja_e(a, 0x9A9D016BU);                  /* csel x11, x11, x29, eq (x11 = blk_bytes) */
        ja_e(a, ja_mul(28, 27, 11));           /* x28 = row_bytes */
        /* Compute 4 clamped row block pointers x12..x15 */
        ja_e(a, ja_add_i(29, 20, 0x48));       /* blks */
        ja_e(a, ja_mul(12, 25, 28));
        ja_e(a, ja_add_r(12, 29, 12));         /* rp0 */
        ja_e(a, ja_add_i(30, 25, 1)); ja_e(a, ja_cmp_r(30, 26));
        ja_e(a, ja_add_r(13, 12, 28));
        ja_e(a, 0x9A8CB1ADU);                  /* csel x13, x13, x12, lt */
        ja_e(a, ja_add_i(30, 25, 2)); ja_e(a, ja_cmp_r(30, 26));
        ja_e(a, ja_add_r(14, 13, 28));
        ja_e(a, 0x9A8CB1CEU);                  /* csel x14, x14, x12, lt */
        ja_e(a, ja_add_i(30, 25, 3)); ja_e(a, ja_cmp_r(30, 26));
        ja_e(a, ja_add_r(15, 14, 28));
        ja_e(a, 0x9A8CB1EFU);                  /* csel x15, x15, x12, lt */
        /* Load cb0/cb1 and 0x0F mask into v24/v25/v26; zero acc s20..s23 */
        ja_e(a, ja_add_i(29, 20, 0x28));
        ja_e(a, ja_ldr_q(24, 29, 0));          /* v24 = cb0 */
        ja_e(a, ja_ldr_q(25, 29, 16));         /* v25 = cb1 */
        ja_e(a, ja_movi_16b(26, 0x0F));        /* v26 = 0x0F */
        ja_e(a, ja_movz(29, 0, 0));
        ja_e(a, ja_scvtf_sw(20, 29));
        ja_e(a, ja_scvtf_sw(21, 29));
        ja_e(a, ja_scvtf_sw(22, 29));
        ja_e(a, ja_scvtf_sw(23, 29));
        /* Save sub16, flags, row_bytes? Already in x10, x8, x28! Save sdot flag in x9. */
        ja_e(a, ja_movz(17, 0, 0));            /* b = 0 */
        ja_cbnz(a, 10, "vq4_s16_blk");
        ja_cbz(a, 9, "vq4_s32_v80");

        /* ==== FAST PATH: sub32 + SDOT.4s (70 B/256, 4-row lockstep ADDP.4s, ZERO addv/fmov stalls!) ==== */
        ja_label(a, "vq4_s32_blk");
        ja_e(a, ja_cmp_r(17, 27)); ja_bcond(a, JA_GE, "vq4_s32_esc");
        /* Prefetch ~2 blocks ahead for all 4 rows */
        ja_e(a, 0xF9800000U | (21U << 10) | (12U << 5));
        ja_e(a, 0xF9800000U | (21U << 10) | (13U << 5));
        ja_e(a, 0xF9800000U | (21U << 10) | (14U << 5));
        ja_e(a, 0xF9800000U | (21U << 10) | (15U << 5));
        /* Zero v_sq.4s (v21) — v20.4s holds v_acc.4s */
        ja_e(a, ja_movi_16b(21, 0));
        /* Load 32-bit sc packed for all 4 rows into w4..w7 (offset +64!) */
        ja_e(a, ja_ldr_w_o(4, 12, 64));
        ja_e(a, ja_ldr_w_o(5, 13, 64));
        ja_e(a, ja_ldr_w_o(6, 14, 64));
        ja_e(a, ja_ldr_w_o(7, 15, 64));
        /* Unroll ck = 0..3: 8 independent SDOT chains -> 6 ADDP.4s -> vector mul/scvtf/fmla! */
        for (int ck = 0; ck < 4; ck++) {
            uint32_t qoff = (uint32_t)(ck * 16);
            uint32_t eoff = (uint32_t)(ck * 32);
            int rptr[4]  = {12, 13, 14, 15};
            int screg[4] = {4, 5, 6, 7};
            int lo_r[4]  = {7, 8, 9, 10};
            int hi_r[4]  = {11, 22, 23, 27};
            /* Load activations ONCE for all 4 rows */
            ja_e(a, ja_ldr_q(16, 21, eoff));       /* ae_lo */
            ja_e(a, ja_ldr_q(17, 22, eoff));       /* ao_lo */
            ja_e(a, ja_ldr_q(18, 21, eoff + 16));  /* ae_hi */
            ja_e(a, ja_ldr_q(19, 22, eoff + 16));  /* ao_hi */
            ja_e(a, ja_ldr_s_o(30, 23, (uint32_t)(ck * 8)));     /* xsc_lo */
            ja_e(a, ja_ldr_s_o(31, 23, (uint32_t)(ck * 8 + 4))); /* xsc_hi */
            ja_e(a, ja_dup_4s_s0(30, 30));
            ja_e(a, ja_dup_4s_s0(31, 31));
            for (int rr = 0; rr < 4; rr++) {
                ja_e(a, ja_ldr_q(0, rptr[rr], qoff));
                ja_e(a, ja_and_16b(1, 0, 26));
                ja_e(a, ja_ushr_16b(2, 0, 4));
                ja_e(a, ja_tbl_16b(3, 24, 1));
                ja_e(a, ja_tbl_16b(4, 25, 1));
                ja_e(a, ja_tbl_16b(5, 24, 2));
                ja_e(a, ja_tbl_16b(6, 25, 2));
                ja_e(a, ja_movi_16b(lo_r[rr], 0));
                ja_e(a, ja_movi_16b(hi_r[rr], 0));
                ja_e(a, ja_sdot_4s(lo_r[rr], 3, 16));
                ja_e(a, ja_sdot_4s(lo_r[rr], 4, 17));
                ja_e(a, ja_sdot_4s(hi_r[rr], 5, 18));
                ja_e(a, ja_sdot_4s(hi_r[rr], 6, 19));
                if (ck == 0) {
                    ja_e(a, ja_and_15(16, screg[rr]));
                    ja_e(a, ja_lsr_i(11, screg[rr], 4));
                    ja_e(a, ja_and_15(11, 11));
                } else {
                    ja_e(a, ja_lsr_i(16, screg[rr], ck * 8));
                    ja_e(a, ja_and_15(16, 16));
                    ja_e(a, ja_lsr_i(11, screg[rr], ck * 8 + 4));
                    ja_e(a, ja_and_15(11, 11));
                }
                ja_e(a, ja_ins_s_w(28, 16, rr));
                ja_e(a, ja_ins_s_w(29, 11, rr));
            }
            /* Transpose 4x4 sums in pure NEON (ZERO addv / ZERO fmov w,s stalls!) */
            ja_e(a, ja_addp_4s(0, lo_r[0], lo_r[1]));
            ja_e(a, ja_addp_4s(1, lo_r[2], lo_r[3]));
            ja_e(a, ja_addp_4s(0, 0, 1));
            ja_e(a, ja_addp_4s(2, hi_r[0], hi_r[1]));
            ja_e(a, ja_addp_4s(3, hi_r[2], hi_r[3]));
            ja_e(a, ja_addp_4s(2, 2, 3));
            ja_e(a, ja_mul_4s(0, 0, 28));
            ja_e(a, ja_mul_4s(2, 2, 29));
            ja_e(a, ja_scvtf_4s(0, 0));
            ja_e(a, ja_scvtf_4s(2, 2));
            ja_e(a, ja_fmla_4s(21, 0, 30));
            ja_e(a, ja_fmla_4s(21, 2, 31));
        }
        /* Pack d_f16[r] at +68 into v27.4s; single fmla.4s v20, v21, v27! */
        {
            int rptr[4] = {12, 13, 14, 15};
            for (int rr = 0; rr < 4; rr++) {
                ja_e(a, 0x79400000U | (34U << 10) | ((uint32_t)rptr[rr] << 5) | 29U); /* ldrh w29, [rp, #68] */
                ja_e(a, ja_fmov_sw(30, 29));
                ja_e(a, ja_fcvts_h(30, 30));
                ja_e(a, ja_ins_s_s(27, 30, rr, 0));
                ja_e(a, ja_add_i(rptr[rr], rptr[rr], 70));
            }
            ja_e(a, ja_fmla_4s(20, 21, 27));
        }
        ja_e(a, ja_add_i(21, 21, 128));
        ja_e(a, ja_add_i(22, 22, 128));
        ja_e(a, ja_add_i(23, 23, 32));
        ja_e(a, ja_add_i(17, 17, 1));
        ja_b(a, "vq4_s32_blk");
        ja_label(a, "vq4_s32_esc");
        ja_e(a, ja_ins_s_s(23, 20, 0, 3));
        ja_e(a, ja_ins_s_s(22, 20, 0, 2));
        ja_e(a, ja_ins_s_s(21, 20, 0, 1));
        ja_b(a, "vq4_esc");

        /* ==== sub32 ARMv8.0 fallback (no SDOT) ==== */
        ja_label(a, "vq4_s32_v80");
        ja_e(a, ja_cmp_r(17, 27)); ja_bcond(a, JA_GE, "vq4_esc");
        ja_e(a, ja_scvtf_sw(27, 29)); ja_e(a, ja_scvtf_sw(28, 29));
        ja_e(a, ja_scvtf_sw(29, 29)); ja_e(a, ja_scvtf_sw(30, 29));
        ja_e(a, ja_ldr_w_o(4, 12, 64)); ja_e(a, ja_ldr_w_o(5, 13, 64));
        ja_e(a, ja_ldr_w_o(6, 14, 64)); ja_e(a, ja_ldr_w_o(7, 15, 64));
        for (int ck = 0; ck < 4; ck++) {
            uint32_t qoff = (uint32_t)(ck * 16), eoff = (uint32_t)(ck * 32);
            ja_e(a, ja_ldr_q(16, 21, eoff)); ja_e(a, ja_ldr_q(17, 22, eoff));
            ja_e(a, ja_ldr_q(18, 21, eoff + 16)); ja_e(a, ja_ldr_q(19, 22, eoff + 16));
            ja_e(a, ja_ldr_s_o(10, 23, (uint32_t)(ck * 8)));
            ja_e(a, ja_ldr_s_o(11, 23, (uint32_t)(ck * 8 + 4)));
            int rptr[4] = {12, 13, 14, 15}, screg[4] = {4, 5, 6, 7}, sqreg[4] = {27, 28, 29, 30};
            for (int rr = 0; rr < 4; rr++) {
                ja_e(a, ja_ldr_q(0, rptr[rr], qoff));
                ja_e(a, ja_and_16b(1, 0, 26));
                ja_e(a, ja_ushr_16b(2, 0, 4));
                ja_e(a, ja_tbl_16b(3, 24, 1)); ja_e(a, ja_tbl_16b(4, 25, 1));
                ja_e(a, ja_tbl_16b(5, 24, 2)); ja_e(a, ja_tbl_16b(6, 25, 2));
                /* Emulate SDOT into v7 (lo) and v8 (hi) via SMULL+SMULL2+SADDLP+ADDP */
                ja_e(a, ja_smull_8h(7, 3, 16)); ja_e(a, ja_smull2_8h(9, 3, 16));
                ja_e(a, ja_saddlp_4s(7, 7)); ja_e(a, ja_saddlp_4s(9, 9));
                ja_e(a, ja_addp_4s(7, 7, 9));
                ja_e(a, ja_smull_8h(9, 4, 17)); ja_e(a, ja_smull2_8h(31, 4, 17));
                ja_e(a, ja_saddlp_4s(9, 9)); ja_e(a, ja_saddlp_4s(31, 31));
                ja_e(a, ja_addp_4s(9, 9, 31));
                ja_e(a, ja_add4s(7, 7, 9));
                ja_e(a, ja_smull_8h(8, 5, 18)); ja_e(a, ja_smull2_8h(9, 5, 18));
                ja_e(a, ja_saddlp_4s(8, 8)); ja_e(a, ja_saddlp_4s(9, 9));
                ja_e(a, ja_addp_4s(8, 8, 9));
                ja_e(a, ja_smull_8h(9, 6, 19)); ja_e(a, ja_smull2_8h(31, 6, 19));
                ja_e(a, ja_saddlp_4s(9, 9)); ja_e(a, ja_saddlp_4s(31, 31));
                ja_e(a, ja_addp_4s(9, 9, 31));
                ja_e(a, ja_add4s(8, 8, 9));
                ja_e(a, ja_addv_4s(7, 7)); ja_e(a, ja_addv_4s(8, 8));
                ja_e(a, ja_fmov_ws(9, 7)); ja_e(a, ja_fmov_ws(10, 8));
                ja_e(a, ja_lsr_i(16, screg[rr], ck * 8)); ja_e(a, ja_and_15(16, 16));
                ja_e(a, ja_lsr_i(11, screg[rr], ck * 8 + 4)); ja_e(a, ja_and_15(11, 11));
                ja_e(a, ja_mul(9, 9, 16)); ja_e(a, ja_mul(10, 10, 11));
                ja_e(a, ja_scvtf_sw(9, 9)); ja_e(a, ja_fmul_s(9, 9, 10));
                ja_e(a, ja_fadd_s(sqreg[rr], sqreg[rr], 9));
                ja_e(a, ja_scvtf_sw(9, 10)); ja_e(a, ja_fmul_s(9, 9, 11));
                ja_e(a, ja_fadd_s(sqreg[rr], sqreg[rr], 9));
            }
        }
        {
            int rptr[4] = {12, 13, 14, 15}, acc[4] = {20, 21, 22, 23}, sqreg[4] = {27, 28, 29, 30};
            for (int rr = 0; rr < 4; rr++) {
                ja_e(a, 0x79400000U | (34U << 10) | ((uint32_t)rptr[rr] << 5) | 9U);
                ja_e(a, ja_fmov_sw(9, 9)); ja_e(a, ja_fcvts_h(9, 9));
                ja_e(a, ja_fmul_s(9, 9, sqreg[rr]));
                ja_e(a, ja_fadd_s(acc[rr], acc[rr], 9));
                ja_e(a, ja_add_i(rptr[rr], rptr[rr], 70));
            }
        }
        ja_e(a, ja_add_i(21, 21, 128)); ja_e(a, ja_add_i(22, 22, 128));
        ja_e(a, ja_add_i(23, 23, 32)); ja_e(a, ja_add_i(17, 17, 1));
        ja_b(a, "vq4_s32_v80");

        /* ==== sub16 path (74 B/256, hoisted has_sdot + PRFM prefetch!) ==== */
        ja_label(a, "vq4_s16_blk");
        ja_cbz(a, 9, "vq4_s16_v80");
        ja_label(a, "vq4_s16_sd");
        ja_e(a, ja_cmp_r(17, 27)); ja_bcond(a, JA_GE, "vq4_esc");
        ja_e(a, 0xF9800000U | (21U << 10) | (12U << 5));
        ja_e(a, 0xF9800000U | (21U << 10) | (13U << 5));
        ja_e(a, 0xF9800000U | (21U << 10) | (14U << 5));
        ja_e(a, 0xF9800000U | (21U << 10) | (15U << 5));
        ja_e(a, ja_scvtf_sw(27, 29)); ja_e(a, ja_scvtf_sw(28, 29));
        ja_e(a, ja_scvtf_sw(29, 29)); ja_e(a, ja_scvtf_sw(30, 29));
        ja_e(a, ja_ldr_o(4, 12, 64)); ja_e(a, ja_ldr_o(5, 13, 64));
        ja_e(a, ja_ldr_o(6, 14, 64)); ja_e(a, ja_ldr_o(7, 15, 64));
        for (int ck = 0; ck < 4; ck++) {
            uint32_t qoff = (uint32_t)(ck * 16), eoff = (uint32_t)(ck * 32);
            ja_e(a, ja_ldr_q(16, 21, eoff)); ja_e(a, ja_ldr_q(17, 22, eoff));
            ja_e(a, ja_ldr_q(18, 21, eoff + 16)); ja_e(a, ja_ldr_q(19, 22, eoff + 16));
            ja_e(a, ja_ldr_s_o(10, 23, (uint32_t)(ck * 8)));
            ja_e(a, ja_ldr_s_o(11, 23, (uint32_t)(ck * 8 + 4)));
            int rptr[4] = {12, 13, 14, 15}, screg[4] = {4, 5, 6, 7}, sqreg[4] = {27, 28, 29, 30};
            for (int rr = 0; rr < 4; rr++) {
                ja_e(a, ja_ldr_q(0, rptr[rr], qoff));
                ja_e(a, ja_and_16b(1, 0, 26));
                ja_e(a, ja_ushr_16b(2, 0, 4));
                ja_e(a, ja_tbl_16b(3, 24, 1)); ja_e(a, ja_tbl_16b(4, 25, 1));
                ja_e(a, ja_tbl_16b(5, 24, 2)); ja_e(a, ja_tbl_16b(6, 25, 2));
                ja_e(a, ja_movi_16b(7, 0)); ja_e(a, ja_movi_16b(8, 0));
                ja_e(a, ja_sdot_4s(7, 3, 16)); ja_e(a, ja_sdot_4s(7, 4, 17));
                ja_e(a, ja_sdot_4s(8, 5, 18)); ja_e(a, ja_sdot_4s(8, 6, 19));
                ja_e(a, ja_addp_4s(7, 7, 7));
                ja_e(a, ja_addp_4s(8, 8, 8));
                ja_e(a, ja_umov_w_s(10, 7, 0));
                ja_e(a, ja_umov_w_s(11, 7, 1));
                ja_e(a, ja_lsr_i(16, screg[rr], ck * 16));     ja_e(a, ja_and_15(16, 16));
                ja_e(a, ja_lsr_i(30, screg[rr], ck * 16 + 4)); ja_e(a, ja_and_15(30, 30));
                ja_e(a, ja_mul(10, 10, 16));
                ja_e(a, ja_mul(11, 11, 30));
                ja_e(a, ja_add_r(10, 10, 11));
                ja_e(a, ja_scvtf_sw(9, 10));
                ja_e(a, ja_fmul_s(9, 9, 10));
                ja_e(a, ja_fadd_s(sqreg[rr], sqreg[rr], 9));
                ja_e(a, ja_umov_w_s(10, 8, 0));
                ja_e(a, ja_umov_w_s(11, 8, 1));
                ja_e(a, ja_lsr_i(16, screg[rr], ck * 16 + 8));  ja_e(a, ja_and_15(16, 16));
                ja_e(a, ja_lsr_i(30, screg[rr], ck * 16 + 12)); ja_e(a, ja_and_15(30, 30));
                ja_e(a, ja_mul(10, 10, 16));
                ja_e(a, ja_mul(11, 11, 30));
                ja_e(a, ja_add_r(10, 10, 11));
                ja_e(a, ja_scvtf_sw(9, 10));
                ja_e(a, ja_fmul_s(9, 9, 11));
                ja_e(a, ja_fadd_s(sqreg[rr], sqreg[rr], 9));
            }
        }
        {
            int rptr[4] = {12, 13, 14, 15}, acc[4] = {20, 21, 22, 23}, sqreg[4] = {27, 28, 29, 30};
            for (int rr = 0; rr < 4; rr++) {
                ja_e(a, 0x79400000U | (36U << 10) | ((uint32_t)rptr[rr] << 5) | 10U);
                ja_e(a, ja_fmov_sw(9, 10)); ja_e(a, ja_fcvts_h(9, 9));
                ja_e(a, ja_fmul_s(9, 9, sqreg[rr]));
                ja_e(a, ja_fadd_s(acc[rr], acc[rr], 9));
                ja_e(a, ja_add_i(rptr[rr], rptr[rr], 74));
            }
        }
        ja_e(a, ja_add_i(21, 21, 128)); ja_e(a, ja_add_i(22, 22, 128));
        ja_e(a, ja_add_i(23, 23, 32)); ja_e(a, ja_add_i(17, 17, 1));
        ja_b(a, "vq4_s16_sd");

        /* ==== sub16 ARMv8.0 fallback (no SDOT) ==== */
        ja_label(a, "vq4_s16_v80");
        ja_e(a, ja_cmp_r(17, 27)); ja_bcond(a, JA_GE, "vq4_esc");
        ja_e(a, ja_scvtf_sw(27, 29)); ja_e(a, ja_scvtf_sw(28, 29));
        ja_e(a, ja_scvtf_sw(29, 29)); ja_e(a, ja_scvtf_sw(30, 29));
        ja_e(a, ja_ldr_o(4, 12, 64)); ja_e(a, ja_ldr_o(5, 13, 64));
        ja_e(a, ja_ldr_o(6, 14, 64)); ja_e(a, ja_ldr_o(7, 15, 64));
        for (int ck = 0; ck < 4; ck++) {
            uint32_t qoff = (uint32_t)(ck * 16), eoff = (uint32_t)(ck * 32);
            ja_e(a, ja_ldr_q(16, 21, eoff)); ja_e(a, ja_ldr_q(17, 22, eoff));
            ja_e(a, ja_ldr_q(18, 21, eoff + 16)); ja_e(a, ja_ldr_q(19, 22, eoff + 16));
            ja_e(a, ja_ldr_s_o(10, 23, (uint32_t)(ck * 8)));
            ja_e(a, ja_ldr_s_o(11, 23, (uint32_t)(ck * 8 + 4)));
            int rptr[4] = {12, 13, 14, 15}, screg[4] = {4, 5, 6, 7}, sqreg[4] = {27, 28, 29, 30};
            for (int rr = 0; rr < 4; rr++) {
                ja_e(a, ja_ldr_q(0, rptr[rr], qoff));
                ja_e(a, ja_and_16b(1, 0, 26));
                ja_e(a, ja_ushr_16b(2, 0, 4));
                ja_e(a, ja_tbl_16b(3, 24, 1)); ja_e(a, ja_tbl_16b(4, 25, 1));
                ja_e(a, ja_tbl_16b(5, 24, 2)); ja_e(a, ja_tbl_16b(6, 25, 2));
                ja_e(a, ja_smull_8h(7, 3, 16)); ja_e(a, ja_smull2_8h(9, 3, 16));
                ja_e(a, ja_saddlp_4s(7, 7)); ja_e(a, ja_saddlp_4s(9, 9));
                ja_e(a, ja_addp_4s(7, 7, 9));
                ja_e(a, ja_smull_8h(9, 4, 17)); ja_e(a, ja_smull2_8h(31, 4, 17));
                ja_e(a, ja_saddlp_4s(9, 9)); ja_e(a, ja_saddlp_4s(31, 31));
                ja_e(a, ja_addp_4s(9, 9, 31));
                ja_e(a, ja_add4s(7, 7, 9));
                ja_e(a, ja_smull_8h(8, 5, 18)); ja_e(a, ja_smull2_8h(9, 5, 18));
                ja_e(a, ja_saddlp_4s(8, 8)); ja_e(a, ja_saddlp_4s(9, 9));
                ja_e(a, ja_addp_4s(8, 8, 9));
                ja_e(a, ja_smull_8h(9, 6, 19)); ja_e(a, ja_smull2_8h(31, 6, 19));
                ja_e(a, ja_saddlp_4s(9, 9)); ja_e(a, ja_saddlp_4s(31, 31));
                ja_e(a, ja_addp_4s(9, 9, 31));
                ja_e(a, ja_add4s(8, 8, 9));
                ja_e(a, ja_addp_4s(7, 7, 7));
                ja_e(a, ja_addp_4s(8, 8, 8));
                ja_e(a, ja_umov_w_s(10, 7, 0));
                ja_e(a, ja_umov_w_s(11, 7, 1));
                ja_e(a, ja_lsr_i(16, screg[rr], ck * 16));     ja_e(a, ja_and_15(16, 16));
                ja_e(a, ja_lsr_i(30, screg[rr], ck * 16 + 4)); ja_e(a, ja_and_15(30, 30));
                ja_e(a, ja_mul(10, 10, 16));
                ja_e(a, ja_mul(11, 11, 30));
                ja_e(a, ja_add_r(10, 10, 11));
                ja_e(a, ja_scvtf_sw(9, 10));
                ja_e(a, ja_fmul_s(9, 9, 10));
                ja_e(a, ja_fadd_s(sqreg[rr], sqreg[rr], 9));
                ja_e(a, ja_umov_w_s(10, 8, 0));
                ja_e(a, ja_umov_w_s(11, 8, 1));
                ja_e(a, ja_lsr_i(16, screg[rr], ck * 16 + 8));  ja_e(a, ja_and_15(16, 16));
                ja_e(a, ja_lsr_i(30, screg[rr], ck * 16 + 12)); ja_e(a, ja_and_15(30, 30));
                ja_e(a, ja_mul(10, 10, 16));
                ja_e(a, ja_mul(11, 11, 30));
                ja_e(a, ja_add_r(10, 10, 11));
                ja_e(a, ja_scvtf_sw(9, 10));
                ja_e(a, ja_fmul_s(9, 9, 11));
                ja_e(a, ja_fadd_s(sqreg[rr], sqreg[rr], 9));
            }
        }
        {
            int rptr[4] = {12, 13, 14, 15}, acc[4] = {20, 21, 22, 23}, sqreg[4] = {27, 28, 29, 30};
            for (int rr = 0; rr < 4; rr++) {
                ja_e(a, 0x79400000U | (36U << 10) | ((uint32_t)rptr[rr] << 5) | 10U);
                ja_e(a, ja_fmov_sw(9, 10)); ja_e(a, ja_fcvts_h(9, 9));
                ja_e(a, ja_fmul_s(9, 9, sqreg[rr]));
                ja_e(a, ja_fadd_s(acc[rr], acc[rr], 9));
                ja_e(a, ja_add_i(rptr[rr], rptr[rr], 74));
            }
        }
        ja_e(a, ja_add_i(21, 21, 128)); ja_e(a, ja_add_i(22, 22, 128));
        ja_e(a, ja_add_i(23, 23, 32)); ja_e(a, ja_add_i(17, 17, 1));
        ja_b(a, "vq4_s16_v80");

        /* ==== Optional ESC (sparse FP16 outlier residuals) + store 1..4 valid rows ==== */
        ja_label(a, "vq4_esc");
        ja_e(a, ja_lsr_i(9, 8, 4));
        ja_e(a, ja_and_1(9, 9));
        ja_cbz(a, 9, "vq4_store");
        ja_e(a, ja_ldr_w_o(10, 20, 0x08));     /* rows_pad */
        ja_e(a, ja_mul(11, 10, 28));           /* rows_pad * row_bytes */
        ja_e(a, ja_add_i(11, 11, 7)); ja_e(a, 0x927DF16BU); /* align8 esc_rel */
        ja_e(a, ja_add_i(12, 20, 0x48));
        ja_e(a, ja_add_r(12, 12, 11));         /* x12 = esc_roff */
        ja_e(a, ja_add_i(13, 10, 1));
        ja_e(a, ja_lsl_i(13, 13, 2));
        ja_e(a, ja_add_i(13, 13, 7)); ja_e(a, 0x927DF1ADU); /* align8 roff_b */
        ja_e(a, ja_add_r(13, 12, 13));         /* x13 = esc_ents */
        ja_e(a, ja_ldr_w_o(14, 20, 0x04));     /* x14 = cols */
        ja_e(a, ja_ldr_w_o(15, 20, 0x1C));     /* x15 = n_esc (pad0 at 0x1C!) */
        for (int rr = 0; rr < 4; rr++) {
            char l_skip[32], l_lp[32];
            snprintf(l_skip, sizeof(l_skip), "vqe_sk_%d", rr);
            snprintf(l_lp, sizeof(l_lp), "vqe_lp_%d", rr);
            ja_e(a, ja_add_i(16, 25, rr));
            ja_e(a, ja_cmp_r(16, 26)); ja_bcond(a, JA_GE, l_skip);
            ja_e(a, ja_lsl_i(17, 16, 2));
            ja_e(a, ja_ldr_w_r(4, 12, 17));    /* es */
            ja_e(a, ja_add_i(17, 17, 4));
            ja_e(a, ja_ldr_w_r(5, 12, 17));    /* ee */
            ja_e(a, ja_cmp_r(5, 15));
            ja_e(a, 0x1A8F90A5U);              /* csel w5, w5, w15, ls */
            ja_label(a, l_lp);
            ja_e(a, ja_cmp_r(4, 5)); ja_bcond(a, JA_GE, l_skip);
            ja_e(a, ja_lsl_i(6, 4, 2));
            ja_e(a, ja_add_r(6, 13, 6));
            ja_e(a, 0x79400000U | (0U << 10) | (6U << 5) | 7U); /* ldrh w7, [x6] (col) */
            ja_e(a, ja_cmp_r(7, 14)); ja_bcond(a, JA_GE, l_skip);
            ja_e(a, 0x79400000U | (1U << 10) | (6U << 5) | 9U); /* ldrh w9, [x6, #2] (delta_f16) */
            ja_e(a, ja_fmov_sw(9, 9)); ja_e(a, ja_fcvts_h(9, 9));
            ja_e(a, ja_lsl_i(7, 7, 2));
            ja_e(a, ja_ldr_s_r(10, 24, 7));    /* orig_x[col] */
            ja_e(a, ja_fmul_s(9, 9, 10));
            ja_e(a, ja_fadd_s(20 + rr, 20 + rr, 9));
            ja_e(a, ja_add_i(4, 4, 1));
            ja_b(a, l_lp);
            ja_label(a, l_skip);
        }

        ja_label(a, "vq4_store");
        ja_e(a, ja_ldr_o(15, 31, 160));        /* first_row */
        for (int rr = 0; rr < 4; rr++) {
            char l_st[24]; snprintf(l_st, sizeof(l_st), "vq4_sd_%d", rr);
            ja_e(a, ja_add_i(16, 25, rr));
            ja_e(a, ja_cmp_r(16, 15)); ja_bcond(a, JA_LT, l_st);
            ja_e(a, ja_cmp_r(16, 26)); ja_bcond(a, JA_GE, l_st);
            ja_e(a, ja_sub_r(16, 16, 15));
            ja_e(a, ja_lsl_i(17, 16, 2));
            ja_e(a, ja_str_s_r(20 + rr, 19, 17));
            ja_label(a, l_st);
        }
        ja_e(a, ja_ldr_q(8,  31, 96));
        ja_e(a, ja_ldr_q(9,  31, 112));
        ja_e(a, ja_ldr_q(10, 31, 128));
        ja_e(a, ja_ldr_q(11, 31, 144));
        ja_e(a, ja_ldp_x(29, 30, 31, 80));
        ja_e(a, ja_ldp_x(27, 28, 31, 64));
        ja_e(a, ja_ldp_x(25, 26, 31, 48));
        ja_e(a, ja_ldp_x(23, 24, 31, 32));
        ja_e(a, ja_ldp_x(21, 22, 31, 16));
        ja_e(a, ja_ldp_x(19, 20, 31, 0));
        ja_e(a, ja_add_i(31, 31, 176));
        ja_e(a, JA_RET);

        /* ---- Fast no-op prep_x return for zero-entropy VQ4/IQ8 ---- */
        ja_label(a, "j2p_fast_ret");
        ja_e(a, JA_RET);

        /* ---- JTQ4 fast zero-entropy 4-row tile kernel (18 B/32 weights = 4.500 bpw) ----
         * x0=out, x1=w_ptr, x4=rows, x5=ti, x6=orig_x */
        ja_label(a, "jc_jtq4_vq4_4tile");
        ja_e(a, ja_sub_i(31, 31, 96));
        ja_e(a, ja_stp_x(19, 20, 31, 0));
        ja_e(a, ja_stp_x(21, 22, 31, 16));
        ja_e(a, ja_stp_x(23, 24, 31, 32));
        ja_e(a, ja_stp_x(25, 26, 31, 48));
        ja_e(a, ja_stp_x(27, 30, 31, 64));
        ja_e(a, ja_str_o(8, 31, 80));           /* first_row */
        ja_e(a, ja_mov(19, 0));
        ja_e(a, ja_add_i(20, 1, 0x28));
        ja_e(a, ja_ldr_w_o(21, 1, 0x04));      /* cols */
        ja_e(a, ja_ldr_w_o(22, 1, 0x0C));      /* cols_pad */
        ja_e(a, ja_lsr_i(22, 22, 5));          /* nb = cols_pad / 32 */
        ja_e(a, ja_lsl_i(23, 5, 2));           /* row = ti * 4 */
        ja_e(a, ja_cmp_r(23, 8));
        ja_e(a, 0x9A88A2F7U);                  /* csel x23, x23, x8, ge (clamp start >= first_row) */
        ja_e(a, ja_lsl_i(24, 5, 2));
        ja_e(a, ja_add_i(24, 24, 4));
        ja_e(a, ja_cmp_r(24, 4));
        ja_e(a, 0x9A84B318U);                  /* csel x24, x24, x4, lt */
        ja_e(a, ja_mov(25, 6));                /* orig_x */
        ja_e(a, ja_movz(26, 18, 0));
        ja_e(a, ja_mul(26, 22, 26));           /* row_bytes = nb * 18 */
        ja_label(a, "j4v_row");
        ja_e(a, ja_cmp_r(23, 24)); ja_bcond(a, JA_GE, "j4v_done");
        ja_e(a, ja_mul(9, 23, 26));
        ja_e(a, ja_add_r(9, 20, 9));           /* rp = bp0 + row * row_bytes */
        ja_e(a, ja_fmov_sw(0, 31));            /* acc = 0.0f */
        ja_e(a, ja_movz(10, 0, 0));            /* b = 0 */
        ja_label(a, "j4v_blk");
        ja_e(a, ja_cmp_r(10, 22)); ja_bcond(a, JA_GE, "j4v_st");
        ja_e(a, ja_movz(11, 18, 0));
        ja_e(a, ja_mul(11, 10, 11));
        ja_e(a, ja_add_r(11, 9, 11));          /* bp */
        ja_e(a, ja_movz(13, 0, 0));
        ja_e(a, ja_ldrh_s(12, 11, 13));        /* d_f16 */
        ja_e(a, ja_fmov_sw(1, 12));
        ja_e(a, ja_fcvts_h(1, 1));             /* s1 = d */
        ja_e(a, ja_fmov_sw(2, 31));            /* s2 = bs = 0.0f */
        ja_e(a, ja_lsl_i(14, 10, 5));          /* cbase = b * 32 */
        ja_e(a, ja_movz(15, 0, 0));            /* i = 0 */
        ja_label(a, "j4v_i");
        ja_e(a, ja_cmp_i(15, 16)); ja_bcond(a, JA_GE, "j4v_bnxt");
        ja_e(a, ja_add_i(13, 15, 2));
        ja_e(a, ja_ldrb_r(12, 11, 13));        /* pv = bp[2 + i] */
        ja_e(a, ja_add_r(13, 14, 15));         /* c0 = cbase + i */
        ja_e(a, ja_cmp_r(13, 21)); ja_bcond(a, JA_GE, "j4v_hi");
        ja_e(a, ja_movz(16, 15, 0));
        ja_e(a, 0x8A100190U);                  /* and x16, x12, x16 (#0xf) */
        ja_e(a, ja_sub_i(16, 16, 8));          /* q0 = (pv & 0xf) - 8 */
        ja_e(a, ja_scvtf_sw(3, 16));
        ja_e(a, ja_lsl_i(17, 13, 2));
        ja_e(a, ja_ldr_s_r(4, 25, 17));
        ja_e(a, ja_fmul_s(3, 3, 4));
        ja_e(a, ja_fadd_s(2, 2, 3));
        ja_label(a, "j4v_hi");
        ja_e(a, ja_add_i(13, 13, 16));         /* c1 = cbase + 16 + i */
        ja_e(a, ja_cmp_r(13, 21)); ja_bcond(a, JA_GE, "j4v_inxt");
        ja_e(a, ja_lsr_i(16, 12, 4));          /* lsr x16, x12, #4 */
        ja_e(a, ja_sub_i(16, 16, 8));          /* q1 = (pv >> 4) - 8 */
        ja_e(a, ja_scvtf_sw(3, 16));
        ja_e(a, ja_lsl_i(17, 13, 2));
        ja_e(a, ja_ldr_s_r(4, 25, 17));
        ja_e(a, ja_fmul_s(3, 3, 4));
        ja_e(a, ja_fadd_s(2, 2, 3));
        ja_label(a, "j4v_inxt");
        ja_e(a, ja_add_i(15, 15, 1));
        ja_b(a, "j4v_i");
        ja_label(a, "j4v_bnxt");
        ja_e(a, ja_fmul_s(2, 1, 2));
        ja_e(a, ja_fadd_s(0, 0, 2));
        ja_e(a, ja_add_i(10, 10, 1));
        ja_b(a, "j4v_blk");
        ja_label(a, "j4v_st");
        ja_e(a, ja_ldr_o(14, 31, 80));         /* first_row */
        ja_e(a, ja_sub_r(13, 23, 14));
        ja_e(a, ja_lsl_i(13, 13, 2));
        ja_e(a, ja_str_s_r(0, 19, 13));
        ja_e(a, ja_add_i(23, 23, 1));
        ja_b(a, "j4v_row");
        ja_label(a, "j4v_done");
        ja_e(a, ja_ldp_x(27, 30, 31, 64));
        ja_e(a, ja_ldp_x(25, 26, 31, 48));
        ja_e(a, ja_ldp_x(23, 24, 31, 32));
        ja_e(a, ja_ldp_x(21, 22, 31, 16));
        ja_e(a, ja_ldp_x(19, 20, 31, 0));
        ja_e(a, ja_add_i(31, 31, 96));
        ja_e(a, JA_RET);

        /* ---- JTQ8 fast zero-entropy 4-row tile kernel (34 B/32 weights = 8.500 bpw) ----
         * x0=out, x1=w_ptr, x4=rows, x5=ti, x6=orig_x */
        ja_label(a, "jc_jtq8_iq8_4tile");
        ja_e(a, ja_sub_i(31, 31, 96));
        ja_e(a, ja_stp_x(19, 20, 31, 0));
        ja_e(a, ja_stp_x(21, 22, 31, 16));
        ja_e(a, ja_stp_x(23, 24, 31, 32));
        ja_e(a, ja_stp_x(25, 26, 31, 48));
        ja_e(a, ja_stp_x(27, 30, 31, 64));
        ja_e(a, ja_str_o(8, 31, 80));           /* first_row */
        ja_e(a, ja_mov(19, 0));
        ja_e(a, ja_add_i(20, 1, 0x28));
        ja_e(a, ja_ldr_w_o(21, 1, 0x04));      /* cols */
        ja_e(a, ja_ldr_w_o(22, 1, 0x0C));      /* cols_pad */
        ja_e(a, ja_lsr_i(22, 22, 5));          /* nb = cols_pad / 32 */
        ja_e(a, ja_lsl_i(23, 5, 2));           /* row = ti * 4 */
        ja_e(a, ja_cmp_r(23, 8));
        ja_e(a, 0x9A88A2F7U);                  /* csel x23, x23, x8, ge (clamp start >= first_row) */
        ja_e(a, ja_lsl_i(24, 5, 2));
        ja_e(a, ja_add_i(24, 24, 4));
        ja_e(a, ja_cmp_r(24, 4));
        ja_e(a, 0x9A84B318U);                  /* csel x24, x24, x4, lt */
        ja_e(a, ja_mov(25, 6));                /* orig_x */
        ja_e(a, ja_movz(26, 34, 0));
        ja_e(a, ja_mul(26, 22, 26));           /* row_bytes = nb * 34 */
        ja_label(a, "j8v_row");
        ja_e(a, ja_cmp_r(23, 24)); ja_bcond(a, JA_GE, "j8v_done");
        ja_e(a, ja_mul(9, 23, 26));
        ja_e(a, ja_add_r(9, 20, 9));           /* rp */
        ja_e(a, ja_fmov_sw(0, 31));            /* acc = 0.0f */
        ja_e(a, ja_movz(10, 0, 0));            /* b = 0 */
        ja_label(a, "j8v_blk");
        ja_e(a, ja_cmp_r(10, 22)); ja_bcond(a, JA_GE, "j8v_st");
        ja_e(a, ja_movz(11, 34, 0));
        ja_e(a, ja_mul(11, 10, 11));
        ja_e(a, ja_add_r(11, 9, 11));          /* bp */
        ja_e(a, ja_movz(13, 0, 0));
        ja_e(a, ja_ldrh_s(12, 11, 13));        /* d_f16 */
        ja_e(a, ja_fmov_sw(1, 12));
        ja_e(a, ja_fcvts_h(1, 1));             /* s1 = d */
        ja_e(a, ja_fmov_sw(2, 31));            /* s2 = bs = 0.0f */
        ja_e(a, ja_lsl_i(14, 10, 5));          /* cbase = b * 32 */
        ja_e(a, ja_movz(15, 0, 0));            /* i = 0 */
        ja_label(a, "j8v_i");
        ja_e(a, ja_cmp_i(15, 32)); ja_bcond(a, JA_GE, "j8v_bnxt");
        ja_e(a, ja_add_r(13, 14, 15));         /* c0 = cbase + i */
        ja_e(a, ja_cmp_r(13, 21)); ja_bcond(a, JA_GE, "j8v_bnxt");
        ja_e(a, ja_add_i(16, 15, 2));
        ja_e(a, ja_ldrsb_r(12, 11, 16));       /* q = (int8_t)bp[2 + i] */
        ja_e(a, ja_scvtf_sw(3, 12));
        ja_e(a, ja_lsl_i(17, 13, 2));
        ja_e(a, ja_ldr_s_r(4, 25, 17));
        ja_e(a, ja_fmul_s(3, 3, 4));
        ja_e(a, ja_fadd_s(2, 2, 3));
        ja_e(a, ja_add_i(15, 15, 1));
        ja_b(a, "j8v_i");
        ja_label(a, "j8v_bnxt");
        ja_e(a, ja_fmul_s(2, 1, 2));
        ja_e(a, ja_fadd_s(0, 0, 2));
        ja_e(a, ja_add_i(10, 10, 1));
        ja_b(a, "j8v_blk");
        ja_label(a, "j8v_st");
        ja_e(a, ja_ldr_o(14, 31, 80));         /* first_row */
        ja_e(a, ja_sub_r(13, 23, 14));
        ja_e(a, ja_lsl_i(13, 13, 2));
        ja_e(a, ja_str_s_r(0, 19, 13));
        ja_e(a, ja_add_i(23, 23, 1));
        ja_b(a, "j8v_row");
        ja_label(a, "j8v_done");
        ja_e(a, ja_ldp_x(27, 30, 31, 64));
        ja_e(a, ja_ldp_x(25, 26, 31, 48));
        ja_e(a, ja_ldp_x(23, 24, 31, 32));
        ja_e(a, ja_ldp_x(21, 22, 31, 16));
        ja_e(a, ja_ldp_x(19, 20, 31, 0));
        ja_e(a, ja_add_i(31, 31, 96));
        ja_e(a, JA_RET);

        /* ---- JTQ2 4-row lockstep dual-bitstream tANS tile kernel ----
         * x0=out, x1=w_ptr, x2=act_i8, x3=xsc_ptr, x4=rows, x5=ti, x6=orig_x, x7=hwcap
         * Preserves x28 (global runtime ptr) and uses only caller-saved s0..s7! */
        ja_label(a, "jc_jtq2_4tile");
        ja_e(a, ja_ldr_w_o(9, 1, 0x10));       /* flags */
        ja_load_u64(a, 10, 0xA0000000ULL);
        ja_e(a, 0x8A0A012AU);                  /* and x10, x9, x10 (JTQ v11/v12 R16C4) */
        ja_cbnz(a, 10, "jc_jtq11_4tile");
        ja_load_u64(a, 10, 0x1F800000ULL);
        ja_e(a, 0x8A0A012AU);                  /* and x10, x9, x10 (JTQ v10) */
        ja_cbnz(a, 10, "jc_jtq10_4tile");
        ja_load_u64(a, 10, 0x3E0000ULL);
        ja_e(a, 0x8A0A012AU);                  /* and x10, x9, x10 (JTQ v9) */
        ja_cbnz(a, 10, "jc_jtq9_4tile");
        ja_e(a, ja_lsr_i(10, 9, 8));
        ja_e(a, ja_and_1(10, 10));
        ja_cbnz(a, 10, "jc_jtq2k_4tile");
        ja_e(a, ja_lsr_i(10, 9, 10));
        ja_e(a, ja_and_1(10, 10));
        ja_cbnz(a, 10, "jc_jtq4k_4tile");
        ja_e(a, ja_lsr_i(10, 9, 11));
        ja_e(a, ja_and_1(10, 10));
        ja_cbnz(a, 10, "jc_jtq8k_4tile");
        ja_e(a, ja_lsr_i(10, 9, 3));
        ja_e(a, ja_and_1(10, 10));
        ja_cbnz(a, 10, "jc_jtq2_vq2d_4tile");
        ja_e(a, ja_lsr_i(10, 9, 6));
        ja_e(a, ja_and_1(10, 10));
        ja_cbnz(a, 10, "jc_jtq4_vq4_4tile");
        ja_e(a, ja_lsr_i(10, 9, 7));
        ja_e(a, ja_and_1(10, 10));
        ja_cbnz(a, 10, "jc_jtq8_iq8_4tile");
        ja_e(a, ja_sub_i(31, 31, 192));
        ja_e(a, ja_stp_x(19, 20, 31, 0));
        ja_e(a, ja_stp_x(21, 22, 31, 16));
        ja_e(a, ja_stp_x(23, 24, 31, 32));
        ja_e(a, ja_stp_x(25, 26, 31, 48));
        ja_e(a, ja_stp_x(27, 30, 31, 64));
        ja_e(a, ja_str_o(0, 31, 80));          /* out */
        ja_e(a, ja_str_o(4, 31, 88));          /* end_row */
        ja_e(a, ja_str_o(5, 31, 96));          /* ti */
        ja_e(a, ja_str_o(3, 31, 112));         /* xsc_ptr */
        ja_e(a, ja_str_o(6, 31, 128));         /* orig_x */
        ja_e(a, ja_str_o(8, 31, 168));         /* first_row */

        ja_e(a, ja_ldr_w_o(19, 1, 0x04));      /* cols */
        ja_e(a, ja_str_o(19, 31, 136));
        ja_e(a, ja_ldr_w_o(20, 1, 0x08));      /* rows_pad */
        ja_e(a, ja_ldr_w_o(4, 1, 0x0C));       /* x4 = cols_pad */
        ja_e(a, ja_ldr_w_o(21, 1, 0x10));      /* flags */
        ja_e(a, ja_add_i(22, 1, 0x28));        /* x22 = tbl */
        ja_e(a, ja_add_i_lsl12(23, 1, 2));
        ja_e(a, ja_add_i(23, 23, 0x28));       /* cur = w_ptr + 0x2028 */
        ja_e(a, ja_movz(24, 0, 0));            /* d_imp = NULL */
        ja_e(a, ja_and_1(25, 21));
        ja_cbz(a, 25, "j2t_no_dimp");
        ja_e(a, ja_mov(24, 23));
        ja_e(a, ja_lsl_i(25, 4, 1));
        ja_e(a, ja_add_i(25, 25, 7));
        ja_e(a, 0x927DF339U);                  /* and x25, x25, #~7 */
        ja_e(a, ja_add_r(23, 23, 25));         /* cur += align8(cols_pad*2) */
        ja_label(a, "j2t_no_dimp");
        ja_e(a, ja_str_o(24, 31, 120));        /* save d_imp */

        /* tile_off ptr = x23; blob ptr = x23 + align8((rows_pad/4 + 1)*4) */
        ja_e(a, ja_lsr_i(25, 20, 2));
        ja_e(a, ja_add_i(25, 25, 1));
        ja_e(a, ja_lsl_i(25, 25, 2));
        ja_e(a, ja_add_i(25, 25, 7));
        ja_e(a, 0x927DF339U);                  /* and x25, x25, #~7 */
        ja_e(a, ja_add_r(26, 23, 25));         /* x26 = blob */
        ja_e(a, 0xB8607800U | (5U << 16) | (23U << 5) | 24U); /* ldr w24, [x23, x5, lsl #2] */
        ja_e(a, ja_add_i(25, 5, 1));
        ja_e(a, 0xB8607800U | (25U << 16) | (23U << 5) | 25U); /* ldr w25, [x23, x25, lsl #2] */
        ja_e(a, ja_add_r(24, 26, 24));         /* x24 = tp */
        ja_e(a, ja_add_r(25, 26, 25));         /* x25 = te */

        /* Load tile header: s0..s3 (+0..+6), rs_ptr (+8), streamA_bytes (+16), n_pe (+20), n_fe (+22) */
        ja_e(a, 0x79400000U | (0U << 10)  | (24U << 5) | 10U); /* ldrh w10, [x24, #0] */
        ja_e(a, 0x79400000U | (1U << 10)  | (24U << 5) | 11U); /* ldrh w11, [x24, #2] */
        ja_e(a, 0x79400000U | (2U << 10)  | (24U << 5) | 12U); /* ldrh w12, [x24, #4] */
        ja_e(a, 0x79400000U | (3U << 10)  | (24U << 5) | 13U); /* ldrh w13, [x24, #6] */
        ja_e(a, ja_add_i(26, 24, 8));
        ja_e(a, ja_str_o(26, 31, 104));                        /* rs_ptr = tp + 8 */
        ja_e(a, ja_ldr_w_o(26, 24, 16));                       /* streamA_bytes */
        ja_e(a, 0x79400000U | (10U << 10) | (24U << 5) | 20U); /* w20 = n_pair_esc */
        ja_e(a, 0x79400000U | (11U << 10) | (24U << 5) | 23U); /* w23 = n_f16_esc */
        ja_e(a, ja_add_i(6, 24, 24));                          /* x6 = b0 = tp + 24 */
        ja_e(a, ja_add_r(7, 6, 26));                           /* x7 = b1 = b0 + streamA_bytes */
        ja_e(a, ja_lsl_i(23, 23, 1));
        ja_e(a, ja_sub_r(25, 25, 23));                         /* x25 = fesc */
        ja_e(a, ja_str_o(25, 31, 152));
        ja_e(a, ja_lsl_i(26, 20, 1));
        ja_e(a, ja_sub_r(25, 25, 26));                         /* x25 = pesc */
        ja_e(a, ja_str_o(25, 31, 144));

        /* Common loop state: x5=tbl, x2=act_i8, x4=cols_pad, x6=b0, x7=b1, x8=p0=0, x9=p1=0,
         * x14..x17 = acc0..3 = 0, s4..s7 = esc0..3 = 0.0f, x27 = -1 */
        ja_e(a, ja_mov(5, 22));
        ja_e(a, ja_movz(3, 0, 0));
        ja_e(a, ja_movz(8, 0, 0));
        ja_e(a, ja_movz(9, 0, 0));
        ja_e(a, ja_movz(14, 0, 0)); ja_e(a, ja_movz(15, 0, 0));
        ja_e(a, ja_movz(16, 0, 0)); ja_e(a, ja_movz(17, 0, 0));
        ja_e(a, ja_fmov_sw(4, 31)); ja_e(a, ja_fmov_sw(5, 31));
        ja_e(a, ja_fmov_sw(6, 31)); ja_e(a, ja_fmov_sw(7, 31));
        ja_e(a, 0x9280001BU);                                  /* movn x27, #0 (=-1) */

        /* Dispatch: (flags & 4) -> 1sym; (n_pair_esc == 0) -> 2sym fast; else -> 2sym esc */
        ja_e(a, ja_lsr_i(26, 21, 2));
        ja_e(a, ja_and_1(26, 26));
        ja_cbnz(a, 26, "j2t_1sym");
        ja_cbnz(a, 20, "j2t_2esc");

        /* ==== PATH 1: 2-SYM ZERO-ESCAPE ZERO-SPILL HOT LOOP ==== */
        ja_label(a, "j2t_2fast");
        ja_e(a, ja_cmp_r(3, 4)); ja_bcond(a, JA_GE, "j2t_epi");
        /* Read 64-bit bitstream windows A and B */
        ja_e(a, ja_lsr_i(25, 8, 3));
        ja_e(a, 0xF8606800U | (25U << 16) | (6U << 5) | 0U);   /* ldr x0, [x6, x25] */
        ja_e(a, 0x92400919U);                                  /* and x25, x8, #7 */
        ja_e(a, ja_lsrv(0, 0, 25));
        ja_e(a, ja_lsr_i(25, 9, 3));
        ja_e(a, 0xF8606800U | (25U << 16) | (7U << 5) | 1U);   /* ldr x1, [x7, x25] */
        ja_e(a, 0x92400939U);                                  /* and x25, x9, #7 */
        ja_e(a, ja_lsrv(1, 1, 25));
        /* Load activation pair x0_val, x1_val (signed i8 -> i64) */
        ja_e(a, ja_add_i(29, 3, 1));
        ja_e(a, ja_ldrsb_r(23, 2, 3));
        ja_e(a, ja_ldrsb_r(24, 2, 29));
        /* 4 independent L1D table lookups */
        ja_e(a, 0xB8607800U | (10U << 16) | (5U << 5) | 19U);  /* e0 = tbl[s0] */
        ja_e(a, 0xB8607800U | (11U << 16) | (5U << 5) | 20U);  /* e1 = tbl[s1] */
        ja_e(a, 0xB8607800U | (12U << 16) | (5U << 5) | 21U);  /* e2 = tbl[s2] */
        ja_e(a, 0xB8607800U | (13U << 16) | (5U << 5) | 22U);  /* e3 = tbl[s3] */
        /* Lane 0 (stream A) */
        ja_e(a, 0x93505E79U);                                  /* sbfx x25, x19, #16, #8 */
        ja_e(a, 0x93587E7AU);                                  /* sbfx x26, x19, #24, #8 */
        ja_e(a, 0x9B000000U | (23U << 16) | (14U << 10) | (25U << 5) | 14U);
        ja_e(a, 0x9B000000U | (24U << 16) | (14U << 10) | (26U << 5) | 14U);
        ja_e(a, 0xD34B3A79U);                                  /* ubfx x25, x19, #11, #4 */
        ja_e(a, 0x92402A7AU);                                  /* and x26, x19, #0x7ff */
        ja_e(a, 0x9AC02000U | (25U << 16) | (27U << 5) | 29U); /* lslv x29, x27, x25 */
        ja_e(a, 0x8A200000U | (29U << 16) | (0U << 5)  | 29U); /* bic x29, x0, x29 */
        ja_e(a, ja_add_r(10, 26, 29));
        ja_e(a, ja_lsrv(0, 0, 25));
        ja_e(a, ja_add_r(8, 8, 25));
        /* Lane 1 (stream A) */
        ja_e(a, 0x93505E99U);
        ja_e(a, 0x93587E9AU);
        ja_e(a, 0x9B000000U | (23U << 16) | (15U << 10) | (25U << 5) | 15U);
        ja_e(a, 0x9B000000U | (24U << 16) | (15U << 10) | (26U << 5) | 15U);
        ja_e(a, 0xD34B3A99U);
        ja_e(a, 0x92402A9AU);
        ja_e(a, 0x9AC02000U | (25U << 16) | (27U << 5) | 29U);
        ja_e(a, 0x8A200000U | (29U << 16) | (0U << 5)  | 29U);
        ja_e(a, ja_add_r(11, 26, 29));
        ja_e(a, ja_add_r(8, 8, 25));
        /* Lane 2 (stream B) */
        ja_e(a, 0x93505EB9U);
        ja_e(a, 0x93587EBAU);
        ja_e(a, 0x9B000000U | (23U << 16) | (16U << 10) | (25U << 5) | 16U);
        ja_e(a, 0x9B000000U | (24U << 16) | (16U << 10) | (26U << 5) | 16U);
        ja_e(a, 0xD34B3AB9U);
        ja_e(a, 0x92402ABAU);
        ja_e(a, 0x9AC02000U | (25U << 16) | (27U << 5) | 29U);
        ja_e(a, 0x8A200000U | (29U << 16) | (1U << 5)  | 29U); /* bic x29, x1, x29 */
        ja_e(a, ja_add_r(12, 26, 29));
        ja_e(a, ja_lsrv(1, 1, 25));
        ja_e(a, ja_add_r(9, 9, 25));
        /* Lane 3 (stream B) */
        ja_e(a, 0x93505ED9U);
        ja_e(a, 0x93587EDAU);
        ja_e(a, 0x9B000000U | (23U << 16) | (17U << 10) | (25U << 5) | 17U);
        ja_e(a, 0x9B000000U | (24U << 16) | (17U << 10) | (26U << 5) | 17U);
        ja_e(a, 0xD34B3AD9U);
        ja_e(a, 0x92402ADAU);
        ja_e(a, 0x9AC02000U | (25U << 16) | (27U << 5) | 29U);
        ja_e(a, 0x8A200000U | (29U << 16) | (1U << 5)  | 29U);
        ja_e(a, ja_add_r(13, 26, 29));
        ja_e(a, ja_add_r(9, 9, 25));
        ja_e(a, ja_add_i(3, 3, 2));
        ja_b(a, "j2t_2fast");

        /* ==== PATH 2: 2-SYM WITH INLINE PAIR/FP16 ESCAPES ==== */
        ja_label(a, "j2t_2esc");
        ja_e(a, ja_ldr_o(20, 31, 144));        /* x20 = pesc */
        ja_e(a, ja_ldr_o(21, 31, 152));        /* x21 = fesc */
        ja_e(a, ja_ldr_o(22, 31, 136));        /* x22 = cols */
        ja_label(a, "j2e_lp");
        ja_e(a, ja_cmp_r(3, 4)); ja_bcond(a, JA_GE, "j2t_epi");
        ja_e(a, ja_lsr_i(25, 8, 3));
        ja_e(a, 0xF8606800U | (25U << 16) | (6U << 5) | 0U);
        ja_e(a, 0x92400919U);
        ja_e(a, ja_lsrv(0, 0, 25));
        ja_e(a, ja_lsr_i(25, 9, 3));
        ja_e(a, 0xF8606800U | (25U << 16) | (7U << 5) | 1U);
        ja_e(a, 0x92400939U);
        ja_e(a, ja_lsrv(1, 1, 25));
        ja_e(a, ja_add_i(29, 3, 1));
        ja_e(a, ja_ldrsb_r(23, 2, 3));
        ja_e(a, ja_ldrsb_r(24, 2, 29));
        for (int jl = 0; jl < 4; jl++) {
            int sreg = 10 + jl, areg = 14 + jl, wreg = (jl < 2) ? 0 : 1, preg = (jl < 2) ? 8 : 9;
            char lb_ok[24], lb_f0[24], lb_d0[24], lb_c1[24], lb_f1[24], lb_d1[24], lb_up[24];
            snprintf(lb_ok, sizeof(lb_ok), "j2e_ok_%d", jl);
            snprintf(lb_f0, sizeof(lb_f0), "j2e_f0_%d", jl);
            snprintf(lb_d0, sizeof(lb_d0), "j2e_d0_%d", jl);
            snprintf(lb_c1, sizeof(lb_c1), "j2e_c1_%d", jl);
            snprintf(lb_f1, sizeof(lb_f1), "j2e_f1_%d", jl);
            snprintf(lb_d1, sizeof(lb_d1), "j2e_d1_%d", jl);
            snprintf(lb_up, sizeof(lb_up), "j2e_up_%d", jl);
            ja_e(a, 0xB8607800U | ((uint32_t)sreg << 16) | (5U << 5) | 19U);
            ja_e(a, 0x93505E79U);                                      /* sbfx x25, x19, #16, #8 */
            ja_e(a, 0xB102033FU);                                      /* cmn x25, #128 */
            ja_bcond(a, JA_NE, lb_ok);
            /* Cold escape pair: pq0 = [x20, 0], pq1 = [x20, 1]; x20 += 2 */
            ja_e(a, ja_ldrsb_o(25, 20, 0));
            ja_e(a, ja_ldrsb_o(26, 20, 1));
            ja_e(a, ja_add_i(20, 20, 2));
            ja_e(a, ja_str_o(26, 31, 160));                            /* save pq1 */
            ja_e(a, 0xB102033FU); ja_bcond(a, JA_EQ, lb_f0);
            ja_e(a, 0x9B000000U | (23U << 16) | ((uint32_t)areg << 10) | (25U << 5) | (uint32_t)areg);
            ja_b(a, lb_c1);
            ja_label(a, lb_f0);
            /* FP16 escape for col c0 = x3 */
            ja_e(a, ja_fmov_sw(1, 31));                                /* x_f = 0.0f */
            ja_e(a, ja_cmp_r(3, 22)); ja_bcond(a, JA_GE, lb_d0);
            ja_e(a, ja_ldr_o(25, 31, 128));                            /* orig_x */
            ja_e(a, ja_lsl_i(29, 3, 2));
            ja_e(a, ja_ldr_s_r(1, 25, 29));
            ja_e(a, ja_ldr_o(25, 31, 120));                            /* d_imp */
            ja_cbz(a, 25, lb_d0);
            ja_e(a, ja_ldrh_s(29, 25, 3));
            ja_e(a, ja_fmov_sw(2, 29)); ja_e(a, ja_fcvts_h(2, 2));
            ja_e(a, ja_fcmp0_s(2)); ja_bcond(a, JA_EQ, lb_d0);
            ja_e(a, ja_fdiv_s(1, 1, 2));
            ja_label(a, lb_d0);
            ja_e(a, 0x79400000U | (21U << 5) | 29U);                   /* ldrh w29, [x21] */
            ja_e(a, ja_add_i(21, 21, 2));
            ja_e(a, ja_fmov_sw(0, 29)); ja_e(a, ja_fcvts_h(0, 0));
            ja_e(a, ja_fmul_s(0, 0, 1));
            ja_e(a, ja_fadd_s(4 + jl, 4 + jl, 0));
            ja_label(a, lb_c1);
            ja_e(a, ja_ldr_o(26, 31, 160));                            /* reload pq1 */
            ja_e(a, 0xB102035FU); ja_bcond(a, JA_EQ, lb_f1);
            ja_e(a, 0x9B000000U | (24U << 16) | ((uint32_t)areg << 10) | (26U << 5) | (uint32_t)areg);
            ja_b(a, lb_up);
            ja_label(a, lb_f1);
            /* FP16 escape for col c1 = x3 + 1 */
            ja_e(a, ja_add_i(26, 3, 1));
            ja_e(a, ja_fmov_sw(1, 31));
            ja_e(a, ja_cmp_r(26, 22)); ja_bcond(a, JA_GE, lb_d1);
            ja_e(a, ja_ldr_o(25, 31, 128));
            ja_e(a, ja_lsl_i(29, 26, 2));
            ja_e(a, ja_ldr_s_r(1, 25, 29));
            ja_e(a, ja_ldr_o(25, 31, 120));
            ja_cbz(a, 25, lb_d1);
            ja_e(a, ja_ldrh_s(29, 25, 26));
            ja_e(a, ja_fmov_sw(2, 29)); ja_e(a, ja_fcvts_h(2, 2));
            ja_e(a, ja_fcmp0_s(2)); ja_bcond(a, JA_EQ, lb_d1);
            ja_e(a, ja_fdiv_s(1, 1, 2));
            ja_label(a, lb_d1);
            ja_e(a, 0x79400000U | (21U << 5) | 29U);
            ja_e(a, ja_add_i(21, 21, 2));
            ja_e(a, ja_fmov_sw(0, 29)); ja_e(a, ja_fcvts_h(0, 0));
            ja_e(a, ja_fmul_s(0, 0, 1));
            ja_e(a, ja_fadd_s(4 + jl, 4 + jl, 0));
            ja_b(a, lb_up);
            ja_label(a, lb_ok);
            ja_e(a, 0x93587E7AU);                                      /* sbfx x26, x19, #24, #8 */
            ja_e(a, 0x9B000000U | (23U << 16) | ((uint32_t)areg << 10) | (25U << 5) | (uint32_t)areg);
            ja_e(a, 0x9B000000U | (24U << 16) | ((uint32_t)areg << 10) | (26U << 5) | (uint32_t)areg);
            ja_label(a, lb_up);
            ja_e(a, 0xD34B3A79U);                                      /* nb */
            ja_e(a, 0x92402A7AU);                                      /* base */
            ja_e(a, 0x9AC02000U | (25U << 16) | (27U << 5) | 29U);
            ja_e(a, 0x8A200000U | (29U << 16) | ((uint32_t)wreg << 5) | 29U);
            ja_e(a, ja_add_r(sreg, 26, 29));
            if (jl == 0 || jl == 2) ja_e(a, ja_lsrv(wreg, wreg, 25));
            ja_e(a, ja_add_r(preg, preg, 25));
        }
        ja_e(a, ja_add_i(3, 3, 2));
        ja_b(a, "j2e_lp");

        /* ==== PATH 3: 1-SYM (j4/j5/j6) WITH INLINE FP16 ESCAPES ==== */
        ja_label(a, "j2t_1sym");
        ja_e(a, ja_ldr_o(21, 31, 152));        /* x21 = fesc */
        ja_e(a, ja_ldr_o(22, 31, 136));        /* x22 = cols */
        ja_label(a, "j1e_lp");
        ja_e(a, ja_cmp_r(3, 4)); ja_bcond(a, JA_GE, "j2t_epi");
        ja_e(a, ja_lsr_i(25, 8, 3));
        ja_e(a, 0xF8606800U | (25U << 16) | (6U << 5) | 0U);
        ja_e(a, 0x92400919U);
        ja_e(a, ja_lsrv(0, 0, 25));
        ja_e(a, ja_lsr_i(25, 9, 3));
        ja_e(a, 0xF8606800U | (25U << 16) | (7U << 5) | 1U);
        ja_e(a, 0x92400939U);
        ja_e(a, ja_lsrv(1, 1, 25));
        ja_e(a, ja_ldrsb_r(23, 2, 3));
        for (int jl = 0; jl < 4; jl++) {
            int sreg = 10 + jl, areg = 14 + jl, wreg = (jl < 2) ? 0 : 1, preg = (jl < 2) ? 8 : 9;
            char lb_ok[24], lb_d0[24], lb_up[24];
            snprintf(lb_ok, sizeof(lb_ok), "j1e_ok_%d", jl);
            snprintf(lb_d0, sizeof(lb_d0), "j1e_d0_%d", jl);
            snprintf(lb_up, sizeof(lb_up), "j1e_up_%d", jl);
            ja_e(a, 0xB8607800U | ((uint32_t)sreg << 16) | (5U << 5) | 19U);
            ja_e(a, 0x93505E79U);                                      /* q0 */
            ja_e(a, 0xB102033FU);                                      /* cmn x25, #128 */
            ja_bcond(a, JA_NE, lb_ok);
            ja_e(a, ja_fmov_sw(1, 31));
            ja_e(a, ja_cmp_r(3, 22)); ja_bcond(a, JA_GE, lb_d0);
            ja_e(a, ja_ldr_o(25, 31, 128));
            ja_e(a, ja_lsl_i(29, 3, 2));
            ja_e(a, ja_ldr_s_r(1, 25, 29));
            ja_e(a, ja_ldr_o(25, 31, 120));
            ja_cbz(a, 25, lb_d0);
            ja_e(a, ja_ldrh_s(29, 25, 3));
            ja_e(a, ja_fmov_sw(2, 29)); ja_e(a, ja_fcvts_h(2, 2));
            ja_e(a, ja_fcmp0_s(2)); ja_bcond(a, JA_EQ, lb_d0);
            ja_e(a, ja_fdiv_s(1, 1, 2));
            ja_label(a, lb_d0);
            ja_e(a, 0x79400000U | (21U << 5) | 29U);
            ja_e(a, ja_add_i(21, 21, 2));
            ja_e(a, ja_fmov_sw(0, 29)); ja_e(a, ja_fcvts_h(0, 0));
            ja_e(a, ja_fmul_s(0, 0, 1));
            ja_e(a, ja_fadd_s(4 + jl, 4 + jl, 0));
            ja_b(a, lb_up);
            ja_label(a, lb_ok);
            ja_e(a, 0x9B000000U | (23U << 16) | ((uint32_t)areg << 10) | (25U << 5) | (uint32_t)areg);
            ja_label(a, lb_up);
            ja_e(a, 0xD34B3A79U);
            ja_e(a, 0x92402A7AU);
            ja_e(a, 0x9AC02000U | (25U << 16) | (27U << 5) | 29U);
            ja_e(a, 0x8A200000U | (29U << 16) | ((uint32_t)wreg << 5) | 29U);
            ja_e(a, ja_add_r(sreg, 26, 29));
            if (jl == 0 || jl == 2) ja_e(a, ja_lsrv(wreg, wreg, 25));
            ja_e(a, ja_add_r(preg, preg, 25));
        }
        ja_e(a, ja_add_i(3, 3, 1));
        ja_b(a, "j1e_lp");

        /* ==== EPILOGUE: out[ti*4 + l] = acc[l] * (f16(rs[l]) * xs) + esc[l] ==== */
        ja_label(a, "j2t_epi");
        ja_e(a, ja_ldr_o(0, 31, 80));          /* out */
        ja_e(a, ja_ldr_o(4, 31, 88));          /* rows */
        ja_e(a, ja_ldr_o(5, 31, 96));          /* ti */
        ja_e(a, ja_ldr_o(19, 31, 104));        /* rs_ptr */
        ja_e(a, ja_ldr_o(20, 31, 112));        /* xsc_ptr */
        ja_e(a, ja_ldr_s_o(3, 20, 0));         /* s3 = xs */
        ja_e(a, ja_lsl_i(5, 5, 2));            /* base_row = ti * 4 */
        ja_e(a, ja_ldr_o(23, 31, 168));        /* first_row */
        for (int jl = 0; jl < 4; jl++) {
            char lb_sk[24];
            snprintf(lb_sk, sizeof(lb_sk), "j2t_sk_%d", jl);
            ja_e(a, ja_add_i(21, 5, (uint32_t)jl));
            ja_e(a, ja_cmp_r(21, 23)); ja_bcond(a, JA_LT, lb_sk);
            ja_e(a, ja_cmp_r(21, 4)); ja_bcond(a, JA_GE, lb_sk);
            ja_e(a, 0x79400000U | ((uint32_t)jl << 10) | (19U << 5) | 22U); /* ldrh rs[jl] */
            ja_e(a, ja_fmov_sw(1, 22));
            ja_e(a, ja_fcvts_h(1, 1));
            ja_e(a, ja_fmul_s(1, 1, 3));       /* rs[jl] * xs */
            ja_e(a, ja_scvtf_sx(0, 14 + jl));  /* (float)acc[jl] */
            ja_e(a, ja_fmul_s(0, 0, 1));
            ja_e(a, ja_fadd_s(0, 0, 4 + jl));
            ja_e(a, ja_sub_r(21, 21, 23));
            ja_e(a, ja_lsl_i(21, 21, 2));
            ja_e(a, ja_str_s_r(0, 0, 21));
            ja_label(a, lb_sk);
        }
        ja_e(a, ja_ldp_x(27, 30, 31, 64));
        ja_e(a, ja_ldp_x(25, 26, 31, 48));
        ja_e(a, ja_ldp_x(23, 24, 31, 32));
        ja_e(a, ja_ldp_x(21, 22, 31, 16));
        ja_e(a, ja_ldp_x(19, 20, 31, 0));
        ja_e(a, ja_add_i(31, 31, 192));
        ja_e(a, JA_RET);

        /* x0=out, x1=w_ptr, x2=act_ptr, x3=sc_ptr, x4=rows, x5=cols, x6=rb, x7=nt, x8=mode */
        ja_label(a, "jc_mv_pool_run");
        ja_cbz(a, 4, "mvr_empty");
        ja_e(a, ja_sub_i(31, 31, 160));
        ja_e(a, ja_stp_x(24, 25, 31, 0));
        ja_e(a, ja_stp_x(26, 27, 31, 16));
        ja_e(a, ja_stp_x(29, 30, 31, 32));
        ja_e(a, ja_stp_x(19, 20, 31, 48));
        ja_e(a, ja_stp_x(21, 22, 31, 64));
        ja_e(a, ja_stp_x(23, 28, 31, 80));
        ja_e(a, ja_str_o(22, 31, 128)); /* save caller quality mode (1=lossless, 0=fast) BEFORE overwriting x22 */
        ja_e(a, ja_mov(19, 0)); ja_e(a, ja_mov(20, 1));
        ja_e(a, ja_mov(21, 2)); ja_e(a, ja_mov(22, 3));
        ja_e(a, ja_mov(23, 4));
        ja_e(a, ja_mov(25, 7)); /* nt */
        ja_e(a, ja_stp_x(5, 6, 31, 96));
        ja_e(a, ja_str_o(8, 31, 112));
        ja_e(a, ja_movz(12, 0, 0));
        ja_e(a, ja_cmp_i(8, 33));
        ja_e(a, 0x9A8C01ECU);                  /* csel x12, x15, x12, eq (first_row only for mode 33) */
        ja_e(a, ja_add_r(13, 12, 23));         /* end_row = first_row + rows */
        ja_e(a, ja_stp_x(12, 13, 31, 136));    /* [31,136]=first_row, [31,144]=end_row */
        ja_e(a, ja_movz(15, 0, 0));
        ja_e(a, ja_str_o(15, 31, 120));
        /* Ensure 448 KB slab (8 x 16 KB slots + 40 KB act + 256 KB v9 scratch) exists */
        ja_e(a, ja_ldr_o(24, 28, 8));
        ja_cbnz(a, 24, "mvr_have_slab");
        ja_e(a, ja_movz(0, 0, 0));
        ja_load_u64(a, 1, 458752ULL);
        ja_e(a, ja_movz(2, 3, 0));
        ja_e(a, ja_movz(3, 0x22, 0));
        ja_load_i64(a, 4, -1LL);
        ja_e(a, ja_movz(5, 0, 0));
        ja_e(a, ja_movz(8, 222, 0));
        ja_e(a, JA_SVC);
        ja_e(a, ja_cmp_i(0, 0)); ja_bcond(a, JA_LT, "mvr_sgl_ld");
        ja_e(a, ja_mov(24, 0));
        ja_e(a, ja_str_o(24, 28, 8));
        ja_label(a, "mvr_have_slab");
        ja_e(a, ja_ldp_x(5, 6, 31, 96));
        ja_e(a, ja_ldr_o(8, 31, 112));
        /* For modes 3,5..15 and cols <= 32768: quantize x ONCE into slab tail (mode 30 pre-quantizes) */
        ja_e(a, ja_cmp_i(8, 31)); ja_bcond(a, JA_EQ, "mvr_jtq2_prep");
        ja_e(a, ja_cmp_i(8, 33)); ja_bcond(a, JA_EQ, "mvr_jtq2_prep");
        ja_e(a, ja_cmp_i(8, 30)); ja_bcond(a, JA_EQ, "mvr_no_qx");
        ja_e(a, ja_cmp_i(8, 3)); ja_bcond(a, JA_EQ, "mvr_qchk");
        ja_e(a, ja_cmp_i(8, 5)); ja_bcond(a, JA_LT, "mvr_no_qx");
        ja_e(a, ja_cmp_i(8, 15)); ja_bcond(a, JA_GT, "mvr_no_qx");
        ja_label(a, "mvr_qchk");
        ja_e(a, ja_ldr_o(10, 31, 128));         /* quality: 1=lossless(fp32), 0=fast(Q8+SDOT/v8NEON) */
        ja_cbnz(a, 10, "mvr_no_qx");
        ja_load_u64(a, 10, 32768ULL);
        ja_e(a, ja_cmp_r(5, 10)); ja_bcond(a, JA_GT, "mvr_no_qx");
        ja_e(a, ja_and_31(10, 5)); ja_cbnz(a, 10, "mvr_no_qx");
        ja_e(a, ja_mov(0, 21));                 /* x_f32 */
        ja_load_u64(a, 10, 0x20000ULL);
        ja_e(a, ja_add_r(1, 24, 10));           /* act_i8 */
        ja_load_u64(a, 10, 0x28000ULL);
        ja_e(a, ja_add_r(2, 24, 10));           /* act_sc */
        ja_load_u64(a, 10, 0x29000ULL);
        ja_e(a, ja_add_r(3, 24, 10));           /* act_sum */
        ja_e(a, ja_mov(4, 5));                  /* cols */
        ja_bl(a, "jc_quant_x_for_mv");
        ja_load_u64(a, 10, 0x20000ULL);
        ja_e(a, ja_add_r(21, 24, 10));          /* act_i8 */
        ja_load_u64(a, 10, 0x28000ULL);
        ja_e(a, ja_add_r(22, 24, 10));          /* act_sc */
        ja_load_u64(a, 10, 0x29000ULL);
        ja_e(a, ja_add_r(15, 24, 10));          /* act_sum */
        ja_e(a, ja_str_o(15, 31, 120));
        ja_e(a, ja_ldp_x(5, 6, 31, 96));
        ja_e(a, ja_ldr_o(8, 31, 112));
        ja_b(a, "mvr_no_qx");
        ja_label(a, "mvr_jtq2_prep");
        ja_e(a, ja_str_o(21, 31, 120));         /* slot+0x80 holds orig_x_f32 for cold escapes! */
        ja_e(a, ja_mov(0, 21));                 /* orig_x */
        ja_e(a, ja_mov(1, 20));                 /* w_ptr */
        ja_load_u64(a, 10, 0x20000ULL);
        ja_e(a, ja_add_r(2, 24, 10));           /* act_i8 */
        ja_load_u64(a, 10, 0x28000ULL);
        ja_e(a, ja_add_r(3, 24, 10));           /* xsc_ptr */
        ja_e(a, ja_mov(4, 5));                  /* cols */
        ja_e(a, ja_ldr_w_o(5, 20, 0x0C));       /* cols_pad */
        ja_load_u64(a, 6, 0x2A000ULL);
        ja_e(a, ja_add_r(6, 24, 6));           /* scratch (xr + tmp, 0x40000 B) */
        ja_bl(a, "jc_jtq2_prep_x");
        ja_load_u64(a, 10, 0x20000ULL);
        ja_e(a, ja_add_r(21, 24, 10));
        ja_load_u64(a, 10, 0x28000ULL);
        ja_e(a, ja_add_r(22, 24, 10));
        ja_e(a, ja_ldp_x(5, 6, 31, 96));
        ja_e(a, ja_ldr_o(8, 31, 112));
        ja_label(a, "mvr_no_qx");
        ja_e(a, ja_cmp_i(25, 2)); ja_bcond(a, JA_LT, "mvr_sgl");
        ja_e(a, ja_cmp_i(23, 8)); ja_bcond(a, JA_LT, "mvr_sgl");
        /* Small-matrix auto-1T threshold: skip futex/wake barrier for <1 MiB matrices
         * across ALL modes (keeps SmolLM2-135M layer projections incl. Q5_K_M on 1T). */
        ja_e(a, ja_mul(10, 23, 6));
        ja_e(a, ja_cmp_i(8, 31));
        ja_e(a, 0x9A8A20CAULL); /* csel x10, x6, x10, hs (mode 31/32 pass j_bbytes in x6) */
        ja_load_u64(a, 11, 1048576ULL);
        ja_e(a, ja_cmp_r(10, 11)); ja_bcond(a, JA_LT, "mvr_sgl");
        ja_label(a, "mvr_mw_ok");
        ja_e(a, ja_cmp_i(25, 8)); ja_bcond(a, JA_LE, "mvr_k_ok");
        ja_e(a, ja_movz(25, 8, 0));
        ja_label(a, "mvr_k_ok");
        ja_e(a, ja_ldp_x(12, 13, 31, 136));    /* x12=first_row, x13=end_row */
        ja_e(a, ja_lsr_i(14, 12, 2));          /* first_ti */
        ja_e(a, ja_add_i(10, 13, 3));
        ja_e(a, ja_lsr_i(10, 10, 2));          /* end_ti = (end_row+3)>>2 */
        ja_e(a, ja_sub_r(10, 10, 14));         /* n_tiles = end_ti - first_ti */
        ja_e(a, ja_cmp_i(8, 31));
        ja_e(a, 0x9A97214AULL); /* csel x10, x10, x23, hs */
        ja_e(a, ja_str_o(10, 24, 0x48)); /* rows_left = n_tiles (mode 31/32/33) or rows */
        ja_e(a, ja_ldr_o(15, 31, 120));  /* act_sum */
        ja_e(a, ja_movz(26, 0, 0));
        ja_label(a, "mvr_fill");
        ja_e(a, ja_cmp_r(26, 25)); ja_bcond(a, JA_GE, "mvr_spawn_init");
        ja_e(a, ja_lsl_i(11, 26, 14));
        ja_e(a, ja_add_r(27, 24, 11));
        ja_e(a, ja_str_o(19, 27, 0x00));
        ja_e(a, ja_str_o(20, 27, 0x08));
        ja_e(a, ja_str_o(21, 27, 0x10));
        ja_e(a, ja_str_o(22, 27, 0x18));
        ja_e(a, ja_add_i(14, 31, 0));
        ja_e(a, ja_str_o(14, 27, 0x20));
        ja_e(a, ja_str_o(24, 27, 0x40));
        ja_e(a, ja_str_o(8,  27, 0x50));
        ja_e(a, ja_str_o(13, 27, 0x58)); /* end_row (== rows when first_row==0) */
        ja_e(a, ja_str_o(5,  27, 0x60));
        ja_e(a, ja_str_o(6,  27, 0x68));
        ja_e(a, ja_ldr_o(14, 28, 40));
        ja_e(a, ja_str_o(14, 27, 0x70)); /* hwcap */
        ja_e(a, ja_ldr_o(14, 28, 48));
        ja_e(a, ja_str_o(14, 27, 0x78)); /* spin_budget */
        ja_e(a, ja_str_o(15, 27, 0x80)); /* act_sum */
        ja_e(a, ja_str_o(12, 27, 0x88)); /* first_row */
        ja_e(a, ja_add_i(26, 26, 1));
        ja_b(a, "mvr_fill");
        ja_label(a, "mvr_spawn_init");
        ja_e(a, ja_movz(26, 1, 0));
        ja_label(a, "mvr_spawn");
        ja_e(a, ja_cmp_r(26, 25)); ja_bcond(a, JA_GE, "mvr_parent");
        ja_e(a, ja_lsl_i(11, 26, 14));
        ja_e(a, ja_add_r(27, 24, 11));
        ja_e(a, ja_add_i(2, 27, 0x38));
        ja_e(a, ja_stlr_w(31, 2));
        ja_e(a, ja_add_i(2, 27, 0x28));
        ja_e(a, ja_ldar_w(1, 2));
        ja_e(a, ja_add_i(1, 1, 1));
        ja_e(a, ja_stlr_w(1, 2));
        ja_e(a, ja_add_i(12, 27, 0x34));
        ja_e(a, ja_ldar_w(13, 12));
        ja_cbnz(a, 13, "mvr_wake");
        ja_e(a, ja_movz(13, 1, 0));
        ja_e(a, ja_stlr_w(13, 12));
        ja_e(a, ja_mov(14, 27));
        ja_e(a, ja_movz(0, 0x0F00, 0));
        ja_e(a, ja_movk(0, 0x0005, 1));
        ja_e(a, ja_movz(1, 0x3FF0, 0));
        ja_e(a, ja_add_r(1, 27, 1));
        ja_e(a, ja_movz(2, 0, 0));
        ja_e(a, ja_movz(3, 0, 0));
        ja_e(a, ja_movz(4, 0, 0));
        ja_e(a, ja_movz(8, 220, 0));
        ja_e(a, JA_SVC);
        ja_cbz(a, 0, "mt_worker");
        ja_e(a, ja_cmp_i(0, 0)); ja_bcond(a, JA_GE, "mvr_next");
        ja_e(a, ja_add_i(12, 27, 0x34));
        ja_e(a, ja_stlr_w(31, 12));
        ja_e(a, ja_mov(14, 27));
        ja_bl(a, "jc_mv_dyn");
        ja_e(a, ja_add_i(2, 27, 0x28));
        ja_e(a, ja_ldar_w(1, 2));
        ja_e(a, ja_add_i(2, 27, 0x2C));
        ja_e(a, ja_stlr_w(1, 2));
        ja_b(a, "mvr_next");
        ja_label(a, "mvr_wake");
        ja_e(a, ja_add_i(12, 27, 0x30));
        ja_e(a, ja_ldar_w(13, 12));
        ja_cbz(a, 13, "mvr_next");
        ja_e(a, ja_add_i(0, 27, 0x28));
        ja_e(a, ja_movz(1, 129, 0));
        ja_e(a, ja_movz(2, 1, 0));
        ja_e(a, ja_movz(3, 0, 0));
        ja_e(a, ja_movz(4, 0, 0));
        ja_e(a, ja_movz(5, 0, 0));
        ja_e(a, ja_movz(8, 98, 0));
        ja_e(a, JA_SVC);
        ja_label(a, "mvr_next");
        ja_e(a, ja_add_i(26, 26, 1));
        ja_b(a, "mvr_spawn");
        ja_label(a, "mvr_parent");
        ja_e(a, ja_mov(14, 24));
        ja_bl(a, "jc_mv_dyn");
        ja_e(a, ja_movz(26, 1, 0));
        ja_label(a, "mvr_join");
        ja_e(a, ja_cmp_r(26, 25)); ja_bcond(a, JA_GE, "mvr_ret");
        ja_e(a, ja_lsl_i(11, 26, 14));
        ja_e(a, ja_add_r(27, 24, 11));
        ja_e(a, ja_add_i(2, 27, 0x28));
        ja_e(a, ja_ldar_w(13, 2));
        ja_e(a, ja_ldr_o(12, 27, 0x78)); /* adaptive spin budget */
        ja_cbz(a, 12, "mvr_wait");
        ja_label(a, "mvr_spin");
        ja_e(a, ja_add_i(2, 27, 0x2C));
        ja_e(a, ja_ldar_w(1, 2));
        ja_e(a, ja_cmp_r(1, 13)); ja_bcond(a, JA_EQ, "mvr_jdone");
        ja_e(a, 0xD503203FU);
        ja_e(a, ja_sub_i(12, 12, 1));
        ja_cbnz(a, 12, "mvr_spin");
        ja_label(a, "mvr_wait");
        ja_e(a, ja_add_i(2, 27, 0x38));
        ja_e(a, ja_movz(9, 1, 0));
        ja_e(a, ja_stlr_w(9, 2));
        ja_e(a, ja_add_i(2, 27, 0x2C));
        ja_e(a, ja_ldar_w(1, 2));
        ja_e(a, ja_cmp_r(1, 13)); ja_bcond(a, JA_EQ, "mvr_jdone");
        ja_e(a, ja_mov(0, 2));
        ja_e(a, ja_mov(2, 1));
        ja_e(a, ja_movz(1, 128, 0));
        ja_e(a, ja_movz(3, 0, 0));
        ja_e(a, ja_movz(4, 0, 0));
        ja_e(a, ja_movz(5, 0, 0));
        ja_e(a, ja_movz(8, 98, 0));
        ja_e(a, JA_SVC);
        ja_b(a, "mvr_wait");
        ja_label(a, "mvr_jdone");
        ja_e(a, ja_add_i(26, 26, 1));
        ja_b(a, "mvr_join");
        ja_label(a, "mvr_sgl_ld");
        ja_e(a, ja_ldp_x(5, 6, 31, 96));
        ja_e(a, ja_ldr_o(8, 31, 112));
        ja_e(a, ja_cmp_i(8, 31)); ja_bcond(a, JA_GE, "mvr_ret");
        ja_label(a, "mvr_sgl");
        ja_e(a, ja_ldr_o(15, 31, 120));  /* act_sum / orig_x */
        ja_e(a, ja_ldp_x(11, 13, 31, 136)); /* x11=first_row, x13=end_row */
        ja_e(a, ja_ldr_o(12, 28, 40));   /* hwcap */
        ja_e(a, ja_sub_i(31, 31, 160));
        ja_e(a, ja_str_o(19, 31, 0x00));
        ja_e(a, ja_str_o(20, 31, 0x08));
        ja_e(a, ja_str_o(21, 31, 0x10));
        ja_e(a, ja_str_o(22, 31, 0x18));
        ja_e(a, ja_add_i(14, 31, 0));
        ja_e(a, ja_str_o(14, 31, 0x40));
        ja_e(a, ja_lsr_i(9, 11, 2));     /* first_ti (keep x14 = slot!) */
        ja_e(a, ja_add_i(10, 13, 3));
        ja_e(a, ja_lsr_i(10, 10, 2));    /* end_ti */
        ja_e(a, ja_sub_r(10, 10, 9));    /* n_tiles */
        ja_e(a, ja_cmp_i(8, 31));
        ja_e(a, 0x9A97214AULL); /* csel x10, x10, x23, hs */
        ja_e(a, ja_str_o(10, 31, 0x48));
        ja_e(a, ja_str_o(8,  31, 0x50));
        ja_e(a, ja_str_o(13, 31, 0x58)); /* end_row */
        ja_e(a, ja_str_o(5,  31, 0x60));
        ja_e(a, ja_str_o(6,  31, 0x68));
        ja_e(a, ja_str_o(12, 31, 0x70)); /* hwcap */
        ja_e(a, ja_str_o(15, 31, 0x80)); /* act_sum */
        ja_e(a, ja_str_o(11, 31, 0x88)); /* first_row */
        ja_bl(a, "jc_mv_dyn");
        ja_e(a, ja_add_i(31, 31, 160));
        ja_label(a, "mvr_ret");
        ja_e(a, ja_mov(4, 23));
        ja_e(a, ja_ldp_x(23, 28, 31, 80));
        ja_e(a, ja_ldp_x(21, 22, 31, 64));
        ja_e(a, ja_ldp_x(19, 20, 31, 48));
        ja_e(a, ja_ldp_x(29, 30, 31, 32));
        ja_e(a, ja_ldp_x(26, 27, 31, 16));
        ja_e(a, ja_ldp_x(24, 25, 31, 0));
        ja_e(a, ja_add_i(31, 31, 160));
        ja_label(a, "mvr_empty");
        ja_e(a, JA_RET);

        /* jc_qkv_step(slot=x0, row=x1, end=x2) -> next_row=x0
         * Single-barrier heterogeneous QKV dispatcher preserving 4-row NEON SDOT unrolls. */
        ja_label(a, "jc_qkv_step");
        ja_e(a, ja_sub_i(31, 31, 96));
        ja_e(a, ja_stp_x(19, 20, 31, 0));
        ja_e(a, ja_stp_x(21, 22, 31, 16));
        ja_e(a, ja_stp_x(23, 24, 31, 32));
        ja_e(a, ja_stp_x(25, 26, 31, 48));
        ja_e(a, ja_str_o(27, 31, 64));
        ja_e(a, ja_stp_x(29, 30, 31, 80));
        ja_e(a, ja_ldr_o(19, 0, 0x00));     /* x19 = qkv_ctx */
        ja_e(a, ja_ldr_o(24, 0, 0x60));     /* x24 = cols */
        ja_e(a, ja_ldr_o(27, 0, 0x70));     /* x27 = hwcap */
        ja_e(a, ja_mov(21, 1));             /* x21 = row */
        ja_e(a, ja_mov(22, 2));             /* x22 = end */
        ja_e(a, ja_ldr_o(9, 19, 0x30));     /* qr */
        ja_e(a, ja_cmp_r(21, 9));
        ja_bcond(a, JA_GE, "qks_chk_k");
        ja_e(a, ja_movz(11, 0, 0));         /* seg 0 (Q) */
        ja_e(a, ja_mov(25, 21));            /* seg_r = row */
        ja_e(a, ja_mov(12, 9));             /* seg_end_all = qr */
        ja_b(a, "qks_have_seg");
        ja_label(a, "qks_chk_k");
        ja_e(a, ja_ldr_o(10, 19, 0x38));    /* kr */
        ja_e(a, ja_add_r(12, 9, 10));       /* qr + kr */
        ja_e(a, ja_cmp_r(21, 12));
        ja_bcond(a, JA_GE, "qks_seg_v");
        ja_e(a, ja_movz(11, 8, 0));         /* seg 1 (K) */
        ja_e(a, ja_sub_r(25, 21, 9));       /* seg_r = row - qr */
        ja_b(a, "qks_have_seg");
        ja_label(a, "qks_seg_v");
        ja_e(a, ja_movz(11, 16, 0));        /* seg 2 (V) */
        ja_e(a, ja_sub_r(25, 21, 12));      /* seg_r = row - (qr + kr) */
        ja_e(a, ja_ldr_o(10, 19, 0x40));    /* vr */
        ja_e(a, ja_add_r(12, 12, 10));      /* qr + kr + vr */
        ja_label(a, "qks_have_seg");
        ja_e(a, ja_cmp_r(22, 12));
        ja_bcond(a, JA_LE, "qks_end_ok");
        ja_e(a, ja_mov(22, 12));
        ja_label(a, "qks_end_ok");
        ja_e(a, ja_add_r(10, 19, 11));
        ja_e(a, ja_ldr_o(0,  10, 0x00));    /* out */
        ja_e(a, ja_ldr_o(1,  10, 0x18));    /* base */
        ja_e(a, ja_ldr_o(23, 10, 0x48));    /* seg_rb */
        ja_e(a, ja_ldr_o(20, 10, 0x60));    /* seg_mode */
        ja_e(a, ja_mul(12, 25, 23));
        ja_e(a, ja_add_r(1, 1, 12));        /* w_ptr = base + seg_r * seg_rb */
        ja_e(a, ja_mov(4, 24));             /* cols */
        ja_e(a, ja_mov(5, 25));             /* seg_r */
        ja_e(a, ja_mov(7, 27));             /* hwcap */
        /* Select activations per seg_mode */
        ja_e(a, ja_cmp_i(20, 2));
        ja_bcond(a, JA_NE, "qks_not_q8");
        ja_e(a, ja_ldr_o(2, 19, 0x88));     /* x_i8_ptr */
        ja_e(a, ja_ldr_o(3, 19, 0x90));     /* x_sc_ptr */
        ja_e(a, ja_movz(6, 0, 0));
        ja_bl(a, "jc_q8_0_row");
        ja_b(a, "qks_ret1");
        ja_label(a, "qks_not_q8");
        ja_e(a, ja_cmp_i(20, 4));
        ja_bcond(a, JA_NE, "qks_quant");
        ja_e(a, ja_ldr_o(2, 19, 0x80));     /* x_f32_ptr */
        ja_e(a, ja_movz(3, 0, 0));
        ja_e(a, ja_movz(6, 0, 0));
        ja_bl(a, "jc_f16_row");
        ja_b(a, "qks_ret1");
        ja_label(a, "qks_quant");
        ja_e(a, ja_ldr_o(26, 19, 0x98));    /* act_sum_ptr */
        ja_cbz(a, 26, "qks_fp32");
        ja_e(a, ja_ldr_o(2, 19, 0xA0));     /* slab_q8 */
        ja_e(a, ja_ldr_o(3, 19, 0xA8));     /* slab_sc */
        ja_e(a, ja_mov(6, 26));
        ja_b(a, "qks_disp");
        ja_label(a, "qks_fp32");
        ja_e(a, ja_ldr_o(2, 19, 0x80));     /* x_f32_ptr */
        ja_e(a, ja_movz(3, 0, 0));
        ja_e(a, ja_movz(6, 0, 0));
        ja_label(a, "qks_disp");
        /* Check can_4row: act_sum!=0 && ASIMDDP && (seg_end - row) >= 4 -> x15 = 1 else 0 */
        ja_e(a, ja_movz(15, 0, 0));
        ja_cbz(a, 6, "qks_d_go");
        ja_e(a, ja_lsr_i(12, 27, 20)); ja_e(a, ja_and_1(12, 12)); ja_cbz(a, 12, "qks_d_go");
        ja_e(a, ja_sub_r(12, 22, 21)); ja_e(a, ja_cmp_i(12, 4)); ja_bcond(a, JA_LT, "qks_d_go");
        ja_e(a, ja_movz(15, 1, 0));
        ja_label(a, "qks_d_go");
        ja_e(a, ja_cmp_i(20, 3)); ja_bcond(a, JA_NE, "qks_m5");
        ja_cbz(a, 15, "qks_m3_1");
        ja_e(a, ja_mov(7, 23)); ja_bl(a, "jc_q4_k_4row"); ja_b(a, "qks_ret4");
        ja_label(a, "qks_m3_1"); ja_bl(a, "jc_q4_k_row"); ja_b(a, "qks_ret1");
        ja_label(a, "qks_m5");
        ja_e(a, ja_cmp_i(20, 5)); ja_bcond(a, JA_NE, "qks_m6");
        ja_cbz(a, 15, "qks_m5_1");
        ja_e(a, ja_mov(7, 23)); ja_bl(a, "jc_q5_0_4row"); ja_b(a, "qks_ret4");
        ja_label(a, "qks_m5_1"); ja_bl(a, "jc_q5_0_row"); ja_b(a, "qks_ret1");
        ja_label(a, "qks_m6");
        ja_e(a, ja_cmp_i(20, 6)); ja_bcond(a, JA_NE, "qks_m7");
        ja_cbz(a, 15, "qks_m6_1");
        ja_e(a, ja_mov(7, 23)); ja_bl(a, "jc_q6_k_4row"); ja_b(a, "qks_ret4");
        ja_label(a, "qks_m6_1"); ja_bl(a, "jc_q6_k_row"); ja_b(a, "qks_ret1");
        ja_label(a, "qks_m7");
        ja_e(a, ja_cmp_i(20, 7)); ja_bcond(a, JA_NE, "qks_m9");
        ja_cbz(a, 15, "qks_m7_1");
        ja_e(a, ja_mov(7, 23)); ja_bl(a, "jc_q4_0_4row"); ja_b(a, "qks_ret4");
        ja_label(a, "qks_m7_1"); ja_bl(a, "jc_q4_0_row"); ja_b(a, "qks_ret1");
        ja_label(a, "qks_m9");
        ja_e(a, ja_cmp_i(20, 9)); ja_bcond(a, JA_NE, "qks_m10");
        ja_cbz(a, 15, "qks_m9_1");
        ja_e(a, ja_mov(7, 23)); ja_bl(a, "jc_q3_k_4row"); ja_b(a, "qks_ret4");
        ja_label(a, "qks_m9_1"); ja_bl(a, "jc_q3_k_row"); ja_b(a, "qks_ret1");
        ja_label(a, "qks_m10");
        ja_e(a, ja_cmp_i(20, 10)); ja_bcond(a, JA_NE, "qks_m11");
        ja_bl(a, "jc_iq4_xs_row"); ja_b(a, "qks_ret1");
        ja_label(a, "qks_m11");
        ja_e(a, ja_cmp_i(20, 11)); ja_bcond(a, JA_NE, "qks_m12");
        ja_cbz(a, 15, "qks_m11_1");
        ja_e(a, ja_mov(7, 23)); ja_bl(a, "jc_iq4_nl_4row"); ja_b(a, "qks_ret4");
        ja_label(a, "qks_m11_1"); ja_bl(a, "jc_iq4_nl_row"); ja_b(a, "qks_ret1");
        ja_label(a, "qks_m12");
        ja_e(a, ja_cmp_i(20, 12)); ja_bcond(a, JA_NE, "qks_m13");
        ja_bl(a, "jc_q4_1_row"); ja_b(a, "qks_ret1");
        ja_label(a, "qks_m13");
        ja_e(a, ja_cmp_i(20, 13)); ja_bcond(a, JA_NE, "qks_m14");
        ja_bl(a, "jc_q5_1_row"); ja_b(a, "qks_ret1");
        ja_label(a, "qks_m14");
        ja_e(a, ja_cmp_i(20, 14)); ja_bcond(a, JA_NE, "qks_m15");
        ja_cbz(a, 15, "qks_m14_1");
        ja_e(a, ja_mov(7, 23)); ja_bl(a, "jc_q5_k_4row"); ja_b(a, "qks_ret4");
        ja_label(a, "qks_m14_1"); ja_bl(a, "jc_q5_k_row"); ja_b(a, "qks_ret1");
        ja_label(a, "qks_m15");
        ja_bl(a, "jc_iq3_xxs_row");
        ja_label(a, "qks_ret1");
        ja_e(a, ja_add_i(0, 21, 1));
        ja_b(a, "qks_out");
        ja_label(a, "qks_ret4");
        ja_e(a, ja_add_i(0, 21, 4));
        ja_label(a, "qks_out");
        ja_e(a, ja_ldp_x(29, 30, 31, 80));
        ja_e(a, ja_ldr_o(27, 31, 64));
        ja_e(a, ja_ldp_x(25, 26, 31, 48));
        ja_e(a, ja_ldp_x(23, 24, 31, 32));
        ja_e(a, ja_ldp_x(21, 22, 31, 16));
        ja_e(a, ja_ldp_x(19, 20, 31, 0));
        ja_e(a, ja_add_i(31, 31, 96));
        ja_e(a, JA_RET);

        /* jc_qkv_mmap(args=x0) -> 1 if dispatched, 0 if unsupported type/alignment. Traps jc_oob on OOB. */
        ja_label(a, "jc_qkv_mmap");
        ja_e(a, ja_sub_i(31, 31, 272));
        ja_e(a, ja_stp_x(19, 20, 31, 0));
        ja_e(a, ja_stp_x(21, 22, 31, 16));
        ja_e(a, ja_stp_x(23, 24, 31, 32));
        ja_e(a, ja_stp_x(25, 26, 31, 48));
        ja_e(a, ja_str_o(27, 31, 64));
        ja_e(a, ja_stp_x(29, 30, 31, 80));
        ja_e(a, ja_mov(19, 0));             /* x19 = args */
        ja_e(a, ja_add_i(20, 31, 96));      /* x20 = qkv_ctx (176 B) */
        ja_e(a, ja_ldr_o(9, 19, 0x18));     /* desc */
        ja_e(a, ja_ldr_o(21, 9, 9 * 8));    /* cols */
        ja_e(a, ja_cmp_i(21, 1)); ja_bcond(a, JA_LT, "jc_oob");
        ja_e(a, ja_ldr_o(10, 19, 0x60));    /* len_x */
        ja_e(a, ja_cmp_r(21, 10)); ja_bcond(a, JA_GT, "jc_oob");
        ja_e(a, ja_ldr_o(22, 9, 10 * 8));   /* use_q8 */
        ja_e(a, ja_ldr_o(10, 19, 0x20));    /* meta */
        ja_e(a, ja_ldr_o(23, 10, 8));       /* mmap_sz */
        ja_e(a, ja_ldr_o(24, 10, 16));      /* mmap_addr */
        /* Populate ctx pointers */
        ja_e(a, ja_ldr_o(10, 19, 0x00)); ja_e(a, ja_str_o(10, 20, 0x00));
        ja_e(a, ja_ldr_o(10, 19, 0x08)); ja_e(a, ja_str_o(10, 20, 0x08));
        ja_e(a, ja_ldr_o(10, 19, 0x10)); ja_e(a, ja_str_o(10, 20, 0x10));
        ja_e(a, ja_str_o(22, 20, 0x78));
        ja_e(a, ja_ldr_o(10, 19, 0x28)); ja_e(a, ja_str_o(10, 20, 0x80)); /* x_f32 */
        ja_e(a, ja_ldr_o(10, 19, 0x30)); ja_e(a, ja_str_o(10, 20, 0x88)); /* x_i8 */
        ja_e(a, ja_ldr_o(10, 19, 0x38)); ja_e(a, ja_str_o(10, 20, 0x90)); /* x_sc */
        ja_e(a, ja_movz(10, 0, 0));
        ja_e(a, ja_str_o(10, 20, 0x98)); /* act_sum = 0 */
        ja_e(a, ja_str_o(10, 20, 0xA0)); /* slab_q8 = 0 */
        ja_e(a, ja_str_o(10, 20, 0xA8)); /* slab_sc = 0 */
        ja_e(a, ja_movz(25, 0, 0));      /* need_qx bitmask */
        ja_e(a, ja_movz(26, 0, 0));      /* total_rows */
        ja_e(a, ja_movz(27, 0, 0));      /* total_bytes */
        /* x16 = ok_all (1 if mmap_addr != 0 else 0) */
        ja_e(a, ja_movz(16, 0, 0));
        ja_cbz(a, 24, "qkm_s_init");
        ja_e(a, ja_movz(16, 1, 0));
        ja_label(a, "qkm_s_init");
        /* Save ok_all/total_rows/total_bytes? Use x16=ok_all, x17=s (0..2), x26=total_rows, x27=total_bytes */
        ja_e(a, ja_movz(17, 0, 0));
        ja_label(a, "qkm_seg");
        ja_e(a, ja_cmp_i(17, 3)); ja_bcond(a, JA_GE, "qkm_seg_done");
        ja_e(a, ja_ldr_o(9, 19, 0x18));      /* desc */
        ja_e(a, ja_movz(10, 24, 0));
        ja_e(a, ja_mul(10, 17, 10));
        ja_e(a, ja_add_r(9, 9, 10));         /* &desc[s*3] */
        ja_e(a, ja_ldr_o(11, 9, 0));         /* off */
        ja_e(a, ja_ldr_o(12, 9, 8));         /* ttype */
        ja_e(a, ja_ldr_o(13, 9, 16));        /* rows */
        ja_e(a, ja_cmp_i(11, 0)); ja_bcond(a, JA_LT, "jc_oob");
        ja_e(a, ja_cmp_i(13, 0)); ja_bcond(a, JA_LT, "jc_oob");
        ja_e(a, ja_lsl_i(14, 17, 3));        /* s*8 */
        ja_e(a, ja_add_r(15, 19, 14));
        ja_e(a, ja_ldr_o(15, 15, 0x40));     /* len_out[s] */
        ja_e(a, ja_cmp_r(13, 15)); ja_bcond(a, JA_GT, "jc_oob");
        /* Map ttype (x12) -> mode (x0), blk_n (x1), blk_b (x2) */
        ja_e(a, ja_movz(0, 0, 0));
        ja_e(a, ja_cmp_i(12, 1));  ja_bcond(a, JA_NE, "qkt_2");  ja_e(a, ja_movz(0, 4, 0));  ja_e(a, ja_movz(1, 16, 0));  ja_e(a, ja_movz(2, 32, 0));  ja_b(a, "qkt_ok");
        ja_label(a, "qkt_2");
        ja_e(a, ja_cmp_i(12, 2));  ja_bcond(a, JA_NE, "qkt_3");  ja_e(a, ja_movz(0, 7, 0));  ja_e(a, ja_movz(1, 32, 0));  ja_e(a, ja_movz(2, 18, 0));  ja_b(a, "qkt_ok");
        ja_label(a, "qkt_3");
        ja_e(a, ja_cmp_i(12, 3));  ja_bcond(a, JA_NE, "qkt_6");  ja_e(a, ja_movz(0, 12, 0)); ja_e(a, ja_movz(1, 32, 0));  ja_e(a, ja_movz(2, 20, 0));  ja_b(a, "qkt_ok");
        ja_label(a, "qkt_6");
        ja_e(a, ja_cmp_i(12, 6));  ja_bcond(a, JA_NE, "qkt_7");  ja_e(a, ja_movz(0, 5, 0));  ja_e(a, ja_movz(1, 32, 0));  ja_e(a, ja_movz(2, 22, 0));  ja_b(a, "qkt_ok");
        ja_label(a, "qkt_7");
        ja_e(a, ja_cmp_i(12, 7));  ja_bcond(a, JA_NE, "qkt_8");  ja_e(a, ja_movz(0, 13, 0)); ja_e(a, ja_movz(1, 32, 0));  ja_e(a, ja_movz(2, 24, 0));  ja_b(a, "qkt_ok");
        ja_label(a, "qkt_8");
        ja_e(a, ja_cmp_i(12, 8));  ja_bcond(a, JA_NE, "qkt_11"); ja_e(a, ja_movz(0, 2, 0));  ja_e(a, ja_movz(1, 32, 0));  ja_e(a, ja_movz(2, 34, 0));  ja_b(a, "qkt_ok");
        ja_label(a, "qkt_11");
        ja_e(a, ja_cmp_i(12, 11)); ja_bcond(a, JA_NE, "qkt_12"); ja_e(a, ja_movz(0, 9, 0));  ja_e(a, ja_movz(1, 256, 0)); ja_e(a, ja_movz(2, 110, 0)); ja_b(a, "qkt_ok");
        ja_label(a, "qkt_12");
        ja_e(a, ja_cmp_i(12, 12)); ja_bcond(a, JA_NE, "qkt_13"); ja_e(a, ja_movz(0, 3, 0));  ja_e(a, ja_movz(1, 256, 0)); ja_e(a, ja_movz(2, 144, 0)); ja_b(a, "qkt_ok");
        ja_label(a, "qkt_13");
        ja_e(a, ja_cmp_i(12, 13)); ja_bcond(a, JA_NE, "qkt_14"); ja_e(a, ja_movz(0, 14, 0)); ja_e(a, ja_movz(1, 256, 0)); ja_e(a, ja_movz(2, 176, 0)); ja_b(a, "qkt_ok");
        ja_label(a, "qkt_14");
        ja_e(a, ja_cmp_i(12, 14)); ja_bcond(a, JA_NE, "qkt_18"); ja_e(a, ja_movz(0, 6, 0));  ja_e(a, ja_movz(1, 256, 0)); ja_e(a, ja_movz(2, 210, 0)); ja_b(a, "qkt_ok");
        ja_label(a, "qkt_18");
        ja_e(a, ja_cmp_i(12, 18)); ja_bcond(a, JA_NE, "qkt_20"); ja_e(a, ja_movz(0, 15, 0)); ja_e(a, ja_movz(1, 256, 0)); ja_e(a, ja_movz(2, 98, 0));  ja_b(a, "qkt_ok");
        ja_label(a, "qkt_20");
        ja_e(a, ja_cmp_i(12, 20)); ja_bcond(a, JA_NE, "qkt_23"); ja_e(a, ja_movz(0, 11, 0)); ja_e(a, ja_movz(1, 32, 0));  ja_e(a, ja_movz(2, 18, 0));  ja_b(a, "qkt_ok");
        ja_label(a, "qkt_23");
        ja_e(a, ja_cmp_i(12, 23)); ja_bcond(a, JA_NE, "qkt_bad"); ja_e(a, ja_movz(0, 10, 0)); ja_e(a, ja_movz(1, 256, 0)); ja_e(a, ja_movz(2, 136, 0)); ja_b(a, "qkt_ok");
        ja_label(a, "qkt_bad");
        ja_e(a, ja_movz(16, 0, 0));
        ja_b(a, "qkm_seg_nxt");
        ja_label(a, "qkt_ok");
        /* Check cols % blk_n == 0 (all blk_n are powers of 2!) */
        ja_e(a, ja_sub_i(3, 1, 1));
        ja_e(a, ja_and_r(3, 21, 3));
        ja_cbz(a, 3, "qkt_al");
        ja_e(a, ja_movz(16, 0, 0));
        ja_b(a, "qkm_seg_nxt");
        ja_label(a, "qkt_al");
        /* rb = (cols / blk_n) * blk_b */
        ja_e(a, ja_udiv(3, 21, 1));
        ja_e(a, ja_mul(3, 3, 2));           /* x3 = rb */
        /* Check mmap range bounds */
        ja_e(a, ja_cmp_r(11, 23)); ja_bcond(a, JA_GT, "jc_oob");
        ja_cbz(a, 13, "qkm_rng_ok");
        ja_e(a, ja_sub_r(4, 23, 11));       /* sz - off */
        ja_e(a, ja_udiv(4, 4, 13));         /* (sz - off) / rows */
        ja_e(a, ja_cmp_r(3, 4)); ja_bcond(a, JA_GT, "jc_oob");
        ja_label(a, "qkm_rng_ok");
        /* Check q8 buffers if ttype==8 && use_q8==1; mark need_qx if needed */
        ja_e(a, ja_cmp_i(0, 2)); ja_bcond(a, JA_NE, "qkm_n_q8");
        ja_e(a, ja_cmp_i(22, 1)); ja_bcond(a, JA_NE, "qkm_q8_gen");
        ja_e(a, ja_ldr_o(4, 19, 0x68));     /* len_i8 */
        ja_e(a, ja_cmp_r(21, 4)); ja_bcond(a, JA_GT, "jc_oob");
        ja_e(a, ja_ldr_o(4, 19, 0x70));     /* len_sc */
        ja_e(a, ja_lsr_i(5, 21, 5));
        ja_e(a, ja_cmp_r(5, 4)); ja_bcond(a, JA_GT, "jc_oob");
        ja_b(a, "qkm_store");
        ja_label(a, "qkm_q8_gen");
        ja_e(a, ja_movz(4, 2, 0));
        ja_e(a, ja_orr_r(25, 25, 4));
        ja_b(a, "qkm_store");
        ja_label(a, "qkm_n_q8");
        ja_e(a, ja_cmp_i(0, 4)); ja_bcond(a, JA_EQ, "qkm_store");
        ja_e(a, ja_ldr_o(4, 19, 0x78));     /* quality: 1=lossless, 0=fast */
        ja_cbnz(a, 4, "qkm_store");
        ja_e(a, ja_movz(4, 1, 0));
        ja_e(a, ja_orr_r(25, 25, 4));
        ja_label(a, "qkm_store");
        ja_e(a, ja_add_r(15, 20, 14));
        ja_e(a, ja_add_r(4, 24, 11));       /* base = mmap_addr + off */
        ja_e(a, ja_str_o(4,  15, 0x18));
        ja_e(a, ja_str_o(13, 15, 0x30));
        ja_e(a, ja_str_o(3,  15, 0x48));
        ja_e(a, ja_str_o(0,  15, 0x60));
        ja_e(a, ja_add_r(26, 26, 13));      /* total_rows += rows */
        ja_e(a, ja_mul(4, 13, 3));
        ja_e(a, ja_add_r(27, 27, 4));       /* total_bytes += rows * rb */
        ja_label(a, "qkm_seg_nxt");
        ja_e(a, ja_add_i(17, 17, 1));
        ja_b(a, "qkm_seg");
        ja_label(a, "qkm_seg_done");
        ja_cbz(a, 16, "qkm_ret0");
        ja_cbz(a, 26, "qkm_ret1");
        /* Ensure slab + quantize x_f32 ONCE if need_qx != 0 && cols <= 32768 && (cols & 31) == 0 */
        ja_cbz(a, 25, "qkm_call");
        ja_load_u64(a, 10, 32768ULL);
        ja_e(a, ja_cmp_r(21, 10)); ja_bcond(a, JA_GT, "qkm_no_slab");
        ja_e(a, ja_and_31(10, 21)); ja_cbnz(a, 10, "qkm_no_slab");
        ja_e(a, ja_ldr_o(24, 28, 8));
        ja_cbnz(a, 24, "qkm_have_slab");
        ja_e(a, ja_movz(0, 0, 0));
        ja_load_u64(a, 1, 458752ULL);
        ja_e(a, ja_movz(2, 3, 0));
        ja_e(a, ja_movz(3, 0x22, 0));
        ja_load_i64(a, 4, -1LL);
        ja_e(a, ja_movz(5, 0, 0));
        ja_e(a, ja_movz(8, 222, 0));
        ja_e(a, JA_SVC);
        ja_e(a, ja_cmp_i(0, 0)); ja_bcond(a, JA_LT, "qkm_no_slab");
        ja_e(a, ja_mov(24, 0));
        ja_e(a, ja_str_o(24, 28, 8));
        ja_label(a, "qkm_have_slab");
        ja_e(a, ja_ldr_o(0, 20, 0x80));     /* x_f32 */
        ja_load_u64(a, 10, 0x20000ULL); ja_e(a, ja_add_r(1, 24, 10));
        ja_load_u64(a, 10, 0x28000ULL); ja_e(a, ja_add_r(2, 24, 10));
        ja_load_u64(a, 10, 0x29000ULL); ja_e(a, ja_add_r(3, 24, 10));
        ja_e(a, ja_mov(4, 21));
        ja_bl(a, "jc_quant_x_for_mv");
        ja_load_u64(a, 10, 0x20000ULL); ja_e(a, ja_add_r(11, 24, 10)); ja_e(a, ja_str_o(11, 20, 0xA0));
        ja_load_u64(a, 10, 0x28000ULL); ja_e(a, ja_add_r(12, 24, 10)); ja_e(a, ja_str_o(12, 20, 0xA8));
        ja_e(a, ja_and_1(10, 25)); ja_cbz(a, 10, "qkm_chk_b1");
        ja_load_u64(a, 10, 0x29000ULL); ja_e(a, ja_add_r(13, 24, 10)); ja_e(a, ja_str_o(13, 20, 0x98));
        ja_label(a, "qkm_chk_b1");
        ja_e(a, ja_lsr_i(10, 25, 1)); ja_e(a, ja_and_1(10, 10)); ja_cbz(a, 10, "qkm_call");
        ja_e(a, ja_str_o(11, 20, 0x88));    /* qkv_ctx.x_i8 = slab_q8 */
        ja_e(a, ja_str_o(12, 20, 0x90));    /* qkv_ctx.x_sc = slab_sc */
        ja_b(a, "qkm_call");
        ja_label(a, "qkm_no_slab");
        ja_e(a, ja_lsr_i(10, 25, 1)); ja_e(a, ja_and_1(10, 10));
        ja_cbnz(a, 10, "qkm_ret0");
        ja_label(a, "qkm_call");
        /* avg_rb = (total_bytes + total_rows - 1) / total_rows */
        ja_e(a, ja_add_r(6, 27, 26));
        ja_e(a, ja_sub_i(6, 6, 1));
        ja_e(a, ja_udiv(6, 6, 26));
        /* nt = (len_desc >= 12 && desc[11] > 0) ? desc[11] : 1 */
        ja_e(a, ja_movz(7, 1, 0));
        ja_e(a, ja_ldr_o(10, 19, 0x58));    /* len_desc */
        ja_e(a, ja_cmp_i(10, 12)); ja_bcond(a, JA_LT, "qkm_nt_ok");
        ja_e(a, ja_ldr_o(9, 19, 0x18));     /* desc */
        ja_e(a, ja_ldr_o(10, 9, 11 * 8));   /* desc[11] */
        ja_e(a, ja_cmp_i(10, 1)); ja_bcond(a, JA_LT, "qkm_nt_ok");
        ja_e(a, ja_mov(7, 10));
        ja_label(a, "qkm_nt_ok");
        ja_e(a, ja_mov(0, 20));             /* qkv_ctx */
        ja_e(a, ja_movz(1, 0, 0));
        ja_e(a, ja_movz(2, 0, 0));
        ja_e(a, ja_movz(3, 0, 0));
        ja_e(a, ja_mov(4, 26));             /* total_rows */
        ja_e(a, ja_mov(5, 21));             /* cols */
        ja_e(a, ja_movz(8, 30, 0));         /* mode 30 = QKV fused */
        ja_bl(a, "jc_mv_pool_run");
        ja_label(a, "qkm_ret1");
        ja_e(a, ja_movz(0, 1, 0));
        ja_b(a, "qkm_out");
        ja_label(a, "qkm_ret0");
        ja_e(a, ja_movz(0, 0, 0));
        ja_label(a, "qkm_out");
        ja_e(a, ja_ldp_x(29, 30, 31, 80));
        ja_e(a, ja_ldr_o(27, 31, 64));
        ja_e(a, ja_ldp_x(25, 26, 31, 48));
        ja_e(a, ja_ldp_x(23, 24, 31, 32));
        ja_e(a, ja_ldp_x(21, 22, 31, 16));
        ja_e(a, ja_ldp_x(19, 20, 31, 0));
        ja_e(a, ja_add_i(31, 31, 272));
        ja_e(a, JA_RET);

        /* jc_gemm_row(out=x0, rp=x1, x_mat=x2, m_tok=x3, cols=x4, r=x5, rows=x6, gm_id=x7)
         * Unpacks each weight block ONCE into stack wb[256] and multiplies against m_tok (1..8)
         * tokens in registers v16..v23 via FMLA.4S.
         * gm_id: 0=F16, 1=Q4_0, 2=Q8_0, 4=Q4_K, 5=Q6_K, 6=Q3_K, 7=Q5_K, 8=Q5_0, 9=IQ4_NL. */
        ja_label(a, "jc_gemm_row");
        ja_e(a, ja_sub_i(31, 31, 1184));
        ja_e(a, ja_stp_x(19, 20, 31, 0));
        ja_e(a, ja_stp_x(21, 22, 31, 16));
        ja_e(a, ja_stp_x(23, 24, 31, 32));
        ja_e(a, ja_stp_x(25, 26, 31, 48));
        ja_e(a, ja_stp_x(27, 28, 31, 64));
        ja_e(a, ja_str_o(30, 31, 80));
        ja_e(a, ja_mov(19, 0)); /* out */
        ja_e(a, ja_mov(20, 1)); /* rp */
        ja_e(a, ja_mov(21, 2)); /* x_mat */
        ja_e(a, ja_mov(22, 3)); /* m_tok (1..8) */
        ja_e(a, ja_mov(23, 4)); /* cols */
        ja_e(a, ja_mov(24, 5)); /* r */
        ja_e(a, ja_mov(25, 6)); /* rows */
        ja_e(a, ja_mov(26, 7)); /* gm_id */
        ja_e(a, ja_movz(27, 0, 0)); /* c_off = 0 */
        for (int m = 0; m < 8; m++) ja_e(a, ja_movi_16b(16 + m, 0));
        ja_label(a, "gmr_blk");
        ja_e(a, ja_cmp_r(27, 23)); ja_bcond(a, JA_GE, "gmr_store");
        ja_e(a, ja_add_i(15, 31, 96)); /* x15 = wb[256] */
        ja_e(a, ja_cmp_i(26, 0)); ja_bcond(a, JA_NE, "gmr_t1");
        /* F16: 16 elems = 32 B */
        ja_e(a, ja_ldr_q(0, 20, 0));
        ja_e(a, ja_ldr_q(1, 20, 16));
        ja_e(a, ja_fcvtl_4s(2, 0)); ja_e(a, ja_fcvtl2_4s(3, 0));
        ja_e(a, ja_str_q(2, 15, 0)); ja_e(a, ja_str_q(3, 15, 16));
        ja_e(a, ja_fcvtl_4s(2, 1)); ja_e(a, ja_fcvtl2_4s(3, 1));
        ja_e(a, ja_str_q(2, 15, 32)); ja_e(a, ja_str_q(3, 15, 48));
        ja_e(a, ja_add_i(20, 20, 32));
        ja_e(a, ja_movz(28, 16, 0));
        ja_b(a, "gmr_dot");
        ja_label(a, "gmr_t1");
        ja_e(a, ja_cmp_i(26, 1)); ja_bcond(a, JA_NE, "gmr_t2");
        /* Q4_0: 32 elems = 18 B */
        ja_e(a, ja_ldr_h_o(0, 20, 0)); ja_e(a, ja_fcvts_h(0, 0)); /* d in s0 */
        ja_e(a, ja_add_i(8, 20, 2));
        ja_e(a, ja_movz(9, 0, 0));
        ja_label(a, "gmr_q4l");
        ja_e(a, ja_ldrb_r(10, 8, 9));
        ja_e(a, ja_and_15(11, 10)); ja_e(a, ja_sub_i(11, 11, 8));
        ja_e(a, ja_scvtf_sw(1, 11)); ja_e(a, ja_fmul_s(1, 1, 0));
        ja_e(a, ja_lsl_i(12, 9, 2)); ja_e(a, ja_str_s_r(1, 15, 12));
        ja_e(a, ja_lsr_i(11, 10, 4)); ja_e(a, ja_sub_i(11, 11, 8));
        ja_e(a, ja_scvtf_sw(1, 11)); ja_e(a, ja_fmul_s(1, 1, 0));
        ja_e(a, ja_add_i(12, 12, 64)); ja_e(a, ja_str_s_r(1, 15, 12));
        ja_e(a, ja_add_i(9, 9, 1)); ja_e(a, ja_cmp_i(9, 16)); ja_bcond(a, JA_LT, "gmr_q4l");
        ja_e(a, ja_add_i(20, 20, 18));
        ja_e(a, ja_movz(28, 32, 0));
        ja_b(a, "gmr_dot");
        ja_label(a, "gmr_t2");
        ja_e(a, ja_cmp_i(26, 2)); ja_bcond(a, JA_NE, "gmr_t4");
        /* Q8_0: 32 elems = 34 B */
        ja_e(a, ja_ldr_h_o(0, 20, 0)); ja_e(a, ja_fcvts_h(0, 0));
        ja_e(a, ja_add_i(8, 20, 2));
        ja_e(a, ja_movz(9, 0, 0));
        ja_label(a, "gmr_q8l");
        ja_e(a, ja_ldrsb_r(10, 8, 9));
        ja_e(a, ja_scvtf_sw(1, 10)); ja_e(a, ja_fmul_s(1, 1, 0));
        ja_e(a, ja_lsl_i(12, 9, 2)); ja_e(a, ja_str_s_r(1, 15, 12));
        ja_e(a, ja_add_i(9, 9, 1)); ja_e(a, ja_cmp_i(9, 32)); ja_bcond(a, JA_LT, "gmr_q8l");
        ja_e(a, ja_add_i(20, 20, 34));
        ja_e(a, ja_movz(28, 32, 0));
        ja_b(a, "gmr_dot");
        /* gm_id=4: Q4_K (256 elems = 144 B) + PRFM 2 blocks ahead */
        ja_label(a, "gmr_t4");
        ja_e(a, ja_cmp_i(26, 4)); ja_bcond(a, JA_NE, "gmr_t5");
        ja_e(a, 0xF9800000U | (36U << 10) | (20U << 5)); /* prfm pldl1keep, [x20, #288] */
        ja_e(a, ja_ldr_h_o(0, 20, 0)); ja_e(a, ja_fcvts_h(0, 0)); /* d */
        ja_e(a, ja_ldr_h_o(1, 20, 2)); ja_e(a, ja_fcvts_h(1, 1)); /* dmin */
        ja_e(a, ja_add_i(8, 20, 4));   /* sc[12] */
        ja_e(a, ja_add_i(9, 20, 16));  /* qs[128] */
        ja_e(a, ja_mov(10, 15));       /* wo */
        ja_e(a, ja_movz(11, 0, 0));    /* ch = 0..3 */
        ja_label(a, "gmr_q4k_ch");
        ja_e(a, ja_lsl_i(12, 11, 1));  /* isb = ch * 2 */
        for (int sub = 0; sub < 2; sub++) {
            char l_hi[32], l_ok[32];
            snprintf(l_hi, sizeof(l_hi), "gmr_q4k_h%d", sub);
            snprintf(l_ok, sizeof(l_ok), "gmr_q4k_o%d", sub);
            ja_e(a, ja_add_i(13, 12, (uint16_t)sub));
            ja_e(a, ja_cmp_i(13, 4)); ja_bcond(a, JA_GE, l_hi);
            ja_e(a, ja_ldrb_r(14, 8, 13)); ja_e(a, ja_and_63(14, 14));
            ja_e(a, ja_add_i(16, 13, 4)); ja_e(a, ja_ldrb_r(16, 8, 16)); ja_e(a, ja_and_63(16, 16));
            ja_b(a, l_ok);
            ja_label(a, l_hi);
            ja_e(a, ja_add_i(17, 13, 4)); ja_e(a, ja_ldrb_r(17, 8, 17));
            ja_e(a, ja_and_15(14, 17));
            ja_e(a, ja_sub_i(16, 13, 4)); ja_e(a, ja_ldrb_r(16, 8, 16));
            ja_e(a, ja_lsr_i(16, 16, 6)); ja_e(a, ja_lsl_i(16, 16, 4));
            ja_e(a, ja_orr_r(14, 14, 16));
            ja_e(a, ja_lsr_i(16, 17, 4));
            ja_e(a, ja_ldrb_r(17, 8, 13));
            ja_e(a, ja_lsr_i(17, 17, 6)); ja_e(a, ja_lsl_i(17, 17, 4));
            ja_e(a, ja_orr_r(16, 16, 17));
            ja_label(a, l_ok);
            ja_e(a, ja_scvtf_sw(2 + sub * 2, 14)); ja_e(a, ja_fmul_s(2 + sub * 2, 2 + sub * 2, 0));
            ja_e(a, ja_scvtf_sw(3 + sub * 2, 16)); ja_e(a, ja_fmul_s(3 + sub * 2, 3 + sub * 2, 1));
        }
        ja_e(a, ja_movz(13, 0, 0));
        ja_label(a, "gmr_q4k_l");
        ja_e(a, ja_ldrb_r(14, 9, 13));
        ja_e(a, ja_and_15(16, 14)); ja_e(a, ja_scvtf_sw(6, 16));
        ja_e(a, ja_fmul_s(6, 6, 2)); ja_e(a, ja_fsub_s(6, 6, 3));
        ja_e(a, ja_lsl_i(17, 13, 2)); ja_e(a, ja_str_s_r(6, 10, 17));
        ja_e(a, ja_lsr_i(16, 14, 4)); ja_e(a, ja_scvtf_sw(6, 16));
        ja_e(a, ja_fmul_s(6, 6, 4)); ja_e(a, ja_fsub_s(6, 6, 5));
        ja_e(a, ja_add_i(17, 17, 128)); ja_e(a, ja_str_s_r(6, 10, 17));
        ja_e(a, ja_add_i(13, 13, 1)); ja_e(a, ja_cmp_i(13, 32)); ja_bcond(a, JA_LT, "gmr_q4k_l");
        ja_e(a, ja_add_i(9, 9, 32));
        ja_e(a, ja_add_i(10, 10, 256));
        ja_e(a, ja_add_i(11, 11, 1)); ja_e(a, ja_cmp_i(11, 4)); ja_bcond(a, JA_LT, "gmr_q4k_ch");
        ja_e(a, ja_add_i(20, 20, 144));
        ja_e(a, ja_movz(28, 256, 0));
        ja_b(a, "gmr_dot");
        /* gm_id=5: Q6_K (256 elems = 210 B) + PRFM ~2 blocks ahead */
        ja_label(a, "gmr_t5");
        ja_e(a, ja_cmp_i(26, 5)); ja_bcond(a, JA_NE, "gmr_t6");
        ja_e(a, 0xF9800000U | (52U << 10) | (20U << 5)); /* prfm pldl1keep, [x20, #416] */
        ja_e(a, ja_ldr_h_o(0, 20, 208)); ja_e(a, ja_fcvts_h(0, 0)); /* d */
        ja_e(a, ja_movz(11, 0, 0)); /* half_i = 0..1 */
        ja_label(a, "gmr_q6k_h");
        ja_e(a, ja_lsl_i(12, 11, 6)); ja_e(a, ja_add_r(8, 20, 12));   /* ql = bp + half_i*64 */
        ja_e(a, ja_lsl_i(12, 11, 5)); ja_e(a, ja_add_i(9, 20, 128)); ja_e(a, ja_add_r(9, 9, 12)); /* qh */
        ja_e(a, ja_lsl_i(12, 11, 3)); ja_e(a, ja_add_i(16, 20, 192)); ja_e(a, ja_add_r(16, 16, 12)); /* sc */
        ja_e(a, ja_lsl_i(12, 11, 9)); ja_e(a, ja_add_r(10, 15, 12)); /* wo = wb + half_i*128*4 */
        ja_e(a, ja_movz(12, 0, 0)); /* l = 0..31 */
        ja_label(a, "gmr_q6k_l");
        ja_e(a, ja_lsr_i(13, 12, 4));     /* is_b = l >> 4 */
        ja_e(a, ja_ldrb_r(14, 8, 12));    /* ql0 */
        ja_e(a, ja_add_i(17, 12, 32)); ja_e(a, ja_ldrb_r(17, 8, 17)); /* ql1 */
        /* Read qhv into x1 */
        ja_e(a, ja_ldrb_r(1, 9, 12));
        /* q1 -> wo[l] */
        ja_e(a, ja_and_15(2, 14));
        ja_e(a, ja_movz(4, 3, 0)); ja_e(a, ja_and_r(3, 1, 4)); ja_e(a, ja_lsl_i(3, 3, 4));
        ja_e(a, ja_orr_r(2, 2, 3)); ja_e(a, ja_sub_i(2, 2, 32));
        ja_e(a, ja_ldrsb_r(3, 16, 13)); ja_e(a, ja_mul(2, 2, 3));
        ja_e(a, ja_scvtf_sw(1, 2)); ja_e(a, ja_fmul_s(1, 1, 0));
        ja_e(a, ja_lsl_i(5, 12, 2)); ja_e(a, ja_str_s_r(1, 10, 5));
        /* q2 -> wo[l+32] */
        ja_e(a, ja_and_15(2, 17));
        ja_e(a, ja_lsr_i(3, 1, 2)); ja_e(a, ja_and_r(3, 3, 4)); ja_e(a, ja_lsl_i(3, 3, 4));
        ja_e(a, ja_orr_r(2, 2, 3)); ja_e(a, ja_sub_i(2, 2, 32));
        ja_e(a, ja_add_i(6, 13, 2)); ja_e(a, ja_ldrsb_r(3, 16, 6)); ja_e(a, ja_mul(2, 2, 3));
        ja_e(a, ja_scvtf_sw(1, 2)); ja_e(a, ja_fmul_s(1, 1, 0));
        ja_e(a, ja_add_i(5, 5, 128)); ja_e(a, ja_str_s_r(1, 10, 5));
        /* q3 -> wo[l+64] */
        ja_e(a, ja_lsr_i(2, 14, 4));
        ja_e(a, ja_lsr_i(3, 1, 4)); ja_e(a, ja_and_r(3, 3, 4)); ja_e(a, ja_lsl_i(3, 3, 4));
        ja_e(a, ja_orr_r(2, 2, 3)); ja_e(a, ja_sub_i(2, 2, 32));
        ja_e(a, ja_add_i(6, 13, 4)); ja_e(a, ja_ldrsb_r(3, 16, 6)); ja_e(a, ja_mul(2, 2, 3));
        ja_e(a, ja_scvtf_sw(1, 2)); ja_e(a, ja_fmul_s(1, 1, 0));
        ja_e(a, ja_add_i(5, 5, 128)); ja_e(a, ja_str_s_r(1, 10, 5));
        /* q4 -> wo[l+96] */
        ja_e(a, ja_lsr_i(2, 17, 4));
        ja_e(a, ja_lsr_i(3, 1, 6)); ja_e(a, ja_and_r(3, 3, 4)); ja_e(a, ja_lsl_i(3, 3, 4));
        ja_e(a, ja_orr_r(2, 2, 3)); ja_e(a, ja_sub_i(2, 2, 32));
        ja_e(a, ja_add_i(6, 13, 6)); ja_e(a, ja_ldrsb_r(3, 16, 6)); ja_e(a, ja_mul(2, 2, 3));
        ja_e(a, ja_scvtf_sw(1, 2)); ja_e(a, ja_fmul_s(1, 1, 0));
        ja_e(a, ja_add_i(5, 5, 128)); ja_e(a, ja_str_s_r(1, 10, 5));
        ja_e(a, ja_add_i(12, 12, 1)); ja_e(a, ja_cmp_i(12, 32)); ja_bcond(a, JA_LT, "gmr_q6k_l");
        ja_e(a, ja_add_i(11, 11, 1)); ja_e(a, ja_cmp_i(11, 2)); ja_bcond(a, JA_LT, "gmr_q6k_h");
        ja_e(a, ja_add_i(20, 20, 210));
        ja_e(a, ja_movz(28, 256, 0));
        ja_b(a, "gmr_dot");
        /* gm_id=6: Q3_K (256 elems = 110 B) + PRFM ~2 blocks ahead */
        ja_label(a, "gmr_t6");
        ja_e(a, ja_cmp_i(26, 6)); ja_bcond(a, JA_NE, "gmr_t7");
        ja_e(a, 0xF9800000U | (27U << 10) | (20U << 5)); /* prfm pldl1keep, [x20, #216] */
        ja_e(a, ja_add_i(16, 31, 1120)); /* sc_i[16] */
        ja_e(a, ja_ldr_w_o(8, 20, 96));  /* a0 */
        ja_e(a, ja_ldr_w_o(9, 20, 100)); /* a1 */
        ja_e(a, ja_ldr_w_o(10, 20, 104)); /* a2 */
        ja_load_u64(a, 11, 0x03030303ULL); /* km1 */
        ja_load_u64(a, 12, 0x0F0F0F0FULL); /* km2 */
        /* aux0..aux3 in x1, x2, x3, x4 */
        ja_e(a, ja_and_r(1, 8, 12));
        ja_e(a, ja_and_r(13, 10, 11)); ja_e(a, ja_lsl_i(13, 13, 4)); ja_e(a, ja_orr_r(1, 1, 13));
        ja_e(a, ja_and_r(2, 9, 12));
        ja_e(a, ja_lsr_i(13, 10, 2)); ja_e(a, ja_and_r(13, 13, 11)); ja_e(a, ja_lsl_i(13, 13, 4)); ja_e(a, ja_orr_r(2, 2, 13));
        ja_e(a, ja_lsr_i(3, 8, 4)); ja_e(a, ja_and_r(3, 3, 12));
        ja_e(a, ja_lsr_i(13, 10, 4)); ja_e(a, ja_and_r(13, 13, 11)); ja_e(a, ja_lsl_i(13, 13, 4)); ja_e(a, ja_orr_r(3, 3, 13));
        ja_e(a, ja_lsr_i(4, 9, 4)); ja_e(a, ja_and_r(4, 4, 12));
        ja_e(a, ja_lsr_i(13, 10, 6)); ja_e(a, ja_and_r(13, 13, 11)); ja_e(a, ja_lsl_i(13, 13, 4)); ja_e(a, ja_orr_r(4, 4, 13));
        for (int ak = 0; ak < 4; ak++) {
            for (int kb = 0; kb < 4; kb++) {
                if (kb == 0) ja_e(a, ja_and_ff(13, 1 + ak));
                else { ja_e(a, ja_lsr_i(13, 1 + ak, (uint32_t)(kb * 8))); ja_e(a, ja_and_ff(13, 13)); }
                ja_e(a, ja_sub_i(13, 13, 32));
                ja_e(a, ja_str_w_o(13, 16, (uint32_t)((ak * 4 + kb) * 4)));
            }
        }
        ja_e(a, ja_ldr_h_o(0, 20, 108)); ja_e(a, ja_fcvts_h(0, 0)); /* d */
        ja_e(a, ja_mov(8, 20));        /* hm */
        ja_e(a, ja_add_i(9, 20, 32));  /* qs */
        ja_e(a, ja_mov(10, 15));       /* wo */
        ja_e(a, ja_movz(11, 0, 0));    /* is = 0 */
        ja_e(a, ja_movz(12, 1, 0));    /* m_bit = 1 */
        ja_e(a, ja_movz(13, 0, 0));    /* n = 0..1 */
        ja_label(a, "gmr_q3k_n");
        ja_e(a, ja_movz(14, 0, 0));    /* shift = 0,2,4,6 */
        ja_label(a, "gmr_q3k_s");
        for (int hf = 0; hf < 2; hf++) {
            char l_lp[32], l_hm[32];
            snprintf(l_lp, sizeof(l_lp), "gmr_q3k_l%d", hf);
            snprintf(l_hm, sizeof(l_hm), "gmr_q3k_m%d", hf);
            ja_e(a, ja_lsl_i(1, 11, 2)); ja_e(a, ja_ldr_w_r(1, 16, 1));
            ja_e(a, ja_add_i(11, 11, 1));
            ja_e(a, ja_scvtf_sw(1, 1)); ja_e(a, ja_fmul_s(1, 1, 0)); /* dl */
            ja_e(a, ja_movz(17, 0, 0));
            ja_label(a, l_lp);
            if (hf == 0) ja_e(a, ja_mov(2, 17));
            else ja_e(a, ja_add_i(2, 17, 16));
            ja_e(a, ja_ldrb_r(3, 9, 2));
            ja_e(a, ja_lsrv(3, 3, 14));
            ja_e(a, ja_movz(4, 3, 0)); ja_e(a, ja_and_r(3, 3, 4));
            ja_e(a, ja_ldrb_r(4, 8, 2));
            ja_e(a, ja_and_r(4, 4, 12));
            ja_cbnz(a, 4, l_hm);
            ja_e(a, ja_sub_i(3, 3, 4));
            ja_label(a, l_hm);
            ja_e(a, ja_scvtf_sw(2, 3)); ja_e(a, ja_fmul_s(2, 2, 1));
            ja_e(a, ja_lsl_i(2, 2, 2)); ja_e(a, ja_str_s_r(2, 10, 2));
            ja_e(a, ja_add_i(17, 17, 1)); ja_e(a, ja_cmp_i(17, 16)); ja_bcond(a, JA_LT, l_lp);
        }
        ja_e(a, ja_lsl_i(12, 12, 1));
        ja_e(a, ja_add_i(10, 10, 128));
        ja_e(a, ja_add_i(14, 14, 2)); ja_e(a, ja_cmp_i(14, 8)); ja_bcond(a, JA_LT, "gmr_q3k_s");
        ja_e(a, ja_add_i(9, 9, 32));
        ja_e(a, ja_add_i(13, 13, 1)); ja_e(a, ja_cmp_i(13, 2)); ja_bcond(a, JA_LT, "gmr_q3k_n");
        ja_e(a, ja_add_i(20, 20, 110));
        ja_e(a, ja_movz(28, 256, 0));
        ja_b(a, "gmr_dot");
        /* gm_id=7: Q5_K (256 elems = 176 B) + PRFM 2 blocks ahead */
        ja_label(a, "gmr_t7");
        ja_e(a, ja_cmp_i(26, 7)); ja_bcond(a, JA_NE, "gmr_t8");
        ja_e(a, 0xF9800000U | (44U << 10) | (20U << 5)); /* prfm pldl1keep, [x20, #352] */
        ja_e(a, ja_ldr_h_o(0, 20, 0)); ja_e(a, ja_fcvts_h(0, 0)); /* d */
        ja_e(a, ja_ldr_h_o(1, 20, 2)); ja_e(a, ja_fcvts_h(1, 1)); /* dmin */
        ja_e(a, ja_add_i(8, 20, 4));   /* scales */
        ja_e(a, ja_add_i(16, 20, 16)); /* qh */
        ja_e(a, ja_add_i(9, 20, 48));  /* ql */
        ja_e(a, ja_mov(10, 15));       /* wo */
        ja_e(a, ja_movz(17, 1, 0));    /* u1 = 1 */
        ja_e(a, ja_movz(11, 0, 0));    /* ch = 0..3 */
        ja_label(a, "gmr_q5k_ch");
        ja_e(a, ja_lsl_i(12, 11, 1));  /* isb = ch * 2 */
        for (int sub = 0; sub < 2; sub++) {
            char l_hi[32], l_ok[32];
            snprintf(l_hi, sizeof(l_hi), "gmr_q5k_h%d", sub);
            snprintf(l_ok, sizeof(l_ok), "gmr_q5k_o%d", sub);
            ja_e(a, ja_add_i(13, 12, (uint16_t)sub));
            ja_e(a, ja_cmp_i(13, 4)); ja_bcond(a, JA_GE, l_hi);
            ja_e(a, ja_ldrb_r(14, 8, 13)); ja_e(a, ja_and_63(14, 14));
            ja_e(a, ja_add_i(1, 13, 4)); ja_e(a, ja_ldrb_r(1, 8, 1)); ja_e(a, ja_and_63(1, 1));
            ja_b(a, l_ok);
            ja_label(a, l_hi);
            ja_e(a, ja_add_i(2, 13, 4)); ja_e(a, ja_ldrb_r(2, 8, 2));
            ja_e(a, ja_and_15(14, 2));
            ja_e(a, ja_sub_i(1, 13, 4)); ja_e(a, ja_ldrb_r(1, 8, 1));
            ja_e(a, ja_lsr_i(1, 1, 6)); ja_e(a, ja_lsl_i(1, 1, 4));
            ja_e(a, ja_orr_r(14, 14, 1));
            ja_e(a, ja_lsr_i(1, 2, 4));
            ja_e(a, ja_ldrb_r(2, 8, 13));
            ja_e(a, ja_lsr_i(2, 2, 6)); ja_e(a, ja_lsl_i(2, 2, 4));
            ja_e(a, ja_orr_r(1, 1, 2));
            ja_label(a, l_ok);
            ja_e(a, ja_scvtf_sw(2 + sub * 2, 14)); ja_e(a, ja_fmul_s(2 + sub * 2, 2 + sub * 2, 0));
            ja_e(a, ja_scvtf_sw(3 + sub * 2, 1));  ja_e(a, ja_fmul_s(3 + sub * 2, 3 + sub * 2, 1));
        }
        ja_e(a, ja_movz(13, 0, 0));
        ja_label(a, "gmr_q5k_l");
        ja_e(a, ja_ldrb_r(14, 9, 13));  /* ql[l] */
        ja_e(a, ja_ldrb_r(1, 16, 13));  /* qh[l] */
        ja_e(a, ja_and_15(2, 14));
        ja_e(a, ja_and_r(3, 1, 17));
        ja_cbz(a, 3, "gmr_q5k_n0");
        ja_e(a, ja_add_i(2, 2, 16));
        ja_label(a, "gmr_q5k_n0");
        ja_e(a, ja_scvtf_sw(6, 2)); ja_e(a, ja_fmul_s(6, 6, 2)); ja_e(a, ja_fsub_s(6, 6, 3));
        ja_e(a, ja_lsl_i(4, 13, 2)); ja_e(a, ja_str_s_r(6, 10, 4));
        ja_e(a, ja_lsr_i(2, 14, 4));
        ja_e(a, ja_lsl_i(5, 17, 1)); ja_e(a, ja_and_r(3, 1, 5));
        ja_cbz(a, 3, "gmr_q5k_n1");
        ja_e(a, ja_add_i(2, 2, 16));
        ja_label(a, "gmr_q5k_n1");
        ja_e(a, ja_scvtf_sw(6, 2)); ja_e(a, ja_fmul_s(6, 6, 4)); ja_e(a, ja_fsub_s(6, 6, 5));
        ja_e(a, ja_add_i(4, 4, 128)); ja_e(a, ja_str_s_r(6, 10, 4));
        ja_e(a, ja_add_i(13, 13, 1)); ja_e(a, ja_cmp_i(13, 32)); ja_bcond(a, JA_LT, "gmr_q5k_l");
        ja_e(a, ja_add_i(9, 9, 32));
        ja_e(a, ja_add_i(10, 10, 256));
        ja_e(a, ja_lsl_i(17, 17, 2));
        ja_e(a, ja_add_i(11, 11, 1)); ja_e(a, ja_cmp_i(11, 4)); ja_bcond(a, JA_LT, "gmr_q5k_ch");
        ja_e(a, ja_add_i(20, 20, 176));
        ja_e(a, ja_movz(28, 256, 0));
        ja_b(a, "gmr_dot");
        /* gm_id=8: Q5_0 (32 elems = 22 B) */
        ja_label(a, "gmr_t8");
        ja_e(a, ja_cmp_i(26, 8)); ja_bcond(a, JA_NE, "gmr_t9");
        ja_e(a, ja_ldr_h_o(0, 20, 0)); ja_e(a, ja_fcvts_h(0, 0)); /* d */
        ja_e(a, ja_add_i(8, 20, 2)); ja_e(a, ja_ldr_w_o(8, 8, 0)); /* qh u32 */
        ja_e(a, ja_add_i(9, 20, 6)); /* qs[16] */
        ja_e(a, ja_movz(10, 0, 0));
        ja_label(a, "gmr_q50_l");
        ja_e(a, ja_ldrb_r(11, 9, 10));
        ja_e(a, ja_and_15(12, 11));
        ja_e(a, ja_lsrv(13, 8, 10)); ja_e(a, ja_and_1(13, 13)); ja_e(a, ja_lsl_i(13, 13, 4));
        ja_e(a, ja_orr_r(12, 12, 13)); ja_e(a, ja_sub_i(12, 12, 16));
        ja_e(a, ja_scvtf_sw(1, 12)); ja_e(a, ja_fmul_s(1, 1, 0));
        ja_e(a, ja_lsl_i(14, 10, 2)); ja_e(a, ja_str_s_r(1, 15, 14));
        ja_e(a, ja_lsr_i(12, 11, 4));
        ja_e(a, ja_add_i(13, 10, 16)); ja_e(a, ja_lsrv(13, 8, 13)); ja_e(a, ja_and_1(13, 13)); ja_e(a, ja_lsl_i(13, 13, 4));
        ja_e(a, ja_orr_r(12, 12, 13)); ja_e(a, ja_sub_i(12, 12, 16));
        ja_e(a, ja_scvtf_sw(1, 12)); ja_e(a, ja_fmul_s(1, 1, 0));
        ja_e(a, ja_add_i(14, 14, 64)); ja_e(a, ja_str_s_r(1, 15, 14));
        ja_e(a, ja_add_i(10, 10, 1)); ja_e(a, ja_cmp_i(10, 16)); ja_bcond(a, JA_LT, "gmr_q50_l");
        ja_e(a, ja_add_i(20, 20, 22));
        ja_e(a, ja_movz(28, 32, 0));
        ja_b(a, "gmr_dot");
        /* gm_id=9: IQ4_NL (32 elems = 18 B) */
        ja_label(a, "gmr_t9");
        ja_e(a, ja_cmp_i(26, 9)); ja_bcond(a, JA_NE, "gmr_t10");
        {
            static const int8_t gmr_kv_nl[16] = {
                -127, -104, -83, -65, -49, -35, -22, -10,
                   1,   13,  25,  38,  53,  69,  89, 113
            };
            uint64_t gmr_lo = 0, gmr_hi = 0;
            memcpy(&gmr_lo, gmr_kv_nl, 8);
            memcpy(&gmr_hi, gmr_kv_nl + 8, 8);
            ja_e(a, ja_add_i(16, 31, 1120));
            ja_load_u64(a, 10, gmr_lo);
            ja_load_u64(a, 11, gmr_hi);
            ja_e(a, ja_stp_x(10, 11, 16, 0));
        }
        ja_e(a, ja_ldr_h_o(0, 20, 0)); ja_e(a, ja_fcvts_h(0, 0)); /* d */
        ja_e(a, ja_add_i(8, 20, 2));
        ja_e(a, ja_movz(9, 0, 0));
        ja_label(a, "gmr_iq4_l");
        ja_e(a, ja_ldrb_r(10, 8, 9));
        ja_e(a, ja_and_15(11, 10)); ja_e(a, ja_ldrsb_r(11, 16, 11));
        ja_e(a, ja_scvtf_sw(1, 11)); ja_e(a, ja_fmul_s(1, 1, 0));
        ja_e(a, ja_lsl_i(12, 9, 2)); ja_e(a, ja_str_s_r(1, 15, 12));
        ja_e(a, ja_lsr_i(11, 10, 4)); ja_e(a, ja_ldrsb_r(11, 16, 11));
        ja_e(a, ja_scvtf_sw(1, 11)); ja_e(a, ja_fmul_s(1, 1, 0));
        ja_e(a, ja_add_i(12, 12, 64)); ja_e(a, ja_str_s_r(1, 15, 12));
        ja_e(a, ja_add_i(9, 9, 1)); ja_e(a, ja_cmp_i(9, 16)); ja_bcond(a, JA_LT, "gmr_iq4_l");
        ja_e(a, ja_add_i(20, 20, 18));
        ja_e(a, ja_movz(28, 32, 0));
        ja_b(a, "gmr_dot");
        /* gm_id=10: Q4_1 (32 elems = 20 B: d f16, m f16, qs[16]) */
        ja_label(a, "gmr_t10");
        ja_e(a, ja_cmp_i(26, 10)); ja_bcond(a, JA_NE, "gmr_t11");
        ja_e(a, ja_ldr_h_o(0, 20, 0)); ja_e(a, ja_fcvts_h(0, 0)); /* d */
        ja_e(a, ja_ldr_h_o(1, 20, 2)); ja_e(a, ja_fcvts_h(1, 1)); /* m */
        ja_e(a, ja_add_i(8, 20, 4));
        ja_e(a, ja_movz(9, 0, 0));
        ja_label(a, "gmr_q41_l");
        ja_e(a, ja_ldrb_r(10, 8, 9));
        ja_e(a, ja_and_15(11, 10));
        ja_e(a, ja_scvtf_sw(2, 11)); ja_e(a, ja_fmul_s(2, 2, 0)); ja_e(a, ja_fadd_s(2, 2, 1));
        ja_e(a, ja_lsl_i(12, 9, 2)); ja_e(a, ja_str_s_r(2, 15, 12));
        ja_e(a, ja_lsr_i(11, 10, 4));
        ja_e(a, ja_scvtf_sw(2, 11)); ja_e(a, ja_fmul_s(2, 2, 0)); ja_e(a, ja_fadd_s(2, 2, 1));
        ja_e(a, ja_add_i(12, 12, 64)); ja_e(a, ja_str_s_r(2, 15, 12));
        ja_e(a, ja_add_i(9, 9, 1)); ja_e(a, ja_cmp_i(9, 16)); ja_bcond(a, JA_LT, "gmr_q41_l");
        ja_e(a, ja_add_i(20, 20, 20));
        ja_e(a, ja_movz(28, 32, 0));
        ja_b(a, "gmr_dot");
        /* gm_id=11: Q5_1 (32 elems = 24 B: d f16, m f16, qh u32, qs[16]) */
        ja_label(a, "gmr_t11");
        ja_e(a, ja_cmp_i(26, 11)); ja_bcond(a, JA_NE, "gmr_t12");
        ja_e(a, ja_ldr_h_o(0, 20, 0)); ja_e(a, ja_fcvts_h(0, 0)); /* d */
        ja_e(a, ja_ldr_h_o(1, 20, 2)); ja_e(a, ja_fcvts_h(1, 1)); /* m */
        ja_e(a, ja_ldr_w_o(8, 20, 4)); /* qh u32 */
        ja_e(a, ja_add_i(9, 20, 8));   /* qs[16] */
        ja_e(a, ja_movz(10, 0, 0));
        ja_label(a, "gmr_q51_l");
        ja_e(a, ja_ldrb_r(11, 9, 10));
        ja_e(a, ja_and_15(12, 11));
        ja_e(a, ja_lsrv(13, 8, 10)); ja_e(a, ja_and_1(13, 13)); ja_e(a, ja_lsl_i(13, 13, 4));
        ja_e(a, ja_orr_r(12, 12, 13));
        ja_e(a, ja_scvtf_sw(2, 12)); ja_e(a, ja_fmul_s(2, 2, 0)); ja_e(a, ja_fadd_s(2, 2, 1));
        ja_e(a, ja_lsl_i(14, 10, 2)); ja_e(a, ja_str_s_r(2, 15, 14));
        ja_e(a, ja_lsr_i(12, 11, 4));
        ja_e(a, ja_add_i(13, 10, 16)); ja_e(a, ja_lsrv(13, 8, 13)); ja_e(a, ja_and_1(13, 13)); ja_e(a, ja_lsl_i(13, 13, 4));
        ja_e(a, ja_orr_r(12, 12, 13));
        ja_e(a, ja_scvtf_sw(2, 12)); ja_e(a, ja_fmul_s(2, 2, 0)); ja_e(a, ja_fadd_s(2, 2, 1));
        ja_e(a, ja_add_i(14, 14, 64)); ja_e(a, ja_str_s_r(2, 15, 14));
        ja_e(a, ja_add_i(10, 10, 1)); ja_e(a, ja_cmp_i(10, 16)); ja_bcond(a, JA_LT, "gmr_q51_l");
        ja_e(a, ja_add_i(20, 20, 24));
        ja_e(a, ja_movz(28, 32, 0));
        ja_b(a, "gmr_dot");
        /* gm_id=12: IQ4_XS (256 elems = 136 B: d f16, scales_h u16, scales_l[4], qs[128]) */
        ja_label(a, "gmr_t12");
        ja_e(a, ja_cmp_i(26, 12)); ja_bcond(a, JA_NE, "gmr_t13");
        {
            static const int8_t gmr_kv_nl2[16] = {
                -127, -104, -83, -65, -49, -35, -22, -10,
                   1,   13,  25,  38,  53,  69,  89, 113
            };
            uint64_t gmr_lo2 = 0, gmr_hi2 = 0;
            memcpy(&gmr_lo2, gmr_kv_nl2, 8);
            memcpy(&gmr_hi2, gmr_kv_nl2 + 8, 8);
            ja_e(a, ja_add_i(16, 31, 1120));
            ja_load_u64(a, 10, gmr_lo2);
            ja_load_u64(a, 11, gmr_hi2);
            ja_e(a, ja_stp_x(10, 11, 16, 0));
        }
        ja_e(a, ja_ldr_h_o(0, 20, 0)); ja_e(a, ja_fcvts_h(0, 0)); /* d */
        ja_e(a, ja_movz(10, 2, 0)); ja_e(a, ja_ldrb_r(8, 20, 10));
        ja_e(a, ja_movz(10, 3, 0)); ja_e(a, ja_ldrb_r(11, 20, 10));
        ja_e(a, ja_lsl_i(11, 11, 8)); ja_e(a, ja_orr_r(8, 8, 11)); /* x8 = scales_h */
        ja_e(a, ja_movz(9, 0, 0)); /* ib = 0..7 */
        ja_label(a, "gmr_i4x_ib");
        ja_e(a, ja_lsr_i(10, 9, 1)); ja_e(a, ja_add_i(10, 10, 4));
        ja_e(a, ja_ldrb_r(10, 20, 10));
        ja_e(a, ja_and_1(11, 9)); ja_e(a, ja_lsl_i(11, 11, 2));
        ja_e(a, ja_lsrv(10, 10, 11)); ja_e(a, ja_and_15(10, 10));
        ja_e(a, ja_lsl_i(11, 9, 1)); ja_e(a, ja_lsrv(11, 8, 11));
        ja_e(a, ja_movz(12, 3, 0)); ja_e(a, ja_and_r(11, 11, 12));
        ja_e(a, ja_lsl_i(11, 11, 4)); ja_e(a, ja_orr_r(10, 10, 11));
        ja_e(a, ja_sub_i(10, 10, 32));
        ja_e(a, ja_scvtf_sw(1, 10)); ja_e(a, ja_fmul_s(1, 0, 1)); /* s1 = dl */
        ja_e(a, ja_lsl_i(12, 9, 4)); ja_e(a, ja_add_i(12, 12, 8));
        ja_e(a, ja_add_r(13, 20, 12)); /* qp = rp + 8 + ib*16 */
        ja_e(a, ja_lsl_i(14, 9, 7)); ja_e(a, ja_add_r(14, 15, 14)); /* wo = wb + ib*32*4 */
        ja_e(a, ja_movz(17, 0, 0));
        ja_label(a, "gmr_i4x_l");
        ja_e(a, ja_ldrb_r(10, 13, 17));
        ja_e(a, ja_and_15(11, 10)); ja_e(a, ja_ldrsb_r(11, 16, 11));
        ja_e(a, ja_scvtf_sw(2, 11)); ja_e(a, ja_fmul_s(2, 2, 1));
        ja_e(a, ja_lsl_i(12, 17, 2)); ja_e(a, ja_str_s_r(2, 14, 12));
        ja_e(a, ja_lsr_i(11, 10, 4)); ja_e(a, ja_ldrsb_r(11, 16, 11));
        ja_e(a, ja_scvtf_sw(2, 11)); ja_e(a, ja_fmul_s(2, 2, 1));
        ja_e(a, ja_add_i(12, 12, 64)); ja_e(a, ja_str_s_r(2, 14, 12));
        ja_e(a, ja_add_i(17, 17, 1)); ja_e(a, ja_cmp_i(17, 16)); ja_bcond(a, JA_LT, "gmr_i4x_l");
        ja_e(a, ja_add_i(9, 9, 1)); ja_e(a, ja_cmp_i(9, 8)); ja_bcond(a, JA_LT, "gmr_i4x_ib");
        ja_e(a, ja_add_i(20, 20, 136));
        ja_e(a, ja_movz(28, 256, 0));
        ja_b(a, "gmr_dot");
        /* gm_id=13: IQ3_XXS (256 elems = 98 B: d f16, qs[64], scales_and_signs[32]) */
        ja_label(a, "gmr_t13");
        ja_e(a, 0x14000121U); /* skip embedded 256+32 words */
        for (int ti = 0; ti < 256; ti++) {
            ja_e(a, jy_iq3xxs_grid[ti]);
        }
        for (int ti = 0; ti < 32; ti++) {
            uint32_t wv = 0;
            memcpy(&wv, jy_ksigns_iq2xs + ti * 4, 4);
            ja_e(a, wv);
        }
        /* adr x14, #-1152 -> x14=&jy_iq3xxs_grid[0], x16=&jy_ksigns_iq2xs[0] */
        ja_e(a, 0x10000000U | (0x7FEE0U << 5) | 14U);
        ja_e(a, ja_add_i(16, 14, 1024));
        ja_e(a, ja_ldr_h_o(0, 20, 0)); ja_e(a, ja_fcvts_h(0, 0)); /* d */
        ja_e(a, ja_movz(17, 0, 0)); /* ib32 = 0..7 */
        ja_label(a, "gmr_i3x_ib");
        ja_e(a, ja_lsl_i(10, 17, 2)); ja_e(a, ja_add_i(10, 10, 66));
        ja_e(a, ja_ldr_w_r(9, 20, 10)); /* x9 = aux32 */
        ja_e(a, ja_lsr_i(10, 9, 28)); ja_e(a, ja_lsl_i(10, 10, 1)); ja_e(a, ja_add_i(10, 10, 1));
        ja_e(a, ja_scvtf_sw(1, 10));
        ja_e(a, ja_movz(10, 0x3E80, 1)); ja_e(a, ja_fmov_sw(2, 10)); /* 0.25f */
        ja_e(a, ja_fmul_s(1, 1, 2)); ja_e(a, ja_fmul_s(1, 0, 1)); /* s1 = db */
        ja_e(a, ja_lsl_i(8, 17, 3)); ja_e(a, ja_add_i(8, 8, 2)); ja_e(a, ja_add_r(8, 20, 8)); /* qs + ib32*8 */
        ja_e(a, ja_movz(18, 0, 0)); /* l = 0..3 */
        ja_label(a, "gmr_i3x_l");
        ja_e(a, ja_movz(10, 7, 0)); ja_e(a, ja_mul(10, 18, 10));
        ja_e(a, ja_lsrv(10, 9, 10)); ja_e(a, 0x9240194AU); /* and x10, x10, #127 */
        ja_e(a, ja_ldrb_r(11, 16, 10)); /* x11 = signs */
        ja_e(a, ja_lsl_i(10, 18, 1));
        ja_e(a, ja_ldrb_r(12, 8, 10)); ja_e(a, ja_lsl_i(12, 12, 2)); ja_e(a, ja_ldr_w_r(12, 14, 12)); /* g1 */
        ja_e(a, ja_add_i(10, 10, 1));
        ja_e(a, ja_ldrb_r(13, 8, 10)); ja_e(a, ja_lsl_i(13, 13, 2)); ja_e(a, ja_ldr_w_r(13, 14, 13)); /* g2 */
        ja_e(a, ja_lsl_i(2, 17, 7)); ja_e(a, ja_lsl_i(3, 18, 5));
        ja_e(a, ja_add_r(2, 2, 3)); ja_e(a, ja_add_r(2, 15, 2)); /* x2 = &wb[ib32*32 + l*8] */
        for (int j = 0; j < 4; j++) {
            char ln0[32], ln1[32];
            snprintf(ln0, sizeof(ln0), "gmr_i3p_%d", j);
            snprintf(ln1, sizeof(ln1), "gmr_i3q_%d", j);
            ja_e(a, ja_lsr_i(10, 12, (uint8_t)(j * 8)));
            ja_e(a, 0x92401D4AU); /* and x10, x10, #255 */
            ja_e(a, ja_movz(4, (uint16_t)(1U << j), 0));
            ja_e(a, ja_and_r(4, 11, 4));
            ja_cbz(a, 4, ln0);
            ja_e(a, ja_sub_r(10, 31, 10));
            ja_label(a, ln0);
            ja_e(a, ja_scvtf_sw(3, 10)); ja_e(a, ja_fmul_s(3, 3, 1));
            ja_e(a, ja_str_s_o(3, 2, (uint32_t)(j * 4)));
            ja_e(a, ja_lsr_i(10, 13, (uint8_t)(j * 8)));
            ja_e(a, 0x92401D4AU);
            ja_e(a, ja_movz(4, (uint16_t)(1U << (j + 4)), 0));
            ja_e(a, ja_and_r(4, 11, 4));
            ja_cbz(a, 4, ln1);
            ja_e(a, ja_sub_r(10, 31, 10));
            ja_label(a, ln1);
            ja_e(a, ja_scvtf_sw(3, 10)); ja_e(a, ja_fmul_s(3, 3, 1));
            ja_e(a, ja_str_s_o(3, 2, (uint32_t)((j + 4) * 4)));
        }
        ja_e(a, ja_add_i(18, 18, 1)); ja_e(a, ja_cmp_i(18, 4)); ja_bcond(a, JA_LT, "gmr_i3x_l");
        ja_e(a, ja_add_i(17, 17, 1)); ja_e(a, ja_cmp_i(17, 8)); ja_bcond(a, JA_LT, "gmr_i3x_ib");
        ja_e(a, ja_add_i(20, 20, 98));
        ja_e(a, ja_movz(28, 256, 0));
        /* Shared M-token FMLA.4S dot loop: load wb[k..k+3] ONCE, multiply against m=0..m_tok-1 */
        ja_label(a, "gmr_dot");
        ja_e(a, ja_lsl_i(11, 23, 2));    /* x11 = cols * 4 (x row stride) */
        ja_e(a, ja_lsl_i(10, 27, 2));
        ja_e(a, ja_add_r(10, 21, 10));   /* x10 = &x[0 * cols + c_off] */
        ja_e(a, ja_movz(12, 0, 0));      /* k = 0..bsz-1 step 4 */
        ja_label(a, "gmr_kl");
        ja_e(a, ja_cmp_r(12, 28)); ja_bcond(a, JA_GE, "gmr_knxt");
        ja_e(a, ja_lsl_i(14, 12, 2));
        ja_e(a, ja_ldr_q_r(0, 15, 14));  /* v0.4s = wb[k..k+3] */
        ja_e(a, ja_add_r(13, 10, 14));   /* x13 = &x[0, c_off+k] */
        for (int m = 0; m < 8; m++) {
            ja_e(a, ja_cmp_i(22, (uint16_t)m));
            ja_bcond(a, JA_LE, "gmr_kd");
            ja_e(a, ja_ldr_q(1, 13, 0));
            ja_e(a, ja_fmla_4s(16 + m, 0, 1));
            ja_e(a, ja_add_r(13, 13, 11));
        }
        ja_label(a, "gmr_kd");
        ja_e(a, ja_add_i(12, 12, 4));
        ja_b(a, "gmr_kl");
        ja_label(a, "gmr_knxt");
        ja_e(a, ja_add_r(27, 27, 28));
        ja_b(a, "gmr_blk");
        /* Horizontal sum & store out[m * rows + r] */
        ja_label(a, "gmr_store");
        ja_e(a, ja_lsl_i(11, 25, 2));    /* rows * 4 */
        ja_e(a, ja_lsl_i(13, 24, 2));
        ja_e(a, ja_add_r(13, 19, 13));   /* &out[0 * rows + r] */
        for (int m = 0; m < 8; m++) {
            ja_e(a, ja_cmp_i(22, (uint16_t)m));
            ja_bcond(a, JA_LE, "gmr_done");
            ja_e(a, 0x6E20D400U | ((uint32_t)(16 + m) << 16) | ((uint32_t)(16 + m) << 5) | 0U);
            ja_e(a, 0x7E30D800U);
            ja_e(a, ja_str_s_o(0, 13, 0));
            ja_e(a, ja_add_r(13, 13, 11));
        }
        ja_label(a, "gmr_done");
        ja_e(a, ja_ldr_o(30, 31, 80));
        ja_e(a, ja_ldp_x(27, 28, 31, 64));
        ja_e(a, ja_ldp_x(25, 26, 31, 48));
        ja_e(a, ja_ldp_x(23, 24, 31, 32));
        ja_e(a, ja_ldp_x(21, 22, 31, 16));
        ja_e(a, ja_ldp_x(19, 20, 31, 0));
        ja_e(a, ja_add_i(31, 31, 1184));
        ja_e(a, JA_RET);
    }

    if (ctx.need_p2) {
        JyAsm *a = &asm_obj;
        /* jc_pin_big_cores(n_threads=x0) -> n_big (or 0 if symmetric/unavailable) */
        ja_label(a, "jc_pin_big_cores");
        ja_e(a, ja_sub_i(31, 31, 320));
        ja_e(a, ja_stp_x(19, 20, 31, 256));
        ja_e(a, ja_stp_x(21, 22, 31, 272));
        ja_e(a, ja_stp_x(23, 24, 31, 288));
        ja_e(a, ja_str_o(30, 31, 304));
        ja_e(a, ja_add_i(15, 31, 0)); /* x15 = sp (avoids [sp, xm] in emu) */
        ja_e(a, ja_mov(19, 0));      /* n_threads */
        ja_e(a, ja_cmp_i(19, 0)); ja_bcond(a, JA_LE, "pbc_zero");
        ja_e(a, ja_movz(20, 0, 0));  /* fmax */
        ja_e(a, ja_movz(21, 0, 0));  /* n_total */
        ja_e(a, ja_movz(22, 0, 0));  /* i = 0..15 */
        ja_e(a, ja_add_i(23, 31, 128)); /* path[80] */
        /* Write prefix "/sys/devices/system/cpu/cpu" */
        static const char pbc_pfx[] = "/sys/devices/system/cpu/cpu";
        static const char pbc_sfx[] = "/cpufreq/cpuinfo_max_freq";
        for (size_t k = 0; k < sizeof(pbc_pfx) - 1; k++) {
            ja_e(a, ja_movz(10, (uint16_t)(unsigned char)pbc_pfx[k], 0));
            ja_e(a, 0x39000000U | ((uint32_t)k << 10) | (23U << 5) | 10U);
        }
        ja_label(a, "pbc_lp");
        ja_e(a, ja_cmp_i(22, 16)); ja_bcond(a, JA_GE, "pbc_eval");
        /* Clear freqs[i] = 0 (reload x15 = sp in case of prior iteration) */
        ja_e(a, ja_add_i(15, 31, 0));
        ja_e(a, ja_lsl_i(10, 22, 3));
        ja_e(a, ja_movz(9, 0, 0));
        ja_e(a, ja_str_x_r(9, 15, 10));
        /* Append decimal i at path+27 */
        ja_e(a, ja_add_i(11, 23, 27));
        ja_e(a, ja_cmp_i(22, 10)); ja_bcond(a, JA_LT, "pbc_d1");
        ja_e(a, ja_movz(10, 49, 0)); /* '1' */
        ja_e(a, 0x3900016AU);        /* strb w10, [x11, #0] */
        ja_e(a, ja_add_i(11, 11, 1));
        ja_e(a, ja_sub_i(10, 22, 10));
        ja_e(a, ja_add_i(10, 10, 48));
        ja_e(a, 0x3900016AU);
        ja_e(a, ja_add_i(11, 11, 1));
        ja_b(a, "pbc_sfx");
        ja_label(a, "pbc_d1");
        ja_e(a, ja_add_i(10, 22, 48));
        ja_e(a, 0x3900016AU);
        ja_e(a, ja_add_i(11, 11, 1));
        ja_label(a, "pbc_sfx");
        for (size_t k = 0; k < sizeof(pbc_sfx); k++) {
            ja_e(a, ja_movz(10, (uint16_t)(unsigned char)pbc_sfx[k], 0));
            ja_e(a, 0x39000000U | ((uint32_t)k << 10) | (11U << 5) | 10U);
        }
        /* SYS_openat(AT_FDCWD=-100, path, O_RDONLY=0, 0) */
        ja_load_i64(a, 0, -100LL);
        ja_e(a, ja_mov(1, 23));
        ja_e(a, ja_movz(2, 0, 0));
        ja_e(a, ja_movz(3, 0, 0));
        ja_e(a, ja_movz(8, 56, 0));
        ja_e(a, JA_SVC);
        ja_e(a, ja_cmp_i(0, 0)); ja_bcond(a, JA_LT, "pbc_nxt");
        ja_e(a, ja_mov(24, 0));      /* fd */
        ja_e(a, ja_add_i(1, 31, 208));
        ja_e(a, ja_movz(2, 31, 0));
        ja_e(a, ja_movz(8, 63, 0));  /* SYS_read */
        ja_e(a, JA_SVC);
        ja_e(a, ja_mov(12, 0));      /* nread */
        ja_e(a, ja_mov(0, 24));
        ja_e(a, ja_movz(8, 57, 0));  /* SYS_close */
        ja_e(a, JA_SVC);
        ja_e(a, ja_cmp_i(12, 0)); ja_bcond(a, JA_LE, "pbc_nxt");
        ja_e(a, ja_movz(13, 0, 0));  /* fv */
        ja_e(a, ja_movz(14, 0, 0));  /* k */
        ja_e(a, ja_add_i(16, 31, 208)); /* x16 = read buf (preserve x15 = sp freqs[]) */
        ja_label(a, "pbc_prs");
        ja_e(a, ja_cmp_r(14, 12)); ja_bcond(a, JA_GE, "pbc_pdd");
        ja_e(a, ja_ldrb_r(10, 16, 14));
        ja_e(a, ja_cmp_i(10, 48)); ja_bcond(a, JA_LT, "pbc_pdd");
        ja_e(a, ja_cmp_i(10, 57)); ja_bcond(a, JA_GT, "pbc_pdd");
        ja_e(a, ja_movz(9, 10, 0)); ja_e(a, ja_mul(13, 13, 9));
        ja_e(a, ja_sub_i(10, 10, 48)); ja_e(a, ja_add_r(13, 13, 10));
        ja_e(a, ja_add_i(14, 14, 1));
        ja_b(a, "pbc_prs");
        ja_label(a, "pbc_pdd");
        ja_e(a, ja_cmp_i(13, 0)); ja_bcond(a, JA_LE, "pbc_nxt");
        ja_e(a, ja_add_i(15, 31, 0));
        ja_e(a, ja_lsl_i(10, 22, 3));
        ja_e(a, ja_str_x_r(13, 15, 10));
        ja_e(a, ja_add_i(21, 21, 1));
        ja_e(a, ja_cmp_r(13, 20)); ja_bcond(a, JA_LE, "pbc_nxt");
        ja_e(a, ja_mov(20, 13));
        ja_label(a, "pbc_nxt");
        ja_e(a, ja_add_i(22, 22, 1));
        ja_b(a, "pbc_lp");
        ja_label(a, "pbc_eval");
        ja_e(a, ja_cmp_i(21, 2)); ja_bcond(a, JA_LT, "pbc_zero");
        ja_e(a, ja_cmp_i(20, 0)); ja_bcond(a, JA_LE, "pbc_zero");
        ja_e(a, ja_add_i(15, 31, 0)); /* freqs[0..15] at sp */
        ja_e(a, ja_movz(11, 0, 0));  /* mask0 */
        ja_e(a, ja_movz(12, 0, 0));  /* n_big */
        ja_e(a, ja_movz(14, 85, 0)); ja_e(a, ja_mul(14, 20, 14)); /* fmax * 85 */
        ja_e(a, ja_movz(22, 0, 0));
        ja_label(a, "pbc_ml");
        ja_e(a, ja_cmp_i(22, 16)); ja_bcond(a, JA_GE, "pbc_md");
        ja_e(a, ja_lsl_i(10, 22, 3));
        ja_e(a, ja_ldr_x_r(13, 15, 10));
        ja_cbz(a, 13, "pbc_mn");
        ja_e(a, ja_movz(9, 100, 0)); ja_e(a, ja_mul(13, 13, 9));
        ja_e(a, ja_cmp_r(13, 14)); ja_bcond(a, JA_LT, "pbc_mn");
        ja_e(a, ja_movz(9, 1, 0));
        ja_e(a, 0x9AC02000U | (22U << 16) | (9U << 5) | 9U); /* lslv x9, x9, x22 */
        ja_e(a, 0xAA000000U | (9U << 16) | (11U << 5) | 11U); /* orr x11, x11, x9 */
        ja_e(a, ja_add_i(12, 12, 1));
        ja_label(a, "pbc_mn");
        ja_e(a, ja_add_i(22, 22, 1));
        ja_b(a, "pbc_ml");
        ja_label(a, "pbc_md");
        ja_e(a, ja_cmp_r(12, 19)); ja_bcond(a, JA_LT, "pbc_zero");
        ja_e(a, ja_cmp_r(12, 21)); ja_bcond(a, JA_GE, "pbc_zero");
        ja_e(a, ja_str_o(11, 31, 240));
        ja_e(a, ja_movz(9, 0, 0)); ja_e(a, ja_str_o(9, 31, 248));
        ja_e(a, ja_movz(0, 0, 0));
        ja_e(a, ja_movz(1, 16, 0));
        ja_e(a, ja_add_i(2, 31, 240));
        ja_e(a, ja_movz(8, 122, 0)); /* SYS_sched_setaffinity */
        ja_e(a, JA_SVC);
        ja_cbnz(a, 0, "pbc_zero");
        ja_e(a, ja_mov(0, 12));
        ja_b(a, "pbc_ret");
        ja_label(a, "pbc_zero");
        ja_e(a, ja_movz(0, 0, 0));
        ja_label(a, "pbc_ret");
        ja_e(a, ja_ldr_o(30, 31, 304));
        ja_e(a, ja_ldp_x(23, 24, 31, 288));
        ja_e(a, ja_ldp_x(21, 22, 31, 272));
        ja_e(a, ja_ldp_x(19, 20, 31, 256));
        ja_e(a, ja_add_i(31, 31, 320));
        ja_e(a, JA_RET);

        if (ctx.need_tr) {
        /* jc_gqa_attn_core(ctx=x0): native GQA causal attention (FP16, INT8 G=32, INT4 G=32, sliding window) */
        ja_label(a, "jc_gqa_attn_core");
        ja_e(a, ja_sub_i(31, 31, 224));
        ja_e(a, ja_stp_x(19, 20, 31, 0));
        ja_e(a, ja_stp_x(21, 22, 31, 16));
        ja_e(a, ja_stp_x(23, 24, 31, 32));
        ja_e(a, ja_stp_x(25, 26, 31, 48));
        ja_e(a, ja_stp_x(27, 28, 31, 64));
        ja_e(a, ja_stp_x(29, 30, 31, 80));
        ja_e(a, ja_add_i(29, 31, 0)); /* x29 = sp (avoids [sp, #imm] FP load/store in emu) */
        ja_e(a, ja_mov(19, 0)); /* ctx */
        ja_e(a, ja_ldr_o(9, 19, 0x38)); /* st */
        ja_e(a, ja_ldr_o(20, 9, 9 * 8));  /* d */
        ja_e(a, ja_ldr_o(21, 9, 11 * 8)); /* nh */
        ja_e(a, ja_ldr_o(22, 9, 12 * 8)); /* nkv */
        ja_e(a, ja_ldr_o(23, 9, 20 * 8)); /* ms */
        ja_e(a, ja_ldr_o(26, 9, 30 * 8)); /* kv_mode */
        ja_e(a, ja_ldr_o(27, 9, 31 * 8)); /* kv_win */
        ja_e(a, ja_ldr_o(28, 9, 53 * 8)); /* ngrp */
        ja_e(a, ja_cmp_i(20, 0)); ja_bcond(a, JA_LE, "jc_oob");
        ja_e(a, ja_cmp_i(21, 0)); ja_bcond(a, JA_LE, "jc_oob");
        ja_e(a, ja_cmp_i(22, 0)); ja_bcond(a, JA_LE, "jc_oob");
        ja_e(a, ja_cmp_i(23, 0)); ja_bcond(a, JA_LE, "jc_oob");
        ja_e(a, ja_udiv(24, 20, 21));     /* hd = d / nh */
        ja_e(a, ja_mul(25, 22, 24));      /* kv_dim = nkv * hd */
        ja_e(a, ja_cmp_i(28, 1)); ja_bcond(a, JA_GE, "ga_ng_ok");
        ja_e(a, ja_add_i(28, 25, 31)); ja_e(a, ja_lsr_i(28, 28, 5));
        ja_label(a, "ga_ng_ok");
        ja_e(a, ja_udiv(10, 21, 22)); ja_e(a, ja_str_o(10, 31, 104)); /* grp = nh / nkv */
        /* bps */
        ja_e(a, ja_lsl_i(10, 25, 1));
        ja_e(a, ja_cmp_i(26, 0)); ja_bcond(a, JA_EQ, "ga_bps");
        ja_e(a, ja_mov(10, 25));
        ja_e(a, ja_cmp_i(26, 1)); ja_bcond(a, JA_EQ, "ga_bps");
        ja_e(a, ja_add_i(10, 25, 1)); ja_e(a, ja_lsr_i(10, 10, 1));
        ja_label(a, "ga_bps");
        ja_e(a, ja_str_o(10, 31, 120));
        /* t_start = (kv_win==1 && pos>=ms) ? pos-ms+1 : 0 */
        ja_e(a, ja_ldr_o(11, 19, 0x48)); /* pos */
        ja_e(a, ja_movz(12, 0, 0));
        ja_e(a, ja_cmp_i(27, 1)); ja_bcond(a, JA_NE, "ga_ts");
        ja_e(a, ja_cmp_r(11, 23)); ja_bcond(a, JA_LT, "ga_ts");
        ja_e(a, ja_sub_r(12, 11, 23)); ja_e(a, ja_add_i(12, 12, 1));
        ja_label(a, "ga_ts");
        ja_e(a, ja_str_o(12, 31, 112));
        ja_e(a, ja_sub_r(13, 11, 12)); ja_e(a, ja_add_i(13, 13, 1)); /* span */
        ja_e(a, ja_ldr_o(14, 19, 0x58)); /* sc_n */
        ja_e(a, ja_cmp_r(13, 14)); ja_bcond(a, JA_GT, "jc_oob");
        ja_e(a, ja_str_o(13, 31, 168));
        /* inv_sq = 1.0f / sqrtf((float)hd) */
        ja_e(a, ja_scvtf_sw(0, 24));
        ja_e(a, ja_fsqrt_s(0, 0));
        ja_mov_f32(a, 1, 1.0f, 16);
        ja_e(a, ja_fdiv_s(0, 1, 0));
        ja_e(a, ja_str_s_o(0, 29, 184));
        /* h loop */
        ja_e(a, ja_movz(10, 0, 0));
        ja_e(a, ja_str_o(10, 31, 128));
        ja_label(a, "ga_hl");
        ja_e(a, ja_ldr_o(10, 31, 128));
        ja_e(a, ja_cmp_r(10, 21)); ja_bcond(a, JA_GE, "ga_done");
        ja_e(a, ja_ldr_o(11, 31, 104)); /* grp */
        ja_e(a, ja_udiv(11, 10, 11));   /* kh */
        ja_e(a, ja_mul(11, 11, 24));    /* kvh_off */
        ja_e(a, ja_str_o(11, 31, 136));
        ja_e(a, ja_mul(12, 10, 24)); ja_e(a, ja_lsl_i(12, 12, 2));
        ja_e(a, ja_ldr_o(13, 19, 0x08)); ja_e(a, ja_add_r(13, 13, 12)); ja_e(a, ja_str_o(13, 31, 144)); /* qh */
        ja_e(a, ja_ldr_o(13, 19, 0x00)); ja_e(a, ja_add_r(13, 13, 12)); ja_e(a, ja_str_o(13, 31, 152)); /* ah */
        /* Pass 1: scores & mx */
        ja_mov_f32(a, 0, -1.0e30f, 16);
        ja_e(a, ja_str_s_o(0, 29, 192));
        ja_e(a, ja_ldr_o(10, 31, 112)); /* t = t_start */
        ja_e(a, ja_str_o(10, 31, 160));
        ja_label(a, "ga_p1t");
        ja_e(a, ja_ldr_o(10, 31, 160));
        ja_e(a, ja_ldr_o(11, 19, 0x48)); /* pos */
        ja_e(a, ja_cmp_r(10, 11)); ja_bcond(a, JA_GT, "ga_p2");
        /* tp = kv_win==1 ? t % ms : t */
        ja_e(a, ja_cmp_i(27, 1)); ja_bcond(a, JA_NE, "ga_tp1");
        ja_e(a, ja_udiv(12, 10, 23)); ja_e(a, ja_mul(12, 12, 23)); ja_e(a, ja_sub_r(10, 10, 12));
        ja_label(a, "ga_tp1");
        ja_e(a, ja_ldr_o(12, 19, 0x40)); /* layer */
        ja_e(a, ja_mul(12, 12, 23)); ja_e(a, ja_add_r(12, 12, 10)); /* sidx */
        ja_e(a, ja_ldr_o(13, 31, 120)); /* bps */
        ja_e(a, ja_mul(13, 12, 13));
        ja_e(a, ja_ldr_o(14, 19, 0x10)); ja_e(a, ja_add_r(14, 14, 13)); /* krow */
        ja_e(a, ja_mul(15, 12, 28)); ja_e(a, ja_lsl_i(15, 15, 2));
        ja_e(a, ja_ldr_o(13, 19, 0x20)); ja_e(a, ja_add_r(15, 13, 15)); /* ksr */
        ja_e(a, ja_ldr_o(8, 31, 144));  /* qh */
        ja_e(a, ja_ldr_o(9, 31, 136));  /* kvh_off */
        ja_e(a, ja_movi_16b(0, 0));     /* v0.4s = 0 (NEON accum) */
        ja_e(a, ja_fmov_sw(5, 31));     /* s5 = 0 (scalar tail) */
        ja_e(a, ja_movz(10, 0, 0));     /* j = 0 */
        ja_e(a, ja_cmp_i(26, 2)); ja_bcond(a, JA_EQ, "ga_k2_v");
        ja_e(a, ja_cmp_i(26, 1)); ja_bcond(a, JA_EQ, "ga_k1_v");
        /* FP16 K dot Q: NEON 4-lane fcvtl.4s + fmla.4s */
        ja_label(a, "ga_k0_v");
        ja_e(a, ja_add_i(16, 10, 4));
        ja_e(a, ja_cmp_r(16, 24)); ja_bcond(a, JA_GT, "ga_k0_t");
        ja_e(a, ja_add_r(11, 9, 10));
        ja_e(a, ja_lsl_i(12, 11, 1)); ja_e(a, ja_add_r(12, 14, 12));
        ja_e(a, ja_ldr_d_o(1, 12, 0));
        ja_e(a, ja_fcvtl_4s(1, 1));
        ja_e(a, ja_lsl_i(13, 10, 2)); ja_e(a, ja_add_r(13, 8, 13));
        ja_e(a, ja_ldr_q(2, 13, 0));
        ja_e(a, ja_fmla_4s(0, 1, 2));
        ja_e(a, ja_add_i(10, 10, 4));
        ja_b(a, "ga_k0_v");
        ja_label(a, "ga_k0_t");
        ja_e(a, ja_cmp_r(10, 24)); ja_bcond(a, JA_GE, "ga_kjd");
        ja_e(a, ja_add_r(11, 9, 10));
        ja_e(a, ja_lsl_i(12, 11, 1)); ja_e(a, ja_add_r(12, 14, 12));
        ja_e(a, ja_ldr_h_o(1, 12, 0)); ja_e(a, ja_fcvts_h(1, 1));
        ja_e(a, ja_lsl_i(12, 10, 2)); ja_e(a, ja_ldr_s_r(2, 8, 12));
        ja_e(a, ja_fmul_s(1, 1, 2)); ja_e(a, ja_fadd_s(5, 5, 1));
        ja_e(a, ja_add_i(10, 10, 1));
        ja_b(a, "ga_k0_t");
        /* INT8 G=32 K dot Q: NEON 4-lane sshll+scvtf+fmla.4s */
        ja_label(a, "ga_k1_v");
        ja_e(a, ja_cmp_r(10, 24)); ja_bcond(a, JA_GE, "ga_kjd");
        ja_e(a, ja_add_r(11, 9, 10));
        ja_e(a, ja_add_i(16, 10, 4));
        ja_e(a, ja_cmp_r(16, 24)); ja_bcond(a, JA_GT, "ga_k1_s");
        ja_e(a, ja_and_31(16, 11));
        ja_e(a, ja_cmp_i(16, 28)); ja_bcond(a, JA_GT, "ga_k1_s");
        ja_e(a, ja_add_r(12, 14, 11));
        ja_e(a, ja_ldr_s_o(1, 12, 0));
        ja_e(a, 0x0F08A400U | (1U << 5) | 1U); /* sshll v1.8h, v1.8b, #0 */
        ja_e(a, 0x0F10A400U | (1U << 5) | 1U); /* sshll v1.4s, v1.4h, #0 */
        ja_e(a, ja_scvtf_4s(1, 1));
        ja_e(a, ja_lsr_i(12, 11, 5)); ja_e(a, ja_lsl_i(12, 12, 2));
        ja_e(a, ja_ldr_s_r(3, 15, 12)); ja_e(a, ja_dup_4s_s0(3, 3));
        ja_e(a, ja_fmul_4s(1, 1, 3));
        ja_e(a, ja_lsl_i(13, 10, 2)); ja_e(a, ja_add_r(13, 8, 13));
        ja_e(a, ja_ldr_q(2, 13, 0));
        ja_e(a, ja_fmla_4s(0, 1, 2));
        ja_e(a, ja_add_i(10, 10, 4));
        ja_b(a, "ga_k1_v");
        ja_label(a, "ga_k1_s");
        ja_e(a, ja_ldrsb_r(12, 14, 11)); ja_e(a, ja_scvtf_sw(1, 12));
        ja_e(a, ja_lsr_i(12, 11, 5)); ja_e(a, ja_lsl_i(12, 12, 2));
        ja_e(a, ja_ldr_s_r(2, 15, 12)); ja_e(a, ja_fmul_s(1, 1, 2));
        ja_e(a, ja_lsl_i(12, 10, 2)); ja_e(a, ja_ldr_s_r(2, 8, 12));
        ja_e(a, ja_fmul_s(1, 1, 2)); ja_e(a, ja_fadd_s(5, 5, 1));
        ja_e(a, ja_add_i(10, 10, 1));
        ja_b(a, "ga_k1_v");
        /* INT4 G=32 K dot Q: NEON 4-lane nibble pack + scvtf + fmla.4s */
        ja_label(a, "ga_k2_v");
        ja_e(a, ja_cmp_r(10, 24)); ja_bcond(a, JA_GE, "ga_kjd");
        ja_e(a, ja_add_r(11, 9, 10));
        ja_e(a, ja_add_i(16, 10, 4));
        ja_e(a, ja_cmp_r(16, 24)); ja_bcond(a, JA_GT, "ga_k2_s");
        ja_e(a, ja_and_1(16, 11)); ja_cbnz(a, 16, "ga_k2_s");
        ja_e(a, ja_and_31(16, 11));
        ja_e(a, ja_cmp_i(16, 28)); ja_bcond(a, JA_GT, "ga_k2_s");
        ja_e(a, ja_lsr_i(12, 11, 1));
        ja_e(a, ja_ldrb_r(13, 14, 12));
        ja_e(a, ja_add_i(12, 12, 1)); ja_e(a, ja_ldrb_r(16, 14, 12));
        ja_e(a, ja_and_15(17, 13)); ja_e(a, ja_sub_i(17, 17, 8)); ja_e(a, ja_ins_s_w(1, 17, 0));
        ja_e(a, ja_lsr_i(17, 13, 4)); ja_e(a, ja_sub_i(17, 17, 8)); ja_e(a, ja_ins_s_w(1, 17, 1));
        ja_e(a, ja_and_15(17, 16)); ja_e(a, ja_sub_i(17, 17, 8)); ja_e(a, ja_ins_s_w(1, 17, 2));
        ja_e(a, ja_lsr_i(17, 16, 4)); ja_e(a, ja_sub_i(17, 17, 8)); ja_e(a, ja_ins_s_w(1, 17, 3));
        ja_e(a, ja_scvtf_4s(1, 1));
        ja_e(a, ja_lsr_i(12, 11, 5)); ja_e(a, ja_lsl_i(12, 12, 2));
        ja_e(a, ja_ldr_s_r(3, 15, 12)); ja_e(a, ja_dup_4s_s0(3, 3));
        ja_e(a, ja_fmul_4s(1, 1, 3));
        ja_e(a, ja_lsl_i(13, 10, 2)); ja_e(a, ja_add_r(13, 8, 13));
        ja_e(a, ja_ldr_q(2, 13, 0));
        ja_e(a, ja_fmla_4s(0, 1, 2));
        ja_e(a, ja_add_i(10, 10, 4));
        ja_b(a, "ga_k2_v");
        ja_label(a, "ga_k2_s");
        ja_e(a, ja_lsr_i(12, 11, 1)); ja_e(a, ja_ldrb_r(12, 14, 12));
        ja_e(a, ja_and_1(13, 11)); ja_e(a, ja_lsl_i(13, 13, 2));
        ja_e(a, ja_lsrv(12, 12, 13)); ja_e(a, ja_and_15(12, 12)); ja_e(a, ja_sub_i(12, 12, 8));
        ja_e(a, ja_scvtf_sw(1, 12));
        ja_e(a, ja_lsr_i(12, 11, 5)); ja_e(a, ja_lsl_i(12, 12, 2));
        ja_e(a, ja_ldr_s_r(2, 15, 12)); ja_e(a, ja_fmul_s(1, 1, 2));
        ja_e(a, ja_lsl_i(12, 10, 2)); ja_e(a, ja_ldr_s_r(2, 8, 12));
        ja_e(a, ja_fmul_s(1, 1, 2)); ja_e(a, ja_fadd_s(5, 5, 1));
        ja_e(a, ja_add_i(10, 10, 1));
        ja_b(a, "ga_k2_v");
        ja_label(a, "ga_kjd");
        ja_e(a, 0x6E20D400U); /* faddp v0.4s, v0.4s, v0.4s */
        ja_e(a, 0x7E30D800U); /* faddp s0, v0.2s */
        ja_e(a, ja_fadd_s(0, 0, 5));
        ja_e(a, ja_ldr_s_o(1, 29, 184)); /* inv_sq */
        ja_e(a, ja_fmul_s(0, 0, 1));
        ja_e(a, ja_ldr_o(10, 31, 160));
        ja_e(a, ja_ldr_o(11, 31, 112));
        ja_e(a, ja_sub_r(10, 10, 11)); ja_e(a, ja_lsl_i(10, 10, 2));
        ja_e(a, ja_ldr_o(12, 19, 0x30));
        ja_e(a, ja_str_s_r(0, 12, 10));
        ja_e(a, ja_ldr_s_o(1, 29, 192));
        ja_e(a, 0x1E202000U | (1U << 16) | (0U << 5)); /* fcmp s0, s1 */
        ja_bcond(a, JA_LE, "ga_nmx");
        ja_e(a, ja_str_s_o(0, 29, 192));
        ja_label(a, "ga_nmx");
        ja_e(a, ja_ldr_o(10, 31, 160)); ja_e(a, ja_add_i(10, 10, 1)); ja_e(a, ja_str_o(10, 31, 160));
        ja_b(a, "ga_p1t");
        /* Pass 2: exp(sc[t] - mx) & sum_e */
        ja_label(a, "ga_p2");
        ja_e(a, ja_fmov_sw(0, 31)); ja_e(a, ja_str_s_o(0, 29, 200)); /* sum_e = 0 */
        ja_e(a, ja_movz(10, 0, 0)); ja_e(a, ja_str_o(10, 31, 160));
        ja_label(a, "ga_p2l");
        ja_e(a, ja_ldr_o(10, 31, 160));
        ja_e(a, ja_ldr_o(11, 31, 168));
        ja_e(a, ja_cmp_r(10, 11)); ja_bcond(a, JA_GE, "ga_p3");
        ja_e(a, ja_lsl_i(12, 10, 2));
        ja_e(a, ja_ldr_o(13, 19, 0x30));
        ja_e(a, ja_ldr_s_r(0, 13, 12));
        ja_e(a, ja_ldr_s_o(1, 29, 192));
        ja_e(a, ja_fsub_s(0, 0, 1));
        ja_bl(a, "jc_exp_s");
        ja_e(a, ja_ldr_o(10, 31, 160)); ja_e(a, ja_lsl_i(12, 10, 2));
        ja_e(a, ja_ldr_o(13, 19, 0x30));
        ja_e(a, ja_str_s_r(0, 13, 12));
        ja_e(a, ja_ldr_s_o(1, 29, 200)); ja_e(a, ja_fadd_s(1, 1, 0)); ja_e(a, ja_str_s_o(1, 29, 200));
        ja_e(a, ja_add_i(10, 10, 1)); ja_e(a, ja_str_o(10, 31, 160));
        ja_b(a, "ga_p2l");
        /* Pass 3: weighted sum of V */
        ja_label(a, "ga_p3");
        ja_e(a, ja_ldr_s_o(0, 29, 200));
        ja_mov_f32(a, 1, 1.0f, 16);
        ja_e(a, ja_fdiv_s(0, 1, 0));
        ja_e(a, ja_str_s_o(0, 29, 208)); /* inv_se */
        /* Zero ah[0..hd-1] */
        ja_e(a, ja_ldr_o(8, 31, 152));
        ja_e(a, ja_fmov_sw(0, 31));
        ja_e(a, ja_movz(10, 0, 0));
        ja_label(a, "ga_zl");
        ja_e(a, ja_cmp_r(10, 24)); ja_bcond(a, JA_GE, "ga_p3t_i");
        ja_e(a, ja_lsl_i(12, 10, 2)); ja_e(a, ja_str_s_r(0, 8, 12));
        ja_e(a, ja_add_i(10, 10, 1)); ja_b(a, "ga_zl");
        ja_label(a, "ga_p3t_i");
        ja_e(a, ja_ldr_o(10, 31, 112)); ja_e(a, ja_str_o(10, 31, 160));
        ja_label(a, "ga_p3t");
        ja_e(a, ja_ldr_o(10, 31, 160));
        ja_e(a, ja_ldr_o(11, 19, 0x48));
        ja_e(a, ja_cmp_r(10, 11)); ja_bcond(a, JA_GT, "ga_hn");
        ja_e(a, ja_ldr_o(11, 31, 112)); ja_e(a, ja_sub_r(11, 10, 11)); ja_e(a, ja_lsl_i(11, 11, 2));
        ja_e(a, ja_ldr_o(12, 19, 0x30)); ja_e(a, ja_ldr_s_r(0, 12, 11));
        ja_e(a, ja_ldr_s_o(1, 29, 208)); ja_e(a, ja_fmul_s(0, 0, 1)); /* w in s0 */
        ja_e(a, ja_cmp_i(27, 1)); ja_bcond(a, JA_NE, "ga_tp3");
        ja_e(a, ja_udiv(12, 10, 23)); ja_e(a, ja_mul(12, 12, 23)); ja_e(a, ja_sub_r(10, 10, 12));
        ja_label(a, "ga_tp3");
        ja_e(a, ja_ldr_o(12, 19, 0x40)); ja_e(a, ja_mul(12, 12, 23)); ja_e(a, ja_add_r(12, 12, 10));
        ja_e(a, ja_ldr_o(13, 31, 120)); ja_e(a, ja_mul(13, 12, 13));
        ja_e(a, ja_ldr_o(14, 19, 0x18)); ja_e(a, ja_add_r(14, 14, 13)); /* vrow */
        ja_e(a, ja_mul(15, 12, 28)); ja_e(a, ja_lsl_i(15, 15, 2));
        ja_e(a, ja_ldr_o(13, 19, 0x28)); ja_e(a, ja_add_r(15, 13, 15)); /* vsr */
        ja_e(a, ja_ldr_o(8, 31, 152)); /* ah */
        ja_e(a, ja_ldr_o(9, 31, 136)); /* kvh_off */
        ja_e(a, ja_dup_4s_s0(4, 0));   /* v4.4s = w */
        ja_e(a, ja_movz(10, 0, 0));
        ja_e(a, ja_cmp_i(26, 2)); ja_bcond(a, JA_EQ, "ga_v2_v");
        ja_e(a, ja_cmp_i(26, 1)); ja_bcond(a, JA_EQ, "ga_v1_v");
        /* FP16 V accum: NEON 4-lane fcvtl.4s + fmla.4s */
        ja_label(a, "ga_v0_v");
        ja_e(a, ja_add_i(16, 10, 4));
        ja_e(a, ja_cmp_r(16, 24)); ja_bcond(a, JA_GT, "ga_v0_t");
        ja_e(a, ja_add_r(11, 9, 10));
        ja_e(a, ja_lsl_i(12, 11, 1)); ja_e(a, ja_add_r(12, 14, 12));
        ja_e(a, ja_ldr_d_o(1, 12, 0));
        ja_e(a, ja_fcvtl_4s(1, 1));
        ja_e(a, ja_lsl_i(13, 10, 2)); ja_e(a, ja_add_r(13, 8, 13));
        ja_e(a, ja_ldr_q(2, 13, 0));
        ja_e(a, ja_fmla_4s(2, 1, 4));
        ja_e(a, ja_str_q(2, 13, 0));
        ja_e(a, ja_add_i(10, 10, 4));
        ja_b(a, "ga_v0_v");
        ja_label(a, "ga_v0_t");
        ja_e(a, ja_cmp_r(10, 24)); ja_bcond(a, JA_GE, "ga_vjd");
        ja_e(a, ja_add_r(11, 9, 10));
        ja_e(a, ja_lsl_i(12, 11, 1)); ja_e(a, ja_add_r(12, 14, 12));
        ja_e(a, ja_ldr_h_o(1, 12, 0)); ja_e(a, ja_fcvts_h(1, 1));
        ja_e(a, ja_lsl_i(12, 10, 2)); ja_e(a, ja_ldr_s_r(2, 8, 12));
        ja_e(a, ja_fmul_s(1, 1, 0)); ja_e(a, ja_fadd_s(2, 2, 1));
        ja_e(a, ja_str_s_r(2, 8, 12));
        ja_e(a, ja_add_i(10, 10, 1));
        ja_b(a, "ga_v0_t");
        /* INT8 G=32 V accum: NEON 4-lane sshll+scvtf+fmla.4s */
        ja_label(a, "ga_v1_v");
        ja_e(a, ja_cmp_r(10, 24)); ja_bcond(a, JA_GE, "ga_vjd");
        ja_e(a, ja_add_r(11, 9, 10));
        ja_e(a, ja_add_i(16, 10, 4));
        ja_e(a, ja_cmp_r(16, 24)); ja_bcond(a, JA_GT, "ga_v1_s");
        ja_e(a, ja_and_31(16, 11));
        ja_e(a, ja_cmp_i(16, 28)); ja_bcond(a, JA_GT, "ga_v1_s");
        ja_e(a, ja_add_r(12, 14, 11));
        ja_e(a, ja_ldr_s_o(1, 12, 0));
        ja_e(a, 0x0F08A400U | (1U << 5) | 1U);
        ja_e(a, 0x0F10A400U | (1U << 5) | 1U);
        ja_e(a, ja_scvtf_4s(1, 1));
        ja_e(a, ja_lsr_i(12, 11, 5)); ja_e(a, ja_lsl_i(12, 12, 2));
        ja_e(a, ja_ldr_s_r(3, 15, 12)); ja_e(a, ja_dup_4s_s0(3, 3));
        ja_e(a, ja_fmul_4s(1, 1, 3));
        ja_e(a, ja_lsl_i(13, 10, 2)); ja_e(a, ja_add_r(13, 8, 13));
        ja_e(a, ja_ldr_q(2, 13, 0));
        ja_e(a, ja_fmla_4s(2, 1, 4));
        ja_e(a, ja_str_q(2, 13, 0));
        ja_e(a, ja_add_i(10, 10, 4));
        ja_b(a, "ga_v1_v");
        ja_label(a, "ga_v1_s");
        ja_e(a, ja_ldrsb_r(12, 14, 11)); ja_e(a, ja_scvtf_sw(1, 12));
        ja_e(a, ja_lsr_i(12, 11, 5)); ja_e(a, ja_lsl_i(12, 12, 2));
        ja_e(a, ja_ldr_s_r(2, 15, 12)); ja_e(a, ja_fmul_s(1, 1, 2));
        ja_e(a, ja_lsl_i(12, 10, 2)); ja_e(a, ja_ldr_s_r(2, 8, 12));
        ja_e(a, ja_fmul_s(1, 1, 0)); ja_e(a, ja_fadd_s(2, 2, 1));
        ja_e(a, ja_str_s_r(2, 8, 12));
        ja_e(a, ja_add_i(10, 10, 1));
        ja_b(a, "ga_v1_v");
        /* INT4 G=32 V accum: NEON 4-lane nibble pack + scvtf + fmla.4s */
        ja_label(a, "ga_v2_v");
        ja_e(a, ja_cmp_r(10, 24)); ja_bcond(a, JA_GE, "ga_vjd");
        ja_e(a, ja_add_r(11, 9, 10));
        ja_e(a, ja_add_i(16, 10, 4));
        ja_e(a, ja_cmp_r(16, 24)); ja_bcond(a, JA_GT, "ga_v2_s");
        ja_e(a, ja_and_1(16, 11)); ja_cbnz(a, 16, "ga_v2_s");
        ja_e(a, ja_and_31(16, 11));
        ja_e(a, ja_cmp_i(16, 28)); ja_bcond(a, JA_GT, "ga_v2_s");
        ja_e(a, ja_lsr_i(12, 11, 1));
        ja_e(a, ja_ldrb_r(13, 14, 12));
        ja_e(a, ja_add_i(12, 12, 1)); ja_e(a, ja_ldrb_r(16, 14, 12));
        ja_e(a, ja_and_15(17, 13)); ja_e(a, ja_sub_i(17, 17, 8)); ja_e(a, ja_ins_s_w(1, 17, 0));
        ja_e(a, ja_lsr_i(17, 13, 4)); ja_e(a, ja_sub_i(17, 17, 8)); ja_e(a, ja_ins_s_w(1, 17, 1));
        ja_e(a, ja_and_15(17, 16)); ja_e(a, ja_sub_i(17, 17, 8)); ja_e(a, ja_ins_s_w(1, 17, 2));
        ja_e(a, ja_lsr_i(17, 16, 4)); ja_e(a, ja_sub_i(17, 17, 8)); ja_e(a, ja_ins_s_w(1, 17, 3));
        ja_e(a, ja_scvtf_4s(1, 1));
        ja_e(a, ja_lsr_i(12, 11, 5)); ja_e(a, ja_lsl_i(12, 12, 2));
        ja_e(a, ja_ldr_s_r(3, 15, 12)); ja_e(a, ja_dup_4s_s0(3, 3));
        ja_e(a, ja_fmul_4s(1, 1, 3));
        ja_e(a, ja_lsl_i(13, 10, 2)); ja_e(a, ja_add_r(13, 8, 13));
        ja_e(a, ja_ldr_q(2, 13, 0));
        ja_e(a, ja_fmla_4s(2, 1, 4));
        ja_e(a, ja_str_q(2, 13, 0));
        ja_e(a, ja_add_i(10, 10, 4));
        ja_b(a, "ga_v2_v");
        ja_label(a, "ga_v2_s");
        ja_e(a, ja_lsr_i(12, 11, 1)); ja_e(a, ja_ldrb_r(12, 14, 12));
        ja_e(a, ja_and_1(13, 11)); ja_e(a, ja_lsl_i(13, 13, 2));
        ja_e(a, ja_lsrv(12, 12, 13)); ja_e(a, ja_and_15(12, 12)); ja_e(a, ja_sub_i(12, 12, 8));
        ja_e(a, ja_scvtf_sw(1, 12));
        ja_e(a, ja_lsr_i(12, 11, 5)); ja_e(a, ja_lsl_i(12, 12, 2));
        ja_e(a, ja_ldr_s_r(2, 15, 12)); ja_e(a, ja_fmul_s(1, 1, 2));
        ja_e(a, ja_lsl_i(12, 10, 2)); ja_e(a, ja_ldr_s_r(2, 8, 12));
        ja_e(a, ja_fmul_s(1, 1, 0)); ja_e(a, ja_fadd_s(2, 2, 1));
        ja_e(a, ja_str_s_r(2, 8, 12));
        ja_e(a, ja_add_i(10, 10, 1));
        ja_b(a, "ga_v2_v");
        ja_label(a, "ga_vjd");
        ja_e(a, ja_ldr_o(10, 31, 160)); ja_e(a, ja_add_i(10, 10, 1)); ja_e(a, ja_str_o(10, 31, 160));
        ja_b(a, "ga_p3t");
        ja_label(a, "ga_hn");
        ja_e(a, ja_ldr_o(10, 31, 128)); ja_e(a, ja_add_i(10, 10, 1)); ja_e(a, ja_str_o(10, 31, 128));
        ja_b(a, "ga_hl");
        ja_label(a, "ga_done");
        ja_e(a, ja_ldp_x(29, 30, 31, 80));
        ja_e(a, ja_ldp_x(27, 28, 31, 64));
        ja_e(a, ja_ldp_x(25, 26, 31, 48));
        ja_e(a, ja_ldp_x(23, 24, 31, 32));
        ja_e(a, ja_ldp_x(21, 22, 31, 16));
        ja_e(a, ja_ldp_x(19, 20, 31, 0));
        ja_e(a, ja_add_i(31, 31, 224));
        ja_e(a, JA_RET);
        }
    }

    if (ctx.need_pf) {
        JyAsm *a = &asm_obj;
        /* Phase 4/5 (P2.4): persistent 1-slot SYS_clone + futex async madvise/pread64 worker ([x28+56] = pf_state)
         * Layout: +0x00 req_seq(u32), +0x04 done_seq(u32), +0x08 worker_sleep(u32), +0x0C spawned(u32: 0/1/2),
         *         +0x10 addr(u64), +0x18 len(u64), +0x20 waiter_sleep(u32), +0x24 op(u32: 0=madvise, 1=pread64),
         *         +0x28 fd(i64), +0x30 off(i64), +0x38 last_ret(i64), +0xFFF0 stack top. */
        ja_label(a, "jc_pf_sync");
        ja_e(a, ja_ldr_o(9, 28, 56));
        ja_cbz(a, 9, "pfs_zero");
        ja_e(a, ja_add_i(10, 9, 0x0C));
        ja_e(a, ja_ldar_w(11, 10));
        ja_e(a, ja_cmp_i(11, 1)); ja_bcond(a, JA_NE, "pfs_ret");
        ja_label(a, "pfs_lp");
        ja_e(a, ja_add_i(10, 9, 0x00));
        ja_e(a, ja_ldar_w(12, 10)); /* req_seq */
        ja_e(a, ja_add_i(10, 9, 0x04));
        ja_e(a, ja_ldar_w(13, 10)); /* done_seq */
        ja_e(a, ja_cmp_r(13, 12)); ja_bcond(a, JA_EQ, "pfs_ret");
        ja_e(a, ja_add_i(11, 9, 0x20));
        ja_e(a, ja_movz(14, 1, 0));
        ja_e(a, ja_stlr_w(14, 11)); /* waiter_sleep = 1 */
        ja_e(a, ja_ldar_w(13, 10)); /* re-check done_seq */
        ja_e(a, ja_cmp_r(13, 12)); ja_bcond(a, JA_EQ, "pfs_clr");
        ja_e(a, ja_mov(0, 10));     /* &done_seq */
        ja_e(a, ja_movz(1, 128, 0));/* FUTEX_WAIT_PRIVATE */
        ja_e(a, ja_mov(2, 13));     /* expected done_seq */
        ja_e(a, ja_movz(3, 0, 0));
        ja_e(a, ja_movz(4, 0, 0));
        ja_e(a, ja_movz(5, 0, 0));
        ja_e(a, ja_movz(8, 98, 0)); /* SYS_futex */
        ja_e(a, JA_SVC);
        ja_b(a, "pfs_lp");
        ja_label(a, "pfs_clr");
        ja_e(a, ja_stlr_w(31, 11));
        ja_label(a, "pfs_ret");
        ja_e(a, ja_ldr_o(0, 9, 0x38)); /* last_ret */
        ja_e(a, JA_RET);
        ja_label(a, "pfs_zero");
        ja_e(a, ja_movz(0, 0, 0));
        ja_e(a, JA_RET);

        ja_label(a, "jc_pf_worker");
        ja_e(a, ja_mov(19, 14));    /* pf_state */
        ja_e(a, ja_movz(20, 0, 0)); /* last_seq = 0 */
        ja_label(a, "pfw_lp");
        ja_e(a, ja_add_i(10, 19, 0x00));
        ja_e(a, ja_ldar_w(21, 10)); /* req_seq */
        ja_e(a, ja_cmp_r(21, 20)); ja_bcond(a, JA_NE, "pfw_run");
        ja_e(a, ja_add_i(11, 19, 0x08));
        ja_e(a, ja_movz(12, 1, 0));
        ja_e(a, ja_stlr_w(12, 11)); /* worker_sleep = 1 */
        ja_e(a, ja_ldar_w(21, 10));
        ja_e(a, ja_cmp_r(21, 20)); ja_bcond(a, JA_NE, "pfw_woke");
        ja_e(a, ja_mov(0, 10));     /* &req_seq */
        ja_e(a, ja_movz(1, 128, 0));/* FUTEX_WAIT_PRIVATE */
        ja_e(a, ja_mov(2, 21));
        ja_e(a, ja_movz(3, 0, 0));
        ja_e(a, ja_movz(4, 0, 0));
        ja_e(a, ja_movz(5, 0, 0));
        ja_e(a, ja_movz(8, 98, 0));
        ja_e(a, JA_SVC);
        ja_label(a, "pfw_woke");
        ja_e(a, ja_add_i(11, 19, 0x08));
        ja_e(a, ja_stlr_w(31, 11));
        ja_b(a, "pfw_lp");
        ja_label(a, "pfw_run");
        ja_e(a, ja_ldr_w_o(15, 19, 0x24)); /* op */
        ja_e(a, ja_cmp_i(15, 1)); ja_bcond(a, JA_EQ, "pfw_pr");
        ja_e(a, ja_ldr_o(0, 19, 0x10)); /* addr */
        ja_e(a, ja_ldr_o(1, 19, 0x18)); /* len */
        ja_cbz(a, 0, "pfw_z");
        ja_cbz(a, 1, "pfw_z");
        ja_e(a, ja_movz(2, 3, 0));      /* MADV_WILLNEED */
        ja_e(a, ja_movz(8, 233, 0));    /* SYS_madvise */
        ja_e(a, JA_SVC);
        ja_label(a, "pfw_z");
        ja_e(a, ja_movz(22, 0, 0));
        ja_b(a, "pfw_done");
        ja_label(a, "pfw_pr");
        ja_e(a, ja_movz(22, 0, 0));     /* got = 0 */
        ja_e(a, ja_ldr_o(23, 19, 0x10)); /* dst */
        ja_e(a, ja_ldr_o(24, 19, 0x18)); /* len */
        ja_e(a, ja_ldr_o(25, 19, 0x28)); /* fd */
        ja_e(a, ja_ldr_o(26, 19, 0x30)); /* off */
        ja_label(a, "pfw_prl");
        ja_e(a, ja_cmp_r(22, 24)); ja_bcond(a, JA_GE, "pfw_done");
        ja_e(a, ja_mov(0, 25));
        ja_e(a, ja_add_r(1, 23, 22));
        ja_e(a, ja_sub_r(2, 24, 22));
        ja_e(a, ja_add_r(3, 26, 22));
        ja_e(a, ja_movz(8, 67, 0));     /* SYS_pread64 */
        ja_e(a, JA_SVC);
        ja_e(a, ja_cmp_i(0, 0)); ja_bcond(a, JA_GT, "pfw_add");
        ja_cbz(a, 0, "pfw_done");
        ja_load_i64(a, 12, -4LL);
        ja_e(a, ja_cmp_r(0, 12)); ja_bcond(a, JA_EQ, "pfw_prl");
        ja_load_i64(a, 22, -1LL);
        ja_b(a, "pfw_done");
        ja_label(a, "pfw_add");
        ja_e(a, ja_add_r(22, 22, 0));
        ja_b(a, "pfw_prl");
        ja_label(a, "pfw_done");
        ja_e(a, ja_str_o(22, 19, 0x38)); /* last_ret */
        ja_e(a, ja_mov(20, 21));
        ja_e(a, ja_add_i(10, 19, 0x04));
        ja_e(a, ja_stlr_w(20, 10));     /* done_seq = cur_seq */
        ja_e(a, ja_add_i(11, 19, 0x20));
        ja_e(a, ja_ldar_w(12, 11));
        ja_cbz(a, 12, "pfw_lp");
        ja_e(a, ja_stlr_w(31, 11));
        ja_e(a, ja_mov(0, 10));         /* &done_seq */
        ja_e(a, ja_movz(1, 129, 0));    /* FUTEX_WAKE_PRIVATE */
        ja_e(a, ja_movz(2, 1, 0));
        ja_e(a, ja_movz(3, 0, 0));
        ja_e(a, ja_movz(4, 0, 0));
        ja_e(a, ja_movz(5, 0, 0));
        ja_e(a, ja_movz(8, 98, 0));
        ja_e(a, JA_SVC);
        ja_b(a, "pfw_lp");

        /* jc_pf_submit(addr=x0, len=x1) -> 0 */
        ja_label(a, "jc_pf_submit");
        ja_load_i64(a, 2, -1LL);
        ja_e(a, ja_movz(3, 0, 0));
        ja_e(a, ja_movz(4, 0, 0)); /* op=0 (madvise) */
        ja_b(a, "jc_pf_sub_op");

        /* jc_pf_pread_submit(dst=x0, len=x1, fd=x2, off=x3) -> 0 */
        ja_label(a, "jc_pf_pread_submit");
        ja_e(a, ja_movz(4, 1, 0)); /* op=1 (pread64) */

        ja_label(a, "jc_pf_sub_op");
        ja_e(a, ja_sub_i(31, 31, 64));
        ja_e(a, ja_stp_x(19, 20, 31, 0));
        ja_e(a, ja_stp_x(21, 22, 31, 16));
        ja_e(a, ja_stp_x(23, 24, 31, 32));
        ja_e(a, ja_stp_x(25, 30, 31, 48));
        ja_e(a, ja_mov(19, 0)); /* addr/dst */
        ja_e(a, ja_mov(20, 1)); /* len */
        ja_e(a, ja_mov(22, 2)); /* fd */
        ja_e(a, ja_mov(23, 3)); /* off */
        ja_e(a, ja_mov(24, 4)); /* op */
        ja_e(a, ja_ldr_o(21, 28, 56));
        ja_cbnz(a, 21, "pfu_have");
        ja_e(a, ja_movz(0, 0, 0));
        ja_load_u64(a, 1, 65536ULL);
        ja_e(a, ja_movz(2, 3, 0));
        ja_e(a, ja_movz(3, 0x22, 0));
        ja_load_i64(a, 4, -1LL);
        ja_e(a, ja_movz(5, 0, 0));
        ja_e(a, ja_movz(8, 222, 0)); /* SYS_mmap */
        ja_e(a, JA_SVC);
        ja_e(a, ja_cmp_i(0, 0)); ja_bcond(a, JA_LT, "pfu_inl");
        ja_e(a, ja_mov(21, 0));
        ja_e(a, ja_str_o(21, 28, 56));
        ja_label(a, "pfu_have");
        ja_e(a, ja_add_i(10, 21, 0x0C));
        ja_e(a, ja_ldar_w(11, 10));
        ja_e(a, ja_cmp_i(11, 2)); ja_bcond(a, JA_EQ, "pfu_inl");
        ja_bl(a, "jc_pf_sync");
        ja_e(a, ja_str_o(19, 21, 0x10));
        ja_e(a, ja_str_o(20, 21, 0x18));
        ja_e(a, ja_str_w_o(24, 21, 0x24));
        ja_e(a, ja_str_o(22, 21, 0x28));
        ja_e(a, ja_str_o(23, 21, 0x30));
        ja_e(a, ja_add_i(10, 21, 0x00));
        ja_e(a, ja_ldar_w(12, 10));
        ja_e(a, ja_add_i(12, 12, 1));
        ja_e(a, ja_stlr_w(12, 10)); /* req_seq++ */
        ja_e(a, ja_add_i(10, 21, 0x0C));
        ja_e(a, ja_ldar_w(11, 10));
        ja_cbnz(a, 11, "pfu_wake");
        ja_e(a, ja_movz(11, 1, 0));
        ja_e(a, ja_stlr_w(11, 10)); /* spawned = 1 */
        ja_e(a, ja_mov(14, 21));
        ja_e(a, ja_movz(0, 0x0F00, 0));
        ja_e(a, ja_movk(0, 0x0005, 1));
        ja_e(a, ja_movz(1, 0xFFF0, 0));
        ja_e(a, ja_add_r(1, 21, 1));
        ja_e(a, ja_movz(2, 0, 0));
        ja_e(a, ja_movz(3, 0, 0));
        ja_e(a, ja_movz(4, 0, 0));
        ja_e(a, ja_movz(8, 220, 0)); /* SYS_clone */
        ja_e(a, JA_SVC);
        ja_cbz(a, 0, "jc_pf_worker");
        ja_e(a, ja_cmp_i(0, 0)); ja_bcond(a, JA_GE, "pfu_ok");
        /* clone failed (e.g. emulator / restricted seccomp): mark spawned=2 & run inline */
        ja_e(a, ja_add_i(10, 21, 0x0C));
        ja_e(a, ja_movz(11, 2, 0));
        ja_e(a, ja_stlr_w(11, 10));
        ja_e(a, ja_add_i(10, 21, 0x00));
        ja_e(a, ja_ldar_w(12, 10));
        ja_e(a, ja_add_i(10, 21, 0x04));
        ja_e(a, ja_stlr_w(12, 10));
        ja_b(a, "pfu_inl");
        ja_label(a, "pfu_wake");
        ja_e(a, ja_add_i(10, 21, 0x08));
        ja_e(a, ja_ldar_w(11, 10));
        ja_cbz(a, 11, "pfu_ok");
        ja_e(a, ja_mov(0, 21));         /* &req_seq */
        ja_e(a, ja_movz(1, 129, 0));    /* FUTEX_WAKE_PRIVATE */
        ja_e(a, ja_movz(2, 1, 0));
        ja_e(a, ja_movz(3, 0, 0));
        ja_e(a, ja_movz(4, 0, 0));
        ja_e(a, ja_movz(5, 0, 0));
        ja_e(a, ja_movz(8, 98, 0));
        ja_e(a, JA_SVC);
        ja_b(a, "pfu_ok");
        ja_label(a, "pfu_inl");
        ja_e(a, ja_cmp_i(24, 1)); ja_bcond(a, JA_EQ, "pfu_ipr");
        ja_e(a, ja_mov(0, 19));
        ja_e(a, ja_mov(1, 20));
        ja_e(a, ja_movz(2, 3, 0));
        ja_e(a, ja_movz(8, 233, 0));    /* SYS_madvise */
        ja_e(a, JA_SVC);
        ja_cbz(a, 21, "pfu_ok");
        ja_e(a, ja_str_o(31, 21, 0x38));
        ja_b(a, "pfu_ok");
        ja_label(a, "pfu_ipr");
        ja_e(a, ja_movz(25, 0, 0));     /* got = 0 */
        ja_label(a, "pfu_ipl");
        ja_e(a, ja_cmp_r(25, 20)); ja_bcond(a, JA_GE, "pfu_ipd");
        ja_e(a, ja_mov(0, 22));
        ja_e(a, ja_add_r(1, 19, 25));
        ja_e(a, ja_sub_r(2, 20, 25));
        ja_e(a, ja_add_r(3, 23, 25));
        ja_e(a, ja_movz(8, 67, 0));     /* SYS_pread64 */
        ja_e(a, JA_SVC);
        ja_e(a, ja_cmp_i(0, 0)); ja_bcond(a, JA_GT, "pfu_ipa");
        ja_cbz(a, 0, "pfu_ipd");
        ja_load_i64(a, 12, -4LL);
        ja_e(a, ja_cmp_r(0, 12)); ja_bcond(a, JA_EQ, "pfu_ipl");
        ja_load_i64(a, 25, -1LL);
        ja_b(a, "pfu_ipd");
        ja_label(a, "pfu_ipa");
        ja_e(a, ja_add_r(25, 25, 0));
        ja_b(a, "pfu_ipl");
        ja_label(a, "pfu_ipd");
        ja_cbz(a, 21, "pfu_ok");
        ja_e(a, ja_str_o(25, 21, 0x38));
        ja_label(a, "pfu_ok");
        ja_e(a, ja_movz(0, 0, 0));
        ja_e(a, ja_ldp_x(25, 30, 31, 48));
        ja_e(a, ja_ldp_x(23, 24, 31, 32));
        ja_e(a, ja_ldp_x(21, 22, 31, 16));
        ja_e(a, ja_ldp_x(19, 20, 31, 0));
        ja_e(a, ja_add_i(31, 31, 64));
        ja_e(a, JA_RET);
    }

    if (ctx.need_fuse) {
        JyAsm *a = &asm_obj;
        /* Phase 5 (P5.1): fused native RMSNorm + Q8_0 (G=32)
         * jc_rmsnorm_q8(out_f32=x0, out_q8=x1, out_sc=x2, x=x3, w_ptr=x4, typ_flags=x5, d=x6, eps_bits=x7) */
        ja_label(a, "jc_rmsnorm_q8");
        ja_e(a, ja_sub_i(31, 31, 80));
        ja_e(a, ja_stp_x(19, 20, 31, 0));
        ja_e(a, ja_stp_x(21, 22, 31, 16));
        ja_e(a, ja_stp_x(23, 24, 31, 32));
        ja_e(a, ja_stp_x(25, 26, 31, 48));
        ja_e(a, ja_stp_x(27, 30, 31, 64));
        ja_e(a, ja_mov(19, 0));            /* out_f32 */
        ja_e(a, ja_mov(20, 1));            /* out_q8 */
        ja_e(a, ja_mov(21, 2));            /* out_sc */
        ja_e(a, ja_mov(22, 3));            /* x */
        ja_e(a, ja_mov(23, 4));            /* w_ptr */
        ja_e(a, ja_and_15(24, 5));         /* typ (0=F32, 1=F16) */
        ja_e(a, ja_lsr_i(25, 5, 4));
        ja_e(a, ja_and_1(25, 25));         /* do_q8 */
        ja_e(a, ja_mov(26, 6));            /* d */
        ja_e(a, ja_mov(27, 7));            /* eps_bits */
        /* Pass 1: double-precision sum of squares */
        ja_e(a, ja_fmov_dx(0, 31));        /* d0 = 0.0 */
        ja_e(a, ja_movz(9, 0, 0));
        ja_label(a, "rnq_ssl");
        ja_e(a, ja_cmp_r(9, 26)); ja_bcond(a, JA_GE, "rnq_ssd");
        ja_e(a, ja_lsl_i(10, 9, 2));
        ja_e(a, ja_ldr_s_r(1, 22, 10));
        ja_e(a, ja_fcvt_ds(1, 1));
        ja_e(a, ja_fmul_d(1, 1, 1));
        ja_e(a, ja_fadd_d(0, 0, 1));
        ja_e(a, ja_add_i(9, 9, 1));
        ja_b(a, "rnq_ssl");
        ja_label(a, "rnq_ssd");
        ja_e(a, ja_scvtf_dx(1, 26));
        ja_e(a, ja_fdiv_d(0, 0, 1));
        ja_e(a, ja_fmov_dx(2, 27));        /* eps */
        ja_e(a, ja_fadd_d(0, 0, 2));
        ja_e(a, ja_fcvt_sd(0, 0));
        ja_e(a, ja_fsqrt_s(0, 0));         /* ssqrt (arm64_emu compatible) */
        ja_e(a, ja_fcvt_ds(0, 0));
        ja_load_u64(a, 10, 0x3FF0000000000000ULL);
        ja_e(a, ja_fmov_dx(1, 10));
        ja_e(a, ja_fdiv_d(0, 1, 0));
        ja_e(a, ja_fcvt_sd(7, 0));         /* s7 = inv */
        ja_cbz(a, 25, "rnq_noq");
        /* Pass 2 (fused RMSNorm + Q8_0 G=32) */
        ja_mov_f32(a, 4, 127.0f, 10);
        ja_mov_f32(a, 5, 0.5f, 10);
        ja_e(a, ja_movz(9, 0, 0));         /* b = 0..d-1 step 32 */
        ja_label(a, "rnq_bl");
        ja_e(a, ja_cmp_r(9, 26)); ja_bcond(a, JA_GE, "rnq_dn");
        ja_e(a, ja_add_i(11, 9, 32));
        ja_e(a, ja_cmp_r(11, 26)); ja_bcond(a, JA_LE, "rnq_lm");
        ja_e(a, ja_mov(11, 26));           /* x11 = lim */
        ja_label(a, "rnq_lm");
        ja_e(a, ja_fmov_sw(6, 31));        /* s6 = amax = 0.0f */
        ja_e(a, ja_mov(12, 9));
        ja_label(a, "rnq_il1");
        ja_e(a, ja_cmp_r(12, 11)); ja_bcond(a, JA_GE, "rnq_id1");
        ja_e(a, ja_lsl_i(10, 12, 2));
        ja_e(a, ja_ldr_s_r(1, 22, 10));    /* x[i] */
        ja_cbz(a, 24, "rnq_w32");
        ja_e(a, ja_lsl_i(13, 12, 1));
        ja_e(a, ja_add_r(13, 23, 13));
        ja_e(a, ja_ldr_h_o(2, 13, 0));
        ja_e(a, ja_fcvts_h(2, 2));
        ja_b(a, "rnq_wgo");
        ja_label(a, "rnq_w32");
        ja_e(a, ja_ldr_s_r(2, 23, 10));
        ja_label(a, "rnq_wgo");
        ja_e(a, ja_fmul_s(1, 1, 7));
        ja_e(a, ja_fmul_s(1, 1, 2));
        ja_e(a, ja_str_s_r2(1, 19, 10));
        ja_e(a, ja_fabs_s(2, 1));
        ja_e(a, ja_fmax_s(6, 6, 2));
        ja_e(a, ja_add_i(12, 12, 1));
        ja_b(a, "rnq_il1");
        ja_label(a, "rnq_id1");
        ja_e(a, ja_lsr_i(14, 9, 5));       /* bi = b >> 5 */
        ja_e(a, ja_lsl_i(14, 14, 2));
        ja_e(a, 0x1E202008U | (6U << 5)); /* fcmp s6, #0.0 */
        ja_bcond(a, JA_NE, "rnq_nz");
        ja_e(a, ja_fmov_sw(3, 31));
        ja_e(a, ja_str_s_r2(3, 21, 14));   /* sc[bi] = 0.0f */
        ja_e(a, ja_mov(12, 9));
        ja_label(a, "rnq_zl");
        ja_e(a, ja_cmp_r(12, 11)); ja_bcond(a, JA_GE, "rnq_bnx");
        ja_e(a, ja_strb_r(31, 20, 12));
        ja_e(a, ja_add_i(12, 12, 1));
        ja_b(a, "rnq_zl");
        ja_label(a, "rnq_nz");
        ja_e(a, ja_fdiv_s(3, 6, 4));       /* sc = amax / 127.0f */
        ja_e(a, ja_str_s_r2(3, 21, 14));
        ja_mov_f32(a, 2, 1.0f, 10);
        ja_e(a, ja_fdiv_s(3, 2, 3));       /* iv = 1.0f / sc */
        ja_e(a, ja_mov(12, 9));
        ja_label(a, "rnq_ql");
        ja_e(a, ja_cmp_r(12, 11)); ja_bcond(a, JA_GE, "rnq_bnx");
        ja_e(a, ja_lsl_i(10, 12, 2));
        ja_e(a, ja_ldr_s_r(1, 19, 10));
        ja_e(a, ja_fmul_s(1, 1, 3));       /* fv */
        ja_e(a, 0x1E202008U | (1U << 5)); /* fcmp s1, #0.0 */
        ja_bcond(a, JA_LT, "rnq_qn");
        ja_e(a, ja_fadd_s(1, 1, 5));
        ja_b(a, "rnq_qc");
        ja_label(a, "rnq_qn");
        ja_e(a, ja_fsub_s(1, 1, 5));
        ja_label(a, "rnq_qc");
        ja_e(a, ja_fcvtzs_ws(13, 1));
        ja_e(a, ja_sxtw(13, 13));
        ja_e(a, ja_cmp_i(13, 127)); ja_bcond(a, JA_LE, "rnq_c2");
        ja_e(a, ja_movz(13, 127, 0));
        ja_label(a, "rnq_c2");
        ja_load_i64(a, 15, -127LL);
        ja_e(a, ja_cmp_r(13, 15)); ja_bcond(a, JA_GE, "rnq_st");
        ja_e(a, ja_mov(13, 15));
        ja_label(a, "rnq_st");
        ja_e(a, ja_strb_r(13, 20, 12));
        ja_e(a, ja_add_i(12, 12, 1));
        ja_b(a, "rnq_ql");
        ja_label(a, "rnq_bnx");
        ja_e(a, ja_add_i(9, 9, 32));
        ja_b(a, "rnq_bl");
        /* Pass 2 (do_q8 == 0) */
        ja_label(a, "rnq_noq");
        ja_e(a, ja_movz(9, 0, 0));
        ja_label(a, "rnq_nl");
        ja_e(a, ja_cmp_r(9, 26)); ja_bcond(a, JA_GE, "rnq_dn");
        ja_e(a, ja_lsl_i(10, 9, 2));
        ja_e(a, ja_ldr_s_r(1, 22, 10));
        ja_cbz(a, 24, "rnq_n32");
        ja_e(a, ja_lsl_i(13, 9, 1));
        ja_e(a, ja_add_r(13, 23, 13));
        ja_e(a, ja_ldr_h_o(2, 13, 0));
        ja_e(a, ja_fcvts_h(2, 2));
        ja_b(a, "rnq_ngo");
        ja_label(a, "rnq_n32");
        ja_e(a, ja_ldr_s_r(2, 23, 10));
        ja_label(a, "rnq_ngo");
        ja_e(a, ja_fmul_s(1, 1, 7));
        ja_e(a, ja_fmul_s(1, 1, 2));
        ja_e(a, ja_str_s_r2(1, 19, 10));
        ja_e(a, ja_add_i(9, 9, 1));
        ja_b(a, "rnq_nl");
        ja_label(a, "rnq_dn");
        ja_e(a, ja_ldp_x(27, 30, 31, 64));
        ja_e(a, ja_ldp_x(25, 26, 31, 48));
        ja_e(a, ja_ldp_x(23, 24, 31, 32));
        ja_e(a, ja_ldp_x(21, 22, 31, 16));
        ja_e(a, ja_ldp_x(19, 20, 31, 0));
        ja_e(a, ja_add_i(31, 31, 80));
        ja_e(a, JA_RET);

        /* Phase 5 (P5.1): fused native SwiGLU (optional SiLU) + Q8_0 (G=32)
         * jc_swiglu_q8(gate=x0, up=x1, out_q8=x2, out_sc=x3, n=x4, flags=x5) */
        ja_label(a, "jc_swiglu_q8");
        ja_e(a, ja_sub_i(31, 31, 80));
        ja_e(a, ja_stp_x(19, 20, 31, 0));
        ja_e(a, ja_stp_x(21, 22, 31, 16));
        ja_e(a, ja_stp_x(23, 24, 31, 32));
        ja_e(a, ja_stp_x(25, 26, 31, 48));
        ja_e(a, ja_stp_x(27, 30, 31, 64));
        ja_e(a, ja_mov(19, 0));            /* gate */
        ja_e(a, ja_mov(20, 1));            /* up */
        ja_e(a, ja_mov(21, 2));            /* out_q8 */
        ja_e(a, ja_mov(22, 3));            /* out_sc */
        ja_e(a, ja_mov(23, 4));            /* n */
        ja_e(a, ja_and_1(24, 5));          /* do_q8 */
        ja_e(a, ja_lsr_i(25, 5, 1));
        ja_e(a, ja_and_1(25, 25));         /* do_silu */
        ja_cbz(a, 24, "swq_noq");
        ja_mov_f32(a, 4, 127.0f, 10);
        ja_mov_f32(a, 5, 0.5f, 10);
        ja_e(a, ja_movz(26, 0, 0));        /* b */
        ja_label(a, "swq_bl");
        ja_e(a, ja_cmp_r(26, 23)); ja_bcond(a, JA_GE, "swq_dn");
        ja_e(a, ja_add_i(27, 26, 32));
        ja_e(a, ja_cmp_r(27, 23)); ja_bcond(a, JA_LE, "swq_lm");
        ja_e(a, ja_mov(27, 23));           /* lim */
        ja_label(a, "swq_lm");
        ja_e(a, ja_fmov_sw(6, 31));        /* s6 = amax = 0.0f (preserved across jc_exp_s) */
        ja_e(a, ja_mov(12, 26));
        ja_label(a, "swq_il1");
        ja_e(a, ja_cmp_r(12, 27)); ja_bcond(a, JA_GE, "swq_id1");
        ja_e(a, ja_lsl_i(10, 12, 2));
        ja_e(a, ja_ldr_s_r(7, 19, 10));    /* s7 = gate[i] */
        ja_cbz(a, 25, "swq_ms1");
        ja_e(a, ja_fneg_s(0, 7));
        ja_bl(a, "jc_exp_s");              /* clobbers s0..s5, w16 only */
        ja_mov_f32(a, 1, 1.0f, 16);
        ja_e(a, ja_fadd_s(1, 1, 0));
        ja_e(a, ja_fdiv_s(7, 7, 1));       /* s7 = silu(gate[i]) */
        ja_label(a, "swq_ms1");
        ja_e(a, ja_ldr_s_r(1, 20, 10));    /* up[i] */
        ja_e(a, ja_fmul_s(7, 7, 1));
        ja_e(a, ja_str_s_r2(7, 19, 10));
        ja_e(a, ja_fabs_s(1, 7));
        ja_e(a, ja_fmax_s(6, 6, 1));
        ja_e(a, ja_add_i(12, 12, 1));
        ja_b(a, "swq_il1");
        ja_label(a, "swq_id1");
        ja_mov_f32(a, 4, 127.0f, 10);      /* reload s4/s5 in case jc_exp_s ran */
        ja_mov_f32(a, 5, 0.5f, 10);
        ja_e(a, ja_lsr_i(14, 26, 5));      /* bi = b >> 5 */
        ja_e(a, ja_lsl_i(14, 14, 2));
        ja_e(a, 0x1E202008U | (6U << 5)); /* fcmp s6, #0.0 */
        ja_bcond(a, JA_NE, "swq_nz");
        ja_e(a, ja_fmov_sw(3, 31));
        ja_e(a, ja_str_s_r2(3, 22, 14));   /* sc[bi] = 0.0f */
        ja_e(a, ja_mov(12, 26));
        ja_label(a, "swq_zl");
        ja_e(a, ja_cmp_r(12, 27)); ja_bcond(a, JA_GE, "swq_bnx");
        ja_e(a, ja_strb_r(31, 21, 12));
        ja_e(a, ja_add_i(12, 12, 1));
        ja_b(a, "swq_zl");
        ja_label(a, "swq_nz");
        ja_e(a, ja_fdiv_s(3, 6, 4));       /* sc = amax / 127.0f */
        ja_e(a, ja_str_s_r2(3, 22, 14));
        ja_mov_f32(a, 2, 1.0f, 10);
        ja_e(a, ja_fdiv_s(3, 2, 3));       /* iv = 1.0f / sc */
        ja_e(a, ja_mov(12, 26));
        ja_label(a, "swq_ql");
        ja_e(a, ja_cmp_r(12, 27)); ja_bcond(a, JA_GE, "swq_bnx");
        ja_e(a, ja_lsl_i(10, 12, 2));
        ja_e(a, ja_ldr_s_r(1, 19, 10));
        ja_e(a, ja_fmul_s(1, 1, 3));       /* fv */
        ja_e(a, 0x1E202008U | (1U << 5)); /* fcmp s1, #0.0 */
        ja_bcond(a, JA_LT, "swq_qn");
        ja_e(a, ja_fadd_s(1, 1, 5));
        ja_b(a, "swq_qc");
        ja_label(a, "swq_qn");
        ja_e(a, ja_fsub_s(1, 1, 5));
        ja_label(a, "swq_qc");
        ja_e(a, ja_fcvtzs_ws(13, 1));
        ja_e(a, ja_sxtw(13, 13));
        ja_e(a, ja_cmp_i(13, 127)); ja_bcond(a, JA_LE, "swq_c2");
        ja_e(a, ja_movz(13, 127, 0));
        ja_label(a, "swq_c2");
        ja_load_i64(a, 15, -127LL);
        ja_e(a, ja_cmp_r(13, 15)); ja_bcond(a, JA_GE, "swq_st");
        ja_e(a, ja_mov(13, 15));
        ja_label(a, "swq_st");
        ja_e(a, ja_strb_r(13, 21, 12));
        ja_e(a, ja_add_i(12, 12, 1));
        ja_b(a, "swq_ql");
        ja_label(a, "swq_bnx");
        ja_e(a, ja_add_i(26, 26, 32));
        ja_b(a, "swq_bl");
        /* do_q8 == 0 */
        ja_label(a, "swq_noq");
        ja_cbnz(a, 25, "swq_ns");
        /* Fast NEON 4-lane FMUL.4S loop + scalar tail */
        ja_e(a, ja_movz(12, 0, 0));
        ja_label(a, "swq_v4");
        ja_e(a, ja_add_i(11, 12, 4));
        ja_e(a, ja_cmp_r(11, 23)); ja_bcond(a, JA_GT, "swq_tl");
        ja_e(a, ja_lsl_i(10, 12, 2));
        ja_e(a, ja_add_r(13, 19, 10));
        ja_e(a, ja_add_r(14, 20, 10));
        ja_e(a, ja_ldr_q(0, 13, 0));
        ja_e(a, ja_ldr_q(1, 14, 0));
        ja_e(a, ja_fmul_4s(0, 0, 1));
        ja_e(a, ja_str_q(0, 13, 0));
        ja_e(a, ja_add_i(12, 12, 4));
        ja_b(a, "swq_v4");
        ja_label(a, "swq_tl");
        ja_e(a, ja_cmp_r(12, 23)); ja_bcond(a, JA_GE, "swq_dn");
        ja_e(a, ja_lsl_i(10, 12, 2));
        ja_e(a, ja_ldr_s_r(0, 19, 10));
        ja_e(a, ja_ldr_s_r(1, 20, 10));
        ja_e(a, ja_fmul_s(0, 0, 1));
        ja_e(a, ja_str_s_r2(0, 19, 10));
        ja_e(a, ja_add_i(12, 12, 1));
        ja_b(a, "swq_tl");
        /* do_q8 == 0, do_silu == 1 */
        ja_label(a, "swq_ns");
        ja_e(a, ja_movz(12, 0, 0));
        ja_label(a, "swq_nsl");
        ja_e(a, ja_cmp_r(12, 23)); ja_bcond(a, JA_GE, "swq_dn");
        ja_e(a, ja_lsl_i(10, 12, 2));
        ja_e(a, ja_ldr_s_r(7, 19, 10));
        ja_e(a, ja_fneg_s(0, 7));
        ja_bl(a, "jc_exp_s");
        ja_mov_f32(a, 1, 1.0f, 16);
        ja_e(a, ja_fadd_s(1, 1, 0));
        ja_e(a, ja_fdiv_s(7, 7, 1));
        ja_e(a, ja_ldr_s_r(1, 20, 10));
        ja_e(a, ja_fmul_s(7, 7, 1));
        ja_e(a, ja_str_s_r2(7, 19, 10));
        ja_e(a, ja_add_i(12, 12, 1));
        ja_b(a, "swq_nsl");
        ja_label(a, "swq_dn");
        ja_e(a, ja_ldp_x(27, 30, 31, 64));
        ja_e(a, ja_ldp_x(25, 26, 31, 48));
        ja_e(a, ja_ldp_x(23, 24, 31, 32));
        ja_e(a, ja_ldp_x(21, 22, 31, 16));
        ja_e(a, ja_ldp_x(19, 20, 31, 0));
        ja_e(a, ja_add_i(31, 31, 80));
        ja_e(a, JA_RET);
    }

    if (ctx.need_arena) {
        JyAsm *a = &asm_obj;
        ja_label(a, "jc_arena_alloc");
        ja_e(a, ja_cmp_i(0, 0));
        ja_bcond(a, JA_LT, "jc_oob");
        ja_load_u64(a, 10, (1ULL << 60));
        ja_e(a, ja_cmp_r(0, 10));
        ja_bcond(a, JA_GT, "jc_oob");
        ja_e(a, ja_sub_i(31, 31, 32));
        ja_e(a, ja_stp_x(24, 25, 31, 0));
        ja_e(a, ja_stp_x(26, 27, 31, 16));
        /* x24 = align16(x0) */
        ja_e(a, ja_add_i(24, 0, 15));
        ja_e(a, ja_lsr_i(24, 24, 4));
        ja_e(a, ja_lsl_i(24, 24, 4));
        ja_e(a, ja_ldr_o(25, 28, 16)); /* ptr */
        ja_e(a, ja_ldr_o(26, 28, 24)); /* cap */
        ja_e(a, ja_ldr_o(27, 28, 32)); /* cur */
        ja_e(a, ja_add_r(9, 27, 24));  /* need */
        ja_e(a, ja_cmp_r(9, 26));
        ja_bcond(a, JA_LE, "ar_have");
        /* Compute ncap = max(1 MiB, cap), double until >= need */
        ja_e(a, ja_mov(11, 26));
        ja_cbnz(a, 11, "ar_grow_lp");
        ja_load_u64(a, 11, 1048576ULL);
        ja_label(a, "ar_grow_lp");
        ja_e(a, ja_cmp_i(11, 0));
        ja_bcond(a, JA_LE, "jc_oob");
        ja_e(a, ja_cmp_r(11, 9));
        ja_bcond(a, JA_GE, "ar_grow_ok");
        ja_e(a, ja_lsl_i(11, 11, 1));
        ja_b(a, "ar_grow_lp");
        ja_label(a, "ar_grow_ok");
        /* SYS_mmap(0, ncap, PROT_RW, MAP_PRIV|MAP_ANON, -1, 0) */
        ja_e(a, ja_movz(0, 0, 0));
        ja_e(a, ja_mov(1, 11));
        ja_e(a, ja_movz(2, 3, 0));
        ja_e(a, ja_movz(3, 0x22, 0));
        ja_load_i64(a, 4, -1LL);
        ja_e(a, ja_movz(5, 0, 0));
        ja_e(a, ja_movz(8, 222, 0));
        ja_e(a, JA_SVC);
        ja_e(a, ja_cmp_i(0, 0));
        ja_bcond(a, JA_LT, "jc_oob");
        ja_e(a, ja_mov(12, 0)); /* new_ptr */
        /* Copy old cur bytes (8-byte aligned) and munmap old slab */
        ja_cbz(a, 25, "ar_store_slab");
        ja_e(a, ja_movz(13, 0, 0));
        ja_label(a, "ar_cp_lp");
        ja_e(a, ja_cmp_r(13, 27));
        ja_bcond(a, JA_GE, "ar_cp_dn");
        ja_e(a, ja_ldr_x_r(14, 25, 13));
        ja_e(a, ja_str_x_r(14, 12, 13));
        ja_e(a, ja_add_i(13, 13, 8));
        ja_b(a, "ar_cp_lp");
        ja_label(a, "ar_cp_dn");
        ja_e(a, ja_mov(0, 25));
        ja_e(a, ja_mov(1, 26));
        ja_e(a, ja_movz(8, 215, 0)); /* SYS_munmap */
        ja_e(a, JA_SVC);
        ja_label(a, "ar_store_slab");
        ja_e(a, ja_str_o(12, 28, 16));
        ja_e(a, ja_str_o(11, 28, 24));
        ja_e(a, ja_add_r(9, 27, 24));
        ja_label(a, "ar_have");
        ja_e(a, ja_mov(0, 27));
        ja_e(a, ja_str_o(9, 28, 32));
        ja_e(a, ja_ldp_x(24, 25, 31, 0));
        ja_e(a, ja_ldp_x(26, 27, 31, 16));
        ja_e(a, ja_add_i(31, 31, 32));
        ja_e(a, JA_RET);
    }

    if (ctx.need_vec) {
        jc_emit_vector_helpers(&asm_obj);
    }

    /* Patch final mmap arena size (rounded up to 4 KB page boundary) */
    uint64_t total_arena = (ctx.arena_cursor + 0xFFFULL) & ~0xFFFULL;
    if (total_arena < 0x10000ULL) total_arena = 0x10000ULL;
    asm_obj.w[mmap_patch_idx + 0] = ja_movz(1, (uint16_t)(total_arena & 0xFFFFULL), 0);
    asm_obj.w[mmap_patch_idx + 1] = ja_movk(1, (uint16_t)((total_arena >> 16) & 0xFFFFULL), 1);
    asm_obj.w[mmap_patch_idx + 2] = ja_movk(1, (uint16_t)((total_arena >> 32) & 0xFFFFULL), 2);
    asm_obj.w[mmap_patch_idx + 3] = ja_movk(1, (uint16_t)((total_arena >> 48) & 0xFFFFULL), 3);

    int rc = 0;
    if (ctx.failed) {
        snprintf(err_buf, err_sz, "%s", ctx.err);
        rc = -1;
    } else if (ja_write_elf(&asm_obj, out_path, NULL) != 0) {
        snprintf(err_buf, err_sz, "%s", asm_obj.err);
        rc = -1;
    }
    jc_free_ctx(&ctx);
    ja_free(&asm_obj);
    return rc;
}

#endif /* JYTRONC_H */
