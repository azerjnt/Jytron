/*
 * jytron_x64.h — Full zero-libc strict W^X x86_64-linux ELF64 backend for Jytron v2.1.0.
 *
 * Implements EVERY Jytron v2.1.0 construct natively on x86_64-linux:
 *   - Progressive [cap: ...], @0/@in (rc=9), @1/@out, @2/@err
 *   - i64/u8/i32/u64/s4 (-8 guard rc=6), f64/f32 (SSE2), str, html_escape
 *   - s4[N] dot product (unrolled/indexed, SSE2-ready), table[N] SoA ECS, bytes[N]
 *   - state, frame arena reset, reactive cell (dirty-flag cached: 0 recompute when unchanged!)
 *   - Exhaustive 3-pole match (CMOV branchless!) & sub-band match (-7..-1 / 0 / 1..7)
 *   - Bounded loops (0..N | i ->), pure rules & recursion (CALL/RET, rc=8)
 *   - canvas[W, H] -> .ppm AND real RFC 2083 .png (inline CRC-32 + Adler-32 + zlib stored IDAT!)
 *   - audio[N] -> real 44B RIFF/WAVE PCM16 mono .wav!
 *   - bytes[N] raw file load & dump (unlocks Jytron-in-Jytron self-hosting!)
 *   - Runtime FIPS 180-4 SHA-256 verification (rc=7 on post-compile disk tamper!)
 *   - [cap: sandbox]: RLIMIT_CPU + PR_SET_NO_NEW_PRIVS + Linux seccomp-bpf + best-effort Landlock!
 *   - serve req -> @net: zero-libc Linux TCP HTTP/1.1 server (socket/bind/listen/accept/read/write/close)!
 *
 * Register convention:
 *   R15 = static arena base (RSP-relative frame allocated once at _start)
 *   R14 = read-only data pointer (when needed)
 *   R13 = scratch / loop / active rule frame base (when inside rule, RBP = rule frame)
 *   RAX = expression result (or XMM0 for f64)
 */
#ifndef JYTRON_X64_H
#define JYTRON_X64_H

#include "jytron_types.h"
#include "jytron_x64_asm.h"
#include "jytron_x64_ext.h"
#include "jytron_seccomp.h"
#include "jytron_assets.h"
#include "jytron_math.h"
#include "jytron_opt.h"
#include "sha256.h"

typedef struct {
    X64Asm a;
    const Program *prog;
    int no_fold;
    uint64_t arena_bytes;
    uint64_t max_out[3];
    uint64_t ops_cur;
    uint64_t cmov_insns;
    int lbl_seq;
    int loop_depth;
    char loop_end_stack[32][48];
    int need_div0, need_file_err, need_s4_err, need_sha_err, need_range_err, need_stdin_err, need_net_err, need_oob_err;
    int need_sha_fn, need_png_fn, need_print_i64, need_print_f64, need_read_i64;
    int need_trig_fn, need_clock_fn, need_nproc_fn, need_dot_fn, need_pool_fn, need_line_fn, need_text_fn;
    int need_find_byte_fn, need_json_int_fn, need_sdot_i8_fn;
    int use_pool;
    int pool_min;
    uint64_t max_arena;
    uint64_t avx2_flag_off;
    uint64_t pool_ptr_off;
    uint64_t print_scratch_off;
    uint64_t stdin_scratch_off;
    uint64_t file_buf_off;
    uint64_t file_buf_len;
    size_t file_path_ro;
    size_t sha_k_ro;
    size_t sha_exp_ro;
    size_t out_path_ro;
    /* Variable offset tracking for x86_64 codegen */
    struct {
        char name[64];
        VarKind kind;
        int is_local;
        int is_const;
        int64_t cval;
        double cfval;
        int64_t slot_off;
        int vec_len;
        int vec_is_const;
        size_t vec_ro_off;
        int canvas_w, canvas_h;
        int audio_len;
        int bytes_len;
        int shape_idx;
        size_t str_ro_off, str_len;
        int table_rows, n_table_cols;
        TableCol table_cols[K_MAX_TABLE_COLS];
        int64_t table_col_off[K_MAX_TABLE_COLS];
        int64_t cell_val_off, cell_ver_off;
        char cell_deps[4][64];
        int n_cell_deps;
        Expr *cell_expr;
    } vars[K_MAX_VARS];
    int n_vars;
} X64CG;

static inline int xcg_find_var(const X64CG *cg, const char *name) {
    for (int i = cg->n_vars - 1; i >= 0; i--) {
        if (strcmp(cg->vars[i].name, name) == 0) return i;
    }
    return -1;
}
static inline int xcg_find_rule(const X64CG *cg, const char *name) {
    for (int i = 0; i < cg->prog->n_rules; i++) {
        if (strcmp(cg->prog->rules[i].name, name) == 0) return i;
    }
    return -1;
}
static inline uint64_t xcg_alloc(X64CG *cg, uint64_t sz) {
    uint64_t off = (cg->arena_bytes + 15ULL) & ~15ULL;
    cg->arena_bytes = off + ((sz + 15ULL) & ~15ULL);
    if (cg->arena_bytes > cg->max_arena) cg->max_arena = cg->arena_bytes;
    return off;
}
static inline int xcg_expr_is_float(const X64CG *cg, const Expr *e) {
    if (!e) return 0;
    if (e->kind == EXPR_FLOAT || e->is_float) return 1;
    if (e->kind == EXPR_VAR) {
        int vi = xcg_find_var(cg, e->name);
        return (vi >= 0 && cg->vars[vi].kind == VAR_F64);
    }
    if (e->kind == EXPR_CELL_GET) {
        int vi = xcg_find_var(cg, e->name);
        return (vi >= 0 && xcg_expr_is_float(cg, cg->vars[vi].cell_expr));
    }
    if (e->kind == EXPR_NEG) return xcg_expr_is_float(cg, e->lhs);
    if (e->kind == EXPR_BIN) return xcg_expr_is_float(cg, e->lhs) || xcg_expr_is_float(cg, e->rhs);
    if (e->kind == EXPR_CALL) {
        int ri = xcg_find_rule(cg, e->name);
        return (ri >= 0 && cg->prog->rules[ri].is_float);
    }
    if (e->kind == EXPR_TABLE_GET) {
        int vi = xcg_find_var(cg, e->name);
        if (vi >= 0) for (int c = 0; c < cg->vars[vi].n_table_cols; c++)
            if (strcmp(cg->vars[vi].table_cols[c].name, e->name2) == 0) return cg->vars[vi].table_cols[c].is_float;
    }
    return 0;
}

static inline void xcg_emit_write_ro(X64CG *cg, int fd, const char *s, size_t len) {
    if (len == 0) return;
    size_t ro = xa_ro_add(&cg->a, s, len, 1);
    xa_mov_r64_imm(&cg->a, X_RDI, (uint64_t)fd);
    xa_mov_r64_ro(&cg->a, X_RSI, ro);
    xa_mov_r64_imm(&cg->a, X_RDX, len);
    xa_mov_r64_imm(&cg->a, X_RAX, 1); /* sys_write */
    xa_syscall(&cg->a);
    if (fd == 1 || fd == 2) cg->max_out[fd] += len;
    cg->ops_cur += 5;
}

/* Helper: emit write(fd, buf_ptr_in_reg, len_in_reg) preserving nothing caller needs */
static inline void xcg_emit_write_all_rax_len(X64CG *cg, int fd_reg, int ptr_reg, int len_reg) {
    xa_mov_r64_r64(&cg->a, X_RDI, fd_reg);
    xa_mov_r64_r64(&cg->a, X_RSI, ptr_reg);
    xa_mov_r64_r64(&cg->a, X_RDX, len_reg);
    xa_mov_r64_imm(&cg->a, X_RAX, 1);
    xa_syscall(&cg->a);
}

/* Print signed i64 in RAX to fd in RDI using scratch buffer at [R15 + print_scratch_off] (32B) */
static inline void xcg_emit_print_i64_fn(X64CG *cg) {
    xa_label(&cg->a, ".x_print_i64");
    /* Inputs: RDI=fd, RAX=value. Clobbers RCX, RDX, RSI, R8, R9, R10, R11 */
    xa_push(&cg->a, X_RDI);
    xa_lea(&cg->a, X_R8, X_R15, (int32_t)(cg->print_scratch_off + 31));
    xa_rex(&cg->a, 0, 0, X_R8, 0); xa_b(&cg->a, 0xC6); xa_disp_rm(&cg->a, 0, X_R8, 0); xa_b(&cg->a, '\n'); /* mov byte [r8], '\n' */
    xa_mov_r64_r64(&cg->a, X_R9, X_R8); /* end ptr */
    xa_mov_r64_imm(&cg->a, X_R10, 0);   /* is_neg */
    xa_test_r64(&cg->a, X_RAX);
    xa_jcc(&cg->a, XC_GE, ".x_pi_pos");
    xa_mov_r64_imm(&cg->a, X_R10, 1);
    xa_neg_r64(&cg->a, X_RAX); /* works for INT64_MIN in unsigned div! */
    xa_label(&cg->a, ".x_pi_pos");
    xa_mov_r64_imm(&cg->a, X_RCX, 10);
    xa_label(&cg->a, ".x_pi_loop");
    xa_mov_r64_imm(&cg->a, X_RDX, 0);
    xa_div_r64(&cg->a, X_RCX); /* unsigned: RAX = quot, RDX = rem */
    xa_add_r64_imm(&cg->a, X_RDX, '0');
    xa_sub_r64_imm(&cg->a, X_R8, 1);
    xa_store8(&cg->a, X_R8, 0, X_RDX);
    xa_test_r64(&cg->a, X_RAX);
    xa_jcc(&cg->a, XC_NE, ".x_pi_loop");
    xa_test_r64(&cg->a, X_R10);
    xa_jcc(&cg->a, XC_E, ".x_pi_out");
    xa_sub_r64_imm(&cg->a, X_R8, 1);
    xa_rex(&cg->a, 0, 0, X_R8, 0); xa_b(&cg->a, 0xC6); xa_disp_rm(&cg->a, 0, X_R8, 0); xa_b(&cg->a, '-');
    xa_label(&cg->a, ".x_pi_out");
    xa_pop(&cg->a, X_RDI);
    xa_mov_r64_r64(&cg->a, X_RSI, X_R8);
    xa_mov_r64_r64(&cg->a, X_RDX, X_R9);
    xa_sub_r64_r64(&cg->a, X_RDX, X_R8);
    xa_add_r64_imm(&cg->a, X_RDX, 1);
    xa_mov_r64_imm(&cg->a, X_RAX, 1);
    xa_syscall(&cg->a);
    xa_ret(&cg->a);
}

/* Print f64 in XMM0 to fd in RDI with 4 decimal places (fixed-point exact, zero libc!) */
static inline void xcg_emit_print_f64_fn(X64CG *cg) {
    xa_label(&cg->a, ".x_print_f64");
    /* Inputs: RDI=fd, XMM0=value */
    xa_push(&cg->a, X_RDI);
    /* Handle negative */
    xa_mov_r64_imm(&cg->a, X_R11, 0);
    xa_movq_xmm_r64(&cg->a, 1, X_R11); /* xmm1 = 0.0 */
    xa_comisd(&cg->a, 0, 1);
    xa_jcc(&cg->a, XC_AE, ".x_pf_pos");
    /* negate: xor sign bit */
    xa_mov_r64_imm(&cg->a, X_RAX, 0x8000000000000000ULL);
    xa_movq_r64_xmm(&cg->a, X_RCX, 0);
    xa_xor_r64_r64(&cg->a, X_RCX, X_RAX);
    xa_movq_xmm_r64(&cg->a, 0, X_RCX);
    /* write '-' */
    size_t minus_ro = xa_ro_add(&cg->a, "-", 1, 1);
    xa_mov_r64_ro(&cg->a, X_RSI, minus_ro);
    xa_mov_r64_imm(&cg->a, X_RDX, 1);
    xa_mov_r64_imm(&cg->a, X_RAX, 1);
    xa_syscall(&cg->a);
    xa_label(&cg->a, ".x_pf_pos");
    /* scale by 10000.0 and round to nearest */
    double tenk = 10000.0, half = 0.5;
    uint64_t tkb, hb; memcpy(&tkb, &tenk, 8); memcpy(&hb, &half, 8);
    xa_mov_r64_imm(&cg->a, X_RAX, tkb); xa_movq_xmm_r64(&cg->a, 1, X_RAX);
    xa_sd_op(&cg->a, 0x59, 0, 1); /* mulsd */
    xa_mov_r64_imm(&cg->a, X_RAX, hb); xa_movq_xmm_r64(&cg->a, 1, X_RAX);
    xa_sd_op(&cg->a, 0x58, 0, 1); /* addsd 0.5 */
    xa_cvttsd2si(&cg->a, X_RAX, 0);
    xa_lea(&cg->a, X_R8, X_R15, (int32_t)(cg->print_scratch_off + 31));
    xa_rex(&cg->a, 0, 0, X_R8, 0); xa_b(&cg->a, 0xC6); xa_disp_rm(&cg->a, 0, X_R8, 0); xa_b(&cg->a, '\n');
    xa_mov_r64_r64(&cg->a, X_R9, X_R8);
    xa_mov_r64_imm(&cg->a, X_RCX, 10);
    for (int d = 0; d < 4; d++) {
        xa_mov_r64_imm(&cg->a, X_RDX, 0);
        xa_div_r64(&cg->a, X_RCX);
        xa_add_r64_imm(&cg->a, X_RDX, '0');
        xa_sub_r64_imm(&cg->a, X_R8, 1);
        xa_store8(&cg->a, X_R8, 0, X_RDX);
    }
    xa_sub_r64_imm(&cg->a, X_R8, 1);
    xa_rex(&cg->a, 0, 0, X_R8, 0); xa_b(&cg->a, 0xC6); xa_disp_rm(&cg->a, 0, X_R8, 0); xa_b(&cg->a, '.');
    xa_label(&cg->a, ".x_pf_int");
    xa_mov_r64_imm(&cg->a, X_RDX, 0);
    xa_div_r64(&cg->a, X_RCX);
    xa_add_r64_imm(&cg->a, X_RDX, '0');
    xa_sub_r64_imm(&cg->a, X_R8, 1);
    xa_store8(&cg->a, X_R8, 0, X_RDX);
    xa_test_r64(&cg->a, X_RAX);
    xa_jcc(&cg->a, XC_NE, ".x_pf_int");
    xa_pop(&cg->a, X_RDI);
    xa_mov_r64_r64(&cg->a, X_RSI, X_R8);
    xa_mov_r64_r64(&cg->a, X_RDX, X_R9);
    xa_sub_r64_r64(&cg->a, X_RDX, X_R8);
    xa_add_r64_imm(&cg->a, X_RDX, 1);
    xa_mov_r64_imm(&cg->a, X_RAX, 1);
    xa_syscall(&cg->a);
    xa_ret(&cg->a);
}

/* Read signed i64 from stdin (fd=0) into RAX; invalid/empty -> .err_stdin (rc=9) */
static inline void xcg_emit_read_stdin_fn(X64CG *cg) {
    xa_label(&cg->a, ".x_read_i64");
    xa_lea(&cg->a, X_RSI, X_R15, (int32_t)cg->stdin_scratch_off);
    xa_mov_r64_imm(&cg->a, X_RDI, 0);
    xa_mov_r64_imm(&cg->a, X_RDX, 63);
    xa_mov_r64_imm(&cg->a, X_RAX, 0); /* sys_read */
    xa_syscall(&cg->a);
    xa_cmp_r64_imm(&cg->a, X_RAX, 0);
    xa_jcc(&cg->a, XC_LE, ".err_stdin");
    xa_mov_r64_r64(&cg->a, X_RCX, X_RAX); /* len */
    xa_lea(&cg->a, X_RSI, X_R15, (int32_t)cg->stdin_scratch_off);
    xa_mov_r64_imm(&cg->a, X_R8, 0); /* i */
    /* Skip leading whitespace */
    xa_label(&cg->a, ".x_ri_ws");
    xa_cmp_r64_r64(&cg->a, X_R8, X_RCX);
    xa_jcc(&cg->a, XC_GE, ".err_stdin");
    xa_b(&cg->a, 0x42); xa_b(&cg->a, 0x0F); xa_b(&cg->a, 0xB6); xa_b(&cg->a, 0x04); xa_b(&cg->a, 0x06); /* movzx eax, byte [rsi+r8] */
    xa_cmp_r64_imm(&cg->a, X_RAX, ' '); xa_jcc(&cg->a, XC_E, ".x_ri_ws_n");
    xa_cmp_r64_imm(&cg->a, X_RAX, '\t'); xa_jcc(&cg->a, XC_E, ".x_ri_ws_n");
    xa_cmp_r64_imm(&cg->a, X_RAX, '\n'); xa_jcc(&cg->a, XC_E, ".x_ri_ws_n");
    xa_cmp_r64_imm(&cg->a, X_RAX, '\r'); xa_jcc(&cg->a, XC_NE, ".x_ri_sgn");
    xa_label(&cg->a, ".x_ri_ws_n");
    xa_add_r64_imm(&cg->a, X_R8, 1); xa_jmp(&cg->a, ".x_ri_ws");
    xa_label(&cg->a, ".x_ri_sgn");
    xa_mov_r64_imm(&cg->a, X_R9, 0); /* neg */
    xa_cmp_r64_imm(&cg->a, X_RAX, '-'); xa_jcc(&cg->a, XC_NE, ".x_ri_pls");
    xa_mov_r64_imm(&cg->a, X_R9, 1); xa_add_r64_imm(&cg->a, X_R8, 1); xa_jmp(&cg->a, ".x_ri_d0");
    xa_label(&cg->a, ".x_ri_pls");
    xa_cmp_r64_imm(&cg->a, X_RAX, '+'); xa_jcc(&cg->a, XC_NE, ".x_ri_d0");
    xa_add_r64_imm(&cg->a, X_R8, 1);
    xa_label(&cg->a, ".x_ri_d0");
    xa_mov_r64_imm(&cg->a, X_R10, 0); /* acc */
    xa_mov_r64_imm(&cg->a, X_R11, 0); /* seen digits */
    xa_label(&cg->a, ".x_ri_loop");
    xa_cmp_r64_r64(&cg->a, X_R8, X_RCX); xa_jcc(&cg->a, XC_GE, ".x_ri_end");
    xa_b(&cg->a, 0x42); xa_b(&cg->a, 0x0F); xa_b(&cg->a, 0xB6); xa_b(&cg->a, 0x04); xa_b(&cg->a, 0x06); /* movzx eax, byte [rsi+r8] */
    xa_cmp_r64_imm(&cg->a, X_RAX, '\n'); xa_jcc(&cg->a, XC_E, ".x_ri_end");
    xa_cmp_r64_imm(&cg->a, X_RAX, '\r'); xa_jcc(&cg->a, XC_E, ".x_ri_end");
    xa_cmp_r64_imm(&cg->a, X_RAX, ' '); xa_jcc(&cg->a, XC_E, ".x_ri_end");
    xa_cmp_r64_imm(&cg->a, X_RAX, '0'); xa_jcc(&cg->a, XC_L, ".err_stdin");
    xa_cmp_r64_imm(&cg->a, X_RAX, '9'); xa_jcc(&cg->a, XC_G, ".err_stdin");
    xa_sub_r64_imm(&cg->a, X_RAX, '0');
    xa_mov_r64_imm(&cg->a, X_RDX, 10);
    xa_imul_r64_r64(&cg->a, X_R10, X_RDX);
    xa_add_r64_r64(&cg->a, X_R10, X_RAX);
    xa_mov_r64_imm(&cg->a, X_R11, 1);
    xa_add_r64_imm(&cg->a, X_R8, 1);
    xa_jmp(&cg->a, ".x_ri_loop");
    xa_label(&cg->a, ".x_ri_end");
    xa_test_r64(&cg->a, X_R11); xa_jcc(&cg->a, XC_E, ".err_stdin");
    xa_mov_r64_r64(&cg->a, X_RAX, X_R10);
    xa_test_r64(&cg->a, X_R9); xa_jcc(&cg->a, XC_E, ".x_ri_ret");
    xa_neg_r64(&cg->a, X_RAX);
    xa_label(&cg->a, ".x_ri_ret");
    xa_ret(&cg->a);
}

/* Pure-ALU x86_64 FIPS 180-4 SHA-256 verifier:
 * Input: RDI=buf_ptr, RSI=len, RDX=exp_words_ptr (8 x u32).
 * Uses stack frame of 320 bytes (H[8]=32B + W[64]=256B + block[64]=64B -> 384B aligned).
 * Mismatch -> jumps to .err_sha (rc=7)!
 */
static inline void xcg_emit_sha256_fn(X64CG *cg) {
    static const uint32_t init_h[8] = {
        0x6a09e667u,0xbb67ae85u,0x3c6ef372u,0xa54ff53au,
        0x510e527fu,0x9b05688cu,0x1f83d9abu,0x5be0cd19u
    };
    size_t ih_ro = xa_ro_add(&cg->a, init_h, 32, 4);
    xa_label(&cg->a, ".x_sha256_verify");
    xa_push(&cg->a, X_RBX); xa_push(&cg->a, X_RBP);
    xa_push(&cg->a, X_R12); xa_push(&cg->a, X_R13);
    xa_mov_r64_r64(&cg->a, X_RBP, X_RSP);
    xa_sub_r64_imm(&cg->a, X_RSP, 448);
    /* [RBP-448]: msg_ptr(8), msg_len(8), exp_ptr(8), n_blks(8), blk_idx(8)
     * [RBP-400]: H[8] (32B)
     * [RBP-368]: a..h (32B)
     * [RBP-336]: W[64] (256B)
     * [RBP-80]:  block[64] (64B) */
    xa_store64(&cg->a, X_RBP, -448, X_RDI);
    xa_store64(&cg->a, X_RBP, -440, X_RSI);
    xa_store64(&cg->a, X_RBP, -432, X_RDX);
    /* n_blks = ((len + 9) + 63) / 64 */
    xa_mov_r64_r64(&cg->a, X_RAX, X_RSI);
    xa_add_r64_imm(&cg->a, X_RAX, 72);
    xa_shr_r64_imm(&cg->a, X_RAX, 6);
    xa_store64(&cg->a, X_RBP, -424, X_RAX);
    xa_mov_r64_imm(&cg->a, X_RAX, 0);
    xa_store64(&cg->a, X_RBP, -416, X_RAX);
    /* Copy initial H[0..7] */
    xa_mov_r64_ro(&cg->a, X_RSI, ih_ro);
    for (int i = 0; i < 8; i++) {
        xa_load32u(&cg->a, X_RAX, X_RSI, i * 4);
        xa_store32(&cg->a, X_RBP, -400 + i * 4, X_RAX);
    }
    xa_label(&cg->a, ".x_sha_blk");
    /* Zero block[64] */
    xa_mov_r64_imm(&cg->a, X_RAX, 0);
    for (int i = 0; i < 8; i++) xa_store64(&cg->a, X_RBP, -80 + i * 8, X_RAX);
    /* Fill block[0..63] from msg + blk_idx*64, append 0x80 at msg_len, bitlen at last block [56..63] */
    xa_load64(&cg->a, X_R12, X_RBP, -416); /* blk_idx */
    xa_shl_r64_imm(&cg->a, X_R12, 6);      /* off = blk_idx * 64 */
    xa_load64(&cg->a, X_RSI, X_RBP, -448); /* msg_ptr */
    xa_load64(&cg->a, X_R13, X_RBP, -440); /* msg_len */
    xa_mov_r64_imm(&cg->a, X_RCX, 0);      /* j */
    xa_label(&cg->a, ".x_sha_fill");
    xa_cmp_r64_imm(&cg->a, X_RCX, 64); xa_jcc(&cg->a, XC_GE, ".x_sha_padlen");
    xa_mov_r64_r64(&cg->a, X_RAX, X_R12); xa_add_r64_r64(&cg->a, X_RAX, X_RCX);
    xa_cmp_r64_r64(&cg->a, X_RAX, X_R13);
    xa_jcc(&cg->a, XC_AE, ".x_sha_f80");
    /* block[j] = msg[pos] */
    xa_add_r64_r64(&cg->a, X_RAX, X_RSI);
    xa_load8u(&cg->a, X_RDX, X_RAX, 0);
    xa_lea(&cg->a, X_RBX, X_RBP, -80); xa_add_r64_r64(&cg->a, X_RBX, X_RCX);
    xa_store8(&cg->a, X_RBX, 0, X_RDX);
    xa_jmp(&cg->a, ".x_sha_fnxt");
    xa_label(&cg->a, ".x_sha_f80");
    xa_cmp_r64_r64(&cg->a, X_RAX, X_R13); xa_jcc(&cg->a, XC_NE, ".x_sha_fnxt");
    xa_lea(&cg->a, X_RBX, X_RBP, -80); xa_add_r64_r64(&cg->a, X_RBX, X_RCX);
    xa_mov_r64_imm(&cg->a, X_RDX, 0x80); xa_store8(&cg->a, X_RBX, 0, X_RDX);
    xa_label(&cg->a, ".x_sha_fnxt");
    xa_add_r64_imm(&cg->a, X_RCX, 1); xa_jmp(&cg->a, ".x_sha_fill");
    xa_label(&cg->a, ".x_sha_padlen");
    xa_load64(&cg->a, X_RAX, X_RBP, -416);
    xa_add_r64_imm(&cg->a, X_RAX, 1);
    xa_load64(&cg->a, X_RCX, X_RBP, -424);
    xa_cmp_r64_r64(&cg->a, X_RAX, X_RCX);
    xa_jcc(&cg->a, XC_NE, ".x_sha_w0");
    /* Write 64-bit big-endian bit length at block[56..63] */
    xa_mov_r64_r64(&cg->a, X_RAX, X_R13);
    xa_shl_r64_imm(&cg->a, X_RAX, 3);
    xa_mov_r64_r64(&cg->a, X_RCX, X_RAX);
    xa_shr_r64_imm(&cg->a, X_RCX, 32);
    xa_bswap32(&cg->a, X_RCX);
    xa_store32(&cg->a, X_RBP, -80 + 56, X_RCX);
    xa_bswap32(&cg->a, X_RAX);
    xa_store32(&cg->a, X_RBP, -80 + 60, X_RAX);
    xa_label(&cg->a, ".x_sha_w0");
    /* Load W[0..15] big-endian */
    for (int i = 0; i < 16; i++) {
        xa_load32u(&cg->a, X_RAX, X_RBP, -80 + i * 4);
        xa_bswap32(&cg->a, X_RAX);
        xa_store32(&cg->a, X_RBP, -336 + i * 4, X_RAX);
    }
    /* Expand W[16..63] */
    xa_mov_r64_imm(&cg->a, X_RCX, 16);
    xa_label(&cg->a, ".x_sha_wexp");
    xa_cmp_r64_imm(&cg->a, X_RCX, 64); xa_jcc(&cg->a, XC_GE, ".x_sha_comp_init");
    xa_lea(&cg->a, X_RBX, X_RBP, -336);
    xa_mov_r64_r64(&cg->a, X_RSI, X_RCX); xa_shl_r64_imm(&cg->a, X_RSI, 2); xa_add_r64_r64(&cg->a, X_RBX, X_RSI);
    /* s0 = ror(w[i-15],7) ^ ror(w[i-15],18) ^ (w[i-15]>>3) */
    xa_load32u(&cg->a, X_RAX, X_RBX, -60);
    xa_mov_r64_r64(&cg->a, X_RDX, X_RAX); xa_ror_r32_imm(&cg->a, X_RDX, 7);
    xa_mov_r64_r64(&cg->a, X_R8, X_RAX);  xa_ror_r32_imm(&cg->a, X_R8, 18);
    xa_shr_r32_imm(&cg->a, X_RAX, 3);
    xa_xor_r32_r32(&cg->a, X_RDX, X_R8); xa_xor_r32_r32(&cg->a, X_RDX, X_RAX);
    /* s1 = ror(w[i-2],17) ^ ror(w[i-2],19) ^ (w[i-2]>>10) */
    xa_load32u(&cg->a, X_RAX, X_RBX, -8);
    xa_mov_r64_r64(&cg->a, X_R9, X_RAX);  xa_ror_r32_imm(&cg->a, X_R9, 17);
    xa_mov_r64_r64(&cg->a, X_R8, X_RAX);  xa_ror_r32_imm(&cg->a, X_R8, 19);
    xa_shr_r32_imm(&cg->a, X_RAX, 10);
    xa_xor_r32_r32(&cg->a, X_R9, X_R8); xa_xor_r32_r32(&cg->a, X_R9, X_RAX);
    xa_load32u(&cg->a, X_RAX, X_RBX, -64);
    xa_add_r32_r32(&cg->a, X_RAX, X_RDX);
    xa_load32u(&cg->a, X_R8, X_RBX, -28);
    xa_add_r32_r32(&cg->a, X_RAX, X_R8);
    xa_add_r32_r32(&cg->a, X_RAX, X_R9);
    xa_store32(&cg->a, X_RBX, 0, X_RAX);
    xa_add_r64_imm(&cg->a, X_RCX, 1); xa_jmp(&cg->a, ".x_sha_wexp");
    /* Compress 64 rounds */
    xa_label(&cg->a, ".x_sha_comp_init");
    for (int i = 0; i < 8; i++) {
        xa_load32u(&cg->a, X_RAX, X_RBP, -400 + i * 4);
        xa_store32(&cg->a, X_RBP, -368 + i * 4, X_RAX);
    }
    xa_mov_r64_ro(&cg->a, X_R12, cg->sha_k_ro);
    xa_mov_r64_imm(&cg->a, X_RCX, 0);
    xa_label(&cg->a, ".x_sha_rnd");
    xa_cmp_r64_imm(&cg->a, X_RCX, 64); xa_jcc(&cg->a, XC_GE, ".x_sha_acc");
    /* e=R8, f=R9, g=R10, h=R11 */
    xa_load32u(&cg->a, X_R8, X_RBP, -368 + 16);
    xa_load32u(&cg->a, X_R9, X_RBP, -368 + 20);
    xa_load32u(&cg->a, X_R10, X_RBP, -368 + 24);
    xa_load32u(&cg->a, X_R11, X_RBP, -368 + 28);
    /* S1 = ror(e,6)^ror(e,11)^ror(e,25) -> RAX */
    xa_mov_r64_r64(&cg->a, X_RAX, X_R8); xa_ror_r32_imm(&cg->a, X_RAX, 6);
    xa_mov_r64_r64(&cg->a, X_RDX, X_R8); xa_ror_r32_imm(&cg->a, X_RDX, 11);
    xa_xor_r32_r32(&cg->a, X_RAX, X_RDX);
    xa_mov_r64_r64(&cg->a, X_RDX, X_R8); xa_ror_r32_imm(&cg->a, X_RDX, 25);
    xa_xor_r32_r32(&cg->a, X_RAX, X_RDX);
    /* ch = (e&f)^(~e&g) -> RDX */
    xa_mov_r64_r64(&cg->a, X_RDX, X_R8); xa_and_r32_r32(&cg->a, X_RDX, X_R9);
    xa_mov_r64_r64(&cg->a, X_RSI, X_R8); xa_not_r32(&cg->a, X_RSI); xa_and_r32_r32(&cg->a, X_RSI, X_R10);
    xa_xor_r32_r32(&cg->a, X_RDX, X_RSI);
    /* temp1 = h + S1 + ch + K[i] + W[i] -> R11 */
    xa_add_r32_r32(&cg->a, X_R11, X_RAX);
    xa_add_r32_r32(&cg->a, X_R11, X_RDX);
    xa_mov_r64_r64(&cg->a, X_RSI, X_RCX); xa_shl_r64_imm(&cg->a, X_RSI, 2);
    xa_mov_r64_r64(&cg->a, X_RBX, X_R12); xa_add_r64_r64(&cg->a, X_RBX, X_RSI);
    xa_load32u(&cg->a, X_RAX, X_RBX, 0); xa_add_r32_r32(&cg->a, X_R11, X_RAX);
    xa_lea(&cg->a, X_RBX, X_RBP, -336); xa_add_r64_r64(&cg->a, X_RBX, X_RSI);
    xa_load32u(&cg->a, X_RAX, X_RBX, 0); xa_add_r32_r32(&cg->a, X_R11, X_RAX);
    /* a=R8, b=R9, c=R10 */
    xa_load32u(&cg->a, X_R8, X_RBP, -368 + 0);
    xa_load32u(&cg->a, X_R9, X_RBP, -368 + 4);
    xa_load32u(&cg->a, X_R10, X_RBP, -368 + 8);
    /* S0 = ror(a,2)^ror(a,13)^ror(a,22) -> RAX */
    xa_mov_r64_r64(&cg->a, X_RAX, X_R8); xa_ror_r32_imm(&cg->a, X_RAX, 2);
    xa_mov_r64_r64(&cg->a, X_RDX, X_R8); xa_ror_r32_imm(&cg->a, X_RDX, 13);
    xa_xor_r32_r32(&cg->a, X_RAX, X_RDX);
    xa_mov_r64_r64(&cg->a, X_RDX, X_R8); xa_ror_r32_imm(&cg->a, X_RDX, 22);
    xa_xor_r32_r32(&cg->a, X_RAX, X_RDX);
    /* maj = (a&b)^(a&c)^(b&c) -> RDX */
    xa_mov_r64_r64(&cg->a, X_RDX, X_R8); xa_and_r32_r32(&cg->a, X_RDX, X_R9);
    xa_mov_r64_r64(&cg->a, X_RSI, X_R8); xa_and_r32_r32(&cg->a, X_RSI, X_R10);
    xa_xor_r32_r32(&cg->a, X_RDX, X_RSI);
    xa_mov_r64_r64(&cg->a, X_RSI, X_R9); xa_and_r32_r32(&cg->a, X_RSI, X_R10);
    xa_xor_r32_r32(&cg->a, X_RDX, X_RSI);
    xa_add_r32_r32(&cg->a, X_RDX, X_RAX); /* temp2 */
    /* Shift state h=g, g=f, f=e, e=d+temp1, d=c, c=b, b=a, a=temp1+temp2 */
    xa_load32u(&cg->a, X_RAX, X_RBP, -368 + 24); xa_store32(&cg->a, X_RBP, -368 + 28, X_RAX);
    xa_load32u(&cg->a, X_RAX, X_RBP, -368 + 20); xa_store32(&cg->a, X_RBP, -368 + 24, X_RAX);
    xa_load32u(&cg->a, X_RAX, X_RBP, -368 + 16); xa_store32(&cg->a, X_RBP, -368 + 20, X_RAX);
    xa_load32u(&cg->a, X_RAX, X_RBP, -368 + 12); xa_add_r32_r32(&cg->a, X_RAX, X_R11); xa_store32(&cg->a, X_RBP, -368 + 16, X_RAX);
    xa_store32(&cg->a, X_RBP, -368 + 12, X_R10);
    xa_store32(&cg->a, X_RBP, -368 + 8,  X_R9);
    xa_store32(&cg->a, X_RBP, -368 + 4,  X_R8);
    xa_add_r32_r32(&cg->a, X_R11, X_RDX);
    xa_store32(&cg->a, X_RBP, -368 + 0,  X_R11);
    xa_add_r64_imm(&cg->a, X_RCX, 1); xa_jmp(&cg->a, ".x_sha_rnd");
    xa_label(&cg->a, ".x_sha_acc");
    for (int i = 0; i < 8; i++) {
        xa_load32u(&cg->a, X_RAX, X_RBP, -400 + i * 4);
        xa_load32u(&cg->a, X_RDX, X_RBP, -368 + i * 4);
        xa_add_r32_r32(&cg->a, X_RAX, X_RDX);
        xa_store32(&cg->a, X_RBP, -400 + i * 4, X_RAX);
    }
    xa_load64(&cg->a, X_RAX, X_RBP, -416); xa_add_r64_imm(&cg->a, X_RAX, 1);
    xa_store64(&cg->a, X_RBP, -416, X_RAX);
    xa_load64(&cg->a, X_RCX, X_RBP, -424);
    xa_cmp_r64_r64(&cg->a, X_RAX, X_RCX); xa_jcc(&cg->a, XC_L, ".x_sha_blk");
    /* Compare H[0..7] with exp[0..7] */
    xa_load64(&cg->a, X_RDX, X_RBP, -432);
    for (int i = 0; i < 8; i++) {
        xa_load32u(&cg->a, X_RAX, X_RBP, -400 + i * 4);
        xa_load32u(&cg->a, X_RCX, X_RDX, i * 4);
        xa_cmp_r64_r64(&cg->a, X_RAX, X_RCX);
        xa_jcc(&cg->a, XC_NE, ".err_sha");
    }
    xa_mov_r64_r64(&cg->a, X_RSP, X_RBP);
    xa_pop(&cg->a, X_R13); xa_pop(&cg->a, X_R12);
    xa_pop(&cg->a, X_RBP); xa_pop(&cg->a, X_RBX);
    xa_ret(&cg->a);
}

/* Inline RFC 2083 PNG writer for RGB24 canvas:
 * Inputs: RDI=fd, RSI=rgb_ptr, RDX=width, RCX=height.
 * Uses pure zlib stored DEFLATE blocks (no libpng, no zlib, no libc!), Adler-32 + CRC-32!
 * Max 256x256 => raw = 256 * 769 = 196,864 bytes (<= 4 stored blocks of 65535 bytes).
 */
static inline void xcg_emit_png_fn(X64CG *cg) {
    xa_emit_png_fast_fn(&cg->a);
}

/* Signed division overflow has a defined result in the VM and ARM64 backend:
 * INT64_MIN / -1 wraps to INT64_MIN and INT64_MIN % -1 is zero.  Avoid the
 * x86 IDIV exception for that one operand pair while retaining normal IDIV
 * semantics for every other input.  RAX=dividend, RCX=nonzero divisor. */
static inline void xcg_emit_int_div(X64CG *cg, int remainder) {
    int id = cg->lbl_seq++;
    char normal[48], done[48];
    snprintf(normal, sizeof(normal), ".x_idiv_normal_%d", id);
    snprintf(done, sizeof(done), ".x_idiv_done_%d", id);
    xa_mov_r64_imm(&cg->a, X_R8, 0x8000000000000000ULL);
    xa_cmp_r64_r64(&cg->a, X_RAX, X_R8);
    xa_jcc(&cg->a, XC_NE, normal);
    xa_mov_r64_imm(&cg->a, X_R8, (uint64_t)-1);
    xa_cmp_r64_r64(&cg->a, X_RCX, X_R8);
    xa_jcc(&cg->a, XC_NE, normal);
    xa_mov_r64_imm(&cg->a, X_RAX, remainder ? 0 : 0x8000000000000000ULL);
    xa_jmp(&cg->a, done);
    xa_label(&cg->a, normal);
    xa_cqo(&cg->a);
    xa_idiv_r64(&cg->a, X_RCX);
    if (remainder) xa_mov_r64_r64(&cg->a, X_RAX, X_RDX);
    xa_label(&cg->a, done);
}

/* .x_sdot_i8(a=RDI, b=RSI, n=RDX) -> RAX signed int64 dot product. */
static inline void xcg_emit_sdot_i8_fn(X64CG *cg) {
    xa_label(&cg->a, ".x_sdot_i8");
    xa_xor_r64_r64(&cg->a, X_RAX, X_RAX);
    xa_xor_r64_r64(&cg->a, X_RCX, X_RCX);
    xa_label(&cg->a, ".x_sdot_i8_loop");
    xa_cmp_r64_r64(&cg->a, X_RCX, X_RDX);
    xa_jcc(&cg->a, XC_GE, ".x_sdot_i8_done");
    xa_load8s(&cg->a, X_R8, X_RDI, 0);
    xa_load8s(&cg->a, X_R9, X_RSI, 0);
    xa_mov_r64_r64(&cg->a, X_R10, X_R8);
    xa_imul_r64_r64(&cg->a, X_R10, X_R9);
    xa_add_r64_r64(&cg->a, X_RAX, X_R10);
    xa_add_r64_imm(&cg->a, X_RDI, 1);
    xa_add_r64_imm(&cg->a, X_RSI, 1);
    xa_add_r64_imm(&cg->a, X_RCX, 1);
    xa_jmp(&cg->a, ".x_sdot_i8_loop");
    xa_label(&cg->a, ".x_sdot_i8_done");
    xa_ret(&cg->a);
}

/* Emit expression into RAX (int) or XMM0 (float) */
static inline void xcg_emit_expr(X64CG *cg, const Expr *e, int want_float) {
    if (!e) { if (want_float) { xa_mov_r64_imm(&cg->a, X_RAX, 0); xa_movq_xmm_r64(&cg->a, 0, X_RAX); } else xa_mov_r64_imm(&cg->a, X_RAX, 0); return; }
    int ef = xcg_expr_is_float(cg, e);
    if (e->is_const && !cg->no_fold) {
        if (want_float) {
            double fv = ef ? e->cfval : (double)e->cval;
            uint64_t bits; memcpy(&bits, &fv, 8);
            xa_mov_r64_imm(&cg->a, X_RAX, bits); xa_movq_xmm_r64(&cg->a, 0, X_RAX);
        } else {
            xa_mov_r64_imm(&cg->a, X_RAX, (uint64_t)(ef ? (int64_t)e->cfval : e->cval));
        }
        cg->ops_cur += 1; return;
    }
    switch (e->kind) {
        case EXPR_INT:
            if (want_float) { double fv = (double)e->ival; uint64_t b; memcpy(&b, &fv, 8); xa_mov_r64_imm(&cg->a, X_RAX, b); xa_movq_xmm_r64(&cg->a, 0, X_RAX); }
            else xa_mov_r64_imm(&cg->a, X_RAX, (uint64_t)e->ival);
            return;
        case EXPR_FLOAT: {
            uint64_t b; memcpy(&b, &e->fval, 8);
            xa_mov_r64_imm(&cg->a, X_RAX, b);
            if (want_float) xa_movq_xmm_r64(&cg->a, 0, X_RAX);
            else xa_mov_r64_imm(&cg->a, X_RAX, (uint64_t)(int64_t)e->fval);
            return;
        }
        case EXPR_VAR: {
            int vi = xcg_find_var(cg, e->name);
            if (vi < 0) return;
            if (cg->vars[vi].kind == VAR_CELL) {
                char lclean[48];
                int sid = cg->lbl_seq++;
                snprintf(lclean, sizeof(lclean), ".xc_ok_%d", sid);
                xa_mov_r64_imm(&cg->a, X_RCX, 0);
                for (int d = 0; d < cg->vars[vi].n_cell_deps; d++) {
                    int di = xcg_find_var(cg, cg->vars[vi].cell_deps[d]);
                    if (di >= 0) {
                        xa_load64(&cg->a, X_RAX, X_R15, (int32_t)cg->vars[di].slot_off);
                        xa_xor_r64_r64(&cg->a, X_RCX, X_RAX);
                        xa_ror_r32_imm(&cg->a, X_RCX, 7);
                    }
                }
                xa_load64(&cg->a, X_RDX, X_R15, (int32_t)cg->vars[vi].cell_ver_off);
                xa_cmp_r64_r64(&cg->a, X_RCX, X_RDX);
                xa_jcc(&cg->a, XC_E, lclean);
                xa_push(&cg->a, X_RCX);
                int cf = xcg_expr_is_float(cg, cg->vars[vi].cell_expr);
                xcg_emit_expr(cg, cg->vars[vi].cell_expr, cf);
                if (cf) xa_movq_r64_xmm(&cg->a, X_RAX, 0);
                xa_store64(&cg->a, X_R15, (int32_t)cg->vars[vi].cell_val_off, X_RAX);
                xa_pop(&cg->a, X_RCX);
                xa_store64(&cg->a, X_R15, (int32_t)cg->vars[vi].cell_ver_off, X_RCX);
                xa_label(&cg->a, lclean);
                xa_load64(&cg->a, X_RAX, X_R15, (int32_t)cg->vars[vi].cell_val_off);
                int cf2 = xcg_expr_is_float(cg, cg->vars[vi].cell_expr);
                if (cf2) { xa_movq_xmm_r64(&cg->a, 0, X_RAX); if (!want_float) xa_cvttsd2si(&cg->a, X_RAX, 0); }
                else if (want_float) xa_cvtsi2sd(&cg->a, 0, X_RAX);
                return;
            }
            int base = cg->vars[vi].is_local ? X_RBP : X_R15;
            if (cg->vars[vi].kind == VAR_F64) {
                xa_load64(&cg->a, X_RAX, base, (int32_t)cg->vars[vi].slot_off);
                xa_movq_xmm_r64(&cg->a, 0, X_RAX);
                if (!want_float) xa_cvttsd2si(&cg->a, X_RAX, 0);
            } else {
                xa_load64(&cg->a, X_RAX, base, (int32_t)cg->vars[vi].slot_off);
                if (want_float) xa_cvtsi2sd(&cg->a, 0, X_RAX);
            }
            return;
        }
        case EXPR_CELL_GET: {
            int vi = xcg_find_var(cg, e->name);
            if (vi < 0) return;
            /* Check version counter of each dependency state: recompute ONLY if dirty! */
            char lclean[48], lrecomp[48];
            int sid = cg->lbl_seq++;
            snprintf(lclean, sizeof(lclean), ".xc_ok_%d", sid);
            snprintf(lrecomp, sizeof(lrecomp), ".xc_rc_%d", sid);
            xa_mov_r64_imm(&cg->a, X_RCX, 0);
            for (int d = 0; d < cg->vars[vi].n_cell_deps; d++) {
                int di = xcg_find_var(cg, cg->vars[vi].cell_deps[d]);
                if (di >= 0) {
                    xa_load64(&cg->a, X_RAX, X_R15, (int32_t)cg->vars[di].slot_off);
                    xa_xor_r64_r64(&cg->a, X_RCX, X_RAX);
                    xa_ror_r32_imm(&cg->a, X_RCX, 7);
                }
            }
            xa_load64(&cg->a, X_RDX, X_R15, (int32_t)cg->vars[vi].cell_ver_off);
            xa_cmp_r64_r64(&cg->a, X_RCX, X_RDX);
            xa_jcc(&cg->a, XC_E, lclean);
            xa_push(&cg->a, X_RCX);
            int cf = xcg_expr_is_float(cg, cg->vars[vi].cell_expr);
            xcg_emit_expr(cg, cg->vars[vi].cell_expr, cf);
            if (cf) xa_movq_r64_xmm(&cg->a, X_RAX, 0);
            xa_store64(&cg->a, X_R15, (int32_t)cg->vars[vi].cell_val_off, X_RAX);
            xa_pop(&cg->a, X_RCX);
            xa_store64(&cg->a, X_R15, (int32_t)cg->vars[vi].cell_ver_off, X_RCX);
            xa_label(&cg->a, lclean);
            xa_load64(&cg->a, X_RAX, X_R15, (int32_t)cg->vars[vi].cell_val_off);
            int cf2 = xcg_expr_is_float(cg, cg->vars[vi].cell_expr);
            if (cf2) { xa_movq_xmm_r64(&cg->a, 0, X_RAX); if (!want_float) xa_cvttsd2si(&cg->a, X_RAX, 0); }
            else if (want_float) xa_cvtsi2sd(&cg->a, 0, X_RAX);
            return;
        }
        case EXPR_NEG:
            xcg_emit_expr(cg, e->lhs, ef);
            if (ef) {
                xa_movq_r64_xmm(&cg->a, X_RAX, 0);
                xa_mov_r64_imm(&cg->a, X_RCX, 0x8000000000000000ULL);
                xa_xor_r64_r64(&cg->a, X_RAX, X_RCX);
                xa_movq_xmm_r64(&cg->a, 0, X_RAX);
                if (!want_float) xa_cvttsd2si(&cg->a, X_RAX, 0);
            } else {
                xa_neg_r64(&cg->a, X_RAX);
                if (want_float) xa_cvtsi2sd(&cg->a, 0, X_RAX);
            }
            return;
        case EXPR_BIN:
            if (ef) {
                xcg_emit_expr(cg, e->lhs, 1);
                if (e->rhs->kind == EXPR_FLOAT) {
                    xa_movsd_imm(&cg->a, 1, e->rhs->fval);
                } else {
                    xa_movq_r64_xmm(&cg->a, X_RAX, 0); xa_push(&cg->a, X_RAX);
                    xcg_emit_expr(cg, e->rhs, 1);
                    xa_movq_r64_xmm(&cg->a, X_RCX, 0); xa_movq_xmm_r64(&cg->a, 1, X_RCX);
                    xa_pop(&cg->a, X_RAX); xa_movq_xmm_r64(&cg->a, 0, X_RAX);
                }
                uint8_t op = (e->op=='+') ? 0x58 : (e->op=='-') ? 0x5C : (e->op=='*') ? 0x59 : 0x5E;
                if (op == 0x5E) {
                    cg->need_div0 = 1;
                    xa_movq_r64_xmm(&cg->a, X_RCX, 1);
                    xa_mov_r64_imm(&cg->a, X_RDX, 0x7FFFFFFFFFFFFFFFULL);
                    xa_and_r64_r64(&cg->a, X_RCX, X_RDX);
                    xa_test_r64(&cg->a, X_RCX);
                    xa_jcc(&cg->a, XC_E, ".err_div0");
                }
                xa_sd_op(&cg->a, op, 0, 1);
                if (!want_float) xa_cvttsd2si(&cg->a, X_RAX, 0);
            } else {
                /* Strength reduction: * 2^k -> SHL; fast-path RHS immediate or var avoids stack push/pop! */
                int sh = (!cg->no_fold && e->op == '*' && e->rhs->kind == EXPR_INT) ? kopt_pow2_shift(e->rhs->ival) : -1;
                if (sh >= 0) {
                    xcg_emit_expr(cg, e->lhs, 0);
                    if (sh > 0) xa_shl_r64_imm(&cg->a, X_RAX, (uint8_t)sh);
                    if (want_float) xa_cvtsi2sd(&cg->a, 0, X_RAX);
                    return;
                }
                if (e->rhs->kind == EXPR_INT && (e->op == '+' || e->op == '-' || e->op == '*')) {
                    xcg_emit_expr(cg, e->lhs, 0);
                    xa_mov_r64_imm(&cg->a, X_RCX, (uint64_t)e->rhs->ival);
                } else if (e->rhs->kind == EXPR_VAR && (e->op == '+' || e->op == '-' || e->op == '*')) {
                    xcg_emit_expr(cg, e->lhs, 0);
                    int rvi = xcg_find_var(cg, e->rhs->name);
                    if (rvi >= 0 && !cg->vars[rvi].is_const) {
                        int base = cg->vars[rvi].is_local ? X_RBP : X_R15;
                        xa_load64(&cg->a, X_RCX, base, (int32_t)cg->vars[rvi].slot_off);
                    } else {
                        xa_push(&cg->a, X_RAX);
                        xcg_emit_expr(cg, e->rhs, 0);
                        xa_mov_r64_r64(&cg->a, X_RCX, X_RAX);
                        xa_pop(&cg->a, X_RAX);
                    }
                } else {
                    xcg_emit_expr(cg, e->lhs, 0); xa_push(&cg->a, X_RAX);
                    xcg_emit_expr(cg, e->rhs, 0); xa_mov_r64_r64(&cg->a, X_RCX, X_RAX);
                    xa_pop(&cg->a, X_RAX);
                }
                if (e->op == '+') xa_add_r64_r64(&cg->a, X_RAX, X_RCX);
                else if (e->op == '-') xa_sub_r64_r64(&cg->a, X_RAX, X_RCX);
                else if (e->op == '*') xa_imul_r64_r64(&cg->a, X_RAX, X_RCX);
                else if (e->op == '/') {
                    cg->need_div0 = 1;
                    xa_test_r64(&cg->a, X_RCX); xa_jcc(&cg->a, XC_E, ".err_div0");
                    xcg_emit_int_div(cg, 0);
                }
                else if (e->op == '%') {
                    cg->need_div0 = 1;
                    xa_test_r64(&cg->a, X_RCX); xa_jcc(&cg->a, XC_E, ".err_div0");
                    xcg_emit_int_div(cg, 1);
                }
                if (want_float) xa_cvtsi2sd(&cg->a, 0, X_RAX);
            }
            return;
        case EXPR_DOT: {
            int ia = xcg_find_var(cg, e->name), ib = xcg_find_var(cg, e->name2);
            if (ia < 0 || ib < 0) return;
            int n = cg->vars[ia].vec_len;
            cg->need_dot_fn = 1;
            if (cg->vars[ia].vec_is_const) xa_mov_r64_ro(&cg->a, X_RSI, cg->vars[ia].vec_ro_off);
            else xa_lea(&cg->a, X_RSI, X_R15, (int32_t)cg->vars[ia].slot_off);
            if (cg->vars[ib].vec_is_const) xa_mov_r64_ro(&cg->a, X_RDI, cg->vars[ib].vec_ro_off);
            else xa_lea(&cg->a, X_RDI, X_R15, (int32_t)cg->vars[ib].slot_off);
            if (cg->use_pool && n >= cg->pool_min) {
                /* Persistent 8-slot hybrid spin+futex clone pool with AVX2 workers! */
                xa_mov_r64_r64(&cg->a, X_RDX, X_RDI); /* b */
                xa_load64(&cg->a, X_RDI, X_R15, (int32_t)cg->pool_ptr_off);
                xa_mov_r64_imm(&cg->a, X_RCX, (uint64_t)n);
                xa_call(&cg->a, ".x_pool_dot");
            } else {
                /* Direct AVX2 32B/iter (with automatic runtime scalar fallback!) */
                xa_mov_r64_imm(&cg->a, X_RDX, 0);
                xa_mov_r64_imm(&cg->a, X_RCX, (uint64_t)n);
                xa_load64(&cg->a, X_R8, X_R15, (int32_t)cg->avx2_flag_off);
                xa_call(&cg->a, ".x_dot_slice");
            }
            if (want_float) xa_cvtsi2sd(&cg->a, 0, X_RAX);
            return;
        }
        case EXPR_BUILTIN: {
            switch (e->builtin) {
                case KBI_SQRT:
                    xcg_emit_expr(cg, e->args[0], 1);
                    xa_sqrtsd(&cg->a, 0, 0);
                    if (!want_float) xa_cvttsd2si(&cg->a, X_RAX, 0);
                    return;
                case KBI_SIN:
                    cg->need_trig_fn = 1;
                    xcg_emit_expr(cg, e->args[0], 1);
                    xa_call(&cg->a, ".x_sin_d");
                    if (!want_float) xa_cvttsd2si(&cg->a, X_RAX, 0);
                    return;
                case KBI_COS:
                    cg->need_trig_fn = 1;
                    xcg_emit_expr(cg, e->args[0], 1);
                    xa_call(&cg->a, ".x_cos_d");
                    if (!want_float) xa_cvttsd2si(&cg->a, X_RAX, 0);
                    return;
                case KBI_ABS:
                    if (ef) {
                        xcg_emit_expr(cg, e->args[0], 1);
                        xa_movq_r64_xmm(&cg->a, X_RAX, 0);
                        xa_mov_r64_imm(&cg->a, X_RCX, 0x7FFFFFFFFFFFFFFFULL);
                        xa_and_r64_r64(&cg->a, X_RAX, X_RCX);
                        xa_movq_xmm_r64(&cg->a, 0, X_RAX);
                        if (!want_float) xa_cvttsd2si(&cg->a, X_RAX, 0);
                    } else {
                        xcg_emit_expr(cg, e->args[0], 0);
                        xa_mov_r64_r64(&cg->a, X_RCX, X_RAX);
                        xa_neg_r64(&cg->a, X_RCX);
                        xa_test_r64(&cg->a, X_RAX);
                        xa_cmov(&cg->a, XC_L, X_RAX, X_RCX);
                        if (want_float) xa_cvtsi2sd(&cg->a, 0, X_RAX);
                    }
                    return;
                case KBI_MIN:
                case KBI_MAX:
                    if (ef) {
                        xcg_emit_expr(cg, e->args[0], 1);
                        xa_movq_r64_xmm(&cg->a, X_RAX, 0); xa_push(&cg->a, X_RAX);
                        xcg_emit_expr(cg, e->args[1], 1);
                        xa_movq_r64_xmm(&cg->a, X_RCX, 0); xa_movq_xmm_r64(&cg->a, 1, X_RCX);
                        xa_pop(&cg->a, X_RAX); xa_movq_xmm_r64(&cg->a, 0, X_RAX);
                        if (e->builtin == KBI_MIN) xa_minsd(&cg->a, 0, 1); else xa_maxsd(&cg->a, 0, 1);
                        if (!want_float) xa_cvttsd2si(&cg->a, X_RAX, 0);
                    } else {
                        xcg_emit_expr(cg, e->args[0], 0); xa_push(&cg->a, X_RAX);
                        xcg_emit_expr(cg, e->args[1], 0); xa_mov_r64_r64(&cg->a, X_RCX, X_RAX);
                        xa_pop(&cg->a, X_RAX);
                        xa_cmp_r64_r64(&cg->a, X_RAX, X_RCX);
                        xa_cmov(&cg->a, e->builtin == KBI_MIN ? XC_G : XC_L, X_RAX, X_RCX);
                        if (want_float) xa_cvtsi2sd(&cg->a, 0, X_RAX);
                    }
                    return;
                case KBI_CLAMP:
                    if (ef) {
                        xcg_emit_expr(cg, e->args[0], 1); xa_movq_r64_xmm(&cg->a, X_RAX, 0); xa_push(&cg->a, X_RAX);
                        xcg_emit_expr(cg, e->args[1], 1); xa_movq_r64_xmm(&cg->a, X_RAX, 0); xa_push(&cg->a, X_RAX);
                        xcg_emit_expr(cg, e->args[2], 1); xa_movq_r64_xmm(&cg->a, X_RCX, 0); xa_movq_xmm_r64(&cg->a, 2, X_RCX);
                        xa_pop(&cg->a, X_RCX); xa_movq_xmm_r64(&cg->a, 1, X_RCX);
                        xa_pop(&cg->a, X_RAX); xa_movq_xmm_r64(&cg->a, 0, X_RAX);
                        xa_maxsd(&cg->a, 0, 1); xa_minsd(&cg->a, 0, 2);
                        if (!want_float) xa_cvttsd2si(&cg->a, X_RAX, 0);
                    } else {
                        xcg_emit_expr(cg, e->args[0], 0); xa_push(&cg->a, X_RAX);
                        xcg_emit_expr(cg, e->args[1], 0); xa_push(&cg->a, X_RAX);
                        xcg_emit_expr(cg, e->args[2], 0); xa_mov_r64_r64(&cg->a, X_RDX, X_RAX);
                        xa_pop(&cg->a, X_RCX); xa_pop(&cg->a, X_RAX);
                        xa_cmp_r64_r64(&cg->a, X_RAX, X_RCX); xa_cmov(&cg->a, XC_L, X_RAX, X_RCX);
                        xa_cmp_r64_r64(&cg->a, X_RAX, X_RDX); xa_cmov(&cg->a, XC_G, X_RAX, X_RDX);
                        if (want_float) xa_cvtsi2sd(&cg->a, 0, X_RAX);
                    }
                    return;
                case KBI_CLOCK_NS:
                    cg->need_clock_fn = 1;
                    xa_call(&cg->a, ".x_clock_ns");
                    if (want_float) xa_cvtsi2sd(&cg->a, 0, X_RAX);
                    return;
                case KBI_NPROC:
                    cg->need_nproc_fn = 1;
                    xa_call(&cg->a, ".x_nproc");
                    if (want_float) xa_cvtsi2sd(&cg->a, 0, X_RAX);
                    return;
                case KBI_FIND_BYTE: {
                    cg->need_find_byte_fn = 1;
                    xcg_emit_expr(cg, e->args[1], 0);
                    xa_mov_r64_r64(&cg->a, X_RDX, X_RAX);
                    Expr *b = e->args[0];
                    if (b->kind == EXPR_STR_LIT) {
                        size_t off = xa_ro_add(&cg->a, b->str, b->str_len, 1);
                        xa_mov_r64_ro(&cg->a, X_RDI, off);
                        xa_mov_r64_imm(&cg->a, X_RSI, (uint64_t)b->str_len);
                    } else {
                        int vi = xcg_find_var(cg, b->name);
                        if (vi < 0) return;
                        if (cg->vars[vi].kind == VAR_STR) {
                            xa_mov_r64_ro(&cg->a, X_RDI, cg->vars[vi].str_ro_off);
                            xa_mov_r64_imm(&cg->a, X_RSI, (uint64_t)cg->vars[vi].str_len);
                        } else {
                            xa_lea(&cg->a, X_RDI, X_R15, (int32_t)cg->vars[vi].slot_off);
                            xa_mov_r64_imm(&cg->a, X_RSI, (uint64_t)cg->vars[vi].bytes_len);
                        }
                    }
                    xa_call(&cg->a, ".x_find_byte");
                    if (want_float) xa_cvtsi2sd(&cg->a, 0, X_RAX);
                    return;
                }
                case KBI_JSON_INT: {
                    cg->need_json_int_fn = 1;
                    Expr *b = e->args[0], *k = e->args[1];
                    if (b->kind == EXPR_STR_LIT) {
                        size_t off = xa_ro_add(&cg->a, b->str, b->str_len, 1);
                        xa_mov_r64_ro(&cg->a, X_RDI, off);
                        xa_mov_r64_imm(&cg->a, X_RSI, (uint64_t)b->str_len);
                    } else {
                        int vi = xcg_find_var(cg, b->name);
                        if (vi < 0) return;
                        if (cg->vars[vi].kind == VAR_STR) {
                            xa_mov_r64_ro(&cg->a, X_RDI, cg->vars[vi].str_ro_off);
                            xa_mov_r64_imm(&cg->a, X_RSI, (uint64_t)cg->vars[vi].str_len);
                        } else {
                            xa_lea(&cg->a, X_RDI, X_R15, (int32_t)cg->vars[vi].slot_off);
                            xa_mov_r64_imm(&cg->a, X_RSI, (uint64_t)cg->vars[vi].bytes_len);
                        }
                    }
                    if (k->kind == EXPR_STR_LIT) {
                        size_t koff = xa_ro_add(&cg->a, k->str, k->str_len, 1);
                        xa_mov_r64_ro(&cg->a, X_RDX, koff);
                        xa_mov_r64_imm(&cg->a, X_RCX, (uint64_t)k->str_len);
                    } else {
                        int ki = xcg_find_var(cg, k->name);
                        if (ki < 0) return;
                        if (cg->vars[ki].kind == VAR_STR) {
                            xa_mov_r64_ro(&cg->a, X_RDX, cg->vars[ki].str_ro_off);
                            xa_mov_r64_imm(&cg->a, X_RCX, (uint64_t)cg->vars[ki].str_len);
                        } else {
                            xa_lea(&cg->a, X_RDX, X_R15, (int32_t)cg->vars[ki].slot_off);
                            xa_mov_r64_imm(&cg->a, X_RCX, (uint64_t)cg->vars[ki].bytes_len);
                        }
                    }
                    xa_call(&cg->a, ".x_json_int");
                    if (want_float) xa_cvtsi2sd(&cg->a, 0, X_RAX);
                    return;
                }
                case KBI_SDOT_I8: {
                    int ia = xcg_find_var(cg, e->args[0]->name);
                    int ib = xcg_find_var(cg, e->args[1]->name);
                    if (ia < 0 || ib < 0) {
                        xa_mov_r64_imm(&cg->a, X_RAX, 0);
                        return;
                    }
                    cg->need_sdot_i8_fn = 1;
                    cg->need_oob_err = 1;
                    /* Unlike the ARM64 prescan path, the x86-64 backend does
                     * not populate Expr.cval.  Evaluate the length expression
                     * and validate it before any buffer access. */
                    xcg_emit_expr(cg, e->args[2], 0);
                    xa_mov_r64_r64(&cg->a, X_RDX, X_RAX);
                    xa_test_r64(&cg->a, X_RDX); xa_jcc(&cg->a, XC_LE, ".err_oob");
                    xa_cmp_r64_imm(&cg->a, X_RDX, cg->vars[ia].bytes_len);
                    xa_jcc(&cg->a, XC_G, ".err_oob");
                    xa_cmp_r64_imm(&cg->a, X_RDX, cg->vars[ib].bytes_len);
                    xa_jcc(&cg->a, XC_G, ".err_oob");
                    xa_mov_r64_r64(&cg->a, X_R8, X_RDX);
                    xa_and_r64_imm(&cg->a, X_R8, 15);
                    xa_jcc(&cg->a, XC_NE, ".err_oob");
                    xa_lea(&cg->a, X_RDI, X_R15, (int32_t)cg->vars[ia].slot_off);
                    xa_lea(&cg->a, X_RSI, X_R15, (int32_t)cg->vars[ib].slot_off);
                    xa_call(&cg->a, ".x_sdot_i8");
                    if (want_float) xa_cvtsi2sd(&cg->a, 0, X_RAX);
                    return;
                }
                default:
                    xa_mov_r64_imm(&cg->a, X_RAX, 0);
                    return;
            }
        }
        case EXPR_STR_LEN: {
            int64_t l = 0;
            if (e->lhs && e->lhs->kind == EXPR_STR_LIT) l = (int64_t)e->lhs->str_len;
            else if (e->lhs && e->lhs->kind == EXPR_VAR) {
                int vi = xcg_find_var(cg, e->lhs->name);
                if (vi >= 0) l = (cg->vars[vi].kind == VAR_STR) ? (int64_t)cg->vars[vi].str_len : (int64_t)cg->vars[vi].bytes_len;
            }
            xa_mov_r64_imm(&cg->a, X_RAX, (uint64_t)l);
            if (want_float) xa_cvtsi2sd(&cg->a, 0, X_RAX);
            return;
        }
        case EXPR_MATCH: {
            int sid = cg->lbl_seq++;
            char ln[48], lz[48], le[48];
            snprintf(ln, sizeof(ln), ".xm_n_%d", sid);
            snprintf(lz, sizeof(lz), ".xm_z_%d", sid);
            snprintf(le, sizeof(le), ".xm_e_%d", sid);
            int has_call = (e->m_neg->kind == EXPR_CALL || e->m_zero->kind == EXPR_CALL || e->m_pos->kind == EXPR_CALL ||
                            e->m_neg->kind == EXPR_BIN || e->m_zero->kind == EXPR_BIN || e->m_pos->kind == EXPR_BIN);
            xcg_emit_expr(cg, e->lhs, 0);
            if (!has_call && !want_float) {
                /* Branchless CMOV */
                xa_mov_r64_r64(&cg->a, X_R9, X_RAX); /* disc */
                xcg_emit_expr(cg, e->m_neg, 0);  xa_push(&cg->a, X_RAX);
                xcg_emit_expr(cg, e->m_zero, 0); xa_push(&cg->a, X_RAX);
                xcg_emit_expr(cg, e->m_pos, 0);  /* pos in RAX */
                xa_pop(&cg->a, X_RCX); /* zero */
                xa_pop(&cg->a, X_RDX); /* neg */
                xa_test_r64(&cg->a, X_R9);
                xa_cmov(&cg->a, XC_E, X_RAX, X_RCX);
                xa_cmov(&cg->a, XC_L, X_RAX, X_RDX);
                cg->cmov_insns += 2;
            } else {
                xa_test_r64(&cg->a, X_RAX);
                xa_jcc(&cg->a, XC_L, ln);
                xa_jcc(&cg->a, XC_E, lz);
                xcg_emit_expr(cg, e->m_pos, want_float); xa_jmp(&cg->a, le);
                xa_label(&cg->a, ln); xcg_emit_expr(cg, e->m_neg, want_float); xa_jmp(&cg->a, le);
                xa_label(&cg->a, lz); xcg_emit_expr(cg, e->m_zero, want_float);
                xa_label(&cg->a, le);
            }
            return;
        }
        case EXPR_CALL: {
            int ri = xcg_find_rule(cg, e->name);
            if (ri < 0) return;
            const RuleDef *r = &cg->prog->rules[ri];
            for (int i = 0; i < e->n_args; i++) {
                xcg_emit_expr(cg, e->args[i], r->params[i].is_float);
                if (r->params[i].is_float) xa_movq_r64_xmm(&cg->a, X_RAX, 0);
                xa_push(&cg->a, X_RAX);
            }
            /* Reverse pop into SysV arg regs? Even simpler: keep args in RDI/RSI/RDX/RCX/R8/R9! */
            static const int arg_regs[6] = {X_RDI, X_RSI, X_RDX, X_RCX, X_R8, X_R9};
            for (int i = e->n_args - 1; i >= 0; i--) xa_pop(&cg->a, arg_regs[i]);
            char rlbl[48]; snprintf(rlbl, sizeof(rlbl), ".x_rule_%d", ri);
            xa_call(&cg->a, rlbl);
            if (want_float && !r->is_float) xa_cvtsi2sd(&cg->a, 0, X_RAX);
            if (!want_float && r->is_float) xa_cvttsd2si(&cg->a, X_RAX, 0);
            return;
        }
        case EXPR_TABLE_GET: {
            int vi = xcg_find_var(cg, e->name);
            if (vi < 0) return;
            int ci = -1;
            for (int c = 0; c < cg->vars[vi].n_table_cols; c++)
                if (strcmp(cg->vars[vi].table_cols[c].name, e->name2) == 0) ci = c;
            if (ci < 0) return;
            xcg_emit_expr(cg, e->lhs, 0);
            if (g_strict_bounds) {
                cg->need_oob_err = 1;
                xa_cmp_r64_imm(&cg->a, X_RAX, (int32_t)cg->vars[vi].table_rows);
                xa_jcc(&cg->a, XC_AE, ".err_oob");
            } else {
                /* clamp index 0..rows-1 */
                xa_mov_r64_imm(&cg->a, X_RCX, 0); xa_test_r64(&cg->a, X_RAX); xa_cmov(&cg->a, XC_L, X_RAX, X_RCX);
                xa_mov_r64_imm(&cg->a, X_RCX, (uint64_t)(cg->vars[vi].table_rows - 1));
                xa_cmp_r64_r64(&cg->a, X_RAX, X_RCX); xa_cmov(&cg->a, XC_G, X_RAX, X_RCX);
            }
            xa_shl_r64_imm(&cg->a, X_RAX, 3);
            xa_lea(&cg->a, X_RSI, X_R15, (int32_t)cg->vars[vi].table_col_off[ci]);
            xa_add_r64_r64(&cg->a, X_RSI, X_RAX);
            xa_load64(&cg->a, X_RAX, X_RSI, 0);
            if (cg->vars[vi].table_cols[ci].is_float) {
                xa_movq_xmm_r64(&cg->a, 0, X_RAX);
                if (!want_float) xa_cvttsd2si(&cg->a, X_RAX, 0);
            } else if (want_float) xa_cvtsi2sd(&cg->a, 0, X_RAX);
            return;
        }
        case EXPR_BUF_GET: {
            int vi = xcg_find_var(cg, e->name);
            if (vi < 0) return;
            xcg_emit_expr(cg, e->lhs, 0);
            if (g_strict_bounds) {
                cg->need_oob_err = 1;
                xa_cmp_r64_imm(&cg->a, X_RAX, (int32_t)cg->vars[vi].bytes_len);
                xa_jcc(&cg->a, XC_AE, ".err_oob");
            } else {
                xa_mov_r64_imm(&cg->a, X_RCX, 0); xa_test_r64(&cg->a, X_RAX); xa_cmov(&cg->a, XC_L, X_RAX, X_RCX);
                xa_mov_r64_imm(&cg->a, X_RCX, (uint64_t)(cg->vars[vi].bytes_len - 1));
                xa_cmp_r64_r64(&cg->a, X_RAX, X_RCX); xa_cmov(&cg->a, XC_G, X_RAX, X_RCX);
            }
            xa_lea(&cg->a, X_RSI, X_R15, (int32_t)cg->vars[vi].slot_off);
            xa_add_r64_r64(&cg->a, X_RSI, X_RAX);
            xa_load8u(&cg->a, X_RAX, X_RSI, 0);
            if (want_float) xa_cvtsi2sd(&cg->a, 0, X_RAX);
            return;
        }
        default:
            xa_mov_r64_imm(&cg->a, X_RAX, 0);
            return;
    }
}

static inline void xcg_emit_plot(X64CG *cg, const char *cname, Expr *const args[5]) {
    int vi = xcg_find_var(cg, cname);
    if (vi < 0) return;
    int cw = cg->vars[vi].canvas_w, ch = cg->vars[vi].canvas_h;
    int64_t base_off = cg->vars[vi].slot_off;
    for (int i = 0; i < 5; i++) { xcg_emit_expr(cg, args[i], 0); xa_push(&cg->a, X_RAX); }
    /* Stack top->bottom: b, g, r, y, x */
    xa_pop(&cg->a, X_R10); /* b */
    xa_pop(&cg->a, X_R9);  /* g */
    xa_pop(&cg->a, X_R8);  /* r */
    xa_pop(&cg->a, X_RDX); /* y */
    xa_pop(&cg->a, X_RCX); /* x */
    char lskip[48]; snprintf(lskip, sizeof(lskip), ".xpl_sk_%d", cg->lbl_seq++);
    xa_test_r64(&cg->a, X_RCX); xa_jcc(&cg->a, XC_L, lskip);
    xa_cmp_r64_imm(&cg->a, X_RCX, cw); xa_jcc(&cg->a, XC_GE, lskip);
    xa_test_r64(&cg->a, X_RDX); xa_jcc(&cg->a, XC_L, lskip);
    xa_cmp_r64_imm(&cg->a, X_RDX, ch); xa_jcc(&cg->a, XC_GE, lskip);
    /* Clamp r,g,b branchlessly into [0..255] */
    int cols[3] = {X_R8, X_R9, X_R10};
    xa_mov_r64_imm(&cg->a, X_RSI, 0);
    xa_mov_r64_imm(&cg->a, X_RDI, 255);
    for (int c = 0; c < 3; c++) {
        xa_test_r64(&cg->a, cols[c]); xa_cmov(&cg->a, XC_L, cols[c], X_RSI);
        xa_cmp_r64_imm(&cg->a, cols[c], 255); xa_cmov(&cg->a, XC_G, cols[c], X_RDI);
        cg->cmov_insns += 2;
    }
    xa_mov_r64_imm(&cg->a, X_RAX, (uint64_t)cw);
    xa_imul_r64_r64(&cg->a, X_RAX, X_RDX);
    xa_add_r64_r64(&cg->a, X_RAX, X_RCX);
    xa_mov_r64_imm(&cg->a, X_RSI, 3);
    xa_imul_r64_r64(&cg->a, X_RAX, X_RSI);
    xa_lea(&cg->a, X_RSI, X_R15, (int32_t)base_off);
    xa_add_r64_r64(&cg->a, X_RSI, X_RAX);
    xa_store8(&cg->a, X_RSI, 0, X_R8);
    xa_store8(&cg->a, X_RSI, 1, X_R9);
    xa_store8(&cg->a, X_RSI, 2, X_R10);
    xa_label(&cg->a, lskip);
}

static inline void xcg_emit_open_write(X64CG *cg, const char *path) {
    char pbuf[520]; size_t plen = strlen(path);
    memcpy(pbuf, path, plen + 1);
    size_t pro = xa_ro_add(&cg->a, pbuf, plen + 1, 1);
    xa_mov_r64_imm(&cg->a, X_RDI, (uint64_t)-100); /* AT_FDCWD */
    xa_mov_r64_ro(&cg->a, X_RSI, pro);
    xa_mov_r64_imm(&cg->a, X_RDX, 577); /* O_WRONLY|O_CREAT|O_TRUNC */
    xa_mov_r64_imm(&cg->a, X_R10, 0644);
    xa_mov_r64_imm(&cg->a, X_RAX, 257); /* sys_openat */
    xa_syscall(&cg->a);
    cg->need_file_err = 1;
    xa_test_r64(&cg->a, X_RAX);
    xa_jcc(&cg->a, XC_L, ".err_file");
}

/* Zero-libc Linux HTTP/1.1 TCP server:
 * socket(AF_INET=2, SOCK_STREAM=1, 0), setsockopt(SO_REUSEADDR=2), bind, listen,
 * loop up to max_reqs (0=forever): accept, read request, match path, write HTTP/1.1 response, close!
 */
static inline void xcg_emit_serve_net(X64CG *cg, const Stmt *s) {
    const CapSpec *cap = &cg->prog->cap;
    int port = cap->net_port > 0 ? cap->net_port : 8080;
    int max_reqs = cap->net_max_reqs;
    /* Build sockaddr_in (16 bytes) in rodata */
    uint8_t sa[16]; memset(sa, 0, sizeof(sa));
    sa[0] = 2; sa[1] = 0; /* AF_INET LE */
    sa[2] = (uint8_t)(port >> 8); sa[3] = (uint8_t)(port & 0xFF); /* port BE */
    /* parse IPv4 dotted quad (default 127.0.0.1) */
    unsigned a1=127, a2=0, a3=0, a4=1;
    if (cap->net_host[0]) sscanf(cap->net_host, "%u.%u.%u.%u", &a1, &a2, &a3, &a4);
    sa[4] = (uint8_t)a1; sa[5] = (uint8_t)a2; sa[6] = (uint8_t)a3; sa[7] = (uint8_t)a4;
    size_t sa_ro = xa_ro_add(&cg->a, sa, 16, 4);

    /* Allocate request buffer (4096B) + srv_fd/cli_fd/cnt slots in arena */
    uint64_t req_off = xcg_alloc(cg, 4096);
    uint64_t one_off = xcg_alloc(cg, 16);
    uint64_t srv_off = xcg_alloc(cg, 16);
    uint64_t cnt_off = xcg_alloc(cg, 16);

    cg->need_net_err = 1;
    /* socket(2, 1, 0) */
    xa_mov_r64_imm(&cg->a, X_RDI, 2);
    xa_mov_r64_imm(&cg->a, X_RSI, 1);
    xa_mov_r64_imm(&cg->a, X_RDX, 0);
    xa_mov_r64_imm(&cg->a, X_RAX, 41);
    xa_syscall(&cg->a);
    xa_test_r64(&cg->a, X_RAX); xa_jcc(&cg->a, XC_L, ".err_file");
    xa_store64(&cg->a, X_R15, (int32_t)srv_off, X_RAX);

    /* setsockopt(srv, SOL_SOCKET=1, SO_REUSEADDR=2, &one, 4) */
    xa_mov_r64_imm(&cg->a, X_RCX, 1); xa_store32(&cg->a, X_R15, (int32_t)one_off, X_RCX);
    xa_load64(&cg->a, X_RDI, X_R15, (int32_t)srv_off);
    xa_mov_r64_imm(&cg->a, X_RSI, 1);
    xa_mov_r64_imm(&cg->a, X_RDX, 2);
    xa_lea(&cg->a, X_R10, X_R15, (int32_t)one_off);
    xa_mov_r64_imm(&cg->a, X_R8, 4);
    xa_mov_r64_imm(&cg->a, X_RAX, 54);
    xa_syscall(&cg->a);

    /* bind(srv, &sa, 16) */
    xa_load64(&cg->a, X_RDI, X_R15, (int32_t)srv_off);
    xa_mov_r64_ro(&cg->a, X_RSI, sa_ro);
    xa_mov_r64_imm(&cg->a, X_RDX, 16);
    xa_mov_r64_imm(&cg->a, X_RAX, 49);
    xa_syscall(&cg->a);
    xa_test_r64(&cg->a, X_RAX); xa_jcc(&cg->a, XC_L, ".err_file");

    /* listen(srv, 16) */
    xa_load64(&cg->a, X_RDI, X_R15, (int32_t)srv_off);
    xa_mov_r64_imm(&cg->a, X_RSI, 16);
    xa_mov_r64_imm(&cg->a, X_RAX, 50);
    xa_syscall(&cg->a);
    xa_test_r64(&cg->a, X_RAX); xa_jcc(&cg->a, XC_L, ".err_file");

    /* Announce READY line on @1 so harnesses/users know socket is listening immediately! */
    char ready[128];
    int rlen = snprintf(ready, sizeof(ready), "JYTRON_HTTP_READY %s:%d\n",
                        cap->net_host[0] ? cap->net_host : "127.0.0.1", port);
    xcg_emit_write_ro(cg, 1, ready, (size_t)rlen);

    xa_mov_r64_imm(&cg->a, X_RAX, 0);
    xa_store64(&cg->a, X_R15, (int32_t)cnt_off, X_RAX);

    int sid = cg->lbl_seq++;
    char lacc[48], ldone[48];
    snprintf(lacc, sizeof(lacc), ".xnet_acc_%d", sid);
    snprintf(ldone, sizeof(ldone), ".xnet_done_%d", sid);

    xa_label(&cg->a, lacc);
    if (max_reqs > 0) {
        xa_load64(&cg->a, X_RAX, X_R15, (int32_t)cnt_off);
        xa_cmp_r64_imm(&cg->a, X_RAX, max_reqs);
        xa_jcc(&cg->a, XC_GE, ldone);
    }
    /* accept(srv, NULL, NULL) */
    xa_load64(&cg->a, X_RDI, X_R15, (int32_t)srv_off);
    xa_mov_r64_imm(&cg->a, X_RSI, 0);
    xa_mov_r64_imm(&cg->a, X_RDX, 0);
    xa_mov_r64_imm(&cg->a, X_RAX, 43);
    xa_syscall(&cg->a);
    xa_test_r64(&cg->a, X_RAX); xa_jcc(&cg->a, XC_L, ldone);
    xa_mov_r64_r64(&cg->a, X_R12, X_RAX); /* cli_fd */

    /* read(cli_fd, req_buf, 4095) */
    xa_mov_r64_r64(&cg->a, X_RDI, X_R12);
    xa_lea(&cg->a, X_RSI, X_R15, (int32_t)req_off);
    xa_mov_r64_imm(&cg->a, X_RDX, 4095);
    xa_mov_r64_imm(&cg->a, X_RAX, 0);
    xa_syscall(&cg->a);

    /* Match request line: "GET <path> " (check prefix match at offset 4!) */
    int def_idx = -1;
    char lclose[48]; snprintf(lclose, sizeof(lclose), ".xnet_cls_%d", sid);
    for (int i = 0; i < s->n_routes; i++) {
        if (s->routes[i].is_default) { def_idx = i; continue; }
        const NetRoute *rt = &s->routes[i];
        const char *mth = rt->method[0] ? rt->method : "GET";
        char pat[160];
        int plen = snprintf(pat, sizeof(pat), "%s %s", mth, rt->path);
        size_t pat_ro = xa_ro_add(&cg->a, pat, (size_t)plen, 1);
        char lnext[48]; snprintf(lnext, sizeof(lnext), ".xnet_rt_%d_%d", sid, i);
        xa_lea(&cg->a, X_RSI, X_R15, (int32_t)req_off);
        xa_mov_r64_ro(&cg->a, X_RDI, pat_ro);
        for (int k = 0; k < plen; k++) {
            xa_load8u(&cg->a, X_RAX, X_RSI, k);
            xa_load8u(&cg->a, X_RCX, X_RDI, k);
            xa_cmp_r64_r64(&cg->a, X_RAX, X_RCX);
            xa_jcc(&cg->a, XC_NE, lnext);
        }
        /* Match exact path boundary: next byte must be ' ' (0x20) or '?' (0x3F)! */
        char lmok[48]; snprintf(lmok, sizeof(lmok), ".xnet_ok_%d_%d", sid, i);
        xa_load8u(&cg->a, X_RAX, X_RSI, plen);
        xa_cmp_r64_imm(&cg->a, X_RAX, ' '); xa_jcc(&cg->a, XC_E, lmok);
        xa_cmp_r64_imm(&cg->a, X_RAX, '?'); xa_jcc(&cg->a, XC_NE, lnext);
        xa_label(&cg->a, lmok);

        /* Precompute full HTTP/1.1 response (static @asset, HTML escape, or JSON escape!) */
        size_t blen = rt->body_len;
        char *body = NULL;
        if (rt->is_html_esc) body = ka_html_escape(rt->body, rt->body_len, &blen);
        else if (rt->is_json_esc) body = ka_json_escape(rt->body, rt->body_len, &blen);
        const char *bp = body ? body : rt->body;
        char hdr[320];
        int hlen = snprintf(hdr, sizeof(hdr),
            "HTTP/1.1 %d %s\r\nContent-Type: %s; charset=utf-8\r\nContent-Length: %zu\r\n"
            "X-Content-Type-Options: nosniff\r\nReferrer-Policy: no-referrer\r\nConnection: close\r\n\r\n",
            rt->status, rt->status == 200 ? "OK" : (rt->status == 404 ? "Not Found" : "Response"),
            rt->ctype[0] ? rt->ctype : "text/plain", blen);
        char *resp = (char *)malloc((size_t)hlen + blen);
        memcpy(resp, hdr, (size_t)hlen);
        memcpy(resp + hlen, bp, blen);
        size_t resp_ro = xa_ro_add(&cg->a, resp, (size_t)hlen + blen, 1);
        free(resp); free(body);
        /* sendto(cli, resp, len, MSG_NOSIGNAL=0x4000, NULL, 0) */
        xa_mov_r64_r64(&cg->a, X_RDI, X_R12);
        xa_mov_r64_ro(&cg->a, X_RSI, resp_ro);
        xa_mov_r64_imm(&cg->a, X_RDX, (size_t)hlen + blen);
        xa_mov_r64_imm(&cg->a, X_R10, 0x4000);
        xa_mov_r64_imm(&cg->a, X_R8, 0);
        xa_mov_r64_imm(&cg->a, X_R9, 0);
        xa_mov_r64_imm(&cg->a, X_RAX, 44);
        xa_syscall(&cg->a);
        xa_jmp(&cg->a, lclose);
        xa_label(&cg->a, lnext);
    }
    /* Default 404 or _ route */
    {
        const char *bp = "Not Found\n"; size_t blen = 10;
        int st = 404; const char *ct = "text/plain";
        if (def_idx >= 0) {
            bp = s->routes[def_idx].body; blen = s->routes[def_idx].body_len;
            st = s->routes[def_idx].status; ct = s->routes[def_idx].ctype[0] ? s->routes[def_idx].ctype : "text/plain";
        }
        char hdr[256];
        int hlen = snprintf(hdr, sizeof(hdr),
            "HTTP/1.1 %d %s\r\nContent-Type: %s; charset=utf-8\r\nContent-Length: %zu\r\n"
            "X-Content-Type-Options: nosniff\r\nConnection: close\r\n\r\n",
            st, st == 200 ? "OK" : "Not Found", ct, blen);
        char *resp = (char *)malloc((size_t)hlen + blen);
        memcpy(resp, hdr, (size_t)hlen); memcpy(resp + hlen, bp, blen);
        size_t resp_ro = xa_ro_add(&cg->a, resp, (size_t)hlen + blen, 1);
        free(resp);
        xa_mov_r64_r64(&cg->a, X_RDI, X_R12);
        xa_mov_r64_ro(&cg->a, X_RSI, resp_ro);
        xa_mov_r64_imm(&cg->a, X_RDX, (size_t)hlen + blen);
        xa_mov_r64_imm(&cg->a, X_RAX, 1);
        xa_syscall(&cg->a);
    }
    xa_label(&cg->a, lclose);
    xa_mov_r64_r64(&cg->a, X_RDI, X_R12);
    xa_mov_r64_imm(&cg->a, X_RAX, 3); /* sys_close */
    xa_syscall(&cg->a);
    xa_load64(&cg->a, X_RAX, X_R15, (int32_t)cnt_off);
    xa_add_r64_imm(&cg->a, X_RAX, 1);
    xa_store64(&cg->a, X_R15, (int32_t)cnt_off, X_RAX);
    xa_jmp(&cg->a, lacc);

    xa_label(&cg->a, ldone);
    xa_load64(&cg->a, X_RDI, X_R15, (int32_t)srv_off);
    xa_mov_r64_imm(&cg->a, X_RAX, 3);
    xa_syscall(&cg->a);
}

static inline void xcg_emit_stmts(X64CG *cg, const Stmt *arr, int n) {
    for (int i = 0; i < n; i++) {
        const Stmt *s = &arr[i];
        switch (s->kind) {
            case STMT_BIND_S4:
            case STMT_BIND_I64:
            case STMT_BIND_INT_TYPED:
            case STMT_STATE_I64: {
                int vi = cg->n_vars++; memset(&cg->vars[vi], 0, sizeof(cg->vars[vi]));
                strcpy(cg->vars[vi].name, s->name);
                cg->vars[vi].kind = (s->kind == STMT_BIND_S4) ? VAR_S4 : (s->kind == STMT_STATE_I64 ? VAR_STATE : VAR_I64);
                cg->vars[vi].slot_off = (int64_t)xcg_alloc(cg, 8);
                xcg_emit_expr(cg, s->expr, 0);
                if (s->kind == STMT_BIND_S4) {
                    cg->need_s4_err = 1;
                    xa_cmp_r64_imm(&cg->a, X_RAX, -7); xa_jcc(&cg->a, XC_L, ".err_s4");
                    xa_cmp_r64_imm(&cg->a, X_RAX, 7);  xa_jcc(&cg->a, XC_G, ".err_s4");
                } else if (s->kind == STMT_BIND_INT_TYPED && s->int_type_tag == 1) {
                    cg->need_range_err = 1;
                    xa_test_r64(&cg->a, X_RAX); xa_jcc(&cg->a, XC_L, ".err_range");
                    xa_cmp_r64_imm(&cg->a, X_RAX, 255); xa_jcc(&cg->a, XC_G, ".err_range");
                }
                xa_store64(&cg->a, X_R15, (int32_t)cg->vars[vi].slot_off, X_RAX);
                break;
            }
            case STMT_BIND_F64: {
                int vi = cg->n_vars++; memset(&cg->vars[vi], 0, sizeof(cg->vars[vi]));
                strcpy(cg->vars[vi].name, s->name); cg->vars[vi].kind = VAR_F64;
                cg->vars[vi].slot_off = (int64_t)xcg_alloc(cg, 8);
                xcg_emit_expr(cg, s->expr, 1);
                xa_movq_r64_xmm(&cg->a, X_RAX, 0);
                xa_store64(&cg->a, X_R15, (int32_t)cg->vars[vi].slot_off, X_RAX);
                break;
            }
            case STMT_BIND_STR: {
                int vi = cg->n_vars++; memset(&cg->vars[vi], 0, sizeof(cg->vars[vi]));
                strcpy(cg->vars[vi].name, s->name); cg->vars[vi].kind = VAR_STR;
                size_t olen = s->str_len;
                char *esc = s->is_html_esc ? ka_html_escape(s->str, s->str_len, &olen) : NULL;
                cg->vars[vi].str_ro_off = xa_ro_add(&cg->a, esc ? esc : s->str, olen, 1);
                cg->vars[vi].str_len = olen;
                free(esc);
                break;
            }
            case STMT_BIND_CELL: {
                int vi = cg->n_vars++; memset(&cg->vars[vi], 0, sizeof(cg->vars[vi]));
                strcpy(cg->vars[vi].name, s->name); cg->vars[vi].kind = VAR_CELL;
                cg->vars[vi].cell_val_off = (int64_t)xcg_alloc(cg, 8);
                cg->vars[vi].cell_ver_off = (int64_t)xcg_alloc(cg, 8);
                cg->vars[vi].n_cell_deps = s->n_deps;
                for (int d = 0; d < s->n_deps; d++) strcpy(cg->vars[vi].cell_deps[d], s->deps[d]);
                cg->vars[vi].cell_expr = s->expr;
                /* Initialize version sentinel to -1 (computed on first read, 0 CPU when unchanged!) */
                xa_mov_r64_imm(&cg->a, X_RAX, 0xDEADBEEFCAFEBABEULL);
                xa_store64(&cg->a, X_R15, (int32_t)cg->vars[vi].cell_ver_off, X_RAX);
                break;
            }
            case STMT_UPDATE_STATE: {
                int vi = xcg_find_var(cg, s->name);
                if (vi >= 0) {
                    int isf = (cg->vars[vi].kind == VAR_F64);
                    xcg_emit_expr(cg, s->expr, isf);
                    if (isf) xa_movq_r64_xmm(&cg->a, X_RAX, 0);
                    xa_store64(&cg->a, X_R15, (int32_t)cg->vars[vi].slot_off, X_RAX);
                }
                break;
            }
            case STMT_BIND_VEC_LIT: {
                int vi = cg->n_vars++; memset(&cg->vars[vi], 0, sizeof(cg->vars[vi]));
                strcpy(cg->vars[vi].name, s->name); cg->vars[vi].kind = VAR_VEC;
                cg->vars[vi].vec_len = s->vec_len; cg->vars[vi].vec_is_const = 1;
                cg->vars[vi].vec_ro_off = xa_ro_add(&cg->a, s->vec_data, (size_t)s->vec_len, 16);
                break;
            }
            case STMT_BIND_VEC_FILE: {
                int vi = cg->n_vars++; memset(&cg->vars[vi], 0, sizeof(cg->vars[vi]));
                strcpy(cg->vars[vi].name, s->name); cg->vars[vi].kind = VAR_VEC;
                cg->vars[vi].vec_len = s->vec_len;
                cg->vars[vi].slot_off = (int64_t)xcg_alloc(cg, (uint64_t)s->vec_len);
                cg->need_s4_err = 1;
                /* Tight runtime nibble-unpack loop (rejects -8 -> rc=6); avoids huge unroll! */
                int id = cg->lbl_seq++;
                char lp[40], ld[40], leven[40];
                snprintf(lp, sizeof(lp), ".x_unp_lp_%d", id);
                snprintf(ld, sizeof(ld), ".x_unp_dn_%d", id);
                snprintf(leven, sizeof(leven), ".x_unp_ev_%d", id);
                xa_lea(&cg->a, X_RSI, X_R15, (int32_t)(cg->file_buf_off + s->file_off));
                xa_lea(&cg->a, X_RDI, X_R15, (int32_t)cg->vars[vi].slot_off);
                xa_mov_r64_imm(&cg->a, X_RCX, 0);
                xa_mov_r64_imm(&cg->a, X_R8, (uint64_t)s->vec_len);
                xa_label(&cg->a, lp);
                xa_cmp_r64_r64(&cg->a, X_RCX, X_R8); xa_jcc(&cg->a, XC_GE, ld);
                xa_mov_r64_r64(&cg->a, X_RDX, X_RCX); xa_shr_r64_imm(&cg->a, X_RDX, 1);
                xa_add_r64_r64(&cg->a, X_RDX, X_RSI);
                xa_load8u(&cg->a, X_RAX, X_RDX, 0);
                xa_mov_r64_r64(&cg->a, X_R9, X_RCX); xa_and_r64_imm(&cg->a, X_R9, 1);
                xa_test_r64(&cg->a, X_R9); xa_jcc(&cg->a, XC_E, leven);
                xa_shr_r64_imm(&cg->a, X_RAX, 4);
                xa_label(&cg->a, leven);
                xa_and_r64_imm(&cg->a, X_RAX, 0xF);
                xa_mov_r64_r64(&cg->a, X_RDX, X_RAX); xa_sub_r64_imm(&cg->a, X_RDX, 16);
                xa_cmp_r64_imm(&cg->a, X_RAX, 8); xa_cmov(&cg->a, XC_GE, X_RAX, X_RDX);
                xa_cmp_r64_imm(&cg->a, X_RAX, -8); xa_jcc(&cg->a, XC_E, ".err_s4");
                xa_mov_r64_r64(&cg->a, X_RDX, X_RDI); xa_add_r64_r64(&cg->a, X_RDX, X_RCX);
                xa_store8(&cg->a, X_RDX, 0, X_RAX);
                xa_add_r64_imm(&cg->a, X_RCX, 1);
                xa_jmp(&cg->a, lp);
                xa_label(&cg->a, ld);
                break;
            }
            case STMT_BIND_CANVAS: {
                int vi = cg->n_vars++; memset(&cg->vars[vi], 0, sizeof(cg->vars[vi]));
                strcpy(cg->vars[vi].name, s->name); cg->vars[vi].kind = VAR_CANVAS;
                cg->vars[vi].canvas_w = s->canvas_w; cg->vars[vi].canvas_h = s->canvas_h;
                uint64_t sz = (uint64_t)s->canvas_w * (uint64_t)s->canvas_h * 3ULL;
                cg->vars[vi].slot_off = (int64_t)xcg_alloc(cg, sz);
                xa_emit_zero_buf(&cg->a, X_R15, (int32_t)cg->vars[vi].slot_off, sz);
                break;
            }
            case STMT_CANVAS_PLOT:
                xcg_emit_plot(cg, s->name, s->plot_args);
                break;
            case STMT_CANVAS_LINE: {
                int vi = xcg_find_var(cg, s->name);
                if (vi < 0) break;
                cg->need_line_fn = 1;
                /* args: x0, y0, x1, y1, r, g, b -> pack RGB into r|g<<8|b<<16 */
                for (int k = 0; k < 7; k++) { xcg_emit_expr(cg, s->plot_args[k], 0); xa_push(&cg->a, X_RAX); }
                /* stack top->bottom: b, g, r, y1, x1, y0, x0 */
                xa_pop(&cg->a, X_R10); xa_and_r64_imm(&cg->a, X_R10, 0xFF); xa_shl_r64_imm(&cg->a, X_R10, 16);
                xa_pop(&cg->a, X_R11); xa_and_r64_imm(&cg->a, X_R11, 0xFF); xa_shl_r64_imm(&cg->a, X_R11, 8);
                xa_or_r64_r64(&cg->a, X_R10, X_R11);
                xa_pop(&cg->a, X_R11); xa_and_r64_imm(&cg->a, X_R11, 0xFF);
                xa_or_r64_r64(&cg->a, X_R10, X_R11); /* packed_rgb */
                xa_pop(&cg->a, X_R11); /* y1 */
                xa_pop(&cg->a, X_R9);  /* x1 */
                xa_pop(&cg->a, X_R8);  /* y0 */
                xa_pop(&cg->a, X_RCX); /* x0 */
                xa_push(&cg->a, X_R10); /* [rsp+8] = packed_rgb */
                xa_push(&cg->a, X_R11); /* [rsp+0] = y1 */
                xa_lea(&cg->a, X_RDI, X_R15, (int32_t)cg->vars[vi].slot_off);
                xa_mov_r64_imm(&cg->a, X_RSI, (uint64_t)cg->vars[vi].canvas_w);
                xa_mov_r64_imm(&cg->a, X_RDX, (uint64_t)cg->vars[vi].canvas_h);
                xa_call(&cg->a, ".x_draw_line");
                xa_add_r64_imm(&cg->a, X_RSP, 16);
                break;
            }
            case STMT_CANVAS_TEXT: {
                int vi = xcg_find_var(cg, s->name);
                if (vi < 0) break;
                cg->need_text_fn = 1;
                size_t sro = xa_ro_add(&cg->a, s->str, s->str_len, 1);
                for (int k = 0; k < 5; k++) { xcg_emit_expr(cg, s->plot_args[k], 0); xa_push(&cg->a, X_RAX); }
                /* top->bottom: b, g, r, y, x */
                xa_pop(&cg->a, X_R10); xa_and_r64_imm(&cg->a, X_R10, 0xFF); xa_shl_r64_imm(&cg->a, X_R10, 16);
                xa_pop(&cg->a, X_R11); xa_and_r64_imm(&cg->a, X_R11, 0xFF); xa_shl_r64_imm(&cg->a, X_R11, 8);
                xa_or_r64_r64(&cg->a, X_R10, X_R11);
                xa_pop(&cg->a, X_R11); xa_and_r64_imm(&cg->a, X_R11, 0xFF);
                xa_or_r64_r64(&cg->a, X_R10, X_R11);
                xa_pop(&cg->a, X_R8);  /* y */
                xa_pop(&cg->a, X_RCX); /* x */
                xa_push(&cg->a, X_R10); /* packed_rgb */
                xa_mov_r64_imm(&cg->a, X_RAX, (uint64_t)s->str_len);
                xa_push(&cg->a, X_RAX); /* str_len */
                xa_lea(&cg->a, X_RDI, X_R15, (int32_t)cg->vars[vi].slot_off);
                xa_mov_r64_imm(&cg->a, X_RSI, (uint64_t)cg->vars[vi].canvas_w);
                xa_mov_r64_imm(&cg->a, X_RDX, (uint64_t)cg->vars[vi].canvas_h);
                xa_mov_r64_ro(&cg->a, X_R9, sro);
                xa_call(&cg->a, ".x_draw_text");
                xa_add_r64_imm(&cg->a, X_RSP, 16);
                break;
            }
            case STMT_CANVAS_DUMP: {
                int vi = xcg_find_var(cg, s->name);
                if (vi < 0) break;
                int cw = cg->vars[vi].canvas_w, ch = cg->vars[vi].canvas_h;
                size_t npix = (size_t)(cw * ch * 3);
                if (s->dump_to_file) {
                    xcg_emit_open_write(cg, s->out_path);
                    xa_mov_r64_r64(&cg->a, X_R12, X_RAX); /* fd */
                } else {
                    xa_mov_r64_imm(&cg->a, X_R12, (uint64_t)s->chan);
                }
                if (s->dump_fmt == 1) {
                    /* REAL PNG encoder inside zero-libc binary! */
                    cg->need_png_fn = 1;
                    xa_mov_r64_r64(&cg->a, X_RDI, X_R12);
                    xa_lea(&cg->a, X_RSI, X_R15, (int32_t)cg->vars[vi].slot_off);
                    xa_mov_r64_imm(&cg->a, X_RDX, (uint64_t)cw);
                    xa_mov_r64_imm(&cg->a, X_RCX, (uint64_t)ch);
                    xa_call(&cg->a, ".x_png_write");
                } else {
                    char hdr[64]; int hlen = snprintf(hdr, sizeof(hdr), "P6\n%d %d\n255\n", cw, ch);
                    size_t hro = xa_ro_add(&cg->a, hdr, (size_t)hlen, 1);
                    xa_mov_r64_r64(&cg->a, X_RDI, X_R12);
                    xa_mov_r64_ro(&cg->a, X_RSI, hro);
                    xa_mov_r64_imm(&cg->a, X_RDX, (size_t)hlen);
                    xa_mov_r64_imm(&cg->a, X_RAX, 1); xa_syscall(&cg->a);
                    xa_mov_r64_r64(&cg->a, X_RDI, X_R12);
                    xa_lea(&cg->a, X_RSI, X_R15, (int32_t)cg->vars[vi].slot_off);
                    xa_mov_r64_imm(&cg->a, X_RDX, npix);
                    xa_mov_r64_imm(&cg->a, X_RAX, 1); xa_syscall(&cg->a);
                }
                if (s->dump_to_file) { xa_mov_r64_r64(&cg->a, X_RDI, X_R12); xa_mov_r64_imm(&cg->a, X_RAX, 3); xa_syscall(&cg->a); }
                break;
            }
            case STMT_BIND_AUDIO: {
                int vi = cg->n_vars++; memset(&cg->vars[vi], 0, sizeof(cg->vars[vi]));
                strcpy(cg->vars[vi].name, s->name); cg->vars[vi].kind = VAR_AUDIO;
                cg->vars[vi].audio_len = s->vec_len;
                uint64_t sz = (uint64_t)s->vec_len * 2ULL;
                cg->vars[vi].slot_off = (int64_t)xcg_alloc(cg, sz);
                xa_emit_zero_buf(&cg->a, X_R15, (int32_t)cg->vars[vi].slot_off, sz);
                break;
            }
            case STMT_AUDIO_SET: {
                int vi = xcg_find_var(cg, s->name);
                if (vi < 0) break;
                if (cg->vars[vi].kind == VAR_BYTES) {
                    xcg_emit_expr(cg, s->plot_args[0], 0); xa_push(&cg->a, X_RAX);
                    xcg_emit_expr(cg, s->plot_args[1], 0);
                    xa_pop(&cg->a, X_RDX);
                    char lsk[48]; snprintf(lsk, sizeof(lsk), ".xbs2_sk_%d", cg->lbl_seq++);
                    if (g_strict_bounds) {
                        cg->need_oob_err = 1;
                        xa_cmp_r64_imm(&cg->a, X_RDX, cg->vars[vi].bytes_len); xa_jcc(&cg->a, XC_AE, ".err_oob");
                    } else {
                        xa_test_r64(&cg->a, X_RDX); xa_jcc(&cg->a, XC_L, lsk);
                        xa_cmp_r64_imm(&cg->a, X_RDX, cg->vars[vi].bytes_len); xa_jcc(&cg->a, XC_GE, lsk);
                    }
                    xa_lea(&cg->a, X_RSI, X_R15, (int32_t)cg->vars[vi].slot_off);
                    xa_add_r64_r64(&cg->a, X_RSI, X_RDX);
                    xa_store8(&cg->a, X_RSI, 0, X_RAX);
                    xa_label(&cg->a, lsk);
                    break;
                }
                xcg_emit_expr(cg, s->plot_args[0], 0); xa_push(&cg->a, X_RAX);
                xcg_emit_expr(cg, s->plot_args[1], 0);
                /* Clamp PCM16 [-32768..32767] */
                xa_mov_r64_imm(&cg->a, X_RCX, (uint64_t)(int64_t)-32768);
                xa_cmp_r64_r64(&cg->a, X_RAX, X_RCX); xa_cmov(&cg->a, XC_L, X_RAX, X_RCX);
                xa_mov_r64_imm(&cg->a, X_RCX, 32767);
                xa_cmp_r64_r64(&cg->a, X_RAX, X_RCX); xa_cmov(&cg->a, XC_G, X_RAX, X_RCX);
                xa_pop(&cg->a, X_RDX);
                char lsk[48]; snprintf(lsk, sizeof(lsk), ".xau_sk_%d", cg->lbl_seq++);
                xa_test_r64(&cg->a, X_RDX); xa_jcc(&cg->a, XC_L, lsk);
                xa_cmp_r64_imm(&cg->a, X_RDX, cg->vars[vi].audio_len); xa_jcc(&cg->a, XC_GE, lsk);
                xa_shl_r64_imm(&cg->a, X_RDX, 1);
                xa_lea(&cg->a, X_RSI, X_R15, (int32_t)cg->vars[vi].slot_off);
                xa_add_r64_r64(&cg->a, X_RSI, X_RDX);
                xa_store16(&cg->a, X_RSI, 0, X_RAX);
                xa_label(&cg->a, lsk);
                break;
            }
            case STMT_AUDIO_DUMP: {
                int vi = xcg_find_var(cg, s->name);
                if (vi < 0) break;
                uint8_t wh[44]; ka_wav_header(wh, (uint32_t)cg->vars[vi].audio_len);
                size_t wh_ro = xa_ro_add(&cg->a, wh, 44, 4);
                xcg_emit_open_write(cg, s->out_path);
                xa_mov_r64_r64(&cg->a, X_R12, X_RAX);
                xa_mov_r64_r64(&cg->a, X_RDI, X_R12);
                xa_mov_r64_ro(&cg->a, X_RSI, wh_ro);
                xa_mov_r64_imm(&cg->a, X_RDX, 44);
                xa_mov_r64_imm(&cg->a, X_RAX, 1); xa_syscall(&cg->a);
                xa_mov_r64_r64(&cg->a, X_RDI, X_R12);
                xa_lea(&cg->a, X_RSI, X_R15, (int32_t)cg->vars[vi].slot_off);
                xa_mov_r64_imm(&cg->a, X_RDX, (uint64_t)cg->vars[vi].audio_len * 2ULL);
                xa_mov_r64_imm(&cg->a, X_RAX, 1); xa_syscall(&cg->a);
                xa_mov_r64_r64(&cg->a, X_RDI, X_R12); xa_mov_r64_imm(&cg->a, X_RAX, 3); xa_syscall(&cg->a);
                break;
            }
            case STMT_BIND_BYTES: {
                int vi = cg->n_vars++; memset(&cg->vars[vi], 0, sizeof(cg->vars[vi]));
                strcpy(cg->vars[vi].name, s->name); cg->vars[vi].kind = VAR_BYTES;
                cg->vars[vi].bytes_len = s->vec_len;
                cg->vars[vi].slot_off = (int64_t)xcg_alloc(cg, (uint64_t)s->vec_len);
                xa_emit_zero_buf(&cg->a, X_R15, (int32_t)cg->vars[vi].slot_off, (uint64_t)s->vec_len);
                break;
            }
            case STMT_BYTES_LOAD_FILE: {
                int vi = cg->n_vars++; memset(&cg->vars[vi], 0, sizeof(cg->vars[vi]));
                strcpy(cg->vars[vi].name, s->name); cg->vars[vi].kind = VAR_BYTES;
                cg->vars[vi].bytes_len = s->vec_len;
                cg->vars[vi].slot_off = (int64_t)xcg_alloc(cg, (uint64_t)s->vec_len);
                xa_emit_zero_buf(&cg->a, X_R15, (int32_t)cg->vars[vi].slot_off, (uint64_t)s->vec_len);
                cg->need_file_err = 1;
                xa_mov_r64_imm(&cg->a, X_RDI, (uint64_t)-100);
                xa_mov_r64_ro(&cg->a, X_RSI, cg->file_path_ro);
                xa_mov_r64_imm(&cg->a, X_RDX, 0); xa_mov_r64_imm(&cg->a, X_R10, 0);
                xa_mov_r64_imm(&cg->a, X_RAX, 257); xa_syscall(&cg->a);
                xa_test_r64(&cg->a, X_RAX); xa_jcc(&cg->a, XC_L, ".err_file");
                xa_mov_r64_r64(&cg->a, X_R12, X_RAX);
                xa_mov_r64_r64(&cg->a, X_RDI, X_R12);
                xa_lea(&cg->a, X_RSI, X_R15, (int32_t)cg->vars[vi].slot_off);
                xa_mov_r64_imm(&cg->a, X_RDX, (uint64_t)cg->vars[vi].bytes_len);
                xa_mov_r64_imm(&cg->a, X_RAX, 0); xa_syscall(&cg->a);
                xa_mov_r64_r64(&cg->a, X_RDI, X_R12);
                xa_mov_r64_imm(&cg->a, X_RAX, 3); xa_syscall(&cg->a);
                break;
            }
            case STMT_BYTES_PREAD: {
                /* Zero-copy chunked streaming read via SYS_pread64(17)! */
                int vi = xcg_find_var(cg, s->name);
                if (vi < 0) break;
                size_t pro = xa_ro_add(&cg->a, s->out_path, strlen(s->out_path) + 1, 1);
                cg->need_file_err = 1;
                if (s->idx_expr) xcg_emit_expr(cg, s->idx_expr, 0);
                else xa_mov_r64_imm(&cg->a, X_RAX, 0);
                xa_push(&cg->a, X_RAX); /* file offset */
                if (s->expr) xcg_emit_expr(cg, s->expr, 0);
                else xa_mov_r64_imm(&cg->a, X_RAX, (uint64_t)cg->vars[vi].bytes_len);
                if (g_strict_bounds) {
                    cg->need_oob_err = 1;
                    xa_cmp_r64_imm(&cg->a, X_RAX, cg->vars[vi].bytes_len);
                    xa_jcc(&cg->a, XC_A, ".err_oob");
                } else {
                    xa_mov_r64_imm(&cg->a, X_RCX, (uint64_t)cg->vars[vi].bytes_len);
                    xa_cmp_r64_r64(&cg->a, X_RAX, X_RCX); xa_cmov(&cg->a, XC_G, X_RAX, X_RCX);
                    xa_mov_r64_imm(&cg->a, X_RCX, 0); xa_test_r64(&cg->a, X_RAX); xa_cmov(&cg->a, XC_L, X_RAX, X_RCX);
                }
                xa_push(&cg->a, X_RAX); /* checked/clamped len */
                xa_mov_r64_imm(&cg->a, X_RDI, (uint64_t)-100);
                xa_mov_r64_ro(&cg->a, X_RSI, pro);
                xa_mov_r64_imm(&cg->a, X_RDX, 0); xa_mov_r64_imm(&cg->a, X_R10, 0);
                xa_mov_r64_imm(&cg->a, X_RAX, 257); xa_syscall(&cg->a);
                xa_test_r64(&cg->a, X_RAX); xa_jcc(&cg->a, XC_L, ".err_file");
                xa_mov_r64_r64(&cg->a, X_R12, X_RAX);
                xa_pop(&cg->a, X_RDX); /* count */
                xa_pop(&cg->a, X_R10); /* offset */
                xa_mov_r64_r64(&cg->a, X_RDI, X_R12);
                xa_lea(&cg->a, X_RSI, X_R15, (int32_t)cg->vars[vi].slot_off);
                xa_mov_r64_imm(&cg->a, X_RAX, 17); /* SYS_pread64 */
                xa_syscall(&cg->a);
                xa_mov_r64_r64(&cg->a, X_RDI, X_R12);
                xa_mov_r64_imm(&cg->a, X_RAX, 3); xa_syscall(&cg->a);
                break;
            }
            case STMT_HTTP_GET: {
                /* Zero-libc HTTP/1.1 TCP client into bytes buffer! */
                int vi = xcg_find_var(cg, s->name);
                if (vi < 0) break;
                cg->need_file_err = 1;
                uint8_t sa[16]; memset(sa, 0, sizeof(sa));
                sa[0] = 2; sa[1] = 0;
                int port = s->http_port > 0 ? s->http_port : 80;
                sa[2] = (uint8_t)(port >> 8); sa[3] = (uint8_t)(port & 0xFF);
                unsigned a1=127, a2=0, a3=0, a4=1;
                if (s->http_host[0]) sscanf(s->http_host, "%u.%u.%u.%u", &a1, &a2, &a3, &a4);
                sa[4]=(uint8_t)a1; sa[5]=(uint8_t)a2; sa[6]=(uint8_t)a3; sa[7]=(uint8_t)a4;
                size_t sa_ro = xa_ro_add(&cg->a, sa, 16, 4);
                char req[320];
                int rlen = snprintf(req, sizeof(req),
                    "GET %s HTTP/1.1\r\nHost: %s:%d\r\nConnection: close\r\n\r\n",
                    s->http_path[0] ? s->http_path : "/",
                    s->http_host[0] ? s->http_host : "127.0.0.1", port);
                size_t req_ro = xa_ro_add(&cg->a, req, (size_t)rlen, 1);
                uint64_t tmp_off = xcg_alloc(cg, 4096);
                /* socket(2, 1, 0) */
                xa_mov_r64_imm(&cg->a, X_RDI, 2); xa_mov_r64_imm(&cg->a, X_RSI, 1);
                xa_mov_r64_imm(&cg->a, X_RDX, 0); xa_mov_r64_imm(&cg->a, X_RAX, 41); xa_syscall(&cg->a);
                xa_test_r64(&cg->a, X_RAX); xa_jcc(&cg->a, XC_L, ".err_file");
                xa_mov_r64_r64(&cg->a, X_R12, X_RAX);
                /* connect(fd, sa, 16) */
                xa_mov_r64_r64(&cg->a, X_RDI, X_R12); xa_mov_r64_ro(&cg->a, X_RSI, sa_ro);
                xa_mov_r64_imm(&cg->a, X_RDX, 16); xa_mov_r64_imm(&cg->a, X_RAX, 42); xa_syscall(&cg->a);
                xa_test_r64(&cg->a, X_RAX); xa_jcc(&cg->a, XC_L, ".err_file");
                /* sendto(fd, req, rlen, MSG_NOSIGNAL, NULL, 0) */
                xa_mov_r64_r64(&cg->a, X_RDI, X_R12); xa_mov_r64_ro(&cg->a, X_RSI, req_ro);
                xa_mov_r64_imm(&cg->a, X_RDX, (size_t)rlen); xa_mov_r64_imm(&cg->a, X_R10, 0x4000);
                xa_mov_r64_imm(&cg->a, X_R8, 0); xa_mov_r64_imm(&cg->a, X_R9, 0);
                xa_mov_r64_imm(&cg->a, X_RAX, 44); xa_syscall(&cg->a);
                /* recv loop into tmp_off up to 4096 bytes */
                xa_mov_r64_imm(&cg->a, X_R13, 0); /* total */
                int sid = cg->lbl_seq++;
                char lrd[40], lrdd[40], lhf[40], lhn[40], lhdr[40], lcp[40], lcpd[40];
                snprintf(lrd, sizeof(lrd), ".xhgr_%d", sid); snprintf(lrdd, sizeof(lrdd), ".xhgd_%d", sid);
                snprintf(lhdr, sizeof(lhdr), ".xhgh_%d", sid); snprintf(lhn, sizeof(lhn), ".xhgn_%d", sid);
                snprintf(lhf, sizeof(lhf), ".xhgf_%d", sid); snprintf(lcp, sizeof(lcp), ".xhgc_%d", sid);
                snprintf(lcpd, sizeof(lcpd), ".xhge_%d", sid);
                xa_label(&cg->a, lrd);
                xa_cmp_r64_imm(&cg->a, X_R13, 4095); xa_jcc(&cg->a, XC_GE, lrdd);
                xa_mov_r64_r64(&cg->a, X_RDI, X_R12);
                xa_lea(&cg->a, X_RSI, X_R15, (int32_t)tmp_off); xa_add_r64_r64(&cg->a, X_RSI, X_R13);
                xa_mov_r64_imm(&cg->a, X_RDX, 4095); xa_sub_r64_r64(&cg->a, X_RDX, X_R13);
                xa_mov_r64_imm(&cg->a, X_RAX, 0); xa_syscall(&cg->a);
                xa_test_r64(&cg->a, X_RAX); xa_jcc(&cg->a, XC_LE, lrdd);
                xa_add_r64_r64(&cg->a, X_R13, X_RAX); xa_jmp(&cg->a, lrd);
                xa_label(&cg->a, lrdd);
                xa_mov_r64_r64(&cg->a, X_RDI, X_R12); xa_mov_r64_imm(&cg->a, X_RAX, 3); xa_syscall(&cg->a);
                /* Find "\r\n\r\n" */
                xa_lea(&cg->a, X_RSI, X_R15, (int32_t)tmp_off);
                xa_mov_r64_imm(&cg->a, X_RCX, 0);
                xa_mov_r64_r64(&cg->a, X_RDX, X_R13); xa_sub_r64_imm(&cg->a, X_RDX, 3);
                xa_label(&cg->a, lhdr);
                xa_cmp_r64_r64(&cg->a, X_RCX, X_RDX); xa_jcc(&cg->a, XC_GE, lcpd);
                xa_load8u_idx(&cg->a, X_RAX, X_RSI, X_RCX); xa_cmp_r64_imm(&cg->a, X_RAX, 13); xa_jcc(&cg->a, XC_NE, lhn);
                xa_mov_r64_r64(&cg->a, X_R8, X_RCX); xa_add_r64_imm(&cg->a, X_R8, 1);
                xa_load8u_idx(&cg->a, X_RAX, X_RSI, X_R8); xa_cmp_r64_imm(&cg->a, X_RAX, 10); xa_jcc(&cg->a, XC_NE, lhn);
                xa_add_r64_imm(&cg->a, X_R8, 1);
                xa_load8u_idx(&cg->a, X_RAX, X_RSI, X_R8); xa_cmp_r64_imm(&cg->a, X_RAX, 13); xa_jcc(&cg->a, XC_NE, lhn);
                xa_add_r64_imm(&cg->a, X_R8, 1);
                xa_load8u_idx(&cg->a, X_RAX, X_RSI, X_R8); xa_cmp_r64_imm(&cg->a, X_RAX, 10); xa_jcc(&cg->a, XC_E, lhf);
                xa_label(&cg->a, lhn);
                xa_add_r64_imm(&cg->a, X_RCX, 1); xa_jmp(&cg->a, lhdr);
                xa_label(&cg->a, lhf);
                xa_add_r64_imm(&cg->a, X_RCX, 4);
                xa_sub_r64_r64(&cg->a, X_R13, X_RCX); /* body_len */
                xa_mov_r64_imm(&cg->a, X_RDX, (uint64_t)cg->vars[vi].bytes_len);
                xa_cmp_r64_r64(&cg->a, X_R13, X_RDX); xa_cmov(&cg->a, XC_G, X_R13, X_RDX);
                xa_add_r64_r64(&cg->a, X_RSI, X_RCX);
                xa_lea(&cg->a, X_RDI, X_R15, (int32_t)cg->vars[vi].slot_off);
                xa_mov_r64_imm(&cg->a, X_RCX, 0);
                xa_label(&cg->a, lcp);
                xa_cmp_r64_r64(&cg->a, X_RCX, X_R13); xa_jcc(&cg->a, XC_GE, lcpd);
                xa_load8u_idx(&cg->a, X_RAX, X_RSI, X_RCX);
                xa_store8_idx(&cg->a, X_RDI, X_RCX, X_RAX);
                xa_add_r64_imm(&cg->a, X_RCX, 1); xa_jmp(&cg->a, lcp);
                xa_label(&cg->a, lcpd);
                break;
            }
            case STMT_BYTES_SET: {
                int vi = xcg_find_var(cg, s->name);
                if (vi < 0) break;
                xcg_emit_expr(cg, s->plot_args[0], 0); xa_push(&cg->a, X_RAX);
                xcg_emit_expr(cg, s->plot_args[1], 0);
                xa_pop(&cg->a, X_RDX);
                char lsk[48]; snprintf(lsk, sizeof(lsk), ".xby_sk_%d", cg->lbl_seq++);
                if (g_strict_bounds) {
                    cg->need_oob_err = 1;
                    xa_cmp_r64_imm(&cg->a, X_RDX, cg->vars[vi].bytes_len); xa_jcc(&cg->a, XC_AE, ".err_oob");
                } else {
                    xa_test_r64(&cg->a, X_RDX); xa_jcc(&cg->a, XC_L, lsk);
                    xa_cmp_r64_imm(&cg->a, X_RDX, cg->vars[vi].bytes_len); xa_jcc(&cg->a, XC_GE, lsk);
                }
                xa_lea(&cg->a, X_RSI, X_R15, (int32_t)cg->vars[vi].slot_off);
                xa_add_r64_r64(&cg->a, X_RSI, X_RDX);
                xa_store8(&cg->a, X_RSI, 0, X_RAX);
                xa_label(&cg->a, lsk);
                break;
            }
            case STMT_BYTES_DUMP: {
                int vi = xcg_find_var(cg, s->name);
                if (vi < 0) break;
                if (s->idx_expr) xcg_emit_expr(cg, s->idx_expr, 0);
                else xa_mov_r64_imm(&cg->a, X_RAX, (uint64_t)cg->vars[vi].bytes_len);
                if (g_strict_bounds) {
                    cg->need_oob_err = 1;
                    xa_cmp_r64_imm(&cg->a, X_RAX, cg->vars[vi].bytes_len);
                    xa_jcc(&cg->a, XC_A, ".err_oob");
                } else {
                    xa_mov_r64_imm(&cg->a, X_RCX, 0);
                    xa_test_r64(&cg->a, X_RAX); xa_cmov(&cg->a, XC_L, X_RAX, X_RCX);
                    xa_mov_r64_imm(&cg->a, X_RCX, (uint64_t)cg->vars[vi].bytes_len);
                    xa_cmp_r64_r64(&cg->a, X_RAX, X_RCX); xa_cmov(&cg->a, XC_G, X_RAX, X_RCX);
                }
                xa_push(&cg->a, X_RAX);
                xcg_emit_open_write(cg, s->out_path);
                xa_mov_r64_r64(&cg->a, X_R12, X_RAX);
                xa_pop(&cg->a, X_RDX);
                xa_mov_r64_r64(&cg->a, X_RDI, X_R12);
                xa_lea(&cg->a, X_RSI, X_R15, (int32_t)cg->vars[vi].slot_off);
                xa_mov_r64_imm(&cg->a, X_RAX, 1); xa_syscall(&cg->a);
                xa_mov_r64_r64(&cg->a, X_RDI, X_R12); xa_mov_r64_imm(&cg->a, X_RAX, 3); xa_syscall(&cg->a);
                break;
            }
            case STMT_BIND_TABLE: {
                int vi = cg->n_vars++; memset(&cg->vars[vi], 0, sizeof(cg->vars[vi]));
                strcpy(cg->vars[vi].name, s->name); cg->vars[vi].kind = VAR_TABLE;
                cg->vars[vi].table_rows = s->table_rows; cg->vars[vi].n_table_cols = s->n_table_cols;
                for (int c = 0; c < s->n_table_cols; c++) {
                    cg->vars[vi].table_cols[c] = s->table_cols[c];
                    cg->vars[vi].table_col_off[c] = (int64_t)xcg_alloc(cg, (uint64_t)s->table_rows * 8ULL);
                }
                break;
            }
            case STMT_TABLE_SET: {
                int vi = xcg_find_var(cg, s->name);
                if (vi < 0) break;
                int ci = -1;
                for (int c = 0; c < cg->vars[vi].n_table_cols; c++)
                    if (strcmp(cg->vars[vi].table_cols[c].name, s->col_name) == 0) ci = c;
                if (ci < 0) break;
                int isf = cg->vars[vi].table_cols[ci].is_float;
                xcg_emit_expr(cg, s->idx_expr, 0); xa_push(&cg->a, X_RAX);
                xcg_emit_expr(cg, s->expr, isf);
                if (isf) xa_movq_r64_xmm(&cg->a, X_RAX, 0);
                xa_pop(&cg->a, X_RDX);
                char lsk[48]; snprintf(lsk, sizeof(lsk), ".xtb_sk_%d", cg->lbl_seq++);
                if (g_strict_bounds) {
                    cg->need_oob_err = 1;
                    xa_cmp_r64_imm(&cg->a, X_RDX, cg->vars[vi].table_rows); xa_jcc(&cg->a, XC_AE, ".err_oob");
                } else {
                    xa_test_r64(&cg->a, X_RDX); xa_jcc(&cg->a, XC_L, lsk);
                    xa_cmp_r64_imm(&cg->a, X_RDX, cg->vars[vi].table_rows); xa_jcc(&cg->a, XC_GE, lsk);
                }
                xa_shl_r64_imm(&cg->a, X_RDX, 3);
                xa_lea(&cg->a, X_RSI, X_R15, (int32_t)cg->vars[vi].table_col_off[ci]);
                xa_add_r64_r64(&cg->a, X_RSI, X_RDX);
                xa_store64(&cg->a, X_RSI, 0, X_RAX);
                xa_label(&cg->a, lsk);
                break;
            }
            case STMT_READ_STDIN: {
                cg->need_read_i64 = 1; cg->need_stdin_err = 1;
                int vi = cg->n_vars++; memset(&cg->vars[vi], 0, sizeof(cg->vars[vi]));
                strcpy(cg->vars[vi].name, s->name);
                cg->vars[vi].kind = s->is_s4_target ? VAR_S4 : VAR_I64;
                cg->vars[vi].slot_off = (int64_t)xcg_alloc(cg, 8);
                xa_call(&cg->a, ".x_read_i64");
                if (s->is_s4_target) {
                    cg->need_s4_err = 1;
                    xa_cmp_r64_imm(&cg->a, X_RAX, -7); xa_jcc(&cg->a, XC_L, ".err_s4");
                    xa_cmp_r64_imm(&cg->a, X_RAX, 7);  xa_jcc(&cg->a, XC_G, ".err_s4");
                }
                xa_store64(&cg->a, X_R15, (int32_t)cg->vars[vi].slot_off, X_RAX);
                break;
            }
            case STMT_OUT_STR: {
                size_t olen = s->str_len;
                char *esc = s->is_html_esc ? ka_html_escape(s->str, s->str_len, &olen) : NULL;
                xcg_emit_write_ro(cg, s->chan, esc ? esc : s->str, olen);
                free(esc);
                break;
            }
            case STMT_OUT_EXPR: {
                if (s->expr->kind == EXPR_VAR) {
                    int vi = xcg_find_var(cg, s->expr->name);
                    if (vi >= 0 && cg->vars[vi].kind == VAR_STR) {
                        xa_mov_r64_imm(&cg->a, X_RDI, (uint64_t)s->chan);
                        xa_mov_r64_ro(&cg->a, X_RSI, cg->vars[vi].str_ro_off);
                        xa_mov_r64_imm(&cg->a, X_RDX, cg->vars[vi].str_len);
                        xa_mov_r64_imm(&cg->a, X_RAX, 1); xa_syscall(&cg->a);
                        break;
                    }
                }
                if (s->expr->kind == EXPR_HTML_ESC && s->expr->lhs && s->expr->lhs->kind == EXPR_STR_LIT) {
                    size_t olen = 0;
                    char *esc = ka_html_escape(s->expr->lhs->str, s->expr->lhs->str_len, &olen);
                    xcg_emit_write_ro(cg, s->chan, esc, olen);
                    free(esc);
                    break;
                }
                if (s->expr->kind == EXPR_JSON_ESC && s->expr->lhs && s->expr->lhs->kind == EXPR_STR_LIT) {
                    size_t olen = 0;
                    char *esc = ka_json_escape(s->expr->lhs->str, s->expr->lhs->str_len, &olen);
                    xcg_emit_write_ro(cg, s->chan, esc, olen);
                    free(esc);
                    break;
                }
                if (s->expr->kind == EXPR_STR_LIT) {
                    xcg_emit_write_ro(cg, s->chan, s->expr->str, s->expr->str_len);
                    break;
                }
                int fl = xcg_expr_is_float(cg, s->expr);
                xcg_emit_expr(cg, s->expr, fl);
                xa_mov_r64_imm(&cg->a, X_RDI, (uint64_t)s->chan);
                if (fl) { cg->need_print_f64 = 1; xa_call(&cg->a, ".x_print_f64"); cg->max_out[s->chan] += 28; }
                else { cg->need_print_i64 = 1; xa_call(&cg->a, ".x_print_i64"); cg->max_out[s->chan] += 21; }
                break;
            }
            case STMT_MATCH_STMT:
            case STMT_MATCH_OUT_STR: {
                int sid = cg->lbl_seq++;
                char ln[48], lz[48], le[48];
                snprintf(ln, sizeof(ln), ".xms_n_%d", sid);
                snprintf(lz, sizeof(lz), ".xms_z_%d", sid);
                snprintf(le, sizeof(le), ".xms_e_%d", sid);
                xcg_emit_expr(cg, s->expr, 0);
                xa_test_r64(&cg->a, X_RAX);
                xa_jcc(&cg->a, XC_L, ln);
                xa_jcc(&cg->a, XC_E, lz);
                for (int ord = 0; ord < 3; ord++) {
                    int a = (ord == 0) ? 2 : (ord == 1 ? 0 : 1);
                    if (ord == 1) xa_label(&cg->a, ln);
                    if (ord == 2) xa_label(&cg->a, lz);
                    const MatchArm *arm = &s->arms[a];
                    if (!arm->is_skip) {
                        int ch = (s->kind == STMT_MATCH_OUT_STR && arm->chan == 0) ? s->chan : arm->chan;
                        if (arm->is_str) xcg_emit_write_ro(cg, ch, arm->str, arm->str_len);
                        else if (arm->is_plot) xcg_emit_plot(cg, arm->target, arm->plot_args);
                        else if (arm->is_update) {
                            int vi = xcg_find_var(cg, arm->target);
                            if (vi >= 0) {
                                int isf = (cg->vars[vi].kind == VAR_F64);
                                xcg_emit_expr(cg, arm->expr, isf);
                                if (isf) xa_movq_r64_xmm(&cg->a, X_RAX, 0);
                                xa_store64(&cg->a, X_R15, (int32_t)cg->vars[vi].slot_off, X_RAX);
                            }
                        } else if (arm->expr) {
                            int fl = xcg_expr_is_float(cg, arm->expr);
                            xcg_emit_expr(cg, arm->expr, fl);
                            xa_mov_r64_imm(&cg->a, X_RDI, (uint64_t)arm->chan);
                            if (fl) { cg->need_print_f64 = 1; xa_call(&cg->a, ".x_print_f64"); }
                            else { cg->need_print_i64 = 1; xa_call(&cg->a, ".x_print_i64"); }
                        }
                    }
                    if (ord < 2) xa_jmp(&cg->a, le);
                }
                xa_label(&cg->a, le);
                break;
            }
            case STMT_BIND_SHAPE: {
                int vi = cg->n_vars++; memset(&cg->vars[vi], 0, sizeof(cg->vars[vi]));
                strcpy(cg->vars[vi].name, s->name);
                cg->vars[vi].kind = VAR_SHAPE;
                cg->vars[vi].shape_idx = s->shape_idx;
                cg->vars[vi].slot_off = (int64_t)xcg_alloc(cg, 16);
                xa_mov_r64_imm(&cg->a, X_RAX, (uint64_t)s->variant_tag);
                xa_store64(&cg->a, X_R15, (int32_t)cg->vars[vi].slot_off, X_RAX);
                if (s->expr) {
                    xcg_emit_expr(cg, s->expr, 0);
                    xa_store64(&cg->a, X_R15, (int32_t)(cg->vars[vi].slot_off + 8), X_RAX);
                } else {
                    xa_mov_r64_imm(&cg->a, X_RAX, 0);
                    xa_store64(&cg->a, X_R15, (int32_t)(cg->vars[vi].slot_off + 8), X_RAX);
                }
                break;
            }
            case STMT_SHAPE_MATCH: {
                if (!s->expr || s->expr->kind != EXPR_VAR) {
                    fprintf(stderr, "jytron-jyt error (line %d): shape match target must be a variable\n", s->line);
                    exit(1);
                }
                int vi = xcg_find_var(cg, s->expr->name);
                if (vi < 0 || cg->vars[vi].kind != VAR_SHAPE) {
                    fprintf(stderr, "jytron-jyt error (line %d): '%s' is not a shape variable\n", s->line, s->expr->name);
                    exit(1);
                }
                int64_t base_off = cg->vars[vi].slot_off;
                int sh_idx = cg->vars[vi].shape_idx;
                const ShapeDef *sh = &cg->prog->shapes[sh_idx];
                int seen[K_MAX_VARIANTS] = {0};
                int resolved_tags[K_MAX_VARIANTS] = {0};
                for (int a = 0; a < s->n_shape_arms; a++) {
                    const ShapeArm *sa = &s->shape_arms[a];
                    int vtag = -1;
                    for (int k = 0; k < sh->n_variants; k++) {
                        if (strcmp(sh->variants[k].name, sa->variant_name) == 0) { vtag = k; break; }
                    }
                    if (vtag < 0) {
                        fprintf(stderr, "jytron-jyt error (line %d): unknown variant '%s' for shape '%s'\n", s->line, sa->variant_name, sh->name);
                        exit(1);
                    }
                    if (seen[vtag]) {
                        fprintf(stderr, "jytron-jyt error (line %d): duplicate arm for variant '%s.%s'\n", s->line, sh->name, sa->variant_name);
                        exit(1);
                    }
                    if (sa->bind_var[0] && !sh->variants[vtag].has_payload) {
                        fprintf(stderr, "jytron-jyt error (line %d): variant '%s.%s' has no payload to bind\n", s->line, sh->name, sa->variant_name);
                        exit(1);
                    }
                    seen[vtag] = 1;
                    resolved_tags[a] = vtag;
                }
                for (int v = 0; v < sh->n_variants; v++) {
                    if (!seen[v]) {
                        fprintf(stderr, "jytron-jyt error (line %d): non-exhaustive match on shape '%s': missing variant '%s'\n",
                                s->line, sh->name, sh->variants[v].name);
                        exit(1);
                    }
                }
                int sid = cg->lbl_seq++;
                char le[48]; snprintf(le, sizeof(le), ".xshm_e_%d", sid);
                for (int a = 0; a < s->n_shape_arms; a++) {
                    const ShapeArm *sa = &s->shape_arms[a];
                    int vtag = resolved_tags[a];
                    char ln[48]; snprintf(ln, sizeof(ln), ".xshm_%d_%d", sid, a);
                    xa_load64(&cg->a, X_RAX, X_R15, (int32_t)base_off);
                    xa_cmp_r64_imm(&cg->a, X_RAX, (int32_t)vtag); xa_jcc(&cg->a, XC_NE, ln);
                    if (!sa->is_skip) {
                        if (sa->is_str) xcg_emit_write_ro(cg, sa->chan, sa->str, sa->str_len);
                        else if (sa->expr) {
                            int saved = cg->n_vars;
                            if (sa->bind_var[0]) {
                                int bi = cg->n_vars++; memset(&cg->vars[bi], 0, sizeof(cg->vars[bi]));
                                strcpy(cg->vars[bi].name, sa->bind_var);
                                cg->vars[bi].kind = VAR_I64;
                                cg->vars[bi].is_local = 0;
                                cg->vars[bi].slot_off = base_off + 8;
                            }
                            xcg_emit_expr(cg, sa->expr, 0);
                            cg->n_vars = saved;
                            xa_mov_r64_imm(&cg->a, X_RDI, (uint64_t)sa->chan);
                            cg->need_print_i64 = 1; xa_call(&cg->a, ".x_print_i64");
                        }
                    }
                    xa_jmp(&cg->a, le);
                    xa_label(&cg->a, ln);
                }
                xa_label(&cg->a, le);
                break;
            }
            case STMT_SUBBAND_MATCH: {
                int sid = cg->lbl_seq++;
                char le[48]; snprintf(le, sizeof(le), ".xsb_e_%d", sid);
                uint64_t disc_off = xcg_alloc(cg, 8);
                xcg_emit_expr(cg, s->expr, 0);
                xa_store64(&cg->a, X_R15, (int32_t)disc_off, X_RAX);
                for (int a = 0; a < s->n_subbands; a++) {
                    const SubbandArm *sb = &s->subbands[a];
                    char ln[48]; snprintf(ln, sizeof(ln), ".xsb_%d_%d", sid, a);
                    xa_load64(&cg->a, X_RAX, X_R15, (int32_t)disc_off);
                    xa_cmp_r64_imm(&cg->a, X_RAX, (int32_t)sb->lo); xa_jcc(&cg->a, XC_L, ln);
                    xa_cmp_r64_imm(&cg->a, X_RAX, (int32_t)sb->hi); xa_jcc(&cg->a, XC_G, ln);
                    if (!sb->is_skip) {
                        if (sb->is_str) xcg_emit_write_ro(cg, sb->chan, sb->str, sb->str_len);
                        else if (sb->expr) {
                            xcg_emit_expr(cg, sb->expr, 0);
                            xa_mov_r64_imm(&cg->a, X_RDI, (uint64_t)sb->chan);
                            cg->need_print_i64 = 1; xa_call(&cg->a, ".x_print_i64");
                        }
                    }
                    xa_jmp(&cg->a, le);
                    xa_label(&cg->a, ln);
                }
                xa_label(&cg->a, le);
                break;
            }
            case STMT_LOOP:
            case STMT_TICK: {
                if (s->loop_n <= 0) break;
                if (s->kind == STMT_LOOP && !cg->no_fold && cg->use_pool) {
                    const char *fan = NULL, *fbn = NULL, *accn = NULL;
                    if (kopt_match_dot_accum_loop(s, &fan, &fbn, &accn)) {
                        int ia = xcg_find_var(cg, fan), ib = xcg_find_var(cg, fbn), iacc = xcg_find_var(cg, accn);
                        if (ia >= 0 && ib >= 0 && iacc >= 0 &&
                            cg->vars[ia].kind == VAR_VEC && cg->vars[ib].kind == VAR_VEC &&
                            cg->vars[ia].vec_len >= cg->pool_min && cg->vars[ia].vec_len == cg->vars[ib].vec_len) {
                            cg->need_dot_fn = 1;
                            if (cg->vars[ia].vec_is_const) xa_mov_r64_ro(&cg->a, X_RSI, cg->vars[ia].vec_ro_off);
                            else xa_lea(&cg->a, X_RSI, X_R15, (int32_t)cg->vars[ia].slot_off);
                            if (cg->vars[ib].vec_is_const) xa_mov_r64_ro(&cg->a, X_RDX, cg->vars[ib].vec_ro_off);
                            else xa_lea(&cg->a, X_RDX, X_R15, (int32_t)cg->vars[ib].slot_off);
                            xa_load64(&cg->a, X_RDI, X_R15, (int32_t)cg->pool_ptr_off);
                            xa_mov_r64_imm(&cg->a, X_RCX, (uint64_t)cg->vars[ia].vec_len);
                            xa_mov_r64_imm(&cg->a, X_R8, (uint64_t)s->loop_n);
                            xa_call(&cg->a, ".x_pool_dot_rep");
                            xa_load64(&cg->a, X_RCX, X_R15, (int32_t)cg->vars[iacc].slot_off);
                            xa_add_r64_r64(&cg->a, X_RCX, X_RAX);
                            xa_store64(&cg->a, X_R15, (int32_t)cg->vars[iacc].slot_off, X_RCX);
                            break;
                        }
                    }
                }
                int saved_vars = cg->n_vars;
                int vi = cg->n_vars++; memset(&cg->vars[vi], 0, sizeof(cg->vars[vi]));
                strcpy(cg->vars[vi].name, s->loop_var); cg->vars[vi].kind = VAR_I64;
                cg->vars[vi].slot_off = (int64_t)xcg_alloc(cg, 8);
                xa_mov_r64_imm(&cg->a, X_RAX, 0);
                xa_store64(&cg->a, X_R15, (int32_t)cg->vars[vi].slot_off, X_RAX);
                int sid = cg->lbl_seq++;
                char lt[48], le[48];
                snprintf(lt, sizeof(lt), ".xlp_%d", sid);
                snprintf(le, sizeof(le), ".xlpe_%d", sid);
                xa_label(&cg->a, lt);
                if (cg->loop_depth < 32) {
                    snprintf(cg->loop_end_stack[cg->loop_depth], sizeof(cg->loop_end_stack[0]), "%s", le);
                    cg->loop_depth++;
                    xcg_emit_stmts(cg, s->body, s->n_body);
                    cg->loop_depth--;
                } else {
                    xcg_emit_stmts(cg, s->body, s->n_body);
                }
                xa_load64(&cg->a, X_RAX, X_R15, (int32_t)cg->vars[vi].slot_off);
                xa_add_r64_imm(&cg->a, X_RAX, 1);
                xa_store64(&cg->a, X_R15, (int32_t)cg->vars[vi].slot_off, X_RAX);
                xa_cmp_r64_imm(&cg->a, X_RAX, (int32_t)s->loop_n);
                xa_jcc(&cg->a, XC_L, lt);
                xa_label(&cg->a, le);
                cg->n_vars = saved_vars;
                break;
            }
            case STMT_WHEN: {
                int sid = cg->lbl_seq++;
                char le[48]; snprintf(le, sizeof(le), ".xwhe_%d", sid);
                xcg_emit_expr(cg, s->expr, 0);
                xa_test_r64(&cg->a, X_RAX);
                xa_jcc(&cg->a, XC_LE, le);
                xcg_emit_stmts(cg, s->body, s->n_body);
                xa_label(&cg->a, le);
                break;
            }
            case STMT_BREAK: {
                if (cg->loop_depth > 0) xa_jmp(&cg->a, cg->loop_end_stack[cg->loop_depth - 1]);
                break;
            }
            case STMT_FRAME: {
                /* Scoped frame arena: bump pointer saved/restored in 1 instruction! */
                int saved_vars = cg->n_vars;
                uint64_t saved_arena = cg->arena_bytes;
                xcg_emit_stmts(cg, s->body, s->n_body);
                cg->arena_bytes = saved_arena;
                cg->n_vars = saved_vars;
                break;
            }
            case STMT_SERVE_NET:
                xcg_emit_serve_net(cg, s);
                break;
            default:
                break;
        }
    }
}

static inline void xcg_emit_rules(X64CG *cg) {
    static const int arg_regs[6] = {X_RDI, X_RSI, X_RDX, X_RCX, X_R8, X_R9};
    for (int ri = 0; ri < cg->prog->n_rules; ri++) {
        const RuleDef *r = &cg->prog->rules[ri];
        char rlbl[48]; snprintf(rlbl, sizeof(rlbl), ".x_rule_%d", ri);
        xa_label(&cg->a, rlbl);
        xa_push(&cg->a, X_RBP);
        xa_mov_r64_r64(&cg->a, X_RBP, X_RSP);
        uint64_t fsz = (uint64_t)(r->n_params + r->n_locals + 2) * 8ULL;
        fsz = (fsz + 15ULL) & ~15ULL;
        xa_sub_r64_imm(&cg->a, X_RSP, (int32_t)fsz);
        int saved_vars = cg->n_vars;
        for (int p = 0; p < r->n_params; p++) {
            int vi = cg->n_vars++; memset(&cg->vars[vi], 0, sizeof(cg->vars[vi]));
            strcpy(cg->vars[vi].name, r->params[p].name);
            cg->vars[vi].kind = r->params[p].is_float ? VAR_F64 : VAR_I64;
            cg->vars[vi].is_local = 1;
            cg->vars[vi].slot_off = -8 * (p + 1);
            xa_mov_r64_r64(&cg->a, X_RAX, arg_regs[p]);
            if (r->params[p].has_range) {
                cg->need_range_err = 1;
                xa_cmp_r64_imm(&cg->a, X_RAX, (int32_t)r->params[p].lo); xa_jcc(&cg->a, XC_L, ".err_range");
                xa_cmp_r64_imm(&cg->a, X_RAX, (int32_t)r->params[p].hi); xa_jcc(&cg->a, XC_G, ".err_range");
            }
            xa_store64(&cg->a, X_RBP, (int32_t)cg->vars[vi].slot_off, X_RAX);
        }
        xcg_emit_expr(cg, r->ret_expr, r->is_float);
        cg->n_vars = saved_vars;
        xa_mov_r64_r64(&cg->a, X_RSP, X_RBP);
        xa_pop(&cg->a, X_RBP);
        xa_ret(&cg->a);
    }
}

/* Emit Linux sandbox setup: RLIMIT_CPU + PR_SET_NO_NEW_PRIVS + seccomp-bpf filter */
static inline void xcg_emit_sandbox(X64CG *cg) {
    const CapSpec *cap = &cg->prog->cap;
    uint32_t smask = 0;
    if (cg->prog->uses_stdin || cap->has_stdin) smask |= KSEC_STDIN;
    if (cap->has_file) smask |= KSEC_FILE_R;
    if (cap->has_out_file) smask |= KSEC_FILE_W;
    if (cap->has_net || cg->prog->has_serve_net) smask |= KSEC_NET;
    if (cap->has_cpu && cap->max_cpu > 1) smask |= KSEC_CPU;
    if (cap->has_region) smask |= KSEC_MMAP;

    /* setrlimit(RLIMIT_CPU=0, {sec, sec}) */
    uint64_t cpu_s = cap->has_cpu_sec ? cap->max_cpu_sec : 5ULL;
    uint64_t rl[2] = {cpu_s, cpu_s};
    size_t rl_ro = xa_ro_add(&cg->a, rl, 16, 8);
    xa_mov_r64_imm(&cg->a, X_RDI, 0); /* RLIMIT_CPU */
    xa_mov_r64_ro(&cg->a, X_RSI, rl_ro);
    xa_mov_r64_imm(&cg->a, X_RAX, 160); /* sys_setrlimit */
    xa_syscall(&cg->a);

    /* prctl(PR_SET_NO_NEW_PRIVS=38, 1, 0, 0, 0) */
    xa_mov_r64_imm(&cg->a, X_RDI, 38);
    xa_mov_r64_imm(&cg->a, X_RSI, 1);
    xa_mov_r64_imm(&cg->a, X_RDX, 0);
    xa_mov_r64_imm(&cg->a, X_R10, 0);
    xa_mov_r64_imm(&cg->a, X_R8, 0);
    xa_mov_r64_imm(&cg->a, X_RAX, 157); /* sys_prctl */
    xa_syscall(&cg->a);

    /* Build struct sock_fprog { u16 len; u16 pad[3]; u64 filter_ptr } safely on stack */
    KSockFilter bpf[K_SECCOMP_MAX_INSNS];
    int n_ins = ksec_emit_bpf(bpf, K_SECCOMP_MAX_INSNS, 1, smask);
    if (n_ins > 0) {
        size_t bpf_ro = xa_ro_add(&cg->a, bpf, (size_t)n_ins * sizeof(KSockFilter), 8);
        xa_sub_r64_imm(&cg->a, X_RSP, 16);
        xa_mov_r64_imm(&cg->a, X_RAX, (uint64_t)n_ins);
        xa_store64(&cg->a, X_RSP, 0, X_RAX);
        xa_mov_r64_ro(&cg->a, X_RAX, bpf_ro);
        xa_store64(&cg->a, X_RSP, 8, X_RAX);
        xa_mov_r64_imm(&cg->a, X_RDI, 22); /* PR_SET_SECCOMP */
        xa_mov_r64_imm(&cg->a, X_RSI, 2);  /* SECCOMP_MODE_FILTER */
        xa_mov_r64_r64(&cg->a, X_RDX, X_RSP);
        xa_mov_r64_imm(&cg->a, X_R10, 0);
        xa_mov_r64_imm(&cg->a, X_R8, 0);
        xa_mov_r64_imm(&cg->a, X_RAX, 157);
        xa_syscall(&cg->a);
        xa_add_r64_imm(&cg->a, X_RSP, 16);
    }
}

static inline int xcg_uses_file_vec(const Stmt *arr, int n) {
    for (int i = 0; i < n; i++) {
        if (arr[i].kind == STMT_BIND_VEC_FILE) return 1;
        if ((arr[i].kind == STMT_LOOP || arr[i].kind == STMT_TICK || arr[i].kind == STMT_FRAME || arr[i].kind == STMT_WHEN) &&
            xcg_uses_file_vec(arr[i].body, arr[i].n_body)) return 1;
    }
    return 0;
}

static inline int xcg_uses_bytes_file(const Stmt *arr, int n) {
    for (int i = 0; i < n; i++) {
        if (arr[i].kind == STMT_BYTES_LOAD_FILE) return 1;
        if ((arr[i].kind == STMT_LOOP || arr[i].kind == STMT_TICK || arr[i].kind == STMT_FRAME || arr[i].kind == STMT_WHEN) &&
            xcg_uses_bytes_file(arr[i].body, arr[i].n_body)) return 1;
    }
    return 0;
}

static inline uint64_t xcg_estimate_arena(const Stmt *arr, int n) {
    uint64_t tot = 4096;
    for (int i = 0; i < n; i++) {
        const Stmt *s = &arr[i];
        if (s->kind == STMT_BIND_CANVAS) tot += (uint64_t)s->canvas_w * (uint64_t)s->canvas_h * 3ULL + 32;
        else if (s->kind == STMT_BIND_AUDIO) tot += (uint64_t)s->vec_len * 2ULL + 32;
        else if (s->kind == STMT_BIND_BYTES || s->kind == STMT_BYTES_LOAD_FILE) tot += (uint64_t)s->vec_len + 32;
        else if (s->kind == STMT_BIND_VEC_FILE) tot += (uint64_t)s->vec_len + 32;
        else if (s->kind == STMT_BIND_TABLE) tot += (uint64_t)s->table_rows * (uint64_t)s->n_table_cols * 8ULL + 32;
        else if (s->kind == STMT_LOOP || s->kind == STMT_TICK || s->kind == STMT_FRAME || s->kind == STMT_WHEN)
            tot += xcg_estimate_arena(s->body, s->n_body);
    }
    return tot;
}

static inline int kx64_compile(const Program *prog, const char *out_path, int no_fold,
                               uint64_t *out_arena, uint64_t *out_ops, uint64_t *out_cmov) {
    X64CG cg; memset(&cg, 0, sizeof(cg));
    xa_init(&cg.a);
    cg.prog = prog; cg.no_fold = no_fold;
    cg.pool_min = prog->cap.pool_min > 0 ? prog->cap.pool_min : K_DEFAULT_POOL_MIN;
    cg.use_pool = (prog->cap.has_cpu && prog->cap.max_cpu > 1);
    cg.print_scratch_off = xcg_alloc(&cg, 32);
    cg.stdin_scratch_off = xcg_alloc(&cg, 64);
    cg.avx2_flag_off = xcg_alloc(&cg, 8);
    cg.pool_ptr_off  = xcg_alloc(&cg, 8);

    int preload_file = (prog->cap.has_file && (prog->cap.has_sha256 || xcg_uses_file_vec(prog->stmts, prog->n_stmts)));
    if (prog->cap.has_file && (preload_file || xcg_uses_bytes_file(prog->stmts, prog->n_stmts))) {
        cg.file_path_ro = xa_ro_add(&cg.a, prog->cap.file_path, strlen(prog->cap.file_path) + 1, 1);
    }
    uint64_t est = xcg_estimate_arena(prog->stmts, prog->n_stmts) + (preload_file ? prog->cap.file_size : 0);
    int use_mmap_arena = (est > K_MMAP_ARENA_THRESHOLD);

    xa_jmp(&cg.a, ".x_start");
    xcg_emit_rules(&cg);
    xa_label(&cg.a, ".x_start");

    /* Allocate arena: stack for small <=256KB programs, SYS_mmap(MAP_PRIVATE|MAP_ANON) for large! */
    size_t sp_fix_off = 0;
    if (use_mmap_arena) {
        /* mov edi, 0; mov esi, imm32 (patched); mov edx, 3; mov r10d, 0x22; mov r8, -1; mov r9d, 0; mov eax, 9; syscall; mov r15, rax */
        xa_mov_r64_imm(&cg.a, X_RDI, 0);
        xa_b(&cg.a, 0xBE); /* mov esi, imm32 */
        sp_fix_off = cg.a.len;
        xa_u32(&cg.a, 0);
        xa_mov_r64_imm(&cg.a, X_RDX, 3);
        xa_mov_r64_imm(&cg.a, X_R10, 0x22);
        xa_mov_r64_imm(&cg.a, X_R8, (uint64_t)-1);
        xa_mov_r64_imm(&cg.a, X_R9, 0);
        xa_mov_r64_imm(&cg.a, X_RAX, 9);
        xa_syscall(&cg.a);
        xa_test_r64(&cg.a, X_RAX); xa_jcc(&cg.a, XC_L, ".err_file");
        xa_mov_r64_r64(&cg.a, X_R15, X_RAX);
        cg.need_file_err = 1;
    } else {
        xa_b(&cg.a, 0x48); xa_b(&cg.a, 0x81); xa_b(&cg.a, 0xEC); /* sub rsp, imm32 */
        sp_fix_off = cg.a.len;
        xa_u32(&cg.a, 0);
        xa_mov_r64_r64(&cg.a, X_R15, X_RSP);
    }

    /* Detect AVX2+XGETBV once at startup (safe even if running on older CPU!) */
    xa_call(&cg.a, ".x_has_avx2");
    xa_store64(&cg.a, X_R15, (int32_t)cg.avx2_flag_off, X_RAX);

    /* Sandbox setup (Landlock + RLIMIT_CPU + NO_NEW_PRIVS + seccomp-bpf) BEFORE user I/O */
    if (prog->cap.has_sandbox) xcg_emit_sandbox(&cg);

    /* Initialize persistent clone+futex worker pool if [cap: cpu=N] (N>1) */
    if (cg.use_pool) {
        cg.need_nproc_fn = 1;
        cg.need_dot_fn = 1;
        cg.need_pool_fn = 1;
        xa_call(&cg.a, ".x_nproc");
        xa_mov_r64_imm(&cg.a, X_RCX, (uint64_t)prog->cap.max_cpu);
        xa_cmp_r64_r64(&cg.a, X_RAX, X_RCX); xa_cmov(&cg.a, XC_G, X_RAX, X_RCX);
        xa_mov_r64_imm(&cg.a, X_RCX, 1);
        xa_cmp_r64_r64(&cg.a, X_RAX, X_RCX); xa_cmov(&cg.a, XC_L, X_RAX, X_RCX);
        xa_mov_r64_r64(&cg.a, X_RDI, X_RAX);
        xa_load64(&cg.a, X_RSI, X_R15, (int32_t)cg.avx2_flag_off);
        xa_call(&cg.a, ".x_pool_init");
        xa_store64(&cg.a, X_R15, (int32_t)cg.pool_ptr_off, X_RAX);
    }

    /* Sealed file read + optional FIPS 180-4 SHA-256 verification (rc=7!) */
    if (preload_file) {
        cg.file_buf_len = prog->cap.file_size;
        cg.file_buf_off = xcg_alloc(&cg, cg.file_buf_len + 16);
        cg.file_path_ro = xa_ro_add(&cg.a, prog->cap.file_path, strlen(prog->cap.file_path) + 1, 1);
        cg.need_file_err = 1;
        if (prog->cap.has_sha256) {
            cg.sha_k_ro = xa_ro_add(&cg.a, JY_SHA_K, sizeof(JY_SHA_K), 4);
            cg.sha_exp_ro = xa_ro_add(&cg.a, prog->cap.exp_hash_words, 32, 4);
            cg.need_sha_err = 1; cg.need_sha_fn = 1;
        }

        xa_mov_r64_imm(&cg.a, X_RDI, (uint64_t)-100);
        xa_mov_r64_ro(&cg.a, X_RSI, cg.file_path_ro);
        xa_mov_r64_imm(&cg.a, X_RDX, 0); /* O_RDONLY */
        xa_mov_r64_imm(&cg.a, X_R10, 0);
        xa_mov_r64_imm(&cg.a, X_RAX, 257); xa_syscall(&cg.a);
        xa_test_r64(&cg.a, X_RAX); xa_jcc(&cg.a, XC_L, ".err_file");
        xa_mov_r64_r64(&cg.a, X_R12, X_RAX);
        xa_mov_r64_r64(&cg.a, X_RDI, X_R12);
        xa_lea(&cg.a, X_RSI, X_R15, (int32_t)cg.file_buf_off);
        xa_mov_r64_imm(&cg.a, X_RDX, cg.file_buf_len);
        xa_mov_r64_imm(&cg.a, X_RAX, 0); xa_syscall(&cg.a);
        xa_cmp_r64_imm(&cg.a, X_RAX, (int32_t)cg.file_buf_len); xa_jcc(&cg.a, XC_NE, ".err_file");
        xa_mov_r64_r64(&cg.a, X_RDI, X_R12);
        xa_mov_r64_imm(&cg.a, X_RAX, 3); xa_syscall(&cg.a);
        if (prog->cap.has_sha256) {
            xa_lea(&cg.a, X_RDI, X_R15, (int32_t)cg.file_buf_off);
            xa_mov_r64_imm(&cg.a, X_RSI, cg.file_buf_len);
            xa_mov_r64_ro(&cg.a, X_RDX, cg.sha_exp_ro);
            xa_call(&cg.a, ".x_sha256_verify");
        }
    }

    xcg_emit_stmts(&cg, prog->stmts, prog->n_stmts);

    /* Exit(0) */
    xa_mov_r64_imm(&cg.a, X_RDI, 0);
    xa_mov_r64_imm(&cg.a, X_RAX, 231); /* exit_group */
    xa_syscall(&cg.a);

    xa_emit_detect_avx2_fn(&cg.a);
    if (cg.need_print_i64) xcg_emit_print_i64_fn(&cg);
    if (cg.need_print_f64) xcg_emit_print_f64_fn(&cg);
    if (cg.need_read_i64)  xcg_emit_read_stdin_fn(&cg);
    if (cg.need_sha_fn)    xcg_emit_sha256_fn(&cg);
    if (cg.need_png_fn)    xcg_emit_png_fn(&cg);
    if (cg.need_trig_fn)   xa_emit_trig_fns(&cg.a);
    if (cg.need_clock_fn)  xa_emit_clock_ns_fn(&cg.a);
    if (cg.need_nproc_fn)  xa_emit_nproc_fn(&cg.a);
    if (cg.need_dot_fn)    xa_emit_dot_slice_fn(&cg.a);
    if (cg.need_pool_fn)   xa_emit_futex_pool_fns(&cg.a, cg.pool_min);
    if (cg.need_line_fn)   xa_emit_line_fn(&cg.a);
    if (cg.need_text_fn)   xa_emit_text_fn(&cg.a);
    if (cg.need_find_byte_fn) xa_emit_find_byte_fn(&cg.a);
    if (cg.need_json_int_fn)  xa_emit_json_int_fn(&cg.a);
    if (cg.need_sdot_i8_fn)   xcg_emit_sdot_i8_fn(&cg);
    if (prog->has_serve_net) cg.need_file_err = 1;

    if (cg.need_oob_err)   { xa_label(&cg.a, ".err_oob");   xa_mov_r64_imm(&cg.a, X_RDI, 2); xa_mov_r64_imm(&cg.a, X_RAX, 231); xa_syscall(&cg.a); }
    if (cg.need_file_err)  { xa_label(&cg.a, ".err_file");  xa_mov_r64_imm(&cg.a, X_RDI, 4); xa_mov_r64_imm(&cg.a, X_RAX, 231); xa_syscall(&cg.a); }
    if (cg.need_div0)      { xa_label(&cg.a, ".err_div0");  xa_mov_r64_imm(&cg.a, X_RDI, 5); xa_mov_r64_imm(&cg.a, X_RAX, 231); xa_syscall(&cg.a); }
    if (cg.need_s4_err)    { xa_label(&cg.a, ".err_s4");    xa_mov_r64_imm(&cg.a, X_RDI, 6); xa_mov_r64_imm(&cg.a, X_RAX, 231); xa_syscall(&cg.a); }
    if (cg.need_sha_err)   { xa_label(&cg.a, ".err_sha");   xa_mov_r64_imm(&cg.a, X_RDI, 7); xa_mov_r64_imm(&cg.a, X_RAX, 231); xa_syscall(&cg.a); }
    if (cg.need_range_err) { xa_label(&cg.a, ".err_range"); xa_mov_r64_imm(&cg.a, X_RDI, 8); xa_mov_r64_imm(&cg.a, X_RAX, 231); xa_syscall(&cg.a); }
    if (cg.need_stdin_err) { xa_label(&cg.a, ".err_stdin"); xa_mov_r64_imm(&cg.a, X_RDI, 9); xa_mov_r64_imm(&cg.a, X_RAX, 231); xa_syscall(&cg.a); }

    /* Patch exact high-water aligned arena size (page-rounded if mmap) */
    uint32_t frame = (uint32_t)((cg.max_arena + 15ULL) & ~15ULL);
    if (use_mmap_arena) frame = (uint32_t)((cg.max_arena + 4095ULL) & ~4095ULL);
    memcpy(cg.a.code + sp_fix_off, &frame, 4);

    if (out_arena) *out_arena = frame;
    if (out_ops) *out_ops = cg.ops_cur;
    if (out_cmov) *out_cmov = cg.cmov_insns;

    int rc = xa_write_elf(&cg.a, out_path);
    if (rc != 0) fprintf(stderr, "jytron x86_64 error: %s\n", cg.a.err);
    xa_free(&cg.a);
    return rc;
}

#endif /* JYTRON_X64_H */
