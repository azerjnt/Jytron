/*
 * jytron_wasm.h — Real WebAssembly (wasm32) binary emitter + standalone HTML/JS web bundle.
 * Zero external runtime, zero GC, linear memory mirrors Jytron's flat static arena.
 * Tested directly via Node v22 WebAssembly.instantiate() and browsers.
 */
#ifndef JYTRON_WASM_H
#define JYTRON_WASM_H

#include "jytron_types.h"
#include "jytron_assets.h"
#include "jytron_math.h"
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>

typedef struct {
    uint8_t *buf;
    size_t len, cap;
} WBuf;

static inline void wb_init(WBuf *b) { b->buf = NULL; b->len = 0; b->cap = 0; }
static inline void wb_free(WBuf *b) { free(b->buf); b->buf = NULL; b->len = 0; b->cap = 0; }
static inline void wb_b(WBuf *b, uint8_t v) {
    if (b->len + 1 > b->cap) {
        b->cap = b->cap ? b->cap * 2 : 512;
        b->buf = (uint8_t *)realloc(b->buf, b->cap);
    }
    b->buf[b->len++] = v;
}
static inline void wb_bytes(WBuf *b, const void *p, size_t n) {
    const uint8_t *s = (const uint8_t *)p;
    for (size_t i = 0; i < n; i++) wb_b(b, s[i]);
}
static inline void wb_uleb(WBuf *b, uint64_t v) {
    do {
        uint8_t byte = (uint8_t)(v & 0x7Fu);
        v >>= 7;
        if (v) byte |= 0x80u;
        wb_b(b, byte);
    } while (v);
}
static inline void wb_sleb(WBuf *b, int64_t v) {
    int more = 1;
    while (more) {
        uint8_t byte = (uint8_t)(v & 0x7F);
        v >>= 7;
        if ((v == 0 && (byte & 0x40) == 0) || (v == -1 && (byte & 0x40) != 0)) more = 0;
        else byte |= 0x80;
        wb_b(b, byte);
    }
}
static inline void wb_str(WBuf *b, const char *s) {
    size_t n = strlen(s);
    wb_uleb(b, n);
    wb_bytes(b, s, n);
}
static inline void wb_sec(WBuf *b, uint8_t id, const WBuf *body) {
    wb_b(b, id);
    wb_uleb(b, body->len);
    wb_bytes(b, body->buf, body->len);
}
static inline void wb_f64_const(WBuf *b, double v) {
    wb_b(b, 0x44);
    uint64_t bits = 0;
    memcpy(&bits, &v, 8);
    wb_bytes(b, &bits, 8);
}

enum { WT_I32 = 0x7F, WT_I64 = 0x7E, WT_F64 = 0x7C, WT_VOID = 0x40 };

typedef struct {
    char name[64];
    int local_idx;
    int is_float;
    int is_vec;
    int vec_len;
    uint32_t data_off;
    int is_canvas;
    int canvas_w, canvas_h;
    int is_audio;
    int audio_len;
    int is_bytes;
    int bytes_len;
    uint32_t mem_off;
    int is_shape;
    int shape_idx;
    int is_table;
    int table_rows;
    int n_table_cols;
    TableCol table_cols[K_MAX_TABLE_COLS];
    uint32_t table_col_off[K_MAX_TABLE_COLS];
    int is_cell;
    Expr *cell_expr;
    int is_s4;
    int is_const;
    int64_t cval;
    double cfval;
    uint32_t str_off;
    uint32_t str_len;
} WVar;

typedef struct {
    const Program *prog;
    WBuf data;
    WVar vars[K_MAX_VARS];
    int n_vars;
    uint32_t mem_cursor;
    uint32_t max_mem_cursor;
    int next_local;
    uint8_t local_types[256];
    int rule_func_base; /* first user rule func index (after 4 imports) */
    int has_canvas;
    int canvas_w, canvas_h;
    uint32_t canvas_off;
    int audio_len;
    uint32_t audio_off;
    uint32_t font_off;
    int trap_err;
} WCtx;

static inline WVar *wc_find(WCtx *ctx, const char *name) {
    for (int i = ctx->n_vars - 1; i >= 0; i--) {
        if (strcmp(ctx->vars[i].name, name) == 0) return &ctx->vars[i];
    }
    return NULL;
}

static inline int wc_alloc_local(WCtx *ctx, uint8_t vt) {
    if (ctx->next_local >= 256) return 0;
    ctx->local_types[ctx->next_local] = vt;
    return ctx->next_local++;
}

static inline uint32_t wc_add_data(WCtx *ctx, const void *p, size_t n) {
    uint32_t off = (uint32_t)ctx->data.len;
    wb_bytes(&ctx->data, p, n);
    return off;
}

static inline int wc_find_rule(const WCtx *ctx, const char *name) {
    for (int i = 0; i < ctx->prog->n_rules; i++) {
        if (strcmp(ctx->prog->rules[i].name, name) == 0) return i;
    }
    return -1;
}

static inline int wc_expr_is_float(WCtx *ctx, const Expr *e) {
    if (!e) return 0;
    if (e->kind == EXPR_FLOAT) return 1;
    if (e->is_float) return 1;
    if (e->kind == EXPR_VAR) {
        WVar *v = wc_find(ctx, e->name);
        return v ? v->is_float : 0;
    }
    if (e->kind == EXPR_NEG) return wc_expr_is_float(ctx, e->lhs);
    if (e->kind == EXPR_BIN) return wc_expr_is_float(ctx, e->lhs) || wc_expr_is_float(ctx, e->rhs);
    if (e->kind == EXPR_BUILTIN) return (e->builtin != KBI_CLOCK_NS && e->builtin != KBI_NPROC &&
                                         e->builtin != KBI_FIND_BYTE && e->builtin != KBI_JSON_INT);
    if (e->kind == EXPR_CALL) {
        int ri = wc_find_rule(ctx, e->name);
        return ri >= 0 ? ctx->prog->rules[ri].is_float : 0;
    }
    return 0;
}

/* Imports: 0=out1(i32,i32), 1=out2(i32,i32), 2=out_i64(i64), 3=out_f64(f64) */
static inline void wc_emit_expr(WCtx *ctx, WBuf *code, const Expr *e, int want_float) {
    if (!e) { if (want_float) wb_f64_const(code, 0.0); else { wb_b(code, 0x42); wb_sleb(code, 0); } return; }
    int ef = wc_expr_is_float(ctx, e);
    switch (e->kind) {
        case EXPR_INT:
            if (want_float) wb_f64_const(code, (double)e->ival);
            else { wb_b(code, 0x42); wb_sleb(code, e->ival); }
            return;
        case EXPR_FLOAT:
            wb_f64_const(code, e->fval);
            if (!want_float) wb_b(code, 0xB0); /* i64.trunc_f64_s */
            return;
        case EXPR_VAR: {
            WVar *v = wc_find(ctx, e->name);
            if (!v) { if (want_float) wb_f64_const(code, 0.0); else { wb_b(code, 0x42); wb_sleb(code, 0); } return; }
            if (v->is_cell && v->cell_expr) { wc_emit_expr(ctx, code, v->cell_expr, want_float); return; }
            wb_b(code, 0x20); wb_uleb(code, (uint64_t)v->local_idx);
            if (want_float && !v->is_float) wb_b(code, 0xB9); /* f64.convert_i64_s */
            if (!want_float && v->is_float) wb_b(code, 0xB0);
            return;
        }
        case EXPR_CELL_GET: {
            WVar *v = wc_find(ctx, e->name);
            if (v && v->cell_expr) wc_emit_expr(ctx, code, v->cell_expr, want_float);
            else { wb_b(code, 0x42); wb_sleb(code, 0); }
            return;
        }
        case EXPR_NEG:
            if (ef) { wc_emit_expr(ctx, code, e->lhs, 1); wb_b(code, 0x9A); if (!want_float) wb_b(code, 0xB0); }
            else { wb_b(code, 0x42); wb_sleb(code, 0); wc_emit_expr(ctx, code, e->lhs, 0); wb_b(code, 0x7D); if (want_float) wb_b(code, 0xB9); }
            return;
        case EXPR_BIN:
            if (ef) {
                wc_emit_expr(ctx, code, e->lhs, 1);
                wc_emit_expr(ctx, code, e->rhs, 1);
                wb_b(code, e->op == '+' ? 0xA0 : e->op == '-' ? 0xA1 : e->op == '*' ? 0xA2 : 0xA3);
                if (!want_float) wb_b(code, 0xB0);
            } else {
                wc_emit_expr(ctx, code, e->lhs, 0);
                wc_emit_expr(ctx, code, e->rhs, 0);
                wb_b(code, e->op == '+' ? 0x7C : e->op == '-' ? 0x7D : e->op == '*' ? 0x7E : e->op == '%' ? 0x81 : 0x7F);
                if (want_float) wb_b(code, 0xB9);
            }
            return;
        case EXPR_BUILTIN: {
            switch (e->builtin) {
                case KBI_SQRT:
                    wc_emit_expr(ctx, code, e->args[0], 1);
                    wb_b(code, 0x9F); /* f64.sqrt */
                    if (!want_float) wb_b(code, 0xB0);
                    return;
                case KBI_ABS:
                    wc_emit_expr(ctx, code, e->args[0], 1);
                    wb_b(code, 0x99); /* f64.abs */
                    if (!want_float) wb_b(code, 0xB0);
                    return;
                case KBI_MIN:
                case KBI_MAX:
                    wc_emit_expr(ctx, code, e->args[0], 1);
                    wc_emit_expr(ctx, code, e->args[1], 1);
                    wb_b(code, e->builtin == KBI_MIN ? 0xA4 : 0xA5); /* f64.min / f64.max */
                    if (!want_float) wb_b(code, 0xB0);
                    return;
                case KBI_CLAMP:
                    wc_emit_expr(ctx, code, e->args[0], 1);
                    wc_emit_expr(ctx, code, e->args[1], 1);
                    wb_b(code, 0xA5); /* max(x, lo) */
                    wc_emit_expr(ctx, code, e->args[2], 1);
                    wb_b(code, 0xA4); /* min(..., hi) */
                    if (!want_float) wb_b(code, 0xB0);
                    return;
                case KBI_SIN:
                case KBI_COS: {
                    /* Pure WASM range-reduced degree-13 minimax sin/cos — ZERO extra imports! */
                    int r = wc_alloc_local(ctx, WT_F64);
                    int r2 = wc_alloc_local(ctx, WT_F64);
                    int k = wc_alloc_local(ctx, WT_F64);
                    wc_emit_expr(ctx, code, e->args[0], 1);
                    if (e->builtin == KBI_COS) { wb_f64_const(code, KM_HALF_PI); wb_b(code, 0xA0); }
                    wb_b(code, 0x22); wb_uleb(code, (uint64_t)r);
                    wb_f64_const(code, KM_INV_2PI); wb_b(code, 0xA2);
                    wb_b(code, 0x9E); /* f64.nearest */
                    wb_b(code, 0x21); wb_uleb(code, (uint64_t)k);
                    wb_b(code, 0x20); wb_uleb(code, (uint64_t)r);
                    wb_b(code, 0x20); wb_uleb(code, (uint64_t)k);
                    wb_f64_const(code, KM_TWO_PI); wb_b(code, 0xA2); wb_b(code, 0xA1);
                    wb_b(code, 0x22); wb_uleb(code, (uint64_t)r);
                    /* Fold [-pi, pi] -> [-pi/2, pi/2] */
                    wb_f64_const(code, KM_HALF_PI); wb_b(code, 0x64); /* f64.gt */
                    wb_b(code, 0x04); wb_b(code, WT_VOID);
                    wb_f64_const(code, KM_PI); wb_b(code, 0x20); wb_uleb(code, (uint64_t)r); wb_b(code, 0xA1);
                    wb_b(code, 0x21); wb_uleb(code, (uint64_t)r);
                    wb_b(code, 0x05);
                    wb_b(code, 0x20); wb_uleb(code, (uint64_t)r);
                    wb_f64_const(code, -KM_HALF_PI); wb_b(code, 0x63); /* f64.lt */
                    wb_b(code, 0x04); wb_b(code, WT_VOID);
                    wb_f64_const(code, -KM_PI); wb_b(code, 0x20); wb_uleb(code, (uint64_t)r); wb_b(code, 0xA1);
                    wb_b(code, 0x21); wb_uleb(code, (uint64_t)r);
                    wb_b(code, 0x0B); wb_b(code, 0x0B);
                    wb_b(code, 0x20); wb_uleb(code, (uint64_t)r);
                    wb_b(code, 0x20); wb_uleb(code, (uint64_t)r); wb_b(code, 0xA2);
                    wb_b(code, 0x21); wb_uleb(code, (uint64_t)r2); /* local.set r2 (empty stack!) */
                    wb_f64_const(code, KM_S13);
                    double cs[5] = { KM_S11, KM_S9, KM_S7, KM_S5, KM_S3 };
                    for (int i = 0; i < 5; i++) {
                        wb_b(code, 0x20); wb_uleb(code, (uint64_t)r2); wb_b(code, 0xA2);
                        wb_f64_const(code, cs[i]); wb_b(code, 0xA0);
                    }
                    wb_b(code, 0x20); wb_uleb(code, (uint64_t)r2); wb_b(code, 0xA2);
                    wb_b(code, 0x20); wb_uleb(code, (uint64_t)r); wb_b(code, 0xA2);
                    wb_b(code, 0x20); wb_uleb(code, (uint64_t)r); wb_b(code, 0xA0);
                    if (!want_float) wb_b(code, 0xB0);
                    return;
                }
                case KBI_CLOCK_NS:
                    /* Portable default 0 in pure no-import mode (browser shell measures real perf.now()) */
                    if (want_float) wb_f64_const(code, 0.0); else { wb_b(code, 0x42); wb_sleb(code, 0); }
                    return;
                case KBI_NPROC:
                    if (want_float) wb_f64_const(code, 1.0); else { wb_b(code, 0x42); wb_sleb(code, 1); }
                    return;
                case KBI_FIND_BYTE: {
                    uint32_t b_off = 0, b_len = 0;
                    Expr *be = e->args[0];
                    if (be->kind == EXPR_STR_LIT) {
                        b_off = wc_add_data(ctx, be->str, be->str_len);
                        b_len = (uint32_t)be->str_len;
                    } else if (be->kind == EXPR_VAR) {
                        WVar *bv = wc_find(ctx, be->name);
                        if (!bv) { if (want_float) wb_f64_const(code, -1.0); else { wb_b(code, 0x42); wb_sleb(code, -1); } return; }
                        if (bv->is_bytes) { b_off = bv->mem_off; b_len = (uint32_t)bv->bytes_len; }
                        else { b_off = bv->str_off; b_len = bv->str_len; }
                    }
                    int tgt = wc_alloc_local(ctx, WT_I32);
                    int idx = wc_alloc_local(ctx, WT_I32);
                    int res = wc_alloc_local(ctx, WT_I64);
                    wc_emit_expr(ctx, code, e->args[1], 0);
                    wb_b(code, 0xA7); /* i32.wrap_i64 */
                    wb_b(code, 0x41); wb_sleb(code, 0xFF); wb_b(code, 0x71); /* & 0xFF */
                    wb_b(code, 0x21); wb_uleb(code, (uint64_t)tgt);
                    wb_b(code, 0x41); wb_sleb(code, 0); wb_b(code, 0x21); wb_uleb(code, (uint64_t)idx);
                    wb_b(code, 0x42); wb_sleb(code, -1); wb_b(code, 0x21); wb_uleb(code, (uint64_t)res);
                    /* block $done { loop $lp { br_if $done (idx >= b_len); if (mem[b_off+idx]==tgt) { res=idx; br $done; } idx++; br $lp; } } */
                    wb_b(code, 0x02); wb_b(code, WT_VOID);
                    wb_b(code, 0x03); wb_b(code, WT_VOID);
                    wb_b(code, 0x20); wb_uleb(code, (uint64_t)idx);
                    wb_b(code, 0x41); wb_sleb(code, (int64_t)b_len);
                    wb_b(code, 0x4E); wb_b(code, 0x0D); wb_uleb(code, 1); /* i32.ge_s -> br $done */
                    wb_b(code, 0x41); wb_sleb(code, (int64_t)b_off);
                    wb_b(code, 0x20); wb_uleb(code, (uint64_t)idx); wb_b(code, 0x6A);
                    wb_b(code, 0x2D); wb_b(code, 0x00); wb_b(code, 0x00); /* i32.load8_u */
                    wb_b(code, 0x20); wb_uleb(code, (uint64_t)tgt); wb_b(code, 0x46); /* i32.eq */
                    wb_b(code, 0x04); wb_b(code, WT_VOID);
                    wb_b(code, 0x20); wb_uleb(code, (uint64_t)idx); wb_b(code, 0xAD); /* i64.extend_i32_u */
                    wb_b(code, 0x21); wb_uleb(code, (uint64_t)res);
                    wb_b(code, 0x0C); wb_uleb(code, 2); /* br $done */
                    wb_b(code, 0x0B);
                    wb_b(code, 0x20); wb_uleb(code, (uint64_t)idx);
                    wb_b(code, 0x41); wb_sleb(code, 1); wb_b(code, 0x6A);
                    wb_b(code, 0x21); wb_uleb(code, (uint64_t)idx);
                    wb_b(code, 0x0C); wb_uleb(code, 0); /* br $lp */
                    wb_b(code, 0x0B); wb_b(code, 0x0B);
                    wb_b(code, 0x20); wb_uleb(code, (uint64_t)res);
                    if (want_float) wb_b(code, 0xB9); /* f64.convert_i64_s */
                    return;
                }
                case KBI_JSON_INT: {
                    uint32_t b_off = 0, b_len = 0, k_off = 0, k_len = 0;
                    Expr *be = e->args[0], *ke = e->args[1];
                    if (be->kind == EXPR_STR_LIT) { b_off = wc_add_data(ctx, be->str, be->str_len); b_len = (uint32_t)be->str_len; }
                    else if (be->kind == EXPR_VAR) {
                        WVar *bv = wc_find(ctx, be->name);
                        if (!bv) { if (want_float) wb_f64_const(code, 0.0); else { wb_b(code, 0x42); wb_sleb(code, 0); } return; }
                        if (bv->is_bytes) { b_off = bv->mem_off; b_len = (uint32_t)bv->bytes_len; }
                        else { b_off = bv->str_off; b_len = bv->str_len; }
                    }
                    if (ke->kind == EXPR_STR_LIT) { k_off = wc_add_data(ctx, ke->str, ke->str_len); k_len = (uint32_t)ke->str_len; }
                    else if (ke->kind == EXPR_VAR) {
                        WVar *kv = wc_find(ctx, ke->name);
                        if (!kv) { if (want_float) wb_f64_const(code, 0.0); else { wb_b(code, 0x42); wb_sleb(code, 0); } return; }
                        if (kv->is_bytes) { k_off = kv->mem_off; k_len = (uint32_t)kv->bytes_len; }
                        else { k_off = kv->str_off; k_len = kv->str_len; }
                    }
                    int pos = wc_alloc_local(ctx, WT_I32);
                    int ki = wc_alloc_local(ctx, WT_I32);
                    int cur = wc_alloc_local(ctx, WT_I32);
                    int ch = wc_alloc_local(ctx, WT_I32);
                    int neg = wc_alloc_local(ctx, WT_I32);
                    int saw = wc_alloc_local(ctx, WT_I32);
                    int ok = wc_alloc_local(ctx, WT_I32);
                    int acc = wc_alloc_local(ctx, WT_I64);
                    wb_b(code, 0x41); wb_sleb(code, 0); wb_b(code, 0x21); wb_uleb(code, (uint64_t)pos);
                    wb_b(code, 0x42); wb_sleb(code, 0); wb_b(code, 0x21); wb_uleb(code, (uint64_t)acc);
                    /* block $done { loop $scan { ... } } */
                    wb_b(code, 0x02); wb_b(code, WT_VOID);
                    wb_b(code, 0x03); wb_b(code, WT_VOID);
                    /* if (pos + k_len + 2 > b_len) br $done */
                    wb_b(code, 0x20); wb_uleb(code, (uint64_t)pos);
                    wb_b(code, 0x41); wb_sleb(code, (int64_t)(k_len + 2)); wb_b(code, 0x6A);
                    wb_b(code, 0x41); wb_sleb(code, (int64_t)b_len); wb_b(code, 0x4A); /* i32.gt_s */
                    wb_b(code, 0x0D); wb_uleb(code, 1); /* br $done */
                    /* block $nxt { ... } */
                    wb_b(code, 0x02); wb_b(code, WT_VOID);
                    /* if mem[b_off+pos] != '"' br $nxt */
                    wb_b(code, 0x41); wb_sleb(code, (int64_t)b_off);
                    wb_b(code, 0x20); wb_uleb(code, (uint64_t)pos); wb_b(code, 0x6A);
                    wb_b(code, 0x2D); wb_b(code, 0x00); wb_b(code, 0x00);
                    wb_b(code, 0x41); wb_sleb(code, '"'); wb_b(code, 0x47);
                    wb_b(code, 0x0D); wb_uleb(code, 0); /* br $nxt */
                    /* compare key */
                    wb_b(code, 0x41); wb_sleb(code, 0); wb_b(code, 0x21); wb_uleb(code, (uint64_t)ki);
                    wb_b(code, 0x41); wb_sleb(code, 1); wb_b(code, 0x21); wb_uleb(code, (uint64_t)ok);
                    wb_b(code, 0x02); wb_b(code, WT_VOID);
                    wb_b(code, 0x03); wb_b(code, WT_VOID);
                    wb_b(code, 0x20); wb_uleb(code, (uint64_t)ki);
                    wb_b(code, 0x41); wb_sleb(code, (int64_t)k_len); wb_b(code, 0x4E);
                    wb_b(code, 0x0D); wb_uleb(code, 1); /* br $cmp_done */
                    wb_b(code, 0x41); wb_sleb(code, (int64_t)(b_off + 1));
                    wb_b(code, 0x20); wb_uleb(code, (uint64_t)pos); wb_b(code, 0x6A);
                    wb_b(code, 0x20); wb_uleb(code, (uint64_t)ki); wb_b(code, 0x6A);
                    wb_b(code, 0x2D); wb_b(code, 0x00); wb_b(code, 0x00);
                    wb_b(code, 0x41); wb_sleb(code, (int64_t)k_off);
                    wb_b(code, 0x20); wb_uleb(code, (uint64_t)ki); wb_b(code, 0x6A);
                    wb_b(code, 0x2D); wb_b(code, 0x00); wb_b(code, 0x00);
                    wb_b(code, 0x47); /* ne */
                    wb_b(code, 0x04); wb_b(code, WT_VOID);
                    wb_b(code, 0x41); wb_sleb(code, 0); wb_b(code, 0x21); wb_uleb(code, (uint64_t)ok);
                    wb_b(code, 0x0C); wb_uleb(code, 2); /* br $cmp_done */
                    wb_b(code, 0x0B);
                    wb_b(code, 0x20); wb_uleb(code, (uint64_t)ki); wb_b(code, 0x41); wb_sleb(code, 1); wb_b(code, 0x6A);
                    wb_b(code, 0x21); wb_uleb(code, (uint64_t)ki);
                    wb_b(code, 0x0C); wb_uleb(code, 0);
                    wb_b(code, 0x0B); wb_b(code, 0x0B);
                    wb_b(code, 0x20); wb_uleb(code, (uint64_t)ok); wb_b(code, 0x45); /* eqz */
                    wb_b(code, 0x0D); wb_uleb(code, 0); /* br $nxt */
                    /* closing '"' */
                    wb_b(code, 0x20); wb_uleb(code, (uint64_t)pos);
                    wb_b(code, 0x41); wb_sleb(code, (int64_t)(k_len + 1)); wb_b(code, 0x6A);
                    wb_b(code, 0x22); wb_uleb(code, (uint64_t)cur);
                    wb_b(code, 0x41); wb_sleb(code, (int64_t)b_off); wb_b(code, 0x6A);
                    wb_b(code, 0x2D); wb_b(code, 0x00); wb_b(code, 0x00);
                    wb_b(code, 0x41); wb_sleb(code, '"'); wb_b(code, 0x47);
                    wb_b(code, 0x0D); wb_uleb(code, 0); /* br $nxt */
                    wb_b(code, 0x20); wb_uleb(code, (uint64_t)cur); wb_b(code, 0x41); wb_sleb(code, 1); wb_b(code, 0x6A);
                    wb_b(code, 0x21); wb_uleb(code, (uint64_t)cur);
                    /* skip ws1 */
                    wb_b(code, 0x02); wb_b(code, WT_VOID);
                    wb_b(code, 0x03); wb_b(code, WT_VOID);
                    wb_b(code, 0x20); wb_uleb(code, (uint64_t)cur); wb_b(code, 0x41); wb_sleb(code, (int64_t)b_len); wb_b(code, 0x4E);
                    wb_b(code, 0x0D); wb_uleb(code, 4); /* br $done (depth: $ws1_lp=0,$ws1_dn=1,$nxt=2,$scan=3,$done=4) */
                    wb_b(code, 0x41); wb_sleb(code, (int64_t)b_off); wb_b(code, 0x20); wb_uleb(code, (uint64_t)cur); wb_b(code, 0x6A);
                    wb_b(code, 0x2D); wb_b(code, 0x00); wb_b(code, 0x00); wb_b(code, 0x22); wb_uleb(code, (uint64_t)ch);
                    wb_b(code, 0x41); wb_sleb(code, ' '); wb_b(code, 0x46);
                    wb_b(code, 0x20); wb_uleb(code, (uint64_t)ch); wb_b(code, 0x41); wb_sleb(code, '\t'); wb_b(code, 0x46); wb_b(code, 0x72);
                    wb_b(code, 0x20); wb_uleb(code, (uint64_t)ch); wb_b(code, 0x41); wb_sleb(code, '\n'); wb_b(code, 0x46); wb_b(code, 0x72);
                    wb_b(code, 0x20); wb_uleb(code, (uint64_t)ch); wb_b(code, 0x41); wb_sleb(code, '\r'); wb_b(code, 0x46); wb_b(code, 0x72);
                    wb_b(code, 0x45); wb_b(code, 0x0D); wb_uleb(code, 1); /* not ws -> br $ws1_dn */
                    wb_b(code, 0x20); wb_uleb(code, (uint64_t)cur); wb_b(code, 0x41); wb_sleb(code, 1); wb_b(code, 0x6A);
                    wb_b(code, 0x21); wb_uleb(code, (uint64_t)cur);
                    wb_b(code, 0x0C); wb_uleb(code, 0);
                    wb_b(code, 0x0B); wb_b(code, 0x0B);
                    /* expect ':' */
                    wb_b(code, 0x20); wb_uleb(code, (uint64_t)ch); wb_b(code, 0x41); wb_sleb(code, ':'); wb_b(code, 0x47);
                    wb_b(code, 0x0D); wb_uleb(code, 0); /* br $nxt */
                    wb_b(code, 0x20); wb_uleb(code, (uint64_t)cur); wb_b(code, 0x41); wb_sleb(code, 1); wb_b(code, 0x6A);
                    wb_b(code, 0x21); wb_uleb(code, (uint64_t)cur);
                    /* skip ws2 */
                    wb_b(code, 0x02); wb_b(code, WT_VOID);
                    wb_b(code, 0x03); wb_b(code, WT_VOID);
                    wb_b(code, 0x20); wb_uleb(code, (uint64_t)cur); wb_b(code, 0x41); wb_sleb(code, (int64_t)b_len); wb_b(code, 0x4E);
                    wb_b(code, 0x0D); wb_uleb(code, 4); /* br $done */
                    wb_b(code, 0x41); wb_sleb(code, (int64_t)b_off); wb_b(code, 0x20); wb_uleb(code, (uint64_t)cur); wb_b(code, 0x6A);
                    wb_b(code, 0x2D); wb_b(code, 0x00); wb_b(code, 0x00); wb_b(code, 0x22); wb_uleb(code, (uint64_t)ch);
                    wb_b(code, 0x41); wb_sleb(code, ' '); wb_b(code, 0x46);
                    wb_b(code, 0x20); wb_uleb(code, (uint64_t)ch); wb_b(code, 0x41); wb_sleb(code, '\t'); wb_b(code, 0x46); wb_b(code, 0x72);
                    wb_b(code, 0x20); wb_uleb(code, (uint64_t)ch); wb_b(code, 0x41); wb_sleb(code, '\n'); wb_b(code, 0x46); wb_b(code, 0x72);
                    wb_b(code, 0x20); wb_uleb(code, (uint64_t)ch); wb_b(code, 0x41); wb_sleb(code, '\r'); wb_b(code, 0x46); wb_b(code, 0x72);
                    wb_b(code, 0x45); wb_b(code, 0x0D); wb_uleb(code, 1); /* br $ws2_dn */
                    wb_b(code, 0x20); wb_uleb(code, (uint64_t)cur); wb_b(code, 0x41); wb_sleb(code, 1); wb_b(code, 0x6A);
                    wb_b(code, 0x21); wb_uleb(code, (uint64_t)cur);
                    wb_b(code, 0x0C); wb_uleb(code, 0);
                    wb_b(code, 0x0B); wb_b(code, 0x0B);
                    /* sign */
                    wb_b(code, 0x41); wb_sleb(code, 0); wb_b(code, 0x21); wb_uleb(code, (uint64_t)neg);
                    wb_b(code, 0x20); wb_uleb(code, (uint64_t)ch); wb_b(code, 0x41); wb_sleb(code, '-'); wb_b(code, 0x46);
                    wb_b(code, 0x04); wb_b(code, WT_VOID);
                    wb_b(code, 0x41); wb_sleb(code, 1); wb_b(code, 0x21); wb_uleb(code, (uint64_t)neg);
                    wb_b(code, 0x20); wb_uleb(code, (uint64_t)cur); wb_b(code, 0x41); wb_sleb(code, 1); wb_b(code, 0x6A);
                    wb_b(code, 0x21); wb_uleb(code, (uint64_t)cur);
                    wb_b(code, 0x05);
                    wb_b(code, 0x20); wb_uleb(code, (uint64_t)ch); wb_b(code, 0x41); wb_sleb(code, '+'); wb_b(code, 0x46);
                    wb_b(code, 0x04); wb_b(code, WT_VOID);
                    wb_b(code, 0x20); wb_uleb(code, (uint64_t)cur); wb_b(code, 0x41); wb_sleb(code, 1); wb_b(code, 0x6A);
                    wb_b(code, 0x21); wb_uleb(code, (uint64_t)cur);
                    wb_b(code, 0x0B); wb_b(code, 0x0B);
                    /* digits */
                    wb_b(code, 0x42); wb_sleb(code, 0); wb_b(code, 0x21); wb_uleb(code, (uint64_t)acc);
                    wb_b(code, 0x41); wb_sleb(code, 0); wb_b(code, 0x21); wb_uleb(code, (uint64_t)saw);
                    wb_b(code, 0x02); wb_b(code, WT_VOID);
                    wb_b(code, 0x03); wb_b(code, WT_VOID);
                    wb_b(code, 0x20); wb_uleb(code, (uint64_t)cur); wb_b(code, 0x41); wb_sleb(code, (int64_t)b_len); wb_b(code, 0x4E);
                    wb_b(code, 0x0D); wb_uleb(code, 1);
                    wb_b(code, 0x41); wb_sleb(code, (int64_t)b_off); wb_b(code, 0x20); wb_uleb(code, (uint64_t)cur); wb_b(code, 0x6A);
                    wb_b(code, 0x2D); wb_b(code, 0x00); wb_b(code, 0x00); wb_b(code, 0x22); wb_uleb(code, (uint64_t)ch);
                    wb_b(code, 0x41); wb_sleb(code, '0'); wb_b(code, 0x48);
                    wb_b(code, 0x20); wb_uleb(code, (uint64_t)ch); wb_b(code, 0x41); wb_sleb(code, '9'); wb_b(code, 0x4A);
                    wb_b(code, 0x72); wb_b(code, 0x0D); wb_uleb(code, 1);
                    wb_b(code, 0x20); wb_uleb(code, (uint64_t)acc); wb_b(code, 0x42); wb_sleb(code, 10); wb_b(code, 0x7E);
                    wb_b(code, 0x20); wb_uleb(code, (uint64_t)ch); wb_b(code, 0x41); wb_sleb(code, '0'); wb_b(code, 0x6B); wb_b(code, 0xAD);
                    wb_b(code, 0x7C); wb_b(code, 0x21); wb_uleb(code, (uint64_t)acc);
                    wb_b(code, 0x41); wb_sleb(code, 1); wb_b(code, 0x21); wb_uleb(code, (uint64_t)saw);
                    wb_b(code, 0x20); wb_uleb(code, (uint64_t)cur); wb_b(code, 0x41); wb_sleb(code, 1); wb_b(code, 0x6A);
                    wb_b(code, 0x21); wb_uleb(code, (uint64_t)cur);
                    wb_b(code, 0x0C); wb_uleb(code, 0);
                    wb_b(code, 0x0B); wb_b(code, 0x0B);
                    wb_b(code, 0x20); wb_uleb(code, (uint64_t)saw); wb_b(code, 0x45); wb_b(code, 0x0D); wb_uleb(code, 0); /* br $nxt */
                    wb_b(code, 0x20); wb_uleb(code, (uint64_t)neg);
                    wb_b(code, 0x04); wb_b(code, WT_VOID);
                    wb_b(code, 0x42); wb_sleb(code, 0); wb_b(code, 0x20); wb_uleb(code, (uint64_t)acc); wb_b(code, 0x7D);
                    wb_b(code, 0x21); wb_uleb(code, (uint64_t)acc);
                    wb_b(code, 0x0B);
                    wb_b(code, 0x0C); wb_uleb(code, 2); /* br $done */
                    /* end $nxt */
                    wb_b(code, 0x0B);
                    wb_b(code, 0x20); wb_uleb(code, (uint64_t)pos); wb_b(code, 0x41); wb_sleb(code, 1); wb_b(code, 0x6A);
                    wb_b(code, 0x21); wb_uleb(code, (uint64_t)pos);
                    wb_b(code, 0x0C); wb_uleb(code, 0); /* br $scan */
                    wb_b(code, 0x0B); wb_b(code, 0x0B);
                    wb_b(code, 0x20); wb_uleb(code, (uint64_t)acc);
                    if (want_float) wb_b(code, 0xB9);
                    return;
                }
                default:
                    if (want_float) wb_f64_const(code, 0.0); else { wb_b(code, 0x42); wb_sleb(code, 0); }
                    return;
            }
        }
        case EXPR_STR_LEN: {
            int64_t l = 0;
            if (e->lhs && e->lhs->kind == EXPR_STR_LIT) l = (int64_t)e->lhs->str_len;
            else if (e->lhs && e->lhs->kind == EXPR_VAR) {
                WVar *sv = wc_find(ctx, e->lhs->name);
                if (sv) l = (int64_t)(sv->is_bytes ? (uint32_t)sv->bytes_len : sv->is_audio ? (uint32_t)sv->audio_len : sv->str_len);
            }
            if (want_float) wb_f64_const(code, (double)l); else { wb_b(code, 0x42); wb_sleb(code, l); }
            return;
        }
        case EXPR_DOT: {
            WVar *va = wc_find(ctx, e->name);
            WVar *vb = wc_find(ctx, e->name2);
            if (!va || !vb) { wb_b(code, 0x42); wb_sleb(code, 0); return; }
            int acc = wc_alloc_local(ctx, WT_I64);
            int idx = wc_alloc_local(ctx, WT_I32);
            wb_b(code, 0x42); wb_sleb(code, 0); wb_b(code, 0x21); wb_uleb(code, (uint64_t)acc);
            wb_b(code, 0x41); wb_sleb(code, 0); wb_b(code, 0x21); wb_uleb(code, (uint64_t)idx);
            wb_b(code, 0x03); wb_b(code, WT_VOID);
            wb_b(code, 0x20); wb_uleb(code, (uint64_t)acc);
            /* load va[idx] signed byte -> i64 */
            wb_b(code, 0x41); wb_sleb(code, (int64_t)va->data_off);
            wb_b(code, 0x20); wb_uleb(code, (uint64_t)idx); wb_b(code, 0x6A);
            wb_b(code, 0x2C); wb_b(code, 0x00); wb_b(code, 0x00); wb_b(code, 0xAC);
            /* load vb[idx] signed byte -> i64 */
            wb_b(code, 0x41); wb_sleb(code, (int64_t)vb->data_off);
            wb_b(code, 0x20); wb_uleb(code, (uint64_t)idx); wb_b(code, 0x6A);
            wb_b(code, 0x2C); wb_b(code, 0x00); wb_b(code, 0x00); wb_b(code, 0xAC);
            wb_b(code, 0x7E); wb_b(code, 0x7C); wb_b(code, 0x21); wb_uleb(code, (uint64_t)acc);
            wb_b(code, 0x20); wb_uleb(code, (uint64_t)idx); wb_b(code, 0x41); wb_sleb(code, 1); wb_b(code, 0x6A);
            wb_b(code, 0x22); wb_uleb(code, (uint64_t)idx);
            wb_b(code, 0x41); wb_sleb(code, va->vec_len); wb_b(code, 0x48); /* i32.lt_s */
            wb_b(code, 0x0D); wb_uleb(code, 0);
            wb_b(code, 0x0B);
            wb_b(code, 0x20); wb_uleb(code, (uint64_t)acc);
            if (want_float) wb_b(code, 0xB9);
            return;
        }
        case EXPR_MATCH: {
            int tmp = wc_alloc_local(ctx, WT_I64);
            wc_emit_expr(ctx, code, e->lhs, 0);
            wb_b(code, 0x21); wb_uleb(code, (uint64_t)tmp);
            wb_b(code, 0x20); wb_uleb(code, (uint64_t)tmp);
            wb_b(code, 0x42); wb_sleb(code, 0); wb_b(code, 0x53); /* i64.lt_s */
            wb_b(code, 0x04); wb_b(code, want_float ? WT_F64 : WT_I64);
            wc_emit_expr(ctx, code, e->m_neg, want_float);
            wb_b(code, 0x05);
            wb_b(code, 0x20); wb_uleb(code, (uint64_t)tmp); wb_b(code, 0x50); /* i64.eqz */
            wb_b(code, 0x04); wb_b(code, want_float ? WT_F64 : WT_I64);
            wc_emit_expr(ctx, code, e->m_zero, want_float);
            wb_b(code, 0x05);
            wc_emit_expr(ctx, code, e->m_pos, want_float);
            wb_b(code, 0x0B);
            wb_b(code, 0x0B);
            return;
        }
        case EXPR_CALL: {
            int ri = wc_find_rule(ctx, e->name);
            if (ri < 0) { wb_b(code, 0x42); wb_sleb(code, 0); return; }
            const RuleDef *r = &ctx->prog->rules[ri];
            for (int i = 0; i < e->n_args; i++) {
                wc_emit_expr(ctx, code, e->args[i], r->params[i].is_float);
            }
            wb_b(code, 0x10); wb_uleb(code, (uint64_t)(ctx->rule_func_base + ri));
            if (want_float && !r->is_float) wb_b(code, 0xB9);
            if (!want_float && r->is_float) wb_b(code, 0xB0);
            return;
        }
        case EXPR_TABLE_GET: {
            WVar *t = wc_find(ctx, e->name);
            if (!t || !t->is_table) { wb_b(code, 0x42); wb_sleb(code, 0); return; }
            int ci = -1;
            for (int i = 0; i < t->n_table_cols; i++) if (strcmp(t->table_cols[i].name, e->name2) == 0) ci = i;
            if (ci < 0) { wb_b(code, 0x42); wb_sleb(code, 0); return; }
            wb_b(code, 0x41); wb_sleb(code, (int64_t)t->table_col_off[ci]);
            wc_emit_expr(ctx, code, e->lhs, 0); wb_b(code, 0xA7); /* wrap_i64 */
            wb_b(code, 0x41); wb_sleb(code, 8); wb_b(code, 0x6C); wb_b(code, 0x6A);
            if (t->table_cols[ci].is_float) { wb_b(code, 0x2B); wb_b(code, 0x03); wb_b(code, 0x00); if (!want_float) wb_b(code, 0xB0); }
            else { wb_b(code, 0x29); wb_b(code, 0x03); wb_b(code, 0x00); if (want_float) wb_b(code, 0xB9); }
            return;
        }
        case EXPR_BUF_GET: {
            WVar *b = wc_find(ctx, e->name);
            if (!b) { wb_b(code, 0x42); wb_sleb(code, 0); return; }
            wb_b(code, 0x41); wb_sleb(code, (int64_t)b->mem_off);
            wc_emit_expr(ctx, code, e->lhs, 0); wb_b(code, 0xA7); wb_b(code, 0x6A);
            wb_b(code, 0x2D); wb_b(code, 0x00); wb_b(code, 0x00); /* i32.load8_u */
            wb_b(code, 0xAD); /* i64.extend_i32_u */
            if (want_float) wb_b(code, 0xB9);
            return;
        }
        default:
            if (want_float) wb_f64_const(code, 0.0); else { wb_b(code, 0x42); wb_sleb(code, 0); }
            return;
    }
}

static inline void wc_emit_clamp_i32(WBuf *code, int lo, int hi) {
    (void)code; (void)lo; (void)hi;
}

static inline void wc_emit_plot(WCtx *ctx, WBuf *code, WVar *cv, Expr *const args[5]) {
    int lx = wc_alloc_local(ctx, WT_I32), ly = wc_alloc_local(ctx, WT_I32);
    int lr = wc_alloc_local(ctx, WT_I32), lg = wc_alloc_local(ctx, WT_I32), lb = wc_alloc_local(ctx, WT_I32);
    int lp = wc_alloc_local(ctx, WT_I32);
    wc_emit_expr(ctx, code, args[0], 0); wb_b(code, 0xA7); wb_b(code, 0x21); wb_uleb(code, (uint64_t)lx);
    wc_emit_expr(ctx, code, args[1], 0); wb_b(code, 0xA7); wb_b(code, 0x21); wb_uleb(code, (uint64_t)ly);
    /* guard 0 <= x < w && 0 <= y < h */
    wb_b(code, 0x20); wb_uleb(code, (uint64_t)lx); wb_b(code, 0x41); wb_sleb(code, 0); wb_b(code, 0x4E);
    wb_b(code, 0x20); wb_uleb(code, (uint64_t)lx); wb_b(code, 0x41); wb_sleb(code, cv->canvas_w); wb_b(code, 0x48); wb_b(code, 0x71);
    wb_b(code, 0x20); wb_uleb(code, (uint64_t)ly); wb_b(code, 0x41); wb_sleb(code, 0); wb_b(code, 0x4E); wb_b(code, 0x71);
    wb_b(code, 0x20); wb_uleb(code, (uint64_t)ly); wb_b(code, 0x41); wb_sleb(code, cv->canvas_h); wb_b(code, 0x48); wb_b(code, 0x71);
    wb_b(code, 0x04); wb_b(code, WT_VOID);
    int cs[3] = {lr, lg, lb};
    for (int c = 0; c < 3; c++) {
        wc_emit_expr(ctx, code, args[2 + c], 0); wb_b(code, 0xA7); wb_b(code, 0x21); wb_uleb(code, (uint64_t)cs[c]);
        /* clamp < 0 -> 0 : select(true=0, false=cs[c], cond=cs[c]<0) */
        wb_b(code, 0x41); wb_sleb(code, 0);
        wb_b(code, 0x20); wb_uleb(code, (uint64_t)cs[c]);
        wb_b(code, 0x20); wb_uleb(code, (uint64_t)cs[c]); wb_b(code, 0x41); wb_sleb(code, 0); wb_b(code, 0x48);
        wb_b(code, 0x1B); wb_b(code, 0x21); wb_uleb(code, (uint64_t)cs[c]);
        /* clamp > 255 -> 255 : select(true=255, false=cs[c], cond=cs[c]>255) */
        wb_b(code, 0x41); wb_sleb(code, 255);
        wb_b(code, 0x20); wb_uleb(code, (uint64_t)cs[c]);
        wb_b(code, 0x20); wb_uleb(code, (uint64_t)cs[c]); wb_b(code, 0x41); wb_sleb(code, 255); wb_b(code, 0x4A);
        wb_b(code, 0x1B); wb_b(code, 0x21); wb_uleb(code, (uint64_t)cs[c]);
    }
    /* lp = cv->mem_off + (ly * w + lx) * 3 */
    wb_b(code, 0x41); wb_sleb(code, (int64_t)cv->mem_off);
    wb_b(code, 0x20); wb_uleb(code, (uint64_t)ly); wb_b(code, 0x41); wb_sleb(code, cv->canvas_w); wb_b(code, 0x6C);
    wb_b(code, 0x20); wb_uleb(code, (uint64_t)lx); wb_b(code, 0x6A);
    wb_b(code, 0x41); wb_sleb(code, 3); wb_b(code, 0x6C); wb_b(code, 0x6A);
    wb_b(code, 0x21); wb_uleb(code, (uint64_t)lp);
    for (int c = 0; c < 3; c++) {
        wb_b(code, 0x20); wb_uleb(code, (uint64_t)lp);
        wb_b(code, 0x20); wb_uleb(code, (uint64_t)cs[c]);
        wb_b(code, 0x3A); wb_b(code, 0x00); wb_b(code, (uint8_t)c);
    }
    wb_b(code, 0x0B);
}

static inline void wc_emit_stmts(WCtx *ctx, WBuf *code, const Stmt *arr, int n) {
    for (int i = 0; i < n; i++) {
        const Stmt *s = &arr[i];
        switch (s->kind) {
            case STMT_BIND_S4:
            case STMT_BIND_I64:
            case STMT_BIND_INT_TYPED:
            case STMT_STATE_I64: {
                int l = wc_alloc_local(ctx, WT_I64);
                WVar *v = &ctx->vars[ctx->n_vars++]; memset(v, 0, sizeof(*v));
                strcpy(v->name, s->name); v->local_idx = l;
                wc_emit_expr(ctx, code, s->expr, 0);
                wb_b(code, 0x21); wb_uleb(code, (uint64_t)l);
                break;
            }
            case STMT_BIND_F64: {
                int l = wc_alloc_local(ctx, WT_F64);
                WVar *v = &ctx->vars[ctx->n_vars++]; memset(v, 0, sizeof(*v));
                strcpy(v->name, s->name); v->local_idx = l; v->is_float = 1;
                wc_emit_expr(ctx, code, s->expr, 1);
                wb_b(code, 0x21); wb_uleb(code, (uint64_t)l);
                break;
            }
            case STMT_BIND_CELL: {
                WVar *v = &ctx->vars[ctx->n_vars++]; memset(v, 0, sizeof(*v));
                strcpy(v->name, s->name); v->is_cell = 1; v->cell_expr = s->expr;
                v->is_float = wc_expr_is_float(ctx, s->expr);
                break;
            }
            case STMT_UPDATE_STATE: {
                WVar *v = wc_find(ctx, s->name);
                if (v) {
                    wc_emit_expr(ctx, code, s->expr, v->is_float);
                    wb_b(code, 0x21); wb_uleb(code, (uint64_t)v->local_idx);
                }
                break;
            }
            case STMT_BIND_VEC_LIT: {
                WVar *v = &ctx->vars[ctx->n_vars++]; memset(v, 0, sizeof(*v));
                strcpy(v->name, s->name); v->is_vec = 1; v->vec_len = s->vec_len;
                v->data_off = wc_add_data(ctx, s->vec_data, (size_t)s->vec_len);
                break;
            }
            case STMT_BIND_VEC_FILE: {
                WVar *v = &ctx->vars[ctx->n_vars++]; memset(v, 0, sizeof(*v));
                strcpy(v->name, s->name); v->is_vec = 1; v->vec_len = s->vec_len;
                uint8_t tmp[256]; memset(tmp, 0, sizeof(tmp));
                v->data_off = wc_add_data(ctx, tmp, (size_t)(s->vec_len < 256 ? s->vec_len : 0));
                break;
            }
            case STMT_BIND_CANVAS: {
                WVar *v = &ctx->vars[ctx->n_vars++]; memset(v, 0, sizeof(*v));
                strcpy(v->name, s->name); v->is_canvas = 1;
                v->canvas_w = s->canvas_w; v->canvas_h = s->canvas_h;
                ctx->mem_cursor = (ctx->mem_cursor + 15u) & ~15u;
                v->mem_off = ctx->mem_cursor;
                ctx->mem_cursor += (uint32_t)(s->canvas_w * s->canvas_h * 3);
                ctx->has_canvas = 1; ctx->canvas_w = s->canvas_w; ctx->canvas_h = s->canvas_h; ctx->canvas_off = v->mem_off;
                break;
            }
            case STMT_BIND_STR: {
                WVar *v = &ctx->vars[ctx->n_vars++]; memset(v, 0, sizeof(*v));
                strcpy(v->name, s->name);
                size_t olen = s->str_len;
                char *esc = s->is_html_esc ? ka_html_escape(s->str, s->str_len, &olen) : NULL;
                const char *srcp = esc ? esc : s->str;
                v->str_off = wc_add_data(ctx, srcp, olen);
                v->str_len = (uint32_t)olen;
                free(esc);
                break;
            }
            case STMT_BIND_TABLE: {
                WVar *v = &ctx->vars[ctx->n_vars++]; memset(v, 0, sizeof(*v));
                strcpy(v->name, s->name); v->is_table = 1;
                v->table_rows = s->table_rows; v->n_table_cols = s->n_table_cols;
                for (int c = 0; c < s->n_table_cols; c++) {
                    v->table_cols[c] = s->table_cols[c];
                    ctx->mem_cursor = (ctx->mem_cursor + 7u) & ~7u;
                    v->table_col_off[c] = ctx->mem_cursor;
                    ctx->mem_cursor += (uint32_t)(s->table_rows * 8);
                }
                break;
            }
            case STMT_TABLE_SET: {
                WVar *t = wc_find(ctx, s->name);
                if (t && t->is_table) {
                    int ci = -1;
                    for (int c = 0; c < t->n_table_cols; c++) if (strcmp(t->table_cols[c].name, s->col_name) == 0) ci = c;
                    if (ci >= 0) {
                        wb_b(code, 0x41); wb_sleb(code, (int64_t)t->table_col_off[ci]);
                        wc_emit_expr(ctx, code, s->idx_expr, 0); wb_b(code, 0xA7);
                        wb_b(code, 0x41); wb_sleb(code, 8); wb_b(code, 0x6C); wb_b(code, 0x6A);
                        wc_emit_expr(ctx, code, s->expr, t->table_cols[ci].is_float);
                        if (t->table_cols[ci].is_float) { wb_b(code, 0x39); wb_b(code, 0x03); wb_b(code, 0x00); }
                        else { wb_b(code, 0x37); wb_b(code, 0x03); wb_b(code, 0x00); }
                    }
                }
                break;
            }
            case STMT_BIND_BYTES: {
                WVar *v = &ctx->vars[ctx->n_vars++]; memset(v, 0, sizeof(*v));
                strcpy(v->name, s->name);
                v->is_bytes = 1; v->bytes_len = s->vec_len;
                ctx->mem_cursor = (ctx->mem_cursor + 15u) & ~15u;
                v->mem_off = ctx->mem_cursor;
                ctx->mem_cursor += (uint32_t)s->vec_len;
                if (ctx->mem_cursor > ctx->max_mem_cursor) ctx->max_mem_cursor = ctx->mem_cursor;
                break;
            }
            case STMT_BYTES_SET: {
                WVar *b = wc_find(ctx, s->name);
                if (b) {
                    wb_b(code, 0x41); wb_sleb(code, (int64_t)b->mem_off);
                    wc_emit_expr(ctx, code, s->plot_args[0], 0); wb_b(code, 0xA7); wb_b(code, 0x6A);
                    wc_emit_expr(ctx, code, s->plot_args[1], 0); wb_b(code, 0xA7);
                    wb_b(code, 0x3A); wb_b(code, 0x00); wb_b(code, 0x00);
                }
                break;
            }
            case STMT_CANVAS_PLOT: {
                WVar *cv = wc_find(ctx, s->name);
                if (cv && cv->is_canvas) wc_emit_plot(ctx, code, cv, s->plot_args);
                break;
            }
            case STMT_OUT_STR: {
                uint32_t off = wc_add_data(ctx, s->str, s->str_len);
                wb_b(code, 0x41); wb_sleb(code, (int64_t)off);
                wb_b(code, 0x41); wb_sleb(code, (int64_t)s->str_len);
                wb_b(code, 0x10); wb_uleb(code, (uint64_t)(s->chan == 2 ? 1 : 0));
                break;
            }
            case STMT_BIND_AUDIO: {
                WVar *v = &ctx->vars[ctx->n_vars++]; memset(v, 0, sizeof(*v));
                strcpy(v->name, s->name); v->is_audio = 1; v->audio_len = s->vec_len;
                v->mem_off = ctx->mem_cursor;
                ctx->mem_cursor += (uint32_t)((s->vec_len * 2 + 15) & ~15);
                if (ctx->audio_len == 0) { ctx->audio_off = v->mem_off; ctx->audio_len = v->audio_len; }
                break;
            }
            case STMT_AUDIO_SET: {
                WVar *av = wc_find(ctx, s->name);
                if (!av) break;
                if (av->is_bytes) {
                    int idx = wc_alloc_local(ctx, WT_I32);
                    int val = wc_alloc_local(ctx, WT_I32);
                    wc_emit_expr(ctx, code, s->plot_args[0], 0); wb_b(code, 0xA7); wb_b(code, 0x21); wb_uleb(code, (uint64_t)idx);
                    wc_emit_expr(ctx, code, s->plot_args[1], 0); wb_b(code, 0xA7); wb_b(code, 0x21); wb_uleb(code, (uint64_t)val);
                    wb_b(code, 0x20); wb_uleb(code, (uint64_t)idx); wb_b(code, 0x41); wb_sleb(code, 0); wb_b(code, 0x4E);
                    wb_b(code, 0x20); wb_uleb(code, (uint64_t)idx); wb_b(code, 0x41); wb_sleb(code, av->bytes_len); wb_b(code, 0x48);
                    wb_b(code, 0x71); wb_b(code, 0x04); wb_b(code, WT_VOID);
                    wb_b(code, 0x41); wb_sleb(code, (int64_t)av->mem_off);
                    wb_b(code, 0x20); wb_uleb(code, (uint64_t)idx); wb_b(code, 0x6A);
                    wb_b(code, 0x20); wb_uleb(code, (uint64_t)val);
                    wb_b(code, 0x3A); wb_b(code, 0x00); wb_b(code, 0x00); /* i32.store8 */
                    wb_b(code, 0x0B);
                    break;
                }
                if (!av->is_audio) break;
                int idx = wc_alloc_local(ctx, WT_I32);
                int smp = wc_alloc_local(ctx, WT_I32);
                wc_emit_expr(ctx, code, s->plot_args[0], 0);
                wb_b(code, 0xA7); /* i32.wrap_i64 */
                wb_b(code, 0x21); wb_uleb(code, (uint64_t)idx);
                wc_emit_expr(ctx, code, s->plot_args[1], 0);
                wb_b(code, 0xA7);
                wb_b(code, 0x21); wb_uleb(code, (uint64_t)smp);
                wb_b(code, 0x20); wb_uleb(code, (uint64_t)idx); wb_b(code, 0x41); wb_sleb(code, 0); wb_b(code, 0x4E);
                wb_b(code, 0x20); wb_uleb(code, (uint64_t)idx); wb_b(code, 0x41); wb_sleb(code, av->audio_len); wb_b(code, 0x48);
                wb_b(code, 0x71); wb_b(code, 0x04); wb_b(code, WT_VOID);
                wb_b(code, 0x41); wb_sleb(code, (int64_t)av->mem_off);
                wb_b(code, 0x20); wb_uleb(code, (uint64_t)idx); wb_b(code, 0x41); wb_sleb(code, 1); wb_b(code, 0x74); wb_b(code, 0x6A);
                wb_b(code, 0x20); wb_uleb(code, (uint64_t)smp);
                wb_b(code, 0x3B); wb_b(code, 0x01); wb_b(code, 0x00); /* i32.store16 */
                wb_b(code, 0x0B);
                break;
            }
            case STMT_CANVAS_LINE: {
                WVar *cv = wc_find(ctx, s->name);
                if (!cv || !cv->is_canvas) break;
                int x0 = wc_alloc_local(ctx, WT_I32), y0 = wc_alloc_local(ctx, WT_I32);
                int x1 = wc_alloc_local(ctx, WT_I32), y1 = wc_alloc_local(ctx, WT_I32);
                int cr = wc_alloc_local(ctx, WT_I32), cg_ = wc_alloc_local(ctx, WT_I32), cb = wc_alloc_local(ctx, WT_I32);
                int dx = wc_alloc_local(ctx, WT_I32), dy = wc_alloc_local(ctx, WT_I32);
                int sx = wc_alloc_local(ctx, WT_I32), sy = wc_alloc_local(ctx, WT_I32);
                int err = wc_alloc_local(ctx, WT_I32), e2 = wc_alloc_local(ctx, WT_I32);
                int p = wc_alloc_local(ctx, WT_I32), guard = wc_alloc_local(ctx, WT_I32);
                int *ls[7] = {&x0,&y0,&x1,&y1,&cr,&cg_,&cb};
                for (int k = 0; k < 7; k++) { wc_emit_expr(ctx, code, s->plot_args[k], 0); wb_b(code, 0xA7); wb_b(code, 0x21); wb_uleb(code, (uint64_t)*ls[k]); }
                /* dx = abs(x1-x0), sx = x0<=x1?1:-1 */
                wb_b(code, 0x20); wb_uleb(code, (uint64_t)x1); wb_b(code, 0x20); wb_uleb(code, (uint64_t)x0); wb_b(code, 0x6B);
                wb_b(code, 0x22); wb_uleb(code, (uint64_t)dx); wb_b(code, 0x41); wb_sleb(code, 0); wb_b(code, 0x48);
                wb_b(code, 0x04); wb_b(code, WT_VOID);
                wb_b(code, 0x41); wb_sleb(code, 0); wb_b(code, 0x20); wb_uleb(code, (uint64_t)dx); wb_b(code, 0x6B); wb_b(code, 0x21); wb_uleb(code, (uint64_t)dx);
                wb_b(code, 0x41); wb_sleb(code, -1); wb_b(code, 0x21); wb_uleb(code, (uint64_t)sx);
                wb_b(code, 0x05); wb_b(code, 0x41); wb_sleb(code, 1); wb_b(code, 0x21); wb_uleb(code, (uint64_t)sx); wb_b(code, 0x0B);
                /* dy = -abs(y1-y0), sy = y0<=y1?1:-1 */
                wb_b(code, 0x20); wb_uleb(code, (uint64_t)y1); wb_b(code, 0x20); wb_uleb(code, (uint64_t)y0); wb_b(code, 0x6B);
                wb_b(code, 0x22); wb_uleb(code, (uint64_t)dy); wb_b(code, 0x41); wb_sleb(code, 0); wb_b(code, 0x4A); /* i32.gt_s */
                wb_b(code, 0x04); wb_b(code, WT_VOID);
                wb_b(code, 0x41); wb_sleb(code, 0); wb_b(code, 0x20); wb_uleb(code, (uint64_t)dy); wb_b(code, 0x6B); wb_b(code, 0x21); wb_uleb(code, (uint64_t)dy);
                wb_b(code, 0x41); wb_sleb(code, 1); wb_b(code, 0x21); wb_uleb(code, (uint64_t)sy);
                wb_b(code, 0x05); wb_b(code, 0x41); wb_sleb(code, -1); wb_b(code, 0x21); wb_uleb(code, (uint64_t)sy); wb_b(code, 0x0B);
                wb_b(code, 0x20); wb_uleb(code, (uint64_t)dx); wb_b(code, 0x20); wb_uleb(code, (uint64_t)dy); wb_b(code, 0x6A); wb_b(code, 0x21); wb_uleb(code, (uint64_t)err);
                wb_b(code, 0x41); wb_sleb(code, 4096); wb_b(code, 0x21); wb_uleb(code, (uint64_t)guard);
                wb_b(code, 0x02); wb_b(code, WT_VOID); /* block br target = exit */
                wb_b(code, 0x03); wb_b(code, WT_VOID); /* loop */
                /* bounds check */
                wb_b(code, 0x20); wb_uleb(code, (uint64_t)x0); wb_b(code, 0x41); wb_sleb(code, 0); wb_b(code, 0x4E);
                wb_b(code, 0x20); wb_uleb(code, (uint64_t)x0); wb_b(code, 0x41); wb_sleb(code, cv->canvas_w); wb_b(code, 0x48); wb_b(code, 0x71);
                wb_b(code, 0x20); wb_uleb(code, (uint64_t)y0); wb_b(code, 0x41); wb_sleb(code, 0); wb_b(code, 0x4E); wb_b(code, 0x71);
                wb_b(code, 0x20); wb_uleb(code, (uint64_t)y0); wb_b(code, 0x41); wb_sleb(code, cv->canvas_h); wb_b(code, 0x48); wb_b(code, 0x71);
                wb_b(code, 0x04); wb_b(code, WT_VOID);
                wb_b(code, 0x41); wb_sleb(code, (int64_t)cv->mem_off);
                wb_b(code, 0x20); wb_uleb(code, (uint64_t)y0); wb_b(code, 0x41); wb_sleb(code, cv->canvas_w); wb_b(code, 0x6C);
                wb_b(code, 0x20); wb_uleb(code, (uint64_t)x0); wb_b(code, 0x6A);
                wb_b(code, 0x41); wb_sleb(code, 3); wb_b(code, 0x6C); wb_b(code, 0x6A);
                wb_b(code, 0x21); wb_uleb(code, (uint64_t)p);
                wb_b(code, 0x20); wb_uleb(code, (uint64_t)p); wb_b(code, 0x20); wb_uleb(code, (uint64_t)cr); wb_b(code, 0x3A); wb_b(code, 0x00); wb_b(code, 0x00);
                wb_b(code, 0x20); wb_uleb(code, (uint64_t)p); wb_b(code, 0x20); wb_uleb(code, (uint64_t)cg_); wb_b(code, 0x3A); wb_b(code, 0x00); wb_b(code, 0x01);
                wb_b(code, 0x20); wb_uleb(code, (uint64_t)p); wb_b(code, 0x20); wb_uleb(code, (uint64_t)cb); wb_b(code, 0x3A); wb_b(code, 0x00); wb_b(code, 0x02);
                wb_b(code, 0x0B);
                /* done? */
                wb_b(code, 0x20); wb_uleb(code, (uint64_t)x0); wb_b(code, 0x20); wb_uleb(code, (uint64_t)x1); wb_b(code, 0x46);
                wb_b(code, 0x20); wb_uleb(code, (uint64_t)y0); wb_b(code, 0x20); wb_uleb(code, (uint64_t)y1); wb_b(code, 0x46);
                wb_b(code, 0x71); wb_b(code, 0x0D); wb_uleb(code, 1); /* br_if block */
                wb_b(code, 0x20); wb_uleb(code, (uint64_t)guard); wb_b(code, 0x41); wb_sleb(code, 1); wb_b(code, 0x6B);
                wb_b(code, 0x22); wb_uleb(code, (uint64_t)guard); wb_b(code, 0x45); wb_b(code, 0x0D); wb_uleb(code, 1);
                wb_b(code, 0x20); wb_uleb(code, (uint64_t)err); wb_b(code, 0x41); wb_sleb(code, 1); wb_b(code, 0x74); wb_b(code, 0x22); wb_uleb(code, (uint64_t)e2);
                wb_b(code, 0x20); wb_uleb(code, (uint64_t)dy); wb_b(code, 0x4E); wb_b(code, 0x04); wb_b(code, WT_VOID);
                wb_b(code, 0x20); wb_uleb(code, (uint64_t)err); wb_b(code, 0x20); wb_uleb(code, (uint64_t)dy); wb_b(code, 0x6A); wb_b(code, 0x21); wb_uleb(code, (uint64_t)err);
                wb_b(code, 0x20); wb_uleb(code, (uint64_t)x0); wb_b(code, 0x20); wb_uleb(code, (uint64_t)sx); wb_b(code, 0x6A); wb_b(code, 0x21); wb_uleb(code, (uint64_t)x0);
                wb_b(code, 0x0B);
                wb_b(code, 0x20); wb_uleb(code, (uint64_t)e2); wb_b(code, 0x20); wb_uleb(code, (uint64_t)dx); wb_b(code, 0x4C); wb_b(code, 0x04); wb_b(code, WT_VOID);
                wb_b(code, 0x20); wb_uleb(code, (uint64_t)err); wb_b(code, 0x20); wb_uleb(code, (uint64_t)dx); wb_b(code, 0x6A); wb_b(code, 0x21); wb_uleb(code, (uint64_t)err);
                wb_b(code, 0x20); wb_uleb(code, (uint64_t)y0); wb_b(code, 0x20); wb_uleb(code, (uint64_t)sy); wb_b(code, 0x6A); wb_b(code, 0x21); wb_uleb(code, (uint64_t)y0);
                wb_b(code, 0x0B);
                wb_b(code, 0x0C); wb_uleb(code, 0); /* br loop */
                wb_b(code, 0x0B); wb_b(code, 0x0B);
                break;
            }
            case STMT_CANVAS_TEXT: {
                WVar *cv = wc_find(ctx, s->name);
                if (!cv || !cv->is_canvas) break;
                if (ctx->font_off == 0) ctx->font_off = wc_add_data(ctx, KA_FONT5X7, sizeof(KA_FONT5X7));
                uint32_t soff = wc_add_data(ctx, s->str, s->str_len);
                int tx = wc_alloc_local(ctx, WT_I32), ty = wc_alloc_local(ctx, WT_I32);
                int cr = wc_alloc_local(ctx, WT_I32), cg_ = wc_alloc_local(ctx, WT_I32), cb = wc_alloc_local(ctx, WT_I32);
                int ci = wc_alloc_local(ctx, WT_I32), ch_ = wc_alloc_local(ctx, WT_I32);
                int col = wc_alloc_local(ctx, WT_I32), row = wc_alloc_local(ctx, WT_I32);
                int bits = wc_alloc_local(ctx, WT_I32), px = wc_alloc_local(ctx, WT_I32), py = wc_alloc_local(ctx, WT_I32), p = wc_alloc_local(ctx, WT_I32);
                int *ls[5] = {&tx,&ty,&cr,&cg_,&cb};
                for (int k = 0; k < 5; k++) { wc_emit_expr(ctx, code, s->plot_args[k], 0); wb_b(code, 0xA7); wb_b(code, 0x21); wb_uleb(code, (uint64_t)*ls[k]); }
                wb_b(code, 0x41); wb_sleb(code, 0); wb_b(code, 0x21); wb_uleb(code, (uint64_t)ci);
                wb_b(code, 0x02); wb_b(code, WT_VOID); wb_b(code, 0x03); wb_b(code, WT_VOID);
                wb_b(code, 0x20); wb_uleb(code, (uint64_t)ci); wb_b(code, 0x41); wb_sleb(code, (int64_t)s->str_len); wb_b(code, 0x4E); wb_b(code, 0x0D); wb_uleb(code, 1);
                wb_b(code, 0x41); wb_sleb(code, (int64_t)soff); wb_b(code, 0x20); wb_uleb(code, (uint64_t)ci); wb_b(code, 0x6A);
                wb_b(code, 0x2D); wb_b(code, 0x00); wb_b(code, 0x00); wb_b(code, 0x22); wb_uleb(code, (uint64_t)ch_);
                wb_b(code, 0x41); wb_sleb(code, 32); wb_b(code, 0x4E); wb_b(code, 0x20); wb_uleb(code, (uint64_t)ch_); wb_b(code, 0x41); wb_sleb(code, 127); wb_b(code, 0x4C); wb_b(code, 0x71);
                wb_b(code, 0x04); wb_b(code, WT_VOID);
                wb_b(code, 0x41); wb_sleb(code, 0); wb_b(code, 0x21); wb_uleb(code, (uint64_t)col);
                wb_b(code, 0x03); wb_b(code, WT_VOID);
                wb_b(code, 0x41); wb_sleb(code, (int64_t)ctx->font_off);
                wb_b(code, 0x20); wb_uleb(code, (uint64_t)ch_); wb_b(code, 0x41); wb_sleb(code, 32); wb_b(code, 0x6B);
                wb_b(code, 0x41); wb_sleb(code, 5); wb_b(code, 0x6C); wb_b(code, 0x20); wb_uleb(code, (uint64_t)col); wb_b(code, 0x6A); wb_b(code, 0x6A);
                wb_b(code, 0x2D); wb_b(code, 0x00); wb_b(code, 0x00); wb_b(code, 0x21); wb_uleb(code, (uint64_t)bits);
                wb_b(code, 0x41); wb_sleb(code, 0); wb_b(code, 0x21); wb_uleb(code, (uint64_t)row);
                wb_b(code, 0x03); wb_b(code, WT_VOID);
                wb_b(code, 0x20); wb_uleb(code, (uint64_t)bits); wb_b(code, 0x20); wb_uleb(code, (uint64_t)row); wb_b(code, 0x76); wb_b(code, 0x41); wb_sleb(code, 1); wb_b(code, 0x71);
                wb_b(code, 0x04); wb_b(code, WT_VOID);
                wb_b(code, 0x20); wb_uleb(code, (uint64_t)tx); wb_b(code, 0x20); wb_uleb(code, (uint64_t)col); wb_b(code, 0x6A); wb_b(code, 0x22); wb_uleb(code, (uint64_t)px);
                wb_b(code, 0x41); wb_sleb(code, 0); wb_b(code, 0x4E); wb_b(code, 0x20); wb_uleb(code, (uint64_t)px); wb_b(code, 0x41); wb_sleb(code, cv->canvas_w); wb_b(code, 0x48); wb_b(code, 0x71);
                wb_b(code, 0x20); wb_uleb(code, (uint64_t)ty); wb_b(code, 0x20); wb_uleb(code, (uint64_t)row); wb_b(code, 0x6A); wb_b(code, 0x22); wb_uleb(code, (uint64_t)py);
                wb_b(code, 0x41); wb_sleb(code, 0); wb_b(code, 0x4E); wb_b(code, 0x71);
                wb_b(code, 0x20); wb_uleb(code, (uint64_t)py); wb_b(code, 0x41); wb_sleb(code, cv->canvas_h); wb_b(code, 0x48); wb_b(code, 0x71);
                wb_b(code, 0x04); wb_b(code, WT_VOID);
                wb_b(code, 0x41); wb_sleb(code, (int64_t)cv->mem_off);
                wb_b(code, 0x20); wb_uleb(code, (uint64_t)py); wb_b(code, 0x41); wb_sleb(code, cv->canvas_w); wb_b(code, 0x6C);
                wb_b(code, 0x20); wb_uleb(code, (uint64_t)px); wb_b(code, 0x6A); wb_b(code, 0x41); wb_sleb(code, 3); wb_b(code, 0x6C); wb_b(code, 0x6A);
                wb_b(code, 0x21); wb_uleb(code, (uint64_t)p);
                wb_b(code, 0x20); wb_uleb(code, (uint64_t)p); wb_b(code, 0x20); wb_uleb(code, (uint64_t)cr); wb_b(code, 0x3A); wb_b(code, 0x00); wb_b(code, 0x00);
                wb_b(code, 0x20); wb_uleb(code, (uint64_t)p); wb_b(code, 0x20); wb_uleb(code, (uint64_t)cg_); wb_b(code, 0x3A); wb_b(code, 0x00); wb_b(code, 0x01);
                wb_b(code, 0x20); wb_uleb(code, (uint64_t)p); wb_b(code, 0x20); wb_uleb(code, (uint64_t)cb); wb_b(code, 0x3A); wb_b(code, 0x00); wb_b(code, 0x02);
                wb_b(code, 0x0B); wb_b(code, 0x0B);
                wb_b(code, 0x20); wb_uleb(code, (uint64_t)row); wb_b(code, 0x41); wb_sleb(code, 1); wb_b(code, 0x6A); wb_b(code, 0x22); wb_uleb(code, (uint64_t)row);
                wb_b(code, 0x41); wb_sleb(code, 7); wb_b(code, 0x48); wb_b(code, 0x0D); wb_uleb(code, 0); wb_b(code, 0x0B);
                wb_b(code, 0x20); wb_uleb(code, (uint64_t)col); wb_b(code, 0x41); wb_sleb(code, 1); wb_b(code, 0x6A); wb_b(code, 0x22); wb_uleb(code, (uint64_t)col);
                wb_b(code, 0x41); wb_sleb(code, 5); wb_b(code, 0x48); wb_b(code, 0x0D); wb_uleb(code, 0); wb_b(code, 0x0B);
                wb_b(code, 0x0B);
                wb_b(code, 0x20); wb_uleb(code, (uint64_t)tx); wb_b(code, 0x41); wb_sleb(code, 6); wb_b(code, 0x6A); wb_b(code, 0x21); wb_uleb(code, (uint64_t)tx);
                wb_b(code, 0x20); wb_uleb(code, (uint64_t)ci); wb_b(code, 0x41); wb_sleb(code, 1); wb_b(code, 0x6A); wb_b(code, 0x21); wb_uleb(code, (uint64_t)ci);
                wb_b(code, 0x0C); wb_uleb(code, 0); wb_b(code, 0x0B); wb_b(code, 0x0B);
                break;
            }
            case STMT_OUT_EXPR: {
                if (s->expr->kind == EXPR_VAR) {
                    WVar *sv = wc_find(ctx, s->expr->name);
                    if (sv && sv->str_len > 0) {
                        wb_b(code, 0x41); wb_sleb(code, (int64_t)sv->str_off);
                        wb_b(code, 0x41); wb_sleb(code, (int64_t)sv->str_len);
                        wb_b(code, 0x10); wb_uleb(code, (uint64_t)(s->chan == 2 ? 1 : 0));
                        break;
                    }
                }
                if (s->expr->kind == EXPR_JSON_ESC && s->expr->lhs && s->expr->lhs->kind == EXPR_STR_LIT) {
                    size_t olen = 0;
                    char *esc = ka_json_escape(s->expr->lhs->str, s->expr->lhs->str_len, &olen);
                    uint32_t off = wc_add_data(ctx, esc, olen);
                    free(esc);
                    wb_b(code, 0x41); wb_sleb(code, (int64_t)off);
                    wb_b(code, 0x41); wb_sleb(code, (int64_t)olen);
                    wb_b(code, 0x10); wb_uleb(code, (uint64_t)(s->chan == 2 ? 1 : 0));
                    break;
                }
                int fl = wc_expr_is_float(ctx, s->expr);
                wc_emit_expr(ctx, code, s->expr, fl);
                wb_b(code, 0x10); wb_uleb(code, (uint64_t)(fl ? 3 : 2));
                break;
            }
            case STMT_MATCH_STMT:
            case STMT_MATCH_OUT_STR: {
                int tmp = wc_alloc_local(ctx, WT_I64);
                wc_emit_expr(ctx, code, s->expr, 0);
                wb_b(code, 0x21); wb_uleb(code, (uint64_t)tmp);
                for (int a = 0; a < 3; a++) {
                    const MatchArm *arm = &s->arms[a];
                    if (a == 0) {
                        wb_b(code, 0x20); wb_uleb(code, (uint64_t)tmp); wb_b(code, 0x42); wb_sleb(code, 0); wb_b(code, 0x53);
                        wb_b(code, 0x04); wb_b(code, WT_VOID);
                    } else if (a == 1) {
                        wb_b(code, 0x05);
                        wb_b(code, 0x20); wb_uleb(code, (uint64_t)tmp); wb_b(code, 0x50);
                        wb_b(code, 0x04); wb_b(code, WT_VOID);
                    } else {
                        wb_b(code, 0x05);
                    }
                    if (!arm->is_skip) {
                        if (arm->is_str) {
                            uint32_t off = wc_add_data(ctx, arm->str, arm->str_len);
                            wb_b(code, 0x41); wb_sleb(code, (int64_t)off);
                            wb_b(code, 0x41); wb_sleb(code, (int64_t)arm->str_len);
                            wb_b(code, 0x10); wb_uleb(code, (uint64_t)(arm->chan == 2 ? 1 : 0));
                        } else if (arm->is_plot) {
                            WVar *cv = wc_find(ctx, arm->target);
                            if (cv && cv->is_canvas) wc_emit_plot(ctx, code, cv, arm->plot_args);
                        } else if (arm->is_update) {
                            WVar *v = wc_find(ctx, arm->target);
                            if (v) { wc_emit_expr(ctx, code, arm->expr, v->is_float); wb_b(code, 0x21); wb_uleb(code, (uint64_t)v->local_idx); }
                        } else if (arm->expr) {
                            int fl = wc_expr_is_float(ctx, arm->expr);
                            wc_emit_expr(ctx, code, arm->expr, fl);
                            wb_b(code, 0x10); wb_uleb(code, (uint64_t)(fl ? 3 : 2));
                        }
                    }
                }
                wb_b(code, 0x0B); wb_b(code, 0x0B);
                break;
            }
            case STMT_BIND_SHAPE: {
                WVar *v = &ctx->vars[ctx->n_vars++]; memset(v, 0, sizeof(*v));
                strcpy(v->name, s->name);
                v->is_shape = 1;
                v->shape_idx = s->shape_idx;
                ctx->mem_cursor = (ctx->mem_cursor + 7u) & ~7u;
                v->mem_off = ctx->mem_cursor;
                ctx->mem_cursor += 16u;
                if (ctx->mem_cursor > ctx->max_mem_cursor) ctx->max_mem_cursor = ctx->mem_cursor;
                /* store tag */
                wb_b(code, 0x41); wb_sleb(code, (int64_t)v->mem_off);
                wb_b(code, 0x42); wb_sleb(code, (int64_t)s->variant_tag);
                wb_b(code, 0x37); wb_b(code, 0x03); wb_b(code, 0x00);
                /* store payload */
                wb_b(code, 0x41); wb_sleb(code, (int64_t)(v->mem_off + 8u));
                if (s->expr) wc_emit_expr(ctx, code, s->expr, 0);
                else { wb_b(code, 0x42); wb_sleb(code, 0); }
                wb_b(code, 0x37); wb_b(code, 0x03); wb_b(code, 0x00);
                break;
            }
            case STMT_SHAPE_MATCH: {
                if (!s->expr || s->expr->kind != EXPR_VAR) {
                    fprintf(stderr, "jytron-jyt error (line %d): shape match target must be a variable\n", s->line);
                    exit(1);
                }
                WVar *sv = wc_find(ctx, s->expr->name);
                if (!sv || !sv->is_shape) {
                    fprintf(stderr, "jytron-jyt error (line %d): '%s' is not a shape variable\n", s->line, s->expr->name);
                    exit(1);
                }
                const ShapeDef *sh = &ctx->prog->shapes[sv->shape_idx];
                int seen[K_MAX_VARIANTS] = {0};
                int tags[K_MAX_VARIANTS] = {0};
                for (int a = 0; a < s->n_shape_arms; a++) {
                    const ShapeArm *sa = &s->shape_arms[a];
                    int vtag = -1;
                    for (int k = 0; k < sh->n_variants; k++) {
                        if (strcmp(sh->variants[k].name, sa->variant_name) == 0) { vtag = k; break; }
                    }
                    if (vtag < 0) { fprintf(stderr, "jytron-jyt error (line %d): unknown variant '%s' for shape '%s'\n", s->line, sa->variant_name, sh->name); exit(1); }
                    if (seen[vtag]) { fprintf(stderr, "jytron-jyt error (line %d): duplicate arm for variant '%s.%s'\n", s->line, sh->name, sa->variant_name); exit(1); }
                    if (sa->bind_var[0] && !sh->variants[vtag].has_payload) { fprintf(stderr, "jytron-jyt error (line %d): variant '%s.%s' has no payload\n", s->line, sh->name, sa->variant_name); exit(1); }
                    seen[vtag] = 1; tags[a] = vtag;
                }
                for (int v = 0; v < sh->n_variants; v++) {
                    if (!seen[v]) { fprintf(stderr, "jytron-jyt error (line %d): non-exhaustive match on shape '%s': missing variant '%s'\n", s->line, sh->name, sh->variants[v].name); exit(1); }
                }
                int tag_loc = wc_alloc_local(ctx, WT_I64);
                int pay_loc = wc_alloc_local(ctx, WT_I64);
                wb_b(code, 0x41); wb_sleb(code, (int64_t)sv->mem_off);
                wb_b(code, 0x29); wb_b(code, 0x03); wb_b(code, 0x00);
                wb_b(code, 0x21); wb_uleb(code, (uint64_t)tag_loc);
                wb_b(code, 0x41); wb_sleb(code, (int64_t)(sv->mem_off + 8u));
                wb_b(code, 0x29); wb_b(code, 0x03); wb_b(code, 0x00);
                wb_b(code, 0x21); wb_uleb(code, (uint64_t)pay_loc);
                for (int a = 0; a < s->n_shape_arms; a++) {
                    const ShapeArm *sa = &s->shape_arms[a];
                    if (sa->is_skip) continue;
                    wb_b(code, 0x20); wb_uleb(code, (uint64_t)tag_loc);
                    wb_b(code, 0x42); wb_sleb(code, (int64_t)tags[a]);
                    wb_b(code, 0x51); /* i64.eq */
                    wb_b(code, 0x04); wb_b(code, WT_VOID);
                    if (sa->is_str) {
                        uint32_t off = wc_add_data(ctx, sa->str, sa->str_len);
                        wb_b(code, 0x41); wb_sleb(code, (int64_t)off);
                        wb_b(code, 0x41); wb_sleb(code, (int64_t)sa->str_len);
                        wb_b(code, 0x10); wb_uleb(code, (uint64_t)(sa->chan == 2 ? 1 : 0));
                    } else if (sa->expr) {
                        int saved = ctx->n_vars;
                        if (sa->bind_var[0]) {
                            WVar *bv = &ctx->vars[ctx->n_vars++]; memset(bv, 0, sizeof(*bv));
                            strcpy(bv->name, sa->bind_var);
                            bv->local_idx = pay_loc;
                        }
                        wc_emit_expr(ctx, code, sa->expr, 0);
                        ctx->n_vars = saved;
                        wb_b(code, 0x10); wb_uleb(code, 2);
                    }
                    wb_b(code, 0x0B);
                }
                break;
            }
            case STMT_SUBBAND_MATCH: {
                int tmp = wc_alloc_local(ctx, WT_I64);
                wc_emit_expr(ctx, code, s->expr, 0);
                wb_b(code, 0x21); wb_uleb(code, (uint64_t)tmp);
                for (int a = 0; a < s->n_subbands; a++) {
                    const SubbandArm *sb = &s->subbands[a];
                    if (sb->is_skip) continue;
                    wb_b(code, 0x20); wb_uleb(code, (uint64_t)tmp); wb_b(code, 0x42); wb_sleb(code, sb->lo); wb_b(code, 0x59); /* i64.ge_s */
                    wb_b(code, 0x20); wb_uleb(code, (uint64_t)tmp); wb_b(code, 0x42); wb_sleb(code, sb->hi); wb_b(code, 0x57); /* i64.le_s */
                    wb_b(code, 0x71);
                    wb_b(code, 0x04); wb_b(code, WT_VOID);
                    if (sb->is_str) {
                        uint32_t off = wc_add_data(ctx, sb->str, sb->str_len);
                        wb_b(code, 0x41); wb_sleb(code, (int64_t)off);
                        wb_b(code, 0x41); wb_sleb(code, (int64_t)sb->str_len);
                        wb_b(code, 0x10); wb_uleb(code, (uint64_t)(sb->chan == 2 ? 1 : 0));
                    } else if (sb->expr) {
                        wc_emit_expr(ctx, code, sb->expr, 0);
                        wb_b(code, 0x10); wb_uleb(code, 2);
                    }
                    wb_b(code, 0x0B);
                }
                break;
            }
            case STMT_LOOP: {
                if (s->loop_n <= 0) break;
                int saved_vars = ctx->n_vars;
                int lv = wc_alloc_local(ctx, WT_I64);
                WVar *v = &ctx->vars[ctx->n_vars++]; memset(v, 0, sizeof(*v));
                strcpy(v->name, s->loop_var); v->local_idx = lv;
                wb_b(code, 0x42); wb_sleb(code, 0); wb_b(code, 0x21); wb_uleb(code, (uint64_t)lv);
                wb_b(code, 0x03); wb_b(code, WT_VOID);
                wc_emit_stmts(ctx, code, s->body, s->n_body);
                wb_b(code, 0x20); wb_uleb(code, (uint64_t)lv); wb_b(code, 0x42); wb_sleb(code, 1); wb_b(code, 0x7C);
                wb_b(code, 0x22); wb_uleb(code, (uint64_t)lv);
                wb_b(code, 0x42); wb_sleb(code, s->loop_n); wb_b(code, 0x53); /* i64.lt_s */
                wb_b(code, 0x0D); wb_uleb(code, 0);
                wb_b(code, 0x0B);
                ctx->n_vars = saved_vars;
                break;
            }
            case STMT_FRAME: {
                int saved_vars = ctx->n_vars;
                uint32_t saved_mem = ctx->mem_cursor;
                wc_emit_stmts(ctx, code, s->body, s->n_body);
                ctx->mem_cursor = saved_mem;
                ctx->n_vars = saved_vars;
                break;
            }
            default:
                break;
        }
    }
}

static inline void wb_emit_func_body(WBuf *code_sec, int n_params, int n_total_locals, const uint8_t *local_types, const WBuf *body) {
    WBuf f; wb_init(&f);
    int n_extra = n_total_locals - n_params;
    wb_uleb(&f, (uint64_t)n_extra);
    for (int i = n_params; i < n_total_locals; i++) { wb_uleb(&f, 1); wb_b(&f, local_types[i]); }
    wb_bytes(&f, body->buf, body->len);
    wb_b(&f, 0x0B); /* end */
    wb_uleb(code_sec, f.len);
    wb_bytes(code_sec, f.buf, f.len);
    wb_free(&f);
}

static inline int kwasm_compile_ex(const Program *prog, const char *out_path, int emit_html, size_t *out_wasm_bytes) {
    WCtx ctx; memset(&ctx, 0, sizeof(ctx));
    ctx.prog = prog;
    wb_init(&ctx.data);
    ctx.rule_func_base = 4;
    /* Reserve page 0 (64KB) for rodata strings/vectors; canvas/table arena starts at 64KB */
    ctx.mem_cursor = 65536u;

    /* Pre-emit rodata-like vectors & build rule bodies first to know data size */
    WBuf types, imports, funcs, exports, codes, mems, datas;
    wb_init(&types); wb_init(&imports); wb_init(&funcs);
    wb_init(&exports); wb_init(&codes); wb_init(&mems); wb_init(&datas);

    /* Types: 0=(i32,i32)->(), 1=(i64)->(), 2=(f64)->(), 3=()->(), 4=()->i32, 5..=rules */
    wb_uleb(&types, (uint64_t)(5 + prog->n_rules));
    wb_b(&types, 0x60); wb_uleb(&types, 2); wb_b(&types, WT_I32); wb_b(&types, WT_I32); wb_uleb(&types, 0);
    wb_b(&types, 0x60); wb_uleb(&types, 1); wb_b(&types, WT_I64); wb_uleb(&types, 0);
    wb_b(&types, 0x60); wb_uleb(&types, 1); wb_b(&types, WT_F64); wb_uleb(&types, 0);
    wb_b(&types, 0x60); wb_uleb(&types, 0); wb_uleb(&types, 0);
    wb_b(&types, 0x60); wb_uleb(&types, 0); wb_uleb(&types, 1); wb_b(&types, WT_I32);
    for (int i = 0; i < prog->n_rules; i++) {
        const RuleDef *r = &prog->rules[i];
        wb_b(&types, 0x60); wb_uleb(&types, (uint64_t)r->n_params);
        for (int p = 0; p < r->n_params; p++) wb_b(&types, r->params[p].is_float ? WT_F64 : WT_I64);
        wb_uleb(&types, 1); wb_b(&types, r->is_float ? WT_F64 : WT_I64);
    }

    /* Imports: env.out1, env.out2, env.out_i64, env.out_f64 */
    wb_uleb(&imports, 4);
    const char *inames[4] = {"out1", "out2", "out_i64", "out_f64"};
    uint64_t itypes[4] = {0, 0, 1, 2};
    for (int i = 0; i < 4; i++) {
        wb_str(&imports, "env"); wb_str(&imports, inames[i]);
        wb_b(&imports, 0x00); wb_uleb(&imports, itypes[i]);
    }

    /* Functions: rules + main + canvas_ptr/w/h + audio_ptr/len */
    int main_func_idx = 4 + prog->n_rules;
    int n_user_funcs = prog->n_rules + 1 + 5;
    wb_uleb(&funcs, (uint64_t)n_user_funcs);
    for (int i = 0; i < prog->n_rules; i++) wb_uleb(&funcs, (uint64_t)(5 + i));
    wb_uleb(&funcs, 3); /* main */
    for (int k = 0; k < 5; k++) wb_uleb(&funcs, 4); /* ptr/w/h/audio_ptr/audio_len */

    /* Code bodies */
    wb_uleb(&codes, (uint64_t)n_user_funcs);
    for (int i = 0; i < prog->n_rules; i++) {
        const RuleDef *r = &prog->rules[i];
        ctx.n_vars = 0; ctx.next_local = 0;
        for (int p = 0; p < r->n_params; p++) {
            uint8_t vt = r->params[p].is_float ? WT_F64 : WT_I64;
            int l = wc_alloc_local(&ctx, vt);
            WVar *v = &ctx.vars[ctx.n_vars++]; memset(v, 0, sizeof(*v));
            strcpy(v->name, r->params[p].name); v->local_idx = l; v->is_float = r->params[p].is_float;
        }
        WBuf body; wb_init(&body);
        wc_emit_stmts(&ctx, &body, r->locals, r->n_locals);
        wc_emit_expr(&ctx, &body, r->ret_expr, r->is_float);
        wb_emit_func_body(&codes, r->n_params, ctx.next_local, ctx.local_types, &body);
        wb_free(&body);
    }

    /* main() body */
    ctx.n_vars = 0; ctx.next_local = 0;
    WBuf mbody; wb_init(&mbody);
    wc_emit_stmts(&ctx, &mbody, prog->stmts, prog->n_stmts);
    wb_emit_func_body(&codes, 0, ctx.next_local, ctx.local_types, &mbody);
    wb_free(&mbody);

    /* canvas_ptr / canvas_w / canvas_h / audio_ptr / audio_len */
    uint32_t cvals[5] = { ctx.canvas_off, (uint32_t)ctx.canvas_w, (uint32_t)ctx.canvas_h, ctx.audio_off, (uint32_t)ctx.audio_len };
    for (int k = 0; k < 5; k++) {
        WBuf cb; wb_init(&cb);
        wb_b(&cb, 0x41); wb_sleb(&cb, (int64_t)cvals[k]);
        wb_emit_func_body(&codes, 0, 0, ctx.local_types, &cb);
        wb_free(&cb);
    }

    /* Memory pages (cover high-water mark even after frame arena rewinds!) */
    uint32_t hi = ctx.max_mem_cursor > ctx.mem_cursor ? ctx.max_mem_cursor : ctx.mem_cursor;
    uint32_t total_mem = hi + 65535u;
    uint32_t pages = total_mem / 65536u;
    if (pages < 1) pages = 1;
    wb_uleb(&mems, 1); wb_b(&mems, 0x00); wb_uleb(&mems, pages);

    /* Exports */
    wb_uleb(&exports, 7);
    wb_str(&exports, "memory"); wb_b(&exports, 0x02); wb_uleb(&exports, 0);
    wb_str(&exports, "main"); wb_b(&exports, 0x00); wb_uleb(&exports, (uint64_t)main_func_idx);
    wb_str(&exports, "canvas_ptr"); wb_b(&exports, 0x00); wb_uleb(&exports, (uint64_t)(main_func_idx + 1));
    wb_str(&exports, "canvas_w"); wb_b(&exports, 0x00); wb_uleb(&exports, (uint64_t)(main_func_idx + 2));
    wb_str(&exports, "canvas_h"); wb_b(&exports, 0x00); wb_uleb(&exports, (uint64_t)(main_func_idx + 3));
    wb_str(&exports, "audio_ptr"); wb_b(&exports, 0x00); wb_uleb(&exports, (uint64_t)(main_func_idx + 4));
    wb_str(&exports, "audio_len"); wb_b(&exports, 0x00); wb_uleb(&exports, (uint64_t)(main_func_idx + 5));

    /* Data segment at offset 0 */
    if (ctx.data.len > 0) {
        wb_uleb(&datas, 1);
        wb_b(&datas, 0x00); /* active memory 0 */
        wb_b(&datas, 0x41); wb_sleb(&datas, 0); wb_b(&datas, 0x0B);
        wb_uleb(&datas, ctx.data.len);
        wb_bytes(&datas, ctx.data.buf, ctx.data.len);
    }

    WBuf mod; wb_init(&mod);
    static const uint8_t hdr[8] = {0x00,0x61,0x73,0x6D,0x01,0x00,0x00,0x00};
    wb_bytes(&mod, hdr, 8);
    wb_sec(&mod, 1, &types);
    wb_sec(&mod, 2, &imports);
    wb_sec(&mod, 3, &funcs);
    wb_sec(&mod, 5, &mems);
    wb_sec(&mod, 7, &exports);
    wb_sec(&mod, 10, &codes);
    if (datas.len > 0) wb_sec(&mod, 11, &datas);

    if (out_wasm_bytes) *out_wasm_bytes = mod.len;
    int rc = 0;
    if (!emit_html) {
        FILE *fp = fopen(out_path, "wb");
        if (!fp) rc = -1;
        else { fwrite(mod.buf, 1, mod.len, fp); fclose(fp); }
    } else {
        /* Standalone HTML + embedded base64 WASM zero-dependency web app */
        static const char b64[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        FILE *fp = fopen(out_path, "wb");
        if (!fp) rc = -1;
        else {
            fprintf(fp, "<!doctype html><html lang='tr'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
                    "<title>Jytron v%s Web App</title>"
                    "<style>:root{color-scheme:dark}body{margin:0;background:#070b14;color:#eef2ff;font:14px/1.5 ui-sans-serif,system-ui;padding:20px}"
                    ".hud{display:flex;gap:12px;flex-wrap:wrap;align-items:center;margin-bottom:12px}"
                    ".badge{background:#121b33;border:1px solid #263459;border-radius:8px;padding:4px 10px;font-variant-numeric:tabular-nums}"
                    "button{background:#2563eb;color:#fff;border:0;border-radius:8px;padding:6px 12px;cursor:pointer;font-weight:600}"
                    "pre{background:#0d1426;border:1px solid #1e293b;padding:12px;border-radius:10px;max-height:260px;overflow:auto}"
                    "canvas{image-rendering:pixelated;border:1px solid #334155;border-radius:10px;display:block;margin-top:12px;touch-action:none}</style></head>"
                    "<body><div class='hud'><strong>Jytron v%s WASM</strong><span class='badge' id='meta'>loading...</span>"
                    "<span class='badge' id='fps'></span><button id='btnRun'>Run</button><button id='btnAudio' hidden>Play Audio</button></div>"
                    "<pre id='out'></pre><canvas id='cv' hidden></canvas><script>\n"
                    "const b64='", JYTRON_VERSION, JYTRON_VERSION);
            for (size_t i = 0; i < mod.len; i += 3) {
                uint32_t v = (uint32_t)mod.buf[i] << 16;
                if (i + 1 < mod.len) v |= (uint32_t)mod.buf[i + 1] << 8;
                if (i + 2 < mod.len) v |= (uint32_t)mod.buf[i + 2];
                fputc(b64[(v >> 18) & 63], fp);
                fputc(b64[(v >> 12) & 63], fp);
                fputc((i + 1 < mod.len) ? b64[(v >> 6) & 63] : '=', fp);
                fputc((i + 2 < mod.len) ? b64[v & 63] : '=', fp);
            }
            fprintf(fp, "';\nconst bytes=Uint8Array.from(atob(b64),c=>c.charCodeAt(0));\n"
                    "const td=new TextDecoder(), out=document.getElementById('out'), meta=document.getElementById('meta'), fpsEl=document.getElementById('fps');\n"
                    "const input={keys:new Set(),x:0,y:0,down:false};\n"
                    "addEventListener('keydown',e=>input.keys.add(e.code)); addEventListener('keyup',e=>input.keys.delete(e.code));\n"
                    "let mem, inst;\nconst env={\n"
                    "  out1:(p,n)=>{out.textContent+=td.decode(new Uint8Array(mem.buffer,p,n));},\n"
                    "  out2:(p,n)=>{out.textContent+='[err] '+td.decode(new Uint8Array(mem.buffer,p,n));},\n"
                    "  out_i64:(v)=>{out.textContent+=v.toString()+'\\n';},\n"
                    "  out_f64:(v)=>{out.textContent+=v.toString()+'\\n';}\n};\n"
                    "function render(){\n  out.textContent=''; const t0=performance.now(); inst.exports.main(); const dt=(performance.now()-t0).toFixed(2);\n"
                    "  meta.textContent=`wasm ${bytes.length}B · mem ${mem.buffer.byteLength>>10}KB · ${dt}ms`;\n"
                    "  const w=inst.exports.canvas_w(), h=inst.exports.canvas_h();\n"
                    "  if(w>0&&h>0){const cv=document.getElementById('cv'); cv.hidden=false; cv.width=w; cv.height=h; cv.style.width=Math.min(512,w*4)+'px'; cv.style.height=Math.min(512,h*4)+'px';\n"
                    "    cv.onpointermove=e=>{const r=cv.getBoundingClientRect(); input.x=(e.clientX-r.left)/r.width; input.y=(e.clientY-r.top)/r.height;};\n"
                    "    cv.onpointerdown=()=>input.down=true; cv.onpointerup=()=>input.down=false;\n"
                    "    const ctx=cv.getContext('2d'), img=ctx.createImageData(w,h), p=inst.exports.canvas_ptr(), src=new Uint8Array(mem.buffer,p,w*h*3);\n"
                    "    for(let i=0,j=0;i<w*h;i++,j+=3){img.data[i*4]=src[j];img.data[i*4+1]=src[j+1];img.data[i*4+2]=src[j+2];img.data[i*4+3]=255;} ctx.putImageData(img,0,0);}\n"
                    "  const al=inst.exports.audio_len();\n  if(al>0){const b=document.getElementById('btnAudio'); b.hidden=false; b.onclick=()=>{\n"
                    "    const ac=new AudioContext({sampleRate:44100}), buf=ac.createBuffer(1,al,44100), ch=buf.getChannelData(0);\n"
                    "    const s16=new Int16Array(mem.buffer,inst.exports.audio_ptr(),al); for(let i=0;i<al;i++) ch[i]=s16[i]/32768;\n"
                    "    const src=ac.createBufferSource(); src.buffer=buf; src.connect(ac.destination); src.start();};}\n}\n"
                    "let last=performance.now(), fc=0; function tick(now){fc++; if(now-last>=1000){fpsEl.textContent=fc+' raf/s'; fc=0; last=now;} requestAnimationFrame(tick);}\n"
                    "WebAssembly.instantiate(bytes,{env}).then(({instance})=>{inst=instance; mem=instance.exports.memory; render(); document.getElementById('btnRun').onclick=render; requestAnimationFrame(tick);});\n"
                    "</script></body></html>\n");
            fclose(fp);
        }
    }

    wb_free(&mod); wb_free(&types); wb_free(&imports); wb_free(&funcs);
    wb_free(&exports); wb_free(&codes); wb_free(&mems); wb_free(&datas); wb_free(&ctx.data);
    return rc;
}

#endif /* JYTRON_WASM_H */
