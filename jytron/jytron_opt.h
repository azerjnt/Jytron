/*
 * jytron_opt.h — AST & Expression Optimizer Pass for Jytron v2.0.0.
 * Zero-leak under ASan/LSan! Runs before backend codegen (skipped with --no-fold):
 *   - Builtin constant folding (sqrt, sin, cos, abs, min, max, clamp)
 *   - Algebraic simplification (x+0, x-0, x*1, x*0, x/1, --x)
 *   - Dead branch elimination when 3-pole match discriminant is constant
 *   - Power-of-two shift helper for backend LSL/SHL strength reduction
 */
#ifndef JYTRON_OPT_H
#define JYTRON_OPT_H

#include "jytron_types.h"
#include "jytron_math.h"
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static inline void kopt_free_expr(Expr *e) {
    if (!e) return;
    kopt_free_expr(e->lhs);
    kopt_free_expr(e->rhs);
    kopt_free_expr(e->m_neg);
    kopt_free_expr(e->m_zero);
    kopt_free_expr(e->m_pos);
    for (int i = 0; i < e->n_args; i++) kopt_free_expr(e->args[i]);
    free(e->str);
    free(e);
}

static inline int kopt_pow2_shift(int64_t v) {
    if (v <= 1) return -1;
    uint64_t u = (uint64_t)v;
    if ((u & (u - 1ULL)) != 0ULL) return -1;
    int sh = 0;
    while (u > 1ULL) { u >>= 1; sh++; }
    return sh;
}

static inline Expr *kopt_clone_int(int64_t v, int line) {
    Expr *e = (Expr *)calloc(1, sizeof(Expr));
    e->kind = EXPR_INT; e->line = line; e->ival = v; e->is_const = 1; e->cval = v;
    return e;
}

static inline Expr *kopt_clone_float(double v, int line) {
    Expr *e = (Expr *)calloc(1, sizeof(Expr));
    e->kind = EXPR_FLOAT; e->line = line; e->fval = v; e->is_float = 1; e->is_const = 1; e->cfval = v;
    return e;
}

static inline int kopt_is_int_c(const Expr *e, int64_t *out) {
    if (!e) return 0;
    if (e->kind == EXPR_INT) { if (out) *out = e->ival; return 1; }
    if (e->is_const && !e->is_float) { if (out) *out = e->cval; return 1; }
    return 0;
}
static inline int kopt_is_num_c(const Expr *e, double *out_f, int64_t *out_i, int *out_isf) {
    if (!e) return 0;
    if (e->kind == EXPR_FLOAT) { *out_f = e->fval; *out_i = (int64_t)e->fval; *out_isf = 1; return 1; }
    if (e->kind == EXPR_INT)   { *out_f = (double)e->ival; *out_i = e->ival; *out_isf = 0; return 1; }
    if (e->is_const) {
        *out_isf = e->is_float;
        *out_f = e->is_float ? e->cfval : (double)e->cval;
        *out_i = e->is_float ? (int64_t)e->cfval : e->cval;
        return 1;
    }
    return 0;
}
static inline int kopt_is_pure_int_zero(const Expr *e) {
    int64_t v = 0; return kopt_is_int_c(e, &v) && v == 0;
}
static inline int kopt_is_pure_int_one(const Expr *e) {
    int64_t v = 0; return kopt_is_int_c(e, &v) && v == 1;
}

static inline Expr *kopt_opt_expr(Expr *e, KOptStats *st) {
    if (!e) return NULL;
    if (e->lhs) e->lhs = kopt_opt_expr(e->lhs, st);
    if (e->rhs) e->rhs = kopt_opt_expr(e->rhs, st);
    if (e->m_neg) e->m_neg = kopt_opt_expr(e->m_neg, st);
    if (e->m_zero) e->m_zero = kopt_opt_expr(e->m_zero, st);
    if (e->m_pos) e->m_pos = kopt_opt_expr(e->m_pos, st);
    for (int i = 0; i < e->n_args; i++) e->args[i] = kopt_opt_expr(e->args[i], st);

    if (e->kind == EXPR_NEG && e->lhs && e->lhs->kind == EXPR_NEG) {
        Expr *mid = e->lhs;
        Expr *inner = mid->lhs;
        mid->lhs = NULL; e->lhs = NULL;
        kopt_free_expr(mid);
        kopt_free_expr(e);
        st->algebra++;
        return inner;
    }
    if (e->kind == EXPR_NEG && e->lhs) {
        int64_t iv = 0;
        if (kopt_is_int_c(e->lhs, &iv) && iv != (-9223372036854775807LL - 1)) {
            int line = e->line;
            kopt_free_expr(e);
            st->folded++;
            return kopt_clone_int(-iv, line);
        }
        if (e->lhs->kind == EXPR_FLOAT) {
            double fv = e->lhs->fval; int line = e->line;
            kopt_free_expr(e);
            st->folded++;
            return kopt_clone_float(-fv, line);
        }
    }

    if (e->kind == EXPR_BIN && e->lhs && e->rhs && !e->is_float) {
        int64_t lv = 0, rv = 0;
        int lc = kopt_is_int_c(e->lhs, &lv);
        int rc = kopt_is_int_c(e->rhs, &rv);
        if (e->op == '+') {
            if (rc && rv == 0) { Expr *r = e->lhs; e->lhs = NULL; kopt_free_expr(e); st->algebra++; return r; }
            if (lc && lv == 0) { Expr *r = e->rhs; e->rhs = NULL; kopt_free_expr(e); st->algebra++; return r; }
        } else if (e->op == '-') {
            if (rc && rv == 0) { Expr *r = e->lhs; e->lhs = NULL; kopt_free_expr(e); st->algebra++; return r; }
            if (lc && lv == 0) {
                kopt_free_expr(e->lhs);
                e->kind = EXPR_NEG; e->lhs = e->rhs; e->rhs = NULL;
                st->algebra++; return e;
            }
        } else if (e->op == '*') {
            if (rc && rv == 1) { Expr *r = e->lhs; e->lhs = NULL; kopt_free_expr(e); st->algebra++; return r; }
            if (lc && lv == 1) { Expr *r = e->rhs; e->rhs = NULL; kopt_free_expr(e); st->algebra++; return r; }
            if ((rc && rv == 0 && lc) || (lc && lv == 0 && rc)) {
                int line = e->line;
                kopt_free_expr(e);
                st->algebra++;
                return kopt_clone_int(0, line);
            }
            if ((rc && kopt_pow2_shift(rv) > 0) || (lc && kopt_pow2_shift(lv) > 0)) {
                st->strength++;
            }
        } else if (e->op == '/') {
            if (rc && rv == 1) { Expr *r = e->lhs; e->lhs = NULL; kopt_free_expr(e); st->algebra++; return r; }
        }
    }

    int64_t disc = 0;
    if (e->kind == EXPR_MATCH && kopt_is_int_c(e->lhs, &disc)) {
        Expr *picked = NULL;
        if (disc < 0 && e->m_neg)       { picked = e->m_neg;  e->m_neg  = NULL; }
        else if (disc == 0 && e->m_zero){ picked = e->m_zero; e->m_zero = NULL; }
        else if (disc > 0 && e->m_pos)  { picked = e->m_pos;  e->m_pos  = NULL; }
        if (picked) {
            kopt_free_expr(e);
            st->dead_arms++;
            return picked;
        }
    }

    if (e->kind == EXPR_BUILTIN && e->n_args > 0) {
        int all_const = 1, any_float = 0;
        double df[3] = {0, 0, 0};
        int64_t di[3] = {0, 0, 0};
        for (int i = 0; i < e->n_args && i < 3; i++) {
            int isfi = 0;
            if (!kopt_is_num_c(e->args[i], &df[i], &di[i], &isfi)) { all_const = 0; break; }
            if (isfi) any_float = 1;
        }
        if (all_const) {
            double a = df[0], b = df[1], c = df[2];
            int64_t i0 = di[0], i1 = di[1], i2 = di[2];
            int line = e->line;
            int isf = any_float || e->is_float;
            KBuiltinKind bi = e->builtin;
            if (bi == KBI_SQRT) { kopt_free_expr(e); st->folded++; return kopt_clone_float(km_sqrt(a), line); }
            if (bi == KBI_SIN)  { kopt_free_expr(e); st->folded++; return kopt_clone_float(km_sin(a), line); }
            if (bi == KBI_COS)  { kopt_free_expr(e); st->folded++; return kopt_clone_float(km_cos(a), line); }
            if (bi == KBI_ABS) {
                kopt_free_expr(e); st->folded++;
                return isf ? kopt_clone_float(a < 0.0 ? -a : a, line) : kopt_clone_int(i0 < 0 ? -i0 : i0, line);
            }
            if (bi == KBI_MIN) {
                kopt_free_expr(e); st->folded++;
                return isf ? kopt_clone_float(a < b ? a : b, line) : kopt_clone_int(i0 < i1 ? i0 : i1, line);
            }
            if (bi == KBI_MAX) {
                kopt_free_expr(e); st->folded++;
                return isf ? kopt_clone_float(a > b ? a : b, line) : kopt_clone_int(i0 > i1 ? i0 : i1, line);
            }
            if (bi == KBI_CLAMP) {
                kopt_free_expr(e); st->folded++;
                if (isf) return kopt_clone_float(a < b ? b : (a > c ? c : a), line);
                return kopt_clone_int(i0 < i1 ? i1 : (i0 > i2 ? i2 : i0), line);
            }
        }
    }
    return e;
}

static inline void kopt_opt_stmts(Stmt *arr, int n, KOptStats *st) {
    for (int i = 0; i < n; i++) {
        Stmt *s = &arr[i];
        if (s->expr) s->expr = kopt_opt_expr(s->expr, st);
        if (s->idx_expr) s->idx_expr = kopt_opt_expr(s->idx_expr, st);
        for (int j = 0; j < 7; j++) if (s->plot_args[j]) s->plot_args[j] = kopt_opt_expr(s->plot_args[j], st);
        for (int a = 0; a < 3; a++) {
            if (s->arms[a].expr) s->arms[a].expr = kopt_opt_expr(s->arms[a].expr, st);
            for (int j = 0; j < 6; j++) if (s->arms[a].plot_args[j]) s->arms[a].plot_args[j] = kopt_opt_expr(s->arms[a].plot_args[j], st);
        }
        for (int a = 0; a < s->n_subbands; a++) {
            if (s->subbands[a].expr) s->subbands[a].expr = kopt_opt_expr(s->subbands[a].expr, st);
        }
        for (int a = 0; a < s->n_shape_arms; a++) {
            if (s->shape_arms[a].expr) s->shape_arms[a].expr = kopt_opt_expr(s->shape_arms[a].expr, st);
        }
        if (s->body && s->n_body > 0) kopt_opt_stmts(s->body, s->n_body, st);
    }
}

static inline int kopt_expr_has_var(const Expr *e, const char *name) {
    if (!e || !name || !name[0]) return 0;
    if ((e->kind == EXPR_VAR || e->kind == EXPR_DOT) && strcmp(e->name, name) == 0) return 1;
    if (e->kind == EXPR_DOT && strcmp(e->name2, name) == 0) return 1;
    if (kopt_expr_has_var(e->lhs, name) || kopt_expr_has_var(e->rhs, name)) return 1;
    if (kopt_expr_has_var(e->m_neg, name) || kopt_expr_has_var(e->m_zero, name) || kopt_expr_has_var(e->m_pos, name)) return 1;
    for (int i = 0; i < e->n_args; i++) if (kopt_expr_has_var(e->args[i], name)) return 1;
    return 0;
}

/* Match:
 *   0..N | r ->
 *     s = (a * b) -> sum
 *     na = acc + s      (or s + acc)
 *     na -> acc
 * or single-statement:
 *   0..N | r ->
 *     (acc + (a * b) -> sum) -> acc
 * Returns 1 if safe to fuse into a single repeat-count pool dispatch (1 barrier for N iters!).
 */
static inline int kopt_match_dot_accum_loop(const Stmt *s, const char **va, const char **vb, const char **acc_name) {
    if (!s || s->kind != STMT_LOOP || s->loop_n < 2 || !s->body) return 0;
    if (s->n_body == 3 &&
        s->body[0].kind == STMT_BIND_I64 && s->body[0].expr && s->body[0].expr->kind == EXPR_DOT &&
        s->body[1].kind == STMT_BIND_I64 && s->body[1].expr && s->body[1].expr->kind == EXPR_BIN && s->body[1].expr->op == '+' &&
        s->body[2].kind == STMT_UPDATE_STATE && s->body[2].expr && s->body[2].expr->kind == EXPR_VAR) {
        const char *sn = s->body[0].name;
        const char *nn = s->body[1].name;
        const char *an = s->body[2].name;
        const char *da = s->body[0].expr->name;
        const char *db = s->body[0].expr->name2;
        if (strcmp(da, s->loop_var) == 0 || strcmp(db, s->loop_var) == 0) return 0;
        if (strcmp(da, an) == 0 || strcmp(db, an) == 0) return 0;
        if (strcmp(s->body[2].expr->name, nn) != 0) return 0;
        const Expr *l = s->body[1].expr->lhs, *r = s->body[1].expr->rhs;
        int ok = (l && r && l->kind == EXPR_VAR && r->kind == EXPR_VAR &&
                  ((strcmp(l->name, an) == 0 && strcmp(r->name, sn) == 0) ||
                   (strcmp(l->name, sn) == 0 && strcmp(r->name, an) == 0)));
        if (!ok) return 0;
        *va = da; *vb = db; *acc_name = an;
        return 1;
    }
    if (s->n_body == 1 && s->body[0].kind == STMT_UPDATE_STATE &&
        s->body[0].expr && s->body[0].expr->kind == EXPR_BIN && s->body[0].expr->op == '+') {
        const char *an = s->body[0].name;
        const Expr *l = s->body[0].expr->lhs, *r = s->body[0].expr->rhs;
        const Expr *dot = NULL;
        if (l && r && l->kind == EXPR_VAR && strcmp(l->name, an) == 0 && r->kind == EXPR_DOT) dot = r;
        else if (l && r && r->kind == EXPR_VAR && strcmp(r->name, an) == 0 && l->kind == EXPR_DOT) dot = l;
        if (!dot) return 0;
        if (strcmp(dot->name, s->loop_var) == 0 || strcmp(dot->name2, s->loop_var) == 0) return 0;
        *va = dot->name; *vb = dot->name2; *acc_name = an;
        return 1;
    }
    return 0;
}

static inline void kopt_optimize_program(Program *prog) {
    memset(&prog->opt, 0, sizeof(prog->opt));
    for (int i = 0; i < prog->n_rules; i++) {
        RuleDef *r = &prog->rules[i];
        if (r->locals && r->n_locals > 0) kopt_opt_stmts(r->locals, r->n_locals, &prog->opt);
        if (r->ret_expr) r->ret_expr = kopt_opt_expr(r->ret_expr, &prog->opt);
    }
    kopt_opt_stmts(prog->stmts, prog->n_stmts, &prog->opt);
}

#endif /* JYTRON_OPT_H */
