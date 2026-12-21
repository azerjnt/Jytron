/*
 * Jytron Standalone Native Runtime & VM (C11, zero Python, zero external deps).
 * Implements the full Jytron v19 language: lexer, bytecode compiler, stack VM,
 * interactive REPL, inline `-c`, FIPS 180-4 SHA-256, and bit-exact IEEE-754
 * binary32 FMA/SDOT kernels (`kalite("kayıpsız" | "hızlı")`).
 */
#define _POSIX_C_SOURCE 200809L

#include <ctype.h>
#include <errno.h>
#include <fenv.h>
#include <inttypes.h>
#include <limits.h>
#include <math.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include "sha256.h"

#define JYTRON_VERSION "1.0.0"

/* ---------------- Opcodes (matches jytron.py 0..42) ---------------- */
enum Op {
    OP_PUSH = 0, OP_LOAD, OP_STORE, OP_ADD, OP_SUB, OP_MUL, OP_DIV, OP_VEC,
    OP_CALL, OP_PRINT, OP_NEG, OP_JMP, OP_JZ, OP_LT, OP_GT, OP_EQ, OP_LE,
    OP_GE, OP_NE, OP_RET, OP_DIM, OP_ALOAD, OP_ASTORE, OP_PDIM, OP_I8DIM,
    OP_NOKTA4, OP_MATVEC4, OP_KATMAN4F, OP_KAT2, OP_YUKLE, OP_PRINTS, OP_PUTB,
    OP_MATMUL4, OP_SMATVEC4, OP_TOPK, OP_MATVEC4E, OP_HDIM, OP_P8DIM,
    OP_MATVEC8, OP_MATMUL8, OP_FDIM, OP_TR_OP, OP_TR_EXPR
};

static const char *OP_NAMES[] = {
    "PUSH","LOAD","STORE","ADD","SUB","MUL","DIV","VEC","CALL","PRINT","NEG",
    "JMP","JZ","LT","GT","EQ","LE","GE","NE","RET","DIM","ALOAD","ASTORE",
    "PDIM","I8DIM","NOKTA4","MATVEC4","KATMAN4F","KAT2","YUKLE","PRINTS",
    "PUTB","MATMUL4","SMATVEC4","TOPK","MATVEC4E","HDIM","P8DIM","MATVEC8",
    "MATMUL8","FDIM","TR_OP","TR_EXPR"
};

static const int8_t JY_TABLO[16] = {
    -127, -98, -76, -58, -41, -26, -13, 0,
      13,  26,  41,  58,  76,  98, 127, 0
};

/* ---------------- Helpers ---------------- */
static void die(int code, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vfprintf(stderr, fmt, ap);
    va_end(ap);
    fputc('\n', stderr);
    exit(code);
}

static void *xmalloc(size_t n) {
    void *p = malloc(n ? n : 1);
    if (!p) die(2, "bellek yetersiz (%zu bayt)", n);
    return p;
}

static void *xcalloc(size_t cnt, size_t sz) {
    void *p = calloc(cnt ? cnt : 1, sz ? sz : 1);
    if (!p) die(2, "bellek yetersiz (%zu x %zu bayt)", cnt, sz);
    return p;
}

static void *xrealloc(void *ptr, size_t n) {
    void *p = realloc(ptr, n ? n : 1);
    if (!p) die(2, "bellek yetersiz (%zu bayt)", n);
    return p;
}

static char *xstrdup(const char *s) {
    size_t n = strlen(s) + 1;
    char *p = xmalloc(n);
    memcpy(p, s, n);
    return p;
}

static size_t pack_bytes(int64_t n) {
    int64_t blk = n / 32;
    int64_t rem = n % 32;
    return (size_t)(blk * 16 + (rem < 16 ? rem : 16));
}

static uint16_t read_u16_le(const uint8_t *p) {
    return (uint16_t)p[0] | ((uint16_t)p[1] << 8);
}

static uint32_t read_u32_le(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static uint64_t read_u64_le(const uint8_t *p) {
    return (uint64_t)read_u32_le(p) | ((uint64_t)read_u32_le(p + 4) << 32);
}

static void write_u32_le(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFU);
    p[1] = (uint8_t)((v >> 8) & 0xFFU);
    p[2] = (uint8_t)((v >> 16) & 0xFFU);
    p[3] = (uint8_t)((v >> 24) & 0xFFU);
}

static void write_u64_le(uint8_t *p, uint64_t v) {
    write_u32_le(p, (uint32_t)(v & 0xFFFFFFFFULL));
    write_u32_le(p + 4, (uint32_t)(v >> 32));
}

static float jy_f16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000U) << 16;
    uint32_t exp  = (h >> 10) & 0x1FU;
    uint32_t mant = h & 0x03FFU;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400U) == 0) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x03FFU;
            bits = sign | ((exp + 127 - 15) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000U | (mant << 13);
    } else {
        bits = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float out;
    memcpy(&out, &bits, 4);
    return out;
}

static float jy_f32_round(double x) {
    return (float)x;
}

static int32_t jy_sat_i32(float t) {
    if (isnan(t)) return 0;
    if (t >= 2147483648.0f) return 2147483647;
    if (t <= -2147483648.0f) return (int32_t)-2147483648LL;
    return (int32_t)nearbyintf(t);
}

static int jy_is_hex64(const char *s) {
    if (!s || strlen(s) != 64) return 0;
    for (int i = 0; i < 64; i++) {
        char c = s[i];
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return 0;
    }
    return 1;
}

static int64_t jy_monotonic_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (int64_t)ts.tv_sec * 1000000000LL + (int64_t)ts.tv_nsec;
}

static const char *tr_alias(const char *id) {
    static const char *const pairs[][2] = {
        {"print", "yaz"}, {"if", "eger"}, {"else", "degilse"}, {"end", "son"},
        {"while", "tekrar"}, {"return", "don"}, {"array", "dizi"},
        {"pack", "paket"}, {"pack8", "paket8"}, {"load", "yukle"},
        {"half", "yarim"}, {"f32", "tek"}, {"read_bin", "dosya_oku"},
        {"write_bin", "dosya_yaz"}, {"lin8", "dogrusal8"}, {"add_f", "topla_f"},
        {"silu_mul", "silu_carp"}, {"quant8", "nicem8"}, {"embed8", "gom8"},
        {"kv_write", "kv_yaz"}, {"clock_ns", "saat_ns"}
    };
    for (size_t i = 0; i < sizeof(pairs) / sizeof(pairs[0]); i++) {
        if (strcmp(id, pairs[i][0]) == 0) return pairs[i][1];
    }
    return id;
}

static bool is_builtin_name(const char *id) {
    static const char *const names[] = {
        "topla", "nokta", "uzunluk", "int", "float",
        "matmul", "kuantla", "bayt", "boyut16", "rastgele", "hata"
    };
    for (size_t i = 0; i < sizeof(names) / sizeof(names[0]); i++) {
        if (strcmp(id, names[i]) == 0) return true;
    }
    return false;
}

typedef struct {
    const char *name;
    int n_str, n_id, n_ex;
} TrSpec;

static const TrSpec TR_STMTS[] = {
    {"dosya_oku",     1, 1, 2},
    {"dosya_oku_sha", 2, 1, 2},
    {"dosya_yaz",     1, 1, 1},
    {"kalite",        1, 0, 0},
    {"gom8",          0, 2, 5},
    {"rmsnorm",       0, 3, 4},
    {"rmsnorm_e",     0, 3, 5},
    {"nicem8",        0, 3, 3},
    {"dogrusal8",     0, 4, 7},
    {"rope",          0, 3, 4},
    {"kv_yaz",        0, 4, 4},
    {"gqa",           0, 5, 6},
    {"silu_carp",     0, 2, 1},
    {"softmax",       0, 2, 1},
    {"topla_f",       0, 2, 1},
    {"topkf_tek",     0, 3, 2},
    {"u8_yaz",        0, 1, 2},
    {"u32_yaz",       0, 1, 2},
    {"u64_yaz",       0, 1, 2},
    {NULL, 0, 0, 0}
};

static const TrSpec *find_tr_stmt(const char *name) {
    for (int i = 0; TR_STMTS[i].name; i++) {
        if (strcmp(TR_STMTS[i].name, name) == 0) return &TR_STMTS[i];
    }
    return NULL;
}

static const TrSpec TR_EXPRS[] = {
    {"argmax_f", 0, 1, 1},
    {"saat_ns",  0, 0, 0},
    {"u8_oku",   0, 1, 1},
    {"u32_oku",  0, 1, 1},
    {"u64_oku",  0, 1, 1},
    {NULL, 0, 0, 0}
};

static const TrSpec *find_tr_expr(const char *name) {
    for (int i = 0; TR_EXPRS[i].name; i++) {
        if (strcmp(TR_EXPRS[i].name, name) == 0) return &TR_EXPRS[i];
    }
    return NULL;
}

/* ---------------- Tokens & Lexer ---------------- */
typedef enum { TOK_END = 0, TOK_NUM, TOK_ID, TOK_STR, TOK_SYM } TokKind;

typedef struct {
    TokKind kind;
    bool is_flt;
    int64_t ival;
    double fval;
    char *text;
} Token;

typedef struct {
    Token *items;
    size_t len, cap;
} TokList;

static void toklist_free(TokList *tl) {
    for (size_t i = 0; i < tl->len; i++) free(tl->items[i].text);
    free(tl->items);
    tl->items = NULL;
    tl->len = tl->cap = 0;
}

static void toklist_push(TokList *tl, Token t) {
    if (tl->len == tl->cap) {
        tl->cap = tl->cap ? tl->cap * 2 : 16;
        tl->items = xrealloc(tl->items, tl->cap * sizeof(Token));
    }
    tl->items[tl->len++] = t;
}

static void lex_line(const char *line, TokList *out) {
    size_t raw_len = strlen(line);
    char *buf = xmalloc(raw_len + 1);
    bool in_str = false, esc = false;
    size_t cut = raw_len;
    for (size_t i = 0; i < raw_len; i++) {
        char ch = line[i];
        if (in_str) {
            if (esc) esc = false;
            else if (ch == '\\') esc = true;
            else if (ch == '"') in_str = false;
        } else {
            if (ch == '"') in_str = true;
            else if (ch == '#') { cut = i; break; }
        }
    }
    memcpy(buf, line, cut);
    buf[cut] = '\0';
    char *p = buf;
    while (*p && isspace((unsigned char)*p)) p++;
    size_t plen = strlen(p);
    while (plen > 0 && isspace((unsigned char)p[plen - 1])) p[--plen] = '\0';

    while (*p) {
        while (*p && isspace((unsigned char)*p)) p++;
        if (!*p) break;
        if (isdigit((unsigned char)*p)) {
            char *start = p;
            bool is_flt = false;
            while (isdigit((unsigned char)*p)) p++;
            if (*p == '.') {
                is_flt = true;
                p++;
                while (isdigit((unsigned char)*p)) p++;
            }
            size_t n = (size_t)(p - start);
            char *num = xmalloc(n + 1);
            memcpy(num, start, n);
            num[n] = '\0';
            Token t = {0};
            t.kind = TOK_NUM;
            t.is_flt = is_flt;
            if (is_flt) t.fval = strtod(num, NULL);
            else t.ival = strtoll(num, NULL, 10);
            free(num);
            toklist_push(out, t);
        } else if (isalpha((unsigned char)*p) || *p == '_') {
            char *start = p;
            while (isalnum((unsigned char)*p) || *p == '_') p++;
            size_t n = (size_t)(p - start);
            char *id = xmalloc(n + 1);
            memcpy(id, start, n);
            id[n] = '\0';
            const char *canon = tr_alias(id);
            Token t = {0};
            t.kind = TOK_ID;
            t.text = xstrdup(canon);
            free(id);
            toklist_push(out, t);
        } else if (*p == '"') {
            p++;
            char *start = p;
            while (*p && *p != '"') p++;
            size_t n = (size_t)(p - start);
            char *st = xmalloc(n + 1);
            memcpy(st, start, n);
            st[n] = '\0';
            if (*p == '"') p++;
            Token t = {0};
            t.kind = TOK_STR;
            t.text = st;
            toklist_push(out, t);
        } else {
            char sym[3] = {0};
            if ((p[0] == '=' || p[0] == '!' || p[0] == '<' || p[0] == '>') && p[1] == '=') {
                sym[0] = p[0]; sym[1] = p[1];
                p += 2;
            } else {
                sym[0] = p[0];
                p += 1;
            }
            Token t = {0};
            t.kind = TOK_SYM;
            t.text = xstrdup(sym);
            toklist_push(out, t);
        }
    }
    free(buf);
}

/* ---------------- Bytecode IR ---------------- */
typedef struct {
    enum Op op;
    bool is_flt;
    int64_t ival;
    double fval;
    int64_t n_arg;
    int64_t n_arg2;
    int flags; /* bit0: flt('f'), bit1: prs('s'), bit2: s64('64'), bit3: row('r'), bit4: kat2 'c' */
    char *s0;
    char *s1;
    char **names;
    size_t n_names;
} Instr;

typedef struct {
    char *name;
    size_t entry;
    char **params;
    size_t n_params;
} FuncDef;

typedef enum { BLK_EGER = 0, BLK_DEGILSE, BLK_TEKRAR, BLK_FN } BlockKind;

typedef struct {
    BlockKind kind;
    size_t start;
    size_t jmp_idx;
} Block;

typedef struct {
    Instr *code;
    size_t code_len, code_cap;
    FuncDef *funcs;
    size_t func_len, func_cap;
    Block *blocks;
    size_t block_len, block_cap;
    bool repl_mode;
    char err[256];
} Prog;

static void prog_init(Prog *pr) {
    memset(pr, 0, sizeof(*pr));
}

static size_t prog_emit(Prog *pr, Instr ins) {
    if (pr->code_len == pr->code_cap) {
        pr->code_cap = pr->code_cap ? pr->code_cap * 2 : 64;
        pr->code = xrealloc(pr->code, pr->code_cap * sizeof(Instr));
    }
    pr->code[pr->code_len] = ins;
    return pr->code_len++;
}

static void prog_patch(Prog *pr, size_t idx) {
    pr->code[idx].ival = (int64_t)pr->code_len;
}

static FuncDef *prog_find_func(Prog *pr, const char *name) {
    for (size_t i = 0; i < pr->func_len; i++) {
        if (strcmp(pr->funcs[i].name, name) == 0) return &pr->funcs[i];
    }
    return NULL;
}

static void prog_free(Prog *pr) {
    for (size_t i = 0; i < pr->code_len; i++) {
        free(pr->code[i].s0);
        free(pr->code[i].s1);
        for (size_t j = 0; j < pr->code[i].n_names; j++) free(pr->code[i].names[j]);
        free(pr->code[i].names);
    }
    free(pr->code);
    for (size_t i = 0; i < pr->func_len; i++) {
        free(pr->funcs[i].name);
        for (size_t j = 0; j < pr->funcs[i].n_params; j++) free(pr->funcs[i].params[j]);
        free(pr->funcs[i].params);
    }
    free(pr->funcs);
    free(pr->blocks);
    memset(pr, 0, sizeof(*pr));
}

/* ---------------- Parser ---------------- */
typedef struct {
    const TokList *tl;
    size_t pos;
    Prog *pr;
    bool failed;
} Parser;

static void p_err(Parser *ps, const char *fmt, ...) {
    if (ps->failed) return;
    ps->failed = true;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(ps->pr->err, sizeof(ps->pr->err), fmt, ap);
    va_end(ap);
}

static Token p_peek(const Parser *ps, size_t off) {
    if (ps->pos + off < ps->tl->len) return ps->tl->items[ps->pos + off];
    Token end = {0};
    end.kind = TOK_END;
    return end;
}

static Token p_next(Parser *ps) {
    Token t = p_peek(ps, 0);
    if (ps->pos < ps->tl->len) ps->pos++;
    return t;
}

static bool p_is_sym(Token t, const char *s) {
    return t.kind == TOK_SYM && t.text && strcmp(t.text, s) == 0;
}

static bool p_is_id(Token t, const char *s) {
    return t.kind == TOK_ID && t.text && strcmp(t.text, s) == 0;
}

static bool p_expect_sym(Parser *ps, const char *s) {
    Token t = p_next(ps);
    if (!p_is_sym(t, s)) {
        p_err(ps, "'%s' bekleniyordu, '%s' bulundu", s, t.text ? t.text : "END");
        return false;
    }
    return true;
}

static char *p_expect_id(Parser *ps, const char *ctx) {
    Token t = p_next(ps);
    if (t.kind != TOK_ID) {
        p_err(ps, "%s: tanimlayici bekleniyordu", ctx);
        return NULL;
    }
    return xstrdup(t.text);
}

static void p_cond(Parser *ps);
static void p_expr(Parser *ps);

static int p_args(Parser *ps, const char *closer) {
    int n = 0;
    if (!p_is_sym(p_peek(ps, 0), closer)) {
        p_expr(ps);
        if (ps->failed) return 0;
        n = 1;
        while (p_is_sym(p_peek(ps, 0), ",")) {
            p_next(ps);
            p_expr(ps);
            if (ps->failed) return 0;
            n++;
        }
    }
    p_expect_sym(ps, closer);
    return n;
}

static void p_atom(Parser *ps) {
    if (ps->failed) return;
    Token t = p_next(ps);
    if (t.kind == TOK_NUM) {
        Instr ins = {0};
        ins.op = OP_PUSH;
        ins.is_flt = t.is_flt;
        ins.ival = t.ival;
        ins.fval = t.fval;
        prog_emit(ps->pr, ins);
    } else if (t.kind == TOK_ID) {
        if (p_is_sym(p_peek(ps, 0), "(")) {
            p_next(ps);
            if (strcmp(t.text, "nokta4") == 0) {
                char *w = p_expect_id(ps, "nokta4");
                p_expect_sym(ps, ",");
                char *x = p_expect_id(ps, "nokta4");
                p_expect_sym(ps, ",");
                p_cond(ps);
                if (p_is_sym(p_peek(ps, 0), ",")) {
                    p_next(ps);
                    p_cond(ps);
                    if (p_is_sym(p_peek(ps, 0), ",")) {
                        p_next(ps);
                        p_cond(ps);
                    } else {
                        Instr z = {0}; z.op = OP_PUSH; prog_emit(ps->pr, z);
                    }
                } else {
                    Instr z = {0}; z.op = OP_PUSH; prog_emit(ps->pr, z); prog_emit(ps->pr, z);
                }
                p_expect_sym(ps, ")");
                if (ps->failed) { free(w); free(x); return; }
                Instr ins = {0};
                ins.op = OP_NOKTA4;
                ins.s0 = w; ins.s1 = x;
                prog_emit(ps->pr, ins);
            } else {
                const TrSpec *sp = find_tr_expr(t.text);
                if (sp) {
                    Instr ins = {0};
                    ins.op = OP_TR_EXPR;
                    ins.s0 = xstrdup(t.text);
                    ins.n_arg = sp->n_ex;
                    if (sp->n_id > 0) {
                        ins.names = xcalloc((size_t)sp->n_id, sizeof(char *));
                        ins.n_names = (size_t)sp->n_id;
                        for (int j = 0; j < sp->n_id; j++) {
                            if (j) p_expect_sym(ps, ",");
                            ins.names[j] = p_expect_id(ps, t.text);
                        }
                    }
                    for (int j = 0; j < sp->n_ex; j++) {
                        if (sp->n_id || j) p_expect_sym(ps, ",");
                        p_cond(ps);
                    }
                    p_expect_sym(ps, ")");
                    if (ps->failed) {
                        free(ins.s0);
                        for (size_t j = 0; j < ins.n_names; j++) free(ins.names[j]);
                        free(ins.names);
                        return;
                    }
                    prog_emit(ps->pr, ins);
                } else {
                    int n = p_args(ps, ")");
                    if (ps->failed) return;
                    Instr ins = {0};
                    ins.op = OP_CALL;
                    ins.s0 = xstrdup(t.text);
                    ins.n_arg = n;
                    prog_emit(ps->pr, ins);
                }
            }
        } else if (p_is_sym(p_peek(ps, 0), "[")) {
            p_next(ps);
            p_cond(ps);
            p_expect_sym(ps, "]");
            Instr ins = {0};
            ins.op = OP_ALOAD;
            ins.s0 = xstrdup(t.text);
            prog_emit(ps->pr, ins);
        } else {
            Instr ins = {0};
            ins.op = OP_LOAD;
            ins.s0 = xstrdup(t.text);
            prog_emit(ps->pr, ins);
        }
    } else if (p_is_sym(t, "(")) {
        p_cond(ps);
        p_expect_sym(ps, ")");
    } else if (p_is_sym(t, "[")) {
        int n = p_args(ps, "]");
        Instr ins = {0};
        ins.op = OP_VEC;
        ins.n_arg = n;
        prog_emit(ps->pr, ins);
    } else if (p_is_sym(t, "-")) {
        p_atom(ps);
        Instr ins = {0};
        ins.op = OP_NEG;
        prog_emit(ps->pr, ins);
    } else {
        p_err(ps, "beklenmeyen '%s'", t.text ? t.text : "END");
    }
}

static void p_term(Parser *ps) {
    p_atom(ps);
    while (!ps->failed && (p_is_sym(p_peek(ps, 0), "*") || p_is_sym(p_peek(ps, 0), "/"))) {
        Token op = p_next(ps);
        p_atom(ps);
        Instr ins = {0};
        ins.op = (op.text[0] == '*') ? OP_MUL : OP_DIV;
        prog_emit(ps->pr, ins);
    }
}

static void p_expr(Parser *ps) {
    p_term(ps);
    while (!ps->failed && (p_is_sym(p_peek(ps, 0), "+") || p_is_sym(p_peek(ps, 0), "-"))) {
        Token op = p_next(ps);
        p_term(ps);
        Instr ins = {0};
        ins.op = (op.text[0] == '+') ? OP_ADD : OP_SUB;
        prog_emit(ps->pr, ins);
    }
}

static void p_cond(Parser *ps) {
    p_expr(ps);
    if (ps->failed) return;
    Token t = p_peek(ps, 0);
    if (t.kind == TOK_SYM && t.text) {
        enum Op cmp = OP_PUSH;
        if (strcmp(t.text, "<") == 0) cmp = OP_LT;
        else if (strcmp(t.text, ">") == 0) cmp = OP_GT;
        else if (strcmp(t.text, "==") == 0) cmp = OP_EQ;
        else if (strcmp(t.text, "<=") == 0) cmp = OP_LE;
        else if (strcmp(t.text, ">=") == 0) cmp = OP_GE;
        else if (strcmp(t.text, "!=") == 0) cmp = OP_NE;
        if (cmp != OP_PUSH) {
            p_next(ps);
            p_expr(ps);
            Instr ins = {0};
            ins.op = cmp;
            prog_emit(ps->pr, ins);
        }
    }
}

static void push_block(Prog *pr, Block b) {
    if (pr->block_len == pr->block_cap) {
        pr->block_cap = pr->block_cap ? pr->block_cap * 2 : 16;
        pr->blocks = xrealloc(pr->blocks, pr->block_cap * sizeof(Block));
    }
    pr->blocks[pr->block_len++] = b;
}

static void emit_names_instr(Parser *ps, enum Op op, int n_ids, int flags, int64_t n_arg) {
    p_next(ps); p_next(ps);
    Instr ins = {0};
    ins.op = op;
    ins.flags = flags;
    ins.n_arg = n_arg;
    ins.names = xcalloc((size_t)n_ids, sizeof(char *));
    ins.n_names = (size_t)n_ids;
    for (int i = 0; i < n_ids; i++) {
        if (i) p_expect_sym(ps, ",");
        ins.names[i] = p_expect_id(ps, OP_NAMES[op]);
    }
    for (int i = 0; i < (int)n_arg; i++) {
        p_expect_sym(ps, ",");
        p_cond(ps);
    }
    p_expect_sym(ps, ")");
    if (ps->failed) {
        for (size_t i = 0; i < ins.n_names; i++) free(ins.names[i]);
        free(ins.names);
        return;
    }
    prog_emit(ps->pr, ins);
}

static void parse_dim(Parser *ps, enum Op op, int64_t max_n, int64_t mult, const char *label) {
    p_next(ps);
    char *name = p_expect_id(ps, label);
    p_expect_sym(ps, "[");
    Token nt = p_next(ps);
    if (nt.kind != TOK_NUM || nt.is_flt || nt.ival <= 0 || nt.ival > max_n || (mult > 1 && (nt.ival % mult) != 0)) {
        free(name);
        p_err(ps, "%s ad[N]: gecersiz boyut", label);
        return;
    }
    p_expect_sym(ps, "]");
    if (ps->failed) { free(name); return; }
    Instr ins = {0};
    ins.op = op;
    ins.s0 = name;
    ins.ival = nt.ival;
    prog_emit(ps->pr, ins);
}

static bool parse_statement(Parser *ps) {
    Token t = p_peek(ps, 0);
    Token nxt = p_peek(ps, 1);
    Prog *pr = ps->pr;

    if (p_is_id(t, "eger")) {
        p_next(ps);
        p_cond(ps);
        Instr jz = {0}; jz.op = OP_JZ;
        size_t j = prog_emit(pr, jz);
        push_block(pr, (Block){BLK_EGER, 0, j});
    } else if (p_is_id(t, "tekrar")) {
        p_next(ps);
        size_t start = pr->code_len;
        p_cond(ps);
        Instr jz = {0}; jz.op = OP_JZ;
        size_t j = prog_emit(pr, jz);
        push_block(pr, (Block){BLK_TEKRAR, start, j});
    } else if (p_is_id(t, "degilse")) {
        p_next(ps);
        if (pr->block_len == 0 || pr->blocks[pr->block_len - 1].kind != BLK_EGER) {
            p_err(ps, "degilse icin eger yok");
            return false;
        }
        Block b = pr->blocks[--pr->block_len];
        Instr jmp = {0}; jmp.op = OP_JMP;
        size_t j2 = prog_emit(pr, jmp);
        prog_patch(pr, b.jmp_idx);
        push_block(pr, (Block){BLK_DEGILSE, 0, j2});
    } else if (p_is_id(t, "son")) {
        p_next(ps);
        if (pr->block_len == 0) {
            p_err(ps, "son icin acik blok yok");
            return false;
        }
        Block b = pr->blocks[--pr->block_len];
        if (b.kind == BLK_FN) {
            Instr z = {0}; z.op = OP_PUSH; prog_emit(pr, z);
            Instr r = {0}; r.op = OP_RET; prog_emit(pr, r);
            prog_patch(pr, b.jmp_idx);
        } else if (b.kind == BLK_TEKRAR) {
            Instr jmp = {0}; jmp.op = OP_JMP; jmp.ival = (int64_t)b.start;
            prog_emit(pr, jmp);
            prog_patch(pr, b.jmp_idx);
        } else {
            prog_patch(pr, b.jmp_idx);
        }
    } else if (p_is_id(t, "fn")) {
        if (pr->block_len != 0) {
            p_err(ps, "fn tanimlari en ust duzeyde olmali");
            return false;
        }
        p_next(ps);
        char *fname = p_expect_id(ps, "fn");
        if (ps->failed) return false;
        if (is_builtin_name(fname)) {
            free(fname);
            p_err(ps, "built-in function name is reserved");
            return false;
        }
        if (prog_find_func(pr, fname)) {
            free(fname);
            p_err(ps, "function already defined");
            return false;
        }
        p_expect_sym(ps, "(");
        char **params = NULL;
        size_t np = 0;
        if (!p_is_sym(p_peek(ps, 0), ")")) {
            for (;;) {
                char *pn = p_expect_id(ps, "fn param");
                if (ps->failed) {
                    for (size_t i = 0; i < np; i++) free(params[i]);
                    free(params); free(fname);
                    return false;
                }
                for (size_t i = 0; i < np; i++) {
                    if (strcmp(params[i], pn) == 0) {
                        free(pn);
                        for (size_t k = 0; k < np; k++) free(params[k]);
                        free(params); free(fname);
                        p_err(ps, "duplicate function parameter");
                        return false;
                    }
                }
                params = xrealloc(params, (np + 1) * sizeof(char *));
                params[np++] = pn;
                if (!p_is_sym(p_peek(ps, 0), ",")) break;
                p_next(ps);
            }
        }
        p_expect_sym(ps, ")");
        if (ps->failed) {
            for (size_t i = 0; i < np; i++) free(params[i]);
            free(params); free(fname);
            return false;
        }
        Instr jmp = {0}; jmp.op = OP_JMP;
        size_t j = prog_emit(pr, jmp);
        if (pr->func_len == pr->func_cap) {
            pr->func_cap = pr->func_cap ? pr->func_cap * 2 : 16;
            pr->funcs = xrealloc(pr->funcs, pr->func_cap * sizeof(FuncDef));
        }
        pr->funcs[pr->func_len++] = (FuncDef){fname, pr->code_len, params, np};
        push_block(pr, (Block){BLK_FN, 0, j});
    } else if (p_is_id(t, "don")) {
        p_next(ps);
        bool in_fn = false;
        for (size_t i = 0; i < pr->block_len; i++) {
            if (pr->blocks[i].kind == BLK_FN) in_fn = true;
        }
        if (!in_fn) {
            p_err(ps, "return is only valid inside a function");
            return false;
        }
        if (p_peek(ps, 0).kind == TOK_END) {
            p_err(ps, "don: ifade bekleniyordu");
            return false;
        }
        p_cond(ps);
        Instr r = {0}; r.op = OP_RET; prog_emit(pr, r);
    } else if (p_is_id(t, "yaz") && p_is_sym(nxt, "(") && p_peek(ps, 2).kind == TOK_STR) {
        p_next(ps); p_next(ps);
        Token st = p_next(ps);
        p_expect_sym(ps, ")");
        if (!ps->failed) {
            size_t l = strlen(st.text);
            char *s = xmalloc(l + 2);
            memcpy(s, st.text, l);
            s[l] = '\n'; s[l + 1] = '\0';
            Instr ins = {0}; ins.op = OP_PRINTS; ins.s0 = s;
            prog_emit(pr, ins);
        }
    } else if (p_is_id(t, "yaz") && p_is_sym(nxt, "(")) {
        p_next(ps); p_next(ps);
        p_cond(ps);
        p_expect_sym(ps, ")");
        Instr ins = {0}; ins.op = OP_PRINT; prog_emit(pr, ins);
    } else if (p_is_id(t, "putb") && p_is_sym(nxt, "(")) {
        p_next(ps); p_next(ps);
        p_cond(ps);
        p_expect_sym(ps, ")");
        Instr ins = {0}; ins.op = OP_PUTB; prog_emit(pr, ins);
    } else if (p_is_id(t, "nicemle4f") && p_is_sym(nxt, "(")) {
        emit_names_instr(ps, OP_KAT2, 3, 0, 1);
    } else if (p_is_id(t, "cikti4f") && p_is_sym(nxt, "(")) {
        emit_names_instr(ps, OP_KAT2, 4, 16, 1);
    } else if (p_is_id(t, "katman4f") && p_is_sym(nxt, "(")) {
        emit_names_instr(ps, OP_KATMAN4F, 4, 0, 1);
    } else if (p_is_id(t, "yukle") && p_is_sym(nxt, "(")) {
        p_next(ps); p_next(ps);
        Token ft = p_next(ps);
        p_expect_sym(ps, ",");
        Token ht = p_next(ps);
        if (ft.kind != TOK_STR || ht.kind != TOK_STR) {
            p_err(ps, "yukle: dosya adi ve hash dizgi olmali");
            return false;
        }
        Instr ins = {0};
        ins.op = OP_YUKLE;
        ins.s0 = xstrdup(ft.text);
        ins.s1 = xstrdup(ht.text);
        while (p_is_sym(p_peek(ps, 0), ",")) {
            p_next(ps);
            char *nm = p_expect_id(ps, "yukle");
            if (ps->failed) break;
            ins.names = xrealloc(ins.names, (ins.n_names + 1) * sizeof(char *));
            ins.names[ins.n_names++] = nm;
        }
        p_expect_sym(ps, ")");
        if (ins.n_names == 0) p_err(ps, "yukle: en az bir hedef gerekli");
        if (ps->failed) {
            free(ins.s0); free(ins.s1);
            for (size_t i = 0; i < ins.n_names; i++) free(ins.names[i]);
            free(ins.names);
            return false;
        }
        prog_emit(pr, ins);
    } else if (t.kind == TOK_ID && p_is_sym(nxt, "(") &&
               (strcmp(t.text, "matvec4") == 0 || strcmp(t.text, "matvec4f") == 0 ||
                strcmp(t.text, "matvec4s") == 0 || strcmp(t.text, "matvec4f64") == 0 ||
                strcmp(t.text, "matvec4s64") == 0)) {
        int fl = 0;
        if (strstr(t.text, "4s")) fl |= 3;
        else if (strstr(t.text, "4f")) fl |= 1;
        if (strstr(t.text, "64")) fl |= 4;
        p_next(ps); p_next(ps);
        Instr ins = {0}; ins.op = OP_MATVEC4; ins.flags = fl;
        ins.names = xcalloc(4, sizeof(char *)); ins.n_names = 4;
        for (int i = 0; i < 4; i++) { ins.names[i] = p_expect_id(ps, t.text); p_expect_sym(ps, ","); }
        p_cond(ps); p_expect_sym(ps, ","); p_cond(ps);
        if (p_is_sym(p_peek(ps, 0), ",")) { p_next(ps); p_cond(ps); }
        else { Instr one = {0}; one.op = OP_PUSH; one.ival = 1; prog_emit(pr, one); }
        p_expect_sym(ps, ")");
        prog_emit(pr, ins);
    } else if (t.kind == TOK_ID && p_is_sym(nxt, "(") &&
               (strcmp(t.text, "matmul4f") == 0 || strcmp(t.text, "matmul4s") == 0 ||
                strcmp(t.text, "matmul4f64") == 0 || strcmp(t.text, "matmul4s64") == 0)) {
        int fl = strstr(t.text, "4s") ? 3 : 1;
        if (strstr(t.text, "64")) fl |= 4;
        p_next(ps); p_next(ps);
        Instr ins = {0}; ins.op = OP_MATMUL4; ins.flags = fl;
        ins.names = xcalloc(4, sizeof(char *)); ins.n_names = 4;
        for (int i = 0; i < 4; i++) { ins.names[i] = p_expect_id(ps, t.text); p_expect_sym(ps, ","); }
        p_cond(ps); p_expect_sym(ps, ","); p_cond(ps); p_expect_sym(ps, ","); p_cond(ps);
        if (p_is_sym(p_peek(ps, 0), ",")) { p_next(ps); p_cond(ps); }
        else { Instr one = {0}; one.op = OP_PUSH; one.ival = 1; prog_emit(pr, one); }
        p_expect_sym(ps, ")");
        prog_emit(pr, ins);
    } else if (t.kind == TOK_ID && p_is_sym(nxt, "(") &&
               (strcmp(t.text, "smatvec4s") == 0 || strcmp(t.text, "smatvec4s64") == 0)) {
        int fl = strstr(t.text, "64") ? 4 : 0;
        emit_names_instr(ps, OP_SMATVEC4, 4, fl, 2);
    } else if (t.kind == TOK_ID && p_is_sym(nxt, "(") &&
               (strcmp(t.text, "topk") == 0 || strcmp(t.text, "topkf") == 0)) {
        int fl = (strcmp(t.text, "topkf") == 0) ? 1 : 0;
        emit_names_instr(ps, OP_TOPK, 3, fl, 2);
    } else if (t.kind == TOK_ID && p_is_sym(nxt, "(") &&
               (strcmp(t.text, "matvec4e") == 0 || strcmp(t.text, "matvec4e64") == 0)) {
        int fl = strstr(t.text, "64") ? 4 : 0;
        emit_names_instr(ps, OP_MATVEC4E, 4, fl, 4);
    } else if (t.kind == TOK_ID && p_is_sym(nxt, "(") &&
               (strcmp(t.text, "matvec8s64") == 0 || strcmp(t.text, "matvec8r") == 0)) {
        int fl = (strcmp(t.text, "matvec8r") == 0) ? 8 : 4;
        p_next(ps); p_next(ps);
        Instr ins = {0}; ins.op = OP_MATVEC8; ins.flags = fl;
        ins.names = xcalloc(4, sizeof(char *)); ins.n_names = 4;
        for (int i = 0; i < 4; i++) { ins.names[i] = p_expect_id(ps, t.text); p_expect_sym(ps, ","); }
        p_cond(ps); p_expect_sym(ps, ","); p_cond(ps);
        if (p_is_sym(p_peek(ps, 0), ",")) { p_next(ps); p_cond(ps); }
        else { Instr one = {0}; one.op = OP_PUSH; one.ival = 1; prog_emit(pr, one); }
        p_expect_sym(ps, ")");
        prog_emit(pr, ins);
    } else if (t.kind == TOK_ID && p_is_sym(nxt, "(") &&
               (strcmp(t.text, "matmul8s64") == 0 || strcmp(t.text, "matmul8r") == 0)) {
        int fl = (strcmp(t.text, "matmul8r") == 0) ? 8 : 4;
        p_next(ps); p_next(ps);
        Instr ins = {0}; ins.op = OP_MATMUL8; ins.flags = fl;
        ins.names = xcalloc(4, sizeof(char *)); ins.n_names = 4;
        for (int i = 0; i < 4; i++) { ins.names[i] = p_expect_id(ps, t.text); p_expect_sym(ps, ","); }
        p_cond(ps); p_expect_sym(ps, ","); p_cond(ps); p_expect_sym(ps, ","); p_cond(ps);
        if (p_is_sym(p_peek(ps, 0), ",")) { p_next(ps); p_cond(ps); }
        else { Instr one = {0}; one.op = OP_PUSH; one.ival = 1; prog_emit(pr, one); }
        p_expect_sym(ps, ")");
        prog_emit(pr, ins);
    } else if (p_is_id(t, "paket8")) {
        parse_dim(ps, OP_P8DIM, 200000000LL, 16, "paket8");
    } else if (p_is_id(t, "tek")) {
        parse_dim(ps, OP_FDIM, 200000000LL, 1, "tek");
    } else if (p_is_id(t, "paket")) {
        parse_dim(ps, OP_PDIM, 100000000LL, 1, "paket");
    } else if (p_is_id(t, "int8")) {
        parse_dim(ps, OP_I8DIM, 100000000LL, 16, "int8");
    } else if (p_is_id(t, "yarim")) {
        parse_dim(ps, OP_HDIM, 100000000LL, 1, "yarim");
    } else if (p_is_id(t, "dizi")) {
        parse_dim(ps, OP_DIM, 1000000LL, 1, "dizi");
    } else if (t.kind == TOK_ID && p_is_sym(nxt, "(") && find_tr_stmt(t.text)) {
        const TrSpec *sp = find_tr_stmt(t.text);
        p_next(ps); p_next(ps);
        Instr ins = {0};
        ins.op = OP_TR_OP;
        ins.s0 = xstrdup(t.text);
        ins.n_arg = sp->n_ex;
        char *strs[2] = {NULL, NULL};
        for (int j = 0; j < sp->n_str; j++) {
            if (j) p_expect_sym(ps, ",");
            Token st = p_next(ps);
            if (st.kind != TOK_STR) { p_err(ps, "%s: dizgi argumani bekleniyordu", t.text); return false; }
            strs[j] = xstrdup(st.text);
        }
        if (sp->n_str > 0) ins.s1 = strs[0];
        if (sp->n_id > 0) {
            ins.names = xcalloc((size_t)(sp->n_id + (sp->n_str > 1 ? 1 : 0)), sizeof(char *));
            ins.n_names = (size_t)sp->n_id;
            for (int j = 0; j < sp->n_id; j++) {
                if (sp->n_str || j) p_expect_sym(ps, ",");
                ins.names[j] = p_expect_id(ps, t.text);
            }
            if (sp->n_str > 1) {
                ins.names[ins.n_names++] = strs[1]; /* second string stored cleanly after ids */
            }
        }
        for (int j = 0; j < sp->n_ex; j++) {
            if (sp->n_str || sp->n_id || j) p_expect_sym(ps, ",");
            p_cond(ps);
        }
        p_expect_sym(ps, ")");
        if (ps->failed) {
            free(ins.s0); free(ins.s1);
            for (size_t i = 0; i < ins.n_names; i++) free(ins.names[i]);
            free(ins.names);
            return false;
        }
        prog_emit(pr, ins);
    } else if (t.kind == TOK_ID && p_is_sym(nxt, "[")) {
        char *name = xstrdup(t.text);
        p_next(ps); p_next(ps);
        p_cond(ps);
        p_expect_sym(ps, "]");
        p_expect_sym(ps, "=");
        p_cond(ps);
        if (ps->failed) { free(name); return false; }
        Instr ins = {0}; ins.op = OP_ASTORE; ins.s0 = name;
        prog_emit(pr, ins);
    } else if (t.kind == TOK_ID && p_is_sym(nxt, "=")) {
        char *name = xstrdup(t.text);
        p_next(ps); p_next(ps);
        p_cond(ps);
        if (ps->failed) { free(name); return false; }
        Instr ins = {0}; ins.op = OP_STORE; ins.s0 = name;
        prog_emit(pr, ins);
    } else if (pr->repl_mode && pr->block_len == 0) {
        /* Convenience in interactive REPL: allow evaluating bare expressions */
        p_cond(ps);
        if (!ps->failed && p_peek(ps, 0).kind == TOK_END) {
            Instr prn = {0}; prn.op = OP_PRINT; prog_emit(pr, prn);
            return true;
        }
        p_err(ps, "anlasilmayan ifade");
        return false;
    } else {
        p_err(ps, "anlasilmayan ifade");
        return false;
    }
    if (!ps->failed && p_peek(ps, 0).kind != TOK_END) {
        p_err(ps, "beklenmeyen '%s'", p_peek(ps, 0).text ? p_peek(ps, 0).text : "TOK");
        return false;
    }
    return !ps->failed;
}

/* ---------------- Runtime Values & Environments ---------------- */
typedef enum { VAL_INT = 0, VAL_FLT, VAL_VEC } ValKind;

struct Vec;
typedef struct {
    ValKind kind;
    int64_t i;
    double f;
    struct Vec *v;
} Val;

typedef struct Vec {
    Val *data;
    size_t len;
    int refs;
} Vec;

static Vec *vec_new(size_t n) {
    Vec *v = xmalloc(sizeof(Vec));
    v->data = n ? xcalloc(n, sizeof(Val)) : NULL;
    v->len = n;
    v->refs = 1;
    return v;
}

static Val val_int(int64_t i) { Val v = {0}; v.kind = VAL_INT; v.i = i; return v; }
static Val val_flt(double f)  { Val v = {0}; v.kind = VAL_FLT; v.f = f; return v; }
static Val val_vec(Vec *vc)   { Val v = {0}; v.kind = VAL_VEC; v.v = vc; return v; }

static Val val_retain(Val x) {
    if (x.kind == VAL_VEC && x.v) x.v->refs++;
    return x;
}

static void val_release(Val x) {
    if (x.kind == VAL_VEC && x.v) {
        x.v->refs--;
        if (x.v->refs <= 0) {
            for (size_t i = 0; i < x.v->len; i++) val_release(x.v->data[i]);
            free(x.v->data);
            free(x.v);
        }
    }
}

static double val_as_dbl(Val x) {
    if (x.kind == VAL_INT) return (double)x.i;
    if (x.kind == VAL_FLT) return x.f;
    die(2, "sayisal deger bekleniyordu");
    return 0.0;
}

static int64_t val_as_i64(Val x) {
    if (x.kind == VAL_INT) return x.i;
    die(2, "tam sayi bekleniyordu");
    return 0;
}

static bool val_truthy(Val x) {
    if (x.kind == VAL_INT) return x.i != 0;
    if (x.kind == VAL_FLT) return x.f != 0.0;
    return x.v && x.v->len > 0;
}

typedef struct {
    char *name;
    Val val;
} VarEntry;

typedef struct {
    VarEntry *items;
    size_t len, cap;
} Env;

static VarEntry *env_find(Env *e, const char *name) {
    for (size_t i = 0; i < e->len; i++) {
        if (strcmp(e->items[i].name, name) == 0) return &e->items[i];
    }
    return NULL;
}

static void env_set(Env *e, const char *name, Val v) {
    VarEntry *ve = env_find(e, name);
    if (ve) {
        Val old = ve->val;
        ve->val = val_retain(v);
        val_release(old);
        return;
    }
    if (e->len == e->cap) {
        e->cap = e->cap ? e->cap * 2 : 16;
        e->items = xrealloc(e->items, e->cap * sizeof(VarEntry));
    }
    e->items[e->len].name = xstrdup(name);
    e->items[e->len].val = val_retain(v);
    e->len++;
}

static void env_free(Env *e) {
    for (size_t i = 0; i < e->len; i++) {
        free(e->items[i].name);
        val_release(e->items[i].val);
    }
    free(e->items);
    e->items = NULL;
    e->len = e->cap = 0;
}

typedef enum { ARR_I64 = 0, ARR_I8, ARR_HALF, ARR_F32, ARR_PAK, ARR_PAK8 } ArrKind;

typedef struct {
    char *name;
    ArrKind kind;
    int64_t len;     /* logical element count */
    size_t nbytes;   /* backing buffer byte size */
    void *data;
} ArrayBuf;

typedef struct {
    size_t pc;
    Env env;
} Frame;

typedef struct {
    const char *name;
    uint64_t count;
} KernelCall;

typedef struct {
    Prog *pr;
    size_t pc;
    Val *st;
    size_t st_len, st_cap;
    Env glob;
    Env *cur_env;
    Frame *frames;
    size_t fr_len, fr_cap;
    ArrayBuf *arrs;
    size_t arr_len, arr_cap;
    int kalite; /* 1 = kayipsiz (default), 0 = hizli */
    /* Metrics */
    uint64_t m_w_read, m_w_skip, m_s_read, m_s_skip, m_a_read, m_a_write;
    uint64_t m_mac, m_mac_skip, m_nz, m_tot;
    KernelCall *kcalls;
    size_t kc_len, kc_cap;
} VM;

static void vm_bump(VM *vm, const char *name) {
    for (size_t i = 0; i < vm->kc_len; i++) {
        if (strcmp(vm->kcalls[i].name, name) == 0) {
            vm->kcalls[i].count++;
            return;
        }
    }
    if (vm->kc_len == vm->kc_cap) {
        vm->kc_cap = vm->kc_cap ? vm->kc_cap * 2 : 16;
        vm->kcalls = xrealloc(vm->kcalls, vm->kc_cap * sizeof(KernelCall));
    }
    vm->kcalls[vm->kc_len++] = (KernelCall){name, 1};
}

static void vm_push(VM *vm, Val v) {
    if (vm->st_len == vm->st_cap) {
        vm->st_cap = vm->st_cap ? vm->st_cap * 2 : 64;
        vm->st = xrealloc(vm->st, vm->st_cap * sizeof(Val));
    }
    vm->st[vm->st_len++] = v;
}

static Val vm_pop(VM *vm) {
    if (vm->st_len == 0) die(2, "yigin bos");
    return vm->st[--vm->st_len];
}

static ArrayBuf *vm_find_arr(VM *vm, const char *name) {
    for (size_t i = 0; i < vm->arr_len; i++) {
        if (strcmp(vm->arrs[i].name, name) == 0) return &vm->arrs[i];
    }
    return NULL;
}

static void vm_alloc_arr(VM *vm, const char *name, ArrKind kind, int64_t len) {
    ArrayBuf *existing = vm_find_arr(vm, name);
    size_t nb = 0;
    if (kind == ARR_I64) nb = (size_t)len * 8;
    else if (kind == ARR_I8) nb = (size_t)len;
    else if (kind == ARR_HALF) nb = (size_t)len * 2;
    else if (kind == ARR_F32) nb = (size_t)len * 4;
    else if (kind == ARR_PAK) nb = pack_bytes(len);
    else if (kind == ARR_PAK8) nb = (size_t)len;
    void *mem = xcalloc(nb, 1);
    if (kind == ARR_PAK) memset(mem, 0x77, nb);
    if (existing) {
        free(existing->data);
        existing->kind = kind;
        existing->len = len;
        existing->nbytes = nb;
        existing->data = mem;
        return;
    }
    if (vm->arr_len == vm->arr_cap) {
        vm->arr_cap = vm->arr_cap ? vm->arr_cap * 2 : 16;
        vm->arrs = xrealloc(vm->arrs, vm->arr_cap * sizeof(ArrayBuf));
    }
    vm->arrs[vm->arr_len++] = (ArrayBuf){xstrdup(name), kind, len, nb, mem};
}

static ArrayBuf *vm_req_arr(VM *vm, const char *name, ArrKind kind, const char *ctx) {
    ArrayBuf *a = vm_find_arr(vm, name);
    if (!a || a->kind != kind) die(2, "%s: gecersiz tampon '%s'", ctx, name);
    return a;
}

/* ---------------- Binary / File Helpers ---------------- */
static void read_exact_at(const char *path, uint8_t *dst, size_t n_bytes, int64_t off, int rc_open, int rc_short) {
    if (off < 0) die(rc_open, "negatif dosya ofseti");
    FILE *f = fopen(path, "rb");
    if (!f) die(rc_open, "dosya acilamadi: %s", path);
    if (off > 0 && fseeko(f, (off_t)off, SEEK_SET) != 0) {
        fclose(f);
        die(rc_open, "seek hatasi: %s", path);
    }
    size_t got = 0;
    while (got < n_bytes) {
        size_t r = fread(dst + got, 1, n_bytes - got, f);
        if (r == 0) {
            if (ferror(f)) { fclose(f); die(rc_open, "okuma hatasi: %s", path); }
            break;
        }
        got += r;
    }
    fclose(f);
    if (got < n_bytes) die(rc_short, "dosya kisa: %s (%zu < %zu)", path, got, n_bytes);
}

static void write_all_file(const char *path, const uint8_t *src, size_t n_bytes) {
    FILE *f = fopen(path, "wb");
    if (!f) die(2, "dosya yazilamadi: %s", path);
    if (n_bytes > 0 && fwrite(src, 1, n_bytes, f) != n_bytes) {
        fclose(f);
        die(2, "yazma hatasi: %s", path);
    }
    if (fclose(f) != 0) die(2, "kapatma hatasi: %s", path);
}

/* ---------------- Numeric / AI Kernels ---------------- */
static int64_t idiv_i64(int64_t a, int64_t b) {
    if (b == 0) die(2, "sifira bolme");
    if (a == INT64_MIN && b == -1) return INT64_MIN;
    return a / b;
}

static Val scalar_op(enum Op op, Val a, Val b) {
    if (a.kind == VAL_INT && b.kind == VAL_INT) {
        if (op == OP_ADD) return val_int((int64_t)((uint64_t)a.i + (uint64_t)b.i));
        if (op == OP_SUB) return val_int((int64_t)((uint64_t)a.i - (uint64_t)b.i));
        if (op == OP_MUL) return val_int((int64_t)((uint64_t)a.i * (uint64_t)b.i));
        if (op == OP_DIV) return val_int(idiv_i64(a.i, b.i));
    }
    double da = val_as_dbl(a), db = val_as_dbl(b);
    if (op == OP_ADD) return val_flt(da + db);
    if (op == OP_SUB) return val_flt(da - db);
    if (op == OP_MUL) return val_flt(da * db);
    if (op == OP_DIV) {
        if (db == 0.0) die(2, "sifira bolme");
        return val_flt(da / db);
    }
    die(2, "bilinmeyen op");
    return val_int(0);
}

static Val bc_op(enum Op op, Val a, Val b) {
    if (a.kind == VAL_VEC && b.kind == VAL_VEC) {
        if (a.v->len != b.v->len) die(2, "vektor boyutlari uyusmuyor");
        Vec *o = vec_new(a.v->len);
        for (size_t i = 0; i < a.v->len; i++) o->data[i] = bc_op(op, a.v->data[i], b.v->data[i]);
        return val_vec(o);
    }
    if (a.kind == VAL_VEC) {
        Vec *o = vec_new(a.v->len);
        for (size_t i = 0; i < a.v->len; i++) o->data[i] = bc_op(op, a.v->data[i], b);
        return val_vec(o);
    }
    if (b.kind == VAL_VEC) {
        Vec *o = vec_new(b.v->len);
        for (size_t i = 0; i < b.v->len; i++) o->data[i] = bc_op(op, a, b.v->data[i]);
        return val_vec(o);
    }
    return scalar_op(op, a, b);
}

static int64_t cmp_val(enum Op op, Val a, Val b) {
    if (a.kind == VAL_INT && b.kind == VAL_INT) {
        switch (op) {
            case OP_LT: return a.i < b.i;
            case OP_GT: return a.i > b.i;
            case OP_EQ: return a.i == b.i;
            case OP_LE: return a.i <= b.i;
            case OP_GE: return a.i >= b.i;
            case OP_NE: return a.i != b.i;
            default: break;
        }
    }
    double da = val_as_dbl(a), db = val_as_dbl(b);
    switch (op) {
        case OP_LT: return da < db;
        case OP_GT: return da > db;
        case OP_EQ: return da == db;
        case OP_LE: return da <= db;
        case OP_GE: return da >= db;
        case OP_NE: return da != db;
        default: break;
    }
    return 0;
}

static void mv4_float_core(
    const uint8_t *pw, const int8_t *xs, const int64_t *ss, int64_t *ys,
    int64_t rr, int64_t kk, int64_t bb, bool prs, int64_t blk,
    size_t w_off, size_t x_off, size_t s_off, size_t y_off
) {
    int64_t nb = kk / 32;
    int64_t nb_s = kk / blk;
    int64_t rep = blk / 32;
    int64_t qn = nb / 4;
    float *acc = xmalloc((size_t)4 * 4 * sizeof(float));

    for (int64_t t = 0; t < bb; t++) {
        const int8_t *xt = xs + x_off + (size_t)(t * kk);
        for (int64_t r = 0; r < rr; r++) {
            memset(acc, 0, 16 * sizeof(float));
            const uint8_t *wr = pw + w_off + (size_t)(r * (kk / 2));
            for (int64_t b = 0; b < nb; b++) {
                int64_t sb = b / rep;
                size_t si = prs ? (s_off + (size_t)(r * nb_s + sb)) : (s_off + (size_t)sb);
                float sc = jy_f16_to_f32((uint16_t)(ss[si] & 0xFFFF));
                const uint8_t *wb = wr + (size_t)(b * 16);
                const int8_t *xb = xt + (size_t)(b * 32);
                int32_t lane[4] = {0, 0, 0, 0};
                for (int c = 0; c < 16; c++) {
                    int ln = c / 4;
                    int lo = JY_TABLO[wb[c] & 15];
                    int hi = JY_TABLO[(wb[c] >> 4) & 15];
                    lane[ln] += lo * xb[c] + hi * xb[16 + c];
                }
                int64_t slot = (b < 4 * qn) ? (b % 4) : 0;
                for (int ln = 0; ln < 4; ln++) {
                    acc[slot * 4 + ln] += (float)lane[ln] * sc;
                }
            }
            float v[4];
            for (int ln = 0; ln < 4; ln++) {
                v[ln] = (acc[0 * 4 + ln] + acc[1 * 4 + ln]) + (acc[2 * 4 + ln] + acc[3 * 4 + ln]);
            }
            float tot = (v[0] + v[1]) + (v[2] + v[3]);
            ys[y_off + (size_t)(t * rr + r)] = (int64_t)jy_sat_i32(tot);
        }
    }
    free(acc);
}

static void op_quant_i8(const float *x, int64_t x_off, int8_t *xq, float *xsc, int64_t xsc_off, int64_t n) {
    float mx = 0.0f;
    for (int64_t i = 0; i < n; i++) {
        float a = fabsf(x[x_off + i]);
        if (a > mx) mx = a;
    }
    float sc = (mx > 0.0f) ? (mx / 127.0f) : 1.0f;
    float inv = (mx > 0.0f) ? (127.0f / mx) : 0.0f;
    xsc[xsc_off] = sc;
    for (int64_t i = 0; i < n; i++) {
        float v = x[x_off + i] * inv;
        int q = (int)nearbyintf(v);
        if (q < -127) q = -127;
        if (q > 127) q = 127;
        xq[i] = (int8_t)q;
    }
}

static void op_quant_i8_g64(const float *x, int64_t x_off, int8_t *xq, float *xsc, int64_t tok_idx, int64_t n) {
    if (n < 64 || (n % 64) != 0) {
        op_quant_i8(x, x_off, xq, xsc, tok_idx, n);
        return;
    }
    int64_t ng = n / 64;
    for (int64_t g = 0; g < ng; g++) {
        int64_t base = x_off + g * 64;
        float mx = 0.0f;
        for (int k = 0; k < 64; k++) {
            float a = fabsf(x[base + k]);
            if (a > mx) mx = a;
        }
        float sc = (mx > 0.0f) ? (mx / 127.0f) : 1.0f;
        float inv = (mx > 0.0f) ? (127.0f / mx) : 0.0f;
        xsc[tok_idx * ng + g] = sc;
        for (int k = 0; k < 64; k++) {
            float v = x[base + k] * inv;
            if (v > 127.0f) v = 127.0f;
            if (v < -127.0f) v = -127.0f;
            xq[g * 64 + k] = (int8_t)nearbyintf(v);
        }
    }
}

static void op_lin_p8_g64(
    const uint8_t *p8, int64_t w_off, int64_t s_off,
    const int8_t *xq, const float *xsc, float *y, int64_t y_off,
    int64_t R, int64_t K, int64_t B, bool row_mode
) {
    int64_t ng = K / 64;
    for (int64_t t = 0; t < B; t++) {
        const int8_t *xt = xq + t * K;
        for (int64_t r = 0; r < R; r++) {
            const uint8_t *rb = p8 + w_off + r * K;
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float wsc_row = row_mode ? jy_f16_to_f32(read_u16_le(p8 + s_off + r * 2)) : 0.0f;
            for (int64_t g = 0; g < ng; g++) {
                float wsc = row_mode ? wsc_row : jy_f16_to_f32(read_u16_le(p8 + s_off + (r * ng + g) * 2));
                int32_t lanes[4] = {0, 0, 0, 0};
                const int8_t *gb_w = (const int8_t *)(rb + g * 64);
                const int8_t *gb_x = xt + g * 64;
                for (int c = 0; c < 4; c++) {
                    const int8_t *cw = gb_w + c * 16;
                    const int8_t *cx = gb_x + c * 16;
                    for (int ln = 0; ln < 4; ln++) {
                        int lb = ln * 4;
                        lanes[ln] += (int32_t)cw[lb] * cx[lb] + (int32_t)cw[lb + 1] * cx[lb + 1]
                                   + (int32_t)cw[lb + 2] * cx[lb + 2] + (int32_t)cw[lb + 3] * cx[lb + 3];
                    }
                }
                float sc = xsc[t * ng + g] * wsc;
                for (int ln = 0; ln < 4; ln++) {
                    acc[ln] = fmaf((float)lanes[ln], sc, acc[ln]);
                }
            }
            float p0 = acc[0] + acc[1];
            float p1 = acc[2] + acc[3];
            y[y_off + t * R + r] = p0 + p1;
        }
    }
}

static void op_lin_p8_fast(
    const uint8_t *p8, int64_t w_off, int64_t s_off,
    const int8_t *xq, const float *xsc, float *y, int64_t y_off,
    int64_t R, int64_t K, int64_t B, bool row_mode
) {
    for (int64_t t = 0; t < B; t++) {
        const int8_t *xt = xq + t * K;
        float xs = xsc[t];
        for (int64_t r = 0; r < R; r++) {
            const int8_t *rb = (const int8_t *)(p8 + w_off + r * K);
            if (row_mode) {
                float ws = jy_f16_to_f32(read_u16_le(p8 + s_off + r * 2));
                int32_t acc = 0;
                for (int64_t k = 0; k < K; k++) acc += (int32_t)rb[k] * xt[k];
                float sc = ws * xs;
                y[y_off + t * R + r] = (float)acc * sc;
            } else {
                int64_t ng = K / 64;
                float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                const uint8_t *sb = p8 + s_off + r * ng * 2;
                for (int64_t g = 0; g < ng; g++) {
                    float ws = jy_f16_to_f32(read_u16_le(sb + g * 2));
                    int32_t lanes[4] = {0, 0, 0, 0};
                    const int8_t *gb_w = rb + g * 64;
                    const int8_t *gb_x = xt + g * 64;
                    for (int c = 0; c < 4; c++) {
                        const int8_t *cw = gb_w + c * 16;
                        const int8_t *cx = gb_x + c * 16;
                        for (int ln = 0; ln < 4; ln++) {
                            int lb = ln * 4;
                            lanes[ln] += (int32_t)cw[lb] * cx[lb] + (int32_t)cw[lb + 1] * cx[lb + 1]
                                       + (int32_t)cw[lb + 2] * cx[lb + 2] + (int32_t)cw[lb + 3] * cx[lb + 3];
                        }
                    }
                    for (int ln = 0; ln < 4; ln++) {
                        acc[ln] = fmaf((float)lanes[ln], ws, acc[ln]);
                    }
                }
                float p0 = acc[0] + acc[1];
                float p1 = acc[2] + acc[3];
                y[y_off + t * R + r] = (p0 + p1) * xs;
            }
        }
    }
}

/* ---------------- VM Execution ---------------- */
typedef struct {
    bool is_flt;
    double key_f;
    int64_t key_i;
    int64_t idx;
    int64_t raw;
} TopkItem;

static int cmp_topk_f(const void *a, const void *b) {
    const TopkItem *x = a, *y = b;
    if (x->key_f > y->key_f) return -1;
    if (x->key_f < y->key_f) return 1;
    return (x->idx < y->idx) ? -1 : (x->idx > y->idx);
}

static int cmp_topk_i(const void *a, const void *b) {
    const TopkItem *x = a, *y = b;
    if (x->key_i > y->key_i) return -1;
    if (x->key_i < y->key_i) return 1;
    return (x->idx < y->idx) ? -1 : (x->idx > y->idx);
}

static void vm_print_val(Val v) {
    if (v.kind == VAL_INT) {
        printf("%" PRId64 "\n", v.i);
    } else if (v.kind == VAL_FLT) {
        printf("%.6f\n", v.f);
    } else if (v.kind == VAL_VEC) {
        putchar('[');
        for (size_t i = 0; i < v.v->len; i++) {
            if (i) fputs(", ", stdout);
            if (v.v->data[i].kind == VAL_INT) printf("%" PRId64, v.v->data[i].i);
            else if (v.v->data[i].kind == VAL_FLT) printf("%.6f", v.v->data[i].f);
            else fputs("[...]", stdout);
        }
        puts("]");
    }
}

static void vm_prezero_globals(VM *vm, size_t start_pc) {
    Prog *pr = vm->pr;
    size_t n = pr->code_len;
    bool *in_fn = xcalloc(n + 1, sizeof(bool));
    for (size_t i = 0; i < pr->func_len; i++) {
        size_t entry = pr->funcs[i].entry;
        if (entry > 0 && entry <= n && pr->code[entry - 1].op == OP_JMP) {
            size_t end = (size_t)pr->code[entry - 1].ival;
            if (end > entry && end <= n) {
                for (size_t k = entry - 1; k < end; k++) in_fn[k] = true;
            }
        }
    }
    for (size_t i = start_pc; i < n; i++) {
        if (!in_fn[i] && pr->code[i].op == OP_STORE) {
            if (!env_find(&vm->glob, pr->code[i].s0)) {
                env_set(&vm->glob, pr->code[i].s0, val_int(0));
            }
        }
    }
    free(in_fn);
}

static void vm_exec_builtin(VM *vm, const char *name, Val *args, int nargs) {
    if (strcmp(name, "topla") == 0 && nargs == 1 && args[0].kind == VAL_VEC) {
        bool any_flt = false;
        int64_t si = 0; double sd = 0.0;
        for (size_t i = 0; i < args[0].v->len; i++) {
            Val e = args[0].v->data[i];
            if (e.kind == VAL_FLT) {
                if (!any_flt) { sd = (double)si; any_flt = true; }
                sd += e.f;
            } else if (e.kind == VAL_INT) {
                if (any_flt) sd += (double)e.i;
                else si += e.i;
            } else die(2, "topla: sayisal vektor bekleniyordu");
        }
        vm_push(vm, any_flt ? val_flt(sd) : val_int(si));
    } else if (strcmp(name, "nokta") == 0 && nargs == 2 && args[0].kind == VAL_VEC && args[1].kind == VAL_VEC) {
        if (args[0].v->len != args[1].v->len) die(2, "vektor boyutlari uyusmuyor");
        bool any_flt = false;
        int64_t si = 0; double sd = 0.0;
        for (size_t i = 0; i < args[0].v->len; i++) {
            Val p = scalar_op(OP_MUL, args[0].v->data[i], args[1].v->data[i]);
            if (p.kind == VAL_FLT) {
                if (!any_flt) { sd = (double)si; any_flt = true; }
                sd += p.f;
            } else {
                if (any_flt) sd += (double)p.i;
                else si += p.i;
            }
        }
        vm_push(vm, any_flt ? val_flt(sd) : val_int(si));
    } else if (strcmp(name, "uzunluk") == 0 && nargs == 1 && args[0].kind == VAL_VEC) {
        vm_push(vm, val_int((int64_t)args[0].v->len));
    } else if (strcmp(name, "int") == 0 && nargs == 1) {
        vm_push(vm, val_int(args[0].kind == VAL_INT ? args[0].i : (int64_t)val_as_dbl(args[0])));
    } else if (strcmp(name, "float") == 0 && nargs == 1) {
        vm_push(vm, val_flt(val_as_dbl(args[0])));
    } else {
        die(2, "'%s' yerlesik islevi desteklenmiyor veya yanlis arguman sayisi (%d)", name, nargs);
    }
}

static void vm_exec_yukle(VM *vm, const Instr *ins) {
    if (!jy_is_hex64(ins->s1)) die(2, "yukle: hash 64 haneli kucuk harf sha256 olmali");
    for (size_t i = 0; i < ins->n_names; i++) {
        for (size_t j = i + 1; j < ins->n_names; j++) {
            if (strcmp(ins->names[i], ins->names[j]) == 0) die(2, "yukle: ayni hedef iki kez yazilmis");
        }
    }
    size_t *sizes = xcalloc(ins->n_names, sizeof(size_t));
    ArrayBuf **dsts = xcalloc(ins->n_names, sizeof(ArrayBuf *));
    size_t total = 0;
    for (size_t i = 0; i < ins->n_names; i++) {
        ArrayBuf *a = vm_find_arr(vm, ins->names[i]);
        if (!a || a->kind == ARR_I8 || a->kind == ARR_F32) die(2, "yukle: gecersiz hedef '%s'", ins->names[i]);
        dsts[i] = a;
        if (a->kind == ARR_PAK || a->kind == ARR_PAK8) sizes[i] = a->nbytes;
        else if (a->kind == ARR_HALF) sizes[i] = (size_t)a->len * 2;
        else sizes[i] = (size_t)a->len * 4;
        total += sizes[i];
    }
    FILE *f = fopen(ins->s0, "rb");
    if (!f) die(4, "yukle: dosya acilamadi: %s", ins->s0);
    uint8_t *buf = xmalloc(total + 1);
    size_t got = 0;
    while (got < total + 1) {
        size_t r = fread(buf + got, 1, (total + 1) - got, f);
        if (r == 0) break;
        got += r;
    }
    fclose(f);
    if (got != total) die(5, "yukle: boyut uyusmuyor (%zu != %zu)", got, total);
    char hex[65];
    jy_sha256_hex(buf, total, hex);
    if (strcmp(hex, ins->s1) != 0) die(6, "yukle: hash tutmuyor");

    size_t off = 0;
    for (size_t i = 0; i < ins->n_names; i++) {
        if (dsts[i]->kind == ARR_PAK) {
            for (size_t k = 0; k < sizes[i]; k++) {
                uint8_t b = buf[off + k];
                if ((b & 15) == 15 || (b >> 4) == 15) die(7, "load: packed payload contains reserved code 15");
            }
        }
        off += sizes[i];
    }
    off = 0;
    for (size_t i = 0; i < ins->n_names; i++) {
        ArrayBuf *a = dsts[i];
        if (a->kind == ARR_PAK || a->kind == ARR_PAK8) {
            memcpy(a->data, buf + off, sizes[i]);
        } else if (a->kind == ARR_HALF) {
            uint16_t *hd = a->data;
            for (int64_t k = 0; k < a->len; k++) hd[k] = read_u16_le(buf + off + (size_t)k * 2);
        } else {
            int64_t *id = a->data;
            for (int64_t k = 0; k < a->len; k++) {
                int32_t sv = (int32_t)read_u32_le(buf + off + (size_t)k * 4);
                id[k] = (int64_t)sv;
            }
        }
        off += sizes[i];
    }
    free(buf);
    free(sizes);
    free(dsts);
}

static void vm_exec_tr_op(VM *vm, const Instr *ins) {
    const char *op = ins->s0;
    int64_t vals[8] = {0};
    for (int i = (int)ins->n_arg - 1; i >= 0; i--) {
        vals[i] = val_as_i64(vm_pop(vm));
    }
    if (strcmp(op, "kalite") == 0) {
        const char *m = ins->s1;
        if (strcmp(m, "kayipsiz") == 0 || strcmp(m, "kayıpsız") == 0) vm->kalite = 1;
        else if (strcmp(m, "hizli") == 0 || strcmp(m, "hızlı") == 0) vm->kalite = 0;
        else die(1, "kalite: gecersiz mod '%s' (beklenen: 'kayıpsız' veya 'hızlı')", m);
    } else if (strcmp(op, "dosya_oku") == 0 || strcmp(op, "dosya_oku_sha") == 0) {
        bool is_sha = (strcmp(op, "dosya_oku_sha") == 0);
        int rc_open = is_sha ? 4 : 2;
        int rc_short = is_sha ? 5 : 2;
        int64_t n_b = vals[0], off_b = vals[1];
        if (n_b < 0 || off_b < 0) die(rc_open, "%s: negatif boyut/ofset", op);
        const char *sha_exp = NULL;
        if (is_sha) {
            sha_exp = ins->names[1];
            if (!jy_is_hex64(sha_exp)) die(4, "dosya_oku_sha: hash 64 haneli kucuk harf sha256 olmali");
        }
        ArrayBuf *a = vm_find_arr(vm, ins->names[0]);
        if (!a) die(rc_open, "%s: bilinmeyen tampon '%s'", op, ins->names[0]);
        uint8_t *tmp = xmalloc((size_t)n_b);
        read_exact_at(ins->s1, tmp, (size_t)n_b, off_b, rc_open, rc_short);
        if (is_sha) {
            char hex[65];
            jy_sha256_hex(tmp, (size_t)n_b, hex);
            if (strcmp(hex, sha_exp) != 0) {
                free(tmp);
                die(6, "dosya_oku_sha: hash tutmuyor");
            }
        }
        if (a->kind == ARR_PAK8) {
            if ((size_t)n_b > a->nbytes) { free(tmp); die(2, "%s: sinir disi", op); }
            memcpy(a->data, tmp, (size_t)n_b);
        } else if (a->kind == ARR_F32) {
            if ((n_b % 4) != 0 || (n_b / 4) > a->len) { free(tmp); die(2, "%s: tek sinir disi", op); }
            memcpy(a->data, tmp, (size_t)n_b);
        } else if (a->kind == ARR_I8) {
            if (n_b > a->len) { free(tmp); die(2, "%s: int8 sinir disi", op); }
            int8_t *d = a->data;
            for (int64_t i = 0; i < n_b; i++) d[i] = (int8_t)tmp[i];
        } else if (a->kind == ARR_HALF) {
            if ((n_b % 2) != 0 || (n_b / 2) > a->len) { free(tmp); die(2, "%s: yarim sinir disi", op); }
            memcpy(a->data, tmp, (size_t)n_b);
        } else if (a->kind == ARR_I64) {
            if (is_sha) {
                if ((n_b % 4) != 0 || (n_b / 4) > a->len) { free(tmp); die(2, "%s: dizi sinir disi", op); }
                int64_t *d = a->data;
                for (int64_t i = 0; i < n_b / 4; i++) d[i] = (int64_t)(int32_t)read_u32_le(tmp + i * 4);
            } else {
                if ((n_b % 8) != 0 || (n_b / 8) > a->len) { free(tmp); die(2, "%s: dizi sinir disi", op); }
                memcpy(a->data, tmp, (size_t)n_b);
            }
        } else {
            free(tmp);
            die(2, "%s: desteklenmeyen tampon", op);
        }
        free(tmp);
    } else if (strcmp(op, "dosya_yaz") == 0) {
        int64_t n_b = vals[0];
        if (n_b < 0) die(2, "dosya_yaz: negatif boyut");
        ArrayBuf *a = vm_find_arr(vm, ins->names[0]);
        if (!a) die(2, "dosya_yaz: bilinmeyen tampon '%s'", ins->names[0]);
        if ((size_t)n_b > a->nbytes) die(2, "dosya_yaz: sinir disi");
        write_all_file(ins->s1, (const uint8_t *)a->data, (size_t)n_b);
    } else if (strcmp(op, "gom8") == 0) {
        ArrayBuf *w = vm_req_arr(vm, ins->names[0], ARR_PAK8, "gom8");
        ArrayBuf *x = vm_req_arr(vm, ins->names[1], ARR_F32, "gom8");
        int64_t tok = vals[0], w_off = vals[1], s_off = vals[2], d = vals[3], mod = vals[4];
        const uint8_t *p8 = w->data;
        float *xf = x->data;
        int64_t base = w_off + tok * d;
        if (mod == 1) {
            float sc = jy_f16_to_f32(read_u16_le(p8 + s_off + tok * 2));
            for (int64_t i = 0; i < d; i++) xf[i] = (float)((int8_t)p8[base + i]) * sc;
        } else {
            int64_t ng = d / 64;
            const uint8_t *sb = p8 + s_off + tok * ng * 2;
            for (int64_t g = 0; g < ng; g++) {
                float sc = jy_f16_to_f32(read_u16_le(sb + g * 2));
                for (int k = 0; k < 64; k++) xf[g * 64 + k] = (float)((int8_t)p8[base + g * 64 + k]) * sc;
            }
        }
    } else if (strcmp(op, "rmsnorm") == 0 || strcmp(op, "rmsnorm_e") == 0) {
        ArrayBuf *xa = vm_req_arr(vm, ins->names[0], ARR_F32, op);
        ArrayBuf *wa = vm_req_arr(vm, ins->names[1], ARR_PAK8, op);
        ArrayBuf *oa = vm_req_arr(vm, ins->names[2], ARR_F32, op);
        int64_t x_off = vals[0], w_off = vals[1], o_off = vals[2], n = vals[3];
        double eps = (strcmp(op, "rmsnorm_e") == 0) ? ((double)vals[4] * 1e-6) : 1e-5;
        const float *x = xa->data;
        const uint8_t *p8 = wa->data;
        float *o = oa->data;
        double s2 = 0.0;
        for (int64_t i = 0; i < n; i++) {
            double v = (double)x[x_off + i];
            s2 += v * v;
        }
        double inv = 1.0 / sqrt(s2 / (double)n + eps);
        for (int64_t i = 0; i < n; i++) {
            float wf;
            memcpy(&wf, p8 + w_off + i * 4, 4);
            o[o_off + i] = jy_f32_round((double)x[x_off + i] * inv * (double)wf);
        }
    } else if (strcmp(op, "nicem8") == 0) {
        ArrayBuf *xa = vm_req_arr(vm, ins->names[0], ARR_F32, "nicem8");
        ArrayBuf *xqa = vm_req_arr(vm, ins->names[1], ARR_I8, "nicem8");
        ArrayBuf *xsa = vm_req_arr(vm, ins->names[2], ARR_F32, "nicem8");
        int64_t x_off = vals[0], n = vals[1], B = vals[2];
        for (int64_t t = 0; t < B; t++) {
            int8_t *dst = (int8_t *)xqa->data + t * n;
            if (vm->kalite == 1 && n >= 64 && (n % 64) == 0) {
                op_quant_i8_g64((const float *)xa->data, x_off + t * n, dst, (float *)xsa->data, t, n);
            } else {
                op_quant_i8((const float *)xa->data, x_off + t * n, dst, (float *)xsa->data, t, n);
            }
        }
    } else if (strcmp(op, "dogrusal8") == 0) {
        ArrayBuf *wa = vm_req_arr(vm, ins->names[0], ARR_PAK8, "dogrusal8");
        ArrayBuf *xqa = vm_req_arr(vm, ins->names[1], ARR_I8, "dogrusal8");
        ArrayBuf *xsa = vm_req_arr(vm, ins->names[2], ARR_F32, "dogrusal8");
        ArrayBuf *ya = vm_req_arr(vm, ins->names[3], ARR_F32, "dogrusal8");
        int64_t w_off = vals[0], s_off = vals[1], y_off = vals[2];
        int64_t R = vals[3], K = vals[4], B = vals[5], mod = vals[6];
        if (vm->kalite == 1 && K >= 64 && (K % 64) == 0) {
            op_lin_p8_g64(wa->data, w_off, s_off, xqa->data, xsa->data, ya->data, y_off, R, K, B, mod == 1);
        } else {
            op_lin_p8_fast(wa->data, w_off, s_off, xqa->data, xsa->data, ya->data, y_off, R, K, B, mod == 1);
        }
    } else if (strcmp(op, "rope") == 0) {
        ArrayBuf *qka = vm_req_arr(vm, ins->names[0], ARR_F32, "rope");
        ArrayBuf *ca = vm_req_arr(vm, ins->names[1], ARR_F32, "rope");
        ArrayBuf *sa = vm_req_arr(vm, ins->names[2], ARR_F32, "rope");
        int64_t qk_off = vals[0], pos = vals[1], n_h = vals[2], hd = vals[3];
        int64_t half = hd / 2, cb = pos * half;
        float *qk = qka->data; const float *cs = ca->data, *sn = sa->data;
        for (int64_t h = 0; h < n_h; h++) {
            int64_t hb = qk_off + h * hd;
            for (int64_t k = 0; k < half; k++) {
                double x0 = qk[hb + 2 * k], x1 = qk[hb + 2 * k + 1];
                double c = cs[cb + k], s = sn[cb + k];
                qk[hb + 2 * k] = (float)(x0 * c - x1 * s);
                qk[hb + 2 * k + 1] = (float)(x0 * s + x1 * c);
            }
        }
    } else if (strcmp(op, "kv_yaz") == 0) {
        ArrayBuf *ka = vm_req_arr(vm, ins->names[0], ARR_F32, "kv_yaz");
        ArrayBuf *va = vm_req_arr(vm, ins->names[1], ARR_F32, "kv_yaz");
        ArrayBuf *kca = vm_req_arr(vm, ins->names[2], ARR_F32, "kv_yaz");
        ArrayBuf *vca = vm_req_arr(vm, ins->names[3], ARR_F32, "kv_yaz");
        int64_t layer = vals[0], pos = vals[1], max_ctx = vals[2], kv_dim = vals[3];
        int64_t off = (layer * max_ctx + pos) * kv_dim;
        memcpy((float *)kca->data + off, ka->data, (size_t)kv_dim * 4);
        memcpy((float *)vca->data + off, va->data, (size_t)kv_dim * 4);
    } else if (strcmp(op, "gqa") == 0) {
        ArrayBuf *qa = vm_req_arr(vm, ins->names[0], ARR_F32, "gqa");
        ArrayBuf *kca = vm_req_arr(vm, ins->names[1], ARR_F32, "gqa");
        ArrayBuf *vca = vm_req_arr(vm, ins->names[2], ARR_F32, "gqa");
        ArrayBuf *oa = vm_req_arr(vm, ins->names[3], ARR_F32, "gqa");
        ArrayBuf *atta = vm_req_arr(vm, ins->names[4], ARR_F32, "gqa");
        int64_t layer = vals[0], pos = vals[1], max_ctx = vals[2], n_h = vals[3], n_kv = vals[4], hd = vals[5];
        int64_t kv_dim = n_kv * hd, grp = n_h / n_kv;
        double inv_sqrt = 1.0 / sqrt((double)hd);
        int64_t lbase = layer * max_ctx * kv_dim;
        const float *q = qa->data, *kc = kca->data, *vc = vca->data;
        float *o = oa->data, *att = atta->data;
        for (int64_t h = 0; h < n_h; h++) {
            int64_t kvh = h / grp, qb = h * hd;
            double mx = -1e30;
            for (int64_t t = 0; t <= pos; t++) {
                int64_t kb = lbase + t * kv_dim + kvh * hd;
                double dot = 0.0;
                for (int64_t i = 0; i < hd; i++) dot += (double)q[qb + i] * (double)kc[kb + i];
                double sc = dot * inv_sqrt;
                att[t] = (float)sc;
                if (sc > mx) mx = sc;
            }
            double sm = 0.0;
            for (int64_t t = 0; t <= pos; t++) {
                double d = (double)att[t] - mx;
                if (d < -88.0) d = -88.0;
                if (d > 88.0) d = 88.0;
                double e = exp(d);
                att[t] = (float)e;
                sm += e;
            }
            double inv = 1.0 / sm;
            int64_t ob = h * hd;
            for (int64_t i = 0; i < hd; i++) o[ob + i] = 0.0f;
            for (int64_t t = 0; t <= pos; t++) {
                double w = (double)att[t] * inv;
                int64_t vb = lbase + t * kv_dim + kvh * hd;
                for (int64_t i = 0; i < hd; i++) o[ob + i] = (float)((double)o[ob + i] + w * (double)vc[vb + i]);
            }
        }
    } else if (strcmp(op, "silu_carp") == 0) {
        ArrayBuf *ga = vm_req_arr(vm, ins->names[0], ARR_F32, "silu_carp");
        ArrayBuf *ua = vm_req_arr(vm, ins->names[1], ARR_F32, "silu_carp");
        int64_t n = vals[0];
        float *g = ga->data; const float *u = ua->data;
        for (int64_t i = 0; i < n; i++) {
            double gv = (double)g[i];
            double cl = gv < -88.0 ? -88.0 : (gv > 88.0 ? 88.0 : gv);
            g[i] = (float)((gv / (1.0 + exp(-cl))) * (double)u[i]);
        }
    } else if (strcmp(op, "softmax") == 0) {
        ArrayBuf *xa = vm_req_arr(vm, ins->names[0], ARR_F32, "softmax");
        ArrayBuf *oa = vm_req_arr(vm, ins->names[1], ARR_F32, "softmax");
        int64_t n = vals[0];
        const float *x = xa->data; float *o = oa->data;
        float mx = x[0];
        for (int64_t i = 1; i < n; i++) if (x[i] > mx) mx = x[i];
        double sm = 0.0;
        double *ex = xmalloc((size_t)n * sizeof(double));
        for (int64_t i = 0; i < n; i++) {
            double d = (double)(x[i] - mx);
            if (d < -88.0) d = -88.0;
            if (d > 88.0) d = 88.0;
            ex[i] = exp(d);
            sm += ex[i];
        }
        for (int64_t i = 0; i < n; i++) o[i] = (float)(ex[i] / sm);
        free(ex);
    } else if (strcmp(op, "topla_f") == 0) {
        ArrayBuf *aa = vm_req_arr(vm, ins->names[0], ARR_F32, "topla_f");
        ArrayBuf *ba = vm_req_arr(vm, ins->names[1], ARR_F32, "topla_f");
        int64_t n = vals[0];
        float *a = aa->data; const float *b = ba->data;
        for (int64_t i = 0; i < n; i++) a[i] = a[i] + b[i];
    } else if (strcmp(op, "topkf_tek") == 0) {
        ArrayBuf *sa = vm_req_arr(vm, ins->names[0], ARR_F32, "topkf_tek");
        ArrayBuf *ia = vm_req_arr(vm, ins->names[1], ARR_I64, "topkf_tek");
        ArrayBuf *va = vm_req_arr(vm, ins->names[2], ARR_F32, "topkf_tek");
        int64_t n = vals[0], k = vals[1];
        if (sa == va) die(2, "topkf_tek: skor/deger dizileri farkli olmali");
        if (n <= 0 || n > sa->len || k <= 0 || k > 32 || k > n || k > ia->len || k > va->len) {
            die(2, "topkf_tek: sinir disi");
        }
        const float *sc = sa->data;
        int64_t *ix = ia->data;
        float *vo = va->data;
        TopkItem *it = xmalloc((size_t)n * sizeof(TopkItem));
        for (int64_t i = 0; i < n; i++) {
            if (!isfinite(sc[i])) { free(it); die(2, "topkf_tek: sonlu degil"); }
            it[i] = (TopkItem){true, (double)sc[i], 0, i, 0};
        }
        qsort(it, (size_t)n, sizeof(TopkItem), cmp_topk_f);
        for (int64_t j = 0; j < k; j++) {
            ix[j] = it[j].idx;
            vo[j] = (float)it[j].key_f;
        }
        free(it);
    } else if (strcmp(op, "u8_yaz") == 0) {
        ArrayBuf *p = vm_req_arr(vm, ins->names[0], ARR_PAK8, "u8_yaz");
        int64_t bo = vals[0];
        if (bo < 0 || (size_t)bo >= p->nbytes) die(2, "u8_yaz: sinir disi");
        ((uint8_t *)p->data)[bo] = (uint8_t)(vals[1] & 0xFF);
    } else if (strcmp(op, "u32_yaz") == 0) {
        ArrayBuf *p = vm_req_arr(vm, ins->names[0], ARR_PAK8, "u32_yaz");
        int64_t bo = vals[0];
        if (bo < 0 || (size_t)bo + 4 > p->nbytes) die(2, "u32_yaz: sinir disi");
        write_u32_le((uint8_t *)p->data + bo, (uint32_t)(vals[1] & 0xFFFFFFFFULL));
    } else if (strcmp(op, "u64_yaz") == 0) {
        ArrayBuf *p = vm_req_arr(vm, ins->names[0], ARR_PAK8, "u64_yaz");
        int64_t bo = vals[0];
        if (bo < 0 || (size_t)bo + 8 > p->nbytes) die(2, "u64_yaz: sinir disi");
        write_u64_le((uint8_t *)p->data + bo, (uint64_t)vals[1]);
    } else {
        die(2, "bilinmeyen TR_OP: %s", op);
    }
    vm_bump(vm, op);
}

static void vm_run_from(VM *vm, size_t start_pc) {
    Prog *pr = vm->pr;
    vm->pc = start_pc;
    vm_prezero_globals(vm, start_pc);
    while (vm->pc < pr->code_len) {
        const Instr *ins = &pr->code[vm->pc++];
        switch (ins->op) {
            case OP_PUSH:
                vm_push(vm, ins->is_flt ? val_flt(ins->fval) : val_int(ins->ival));
                break;
            case OP_LOAD: {
                VarEntry *ve = env_find(vm->cur_env, ins->s0);
                if (!ve && vm->cur_env != &vm->glob) ve = env_find(&vm->glob, ins->s0);
                if (!ve) die(2, "'%s' tanimli degil", ins->s0);
                vm_push(vm, val_retain(ve->val));
                break;
            }
            case OP_STORE: {
                Val v = vm_pop(vm);
                env_set(vm->cur_env, ins->s0, v);
                val_release(v);
                break;
            }
            case OP_ADD: case OP_SUB: case OP_MUL: case OP_DIV: {
                Val b = vm_pop(vm), a = vm_pop(vm);
                Val r = bc_op(ins->op, a, b);
                val_release(a); val_release(b);
                vm_push(vm, r);
                break;
            }
            case OP_NEG: {
                Val a = vm_pop(vm);
                Val r = bc_op(OP_MUL, a, val_int(-1));
                val_release(a);
                vm_push(vm, r);
                break;
            }
            case OP_VEC: {
                size_t n = (size_t)ins->n_arg;
                Vec *vc = vec_new(n);
                for (size_t i = n; i > 0; i--) vc->data[i - 1] = vm_pop(vm);
                vm_push(vm, val_vec(vc));
                break;
            }
            case OP_LT: case OP_GT: case OP_EQ: case OP_LE: case OP_GE: case OP_NE: {
                Val b = vm_pop(vm), a = vm_pop(vm);
                int64_t r = cmp_val(ins->op, a, b);
                val_release(a); val_release(b);
                vm_push(vm, val_int(r));
                break;
            }
            case OP_JMP:
                vm->pc = (size_t)ins->ival;
                break;
            case OP_JZ: {
                Val c = vm_pop(vm);
                bool t = val_truthy(c);
                val_release(c);
                if (!t) vm->pc = (size_t)ins->ival;
                break;
            }
            case OP_CALL: {
                int n = (int)ins->n_arg;
                Val *args = n ? xcalloc((size_t)n, sizeof(Val)) : NULL;
                for (int i = n - 1; i >= 0; i--) args[i] = vm_pop(vm);
                if (is_builtin_name(ins->s0)) {
                    vm_exec_builtin(vm, ins->s0, args, n);
                    for (int i = 0; i < n; i++) val_release(args[i]);
                    free(args);
                    break;
                }
                FuncDef *fd = prog_find_func(pr, ins->s0);
                if (!fd) die(2, "'%s' fonksiyonu yok", ins->s0);
                if ((int)fd->n_params != n) die(2, "'%s' %zu arguman bekliyor, %d verildi", ins->s0, fd->n_params, n);
                if (vm->fr_len > 500) die(2, "cok derin ozyineleme");
                if (vm->fr_len == vm->fr_cap) {
                    vm->fr_cap = vm->fr_cap ? vm->fr_cap * 2 : 32;
                    vm->frames = xrealloc(vm->frames, vm->fr_cap * sizeof(Frame));
                }
                Frame *fr = &vm->frames[vm->fr_len++];
                fr->pc = vm->pc;
                fr->env = (Env){NULL, 0, 0};
                for (int i = 0; i < n; i++) {
                    env_set(&fr->env, fd->params[i], args[i]);
                    val_release(args[i]);
                }
                free(args);
                vm->cur_env = &fr->env;
                vm->pc = fd->entry;
                break;
            }
            case OP_RET: {
                if (vm->fr_len == 0) die(2, "cagri yigini bos");
                Frame *fr = &vm->frames[--vm->fr_len];
                vm->pc = fr->pc;
                env_free(&fr->env);
                vm->cur_env = vm->fr_len ? &vm->frames[vm->fr_len - 1].env : &vm->glob;
                break;
            }
            case OP_PRINT: {
                Val v = vm_pop(vm);
                vm_print_val(v);
                val_release(v);
                break;
            }
            case OP_PRINTS:
                fputs(ins->s0, stdout);
                break;
            case OP_PUTB: {
                int64_t v = val_as_i64(vm_pop(vm));
                if (v < 0 || v > 255) die(2, "putb: 0..255 olmali");
                fflush(stdout);
                unsigned char b = (unsigned char)v;
                if (fwrite(&b, 1, 1, stdout) != 1) die(2, "putb: yazma hatasi");
                fflush(stdout);
                break;
            }
            case OP_DIM:   vm_alloc_arr(vm, ins->s0, ARR_I64,  ins->ival); break;
            case OP_I8DIM: vm_alloc_arr(vm, ins->s0, ARR_I8,   ins->ival); break;
            case OP_HDIM:  vm_alloc_arr(vm, ins->s0, ARR_HALF, ins->ival); break;
            case OP_FDIM:  vm_alloc_arr(vm, ins->s0, ARR_F32,  ins->ival); break;
            case OP_PDIM:  vm_alloc_arr(vm, ins->s0, ARR_PAK,  ins->ival); break;
            case OP_P8DIM: vm_alloc_arr(vm, ins->s0, ARR_PAK8, ins->ival); break;
            case OP_ALOAD: {
                int64_t idx = val_as_i64(vm_pop(vm));
                ArrayBuf *a = vm_find_arr(vm, ins->s0);
                if (!a) die(2, "dizi degil: %s", ins->s0);
                if (idx < 0 || idx >= a->len) die(2, "indeks sinir disi: %s[%" PRId64 "]", ins->s0, idx);
                if (a->kind == ARR_PAK) {
                    const uint8_t *p = a->data;
                    size_t byte_i = (size_t)((idx >> 5) * 16 + (idx & 15));
                    int sh = (int)(4 * ((idx >> 4) & 1));
                    int q = (p[byte_i] >> sh) & 15;
                    if (q == 15) die(2, "packed read: reserved code 15 is invalid");
                    vm_push(vm, val_int(q - 7));
                } else if (a->kind == ARR_PAK8) {
                    vm_push(vm, val_int((int64_t)((const int8_t *)a->data)[idx]));
                } else if (a->kind == ARR_F32) {
                    vm_push(vm, val_flt((double)((const float *)a->data)[idx]));
                } else if (a->kind == ARR_I8) {
                    vm_push(vm, val_int((int64_t)((const int8_t *)a->data)[idx]));
                } else if (a->kind == ARR_HALF) {
                    vm_push(vm, val_int((int64_t)((const uint16_t *)a->data)[idx]));
                } else {
                    vm_push(vm, val_int(((const int64_t *)a->data)[idx]));
                }
                break;
            }
            case OP_ASTORE: {
                Val v = vm_pop(vm);
                int64_t idx = val_as_i64(vm_pop(vm));
                ArrayBuf *a = vm_find_arr(vm, ins->s0);
                if (!a) die(2, "dizi degil: %s", ins->s0);
                if (idx < 0 || idx >= a->len) die(2, "indeks sinir disi: %s[%" PRId64 "]", ins->s0, idx);
                if (a->kind == ARR_PAK) {
                    int64_t iv = val_as_i64(v);
                    if (iv < -7 || iv > 7) die(2, "paket degeri -7..+7 olmali");
                    uint8_t *p = a->data;
                    size_t byte_i = (size_t)((idx >> 5) * 16 + (idx & 15));
                    int sh = (int)(4 * ((idx >> 4) & 1));
                    p[byte_i] = (uint8_t)((p[byte_i] & (0xF0U >> sh)) | ((uint8_t)(iv + 7) << sh));
                } else if (a->kind == ARR_PAK8) {
                    int64_t iv = val_as_i64(v);
                    if (iv < -128 || iv > 127) die(2, "paket8 degeri -128..127 olmali");
                    ((uint8_t *)a->data)[idx] = (uint8_t)(iv & 255);
                } else if (a->kind == ARR_F32) {
                    ((float *)a->data)[idx] = (float)val_as_dbl(v);
                } else if (a->kind == ARR_I8) {
                    int64_t iv = val_as_i64(v);
                    if (iv < -128 || iv > 127) die(2, "int8 degeri -128..127 olmali");
                    ((int8_t *)a->data)[idx] = (int8_t)iv;
                } else if (a->kind == ARR_HALF) {
                    int64_t iv = val_as_i64(v);
                    if (iv < 0 || iv > 65535) die(2, "half degeri 0..65535 olmali");
                    ((uint16_t *)a->data)[idx] = (uint16_t)iv;
                } else {
                    ((int64_t *)a->data)[idx] = val_as_i64(v);
                }
                val_release(v);
                break;
            }
            case OP_YUKLE:
                vm_exec_yukle(vm, ins);
                break;
            case OP_NOKTA4: {
                int64_t xo = val_as_i64(vm_pop(vm));
                int64_t o = val_as_i64(vm_pop(vm));
                int64_t n = val_as_i64(vm_pop(vm));
                ArrayBuf *w = vm_req_arr(vm, ins->s0, ARR_PAK, "nokta4");
                ArrayBuf *x = vm_req_arr(vm, ins->s1, ARR_I8, "nokta4");
                if (n <= 0 || (n % 32) || n > x->len || n > 1048576 || o < 0 || (o % 32) || o + n > w->len || xo < 0 || xo + n > x->len) {
                    die(2, "nokta4: n sinir disi");
                }
                const uint8_t *pw = w->data;
                const int8_t *xs = x->data;
                int64_t t = 0;
                for (int64_t i = 0; i < n; i++) {
                    int64_t j = o + i;
                    int q = (pw[(j >> 5) * 16 + (j & 15)] >> (4 * ((j >> 4) & 1))) & 15;
                    t += (int64_t)JY_TABLO[q] * xs[xo + i];
                }
                vm_bump(vm, "nokta4");
                vm->m_w_read += (uint64_t)(n / 2);
                vm->m_a_read += (uint64_t)n;
                vm->m_mac += (uint64_t)n;
                vm_push(vm, val_int(t));
                break;
            }
            case OP_MATVEC4: {
                int64_t tt = val_as_i64(vm_pop(vm));
                int64_t kk = val_as_i64(vm_pop(vm));
                int64_t rr = val_as_i64(vm_pop(vm));
                bool flt = (ins->flags & 1) != 0, prs = (ins->flags & 2) != 0, s64 = (ins->flags & 4) != 0;
                int64_t blk = s64 ? 64 : 32;
                ArrayBuf *w = vm_req_arr(vm, ins->names[0], ARR_PAK, "matvec4");
                ArrayBuf *x = vm_req_arr(vm, ins->names[1], ARR_I8, "matvec4");
                ArrayBuf *sc = vm_req_arr(vm, ins->names[2], ARR_I64, "matvec4");
                ArrayBuf *y = vm_req_arr(vm, ins->names[3], ARR_I64, "matvec4");
                if (rr <= 0 || rr > 1048576 || kk <= 0 || (kk % blk) || kk > 1048576 || kk > x->len ||
                    kk > blk * sc->len || rr > y->len || rr * kk > w->len || rr * kk > 0x7FFFFFFFLL || tt < 0 || tt > 8 ||
                    (prs && rr * kk > blk * sc->len)) {
                    die(2, "matvec4: sinir disi");
                }
                vm_bump(vm, prs ? (s64 ? "matvec4s64" : "matvec4s") : (flt ? (s64 ? "matvec4f64" : "matvec4f") : "matvec4"));
                int64_t nb = kk / blk;
                vm->m_w_read += (uint64_t)(rr * kk / 2);
                vm->m_s_read += (uint64_t)((prs ? rr * nb : nb) * (flt ? 2 : 8));
                vm->m_a_read += (uint64_t)kk;
                vm->m_mac += (uint64_t)(rr * kk);
                vm->m_tot += (uint64_t)kk;
                for (int64_t i = 0; i < kk; i++) if (((int8_t *)x->data)[i] != 0) vm->m_nz++;
                if (flt) {
                    mv4_float_core(w->data, x->data, sc->data, y->data, rr, kk, 1, prs, blk, 0, 0, 0, 0);
                } else {
                    const uint8_t *pw = w->data; const int8_t *xs = x->data;
                    const int64_t *ss = sc->data; int64_t *ys = y->data;
                    for (int64_t r = 0; r < rr; r++) {
                        int64_t acc = 0;
                        for (int64_t b = 0; b < kk / 32; b++) {
                            int64_t q = 0;
                            for (int i = 0; i < 32; i++) {
                                int64_t j = r * kk + b * 32 + i;
                                int c = (pw[(j >> 5) * 16 + (j & 15)] >> (4 * ((j >> 4) & 1))) & 15;
                                q += (int64_t)JY_TABLO[c] * xs[b * 32 + i];
                            }
                            acc += ss[b] * q;
                        }
                        ys[r] = (int64_t)(int32_t)(acc & 0xFFFFFFFFLL);
                    }
                }
                break;
            }
            case OP_MATMUL4: {
                int64_t tt = val_as_i64(vm_pop(vm));
                int64_t bb = val_as_i64(vm_pop(vm));
                int64_t kk = val_as_i64(vm_pop(vm));
                int64_t rr = val_as_i64(vm_pop(vm));
                bool prs = (ins->flags & 2) != 0, s64 = (ins->flags & 4) != 0;
                int64_t blk = s64 ? 64 : 32;
                ArrayBuf *w = vm_req_arr(vm, ins->names[0], ARR_PAK, "matmul4");
                ArrayBuf *x = vm_req_arr(vm, ins->names[1], ARR_I8, "matmul4");
                ArrayBuf *sc = vm_req_arr(vm, ins->names[2], ARR_I64, "matmul4");
                ArrayBuf *y = vm_req_arr(vm, ins->names[3], ARR_I64, "matmul4");
                if (rr <= 0 || rr > 1048576 || kk <= 0 || (kk % blk) || kk > 1048576 || bb <= 0 || bb > 1024 ||
                    tt < 0 || tt > 8 || rr * kk > w->len || rr * kk > 0x7FFFFFFFLL || bb * kk > x->len ||
                    bb * rr > y->len || (prs && rr * (kk / blk) > sc->len) || (!prs && (kk / blk) > sc->len)) {
                    die(2, "matmul4: sinir disi");
                }
                vm_bump(vm, prs ? (s64 ? "matmul4s64" : "matmul4s") : (s64 ? "matmul4f64" : "matmul4f"));
                mv4_float_core(w->data, x->data, sc->data, y->data, rr, kk, bb, prs, blk, 0, 0, 0, 0);
                break;
            }
            case OP_SMATVEC4: {
                int64_t kk = val_as_i64(vm_pop(vm));
                int64_t rr = val_as_i64(vm_pop(vm));
                int64_t blk = (ins->flags & 4) ? 64 : 32;
                ArrayBuf *w = vm_req_arr(vm, ins->names[0], ARR_PAK, "smatvec4s");
                ArrayBuf *x = vm_req_arr(vm, ins->names[1], ARR_I8, "smatvec4s");
                ArrayBuf *sc = vm_req_arr(vm, ins->names[2], ARR_I64, "smatvec4s");
                ArrayBuf *y = vm_req_arr(vm, ins->names[3], ARR_I64, "smatvec4s");
                if (rr <= 0 || (rr % blk) || rr > 1048576 || kk <= 0 || kk > 1048576 || rr * kk > w->len ||
                    kk > x->len || rr > y->len || kk * (rr / blk) > sc->len) {
                    die(2, "smatvec4s: sinir disi");
                }
                int64_t nb_col = rr / 32, nb_s = rr / blk, rep = blk / 32, col_bytes = rr / 2;
                float *acc = xcalloc((size_t)rr, sizeof(float));
                const uint8_t *pw = w->data; const int8_t *xs = x->data; const int64_t *ss = sc->data;
                for (int64_t k = 0; k < kk; k++) {
                    int8_t xv = xs[k];
                    if (xv == 0) continue;
                    const uint8_t *cb = pw + (size_t)(k * col_bytes);
                    const int64_t *sb = ss + (size_t)(k * nb_s);
                    for (int64_t b = 0; b < nb_col; b++) {
                        float scv = jy_f16_to_f32((uint16_t)(sb[b / rep] & 0xFFFF));
                        float sce = (float)xv * scv;
                        for (int i = 0; i < 16; i++) {
                            uint8_t bt = cb[b * 16 + i];
                            acc[b * 32 + i]      += (float)JY_TABLO[bt & 15] * sce;
                            acc[b * 32 + 16 + i] += (float)JY_TABLO[(bt >> 4) & 15] * sce;
                        }
                    }
                }
                int64_t *ys = y->data;
                for (int64_t r = 0; r < rr; r++) ys[r] = (int64_t)jy_sat_i32(acc[r]);
                free(acc);
                vm_bump(vm, (ins->flags & 4) ? "smatvec4s64" : "smatvec4s");
                break;
            }
            case OP_MATVEC4E: {
                int64_t ne = val_as_i64(vm_pop(vm));
                int64_t eid = val_as_i64(vm_pop(vm));
                int64_t kk = val_as_i64(vm_pop(vm));
                int64_t rr = val_as_i64(vm_pop(vm));
                int64_t blk = (ins->flags & 4) ? 64 : 32;
                ArrayBuf *w = vm_req_arr(vm, ins->names[0], ARR_PAK, "matvec4e");
                ArrayBuf *x = vm_req_arr(vm, ins->names[1], ARR_I8, "matvec4e");
                ArrayBuf *sc = vm_req_arr(vm, ins->names[2], ARR_I64, "matvec4e");
                ArrayBuf *y = vm_req_arr(vm, ins->names[3], ARR_I64, "matvec4e");
                if (rr <= 0 || rr > 1048576 || kk <= 0 || (kk % blk) || kk > 1048576 || ne <= 0 ||
                    eid < 0 || eid >= ne || kk > x->len || rr > y->len || ne * rr * kk > w->len ||
                    ne * rr * (kk / blk) > sc->len) {
                    die(2, "matvec4e: sinir disi");
                }
                size_t exp_wb = (size_t)(rr * kk / 2);
                size_t exp_sc = (size_t)(rr * (kk / blk));
                mv4_float_core(w->data, x->data, sc->data, y->data, rr, kk, 1, true, blk,
                               (size_t)eid * exp_wb, 0, (size_t)eid * exp_sc, 0);
                vm_bump(vm, (ins->flags & 4) ? "matvec4e64" : "matvec4e");
                break;
            }
            case OP_KATMAN4F: {
                int64_t rr = val_as_i64(vm_pop(vm));
                ArrayBuf *ya = vm_req_arr(vm, ins->names[0], ARR_I64, "katman4f");
                ArrayBuf *ba = vm_req_arr(vm, ins->names[1], ARR_I64, "katman4f");
                ArrayBuf *sa = vm_req_arr(vm, ins->names[2], ARR_I64, "katman4f");
                ArrayBuf *xa = vm_req_arr(vm, ins->names[3], ARR_I8, "katman4f");
                if (rr <= 0 || (rr % 16) || rr > ya->len || rr > ba->len || rr > xa->len || sa->len < 1) {
                    die(2, "katman4f: sinir disi");
                }
                uint32_t sib = (uint32_t)(((int64_t *)sa->data)[0] & 0xFFFFFFFFULL);
                float si; memcpy(&si, &sib, 4);
                if (!isfinite(si)) die(2, "katman4f: sonlu degil");
                float *rv = xmalloc((size_t)rr * sizeof(float));
                float mx = 0.0f;
                for (int64_t i = 0; i < rr; i++) {
                    uint32_t bb = (uint32_t)(((int64_t *)ba->data)[i] & 0xFFFFFFFFULL);
                    float bi; memcpy(&bi, &bb, 4);
                    float yv = (float)(int32_t)(((int64_t *)ya->data)[i]);
                    float v = yv * (si / 127.0f) + bi;
                    if (!isfinite(v)) { free(rv); die(2, "katman4f: sonlu degil"); }
                    rv[i] = v > 0.0f ? v : 0.0f;
                    if (rv[i] > mx) mx = rv[i];
                }
                float so = mx / 127.0f;
                if (so == 0.0f) so = 1.0f;
                int8_t *xo = xa->data;
                for (int64_t i = 0; i < rr; i++) {
                    int q = (int)nearbyintf(rv[i] / so);
                    if (q < -127) q = -127;
                    if (q > 127) q = 127;
                    xo[i] = (int8_t)q;
                }
                int32_t sob; memcpy(&sob, &so, 4);
                ((int64_t *)sa->data)[0] = (int64_t)sob;
                free(rv);
                vm_bump(vm, "katman4f");
                break;
            }
            case OP_KAT2: {
                int64_t rr = val_as_i64(vm_pop(vm));
                if ((ins->flags & 16) == 0) {
                    /* nicemle4f */
                    ArrayBuf *xa = vm_req_arr(vm, ins->names[0], ARR_I64, "nicemle4f");
                    ArrayBuf *sa = vm_req_arr(vm, ins->names[1], ARR_I64, "nicemle4f");
                    ArrayBuf *oa = vm_req_arr(vm, ins->names[2], ARR_I8, "nicemle4f");
                    if (rr <= 0 || (rr % 16) || rr > xa->len || rr > oa->len || sa->len < 1) die(2, "nicemle4f: sinir disi");
                    float *xv = xmalloc((size_t)rr * sizeof(float));
                    float mx = 0.0f;
                    for (int64_t i = 0; i < rr; i++) {
                        uint32_t xb = (uint32_t)(((int64_t *)xa->data)[i] & 0xFFFFFFFFULL);
                        memcpy(&xv[i], &xb, 4);
                        if (!isfinite(xv[i])) { free(xv); die(2, "nicemle4f: sonlu degil"); }
                        float a = fabsf(xv[i]);
                        if (a > mx) mx = a;
                    }
                    float so = mx / 127.0f;
                    if (so == 0.0f) so = 1.0f;
                    for (int64_t i = 0; i < rr; i++) {
                        int q = (int)nearbyintf(xv[i] / so);
                        if (q < -127) q = -127;
                        if (q > 127) q = 127;
                        ((int8_t *)oa->data)[i] = (int8_t)q;
                    }
                    int32_t sob; memcpy(&sob, &so, 4);
                    ((int64_t *)sa->data)[0] = (int64_t)sob;
                    free(xv);
                    vm_bump(vm, "nicemle4f");
                } else {
                    /* cikti4f */
                    ArrayBuf *ya = vm_req_arr(vm, ins->names[0], ARR_I64, "cikti4f");
                    ArrayBuf *ba = vm_req_arr(vm, ins->names[1], ARR_I64, "cikti4f");
                    ArrayBuf *sa = vm_req_arr(vm, ins->names[2], ARR_I64, "cikti4f");
                    ArrayBuf *la = vm_req_arr(vm, ins->names[3], ARR_I64, "cikti4f");
                    if (rr <= 0 || (rr % 16) || rr > ya->len || rr > ba->len || rr > la->len || sa->len < 1) die(2, "cikti4f: sinir disi");
                    uint32_t sib = (uint32_t)(((int64_t *)sa->data)[0] & 0xFFFFFFFFULL);
                    float si; memcpy(&si, &sib, 4);
                    if (!isfinite(si)) die(2, "cikti4f: sonlu degil");
                    for (int64_t i = 0; i < rr; i++) {
                        uint32_t bb = (uint32_t)(((int64_t *)ba->data)[i] & 0xFFFFFFFFULL);
                        float bi; memcpy(&bi, &bb, 4);
                        float yv = (float)(int32_t)(((int64_t *)ya->data)[i]);
                        float v = yv * (si / 127.0f) + bi;
                        if (!isfinite(v)) die(2, "cikti4f: sonlu degil");
                        int32_t vb; memcpy(&vb, &v, 4);
                        ((int64_t *)la->data)[i] = (int64_t)vb;
                    }
                    vm_bump(vm, "cikti4f");
                }
                break;
            }
            case OP_TOPK: {
                int64_t kk = val_as_i64(vm_pop(vm));
                int64_t nn = val_as_i64(vm_pop(vm));
                ArrayBuf *sc = vm_req_arr(vm, ins->names[0], ARR_I64, "topk");
                ArrayBuf *ix = vm_req_arr(vm, ins->names[1], ARR_I64, "topk");
                ArrayBuf *vl = vm_req_arr(vm, ins->names[2], ARR_I64, "topk");
                if (nn <= 0 || nn > 1048576 || nn > sc->len || kk <= 0 || kk > 32 || kk > nn || kk > ix->len || kk > vl->len) {
                    die(2, "topk: sinir disi");
                }
                bool is_f = (ins->flags & 1) != 0;
                TopkItem *it = xmalloc((size_t)nn * sizeof(TopkItem));
                for (int64_t i = 0; i < nn; i++) {
                    int64_t raw = ((int64_t *)sc->data)[i];
                    if (is_f) {
                        uint32_t u = (uint32_t)(raw & 0xFFFFFFFFULL);
                        float f; memcpy(&f, &u, 4);
                        if (isnan(f)) { free(it); die(2, "topkf: sonlu degil"); }
                        it[i] = (TopkItem){true, (double)f, 0, i, raw};
                    } else {
                        it[i] = (TopkItem){false, 0.0, raw, i, raw};
                    }
                }
                qsort(it, (size_t)nn, sizeof(TopkItem), is_f ? cmp_topk_f : cmp_topk_i);
                for (int64_t j = 0; j < kk; j++) {
                    ((int64_t *)ix->data)[j] = it[j].idx;
                    ((int64_t *)vl->data)[j] = it[j].raw;
                }
                free(it);
                vm_bump(vm, is_f ? "topkf" : "topk");
                break;
            }
            case OP_MATVEC8: case OP_MATMUL8: {
                int64_t tt = val_as_i64(vm_pop(vm));
                int64_t bb = (ins->op == OP_MATMUL8) ? val_as_i64(vm_pop(vm)) : 1;
                int64_t kk = val_as_i64(vm_pop(vm));
                int64_t rr = val_as_i64(vm_pop(vm));
                bool row_sc = (ins->flags & 8) != 0;
                ArrayBuf *w = vm_req_arr(vm, ins->names[0], ARR_PAK8, "matvec8");
                ArrayBuf *x = vm_req_arr(vm, ins->names[1], ARR_I8, "matvec8");
                ArrayBuf *sc = vm_find_arr(vm, ins->names[2]);
                ArrayBuf *y = vm_req_arr(vm, ins->names[3], ARR_I64, "matvec8");
                if (!sc || (sc->kind != ARR_I64 && sc->kind != ARR_HALF)) die(2, "matvec8: olcek dizisi gecersiz");
                int64_t need_s = row_sc ? rr : rr * (kk / 64);
                if (bb <= 0 || bb > 1024 || rr <= 0 || rr > 1048576 || kk <= 0 || (kk % 64) || kk > 1048576 ||
                    bb * kk > x->len || bb * rr > y->len || rr * kk > w->len || need_s > sc->len || tt < 0 || tt > 8) {
                    die(2, "matvec8: sinir disi");
                }
                const int8_t *pw = w->data, *px = x->data; int64_t *ys = y->data;
                int64_t ng = kk / 64;
                for (int64_t t = 0; t < bb; t++) {
                    const int8_t *xt = px + t * kk;
                    for (int64_t r = 0; r < rr; r++) {
                        if (row_sc) {
                            uint16_t hb = (sc->kind == ARR_HALF) ? ((uint16_t *)sc->data)[r] : (uint16_t)(((int64_t *)sc->data)[r] & 0xFFFF);
                            float sf = jy_f16_to_f32(hb);
                            int32_t acc = 0;
                            for (int64_t k = 0; k < kk; k++) acc += (int32_t)pw[r * kk + k] * xt[k];
                            ys[t * rr + r] = (int64_t)jy_sat_i32((float)acc * sf);
                        } else {
                            float acc4[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                            for (int64_t g = 0; g < ng; g++) {
                                size_t si = (size_t)(r * ng + g);
                                uint16_t hb = (sc->kind == ARR_HALF) ? ((uint16_t *)sc->data)[si] : (uint16_t)(((int64_t *)sc->data)[si] & 0xFFFF);
                                double sf = (double)jy_f16_to_f32(hb);
                                int32_t d4[4] = {0, 0, 0, 0};
                                const int8_t *gw = pw + r * kk + g * 64;
                                const int8_t *gx = xt + g * 64;
                                for (int c = 0; c < 4; c++) {
                                    for (int ln = 0; ln < 4; ln++) {
                                        int lb = c * 16 + ln * 4;
                                        d4[ln] += (int32_t)gw[lb] * gx[lb] + (int32_t)gw[lb + 1] * gx[lb + 1]
                                                + (int32_t)gw[lb + 2] * gx[lb + 2] + (int32_t)gw[lb + 3] * gx[lb + 3];
                                    }
                                }
                                for (int ln = 0; ln < 4; ln++) acc4[ln] = (float)((double)acc4[ln] + (double)d4[ln] * sf);
                            }
                            float vf = (acc4[0] + acc4[1]) + (acc4[2] + acc4[3]);
                            ys[t * rr + r] = (int64_t)jy_sat_i32(vf);
                        }
                    }
                }
                break;
            }
            case OP_TR_OP:
                vm_exec_tr_op(vm, ins);
                break;
            case OP_TR_EXPR: {
                const char *op = ins->s0;
                int64_t vals[4] = {0};
                for (int i = (int)ins->n_arg - 1; i >= 0; i--) vals[i] = val_as_i64(vm_pop(vm));
                if (strcmp(op, "argmax_f") == 0) {
                    ArrayBuf *xa = vm_req_arr(vm, ins->names[0], ARR_F32, "argmax_f");
                    int64_t n = vals[0];
                    if (n <= 0 || n > xa->len) die(2, "argmax_f: sinir disi");
                    const float *x = xa->data;
                    int64_t bi = 0; float bv = x[0];
                    for (int64_t i = 1; i < n; i++) if (x[i] > bv) { bv = x[i]; bi = i; }
                    vm_push(vm, val_int(bi));
                } else if (strcmp(op, "saat_ns") == 0) {
                    vm_push(vm, val_int(jy_monotonic_ns()));
                } else if (strcmp(op, "u8_oku") == 0) {
                    ArrayBuf *p = vm_req_arr(vm, ins->names[0], ARR_PAK8, "u8_oku");
                    int64_t bo = vals[0];
                    if (bo < 0 || (size_t)bo >= p->nbytes) die(2, "u8_oku: sinir disi");
                    vm_push(vm, val_int((int64_t)((const uint8_t *)p->data)[bo]));
                } else if (strcmp(op, "u32_oku") == 0) {
                    ArrayBuf *p = vm_req_arr(vm, ins->names[0], ARR_PAK8, "u32_oku");
                    int64_t bo = vals[0];
                    if (bo < 0 || (size_t)bo + 4 > p->nbytes) die(2, "u32_oku: sinir disi");
                    vm_push(vm, val_int((int64_t)read_u32_le((const uint8_t *)p->data + bo)));
                } else if (strcmp(op, "u64_oku") == 0) {
                    ArrayBuf *p = vm_req_arr(vm, ins->names[0], ARR_PAK8, "u64_oku");
                    int64_t bo = vals[0];
                    if (bo < 0 || (size_t)bo + 8 > p->nbytes) die(2, "u64_oku: sinir disi");
                    vm_push(vm, val_int((int64_t)read_u64_le((const uint8_t *)p->data + bo)));
                } else {
                    die(2, "bilinmeyen TR_EXPR: %s", op);
                }
                break;
            }
        }
    }
}

static void vm_init(VM *vm, Prog *pr) {
    memset(vm, 0, sizeof(*vm));
    vm->pr = pr;
    vm->cur_env = &vm->glob;
    vm->kalite = 1; /* default "kayıpsız" (act_g64=1) */
}

static void vm_free(VM *vm) {
    for (size_t i = 0; i < vm->st_len; i++) val_release(vm->st[i]);
    free(vm->st);
    env_free(&vm->glob);
    for (size_t i = 0; i < vm->fr_len; i++) env_free(&vm->frames[i].env);
    free(vm->frames);
    for (size_t i = 0; i < vm->arr_len; i++) {
        free(vm->arrs[i].name);
        free(vm->arrs[i].data);
    }
    free(vm->arrs);
    free(vm->kcalls);
    memset(vm, 0, sizeof(*vm));
}

static void vm_print_metrics(const VM *vm) {
    fprintf(stderr,
        "{\"act_bytes_read\": %" PRIu64 ", \"act_bytes_written\": %" PRIu64
        ", \"kernel_calls\": {",
        vm->m_a_read, vm->m_a_write);
    for (size_t i = 0; i < vm->kc_len; i++) {
        if (i) fputs(", ", stderr);
        fprintf(stderr, "\"%s\": %" PRIu64, vm->kcalls[i].name, vm->kcalls[i].count);
    }
    fprintf(stderr,
        "}, \"mac_ops\": %" PRIu64 ", \"mac_ops_skipped\": %" PRIu64
        ", \"nonzero_acts\": %" PRIu64 ", \"scale_bytes_read\": %" PRIu64
        ", \"scale_bytes_skipped\": %" PRIu64 ", \"total_acts\": %" PRIu64
        ", \"weight_bytes_read\": %" PRIu64 ", \"weight_bytes_skipped\": %" PRIu64 "}\n",
        vm->m_mac, vm->m_mac_skip, vm->m_nz, vm->m_s_read, vm->m_s_skip,
        vm->m_tot, vm->m_w_read, vm->m_w_skip);
}

static void print_bytecode(const Prog *pr) {
    for (size_t i = 0; i < pr->code_len; i++) {
        const Instr *in = &pr->code[i];
        printf("%zu %s", i, OP_NAMES[in->op]);
        if (in->op == OP_PUSH) {
            if (in->is_flt) printf(" %g", in->fval);
            else printf(" %" PRId64, in->ival);
        } else if (in->op == OP_JMP || in->op == OP_JZ) {
            printf(" %" PRId64, in->ival);
        } else if (in->s0) {
            printf(" %s", in->s0);
        }
        putchar('\n');
    }
}

static bool parse_line(Prog *pr, const char *line, int lineno) {
    TokList tl = {0};
    lex_line(line, &tl);
    if (tl.len == 0) {
        toklist_free(&tl);
        return true;
    }
    Parser ps = {&tl, 0, pr, false};
    bool ok = parse_statement(&ps);
    toklist_free(&tl);
    if (!ok) {
        if (lineno > 0) fprintf(stderr, "Satir %d: sozdizimi hatasi: %s\n", lineno, pr->err);
        else fprintf(stderr, "Sozdizimi hatasi: %s\n", pr->err);
    }
    return ok;
}

static int run_repl(void) {
    Prog pr; prog_init(&pr);
    pr.repl_mode = true;
    VM vm; vm_init(&vm, &pr);
    bool tty = isatty(STDIN_FILENO);
    if (tty) puts("Jytron " JYTRON_VERSION " (bagimsiz yerel calisma zamani; cikmak icin 'cik' veya Ctrl-D)");
    char *line = NULL;
    size_t cap = 0;
    size_t exec_pc = 0;
    for (;;) {
        if (tty) {
            fputs(pr.block_len ? "... " : "jytron> ", stdout);
            fflush(stdout);
        }
        ssize_t r = getline(&line, &cap, stdin);
        if (r < 0) break;
        /* Strip trailing newline */
        while (r > 0 && (line[r - 1] == '\n' || line[r - 1] == '\r')) line[--r] = '\0';
        if (pr.block_len == 0) {
            const char *s = line;
            while (*s && isspace((unsigned char)*s)) s++;
            if (strcmp(s, "exit") == 0 || strcmp(s, "quit") == 0 || strcmp(s, "cik") == 0) break;
        }
        size_t saved_code = pr.code_len;
        size_t saved_blocks = pr.block_len;
        if (!parse_line(&pr, line, 0)) {
            pr.code_len = saved_code;
            pr.block_len = saved_blocks;
            continue;
        }
        if (pr.block_len == 0 && pr.code_len > exec_pc) {
            vm_run_from(&vm, exec_pc);
            exec_pc = pr.code_len;
        }
    }
    if (tty) putchar('\n');
    free(line);
    vm_free(&vm);
    prog_free(&pr);
    return 0;
}

static void print_usage(void) {
    puts("kullanim: jytron [--bytecode] [--metrics] [--version] [-c \"kod\"] [dosya.jy]");
    puts("  (argumansiz calistirildiginda etkilesimli REPL acilir)");
}

int main(int argc, char **argv) {
    fesetround(FE_TONEAREST);
    bool show_bc = false, show_metrics = false;
    const char *inline_code = NULL;
    const char *path = NULL;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--version") == 0 || strcmp(argv[i], "-V") == 0) {
            puts("jytron " JYTRON_VERSION " (standalone C11 VM)");
            return 0;
        } else if (strcmp(argv[i], "--help") == 0 || strcmp(argv[i], "-h") == 0) {
            print_usage();
            return 0;
        } else if (strcmp(argv[i], "--bytecode") == 0) {
            show_bc = true;
        } else if (strcmp(argv[i], "--metrics") == 0) {
            show_metrics = true;
        } else if (strcmp(argv[i], "-c") == 0) {
            if (i + 1 >= argc) die(1, "Hata: -c bir kod dizgesi bekliyor");
            inline_code = argv[++i];
        } else if (argv[i][0] == '-' && argv[i][1] != '\0') {
            die(1, "Bilinmeyen secenek: %s", argv[i]);
        } else {
            if (path) die(1, "Birden fazla dosya belirtildi");
            path = argv[i];
        }
    }

    if (!path && !inline_code) {
        return run_repl();
    }

    Prog pr; prog_init(&pr);
    if (inline_code) {
        char *dup = xstrdup(inline_code);
        char *save = NULL;
        int ln = 1;
        for (char *tok = strtok_r(dup, "\n;", &save); tok; tok = strtok_r(NULL, "\n;", &save), ln++) {
            if (!parse_line(&pr, tok, ln)) { free(dup); prog_free(&pr); return 1; }
        }
        free(dup);
    } else {
        FILE *f = fopen(path, "r");
        if (!f) die(1, "Hata: dosya acilamadi: %s (%s)", path, strerror(errno));
        char *line = NULL;
        size_t cap = 0;
        int ln = 1;
        while (getline(&line, &cap, f) >= 0) {
            if (!parse_line(&pr, line, ln++)) {
                free(line); fclose(f); prog_free(&pr);
                return 1;
            }
        }
        free(line);
        fclose(f);
    }

    if (pr.block_len != 0) {
        fprintf(stderr, "Hata: son ile kapatilmamis blok var\n");
        prog_free(&pr);
        return 1;
    }
    if (show_bc) {
        print_bytecode(&pr);
        prog_free(&pr);
        return 0;
    }

    VM vm; vm_init(&vm, &pr);
    vm_run_from(&vm, 0);
    if (show_metrics) vm_print_metrics(&vm);
    vm_free(&vm);
    prog_free(&pr);
    return 0;
}
