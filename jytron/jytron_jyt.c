/*
 * Jytron v2.1.0 Compiler (pure C11, zero external libraries).
 * Multi-target: aarch64-linux (W^X zero-libc ELF64, NEON SDOT.4s, futex pool, rt-SHA256),
 *               x86_64-linux  (W^X zero-libc ELF64, CMOV, SSE2 f64, seccomp-bpf, HTTP/1.1),
 *               wasm32 / web  (compact WebAssembly + zero-dependency standalone HTML/JS),
 *               wgsl          (WebGPU WGSL fragment/compute shaders).
 *
 * Features in v2.1.0:
 *   - Progressive [cap: ...] seals (--seal / --report / --no-fold / --target)
 *   - Channels @0/@in (rc=9), @1/@out, @2/@err
 *   - Types: s4 ([-7..+7], rc=6), i64/u8/i32/u64 (rc=5), f32/f64 (IEEE-754), str, html_escape
 *   - Fixed SIMD s4[N] (NEON SDOT.4s, optional persistent clone/futex pool [cap: cpu N])
 *   - Exhaustive 3-pole (- / 0 / +, CSEL/CMOV/select) & sub-band matching (-7..-1 / 0 / 1..7)
 *   - Bounded pure rules & recursion (rc=8), state, cell (dirty-flag cached), frame, 0..N | i ->
 *   - SoA ECS table[N] { col: T, ... }, bytes[N] raw binary I/O (self-hosting)
 *   - Drawing canvas[W, H] -> .ppm & real RFC 2083 .png (inline CRC-32 + Adler-32 + zlib!)
 *   - Audio audio[N] -> real 44B RIFF/WAVE PCM16 mono .wav
 *   - Zero-capability modules: use "mod.ktp" [{ granted_caps }] [sha256:"..."]
 *   - Runtime FIPS 180-4 SHA-256 verification (rc=7 on post-compile tamper!)
 *   - Linux sandbox ([cap: sandbox]): RLIMIT_CPU + PR_SET_NO_NEW_PRIVS + seccomp-bpf
 *   - Zero-libc HTTP/1.1 TCP server: [cap: net(listen:"host:port", max_reqs:N)] + serve req -> @net
 *
 * Exit codes of emitted binaries:
 *   0 = ok | 4 = file/net I/O error | 5 = div/0 | 6 = invalid s4 (-8 / range)
 *   7 = runtime SHA-256 mismatch | 8 = rule/type range violation | 9 = invalid @in integer
 */
#define _POSIX_C_SOURCE 200809L

#include <ctype.h>
#include <errno.h>
#include <inttypes.h>
#include <limits.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

/* v20 CLI capability grants — file & network access are DEFAULT OFF! */
static int g_allow_file = 0;
static int g_allow_out_file = 0;
static int g_allow_net = 0;
static int g_require_sha = 0;
static int g_strict_bounds = 1;
static int g_is_jytron_jyt = 0;

#include "jyasm.h"
#include "sha256.h"
#include "jytron_types.h"
#include "jytron_assets.h"
#include "jytron_math.h"
#include "jytron_opt.h"
#include "jytron_seccomp.h"
#include "jytron_arm64_ext.h"
#include "jytron_x64.h"
#include "jytron_wasm.h"
#include "jytron_wgsl.h"
#include "jytron_targets_extra.h"
#include "jytron_v19_sdot.h"

/* ARM64 CSEL Xd, Xn, Xm, cond (not in jyasm.h) */
static inline uint32_t k_csel(int d, int n, int m, int cond) {
    return 0x9A800000U | ((uint32_t)m << 16) | ((uint32_t)cond << 12) | ((uint32_t)n << 5) | (uint32_t)d;
}

static void k_die(int line, const char *fmt, ...) {
    va_list ap;
    if (line > 0) fprintf(stderr, "jytron error (line %d): ", line);
    else fprintf(stderr, "jytron error: ");
    va_start(ap, fmt);
    vfprintf(stderr, fmt, ap);
    va_end(ap);
    fprintf(stderr, "\n");
    exit(1);
}

static inline void k_sub_sp_imm(JyAsm *a, uint64_t imm) {
    uint64_t hi = (imm >> 12) & 0xFFFULL;
    uint64_t lo = imm & 0xFFFULL;
    if (imm > 0xFFFFFFULL) k_die(0, "arena size exceeds 16 MiB static stack limit");
    if (hi) ja_e(a, ja_sub_i_lsl12(31, 31, (uint32_t)hi));
    if (lo) ja_e(a, ja_sub_i(31, 31, (uint32_t)lo));
}

static inline void k_add_sp_imm(JyAsm *a, uint64_t imm) {
    uint64_t hi = (imm >> 12) & 0xFFFULL;
    uint64_t lo = imm & 0xFFFULL;
    if (imm > 0xFFFFFFULL) k_die(0, "frame size exceeds 16 MiB limit");
    if (hi) ja_e(a, ja_add_i_lsl12(31, 31, (uint32_t)hi));
    if (lo) ja_e(a, ja_add_i(31, 31, (uint32_t)lo));
}

static uint64_t align16(uint64_t x) { return (x + 15ULL) & ~15ULL; }

/* ---------------- Allocation helpers ---------------- */
static void *xcalloc(size_t n, size_t sz) {
    void *p = calloc(n, sz);
    if (!p) k_die(0, "out of memory");
    return p;
}

static void *xrealloc(void *p, size_t sz) {
    void *q = realloc(p, sz);
    if (!q) k_die(0, "out of memory");
    return q;
}

/* ---------------- AST (defined in jytron_types.h) ---------------- */

static Expr *new_expr(ExprKind k, int line) {
    Expr *e = (Expr *)xcalloc(1, sizeof(Expr));
    e->kind = k;
    e->line = line;
    return e;
}

static void free_expr(Expr *e) {
    if (!e) return;
    free_expr(e->lhs);
    free_expr(e->rhs);
    free_expr(e->m_neg);
    free_expr(e->m_zero);
    free_expr(e->m_pos);
    free(e->str);
    for (int i = 0; i < e->n_args; i++) free_expr(e->args[i]);
    free(e);
}

static void free_stmt(Stmt *s) {
    free_expr(s->expr);
    free_expr(s->idx_expr);
    for (int k = 0; k < 7; k++) free_expr(s->plot_args[k]);
    free(s->str);
    free(s->vec_data);
    for (int j = 0; j < 3; j++) {
        free(s->arms[j].str);
        free_expr(s->arms[j].expr);
        for (int k = 0; k < 5; k++) free_expr(s->arms[j].plot_args[k]);
    }
    for (int j = 0; j < s->n_subbands; j++) {
        free(s->subbands[j].str);
        free_expr(s->subbands[j].expr);
    }
    for (int j = 0; j < s->n_shape_arms; j++) {
        free(s->shape_arms[j].str);
        free_expr(s->shape_arms[j].expr);
    }
    for (int j = 0; j < s->n_routes; j++) {
        free(s->routes[j].body);
    }
    for (int i = 0; i < s->n_body; i++) free_stmt(&s->body[i]);
    free(s->body);
}

static void free_program(Program *p) {
    free(p->cap.file_bytes);
    for (int r = 0; r < p->n_rules; r++) {
        for (int i = 0; i < p->rules[r].n_locals; i++) free_stmt(&p->rules[r].locals[i]);
        free(p->rules[r].locals);
        free_expr(p->rules[r].ret_expr);
    }
    for (int i = 0; i < p->n_stmts; i++) free_stmt(&p->stmts[i]);
    free(p->stmts);
    for (int i = 0; i < p->n_vars; i++) { free(p->vars[i].vec_data); free(p->vars[i].str_val); }
}

/* ---------------- Lexer ---------------- */
typedef struct {
    const char *src;
    size_t len;
    size_t pos;
    int line;
} Lexer;

static void skip_hws(Lexer *lx) {
    while (lx->pos < lx->len) {
        char c = lx->src[lx->pos];
        if (c == ' ' || c == '\t' || c == '\r') lx->pos++;
        else if (c == '/' && lx->pos + 1 < lx->len && lx->src[lx->pos + 1] == '/') {
            while (lx->pos < lx->len && lx->src[lx->pos] != '\n') lx->pos++;
        } else break;
    }
}

static void skip_ws_nl(Lexer *lx) {
    while (lx->pos < lx->len) {
        char c = lx->src[lx->pos];
        if (c == ' ' || c == '\t' || c == '\r') lx->pos++;
        else if (c == '\n') { lx->line++; lx->pos++; }
        else if (c == '/' && lx->pos + 1 < lx->len && lx->src[lx->pos + 1] == '/') {
            while (lx->pos < lx->len && lx->src[lx->pos] != '\n') lx->pos++;
        } else break;
    }
}

/* Peek indentation column of the next non-blank/non-comment line (-1 at EOF). */
static int peek_next_indent(Lexer *lx) {
    size_t p = lx->pos;
    for (;;) {
        int col = 0;
        while (p < lx->len && (lx->src[p] == ' ' || lx->src[p] == '\t' || lx->src[p] == '\r')) {
            col += (lx->src[p] == '\t') ? 2 : 1;
            p++;
        }
        if (p >= lx->len) return -1;
        if (lx->src[p] == '\n') { p++; continue; }
        if (lx->src[p] == '/' && p + 1 < lx->len && lx->src[p + 1] == '/') {
            while (p < lx->len && lx->src[p] != '\n') p++;
            continue;
        }
        return col;
    }
}

/* Current line indentation measured from preceding '\n'. */
static int current_line_indent(const Lexer *lx) {
    size_t p = lx->pos;
    while (p > 0 && lx->src[p - 1] != '\n') p--;
    int col = 0;
    while (p < lx->len && (lx->src[p] == ' ' || lx->src[p] == '\t')) {
        col += (lx->src[p] == '\t') ? 2 : 1;
        p++;
    }
    return col;
}

static int at_eof(Lexer *lx) { skip_ws_nl(lx); return lx->pos >= lx->len; }

static int match_ch(Lexer *lx, char ch) {
    skip_hws(lx);
    if (lx->pos < lx->len && lx->src[lx->pos] == ch) { lx->pos++; return 1; }
    return 0;
}

static int match_str(Lexer *lx, const char *tok) {
    skip_hws(lx);
    size_t tl = strlen(tok);
    if (lx->pos + tl <= lx->len && memcmp(lx->src + lx->pos, tok, tl) == 0) {
        lx->pos += tl;
        return 1;
    }
    return 0;
}

static int match_kw(Lexer *lx, const char *kw) {
    skip_hws(lx);
    size_t kl = strlen(kw);
    if (lx->pos + kl <= lx->len && memcmp(lx->src + lx->pos, kw, kl) == 0) {
        char next = (lx->pos + kl < lx->len) ? lx->src[lx->pos + kl] : '\0';
        if (!(isalnum((unsigned char)next) || next == '_')) {
            lx->pos += kl;
            return 1;
        }
    }
    return 0;
}

static int peek_ident(Lexer *lx, char out[64]) {
    skip_hws(lx);
    size_t p = lx->pos;
    if (p >= lx->len) return 0;
    char c = lx->src[p];
    if (!(isalpha((unsigned char)c) || c == '_')) return 0;
    size_t i = 0;
    while (p < lx->len && (isalnum((unsigned char)lx->src[p]) || lx->src[p] == '_')) {
        if (i + 1 >= 64) k_die(lx->line, "identifier too long");
        out[i++] = lx->src[p++];
    }
    out[i] = '\0';
    return 1;
}

static int read_ident(Lexer *lx, char out[64]) {
    if (!peek_ident(lx, out)) return 0;
    lx->pos += strlen(out);
    return 1;
}

static int peek_ch(Lexer *lx) { skip_hws(lx); return (lx->pos < lx->len) ? (unsigned char)lx->src[lx->pos] : -1; }

static int read_u64(Lexer *lx, uint64_t *out) {
    skip_hws(lx);
    if (lx->pos >= lx->len || !isdigit((unsigned char)lx->src[lx->pos])) return 0;
    uint64_t v = 0;
    while (lx->pos < lx->len && isdigit((unsigned char)lx->src[lx->pos])) {
        uint64_t d = (uint64_t)(lx->src[lx->pos++] - '0');
        if (v > (UINT64_MAX - d) / 10ULL) k_die(lx->line, "integer literal overflow");
        v = v * 10ULL + d;
    }
    *out = v;
    return 1;
}

static int read_signed_i64(Lexer *lx, int64_t *out) {
    skip_hws(lx);
    int neg = 0;
    if (match_ch(lx, '+')) neg = 0;
    else if (match_ch(lx, '-')) neg = 1;
    uint64_t u = 0;
    if (!read_u64(lx, &u)) return 0;
    if (neg) {
        if (u > (uint64_t)INT64_MAX + 1ULL) k_die(lx->line, "integer literal underflow");
        *out = (u == (uint64_t)INT64_MAX + 1ULL) ? INT64_MIN : -(int64_t)u;
    } else {
        if (u > (uint64_t)INT64_MAX) k_die(lx->line, "integer literal overflow");
        *out = (int64_t)u;
    }
    return 1;
}

static char *read_string(Lexer *lx, size_t *out_len) {
    skip_hws(lx);
    if (lx->pos >= lx->len || lx->src[lx->pos] != '"') return NULL;
    int start_line = lx->line;
    lx->pos++;
    char *buf = (char *)malloc(K_MAX_STR);
    if (!buf) k_die(start_line, "out of memory");
    size_t n = 0;
    while (lx->pos < lx->len && lx->src[lx->pos] != '"') {
        char c = lx->src[lx->pos++];
        if (c == '\n') k_die(start_line, "unterminated string literal");
        if (c == '\\') {
            if (lx->pos >= lx->len) k_die(start_line, "unterminated escape in string");
            char e = lx->src[lx->pos++];
            switch (e) {
                case 'n': c = '\n'; break;
                case 't': c = '\t'; break;
                case 'r': c = '\r'; break;
                case '\\': c = '\\'; break;
                case '"': c = '"'; break;
                default:
                    free(buf);
                    k_die(lx->line, "unsupported escape sequence '\\%c'", e);
            }
        }
        if (n + 1 >= K_MAX_STR) { free(buf); k_die(lx->line, "string literal too large"); }
        buf[n++] = c;
    }
    if (lx->pos >= lx->len || lx->src[lx->pos] != '"') { free(buf); k_die(start_line, "unterminated string literal"); }
    lx->pos++;
    buf[n] = '\0';
    if (out_len) *out_len = n;
    return buf;
}

static void k_check_safe_path(int line, const char *path) {
    if (!path || path[0] == '\0') k_die(line, "security: empty path denied");
    for (const char *p = path; *p; ) {
        while (*p == '/') p++;
        if (p[0] == '.' && p[1] == '.' && (p[2] == '/' || p[2] == '\0')) {
            k_die(line, "security: path traversal '..' denied in '%s'", path);
        }
        while (*p && *p != '/') p++;
    }
}

static int peek_is_ekran(const Lexer *lx) {
    size_t p = lx->pos;
    while (p < lx->len && (lx->src[p] == ' ' || lx->src[p] == '\t')) p++;
    if (p + 5 <= lx->len && strncmp(lx->src + p, "ekran", 5) == 0) {
        if (p + 5 >= lx->len || (!isalnum((unsigned char)lx->src[p + 5]) && lx->src[p + 5] != '_'))
            return 1;
    }
    return 0;
}

static int read_channel_any(Lexer *lx, int allow_in) {
    skip_hws(lx);
    if (!allow_in && peek_is_ekran(lx)) {
        lx->pos += 5;
        return 1;
    }
    if (lx->pos >= lx->len || lx->src[lx->pos] != '@') {
        k_die(lx->line, allow_in ? "expected @0/@in" : "expected channel (ekran, @1, @out, @ekran, @2, @err)");
    }
    lx->pos++;
    if (lx->pos < lx->len && isdigit((unsigned char)lx->src[lx->pos])) {
        uint64_t fd = 0;
        if (!read_u64(lx, &fd)) k_die(lx->line, "invalid channel number");
        if (allow_in) {
            if (fd == 0) return 0;
            k_die(lx->line, "expected @0/@in for input");
        }
        if (fd == 1) return 1;
        if (fd == 2) return 2;
        k_die(lx->line, "unsupported output channel @%" PRIu64 " (use ekran, @1/@out, or @2/@err)", fd);
    }
    char alias[64];
    if (!read_ident(lx, alias)) k_die(lx->line, "expected channel name after '@'");
    if (allow_in) {
        if (strcmp(alias, "in") == 0) return 0;
        k_die(lx->line, "expected @in/@0 for input, got '@%s'", alias);
    }
    if (strcmp(alias, "out") == 0 || strcmp(alias, "ekran") == 0) return 1;
    if (strcmp(alias, "err") == 0) return 2;
    k_die(lx->line, "unknown channel '@%s' (use ekran, @1/@out/@ekran, or @2/@err)", alias);
    return 1;
}

static int read_channel(Lexer *lx) { return read_channel_any(lx, 0); }

static uint64_t read_size_lit(Lexer *lx) {
    uint64_t v = 0;
    if (!read_u64(lx, &v)) k_die(lx->line, "expected size literal");
    skip_hws(lx);
    uint64_t mult = 1;
    if (lx->pos < lx->len) {
        if (lx->src[lx->pos] == 'K' || lx->src[lx->pos] == 'k') {
            lx->pos++;
            if (lx->pos < lx->len && (lx->src[lx->pos] == 'B' || lx->src[lx->pos] == 'b')) lx->pos++;
            mult = 1024ULL;
        } else if (lx->src[lx->pos] == 'M' || lx->src[lx->pos] == 'm') {
            lx->pos++;
            if (lx->pos < lx->len && (lx->src[lx->pos] == 'B' || lx->src[lx->pos] == 'b')) lx->pos++;
            mult = 1024ULL * 1024ULL;
        } else if (lx->src[lx->pos] == 'B' || lx->src[lx->pos] == 'b') {
            lx->pos++;
        }
    }
    if (v > UINT64_MAX / mult) k_die(lx->line, "size literal overflow");
    return v * mult;
}

static uint64_t read_count_lit(Lexer *lx) {
    uint64_t v = 0;
    if (!read_u64(lx, &v)) k_die(lx->line, "expected ops count literal");
    skip_hws(lx);
    uint64_t mult = 1;
    if (lx->pos < lx->len) {
        if (lx->src[lx->pos] == 'K' || lx->src[lx->pos] == 'k') { lx->pos++; mult = 1000ULL; }
        else if (lx->src[lx->pos] == 'M' || lx->src[lx->pos] == 'm') { lx->pos++; mult = 1000000ULL; }
    }
    if (v > UINT64_MAX / mult) k_die(lx->line, "ops count overflow");
    return v * mult;
}

static void expect_nl_or_eof(Lexer *lx) {
    skip_hws(lx);
    if (lx->pos >= lx->len) return;
    if (lx->src[lx->pos] == '\n') { lx->line++; lx->pos++; return; }
    k_die(lx->line, "unexpected trailing token near '%c'", lx->src[lx->pos]);
}

/* ---------------- File loader & SHA-256 ---------------- */
static uint8_t *read_entire_file(const char *path, size_t *out_size, int line) {
    FILE *f = fopen(path, "rb");
    if (!f) k_die(line, "cannot open file '%s': %s", path, strerror(errno));
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); k_die(line, "cannot seek file '%s'", path); }
    long sz = ftell(f);
    if (sz < 0 || sz > 64L * 1024L * 1024L) { fclose(f); k_die(line, "invalid or oversized file '%s'", path); }
    rewind(f);
    uint8_t *buf = (uint8_t *)malloc((size_t)sz + 1);
    if (!buf) { fclose(f); k_die(line, "out of memory reading '%s'", path); }
    size_t got = sz > 0 ? fread(buf, 1, (size_t)sz, f) : 0;
    fclose(f);
    if (got != (size_t)sz) { free(buf); k_die(line, "short read on '%s'", path); }
    buf[sz] = 0;
    if (out_size) *out_size = (size_t)sz;
    return buf;
}

static int hex_equal_ci(const char *a, const char *b) {
    for (int i = 0; i < 64; i++) {
        if (tolower((unsigned char)a[i]) != tolower((unsigned char)b[i])) return 0;
    }
    return 1;
}

static void hex64_to_words(const char hex[65], uint32_t out[8]) {
    for (int i = 0; i < 8; i++) {
        uint32_t w = 0;
        for (int j = 0; j < 8; j++) {
            char c = hex[i * 8 + j];
            uint32_t d = (uint32_t)((c >= '0' && c <= '9') ? (c - '0') : (tolower((unsigned char)c) - 'a' + 10));
            w = (w << 4) | d;
        }
        out[i] = w;
    }
}

/* ---------------- Dynamic stmt list helper ---------------- */
static Stmt *push_stmt(Stmt **arr, int *n, int *cap) {
    if (*n == *cap) {
        *cap = *cap ? (*cap * 2) : 16;
        *arr = (Stmt *)xrealloc(*arr, (size_t)(*cap) * sizeof(Stmt));
    }
    Stmt *s = &(*arr)[(*n)++];
    memset(s, 0, sizeof(*s));
    return s;
}

static char g_src_dir[512] = ".";
static int g_in_use_module = 0;
static uint32_t g_mod_caps = 0;

static void set_src_dir_from_path(const char *path) {
    const char *sl = strrchr(path, '/');
    if (sl && (size_t)(sl - path) < sizeof(g_src_dir) - 1) {
        size_t n = (size_t)(sl - path);
        if (n == 0) { strcpy(g_src_dir, "/"); }
        else { memcpy(g_src_dir, path, n); g_src_dir[n] = '\0'; }
    } else strcpy(g_src_dir, ".");
}

static void require_mod_cap(int line, uint32_t bit, const char *label) {
    if (g_in_use_module && !(g_mod_caps & bit)) {
        k_die(line, "module capability denied: imported module cannot use '%s' (grant explicitly via use \"mod\" { %s })", label, label);
    }
}

/* ---------------- Parser ---------------- */
static Expr *parse_expr(Lexer *lx);
static int is_rule_name(const Program *prog, const char *name);

static Expr *parse_dot_or_var_expr(Lexer *lx) {
    int line = lx->line;
    size_t save_pos = lx->pos;
    int save_line = lx->line;
    char a[64], b[64];
    if (read_ident(lx, a) && match_ch(lx, '*') && read_ident(lx, b) && match_str(lx, "->") && match_kw(lx, "sum")) {
        Expr *e = new_expr(EXPR_DOT, line);
        strcpy(e->name, a);
        strcpy(e->name2, b);
        return e;
    }
    lx->pos = save_pos;
    lx->line = save_line;
    return NULL;
}

static int read_float_lit(Lexer *lx, double *out) {
    size_t p = lx->pos;
    if (p >= lx->len || !isdigit((unsigned char)lx->src[p])) return 0;
    while (p < lx->len && isdigit((unsigned char)lx->src[p])) p++;
    if (p + 1 >= lx->len || lx->src[p] != '.' || !isdigit((unsigned char)lx->src[p + 1])) return 0;
    p++;
    while (p < lx->len && isdigit((unsigned char)lx->src[p])) p++;
    char buf[64]; size_t n = p - lx->pos;
    if (n >= sizeof(buf)) return 0;
    memcpy(buf, lx->src + lx->pos, n); buf[n] = '\0';
    *out = strtod(buf, NULL);
    lx->pos = p;
    return 1;
}

static Expr *parse_primary(Lexer *lx) {
    int line = lx->line;
    if (peek_ch(lx) == '"') {
        Expr *e = new_expr(EXPR_STR_LIT, line);
        e->str = read_string(lx, &e->str_len);
        return e;
    }
    if (peek_ch(lx) == '(') {
        size_t save_pos = lx->pos;
        int save_line = lx->line;
        match_ch(lx, '(');
        char a[64], b[64];
        if (read_ident(lx, a) && match_ch(lx, '*') && read_ident(lx, b) && match_ch(lx, ')') &&
            match_str(lx, "->") && match_kw(lx, "sum")) {
            Expr *e = new_expr(EXPR_DOT, line);
            strcpy(e->name, a);
            strcpy(e->name2, b);
            return e;
        }
        lx->pos = save_pos;
        lx->line = save_line;
        match_ch(lx, '(');
        Expr *inner = parse_expr(lx);
        if (!match_ch(lx, ')')) k_die(lx->line, "expected ')'");
        return inner;
    }

    double fv = 0.0;
    if (read_float_lit(lx, &fv)) {
        Expr *e = new_expr(EXPR_FLOAT, line);
        e->fval = fv; e->is_float = 1;
        return e;
    }

    uint64_t u = 0;
    if (read_u64(lx, &u)) {
        if (u > (uint64_t)INT64_MAX && u != (uint64_t)INT64_MAX + 1ULL) {
            k_die(line, "integer literal exceeds i64 range");
        }
        Expr *e = new_expr(EXPR_INT, line);
        e->ival = (int64_t)u;
        return e;
    }

    char id[64];
    if (peek_ident(lx, id)) {
        if (strcmp(id, "print") == 0 || strcmp(id, "Print") == 0) {
            k_die(line, "print(...) is not Jytron syntax; use \"text\" -> @1 (or @out)");
        }
        if (strcmp(id, "if") == 0 || strcmp(id, "else") == 0) {
            k_die(line, "'%s' is not Jytron syntax; use 3-pole decision: x ?  + : ...  0 : ...  - : ...", id);
        }
        Expr *dot = parse_dot_or_var_expr(lx);
        if (dot) return dot;
        read_ident(lx, id);
        /* html_escape("...") / json_escape("...") / len(...) built-ins */
        if (strcmp(id, "html_escape") == 0 && match_ch(lx, '(')) {
            Expr *e = new_expr(EXPR_HTML_ESC, line);
            e->lhs = parse_expr(lx);
            if (!match_ch(lx, ')')) k_die(lx->line, "expected ')' after html_escape(...)");
            return e;
        }
        if (strcmp(id, "json_escape") == 0 && match_ch(lx, '(')) {
            Expr *e = new_expr(EXPR_JSON_ESC, line);
            e->lhs = parse_expr(lx);
            if (!match_ch(lx, ')')) k_die(lx->line, "expected ')' after json_escape(...)");
            return e;
        }
        if (strcmp(id, "len") == 0 && match_ch(lx, '(')) {
            Expr *e = new_expr(EXPR_STR_LEN, line);
            e->lhs = parse_expr(lx);
            if (!match_ch(lx, ')')) k_die(lx->line, "expected ')' after len(...)");
            return e;
        }
        /* Zero-libc stdlib builtins: sqrt, sin, cos, abs, min, max, clamp, clock_ns, nproc */
        {
            KBuiltinKind bi = KBI_NONE;
            int need_args = -1;
            if (strcmp(id, "sqrt") == 0)         { bi = KBI_SQRT; need_args = 1; }
            else if (strcmp(id, "sin") == 0)     { bi = KBI_SIN; need_args = 1; }
            else if (strcmp(id, "cos") == 0)     { bi = KBI_COS; need_args = 1; }
            else if (strcmp(id, "abs") == 0)     { bi = KBI_ABS; need_args = 1; }
            else if (strcmp(id, "min") == 0)     { bi = KBI_MIN; need_args = 2; }
            else if (strcmp(id, "max") == 0)     { bi = KBI_MAX; need_args = 2; }
            else if (strcmp(id, "clamp") == 0)   { bi = KBI_CLAMP; need_args = 3; }
            else if (strcmp(id, "clock_ns") == 0){ bi = KBI_CLOCK_NS; need_args = 0; }
            else if (strcmp(id, "nproc") == 0)   { bi = KBI_NPROC; need_args = 0; }
            else if (strcmp(id, "find_byte") == 0){ bi = KBI_FIND_BYTE; need_args = 2; }
            else if (strcmp(id, "json_int") == 0){ bi = KBI_JSON_INT; need_args = 2; }
            else if (strcmp(id, "sdot_i8") == 0) { bi = KBI_SDOT_I8; need_args = 3; }
            else if (strcmp(id, "b_get32") == 0) { bi = KBI_B_GET32; need_args = 2; }
            if (bi != KBI_NONE && match_ch(lx, '(')) {
                Expr *e = new_expr(EXPR_BUILTIN, line);
                e->builtin = bi;
                if (!match_ch(lx, ')')) {
                    for (;;) {
                        if (e->n_args >= K_MAX_PARAMS) k_die(line, "too many args for builtin '%s'", id);
                        e->args[e->n_args++] = parse_expr(lx);
                        if (match_ch(lx, ',')) continue;
                        if (match_ch(lx, ')')) break;
                        k_die(lx->line, "expected ',' or ')' in '%s(...)'", id);
                    }
                }
                if (e->n_args != need_args) k_die(line, "builtin '%s' expects %d arg(s), got %d", id, need_args, e->n_args);
                e->is_float = (bi == KBI_SQRT || bi == KBI_SIN || bi == KBI_COS);
                return e;
            }
        }
        /* SoA table read: t.col[idx] */
        if (match_ch(lx, '.')) {
            char col[64];
            if (!read_ident(lx, col) || !match_ch(lx, '[')) k_die(lx->line, "expected table.col[idx]");
            Expr *e = new_expr(EXPR_TABLE_GET, line);
            strcpy(e->name, id); strcpy(e->name2, col);
            e->lhs = parse_expr(lx);
            if (!match_ch(lx, ']')) k_die(lx->line, "expected ']' closing table index");
            return e;
        }
        /* Byte buffer read: buf[idx] */
        if (match_ch(lx, '[')) {
            Expr *e = new_expr(EXPR_BUF_GET, line);
            strcpy(e->name, id);
            e->lhs = parse_expr(lx);
            if (!match_ch(lx, ']')) k_die(lx->line, "expected ']' closing buffer index");
            return e;
        }
        if (match_ch(lx, '(')) {
            Expr *c = new_expr(EXPR_CALL, line);
            strcpy(c->name, id);
            if (!match_ch(lx, ')')) {
                for (;;) {
                    if (c->n_args >= K_MAX_PARAMS) k_die(line, "too many arguments in call to '%s'", id);
                    c->args[c->n_args++] = parse_expr(lx);
                    if (match_ch(lx, ',')) continue;
                    if (match_ch(lx, ')')) break;
                    k_die(lx->line, "expected ',' or ')' in call to '%s'", id);
                }
            }
            return c;
        }
        Expr *e = new_expr(EXPR_VAR, line);
        strcpy(e->name, id);
        return e;
    }

    k_die(lx->line, "expected expression");
    return NULL;
}

static Expr *parse_unary(Lexer *lx) {
    int line = lx->line;
    if (match_ch(lx, '+')) return parse_unary(lx);
    if (match_ch(lx, '-')) {
        skip_hws(lx);
        size_t save_pos = lx->pos;
        uint64_t u = 0;
        if (read_u64(lx, &u) && u == (uint64_t)INT64_MAX + 1ULL) {
            Expr *e = new_expr(EXPR_INT, line);
            e->ival = INT64_MIN;
            return e;
        }
        lx->pos = save_pos;
        Expr *sub = parse_unary(lx);
        if (sub->kind == EXPR_INT && sub->ival != INT64_MIN) { sub->ival = -sub->ival; return sub; }
        if (sub->kind == EXPR_FLOAT) { sub->fval = -sub->fval; return sub; }
        Expr *e = new_expr(EXPR_NEG, line);
        e->lhs = sub;
        return e;
    }
    return parse_primary(lx);
}

static Expr *parse_term(Lexer *lx) {
    Expr *lhs = parse_unary(lx);
    for (;;) {
        int line = lx->line;
        if (match_ch(lx, '*')) {
            Expr *rhs = parse_unary(lx);
            Expr *b = new_expr(EXPR_BIN, line);
            b->op = '*'; b->lhs = lhs; b->rhs = rhs; lhs = b;
        } else if (match_ch(lx, '/')) {
            Expr *rhs = parse_unary(lx);
            Expr *b = new_expr(EXPR_BIN, line);
            b->op = '/'; b->lhs = lhs; b->rhs = rhs; lhs = b;
        } else if (match_ch(lx, '%')) {
            Expr *rhs = parse_unary(lx);
            Expr *b = new_expr(EXPR_BIN, line);
            b->op = '%'; b->lhs = lhs; b->rhs = rhs; lhs = b;
        } else break;
    }
    return lhs;
}

static Expr *parse_expr(Lexer *lx) {
    Expr *lhs = parse_term(lx);
    for (;;) {
        int line = lx->line;
        size_t save_pos = lx->pos;
        if (match_str(lx, "->")) { lx->pos = save_pos; break; }
        if (match_ch(lx, '+')) {
            Expr *rhs = parse_term(lx);
            Expr *b = new_expr(EXPR_BIN, line);
            b->op = '+'; b->lhs = lhs; b->rhs = rhs; lhs = b;
        } else if (match_ch(lx, '-')) {
            Expr *rhs = parse_term(lx);
            Expr *b = new_expr(EXPR_BIN, line);
            b->op = '-'; b->lhs = lhs; b->rhs = rhs; lhs = b;
        } else break;
    }
    return lhs;
}

static int parse_pole_idx(Lexer *lx) {
    skip_ws_nl(lx);
    int line = lx->line;
    if (match_ch(lx, '-')) {
        if (peek_ch(lx) >= '0' && peek_ch(lx) <= '9') {
            k_die(line, "non-exhaustive pole arm; use '-' (covers all < 0), '0', and '+' (covers all > 0)");
        }
        return 0;
    }
    if (match_ch(lx, '+')) {
        if (peek_ch(lx) >= '0' && peek_ch(lx) <= '9') {
            k_die(line, "non-exhaustive pole arm; use '-' (covers all < 0), '0', and '+' (covers all > 0)");
        }
        return 2;
    }
    if (match_ch(lx, '0')) {
        if (peek_ch(lx) >= '0' && peek_ch(lx) <= '9') k_die(line, "invalid pole label; expected '-', '0', or '+'");
        return 1;
    }
    k_die(line, "expected pole arm label ('+', '0', or '-')");
    return 0;
}

static void parse_cap_header(Lexer *lx, CapSpec *cap) {
    cap->has_cap = 1;
    for (;;) {
        skip_ws_nl(lx);
        if (match_ch(lx, ']')) break;
        int line = lx->line;
        if (peek_ch(lx) == '@') {
            size_t sp0 = lx->pos;
            lx->pos++;
            if (lx->pos < lx->len && lx->src[lx->pos] == '0') {
                lx->pos++; cap->has_stdin = 1;
            } else if (lx->pos + 2 <= lx->len && strncmp(lx->src + lx->pos, "in", 2) == 0 &&
                       (lx->pos + 2 >= lx->len || !isalnum((unsigned char)lx->src[lx->pos + 2]))) {
                lx->pos += 2; cap->has_stdin = 1;
            } else {
                lx->pos = sp0;
                int ch = read_channel(lx);
                uint64_t sz = read_size_lit(lx);
                if (ch == 1) {
                    if (cap->has_out1) k_die(line, "duplicate @1/@out capability");
                    cap->has_out1 = 1; cap->max_out1 = sz;
                } else {
                    if (cap->has_out2) k_die(line, "duplicate @2/@err capability");
                    cap->has_out2 = 1; cap->max_out2 = sz;
                }
            }
        } else {
            char kw[64];
            if (!read_ident(lx, kw)) k_die(line, "expected capability item inside [cap: ...]");
            if (strcmp(kw, "arena") == 0) {
                if (cap->has_arena) k_die(line, "duplicate 'arena' capability");
                cap->has_arena = 1; cap->max_arena = read_size_lit(lx);
            } else if (strcmp(kw, "ekran") == 0) {
                uint64_t sz = read_size_lit(lx);
                if (cap->has_out1) k_die(line, "duplicate ekran/@1/@out capability");
                cap->has_out1 = 1; cap->max_out1 = sz;
            } else if (strcmp(kw, "ops") == 0) {
                if (cap->has_ops) k_die(line, "duplicate 'ops' capability");
                cap->has_ops = 1; cap->max_ops = read_count_lit(lx);
            } else if (strcmp(kw, "file") == 0) {
                if (!g_allow_file) k_die(line, "security: file read access is denied by default; pass --allow-file");
                if (cap->has_file) k_die(line, "only one sealed file capability supported in v20");
                if (!match_ch(lx, '(')) k_die(line, "expected '(' after file");
                size_t plen = 0;
                char *path = read_string(lx, &plen);
                if (!path || plen == 0 || plen >= sizeof(cap->file_path)) {
                    free(path); k_die(line, "invalid file path in [cap: file(...)]");
                }
                k_check_safe_path(line, path);
                memcpy(cap->file_path, path, plen + 1);
                free(path);
                cap->has_file = 1;
                if (match_ch(lx, ',')) {
                    char opt[64];
                    if (!read_ident(lx, opt) || strcmp(opt, "sha256") != 0 || !match_ch(lx, ':')) {
                        k_die(line, "expected sha256:\"<64-hex>\" in file capability");
                    }
                    size_t hlen = 0;
                    char *hex = read_string(lx, &hlen);
                    if (!hex || hlen != 64) { free(hex); k_die(line, "sha256 seal must be exactly 64 hex characters"); }
                    for (int i = 0; i < 64; i++) {
                        if (!isxdigit((unsigned char)hex[i])) { free(hex); k_die(line, "invalid hex character in sha256 seal"); }
                    }
                    memcpy(cap->file_sha256, hex, 65);
                    hex64_to_words(cap->file_sha256, cap->exp_hash_words);
                    free(hex);
                    cap->has_sha256 = 1;
                }
                if (!match_ch(lx, ')')) k_die(line, "expected ')' closing file capability");
                if (g_require_sha && !cap->has_sha256) {
                    k_die(line, "security: --require-sha requires sha256:\"<64-hex>\" seal on file('%s')", cap->file_path);
                }
                cap->file_bytes = read_entire_file(cap->file_path, &cap->file_size, line);
                jy_sha256_hex(cap->file_bytes, cap->file_size, cap->actual_sha256);
                if (cap->has_sha256 && !hex_equal_ci(cap->file_sha256, cap->actual_sha256)) {
                    k_die(line, "SHA-256 seal mismatch for '%s': expected %s, got %s",
                          cap->file_path, cap->file_sha256, cap->actual_sha256);
                }
            } else if (strcmp(kw, "out_file") == 0) {
                if (!g_allow_out_file) k_die(line, "security: file write access is denied by default; pass --allow-out-file");
                if (cap->has_out_file) k_die(line, "only one out_file capability supported");
                if (!match_ch(lx, '(')) k_die(line, "expected '(' after out_file");
                size_t plen = 0;
                char *path = read_string(lx, &plen);
                if (!path || plen == 0 || plen >= sizeof(cap->out_file_path)) {
                    free(path); k_die(line, "invalid path in [cap: out_file(...)]");
                }
                k_check_safe_path(line, path);
                memcpy(cap->out_file_path, path, plen + 1);
                free(path);
                if (!match_ch(lx, ')')) k_die(line, "expected ')' closing out_file capability");
                cap->has_out_file = 1;
            } else if (strcmp(kw, "sandbox") == 0) {
                cap->has_sandbox = 1;
            } else if (strcmp(kw, "region") == 0) {
                cap->has_region = 1;
            } else if (strcmp(kw, "gpu") == 0) {
                cap->has_gpu = 1;
            } else if (strcmp(kw, "cpu_sec") == 0) {
                uint64_t sec = 0;
                if (!read_u64(lx, &sec) || sec == 0 || sec > 3600) k_die(line, "cpu_sec must be in 1..3600");
                cap->has_cpu_sec = 1; cap->max_cpu_sec = sec;
            } else if (strcmp(kw, "pool_min") == 0) {
                uint64_t pm = 0;
                if (!read_u64(lx, &pm) || pm < 16 || pm > K_MAX_VEC) k_die(line, "pool_min must be in 16..%d", K_MAX_VEC);
                cap->pool_min = (int)pm;
            } else if (strcmp(kw, "cpu") == 0) {
                uint64_t nw = 0;
                if (!read_u64(lx, &nw) || nw == 0 || nw > 8) k_die(line, "cpu worker cap must be in 1..8");
                cap->has_cpu = 1; cap->max_cpu = (int)nw;
            } else if (strcmp(kw, "net") == 0) {
                if (!g_allow_net) k_die(line, "security: network access is denied by default; pass --allow-net");
                if (!match_ch(lx, '(')) k_die(line, "expected '(' after net");
                cap->has_net = 1;
                strcpy(cap->net_host, "127.0.0.1");
                cap->net_port = 8080;
                cap->net_max_reqs = 0;
                for (;;) {
                    skip_ws_nl(lx);
                    if (match_ch(lx, ')')) break;
                    char opt[64];
                    if (!read_ident(lx, opt) || !match_ch(lx, ':')) k_die(line, "expected opt:val in net(...)");
                    if (strcmp(opt, "listen") == 0) {
                        size_t hl = 0; char *hs = read_string(lx, &hl);
                        if (!hs) k_die(line, "expected \"host:port\" in net(listen:...)");
                        char *col = strrchr(hs, ':');
                        if (col) {
                            *col = '\0';
                            strncpy(cap->net_host, hs, sizeof(cap->net_host) - 1);
                            cap->net_port = atoi(col + 1);
                        } else {
                            cap->net_port = atoi(hs);
                        }
                        free(hs);
                        if (cap->net_port <= 0 || cap->net_port > 65535) k_die(line, "invalid net port");
                    } else if (strcmp(opt, "max_reqs") == 0) {
                        uint64_t mr = 0;
                        if (!read_u64(lx, &mr) || mr > 1000000) k_die(line, "invalid max_reqs");
                        cap->net_max_reqs = (int)mr;
                    } else k_die(line, "unknown net(...) option '%s'", opt);
                    if (match_ch(lx, ',')) continue;
                    if (match_ch(lx, ')')) break;
                    k_die(line, "expected ',' or ')' in net(...)");
                }
            } else if (strcmp(kw, "loop") == 0) {
                if (!match_ch(lx, '(')) k_die(line, "expected '(' after loop");
                cap->has_loop = 1; cap->loop_hz = 60; cap->loop_ticks = 60;
                uint64_t hz = 0;
                if (read_u64(lx, &hz)) {
                    cap->loop_hz = (int)hz;
                    char u[64]; read_ident(lx, u); /* optional hz */
                }
                if (match_ch(lx, ',')) {
                    char opt[64]; uint64_t tk = 0;
                    if (read_ident(lx, opt) && strcmp(opt, "ticks") == 0 && match_ch(lx, ':') && read_u64(lx, &tk)) {
                        cap->loop_ticks = (int)tk;
                    } else k_die(line, "expected ticks:N in loop(...)");
                }
                if (!match_ch(lx, ')')) k_die(line, "expected ')' closing loop(...)");
            } else {
                k_die(line, "capability '%s' is denied / unsupported in Jytron v1.0", kw);
            }
        }
        skip_ws_nl(lx);
        if (match_ch(lx, ',')) continue;
        if (match_ch(lx, ']')) break;
        k_die(lx->line, "expected ',' or ']' in [cap: ...] header");
    }
}

static void parse_match_expr_arms(Lexer *lx, Expr *m) {
    int seen[3] = {0, 0, 0};
    for (int i = 0; i < 3; i++) {
        int idx = parse_pole_idx(lx);
        if (seen[idx]) k_die(lx->line, "duplicate pole arm in 3-pole decision");
        seen[idx] = 1;
        if (!match_ch(lx, ':')) k_die(lx->line, "expected ':' after pole label");
        Expr *v = parse_expr(lx);
        if (idx == 0) m->m_neg = v;
        else if (idx == 1) m->m_zero = v;
        else m->m_pos = v;
        expect_nl_or_eof(lx);
    }
    if (!seen[0] || !seen[1] || !seen[2]) k_die(lx->line, "3-pole decision must cover '-', '0', and '+' exhaustively");
}

static void parse_stmt_into(Lexer *lx, Program *prog, Stmt **arr, int *n_arr, int *cap_arr);

static void parse_rule_def(Lexer *lx, Program *prog) {
    if (prog->n_rules >= K_MAX_RULES) k_die(lx->line, "too many rules");
    RuleDef *r = &prog->rules[prog->n_rules];
    memset(r, 0, sizeof(*r));
    r->line = lx->line;
    if (!read_ident(lx, r->name)) k_die(lx->line, "expected rule name after 'rule'");
    for (int i = 0; i < prog->n_rules; i++) {
        if (strcmp(prog->rules[i].name, r->name) == 0) k_die(r->line, "duplicate rule '%s'", r->name);
    }
    snprintf(r->label, sizeof(r->label), ".rule_%d", prog->n_rules);
    if (!match_ch(lx, '(')) k_die(lx->line, "expected '(' in rule '%s'", r->name);
    if (!match_ch(lx, ')')) {
        for (;;) {
            if (r->n_params >= K_MAX_PARAMS) k_die(lx->line, "too many params in rule '%s'", r->name);
            RuleParam *p = &r->params[r->n_params++];
            if (!read_ident(lx, p->name)) k_die(lx->line, "expected parameter name in rule '%s'", r->name);
            if (!match_ch(lx, ':')) k_die(lx->line, "expected ':' after parameter '%s'", p->name);
            size_t save_p = lx->pos;
            int save_l = lx->line;
            char ty[64];
            if (read_ident(lx, ty)) {
                if (strcmp(ty, "i64") == 0) p->has_range = 0;
                else if (strcmp(ty, "s4") == 0) { p->has_range = 1; p->lo = -7; p->hi = 7; }
                else if (strcmp(ty, "f64") == 0 || strcmp(ty, "f32") == 0) { p->has_range = 0; p->is_float = 1; }
                else if (strcmp(ty, "u8") == 0) { p->has_range = 1; p->lo = 0; p->hi = 255; }
                else if (strcmp(ty, "i32") == 0) { p->has_range = 1; p->lo = INT32_MIN; p->hi = INT32_MAX; }
                else k_die(lx->line, "unsupported param type '%s' (use i64, s4, u8, i32, f32, f64, or lo..hi)", ty);
            } else {
                lx->pos = save_p; lx->line = save_l;
                if (!read_signed_i64(lx, &p->lo) || !match_str(lx, "..") || !read_signed_i64(lx, &p->hi)) {
                    k_die(lx->line, "expected range 'lo..hi' or type for param '%s'", p->name);
                }
                if (p->lo > p->hi) k_die(lx->line, "invalid param range [%" PRId64 "..%" PRId64 "]", p->lo, p->hi);
                p->has_range = 1;
            }
            if (match_ch(lx, ',')) continue;
            if (match_ch(lx, ')')) break;
            k_die(lx->line, "expected ',' or ')' in rule '%s' params", r->name);
        }
    }
    if (!match_str(lx, "->")) k_die(lx->line, "expected '-> i64' return type on rule '%s'", r->name);
    char rty[64];
    if (!read_ident(lx, rty)) k_die(lx->line, "expected return type on rule '%s'", r->name);
    if (strcmp(rty, "f64") == 0 || strcmp(rty, "f32") == 0) r->is_float = 1;
    else if (strcmp(rty, "i64") != 0 && strcmp(rty, "s4") != 0 && strcmp(rty, "u8") != 0 && strcmp(rty, "i32") != 0 && strcmp(rty, "u64") != 0) {
        k_die(lx->line, "unsupported rule return type '%s'", rty);
    }
    r->from_module = g_in_use_module;
    r->granted_caps = g_mod_caps;
    expect_nl_or_eof(lx);

    int cap_loc = 0;
    for (;;) {
        int ind = peek_next_indent(lx);
        if (ind <= 0) break;
        skip_ws_nl(lx);
        /* Try local immutable binding 'name = expr' (not followed by '?' return expr) */
        size_t sp = lx->pos;
        int sl = lx->line;
        char id[64];
        if (read_ident(lx, id) && match_ch(lx, '=')) {
            Stmt *ls = push_stmt(&r->locals, &r->n_locals, &cap_loc);
            ls->kind = STMT_BIND_I64;
            ls->line = sl;
            strcpy(ls->name, id);
            Expr *rhs = parse_expr(lx);
            if (match_ch(lx, '?')) {
                expect_nl_or_eof(lx);
                Expr *m = new_expr(EXPR_MATCH, sl);
                m->lhs = rhs;
                parse_match_expr_arms(lx, m);
                ls->expr = m;
            } else {
                ls->expr = rhs;
                expect_nl_or_eof(lx);
            }
            continue;
        }
        lx->pos = sp; lx->line = sl;
        Expr *e = parse_expr(lx);
        if (match_ch(lx, '?')) {
            expect_nl_or_eof(lx);
            Expr *m = new_expr(EXPR_MATCH, sl);
            m->lhs = e;
            parse_match_expr_arms(lx, m);
            r->ret_expr = m;
        } else {
            r->ret_expr = e;
            expect_nl_or_eof(lx);
        }
        break;
    }
    if (!r->ret_expr) k_die(r->line, "rule '%s' must end with a return expression", r->name);
    prog->n_rules++;
}

static int parse_plot_tuple(Lexer *lx, Expr *args[5]) {
    size_t sp = lx->pos;
    int sl = lx->line;
    if (!match_ch(lx, '(')) return 0;
    for (int i = 0; i < 5; i++) {
        args[i] = parse_expr(lx);
        if (i < 4) {
            if (!match_ch(lx, ',')) {
                for (int k = 0; k <= i; k++) { free_expr(args[k]); args[k] = NULL; }
                lx->pos = sp; lx->line = sl;
                return 0;
            }
        }
    }
    if (!match_ch(lx, ')')) {
        for (int k = 0; k < 5; k++) { free_expr(args[k]); args[k] = NULL; }
        lx->pos = sp; lx->line = sl;
        return 0;
    }
    return 1;
}

static void collect_deps_expr(const Expr *e, char deps[4][64], int *n_deps) {
    if (!e || *n_deps >= 4) return;
    if (e->kind == EXPR_VAR) {
        for (int i = 0; i < *n_deps; i++) if (strcmp(deps[i], e->name) == 0) return;
        strcpy(deps[(*n_deps)++], e->name);
        return;
    }
    collect_deps_expr(e->lhs, deps, n_deps);
    collect_deps_expr(e->rhs, deps, n_deps);
    collect_deps_expr(e->m_neg, deps, n_deps);
    collect_deps_expr(e->m_zero, deps, n_deps);
    collect_deps_expr(e->m_pos, deps, n_deps);
    for (int i = 0; i < e->n_args; i++) collect_deps_expr(e->args[i], deps, n_deps);
}

static void parse_use_module(Lexer *lx, Program *prog) {
    int line = lx->line;
    size_t plen = 0;
    char *rel = read_string(lx, &plen);
    if (!rel || plen == 0 || plen >= 480) { free(rel); k_die(line, "invalid module path in use"); }
    if (strstr(rel, "..")) { free(rel); k_die(line, "module path traversal '..' denied in use"); }
    uint32_t granted = 0;
    if (match_ch(lx, '{')) {
        for (;;) {
            skip_ws_nl(lx);
            if (match_ch(lx, '}')) break;
            if (peek_ch(lx) == '@' || peek_is_ekran(lx)) {
                int ch = read_channel_any(lx, 0);
                if (ch == 1) granted |= KCAP_OUT1;
                else if (ch == 2) granted |= KCAP_OUT2;
            } else {
                char capw[64];
                if (!read_ident(lx, capw)) k_die(lx->line, "expected capability name inside use { ... }");
                if (strcmp(capw, "file") == 0) granted |= KCAP_FILE_R;
                else if (strcmp(capw, "out_file") == 0) granted |= KCAP_FILE_W;
                else if (strcmp(capw, "net") == 0) granted |= KCAP_NET;
                else if (strcmp(capw, "stdin") == 0) granted |= KCAP_STDIN;
                else if (strcmp(capw, "cpu") == 0) granted |= KCAP_CPU;
                else k_die(lx->line, "unknown module capability '%s'", capw);
            }
            if (match_ch(lx, ',')) continue;
            if (match_ch(lx, '}')) break;
            k_die(lx->line, "expected ',' or '}' in use capability list");
        }
    }
    char exp_sha[65] = {0};
    int has_sha = 0;
    skip_hws(lx);
    if (match_kw(lx, "sha256") && match_ch(lx, ':')) {
        size_t hl = 0; char *hs = read_string(lx, &hl);
        if (!hs || hl != 64) { free(hs); free(rel); k_die(line, "use sha256 seal must be 64 hex chars"); }
        memcpy(exp_sha, hs, 65); free(hs); has_sha = 1;
    }
    expect_nl_or_eof(lx);

    char full[1024];
    if (rel[0] == '/') snprintf(full, sizeof(full), "%s", rel);
    else snprintf(full, sizeof(full), "%s/%s", g_src_dir, rel);
    free(rel);
    /* Module names without an extension use canonical .jyt, with .ktp as
     * the backwards-compatible alias. Explicit extensions are never
     * rewritten (the old strstr-based check also corrupted names containing
     * '.ktp' anywhere in the path). */
    size_t full_len = strlen(full);
    int has_jyt = full_len >= 4 && strcmp(full + full_len - 4, ".jyt") == 0;
    int has_ktp = full_len >= 4 && strcmp(full + full_len - 4, ".ktp") == 0;
    if (!has_jyt && !has_ktp && full_len + 4 < sizeof(full)) {
        char base[1024];
        memcpy(base, full, full_len + 1);
        memcpy(full, base, full_len);
        memcpy(full + full_len, ".jyt", 5);
        struct stat module_st;
        if (stat(full, &module_st) != 0) {
            memcpy(full + full_len, ".ktp", 5);
        }
    }

    size_t mlen = 0;
    uint8_t *msrc = read_entire_file(full, &mlen, line);
    char act_sha[65];
    jy_sha256_hex(msrc, mlen, act_sha);
    if (has_sha && !hex_equal_ci(exp_sha, act_sha)) {
        free(msrc);
        k_die(line, "module SHA-256 mismatch for '%s': expected %s, got %s", full, exp_sha, act_sha);
    }
    if (prog->n_mods < K_MAX_USE_MODS) {
        UseMod *um = &prog->mods[prog->n_mods++];
        snprintf(um->path, sizeof(um->path), "%.511s", full);
        memcpy(um->sha256, act_sha, 65);
        um->granted_caps = granted;
    }
    /* Parse module in isolated zero-default-capability context! */
    int prev_in = g_in_use_module;
    uint32_t prev_caps = g_mod_caps;
    g_in_use_module = 1;
    g_mod_caps = granted;
    Lexer mlx = {(const char *)msrc, mlen, 0, 1};
    while (!at_eof(&mlx)) {
        parse_stmt_into(&mlx, prog, &prog->stmts, &prog->n_stmts, &prog->cap_stmts);
    }
    g_in_use_module = prev_in;
    g_mod_caps = prev_caps;
    free(msrc);
}

static int parse_pair_tuple(Lexer *lx, Expr *args[2]) {
    size_t sp = lx->pos; int sl = lx->line;
    if (!match_ch(lx, '(')) return 0;
    args[0] = parse_expr(lx);
    if (!match_ch(lx, ',')) { free_expr(args[0]); args[0] = NULL; lx->pos = sp; lx->line = sl; return 0; }
    args[1] = parse_expr(lx);
    if (!match_ch(lx, ')')) { free_expr(args[0]); free_expr(args[1]); args[0]=args[1]=NULL; lx->pos = sp; lx->line = sl; return 0; }
    return 1;
}

static int find_shape_idx(const Program *prog, const char *name) {
    for (int i = 0; i < prog->n_shapes; i++) {
        if (strcmp(prog->shapes[i].name, name) == 0) return i;
    }
    return -1;
}

static int find_shape_variant(const ShapeDef *sh, const char *vname) {
    for (int i = 0; i < sh->n_variants; i++) {
        if (strcmp(sh->variants[i].name, vname) == 0) return i;
    }
    return -1;
}

static void parse_shape_def(Lexer *lx, Program *prog) {
    int line = lx->line;
    if (prog->n_shapes >= K_MAX_SHAPES) k_die(line, "too many shape definitions (max %d)", K_MAX_SHAPES);
    ShapeDef *sh = &prog->shapes[prog->n_shapes];
    memset(sh, 0, sizeof(*sh));
    if (!read_ident(lx, sh->name)) k_die(line, "expected shape name after 'shape'");
    if (find_shape_idx(prog, sh->name) >= 0) k_die(line, "duplicate shape '%s'", sh->name);
    expect_nl_or_eof(lx);
    for (;;) {
        int ind = peek_next_indent(lx);
        if (ind <= 0) break;
        skip_ws_nl(lx);
        int vline = lx->line;
        if (sh->n_variants >= K_MAX_VARIANTS) k_die(vline, "too many variants in shape '%s' (max %d)", sh->name, K_MAX_VARIANTS);
        ShapeVariant *v = &sh->variants[sh->n_variants];
        memset(v, 0, sizeof(*v));
        if (!read_ident(lx, v->name)) k_die(vline, "expected variant name in shape '%s'", sh->name);
        for (int k = 0; k < sh->n_variants; k++) {
            if (strcmp(sh->variants[k].name, v->name) == 0) k_die(vline, "duplicate variant '%s' in shape '%s'", v->name, sh->name);
        }
        if (match_ch(lx, '(')) {
            while (!at_eof(lx) && peek_ch(lx) != ')' && peek_ch(lx) != '\n') lx->pos++;
            if (!match_ch(lx, ')')) k_die(vline, "expected ')' in variant '%s' of shape '%s'", v->name, sh->name);
            v->has_payload = 1;
        }
        sh->n_variants++;
        expect_nl_or_eof(lx);
    }
    if (sh->n_variants == 0) k_die(line, "shape '%s' must declare at least one variant", sh->name);
    prog->n_shapes++;
}

static void parse_stmt_into(Lexer *lx, Program *prog, Stmt **arr, int *n_arr, int *cap_arr) {
    skip_ws_nl(lx);
    int line = lx->line;
    int stmt_indent = current_line_indent(lx);

    /* Top-level use module import (ZERO default capabilities!) */
    if (stmt_indent == 0 && match_kw(lx, "use")) {
        parse_use_module(lx, prog);
        return;
    }

    /* Top-level rule definition */
    if (stmt_indent == 0 && match_kw(lx, "rule")) {
        parse_rule_def(lx, prog);
        return;
    }

    /* Top-level tagged-union shape definition */
    if (stmt_indent == 0 && match_kw(lx, "shape")) {
        parse_shape_def(lx, prog);
        return;
    }

    /* Scoped frame arena block: frame */
    if (match_kw(lx, "frame")) {
        expect_nl_or_eof(lx);
        Stmt *s = push_stmt(arr, n_arr, cap_arr);
        s->kind = STMT_FRAME; s->line = line;
        int bcap = 0;
        for (;;) {
            int ind = peek_next_indent(lx);
            if (ind <= stmt_indent) break;
            parse_stmt_into(lx, prog, &s->body, &s->n_body, &bcap);
        }
        if (s->n_body == 0) k_die(line, "frame block cannot be empty");
        return;
    }

    /* Guarded conditional block: when <expr> -> (runs body iff expr > 0) */
    if (match_kw(lx, "when")) {
        Stmt *s = push_stmt(arr, n_arr, cap_arr);
        s->kind = STMT_WHEN; s->line = line;
        s->expr = parse_expr(lx);
        if (!match_str(lx, "->")) k_die(line, "expected '->' after when condition");
        expect_nl_or_eof(lx);
        int bcap = 0;
        for (;;) {
            int ind = peek_next_indent(lx);
            if (ind <= stmt_indent) break;
            parse_stmt_into(lx, prog, &s->body, &s->n_body, &bcap);
        }
        if (s->n_body == 0) k_die(line, "when block cannot be empty");
        return;
    }

    /* Early loop exit: break */
    if (match_kw(lx, "break")) {
        Stmt *s = push_stmt(arr, n_arr, cap_arr);
        s->kind = STMT_BREAK; s->line = line;
        expect_nl_or_eof(lx);
        return;
    }

    /* Fixed-timestep game loop: tick dt -> */
    if (match_kw(lx, "tick")) {
        if (!prog->cap.has_loop) k_die(line, "tick requires [cap: loop(60hz, ticks:N)]");
        Stmt *s = push_stmt(arr, n_arr, cap_arr);
        s->kind = STMT_TICK; s->line = line;
        if (!read_ident(lx, s->loop_var)) k_die(line, "expected tick var after 'tick'");
        if (!match_str(lx, "->")) k_die(line, "expected '->' after tick var");
        s->loop_n = prog->cap.loop_ticks > 0 ? prog->cap.loop_ticks : 60;
        expect_nl_or_eof(lx);
        int bcap = 0;
        for (;;) {
            int ind = peek_next_indent(lx);
            if (ind <= stmt_indent) break;
            parse_stmt_into(lx, prog, &s->body, &s->n_body, &bcap);
        }
        if (s->n_body == 0) k_die(line, "tick body cannot be empty");
        return;
    }

    /* Zero-libc HTTP/1.1 TCP server: serve req -> @net */
    if (match_kw(lx, "serve")) {
        require_mod_cap(line, KCAP_NET, "net");
        if (!g_allow_net) k_die(line, "security: network access is denied by default; pass --allow-net");
        if (!prog->cap.has_net) k_die(line, "serve requires [cap: net(listen:\"host:port\")]");
        Stmt *s = push_stmt(arr, n_arr, cap_arr);
        s->kind = STMT_SERVE_NET; s->line = line;
        if (!read_ident(lx, s->name)) k_die(line, "expected request name after 'serve'");
        if (!match_str(lx, "->")) k_die(line, "expected '-> @net' in serve");
        skip_hws(lx);
        if (!match_ch(lx, '@') || !match_kw(lx, "net")) k_die(line, "expected '@net' in serve");
        expect_nl_or_eof(lx);
        prog->has_serve_net = 1;
        for (;;) {
            int ind = peek_next_indent(lx);
            if (ind <= stmt_indent) break;
            skip_ws_nl(lx);
            if (s->n_routes >= K_MAX_ROUTES) k_die(lx->line, "too many HTTP routes");
            NetRoute *rt = &s->routes[s->n_routes++];
            memset(rt, 0, sizeof(*rt));
            rt->status = 200; strcpy(rt->ctype, "text/plain"); strcpy(rt->method, "GET");
            if (match_kw(lx, "_")) { rt->is_default = 1; rt->status = 404; }
            else {
                if (match_kw(lx, "POST")) strcpy(rt->method, "POST");
                else if (match_kw(lx, "GET")) strcpy(rt->method, "GET");
                size_t pl = 0; char *pp = read_string(lx, &pl);
                if (!pp || pl >= sizeof(rt->path)) { free(pp); k_die(lx->line, "invalid HTTP route path"); }
                memcpy(rt->path, pp, pl + 1); free(pp);
            }
            if (!match_ch(lx, ':')) k_die(lx->line, "expected ':' after HTTP route");
            skip_hws(lx);
            if (match_kw(lx, "html_escape")) {
                if (!match_ch(lx, '(')) k_die(lx->line, "expected '(' after html_escape");
                rt->body = read_string(lx, &rt->body_len);
                rt->is_html_esc = 1;
                if (!match_ch(lx, ')')) k_die(lx->line, "expected ')' after html_escape");
            } else if (match_kw(lx, "json_escape")) {
                if (!match_ch(lx, '(')) k_die(lx->line, "expected '(' after json_escape");
                rt->body = read_string(lx, &rt->body_len);
                rt->is_json_esc = 1;
                if (!match_ch(lx, ')')) k_die(lx->line, "expected ')' after json_escape");
            } else if (match_ch(lx, '@') && match_kw(lx, "asset") && match_ch(lx, '(')) {
                size_t al = 0; char *ap = read_string(lx, &al);
                if (!ap || al == 0) { free(ap); k_die(lx->line, "invalid @asset(\"path\")"); }
                char full[1024];
                if (ap[0] == '/') snprintf(full, sizeof(full), "%s", ap);
                else snprintf(full, sizeof(full), "%s/%s", g_src_dir[0] ? g_src_dir : ".", ap);
                size_t asz = 0;
                uint8_t *ab = read_entire_file(full, &asz, lx->line);
                rt->body = (char *)ab; rt->body_len = asz;
                rt->is_asset = 1;
                strncpy(rt->asset_path, ap, sizeof(rt->asset_path) - 1);
                free(ap);
                if (!match_ch(lx, ')')) k_die(lx->line, "expected ')' closing @asset");
            } else {
                rt->body = read_string(lx, &rt->body_len);
            }
            if (match_str(lx, "->")) {
                skip_hws(lx);
                if (match_ch(lx, '@') && match_kw(lx, "conn") && match_ch(lx, '(')) {
                    uint64_t st = 200;
                    if (!read_u64(lx, &st)) k_die(lx->line, "expected HTTP status code");
                    rt->status = (int)st;
                    if (match_ch(lx, ',')) {
                        size_t cl = 0; char *cs = read_string(lx, &cl);
                        if (cs && cl < sizeof(rt->ctype)) memcpy(rt->ctype, cs, cl + 1);
                        free(cs);
                    }
                    if (!match_ch(lx, ')')) k_die(lx->line, "expected ')' closing @conn(...)");
                } else k_die(lx->line, "expected @conn(status, \"content-type\")");
            }
            expect_nl_or_eof(lx);
        }
        if (s->n_routes == 0) k_die(line, "serve block must declare at least one route");
        return;
    }

    /* Reactive cell: cell name = expr */
    if (match_kw(lx, "cell")) {
        Stmt *s = push_stmt(arr, n_arr, cap_arr);
        s->kind = STMT_BIND_CELL; s->line = line;
        if (!read_ident(lx, s->name)) k_die(line, "expected cell name");
        if (!match_ch(lx, '=')) k_die(line, "expected '=' in cell declaration");
        s->expr = parse_expr(lx);
        collect_deps_expr(s->expr, s->deps, &s->n_deps);
        expect_nl_or_eof(lx);
        return;
    }

    /* Leading string literal: "hello\n" -> @1 */
    if (peek_ch(lx) == '"') {
        Stmt *s = push_stmt(arr, n_arr, cap_arr);
        s->line = line; s->kind = STMT_OUT_STR;
        s->str = read_string(lx, &s->str_len);
        if (!match_str(lx, "->")) k_die(line, "expected '->' after string literal");
        s->chan = read_channel(lx);
        require_mod_cap(line, s->chan == 2 ? KCAP_OUT2 : KCAP_OUT1, s->chan == 2 ? "@2" : "@1");
        if (s->chan == 1) prog->uses_out1 = 1; else prog->uses_out2 = 1;
        expect_nl_or_eof(lx);
        return;
    }

    /* Bounded loop: 0..N | i -> */
    {
        size_t sp = lx->pos; int sl = lx->line;
        uint64_t lo = 0, hi = 0;
        if (read_u64(lx, &lo) && match_str(lx, "..") && read_u64(lx, &hi) && match_ch(lx, '|')) {
            if (lo != 0) k_die(sl, "bounded loops must start at 0 (0..N | i ->)");
            if (hi == 0 || hi > 1000000ULL) k_die(sl, "loop bound N must be in 1..1000000");
            Stmt *s = push_stmt(arr, n_arr, cap_arr);
            s->kind = STMT_LOOP;
            s->line = sl;
            s->loop_n = (int64_t)hi;
            if (!read_ident(lx, s->loop_var)) k_die(sl, "expected loop variable name after '|'");
            if (!match_str(lx, "->")) k_die(sl, "expected '->' closing loop header (0..N | i ->)");
            expect_nl_or_eof(lx);
            int bcap = 0;
            for (;;) {
                int ind = peek_next_indent(lx);
                if (ind <= stmt_indent) break;
                parse_stmt_into(lx, prog, &s->body, &s->n_body, &bcap);
            }
            if (s->n_body == 0) k_die(sl, "loop body cannot be empty");
            return;
        }
        lx->pos = sp; lx->line = sl;
    }

    /* Pixel 5-tuple plot: (x, y, r, g, b) -> img */
    {
        Expr *pargs[5] = {0};
        size_t sp = lx->pos; int sl = lx->line;
        if (parse_plot_tuple(lx, pargs)) {
            if (match_str(lx, "->")) {
                char cname[64];
                if (!read_ident(lx, cname)) k_die(sl, "expected canvas name after '->'");
                Stmt *s = push_stmt(arr, n_arr, cap_arr);
                s->kind = STMT_CANVAS_PLOT; s->line = sl;
                strcpy(s->name, cname);
                for (int k = 0; k < 5; k++) s->plot_args[k] = pargs[k];
                expect_nl_or_eof(lx);
                return;
            }
            for (int k = 0; k < 5; k++) free_expr(pargs[k]);
            lx->pos = sp; lx->line = sl;
        }
    }

    /* 2-tuple write for audio[N] or bytes[N]: (idx, val) -> buf */
    {
        Expr *pargs[2] = {0};
        size_t sp = lx->pos; int sl = lx->line;
        if (parse_pair_tuple(lx, pargs)) {
            if (match_str(lx, "->")) {
                char tname[64];
                if (read_ident(lx, tname)) {
                    Stmt *s = push_stmt(arr, n_arr, cap_arr);
                    s->kind = STMT_AUDIO_SET; /* resolved to AUDIO_SET or BYTES_SET during prescan */
                    s->line = sl; strcpy(s->name, tname);
                    s->plot_args[0] = pargs[0]; s->plot_args[1] = pargs[1];
                    expect_nl_or_eof(lx);
                    return;
                }
            }
            free_expr(pargs[0]); free_expr(pargs[1]);
            lx->pos = sp; lx->line = sl;
        }
    }

    /* Explicit mutable state: state name: i64|f64|f32 = expr */
    if (match_kw(lx, "state")) {
        Stmt *s = push_stmt(arr, n_arr, cap_arr);
        s->kind = STMT_STATE_I64; s->line = line;
        if (!read_ident(lx, s->name)) k_die(line, "expected name after 'state'");
        if (!match_ch(lx, ':')) k_die(line, "expected ': i64|f64' in state declaration");
        char ty[64];
        if (!read_ident(lx, ty)) k_die(line, "expected state type");
        if (strcmp(ty, "f64") == 0 || strcmp(ty, "f32") == 0) { s->kind = STMT_BIND_F64; }
        else if (strcmp(ty, "i64") != 0) k_die(line, "state type must be 'i64', 'f32', or 'f64'");
        if (!match_ch(lx, '=')) k_die(line, "expected '=' in state declaration");
        s->expr = parse_expr(lx);
        expect_nl_or_eof(lx);
        return;
    }

    /* Ident-led binding / stdin / canvas / audio / bytes / table / dump / match / expr -> target */
    size_t save_pos = lx->pos; int save_line = lx->line;
    char id[64];
    if (peek_ident(lx, id)) {
        if (strcmp(id, "print") == 0 || strcmp(id, "Print") == 0) {
            k_die(line, "print(...) is not Jytron (.jyt) syntax; use \"text\" -> ekran (or -> @1)");
        }
        if (strcmp(id, "if") == 0 || strcmp(id, "else") == 0) {
            k_die(line, "'%s' is not Jytron (.jyt) syntax; use 3-pole decision: x ?  + : ...  0 : ...  - : ...", id);
        }
        if (strcmp(id, "b_set32") == 0 || strcmp(id, "quant_g64") == 0 || strcmp(id, "lin_p8_g64") == 0) {
            read_ident(lx, id);
            if (!match_ch(lx, '(')) k_die(line, "expected '(' after %s", id);
            Stmt *s = push_stmt(arr, n_arr, cap_arr);
            s->line = line;
            if (strcmp(id, "b_set32") == 0) {
                s->kind = STMT_B_SET32;
                if (!read_ident(lx, s->name)) k_die(line, "b_set32 expects buffer name");
                if (!match_ch(lx, ',')) k_die(line, "expected ',' in b_set32");
                s->plot_args[0] = parse_expr(lx);
                if (!match_ch(lx, ',')) k_die(line, "expected ',' in b_set32");
                s->plot_args[1] = parse_expr(lx);
            } else if (strcmp(id, "quant_g64") == 0) {
                s->kind = STMT_QUANT_G64;
                for (int k = 0; k < 3; k++) {
                    if (k > 0 && !match_ch(lx, ',')) k_die(line, "expected ',' in quant_g64(x, xq, xsc, n, B)");
                    if (!read_ident(lx, s->arg_names[k])) k_die(line, "quant_g64 arg %d must be a bytes buffer", k + 1);
                }
                if (!match_ch(lx, ',')) k_die(line, "expected ',' before n in quant_g64");
                s->plot_args[0] = parse_expr(lx);
                if (!match_ch(lx, ',')) k_die(line, "expected ',' before B in quant_g64");
                s->plot_args[1] = parse_expr(lx);
            } else {
                s->kind = STMT_LIN_P8_G64;
                for (int k = 0; k < 5; k++) {
                    if (k > 0 && !match_ch(lx, ',')) k_die(line, "expected ',' in lin_p8_g64(w, ws, xq, xsc, y, R, K, B, mode)");
                    if (!read_ident(lx, s->arg_names[k])) k_die(line, "lin_p8_g64 arg %d must be a bytes buffer", k + 1);
                }
                for (int k = 0; k < 4; k++) {
                    if (!match_ch(lx, ',')) k_die(line, "expected ',' before arg %d in lin_p8_g64", 6 + k);
                    s->plot_args[k] = parse_expr(lx);
                }
            }
            if (!match_ch(lx, ')')) k_die(line, "expected ')' closing %s(...)", id);
            expect_nl_or_eof(lx);
            return;
        }
        read_ident(lx, id);

        /* img.line(x0, y0, x1, y1, r, g, b) / img.text(x, y, "str", r, g, b) /
         * buf.pread("path", off, len) / buf.http_get("host", port, "/path") */
        if (match_ch(lx, '.')) {
            char meth[64];
            if (!read_ident(lx, meth)) k_die(line, "expected method after '%s.'", id);
            if (!match_ch(lx, '(')) k_die(line, "expected '(' after '%s.%s'", id, meth);
            if (strcmp(meth, "line") == 0) {
                Stmt *s = push_stmt(arr, n_arr, cap_arr);
                s->kind = STMT_CANVAS_LINE; s->line = line; strcpy(s->name, id);
                for (int k = 0; k < 7; k++) {
                    s->plot_args[k] = parse_expr(lx);
                    if (k < 6 && !match_ch(lx, ',')) k_die(lx->line, "expected ',' in line(x0,y0,x1,y1,r,g,b)");
                }
                if (!match_ch(lx, ')')) k_die(lx->line, "expected ')' closing line(...)");
                expect_nl_or_eof(lx); return;
            }
            if (strcmp(meth, "text") == 0) {
                Stmt *s = push_stmt(arr, n_arr, cap_arr);
                s->kind = STMT_CANVAS_TEXT; s->line = line; strcpy(s->name, id);
                s->plot_args[0] = parse_expr(lx); if (!match_ch(lx, ',')) k_die(lx->line, "expected ',' in text(x,y,\"s\",r,g,b)");
                s->plot_args[1] = parse_expr(lx); if (!match_ch(lx, ',')) k_die(lx->line, "expected ',' in text(x,y,\"s\",r,g,b)");
                s->str = read_string(lx, &s->str_len);
                if (!match_ch(lx, ',')) k_die(lx->line, "expected ',' after text string");
                s->plot_args[2] = parse_expr(lx); if (!match_ch(lx, ',')) k_die(lx->line, "expected ',' in text color");
                s->plot_args[3] = parse_expr(lx); if (!match_ch(lx, ',')) k_die(lx->line, "expected ',' in text color");
                s->plot_args[4] = parse_expr(lx);
                if (!match_ch(lx, ')')) k_die(lx->line, "expected ')' closing text(...)");
                expect_nl_or_eof(lx); return;
            }
            if (strcmp(meth, "pread") == 0) {
                require_mod_cap(line, KCAP_FILE_R, "file");
                if (!g_allow_file) k_die(line, "security: file read access is denied by default; pass --allow-file");
                if (!prog->cap.has_file) k_die(line, "pread requires [cap: file(\"path\", sha256:\"...\")]");
                size_t pl = 0; char *pp = read_string(lx, &pl);
                if (!pp || pl >= sizeof(((Stmt*)0)->out_path)) { free(pp); k_die(lx->line, "invalid path in pread"); }
                k_check_safe_path(lx->line, pp);
                Stmt *s = push_stmt(arr, n_arr, cap_arr);
                s->kind = STMT_BYTES_PREAD; s->line = line; strcpy(s->name, id);
                memcpy(s->out_path, pp, pl + 1); free(pp);
                if (match_ch(lx, ',')) {
                    s->idx_expr = parse_expr(lx);
                    if (match_ch(lx, ',')) s->expr = parse_expr(lx);
                }
                if (!match_ch(lx, ')')) k_die(lx->line, "expected ')' closing pread(...)");
                expect_nl_or_eof(lx); return;
            }
            if (strcmp(meth, "http_get") == 0) {
                require_mod_cap(line, KCAP_NET, "net");
                if (!g_allow_net) k_die(line, "security: network access is denied by default; pass --allow-net");
                if (!prog->cap.has_net) k_die(line, "http_get requires [cap: net(...)]");
                size_t hl = 0; char *hs = read_string(lx, &hl);
                if (!hs || hl >= 128) { free(hs); k_die(lx->line, "invalid host in http_get"); }
                if (!match_ch(lx, ',')) { free(hs); k_die(lx->line, "expected ',' before port in http_get"); }
                uint64_t port = 0;
                if (!read_u64(lx, &port) || port == 0 || port > 65535) { free(hs); k_die(lx->line, "invalid port in http_get"); }
                if (!match_ch(lx, ',')) { free(hs); k_die(lx->line, "expected ',' before path in http_get"); }
                size_t pl = 0; char *pp = read_string(lx, &pl);
                if (!pp || pl >= 256) { free(hs); free(pp); k_die(lx->line, "invalid path in http_get"); }
                if (!match_ch(lx, ')')) { free(hs); free(pp); k_die(lx->line, "expected ')' closing http_get"); }
                Stmt *s = push_stmt(arr, n_arr, cap_arr);
                s->kind = STMT_HTTP_GET; s->line = line; strcpy(s->name, id);
                memcpy(s->http_host, hs, hl + 1); s->http_port = (int)port; memcpy(s->http_path, pp, pl + 1);
                free(hs); free(pp);
                expect_nl_or_eof(lx); return;
            }
            k_die(line, "unknown method '%s.%s' (supported: line, text, pread, http_get)", id, meth);
        }

        /* buf[0..len] -> @file("out.bin") */
        if (match_ch(lx, '[')) {
            uint64_t zero = 0;
            if (read_u64(lx, &zero) && zero == 0 && match_str(lx, "..")) {
                Expr *len_e = parse_expr(lx);
                if (match_ch(lx, ']') && match_str(lx, "->")) {
                    skip_hws(lx);
                    if (match_ch(lx, '@') && match_kw(lx, "file") && match_ch(lx, '(')) {
                        require_mod_cap(line, KCAP_FILE_W, "out_file");
                        if (!g_allow_out_file) k_die(line, "security: file write access is denied by default; pass --allow-out-file");
                        size_t plen = 0; char *path = read_string(lx, &plen);
                        if (!path || plen == 0 || plen >= 512) { free(path); k_die(line, "invalid path in @file"); }
                        if (!match_ch(lx, ')')) { free(path); k_die(line, "expected ')' after @file"); }
                        k_check_safe_path(line, path);
                        if (!prog->cap.has_out_file || strcmp(prog->cap.out_file_path, path) != 0) {
                            free(path); k_die(line, "file write denied: declare matching [cap: out_file(\"...\")] first");
                        }
                        Stmt *s = push_stmt(arr, n_arr, cap_arr);
                        s->kind = STMT_BYTES_DUMP; s->line = line;
                        strcpy(s->name, id); s->idx_expr = len_e; s->dump_to_file = 1; s->dump_fmt = 3;
                        memcpy(s->out_path, path, plen + 1); free(path);
                        expect_nl_or_eof(lx);
                        return;
                    }
                }
                free_expr(len_e);
            }
            lx->pos = save_pos; lx->line = save_line;
        }

        /* img/snd/buf -> @file("out.ppm|png|wav|bin")  or  var -> ekran / @1 / state */
        if (match_str(lx, "->")) {
            skip_hws(lx);
            if (peek_ch(lx) == '@' || peek_is_ekran(lx)) {
                size_t sp2 = lx->pos; int sl2 = lx->line;
                if (peek_ch(lx) == '@') {
                    lx->pos++;
                    char kw[64];
                    if (peek_ident(lx, kw) && strcmp(kw, "file") == 0) {
                        require_mod_cap(sl2, KCAP_FILE_W, "out_file");
                        if (!g_allow_out_file) k_die(sl2, "security: file write access is denied by default; pass --allow-out-file");
                        read_ident(lx, kw);
                        if (!match_ch(lx, '(')) k_die(sl2, "expected '(' after @file");
                        size_t plen = 0;
                        char *path = read_string(lx, &plen);
                        if (!path || plen == 0 || plen >= 512) { free(path); k_die(sl2, "invalid path in @file(...)"); }
                        if (!match_ch(lx, ')')) { free(path); k_die(sl2, "expected ')' after @file path"); }
                        k_check_safe_path(sl2, path);
                        if (!prog->cap.has_out_file || strcmp(prog->cap.out_file_path, path) != 0) {
                            free(path);
                            k_die(sl2, "file write denied: declare matching [cap: out_file(\"...\")] first");
                        }
                        Stmt *s = push_stmt(arr, n_arr, cap_arr);
                        s->kind = STMT_CANVAS_DUMP; s->line = line;
                        strcpy(s->name, id);
                        s->dump_to_file = 1;
                        if (ka_ends_with_ci(path, ".png")) { s->dump_fmt = 1; prog->has_png = 1; }
                        else if (ka_ends_with_ci(path, ".wav")) { s->kind = STMT_AUDIO_DUMP; s->dump_fmt = 2; prog->has_wav = 1; }
                        else s->dump_fmt = 0;
                        memcpy(s->out_path, path, plen + 1);
                        free(path);
                        expect_nl_or_eof(lx);
                        return;
                    }
                    lx->pos = sp2; lx->line = sl2;
                }
                int ch = read_channel(lx);
                require_mod_cap(line, ch == 2 ? KCAP_OUT2 : KCAP_OUT1, ch == 2 ? "@2" : "@1");
                if (ch == 1) prog->uses_out1 = 1; else prog->uses_out2 = 1;
                Stmt *s = push_stmt(arr, n_arr, cap_arr);
                s->kind = STMT_OUT_EXPR; s->line = line;
                s->chan = ch;
                Expr *ve = new_expr(EXPR_VAR, line);
                strcpy(ve->name, id);
                s->expr = ve;
                expect_nl_or_eof(lx);
                return;
            }
            /* Check table field update: var -> t.col[idx] */
            char dst[64];
            if (!read_ident(lx, dst)) k_die(line, "expected channel or state name after '->'");
            if (match_ch(lx, '.')) {
                char col[64];
                if (!read_ident(lx, col) || !match_ch(lx, '[')) k_die(line, "expected t.col[idx]");
                Expr *ie = parse_expr(lx);
                if (!match_ch(lx, ']')) k_die(line, "expected ']'");
                Stmt *s = push_stmt(arr, n_arr, cap_arr);
                s->kind = STMT_TABLE_SET; s->line = line;
                strcpy(s->name, dst); strcpy(s->col_name, col); s->idx_expr = ie;
                Expr *ve = new_expr(EXPR_VAR, line); strcpy(ve->name, id); s->expr = ve;
                expect_nl_or_eof(lx);
                return;
            }
            Stmt *s = push_stmt(arr, n_arr, cap_arr);
            s->kind = STMT_UPDATE_STATE; s->line = line;
            strcpy(s->name, dst);
            Expr *ve = new_expr(EXPR_VAR, line);
            strcpy(ve->name, id);
            s->expr = ve;
            expect_nl_or_eof(lx);
            return;
        }

        /* Typed binding: name: s4|i64|u8|i32|u64|f32|f64|str|s4[N]|canvas[W,H]|audio[N]|bytes[N]|table[N]{...} */
        if (match_ch(lx, ':')) {
            char ty[64];
            if (!read_ident(lx, ty)) k_die(line, "expected type name after ':'");
            if (strcmp(ty, "canvas") == 0) {
                if (!match_ch(lx, '[')) k_die(line, "expected '[' in canvas[W, H]");
                uint64_t cw = 0, ch = 0;
                if (!read_u64(lx, &cw) || !match_ch(lx, ',') || !read_u64(lx, &ch) || !match_ch(lx, ']')) {
                    k_die(line, "expected canvas[W, H] dimensions");
                }
                if (cw == 0 || ch == 0 || cw > K_MAX_CANVAS_DIM || ch > K_MAX_CANVAS_DIM) {
                    k_die(line, "canvas dimensions must be in 1..%d", K_MAX_CANVAS_DIM);
                }
                Stmt *s = push_stmt(arr, n_arr, cap_arr);
                s->kind = STMT_BIND_CANVAS; s->line = line;
                strcpy(s->name, id);
                s->canvas_w = (int)cw; s->canvas_h = (int)ch;
                expect_nl_or_eof(lx);
                return;
            }
            if (strcmp(ty, "audio") == 0) {
                if (!match_ch(lx, '[')) k_die(line, "expected '[' in audio[N]");
                uint64_t n = 0;
                if (!read_u64(lx, &n) || !match_ch(lx, ']') || n == 0 || n > K_MAX_AUDIO_LEN) {
                    k_die(line, "audio[N] length must be in 1..%d", K_MAX_AUDIO_LEN);
                }
                Stmt *s = push_stmt(arr, n_arr, cap_arr);
                s->kind = STMT_BIND_AUDIO; s->line = line;
                strcpy(s->name, id); s->vec_len = (int)n;
                expect_nl_or_eof(lx);
                return;
            }
            if (strcmp(ty, "bytes") == 0) {
                if (!match_ch(lx, '[')) k_die(line, "expected '[' in bytes[N]");
                uint64_t n = 0;
                if (!read_u64(lx, &n) || !match_ch(lx, ']') || n == 0 || n > K_MAX_BYTES_LEN) {
                    k_die(line, "bytes[N] length must be in 1..%d", K_MAX_BYTES_LEN);
                }
                Stmt *s = push_stmt(arr, n_arr, cap_arr);
                s->line = line; strcpy(s->name, id); s->vec_len = (int)n;
                if (match_str(lx, "<-")) {
                    require_mod_cap(line, KCAP_FILE_R, "file");
                    char src_kw[64];
                    if (!read_ident(lx, src_kw) || strcmp(src_kw, "file") != 0 || !match_ch(lx, '[')) {
                        k_die(line, "expected 'file[start..end]' after '<-'");
                    }
                    uint64_t foff = 0, fend = 0;
                    if (!read_u64(lx, &foff) || !match_str(lx, "..") || !read_u64(lx, &fend) || !match_ch(lx, ']')) {
                        k_die(line, "expected 'start..end]' in file[...]");
                    }
                    if (!prog->cap.has_file) k_die(line, "file access denied: declare [cap: file(...)]");
                    if (fend > (uint64_t)prog->cap.file_size || fend <= foff || fend - foff > n) {
                        k_die(line, "invalid file slice for bytes[%" PRIu64 "]", n);
                    }
                    s->kind = STMT_BYTES_LOAD_FILE; s->file_off = foff; s->file_end = fend;
                } else s->kind = STMT_BIND_BYTES;
                expect_nl_or_eof(lx);
                return;
            }
            if (strcmp(ty, "table") == 0) {
                if (!match_ch(lx, '[')) k_die(line, "expected '[' in table[N] { ... }");
                uint64_t nr = 0;
                if (!read_u64(lx, &nr) || !match_ch(lx, ']') || nr == 0 || nr > K_MAX_TABLE_ROWS) {
                    k_die(line, "table[N] row count must be in 1..%d", K_MAX_TABLE_ROWS);
                }
                if (!match_ch(lx, '{')) k_die(line, "expected '{' in table[N] { col: T, ... }");
                Stmt *s = push_stmt(arr, n_arr, cap_arr);
                s->kind = STMT_BIND_TABLE; s->line = line;
                strcpy(s->name, id); s->table_rows = (int)nr;
                for (;;) {
                    skip_ws_nl(lx);
                    if (match_ch(lx, '}')) break;
                    if (s->n_table_cols >= K_MAX_TABLE_COLS) k_die(line, "too many table columns");
                    TableCol *tc = &s->table_cols[s->n_table_cols++];
                    if (!read_ident(lx, tc->name) || !match_ch(lx, ':')) k_die(line, "expected col: type in table");
                    char ct[64];
                    if (!read_ident(lx, ct)) k_die(line, "expected column type");
                    tc->is_float = (strcmp(ct, "f64") == 0 || strcmp(ct, "f32") == 0);
                    if (match_ch(lx, ',')) continue;
                    if (match_ch(lx, '}')) break;
                    k_die(line, "expected ',' or '}' in table schema");
                }
                if (s->n_table_cols == 0) k_die(line, "table must declare at least one column");
                expect_nl_or_eof(lx);
                return;
            }
            if (strcmp(ty, "f64") == 0 || strcmp(ty, "f32") == 0) {
                if (!match_ch(lx, '=')) k_die(line, "expected '=' in %s binding", ty);
                Stmt *s = push_stmt(arr, n_arr, cap_arr);
                s->kind = STMT_BIND_F64; s->line = line; s->is_f32 = (strcmp(ty, "f32") == 0);
                strcpy(s->name, id); s->expr = parse_expr(lx);
                expect_nl_or_eof(lx);
                return;
            }
            if (strcmp(ty, "u8") == 0 || strcmp(ty, "i32") == 0 || strcmp(ty, "u64") == 0) {
                if (!match_ch(lx, '=')) k_die(line, "expected '=' in %s binding", ty);
                Stmt *s = push_stmt(arr, n_arr, cap_arr);
                s->kind = STMT_BIND_INT_TYPED; s->line = line;
                s->int_type_tag = (strcmp(ty, "u8") == 0) ? 1 : (strcmp(ty, "i32") == 0 ? 2 : 3);
                strcpy(s->name, id); s->expr = parse_expr(lx);
                expect_nl_or_eof(lx);
                return;
            }
            if (strcmp(ty, "str") == 0) {
                if (!match_ch(lx, '=')) k_die(line, "expected '=' in str binding");
                Stmt *s = push_stmt(arr, n_arr, cap_arr);
                s->kind = STMT_BIND_STR; s->line = line; strcpy(s->name, id);
                skip_hws(lx);
                if (match_kw(lx, "html_escape")) {
                    if (!match_ch(lx, '(')) k_die(line, "expected '(' after html_escape");
                    s->str = read_string(lx, &s->str_len); s->is_html_esc = 1;
                    if (!match_ch(lx, ')')) k_die(line, "expected ')' after html_escape");
                } else {
                    s->str = read_string(lx, &s->str_len);
                }
                expect_nl_or_eof(lx);
                return;
            }
            if (strcmp(ty, "i64") == 0) {
                if (match_str(lx, "<-")) {
                    require_mod_cap(line, KCAP_STDIN, "stdin");
                    read_channel_any(lx, 1);
                    prog->uses_stdin = 1;
                    Stmt *s = push_stmt(arr, n_arr, cap_arr);
                    s->kind = STMT_READ_STDIN; s->line = line;
                    strcpy(s->name, id); s->is_s4_target = 0;
                    expect_nl_or_eof(lx);
                    return;
                }
                if (!match_ch(lx, '=')) k_die(line, "expected '=' or '<-' in i64 binding");
                Stmt *s = push_stmt(arr, n_arr, cap_arr);
                s->kind = STMT_BIND_I64; s->line = line;
                strcpy(s->name, id);
                s->expr = parse_expr(lx);
                expect_nl_or_eof(lx);
                return;
            }
            int sh_idx = find_shape_idx(prog, ty);
            if (sh_idx >= 0) {
                if (!match_ch(lx, '=')) k_die(line, "expected '=' in shape '%s' binding", ty);
                char vname[64];
                if (!read_ident(lx, vname)) k_die(line, "expected variant name for shape '%s'", ty);
                const ShapeDef *sh = &prog->shapes[sh_idx];
                int vtag = find_shape_variant(sh, vname);
                if (vtag < 0) k_die(line, "unknown variant '%s' for shape '%s'", vname, ty);
                Stmt *s = push_stmt(arr, n_arr, cap_arr);
                s->kind = STMT_BIND_SHAPE; s->line = line;
                strcpy(s->name, id);
                strcpy(s->shape_name, ty);
                strcpy(s->variant_name, vname);
                s->shape_idx = sh_idx;
                s->variant_tag = vtag;
                if (match_ch(lx, '(')) {
                    if (!sh->variants[vtag].has_payload) k_die(line, "variant '%s.%s' takes no payload", ty, vname);
                    s->expr = parse_expr(lx);
                    if (!match_ch(lx, ')')) k_die(line, "expected ')' after payload for '%s.%s'", ty, vname);
                } else if (sh->variants[vtag].has_payload) {
                    k_die(line, "variant '%s.%s' requires a payload argument", ty, vname);
                }
                expect_nl_or_eof(lx);
                return;
            }
            if (strcmp(ty, "s4") == 0) {
                if (match_ch(lx, '[')) {
                    uint64_t n = 0;
                    if (!read_u64(lx, &n) || n == 0 || n > K_MAX_VEC) {
                        k_die(line, "s4[N] length must be in 1..%d", K_MAX_VEC);
                    }
                    if (!match_ch(lx, ']')) k_die(line, "expected ']' after vector length");
                    if (match_str(lx, "<-")) {
                        require_mod_cap(line, KCAP_FILE_R, "file");
                        char src_kw[64];
                        if (!read_ident(lx, src_kw) || strcmp(src_kw, "file") != 0 || !match_ch(lx, '[')) {
                            k_die(line, "expected 'file[start..end]' after '<-'");
                        }
                        uint64_t foff = 0, fend = 0;
                        if (!read_u64(lx, &foff) || !match_str(lx, "..") || !read_u64(lx, &fend) || !match_ch(lx, ']')) {
                            k_die(line, "expected 'start..end]' in file[...]");
                        }
                        if (!prog->cap.has_file) {
                            k_die(line, "file access denied: declare [cap: file(\"path\", sha256:\"...\")] first");
                        }
                        if (n % 2 != 0) k_die(line, "packed s4[%" PRIu64 "] <- file[...] requires even length", n);
                        if (fend <= foff || fend - foff != n / 2) {
                            k_die(line, "file slice [%" PRIu64 "..%" PRIu64 "] has %" PRIu64 " bytes, expected %" PRIu64,
                                  foff, fend, (fend >= foff ? fend - foff : 0), n / 2);
                        }
                        if (fend > (uint64_t)prog->cap.file_size) {
                            k_die(line, "file slice exceeds file size %zu", prog->cap.file_size);
                        }
                        Stmt *s = push_stmt(arr, n_arr, cap_arr);
                        s->kind = STMT_BIND_VEC_FILE; s->line = line;
                        strcpy(s->name, id); s->vec_len = (int)n;
                        s->file_off = foff; s->file_end = fend;
                        expect_nl_or_eof(lx);
                        return;
                    }
                    if (!match_ch(lx, '=') || !match_ch(lx, '[')) k_die(line, "expected '= [' or '<- file[..]' in s4[N]");
                    Stmt *s = push_stmt(arr, n_arr, cap_arr);
                    s->kind = STMT_BIND_VEC_LIT; s->line = line;
                    strcpy(s->name, id); s->vec_len = (int)n;
                    s->vec_data = (int8_t *)xcalloc((size_t)n, 1);
                    for (uint64_t i = 0; i < n; i++) {
                        int64_t sign = 1;
                        if (match_ch(lx, '+')) sign = 1;
                        else if (match_ch(lx, '-')) sign = -1;
                        uint64_t mag = 0;
                        if (!read_u64(lx, &mag)) k_die(lx->line, "expected integer in s4[%" PRIu64 "]", n);
                        if (mag > 7ULL) k_die(lx->line, "symmetric s4 value out of range [-7..+7] (-8 is forbidden)");
                        s->vec_data[i] = (int8_t)(sign * (int64_t)mag);
                        if (i + 1 < n && !match_ch(lx, ',')) k_die(lx->line, "expected ',' in s4 literal");
                    }
                    if (!match_ch(lx, ']')) k_die(lx->line, "expected ']' closing s4 literal");
                    expect_nl_or_eof(lx);
                    return;
                }
                if (match_str(lx, "<-")) {
                    require_mod_cap(line, KCAP_STDIN, "stdin");
                    read_channel_any(lx, 1);
                    prog->uses_stdin = 1;
                    Stmt *s = push_stmt(arr, n_arr, cap_arr);
                    s->kind = STMT_READ_STDIN; s->line = line;
                    strcpy(s->name, id); s->is_s4_target = 1;
                    expect_nl_or_eof(lx);
                    return;
                }
                if (!match_ch(lx, '=')) k_die(line, "expected '=' in s4 binding");
                Stmt *s = push_stmt(arr, n_arr, cap_arr);
                s->kind = STMT_BIND_S4; s->line = line;
                strcpy(s->name, id);
                s->expr = parse_expr(lx);
                expect_nl_or_eof(lx);
                return;
            }
            k_die(line, "unknown type '%s' (supported: s4, i64, u8, i32, u64, f32, f64, str, s4[N], canvas[W,H], audio[N], bytes[N], table[N]{...})", ty);
        }

        /* Untyped binding: name = expr  OR  name = cond ? ... */
        if (match_ch(lx, '=')) {
            Stmt *s = push_stmt(arr, n_arr, cap_arr);
            s->kind = STMT_BIND_I64; s->line = line;
            strcpy(s->name, id);
            Expr *rhs = parse_expr(lx);
            if (match_ch(lx, '?')) {
                expect_nl_or_eof(lx);
                Expr *m = new_expr(EXPR_MATCH, line);
                m->lhs = rhs;
                parse_match_expr_arms(lx, m);
                s->expr = m;
            } else {
                s->expr = rhs;
                expect_nl_or_eof(lx);
            }
            return;
        }

        lx->pos = save_pos; lx->line = save_line;
    }

    Expr *e = parse_expr(lx);
    if (match_ch(lx, '?')) {
        expect_nl_or_eof(lx);
        /* Peek whether this is a sub-band match (starts with signed int range like -7..-1 :) or 3-pole match */
        size_t sp_m = lx->pos; int sl_m = lx->line;
        skip_ws_nl(lx);
        int64_t tlo = 0, thi = 0;
        int is_subband = 0;
        if (read_signed_i64(lx, &tlo) && match_str(lx, "..") && read_signed_i64(lx, &thi)) is_subband = 1;
        lx->pos = sp_m; lx->line = sl_m;
        if (is_subband) {
            Stmt *s = push_stmt(arr, n_arr, cap_arr);
            s->kind = STMT_SUBBAND_MATCH; s->line = line; s->expr = e;
            int64_t cov_lo = INT64_MAX, cov_hi = INT64_MIN;
            for (;;) {
                int ind = peek_next_indent(lx);
                if (ind <= stmt_indent) break;
                skip_ws_nl(lx);
                if (s->n_subbands >= K_MAX_SUBBANDS) k_die(lx->line, "too many sub-band arms");
                SubbandArm *sb = &s->subbands[s->n_subbands++];
                memset(sb, 0, sizeof(*sb));
                if (!read_signed_i64(lx, &sb->lo)) k_die(lx->line, "expected number or lo..hi in sub-band match");
                if (match_str(lx, "..")) {
                    if (!read_signed_i64(lx, &sb->hi)) k_die(lx->line, "expected upper bound in sub-band");
                } else sb->hi = sb->lo;
                if (sb->lo > sb->hi) k_die(lx->line, "inverted sub-band [%" PRId64 "..%" PRId64 "]", sb->lo, sb->hi);
                /* Check overlap with previous arms */
                for (int prev = 0; prev < s->n_subbands - 1; prev++) {
                    SubbandArm *p = &s->subbands[prev];
                    if (sb->lo <= p->hi && sb->hi >= p->lo) {
                        k_die(lx->line, "overlapping sub-bands [%" PRId64 "..%" PRId64 "] and [%" PRId64 "..%" PRId64 "]",
                              p->lo, p->hi, sb->lo, sb->hi);
                    }
                }
                if (sb->lo < cov_lo) cov_lo = sb->lo;
                if (sb->hi > cov_hi) cov_hi = sb->hi;
                if (!match_ch(lx, ':')) k_die(lx->line, "expected ':' after sub-band");
                if (match_kw(lx, "_")) sb->is_skip = 1;
                else if (peek_ch(lx) == '"') {
                    sb->is_str = 1; sb->str = read_string(lx, &sb->str_len);
                    if (!match_str(lx, "->")) k_die(lx->line, "expected '-> @chan' in sub-band arm");
                    sb->chan = read_channel(lx);
                    require_mod_cap(lx->line, sb->chan == 2 ? KCAP_OUT2 : KCAP_OUT1, sb->chan == 2 ? "@2" : "@1");
                    if (sb->chan == 1) prog->uses_out1 = 1; else prog->uses_out2 = 1;
                } else {
                    sb->expr = parse_expr(lx);
                    if (!match_str(lx, "->")) k_die(lx->line, "expected '-> @chan' in sub-band arm");
                    sb->chan = read_channel(lx);
                    require_mod_cap(lx->line, sb->chan == 2 ? KCAP_OUT2 : KCAP_OUT1, sb->chan == 2 ? "@2" : "@1");
                    if (sb->chan == 1) prog->uses_out1 = 1; else prog->uses_out2 = 1;
                }
                expect_nl_or_eof(lx);
            }
            /* Verify exhaustive gap-free coverage across [-7..7] (or covered span!) */
            int64_t total_pts = 0;
            for (int a = 0; a < s->n_subbands; a++) total_pts += (s->subbands[a].hi - s->subbands[a].lo + 1);
            if (cov_lo != -7 || cov_hi != 7 || total_pts != 15) {
                k_die(line, "sub-band match must cover symmetric s4 [-7..7] exhaustively without gaps (got %" PRId64 "..%" PRId64 ", %" PRId64 " values)",
                      cov_lo, cov_hi, total_pts);
            }
            return;
        }
        /* Check if this is an exhaustive shape (tagged union) match: first arm begins with [A-Za-z_] */
        {
            size_t sp_sh = lx->pos; int sl_sh = lx->line;
            skip_ws_nl(lx);
            int ch0 = peek_ch(lx);
            int is_shape_match = ((ch0 >= 'A' && ch0 <= 'Z') || (ch0 >= 'a' && ch0 <= 'z') || ch0 == '_');
            lx->pos = sp_sh; lx->line = sl_sh;
            if (is_shape_match) {
                Stmt *s = push_stmt(arr, n_arr, cap_arr);
                s->kind = STMT_SHAPE_MATCH; s->line = line; s->expr = e;
                s->shape_idx = -1;
                for (;;) {
                    int ind = peek_next_indent(lx);
                    if (ind <= stmt_indent) break;
                    skip_ws_nl(lx);
                    if (s->n_shape_arms >= K_MAX_VARIANTS) k_die(lx->line, "too many shape match arms");
                    ShapeArm *sa = &s->shape_arms[s->n_shape_arms++];
                    memset(sa, 0, sizeof(*sa));
                    if (!read_ident(lx, sa->variant_name)) k_die(lx->line, "expected variant name in shape match");
                    if (match_ch(lx, '(')) {
                        if (!read_ident(lx, sa->bind_var)) k_die(lx->line, "expected binding name in '%s(...)'", sa->variant_name);
                        if (!match_ch(lx, ')')) k_die(lx->line, "expected ')' after '%s(%s'", sa->variant_name, sa->bind_var);
                    }
                    if (!match_ch(lx, ':')) k_die(lx->line, "expected ':' after variant '%s'", sa->variant_name);
                    if (match_kw(lx, "_")) {
                        sa->is_skip = 1;
                    } else if (peek_ch(lx) == '"') {
                        sa->is_str = 1;
                        sa->str = read_string(lx, &sa->str_len);
                        if (!match_str(lx, "->")) k_die(lx->line, "expected '-> @chan' in shape match arm");
                        sa->chan = read_channel(lx);
                        require_mod_cap(lx->line, sa->chan == 2 ? KCAP_OUT2 : KCAP_OUT1, sa->chan == 2 ? "@2" : "@1");
                        if (sa->chan == 1) prog->uses_out1 = 1; else prog->uses_out2 = 1;
                    } else {
                        sa->expr = parse_expr(lx);
                        if (!match_str(lx, "->")) k_die(lx->line, "expected '-> @chan' in shape match arm");
                        sa->chan = read_channel(lx);
                        require_mod_cap(lx->line, sa->chan == 2 ? KCAP_OUT2 : KCAP_OUT1, sa->chan == 2 ? "@2" : "@1");
                        if (sa->chan == 1) prog->uses_out1 = 1; else prog->uses_out2 = 1;
                    }
                    expect_nl_or_eof(lx);
                }
                return;
            }
        }
        Stmt *s = push_stmt(arr, n_arr, cap_arr);
        s->line = line; s->expr = e;
        int seen[3] = {0, 0, 0};
        int saw_str_arm = 0, saw_stmt_arm = 0;
        for (int i = 0; i < 3; i++) {
            int idx = parse_pole_idx(lx);
            if (seen[idx]) k_die(lx->line, "duplicate pole arm in 3-pole decision");
            seen[idx] = 1;
            if (!match_ch(lx, ':')) k_die(lx->line, "expected ':' after pole label");
            MatchArm *arm = &s->arms[idx];
            if (match_kw(lx, "_")) {
                arm->is_skip = 1;
            } else if (peek_ch(lx) == '"') {
                arm->is_str = 1;
                arm->str = read_string(lx, &arm->str_len);
                if (match_str(lx, "->")) {
                    arm->chan = read_channel(lx);
                    require_mod_cap(lx->line, arm->chan == 2 ? KCAP_OUT2 : KCAP_OUT1, arm->chan == 2 ? "@2" : "@1");
                    if (arm->chan == 1) prog->uses_out1 = 1; else prog->uses_out2 = 1;
                    saw_stmt_arm = 1;
                } else saw_str_arm = 1;
            } else if (peek_ch(lx) == '(') {
                Expr *pargs[5] = {0};
                if (parse_plot_tuple(lx, pargs)) {
                    if (!match_str(lx, "->")) k_die(lx->line, "expected '-> canvas' after pixel tuple");
                    if (!read_ident(lx, arm->target)) k_die(lx->line, "expected canvas name after '->'");
                    arm->is_plot = 1;
                    for (int k = 0; k < 5; k++) arm->plot_args[k] = pargs[k];
                    saw_stmt_arm = 1;
                } else {
                    arm->expr = parse_expr(lx);
                    if (!match_str(lx, "->")) k_die(lx->line, "expected '-> @chan' or '-> state' in pole arm");
                    if (peek_ch(lx) == '@' || peek_is_ekran(lx)) {
                        arm->chan = read_channel(lx);
                        require_mod_cap(lx->line, arm->chan == 2 ? KCAP_OUT2 : KCAP_OUT1, arm->chan == 2 ? "@2" : "@1");
                        if (arm->chan == 1) prog->uses_out1 = 1; else prog->uses_out2 = 1;
                    } else { arm->is_update = 1; if (!read_ident(lx, arm->target)) k_die(lx->line, "expected target after '->'"); }
                    saw_stmt_arm = 1;
                }
            } else {
                arm->expr = parse_expr(lx);
                if (!match_str(lx, "->")) k_die(lx->line, "expected '-> @chan' or '-> state' in pole arm");
                if (peek_ch(lx) == '@' || peek_is_ekran(lx)) {
                    arm->chan = read_channel(lx);
                    require_mod_cap(lx->line, arm->chan == 2 ? KCAP_OUT2 : KCAP_OUT1, arm->chan == 2 ? "@2" : "@1");
                    if (arm->chan == 1) prog->uses_out1 = 1; else prog->uses_out2 = 1;
                } else { arm->is_update = 1; if (!read_ident(lx, arm->target)) k_die(lx->line, "expected target after '->'"); }
                saw_stmt_arm = 1;
            }
            expect_nl_or_eof(lx);
        }
        if (!seen[0] || !seen[1] || !seen[2]) k_die(line, "3-pole decision must cover '-', '0', and '+' exhaustively");
        if (saw_str_arm && saw_stmt_arm) k_die(line, "cannot mix inline '->' arms with trailing '-> @chan'");
        if (saw_str_arm) {
            s->kind = STMT_MATCH_OUT_STR;
            if (!match_str(lx, "->")) k_die(lx->line, "expected trailing '-> @chan'");
            s->chan = read_channel(lx);
            require_mod_cap(lx->line, s->chan == 2 ? KCAP_OUT2 : KCAP_OUT1, s->chan == 2 ? "@2" : "@1");
            if (s->chan == 1) prog->uses_out1 = 1; else prog->uses_out2 = 1;
            expect_nl_or_eof(lx);
        } else {
            s->kind = STMT_MATCH_STMT;
        }
        return;
    }

    if (match_str(lx, "->")) {
        skip_hws(lx);
        if (peek_ch(lx) == '@' || peek_is_ekran(lx)) {
            Stmt *s = push_stmt(arr, n_arr, cap_arr);
            s->kind = STMT_OUT_EXPR; s->line = line; s->expr = e; s->chan = read_channel(lx);
            require_mod_cap(line, s->chan == 2 ? KCAP_OUT2 : KCAP_OUT1, s->chan == 2 ? "@2" : "@1");
            if (s->chan == 1) prog->uses_out1 = 1; else prog->uses_out2 = 1;
            expect_nl_or_eof(lx);
            return;
        }
        char dst[64];
        if (!read_ident(lx, dst)) k_die(line, "expected channel or state name after '->'");
        if (match_ch(lx, '.')) {
            char col[64];
            if (!read_ident(lx, col) || !match_ch(lx, '[')) k_die(line, "expected t.col[idx]");
            Expr *ie = parse_expr(lx);
            if (!match_ch(lx, ']')) k_die(line, "expected ']'");
            Stmt *s = push_stmt(arr, n_arr, cap_arr);
            s->kind = STMT_TABLE_SET; s->line = line;
            strcpy(s->name, dst); strcpy(s->col_name, col); s->idx_expr = ie; s->expr = e;
            expect_nl_or_eof(lx);
            return;
        }
        Stmt *s = push_stmt(arr, n_arr, cap_arr);
        s->kind = STMT_UPDATE_STATE; s->line = line; s->expr = e;
        strcpy(s->name, dst);
        expect_nl_or_eof(lx);
        return;
    }

    k_die(line, "expected '-> @chan', '-> state', '?', '=', or ':' in statement");
}

static void parse_program(const char *src, size_t len, Program *prog) {
    memset(prog, 0, sizeof(*prog));
    Lexer lx = {src, len, 0, 1};
    skip_ws_nl(&lx);
    if (lx.pos < lx.len && lx.src[lx.pos] == '[') {
        size_t sp = lx.pos; int sl = lx.line;
        lx.pos++;
        char kw[64];
        if (read_ident(&lx, kw) && strcmp(kw, "cap") == 0 && match_ch(&lx, ':')) {
            parse_cap_header(&lx, &prog->cap);
        } else {
            lx.pos = sp; lx.line = sl;
        }
    }
    while (!at_eof(&lx)) {
        parse_stmt_into(&lx, prog, &prog->stmts, &prog->n_stmts, &prog->cap_stmts);
    }
}

/* ---------------- Semantic helpers ---------------- */
static int find_rule_idx(const Program *prog, const char *name) {
    for (int i = 0; i < prog->n_rules; i++) {
        if (strcmp(prog->rules[i].name, name) == 0) return i;
    }
    return -1;
}

static int is_rule_name(const Program *prog, const char *name) { return find_rule_idx(prog, name) >= 0; }

static VarInfo *find_var(Program *prog, const char *name) {
    for (int i = prog->n_vars - 1; i >= 0; i--) {
        if (strcmp(prog->vars[i].name, name) == 0) return &prog->vars[i];
    }
    return NULL;
}

static VarInfo *add_var(Program *prog, const char *name, VarKind kind, int is_local, int line) {
    for (int i = prog->n_vars - 1; i >= 0; i--) {
        if (prog->vars[i].is_local == is_local && strcmp(prog->vars[i].name, name) == 0) {
            k_die(line, "variable '%s' is already defined (use 'state' for mutable bindings)", name);
        }
    }
    if (prog->n_vars >= K_MAX_VARS) k_die(line, "too many variables");
    VarInfo *v = &prog->vars[prog->n_vars++];
    memset(v, 0, sizeof(*v));
    strcpy(v->name, name);
    v->kind = kind;
    v->is_local = is_local;
    return v;
}

static int64_t checked_add(int64_t a, int64_t b, int line) {
    if ((b > 0 && a > INT64_MAX - b) || (b < 0 && a < INT64_MIN - b)) k_die(line, "i64 addition overflow");
    return a + b;
}
static int64_t checked_sub(int64_t a, int64_t b, int line) {
    if ((b > 0 && a < INT64_MIN + b) || (b < 0 && a > INT64_MAX + b)) k_die(line, "i64 subtraction overflow");
    return a - b;
}
static int64_t checked_mul(int64_t a, int64_t b, int line) {
    if (a > 0) {
        if ((b > 0 && a > INT64_MAX / b) || (b < 0 && b < INT64_MIN / a)) k_die(line, "i64 multiplication overflow");
    } else if (a < 0) {
        if ((b > 0 && a < INT64_MIN / b) || (b < 0 && b < INT64_MAX / a)) k_die(line, "i64 multiplication overflow");
    }
    return a * b;
}
static int64_t checked_div(int64_t a, int64_t b, int line) {
    if (b == 0) k_die(line, "division by zero");
    if (a == INT64_MIN && b == -1) k_die(line, "i64 division overflow");
    return a / b;
}

static int g_v19_hwcap_used;

static void check_expr(Program *prog, Expr *e, int no_fold, int active_rule_idx) {
    if (!e) return;
    switch (e->kind) {
        case EXPR_INT: e->is_const = 1; e->cval = e->ival; break;
        case EXPR_FLOAT: e->is_const = 1; e->cfval = e->fval; e->is_float = 1; break;
        case EXPR_STR_LIT: break;
        case EXPR_HTML_ESC:
        case EXPR_JSON_ESC:
            check_expr(prog, e->lhs, no_fold, active_rule_idx);
            break;
        case EXPR_STR_LEN:
            if (e->lhs && e->lhs->kind == EXPR_VAR) {
                VarInfo *sv = find_var(prog, e->lhs->name);
                if (sv && (sv->kind == VAR_STR || sv->kind == VAR_BYTES || sv->kind == VAR_VEC || sv->kind == VAR_AUDIO))
                    break;
            }
            check_expr(prog, e->lhs, no_fold, active_rule_idx);
            break;
        case EXPR_BUILTIN: {
            if (e->builtin == KBI_SDOT_I8) {
                if (e->args[0]->kind != EXPR_VAR || e->args[1]->kind != EXPR_VAR)
                    k_die(e->line, "sdot_i8(a, b, n) expects bytes buffer variables");
                VarInfo *va = find_var(prog, e->args[0]->name);
                VarInfo *vb = find_var(prog, e->args[1]->name);
                if (!va || va->kind != VAR_BYTES || !vb || vb->kind != VAR_BYTES)
                    k_die(e->line, "sdot_i8(a, b, n) requires bytes buffers");
                check_expr(prog, e->args[2], no_fold, active_rule_idx);
                if (!e->args[2]->is_const || e->args[2]->is_float)
                    k_die(e->line, "sdot_i8 length n must be a constant integer");
                int64_t n = e->args[2]->cval;
                if (n <= 0 || (n % 16) != 0 || n > va->bytes_len || n > vb->bytes_len)
                    k_die(e->line, "sdot_i8 length %" PRId64 " out of bounds or not multiple of 16", n);
                g_v19_hwcap_used = 1;
                e->is_float = 0;
                break;
            }
            if (e->builtin == KBI_B_GET32) {
                if (e->args[0]->kind != EXPR_VAR) k_die(e->line, "b_get32(buf, off) expects bytes buffer variable");
                VarInfo *bv = find_var(prog, e->args[0]->name);
                if (!bv || bv->kind != VAR_BYTES) k_die(e->line, "b_get32: '%s' is not a bytes buffer", e->args[0]->name);
                check_expr(prog, e->args[1], no_fold, active_rule_idx);
                if (bv->bytes_len < 4) k_die(e->line, "b_get32: buffer '%s' smaller than 4 bytes", bv->name);
                e->is_float = 0;
                break;
            }
            if (e->builtin == KBI_FIND_BYTE || e->builtin == KBI_JSON_INT) {
                Expr *b = e->args[0];
                if (b->kind == EXPR_VAR) {
                    VarInfo *bv = find_var(prog, b->name);
                    if (!bv || (bv->kind != VAR_BYTES && bv->kind != VAR_STR))
                        k_die(e->line, "%s() arg 1 ('%s') must be bytes or str",
                              e->builtin == KBI_FIND_BYTE ? "find_byte" : "json_int", b->name);
                } else if (b->kind != EXPR_STR_LIT) {
                    k_die(e->line, "%s() arg 1 must be a bytes/str variable or string literal",
                          e->builtin == KBI_FIND_BYTE ? "find_byte" : "json_int");
                }
                if (e->builtin == KBI_FIND_BYTE) {
                    check_expr(prog, e->args[1], no_fold, active_rule_idx);
                } else {
                    Expr *k = e->args[1];
                    if (k->kind == EXPR_VAR) {
                        VarInfo *kv = find_var(prog, k->name);
                        if (!kv || (kv->kind != VAR_STR && kv->kind != VAR_BYTES))
                            k_die(e->line, "json_int() key '%s' must be str or bytes", k->name);
                    } else if (k->kind != EXPR_STR_LIT) {
                        k_die(e->line, "json_int() key must be a string literal or str variable");
                    }
                }
                e->is_float = 0;
                break;
            }
            for (int i = 0; i < e->n_args; i++) check_expr(prog, e->args[i], no_fold, active_rule_idx);
            if (e->builtin == KBI_SQRT || e->builtin == KBI_SIN || e->builtin == KBI_COS) {
                e->is_float = 1;
                if (!no_fold && e->args[0]->is_const) {
                    double x = e->args[0]->is_float ? e->args[0]->cfval : (double)e->args[0]->cval;
                    e->cfval = (e->builtin == KBI_SQRT) ? km_sqrt(x) : (e->builtin == KBI_SIN ? km_sin(x) : km_cos(x));
                    e->is_const = 1;
                }
            } else if (e->builtin == KBI_ABS) {
                e->is_float = e->args[0]->is_float;
            } else if (e->builtin == KBI_MIN || e->builtin == KBI_MAX) {
                e->is_float = (e->args[0]->is_float || e->args[1]->is_float);
            } else if (e->builtin == KBI_CLAMP) {
                e->is_float = (e->args[0]->is_float || e->args[1]->is_float || e->args[2]->is_float);
            } else {
                e->is_float = 0;
            }
            break;
        }
        case EXPR_TABLE_GET: {
            VarInfo *tv = find_var(prog, e->name);
            if (!tv || tv->kind != VAR_TABLE) k_die(e->line, "'%s' is not a table", e->name);
            int ci = -1;
            for (int c = 0; c < tv->n_table_cols; c++) if (strcmp(tv->table_cols[c].name, e->name2) == 0) ci = c;
            if (ci < 0) k_die(e->line, "table '%s' has no column '%s'", e->name, e->name2);
            e->is_float = tv->table_cols[ci].is_float;
            check_expr(prog, e->lhs, no_fold, active_rule_idx);
            break;
        }
        case EXPR_BUF_GET: {
            VarInfo *bv = find_var(prog, e->name);
            if (!bv || bv->kind != VAR_BYTES) k_die(e->line, "'%s' is not a bytes buffer", e->name);
            check_expr(prog, e->lhs, no_fold, active_rule_idx);
            break;
        }
        case EXPR_CELL_GET: {
            VarInfo *cv = find_var(prog, e->name);
            if (!cv || cv->kind != VAR_CELL) k_die(e->line, "undefined cell '%s'", e->name);
            e->is_float = (cv->cell_expr && cv->cell_expr->is_float);
            break;
        }
        case EXPR_VAR: {
            VarInfo *v = find_var(prog, e->name);
            if (!v) k_die(e->line, "undefined variable '%s'", e->name);
            if (v->kind == VAR_VEC) k_die(e->line, "vector '%s' cannot be used as scalar; use (%s * other) -> sum", e->name, e->name);
            if (v->kind == VAR_CANVAS) k_die(e->line, "canvas '%s' cannot be used in scalar expression", e->name);
            if (v->kind == VAR_AUDIO) k_die(e->line, "audio '%s' cannot be used in scalar expression", e->name);
            if (v->kind == VAR_TABLE) k_die(e->line, "table '%s' cannot be used in scalar expression", e->name);
            if (v->kind == VAR_BYTES) k_die(e->line, "bytes '%s' cannot be used in scalar expression", e->name);
            if (v->kind == VAR_CELL) {
                e->kind = EXPR_CELL_GET;
                e->is_float = (v->cell_expr && v->cell_expr->is_float);
                break;
            }
            if (v->kind == VAR_F64) e->is_float = 1;
            if (v->is_const && !no_fold) {
                if (v->kind == VAR_F64) { e->is_const = 1; e->cfval = v->cfval; }
                else if (v->kind != VAR_STR) { e->is_const = 1; e->cval = v->cval; }
            }
            break;
        }
        case EXPR_NEG:
            check_expr(prog, e->lhs, no_fold, active_rule_idx);
            e->is_float = e->lhs->is_float;
            if (e->lhs->is_const && !no_fold) {
                if (e->is_float) { e->is_const = 1; e->cfval = -e->lhs->cfval; }
                else {
                    if (e->lhs->cval == INT64_MIN) k_die(e->line, "i64 negation overflow");
                    e->is_const = 1; e->cval = -e->lhs->cval;
                }
            }
            break;
        case EXPR_BIN:
            check_expr(prog, e->lhs, no_fold, active_rule_idx);
            check_expr(prog, e->rhs, no_fold, active_rule_idx);
            e->is_float = (e->lhs->is_float || e->rhs->is_float);
            if (!e->is_float && e->op == '/' && e->rhs->is_const && e->rhs->cval == 0) k_die(e->line, "division by zero");
            if (e->lhs->is_const && e->rhs->is_const && !no_fold) {
                if (e->is_float) {
                    double la = e->lhs->is_float ? e->lhs->cfval : (double)e->lhs->cval;
                    double rb = e->rhs->is_float ? e->rhs->cfval : (double)e->rhs->cval;
                    if (e->op == '/' && rb == 0.0) k_die(e->line, "division by zero");
                    e->cfval = (e->op=='+') ? la+rb : (e->op=='-') ? la-rb : (e->op=='*') ? la*rb : la/rb;
                    e->is_const = 1;
                } else {
                    if (e->op == '+') e->cval = checked_add(e->lhs->cval, e->rhs->cval, e->line);
                    else if (e->op == '-') e->cval = checked_sub(e->lhs->cval, e->rhs->cval, e->line);
                    else if (e->op == '*') e->cval = checked_mul(e->lhs->cval, e->rhs->cval, e->line);
                    else if (e->op == '/') e->cval = checked_div(e->lhs->cval, e->rhs->cval, e->line);
                    else if (e->op == '%') {
                        if (e->rhs->cval == 0) k_die(e->line, "modulo by zero");
                        e->cval = e->lhs->cval % e->rhs->cval;
                    }
                    e->is_const = 1;
                }
            }
            break;
        case EXPR_DOT: {
            VarInfo *va = find_var(prog, e->name);
            VarInfo *vb = find_var(prog, e->name2);
            if (!va) k_die(e->line, "undefined vector '%s'", e->name);
            if (!vb) k_die(e->line, "undefined vector '%s'", e->name2);
            if (va->kind != VAR_VEC || vb->kind != VAR_VEC) k_die(e->line, "dot product -> sum requires two s4[N] vectors");
            if (va->vec_len != vb->vec_len) {
                k_die(e->line, "vector length mismatch: '%s' is s4[%d], '%s' is s4[%d]",
                      e->name, va->vec_len, e->name2, vb->vec_len);
            }
            if (!no_fold && va->vec_is_const && vb->vec_is_const) {
                int64_t acc = 0;
                for (int i = 0; i < va->vec_len; i++) acc += (int64_t)va->vec_data[i] * (int64_t)vb->vec_data[i];
                e->is_const = 1; e->cval = acc;
            }
            break;
        }
        case EXPR_MATCH:
            check_expr(prog, e->lhs, no_fold, active_rule_idx);
            check_expr(prog, e->m_neg, no_fold, active_rule_idx);
            check_expr(prog, e->m_zero, no_fold, active_rule_idx);
            check_expr(prog, e->m_pos, no_fold, active_rule_idx);
            if (!no_fold && e->lhs->is_const) {
                Expr *ch = (e->lhs->cval < 0) ? e->m_neg : (e->lhs->cval == 0 ? e->m_zero : e->m_pos);
                if (ch->is_const) { e->is_const = 1; e->cval = ch->cval; }
            }
            break;
        case EXPR_CALL: {
            int ri = find_rule_idx(prog, e->name);
            if (ri < 0) k_die(e->line, "undefined rule '%s'", e->name);
            RuleDef *r = &prog->rules[ri];
            if (e->n_args != r->n_params) {
                k_die(e->line, "rule '%s' expects %d arg(s), got %d", r->name, r->n_params, e->n_args);
            }
            for (int i = 0; i < e->n_args; i++) {
                check_expr(prog, e->args[i], no_fold, active_rule_idx);
                if (active_rule_idx != ri && r->params[i].has_range && e->args[i]->is_const) {
                    int64_t v = e->args[i]->cval;
                    if (v < r->params[i].lo || v > r->params[i].hi) {
                        k_die(e->line, "arg %d (%" PRId64 ") out of range [%" PRId64 "..%" PRId64 "] for rule '%s'",
                              i + 1, v, r->params[i].lo, r->params[i].hi, r->name);
                    }
                }
            }
            if (active_rule_idx == ri) r->is_recursive = 1;
            e->is_const = 0; /* rule calls emit real ARM64 BL/RET */
            break;
        }
    }
}

/* ---------------- Codegen ---------------- */
typedef struct {
    JyAsm a;
    Program *prog;
    int no_fold;
    uint64_t arena_bytes;
    uint64_t max_out[3];
    uint64_t ops_cur;
    uint64_t sdot_insns;
    uint64_t csel_insns;
    uint64_t loops_count;
    uint64_t canvas_count;
    int rt_sha256_enabled;
    uint64_t print_scratch_off;
    uint64_t stdin_scratch_off;
    uint64_t file_buf_off;
    uint64_t file_buf_len;
    uint64_t file_path_ro_off;
    uint64_t sha_k_ro_off;
    uint64_t sha_exp_ro_off;
    uint64_t out_file_ro_off;
    int need_ro_base;
    int need_div0_lbl;
    int need_file_err_lbl;
    int need_s4_err_lbl;
    int need_sha_err_lbl;
    int need_range_err_lbl;
    int need_stdin_err_lbl;
    int need_oob_err_lbl;
    int need_v19_sdot_fn;
    int need_v19_quant_fn;
    int need_v19_lin_fn;
    uint64_t kv19_hwcap_off;
    int need_f64_print_fn;
    int need_png_fn;
    int need_pool_fns;
    int need_trig_fn;
    int need_clock_fn;
    int need_nproc_fn;
    int need_line_fn;
    int need_text_fn;
    int need_find_byte_fn;
    int need_json_int_fn;
    int pool_min;
    int use_mmap_arena;
    uint64_t pool_ptr_off;
    uint64_t max_arena_off;
    size_t minus_ro_off;
    uint64_t net_req_off, net_one_off, net_srv_off, net_cnt_off;
    int label_seq;
    int loop_depth;
    char loop_end_stack[32][48];
} Codegen;

static void cg_add_out(Codegen *cg, int chan, uint64_t n) {
    if (chan == 1 || chan == 2) cg->max_out[chan] += n;
}

static size_t fmt_i64_len(int64_t v, char buf[32]) {
    int n = snprintf(buf, 32, "%" PRId64 "\n", v);
    return (n > 0) ? (size_t)n : 0;
}

static uint64_t emit_mark(const Codegen *cg) { return (uint64_t)cg->a.len; }
static void ops_since(Codegen *cg, uint64_t mark) { cg->ops_cur += (uint64_t)cg->a.len - mark; }

static void emit_rotr32_masked(Codegen *cg, int dst, int src, int sh, int t1, int t2, int mask_r) {
    ja_e(&cg->a, ja_lsr_i(t1, src, sh));
    ja_e(&cg->a, ja_lsl_i(t2, src, 32 - sh));
    ja_e(&cg->a, ja_orr_r(dst, t1, t2));
    ja_e(&cg->a, ja_and_r(dst, dst, mask_r));
}

/* Pure-ALU ARM64 FIPS 180-4 SHA-256 runtime verifier (exits 7 on mismatch, 4 on I/O). */
static void emit_sha256_verify_fn(Codegen *cg) {
    /*
     * Stack frame (x29 base, 496 bytes, 16B aligned):
     *   [x29 + 0  .. 31]  state[8] (8 x u32)
     *   [x29 + 32 .. 95]  block[64]
     *   [x29 + 96 .. 351] w[64] (64 x u32)
     *   [x29 + 352] total_bytes (u64)
     *   [x29 + 360] datalen (u64)
     *   [x29 + 368] fd (i64)
     *   [x29 + 376 .. 439] saved x21..x28
     *   [x29 + 440] saved resume (x22)
     * Uses x19 = rodata base, x28 = 0xFFFFFFFFULL.
     */
    static const uint32_t IV[8] = {
        0x6a09e667U, 0xbb67ae85U, 0x3c6ef372U, 0xa54ff53aU,
        0x510e527fU, 0x9b05688cU, 0x1f83d9abU, 0x5be0cd19U
    };
    const uint64_t FSZ = 480ULL;
    ja_label(&cg->a, ".jytron_sha256_verify");
    ja_e(&cg->a, ja_stp_pre(29, 30, 31, -16));
    k_sub_sp_imm(&cg->a, FSZ);
    ja_e(&cg->a, ja_add_i(29, 31, 0));
    ja_e(&cg->a, ja_stp_x(21, 22, 29, 376));
    ja_e(&cg->a, ja_stp_x(23, 24, 29, 392));
    ja_e(&cg->a, ja_stp_x(25, 26, 29, 408));
    ja_e(&cg->a, ja_stp_x(27, 28, 29, 424));

    ja_load_u64(&cg->a, 28, 0xFFFFFFFFULL);

    /* Init state[0..7] */
    for (int i = 0; i < 8; i++) {
        ja_load_u64(&cg->a, 9, IV[i]);
        ja_e(&cg->a, ja_str_w_o(9, 29, (uint32_t)(i * 4)));
    }
    ja_e(&cg->a, ja_str_o(31, 29, 352)); /* total_bytes = 0 */
    ja_e(&cg->a, ja_str_o(31, 29, 360)); /* datalen = 0 */

    /* openat(-100, path_ptr, 0, 0) */
    ja_load_i64(&cg->a, 0, -100);
    ja_add_imm_any(&cg->a, 1, 19, cg->file_path_ro_off, 15);
    ja_load_u64(&cg->a, 2, 0);
    ja_load_u64(&cg->a, 3, 0);
    ja_load_u64(&cg->a, 8, 56); /* SYS_openat */
    ja_e(&cg->a, JA_SVC);
    ja_e(&cg->a, ja_cmp_i(0, 0));
    ja_bcond(&cg->a, JA_LT, ".err_file");
    ja_e(&cg->a, ja_str_o(0, 29, 368)); /* fd */

    /* Stream loop */
    ja_label(&cg->a, ".sha_rd_lp");
    ja_e(&cg->a, ja_ldr_o(9, 29, 360));      /* datalen */
    ja_load_u64(&cg->a, 10, 64);
    ja_e(&cg->a, ja_sub_r(2, 10, 9));        /* want = 64 - datalen */
    ja_e(&cg->a, ja_add_i(1, 29, 32));
    ja_e(&cg->a, ja_add_r(1, 1, 9));         /* block + datalen */
    ja_e(&cg->a, ja_ldr_o(0, 29, 368));      /* fd */
    ja_load_u64(&cg->a, 8, 63);              /* SYS_read */
    ja_e(&cg->a, JA_SVC);
    ja_e(&cg->a, ja_cmp_i(0, 0));
    ja_bcond(&cg->a, JA_LT, ".sha_io_fail");
    ja_cbz(&cg->a, 0, ".sha_rd_eof");
    ja_e(&cg->a, ja_ldr_o(9, 29, 352));
    ja_e(&cg->a, ja_add_r(9, 9, 0));
    ja_e(&cg->a, ja_str_o(9, 29, 352));      /* total_bytes += n */
    ja_e(&cg->a, ja_ldr_o(9, 29, 360));
    ja_e(&cg->a, ja_add_r(9, 9, 0));
    ja_e(&cg->a, ja_str_o(9, 29, 360));      /* datalen += n */
    ja_e(&cg->a, ja_cmp_i(9, 64));
    ja_bcond(&cg->a, JA_NE, ".sha_rd_lp");
    ja_bl(&cg->a, ".jytron_sha256_compress");
    ja_e(&cg->a, ja_str_o(31, 29, 360));     /* datalen = 0 */
    ja_b(&cg->a, ".sha_rd_lp");

    ja_label(&cg->a, ".sha_io_fail");
    ja_e(&cg->a, ja_ldr_o(0, 29, 368));
    ja_load_u64(&cg->a, 8, 57);
    ja_e(&cg->a, JA_SVC);
    ja_b(&cg->a, ".err_file");

    ja_label(&cg->a, ".sha_rd_eof");
    ja_e(&cg->a, ja_ldr_o(0, 29, 368));
    ja_load_u64(&cg->a, 8, 57); /* SYS_close */
    ja_e(&cg->a, JA_SVC);

    /* Padding: block[datalen++] = 0x80 */
    ja_e(&cg->a, ja_ldr_o(9, 29, 360));
    ja_e(&cg->a, ja_add_i(10, 29, 32));
    ja_load_u64(&cg->a, 11, 0x80);
    ja_e(&cg->a, ja_strb_r(11, 10, 9));
    ja_e(&cg->a, ja_add_i(9, 9, 1));
    ja_e(&cg->a, ja_cmp_i(9, 56));
    ja_bcond(&cg->a, JA_LE, ".sha_pad_final");

    /* datalen > 56: zero to 64, compress, reset datalen = 0 */
    ja_label(&cg->a, ".sha_pad_z1");
    ja_e(&cg->a, ja_cmp_i(9, 64));
    ja_bcond(&cg->a, JA_GE, ".sha_pad_c1");
    ja_e(&cg->a, ja_strb_r(31, 10, 9));
    ja_e(&cg->a, ja_add_i(9, 9, 1));
    ja_b(&cg->a, ".sha_pad_z1");
    ja_label(&cg->a, ".sha_pad_c1");
    ja_bl(&cg->a, ".jytron_sha256_compress");
    ja_load_u64(&cg->a, 9, 0);

    ja_label(&cg->a, ".sha_pad_final");
    ja_e(&cg->a, ja_add_i(10, 29, 32));
    ja_label(&cg->a, ".sha_pad_z2");
    ja_e(&cg->a, ja_cmp_i(9, 56));
    ja_bcond(&cg->a, JA_GE, ".sha_pad_len");
    ja_e(&cg->a, ja_strb_r(31, 10, 9));
    ja_e(&cg->a, ja_add_i(9, 9, 1));
    ja_b(&cg->a, ".sha_pad_z2");

    /* Write big-endian 64-bit bitlen into block[56..63] */
    ja_label(&cg->a, ".sha_pad_len");
    ja_e(&cg->a, ja_ldr_o(11, 29, 352));
    ja_e(&cg->a, ja_lsl_i(11, 11, 3)); /* bitlen = total_bytes * 8 */
    for (int j = 0; j < 8; j++) {
        if (j > 0) ja_e(&cg->a, ja_lsr_i(12, 11, j * 8));
        else ja_e(&cg->a, ja_mov(12, 11));
        ja_load_u64(&cg->a, 13, (uint64_t)(63 - j));
        ja_e(&cg->a, ja_strb_r(12, 10, 13));
    }
    ja_bl(&cg->a, ".jytron_sha256_compress");

    /* Compare state[0..7] against expected digest in rodata */
    ja_add_imm_any(&cg->a, 10, 19, cg->sha_exp_ro_off, 15);
    for (int i = 0; i < 8; i++) {
        ja_e(&cg->a, ja_ldr_w_o(11, 29, (uint32_t)(i * 4)));
        ja_e(&cg->a, ja_ldr_w_o(12, 10, (uint32_t)(i * 4)));
        ja_e(&cg->a, ja_cmp_r(11, 12));
        ja_bcond(&cg->a, JA_NE, ".err_sha");
    }

    ja_e(&cg->a, ja_ldp_x(21, 22, 29, 376));
    ja_e(&cg->a, ja_ldp_x(23, 24, 29, 392));
    ja_e(&cg->a, ja_ldp_x(25, 26, 29, 408));
    ja_e(&cg->a, ja_ldp_x(27, 28, 29, 424));
    k_add_sp_imm(&cg->a, FSZ);
    ja_e(&cg->a, ja_ldp_post(29, 30, 31, 16));
    ja_e(&cg->a, JA_RET);

    /* ---- Compress helper: operates on [x29+0] state, [x29+32] block, [x29+96] w ---- */
    ja_label(&cg->a, ".jytron_sha256_compress");
    ja_e(&cg->a, ja_stp_pre(30, 31, 31, -16));
    /* Load 16 big-endian words from block into w[0..15] */
    ja_e(&cg->a, ja_add_i(10, 29, 32));  /* block */
    ja_e(&cg->a, ja_add_i(11, 29, 96));  /* w */
    ja_load_u64(&cg->a, 9, 0);
    ja_label(&cg->a, ".sc_ld");
    ja_e(&cg->a, ja_lsl_i(12, 9, 2));    /* i*4 */
    ja_e(&cg->a, ja_ldrb_r(13, 10, 12)); ja_e(&cg->a, ja_lsl_i(13, 13, 24));
    ja_e(&cg->a, ja_add_i(14, 12, 1));   ja_e(&cg->a, ja_ldrb_r(15, 10, 14)); ja_e(&cg->a, ja_lsl_i(15, 15, 16));
    ja_e(&cg->a, ja_orr_r(13, 13, 15));
    ja_e(&cg->a, ja_add_i(14, 12, 2));   ja_e(&cg->a, ja_ldrb_r(15, 10, 14)); ja_e(&cg->a, ja_lsl_i(15, 15, 8));
    ja_e(&cg->a, ja_orr_r(13, 13, 15));
    ja_e(&cg->a, ja_add_i(14, 12, 3));   ja_e(&cg->a, ja_ldrb_r(15, 10, 14));
    ja_e(&cg->a, ja_orr_r(13, 13, 15));
    ja_e(&cg->a, ja_str_w_r(13, 11, 12));
    ja_e(&cg->a, ja_add_i(9, 9, 1));
    ja_e(&cg->a, ja_cmp_i(9, 16));
    ja_bcond(&cg->a, JA_LT, ".sc_ld");

    /* Expand w[16..63] */
    ja_label(&cg->a, ".sc_ex");
    ja_e(&cg->a, ja_lsl_i(12, 9, 2));          /* i*4 */
    /* s0 = rotr(w[i-15],7) ^ rotr(w[i-15],18) ^ (w[i-15]>>3) */
    ja_e(&cg->a, ja_sub_i(14, 12, 60));
    ja_e(&cg->a, ja_ldr_w_r(13, 11, 14));
    emit_rotr32_masked(cg, 15, 13, 7, 16, 17, 28);
    emit_rotr32_masked(cg, 14, 13, 18, 16, 17, 28);
    ja_e(&cg->a, ja_eor_r(15, 15, 14));
    ja_e(&cg->a, ja_lsr_i(14, 13, 3));
    ja_e(&cg->a, ja_eor_r(21, 15, 14)); /* x21 = s0 */
    /* s1 = rotr(w[i-2],17) ^ rotr(w[i-2],19) ^ (w[i-2]>>10) */
    ja_e(&cg->a, ja_sub_i(14, 12, 8));
    ja_e(&cg->a, ja_ldr_w_r(13, 11, 14));
    emit_rotr32_masked(cg, 15, 13, 17, 16, 17, 28);
    emit_rotr32_masked(cg, 14, 13, 19, 16, 17, 28);
    ja_e(&cg->a, ja_eor_r(15, 15, 14));
    ja_e(&cg->a, ja_lsr_i(14, 13, 10));
    ja_e(&cg->a, ja_eor_r(22, 15, 14)); /* x22 = s1 */
    /* w[i] = (w[i-16] + s0 + w[i-7] + s1) & 0xFFFFFFFF */
    ja_e(&cg->a, ja_sub_i(14, 12, 64)); ja_e(&cg->a, ja_ldr_w_r(13, 11, 14));
    ja_e(&cg->a, ja_add_r(13, 13, 21));
    ja_e(&cg->a, ja_sub_i(14, 12, 28)); ja_e(&cg->a, ja_ldr_w_r(15, 11, 14));
    ja_e(&cg->a, ja_add_r(13, 13, 15));
    ja_e(&cg->a, ja_add_r(13, 13, 22));
    ja_e(&cg->a, ja_and_r(13, 13, 28));
    ja_e(&cg->a, ja_str_w_r(13, 11, 12));
    ja_e(&cg->a, ja_add_i(9, 9, 1));
    ja_e(&cg->a, ja_cmp_i(9, 64));
    ja_bcond(&cg->a, JA_LT, ".sc_ex");

    /* Load a..h into x21..x27 and x0 (h=x0) */
    ja_e(&cg->a, ja_ldr_w_o(21, 29, 0));  /* a */
    ja_e(&cg->a, ja_ldr_w_o(22, 29, 4));  /* b */
    ja_e(&cg->a, ja_ldr_w_o(23, 29, 8));  /* c */
    ja_e(&cg->a, ja_ldr_w_o(24, 29, 12)); /* d */
    ja_e(&cg->a, ja_ldr_w_o(25, 29, 16)); /* e */
    ja_e(&cg->a, ja_ldr_w_o(26, 29, 20)); /* f */
    ja_e(&cg->a, ja_ldr_w_o(27, 29, 24)); /* g */
    ja_e(&cg->a, ja_ldr_w_o(0, 29, 28));  /* h */

    ja_add_imm_any(&cg->a, 10, 19, cg->sha_k_ro_off, 15); /* K table */
    ja_load_u64(&cg->a, 9, 0);
    ja_label(&cg->a, ".sc_rd");
    ja_e(&cg->a, ja_lsl_i(12, 9, 2));
    /* S1 = rotr(e,6)^rotr(e,11)^rotr(e,25) -> x13 */
    emit_rotr32_masked(cg, 13, 25, 6, 16, 17, 28);
    emit_rotr32_masked(cg, 14, 25, 11, 16, 17, 28);
    ja_e(&cg->a, ja_eor_r(13, 13, 14));
    emit_rotr32_masked(cg, 14, 25, 25, 16, 17, 28);
    ja_e(&cg->a, ja_eor_r(13, 13, 14));
    /* ch = (e & f) ^ (~e & g) -> x14 */
    ja_e(&cg->a, ja_and_r(14, 25, 26));
    ja_e(&cg->a, ja_bic_r(15, 27, 25)); /* g & ~e */
    ja_e(&cg->a, ja_eor_r(14, 14, 15));
    /* t1 = h + S1 + ch + K[i] + w[i] -> x13 */
    ja_e(&cg->a, ja_add_r(13, 13, 0));
    ja_e(&cg->a, ja_add_r(13, 13, 14));
    ja_e(&cg->a, ja_ldr_w_r(14, 10, 12)); ja_e(&cg->a, ja_add_r(13, 13, 14));
    ja_e(&cg->a, ja_ldr_w_r(14, 11, 12)); ja_e(&cg->a, ja_add_r(13, 13, 14));
    ja_e(&cg->a, ja_and_r(13, 13, 28));
    /* S0 = rotr(a,2)^rotr(a,13)^rotr(a,22) -> x14 */
    emit_rotr32_masked(cg, 14, 21, 2, 16, 17, 28);
    emit_rotr32_masked(cg, 15, 21, 13, 16, 17, 28);
    ja_e(&cg->a, ja_eor_r(14, 14, 15));
    emit_rotr32_masked(cg, 15, 21, 22, 16, 17, 28);
    ja_e(&cg->a, ja_eor_r(14, 14, 15));
    /* maj = (a&b) ^ (a&c) ^ (b&c) -> x15 */
    ja_e(&cg->a, ja_and_r(15, 21, 22));
    ja_e(&cg->a, ja_and_r(16, 21, 23));
    ja_e(&cg->a, ja_eor_r(15, 15, 16));
    ja_e(&cg->a, ja_and_r(16, 22, 23));
    ja_e(&cg->a, ja_eor_r(15, 15, 16));
    /* t2 = (S0 + maj) & 0xFFFFFFFF -> x14 */
    ja_e(&cg->a, ja_add_r(14, 14, 15));
    ja_e(&cg->a, ja_and_r(14, 14, 28));
    /* Rotate a..h */
    ja_e(&cg->a, ja_mov(0, 27));   /* h = g */
    ja_e(&cg->a, ja_mov(27, 26));  /* g = f */
    ja_e(&cg->a, ja_mov(26, 25));  /* f = e */
    ja_e(&cg->a, ja_add_r(25, 24, 13)); ja_e(&cg->a, ja_and_r(25, 25, 28)); /* e = d + t1 */
    ja_e(&cg->a, ja_mov(24, 23));  /* d = c */
    ja_e(&cg->a, ja_mov(23, 22));  /* c = b */
    ja_e(&cg->a, ja_mov(22, 21));  /* b = a */
    ja_e(&cg->a, ja_add_r(21, 13, 14)); ja_e(&cg->a, ja_and_r(21, 21, 28)); /* a = t1 + t2 */

    ja_e(&cg->a, ja_add_i(9, 9, 1));
    ja_e(&cg->a, ja_cmp_i(9, 64));
    ja_bcond(&cg->a, JA_LT, ".sc_rd");

    /* Accumulate back into state[0..7] */
    static const int ST_REGS[8] = {21, 22, 23, 24, 25, 26, 27, 0};
    for (int i = 0; i < 8; i++) {
        ja_e(&cg->a, ja_ldr_w_o(12, 29, (uint32_t)(i * 4)));
        ja_e(&cg->a, ja_add_r(12, 12, ST_REGS[i]));
        ja_e(&cg->a, ja_str_w_o(12, 29, (uint32_t)(i * 4)));
    }
    ja_e(&cg->a, ja_ldp_post(30, 31, 31, 16));
    ja_e(&cg->a, JA_RET);
}

static void emit_write_ro_str(Codegen *cg, int chan, const char *s, size_t len) {
    if (len == 0) return;
    cg->need_ro_base = 1;
    size_t ro_off = ja_ro_append(&cg->a, s, len, 1);
    uint64_t m = emit_mark(cg);
    ja_load_u64(&cg->a, 0, (uint64_t)chan);
    ja_add_imm_any(&cg->a, 1, 19, (uint64_t)ro_off, 12);
    ja_load_u64(&cg->a, 2, (uint64_t)len);
    ja_load_u64(&cg->a, 8, 64);
    ja_e(&cg->a, JA_SVC);
    ops_since(cg, m);
}

static void emit_print_x0(Codegen *cg, int chan) {
    char l_pos[32], l_loop[32], l_nm[32];
    int id = cg->label_seq++;
    snprintf(l_pos, sizeof(l_pos), ".pi_p_%d", id);
    snprintf(l_loop, sizeof(l_loop), ".pi_l_%d", id);
    snprintf(l_nm, sizeof(l_nm), ".pi_n_%d", id);

    uint64_t m0 = emit_mark(cg);
    ja_add_imm_any(&cg->a, 11, 20, cg->print_scratch_off + 31ULL, 15);
    ja_load_u64(&cg->a, 12, '\n');
    ja_e(&cg->a, ja_strb(12, 11));
    ja_e(&cg->a, ja_sub_i(11, 11, 1));
    ja_load_u64(&cg->a, 14, 0);
    ja_e(&cg->a, ja_mov(9, 0));
    ja_e(&cg->a, ja_cmp_i(0, 0));
    ja_bcond(&cg->a, JA_GE, l_pos);
    ja_load_u64(&cg->a, 14, 1);
    ja_e(&cg->a, ja_sub_r(9, 31, 0));
    ja_label(&cg->a, l_pos);
    ja_load_u64(&cg->a, 10, 10);
    ops_since(cg, m0);

    uint64_t ml = emit_mark(cg);
    ja_label(&cg->a, l_loop);
    ja_e(&cg->a, ja_udiv(12, 9, 10));
    ja_e(&cg->a, ja_msub(13, 12, 10, 9));
    ja_e(&cg->a, ja_add_i(13, 13, '0'));
    ja_e(&cg->a, ja_strb(13, 11));
    ja_e(&cg->a, ja_sub_i(11, 11, 1));
    ja_e(&cg->a, ja_mov(9, 12));
    ja_cbnz(&cg->a, 9, l_loop);
    cg->ops_cur += ((uint64_t)cg->a.len - ml) * 20ULL;

    uint64_t m1 = emit_mark(cg);
    ja_cbz(&cg->a, 14, l_nm);
    ja_load_u64(&cg->a, 13, '-');
    ja_e(&cg->a, ja_strb(13, 11));
    ja_e(&cg->a, ja_sub_i(11, 11, 1));
    ja_label(&cg->a, l_nm);
    ja_e(&cg->a, ja_add_i(1, 11, 1));
    ja_add_imm_any(&cg->a, 2, 20, cg->print_scratch_off + 32ULL, 15);
    ja_e(&cg->a, ja_sub_r(2, 2, 1));
    ja_load_u64(&cg->a, 0, (uint64_t)chan);
    ja_load_u64(&cg->a, 8, 64);
    ja_e(&cg->a, JA_SVC);
    ops_since(cg, m1);
}

/* Read signed i64 from stdin (@0/@in) into x0; exit(9) on empty/invalid/overflow. */
static void emit_read_stdin_i64(Codegen *cg) {
    int id = cg->label_seq++;
    char l_skip[32], l_sign[32], l_neg[32], l_dig[32], l_done[32];
    snprintf(l_skip, sizeof(l_skip), ".ri_sk_%d", id);
    snprintf(l_sign, sizeof(l_sign), ".ri_sg_%d", id);
    snprintf(l_neg, sizeof(l_neg), ".ri_ng_%d", id);
    snprintf(l_dig, sizeof(l_dig), ".ri_dg_%d", id);
    snprintf(l_done, sizeof(l_done), ".ri_dn_%d", id);
    cg->need_stdin_err_lbl = 1;

    uint64_t m0 = emit_mark(cg);
    ja_load_u64(&cg->a, 0, 0);
    ja_add_imm_any(&cg->a, 1, 20, cg->stdin_scratch_off, 15);
    ja_load_u64(&cg->a, 2, 32);
    ja_load_u64(&cg->a, 8, 63); /* SYS_read */
    ja_e(&cg->a, JA_SVC);
    ja_e(&cg->a, ja_cmp_i(0, 0));
    ja_bcond(&cg->a, JA_LE, ".err_stdin");

    ja_add_imm_any(&cg->a, 10, 20, cg->stdin_scratch_off, 15); /* ptr */
    ja_e(&cg->a, ja_add_r(11, 10, 0)); /* end */
    ja_load_u64(&cg->a, 12, 0); /* neg */
    ja_load_u64(&cg->a, 13, 0); /* acc (unsigned mag) */
    ja_load_u64(&cg->a, 14, 0); /* saw_digit */

    ja_label(&cg->a, l_skip);
    ja_e(&cg->a, ja_cmp_r(10, 11));
    ja_bcond(&cg->a, JA_GE, ".err_stdin");
    ja_e(&cg->a, ja_ldrb_r(9, 10, 31));
    ja_e(&cg->a, ja_cmp_i(9, ' '));  ja_bcond(&cg->a, JA_EQ, l_sign); /* reuse step below via jump */
    ja_e(&cg->a, ja_cmp_i(9, '\t')); ja_bcond(&cg->a, JA_EQ, l_sign);
    ja_e(&cg->a, ja_cmp_i(9, '\n')); ja_bcond(&cg->a, JA_EQ, l_sign);
    ja_e(&cg->a, ja_cmp_i(9, '\r')); ja_bcond(&cg->a, JA_EQ, l_sign);
    ja_b(&cg->a, l_neg);
    ja_label(&cg->a, l_sign);
    ja_e(&cg->a, ja_add_i(10, 10, 1));
    ja_b(&cg->a, l_skip);

    ja_label(&cg->a, l_neg);
    char l_plus[32], l_after_sign[32];
    snprintf(l_plus, sizeof(l_plus), ".ri_pl_%d", id);
    snprintf(l_after_sign, sizeof(l_after_sign), ".ri_as_%d", id);
    ja_e(&cg->a, ja_cmp_i(9, '-'));
    ja_bcond(&cg->a, JA_NE, l_plus);
    ja_load_u64(&cg->a, 12, 1);
    ja_e(&cg->a, ja_add_i(10, 10, 1));
    ja_b(&cg->a, l_after_sign);
    ja_label(&cg->a, l_plus);
    ja_e(&cg->a, ja_cmp_i(9, '+'));
    ja_bcond(&cg->a, JA_NE, l_after_sign);
    ja_e(&cg->a, ja_add_i(10, 10, 1));

    ja_label(&cg->a, l_after_sign);
    ja_label(&cg->a, l_dig);
    ja_e(&cg->a, ja_cmp_r(10, 11));
    ja_bcond(&cg->a, JA_GE, l_done);
    ja_e(&cg->a, ja_ldrb_r(9, 10, 31));
    ja_e(&cg->a, ja_sub_i(9, 9, '0'));
    ja_e(&cg->a, ja_cmp_i(9, 9));
    ja_bcond(&cg->a, JA_HI, l_done);
    /* Overflow guard: limit = 9223372036854775807 (or +1 if neg), check acc > (limit - d)/10 */
    ja_load_u64(&cg->a, 15, (uint64_t)INT64_MAX);
    ja_e(&cg->a, ja_add_r(15, 15, 12));
    ja_e(&cg->a, ja_sub_r(15, 15, 9));
    ja_load_u64(&cg->a, 16, 10);
    ja_e(&cg->a, ja_udiv(15, 15, 16));
    ja_e(&cg->a, ja_cmp_r(13, 15));
    ja_bcond(&cg->a, JA_HI, ".err_stdin");
    ja_e(&cg->a, ja_mul(13, 13, 16));
    ja_e(&cg->a, ja_add_r(13, 13, 9));
    ja_load_u64(&cg->a, 14, 1);
    ja_e(&cg->a, ja_add_i(10, 10, 1));
    ja_b(&cg->a, l_dig);

    ja_label(&cg->a, l_done);
    ja_cbz(&cg->a, 14, ".err_stdin");
    ja_e(&cg->a, ja_mov(0, 13));
    ja_cbz(&cg->a, 12, ".ri_ok_0");
    /* Wait: unique label! */
    char l_ok[32];
    snprintf(l_ok, sizeof(l_ok), ".ri_ok_%d", id);
    cg->a.fixups[cg->a.n_fixups - 1].target[0] = '\0';
    free(cg->a.fixups[cg->a.n_fixups - 1].target);
    cg->a.fixups[cg->a.n_fixups - 1].target = ja_strdup(l_ok);
    ja_e(&cg->a, ja_sub_r(0, 31, 0));
    ja_label(&cg->a, l_ok);
    ops_since(cg, m0);
    cg->ops_cur += 32ULL * 14ULL; /* bounded max 32 bytes */
}

static int expr_has_call(const Expr *e) {
    if (!e) return 0;
    if (e->kind == EXPR_CALL) return 1;
    if (expr_has_call(e->lhs) || expr_has_call(e->rhs)) return 1;
    if (expr_has_call(e->m_neg) || expr_has_call(e->m_zero) || expr_has_call(e->m_pos)) return 1;
    for (int i = 0; i < e->n_args; i++) if (expr_has_call(e->args[i])) return 1;
    return 0;
}

static int expr_is_float_cg(Codegen *cg, const Expr *e) {
    if (!e) return 0;
    if (e->is_float || e->kind == EXPR_FLOAT) return 1;
    if (e->kind == EXPR_VAR) {
        VarInfo *v = find_var(cg->prog, e->name);
        return (v && v->kind == VAR_F64);
    }
    if (e->kind == EXPR_CELL_GET) {
        VarInfo *v = find_var(cg->prog, e->name);
        return (v && expr_is_float_cg(cg, v->cell_expr));
    }
    if (e->kind == EXPR_NEG) return expr_is_float_cg(cg, e->lhs);
    if (e->kind == EXPR_BIN) return expr_is_float_cg(cg, e->lhs) || expr_is_float_cg(cg, e->rhs);
    if (e->kind == EXPR_BUILTIN) {
        if (e->builtin == KBI_SQRT || e->builtin == KBI_SIN || e->builtin == KBI_COS) return 1;
        if (e->builtin == KBI_CLOCK_NS || e->builtin == KBI_NPROC ||
            e->builtin == KBI_FIND_BYTE || e->builtin == KBI_JSON_INT ||
            e->builtin == KBI_SDOT_I8 || e->builtin == KBI_B_GET32) return 0;
        for (int i = 0; i < e->n_args; i++) if (expr_is_float_cg(cg, e->args[i])) return 1;
        return 0;
    }
    if (e->kind == EXPR_CALL) {
        int ri = find_rule_idx(cg->prog, e->name);
        return (ri >= 0 && cg->prog->rules[ri].is_float);
    }
    return 0;
}

static void emit_expr(Codegen *cg, Expr *e) {
    if (e->is_const && !cg->no_fold) {
        uint64_t m = emit_mark(cg);
        if (e->is_float) {
            uint64_t bits = 0; memcpy(&bits, &e->cfval, 8);
            ja_load_u64(&cg->a, 0, bits);
        } else ja_load_i64(&cg->a, 0, e->cval);
        ops_since(cg, m);
        return;
    }
    switch (e->kind) {
        case EXPR_INT: {
            uint64_t m = emit_mark(cg);
            ja_load_i64(&cg->a, 0, e->ival);
            ops_since(cg, m);
            break;
        }
        case EXPR_FLOAT: {
            uint64_t bits = 0; memcpy(&bits, &e->fval, 8);
            uint64_t m = emit_mark(cg);
            ja_load_u64(&cg->a, 0, bits);
            ops_since(cg, m);
            break;
        }
        case EXPR_STR_LIT:
        case EXPR_HTML_ESC: {
            ja_load_u64(&cg->a, 0, 0);
            break;
        }
        case EXPR_TABLE_GET: {
            VarInfo *tv = find_var(cg->prog, e->name);
            int ci = 0;
            for (int c = 0; c < tv->n_table_cols; c++) if (strcmp(tv->table_cols[c].name, e->name2) == 0) ci = c;
            emit_expr(cg, e->lhs);
            uint64_t m = emit_mark(cg);
            if (g_strict_bounds) {
                cg->need_oob_err_lbl = 1;
                ja_e(&cg->a, ja_cmp_i(0, 0)); ja_bcond(&cg->a, JA_LT, ".err_oob");
                ja_load_u64(&cg->a, 9, (uint64_t)tv->table_rows);
                ja_e(&cg->a, ja_cmp_r(0, 9)); ja_bcond(&cg->a, JA_GE, ".err_oob");
            } else {
                ja_load_u64(&cg->a, 9, 0);
                ja_e(&cg->a, ja_cmp_i(0, 0)); ja_e(&cg->a, k_csel(0, 9, 0, JA_LT));
                ja_load_u64(&cg->a, 9, (uint64_t)(tv->table_rows - 1));
                ja_e(&cg->a, ja_cmp_r(0, 9)); ja_e(&cg->a, k_csel(0, 9, 0, JA_GT));
            }
            ja_add_imm_any(&cg->a, 10, 20, tv->table_col_off[ci], 15);
            ja_e(&cg->a, ka64_ldr_x_lsl3(0, 10, 0));
            ops_since(cg, m);
            break;
        }
        case EXPR_BUF_GET: {
            VarInfo *bv = find_var(cg->prog, e->name);
            emit_expr(cg, e->lhs);
            uint64_t m = emit_mark(cg);
            if (g_strict_bounds) {
                cg->need_oob_err_lbl = 1;
                ja_e(&cg->a, ja_cmp_i(0, 0)); ja_bcond(&cg->a, JA_LT, ".err_oob");
                ja_load_u64(&cg->a, 9, (uint64_t)bv->bytes_len);
                ja_e(&cg->a, ja_cmp_r(0, 9)); ja_bcond(&cg->a, JA_GE, ".err_oob");
            } else {
                ja_load_u64(&cg->a, 9, 0);
                ja_e(&cg->a, ja_cmp_i(0, 0)); ja_e(&cg->a, k_csel(0, 9, 0, JA_LT));
                ja_load_u64(&cg->a, 9, (uint64_t)(bv->bytes_len - 1));
                ja_e(&cg->a, ja_cmp_r(0, 9)); ja_e(&cg->a, k_csel(0, 9, 0, JA_GT));
            }
            ja_add_imm_any(&cg->a, 10, 20, bv->slot_off, 15);
            ja_e(&cg->a, ja_ldrb_r(0, 10, 0));
            ops_since(cg, m);
            break;
        }
        case EXPR_CELL_GET: {
            VarInfo *cv = find_var(cg->prog, e->name);
            int id = cg->label_seq++;
            char lclean[32]; snprintf(lclean, sizeof(lclean), ".ac_ok_%d", id);
            ja_load_u64(&cg->a, 11, 0); /* dep version hash */
            for (int d = 0; d < cv->n_cell_deps; d++) {
                VarInfo *dv = find_var(cg->prog, cv->cell_deps[d]);
                if (dv && dv->kind != VAR_VEC && dv->kind != VAR_CANVAS) {
                    ja_add_imm_any(&cg->a, 9, 20, dv->slot_off, 15);
                    ja_e(&cg->a, ja_ldr_o(10, 9, 0));
                    ja_e(&cg->a, ja_eor_r(11, 11, 10));
                    ja_e(&cg->a, ja_lsl_i(12, 11, 1));
                    ja_e(&cg->a, ja_lsr_i(13, 11, 63));
                    ja_e(&cg->a, ja_orr_r(11, 12, 13));
                }
            }
            ja_add_imm_any(&cg->a, 9, 20, cv->cell_ver_off, 15);
            ja_e(&cg->a, ja_ldr_o(10, 9, 0));
            ja_e(&cg->a, ja_cmp_r(11, 10));
            ja_bcond(&cg->a, JA_EQ, lclean);
            /* Dirty -> recompute and cache */
            ja_e(&cg->a, ja_stp_pre(11, 31, 31, -16));
            emit_expr(cg, cv->cell_expr);
            ja_e(&cg->a, ja_ldp_post(11, 31, 31, 16));
            ja_add_imm_any(&cg->a, 9, 20, cv->cell_val_off, 15);
            ja_e(&cg->a, ja_str_o(0, 9, 0));
            ja_add_imm_any(&cg->a, 9, 20, cv->cell_ver_off, 15);
            ja_e(&cg->a, ja_str_o(11, 9, 0));
            ja_label(&cg->a, lclean);
            ja_add_imm_any(&cg->a, 9, 20, cv->cell_val_off, 15);
            ja_e(&cg->a, ja_ldr_o(0, 9, 0));
            break;
        }
        case EXPR_VAR: {
            VarInfo *v = find_var(cg->prog, e->name);
            uint64_t m = emit_mark(cg);
            if (v->is_const && !cg->no_fold) {
                if (v->kind == VAR_F64) { uint64_t b = 0; memcpy(&b, &v->cfval, 8); ja_load_u64(&cg->a, 0, b); }
                else ja_load_i64(&cg->a, 0, v->cval);
            } else {
                int base = v->is_local ? 29 : 20;
                ja_add_imm_any(&cg->a, 9, base, v->slot_off, 15);
                ja_e(&cg->a, ja_ldr_o(0, 9, 0));
            }
            ops_since(cg, m);
            break;
        }
        case EXPR_NEG: {
            emit_expr(cg, e->lhs);
            uint64_t m = emit_mark(cg);
            if (e->is_float || expr_is_float_cg(cg, e->lhs)) {
                ja_e(&cg->a, ka64_fmov_d_x(0, 0));
                ja_e(&cg->a, ka64_fneg_d(0, 0));
                ja_e(&cg->a, ka64_fmov_x_d(0, 0));
            } else ja_e(&cg->a, ja_sub_r(0, 31, 0));
            ops_since(cg, m);
            break;
        }
        case EXPR_BIN: {
            int lf = expr_is_float_cg(cg, e->lhs), rf = expr_is_float_cg(cg, e->rhs);
            int do_fp = (e->is_float || lf || rf);
            /* Strength reduction: * 2^k -> LSL (single cycle, zero stack spill!) */
            if (!do_fp && !cg->no_fold && e->op == '*' && e->rhs->kind == EXPR_INT) {
                int sh = kopt_pow2_shift(e->rhs->ival);
                if (sh >= 0) {
                    emit_expr(cg, e->lhs);
                    if (sh > 0) {
                        uint64_t ms = emit_mark(cg);
                        ja_e(&cg->a, ja_lsl_i(0, 0, sh));
                        ops_since(cg, ms);
                    }
                    break;
                }
            }
            /* Fast-path: RHS integer literal or var loads directly into x10 without stack STP/LDP! */
            int fast_rhs = 0;
            if (!do_fp && (e->op == '+' || e->op == '-' || e->op == '*')) {
                if (e->rhs->kind == EXPR_INT) fast_rhs = 1;
                else if (e->rhs->kind == EXPR_VAR) {
                    VarInfo *rv = find_var(cg->prog, e->rhs->name);
                    if (rv && !rv->is_const) fast_rhs = 2;
                }
            }
            if (fast_rhs) {
                emit_expr(cg, e->lhs);
                uint64_t m = emit_mark(cg);
                if (fast_rhs == 1) ja_load_i64(&cg->a, 10, e->rhs->ival);
                else {
                    VarInfo *rv = find_var(cg->prog, e->rhs->name);
                    int base = rv->is_local ? 29 : 20;
                    ja_add_imm_any(&cg->a, 9, base, rv->slot_off, 15);
                    ja_e(&cg->a, ja_ldr_o(10, 9, 0));
                }
                if (e->op == '+') ja_e(&cg->a, ja_add_r(0, 0, 10));
                else if (e->op == '-') ja_e(&cg->a, ja_sub_r(0, 0, 10));
                else ja_e(&cg->a, ja_mul(0, 0, 10));
                ops_since(cg, m);
                break;
            }
            emit_expr(cg, e->lhs);
            uint64_t mp = emit_mark(cg);
            ja_e(&cg->a, ja_stp_pre(0, 31, 31, -16));
            ops_since(cg, mp);
            emit_expr(cg, e->rhs);
            uint64_t m = emit_mark(cg);
            ja_e(&cg->a, ja_ldp_post(9, 31, 31, 16));
            if (do_fp) {
                if (lf) ja_e(&cg->a, ka64_fmov_d_x(0, 9)); else ja_e(&cg->a, ka64_scvtf_d_x(0, 9));
                if (rf) ja_e(&cg->a, ka64_fmov_d_x(1, 0)); else ja_e(&cg->a, ka64_scvtf_d_x(1, 0));
                if (e->op == '+') ja_e(&cg->a, ka64_fadd_d(0, 0, 1));
                else if (e->op == '-') ja_e(&cg->a, ka64_fsub_d(0, 0, 1));
                else if (e->op == '*') ja_e(&cg->a, ka64_fmul_d(0, 0, 1));
                else if (e->op == '/') {
                    if (g_strict_bounds) {
                        cg->need_div0_lbl = 1;
                        ja_e(&cg->a, 0x1E602008U | (1U << 5)); /* fcmp d1, #0.0 */
                        ja_bcond(&cg->a, JA_EQ, ".err_div0");
                    }
                    ja_e(&cg->a, ka64_fdiv_d(0, 0, 1));
                }
                ja_e(&cg->a, ka64_fmov_x_d(0, 0));
            } else {
                if (e->op == '+') ja_e(&cg->a, ja_add_r(0, 9, 0));
                else if (e->op == '-') ja_e(&cg->a, ja_sub_r(0, 9, 0));
                else if (e->op == '*') ja_e(&cg->a, ja_mul(0, 9, 0));
                else if (e->op == '/') {
                    cg->need_div0_lbl = 1;
                    ja_cbz(&cg->a, 0, ".err_div0");
                    ja_e(&cg->a, ja_sdiv(0, 9, 0));
                } else if (e->op == '%') {
                    cg->need_div0_lbl = 1;
                    ja_cbz(&cg->a, 0, ".err_div0");
                    ja_e(&cg->a, ja_sdiv(10, 9, 0));
                    ja_e(&cg->a, ja_msub(0, 10, 0, 9));
                }
            }
            ops_since(cg, m);
            break;
        }
        case EXPR_DOT: {
            VarInfo *va = find_var(cg->prog, e->name);
            VarInfo *vb = find_var(cg->prog, e->name2);
            int pmin = cg->pool_min > 0 ? cg->pool_min : K_DEFAULT_POOL_MIN;
            if (cg->prog->cap.has_cpu && cg->prog->cap.max_cpu > 1 && va->vec_len >= pmin) {
                /* Dispatch across persistent clone/futex worker pool! */
                if (va->vec_is_const) { cg->need_ro_base = 1; ja_add_imm_any(&cg->a, 1, 19, (uint64_t)va->vec_ro_off, 15); }
                else ja_add_imm_any(&cg->a, 1, 20, va->slot_off, 15);
                if (vb->vec_is_const) { cg->need_ro_base = 1; ja_add_imm_any(&cg->a, 2, 19, (uint64_t)vb->vec_ro_off, 15); }
                else ja_add_imm_any(&cg->a, 2, 20, vb->slot_off, 15);
                ja_add_imm_any(&cg->a, 9, 20, cg->pool_ptr_off, 15);
                ja_e(&cg->a, ja_ldr_o(0, 9, 0));
                ja_load_u64(&cg->a, 3, (uint64_t)va->vec_len);
                ja_bl(&cg->a, ".k_pool_dot");
                cg->sdot_insns++;
                cg->ops_cur += (uint64_t)va->vec_len * 2ULL;
                break;
            }
            int chunks = va->pad_len / 16;
            char l_lp[32], l_lp16[32], l_v8[32], l_red[32], l_hw[32];
            snprintf(l_lp, sizeof(l_lp), ".dot_%d", cg->label_seq++);
            snprintf(l_lp16, sizeof(l_lp16), ".dot16_%d", cg->label_seq++);
            snprintf(l_v8, sizeof(l_v8), ".dotv8_%d", cg->label_seq++);
            snprintf(l_red, sizeof(l_red), ".dotr_%d", cg->label_seq++);
            snprintf(l_hw, sizeof(l_hw), ".dhw_%d", cg->label_seq++);
            /* Runtime AT_HWCAP_ASIMDDP dispatch: ARMv8.2+ SDOT.4s vs ARMv8.0 SMULL/SADDLP.4s */
            ka64_emit_probe_hwcap_sdot(&cg->a, 16, l_hw);
            uint64_t m0 = emit_mark(cg);
            if (va->vec_is_const) { cg->need_ro_base = 1; ja_add_imm_any(&cg->a, 9, 19, (uint64_t)va->vec_ro_off, 15); }
            else ja_add_imm_any(&cg->a, 9, 20, va->slot_off, 15);
            if (vb->vec_is_const) { cg->need_ro_base = 1; ja_add_imm_any(&cg->a, 10, 19, (uint64_t)vb->vec_ro_off, 15); }
            else ja_add_imm_any(&cg->a, 10, 20, vb->slot_off, 15);
            ja_load_u64(&cg->a, 11, (uint64_t)chunks);
            ja_e(&cg->a, ja_dup_4s_w(0, 31));
            ja_e(&cg->a, ja_dup_4s_w(1, 31));
            ja_e(&cg->a, ja_dup_4s_w(2, 31));
            ja_e(&cg->a, ja_dup_4s_w(3, 31));
            ja_cbz(&cg->a, 16, l_v8);
            ops_since(cg, m0);

            int q4 = chunks / 4;
            int rem = chunks % 4;
            if (q4 > 0) {
                ja_load_u64(&cg->a, 11, (uint64_t)q4);
                uint64_t ml = emit_mark(cg);
                ja_label(&cg->a, l_lp);
                ja_e(&cg->a, ja_ldr_q(4, 9, 0));   ja_e(&cg->a, ja_ldr_q(5, 10, 0));
                ja_e(&cg->a, ja_ldr_q(6, 9, 16));  ja_e(&cg->a, ja_ldr_q(7, 10, 16));
                ja_e(&cg->a, ja_sdot_4s(0, 4, 5));
                ja_e(&cg->a, ja_sdot_4s(1, 6, 7));
                ja_e(&cg->a, ja_ldr_q(4, 9, 32));  ja_e(&cg->a, ja_ldr_q(5, 10, 32));
                ja_e(&cg->a, ja_ldr_q(6, 9, 48));  ja_e(&cg->a, ja_ldr_q(7, 10, 48));
                ja_e(&cg->a, ja_sdot_4s(2, 4, 5));
                ja_e(&cg->a, ja_sdot_4s(3, 6, 7));
                cg->sdot_insns += 4;
                ja_e(&cg->a, ja_add_i(9, 9, 64));
                ja_e(&cg->a, ja_add_i(10, 10, 64));
                ja_e(&cg->a, ja_sub_i(11, 11, 1));
                ja_cbnz(&cg->a, 11, l_lp);
                cg->ops_cur += ((uint64_t)cg->a.len - ml) * (uint64_t)q4;
            }
            if (rem > 0) {
                ja_load_u64(&cg->a, 11, (uint64_t)rem);
                uint64_t ml = emit_mark(cg);
                ja_label(&cg->a, l_lp16);
                ja_e(&cg->a, ja_ldr_q(4, 9, 0));
                ja_e(&cg->a, ja_ldr_q(5, 10, 0));
                ja_e(&cg->a, ja_sdot_4s(0, 4, 5));
                cg->sdot_insns++;
                ja_e(&cg->a, ja_add_i(9, 9, 16));
                ja_e(&cg->a, ja_add_i(10, 10, 16));
                ja_e(&cg->a, ja_sub_i(11, 11, 1));
                ja_cbnz(&cg->a, 11, l_lp16);
                cg->ops_cur += ((uint64_t)cg->a.len - ml) * (uint64_t)rem;
            }
            ja_b(&cg->a, l_red);
            /* ARMv8.0 NEON fallback: overflow-safe int8*int8 -> int16 -> int32 (zero SIGILL) */
            ja_label(&cg->a, l_v8);
            ja_e(&cg->a, ja_ldr_q(4, 9, 0));
            ja_e(&cg->a, ja_ldr_q(5, 10, 0));
            ja_e(&cg->a, ja_smull_8h(6, 4, 5));
            ja_e(&cg->a, ja_smull2_8h(7, 4, 5));
            ja_e(&cg->a, ja_saddlp_4s(6, 6));
            ja_e(&cg->a, ja_saddlp_4s(7, 7));
            ja_e(&cg->a, ka64_add_v_4s(0, 0, 6));
            ja_e(&cg->a, ka64_add_v_4s(1, 1, 7));
            ja_e(&cg->a, ja_add_i(9, 9, 16));
            ja_e(&cg->a, ja_add_i(10, 10, 16));
            ja_e(&cg->a, ja_sub_i(11, 11, 1));
            ja_cbnz(&cg->a, 11, l_v8);
            ja_label(&cg->a, l_red);
            uint64_t m1 = emit_mark(cg);
            ja_e(&cg->a, ka64_add_v_4s(0, 0, 1));
            ja_e(&cg->a, ka64_add_v_4s(2, 2, 3));
            ja_e(&cg->a, ka64_add_v_4s(0, 0, 2));
            ja_e(&cg->a, ja_umov_w_s(0, 0, 0)); ja_e(&cg->a, ja_sxtw(0, 0));
            for (int lane = 1; lane < 4; lane++) {
                ja_e(&cg->a, ja_umov_w_s(12, 0, lane));
                ja_e(&cg->a, ja_sxtw(12, 12));
                ja_e(&cg->a, ja_add_r(0, 0, 12));
            }
            ops_since(cg, m1);
            break;
        }
        case EXPR_MATCH: {
            if (expr_has_call(e->m_neg) || expr_has_call(e->m_zero) || expr_has_call(e->m_pos)) {
                /* Short-circuit 3-pole evaluation so recursive base cases never invoke dead arms! */
                int id = cg->label_seq++;
                char l_neg[32], l_zero[32], l_pos[32], l_end[32];
                snprintf(l_neg, sizeof(l_neg), ".em_n_%d", id);
                snprintf(l_zero, sizeof(l_zero), ".em_z_%d", id);
                snprintf(l_pos, sizeof(l_pos), ".em_p_%d", id);
                snprintf(l_end, sizeof(l_end), ".em_e_%d", id);
                emit_expr(cg, e->lhs);
                uint64_t md = emit_mark(cg);
                ja_e(&cg->a, ja_cmp_i(0, 0));
                ja_bcond(&cg->a, JA_LT, l_neg);
                ja_bcond(&cg->a, JA_EQ, l_zero);
                ja_b(&cg->a, l_pos);
                ops_since(cg, md);
                uint64_t base_ops = cg->ops_cur, max_ops = 0;
                Expr *arms[3] = {e->m_neg, e->m_zero, e->m_pos};
                const char *lbls[3] = {l_neg, l_zero, l_pos};
                for (int j = 0; j < 3; j++) {
                    cg->ops_cur = base_ops;
                    ja_label(&cg->a, lbls[j]);
                    emit_expr(cg, arms[j]);
                    if (j < 2) { uint64_t mb = emit_mark(cg); ja_b(&cg->a, l_end); ops_since(cg, mb); }
                    if (cg->ops_cur > max_ops) max_ops = cg->ops_cur;
                }
                ja_label(&cg->a, l_end);
                cg->ops_cur = max_ops;
                break;
            }
            emit_expr(cg, e->m_neg);
            uint64_t m1 = emit_mark(cg); ja_e(&cg->a, ja_stp_pre(0, 31, 31, -16)); ops_since(cg, m1);
            emit_expr(cg, e->m_zero);
            uint64_t m2 = emit_mark(cg); ja_e(&cg->a, ja_stp_pre(0, 31, 31, -16)); ops_since(cg, m2);
            emit_expr(cg, e->m_pos);
            uint64_t m3 = emit_mark(cg); ja_e(&cg->a, ja_stp_pre(0, 31, 31, -16)); ops_since(cg, m3);
            emit_expr(cg, e->lhs);
            uint64_t m = emit_mark(cg);
            ja_e(&cg->a, ja_ldp_post(11, 31, 31, 16));
            ja_e(&cg->a, ja_ldp_post(10, 31, 31, 16));
            ja_e(&cg->a, ja_ldp_post(9, 31, 31, 16));
            ja_e(&cg->a, ja_cmp_i(0, 0));
            ja_e(&cg->a, k_csel(12, 10, 11, JA_EQ));
            ja_e(&cg->a, k_csel(0, 9, 12, JA_LT));
            cg->csel_insns += 2;
            ops_since(cg, m);
            break;
        }
        case EXPR_BUILTIN: {
            switch (e->builtin) {
                case KBI_SQRT:
                    emit_expr(cg, e->args[0]);
                    if (expr_is_float_cg(cg, e->args[0])) ja_e(&cg->a, ka64_fmov_d_x(0, 0));
                    else ja_e(&cg->a, ka64_scvtf_d_x(0, 0));
                    ja_e(&cg->a, ka64_fsqrt_d(0, 0));
                    ja_e(&cg->a, ka64_fmov_x_d(0, 0));
                    break;
                case KBI_SIN:
                case KBI_COS:
                    cg->need_trig_fn = 1;
                    emit_expr(cg, e->args[0]);
                    if (expr_is_float_cg(cg, e->args[0])) ja_e(&cg->a, ka64_fmov_d_x(0, 0));
                    else ja_e(&cg->a, ka64_scvtf_d_x(0, 0));
                    ja_bl(&cg->a, e->builtin == KBI_SIN ? ".k_sin_d" : ".k_cos_d");
                    ja_e(&cg->a, ka64_fmov_x_d(0, 0));
                    break;
                case KBI_ABS:
                    emit_expr(cg, e->args[0]);
                    if (expr_is_float_cg(cg, e->args[0])) {
                        ja_e(&cg->a, ka64_fmov_d_x(0, 0));
                        ja_e(&cg->a, ka64_fabs_d(0, 0));
                        ja_e(&cg->a, ka64_fmov_x_d(0, 0));
                    } else {
                        ja_e(&cg->a, ja_sub_r(9, 31, 0));
                        ja_e(&cg->a, ja_cmp_i(0, 0));
                        ja_e(&cg->a, k_csel(0, 9, 0, JA_LT));
                    }
                    break;
                case KBI_MIN:
                case KBI_MAX: {
                    int isf = expr_is_float_cg(cg, e->args[0]) || expr_is_float_cg(cg, e->args[1]);
                    emit_expr(cg, e->args[0]);
                    ja_e(&cg->a, ja_stp_pre(0, 31, 31, -16));
                    emit_expr(cg, e->args[1]);
                    ja_e(&cg->a, ja_ldp_post(9, 31, 31, 16));
                    if (isf) {
                        if (expr_is_float_cg(cg, e->args[0])) ja_e(&cg->a, ka64_fmov_d_x(0, 9)); else ja_e(&cg->a, ka64_scvtf_d_x(0, 9));
                        if (expr_is_float_cg(cg, e->args[1])) ja_e(&cg->a, ka64_fmov_d_x(1, 0)); else ja_e(&cg->a, ka64_scvtf_d_x(1, 0));
                        ja_e(&cg->a, e->builtin == KBI_MIN ? ka64_fmin_d(0, 0, 1) : ka64_fmax_d(0, 0, 1));
                        ja_e(&cg->a, ka64_fmov_x_d(0, 0));
                    } else {
                        ja_e(&cg->a, ja_cmp_r(9, 0));
                        ja_e(&cg->a, k_csel(0, 9, 0, e->builtin == KBI_MIN ? JA_LT : JA_GT));
                    }
                    break;
                }
                case KBI_CLAMP: {
                    emit_expr(cg, e->args[0]); ja_e(&cg->a, ja_stp_pre(0, 31, 31, -16));
                    emit_expr(cg, e->args[1]); ja_e(&cg->a, ja_stp_pre(0, 31, 31, -16));
                    emit_expr(cg, e->args[2]);
                    ja_e(&cg->a, ja_ldp_post(10, 31, 31, 16)); /* lo */
                    ja_e(&cg->a, ja_ldp_post(9, 31, 31, 16));  /* x */
                    int isf = expr_is_float_cg(cg, e->args[0]) || expr_is_float_cg(cg, e->args[1]) || expr_is_float_cg(cg, e->args[2]);
                    if (isf) {
                        ja_e(&cg->a, expr_is_float_cg(cg, e->args[0]) ? ka64_fmov_d_x(0, 9) : ka64_scvtf_d_x(0, 9));
                        ja_e(&cg->a, expr_is_float_cg(cg, e->args[1]) ? ka64_fmov_d_x(1, 10) : ka64_scvtf_d_x(1, 10));
                        ja_e(&cg->a, expr_is_float_cg(cg, e->args[2]) ? ka64_fmov_d_x(2, 0) : ka64_scvtf_d_x(2, 0));
                        ja_e(&cg->a, ka64_fmax_d(0, 0, 1));
                        ja_e(&cg->a, ka64_fmin_d(0, 0, 2));
                        ja_e(&cg->a, ka64_fmov_x_d(0, 0));
                    } else {
                        ja_e(&cg->a, ja_cmp_r(9, 10)); ja_e(&cg->a, k_csel(9, 10, 9, JA_LT));
                        ja_e(&cg->a, ja_cmp_r(9, 0));  ja_e(&cg->a, k_csel(0, 0, 9, JA_GT));
                    }
                    break;
                }
                case KBI_CLOCK_NS:
                    cg->need_clock_fn = 1;
                    ja_bl(&cg->a, ".k_clock_ns");
                    break;
                case KBI_NPROC:
                    cg->need_nproc_fn = 1;
                    ja_bl(&cg->a, ".k_nproc");
                    break;
                case KBI_FIND_BYTE: {
                    cg->need_find_byte_fn = 1;
                    cg->need_ro_base = 1;
                    emit_expr(cg, e->args[1]);
                    ja_e(&cg->a, ja_mov(3, 0)); /* x3 = byte */
                    Expr *b = e->args[0];
                    if (b->kind == EXPR_STR_LIT) {
                        size_t off = ja_ro_append(&cg->a, b->str, b->str_len, 1);
                        ja_add_imm_any(&cg->a, 1, 19, (uint64_t)off, 15);
                        ja_load_u64(&cg->a, 2, (uint64_t)b->str_len);
                    } else {
                        VarInfo *bv = find_var(cg->prog, b->name);
                        if (bv->kind == VAR_STR) {
                            size_t off = ja_ro_append(&cg->a, bv->str_val, bv->str_len, 1);
                            ja_add_imm_any(&cg->a, 1, 19, (uint64_t)off, 15);
                            ja_load_u64(&cg->a, 2, (uint64_t)bv->str_len);
                        } else {
                            ja_add_imm_any(&cg->a, 1, 20, bv->slot_off, 15);
                            ja_load_u64(&cg->a, 2, (uint64_t)bv->bytes_len);
                        }
                    }
                    ja_bl(&cg->a, ".k_find_byte");
                    break;
                }
                case KBI_JSON_INT: {
                    cg->need_json_int_fn = 1;
                    cg->need_ro_base = 1;
                    Expr *b = e->args[0], *k = e->args[1];
                    if (b->kind == EXPR_STR_LIT) {
                        size_t off = ja_ro_append(&cg->a, b->str, b->str_len, 1);
                        ja_add_imm_any(&cg->a, 1, 19, (uint64_t)off, 15);
                        ja_load_u64(&cg->a, 2, (uint64_t)b->str_len);
                    } else {
                        VarInfo *bv = find_var(cg->prog, b->name);
                        if (bv->kind == VAR_STR) {
                            size_t off = ja_ro_append(&cg->a, bv->str_val, bv->str_len, 1);
                            ja_add_imm_any(&cg->a, 1, 19, (uint64_t)off, 15);
                            ja_load_u64(&cg->a, 2, (uint64_t)bv->str_len);
                        } else {
                            ja_add_imm_any(&cg->a, 1, 20, bv->slot_off, 15);
                            ja_load_u64(&cg->a, 2, (uint64_t)bv->bytes_len);
                        }
                    }
                    if (k->kind == EXPR_STR_LIT) {
                        size_t koff = ja_ro_append(&cg->a, k->str, k->str_len, 1);
                        ja_add_imm_any(&cg->a, 3, 19, (uint64_t)koff, 15);
                        ja_load_u64(&cg->a, 4, (uint64_t)k->str_len);
                    } else {
                        VarInfo *kv = find_var(cg->prog, k->name);
                        if (kv->kind == VAR_STR) {
                            size_t koff = ja_ro_append(&cg->a, kv->str_val, kv->str_len, 1);
                            ja_add_imm_any(&cg->a, 3, 19, (uint64_t)koff, 15);
                            ja_load_u64(&cg->a, 4, (uint64_t)kv->str_len);
                        } else {
                            ja_add_imm_any(&cg->a, 3, 20, kv->slot_off, 15);
                            ja_load_u64(&cg->a, 4, (uint64_t)kv->bytes_len);
                        }
                    }
                    ja_bl(&cg->a, ".k_json_int");
                    break;
                }
                case KBI_SDOT_I8: {
                    cg->need_v19_sdot_fn = 1;
                    cg->sdot_insns += 4;
                    VarInfo *va = find_var(cg->prog, e->args[0]->name);
                    VarInfo *vb = find_var(cg->prog, e->args[1]->name);
                    ja_add_imm_any(&cg->a, 0, 20, va->slot_off, 15);
                    ja_add_imm_any(&cg->a, 1, 20, vb->slot_off, 15);
                    ja_load_u64(&cg->a, 2, (uint64_t)e->args[2]->cval);
                    ja_bl(&cg->a, ".kv19_sdot_i8");
                    cg->ops_cur += (uint64_t)e->args[2]->cval * 2ULL;
                    break;
                }
                case KBI_B_GET32: {
                    VarInfo *bv = find_var(cg->prog, e->args[0]->name);
                    emit_expr(cg, e->args[1]);
                    cg->need_oob_err_lbl = 1;
                    ja_e(&cg->a, ja_cmp_i(0, 0)); ja_bcond(&cg->a, JA_LT, ".err_oob");
                    ja_load_u64(&cg->a, 9, (uint64_t)(bv->bytes_len - 4));
                    ja_e(&cg->a, ja_cmp_r(0, 9)); ja_bcond(&cg->a, JA_GT, ".err_oob");
                    ja_add_imm_any(&cg->a, 10, 20, bv->slot_off, 15);
                    ja_e(&cg->a, ja_ldr_w_r(0, 10, 0));
                    break;
                }
                default:
                    ja_load_u64(&cg->a, 0, 0);
                    break;
            }
            break;
        }
        case EXPR_STR_LEN: {
            int64_t l = 0;
            if (e->lhs && e->lhs->kind == EXPR_STR_LIT) l = (int64_t)e->lhs->str_len;
            else if (e->lhs && e->lhs->kind == EXPR_VAR) {
                VarInfo *sv = find_var(cg->prog, e->lhs->name);
                if (sv) l = (sv->kind == VAR_STR) ? (int64_t)sv->str_len : (int64_t)sv->bytes_len;
            }
            ja_load_i64(&cg->a, 0, l);
            break;
        }
        case EXPR_JSON_ESC:
            ja_load_u64(&cg->a, 0, 0);
            break;
        case EXPR_CALL: {
            int ri = find_rule_idx(cg->prog, e->name);
            RuleDef *r = &cg->prog->rules[ri];
            for (int i = 0; i < e->n_args; i++) {
                emit_expr(cg, e->args[i]);
                uint64_t mp = emit_mark(cg);
                ja_e(&cg->a, ja_stp_pre(0, 31, 31, -16));
                ops_since(cg, mp);
            }
            uint64_t m = emit_mark(cg);
            for (int i = e->n_args - 1; i >= 0; i--) {
                ja_e(&cg->a, ja_ldp_post(i, 31, 31, 16));
            }
            ja_bl(&cg->a, r->label);
            ops_since(cg, m);
            cg->ops_cur += r->body_ops_once * (r->max_depth ? r->max_depth : 1ULL);
            break;
        }
    }
}

static void emit_canvas_plot(Codegen *cg, const char *cname, Expr *args[5]) {
    VarInfo *cv = find_var(cg->prog, cname);
    if (!cv || cv->kind != VAR_CANVAS) k_die(args[0]->line, "plot target '%s' is not a canvas[W, H]", cname);
    int id = cg->label_seq++;
    char l_skip[32];
    snprintf(l_skip, sizeof(l_skip), ".cp_sk_%d", id);

    /* Push x, y, r, g, b */
    for (int i = 0; i < 5; i++) {
        emit_expr(cg, args[i]);
        uint64_t mp = emit_mark(cg);
        ja_e(&cg->a, ja_stp_pre(0, 31, 31, -16));
        ops_since(cg, mp);
    }
    uint64_t m = emit_mark(cg);
    ja_e(&cg->a, ja_ldp_post(13, 31, 31, 16)); /* b */
    ja_e(&cg->a, ja_ldp_post(12, 31, 31, 16)); /* g */
    ja_e(&cg->a, ja_ldp_post(11, 31, 31, 16)); /* r */
    ja_e(&cg->a, ja_ldp_post(10, 31, 31, 16)); /* y */
    ja_e(&cg->a, ja_ldp_post(9, 31, 31, 16));  /* x */
    /* Bounds guard: skip if x<0 || x>=W || y<0 || y>=H */
    ja_e(&cg->a, ja_cmp_i(9, 0)); ja_bcond(&cg->a, JA_LT, l_skip);
    ja_load_u64(&cg->a, 14, (uint64_t)cv->canvas_w);
    ja_e(&cg->a, ja_cmp_r(9, 14)); ja_bcond(&cg->a, JA_GE, l_skip);
    ja_e(&cg->a, ja_cmp_i(10, 0)); ja_bcond(&cg->a, JA_LT, l_skip);
    ja_load_u64(&cg->a, 15, (uint64_t)cv->canvas_h);
    ja_e(&cg->a, ja_cmp_r(10, 15)); ja_bcond(&cg->a, JA_GE, l_skip);
    /* Clamp r, g, b branchlessly to [0..255] via CSEL! */
    ja_load_u64(&cg->a, 15, 255);
    int cregs[3] = {11, 12, 13};
    for (int c = 0; c < 3; c++) {
        ja_e(&cg->a, ja_cmp_i(cregs[c], 0));
        ja_e(&cg->a, k_csel(cregs[c], 31, cregs[c], JA_LT));
        ja_e(&cg->a, ja_cmp_i(cregs[c], 255));
        ja_e(&cg->a, k_csel(cregs[c], 15, cregs[c], JA_GT));
        cg->csel_insns += 2;
    }
    /* off = (y * W + x) * 3 */
    ja_e(&cg->a, ja_mul(14, 10, 14));
    ja_e(&cg->a, ja_add_r(14, 14, 9));
    ja_e(&cg->a, ja_lsl_i(15, 14, 1));
    ja_e(&cg->a, ja_add_r(14, 14, 15));
    ja_add_imm_any(&cg->a, 15, 20, cv->slot_off, 16);
    ja_e(&cg->a, ja_add_r(15, 15, 14));
    ja_e(&cg->a, ja_strb(11, 15));
    ja_e(&cg->a, ja_add_i(15, 15, 1)); ja_e(&cg->a, ja_strb(12, 15));
    ja_e(&cg->a, ja_add_i(15, 15, 1)); ja_e(&cg->a, ja_strb(13, 15));
    ja_label(&cg->a, l_skip);
    ops_since(cg, m);
}

static void emit_canvas_dump(Codegen *cg, const Stmt *s) {
    VarInfo *cv = find_var(cg->prog, s->name);
    if (!cv || cv->kind != VAR_CANVAS) k_die(s->line, "canvas dump target '%s' is not a canvas", s->name);
    char hdr[64];
    int hlen = snprintf(hdr, sizeof(hdr), "P6\n%d %d\n255\n", cv->canvas_w, cv->canvas_h);
    uint64_t pix_bytes = (uint64_t)cv->canvas_w * (uint64_t)cv->canvas_h * 3ULL;
    cg->need_ro_base = 1;
    size_t hdr_ro = ja_ro_append(&cg->a, hdr, (size_t)hlen, 1);

    if (s->dump_to_file) {
        cg->need_file_err_lbl = 1;
        size_t path_ro = ja_ro_cstr(&cg->a, s->out_path);
        uint64_t m = emit_mark(cg);
        ja_load_i64(&cg->a, 0, -100);
        ja_add_imm_any(&cg->a, 1, 19, (uint64_t)path_ro, 15);
        ja_load_u64(&cg->a, 2, 01101ULL); /* O_WRONLY | O_CREAT | O_TRUNC */
        ja_load_u64(&cg->a, 3, 0644ULL);
        ja_load_u64(&cg->a, 8, 56); /* SYS_openat */
        ja_e(&cg->a, JA_SVC);
        ja_e(&cg->a, ja_cmp_i(0, 0));
        ja_bcond(&cg->a, JA_LT, ".err_file");
        ja_e(&cg->a, ja_mov(21, 0));
        if (s->dump_fmt == 1) {
            /* REAL RFC 2083 PNG writer (inline CRC-32 + Adler-32 + zlib stored IDAT!) */
            cg->need_png_fn = 1;
            ja_e(&cg->a, ja_mov(0, 21));
            ja_add_imm_any(&cg->a, 1, 20, cv->slot_off, 15);
            ja_load_u64(&cg->a, 2, (uint64_t)cv->canvas_w);
            ja_load_u64(&cg->a, 3, (uint64_t)cv->canvas_h);
            ja_bl(&cg->a, ".k_png_write");
        } else {
            /* write header */
            ja_add_imm_any(&cg->a, 1, 19, (uint64_t)hdr_ro, 15);
            ja_load_u64(&cg->a, 2, (uint64_t)hlen);
            ja_load_u64(&cg->a, 8, 64);
            ja_e(&cg->a, JA_SVC);
            ja_load_u64(&cg->a, 9, (uint64_t)hlen);
            ja_e(&cg->a, ja_cmp_r(0, 9));
            ja_bcond(&cg->a, JA_NE, ".err_file");
            /* write pixels */
            ja_e(&cg->a, ja_mov(0, 21));
            ja_add_imm_any(&cg->a, 1, 20, cv->slot_off, 15);
            ja_load_u64(&cg->a, 2, pix_bytes);
            ja_load_u64(&cg->a, 8, 64);
            ja_e(&cg->a, JA_SVC);
            ja_load_u64(&cg->a, 9, pix_bytes);
            ja_e(&cg->a, ja_cmp_r(0, 9));
            ja_bcond(&cg->a, JA_NE, ".err_file");
        }
        /* close */
        ja_e(&cg->a, ja_mov(0, 21));
        ja_load_u64(&cg->a, 8, 57);
        ja_e(&cg->a, JA_SVC);
        ops_since(cg, m);
    } else {
        cg_add_out(cg, s->chan, (uint64_t)hlen + pix_bytes);
        uint64_t m = emit_mark(cg);
        ja_load_u64(&cg->a, 0, (uint64_t)s->chan);
        ja_add_imm_any(&cg->a, 1, 19, (uint64_t)hdr_ro, 15);
        ja_load_u64(&cg->a, 2, (uint64_t)hlen);
        ja_load_u64(&cg->a, 8, 64);
        ja_e(&cg->a, JA_SVC);
        ja_load_u64(&cg->a, 0, (uint64_t)s->chan);
        ja_add_imm_any(&cg->a, 1, 20, cv->slot_off, 15);
        ja_load_u64(&cg->a, 2, pix_bytes);
        ja_load_u64(&cg->a, 8, 64);
        ja_e(&cg->a, JA_SVC);
        ops_since(cg, m);
    }
}

static void emit_file_unpack_s4(Codegen *cg, const Stmt *s, VarInfo *v) {
    uint64_t nbytes = s->file_end - s->file_off;
    int id = cg->label_seq++;
    char l_lp[32], l_pad[32];
    snprintf(l_lp, sizeof(l_lp), ".up_%d", id);
    snprintf(l_pad, sizeof(l_pad), ".pad_%d", id);
    cg->need_ro_base = 1;
    cg->need_file_err_lbl = 1;
    cg->need_s4_err_lbl = 1;

    uint64_t m0 = emit_mark(cg);
    ja_load_i64(&cg->a, 0, -100);
    ja_add_imm_any(&cg->a, 1, 19, cg->file_path_ro_off, 15);
    ja_load_u64(&cg->a, 2, 0);
    ja_load_u64(&cg->a, 3, 0);
    ja_load_u64(&cg->a, 8, 56);
    ja_e(&cg->a, JA_SVC);
    ja_e(&cg->a, ja_cmp_i(0, 0));
    ja_bcond(&cg->a, JA_LT, ".err_file");
    ja_e(&cg->a, ja_mov(21, 0));
    ja_add_imm_any(&cg->a, 1, 20, cg->file_buf_off, 15);
    ja_load_u64(&cg->a, 2, nbytes);
    ja_load_u64(&cg->a, 3, s->file_off);
    ja_load_u64(&cg->a, 8, 67);
    ja_e(&cg->a, JA_SVC);
    ja_e(&cg->a, ja_mov(22, 0));
    ja_e(&cg->a, ja_mov(0, 21));
    ja_load_u64(&cg->a, 8, 57);
    ja_e(&cg->a, JA_SVC);
    ja_load_u64(&cg->a, 9, nbytes);
    ja_e(&cg->a, ja_cmp_r(22, 9));
    ja_bcond(&cg->a, JA_NE, ".err_file");
    ja_add_imm_any(&cg->a, 10, 20, cg->file_buf_off, 15);
    ja_add_imm_any(&cg->a, 13, 20, v->slot_off, 15);
    ja_load_u64(&cg->a, 11, 0);
    ja_load_u64(&cg->a, 14, 15);
    ja_load_u64(&cg->a, 15, 8);
    ops_since(cg, m0);

    uint64_t ml = emit_mark(cg);
    ja_label(&cg->a, l_lp);
    ja_e(&cg->a, ja_ldrb_r(12, 10, 11));
    ja_e(&cg->a, ja_and_r(9, 12, 14)); ja_e(&cg->a, ja_eor_r(9, 9, 15)); ja_cbz(&cg->a, 9, ".err_s4");
    ja_e(&cg->a, ja_sub_i(9, 9, 8)); ja_e(&cg->a, ja_strb(9, 13)); ja_e(&cg->a, ja_add_i(13, 13, 1));
    ja_e(&cg->a, ja_lsr_i(12, 12, 4));
    ja_e(&cg->a, ja_and_r(9, 12, 14)); ja_e(&cg->a, ja_eor_r(9, 9, 15)); ja_cbz(&cg->a, 9, ".err_s4");
    ja_e(&cg->a, ja_sub_i(9, 9, 8)); ja_e(&cg->a, ja_strb(9, 13)); ja_e(&cg->a, ja_add_i(13, 13, 1));
    ja_e(&cg->a, ja_add_i(11, 11, 1));
    ja_load_u64(&cg->a, 9, nbytes);
    ja_e(&cg->a, ja_cmp_r(11, 9));
    ja_bcond(&cg->a, JA_LT, l_lp);
    cg->ops_cur += ((uint64_t)cg->a.len - ml) * nbytes;

    int pad_tail = v->pad_len - v->vec_len;
    if (pad_tail > 0) {
        uint64_t mp = emit_mark(cg);
        ja_load_u64(&cg->a, 11, (uint64_t)pad_tail);
        ja_label(&cg->a, l_pad);
        ja_e(&cg->a, ja_strb(31, 13)); ja_e(&cg->a, ja_add_i(13, 13, 1));
        ja_e(&cg->a, ja_sub_i(11, 11, 1)); ja_cbnz(&cg->a, 11, l_pad);
        cg->ops_cur += ((uint64_t)cg->a.len - mp) * (uint64_t)pad_tail;
    }
}

/* Pre-scan stmts recursively for arena size, rodata needs, and semantic checks */
static void prescan_stmts(Program *prog, Codegen *cg, Stmt *arr, int n_arr, int no_fold,
                          uint64_t *arena_off, uint64_t *max_file_chunk, int *need_print, int *need_stdin, int *need_fpath,
                          int is_loop_body) {
    int saved_vars = prog->n_vars;
    for (int i = 0; i < n_arr; i++) {
        Stmt *s = &arr[i];
        switch (s->kind) {
            case STMT_BIND_S4: {
                check_expr(prog, s->expr, no_fold, -1);
                if (s->expr->is_const) {
                    if (s->expr->cval < -7 || s->expr->cval > 7) {
                        k_die(s->line, "symmetric s4 value %" PRId64 " out of range [-7..+7] (-8 is forbidden)", s->expr->cval);
                    }
                } else if (s->expr->kind == EXPR_INT && (s->expr->ival < -7 || s->expr->ival > 7)) {
                    k_die(s->line, "symmetric s4 value %" PRId64 " out of range [-7..+7] (-8 is forbidden)", s->expr->ival);
                } else if (s->expr->kind == EXPR_NEG && s->expr->lhs->kind == EXPR_INT && s->expr->lhs->ival > 7) {
                    k_die(s->line, "symmetric s4 value out of range [-7..+7] (-8 is forbidden)");
                }
                VarInfo *v = add_var(prog, s->name, VAR_S4, 0, s->line);
                if (!is_loop_body && s->expr->is_const && !no_fold) { v->is_const = 1; v->cval = s->expr->cval; }
                else { v->slot_off = *arena_off; *arena_off += 8; }
                break;
            }
            case STMT_BIND_I64: {
                check_expr(prog, s->expr, no_fold, -1);
                VarInfo *v = add_var(prog, s->name, VAR_I64, 0, s->line);
                if (!is_loop_body && s->expr->is_const && !no_fold) { v->is_const = 1; v->cval = s->expr->cval; }
                else { v->slot_off = *arena_off; *arena_off += 8; }
                break;
            }
            case STMT_STATE_I64: {
                if (is_loop_body) k_die(s->line, "declare 'state' outside loops");
                check_expr(prog, s->expr, no_fold, -1);
                VarInfo *v = add_var(prog, s->name, VAR_STATE, 0, s->line);
                v->slot_off = *arena_off; *arena_off += 8;
                break;
            }
            case STMT_UPDATE_STATE: {
                VarInfo *v = find_var(prog, s->name);
                if (!v) k_die(s->line, "undefined state variable '%s'", s->name);
                if (v->kind != VAR_STATE) k_die(s->line, "cannot mutate immutable binding '%s'; declare 'state %s: i64 = ...'", s->name, s->name);
                check_expr(prog, s->expr, no_fold, -1);
                break;
            }
            case STMT_BIND_VEC_LIT: {
                if (is_loop_body) k_die(s->line, "declare s4[N] vectors outside loops");
                VarInfo *v = add_var(prog, s->name, VAR_VEC, 0, s->line);
                v->vec_len = s->vec_len; v->pad_len = (int)align16((uint64_t)s->vec_len);
                v->vec_is_const = 1;
                v->vec_data = (int8_t *)xcalloc((size_t)v->pad_len, 1);
                memcpy(v->vec_data, s->vec_data, (size_t)s->vec_len);
                if (no_fold) {
                    v->vec_ro_off = ja_ro_append(&cg->a, v->vec_data, (size_t)v->pad_len, 16);
                    cg->need_ro_base = 1;
                }
                break;
            }
            case STMT_BIND_VEC_FILE: {
                if (is_loop_body) k_die(s->line, "declare file vectors outside loops");
                VarInfo *v = add_var(prog, s->name, VAR_VEC, 0, s->line);
                v->vec_len = s->vec_len; v->pad_len = (int)align16((uint64_t)s->vec_len);
                *arena_off = align16(*arena_off);
                v->slot_off = *arena_off; *arena_off += (uint64_t)v->pad_len;
                uint64_t ch = s->file_end - s->file_off;
                if (ch > *max_file_chunk) *max_file_chunk = ch;
                *need_fpath = 1;
                break;
            }
            case STMT_BIND_CANVAS: {
                if (is_loop_body) k_die(s->line, "declare canvas outside loops");
                VarInfo *v = add_var(prog, s->name, VAR_CANVAS, 0, s->line);
                v->canvas_w = s->canvas_w; v->canvas_h = s->canvas_h;
                *arena_off = align16(*arena_off);
                v->slot_off = *arena_off;
                *arena_off += align16((uint64_t)s->canvas_w * (uint64_t)s->canvas_h * 3ULL);
                cg->canvas_count++;
                break;
            }
            case STMT_CANVAS_PLOT: {
                VarInfo *cv = find_var(prog, s->name);
                if (!cv || cv->kind != VAR_CANVAS) k_die(s->line, "plot target '%s' is not a canvas", s->name);
                for (int k = 0; k < 5; k++) check_expr(prog, s->plot_args[k], no_fold, -1);
                break;
            }
            case STMT_CANVAS_DUMP: {
                VarInfo *cv = find_var(prog, s->name);
                if (!cv || cv->kind != VAR_CANVAS) k_die(s->line, "dump target '%s' is not a canvas", s->name);
                cg->need_ro_base = 1;
                break;
            }
            case STMT_READ_STDIN: {
                VarInfo *v = add_var(prog, s->name, s->is_s4_target ? VAR_S4 : VAR_I64, 0, s->line);
                v->slot_off = *arena_off; *arena_off += 8;
                *need_stdin = 1;
                break;
            }
            case STMT_OUT_STR:
                if (s->str_len > 0) cg->need_ro_base = 1;
                break;
            case STMT_OUT_EXPR:
                if (s->expr->kind == EXPR_VAR) {
                    VarInfo *cv = find_var(prog, s->expr->name);
                    if (cv && cv->kind == VAR_CANVAS) {
                        s->kind = STMT_CANVAS_DUMP;
                        strcpy(s->name, cv->name);
                        s->dump_to_file = 0;
                        cg->need_ro_base = 1;
                        break;
                    }
                }
                check_expr(prog, s->expr, no_fold, -1);
                if (s->expr->is_const && !no_fold) cg->need_ro_base = 1;
                else *need_print = 1;
                break;
            case STMT_MATCH_STMT:
                check_expr(prog, s->expr, no_fold, -1);
                for (int j = 0; j < 3; j++) {
                    MatchArm *arm = &s->arms[j];
                    if (arm->is_skip) continue;
                    if (arm->is_str) { if (arm->str_len > 0) cg->need_ro_base = 1; }
                    else if (arm->is_plot) {
                        VarInfo *cv = find_var(prog, arm->target);
                        if (!cv || cv->kind != VAR_CANVAS) k_die(s->line, "plot target '%s' is not a canvas", arm->target);
                        for (int k = 0; k < 5; k++) check_expr(prog, arm->plot_args[k], no_fold, -1);
                    } else if (arm->is_update) {
                        VarInfo *sv = find_var(prog, arm->target);
                        if (!sv || sv->kind != VAR_STATE) k_die(s->line, "cannot mutate '%s'; declare 'state'", arm->target);
                        check_expr(prog, arm->expr, no_fold, -1);
                    } else {
                        check_expr(prog, arm->expr, no_fold, -1);
                        if (arm->expr->is_const && !no_fold) cg->need_ro_base = 1;
                        else *need_print = 1;
                    }
                }
                break;
            case STMT_MATCH_OUT_STR:
                check_expr(prog, s->expr, no_fold, -1);
                for (int j = 0; j < 3; j++) {
                    if (!s->arms[j].is_skip && s->arms[j].str_len > 0) cg->need_ro_base = 1;
                }
                break;
            case STMT_LOOP: {
                VarInfo *lv = add_var(prog, s->loop_var, VAR_I64, 0, s->line);
                lv->slot_off = *arena_off; *arena_off += 8;
                cg->loops_count++;
                prescan_stmts(prog, cg, s->body, s->n_body, no_fold, arena_off, max_file_chunk, need_print, need_stdin, need_fpath, 1);
                break;
            }
            case STMT_TICK: {
                VarInfo *lv = add_var(prog, s->loop_var, VAR_I64, 0, s->line);
                lv->slot_off = *arena_off; *arena_off += 8;
                cg->loops_count++;
                prescan_stmts(prog, cg, s->body, s->n_body, no_fold, arena_off, max_file_chunk, need_print, need_stdin, need_fpath, 1);
                break;
            }
            case STMT_FRAME: {
                uint64_t save_off = *arena_off;
                prescan_stmts(prog, cg, s->body, s->n_body, no_fold, arena_off, max_file_chunk, need_print, need_stdin, need_fpath, 1);
                if (*arena_off > cg->max_arena_off) cg->max_arena_off = *arena_off;
                *arena_off = save_off;
                break;
            }
            case STMT_WHEN: {
                check_expr(prog, s->expr, no_fold, -1);
                prescan_stmts(prog, cg, s->body, s->n_body, no_fold, arena_off, max_file_chunk, need_print, need_stdin, need_fpath, 1);
                break;
            }
            case STMT_BREAK:
                break;
            case STMT_BIND_INT_TYPED: {
                check_expr(prog, s->expr, no_fold, -1);
                VarKind vk = (s->int_type_tag == 1) ? VAR_U8 : (s->int_type_tag == 2 ? VAR_I32 : VAR_U64);
                VarInfo *v = add_var(prog, s->name, vk, 0, s->line);
                if (!is_loop_body && s->expr->is_const && !no_fold) {
                    if (s->int_type_tag == 1 && (s->expr->cval < 0 || s->expr->cval > 255))
                        k_die(s->line, "u8 value %" PRId64 " out of range [0..255]", s->expr->cval);
                    v->is_const = 1; v->cval = s->expr->cval;
                } else { v->slot_off = *arena_off; *arena_off += 8; }
                break;
            }
            case STMT_BIND_F64: {
                check_expr(prog, s->expr, no_fold, -1);
                VarInfo *v = add_var(prog, s->name, VAR_F64, 0, s->line);
                v->slot_off = *arena_off; *arena_off += 8;
                *need_print = 1;
                break;
            }
            case STMT_BIND_STR: {
                VarInfo *v = add_var(prog, s->name, VAR_STR, 0, s->line);
                size_t olen = s->str_len;
                char *esc = s->is_html_esc ? ka_html_escape(s->str, s->str_len, &olen) : NULL;
                v->str_val = esc ? esc : (char *)xcalloc(olen + 1, 1);
                if (!esc) memcpy(v->str_val, s->str, olen);
                v->str_len = olen;
                cg->need_ro_base = 1;
                break;
            }
            case STMT_BIND_AUDIO: {
                VarInfo *v = add_var(prog, s->name, VAR_AUDIO, 0, s->line);
                v->audio_len = s->vec_len;
                *arena_off = align16(*arena_off);
                v->slot_off = *arena_off; *arena_off += align16((uint64_t)s->vec_len * 2ULL);
                break;
            }
            case STMT_AUDIO_SET: {
                VarInfo *tv = find_var(prog, s->name);
                if (!tv) k_die(s->line, "undefined buffer '%s'", s->name);
                if (tv->kind == VAR_BYTES) s->kind = STMT_BYTES_SET;
                else if (tv->kind != VAR_AUDIO) k_die(s->line, "'%s' is not an audio or bytes buffer", s->name);
                check_expr(prog, s->plot_args[0], no_fold, -1);
                check_expr(prog, s->plot_args[1], no_fold, -1);
                break;
            }
            case STMT_AUDIO_DUMP: {
                VarInfo *av = find_var(prog, s->name);
                if (!av || av->kind != VAR_AUDIO) k_die(s->line, "'%s' is not an audio buffer", s->name);
                cg->need_ro_base = 1;
                break;
            }
            case STMT_BIND_BYTES:
            case STMT_BYTES_LOAD_FILE:
            case STMT_BYTES_PREAD:
            case STMT_HTTP_GET: {
                if (s->kind == STMT_BYTES_PREAD) {
                    VarInfo *bv = find_var(prog, s->name);
                    if (!bv || bv->kind != VAR_BYTES) k_die(s->line, "'%s' is not a bytes buffer", s->name);
                    if (s->idx_expr) check_expr(prog, s->idx_expr, no_fold, -1);
                    if (s->expr) check_expr(prog, s->expr, no_fold, -1);
                    cg->need_ro_base = 1;
                    break;
                }
                if (s->kind == STMT_HTTP_GET) {
                    VarInfo *bv = find_var(prog, s->name);
                    if (!bv || bv->kind != VAR_BYTES) k_die(s->line, "'%s' is not a bytes buffer", s->name);
                    *arena_off = align16(*arena_off); *arena_off += 4096;
                    cg->need_ro_base = 1;
                    break;
                }
                VarInfo *v = add_var(prog, s->name, VAR_BYTES, 0, s->line);
                v->bytes_len = s->vec_len;
                *arena_off = align16(*arena_off);
                v->slot_off = *arena_off; *arena_off += align16((uint64_t)s->vec_len);
                if (s->kind == STMT_BYTES_LOAD_FILE) { *need_fpath = 1; cg->need_ro_base = 1; }
                break;
            }
            case STMT_CANVAS_LINE: {
                VarInfo *cv = find_var(prog, s->name);
                if (!cv || cv->kind != VAR_CANVAS) k_die(s->line, "'%s' is not a canvas", s->name);
                for (int k = 0; k < 7; k++) check_expr(prog, s->plot_args[k], no_fold, -1);
                cg->need_line_fn = 1;
                break;
            }
            case STMT_CANVAS_TEXT: {
                VarInfo *cv = find_var(prog, s->name);
                if (!cv || cv->kind != VAR_CANVAS) k_die(s->line, "'%s' is not a canvas", s->name);
                for (int k = 0; k < 5; k++) check_expr(prog, s->plot_args[k], no_fold, -1);
                cg->need_text_fn = 1;
                cg->need_ro_base = 1;
                break;
            }
            case STMT_BYTES_SET:
                check_expr(prog, s->plot_args[0], no_fold, -1);
                check_expr(prog, s->plot_args[1], no_fold, -1);
                break;
            case STMT_B_SET32: {
                VarInfo *bv = find_var(prog, s->name);
                if (!bv || bv->kind != VAR_BYTES) k_die(s->line, "b_set32: '%s' is not a bytes buffer", s->name);
                if (bv->bytes_len < 4) k_die(s->line, "b_set32: buffer '%s' smaller than 4 bytes", s->name);
                check_expr(prog, s->plot_args[0], no_fold, -1);
                check_expr(prog, s->plot_args[1], no_fold, -1);
                break;
            }
            case STMT_QUANT_G64: {
                VarInfo *vx = find_var(prog, s->arg_names[0]);
                VarInfo *vxq = find_var(prog, s->arg_names[1]);
                VarInfo *vxsc = find_var(prog, s->arg_names[2]);
                if (!vx || vx->kind != VAR_BYTES || !vxq || vxq->kind != VAR_BYTES || !vxsc || vxsc->kind != VAR_BYTES)
                    k_die(s->line, "quant_g64(x, xq, xsc, n, B) expects 3 bytes buffers");
                check_expr(prog, s->plot_args[0], no_fold, -1);
                check_expr(prog, s->plot_args[1], no_fold, -1);
                if (!s->plot_args[0]->is_const || !s->plot_args[1]->is_const)
                    k_die(s->line, "quant_g64 expects constant integer n and B");
                int64_t n = s->plot_args[0]->cval, B = s->plot_args[1]->cval;
                if (n < 64 || (n % 64) != 0 || B < 1 || B > 8)
                    k_die(s->line, "quant_g64 requires n >= 64 (mult of 64) and B in 1..8");
                if (vx->bytes_len < B * n * 4 || vxq->bytes_len < B * n || vxsc->bytes_len < B * (n / 64) * 4)
                    k_die(s->line, "quant_g64 buffer size out of bounds for n=%" PRId64 ", B=%" PRId64, n, B);
                cg->ops_cur += (uint64_t)(B * n * 4);
                break;
            }
            case STMT_LIN_P8_G64: {
                VarInfo *vw = find_var(prog, s->arg_names[0]);
                VarInfo *vws = find_var(prog, s->arg_names[1]);
                VarInfo *vxq = find_var(prog, s->arg_names[2]);
                VarInfo *vxsc = find_var(prog, s->arg_names[3]);
                VarInfo *vy = find_var(prog, s->arg_names[4]);
                if (!vw || vw->kind != VAR_BYTES || !vws || vws->kind != VAR_BYTES ||
                    !vxq || vxq->kind != VAR_BYTES || !vxsc || vxsc->kind != VAR_BYTES ||
                    !vy || vy->kind != VAR_BYTES)
                    k_die(s->line, "lin_p8_g64(w, ws, xq, xsc, y, R, K, B, mode) expects 5 bytes buffers");
                for (int k = 0; k < 4; k++) {
                    check_expr(prog, s->plot_args[k], no_fold, -1);
                    if (!s->plot_args[k]->is_const || s->plot_args[k]->is_float)
                        k_die(s->line, "lin_p8_g64 expects constant integer R, K, B, mode");
                }
                int64_t R = s->plot_args[0]->cval, K = s->plot_args[1]->cval;
                int64_t B = s->plot_args[2]->cval, mode = s->plot_args[3]->cval;
                if (R < 1 || K < 64 || (K % 64) != 0 || B < 1 || B > 8 || mode < 0 || mode > 2)
                    k_die(s->line, "lin_p8_g64 invalid shape/mode (R>=1, K>=64 mult 64, B in 1..8, mode in 0..2)");
                int64_t ng = K / 64;
                int64_t need_ws = (mode == 0) ? (R * ng * 2) : (R * 2);
                int64_t need_xsc = (mode == 2) ? (B * 4) : (B * ng * 4);
                if (vw->bytes_len < R * K || vws->bytes_len < need_ws ||
                    vxq->bytes_len < B * K || vxsc->bytes_len < need_xsc ||
                    vy->bytes_len < B * R * 4)
                    k_die(s->line, "lin_p8_g64 buffer size out of bounds for R=%" PRId64 " K=%" PRId64 " B=%" PRId64 " mode=%" PRId64, R, K, B, mode);
                g_v19_hwcap_used = 1;
                cg->ops_cur += (uint64_t)(R * K * B * 2);
                break;
            }
            case STMT_BYTES_DUMP: {
                VarInfo *bv = find_var(prog, s->name);
                if (!bv || bv->kind != VAR_BYTES) k_die(s->line, "'%s' is not a bytes buffer", s->name);
                if (s->idx_expr) check_expr(prog, s->idx_expr, no_fold, -1);
                cg->need_ro_base = 1;
                break;
            }
            case STMT_BIND_TABLE: {
                VarInfo *v = add_var(prog, s->name, VAR_TABLE, 0, s->line);
                v->table_rows = s->table_rows; v->n_table_cols = s->n_table_cols;
                for (int c = 0; c < s->n_table_cols; c++) {
                    v->table_cols[c] = s->table_cols[c];
                    *arena_off = align16(*arena_off);
                    v->table_col_off[c] = *arena_off;
                    *arena_off += align16((uint64_t)s->table_rows * 8ULL);
                }
                break;
            }
            case STMT_TABLE_SET: {
                VarInfo *tv = find_var(prog, s->name);
                if (!tv || tv->kind != VAR_TABLE) k_die(s->line, "'%s' is not a table", s->name);
                check_expr(prog, s->idx_expr, no_fold, -1);
                check_expr(prog, s->expr, no_fold, -1);
                break;
            }
            case STMT_BIND_CELL: {
                check_expr(prog, s->expr, no_fold, -1);
                VarInfo *v = add_var(prog, s->name, VAR_CELL, 0, s->line);
                v->cell_val_off = *arena_off; *arena_off += 8;
                v->cell_ver_off = *arena_off; *arena_off += 8;
                v->n_cell_deps = s->n_deps;
                for (int d = 0; d < s->n_deps; d++) strcpy(v->cell_deps[d], s->deps[d]);
                v->cell_expr = s->expr;
                break;
            }
            case STMT_BIND_SHAPE: {
                if (s->expr) check_expr(prog, s->expr, no_fold, -1);
                VarInfo *v = add_var(prog, s->name, VAR_SHAPE, 0, s->line);
                v->shape_idx = s->shape_idx;
                *arena_off = align16(*arena_off);
                v->slot_off = *arena_off; *arena_off += 16;
                break;
            }
            case STMT_SHAPE_MATCH: {
                if (!s->expr || s->expr->kind != EXPR_VAR) k_die(s->line, "shape match target must be a variable");
                VarInfo *sv = find_var(prog, s->expr->name);
                if (!sv || sv->kind != VAR_SHAPE) k_die(s->line, "'%s' is not a shape variable", s->expr->name);
                const ShapeDef *sh = &prog->shapes[sv->shape_idx];
                s->shape_idx = sv->shape_idx;
                int seen[K_MAX_VARIANTS] = {0};
                for (int a = 0; a < s->n_shape_arms; a++) {
                    ShapeArm *sa = &s->shape_arms[a];
                    int vtag = find_shape_variant(sh, sa->variant_name);
                    if (vtag < 0) k_die(s->line, "unknown variant '%s' for shape '%s'", sa->variant_name, sh->name);
                    if (seen[vtag]) k_die(s->line, "duplicate arm for variant '%s.%s'", sh->name, sa->variant_name);
                    seen[vtag] = 1;
                    sa->tag = vtag;
                    if (sa->bind_var[0] && !sh->variants[vtag].has_payload)
                        k_die(s->line, "variant '%s.%s' has no payload to bind", sh->name, sa->variant_name);
                    if (sa->is_skip) continue;
                    if (sa->is_str) cg->need_ro_base = 1;
                    else {
                        int saved = prog->n_vars;
                        if (sa->bind_var[0]) {
                            if (prog->n_vars >= K_MAX_VARS) k_die(s->line, "too many variables");
                            VarInfo *bv = &prog->vars[prog->n_vars++];
                            memset(bv, 0, sizeof(*bv));
                            strcpy(bv->name, sa->bind_var);
                            bv->kind = VAR_I64;
                            bv->is_local = 0;
                            bv->slot_off = sv->slot_off + 8;
                        }
                        check_expr(prog, sa->expr, no_fold, -1);
                        prog->n_vars = saved;
                        *need_print = 1;
                    }
                }
                for (int v = 0; v < sh->n_variants; v++) {
                    if (!seen[v]) k_die(s->line, "non-exhaustive match on shape '%s': missing variant '%s'",
                                        sh->name, sh->variants[v].name);
                }
                break;
            }
            case STMT_SUBBAND_MATCH:
                check_expr(prog, s->expr, no_fold, -1);
                for (int a = 0; a < s->n_subbands; a++) {
                    if (s->subbands[a].is_skip) continue;
                    if (s->subbands[a].is_str) cg->need_ro_base = 1;
                    else { check_expr(prog, s->subbands[a].expr, no_fold, -1); *need_print = 1; }
                }
                break;
            case STMT_SERVE_NET:
                *arena_off = align16(*arena_off);
                cg->net_req_off = *arena_off; *arena_off += 4096;
                cg->net_one_off = *arena_off; *arena_off += 16;
                cg->net_srv_off = *arena_off; *arena_off += 16;
                cg->net_cnt_off = *arena_off; *arena_off += 16;
                cg->need_ro_base = 1;
                cg->need_file_err_lbl = 1;
                break;
        }
    }
    if (is_loop_body) {
        /* Pop loop-local variable names cleanly so next loop can reuse names! */
        prog->n_vars = saved_vars;
    }
}

/* Re-bind vars cleanly during Pass 2 using deterministic arena offset replay */
static uint64_t g_replay_off;

static void emit_stmts(Program *prog, Codegen *cg, Stmt *arr, int n_arr, int is_loop_body) {
    int saved_vars = prog->n_vars;
    for (int i = 0; i < n_arr; i++) {
        Stmt *s = &arr[i];
        switch (s->kind) {
            case STMT_BIND_S4:
            case STMT_BIND_I64: {
                VarInfo *v = add_var(prog, s->name, s->kind == STMT_BIND_S4 ? VAR_S4 : VAR_I64, 0, s->line);
                if (!is_loop_body && s->expr->is_const && !cg->no_fold) {
                    v->is_const = 1; v->cval = s->expr->cval;
                    break;
                }
                v->slot_off = g_replay_off; g_replay_off += 8;
                emit_expr(cg, s->expr);
                if (s->kind == STMT_BIND_S4) {
                    cg->need_s4_err_lbl = 1;
                    uint64_t m = emit_mark(cg);
                    ja_load_i64(&cg->a, 9, -7); ja_e(&cg->a, ja_cmp_r(0, 9)); ja_bcond(&cg->a, JA_LT, ".err_s4");
                    ja_load_i64(&cg->a, 9, 7);  ja_e(&cg->a, ja_cmp_r(0, 9)); ja_bcond(&cg->a, JA_GT, ".err_s4");
                    ops_since(cg, m);
                }
                uint64_t ms = emit_mark(cg);
                ja_add_imm_any(&cg->a, 9, 20, v->slot_off, 15);
                ja_e(&cg->a, ja_str_o(0, 9, 0));
                ops_since(cg, ms);
                break;
            }
            case STMT_STATE_I64: {
                VarInfo *v = add_var(prog, s->name, VAR_STATE, 0, s->line);
                v->slot_off = g_replay_off; g_replay_off += 8;
                emit_expr(cg, s->expr);
                uint64_t ms = emit_mark(cg);
                ja_add_imm_any(&cg->a, 9, 20, v->slot_off, 15);
                ja_e(&cg->a, ja_str_o(0, 9, 0));
                ops_since(cg, ms);
                break;
            }
            case STMT_UPDATE_STATE: {
                VarInfo *v = find_var(prog, s->name);
                emit_expr(cg, s->expr);
                uint64_t ms = emit_mark(cg);
                ja_add_imm_any(&cg->a, 9, 20, v->slot_off, 15);
                ja_e(&cg->a, ja_str_o(0, 9, 0));
                ops_since(cg, ms);
                break;
            }
            case STMT_BIND_VEC_LIT: {
                VarInfo *v = add_var(prog, s->name, VAR_VEC, 0, s->line);
                v->vec_len = s->vec_len; v->pad_len = (int)align16((uint64_t)s->vec_len);
                v->vec_is_const = 1;
                /* Preserve rodata offset computed in Pass 1: find via saved map */
                v->vec_data = (int8_t *)xcalloc((size_t)v->pad_len, 1);
                memcpy(v->vec_data, s->vec_data, (size_t)s->vec_len);
                break;
            }
            case STMT_BIND_VEC_FILE: {
                VarInfo *v = add_var(prog, s->name, VAR_VEC, 0, s->line);
                v->vec_len = s->vec_len; v->pad_len = (int)align16((uint64_t)s->vec_len);
                g_replay_off = align16(g_replay_off);
                v->slot_off = g_replay_off; g_replay_off += (uint64_t)v->pad_len;
                emit_file_unpack_s4(cg, s, v);
                break;
            }
            case STMT_BIND_CANVAS: {
                VarInfo *v = add_var(prog, s->name, VAR_CANVAS, 0, s->line);
                v->canvas_w = s->canvas_w; v->canvas_h = s->canvas_h;
                g_replay_off = align16(g_replay_off);
                v->slot_off = g_replay_off;
                uint64_t nbytes = (uint64_t)s->canvas_w * (uint64_t)s->canvas_h * 3ULL;
                g_replay_off += align16(nbytes);
                ka64_emit_zero_buf(&cg->a, v->slot_off, align16(nbytes), cg->label_seq++);
                break;
            }
            case STMT_CANVAS_PLOT:
                emit_canvas_plot(cg, s->name, s->plot_args);
                break;
            case STMT_CANVAS_LINE: {
                VarInfo *cv = find_var(prog, s->name);
                for (int k = 0; k < 7; k++) { emit_expr(cg, s->plot_args[k]); ja_e(&cg->a, ja_stp_pre(0, 31, 31, -16)); }
                /* top->bottom: b, g, r, y1, x1, y0, x0 */
                ja_e(&cg->a, ja_ldp_post(10, 31, 31, 16)); ja_e(&cg->a, ja_and_ff(10, 10)); ja_e(&cg->a, ja_lsl_i(7, 10, 16));
                ja_e(&cg->a, ja_ldp_post(10, 31, 31, 16)); ja_e(&cg->a, ja_and_ff(10, 10)); ja_e(&cg->a, ja_lsl_i(10, 10, 8)); ja_e(&cg->a, ja_orr_r(7, 7, 10));
                ja_e(&cg->a, ja_ldp_post(10, 31, 31, 16)); ja_e(&cg->a, ja_and_ff(10, 10)); ja_e(&cg->a, ja_orr_r(7, 7, 10));
                ja_e(&cg->a, ja_ldp_post(6, 31, 31, 16));
                ja_e(&cg->a, ja_ldp_post(5, 31, 31, 16));
                ja_e(&cg->a, ja_ldp_post(4, 31, 31, 16));
                ja_e(&cg->a, ja_ldp_post(3, 31, 31, 16));
                ja_add_imm_any(&cg->a, 0, 20, cv->slot_off, 15);
                ja_load_u64(&cg->a, 1, (uint64_t)cv->canvas_w);
                ja_load_u64(&cg->a, 2, (uint64_t)cv->canvas_h);
                ja_bl(&cg->a, ".k_draw_line");
                break;
            }
            case STMT_CANVAS_TEXT: {
                VarInfo *cv = find_var(prog, s->name);
                size_t sro = ja_ro_append(&cg->a, s->str, s->str_len, 1);
                for (int k = 0; k < 5; k++) { emit_expr(cg, s->plot_args[k]); ja_e(&cg->a, ja_stp_pre(0, 31, 31, -16)); }
                ja_e(&cg->a, ja_ldp_post(10, 31, 31, 16)); ja_e(&cg->a, ja_and_ff(10, 10)); ja_e(&cg->a, ja_lsl_i(7, 10, 16));
                ja_e(&cg->a, ja_ldp_post(10, 31, 31, 16)); ja_e(&cg->a, ja_and_ff(10, 10)); ja_e(&cg->a, ja_lsl_i(10, 10, 8)); ja_e(&cg->a, ja_orr_r(7, 7, 10));
                ja_e(&cg->a, ja_ldp_post(10, 31, 31, 16)); ja_e(&cg->a, ja_and_ff(10, 10)); ja_e(&cg->a, ja_orr_r(7, 7, 10));
                ja_e(&cg->a, ja_ldp_post(4, 31, 31, 16));
                ja_e(&cg->a, ja_ldp_post(3, 31, 31, 16));
                ja_add_imm_any(&cg->a, 0, 20, cv->slot_off, 15);
                ja_load_u64(&cg->a, 1, (uint64_t)cv->canvas_w);
                ja_load_u64(&cg->a, 2, (uint64_t)cv->canvas_h);
                ja_add_imm_any(&cg->a, 5, 19, (uint64_t)sro, 15);
                ja_load_u64(&cg->a, 6, (uint64_t)s->str_len);
                ja_bl(&cg->a, ".k_draw_text");
                break;
            }
            case STMT_CANVAS_DUMP:
                emit_canvas_dump(cg, s);
                break;
            case STMT_READ_STDIN: {
                VarInfo *v = add_var(prog, s->name, s->is_s4_target ? VAR_S4 : VAR_I64, 0, s->line);
                v->slot_off = g_replay_off; g_replay_off += 8;
                emit_read_stdin_i64(cg);
                if (s->is_s4_target) {
                    cg->need_s4_err_lbl = 1;
                    uint64_t m = emit_mark(cg);
                    ja_load_i64(&cg->a, 9, -7); ja_e(&cg->a, ja_cmp_r(0, 9)); ja_bcond(&cg->a, JA_LT, ".err_s4");
                    ja_load_i64(&cg->a, 9, 7);  ja_e(&cg->a, ja_cmp_r(0, 9)); ja_bcond(&cg->a, JA_GT, ".err_s4");
                    ops_since(cg, m);
                }
                uint64_t ms = emit_mark(cg);
                ja_add_imm_any(&cg->a, 9, 20, v->slot_off, 15);
                ja_e(&cg->a, ja_str_o(0, 9, 0));
                ops_since(cg, ms);
                break;
            }
            case STMT_OUT_STR:
                cg_add_out(cg, s->chan, (uint64_t)s->str_len);
                emit_write_ro_str(cg, s->chan, s->str, s->str_len);
                break;
            case STMT_OUT_EXPR:
                if (s->expr->kind == EXPR_STR_LIT) {
                    cg_add_out(cg, s->chan, (uint64_t)s->expr->str_len);
                    emit_write_ro_str(cg, s->chan, s->expr->str, s->expr->str_len);
                } else if (s->expr->kind == EXPR_HTML_ESC && s->expr->lhs->kind == EXPR_STR_LIT) {
                    size_t olen = 0;
                    char *esc = ka_html_escape(s->expr->lhs->str, s->expr->lhs->str_len, &olen);
                    cg_add_out(cg, s->chan, (uint64_t)olen);
                    emit_write_ro_str(cg, s->chan, esc, olen);
                    free(esc);
                } else if (s->expr->kind == EXPR_VAR && find_var(prog, s->expr->name) && find_var(prog, s->expr->name)->kind == VAR_STR) {
                    VarInfo *sv = find_var(prog, s->expr->name);
                    cg_add_out(cg, s->chan, (uint64_t)sv->str_len);
                    emit_write_ro_str(cg, s->chan, sv->str_val, sv->str_len);
                } else if (expr_is_float_cg(cg, s->expr)) {
                    cg->need_f64_print_fn = 1;
                    cg_add_out(cg, s->chan, 32ULL);
                    emit_expr(cg, s->expr);
                    ja_e(&cg->a, ka64_fmov_d_x(0, 0));
                    ja_load_u64(&cg->a, 0, (uint64_t)s->chan);
                    ja_add_imm_any(&cg->a, 1, 20, cg->print_scratch_off, 15);
                    ja_bl(&cg->a, ".k_print_f64");
                } else if (s->expr->is_const && !cg->no_fold) {
                    char buf[32];
                    size_t blen = fmt_i64_len(s->expr->cval, buf);
                    cg_add_out(cg, s->chan, (uint64_t)blen);
                    emit_write_ro_str(cg, s->chan, buf, blen);
                } else {
                    cg_add_out(cg, s->chan, 21ULL);
                    emit_expr(cg, s->expr);
                    emit_print_x0(cg, s->chan);
                }
                break;
            case STMT_MATCH_STMT:
            case STMT_MATCH_OUT_STR: {
                int is_trail = (s->kind == STMT_MATCH_OUT_STR);
                if (s->expr->is_const && !cg->no_fold) {
                    int idx = (s->expr->cval < 0) ? 0 : (s->expr->cval == 0 ? 1 : 2);
                    MatchArm *arm = &s->arms[idx];
                    if (arm->is_skip) break;
                    int chan = is_trail ? s->chan : arm->chan;
                    if (arm->is_str) {
                        cg_add_out(cg, chan, (uint64_t)arm->str_len);
                        emit_write_ro_str(cg, chan, arm->str, arm->str_len);
                    } else if (arm->is_plot) {
                        emit_canvas_plot(cg, arm->target, arm->plot_args);
                    } else if (arm->is_update) {
                        VarInfo *sv = find_var(prog, arm->target);
                        emit_expr(cg, arm->expr);
                        uint64_t ms = emit_mark(cg);
                        ja_add_imm_any(&cg->a, 9, 20, sv->slot_off, 15);
                        ja_e(&cg->a, ja_str_o(0, 9, 0));
                        ops_since(cg, ms);
                    } else if (arm->expr->is_const && !cg->no_fold) {
                        char buf[32]; size_t blen = fmt_i64_len(arm->expr->cval, buf);
                        cg_add_out(cg, chan, (uint64_t)blen);
                        emit_write_ro_str(cg, chan, buf, blen);
                    } else {
                        cg_add_out(cg, chan, 21ULL);
                        emit_expr(cg, arm->expr);
                        emit_print_x0(cg, chan);
                    }
                    break;
                }
                int id = cg->label_seq++;
                char l_neg[32], l_zero[32], l_pos[32], l_end[32];
                snprintf(l_neg, sizeof(l_neg), ".m_n_%d", id);
                snprintf(l_zero, sizeof(l_zero), ".m_z_%d", id);
                snprintf(l_pos, sizeof(l_pos), ".m_p_%d", id);
                snprintf(l_end, sizeof(l_end), ".m_e_%d", id);

                emit_expr(cg, s->expr);
                uint64_t md = emit_mark(cg);
                ja_e(&cg->a, ja_cmp_i(0, 0));
                ja_bcond(&cg->a, JA_LT, l_neg);
                ja_bcond(&cg->a, JA_EQ, l_zero);
                ja_b(&cg->a, l_pos);
                ops_since(cg, md);

                uint64_t base_ops = cg->ops_cur;
                uint64_t arm_ops[3] = {0, 0, 0};
                uint64_t max_add[3] = {0, 0, 0};
                const char *lbls[3] = {l_neg, l_zero, l_pos};
                for (int j = 0; j < 3; j++) {
                    cg->ops_cur = base_ops;
                    ja_label(&cg->a, lbls[j]);
                    MatchArm *arm = &s->arms[j];
                    if (!arm->is_skip) {
                        int chan = is_trail ? s->chan : arm->chan;
                        if (arm->is_str) {
                            if (arm->str_len > max_add[chan]) max_add[chan] = (uint64_t)arm->str_len;
                            emit_write_ro_str(cg, chan, arm->str, arm->str_len);
                        } else if (arm->is_plot) {
                            emit_canvas_plot(cg, arm->target, arm->plot_args);
                        } else if (arm->is_update) {
                            VarInfo *sv = find_var(prog, arm->target);
                            emit_expr(cg, arm->expr);
                            uint64_t ms = emit_mark(cg);
                            ja_add_imm_any(&cg->a, 9, 20, sv->slot_off, 15);
                            ja_e(&cg->a, ja_str_o(0, 9, 0));
                            ops_since(cg, ms);
                        } else if (arm->expr->is_const && !cg->no_fold) {
                            char buf[32]; size_t blen = fmt_i64_len(arm->expr->cval, buf);
                            if (blen > max_add[chan]) max_add[chan] = (uint64_t)blen;
                            emit_write_ro_str(cg, chan, buf, blen);
                        } else {
                            if (21ULL > max_add[chan]) max_add[chan] = 21ULL;
                            emit_expr(cg, arm->expr);
                            emit_print_x0(cg, chan);
                        }
                    }
                    if (j < 2) { uint64_t mb = emit_mark(cg); ja_b(&cg->a, l_end); ops_since(cg, mb); }
                    arm_ops[j] = cg->ops_cur;
                }
                ja_label(&cg->a, l_end);
                uint64_t best = arm_ops[0];
                if (arm_ops[1] > best) best = arm_ops[1];
                if (arm_ops[2] > best) best = arm_ops[2];
                cg->ops_cur = best;
                cg->max_out[1] += max_add[1];
                cg->max_out[2] += max_add[2];
                break;
            }
            case STMT_LOOP:
            case STMT_TICK: {
                /* Wave 1 fusion: collapse invariant dot-product accumulation loops into 1 pool barrier! */
                if (s->kind == STMT_LOOP && !cg->no_fold && cg->prog->cap.has_cpu && cg->prog->cap.max_cpu > 1) {
                    const char *fan = NULL, *fbn = NULL, *accn = NULL;
                    if (kopt_match_dot_accum_loop(s, &fan, &fbn, &accn)) {
                        VarInfo *va = find_var(cg->prog, fan);
                        VarInfo *vb = find_var(cg->prog, fbn);
                        VarInfo *vacc = find_var(cg->prog, accn);
                        int pmin = cg->pool_min > 0 ? cg->pool_min : K_DEFAULT_POOL_MIN;
                        if (va && vb && vacc && va->kind == VAR_VEC && vb->kind == VAR_VEC &&
                            vacc->kind == VAR_STATE && va->vec_len >= pmin && va->vec_len == vb->vec_len) {
                            if (va->vec_is_const) { cg->need_ro_base = 1; ja_add_imm_any(&cg->a, 1, 19, (uint64_t)va->vec_ro_off, 15); }
                            else ja_add_imm_any(&cg->a, 1, 20, va->slot_off, 15);
                            if (vb->vec_is_const) { cg->need_ro_base = 1; ja_add_imm_any(&cg->a, 2, 19, (uint64_t)vb->vec_ro_off, 15); }
                            else ja_add_imm_any(&cg->a, 2, 20, vb->slot_off, 15);
                            ja_add_imm_any(&cg->a, 9, 20, cg->pool_ptr_off, 15);
                            ja_e(&cg->a, ja_ldr_o(0, 9, 0));
                            ja_load_u64(&cg->a, 3, (uint64_t)va->vec_len);
                            ja_load_u64(&cg->a, 4, (uint64_t)s->loop_n);
                            ja_bl(&cg->a, ".k_pool_dot_rep");
                            ja_add_imm_any(&cg->a, 9, 20, vacc->slot_off, 15);
                            ja_e(&cg->a, ja_ldr_o(10, 9, 0));
                            ja_e(&cg->a, ja_add_r(10, 10, 0));
                            ja_e(&cg->a, ja_str_o(10, 9, 0));
                            cg->sdot_insns += 4;
                            cg->loops_count++;
                            cg->ops_cur += (uint64_t)va->vec_len * 2ULL * (uint64_t)s->loop_n;
                            break;
                        }
                    }
                }
                VarInfo *lv = add_var(prog, s->loop_var, VAR_I64, 0, s->line);
                lv->slot_off = g_replay_off; g_replay_off += 8;
                int id = cg->label_seq++;
                char l_hd[32], l_end[32];
                snprintf(l_hd, sizeof(l_hd), ".lp_h_%d", id);
                snprintf(l_end, sizeof(l_end), ".lp_e_%d", id);

                uint64_t m0 = emit_mark(cg);
                ja_add_imm_any(&cg->a, 9, 20, lv->slot_off, 15);
                ja_e(&cg->a, ja_str_o(31, 9, 0)); /* i = 0 */
                ops_since(cg, m0);

                uint64_t before_lp = cg->ops_cur;
                ja_label(&cg->a, l_hd);
                uint64_t mc = emit_mark(cg);
                ja_add_imm_any(&cg->a, 9, 20, lv->slot_off, 15);
                ja_e(&cg->a, ja_ldr_o(10, 9, 0));
                ja_load_u64(&cg->a, 11, (uint64_t)s->loop_n);
                ja_e(&cg->a, ja_cmp_r(10, 11));
                ja_bcond(&cg->a, JA_GE, l_end);
                ops_since(cg, mc);

                if (cg->loop_depth >= 32) k_die(s->line, "loop nesting too deep");
                snprintf(cg->loop_end_stack[cg->loop_depth], sizeof(cg->loop_end_stack[0]), "%s", l_end);
                cg->loop_depth++;
                emit_stmts(prog, cg, s->body, s->n_body, 1);
                cg->loop_depth--;

                uint64_t mi = emit_mark(cg);
                ja_add_imm_any(&cg->a, 9, 20, lv->slot_off, 15);
                ja_e(&cg->a, ja_ldr_o(10, 9, 0));
                ja_e(&cg->a, ja_add_i(10, 10, 1));
                ja_e(&cg->a, ja_str_o(10, 9, 0));
                ja_b(&cg->a, l_hd);
                ops_since(cg, mi);
                ja_label(&cg->a, l_end);

                uint64_t iter_ops = cg->ops_cur - before_lp;
                cg->ops_cur = before_lp + iter_ops * (uint64_t)s->loop_n;
                break;
            }
            case STMT_WHEN: {
                int id = cg->label_seq++;
                char l_end[32];
                snprintf(l_end, sizeof(l_end), ".wh_e_%d", id);
                emit_expr(cg, s->expr);
                ja_e(&cg->a, ja_cmp_i(0, 0));
                ja_bcond(&cg->a, JA_LE, l_end);
                uint64_t before_w = cg->ops_cur;
                emit_stmts(prog, cg, s->body, s->n_body, 1);
                cg->ops_cur = before_w + (cg->ops_cur - before_w);
                ja_label(&cg->a, l_end);
                break;
            }
            case STMT_BREAK: {
                if (cg->loop_depth <= 0) k_die(s->line, "'break' outside of loop");
                ja_b(&cg->a, cg->loop_end_stack[cg->loop_depth - 1]);
                break;
            }
            case STMT_FRAME: {
                uint64_t save_off = g_replay_off;
                emit_stmts(prog, cg, s->body, s->n_body, 1);
                g_replay_off = save_off; /* deterministic O(1) arena rewind */
                break;
            }
            case STMT_BIND_INT_TYPED: {
                VarKind vk = (s->int_type_tag == 1) ? VAR_U8 : (s->int_type_tag == 2 ? VAR_I32 : VAR_U64);
                VarInfo *v = add_var(prog, s->name, vk, 0, s->line);
                if (!is_loop_body && s->expr->is_const && !cg->no_fold) {
                    v->is_const = 1; v->cval = s->expr->cval; break;
                }
                v->slot_off = g_replay_off; g_replay_off += 8;
                emit_expr(cg, s->expr);
                if (s->int_type_tag == 1) {
                    cg->need_range_err_lbl = 1;
                    ja_load_u64(&cg->a, 9, 0); ja_e(&cg->a, ja_cmp_r(0, 9)); ja_bcond(&cg->a, JA_LT, ".err_range");
                    ja_load_u64(&cg->a, 9, 255); ja_e(&cg->a, ja_cmp_r(0, 9)); ja_bcond(&cg->a, JA_GT, ".err_range");
                }
                ja_add_imm_any(&cg->a, 9, 20, v->slot_off, 15);
                ja_e(&cg->a, ja_str_o(0, 9, 0));
                break;
            }
            case STMT_BIND_F64: {
                VarInfo *v = add_var(prog, s->name, VAR_F64, 0, s->line);
                v->slot_off = g_replay_off; g_replay_off += 8;
                emit_expr(cg, s->expr);
                if (!expr_is_float_cg(cg, s->expr)) {
                    ja_e(&cg->a, ka64_scvtf_d_x(0, 0));
                    ja_e(&cg->a, ka64_fmov_x_d(0, 0));
                }
                ja_add_imm_any(&cg->a, 9, 20, v->slot_off, 15);
                ja_e(&cg->a, ja_str_o(0, 9, 0));
                break;
            }
            case STMT_BIND_STR: {
                VarInfo *v = add_var(prog, s->name, VAR_STR, 0, s->line);
                size_t olen = s->str_len;
                char *esc = s->is_html_esc ? ka_html_escape(s->str, s->str_len, &olen) : NULL;
                v->str_val = esc ? esc : (char *)xcalloc(olen + 1, 1);
                if (!esc) memcpy(v->str_val, s->str, olen);
                v->str_len = olen;
                break;
            }
            case STMT_BIND_AUDIO: {
                VarInfo *v = add_var(prog, s->name, VAR_AUDIO, 0, s->line);
                v->audio_len = s->vec_len;
                g_replay_off = align16(g_replay_off);
                v->slot_off = g_replay_off; g_replay_off += align16((uint64_t)s->vec_len * 2ULL);
                break;
            }
            case STMT_AUDIO_SET: {
                VarInfo *av = find_var(prog, s->name);
                emit_expr(cg, s->plot_args[0]);
                ja_e(&cg->a, ja_stp_pre(0, 31, 31, -16));
                emit_expr(cg, s->plot_args[1]);
                ja_e(&cg->a, ja_ldp_post(9, 31, 31, 16));
                /* Clamp idx to [0, len-1] and store s16 */
                ja_load_u64(&cg->a, 10, 0); ja_e(&cg->a, ja_cmp_i(9, 0)); ja_e(&cg->a, k_csel(9, 10, 9, JA_LT));
                ja_load_u64(&cg->a, 10, (uint64_t)(av->audio_len - 1)); ja_e(&cg->a, ja_cmp_r(9, 10)); ja_e(&cg->a, k_csel(9, 10, 9, JA_GT));
                ja_load_i64(&cg->a, 10, -32767); ja_e(&cg->a, ja_cmp_r(0, 10)); ja_e(&cg->a, k_csel(0, 10, 0, JA_LT));
                ja_load_i64(&cg->a, 10, 32767); ja_e(&cg->a, ja_cmp_r(0, 10)); ja_e(&cg->a, k_csel(0, 10, 0, JA_GT));
                ja_add_imm_any(&cg->a, 10, 20, av->slot_off, 15);
                ja_e(&cg->a, ka64_strh_lsl1(0, 10, 9));
                break;
            }
            case STMT_AUDIO_DUMP: {
                VarInfo *av = find_var(prog, s->name);
                uint8_t whdr[44];
                ka_wav_header(whdr, (uint32_t)av->audio_len);
                size_t hdr_ro = ja_ro_append(&cg->a, whdr, 44, 4);
                size_t path_ro = ja_ro_cstr(&cg->a, s->out_path);
                cg->need_file_err_lbl = 1;
                ja_load_i64(&cg->a, 0, -100);
                ja_add_imm_any(&cg->a, 1, 19, (uint64_t)path_ro, 15);
                ja_load_u64(&cg->a, 2, 01101ULL); ja_load_u64(&cg->a, 3, 0644ULL);
                ja_load_u64(&cg->a, 8, 56); ja_e(&cg->a, JA_SVC);
                ja_e(&cg->a, ja_cmp_i(0, 0)); ja_bcond(&cg->a, JA_LT, ".err_file");
                ja_e(&cg->a, ja_mov(21, 0));
                ja_add_imm_any(&cg->a, 1, 19, (uint64_t)hdr_ro, 15);
                ja_load_u64(&cg->a, 2, 44); ja_load_u64(&cg->a, 8, 64); ja_e(&cg->a, JA_SVC);
                ja_e(&cg->a, ja_mov(0, 21));
                ja_add_imm_any(&cg->a, 1, 20, av->slot_off, 15);
                ja_load_u64(&cg->a, 2, (uint64_t)av->audio_len * 2ULL);
                ja_load_u64(&cg->a, 8, 64); ja_e(&cg->a, JA_SVC);
                ja_e(&cg->a, ja_mov(0, 21)); ja_load_u64(&cg->a, 8, 57); ja_e(&cg->a, JA_SVC);
                break;
            }
            case STMT_BIND_BYTES: {
                VarInfo *v = add_var(prog, s->name, VAR_BYTES, 0, s->line);
                v->bytes_len = s->vec_len;
                g_replay_off = align16(g_replay_off);
                v->slot_off = g_replay_off;
                uint64_t pad_b = align16((uint64_t)s->vec_len);
                g_replay_off += pad_b;
                ka64_emit_zero_buf(&cg->a, v->slot_off, pad_b, cg->label_seq++);
                break;
            }
            case STMT_BYTES_PREAD: {
                /* Zero-copy chunked streaming read via AArch64 SYS_pread64(67)! */
                VarInfo *bv = find_var(prog, s->name);
                size_t pro = ja_ro_cstr(&cg->a, s->out_path);
                cg->need_file_err_lbl = 1;
                if (s->idx_expr) emit_expr(cg, s->idx_expr); else ja_load_u64(&cg->a, 0, 0);
                ja_e(&cg->a, ja_stp_pre(0, 31, 31, -16));
                if (s->expr) emit_expr(cg, s->expr); else ja_load_u64(&cg->a, 0, (uint64_t)bv->bytes_len);
                if (g_strict_bounds) {
                    cg->need_oob_err_lbl = 1;
                    ja_load_u64(&cg->a, 9, (uint64_t)bv->bytes_len);
                    ja_e(&cg->a, ja_cmp_r(0, 9));
                    ja_bcond(&cg->a, JA_HI, ".err_oob");
                } else {
                    ja_load_u64(&cg->a, 9, (uint64_t)bv->bytes_len);
                    ja_e(&cg->a, ja_cmp_r(0, 9)); ja_e(&cg->a, k_csel(0, 9, 0, JA_GT));
                    ja_load_u64(&cg->a, 9, 0);
                    ja_e(&cg->a, ja_cmp_i(0, 0)); ja_e(&cg->a, k_csel(0, 9, 0, JA_LT));
                }
                ja_e(&cg->a, ja_mov(22, 0)); /* len */
                ja_e(&cg->a, ja_ldp_post(23, 31, 31, 16)); /* file offset */
                ja_load_i64(&cg->a, 0, -100);
                ja_add_imm_any(&cg->a, 1, 19, (uint64_t)pro, 15);
                ja_load_u64(&cg->a, 2, 0); ja_load_u64(&cg->a, 3, 0);
                ja_load_u64(&cg->a, 8, 56); ja_e(&cg->a, JA_SVC);
                ja_e(&cg->a, ja_cmp_i(0, 0)); ja_bcond(&cg->a, JA_LT, ".err_file");
                ja_e(&cg->a, ja_mov(21, 0));
                ja_add_imm_any(&cg->a, 1, 20, bv->slot_off, 15);
                ja_e(&cg->a, ja_mov(2, 22));
                ja_e(&cg->a, ja_mov(3, 23));
                ja_load_u64(&cg->a, 8, 67); ja_e(&cg->a, JA_SVC); /* SYS_pread64 */
                ja_e(&cg->a, ja_mov(0, 21)); ja_load_u64(&cg->a, 8, 57); ja_e(&cg->a, JA_SVC);
                break;
            }
            case STMT_HTTP_GET: {
                VarInfo *bv = find_var(prog, s->name);
                g_replay_off = align16(g_replay_off);
                uint64_t tmp_off = g_replay_off; g_replay_off += 4096;
                cg->need_file_err_lbl = 1;
                ka64_emit_http_get(&cg->a, s, bv->slot_off, (uint64_t)bv->bytes_len, tmp_off, cg->label_seq++);
                break;
            }
            case STMT_BYTES_LOAD_FILE: {
                VarInfo *v = add_var(prog, s->name, VAR_BYTES, 0, s->line);
                v->bytes_len = s->vec_len;
                g_replay_off = align16(g_replay_off);
                v->slot_off = g_replay_off; g_replay_off += align16((uint64_t)s->vec_len);
                cg->need_file_err_lbl = 1;
                ja_load_i64(&cg->a, 0, -100);
                ja_add_imm_any(&cg->a, 1, 19, (uint64_t)cg->file_path_ro_off, 15);
                ja_load_u64(&cg->a, 2, 0); ja_load_u64(&cg->a, 3, 0);
                ja_load_u64(&cg->a, 8, 56); ja_e(&cg->a, JA_SVC);
                ja_e(&cg->a, ja_cmp_i(0, 0)); ja_bcond(&cg->a, JA_LT, ".err_file");
                ja_e(&cg->a, ja_mov(21, 0));
                ja_add_imm_any(&cg->a, 1, 20, v->slot_off, 15);
                ja_load_u64(&cg->a, 2, (uint64_t)s->vec_len);
                ja_load_u64(&cg->a, 8, 63); ja_e(&cg->a, JA_SVC);
                ja_e(&cg->a, ja_mov(0, 21)); ja_load_u64(&cg->a, 8, 57); ja_e(&cg->a, JA_SVC);
                break;
            }
            case STMT_BYTES_SET: {
                VarInfo *bv = find_var(prog, s->name);
                emit_expr(cg, s->plot_args[0]);
                ja_e(&cg->a, ja_stp_pre(0, 31, 31, -16));
                emit_expr(cg, s->plot_args[1]);
                ja_e(&cg->a, ja_ldp_post(9, 31, 31, 16));
                if (g_strict_bounds) {
                    cg->need_oob_err_lbl = 1;
                    ja_e(&cg->a, ja_cmp_i(9, 0)); ja_bcond(&cg->a, JA_LT, ".err_oob");
                    ja_load_u64(&cg->a, 10, (uint64_t)bv->bytes_len); ja_e(&cg->a, ja_cmp_r(9, 10)); ja_bcond(&cg->a, JA_GE, ".err_oob");
                } else {
                    ja_load_u64(&cg->a, 10, 0); ja_e(&cg->a, ja_cmp_i(9, 0)); ja_e(&cg->a, k_csel(9, 10, 9, JA_LT));
                    ja_load_u64(&cg->a, 10, (uint64_t)(bv->bytes_len - 1)); ja_e(&cg->a, ja_cmp_r(9, 10)); ja_e(&cg->a, k_csel(9, 10, 9, JA_GT));
                }
                ja_add_imm_any(&cg->a, 10, 20, bv->slot_off, 15);
                ja_e(&cg->a, ja_strb_r(0, 10, 9));
                break;
            }
            case STMT_B_SET32: {
                VarInfo *bv = find_var(prog, s->name);
                emit_expr(cg, s->plot_args[0]);
                ja_e(&cg->a, ja_stp_pre(0, 31, 31, -16));
                emit_expr(cg, s->plot_args[1]);
                ja_e(&cg->a, ja_ldp_post(9, 31, 31, 16));
                cg->need_oob_err_lbl = 1;
                ja_e(&cg->a, ja_cmp_i(9, 0)); ja_bcond(&cg->a, JA_LT, ".err_oob");
                ja_load_u64(&cg->a, 10, (uint64_t)(bv->bytes_len - 4)); ja_e(&cg->a, ja_cmp_r(9, 10)); ja_bcond(&cg->a, JA_GT, ".err_oob");
                ja_add_imm_any(&cg->a, 10, 20, bv->slot_off, 15);
                ja_e(&cg->a, ja_str_w_r(0, 10, 9));
                break;
            }
            case STMT_QUANT_G64: {
                cg->need_v19_quant_fn = 1;
                VarInfo *vx = find_var(prog, s->arg_names[0]);
                VarInfo *vxq = find_var(prog, s->arg_names[1]);
                VarInfo *vxsc = find_var(prog, s->arg_names[2]);
                ja_add_imm_any(&cg->a, 0, 20, vx->slot_off, 15);
                ja_add_imm_any(&cg->a, 1, 20, vxq->slot_off, 15);
                ja_add_imm_any(&cg->a, 2, 20, vxsc->slot_off, 15);
                ja_load_u64(&cg->a, 3, (uint64_t)s->plot_args[0]->cval);
                ja_load_u64(&cg->a, 4, (uint64_t)s->plot_args[1]->cval);
                ja_bl(&cg->a, ".kv19_quant_g64");
                break;
            }
            case STMT_LIN_P8_G64: {
                cg->need_v19_lin_fn = 1;
                cg->sdot_insns += 16;
                VarInfo *vw = find_var(prog, s->arg_names[0]);
                VarInfo *vws = find_var(prog, s->arg_names[1]);
                VarInfo *vxq = find_var(prog, s->arg_names[2]);
                VarInfo *vxsc = find_var(prog, s->arg_names[3]);
                VarInfo *vy = find_var(prog, s->arg_names[4]);
                ja_add_imm_any(&cg->a, 0, 20, vw->slot_off, 15);
                ja_add_imm_any(&cg->a, 1, 20, vws->slot_off, 15);
                ja_add_imm_any(&cg->a, 2, 20, vxq->slot_off, 15);
                ja_add_imm_any(&cg->a, 3, 20, vxsc->slot_off, 15);
                ja_add_imm_any(&cg->a, 4, 20, vy->slot_off, 15);
                ja_load_u64(&cg->a, 5, (uint64_t)s->plot_args[0]->cval);
                ja_load_u64(&cg->a, 6, (uint64_t)s->plot_args[1]->cval);
                ja_load_u64(&cg->a, 7, (uint64_t)s->plot_args[2]->cval);
                ja_load_u64(&cg->a, 8, (uint64_t)s->plot_args[3]->cval);
                ja_bl(&cg->a, ".kv19_lin_p8_g64");
                break;
            }
            case STMT_BYTES_DUMP: {
                VarInfo *bv = find_var(prog, s->name);
                size_t path_ro = ja_ro_cstr(&cg->a, s->out_path);
                cg->need_file_err_lbl = 1;
                if (s->idx_expr) emit_expr(cg, s->idx_expr);
                else ja_load_u64(&cg->a, 0, (uint64_t)bv->bytes_len);
                if (g_strict_bounds) {
                    cg->need_oob_err_lbl = 1;
                    ja_load_u64(&cg->a, 9, (uint64_t)bv->bytes_len);
                    ja_e(&cg->a, ja_cmp_r(0, 9));
                    ja_bcond(&cg->a, JA_HI, ".err_oob");
                } else {
                    /* clamp length to [0, bytes_len] */
                    ja_load_u64(&cg->a, 9, 0); ja_e(&cg->a, ja_cmp_i(0, 0)); ja_e(&cg->a, k_csel(0, 9, 0, JA_LT));
                    ja_load_u64(&cg->a, 9, (uint64_t)bv->bytes_len); ja_e(&cg->a, ja_cmp_r(0, 9)); ja_e(&cg->a, k_csel(0, 9, 0, JA_GT));
                }
                ja_e(&cg->a, ja_mov(22, 0));
                ja_load_i64(&cg->a, 0, -100);
                ja_add_imm_any(&cg->a, 1, 19, (uint64_t)path_ro, 15);
                ja_load_u64(&cg->a, 2, 01101ULL); ja_load_u64(&cg->a, 3, 0755ULL);
                ja_load_u64(&cg->a, 8, 56); ja_e(&cg->a, JA_SVC);
                ja_e(&cg->a, ja_cmp_i(0, 0)); ja_bcond(&cg->a, JA_LT, ".err_file");
                ja_e(&cg->a, ja_mov(21, 0));
                ja_add_imm_any(&cg->a, 1, 20, bv->slot_off, 15);
                ja_e(&cg->a, ja_mov(2, 22));
                ja_load_u64(&cg->a, 8, 64); ja_e(&cg->a, JA_SVC);
                ja_e(&cg->a, ja_mov(0, 21)); ja_load_u64(&cg->a, 8, 57); ja_e(&cg->a, JA_SVC);
                break;
            }
            case STMT_BIND_TABLE: {
                VarInfo *v = add_var(prog, s->name, VAR_TABLE, 0, s->line);
                v->table_rows = s->table_rows; v->n_table_cols = s->n_table_cols;
                for (int c = 0; c < s->n_table_cols; c++) {
                    v->table_cols[c] = s->table_cols[c];
                    g_replay_off = align16(g_replay_off);
                    v->table_col_off[c] = g_replay_off;
                    g_replay_off += align16((uint64_t)s->table_rows * 8ULL);
                }
                break;
            }
            case STMT_TABLE_SET: {
                VarInfo *tv = find_var(prog, s->name);
                int ci = 0;
                for (int c = 0; c < tv->n_table_cols; c++) if (strcmp(tv->table_cols[c].name, s->col_name) == 0) ci = c;
                emit_expr(cg, s->idx_expr);
                ja_e(&cg->a, ja_stp_pre(0, 31, 31, -16));
                emit_expr(cg, s->expr);
                ja_e(&cg->a, ja_ldp_post(9, 31, 31, 16));
                if (g_strict_bounds) {
                    cg->need_oob_err_lbl = 1;
                    ja_e(&cg->a, ja_cmp_i(9, 0)); ja_bcond(&cg->a, JA_LT, ".err_oob");
                    ja_load_u64(&cg->a, 10, (uint64_t)tv->table_rows); ja_e(&cg->a, ja_cmp_r(9, 10)); ja_bcond(&cg->a, JA_GE, ".err_oob");
                } else {
                    ja_load_u64(&cg->a, 10, 0); ja_e(&cg->a, ja_cmp_i(9, 0)); ja_e(&cg->a, k_csel(9, 10, 9, JA_LT));
                    ja_load_u64(&cg->a, 10, (uint64_t)(tv->table_rows - 1)); ja_e(&cg->a, ja_cmp_r(9, 10)); ja_e(&cg->a, k_csel(9, 10, 9, JA_GT));
                }
                ja_add_imm_any(&cg->a, 10, 20, tv->table_col_off[ci], 15);
                ja_e(&cg->a, ka64_str_x_lsl3(0, 10, 9));
                break;
            }
            case STMT_BIND_CELL: {
                VarInfo *v = add_var(prog, s->name, VAR_CELL, 0, s->line);
                v->cell_val_off = g_replay_off; g_replay_off += 8;
                v->cell_ver_off = g_replay_off; g_replay_off += 8;
                v->n_cell_deps = s->n_deps;
                for (int d = 0; d < s->n_deps; d++) strcpy(v->cell_deps[d], s->deps[d]);
                v->cell_expr = s->expr;
                /* Init cached version to impossible sentinel 0xDEADBEEF... so first read computes */
                ja_load_u64(&cg->a, 0, 0x9E3779B97F4A7C15ULL);
                ja_add_imm_any(&cg->a, 9, 20, v->cell_ver_off, 15);
                ja_e(&cg->a, ja_str_o(0, 9, 0));
                break;
            }
            case STMT_BIND_SHAPE: {
                VarInfo *v = add_var(prog, s->name, VAR_SHAPE, 0, s->line);
                v->shape_idx = s->shape_idx;
                g_replay_off = align16(g_replay_off);
                v->slot_off = g_replay_off; g_replay_off += 16;
                ja_load_u64(&cg->a, 9, (uint64_t)s->variant_tag);
                ja_add_imm_any(&cg->a, 10, 20, v->slot_off, 15);
                ja_e(&cg->a, ja_str_o(9, 10, 0));
                if (s->expr) {
                    emit_expr(cg, s->expr);
                    ja_add_imm_any(&cg->a, 10, 20, v->slot_off + 8, 15);
                    ja_e(&cg->a, ja_str_o(0, 10, 0));
                } else {
                    ja_load_u64(&cg->a, 9, 0);
                    ja_add_imm_any(&cg->a, 10, 20, v->slot_off + 8, 15);
                    ja_e(&cg->a, ja_str_o(9, 10, 0));
                }
                break;
            }
            case STMT_SHAPE_MATCH: {
                int id = cg->label_seq++;
                char l_end[32]; snprintf(l_end, sizeof(l_end), ".shm_e_%d", id);
                VarInfo *sv = find_var(prog, s->expr->name);
                ja_add_imm_any(&cg->a, 10, 20, sv->slot_off, 15);
                ja_e(&cg->a, ja_ldr_o(22, 10, 0)); /* tag */
                for (int a = 0; a < s->n_shape_arms; a++) {
                    ShapeArm *sa = &s->shape_arms[a];
                    char l_next[32]; snprintf(l_next, sizeof(l_next), ".shm_n_%d_%d", id, a);
                    ja_load_u64(&cg->a, 9, (uint64_t)sa->tag);
                    ja_e(&cg->a, ja_cmp_r(22, 9)); ja_bcond(&cg->a, JA_NE, l_next);
                    if (!sa->is_skip) {
                        if (sa->is_str) emit_write_ro_str(cg, sa->chan, sa->str, sa->str_len);
                        else {
                            int saved = prog->n_vars;
                            if (sa->bind_var[0]) {
                                if (prog->n_vars >= K_MAX_VARS) k_die(s->line, "too many variables");
                                VarInfo *bv = &prog->vars[prog->n_vars++];
                                memset(bv, 0, sizeof(*bv));
                                strcpy(bv->name, sa->bind_var);
                                bv->kind = VAR_I64;
                                bv->is_local = 0;
                                bv->slot_off = sv->slot_off + 8;
                            }
                            emit_expr(cg, sa->expr);
                            prog->n_vars = saved;
                            emit_print_x0(cg, sa->chan);
                        }
                    }
                    ja_b(&cg->a, l_end);
                    ja_label(&cg->a, l_next);
                }
                ja_label(&cg->a, l_end);
                break;
            }
            case STMT_SUBBAND_MATCH: {
                int id = cg->label_seq++;
                char l_end[32]; snprintf(l_end, sizeof(l_end), ".sb_e_%d", id);
                emit_expr(cg, s->expr);
                ja_e(&cg->a, ja_mov(22, 0));
                for (int a = 0; a < s->n_subbands; a++) {
                    char l_next[32]; snprintf(l_next, sizeof(l_next), ".sb_n_%d_%d", id, a);
                    ja_load_i64(&cg->a, 9, s->subbands[a].lo);
                    ja_e(&cg->a, ja_cmp_r(22, 9)); ja_bcond(&cg->a, JA_LT, l_next);
                    ja_load_i64(&cg->a, 9, s->subbands[a].hi);
                    ja_e(&cg->a, ja_cmp_r(22, 9)); ja_bcond(&cg->a, JA_GT, l_next);
                    if (!s->subbands[a].is_skip) {
                        if (s->subbands[a].is_str) emit_write_ro_str(cg, s->subbands[a].chan, s->subbands[a].str, s->subbands[a].str_len);
                        else { emit_expr(cg, s->subbands[a].expr); emit_print_x0(cg, s->subbands[a].chan); }
                    }
                    ja_b(&cg->a, l_end);
                    ja_label(&cg->a, l_next);
                }
                ja_label(&cg->a, l_end);
                break;
            }
            case STMT_SERVE_NET: {
                ka64_emit_serve_net(&cg->a, prog, s, cg->net_req_off, cg->net_one_off, cg->net_srv_off, cg->net_cnt_off, cg->label_seq++);
                break;
            }
        }
    }
    if (is_loop_body) {
        prog->n_vars = saved_vars;
    }
}

static void emit_rules(Program *prog, Codegen *cg) {
    for (int ri = 0; ri < prog->n_rules; ri++) {
        RuleDef *r = &prog->rules[ri];
        /* First pass inside rule: bind params + locals, verify recursion has range bound */
        int saved_nvars = prog->n_vars;
        uint64_t foff = 0;
        for (int i = 0; i < r->n_params; i++) {
            VarInfo *pv = add_var(prog, r->params[i].name, VAR_I64, 1, r->line);
            r->params[i].slot_off = foff;
            pv->slot_off = foff;
            foff += 8;
        }
        for (int i = 0; i < r->n_locals; i++) {
            Stmt *ls = &r->locals[i];
            check_expr(prog, ls->expr, cg->no_fold, ri);
            VarInfo *lv = add_var(prog, ls->name, VAR_I64, 1, ls->line);
            lv->slot_off = foff;
            foff += 8;
        }
        check_expr(prog, r->ret_expr, cg->no_fold, ri);
        r->frame_bytes = align16(foff);

        if (r->is_recursive) {
            int found_rng = 0;
            uint64_t span = 0;
            for (int i = 0; i < r->n_params; i++) {
                if (r->params[i].has_range) {
                    uint64_t d = (uint64_t)(r->params[i].hi - r->params[i].lo) + 2ULL;
                    if (!found_rng || d < span) { span = d; found_rng = 1; }
                }
            }
            if (!found_rng || span > 10000ULL) {
                k_die(r->line, "recursive rule '%s' requires a bounded range parameter (e.g. n: 0..20)", r->name);
            }
            r->max_depth = span;
        } else {
            r->max_depth = 1ULL;
        }

        /* Emit rule function body */
        uint64_t ops_save = cg->ops_cur;
        cg->ops_cur = 0;

        ja_label(&cg->a, r->label);
        uint64_t mp = emit_mark(cg);
        ja_e(&cg->a, ja_stp_pre(29, 30, 31, -16));
        if (r->frame_bytes > 0) {
            k_sub_sp_imm(&cg->a, r->frame_bytes);
            ja_e(&cg->a, ja_add_i(29, 31, 0));
        }
        for (int i = 0; i < r->n_params; i++) {
            ja_add_imm_any(&cg->a, 9, 29, r->params[i].slot_off, 15);
            ja_e(&cg->a, ja_str_o(i, 9, 0));
            if (r->params[i].has_range) {
                cg->need_range_err_lbl = 1;
                ja_load_i64(&cg->a, 10, r->params[i].lo);
                ja_e(&cg->a, ja_cmp_r(i, 10));
                ja_bcond(&cg->a, JA_LT, ".err_range");
                ja_load_i64(&cg->a, 10, r->params[i].hi);
                ja_e(&cg->a, ja_cmp_r(i, 10));
                ja_bcond(&cg->a, JA_GT, ".err_range");
            }
        }
        ops_since(cg, mp);

        for (int i = 0; i < r->n_locals; i++) {
            Stmt *ls = &r->locals[i];
            VarInfo *lv = find_var(prog, ls->name);
            emit_expr(cg, ls->expr);
            uint64_t ms = emit_mark(cg);
            ja_add_imm_any(&cg->a, 9, 29, lv->slot_off, 15);
            ja_e(&cg->a, ja_str_o(0, 9, 0));
            ops_since(cg, ms);
        }
        emit_expr(cg, r->ret_expr);
        uint64_t me = emit_mark(cg);
        if (r->frame_bytes > 0) k_add_sp_imm(&cg->a, r->frame_bytes);
        ja_e(&cg->a, ja_ldp_post(29, 30, 31, 16));
        ja_e(&cg->a, JA_RET);
        ops_since(cg, me);

        r->body_ops_once = cg->ops_cur;
        cg->ops_cur = ops_save;
        prog->n_vars = saved_nvars;
    }
}

static void compile_program(Program *prog, Codegen *cg, int no_fold) {
    memset(cg, 0, sizeof(*cg));
    ja_init(&cg->a);
    cg->prog = prog;
    cg->no_fold = no_fold;

    /* Record const vector rodata offsets before replay */
    size_t saved_ro_offsets[K_MAX_VARS];
    memset(saved_ro_offsets, 0, sizeof(saved_ro_offsets));

    /* Pass 1: prescan top-level stmts (and rules get emitted as cold functions after _start exit!) */
    g_v19_hwcap_used = 0;
    uint64_t arena_off = 0, max_file_chunk = 0;
    int need_print = 0, need_stdin = 0, need_fpath = 0;
    prescan_stmts(prog, cg, prog->stmts, prog->n_stmts, no_fold, &arena_off, &max_file_chunk, &need_print, &need_stdin, &need_fpath, 0);

    /* Save vec ro offsets + names cleanly so rodata emitted before vectors cannot skew lookups! */
    char saved_vec_names[K_MAX_VARS][64];
    int n_saved_vecs = 0;
    for (int i = 0; i < prog->n_vars; i++) {
        if (prog->vars[i].kind == VAR_VEC && prog->vars[i].vec_is_const && no_fold) {
            strcpy(saved_vec_names[n_saved_vecs], prog->vars[i].name);
            saved_ro_offsets[n_saved_vecs] = prog->vars[i].vec_ro_off;
            n_saved_vecs++;
        }
    }
    for (int i = 0; i < prog->n_vars; i++) { free(prog->vars[i].vec_data); prog->vars[i].vec_data = NULL; free(prog->vars[i].str_val); prog->vars[i].str_val = NULL; }
    prog->n_vars = 0;

    if (max_file_chunk > 0) {
        arena_off = align16(arena_off);
        cg->file_buf_off = arena_off;
        cg->file_buf_len = max_file_chunk;
        arena_off += align16(max_file_chunk);
    }
    if (need_print) {
        arena_off = align16(arena_off);
        cg->print_scratch_off = arena_off;
        arena_off += 64;
    }
    if (need_stdin) {
        arena_off = align16(arena_off);
        cg->stdin_scratch_off = arena_off;
        arena_off += 32;
    }
    if (prog->cap.has_cpu && prog->cap.max_cpu > 1) {
        arena_off = align16(arena_off);
        cg->pool_ptr_off = arena_off;
        arena_off += 16;
        cg->need_pool_fns = 1;
    }
    if (g_v19_hwcap_used) {
        arena_off = align16(arena_off);
        cg->kv19_hwcap_off = arena_off;
        arena_off += 16;
    }
    cg->pool_min = prog->cap.pool_min > 0 ? prog->cap.pool_min : K_DEFAULT_POOL_MIN;
    if (cg->max_arena_off > arena_off) arena_off = cg->max_arena_off;
    cg->arena_bytes = align16(arena_off);
    cg->use_mmap_arena = (cg->arena_bytes > K_MMAP_ARENA_THRESHOLD);

    if (need_fpath) {
        cg->file_path_ro_off = ja_ro_cstr(&cg->a, prog->cap.file_path);
        cg->need_ro_base = 1;
    }
    if (need_fpath && prog->cap.has_sha256) {
        cg->rt_sha256_enabled = 1;
        cg->sha_k_ro_off = ja_ro_append(&cg->a, JY_SHA_K, sizeof(JY_SHA_K), 4);
        cg->sha_exp_ro_off = ja_ro_append(&cg->a, prog->cap.exp_hash_words, sizeof(prog->cap.exp_hash_words), 4);
        cg->need_ro_base = 1;
        cg->need_file_err_lbl = 1;
        cg->need_sha_err_lbl = 1;
    }

    /* Jump over cold rules/helpers so r->body_ops_once is known before _start emits calls! */
    if (prog->n_rules > 0) {
        ja_b(&cg->a, ".jytron_start");
        emit_rules(prog, cg);
        ja_label(&cg->a, ".jytron_start");
    }

    /* Emit _start prologue */
    uint64_t m_pro = emit_mark(cg);
    int emit_ro = 1; /* always allow cold helpers (PNG/WAV/f64/net/sandbox) to emit rodata safely */
    ja_emit_ro_base(&cg->a, 19);
    if (cg->arena_bytes > 0) {
        if (cg->use_mmap_arena) {
            /* SYS_mmap(NULL, page_aligned_size, PROT_RW=3, MAP_PRIVATE|MAP_ANON=0x22, -1, 0) on AArch64 (222) */
            uint64_t msz = (cg->arena_bytes + 4095ULL) & ~4095ULL;
            ja_load_u64(&cg->a, 0, 0);
            ja_load_u64(&cg->a, 1, msz);
            ja_load_u64(&cg->a, 2, 3);
            ja_load_u64(&cg->a, 3, 0x22);
            ja_load_i64(&cg->a, 4, -1);
            ja_load_u64(&cg->a, 5, 0);
            ja_load_u64(&cg->a, 8, 222);
            ja_e(&cg->a, JA_SVC);
            ja_e(&cg->a, ja_cmp_i(0, 0)); ja_bcond(&cg->a, JA_LT, ".err_file");
            ja_e(&cg->a, ja_mov(20, 0));
            cg->need_file_err_lbl = 1;
        } else {
            k_sub_sp_imm(&cg->a, cg->arena_bytes);
            ja_e(&cg->a, ja_add_i(20, 31, 0));
        }
    }
    ops_since(cg, m_pro);

    /* Apply Linux [cap: sandbox] / cpu_sec (Landlock + RLIMIT_CPU + seccomp-bpf)! */
    if (prog->cap.has_sandbox || prog->cap.has_cpu_sec) {
        ka64_emit_sandbox(&cg->a, prog);
    }

    /* Initialize persistent clone/futex worker pool once at startup if [cap: cpu N] (N > 1) */
    if (cg->need_pool_fns) {
        ja_load_u64(&cg->a, 0, (uint64_t)prog->cap.max_cpu);
        ja_bl(&cg->a, ".k_pool_init");
        ja_add_imm_any(&cg->a, 9, 20, cg->pool_ptr_off, 15);
        ja_e(&cg->a, ja_str_o(0, 9, 0));
    }

    /* Runtime SHA-256 verification BEFORE any file data is consumed! */
    if (cg->rt_sha256_enabled) {
        uint64_t m = emit_mark(cg);
        ja_bl(&cg->a, ".jytron_sha256_verify");
        ops_since(cg, m);
        uint64_t blocks = ((uint64_t)prog->cap.file_size + 9ULL + 63ULL) / 64ULL;
        cg->ops_cur += blocks * 2600ULL;
    }

    /* Probe AT_HWCAP_ASIMDDP once at startup when v19 SDOT/lin kernels are used
     * (avoids ~1 ms/call /proc/self/auxv overhead on Android/Termux kernels). */
    if (g_v19_hwcap_used) {
        ka64_emit_probe_hwcap_sdot(&cg->a, 9, ".kv19_init_hw");
        ja_add_imm_any(&cg->a, 10, 20, cg->kv19_hwcap_off, 15);
        ja_e(&cg->a, ja_str_o(9, 10, 0));
    }

    g_replay_off = 0;

    /* Emit top-level statements, restoring exact vec_ro_off by name right after STMT_BIND_VEC_LIT */
    for (int i = 0; i < prog->n_stmts; i++) {
        emit_stmts(prog, cg, &prog->stmts[i], 1, 0);
        if (no_fold && prog->stmts[i].kind == STMT_BIND_VEC_LIT) {
            VarInfo *v = find_var(prog, prog->stmts[i].name);
            for (int k = 0; k < n_saved_vecs; k++) {
                if (strcmp(saved_vec_names[k], v->name) == 0) { v->vec_ro_off = saved_ro_offsets[k]; break; }
            }
        }
    }

    /* Exit(0) via exit_group (94) so futex worker threads terminate cleanly! */
    uint64_t me = emit_mark(cg);
    ja_load_u64(&cg->a, 0, 0);
    ja_load_u64(&cg->a, 8, 94);
    ja_e(&cg->a, JA_SVC);
    ops_since(cg, me);

    /* Cold runtime helpers */
    if (cg->rt_sha256_enabled) emit_sha256_verify_fn(cg);
    if (cg->need_f64_print_fn) {
        size_t minus_off = ja_ro_append(&cg->a, "-", 1, 1);
        ka64_emit_print_f64_fn(&cg->a, cg->print_scratch_off, minus_off);
    }
    if (cg->need_png_fn) ka64_emit_png_fn(&cg->a);
    if (cg->need_pool_fns) ka64_emit_futex_pool_fns(&cg->a, cg->pool_min);
    if (cg->need_trig_fn)  ka64_emit_trig_fns(&cg->a);
    if (cg->need_clock_fn) ka64_emit_clock_ns_fn(&cg->a);
    if (cg->need_nproc_fn) ka64_emit_nproc_fn(&cg->a);
    if (cg->need_line_fn)  ka64_emit_line_fn(&cg->a);
    if (cg->need_text_fn)  ka64_emit_text_fn(&cg->a);
    if (cg->need_find_byte_fn) ka64_emit_find_byte_fn(&cg->a);
    if (cg->need_json_int_fn)  ka64_emit_json_int_fn(&cg->a);
    if (cg->need_v19_sdot_fn)  kv19_emit_sdot_i8_fn(&cg->a, cg->kv19_hwcap_off);
    if (cg->need_v19_quant_fn) kv19_emit_quant_g64_fn(&cg->a);
    if (cg->need_v19_lin_fn)   kv19_emit_lin_p8_g64_fn(&cg->a, cg->kv19_hwcap_off);

    /* Cold error handlers (exit_group=94) */
    if (cg->need_oob_err_lbl)  { ja_label(&cg->a, ".err_oob");  ja_load_u64(&cg->a, 0, 2); ja_load_u64(&cg->a, 8, 94); ja_e(&cg->a, JA_SVC); }
    if (cg->need_file_err_lbl) { ja_label(&cg->a, ".err_file"); ja_load_u64(&cg->a, 0, 4); ja_load_u64(&cg->a, 8, 94); ja_e(&cg->a, JA_SVC); }
    if (cg->need_div0_lbl)     { ja_label(&cg->a, ".err_div0"); ja_load_u64(&cg->a, 0, 5); ja_load_u64(&cg->a, 8, 94); ja_e(&cg->a, JA_SVC); }
    if (cg->need_s4_err_lbl)   { ja_label(&cg->a, ".err_s4");   ja_load_u64(&cg->a, 0, 6); ja_load_u64(&cg->a, 8, 94); ja_e(&cg->a, JA_SVC); }
    if (cg->need_sha_err_lbl)  { ja_label(&cg->a, ".err_sha");  ja_load_u64(&cg->a, 0, 7); ja_load_u64(&cg->a, 8, 94); ja_e(&cg->a, JA_SVC); }
    if (cg->need_range_err_lbl){ ja_label(&cg->a, ".err_range");ja_load_u64(&cg->a, 0, 8); ja_load_u64(&cg->a, 8, 94); ja_e(&cg->a, JA_SVC); }
    if (cg->need_stdin_err_lbl){ ja_label(&cg->a, ".err_stdin");ja_load_u64(&cg->a, 0, 9); ja_load_u64(&cg->a, 8, 94); ja_e(&cg->a, JA_SVC); }

    if (emit_ro && cg->a.ro_len == 0) cg->a.has_ro_patch = 0;
    else if (!emit_ro && cg->a.ro_len > 0) k_die(0, "internal error: rodata emitted without x19 base register");

    /* Check explicit [cap: ...] upper bounds */
    CapSpec *cap = &prog->cap;
    if (cap->has_cap) {
        if (cap->has_out1 && cg->max_out[1] > cap->max_out1) {
            k_die(0, "cap violation: @1 requires up to %" PRIu64 "B, declared limit is %" PRIu64 "B",
                  cg->max_out[1], cap->max_out1);
        }
        if (cap->has_out2 && cg->max_out[2] > cap->max_out2) {
            k_die(0, "cap violation: @2 requires up to %" PRIu64 "B, declared limit is %" PRIu64 "B",
                  cg->max_out[2], cap->max_out2);
        }
        if (cap->has_arena && cg->arena_bytes > cap->max_arena) {
            k_die(0, "cap violation: arena requires %" PRIu64 "B, declared limit is %" PRIu64 "B",
                  cg->arena_bytes, cap->max_arena);
        }
        if (cap->has_ops && cg->ops_cur > cap->max_ops) {
            k_die(0, "cap violation: worst-case ops=%" PRIu64 ", declared limit is %" PRIu64,
                  cg->ops_cur, cap->max_ops);
        }
    }
}

static void print_seal(const Program *prog, const Codegen *cg) {
    printf("[cap:");
    int first = 1;
    if (cg->max_out[1] > 0) { printf("%s @1 %" PRIu64 "B", first ? "" : ",", cg->max_out[1]); first = 0; }
    if (cg->max_out[2] > 0) { printf("%s @2 %" PRIu64 "B", first ? "" : ",", cg->max_out[2]); first = 0; }
    printf("%s arena %" PRIu64 "B, ops %" PRIu64, first ? "" : ",", cg->arena_bytes, cg->ops_cur);
    if (prog->cap.has_file) printf(", file(\"%s\", sha256:\"%s\")", prog->cap.file_path, prog->cap.actual_sha256);
    if (prog->cap.has_out_file) printf(", out_file(\"%s\")", prog->cap.out_file_path);
    if (prog->cap.has_cpu) printf(", cpu %d", prog->cap.max_cpu);
    if (prog->cap.has_cpu_sec) printf(", cpu_sec %" PRIu64, prog->cap.max_cpu_sec);
    if (prog->cap.has_net) printf(", net(\"%s:%d\")", prog->cap.net_host, prog->cap.net_port);
    if (prog->cap.has_sandbox) printf(", sandbox");
    if (prog->cap.has_gpu) printf(", gpu");
    if (prog->cap.has_region) printf(", region");
    printf("]\n");
}

static void print_report(const Program *prog, const Codegen *cg, const char *out_path, const char *arch_name) {
    struct stat st;
    long sz = -1;
    if (out_path && stat(out_path, &st) == 0) sz = (long)st.st_size;
    fprintf(stderr, "jytron-jyt report: ver=%s elf=%ldB wx=strict arch=%s libc=none heap=0B "
            "arena=%" PRIu64 "B ops=%" PRIu64 " out1=%" PRIu64 "B out2=%" PRIu64 "B "
            "rules=%d loops=%" PRIu64 " canvas=%" PRIu64 " sdot=%" PRIu64 " csel=%" PRIu64
            " rt_sha256=%s sandbox=%s cpu=%d rodata=%zuB\n",
            JYTRON_VERSION, sz, arch_name, cg->arena_bytes, cg->ops_cur, cg->max_out[1], cg->max_out[2],
            prog->n_rules, cg->loops_count, cg->canvas_count, cg->sdot_insns, cg->csel_insns,
            cg->rt_sha256_enabled ? "yes" : "no", prog->cap.has_sandbox ? "yes" : "no",
            prog->cap.has_cpu ? prog->cap.max_cpu : 1, cg->a.ro_len);
}

int main(int argc, char **argv) {
    const char *in_path = NULL, *out_path = NULL;
    int opt_seal = 0, opt_report = 0, opt_no_fold = 0, opt_check = 0;
    const char *prog_base = strrchr(argv[0], '/');
    prog_base = prog_base ? prog_base + 1 : argv[0];
    if (strstr(prog_base, "jytron-jyt") != NULL) g_is_jytron_jyt = 1;
    JytronTarget target = KTGT_AARCH64;
    const char *target_name = "aarch64";
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--version") == 0) {
            if (g_is_jytron_jyt) printf("jytron-jyt 20.0.0 (unified Jytron .jyt streaming compiler, core %s, W^X zero-libc)\n", JYTRON_VERSION);
            else printf("jytron-jyt %s (Jytron v20 compat; aarch64/x86_64/wasm32/web/wgsl/macho/spirv/win64 W^X zero-libc)\n", JYTRON_VERSION);
            return 0;
        }
        else if (strcmp(argv[i], "--targets") == 0) {
            printf("[\n");
            printf("  {\"target\": \"aarch64\", \"format\": \"ELF64\", \"runtime_verified\": true,  \"note\": \"verified on Android ARM64 hardware (bq-uni-termux)\"},\n");
            printf("  {\"target\": \"x86_64\",  \"format\": \"ELF64\", \"runtime_verified\": true,  \"note\": \"verified natively on Linux x86_64\"},\n");
            printf("  {\"target\": \"wasm32\",  \"format\": \"WASM\",  \"runtime_verified\": true,  \"note\": \"verified under Node.js WebAssembly runtime\"},\n");
            printf("  {\"target\": \"web\",     \"format\": \"HTML/WASM\", \"runtime_verified\": false, \"note\": \"bundle emitted; no live browser automation in sandbox\"},\n");
            printf("  {\"target\": \"wgsl\",    \"format\": \"WGSL\",  \"runtime_verified\": false, \"note\": \"syntax/struct verified; no physical GPU/WebGPU driver\"},\n");
            printf("  {\"target\": \"spirv\",   \"format\": \"SPIR-V\",\"runtime_verified\": false, \"note\": \"header/word-stream struct verified; no Vulkan driver\"},\n");
            printf("  {\"target\": \"macho\",   \"format\": \"Mach-O ARM64\", \"runtime_verified\": false, \"note\": \"LC_CODE_SIGNATURE SHA-256 struct verified; no macOS host\"},\n");
            printf("  {\"target\": \"win64\",   \"format\": \"PE32+ AMD64\",  \"runtime_verified\": false, \"note\": \"PE/COFF header struct verified; no Windows host\"}\n");
            printf("]\n");
            return 0;
        }
        else if (strcmp(argv[i], "--seal") == 0) opt_seal = 1;
        else if (strcmp(argv[i], "--report") == 0) opt_report = 1;
        else if (strcmp(argv[i], "--no-fold") == 0) opt_no_fold = 1;
        else if (strcmp(argv[i], "--check") == 0) opt_check = 1;
        else if (strcmp(argv[i], "--allow-file") == 0) g_allow_file = 1;
        else if (strcmp(argv[i], "--allow-out-file") == 0) g_allow_out_file = 1;
        else if (strcmp(argv[i], "--allow-net") == 0) g_allow_net = 1;
        else if (strcmp(argv[i], "--require-sha") == 0) g_require_sha = 1;
        else if (strcmp(argv[i], "--clamp-bounds") == 0) g_strict_bounds = 0;
        else if (strcmp(argv[i], "--target") == 0) {
            if (i + 1 >= argc) k_die(0, "missing target after '--target'");
            target_name = argv[++i];
            if (strcmp(target_name, "aarch64") == 0 || strcmp(target_name, "arm64") == 0) { target = KTGT_AARCH64; target_name = "aarch64"; }
            else if (strcmp(target_name, "x86_64") == 0 || strcmp(target_name, "x64") == 0) { target = KTGT_X86_64; target_name = "x86_64"; }
            else if (strcmp(target_name, "wasm32") == 0 || strcmp(target_name, "wasm") == 0) { target = KTGT_WASM32; target_name = "wasm32"; }
            else if (strcmp(target_name, "web") == 0 || strcmp(target_name, "html") == 0) { target = KTGT_WEB; target_name = "web"; }
            else if (strcmp(target_name, "wgsl") == 0 || strcmp(target_name, "gpu") == 0) { target = KTGT_WGSL; target_name = "wgsl"; }
            else if (strcmp(target_name, "macho") == 0 || strcmp(target_name, "darwin") == 0 || strcmp(target_name, "macos") == 0) { target = KTGT_MACHO; target_name = "macho"; }
            else if (strcmp(target_name, "spirv") == 0 || strcmp(target_name, "spv") == 0) { target = KTGT_SPIRV; target_name = "spirv"; }
            else if (strcmp(target_name, "win64") == 0 || strcmp(target_name, "pe64") == 0 || strcmp(target_name, "windows") == 0) { target = KTGT_WIN64; target_name = "win64"; }
            else k_die(0, "unknown target '%s' (valid: aarch64, x86_64, wasm32, web, wgsl, macho, spirv, win64)", target_name);
        }
        else if (strcmp(argv[i], "-o") == 0) { if (i + 1 >= argc) k_die(0, "missing output path after '-o'"); out_path = argv[++i]; }
        else if (argv[i][0] == '-') k_die(0, "unknown option '%s'", argv[i]);
        else if (!in_path) in_path = argv[i];
        else k_die(0, "unexpected argument '%s'", argv[i]);
    }
    if (!in_path) {
        fprintf(stderr, "usage: %s <input.jyt|.ktp> [-o <output>] [--allow-file] [--allow-out-file] [--allow-net] [--require-sha] [--clamp-bounds] [--target aarch64|x86_64|wasm32|web|wgsl|macho|spirv|win64] [--targets] [--seal] [--report] [--no-fold] [--check]\n",
                g_is_jytron_jyt ? "jytron-jyt" : "jytron-jyt");
        return 1;
    }
    if (!out_path && !opt_seal && !opt_report && !opt_check) k_die(0, "specify '-o <output>', '--seal', or '--check'");

    size_t src_len = 0;
    uint8_t *src = read_entire_file(in_path, &src_len, 0);
    if (src_len > K_MAX_SRC) { free(src); k_die(0, "source file exceeds %d bytes", K_MAX_SRC); }

    const char *sl = strrchr(in_path, '/');
    if (sl && (size_t)(sl - in_path) < sizeof(g_src_dir)) {
        size_t dl = (size_t)(sl - in_path);
        if (dl == 0) strcpy(g_src_dir, "/");
        else { memcpy(g_src_dir, in_path, dl); g_src_dir[dl] = '\0'; }
    } else strcpy(g_src_dir, ".");

    Program prog;
    parse_program((const char *)src, src_len, &prog);
    free(src);

    /* Run AST optimizer pass (constant folding, algebraic identities, dead 3-pole arms) */
    if (!opt_no_fold) kopt_optimize_program(&prog);

    if (target == KTGT_WIN64) {
        size_t plen = 0;
        if (out_path && kwin64_compile(&prog, out_path, &plen) != 0) k_die(0, "failed writing PE32+ output '%s'", out_path);
        if (opt_report) {
            fprintf(stderr, "jytron-jyt report: ver=%s target=win64 arch=x86_64-pe32+ bytes=%zu libc=none heap=0B runtime_verified=no\n",
                    JYTRON_VERSION, plen);
            fprintf(stderr, "jytron-jyt opt: folded=%" PRIu64 " algebra=%" PRIu64 " strength=%" PRIu64 " dead_arms=%" PRIu64 " arena_mode=pe64 pool_min=65536\n",
                    prog.opt.folded, prog.opt.algebra, prog.opt.strength, prog.opt.dead_arms);
        }
        free_program(&prog);
        return 0;
    }
    if (target == KTGT_MACHO) {
        size_t mlen = 0;
        if (out_path && kmacho_compile(&prog, out_path, &mlen) != 0) k_die(0, "failed writing Mach-O output '%s'", out_path);
        if (opt_report) {
            fprintf(stderr, "jytron-jyt report: ver=%s target=macho arch=arm64-darwin bytes=%zu libc=none heap=0B runtime_verified=no\n",
                    JYTRON_VERSION, mlen);
            fprintf(stderr, "jytron-jyt opt: folded=%" PRIu64 " algebra=%" PRIu64 " strength=%" PRIu64 " dead_arms=%" PRIu64 " arena_mode=macho pool_min=65536\n",
                    prog.opt.folded, prog.opt.algebra, prog.opt.strength, prog.opt.dead_arms);
        }
        free_program(&prog);
        return 0;
    }
    if (target == KTGT_SPIRV) {
        size_t slen = 0;
        if (out_path && kspirv_compile(&prog, out_path, &slen) != 0) k_die(0, "failed writing SPIR-V output '%s'", out_path);
        if (opt_report) {
            fprintf(stderr, "jytron-jyt report: ver=%s target=spirv spec=1.0 bytes=%zu rules=%d runtime_verified=no\n",
                    JYTRON_VERSION, slen, prog.n_rules);
            fprintf(stderr, "jytron-jyt opt: folded=%" PRIu64 " algebra=%" PRIu64 " strength=%" PRIu64 " dead_arms=%" PRIu64 " arena_mode=gpu pool_min=65536\n",
                    prog.opt.folded, prog.opt.algebra, prog.opt.strength, prog.opt.dead_arms);
        }
        free_program(&prog);
        return 0;
    }
    if (target == KTGT_WGSL) {
        if (out_path && kwgsl_compile(&prog, out_path) != 0) k_die(0, "failed writing WGSL output '%s'", out_path);
        if (opt_report) {
            fprintf(stderr, "jytron-jyt report: ver=%s target=wgsl gpu=%s rules=%d\n", JYTRON_VERSION, prog.cap.has_gpu ? "yes" : "no", prog.n_rules);
            fprintf(stderr, "jytron-jyt opt: folded=%" PRIu64 " algebra=%" PRIu64 " strength=%" PRIu64 " dead_arms=%" PRIu64 " arena_mode=gpu pool_min=65536\n",
                    prog.opt.folded, prog.opt.algebra, prog.opt.strength, prog.opt.dead_arms);
        }
        free_program(&prog);
        return 0;
    }
    if (target == KTGT_WASM32 || target == KTGT_WEB) {
        size_t wlen = 0;
        if (kwasm_compile_ex(&prog, out_path, (target == KTGT_WEB), &wlen) != 0) {
            free_program(&prog); return 1;
        }
        if (opt_report) {
            fprintf(stderr, "jytron-jyt report: ver=%s target=%s bytes=%zu libc=none heap=0B\n", JYTRON_VERSION, target_name, wlen);
            fprintf(stderr, "jytron-jyt opt: folded=%" PRIu64 " algebra=%" PRIu64 " strength=%" PRIu64 " dead_arms=%" PRIu64 " arena_mode=linear pool_min=65536\n",
                    prog.opt.folded, prog.opt.algebra, prog.opt.strength, prog.opt.dead_arms);
        }
        free_program(&prog);
        return 0;
    }
    if (target == KTGT_X86_64) {
        if (!out_path && opt_check && !opt_seal && !opt_report) {
            free_program(&prog);
            return 0;
        }
        uint64_t arena_b = 0, ops_b = 0, cmov_b = 0;
        if (kx64_compile(&prog, out_path, opt_no_fold, &arena_b, &ops_b, &cmov_b) != 0) {
            free_program(&prog); return 1;
        }
        if (opt_seal) {
            printf("[cap: arena %" PRIu64 "B, ops %" PRIu64, arena_b, ops_b);
            if (prog.cap.has_sandbox) printf(", sandbox");
            if (prog.cap.has_net) printf(", net(\"%s:%d\")", prog.cap.net_host, prog.cap.net_port);
            printf("]\n");
        }
        if (opt_report) {
            struct stat st; long sz = -1;
            if (out_path && stat(out_path, &st) == 0) sz = (long)st.st_size;
            fprintf(stderr, "jytron-jyt report: ver=%s elf=%ldB wx=strict arch=x86_64 libc=none heap=0B arena=%" PRIu64 "B ops=%" PRIu64 " cmov=%" PRIu64 " sandbox=%s\n",
                    JYTRON_VERSION, sz, arena_b, ops_b, cmov_b, prog.cap.has_sandbox ? "yes" : "no");
            fprintf(stderr, "jytron-jyt opt: folded=%" PRIu64 " algebra=%" PRIu64 " strength=%" PRIu64 " dead_arms=%" PRIu64 " arena_mode=%s pool_min=65536\n",
                    prog.opt.folded, prog.opt.algebra, prog.opt.strength, prog.opt.dead_arms,
                    arena_b >= 65536 ? "mmap" : "stack");
        }
        free_program(&prog);
        return 0;
    }

    Codegen cg;
    compile_program(&prog, &cg, opt_no_fold);

    if (out_path) {
        uint64_t ro_va = 0;
        if (ja_write_elf(&cg.a, out_path, &ro_va) != 0) {
            fprintf(stderr, "jytron error: %s\n", cg.a.err);
            ja_free(&cg.a); free_program(&prog); return 1;
        }
    } else if (!ja_link(&cg.a)) {
        fprintf(stderr, "jytron error: %s\n", cg.a.err);
        ja_free(&cg.a); free_program(&prog); return 1;
    }

    if (opt_seal) print_seal(&prog, &cg);
    if (opt_report) {
        print_report(&prog, &cg, out_path, target_name);
        fprintf(stderr, "jytron-jyt opt: folded=%" PRIu64 " algebra=%" PRIu64 " strength=%" PRIu64 " dead_arms=%" PRIu64 " arena_mode=%s pool_min=%d\n",
                prog.opt.folded, prog.opt.algebra, prog.opt.strength, prog.opt.dead_arms,
                cg.use_mmap_arena ? "mmap" : "stack", cg.pool_min);
    }

    ja_free(&cg.a);
    free_program(&prog);
    return 0;
}
