/*
 * jytron_types.h — Shared v2.0.0 AST, Capability Spec, and Semantic Types for Jytron (.ktp).
 * Shared across all backends: aarch64-linux, x86_64-linux, wasm32, web, wgsl.
 */
#ifndef JYTRON_TYPES_H
#define JYTRON_TYPES_H

#include <stdint.h>
#include <stddef.h>

#define JYTRON_VERSION "2.2.0"
#define K_MAX_VEC (16 * 1024 * 1024)
#define K_MAX_VEC_LIT 65536
#define K_MAX_CANVAS_DIM 1024
#define K_MAX_AUDIO_LEN 131072
#define K_MAX_BYTES_LEN (4 * 1024 * 1024)
#define K_MAX_TABLE_ROWS 4096
#define K_MAX_TABLE_COLS 8
#define K_MAX_VARS 256
#define K_MAX_RULES 128
#define K_MAX_PARAMS 8
#define K_MAX_ROUTES 48
#define K_MAX_SUBBANDS 16
#define K_MAX_SHAPES 32
#define K_MAX_VARIANTS 16
#define K_MAX_USE_MODS 16
#define K_MAX_ASSETS 8
#define K_MAX_SRC (1024 * 1024)
#define K_MAX_STR (256 * 1024)
#define K_MMAP_ARENA_THRESHOLD (256 * 1024)
#define K_DEFAULT_POOL_MIN 65536

/* Capability flags for zero-cap module sandboxing & seccomp generation */
#define KCAP_OUT1        (1u << 0)
#define KCAP_OUT2        (1u << 1)
#define KCAP_STDIN       (1u << 2)
#define KCAP_FILE_R      (1u << 3)
#define KCAP_FILE_W      (1u << 4)
#define KCAP_NET         (1u << 5)
#define KCAP_CPU         (1u << 6)
#define KCAP_MMAP        (1u << 7)
#define KCAP_GPU         (1u << 8)
#define KCAP_LOOP        (1u << 9)
#define KCAP_NET_CLIENT  (1u << 10)
#define KCAP_CLOCK       (1u << 11)
#define KCAP_AFFINITY    (1u << 12)

typedef enum {
    KTGT_AARCH64 = 0,
    KTGT_X86_64,
    KTGT_WASM32,
    KTGT_WEB,
    KTGT_WGSL,
    KTGT_MACHO,
    KTGT_SPIRV,
    KTGT_WIN64
} JytronTarget;

typedef enum {
    KBI_NONE = 0,
    KBI_SQRT,
    KBI_SIN,
    KBI_COS,
    KBI_ABS,
    KBI_MIN,
    KBI_MAX,
    KBI_CLAMP,
    KBI_CLOCK_NS,
    KBI_NPROC,
    KBI_FIND_BYTE,
    KBI_JSON_INT,
    KBI_SDOT_I8,
    KBI_B_GET32
} KBuiltinKind;

typedef struct {
    uint64_t folded;
    uint64_t algebra;
    uint64_t strength;
    uint64_t dead_arms;
    uint64_t const_prop;
} KOptStats;

typedef struct {
    int has_cap;
    int has_out1;
    uint64_t max_out1;
    int has_out2;
    uint64_t max_out2;
    int has_arena;
    uint64_t max_arena;
    int has_ops;
    uint64_t max_ops;
    int has_file;
    char file_path[512];
    int has_sha256;
    char file_sha256[65];
    uint32_t exp_hash_words[8];
    uint8_t *file_bytes;
    size_t file_size;
    char actual_sha256[65];
    int has_out_file;
    char out_file_path[512];
    /* v1.0 / v2.0 capabilities */
    int has_sandbox;
    int has_cpu_sec;
    uint64_t max_cpu_sec;
    int has_cpu;
    int max_cpu; /* persistent futex worker pool count (1..8) */
    int has_pool_min;
    int pool_min; /* adaptive parallel dispatch threshold (default 65536) */
    int has_net;
    char net_host[64];
    int net_port;
    int net_max_reqs;
    int has_net_connect;
    char net_conn_host[64];
    int net_conn_port;
    int has_loop;
    int loop_hz;
    int loop_ticks;
    int has_region;
    int has_gpu;
    int has_stdin;
    char asset_files[K_MAX_ASSETS][512];
    int n_assets;
} CapSpec;

typedef enum {
    EXPR_INT = 0,
    EXPR_FLOAT,
    EXPR_STR_LIT,
    EXPR_HTML_ESC,
    EXPR_JSON_ESC,
    EXPR_VAR,
    EXPR_BIN,
    EXPR_NEG,
    EXPR_DOT,
    EXPR_MATCH,
    EXPR_CALL,
    EXPR_BUILTIN,
    EXPR_TABLE_GET,
    EXPR_BUF_GET,
    EXPR_CELL_GET,
    EXPR_STR_LEN
} ExprKind;

typedef struct Expr Expr;
struct Expr {
    ExprKind kind;
    KBuiltinKind builtin;
    int line;
    int64_t ival;
    double fval;
    int is_float;
    char *str;
    size_t str_len;
    char name[64];
    char name2[64];
    char op;
    Expr *lhs;
    Expr *rhs;
    Expr *m_neg;
    Expr *m_zero;
    Expr *m_pos;
    Expr *args[K_MAX_PARAMS];
    int n_args;
    int is_const;
    int64_t cval;
    double cfval;
};

typedef enum {
    STMT_BIND_S4 = 0,
    STMT_BIND_I64,
    STMT_BIND_INT_TYPED, /* u8, i32, u64 */
    STMT_BIND_F64,       /* f32, f64 */
    STMT_BIND_STR,       /* str = "..." or html_escape/json_escape */
    STMT_STATE_I64,
    STMT_UPDATE_STATE,
    STMT_BIND_VEC_LIT,
    STMT_BIND_VEC_FILE,
    STMT_BIND_CANVAS,
    STMT_CANVAS_PLOT,
    STMT_CANVAS_LINE,
    STMT_CANVAS_TEXT,
    STMT_CANVAS_DUMP,
    STMT_BIND_AUDIO,
    STMT_AUDIO_SET,
    STMT_AUDIO_DUMP,
    STMT_BIND_BYTES,
    STMT_BYTES_SET,
    STMT_BYTES_LOAD_FILE,
    STMT_BYTES_PREAD,    /* streaming pread64(fd, buf, len, runtime_off) */
    STMT_BYTES_DUMP,
    STMT_HTTP_GET,       /* zero-libc HTTP/1.1 TCP GET client -> bytes[N] or @file */
    STMT_BIND_TABLE,
    STMT_TABLE_SET,
    STMT_BIND_CELL,
    STMT_READ_STDIN,
    STMT_OUT_STR,
    STMT_OUT_EXPR,
    STMT_MATCH_STMT,
    STMT_MATCH_OUT_STR,
    STMT_SUBBAND_MATCH,
    STMT_LOOP,
    STMT_FRAME,
    STMT_SERVE_NET,
    STMT_TICK,
    STMT_BIND_SHAPE,
    STMT_SHAPE_MATCH,
    STMT_WHEN,
    STMT_BREAK,
    STMT_B_SET32,
    STMT_QUANT_G64,
    STMT_LIN_P8_G64
} StmtKind;

typedef struct Stmt Stmt;

typedef struct {
    char name[64];
    int has_payload;
} ShapeVariant;

typedef struct {
    char name[64];
    ShapeVariant variants[K_MAX_VARIANTS];
    int n_variants;
} ShapeDef;

typedef struct {
    char variant_name[64];
    int tag;
    char bind_var[64];
    int is_skip;
    int is_str;
    int chan;
    char *str;
    size_t str_len;
    Expr *expr;
} ShapeArm;

typedef struct {
    int is_skip;
    int is_str;
    int is_plot;
    int is_update;
    int chan;
    char target[64];
    char *str;
    size_t str_len;
    Expr *expr;
    Expr *plot_args[6]; /* x, y, r, g, b (or line x0,y0,x1,y1,..) */
} MatchArm;

typedef struct {
    int64_t lo, hi;
    int is_skip;
    int is_str;
    int chan;
    char *str;
    size_t str_len;
    Expr *expr;
} SubbandArm;

typedef struct {
    char name[64];
    int is_float; /* 0 = i64, 1 = f64 */
} TableCol;

typedef struct {
    char method[8]; /* "GET", "POST" */
    char path[128]; /* "" for default _ */
    int is_default;
    int status;
    char ctype[64];
    char *body;
    size_t body_len;
    int is_html_esc;
    int is_json_esc;
    int is_asset;
    char asset_path[512];
    int is_echo_body;
    int is_echo_query;
} NetRoute;

struct Stmt {
    StmtKind kind;
    int line;
    char name[64];
    char col_name[64];
    int chan; /* 1 or 2; 0 for @file */
    int is_s4_target;
    int int_type_tag; /* 0=i64, 1=u8, 2=i32, 3=u64 */
    int is_f32;
    Expr *expr;
    Expr *idx_expr;
    Expr *plot_args[8]; /* up to 7 args for line(x0,y0,x1,y1,r,g,b) */
    char arg_names[6][64]; /* buffer args for quant_g64 / lin_p8_g64 */
    char *str;
    size_t str_len;
    int is_html_esc;
    int is_json_esc;
    int vec_len;
    int8_t *vec_data;
    uint64_t file_off;
    uint64_t file_end;
    int canvas_w;
    int canvas_h;
    int dump_to_file;
    int dump_fmt; /* 0=ppm, 1=png, 2=wav, 3=raw */
    char out_path[512];
    char http_host[64];
    int http_port;
    char http_path[256];
    MatchArm arms[3];
    SubbandArm subbands[K_MAX_SUBBANDS];
    int n_subbands;
    int64_t sub_lo, sub_hi;
    /* Table SoA columns */
    int table_rows;
    TableCol table_cols[K_MAX_TABLE_COLS];
    int n_table_cols;
    /* Bounded loop: 0..loop_n | loop_var -> body */
    int64_t loop_n;
    char loop_var[64];
    Stmt *body;
    int n_body;
    /* Net HTTP routes */
    NetRoute routes[K_MAX_ROUTES];
    int n_routes;
    /* Reactive cell dependencies (state names) */
    char deps[4][64];
    int n_deps;
    /* Tagged union shape */
    char shape_name[64];
    char variant_name[64];
    int shape_idx;
    int variant_tag;
    ShapeArm shape_arms[K_MAX_VARIANTS];
    int n_shape_arms;
};

typedef struct {
    char name[64];
    int has_range;
    int64_t lo, hi;
    int is_float;
    uint64_t slot_off;
} RuleParam;

typedef struct {
    char name[64];
    int line;
    int is_float;
    RuleParam params[K_MAX_PARAMS];
    int n_params;
    Stmt *locals;
    int n_locals;
    Expr *ret_expr;
    int is_recursive;
    uint64_t max_depth;
    uint64_t frame_bytes;
    uint64_t body_ops_once;
    char label[48];
    int from_module;
    uint32_t granted_caps;
} RuleDef;

typedef enum {
    VAR_S4 = 0,
    VAR_I64,
    VAR_U8,
    VAR_I32,
    VAR_U64,
    VAR_F64,
    VAR_STR,
    VAR_STATE,
    VAR_VEC,
    VAR_CANVAS,
    VAR_AUDIO,
    VAR_BYTES,
    VAR_TABLE,
    VAR_CELL,
    VAR_SHAPE
} VarKind;

typedef struct {
    char name[64];
    VarKind kind;
    int is_local;
    int shape_idx;
    int is_const;
    int64_t cval;
    double cfval;
    char *str_val;
    size_t str_len;
    size_t str_ro_off;
    uint64_t slot_off;
    int vec_len;
    int pad_len;
    int vec_is_const;
    size_t vec_ro_off;
    int8_t *vec_data;
    int canvas_w;
    int canvas_h;
    int audio_len;
    int bytes_len;
    int dump_header_emitted;
    /* Table SoA */
    int table_rows;
    int n_table_cols;
    TableCol table_cols[K_MAX_TABLE_COLS];
    uint64_t table_col_off[K_MAX_TABLE_COLS];
    /* Cell caching */
    uint64_t cell_val_off;
    uint64_t cell_ver_off;
    char cell_deps[4][64];
    int n_cell_deps;
    Expr *cell_expr;
} VarInfo;

typedef struct {
    char path[512];
    char sha256[65];
    uint32_t granted_caps;
} UseMod;

typedef struct {
    CapSpec cap;
    KOptStats opt;
    UseMod mods[K_MAX_USE_MODS];
    int n_mods;
    RuleDef rules[K_MAX_RULES];
    int n_rules;
    ShapeDef shapes[K_MAX_SHAPES];
    int n_shapes;
    Stmt *stmts;
    int n_stmts;
    int cap_stmts;
    VarInfo vars[K_MAX_VARS];
    int n_vars;
    int uses_stdin;
    int uses_out1;
    int uses_out2;
    int uses_html_esc;
    int uses_json_esc;
    int uses_math_trig;
    int uses_clock;
    int uses_nproc;
    int uses_http_client;
    int uses_pread;
    int uses_font;
    int has_serve_net;
    int has_png;
    int has_wav;
    int has_audio;
} Program;

#endif /* JYTRON_TYPES_H */
