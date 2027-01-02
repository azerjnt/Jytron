/*
 * native/jytron_models.h — Unified Zero-Python Model Manager, Auto-Downloader & Auto-Profiler
 *
 * Provides:
 *   jytron run <model|alias|url|path> [question...]   auto-download if missing, auto-tune, live chat or 1-shot
 *   jytron ask <model|alias|url|path> <question...>   single-shot clean answer
 *   jytron pull <alias|hf://...|owner/repo:file|url>  download + resume + GGUF & SHA-256 verify into cache
 *   jytron models | list                              show built-in catalog, cached files & RAM fit
 *   jytron rm <alias|filename>                        remove a cached model
 *
 * Zero Python dependencies; zero shell interpolation (fork/execvp only).
 * Global cache: $JYTRON_MODEL_DIR -> $XDG_CACHE_HOME/jytron/models -> $HOME/.cache/jytron/models
 */
#ifndef JYTRON_MODELS_H
#define JYTRON_MODELS_H

#include <strings.h>
#include <sys/statvfs.h>
#include <sys/wait.h>
#if defined(__linux__) && defined(__aarch64__)
#include <sys/auxv.h>
#endif

typedef struct {
    const char *alias;
    const char *family;
    const char *repo;
    const char *filename;
    uint64_t approx_bytes;
    uint64_t min_ram_mb;
    double approx_params_m; /* Millions of parameters for device-aware JTQ2/4/8/16 sizing */
    const char *note;
} JyModelEntry;

static const JyModelEntry JY_MODEL_CATALOG[] = {
    {"smollm",        "smollm",   "bartowski/SmolLM2-135M-Instruct-GGUF",          "SmolLM2-135M-Instruct-Q4_0.gguf",          91893088ULL,   256,   135.0, "ultra-tiny fast (135M -> auto JTQ)"},
    {"smollm:135m",   "smollm",   "bartowski/SmolLM2-135M-Instruct-GGUF",          "SmolLM2-135M-Instruct-Q4_0.gguf",          91893088ULL,   256,   135.0, "ultra-tiny fast (135M -> auto JTQ)"},
    {"smollm:mini",   "smollm",   "bartowski/SmolLM2-135M-Instruct-GGUF",          "SmolLM2-135M-Instruct-Q4_K_M.gguf",       105454432ULL,   220,   135.0, "smallest SmolLM2 (135M -> auto JTQ2)"},
    {"smollm:hq",     "smollm",   "bartowski/SmolLM2-135M-Instruct-GGUF",          "SmolLM2-135M-Instruct-Q5_K_M.gguf",       112103776ULL,   320,   135.0, "higher-quality SmolLM2 (135M -> auto JTQ)"},
    {"qwen:0.5b",     "qwen",     "bartowski/Qwen2.5-0.5B-Instruct-GGUF",          "Qwen2.5-0.5B-Instruct-Q4_0.gguf",         352972352ULL,   600,   494.0, "fast Qwen2.5 (0.5B -> auto JTQ)"},
    {"qwen:0.5b-hq",  "qwen",     "bartowski/Qwen2.5-0.5B-Instruct-GGUF",          "Qwen2.5-0.5B-Instruct-Q4_K_M.gguf",       398000000ULL,   680,   494.0, "higher-quality Qwen2.5 (0.5B -> auto JTQ)"},
    {"qwen:1.5b",     "qwen",     "bartowski/Qwen2.5-1.5B-Instruct-GGUF",          "Qwen2.5-1.5B-Instruct-Q4_K_M.gguf",       986048768ULL,   950,  1540.0, "balanced Qwen2.5 (1.5B -> auto JTQ)"},
    {"qwen:3b",       "qwen",     "bartowski/Qwen2.5-3B-Instruct-GGUF",            "Qwen2.5-3B-Instruct-Q4_K_M.gguf",        1929903264ULL,  1700,  3090.0, "stronger Qwen2.5 (3B -> auto JTQ)"},
    {"qwen:7b",       "qwen",     "bartowski/Qwen2.5-7B-Instruct-GGUF",            "Qwen2.5-7B-Instruct-Q4_K_M.gguf",        4683073536ULL,  3000,  7620.0, "Qwen2.5 7B Instruct (-> auto JTQ)"},
    {"qwen:7b-coder", "qwen",     "Qwen/Qwen2.5-Coder-7B-Instruct-GGUF",           "qwen2.5-coder-7b-instruct-q4_k_m.gguf",  4683073536ULL,  3200,  7620.0, "Qwen2.5-Coder 7B Instruct (-> auto JTQ)"},
    {"deepseek",      "deepseek", "bartowski/DeepSeek-R1-Distill-Qwen-1.5B-GGUF",  "DeepSeek-R1-Distill-Qwen-1.5B-IQ4_NL.gguf", 1067603552ULL, 1450,  1540.0, "reasoning distill (1.5B -> auto JTQ)"},
    {"deepseek:1.5b", "deepseek", "bartowski/DeepSeek-R1-Distill-Qwen-1.5B-GGUF",  "DeepSeek-R1-Distill-Qwen-1.5B-IQ4_NL.gguf", 1067603552ULL, 1450,  1540.0, "reasoning distill (1.5B -> auto JTQ)"},
    {"joe",           "joe",      "bartowski/OLMoE-1B-7B-0924-Instruct-GGUF",      "OLMoE-1B-7B-0924-Instruct-Q4_K_M.gguf",  4213513024ULL,  1200,  6900.0, "sparse JoE/expert stream 1B active / 7B total (-> auto JTQ)"},
    {"joe:1b-7b",     "joe",      "bartowski/OLMoE-1B-7B-0924-Instruct-GGUF",      "OLMoE-1B-7B-0924-Instruct-Q4_K_M.gguf",  4213513024ULL,  1200,  6900.0, "sparse JoE/expert stream 1B active / 7B total (-> auto JTQ)"},
    {NULL, NULL, NULL, NULL, 0, 0, 0.0, NULL}
};

/* Device-aware JTQ tier model (single unified format in Jytron user workflows) */
typedef struct {
    const char *name;      /* "JTQ2", "JTQ4", "JTQ8", "JTQ16" */
    const char *preset;    /* gguf2jtq2 --preset value */
    double bpw;            /* Effective bits/weight */
    const char *desc;
} JyJtqTier;

#define JM_TIER_KEEP_ORIG 4

static const JyJtqTier JY_JTQ_TIERS[4] = {
    {"JTQ2",  "JTQ2",  2.56, "max compression, JTQ v13 2D32 fast folded + R16C4 (best for tight RAM)"},
    {"JTQ4",  "JTQ4",  4.25, "balanced 4-bit, JTQ v13 4Q64 Lloyd-Max + R16C4 (recommended)"},
    {"JTQ8",  "JTQ8",  6.06, "high precision, JTQ v13 6BF + R16C4 (<0.5% loss)"},
    {"JTQ16", "JTQ16", 16.00, "FP16 full-range precision (router/head safe)"},
};

static int jm_parse_jtq_tier(const char *s) {
    if (!s || !*s) return -1;
    if (strcmp(s, "-") == 0 || strcasecmp(s, "none") == 0 ||
        strcasecmp(s, "raw") == 0 || strcasecmp(s, "orig") == 0 ||
        strcasecmp(s, "original") == 0) return JM_TIER_KEEP_ORIG;
    if (strcasecmp(s, "JTQ2") == 0 || strcasecmp(s, "JTQ2K") == 0 ||
        strcasecmp(s, "JTQ2-MIN") == 0 || strcasecmp(s, "JTQ2-FAST") == 0 ||
        strcasecmp(s, "JTQ9") == 0 || strcasecmp(s, "JTQ9-2D16") == 0 ||
        strcasecmp(s, "JTQ9-2D32") == 0 || strcasecmp(s, "JTQ10") == 0 ||
        strcasecmp(s, "JTQ10-2Q") == 0 || strcasecmp(s, "JTQ10-2D16") == 0 ||
        strcasecmp(s, "JTQ10-2D32") == 0 || strcasecmp(s, "JTQ11") == 0 ||
        strcasecmp(s, "JTQ12") == 0 || strcasecmp(s, "JTQ12-2D32") == 0 ||
        strcasecmp(s, "JTQ13") == 0 || strcasecmp(s, "JTQ13-2D32") == 0 ||
        strcasecmp(s, "JTQ13-2D16") == 0 || strcasecmp(s, "JTQ13-2Q") == 0 ||
        strcmp(s, "2") == 0) return 0;
    if (strcasecmp(s, "JTQ4") == 0 || strcasecmp(s, "JTQ4K") == 0 ||
        strcasecmp(s, "JTQ5") == 0 || strcasecmp(s, "JTQ9-4B64") == 0 ||
        strcasecmp(s, "JTQ9-5B32") == 0 || strcasecmp(s, "JTQ10-4B64") == 0 ||
        strcasecmp(s, "JTQ10-5B32") == 0 || strcasecmp(s, "JTQ11-4B64") == 0 ||
        strcasecmp(s, "JTQ12-3B64") == 0 || strcasecmp(s, "JTQ3-3B64") == 0 ||
        strcasecmp(s, "JTQ3B") == 0 || strcasecmp(s, "JTQ12-4B64") == 0 ||
        strcasecmp(s, "JTQ13-3Q64") == 0 || strcasecmp(s, "JTQ13-4Q64") == 0 ||
        strcasecmp(s, "JTQ13-5B32") == 0 || strcmp(s, "4") == 0) return 1;
    if (strcasecmp(s, "JTQ8") == 0 || strcasecmp(s, "JTQ8K") == 0 ||
        strcasecmp(s, "JTQ9-6BF") == 0 || strcasecmp(s, "JTQ10-6BF") == 0 ||
        strcasecmp(s, "JTQ11-6BF") == 0 || strcasecmp(s, "JTQ12-6BF") == 0 ||
        strcasecmp(s, "JTQ13-6BF") == 0 || strcmp(s, "8") == 0) return 2;
    if (strcasecmp(s, "JTQ16") == 0 || strcmp(s, "16") == 0) return 3;
    return -1;
}

static bool jm_is_virtual_jtq_name(const char *name) {
    if (!name || !*name) return false;
    const char *base = strrchr(name, '/');
    base = base ? (base + 1) : name;
    size_t bl = strlen(base);
    if (bl > 9 && strcasecmp(base + bl - 9, ".jtq.gguf") == 0) {
        /* Explicit concrete tier names like .JTQ2.jtq.gguf are real files, not virtual */
        if (bl > 14 && (strcasecmp(base + bl - 14, ".jtq2.jtq.gguf") == 0 ||
                        strcasecmp(base + bl - 14, ".jtq4.jtq.gguf") == 0 ||
                        strcasecmp(base + bl - 14, ".jtq8.jtq.gguf") == 0)) return false;
        if (bl > 15 && strcasecmp(base + bl - 15, ".jtq16.jtq.gguf") == 0) return false;
        return true;
    }
    if (bl > 9 && (strcasecmp(base + bl - 9, "-jtq.gguf") == 0 ||
                   strcasecmp(base + bl - 9, "_jtq.gguf") == 0)) {
        return true;
    }
    return false;
}

static double jm_estimate_params_m_from_name(const char *stem, bool *out_is_sparse) {
    if (out_is_sparse) *out_is_sparse = false;
    if (!stem || !*stem) return 1500.0;
    /* Detect sparse MoE/JoE naming like OLMoE-1B-7B */
    double best_m = 0.0;
    bool has_moe_pair = false;
    int b_count = 0;
    for (size_t i = 0; stem[i]; i++) {
        if (i > 0 && isdigit((unsigned char)stem[i - 1])) continue;
        if (!isdigit((unsigned char)stem[i])) continue;
        char *endp = NULL;
        double val = strtod(stem + i, &endp);
        if (!endp || endp == stem + i || val <= 0.0 || val > 1000.0) continue;
        char unit = (char)toupper((unsigned char)*endp);
        char after = endp[1];
        if ((unit == 'B' || unit == 'M') &&
            (after == '\0' || after == '-' || after == '_' || after == '.' || after == ':' || after == ' ')) {
            double pm = (unit == 'B') ? (val * 1000.0) : val;
            if (unit == 'B') b_count++;
            if (pm > best_m) best_m = pm;
            if (b_count >= 2 && (strstr(stem, "MoE") || strstr(stem, "moe") || strstr(stem, "MOE"))) {
                has_moe_pair = true;
            }
        }
        i = (size_t)(endp - stem);
    }
    if (out_is_sparse && has_moe_pair) *out_is_sparse = true;
    return best_m > 0.0 ? best_m : 1500.0;
}

static double jm_estimate_bpp_from_name(const char *s) {
    if (!s || !*s) return 4.8;
    char low[512];
    size_t n = strlen(s);
    if (n >= sizeof(low)) n = sizeof(low) - 1;
    for (size_t i = 0; i < n; i++) low[i] = (char)tolower((unsigned char)s[i]);
    low[n] = '\0';
    if (strstr(low, "fp16") || strstr(low, "f16") || strstr(low, "bf16")) return 16.0;
    if (strstr(low, "q8")) return 8.5;
    if (strstr(low, "q6")) return 6.56;
    if (strstr(low, "q5")) return 5.5;
    if (strstr(low, "q4") || strstr(low, "iq4")) return 4.5;
    if (strstr(low, "q3") || strstr(low, "iq3")) return 3.44;
    if (strstr(low, "q2") || strstr(low, "iq2")) return 2.56;
    return 4.8;
}

static uint64_t jm_jtq_est_file_mb(double params_m, int tier_idx) {
    double bpw = JY_JTQ_TIERS[tier_idx].bpw;
    /* params_m * 1e6 * bpw / 8 / 1048576 ~= params_m * bpw * 0.1192 */
    double mb = params_m * (bpw / 8.0) * (1000000.0 / 1048576.0);
    if (mb < 16.0) mb = 16.0;
    return (uint64_t)(mb + 0.99);
}

static uint64_t jm_jtq_est_ram_mb(double params_m, int tier_idx, bool is_sparse_joe) {
    uint64_t fmb = jm_jtq_est_file_mb(params_m, tier_idx);
    /* Sparse JoE models stream only hot experts (~35%, capped at 1200 MiB) + dense layers */
    if (is_sparse_joe) {
        uint64_t active = (fmb * 35ULL) / 100ULL;
        if (active > 1200ULL) active = 1200ULL;
        return active + 512ULL;
    }
    /* Zero-copy mmap dense working set (~0.90x file size + runtime/KV overhead) */
    return (uint64_t)((double)fmb * 0.90) + 512ULL;
}

static int jm_select_jtq_tier(uint64_t avail_mb, double params_m, bool is_sparse_joe,
                              const char *forced_opt, bool interactive) {
    bool fits[4] = {false, false, false, false};
    int n_fit = 0, highest_fit = -1;
    for (int t = 0; t < 4; t++) {
        uint64_t req = jm_jtq_est_ram_mb(params_m, t, is_sparse_joe);
        if (req <= avail_mb) { fits[t] = true; n_fit++; highest_fit = t; }
    }
    /* Explicit user override via --jtq <tier> */
    if (forced_opt && strcasecmp(forced_opt, "auto") != 0) {
        int fi = jm_parse_jtq_tier(forced_opt);
        if (fi < 0) {
            fprintf(stderr, "jytron: invalid --jtq value '%s' (use auto, JTQ2, JTQ4, JTQ8, JTQ16, or - to keep original)\n", forced_opt);
            return -1;
        }
        if (fi == JM_TIER_KEEP_ORIG) return JM_TIER_KEEP_ORIG;
        uint64_t req = jm_jtq_est_ram_mb(params_m, fi, is_sparse_joe);
        if (req > avail_mb) {
            fprintf(stderr, "jytron: %s needs ~%llu MiB RAM, but only %llu MiB is available.\n",
                    JY_JTQ_TIERS[fi].name, (unsigned long long)req, (unsigned long long)avail_mb);
            if (highest_fit >= 0) {
                fprintf(stderr, "        Highest safe tier for this device: %s\n", JY_JTQ_TIERS[highest_fit].name);
            } else {
                fprintf(stderr, "        Device is RAM-constrained; only JTQ2 is recommended.\n");
            }
            return -1;
        }
        return fi;
    }
    /* Recommended default: JTQ2 on weak/constrained devices, JTQ4 when it comfortably fits */
    int rec = (n_fit <= 1) ? 0 : (fits[1] ? 1 : highest_fit);
    if (!interactive && n_fit <= 1) {
        fprintf(stderr, "[jytron] constrained device (%llu MiB RAM) -> auto-selecting JTQ2 (only safe fit)\n",
                (unsigned long long)avail_mb);
        return 0;
    }
    /* Always show all 4 JTQ tiers + keep-original option in interactive mode! */
    fprintf(stderr, "[jytron] device RAM=%llu MiB | select JTQ tier (final size kept on device; routers stay JTQ16/FP16):\n",
            (unsigned long long)avail_mb);
    for (int t = 0; t < 4; t++) {
        if (!interactive && !fits[t]) continue;
        const char *tag = (t == rec) ? "  [recommended]" : (!fits[t] ? "  (may exceed RAM)" : "");
        fprintf(stderr, "  %-6s ~%5llu MiB final on device | ~%5llu MiB est. mmap RAM | %s%s\n",
                JY_JTQ_TIERS[t].name,
                (unsigned long long)jm_jtq_est_file_mb(params_m, t),
                (unsigned long long)jm_jtq_est_ram_mb(params_m, t, is_sparse_joe),
                JY_JTQ_TIERS[t].desc,
                tag);
    }
    if (interactive) {
        fprintf(stderr, "  %-6s keep model as-is (skip JTQ conversion)\n", "-");
    }
    if (!interactive) {
        fprintf(stderr, "[jytron] non-interactive -> selecting %s\n", JY_JTQ_TIERS[rec].name);
        return rec;
    }
    fprintf(stderr, "Select JTQ tier (JTQ2 / JTQ4 / JTQ8 / JTQ16 / - = keep original, Enter=%s): ", JY_JTQ_TIERS[rec].name);
    fflush(stderr);
    char line[64];
    if (!fgets(line, sizeof(line), stdin)) return rec;
    size_t ln = strlen(line);
    while (ln > 0 && (line[ln - 1] == '\n' || line[ln - 1] == '\r' || line[ln - 1] == ' ' || line[ln - 1] == '\t')) {
        line[--ln] = '\0';
    }
    if (ln == 0) return rec;
    int chosen = jm_parse_jtq_tier(line);
    if (chosen < 0) {
        fprintf(stderr, "jytron: '%s' is not valid. Use JTQ2, JTQ4, JTQ8, JTQ16, or - to keep original.\n", line);
        return -1;
    }
    if (chosen == JM_TIER_KEEP_ORIG) {
        fprintf(stderr, "[jytron] keeping original model (no JTQ conversion).\n");
        return JM_TIER_KEEP_ORIG;
    }
    if (!fits[chosen]) {
        fprintf(stderr, "[jytron] warning: %s may exceed available RAM (~%llu MiB needed, %llu MiB free); proceeding as requested.\n",
                JY_JTQ_TIERS[chosen].name,
                (unsigned long long)jm_jtq_est_ram_mb(params_m, chosen, is_sparse_joe),
                (unsigned long long)avail_mb);
    }
    return chosen;
}

static bool jm_is_hex64(const char *s) {
    if (!s || strlen(s) != 64) return false;
    for (int i = 0; i < 64; i++) {
        if (!isxdigit((unsigned char)s[i])) return false;
    }
    return true;
}

static bool jm_safe_filename(const char *name) {
    if (!name || !*name) return false;
    if (strcmp(name, ".") == 0 || strcmp(name, "..") == 0) return false;
    for (const unsigned char *p = (const unsigned char *)name; *p; p++) {
        if (*p == '/' || *p == '\\' || *p < 32 || *p == 127) return false;
    }
    if (strstr(name, "..") != NULL) return false;
    return true;
}

/* Reject only Q2_K/Q2K model filenames, not unrelated names such as
 * "Qwen2.5" or metadata containing the number 2.  This check also prevents
 * cached legacy files from being selected implicitly. */
static bool jm_is_q2_k_name(const char *s) {
    if (!s) return false;
    for (size_t i = 0; s[i]; i++) {
        unsigned char a = (unsigned char)s[i];
        unsigned char b = (unsigned char)s[i + 1];
        if ((a == 'q' || a == 'Q') && b == '2') {
            unsigned char c = (unsigned char)s[i + 2];
            if (c == 'k' || c == 'K') return true;
            if (c == '_' || c == '-') {
                unsigned char d = (unsigned char)s[i + 3];
                if (d == 'k' || d == 'K') return true;
            }
        }
    }
    return false;
}

static bool jm_mkdir_p(const char *dir) {
    char tmp[1024];
    size_t n = strlen(dir);
    if (n == 0 || n >= sizeof(tmp)) return false;
    memcpy(tmp, dir, n + 1);
    for (size_t i = 1; i < n; i++) {
        if (tmp[i] == '/') {
            tmp[i] = '\0';
            if (mkdir(tmp, 0755) != 0 && errno != EEXIST) return false;
            tmp[i] = '/';
        }
    }
    if (mkdir(tmp, 0755) != 0 && errno != EEXIST) return false;
    return true;
}

static bool jm_get_cache_dir(char *out, size_t cap) {
    const char *env = getenv("JYTRON_MODEL_DIR");
    if (env && *env) {
        if ((size_t)snprintf(out, cap, "%s", env) >= cap) return false;
        return jm_mkdir_p(out);
    }
    const char *xdg = getenv("XDG_CACHE_HOME");
    if (xdg && *xdg) {
        if ((size_t)snprintf(out, cap, "%s/jytron/models", xdg) >= cap) return false;
        return jm_mkdir_p(out);
    }
    const char *home = getenv("HOME");
    if (!home || !*home) home = "/tmp";
    if ((size_t)snprintf(out, cap, "%s/.cache/jytron/models", home) >= cap) return false;
    return jm_mkdir_p(out);
}

#if defined(__linux__) && defined(__aarch64__)
static bool jm_get_bin_cache_dir(char *out, size_t cap) {
    const char *xdg = getenv("XDG_CACHE_HOME");
    if (xdg && *xdg) {
        if ((size_t)snprintf(out, cap, "%s/jytron/bin", xdg) >= cap) return false;
        return jm_mkdir_p(out);
    }
    const char *home = getenv("HOME");
    if (!home || !*home) home = "/tmp";
    if ((size_t)snprintf(out, cap, "%s/.cache/jytron/bin", home) >= cap) return false;
    return jm_mkdir_p(out);
}
#endif

static bool jm_file_exists_sz(const char *path, uint64_t *out_sz) {
    struct stat st;
    if (stat(path, &st) != 0 || !S_ISREG(st.st_mode)) return false;
    if (out_sz) *out_sz = (uint64_t)st.st_size;
    return true;
}

static uint64_t jm_avail_ram_mb(void) {
    FILE *fp = fopen("/proc/meminfo", "rb");
    if (fp) {
        char line[256];
        uint64_t avail_kb = 0, total_kb = 0;
        while (fgets(line, sizeof(line), fp)) {
            unsigned long long v = 0;
            if (sscanf(line, "MemAvailable: %llu kB", &v) == 1) avail_kb = (uint64_t)v;
            else if (sscanf(line, "MemTotal: %llu kB", &v) == 1) total_kb = (uint64_t)v;
        }
        fclose(fp);
        if (avail_kb > 0) return avail_kb / 1024ULL;
        if (total_kb > 0) return (total_kb / 2ULL) / 1024ULL;
    }
    long pages = sysconf(_SC_PHYS_PAGES);
    long psize = sysconf(_SC_PAGESIZE);
    if (pages > 0 && psize > 0) {
        return (((uint64_t)pages * (uint64_t)psize) / 2ULL) / (1024ULL * 1024ULL);
    }
    return 1024ULL;
}

static int jm_online_cpus(void) {
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    if (n < 1) return 1;
    if (n > 64) return 64;
    return (int)n;
}

static int jm_big_core_count(void) {
#if defined(__linux__)
    long freqs[16] = {0};
    long fmax = 0;
    int n_total = 0;
    for (int i = 0; i < 16; i++) {
        char path[80];
        snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/cpufreq/cpuinfo_max_freq", i);
        FILE *f = fopen(path, "r");
        if (!f) continue;
        long fv = 0;
        if (fscanf(f, "%ld", &fv) == 1 && fv > 0) {
            freqs[i] = fv;
            if (fv > fmax) fmax = fv;
            n_total++;
        }
        fclose(f);
    }
    if (n_total < 2 || fmax <= 0) return 0;
    int n_big = 0;
    for (int i = 0; i < 16; i++) {
        if (freqs[i] > 0 && freqs[i] * 100L >= fmax * 85L) n_big++;
    }
    return (n_big >= 1 && n_big < n_total) ? n_big : 0;
#else
    return 0;
#endif
}

static bool jm_find_cached_file(const char *cache_dir, const char *filename, char *out, size_t cap, uint64_t *out_sz) {
    if (!jm_safe_filename(filename)) return false;
    char cand[1280];
    if ((size_t)snprintf(cand, sizeof(cand), "%s/%s", cache_dir, filename) < sizeof(cand)) {
        if (jm_file_exists_sz(cand, out_sz)) {
            snprintf(out, cap, "%s", cand);
            return true;
        }
    }
    /* Reuse existing phone/repo local model folders seamlessly without re-downloading */
    const char *home = getenv("HOME");
    const char *subdirs[] = {"models_w10", "models_w9", "models", NULL};
    for (int i = 0; subdirs[i]; i++) {
        if ((size_t)snprintf(cand, sizeof(cand), "%s/%s", subdirs[i], filename) < sizeof(cand)) {
            if (jm_file_exists_sz(cand, out_sz)) {
                snprintf(out, cap, "%s", cand);
                return true;
            }
        }
        if (home && *home && (size_t)snprintf(cand, sizeof(cand), "%s/jytron/%s/%s", home, subdirs[i], filename) < sizeof(cand)) {
            if (jm_file_exists_sz(cand, out_sz)) {
                snprintf(out, cap, "%s", cand);
                return true;
            }
        }
    }
    return false;
}

static const JyModelEntry *jm_find_catalog(const char *spec, const char *cache_dir, uint64_t avail_mb) {
    /* Exact alias match (case-insensitive) */
    for (int i = 0; JY_MODEL_CATALOG[i].alias; i++) {
        if (strcasecmp(spec, JY_MODEL_CATALOG[i].alias) == 0) return &JY_MODEL_CATALOG[i];
    }
    /* Smart family auto-selection for bare "qwen" */
    if (strcasecmp(spec, "qwen") == 0) {
        static const char *pref_hi[]  = {"qwen:3b", "qwen:1.5b", "qwen:0.5b", NULL};
        static const char *pref_mid[] = {"qwen:1.5b", "qwen:0.5b", "qwen:3b", NULL};
        static const char *pref_lo[]  = {"qwen:0.5b", "qwen:1.5b", "qwen:3b", NULL};
        const char **prefs = (avail_mb >= 2850) ? pref_hi : ((avail_mb >= 1650) ? pref_mid : pref_lo);
        /* Prefer an already-cached variant that fits current RAM */
        for (int p = 0; prefs[p]; p++) {
            const JyModelEntry *e = jm_find_catalog(prefs[p], cache_dir, avail_mb);
            char found[1280];
            uint64_t fsz = 0;
            if (e && e->min_ram_mb <= avail_mb + 256 && jm_find_cached_file(cache_dir, e->filename, found, sizeof(found), &fsz)) {
                return e;
            }
        }
        return jm_find_catalog(prefs[0], cache_dir, avail_mb);
    }
    return NULL;
}

static bool jm_validate_gguf(const char *path, char *err, size_t errcap) {
    FILE *fp = fopen(path, "rb");
    if (!fp) { snprintf(err, errcap, "cannot open file"); return false; }
    uint8_t hdr[8];
    size_t nr = fread(hdr, 1, 8, fp);
    fclose(fp);
    if (nr < 8 || memcmp(hdr, "GGUF", 4) != 0) {
        snprintf(err, errcap, "not a valid GGUF file (bad magic)");
        return false;
    }
    uint32_t ver = (uint32_t)hdr[4] | ((uint32_t)hdr[5] << 8) | ((uint32_t)hdr[6] << 16) | ((uint32_t)hdr[7] << 24);
    if (ver != 2 && ver != 3) {
        snprintf(err, errcap, "unsupported GGUF version %u (expected 2 or 3)", ver);
        return false;
    }
    return true;
}

static bool jm_sha256_file(const char *path, char out_hex[65]) {
    uint64_t total_sz = 0;
    (void)jm_file_exists_sz(path, &total_sz);
    bool show_bar = (total_sz >= (4ULL * 1024ULL * 1024ULL));
    FILE *fp = fopen(path, "rb");
    if (!fp) return false;
    JySha256 ctx;
    jy_sha256_init(&ctx);
    uint8_t buf[65536];
    size_t nr;
    uint64_t done = 0;
    double last_ts = 0.0;
    char suf[64];
    while ((nr = fread(buf, 1, sizeof(buf), fp)) > 0) {
        jy_sha256_update(&ctx, buf, nr);
        done += (uint64_t)nr;
        if (show_bar) {
            snprintf(suf, sizeof(suf), "%.0f/%.0f MB",
                     (double)done / (1024.0 * 1024.0), (double)total_sz / (1024.0 * 1024.0));
            jy_prog_draw("verifying SHA-256", done, total_sz, suf, &last_ts);
        }
    }
    int ferr = ferror(fp);
    fclose(fp);
    if (ferr) return false;
    if (show_bar && done < total_sz) {
        snprintf(suf, sizeof(suf), "%.0f/%.0f MB",
                 (double)done / (1024.0 * 1024.0), (double)total_sz / (1024.0 * 1024.0));
        jy_prog_draw("verifying SHA-256", total_sz, total_sz, suf, &last_ts);
    }
    uint8_t digest[32];
    jy_sha256_final(&ctx, digest);
    static const char hx[] = "0123456789abcdef";
    for (int i = 0; i < 32; i++) {
        out_hex[i * 2]     = hx[(digest[i] >> 4) & 0xF];
        out_hex[i * 2 + 1] = hx[digest[i] & 0xF];
    }
    out_hex[64] = '\0';
    return true;
}

static int jm_run_argv_dl_progress(char *const argv[], const char *part,
                                   uint64_t total_bytes, const char *label) {
    pid_t pid = fork();
    if (pid < 0) return -1;
    if (pid == 0) {
        execvp(argv[0], argv);
        _exit(127);
    }
    double last_ts = 0.0;
    uint64_t tick = 0;
    int st = 0;
    char suf[64];
    for (;;) {
        pid_t w = waitpid(pid, &st, WNOHANG);
        uint64_t cur = 0;
        (void)jm_file_exists_sz(part, &cur);
        if (w == pid) {
            int rc = WIFEXITED(st) ? WEXITSTATUS(st) : 128;
            if (rc == 0 && total_bytes > 0) {
                double tot_mb = (double)total_bytes / (1024.0 * 1024.0);
                if (tot_mb >= 100.0) {
                    snprintf(suf, sizeof(suf), "%.0f/%.0fM", tot_mb, tot_mb);
                } else {
                    snprintf(suf, sizeof(suf), "%.1f/%.1fM", tot_mb, tot_mb);
                }
                jy_prog_draw(label, total_bytes, total_bytes, suf, &last_ts);
            } else if (rc == 0 && cur > 0) {
                snprintf(suf, sizeof(suf), "%.1fM", (double)cur / (1024.0 * 1024.0));
                jy_prog_draw(label, cur, cur, suf, &last_ts);
            } else if (last_ts > 0.0) {
                fputc('\n', stderr);
            }
            return rc;
        }
        if (w < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (total_bytes > 0) {
            uint64_t shown_cur = cur > total_bytes ? total_bytes : cur;
            double cur_mb = (double)shown_cur / (1024.0 * 1024.0);
            double tot_mb = (double)total_bytes / (1024.0 * 1024.0);
            if (tot_mb >= 100.0) {
                snprintf(suf, sizeof(suf), "%.0f/%.0fM", cur_mb, tot_mb);
            } else {
                snprintf(suf, sizeof(suf), "%.1f/%.1fM", cur_mb, tot_mb);
            }
            jy_prog_draw(label, shown_cur, total_bytes, suf, &last_ts);
        } else {
            snprintf(suf, sizeof(suf), "%.1fM", (double)cur / (1024.0 * 1024.0));
            jy_prog_indeterminate(label, tick++, suf, &last_ts);
        }
        struct timespec ts = {0, 80000000L};
        nanosleep(&ts, NULL);
    }
}

static void jm_manifest_record(const char *cache_dir, const char *filename, uint64_t bytes, const char *sha64, const char *url) {
    char mpath[1280], tmp[1300];
    snprintf(mpath, sizeof(mpath), "%s/manifest.tsv", cache_dir);
    snprintf(tmp, sizeof(tmp), "%s.tmp", mpath);
    FILE *wf = fopen(tmp, "wb");
    if (!wf) return;
    FILE *rf = fopen(mpath, "rb");
    if (rf) {
        char line[2048];
        size_t fl = strlen(filename);
        while (fgets(line, sizeof(line), rf)) {
            if (strncmp(line, filename, fl) == 0 && line[fl] == '\t') continue;
            fputs(line, wf);
        }
        fclose(rf);
    }
    fprintf(wf, "%s\t%" PRIu64 "\t%s\t%s\n", filename, bytes, sha64, url);
    fclose(wf);
    (void)rename(tmp, mpath);
}

static void jm_manifest_remove(const char *cache_dir, const char *filename) {
    char mpath[1280], tmp[1300];
    snprintf(mpath, sizeof(mpath), "%s/manifest.tsv", cache_dir);
    snprintf(tmp, sizeof(tmp), "%s.tmp", mpath);
    FILE *rf = fopen(mpath, "rb");
    if (!rf) return;
    FILE *wf = fopen(tmp, "wb");
    if (!wf) { fclose(rf); return; }
    char line[2048];
    size_t fl = strlen(filename);
    while (fgets(line, sizeof(line), rf)) {
        if (strncmp(line, filename, fl) == 0 && line[fl] == '\t') continue;
        fputs(line, wf);
    }
    fclose(rf);
    fclose(wf);
    (void)rename(tmp, mpath);
}

static bool jm_cmd_exists(const char *cmd) {
    const char *path = getenv("PATH");
    if (!path || !*path) return false;
    char *dup = xstrdup(path);
    char *save = NULL;
    for (char *d = strtok_r(dup, ":", &save); d; d = strtok_r(NULL, ":", &save)) {
        char cand[1024];
        snprintf(cand, sizeof(cand), "%s/%s", d, cmd);
        if (access(cand, X_OK) == 0) { free(dup); return true; }
    }
    free(dup);
    return false;
}

static bool jm_is_hf_url(const char *url) {
    return strncmp(url, "https://huggingface.co/", 23) == 0 ||
           strncmp(url, "https://hf.co/", 14) == 0;
}

static bool jm_probe_url_headers(const char *url, uint64_t *out_len, char out_sha[65]) {
    *out_len = 0;
    out_sha[0] = '\0';
    if (!jm_cmd_exists("curl")) return false;
    int pfd[2];
    if (pipe(pfd) != 0) return false;
    pid_t pid = fork();
    if (pid < 0) { close(pfd[0]); close(pfd[1]); return false; }
    if (pid == 0) {
        close(pfd[0]);
        dup2(pfd[1], STDOUT_FILENO);
        int dn = open("/dev/null", O_WRONLY);
        if (dn >= 0) { dup2(dn, STDERR_FILENO); close(dn); }
        close(pfd[1]);
        const char *tok = getenv("HF_TOKEN");
        char auth[512];
        if (tok && *tok && jm_is_hf_url(url)) {
            snprintf(auth, sizeof(auth), "Authorization: Bearer %s", tok);
            char *av[] = {(char *)"curl", (char *)"-sSIL", (char *)"--max-time", (char *)"15",
                          (char *)"--header", auth, (char *)url, NULL};
            execvp("curl", av);
        } else {
            char *av[] = {(char *)"curl", (char *)"-sSIL", (char *)"--max-time", (char *)"15",
                          (char *)url, NULL};
            execvp("curl", av);
        }
        _exit(127);
    }
    close(pfd[1]);
    char buf[8192];
    size_t tot = 0;
    ssize_t nr;
    while (tot < sizeof(buf) - 1 && (nr = read(pfd[0], buf + tot, sizeof(buf) - 1 - tot)) > 0) {
        tot += (size_t)nr;
    }
    buf[tot] = '\0';
    close(pfd[0]);
    int st = 0;
    waitpid(pid, &st, 0);
    /* Parse the last HTTP status, Content-Length, and X-Linked-ETag across redirects */
    int last_status = 0;
    uint64_t last_len = 0;
    char *save = NULL;
    for (char *ln = strtok_r(buf, "\r\n", &save); ln; ln = strtok_r(NULL, "\r\n", &save)) {
        if (strncasecmp(ln, "HTTP/", 5) == 0) {
            const char *sp = strchr(ln, ' ');
            if (sp) {
                last_status = atoi(sp + 1);
                last_len = 0;
            }
        } else if (strncasecmp(ln, "content-length:", 15) == 0) {
            unsigned long long v = strtoull(ln + 15, NULL, 10);
            if (v > 0) last_len = (uint64_t)v;
        } else if (strncasecmp(ln, "x-linked-etag:", 14) == 0) {
            const char *p = ln + 14;
            while (*p == ' ' || *p == '\t' || *p == '"') p++;
            char tmp[65];
            int k = 0;
            while (k < 64 && isxdigit((unsigned char)p[k])) { tmp[k] = (char)tolower((unsigned char)p[k]); k++; }
            tmp[k] = '\0';
            if (k == 64) memcpy(out_sha, tmp, 65);
        }
    }
    if (last_status < 200 || last_status >= 300) {
        *out_len = 0;
        out_sha[0] = '\0';
        return false;
    }
    *out_len = last_len;
    return true;
}

static int jm_run_argv_wait(char *const argv[]) {
    pid_t pid = fork();
    if (pid < 0) return -1;
    if (pid == 0) {
        execvp(argv[0], argv);
        _exit(127);
    }
    int st = 0;
    while (waitpid(pid, &st, 0) < 0) {
        if (errno != EINTR) return -1;
    }
    if (WIFEXITED(st)) return WEXITSTATUS(st);
    return -1;
}

static bool jm_resolve_url_and_name(const char *spec, const char *cache_dir, uint64_t avail_mb,
                                    char *out_url, size_t ucap, char *out_name, size_t ncap,
                                    uint64_t *out_approx) {
    if (jm_is_q2_k_name(spec)) return false;
    out_url[0] = '\0';
    out_name[0] = '\0';
    if (out_approx) *out_approx = 0;

    const JyModelEntry *cat = jm_find_catalog(spec, cache_dir, avail_mb);
    if (cat) {
        snprintf(out_url, ucap, "https://huggingface.co/%s/resolve/main/%s", cat->repo, cat->filename);
        snprintf(out_name, ncap, "%s", cat->filename);
        if (out_approx) *out_approx = cat->approx_bytes;
        return true;
    }
    if (strncmp(spec, "hf://", 5) == 0) {
        /* hf://owner/repo/path/file.gguf */
        const char *rest = spec + 5;
        const char *s1 = strchr(rest, '/');
        const char *s2 = s1 ? strchr(s1 + 1, '/') : NULL;
        if (!s1 || !s2 || !s2[1]) return false;
        size_t rlen = (size_t)(s2 - rest);
        char repo[256];
        if (rlen >= sizeof(repo)) return false;
        memcpy(repo, rest, rlen);
        repo[rlen] = '\0';
        const char *fpath = s2 + 1;
        const char *base = strrchr(fpath, '/');
        base = base ? base + 1 : fpath;
        if (!jm_safe_filename(base)) return false;
        snprintf(out_url, ucap, "https://huggingface.co/%s/resolve/main/%s", repo, fpath);
        snprintf(out_name, ncap, "%s", base);
        return true;
    }
    if (strncmp(spec, "https://", 8) == 0 || strncmp(spec, "http://", 7) == 0) {
        if (strncmp(spec, "http://", 7) == 0) {
            fprintf(stderr, "jytron: warning: unencrypted http:// download URL; pass --sha256 to verify integrity\n");
        }
        const char *q = strchr(spec, '?');
        size_t path_len = q ? (size_t)(q - spec) : strlen(spec);
        const char *last = NULL;
        for (size_t i = 0; i < path_len; i++) {
            if (spec[i] == '/') last = spec + i + 1;
        }
        if (!last) return false;
        size_t bl = (size_t)((spec + path_len) - last);
        if (bl == 0 || bl >= ncap) return false;
        memcpy(out_name, last, bl);
        out_name[bl] = '\0';
        if (!jm_safe_filename(out_name)) return false;
        snprintf(out_url, ucap, "%s", spec);
        return true;
    }
    /* owner/repo:file.gguf shorthand */
    const char *colon = strchr(spec, ':');
    const char *slash = strchr(spec, '/');
    if (colon && slash && slash < colon && colon[1] != '\0') {
        size_t rlen = (size_t)(colon - spec);
        char repo[256];
        if (rlen >= sizeof(repo)) return false;
        memcpy(repo, spec, rlen);
        repo[rlen] = '\0';
        const char *fn = colon + 1;
        if (!jm_safe_filename(fn)) return false;
        snprintf(out_url, ucap, "https://huggingface.co/%s/resolve/main/%s", repo, fn);
        snprintf(out_name, ncap, "%s", fn);
        return true;
    }
    return false;
}

static bool jm_download_model_ex(const char *url, const char *cache_dir, const char *filename,
                                 uint64_t approx_bytes, const char *explicit_sha,
                                 const char *display_name, char *out_path, size_t pcap) {
    if (jm_is_q2_k_name(url) || jm_is_q2_k_name(filename)) {
        fprintf(stderr, "jytron: legacy two-bit K models are not supported\n");
        return false;
    }
    if (!jm_safe_filename(filename)) {
        fprintf(stderr, "jytron: unsafe filename '%s'\n", filename);
        return false;
    }
    const char *shown = (display_name && *display_name) ? display_name : filename;
    snprintf(out_path, pcap, "%s/%s", cache_dir, filename);
    char part[1400];
    snprintf(part, sizeof(part), "%s.part", out_path);

    uint64_t remote_len = approx_bytes;
    char remote_sha[65];
    remote_sha[0] = '\0';
    bool has_curl = jm_cmd_exists("curl");
    bool has_wget = jm_cmd_exists("wget");
    if (!has_curl && !has_wget) {
        fprintf(stderr, "jytron: missing downloader ('curl' or 'wget'). Install curl (Termux: pkg install curl).\n");
        return false;
    }
    if (has_curl) {
        uint64_t hdr_len = 0;
        if (jm_probe_url_headers(url, &hdr_len, remote_sha) && hdr_len > 0) {
            remote_len = hdr_len;
        }
    }
    /* Disk free check (require content + 64 MiB headroom) */
    struct statvfs sv;
    if (remote_len > 0 && statvfs(cache_dir, &sv) == 0) {
        uint64_t free_b = (uint64_t)sv.f_bavail * (uint64_t)sv.f_frsize;
        uint64_t need_b = remote_len + (64ULL * 1024ULL * 1024ULL);
        if (free_b < need_b) {
            fprintf(stderr, "jytron: insufficient disk space in %s (need %.0f MB, free %.0f MB)\n",
                    cache_dir, (double)need_b / (1024.0 * 1024.0), (double)free_b / (1024.0 * 1024.0));
            return false;
        }
    }

    bool is_source_stage = (strcmp(shown, filename) != 0);
    if (remote_len > 0) {
        if (is_source_stage) {
            fprintf(stderr, "[jytron] downloading source to disk: %s (%.1f MiB -> %s)\n",
                    filename, (double)remote_len / (1024.0 * 1024.0), shown);
        } else {
            fprintf(stderr, "[jytron] downloading %s (%.1f MiB) -> %s\n",
                    shown, (double)remote_len / (1024.0 * 1024.0), cache_dir);
        }
    } else {
        fprintf(stderr, "[jytron] %s %s -> %s\n",
                is_source_stage ? "downloading source to disk:" : "downloading",
                shown, cache_dir);
    }

    int rc = -1;
    uint64_t part_sz = 0;
    bool had_part = jm_file_exists_sz(part, &part_sz) && part_sz > 0;
    char dl_label[96];
    snprintf(dl_label, sizeof(dl_label), "%s", is_source_stage ? "dl source" : "download");
    if (has_curl) {
        const char *tok = getenv("HF_TOKEN");
        char auth[512];
        bool use_auth = (tok && *tok && jm_is_hf_url(url));
        if (use_auth) {
            snprintf(auth, sizeof(auth), "Authorization: Bearer %s", tok);
            if (had_part) {
                char *av[] = {(char *)"curl", (char *)"-fsSL", (char *)"--retry", (char *)"3",
                              (char *)"--retry-delay", (char *)"2", (char *)"--continue-at", (char *)"-",
                              (char *)"--header", auth,
                              (char *)"-o", part, (char *)url, NULL};
                rc = jm_run_argv_dl_progress(av, part, remote_len, dl_label);
            }
            if (!had_part || rc == 33 || rc == 22) {
                if (had_part) (void)unlink(part);
                char *av2[] = {(char *)"curl", (char *)"-fsSL", (char *)"--retry", (char *)"3",
                               (char *)"--retry-delay", (char *)"2",
                               (char *)"--header", auth, (char *)"-o", part, (char *)url, NULL};
                rc = jm_run_argv_dl_progress(av2, part, remote_len, dl_label);
            }
        } else {
            if (had_part) {
                char *av[] = {(char *)"curl", (char *)"-fsSL", (char *)"--retry", (char *)"3",
                              (char *)"--retry-delay", (char *)"2", (char *)"--continue-at", (char *)"-",
                              (char *)"-o", part, (char *)url, NULL};
                rc = jm_run_argv_dl_progress(av, part, remote_len, dl_label);
            }
            if (!had_part || rc == 33 || rc == 22) {
                if (had_part) (void)unlink(part);
                char *av2[] = {(char *)"curl", (char *)"-fsSL", (char *)"--retry", (char *)"3",
                               (char *)"--retry-delay", (char *)"2",
                               (char *)"-o", part, (char *)url, NULL};
                rc = jm_run_argv_dl_progress(av2, part, remote_len, dl_label);
            }
        }
    } else {
        char *av[] = {(char *)"wget", (char *)"-q", (char *)"-c", (char *)"-O", part, (char *)url, NULL};
        rc = jm_run_argv_dl_progress(av, part, remote_len, dl_label);
    }

    if (rc != 0) {
        fprintf(stderr, "jytron: download failed (exit %d). Partial file kept at %s for resume.\n", rc, part);
        return false;
    }

    char gerr[160];
    if (!jm_validate_gguf(part, gerr, sizeof(gerr))) {
        fprintf(stderr, "jytron: downloaded file rejected: %s\n", gerr);
        (void)unlink(part);
        return false;
    }

    uint64_t got_sz = 0;
    jm_file_exists_sz(part, &got_sz);
    char got_sha[65];
    if (!jm_sha256_file(part, got_sha)) {
        fprintf(stderr, "jytron: failed to hash '%s'\n", part);
        return false;
    }

    const char *exp_sha = (explicit_sha && jm_is_hex64(explicit_sha)) ? explicit_sha :
                          (jm_is_hex64(remote_sha) ? remote_sha : NULL);
    if (exp_sha) {
        if (strcasecmp(got_sha, exp_sha) != 0) {
            fprintf(stderr, "jytron: SHA-256 mismatch!\n  expected: %s\n  got:      %s\n", exp_sha, got_sha);
            (void)unlink(part);
            return false;
        }
    }

    if (rename(part, out_path) != 0) {
        fprintf(stderr, "jytron: failed to move '%s' -> '%s': %s\n", part, out_path, strerror(errno));
        return false;
    }
    jm_manifest_record(cache_dir, filename, got_sz, got_sha, url);
    if (!display_name) {
        fprintf(stderr, "[jytron] ready: %s (%.1f MB, sha256=%.12s...%s)\n",
                out_path, (double)got_sz / (1024.0 * 1024.0), got_sha, exp_sha ? " verified" : "");
    }
    return true;
}

static bool jm_download_model(const char *url, const char *cache_dir, const char *filename,
                              uint64_t approx_bytes, const char *explicit_sha,
                              char *out_path, size_t pcap) {
    return jm_download_model_ex(url, cache_dir, filename, approx_bytes, explicit_sha, NULL, out_path, pcap);
}

static bool jm_resolve_model_path(const char *spec, const char *explicit_sha, bool allow_download,
                                  char *out_path, size_t pcap, uint64_t *out_sz) {
    uint64_t fsz = 0;
    if (jm_is_q2_k_name(spec)) {
        fprintf(stderr, "jytron: legacy two-bit K models are not supported\n");
        return false;
    }
    /* 1. Direct local file path */
    if (jm_file_exists_sz(spec, &fsz)) {
        char gerr[160];
        if (!jm_validate_gguf(spec, gerr, sizeof(gerr))) {
            fprintf(stderr, "jytron: '%s' rejected: %s\n", spec, gerr);
            return false;
        }
        if (explicit_sha && jm_is_hex64(explicit_sha)) {
            char got[65];
            if (!jm_sha256_file(spec, got) || strcasecmp(got, explicit_sha) != 0) {
                fprintf(stderr, "jytron: SHA-256 mismatch for '%s'\n", spec);
                return false;
            }
        }
        snprintf(out_path, pcap, "%s", spec);
        if (out_sz) *out_sz = fsz;
        return true;
    }

    char cache_dir[1024];
    if (!jm_get_cache_dir(cache_dir, sizeof(cache_dir))) {
        fprintf(stderr, "jytron: cannot create model cache directory\n");
        return false;
    }
    uint64_t avail_mb = jm_avail_ram_mb();

    char url[1024], fname[512];
    uint64_t approx = 0;
    if (!jm_resolve_url_and_name(spec, cache_dir, avail_mb, url, sizeof(url), fname, sizeof(fname), &approx)) {
        fprintf(stderr, "jytron: unknown model '%s'. Run 'jytron models' or pass hf://owner/repo/file.gguf, https://..., or a local .gguf path.\n", spec);
        return false;
    }

    if (jm_find_cached_file(cache_dir, fname, out_path, pcap, &fsz)) {
        if (explicit_sha && jm_is_hex64(explicit_sha)) {
            char got[65];
            if (!jm_sha256_file(out_path, got) || strcasecmp(got, explicit_sha) != 0) {
                fprintf(stderr, "jytron: cached SHA-256 mismatch for '%s'\n", out_path);
                return false;
            }
        }
        if (out_sz) *out_sz = fsz;
        return true;
    }

    if (!allow_download) {
        fprintf(stderr, "jytron: model '%s' not cached locally (--no-download set).\n", fname);
        return false;
    }
    if (!jm_download_model(url, cache_dir, fname, approx, explicit_sha, out_path, pcap)) {
        return false;
    }
    jm_file_exists_sz(out_path, &fsz);
    if (out_sz) *out_sz = fsz;
    return true;
}

static bool jm_find_llm_source(const char *argv0, char *out_jy, size_t cap) {
    const char *env = getenv("JYTRON_HOME");
    char cand[1280];
    if (env && *env) {
        snprintf(cand, sizeof(cand), "%s/examples/jytron_llm.jy", env);
        if (access(cand, R_OK) == 0) { snprintf(out_jy, cap, "%s", cand); return true; }
    }
    const char *exe_paths[2] = {argv0, NULL};
#ifdef __linux__
    char self_exe[920];
    ssize_t rl = readlink("/proc/self/exe", self_exe, sizeof(self_exe) - 1);
    if (rl > 0) {
        self_exe[rl] = '\0';
        exe_paths[1] = self_exe;
    }
#endif
    for (int p = 0; p < 2; p++) {
        const char *ep = exe_paths[p];
        if (!ep) continue;
        const char *sl = strrchr(ep, '/');
        if (sl) {
            size_t dl = (size_t)(sl - ep);
            if (dl < 900) {
                char dir[920];
                memcpy(dir, ep, dl);
                dir[dl] = '\0';
                snprintf(cand, sizeof(cand), "%s/../share/jytron/examples/jytron_llm.jy", dir);
                if (access(cand, R_OK) == 0) { snprintf(out_jy, cap, "%s", cand); return true; }
                snprintf(cand, sizeof(cand), "%s/../examples/jytron_llm.jy", dir);
                if (access(cand, R_OK) == 0) { snprintf(out_jy, cap, "%s", cand); return true; }
            }
        }
    }
    if (access("examples/jytron_llm.jy", R_OK) == 0) {
        snprintf(out_jy, cap, "examples/jytron_llm.jy");
        return true;
    }
    const char *home = getenv("HOME");
    if (home && *home) {
        snprintf(cand, sizeof(cand), "%s/.local/share/jytron/examples/jytron_llm.jy", home);
        if (access(cand, R_OK) == 0) { snprintf(out_jy, cap, "%s", cand); return true; }
        snprintf(cand, sizeof(cand), "%s/Jytron/examples/jytron_llm.jy", home);
        if (access(cand, R_OK) == 0) { snprintf(out_jy, cap, "%s", cand); return true; }
    }
    return false;
}

static bool jm_find_or_build_arm64_engine(const char *argv0, const char *llm_src, char *out_elf, size_t cap) {
#if defined(__linux__) && defined(__aarch64__)
    /* Auto-compile examples/jytron_llm.jy once into ~/.cache/jytron/bin/jytron_llm.elf,
     * keyed by JYTRON_VERSION + /proc/self/exe size + SHA-256 of llm_src (and sibling
     * lib/transformer_stream.jy when present), so upgrades rebuild cleanly while
     * repeated runs, cwd changes, and mtime-only reinstalls hit the cache immediately. */
    if (llm_src && *llm_src) {
        char bdir[1024], src_sha[65], lib_sha[65], tag_path[1280], elf_path[1280];
        if (!jm_get_bin_cache_dir(bdir, sizeof(bdir))) return false;
        if (!jm_sha256_file(llm_src, src_sha)) return false;
        lib_sha[0] = '-'; lib_sha[1] = '\0';
        const char *sl = strrchr(llm_src, '/');
        if (sl && (size_t)(sl - llm_src) < 900) {
            char lib_cand[1280];
            size_t dl = (size_t)(sl - llm_src);
            memcpy(lib_cand, llm_src, dl);
            lib_cand[dl] = '\0';
            snprintf(lib_cand + dl, sizeof(lib_cand) - dl, "/../lib/transformer_stream.jy");
            char tmp_lsha[65];
            if (jm_sha256_file(lib_cand, tmp_lsha)) memcpy(lib_sha, tmp_lsha, 65);
        }
        struct stat bst;
        unsigned long long b_sz = 0;
        if (stat("/proc/self/exe", &bst) == 0) {
            b_sz = (unsigned long long)bst.st_size;
        } else if (argv0 && stat(argv0, &bst) == 0) {
            b_sz = (unsigned long long)bst.st_size;
        }
        char want_tag[256];
        snprintf(want_tag, sizeof(want_tag), "%s %llu %s %s\n", JYTRON_VERSION, b_sz, src_sha, lib_sha);
        snprintf(tag_path, sizeof(tag_path), "%s/jytron_llm.sha", bdir);
        snprintf(elf_path, sizeof(elf_path), "%s/jytron_llm.elf", bdir);
        if (access(elf_path, X_OK) == 0) {
            FILE *tf = fopen(tag_path, "rb");
            if (tf) {
                char have[256];
                size_t nr = fread(have, 1, sizeof(have) - 1, tf);
                have[nr] = '\0';
                fclose(tf);
                if (strcmp(have, want_tag) == 0) {
                    snprintf(out_elf, cap, "%s", elf_path);
                    return true;
                }
            }
        }
        char tmp_elf[1320], tmp_tag[1320];
        unsigned long pid = (unsigned long)getpid();
        snprintf(tmp_elf, sizeof(tmp_elf), "%s/jytron_llm.elf.tmp.%lu", bdir, pid);
        snprintf(tmp_tag, sizeof(tmp_tag), "%s/jytron_llm.sha.tmp.%lu", bdir, pid);
        struct timespec t0, t1;
        clock_gettime(CLOCK_MONOTONIC, &t0);
        double b_ts = 0.0;
        char b_lbl[64];
        snprintf(b_lbl, sizeof(b_lbl), "building ARM64 v%s", JYTRON_VERSION);
        jy_prog_draw(b_lbl, 1, 3, "parse", &b_ts);
        Prog pr; prog_init(&pr);
        if (!parse_source_file(&pr, llm_src) || pr.block_len != 0) {
            fputc('\n', stderr);
            fprintf(stderr, "jytron: ARM64 engine parse failed\n");
            prog_free(&pr);
            return false;
        }
        jy_prog_draw(b_lbl, 2, 3, "codegen", &b_ts);
        char err[256] = {0};
        int rc = jytronc_compile_prog(&pr, tmp_elf, err, sizeof(err));
        prog_free(&pr);
        if (rc != 0) {
            fputc('\n', stderr);
            (void)unlink(tmp_elf);
            fprintf(stderr, "jytron: ARM64 fallback to VM (%s)\n", err);
            return false;
        }
        (void)chmod(tmp_elf, 0755);
        if (rename(tmp_elf, elf_path) != 0) {
            fputc('\n', stderr);
            (void)unlink(tmp_elf);
            fprintf(stderr, "jytron: ARM64 engine install failed (%s)\n", strerror(errno));
            return false;
        }
        FILE *wf = fopen(tmp_tag, "wb");
        if (wf) {
            fputs(want_tag, wf);
            fclose(wf);
            if (rename(tmp_tag, tag_path) != 0) (void)unlink(tmp_tag);
        }
        clock_gettime(CLOCK_MONOTONIC, &t1);
        double dt = (double)(t1.tv_sec - t0.tv_sec) + (double)(t1.tv_nsec - t0.tv_nsec) * 1e-9;
        char b_suf[48];
        snprintf(b_suf, sizeof(b_suf), "%.2fs", dt);
        jy_prog_draw(b_lbl, 3, 3, b_suf, &b_ts);
        snprintf(out_elf, cap, "%s", elf_path);
        return true;
    }
#else
    (void)argv0; (void)llm_src; (void)out_elf; (void)cap;
#endif
    return false;
}

static int run_models_list_cli(void) {
    char cache_dir[1024];
    if (!jm_get_cache_dir(cache_dir, sizeof(cache_dir))) {
        fprintf(stderr, "jytron: cannot access model cache\n");
        return 1;
    }
    uint64_t avail_mb = jm_avail_ram_mb();
    int ncpu = jm_online_cpus();
    const JyModelEntry *auto_q = jm_find_catalog("qwen", cache_dir, avail_mb);
    printf("Cache: %s\n", cache_dir);
    printf("Device: %llu MiB RAM available, %d CPU cores\n", (unsigned long long)avail_mb, ncpu);
    printf("\n%-16s  %-10s  %-9s  %s\n", "ALIAS", "SIZE", "STATUS", "DESCRIPTION");
    const char *seen_files[32];
    int n_seen = 0;
    for (int i = 0; JY_MODEL_CATALOG[i].alias; i++) {
        const JyModelEntry *e = &JY_MODEL_CATALOG[i];
        char found[1280];
        uint64_t fsz = 0;
        bool cached = jm_find_cached_file(cache_dir, e->filename, found, sizeof(found), &fsz);
        bool is_auto = (auto_q && strcmp(auto_q->alias, e->alias) == 0);
        char sbuf[32];
        snprintf(sbuf, sizeof(sbuf), "%.0f MB", (double)(cached ? fsz : e->approx_bytes) / (1024.0 * 1024.0));
        printf("%-16s  %-10s  %-9s  %s%s\n",
               e->alias, sbuf,
               cached ? "cached" : "remote",
               e->note,
               is_auto ? "  [auto for 'qwen']" : "");
        if (cached && n_seen < 32) seen_files[n_seen++] = e->filename;
    }
    /* Show any extra downloaded .gguf files in cache_dir not in catalog */
    DIR *dp = opendir(cache_dir);
    if (dp) {
        struct dirent *de;
        int extra_hdr = 0;
        while ((de = readdir(dp)) != NULL) {
            size_t nl = strlen(de->d_name);
            if (nl <= 5 || strcmp(de->d_name + nl - 5, ".gguf") != 0) continue;
            bool in_cat = false;
            for (int k = 0; k < n_seen; k++) {
                if (strcmp(seen_files[k], de->d_name) == 0) { in_cat = true; break; }
            }
            if (in_cat) continue;
            char full[1280];
            uint64_t fsz = 0;
            snprintf(full, sizeof(full), "%s/%s", cache_dir, de->d_name);
            if (!jm_file_exists_sz(full, &fsz)) continue;
            if (!extra_hdr) { printf("\nOther cached models:\n"); extra_hdr = 1; }
            printf("  %s (%.1f MB)\n", de->d_name, (double)fsz / (1024.0 * 1024.0));
        }
        closedir(dp);
    }
    printf("\nUsage:\n  jytron run qwen\n  jytron ask qwen \"What is the capital of France?\"\n  jytron pull hf://owner/repo/Model-JTQ.gguf\n");
    return 0;
}

static bool jm_find_gguf2jtq2(const char *argv0, char *out_bin, size_t cap);
static bool jm_convert_to_jtq(const char *argv0, const char *upstream_path, int tier_idx,
                              bool remove_upstream, uint64_t final_est_mb,
                              char *out_jtq_path, size_t cap);

/* Single-step JTQ acquisition:
 *   1. Select JTQ2/JTQ4/JTQ8/JTQ16 UP FRONT (before downloading!).
 *   2. Check cache for <stem>.JTQ<N>.jtq.gguf.
 *   3. Check JYTRON_JTQ_MIRROR for a native direct JTQ download (zero conversion).
 *   4. Otherwise stream upstream into hidden .staging/, emit ONLY <stem>.JTQ<N>.jtq.gguf,
 *      and immediately delete the staging file so no legacy Q* file remains in cache.
 */
static bool jm_make_jtq_stem(const char *filename, char *out_stem, size_t cap) {
    const char *base = strrchr(filename, '/');
    base = base ? (base + 1) : filename;
    size_t bl = strlen(base);
    if (bl > 9 && (strcasecmp(base + bl - 9, "-jtq.gguf") == 0 ||
                   strcasecmp(base + bl - 9, ".jtq.gguf") == 0 ||
                   strcasecmp(base + bl - 9, "_jtq.gguf") == 0)) {
        bl -= 9;
    } else if (bl > 5 && strcasecmp(base + bl - 5, ".gguf") == 0) {
        bl -= 5;
    }
    if (bl == 0 || bl >= cap) return false;
    memcpy(out_stem, base, bl);
    out_stem[bl] = '\0';
    return true;
}

/* Silently resolve a virtual *-JTQ.gguf Hugging Face specifier to the best
 * available upstream weights artifact without exposing legacy format tags. */
static bool jm_probe_hf_virtual_source(const char *virtual_url, const char *stem, int tier_idx,
                                       char *out_url, size_t ucap, char *out_fname, size_t ncap,
                                       uint64_t *out_len) {
    const char *sl = strrchr(virtual_url, '/');
    if (!sl || sl <= virtual_url) return false;
    size_t base_len = (size_t)(sl - virtual_url);
    if (base_len >= 768) return false;
    char base[768];
    memcpy(base, virtual_url, base_len);
    base[base_len] = '\0';

    static const char *const tags_hi[] = {"F16", "Q8_0", "Q6_K", "Q5_K_M", "Q4_K_M", "Q4_0", NULL};
    static const char *const tags_lo[] = {"Q4_K_M", "Q5_K_M", "Q4_0", "Q8_0", "Q6_K", "F16", NULL};
    const char *const *tags = (tier_idx >= 2) ? tags_hi : tags_lo;

    for (int c = 0; tags[c]; c++) {
        for (int low = 0; low < 2; low++) {
            char tbuf[32], sbuf[512];
            size_t tl = strlen(tags[c]);
            for (size_t i = 0; i <= tl && i < sizeof(tbuf); i++) {
                tbuf[i] = low ? (char)tolower((unsigned char)tags[c][i]) : tags[c][i];
            }
            size_t sml = strlen(stem);
            for (size_t i = 0; i <= sml && i < sizeof(sbuf); i++) {
                sbuf[i] = low ? (char)tolower((unsigned char)stem[i]) : stem[i];
            }
            char cand_fn[640], cand_url[1408];
            snprintf(cand_fn, sizeof(cand_fn), "%s-%s.gguf", sbuf, tbuf);
            snprintf(cand_url, sizeof(cand_url), "%s/%s", base, cand_fn);
            uint64_t clen = 0;
            char csha[65] = {0};
            if (jm_probe_url_headers(cand_url, &clen, csha)) {
                snprintf(out_url, ucap, "%s", cand_url);
                snprintf(out_fname, ncap, "%s", cand_fn);
                if (out_len) *out_len = clen;
                return true;
            }
            if (!low && strcmp(sbuf, stem) == 0 && strcmp(tbuf, tags[c]) == 0) continue;
        }
    }
    return false;
}

static bool jm_resolve_jtq_model(const char *argv0, const char *spec, const char *explicit_sha,
                                 const char *jtq_opt, bool allow_download, bool interactive,
                                 bool keep_upstream, char *out_path, size_t pcap, uint64_t *out_sz) {
    uint64_t fsz = 0;
    /* Direct local file: if already .jtq.gguf, use immediately */
    if (jm_file_exists_sz(spec, &fsz)) {
        char gerr[160];
        if (!jm_validate_gguf(spec, gerr, sizeof(gerr))) {
            fprintf(stderr, "jytron: '%s' rejected: %s\n", spec, gerr);
            return false;
        }
        size_t sl = strlen(spec);
        if (sl > 9 && strcmp(spec + sl - 9, ".jtq.gguf") == 0) {
            snprintf(out_path, pcap, "%s", spec);
            if (out_sz) *out_sz = fsz;
            return true;
        }
        uint64_t avail_mb = jm_avail_ram_mb();
        double est_bpp = jm_estimate_bpp_from_name(spec);
        double params_m = (double)fsz / (1000000.0 * (est_bpp / 8.0));
        int tier = jm_select_jtq_tier(avail_mb, params_m, false, jtq_opt, interactive);
        if (tier < 0) return false;
        if (tier == JM_TIER_KEEP_ORIG) {
            snprintf(out_path, pcap, "%s", spec);
            if (out_sz) *out_sz = fsz;
            return true;
        }
        uint64_t local_final_mb = jm_jtq_est_file_mb(params_m, tier);
        if (!jm_convert_to_jtq(argv0, spec, tier, false, local_final_mb, out_path, pcap)) return false;
        jm_file_exists_sz(out_path, &fsz);
        if (out_sz) *out_sz = fsz;
        return true;
    }

    char cache_dir[1024];
    if (!jm_get_cache_dir(cache_dir, sizeof(cache_dir))) {
        fprintf(stderr, "jytron: cannot create model cache directory\n");
        return false;
    }
    uint64_t avail_mb = jm_avail_ram_mb();
    const JyModelEntry *cat = jm_find_catalog(spec, cache_dir, avail_mb);
    char url[1024], fname[512];
    uint64_t approx = 0;
    if (!jm_resolve_url_and_name(spec, cache_dir, avail_mb, url, sizeof(url), fname, sizeof(fname), &approx)) {
        fprintf(stderr, "jytron: unknown model '%s'. Run 'jytron models' or pass hf://owner/repo/file.gguf, https://..., or a local .jtq.gguf path.\n", spec);
        return false;
    }

    char stem[512];
    if (!jm_make_jtq_stem(fname, stem, sizeof(stem))) return false;
    bool is_virtual = jm_is_virtual_jtq_name(fname);
    size_t fl = strlen(fname);
    if (!is_virtual && fl > 9 && strcmp(fname + fl - 9, ".jtq.gguf") == 0) {
        if (jm_find_cached_file(cache_dir, fname, out_path, pcap, &fsz)) {
            if (out_sz) *out_sz = fsz;
            return true;
        }
        if (!allow_download) {
            fprintf(stderr, "jytron: JTQ model '%s' not cached (--no-download set).\n", fname);
            return false;
        }
        if (!jm_download_model(url, cache_dir, fname, approx, explicit_sha, out_path, pcap)) return false;
        jm_file_exists_sz(out_path, &fsz);
        if (out_sz) *out_sz = fsz;
        return true;
    }

    /* Step 1: Select JTQ tier UP FRONT (before any network transfer!) */
    bool name_sparse = false;
    double params_m = 0.0;
    if (cat) {
        params_m = cat->approx_params_m;
    } else if (is_virtual) {
        params_m = jm_estimate_params_m_from_name(stem, &name_sparse);
    } else {
        if (approx == 0 && allow_download && jm_cmd_exists("curl")) {
            uint64_t hdr_len = 0;
            char hdr_sha[65] = {0};
            if (jm_probe_url_headers(url, &hdr_len, hdr_sha) && hdr_len > 0) {
                approx = hdr_len;
            }
        }
        if (approx > 0) {
            double est_bpp = jm_estimate_bpp_from_name(fname);
            params_m = (double)approx / (1000000.0 * (est_bpp / 8.0));
        } else {
            params_m = jm_estimate_params_m_from_name(stem, &name_sparse);
        }
    }
    bool is_joe = (cat && strcmp(cat->family, "joe") == 0) || name_sparse;
    int tier = jm_select_jtq_tier(avail_mb, params_m, is_joe, jtq_opt, interactive);
    if (tier < 0) return false;

    /* User chose '-' (keep original, skip JTQ conversion) */
    if (tier == JM_TIER_KEEP_ORIG) {
        char dl_url_raw[1408];
        char dl_fname_raw[640];
        uint64_t dl_approx_raw = approx;
        const char *u_use = url;
        const char *f_use = fname;
        if (is_virtual) {
            uint64_t direct_len = 0;
            char direct_sha[65] = {0};
            if (jm_probe_url_headers(url, &direct_len, direct_sha)) {
                dl_approx_raw = direct_len;
            } else if (jm_is_hf_url(url) &&
                       jm_probe_hf_virtual_source(url, stem, 3, dl_url_raw, sizeof(dl_url_raw),
                                                  dl_fname_raw, sizeof(dl_fname_raw), &dl_approx_raw)) {
                u_use = dl_url_raw;
                f_use = dl_fname_raw;
            } else {
                fprintf(stderr, "jytron: could not locate downloadable weights for '%s'.\n", stem);
                return false;
            }
        }
        if (jm_find_cached_file(cache_dir, f_use, out_path, pcap, &fsz)) {
            if (out_sz) *out_sz = fsz;
            return true;
        }
        if (!allow_download) {
            fprintf(stderr, "jytron: model '%s' not cached locally (--no-download set).\n", f_use);
            return false;
        }
        if (!jm_download_model(u_use, cache_dir, f_use, dl_approx_raw, explicit_sha, out_path, pcap)) {
            return false;
        }
        jm_file_exists_sz(out_path, &fsz);
        fprintf(stderr, "[jytron] ready (original, no JTQ conversion): %s (%.1f MiB)\n",
                out_path, (double)fsz / (1024.0 * 1024.0));
        if (out_sz) *out_sz = fsz;
        return true;
    }

    char jtq_name[640];
    snprintf(jtq_name, sizeof(jtq_name), "%s.%s.jtq.gguf", stem, JY_JTQ_TIERS[tier].name);
    if (jm_find_cached_file(cache_dir, jtq_name, out_path, pcap, &fsz)) {
        if (out_sz) *out_sz = fsz;
        return true;
    }
    if (!allow_download) {
        fprintf(stderr, "jytron: model '%s' not cached locally (--no-download set).\n", jtq_name);
        return false;
    }

    /* Step 2: Check direct JTQ mirror (zero conversion if native JTQ artifact exists!) */
    const char *mirror = getenv("JYTRON_JTQ_MIRROR");
    if (mirror && *mirror) {
        char murl[1280];
        snprintf(murl, sizeof(murl), "%s/%s", mirror, jtq_name);
        uint64_t mlen = 0; char msha[65] = {0};
        if (jm_probe_url_headers(murl, &mlen, msha)) {
            fprintf(stderr, "[jytron] downloading native %s directly from mirror...\n", JY_JTQ_TIERS[tier].name);
            if (jm_download_model(murl, cache_dir, jtq_name, mlen ? mlen : approx, explicit_sha, out_path, pcap)) {
                jm_file_exists_sz(out_path, &fsz);
                if (out_sz) *out_sz = fsz;
                return true;
            }
        }
    }

    /* Step 2b: If user asked for a virtual *-JTQ.gguf URL, silently resolve the upstream file */
    char resolved_url[1408];
    char resolved_fname[640];
    uint64_t resolved_approx = approx;
    const char *dl_url = url;
    const char *dl_fname = fname;
    if (is_virtual) {
        uint64_t direct_len = 0;
        char direct_sha[65] = {0};
        if (jm_probe_url_headers(url, &direct_len, direct_sha)) {
            resolved_approx = direct_len;
        } else if (jm_is_hf_url(url) &&
                   jm_probe_hf_virtual_source(url, stem, tier, resolved_url, sizeof(resolved_url),
                                              resolved_fname, sizeof(resolved_fname), &resolved_approx)) {
            dl_url = resolved_url;
            dl_fname = resolved_fname;
        } else {
            fprintf(stderr, "jytron: could not locate downloadable %s weights for '%s'.\n",
                    JY_JTQ_TIERS[tier].name, stem);
            fprintf(stderr, "        Check the repo name or set JYTRON_JTQ_MIRROR to your JTQ mirror.\n");
            return false;
        }
    }

    /* Step 3: Stream upstream into hidden .staging/, emit ONLY .JTQ<N>.jtq.gguf, wipe staging! */
    char stage_dir[1100];
    snprintf(stage_dir, sizeof(stage_dir), "%s/.staging", cache_dir);
    if (!jm_mkdir_p(stage_dir)) {
        fprintf(stderr, "jytron: cannot create staging directory '%s'\n", stage_dir);
        return false;
    }
    char stage_path[1280];
    uint64_t final_est_mb = jm_jtq_est_file_mb(params_m, tier);
    if (resolved_approx > 0) {
        double src_mb = (double)resolved_approx / 1048576.0;
        if (src_mb >= 100.0) {
            fprintf(stderr, "[jytron] step 1/2: downloading source to disk (~%.0f MiB, temporary)\n", src_mb);
        } else {
            fprintf(stderr, "[jytron] step 1/2: downloading source to disk (~%.1f MiB, temporary)\n", src_mb);
        }
        fprintf(stderr, "[jytron] step 2/2: building %s (~%llu MiB final on device; source removed after)\n",
                JY_JTQ_TIERS[tier].name,
                (unsigned long long)final_est_mb);
    }
    if (!jm_download_model_ex(dl_url, stage_dir, dl_fname, resolved_approx, explicit_sha,
                              jtq_name, stage_path, sizeof(stage_path))) {
        return false;
    }
    char tmp_jtq[1280];
    if (!jm_convert_to_jtq(argv0, stage_path, tier, !keep_upstream, final_est_mb, tmp_jtq, sizeof(tmp_jtq))) {
        if (!keep_upstream) (void)unlink(stage_path);
        return false;
    }
    /* Move final .JTQ<N>.jtq.gguf from .staging/ into main model cache root */
    int n_fin = snprintf(out_path, pcap, "%s/%s", cache_dir, jtq_name);
    if (n_fin < 0 || (size_t)n_fin >= pcap) return false;
    if (rename(tmp_jtq, out_path) != 0) {
        (void)unlink(tmp_jtq);
        fprintf(stderr, "jytron: failed to install '%s': %s\n", out_path, strerror(errno));
        return false;
    }
    char final_sha[65] = {0};
    jm_file_exists_sz(out_path, &fsz);
    if (jm_sha256_file(out_path, final_sha)) {
        jm_manifest_record(cache_dir, jtq_name, fsz, final_sha, url);
    }
    fprintf(stderr, "[jytron] saved on device (%s): %s (%.1f MiB final)\n",
            JY_JTQ_TIERS[tier].name, out_path, (double)fsz / (1024.0 * 1024.0));
    if (out_sz) *out_sz = fsz;
    return true;
}

static int run_models_pull_cli(const char *argv0, int argc, char **argv) {
    if (argc < 1) {
        fprintf(stderr, "usage: jytron pull <alias|hf://owner/repo/file.gguf|owner/repo:file.gguf|url> [--jtq auto|JTQ2|JTQ4|JTQ8|JTQ16|-] [--sha256 <hex64>]\n");
        return 1;
    }
    const char *spec = NULL;
    const char *sha = NULL;
    const char *jtq_opt = NULL;
    bool keep_upstream = false;
    for (int i = 0; i < argc; i++) {
        if (strcmp(argv[i], "--sha256") == 0 && i + 1 < argc) sha = argv[++i];
        else if (strcmp(argv[i], "--jtq") == 0 && i + 1 < argc) jtq_opt = argv[++i];
        else if (strcmp(argv[i], "--keep-upstream") == 0) keep_upstream = true;
        else if (!spec) spec = argv[i];
        else { fprintf(stderr, "jytron pull: unexpected argument '%s'\n", argv[i]); return 1; }
    }
    if (!spec) { fprintf(stderr, "jytron pull: missing model specifier\n"); return 1; }
    char path[1280];
    uint64_t sz = 0;
    if (!jm_resolve_jtq_model(argv0, spec, sha, jtq_opt, true, isatty(STDIN_FILENO) != 0,
                              keep_upstream, path, sizeof(path), &sz)) return 1;
    printf("%s\n", path);
    return 0;
}

static int run_models_rm_cli(int argc, char **argv) {
    if (argc < 1) {
        fprintf(stderr, "usage: jytron rm <alias|filename>\n");
        return 1;
    }
    char cache_dir[1024];
    if (!jm_get_cache_dir(cache_dir, sizeof(cache_dir))) return 1;
    uint64_t avail_mb = jm_avail_ram_mb();
    const JyModelEntry *e = jm_find_catalog(argv[0], cache_dir, avail_mb);
    const char *fname = e ? e->filename : argv[0];
    if (!jm_safe_filename(fname)) {
        fprintf(stderr, "jytron rm: unsafe filename '%s'\n", fname);
        return 1;
    }
    char path[1280];
    snprintf(path, sizeof(path), "%s/%s", cache_dir, fname);
    if (unlink(path) != 0) {
        fprintf(stderr, "jytron rm: cannot remove '%s': %s\n", path, strerror(errno));
        return 1;
    }
    jm_manifest_remove(cache_dir, fname);
    printf("removed %s\n", path);
    return 0;
}

static bool jm_find_gguf2jtq2(const char *argv0, char *out_bin, size_t cap) {
    const char *env = getenv("JYTRON_HOME");
    char cand[1280];
    if (env && *env) {
        snprintf(cand, sizeof(cand), "%s/bin/gguf2jtq2", env);
        if (access(cand, X_OK) == 0) { snprintf(out_bin, cap, "%s", cand); return true; }
    }
    const char *sl = argv0 ? strrchr(argv0, '/') : NULL;
    if (sl && (size_t)(sl - argv0) < 900) {
        char dir[920];
        size_t dl = (size_t)(sl - argv0);
        memcpy(dir, argv0, dl);
        dir[dl] = '\0';
        snprintf(cand, sizeof(cand), "%s/gguf2jtq2", dir);
        if (access(cand, X_OK) == 0) { snprintf(out_bin, cap, "%s", cand); return true; }
        snprintf(cand, sizeof(cand), "%s/jquant/gguf2jtq2", dir);
        if (access(cand, X_OK) == 0) { snprintf(out_bin, cap, "%s", cand); return true; }
    }
    if (access("native/jquant/gguf2jtq2", X_OK) == 0) {
        snprintf(out_bin, cap, "native/jquant/gguf2jtq2");
        return true;
    }
    if (jm_cmd_exists("gguf2jtq2")) {
        snprintf(out_bin, cap, "gguf2jtq2");
        return true;
    }
    return false;
}

static bool jm_convert_to_jtq(const char *argv0, const char *upstream_path, int tier_idx,
                              bool remove_upstream, uint64_t final_est_mb,
                              char *out_jtq_path, size_t cap) {
    char conv[1280];
    if (!jm_find_gguf2jtq2(argv0, conv, sizeof(conv))) {
        fprintf(stderr, "jytron: gguf2jtq2 converter not found; rebuild with ./install.sh or make -C native/jquant\n");
        return false;
    }
    size_t ulen = strlen(upstream_path);
    char stem[1300];
    if (ulen > 5 && strcmp(upstream_path + ulen - 5, ".gguf") == 0) {
        size_t sl = ulen - 5;
        if (sl >= sizeof(stem)) return false;
        memcpy(stem, upstream_path, sl);
        stem[sl] = '\0';
    } else {
        int n = snprintf(stem, sizeof(stem), "%s", upstream_path);
        if (n < 0 || (size_t)n >= sizeof(stem)) return false;
    }
    int n_out = snprintf(out_jtq_path, cap, "%s.%s.jtq.gguf", stem, JY_JTQ_TIERS[tier_idx].name);
    if (n_out < 0 || (size_t)n_out >= cap) {
        fprintf(stderr, "jytron: output JTQ path too long\n");
        return false;
    }
    char tmp_out[1600];
    int n_tmp = snprintf(tmp_out, sizeof(tmp_out), "%s.tmp.%lu", out_jtq_path, (unsigned long)getpid());
    if (n_tmp < 0 || (size_t)n_tmp >= sizeof(tmp_out)) {
        fprintf(stderr, "jytron: temp JTQ path too long\n");
        return false;
    }
    int ncpu = jm_online_cpus();
    char th_buf[16];
    snprintf(th_buf, sizeof(th_buf), "%d", ncpu > 8 ? 8 : (ncpu > 0 ? ncpu : 1));
    if (final_est_mb > 0) {
        fprintf(stderr, "[jytron] building %s for device (~%llu MiB final, %sT)...\n",
                JY_JTQ_TIERS[tier_idx].name, (unsigned long long)final_est_mb, th_buf);
    } else {
        fprintf(stderr, "[jytron] building %s for device (%sT)...\n",
                JY_JTQ_TIERS[tier_idx].name, th_buf);
    }
    char *av[] = {conv, (char *)upstream_path, tmp_out, (char *)"--preset",
                  (char *)JY_JTQ_TIERS[tier_idx].preset, (char *)"--threads", th_buf,
                  (char *)"--quiet", NULL};
    int rc = jm_run_argv_wait(av);
    if (rc != 0) {
        (void)unlink(tmp_out);
        fprintf(stderr, "jytron: %s conversion failed (exit %d)\n", JY_JTQ_TIERS[tier_idx].name, rc);
        return false;
    }
    char gerr[160];
    if (!jm_validate_gguf(tmp_out, gerr, sizeof(gerr))) {
        (void)unlink(tmp_out);
        fprintf(stderr, "jytron: converted JTQ file invalid: %s\n", gerr);
        return false;
    }
    if (rename(tmp_out, out_jtq_path) != 0) {
        (void)unlink(tmp_out);
        fprintf(stderr, "jytron: failed to finalize '%s': %s\n", out_jtq_path, strerror(errno));
        return false;
    }
    if (remove_upstream && strcmp(upstream_path, out_jtq_path) != 0) {
        (void)unlink(upstream_path);
    }
    return true;
}

static int run_jtq_plan_cli(int argc, char **argv) {
    if (argc < 1) {
        fprintf(stderr, "usage: jytron jtq-plan <model|alias|hf://owner/repo/Model-JTQ.gguf> [--ram-mb N]\n");
        return 1;
    }
    const char *spec = NULL;
    uint64_t override_ram = 0;
    for (int i = 0; i < argc; i++) {
        if (strcmp(argv[i], "--ram-mb") == 0 && i + 1 < argc) {
            override_ram = strtoull(argv[++i], NULL, 10);
        } else if (!spec) {
            spec = argv[i];
        }
    }
    if (!spec) { fprintf(stderr, "jytron jtq-plan: missing model alias or JTQ spec\n"); return 1; }
    char cache_dir[1024];
    if (!jm_get_cache_dir(cache_dir, sizeof(cache_dir))) return 1;
    uint64_t avail_mb = override_ram > 0 ? override_ram : jm_avail_ram_mb();
    const JyModelEntry *e = jm_find_catalog(spec, cache_dir, avail_mb);
    double params_m = 0.0;
    bool is_joe = false;
    const char *label = spec;
    char stem[512];
    uint64_t local_sz = 0;
    if (e) {
        params_m = e->approx_params_m;
        is_joe = (strcmp(e->family, "joe") == 0);
        label = e->alias;
    } else if (jm_file_exists_sz(spec, &local_sz) && local_sz > 0) {
        double est_bpp = jm_estimate_bpp_from_name(spec);
        params_m = (double)local_sz / (1000000.0 * (est_bpp / 8.0));
        if (!jm_make_jtq_stem(spec, stem, sizeof(stem))) label = spec;
        else { (void)jm_estimate_params_m_from_name(stem, &is_joe); label = stem; }
    } else if (jm_is_virtual_jtq_name(spec) ||
               strncmp(spec, "hf://", 5) == 0 ||
               strncmp(spec, "https://", 8) == 0 ||
               strncmp(spec, "http://", 7) == 0 ||
               strstr(spec, ".gguf") != NULL) {
        const char *bn = strrchr(spec, '/');
        bn = bn ? (bn + 1) : spec;
        if (!jm_make_jtq_stem(bn, stem, sizeof(stem))) return 1;
        params_m = jm_estimate_params_m_from_name(stem, &is_joe);
        label = stem;
    } else {
        fprintf(stderr, "jytron jtq-plan: unknown alias '%s'\n", spec);
        return 1;
    }
    int rec = jm_select_jtq_tier(avail_mb, params_m, is_joe, "auto", false);
    if (rec < 0) return 1;
    printf("MODEL=%s PARAMS_M=%.0f RAM_MB=%llu SELECTED=%s SPARSE_JOE=%d\n",
           label, params_m, (unsigned long long)avail_mb,
           JY_JTQ_TIERS[rec].name, is_joe ? 1 : 0);
    return 0;
}

static int run_models_run_cli(const char *argv0, int argc, char **argv, bool force_ask) {
    if (argc < 1) {
        fprintf(stderr, "usage: jytron %s <model|alias|url|path> [question...] [options]\n", force_ask ? "ask" : "run");
        fprintf(stderr, "  examples:\n");
        fprintf(stderr, "    jytron run qwen\n");
        fprintf(stderr, "    jytron ask qwen \"What is 2+2?\"\n");
        fprintf(stderr, "    jytron run qwen --jtq JTQ4\n");
        fprintf(stderr, "    jytron jtq-plan qwen\n");
        return 1;
    }
    const char *spec = NULL;
    const char *sha = NULL;
    const char *threads_opt = NULL;
    const char *kv_opt = NULL;
    const char *cpu_opt = NULL;
    const char *max_tok_opt = NULL;
    const char *temp_opt = NULL;
    const char *topk_opt = NULL;
    const char *topp_opt = NULL;
    const char *seed_opt = NULL;
    const char *spec_opt = NULL;
    const char *rep_opt = NULL;
    const char *cfmt_opt = NULL;
    const char *kvsave_opt = NULL;
    const char *kvload_opt = NULL;
    const char *jtq_opt = NULL;
    bool allow_dl = true, verbose = false, raw_mode = false, auto_jtq = true, keep_upstream = false;
    char prompt_buf[1024];
    prompt_buf[0] = '\0';
    size_t prompt_len = 0;

    for (int i = 0; i < argc; i++) {
        const char *a = argv[i];
        if (strcmp(a, "--sha256") == 0 && i + 1 < argc) sha = argv[++i];
        else if (strcmp(a, "--jtq") == 0 && i + 1 < argc) jtq_opt = argv[++i];
        else if (strcmp(a, "--no-convert") == 0) auto_jtq = false;
        else if (strcmp(a, "--keep-upstream") == 0) keep_upstream = true;
        else if (strcmp(a, "--threads") == 0 && i + 1 < argc) threads_opt = argv[++i];
        else if (strcmp(a, "--kv-mode") == 0 && i + 1 < argc) kv_opt = argv[++i];
        else if (strcmp(a, "--cpu-mode") == 0 && i + 1 < argc) cpu_opt = argv[++i];
        else if (strcmp(a, "--max-tokens") == 0 && i + 1 < argc) max_tok_opt = argv[++i];
        else if (strcmp(a, "--temp") == 0 && i + 1 < argc) temp_opt = argv[++i];
        else if (strcmp(a, "--top-k") == 0 && i + 1 < argc) topk_opt = argv[++i];
        else if (strcmp(a, "--top-p") == 0 && i + 1 < argc) topp_opt = argv[++i];
        else if (strcmp(a, "--seed") == 0 && i + 1 < argc) seed_opt = argv[++i];
        else if (strcmp(a, "--spec-k") == 0 && i + 1 < argc) spec_opt = argv[++i];
        else if (strcmp(a, "--rep-pen") == 0 && i + 1 < argc) rep_opt = argv[++i];
        else if (strcmp(a, "--chat-fmt") == 0 && i + 1 < argc) cfmt_opt = argv[++i];
        else if (strcmp(a, "--kv-save") == 0 && i + 1 < argc) kvsave_opt = argv[++i];
        else if (strcmp(a, "--kv-load") == 0 && i + 1 < argc) kvload_opt = argv[++i];
        else if (strcmp(a, "--no-download") == 0) allow_dl = false;
        else if (strcmp(a, "--verbose") == 0) verbose = true;
        else if (strcmp(a, "--raw") == 0) raw_mode = true;
        else if (strcmp(a, "--prompt") == 0 && i + 1 < argc) {
            i++;
            snprintf(prompt_buf, sizeof(prompt_buf), "%s", argv[i]);
            prompt_len = strlen(prompt_buf);
        } else if (!spec) {
            spec = a;
        } else {
            /* Trailing bare words form the question */
            size_t wl = strlen(a);
            if (prompt_len > 0 && prompt_len + 1 < sizeof(prompt_buf)) {
                prompt_buf[prompt_len++] = ' ';
            }
            size_t avail = sizeof(prompt_buf) - 1 - prompt_len;
            if (wl > avail) wl = avail;
            memcpy(prompt_buf + prompt_len, a, wl);
            prompt_len += wl;
            prompt_buf[prompt_len] = '\0';
        }
    }

    if (!spec) { fprintf(stderr, "jytron: missing model name\n"); return 1; }
    if (force_ask && prompt_len == 0) {
        fprintf(stderr, "jytron ask: missing question\n");
        return 1;
    }

    char model_path[1280];
    uint64_t model_sz = 0;
    uint64_t avail_mb = jm_avail_ram_mb();
    if (auto_jtq) {
        if (!jm_resolve_jtq_model(argv0, spec, sha, jtq_opt, allow_dl, isatty(STDIN_FILENO) != 0,
                                  keep_upstream, model_path, sizeof(model_path), &model_sz)) {
            return 1;
        }
    } else {
        if (!jm_resolve_model_path(spec, sha, allow_dl, model_path, sizeof(model_path), &model_sz)) {
            return 1;
        }
    }

    int ncpu = jm_online_cpus();
    int n_big = jm_big_core_count();
    uint64_t model_mb = model_sz / (1024ULL * 1024ULL);
    int auto_nt = (model_sz <= 150ULL * 1024ULL * 1024ULL) ? 1 : (ncpu > 8 ? 8 : ncpu);
    if (auto_nt > 1 && n_big >= 2 && n_big < auto_nt) {
        auto_nt = (n_big > 4) ? 4 : n_big;
    }
#if defined(__linux__) && defined(__aarch64__)
    if (auto_nt > 4) auto_nt = 4;
#endif
    if (avail_mb > 0 && avail_mb < model_mb + 600ULL && auto_nt > 4) {
        auto_nt = 4;
    }
    const char *auto_kv = (avail_mb >= model_mb + 1500ULL) ? "fp16" : (avail_mb >= 900ULL ? "int8" : "int4");
    char nt_buf[16];
    snprintf(nt_buf, sizeof(nt_buf), "%d", auto_nt);
    const char *use_nt = threads_opt ? threads_opt : nt_buf;
    const char *use_kv = kv_opt ? kv_opt : auto_kv;
    const char *use_cpu = cpu_opt ? cpu_opt : "0";

    char llm_src[1280];
    bool have_src = jm_find_llm_source(argv0, llm_src, sizeof(llm_src));
    char arm_elf[1280];
    bool have_elf = jm_find_or_build_arm64_engine(argv0, have_src ? llm_src : NULL, arm_elf, sizeof(arm_elf));
    if (!have_elf && !have_src) {
        fprintf(stderr, "jytron: cannot locate jytron_llm engine (examples/jytron_llm.jy). Set JYTRON_HOME or run ./install.sh.\n");
        return 1;
    }

    const char *base = strrchr(model_path, '/');
    base = base ? base + 1 : model_path;
    bool repl = (prompt_len == 0);
    const char *eng_name = "vm";
#if defined(__linux__) && defined(__aarch64__)
    if (have_elf) {
        unsigned long hwcap = getauxval(AT_HWCAP);
        eng_name = (hwcap & (1UL << 20)) ? "arm64-sdot" : "arm64-neon";
    }
#else
    if (have_elf) eng_name = "arm64-sdot";
#endif
    fprintf(stderr, "[jytron] %s (%.0f MB) | %sT | kv=%s | engine=%s\n",
            base, (double)model_sz / (1024.0 * 1024.0), use_nt, use_kv, eng_name);
    if (repl) {
        fprintf(stderr, "[jytron] ready. Type your question (/reset clears history, /exit quits).\n");
    }

    /* Build engine argv */
    char *eav[56];
    int n = 0;
    if (have_elf) eav[n++] = arm_elf;
    else eav[n++] = llm_src;
    eav[n++] = model_path;
    eav[n++] = (char *)"--threads"; eav[n++] = (char *)use_nt;
    eav[n++] = (char *)"--kv-mode"; eav[n++] = (char *)use_kv;
    eav[n++] = (char *)"--cpu-mode"; eav[n++] = (char *)use_cpu;
    if (max_tok_opt) { eav[n++] = (char *)"--max-tokens"; eav[n++] = (char *)max_tok_opt; }
    else if (!repl) { eav[n++] = (char *)"--max-tokens"; eav[n++] = (char *)"256"; }
    if (temp_opt) { eav[n++] = (char *)"--temp"; eav[n++] = (char *)temp_opt; }
    if (topk_opt) { eav[n++] = (char *)"--top-k"; eav[n++] = (char *)topk_opt; }
    if (topp_opt) { eav[n++] = (char *)"--top-p"; eav[n++] = (char *)topp_opt; }
    if (seed_opt) { eav[n++] = (char *)"--seed"; eav[n++] = (char *)seed_opt; }
    if (spec_opt) { eav[n++] = (char *)"--spec-k"; eav[n++] = (char *)spec_opt; }
    if (rep_opt) { eav[n++] = (char *)"--rep-pen"; eav[n++] = (char *)rep_opt; }
    if (cfmt_opt) { eav[n++] = (char *)"--chat-fmt"; eav[n++] = (char *)cfmt_opt; }
    if (kvsave_opt) { eav[n++] = (char *)"--kv-save"; eav[n++] = (char *)kvsave_opt; }
    if (kvload_opt) { eav[n++] = (char *)"--kv-load"; eav[n++] = (char *)kvload_opt; }
    if (repl) {
        eav[n++] = (char *)"--repl";
    } else {
        eav[n++] = (char *)(raw_mode ? "--text" : "--chat");
        eav[n++] = (char *)"--prompt"; eav[n++] = prompt_buf;
        if (!verbose) eav[n++] = (char *)"--quiet";
    }
    eav[n] = NULL;

    if (have_elf) {
        execv(arm_elf, eav);
        fprintf(stderr, "jytron: failed to exec '%s': %s\n", arm_elf, strerror(errno));
        return 127;
    }

    /* Non-ARM64 fallback: run examples/jytron_llm.jy directly in the native C11 VM */
    g_prog_argc = n;
    g_prog_argv = eav;
    Prog pr; prog_init(&pr);
    if (!parse_source_file(&pr, llm_src) || pr.block_len != 0) {
        fprintf(stderr, "jytron: failed to parse '%s'\n", llm_src);
        prog_free(&pr);
        return 1;
    }
    VM vm; vm_init(&vm, &pr);
    vm_run_from(&vm, 0);
    vm_free(&vm);
    prog_free(&pr);
    return 0;
}

#endif /* JYTRON_MODELS_H */
