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
    const char *note;
} JyModelEntry;

static const JyModelEntry JY_MODEL_CATALOG[] = {
    {"smollm",        "smollm",   "bartowski/SmolLM2-135M-Instruct-GGUF",          "SmolLM2-135M-Instruct-Q4_0.gguf",          91893088ULL,   256,  "ultra-tiny fast (135M Q4_0)"},
    {"smollm:135m",   "smollm",   "bartowski/SmolLM2-135M-Instruct-GGUF",          "SmolLM2-135M-Instruct-Q4_0.gguf",          91893088ULL,   256,  "ultra-tiny fast (135M Q4_0)"},
    {"smollm:q4k",    "smollm",   "bartowski/SmolLM2-135M-Instruct-GGUF",          "SmolLM2-135M-Instruct-Q4_K_M.gguf",       105454432ULL,   320,  "balanced SmolLM2 (135M Q4_K_M)"},
    {"smollm:q5",     "smollm",   "bartowski/SmolLM2-135M-Instruct-GGUF",          "SmolLM2-135M-Instruct-Q5_K_M.gguf",       112103776ULL,   320,  "higher-quality SmolLM2 (135M Q5_K_M)"},
    {"qwen:0.5b",     "qwen",     "bartowski/Qwen2.5-0.5B-Instruct-GGUF",          "Qwen2.5-0.5B-Instruct-Q4_0.gguf",         352972352ULL,   600,  "fast Qwen2.5 (0.5B Q4_0)"},
    {"qwen:0.5b-q4km","qwen",     "bartowski/Qwen2.5-0.5B-Instruct-GGUF",          "Qwen2.5-0.5B-Instruct-Q4_K_M.gguf",       398000000ULL,   680,  "higher-quality Qwen2.5 (0.5B Q4_K_M)"},
    {"qwen:1.5b",     "qwen",     "bartowski/Qwen2.5-1.5B-Instruct-GGUF",          "Qwen2.5-1.5B-Instruct-Q4_K_M.gguf",      986048768ULL,  1400,  "balanced Qwen2.5 (1.5B Q4_K_M)"},
    {"qwen:3b",       "qwen",     "bartowski/Qwen2.5-3B-Instruct-GGUF",            "Qwen2.5-3B-Instruct-Q4_K_M.gguf",       1929903264ULL,  2600,  "strongest Qwen2.5 (3B Q4_K_M)"},
    {"deepseek",      "deepseek", "bartowski/DeepSeek-R1-Distill-Qwen-1.5B-GGUF",  "DeepSeek-R1-Distill-Qwen-1.5B-IQ4_NL.gguf", 1067603552ULL, 1450, "reasoning distill (1.5B IQ4_NL)"},
    {"deepseek:1.5b", "deepseek", "bartowski/DeepSeek-R1-Distill-Qwen-1.5B-GGUF",  "DeepSeek-R1-Distill-Qwen-1.5B-IQ4_NL.gguf", 1067603552ULL, 1450, "reasoning distill (1.5B IQ4_NL)"},
    {"olmoe",         "olmoe",    "bartowski/OLMoE-1B-7B-0924-Instruct-GGUF",      "OLMoE-1B-7B-0924-Instruct-Q4_K_M.gguf", 4213513024ULL,  4300,  "sparse MoE 1B active / 7B total (Q4_K_M)"},
    {"olmoe:1b-7b",   "olmoe",    "bartowski/OLMoE-1B-7B-0924-Instruct-GGUF",      "OLMoE-1B-7B-0924-Instruct-Q4_K_M.gguf", 4213513024ULL,  4300,  "sparse MoE 1B active / 7B total (Q4_K_M)"},
    {NULL, NULL, NULL, NULL, 0, 0, NULL}
};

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
    FILE *fp = fopen(path, "rb");
    if (!fp) return false;
    JySha256 ctx;
    jy_sha256_init(&ctx);
    uint8_t buf[65536];
    size_t nr;
    while ((nr = fread(buf, 1, sizeof(buf), fp)) > 0) {
        jy_sha256_update(&ctx, buf, nr);
    }
    int ferr = ferror(fp);
    fclose(fp);
    if (ferr) return false;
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
    /* Parse the last Content-Length and X-Linked-ETag across redirects */
    char *save = NULL;
    for (char *ln = strtok_r(buf, "\r\n", &save); ln; ln = strtok_r(NULL, "\r\n", &save)) {
        if (strncasecmp(ln, "content-length:", 15) == 0) {
            unsigned long long v = strtoull(ln + 15, NULL, 10);
            if (v > 0) *out_len = (uint64_t)v;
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

static bool jm_download_model(const char *url, const char *cache_dir, const char *filename,
                              uint64_t approx_bytes, const char *explicit_sha,
                              char *out_path, size_t pcap) {
    if (jm_is_q2_k_name(url) || jm_is_q2_k_name(filename)) {
        fprintf(stderr, "jytron: legacy two-bit K models are not supported\n");
        return false;
    }
    if (!jm_safe_filename(filename)) {
        fprintf(stderr, "jytron: unsafe filename '%s'\n", filename);
        return false;
    }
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

    if (remote_len > 0) {
        fprintf(stderr, "[jytron] downloading %s (%.1f MB) -> %s\n",
                filename, (double)remote_len / (1024.0 * 1024.0), cache_dir);
    } else {
        fprintf(stderr, "[jytron] downloading %s -> %s\n", filename, cache_dir);
    }

    int rc = -1;
    uint64_t part_sz = 0;
    bool had_part = jm_file_exists_sz(part, &part_sz) && part_sz > 0;
    if (has_curl) {
        const char *tok = getenv("HF_TOKEN");
        char auth[512];
        bool use_auth = (tok && *tok && jm_is_hf_url(url));
        if (use_auth) {
            snprintf(auth, sizeof(auth), "Authorization: Bearer %s", tok);
            if (had_part) {
                char *av[] = {(char *)"curl", (char *)"-fSL", (char *)"--retry", (char *)"3",
                              (char *)"--retry-delay", (char *)"2", (char *)"--continue-at", (char *)"-",
                              (char *)"--progress-bar", (char *)"--header", auth,
                              (char *)"-o", part, (char *)url, NULL};
                rc = jm_run_argv_wait(av);
            }
            if (!had_part || rc == 33 || rc == 22) {
                if (had_part) (void)unlink(part);
                char *av2[] = {(char *)"curl", (char *)"-fSL", (char *)"--retry", (char *)"3",
                               (char *)"--retry-delay", (char *)"2", (char *)"--progress-bar",
                               (char *)"--header", auth, (char *)"-o", part, (char *)url, NULL};
                rc = jm_run_argv_wait(av2);
            }
        } else {
            if (had_part) {
                char *av[] = {(char *)"curl", (char *)"-fSL", (char *)"--retry", (char *)"3",
                              (char *)"--retry-delay", (char *)"2", (char *)"--continue-at", (char *)"-",
                              (char *)"--progress-bar", (char *)"-o", part, (char *)url, NULL};
                rc = jm_run_argv_wait(av);
            }
            if (!had_part || rc == 33 || rc == 22) {
                if (had_part) (void)unlink(part);
                char *av2[] = {(char *)"curl", (char *)"-fSL", (char *)"--retry", (char *)"3",
                               (char *)"--retry-delay", (char *)"2", (char *)"--progress-bar",
                               (char *)"-o", part, (char *)url, NULL};
                rc = jm_run_argv_wait(av2);
            }
        }
    } else {
        char *av[] = {(char *)"wget", (char *)"-c", (char *)"-O", part, (char *)url, NULL};
        rc = jm_run_argv_wait(av);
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
    fprintf(stderr, "[jytron] verifying SHA-256 (%s)...\n", filename);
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
    fprintf(stderr, "[jytron] ready: %s (%.1f MB, sha256=%.12s...%s)\n",
            out_path, (double)got_sz / (1024.0 * 1024.0), got_sha, exp_sha ? " verified" : "");
    return true;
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
        fprintf(stderr, "[jytron] building optimized ARM64 engine (first run for v%s)... ", JYTRON_VERSION);
        fflush(stderr);
        Prog pr; prog_init(&pr);
        if (!parse_source_file(&pr, llm_src) || pr.block_len != 0) {
            fprintf(stderr, "failed\n");
            prog_free(&pr);
            return false;
        }
        char err[256] = {0};
        int rc = jytronc_compile_prog(&pr, tmp_elf, err, sizeof(err));
        prog_free(&pr);
        if (rc != 0) {
            (void)unlink(tmp_elf);
            fprintf(stderr, "fallback to VM (%s)\n", err);
            return false;
        }
        (void)chmod(tmp_elf, 0755);
        if (rename(tmp_elf, elf_path) != 0) {
            (void)unlink(tmp_elf);
            fprintf(stderr, "failed (%s)\n", strerror(errno));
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
        fprintf(stderr, "done (%.2fs)\n", dt);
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
    printf("\nUsage:\n  jytron run qwen\n  jytron ask qwen \"What is the capital of France?\"\n  jytron pull hf://owner/repo/model.gguf\n");
    return 0;
}

static int run_models_pull_cli(int argc, char **argv) {
    if (argc < 1) {
        fprintf(stderr, "usage: jytron pull <alias|hf://owner/repo/file.gguf|url> [--sha256 <hex64>]\n");
        return 1;
    }
    const char *spec = NULL;
    const char *sha = NULL;
    for (int i = 0; i < argc; i++) {
        if (strcmp(argv[i], "--sha256") == 0 && i + 1 < argc) sha = argv[++i];
        else if (!spec) spec = argv[i];
        else { fprintf(stderr, "jytron pull: unexpected argument '%s'\n", argv[i]); return 1; }
    }
    if (!spec) { fprintf(stderr, "jytron pull: missing model specifier\n"); return 1; }
    char path[1280];
    uint64_t sz = 0;
    if (!jm_resolve_model_path(spec, sha, true, path, sizeof(path), &sz)) return 1;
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

static int run_models_run_cli(const char *argv0, int argc, char **argv, bool force_ask) {
    if (argc < 1) {
        fprintf(stderr, "usage: jytron %s <model|alias|url|path> [question...] [options]\n", force_ask ? "ask" : "run");
        fprintf(stderr, "  examples:\n");
        fprintf(stderr, "    jytron run qwen\n");
        fprintf(stderr, "    jytron ask qwen \"What is 2+2?\"\n");
        fprintf(stderr, "    jytron run hf://bartowski/Qwen2.5-1.5B-Instruct-GGUF/Qwen2.5-1.5B-Instruct-Q4_K_M.gguf\n");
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
    bool allow_dl = true, verbose = false, raw_mode = false;
    char prompt_buf[1024];
    prompt_buf[0] = '\0';
    size_t prompt_len = 0;

    for (int i = 0; i < argc; i++) {
        const char *a = argv[i];
        if (strcmp(a, "--sha256") == 0 && i + 1 < argc) sha = argv[++i];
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
    if (!jm_resolve_model_path(spec, sha, allow_dl, model_path, sizeof(model_path), &model_sz)) {
        return 1;
    }

    /* Silent hardware auto-profiler */
    uint64_t avail_mb = jm_avail_ram_mb();
    int ncpu = jm_online_cpus();
    uint64_t model_mb = model_sz / (1024ULL * 1024ULL);
    int auto_nt = (model_sz <= 150ULL * 1024ULL * 1024ULL) ? 1 : (ncpu > 8 ? 8 : ncpu);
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
    else if (!repl) { eav[n++] = (char *)"--max-tokens"; eav[n++] = (char *)"96"; }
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
