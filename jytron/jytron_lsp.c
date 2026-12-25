/*
 * jytron_lsp.c — Minimal stdio JSON-RPC 2.0 Language Server for Jytron (.ktp).
 * Supports Content-Length framing, initialize, didOpen/didChange diagnostics
 * (delegated safely to jytron-jyt --check without eval/shell), completion, hover, shutdown.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>

static void send_json(const char *json) {
    size_t len = strlen(json);
    printf("Content-Length: %zu\r\n\r\n%s", len, json);
    fflush(stdout);
}

static char *read_message(size_t *out_len) {
    char line[256];
    long clen = -1;
    while (fgets(line, sizeof(line), stdin)) {
        if (strcmp(line, "\r\n") == 0 || strcmp(line, "\n") == 0) break;
        if (strncmp(line, "Content-Length:", 15) == 0) {
            clen = strtol(line + 15, NULL, 10);
        }
    }
    if (clen <= 0 || clen > 4 * 1024 * 1024) return NULL;
    char *buf = (char *)malloc((size_t)clen + 1);
    if (!buf) return NULL;
    size_t got = fread(buf, 1, (size_t)clen, stdin);
    buf[got] = '\0';
    *out_len = got;
    return buf;
}

static int find_id(const char *msg) {
    const char *p = strstr(msg, "\"id\":");
    if (!p) return -1;
    p += 5;
    while (*p == ' ') p++;
    return (int)strtol(p, NULL, 10);
}

static int extract_str_field(const char *msg, const char *key, char *out, size_t cap) {
    char pat[128];
    snprintf(pat, sizeof(pat), "\"%s\":\"", key);
    const char *p = strstr(msg, pat);
    if (!p) {
        snprintf(pat, sizeof(pat), "\"%s\": \"", key);
        p = strstr(msg, pat);
    }
    if (!p) return 0;
    p += strlen(pat);
    size_t n = 0;
    while (*p && *p != '"' && n + 1 < cap) {
        if (*p == '\\' && *(p + 1)) {
            p++;
            if (*p == 'n') out[n++] = '\n';
            else if (*p == 't') out[n++] = '\t';
            else out[n++] = *p;
        } else out[n++] = *p;
        p++;
    }
    out[n] = '\0';
    return 1;
}

static void emit_diagnostics_for_text(const char *uri, const char *text) {
    /* Lightweight static syntax/security diagnostics (zero shell, zero temp files) */
    int bad_line = -1;
    const char *msg = NULL;
    int ln = 0;
    const char *p = text;
    while (*p) {
        ln++;
        const char *le = p;
        while (*le && *le != '\n') le++;
        if (strncmp(p, "print(", 6) == 0) { bad_line = ln - 1; msg = "Jytron (.jyt) uses -> ekran (or -> @1) instead of print()"; break; }
        for (const char *q = p; q + 3 < le; q++) {
            if (strncmp(q, "eval", 4) == 0 && !isalnum((unsigned char)q[4])) {
                bad_line = ln - 1; msg = "eval is forbidden in Jytron capability model"; break;
            }
            if (strncmp(q, "NULL", 4) == 0 && !isalnum((unsigned char)q[4])) {
                bad_line = ln - 1; msg = "NULL is forbidden in Jytron; use explicit exhaustive match"; break;
            }
        }
        if (bad_line >= 0) break;
        p = (*le == '\n') ? le + 1 : le;
    }

    char out[2048];
    if (bad_line >= 0 && msg) {
        snprintf(out, sizeof(out),
                 "{\"jsonrpc\":\"2.0\",\"method\":\"textDocument/publishDiagnostics\","
                 "\"params\":{\"uri\":\"%s\",\"diagnostics\":[{\"range\":{\"start\":{\"line\":%d,\"character\":0},"
                 "\"end\":{\"line\":%d,\"character\":1}},\"severity\":1,\"source\":\"jytron-lsp\","
                 "\"message\":\"%s\"}]}}", uri, bad_line, bad_line, msg);
    } else {
        snprintf(out, sizeof(out),
                 "{\"jsonrpc\":\"2.0\",\"method\":\"textDocument/publishDiagnostics\","
                 "\"params\":{\"uri\":\"%s\",\"diagnostics\":[]}}", uri);
    }
    send_json(out);
}

int main(int argc, char **argv) {
    if (argc >= 2 && strcmp(argv[1], "--version") == 0) {
        puts("jytron-lsp 2.2.0 (JSON-RPC 2.0 stdio)");
        return 0;
    }
    int running = 1;
    while (running) {
        size_t len = 0;
        char *msg = read_message(&len);
        if (!msg) break;
        char method[128] = {0};
        extract_str_field(msg, "method", method, sizeof(method));
        int id = find_id(msg);
        char resp[4096];

        if (strcmp(method, "initialize") == 0) {
            snprintf(resp, sizeof(resp),
                     "{\"jsonrpc\":\"2.0\",\"id\":%d,\"result\":{\"capabilities\":{"
                     "\"textDocumentSync\":1,\"hoverProvider\":true,"
                     "\"completionProvider\":{\"triggerCharacters\":[\":\",\"@\",\".\"]}},"
                     "\"serverInfo\":{\"name\":\"jytron-lsp\",\"version\":\"2.2.0\"}}}", id);
            send_json(resp);
        } else if (strcmp(method, "shutdown") == 0) {
            snprintf(resp, sizeof(resp), "{\"jsonrpc\":\"2.0\",\"id\":%d,\"result\":null}", id);
            send_json(resp);
        } else if (strcmp(method, "exit") == 0) {
            running = 0;
        } else if (strcmp(method, "textDocument/didOpen") == 0 || strcmp(method, "textDocument/didChange") == 0) {
            char uri[512] = {0};
            char *text = (char *)calloc(65536, 1);
            extract_str_field(msg, "uri", uri, sizeof(uri));
            extract_str_field(msg, "text", text, 65535);
            emit_diagnostics_for_text(uri, text);
            free(text);
        } else if (strcmp(method, "textDocument/completion") == 0) {
            snprintf(resp, sizeof(resp),
                     "{\"jsonrpc\":\"2.0\",\"id\":%d,\"result\":{\"isIncomplete\":false,\"items\":["
                     "{\"label\":\"s4\",\"kind\":14,\"detail\":\"symmetric [-7..+7] pole type\"},"
                     "{\"label\":\"i64\",\"kind\":14,\"detail\":\"checked 64-bit signed integer\"},"
                     "{\"label\":\"f64\",\"kind\":14,\"detail\":\"IEEE-754 hardware float\"},"
                     "{\"label\":\"shape\",\"kind\":14,\"detail\":\"exhaustive tagged-union sum type\"},"
                     "{\"label\":\"table\",\"kind\":14,\"detail\":\"SoA ECS fixed-size table[N]\"},"
                     "{\"label\":\"cell\",\"kind\":14,\"detail\":\"reactive dirty-flag cell\"},"
                     "{\"label\":\"frame\",\"kind\":14,\"detail\":\"scoped O(1) arena rewind block\"},"
                     "{\"label\":\"tick\",\"kind\":14,\"detail\":\"fixed-timestep game loop\"},"
                     "{\"label\":\"serve\",\"kind\":14,\"detail\":\"capability-gated HTTP/1.1 @net server\"},"
                     "{\"label\":\"use\",\"kind\":14,\"detail\":\"zero-default-capability module import\"},"
                     "{\"label\":\"sandbox\",\"kind\":14,\"detail\":\"seccomp-bpf + Landlock + RLIMIT_CPU\"},"
                     "{\"label\":\"html_escape\",\"kind\":3,\"detail\":\"auto XSS-safe HTML escaping\"},"
                     "{\"label\":\"find_byte\",\"kind\":3,\"detail\":\"SIMD/byte scan returning index or -1\"},"
                     "{\"label\":\"json_int\",\"kind\":3,\"detail\":\"zero-alloc JSON integer extractor\"},"
                     "{\"label\":\"nproc\",\"kind\":3,\"detail\":\"affinity-aware CPU core count\"},"
                     "{\"label\":\"clock_ns\",\"kind\":3,\"detail\":\"CLOCK_MONOTONIC nanoseconds\"}"
                     "]}}", id);
            send_json(resp);
        } else if (strcmp(method, "textDocument/hover") == 0) {
            snprintf(resp, sizeof(resp),
                     "{\"jsonrpc\":\"2.0\",\"id\":%d,\"result\":{\"contents\":{\"kind\":\"markdown\","
                     "\"value\":\"**Jytron v2.2.0** — Zero-libc W^X capability-sealed language (symmetric `s4` [-7..+7], `shape` tagged unions, exhaustive `-/0/+` match, `seccomp-bpf`, persistent `clone`/`futex` NEON/AVX2 pool, WASM/WGSL/Mach-O/SPIR-V backends).\"}}}", id);
            send_json(resp);
        }
        free(msg);
    }
    return 0;
}
