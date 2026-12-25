/*
 * jytron_fmt.c — Canonical Jytron (.ktp) formatter.
 * Enforces 2-space indentation, tab-free UTF-8, single trailing newline,
 * trimmed trailing whitespace, and collapsed blank lines.
 * Usage: jytron-fmt [--check | -w] <file.ktp>
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>

static char *read_all(const char *path, size_t *out_len) {
    FILE *fp = fopen(path, "rb");
    if (!fp) { fprintf(stderr, "jytron-fmt: cannot open '%s'\n", path); exit(1); }
    fseek(fp, 0, SEEK_END);
    long sz = ftell(fp);
    if (sz < 0 || sz > 4 * 1024 * 1024) { fclose(fp); fprintf(stderr, "jytron-fmt: bad size\n"); exit(1); }
    fseek(fp, 0, SEEK_SET);
    char *buf = (char *)malloc((size_t)sz + 1);
    if (!buf) { fclose(fp); exit(1); }
    size_t n = fread(buf, 1, (size_t)sz, fp);
    fclose(fp);
    buf[n] = '\0';
    *out_len = n;
    return buf;
}

static char *format_jytron(const char *src, size_t len, size_t *out_len) {
    size_t cap = len * 2 + 64;
    char *out = (char *)malloc(cap);
    size_t olen = 0;
    int blank_run = 0;
    size_t pos = 0;

    while (pos < len) {
        size_t ls = pos;
        while (pos < len && src[pos] != '\n') pos++;
        size_t le = pos;
        if (pos < len && src[pos] == '\n') pos++;
        if (le > ls && src[le - 1] == '\r') le--;

        /* Compute logical indent (tabs count as 2 spaces) */
        size_t i = ls;
        int spaces = 0;
        while (i < le && (src[i] == ' ' || src[i] == '\t')) {
            spaces += (src[i] == '\t') ? 2 : 1;
            i++;
        }
        /* Trim trailing spaces */
        size_t te = le;
        while (te > i && (src[te - 1] == ' ' || src[te - 1] == '\t')) te--;

        if (te == i) {
            blank_run++;
            if (blank_run <= 1 && olen > 0) {
                if (olen + 2 > cap) { cap *= 2; out = (char *)realloc(out, cap); }
                out[olen++] = '\n';
            }
            continue;
        }
        blank_run = 0;
        /* Snap indent to multiple of 2 */
        int indent = (spaces / 2) * 2;
        if (indent < 0) indent = 0;

        size_t body = te - i;
        while (olen + (size_t)indent + body + 4 > cap) {
            cap *= 2;
            out = (char *)realloc(out, cap);
        }
        for (int s = 0; s < indent; s++) out[olen++] = ' ';
        /* Normalize unquoted double spaces outside string literals */
        int in_str = 0, in_comment = 0;
        int sp_run = 0;
        for (size_t k = i; k < te; k++) {
            char c = src[k];
            if (!in_str && c == '#') in_comment = 1;
            if (!in_comment && c == '"' && (k == i || src[k - 1] != '\\')) in_str = !in_str;
            if (!in_str && !in_comment && c == ' ') {
                sp_run++;
                if (sp_run > 1) continue;
            } else {
                sp_run = 0;
            }
            out[olen++] = c;
        }
        out[olen++] = '\n';
    }
    /* Remove trailing extra blank line */
    while (olen >= 2 && out[olen - 1] == '\n' && out[olen - 2] == '\n') olen--;
    out[olen] = '\0';
    *out_len = olen;
    return out;
}

int main(int argc, char **argv) {
    int mode_check = 0, mode_write = 0;
    const char *path = NULL;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--check") == 0) mode_check = 1;
        else if (strcmp(argv[i], "-w") == 0 || strcmp(argv[i], "--write") == 0) mode_write = 1;
        else if (strcmp(argv[i], "--version") == 0) { puts("jytron-fmt 2.2.0"); return 0; }
        else if (!path) path = argv[i];
        else { fprintf(stderr, "jytron-fmt: unexpected arg '%s'\n", argv[i]); return 1; }
    }
    if (!path) { fprintf(stderr, "usage: jytron-fmt [--check | -w] <file.ktp>\n"); return 1; }
    size_t len = 0, olen = 0;
    char *src = read_all(path, &len);
    char *fmt = format_jytron(src, len, &olen);
    int same = (len == olen && memcmp(src, fmt, len) == 0);
    if (mode_check) {
        free(src); free(fmt);
        if (!same) { fprintf(stderr, "jytron-fmt: '%s' needs formatting\n", path); return 1; }
        return 0;
    }
    if (mode_write) {
        if (!same) {
            FILE *fp = fopen(path, "wb");
            if (!fp) { fprintf(stderr, "jytron-fmt: cannot write '%s'\n", path); free(src); free(fmt); return 1; }
            fwrite(fmt, 1, olen, fp);
            fclose(fp);
        }
    } else {
        fwrite(fmt, 1, olen, stdout);
    }
    free(src); free(fmt);
    return 0;
}
