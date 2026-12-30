/*
 * jytron_pkg.c — Capability-aware SHA-256 package lock & cap-diff verifier for Jytron.
 * Commands:
 *   jytron-pkg init
 *   jytron-pkg add <module.ktp>
 *   jytron-pkg verify
 *   jytron-pkg cap-diff <old.ktp> <new.ktp>
 */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <ctype.h>
#include "sha256.h"

#define LOCK_PATH "jytron.lock"

static uint8_t *read_file_bytes(const char *path, size_t *out_len) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return NULL;
    fseek(fp, 0, SEEK_END);
    long sz = ftell(fp);
    if (sz < 0 || sz > 16 * 1024 * 1024) { fclose(fp); return NULL; }
    fseek(fp, 0, SEEK_SET);
    uint8_t *buf = (uint8_t *)malloc((size_t)sz + 1);
    if (!buf) { fclose(fp); return NULL; }
    size_t n = fread(buf, 1, (size_t)sz, fp);
    fclose(fp);
    buf[n] = '\0';
    *out_len = n;
    return buf;
}

static void sha256_hex(const uint8_t *data, size_t len, char out[65]) {
    jy_sha256_hex(data, len, out);
}

typedef struct {
    int has_file, has_out_file, has_net, has_sandbox, has_gpu, has_region;
    long max_cpu, max_arena, max_ops;
} PkgCaps;

static void extract_caps(const char *src, PkgCaps *c) {
    memset(c, 0, sizeof(*c));
    const char *p = strstr(src, "[cap:");
    if (!p) return;
    const char *end = strchr(p, ']');
    if (!end) return;
    size_t n = (size_t)(end - p);
    char *hdr = (char *)malloc(n + 2);
    if (!hdr) return;
    memcpy(hdr, p, n + 1); hdr[n + 1] = '\0';
    if (strstr(hdr, "file(")) c->has_file = 1;
    if (strstr(hdr, "out_file(")) c->has_out_file = 1;
    if (strstr(hdr, "net(")) c->has_net = 1;
    if (strstr(hdr, "sandbox")) c->has_sandbox = 1;
    if (strstr(hdr, "gpu")) c->has_gpu = 1;
    if (strstr(hdr, "region")) c->has_region = 1;
    const char *cp = strstr(hdr, "cpu ");
    if (cp) c->max_cpu = strtol(cp + 4, NULL, 10);
    const char *ap = strstr(hdr, "arena ");
    if (ap) c->max_arena = strtol(ap + 6, NULL, 10);
    const char *op = strstr(hdr, "ops ");
    if (op) c->max_ops = strtol(op + 4, NULL, 10);
    free(hdr);
}

static void caps_to_str(const PkgCaps *c, char *out, size_t cap) {
    int n = 0;
    out[0] = '\0';
    if (c->has_file) n += snprintf(out + n, cap - (size_t)n, "file+");
    if (c->has_out_file) n += snprintf(out + n, cap - (size_t)n, "out_file+");
    if (c->has_net) n += snprintf(out + n, cap - (size_t)n, "net+");
    if (c->has_sandbox) n += snprintf(out + n, cap - (size_t)n, "sandbox+");
    if (c->has_gpu) n += snprintf(out + n, cap - (size_t)n, "gpu+");
    if (c->has_region) n += snprintf(out + n, cap - (size_t)n, "region+");
    if (c->max_cpu > 0) n += snprintf(out + n, cap - (size_t)n, "cpu=%ld+", c->max_cpu);
    if (c->max_arena > 0) n += snprintf(out + n, cap - (size_t)n, "arena=%ld+", c->max_arena);
    if (c->max_ops > 0) n += snprintf(out + n, cap - (size_t)n, "ops=%ld+", c->max_ops);
    if (n == 0) snprintf(out, cap, "none");
    else if (n > 0 && out[n - 1] == '+') out[n - 1] = '\0';
}

static int cmd_init(void) {
    FILE *fp = fopen(LOCK_PATH, "wb");
    if (!fp) { fprintf(stderr, "jytron-pkg: cannot create %s\n", LOCK_PATH); return 1; }
    fprintf(fp, "# jytron.lock v1 (SHA-256 + capability manifest)\n");
    fclose(fp);
    printf("initialized %s\n", LOCK_PATH);
    return 0;
}

static int pkg_path_safe(const char *path) {
    return path && path[0] != '\0' && path[0] != '/' && !strstr(path, "..");
}

static int cmd_add(const char *path) {
    if (!pkg_path_safe(path)) {
        fprintf(stderr, "jytron-pkg: refusing path traversal or absolute path '%s'\n", path);
        return 3;
    }
    size_t len = 0;
    uint8_t *data = read_file_bytes(path, &len);
    if (!data) { fprintf(stderr, "jytron-pkg: cannot read '%s'\n", path); return 1; }
    char hex[65], cstr[256];
    sha256_hex(data, len, hex);
    PkgCaps caps;
    extract_caps((const char *)data, &caps);
    caps_to_str(&caps, cstr, sizeof(cstr));
    free(data);

    FILE *fp = fopen(LOCK_PATH, "ab");
    if (!fp) { fprintf(stderr, "jytron-pkg: cannot open %s\n", LOCK_PATH); return 1; }
    fprintf(fp, "%s %s %s\n", path, hex, cstr);
    fclose(fp);
    printf("locked %s sha256=%s caps=%s\n", path, hex, cstr);
    return 0;
}

static int cmd_verify(void) {
    FILE *fp = fopen(LOCK_PATH, "rb");
    if (!fp) { fprintf(stderr, "jytron-pkg: missing %s\n", LOCK_PATH); return 1; }
    char line[1024];
    int checked = 0, failed = 0;
    while (fgets(line, sizeof(line), fp)) {
        if (line[0] == '#' || line[0] == '\n' || line[0] == '\r') continue;
        char path[512], exp_hex[128], caps[256];
        if (sscanf(line, "%511s %127s %255s", path, exp_hex, caps) < 2) continue;
        if (!pkg_path_safe(path)) {
            fprintf(stderr, "FAIL unsafe path: %s\n", path);
            failed++;
            continue;
        }
        size_t len = 0;
        uint8_t *data = read_file_bytes(path, &len);
        if (!data) {
            fprintf(stderr, "FAIL missing: %s\n", path);
            failed++; continue;
        }
        char got_hex[65];
        sha256_hex(data, len, got_hex);
        free(data);
        if (strcmp(got_hex, exp_hex) != 0) {
            fprintf(stderr, "FAIL sha256 mismatch: %s (expected %s, got %s)\n", path, exp_hex, got_hex);
            failed++;
        } else {
            checked++;
        }
    }
    fclose(fp);
    if (failed > 0) return 7;
    printf("verify ok: %d module(s) sealed\n", checked);
    return 0;
}

static int cmd_cap_diff(const char *oldp, const char *newp) {
    size_t ol = 0, nl = 0;
    uint8_t *od = read_file_bytes(oldp, &ol);
    uint8_t *nd = read_file_bytes(newp, &nl);
    if (!od || !nd) { free(od); free(nd); fprintf(stderr, "jytron-pkg: cannot read input files\n"); return 1; }
    PkgCaps oc, nc;
    extract_caps((const char *)od, &oc);
    extract_caps((const char *)nd, &nc);
    free(od); free(nd);

    int esc = 0;
    if (nc.has_file && !oc.has_file) { puts("ESCALATION: +file"); esc = 1; }
    if (nc.has_out_file && !oc.has_out_file) { puts("ESCALATION: +out_file"); esc = 1; }
    if (nc.has_net && !oc.has_net) { puts("ESCALATION: +net"); esc = 1; }
    if (nc.has_gpu && !oc.has_gpu) { puts("ESCALATION: +gpu"); esc = 1; }
    if (!nc.has_sandbox && oc.has_sandbox) { puts("ESCALATION: -sandbox"); esc = 1; }
    if (nc.max_cpu > oc.max_cpu) { printf("ESCALATION: cpu %ld -> %ld\n", oc.max_cpu, nc.max_cpu); esc = 1; }
    if (nc.max_arena > oc.max_arena && oc.max_arena > 0) { printf("ESCALATION: arena %ld -> %ld\n", oc.max_arena, nc.max_arena); esc = 1; }
    if (nc.max_ops > oc.max_ops && oc.max_ops > 0) { printf("ESCALATION: ops %ld -> %ld\n", oc.max_ops, nc.max_ops); esc = 1; }
    if (!esc) { puts("cap-diff ok: no privilege escalation"); return 0; }
    return 2;
}

int main(int argc, char **argv) {
    if (argc < 2 || strcmp(argv[1], "--version") == 0) {
        if (argc >= 2 && strcmp(argv[1], "--version") == 0) { puts("jytron-pkg 2.2.0"); return 0; }
        fprintf(stderr, "usage: jytron-pkg <init|add|verify|cap-diff> ...\n");
        return 1;
    }
    if (strcmp(argv[1], "init") == 0) return cmd_init();
    if (strcmp(argv[1], "add") == 0 && argc >= 3) return cmd_add(argv[2]);
    if (strcmp(argv[1], "verify") == 0) return cmd_verify();
    if (strcmp(argv[1], "cap-diff") == 0 && argc >= 4) return cmd_cap_diff(argv[2], argv[3]);
    fprintf(stderr, "usage: jytron-pkg <init|add <file>|verify|cap-diff <old> <new>>\n");
    return 1;
}
