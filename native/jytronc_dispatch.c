/*
 * jytronc_dispatch.c — Unified Jytron v20 compiler frontend (zero Python, zero libc bloat).
 *
 * Dispatches:
 *   - .jyt / .ktp (and --targets, --seal, --check, --allow-*, --require-sha, --clamp-bounds)
 *     -> jytron-jyt (streaming W^X compiler with default-OFF file/net caps, -> ekran, v19 SDOT kernels)
 *   - .jy (legacy Jytron programs)
 *     -> jytron (standalone C11 runtime + legacy .jy AOT compiler, preserved unchanged)
 *
 * Single-command install places `jytron`, `jytron-jyt`, and `jytronc` in the same $BINDIR.
 */
#define _POSIX_C_SOURCE 200809L
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static int ends_with(const char *s, const char *suf) {
    size_t n = strlen(s), m = strlen(suf);
    return n >= m && strcmp(s + n - m, suf) == 0;
}

static void build_sibling(const char *argv0, const char *name, char *out, size_t cap) {
    const char *sl = strrchr(argv0, '/');
    if (sl) {
        size_t dl = (size_t)(sl - argv0) + 1;
        if (dl + strlen(name) + 1 >= cap) {
            fprintf(stderr, "jytronc: path too long\n");
            exit(1);
        }
        memcpy(out, argv0, dl);
        strcpy(out + dl, name);
    } else {
        /* Rely on PATH lookup via execvp */
        snprintf(out, cap, "%s", name);
    }
}

int main(int argc, char **argv) {
    int want_jyt = 0, want_jy = 0, want_inline = 0, show_ver = 0;
    const char *input = NULL;

    /* Opt-in: --selfhost runs the pure-Jytron v3 compiler
     * (selfhost/jytron/jytron_jyt.jy) under the jytron VM instead of the C
     * jytron-jyt. Default .jyt/.ktp compilation is unchanged. */
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--selfhost") != 0) continue;
        char vm[1024], script[1024];
        build_sibling(argv[0], "jytron", vm, sizeof(vm));
        const char *sl = strrchr(argv[0], '/');
        if (sl) {
            size_t dl = (size_t)(sl - argv[0]) + 1;
            if (dl + 64 >= sizeof(script)) { fprintf(stderr, "jytronc: path too long\n"); return 1; }
            memcpy(script, argv[0], dl);
            strcpy(script + dl, "../selfhost/jytron/jytron_jyt.jy");
        } else {
            strcpy(script, "../selfhost/jytron/jytron_jyt.jy");
        }
        char **nargv = (char **)calloc((size_t)argc + 2, sizeof(char *));
        if (!nargv) return 1;
        int n = 0;
        nargv[n++] = vm;
        nargv[n++] = script;
        for (int j = 1; j < argc; j++) if (j != i) nargv[n++] = argv[j];
        nargv[n] = NULL;
        if (strchr(vm, '/') != NULL) execv(vm, nargv);
        else execvp("jytron", nargv);
        fprintf(stderr, "jytronc: failed to exec selfhost VM: %s\n", strerror(errno));
        return 127;
    }

    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
        if (strcmp(a, "--version") == 0 || strcmp(a, "-V") == 0) {
            show_ver = 1;
        } else if (strcmp(a, "--help") == 0 || strcmp(a, "-h") == 0) {
            if (argc == 2) {
                puts("usage: jytronc <file.jyt|file.jy> [-o <output>] [options]");
                puts("  .jyt / .ktp : unified streaming compiler (default-OFF file/net caps, -> ekran, v19 SDOT)");
                puts("                flags: --allow-file --allow-out-file --allow-net --require-sha --clamp-bounds");
                puts("                       --target <arch> --targets --seal --report --no-fold --check");
                puts("  .jy         : legacy Jytron compiler/runtime (preserved unchanged)");
                return 0;
            }
        } else if (strcmp(a, "-c") == 0) {
            want_jy = 1;
            want_inline = 1;
            if (i + 1 < argc) i++;
        } else if (strcmp(a, "-o") == 0) {
            /* Output path is shared by the legacy and streaming frontends. */
            if (i + 1 < argc) i++;
        } else if (strcmp(a, "--targets") == 0 || strcmp(a, "--seal") == 0 ||
                   strcmp(a, "--check") == 0 || strcmp(a, "--report") == 0 ||
                   strcmp(a, "--no-fold") == 0 || strcmp(a, "--target") == 0 ||
                   strcmp(a, "--allow-file") == 0 || strcmp(a, "--allow-out-file") == 0 ||
                   strcmp(a, "--allow-net") == 0 || strcmp(a, "--require-sha") == 0 ||
                   strcmp(a, "--clamp-bounds") == 0) {
            want_jyt = 1;
            if (strcmp(a, "--target") == 0 && i + 1 < argc) i++;
        } else if (a[0] != '-') {
            input = a;
            if (ends_with(a, ".jyt") || ends_with(a, ".ktp")) want_jyt = 1;
            else if (ends_with(a, ".jy")) want_jy = 1;
        }
    }

    if (show_ver && argc == 2) {
        puts("jytronc 20.0.0 (unified Jytron .jyt streaming + legacy .jy driver, zero Python)");
        return 0;
    }

    if (want_jy && want_jyt) {
        fprintf(stderr, "jytronc: cannot mix legacy .jy input with .jyt-only compiler flags\n");
        return 1;
    }

    const char *target_bin = (want_jy || (input && ends_with(input, ".jy"))) ? "jytron" : "jytron-jyt";
    char path[1024];
    build_sibling(argv[0], target_bin, path, sizeof(path));
    if (strcmp(target_bin, "jytron") == 0) {
        /* The legacy binary selects AOT compiler mode by argv[0], while
         * -c is runtime inline execution mode. Preserve both dispatch paths. */
        argv[0] = want_inline ? (char *)"jytron" : (char *)"jytronc";
    } else {
        /* Do not let the dispatcher name make the streaming compiler take
         * its compatibility/version path. */
        argv[0] = (char *)"jytron-jyt";
    }

    if (strchr(path, '/') != NULL) execv(path, argv);
    else execvp(target_bin, argv);

    fprintf(stderr, "jytronc: failed to exec '%s': %s\n", path, strerror(errno));
    return 127;
}
