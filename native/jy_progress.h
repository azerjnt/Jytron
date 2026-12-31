/*
 * jy_progress.h — Unified Box Progress Bar for Jytron Runtime, Converter & Downloader
 * C99/C11 clean under -Wall -Wextra -Wshadow -Werror, zero heap allocation.
 */
#ifndef JY_PROGRESS_H
#define JY_PROGRESS_H

#include <stdint.h>
#include <stdio.h>
#include <time.h>

static inline double jy_prog_now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static inline void jy_prog_draw(const char *label, uint64_t done, uint64_t total,
                                const char *suffix, double *last_ts) {
    int finished = (total > 0ULL && done >= total);
    if (!finished && last_ts != NULL) {
        double now = jy_prog_now_s();
        if (*last_ts > 0.0 && (now - *last_ts) < 0.075) return;
        *last_ts = now;
    } else if (last_ts != NULL) {
        *last_ts = jy_prog_now_s();
    }

    int pct = 0;
    if (total > 0ULL) {
        if (done >= total) pct = 100;
        else pct = (int)((done * 100ULL) / total);
    }
    const int width = 20;
    int filled = (pct * width) / 100;
    if (filled < 0) filled = 0;
    if (filled > width) filled = width;

    fprintf(stderr, "\r[jytron] %-22s |", label ? label : "working");
    for (int i = 0; i < width; i++) {
        fputs(i < filled ? "\xE2\x96\x88" : "\xE2\x96\x91", stderr);
    }
    fprintf(stderr, "| %3d%% %s   %s",
            pct,
            suffix ? suffix : "",
            finished ? "\n" : "\r");
    fflush(stderr);
}

static inline void jy_prog_indeterminate(const char *label, unsigned tick,
                                         const char *suffix, double *last_ts) {
    if (last_ts != NULL) {
        double now = jy_prog_now_s();
        if (*last_ts > 0.0 && (now - *last_ts) < 0.090) return;
        *last_ts = now;
    }
    const int width = 20;
    const int seg = 5;
    int span = width - seg;
    int pos = (int)(tick % (unsigned)(span * 2));
    if (pos > span) pos = span * 2 - pos;

    fprintf(stderr, "\r[jytron] %-22s |", label ? label : "working");
    for (int i = 0; i < width; i++) {
        fputs((i >= pos && i < pos + seg) ? "\xE2\x96\x88" : "\xE2\x96\x91", stderr);
    }
    fprintf(stderr, "|  ... %s   \r", suffix ? suffix : "");
    fflush(stderr);
}

#endif /* JY_PROGRESS_H */
