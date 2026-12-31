/*
 * jy_progress.h — Unified Box Progress Bar for Jytron Runtime, Converter & Downloader
 * C99/C11 clean under -Wall -Wextra -Wshadow -Werror, zero heap allocation.
 */
#ifndef JY_PROGRESS_H
#define JY_PROGRESS_H

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#if defined(__unix__) || defined(__APPLE__)
#include <sys/ioctl.h>
#include <unistd.h>
#endif

static inline int jy_prog_is_tty(void) {
#if defined(__unix__) || defined(__APPLE__)
    return isatty(STDERR_FILENO);
#else
    return 0;
#endif
}

static inline int jy_prog_term_cols(void) {
    int cols = 0;
#if defined(__unix__) || defined(__APPLE__)
    struct winsize ws;
    if (ioctl(STDERR_FILENO, TIOCGWINSZ, &ws) == 0 && ws.ws_col > 0) {
        cols = (int)ws.ws_col;
    }
#endif
    if (cols <= 0) {
        const char *env = getenv("COLUMNS");
        if (env && *env) cols = atoi(env);
    }
    if (cols <= 0) cols = 72;
    if (cols < 32) cols = 32;
    if (cols > 200) cols = 200;
    return cols;
}

static inline double jy_prog_now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static inline void jy_prog_emit_line(const char *label, int pct, int show_dots,
                                     int filled, int seg_start, int seg_len,
                                     const char *suffix, int is_tty, int finished) {
    int cols = is_tty ? jy_prog_term_cols() : 80;
    int max_w = (cols > 1) ? (cols - 1) : 79;
    const char *lbl = label ? label : "working";
    const char *suf = suffix ? suffix : "";
    int suf_len = (int)strlen(suf);
    int lbl_len = (int)strlen(lbl);

    const char *prefix = (max_w >= 46) ? "[jytron] " : "";
    int prefix_len = (int)strlen(prefix);
    int bar_w = 20;
    int pct_len = 7; /* "| 100%" */

    /* Reserve room for prefix + label + " |" + bar + "| xxx%" + optional " suffix" */
    int suf_room = (suf_len > 0) ? (suf_len + 1) : 0;
    int lbl_w = (max_w >= 76) ? 22 : lbl_len;
    if (lbl_w < lbl_len) lbl_w = lbl_len;
    if (lbl_w > 22) lbl_w = 22;

    while (prefix_len + lbl_w + 2 + bar_w + pct_len + suf_room > max_w && bar_w > 8) {
        bar_w--;
    }
    if (prefix_len + lbl_w + 2 + bar_w + pct_len + suf_room > max_w && lbl_w > 12) {
        lbl_w = max_w - (prefix_len + 2 + bar_w + pct_len + suf_room);
        if (lbl_w < 8) lbl_w = 8;
    }
    if (prefix_len + lbl_w + 2 + bar_w + pct_len + suf_room > max_w && suf_room > 0) {
        int allow_suf = max_w - (prefix_len + lbl_w + 2 + bar_w + pct_len) - 1;
        if (allow_suf < 4) {
            suf_len = 0;
            suf_room = 0;
        } else if (allow_suf < suf_len) {
            suf_len = allow_suf;
            suf_room = suf_len + 1;
        }
    }
    if (prefix_len + lbl_w + 2 + bar_w + pct_len + suf_room > max_w) {
        lbl_w = max_w - (prefix_len + 2 + bar_w + pct_len + suf_room);
        if (lbl_w < 1) lbl_w = 1;
    }

    if (is_tty) fputs("\r\x1b[2K", stderr);
    fputs(prefix, stderr);
    int printed_lbl = lbl_len < lbl_w ? lbl_len : lbl_w;
    fprintf(stderr, "%.*s", printed_lbl, lbl);
    for (int i = printed_lbl; i < lbl_w; i++) fputc(' ', stderr);
    fputs(" |", stderr);
    for (int i = 0; i < bar_w; i++) {
        int on;
        if (show_dots) {
            int pos = (seg_len > 0 && bar_w > seg_len) ? seg_start : 0;
            on = (i >= pos && i < pos + seg_len);
        } else {
            on = (i < filled);
        }
        fputs(on ? "\xE2\x96\x88" : "\xE2\x96\x91", stderr);
    }
    if (show_dots) {
        fputs("|  ...", stderr);
    } else {
        fprintf(stderr, "| %3d%%", pct);
    }
    if (suf_len > 0) {
        fprintf(stderr, " %.*s", suf_len, suf);
    }
    if (finished || !is_tty) fputc('\n', stderr);
    fflush(stderr);
}

static inline void jy_prog_draw(const char *label, uint64_t done, uint64_t total,
                                const char *suffix, double *last_ts) {
    int finished = (total > 0ULL && done >= total);
    int is_tty = jy_prog_is_tty();
    int pct = 0;
    if (total > 0ULL) {
        if (done >= total) pct = 100;
        else pct = (int)((done * 100ULL) / total);
    }

    if (!finished && last_ts != NULL) {
        if (is_tty) {
            double now = jy_prog_now_s();
            if (*last_ts > 0.0 && (now - *last_ts) < 0.080) return;
            *last_ts = now;
        } else {
            /* In non-TTY mode, only print at 0%, 25%, 50%, 75% to avoid log spam. */
            int bucket = pct / 25;
            if (*last_ts > 0.0 && bucket <= (int)(*last_ts - 1.0)) return;
            *last_ts = (double)(bucket + 1);
        }
    } else if (last_ts != NULL) {
        *last_ts = is_tty ? jy_prog_now_s() : 5.0;
    }

    int cols = is_tty ? jy_prog_term_cols() : 80;
    int max_w = (cols > 1) ? (cols - 1) : 79;
    int prefix_len = (max_w >= 46) ? 9 : 0;
    int lbl_len = label ? (int)strlen(label) : 7;
    int lbl_w = (max_w >= 76) ? 22 : (lbl_len > 22 ? 22 : lbl_len);
    int suf_room = (suffix && *suffix) ? ((int)strlen(suffix) + 1) : 0;
    int bar_w = 20;
    while (prefix_len + lbl_w + 2 + bar_w + 7 + suf_room > max_w && bar_w > 8) bar_w--;
    int filled = (pct * bar_w) / 100;
    if (filled < 0) filled = 0;
    if (filled > bar_w) filled = bar_w;

    jy_prog_emit_line(label, pct, 0, filled, 0, 0, suffix, is_tty, finished);
}

static inline void jy_prog_indeterminate(const char *label, unsigned tick,
                                         const char *suffix, double *last_ts) {
    int is_tty = jy_prog_is_tty();
    if (last_ts != NULL) {
        double now = jy_prog_now_s();
        double min_dt = is_tty ? 0.095 : 5.0;
        if (*last_ts > 0.0 && (now - *last_ts) < min_dt) return;
        *last_ts = now;
    }
    int cols = is_tty ? jy_prog_term_cols() : 80;
    int max_w = (cols > 1) ? (cols - 1) : 79;
    int bar_w = (max_w >= 70) ? 20 : ((max_w >= 52) ? 12 : 8);
    int seg = (bar_w >= 16) ? 5 : 3;
    int span = bar_w - seg;
    if (span < 1) span = 1;
    int pos = (int)(tick % (unsigned)(span * 2));
    if (pos > span) pos = span * 2 - pos;

    jy_prog_emit_line(label, 0, 1, 0, pos, seg, suffix, is_tty, 0);
}

#endif /* JY_PROGRESS_H */
