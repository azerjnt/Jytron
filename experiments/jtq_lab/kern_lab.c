/* JTQ8 matvec kernel lab (7B-shaped).
 *   REF : worker semantics (tools/jtqk/jtqk_worker.c): double decode + MAC, per value
 *   V1  : algebraic split  sum((mn + q*s) * x) = mn*sum(x) + s*sum(q*x), float SIMD
 *   V2  : V1 + per-block int8 quantization of x; int32 accumulation of q*xq
 * Block layout (worker): u16 mode(0) | u16 mn(f16) | u16 scale(f16) | u8 q[256]  => 262 bytes.
 * Build: gcc -O3 -march=native -o kern_lab kern_lab.c -lm
 * Run:   ./kern_lab ROWS COLS REPS
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <sys/resource.h>

#define BLK 256
#define BLK_BYTES 262

static uint16_t f32_to_f16(float f) {
    uint32_t x; memcpy(&x, &f, 4);
    uint32_t s = (x >> 16) & 0x8000;
    int e = (int)((x >> 23) & 0xff) - 127 + 15;
    uint32_t m = x & 0x7fffff;
    if (e <= 0) return (uint16_t)s;
    if (e >= 31) return (uint16_t)(s | 0x7c00);
    return (uint16_t)(s | ((uint32_t)e << 10) | (m >> 13));
}
static float f16_to_f32(uint16_t h) {
    int s = (h >> 15) & 1, e = (h >> 10) & 31, m = h & 1023;
    double v = (e == 0) ? ldexp((double)m, -24) : ldexp((double)(1024 + m), e - 25);
    return (float)(s ? -v : v);
}
static double cpu_s(void) {
    struct rusage r; getrusage(RUSAGE_SELF, &r);
    return r.ru_utime.tv_sec + r.ru_utime.tv_usec * 1e-6 + r.ru_stime.tv_sec + r.ru_stime.tv_usec * 1e-6;
}
static double wall_s(void) {
    struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}
static uint32_t rng_state = 12345;
static uint32_t rnd(void) { rng_state ^= rng_state << 13; rng_state ^= rng_state >> 17; rng_state ^= rng_state << 5; return rng_state; }

/* Row-major blocks: rows x (cols/256) blocks, each BLK_BYTES. */
static uint8_t *make_data(int rows, int cols) {
    int nb = cols / BLK;
    size_t sz = (size_t)rows * nb * BLK_BYTES;
    uint8_t *d = malloc(sz);
    for (size_t b = 0; b < (size_t)rows * nb; b++) {
        uint8_t *p = d + b * BLK_BYTES;
        p[0] = 0; p[1] = 0;                        /* mode 0 = quantized */
        float mn = ((float)(rnd() % 2001) - 1000.0f) * 1e-4f;
        float sc = ((float)(rnd() % 1000) + 1.0f) * 1e-6f;
        uint16_t hmn = f32_to_f16(mn), hsc = f32_to_f16(sc);
        p[2] = hmn & 0xff; p[3] = hmn >> 8; p[4] = hsc & 0xff; p[5] = hsc >> 8;
        for (int i = 0; i < BLK; i++) p[6 + i] = (uint8_t)(rnd() & 0xff);
    }
    return d;
}

/* ---------- REF ---------- */
static void ref_matvec(const uint8_t *d, int rows, int cols, const double *x, double *out) {
    int nb = cols / BLK;
    for (int r = 0; r < rows; r++) {
        double acc = 0.0;
        for (int b = 0; b < nb; b++) {
            const uint8_t *p = d + ((size_t)r * nb + b) * BLK_BYTES;
            double mn = f16_to_f32((uint16_t)(p[2] | (p[3] << 8)));
            double scale = f16_to_f32((uint16_t)(p[4] | (p[5] << 8)));
            const uint8_t *q = p + 6;
            for (int i = 0; i < BLK; i++) {
                float w = (float)(mn + (double)q[i] * scale);
                acc = acc + (double)w * x[b * BLK + i];
            }
        }
        out[r] = (double)(float)acc;
    }
}

/* Per-block scalar pre: sum of x per block (float), used by V1/V2. */
static void prep_x(const float *x, int cols, float *sumx) {
    int nb = cols / BLK;
    for (int b = 0; b < nb; b++) {
        float s = 0.0f;
        for (int i = 0; i < BLK; i++) s += x[b * BLK + i];
        sumx[b] = s;
    }
}

/* ---------- V1: float SIMD, algebraic split ---------- */
static void v1_matvec(const uint8_t *d, int rows, int cols, const float *x, const float *sumx, float *out) {
    int nb = cols / BLK;
    for (int r = 0; r < rows; r++) {
        float acc = 0.0f;
        for (int b = 0; b < nb; b++) {
            const uint8_t *p = d + ((size_t)r * nb + b) * BLK_BYTES;
            float mn, sc;
            { uint16_t h1 = (uint16_t)(p[2] | (p[3] << 8)); mn = f16_to_f32(h1); }
            { uint16_t h2 = (uint16_t)(p[4] | (p[5] << 8)); sc = f16_to_f32(h2); }
            const uint8_t *q = p + 6;
            const float *xb = x + b * BLK;
            float dot = 0.0f;
            for (int i = 0; i < BLK; i++) dot += (float)q[i] * xb[i];
            acc += mn * sumx[b] + sc * dot;
        }
        out[r] = acc;
    }
}

/* ---------- V2: int8 x, int32 accumulate ---------- */
static void v2_matvec(const uint8_t *d, int rows, int cols, const float *sumx, const int8_t *xq, const float *xs, float *out) {
    int nb = cols / BLK;
    for (int r = 0; r < rows; r++) {
        float acc = 0.0f;
        for (int b = 0; b < nb; b++) {
            const uint8_t *p = d + ((size_t)r * nb + b) * BLK_BYTES;
            float mn = f16_to_f32((uint16_t)(p[2] | (p[3] << 8)));
            float sc = f16_to_f32((uint16_t)(p[4] | (p[5] << 8)));
            const uint8_t *q = p + 6;
            const int8_t *xb = xq + b * BLK;
            int32_t dot = 0;
            for (int i = 0; i < BLK; i++) dot += (int32_t)q[i] * (int32_t)xb[i];
            acc += mn * sumx[b] + sc * xs[b] * (float)dot;
        }
        out[r] = acc;
    }
}

static void quant_x(const float *x, int cols, int8_t *xq, float *xs) {
    int nb = cols / BLK;
    for (int b = 0; b < nb; b++) {
        float amax = 0.0f;
        for (int i = 0; i < BLK; i++) { float a = fabsf(x[b * BLK + i]); if (a > amax) amax = a; }
        float s = amax > 0 ? amax / 127.0f : 1.0f;
        xs[b] = s;
        for (int i = 0; i < BLK; i++) {
            int v = (int)lrintf(x[b * BLK + i] / s);
            if (v > 127) v = 127; if (v < -127) v = -127;
            xq[b * BLK + i] = (int8_t)v;
        }
    }
}

static double rel_err(const double *a, const float *b, int n) {
    double num = 0, den = 0;
    for (int i = 0; i < n; i++) { double d = a[i] - b[i]; num += d * d; den += a[i] * a[i]; }
    return sqrt(num / (den > 0 ? den : 1));
}

int main(int argc, char **argv) {
    int rows = argc > 1 ? atoi(argv[1]) : 18944;
    int cols = argc > 2 ? atoi(argv[2]) : 3584;
    int reps = argc > 3 ? atoi(argv[3]) : 5;
    if (cols % BLK) { fprintf(stderr, "cols must be multiple of 256\n"); return 2; }
    int nb = cols / BLK;
    uint8_t *d = make_data(rows, cols);
    double *x64 = malloc(sizeof(double) * cols);
    float *x = malloc(sizeof(float) * cols), *sumx = malloc(sizeof(float) * nb);
    int8_t *xq = malloc(cols); float *xs = malloc(sizeof(float) * nb);
    double *y_ref = malloc(sizeof(double) * rows);
    float *y1 = malloc(sizeof(float) * rows), *y2 = malloc(sizeof(float) * rows);
    for (int i = 0; i < cols; i++) { x[i] = ((float)(rnd() % 2001) - 1000.0f) * 1e-3f; x64[i] = x[i]; }
    prep_x(x, cols, sumx);
    quant_x(x, cols, xq, xs);

    double best_r = 1e30, best_1 = 1e30, best_2 = 1e30;
    double cpu_r = 0, cpu_1 = 0, cpu_2 = 0;
    for (int k = 0; k < reps; k++) {
        double w0 = wall_s(), c0 = cpu_s();
        ref_matvec(d, rows, cols, x64, y_ref);
        double w1 = wall_s(), c1 = cpu_s();
        if (w1 - w0 < best_r) { best_r = w1 - w0; cpu_r = c1 - c0; }
        w0 = wall_s(); c0 = cpu_s();
        v1_matvec(d, rows, cols, x, sumx, y1);
        w1 = wall_s(); c1 = cpu_s();
        if (w1 - w0 < best_1) { best_1 = w1 - w0; cpu_1 = c1 - c0; }
        w0 = wall_s(); c0 = cpu_s();
        v2_matvec(d, rows, cols, sumx, xq, xs, y2);
        w1 = wall_s(); c1 = cpu_s();
        if (w1 - w0 < best_2) { best_2 = w1 - w0; cpu_2 = c1 - c0; }
    }
    printf("shape rows=%d cols=%d reps=%d\n", rows, cols, reps);
    printf("REF  wall %.4f s  cpu %.4f s\n", best_r, cpu_r);
    printf("V1   wall %.4f s  cpu %.4f s  speed %.2fx  relerr %.3e\n", best_1, cpu_1, best_r / best_1, rel_err(y_ref, y1, rows));
    printf("V2   wall %.4f s  cpu %.4f s  speed %.2fx  relerr %.3e\n", best_2, cpu_2, best_r / best_2, rel_err(y_ref, y2, rows));
    free(d); free(x64); free(x); free(sumx); free(xq); free(xs); free(y_ref); free(y1); free(y2);
    return 0;
}
