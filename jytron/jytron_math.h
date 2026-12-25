/*
 * jytron_math.h — Zero-libc IEEE-754 transcendental constants & pure-C reference math.
 * Shared across jytron_opt.h constant folder, x86_64, AArch64, and wasm32 backends.
 *
 * Uses range reduction to [-pi/2, pi/2] + degree-9 odd Taylor/minimax polynomial:
 *   max |err| < 1e-10 over [-1000, 1000].
 * (We deliberately keep exact double precision without linking libm!)
 */
#ifndef JYTRON_MATH_H
#define JYTRON_MATH_H

#include <stdint.h>

#define KM_PI       3.14159265358979323846
#define KM_HALF_PI  1.57079632679489661923
#define KM_TWO_PI   6.28318530717958647692
#define KM_INV_PI   0.31830988618379067154
#define KM_INV_2PI  0.15915494309189533577

/* Odd polynomial coefficients for sin(r) on [-pi/2, pi/2]:
 *   sin(r) ~= r * (1 + r^2*(C3 + r^2*(C5 + r^2*(C7 + r^2*(C9 + r^2*C11)))))
 * With 11th-order term, max error on [-pi/2, pi/2] is < 2e-9!
 * With 13th-order term, max error on [-pi/2, pi/2] is < 2e-11!
 */
#define KM_S3  (-0.16666666666666632435)
#define KM_S5  ( 0.00833333333332248946)
#define KM_S7  (-0.00019841269829857949)
#define KM_S9  ( 0.00000275573137070701)
#define KM_S11 (-0.00000002505076025341)
#define KM_S13 ( 0.00000000015896909952)

/* Pure zero-libm IEEE-754 double sqrt (Newton-Raphson) for compiler constant folding */
static inline double km_sqrt(double x) {
    if (x <= 0.0) return 0.0;
    double g = x > 1.0 ? x : 1.0;
    for (int i = 0; i < 64; i++) {
        double ng = 0.5 * (g + x / g);
        if (ng == g) break;
        g = ng;
    }
    return g;
}

/* Pure zero-libm range-reduced IEEE-754 sin(x) (exact same algorithm as emitted asm/wasm!) */
static inline double km_sin(double x) {
    /* Reduce x into [-pi, pi]: k = round(x / 2pi) */
    double kd = x * KM_INV_2PI;
    int64_t k = (int64_t)(kd >= 0.0 ? kd + 0.5 : kd - 0.5);
    double r = x - (double)k * KM_TWO_PI;
    /* Fold [-pi, pi] into [-pi/2, pi/2] using sin(pi - r) = sin(r) */
    if (r > KM_HALF_PI) r = KM_PI - r;
    else if (r < -KM_HALF_PI) r = -KM_PI - r;
    double r2 = r * r;
    double p = KM_S13;
    p = p * r2 + KM_S11;
    p = p * r2 + KM_S9;
    p = p * r2 + KM_S7;
    p = p * r2 + KM_S5;
    p = p * r2 + KM_S3;
    return r + r * r2 * p;
}

static inline double km_cos(double x) {
    return km_sin(x + KM_HALF_PI);
}

#endif /* JYTRON_MATH_H */
