/* Minimal x86 CPUID helpers shared by the SIMD headers.
 *
 * <cpuid.h> is deliberately NOT included: on GCC 10 (manylinux2014) it
 * redefines __get_cpuid / __get_cpuid_count / __get_cpuid_max when the same
 * translation unit pulls it in through more than one header, which breaks
 * the build.  These helpers mirror the subset of <cpuid.h> we use.
 * Included only from x86 translation units. */
#ifndef JY_CPUID_H
#define JY_CPUID_H

#include <stdint.h>

static inline unsigned int jy_cpuid_max_leaf(unsigned int ext) {
    unsigned int a, b, c, d;
    __asm__ volatile("cpuid"
                     : "=a"(a), "=b"(b), "=c"(c), "=d"(d)
                     : "a"(ext & 0x80000000u), "c"(0u));
    return a;
}

static inline int jy_get_cpuid_count(unsigned int leaf, unsigned int sub,
                                     unsigned int *a, unsigned int *b,
                                     unsigned int *c, unsigned int *d) {
    if (leaf > jy_cpuid_max_leaf(leaf)) return 0;
    __asm__ volatile("cpuid"
                     : "=a"(*a), "=b"(*b), "=c"(*c), "=d"(*d)
                     : "a"(leaf), "c"(sub));
    return 1;
}

static inline int jy_get_cpuid(unsigned int leaf, unsigned int *a,
                               unsigned int *b, unsigned int *c,
                               unsigned int *d) {
    return jy_get_cpuid_count(leaf, 0u, a, b, c, d);
}

#endif
