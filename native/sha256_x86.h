/* Optional x86 SHA-NI acceleration for Jytron's native VM hook.
 *
 * This header is intentionally included by jytron.c, not by the standalone
 * sha256.h users.  The portable scalar transform remains the fallback for
 * other architectures and for x86 CPUs without SHA/SSSE3/SSE4.1 support.
 */
#ifndef JYTRON_SHA256_X86_H
#define JYTRON_SHA256_X86_H

#include <stddef.h>
#include <stdint.h>
#include "sha256.h"

#if defined(__x86_64__) && defined(__GNUC__) && __GNUC__ >= 8
#include "jy_cpuid.h"
#include <immintrin.h>
#define JYTRON_SHA256_X86_AVAILABLE 1
#define JYTRON_SHA256_TARGET __attribute__((target("sha,ssse3,sse4.1")))

static inline int jy_sha256_x86_supported(void) {
    unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
    /* GCC 10 does not accept __builtin_cpu_supports("sha").  Read the
     * architectural feature bits directly so older manylinux toolchains can
     * build the runtime while retaining the scalar fallback. */
    if (!jy_get_cpuid_count(7, 0, &eax, &ebx, &ecx, &edx) ||
        (ebx & (1u << 29)) == 0) return 0; /* SHA extensions */
    if (!jy_get_cpuid(1, &eax, &ebx, &ecx, &edx)) return 0;
    return (ecx & (1u << 9)) != 0 && (ecx & (1u << 19)) != 0; /* SSSE3, SSE4.1 */
}

/* Two SHA256RNDS2 instructions perform four rounds.  The message schedule is
 * kept identical to jy_sha256_transform; only the compression rounds use the
 * hardware instruction.  Keeping the vectors live across the batch avoids
 * reloading the chaining state for every 64-byte block. */
JYTRON_SHA256_TARGET static void jy_sha256_x86_batch(
    uint32_t state[8], const uint8_t *data, size_t count
) {
    __m128i tmp = _mm_loadu_si128((const __m128i *)&state[0]);
    __m128i state1 = _mm_loadu_si128((const __m128i *)&state[4]);
    tmp = _mm_shuffle_epi32(tmp, 0xB1);       /* CDAB */
    state1 = _mm_shuffle_epi32(state1, 0x1B); /* EFGH */
    __m128i state0 = _mm_alignr_epi8(tmp, state1, 8); /* ABEF */
    state1 = _mm_blend_epi16(state1, tmp, 0xF0);      /* CDGH */
    uint32_t m[64];

    while (count-- != 0) {
        __m128i abef_save = state0;
        __m128i cdgh_save = state1;
        for (int i = 0; i < 16; i++) {
            m[i] = ((uint32_t)data[i * 4] << 24) |
                   ((uint32_t)data[i * 4 + 1] << 16) |
                   ((uint32_t)data[i * 4 + 2] << 8) |
                   (uint32_t)data[i * 4 + 3];
        }
        for (int i = 16; i < 64; i++) {
            uint32_t s0 = jy_rotr32(m[i - 15], 7) ^
                          jy_rotr32(m[i - 15], 18) ^ (m[i - 15] >> 3);
            uint32_t s1 = jy_rotr32(m[i - 2], 17) ^
                          jy_rotr32(m[i - 2], 19) ^ (m[i - 2] >> 10);
            m[i] = m[i - 16] + s0 + m[i - 7] + s1;
        }
        for (int i = 0; i < 64; i += 4) {
            __m128i msg = _mm_set_epi32(
                (int32_t)(m[i + 3] + JY_SHA_K[i + 3]),
                (int32_t)(m[i + 2] + JY_SHA_K[i + 2]),
                (int32_t)(m[i + 1] + JY_SHA_K[i + 1]),
                (int32_t)(m[i] + JY_SHA_K[i])
            );
            state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
            msg = _mm_shuffle_epi32(msg, 0x0E);
            state0 = _mm_sha256rnds2_epu32(state0, state1, msg);
        }
        state0 = _mm_add_epi32(state0, abef_save);
        state1 = _mm_add_epi32(state1, cdgh_save);
        data += 64;
    }

    tmp = _mm_shuffle_epi32(state0, 0x1B);    /* FEBA */
    state1 = _mm_shuffle_epi32(state1, 0xB1); /* DCHG */
    state0 = _mm_blend_epi16(tmp, state1, 0xF0);
    state1 = _mm_alignr_epi8(state1, tmp, 8);
    _mm_storeu_si128((__m128i *)&state[0], state0);
    _mm_storeu_si128((__m128i *)&state[4], state1);
}
#endif

/* Transform count complete blocks without changing ctx->bitlen or datalen.
 * The VM owns those fields; this helper is only the compression primitive. */
static inline void jy_sha256_transform_batch(
    JySha256 *ctx, const uint8_t *data, size_t count
) {
#if defined(JYTRON_SHA256_X86_AVAILABLE)
    if (count != 0 && jy_sha256_x86_supported()) {
        jy_sha256_x86_batch(ctx->state, data, count);
        return;
    }
#endif
    while (count-- != 0) {
        jy_sha256_transform(ctx, data);
        data += 64;
    }
}

#endif
