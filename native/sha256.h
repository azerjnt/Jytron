/* FIPS 180-4 SHA-256 (standalone C11, zero external dependencies). */
#ifndef JYTRON_SHA256_H
#define JYTRON_SHA256_H

#include <stddef.h>
#include <stdint.h>
#include <string.h>

typedef struct {
    uint32_t state[8];
    uint64_t bitlen;
    uint8_t data[64];
    size_t datalen;
} JySha256;

static const uint32_t JY_SHA_K[64] = {
    0x428a2f98U,0x71374491U,0xb5c0fbcfU,0xe9b5dba5U,0x3956c25bU,0x59f111f1U,0x923f82a4U,0xab1c5ed5U,
    0xd807aa98U,0x12835b01U,0x243185beU,0x550c7dc3U,0x72be5d74U,0x80deb1feU,0x9bdc06a7U,0xc19bf174U,
    0xe49b69c1U,0xefbe4786U,0x0fc19dc6U,0x240ca1ccU,0x2de92c6fU,0x4a7484aaU,0x5cb0a9dcU,0x76f988daU,
    0x983e5152U,0xa831c66dU,0xb00327c8U,0xbf597fc7U,0xc6e00bf3U,0xd5a79147U,0x06ca6351U,0x14292967U,
    0x27b70a85U,0x2e1b2138U,0x4d2c6dfcU,0x53380d13U,0x650a7354U,0x766a0abbU,0x81c2c92eU,0x92722c85U,
    0xa2bfe8a1U,0xa81a664bU,0xc24b8b70U,0xc76c51a3U,0xd192e819U,0xd6990624U,0xf40e3585U,0x106aa070U,
    0x19a4c116U,0x1e376c08U,0x2748774cU,0x34b0bcb5U,0x391c0cb3U,0x4ed8aa4aU,0x5b9cca4fU,0x682e6ff3U,
    0x748f82eeU,0x78a5636fU,0x84c87814U,0x8cc70208U,0x90befffaU,0xa4506cebU,0xbef9a3f7U,0xc67178f2U
};

static inline uint32_t jy_rotr32(uint32_t x, uint32_t n) {
    return (x >> n) | (x << (32U - n));
}

static inline void jy_sha256_transform(JySha256 *ctx, const uint8_t d[64]) {
    uint32_t m[64], a, b, c, e, f, g, h, t1, t2, dd;
    for (int i = 0; i < 16; i++) {
        m[i] = ((uint32_t)d[i * 4] << 24) | ((uint32_t)d[i * 4 + 1] << 16) |
               ((uint32_t)d[i * 4 + 2] << 8) | (uint32_t)d[i * 4 + 3];
    }
    for (int i = 16; i < 64; i++) {
        uint32_t s0 = jy_rotr32(m[i - 15], 7) ^ jy_rotr32(m[i - 15], 18) ^ (m[i - 15] >> 3);
        uint32_t s1 = jy_rotr32(m[i - 2], 17) ^ jy_rotr32(m[i - 2], 19) ^ (m[i - 2] >> 10);
        m[i] = m[i - 16] + s0 + m[i - 7] + s1;
    }
    a = ctx->state[0]; b = ctx->state[1]; c = ctx->state[2]; dd = ctx->state[3];
    e = ctx->state[4]; f = ctx->state[5]; g = ctx->state[6]; h = ctx->state[7];
    for (int i = 0; i < 64; i++) {
        uint32_t S1 = jy_rotr32(e, 6) ^ jy_rotr32(e, 11) ^ jy_rotr32(e, 25);
        uint32_t ch = (e & f) ^ ((~e) & g);
        t1 = h + S1 + ch + JY_SHA_K[i] + m[i];
        uint32_t S0 = jy_rotr32(a, 2) ^ jy_rotr32(a, 13) ^ jy_rotr32(a, 22);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        t2 = S0 + maj;
        h = g; g = f; f = e; e = dd + t1;
        dd = c; c = b; b = a; a = t1 + t2;
    }
    ctx->state[0] += a; ctx->state[1] += b; ctx->state[2] += c; ctx->state[3] += dd;
    ctx->state[4] += e; ctx->state[5] += f; ctx->state[6] += g; ctx->state[7] += h;
}

static inline void jy_sha256_init(JySha256 *ctx) {
    ctx->datalen = 0;
    ctx->bitlen = 0;
    ctx->state[0] = 0x6a09e667U; ctx->state[1] = 0xbb67ae85U;
    ctx->state[2] = 0x3c6ef372U; ctx->state[3] = 0xa54ff53aU;
    ctx->state[4] = 0x510e527fU; ctx->state[5] = 0x9b05688cU;
    ctx->state[6] = 0x1f83d9abU; ctx->state[7] = 0x5be0cd19U;
}

static inline void jy_sha256_update(JySha256 *ctx, const uint8_t *data, size_t len) {
    if (len == 0) return;
    /* Complete a partial block first, then consume complete blocks directly.
       Besides avoiding one copy per input byte, this keeps the transform's
       input contiguous for callers that already provide a large buffer. */
    if (ctx->datalen != 0) {
        size_t take = 64 - ctx->datalen;
        if (take > len) take = len;
        if (take != 0) memcpy(ctx->data + ctx->datalen, data, take);
        ctx->datalen += take;
        data += take;
        len -= take;
        if (ctx->datalen == 64) {
            jy_sha256_transform(ctx, ctx->data);
            ctx->bitlen += 512;
            ctx->datalen = 0;
        }
    }
    while (len >= 64) {
        jy_sha256_transform(ctx, data);
        ctx->bitlen += 512;
        data += 64;
        len -= 64;
    }
    if (len != 0) {
        memcpy(ctx->data, data, len);
        ctx->datalen = len;
    }
}

static inline void jy_sha256_final(JySha256 *ctx, uint8_t hash[32]) {
    size_t i = ctx->datalen;
    if (i < 56) {
        ctx->data[i++] = 0x80;
        while (i < 56) ctx->data[i++] = 0;
    } else {
        ctx->data[i++] = 0x80;
        while (i < 64) ctx->data[i++] = 0;
        jy_sha256_transform(ctx, ctx->data);
        memset(ctx->data, 0, 56);
    }
    ctx->bitlen += (uint64_t)ctx->datalen * 8ULL;
    for (int j = 0; j < 8; j++)
        ctx->data[63 - j] = (uint8_t)(ctx->bitlen >> (j * 8));
    jy_sha256_transform(ctx, ctx->data);
    for (int j = 0; j < 4; j++) {
        for (int k = 0; k < 8; k++)
            hash[k * 4 + j] = (uint8_t)(ctx->state[k] >> (24 - j * 8));
    }
}

static inline void jy_sha256_hex(const uint8_t *data, size_t len, char out[65]) {
    static const char hx[] = "0123456789abcdef";
    JySha256 ctx;
    uint8_t dig[32];
    jy_sha256_init(&ctx);
    jy_sha256_update(&ctx, data, len);
    jy_sha256_final(&ctx, dig);
    for (int i = 0; i < 32; i++) {
        out[i * 2] = hx[(dig[i] >> 4) & 15];
        out[i * 2 + 1] = hx[dig[i] & 15];
    }
    out[64] = '\0';
}

#endif
