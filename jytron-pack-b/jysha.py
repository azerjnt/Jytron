def sha256h(d, n, m): return 0x5E004000 | (m << 16) | (n << 5) | d
def sha256h2(d, n, m): return 0x5E005000 | (m << 16) | (n << 5) | d
def sha256su1(d, n, m): return 0x5E006000 | (m << 16) | (n << 5) | d
def sha256su0(d, n): return 0x5E282800 | (n << 5) | d
def add4s(d, n, m): return 0x4EA08400 | (m << 16) | (n << 5) | d
def mov16b(d, n): return 0x4EA01C00 | (n << 16) | (n << 5) | d
def rev32_16b(d, n): return 0x6E200800 | (n << 5) | d
def ld1_4s(t, n): return 0x4C407800 | (n << 5) | t
def st1_4s(t, n): return 0x4C007800 | (n << 5) | t
def ldr_q(t, n, off): return 0x3DC00000 | ((off // 16) << 10) | (n << 5) | t
def str_q(t, n, off): return 0x3D800000 | ((off // 16) << 10) | (n << 5) | t
import math
import jyasm as A
def _primes(n):
    p, k = [], 2
    while len(p) < n:
        if all(k % q for q in p):
            p.append(k)
        k += 1
    return p
def _icbrt(n):
    lo, hi = 0, 1 << 70
    while lo < hi:
        m = (lo + hi + 1) // 2
        if m * m * m <= n:
            lo = m
        else:
            hi = m - 1
    return lo
K = [_icbrt(p << 96) & 0xFFFFFFFF for p in _primes(64)]
H0 = [math.isqrt(p << 64) & 0xFFFFFFFF for p in _primes(8)]
def sha_block(a):
    # x0 = durum (32 bayt), x1 = blok (64 bayt), x2 = K (256 bayt). Bozar: v0-v7, v16-v19
    a.label("sha_block")
    a.e(ldr_q(16, 0, 0)); a.e(ldr_q(17, 0, 16))
    a.e(mov16b(18, 16)); a.e(mov16b(19, 17))
    for k in range(4):
        a.e(ldr_q(k, 1, 16 * k)); a.e(rev32_16b(k, k))
    for i in range(16):
        w = i % 4
        a.e(ldr_q(6, 2, 16 * i))
        a.e(add4s(4, w, 6))
        a.e(mov16b(5, 16))
        a.e(sha256h(16, 17, 4))
        a.e(sha256h2(17, 5, 4))
        if i < 12:
            a.e(sha256su0(w, (i + 1) % 4))
            a.e(sha256su1(w, (i + 2) % 4, (i + 3) % 4))
    a.e(add4s(16, 16, 18)); a.e(add4s(17, 17, 19))
    a.e(str_q(16, 0, 0)); a.e(str_q(17, 0, 16))
    a.e(A.RET)
