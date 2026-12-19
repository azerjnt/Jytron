from jybw import *

def and16(d, n, m): return 0x4E201C00 | (m << 16) | (n << 5) | d
def ushr4(d, n): return 0x6F0C0400 | (n << 5) | d
def tbl(d, n, m): return 0x4E000000 | (m << 16) | (n << 5) | d
def ld1_1(t, n): return 0x4C407000 | (n << 5) | t
def movi_imm(d, i): return 0x4F00E400 | ((i >> 5) << 16) | ((i & 31) << 5) | d

assert and16(0, 1, 2) == 0x4E221C20
assert tbl(0, 1, 2) == 0x4E020020
assert ushr4(0, 0) == 0x6F0C0400
assert ld1_1(0, 0) == 0x4C407000

TAB = [3 * i + 1 for i in range(16)]
PAT = 0x21

def build4(mb, passes):
    a = A.Asm()
    n = mb << 20
    jyc.load_imm(a, 1, n + 4096)
    a.e(A.movz(0, 0)); a.e(A.movz(2, 3)); a.e(A.movz(3, 0x22))
    a.e(movn0(4)); a.e(A.movz(5, 0)); a.e(A.movz(8, 222)); a.e(A.SVC)
    a.e(A.mov(19, 0))
    jyc.load_imm(a, 12, n)
    a.e(A.add_r(11, 19, 12))
    jyc.load_imm(a, 9, 0x0101010101010101 * PAT)
    a.e(A.mov(10, 19))
    a.label("fill")
    a.e(str_post8(9, 10)); a.e(A.cmp_r(10, 11)); a.bcond(LO, "fill")
    lo = sum(TAB[i] << (8 * i) for i in range(8))
    hi = sum(TAB[8 + i] << (8 * i) for i in range(8))
    a.e(A.mov(12, 11))
    jyc.load_imm(a, 9, lo); a.e(str_post8(9, 12))
    jyc.load_imm(a, 9, hi); a.e(str_post8(9, 12))
    a.e(ld1_1(17, 11))
    a.e(movi_imm(18, 0x0F)); a.e(movi_ones(16))
    for r in range(20, 28):
        a.e(eor16(r, r, r))
    jyc.load_imm(a, 20, passes)
    a.label("outer")
    a.e(A.mov(10, 19))
    a.label("inner")
    a.e(ld1x4(0, 10))
    for k in range(4):
        a.e(and16(8 + k, k, 18)); a.e(ushr4(12 + k, k))
    for k in range(4):
        a.e(tbl(8 + k, 17, 8 + k)); a.e(tbl(12 + k, 17, 12 + k))
    for k in range(4):
        a.e(sdot(20 + k, 8 + k, 16)); a.e(sdot(24 + k, 12 + k, 16))
    a.e(A.cmp_r(10, 11)); a.bcond(LO, "inner")
    a.e(subs_i(20, 20, 1)); a.bcond(NE, "outer")
    for i in range(1, 8):
        a.e(add4s(20, 20, 20 + i))
    a.e(addv_s(20, 20)); a.e(umov_w(0, 20))
    a.bl("print_int")
    a.e(A.movz(0, 0)); a.e(A.movz(8, 93)); a.e(A.SVC)
    jyc.print_int(a)
    a.link()
    return a.w

if __name__ == "__main__":
    mb, passes = int(sys.argv[1]), int(sys.argv[2])
    A.write_elf(build4(mb, passes), f"bw4_{mb}_{passes}")
    print(f"bw4_{mb}_{passes} olustu, beklenen: {(mb << 20) * (TAB[PAT & 15] + TAB[PAT >> 4]) * passes}")
