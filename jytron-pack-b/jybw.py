import sys
import jyasm as A
import jyc

def movn0(r): return 0x92800000 | r
def ld1x4(rt, rn): return 0x4CDF2000 | (rn << 5) | rt
def sdot(d, n, m): return 0x4E809400 | (m << 16) | (n << 5) | d
def eor16(d, n, m): return 0x6E201C00 | (m << 16) | (n << 5) | d
def add4s(d, n, m): return 0x4EA08400 | (m << 16) | (n << 5) | d
def addv_s(d, n): return 0x4EB1B800 | (n << 5) | d
def umov_w(d, n): return 0x0E043C00 | (n << 5) | d
def movi_ones(d): return 0x4F00E420 | d
def str_post8(t, n): return 0xF8008400 | (n << 5) | t
def subs_i(d, n, i): return 0xF1000000 | (i << 10) | (n << 5) | d
LO, NE = 3, 1

def build(mb, passes):
    a = A.Asm()
    jyc.load_imm(a, 1, mb << 20)
    a.e(A.movz(0, 0)); a.e(A.movz(2, 3)); a.e(A.movz(3, 0x22))
    a.e(movn0(4)); a.e(A.movz(5, 0)); a.e(A.movz(8, 222)); a.e(A.SVC)
    a.e(A.mov(19, 0))
    a.e(A.add_r(11, 19, 1))
    jyc.load_imm(a, 9, 0x0101010101010101)
    a.e(A.mov(10, 19))
    a.label("fill")
    a.e(str_post8(9, 10)); a.e(A.cmp_r(10, 11)); a.bcond(LO, "fill")
    a.e(movi_ones(16))
    for r in (4, 5, 6, 7):
        a.e(eor16(r, r, r))
    jyc.load_imm(a, 20, passes)
    a.label("outer")
    a.e(A.mov(10, 19))
    a.label("inner")
    a.e(ld1x4(0, 10))
    for k in range(4):
        a.e(sdot(4 + k, k, 16))
    a.e(A.cmp_r(10, 11)); a.bcond(LO, "inner")
    a.e(subs_i(20, 20, 1)); a.bcond(NE, "outer")
    a.e(add4s(4, 4, 5)); a.e(add4s(6, 6, 7)); a.e(add4s(4, 4, 6))
    a.e(addv_s(4, 4)); a.e(umov_w(0, 4))
    a.bl("print_int")
    a.e(A.movz(0, 0)); a.e(A.movz(8, 93)); a.e(A.SVC)
    jyc.print_int(a)
    a.link()
    return a.w

if __name__ == "__main__":
    mb, passes = int(sys.argv[1]), int(sys.argv[2])
    A.write_elf(build(mb, passes), f"bw_{mb}_{passes}")
    print(f"bw_{mb}_{passes} olustu")
