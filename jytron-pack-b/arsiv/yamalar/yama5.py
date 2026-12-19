import sys
p = "jyc2.py"
s = open(p, encoding="utf-8").read()
def rep(old, new):
    global s
    if s.count(old) != 1:
        print("ESLESME YOK:", old); sys.exit(1)
    s = s.replace(old, new)
rep("NREG = 8", '''NREG = 8

def movn0(r): return 0x92800000 | r
def lsr_i(d, n, k): return 0xD340FC00 | (k << 16) | (n << 5) | d
def lsl_i(d, n, k): return 0xD3400000 | (((64 - k) % 64) << 16) | ((63 - k) << 10) | (n << 5) | d
def and15(d, n): return 0x92400C00 | (n << 5) | d
def and1(d, n): return 0x92400000 | (n << 5) | d
def lslv(d, n, m): return 0x9AC02000 | (m << 16) | (n << 5) | d
def lsrv(d, n, m): return 0x9AC02400 | (m << 16) | (n << 5) | d
def bic(d, n, m): return 0x8A200000 | (m << 16) | (n << 5) | d
def orr_r(d, n, m): return 0xAA000000 | (m << 16) | (n << 5) | d
def ldrb_r(t, n, m): return 0x38606800 | (m << 16) | (n << 5) | t
def strb_r(t, n, m): return 0x38206800 | (m << 16) | (n << 5) | t
assert lsr_i(0, 1, 5) == 0xD345FC20 and lsl_i(0, 1, 4) == 0xD37CEC20
assert and15(0, 1) == 0x92400C20 and and1(0, 1) == 0x92400020
assert lslv(0, 1, 2) == 0x9AC22020 and lsrv(0, 1, 2) == 0x9AC22420
assert bic(0, 1, 2) == 0x8A220020 and orr_r(0, 1, 2) == 0xAA020020
assert ldrb_r(0, 1, 2) == 0x38626820 and strb_r(0, 1, 2) == 0x38226820

def pidx(a, i, off):
    a.e(lsr_i(13, i, 5)); a.e(lsl_i(13, 13, 4))
    a.e(and15(14, i)); a.e(A.add_r(13, 13, 14))
    a.e(lsr_i(15, i, 4)); a.e(and1(15, 15)); a.e(lsl_i(15, 15, 2))
    load_imm(a, 14, off); a.e(A.add_r(14, 14, 28))''')
rep("frame = (ab + 15) // 16 * 16", '''pks = {}
    pt = 0
    for op, arg in code:
        if op == J.PDIM:
            if arg[0] in pks or arg[0] in arr:
                raise ValueError("ad iki kez tanimli: " + arg[0])
            pks[arg[0]] = (pt, arg[1])
            pt += arg[1] // 2
    frame = (ab + 15) // 16 * 16''')
rep("vs = []", '''if pt:
        load_imm(a, 1, pt)
        a.e(A.movz(0, 0)); a.e(A.movz(2, 3)); a.e(A.movz(3, 0x22))
        a.e(movn0(4)); a.e(A.movz(5, 0)); a.e(A.movz(8, 222)); a.e(A.SVC)
        a.e(A.cmp_i(0, 0)); a.bcond(4, "mfail")
        a.e(A.mov(28, 0))
    vs = []''')
rep("elif op == J.DIM:", "elif op == J.DIM or op == J.PDIM:")
rep("elif op == J.ALOAD:", '''elif op == J.ALOAD and arg in pks:
            i = vs.pop()
            off, n = pks[arg]
            load_imm(a, 12, n)
            a.e(A.cmp_r(i, 12)); a.bcond(2, "oob")
            pidx(a, i, off)
            d = tmp(vs)
            a.e(ldrb_r(d, 14, 13)); a.e(lsrv(d, d, 15)); a.e(and15(d, d))
            vs.append(d)
        elif op == J.ASTORE and arg in pks:
            v = vs.pop()
            i = vs.pop()
            off, n = pks[arg]
            load_imm(a, 12, n)
            a.e(A.cmp_r(i, 12)); a.bcond(2, "oob")
            a.e(A.cmp_i(v, 16)); a.bcond(2, "oob")
            pidx(a, i, off)
            a.e(ldrb_r(12, 14, 13))
            a.e(A.movz(9, 15)); a.e(lslv(9, 9, 15)); a.e(bic(12, 12, 9))
            a.e(lslv(10, v, 15)); a.e(orr_r(12, 12, 10))
            a.e(strb_r(12, 14, 13))
        elif op == J.ALOAD:''')
rep('a.label("oob")', '''a.label("mfail")
    a.e(A.movz(0, 3)); a.e(A.movz(8, 93)); a.e(A.SVC)
    a.label("oob")''')
open(p, "w", encoding="utf-8").write(s)
print("yama5 tamam")
