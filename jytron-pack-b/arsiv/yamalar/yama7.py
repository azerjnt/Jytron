import sys
p = "jyc2.py"
s = open(p, encoding="utf-8").read()
def rep(old, new):
    global s
    if s.count(old) != 1:
        print("ESLESME YOK:", old); sys.exit(1)
    s = s.replace(old, new)
rep("NREG = 8", '''NREG = 8

from jybw4 import sdot, and16, ushr4, tbl, ld1_1, movi_imm, eor16, addv_s, subs_i
def ldrsb_r(t, n, m): return 0x38A06800 | (m << 16) | (n << 5) | t
def and31(d, n): return 0x92401000 | (n << 5) | d
def smov_x(d, n): return 0x4E042C00 | (n << 5) | d
assert ldrsb_r(0, 1, 2) == 0x38A26820 and and31(0, 1) == 0x92401020 and smov_x(0, 1) == 0x4E042C20''')
rep("frame = (ab + 15) // 16 * 16", '''i8m = {}
    for op, arg in code:
        if op == J.I8DIM:
            if arg[0] in pks or arg[0] in arr or arg[0] in i8m:
                raise ValueError("ad iki kez tanimli: " + arg[0])
            i8m[arg[0]] = (pt, arg[1])
            pt += (arg[1] + 15) // 16 * 16
    tabo = None
    if any(op == J.NOKTA4 for op, arg in code):
        tabo = pt
        pt += 16
    frame = (ab + 15) // 16 * 16''')
rep("a.e(A.mov(28, 0))", '''a.e(A.mov(28, 0))
        if tabo is not None:
            tb = [v & 255 for v in J.TABLO[:16]]
            lo = sum(tb[k] << (8 * k) for k in range(8))
            hi = sum(tb[8 + k] << (8 * k) for k in range(8))
            assert lo < 2 ** 63 and hi < 2 ** 63
            load_imm(a, 10, tabo); a.e(A.add_r(10, 10, 28))
            load_imm(a, 9, lo); a.e(A.str_(9, 10, 0))
            load_imm(a, 9, hi); a.e(A.str_(9, 10, 8))''')
rep("elif op == J.DIM or op == J.PDIM:", "elif op in (J.DIM, J.PDIM, J.I8DIM):")
rep("elif op == J.ALOAD and arg in pks:", '''elif op == J.ALOAD and arg in i8m:
            i = vs.pop()
            off, n = i8m[arg]
            load_imm(a, 12, n)
            a.e(A.cmp_r(i, 12)); a.bcond(2, "oob")
            load_imm(a, 14, off); a.e(A.add_r(14, 14, 28))
            d = tmp(vs)
            a.e(ldrsb_r(d, 14, i))
            vs.append(d)
        elif op == J.ASTORE and arg in i8m:
            v = vs.pop()
            i = vs.pop()
            off, n = i8m[arg]
            load_imm(a, 12, n)
            a.e(A.cmp_r(i, 12)); a.bcond(2, "oob")
            a.e(A.add_i(10, v, 128)); a.e(A.cmp_i(10, 256)); a.bcond(2, "oob")
            load_imm(a, 14, off); a.e(A.add_r(14, 14, 28))
            a.e(strb_r(v, 14, i))
        elif op == J.NOKTA4:
            w, x = arg
            if w not in pks or x not in i8m:
                raise ValueError("nokta4(paket, int8, n) bekleniyordu")
            n = vs.pop()
            offw, nw = pks[w]
            offx, nx = i8m[x]
            a.cbz(n, "oob")
            a.e(and31(12, n)); a.cbnz(12, "oob")
            load_imm(a, 12, min(nw, nx, 65536))
            a.e(A.cmp_r(n, 12)); a.bcond(8, "oob")
            a.e(lsr_i(11, n, 5))
            load_imm(a, 9, offw); a.e(A.add_r(9, 9, 28))
            load_imm(a, 10, offx); a.e(A.add_r(10, 10, 28))
            load_imm(a, 12, tabo); a.e(A.add_r(12, 12, 28)); a.e(ld1_1(17, 12))
            a.e(movi_imm(18, 0x0F)); a.e(eor16(20, 20, 20))
            lb = "nk" + str(len(a.w))
            a.label(lb)
            a.e(ld1_1(0, 9)); a.e(A.add_i(9, 9, 16))
            a.e(and16(1, 0, 18)); a.e(ushr4(2, 0))
            a.e(tbl(1, 17, 1)); a.e(tbl(2, 17, 2))
            a.e(ld1_1(3, 10)); a.e(A.add_i(10, 10, 16))
            a.e(ld1_1(4, 10)); a.e(A.add_i(10, 10, 16))
            a.e(sdot(20, 1, 3)); a.e(sdot(20, 2, 4))
            a.e(subs_i(11, 11, 1)); a.bcond(1, lb)
            a.e(addv_s(20, 20))
            d = tmp(vs)
            a.e(smov_x(d, 20))
            vs.append(d)
        elif op == J.ALOAD and arg in pks:''')
open(p, "w", encoding="utf-8").write(s)
print("yama7 tamam")
