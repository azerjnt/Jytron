import sys
p = "jyc2.py"
s = open(p, encoding="utf-8").read()
IMP = "from jybw4 import sdot, and16, ushr4, tbl, ld1_1, movi_imm, eor16, addv_s, subs_i"
A0 = "a.e(movi_imm(18, 0x0F)); a.e(eor16(20, 20, 20))"
A1 = "a.e(smov_x(d, 20))"
for x in (IMP, A0, A1):
    if s.count(x) != 1:
        print("ESLESME YOK:", x); sys.exit(1)
i0 = s.index(A0)
i1 = s.index(A1) + len(A1)
if i1 < i0:
    print("ESLESME YOK: sira"); sys.exit(1)
NEW = '''a.e(movi_imm(18, 0x0F))
            for r in (20, 21, 22, 23):
                a.e(eor16(r, r, r))
            a.e(lsr_i(14, 11, 2)); a.e(lsl_i(13, 14, 2)); a.e(A.sub_r(13, 11, 13))
            lb = "nk" + str(len(a.w))
            a.cbz(14, lb + "t")
            a.label(lb)
            a.e(ld1x4(0, 9))
            a.e(ld1x4(24, 10)); a.e(ld1x4(28, 10))
            for k in range(4):
                a.e(and16(4 + k, k, 18)); a.e(ushr4(8 + k, k))
            for k in range(4):
                a.e(tbl(4 + k, 17, 4 + k)); a.e(tbl(8 + k, 17, 8 + k))
            for k in range(4):
                a.e(sdot(20 + k, 4 + k, 24 + 2 * k)); a.e(sdot(20 + k, 8 + k, 25 + 2 * k))
            a.e(subs_i(14, 14, 1)); a.bcond(1, lb)
            a.label(lb + "t")
            a.cbz(13, lb + "e")
            a.label(lb + "u")
            a.e(ld1_1(0, 9)); a.e(A.add_i(9, 9, 16))
            a.e(and16(4, 0, 18)); a.e(ushr4(8, 0))
            a.e(tbl(4, 17, 4)); a.e(tbl(8, 17, 8))
            a.e(ld1_1(24, 10)); a.e(A.add_i(10, 10, 16))
            a.e(ld1_1(25, 10)); a.e(A.add_i(10, 10, 16))
            a.e(sdot(20, 4, 24)); a.e(sdot(20, 8, 25))
            a.e(subs_i(13, 13, 1)); a.bcond(1, lb + "u")
            a.label(lb + "e")
            a.e(add4s(20, 20, 21)); a.e(add4s(22, 22, 23)); a.e(add4s(20, 20, 22))
            a.e(addv_s(20, 20))
            d = tmp(vs)
            a.e(smov_x(d, 20))'''
s = s[:i0] + NEW + s[i1:]
s = s.replace(IMP, IMP + "\nfrom jybw import add4s, ld1x4")
open(p, "w", encoding="utf-8").write(s)
print("yama9 tamam")
