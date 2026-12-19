import sys

def hata(m):
    print("ESLESME YOK:", m)
    sys.exit(1)

C = open("jyc2.py").read().split("\n")
S = [l.strip() for l in C]
i1 = [i for i, s in enumerate(S) if s.startswith("a.e(A.add_i(xc, rx, 0))")]
i2 = [i for i, s in enumerate(S) if s == "a.e(addv_s(20, 20)); a.e(smov_x(t1, 20)); a.e(str_post_x(t1, ry))"]
if len(i1) != 1 or len(i2) != 1:
    hata("baslangic/bitis satiri %d %d" % (len(i1), len(i2)))
if i2[0] - i1[0] != 13:
    hata("blok uzunlugu %d (13 bekleniyordu)" % (i2[0] - i1[0]))

NEW = '''            a.e(A.add_i(xc, rx, 0)); a.e(A.add_i(sp, rs, 0)); a.e(lsr_i(bc, nb, 2))
            a.e(lsl_i(t2, bc, 2)); a.e(A.sub_r(t2, nb, t2))
            for r in (20, 21, 22, 23):
                a.e(eor16(r, r, r))
            a.cbz(bc, lb + "t")
            a.label(lb + "q")
            a.e(ld1x4(0, rw))
            a.e(ld1x4(24, xc)); a.e(ld1x4(28, xc))
            for k in range(4):
                a.e(and16(4 + k, k, 18)); a.e(ushr4(8 + k, k))
            for k in range(4):
                a.e(tbl(4 + k, 17, 4 + k)); a.e(tbl(8 + k, 17, 8 + k))
            for k in range(4):
                a.e(eor16(12 + k, 12 + k, 12 + k))
            for k in range(4):
                a.e(sdot(12 + k, 4 + k, 24 + 2 * k)); a.e(sdot(12 + k, 8 + k, 25 + 2 * k))
            for k in range(4):
                a.e(ld1r4s(k, sp)); a.e(A.add_i(sp, sp, 8))
            for k in range(4):
                a.e(mla4s(20 + k, 12 + k, k))
            a.e(subs_i(bc, bc, 1)); a.bcond(1, lb + "q")
            a.label(lb + "t")
            a.cbz(t2, lb + "e")
            a.label(lb + "b")
            a.e(ld1_1(0, rw)); a.e(A.add_i(rw, rw, 16))
            a.e(and16(4, 0, 18)); a.e(ushr4(8, 0))
            a.e(tbl(4, 17, 4)); a.e(tbl(8, 17, 8))
            a.e(ld1_1(24, xc)); a.e(A.add_i(xc, xc, 16))
            a.e(ld1_1(25, xc)); a.e(A.add_i(xc, xc, 16))
            a.e(eor16(26, 26, 26))
            a.e(sdot(26, 4, 24)); a.e(sdot(26, 8, 25))
            a.e(ld1r4s(27, sp)); a.e(A.add_i(sp, sp, 8))
            a.e(mla4s(20, 26, 27))
            a.e(subs_i(t2, t2, 1)); a.bcond(1, lb + "b")
            a.label(lb + "e")
            a.e(add4s(20, 20, 21)); a.e(add4s(22, 22, 23)); a.e(add4s(20, 20, 22))
            a.e(addv_s(20, 20)); a.e(smov_x(t1, 20)); a.e(str_post_x(t1, ry))'''.split("\n")

out = C[:i1[0]] + NEW + C[i2[0] + 1:]
open("jyc2.py", "w").write("\n".join(out))
print("yama12 tamam")
