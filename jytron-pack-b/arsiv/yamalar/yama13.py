import sys

def hata(m):
    print("ESLESME YOK:", m)
    sys.exit(1)

def ind(l):
    return l[:len(l) - len(l.lstrip())]

def degis(s, eski, yeni, ad):
    n = s.count(eski)
    if n != 1:
        hata("%s (%d kez bulundu)" % (ad, n))
    return s.replace(eski, yeni)

# ---------- jytron.py ----------
J = open("jytron.py").read()
J = degis(J, "def matvec4(self, a):\n        kk = self.st.pop()",
          "def matvec4(self, a):\n        tt = self.st.pop()\n        kk = self.st.pop()", "VM bas")
J = degis(J, "or rr * kk > nw:",
          "or rr * kk > nw or not isinstance(tt, int) or tt < 1 or tt > 8:", "VM sinir")
L = J.split("\n")
S = [l.strip() for l in L]
ks = [i for i, s in enumerate(S) if s == "self.emit(MATVEC4, tuple(nm))"]
if len(ks) != 1 or S[ks[0] - 1] != 'self.expect(")")':
    hata("ayristirici matvec4 satirlari")
k = ks[0] - 1
t = ind(L[k])
yeni = [t + 'if self.peek() == ("SYM", ","):', t + "    self.next()", t + "    self.cond()",
        t + "else:", t + "    self.emit(PUSH, 1)"]
L = L[:k] + yeni + L[k:]
JT = "\n".join(L)

# ---------- jyc2.py ----------
C = open("jyc2.py").read().split("\n")
CS = [l.strip() for l in C]

def bul(s, ad):
    r = [i for i, x in enumerate(CS) if x == s]
    if len(r) != 1:
        hata("%s (%d kez)" % (ad, len(r)))
    return r[0]

i1 = bul("elif op == J.MATVEC4:", "MATVEC4 dali")
i2 = bul("elif op == J.NOKTA4:", "NOKTA4 dali")
ia = bul("pt += 16", "pt += 16")
ib = bul("tabo = None", "tabo = None")
ic = bul("def compile_code(code):", "compile_code")
if not (ic < ib < ia < i1 < i2):
    hata("siralama")
if CS[ia - 1] != "tabo = pt":
    hata("tabo = pt satiri")
if ind(C[i1]) != " " * 8:
    hata("MATVEC4 girintisi")
if not any('lb + "q"' in l for l in C[i1:i2]):
    hata("yama12 uygulanmamis gorunuyor")

NEW = '''        elif op == J.MATVEC4:
            w, x, sc, y = arg
            if w not in pks or x not in i8m or sc not in arr or y not in arr:
                raise ValueError("matvec4(paket, int8, dizi, dizi, R, K) bekleniyordu")
            tt = vs.pop()
            kk = vs.pop()
            rr = vs.pop()
            if vs:
                raise ValueError("ifade cok karmasik")
            offw, nw = pks[w]
            offx, nx = i8m[x]
            offs, ns = arr[sc]
            offy, ny = arr[y]
            fr = [9, 10, 11, 12, 13, 14, 15] + [q for q in range(8) if q not in (tt, kk, rr)]
            rw, rx, rs, ry, sy, t1, t2, g = fr[:8]
            lb = "mv" + str(len(a.w))
            a.cbz(tt, "oob"); a.e(A.cmp_i(tt, 8)); a.bcond(8, "oob")
            a.cbz(rr, "oob")
            load_imm(a, t1, min(ny, 65536)); a.e(A.cmp_r(rr, t1)); a.bcond(8, "oob")
            a.cbz(kk, "oob")
            a.e(and31(t1, kk)); a.cbnz(t1, "oob")
            load_imm(a, t1, min(nx, 65536, ns * 32)); a.e(A.cmp_r(kk, t1)); a.bcond(8, "oob")
            a.e(mul_x(t1, rr, kk))
            load_imm(a, t2, nw); a.e(A.cmp_r(t1, t2)); a.bcond(8, "oob")
            load_imm(a, rw, offw); a.e(A.add_r(rw, rw, 28))
            load_imm(a, rx, offx); a.e(A.add_r(rx, rx, 28))
            load_imm(a, rs, offs); a.e(A.add_r(rs, rs, 19))
            load_imm(a, ry, offy); a.e(A.add_r(ry, ry, 19))
            load_imm(a, sy, syn); a.e(A.add_r(sy, sy, 28))
            a.e(str_o(rw, sy, 8)); a.e(str_o(rx, sy, 16)); a.e(str_o(rs, sy, 24)); a.e(str_o(ry, sy, 32))
            a.e(str_o(rr, sy, 40)); a.e(str_o(kk, sy, 48)); a.e(str_o(tt, sy, 120)); a.e(str_o(31, sy, 0))
            a.e(A.movz(g, 1)); load_imm(a, t2, 32768)
            a.label(lb + "G")
            a.e(mul_x(t1, g, kk)); a.e(A.cmp_r(t1, t2)); a.bcond(2, lb + "H")
            a.e(mul_x(t1, g, tt)); a.e(lsl_i(t1, t1, 2)); a.e(A.cmp_r(t1, rr)); a.bcond(2, lb + "H")
            a.e(lsl_i(g, g, 1)); a.b(lb + "G")
            a.label(lb + "H")
            a.e(str_o(g, sy, 56))
            load_imm(a, 12, syn); a.e(A.add_r(12, 12, 28))
            a.e(ldr_o(11, 12, 120)); a.e(A.movz(10, 1))
            a.label(lb + "c")
            a.e(A.cmp_r(10, 11)); a.bcond(2, lb + "j")
            a.e(lsl_i(13, 10, 3)); a.e(A.add_r(13, 13, 12)); a.e(A.add_i(13, 13, 56))
            a.e(A.movz(1, 1)); a.e(str_o(1, 13, 0))
            a.e(lsl_i(1, 10, 9)); a.e(A.add_r(1, 1, 12)); a.e(A.add_i(1, 1, 128))
            load_imm(a, 0, 0x250F00)
            a.e(A.movz(2, 0)); a.e(A.movz(3, 0)); a.e(A.mov(4, 13))
            a.e(A.movz(8, 220)); a.e(A.SVC)
            a.cbz(0, lb + "k")
            a.e(A.cmp_i(0, 0)); a.bcond(5, lb + "o")
            a.e(str_o(31, 13, 0))
            a.label(lb + "o")
            a.e(A.add_i(10, 10, 1)); a.b(lb + "c")
            a.label(lb + "j")
            a.bl(lb + "w")
            load_imm(a, 12, syn); a.e(A.add_r(12, 12, 28))
            a.e(ldr_o(11, 12, 120)); a.e(A.movz(10, 1))
            a.label(lb + "u")
            a.e(A.cmp_r(10, 11)); a.bcond(2, lb + "x")
            a.e(lsl_i(13, 10, 3)); a.e(A.add_r(13, 13, 12)); a.e(A.add_i(13, 13, 56))
            a.label(lb + "v")
            a.e(ldr_w(2, 13, 0)); a.cbz(2, lb + "n")
            a.e(A.mov(0, 13)); a.e(A.movz(1, 0)); a.e(A.movz(3, 0)); a.e(A.movz(8, 98)); a.e(A.SVC)
            a.b(lb + "v")
            a.label(lb + "n")
            a.e(A.add_i(10, 10, 1)); a.b(lb + "u")
            a.label(lb + "x")
            a.e(DMB_ISH); a.b(lb + "z")
            a.label(lb + "k")
            a.bl(lb + "w")
            a.e(DMB_ISH); a.e(A.movz(0, 0)); a.e(A.movz(8, 93)); a.e(A.SVC)
            wS, wK, wR, wG, wO, wC, wP, wT1, wT2 = 0, 1, 2, 3, 4, 5, 6, 7, 8
            wW, wX, wB, wD, wN, wQ, wA = 9, 10, 11, 12, 13, 14, 15
            a.label(lb + "w")
            load_imm(a, wS, syn); a.e(A.add_r(wS, wS, 28))
            a.e(ldr_o(wK, wS, 48)); a.e(ldr_o(wR, wS, 40)); a.e(ldr_o(wG, wS, 56))
            a.e(ldr_o(wX, wS, 16)); a.e(ldr_o(wB, wS, 24))
            load_imm(a, wT1, tabo); a.e(A.add_r(wT1, wT1, 28)); a.e(ld1_1(17, wT1))
            a.e(movi_imm(18, 0x0F))
            a.e(lsr_i(wN, wK, 5))
            a.label(lb + "g")
            a.e(ldadd_x(wG, wS, wO))
            a.e(A.cmp_r(wO, wR)); a.bcond(2, lb + "d")
            a.e(A.add_r(wC, wO, wG)); a.e(A.cmp_r(wC, wR)); a.bcond(9, lb + "m")
            a.e(A.mov(wC, wR))
            a.label(lb + "m")
            a.e(A.sub_r(wC, wC, wO))
            a.e(mul_x(wT1, wO, wK)); a.e(lsr_i(wT1, wT1, 1)); a.e(ldr_o(wW, wS, 8)); a.e(A.add_r(wW, wW, wT1))
            a.e(lsl_i(wT1, wO, 3)); a.e(ldr_o(wD, wS, 32)); a.e(A.add_r(wD, wD, wT1))
            a.label(lb + "r")
            a.e(A.add_i(wA, wX, 0)); a.e(A.add_i(wP, wB, 0)); a.e(lsr_i(wQ, wN, 2))
            a.e(lsl_i(wT2, wQ, 2)); a.e(A.sub_r(wT2, wN, wT2))
            for r in (20, 21, 22, 23):
                a.e(eor16(r, r, r))
            a.cbz(wQ, lb + "t")
            a.label(lb + "q")
            a.e(ld1x4(0, wW))
            a.e(ld1x4(24, wA)); a.e(ld1x4(28, wA))
            for k in range(4):
                a.e(and16(4 + k, k, 18)); a.e(ushr4(8 + k, k))
            for k in range(4):
                a.e(tbl(4 + k, 17, 4 + k)); a.e(tbl(8 + k, 17, 8 + k))
            for k in range(4):
                a.e(eor16(12 + k, 12 + k, 12 + k))
            for k in range(4):
                a.e(sdot(12 + k, 4 + k, 24 + 2 * k)); a.e(sdot(12 + k, 8 + k, 25 + 2 * k))
            for k in range(4):
                a.e(ld1r4s(k, wP)); a.e(A.add_i(wP, wP, 8))
            for k in range(4):
                a.e(mla4s(20 + k, 12 + k, k))
            a.e(subs_i(wQ, wQ, 1)); a.bcond(1, lb + "q")
            a.label(lb + "t")
            a.cbz(wT2, lb + "e")
            a.label(lb + "b")
            a.e(ld1_1(0, wW)); a.e(A.add_i(wW, wW, 16))
            a.e(and16(4, 0, 18)); a.e(ushr4(8, 0))
            a.e(tbl(4, 17, 4)); a.e(tbl(8, 17, 8))
            a.e(ld1_1(24, wA)); a.e(A.add_i(wA, wA, 16))
            a.e(ld1_1(25, wA)); a.e(A.add_i(wA, wA, 16))
            a.e(eor16(26, 26, 26))
            a.e(sdot(26, 4, 24)); a.e(sdot(26, 8, 25))
            a.e(ld1r4s(27, wP)); a.e(A.add_i(wP, wP, 8))
            a.e(mla4s(20, 26, 27))
            a.e(subs_i(wT2, wT2, 1)); a.bcond(1, lb + "b")
            a.label(lb + "e")
            a.e(add4s(20, 20, 21)); a.e(add4s(22, 22, 23)); a.e(add4s(20, 20, 22))
            a.e(addv_s(20, 20)); a.e(smov_x(wT1, 20)); a.e(str_post_x(wT1, wD))
            a.e(subs_i(wC, wC, 1)); a.bcond(1, lb + "r")
            a.b(lb + "g")
            a.label(lb + "d")
            a.e(A.RET)
            a.label(lb + "z")'''.split("\n")

HELP = '''def str_o(t, n, o): return 0xF9000000 | ((o // 8) << 10) | (n << 5) | t
def ldr_o(t, n, o): return 0xF9400000 | ((o // 8) << 10) | (n << 5) | t
def ldr_w(t, n, o): return 0xB9400000 | ((o // 4) << 10) | (n << 5) | t
def ldadd_x(s, n, t): return 0xF8200000 | (s << 16) | (n << 5) | t
DMB_ISH = 0xD5033BBF
assert str_o(0, 1, 0) == 0xF9000020 and ldr_o(0, 1, 0) == 0xF9400020 and ldr_o(0, 1, 8) == 0xF9400420
assert ldr_w(0, 1, 0) == 0xB9400020 and ldadd_x(0, 2, 1) == 0xF8200041
'''.split("\n")

t = ind(C[ia])
SYN = [t + "if any(op == J.MATVEC4 for op, arg in code):", t + "    syn = pt", t + "    pt += 4224"]
out = C[:i1] + NEW + C[i2:]
out = out[:ia + 1] + SYN + out[ia + 1:]
out = out[:ib + 1] + [ind(C[ib]) + "syn = None"] + out[ib + 1:]
out = out[:ic] + HELP + out[ic:]
open("jytron.py", "w").write(JT)
open("jyc2.py", "w").write("\n".join(out))
print("yama13 tamam")
