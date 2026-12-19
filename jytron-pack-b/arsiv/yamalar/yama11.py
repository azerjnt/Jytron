import sys

def hata(m):
    print("ESLESME YOK:", m)
    sys.exit(1)

def degis(s, eski, yeni, ad):
    n = s.count(eski)
    if n != 1:
        hata("%s (%d kez bulundu)" % (ad, n))
    return s.replace(eski, yeni)

# ---------- jytron.py ----------
J = open("jytron.py").read()
J = degis(J, "NOKTA4 = range(26)", "NOKTA4, MATVEC4 = range(27)", "opcode listesi")
J = degis(J, '"I8DIM","NOKTA4"]', '"I8DIM","NOKTA4","MATVEC4"]', "NAMES")
J = degis(J, "self.i8dim, self.nokta4]", "self.i8dim, self.nokta4, self.matvec4]", "atlama tablosu")

PARSE = '''elif (k, v) == ("ID", "matvec4") and nxt == ("SYM", "("):
            self.next(); self.next()
            nm = []
            for _ in range(4):
                nm.append(self.next()[1])
                self.expect(",")
            self.cond()
            self.expect(",")
            self.cond()
            self.expect(")")
            self.emit(MATVEC4, tuple(nm))
        '''
J = degis(J, 'elif (k, v) == ("ID", "paket"):', PARSE + 'elif (k, v) == ("ID", "paket"):', "paket deyimi")

VM = '''def matvec4(self, a):
        kk = self.st.pop()
        rr = self.st.pop()
        w, x, sc, y = a
        if w not in self.paks or x not in self.i8s or sc not in self.arrs or y not in self.arrs or sc in self.i8s or y in self.i8s:
            raise NameError("matvec4(paket, int8, dizi, dizi, R, K) bekleniyordu")
        pw, nw = self.paks[w]
        xs = self.arrs[x]
        ss = self.arrs[sc]
        ys = self.arrs[y]
        if not isinstance(rr, int) or not isinstance(kk, int) or rr <= 0 or kk <= 0 or kk % 32 or kk > 65536 or kk > len(xs) or kk > 32 * len(ss) or rr > len(ys) or rr * kk > nw:
            raise ValueError("matvec4: sinir disi")
        for r in range(rr):
            acc = 0
            for b in range(kk // 32):
                q = 0
                for i in range(32):
                    j = r * kk + b * 32 + i
                    c = (pw[(j >> 5) * 16 + (j & 15)] >> (4 * ((j >> 4) & 1))) & 15
                    q += TABLO[c] * xs[b * 32 + i]
                acc += ss[b] * q
            acc &= 0xFFFFFFFF
            if acc >= 0x80000000:
                acc -= 0x100000000
            ys[r] = acc
    '''
J = degis(J, "def pdim(self, a):", VM + "def pdim(self, a):", "VM pdim")

# ---------- jyc2.py ----------
C = open("jyc2.py").read()
C = degis(C, "any(op == J.NOKTA4 for op, arg in code)",
          "any(op in (J.NOKTA4, J.MATVEC4) for op, arg in code)", "tabo kosulu")

HELP = '''def ld1r4s(t, n): return 0x4D40C800 | (n << 5) | t
def mla4s(d, n, m): return 0x4EA09400 | (m << 16) | (n << 5) | d
def mul_x(d, n, m): return 0x9B007C00 | (m << 16) | (n << 5) | d
def str_post_x(t, n): return 0xF8008400 | (n << 5) | t
assert ld1r4s(0, 1) == 0x4D40C820 and mla4s(0, 1, 2) == 0x4EA29420
assert mul_x(0, 1, 2) == 0x9B027C20 and str_post_x(0, 1) == 0xF8008420

'''
C = degis(C, "def compile_code(code):", HELP + "def compile_code(code):", "compile_code")

MV = '''elif op == J.MATVEC4:
            w, x, sc, y = arg
            if w not in pks or x not in i8m or sc not in arr or y not in arr:
                raise ValueError("matvec4(paket, int8, dizi, dizi, R, K) bekleniyordu")
            kk = vs.pop()
            rr = vs.pop()
            offw, nw = pks[w]
            offx, nx = i8m[x]
            offs, ns = arr[sc]
            offy, ny = arr[y]
            fr = [9, 10, 11, 12, 13, 14, 15] + [q for q in range(8) if q not in vs and q != kk and q != rr]
            if len(fr) < 11:
                raise ValueError("ifade cok karmasik")
            rw, rx, rs, ry, rc, nb, bc, xc, sp, t1, t2 = fr[:11]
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
            load_imm(a, t1, tabo); a.e(A.add_r(t1, t1, 28)); a.e(ld1_1(17, t1))
            a.e(movi_imm(18, 0x0F))
            a.e(lsr_i(nb, kk, 5))
            a.e(A.add_i(rc, rr, 0))
            lb = "mv" + str(len(a.w))
            a.label(lb)
            a.e(A.add_i(xc, rx, 0)); a.e(A.add_i(sp, rs, 0)); a.e(A.add_i(bc, nb, 0))
            a.e(eor16(20, 20, 20))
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
            a.e(subs_i(bc, bc, 1)); a.bcond(1, lb + "b")
            a.e(addv_s(20, 20)); a.e(smov_x(t1, 20)); a.e(str_post_x(t1, ry))
            a.e(subs_i(rc, rc, 1)); a.bcond(1, lb)
        '''
C = degis(C, "elif op == J.NOKTA4:", MV + "elif op == J.NOKTA4:", "NOKTA4 dali")

open("jytron.py", "w").write(J)
open("jyc2.py", "w").write(C)
print("yama11 tamam")
