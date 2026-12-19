import sys

def hata(m):
    print("ESLESME YOK:", m)
    sys.exit(1)

def ind(l):
    return l[:len(l) - len(l.lstrip())]

# ---------- jytron.py ----------
L = open("jytron.py").read().split("\n")
S = [l.strip() for l in L]

ks = [i for i, s in enumerate(S) if s == "self.emit(NOKTA4, (w, x))"]
if len(ks) != 1:
    hata("ayristirici emit satiri")
k = ks[0]
beklenen = ['if self.peek() == ("SYM", ","):', "self.next()", "self.cond()",
            "else:", "self.emit(PUSH, 0)", 'self.expect(")")']
if S[k - 6:k] != beklenen:
    hata("ayristirici 4. arguman blogu")
t = ind(L[k - 6])
yeni = [
    t + 'if self.peek() == ("SYM", ","):',
    t + "    self.next()",
    t + "    self.cond()",
    t + '    if self.peek() == ("SYM", ","):',
    t + "        self.next()",
    t + "        self.cond()",
    t + "    else:",
    t + "        self.emit(PUSH, 0)",
    t + "else:",
    t + "    self.emit(PUSH, 0)",
    t + "    self.emit(PUSH, 0)",
]
L = L[:k - 6] + yeni + L[k - 1:]

ms = [i for i, s in enumerate(S) if s.startswith("def nokta4(self, a):")]
if len(ms) != 1:
    hata("VM nokta4 metodu")
m = ms[0]
# metodun sonu: ayni girintide sonraki def
S2 = [l.strip() for l in L]
m = [i for i, s in enumerate(S2) if s.startswith("def nokta4(self, a):")][0]
e = m + 1
while e < len(L) and not S2[e].startswith("def "):
    e += 1
out = []
f1 = f2 = f3 = False
for i, l in enumerate(L):
    s = l.strip()
    if m < i < e:
        if s.startswith("o = self.st.pop()") and not f1:
            out.append(ind(l) + "xo = self.st.pop()")
            f1 = True
        if "or o + n > nw:" in l and not f2:
            l = l.replace("or o + n > nw:", "or o + n > nw or not isinstance(xo, int) or xo < 0 or xo + n > len(xs):")
            f2 = True
        if "TABLO[q] * xs[i]" in l and not f3:
            l = l.replace("TABLO[q] * xs[i]", "TABLO[q] * xs[xo + i]")
            f3 = True
    out.append(l)
if not (f1 and f2 and f3):
    hata("VM nokta4 satirlari %s %s %s" % (f1, f2, f3))
JT = "\n".join(out)

# ---------- jyc2.py ----------
C = open("jyc2.py").read().split("\n")
CS = [l.strip() for l in C]
js = [i for i, s in enumerate(CS) if s == "elif op == J.NOKTA4:"]
if len(js) != 1:
    hata("jyc2 NOKTA4 dali")
a0 = js[0]
b0 = a0 + 1
while b0 < len(C) and not (CS[b0].startswith("elif op ==") or CS[b0].startswith("else:")):
    b0 += 1
if sum(l.count("offx") for l in C[a0:b0]) != 2:
    hata("offx sayisi beklenenden farkli (cekirdegin devamini gormem lazim)")
out = []
g1 = g2 = g3 = False
for i, l in enumerate(C):
    s = l.strip()
    t = ind(l)
    if a0 < i < b0:
        if s.startswith("o = vs.pop()") and not g1:
            out.append(t + "xo = vs.pop()")
            g1 = True
        out.append(l)
        if s.startswith('a.e(A.add_r(12, o, n)); a.e(A.cmp_r(12, 13)); a.bcond(8, "oob")') and not g2:
            out.append(t + 'load_imm(a, 13, nx); a.e(A.cmp_r(xo, 13)); a.bcond(2, "oob")')
            out.append(t + 'a.e(A.add_r(12, xo, n)); a.e(A.cmp_r(12, 13)); a.bcond(8, "oob")')
            g2 = True
        if s.startswith("load_imm(a, 10, offx); a.e(A.add_r(10, 10, 28))") and not g3:
            out.append(t + "a.e(A.add_r(10, 10, xo))")
            g3 = True
    else:
        out.append(l)
if not (g1 and g2 and g3):
    hata("jyc2 satirlari %s %s %s" % (g1, g2, g3))

open("jytron.py", "w").write(JT)
open("jyc2.py", "w").write("\n".join(out))
print("yama10 tamam")
