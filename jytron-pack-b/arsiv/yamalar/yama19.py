import sys
sv = open("jytron.py").read()
sc = open("jyc2.py").read()
if "KAT2" in sv or "KAT2" in sc:
    print("yama19 zaten uygulanmis"); sys.exit(0)
V = open("k19v.txt").read()
E = open("k19e.txt").read()
H = open("h19.txt").read()
P = '        elif k == "ID" and v == "katman4f" and nxt == ("SYM", "("):\n'
YENI = '''        elif k == "ID" and v in ("nicemle4f", "cikti4f") and nxt == ("SYM", "("):
            self.next(); self.next()
            nm = []
            for _ in range(3 if v == "nicemle4f" else 4):
                nm.append(self.next()[1])
                self.expect(",")
            self.cond()
            self.expect(")")
            self.emit(KAT2, (("n",) if v == "nicemle4f" else ("c",)) + tuple(nm))
'''
PV = [("MATVEC4, KATMAN4F = range(28)", "MATVEC4, KATMAN4F, KAT2 = range(29)"),
      ('"MATVEC4","KATMAN4F"]', '"MATVEC4","KATMAN4F","KAT2"]'),
      ("self.matvec4, self.katman4f]", "self.matvec4, self.katman4f, self.kat2]"),
      (P, YENI + P),
      ("    def pdim(self, a):", V + "    def pdim(self, a):")]
PC = [("def compile_code(code):\n", E + "def compile_code(code):\n"),
      ("        elif op == J.MATVEC4:\n", H + "        elif op == J.MATVEC4:\n")]
for s, L in ((sv, PV), (sc, PC)):
    for a, b in L:
        if s.count(a) != 1:
            print("ESLESME YOK:", a[:40]); sys.exit(1)
for a, b in PV:
    sv = sv.replace(a, b)
for a, b in PC:
    sc = sc.replace(a, b)
compile(sv, "jytron.py", "exec"); compile(sc, "jyc2.py", "exec")
open("jytron.py", "w").write(sv); open("jyc2.py", "w").write(sc)
print("yama19 tamam")
