s = open("jytron.py").read()
c = open("jyc2.py").read()
PA = '        elif (k, v) == ("ID", "yaz") and nxt == ("SYM", "("):\n'
PN = r'''        elif (k, v) == ("ID", "yaz") and nxt == ("SYM", "(") and self.i + 2 < len(self.t) and self.t[self.i + 2][0] == "STR":
            self.next(); self.next()
            txt = self.next()[1]
            self.expect(")")
            self.emit(PRINTS, txt + "\n")
'''
MV = "    def matvec4(self, a):\n"
sp = [
    ("KATMAN4F, KAT2, YUKLE = range(30)", "KATMAN4F, KAT2, YUKLE, PRINTS = range(31)"),
    ('"KATMAN4F","KAT2","YUKLE"]', '"KATMAN4F","KAT2","YUKLE","PRINTS"]'),
    ("self.katman4f, self.kat2, self.yukle]", "self.katman4f, self.kat2, self.yukle, self.prints]"),
    (PA, PN + PA),
    (MV, "    def prints(self, a):\n        sys.stdout.write(a)\n" + MV),
]
Y1 = "    ykl, pt = Y.layout(code, arr, pks, pt)\n"
Y2 = "            Y.init(a, ykl)\n"
P = "        elif op == J.PRINT:\n"
SN = r'''    strs = {}
    for op, arg in code:
        if op == J.PRINTS and arg not in strs:
            strs[arg] = pt
            pt += (len(arg.encode()) + 8) // 8 * 8
'''
PH = r'''        elif op == J.PRINTS:
            if vs:
                raise ValueError("print: ifade icinde kullanilamaz")
            bs = arg.encode()
            Y.base(a, 1, strs[arg])
            a.e(A.movz(0, 1)); load_imm(a, 2, len(bs)); a.e(A.movz(8, 64)); a.e(A.SVC)
'''
cp = [
    (Y1, SN + Y1),
    (Y2, Y2 + "        for txt, off in strs.items():\n            Y.put(a, off, txt.encode())\n"),
    (P, PH + P),
]
for src, pairs in ((s, sp), (c, cp)):
    for a, b in pairs:
        if src.count(a) != 1:
            print("ESLESME YOK:", a[:50])
            raise SystemExit
for a, b in sp:
    s = s.replace(a, b)
for a, b in cp:
    c = c.replace(a, b)
open("jytron.py", "w").write(s)
open("jyc2.py", "w").write(c)
print("yama24 tamam")
