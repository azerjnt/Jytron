s = open("jytron.py").read()
c = open("jyc2.py").read()
PA = '        elif (k, v) == ("ID", "yaz") and nxt == ("SYM", "("):\n'
PN = r'''        elif (k, v) == ("ID", "putb") and nxt == ("SYM", "("):
            self.next(); self.next()
            self.cond()
            self.expect(")")
            self.emit(PUTB)
'''
VP = "    def prints(self, a):\n"
VN = r'''    def putb(self, a):
        v = self.st.pop()
        if not isinstance(v, int) or v < 0 or v > 255:
            raise ValueError("putb: 0..255 olmali")
        sys.stdout.flush()
        sys.stdout.buffer.write(bytes([v]))
        sys.stdout.buffer.flush()
'''
sp = [
    ("YUKLE, PRINTS = range(31)", "YUKLE, PRINTS, PUTB = range(32)"),
    ('"YUKLE","PRINTS"]', '"YUKLE","PRINTS","PUTB"]'),
    ("self.yukle, self.prints]", "self.yukle, self.prints, self.putb]"),
    (PA, PN + PA),
    (VP, VN + VP),
]
P = "        elif op == J.PRINTS:\n"
PH = r'''        elif op == J.PUTB:
            r = vs.pop()
            if vs:
                raise ValueError("putb: ifade icinde kullanilamaz")
            a.e(A.cmp_i(r, 256)); a.bcond(2, "oob")
            a.e(A.sub_i(31, 31, 16)); a.e(A.strb(r, 31))
            a.e(A.movz(0, 1)); a.e(A.add_i(1, 31, 0)); a.e(A.movz(2, 1)); a.e(A.movz(8, 64)); a.e(A.SVC)
            a.e(A.add_i(31, 31, 16))
'''
cp = [(P, PH + P)]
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
print("yama25 tamam")
