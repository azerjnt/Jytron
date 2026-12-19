import sys
s = open("jytron.py").read()
if "KATMAN4F" in s:
    print("yama18 zaten uygulanmis"); sys.exit(0)
A = '        elif k == "ID" and v in ("matvec4", "matvec4f") and nxt == ("SYM", "("):\n'
YENI = '''        elif k == "ID" and v == "katman4f" and nxt == ("SYM", "("):
            self.next(); self.next()
            nm = []
            for _ in range(4):
                nm.append(self.next()[1])
                self.expect(",")
            self.cond()
            self.expect(")")
            self.emit(KATMAN4F, tuple(nm))
'''
M = open("k18.txt").read()
P = [("MATVEC4 = range(27)", "MATVEC4, KATMAN4F = range(28)"),
     ('"NOKTA4","MATVEC4"]', '"NOKTA4","MATVEC4","KATMAN4F"]'),
     ("self.nokta4, self.matvec4]", "self.nokta4, self.matvec4, self.katman4f]"),
     (A, YENI + A),
     ("    def pdim(self, a):", M + "    def pdim(self, a):")]
for a, b in P:
    if s.count(a) != 1:
        print("ESLESME YOK:", a[:40]); sys.exit(1)
    s = s.replace(a, b)
compile(s, "jytron.py", "exec")
open("jytron.py", "w").write(s)
print("yama18 tamam")
