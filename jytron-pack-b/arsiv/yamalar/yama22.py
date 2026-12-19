s = open("jytron.py").read()
P = open("p22.txt").read()
V = open("v22.txt").read()
A1 = '        elif k == "ID" and v == "katman4f" and nxt == ("SYM", "("):\n'
A2 = '    def matvec4(self, a):\n'
pairs = [
    ("KATMAN4F, KAT2 = range(29)", "KATMAN4F, KAT2, YUKLE = range(30)"),
    ('"KATMAN4F","KAT2"]', '"KATMAN4F","KAT2","YUKLE"]'),
    ("self.katman4f, self.kat2]", "self.katman4f, self.kat2, self.yukle]"),
    (A1, P + A1),
    (A2, V + A2),
]
for a, b in pairs:
    if s.count(a) != 1:
        print("ESLESME YOK:", a[:50])
        raise SystemExit
for a, b in pairs:
    s = s.replace(a, b)
open("jytron.py", "w").write(s)
print("yama22 tamam")
