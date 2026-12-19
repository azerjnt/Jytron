import sys
s = open("jyc2.py").read()
if "KATMAN4F" in s:
    print("yama18b zaten uygulanmis"); sys.exit(0)
K = open("k18b.txt").read()
H = open("h18.txt").read()
D = "def compile_code(code):\n"
E = "        elif op == J.MATVEC4:\n"
for a in (D, E):
    if s.count(a) != 1:
        print("ESLESME YOK:", a[:40]); sys.exit(1)
s = s.replace(D, K + D).replace(E, H + E)
compile(s, "jyc2.py", "exec")
open("jyc2.py", "w").write(s)
print("yama18b tamam")
