import re, sys
s = open("jytron.py").read()
if "def idiv(" in s:
    print("yama15 zaten uygulanmis"); sys.exit(0)
pat = r"def div\(self, a\):\s*self\.binop\(lambda x, y: x / y\)"
if len(re.findall(pat, s)) != 1 or len(re.findall(r"^def bc\(f, a, b\):", s, re.M)) != 1:
    print("ESLESME YOK"); sys.exit(1)
s = re.sub(pat, lambda m: "def div(self, a): self.binop(idiv)", s, count=1)
F = '''def idiv(x, y):
    if isinstance(x, int) and isinstance(y, int):
        if y == 0:
            raise ValueError("sifira bolme")
        q = abs(x) // abs(y)
        return q if (x < 0) == (y < 0) else -q
    return x / y

'''
s = re.sub(r"^def bc\(f, a, b\):", lambda m: F + "def bc(f, a, b):", s, count=1, flags=re.M)
compile(s, "jytron.py", "exec")
open("jytron.py", "w").write(s)
print("yama15 tamam")
