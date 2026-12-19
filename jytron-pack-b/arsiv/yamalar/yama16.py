import re, sys
s = open("jyc2.py").read()
if 'if op == J.DIV: a.cbz(y, "oob")' in s:
    print("yama16 zaten uygulanmis"); sys.exit(0)
pat = r"^([ \t]*)a\.e\(BIN\[op\]\(d, x, y\)\)[ \t]*$"
m = list(re.finditer(pat, s, re.M))
if len(m) != 1:
    print("ESLESME YOK:", len(m), "adet"); sys.exit(1)
ind = m[0].group(1)
yeni = ind + 'if op == J.DIV: a.cbz(y, "oob")\n' + ind + 'a.e(BIN[op](d, x, y))'
s = s[:m[0].start()] + yeni + s[m[0].end():]
compile(s, "jyc2.py", "exec")
open("jyc2.py", "w").write(s)
print("yama16 tamam")
