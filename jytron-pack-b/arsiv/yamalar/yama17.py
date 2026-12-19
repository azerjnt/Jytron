import re, sys
s = open("jytron.py").read()
yeni = "TABLO = [-127, -98, -76, -58, -41, -26, -13, 0, 13, 26, 41, 58, 76, 98, 127, 0]"
if yeni in s:
    print("yama17 zaten uygulanmis"); sys.exit(0)
pat = r"^TABLO = \[-127, -90, -62, -42, -27, -15, -6, 0, 6, 15, 27, 42, 62, 90, 127, 0\]\s*$"
if len(re.findall(pat, s, re.M)) != 1:
    print("ESLESME YOK"); sys.exit(1)
s = re.sub(pat, lambda m: yeni, s, count=1, flags=re.M)
compile(s, "jytron.py", "exec")
open("jytron.py", "w").write(s)
print("yama17 tamam")
