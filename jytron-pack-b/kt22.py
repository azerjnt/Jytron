import subprocess, hashlib, struct, random, sys
import jytron as J
random.seed(5)
codes = [random.randrange(15) for _ in range(32)]
pk = bytes(codes[j] | (codes[j + 16] << 4) for j in range(16))
d = [-5, 70000, -2147483648]
data = pk + b"".join(struct.pack("<i", v) for v in d)
open("t22.bin", "wb").write(data)
open("t22b.bin", "wb").write(data + b"\0")
h = hashlib.sha256(data).hexdigest()
hb = hashlib.sha256(data + b"\0").hexdigest()
def run(src):
    open("t22.jy", "w").write(src)
    r = subprocess.run([sys.executable, "jytron.py", "t22.jy"], capture_output=True, text=True)
    return r.stdout + r.stderr
head = "pack p[32]\narray d[3]\nint8 x[32]\n"
ref = sum(J.TABLO[(pk[j & 15] >> (4 * ((j >> 4) & 1))) & 15] for j in range(32))
exp = "\n".join(str(v) for v in d + [ref])
prog = head + 'load("t22.bin", "' + h + '", p, d)\n'
prog += "i = 0\nwhile i < 32\nx[i] = 1\ni = i + 1\nend\n"
prog += "print(d[0])\nprint(d[1])\nprint(d[2])\nprint(nokta4(p, x, 32))\n"
print("yukleme", "ESIT" if run(prog).strip() == exp else "FARK")
bad = h[:-1] + ("0" if h[-1] != "0" else "1")
cases = [
    ("yanlis hash", 'load("t22.bin", "' + bad + '", p, d)\n', "hash"),
    ("dosya yok", 'load("yok.bin", "' + h + '", p, d)\n', "acilamadi"),
    ("boyut", 'load("t22b.bin", "' + hb + '", p, d)\n', "boyut"),
    ("int8 hedef", 'load("t22.bin", "' + h + '", p, x)\n', "paket ya da dizi"),
]
for ad, kod, anahtar in cases:
    print(ad, "ESIT" if anahtar in run(head + kod) else "FARK")
