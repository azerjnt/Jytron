import subprocess, hashlib, struct, random, sys
import jytron as J

def sh(args):
    return subprocess.run(args, capture_output=True, text=True)

def mach(src):
    open("t24.jy", "w").write(src)
    c = sh([sys.executable, "jyrun.py", "t24.jy", "t24.elf"])
    if c.returncode != 0:
        return None, c.stdout + c.stderr
    return sh(["./t24.elf"]), ""

def vm(src):
    open("t24v.jy", "w").write(src)
    return sh([sys.executable, "jytron.py", "t24v.jy"]).stdout

random.seed(5)
codes = [random.randrange(15) for _ in range(32)]
pk = bytes(codes[j] | (codes[j + 16] << 4) for j in range(16))
d = [-5, 70000, -2147483648]
data = pk + b"".join(struct.pack("<i", v) for v in d)
open("t22.bin", "wb").write(data)
open("t22b.bin", "wb").write(data + b"\0")
h = hashlib.sha256(data).hexdigest()
hb = hashlib.sha256(data + b"\0").hexdigest()
bad = h[:-1] + ("0" if h[-1] != "0" else "1")
head = "pack p[32]\narray d[3]\nint8 x[32]\n"
fill = "i = 0\nwhile i < 32\nx[i] = 1\ni = i + 1\nend\n"
ref = sum(J.TABLO[(pk[j & 15] >> (4 * ((j >> 4) & 1))) & 15] for j in range(32))
exp = [str(v) for v in d + [ref]]
prog = head + 'load("t22.bin", "' + h + '", p, d)\n' + fill
prog += "print(d[0])\nprint(d[1])\nprint(d[2])\nprint(nokta4(p, x, 32))\n"
r, e = mach(prog)
ok = r is not None and r.returncode == 0 and r.stdout.split() == exp and vm(prog).split() == exp
print("makine kucuk", "ESIT" if ok else "FARK")
if not ok:
    print(e[-300:], r.returncode if r else "", r.stdout[-200:] if r else "", r.stderr[-200:] if r else "")
cases = [("yanlis hash", 'load("t22.bin", "' + bad + '", p, d)\n', 6),
         ("dosya yok", 'load("yok.bin", "' + h + '", p, d)\n', 4),
         ("boyut", 'load("t22b.bin", "' + hb + '", p, d)\n', 5)]
for ad, kod, rc in cases:
    r, e = mach(head + kod + "print(1)\n")
    print(ad, "ESIT" if r is not None and r.returncode == rc and r.stdout == "" else "FARK")
r, e = mach(head + 'load("t22.bin", "' + h + '", p, x)\n')
print("int8 hedef", "ESIT" if r is None and "paket ya da dizi" in e else "FARK")
dm = open("model.q15", "rb").read()
hm = open("model.sha256").read().split()[0]
def I(o):
    return struct.unpack_from("<i", dm, o)[0]
def R(B, o):
    t = 0
    for i in range(32):
        j = o + i
        t += J.TABLO[(dm[B + (j >> 5) * 16 + (j & 15)] >> (4 * ((j >> 4) & 1))) & 15]
    return t
hd = "pack w1[262144]\narray a1[8192]\npack w2[262144]\narray a2[8192]\n"
hd += "pack w3[131072]\narray a3[4096]\narray c1[512]\narray c2[512]\n"
hd += "array c3[256]\narray em[8192]\nint8 x[32]\n"
pm = hd + 'load("model.q15", "' + hm + '", w1, a1, w2, a2, w3, a3, c1, c2, c3, em)\n' + fill
pm += "print(a1[0])\nprint(a1[8191])\nprint(a3[4095])\nprint(c3[255])\n"
pm += "print(em[0])\nprint(em[8191])\nprint(nokta4(w1, x, 32))\n"
pm += "print(nokta4(w2, x, 32, 262112))\nprint(nokta4(w3, x, 32, 131040))\n"
em_ = [I(131072), I(131072 + 4 * 8191), I(393216 + 4 * 4095), I(413696 + 4 * 255),
       I(414720), I(414720 + 4 * 8191), R(0, 0), R(163840, 262112), R(327680, 131040)]
ex2 = [str(v) for v in em_]
r, e = mach(pm)
ok = r is not None and r.returncode == 0 and r.stdout.split() == ex2
print("makine gercek model", "ESIT" if ok else "FARK")
if not ok:
    print(e[-300:], r.returncode if r else "", r.stdout[-200:] if r else "", r.stderr[-200:] if r else "")
