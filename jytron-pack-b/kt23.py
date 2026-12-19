import subprocess, struct, sys
import jytron as J
d = open("model.q15", "rb").read()
h = open("model.sha256").read().split()[0]
def I(o):
    return struct.unpack_from("<i", d, o)[0]
head = "pack w1[262144]\narray a1[8192]\npack w2[262144]\narray a2[8192]\n"
head += "pack w3[131072]\narray a3[4096]\narray c1[512]\narray c2[512]\n"
head += "array c3[256]\narray em[8192]\nint8 x[32]\n"
prog = head + 'load("model.q15", "' + h + '", w1, a1, w2, a2, w3, a3, c1, c2, c3, em)\n'
prog += "i = 0\nwhile i < 32\nx[i] = 1\ni = i + 1\nend\n"
prog += "print(a1[0])\nprint(a1[8191])\nprint(a3[4095])\nprint(c3[255])\n"
prog += "print(em[0])\nprint(em[8191])\nprint(nokta4(w1, x, 32))\n"
ref = sum(J.TABLO[(d[j & 15] >> (4 * ((j >> 4) & 1))) & 15] for j in range(32))
exp = [I(131072), I(131072 + 4 * 8191), I(393216 + 4 * 4095), I(413696 + 4 * 255), I(414720), I(414720 + 4 * 8191), ref]
open("t23.jy", "w").write(prog)
r = subprocess.run([sys.executable, "jytron.py", "t23.jy"], capture_output=True, text=True)
ok = r.stdout.split() == [str(v) for v in exp]
print("gercek model", "ESIT" if ok else "FARK")
if not ok:
    print(r.stdout[-300:], r.stderr[-300:])
