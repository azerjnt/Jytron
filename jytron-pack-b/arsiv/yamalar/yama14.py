import re, sys, struct, subprocess, tempfile, os

def tolre(s):
    return r"\s+".join(re.escape(t) for t in s.split()) + r"(?![\w\[])"

def sub1(src, old, new, ad):
    m = list(re.finditer(tolre(old), src))
    if len(m) != 1:
        print("ESLESME YOK:", ad, len(m), "adet"); sys.exit(1)
    return src[:m[0].start()] + new + src[m[0].end():]

def bolge(src, bas, bit, ad):
    i = src.find(bas)
    if i < 0 or src.find(bas, i + 1) >= 0:
        print("ESLESME YOK:", ad, bas); sys.exit(1)
    j = src.find(bit, i)
    if j < 0:
        print("ESLESME YOK:", ad, bit); sys.exit(1)
    return i, j

YARD = '''
def ld1r8h(t, n): return 0x4D40C400 | (n << 5) | t
def fcvtl4s(d, n): return 0x0E217800 | (n << 5) | d
def scvtf4s(d, n): return 0x4E21D800 | (n << 5) | d
def fmul4s(d, n, m): return 0x6E20DC00 | (m << 16) | (n << 5) | d
def fadd4s(d, n, m): return 0x4E20D400 | (m << 16) | (n << 5) | d
def faddp4s(d, n, m): return 0x6E20D400 | (m << 16) | (n << 5) | d
def faddps(d, n): return 0x7E30D800 | (n << 5) | d
def fcvtns_w(d, n): return 0x1E200000 | (n << 5) | d
def sxtw_x(d, n): return 0x93407C00 | (n << 5) | d

def sc_ldf(a, s, d, p):
    a.e(ld1r8h(s, p)); a.e(fcvtl4s(s, s)); a.e(scvtf4s(d, d)); a.e(fmul4s(d, d, s))

def sc_fin(a, rt):
    a.e(faddp4s(20, 20, 20)); a.e(faddps(20, 20)); a.e(fcvtns_w(rt, 20)); a.e(sxtw_x(rt, rt))
'''

MVF = '''    def mvf(self, pw, xs, ss, ys, rr, kk):
        import numpy as np
        f32 = np.float32
        nb = kk // 32
        tab = np.array(TABLO, dtype=np.int64)
        pwa = np.frombuffer(bytes(pw), dtype=np.uint8).astype(np.int64)
        xa = np.array(list(xs[:kk]), dtype=np.int64)
        sa = np.array([int(v) & 0xFFFF for v in ss[:nb]], dtype=np.uint16).view(np.float16).astype(f32)
        qn = nb // 4
        with np.errstate(all="ignore"):
            for r in range(rr):
                j = np.arange(r * kk, (r + 1) * kk)
                c = (pwa[(j >> 5) * 16 + (j & 15)] >> (4 * ((j >> 4) & 1))) & 15
                p = (tab[c] * xa).reshape(nb, 2, 4, 4).sum(axis=(1, 3))
                m = p.astype(f32) * sa[:, None]
                acc = [np.zeros(4, dtype=f32) for _ in range(4)]
                for b in range(nb):
                    k = b % 4 if b < 4 * qn else 0
                    acc[k] = acc[k] + m[b]
                v = (acc[0] + acc[1]) + (acc[2] + acc[3])
                t = (v[0] + v[1]) + (v[2] + v[3])
                if t != t:
                    o = 0
                elif t >= 2147483648.0:
                    o = 2147483647
                elif t <= -2147483648.0:
                    o = -2147483648
                else:
                    o = int(np.rint(t))
                ys[r] = o
'''

def objcheck():
    ns = {}
    exec(YARD, ns)
    bek = [
        (ns["ld1r8h"](3, 5), "ld1r {v3.8h}, [x5]"),
        (ns["fcvtl4s"](3, 5), "fcvtl v3.4s, v5.4h"),
        (ns["scvtf4s"](3, 5), "scvtf v3.4s, v5.4s"),
        (ns["fmul4s"](3, 5, 7), "fmul v3.4s, v5.4s, v7.4s"),
        (ns["fadd4s"](3, 5, 7), "fadd v3.4s, v5.4s, v7.4s"),
        (ns["faddp4s"](3, 5, 7), "faddp v3.4s, v5.4s, v7.4s"),
        (ns["faddps"](3, 5), "faddp s3, v5.2s"),
        (ns["fcvtns_w"](3, 5), "fcvtns w3, s5"),
        (ns["sxtw_x"](3, 5), "sxtw x3, w5"),
    ]
    fd, yol = tempfile.mkstemp(suffix=".bin")
    with os.fdopen(fd, "wb") as f:
        for wd, _ in bek:
            f.write(struct.pack("<I", wd))
    try:
        o = subprocess.run(["objdump", "-D", "-b", "binary", "-m", "aarch64", yol],
                           capture_output=True, text=True).stdout
    except Exception:
        o = ""
    os.remove(yol)
    got = {}
    for l in o.splitlines():
        m = re.match(r"\s*[0-9a-f]+:\s+([0-9a-f]{8})\s+(.*)$", l)
        if m:
            t = m.group(2).split("//")[0].split(";")[0]
            got[int(m.group(1), 16)] = re.sub(r"\s+", " ", t).strip()
    if not got:
        print("UYARI: objdump dogrulamasi yapilamadi, yalniz VM karsilastirmasina guveniliyor")
        return
    for wd, bk in bek:
        if got.get(wd) != bk:
            print("KODLAYICI UYUSMAZLIK: %08x beklenen [%s] objdump [%s]" % (wd, bk, got.get(wd)))
            sys.exit(1)
    print("objdump: 9 kodlayici dogrulandi")

objcheck()

jt = open("jytron.py").read()
jc = open("jyc2.py").read()
if "def mvf(" in jt or "def sc_ldf(" in jc:
    print("yama14 zaten uygulanmis"); sys.exit(0)
if re.search(r"\bflt\b", jt) or re.search(r"\bflt\b", jc):
    print("ESLESME YOK: flt adi zaten kullaniliyor"); sys.exit(1)

# jytron.py: ayristirici
jt = sub1(jt, '''elif (k, v) == ("ID", "matvec4") and nxt == ("SYM", "("):''',
          '''elif k == "ID" and v in ("matvec4", "matvec4f") and nxt == ("SYM", "("):''', "ayristirici dal")
jt = sub1(jt, "self.emit(MATVEC4, tuple(nm))",
          '''self.emit(MATVEC4, tuple(nm) + (("f",) if v == "matvec4f" else ()))''', "emit")

# jytron.py: VM
i, j = bolge(jt, "def matvec4(self, a):", "def pdim(self, a):", "VM matvec4")
vm = jt[i:j]
vm = sub1(vm, "w, x, sc, y = a", "flt = len(a) > 4; w, x, sc, y = a[:4]", "VM acma")
m = re.search(r"^([ \t]*)for r in range\(rr\):", vm, re.M)
if not m or len(re.findall(r"for r in range\(rr\):", vm)) != 1:
    print("ESLESME YOK: VM for r"); sys.exit(1)
ind = m.group(1)
vm = vm[:m.start()] + ind + "if flt:\n" + ind + "    self.mvf(pw, xs, ss, ys, rr, kk)\n" + ind + "    return\n" + vm[m.start():]
jt = jt[:i] + vm + jt[j:]
if len(re.findall(r"^    def pdim\(self, a\):", jt, re.M)) != 1:
    print("ESLESME YOK: def pdim"); sys.exit(1)
jt = re.sub(r"^    def pdim\(self, a\):", lambda _: MVF + "    def pdim(self, a):", jt, count=1, flags=re.M)

# jyc2.py: yardimcilar
if len(re.findall(r"^assert ldr_w\(0, 1, 0\).*$", jc, re.M)) != 1:
    print("ESLESME YOK: assert ldr_w"); sys.exit(1)
jc = re.sub(r"^(assert ldr_w\(0, 1, 0\).*)$", lambda m: m.group(1) + "\n" + YARD, jc, count=1, flags=re.M)

# jyc2.py: matvec4 dali
i, j = bolge(jc, "elif op == J.MATVEC4:", "elif op == J.NOKTA4:", "derleyici matvec4")
mv = jc[i:j]
mv = sub1(mv, "w, x, sc, y = arg", "flt = len(arg) > 4; w, x, sc, y = arg[:4]", "derleyici acma")
mv = sub1(mv, "a.e(ld1r4s(k, wP)); a.e(A.add_i(wP, wP, 8))",
          "sc_ldf(a, k, 12 + k, wP) if flt else a.e(ld1r4s(k, wP)); a.e(A.add_i(wP, wP, 8))", "ld1r k")
mv = sub1(mv, "a.e(mla4s(20 + k, 12 + k, k))",
          "a.e(fadd4s(20 + k, 20 + k, 12 + k) if flt else mla4s(20 + k, 12 + k, k))", "mla k")
mv = sub1(mv, "a.e(ld1r4s(27, wP)); a.e(A.add_i(wP, wP, 8))",
          "sc_ldf(a, 27, 26, wP) if flt else a.e(ld1r4s(27, wP)); a.e(A.add_i(wP, wP, 8))", "ld1r 27")
mv = sub1(mv, "a.e(mla4s(20, 26, 27))",
          "a.e(fadd4s(20, 20, 26) if flt else mla4s(20, 26, 27))", "mla 27")
mv = sub1(mv, "a.e(add4s(20, 20, 21))", "a.e((fadd4s if flt else add4s)(20, 20, 21))", "add4s 1")
mv = sub1(mv, "a.e(add4s(22, 22, 23))", "a.e((fadd4s if flt else add4s)(22, 22, 23))", "add4s 2")
mv = sub1(mv, "a.e(add4s(20, 20, 22))", "a.e((fadd4s if flt else add4s)(20, 20, 22))", "add4s 3")
mv = sub1(mv, "a.e(addv_s(20, 20)); a.e(smov_x(wT1, 20))",
          "sc_fin(a, wT1) if flt else (a.e(addv_s(20, 20)), a.e(smov_x(wT1, 20)))", "addv")
jc = jc[:i] + mv + jc[j:]

compile(jt, "jytron.py", "exec")
compile(jc, "jyc2.py", "exec")
open("jytron.py", "w").write(jt)
open("jyc2.py", "w").write(jc)
print("yama14 tamam")
