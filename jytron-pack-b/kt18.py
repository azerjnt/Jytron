import numpy as np, subprocess, sys
f32 = np.float32
def lit(v):
    v = int(v)
    return str(v) if v >= 0 else "0 - %d" % (-v)
def bits(x):
    return int(np.array([x], dtype=f32).view(np.int32)[0])
def ref(y, b, s):
    k = f32(s) / f32(127)
    a = np.maximum(y.astype(f32) * k + b, f32(0))
    so = np.abs(a).max() / f32(127)
    if so == 0:
        so = f32(1)
    q = np.clip(np.rint(a / so), -127, 127).astype(np.int64)
    return [int(v) for v in q] + [bits(so)]
def jy(y, b, s):
    R = len(y)
    L = ["dizi y[%d]" % R, "dizi bi[%d]" % R, "dizi sx[4]", "int8 xo[%d]" % R]
    for i in range(R):
        L.append("y[%d] = %s" % (i, lit(y[i])))
        L.append("bi[%d] = %s" % (i, lit(bits(b[i]))))
    L.append("sx[0] = " + lit(bits(s)))
    L.append("katman4f(y, bi, sx, xo, %d)" % R)
    L += ["i = 0", "tekrar i < %d" % R, "  yaz(xo[i])", "  i = i + 1", "son", "yaz(sx[0])"]
    return "\n".join(L) + "\n"
def kos(y, b, s):
    open("kt.jy", "w").write(jy(y, b, s))
    r = subprocess.run([sys.executable, "jytron.py", "kt.jy"], capture_output=True, text=True)
    return r.stdout + r.stderr
g = np.random.default_rng(5)
C = []
for R in (16, 64, 512):
    C.append(("normal R=%d" % R, g.integers(-3000000, 3000000, R), g.normal(0, 50, R).astype(f32), f32(0.013)))
C.append(("buyuk int32", g.integers(-2**31, 2**31, 64), g.normal(0, 5, 64).astype(f32), f32(1e-7)))
C.append(("hepsi negatif", -np.abs(g.integers(1, 1000, 16)), -np.abs(g.normal(0, 3, 16)).astype(f32) - f32(1), f32(0.5)))
C.append(("hepsi sifir", np.zeros(16, dtype=np.int64), np.zeros(16, dtype=f32), f32(0.25)))
t = np.zeros(16, dtype=np.int64)
t[:9] = [254, 1, 3, 5, 7, 9, 11, 13, 15]
C.append(("yarim yuvarlama", t, np.zeros(16, dtype=f32), f32(127)))
for ad, y, b, s in C:
    got = kos(y, b, s).split()
    exp = [str(v) for v in ref(y, b, s)]
    print(ad, "ESIT" if got == exp else "FARK " + " ".join(got[:6]) + " | " + " ".join(exp[:6]))
o = kos(np.arange(16), np.zeros(16, dtype=f32), f32(np.inf))
print("sonsuz olcek", "ESIT" if "sonlu degil" in o else "FARK " + o[:80])
