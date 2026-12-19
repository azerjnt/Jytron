import numpy as np, subprocess, sys
f32 = np.float32
def lit(v):
    v = int(v)
    return str(v) if v >= 0 else "0 - %d" % (-v)
def bits(x):
    return int(np.array([x], dtype=f32).view(np.int32)[0])
def fb(n):
    return np.array([n], dtype=np.int32).view(f32)[0]
def ref(y, b, s):
    k = f32(s) / f32(127)
    a = np.maximum(y.astype(f32) * k + b, f32(0))
    so = np.abs(a).max() / f32(127)
    if so == 0:
        so = f32(1)
    q = np.clip(np.rint(a / so), -127, 127).astype(np.int64)
    return [str(int(v)) for v in q] + [str(bits(so))]
def jy(y, b, s, R):
    n = len(y)
    L = ["dizi y[%d]" % n, "dizi bi[%d]" % n, "dizi sx[4]", "int8 xo[%d]" % n]
    for i in range(n):
        L.append("y[%d] = %s" % (i, lit(y[i])))
        L.append("bi[%d] = %s" % (i, lit(bits(b[i]))))
    L.append("sx[0] = " + lit(bits(s)))
    L.append("katman4f(y, bi, sx, xo, %d)" % R)
    L += ["i = 0", "tekrar i < %d" % n, "  yaz(xo[i])", "  i = i + 1", "son", "yaz(sx[0])"]
    return "\n".join(L) + "\n"
def vm(src):
    open("kt.jy", "w").write(src)
    r = subprocess.run([sys.executable, "jytron.py", "kt.jy"], capture_output=True, text=True)
    return r.stdout.split(), r.stdout + r.stderr
def mk(src):
    open("kt.jy", "w").write(src)
    subprocess.run([sys.executable, "jyrun.py", "kt.jy", "kt_m"], capture_output=True, text=True)
    r = subprocess.run(["./kt_m"], capture_output=True, text=True)
    return r.stdout.split(), r.returncode
g = np.random.default_rng(5)
Z = lambda n: np.zeros(n, dtype=np.int64)
C = []
for R in (16, 64, 512):
    C.append(("normal %d" % R, g.integers(-3000000, 3000000, R), g.normal(0, 50, R).astype(f32), f32(0.013), None))
C.append(("buyuk int32", g.integers(-2**31, 2**31, 64), g.normal(0, 5, 64).astype(f32), f32(1e-7), None))
C.append(("hepsi negatif", -np.abs(g.integers(1, 1000, 16)), -np.abs(g.normal(0, 3, 16)).astype(f32) - f32(1), f32(0.5), None))
C.append(("hepsi sifir", Z(16), np.zeros(16, dtype=f32), f32(0.25), None))
t = Z(16); t[:9] = [254, 1, 3, 5, 7, 9, 11, 13, 15]
C.append(("yarim yuvarlama", t, np.zeros(16, dtype=f32), f32(127), None))
C.append(("denormal", Z(16), np.array([fb(1000 + i) for i in range(16)], dtype=f32), f32(1), None))
C.append(("olcek 0'a duser", Z(16), np.array([fb(1)] * 16, dtype=f32), f32(1), None))
H = []
H.append(("sonsuz olcek", np.arange(16), np.zeros(16, dtype=f32), f32(np.inf), None))
H.append(("NaN bias", np.arange(16), np.array([fb(0x7FC00000)] * 16, dtype=f32), f32(1), None))
H.append(("tasma", np.full(16, 2**31 - 1), np.zeros(16, dtype=f32), f32(3e38), None))
H.append(("R=8", np.arange(16), np.zeros(16, dtype=f32), f32(1), 8))
H.append(("R=32", np.arange(16), np.zeros(16, dtype=f32), f32(1), 32))
for ad, y, b, s, R in C:
    src = jy(y, b, s, R or len(y))
    v, _ = vm(src); m, rc = mk(src)
    print("%-18s VM-ref %s  makine-VM %s" % (ad, "ESIT" if v == ref(y, b, s) else "FARK", "ESIT" if (m == v and rc == 0) else "FARK rc=%d" % rc))
for ad, y, b, s, R in H:
    src = jy(y, b, s, R or len(y))
    v, txt = vm(src); m, rc = mk(src)
    print("%-18s VM-hata %s  makine cikis2 %s" % (ad, "ESIT" if "katman4f" in txt else "FARK", "ESIT" if (rc == 2 and not m) else "FARK rc=%d" % rc))
