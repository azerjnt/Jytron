import numpy as np, subprocess, sys, os
np.seterr(all="ignore")
f32 = np.float32
def lit(v):
    v = int(v)
    return str(v) if v >= 0 else "0 - %d" % (-v)
def bits(x):
    return int(np.array([x], dtype=f32).view(np.int32)[0])
def fb(n):
    return np.array([n], dtype=np.int32).view(f32)[0]
def refn(x):
    so = np.abs(x).max() / f32(127)
    if so == 0:
        so = f32(1)
    q = np.clip(np.rint(x / so), -127, 127).astype(np.int64)
    return [str(int(v)) for v in q] + [str(bits(so))]
def refc(y, b, s):
    v = (y.astype(f32) * (f32(s) / f32(127)) + b).astype(f32)
    return [str(int(t)) for t in v.view(np.int32)]
def jn(x, R):
    n = len(x)
    L = ["dizi xf[%d]" % n, "dizi sx[4]", "int8 xo[%d]" % n]
    L += ["xf[%d] = %s" % (i, lit(bits(x[i]))) for i in range(n)]
    L += ["nicemle4f(xf, sx, xo, %d)" % R, "i = 0", "tekrar i < %d" % n, "  yaz(xo[i])", "  i = i + 1", "son", "yaz(sx[0])"]
    return "\n".join(L) + "\n"
def jc(y, b, s, R):
    n = len(y)
    L = ["dizi y[%d]" % n, "dizi bi[%d]" % n, "dizi sx[4]", "dizi lg[%d]" % n]
    for i in range(n):
        L.append("y[%d] = %s" % (i, lit(y[i])))
        L.append("bi[%d] = %s" % (i, lit(bits(b[i]))))
    L.append("sx[0] = " + lit(bits(s)))
    L += ["cikti4f(y, bi, sx, lg, %d)" % R, "i = 0", "tekrar i < %d" % n, "  yaz(lg[i])", "  i = i + 1", "son"]
    return "\n".join(L) + "\n"
def vm(src):
    open("kt.jy", "w").write(src)
    r = subprocess.run([sys.executable, "jytron.py", "kt.jy"], capture_output=True, text=True)
    return r.stdout.split(), r.stdout + r.stderr
def mk(src):
    open("kt.jy", "w").write(src)
    if os.path.exists("kt_m"):
        os.remove("kt_m")
    subprocess.run([sys.executable, "jyrun.py", "kt.jy", "kt_m"], capture_output=True, text=True)
    if not os.path.exists("kt_m"):
        return [], -1
    r = subprocess.run(["./kt_m"], capture_output=True, text=True)
    return r.stdout.split(), r.returncode
g = np.random.default_rng(7)
N = []
for R in (16, 64, 512):
    N.append(("n normal %d" % R, g.normal(0, 2, R).astype(f32)))
t = np.zeros(16, dtype=f32); t[:8] = [127, .5, 1.5, 2.5, -.5, -1.5, -2.5, 3.5]
N.append(("n yarim yuvarlama", t))
N.append(("n hepsi sifir", np.zeros(16, dtype=f32)))
N.append(("n denormal", np.array([fb(1 + i) for i in range(16)], dtype=f32)))
N.append(("n hepsi negatif", -np.abs(g.normal(0, 3, 16)).astype(f32) - f32(1)))
t = g.normal(0, 1, 32).astype(f32); t[5] = f32(-1e6)
N.append(("n tek buyuk negatif", t))
C = []
for R in (16, 64, 256):
    C.append(("c normal %d" % R, g.integers(-3000000, 3000000, R), g.normal(0, 50, R).astype(f32), f32(0.013)))
C.append(("c buyuk int32", g.integers(-2**31, 2**31, 64), g.normal(0, 5, 64).astype(f32), f32(1e-7)))
C.append(("c hepsi sifir", np.zeros(16, dtype=np.int64), np.zeros(16, dtype=f32), f32(0.25)))
for ad, x in N:
    src = jn(x, len(x)); v, _ = vm(src); m, rc = mk(src)
    print("%-20s VM-ref %s  makine-VM %s" % (ad, "ESIT" if v == refn(x) else "FARK", "ESIT" if (m == v and rc == 0) else "FARK rc=%d" % rc))
for ad, y, b, s in C:
    src = jc(y, b, s, len(y)); v, _ = vm(src); m, rc = mk(src)
    print("%-20s VM-ref %s  makine-VM %s" % (ad, "ESIT" if v == refc(y, b, s) else "FARK", "ESIT" if (m == v and rc == 0) else "FARK rc=%d" % rc))
E = []
x = np.ones(16, dtype=f32)
E.append(("n NaN", jn(np.array([fb(0x7FC00000)] + [f32(1)] * 15, dtype=f32), 16)))
E.append(("n sonsuz", jn(np.array([f32(np.inf)] + [f32(1)] * 15, dtype=f32), 16)))
E.append(("n R=8", jn(x, 8)))
E.append(("n R=32", jn(x, 32)))
z = np.zeros(16, dtype=f32); a16 = np.arange(16)
E.append(("c sonsuz olcek", jc(a16, z, f32(np.inf), 16)))
E.append(("c NaN bias", jc(a16, np.array([fb(0x7FC00000)] * 16, dtype=f32), f32(1), 16)))
E.append(("c tasma", jc(np.full(16, 2**31 - 1), z, f32(3e38), 16)))
E.append(("c R=8", jc(a16, z, f32(1), 8)))
for ad, src in E:
    v, txt = vm(src); m, rc = mk(src)
    print("%-20s VM-hata %s  makine cikis2 %s" % (ad, "ESIT" if "4f" in txt else "FARK", "ESIT" if (rc == 2 and not m) else "FARK rc=%d" % rc))
