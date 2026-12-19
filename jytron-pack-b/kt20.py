import numpy as np, subprocess, sys, os
def lit(v):
    v = int(v)
    return str(v) if v >= 0 else "0 - %d" % (-v)
def gen(R, K, T, seed, short=False):
    g = np.random.default_rng(seed)
    nb = K // 32
    W = g.integers(-7, 8, R * K)
    X = g.integers(-127, 128, K)
    S = g.normal(0, 0.05, (R, nb)).astype(np.float16).view(np.uint16).astype(np.int64)
    n2 = R * nb - (1 if short else 0)
    L = ["paket w[%d]" % (R * K), "int8 x[%d]" % K, "dizi sc[%d]" % nb, "dizi sc2[%d]" % n2,
         "dizi y2[%d]" % R, "dizi yt[%d]" % R, "dizi z[%d]" % R]
    L += ["w[%d] = %s" % (i, lit(W[i])) for i in range(R * K)]
    L += ["x[%d] = %s" % (i, lit(X[i])) for i in range(K)]
    flat = S.reshape(-1)
    L += ["sc2[%d] = %d" % (i, flat[i]) for i in range(n2)]
    for r in range(R):
        L += ["sc[%d] = %d" % (b, S[r, b]) for b in range(nb)]
        L.append("matvec4f(w, x, sc, yt, %d, %d, %d)" % (R, K, T))
        L.append("z[%d] = yt[%d]" % (r, r))
    L.append("matvec4s(w, x, sc2, y2, %d, %d, %d)" % (R, K, T))
    for n in ("y2", "z"):
        L += ["i = 0", "tekrar i < %d" % R, "  yaz(%s[i])" % n, "  i = i + 1", "son"]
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
for R, K, T in ((4, 32, 1), (5, 160, 1), (7, 96, 1), (33, 64, 3), (16, 256, 2), (9, 128, 8)):
    src = gen(R, K, T, R * 1000 + K)
    v, _ = vm(src); m, rc = mk(src)
    a = len(v) == 2 * R and v[:R] == v[R:]
    print("R=%d K=%d T=%d  s==satir-satir(VM) %s  s==satir-satir(makine) %s  makine==VM %s  cesitli %s" % (
        R, K, T, "ESIT" if a else "FARK",
        "ESIT" if (len(m) == 2 * R and m[:R] == m[R:]) else "FARK",
        "ESIT" if (m == v and rc == 0) else "FARK rc=%d" % rc,
        "evet" if len(set(v[:R])) > 1 else "HAYIR"))
src = gen(5, 160, 1, 77, short=True)
v, txt = vm(src); m, rc = mk(src)
print("kisa olcek dizisi  VM-hata %s  makine cikis2 %s" % ("ESIT" if "matvec4" in txt and not v else "FARK", "ESIT" if (rc == 2 and not m) else "FARK rc=%d" % rc))
