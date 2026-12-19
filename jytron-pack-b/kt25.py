import subprocess, sys, time, random
import numpy as np
import jytron as J
f32 = np.float32
d = open("model.q15", "rb").read()
h = open("model.sha256").read().split()[0]
TB = np.array(J.TABLO[:16], dtype=np.int64)
raw = np.frombuffer(d, dtype=np.uint8)

def agirlik(bo, so, R, K):
    i = np.arange(R * K)
    by = raw[bo + (i >> 5) * 16 + (i & 15)]
    q = (by >> (((i >> 4) & 1) * 4).astype(np.uint8)) & 15
    W = TB[q].reshape(R, K).astype(f32)
    u = np.frombuffer(d, "<u4", R * (K // 32), so) & 0xFFFF
    s = u.astype(np.uint16).view(np.float16).astype(f32).reshape(R, K // 32)
    return W, s

W1 = agirlik(0, 131072, 512, 512)
W2 = agirlik(163840, 294912, 512, 512)
W3 = agirlik(327680, 393216, 256, 512)
b1 = np.frombuffer(d, "<f4", 512, 409600)
b2 = np.frombuffer(d, "<f4", 512, 411648)
b3 = np.frombuffer(d, "<f4", 256, 413696)
E = np.frombuffer(d, "<f4", 8192, 414720).reshape(256, 32)
def katman(x, Wp):
    W, s = Wp
    sx = f32(np.abs(x).max()) / f32(127)
    if sx == 0:
        sx = f32(1)
    xq = np.clip(np.rint(x / sx), -127, 127).astype(f32)
    y = np.zeros(W.shape[0], f32)
    for b in range(W.shape[1] // 32):
        y += (W[:, 32 * b:32 * b + 32] @ xq[32 * b:32 * b + 32]) * s[:, b]
    return np.rint(y) * (sx / f32(127))

def ileri(ctx):
    x = E[ctx].reshape(512).astype(f32)
    a1 = np.maximum(katman(x, W1) + b1, 0)
    a2 = np.maximum(katman(a1, W2) + b2, 0)
    return katman(a2, W3) + b3
def program(ctx):
    p = "pack w1[262144]\narray a1[8192]\npack w2[262144]\narray a2[8192]\n"
    p += "pack w3[131072]\narray a3[4096]\narray c1[512]\narray c2[512]\n"
    p += "array c3[256]\narray em[8192]\n"
    p += "array ctx[16]\narray xf[512]\nint8 xo[512]\narray sx[1]\n"
    p += "array y1[512]\narray y2[512]\narray y3[256]\narray lg[256]\n"
    p += 'load("model.q15", "' + h + '", w1, a1, w2, a2, w3, a3, c1, c2, c3, em)\n'
    for i, v in enumerate(ctx):
        p += "ctx[%d] = %d\n" % (i, v)
    p += "i = 0\nwhile i < 16\nt = ctx[i] * 32\nj = 0\nwhile j < 32\n"
    p += "xf[i * 32 + j] = em[t + j]\nj = j + 1\nend\ni = i + 1\nend\n"
    p += "nicemle4f(xf, sx, xo, 512)\n"
    p += "matvec4s(w1, xo, a1, y1, 512, 512)\nkatman4f(y1, c1, sx, xo, 512)\n"
    p += "matvec4s(w2, xo, a2, y2, 512, 512)\nkatman4f(y2, c2, sx, xo, 512)\n"
    p += "matvec4s(w3, xo, a3, y3, 256, 512)\ncikti4f(y3, c3, sx, lg, 256)\n"
    p += "i = 0\nwhile i < 256\nprint(lg[i])\ni = i + 1\nend\n"
    return p

def sonuc(txt):
    v = np.array([int(t) for t in txt.split()], dtype=np.int64) & 0xFFFFFFFF
    return v.astype(np.uint32).view(np.float32)
random.seed(3)
metin = list(open("jytron.py", "rb").read()[2000:2016])
ctxs = [metin] + [[random.randrange(256) for _ in range(16)] for _ in range(2)]
for n, ctx in enumerate(ctxs):
    open("t25.jy", "w").write(program(ctx))
    c = subprocess.run([sys.executable, "jyrun.py", "t25.jy", "t25.elf"], capture_output=True, text=True)
    if c.returncode != 0:
        print("derleme hatasi", (c.stdout + c.stderr)[-400:])
        break
    t0 = time.perf_counter()
    r = subprocess.run(["./t25.elf"], capture_output=True, text=True)
    sn = time.perf_counter() - t0
    if r.returncode != 0 or len(r.stdout.split()) != 256:
        print("makine hatasi kod", r.returncode, r.stdout[-100:], r.stderr[-200:])
        break
    lm = sonuc(r.stdout)
    ref = ileri(np.array(ctx))
    print("ctx", n, "makine sure (yukleme dahil) %.3f sn" % sn)
    print("ctx", n, "argmax", "ESIT" if lm.argmax() == ref.argmax() else "FARK",
          "| en buyuk mutlak fark %.5f" % np.abs(lm - ref).max(),
          "| logit araligi %.2f..%.2f" % (ref.min(), ref.max()))
    if n == 0:
        v = subprocess.run([sys.executable, "jytron.py", "t25.jy"], capture_output=True, text=True)
        print("makine == VM", "ESIT" if v.stdout.split() == r.stdout.split() else "FARK")
