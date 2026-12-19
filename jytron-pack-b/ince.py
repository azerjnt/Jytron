import sys, time, math
import numpy as np
from ortak import *
from nicem import *
mod = sys.argv[1]
adim = int(sys.argv[2])
AD = ["W1", "W2", "W3"]
tr, he = veri()
Z = np.load("model.npz")
P0 = {k: Z[k].astype(f32) for k in Z.files}
L = tablo_bul([P0[k] for k in AD])
taban = ornek_kayip(P0, he)
print("mod %s, %d adim, taban fp32 bpc %.4f" % (mod, adim, taban.mean() / math.log(2)), flush=True)

P = {k: v.copy() for k, v in P0.items()}
m = {k: np.zeros_like(v) for k, v in P.items()}
v2 = {k: np.zeros_like(v) for k, v in P.items()}
rng = np.random.default_rng(2)
ar = np.arange(C); B = 256
t0 = time.time()
for s in range(1, adim + 1):
    Q = dict(P)
    if mod == "q":
        for k in AD:
            Q[k] = q_t15(P[k], L)
    st = rng.integers(0, len(tr) - C - 1, B)
    idx = tr[st[:, None] + ar].astype(np.int64); y = tr[st + C].astype(np.int64)
    X, z1, a1, z2, a2, lg = ileri(Q, idx)
    Ls, d = kayip(lg, y)
    d[np.arange(B), y] -= 1; d /= B
    G = {}
    G["W3"] = a2.T @ d; G["b3"] = d.sum(0)
    dz2 = (d @ Q["W3"].T) * (z2 > 0)
    G["W2"] = a1.T @ dz2; G["b2"] = dz2.sum(0)
    dz1 = (dz2 @ Q["W2"].T) * (z1 > 0)
    G["W1"] = X.T @ dz1; G["b1"] = dz1.sum(0)
    dX = (dz1 @ Q["W1"].T).reshape(B * C, D)
    gE = np.zeros_like(P["E"]); np.add.at(gE, idx.reshape(-1), dX); G["E"] = gE
    lr = 5e-4 * (1 - 0.9 * s / adim)
    for k in P:
        m[k] = 0.9 * m[k] + 0.1 * G[k]
        v2[k] = 0.999 * v2[k] + 0.001 * G[k] ** 2
        P[k] -= (lr * (m[k] / (1 - 0.9 ** s)) / (np.sqrt(v2[k] / (1 - 0.999 ** s)) + 1e-8)).astype(f32)
    if s == 20 or s % 250 == 0:
        print("adim %d kayip %.3f bpc, %.0f s" % (s, Ls / math.log(2), time.time() - t0), flush=True)

def rap(ad, Pn):
    l = ornek_kayip(Pn, he)
    dd = (l - taban) / math.log(2)
    print("%-26s bpc %.4f  fark(orijinal fp32'ye) %+.4f +- %.4f" % (
        ad, l.mean() / math.log(2), dd.mean(), dd.std() / math.sqrt(len(dd))), flush=True)

def nic(Lx):
    R = dict(P)
    for k in AD:
        R[k] = q_t15(P[k], Lx)
    return R

print("--- sonuc, mod %s ---" % mod)
rap("gizli fp32", P)
rap("nicemli (ilk tablo)", nic(L))
L2 = tablo_bul([P[k] for k in AD])
rap("nicemli (yeni tablo)", nic(L2))
print("ilk tablo  (x127):", np.rint(L[7:] * 127).astype(int).tolist())
print("yeni tablo (x127):", np.rint(L2[7:] * 127).astype(int).tolist())
np.savez("model_%s.npz" % mod, **P)
np.save("tablo_%s.npy" % mod, L)
np.save("tablo2_%s.npy" % mod, L2)
print("bitti")
