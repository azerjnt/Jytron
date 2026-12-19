import sys, time, math
import numpy as np
from ortak import *
adim = int(sys.argv[1]) if len(sys.argv) > 1 else 3000
tr, he = veri()
cnt = np.bincount(tr, minlength=256) / len(tr)
print("egitim %d bayt, olcum %d bayt, tek harf taban %.3f bpc" % (len(tr), len(he), -(cnt[cnt > 0] * np.log2(cnt[cnt > 0])).sum()))
rng = np.random.default_rng(1)
f32 = np.float32
def he_(i, o, var):
    return (rng.standard_normal((i, o)) * math.sqrt(var)).astype(f32)
P = {"E": (rng.standard_normal((V, D)) * 0.5).astype(f32),
     "W1": he_(C * D, H, 2.0 / (C * D)), "b1": np.zeros(H, f32),
     "W2": he_(H, H, 2.0 / H), "b2": np.zeros(H, f32),
     "W3": he_(H, V, 1.0 / H), "b3": np.zeros(V, f32)}
m = {k: np.zeros_like(v) for k, v in P.items()}
v2 = {k: np.zeros_like(v) for k, v in P.items()}
ar = np.arange(C); B = 256
t0 = time.time()
for s in range(1, adim + 1):
    st = rng.integers(0, len(tr) - C - 1, B)
    idx = tr[st[:, None] + ar].astype(np.int64); y = tr[st + C].astype(np.int64)
    X, z1, a1, z2, a2, lg = ileri(P, idx)
    L, d = kayip(lg, y)
    d[np.arange(B), y] -= 1; d /= B
    G = {}
    G["W3"] = a2.T @ d; G["b3"] = d.sum(0)
    dz2 = (d @ P["W3"].T) * (z2 > 0)
    G["W2"] = a1.T @ dz2; G["b2"] = dz2.sum(0)
    dz1 = (dz2 @ P["W2"].T) * (z1 > 0)
    G["W1"] = X.T @ dz1; G["b1"] = dz1.sum(0)
    dX = (dz1 @ P["W1"].T).reshape(B * C, D)
    gE = np.zeros_like(P["E"]); np.add.at(gE, idx.reshape(-1), dX); G["E"] = gE
    lr = 2e-3 * (1 - 0.9 * s / adim)
    for k in P:
        m[k] = 0.9 * m[k] + 0.1 * G[k]
        v2[k] = 0.999 * v2[k] + 0.001 * G[k] ** 2
        P[k] -= (lr * (m[k] / (1 - 0.9 ** s)) / (np.sqrt(v2[k] / (1 - 0.999 ** s)) + 1e-8)).astype(f32)
    if s == 20 or s % 100 == 0:
        print("adim %d kayip %.3f bpc, %.0f s" % (s, L / math.log(2), time.time() - t0), flush=True)
    if s % 500 == 0 or s == adim:
        print("  olcum bpc %.4f" % bpc(P, he), flush=True)
        np.savez("model.npz", **P)
print("bitti, model.npz yazildi")
