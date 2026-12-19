import os, math, sysconfig
import numpy as np
C = 16; D = 32; H = 512; V = 256
def veri(cap=8000000):
    kok = sysconfig.get_paths()["stdlib"]
    dos = []
    for d, ds, fs in os.walk(kok):
        ds[:] = sorted(x for x in ds if x not in ("site-packages", "test", "tests", "__pycache__", "idlelib"))
        for f in sorted(fs):
            if f.endswith(".py"):
                dos.append(os.path.join(d, f))
    tr, he, top = [], [], 0
    for i, p in enumerate(dos):
        try:
            b = open(p, "rb").read()
        except OSError:
            continue
        (he if i % 10 == 0 else tr).append(b)
        top += len(b)
        if top >= cap:
            break
    return np.frombuffer(b"\n".join(tr), dtype=np.uint8), np.frombuffer(b"\n".join(he), dtype=np.uint8)
def ileri(P, idx):
    X = P["E"][idx].reshape(len(idx), C * D)
    z1 = X @ P["W1"] + P["b1"]; a1 = np.maximum(z1, 0)
    z2 = a1 @ P["W2"] + P["b2"]; a2 = np.maximum(z2, 0)
    lg = a2 @ P["W3"] + P["b3"]
    return X, z1, a1, z2, a2, lg
def kayip(lg, y):
    m = lg.max(1, keepdims=True)
    e = np.exp(lg - m); s = e.sum(1, keepdims=True)
    lp = (lg - m) - np.log(s)
    return -lp[np.arange(len(y)), y].mean(), e / s
def bpc(P, he, n=30000):
    ar = np.arange(C)
    pos = np.arange(0, len(he) - C - 1, max(1, (len(he) - C - 1) // n))[:n]
    top = 0.0
    for i in range(0, len(pos), 4096):
        p = pos[i:i + 4096]
        idx = he[p[:, None] + ar].astype(np.int64)
        y = he[p + C].astype(np.int64)
        l, _ = kayip(ileri(P, idx)[-1], y)
        top += float(l) * len(p)
    return top / len(pos) / math.log(2)
