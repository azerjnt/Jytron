import math
import numpy as np
from ortak import *
from nicem import *
AD = ["W1", "W2", "W3"]
tr, he = veri()
Zf = np.load("model_f.npz"); Zq = np.load("model_q.npz")
Pf = {k: Zf[k].astype(f32) for k in Zf.files}
Pq = {k: Zq[k].astype(f32) for k in Zq.files}
L = np.load("tablo_q.npy").astype(f32)
TI = np.rint(L * 127).astype(np.int64)
mids = (L[1:] + L[:-1]) / 2

def paketle(W):
    B = bl(W)
    s = guv(h16(np.abs(B).max(2, keepdims=True)))
    ix = np.searchsorted(mids, B / s)
    return TI[ix].astype(f32), s[..., 0].astype(f32)

Q = {k: paketle(Pq[k]) for k in AD}

def katman(x, Wq, s, yuv):
    n = x.shape[0]; nb = Wq.shape[1]
    sx = np.abs(x).max(1, keepdims=True) / 127
    sx = np.where(sx == 0, 1, sx).astype(f32)
    xq = np.clip(np.rint(x / sx), -127, 127).astype(f32).reshape(n, nb, 32)
    y = np.zeros((n, Wq.shape[0]), f32)
    for b in range(nb):
        y += (xq[:, b, :] @ Wq[:, b, :].T) * s[:, b][None, :]
    if yuv:
        y = np.rint(y)
    return y * (sx / 127)

def ileri_int(idx, yuv):
    x = Pq["E"][idx].reshape(len(idx), C * D)
    a1 = np.maximum(katman(x, *Q["W1"], yuv) + Pq["b1"], 0)
    a2 = np.maximum(katman(a1, *Q["W2"], yuv) + Pq["b2"], 0)
    return katman(a2, *Q["W3"], yuv) + Pq["b3"]

def ileri_agirlik(idx):
    P = dict(Pq)
    for k in AD:
        P[k] = q_t15(Pq[k], L)
    return ileri(P, idx)[-1]

def olc(fn, n=100000):
    ar = np.arange(C)
    pos = np.arange(0, len(he) - C - 1, max(1, (len(he) - C - 1) // n))[:n]
    out = []
    for i in range(0, len(pos), 4096):
        p = pos[i:i + 4096]
        idx = he[p[:, None] + ar].astype(np.int64)
        y = he[p + C].astype(np.int64)
        lg = fn(idx)
        m = lg.max(1, keepdims=True)
        lp = (lg - m) - np.log(np.exp(lg - m).sum(1, keepdims=True))
        out.append(-lp[np.arange(len(y)), y])
    return np.concatenate(out).astype(np.float64)

taban = olc(lambda idx: ileri(Pf, idx)[-1])
print("taban (model_f gizli fp32) bpc %.4f" % (taban.mean() / math.log(2)))
def rap(ad, fn):
    l = olc(fn)
    d = (l - taban) / math.log(2)
    print("%-34s bpc %.4f  fark %+.4f +- %.4f" % (ad, l.mean() / math.log(2), d.mean(), d.std() / math.sqrt(len(d))), flush=True)
rap("agirlik nicemli, float aktivasyon", ileri_agirlik)
rap("int8 aktivasyon, yuvarlamasiz cikti", lambda idx: ileri_int(idx, False))
rap("int8 aktivasyon, int32 yuvarlamali", lambda idx: ileri_int(idx, True))
