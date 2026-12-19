import sys, math
import numpy as np
from ortak import *
f32 = np.float32
Z = np.load("model.npz")
P0 = {k: Z[k].astype(f32) for k in Z.files}
AD = ["W1", "W2", "W3"]

def h16(a): return a.astype(np.float16).astype(f32)
def bl(W): return np.ascontiguousarray(W.T).reshape(W.shape[1], W.shape[0] // 32, 32)
def gr(B, W): return np.ascontiguousarray(B.reshape(W.shape[1], W.shape[0]).T)
def guv(s): return np.where(s == 0, f32(1), s).astype(f32)

def q_fp16(W): return h16(W)

def q_d4(W):
    B = bl(W)
    i = np.abs(B).argmax(2)[..., None]
    mx = np.take_along_axis(B, i, 2)
    s = guv(h16(mx / -8))
    return gr(np.clip(np.rint(B / s), -8, 7) * s, W)

def q_u15(W):
    B = bl(W)
    s = guv(h16(np.abs(B).max(2, keepdims=True) / 7))
    return gr(np.clip(np.rint(B / s), -7, 7) * s, W)

def q_t15(W, L):
    B = bl(W)
    s = guv(h16(np.abs(B).max(2, keepdims=True)))
    mids = (L[1:] + L[:-1]) / 2
    ix = np.searchsorted(mids, B / s)
    return gr(L[ix] * s, W)

def tablo_bul(Ws):
    u = []
    for W in Ws:
        B = np.abs(bl(W))
        u.append((B / guv(B.max(2, keepdims=True))).ravel())
    u = np.concatenate(u)
    c = np.linspace(0, 1, 8) ** 1.5
    for _ in range(60):
        mids = (c[1:] + c[:-1]) / 2
        ix = np.searchsorted(mids, u)
        for k in range(1, 7):
            m = ix == k
            if m.any():
                c[k] = u[m].mean()
    L = np.concatenate([-c[:0:-1], c])
    return (np.rint(L * 127) / 127).astype(f32)

def ayik(W, oran=0.002):
    e = np.quantile(np.abs(W), 1 - oran)
    m = np.abs(W) > e
    return np.where(m, f32(0), W), m

def ornek_kayip(P, he, n=100000):
    ar = np.arange(C)
    pos = np.arange(0, len(he) - C - 1, max(1, (len(he) - C - 1) // n))[:n]
    out = []
    for i in range(0, len(pos), 4096):
        p = pos[i:i + 4096]
        idx = he[p[:, None] + ar].astype(np.int64)
        y = he[p + C].astype(np.int64)
        lg = ileri(P, idx)[-1]
        m = lg.max(1, keepdims=True)
        lp = (lg - m) - np.log(np.exp(lg - m).sum(1, keepdims=True))
        out.append(-lp[np.arange(len(y)), y])
    return np.concatenate(out).astype(np.float64)

tr_, he = veri()
Ws = [P0[k] for k in AD]
tum = sum(w.size for w in Ws)

def yap(Wn):
    P = dict(P0)
    for k, w in zip(AD, Wn):
        P[k] = w
    return P

taban = ornek_kayip(P0, he)
print("olcum konumu %d, taban fp32 bpc %.4f" % (len(taban), taban.mean() / math.log(2)))

def rapor(ad, Wn, bit):
    l = ornek_kayip(yap(Wn), he)
    d = (l - taban) / math.log(2)
    hata = math.sqrt(sum(((a - b) ** 2).sum() for a, b in zip(Wn, Ws)) / sum((b ** 2).sum() for b in Ws))
    print("%-22s %5.2f bit  bpc %.4f  fark %+.4f +- %.4f  agirlik hatasi %.4f" % (
        ad, bit, l.mean() / math.log(2), d.mean(), d.std() / math.sqrt(len(d)), hata), flush=True)

rapor("fp16", [q_fp16(w) for w in Ws], 16.0)
rapor("duz 4 bit (Q4_0)", [q_d4(w) for w in Ws], 4.5)
rapor("q15 duzgun", [q_u15(w) for w in Ws], 4.5)
L1 = tablo_bul(Ws)
rapor("q15 tablo", [q_t15(w, L1) for w in Ws], 4.5)
A = [ayik(w) for w in Ws]
W0 = [a[0] for a in A]
M = [a[1] for a in A]
L2 = tablo_bul(W0)
frac = sum(int(m.sum()) for m in M) / tum
rapor("q15 tablo+aykiri", [np.where(m, h16(w), q_t15(w0, L2)) for w, w0, m in zip(Ws, W0, M)], 4.5 + frac * 48)
print("aykiri orani %.4f" % frac)
print("tablo (x127):", np.rint(L1[7:] * 127).astype(int).tolist())
print("tablo aykirili (x127):", np.rint(L2[7:] * 127).astype(int).tolist())
