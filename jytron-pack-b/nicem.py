import math
import numpy as np
from ortak import *
f32 = np.float32

def h16(a): return a.astype(np.float16).astype(f32)
def bl(W): return np.ascontiguousarray(W.T).reshape(W.shape[1], W.shape[0] // 32, 32)
def gr(B, W): return np.ascontiguousarray(B.reshape(W.shape[1], W.shape[0]).T)
def guv(s): return np.where(s == 0, f32(1), s).astype(f32)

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
