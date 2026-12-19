import numpy as np, hashlib
from ortak import *
from nicem import *
import jytron as J
Zq = np.load("model_q.npz"); Pq = {k: Zq[k].astype(f32) for k in Zq.files}
L = np.load("tablo_q.npy").astype(f32)
TI = [int(v) for v in np.rint(L * 127)]
assert len(TI) == 15 and TI == J.TABLO[:15], "tablo uyusmuyor"
mids = (L[1:] + L[:-1]) / 2
def paketle(W):
    B = bl(W)
    s = guv(h16(np.abs(B).max(2, keepdims=True)))
    ix = np.searchsorted(mids, B / s)
    return ix.astype(np.int64), s[..., 0].astype(f32)
bolum = []
def ekle(ad, b, n):
    bolum.append((ad, b, n))
cks = []
ok = True
for k in ("W1", "W2", "W3"):
    ix, s = paketle(Pq[k])
    R, nb, _ = ix.shape
    c = ix.reshape(-1, 2, 16)
    pk = (c[:, 0, :] | (c[:, 1, :] << 4)).astype(np.uint8).reshape(-1)
    j = np.arange(R * nb * 32)
    q = (pk[(j >> 5) * 16 + (j & 15)].astype(np.int64) >> (4 * ((j >> 4) & 1))) & 15
    ok &= bool((q == ix.reshape(-1)).all())
    h = s.astype(np.float16)
    ok &= bool((h.astype(f32) == s).all())
    print(k, "R=%d K=%d bloklar=%d" % (R, nb * 32, nb))
    cks.append((k, pk.tobytes(), len(pk), "bayt"))
    cks.append(("s" + k[1], h.view(np.uint16).astype(np.uint32).astype("<u4").tobytes(), s.size, "kelime"))
for k in ("b1", "b2", "b3", "E"):
    cks.append((k, Pq[k].astype(f32).reshape(-1).view(np.uint32).astype("<u4").tobytes(), Pq[k].size, "kelime"))
ad_sira = ["W1", "s1", "W2", "s2", "W3", "s3", "b1", "b2", "b3", "E"]
d = {c[0]: c for c in cks}
veri = b""
for k in ad_sira:
    _, b, n, t = d[k]
    print("%-3s bayt_ofs=%-8d eleman=%-7d (%s)" % (k, len(veri), n, t))
    veri += b
open("model.q15", "wb").write(veri)
hx = hashlib.sha256(veri).hexdigest()
open("model.sha256", "w").write(hx + "\n")
print("dosya", len(veri), "bayt  sha256", hx)
print("paket acma + olcek yuvarlama", "ESIT" if ok else "FARK")
