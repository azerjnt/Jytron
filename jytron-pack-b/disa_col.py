#!/usr/bin/env python3
"""Export model_q.npz in column-major packed 4-bit (-7..+7 -> nibble 0..14) format
for lossless element-level sparse activation matvec (`smatvec4s`).
"""
import hashlib
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
np_dir = ROOT / "sonuc" / "_arena_numpy"
if np_dir.is_dir():
    sys.path.insert(0, str(np_dir))

import numpy as np
import jytron as J
from nicem import f32, guv, h16

OUT_DIR = ROOT / "sonuc"
OUT_DIR.mkdir(exist_ok=True)


def pack_col_major(W: np.ndarray, L: np.ndarray):
    """W has shape (K, R) in ortak.py convention: input dim K, output dim R (R % 32 == 0).
    Each column k has R weights grouped into nb_col = R // 32 blocks of 32 outputs.
    """
    K, R = W.shape
    assert R % 32 == 0, f"R={R} must be multiple of 32"
    nb_col = R // 32
    B = np.ascontiguousarray(W).reshape(K, nb_col, 32)
    s = guv(h16(np.abs(B).max(2, keepdims=True)))
    mids = (L[1:] + L[:-1]) / 2
    ix = np.searchsorted(mids, B / s).astype(np.int64)
    assert ix.min() >= 0 and ix.max() <= 14, "reserved code 15 produced"
    # Pack 32 outputs per block into 16 bytes: byte i has out i (low) and out i+16 (high).
    c = ix.reshape(-1, 2, 16)
    pk = (c[:, 0, :] | (c[:, 1, :] << 4)).astype(np.uint8).reshape(-1)
    h = s[..., 0].astype(np.float16)
    sc_u32 = h.view(np.uint16).astype(np.uint32).astype("<u4").reshape(-1)
    return pk.tobytes(), sc_u32.tobytes(), K, R


def main():
    Zq = np.load(ROOT / "model_q.npz")
    Pq = {k: Zq[k].astype(f32) for k in Zq.files}
    L = np.load(ROOT / "tablo_q.npy").astype(f32)
    TI = [int(v) for v in np.rint(L * 127)]
    assert len(TI) == 15 and TI == J.TABLO[:15], "tablo uyusmuyor"
    chunks = []
    meta = []
    offset = 0
    for k in ("W1", "W2", "W3"):
        pk_b, sc_b, K, R = pack_col_major(Pq[k], L)
        meta.append((k + "_col", offset, len(pk_b), f"K={K} R={R} pack"))
        chunks.append(pk_b)
        offset += len(pk_b)
        meta.append(("a" + k[1] + "_col", offset, len(sc_b), f"{K * (R // 32)} u32(f16)"))
        chunks.append(sc_b)
        offset += len(sc_b)
    data = b"".join(chunks)
    out = OUT_DIR / "model_col.q15"
    out.write_bytes(data)
    hx = hashlib.sha256(data).hexdigest()
    (OUT_DIR / "model_col.sha256").write_text(hx + "\n", encoding="ascii")
    for nm, off, sz, desc in meta:
        print(f"{nm:8s} off={off:7d} size={sz:7d} ({desc})")
    print(f"wrote {out.relative_to(ROOT)}: {len(data)} bytes, sha256={hx}")


if __name__ == "__main__":
    main()
