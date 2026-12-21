#!/usr/bin/env python3
"""Prepare binary test fixtures for the standalone C/AVX2 benchmark (`jy_bench_c.c`)."""
from pathlib import Path
import struct
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
np_dir = ROOT / "sonuc" / "_arena_numpy"
if np_dir.is_dir():
    sys.path.insert(0, str(np_dir))

import numpy as np
from ortak import C, D, H, V, veri

OUT = ROOT / "sonuc" / "_bench_fixtures"
OUT.mkdir(exist_ok=True)

tr, he = veri()
# Export 16 prompts x 128 bytes from holdout (so 64+ tokens autoregressive speculative decode runs inside C!).
N_PROMPTS = 16
SEQ_LEN = 128
starts = np.linspace(100, len(he) - SEQ_LEN - 200, N_PROMPTS, dtype=np.int64)
seqs = np.stack([he[s:s + SEQ_LEN] for s in starts]).astype(np.uint8)
(OUT / "prompts.u8").write_bytes(seqs.tobytes())

# Export model_q.npz fp32 tensors for independent C dense baseline & E/b1/b2/b3.
Zq = np.load(ROOT / "model_q.npz")
with open(OUT / "model_q_fp32.bin", "wb") as f:
    for k in ("E", "W1", "b1", "W2", "b2", "W3", "b3"):
        arr = np.ascontiguousarray(Zq[k], dtype=np.float32)
        f.write(arr.tobytes())

# Export compact 4-gram table (262144-slot open-addressed table for C lookup in ~10ns!).
s = tr[:3_000_000]
b0 = s[:-3].astype(np.uint64)
b1 = s[1:-2].astype(np.uint64)
b2 = s[2:-1].astype(np.uint64)
nxt = s[3:].astype(np.uint64)
k4 = (b0 << 16) | (b1 << 8) | b2
p4 = (k4 << 8) | nxt
u4, cnt4 = np.unique(p4, return_counts=True)
order = np.argsort(-cnt4)
seen = {}
for val in u4[order]:
    key = int(val >> 8)
    if key not in seen:
        seen[key] = int(val & 0xFF)
        if len(seen) >= 120000:
            break
# Pack as sorted (u32 key, u8 pred) arrays? Even simpler: flat hash table size 2^18 with key+1 in upper 24 bits, pred in low 8 bits.
SZ = 1 << 18
MASK = SZ - 1
ht = np.zeros(SZ, dtype=np.uint32)
placed = 0
for key, pred in seen.items():
    h = ((key * 2654435761) >> 14) & MASK
    while ht[h] != 0:
        h = (h + 1) & MASK
    ht[h] = ((key + 1) << 8) | (pred & 0xFF)
    placed += 1
(OUT / "draft4g.u32").write_bytes(ht.tobytes())

# Also export 3-gram fallback table (2^16 flat direct lookup!).
t3 = np.full(65536, 32, dtype=np.uint8)
k3 = (b1 << 8) | b2
p3 = (k3 << 8) | nxt
u3, cnt3 = np.unique(p3, return_counts=True)
order3 = np.argsort(-cnt3)
seen3 = set()
for val in u3[order3]:
    key = int(val >> 8)
    if key not in seen3:
        seen3.add(key)
        t3[key] = int(val & 0xFF)
(OUT / "draft3g.u8").write_bytes(t3.tobytes())

# Export t25.jy exact expected logits for C Q15 sanity check.
t25_exp = [int(x) for x in (ROOT / "testler" / "t25.beklenen").read_text().split()]
(OUT / "t25_expected.i32").write_bytes(np.asarray(t25_exp, dtype=np.int32).tobytes())

# Export t25 input bytes (16 bytes from t25.jy)
t25_ctx = np.asarray([105, 102, 32, 110, 97, 109, 101, 32, 61, 61, 32, 39, 95, 95, 109, 97], dtype=np.uint8)
import re
txt = (ROOT / "testler" / "t25.jy").read_text()
nums = [int(m) for m in re.findall(r"ctx\[\d+\]\s*=\s*(\d+)", txt)]
assert len(nums) == 16, f"expected 16 ctx bytes, got {len(nums)}"
(OUT / "t25_ctx.u8").write_bytes(np.asarray(nums, dtype=np.uint8).tobytes())
print(f"Fixtures ready in {OUT.relative_to(ROOT)}: 4gram={placed} entries, 3gram={len(seen3)}, t25_ctx={nums[:4]}...")
