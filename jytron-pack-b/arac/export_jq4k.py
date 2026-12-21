"""
JQ4K exporter & pure-Python/NumPy reference codec (Q4_K-style 4.500 bpw block-scaled weights).

Two formats supported (both EXACT 4.500 bits/weight, ZERO padding for K % 64 == 0 / K % 32 == 0):
  - asym64 (default, Q4_K-like): 36 bytes / 64 weights = 4.500 bpw
      [0..1]  d_b   : float16 = (w_max - w_min) / 15.0
      [2..3]  m_eff : float16 = w_min + 8.0 * d_b   (center!)
      [4..35] q     : 32 bytes split-half nibbles:
                      byte[j] = (q_u[j] & 0xF) | ((q_u[j+32] & 0xF) << 4),  j=0..31
                      q_u in 0..15,  q_s = q_u - 8 in -8..+7 (signed int8 for ARMv8.2 SDOT!)
      Reconstruction: w_hat[i] = d_b * (q_u[i] - 8) + m_eff
      Dot product:    dot(w, x) = sum_g x_sc[g] * (d_b * SDOT(q_s, x_q) + m_eff * sum(x_q))
  - sym32 (Q4_0-like): 18 bytes / 32 weights = 4.500 bpw
      [0..1]  d_b   : float16 = max|w| / 7.0  (clamped q_u = round(w / d_b) + 8 in 0..15)
      [2..17] q     : 16 bytes split-half nibbles:
                      byte[j] = (q_u[j] & 0xF) | ((q_u[j+16] & 0xF) << 4),  j=0..15
      Reconstruction: w_hat[i] = d_b * (q_u[i] - 8)

Note on SmolLM2 shapes:
  - 135M: d=576 (9x64, 18x32), d_ff=1536 (24x64, 48x32), kv_dim=192 (3x64, 6x32)
  - 360M: d=960 (15x64, 30x32), d_ff=2560 (40x64, 80x32), kv_dim=320 (5x64, 10x32)
  -> ZERO padding waste on ALL layers (unlike 256-weight super-blocks on K=576 or K=960)!

Usage:
  python3 export_jq4k.py --src model.gguf --out model_jq4k.jq4 --fmt asym64 --keep-emb-lm i8
"""
import argparse, json, math, struct
from pathlib import Path

try:
    import numpy as np
    HAS_NP = True
except ImportError:
    np = None
    HAS_NP = False

MAGIC_JQ4K = b"JQ4K"
FMT_ASYM64 = 1
FMT_SYM32 = 2


def _f16_bits(x: float) -> int:
    return struct.unpack("<H", struct.pack("<e", float(x)))[0]


def _f16_val(u: int) -> float:
    return struct.unpack("<e", struct.pack("<H", u & 0xFFFF))[0]


def _f32_round(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", float(x)))[0]


# ---------------------------------------------------------------------------
# Pure-Python reference codecs (zero deps; bit-exact with NumPy path)
# ---------------------------------------------------------------------------
def pack_asym64_row_py(vals):
    n = len(vals)
    assert n % 64 == 0, f"asym64 requires multiple of 64, got {n}"
    out = bytearray()
    for g in range(0, n, 64):
        blk = vals[g:g + 64]
        wmin = min(blk)
        wmax = max(blk)
        span = wmax - wmin
        if span <= 0.0:
            d_bits = 0
            d_val = 0.0
            m_bits = _f16_bits(wmin)
            qs = [8] * 64
        else:
            d_val_raw = span / 15.0
            d_bits = _f16_bits(d_val_raw)
            d_val = _f16_val(d_bits)
            if d_val == 0.0:
                m_bits = _f16_bits(wmin)
                qs = [8] * 64
            else:
                m_raw = wmin + 8.0 * d_val
                m_bits = _f16_bits(m_raw)
                m_val = _f16_val(m_bits)
                inv = 1.0 / d_val
                qs = []
                for w in blk:
                    q = int(round((w - m_val) * inv + 8.0))
                    qs.append(0 if q < 0 else (15 if q > 15 else q))
        out += struct.pack("<HH", d_bits, m_bits)
        for j in range(32):
            out.append((qs[j] & 0xF) | ((qs[j + 32] & 0xF) << 4))
    return bytes(out)


def dequant_asym64_row_py(buf, K):
    assert K % 64 == 0
    nb = K // 64
    out = []
    for b in range(nb):
        off = b * 36
        d_bits, m_bits = struct.unpack_from("<HH", buf, off)
        d = _f16_val(d_bits)
        m = _f16_val(m_bits)
        lo = [0] * 32
        hi = [0] * 32
        for j in range(32):
            byte = buf[off + 4 + j]
            lo[j] = (byte & 0xF) - 8
            hi[j] = ((byte >> 4) & 0xF) - 8
        for q in lo + hi:
            out.append(d * q + m)
    return out


def pack_sym32_row_py(vals):
    n = len(vals)
    assert n % 32 == 0, f"sym32 requires multiple of 32, got {n}"
    out = bytearray()
    for g in range(0, n, 32):
        blk = vals[g:g + 32]
        amax = max(abs(w) for w in blk)
        if amax <= 0.0:
            d_bits = 0
            qs = [8] * 32
        else:
            d_bits = _f16_bits(amax / 7.0)
            d_val = _f16_val(d_bits)
            if d_val == 0.0:
                qs = [8] * 32
            else:
                inv = 1.0 / d_val
                qs = []
                for w in blk:
                    q = int(round(w * inv)) + 8
                    qs.append(0 if q < 0 else (15 if q > 15 else q))
        out += struct.pack("<H", d_bits)
        for j in range(16):
            out.append((qs[j] & 0xF) | ((qs[j + 16] & 0xF) << 4))
    return bytes(out)


def dequant_sym32_row_py(buf, K):
    assert K % 32 == 0
    nb = K // 32
    out = []
    for b in range(nb):
        off = b * 18
        (d_bits,) = struct.unpack_from("<H", buf, off)
        d = _f16_val(d_bits)
        lo = [0] * 16
        hi = [0] * 16
        for j in range(16):
            byte = buf[off + 2 + j]
            lo[j] = (byte & 0xF) - 8
            hi[j] = ((byte >> 4) & 0xF) - 8
        for q in lo + hi:
            out.append(d * q)
    return out


def quant_act_g64_py(x, K):
    """Quantize activation vector to int8 + per-g64 f32 scale + per-g64 int32 sum."""
    assert K % 64 == 0
    ng = K // 64
    xq = [0] * K
    xsc = [0.0] * ng
    xsum = [0] * ng
    for g in range(ng):
        base = g * 64
        mx = max(abs(x[base + k]) for k in range(64))
        sc = _f32_round(mx / 127.0) if mx > 0.0 else 1.0
        inv = _f32_round(127.0 / mx) if mx > 0.0 else 0.0
        xsc[g] = sc
        s = 0
        for k in range(64):
            q = int(round(x[base + k] * inv))
            if q < -127: q = -127
            elif q > 127: q = 127
            xq[base + k] = q
            s += q
        xsum[g] = s
    return xq, xsc, xsum


def dot_jq4k_asym64_ref(wbuf, xq, xsc, xsum, K, act_g64=True):
    """Reference matching ARM64 NEON SDOT kernel order (f32 accumulation)."""
    assert K % 64 == 0
    ng = K // 64
    acc = _f32_round(0.0)
    for g in range(ng):
        off = g * 36
        d_bits, m_bits = struct.unpack_from("<HH", wbuf, off)
        d = _f32_round(_f16_val(d_bits))
        m = _f32_round(_f16_val(m_bits))
        s = 0
        for j in range(32):
            byte = wbuf[off + 4 + j]
            q0 = (byte & 0xF) - 8
            q1 = ((byte >> 4) & 0xF) - 8
            s += q0 * xq[g * 64 + j] + q1 * xq[g * 64 + j + 32]
        xs = _f32_round(xsc[g] if act_g64 else xsc[0])
        term = _f32_round(_f32_round(_f32_round(float(s)) * d) + _f32_round(_f32_round(float(xsum[g])) * m))
        if act_g64:
            acc = _f32_round(acc + _f32_round(term * xs))
        else:
            acc = _f32_round(acc + term)
    if not act_g64:
        acc = _f32_round(acc * _f32_round(xsc[0]))
    return acc


def dot_jq4k_sym32_ref(wbuf, xq, xsc, K, act_g64=True):
    """Reference matching ARM64 NEON SDOT sym32 (Q4_0-like) kernel order."""
    assert K % 32 == 0
    nb = K // 32
    acc = _f32_round(0.0)
    for b in range(nb):
        off = b * 18
        (d_bits,) = struct.unpack_from("<H", wbuf, off)
        d = _f32_round(_f16_val(d_bits))
        s = 0
        for j in range(16):
            byte = wbuf[off + 2 + j]
            q0 = (byte & 0xF) - 8
            q1 = ((byte >> 4) & 0xF) - 8
            s += q0 * xq[b * 32 + j] + q1 * xq[b * 32 + j + 16]
        xs = _f32_round(xsc[b // 2] if act_g64 else xsc[0])
        term = _f32_round(_f32_round(float(s)) * d)
        if act_g64:
            acc = _f32_round(acc + _f32_round(term * xs))
        else:
            acc = _f32_round(acc + term)
    if not act_g64:
        acc = _f32_round(acc * _f32_round(xsc[0]))
    return acc


# ---------------------------------------------------------------------------
# Fast vectorized NumPy encoders (used automatically on Termux / numpy hosts)
# ---------------------------------------------------------------------------
def pack_asym64_matrix_np(mat):
    assert HAS_NP
    R, K = mat.shape
    assert K % 64 == 0
    nb = K // 64
    x = mat.astype(np.float32).reshape(R, nb, 64)
    wmin = x.min(axis=2)
    wmax = x.max(axis=2)
    d = ((wmax - wmin) / 15.0).astype(np.float16)
    d_f32 = d.astype(np.float32)
    m = (wmin + 8.0 * d_f32).astype(np.float16)
    m_f32 = m.astype(np.float32)
    safe_d = np.where(d_f32 == 0.0, 1.0, d_f32)
    q = np.rint((x - m_f32[:, :, None]) / safe_d[:, :, None] + 8.0)
    q = np.where(d_f32[:, :, None] == 0.0, 8.0, q)
    q = np.clip(q, 0, 15).astype(np.uint8)
    packed = (q[:, :, :32] & 0x0F) | ((q[:, :, 32:] & 0x0F) << 4)
    out = np.empty((R, nb, 36), dtype=np.uint8)
    out[:, :, 0:2] = d.view(np.uint8).reshape(R, nb, 2)
    out[:, :, 2:4] = m.view(np.uint8).reshape(R, nb, 2)
    out[:, :, 4:36] = packed
    return out.tobytes()


def pack_sym32_matrix_np(mat):
    assert HAS_NP
    R, K = mat.shape
    assert K % 32 == 0
    nb = K // 32
    x = mat.astype(np.float32).reshape(R, nb, 32)
    amax = np.abs(x).max(axis=2)
    d = (amax / 7.0).astype(np.float16)
    d_f32 = d.astype(np.float32)
    safe_d = np.where(d_f32 == 0.0, 1.0, d_f32)
    q = np.rint(x / safe_d[:, :, None]) + 8.0
    q = np.where(d_f32[:, :, None] == 0.0, 8.0, q)
    q = np.clip(q, 0, 15).astype(np.uint8)
    packed = (q[:, :, :16] & 0x0F) | ((q[:, :, 16:] & 0x0F) << 4)
    out = np.empty((R, nb, 18), dtype=np.uint8)
    out[:, :, 0:2] = d.view(np.uint8).reshape(R, nb, 2)
    out[:, :, 2:18] = packed
    return out.tobytes()


def pack_i8_row_np(mat):
    assert HAS_NP
    R, K = mat.shape
    x = mat.astype(np.float32)
    amax = np.abs(x).max(axis=1)
    d = (amax / 127.0).astype(np.float16)
    d_f32 = d.astype(np.float32)
    safe_d = np.where(d_f32 == 0.0, 1.0, d_f32)
    q = np.clip(np.rint(x / safe_d[:, None]), -127, 127).astype(np.int8)
    return q.tobytes(), d.tobytes()


# ---------------------------------------------------------------------------
# Minimal GGUF v2/v3 reader + F16 / F32 / Q8_0 tensor loader
# ---------------------------------------------------------------------------
def _read_gguf_str(f):
    (n,) = struct.unpack("<Q", f.read(8))
    return f.read(n).decode("utf-8")


def _read_gguf_val(f, vtype):
    if vtype == 8:
        return _read_gguf_str(f)
    if vtype == 9:
        at, an = struct.unpack("<IQ", f.read(12))
        return [_read_gguf_val(f, at) for _ in range(an)]
    fmt = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}[vtype]
    sz = struct.calcsize(fmt)
    return struct.unpack(fmt, f.read(sz))[0]


def read_gguf(path):
    with open(path, "rb") as f:
        magic = f.read(4)
        assert magic == b"GGUF", f"Not GGUF: {magic!r}"
        ver, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
        meta = {}
        for _ in range(n_kv):
            k = _read_gguf_str(f)
            (vt,) = struct.unpack("<I", f.read(4))
            meta[k] = _read_gguf_val(f, vt)
        tensors = {}
        for _ in range(n_tensors):
            name = _read_gguf_str(f)
            (nd,) = struct.unpack("<I", f.read(4))
            dims = list(struct.unpack(f"<{nd}Q", f.read(8 * nd)))
            ttype, offset = struct.unpack("<IQ", f.read(12))
            tensors[name] = (dims, ttype, offset)
        align = int(meta.get("general.alignment", 32))
        pos = f.tell()
        data_off = (pos + align - 1) // align * align
    return meta, tensors, data_off


def load_gguf_tensor_f32(path, tensors, data_off, name):
    assert HAS_NP, "GGUF bulk export requires numpy (present in Termux sonuc/_arena_numpy)"
    dims, ttype, off = tensors[name]
    n_el = 1
    for x in dims:
        n_el *= x
    # GGUF stores dims reversed (ne0=K, ne1=R)
    shape = tuple(reversed(dims))
    with open(path, "rb") as f:
        f.seek(data_off + off)
        if ttype == 0:  # F32
            arr = np.frombuffer(f.read(n_el * 4), dtype=np.float32).copy()
        elif ttype == 1:  # F16
            arr = np.frombuffer(f.read(n_el * 2), dtype=np.float16).astype(np.float32)
        elif ttype == 8:  # Q8_0 (34B / 32 weights: f16 d + 32 i8)
            assert n_el % 32 == 0
            nb = n_el // 32
            raw = np.frombuffer(f.read(nb * 34), dtype=np.uint8).reshape(nb, 34)
            d = raw[:, :2].copy().view(np.float16).astype(np.float32)
            qs = raw[:, 2:].copy().view(np.int8).astype(np.float32)
            arr = (qs * d).reshape(n_el)
        else:
            raise ValueError(f"Unsupported GGUF tensor type {ttype} for {name} (use F16 or Q8_0 source)")
    return arr.reshape(shape)


def export_model(src_gguf, out_jq4, out_meta, fmt="asym64", keep_emb_lm="i8"):
    gmeta, gt, data_off = read_gguf(src_gguf)
    arch = gmeta.get("general.architecture", "llama")
    n_layer = int(gmeta[f"{arch}.block_count"])
    d = int(gmeta[f"{arch}.embedding_length"])
    d_ff = int(gmeta[f"{arch}.feed_forward_length"])
    n_h = int(gmeta[f"{arch}.attention.head_count"])
    n_kv = int(gmeta.get(f"{arch}.attention.head_count_kv", n_h))
    hd = d // n_h
    eps = float(gmeta.get(f"{arch}.attention.layer_norm_rms_epsilon", 1e-5))
    emb = load_gguf_tensor_f32(src_gguf, gt, data_off, "token_embd.weight")
    vocab = emb.shape[0]

    pack_fn = pack_asym64_matrix_np if fmt == "asym64" else pack_sym32_matrix_np
    blob = bytearray(64)  # 64-byte header
    tmeta = {}

    def put(name, data_bytes, extra=None):
        pad = (-len(blob)) & 63
        if pad: blob.extend(bytes(pad))
        off = len(blob)
        blob.extend(data_bytes)
        rec = {"off": off, "len": len(data_bytes)}
        if extra: rec.update(extra)
        tmeta[name] = rec

    rmse_stats = {}
    def record_rmse(label, mat, packed_bytes):
        R, K = mat.shape
        if R > 64:
            mat_s = mat[:64]
            b_row = (K // 64) * 36 if fmt == "asym64" else (K // 32) * 18
            pb = packed_bytes[:64 * b_row]
        else:
            mat_s = mat
            pb = packed_bytes
        if fmt == "asym64":
            dq = np.array([dequant_asym64_row_py(pb[r * (K // 64) * 36:(r + 1) * (K // 64) * 36], K) for r in range(mat_s.shape[0])], dtype=np.float32)
        else:
            dq = np.array([dequant_sym32_row_py(pb[r * (K // 32) * 18:(r + 1) * (K // 32) * 18], K) for r in range(mat_s.shape[0])], dtype=np.float32)
        diff = dq - mat_s
        rmse = float(np.sqrt(np.mean(diff * diff)))
        sig = float(np.sqrt(np.mean(mat_s * mat_s)))
        rmse_stats[label] = {"rmse": rmse, "rel_rmse": rmse / max(sig, 1e-12)}

    # token_embd / tied lm_head
    if keep_emb_lm == "i8":
        eq, es = pack_i8_row_np(emb)
        put("tok_q", eq, {"fmt": "i8_row", "R": vocab, "K": d})
        put("tok_s", es, {"fmt": "f16", "n": vocab})
    else:
        ep = pack_fn(emb)
        put("tok_q", ep, {"fmt": fmt, "R": vocab, "K": d})
        record_rmse("token_embd", emb, ep)

    put("out_n", load_gguf_tensor_f32(src_gguf, gt, data_off, "output_norm.weight").astype(np.float32).tobytes())

    mapping = [
        ("attn_norm", "attn_norm.weight", False),
        ("wq", "attn_q.weight", True),
        ("wk", "attn_k.weight", True),
        ("wv", "attn_v.weight", True),
        ("wo", "attn_output.weight", True),
        ("ffn_norm", "ffn_norm.weight", False),
        ("wg", "ffn_gate.weight", True),
        ("wu", "ffn_up.weight", True),
        ("wd", "ffn_down.weight", True),
    ]
    for l in range(n_layer):
        for short, gname, is_mat in mapping:
            mat = load_gguf_tensor_f32(src_gguf, gt, data_off, f"blk.{l}.{gname}")
            key = f"L{l}.{short}"
            if is_mat:
                pb = pack_fn(mat)
                put(key, pb, {"fmt": fmt, "R": int(mat.shape[0]), "K": int(mat.shape[1])})
                if l in (0, n_layer // 2, n_layer - 1) and short in ("wq", "wo", "wg", "wd"):
                    record_rmse(key, mat, pb)
            else:
                put(key, mat.astype(np.float32).tobytes())

    fmt_id = FMT_ASYM64 if fmt == "asym64" else FMT_SYM32
    struct.pack_into("<4sIIIIQQ", blob, 0, MAGIC_JQ4K, 1, fmt_id, n_layer, d, len(blob), vocab)
    Path(out_jq4).write_bytes(blob)
    meta = {
        "format": f"jq4k_{fmt}",
        "bpw": 4.5,
        "keep_emb_lm": keep_emb_lm,
        "n_layer": n_layer,
        "d": d,
        "d_ff": d_ff,
        "n_h": n_h,
        "n_kv": n_kv,
        "hd": hd,
        "vocab": vocab,
        "eps": eps,
        "file_bytes": len(blob),
        "rmse_sample": rmse_stats,
        "tensors": tmeta,
    }
    Path(out_meta).write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Exported {out_jq4}: {len(blob):,} B ({len(blob)/1048576:.2f} MiB), fmt={fmt}, keep_emb_lm={keep_emb_lm}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--fmt", choices=["asym64", "sym32"], default="asym64")
    ap.add_argument("--keep-emb-lm", choices=["i8", "q4"], default="i8")
    ns = ap.parse_args()
    export_model(ns.src, ns.out, ns.meta, fmt=ns.fmt, keep_emb_lm=ns.keep_emb_lm)
