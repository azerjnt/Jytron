"""
Jytron v18 VM Transformer, GGUF & BPE tokenizer standard runtime (zero mandatory deps; pure Python math/struct).
Used by jytron.py VM opcodes so .jy programs run identically in both VM and jyc2-compiled ARM64 ELF!
"""
import math, struct
from pathlib import Path

KALITE_KAYIPSIZ = 1
KALITE_HIZLI = 0
VARSAYILAN_KALITE = KALITE_KAYIPSIZ  # "kayıpsız" (act_g64=1): 135M +0.59% vs f16 (34.53 ms/tok)
KALITE_MODLARI = {
    "kayipsiz": KALITE_KAYIPSIZ,
    "kayıpsız": KALITE_KAYIPSIZ,
    "hizli": KALITE_HIZLI,
    "hızlı": KALITE_HIZLI,
}

def kalite_coz(deger):
    if isinstance(deger, (int, float)) and int(deger) in (0, 1):
        return int(deger)
    k = str(deger).strip().lower()
    if k not in KALITE_MODLARI:
        raise ValueError(f"kalite: gecersiz mod {deger!r} (beklenen: 'kayıpsız' veya 'hızlı')")
    return KALITE_MODLARI[k]

def f16_to_f32(u16):
    return struct.unpack("<e", struct.pack("<H", u16 & 0xFFFF))[0]

def f32_round(x):
    return struct.unpack("<f", struct.pack("<f", float(x)))[0]

def read_buf_bytes(vm, name, n_bytes, file_off, path):
    p = Path(path)
    with open(p, "rb") as f:
        if file_off:
            f.seek(file_off)
        data = f.read(n_bytes)
    if len(data) < n_bytes:
        raise ValueError(f"dosya_oku: {path} kisa ({len(data)} < {n_bytes})")
    if name in vm.p8s:
        buf, cap = vm.p8s[name]
        if n_bytes > cap:
            raise ValueError(f"dosya_oku: {name} sinir disi ({n_bytes} > {cap})")
        buf[:n_bytes] = data
    elif name in vm.f32s:
        buf, cap = vm.f32s[name]
        if n_bytes % 4 or (n_bytes // 4) > cap:
            raise ValueError(f"dosya_oku: {name} tek sinir disi")
        buf[:n_bytes // 4] = list(struct.unpack(f"<{n_bytes // 4}f", data))
    elif name in vm.i8s:
        buf = vm.arrs[name]
        if n_bytes > len(buf):
            raise ValueError(f"dosya_oku: {name} int8 sinir disi")
        buf[:n_bytes] = [b - 256 if b >= 128 else b for b in data]
    elif name in vm.arrs:
        buf = vm.arrs[name]
        if n_bytes % 8 or (n_bytes // 8) > len(buf):
            raise ValueError(f"dosya_oku: {name} dizi sinir disi")
        buf[:n_bytes // 8] = list(struct.unpack(f"<{n_bytes // 8}q", data))
    else:
        raise NameError(f"dosya_oku: bilinmeyen tampon '{name}'")

def _f32_fma(a, b, c):
    """Exact IEEE-754 binary32 fused multiply-add: round_to_f32(a + b * c)."""
    import math
    from fractions import Fraction
    if not (math.isfinite(a) and math.isfinite(b) and math.isfinite(c)):
        return f32_round(a + b * c)
    # Fast exact path: b * c fits in 48 bits, so f64(b * c) is exact for all finite f32.
    # If f64(a + f64(b * c)) is not near an f32 halfway, single f32_round matches FMA exactly;
    # fall back to exact Fraction rounding for complete bit-exactness.
    p = float(b) * float(c)
    s = float(a) + p
    r = f32_round(s)
    if (float(r) - float(a)) == p:
        return r
    return f32_round(float(Fraction(float(a)) + Fraction(float(b)) * Fraction(float(c))))

def write_buf_bytes(vm, name, n_bytes, path):
    if name in vm.p8s:
        buf, cap = vm.p8s[name]
        data = bytes(buf[:min(n_bytes, cap)])
    elif name in vm.f32s:
        buf, cap = vm.f32s[name]
        cnt = n_bytes // 4
        data = struct.pack(f"<{cnt}f", *buf[:cnt])
    elif name in getattr(vm, "i8s", ()):
        buf = vm.arrs[name]
        data = bytes((int(v) & 0xFF) for v in buf[:n_bytes])
    elif name in vm.arrs:
        buf = vm.arrs[name]
        cnt = n_bytes // 8
        data = struct.pack(f"<{cnt}q", *buf[:cnt])
    else:
        raise NameError(f"dosya_yaz: bilinmeyen tampon '{name}'")
    Path(path).write_bytes(data)

def gguf_read_meta(path):
    """Minimal real GGUF v2/v3 header & KV parser -> dict(n_layer, d, d_ff, n_h, n_kv, hd, vocab, eps_um, rope_base)."""
    def ru32(f): return struct.unpack("<I", f.read(4))[0]
    def ru64(f): return struct.unpack("<Q", f.read(8))[0]
    def rstr(f): return f.read(ru64(f)).decode("utf-8", errors="replace")
    def rval(f, t):
        if t == 0: return struct.unpack("<B", f.read(1))[0]
        if t == 1: return struct.unpack("<b", f.read(1))[0]
        if t == 2: return struct.unpack("<H", f.read(2))[0]
        if t == 3: return struct.unpack("<h", f.read(2))[0]
        if t == 4: return ru32(f)
        if t == 5: return struct.unpack("<i", f.read(4))[0]
        if t == 6: return struct.unpack("<f", f.read(4))[0]
        if t == 7: return bool(struct.unpack("<B", f.read(1))[0])
        if t == 8: return rstr(f)
        if t == 9:
            et = ru32(f); n = ru64(f)
            if et == 8:
                for _ in range(n): rstr(f)
                return None
            sz = {0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}[et]
            f.seek(n * sz, 1)
            return None
        if t == 10: return ru64(f)
        if t == 11: return struct.unpack("<q", f.read(8))[0]
        if t == 12: return struct.unpack("<d", f.read(8))[0]
        raise ValueError(f"GGUF: bilinmeyen KV turu {t}")
    kv = {}
    with open(path, "rb") as f:
        if f.read(4) != b"GGUF":
            raise ValueError(f"GGUF magic hatasi: {path}")
        ver = ru32(f); n_t = ru64(f); n_kv = ru64(f)
        for _ in range(n_kv):
            k = rstr(f); vt = ru32(f); v = rval(f, vt)
            if v is not None:
                kv[k] = v
    arch = kv.get("general.architecture", "llama")
    d = int(kv.get(f"{arch}.embedding_length", 0))
    n_h = int(kv.get(f"{arch}.attention.head_count", 1))
    n_kv_h = int(kv.get(f"{arch}.attention.head_count_kv", n_h))
    return {
        "ver": ver, "n_tensors": n_t,
        "n_layer": int(kv.get(f"{arch}.block_count", 0)),
        "d": d, "d_ff": int(kv.get(f"{arch}.feed_forward_length", 0)),
        "n_h": n_h, "n_kv": n_kv_h, "hd": d // n_h if n_h else 0,
        "vocab": int(kv.get("tokenizer.ggml.vocab_size", kv.get(f"{arch}.vocab_size", 0))),
        "eps": float(kv.get(f"{arch}.attention.layer_norm_rms_epsilon", 1e-5)),
        "rope_base": float(kv.get(f"{arch}.rope.freq_base", 10000.0)),
    }

def _bytes_to_unicode():
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    cs = bs[:]; n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b); cs.append(256 + n); n += 1
    return dict(zip(bs, map(chr, cs)))

_B2U = _bytes_to_unicode()
_U2B = {v: k for k, v in _B2U.items()}

class JyTokBin:
    """Compact binary tokenizer table loader (JTOK magic) used identically by VM and ARM64 ELF."""
    def __init__(self, path):
        raw = Path(path).read_bytes()
        if raw[:4] != b"JTOK":
            raise ValueError(f"JTOK magic hatasi: {path}")
        vocab, n_merges, bos, eos = struct.unpack("<IIII", raw[4:20])
        p = 20
        self.vocab_bytes = []
        self.tok2id = {}
        for i in range(vocab):
            ln = struct.unpack("<H", raw[p:p + 2])[0]; p += 2
            bs = raw[p:p + ln]; p += ln
            self.vocab_bytes.append(bs)
            self.tok2id[bs] = i
        self.merges = {}
        for r in range(n_merges):
            a, b, c = struct.unpack("<III", raw[p:p + 12]); p += 12
            self.merges[(a, b)] = (r, c)
        self.bos = bos; self.eos = eos

    def encode(self, text):
        # Byte-level BPE via token-id merges (matches GPT-2 / SmolLM2 compact JTOK table)
        raw = text.encode("utf-8")
        syms = [self.tok2id[bytes([b])] for b in raw]
        while len(syms) >= 2:
            best = None; bi = -1
            for i in range(len(syms) - 1):
                m = self.merges.get((syms[i], syms[i + 1]))
                if m is not None and (best is None or m[0] < best[0]):
                    best = m; bi = i
            if bi < 0:
                break
            syms[bi:bi + 2] = [best[1]]
        return syms

    def decode(self, ids):
        return b"".join(self.vocab_bytes[i] for i in ids if 0 <= i < len(self.vocab_bytes)).decode("utf-8", errors="replace")

def op_embed(p8, w_off, s_off, tok_id, x, d, row_mode):
    base = w_off + tok_id * d
    if row_mode:
        sc = f16_to_f32(p8[s_off + tok_id * 2] | (p8[s_off + tok_id * 2 + 1] << 8))
        for i in range(d):
            b = p8[base + i]
            x[i] = f32_round((b - 256 if b >= 128 else b) * sc)
    else:
        ng = d // 64
        sb = s_off + tok_id * ng * 2
        for g in range(ng):
            sc = f16_to_f32(p8[sb + g * 2] | (p8[sb + g * 2 + 1] << 8))
            for k in range(64):
                b = p8[base + g * 64 + k]
                x[g * 64 + k] = f32_round((b - 256 if b >= 128 else b) * sc)

def op_rmsnorm(x, x_off, p8, w_off, out, out_off, n, eps):
    s2 = 0.0
    for i in range(n):
        v = x[x_off + i]; s2 += v * v
    inv = 1.0 / math.sqrt(s2 / n + eps)
    w = struct.unpack(f"<{n}f", bytes(p8[w_off:w_off + n * 4]))
    for i in range(n):
        out[out_off + i] = f32_round(x[x_off + i] * inv * w[i])

def op_quant_i8(x, x_off, xq, xsc, xsc_off, n):
    mx = max((abs(x[x_off + i]) for i in range(n)), default=0.0)
    sc = (mx / 127.0) if mx > 0 else 1.0
    inv = (127.0 / mx) if mx > 0 else 0.0
    xsc[xsc_off] = f32_round(sc)
    for i in range(n):
        q = int(round(x[x_off + i] * inv))
        xq[i] = -127 if q < -127 else (127 if q > 127 else q)

def _f32_rintn(v):
    """IEEE-754 round-to-nearest-even (matches ARM64 fcvtns)."""
    import math
    if v >= 0:
        fl = math.floor(v)
        frac = v - fl
        if frac > 0.5 or (frac == 0.5 and (fl & 1)):
            return fl + 1
        return fl
    cl = math.ceil(v)
    frac = cl - v
    if frac > 0.5 or (frac == 0.5 and (cl & 1)):
        return cl - 1
    return cl

def op_quant_i8_g64(x, x_off, xq, xsc, tok_idx, n):
    """'kayıpsız' mod (act_g64=1): her 64 elemanlik blok icin ayri f32 olcek.
    ARM64 jtr_quant_batch_g64 / jy_llm_arm64_v18.py ile bit-exact f32."""
    if n < 64 or (n % 64) != 0:
        return op_quant_i8(x, x_off, xq, xsc, tok_idx, n)
    ng = n // 64
    for g in range(ng):
        base = x_off + g * 64
        mx = max((abs(f32_round(x[base + k])) for k in range(64)), default=0.0)
        sc = f32_round(mx / 127.0) if mx > 0.0 else 1.0
        inv = f32_round(127.0 / mx) if mx > 0.0 else 0.0
        xsc[tok_idx * ng + g] = sc
        for k in range(64):
            v = f32_round(f32_round(x[base + k]) * inv)
            if v > 127.0: v = 127.0
            if v < -127.0: v = -127.0
            xq[g * 64 + k] = _f32_rintn(v)

def op_lin_p8_g64(p8, w_off, s_off, xq, xsc, y, y_off, R, K, B, row_mode):
    """ARM64 jtr_lin_p8_g64 / jy_llm_arm64_v18.py (act_g64=True) ile bit-exact f32:
    4-lane SDOT + scvtf4s + fmul_s(xsc, wsc) + fmla4s_e + pairwise faddp4s/faddps."""
    if K < 64 or (K % 64) != 0:
        return op_lin_p8(p8, w_off, s_off, xq, xsc, y, y_off, R, K, B, row_mode)
    ng = K // 64
    for t in range(B):
        xt = xq[t * K:(t + 1) * K]
        for r in range(R):
            rb = w_off + r * K
            acc = [0.0, 0.0, 0.0, 0.0]
            wsc_row = f16_to_f32(p8[s_off + r * 2] | (p8[s_off + r * 2 + 1] << 8)) if row_mode else 0.0
            for g in range(ng):
                wsc = wsc_row if row_mode else f16_to_f32(p8[s_off + (r * ng + g) * 2] | (p8[s_off + (r * ng + g) * 2 + 1] << 8))
                # 4 lanes correspond to 4 consecutive 16-byte chunks -> 4 groups of 4-int32 dot products
                lanes = [0, 0, 0, 0]
                gb = rb + g * 64
                xb = g * 64
                for c in range(4):
                    cb_w = gb + c * 16
                    cb_x = xb + c * 16
                    for ln in range(4):
                        lb = ln * 4
                        s4 = 0
                        for m in range(4):
                            b = p8[cb_w + lb + m]
                            s4 += (b - 256 if b >= 128 else b) * xt[cb_x + lb + m]
                        lanes[ln] += s4
                sc = f32_round(f32_round(xsc[t * ng + g]) * wsc)
                for ln in range(4):
                    acc[ln] = _f32_fma(acc[ln], f32_round(float(lanes[ln])), sc)
            p0 = f32_round(acc[0] + acc[1])
            p1 = f32_round(acc[2] + acc[3])
            y[y_off + t * R + r] = f32_round(p0 + p1)

def op_lin_p8(p8, w_off, s_off, xq, xsc, y, y_off, R, K, B, row_mode):
    for t in range(B):
        xt = xq[t * K:(t + 1) * K]
        xs = xsc[t]
        for r in range(R):
            rb = w_off + r * K
            if row_mode:
                ws = f16_to_f32(p8[s_off + r * 2] | (p8[s_off + r * 2 + 1] << 8))
                acc = 0
                for k in range(K):
                    wv = p8[rb + k]
                    if wv >= 128: wv -= 256
                    acc += wv * xt[k]
                sc = f32_round(ws * f32_round(xs))
                y[y_off + t * R + r] = f32_round(f32_round(float(acc)) * sc)
            else:
                ng = K // 64
                acc = [0.0, 0.0, 0.0, 0.0]
                sb = s_off + r * ng * 2
                for g in range(ng):
                    ws = f16_to_f32(p8[sb + g * 2] | (p8[sb + g * 2 + 1] << 8))
                    lanes = [0, 0, 0, 0]
                    gb = rb + g * 64
                    xb = g * 64
                    for c in range(4):
                        cb_w = gb + c * 16
                        cb_x = xb + c * 16
                        for ln in range(4):
                            lb = ln * 4
                            s4 = 0
                            for m in range(4):
                                b = p8[cb_w + lb + m]
                                s4 += (b - 256 if b >= 128 else b) * xt[cb_x + lb + m]
                            lanes[ln] += s4
                    for ln in range(4):
                        acc[ln] = _f32_fma(acc[ln], f32_round(float(lanes[ln])), ws)
                p0 = f32_round(acc[0] + acc[1])
                p1 = f32_round(acc[2] + acc[3])
                y[y_off + t * R + r] = f32_round(f32_round(p0 + p1) * f32_round(xs))

def op_rope(qk, qk_off, cos, sin, pos, n_head, hd):
    half = hd // 2
    cb = pos * half
    for h in range(n_head):
        hb = qk_off + h * hd
        for k in range(half):
            x0, x1 = qk[hb + 2 * k], qk[hb + 2 * k + 1]
            c, s = cos[cb + k], sin[cb + k]
            qk[hb + 2 * k] = f32_round(x0 * c - x1 * s)
            qk[hb + 2 * k + 1] = f32_round(x0 * s + x1 * c)

def op_kv_yaz(k, v, kc, vc, layer, pos, max_ctx, kv_dim):
    off = (layer * max_ctx + pos) * kv_dim
    for i in range(kv_dim):
        kc[off + i] = k[i]
        vc[off + i] = v[i]

def op_softmax(x, out, n):
    mx = max(x[:n])
    ex = [math.exp(max(-88.0, min(88.0, x[i] - mx))) for i in range(n)]
    sm = sum(ex)
    for i in range(n):
        out[i] = f32_round(ex[i] / sm)

def op_gqa(q, kc, vc, o, att, layer, pos, max_ctx, n_h, n_kv, hd):
    kv_dim = n_kv * hd
    grp = n_h // n_kv
    inv_sqrt = 1.0 / math.sqrt(float(hd))
    lbase = layer * max_ctx * kv_dim
    for h in range(n_h):
        kvh = h // grp
        qb = h * hd
        mx = -1e30
        for t in range(pos + 1):
            kb = lbase + t * kv_dim + kvh * hd
            dot = 0.0
            for i in range(hd):
                dot += q[qb + i] * kc[kb + i]
            sc = dot * inv_sqrt
            att[t] = sc
            if sc > mx: mx = sc
        sm = 0.0
        for t in range(pos + 1):
            e = math.exp(max(-88.0, min(88.0, att[t] - mx)))
            att[t] = e; sm += e
        inv = 1.0 / sm
        ob = h * hd
        for i in range(hd): o[ob + i] = 0.0
        for t in range(pos + 1):
            w = att[t] * inv
            vb = lbase + t * kv_dim + kvh * hd
            for i in range(hd):
                o[ob + i] = f32_round(o[ob + i] + w * vc[vb + i])

def op_silu_mul(gate, up, n):
    for i in range(n):
        g = gate[i]
        gate[i] = f32_round((g / (1.0 + math.exp(-max(-88.0, min(88.0, g))))) * up[i])

def op_add_f(a, b, n):
    for i in range(n):
        a[i] = f32_round(a[i] + b[i])

def op_argmax_f(x, n):
    bi, bv = 0, x[0]
    for i in range(1, n):
        if x[i] > bv:
            bv = x[i]; bi = i
    return bi
