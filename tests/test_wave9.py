import math
import os
import struct
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN = os.path.join(ROOT, "native", "jytron")
sys.path.insert(0, os.path.join(ROOT, "jytron-pack-b", "arac"))
sys.path.insert(0, os.path.join(ROOT, "tests"))

from run_arm64_emu import LinuxAArch64Emu

IQ4NL = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113]


def f32_to_f16_u16(val: float) -> int:
    return struct.unpack("<H", struct.pack("<e", val))[0]


def f16_u16_to_f32(h: int) -> float:
    return struct.unpack("<e", struct.pack("<H", h & 0xFFFF))[0]


def s8(b: int) -> int:
    b &= 0xFF
    return b - 256 if b >= 128 else b


def pack_q4_0_row(seed: int, cols: int) -> bytes:
    assert cols % 32 == 0
    out = bytearray()
    for b in range(cols // 32):
        d = f16_u16_to_f32(f32_to_f16_u16(0.03 + ((seed + b * 3) % 7) * 0.005))
        out += struct.pack("<e", d)
        for j in range(16):
            q0 = (seed * 7 + b * 11 + j * 3) & 15
            q1 = (seed * 5 + b * 13 + j * 5 + 1) & 15
            out.append(q0 | (q1 << 4))
    return bytes(out)


def deq_q4_0_row(raw: bytes, cols: int):
    vals = []
    for b in range(cols // 32):
        off = b * 18
        d = struct.unpack_from("<e", raw, off)[0]
        lo = [d * ((raw[off + 2 + j] & 15) - 8) for j in range(16)]
        hi = [d * ((raw[off + 2 + j] >> 4) - 8) for j in range(16)]
        vals.extend(lo)
        vals.extend(hi)
    return vals


def pack_q2_k_row(seed: int, cols: int) -> bytes:
    assert cols % 256 == 0
    out = bytearray()
    for b in range(cols // 256):
        scales = bytes([((seed * 3 + b + i * 5) & 15) | ((((seed + b * 2 + i * 3) & 15)) << 4) for i in range(16)])
        qs = bytes([(seed * 7 + b * 11 + i * 13) & 0xFF for i in range(64)])
        d = f32_to_f16_u16(0.015 + ((seed + b) % 5) * 0.004)
        dmin = f32_to_f16_u16(0.01 + ((seed + b * 2) % 5) * 0.003)
        out += scales + qs + struct.pack("<HH", d, dmin)
    return bytes(out)


def deq_q2_k_row(raw: bytes, cols: int):
    vals = []
    for b in range(cols // 256):
        off = b * 84
        d = f16_u16_to_f32(struct.unpack_from("<H", raw, off + 80)[0])
        dmin = f16_u16_to_f32(struct.unpack_from("<H", raw, off + 82)[0])
        isb = 0
        for n in range(0, 256, 128):
            qp = off + 16 + (n // 4)
            for sh in (0, 2, 4, 6):
                sc = raw[off + isb]
                isb += 1
                dl = d * (sc & 15)
                ml = dmin * (sc >> 4)
                for l in range(16):
                    vals.append(dl * ((raw[qp + l] >> sh) & 3) - ml)
                sc = raw[off + isb]
                isb += 1
                dl = d * (sc & 15)
                ml = dmin * (sc >> 4)
                for l in range(16):
                    vals.append(dl * ((raw[qp + 16 + l] >> sh) & 3) - ml)
    return vals


def pack_q3_k_row(seed: int, cols: int) -> bytes:
    assert cols % 256 == 0
    out = bytearray()
    for b in range(cols // 256):
        hmask = bytes([(seed * 17 + b * 23 + i * 29) & 0xFF for i in range(32)])
        qs = bytes([(seed * 13 + b * 19 + i * 7) & 0xFF for i in range(64)])
        sc = bytes([(seed * 5 + b * 3 + i * 11) & 0xFF for i in range(12)])
        d = f32_to_f16_u16(0.02 + ((seed + b) % 4) * 0.005)
        out += hmask + qs + sc + struct.pack("<H", d)
    return bytes(out)


def deq_q3_k_row(raw: bytes, cols: int):
    vals = []
    km1, km2 = 0x03030303, 0x0F0F0F0F
    for b in range(cols // 256):
        off = b * 110
        a0, a1, a2 = struct.unpack_from("<III", raw, off + 96)
        tmp = a2
        aux0 = (a0 & km2) | (((tmp >> 0) & km1) << 4)
        aux1 = (a1 & km2) | (((tmp >> 2) & km1) << 4)
        aux2 = ((a0 >> 4) & km2) | (((tmp >> 4) & km1) << 4)
        aux3 = ((a1 >> 4) & km2) | (((tmp >> 6) & km1) << 4)
        sbytes = struct.pack("<IIII", aux0, aux1, aux2, aux3)
        scales = [s8(x) - 32 for x in sbytes]
        d = f16_u16_to_f32(struct.unpack_from("<H", raw, off + 108)[0])
        isb = 0
        mm = 1
        for n in range(0, 256, 128):
            qp = off + 32 + (n // 4)
            for sh in (0, 2, 4, 6):
                dl = d * scales[isb]
                isb += 1
                for l in range(16):
                    q = (raw[qp + l] >> sh) & 3
                    if (raw[off + l] & mm) == 0:
                        q -= 4
                    vals.append(dl * q)
                dl = d * scales[isb]
                isb += 1
                for l in range(16):
                    q = (raw[qp + 16 + l] >> sh) & 3
                    if (raw[off + 16 + l] & mm) == 0:
                        q -= 4
                    vals.append(dl * q)
                mm <<= 1
    return vals


def pack_iq4_xs_row(seed: int, cols: int) -> bytes:
    assert cols % 256 == 0
    out = bytearray()
    for b in range(cols // 256):
        d = f32_to_f16_u16(0.008 + ((seed + b) % 5) * 0.002)
        sch = (seed * 3 + b * 7) & 0xFFFF
        scl = bytes([(seed * 11 + b * 5 + i * 13) & 0xFF for i in range(4)])
        qs = bytes([(seed * 17 + b * 23 + i * 19) & 0xFF for i in range(128)])
        out += struct.pack("<HH", d, sch) + scl + qs
    return bytes(out)


def deq_iq4_xs_row(raw: bytes, cols: int):
    vals = []
    for b in range(cols // 256):
        off = b * 136
        d = f16_u16_to_f32(struct.unpack_from("<H", raw, off)[0])
        sch = struct.unpack_from("<H", raw, off + 2)[0]
        for ib in range(8):
            ls = ((raw[off + 4 + ib // 2] >> (4 * (ib & 1))) & 15) | (((sch >> (2 * ib)) & 3) << 4)
            dl = d * (ls - 32)
            qp = off + 8 + ib * 16
            lo = [dl * IQ4NL[raw[qp + j] & 15] for j in range(16)]
            hi = [dl * IQ4NL[raw[qp + j] >> 4] for j in range(16)]
            vals.extend(lo)
            vals.extend(hi)
    return vals


def pack_iq4_nl_row(seed: int, cols: int) -> bytes:
    assert cols % 32 == 0
    out = bytearray()
    for b in range(cols // 32):
        d = f32_to_f16_u16(0.012 + ((seed + b * 3) % 7) * 0.003)
        out += struct.pack("<H", d)
        for j in range(16):
            q0 = (seed * 7 + b * 11 + j * 3) & 15
            q1 = (seed * 5 + b * 13 + j * 5 + 2) & 15
            out.append(q0 | (q1 << 4))
    return bytes(out)


def deq_iq4_nl_row(raw: bytes, cols: int):
    vals = []
    for b in range(cols // 32):
        off = b * 18
        d = f16_u16_to_f32(struct.unpack_from("<H", raw, off)[0])
        lo = [d * IQ4NL[raw[off + 2 + j] & 15] for j in range(16)]
        hi = [d * IQ4NL[raw[off + 2 + j] >> 4] for j in range(16)]
        vals.extend(lo)
        vals.extend(hi)
    return vals


def pack_q4_1_row(seed: int, cols: int) -> bytes:
    assert cols % 32 == 0
    out = bytearray()
    for b in range(cols // 32):
        d = f32_to_f16_u16(0.025 + ((seed + b * 3) % 7) * 0.004)
        m = f32_to_f16_u16(-0.18 + ((seed + b) % 5) * 0.03)
        out += struct.pack("<HH", d, m)
        for j in range(16):
            q0 = (seed * 9 + b * 7 + j * 5) & 15
            q1 = (seed * 3 + b * 11 + j * 7 + 1) & 15
            out.append(q0 | (q1 << 4))
    return bytes(out)


def deq_q4_1_row(raw: bytes, cols: int):
    vals = []
    for b in range(cols // 32):
        off = b * 20
        d = f16_u16_to_f32(struct.unpack_from("<H", raw, off)[0])
        m = f16_u16_to_f32(struct.unpack_from("<H", raw, off + 2)[0])
        lo = [d * (raw[off + 4 + j] & 15) + m for j in range(16)]
        hi = [d * (raw[off + 4 + j] >> 4) + m for j in range(16)]
        vals.extend(lo)
        vals.extend(hi)
    return vals


def pack_q5_1_row(seed: int, cols: int) -> bytes:
    assert cols % 32 == 0
    out = bytearray()
    for b in range(cols // 32):
        d = f32_to_f16_u16(0.015 + ((seed + b * 2) % 6) * 0.003)
        m = f32_to_f16_u16(-0.22 + ((seed + b * 3) % 7) * 0.04)
        qh = ((seed * 0x9E3779B1) ^ (b * 0x85EBCA6B)) & 0xFFFFFFFF
        out += struct.pack("<HHI", d, m, qh)
        for j in range(16):
            q0 = (seed * 11 + b * 5 + j * 3) & 15
            q1 = (seed * 7 + b * 13 + j * 5 + 3) & 15
            out.append(q0 | (q1 << 4))
    return bytes(out)


def deq_q5_1_row(raw: bytes, cols: int):
    vals = []
    for b in range(cols // 32):
        off = b * 24
        d = f16_u16_to_f32(struct.unpack_from("<H", raw, off)[0])
        m = f16_u16_to_f32(struct.unpack_from("<H", raw, off + 2)[0])
        qh = struct.unpack_from("<I", raw, off + 4)[0]
        lo = [d * ((raw[off + 8 + j] & 15) | (((qh >> j) & 1) << 4)) + m for j in range(16)]
        hi = [d * ((raw[off + 8 + j] >> 4) | (((qh >> (j + 16)) & 1) << 4)) + m for j in range(16)]
        vals.extend(lo)
        vals.extend(hi)
    return vals


def pack_q5_k_row(seed: int, cols: int) -> bytes:
    assert cols % 256 == 0
    out = bytearray()
    for b in range(cols // 256):
        d = f32_to_f16_u16(0.006 + ((seed + b) % 5) * 0.002)
        dmin = f32_to_f16_u16(0.005 + ((seed + b * 2) % 4) * 0.002)
        scales = bytes([(seed * 13 + b * 7 + i * 19) & 0xFF for i in range(12)])
        qh = bytes([(seed * 23 + b * 11 + i * 17) & 0xFF for i in range(32)])
        ql = bytes([(seed * 7 + b * 19 + i * 29) & 0xFF for i in range(128)])
        out += struct.pack("<HH", d, dmin) + scales + qh + ql
    return bytes(out)


def deq_q5_k_row(raw: bytes, cols: int):
    vals = []
    for b in range(cols // 256):
        off = b * 176
        d = f16_u16_to_f32(struct.unpack_from("<H", raw, off)[0])
        dmin = f16_u16_to_f32(struct.unpack_from("<H", raw, off + 2)[0])
        sc = raw[off + 4:off + 16]
        qh = raw[off + 16:off + 48]
        ql_base = off + 48
        u1, u2 = 1, 2
        isb = 0
        for j in range(0, 256, 64):
            if isb < 4:
                s1, m1 = sc[isb] & 63, sc[isb + 4] & 63
                s2, m2 = sc[isb + 1] & 63, sc[isb + 5] & 63
            else:
                s1 = (sc[isb + 4] & 0xF) | ((sc[isb - 4] >> 6) << 4)
                m1 = (sc[isb + 4] >> 4) | ((sc[isb] >> 6) << 4)
                s2 = (sc[isb + 5] & 0xF) | ((sc[isb - 3] >> 6) << 4)
                m2 = (sc[isb + 5] >> 4) | ((sc[isb + 1] >> 6) << 4)
            d1, mn1 = d * s1, dmin * m1
            d2, mn2 = d * s2, dmin * m2
            ql = raw[ql_base + (j // 2):ql_base + (j // 2) + 32]
            for l in range(32):
                q0 = (ql[l] & 0xF) + (16 if (qh[l] & u1) else 0)
                vals.append(d1 * q0 - mn1)
            for l in range(32):
                q1 = (ql[l] >> 4) + (16 if (qh[l] & u2) else 0)
                vals.append(d2 * q1 - mn2)
            isb += 2
            u1 <<= 2
            u2 <<= 2
    return vals


def pack_f32_row(vals) -> bytes:
    return struct.pack(f"<{len(vals)}f", *vals)


def pack_f16_row(vals) -> bytes:
    return struct.pack(f"<{len(vals)}e", *vals)


def gguf_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def write_gguf_v3(path: str, kvs: list, tensors: list, align: int = 32):
    """tensors: list of (name, dims_list, ttype, raw_bytes)."""
    kv_buf = bytearray()
    for k, vt, vbytes in kvs:
        kv_buf += gguf_str(k) + struct.pack("<I", vt) + vbytes

    data_buf = bytearray()
    tinfo_buf = bytearray()
    for name, dims, ttype, raw in tensors:
        pad = (-len(data_buf)) % align
        if pad:
            data_buf += b"\x00" * pad
        toff = len(data_buf)
        data_buf += raw
        tinfo_buf += gguf_str(name) + struct.pack("<I", len(dims))
        for dv in dims:
            tinfo_buf += struct.pack("<Q", dv)
        tinfo_buf += struct.pack("<IQ", ttype, toff)

    hdr = struct.pack("<IIQQ", 0x46554747, 3, len(tensors), len(kvs))
    pre = hdr + kv_buf + tinfo_buf
    pad = (-len(pre)) % align
    with open(path, "wb") as f:
        f.write(pre + b"\x00" * pad + data_buf)


def rmsnorm(x, w, eps=1e-5):
    ss = sum(v * v for v in x)
    inv = 1.0 / math.sqrt(ss / len(x) + eps)
    return [x[i] * inv * w[i] for i in range(len(x))]


def silu(x):
    return x / (1.0 + math.exp(-x))


def matvec(rows_f, x):
    return [sum(row[j] * x[j] for j in range(len(x))) for row in rows_f]


def softmax(xs):
    mx = max(xs)
    es = [math.exp(v - mx) for v in xs]
    s = sum(es)
    return [v / s for v in es]


def rope_neox(vec, hd, pos, base=10000.0):
    out = list(vec)
    half = hd // 2
    for h in range(len(vec) // hd):
        o = h * hd
        for i in range(half):
            ang = pos * (base ** (-2.0 * i / hd))
            c, s = math.cos(ang), math.sin(ang)
            x0, x1 = out[o + i], out[o + i + half]
            out[o + i] = x0 * c - x1 * s
            out[o + i + half] = x0 * s + x1 * c
    return out


class Wave9Tests(unittest.TestCase):
    def _run_vm(self, src_path, args=()):
        r = subprocess.run([BIN, src_path, *args], capture_output=True, text=True, timeout=180)
        self.assertEqual(r.returncode, 0, f"VM failed:\n{r.stderr}\n{r.stdout}")
        return r.stdout

    def _build_elf(self, src_path, elf_path):
        r = subprocess.run([BIN, "build", src_path, "-o", elf_path], capture_output=True, text=True, timeout=120)
        self.assertEqual(r.returncode, 0, f"build failed:\n{r.stderr}\n{r.stdout}")

    def _run_emu(self, elf_path, argv, hwcap=0, forbid_sdot=False):
        emu = LinuxAArch64Emu(elf_path, argv=argv)
        emu.set_auxv_hwcap(hwcap, forbid_sdot=forbid_sdot)
        rc = emu.run()
        self.assertEqual(rc, 0, f"emu exit={rc}, stdout={emu.stdout!r}")
        return emu.stdout.decode("utf-8", errors="replace")

    def test_w9_quant_kernels_q4_0_q2_k_q3_k_iq4_xs_vm_and_aot(self):
        """Verify all 4 new Wave 9.1 quant matvec kernels across Python ref, VM, ARMv8.0, and SDOT.4s."""
        rows, cols = 4, 512
        x = [math.sin(i * 0.13) * 0.9 for i in range(cols)]
        x[0] = 3.5
        x[1] = -3.5
        cases = [
            ("q4_0_matvec_mmap", pack_q4_0_row, deq_q4_0_row, 0.006),
            ("q2_k_matvec_mmap", pack_q2_k_row, deq_q2_k_row, 0.008),
            ("q3_k_matvec_mmap", pack_q3_k_row, deq_q3_k_row, 0.008),
            ("iq4_xs_matvec_mmap", pack_iq4_xs_row, deq_iq4_xs_row, 0.008),
        ]
        with tempfile.TemporaryDirectory() as td:
            for qual, tol_rel in (("lossless", 1e-4), ("fast", 0.01)):
                for fn_name, packer, deq, _ in cases:
                    wbytes = b"".join(packer(r + 1, cols) for r in range(rows))
                    wpath = os.path.join(td, f"{fn_name}_{qual}.bin")
                    with open(wpath, "wb") as f:
                        f.write(wbytes)
                    rb = len(wbytes) // rows
                    ref = [sum(deq(wbytes[r * rb:(r + 1) * rb], cols)[j] * x[j] for j in range(cols)) for r in range(rows)]
                    norm_x = math.sqrt(sum(v * v for v in x))
                    row_norms = [math.sqrt(sum(v * v for v in deq(wbytes[r * rb:(r + 1) * rb], cols))) for r in range(rows)]
                    src = os.path.join(td, f"{fn_name}_{qual}.jy")
                    elf = os.path.join(td, f"{fn_name}_{qual}.elf")
                    x_init = "\n".join(f"x[{i}] = {x[i]:.10f}" for i in range(cols))
                    with open(src, "w") as f:
                        f.write(f'''quality("{qual}")
pack8 p[256]
array m[4]
f32 x[{cols}]
f32 y[{rows}]
{x_init}
pl = argv(p, 1)
rc = file_mmap_open(p, m, pl)
print(rc)
mrc = {fn_name}(y, m, x, 0, {rows}, {cols}, 2)
print(mrc)
r = 0
while r < {rows}
  print(y[r])
  r = r + 1
end
rc = file_mmap_close(m)
''')
                    vm_out = [float(l) for l in self._run_vm(src, [wpath]).strip().splitlines()]
                    self._build_elf(src, elf)
                    v8_out = [float(l) for l in self._run_emu(elf, [elf, wpath], hwcap=0, forbid_sdot=True).strip().splitlines()]
                    sd_out = [float(l) for l in self._run_emu(elf, [elf, wpath], hwcap=(1 << 20), forbid_sdot=False).strip().splitlines()]
                    self.assertEqual(v8_out, sd_out, f"{fn_name} ({qual}) v8 != sdot")
                    self.assertEqual(int(vm_out[0]), 0)
                    self.assertEqual(int(vm_out[1]), rows)
                    for r in range(rows):
                        got_vm = vm_out[2 + r]
                        got_aot = v8_out[2 + r]
                        self.assertAlmostEqual(got_vm, ref[r], delta=max(1e-4, abs(ref[r]) * 1e-4), msg=f"{fn_name} VM r={r}")
                        tol = max(1e-4, abs(ref[r]) * 1e-4) if qual == "lossless" else max(1e-4, row_norms[r] * norm_x * 0.01)
                        self.assertAlmostEqual(got_aot, ref[r], delta=tol, msg=f"{fn_name} AOT({qual}) r={r}")

    def test_w9_moe_gguf_reference_parity_vm_and_aot(self):
        """Synthetic sparse top-2 MoE GGUF-v3 with Q4_0/Q2_K/Q3_K/IQ4_XS experts matches Python float64 ref."""
        d, ffn_e, nh, nkv, nl, vocab = 256, 256, 4, 2, 1, 16
        n_exp, k_use = 4, 2
        hd = d // nh
        kv_dim = nkv * hd
        # Deterministic tensors
        emb_raw = b"".join(pack_q4_0_row(10 + v, d) for v in range(vocab))
        emb_f = [deq_q4_0_row(emb_raw[v * (d // 32 * 18):(v + 1) * (d // 32 * 18)], d) for v in range(vocab)]
        onorm = [0.9 + 0.01 * (i % 13) for i in range(d)]
        anorm = [0.85 + 0.02 * (i % 11) for i in range(d)]
        fnorm = [0.95 + 0.01 * (i % 7) for i in range(d)]
        wq_raw = b"".join(pack_q4_0_row(30 + r, d) for r in range(d))
        wk_raw = b"".join(pack_q4_0_row(40 + r, d) for r in range(kv_dim))
        wv_raw = b"".join(pack_q4_0_row(50 + r, d) for r in range(kv_dim))
        wo_raw = b"".join(pack_q4_0_row(60 + r, d) for r in range(d))
        # Router [n_exp, d] F16
        router_f = [[math.sin((e + 1) * 0.7 + j * 0.05) * 0.4 for j in range(d)] for e in range(n_exp)]
        router_raw = b"".join(pack_f16_row(row) for row in router_f)
        router_fq = [[f16_u16_to_f32(f32_to_f16_u16(v)) for v in row] for row in router_f]
        # Experts: gate=Q2_K, up=Q3_K, down=IQ4_XS!
        gate_exps_raw = b"".join(pack_q2_k_row(100 + e * 7 + r, d) for e in range(n_exp) for r in range(ffn_e))
        up_exps_raw = b"".join(pack_q3_k_row(200 + e * 7 + r, d) for e in range(n_exp) for r in range(ffn_e))
        down_exps_raw = b"".join(pack_iq4_xs_row(300 + e * 7 + r, ffn_e) for e in range(n_exp) for r in range(d))
        # Python ref forward token=3, pos=0
        x = list(emb_f[3])
        xb = rmsnorm(x, anorm)
        rb_q4 = (d // 32) * 18
        wq_f = [deq_q4_0_row(wq_raw[r * rb_q4:(r + 1) * rb_q4], d) for r in range(d)]
        wk_f = [deq_q4_0_row(wk_raw[r * rb_q4:(r + 1) * rb_q4], d) for r in range(kv_dim)]
        wv_f = [deq_q4_0_row(wv_raw[r * rb_q4:(r + 1) * rb_q4], d) for r in range(kv_dim)]
        wo_f = [deq_q4_0_row(wo_raw[r * rb_q4:(r + 1) * rb_q4], d) for r in range(d)]
        q = rope_neox(matvec(wq_f, xb), hd, 0)
        k = rope_neox(matvec(wk_f, xb), hd, 0)
        v = matvec(wv_f, xb)
        # pos=0 -> attention output = v repeated per GQA group
        att = []
        grp = nh // nkv
        for h in range(nh):
            kh = h // grp
            att.extend(v[kh * hd:(kh + 1) * hd])
        ao = matvec(wo_f, att)
        x = [x[i] + ao[i] for i in range(d)]
        xb = rmsnorm(x, fnorm)
        r_probs = softmax(matvec(router_fq, xb))
        top_e = sorted(range(n_exp), key=lambda e: -r_probs[e])[:k_use]
        wsum = sum(r_probs[e] for e in top_e)
        top_w = [r_probs[e] / wsum for e in top_e]
        moe_acc = [0.0] * d
        rb_g = (d // 256) * 84
        rb_u = (d // 256) * 110
        rb_d = (ffn_e // 256) * 136
        for ei, ew in zip(top_e, top_w):
            g_off = ei * ffn_e * rb_g
            u_off = ei * ffn_e * rb_u
            d_off = ei * d * rb_d
            gf = [deq_q2_k_row(gate_exps_raw[g_off + r * rb_g:g_off + (r + 1) * rb_g], d) for r in range(ffn_e)]
            uf = [deq_q3_k_row(up_exps_raw[u_off + r * rb_u:u_off + (r + 1) * rb_u], d) for r in range(ffn_e)]
            df = [deq_iq4_xs_row(down_exps_raw[d_off + r * rb_d:d_off + (r + 1) * rb_d], ffn_e) for r in range(d)]
            h_g = matvec(gf, xb)
            h_u = matvec(uf, xb)
            hid = [silu(h_g[i]) * h_u[i] for i in range(ffn_e)]
            dout = matvec(df, hid)
            for i in range(d):
                moe_acc[i] += ew * dout[i]
        x = [x[i] + moe_acc[i] for i in range(d)]
        xb = rmsnorm(x, onorm)
        logits = matvec(emb_f, xb)
        ref_top5 = sorted(range(vocab), key=lambda i: -logits[i])[:5]

        kvs = [
            ("general.alignment", 4, struct.pack("<I", 32)),
            ("llama.embedding_length", 4, struct.pack("<I", d)),
            ("llama.feed_forward_length", 4, struct.pack("<I", ffn_e)),
            ("llama.attention.head_count", 4, struct.pack("<I", nh)),
            ("llama.attention.head_count_kv", 4, struct.pack("<I", nkv)),
            ("llama.block_count", 4, struct.pack("<I", nl)),
            ("llama.context_length", 4, struct.pack("<I", 512)),
            ("llama.expert_count", 4, struct.pack("<I", n_exp)),
            ("llama.expert_used_count", 4, struct.pack("<I", k_use)),
        ]
        tensors = [
            ("token_embd.weight", [d, vocab], 2, emb_raw),
            ("output_norm.weight", [d], 0, pack_f32_row(onorm)),
            ("blk.0.attn_norm.weight", [d], 0, pack_f32_row(anorm)),
            ("blk.0.ffn_norm.weight", [d], 0, pack_f32_row(fnorm)),
            ("blk.0.attn_q.weight", [d, d], 2, wq_raw),
            ("blk.0.attn_k.weight", [d, kv_dim], 2, wk_raw),
            ("blk.0.attn_v.weight", [d, kv_dim], 2, wv_raw),
            ("blk.0.attn_output.weight", [d, d], 2, wo_raw),
            ("blk.0.ffn_gate_inp.weight", [d, n_exp], 1, router_raw),
            ("blk.0.ffn_gate_exps.weight", [d, ffn_e, n_exp], 10, gate_exps_raw),
            ("blk.0.ffn_up_exps.weight", [d, ffn_e, n_exp], 11, up_exps_raw),
            ("blk.0.ffn_down_exps.weight", [ffn_e, d, n_exp], 23, down_exps_raw),
        ]
        with tempfile.TemporaryDirectory() as td:
            gp = os.path.join(td, "moe_mix.gguf")
            write_gguf_v3(gp, kvs, tensors)
            src = os.path.join(td, "run_moe.jy")
            elf = os.path.join(td, "run_moe.elf")
            with open(src, "w") as f:
                f.write('''quality("lossless")
include "''' + os.path.join(ROOT, "lib", "transformer_stream.jy").replace("\\", "/") + '''"
pl = argv(ts_path, 1)
rc = ts_open_gguf(pl)
print(rc)
print(ts_st[32])
print(ts_st[33])
ts_st[24] = 2
ts_st[23] = 1
nxt = ts_forward_token(3, 0, 0)
print(nxt)
print(ts_top_id[0])
print(ts_top_id[1])
print(ts_top_id[2])
print(ts_top_val[0])
print(ts_top_val[1])
tmp = ts_close()
''')
            vm_lines = [float(x) for x in self._run_vm(src, [gp]).strip().splitlines()]
            self._build_elf(src, elf)
            v8_lines = [float(x) for x in self._run_emu(elf, [elf, gp], hwcap=0, forbid_sdot=True).strip().splitlines()]
            sd_lines = [float(x) for x in self._run_emu(elf, [elf, gp], hwcap=(1 << 20), forbid_sdot=False).strip().splitlines()]
            self.assertEqual(int(vm_lines[0]), 0)
            self.assertEqual(int(vm_lines[1]), n_exp)
            self.assertEqual(int(vm_lines[2]), k_use)
            self.assertEqual(int(vm_lines[3]), ref_top5[0])
            self.assertEqual(int(v8_lines[3]), ref_top5[0])
            self.assertEqual(int(sd_lines[3]), ref_top5[0])
            self.assertEqual(int(v8_lines[4]), ref_top5[0])
            self.assertEqual(int(v8_lines[5]), ref_top5[1])
            self.assertAlmostEqual(v8_lines[7], logits[ref_top5[0]], delta=max(1e-3, abs(logits[ref_top5[0]]) * 1e-3))
            self.assertEqual(v8_lines[7], sd_lines[7])

    def test_w9_prefill_batch_kv_int8_window_and_vocab_chat_cli(self):
        """Test batched prefill parity, INT8 KV cache, sliding window past max_seq, >256 ctx, vocab, sampling, and CLI."""
        d, ffn, nh, nkv, nl, vocab = 64, 64, 2, 1, 2, 24
        kv_dim = (d * nkv) // nh
        tokens = [
            "<bos>", "<eos>", "hello", "Ġworld", "Ċ", "▁hi", "User:", "ĠAssistant:",
            "a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k", "l", " ", ":", "o", "!"
        ]
        assert len(tokens) == vocab
        tok_arr = struct.pack("<IQ", 8, vocab) + b"".join(gguf_str(t) for t in tokens)
        kvs = [
            ("general.alignment", 4, struct.pack("<I", 32)),
            ("llama.embedding_length", 4, struct.pack("<I", d)),
            ("llama.feed_forward_length", 4, struct.pack("<I", ffn)),
            ("llama.attention.head_count", 4, struct.pack("<I", nh)),
            ("llama.attention.head_count_kv", 4, struct.pack("<I", nkv)),
            ("llama.block_count", 4, struct.pack("<I", nl)),
            ("llama.context_length", 4, struct.pack("<I", 512)),
            ("tokenizer.ggml.bos_token_id", 4, struct.pack("<I", 0)),
            ("tokenizer.ggml.eos_token_id", 4, struct.pack("<I", 1)),
            ("tokenizer.ggml.add_bos_token", 7, b"\x00"),
            ("tokenizer.ggml.tokens", 9, tok_arr),
        ]

        def mat_f16(rows, cols, seed):
            return b"".join(pack_f16_row([math.sin(seed + r * 0.37 + c * 0.11) * 0.25 for c in range(cols)]) for r in range(rows))

        tensors = [
            ("token_embd.weight", [d, vocab], 1, mat_f16(vocab, d, 0.1)),
            ("output_norm.weight", [d], 0, pack_f32_row([0.9 + 0.01 * i for i in range(d)])),
        ]
        for l in range(nl):
            tensors += [
                (f"blk.{l}.attn_norm.weight", [d], 0, pack_f32_row([0.95 + 0.005 * i for i in range(d)])),
                (f"blk.{l}.ffn_norm.weight", [d], 0, pack_f32_row([0.92 + 0.005 * i for i in range(d)])),
                (f"blk.{l}.attn_q.weight", [d, d], 1, mat_f16(d, d, 1.0 + l)),
                (f"blk.{l}.attn_k.weight", [d, kv_dim], 1, mat_f16(kv_dim, d, 2.0 + l)),
                (f"blk.{l}.attn_v.weight", [d, kv_dim], 1, mat_f16(kv_dim, d, 3.0 + l)),
                (f"blk.{l}.attn_output.weight", [d, d], 1, mat_f16(d, d, 4.0 + l)),
                (f"blk.{l}.ffn_gate.weight", [d, ffn], 1, mat_f16(ffn, d, 5.0 + l)),
                (f"blk.{l}.ffn_up.weight", [d, ffn], 1, mat_f16(ffn, d, 6.0 + l)),
                (f"blk.{l}.ffn_down.weight", [ffn, d], 1, mat_f16(d, ffn, 7.0 + l)),
            ]

        with tempfile.TemporaryDirectory() as td:
            gp = os.path.join(td, "chat_mini.gguf")
            write_gguf_v3(gp, kvs, tensors)
            # 1) Verify batched prefill == sequential forward, INT8 KV parity, sliding window past max_seq, and raised caps
            src = os.path.join(td, "check_w9.jy")
            with open(src, "w") as f:
                f.write('''quality("fast")
include "''' + os.path.join(ROOT, "lib", "transformer_stream.jy").replace("\\", "/") + '''"
pl = argv(ts_path, 1)
rc = ts_open_gguf(pl)
print(rc)
print(ts_st[20])
# Sequential 6 tokens (FP16 KV)
i = 0
while i < 6
  seq_nxt = ts_forward_token(2 + (i % 6), i, 0 - 1)
  i = i + 1
end
print(seq_nxt)
print(ts_top_val[0])
# Batched prefill (batch=3, FP16 KV) must match sequential bit-for-bit!
ts_st[38] = 3
i = 0
while i < 6
  ts_ptoks[i] = 2 + (i % 6)
  i = i + 1
end
bat_nxt = ts_prefill_batch(6, 0)
print(bat_nxt)
print(ts_top_val[0])
# INT8 KV mode (ts_st[30]=1) doubles max_seq cap and stays numerically close
ts_st[30] = 1
ms_i8 = ts_recompute_max_seq()
print(ms_i8)
i8_nxt = ts_prefill_batch(6, 0)
print(i8_nxt)
print(ts_top_val[0])
# Sliding window ring buffer past max_seq (force ms=8, run 18 tokens!)
ts_st[31] = 1
ts_st[20] = 8
w_ok = 0
i = 0
while i < 18
  wn = ts_forward_token(2 + (i % 6), i, 0 - 1)
  if wn >= 0
    w_ok = w_ok + 1
  end
  i = i + 1
end
print(w_ok)
# Encode "hello world" (GPT-2 'Ġworld' + 'hello') and check tokens!
str_put(ts_enc_in, 0, "hello world")
nt = ts_encode_prompt(11, 0)
print(nt)
print(ts_ptoks[0])
print(ts_ptoks[1])
# Verify >64 layers cap rejection cleanly
ts_st[13] = 65
print(ts_forward_token(0, 0, 0 - 1))
# Verify 64 layers cap is accepted in guard check (fails only on missing layer data, not -2)
ts_st[13] = 64
ts_st[9] = 8193
print(ts_forward_token(0, 0, 0 - 1))
tmp = ts_close()
''')
            lines = [float(x) for x in self._run_vm(src, [gp]).strip().splitlines()]
            self.assertEqual(int(lines[0]), 0)
            self.assertEqual(int(lines[1]), 512)  # >256 ctx!
            self.assertEqual(int(lines[2]), int(lines[4]))  # sequential == batched argmax
            self.assertAlmostEqual(lines[3], lines[5], places=4)  # sequential == batched logit
            self.assertEqual(int(lines[6]), 512)
            self.assertAlmostEqual(lines[5], lines[8], delta=0.05)  # FP16 vs INT8 KV close
            self.assertEqual(int(lines[9]), 18)  # 18 tokens on window=8!
            self.assertEqual(int(lines[10]), 2)  # "hello" + "Ġworld"
            self.assertEqual(int(lines[11]), 2)  # tid("hello")
            self.assertEqual(int(lines[12]), 3)  # tid("Ġworld")
            self.assertEqual(int(lines[13]), -2)  # >64 layers rejected
            self.assertEqual(int(lines[14]), -4)  # >8192 d rejected

            # 2) Build examples/jytron_llm.jy -> zero-libc ARM64 ELF and verify Wave 8 positional + Wave 9 CLI flags!
            llm_src = os.path.join(ROOT, "examples", "jytron_llm.jy")
            llm_elf = os.path.join(td, "jytron_llm_w9.elf")
            self._build_elf(llm_src, llm_elf)
            pos_out = self._run_emu(llm_elf, [llm_elf, gp, "1", "0", "2", "2", "2"], hwcap=0, forbid_sdot=True).strip().splitlines()
            self.assertEqual(pos_out[0], "0")
            self.assertEqual(pos_out[6], "512")  # max_seq > 256!

            out_a = self._run_emu(
                llm_elf,
                [llm_elf, gp, "--prompt", "hello world", "--chat", "--tokens", "--temp", "0.9", "--top-k", "8", "--top-p", "0.95", "--seed", "42", "--max-tokens", "5", "--kv-mode", "int8", "--kv-window", "--batch", "4"],
                hwcap=0,
                forbid_sdot=True,
            )
            out_b = self._run_emu(
                llm_elf,
                [llm_elf, gp, "--prompt", "hello world", "--chat", "--tokens", "--temp", "0.9", "--top-k", "8", "--top-p", "0.95", "--seed", "42", "--max-tokens", "5", "--kv-mode", "int8", "--kv-window", "--batch", "4"],
                hwcap=(1 << 20),
                forbid_sdot=False,
            )
            # First lines are prompt token count + IDs + decoded text line
            lines_a = out_a.splitlines()
            lines_b = out_b.splitlines()
            self.assertGreaterEqual(len(lines_a), 12)
            # Deterministic seed reproducibility across ARMv8.0 (caps=2) & SDOT (caps=3)!
            self.assertEqual(lines_a[:7], lines_b[:7])
            self.assertEqual(lines_a[7], "2")
            self.assertEqual(lines_b[7], "3")
            self.assertEqual(lines_a[8:-2], lines_b[8:-2])
            # Diagnostics check: kv_mode=1, kv_win=1
            self.assertEqual(lines_a[-6], "1")
            self.assertEqual(lines_a[-5], "1")

    def test_w9b_quant_kernels_iq4_nl_q4_1_q5_1_q5_k_vm_and_aot(self):
        """Verify modes 11..14 (IQ4_NL, Q4_1, Q5_1, Q5_K) incl. 4-row unroll tails across VM, ARMv8.0, and SDOT.4s."""
        rows, cols = 10, 512
        x = [math.sin(i * 0.17) * 0.8 + math.cos(i * 0.05) * 0.3 for i in range(cols)]
        x[0] = 3.2
        x[1] = -3.1
        cases = [
            ("iq4_nl_matvec_mmap", pack_iq4_nl_row, deq_iq4_nl_row),
            ("q4_1_matvec_mmap", pack_q4_1_row, deq_q4_1_row),
            ("q5_1_matvec_mmap", pack_q5_1_row, deq_q5_1_row),
            ("q5_k_matvec_mmap", pack_q5_k_row, deq_q5_k_row),
        ]
        with tempfile.TemporaryDirectory() as td:
            for qual in ("lossless", "fast"):
                for fn_name, packer, deq in cases:
                    wbytes = b"".join(packer(r + 1, cols) for r in range(rows))
                    wpath = os.path.join(td, f"{fn_name}_{qual}.bin")
                    with open(wpath, "wb") as f:
                        f.write(wbytes)
                    rb = len(wbytes) // rows
                    ref_rows = [deq(wbytes[r * rb:(r + 1) * rb], cols) for r in range(rows)]
                    ref = [sum(ref_rows[r][j] * x[j] for j in range(cols)) for r in range(rows)]
                    norm_x = math.sqrt(sum(v * v for v in x))
                    row_norms = [math.sqrt(sum(v * v for v in ref_rows[r])) for r in range(rows)]
                    src = os.path.join(td, f"{fn_name}_{qual}.jy")
                    elf = os.path.join(td, f"{fn_name}_{qual}.elf")
                    x_init = "\n".join(f"x[{i}] = {x[i]:.10f}" for i in range(cols))
                    with open(src, "w") as f:
                        f.write(f'''quality("{qual}")
pack8 p[256]
array m[4]
f32 x[{cols}]
f32 y[{rows}]
{x_init}
pl = argv(p, 1)
rc = file_mmap_open(p, m, pl)
print(rc)
mrc = {fn_name}(y, m, x, 0, {rows}, {cols}, 2)
print(mrc)
r = 0
while r < {rows}
  print(y[r])
  r = r + 1
end
rc = file_mmap_close(m)
''')
                    vm_out = [float(l) for l in self._run_vm(src, [wpath]).strip().splitlines()]
                    self._build_elf(src, elf)
                    v8_out = [float(l) for l in self._run_emu(elf, [elf, wpath], hwcap=0, forbid_sdot=True).strip().splitlines()]
                    sd_out = [float(l) for l in self._run_emu(elf, [elf, wpath], hwcap=(1 << 20), forbid_sdot=False).strip().splitlines()]
                    self.assertEqual(v8_out, sd_out, f"{fn_name} ({qual}) v8 != sdot")
                    self.assertEqual(int(vm_out[0]), 0)
                    self.assertEqual(int(vm_out[1]), rows)
                    for r in range(rows):
                        got_vm = vm_out[2 + r]
                        got_aot = v8_out[2 + r]
                        self.assertAlmostEqual(got_vm, ref[r], delta=max(1e-3, abs(ref[r]) * 1e-4), msg=f"{fn_name} VM r={r}")
                        tol = max(1e-3, abs(ref[r]) * 1e-4) if qual == "lossless" else max(1e-3, row_norms[r] * norm_x * 0.01)
                        self.assertAlmostEqual(got_aot, ref[r], delta=tol, msg=f"{fn_name} AOT({qual}) r={r}")

    def test_w9b_open_gguf_rejects_unsupported_weight_type(self):
        """ts_open_gguf must fail fast with -11 instead of silently skipping unsupported tensor types."""
        d, ffn, nh, nkv, nl, vocab = 32, 32, 2, 1, 1, 8
        kv_dim = (d * nkv) // nh
        kvs = [
            ("general.alignment", 4, struct.pack("<I", 32)),
            ("llama.embedding_length", 4, struct.pack("<I", d)),
            ("llama.feed_forward_length", 4, struct.pack("<I", ffn)),
            ("llama.attention.head_count", 4, struct.pack("<I", nh)),
            ("llama.attention.head_count_kv", 4, struct.pack("<I", nkv)),
            ("llama.block_count", 4, struct.pack("<I", nl)),
            ("llama.context_length", 4, struct.pack("<I", 64)),
        ]
        # Type 19 (IQ3_XXS) is unsupported — verify both global (token_embd) and layer (attn_q) reject with -11.
        with tempfile.TemporaryDirectory() as td:
            src = os.path.join(td, "chk_bad.jy")
            with open(src, "w") as f:
                f.write('''quality("fast")
include "''' + os.path.join(ROOT, "lib", "transformer_stream.jy").replace("\\", "/") + '''"
pl = argv(ts_path, 1)
rc = ts_open_gguf(pl)
print(rc)
if rc == 0
  tmp = ts_close()
end
''')
            for bad_label, emb_t, q_t in (("embd", 19, 0), ("attn_q", 0, 19), ("output", 0, 0)):
                tensors = [
                    ("token_embd.weight", [d, vocab], emb_t, b"\x00" * (vocab * d * 4)),
                    ("output_norm.weight", [d], 0, pack_f32_row([1.0] * d)),
                    ("blk.0.attn_norm.weight", [d], 0, pack_f32_row([1.0] * d)),
                    ("blk.0.ffn_norm.weight", [d], 0, pack_f32_row([1.0] * d)),
                    ("blk.0.attn_q.weight", [d, d], q_t, b"\x00" * (d * d * 4)),
                    ("blk.0.attn_k.weight", [d, kv_dim], 0, b"\x00" * (kv_dim * d * 4)),
                    ("blk.0.attn_v.weight", [d, kv_dim], 0, b"\x00" * (kv_dim * d * 4)),
                    ("blk.0.attn_output.weight", [d, d], 0, b"\x00" * (d * d * 4)),
                    ("blk.0.ffn_gate.weight", [d, ffn], 0, b"\x00" * (ffn * d * 4)),
                    ("blk.0.ffn_up.weight", [d, ffn], 0, b"\x00" * (ffn * d * 4)),
                    ("blk.0.ffn_down.weight", [ffn, d], 0, b"\x00" * (d * ffn * 4)),
                ]
                if bad_label == "output":
                    tensors.append(("output.weight", [d, vocab], 19, b"\x00" * (vocab * d * 4)))
                gp = os.path.join(td, f"bad_{bad_label}.gguf")
                write_gguf_v3(gp, kvs, tensors)
                out = self._run_vm(src, [gp]).strip()
                self.assertEqual(int(out), -11, f"expected -11 for unsupported {bad_label}, got {out}")

    def test_w9c_decode_tok_bytes_gpt2_newline(self):
        """ts_decode_tok_bytes must decode GPT-2 'Ċ' (UTF-8 0xC4 0x8A) to ASCII LF (10)."""
        d, ffn, nh, nkv, nl, vocab = 32, 32, 2, 1, 1, 4
        kv_dim = (d * nkv) // nh
        toks = ["a", "\u0120b", "\u010a\u010a", "\u2581c"]
        tok_arr = struct.pack("<IQ", 8, len(toks))
        for t in toks:
            tb = t.encode("utf-8")
            tok_arr += struct.pack("<Q", len(tb)) + tb
        kvs = [
            ("general.alignment", 4, struct.pack("<I", 32)),
            ("llama.embedding_length", 4, struct.pack("<I", d)),
            ("llama.feed_forward_length", 4, struct.pack("<I", ffn)),
            ("llama.attention.head_count", 4, struct.pack("<I", nh)),
            ("llama.attention.head_count_kv", 4, struct.pack("<I", nkv)),
            ("llama.block_count", 4, struct.pack("<I", nl)),
            ("llama.context_length", 4, struct.pack("<I", 64)),
            ("tokenizer.ggml.tokens", 9, tok_arr),
        ]
        tensors = [
            ("token_embd.weight", [d, vocab], 0, b"\x00" * (vocab * d * 4)),
            ("output_norm.weight", [d], 0, pack_f32_row([1.0] * d)),
            ("blk.0.attn_norm.weight", [d], 0, pack_f32_row([1.0] * d)),
            ("blk.0.ffn_norm.weight", [d], 0, pack_f32_row([1.0] * d)),
            ("blk.0.attn_q.weight", [d, d], 0, b"\x00" * (d * d * 4)),
            ("blk.0.attn_k.weight", [d, kv_dim], 0, b"\x00" * (kv_dim * d * 4)),
            ("blk.0.attn_v.weight", [d, kv_dim], 0, b"\x00" * (kv_dim * d * 4)),
            ("blk.0.attn_output.weight", [d, d], 0, b"\x00" * (d * d * 4)),
            ("blk.0.ffn_gate.weight", [d, ffn], 0, b"\x00" * (ffn * d * 4)),
            ("blk.0.ffn_up.weight", [d, ffn], 0, b"\x00" * (ffn * d * 4)),
            ("blk.0.ffn_down.weight", [ffn, d], 0, b"\x00" * (d * ffn * 4)),
        ]
        with tempfile.TemporaryDirectory() as td:
            gp = os.path.join(td, "tok_nl.gguf")
            write_gguf_v3(gp, kvs, tensors)
            src = os.path.join(td, "chk_nl.jy")
            with open(src, "w") as f:
                f.write('''quality("fast")
include "''' + os.path.join(ROOT, "lib", "transformer_stream.jy").replace("\\", "/") + '''"
pl = argv(ts_path, 1)
rc = ts_open_gguf(pl)
print(rc)
tid = 0
while tid < 4
  ol = ts_decode_tok_bytes(tid)
  print(ol)
  j = 0
  while j < ol
    print(u8_read(ts_tok_tmp, j))
    j = j + 1
  end
  tid = tid + 1
end
tmp = ts_close()
''')
            nums = [int(x) for x in self._run_vm(src, [gp]).strip().splitlines()]
            self.assertEqual(nums, [0, 1, 97, 2, 32, 98, 2, 10, 10, 2, 32, 99])


if __name__ == "__main__":
    unittest.main()
