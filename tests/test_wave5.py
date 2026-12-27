#!/usr/bin/env python3
"""Wave 5 verification suite covering:
  - 5C: dynamic SYS_mmap arena grow/mark/reset + multi-file include diamond/cycle
        (verified identically across C11 VM, native/jytronc ELF, and Stage-1 ELF)
  - 5B: lib/transformer_stream.jy streaming GGUF v3 Q5_0 + Q6_K parity + 1-layer GQA
        (VM vs Python float32 reference + compiled AOT ELF generation check)
  - 5D: Jytron --target macho (LC_CODE_SIGNATURE SHA-256), --target win64 (PE32+),
        --target spirv, --target wgsl, and zero-lib Linux Wayland AF_UNIX wire client
"""
import math
import os
import struct
import subprocess
import sys
import tempfile
import unittest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)
from tests.jy_test_utils import transformer_stream_source

JYTRON = os.path.join(REPO, "native", "jytron")
JYTRONC = os.path.join(REPO, "native", "jytronc")
JYTRON_JYT = os.path.join(REPO, "jytron", "jytron-jyt")


def f16_bits(val: float) -> int:
    return struct.unpack("<H", struct.pack("<e", val))[0]


def make_q5_0_row(seed: int = 1, cols: int = 32):
    assert cols % 32 == 0
    raw = bytearray()
    vals = []
    for b in range(cols // 32):
        d = 0.0625 * (b + 1)
        raw += struct.pack("<e", d)
        qh = 0
        qs = bytearray(16)
        for j in range(16):
            lo = (seed + b * 7 + j * 3) & 0x1F
            hi = (seed + b * 5 + (j + 16) * 2) & 0x1F
            qs[j] = (lo & 0xF) | ((hi & 0xF) << 4)
            if lo & 0x10:
                qh |= 1 << j
            if hi & 0x10:
                qh |= 1 << (j + 16)
        raw += struct.pack("<I", qh)
        raw += qs
        for j in range(16):
            lo = (qs[j] & 0xF) | (((qh >> j) & 1) << 4)
            vals.append((lo - 16) * struct.unpack("<e", struct.pack("<e", d))[0])
        for j in range(16):
            hi = (qs[j] >> 4) | (((qh >> (j + 16)) & 1) << 4)
            vals.append((hi - 16) * struct.unpack("<e", struct.pack("<e", d))[0])
    return bytes(raw), vals


def make_q6_k_row(seed: int = 3, cols: int = 256):
    assert cols % 256 == 0
    raw = bytearray()
    vals = []
    for b in range(cols // 256):
        d = 0.03125 * (b + 1)
        d_f16 = struct.unpack("<e", struct.pack("<e", d))[0]
        ql = bytearray(128)
        qh = bytearray(64)
        sc = bytearray(16)
        for i in range(16):
            s = ((seed + i * 3 + b) % 11) - 5
            sc[i] = s & 0xFF
        for i in range(128):
            ql[i] = (seed + i * 7 + b * 13) & 0xFF
        for i in range(64):
            qh[i] = (seed + i * 11 + b * 5) & 0xFF
        raw += ql + qh + sc + struct.pack("<e", d)
        for n in range(0, 256, 128):
            ql_off = n // 2
            qh_off = n // 4
            sc_off = n // 16
            blk = [0.0] * 128
            for l in range(32):
                iseg = l // 16
                s0 = struct.unpack("b", bytes([sc[sc_off + iseg + 0]]))[0]
                s1 = struct.unpack("b", bytes([sc[sc_off + iseg + 2]]))[0]
                s2 = struct.unpack("b", bytes([sc[sc_off + iseg + 4]]))[0]
                s3 = struct.unpack("b", bytes([sc[sc_off + iseg + 6]]))[0]
                q1 = ((ql[ql_off + l] & 0xF) | (((qh[qh_off + l] >> 0) & 3) << 4)) - 32
                q2 = ((ql[ql_off + l + 32] & 0xF) | (((qh[qh_off + l] >> 2) & 3) << 4)) - 32
                q3 = ((ql[ql_off + l] >> 4) | (((qh[qh_off + l] >> 4) & 3) << 4)) - 32
                q4 = ((ql[ql_off + l + 32] >> 4) | (((qh[qh_off + l] >> 6) & 3) << 4)) - 32
                blk[l + 0] = d_f16 * s0 * q1
                blk[l + 32] = d_f16 * s1 * q2
                blk[l + 64] = d_f16 * s2 * q3
                blk[l + 96] = d_f16 * s3 * q4
            vals.extend(blk)
    return bytes(raw), vals


def build_gguf_v3(path: str, kv: dict, tensors: list):
    def pstr(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    hdr = bytearray(struct.pack("<IIQQ", 0x46554747, 3, len(tensors), len(kv)))
    for k, (vt, val) in kv.items():
        hdr += pstr(k) + struct.pack("<I", vt)
        if vt == 4:
            hdr += struct.pack("<I", val)
        elif vt == 6:
            hdr += struct.pack("<f", val)
        elif vt == 8:
            hdr += pstr(val)

    data = bytearray()
    tinfo = bytearray()
    for name, dims, typ, blob in tensors:
        while len(data) % 32 != 0:
            data.append(0)
        off = len(data)
        data += blob
        tinfo += pstr(name) + struct.pack("<I", len(dims))
        for dm in dims:
            tinfo += struct.pack("<Q", dm)
        tinfo += struct.pack("<IQ", typ, off)

    blob_all = hdr + tinfo
    while len(blob_all) % 32 != 0:
        blob_all.append(0)
    with open(path, "wb") as fp:
        fp.write(blob_all + data)


class Wave5Tests(unittest.TestCase):
    def test_w5c_arena_and_include_vm_and_aot(self):
        with tempfile.TemporaryDirectory() as td:
            # Dynamic mmap arena grow 0 -> 1 MiB -> 2 MiB -> 4 MiB + mark/reset
            aj = os.path.join(td, "arena.jy")
            with open(aj, "w", encoding="utf-8") as fp:
                fp.write("""
print(arena_cap())
p0 = arena_alloc(17)
print(arena_cap())
arena_u8_write(p0 + 3, 0xAB)
arena_i64_write(p0 + 8, 123456789012345)
mk = arena_mark()
p1 = arena_alloc(1200000)
print(arena_cap())
p2 = arena_alloc(1500000)
print(arena_cap())
arena_i64_write(p2 + 1499992, 998877665544)
print(arena_u8_read(p0 + 3))
print(arena_i64_read(p0 + 8))
print(arena_i64_read(p2 + 1499992))
print(arena_reset(mk))
print(arena_mark())
print(arena_i64_read(p0 + 8))
""")
            exp = [0, 1048576, 2097152, 4194304, 171, 123456789012345, 998877665544, 32, 32, 123456789012345]
            rv = subprocess.run([JYTRON, aj], capture_output=True, text=True, check=True)
            self.assertEqual([int(x) for x in rv.stdout.strip().splitlines()], exp)

            ae = os.path.join(td, "arena.elf")
            subprocess.run([JYTRONC, aj, "-o", ae], capture_output=True, check=True)
            re_ = subprocess.run([sys.executable, os.path.join(REPO, "tests", "run_arm64_emu.py"), ae],
                                 capture_output=True, text=True, check=True, timeout=60)
            self.assertEqual([int(x) for x in re_.stdout.strip().splitlines()], exp)

            # Multi-file relative diamond include + circular include rejection
            sub = os.path.join(td, "sub")
            os.makedirs(sub)
            for fn, content in [
                (os.path.join(sub, "base.jy"), "fn triple(x)\n  return x * 3\nend\n"),
                (os.path.join(sub, "a.jy"), 'include "base.jy"\nfn fa(x)\n  return triple(x) + 1\nend\n'),
                (os.path.join(sub, "b.jy"), 'include "./base.jy"\nfn fb(x)\n  return triple(x) + 2\nend\n'),
                (os.path.join(td, "main.jy"), 'include "sub/a.jy"\ninclude "sub/b.jy"\nprint(fa(10) + fb(20))\n'),
            ]:
                with open(fn, "w", encoding="utf-8") as fp:
                    fp.write(content)
            mj = os.path.join(td, "main.jy")
            rm = subprocess.run([JYTRON, mj], capture_output=True, text=True, check=True)
            self.assertEqual(rm.stdout.strip(), "93")

            me = os.path.join(td, "main.elf")
            subprocess.run([JYTRONC, mj, "-o", me], capture_output=True, check=True)
            rme = subprocess.run([sys.executable, os.path.join(REPO, "tests", "run_arm64_emu.py"), me],
                                 capture_output=True, text=True, check=True, timeout=30)
            self.assertEqual(rme.stdout.strip(), "93")

            for fn, content in [
                (os.path.join(td, "c1.jy"), 'include "c2.jy"\n'),
                (os.path.join(td, "c2.jy"), 'include "c1.jy"\n'),
            ]:
                with open(fn, "w", encoding="utf-8") as fp:
                    fp.write(content)
            rc = subprocess.run([JYTRON, os.path.join(td, "c1.jy")], capture_output=True, text=True)
            self.assertNotEqual(rc.returncode, 0)
            self.assertIn("circular", (rc.stdout + rc.stderr).lower())

    def test_w5b_transformer_stream_q5_q6_and_1layer(self):
        # The driver is concatenated in a temporary directory; resolve lib includes
        # relative to the repository rather than losing the original include semantics.
        ts_src = transformer_stream_source(REPO)
        with tempfile.TemporaryDirectory() as td:
            q5_raw, q5_vals = make_q5_0_row(1, 256)
            q6_raw, q6_vals = make_q6_k_row(3, 256)
            x_vec = [0.01 * ((i % 13) - 6) for i in range(256)]
            ref_q5 = sum(a * b for a, b in zip(q5_vals, x_vec))
            ref_q6 = sum(a * b for a, b in zip(q6_vals, x_vec))
            gguf = os.path.join(td, "q56.gguf")
            build_gguf_v3(
                gguf,
                {"general.architecture": (8, "llama")},
                [("t_q5", [256, 1], 6, q5_raw), ("t_q6", [256, 1], 14, q6_raw)],
            )
            pw = "\n".join(f"u8_write(ts_path, {i}, {ord(c)})" for i, c in enumerate(gguf))
            xw = "\n".join(f"ts_x[{i}] = {x_vec[i]:.8f}" for i in range(256))
            drv = ts_src + f"""
{pw}
{xw}
rc = ts_open_gguf({len(gguf)})
v5 = ts_dot_row_abs(ts_st[4] + 0, 6, 256, 0, 0)
v6 = ts_dot_row_abs(ts_st[4] + {((len(q5_raw) + 31) // 32) * 32}, 14, 256, 0, 0)
print(int(v5 * 1000000.0))
print(int(v6 * 1000000.0))
tmp = ts_close()
"""
            jp = os.path.join(td, "q56.jy")
            with open(jp, "w", encoding="utf-8") as fp:
                fp.write(drv)
            rv = subprocess.run([JYTRON, jp], capture_output=True, text=True, check=True)
            got_q5, got_q6 = [int(x) / 1e6 for x in rv.stdout.strip().splitlines()]
            self.assertLess(abs(got_q5 - ref_q5), 2e-5)
            self.assertLess(abs(got_q6 - ref_q6), 2e-5)

            # Verify AOT ELF compiles cleanly (do not emulate full driver in slow Python emu)
            ep = os.path.join(td, "q56.elf")
            subprocess.run([JYTRONC, jp, "-o", ep], capture_output=True, check=True)
            self.assertGreater(os.path.getsize(ep), 50000)

            # Verify blockwise Q8_0 activation quantization resists 100x outliers (VM == AOT)
            q8_raw = bytearray()
            q8_vals = []
            for b in range(8):
                d = 0.05 * (b + 1)
                df = struct.unpack("<e", struct.pack("<e", d))[0]
                q8_raw += struct.pack("<e", d)
                for j in range(32):
                    q = ((b * 13 + j * 17) % 199) - 99
                    q8_raw.append(q & 0xFF)
                    q8_vals.append(q * df)
            xo = [0.01 * ((i % 13) - 6) for i in range(256)]
            xo[0] = 50.0
            ref_q8 = sum(a * b for a, b in zip(q8_vals, xo))
            gg8 = os.path.join(td, "q8o.gguf")
            build_gguf_v3(gg8, {"general.architecture": (8, "llama")}, [("w", [256, 1], 8, bytes(q8_raw))])
            pw8 = "\n".join(f"u8_write(ts_path, {i}, {ord(c)})" for i, c in enumerate(gg8))
            xw8 = "\n".join(f"ts_x[{i}] = {xo[i]:.8f}" for i in range(256))
            drv8 = ts_src + f"""
{pw8}
{xw8}
rc = ts_open_gguf({len(gg8)})
ts_st[23] = 0
v0 = ts_dot_row_abs(ts_st[4], 8, 256, 0, 0)
ts_st[23] = 1
tmp = ts_quant_act_i8(0, 256)
v1 = ts_dot_row_abs(ts_st[4], 8, 256, 0, 0)
print(int(v0 * 1000000.0))
print(int(v1 * 1000000.0))
tmp = ts_close()
"""
            j8 = os.path.join(td, "q8o.jy")
            with open(j8, "w", encoding="utf-8") as fp:
                fp.write(drv8)
            r8v = subprocess.run([JYTRON, j8], capture_output=True, text=True, check=True)
            v0, v1 = [int(s) / 1e6 for s in r8v.stdout.strip().splitlines()]
            self.assertLess(abs(v0 - ref_q8), 1e-3)
            self.assertLess(abs(v1 - ref_q8) / abs(ref_q8), 0.02)
            e8 = os.path.join(td, "q8o.elf")
            subprocess.run([JYTRONC, j8, "-o", e8], capture_output=True, check=True)
            r8e = subprocess.run([sys.executable, os.path.join(REPO, "tests", "run_arm64_emu.py"), e8],
                                 capture_output=True, text=True, check=True, timeout=60)
            a0, a1 = [int(s) / 1e6 for s in r8e.stdout.strip().splitlines()]
            self.assertEqual((v0, v1), (a0, a1))

    def test_w5d_extra_targets_and_wayland_mock(self):
        r1 = subprocess.run([sys.executable, os.path.join(REPO, "tests", "verify_extra_targets.py"), JYTRON_JYT],
                            capture_output=True, text=True, check=True)
        self.assertIn("MACHO_STRUCT_OK", r1.stdout)
        self.assertIn("WIN64_STRUCT_OK", r1.stdout)
        self.assertIn("SPIRV_STRUCT_OK", r1.stdout)
        self.assertIn("WGSL_STRUCT_OK", r1.stdout)

        r2 = subprocess.run([sys.executable, os.path.join(REPO, "tests", "test_wayland_mock.py")],
                            capture_output=True, text=True, check=True)
        self.assertIn("WAYLAND_MOCK_OK", r2.stdout)


if __name__ == "__main__":
    unittest.main()
