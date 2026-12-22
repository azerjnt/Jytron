import os
import random
import struct
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
JY = os.path.join(ROOT, "native", "jytron")
JYC = os.path.join(ROOT, "native", "jytronc")
JYC_SELF = os.path.join(ROOT, "selfhost", "jytronc.jy")
sys.path.insert(0, os.path.join(ROOT, "jytron-pack-b", "arac"))
from arm64_emu import AArch64Emu


def _f32_to_f16(v):
    return struct.unpack("<H", struct.pack("<e", float(v)))[0]


def _f16_to_f32(h):
    return struct.unpack("<e", struct.pack("<H", h))[0]


def _build_w7_blob(rng):
    blob = bytearray(8192)

    q8_rows = []
    for r in range(3):
        off = r * 68
        vals = []
        for b in range(2):
            h = _f32_to_f16(rng.uniform(0.02, 0.2))
            d_f = _f16_to_f32(h)
            struct.pack_into("<H", blob, off + b * 34, h)
            for j in range(32):
                q = rng.randint(-127, 127)
                blob[off + b * 34 + 2 + j] = q & 0xFF
                vals.append(q * d_f)
        q8_rows.append(vals)

    q5_off = 256
    q5_rows = []
    for r in range(3):
        off = q5_off + r * (18 * 22)
        vals = []
        for b in range(18):  # 576 / 32 = 18 (exact SmolLM2-135M dims!)
            h = _f32_to_f16(rng.uniform(0.01, 0.15))
            d_f = _f16_to_f32(h)
            struct.pack_into("<H", blob, off + b * 22, h)
            qh = 0
            rb = [0.0] * 32
            for j in range(16):
                q0 = rng.randint(0, 31)
                q1 = rng.randint(0, 31)
                qh |= ((q0 >> 4) & 1) << j
                qh |= ((q1 >> 4) & 1) << (j + 16)
                blob[off + b * 22 + 6 + j] = (q0 & 15) | ((q1 & 15) << 4)
                rb[j] = (q0 - 16) * d_f
                rb[j + 16] = (q1 - 16) * d_f
            struct.pack_into("<I", blob, off + b * 22 + 2, qh)
            vals.extend(rb)
        q5_rows.append(vals)

    q6_off = 2048
    q6_rows = []
    for r in range(2):
        off = q6_off + r * (6 * 210)
        vals = []
        for b in range(6):  # 1536 / 256 = 6 (exact SmolLM2-135M dims!)
            bp = off + b * 210
            h = _f32_to_f16(rng.uniform(0.005, 0.05))
            d_f = _f16_to_f32(h)
            struct.pack_into("<H", blob, bp + 208, h)
            rb = [0.0] * 256
            for hi in range(2):
                ql = bp + hi * 64
                qh = bp + 128 + hi * 32
                sc = bp + 192 + hi * 8
                for k in range(8):
                    blob[sc + k] = rng.randint(-64, 64) & 0xFF
                for l in range(32):
                    is_b = l // 16
                    q1 = rng.randint(0, 63)
                    q2 = rng.randint(0, 63)
                    q3 = rng.randint(0, 63)
                    q4 = rng.randint(0, 63)
                    blob[ql + l] = (q1 & 15) | ((q3 & 15) << 4)
                    blob[ql + l + 32] = (q2 & 15) | ((q4 & 15) << 4)
                    blob[qh + l] = (
                        ((q1 >> 4) & 3)
                        | (((q2 >> 4) & 3) << 2)
                        | (((q3 >> 4) & 3) << 4)
                        | (((q4 >> 4) & 3) << 6)
                    )
                    def s8(v):
                        return v - 256 if v >= 128 else v
                    base = hi * 128
                    rb[base + l] = d_f * s8(blob[sc + is_b + 0]) * (q1 - 32)
                    rb[base + l + 32] = d_f * s8(blob[sc + is_b + 2]) * (q2 - 32)
                    rb[base + l + 64] = d_f * s8(blob[sc + is_b + 4]) * (q3 - 32)
                    rb[base + l + 96] = d_f * s8(blob[sc + is_b + 6]) * (q4 - 32)
            vals.extend(rb)
        q6_rows.append(vals)

    return bytes(blob), q8_rows, q5_off, q5_rows, q6_off, q6_rows


class TestWave7(unittest.TestCase):
    def test_q5_0_q6_k_q8_addv_vm_aot_and_selfhost_compile(self):
        rng = random.Random(20261222)
        blob, q8_rows, q5_off, q5_rows, q6_off, q6_rows = _build_w7_blob(rng)
        act_i8 = [rng.randint(-120, 120) for _ in range(64)]
        act_sc = [0.25, 0.5]
        x_f = [rng.uniform(-1.0, 1.0) for _ in range(1536)]

        exp_q8 = [
            sum(q8_rows[r][b * 32 + j] * (act_i8[b * 32 + j] * act_sc[b]) for b in range(2) for j in range(32))
            for r in range(3)
        ]
        exp_q5 = [sum(q5_rows[r][i] * x_f[i] for i in range(576)) for r in range(3)]
        exp_q6 = [sum(q6_rows[r][i] * x_f[i] for i in range(1536)) for r in range(2)]

        with tempfile.TemporaryDirectory() as td:
            binp = os.path.join(td, "w7.bin")
            with open(binp, "wb") as f:
                f.write(blob)
            prog = os.path.join(td, "w7.jy")
            lines = [
                "pack8 path[128]",
                "pack8 act8[64]",
                "array meta[4]",
                "f32 sc[2]",
                "f32 x[1536]",
                "f32 o8[3]",
                "f32 o5[3]",
                "f32 o6[2]",
            ]
            for i, ch in enumerate(binp.encode()):
                lines.append(f"path[{i}] = {ch}")
            for i, q in enumerate(act_i8):
                lines.append(f"act8[{i}] = {q}")
            lines += ["sc[0] = 0.25", "sc[1] = 0.5"]
            for i, v in enumerate(x_f):
                lines.append(f"x[{i}] = {v:.7f}")
            lines += [
                f"rc = file_mmap_open(path, meta, {len(binp)})",
                "print(rc)",
                "r8 = q8_0_matvec_mmap(o8, meta, act8, sc, 0, 3, 64, 1)",
                "r5 = q5_0_matvec_mmap(o5, meta, x, 256, 3, 576, 1)",
                "r6 = q6_k_matvec_mmap(o6, meta, x, 2048, 2, 1536, 1)",
                "print(r8)", "print(r5)", "print(r6)",
                "print(o8[0])", "print(o8[1])", "print(o8[2])",
                "print(o5[0])", "print(o5[1])", "print(o5[2])",
                "print(o6[0])", "print(o6[1])",
                "print(file_mmap_close(meta))",
            ]
            with open(prog, "w") as f:
                f.write("\n".join(lines) + "\n")

            # 1) VM reference
            rv = subprocess.run([JY, prog], capture_output=True, text=True, check=True)
            vout = rv.stdout.strip().splitlines()
            self.assertEqual(vout[0], "0")
            self.assertEqual(vout[1:4], ["3", "3", "2"])
            self.assertEqual(vout[-1], "0")
            for i, e in enumerate(exp_q8):
                self.assertAlmostEqual(float(vout[4 + i]), e, places=2)
            for i, e in enumerate(exp_q5):
                self.assertAlmostEqual(float(vout[7 + i]), e, places=2)
            for i, e in enumerate(exp_q6):
                self.assertAlmostEqual(float(vout[10 + i]), e, places=2)

            # 2) C-AOT ARM64 ELF via AArch64Emu
            elf = os.path.join(td, "w7.elf")
            subprocess.run([JYC, prog, "-o", elf], capture_output=True, text=True, check=True)
            emu = AArch64Emu(elf)
            rc = emu.run()
            self.assertEqual(rc, 0)
            aout = emu.stdout.decode("utf-8").strip().splitlines()
            self.assertEqual(aout[0], "0")
            self.assertEqual(aout[1:4], ["3", "3", "2"])
            self.assertEqual(aout[-1], "0")
            for i, e in enumerate(exp_q8):
                self.assertAlmostEqual(float(aout[4 + i]), e, places=2)
            for i, e in enumerate(exp_q5):
                self.assertAlmostEqual(float(aout[7 + i]), e, places=2)
            for i, e in enumerate(exp_q6):
                self.assertAlmostEqual(float(aout[10 + i]), e, places=2)

            # 3) Verify selfhost/jytronc.jy compiles cleanly with native/jytronc AND
            #    verify transformer_stream.jy compiles cleanly with native/jytronc
            s1 = os.path.join(td, "s1.elf")
            subprocess.run([JYC, JYC_SELF, "-o", s1], capture_output=True, text=True, check=True)
            self.assertGreater(os.path.getsize(s1), 200000)

            ts_prog = os.path.join(td, "ts_check.jy")
            ts_elf = os.path.join(td, "ts_check.elf")
            ts_inc = os.path.join(ROOT, "lib", "transformer_stream.jy")
            with open(ts_prog, "w") as f:
                f.write(f'include "{ts_inc}"\nprint(ts_row_bytes(6, 576))\nprint(ts_row_bytes(14, 1536))\n')
            subprocess.run([JYC, ts_prog, "-o", ts_elf], capture_output=True, text=True, check=True)
            emu_ts = AArch64Emu(ts_elf)
            self.assertEqual(emu_ts.run(), 0)
            self.assertEqual(emu_ts.stdout.decode().strip().splitlines(), ["396", "1260"])


if __name__ == "__main__":
    unittest.main()
