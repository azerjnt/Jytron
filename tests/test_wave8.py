"""Wave 8 verification suite:
- Universal ARMv8.0 vs ARMv8.2+ (SDOT.4s) runtime AT_HWCAP dispatch (zero SIGILL)
- Low-CPU adaptive spin budget (cpu_caps / set_cpu_mode / file_madvise)
- Quality-gated fast Q8-activation NEON kernels for Q8_0, F16, Q4_K, Q5_0, Q6_K
- Lifted transformer_stream.jy: FP16 KV pack8 cache, >4096-row chunked matvec,
  /proc/meminfo RAM probe, universal CLI runner examples/jytron_llm.jy
- Jytron runtime AT_HWCAP guard for dot_s4 (zero SIGILL on ARMv8.0)
"""
from __future__ import annotations

import math
import os
import random
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NATIVE_JY = str(ROOT / "native" / "jytron")
JYTRONC = str(ROOT / "jytron" / "jytron-jyt")
sys.path.insert(0, str(ROOT / "jytron-pack-b" / "arac"))
sys.path.insert(0, str(ROOT / "tests"))

from run_arm64_emu import LinuxAArch64Emu  # type: ignore
from tests.jy_test_utils import transformer_stream_source
import test_wave7 as tw7  # type: ignore


def _run_emu_hwcap(elf_path: str, hwcap: int, forbid_sdot: bool = False) -> tuple[int, str]:
    emu = LinuxAArch64Emu(elf_path)
    emu.set_auxv_hwcap(hwcap, forbid_sdot=forbid_sdot)
    rc = emu.run()
    return rc, emu.stdout.decode("utf-8", errors="replace")


def _build_q4k_row(rng: random.Random, cols: int) -> tuple[bytes, list[float]]:
    nblk = cols // 256
    raw = bytearray()
    ref: list[float] = []
    for _ in range(nblk):
        d = struct.unpack("<e", struct.pack("<e", rng.uniform(0.02, 0.08)))[0]
        dmin = struct.unpack("<e", struct.pack("<e", rng.uniform(0.01, 0.04)))[0]
        scs = [rng.randint(1, 30) for _ in range(8)]
        mns = [rng.randint(0, 20) for _ in range(8)]
        scb = bytearray(12)
        for j in range(4):
            scb[j] = scs[j] & 63
            scb[j + 4] = mns[j] & 63
        for j in range(4, 8):
            scb[j + 4] = (scs[j] & 15) | ((mns[j] & 15) << 4)
            scb[j - 4] |= ((scs[j] >> 4) & 3) << 6
            scb[j] |= ((mns[j] >> 4) & 3) << 6
        qsb = bytearray(rng.randint(0, 255) for _ in range(128))
        raw += struct.pack("<ee", d, dmin) + scb + qsb
        for ch in range(4):
            s1, m1 = scs[2 * ch], mns[2 * ch]
            s2, m2 = scs[2 * ch + 1], mns[2 * ch + 1]
            lo, hi = [], []
            for l in range(32):
                b = qsb[ch * 32 + l]
                lo.append(d * s1 * (b & 15) - dmin * m1)
                hi.append(d * s2 * (b >> 4) - dmin * m2)
            ref += lo + hi
    return bytes(raw), ref


def _quant_x_q8(x: list[float]) -> list[float]:
    out: list[float] = []
    for b in range(0, len(x), 32):
        blk = x[b:b + 32]
        am = max(abs(v) for v in blk)
        if am <= 1e-12:
            out.extend([0.0] * len(blk))
        else:
            sc = am / 127.0
            inv = 127.0 / am
            out.extend(round(v * inv) * sc for v in blk)
    return out


class TestWave8(unittest.TestCase):
    def test_cpu_caps_set_cpu_mode_and_file_madvise_vm_and_aot(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            binp = os.path.join(td, "m.bin")
            Path(binp).write_bytes(bytes(8192))
            pw = "\n".join(f"u8_write(p, {i}, {b})" for i, b in enumerate(binp.encode()))
            src = f"""pack8 p[128]
array meta[4]
{pw}
print(cpu_caps())
print(set_cpu_mode(0))
print(set_cpu_mode(1))
print(set_cpu_mode(2))
print(set_cpu_mode(99))
rc = file_mmap_open(p, meta, {len(binp)})
print(rc)
print(file_madvise(meta, 0, 8192, 0))
print(file_madvise(meta, 0, 8192, 1))
print(file_madvise(meta, 0, 8192, 2))
print(file_madvise(meta, 0, 8192, 3))
print(file_madvise(meta, 0, 8192, 4))
print(file_mmap_close(meta))
"""
            jp = os.path.join(td, "caps.jy")
            ep = os.path.join(td, "caps.elf")
            Path(jp).write_text(src, encoding="utf-8")

            rv = subprocess.run([NATIVE_JY, jp], capture_output=True, text=True, check=True)
            vlines = [int(x) for x in rv.stdout.strip().splitlines()]
            self.assertEqual(vlines[1:], [64, 0, 512, 64, 0, 0, 0, 0, 0, 0, 0])
            self.assertGreaterEqual(vlines[0], 0)

            subprocess.run([NATIVE_JY, "build", jp, "-o", ep], capture_output=True, text=True, check=True)
            rc0, out0 = _run_emu_hwcap(ep, hwcap=0, forbid_sdot=True)
            self.assertEqual(rc0, 0)
            l0 = [int(x) for x in out0.strip().splitlines()]
            self.assertEqual(l0, [2, 64, 0, 512, 64, 0, 0, 0, 0, 0, 0, 0])

            rc1, out1 = _run_emu_hwcap(ep, hwcap=(1 << 20), forbid_sdot=False)
            self.assertEqual(rc1, 0)
            l1 = [int(x) for x in out1.strip().splitlines()]
            self.assertEqual(l1, [3, 64, 0, 512, 64, 0, 0, 0, 0, 0, 0, 0])

    def test_dot_i8_armv80_vs_sdot_bit_exact_and_overflow_safe(self) -> None:
        rng = random.Random(20261223)
        # First 128 elements intentionally force (-128)*(-128)=+16384 repeated to catch int16 overflow!
        a_vals = [-128] * 128 + [rng.randint(-128, 127) for _ in range(19 + 256)]
        b_vals = [-128] * 128 + [rng.randint(-128, 127) for _ in range(19 + 256)]
        n = len(a_vals)
        cap = (n + 15) & ~15
        exp = sum(x * y for x, y in zip(a_vals, b_vals))
        lines = [f"pack8 a[{cap}]", f"pack8 b[{cap}]"]
        lines += [f"a[{i}] = {v}" for i, v in enumerate(a_vals)]
        lines += [f"b[{i}] = {v}" for i, v in enumerate(b_vals)]
        lines += [f"print(dot_i8(a, b, 0, 0, {n}))"]
        lines += [f"print(dot_i8_mt(a, b, 0, 0, {n}, 2))"]
        with tempfile.TemporaryDirectory() as td:
            jp = os.path.join(td, "dot.jy")
            ep = os.path.join(td, "dot.elf")
            Path(jp).write_text("\n".join(lines) + "\n", encoding="utf-8")
            rv = subprocess.run([NATIVE_JY, jp], capture_output=True, text=True, check=True)
            self.assertEqual([int(x) for x in rv.stdout.strip().splitlines()], [exp, exp])

            subprocess.run([NATIVE_JY, "build", jp, "-o", ep], capture_output=True, text=True, check=True)
            rc0, out0 = _run_emu_hwcap(ep, hwcap=0, forbid_sdot=True)
            rc1, out1 = _run_emu_hwcap(ep, hwcap=(1 << 20), forbid_sdot=False)
            self.assertEqual(rc0, 0)
            self.assertEqual(rc1, 0)
            self.assertEqual([int(x) for x in out0.strip().splitlines()], [exp, exp])
            self.assertEqual([int(x) for x in out1.strip().splitlines()], [exp, exp])

    def test_quality_fast_quant_matvecs_armv80_vs_sdot_bit_exact(self) -> None:
        rng = random.Random(20261224)
        blob, q8_rows, q5_off, q5_rows, q6_off, q6_rows = tw7._build_w7_blob(rng)
        # Pad and append F16 (2x64) and Q4_K (2x512)
        f16_off = (len(blob) + 255) & ~255
        blob = blob + bytes(f16_off - len(blob))
        f16_rows = [[struct.unpack("<e", struct.pack("<e", rng.uniform(-1.0, 1.0)))[0] for _ in range(64)] for _ in range(2)]
        f16_raw = b"".join(struct.pack("<64e", *r) for r in f16_rows)
        blob += f16_raw
        q4_off = (len(blob) + 255) & ~255
        blob = blob + bytes(q4_off - len(blob))
        q4_rows = []
        q4_raw = bytearray()
        for _ in range(2):
            rb, rf = _build_q4k_row(rng, 512)
            q4_raw += rb
            q4_rows.append(rf)
        blob += bytes(q4_raw)

        act_i8 = [rng.randint(-120, 120) for _ in range(64)]
        act_sc = [0.25, 0.5]
        x_f = [rng.uniform(-1.0, 1.0) for _ in range(1536)]
        xq = _quant_x_q8(x_f)

        exp_q8 = [
            sum(q8_rows[r][b * 32 + j] * (act_i8[b * 32 + j] * act_sc[b]) for b in range(2) for j in range(32))
            for r in range(3)
        ]
        exp_f16 = [sum(f16_rows[r][i] * x_f[i] for i in range(64)) for r in range(2)]
        exp_q4_q = [sum(q4_rows[r][i] * xq[i] for i in range(512)) for r in range(2)]
        exp_q5_q = [sum(q5_rows[r][i] * xq[i] for i in range(576)) for r in range(3)]
        exp_q6_q = [sum(q6_rows[r][i] * xq[i] for i in range(1536)) for r in range(2)]

        with tempfile.TemporaryDirectory() as td:
            binp = os.path.join(td, "w8.bin")
            Path(binp).write_bytes(blob)
            jp = os.path.join(td, "w8.jy")
            ep = os.path.join(td, "w8.elf")
            lines = [
                'quality("fast")',
                "pack8 path[128]", "pack8 act8[64]", "array meta[4]",
                "f32 sc[2]", "f32 x[1536]",
                "f32 o8[3]", "f32 of16[2]", "f32 o4[2]", "f32 o5[3]", "f32 o6[2]",
            ]
            lines += [f"path[{i}] = {b}" for i, b in enumerate(binp.encode())]
            lines += [f"act8[{i}] = {v}" for i, v in enumerate(act_i8)]
            lines += ["sc[0] = 0.25", "sc[1] = 0.5"]
            lines += [f"x[{i}] = {v:.7f}" for i, v in enumerate(x_f)]
            lines += [
                f"rc = file_mmap_open(path, meta, {len(binp)})",
                "print(rc)",
                "t = q8_0_matvec_mmap(o8, meta, act8, sc, 0, 3, 64, 1)",
                f"t = f16_matvec_mmap(of16, meta, x, {f16_off}, 2, 64, 1)",
                f"t = q4_k_matvec_mmap(o4, meta, x, {q4_off}, 2, 512, 1)",
                f"t = q5_0_matvec_mmap(o5, meta, x, {q5_off}, 3, 576, 1)",
                f"t = q6_k_matvec_mmap(o6, meta, x, {q6_off}, 2, 1536, 1)",
                "print(o8[0])", "print(o8[1])", "print(o8[2])",
                "print(of16[0])", "print(of16[1])",
                "print(o4[0])", "print(o4[1])",
                "print(o5[0])", "print(o5[1])", "print(o5[2])",
                "print(o6[0])", "print(o6[1])",
                "t = file_mmap_close(meta)",
            ]
            Path(jp).write_text("\n".join(lines) + "\n", encoding="utf-8")
            subprocess.run([NATIVE_JY, "build", jp, "-o", ep], capture_output=True, text=True, check=True)

            rc0, out0 = _run_emu_hwcap(ep, hwcap=0, forbid_sdot=True)
            rc1, out1 = _run_emu_hwcap(ep, hwcap=(1 << 20), forbid_sdot=False)
            self.assertEqual(rc0, 0)
            self.assertEqual(rc1, 0)
            # ARMv8.0 NEON fallback MUST be bit-for-bit identical to ARMv8.2+ SDOT.4s!
            self.assertEqual(out0, out1)

            vals = [float(v) for v in out0.strip().splitlines()]
            self.assertEqual(int(vals[0]), 0)
            for i, e in enumerate(exp_q8):
                self.assertAlmostEqual(vals[1 + i], e, places=3)
            for i, e in enumerate(exp_f16):
                self.assertAlmostEqual(vals[4 + i], e, places=3)
            for i, e in enumerate(exp_q4_q):
                self.assertAlmostEqual(vals[6 + i], e, places=2)
            for i, e in enumerate(exp_q5_q):
                self.assertAlmostEqual(vals[8 + i], e, places=2)
            for i, e in enumerate(exp_q6_q):
                self.assertLess(abs(vals[11 + i] - e), 0.1)

    def test_transformer_stream_fp16_kv_chunked_large_dim_and_cli_build(self) -> None:
        # 1. FP16 KV pack8 round-trip + overflow clamp + /proc/meminfo probe
        ts_src = transformer_stream_source(ROOT)
        with tempfile.TemporaryDirectory() as td:
            kv_jy = os.path.join(td, "kv.jy")
            Path(kv_jy).write_text(ts_src + """
ts_init()
ts_kv_put_k(0, 0.0)
ts_kv_put_k(1, 1.5)
ts_kv_put_k(2, 0.0 - 3.25)
ts_kv_put_k(3, 100000.0)
ts_kv_put_k(4, 0.0 - 100000.0)
ts_kv_put_v(5, 0.125)
print(int(ts_kv_get_k(0) * 1000.0))
print(int(ts_kv_get_k(1) * 1000.0))
print(int(ts_kv_get_k(2) * 1000.0))
print(int(ts_kv_get_k(3)))
print(int(ts_kv_get_k(4)))
print(int(ts_kv_get_v(5) * 1000.0))
            print(ts_probe_avail_mb())
""", encoding="utf-8")
            rv = subprocess.run([NATIVE_JY, kv_jy], capture_output=True, text=True, check=True)
            got = [int(x) for x in rv.stdout.strip().splitlines()]
            self.assertEqual(got[:6], [0, 1500, -3250, 65504, -65504, 125])
            self.assertGreater(got[6], 0)

            # 1b. Precomputed RoPE cos/sin table parity across multiple heads & positions
            rope_jy = os.path.join(td, "rope.jy")
            Path(rope_jy).write_text(ts_src + """
ts_init()
ts_fcfg[1] = 10000.0
ts_q[0] = 1.0
ts_q[1] = 0.5
ts_q[2] = 0.0 - 0.5
ts_q[3] = 2.0
ts_q[4] = 1.0
ts_q[5] = 0.5
ts_q[6] = 0.0 - 0.5
ts_q[7] = 2.0
t = ts_apply_rope_pair(0, 0, 4, 7, 4)
t = ts_apply_rope_pair(0, 4, 4, 7, 4)
print(ts_st[28])
print(int(ts_q[0] * 100000.0))
print(int(ts_q[4] * 100000.0))
print(int(ts_q[3] * 100000.0))
print(int(ts_q[7] * 100000.0))
""", encoding="utf-8")
            rr = subprocess.run([NATIVE_JY, rope_jy], capture_output=True, text=True, check=True)
            rl = [int(x) for x in rr.stdout.strip().splitlines()]
            self.assertEqual(rl[0], 7)
            ang0 = 7.0 / (10000.0 ** (0.0 / 4.0))
            ang1 = 7.0 / (10000.0 ** (2.0 / 4.0))
            self.assertAlmostEqual(rl[1] / 1e5, 1.0 * math.cos(ang0) - (-0.5) * math.sin(ang0), delta=2e-4)
            self.assertEqual(rl[1], rl[2])  # second head reuses exact cached cos/sin
            self.assertAlmostEqual(rl[3] / 1e5, 0.5 * math.sin(ang1) + 2.0 * math.cos(ang1), delta=2e-4)
            self.assertEqual(rl[3], rl[4])

            # 2. Chunked matvec with rows=4160 > 4096 inside ts_stream_ffn_layer (Q8_0 weights)
            d_m, ffn = 64, 4160
            rng = random.Random(20261225)
            def enc_q8(vals: list[float]) -> tuple[bytes, list[float]]:
                raw = bytearray()
                dq: list[float] = []
                for b in range(0, len(vals), 32):
                    blk = vals[b:b + 32]
                    am = max(abs(v) for v in blk) or 1e-6
                    sc = struct.unpack("<e", struct.pack("<e", am / 127.0))[0]
                    qs = [max(-127, min(127, round(v / sc))) for v in blk]
                    raw += struct.pack("<e", sc) + struct.pack("<32b", *qs)
                    dq.extend(q * sc for q in qs)
                return bytes(raw), dq

            # Use compact deterministic weights to keep GGUF tiny & fast in VM
            emb_w = [[0.25 if i % 2 == 0 else -0.125 for i in range(d_m)] for _ in range(2)]
            nrm_w = [1.0] * d_m
            gt_b, gt_d = enc_q8([rng.uniform(-0.1, 0.1) for _ in range(ffn * d_m)])
            up_b, up_d = enc_q8([rng.uniform(-0.1, 0.1) for _ in range(ffn * d_m)])
            dn_b, dn_d = enc_q8([rng.uniform(-0.05, 0.05) for _ in range(d_m * ffn)])
            emb_b = b"".join(struct.pack("<" + "e" * d_m, *r) for r in emb_w)
            nrm_b = struct.pack("<" + "f" * d_m, *nrm_w)

            def tinfo(name: str, dims: list[int], typ: int, off: int) -> bytes:
                nb = name.encode()
                return struct.pack("<QI", len(nb), len(dims))[0:8] + nb + struct.pack("<I", len(dims)) + b"".join(struct.pack("<Q", x) for x in dims) + struct.pack("<IQ", typ, off)

            data = bytearray()
            offs = {}
            for nm, b in [("token_embd.weight", emb_b), ("blk.0.ffn_norm.weight", nrm_b), ("blk.0.ffn_gate.weight", gt_b), ("blk.0.ffn_up.weight", up_b), ("blk.0.ffn_down.weight", dn_b)]:
                pad = (32 - len(data) % 32) % 32
                data += b"\x00" * pad
                offs[nm] = len(data)
                data += b
            hdr = struct.pack("<4sIQQ", b"GGUF", 3, 5, 0)
            ti = (
                tinfo("token_embd.weight", [d_m, 2], 1, offs["token_embd.weight"])
                + tinfo("blk.0.ffn_norm.weight", [d_m], 0, offs["blk.0.ffn_norm.weight"])
                + tinfo("blk.0.ffn_gate.weight", [d_m, ffn], 8, offs["blk.0.ffn_gate.weight"])
                + tinfo("blk.0.ffn_up.weight", [d_m, ffn], 8, offs["blk.0.ffn_up.weight"])
                + tinfo("blk.0.ffn_down.weight", [ffn, d_m], 8, offs["blk.0.ffn_down.weight"])
            )
            pre = hdr + ti
            gp = os.path.join(td, "chunked.gguf")
            Path(gp).write_bytes(pre + b"\x00" * ((32 - len(pre) % 32) % 32) + bytes(data))

            x = emb_w[1]
            inv = 1.0 / math.sqrt(sum(v * v for v in x) / d_m + 1e-5)
            xb = [x[i] * inv for i in range(d_m)]
            h = []
            for r in range(ffn):
                g = sum(gt_d[r * d_m + c] * xb[c] for c in range(d_m))
                u = sum(up_d[r * d_m + c] * xb[c] for c in range(d_m))
                h.append((g / (1.0 + math.exp(-g))) * u)
            ref0 = sum(dn_d[c] * h[c] for c in range(ffn))

            pw = "\n".join(f"u8_write(ts_path, {i}, {ord(ch)})" for i, ch in enumerate(gp))
            ch_jy = os.path.join(td, "ch.jy")
            Path(ch_jy).write_text(
                ts_src + f"\n{pw}\nprint(ts_open_gguf({len(gp)}))\nprint(ts_load_embed(1, {d_m}))\nprint(ts_stream_ffn_layer(0, {d_m}, {ffn}, 1))\nprint(int(ts_out[0] * 100000.0))\nprint(ts_close())\n",
                encoding="utf-8",
            )
            rc = subprocess.run([NATIVE_JY, ch_jy], capture_output=True, text=True, check=True)
            cl = [int(v) for v in rc.stdout.strip().splitlines()]
            self.assertEqual(cl[:3], [0, 0, 0])
            self.assertLess(abs(cl[3] / 1e5 - ref0), 5e-4)

            # 3. Verify universal CLI runner compiles cleanly to standalone ARM64 ELF64
            cli_elf = os.path.join(td, "jytron_llm.elf")
            subprocess.run([NATIVE_JY, "build", str(ROOT / "examples" / "jytron_llm.jy"), "-o", cli_elf], capture_output=True, text=True, check=True)
            self.assertGreater(os.path.getsize(cli_elf), 100000)

    def test_jytron_dot_s4_no_sdot_on_armv80(self) -> None:
        w = [(i * 3 % 15) - 7 for i in range(128)]
        x = [((i * 5 + 1) % 15) - 7 for i in range(128)]
        exp = sum(a * b for a, b in zip(w, x))
        src = f"w: s4[128] = {w}\nx: s4[128] = {x}\nw * x -> sum -> @out\n"
        with tempfile.TemporaryDirectory() as td:
            kp = os.path.join(td, "v8.ktp")
            ep = os.path.join(td, "v8.elf")
            Path(kp).write_text(src, encoding="utf-8")
            subprocess.run([JYTRONC, kp, "-o", ep, "--no-fold"], capture_output=True, text=True, check=True)
            rc, out = _run_emu_hwcap(ep, hwcap=0, forbid_sdot=True)
            self.assertEqual(rc, 0)
            self.assertEqual(out, f"{exp}\n")

    def test_selfhost_jytronc_wave8_armv80_vs_sdot(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            s1 = os.path.join(td, "jytronc_s1.elf")
            subprocess.run([NATIVE_JY, "build", str(ROOT / "selfhost" / "jytronc.jy"), "-o", s1], capture_output=True, text=True, check=True)
            binp = os.path.join(td, "m.bin")
            Path(binp).write_bytes(bytes(8192))
            lines = ["pack8 p[128]", "array meta[4]", "pack8 a[16]", "pack8 b[16]"]
            lines += [f"u8_write(p, {i}, {ch})" for i, ch in enumerate(binp.encode())]
            lines += [f"a[{i}] = -128\nb[{i}] = -128" for i in range(16)]
            lines += [
                "print(cpu_caps())",
                "print(set_cpu_mode(0))",
                "print(set_cpu_mode(1))",
                "print(set_cpu_mode(2))",
                "print(dot_i8(a, b, 0, 0, 16))",
                f"rc = file_mmap_open(p, meta, {len(binp)})",
                "print(rc)",
                "print(file_madvise(meta, 0, 8192, 2))",
                "print(file_madvise(meta, 0, 8192, 4))",
                "print(file_mmap_close(meta))",
            ]
            jp = os.path.join(td, "t.jy")
            out_elf = os.path.join(td, "t.elf")
            Path(jp).write_text("\n".join(lines) + "\n", encoding="utf-8")

            emu = LinuxAArch64Emu(s1)
            args = [s1.encode() + b"\0", jp.encode() + b"\0", b"-o\0", out_elf.encode() + b"\0"]
            cur = emu.x[31] - 0x400
            ptrs = []
            for a in args:
                emu.mem.write_bytes(cur, a)
                ptrs.append(cur)
                cur += (len(a) + 7) & ~7
            sp = (emu.x[31] - 0x500) & ~15
            for i, v in enumerate([len(ptrs)] + ptrs + [0, 0, 16, 0, 0, 0]):
                emu.mem.write_u64(sp + i * 8, v)
            emu.x[31] = sp
            emu.forbid_sdot = True
            self.assertEqual(emu.run(), 0)
            self.assertTrue(os.path.exists(out_elf))

            rc0, out0 = _run_emu_hwcap(out_elf, hwcap=0, forbid_sdot=True)
            rc1, out1 = _run_emu_hwcap(out_elf, hwcap=(1 << 20), forbid_sdot=False)
            self.assertEqual(rc0, 0)
            self.assertEqual(rc1, 0)
            self.assertEqual([int(x) for x in out0.strip().splitlines()], [2, 64, 0, 512, 262144, 0, 0, 0, 0])
            self.assertEqual([int(x) for x in out1.strip().splitlines()], [3, 64, 0, 512, 262144, 0, 0, 0, 0])


if __name__ == "__main__":
    unittest.main()
