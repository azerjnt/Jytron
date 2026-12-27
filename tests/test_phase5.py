import math
import os
import re
import struct
import subprocess
import tempfile
import unittest

from tests.run_arm64_emu import LinuxAArch64Emu
from tests.test_phase4 import _build_p4_synth_gguf

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
JYTRON_BIN = os.path.join(REPO_ROOT, "native", "jytron")
JYTRON_ASAN = "/tmp/jytron_asan"
JYTRON_LLM_ELF = "/tmp/jytron_llm_p5.elf"

_KV_IQ4NL = [
    -127, -104, -83, -65, -49, -35, -22, -10,
    1, 13, 25, 38, 53, 69, 89, 113,
]


def _run_cmd(cmd, timeout=180):
    res = subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True, timeout=timeout)
    if res.returncode != 0:
        raise AssertionError(f"cmd failed ({res.returncode}): {cmd}\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}")
    return res.stdout


def _run_emu(elf_path, argv_extra, max_steps=120_000_000):
    emu = LinuxAArch64Emu(elf_path, argv=[elf_path] + list(argv_extra), max_steps=max_steps)
    emu.set_auxv_hwcap(1 << 20)
    rc = emu.run()
    if rc != 0:
        raise AssertionError(f"emu failed rc={rc}\nSTDOUT:\n{emu.stdout!r}\nSTDERR:\n{emu.stderr!r}")
    return emu.stdout.decode("utf-8", errors="replace")


def _f32(v):
    return struct.unpack("<f", struct.pack("<f", float(v)))[0]


def _f16_bytes(val):
    return struct.pack("<e", float(val))


def _f16_val(bp, off=0):
    return struct.unpack_from("<e", bp, off)[0]


def _q8_round_u8(fv):
    q = int(fv)
    if fv - float(q) >= 0.5:
        q += 1
    if float(q) - fv >= 0.5:
        q -= 1
    if q > 127:
        q = 127
    if q < -127:
        q = -127
    return q & 0xFF


def _pack_q4_1(r, b):
    d = 0.04 + 0.01 * ((r + b) % 5)
    m = -0.25 + 0.07 * ((r * 3 + b) % 4)
    qs = bytes((((j * 5 + r * 3 + b) & 15) | (((j * 7 + r + b * 3) & 15) << 4)) for j in range(16))
    return _f16_bytes(d) + _f16_bytes(m) + qs


def _pack_q5_1(r, b):
    d = 0.03 + 0.008 * ((r + b) % 5)
    m = -0.18 + 0.05 * ((r + 2 * b) % 4)
    qh = ((0x9E3779B9 ^ (r * 0x1010101) ^ (b * 0x3333)) & 0xFFFFFFFF)
    qs = bytes((((j * 3 + r + b) & 15) | (((j * 11 + r * 2 + b) & 15) << 4)) for j in range(16))
    return _f16_bytes(d) + _f16_bytes(m) + struct.pack("<I", qh) + qs


def _pack_iq4_xs(r, b):
    d = 0.02 + 0.005 * ((r + b) % 4)
    scales_h = ((r * 0x1235 + b * 0x2469) & 0xFFFF)
    scales_l = bytes((((r + b + i * 3) * 0x35 + 0x12) & 0xFF) for i in range(4))
    qs = bytes((((r * 17 + b * 29 + i * 13) & 0xFF)) for i in range(128))
    return _f16_bytes(d) + struct.pack("<H", scales_h) + scales_l + qs


def _pack_iq3_xxs(r, b):
    d = 0.015 + 0.004 * ((r + b) % 4)
    qs = bytes((((r * 23 + b * 31 + i * 19 + 5) & 0xFF)) for i in range(64))
    scs = bytes((((r * 41 + b * 17 + i * 11 + 7) & 0xFF)) for i in range(32))
    return _f16_bytes(d) + qs + scs


def _load_iq3_tables():
    with open(os.path.join(REPO_ROOT, "native", "jy_iq3_tables.h"), "r") as f:
        text = f.read()
    import re
    g_m = re.search(r"jy_iq3xxs_grid\[256\]\s*=\s*\{([^}]+)\}", text)
    s_m = re.search(r"jy_ksigns_iq2xs\[128\]\s*=\s*\{([^}]+)\}", text)
    grid = [int(x, 0) for x in re.findall(r"0x[0-9a-fA-F]+|\d+", g_m.group(1))]
    ksigns = [int(x, 0) for x in re.findall(r"0x[0-9a-fA-F]+|\d+", s_m.group(1))]
    assert len(grid) == 256 and len(ksigns) == 128
    return grid, ksigns


_IQ3_GRID, _KSIGNS = _load_iq3_tables()


def _dequant_p5_blk(ttype, bp):
    if ttype == 3:
        d = float(_f16_val(bp, 0))
        m = float(_f16_val(bp, 2))
        out = []
        hi = []
        for j in range(16):
            bv = bp[4 + j]
            out.append(d * float(bv & 15) + m)
            hi.append(d * float(bv >> 4) + m)
        return out + hi
    if ttype == 7:
        d = float(_f16_val(bp, 0))
        m = float(_f16_val(bp, 2))
        qh = struct.unpack_from("<I", bp, 4)[0]
        lo = []
        hi = []
        for j in range(16):
            bv = bp[8 + j]
            q0 = (bv & 15) | (((qh >> j) & 1) << 4)
            q1 = (bv >> 4) | (((qh >> (j + 16)) & 1) << 4)
            lo.append(d * float(q0) + m)
            hi.append(d * float(q1) + m)
        return lo + hi
    if ttype == 23:
        d = float(_f16_val(bp, 0))
        sc_h = struct.unpack_from("<H", bp, 2)[0]
        sc_l = bp[4:8]
        qs = bp[8:136]
        out = []
        for ib in range(8):
            ls = ((sc_l[ib >> 1] >> (4 * (ib & 1))) & 15) | (((sc_h >> (2 * ib)) & 3) << 4)
            dl = d * float(ls - 32)
            qp = qs[ib * 16:(ib + 1) * 16]
            lo = [dl * float(_KV_IQ4NL[bv & 15]) for bv in qp]
            hi = [dl * float(_KV_IQ4NL[bv >> 4]) for bv in qp]
            out.extend(lo)
            out.extend(hi)
        return out
    if ttype == 18:
        d = float(_f16_val(bp, 0))
        qs = bp[2:66]
        scs = bp[66:98]
        out = [0.0] * 256
        for ib32 in range(8):
            aux32 = struct.unpack_from("<I", scs, 4 * ib32)[0]
            db = d * (0.5 + float(aux32 >> 28)) * 0.5
            for l in range(4):
                signs = _KSIGNS[(aux32 >> (7 * l)) & 127]
                g1 = _IQ3_GRID[qs[ib32 * 8 + 2 * l]]
                g2 = _IQ3_GRID[qs[ib32 * 8 + 2 * l + 1]]
                for j in range(4):
                    w0 = float((g1 >> (8 * j)) & 0xFF)
                    w1 = float((g2 >> (8 * j)) & 0xFF)
                    if signs & (1 << j):
                        w0 = -w0
                    if signs & (1 << (j + 4)):
                        w1 = -w1
                    out[ib32 * 32 + l * 8 + j] = db * w0
                    out[ib32 * 32 + l * 8 + j + 4] = db * w1
        return out
    raise ValueError(f"unsupported ttype {ttype}")


def _fmt_f32_lit(v):
    fv = _f32(v)
    if fv < 0.0:
        return f"(0.0 - {-fv:.7f})"
    return f"{fv:.7f}"


class TestPhase5(unittest.TestCase):
    def test_p5_1_native_rmsnorm_q8_and_swiglu_q8_parity(self):
        with tempfile.TemporaryDirectory() as td:
            # Build weight file: F32 weights (64 elems) at 0, F16 weights (64 elems) at 256
            w_f32 = [0.25 + 0.03 * ((i % 13) - 6) for i in range(64)]
            w_f16 = [_f16_val(_f16_bytes(0.5 - 0.04 * (i % 11))) for i in range(64)]
            wp = os.path.join(td, "weights.bin")
            with open(wp, "wb") as f:
                f.write(struct.pack("<64f", *w_f32))
                f.write(b"".join(_f16_bytes(v) for v in w_f16))

            x_vals = [_f32((i % 9) * 0.35 - 1.4) for i in range(64)]
            # Zero out block 1 (32..36) for d=37 zero-amax check in separate x_z array
            x_zero = [0.0 if i >= 32 else x_vals[i] for i in range(64)]
            g_vals = [_f32((i % 11) * 0.4 - 2.0) for i in range(64)]
            u_vals = [0.0 if 32 <= i < 64 else _f32(0.75 - 0.1 * (i % 7)) for i in range(64)]
            eps = 1e-5

            def ref_rmsnorm(xv, wv, d, do_q8):
                ss = sum(float(xv[i]) * float(xv[i]) for i in range(d))
                inv = 1.0 / math.sqrt(ss / float(d) + eps)
                out = [_f32(xv[i] * inv * wv[i]) for i in range(d)]
                if not do_q8:
                    return out, [], []
                sc_l, q_l = [], []
                for b in range(0, d, 32):
                    lim = min(b + 32, d)
                    amax = max(abs(out[i]) for i in range(b, lim))
                    if amax == 0.0:
                        sc_l.append(0.0)
                        q_l.extend([0] * (lim - b))
                    else:
                        sc = _f32(amax / 127.0)
                        iv = _f32(1.0 / sc)
                        sc_l.append(sc)
                        q_l.extend(_q8_round_u8(_f32(out[i] * iv)) for i in range(b, lim))
                return out, sc_l, q_l

            def ref_swiglu(gv, uv, n, flags):
                do_q8 = flags & 1
                do_silu = (flags >> 1) & 1
                out = []
                for i in range(n):
                    g = gv[i]
                    if do_silu:
                        g = _f32(g / (1.0 + math.exp(-g)))
                    out.append(_f32(g * uv[i]))
                if not do_q8:
                    return out, [], []
                sc_l, q_l = [], []
                for b in range(0, n, 32):
                    lim = min(b + 32, n)
                    amax = max(abs(out[i]) for i in range(b, lim))
                    if amax == 0.0:
                        sc_l.append(0.0)
                        q_l.extend([0] * (lim - b))
                    else:
                        sc = _f32(amax / 127.0)
                        iv = _f32(1.0 / sc)
                        sc_l.append(sc)
                        q_l.extend(_q8_round_u8(_f32(out[i] * iv)) for i in range(b, lim))
                return out, sc_l, q_l

            lines = [
                "array mm[4]",
                "pack8 pb[512]",
                "f32 xa[64]",
                "f32 xz[64]",
                "f32 oa[64]",
                "pack8 qa[64]",
                "f32 sa[4]",
                "f32 ga[64]",
                "f32 ua[64]",
                "pl = argv(pb, 1)",
                "print(file_mmap_open(pb, mm, pl))",
            ]
            for i in range(64):
                lines.append(f"xa[{i}] = {_fmt_f32_lit(x_vals[i])}")
                lines.append(f"xz[{i}] = {_fmt_f32_lit(x_zero[i])}")
                lines.append(f"ua[{i}] = {_fmt_f32_lit(u_vals[i])}")
            eb = struct.unpack("<q", struct.pack("<d", eps))[0]
            # Bounds reject checks
            lines.append(f"print(rmsnorm_q8(oa, qa, sa, xa, mm, 0 - 1, 0, 32, {eb}, 1))")
            lines.append(f"print(rmsnorm_q8(oa, qa, sa, xa, mm, 0, 9, 32, {eb}, 1))")
            lines.append(f"print(rmsnorm_q8(oa, qa, sa, xa, mm, 500, 0, 32, {eb}, 1))")
            lines.append("print(swiglu_q8(ga, ua, qa, sa, 65, 3))")
            # 4 RMSNorm cases: (F32, 37, q8=1), (F16, 64, q8=1), (F32, 37, q8=0), (F16, 37 zero-blk, q8=1)
            rn_cases = [
                ("xa", 0, 0, 37, 1, x_vals, w_f32),
                ("xa", 256, 1, 64, 1, x_vals, w_f16),
                ("xa", 0, 0, 37, 0, x_vals, w_f32),
                ("xz", 256, 1, 37, 1, x_zero, w_f16),
            ]
            for xnm, off, typ, d, dq, _, _ in rn_cases:
                lines.append(f"print(rmsnorm_q8(oa, qa, sa, {xnm}, mm, {off}, {typ}, {d}, {eb}, {dq}))")
                lines.append(f"i = 0\nwhile i < {d}\n  print(oa[i])\n  i = i + 1\nend")
                if dq:
                    nb = (d + 31) // 32
                    lines.append(f"i = 0\nwhile i < {nb}\n  print(sa[i])\n  i = i + 1\nend")
                    lines.append(f"i = 0\nwhile i < {d}\n  print(u8_read(qa, i))\n  i = i + 1\nend")
            # 4 SwiGLU cases: flags 0, 1, 2, 3 with n=37 (tail + zero block)
            for fl in (0, 1, 2, 3):
                for i in range(64):
                    lines.append(f"ga[{i}] = {_fmt_f32_lit(g_vals[i])}")
                lines.append(f"print(swiglu_q8(ga, ua, qa, sa, 37, {fl}))")
                lines.append("i = 0\nwhile i < 37\n  print(ga[i])\n  i = i + 1\nend")
                if fl & 1:
                    lines.append("i = 0\nwhile i < 2\n  print(sa[i])\n  i = i + 1\nend")
                    lines.append("i = 0\nwhile i < 37\n  print(u8_read(qa, i))\n  i = i + 1\nend")
            lines.append("print(file_mmap_close(mm))")

            src = os.path.join(td, "t_p5_1.jy")
            with open(src, "w") as f:
                f.write("\n".join(lines) + "\n")
            elf = os.path.join(td, "t_p5_1.elf")
            _run_cmd([JYTRON_BIN, "build", src, "-o", elf])
            vm = [float(x) for x in _run_cmd([JYTRON_BIN, src, wp]).strip().splitlines()]
            if os.path.exists(JYTRON_ASAN):
                asan = [float(x) for x in _run_cmd([JYTRON_ASAN, src, wp]).strip().splitlines()]
                self.assertEqual(vm, asan)
            emu = [float(x) for x in _run_emu(elf, [wp]).strip().splitlines()]
            self.assertEqual(len(vm), len(emu))

            p = 0
            for exp_rc in (0, -1, -1, -1, -1):
                self.assertEqual(int(vm[p]), exp_rc)
                self.assertEqual(int(emu[p]), exp_rc)
                p += 1
            for _, _, typ, d, dq, xv, wv in rn_cases:
                self.assertEqual(int(vm[p]), 0)
                self.assertEqual(int(emu[p]), 0)
                p += 1
                ro, rs, rq = ref_rmsnorm(xv, wv, d, dq)
                for j in range(d):
                    self.assertAlmostEqual(vm[p], ro[j], delta=1e-4, msg=f"VM rn typ={typ} j={j}")
                    self.assertAlmostEqual(emu[p], ro[j], delta=1e-4, msg=f"AOT rn typ={typ} j={j}")
                    p += 1
                if dq:
                    for j, sc in enumerate(rs):
                        self.assertAlmostEqual(vm[p], sc, delta=1e-5)
                        self.assertAlmostEqual(emu[p], sc, delta=1e-5)
                        p += 1
                    for j, qv in enumerate(rq):
                        self.assertLessEqual(abs(int(vm[p]) - qv), 1, msg=f"VM q typ={typ} j={j}")
                        self.assertLessEqual(abs(int(emu[p]) - qv), 1, msg=f"AOT q typ={typ} j={j}")
                        p += 1
            for fl in (0, 1, 2, 3):
                self.assertEqual(int(vm[p]), 0)
                self.assertEqual(int(emu[p]), 0)
                p += 1
                ro, rs, rq = ref_swiglu(g_vals, u_vals, 37, fl)
                for j in range(37):
                    self.assertAlmostEqual(vm[p], ro[j], delta=1e-4, msg=f"VM sw fl={fl} j={j}")
                    self.assertAlmostEqual(emu[p], ro[j], delta=1e-4, msg=f"AOT sw fl={fl} j={j}")
                    p += 1
                if fl & 1:
                    for j, sc in enumerate(rs):
                        self.assertAlmostEqual(vm[p], sc, delta=1e-5)
                        self.assertAlmostEqual(emu[p], sc, delta=1e-5)
                        p += 1
                    for j, qv in enumerate(rq):
                        self.assertLessEqual(abs(int(vm[p]) - qv), 1, msg=f"VM swq fl={fl} j={j}")
                        self.assertLessEqual(abs(int(emu[p]) - qv), 1, msg=f"AOT swq fl={fl} j={j}")
                        p += 1
            self.assertEqual(int(vm[p]), 0)
            self.assertEqual(int(emu[p]), 0)

    def test_p5_2_gemm_mmap_remaining_4_types_supported(self):
        rows, cols, m_tok = 5, 256, 6
        specs = [
            (3, "Q4_1", 32, 20, _pack_q4_1),
            (7, "Q5_1", 32, 24, _pack_q5_1),
            (23, "IQ4_XS", 256, 136, _pack_iq4_xs),
            (18, "IQ3_XXS", 256, 98, _pack_iq3_xxs),
        ]
        x_mat = [[_f32(math.sin((m * 17 + c * 3) * 0.17) * 0.6) for c in range(cols)] for m in range(8)]
        with tempfile.TemporaryDirectory() as td:
            blob = bytearray()
            meta_cases = []
            for ttype, name, blk_n, blk_b, packer in specs:
                off = len(blob)
                nb = cols // blk_n
                w_rows = []
                for r in range(rows):
                    row_w = []
                    for b in range(nb):
                        blk = packer(r, b)
                        assert len(blk) == blk_b
                        blob.extend(blk)
                        row_w.extend(_dequant_p5_blk(ttype, blk))
                    w_rows.append(row_w)
                meta_cases.append((ttype, name, off, w_rows, m_tok))
                if ttype in (23, 18):
                    meta_cases.append((ttype, f"{name}_m1", off, w_rows, 1))
                    meta_cases.append((ttype, f"{name}_m8", off, w_rows, 8))
            wp = os.path.join(td, "p5_quants.bin")
            with open(wp, "wb") as f:
                f.write(blob)
            lines = [
                "array mm[4]",
                "pack8 pb[512]",
                f"f32 xm[{8 * cols}]",
                f"f32 om[{8 * rows}]",
                "pl = argv(pb, 1)",
                "print(file_mmap_open(pb, mm, pl))",
            ]
            for m in range(8):
                for c in range(cols):
                    lines.append(f"xm[{m * cols + c}] = {_fmt_f32_lit(x_mat[m][c])}")
            for ttype, _, off, _, mt in meta_cases:
                lines.append(f"print(gemm_mmap(om, mm, xm, {off}, {rows}, {cols}, {mt}, {ttype}))")
                lines.append(f"i = 0\nwhile i < {mt * rows}\n  print(om[i])\n  i = i + 1\nend")
            lines.append("print(file_mmap_close(mm))")
            src = os.path.join(td, "t_p5_2.jy")
            with open(src, "w") as f:
                f.write("\n".join(lines) + "\n")
            elf = os.path.join(td, "t_p5_2.elf")
            _run_cmd([JYTRON_BIN, "build", src, "-o", elf])
            vm = [float(x) for x in _run_cmd([JYTRON_BIN, src, wp]).strip().splitlines()]
            if os.path.exists(JYTRON_ASAN):
                asan = [float(x) for x in _run_cmd([JYTRON_ASAN, src, wp]).strip().splitlines()]
                self.assertEqual(vm, asan)
            emu = [float(x) for x in _run_emu(elf, [wp]).strip().splitlines()]
            self.assertEqual(int(vm[0]), 0)
            self.assertEqual(int(emu[0]), 0)
            p = 1
            for ttype, name, _, w_rows, mt in meta_cases:
                self.assertEqual(int(vm[p]), 1, f"VM unsupported {name}")
                self.assertEqual(int(emu[p]), 1, f"AOT unsupported {name}")
                p += 1
                for m in range(mt):
                    for r in range(rows):
                        ref = sum(w_rows[r][c] * x_mat[m][c] for c in range(cols))
                        tol = max(2e-3, abs(ref) * 1e-3)
                        self.assertAlmostEqual(vm[p], ref, delta=tol, msg=f"VM {name} m={m} r={r}")
                        self.assertAlmostEqual(emu[p], ref, delta=tol, msg=f"AOT {name} m={m} r={r}")
                        p += 1
            self.assertEqual(int(vm[p]), 0)
            self.assertEqual(int(emu[p]), 0)

    def test_p5_3_async_pread_double_buffer_and_close_safety(self):
        with tempfile.TemporaryDirectory() as td:
            data = bytes(((i * 37 + 11) & 0xFF) for i in range(4096))
            fp = os.path.join(td, "db.bin")
            with open(fp, "wb") as f:
                f.write(data)
            src = os.path.join(td, "t_p5_3.jy")
            with open(src, "w") as f:
                f.write(
                    "array fm[4]\n"
                    "pack8 pb[512]\n"
                    "pack8 b0[1024]\n"
                    "pack8 b1[1024]\n"
                    "pl = argv(pb, 1)\n"
                    "fd = file_open(pb, pl)\n"
                    "fm[0] = fd\n"
                    "fm[1] = file_size(fd)\n"
                    "print(fd >= 0)\n"
                    "print(fm[1])\n"
                    # Bounds rejections
                    "print(file_pread_async(b0, fm, 0 - 1, 128))\n"
                    "print(file_pread_async(b0, fm, 4096, 128))\n"
                    "print(file_pread_async(b0, fm, 0, 0))\n"
                    "print(file_pread_async(b0, fm, 4000, 128))\n"
                    "print(file_pread_async(b0, fm, 0, 2048))\n"
                    # Valid alternating double-buffer reads
                    "print(file_pread_async(b0, fm, 0, 1024))\n"
                    "print(file_pread_wait())\n"
                    "print(file_pread_async(b1, fm, 1500, 777))\n"
                    "print(file_pread_wait())\n"
                    "print(u8_read(b0, 0))\n"
                    "print(u8_read(b0, 513))\n"
                    "print(u8_read(b0, 1023))\n"
                    "print(u8_read(b1, 0))\n"
                    "print(u8_read(b1, 333))\n"
                    "print(u8_read(b1, 776))\n"
                    # Submit without explicit wait, sync before close
                    "print(file_pread_async(b0, fm, 3072, 1024))\n"
                    "print(file_prefetch_sync())\n"
                    "print(u8_read(b0, 0))\n"
                    "print(u8_read(b0, 1023))\n"
                    "print(file_close(fd))\n"
                )
            elf = os.path.join(td, "t_p5_3.elf")
            _run_cmd([JYTRON_BIN, "build", src, "-o", elf])
            vm = [int(x) for x in _run_cmd([JYTRON_BIN, src, fp]).strip().splitlines()]
            if os.path.exists(JYTRON_ASAN):
                asan = [int(x) for x in _run_cmd([JYTRON_ASAN, src, fp]).strip().splitlines()]
                self.assertEqual(vm, asan)
            emu = [int(x) for x in _run_emu(elf, [fp]).strip().splitlines()]
            expected = [
                1, 4096,
                -1, -1, -1, -1, -1,
                0, 1024,
                0, 777,
                data[0], data[513], data[1023],
                data[1500], data[1833], data[2276],
                0, 0,
                data[3072], data[4095],
                0,
            ]
            self.assertEqual(vm, expected)
            self.assertEqual(emu, expected)

    def test_p5_4_end_to_end_fused_llm_cli_parity(self):
        with tempfile.TemporaryDirectory() as td:
            gp = os.path.join(td, "p5_cli.gguf")
            _build_p4_synth_gguf(gp)
            args_f0 = [gp, "--prompt", "t1t2t1t2", "--max-tokens", "5", "--threads", "1", "--evict", "0", "--no-fuse", "0", "--rep-pen", "1.5"]
            args_f1 = [gp, "--prompt", "t1t2t1t2", "--max-tokens", "5", "--threads", "1", "--evict", "0", "--no-fuse", "1", "--rep-pen", "1.5"]
            f0_vm = _run_cmd([JYTRON_BIN, "examples/jytron_llm.jy"] + args_f0).strip().splitlines()
            f1_vm = _run_cmd([JYTRON_BIN, "examples/jytron_llm.jy"] + args_f1).strip().splitlines()
            elf_llm = JYTRON_LLM_ELF
            if not os.path.exists(elf_llm):
                elf_llm = os.path.join(td, "jytron_llm_p5.elf")
                _run_cmd([JYTRON_BIN, "build", "examples/jytron_llm.jy", "-o", elf_llm])
            f0_emu = _run_emu(elf_llm, args_f0).strip().splitlines()
            # The synthetic attn_output tensor now uses supported Q4_K (not removed Q2_K).
            self.assertEqual(f0_vm[:5], ["10", "4", "0", "2", "10"])
            self.assertEqual(f0_vm[:5], f1_vm[:5])
            self.assertEqual(f0_vm[:5], f0_emu[:5])
            self.assertEqual(f0_vm[6:-2], f0_emu[6:-2])
            if os.path.exists(JYTRON_ASAN):
                f0_asan = _run_cmd([JYTRON_ASAN, "examples/jytron_llm.jy"] + args_f0).strip().splitlines()
                self.assertEqual(f0_vm[:-2], f0_asan[:-2])


if __name__ == "__main__":
    unittest.main()
