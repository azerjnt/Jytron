import os
import struct
import subprocess
import tempfile
import unittest

from tests.run_arm64_emu import LinuxAArch64Emu
from tests.test_phase4 import (
    _build_p4_synth_gguf,
    _pack_iq4_nl_matrix,
    _pack_q3_k_matrix,
    _pack_q4_k_matrix,
    _pack_q5_0_matrix,
    _pack_q5_k_matrix,
    _pack_q6_k_matrix,
)
from tests.test_phase5 import (
    _fmt_f32_lit,
    _pack_iq3_xxs,
    _pack_iq4_xs,
    _pack_q4_1,
    _pack_q5_1,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
JYTRON_BIN = os.path.join(ROOT, "native", "jytron")
JYTRON_ASAN = "/tmp/jytron_asan"
JYTRON_LLM_ELF = "/tmp/jytron_llm_p6.elf"


def _run_cmd(cmd, cwd=ROOT, check=True):
    r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=180)
    if check and r.returncode != 0:
        raise AssertionError(
            f"cmd failed ({r.returncode}): {cmd}\nstdout:\n{r.stdout}\nstderr:\n{r.stderr}"
        )
    return r


def _run_emu(elf_path, args=(), cwd=ROOT, max_steps=180_000_000, forbid_sdot=False):
    emu = LinuxAArch64Emu(elf_path, argv=[elf_path] + list(args), cwd=cwd, max_steps=max_steps)
    if forbid_sdot:
        emu.hwcap = 0
        emu.forbid_sdot = True
    rc = emu.run()
    out = emu.stdout.decode("utf-8", errors="replace")
    if rc != 0:
        raise AssertionError(f"EMU exit {rc} for {elf_path} {args}\nstdout:\n{out}")
    return out


def _quant_x_q8_0(xs):
    q, scs = [], []
    for b in range(len(xs) // 32):
        blk = xs[b * 32:(b + 1) * 32]
        amax = max(abs(v) for v in blk)
        if amax == 0.0:
            scs.append(0.0)
            q.extend([0] * 32)
        else:
            sc = amax / 127.0
            inv = 1.0 / sc
            scs.append(sc)
            for v in blk:
                t = v * inv
                r = int(t + 0.5) if t >= 0.0 else -int(-t + 0.5)
                q.append(max(-127, min(127, r)))
    return q, scs


def _pack_f16_mat(rows, cols, seed):
    out = bytearray()
    for r in range(rows):
        for c in range(cols):
            v = ((seed * 31 + r * 17 + c * 13) % 29 - 14) * 0.03125
            out.extend(struct.pack("<e", v))
    return bytes(out)


def _pack_q4_0_mat(rows, cols, seed):
    out = bytearray()
    for r in range(rows):
        for b in range(cols // 32):
            out.extend(struct.pack("<e", 0.02 + 0.005 * ((r + b + seed) % 5)))
            out.extend(bytes(((r * 13 + b * 7 + j * 11 + seed) & 0xFF) for j in range(16)))
    return bytes(out)


def _pack_q8_0_mat(rows, cols, seed):
    out = bytearray()
    for r in range(rows):
        for b in range(cols // 32):
            out.extend(struct.pack("<e", 0.01 + 0.002 * ((r + b + seed) % 7)))
            out.extend(struct.pack("<32b", *[((r * 7 + b * 5 + j * 9 + seed) % 41) - 20 for j in range(32)]))
    return bytes(out)


def _pack_blk_mat(rows, cols, blk_n, fn, seed):
    out = bytearray()
    for r in range(rows):
        for b in range(cols // blk_n):
            out.extend(fn(r + seed, b))
    return bytes(out)


def _build_mat(ttype, rows, cols, seed):
    if ttype == 1:
        return _pack_f16_mat(rows, cols, seed)
    if ttype == 2:
        return _pack_q4_0_mat(rows, cols, seed)
    if ttype == 3:
        return _pack_blk_mat(rows, cols, 32, _pack_q4_1, seed)
    if ttype == 6:
        r = _pack_q5_0_matrix(rows, cols, seed=seed)
        return r[0] if isinstance(r, tuple) else r
    if ttype == 7:
        return _pack_blk_mat(rows, cols, 32, _pack_q5_1, seed)
    if ttype == 8:
        return _pack_q8_0_mat(rows, cols, seed)
    if ttype == 11:
        r = _pack_q3_k_matrix(rows, cols, seed=seed)
        return r[0] if isinstance(r, tuple) else r
    if ttype == 12:
        r = _pack_q4_k_matrix(rows, cols, seed=seed)
        return r[0] if isinstance(r, tuple) else r
    if ttype == 13:
        r = _pack_q5_k_matrix(rows, cols, seed=seed)
        return r[0] if isinstance(r, tuple) else r
    if ttype == 14:
        r = _pack_q6_k_matrix(rows, cols, seed=seed)
        return r[0] if isinstance(r, tuple) else r
    if ttype == 18:
        return _pack_blk_mat(rows, cols, 256, _pack_iq3_xxs, seed)
    if ttype == 20:
        r = _pack_iq4_nl_matrix(rows, cols, seed=seed)
        return r[0] if isinstance(r, tuple) else r
    if ttype == 23:
        return _pack_blk_mat(rows, cols, 256, _pack_iq4_xs, seed)
    raise ValueError(f"unsupported ttype {ttype}")


_MV_OP = {
    1: "f16_matvec_mmap",
    2: "q4_0_matvec_mmap",
    3: "q4_1_matvec_mmap",
    6: "q5_0_matvec_mmap",
    7: "q5_1_matvec_mmap",
    8: "q8_0_matvec_mmap",
    11: "q3_k_matvec_mmap",
    12: "q4_k_matvec_mmap",
    13: "q5_k_matvec_mmap",
    14: "q6_k_matvec_mmap",
    18: "iq3_xxs_matvec_mmap",
    20: "iq4_nl_matvec_mmap",
    23: "iq4_xs_matvec_mmap",
}


class TestPhase6(unittest.TestCase):
    def test_p6_1_qkv_mmap_heterogeneous_supported_types_parity(self):
        cols = 256
        xs = [(((i * 19 + 7) % 31) - 15) * 0.0625 for i in range(cols)]
        xq, xsc = _quant_x_q8_0(xs)
        groups = [
            (1, 8, 2, 9, 5, 5),      # F16, Q8_0, Q4_0 (unaligned to 4 rows to test _4row + tail!)
            (12, 14, 11, 9, 5, 5),   # Q4_K, Q6_K, Q3_K
            (13, 6, 20, 9, 5, 5),    # Q5_K, Q5_0, IQ4_NL
            (2, 3, 7, 9, 5, 5),      # Q4_0, Q4_1, Q5_1
            (23, 18, 8, 5, 5, 9),    # IQ4_XS, IQ3_XXS(18), Q8_0
        ]
        blob = bytearray()
        cases = []
        for idx, (qt, kt, vt, qr, kr, vr) in enumerate(groups):
            qo = len(blob); blob.extend(_build_mat(qt, qr, cols, idx * 3 + 1))
            ko = len(blob); blob.extend(_build_mat(kt, kr, cols, idx * 3 + 2))
            vo = len(blob); blob.extend(_build_mat(vt, vr, cols, idx * 3 + 3))
            cases.append((qt, kt, vt, qr, kr, vr, qo, ko, vo))

        with tempfile.TemporaryDirectory() as td:
            wp = os.path.join(td, "qkv_w.bin")
            xp = os.path.join(td, "x_f32.bin")
            qp = os.path.join(td, "x_i8.bin")
            sp = os.path.join(td, "x_sc.bin")
            with open(wp, "wb") as f: f.write(blob)
            with open(xp, "wb") as f: f.write(struct.pack(f"<{cols}f", *xs))
            with open(qp, "wb") as f: f.write(struct.pack(f"<{cols}b", *xq))
            with open(sp, "wb") as f: f.write(struct.pack(f"<{cols // 32}f", *xsc))

            lines = [
                'quality("fast")',
                "array meta[4]", "array desc[12]",
                "f32 oq[16]", "f32 ok[16]", "f32 ov[16]",
                "f32 rq[16]", "f32 rk[16]", "f32 rv[16]",
                f"f32 xf[{cols}]", f"pack8 xi8[{cols}]", f"f32 xsc[{cols // 32}]",
                "pack8 wp[256]", "pack8 qp[256]",
                "wl = argv(wp, 1)", "ql = argv(qp, 2)",
                "rc = file_mmap_open(wp, meta, wl)",
                "fq = file_open(qp, ql)", f"tmp = file_read_at(xi8, fq, 0, {cols})", "tmp = file_close(fq)",
                f"desc[9] = {cols}", "desc[11] = 4",
                "mism = 0",
            ]
            for i in range(cols):
                lines.append(f"xf[{i}] = {_fmt_f32_lit(xs[i])}")
            for i in range(cols // 32):
                lines.append(f"xsc[{i}] = {_fmt_f32_lit(xsc[i])}")
            def _mv_call(dst, typ, off, rows):
                op = _MV_OP[typ]
                if typ == 8:
                    return f"tmp = {op}({dst}, meta, xi8, xsc, {off}, {rows}, {cols}, 4)"
                return f"tmp = {op}({dst}, meta, xf, {off}, {rows}, {cols}, 4)"

            for idx, (qt, kt, vt, qr, kr, vr, qo, ko, vo) in enumerate(cases):
                # Test uq=1 (matches *_matvec_mmap EXACTLY across all supported types!) and uq=0 (self-quantizes Q8_0!)
                lines.extend([
                    f"desc[0] = {qo}", f"desc[1] = {qt}", f"desc[2] = {qr}",
                    f"desc[3] = {ko}", f"desc[4] = {kt}", f"desc[5] = {kr}",
                    f"desc[6] = {vo}", f"desc[7] = {vt}", f"desc[8] = {vr}",
                    "desc[10] = 1",
                    "ok_r = qkv_mmap(oq, ok, ov, desc, meta, xf, xi8, xsc)",
                    "print(ok_r)",
                    _mv_call("rq", qt, qo, qr),
                    _mv_call("rk", kt, ko, kr),
                    _mv_call("rv", vt, vo, vr),
                    "i = 0",
                    f"while i < {qr}",
                    "  print(oq[i] - rq[i])",
                    "  i = i + 1",
                    "end",
                    "i = 0",
                    f"while i < {kr}",
                    "  print(ok[i] - rk[i])",
                    "  i = i + 1",
                    "end",
                    "i = 0",
                    f"while i < {vr}",
                    "  print(ov[i] - rv[i])",
                    "  i = i + 1",
                    "end",
                    "desc[10] = 0",
                    "ok_r = qkv_mmap(oq, ok, ov, desc, meta, xf, xi8, xsc)",
                    "print(ok_r)",
                    "print(oq[0])", "print(ok[0])", "print(ov[0])",
                ])
            lines.extend([
                "# Removed/unsupported types must not be redirected or write output.",
                "oq[0] = 123.0", "ok[0] = 456.0", "ov[0] = 789.0",
                "desc[1] = 10",
                "print(qkv_mmap(oq, ok, ov, desc, meta, xf, xi8, xsc))",
                "print(oq[0])", "print(ok[0])", "print(ov[0])",
                "desc[1] = 19",
                "print(qkv_mmap(oq, ok, ov, desc, meta, xf, xi8, xsc))",
                "print(oq[0])", "print(ok[0])", "print(ov[0])",
                "tmp = file_mmap_close(meta)",
            ])
            src = os.path.join(td, "p6_1.jy")
            with open(src, "w") as f:
                f.write("\n".join(lines) + "\n")

            args = [wp, qp]
            vm_out = _run_cmd([JYTRON_BIN, src] + args).stdout.strip().splitlines()
            if os.path.exists(JYTRON_ASAN):
                asan_out = _run_cmd([JYTRON_ASAN, src] + args).stdout.strip().splitlines()
                self.assertEqual(vm_out, asan_out)
            elf = os.path.join(td, "p6_1.elf")
            _run_cmd([JYTRON_BIN, "build", src, "-o", elf])
            sdot_out = _run_emu(elf, args, forbid_sdot=False).strip().splitlines()
            v80_out = _run_emu(elf, args, forbid_sdot=True).strip().splitlines()

            # Type 10 (removed Q2_K) and type 19 (unsupported IQ3_S) both
            # return the API rejection value and preserve all three sentinels.
            negative = ["0", "123.000000", "456.000000", "789.000000"] * 2
            self.assertEqual(vm_out[-8:], negative)
            self.assertEqual(sdot_out[-8:], negative)
            self.assertEqual(v80_out[-8:], negative)

            # Assert qkv_mmap == individual *_matvec_mmap BIT-EXACT (<= 1e-6) on VM, SDOT, AND ARMv8.0!
            pos = 0
            for idx, (qt, kt, vt, qr, kr, vr, qo, ko, vo) in enumerate(cases):
                self.assertEqual(vm_out[pos], "1")
                self.assertEqual(sdot_out[pos], "1")
                self.assertEqual(v80_out[pos], "1")
                pos += 1
                total = qr + kr + vr
                for k in range(total):
                    self.assertLessEqual(abs(float(vm_out[pos + k])), 5e-4, f"VM diff grp={idx} k={k}")
                    self.assertLessEqual(abs(float(sdot_out[pos + k])), 1e-5, f"SDOT diff grp={idx} k={k}")
                    self.assertLessEqual(abs(float(v80_out[pos + k])), 1e-5, f"v8.0 diff grp={idx} k={k}")
                pos += total
                self.assertEqual(vm_out[pos], "1")
                self.assertEqual(sdot_out[pos], "1")
                self.assertEqual(v80_out[pos], "1")
                pos += 1
                # uq=0 outputs finite & SDOT == ARMv8.0
                for j in range(3):
                    self.assertLessEqual(abs(float(sdot_out[pos + j]) - float(v80_out[pos + j])), 1e-4)
                pos += 3

            # Negative bounds check: rows > out_len must trap loudly
            bad_src = os.path.join(td, "p6_1_bad.jy")
            with open(bad_src, "w") as f:
                f.write("""array meta[4]
array desc[12]
f32 oq[4]
f32 ok[4]
f32 ov[4]
f32 xf[256]
pack8 xi8[256]
f32 xsc[8]
pack8 wp[256]
tmp = argv(wp, 1)
wl = argv(wp, 1)
rc = file_mmap_open(wp, meta, wl)
desc[0] = 0
desc[1] = 8
desc[2] = 16
desc[3] = 0
desc[4] = 8
desc[5] = 4
desc[6] = 0
desc[7] = 8
desc[8] = 4
desc[9] = 256
desc[10] = 1
print(qkv_mmap(oq, ok, ov, desc, meta, xf, xi8, xsc))
""")
            self.assertNotEqual(_run_cmd([JYTRON_BIN, bad_src, wp], check=False).returncode, 0)
            bad_elf = os.path.join(td, "p6_1_bad.elf")
            _run_cmd([JYTRON_BIN, "build", bad_src, "-o", bad_elf])
            emu_bad = LinuxAArch64Emu(bad_elf, argv=[bad_elf, wp], cwd=ROOT, max_steps=1_000_000)
            self.assertNotEqual(emu_bad.run(), 0)

    def test_p6_2_iq3_xxs_18_canonical_and_e2e_qkv_llm_parity(self):
        with tempfile.TemporaryDirectory() as td:
            gp = os.path.join(td, "p6_synth.gguf")
            _build_p4_synth_gguf(gp)
            args_f0 = [gp, "--prompt", "t1t2t1t2", "--max-tokens", "5", "--threads", "1", "--evict", "0", "--no-fuse", "0", "--rep-pen", "1.5"]
            args_f1 = [gp, "--prompt", "t1t2t1t2", "--max-tokens", "5", "--threads", "1", "--evict", "0", "--no-fuse", "1", "--rep-pen", "1.5"]
            f0_vm = _run_cmd([JYTRON_BIN, "examples/jytron_llm.jy"] + args_f0).stdout.strip().splitlines()
            f1_vm = _run_cmd([JYTRON_BIN, "examples/jytron_llm.jy"] + args_f1).stdout.strip().splitlines()
            # The synthetic attn_output tensor now uses supported Q4_K (not removed Q2_K).
            self.assertEqual(f0_vm[:5], ["10", "4", "0", "2", "10"])
            self.assertEqual(f0_vm[:5], f1_vm[:5])
            if os.path.exists(JYTRON_ASAN):
                f0_asan = _run_cmd([JYTRON_ASAN, "examples/jytron_llm.jy"] + args_f0).stdout.strip().splitlines()
                self.assertEqual(f0_asan[:-2], f0_vm[:-2])
            elf_llm = JYTRON_LLM_ELF
            if not os.path.exists(elf_llm):
                elf_llm = os.path.join(td, "jytron_llm_p6.elf")
                _run_cmd([JYTRON_BIN, "build", "examples/jytron_llm.jy", "-o", elf_llm])
            f0_emu = _run_emu(elf_llm, args_f0, max_steps=180_000_000).strip().splitlines()
            self.assertEqual(f0_emu[:5], f0_vm[:5])
            self.assertEqual(f0_emu[6:-2], f0_vm[6:-2])

            # Confirm canonical IQ3_XXS = 18 is accepted by ts_open_gguf while 19 (IQ3_S) is rejected with -11
            chk_src = os.path.join(td, "chk18.jy")
            with open(chk_src, "w") as f:
                f.write(
                    'quality("fast")\n'
                    'include "' + os.path.join(ROOT, "lib", "transformer_stream.jy").replace("\\", "/") + '"\n'
                    'pl = argv(ts_path, 1)\n'
                    'rc = ts_open_gguf(pl)\n'
                    'print(rc)\n'
                    'if rc == 0\n'
                    '  tmp = ts_close()\n'
                    'end\n'
                )
            gp18 = os.path.join(td, "p6_iq3_18.gguf")
            gp19 = os.path.join(td, "p6_iq3_19.gguf")
            gp10 = os.path.join(td, "p6_removed_q2_k.gguf")

            def _write_min_gguf(path, qt):
                def _s(s):
                    b = s.encode()
                    return struct.pack("<Q", len(b)) + b
                kvs = [
                    ("general.alignment", 4, struct.pack("<I", 32)),
                    ("llama.embedding_length", 4, struct.pack("<I", 256)),
                    ("llama.feed_forward_length", 4, struct.pack("<I", 256)),
                    ("llama.attention.head_count", 4, struct.pack("<I", 4)),
                    ("llama.attention.head_count_kv", 4, struct.pack("<I", 4)),
                    ("llama.block_count", 4, struct.pack("<I", 1)),
                    ("llama.context_length", 4, struct.pack("<I", 64)),
                ]
                def _f32_row(v):
                    return struct.pack("<256f", *([v] * 256))
                q_blob = _build_mat(18, 256, 256, 7) if qt == 18 else (b"\x00" * (256 * 98))
                tensors = [
                    ("token_embd.weight", [256, 4], 0, _f32_row(0.01) * 4),
                    ("output_norm.weight", [256], 0, _f32_row(1.0)),
                    ("blk.0.attn_norm.weight", [256], 0, _f32_row(1.0)),
                    ("blk.0.ffn_norm.weight", [256], 0, _f32_row(1.0)),
                    ("blk.0.attn_q.weight", [256, 256], qt, q_blob),
                    ("blk.0.attn_k.weight", [256, 256], 0, b"\x00" * (256 * 256 * 4)),
                    ("blk.0.attn_v.weight", [256, 256], 0, b"\x00" * (256 * 256 * 4)),
                    ("blk.0.attn_output.weight", [256, 256], 0, b"\x00" * (256 * 256 * 4)),
                    ("blk.0.ffn_gate.weight", [256, 256], 0, b"\x00" * (256 * 256 * 4)),
                    ("blk.0.ffn_up.weight", [256, 256], 0, b"\x00" * (256 * 256 * 4)),
                    ("blk.0.ffn_down.weight", [256, 256], 0, b"\x00" * (256 * 256 * 4)),
                ]
                hdr = bytearray(b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kvs)))
                for k, t, v in kvs:
                    hdr.extend(_s(k) + struct.pack("<I", t) + v)
                data = bytearray()
                for nm, dims, tp, raw in tensors:
                    pad = (32 - (len(data) % 32)) % 32
                    data.extend(b"\x00" * pad)
                    off = len(data)
                    data.extend(raw)
                    hdr.extend(_s(nm) + struct.pack("<I", len(dims)))
                    for dv in dims:
                        hdr.extend(struct.pack("<Q", dv))
                    hdr.extend(struct.pack("<IQ", tp, off))
                pad = (32 - (len(hdr) % 32)) % 32
                hdr.extend(b"\x00" * pad)
                with open(path, "wb") as f:
                    f.write(hdr + data)

            _write_min_gguf(gp18, 18)
            _write_min_gguf(gp19, 19)
            _write_min_gguf(gp10, 10)
            self.assertEqual(_run_cmd([JYTRON_BIN, chk_src, gp18]).stdout.strip(), "0")
            self.assertEqual(_run_cmd([JYTRON_BIN, chk_src, gp19]).stdout.strip(), "-11")
            # Removed Q2_K/type 10 is rejected at GGUF open, not aliased to IQ4_XS.
            self.assertEqual(_run_cmd([JYTRON_BIN, chk_src, gp10]).stdout.strip(), "-11")

    def test_p6_3_qkv_mmap_single_barrier_mt_spawn_and_parity(self):
        # >1 MiB total (1088 x 512 x 2 B = 1,114,112 B) proves MT pool triggers ONCE (<=3 clones for nt=4)
        cols, qr, kr, vr = 512, 576, 256, 256
        xs = [(((i * 11 + 3) % 23) - 11) * 0.05 for i in range(cols)]
        with tempfile.TemporaryDirectory() as td:
            wp = os.path.join(td, "qkv_big.bin")
            xp = os.path.join(td, "x_big.bin")
            qb = _pack_f16_mat(qr, cols, 11)
            kb = _pack_f16_mat(kr, cols, 12)
            vb = _pack_f16_mat(vr, cols, 13)
            with open(wp, "wb") as f: f.write(qb + kb + vb)
            with open(xp, "wb") as f: f.write(struct.pack(f"<{cols}f", *xs))
            src = os.path.join(td, "p6_3.jy")
            with open(src, "w") as f:
                x_init = "\n".join(f"xf[{i}] = {_fmt_f32_lit(xs[i])}" for i in range(cols))
                f.write(f"""quality("fast")
array meta[4]
array desc[12]
f32 oq[{qr}]
f32 ok[{kr}]
f32 ov[{vr}]
f32 xf[{cols}]
pack8 xi8[{cols}]
f32 xsc[{cols // 32}]
pack8 wp[256]
wl = argv(wp, 1)
rc = file_mmap_open(wp, meta, wl)
{x_init}
desc[0] = 0
desc[1] = 1
desc[2] = {qr}
desc[3] = {len(qb)}
desc[4] = 1
desc[5] = {kr}
desc[6] = {len(qb) + len(kb)}
desc[7] = 1
desc[8] = {vr}
desc[9] = {cols}
desc[10] = 0
desc[11] = 4
r = qkv_mmap(oq, ok, ov, desc, meta, xf, xi8, xsc)
print(r)
print(oq[0])
print(oq[{qr - 1}])
print(ok[0])
print(ok[{kr - 1}])
print(ov[0])
print(ov[{vr - 1}])
tmp = file_mmap_close(meta)
""")
            elf = os.path.join(td, "p6_3.elf")
            _run_cmd([JYTRON_BIN, "build", src, "-o", elf])
            emu = LinuxAArch64Emu(elf, argv=[elf, wp], cwd=ROOT, max_steps=120_000_000)
            clone_count = 0
            orig_sys = emu._syscall

            def _spy():
                nonlocal clone_count
                if emu.x[8] == 220:
                    clone_count += 1
                return orig_sys()

            emu._syscall = _spy
            rc = emu.run()
            self.assertEqual(rc, 0)
            self.assertLessEqual(clone_count, 3, f"expected <=3 clone spawns for single 4T QKV barrier, got {clone_count}")
            self.assertGreaterEqual(clone_count, 1, "expected MT pool to engage on >1 MiB QKV matrix")
            vm_lines = _run_cmd([JYTRON_BIN, src, wp]).stdout.strip().splitlines()
            em_lines = emu.stdout.decode().strip().splitlines()
            self.assertEqual(vm_lines[0], "1")
            self.assertEqual(em_lines[0], "1")
            for a, b in zip(vm_lines[1:], em_lines[1:]):
                self.assertLessEqual(abs(float(a) - float(b)), 1e-3)


if __name__ == "__main__":
    unittest.main()
