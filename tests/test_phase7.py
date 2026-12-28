import math
import os
import re
import struct
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tests"))
import run_arm64_emu  # noqa: E402

JY = os.path.join(ROOT, "native", "jytron")
SELFHOST_SRC = os.path.join(ROOT, "selfhost", "jytronc.jy")


def _f16_bits(x: float) -> int:
    return struct.unpack("<H", struct.pack("<e", x))[0]


def _f32_bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", x))[0]


def _f64_bits(x: float) -> int:
    return struct.unpack("<Q", struct.pack("<d", x))[0]


def _pack_q8_0_row(vals):
    assert len(vals) % 32 == 0
    out = bytearray()
    for b in range(0, len(vals), 32):
        blk = vals[b : b + 32]
        amax = max(abs(v) for v in blk)
        sc = amax / 127.0 if amax > 0 else 0.0
        sc_h = struct.unpack("<H", struct.pack("<e", sc))[0]
        out += struct.pack("<H", sc_h)
        if sc == 0.0:
            out += b"\x00" * 32
        else:
            inv = 1.0 / struct.unpack("<e", struct.pack("<H", sc_h))[0]
            qs = [max(-127, min(127, int(round(v * inv)))) for v in blk]
            out += struct.pack("<32b", *qs)
    return bytes(out)


def _dequant_q8_0_row(raw: bytes, cols: int):
    out = []
    pos = 0
    for _ in range(cols // 32):
        sc = struct.unpack("<e", raw[pos : pos + 2])[0]
        qs = struct.unpack("<32b", raw[pos + 2 : pos + 34])
        pos += 34
        out.extend(q * sc for q in qs)
    return out


def _fmt_f32_inits(name: str, vals):
    lines = []
    for i, v in enumerate(vals):
        lines.append(f"{name}[{i}] = {v!r}")
    return lines


def _ensure_stage1():
    p = "/tmp/jyc_p7/stage1.elf"
    if not os.path.exists(p) or os.path.getmtime(p) < os.path.getmtime(SELFHOST_SRC):
        os.makedirs("/tmp/jyc_p7", exist_ok=True)
        subprocess.run([JY, "build", SELFHOST_SRC, "-o", p], check=True)
    return p


class TestPhase7SelfhostParity(unittest.TestCase):
    def test_p7_1_all_tr_exprs_present_in_selfhost(self):
        with open(os.path.join(ROOT, "native", "jytron.c")) as f:
            c_src = f.read()
        m = re.search(r"static const TrSpec TR_EXPRS\[\] = \{(.*?)\};", c_src, re.S)
        self.assertIsNotNone(m)
        tr_ops = re.findall(r'\{"([^"]+)"', m.group(1))
        # Stage 0 / VM and selfhost/jytronc.jy share full builtin parity,
        # including the process-dispatch builtin added in Phase 3.
        # Q2_K/type 10 was removed from the builtin table; jtq2_matvec_range_mmap brings total to 72.
        self.assertEqual(len(tr_ops), 72)
        self.assertNotIn("q2_k_matvec_mmap", tr_ops)
        self.assertIn("jtq2_matvec_mmap", tr_ops)
        self.assertIn("jtq2_matvec_range_mmap", tr_ops)
        self.assertIn("execve", tr_ops)
        self.assertIn("spawn", tr_ops)
        with open(SELFHOST_SRC) as f:
            sh_src = f.read()
        missing = [op for op in tr_ops if f'"{op}"' not in sh_src]
        self.assertEqual(missing, [], f"Missing TR_EXPRS in selfhost/jytronc.jy: {missing}")

    def test_p7_2_selfhost_15_builtins_end_to_end_and_q8_supported_types(self):
        s1 = _ensure_stage1()
        with tempfile.TemporaryDirectory(prefix="jyc_p7_b_") as wd:
            # Build weight file:
            #   off=0:    F16 rms weight (32 floats)
            #   off=64:   F32 rms weight (32 floats)
            #   off=192:  Q8_0 matrix 2x32 (2 * 34 = 68 bytes)
            #   off=260:  Q8_0 K matrix 1x32 (34 bytes)
            #   off=294:  Q8_0 V matrix 1x32 (34 bytes)
            w_f32 = [0.5 + 0.02 * i for i in range(32)]
            w_f16 = [struct.unpack("<e", struct.pack("<e", v))[0] for v in w_f32]
            w_q = [
                [math.sin(0.2 * j + 0.1) for j in range(32)],
                [math.cos(0.15 * j - 0.3) for j in range(32)],
            ]
            w_k = [[math.sin(0.3 * j + 0.5) for j in range(32)]]
            w_v = [[math.cos(0.25 * j + 0.2) for j in range(32)]]
            raw_wq = _pack_q8_0_row(w_q[0]) + _pack_q8_0_row(w_q[1])
            raw_wk = _pack_q8_0_row(w_k[0])
            raw_wv = _pack_q8_0_row(w_v[0])
            wbytes = (
                struct.pack("<32H", *[_f16_bits(v) for v in w_f16])
                + struct.pack("<32f", *w_f32)
                + raw_wq
                + raw_wk
                + raw_wv
            )
            wpath = os.path.join(wd, "w.bin")
            with open(wpath, "wb") as f:
                f.write(wbytes)
            wp_b = wpath.encode("ascii")

            outp = os.path.join(wd, "wr.bin")
            op_b = outp.encode("ascii")

            x_vals = [math.sin(0.17 * i + 0.4) * 1.3 for i in range(32)]
            x2_vals = [math.cos(0.13 * i - 0.2) * 0.9 for i in range(32)]
            gate_vals = [math.sin(0.31 * i - 0.5) * 2.0 for i in range(32)]
            up_vals = [math.cos(0.29 * i + 0.1) * 1.5 for i in range(32)]
            eps = 1e-5
            eps_bits = _f64_bits(eps)

            # Python refs
            rms_inv = 1.0 / math.sqrt(sum(v * v for v in x_vals) / 32.0 + eps)
            ref_rn_f32 = [x_vals[i] * rms_inv * w_f32[i] for i in range(32)]
            ref_rn_f16 = [x_vals[i] * rms_inv * w_f16[i] for i in range(32)]
            ref_rn_amax = max(abs(v) for v in ref_rn_f32)
            ref_rn_sc = ref_rn_amax / 127.0
            ref_rn_q8 = [
                max(-127, min(127, int(math.floor(v / ref_rn_sc + 0.5)) if v >= 0 else -int(math.floor(-v / ref_rn_sc + 0.5))))
                for v in ref_rn_f32
            ]

            ref_sw_silu = [(gate_vals[i] / (1.0 + math.exp(-gate_vals[i]))) * up_vals[i] for i in range(32)]
            ref_sw_amax = max(abs(v) for v in ref_sw_silu)
            ref_sw_sc = ref_sw_amax / 127.0

            dq_q = [_dequant_q8_0_row(raw_wq[r * 34 : (r + 1) * 34], 32) for r in range(2)]
            dq_k = [_dequant_q8_0_row(raw_wk, 32)]
            dq_v = [_dequant_q8_0_row(raw_wv, 32)]
            ref_gm = [
                sum(dq_q[0][j] * x_vals[j] for j in range(32)),
                sum(dq_q[1][j] * x_vals[j] for j in range(32)),
                sum(dq_q[0][j] * x2_vals[j] for j in range(32)),
                sum(dq_q[1][j] * x2_vals[j] for j in range(32)),
            ]
            ref_qk = [
                sum(dq_q[0][j] * x_vals[j] for j in range(32)),
                sum(dq_q[1][j] * x_vals[j] for j in range(32)),
                sum(dq_k[0][j] * x_vals[j] for j in range(32)),
                sum(dq_v[0][j] * x_vals[j] for j in range(32)),
            ]

            # GQA ref (d=64, nh=2, nkv=1, hd=32, ms=4, pos=1, layer=0)
            q_gqa = [math.sin(0.11 * i) for i in range(64)]
            k_pos = [
                [math.cos(0.13 * i + 0.2) for i in range(32)],
                [math.sin(0.19 * i - 0.1) for i in range(32)],
            ]
            v_pos = [
                [math.sin(0.07 * i + 0.3) for i in range(32)],
                [math.cos(0.09 * i - 0.4) for i in range(32)],
            ]

            def gqa_ref(mode):
                k_d, v_d = [], []
                for t in range(2):
                    if mode == 0:
                        k_d.append([struct.unpack("<e", struct.pack("<e", z))[0] for z in k_pos[t]])
                        v_d.append([struct.unpack("<e", struct.pack("<e", z))[0] for z in v_pos[t]])
                    elif mode == 1:
                        ks = max(abs(z) for z in k_pos[t]) / 127.0
                        vs = max(abs(z) for z in v_pos[t]) / 127.0
                        k_d.append([max(-127, min(127, int(round(z / ks)))) * ks for z in k_pos[t]])
                        v_d.append([max(-127, min(127, int(round(z / vs)))) * vs for z in v_pos[t]])
                    else:
                        ks = max(abs(z) for z in k_pos[t]) / 7.0
                        vs = max(abs(z) for z in v_pos[t]) / 7.0
                        k_d.append([(max(0, min(15, int(round(z / ks)) + 8)) - 8) * ks for z in k_pos[t]])
                        v_d.append([(max(0, min(15, int(round(z / vs)) + 8)) - 8) * vs for z in v_pos[t]])
                out = [0.0] * 64
                inv_sq = 1.0 / math.sqrt(32.0)
                for h in range(2):
                    qh = q_gqa[h * 32 : (h + 1) * 32]
                    sc = [sum(qh[j] * k_d[t][j] for j in range(32)) * inv_sq for t in range(2)]
                    mx = max(sc)
                    ex = [math.exp(s - mx) for s in sc]
                    se = sum(ex)
                    for j in range(32):
                        out[h * 32 + j] = (ex[0] / se) * v_d[0][j] + (ex[1] / se) * v_d[1][j]
                return out

            ref_gqa0 = gqa_ref(0)
            ref_gqa1 = gqa_ref(1)
            ref_gqa2 = gqa_ref(2)

            # Build KV cache blobs (FP16, INT8 G=32, INT4 G=32) for layer=0, ms=4, kv_dim=32
            kv_k0 = bytearray()
            kv_v0 = bytearray()
            kv_k1 = bytearray()
            kv_v1 = bytearray()
            kv_ks1 = []
            kv_vs1 = []
            kv_k2 = bytearray()
            kv_v2 = bytearray()
            kv_ks2 = []
            kv_vs2 = []
            for t in range(2):
                kv_k0 += struct.pack("<32H", *[_f16_bits(z) for z in k_pos[t]])
                kv_v0 += struct.pack("<32H", *[_f16_bits(z) for z in v_pos[t]])
                ks = max(abs(z) for z in k_pos[t]) / 127.0
                vs = max(abs(z) for z in v_pos[t]) / 127.0
                kv_ks1.append(ks)
                kv_vs1.append(vs)
                kv_k1 += struct.pack("<32b", *[max(-127, min(127, int(round(z / ks)))) for z in k_pos[t]])
                kv_v1 += struct.pack("<32b", *[max(-127, min(127, int(round(z / vs)))) for z in v_pos[t]])
                ks4 = max(abs(z) for z in k_pos[t]) / 7.0
                vs4 = max(abs(z) for z in v_pos[t]) / 7.0
                kv_ks2.append(ks4)
                kv_vs2.append(vs4)
                kq4 = [max(0, min(15, int(round(z / ks4)) + 8)) for z in k_pos[t]]
                vq4 = [max(0, min(15, int(round(z / vs4)) + 8)) for z in v_pos[t]]
                for j in range(0, 32, 2):
                    kv_k2.append(kq4[j] | (kq4[j + 1] << 4))
                    kv_v2.append(vq4[j] | (vq4[j + 1] << 4))

            # Build Jytron program
            prog = [
                f"pack8 op[{len(op_b)+1}]",
                *[f"op[{i}] = {b}" for i, b in enumerate(op_b)],
                f"op[{len(op_b)}] = 0",
                "pack8 wb[16]",
                *[f"wb[{i}] = {65+i}" for i in range(16)],
                f"fdw = file_open_wr(op, {len(op_b)})",
                "print(file_write_at(wb, fdw, 0, 16))",
                "cl = file_close(fdw)",
                f"pack8 wp[{len(wp_b)+1}]",
                *[f"wp[{i}] = {b}" for i, b in enumerate(wp_b)],
                f"wp[{len(wp_b)}] = 0",
                "array meta[4]",
                f"print(file_mmap_open(wp, meta, {len(wp_b)}))",
                "print(file_prefetch(meta, 0, 328))",
                "print(file_prefetch_sync())",
                "print(pin_big_cores(2))",
                "pack8 rb[16]",
                "print(file_pread_async(rb, meta, 0, 16))",
                "print(file_pread_wait())",
                # argmax_f
                "f32 am[5]",
                "am[0] = -1.5",
                "am[1] = 0.25",
                "am[2] = 9.75",
                "am[3] = 4.0",
                "am[4] = 9.75",
                "print(argmax_f(am, 5))",
                # stdin_line
                "pack8 sb[32]",
                "print(stdin_line(sb, 32))",
                "print(sb[0])",
                "print(sb[4])",
                # rmsnorm_q8 (F32 + do_q8=1, F16 + do_q8=0)
                "f32 x[32]",
                *_fmt_f32_inits("x", x_vals),
                "f32 ro_f[32]",
                "pack8 ro_q[32]",
                "f32 ro_s[1]",
                f"print(rmsnorm_q8(ro_f, ro_q, ro_s, x, meta, 64, 0, 32, {eps_bits}, 1))",
                "print(ro_f[0])",
                "print(ro_f[31])",
                "print(ro_s[0])",
                "print(ro_q[0])",
                f"print(rmsnorm_q8(ro_f, ro_q, ro_s, x, meta, 0, 1, 32, {eps_bits}, 0))",
                "print(ro_f[0])",
                # swiglu_q8 (flags=3: silu+q8)
                "f32 ga[32]",
                "f32 up[32]",
                *_fmt_f32_inits("ga", gate_vals),
                *_fmt_f32_inits("up", up_vals),
                "pack8 sq[32]",
                "f32 ss[1]",
                "print(swiglu_q8(ga, up, sq, ss, 32, 3))",
                "print(ga[0])",
                "print(ga[15])",
                "print(ss[0])",
                # gemm_mmap Q8_0 (supported types; Q2_K/type 10 is rejected)
                "f32 gx[64]",
                *_fmt_f32_inits("gx", x_vals),
                *[f"gx[{32+i}] = {v!r}" for i, v in enumerate(x2_vals)],
                "f32 go[4]",
                "print(gemm_mmap(go, meta, gx, 192, 2, 32, 2, 8))",
                "print(go[0])",
                "print(go[1])",
                "print(go[2])",
                "print(go[3])",
                # qkv_mmap Q8_0 with use_q8=0 (supported types; type 10 rejected)
                "array qd[12]",
                "qd[0]=192", "qd[1]=8", "qd[2]=2",
                "qd[3]=260", "qd[4]=8", "qd[5]=1",
                "qd[6]=294", "qd[7]=8", "qd[8]=1",
                "qd[9]=32", "qd[10]=0", "qd[11]=1",
                "f32 oq[2]", "f32 ok_a[1]", "f32 ov[1]",
                "pack8 xi[32]", "f32 xs[1]",
                "print(qkv_mmap(oq, ok_a, ov, qd, meta, x, xi, xs))",
                "print(oq[0])",
                "print(oq[1])",
                "print(ok_a[0])",
                "print(ov[0])",
                # gqa_attn_kv (modes 0, 1, 2)
                "array gst[56]",
                "gst[9]=64", "gst[11]=2", "gst[12]=1", "gst[20]=4", "gst[30]=0", "gst[31]=0", "gst[53]=1",
                "f32 gatt[64]", "f32 gq[64]", "f32 gsc[16]",
                *_fmt_f32_inits("gq", q_gqa),
                "pack8 kk0[256]", "pack8 vv0[256]", "f32 ks0[4]", "f32 vs0[4]",
                *[f"kk0[{i}] = {b}" for i, b in enumerate(kv_k0)],
                *[f"vv0[{i}] = {b}" for i, b in enumerate(kv_v0)],
                "print(gqa_attn_kv(gatt, gq, kk0, vv0, ks0, vs0, gsc, gst, 0, 1))",
                "print(gatt[0])",
                "print(gatt[35])",
                "gst[30]=1",
                "pack8 kk1[128]", "pack8 vv1[128]", "f32 ks1[4]", "f32 vs1[4]",
                *[f"kk1[{i}] = {b}" for i, b in enumerate(kv_k1)],
                *[f"vv1[{i}] = {b}" for i, b in enumerate(kv_v1)],
                *[f"ks1[{i}] = {v!r}" for i, v in enumerate(kv_ks1)],
                *[f"vs1[{i}] = {v!r}" for i, v in enumerate(kv_vs1)],
                "print(gqa_attn_kv(gatt, gq, kk1, vv1, ks1, vs1, gsc, gst, 0, 1))",
                "print(gatt[0])",
                "print(gatt[35])",
                "gst[30]=2",
                "pack8 kk2[64]", "pack8 vv2[64]", "f32 ks2[4]", "f32 vs2[4]",
                *[f"kk2[{i}] = {b}" for i, b in enumerate(kv_k2)],
                *[f"vv2[{i}] = {b}" for i, b in enumerate(kv_v2)],
                *[f"ks2[{i}] = {v!r}" for i, v in enumerate(kv_ks2)],
                *[f"vs2[{i}] = {v!r}" for i, v in enumerate(kv_vs2)],
                "print(gqa_attn_kv(gatt, gq, kk2, vv2, ks2, vs2, gsc, gst, 0, 1))",
                "print(gatt[0])",
                "print(gatt[35])",
                # gqa_attn_mm (mode 1 via dynamic SYS_mmap)
                "array mk[4]", "array mv[4]", "array mks[4]", "array mvs[4]", "array msc[4]",
                "z = mm_alloc_rw(mk, 128)", "z = mm_alloc_rw(mv, 128)",
                "z = mm_alloc_rw(mks, 16)", "z = mm_alloc_rw(mvs, 16)", "z = mm_alloc_rw(msc, 64)",
                "i = 0",
                "while i < 128",
                "  z = mm_u8_write(mk, i, kk1[i])",
                "  z = mm_u8_write(mv, i, vv1[i])",
                "  i = i + 1",
                "end",
                "i = 0",
                "while i < 4",
                "  z = mm_f32_write(mks, i, ks1[i])",
                "  z = mm_f32_write(mvs, i, vs1[i])",
                "  i = i + 1",
                "end",
                "gst[30]=1",
                "print(gqa_attn_mm(gatt, gq, mk, mv, mks, mvs, msc, gst, 0, 1))",
                "print(gatt[0])",
                "print(gatt[35])",
                "z = mm_free(mk)", "z = mm_free(mv)", "z = mm_free(mks)", "z = mm_free(mvs)", "z = mm_free(msc)",
                "file_mmap_close(meta)",
            ]
            src_p = os.path.join(wd, "p7.jy")
            out_e = os.path.join(wd, "p7.elf")
            with open(src_p, "w") as f:
                f.write("\n".join(prog) + "\n")
            emu = run_arm64_emu.LinuxAArch64Emu(s1, argv=[s1, src_p, "-o", out_e], cwd=wd, max_steps=300_000_000)
            rc = emu.run()
            comp_out = bytes(emu.stdout).decode(errors="replace")
            self.assertEqual(rc, 0, comp_out)
            self.assertIn("ELF written bytes:", comp_out, comp_out)

            class _StdinEmu(run_arm64_emu.LinuxAArch64Emu):
                def __init__(self, *args, stdin_bytes=b"", **kwargs):
                    super().__init__(*args, **kwargs)
                    self._stdin_buf = stdin_bytes
                    self._stdin_pos = 0

                def _syscall(self):
                    nr = run_arm64_emu.arm64_emu.s64(self._gx(8))
                    if nr == 63 and run_arm64_emu.arm64_emu.s64(self._gx(0)) == 0:
                        buf = self._gx(1)
                        cnt = max(0, run_arm64_emu.arm64_emu.s64(self._gx(2)))
                        chunk = self._stdin_buf[self._stdin_pos : self._stdin_pos + cnt]
                        self._stdin_pos += len(chunk)
                        if chunk:
                            self.mem.write_bytes(buf, chunk)
                        self._sx(0, len(chunk))
                        return False
                    return super()._syscall()

            e2 = _StdinEmu(
                out_e, argv=[out_e], cwd=wd, stdin_bytes=b"hello\r\n", max_steps=50_000_000
            )
            rc2 = e2.run()
            self.assertEqual(rc2, 0)
            lines = bytes(e2.stdout).decode().strip().splitlines()
            with open(outp, "rb") as f:
                self.assertEqual(f.read(), b"ABCDEFGHIJKLMNOP")

            idx = 0
            def nxt():
                nonlocal idx
                v = lines[idx]
                idx += 1
                return v

            self.assertEqual(nxt(), "16")  # write_at
            self.assertEqual(nxt(), "0")   # mmap_open
            self.assertEqual(nxt(), "0")   # prefetch
            self.assertEqual(nxt(), "0")   # prefetch_sync
            self.assertEqual(nxt(), "0")   # pin_big_cores
            self.assertEqual(nxt(), "0")   # pread_async
            self.assertEqual(nxt(), "16")  # pread_wait
            self.assertEqual(nxt(), "2")   # argmax_f (first max)
            self.assertEqual(nxt(), "5")   # stdin_line stripped \r\n
            self.assertEqual(nxt(), str(ord("h")))
            self.assertEqual(nxt(), str(ord("o")))
            self.assertEqual(nxt(), "0")   # rmsnorm_q8 F32
            self.assertAlmostEqual(float(nxt()), ref_rn_f32[0], delta=1e-4)
            self.assertAlmostEqual(float(nxt()), ref_rn_f32[31], delta=1e-4)
            self.assertAlmostEqual(float(nxt()), ref_rn_sc, delta=1e-4)
            q0 = int(nxt())
            if q0 >= 128:
                q0 -= 256
            self.assertLessEqual(abs(q0 - ref_rn_q8[0]), 1)
            self.assertEqual(nxt(), "0")   # rmsnorm_q8 F16
            self.assertAlmostEqual(float(nxt()), ref_rn_f16[0], delta=1e-4)
            self.assertEqual(nxt(), "0")   # swiglu_q8
            self.assertAlmostEqual(float(nxt()), ref_sw_silu[0], delta=1e-3)
            self.assertAlmostEqual(float(nxt()), ref_sw_silu[15], delta=1e-3)
            self.assertAlmostEqual(float(nxt()), ref_sw_sc, delta=1e-4)
            self.assertEqual(nxt(), "1")   # gemm_mmap Q8_0
            for rv in ref_gm:
                self.assertAlmostEqual(float(nxt()), rv, delta=5e-2)
            self.assertEqual(nxt(), "1")   # qkv_mmap Q8_0 use_q8=0
            for rv in ref_qk:
                self.assertAlmostEqual(float(nxt()), rv, delta=5e-2)
            self.assertEqual(nxt(), "0")   # gqa_attn_kv mode 0
            self.assertAlmostEqual(float(nxt()), ref_gqa0[0], delta=2e-3)
            self.assertAlmostEqual(float(nxt()), ref_gqa0[35], delta=2e-3)
            self.assertEqual(nxt(), "0")   # gqa_attn_kv mode 1
            self.assertAlmostEqual(float(nxt()), ref_gqa1[0], delta=5e-3)
            self.assertAlmostEqual(float(nxt()), ref_gqa1[35], delta=5e-3)
            self.assertEqual(nxt(), "0")   # gqa_attn_kv mode 2
            self.assertAlmostEqual(float(nxt()), ref_gqa2[0], delta=5e-3)
            self.assertAlmostEqual(float(nxt()), ref_gqa2[35], delta=5e-3)
            self.assertEqual(nxt(), "0")   # gqa_attn_mm mode 1
            self.assertAlmostEqual(float(nxt()), ref_gqa1[0], delta=5e-3)
            self.assertAlmostEqual(float(nxt()), ref_gqa1[35], delta=5e-3)
            self.assertEqual(idx, len(lines))

    def test_p7_3_selfhost_ro_pool_exceeds_256k_limit(self):
        s1 = _ensure_stage1()
        with tempfile.TemporaryDirectory(prefix="jyc_p7_ro_") as wd:
            # 320 KiB of distinct string literals (> old 262,144 B ro/pool limit!)
            chunk = "A" * 3190
            prog = ["pack8 buf[4096]"]
            prog += [f'str_put(buf, 0, "{chunk}_{i:03d}")' for i in range(100)]
            prog.append('print("RO_BIG_OK")')
            src_p = os.path.join(wd, "bigro.jy")
            out_e = os.path.join(wd, "bigro.elf")
            with open(src_p, "w") as f:
                f.write("\n".join(prog) + "\n")
            emu = run_arm64_emu.LinuxAArch64Emu(s1, argv=[s1, src_p, "-o", out_e], cwd=wd, max_steps=300_000_000)
            rc = emu.run()
            comp_out = bytes(emu.stdout).decode(errors="replace")
            self.assertEqual(rc, 0, comp_out)
            self.assertIn("ELF written bytes:", comp_out, comp_out)
            sz = os.path.getsize(out_e)
            self.assertGreater(sz, 300_000)
            e2 = run_arm64_emu.LinuxAArch64Emu(out_e, argv=[out_e], cwd=wd, max_steps=5_000_000)
            self.assertEqual(e2.run(), 0)
            self.assertEqual(bytes(e2.stdout).decode(), "RO_BIG_OK\n")

    def test_p7_4_removed_q2_k_rejected_by_selfhost_aot(self):
        s1 = _ensure_stage1()
        with tempfile.TemporaryDirectory(prefix="jyc_p7_q2k_") as wd:
            raw = os.path.join(wd, "removed_q2_k.bin")
            with open(raw, "wb") as f:
                f.write(bytes(256))
            src_p = os.path.join(wd, "reject.jy")
            out_e = os.path.join(wd, "reject.elf")
            with open(src_p, "w") as f:
                f.write('''pack8 p[256]
array mm[4]
array qd[12]
f32 out[1]
f32 x[256]
f32 oq[1]
f32 ok[1]
f32 ov[1]
pack8 xi[256]
f32 xs[8]
fn run_test()
  n = argv(p, 1)
  rc = file_mmap_open(p, mm, n)
  if rc != 0
    return 2
  end
  out[0] = 123.0
  # Unsupported types return 0 and leave the destination untouched.
  r = gemm_mmap(out, mm, x, 0, 1, 256, 1, 10)
  print(r)
  print(out[0])
  qd[0] = 0
  qd[1] = 10
  qd[2] = 1
  qd[3] = 0
  qd[4] = 10
  qd[5] = 1
  qd[6] = 0
  qd[7] = 10
  qd[8] = 1
  qd[9] = 256
  qd[10] = 0
  qd[11] = 1
  oq[0] = 123.0
  ok[0] = 456.0
  ov[0] = 789.0
  qr = qkv_mmap(oq, ok, ov, qd, mm, x, xi, xs)
  print(qr)
  print(oq[0])
  print(ok[0])
  print(ov[0])
  tmp = file_mmap_close(mm)
  return 0
end
run_test()
''')
            emu = run_arm64_emu.LinuxAArch64Emu(
                s1, argv=[s1, src_p, "-o", out_e], cwd=wd, max_steps=300_000_000
            )
            rc = emu.run()
            self.assertEqual(rc, 0, bytes(emu.stdout).decode(errors="replace"))
            self.assertTrue(os.path.isfile(out_e))
            e2 = run_arm64_emu.LinuxAArch64Emu(
                out_e, argv=[out_e, raw], cwd=wd, max_steps=50_000_000
            )
            self.assertEqual(e2.run(), 0, bytes(e2.stdout).decode(errors="replace"))
            lines = bytes(e2.stdout).decode().strip().splitlines()
            self.assertEqual(len(lines), 6, lines)
            self.assertEqual(
                [float(line) for line in lines],
                [0.0, 123.0, 0.0, 123.0, 456.0, 789.0],
            )


if __name__ == "__main__":
    unittest.main()
