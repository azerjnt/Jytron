import math
import os
import struct
import subprocess
import tempfile
import unittest

from tests.run_arm64_emu import LinuxAArch64Emu

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
JYTRON_BIN = os.path.join(REPO_ROOT, "native", "jytron")
JYTRON_ASAN = "/tmp/jytron_asan"


def _f32_to_f16_bits(v: float) -> int:
    return struct.unpack("<H", struct.pack("<e", v))[0]


def _f16_bits_to_f32(h: int) -> float:
    return struct.unpack("<e", struct.pack("<H", h & 0xFFFF))[0]


def _pack_f16_matrix(rows: int, cols: int, seed: int = 1):
    raw = bytearray()
    mat = []
    for r in range(rows):
        row = []
        for c in range(cols):
            val = ((r * 13 + c * 7 + seed * 3) % 19 - 9) * 0.125
            h = _f32_to_f16_bits(val)
            raw += struct.pack("<H", h)
            row.append(_f16_bits_to_f32(h))
        mat.append(row)
    return bytes(raw), mat


def _pack_q4_0_matrix(rows: int, cols: int, seed: int = 2):
    assert cols % 32 == 0
    raw = bytearray()
    mat = []
    for r in range(rows):
        row = []
        for b in range(cols // 32):
            d = 0.0625 * (1 + ((r + b + seed) % 4))
            dh = _f32_to_f16_bits(d)
            d_rt = _f16_bits_to_f32(dh)
            qs = bytearray(16)
            vals = [0.0] * 32
            for j in range(16):
                q0 = (r * 3 + b * 5 + j * 2 + seed) % 16
                q1 = (r * 7 + b * 3 + j * 5 + seed + 1) % 16
                qs[j] = q0 | (q1 << 4)
                vals[j] = (q0 - 8) * d_rt
                vals[j + 16] = (q1 - 8) * d_rt
            raw += struct.pack("<H", dh) + qs
            row.extend(vals)
        mat.append(row)
    return bytes(raw), mat


def _pack_q8_0_matrix(rows: int, cols: int, seed: int = 3):
    assert cols % 32 == 0
    raw = bytearray()
    mat = []
    for r in range(rows):
        row = []
        for b in range(cols // 32):
            d = 0.03125 * (1 + ((r * 3 + b + seed) % 5))
            dh = _f32_to_f16_bits(d)
            d_rt = _f16_bits_to_f32(dh)
            qs = bytearray(32)
            for j in range(32):
                qv = ((r * 11 + b * 7 + j * 13 + seed) % 63) - 31
                qs[j] = qv & 0xFF
                row.append(qv * d_rt)
            raw += struct.pack("<H", dh) + qs
        mat.append(row)
    return bytes(raw), mat


def _pack_q2_k_matrix(rows: int, cols: int, seed: int = 4):
    assert cols % 256 == 0
    raw = bytearray()
    mat = []
    for r in range(rows):
        row = []
        for b in range(cols // 256):
            scales = bytearray(16)
            qs = bytearray(64)
            d = 0.0625 * (1 + ((r + b + seed) % 3))
            dm = 0.03125 * (1 + ((r * 2 + b + seed) % 3))
            dh = _f32_to_f16_bits(d)
            dmh = _f32_to_f16_bits(dm)
            d_rt = _f16_bits_to_f32(dh)
            dm_rt = _f16_bits_to_f32(dmh)
            for isc in range(16):
                sc = 1 + ((r + b * 3 + isc + seed) % 7)
                mn = (r * 2 + b + isc * 3 + seed) % 5
                scales[isc] = (sc & 15) | ((mn & 15) << 4)
            for n in range(2):
                qbase = n * 32
                for l in range(32):
                    byte = 0
                    for k in range(4):
                        q = (r + b + n * 7 + l * 3 + k + seed) % 4
                        byte |= (q << (2 * k))
                    qs[qbase + l] = byte
            raw += scales + qs + struct.pack("<HH", dh, dmh)
            # Exact Q2_K dequant matching GGUF / jy_dequant_blk_f32
            is_idx = 0
            for n in range(2):
                qb = qs[n * 32 : (n + 1) * 32]
                for shift in (0, 2, 4, 6):
                    for half in (0, 16):
                        scb = scales[is_idx]
                        is_idx += 1
                        dl = d_rt * (scb & 15)
                        ml = dm_rt * (scb >> 4)
                        for l in range(16):
                            q = (qb[half + l] >> shift) & 3
                            row.append(dl * q - ml)
        mat.append(row)
    return bytes(raw), mat


def _build_minimal_gguf(tensors, kv_entries, align=32):
    out = bytearray()
    out += b"GGUF"
    out += struct.pack("<IQQ", 3, len(tensors), len(kv_entries))

    def put_str(s: str):
        b = s.encode("utf-8")
        out.extend(struct.pack("<Q", len(b)) + b)

    for k, vtype, val in kv_entries:
        put_str(k)
        out += struct.pack("<I", vtype)
        if vtype == 4:  # UINT32
            out += struct.pack("<I", val)
        elif vtype == 6:  # FLOAT32
            out += struct.pack("<f", val)
        elif vtype == 8:  # STRING
            put_str(val)

    data = bytearray()
    for name, dims, ttype, raw_bytes in tensors:
        while len(data) % align != 0:
            data += b"\x00"
        off = len(data)
        data += raw_bytes
        put_str(name)
        out += struct.pack("<I", len(dims))
        for dm in dims:
            out += struct.pack("<Q", dm)
        out += struct.pack("<IQ", ttype, off)

    while len(out) % align != 0:
        out += b"\x00"
    out += data
    return bytes(out)


def _run_vm_asan_aot(src: str, args=(), max_steps=50_000_000):
    with tempfile.TemporaryDirectory() as td:
        src_p = os.path.join(td, "prog.jy")
        elf_p = os.path.join(td, "prog.elf")
        with open(src_p, "w", encoding="utf-8") as f:
            f.write(src)
        vm_cmd = [JYTRON_BIN, src_p, *args]
        vm = subprocess.run(vm_cmd, capture_output=True, text=True, timeout=60, cwd=REPO_ROOT)
        if vm.returncode != 0:
            raise AssertionError(f"VM failed rc={vm.returncode}\nSTDERR:\n{vm.stderr}\nSTDOUT:\n{vm.stdout}")
        if os.path.exists(JYTRON_ASAN):
            as_cmd = [JYTRON_ASAN, src_p, *args]
            asn = subprocess.run(as_cmd, capture_output=True, text=True, timeout=90, cwd=REPO_ROOT)
            if asn.returncode != 0:
                raise AssertionError(f"ASan failed rc={asn.returncode}\nSTDERR:\n{asn.stderr}\nSTDOUT:\n{asn.stdout}")
        bld = subprocess.run([JYTRON_BIN, "build", src_p, "-o", elf_p], capture_output=True, text=True, timeout=60, cwd=REPO_ROOT)
        if bld.returncode != 0:
            raise AssertionError(f"build failed rc={bld.returncode}\nSTDERR:\n{bld.stderr}\nSTDOUT:\n{bld.stdout}")
        emu = LinuxAArch64Emu(elf_p, argv=["prog.elf", *args], max_steps=max_steps)
        rc = emu.run()
        if rc != 0:
            raise AssertionError(f"AOT emu failed rc={rc}\nSTDOUT:\n{emu.stdout.decode('utf-8', 'replace')}")
        return vm.stdout.strip().splitlines(), emu.stdout.decode("utf-8", "replace").strip().splitlines()


class Phase2Tests(unittest.TestCase):
    def test_p2_1_gemm_mmap_f16_q4_0_q8_0_q2_k_parity(self):
        rows, cols, m_tok = 17, 256, 5
        f16_b, f16_w = _pack_f16_matrix(rows, cols, seed=1)
        q4_b, q4_w = _pack_q4_0_matrix(rows, cols, seed=2)
        q8_b, q8_w = _pack_q8_0_matrix(rows, cols, seed=3)
        q2_b, q2_w = _pack_q2_k_matrix(rows, cols, seed=4)
        blob = f16_b + q4_b + q8_b + q2_b
        off_f16 = 0
        off_q4 = len(f16_b)
        off_q8 = off_q4 + len(q4_b)
        off_q2 = off_q8 + len(q8_b)

        xs = [[math.sin((m + 1) * 0.37 + c * 0.05) for c in range(cols)] for m in range(m_tok)]
        ref = {}
        for name, w in [("f16", f16_w), ("q4", q4_w), ("q8", q8_w), ("q2", q2_w)]:
            ref[name] = [
                sum(xs[m][c] * w[r][c] for c in range(cols))
                for m in range(m_tok)
                for r in range(rows)
            ]

        xin_init = "\n  ".join(
            f"xin[{m * cols + c}] = {xs[m][c]:.8f}"
            for m in range(m_tok)
            for c in range(cols)
        )
        with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as tf:
            tf.write(blob)
            bin_path = tf.name
        try:
            src = f"""
pack8 pbuf[256]
array mm[4]
f32 xin[{m_tok * cols}]
f32 yout[{m_tok * rows}]

fn run_test()
  n = argv(pbuf, 1)
  rc = file_mmap_open(pbuf, mm, n)
  if rc != 0
    return 1
  end
  {xin_init}
  # Unsupported ttype must return 0 cleanly
  r_bad = gemm_mmap(yout, mm, xin, 0, {rows}, {cols}, {m_tok}, 99)
  print(r_bad)
  # m_tok=1 check on Q2_K
  r1 = gemm_mmap(yout, mm, xin, {off_q2}, {rows}, {cols}, 1, 10)
  print(r1)
  print(yout[0])
  print(yout[16])
  # F16, Q4_0, Q8_0, Q2_K with m_tok=5 (exercises 4-row + tail + Q2_K PRFM)
  rf = gemm_mmap(yout, mm, xin, {off_f16}, {rows}, {cols}, {m_tok}, 1)
  print(rf)
  i = 0
  while i < {m_tok * rows}
    print(yout[i])
    i = i + 1
  end
  r4 = gemm_mmap(yout, mm, xin, {off_q4}, {rows}, {cols}, {m_tok}, 2)
  print(r4)
  i = 0
  while i < {m_tok * rows}
    print(yout[i])
    i = i + 1
  end
  r8 = gemm_mmap(yout, mm, xin, {off_q8}, {rows}, {cols}, {m_tok}, 8)
  print(r8)
  i = 0
  while i < {m_tok * rows}
    print(yout[i])
    i = i + 1
  end
  r2 = gemm_mmap(yout, mm, xin, {off_q2}, {rows}, {cols}, {m_tok}, 10)
  print(r2)
  i = 0
  while i < {m_tok * rows}
    print(yout[i])
    i = i + 1
  end
  tmp = file_mmap_close(mm)
  return 0
end
_rc = run_test()
"""
            vm_lines, aot_lines = _run_vm_asan_aot(src, [bin_path], max_steps=120_000_000)
            self.assertEqual(int(vm_lines[0]), 0)
            self.assertEqual(int(aot_lines[0]), 0)
            self.assertEqual(int(vm_lines[1]), 1)
            self.assertEqual(int(aot_lines[1]), 1)
            self.assertAlmostEqual(float(vm_lines[2]), ref["q2"][0], places=3)
            self.assertAlmostEqual(float(aot_lines[2]), ref["q2"][0], places=3)
            self.assertAlmostEqual(float(vm_lines[3]), ref["q2"][16], places=3)
            self.assertAlmostEqual(float(aot_lines[3]), ref["q2"][16], places=3)

            idx = 4
            for name in ("f16", "q4", "q8", "q2"):
                self.assertEqual(int(vm_lines[idx]), 1)
                self.assertEqual(int(aot_lines[idx]), 1)
                idx += 1
                max_err_vm = 0.0
                max_err_aot = 0.0
                max_diff = 0.0
                for j in range(m_tok * rows):
                    vv = float(vm_lines[idx + j])
                    av = float(aot_lines[idx + j])
                    rv = ref[name][j]
                    max_err_vm = max(max_err_vm, abs(vv - rv))
                    max_err_aot = max(max_err_aot, abs(av - rv))
                    max_diff = max(max_diff, abs(vv - av))
                self.assertLess(max_err_vm, 1e-3, f"{name} VM vs ref {max_err_vm}")
                self.assertLess(max_err_aot, 1e-3, f"{name} AOT vs ref {max_err_aot}")
                self.assertLess(max_diff, 1e-3, f"{name} VM vs AOT {max_diff}")
                idx += m_tok * rows
        finally:
            os.unlink(bin_path)

    def test_p2_1_prefill_batch_gemm_matches_single_token(self):
        d, ffn, nh, nkv, nl, vocab = 256, 256, 4, 2, 1, 16
        kv_dim = (d * nkv) // nh
        tensors = []
        emb_b, _ = _pack_f16_matrix(vocab, d, seed=10)
        tensors.append(("token_embd.weight", [d, vocab], 1, emb_b))
        norm_b = struct.pack("<" + "f" * d, *([1.0] * d))
        tensors.append(("output_norm.weight", [d], 0, norm_b))
        out_b, _ = _pack_q8_0_matrix(vocab, d, seed=11)
        tensors.append(("output.weight", [d, vocab], 8, out_b))
        for l in range(nl):
            tensors.append((f"blk.{l}.attn_norm.weight", [d], 0, norm_b))
            tensors.append((f"blk.{l}.ffn_norm.weight", [d], 0, norm_b))
            tensors.append((f"blk.{l}.attn_q.weight", [d, d], 10, _pack_q2_k_matrix(d, d, seed=20 + l)[0]))
            tensors.append((f"blk.{l}.attn_k.weight", [d, kv_dim], 8, _pack_q8_0_matrix(kv_dim, d, seed=30 + l)[0]))
            tensors.append((f"blk.{l}.attn_v.weight", [d, kv_dim], 2, _pack_q4_0_matrix(kv_dim, d, seed=40 + l)[0]))
            tensors.append((f"blk.{l}.attn_output.weight", [d, d], 1, _pack_f16_matrix(d, d, seed=50 + l)[0]))
            tensors.append((f"blk.{l}.ffn_gate.weight", [d, ffn], 10, _pack_q2_k_matrix(ffn, d, seed=60 + l)[0]))
            tensors.append((f"blk.{l}.ffn_up.weight", [d, ffn], 8, _pack_q8_0_matrix(ffn, d, seed=70 + l)[0]))
            tensors.append((f"blk.{l}.ffn_down.weight", [ffn, d], 2, _pack_q4_0_matrix(d, ffn, seed=80 + l)[0]))

        kvs = [
            ("general.architecture", 8, "llama"),
            ("llama.embedding_length", 4, d),
            ("llama.feed_forward_length", 4, ffn),
            ("llama.attention.head_count", 4, nh),
            ("llama.attention.head_count_kv", 4, nkv),
            ("llama.block_count", 4, nl),
            ("llama.context_length", 4, 64),
            ("llama.vocab_size", 4, vocab),
            ("llama.attention.layer_norm_rms_epsilon", 6, 1e-5),
            ("llama.rope.freq_base", 6, 10000.0),
        ]
        gguf = _build_minimal_gguf(tensors, kvs)
        with tempfile.NamedTemporaryFile(suffix=".gguf", delete=False) as tf:
            tf.write(gguf)
            gp = tf.name
        try:
            src_vm = f"""
include "{REPO_ROOT}/lib/transformer_stream.jy"

fn run_test()
  rc = ts_init()
  n = argv(ts_path, 1)
  rc = ts_open_gguf(n)
  if rc != 0
    return 1
  end
  ts_st[24] = 2
  ts_st[30] = 0
  ts_st[38] = 4
  ts_st[39] = 1
  ts_ptoks[0] = 1
  ts_ptoks[1] = 3
  ts_ptoks[2] = 5
  ts_ptoks[3] = 7
  # Single-token reference run
  t = 0
  while t < 4
    rc = ts_forward_token(ts_ptoks[t], t, 0 - 1)
    if rc < 0
      return 2
    end
    t = t + 1
  end
  rc = ts_stream_lm_head({vocab}, {d}, 0 - 1)
  print(ts_st[21])
  print(ts_top_val[0])
  print(ts_x[0])
  print(ts_x[17])
  # True M=4 batched GEMM run
  rc = ts_prefill_batch(4, 0)
  if rc < 0
    return 3
  end
  print(ts_st[21])
  print(ts_top_val[0])
  print(ts_x[0])
  print(ts_x[17])
  print(ts_st[54])
  print(ts_layer_bytes(0))
  tmp = ts_close()
  return 0
end
_rc = run_test()
"""
            src_aot = f"""
include "{REPO_ROOT}/lib/transformer_stream.jy"

fn run_test()
  rc = ts_init()
  n = argv(ts_path, 1)
  rc = ts_open_gguf(n)
  if rc != 0
    return 1
  end
  ts_st[24] = 1
  ts_st[30] = 0
  ts_st[38] = 4
  ts_st[39] = 1
  ts_ptoks[0] = 1
  ts_ptoks[1] = 3
  ts_ptoks[2] = 5
  ts_ptoks[3] = 7
  rc = ts_prefill_batch(4, 0)
  if rc < 0
    return 3
  end
  print(ts_st[21])
  print(ts_top_val[0])
  print(ts_x[0])
  print(ts_x[17])
  print(ts_st[54])
  print(ts_layer_bytes(0))
  tmp = ts_close()
  return 0
end
_rc = run_test()
"""
            with tempfile.TemporaryDirectory() as td:
                svp = os.path.join(td, "vm.jy")
                sap = os.path.join(td, "aot.jy")
                ep = os.path.join(td, "aot.elf")
                with open(svp, "w", encoding="utf-8") as f:
                    f.write(src_vm)
                with open(sap, "w", encoding="utf-8") as f:
                    f.write(src_aot)
                vm = subprocess.run([JYTRON_BIN, svp, gp], capture_output=True, text=True, timeout=60, cwd=REPO_ROOT)
                self.assertEqual(vm.returncode, 0, vm.stderr)
                if os.path.exists(JYTRON_ASAN):
                    asn = subprocess.run([JYTRON_ASAN, svp, gp], capture_output=True, text=True, timeout=90, cwd=REPO_ROOT)
                    self.assertEqual(asn.returncode, 0, asn.stderr)
                subprocess.run([JYTRON_BIN, "build", sap, "-o", ep], check=True, capture_output=True, text=True, cwd=REPO_ROOT)
                emu = LinuxAArch64Emu(ep, argv=["aot.elf", gp], max_steps=60_000_000)
                self.assertEqual(emu.run(), 0)
                vm_lines = vm.stdout.strip().splitlines()
                aot_lines = emu.stdout.decode("utf-8", "replace").strip().splitlines()
            # VM single-token vs VM M=4 batched GEMM
            self.assertEqual(vm_lines[0], vm_lines[4], f"VM argmax mismatch: {vm_lines}")
            self.assertAlmostEqual(float(vm_lines[1]), float(vm_lines[5]), places=2)
            self.assertAlmostEqual(float(vm_lines[2]), float(vm_lines[6]), places=2)
            self.assertAlmostEqual(float(vm_lines[3]), float(vm_lines[7]), places=2)
            self.assertGreater(int(vm_lines[9]), 0)
            # Cross-check VM M=4 batched GEMM vs AArch64 ELF64 M=4 batched GEMM
            self.assertEqual(vm_lines[4], aot_lines[0])
            self.assertAlmostEqual(float(vm_lines[5]), float(aot_lines[1]), places=2)
            self.assertAlmostEqual(float(vm_lines[6]), float(aot_lines[2]), places=2)
            self.assertAlmostEqual(float(vm_lines[7]), float(aot_lines[3]), places=2)
            self.assertEqual(vm_lines[9], aot_lines[5])
            self.assertGreaterEqual(int(aot_lines[4]), 0)
        finally:
            os.unlink(gp)

    def test_p2_2_gqa_attn_kv_and_mm_all_modes_and_window(self):
        nh, nkv, hd, ms, pos = 4, 2, 64, 8, 11  # pos >= ms triggers sliding-window wrap!
        kv_dim = nkv * hd
        ngrp = (kv_dim + 31) // 32
        layer = 0
        # Build deterministic Q and K/V slots 0..ms-1 for each mode (0=FP16, 1=INT8, 2=INT4)
        q_vals = [math.sin(i * 0.11 + 0.3) * 0.8 for i in range(nh * hd)]
        k_orig = [[math.cos(t * 0.4 + j * 0.07) * (25.0 if j == 5 else 1.0) for j in range(kv_dim)] for t in range(ms)]
        v_orig = [[math.sin(t * 0.5 - j * 0.09) * (18.0 if j == 37 else 1.0) for j in range(kv_dim)] for t in range(ms)]

        def quantize_kv(mode: int):
            bps = (kv_dim + 1) // 2 if mode == 2 else (kv_dim if mode == 1 else kv_dim * 2)
            kc = bytearray(ms * bps)
            vc = bytearray(ms * bps)
            ksc = [0.0] * (ms * ngrp)
            vsc = [0.0] * (ms * ngrp)
            k_dec = []
            v_dec = []
            for t in range(ms):
                kr = [0.0] * kv_dim
                vr = [0.0] * kv_dim
                if mode == 0:
                    for j in range(kv_dim):
                        hk = _f32_to_f16_bits(k_orig[t][j])
                        hv = _f32_to_f16_bits(v_orig[t][j])
                        struct.pack_into("<H", kc, (t * kv_dim + j) * 2, hk)
                        struct.pack_into("<H", vc, (t * kv_dim + j) * 2, hv)
                        kr[j] = _f16_bits_to_f32(hk)
                        vr[j] = _f16_bits_to_f32(hv)
                elif mode == 1:
                    for g in range(ngrp):
                        g0 = g * 32
                        g1 = min(g0 + 32, kv_dim)
                        kmx = max(abs(k_orig[t][j]) for j in range(g0, g1))
                        vmx = max(abs(v_orig[t][j]) for j in range(g0, g1))
                        ks = (kmx / 127.0) if kmx > 0 else 1.0
                        vs = (vmx / 127.0) if vmx > 0 else 1.0
                        ksc[t * ngrp + g] = ks
                        vsc[t * ngrp + g] = vs
                        for j in range(g0, g1):
                            qk = max(-127, min(127, int(round(k_orig[t][j] / ks))))
                            qv = max(-127, min(127, int(round(v_orig[t][j] / vs))))
                            kc[t * kv_dim + j] = qk & 0xFF
                            vc[t * kv_dim + j] = qv & 0xFF
                            kr[j] = qk * ks
                            vr[j] = qv * vs
                else:
                    kv_b = (kv_dim + 1) // 2
                    for g in range(ngrp):
                        g0 = g * 32
                        g1 = min(g0 + 32, kv_dim)
                        kmx = max(abs(k_orig[t][j]) for j in range(g0, g1))
                        vmx = max(abs(v_orig[t][j]) for j in range(g0, g1))
                        ks = (kmx / 7.0) if kmx > 0 else 1.0
                        vs = (vmx / 7.0) if vmx > 0 else 1.0
                        ksc[t * ngrp + g] = ks
                        vsc[t * ngrp + g] = vs
                        for j in range(g0, g1):
                            qk = max(-8, min(7, int(round(k_orig[t][j] / ks))))
                            qv = max(-8, min(7, int(round(v_orig[t][j] / vs))))
                            bi = t * kv_b + (j >> 1)
                            if (j & 1) == 0:
                                kc[bi] = (kc[bi] & 0xF0) | ((qk + 8) & 15)
                                vc[bi] = (vc[bi] & 0xF0) | ((qv + 8) & 15)
                            else:
                                kc[bi] = (kc[bi] & 0x0F) | (((qk + 8) & 15) << 4)
                                vc[bi] = (vc[bi] & 0x0F) | (((qv + 8) & 15) << 4)
                            kr[j] = qk * ks
                            vr[j] = qv * vs
                k_dec.append(kr)
                v_dec.append(vr)
            return bytes(kc), bytes(vc), ksc, vsc, k_dec, v_dec

        def ref_gqa(k_dec, v_dec, cur_pos: int, win: int):
            t0 = (cur_pos - ms + 1) if (win == 1 and cur_pos >= ms) else 0
            grp = nh // nkv
            inv_sq = 1.0 / math.sqrt(float(hd))
            out = [0.0] * (nh * hd)
            for h in range(nh):
                kh = h // grp
                sc = []
                mx = -1e9
                for t in range(t0, cur_pos + 1):
                    tp = (t % ms) if win == 1 else t
                    dot = sum(q_vals[h * hd + j] * k_dec[tp][kh * hd + j] for j in range(hd))
                    s = dot * inv_sq
                    sc.append(s)
                    if s > mx:
                        mx = s
                ex = [math.exp(s - mx) for s in sc]
                inv_se = 1.0 / sum(ex)
                for j in range(hd):
                    acc = 0.0
                    for idx, t in enumerate(range(t0, cur_pos + 1)):
                        tp = (t % ms) if win == 1 else t
                        acc += (ex[idx] * inv_se) * v_dec[tp][kh * hd + j]
                    out[h * hd + j] = acc
            return out

        for mode in (0, 1, 2):
            kc_b, vc_b, ksc, vsc, k_dec, v_dec = quantize_kv(mode)
            win = 1 if mode > 0 else 0
            cur_pos = pos if win == 1 else (ms - 1)
            ref = ref_gqa(k_dec, v_dec, cur_pos, win)
            with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as fk, \
                 tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as fv:
                fk.write(kc_b)
                fv.write(vc_b)
                kp, vp = fk.name, fv.name
            try:
                ksc_init = "\n  ".join(f"ksc[{i}] = {v:.8f}" for i, v in enumerate(ksc))
                vsc_init = "\n  ".join(f"vsc[{i}] = {v:.8f}" for i, v in enumerate(vsc))
                q_init = "\n  ".join(f"q[{i}] = {v:.8f}" for i, v in enumerate(q_vals))
                src = f"""
pack8 p1[256]
pack8 p2[256]
pack8 kc[{len(kc_b) + 64}]
pack8 vc[{len(vc_b) + 64}]
f32 ksc[{len(ksc) + 16}]
f32 vsc[{len(vsc) + 16}]
f32 sc[64]
f32 q[{nh * hd}]
f32 att[{nh * hd}]
array st[55]
array k_mm[4]
array v_mm[4]
array ks_mm[4]
array vs_mm[4]
array sc_mm[4]

fn run_test()
  n1 = argv(p1, 1)
  n2 = argv(p2, 2)
  f1 = file_open(p1, n1)
  f2 = file_open(p2, n2)
  tmp = file_read_at(kc, f1, 0, {len(kc_b)})
  tmp = file_read_at(vc, f2, 0, {len(vc_b)})
  tmp = file_close(f1)
  tmp = file_close(f2)
  {ksc_init}
  {vsc_init}
  {q_init}
  st[9] = {nh * hd}
  st[11] = {nh}
  st[12] = {nkv}
  st[16] = {hd}
  st[20] = {ms}
  st[30] = {mode}
  st[31] = {win}
  st[53] = {ngrp}
  rc = gqa_attn_kv(att, q, kc, vc, ksc, vsc, sc, st, {layer}, {cur_pos})
  print(rc)
  i = 0
  while i < {nh * hd}
    print(att[i])
    i = i + 8
  end
  # Also exercise gqa_attn_mm with SYS_mmap anonymous buffers
  rb = mm_alloc_rw(k_mm, {len(kc_b)})
  rb = mm_alloc_rw(v_mm, {len(vc_b)})
  rb = mm_alloc_rw(ks_mm, {len(ksc) * 4})
  rb = mm_alloc_rw(vs_mm, {len(vsc) * 4})
  rb = mm_alloc_rw(sc_mm, 256)
  i = 0
  while i < {len(kc_b)}
    tmp = mm_u8_write(k_mm, i, u8_read(kc, i))
    tmp = mm_u8_write(v_mm, i, u8_read(vc, i))
    i = i + 1
  end
  i = 0
  while i < {len(ksc)}
    tmp = mm_f32_write(ks_mm, i, ksc[i])
    tmp = mm_f32_write(vs_mm, i, vsc[i])
    i = i + 1
  end
  i = 0
  while i < {nh * hd}
    att[i] = 0.0
    i = i + 1
  end
  rc = gqa_attn_mm(att, q, k_mm, v_mm, ks_mm, vs_mm, sc_mm, st, {layer}, {cur_pos})
  print(rc)
  i = 0
  while i < {nh * hd}
    print(att[i])
    i = i + 8
  end
  return 0
end
_rc = run_test()
"""
                vm_lines, aot_lines = _run_vm_asan_aot(src, [kp, vp])
                n_out = len(range(0, nh * hd, 8))
                for offset in (0, 1 + n_out):
                    self.assertEqual(int(vm_lines[offset]), 0)
                    self.assertEqual(int(aot_lines[offset]), 0)
                    for k_idx, j in enumerate(range(0, nh * hd, 8)):
                        vv = float(vm_lines[offset + 1 + k_idx])
                        av = float(aot_lines[offset + 1 + k_idx])
                        rv = ref[j]
                        self.assertAlmostEqual(vv, rv, places=3, msg=f"mode={mode} off={offset} j={j} VM")
                        self.assertAlmostEqual(av, rv, places=3, msg=f"mode={mode} off={offset} j={j} AOT")
            finally:
                os.unlink(kp)
                os.unlink(vp)

    def test_p2_3_pin_big_cores_and_large_chunk_matvec(self):
        # Exercises pin_big_cores(4) + 5000-row (>4096) single-barrier Q8_0 matvec
        rows, cols = 5000, 128
        raw_w, mat_w = _pack_q8_0_matrix(rows, cols, seed=9)
        xs = [0.25 * math.sin(c * 0.1) for c in range(cols)]
        ref0 = sum(xs[c] * mat_w[0][c] for c in range(cols))
        ref_hi = sum(xs[c] * mat_w[4999][c] for c in range(cols))
        x_init = "\n  ".join(f"x[{c}] = {xs[c]:.8f}" for c in range(cols))
        with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as tf:
            tf.write(raw_w)
            bp = tf.name
        try:
            src = f"""
pack8 pbuf[256]
array mm[4]
f32 x[{cols}]
f32 y[{rows}]

fn run_test()
  pc = pin_big_cores(4)
  print(pc)
  n = argv(pbuf, 1)
  rc = file_mmap_open(pbuf, mm, n)
  if rc != 0
    return 1
  end
  {x_init}
  rc = gemm_mmap(y, mm, x, 0, {rows}, {cols}, 1, 8)
  print(rc)
  print(y[0])
  print(y[4999])
  tmp = file_mmap_close(mm)
  return 0
end
_rc = run_test()
"""
            vm_lines, aot_lines = _run_vm_asan_aot(src, [bp], max_steps=120_000_000)
            self.assertGreaterEqual(int(vm_lines[0]), 0)
            self.assertGreaterEqual(int(aot_lines[0]), 0)
            self.assertEqual(int(vm_lines[1]), 1)
            self.assertEqual(int(aot_lines[1]), 1)
            self.assertAlmostEqual(float(vm_lines[2]), ref0, places=3)
            self.assertAlmostEqual(float(aot_lines[2]), ref0, places=3)
            self.assertAlmostEqual(float(vm_lines[3]), ref_hi, places=3)
            self.assertAlmostEqual(float(aot_lines[3]), ref_hi, places=3)
        finally:
            os.unlink(bp)

    def test_p2_3b_pin_big_cores_8core_cpufreq_no_stack_corruption(self):
        # Regression test for real-phone SIGSEGV (v2.2.6): x15 was clobbered from sp to sp+208
        # when parsing /sys/devices/system/cpu/cpu*/cpufreq/cpuinfo_max_freq, smashing saved x19/x20.
        from tests import run_arm64_emu

        class _MockCpuFreqEmu(run_arm64_emu.LinuxAArch64Emu):
            def __init__(self, *args, freqs=None, **kwargs):
                super().__init__(*args, **kwargs)
                self._freqs = freqs or {}
                self._vfd = {}
                self._next_vfd = 100
                self.aff_mask = None

            def _syscall(self):
                nr = run_arm64_emu.arm64_emu.s64(self._gx(8))
                if nr == 56:
                    name = self.mem.read_cstr(self._gx(1))
                    if name in self._freqs:
                        fd = self._next_vfd
                        self._next_vfd += 1
                        self._vfd[fd] = (self._freqs[name], 0)
                        self._sx(0, fd)
                        return False
                elif nr == 63:
                    fd = run_arm64_emu.arm64_emu.s64(self._gx(0))
                    if fd in self._vfd:
                        data, pos = self._vfd[fd]
                        cnt = max(0, run_arm64_emu.arm64_emu.s64(self._gx(2)))
                        chunk = data[pos : pos + cnt]
                        self._vfd[fd] = (data, pos + len(chunk))
                        if chunk:
                            self.mem.write_bytes(self._gx(1), chunk)
                        self._sx(0, len(chunk))
                        return False
                elif nr == 57:
                    fd = run_arm64_emu.arm64_emu.s64(self._gx(0))
                    if fd in self._vfd:
                        del self._vfd[fd]
                        self._sx(0, 0)
                        return False
                elif nr == 122:
                    self.aff_mask = int.from_bytes(self.mem.read_bytes(self._gx(2), 8), "little")
                    self._sx(0, 0)
                    return False
                return super()._syscall()

        with tempfile.TemporaryDirectory(prefix="jy_pbc_") as wd:
            sp = os.path.join(wd, "pbc.jy")
            ep = os.path.join(wd, "pbc.elf")
            with open(sp, "w") as f:
                f.write("a = 12345\npc = pin_big_cores(4)\nprint(pc)\nprint(a)\n")
            subprocess.run([JYTRON_BIN, "build", sp, "-o", ep], check=True)

            # Heterogeneous 8-core big.LITTLE: cpu0..3 little (1.612 GHz), cpu4..7 big (2.0 GHz)
            het = {
                f"/sys/devices/system/cpu/cpu{i}/cpufreq/cpuinfo_max_freq": (b"1612000\n" if i < 4 else b"2000000\n")
                for i in range(8)
            }
            e1 = _MockCpuFreqEmu(ep, argv=[ep], cwd=wd, freqs=het, max_steps=1_000_000)
            self.assertEqual(e1.run(), 0)
            self.assertEqual(bytes(e1.stdout).decode().strip().splitlines(), ["4", "12345"])
            self.assertEqual(e1.aff_mask, 0xF0)

            # Homogeneous 8-core: returns 0 without pinning
            hom = {
                f"/sys/devices/system/cpu/cpu{i}/cpufreq/cpuinfo_max_freq": b"1612000\n"
                for i in range(8)
            }
            e2 = _MockCpuFreqEmu(ep, argv=[ep], cwd=wd, freqs=hom, max_steps=1_000_000)
            self.assertEqual(e2.run(), 0)
            self.assertEqual(bytes(e2.stdout).decode().strip().splitlines(), ["0", "12345"])
            self.assertIsNone(e2.aff_mask)

            # 16-core heterogeneous (max slot boundary): cpu12..15 big
            het16 = {
                f"/sys/devices/system/cpu/cpu{i}/cpufreq/cpuinfo_max_freq": (b"1500000\n" if i < 12 else b"2500000\n")
                for i in range(16)
            }
            e3 = _MockCpuFreqEmu(ep, argv=[ep], cwd=wd, freqs=het16, max_steps=2_000_000)
            self.assertEqual(e3.run(), 0)
            self.assertEqual(bytes(e3.stdout).decode().strip().splitlines(), ["4", "12345"])
            self.assertEqual(e3.aff_mask, 0xF000)

    def test_p2_4_v228_fast_compile_and_pinned_prefix_tail_evict(self):
        # 1. O(1) label hash table in native/jyasm.h compiles full jytron_llm.jy well under 2s (was ~15s).
        import time
        from tests import run_arm64_emu
        from tests.test_phase4 import _build_p4_synth_gguf

        with tempfile.TemporaryDirectory(prefix="jy_v228_") as wd:
            ep_llm = os.path.join(wd, "jytron_llm.elf")
            t0 = time.perf_counter()
            r = subprocess.run(
                [JYTRON_BIN, "build", os.path.join(REPO_ROOT, "examples", "jytron_llm.jy"), "-o", ep_llm],
                capture_output=True, text=True, cwd=REPO_ROOT, timeout=30,
            )
            dt = time.perf_counter() - t0
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertLess(dt, 2.0, f"jytron_llm.jy compile took {dt:.3f}s (expected <2.0s)")

            # 2. Pinned-prefix + tail-evict helper contract and default batch_sz=32.
            jp = os.path.join(wd, "te.jy")
            ep_te = os.path.join(wd, "te.elf")
            with open(jp, "w", encoding="utf-8") as f:
                f.write(
                    f'include "{REPO_ROOT}/lib/transformer_stream.jy"\n'
                    "rc = ts_init()\n"
                    "ts_st[26] = 0\n"
                    "ts_st[62] = 1\n"
                    "ts_st[54] = 11\n"
                    "print(ts_should_evict_layer(0))\n"
                    "print(ts_should_evict_layer(10))\n"
                    "print(ts_should_evict_layer(11))\n"
                    "print(ts_should_evict_layer(27))\n"
                    "print(ts_evict_any())\n"
                    "ts_st[62] = 0\n"
                    "print(ts_should_evict_layer(15))\n"
                    "print(ts_evict_any())\n"
                    "ts_st[26] = 1\n"
                    "print(ts_should_evict_layer(0))\n"
                    "print(ts_evict_any())\n"
                    "print(ts_st[38])\n"
                )
            subprocess.run([JYTRON_BIN, "build", jp, "-o", ep_te], check=True, capture_output=True)
            eh = run_arm64_emu.LinuxAArch64Emu(ep_te, argv=[ep_te], cwd=wd, max_steps=5_000_000)
            self.assertEqual(eh.run(), 0)
            self.assertEqual(
                bytes(eh.stdout).decode().strip().splitlines(),
                ["0", "0", "1", "1", "1", "0", "0", "1", "1", "32"],
            )

            # 3. End-to-end REPL run with mocked 8-core cpufreq + 1673 MiB /proc/meminfo + madvise capture.
            gp = os.path.join(wd, "synth.gguf")
            _build_p4_synth_gguf(gp)
            vfiles = {
                f"/sys/devices/system/cpu/cpu{i}/cpufreq/cpuinfo_max_freq": (
                    b"1612000\n" if i < 4 else b"2000000\n"
                )
                for i in range(8)
            }
            vfiles["/proc/meminfo"] = b"MemAvailable:    1713152 kB\n"

            class _PhoneReplEmu(run_arm64_emu.LinuxAArch64Emu):
                def __init__(self, *args, **kwargs):
                    super().__init__(*args, **kwargs)
                    self._vfd = {}
                    self._next_vfd = 100
                    self._in = b"hi\n/exit\n"
                    self._in_pos = 0
                    self.aff_mask = None
                    self.madv_calls = []

                def _syscall(self):
                    nr = run_arm64_emu.arm64_emu.s64(self._gx(8))
                    if nr == 56:
                        name = self.mem.read_cstr(self._gx(1))
                        if name in vfiles:
                            fd = self._next_vfd
                            self._next_vfd += 1
                            self._vfd[fd] = (vfiles[name], 0)
                            self._sx(0, fd)
                            return False
                    elif nr == 63:
                        fd = run_arm64_emu.arm64_emu.s64(self._gx(0))
                        if fd == 0:
                            cnt = max(0, run_arm64_emu.arm64_emu.s64(self._gx(2)))
                            ch = self._in[self._in_pos : self._in_pos + cnt]
                            self._in_pos += len(ch)
                            if ch:
                                self.mem.write_bytes(self._gx(1), ch)
                            self._sx(0, len(ch))
                            return False
                        if fd in self._vfd:
                            data, pos = self._vfd[fd]
                            cnt = max(0, run_arm64_emu.arm64_emu.s64(self._gx(2)))
                            ch = data[pos : pos + cnt]
                            self._vfd[fd] = (data, pos + len(ch))
                            if ch:
                                self.mem.write_bytes(self._gx(1), ch)
                            self._sx(0, len(ch))
                            return False
                    elif nr == 57:
                        fd = run_arm64_emu.arm64_emu.s64(self._gx(0))
                        if fd in self._vfd:
                            del self._vfd[fd]
                            self._sx(0, 0)
                            return False
                    elif nr == 122:
                        self.aff_mask = int.from_bytes(self.mem.read_bytes(self._gx(2), 8), "little")
                        self._sx(0, 0)
                        return False
                    elif nr == 233:
                        self.madv_calls.append((self._gx(0), self._gx(1), self._gx(2)))
                        self._sx(0, 0)
                        return False
                    return super()._syscall()

            er = _PhoneReplEmu(
                ep_llm,
                argv=[ep_llm, gp, "--threads", "4", "--kv-mode", "fp16", "--repl", "--max-tokens", "2"],
                cwd=wd,
                max_steps=50_000_000,
            )
            self.assertEqual(er.run(), 0)
            self.assertEqual(er.aff_mask, 0xF0)
            self.assertEqual(bytes(er.stdout).decode("utf-8", "replace"), "> t4t4\n> ")


if __name__ == "__main__":
    unittest.main()
