import math
import os
import struct
import subprocess
import tempfile
import unittest

from tests.run_arm64_emu import LinuxAArch64Emu
from tests.test_phase2 import (
    _f16_bits_to_f32,
    _f32_to_f16_bits,
    _pack_f16_matrix,
    _pack_q2_k_matrix,
    _pack_q4_0_matrix,
    _pack_q8_0_matrix,
)

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
JYTRON_BIN = os.path.join(REPO_ROOT, "native", "jytron")
JYTRON_ASAN = "/tmp/jytron_asan"
JYTRON_LLM_ELF = "/tmp/jytron_llm_p4.elf"

KV_IQ4NL = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113]


def _run_cmd(cmd, cwd=REPO_ROOT, timeout=180):
    res = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout)
    if res.returncode != 0:
        raise AssertionError(f"cmd failed ({res.returncode}): {cmd}\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}")
    return res.stdout


def _run_emu(elf_path, args, cwd=REPO_ROOT, max_steps=120_000_000):
    emu = LinuxAArch64Emu(elf_path, argv=[elf_path] + list(args), cwd=cwd, max_steps=max_steps)
    emu.set_auxv_hwcap(1 << 20)
    rc = emu.run()
    out = emu.stdout.decode("utf-8", errors="replace")
    if rc != 0:
        raise AssertionError(f"emu failed rc={rc}, steps={emu.steps}\nSTDOUT:\n{out}")
    return out


def _pack_q4_k_matrix(rows: int, cols: int, seed: int = 10):
    assert cols % 256 == 0
    raw = bytearray()
    mat = []
    for r in range(rows):
        row = []
        for b in range(cols // 256):
            dh = _f32_to_f16_bits(0.03125 * (1 + ((r + b + seed) % 3)))
            dmh = _f32_to_f16_bits(0.015625 * (1 + ((r * 2 + b + seed) % 3)))
            d_rt = _f16_bits_to_f32(dh)
            dm_rt = _f16_bits_to_f32(dmh)
            sc = bytearray((r * 37 + b * 53 + k * 29 + seed * 11) & 0xFF for k in range(12))
            qs = bytearray((r * 17 + b * 43 + k * 19 + seed * 7) & 0xFF for k in range(128))
            raw += struct.pack("<HH", dh, dmh) + sc + qs
            wb = [0.0] * 256
            isb = 0
            for ch in range(4):
                def _get_sm(idx):
                    if idx < 4:
                        return sc[idx] & 63, sc[idx + 4] & 63
                    return (sc[idx + 4] & 0xF) | ((sc[idx - 4] >> 6) << 4), (sc[idx + 4] >> 4) | ((sc[idx] >> 6) << 4)
                s1, m1 = _get_sm(isb)
                s2, m2 = _get_sm(isb + 1)
                ds1, dm1 = d_rt * s1, dm_rt * m1
                ds2, dm2 = d_rt * s2, dm_rt * m2
                for l in range(32):
                    bv = qs[ch * 32 + l]
                    wb[ch * 64 + l] = ds1 * (bv & 15) - dm1
                    wb[ch * 64 + 32 + l] = ds2 * (bv >> 4) - dm2
                isb += 2
            row.extend(wb)
        mat.append(row)
    return bytes(raw), mat


def _pack_q5_k_matrix(rows: int, cols: int, seed: int = 11):
    assert cols % 256 == 0
    raw = bytearray()
    mat = []
    for r in range(rows):
        row = []
        for b in range(cols // 256):
            dh = _f32_to_f16_bits(0.03125 * (1 + ((r + b + seed) % 3)))
            dmh = _f32_to_f16_bits(0.015625 * (1 + ((r * 3 + b + seed) % 3)))
            d_rt = _f16_bits_to_f32(dh)
            dm_rt = _f16_bits_to_f32(dmh)
            sc = bytearray((r * 41 + b * 23 + k * 31 + seed * 13) & 0xFF for k in range(12))
            qh = bytearray((r * 59 + b * 19 + k * 17 + seed * 5) & 0xFF for k in range(32))
            ql = bytearray((r * 13 + b * 71 + k * 29 + seed * 3) & 0xFF for k in range(128))
            raw += struct.pack("<HH", dh, dmh) + sc + qh + ql
            wb = [0.0] * 256
            u1, u2, isb, qlo = 1, 2, 0, 0
            for j in range(0, 256, 64):
                def _get_sm(idx):
                    if idx < 4:
                        return sc[idx] & 63, sc[idx + 4] & 63
                    return (sc[idx + 4] & 0xF) | ((sc[idx - 4] >> 6) << 4), (sc[idx + 4] >> 4) | ((sc[idx] >> 6) << 4)
                s1, m1 = _get_sm(isb)
                s2, m2 = _get_sm(isb + 1)
                d1, mn1 = d_rt * s1, dm_rt * m1
                d2, mn2 = d_rt * s2, dm_rt * m2
                for l in range(32):
                    bv = ql[qlo + l]
                    hv = qh[l]
                    q0 = (bv & 15) + (16 if (hv & u1) else 0)
                    q1 = (bv >> 4) + (16 if (hv & u2) else 0)
                    wb[j + l] = d1 * q0 - mn1
                    wb[j + l + 32] = d2 * q1 - mn2
                qlo += 32
                isb += 2
                u1 <<= 2
                u2 <<= 2
            row.extend(wb)
        mat.append(row)
    return bytes(raw), mat


def _pack_q6_k_matrix(rows: int, cols: int, seed: int = 12):
    assert cols % 256 == 0
    raw = bytearray()
    mat = []
    for r in range(rows):
        row = []
        for b in range(cols // 256):
            ql = bytearray((r * 23 + b * 41 + k * 13 + seed * 7) & 0xFF for k in range(128))
            qh = bytearray((r * 31 + b * 17 + k * 53 + seed * 3) & 0xFF for k in range(64))
            sc = bytearray(((r * 19 + b * 7 + k * 11 + seed) % 63 - 31) & 0xFF for k in range(16))
            dh = _f32_to_f16_bits(0.015625 * (1 + ((r + b + seed) % 3)))
            d_rt = _f16_bits_to_f32(dh)
            raw += ql + qh + sc + struct.pack("<H", dh)
            wb = [0.0] * 256
            for hi in range(2):
                qlp = ql[hi * 64:(hi + 1) * 64]
                qhp = qh[hi * 32:(hi + 1) * 32]
                scp = [struct.unpack("<b", bytes([sc[hi * 8 + k]]))[0] for k in range(8)]
                for l in range(32):
                    isb = l >> 4
                    ql0, ql1, qhv = qlp[l], qlp[l + 32], qhp[l]
                    q1 = ((ql0 & 15) | (((qhv >> 0) & 3) << 4)) - 32
                    q2 = ((ql1 & 15) | (((qhv >> 2) & 3) << 4)) - 32
                    q3 = ((ql0 >> 4) | (((qhv >> 4) & 3) << 4)) - 32
                    q4 = ((ql1 >> 4) | (((qhv >> 6) & 3) << 4)) - 32
                    wb[hi * 128 + l] = d_rt * (scp[isb + 0] * q1)
                    wb[hi * 128 + l + 32] = d_rt * (scp[isb + 2] * q2)
                    wb[hi * 128 + l + 64] = d_rt * (scp[isb + 4] * q3)
                    wb[hi * 128 + l + 96] = d_rt * (scp[isb + 6] * q4)
            row.extend(wb)
        mat.append(row)
    return bytes(raw), mat


def _pack_q3_k_matrix(rows: int, cols: int, seed: int = 13):
    assert cols % 256 == 0
    raw = bytearray()
    mat = []
    for r in range(rows):
        row = []
        for b in range(cols // 256):
            hm = bytearray((r * 29 + b * 47 + k * 19 + seed * 5) & 0xFF for k in range(32))
            qs = bytearray((r * 11 + b * 31 + k * 23 + seed * 13) & 0xFF for k in range(64))
            scs = bytearray((r * 43 + b * 17 + k * 61 + seed * 9) & 0xFF for k in range(12))
            dh = _f32_to_f16_bits(0.03125 * (1 + ((r + b + seed) % 3)))
            d_rt = _f16_bits_to_f32(dh)
            raw += hm + qs + scs + struct.pack("<H", dh)
            a0, a1, a2 = struct.unpack("<III", scs)
            km1, km2 = 0x03030303, 0x0F0F0F0F
            aux = [
                (a0 & km2) | (((a2 >> 0) & km1) << 4),
                (a1 & km2) | (((a2 >> 2) & km1) << 4),
                ((a0 >> 4) & km2) | (((a2 >> 4) & km1) << 4),
                ((a1 >> 4) & km2) | (((a2 >> 6) & km1) << 4),
            ]
            sc_i = [((aux[k >> 2] >> ((k & 3) * 8)) & 0xFF) - 32 for k in range(16)]
            wb = [0.0] * 256
            isb, wo, mbit = 0, 0, 1
            for n in range(2):
                qp = qs[n * 32:(n + 1) * 32]
                for shift in (0, 2, 4, 6):
                    dl = d_rt * sc_i[isb]; isb += 1
                    for l in range(16):
                        wb[wo + l] = dl * (((qp[l] >> shift) & 3) - (0 if (hm[l] & mbit) else 4))
                    dl = d_rt * sc_i[isb]; isb += 1
                    for l in range(16):
                        wb[wo + 16 + l] = dl * (((qp[16 + l] >> shift) & 3) - (0 if (hm[16 + l] & mbit) else 4))
                    mbit <<= 1
                    wo += 32
            row.extend(wb)
        mat.append(row)
    return bytes(raw), mat


def _pack_q5_0_matrix(rows: int, cols: int, seed: int = 14):
    assert cols % 32 == 0
    raw = bytearray()
    mat = []
    for r in range(rows):
        row = []
        for b in range(cols // 32):
            dh = _f32_to_f16_bits(0.0625 * (1 + ((r + b + seed) % 4)))
            d_rt = _f16_bits_to_f32(dh)
            qh = (0x9E3779B9 * (r + 1) + 0x7F4A7C15 * (b + 1) + seed * 12345) & 0xFFFFFFFF
            qs = bytearray((r * 13 + b * 29 + k * 7 + seed) & 0xFF for k in range(16))
            raw += struct.pack("<HI", dh, qh) + qs
            wb = [0.0] * 32
            for j in range(16):
                bv = qs[j]
                q0 = ((bv & 15) | (((qh >> j) & 1) << 4)) - 16
                q1 = ((bv >> 4) | (((qh >> (j + 16)) & 1) << 4)) - 16
                wb[j] = d_rt * q0
                wb[j + 16] = d_rt * q1
            row.extend(wb)
        mat.append(row)
    return bytes(raw), mat


def _pack_iq4_nl_matrix(rows: int, cols: int, seed: int = 15):
    assert cols % 32 == 0
    raw = bytearray()
    mat = []
    for r in range(rows):
        row = []
        for b in range(cols // 32):
            dh = _f32_to_f16_bits(0.015625 * (1 + ((r + b + seed) % 3)))
            d_rt = _f16_bits_to_f32(dh)
            qs = bytearray((r * 19 + b * 37 + k * 23 + seed * 5) & 0xFF for k in range(16))
            raw += struct.pack("<H", dh) + qs
            wb = [0.0] * 32
            for j in range(16):
                bv = qs[j]
                wb[j] = d_rt * KV_IQ4NL[bv & 15]
                wb[j + 16] = d_rt * KV_IQ4NL[bv >> 4]
            row.extend(wb)
        mat.append(row)
    return bytes(raw), mat


def _write_gguf_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _build_p4_synth_gguf(path: str):
    """1-layer transformer d=256, nh=4, nkv=2, ffn=256, vocab=16 using Q4_K / Q6_K / Q2_K / Q4_0 / F16."""
    d, ffn, nh, nkv, vocab, nl = 256, 256, 4, 2, 16, 1
    kv_dim = (d * nkv) // nh
    kv = [
        ("general.architecture", 8, _write_gguf_str("llama")),
        ("llama.embedding_length", 4, struct.pack("<I", d)),
        ("llama.feed_forward_length", 4, struct.pack("<I", ffn)),
        ("llama.block_count", 4, struct.pack("<I", nl)),
        ("llama.attention.head_count", 4, struct.pack("<I", nh)),
        ("llama.attention.head_count_kv", 4, struct.pack("<I", nkv)),
        ("llama.attention.layer_norm_rms_epsilon", 6, struct.pack("<f", 1e-5)),
        ("llama.rope.freq_base", 6, struct.pack("<f", 10000.0)),
    ]
    toks = [f"t{i}" for i in range(vocab)]
    kv.append(("tokenizer.ggml.tokens", 9, struct.pack("<IQ", 8, vocab) + b"".join(_write_gguf_str(t) for t in toks)))
    kv.append(("tokenizer.ggml.token_type", 9, struct.pack("<IQ", 5, vocab) + struct.pack(f"<{vocab}i", *([1] * vocab))))

    def f32_vec(n, v=1.0):
        return struct.pack(f"<{n}f", *([v] * n))

    tensors = [
        ("token_embd.weight", [d, vocab], 1, _pack_f16_matrix(vocab, d, seed=21)[0]),
        ("output_norm.weight", [d], 0, f32_vec(d, 1.0)),
        ("output.weight", [d, vocab], 14, _pack_q6_k_matrix(vocab, d, seed=22)[0]),
        ("blk.0.attn_norm.weight", [d], 0, f32_vec(d, 1.0)),
        ("blk.0.attn_q.weight", [d, d], 12, _pack_q4_k_matrix(d, d, seed=23)[0]),
        ("blk.0.attn_k.weight", [d, kv_dim], 12, _pack_q4_k_matrix(kv_dim, d, seed=24)[0]),
        ("blk.0.attn_v.weight", [d, kv_dim], 14, _pack_q6_k_matrix(kv_dim, d, seed=25)[0]),
        ("blk.0.attn_output.weight", [d, d], 10, _pack_q2_k_matrix(d, d, seed=26)[0]),
        ("blk.0.ffn_norm.weight", [d], 0, f32_vec(d, 1.0)),
        ("blk.0.ffn_gate.weight", [d, ffn], 12, _pack_q4_k_matrix(ffn, d, seed=27)[0]),
        ("blk.0.ffn_up.weight", [d, ffn], 14, _pack_q6_k_matrix(ffn, d, seed=28)[0]),
        ("blk.0.ffn_down.weight", [ffn, d], 2, _pack_q4_0_matrix(d, ffn, seed=29)[0]),
    ]
    hdr = struct.pack("<4sIQQ", b"GGUF", 3, len(tensors), len(kv))
    meta = bytearray()
    for k, t, vb in kv:
        meta += _write_gguf_str(k) + struct.pack("<I", t) + vb
    tinfo = bytearray()
    data = bytearray()
    for name, dims, tt, raw in tensors:
        while len(data) % 32 != 0:
            data.append(0)
        off = len(data)
        data += raw
        tinfo += _write_gguf_str(name) + struct.pack("<I", len(dims))
        for dm in dims:
            tinfo += struct.pack("<Q", dm)
        tinfo += struct.pack("<IQ", tt, off)
    blob = hdr + meta + tinfo
    while len(blob) % 32 != 0:
        blob += b"\x00"
    with open(path, "wb") as f:
        f.write(blob + data)


class TestPhase4(unittest.TestCase):
    def test_p4_2_gemm_mmap_all_10_types(self):
        rows, cols, m_tok = 5, 256, 6
        specs = [
            ("F16", 1, _pack_f16_matrix(rows, cols, seed=1)),
            ("Q4_0", 2, _pack_q4_0_matrix(rows, cols, seed=2)),
            ("Q8_0", 8, _pack_q8_0_matrix(rows, cols, seed=3)),
            ("Q2_K", 10, _pack_q2_k_matrix(rows, cols, seed=4)),
            ("Q4_K", 12, _pack_q4_k_matrix(rows, cols, seed=10)),
            ("Q6_K", 14, _pack_q6_k_matrix(rows, cols, seed=12)),
            ("Q3_K", 11, _pack_q3_k_matrix(rows, cols, seed=13)),
            ("Q5_K", 13, _pack_q5_k_matrix(rows, cols, seed=11)),
            ("Q5_0", 6, _pack_q5_0_matrix(rows, cols, seed=14)),
            ("IQ4_NL", 20, _pack_iq4_nl_matrix(rows, cols, seed=15)),
        ]
        x_mat = []
        for m in range(8):
            row = [math.sin((m + 1) * 0.37 + c * 0.07) * 0.5 for c in range(cols)]
            x_mat.append(row)

        with tempfile.TemporaryDirectory() as td:
            blob = bytearray()
            offs = []
            for _nm, _tt, (raw, _mat) in specs:
                while len(blob) % 32 != 0:
                    blob.append(0)
                offs.append(len(blob))
                blob += raw
            wpath = os.path.join(td, "weights10.bin")
            with open(wpath, "wb") as f:
                f.write(blob)

            lines = [
                "array mm[4]",
                "pack8 pb[512]",
                f"f32 x[{8 * cols}]",
                f"f32 out[{8 * rows}]",
            ]
            for mm in range(8):
                for cc in range(cols):
                    lines.append(f"x[{mm * cols + cc}] = {x_mat[mm][cc]:.7f}")
            lines.extend([
                "pl = argv(pb, 1)",
                "rc = file_mmap_open(pb, mm, pl)",
                "print(rc)",
            ])
            # Test m=6 for all 10 types, plus m=1 and m=8 on Q4_K / Q6_K
            test_cases = [(idx, m_tok) for idx in range(len(specs))] + [(4, 1), (5, 8)]
            refs = []
            for idx, mt in test_cases:
                _nm, tt, (_raw, mat) = specs[idx]
                off = offs[idx]
                lines.append(f"ok = gemm_mmap(out, mm, x, {off}, {rows}, {cols}, {mt}, {tt})")
                lines.append("print(ok)")
                for mm in range(mt):
                    for rr in range(rows):
                        s = sum(mat[rr][c] * x_mat[mm][c] for c in range(cols))
                        refs.append(s)
                        lines.append(f"print(out[{mm * rows + rr}])")
            lines.append("tmp = file_mmap_close(mm)")
            src = os.path.join(td, "t_p4_2.jy")
            with open(src, "w") as f:
                f.write("\n".join(lines) + "\n")

            elf = os.path.join(td, "t_p4_2.elf")
            _run_cmd([JYTRON_BIN, "build", src, "-o", elf])
            vm_vals = [float(x) for x in _run_cmd([JYTRON_BIN, src, wpath]).strip().splitlines()]
            if os.path.exists(JYTRON_ASAN):
                asan_vals = [float(x) for x in _run_cmd([JYTRON_ASAN, src, wpath]).strip().splitlines()]
                self.assertEqual(vm_vals, asan_vals)
            emu_vals = [float(x) for x in _run_emu(elf, [wpath]).strip().splitlines()]

            self.assertEqual(int(vm_vals[0]), 0)
            self.assertEqual(int(emu_vals[0]), 0)
            p = 1
            ri = 0
            for idx, mt in test_cases:
                nm = specs[idx][0]
                self.assertEqual(int(vm_vals[p]), 1, f"VM ok failed for {nm} m={mt}")
                self.assertEqual(int(emu_vals[p]), 1, f"AOT ok failed for {nm} m={mt}")
                p += 1
                for mm in range(mt):
                    for rr in range(rows):
                        ref = refs[ri]; ri += 1
                        vv, ev = vm_vals[p], emu_vals[p]; p += 1
                        tol = max(2e-3, abs(ref) * 1e-3)
                        self.assertAlmostEqual(vv, ref, delta=tol, msg=f"VM {nm} m={mt} [{mm},{rr}]")
                        self.assertAlmostEqual(ev, ref, delta=tol, msg=f"AOT {nm} m={mt} [{mm},{rr}]")

    def test_p4_3_neon_gqa_attn_all_modes_and_tails(self):
        # Test hd=32 (aligned fast path), hd=36 (crosses group-32 boundary mid-vector), hd=38 (scalar tail)
        # across all 3 KV modes (0=FP16, 1=INT8 G=32, 2=INT4 G=32) + sliding window (kv_win=1).
        for hd, kv_win, ms, pos in [(32, 0, 8, 5), (36, 0, 8, 4), (38, 1, 4, 6)]:
            nh, nkv = 2, 1
            d = nh * hd
            kv_dim = nkv * hd
            ngrp = (kv_dim + 31) // 32
            q_vec = [math.sin(j * 0.23 + 0.1) * 0.7 for j in range(d)]
            k_slots = {}
            v_slots = {}
            for t in range(pos + 1):
                slot = (t % ms) if kv_win == 1 else t
                k_slots[slot] = [math.cos((t + 1) * 0.41 + j * 0.19) * 1.4 for j in range(kv_dim)]
                v_slots[slot] = [math.sin((t + 2) * 0.31 + j * 0.17) * 1.1 for j in range(kv_dim)]

            with tempfile.TemporaryDirectory() as td:
                lines = [
                    "array st[60]",
                    f"f32 att[{d}]",
                    f"f32 q[{d}]",
                    f"pack8 kc[{ms * kv_dim * 2}]",
                    f"pack8 vc[{ms * kv_dim * 2}]",
                    f"f32 ksc[{ms * ngrp}]",
                    f"f32 vsc[{ms * ngrp}]",
                    f"f32 sc[{ms + 4}]",
                    f"st[9] = {d}",
                    f"st[11] = {nh}",
                    f"st[12] = {nkv}",
                    f"st[20] = {ms}",
                    f"st[31] = {kv_win}",
                    f"st[53] = {ngrp}",
                ]
                for j, qv in enumerate(q_vec):
                    lines.append(f"q[{j}] = {qv:.7f}")

                refs_by_mode = {}
                for mode in (0, 1, 2):
                    bps = kv_dim * 2 if mode == 0 else (kv_dim if mode == 1 else (kv_dim + 1) // 2)
                    k_rt, v_rt = {}, {}
                    lines.append(f"st[30] = {mode}")
                    for slot, kv in k_slots.items():
                        vv = v_slots[slot]
                        bo = slot * bps
                        if mode == 0:
                            kr, vr = [], []
                            for j in range(kv_dim):
                                hk = _f32_to_f16_bits(kv[j]); hv = _f32_to_f16_bits(vv[j])
                                kr.append(_f16_bits_to_f32(hk)); vr.append(_f16_bits_to_f32(hv))
                                lines.append(f"u8_write(kc, {bo + j * 2}, {hk & 255})")
                                lines.append(f"u8_write(kc, {bo + j * 2 + 1}, {(hk >> 8) & 255})")
                                lines.append(f"u8_write(vc, {bo + j * 2}, {hv & 255})")
                                lines.append(f"u8_write(vc, {bo + j * 2 + 1}, {(hv >> 8) & 255})")
                            k_rt[slot], v_rt[slot] = kr, vr
                        elif mode == 1:
                            kr, vr = [0.0] * kv_dim, [0.0] * kv_dim
                            for g in range(ngrp):
                                gs, ge = g * 32, min((g + 1) * 32, kv_dim)
                                sk = max(1e-6, max(abs(x) for x in kv[gs:ge]) / 127.0)
                                sv = max(1e-6, max(abs(x) for x in vv[gs:ge]) / 127.0)
                                lines.append(f"ksc[{slot * ngrp + g}] = {sk:.8f}")
                                lines.append(f"vsc[{slot * ngrp + g}] = {sv:.8f}")
                                for j in range(gs, ge):
                                    qk = max(-127, min(127, int(round(kv[j] / sk))))
                                    qv = max(-127, min(127, int(round(vv[j] / sv))))
                                    kr[j], vr[j] = qk * sk, qv * sv
                                    lines.append(f"u8_write(kc, {bo + j}, {qk & 255})")
                                    lines.append(f"u8_write(vc, {bo + j}, {qv & 255})")
                            k_rt[slot], v_rt[slot] = kr, vr
                        else:
                            kr, vr = [0.0] * kv_dim, [0.0] * kv_dim
                            qk_all, qv_all = [0] * kv_dim, [0] * kv_dim
                            for g in range(ngrp):
                                gs, ge = g * 32, min((g + 1) * 32, kv_dim)
                                sk = max(1e-6, max(abs(x) for x in kv[gs:ge]) / 7.0)
                                sv = max(1e-6, max(abs(x) for x in vv[gs:ge]) / 7.0)
                                lines.append(f"ksc[{slot * ngrp + g}] = {sk:.8f}")
                                lines.append(f"vsc[{slot * ngrp + g}] = {sv:.8f}")
                                for j in range(gs, ge):
                                    qk = max(-8, min(7, int(round(kv[j] / sk))))
                                    qv = max(-8, min(7, int(round(vv[j] / sv))))
                                    qk_all[j], qv_all[j] = qk, qv
                                    kr[j], vr[j] = qk * sk, qv * sv
                            for j in range(0, kv_dim, 2):
                                qk1 = qk_all[j + 1] if j + 1 < kv_dim else 0
                                qv1 = qv_all[j + 1] if j + 1 < kv_dim else 0
                                bk = ((qk_all[j] + 8) & 15) | (((qk1 + 8) & 15) << 4)
                                bv = ((qv_all[j] + 8) & 15) | (((qv1 + 8) & 15) << 4)
                                lines.append(f"u8_write(kc, {bo + j // 2}, {bk})")
                                lines.append(f"u8_write(vc, {bo + j // 2}, {bv})")
                            k_rt[slot], v_rt[slot] = kr, vr

                    lines.append(f"tmp = gqa_attn_kv(att, q, kc, vc, ksc, vsc, sc, st, 0, {pos})")
                    for j in range(d):
                        lines.append(f"print(att[{j}])")

                    t_start = (pos - ms + 1) if (kv_win == 1 and pos >= ms) else 0
                    inv_sq = 1.0 / math.sqrt(float(hd))
                    ref = [0.0] * d
                    for h in range(nh):
                        scores = []
                        for t in range(t_start, pos + 1):
                            sl = (t % ms) if kv_win == 1 else t
                            dot = sum(q_vec[h * hd + j] * k_rt[sl][j] for j in range(hd))
                            scores.append(dot * inv_sq)
                        mx = max(scores)
                        exps = [math.exp(s - mx) for s in scores]
                        se = sum(exps)
                        for idx_t, t in enumerate(range(t_start, pos + 1)):
                            w = exps[idx_t] / se
                            sl = (t % ms) if kv_win == 1 else t
                            for j in range(hd):
                                ref[h * hd + j] += w * v_rt[sl][j]
                    refs_by_mode[mode] = ref

                src = os.path.join(td, f"t_p4_3_{hd}.jy")
                with open(src, "w") as f:
                    f.write("\n".join(lines) + "\n")
                elf = os.path.join(td, f"t_p4_3_{hd}.elf")
                _run_cmd([JYTRON_BIN, "build", src, "-o", elf])
                vm_vals = [float(x) for x in _run_cmd([JYTRON_BIN, src]).strip().splitlines()]
                if os.path.exists(JYTRON_ASAN):
                    asan_vals = [float(x) for x in _run_cmd([JYTRON_ASAN, src]).strip().splitlines()]
                    self.assertEqual(vm_vals, asan_vals)
                emu_vals = [float(x) for x in _run_emu(elf, []).strip().splitlines()]

                p = 0
                for mode in (0, 1, 2):
                    ref = refs_by_mode[mode]
                    for j in range(d):
                        vv, ev = vm_vals[p], emu_vals[p]; p += 1
                        self.assertAlmostEqual(vv, ref[j], delta=1e-3, msg=f"VM hd={hd} mode={mode} j={j}")
                        self.assertAlmostEqual(ev, ref[j], delta=1e-3, msg=f"AOT hd={hd} mode={mode} j={j}")

    def test_p4_1_batched_lm_head_and_spec_verify_with_rep_pen(self):
        with tempfile.TemporaryDirectory() as td:
            gp = os.path.join(td, "p4_q4k_q6k.gguf")
            _build_p4_synth_gguf(gp)
            src = os.path.join(td, "t_p4_1.jy")
            with open(src, "w") as f:
                f.write(
                    f'include "{os.path.join(REPO_ROOT, "lib", "transformer_stream.jy")}"\n'
                    "tmp = ts_init()\n"
                    "pl = argv(ts_path, 1)\n"
                    "rc = ts_open_gguf(pl)\n"
                    "print(rc)\n"
                    "ts_st[23] = 0\n"
                    "ts_st[26] = 0\n"
                    "ts_st[30] = 0\n"
                    "ts_st[31] = 0\n"
                    "ts_st[24] = 1\n"
                    "ts_fcfg[6] = 2.5\n"
                    # Reference: sequential greedy decode with ts_rep_push starting from [1, 2, 1, 2, 1]
                    "ts_ptoks[0] = 1\n"
                    "ts_ptoks[1] = 2\n"
                    "ts_ptoks[2] = 1\n"
                    "ts_ptoks[3] = 2\n"
                    "ts_ptoks[4] = 1\n"
                    "cur = ts_prefill_batch(5, 0)\n"
                    "tmp = ts_rep_push(cur)\n"
                    "print(cur)\n"
                    "g1 = ts_forward_token(cur, 5, 0 - 1)\n"
                    "tmp = ts_rep_push(g1)\n"
                    "g2 = ts_forward_token(g1, 6, 0 - 1)\n"
                    "tmp = ts_rep_push(g2)\n"
                    "g3 = ts_forward_token(g2, 7, 0 - 1)\n"
                    "tmp = ts_rep_push(g3)\n"
                    "g4 = ts_forward_token(g3, 8, 0 - 1)\n"
                    "print(g1)\n"
                    "print(g2)\n"
                    "print(g3)\n"
                    "print(g4)\n"
                    # Speculative verify with BOTH real draft matches and forced rep_pen conflict
                    "ts_st[59] = 0\n"
                    "cur = ts_prefill_batch(5, 0)\n"
                    "tmp = ts_rep_push(cur)\n"
                    "ts_spec_draft[0] = g1\n"
                    "ts_spec_draft[1] = g2\n"
                    "ts_spec_draft[2] = g3\n"
                    "ne = ts_spec_verify(cur, 5, 3)\n"
                    "print(ne)\n"
                    "i = 0\n"
                    "while i < ne\n"
                    "  print(ts_spec_out[i])\n"
                    "  i = i + 1\n"
                    "end\n"
                    "print(ts_st[55])\n"
                    "print(ts_st[56])\n"
                    "print(ts_st[57])\n"
                    # Direct check: force need_single rep_pen guard by feeding the SAME token twice
                    "ts_st[59] = 0\n"
                    "ts_ptoks[0] = 1\n"
                    "c_rep = ts_prefill_batch(1, 0)\n"
                    "s_a = ts_forward_token(c_rep, 1, 0 - 1)\n"
                    "tmp = ts_rep_push(s_a)\n"
                    "s_b = ts_forward_token(c_rep, 2, 0 - 1)\n"
                    "ts_st[59] = 0\n"
                    "ts_spec_draft[0] = c_rep\n"
                    "ne2 = ts_spec_verify(c_rep, 1, 1)\n"
                    "print(ne2)\n"
                    "print(ts_spec_out[0])\n"
                    "print(s_a)\n"
                    "if ne2 > 1\n"
                    "  print(ts_spec_out[1])\n"
                    "  print(s_b)\n"
                    "end\n"
                    # Direct check: ts_stream_lm_head_batch returns 1 on Q6_K output.weight
                    "j = 0\n"
                    "while j < 2\n"
                    "  i = 0\n"
                    "  while i < 256\n"
                    "    ts_bx_n[j * 256 + i] = ts_bx_get(j * 256 + i)\n"
                    "    i = i + 1\n"
                    "  end\n"
                    "  j = j + 1\n"
                    "end\n"
                    "print(ts_stream_lm_head_batch(16, 256, 2))\n"
                    "tmp = ts_close()\n"
                )
            vm = [int(x) for x in _run_cmd([JYTRON_BIN, src, gp]).strip().splitlines()]
            if os.path.exists(JYTRON_ASAN):
                asan = [int(x) for x in _run_cmd([JYTRON_ASAN, src, gp]).strip().splitlines()]
                self.assertEqual(vm, asan)

            self.assertEqual(vm[0], 0)
            seq_vm = vm[1:6]
            ne_vm = vm[6]
            self.assertEqual(ne_vm, 4)
            self.assertEqual(vm[7:7 + ne_vm], seq_vm[1:1 + ne_vm])
            # All 3 drafts accepted in 1 single weight+lm_head pass!
            self.assertEqual(vm[11:14], [3, 3, 1])
            # Exact rep_pen guard check + ts_stream_lm_head_batch == 1
            ne2_vm = vm[14]
            self.assertEqual(vm[15], vm[16])
            if ne2_vm > 1:
                self.assertEqual(vm[17], vm[18])
            self.assertEqual(vm[-1], 1)

            # AArch64 ELF64 parity: verify batched prefill + ts_spec_verify(3) + ts_stream_lm_head_batch(2)
            # using the VM reference tokens as drafts so the Python ARM64 emulator stays fast.
            cur_ref, g1_ref, g2_ref, g3_ref = seq_vm[0], seq_vm[1], seq_vm[2], seq_vm[3]
            src_emu = os.path.join(td, "t_p4_1_emu.jy")
            with open(src_emu, "w") as f:
                f.write(
                    f'include "{os.path.join(REPO_ROOT, "lib", "transformer_stream.jy")}"\n'
                    "tmp = ts_init()\n"
                    "pl = argv(ts_path, 1)\n"
                    "rc = ts_open_gguf(pl)\n"
                    "print(rc)\n"
                    "ts_st[23] = 0\n"
                    "ts_st[26] = 0\n"
                    "ts_st[30] = 0\n"
                    "ts_st[31] = 0\n"
                    "ts_st[24] = 1\n"
                    "ts_fcfg[6] = 2.5\n"
                    "ts_ptoks[0] = 1\n"
                    "ts_ptoks[1] = 2\n"
                    "ts_ptoks[2] = 1\n"
                    "ts_ptoks[3] = 2\n"
                    "ts_ptoks[4] = 1\n"
                    "cur = ts_prefill_batch(5, 0)\n"
                    "tmp = ts_rep_push(cur)\n"
                    "print(cur)\n"
                    f"ts_spec_draft[0] = {g1_ref}\n"
                    f"ts_spec_draft[1] = {g2_ref}\n"
                    f"ts_spec_draft[2] = {g3_ref}\n"
                    "ne = ts_spec_verify(cur, 5, 3)\n"
                    "print(ne)\n"
                    "i = 0\n"
                    "while i < ne\n"
                    "  print(ts_spec_out[i])\n"
                    "  i = i + 1\n"
                    "end\n"
                    "print(ts_st[55])\n"
                    "print(ts_st[56])\n"
                    "print(ts_st[57])\n"
                    "print(ts_stream_lm_head_batch(16, 256, 2))\n"
                    "tmp = ts_close()\n"
                )
            elf = os.path.join(td, "t_p4_1_emu.elf")
            _run_cmd([JYTRON_BIN, "build", src_emu, "-o", elf])
            emu = [int(x) for x in _run_emu(elf, [gp]).strip().splitlines()]
            self.assertEqual(emu[0], 0)
            self.assertEqual(emu[1], cur_ref)
            self.assertEqual(emu[2], 4)
            self.assertEqual(emu[3:7], seq_vm[1:5])
            self.assertEqual(emu[7:10], [3, 3, 1])
            self.assertEqual(emu[10], 1)

    def test_p4_4_async_prefetch_and_mmap_close_safety(self):
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "pf.bin")
            with open(p, "wb") as f:
                f.write(bytes((i * 13) & 0xFF for i in range(65536)))
            src = os.path.join(td, "t_p4_4.jy")
            with open(src, "w") as f:
                f.write(
                    "array mm[4]\n"
                    "pack8 pb[512]\n"
                    "pl = argv(pb, 1)\n"
                    "rc = file_mmap_open(pb, mm, pl)\n"
                    "print(rc)\n"
                    "print(file_prefetch(mm, 0 - 1, 4096))\n"
                    "print(file_prefetch(mm, 65536, 4096))\n"
                    "print(file_prefetch(mm, 123, 8192))\n"
                    "print(file_prefetch(mm, 60000, 99999))\n"
                    "print(file_prefetch_sync())\n"
                    "print(file_prefetch(mm, 4096, 16384))\n"
                    "print(file_mmap_close(mm))\n"
                )
            elf = os.path.join(td, "t_p4_4.elf")
            _run_cmd([JYTRON_BIN, "build", src, "-o", elf])
            vm = [int(x) for x in _run_cmd([JYTRON_BIN, src, p]).strip().splitlines()]
            if os.path.exists(JYTRON_ASAN):
                asan = [int(x) for x in _run_cmd([JYTRON_ASAN, src, p]).strip().splitlines()]
                self.assertEqual(vm, asan)
            emu = [int(x) for x in _run_emu(elf, [p]).strip().splitlines()]
            expected = [0, -1, -1, 0, 0, 0, 0, 0]
            self.assertEqual(vm, expected)
            self.assertEqual(emu, expected)

            # End-to-end jytron_llm.jy CLI parity: --evict 0 vs --evict 1 --spec-k 3 on Q4_K/Q6_K model
            gp = os.path.join(td, "p4_cli.gguf")
            _build_p4_synth_gguf(gp)
            args_e0 = [gp, "--prompt", "t1t2t1t2", "--max-tokens", "5", "--threads", "1", "--evict", "0"]
            args_e1 = [gp, "--prompt", "t1t2t1t2", "--max-tokens", "5", "--threads", "1", "--evict", "1", "--spec-k", "3", "--rep-pen", "1.5"]
            args_e0r = [gp, "--prompt", "t1t2t1t2", "--max-tokens", "5", "--threads", "1", "--evict", "0", "--rep-pen", "1.5"]
            base_vm = _run_cmd([JYTRON_BIN, "examples/jytron_llm.jy"] + args_e0)
            r0_vm = _run_cmd([JYTRON_BIN, "examples/jytron_llm.jy"] + args_e0r)
            r1_vm = _run_cmd([JYTRON_BIN, "examples/jytron_llm.jy"] + args_e1)
            elf_llm = JYTRON_LLM_ELF
            if not os.path.exists(elf_llm):
                elf_llm = os.path.join(td, "jytron_llm_p4.elf")
                _run_cmd([JYTRON_BIN, "build", "examples/jytron_llm.jy", "-o", elf_llm])
            r1_emu = _run_emu(elf_llm, args_e1)
            r0_lines = r0_vm.strip().splitlines()
            r1_lines = r1_vm.strip().splitlines()
            e1_lines = r1_emu.strip().splitlines()
            # Compare generated tokens & metadata (skip cpu_caps at index 5, echoed --evict at 7, and trailing ms timings)
            self.assertEqual(r0_lines[:5], r1_lines[:5])
            self.assertEqual(r0_lines[:5], e1_lines[:5])
            self.assertGreaterEqual(int(r0_lines[5]), 0)
            self.assertEqual(r0_lines[5], r1_lines[5])
            self.assertGreaterEqual(int(e1_lines[5]), 0)
            self.assertEqual(r0_lines[6], r1_lines[6])
            self.assertEqual(r0_lines[6], e1_lines[6])
            self.assertEqual(r0_lines[7], "0")
            self.assertEqual(r1_lines[7], "1")
            self.assertEqual(e1_lines[7], "1")
            self.assertEqual(r0_lines[8:-2], r1_lines[8:-2])
            self.assertEqual(r0_lines[8:-2], e1_lines[8:-2])
            self.assertTrue(len(base_vm.strip().splitlines()) >= 5)
            if os.path.exists(JYTRON_ASAN):
                r1_asan = _run_cmd([JYTRON_ASAN, "examples/jytron_llm.jy"] + args_e1)
                a1_lines = r1_asan.strip().splitlines()
                self.assertEqual(r1_lines[:-2], a1_lines[:-2])


if __name__ == "__main__":
    unittest.main()
