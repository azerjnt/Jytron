#!/usr/bin/env python3
"""Unit & integration tests for JTQ2 (native/jquant + gguf2jtq2 + VM/ARM64 engine)."""
from __future__ import annotations

import hashlib
import math
import random
import struct
import subprocess
import tempfile
import unittest
from pathlib import Path

from tests.jy_test_utils import transformer_stream_source
from tests.run_arm64_emu import LinuxAArch64Emu

ROOT = Path(__file__).resolve().parent.parent
JY = str(ROOT / "native" / "jytron")
JYC = str(ROOT / "native" / "jytronc")
JQUANT_DIR = ROOT / "native" / "jquant"
JQUANT_BIN = str(JQUANT_DIR / "jquant")
GGUF2JTQ2_BIN = str(JQUANT_DIR / "gguf2jtq2")

GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_Q4_0 = 2
GGML_TYPE_Q4_1 = 3
GGML_TYPE_Q5_0 = 6
GGML_TYPE_Q5_1 = 7
GGML_TYPE_Q8_0 = 8
GGML_TYPE_Q2_K = 10
GGML_TYPE_Q3_K = 11
GGML_TYPE_Q4_K = 12
GGML_TYPE_Q5_K = 13
GGML_TYPE_Q6_K = 14
GGML_TYPE_IQ4_NL = 20
GGML_TYPE_IQ4_XS = 23
GGML_TYPE_JTQ2 = 100


def _align_up(x: int, a: int = 32) -> int:
    return (x + a - 1) & ~(a - 1)


def _f32_to_f16_bits(val: float) -> int:
    return struct.unpack("<H", struct.pack("<e", float(val)))[0]


def _f16_bits_to_f32(h: int) -> float:
    return struct.unpack("<e", struct.pack("<H", h))[0]


def _pack_gguf_kv_str(key: str, val: str) -> bytes:
    kb = key.encode("utf-8")
    vb = val.encode("utf-8")
    return struct.pack("<Q", len(kb)) + kb + struct.pack("<IQ", 8, len(vb)) + vb


def _pack_gguf_kv_u32(key: str, val: int) -> bytes:
    kb = key.encode("utf-8")
    return struct.pack("<Q", len(kb)) + kb + struct.pack("<II", 4, val)


def _pack_gguf_kv_f32(key: str, val: float) -> bytes:
    kb = key.encode("utf-8")
    return struct.pack("<Q", len(kb)) + kb + struct.pack("<If", 6, val)


def _pack_gguf_kv_arr_str(key: str, vals: list[str]) -> bytes:
    kb = key.encode("utf-8")
    out = bytearray(struct.pack("<Q", len(kb)) + kb + struct.pack("<IIQ", 9, 8, len(vals)))
    for s in vals:
        sb = s.encode("utf-8")
        out += struct.pack("<Q", len(sb)) + sb
    return bytes(out)


def _write_gguf_v3(path: Path, kvs: list[bytes], tensors: list[tuple[str, tuple[int, ...], int, bytes]], align: int = 32) -> None:
    body = bytearray(struct.pack("<4sIQQ", b"GGUF", 3, len(tensors), len(kvs)))
    for kv in kvs:
        body += kv
    offsets: list[int] = []
    cur = 0
    for _, _, _, raw in tensors:
        cur = _align_up(cur, align)
        offsets.append(cur)
        cur += len(raw)
    for (name, dims, gtype, _), off in zip(tensors, offsets):
        nb = name.encode("utf-8")
        body += struct.pack("<Q", len(nb)) + nb + struct.pack("<I", len(dims))
        for d in dims:
            body += struct.pack("<Q", d)
        body += struct.pack("<IQ", gtype, off)
    data_start = _align_up(len(body), align)
    body += b"\x00" * (data_start - len(body))
    for (_, _, _, raw), off in zip(tensors, offsets):
        pad = data_start + off - len(body)
        if pad > 0:
            body += b"\x00" * pad
        body += raw
    path.write_bytes(bytes(body))


def _make_random_block_tensor(gtype: int, rows: int, cols: int, rng: random.Random) -> bytes:
    """Create valid deterministic quantized blocks with sensible scales (no NaN/Inf)."""
    assert cols % 256 == 0
    out = bytearray()
    for _ in range(rows):
        if gtype == GGML_TYPE_F32:
            for _ in range(cols):
                out += struct.pack("<f", rng.uniform(-1.0, 1.0))
        elif gtype == GGML_TYPE_F16:
            for _ in range(cols):
                out += struct.pack("<H", _f32_to_f16_bits(rng.uniform(-1.0, 1.0)))
        elif gtype == GGML_TYPE_Q8_0:
            for _ in range(cols // 32):
                out += struct.pack("<H", _f32_to_f16_bits(rng.uniform(0.01, 0.05)))
                out += bytes(struct.pack("<b", rng.randint(-100, 100))[0] for _ in range(32))
        elif gtype == GGML_TYPE_Q4_0:
            for _ in range(cols // 32):
                out += struct.pack("<H", _f32_to_f16_bits(rng.uniform(0.05, 0.15)))
                out += bytes(rng.randint(0, 255) for _ in range(16))
        elif gtype == GGML_TYPE_Q4_1:
            for _ in range(cols // 32):
                out += struct.pack("<HH", _f32_to_f16_bits(rng.uniform(0.05, 0.15)), _f32_to_f16_bits(rng.uniform(-0.8, 0.0)))
                out += bytes(rng.randint(0, 255) for _ in range(16))
        elif gtype == GGML_TYPE_Q5_0:
            for _ in range(cols // 32):
                out += struct.pack("<HI", _f32_to_f16_bits(rng.uniform(0.02, 0.08)), rng.getrandbits(32))
                out += bytes(rng.randint(0, 255) for _ in range(16))
        elif gtype == GGML_TYPE_Q5_1:
            for _ in range(cols // 32):
                out += struct.pack("<HHI", _f32_to_f16_bits(rng.uniform(0.02, 0.08)), _f32_to_f16_bits(rng.uniform(-0.8, 0.0)), rng.getrandbits(32))
                out += bytes(rng.randint(0, 255) for _ in range(16))
        elif gtype == GGML_TYPE_IQ4_NL:
            for _ in range(cols // 32):
                out += struct.pack("<H", _f32_to_f16_bits(rng.uniform(0.005, 0.02)))
                out += bytes(rng.randint(0, 255) for _ in range(16))
        elif gtype == GGML_TYPE_IQ4_XS:
            for _ in range(cols // 256):
                out += struct.pack("<HH", _f32_to_f16_bits(rng.uniform(0.001, 0.005)), rng.getrandbits(16))
                out += bytes(rng.randint(0, 255) for _ in range(4))
                out += bytes(rng.randint(0, 255) for _ in range(128))
        elif gtype == GGML_TYPE_Q2_K:
            for _ in range(cols // 256):
                out += bytes(rng.randint(0, 255) for _ in range(16))
                out += bytes(rng.randint(0, 255) for _ in range(64))
                out += struct.pack("<HH", _f32_to_f16_bits(0.02), _f32_to_f16_bits(0.015))
        elif gtype == GGML_TYPE_Q3_K:
            for _ in range(cols // 256):
                out += bytes(rng.randint(0, 255) for _ in range(32))
                out += bytes(rng.randint(0, 255) for _ in range(64))
                out += bytes(rng.randint(0, 255) for _ in range(12))
                out += struct.pack("<H", _f32_to_f16_bits(0.02))
        elif gtype == GGML_TYPE_Q4_K:
            for _ in range(cols // 256):
                out += struct.pack("<HH", _f32_to_f16_bits(0.01), _f32_to_f16_bits(0.008))
                out += bytes(rng.randint(0, 255) for _ in range(12))
                out += bytes(rng.randint(0, 255) for _ in range(128))
        elif gtype == GGML_TYPE_Q5_K:
            for _ in range(cols // 256):
                out += struct.pack("<HH", _f32_to_f16_bits(0.005), _f32_to_f16_bits(0.004))
                out += bytes(rng.randint(0, 255) for _ in range(12))
                out += bytes(rng.randint(0, 255) for _ in range(32))
                out += bytes(rng.randint(0, 255) for _ in range(128))
        elif gtype == GGML_TYPE_Q6_K:
            for _ in range(cols // 256):
                out += bytes(rng.randint(0, 255) for _ in range(128))
                out += bytes(rng.randint(0, 255) for _ in range(64))
                out += bytes(struct.pack("<b", rng.randint(-60, 60))[0] for _ in range(16))
                out += struct.pack("<H", _f32_to_f16_bits(0.003))
        else:
            raise ValueError(f"unsupported gtype {gtype}")
    return bytes(out)


def _py_matvec_ref(gtype: int, raw: bytes, rows: int, cols: int, x: list[float]) -> list[float]:
    ys: list[float] = []
    if gtype == GGML_TYPE_F32:
        vals = struct.unpack(f"<{rows * cols}f", raw)
        for r in range(rows):
            ys.append(sum(vals[r * cols + c] * x[c] for c in range(cols)))
    elif gtype == GGML_TYPE_Q8_0:
        rb = (cols // 32) * 34
        for r in range(rows):
            rp = raw[r * rb:(r + 1) * rb]
            acc = 0.0
            for b in range(cols // 32):
                bp = rp[b * 34:(b + 1) * 34]
                d = _f16_bits_to_f32(struct.unpack_from("<H", bp, 0)[0])
                qs = struct.unpack_from("<32b", bp, 2)
                for l in range(32):
                    acc += d * qs[l] * x[b * 32 + l]
            ys.append(acc)
    else:
        raise ValueError(f"no python ref for {gtype}")
    return ys


def _parse_tensor_offset_and_type(path: Path, target_name: str) -> tuple[int, int]:
    buf = path.read_bytes()
    magic, ver, nt, nkv = struct.unpack_from("<4sIQQ", buf, 0)
    assert magic == b"GGUF" and ver in (2, 3)
    pos = 24
    align = 32
    scalar_sz = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    for _ in range(nkv):
        kl = struct.unpack_from("<Q", buf, pos)[0]; pos += 8
        key = buf[pos:pos + kl].decode("utf-8"); pos += kl
        vt = struct.unpack_from("<I", buf, pos)[0]; pos += 4
        if vt == 8:
            sl = struct.unpack_from("<Q", buf, pos)[0]; pos += 8 + sl
        elif vt == 9:
            et, cnt = struct.unpack_from("<IQ", buf, pos); pos += 12
            if et == 8:
                for _ in range(cnt):
                    sl = struct.unpack_from("<Q", buf, pos)[0]; pos += 8 + sl
            else:
                pos += cnt * scalar_sz[et]
        else:
            if key == "general.alignment" and vt == 4:
                align = struct.unpack_from("<I", buf, pos)[0]
            pos += scalar_sz[vt]
    infos = []
    for _ in range(nt):
        nl = struct.unpack_from("<Q", buf, pos)[0]; pos += 8
        name = buf[pos:pos + nl].decode("utf-8"); pos += nl
        nd = struct.unpack_from("<I", buf, pos)[0]; pos += 4 + 8 * nd
        gtype, off = struct.unpack_from("<IQ", buf, pos); pos += 12
        infos.append((name, gtype, off))
    data_start = _align_up(pos, align)
    for name, gtype, off in infos:
        if name == target_name:
            return gtype, data_start + off
    raise KeyError(target_name)


def _make_mini_qwen2_gguf(path: Path) -> None:
    rng = random.Random(12345)
    d, ffn, nh, nkv, nl, vocab = 64, 128, 4, 2, 2, 32

    def f32_vec(n: int, scale: float = 0.25, bias: float = 0.0) -> bytes:
        return struct.pack(f"<{n}f", *[bias + rng.gauss(0.0, scale) for _ in range(n)])

    kvs = [
        _pack_gguf_kv_str("general.architecture", "qwen2"),
        _pack_gguf_kv_u32("qwen2.block_count", nl),
        _pack_gguf_kv_u32("qwen2.embedding_length", d),
        _pack_gguf_kv_u32("qwen2.feed_forward_length", ffn),
        _pack_gguf_kv_u32("qwen2.attention.head_count", nh),
        _pack_gguf_kv_u32("qwen2.attention.head_count_kv", nkv),
        _pack_gguf_kv_f32("qwen2.attention.layer_norm_rms_epsilon", 1e-6),
        _pack_gguf_kv_u32("qwen2.context_length", 64),
        _pack_gguf_kv_f32("qwen2.rope.freq_base", 10000.0),
        _pack_gguf_kv_arr_str("tokenizer.ggml.tokens", [f"t{i}" for i in range(vocab)]),
        _pack_gguf_kv_u32("tokenizer.ggml.bos_token_id", 1),
        _pack_gguf_kv_u32("tokenizer.ggml.eos_token_id", 2),
    ]
    hd = d // nh
    kvd = nkv * hd
    tensors = [
        ("token_embd.weight", (d, vocab), GGML_TYPE_F32, f32_vec(vocab * d, 0.3)),
        ("output_norm.weight", (d,), GGML_TYPE_F32, f32_vec(d, 0.05, 1.0)),
        ("output.weight", (d, vocab), GGML_TYPE_F32, f32_vec(vocab * d, 0.25)),
    ]
    for l in range(nl):
        p = f"blk.{l}"
        tensors += [
            (f"{p}.attn_norm.weight", (d,), GGML_TYPE_F32, f32_vec(d, 0.05, 1.0)),
            (f"{p}.attn_q.weight", (d, d), GGML_TYPE_F32, f32_vec(d * d, 0.25)),
            (f"{p}.attn_k.weight", (d, kvd), GGML_TYPE_F32, f32_vec(kvd * d, 0.25)),
            (f"{p}.attn_v.weight", (d, kvd), GGML_TYPE_F32, f32_vec(kvd * d, 0.25)),
            (f"{p}.attn_output.weight", (d, d), GGML_TYPE_F32, f32_vec(d * d, 0.25)),
            (f"{p}.ffn_norm.weight", (d,), GGML_TYPE_F32, f32_vec(d, 0.05, 1.0)),
            (f"{p}.ffn_gate.weight", (d, ffn), GGML_TYPE_F32, f32_vec(ffn * d, 0.2)),
            (f"{p}.ffn_up.weight", (d, ffn), GGML_TYPE_F32, f32_vec(ffn * d, 0.2)),
            (f"{p}.ffn_down.weight", (ffn, d), GGML_TYPE_F32, f32_vec(d * ffn, 0.2)),
        ]
    _write_gguf_v3(path, kvs, tensors)


class TestJTQ2(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not Path(JY).is_file():
            subprocess.run(["make", "-C", str(ROOT / "native")], check=True)
        if not Path(JQUANT_BIN).is_file() or not Path(GGUF2JTQ2_BIN).is_file():
            subprocess.run(["make", "-C", str(JQUANT_DIR), "all"], check=True)

    def test_jquant_selftest(self) -> None:
        res = subprocess.run([JQUANT_BIN, "selftest"], capture_output=True, text=True)
        self.assertEqual(res.returncode, 0, f"stdout:\n{res.stdout}\nstderr:\n{res.stderr}")
        self.assertIn("SELF-TEST RESULT: ALL PASSED (0 failures)", res.stdout)
        self.assertIn("Edge test odd shape (13x37", res.stdout)
        self.assertIn("GPTQ held-out", res.stdout)

    def test_gguf2jtq2_supported_dequant_types_match_vm(self) -> None:
        # Every remaining VM matvec format is checked directly against JTQ2;
        # F32 and Q8_0 also use an independent Python dequant reference.
        vm_ops = [
            ("F16", GGML_TYPE_F16, "f16_matvec_mmap"),
            ("Q4_0", GGML_TYPE_Q4_0, "q4_0_matvec_mmap"),
            ("Q4_1", GGML_TYPE_Q4_1, "q4_1_matvec_mmap"),
            ("Q5_0", GGML_TYPE_Q5_0, "q5_0_matvec_mmap"),
            ("Q5_1", GGML_TYPE_Q5_1, "q5_1_matvec_mmap"),
            ("Q3_K", GGML_TYPE_Q3_K, "q3_k_matvec_mmap"),
            ("Q4_K", GGML_TYPE_Q4_K, "q4_k_matvec_mmap"),
            ("Q5_K", GGML_TYPE_Q5_K, "q5_k_matvec_mmap"),
            ("Q6_K", GGML_TYPE_Q6_K, "q6_k_matvec_mmap"),
            ("IQ4_NL", GGML_TYPE_IQ4_NL, "iq4_nl_matvec_mmap"),
            ("IQ4_XS", GGML_TYPE_IQ4_XS, "iq4_xs_matvec_mmap"),
        ]
        rows, cols = 8, 256
        x = [math.sin((i + 1) * 0.37) * 0.7 + math.cos((i + 3) * 0.13) * 0.3 for i in range(cols)]
        x_inits = "\n".join(f"x[{i}] = {v:.9f}" for i, v in enumerate(x))
        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)

            for name, gtype, op in vm_ops:
                with self.subTest(fmt=name):
                    rng = random.Random(1000 + gtype)
                    raw = _make_random_block_tensor(gtype, rows, cols, rng)
                    in_gguf = tdir / f"in_{name}.gguf"
                    out_gguf = tdir / f"out_{name}.gguf"
                    _write_gguf_v3(in_gguf, [], [("w.weight", (cols, rows), gtype, raw)])
                    conv = subprocess.run(
                        [GGUF2JTQ2_BIN, str(in_gguf), str(out_gguf), "--preset", "j6", "--threads", "2"],
                        capture_output=True, text=True,
                    )
                    self.assertEqual(conv.returncode, 0, f"{name}: {conv.stdout}\n{conv.stderr}")
                    orig_t, orig_off = _parse_tensor_offset_and_type(in_gguf, "w.weight")
                    jtq_t, jtq_off = _parse_tensor_offset_and_type(out_gguf, "w.weight")
                    self.assertEqual(orig_t, gtype)
                    self.assertEqual(jtq_t, GGML_TYPE_JTQ2)

                    driver = tdir / f"cmp_{name}.jy"
                    driver.write_text(
                        f"""
pack8 p0[256]
pack8 p1[256]
array m0[4]
array m1[4]
f32 x[{cols}]
f32 y0[{rows}]
f32 y1[{rows}]
{x_inits}
l0 = str_put(p0, 0, "{in_gguf}")
l1 = str_put(p1, 0, "{out_gguf}")
r0 = file_mmap_open(p0, m0, l0)
r1 = file_mmap_open(p1, m1, l1)
c0 = {op}(y0, m0, x, {orig_off}, {rows}, {cols}, 1)
c1 = jtq2_matvec_mmap(y1, m1, x, {jtq_off}, {rows}, {cols}, 1)
r = 0
while r < {rows}
  print(y0[r])
  print(y1[r])
  r = r + 1
end
rc0 = file_mmap_close(m0)
rc1 = file_mmap_close(m1)
""".lstrip(),
                        encoding="utf-8",
                    )
                    run = subprocess.run([JY, str(driver)], capture_output=True, text=True)
                    self.assertEqual(run.returncode, 0, f"{name}: {run.stdout}\n{run.stderr}")
                    vals = [float(ln.strip()) for ln in run.stdout.splitlines() if ln.strip()]
                    self.assertEqual(len(vals), rows * 2, f"{name}: unexpected {run.stdout!r}")
                    y0, y1 = vals[0::2], vals[1::2]
                    sig = sum(a * a for a in y0)
                    err = sum((a - b) ** 2 for a, b in zip(y0, y1))
                    self.assertTrue(math.isfinite(sig) and math.isfinite(err) and sig > 1e-6, f"{name}: sig={sig} err={err}")
                    sqnr = 99.9 if err == 0.0 else 10.0 * math.log10(sig / err)
                    self.assertGreater(sqnr, 25.0, f"{name}: dequant mismatch vs VM! sig={sig} err={err} sqnr={sqnr:.2f} dB")

            for name, gtype in [("F32", GGML_TYPE_F32), ("Q8_0", GGML_TYPE_Q8_0)]:
                with self.subTest(fmt=name):
                    rng = random.Random(1000 + gtype)
                    raw = _make_random_block_tensor(gtype, rows, cols, rng)
                    y0 = _py_matvec_ref(gtype, raw, rows, cols, x)
                    in_gguf = tdir / f"in_{name}.gguf"
                    out_gguf = tdir / f"out_{name}.gguf"
                    _write_gguf_v3(in_gguf, [], [("w.weight", (cols, rows), gtype, raw)])
                    conv = subprocess.run(
                        [GGUF2JTQ2_BIN, str(in_gguf), str(out_gguf), "--preset", "j6", "--threads", "2"],
                        capture_output=True, text=True,
                    )
                    self.assertEqual(conv.returncode, 0, f"{name}: {conv.stdout}\n{conv.stderr}")
                    jtq_t, jtq_off = _parse_tensor_offset_and_type(out_gguf, "w.weight")
                    self.assertEqual(jtq_t, GGML_TYPE_JTQ2)
                    driver = tdir / f"cmp_{name}.jy"
                    driver.write_text(
                        f"""
pack8 p1[256]
array m1[4]
f32 x[{cols}]
f32 y1[{rows}]
{x_inits}
l1 = str_put(p1, 0, "{out_gguf}")
r1 = file_mmap_open(p1, m1, l1)
c1 = jtq2_matvec_mmap(y1, m1, x, {jtq_off}, {rows}, {cols}, 1)
r = 0
while r < {rows}
  print(y1[r])
  r = r + 1
end
rc1 = file_mmap_close(m1)
""".lstrip(),
                        encoding="utf-8",
                    )
                    run = subprocess.run([JY, str(driver)], capture_output=True, text=True)
                    self.assertEqual(run.returncode, 0, f"{name}: {run.stdout}\n{run.stderr}")
                    y1 = [float(ln.strip()) for ln in run.stdout.splitlines() if ln.strip()]
                    self.assertEqual(len(y1), rows)
                    sig = sum(a * a for a in y0)
                    err = sum((a - b) ** 2 for a, b in zip(y0, y1))
                    sqnr = 99.9 if err == 0.0 else 10.0 * math.log10(sig / err)
                    self.assertGreater(sqnr, 25.0, f"{name}: dequant mismatch vs Python ref! sig={sig} err={err} sqnr={sqnr:.2f} dB")

    def test_removed_q2_k_is_rejected_by_converters_and_qkv(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            src = tdir / "removed_q2_k.gguf"
            raw = _make_random_block_tensor(
                GGML_TYPE_Q2_K, 8, 256, random.Random(10)
            )
            _write_gguf_v3(
                src, [], [("w.weight", (256, 8), GGML_TYPE_Q2_K, raw)]
            )
            commands = [
                [GGUF2JTQ2_BIN, str(src), str(tdir / "native.gguf"), "--preset", "j6"],
                [JY, str(ROOT / "selfhost/jquant/jtq_convert.jy"), str(src),
                 str(tdir / "jtq1.gguf"), "--preset", "16", "--yes", "--no-sqnr"],
                [JY, str(ROOT / "selfhost/jquant/gguf2jtq2.jy"), str(src),
                 str(tdir / "selfhost.gguf"), "--preset", "j2"],
            ]
            for command in commands:
                with self.subTest(converter=Path(command[1]).name):
                    result = subprocess.run(
                        command, capture_output=True, text=True, timeout=180
                    )
                    self.assertNotEqual(
                        result.returncode, 0,
                        f"removed Q2_K was accepted: {result.stdout}\n{result.stderr}",
                    )
                    self.assertIn(
                        "unsupported", (result.stdout + result.stderr).lower()
                    )

            # Every Q/K/V segment must be rejected without overwriting its output.
            raw = tdir / "removed_q2_k.bin"
            raw.write_bytes(bytes(256))
            driver = tdir / "reject_qkv.jy"
            driver.write_text("""pack8 p[256]
array mm[4]
array desc[12]
f32 oq[1]
f32 ok[1]
f32 ov[1]
f32 xf[256]
pack8 xi[256]
f32 xs[8]
fn run_test()
  n = argv(p, 1)
  rc = file_mmap_open(p, mm, n)
  if rc != 0
    return 2
  end
  desc[0] = 0
  desc[1] = 10
  desc[2] = 1
  desc[3] = 0
  desc[4] = 10
  desc[5] = 1
  desc[6] = 0
  desc[7] = 10
  desc[8] = 1
  desc[9] = 256
  desc[10] = 0
  desc[11] = 1
  oq[0] = 123.0
  ok[0] = 456.0
  ov[0] = 789.0
  r = qkv_mmap(oq, ok, ov, desc, mm, xf, xi, xs)
  print(r)
  print(oq[0])
  print(ok[0])
  print(ov[0])
  tmp = file_mmap_close(mm)
  return 0
end
run_test()
""", encoding="utf-8")
            expected = [0.0, 123.0, 456.0, 789.0]
            vm = subprocess.run(
                [JY, str(driver), str(raw)], capture_output=True, text=True, timeout=180
            )
            self.assertEqual(vm.returncode, 0, f"{vm.stdout}\n{vm.stderr}")
            self.assertEqual([float(line) for line in vm.stdout.splitlines()], expected)

            elf = tdir / "reject_qkv.elf"
            comp = subprocess.run(
                [JYC, str(driver), "-o", str(elf)],
                capture_output=True, text=True, timeout=180,
            )
            self.assertEqual(comp.returncode, 0, f"{comp.stdout}\n{comp.stderr}")
            aot = LinuxAArch64Emu(
                str(elf), argv=[str(elf), str(raw)], max_steps=100_000_000
            )
            self.assertEqual(aot.run(), 0, aot.stdout.decode(errors="replace"))
            lines = aot.stdout.decode(errors="replace").splitlines()
            self.assertEqual([float(line) for line in lines], expected)

    def test_jtq1_flattened_expert_ranges_vm_and_aot(self) -> None:
        cols, rows_per_expert, n_experts = 256, 2, 2
        # Each flattened row is constant, making the expected dot products exact.
        raw = b"".join(
            struct.pack("<e", float(row + 1))
            for row in range(rows_per_expert * n_experts)
            for _ in range(cols)
        )
        x = [(i % 13 - 6) * 0.03125 for i in range(cols)]
        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            src = tdir / "flat_experts.gguf"
            out = tdir / "flat_experts_jtq1.gguf"
            _write_gguf_v3(
                src, [],
                [("blk.0.ffn_gate_exps.weight",
                  (cols, rows_per_expert, n_experts), GGML_TYPE_F16, raw)],
            )
            converted = subprocess.run(
                [JY, str(ROOT / "selfhost/jquant/jtq_convert.jy"), str(src), str(out),
                 "--preset", "16", "--yes", "--no-sqnr"],
                capture_output=True, text=True, timeout=180,
            )
            self.assertEqual(converted.returncode, 0, converted.stdout + converted.stderr)
            jtq_type, base = _parse_tensor_offset_and_type(out, "blk.0.ffn_gate_exps.weight")
            self.assertEqual(jtq_type, 104)  # JTQ1 FP16 profile
            x_init = "\n".join(
                f"  ts_xb[{i}] = {value:.10f}\n  ts_x[{i}] = {value:.10f}"
                for i, value in enumerate(x)
            )
            driver = tdir / "flat_expert_ranges.jy"
            driver.write_text(
                f'''include "{(ROOT / "lib/transformer_stream.jy").as_posix()}"
pack8 p[4096]
fn run_test()
  ts_init()
  n = argv(p, 1)
  fd = file_open(p, n)
  if fd < 0
    return 1
  end
  ts_st[0] = fd
  ts_st[25] = 0
{x_init}
  print(ts_expert_base({base}, 104, 1, {rows_per_expert}, 0))
  print(ts_matvec_expert({base}, 104, 1, {rows_per_expert}, 0, {rows_per_expert}, {cols}, 1, 0))
  print(ts_mv_out[0])
  print(ts_mv_out[1])
  print(ts_dot_expert({base}, 104, 1, {rows_per_expert}, 1, {cols}, 0, 0))
  print(ts_expert_base({base}, 104, 0 - 1, {rows_per_expert}, 0))
  print(ts_expert_base({base}, 104, {n_experts}, {rows_per_expert}, 0))
  print(ts_matvec_expert({base}, 104, 1, {rows_per_expert}, {rows_per_expert}, 1, {cols}, 1, 0))
  tmp = file_close(fd)
  return 0
end
run_test()
''', encoding="utf-8")
            vm = subprocess.run(
                [JY, str(driver), str(out)], capture_output=True, text=True, timeout=180
            )
            self.assertEqual(vm.returncode, 0, vm.stdout + vm.stderr)
            elf = tdir / "flat_expert_ranges.elf"
            built = subprocess.run(
                [JY, "build", str(driver), "-o", str(elf)],
                capture_output=True, text=True, timeout=180,
            )
            self.assertEqual(built.returncode, 0, built.stdout + built.stderr)
            emu = LinuxAArch64Emu(
                str(elf), argv=[str(elf), str(out)], max_steps=100_000_000
            )
            self.assertEqual(emu.run(), 0, emu.stdout.decode("utf-8", "replace"))
            vm_values = [float(line) for line in vm.stdout.splitlines() if line.strip()]
            aot_values = [float(line) for line in emu.stdout.decode().splitlines() if line.strip()]
            self.assertEqual(len(vm_values), 8, vm.stdout)
            self.assertEqual(len(aot_values), 8, emu.stdout)
            expected_sum = sum(x)
            expected = [None, 1.0, 3.0 * expected_sum, 4.0 * expected_sum,
                        4.0 * expected_sum, -2.0, -4.0, 0.0]
            self.assertGreaterEqual(vm_values[0], 0)
            self.assertGreaterEqual(aot_values[0], 0)
            for got_vm, got_aot, want in zip(vm_values[1:], aot_values[1:], expected[1:]):
                self.assertAlmostEqual(got_vm, want, delta=1e-5)
                self.assertAlmostEqual(got_aot, want, delta=1e-5)

    def test_jtq1_row_offset_limit_vm_and_aot(self) -> None:
        """The 1,000,000-entry table keeps index 999,999 valid and rejects the next one."""
        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            driver = tdir / "row_limit.jy"
            driver.write_text(
                f'''include "{(ROOT / "lib/jtq.jy").as_posix()}"
fn run_test()
  rc = jtq_set_row_offset(999999, 42)
  print(rc)
  print(jtq_row_offsets[999999])
  rc = jtq_set_row_offset(1000000, 7)
  print(rc)
  return 0
end
run_test()
''',
                encoding="utf-8",
            )
            expected = ["0", "42", "-2"]
            vm = subprocess.run([JY, str(driver)], capture_output=True, text=True, timeout=180)
            self.assertEqual(vm.returncode, 0, vm.stdout + vm.stderr)
            self.assertEqual(vm.stdout.strip().splitlines(), expected)
            elf = tdir / "row_limit.elf"
            built = subprocess.run([JY, "build", str(driver), "-o", str(elf)], capture_output=True, text=True, timeout=180)
            self.assertEqual(built.returncode, 0, built.stdout + built.stderr)
            emu = LinuxAArch64Emu(str(elf), argv=[str(elf)], max_steps=100_000_000)
            self.assertEqual(emu.run(), 0, emu.stdout.decode("utf-8", "replace"))
            self.assertEqual(emu.stdout.decode().strip().splitlines(), expected)

    def test_threads_determinism_and_dimp(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            src = tdir / "mini.gguf"
            _make_mini_qwen2_gguf(src)
            o1 = tdir / "o1.gguf"
            o4 = tdir / "o4.gguf"
            od = tdir / "od.gguf"
            dimp = tdir / "dimp.f32"
            dimp.write_bytes(struct.pack("<64f", *[0.25 if (i % 8 == 0) else 4.0 for i in range(64)]))
            r1 = subprocess.run([GGUF2JTQ2_BIN, str(src), str(o1), "--preset", "j2", "--threads", "1"], capture_output=True, text=True)
            r4 = subprocess.run([GGUF2JTQ2_BIN, str(src), str(o4), "--preset", "j2", "--threads", "4"], capture_output=True, text=True)
            rd = subprocess.run([GGUF2JTQ2_BIN, str(src), str(od), "--preset", "j2", "--threads", "2", "--dimp", str(dimp)], capture_output=True, text=True)
            self.assertEqual(r1.returncode, 0, r1.stderr)
            self.assertEqual(r4.returncode, 0, r4.stderr)
            self.assertEqual(rd.returncode, 0, rd.stderr)
            h1 = hashlib.sha256(o1.read_bytes()).hexdigest()
            h4 = hashlib.sha256(o4.read_bytes()).hexdigest()
            hd = hashlib.sha256(od.read_bytes()).hexdigest()
            self.assertEqual(h1, h4, "multi-threaded conversion must be byte-deterministic")
            self.assertNotEqual(h1, hd, "--dimp should alter JTQ2 encoding")

    def test_transformer_stream_vm_and_arm64_compile(self) -> None:
        ts_src = transformer_stream_source(ROOT)
        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            src = tdir / "mini_f32.gguf"
            _make_mini_qwen2_gguf(src)
            results: dict[str, int] = {}
            last_driver = None
            for preset in ("f32", "j6", "j3", "j2"):
                if preset == "f32":
                    mpath = src
                else:
                    mpath = tdir / f"mini_{preset}.gguf"
                    conv = subprocess.run([GGUF2JTQ2_BIN, str(src), str(mpath), "--preset", preset, "--threads", "4"], capture_output=True, text=True)
                    self.assertEqual(conv.returncode, 0, conv.stderr)
                driver = tdir / f"run_ts_{preset}.jy"
                driver.write_text(
                    ts_src
                    + f'\npl = str_put(ts_path, 0, "{mpath}")\n'
                    + 'rc = ts_open_gguf(pl)\n'
                    + 'print(rc)\n'
                    + 'if rc == 0\n'
                    + '  tok = ts_forward_token(1, 0, 0 - 1)\n'
                    + '  print(tok)\n'
                    + '  ts_close()\n'
                    + 'end\n',
                    encoding="utf-8",
                )
                last_driver = driver
                run = subprocess.run([JY, str(driver)], capture_output=True, text=True)
                self.assertEqual(run.returncode, 0, f"{preset}: {run.stdout}\n{run.stderr}")
                lines = [ln.strip() for ln in run.stdout.splitlines() if ln.strip()]
                self.assertEqual(len(lines), 2, f"{preset}: bad output {run.stdout!r}")
                self.assertEqual(int(lines[0]), 0, f"{preset}: ts_open_gguf failed with {lines[0]}")
                tok = int(lines[1])
                self.assertTrue(0 <= tok < 32, f"{preset}: out of range token {tok}")
                results[preset] = tok
            self.assertEqual(results["j6"], results["f32"], f"j6 should match f32 top token: {results}")

            # Verify zero-libc AArch64 ELF64 compilation succeeds with jtq2_matvec_mmap enabled
            assert last_driver is not None
            elf = tdir / "run_ts.elf"
            comp = subprocess.run([JYC, str(last_driver), "-o", str(elf)], capture_output=True, text=True)
            self.assertEqual(comp.returncode, 0, f"{comp.stdout}\n{comp.stderr}")
            self.assertTrue(elf.is_file() and elf.stat().st_size > 100000)

    def test_vq2d_v3_presets_and_gemm_mmap(self) -> None:
        rng = random.Random(2026)
        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            rows, cols = 32, 256
            raw = _make_random_block_tensor(GGML_TYPE_F32, rows, cols, rng)
            # Inject large outlier so escape entries are exercised
            vals = list(struct.unpack(f"<{rows * cols}f", raw))
            vals[3 * cols + 17] = 14.5
            vals[7 * cols + 211] = -12.25
            raw = struct.pack(f"<{rows * cols}f", *vals)
            src = tdir / "vq_src.gguf"
            _write_gguf_v3(src, [], [("w.weight", (cols, rows), GGML_TYPE_F32, raw)])

            x = [((i % 19) - 9) * 0.08 for i in range(cols)]
            x_inits = "\n".join(f"x[{i}] = {x[i]:.6f}" for i in range(cols))
            xm_inits = []
            for tk in range(7):
                sc = 0.4 + 0.15 * tk
                for i in range(cols):
                    xm_inits.append(f"xm[{tk * cols + i}] = {x[i] * sc:.6f}")
            xm_txt = "\n".join(xm_inits)

            for preset, expect_vq, expect_sub16, expect_esc in (
                ("j2", True, False, False),
                ("j2vq16", True, True, False),
                ("j2+", True, True, True),
                ("j2-tans", False, False, False),
            ):
                out = tdir / f"vq_{preset}.gguf"
                conv = subprocess.run(
                    [GGUF2JTQ2_BIN, str(src), str(out), "--preset", preset, "--threads", "2"],
                    capture_output=True, text=True,
                )
                self.assertEqual(conv.returncode, 0, f"{preset}: {conv.stdout}\n{conv.stderr}")
                gtype, off = _parse_tensor_offset_and_type(out, "w.weight")
                self.assertEqual(gtype, GGML_TYPE_JTQ2)
                # Inspect JTQ2TensorHdr directly at absolute file offset returned by _parse_tensor_offset_and_type
                data = out.read_bytes()
                # JTQ2TensorHdr: rows(0), cols(4), rpad(8), cpad(12), flags(16), n_sym(20), kmax(22), delta(24), dz(26), n_esc(28), blob_bytes(32)
                t_rows, t_cols, _, _, flags, _, _, _, _, n_esc, _ = struct.unpack_from("<IIIIIHHHHIQ", data, off)
                self.assertEqual((t_rows, t_cols), (rows, cols))
                self.assertEqual(bool(flags & 8), expect_vq, f"{preset}: flags={flags:#x}")
                if expect_vq:
                    self.assertEqual(bool(flags & 32), expect_sub16, f"{preset}: flags={flags:#x}")
                    self.assertEqual(bool(flags & 16), expect_esc, f"{preset}: flags={flags:#x}")
                    if expect_esc:
                        self.assertGreater(n_esc, 0)
                else:
                    continue

                # Parity between jtq2_matvec_mmap and gemm_mmap (m=1,3,7, ttype=100)
                drv = tdir / f"par_{preset}.jy"
                drv.write_text(
                    f"""
pack8 p1[256]
array m1[4]
f32 x[{cols}]
f32 xm[{7 * cols}]
f32 ymv[{rows}]
f32 yg[{7 * rows}]
{x_inits}
{xm_txt}
l1 = str_put(p1, 0, "{out}")
rc = file_mmap_open(p1, m1, l1)
r0 = jtq2_matvec_mmap(ymv, m1, x, {off}, {rows}, {cols}, 1)
g1 = gemm_mmap(yg, m1, xm, {off}, {rows}, {cols}, 1, 100)
i = 0
while i < {rows}
  print(ymv[i])
  i = i + 1
end
i = 0
while i < {rows}
  print(yg[i])
  i = i + 1
end
g3 = gemm_mmap(yg, m1, xm, {off}, {rows}, {cols}, 3, 100)
s3 = 0.0
i = 0
while i < {3 * rows}
  s3 = s3 + yg[i]
  i = i + 1
end
print(s3)
g7 = gemm_mmap(yg, m1, xm, {off}, {rows}, {cols}, 7, 100)
s7 = 0.0
i = 0
while i < {7 * rows}
  s7 = s7 + yg[i]
  i = i + 1
end
print(s7)
rc = file_mmap_close(m1)
""".lstrip(),
                    encoding="utf-8",
                )
                run = subprocess.run([JY, str(drv)], capture_output=True, text=True)
                self.assertEqual(run.returncode, 0, f"{preset}: {run.stdout}\n{run.stderr}")
                nums = [float(ln.strip()) for ln in run.stdout.splitlines() if ln.strip()]
                self.assertEqual(len(nums), 2 * rows + 2)
                ymv = nums[:rows]
                yg1 = nums[rows:2 * rows]
                for a, b in zip(ymv, yg1):
                    # xm[0] == 0.4 * x, so gemm m=1 should equal 0.4 * matvec closely
                    self.assertLess(abs(b - 0.4 * a), 2e-2, f"{preset}: ymv={a} yg1={b}")
                self.assertTrue(all(math.isfinite(v) for v in nums))

                # Also verify zero-libc ARM64 compile succeeds with gemm_mmap(ttype=100)
                elf = tdir / f"par_{preset}.elf"
                comp = subprocess.run([JYC, str(drv), "-o", str(elf)], capture_output=True, text=True)
                self.assertEqual(comp.returncode, 0, f"{preset}: {comp.stdout}\n{comp.stderr}")
                self.assertTrue(elf.is_file() and elf.stat().st_size > 80000)


if __name__ == "__main__":
    unittest.main()
