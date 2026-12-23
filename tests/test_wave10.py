"""Wave 10 tests: IQ3_XXS, dynamic SYS_mmap (mm_*), INT4 KV, >2048 ctx,
batch 1..32, fused RMSNorm+Q8 / SwiGLU+Q8, model-aware --chat, newline round-trip."""

import math
import os
import re
import struct
import subprocess
import tempfile
import unittest

from tests.run_arm64_emu import LinuxAArch64Emu

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
JYTRON = os.path.join(ROOT, "native", "jytron")
JYTRON_ASAN = "/tmp/jytron_asan"


def _load_iq3_tables():
    with open(os.path.join(ROOT, "native", "jy_iq3_tables.h"), encoding="utf-8") as _f:
        txt = _f.read()
    ks = [
        int(x, 0)
        for x in re.findall(
            r"\b\d+\b",
            re.search(r"ksigns_iq2xs\[128\]\s*=\s*\{(.*?)\};", txt, re.S).group(1),
        )
    ]
    gr = [
        int(x, 0)
        for x in re.findall(
            r"0x[0-9a-fA-F]+",
            re.search(r"iq3xxs_grid\[256\]\s*=\s*\{(.*?)\};", txt, re.S).group(1),
        )
    ]
    assert len(ks) == 128 and len(gr) == 256
    return ks, gr


KSIGNS, IQ3GRID = _load_iq3_tables()


def pack_iq3_xxs_matrix(rows, cols, seed=42):
    assert cols % 256 == 0
    nb = cols // 256
    buf = bytearray()
    ref = []
    st = seed
    for _r in range(rows):
        row_f = []
        for _b in range(nb):
            st = (st * 1103515245 + 12345) & 0xFFFFFFFF
            df = ((st >> 16) % 20 + 1) * 0.0025
            buf += struct.pack("<e", df)
            d = struct.unpack("<e", struct.pack("<e", df))[0]
            qs = bytearray(64)
            scs = bytearray(32)
            for i in range(64):
                st = (st * 1103515245 + 12345) & 0xFFFFFFFF
                qs[i] = (st >> 16) & 0xFF
            buf += qs
            for ib in range(8):
                st = (st * 1103515245 + 12345) & 0xFFFFFFFF
                aux = st & 0xFFFFFFFF
                scs[ib * 4 : ib * 4 + 4] = struct.pack("<I", aux)
                db = d * (0.5 + ((aux >> 28) & 15)) * 0.5
                for l in range(4):
                    sg = KSIGNS[(aux >> (7 * l)) & 127]
                    g1 = IQ3GRID[qs[ib * 8 + 2 * l]]
                    g2 = IQ3GRID[qs[ib * 8 + 2 * l + 1]]
                    for j in range(4):
                        v = float((g1 >> (8 * j)) & 0xFF)
                        if sg & (1 << j):
                            v = -v
                        row_f.append(db * v)
                    for j in range(4):
                        v = float((g2 >> (8 * j)) & 0xFF)
                        if sg & (1 << (j + 4)):
                            v = -v
                        row_f.append(db * v)
            buf += scs
        ref.append(row_f)
    return bytes(buf), ref


def gguf_str(s):
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def make_synth_gguf(
    d=64,
    ffn=64,
    n_heads=2,
    n_kv=2,
    n_layers=1,
    ctx_len=3072,
    vocab=None,
    embed_iq3=False,
    w_typ=0,
):
    if vocab is None:
        vocab = [
            "<unk>",
            "<s>",
            "</s>",
            "hello",
            "Ġworld",
            "Ċ",
            "<|im_start|>",
            "<|im_end|>",
            "user",
            "assistant",
        ]
    n_vocab = len(vocab)
    kvs = [
        ("general.architecture", 8, gguf_str("llama")),
        ("llama.context_length", 4, struct.pack("<I", ctx_len)),
        ("llama.embedding_length", 4, struct.pack("<I", d)),
        ("llama.block_count", 4, struct.pack("<I", n_layers)),
        ("llama.feed_forward_length", 4, struct.pack("<I", ffn)),
        ("llama.attention.head_count", 4, struct.pack("<I", n_heads)),
        ("llama.attention.head_count_kv", 4, struct.pack("<I", n_kv)),
        ("llama.attention.layer_norm_rms_epsilon", 6, struct.pack("<f", 1e-5)),
        ("llama.rope.freq_base", 6, struct.pack("<f", 10000.0)),
        ("tokenizer.ggml.bos_token_id", 4, struct.pack("<I", 1)),
        ("tokenizer.ggml.eos_token_id", 4, struct.pack("<I", 2)),
    ]
    tok_arr = struct.pack("<IQ", 8, n_vocab) + b"".join(gguf_str(t) for t in vocab)
    kvs.append(("tokenizer.ggml.tokens", 9, tok_arr))

    def f32_tensor(vals):
        return struct.pack(f"<{len(vals)}f", *vals)

    tensors = []
    pos = 0

    def add(name, shape, typ, raw):
        nonlocal pos
        if pos % 32:
            pos += 32 - (pos % 32)
        tensors.append((name, shape, typ, pos, raw))
        pos += len(raw)

    # token_embd
    if embed_iq3:
        raw_e, ref_e = pack_iq3_xxs_matrix(n_vocab, d, seed=7)
        add("token_embd.weight", [d, n_vocab], 19, raw_e)
    else:
        ref_e = [[((i * 7 + j * 3) % 11 - 5) * 0.05 for j in range(d)] for i in range(n_vocab)]
        add("token_embd.weight", [d, n_vocab], 0, f32_tensor([v for r in ref_e for v in r]))
    add("output_norm.weight", [d], 0, f32_tensor([1.0] * d))
    kv_dim = (d * n_kv) // n_heads
    for l in range(n_layers):
        p = f"blk.{l}."
        add(p + "attn_norm.weight", [d], 0, f32_tensor([1.0] * d))
        add(p + "ffn_norm.weight", [d], 0, f32_tensor([1.0] * d))
        for nm, rows, cols in [
            ("attn_q", d, d),
            ("attn_k", kv_dim, d),
            ("attn_v", kv_dim, d),
            ("attn_output", d, d),
            ("ffn_gate", ffn, d),
            ("ffn_up", ffn, d),
            ("ffn_down", d, ffn),
        ]:
            if w_typ == 19 and cols % 256 == 0:
                raw, _ = pack_iq3_xxs_matrix(rows, cols, seed=100 + l * 17 + len(nm))
                add(p + nm + ".weight", [cols, rows], 19, raw)
            else:
                vals = [
                    math.sin(0.13 * (l + 1) + 0.07 * r + 0.03 * c + 0.01 * len(nm)) * 0.1
                    for r in range(rows)
                    for c in range(cols)
                ]
                add(p + nm + ".weight", [cols, rows], 0, f32_tensor(vals))

    hdr = bytearray(b"GGUF")
    hdr += struct.pack("<IQQ", 3, len(tensors), len(kvs))
    for k, vt, raw in kvs:
        hdr += gguf_str(k) + struct.pack("<I", vt) + raw
    for nm, shape, typ, off, _raw in tensors:
        hdr += gguf_str(nm) + struct.pack("<I", len(shape))
        for s in shape:
            hdr += struct.pack("<Q", s)
        hdr += struct.pack("<IQ", typ, off)
    while len(hdr) % 32:
        hdr += b"\x00"
    data = bytearray()
    for _nm, _shape, _typ, off, raw in tensors:
        while len(data) < off:
            data += b"\x00"
        data += raw
    return bytes(hdr + data), ref_e


class Wave10Tests(unittest.TestCase):
    def _run_vm_and_aot(self, src, bin_path="", hwcap=1 << 20, forbid_sdot=False, args=()):
        with tempfile.TemporaryDirectory() as td:
            jyp = os.path.join(td, "t.jy")
            elf = os.path.join(td, "t.elf")
            with open(jyp, "w") as f:
                f.write(src)
            vm_bin = JYTRON_ASAN if os.path.exists(JYTRON_ASAN) else JYTRON
            vm = subprocess.run(
                [vm_bin, jyp] + list(args),
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertEqual(vm.returncode, 0, f"VM err: {vm.stderr}\n{vm.stdout}")
            bc = subprocess.run(
                [JYTRON, "build", jyp, "-o", elf],
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertEqual(bc.returncode, 0, f"BUILD err: {bc.stderr}")
            emu = LinuxAArch64Emu(elf, argv=[elf] + list(args))
            emu.set_auxv_hwcap(hwcap, forbid_sdot=forbid_sdot)
            rc = emu.run()
            self.assertEqual(rc, 0, f"AOT rc={rc} out={emu.stdout!r}")
            return (
                vm.stdout.strip().splitlines(),
                emu.stdout.decode("utf-8", "replace").strip().splitlines(),
            )

    def test_w10_mm_alloc_oob_and_lifecycle_asan(self):
        src = """
array m[4]
m[0] = 0 - 1
rc = mm_alloc_rw(m, 8192)
print(rc)
print(mm_u8_write(m, 5000, 173))
print(mm_u8_read(m, 5000))
print(mm_f32_write(m, 1000, 3.25))
print(mm_f32_read(m, 1000))
print(mm_free(m))
print(mm_free(m))
"""
        vm_out, aot_out = self._run_vm_and_aot(src)
        self.assertEqual(len(vm_out), len(aot_out))
        for a, b in zip(vm_out, aot_out):
            self.assertAlmostEqual(float(a), float(b), places=6)
        self.assertEqual(vm_out[:4] + vm_out[5:], ["0", "0", "173", "0", "0", "0"])
        self.assertAlmostEqual(float(vm_out[4]), 3.25, places=6)
        # Verify negative/OOB/use-after-free/0-byte fail cleanly under ASan+UBSan
        vm_bin = JYTRON_ASAN if os.path.exists(JYTRON_ASAN) else JYTRON
        for bad_src, expect_sub in [
            ("array m[4]\nm[0] = 0 - 1\nprint(mm_u8_read(m, 0))\n", "mm_u8_read"),
            ("array m[4]\nrc = mm_alloc_rw(m, 8192)\nprint(mm_u8_write(m, 8192, 9))\n", "out of bounds"),
            ("array m[4]\nrc = mm_alloc_rw(m, 8192)\nprint(mm_u8_write(m, 0 - 1, 9))\n", "out of bounds"),
            ("array m[4]\nrc = mm_alloc_rw(m, 8192)\nprint(mm_f32_write(m, 2048, 1.5))\n", "out of bounds"),
            ("array m[4]\nrc = mm_alloc_rw(m, 8192)\nt = mm_free(m)\nprint(mm_u8_read(m, 0))\n", "mm_u8_read"),
        ]:
            with tempfile.TemporaryDirectory() as td:
                jp = os.path.join(td, "bad.jy")
                with open(jp, "w") as f:
                    f.write(bad_src)
                r = subprocess.run([vm_bin, jp], capture_output=True, text=True, timeout=30)
                self.assertNotEqual(r.returncode, 0, f"expected fail for {bad_src!r}: {r.stdout} {r.stderr}")
                self.assertNotIn("AddressSanitizer", r.stderr)
                self.assertNotIn("runtime error", r.stderr)
                self.assertIn(expect_sub, r.stderr)
        with tempfile.TemporaryDirectory() as td:
            jp = os.path.join(td, "zero.jy")
            with open(jp, "w") as f:
                f.write("array m[4]\nprint(mm_alloc_rw(m, 0))\n")
            r = subprocess.run([vm_bin, jp], capture_output=True, text=True, timeout=30)
            self.assertEqual(r.returncode, 0)
            self.assertEqual(r.stdout.strip(), "-1")
            self.assertNotIn("AddressSanitizer", r.stderr)

    def test_w10_iq3_xxs_gguf_embed_dot_and_mmap(self):
        gguf_bytes, ref_e = make_synth_gguf(
            d=256, ffn=256, n_heads=4, n_kv=4, n_layers=1, ctx_len=64, embed_iq3=True, w_typ=19
        )
        with tempfile.TemporaryDirectory() as td:
            gp = os.path.join(td, "iq3.gguf")
            with open(gp, "wb") as f:
                f.write(gguf_bytes)
            with open(os.path.join(ROOT, "lib", "transformer_stream.jy")) as f:
                lib_src = f.read()
            src = (
                lib_src
                + f"""
rc = ts_init()
str_put(ts_path, 0, "{gp}")
rc = ts_open_gguf({len(gp)})
print(rc)
print(ts_load_embed(3, 256))
print(ts_x[0])
print(ts_x[127])
print(ts_x[255])
print(ts_st[20])
nxt = ts_forward_token(3, 0, 0)
print(nxt)
print(ts_top_id[0])
print(ts_top_val[0])
tmp = ts_close()
"""
            )
            vm_out, aot_out = self._run_vm_and_aot(src, bin_path=gp)
            self.assertEqual(vm_out[0], "0")
            self.assertEqual(vm_out[1], "0")
            self.assertAlmostEqual(float(vm_out[2]), ref_e[3][0], places=4)
            self.assertAlmostEqual(float(vm_out[3]), ref_e[3][127], places=4)
            self.assertAlmostEqual(float(vm_out[4]), ref_e[3][255], places=4)
            self.assertEqual(vm_out[6], aot_out[6], f"nxt mismatch VM={vm_out} AOT={aot_out}")
            self.assertEqual(vm_out[7], aot_out[7])
            self.assertAlmostEqual(float(vm_out[8]), float(aot_out[8]), delta=1e-2)

    def test_w10_kv_int4_dyn_mmap_and_long_ctx(self):
        gguf_bytes, _ = make_synth_gguf(d=16, ffn=16, n_heads=2, n_kv=2, n_layers=1, ctx_len=4096)
        with tempfile.TemporaryDirectory() as td:
            gp = os.path.join(td, "long.gguf")
            with open(gp, "wb") as f:
                f.write(gguf_bytes)
            with open(os.path.join(ROOT, "lib", "transformer_stream.jy")) as f:
                lib_src = f.read()
            src = (
                lib_src
                + f"""
rc = ts_init()
str_put(ts_path, 0, "{gp}")
rc = ts_open_gguf({len(gp)})
print(rc)
ts_st[30] = 0
ts_st[48] = 2560
print(ts_recompute_max_seq())
print(ts_st[45])
n0 = ts_forward_token(1, 0, 0)
n0b = ts_forward_token(3, 1, 0)
l0 = ts_top_val[0]
ts_st[30] = 1
ts_st[48] = 2560
print(ts_recompute_max_seq())
print(ts_st[45])
n1 = ts_forward_token(1, 0, 0)
n1b = ts_forward_token(3, 1, 0)
l1 = ts_top_val[0]
ts_st[30] = 2
ts_st[48] = 2560
print(ts_recompute_max_seq())
print(ts_st[45])
n2 = ts_forward_token(1, 0, 0)
n2b = ts_forward_token(3, 1, 0)
l2 = ts_top_val[0]
print(l0)
print(l1)
print(l2)
tmp = ts_close()
"""
            )
            vm_out, aot_out = self._run_vm_and_aot(src, bin_path=gp)
            self.assertEqual(len(vm_out), len(aot_out))
            for a, b in zip(vm_out[:7], aot_out[:7]):
                self.assertEqual(a, b)
            for a, b in zip(vm_out[7:], aot_out[7:]):
                self.assertAlmostEqual(float(a), float(b), delta=1e-4)
            self.assertEqual(vm_out[0], "0")
            # ctx=2560 > 2048 triggers dynamic SYS_mmap KV + scores (ts_st[45]=1)
            self.assertEqual(vm_out[1], "2560")
            self.assertEqual(vm_out[2], "1")
            self.assertEqual(vm_out[3], "2560")
            self.assertEqual(vm_out[4], "1")
            self.assertEqual(vm_out[5], "2560")
            self.assertEqual(vm_out[6], "1")
            l0, l1, l2 = float(vm_out[7]), float(vm_out[8]), float(vm_out[9])
            self.assertAlmostEqual(l0, l1, delta=5e-2)
            self.assertAlmostEqual(l0, l2, delta=0.25)

    def test_w10_fused_q8_parity_and_chat_newline_and_batch16(self):
        gguf_bytes, _ = make_synth_gguf(d=16, ffn=16, n_heads=2, n_kv=2, n_layers=1, ctx_len=128)
        with tempfile.TemporaryDirectory() as td:
            gp = os.path.join(td, "chat.gguf")
            with open(gp, "wb") as f:
                f.write(gguf_bytes)
            with open(os.path.join(ROOT, "lib", "transformer_stream.jy")) as f:
                lib_src = f.read()
            src = (
                lib_src
                + f"""
rc = ts_init()
str_put(ts_path, 0, "{gp}")
rc = ts_open_gguf({len(gp)})
print(ts_load_vocab())
print(ts_st[46])
str_put(ts_enc_in, 0, "<|im_start|>user")
u8_write(ts_enc_in, 16, 10)
nt = ts_encode_prompt(17, 0)
print(nt)
i = 0
while i < nt
  print(ts_ptoks[i])
  i = i + 1
end
print(ts_decode_tok_bytes(5))
print(u8_read(ts_tok_tmp, 0))
ts_st[23] = 1
ts_st[49] = 0
r0 = ts_forward_token(1, 0, 0)
lf = ts_top_val[0]
ts_st[49] = 1
r1 = ts_forward_token(1, 0, 0)
lu = ts_top_val[0]
print(r0)
print(r1)
print(lf)
print(lu)
ts_st[38] = 16
i = 0
while i < 16
  ts_ptoks[i] = 1 + (i % 4)
  i = i + 1
end
rb = ts_prefill_batch(16, 0)
print(rb)
tmp = ts_close()
"""
            )
            vm_bin = JYTRON_ASAN if os.path.exists(JYTRON_ASAN) else JYTRON
            jp = os.path.join(td, "batch16.jy")
            with open(jp, "w") as f:
                f.write(src)
            r_vm = subprocess.run([vm_bin, jp], capture_output=True, text=True, timeout=60)
            self.assertEqual(r_vm.returncode, 0, f"VM err: {r_vm.stderr}\n{r_vm.stdout}")
            vm_out = r_vm.stdout.strip().splitlines()
            # Also verify fused+chat+newline+batch in AOT emulator (fast n_tok=4)
            aot_src = src.replace("ts_prefill_batch(16, 0)", "ts_prefill_batch(4, 0)")
            # For exact parity compare n_tok=4 in VM vs AOT
            _, aot_out = self._run_vm_and_aot(aot_src, bin_path=gp)
            self.assertEqual(vm_out[:-3], aot_out[:-3])
            self.assertAlmostEqual(float(vm_out[-3]), float(aot_out[-3]), delta=1e-5)
            self.assertAlmostEqual(float(vm_out[-2]), float(aot_out[-2]), delta=1e-5)
            # ChatML detected (1)
            self.assertEqual(vm_out[1], "1")
            # "<|im_start|>user\n" encodes tok 6 (<|im_start|>) and trailing tok 5 (Ċ -> \n)
            nt = int(vm_out[2])
            toks = [int(x) for x in vm_out[3 : 3 + nt]]
            self.assertEqual(toks[0], 6)
            self.assertEqual(toks[-1], 5)
            # decode tok 5 -> 1 byte LF (10)
            self.assertEqual(vm_out[3 + nt], "1")
            self.assertEqual(vm_out[4 + nt], "10")
            # fused == unfused exact parity
            base = 5 + nt
            self.assertEqual(vm_out[base], vm_out[base + 1])
            self.assertAlmostEqual(float(vm_out[base + 2]), float(vm_out[base + 3]), delta=1e-6)

    def test_w10b_chat_punct_before_im_end_exact_special_tokens(self):
        # Mirrors SmolLM2-135M-Instruct vocab where "?<" (one merged token) can
        # swallow the trailing '?' of a user prompt and the leading '<' of
        # '<|im_end|>', shattering the special token unless emitted directly.
        vocab = [
            "<unk>",
            "<s>",
            "</s>",
            "?",
            "?<",
            "<",
            "|",
            "im",
            "_end",
            "_start",
            ">",
            "user",
            "ass",
            "istant",
            "Ċ",
            "What",
            "Ġis",
            "ĠParis",
            "<|im_start|>",
            "<|im_end|>",
            "assistant",
        ]
        gguf_bytes, _ = make_synth_gguf(
            d=16, ffn=16, n_heads=2, n_kv=2, n_layers=1, ctx_len=64, vocab=vocab
        )
        with tempfile.TemporaryDirectory() as td:
            gp = os.path.join(td, "punct_chat.gguf")
            with open(gp, "wb") as f:
                f.write(gguf_bytes)
            with open(os.path.join(ROOT, "lib", "transformer_stream.jy")) as f:
                lib_src = f.read()
            src = (
                lib_src
                + f"""
rc = ts_init()
str_put(ts_path, 0, "{gp}")
rc = ts_open_gguf({len(gp)})
print(ts_load_vocab())
print(ts_st[46])
str_put(ts_pat, 0, "<|im_start|>")
tok_s = ts_find_pat_tok(12)
str_put(ts_pat, 0, "<|im_end|>")
tok_e = ts_find_pat_tok(10)
print(tok_s)
print(tok_e)
n = 0
ts_ptoks[n] = tok_s
n = n + 1
str_put(ts_enc_in, 990, "user")
u8_write(ts_enc_in, 994, 10)
n = ts_encode_append(n, 990, 5)
str_put(ts_enc_in, 0, "What is Paris?")
n = ts_encode_append(n, 0, 14)
ts_ptoks[n] = tok_e
n = n + 1
u8_write(ts_enc_in, 990, 10)
n = ts_encode_append(n, 990, 1)
ts_ptoks[n] = tok_s
n = n + 1
str_put(ts_enc_in, 990, "assistant")
u8_write(ts_enc_in, 999, 10)
n = ts_encode_append(n, 990, 10)
print(n)
i = 0
while i < n
  print(ts_ptoks[i])
  i = i + 1
end
tmp = ts_close()
"""
            )
            vm_out, aot_out = self._run_vm_and_aot(src, bin_path=gp)
            self.assertEqual(vm_out, aot_out)
            self.assertEqual(vm_out[1], "1")
            tok_s, tok_e = int(vm_out[2]), int(vm_out[3])
            self.assertEqual((tok_s, tok_e), (18, 19))
            toks = [int(x) for x in vm_out[5 : 5 + int(vm_out[4])]]
            # Exact special tokens preserved; merged "?<" (4) never emitted; "assistant" (20) intact
            self.assertEqual(toks[0], 18)
            self.assertIn(19, toks)
            self.assertNotIn(4, toks)
            self.assertIn(20, toks)
            self.assertEqual(toks[-2:], [20, 14])
            # Also verify examples/jytron_llm.jy CLI --chat --tokens end-to-end
            with open(os.path.join(ROOT, "examples", "jytron_llm.jy")) as f:
                cli_src = f.read()
            cli_src = cli_src.replace(
                'include "../lib/transformer_stream.jy"', lib_src
            )
            jp = os.path.join(td, "cli.jy")
            with open(jp, "w") as f:
                f.write(cli_src)
            r = subprocess.run(
                [
                    JYTRON,
                    jp,
                    gp,
                    "--chat",
                    "--prompt",
                    "What is Paris?",
                    "--max-tokens",
                    "1",
                    "--tokens",
                ],
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(r.returncode, 0, f"CLI err: {r.stderr}\n{r.stdout}")
            cli_lines = r.stdout.strip().splitlines()
            cli_n = int(cli_lines[0])
            self.assertEqual(
                [int(x) for x in cli_lines[1 : 1 + cli_n]],
                [18, 11, 14, 15, 16, 17, 3, 19, 14, 18, 20, 14],
            )

    def test_w10c_olmoe_qknorm_2tok_parity(self):
        # Verifies optional per-layer full-vector QK-norm (OLMoE: attn_{q,k}_norm.weight)
        # applied BEFORE RoPE over 2 tokens (so Q.K is strongly sensitive to QK-norm)
        # matches exact Python reference and differs markedly from no-QK-norm.
        def gs(s):
            b = s.encode("utf-8")
            return struct.pack("<Q", len(b)) + b

        def kv_u(k, v):
            return gs(k) + struct.pack("<II", 4, v)

        def kv_f(k, v):
            return gs(k) + struct.pack("<If", 6, v)

        def kv_s(k, v):
            return gs(k) + struct.pack("<I", 8) + gs(v)

        d, ffn, nh, nkv, n_exp, k_use, vocab = 32, 32, 2, 2, 4, 2, 16
        hd, eps, theta = d // nh, 1e-5, 10000.0
        st = 12345

        def rnd(n, sc=0.15):
            nonlocal st
            out = []
            for _ in range(n):
                st = (st * 1103515245 + 12345) & 0xFFFFFFFF
                out.append((((st >> 16) % 2001) - 1000) / 1000.0 * sc)
            return out

        emb = rnd(vocab * d, 0.3)
        an = [0.7 + (i % 7) * 0.1 for i in range(d)]
        qn = [0.4 + (i % 11) * 0.25 for i in range(d)]
        kn = [2.0 - (i % 9) * 0.2 for i in range(d)]
        fn_w = [0.8 + (i % 5) * 0.08 for i in range(d)]
        on_w = [0.9 + (i % 3) * 0.1 for i in range(d)]
        wq, wk, wv, wo = rnd(d * d), rnd(d * d), rnd(d * d), rnd(d * d)
        w_inp = rnd(n_exp * d, 0.4)
        w_ge = rnd(n_exp * ffn * d, 0.2)
        w_ue = rnd(n_exp * ffn * d, 0.2)
        w_de = rnd(n_exp * d * ffn, 0.2)
        w_lm = rnd(vocab * d, 0.2)
        tensors = [
            ("token_embd.weight", (d, vocab), emb),
            ("output_norm.weight", (d,), on_w),
            ("output.weight", (d, vocab), w_lm),
            ("blk.0.attn_norm.weight", (d,), an),
            ("blk.0.attn_q.weight", (d, d), wq),
            ("blk.0.attn_k.weight", (d, d), wk),
            ("blk.0.attn_v.weight", (d, d), wv),
            ("blk.0.attn_output.weight", (d, d), wo),
            ("blk.0.attn_q_norm.weight", (d,), qn),
            ("blk.0.attn_k_norm.weight", (d,), kn),
            ("blk.0.ffn_norm.weight", (d,), fn_w),
            ("blk.0.ffn_gate_inp.weight", (d, n_exp), w_inp),
            ("blk.0.ffn_gate_exps.weight", (d, ffn, n_exp), w_ge),
            ("blk.0.ffn_up_exps.weight", (d, ffn, n_exp), w_ue),
            ("blk.0.ffn_down_exps.weight", (ffn, d, n_exp), w_de),
        ]
        kvs = [
            kv_s("general.architecture", "olmoe"),
            kv_u("olmoe.block_count", 1),
            kv_u("olmoe.embedding_length", d),
            kv_u("olmoe.feed_forward_length", ffn),
            kv_u("olmoe.attention.head_count", nh),
            kv_u("olmoe.attention.head_count_kv", nkv),
            kv_f("olmoe.rope.freq_base", theta),
            kv_f("olmoe.attention.layer_norm_rms_epsilon", eps),
            kv_u("olmoe.expert_count", n_exp),
            kv_u("olmoe.expert_used_count", k_use),
            kv_u("olmoe.context_length", 16),
        ]
        hdr = struct.pack("<4sIQQ", b"GGUF", 3, len(tensors), len(kvs)) + b"".join(kvs)
        tinfo, data = bytearray(), bytearray()
        for nm, dims, vals in tensors:
            while len(data) % 32:
                data.append(0)
            off = len(data)
            data.extend(struct.pack("<" + "f" * len(vals), *vals))
            tinfo += (
                gs(nm)
                + struct.pack("<I", len(dims))
                + struct.pack("<" + "Q" * len(dims), *dims)
                + struct.pack("<IQ", 0, off)
            )
        buf = bytearray(hdr + tinfo)
        while len(buf) % 32:
            buf.append(0)
        buf.extend(data)

        def rmsn(x, w):
            inv = 1.0 / math.sqrt(sum(v * v for v in x) / len(x) + eps)
            return [x[i] * inv * w[i] for i in range(len(x))]

        def mv(W, x, r, c):
            return [sum(W[i * c + j] * x[j] for j in range(c)) for i in range(r)]

        def silu(v):
            return v / (1.0 + math.exp(-v))

        def rope(vec, pos):
            out = vec[:]
            for h in range(nh):
                ho = h * hd
                for j in range(hd // 2):
                    ang = pos / (theta ** (2.0 * j / hd))
                    ca, sa = math.cos(ang), math.sin(ang)
                    x0, x1 = vec[ho + j], vec[ho + j + hd // 2]
                    out[ho + j] = x0 * ca - x1 * sa
                    out[ho + j + hd // 2] = x0 * sa + x1 * ca
            return out

        def ref_seq(use_qkn):
            ks, vs, logits = [], [], None
            for pos, tok in enumerate((3, 7)):
                x = emb[tok * d : (tok + 1) * d][:]
                xb = rmsn(x, an)
                q, k, v = mv(wq, xb, d, d), mv(wk, xb, d, d), mv(wv, xb, d, d)
                if use_qkn:
                    q, k = rmsn(q, qn), rmsn(k, kn)
                q, k = rope(q, pos), rope(k, pos)
                ks.append(k)
                vs.append(v)
                ao = [0.0] * d
                for h in range(nh):
                    ho = h * hd
                    sc = [
                        sum(q[ho + j] * ks[t][ho + j] for j in range(hd)) / math.sqrt(hd)
                        for t in range(pos + 1)
                    ]
                    mx = max(sc)
                    ex = [math.exp(a - mx) for a in sc]
                    sm = sum(ex)
                    p = [a / sm for a in ex]
                    for j in range(hd):
                        ao[ho + j] = sum(p[t] * vs[t][ho + j] for t in range(pos + 1))
                x = [x[i] + mv(wo, ao, d, d)[i] for i in range(d)]
                xb = rmsn(x, fn_w)
                rl = mv(w_inp, xb, n_exp, d)
                mx = max(rl)
                ex = [math.exp(a - mx) for a in rl]
                sm = sum(ex)
                pr = [a / sm for a in ex]
                top = sorted(range(n_exp), key=lambda i: -pr[i])[:k_use]
                ws = sum(pr[i] for i in top)
                acc = [0.0] * d
                for eid in top:
                    # OLMoE (llama.cpp olmoe.cpp): norm_w=false (raw softmax top-K weights)
                    ew = pr[eid]
                    ge = w_ge[eid * ffn * d : (eid + 1) * ffn * d]
                    ue = w_ue[eid * ffn * d : (eid + 1) * ffn * d]
                    de = w_de[eid * d * ffn : (eid + 1) * d * ffn]
                    g = [silu(a) * b for a, b in zip(mv(ge, xb, ffn, d), mv(ue, xb, ffn, d))]
                    dn = mv(de, g, d, ffn)
                    for i in range(d):
                        acc[i] += ew * dn[i]
                x = [x[i] + acc[i] for i in range(d)]
                logits = mv(w_lm, rmsn(x, on_w), vocab, d)
            return logits

        ref_on = ref_seq(True)
        ref_off = ref_seq(False)
        top_on = sorted(range(vocab), key=lambda i: -ref_on[i])[:5]
        top_off = sorted(range(vocab), key=lambda i: -ref_off[i])[:5]
        self.assertNotEqual(top_on, top_off)

        with tempfile.TemporaryDirectory() as td:
            gp = os.path.join(td, "olmoe_qkn.gguf")
            with open(gp, "wb") as f:
                f.write(buf)
            with open(os.path.join(ROOT, "lib", "transformer_stream.jy")) as f:
                lib_src = f.read()
            src = (
                lib_src
                + f"""
str_put(ts_path, 0, "{gp}")
rc = ts_open_gguf({len(gp)})
print(rc)
print(ts_l_qn_off[0] >= 0)
print(ts_l_kn_off[0] >= 0)
n0 = ts_forward_token(3, 0, 0)
n1 = ts_forward_token(7, 1, 0)
print(n1)
i = 0
while i < 5
  print(ts_top_id[i])
  print(ts_top_val[i])
  i = i + 1
end
tmp = ts_close()
"""
            )
            vm_out, aot_out = self._run_vm_and_aot(src, bin_path=gp)
            self.assertEqual(vm_out[:4], ["0", "1", "1", str(top_on[0])])
            self.assertEqual(aot_out[:4], ["0", "1", "1", str(top_on[0])])
            for i in range(5):
                self.assertEqual(int(vm_out[4 + 2 * i]), top_on[i])
                self.assertAlmostEqual(float(vm_out[5 + 2 * i]), ref_on[top_on[i]], delta=1e-3)
                self.assertEqual(int(aot_out[4 + 2 * i]), top_on[i])
                self.assertAlmostEqual(float(aot_out[5 + 2 * i]), ref_on[top_on[i]], delta=1e-3)


if __name__ == "__main__":
    unittest.main()
