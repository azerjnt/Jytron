"""Phase 1 tests: smart MADV eviction, dead ts_exp skip, G=32 grouped KV int4/int8, O(1) GPT-2 vocab."""
import math
import os
import struct
import subprocess
import tempfile
import time
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN = os.path.join(ROOT, "native", "jytron")
ASAN_BIN = "/tmp/jytron_asan"
from tests.run_arm64_emu import LinuxAArch64Emu
from tests.jy_test_utils import transformer_stream_source
LIB_TS = os.path.join(ROOT, "lib", "transformer_stream.jy")


def gpt2_bytes_to_unicode():
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    cs = list(bs)
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


def gguf_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def write_gguf_v3(path: str, kvs: list, tensors: list, align: int = 32):
    hdr = struct.pack("<4sIQQ", b"GGUF", 3, len(tensors), len(kvs))
    kv_b = b"".join(gguf_str(k) + struct.pack("<I", t) + v for k, t, v in kvs)
    t_info = bytearray()
    data = bytearray()
    for name, dims, ttype, raw in tensors:
        pad = (-len(data)) % align
        if pad:
            data.extend(b"\x00" * pad)
        off = len(data)
        data.extend(raw)
        t_info.extend(gguf_str(name))
        t_info.extend(struct.pack("<I", len(dims)))
        for dv in dims:
            t_info.extend(struct.pack("<Q", dv))
        t_info.extend(struct.pack("<IQ", ttype, off))
    pre = hdr + kv_b + bytes(t_info)
    pad = (-len(pre)) % align
    with open(path, "wb") as f:
        f.write(pre + b"\x00" * pad + bytes(data))


def pack_f32(vals) -> bytes:
    return struct.pack(f"<{len(vals)}f", *vals)


def make_tiny_gguf(path, d=512, nh=4, nkv=4, nl=1, ctx=64, vocab_list=None, add_weights=False):
    kvd = (d * nkv) // nh
    kvs = [
        ("general.alignment", 4, struct.pack("<I", 32)),
        ("llama.embedding_length", 4, struct.pack("<I", d)),
        ("llama.feed_forward_length", 4, struct.pack("<I", d)),
        ("llama.attention.head_count", 4, struct.pack("<I", nh)),
        ("llama.attention.head_count_kv", 4, struct.pack("<I", nkv)),
        ("llama.block_count", 4, struct.pack("<I", nl)),
        ("llama.context_length", 4, struct.pack("<I", ctx)),
    ]
    if vocab_list is not None:
        tok_arr = struct.pack("<IQ", 8, len(vocab_list)) + b"".join(gguf_str(t) for t in vocab_list)
        kvs.append(("tokenizer.ggml.tokens", 9, tok_arr))
    tensors = []
    if add_weights:
        nv = len(vocab_list) if vocab_list else 16
        emb = b"".join(
            pack_f32([math.sin(v * 0.37 + i * 0.13) * 0.4 for i in range(d)])
            for v in range(nv)
        )
        tensors.append(("token_embd.weight", [d, nv], 0, emb))
    write_gguf_v3(path, kvs, tensors)
    return kvd


class Phase1Tests(unittest.TestCase):
    def _run_vm(self, src, bin_exe=BIN, timeout=60):
        with tempfile.TemporaryDirectory() as td:
            sp = os.path.join(td, "p1.jy")
            with open(sp, "w") as f:
                f.write(src)
            r = subprocess.run([bin_exe, sp], capture_output=True, text=True, timeout=timeout)
            self.assertEqual(r.returncode, 0, msg=f"stderr={r.stderr}\nstdout={r.stdout}")
            return r.stdout.strip().splitlines()

    def _run_aot(self, src, elf_path, args=None, timeout=120):
        del timeout
        with tempfile.TemporaryDirectory() as td:
            sp = os.path.join(td, "p1_aot.jy")
            with open(sp, "w") as f:
                f.write(src)
            c = subprocess.run([BIN, "build", sp, "-o", elf_path], capture_output=True, text=True, timeout=60)
            self.assertEqual(c.returncode, 0, msg=f"build failed: {c.stderr}\n{c.stdout}")
            emu = LinuxAArch64Emu(elf_path, argv=[elf_path] + list(args or []))
            emu.set_auxv_hwcap(0, forbid_sdot=True)
            rc = emu.run()
            self.assertEqual(rc, 0, msg=f"emu rc={rc} out={emu.stdout!r}")
            return emu.stdout.decode("utf-8", "replace").strip().splitlines()

    def _lib_src(self):
        return transformer_stream_source(ROOT)

    def test_p1_1_smart_madv_evict(self):
        """ts_open_gguf leaves ts_st[26]=0 when MemAvailable >= 384 MiB (keeps warm DRAM pages)."""
        with tempfile.TemporaryDirectory() as td:
            gp = os.path.join(td, "ev.gguf")
            make_tiny_gguf(gp, d=64, nh=2, nkv=2, nl=1, ctx=64)
            src = (
                self._lib_src()
                + f"""
rc = ts_init()
str_put(ts_path, 0, "{gp}")
rc = ts_open_gguf({len(gp)})
print(rc)
print(ts_st[26])
print(ts_st[27])
tmp = ts_close()
"""
            )
            out = self._run_vm(src)
            self.assertEqual(int(out[0]), 0)
            amb = int(out[2])
            if amb >= 384:
                self.assertEqual(int(out[1]), 0)

    def test_p1_2_lm_head_skips_dead_exp(self):
        """ts_stream_lm_head skips LSE ts_exp() when target_id < 0, still computes exact NLL when >= 0."""
        d, vocab = 32, 12
        emb = [
            [math.sin(v * 0.37 + i * 0.13) * 0.4 for i in range(d)]
            for v in range(vocab)
        ]
        x = [math.cos(i * 0.21) * 0.7 for i in range(d)]
        logits = [sum(emb[v][i] * x[i] for i in range(d)) for v in range(vocab)]
        ref_arg = max(range(vocab), key=lambda v: logits[v])
        ref_mx = max(logits)
        ref_se = sum(math.exp(lv - ref_mx) for lv in logits)
        tgt = 5
        ref_nll = (ref_mx + math.log(ref_se)) - logits[tgt]

        with tempfile.TemporaryDirectory() as td:
            gp = os.path.join(td, "lm.gguf")
            make_tiny_gguf(
                gp, d=d, nh=2, nkv=2, nl=1, ctx=32,
                vocab_list=[f"t{i}" for i in range(vocab)], add_weights=True,
            )
            x_inits = "\n".join(f"ts_xb[{i}] = {x[i]:.10f}" for i in range(d))
            src = (
                self._lib_src()
                + f"""
rc = ts_init()
str_put(ts_path, 0, "{gp}")
rc = ts_open_gguf({len(gp)})
{x_inits}
a0 = ts_stream_lm_head({vocab}, {d}, 0 - 1)
print(a0)
print(ts_fcfg[3])
print(ts_fcfg[4])
print(ts_fcfg[2])
a1 = ts_stream_lm_head({vocab}, {d}, {tgt})
print(a1)
print(ts_fcfg[3])
print(ts_fcfg[4])
print(ts_fcfg[2])
tmp = ts_close()
"""
            )
            out = self._run_vm(src)
            self.assertEqual(int(out[0]), ref_arg)
            self.assertAlmostEqual(float(out[1]), ref_mx, delta=1e-5)
            self.assertEqual(float(out[2]), 0.0)  # LSE skipped!
            self.assertEqual(float(out[3]), 0.0)
            self.assertEqual(int(out[4]), ref_arg)
            self.assertAlmostEqual(float(out[5]), ref_mx, delta=1e-5)
            self.assertAlmostEqual(float(out[6]), ref_se, delta=1e-4)
            self.assertAlmostEqual(float(out[7]), ref_nll, delta=1e-4)

    def test_p1_3_grouped_kv_int4_int8_outlier_isolation_and_dyn_mmap(self):
        """G=32 grouped KV scales prevent Qwen2.5-style outlier collapse in static & SYS_mmap modes."""
        d, nh, nkv, nl = 512, 4, 4, 2
        with tempfile.TemporaryDirectory() as td:
            gp = os.path.join(td, "kvg.gguf")
            make_tiny_gguf(gp, d=d, nh=nh, nkv=nkv, nl=nl, ctx=4200)
            # Deterministic small values in [-0.5, 0.5], plus huge outlier in K group 0 and V group 1
            src = (
                self._lib_src()
                + f"""
rc = ts_init()
str_put(ts_path, 0, "{gp}")
rc = ts_open_gguf({len(gp)})
print(ts_st[53])
i = 0
while i < 512
  ts_k[i] = float((i * 37) % 101 - 50) * 0.01
  ts_v[i] = float((i * 53) % 101 - 50) * 0.01
  i = i + 1
end
ts_k[0] = 50.0
ts_v[33] = 0.0 - 42.0

# 1) INT4 static (nl=2, max_ctx=64 -> 2*64*16=2048 <= 131072 -> ts_st[45]=0)
ts_st[30] = 2
ts_st[48] = 64
tmp = ts_recompute_max_seq()
print(ts_st[45])
tmp = ts_kv_store_vec(3, 3 * 512, 512)
mk4 = 0.0
mv4 = 0.0
i = 0
while i < 512
  ek = ts_kv_get_ks(3, 3 * 512 + i) - ts_k[i]
  if ek < 0.0
    ek = 0.0 - ek
  end
  if i >= 32
    if ek > mk4
      mk4 = ek
    end
  end
  ev = ts_kv_get_vs(3, 3 * 512 + i) - ts_v[i]
  if ev < 0.0
    ev = 0.0 - ev
  end
  if i < 32
    if ev > mv4
      mv4 = ev
    end
  end
  if i >= 64
    if ev > mv4
      mv4 = ev
    end
  end
  i = i + 1
end
print(mk4)
print(mv4)
print(ts_kv_get_ks(3, 3 * 512 + 0))
print(ts_kv_get_vs(3, 3 * 512 + 33))

# 2) INT4 dynamic SYS_mmap (nl=2, max_ctx=4200, ngrp=16 -> 134400 > 131072 -> ts_st[45]=1)
ts_st[48] = 4200
tmp = ts_recompute_max_seq()
print(ts_st[45])
tmp = ts_kv_store_vec(4199, 4199 * 512, 512)
mk4d = 0.0
i = 32
while i < 512
  ek = ts_kv_get_ks(4199, 4199 * 512 + i) - ts_k[i]
  if ek < 0.0
    ek = 0.0 - ek
  end
  if ek > mk4d
    mk4d = ek
  end
  i = i + 1
end
print(mk4d)

# 3) INT8 dynamic SYS_mmap (G=32)
ts_st[30] = 1
ts_st[48] = 4200
tmp = ts_recompute_max_seq()
print(ts_st[45])
tmp = ts_kv_store_vec(4199, 4199 * 512, 512)
mk8d = 0.0
mv8d = 0.0
i = 0
while i < 512
  ek = ts_kv_get_ks(4199, 4199 * 512 + i) - ts_k[i]
  if ek < 0.0
    ek = 0.0 - ek
  end
  if i >= 32
    if ek > mk8d
      mk8d = ek
    end
  end
  ev = ts_kv_get_vs(4199, 4199 * 512 + i) - ts_v[i]
  if ev < 0.0
    ev = 0.0 - ev
  end
  if i < 32
    if ev > mv8d
      mv8d = ev
    end
  end
  if i >= 64
    if ev > mv8d
      mv8d = ev
    end
  end
  i = i + 1
end
print(mk8d)
print(mv8d)
tmp = ts_close()
"""
            )
            vm_out = self._run_vm(src, bin_exe=ASAN_BIN if os.path.exists(ASAN_BIN) else BIN)
            elf = os.path.join(td, "kvg.elf")
            aot_out = self._run_aot(src, elf)
            self.assertEqual(len(vm_out), len(aot_out))
            for a, b in zip(vm_out, aot_out):
                self.assertAlmostEqual(float(a), float(b), delta=1e-6)
            self.assertEqual(int(vm_out[0]), 16)       # ngrp = 512 / 32
            self.assertEqual(int(vm_out[1]), 0)        # static
            self.assertLess(float(vm_out[2]), 0.05)    # INT4 K groups 1..15 unaffected by 50.0 outlier!
            self.assertLess(float(vm_out[3]), 0.05)    # INT4 V groups 0,2..15 unaffected by -42.0 outlier!
            self.assertAlmostEqual(float(vm_out[4]), 50.0, delta=0.5)
            self.assertAlmostEqual(float(vm_out[5]), -42.0, delta=0.5)
            self.assertEqual(int(vm_out[6]), 1)        # dynamic SYS_mmap triggered by grouped scales!
            self.assertLess(float(vm_out[7]), 0.05)
            self.assertEqual(int(vm_out[8]), 1)        # INT8 dynamic SYS_mmap
            self.assertLess(float(vm_out[9]), 0.005)
            self.assertLess(float(vm_out[10]), 0.005)

    def test_p1_4_o1_vocab_gpt2_turkish_roundtrip_and_152k_speed(self):
        """Full GPT-2 bytes_to_unicode() round-trips Turkish UTF-8 losslessly & handles 152k vocab in O(1)."""
        b2u = gpt2_bytes_to_unicode()
        def enc_g(s: str) -> str:
            return "".join(b2u[b] for b in s.encode("utf-8"))

        base_vocab = [b2u[b] for b in range(256)]
        merges = [
            enc_g("Merhaba"),
            enc_g(" kısa"),
            enc_g(" ağaç"),
            enc_g("ı"),
            enc_g("ğ"),
            enc_g("ş"),
            enc_g("İ"),
            enc_g(" world"),
            "<|im_start|>",
            "<|im_end|>",
        ]
        # 1) Small GPT-2 vocab: verify VM == AOT exact Turkish UTF-8 round-trip
        small_vocab = base_vocab + merges
        im_s = small_vocab.index("<|im_start|>")
        im_e = small_vocab.index("<|im_end|>")
        sample = "Merhaba dünya! kısa ağaç, ğüşiöç İĞÜŞİÖÇ 2+2=4\n"
        sb = sample.encode("utf-8")
        with tempfile.TemporaryDirectory() as td:
            gp = os.path.join(td, "tr_small.gguf")
            make_tiny_gguf(gp, d=16, nh=2, nkv=2, nl=1, ctx=32, vocab_list=small_vocab)
            byte_writes = "\n".join(f"u8_write(ts_enc_in, {i}, {b})" for i, b in enumerate(sb))
            src = (
                self._lib_src()
                + f"""
rc = ts_init()
str_put(ts_path, 0, "{gp}")
rc = ts_open_gguf({len(gp)})
nv = ts_load_vocab()
print(ts_st[52])
print(ts_st[46])
str_put(ts_pat, 0, "<|im_start|>")
print(ts_find_pat_tok(12))
str_put(ts_pat, 0, "<|im_end|>")
print(ts_find_pat_tok(10))
{byte_writes}
nt = ts_encode_append(0, 0, {len(sb)})
print(nt)
ol = 0
t = 0
while t < nt
  dl = ts_decode_tok_bytes(ts_ptoks[t])
  j = 0
  while j < dl
    print(u8_read(ts_tok_tmp, j))
    ol = ol + 1
    j = j + 1
  end
  t = t + 1
end
tmp = ts_close()
"""
            )
            vm_out = self._run_vm(src, bin_exe=ASAN_BIN if os.path.exists(ASAN_BIN) else BIN)
            elf = os.path.join(td, "tr.elf")
            aot_out = self._run_aot(src, elf)
            self.assertEqual(vm_out, aot_out)
            self.assertEqual(int(vm_out[0]), 1)     # GPT-2 byte-level detected!
            self.assertEqual(int(vm_out[1]), 1)     # ChatML detected!
            self.assertEqual(int(vm_out[2]), im_s)
            self.assertEqual(int(vm_out[3]), im_e)
            nt = int(vm_out[4])
            self.assertLess(nt, len(sb))            # merged tokens used ("Merhaba", " kısa", ...)
            dec = bytes(int(x) for x in vm_out[5:])
            self.assertEqual(dec, sb)               # lossless UTF-8 Turkish round-trip!

            # 2) Full 152,064-token Qwen2.5-scale vocab O(1) speed test (VM)
            pad_n = 152064 - len(small_vocab)
            big_vocab = small_vocab + [f"w{k}" for k in range(pad_n)]
            gp_big = os.path.join(td, "qwen_scale.gguf")
            make_tiny_gguf(gp_big, d=16, nh=2, nkv=2, nl=1, ctx=32, vocab_list=big_vocab)
            src_big = (
                self._lib_src()
                + f"""
rc = ts_init()
str_put(ts_path, 0, "{gp_big}")
rc = ts_open_gguf({len(gp_big)})
nv = ts_load_vocab()
print(nv)
str_put(ts_pat, 0, "<|im_start|>")
print(ts_find_pat_tok(12))
{byte_writes}
nt = ts_encode_append(0, 0, {len(sb)})
print(nt)
tmp = ts_close()
"""
            )
            t0 = time.time()
            big_out = self._run_vm(src_big, timeout=15)
            dt = time.time() - t0
            self.assertEqual(int(big_out[0]), 152064)
            self.assertEqual(int(big_out[1]), im_s)
            self.assertEqual(int(big_out[2]), nt)
            self.assertLess(dt, 5.0, msg=f"152k vocab load+lookup+encode too slow: {dt:.2f}s")


if __name__ == "__main__":
    unittest.main()
