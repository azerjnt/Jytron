import os
import struct
import subprocess
import tempfile
import unittest

from tests.run_arm64_emu import LinuxAArch64Emu
from tests.test_phase2 import (
    _build_minimal_gguf,
    _pack_f16_matrix,
    _pack_q4_0_matrix,
    _pack_q8_0_matrix,
)

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
JYTRON_BIN = os.path.join(REPO_ROOT, "native", "jytron")
JYTRON_ASAN = "/tmp/jytron_asan"
LLM_JY = os.path.join(REPO_ROOT, "examples", "jytron_llm.jy")


def _make_llm_gguf(path: str, d=64, ffn=128, nh=4, nkv=2, nl=2, vocab=32, ctx=64, vocab_tokens=None):
    kv_dim = (d * nkv) // nh
    norm_b = struct.pack("<" + "f" * d, *([1.0] * d))
    tensors = [
        ("token_embd.weight", [d, vocab], 1, _pack_f16_matrix(vocab, d, seed=10)[0]),
        ("output_norm.weight", [d], 0, norm_b),
        ("output.weight", [d, vocab], 8, _pack_q8_0_matrix(vocab, d, seed=11)[0]),
    ]
    for l in range(nl):
        tensors += [
            (f"blk.{l}.attn_norm.weight", [d], 0, norm_b),
            (f"blk.{l}.ffn_norm.weight", [d], 0, norm_b),
            (f"blk.{l}.attn_q.weight", [d, d], 8, _pack_q8_0_matrix(d, d, seed=20 + l)[0]),
            (f"blk.{l}.attn_k.weight", [d, kv_dim], 8, _pack_q8_0_matrix(kv_dim, d, seed=30 + l)[0]),
            (f"blk.{l}.attn_v.weight", [d, kv_dim], 2, _pack_q4_0_matrix(kv_dim, d, seed=40 + l)[0]),
            (f"blk.{l}.attn_output.weight", [d, d], 1, _pack_f16_matrix(d, d, seed=50 + l)[0]),
            (f"blk.{l}.ffn_gate.weight", [d, ffn], 8, _pack_q8_0_matrix(ffn, d, seed=60 + l)[0]),
            (f"blk.{l}.ffn_up.weight", [d, ffn], 8, _pack_q8_0_matrix(ffn, d, seed=70 + l)[0]),
            (f"blk.{l}.ffn_down.weight", [ffn, d], 2, _pack_q4_0_matrix(d, ffn, seed=80 + l)[0]),
        ]

    kvs = [
        ("general.architecture", 8, "llama"),
        ("llama.embedding_length", 4, d),
        ("llama.feed_forward_length", 4, ffn),
        ("llama.attention.head_count", 4, nh),
        ("llama.attention.head_count_kv", 4, nkv),
        ("llama.block_count", 4, nl),
        ("llama.context_length", 4, ctx),
        ("llama.vocab_size", 4, vocab),
        ("llama.attention.layer_norm_rms_epsilon", 6, 1e-5),
        ("llama.rope.freq_base", 6, 10000.0),
    ]
    raw = bytearray(_build_minimal_gguf(tensors, kvs))
    if vocab_tokens is not None:
        # Build GGUF with tokenizer.ggml.tokens array (type 9, elem type 8 = STRING)
        tok_kv = bytearray()
        k_name = b"tokenizer.ggml.tokens"
        tok_kv += struct.pack("<Q", len(k_name)) + k_name
        tok_kv += struct.pack("<IIQ", 9, 8, len(vocab_tokens))
        for tok in vocab_tokens:
            tb = tok.encode("utf-8")
            tok_kv += struct.pack("<Q", len(tb)) + tb
        # Re-serialize cleanly with the extra KV entry
        out = bytearray()
        out += b"GGUF"
        out += struct.pack("<IQQ", 3, len(tensors), len(kvs) + 1)

        def put_str(s: str):
            b = s.encode("utf-8")
            out.extend(struct.pack("<Q", len(b)) + b)

        for k, vtype, val in kvs:
            put_str(k)
            out += struct.pack("<I", vtype)
            if vtype == 4:
                out += struct.pack("<I", val)
            elif vtype == 6:
                out += struct.pack("<f", val)
            elif vtype == 8:
                put_str(val)
        out += tok_kv
        data = bytearray()
        for name, dims, ttype, raw_bytes in tensors:
            while len(data) % 32 != 0:
                data += b"\x00"
            off = len(data)
            data += raw_bytes
            put_str(name)
            out += struct.pack("<I", len(dims))
            for dm in dims:
                out += struct.pack("<Q", dm)
            out += struct.pack("<IQ", ttype, off)
        while len(out) % 32 != 0:
            out += b"\x00"
        out += data
        raw = out

    with open(path, "wb") as f:
        f.write(raw)


def _run_vm_asan_aot(src: str, args=(), max_steps=120_000_000):
    with tempfile.TemporaryDirectory() as td:
        sp = os.path.join(td, "p.jy")
        ep = os.path.join(td, "p.elf")
        with open(sp, "w", encoding="utf-8") as f:
            f.write(src)
        vm = subprocess.run([JYTRON_BIN, sp, *args], capture_output=True, text=True, timeout=60, cwd=REPO_ROOT)
        if vm.returncode != 0:
            raise AssertionError(f"VM rc={vm.returncode}\nSTDERR:\n{vm.stderr}\nSTDOUT:\n{vm.stdout}")
        if os.path.exists(JYTRON_ASAN):
            asn = subprocess.run([JYTRON_ASAN, sp, *args], capture_output=True, text=True, timeout=90, cwd=REPO_ROOT)
            if asn.returncode != 0:
                raise AssertionError(f"ASan rc={asn.returncode}\nSTDERR:\n{asn.stderr}\nSTDOUT:\n{asn.stdout}")
        bld = subprocess.run([JYTRON_BIN, "build", sp, "-o", ep], capture_output=True, text=True, timeout=60, cwd=REPO_ROOT)
        if bld.returncode != 0:
            raise AssertionError(f"build rc={bld.returncode}\nSTDERR:\n{bld.stderr}")
        emu = LinuxAArch64Emu(ep, argv=["p.elf", *args], max_steps=max_steps)
        rc = emu.run()
        if rc != 0:
            raise AssertionError(f"AOT rc={rc}\nSTDOUT:\n{emu.stdout.decode('utf-8', 'replace')}")
        return vm.stdout.strip().splitlines(), emu.stdout.decode("utf-8", "replace").strip().splitlines()


class Phase3Tests(unittest.TestCase):
    def test_p3_1_speculative_verify_exact_lossless_parity(self):
        with tempfile.TemporaryDirectory() as td:
            gp = os.path.join(td, "m.gguf")
            _make_llm_gguf(gp, d=64, ffn=128, nh=4, nkv=2, nl=2, vocab=32, ctx=64)
            src = f"""
include "{REPO_ROOT}/lib/transformer_stream.jy"

fn run_t()
  rc = ts_init()
  n = argv(ts_path, 1)
  rc = ts_open_gguf(n)
  if rc != 0
    return 1
  end
  ts_st[24] = 1
  ts_st[30] = 0
  ts_st[38] = 8
  # Build repeating history [1, 2, 3, 4, 5, 1, 2] -> cur=3 gives 3-gram match -> draft [4, 5, 1, 2]
  ts_ptoks[0] = 1
  ts_ptoks[1] = 2
  ts_ptoks[2] = 3
  ts_ptoks[3] = 4
  ts_ptoks[4] = 5
  ts_ptoks[5] = 1
  ts_ptoks[6] = 2
  rc_p = ts_prefill_batch(7, 0)
  nd = ts_spec_propose(7, 3, 4)
  print(nd)
  print(ts_spec_draft[0])
  print(ts_spec_draft[1])
  # Speculative verify pass (1 batched weight stream for M = 1 + nd!)
  n_em = ts_spec_verify(3, 7, nd)
  print(n_em)
  print(ts_st[55])
  print(ts_st[57])
  i = 0
  while i < n_em
    print(ts_spec_out[i])
    i = i + 1
  end
  # Follow-up forward token after verify proves KV rewind has zero stale corruption
  after_spec = ts_forward_token(ts_spec_out[n_em - 1], 7 + n_em, 0 - 1)
  print(after_spec)
  # Save prefix in ts_ptoks? ts_spec_verify overwrites ts_ptoks[0..nd], so run ref on explicit literals!
  ts_st[58] = 0
  r = ts_forward_token(1, 0, 0 - 1)
  r = ts_forward_token(2, 1, 0 - 1)
  r = ts_forward_token(3, 2, 0 - 1)
  r = ts_forward_token(4, 3, 0 - 1)
  r = ts_forward_token(5, 4, 0 - 1)
  r = ts_forward_token(1, 5, 0 - 1)
  r = ts_forward_token(2, 6, 0 - 1)
  cur = 3
  p = 7
  i = 0
  while i < n_em
    cur = ts_forward_token(cur, p, 0 - 1)
    print(cur)
    p = p + 1
    i = i + 1
  end
  after_ref = ts_forward_token(cur, p, 0 - 1)
  print(after_ref)
  tmp = ts_close()
  return 0
end
_r = run_t()
"""
            # Verify VM + ASan+UBSan on full double-run + AOT on single speculative verify run (fast in emu)
            with tempfile.TemporaryDirectory() as t2:
                sp = os.path.join(t2, "vm.jy")
                ep = os.path.join(t2, "aot.elf")
                with open(sp, "w", encoding="utf-8") as f:
                    f.write(src)
                vm = subprocess.run([JYTRON_BIN, sp, gp], capture_output=True, text=True, timeout=60, cwd=REPO_ROOT)
                self.assertEqual(vm.returncode, 0, vm.stderr)
                if os.path.exists(JYTRON_ASAN):
                    asn = subprocess.run([JYTRON_ASAN, sp, gp], capture_output=True, text=True, timeout=90, cwd=REPO_ROOT)
                    self.assertEqual(asn.returncode, 0, asn.stderr)
                src_aot = src.split("# Save prefix")[0] + "  tmp = ts_close()\n  return 0\nend\n_r = run_t()\n"
                sap = os.path.join(t2, "aot.jy")
                with open(sap, "w", encoding="utf-8") as f:
                    f.write(src_aot)
                subprocess.run([JYTRON_BIN, "build", sap, "-o", ep], check=True, capture_output=True, text=True, cwd=REPO_ROOT)
                emu = LinuxAArch64Emu(ep, argv=["aot.elf", gp], max_steps=120_000_000)
                self.assertEqual(emu.run(), 0)
                vm_l = vm.stdout.strip().splitlines()
                aot_l = emu.stdout.decode("utf-8", "replace").strip().splitlines()
            nd = int(vm_l[0])
            self.assertEqual(nd, 4)
            self.assertEqual([int(vm_l[1]), int(vm_l[2])], [4, 5])
            n_em = int(vm_l[3])
            self.assertGreaterEqual(n_em, 1)
            self.assertEqual(int(vm_l[4]), 4)
            self.assertEqual(int(vm_l[5]), 1)
            spec_toks = [int(vm_l[6 + i]) for i in range(n_em)]
            after_spec = int(vm_l[6 + n_em])
            ref_toks = [int(vm_l[7 + n_em + i]) for i in range(n_em)]
            after_ref = int(vm_l[7 + 2 * n_em])
            self.assertEqual(spec_toks, ref_toks, "VM lossless parity mismatch")
            self.assertEqual(after_spec, after_ref, "VM post-verify KV corruption")
            self.assertEqual(vm_l[:7 + n_em], aot_l, "VM vs AOT speculative verify mismatch")

    def test_p3_1b_speculative_verify_multi_accept_path(self):
        with tempfile.TemporaryDirectory() as td:
            gp = os.path.join(td, "m.gguf")
            _make_llm_gguf(gp, d=64, ffn=128, nh=4, nkv=2, nl=1, vocab=16, ctx=64)
            src = f"""
include "{REPO_ROOT}/lib/transformer_stream.jy"

fn run_t()
  rc = ts_init()
  n = argv(ts_path, 1)
  rc = ts_open_gguf(n)
  ts_st[24] = 1
  ts_st[30] = 0
  ts_st[38] = 8
  # Oracle greedy sequence from pos 0..3 for [1, 2, ...]
  g0 = ts_forward_token(1, 0, 0 - 1)
  g1 = ts_forward_token(g0, 1, 0 - 1)
  g2 = ts_forward_token(g1, 2, 0 - 1)
  # Now feed cur=1 at pos 0 with exact draft [g0, g1, 0] -> expects accept g0 & g1, emit g2 (3 tokens in 1 pass!)
  ts_spec_draft[0] = g0
  ts_spec_draft[1] = g1
  ts_spec_draft[2] = 0
  ts_st[56] = 0
  n_em = ts_spec_verify(1, 0, 3)
  print(n_em)
  print(ts_st[56])
  print(g0)
  print(g1)
  print(g2)
  print(ts_spec_out[0])
  print(ts_spec_out[1])
  print(ts_spec_out[2])
  tmp = ts_close()
  return 0
end
_r = run_t()
"""
            vm_l, aot_l = _run_vm_asan_aot(src, [gp], max_steps=80_000_000)
            for tag, lines in (("VM", vm_l), ("AOT", aot_l)):
                # At least g0 and g1 must be accepted (possibly g2==0 too -> n_em==4!)
                self.assertGreaterEqual(int(lines[0]), 3, tag)
                self.assertGreaterEqual(int(lines[1]), 2, tag)
                self.assertEqual(lines[2:5], lines[5:8], f"{tag} multi-accept mismatch: {lines}")

    def test_p3_2_kv_save_load_prefix_reuse_and_mismatch_reject(self):
        with tempfile.TemporaryDirectory() as td:
            gp = os.path.join(td, "m.gguf")
            _make_llm_gguf(gp, d=64, ffn=128, nh=4, nkv=2, nl=2, vocab=32, ctx=64)
            for mode in (0, 1, 2):
                kp = os.path.join(td, f"pref_m{mode}.jykv")
                src = f"""
include "{REPO_ROOT}/lib/transformer_stream.jy"

fn run_t()
  rc = ts_init()
  n = argv(ts_path, 1)
  rc = ts_open_gguf(n)
  kl = argv(ts_pat, 2)
  ts_st[24] = 1
  ts_st[30] = {mode}
  ts_st[31] = 0
  ts_st[38] = 8
  tmp = ts_recompute_max_seq()
  # Full uncached prefill reference for [1, 2, 3, 4, 5, 6]
  ts_ptoks[0] = 1
  ts_ptoks[1] = 2
  ts_ptoks[2] = 3
  ts_ptoks[3] = 4
  ts_ptoks[4] = 5
  ts_ptoks[5] = 6
  r_ref = ts_prefill_batch(6, 0)
  print(r_ref)
  print(ts_top_val[0])
  # Save only first 4 tokens prefix [1, 2, 3, 4]
  nb = ts_kv_save(kl, 4)
  print(nb)
  # Wipe KV state and reload from disk
  ts_st[58] = 0
  kl_rc = ts_kv_load(kl)
  print(kl_rc)
  # Verify prefix match skips 4 tokens and only runs suffix [5, 6]!
  pfx = ts_kv_prefix_match(6)
  print(pfx)
  ts_ptoks[0] = 5
  ts_ptoks[1] = 6
  r_re = ts_prefill_batch(2, pfx)
  print(r_re)
  print(ts_top_val[0])
  # Mismatching kv_mode must be rejected cleanly with -9
  ts_st[30] = {(mode + 1) % 3}
  bad = ts_kv_load(kl)
  print(bad)
  tmp = ts_close()
  return 0
end
_r = run_t()
"""
                vm_l, aot_l = _run_vm_asan_aot(src, [gp, kp], max_steps=160_000_000)
                for tag, lines in (("VM", vm_l), ("AOT", aot_l)):
                    self.assertGreater(int(lines[2]), 96, tag)
                    self.assertEqual(int(lines[3]), 4, tag)
                    self.assertEqual(int(lines[4]), 4, tag)
                    self.assertEqual(lines[0], lines[5], f"{tag} mode={mode} argmax mismatch")
                    self.assertAlmostEqual(float(lines[1]), float(lines[6]), places=3, msg=f"{tag} mode={mode}")
                    self.assertEqual(int(lines[7]), -9, f"{tag} mode={mode} mismatch not rejected")

    def test_p3_3_deepseek_mistral_templates_and_rep_pen(self):
        with tempfile.TemporaryDirectory() as td:
            # DeepSeek-R1 vocab (<｜User｜> / <｜Assistant｜>)
            ds_toks = ["<unk>", "<s>", "</s>", "<｜User｜>", "<｜Assistant｜>", "H", "i", " ", "!", "a", "b", "c",
                       "d", "e", "f", "g"]
            ds_p = os.path.join(td, "ds.gguf")
            _make_llm_gguf(ds_p, d=64, ffn=128, nh=4, nkv=2, nl=1, vocab=16, ctx=64, vocab_tokens=ds_toks)
            # Mistral vocab ([INST] / [/INST])
            mi_toks = ["<unk>", "<s>", "</s>", "[INST]", "[/INST]", "H", "i", " ", "!", "a", "b", "c",
                       "d", "e", "f", "g"]
            mi_p = os.path.join(td, "mi.gguf")
            _make_llm_gguf(mi_p, d=64, ffn=128, nh=4, nkv=2, nl=1, vocab=16, ctx=64, vocab_tokens=mi_toks)

            # Check auto-detect + repetition penalty VM == AOT
            src = f"""
include "{REPO_ROOT}/lib/transformer_stream.jy"

fn run_t()
  rc = ts_init()
  n = argv(ts_path, 1)
  rc = ts_open_gguf(n)
  tmp = ts_load_vocab()
  print(ts_st[46])
  ts_st[24] = 1
  ts_ptoks[0] = 1
  r0 = ts_prefill_batch(1, 0)
  v_raw = ts_top_val[0]
  print(r0)
  print(v_raw)
  # Penalize top token strongly (rep_penalty=2.0) when target_id < 0
  tmp = ts_rep_push(r0)
  ts_fcfg[6] = 2.0
  r1 = ts_stream_lm_head(16, 64, 0 - 1)
  print(r1)
  print(ts_top_val[0])
  # NLL scoring (target_id >= 0) must stay unpenalized!
  r_nll = ts_stream_lm_head(16, 64, r0)
  print(r_nll)
  print(ts_top_val[0])
  tmp = ts_close()
  return 0
end
_r = run_t()
"""
            for expected_cf, gp in ((4, ds_p), (5, mi_p)):
                vm_l, aot_l = _run_vm_asan_aot(src, [gp], max_steps=80_000_000)
                for tag, lines in (("VM", vm_l), ("AOT", aot_l)):
                    self.assertEqual(int(lines[0]), expected_cf, f"{tag} expected cf={expected_cf}")
                    v_raw = float(lines[2])
                    v_pen = float(lines[4])
                    v_nll = float(lines[6])
                    # With rep_pen=2.0 on top-1 token, either another token wins or top logit drops
                    self.assertTrue(v_pen < v_raw - 1e-4 or int(lines[3]) != int(lines[1]),
                                    f"{tag} rep_pen had no effect: raw=({lines[1]},{v_raw}) pen=({lines[3]},{v_pen})")
                    self.assertEqual(lines[1], lines[5], f"{tag} NLL target argmax altered by rep_pen")
                    self.assertAlmostEqual(v_raw, v_nll, places=4, msg=f"{tag} NLL logit altered by rep_pen")

            # Verify jytron_llm.jy --chat --tokens encodes DeepSeek-R1 & Mistral exact special IDs
            ds_cli = subprocess.run(
                [JYTRON_BIN, LLM_JY, ds_p, "--chat", "--prompt", "Hi", "--tokens", "--max-tokens", "0", "--threads", "1"],
                capture_output=True, text=True, timeout=60, cwd=REPO_ROOT,
            )
            self.assertEqual(ds_cli.returncode, 0, ds_cli.stderr)
            ds_out = [int(x) for x in ds_cli.stdout.strip().splitlines()[:5]]
            self.assertEqual(ds_out[0], 4)   # <｜User｜> H i <｜Assistant｜>
            self.assertEqual(ds_out[1:5], [3, 5, 6, 4])

            mi_cli = subprocess.run(
                [JYTRON_BIN, LLM_JY, mi_p, "--chat", "--prompt", "Hi", "--tokens", "--max-tokens", "0", "--threads", "1"],
                capture_output=True, text=True, timeout=60, cwd=REPO_ROOT,
            )
            self.assertEqual(mi_cli.returncode, 0, mi_cli.stderr)
            mi_lines = mi_cli.stdout.strip().splitlines()
            mi_n = int(mi_lines[0])
            mi_out = [int(x) for x in mi_lines[1:1 + mi_n]]
            self.assertIn(3, mi_out)
            self.assertIn(4, mi_out)

    def test_p3_cli_flags_kv_save_load_and_spec_k_end_to_end(self):
        with tempfile.TemporaryDirectory() as td:
            gp = os.path.join(td, "m.gguf")
            kp = os.path.join(td, "s.jykv")
            toks = ["<unk>", "<s>", "</s>", "a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k", "l", "m"]
            _make_llm_gguf(gp, d=64, ffn=128, nh=4, nkv=2, nl=1, vocab=16, ctx=64, vocab_tokens=toks)
            base = subprocess.run(
                [JYTRON_BIN, LLM_JY, gp, "--prompt", "abcabcab", "--max-tokens", "5", "--threads", "1", "--kv-save", kp],
                capture_output=True, text=True, timeout=60, cwd=REPO_ROOT,
            )
            self.assertEqual(base.returncode, 0, base.stderr)
            self.assertTrue(os.path.exists(kp) and os.path.getsize(kp) > 96)
            base_toks = [int(x) for x in base.stdout.strip().splitlines()[:5]]

            spec = subprocess.run(
                [JYTRON_BIN, LLM_JY, gp, "--prompt", "abcabcab", "--max-tokens", "5", "--threads", "1", "--spec-k", "3"],
                capture_output=True, text=True, timeout=60, cwd=REPO_ROOT,
            )
            self.assertEqual(spec.returncode, 0, spec.stderr)
            spec_toks = [int(x) for x in spec.stdout.strip().splitlines()[:5]]
            self.assertEqual(spec_toks, base_toks)

            reused = subprocess.run(
                [JYTRON_BIN, LLM_JY, gp, "--prompt", "abcabcab", "--max-tokens", "5", "--threads", "1", "--kv-load", kp],
                capture_output=True, text=True, timeout=60, cwd=REPO_ROOT,
            )
            self.assertEqual(reused.returncode, 0, reused.stderr)
            reused_toks = [int(x) for x in reused.stdout.strip().splitlines()[:5]]
            self.assertEqual(reused_toks, base_toks)


if __name__ == "__main__":
    unittest.main()
