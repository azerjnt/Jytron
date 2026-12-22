#!/usr/bin/env python3
"""End-to-end GGUF v3 -> BPE -> Transformer (RMSNorm + RoPE + QKV bias + GQA + SwiGLU + untied lm_head) -> tokens parity test.

Compiles & runs pure Jytron (lib/sys_ram.jy + lib/gguf_bpe.jy + lib/transformer.jy) on:
  - C11 VM (native/jytron)
  - Stage 0 ARM64 ELF64 AOT (native/jytronc)
  - Optional self-hosted ARM64 ELF64 compiler (--selfhost-elf)
Verifies logits (< 1e-4) and exact generated token IDs against a pure-Python reference!
"""

import argparse
import math
import os
import struct
import subprocess
import sys
import tempfile

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "tests"))
import run_arm64_emu  # noqa: E402


def _gs(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _gkv(k: str, vt: int, payload: bytes) -> bytes:
    return _gs(k) + struct.pack("<I", vt) + payload


def _det_mat(seed: int, rows: int, cols: int, scale: float = 0.25):
    return [math.sin((seed * 97 + i * 31 + 3) * 0.17) * scale for i in range(rows * cols)]


def _py_rmsnorm(x, w, eps):
    ms = sum(v * v for v in x) / len(x)
    s = 1.0 / math.sqrt(ms + eps)
    return [x[i] * s * w[i] for i in range(len(x))]


def _py_mv(mat, cols, x, bias=None):
    rows = len(mat) // cols
    out = []
    for r in range(rows):
        v = sum(mat[r * cols + c] * x[c] for c in range(cols))
        if bias is not None:
            v += bias[r]
        out.append(v)
    return out


def _py_rope(vec, n_h, hd, pos, base=10000.0):
    out = list(vec)
    half = hd // 2
    for h in range(n_h):
        off = h * hd
        for i in range(half):
            ang = pos * (base ** (-2.0 * i / hd))
            c, s = math.cos(ang), math.sin(ang)
            x0, x1 = out[off + i], out[off + i + half]
            out[off + i] = x0 * c - x1 * s
            out[off + i + half] = x0 * s + x1 * c
    return out


def build_mini_gguf(untied: bool = True, qkv_bias: bool = True):
    tokens = ["<bos>", "<eos>", "h", "i", "!", " ", "hi"]
    merges = ["h i"]
    n_layers, d, d_ff, n_heads, n_kv = 2, 16, 32, 4, 2
    hd = d // n_heads
    kv_dim = n_kv * hd
    vocab = len(tokens)
    eps = 1e-5

    # Round weights to float32 so Python reference and GGUF buffer match identically.
    def f32(arr):
        return list(struct.unpack(f"<{len(arr)}f", struct.pack(f"<{len(arr)}f", *arr)))

    tensors = []
    def add_t(name, dims, vals):
        vals32 = f32(vals)
        raw = struct.pack(f"<{len(vals32)}f", *vals32)
        tensors.append((name, dims, 0, raw, vals32))

    emb = _det_mat(1, vocab, d, 0.35)
    add_t("token_embd.weight", [d, vocab], emb)
    emb32 = tensors[-1][4]
    out_norm = [1.0 + 0.05 * math.sin(i) for i in range(d)]
    add_t("output_norm.weight", [d], out_norm)
    on32 = tensors[-1][4]
    lm32 = emb32
    if untied:
        add_t("output.weight", [d, vocab], _det_mat(2, vocab, d, 0.4))
        lm32 = tensors[-1][4]

    lw = []
    for li in range(n_layers):
        s = (li + 1) * 10
        an = [1.0 + 0.03 * math.cos(i + li) for i in range(d)]
        wq = _det_mat(s + 1, d, d, 0.25)
        wk = _det_mat(s + 2, kv_dim, d, 0.25)
        wv = _det_mat(s + 3, kv_dim, d, 0.25)
        wo = _det_mat(s + 4, d, d, 0.25)
        fn = [1.0 + 0.02 * math.sin(i + li) for i in range(d)]
        wg = _det_mat(s + 5, d_ff, d, 0.22)
        wu = _det_mat(s + 6, d_ff, d, 0.22)
        wd = _det_mat(s + 7, d, d_ff, 0.22)
        add_t(f"blk.{li}.attn_norm.weight", [d], an); an32 = tensors[-1][4]
        add_t(f"blk.{li}.attn_q.weight", [d, d], wq); wq32 = tensors[-1][4]
        add_t(f"blk.{li}.attn_k.weight", [d, kv_dim], wk); wk32 = tensors[-1][4]
        add_t(f"blk.{li}.attn_v.weight", [d, kv_dim], wv); wv32 = tensors[-1][4]
        bq32 = bk32 = bv32 = None
        if qkv_bias:
            add_t(f"blk.{li}.attn_q.bias", [d], _det_mat(s + 8, 1, d, 0.1)); bq32 = tensors[-1][4]
            add_t(f"blk.{li}.attn_k.bias", [kv_dim], _det_mat(s + 9, 1, kv_dim, 0.1)); bk32 = tensors[-1][4]
            add_t(f"blk.{li}.attn_v.bias", [kv_dim], _det_mat(s + 10, 1, kv_dim, 0.1)); bv32 = tensors[-1][4]
        add_t(f"blk.{li}.attn_output.weight", [d, d], wo); wo32 = tensors[-1][4]
        add_t(f"blk.{li}.ffn_norm.weight", [d], fn); fn32 = tensors[-1][4]
        add_t(f"blk.{li}.ffn_gate.weight", [d, d_ff], wg); wg32 = tensors[-1][4]
        add_t(f"blk.{li}.ffn_up.weight", [d, d_ff], wu); wu32 = tensors[-1][4]
        add_t(f"blk.{li}.ffn_down.weight", [d_ff, d], wd); wd32 = tensors[-1][4]
        lw.append((an32, wq32, wk32, wv32, bq32, bk32, bv32, wo32, fn32, wg32, wu32, wd32))

    # Build GGUF v3 binary
    kv = b"".join([
        _gkv("general.architecture", 8, _gs("llama")),
        _gkv("general.alignment", 4, struct.pack("<I", 32)),
        _gkv("llama.block_count", 4, struct.pack("<I", n_layers)),
        _gkv("llama.embedding_length", 4, struct.pack("<I", d)),
        _gkv("llama.feed_forward_length", 4, struct.pack("<I", d_ff)),
        _gkv("llama.attention.head_count", 4, struct.pack("<I", n_heads)),
        _gkv("llama.attention.head_count_kv", 4, struct.pack("<I", n_kv)),
        _gkv("llama.attention.layer_norm_rms_epsilon", 6, struct.pack("<f", eps)),
        _gkv("tokenizer.ggml.bos_token_id", 4, struct.pack("<I", 0)),
        _gkv("tokenizer.ggml.eos_token_id", 4, struct.pack("<I", 1)),
        _gkv("tokenizer.ggml.tokens", 9, struct.pack("<IQ", 8, vocab) + b"".join(_gs(t) for t in tokens)),
        _gkv("tokenizer.ggml.merges", 9, struct.pack("<IQ", 8, len(merges)) + b"".join(_gs(m) for m in merges)),
    ])
    t_hdr = b""
    t_blob = bytearray()
    for name, dims, tt, raw, _ in tensors:
        off = len(t_blob)
        t_hdr += _gs(name) + struct.pack("<I", len(dims)) + b"".join(struct.pack("<Q", v) for v in dims) + struct.pack("<IQ", tt, off)
        t_blob.extend(raw)
        pad = (32 - (len(t_blob) % 32)) % 32
        t_blob.extend(b"\x00" * pad)
    hdr = struct.pack("<IIQQ", 0x46554747, 3, len(tensors), 12) + kv + t_hdr
    hdr_pad = (32 - (len(hdr) % 32)) % 32
    gguf_raw = hdr + (b"\x00" * hdr_pad) + bytes(t_blob)

    # Pure-Python reference forward pass for prompt "hi!" -> [0, 6, 4] + 2 generated tokens
    kcache = [[] for _ in range(n_layers)]
    vcache = [[] for _ in range(n_layers)]
    def fwd(tok, pos):
        x = emb32[tok * d:(tok + 1) * d]
        for li in range(n_layers):
            an, wq, wk, wv, bq, bk, bv, wo, fn, wg, wu, wd = lw[li]
            xb = _py_rmsnorm(x, an, eps)
            q = _py_rope(_py_mv(wq, d, xb, bq), n_heads, hd, pos)
            k = _py_rope(_py_mv(wk, d, xb, bk), n_kv, hd, pos)
            v = _py_mv(wv, d, xb, bv)
            kcache[li].append(k)
            vcache[li].append(v)
            att = [0.0] * d
            km = n_heads // n_kv
            for h in range(n_heads):
                kh = h // km
                qh = q[h * hd:(h + 1) * hd]
                scs = [sum(qh[j] * kcache[li][t][kh * hd + j] for j in range(hd)) / math.sqrt(hd) for t in range(pos + 1)]
                ms = max(scs)
                ex = [math.exp(s - ms) for s in scs]
                es = sum(ex)
                for j in range(hd):
                    att[h * hd + j] = sum((ex[t] / es) * vcache[li][t][kh * hd + j] for t in range(pos + 1))
            xo = _py_mv(wo, d, att)
            x = [x[i] + xo[i] for i in range(d)]
            xb = _py_rmsnorm(x, fn, eps)
            gate = _py_mv(wg, d, xb)
            up = _py_mv(wu, d, xb)
            ff = [(g / (1.0 + math.exp(-g))) * u for g, u in zip(gate, up)]
            xd = _py_mv(wd, d_ff, ff)
            x = [x[i] + xd[i] for i in range(d)]
        x = _py_rmsnorm(x, on32, eps)
        logits = _py_mv(lm32, d, x)
        best = max(range(vocab), key=lambda i: logits[i])
        return best, logits

    prompt_ids = [0, 6, 4]  # <bos>, "hi", "!"
    gen = []
    last_logits = None
    pos = 0
    for tid in prompt_ids:
        nxt, last_logits = fwd(tid, pos)
        pos += 1
    gen.append(nxt)
    nxt2, last_logits2 = fwd(nxt, pos)
    gen.append(nxt2)
    return gguf_raw, prompt_ids, gen, last_logits, last_logits2


def verify(label, out, exp_prompt, exp_gen, exp_l1, exp_l2):
    L = out.strip().splitlines()
    idx = 0
    def ni():
        nonlocal idx; v = int(L[idx]); idx += 1; return v
    def nf():
        nonlocal idx; v = float(L[idx]); idx += 1; return v
    assert ni() == 1 and ni() == 1 and ni() == 1  # gguf_parse, bind_tensors, prompt_ok
    assert ni() == 1 and ni() == 1  # has_qkv_bias, has_untied_lm_head
    nid = ni()
    pids = [ni() for _ in range(nid)]
    assert pids == exp_prompt, f"{label}: prompt {pids} != {exp_prompt}"
    g0 = ni()
    l1 = [nf() for _ in range(len(exp_l1))]
    g1 = ni()
    l2 = [nf() for _ in range(len(exp_l2))]
    err = max(max(abs(a - b) for a, b in zip(l1, exp_l1)), max(abs(a - b) for a, b in zip(l2, exp_l2)))
    assert [g0, g1] == exp_gen, f"{label}: gen {[g0, g1]} != {exp_gen}"
    assert err < 1e-4, f"{label}: logit err {err}"
    assert idx == len(L)
    print(f"  [PASS] {label}: prompt={pids} gen={[g0, g1]} max_logit_err={err:.2e}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selfhost-elf")
    args = ap.parse_args()
    gg_raw, exp_prompt, exp_gen, exp_l1, exp_l2 = build_mini_gguf(untied=True, qkv_bias=True)
    assert len(gg_raw) <= 65536, f"mini gguf {len(gg_raw)} > 65536"
    with tempfile.TemporaryDirectory() as d:
        gp = os.path.join(d, "mini.gguf")
        open(gp, "wb").write(gg_raw)
        libs = "\n".join(open(os.path.join(REPO, "lib", n)).read() for n in ("sys_ram.jy", "gguf_bpe.jy", "transformer.jy"))
        drv = f'''
pack8 gp[256]
pl = str_put(gp, 0, "{gp}")
fd = file_open(gp, pl)
gn = file_read_at(gg_buf, fd, 0, {len(gg_raw)})
fc = file_close(fd)
tr_cfg[0] = 16
tr_cfg[1] = 10000
print(gguf_parse(gn) == 1)
print(tr_bind_tensors() == 1)
print(fc == 0)
print(gg_meta[10])
print(gg_meta[11])
tl = str_put(bpe_text, 0, "hi!")
nid = bpe_encode(tl, 16, 1)
print(nid)
i = 0
while i < nid
  print(bpe_ids[i])
  i = i + 1
end
pos = 0
nxt = 0
i = 0
while i < nid
  nxt = tr_forward_token(bpe_ids[i], pos)
  pos = pos + 1
  i = i + 1
end
print(nxt)
v = 0
while v < gg_meta[14]
  print(tr_logits[v])
  v = v + 1
end
nxt2 = tr_forward_token(nxt, pos)
print(nxt2)
v = 0
while v < gg_meta[14]
  print(tr_logits[v])
  v = v + 1
end
'''
        jy = os.path.join(d, "mini_llm.jy")
        open(jy, "w").write(libs + "\n" + drv)
        print(f"mini.gguf size: {len(gg_raw):,} B (2L, d=16, d_ff=32, H=4, KV=2, QKV bias, untied lm_head)")

        vm_out = subprocess.check_output([os.path.join(REPO, "native", "jytron"), jy], text=True)
        verify("C11 VM", vm_out, exp_prompt, exp_gen, exp_l1, exp_l2)

        e0 = os.path.join(d, "mini0.elf")
        subprocess.run([os.path.join(REPO, "native", "jytronc"), jy, "-o", e0], check=True, capture_output=True)
        em0 = run_arm64_emu.LinuxAArch64Emu(e0, argv=[e0], cwd=d, max_steps=100_000_000)
        assert em0.run() == 0
        verify(f"Stage 0 AOT ({os.path.getsize(e0):,} B)", bytes(em0.stdout).decode(), exp_prompt, exp_gen, exp_l1, exp_l2)

        if args.selfhost_elf:
            esh = os.path.join(d, "mini_sh.elf")
            ec = run_arm64_emu.LinuxAArch64Emu(args.selfhost_elf, argv=[args.selfhost_elf, jy, "-o", esh], cwd=d, max_steps=200_000_000)
            assert ec.run() == 0 and os.path.exists(esh), bytes(ec.stdout).decode()
            em1 = run_arm64_emu.LinuxAArch64Emu(esh, argv=[esh], cwd=d, max_steps=100_000_000)
            assert em1.run() == 0
            verify(f"Selfhost AOT ({os.path.getsize(esh):,} B)", bytes(em1.stdout).decode(), exp_prompt, exp_gen, exp_l1, exp_l2)


if __name__ == "__main__":
    main()
