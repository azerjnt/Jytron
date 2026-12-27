#!/usr/bin/env python3
"""End-to-end verification of pure-Jytron Phases 1-3 libraries (lib/*.jy).

Tests:
  - Phase 1: IEEE-754 f16/f32 decoders, /proc/meminfo RAM detection, CPU online parser,
             RAM mode selector, JQ4K asym64 & sym32 dequant + NEON SDOT dot/matvec
             verified against jytron-pack-b/arac/export_jq4k.py reference codec.
  - Phase 2: SYS_pread64 row-by-row streaming JQ4K matvec + MoE LRU expert cache
             (hits, misses, LRU eviction order, bytes read).
  - Phase 3: GGUF v3 parser (arch dims, RMSNorm eps, BOS/EOS, QKV bias detection,
             untied lm_head detection, truncated-file rejection) + BPE encode/decode round-trip.

Runs the exact same pure-Jytron program on:
  1. C11 VM (native/jytron)
  2. Stage 0 ARM64 ELF64 AOT (native/jytronc)
  3. Self-hosted ARM64 ELF64 compiler (passed via --selfhost-elf)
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
sys.path.insert(0, os.path.join(REPO, "jytron-pack-b", "arac"))
import export_jq4k  # noqa: E402
import run_arm64_emu  # noqa: E402


def _gguf_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _gguf_kv(key: str, vtype: int, payload: bytes) -> bytes:
    return _gguf_str(key) + struct.pack("<I", vtype) + payload


def build_synthetic_gguf() -> tuple[bytes, list[int], str]:
    tokens = ["<bos>", "<eos>", "h", "e", "l", "o", " ", "w", "r", "d", "he", "ll", "lo", "hel", "hello"]
    merges = ["h e", "l l", "he l", "l o", "hel lo"]
    kv = b"".join([
        _gguf_kv("general.architecture", 8, _gguf_str("llama")),
        _gguf_kv("general.alignment", 4, struct.pack("<I", 32)),
        _gguf_kv("llama.block_count", 4, struct.pack("<I", 12)),
        _gguf_kv("llama.embedding_length", 4, struct.pack("<I", 576)),
        _gguf_kv("llama.feed_forward_length", 4, struct.pack("<I", 1536)),
        _gguf_kv("llama.attention.head_count", 4, struct.pack("<I", 9)),
        _gguf_kv("llama.attention.head_count_kv", 4, struct.pack("<I", 3)),
        _gguf_kv("llama.attention.layer_norm_rms_epsilon", 6, struct.pack("<f", 1e-5)),
        _gguf_kv("tokenizer.ggml.bos_token_id", 4, struct.pack("<I", 0)),
        _gguf_kv("tokenizer.ggml.eos_token_id", 4, struct.pack("<I", 1)),
        _gguf_kv("tokenizer.ggml.tokens", 9, struct.pack("<IQ", 8, len(tokens)) + b"".join(_gguf_str(t) for t in tokens)),
        _gguf_kv("tokenizer.ggml.merges", 9, struct.pack("<IQ", 8, len(merges)) + b"".join(_gguf_str(m) for m in merges)),
        # Extra nested int32 array KV to exercise gg_skip_val recursion
        _gguf_kv("custom.skip_arr", 9, struct.pack("<IQ", 5, 3) + struct.pack("<iii", -1, 0, 42)),
    ])
    tensors = [
        ("token_embd.weight", [576, 15], 8, 0),
        ("blk.0.attn_q.bias", [576], 0, 1024),
        ("output.weight", [576, 15], 12, 4096),
    ]
    t_bytes = b""
    for name, dims, ttype, toff in tensors:
        t_bytes += _gguf_str(name) + struct.pack("<I", len(dims))
        t_bytes += b"".join(struct.pack("<Q", d) for d in dims)
        t_bytes += struct.pack("<IQ", ttype, toff)
    hdr = struct.pack("<IIQQ", 0x46554747, 3, len(tensors), 13)
    raw = hdr + kv + t_bytes
    pad = (32 - (len(raw) % 32)) % 32
    return raw + (b"\x00" * pad), [0, 10, 11, 5, 6, 7, 8, 4, 9], "hello wrld"


def build_program(d: str):
    # Phase 1: JQ4K asym64 (4 rows x 128 cols) + sym32 (1 row x 64 cols)
    rows, cols = 4, 128
    w_rows = [[math.sin((r * 131 + c * 17 + 1) * 0.13) * 0.7 for c in range(cols)] for r in range(rows)]
    w_asym = b"".join(export_jq4k.pack_asym64_row_py(row) for row in w_rows)
    w_sym_src = [math.cos((c * 23 + 3) * 0.19) * 0.5 for c in range(64)]
    w_sym = export_jq4k.pack_sym32_row_py(w_sym_src)
    x_f32 = [math.sin((c * 7 + 2) * 0.21) * 1.1 for c in range(cols)]

    # Reference symmetric Q8 quantization (matches jq4k_quant_x_f32_to_q8)
    ref_out_asym = []
    ref_xq = []
    ref_xsum = []
    ref_xsc = []
    for g in range(cols // 64):
        blk = x_f32[g * 64:(g + 1) * 64]
        amax = max(abs(v) for v in blk)
        sc = struct.unpack("<f", struct.pack("<f", amax / 127.0))[0] if amax > 0 else 0.0
        inv = (1.0 / sc) if sc > 0 else 0.0
        qs = [max(-127, min(127, int(v * inv + 0.5) if v >= 0 else -int(-v * inv + 0.5))) for v in blk]
        ref_xq.extend(qs)
        ref_xsum.append(sum(qs))
        ref_xsc.append(sc)
    for r in range(rows):
        rb = w_asym[r * 72:(r + 1) * 72]
        acc = 0.0
        for g in range(cols // 64):
            d_b, m_eff = struct.unpack_from("<ee", rb, g * 36)
            qs = []
            for j in range(32):
                bv = rb[g * 36 + 4 + j]
                qs.append((bv & 15) - 8)
            for j in range(32):
                bv = rb[g * 36 + 4 + j]
                qs.append(((bv >> 4) & 15) - 8)
            xq = ref_xq[g * 64:(g + 1) * 64]
            sdot = sum(qs[i] * xq[i] for i in range(64))
            acc += ref_xsc[g] * (float(d_b) * sdot + float(m_eff) * ref_xsum[g])
        ref_out_asym.append(acc)

    # Reference dequant of row 0 col 0 & sym32 col 0
    d0, m0 = struct.unpack_from("<ee", w_asym, 0)
    deq_asym0 = float(d0) * ((w_asym[4] & 15) - 8) + float(m0)
    ds0 = struct.unpack_from("<e", w_sym, 0)[0]
    deq_sym0 = float(ds0) * ((w_sym[2] & 15) - 8)

    w_asym_path = os.path.join(d, "w_asym.jq4k")
    w_sym_path = os.path.join(d, "w_sym.jq4k")
    x_path = os.path.join(d, "x.f32")
    moe_path = os.path.join(d, "moe.bin")
    gguf_path = os.path.join(d, "toy.gguf")
    gguf_bad_path = os.path.join(d, "bad.gguf")

    open(w_asym_path, "wb").write(w_asym)
    open(w_sym_path, "wb").write(w_sym)
    open(x_path, "wb").write(struct.pack(f"<{cols}f", *x_f32))
    # 5 experts x 64 bytes each
    moe_data = b"".join(bytes([((e * 41 + i) & 0xFF) for i in range(64)]) for e in range(5))
    open(moe_path, "wb").write(moe_data)
    gguf_bytes, exp_ids, bpe_in = build_synthetic_gguf()
    open(gguf_path, "wb").write(gguf_bytes)
    gguf_bad_align_path = os.path.join(d, "bad_align.gguf")
    open(gguf_bad_path, "wb").write(gguf_bytes[:60])  # truncated GGUF
    bad_align = struct.pack("<IIQQ", 0x46554747, 3, 0, 1) + _gguf_kv("general.alignment", 4, struct.pack("<I", 3))
    open(gguf_bad_align_path, "wb").write(bad_align)

    libs = []
    for name in ("sys_ram.jy", "jq4k.jy", "stream_moe.jy", "gguf_bpe.jy"):
        lib = open(os.path.join(REPO, "lib", name)).read()
        # Includes resolve beside this temporary concatenated driver, not lib/.
        lib = lib.replace(
            'include "joe.jy"', f'include "{os.path.join(REPO, "lib", "joe.jy")}"'
        )
        libs.append(lib)

    # Encode x_f32 write loop cleanly in driver
    x_inits = "\n".join(f"jq_out_f[{i}] = {x_f32[i]:.9f}" for i in range(cols))

    driver = f'''
# ==== Driver ====
pack8 t_path[256]
array t_kb[2]

# 1. IEEE-754 edge cases (f16 subnormal/normal/-0/inf/nan, f32 normal)
print(f16_to_f64(0x3C00) == 1.0)
print(f16_to_f64(0xC000) == (0.0 - 2.0))
print(f64_bits(f16_to_f64(0x8000)))
print(f16_to_f64(0x0001) > 0.0)
print(f64_bits(f16_to_f64(0x7C00)) == 0x7FF0000000000000)
print(f32_to_f64(0x3F800000) == 1.0)

# 2. RAM detection (/proc/meminfo synthetic + live Linux host check)
ms_n = str_put(sr_proc_buf, 0, "MemTotal:       5872025 kB\\nMemAvailable:   1887436 kB\\n")
print(sr_parse_meminfo_len(ms_n))
print(sr_tmp_kb[0])
print(sr_tmp_kb[1])
print(ram_select_mode(500000000, sr_tmp_kb[1]))
print(ram_select_mode(1700000000, sr_tmp_kb[1]))
print(ram_select_mode(4300000000, sr_tmp_kb[1]))
cs_n = str_put(sr_proc_buf, 0, "0-3,6-7\\n")
print(sr_parse_cpu_list(cs_n))
# Live /proc/meminfo check (always works on Linux, returns 0 cleanly if absent)
rd_ok = ram_detect()
print(rd_ok)
print(sr_tmp_kb[0] > 0)

# 3. JQ4K asym64 & sym32 dequant + NEON SDOT matvec
{x_inits}
print(jq4k_quant_x_f32_to_q8({cols}))
pl = str_put(t_path, 0, "{w_asym_path}")
fa = file_open(t_path, pl)
print(file_read_at(jq_wbuf, fa, 0, {len(w_asym)}))
print(file_close(fa))
print(jq4k_asym64_matvec_q8(0, {rows}, {cols}))
print(jq_out_f[0])
print(jq_out_f[1])
print(jq_out_f[2])
print(jq_out_f[3])
print(jq4k_asym64_dequant(0, 64))
print(jq_out_f[0])
pl = str_put(t_path, 0, "{w_sym_path}")
fs = file_open(t_path, pl)
print(file_read_at(jq_wbuf, fs, 0, {len(w_sym)}))
print(file_close(fs))
print(jq4k_sym32_dequant(0, 64))
print(jq_out_f[0])

# 4. Phase 2: Streaming pread64 JQ4K matvec (row-by-row from disk!)
pl = str_put(t_path, 0, "{w_asym_path}")
fa = file_open(t_path, pl)
print(stream_jq4k_matvec_q8(fa, 0, {rows}, {cols}))
print(file_close(fa))
print(jq_out_f[0])
print(jq_out_f[3])

# 5. Phase 2: MoE LRU expert cache (3 slots, access 0,1,2,0,3 -> evicts 1, not 0!)
print(moe_cache_init(3, 64))
pl = str_put(t_path, 0, "{moe_path}")
fm = file_open(t_path, pl)
o0 = moe_cache_get(fm, 0, 0, 64)
o1 = moe_cache_get(fm, 1, 64, 64)
o2 = moe_cache_get(fm, 2, 128, 64)
oh = moe_cache_get(fm, 0, 0, 64)
o3 = moe_cache_get(fm, 3, 192, 64)
print(u8_read(sm_cache_buf, o3))
print(sm_stats[3])
print(sm_stats[4])
print(sm_stats[5])
print(sm_stats[6])
print(sm_slot_key[0] == 0)
print(sm_slot_key[1] == 3)
print(sm_slot_key[2] == 2)
print(file_close(fm))

# 6. Phase 3: GGUF v3 parser (QKV bias + untied lm_head + truncated rejection)
pl = str_put(t_path, 0, "{gguf_path}")
fg = file_open(t_path, pl)
gn = file_read_at(gg_buf, fg, 0, {len(gguf_bytes)})
print(file_close(fg))
print(gn)
print(gguf_parse(gn))
print(gg_meta[0])
print(gg_meta[1])
print(gg_meta[3])
print(gg_meta[4])
print(gg_meta[5])
print(gg_meta[6])
print(gg_meta[7])
print(gg_meta[8])
print(gg_meta[9])
print(gg_meta[10])
print(gg_meta[11])
print(gg_meta[14])
print(gg_meta[15])
print(gg_eps[0] > 0.0000099)
print(gg_eps[0] < 0.0000101)

# 7. Phase 3: BPE encode + decode round-trip
tl = str_put(bpe_text, 0, "{bpe_in}")
nid = bpe_encode(tl, 64, 1)
print(nid)
i = 0
while i < nid
  print(bpe_ids[i])
  i = i + 1
end
dl = bpe_decode(nid, 256)
print(dl)
print(str_eq(bpe_out_buf, 0, dl, "<bos>hello wrld"))

# 8. Negative tests: truncated GGUF & non-power-of-2 alignment return negative errors
pl = str_put(t_path, 0, "{gguf_bad_path}")
fb = file_open(t_path, pl)
bn = file_read_at(gg_buf, fb, 0, 60)
print(file_close(fb))
print(gguf_parse(bn) < 0)
pl = str_put(t_path, 0, "{gguf_bad_align_path}")
fa2 = file_open(t_path, pl)
an = file_read_at(gg_buf, fa2, 0, 128)
print(file_close(fa2))
print(gguf_parse(an) < 0)
'''
    jy_path = os.path.join(d, "phases_test.jy")
    with open(jy_path, "w") as f:
        f.write("\n".join(libs) + "\n" + driver)
    return jy_path, ref_out_asym, deq_asym0, deq_sym0, exp_ids, moe_data, len(w_asym), len(w_sym), len(gguf_bytes)


def check_output(label: str, text: str, ref_asym, deq_asym0, deq_sym0, exp_ids, moe_data, wa_len, ws_len, gg_len):
    lines = text.strip().splitlines()
    idx = 0
    def next_i():
        nonlocal idx
        v = int(lines[idx]); idx += 1; return v
    def next_f():
        nonlocal idx
        v = float(lines[idx]); idx += 1; return v

    assert [next_i() for _ in range(6)] == [1, 1, -9223372036854775808, 1, 1, 1], f"{label}: IEEE-754 failed"
    assert [next_i() for _ in range(9)] == [1, 5872025, 1887436, 0, 1, 2, 6, 1, 1], f"{label}: RAM/CPU failed"
    assert next_i() == 2 and next_i() == wa_len and next_i() == 0 and next_i() == 4
    got_asym = [next_f() for _ in range(4)]
    for i in range(4):
        assert abs(got_asym[i] - ref_asym[i]) < 1e-4, f"{label}: JQ4K asym64[{i}] {got_asym[i]} vs {ref_asym[i]}"
    assert next_i() == 64
    got_da = next_f()
    assert abs(got_da - deq_asym0) < 1e-5, f"{label}: deq_asym0 {got_da} vs {deq_asym0}"
    assert next_i() == ws_len and next_i() == 0 and next_i() == 64
    got_ds = next_f()
    assert abs(got_ds - deq_sym0) < 1e-5, f"{label}: deq_sym0 {got_ds} vs {deq_sym0}"
    # Streaming matvec
    assert next_i() == 4 and next_i() == 0
    s0, s3 = next_f(), next_f()
    assert abs(s0 - ref_asym[0]) < 1e-4 and abs(s3 - ref_asym[3]) < 1e-4, f"{label}: stream matvec mismatch"
    # MoE LRU cache
    assert [next_i() for _ in range(10)] == [0, moe_data[192], 1, 4, 1, 256, 1, 1, 1, 0], f"{label}: MoE LRU failed"
    # GGUF v3
    assert [next_i() for _ in range(18)] == [0, gg_len, 1, 3, 3, 12, 576, 1536, 9, 3, 0, 1, 1, 1, 15, 5, 1, 1], f"{label}: GGUF failed"
    # BPE
    nid = next_i()
    got_ids = [next_i() for _ in range(nid)]
    assert got_ids == exp_ids, f"{label}: BPE ids {got_ids} vs {exp_ids}"
    assert next_i() == len("<bos>hello wrld") and next_i() == 1
    # Truncated & bad-alignment GGUF negative checks
    assert next_i() == 0 and next_i() == 1
    assert next_i() == 0 and next_i() == 1
    assert idx == len(lines), f"{label}: extra lines {lines[idx:]}"
    print(f"  [PASS] {label} ({len(lines)} checks, max_jq4k_err={max(abs(got_asym[i]-ref_asym[i]) for i in range(4)):.2e})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selfhost-elf", help="Optional path to stage1/stage2 selfhost ARM64 ELF64 compiler")
    args = ap.parse_args()

    with tempfile.TemporaryDirectory() as d:
        jy_path, ref_asym, deq_asym0, deq_sym0, exp_ids, moe_data, wa_len, ws_len, gg_len = build_program(d)
        check_args = (ref_asym, deq_asym0, deq_sym0, exp_ids, moe_data, wa_len, ws_len, gg_len)

        # 1. C11 VM
        vm_out = subprocess.check_output([os.path.join(REPO, "native", "jytron"), jy_path], text=True)
        check_output("C11 VM", vm_out, *check_args)

        # 2. Stage 0 AOT
        elf0 = os.path.join(d, "phases_s0.elf")
        subprocess.run([os.path.join(REPO, "native", "jytronc"), jy_path, "-o", elf0], check=True, capture_output=True)
        emu0 = run_arm64_emu.LinuxAArch64Emu(elf0, argv=[elf0], cwd=d, max_steps=50_000_000)
        rc0 = emu0.run()
        assert rc0 == 0, f"Stage 0 ELF rc={rc0}"
        check_output(f"Stage 0 AOT ({os.path.getsize(elf0):,} B, NEON SDOT.4s)", bytes(emu0.stdout).decode(), *check_args)

        # 3. Self-hosted compiler (if requested)
        if args.selfhost_elf:
            elf_sh = os.path.join(d, "phases_sh.elf")
            ec = run_arm64_emu.LinuxAArch64Emu(
                args.selfhost_elf,
                argv=[args.selfhost_elf, jy_path, "-o", elf_sh],
                cwd=d,
                max_steps=80_000_000,
            )
            assert ec.run() == 0 and os.path.exists(elf_sh), bytes(ec.stdout).decode()
            er = run_arm64_emu.LinuxAArch64Emu(elf_sh, argv=[elf_sh], cwd=d, max_steps=50_000_000)
            rc_sh = er.run()
            assert rc_sh == 0, f"Selfhost ELF rc={rc_sh}"
            check_output(f"Selfhost AOT ({os.path.getsize(elf_sh):,} B, NEON SDOT.4s)", bytes(er.stdout).decode(), *check_args)


if __name__ == "__main__":
    main()
