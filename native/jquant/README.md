# JTQ v9 & JTQ2 (`J-Quant`) — Unified Quantization Engine

**JTQ v9** (`jquant_v9.h`, `jquant_v9_simd.h`) is Jytron's primary quantization family as of `v2.9.0`:

| Preset | Format | BPW | Rotation | Notes |
| :--- | :--- | :---: | :---: | :--- |
| `JTQ2-MIN` (`JTQ9-2D16`) | `V9_2D16_V16` | `2.0625` | CrossRHT | Minimum footprint |
| `JTQ2` (`JTQ9-2D32`) | `V9_2D32_V16` | `2.5625` | CrossRHT | Default low-RAM 2-bit |
| `JTQ4` (`JTQ9-4B64`) | `V9_4B_B64` | `4.2500` | CrossRHT | Default balanced 4-bit |
| `JTQ5` (`JTQ9-5B32`) | `V9_5B_V16` | `5.0625` | CrossRHT | High-precision 5-bit |
| `JTQ8` (`JTQ9-6BF`) | `V9_6B_FAST` | `6.0625` | CrossRHT | Default high-precision tier |

Runtime-dispatched SIMD (AVX-512 VNNI / AVX2+FMA+F16C, zero `-march=native`, zero `avx512vbmi`) + zero-libc ARM64 ELF64 AOT (`jc_jtq9_prep_x` / `jc_jtq9_4tile`). Legacy `JTQ2K`/`JTQ4K`/`JTQ8K`, `JTQ3-*`, `VQ2D`, `vq4`/`iq8`, and `tANS` (`j1.5..j6`) remain fully supported for backwards compatibility.

## Format policy

GGML `Q2_K` (tensor type 10) is intentionally not supported. The native VM, native ARM64 AOT compiler, and selfhost compiler return `0` from `gemm_mmap`/`qkv_mmap` for it without writing output; the native and selfhost GGUF converter frontends reject it with a nonzero exit status. `jtq_convert` is the selfhost GGUF-to-JTQ2 driver, not a separate C converter frontend. It is never aliased to another format. Benchmarks use F16 or another supported format as their reference.

## Build, Test & Benchmark

```bash
make -C native/jquant test
make -C native/jquant v9bench
make -C native/jquant streamtest
make -C native/jquant bench
```

Sanitizer check (verified 0 errors, 0 UB, 0 warnings):

```bash
gcc -O1 -g -std=gnu99 -Wall -Wextra -Wno-unused-function -fsanitize=address,undefined \
    native/jquant/jquant_cli.c -lm -pthread -o /tmp/jquant_asan && /tmp/jquant_asan selftest
```

## Architecture (Every Choice Experimentally Proven)

1. **No WHT (Walsh–Hadamard Transform):** On 7/7 real LLM tensors sampled from `bq-uni-termux` (`SmolLM2-135M`, `DeepSeek-R1-Distill-Qwen-1.5B`, `Qwen2.5-3B`, `OLMoE-1B-7B`), `WHT64` never beat unrotated ECSQ (`2.13–2.15` vs `2.08–2.12 bpw` at equal SQNR). On heavy-tailed anisotropic weights (`qwen_like`), `WHT64` added `+0.40 bpw`.
2. **Per-row FP16 scale + LSQ refit:** Beat block-256 scales on 7/7 real tensors (`-0.03` to `-0.06 bpw` smaller at equal SQNR).
3. **Optional `D_imp` diagonal channel scaling (`x' = x / D_c`):** Eliminates activation outliers once per token before `INT8` quantization. Verified **`+16.98 dB` free activation-quant gain** (`25.41 → 42.39 dB` on `qwen_like 512×2048`).
4. **Optional damped Cholesky `GPTQ` error feedback:** Verified **`+9.51 dB` on strict held-out unseen `X_test`** for correlated activations (`11.27 → 20.77 dB` on `j2`), and should only be enabled when held-out validation confirms improvement (on pure i.i.d. activations, `GPTQ` overfits by `-0.88 dB`).
5. **4-row-lockstep tiled `tANS` (FSE `TL=11`, 8 KB L1-resident table) with dual bitstreams:**
   - Low/mid rates (`j1.5`–`j3.5`, `delta >= 0.30`): **2-symbol packed `tANS`** (8 weights/iter across 4 rows sharing one `x_i8` load, zero multiplies).
   - High rates (`j4`–`j6`, `delta < 0.30`): **`JTQ2_FLAG_1SYM`** (1-symbol `tANS`, prevents pair-dictionary overflow, keeps `j6` at `6.213 bpw` beating `Q8_0` `8.50 bpw`).
6. **Lossless inline rare-pair + FP16 super-weight escapes (`q == -128` sentinel):** 99.9%+ branch-predicted; preserves extreme `10σ–20σ` outliers in exact FP16 with zero clipping.

## Verified Results (`jquant selftest`, `qwen_like 512×1024`, `+D_imp+ESC`)

| Preset | Mode | BPW | wSQNR | aSQNR | ActErr | 1C-Speed | Fused INT8 Parity |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `j1.5` | 2-sym | `1.377` | `6.42` | `8.56` | `0.3731` | `1047 Mw/s` (`180 MB/s`) | `43 dB` |
| `j1.7` | 2-sym | `1.578` | `7.40` | `9.59` | `0.3314` | `1011 Mw/s` (`199 MB/s`) | `44 dB` |
| `j2` | 2-sym | `1.891` | `9.02` | `11.31` | `0.2718` | `904 Mw/s` (`214 MB/s`) | `44 dB` |
| `j2.5` | 2-sym | `2.295` | `11.20` | `13.57` | `0.2097` | `890 Mw/s` (`255 MB/s`) | `44 dB` |
| `j3` | 2-sym | `2.730` | `13.67` | `16.09` | `0.1568` | `720 Mw/s` (`246 MB/s`) | `44 dB` |
| `j3.5` | 2-sym | `3.230` | `16.49` | `18.77` | `0.1152` | `559 Mw/s` (`226 MB/s`) | `44 dB` |
| `j4` | 1-sym | `3.845` | `20.48` | `22.87` | `0.0719` | `577 Mw/s` (`277 MB/s`) | `44 dB` |
| `j5` | 1-sym | `4.945` | `26.80` | `29.15` | `0.0349` | `591 Mw/s` (`365 MB/s`) | `44 dB` |
| `j6` | 1-sym | `6.213` | `34.40` | `36.82` | `0.0144` | `592 Mw/s` (`460 MB/s`) | `45 dB` |

Real Qwen2.5-7B projection shape (`3584×3584 = 12.8M` params, `j2`):
- F16-based exporter baseline: **F16 `25,690,112 B` (16 bpw); JTQ2 j2 `3,511,168 B` (2.187 bpw, 86.3% smaller)**
- Encode time: `0.194 s` (1 thread)
- Fused decode+matvec (host x86_64): **`736–891 Mw/s` (1T) → `1049–1998 Mw/s` (2T)** depending on host load.

## Zero-Libc Jytron Engine Integration (Completed)

- **Zero-copy mmap tensor layout (`native/jquant/jquant.h`):** `JTQ2TensorHdr` (40 B, `pad0` explicit, `blob_bytes` at `+0x20`), embedded `dec[2048]` (8192 B), 8-byte-aligned optional `d_imp_f16[cols_pad]`, `tile_off[rows_pad/4 + 1]`, `blob[blob_bytes]`, and a 16-byte zero read guard for unaligned 64-bit bitstream loads.
- **FP16 carry bug fixed (`jtq_f32_to_f16`):** Changed mantissa rounding `|` to `+` with overflow clamp so rounding `0x3FF -> 0x400` carries cleanly into the exponent (fixed rare half-scale rows; lifted `j6` `aSQNR` from `35.97 → 36.82 dB`).
- **C11 VM (`native/jytron.c`):** Registered `jtq2_matvec_mmap` (`out_f32, mmap_meta, x_f32, abs_off, rows, cols, nt`) decoding directly from mmap.
- **Standalone AArch64 ELF64 (`native/jytronc.h`, `mv_mode = 31`):**
  - `jc_jtq2_prep_x`: zero-libc activation quantizer (optional `D_imp` division, `fcvtns` round-half-even, `[-127, 127]` clamp, odd tail zeroing) reusing the 192 KB runtime slab.
  - `jc_jtq2_4tile`: 3 paths — zero-spill/zero-branch `j2t_2fast` (2-sym), inline `pair_esc` + FP16 escape `j2t_2esc`, and `JTQ2_FLAG_1SYM` `j2t_1sym`.
  - `mvd_jtq2`: atomic `ldaxr`/`stlxr` tile-stealing across up to 8 worker cores (1 MiB `blob_bytes` auto-1T threshold).
- **GGUF v3 converter (`native/jquant/gguf2jtq2.c`):** Multi-threaded (`--threads N`, bounded batches) converter handling `F32/F16/Q4_0/Q4_1/Q5_0/Q5_1/Q8_0/Q3_K/Q4_K/Q5_K/Q6_K/IQ4_NL/IQ4_XS` 2D weight matrices to `GGML_TYPE_JTQ2 = 100` (with optional `--quant-embd` and `--dimp <file.f32>`) while preserving metadata, tokenizer, norms, biases, and embeddings verbatim.
- **Streaming runner (`lib/transformer_stream.jy`):** Handles `typ == 100` in `ts_row_bytes` (prefetch estimate `(cols+3)/4`) and `ts_mmap_matvec` (`jtq2_matvec_mmap`).

## Verified End-to-End Parity

- `jtq2_matvec_mmap` (VM & AArch64 ELF64 via Python emulator): **`0.0` max abs error** vs C99 reference on `13×37+123.0` escape, `512×1024 j2+D_imp+pe=2+fe=2`, `512×1024 j6 1-sym+D_imp+fe=11`, and `3584×3584 j2` (`j2t_2fast`).
- 2-layer `Qwen2` GGUF (`d=64, ffn=128, H=4, KV=2, V=32`) -> `gguf2jtq2` -> `lib/transformer_stream.jy` -> standalone ARM64 ELF64 (`1,048,851 B`):
  - `F32` (VM, `307.3 KiB`): `rc=0 tok=8 logit=0.969702`
  - `JTQ2-j6` (VM == ARM64, `193.4 KiB`): `rc=0 tok=8 logit=1.050507` (exact same top token)
  - `JTQ2-j3` (VM == ARM64, `160.2 KiB`): `rc=0 tok=27 logit=1.165535`
  - `JTQ2-j2` (VM == ARM64, `153.8 KiB`): `rc=0 tok=11 logit=1.310229`
- `python3 tests/test_mini_llm_gguf.py`: PASS (VM + Stage 0 ARM64 AOT, `max_logit_err=1.14e-06`).
- ASAN/UBSAN `jquant selftest`: PASS (0 errors, 0 UB).

## Next Steps

1. Run the compiled `/tmp/phone_jtq2_bench.elf` (`82,508 B`, `sha256: 602166adccb0b36d...`) head-to-head vs `f16_matvec_mmap` on `bq-uni-termux` (`6×A55 + 2×A76`) to measure real 1T/8T latency.
2. Convert a real 3B/7B GGUF with `gguf2jtq2` and measure end-to-end tok/s + perplexity vs the supported F16 baseline.
3. Optimize `j2t_2fast` with a persistent 64-bit register bit-buffer (refill every ~6 pairs instead of every pair) and schedule table loads across ALU ops for in-order Cortex-A55.
