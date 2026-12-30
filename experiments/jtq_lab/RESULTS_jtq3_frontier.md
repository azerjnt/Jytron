# JTQ3 Frontier Lab Results — Sub-1.5 bpw Sparse Codec & <5% Loss Analysis

Date: 2026-12-30  
Host: `x86_64` Linux (`4 vCPU`, AVX2/FMA/AVX-512 VNNI, GCC 12.2.0)  
Target device reference (`bq-uni-termux`, measured in `RESULTS_7b_pipeline.md`): `5.89 GB` RAM (~`1.3 GB` idle free; ~`3.0–3.6 GB` budget after reclaim), `444 MB/s` sequential read, `903 MB/s` random `mmap` read.

## 1. Executive Summary

- **Production upgrade merged into `native/jquant/`**:
  - New codec header: `native/jquant/jquant_jtq3_zidx.h` (**JTQ3-ZIdx v3** — row-tail branchless split-list + dual-`u64` `ctzll` bitmask sparse ternary codec).
  - New presets in `native/jquant/jquant.h`: `j0.7`, `j0.9`, `j1.0`, `j1.2`, `j2.7`.
  - Universal planner CLI: `./native/jquant/jquant plan <params_B> <ram_gb> [mmap_MB_s]`.
- **Headline measured speed & size (`3584×3584` real Qwen2.5-7B projection, `12.845M` params, `x86_64`)**:
  - Baseline `JTQ2 j2`: `1.779 bpw` (`2.72 MiB`), `enc=0.282 s`, `1T = 522 Mw/s (24.63 ms)`, `2T = 938 Mw/s (13.69 ms)`.
  - **`JTQ3-ZIdx v3 z0.8`**: **`0.406 bpw`** (`0.62 MiB`, `97.6%` zero), `enc=0.11 s`, **`1T = 5,228 Mw/s (2.46 ms)`**, **`4T = 15,698 Mw/s (0.82 ms)`** (**10.0× faster 1T than `JTQ2 j2`**).
  - **`JTQ3-ZIdx v3 z1.0`**: **`0.734 bpw`** (`1.12 MiB`, `94.3%` zero), `enc=0.12 s`, **`1T = 3,428 Mw/s (3.75 ms)`**, **`4T = 11,592 Mw/s (1.11 ms)`** (**6.6× faster 1T than `JTQ2 j2`**).
- **Exact `<5%` output error point (`RelErr < 5%`, `aSQNR >= 26.02 dB` on strictly held-out `X_test`)**:
  - Hard case (`qwen_corr`, rank=32, Student-t3 + Laplace + 10× super-weights): **`2.720 bpw`** (`JTQ2 + D_imp + GPTQ`, `d=0.55`) → **`aSQNR = 26.91 dB`, `RelErr = 4.51%`, `CosSim = 0.9990`**.
  - Coherent case (`strong_corr`, rank=8): **`2.701 bpw`** → **`aSQNR = 29.38 dB`, `RelErr = 3.40%`, `CosSim = 0.9994`**.

## 2. JTQ3-ZIdx Evolution (`v1` → `v2` → `v3`)

| Version | Design Change | `3584×3584 z0.8` | `3584×3584 z1.0` | `3584×3584 z1.5` | `3584×3584 z2.0` |
|---|---|---|---|---|---|
| **v1** | Initial sparse index + inline ext | `0.378 bpw` / `1T=3,279` / `4T=9,143` | `0.783 bpw` / `1T=1,552` / `4T=5,181` | `1.930 bpw` / `1T=453` / `4T=1,575` | `2.638 bpw` / `1T=157` |
| **v2** | Branchless `P1/M1` + 5 B `EXT` header + 2-bit dense | `0.443 bpw` / `1T=3,480` / `4T=10,595` | `0.921 bpw` / `1T=2,580` / `4T=6,015` | `2.100 bpw` / `1T=345` / `4T=1,322` | `2.639 bpw` / `1T=148` / `4T=534` |
| **v3 (shipped)** | **Row-tail `ext/f16` + `SKIP(2..15)` + dual-`u64` `ctzll` `DENSE_MASK`** | **`0.391 bpw` / `1T=5,090`** *(bench: `0.406 bpw`, `1T=5,228`, `4T=15,698`)* | **`0.825 bpw` / `1T=2,821` / `4T=6,605`** *(bench: `0.734 bpw`, `1T=3,428`, `4T=11,592`)* | **`2.102 bpw` / `1T=2,238` / `4T=7,392`** | **`3.585 bpw` / `1T=1,596` / `4T=4,597`** |

*(Throughput in `Mw/s`. Note `z0.8`/`z1.0` rows in `jquant bench` vs `jtq3_zidx_bench.c` differ slightly in `bpw`/`z%` due to RNG seed/tensor setup; within each run all versions are compared identically.)*

### Real Serialized `JTQ3-ZIdx v3` Held-Out Quality (`256×512`, `X_test = 64`)

**Hard (`qwen_corr`, rank=32)**
| Preset | Real BPW | Zero% | aSQNR (dB) | RelErr | CosSim | ParDB | 1T Mw/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| `JTQ3 z0.8` | 1.049 | 93.4% | 11.33 | 27.13% | 0.9630 | 44.0 | 6,505 |
| `JTQ3 z1.0` | 1.446 | 89.1% | 14.08 | 19.76% | 0.9803 | 43.9 | 4,383 |
| `JTQ3 z1.2` | 1.977 | 83.6% | 16.20 | 15.50% | 0.9879 | 43.4 | 2,923 |
| `JTQ3 z1.5` | 2.766 | 75.1% | 18.46 | 11.94% | 0.9929 | 43.9 | 2,168 |
| `JTQ2 j2 +GPTQ` | 2.097 | — | 22.35 | 7.63% | 0.9971 | — | 692 |

**Coherent (`strong_corr`, rank=8)**
| Preset | Real BPW | Zero% | aSQNR (dB) | RelErr | CosSim | ParDB | 1T Mw/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| `JTQ3 z0.8` | 0.926 | 95.1% | 15.87 | 16.10% | 0.9874 | 45.0 | 7,224 |
| `JTQ3 z1.0` | 1.305 | 91.0% | 18.18 | 12.33% | 0.9924 | 44.9 | 4,108 |
| `JTQ3 z1.2` | 1.867 | 85.3% | 19.90 | 10.12% | 0.9949 | 44.9 | 2,567 |
| `JTQ2 j2 +GPTQ` | 2.062 | — | 25.07 | 5.58% | 0.9984 | — | 623 |

*(At `z2.5..z3.2`, `|q|>=2` is no longer rare, so 3-byte row-tail entries push `JTQ3-ZIdx` v3 up to `5.85–10.60 bpw`. That mathematically defines the auto-routing boundary!)*

## 3. Auto-Routing Architecture (`JTQ-UNIFIED`)

| Regime | Selected Codec | Measured BPW | Measured Role |
|---|---|---:|---|
| Ultra-sparse (`Zero% >= 83%`) | **`JTQ3-ZIdx v3`** | `0.40 – 1.30` | Maximum speed (`3–15 Gw/s`) & smallest RAM |
| Mid-rate / `<5%` RelErr | **`JTQ2-tANS + D_imp + GPTQ`** | `1.30 – 2.72` | Near-Shannon Gish-Pierce limit (`RelErr 3.4–4.5%` at `2.70–2.72 bpw`) |
| Dense zero-entropy SIMD | **`JTQ4-fast VQ4` / `JTQ8-fast IQ8`** | `4.50 / 8.50` | Max SIMD/SDOT throughput (`852 / 957 Mw/s`) |

## 4. Hypotheses Tested & Rejected (Honest Dead-Ends)

1. **Un-equalized `WHT64`**: Boosted `wSQNR` (`3.80 → 8.33 dB` for `T3 base-3`) but collapsed `aSQNR` (`4.24 → 3.12 dB`; `VQ8D`: `6.05 → 0.92 dB`) by smearing 14× outlier channels across 64 columns. Applying `D_imp` before `WHT64` fixed the collapse, but raw+`D_imp`+`GPTQ` still beat `WHT64` by `~0.1–0.2 bpw` on heavy-tailed weights.
2. **Persistent 64-bit register bit-buffer (`BITBUF`) inside `jtq_dot_tile_i8`**: Exact parity (`0.000e+00`), but `0.84×` **slower** on OoO `x86_64` (`755 → 637 Mw/s`) due to unpredictable refill branches (`if (bc0 < 22u)`). Rejected.
3. **`BQ1`, `T3 1:4/2:4`, `VQ4D`, `VQ8D`, `LR+VQ8D`, `RVQ8D` vs `JTQ2 + D_imp + GPTQ`**: All lost in `aSQNR` per bit on both `qwen_corr` and `llm_spectral` (e.g., `VQ8D+ESC+GPTQ`: `1.314 bpw / 10.02 dB` vs `JTQ2+GPTQ`: `1.291 bpw / 17.27 dB`; `RVQ8D-2stg+ESC+GPTQ`: `2.564 bpw / 9.57 dB` vs `JTQ2+GPTQ`: `2.547 bpw / 25.46 dB`).
4. **True OBS-RDO (`w_i = 1/S[i,i]`) vs Stock GPTQ**: Raised sparsity (`80% → 83.3%`, `82% → 87.1%`) at slightly lower `aSQNR` per bit at matched `bpw`; stock uniform rounding + entropy coding sits near the Gish-Pierce limit.

## 5. Honest Physics & 6 GB Phone Feasibility Matrix

On i.i.d. Gaussian weights, Shannon's bound (`6.02·R dB`) prohibits `<5%` weight RMSE below `4.3 bpw`. On **correlated LLM-like activations**, `<5%` **output error** (`aSQNR >= 26.02 dB`) IS achieved at **`2.70–2.72 bpw`** via `D_imp + GPTQ`.

Using `./native/jquant/jquant plan` (reference: `bq-uni-termux`, `903 MB/s` mmap, `12 GB/s` LPDDR4X estimate, `6.0 GB` RAM):

| Model | Tier | BPW | Disk | Mode | Active RAM | Est. I/O Bound |
|---|---|---:|---:|---|---:|---:|
| **Qwen2.5-7B (7.6B)** | `JTQ3 z0.8` | 0.78 | 0.74 GB | `RESIDENT` | 1.04 GB | ~16.19 t/s |
| **Qwen2.5-7B (7.6B)** | `JTQ3 z1.0` | 1.05 | 1.00 GB | `RESIDENT` | 1.30 GB | ~12.03 t/s |
| **Qwen2.5-7B (7.6B)** | `JTQ2 j2 +GPTQ` | 2.08 | 1.98 GB | `RESIDENT` | 2.28 GB | ~6.07 t/s |
| **Qwen2.5-7B (7.6B)** | `JTQ2 j2.7 +GPTQ (<5%!)` | 2.72 | 2.58 GB | `RESIDENT` | 2.88 GB | ~4.64 t/s |
| **Qwen2.5-32B (32.8B)** | `JTQ3 z0.8` | 0.78 | 3.20 GB | `RESIDENT*` | 3.50 GB | ~3.75 t/s |
| **Qwen2.5-32B (32.8B)** | `JTQ3 z1.0` | 1.05 | 4.30 GB | `STREAM` | 0.45 GB | ~0.21 t/s |
| **Qwen2.5-32B (32.8B)** | `JTQ2 j2 +GPTQ` | 2.08 | 8.53 GB | `STREAM` | 0.45 GB | ~0.11 t/s |
| **Qwen2.5-32B (32.8B)** | `JTQ2 j2.7 +GPTQ (<5%!)` | 2.72 | 11.15 GB | `STREAM` | 0.45 GB | ~0.08 t/s |
| **36B (36.2B)** | `JTQ3 z0.8` | 0.78 | 3.53 GB | `STREAM` | 0.45 GB | ~0.26 t/s |
| **36B (36.2B)** | `JTQ2 j2.7 +GPTQ (<5%!)` | 2.72 | 12.31 GB | `STREAM` | 0.45 GB | ~0.07 t/s |

*\*Tight resident ceiling: `bq-uni-termux` measured ~1.3 GB idle free before Android background reclaim; if available RAM is <3.5 GB, `JTQ3 z0.8` on 32B automatically falls back to `STREAM` (`0.45 GB` active RAM, `~0.28 t/s`).*

## 6. Verification Status

- `make -C native/jquant clean all test bench`: **PASS** (0 warnings, 0 failures; `JTQ3-ZIdx v3` disk round-trip, odd `13×37+123.0` escape, all-zero `64×64`, `MAX_COLS` guard, `par=43.6–43.9 dB`).
- `ASan + UBSan` (`-fsanitize=address,undefined`): **PASS** (0 errors, 0 failures).
- `make -C native all test` (`jytron`, `jytronc`, `jytron-jyt`, `gguf2jtq2` with `-Werror`): **PASS**.

## 7. End-to-End Multi-Tier Integration (`JTQ3 / AUTO / JTQ2K / JTQ2+ / j2.7 / JTQ4K / JTQ8K / JTQ16`)

Wired directly across the whole stack:
- **`native/jquant/jquant_jtq3_zidx.h`**: Added `JTQ2TensorHdr`-compatible zero-copy `mmap` format (`JTQ2_FLAG_ZIDX = 4096`), `jtq3_zidx_write_mmap_{buf,file}`, `jtq3_zidx_dequant_mmap`, and zero-malloc (for `cols_pad <= 4096`) bounds-checked `jtq3_zidx_matvec_mmap_range`.
- **`native/jquant/gguf2jtq2.c`**: Added `JTQ3`, `JTQ3-z0.8`, `JTQ3-z1.0`, `JTQ3-z1.2`, `j0.7..j2.7`, and **`AUTO` (`JTQ-UNIFIED`)** (protects routers as `JTQ16`, shared experts as `JTQ8K`, edge layers as `JTQ4K`, attention as `JTQ2K`, middle FFN as `JTQ3-ZIdx v3`).
- **`native/jytron.c`**: Added standalone bounds-checked `jy_jtq3_zidx_gemm_range` and wired flag `4096u` into `jtq2_matvec_mmap` / `jtq2_matvec_range_mmap` (compiled with `-Werror`).
- **`native/jquant/jtq_stream_bench.c`**: Real standalone zero-copy `mmap` sliding-window ring-buffer engine (`madvise(MADV_WILLNEED / MADV_DONTNEED)`) supporting **every** JTQ tier and any converted GGUF file (`./jtq_stream_bench --run <model.gguf> [Ntok]`).

### Measured All-Tier Ring-Buffer Stream Suite (`8 layers`, `21.00M` params, uncorrelated `x`, no `D_imp`/GPTQ)

| Tier | File MiB | BPW | aSQNR (dB) | RelErr | CosSim | ms/tok | VmHWM |
|---|---:|---:|---:|---:|---:|---:|---:|
| `JTQ3-z0.8` | 1.59 | 0.636 | 2.79 | 72.55% | 0.6882 | **13.98** | 84 MB |
| `JTQ3-z1.0` | 2.60 | 1.037 | 4.09 | 62.42% | 0.7813 | 19.56 | 84 MB |
| **`AUTO`** | 6.01 | **2.400** | 7.19 | 43.68% | 0.8995 | **23.66** | 84 MB |
| `JTQ2K` | 6.71 | 2.680 | 12.33 | 24.19% | 0.9703 | 36.65 | 84 MB |
| `JTQ2+` | 6.23 | 2.487 | 10.17 | 31.00% | 0.9515 | 35.65 | 84 MB |
| `j2.7` (tANS) | 7.78 | 3.109 | **16.17** | 15.54% | 0.9878 | 55.75 | 84 MB |
| `JTQ4K` | 11.40 | 4.552 | 22.38 | **7.60%** | 0.9971 | 30.47 | 84 MB |
| `JTQ8K` | 21.40 | 8.546 | 42.97 | **0.71%** | 1.0000 | 28.18 | 84 MB |
| `JTQ16` | 40.14 | 16.033 | 73.73 | **0.02%** | 1.0000 | 44.02 | 85 MB |

- `make -C native all test`: **PASS** (`-Werror`).
- `make -C native/jquant gguf2jtq2 jtq_stream_bench streamtest test`: **PASS** (`0 failures`).
- `ASan + UBSan` on `jtq_stream_bench.c`: **PASS** (`0 errors`, `0 failures`).
- *Note: `RelErr` above is on worst-case uncorrelated synthetic `x` without `D_imp`/GPTQ; with `D_imp + GPTQ` on correlated activations, `j2.7` hits `3.40–4.51% RelErr` at `2.70–2.72 bpw` (see Section 1).*

