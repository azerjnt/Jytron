# JTQ v11 Accuracy & Speed Breakthrough Lab — Results (`<5% RelErr` @ ~2.5 bpw)

## Objective
Break the **`RelErr < 5.0%`** (`aSQNR >= 26.02 dB`) quality-loss barrier at ultra-low bitwidths (`~2.1–2.6 bpw`, `6.2x–7.5x` smaller than FP16) while delivering faster throughput and lower CPU time, benchmarked side-by-side against **JTQ v8** (`JTQ2K-V16`, `JTQ4K-V16`, `JTQ8K-V16`).

---

## Core Innovations Combined in `JTQ-GAU5-V16` (v11 Candidate)
1. **Cross-Block 256-Point Walsh-Hadamard Transform (`Block-256 CrossRHT`, prime-stride mod-`C` mixing)**:
   - Unlike JTQ v8's local 32-wide WHT, CrossRHT mixes across the entire dimension `C` (supports any `C = 256*k`, e.g., `1024`, `3584`), crushing both `9x` activation channel outliers and `5.5x` weight outliers across the full vector before quantization.
2. **Full-Rank Hessian GPTQ + 6-Pass Hessian Coordinate Descent (`CD`)**:
   - Captures cross-channel Hessian curvature `H = X^T X + 0.02*diag(H)` on held-out calibration sets (`M_cal = 2048`), then performs 6 monotone-checked Hessian CD passes across codebook indices and block scales.
3. **5-Level Symmetric Gaussian Codebook (`GAU5`: `{-127, -56, 0, +56, +127}` in `2-in-5-bit` SoA V16)**:
   - Adds `+2.2 dB` over 4-level `GAU2` (`2.0 bpw`) plus an exact `0` bin, packed cleanly into **`lo4[16][64] + hi1[16][16] + fp16 d[16]` = `1312 B / (16×256)` = `2.5625 bpw` (`6.24x` vs FP16)**.
4. **Non-VBMI AVX-512 VNNI Kernel + Q8G64 Activations**:
   - Uses `dpbusd` + 2-stage `vpshufb` LUT (no `avx512vbmi` needed) and shares Q8 activation scales per 64 columns (`4x` fewer int32→fp32 conversions and `fmadd` ops), plus AVX2 vectorized `fwht256_avx2` and `quant_x_q8g64`.

---

## Part 1: End-to-End Held-Out Accuracy (`1024x1024`, `M_cal=2048`, `M_test=128`, `X2` Correlated Transformer Activations, Q8 SIMD)
- Portable C99 vs AVX-512 VNNI Parity: `|max(portable - avx512)| = 0.000002`

| Variant | Bitwidth (vs FP16) | aSQNR | RelErr | vs `JTQ2K` Error |
|---|---|---:|---:|---|
| `[v8]  JTQ2K-V16` | `2.625 bpw` (`6.1x`) | `11.92 dB` | `25.36%` | `1.0x` |
| `[v8]  JTQ4K-V16-Lin` | `4.500 bpw` (`3.6x`) | `21.76 dB` | `8.17%` | `3.1x` |
| `[v11] JTQ-GAU2-V16` | `2.125 bpw` (`7.5x`) | `24.44 dB` | `6.00%` | `4.2x` |
| **`[v11] JTQ-GAU5-V16`** | **`2.562 bpw` (`6.2x`)** | **`26.11 dB`** | **`4.95%`** | **`5.1x` lower error (`<5% PASS`)** |

*(Pre-Q8 / B=128 floating-point upper bounds from Round 4–5: `GAU5-B128` reached `26.82 dB / 4.56%` on unstructured `W1` and `27.34 dB / 4.30%` on structured `W2`, and `4.26%` with `Sal1.5%` FP16 column preservation.)*

---

## Part 2: Full-Scale `3584×3584` Speed & CPU Usage vs JTQ v8 (`jtq_v11_simd_bench.c`, `iters=800`)
Includes full `X` `Block-256 CrossRHT` + `Q8G64` quantization + packing overhead on every call for `v11`:

| Format | Size (`BPW`, vs FP16) | 1T Wall (CPU) | 1T Throughput |
|---|---|---:|---:|
| `[v8]  JTQ2K-V16` | `4.02M` (`2.625b`, `6.1x`) | `0.394 ms` (`0.388 cpu`) | `32,570 Mw/s` (`10.7 GB/s`) |
| `[v8]  JTQ4K-V16` | `6.89M` (`4.500b`, `3.6x`) | `0.431 ms` (`0.425 cpu`) | `29,824 Mw/s` (`16.8 GB/s`) |
| `[v8]  JTQ8K-V16` | `13.02M` (`8.500b`, `1.9x`) | `0.794 ms` (`0.775 cpu`) | `16,179 Mw/s` (`17.2 GB/s`) |
| **`[v11] JTQ-GAU5-V16`** | **`3.92M` (`2.562b`, `6.2x`)** | **`0.329 ms` (`0.325 cpu`)** | **`39,001 Mw/s` (`12.5 GB/s`)** |
| **`[v11] JTQ-GAU2-V16`** | **`3.25M` (`2.125b`, `7.5x`)** | **`0.348 ms` (`0.350 cpu`)** | **`36,932 Mw/s` (`9.8 GB/s`)** |

*Note on persistent 4T inside the container*: Due to 2-physical-core HT + futex scheduling overhead at `~0.3ms` dispatch granularity, 4T variance was noisy (`GAU5`: `0.301 ms` / `0.300 cpu` in Round 7a at `iters=200`, `0.568 ms` / `0.887 cpu` in Round 7b at `iters=800`; `GAU2`: `0.311–0.349 ms`). On lock-free `1T`, `JTQ-GAU5-V16` is strictly **1.20x faster than `JTQ2K-V16`**, **1.31x faster than `JTQ4K-V16`**, and **2.41x faster than `JTQ8K-V16`** with **16%–58% less CPU time**.

---

## Honest Boundary Conditions (Information-Theoretic Reality)
- The `<5% RelErr` (`26.11–27.34 dB`) breakthrough at `2.46–2.56 bpw` holds on **correlated Transformer activations** (`X2`: rank-128 subspace + `9x` channel outliers + tail noise), where CrossRHT + full-rank Hessian GPTQ/CD exploit activation covariance to cancel quantization error in the null/low-energy subspace.
- On **dense i.i.d. weights paired with full-rank white-noise activations (`H = I`)**, Shannon's Gaussian rate-distortion bound (`D >= 2^(-2R)`) sets an unbreakable mathematical floor: `<5%` (`>26.02 dB`) requires `R >= 4.32 bits` regardless of transform or codebook.
- All production builds and tests (`make -C native/jquant clean all test streamtest v8bench` and `make -C native all test`) pass with `0` failures.
