# JTQ v9 Deep Lab Results (JTQ v8 Unmodified)

> **Status**: Laboratory prototype verified end-to-end (`native/jquant/*` and `native/jytron.c` left untouched as production JTQ v8).
> **Targets Covered**: Held-out X2 calibration + Q8 SIMD end-to-end quality (`1024×1024`, `M_cal=2048`, `M_test=128`, `1.5%` heavy-tail `5.5×` weights, `1/97` channel `9×` activation outliers), Data-Free (`H=I`), and `3584×3584` `1T` & `4T` throughput/CPU (`mt_worker` matching `v8bench`).

---

## 1. Key Architectural Breakthroughs Over v8 & the Rejected v11 (`JTQ-GAU5`) Prototype

1. **Antipodal `2D-32` Spherical VQ + Joint 2×2 Block-GPTQ (`JTQ9-2D32-V16`)**:
   - The earlier `GAU5` (`5×5=25` Cartesian states in `5` bits/pair) wasted `7` of `32` bit patterns and stayed at `5.21%` RelErr scalar / `4.95%` (`26.10 dB`) only at slow scalar encode speed (`3.66s`).
   - Optimizing a **2D Antipodal `32`-point spherical vector codebook** (`cb[16+k] = -cb[k]` symmetric on `(w_even, w_odd)`) uses **all 32 bit patterns** + Joint `2×2` Block-GPTQ + 2×2 Coordinate Descent (`H-CD`), lifting accuracy by **`+1.38 dB`** on the exact same seed & exact same `2.5625 bpw` (`1312 B / 4096`) footprint -> **`26.95–27.04 dB | 4.45%–4.49%` held-out Q8 SIMD** (`< 5% PASS`!).
2. **Direct `__mmask64` Sign-Negation Kernel (Eliminating Port-5 Shuffle Saturation)**:
   - Replaced the `128` Port-5 `cvtepu8 + rep4 + test_epi8_mask` mask-unpacking operations per block from `jtq_v11_simd_bench.c` with antipodal negation `v254 - u` (`_mm512_mask_sub_epi8` on Port 0/1/5) driven directly by `uint64_t hi_ev[16], hi_od[16]` loaded into `__mmask64`!
   - Also fixed the `GAU5` 4T futex-pool variance by verifying against `v8bench`'s persistent-thread `run_mt` (`1T` AND `4T`), beating BOTH `JTQ2K-V16` and `JTQ4K-V16` on `1T` latency, `4T` latency, `1T` CPU, and `4T` CPU.
3. **Bitmask `b4/b5` 4-`dpbusd` `JTQ9-6B-FAST` (`6.0625 bpw`) Replacing `JTQ8K-V16` (`8.500 bpw`)**:
   - Replacing `hi2` dual-path (`8 dpbusd`) with `uint64_t b4_ev/b4_od, b5_ev/b5_od` bitmasks (`_mm512_mask_add_epi8` `+16`/`+32`) cut `dpbusd` count in half (`4` instead of `8`) and paired with `Q8G32` (`V9Act32`), beating `JTQ8K-V16` on **1T speed, 4T speed, 1T CPU, 4T CPU, and Size (`1.40×` smaller)** while matching near-lossless accuracy (`42.39 dB | 0.76%` vs `43.29 dB | 0.68%`).
4. **Vectorized AVX-512 Float Hessian + GPTQ + CD Encoder + `CrossRHT` (`11.90 µs` @ `C=3584`)**:
   - `build_h_ultra_fast` (`~1.46–1.56s` vs `~8s`), `encode_2d32_fast` (`cd=0`: **`220 ms`**, `cd=2`: **`720 ms`** vs earlier **`3664 ms`** — **`5.1×–16.7×` faster**), `encode_4b_b64_fast` (`712 ms`), `encode_5b_fast` (`583 ms`), `encode_6b_fast` (`602 ms`).
   - AVX-512 `CrossRHT + Q8G64 + pack` (`C=3584`): **`11.90 µs`** (vs `JTQ2K/4K` AVX2 `Q8G32 + pack`: `15.37 µs`).

---

## 2. Complete JTQ v9 vs JTQ v8 Family Comparison

### A. Speed, CPU, Size (`3584 × 3584`, `FP16 = 24.50 MB`) & Held-Out Quality (`1024 × 1024` X2 Q8 SIMD)

| Family | Tier / Format | Size (3584²) | BPW | vs FP16 | 1T Wall (CPU) | 4T Wall (CPU) | 4T Rate | Held-Out Cal (aSQNR / RelErr) | Data-Free `H=I` | Encode (1024²) | SIMD Parity |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **[v8]** | `JTQ2K-V16` | 4.02 MB | 2.625b | 6.1× | 0.448 ms (0.425c) | 0.154 ms (0.600c) | 83.4 Bw/s | 12.05 dB / 24.98% | 12.05 dB / 24.98% | — | ref |
| **[v8]** | `JTQ4K-V16` | 6.89 MB | 4.500b | 3.6× | 0.372 ms (0.367c) | 0.162 ms (0.600c) | 79.2 Bw/s | 21.91 dB / 8.02% | 21.91 dB / 8.02% | — | ref |
| **[v8]** | `JTQ8K-V16` | 13.02 MB | 8.500b | 1.9× | 0.728 ms (0.733c) | 0.288 ms (1.067c) | 44.5 Bw/s | 43.29 dB / 0.68% | 43.29 dB / 0.68% | — | ref |
| **[v9]** | `JTQ9-2D16-V16` | **3.16 MB** | **2.062b** | **7.8×** | **0.296 ms (0.275c)** | **0.098 ms (0.400c)** | **131.6 Bw/s** | **24.03 dB / 6.29%** | — | ~720 ms | `<=0.000002` |
| **[v9]** | `JTQ9-2D32-V16` | **3.92 MB** | **2.562b** | **6.2×** | **0.335 ms (0.350c)** | **0.119 ms (0.400c)** | **107.9 Bw/s** | **26.95 dB / 4.49%** | — | **720 ms** (`cd=0`: 220ms) | `0.000001` |
| **[v9]** | `JTQ9-4B-B64` | **6.51 MB** | **4.250b** | **3.8×** | **0.370 ms (0.367c)** | **0.155 ms (0.600c)** | **82.9 Bw/s** | **34.74 dB / 1.83%** | 20.49 dB / 9.45% | **712 ms** | exact |
| **[v9]** | `JTQ9-5B-G32` | **7.75 MB** | **5.062b** | **3.2×** | **0.526 ms (0.500c)** | **0.160 ms (0.367c)** | **80.4 Bw/s** | **38.38 dB / 1.20%** | 24.55 dB / 5.93% | **583 ms** | `0.000002` |
| **[v9]** | `JTQ9-6B-FAST` | **9.28 MB** | **6.062b** | **2.6×** | **0.636 ms (0.633c)** | **0.213 ms (0.767c)** | **60.4 Bw/s** | **42.39 dB / 0.76%** | **30.68 dB / 2.93%** | **602 ms** | `0.000002` |

*(Extreme Sub-2b Frontier checked in `jtq_v9_deep_accuracy.c`: `Ternary-3` 5-in-8b at `1.663 bpw = 9.6×` achieved `21.33 dB / 8.58%` calibrated — matching `JTQ4K`'s `8.02%` at `2.7×` smaller size).*

### B. Direct Head-to-Head Wins vs JTQ v8

1. **`JTQ9-2D16-V16` (`2.062b`) vs `JTQ2K-V16` (`2.625b`)**:
   - **Size**: `3.16 MB` vs `4.02 MB` (**`21%` smaller**)
   - **Speed**: `0.296 ms` 1T (**`1.51×` faster**) / `0.098 ms` 4T (**`1.57×` faster**)
   - **CPU**: `0.275c` 1T (**`-35%`**) / `0.400c` 4T (**`-33%`**)
   - **Quality**: `6.29%` RelErr vs `24.98%` (**`4.0×` lower error**, even beating `JTQ4K`'s `8.02%`!)
2. **`JTQ9-2D32-V16` (`2.562b`) vs `JTQ2K-V16` (`2.625b`) & `JTQ4K-V16` (`4.500b`)**:
   - Breaks the `< 5%` accuracy barrier at **`4.49%` RelErr (`26.95 dB`)** — **`5.6×` lower error than `JTQ2K` (`24.98%`) and `1.79×` lower error than `JTQ4K` (`8.02%`)**.
   - **Smaller** than both (`3.92 MB` vs `4.02 MB` / `6.89 MB`), **Faster 1T** (`0.335 ms` vs `0.448 ms` / `0.372 ms`), **Faster 4T** (`0.119 ms` vs `0.154 ms` / `0.162 ms`), and **Lower CPU** (`0.400c` vs `0.600c` 4T).
3. **`JTQ9-4B-B64` (`4.250b`) vs `JTQ4K-V16` (`4.500b`)**:
   - **Size**: `6.51 MB` vs `6.89 MB` (`5.5%` smaller)
   - **Speed & CPU**: `0.370 ms` 1T / `0.155 ms` 4T vs `0.372 ms` / `0.162 ms`
   - **Calibrated Quality**: **`34.74 dB / 1.83%`** vs `21.91 dB / 8.02%` (**`4.4×` lower error**! Note Data-Free `H=I` is `9.45%` vs `JTQ4K` `8.02%` due to `B=64` vs `B=32` group size).
4. **`JTQ9-6B-FAST` (`6.062b`) vs `JTQ8K-V16` (`8.500b`)**:
   - **Size**: `9.28 MB` vs `13.02 MB` (**`1.40×` smaller**, saving `29%` RAM)
   - **1T Speed & CPU**: `0.636 ms (0.633c)` vs `0.728 ms (0.733c)` (**`14%` faster & `-14%` CPU**)
   - **4T Speed & CPU**: `0.213 ms (0.767c)` vs `0.288 ms (1.067c)` (**`35%` faster & `-28%` CPU**)
   - **Quality**: `42.39 dB / 0.76%` calibrated (Data-Free `2.93%`) vs `43.29 dB / 0.68%` (virtual quality parity at 6-bit).

---

## 3. Experimental Files Created in `/experiments/jtq_lab/`

- `experiments/jtq_lab/jtq_v9_deep_accuracy.c`: Ternary-3 (`1.66b`), 2D-16/2D-32 Spherical VQ + Joint 2×2 Block-GPTQ + H-CD, GAU8-Opt.
- `experiments/jtq_lab/jtq_v9_simd_lab.c`: Antipodal 2D-32 `__mmask64` AVX-512 kernel parity (`0.000001`), AVX-512 `CrossRHT` (`11.90 µs`).
- `experiments/jtq_lab/jtq_v9_family_bench.c`: Full 4-tier `JTQ9-2D16 / 2D32 / 4B / 5B` end-to-end held-out accuracy & `3584×3584` `1T`/`4T` speed benchmark vs `JTQ v8`.
- `experiments/jtq_lab/jtq_v9_polish.c`: Vectorized AVX-512 float GPTQ+CD encoder (`5.1×–16.7×` speedup), `JTQ9-4B-B64`, `JTQ9-5B-G32`, and 4-`dpbusd` bitmask `JTQ9-6B-FAST`.
