# Jytron (v20 Unified `.jyt` + Legacy `.jy`)

**Jytron** unifies Jytron's capability-sealed streaming syntax (`.jyt`) and zero-libc W^X compiler with the standalone C11 **Jytron** runtime and legacy `.jy` compiler. Jytron does not continue as a separate language. See [`SPEC.md`](SPEC.md) for the v20 specification.

One unified command (**`./install.sh`**) builds and installs with **zero Python dependency** (verified in a clean environment with a failing decoy `python3`/`python` on `PATH`):
- **`jytronc`** (`jytronc 20.0.0`): unified dispatcher — routes `.jyt`/`.ktp` to **`jytron-jyt`** and legacy `.jy` / `-c` to **`jytron`**.
- **`jytron-jyt`**: zero-libc W^X streaming compiler for `.jyt`/`.ktp` (`arm64`, `x86_64`, `wasm32`, `wgsl`, `macho-arm64`, `spirv`), featuring `-> ekran` (or `-> @1`), default-OFF file/network capabilities (`--allow-file`, `--allow-out-file`, `--allow-net`, `--require-sha`), strict runtime bounds (`rc=2`, opt-out `--clamp-bounds`), float `±0.0` div0 traps (`rc=5`), and ported v19 NEON `SDOT.4s` / batched `lin_p8_g64` kernels (`jytron/jytron_v19_sdot.h`).
- **`jytron`**: legacy standalone C11 runtime/VM + embedded AOT compiler (`jytron-pack-b/jyc2.py` and legacy `.jy` programs remain preserved unchanged until `.jyt` matches all legacy workloads and speed).
- **`jytron-fmt`, `jytron-lsp`, `jytron-pkg`**: companion zero-libc C11 tools (core `2.2.0`).

### Zero-Python Model Manager (`jytron` v2.2.0)

```bash
jytron run qwen                              # Auto-download from Hugging Face, auto-profile RAM/threads/KV, open chat
jytron ask qwen "What is the capital of France?"
jytron pull hf://owner/repo/model.gguf       # HTTP 206 resume + GGUF v2/v3 + SHA-256 verification
jytron models                                # Catalog, cache & RAM fit
jytron rm qwen:0.5b
```

No per-architecture or quantization wizard is needed: one unified ARM64 engine (auto-built and cached at `~/.cache/jytron/bin/jytron_llm.elf`) handles `F32/F16/Q8_0/Q4_0/Q4_1/Q5_0/Q5_1/Q3_K/Q4_K/Q5_K/Q6_K/IQ4_XS/IQ4_NL/IQ3_XXS` plus custom `JTQ2` (`GGML_TYPE_JTQ2 = 100`), MoE (`OLMoE` Tulu template), runtime `AT_HWCAP_ASIMDDP` (`SDOT.4s` vs ARMv8.0 fallback), NEON-transposed `_4row` kernels (`q4_k`/`q5_0`/`q6_k`/`q4_0`/`q3_k`/`iq4_nl`/`q5_k`), and automatic `< 512 KiB -> 1T` dispatch.

### `JTQ2` Zero-Copy Quantization Toolkit (`v2.3.0`)

`native/jquant/` ships the standalone C99 `JTQ2` encoder/CLI (`jquant`), multi-threaded GGUF v2/v3 converter (`gguf2jtq2`), and benchmark exporter (`jtq2_export_bench`):
- Presets `j1.5..j6` (`1.38..6.21 bpw`) using 4-row dual-bitstream `tANS` (`TL=11`), FP16 LS-refit row scales, inline pair+FP16 escapes, optional diagonal importance (`--dimp`), and zero-copy mmap layout with 16 B tail guard (`GGML_TYPE_JTQ2 = 100`).
- `gguf2jtq2 in.gguf out.gguf --preset j2 --threads 8 [--quant-embd] [--dimp imp.f32]` converts `F32/F16/Q4_0/Q4_1/Q5_0/Q5_1/Q8_0/Q3_K/Q4_K/Q5_K/Q6_K/IQ4_NL/IQ4_XS` tensors while preserving metadata, tokenizer, norms, and biases.
- Supported natively in both the C11 VM (`jtq2_matvec_mmap`) and zero-libc AArch64 ELF64 compiler (`mv_mode = 31`); see [`native/jquant/README.md`](native/jquant/README.md) for measured SQNR, parity, and pending real-device benchmarks. GGML `Q2_K` (tensor type 10) is removed and is explicitly rejected by the VM, AOT compiler, selfhost compiler, and converters; `gemm_mmap`/`qkv_mmap` return `0` for it without writing output, while converters exit nonzero. It is never aliased to another format.

### Jytron v20 Quick Start (`.jyt`)

```bash
./install.sh                                          # Zero-Python install into ~/.local/bin
jytronc --version                                     # jytronc 20.0.0 (...)
jytronc app.jyt -o app --target arm64                 # Strict default-OFF caps & bounds checks
jytronc net_app.jyt -o net_app --allow-net            # Explicit CLI grant for network
jytronc io_app.jyt -o io_app --allow-file --require-sha  # Explicit read + mandatory SHA-256
jytronc examples/hello.jy -o hello                    # Legacy .jy preserved unchanged
```

Example (`.jyt`):

```text
[cap: ekran 64B]
"merhaba jytron v20\n" -> ekran
s: s4 = +5
s ?
  + : "pozitif\n" -> ekran
  0 : "notr\n" -> ekran
  - : "negatif\n" -> ekran
```

Release checks:
```bash
python3 tests_v20/run_v20_suite.py   # 10 pos + 18 neg + 9 sec/dispatch = 37/37
python3 tests/test_jytron_stream.py -v # Full cross-backend streaming suite = 9/9
```

---

## Legacy Jytron Overview (`.jy`, preserved unchanged)

**Jytron** (legacy `.jy`) is a standalone, English-only programming language and runtime written in pure C11 — with **zero Python runtime dependencies** and an integrated **zero-libc ARM64 Linux ELF64 ahead-of-time compiler** (`jytronc file.jy` through the unified dispatcher, or `jytron build`).

The legacy native runtime provides both:
- **`jytron`**: Interactive REPL, bytecode VM, binary I/O with SHA-256 verification, and built-in Transformer inference ops (`embed8`, `rmsnorm`, `quant8`, `lin8`, `rope`, `kv_write`, `gqa`, `silu_mul`, `softmax`, `topk_f`, `argmax_f`).
- **`jytronc file.jy`** (or **`jytron build`**): the unified dispatcher routes to the legacy pure-C11 AOT compiler, which emits tiny, standalone, W^X, zero-libc ARM64 Linux ELF64 executables directly from `.jy` source.

## Install

### Option 1: Standalone Installer (Zero Python)

```bash
./install.sh
# or:
make -C native && make -C native install
```

Compiles the legacy `native/jytron.c` runtime/AOT compiler, the unified `native/jytronc_dispatch.c` dispatcher, and the `jytron/jytron_jyt.c` streaming compiler. The installer places `jytron`, `jytronc`, and `jytron-jyt` in `~/.local/bin`; `jytronc` is a dispatcher, not a symlink.

### Option 2: `pip install Jytron`

```bash
pip install Jytron
```

The PyPI wheel bundles the native `jytron`, unified `jytronc`, and `jytron-jyt` binaries (no `libpython`, no bundled Python VM). The launchers replace the Python process via `os.execv`; the dispatcher resolves its sibling binaries from the package directory.

## Quick Start

```bash
jytron                                # Interactive REPL (type 'exit' or 'quit')
jytron -c 'print(40 + 2)'             # Inline execution
jytron examples/hello.jy              # Run a program
jytron --bytecode examples/hello.jy   # Inspect bytecode
jytron --metrics examples/hello.jy    # Emit JSON kernel metrics to stderr

jytronc examples/hello.jy -o hello    # Compile to standalone ARM64 Linux ELF64
jytron build examples/hello.jy -o hi  # Equivalent subcommand
```

Example (`examples/functions.jy`):

```jytron
fn fact(n)
  if n <= 1
    return 1
  end
  return n * fact(n - 1)
end

print(fact(6))
```

A top-level `return <expr>` exits the program with the integer value of `expr` masked to 8 bits; reaching the end without a top-level return exits with status 0. Function returns keep their existing value semantics.

## Self-Hosting Compiler (Zero Python, Zero C11, Zero Libc)

`selfhost/jytronc.jy` implements the Jytron compiler in pure Jytron targeting standalone, strict W^X, zero-libc ARM64 Linux ELF64 executables (`PF_R|PF_X` + `PF_R` static `PT_LOAD` segments only; no `PT_INTERP`, no `PT_DYNAMIC`).

Verify the fixed-point bootstrap (`Stage 0 -> Stage 1 -> Stage 2 == Stage 3`) and pure-Jytron Phase 1-3 libraries with:

```bash
python3 tests/bootstrap_selfhost.py --dir /tmp/jy_boot --phase all
python3 tests/test_selfhost_phases.py --selfhost-elf /tmp/jy_boot/stage2.elf
```

## Language Summary (Jytron 2.0)

- **Control flow:** `if` / `else` / `end`, `while` / `end`, `fn` / `return` / `end`
- **Operators:** `+`, `-`, `*`, `/`, `%`, `<<`, `>>` (logical unsigned right shift), `&`, `^`, `|`, `<`, `<=`, `>`, `>=`, `==`, `!=`
- **Literals:** decimal integers/floats, `0x` hexadecimal, `'c'` char literals with escapes, strings with escapes
- **Output & integrity:** `print(...)`, `putb(byte)`, `load("file", "<sha256>", buf1, ...)`
- **Typed arrays:** `array` (i64), `f32`, `pack8` (u8, size multiple of 16), `int8` (i8), `half` (f16), `pack` (4-bit signed `-7..+7`, default `0`)
- **Core built-ins:** `sum`, `dot`, `len`, `int`, `float`
- **Systems, bit & streaming I/O:** `argc`, `argv`, `include "rel.jy"`, `arena_alloc`/`arena_cap`/`arena_mark`/`arena_reset`/`arena_{u8,i64}_{read,write}` (dynamic `SYS_mmap` arena), `read_file`, `write_file`, `execve`, `chmod_exec`, `file_open`, `file_read_at` (`pread64`), `file_size`, `file_close`, `buf_copy`, `buf_fill`, `buf_eq`, `str_put`, `str_eq`, `f64_bits`, `bits_f64`, `dot_i8` (ARM64 NEON `SDOT.4s`), `dot_i8_mt` (POSIX `pthread` in VM, NEON `SDOT.4s` in AOT), `dot_i8_mt_rep` (fused single-barrier `LDAXR`/`STLXR` dynamic work-stealing loop across big.LITTLE cores), `nproc`, `clock_ns`, `read_bin`, `read_bin_sha`, `write_bin`, `u8_read`/`u8_write`, `u32_read`/`u32_write`, `u64_read`/`u64_write`
- **Process dispatch:** `execve(path_buf, argv_buf, path_len, argv_len)` accepts two `pack8` buffers. The path is length-delimited; `argv_buf` contains NUL-terminated argument strings and `argv_len` is its exact byte length. The environment is inherited. Successful execution replaces the process; failure returns negative `errno`.
- **Transformer ops (Stage 0 runtime):** `quality("lossless" | "fast")`, `embed8`, `rmsnorm`, `rmsnorm_e`, `quant8`, `lin8`, `rope`, `kv_write`, `gqa`, `silu_mul`, `softmax`, `add_f`, `topk_f`, `argmax_f`
- **Legacy packed kernels (Stage 0 runtime):** `dot4`, `matvec4`, `matvec4f`, `quant4f`, `out4f`, `layer4f`

## Pure-Jytron Runtime Libraries (`lib/`)

- `lib/sys_ram.jy` — IEEE-754 `f16`/`f32` decoders, `/proc/meminfo` RAM detection, CPU online count parser, resident/stream/MoE mode selector
- `lib/jq4k.jy` — `JQ4K` (4.500 bpw) `asym64` & `sym32` dequant and NEON `SDOT`-accelerated `matvec`
- `lib/stream_moe.jy` — `SYS_pread64` row-by-row `JQ4K` streaming matvec and RAM-budgeted MoE LRU expert cache
- `lib/gguf_bpe.jy` — `GGUF` v2/v3 parser (architecture metadata, RMSNorm epsilon, `QKV bias` and untied `lm_head` detection, truncated/bad-alignment rejection) and byte-level `BPE` encoder/decoder
- `lib/transformer_stream.jy` — Pure-Jytron `SYS_pread64` streaming GGUF v2/v3 runner (`F32`/`F16`/`Q5_0`/`Q8_0`/`Q4_K`/`Q6_K`, blockwise `Q8_0` NEON `SDOT.4s` fast-path via `ts_act_sc[512]`, NeoX RoPE, GQA + KV cache, SwiGLU, O(1)-RAM top-5 + online NLL, 128 KB window, `< 2.5 MB` static scratch). Verified end-to-end on real 8-core `aarch64` phone (`bq-uni-termux`, compiled by self-hosted `s4.elf` `84369bec...`): `SmolLM2-135M-Instruct-Q4_K_M` (`23.65 s/tok`), `SmolLM2-135M-Instruct-f16` (`38.69 s/tok`), `SmolLM2-360M-Instruct-Q8_0` (`57.89 s/tok` FP vs **`4.66–6.17 s/tok` / `0.162–0.215 tok/s`** blockwise `SDOT.4s`, **`9.4×–12.4×`** faster; live KV-cache decode: `"The capital of France, the country,"`).

## Testing

```bash
make -C native test
python3 -m unittest discover -s tests -v
```

When `jytron-pack-b/arac/arm64_emu.py` is available, `tests/run_arm64_emu.py` executes compiled ARM64 ELF64 binaries and verifies parity against the C11 VM (physical ARM64 Linux/Termux hosts can execute the generated binaries natively).

## Roadmap

- **Phase 0 (complete):** 100% English language/CLI/REPL, zero Python runtime or compiler dependencies, pure-C11 `jytronc` ARM64 ELF64 compiler.
- **Self-Hosting (complete, emulator-verified):** the current post-Q2_K-removal `selfhost/jytronc.jy` achieves byte-for-byte fixed-point bootstrap (`stage2.elf == stage3.elf`, 1,045,136 B, `sha256=e93e0886c3e7d3549b16c3825c2110ae293afbbae493286675528e29ea01ed40`, zero Python/C11/libc). Details are in [`SELFHOST_PORT_PLAN.md`](SELFHOST_PORT_PLAN.md).
- **Phase 1 (complete in `lib/`):** `JQ4K` (4.500 bpw `asym64`/`sym32`) codec + NEON `SDOT.4s` matvec and `/proc/meminfo` RAM detection.
- **Phase 2 (complete in `lib/`):** `pread64` row-by-row streaming matvec and MoE LRU expert cache.
- **Phase 3 (complete in `lib/`):** Pure-Jytron `GGUF` v2/v3 parser (`QKV bias`, untied `lm_head`) and `BPE` encoder/decoder.
- **Phase 4 (verified on 8-core `aarch64` phone `bq-uni-termux`):**
  - `dot_i8_mt_rep` fused single-barrier `LDAXR`/`STLXR` dynamic work-stealing pool + `SYS_exit_group(94)` + `SYS_sched_getaffinity(123)` `nproc()` + `clock_ns()` in `native/jytron.c`, `native/jytronc.h`, and `selfhost/jytronc.jy` (`S3 == S4` fixed point `320,101 B`, `sha256=a0c4f858...`; **`262K×1000` `T=8` `17.28 ms` / `15.17 GMAC/s` / `3.02×`** vs Wave 3 `149.67 ms`; **`4M×50` `T=8` `30.79 ms` / `6.81 GMAC/s` / `1.75×`**).
  - Pure-Jytron `SYS_pread64` streaming GGUF v2/v3 (`F32`/`F16`/`Q8_0`) runner `lib/transformer_stream.jy` verified on unmodified `SmolLM2-135M-Instruct-f16.gguf` (`270.9 MB`, Layer-0 FFN `736.80 ms`, `max_diff=7.96e-07`) and `SmolLM2-360M-Instruct-Q8_0.gguf` (`386.4 MB`, Layer-0 FFN `1241.13 ms`, `max_diff=8.49e-07`).
  - Packaging verified locally (`jytron-2.0.0-py3-none-linux_x86_64.whl`, `101,570 B`, `sha256=f6df07ad7599d79d22c16999b1ef9a557eb1c95777da0281bf1f8d530f4fb2fd`).
- **Wave 5 (verified on 8-core `aarch64` phone `bq-uni-termux`, zero Python/C11/libc):**
  - **5C (`include`, 1 MiB caps, dynamic `SYS_mmap` arena):** `S2 == S3 == S4` fixed point (`365,514 B`, `sha256=84369bec...`, `133.6–137.4 ms`), `340,026 B` source compiled in `62.0 ms`, diamond `include` (`93`), circular `include` rejection, `0 -> 1 -> 2 -> 4 MiB` dynamic arena (`W5C_PHONE_DONE=OK`), `ASan+UBSan` clean.
  - **5B (Full multi-layer GGUF v2/v3 LLM runner + blockwise `Q8_0` `SDOT.4s`):** All 6 quant types (`F32`/`F16`/`Q5_0`/`Q8_0`/`Q4_K`/`Q6_K`). Live end-to-end inference via self-hosted `s4.elf`: `SmolLM2-135M-Q4_K_M` (`23.65 s/tok`), `SmolLM2-135M-f16` (`38.69 s/tok`, `#1` & 4/5 top-5 match), `SmolLM2-360M-Q8_0` FP (`57.89 s/tok`) vs **blockwise `Q8_0` `SDOT.4s`** (**`6.17 s/tok` single-token / `4.66 s/tok` KV-cache decode, `9.39×–12.4×` faster**, live text `"The capital of France, the country,"`, `nll(" is")=1.9325`).
  - **5D (`jytron` extra targets + Wayland wire client):** `--target macho` (`16,640 B`, `LC_CODE_SIGNATURE` 4/4 SHA-256 pages, `runtime_verified=no`), `--target win64` (`2,048 B`, PE32+ `AMD64`, `KERNEL32.dll` IAT, `runtime_verified=no`), `--target spirv` (`340 B`, `runtime_verified=no`), `--target wgsl` (`816 B`), and zero-lib Linux Wayland `AF_UNIX`/`SCM_RIGHTS` client (`jytron-wayland`, verified via `tests/test_wayland_mock.py`).
  - **Tests & packaging:** `python3 -W default -m unittest discover -s tests -v` -> **`25/25 OK` (`16.963 s`)**; wheel `/tmp/jy_wheel5_final/jytron-2.0.0-py3-none-linux_x86_64.whl` (`105,708 B`, `sha256=72c4e4ba...`, `jytron 2.0.0`).
  - Out of environment (untested here): macOS Mach-O/`codesign` execution, Windows native PE execution, physical GPU Vulkan/SPIR-V/WebGPU execution, live Wayland/Android `ANativeWindow` display, battery/thermal telemetry (absent on sandboxed Termux), and live PyPI upload token.
- **Wave 6 ("Close All Real Gaps", verified on 8-core `aarch64` phone `bq-uni-termux`, zero Python/C11/libc):**
  - **Language, stdlib & CLI:** `elif`/`break`/`continue`, `check`/`fmt --check`/`test`/`--profile`, 6 pure-Jytron stdlib modules (`lib/std/{math,sort,str,hash,json,test}.jy`), `file_mmap_{open,close}`, and MT `mmap` matvec kernels (`q8_0_matvec_mmap`, `f16_matvec_mmap`, `q4_k_matvec_mmap`).
  - **Self-host fixed point & hardware MT parity (`9cfcb0d0`):** `S1 == S2 == S3 == S4` `439,356 B` (`sha256=2e3cdc49...`, `155.0–163.6 ms`); **`1T == 4T == 8T` bit-exact** `Q8_0`/`F16`/`Q4_K` parity (`W6_PHONE_BOOT_AND_PARITY=OK`).
  - **Real-phone `SmolLM2` AI inference (`w6_bench2.py`, `s4.elf` `2e3cdc49...`, `mmap_ok=1`):**
    - **`SmolLM2-135M-Instruct-f16` (`270.9 MB`):** `38.69 s` (W5B) -> `1,041.2 ms` (`1T`) -> `584.5 ms` (`4T`) -> **`547.8 ms/tok` (`8T`, `1.83 tok/s`, `70.6×` faster than W5B, exact `1T==4T==8T`)**.
    - **`SmolLM2-360M-Instruct-Q8_0` (`386.4 MB`, `SDOT.4s`):** `57.89 s` FP / `6.17 s` W5B `SDOT` -> **`688.0 ms/tok` (`1T`, `1.45 tok/s`, `84.1×` vs FP, `8.96×` vs W5B `SDOT`)** (`4T`: `727.0 ms`, `8T`: `1,346.5 ms`; per-matvec thread spawn/big.LITTLE stragglers favor `1T` until persistent pool reuse).
    - **`SmolLM2-360M-Instruct-Q8_0` KV-cache demo (`"The capital of France"` -> `", the country,"`):** `4.66 s/tok` (W5B) -> **`697.5 ms/tok` (`4T`, `1.434 tok/s`, `6.68×` vs W5B `SDOT` KV, `83.0×` vs FP)**.
    - **`SmolLM2-135M-Instruct-Q4_K_M` (`105.5 MB`):** `23.65 s` (W5B) -> **`19.31 s/tok` (`8T`, `1.22×`)** (only `down_proj` has `cols=1536` divisible by `256`; `d=576` projections hit the scalar `pread64` fallback).
  - **Jytron `--targets`, tests & wheel:** `jytronc --targets` emits honest JSON (`aarch64`/`x86_64`/`wasm32` `runtime_verified: true`; 5 other targets `false`); `ASan+UBSan` clean (`jytron_w6`, `jytron-jyt-asan`); **`30/30` unittest OK (`20.029 s`)**; wheel `/tmp/jy_wheel6_final/jytron-2.0.0-py3-none-linux_x86_64.whl` (`147,336 B`, `sha256=054f1e55...`, bundling `lib/` and `examples/`).
- **Wave 7 & Jytron v8 (verified on 8-core `aarch64` phone `bq-uni-termux`, zero Python/C11/libc):**
  - **Jytron W7 (`q5_0`/`q6_k_matvec_mmap` + persistent slab `jc_q8_0_row` `addv` + `chunk=64` + adaptive small-matrix gating):** `S2 == S3 == S4` fixed point **`459,868 B`** (`aa346b11...`, `S1->S2` `177.40 ms`, `S2->S3` `164.58 ms`, `S3->S4` `161.66 ms`, strict W^X `flags=5`/`4`, job `8901e532`). `q5_0`/`q6_k` use zero-copy scalar-float `mmap` (not `SDOT.4s`), eliminating the `pread64` fallback.
  - **Phone `SmolLM2` timings (`a982d771`, exact parity `1T==2T==4T==8T`):**
    - **`SmolLM2-135M-Instruct-Q4_K_M` (`8T`):** `19.31 s` (W6) -> **`5,183.78 ms/tok` (`0.1929 tok/s`, `3.73×` vs W6, `4.56×` vs W5B `23.65 s`)** (`1T`: `5,842.27 ms`, `2T`: `5,521.48 ms`, `4T`: `5,383.02 ms`).
    - **`SmolLM2-360M-Instruct-Q8_0` (`4T` / `8T`, `SDOT.4s`):** **`662.26 ms/tok` (`4T`, `1.5100 tok/s`, `87.4×` vs FP, `9.31×` vs W5B `SDOT`)** and **`699.34 ms/tok` (`8T`, `1.93×` vs W6 `8T 1,346.5 ms`)** (`2T`: `710.07 ms`, `1T`: `1,343.99 ms` — note `1T` regressed vs W6 `688.0 ms`, cause uninvestigated).
    - **`kv_360m 4T`:** prefill `2,756.21 ms` (vs W6 `2,899.6 ms`), decode3 `2,148.29 ms` (**`716.10 ms/tok`**, `1.3965 tok/s`, `', the country,'`).
    - **`SmolLM2-135M-Instruct-f16` (`8T`):** **`595.01 ms/tok` (`1.6806 tok/s`, vs W6 `547.8 ms`)** (`1T`: `1,280.86 ms` vs W6 `1,041.2 ms`, cause uninvestigated).
  - **Jytron v8 dynamic `RO_BASE` (`jytron/selfhost/jytron_jyt_self.ktp`, `116,153 B`, `238c5293...`, Jytron-Core subset, job `a1f6a3dc`):** fixed `lxi` loop cap `131072 -> 262144` (previously truncated the trailing `out[0..]` dump on full self-compile); **`S2 == S3` `233,511 B`** (`d69fd578...`, `PH0 flags=5` `0x39000`, `PH1 flags=4` `0x27`, `S1->S2` `149.40 ms`, `S2->S3` `263.87 ms`, `-10.9%` vs v7, `-77.7%` vs v5); child ELFs shrank **`63.6×–63.9×`** vs v7 (`HELLO`: `4,119 B` / `4.16 ms`, `CALC`: `4,108 B` / `3.99 ms` `[42]`, `COND_BRK`: `4,106 B` / `5.95 ms` `[28, 30]`).
  - **Local tests:** `ASan+UBSan` clean (`/tmp/jytron_w7_asan`, `jytron/jytron-jyt-asan`); `unittest discover -s tests -v` **`31/31 OK`**.

## Jytron Language (`jytron/`, v2.2.0)

This repository also contains **Jytron** (`.ktp`), a standalone zero-libc compiled language built on `native/jyasm.h` and `native/sha256.h` with progressive capability seals (`[cap: ...]`), `seccomp-bpf`/`Landlock` sandboxing, embedded RFC 2083 PNG/WAV/CRC-32, HTTP/1.1 TCP server/client, tagged-union `shape` types with exhaustive matching, zero-libc `find_byte()`/`json_int()`, v2.2.0 companion tools (`jytron-lsp`, `jytron-fmt`, `jytron-pkg`), zero-lib Linux Wayland client (`jytron-wayland`), and 8 targets (`aarch64`, `x86_64`, `wasm32`/`web` v2.1.0 parity with zero JS imports, `wgsl`, plus structurally validated `macho`, `win64`, and `spirv` with `runtime_verified=no`).

| Benchmark (`N=262,144 × 1,000`, `acc=4631209000`) | v2.0.0 | **v2.1.0 (Wave 1)** | Speedup |
|---|---|---|---|
| Phone `aarch64` `sdot_1t` | `46.81 ms` (`5.60 GMAC/s`) | **`43.55 ms` (`6.02 GMAC/s`)** | `1.07×` |
| Phone `aarch64` `sdot_4t` unfused | `110.68 ms` (`2.37 GMAC/s`) | **`36.76 ms` (`7.13 GMAC/s`)** | **`3.01×`** |
| Phone `aarch64` `sdot_4t` fused | `110.68 ms` (`2.37 GMAC/s`) | **`18.15 ms` (`14.44 GMAC/s`)** | **`6.10×`** (`2.40×` vs `1t`) |
| Phone `aarch64` `sdot_8t` fused | `125.85 ms` (`2.08 GMAC/s`) | **`11.45 ms` (`22.89 GMAC/s`)** | **`10.99×`** (`3.80×` vs `1t`) |
| `x86_64` (2 vCPU AVX2) `x64_2t` unfused | `5.70 ms` (`46.03 GMAC/s`) | **`5.21 ms` (`50.33 GMAC/s`)** | `1.09×` |
| `x86_64` (2 vCPU AVX2) `x64_2t` fused | `5.70 ms` (`46.03 GMAC/s`) | **`4.34 ms` (`60.42 GMAC/s`)** | **`1.31×`** (`1.91×` vs `1t`) |

See `LANG_SPEC.md`, `LANG_ARCH.md`, `TODO.md`, and `PROGRESS.md` for full specs, honest platform limits (macOS/Windows/physical GPU runtime untested), and verification logs.
