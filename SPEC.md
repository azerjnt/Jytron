# Jytron v20 Language Specification (`.jyt` Unified Streaming Core + Legacy `.jy` Compatibility)

> Version: `jytronc 20.0.0` (core toolchain `2.2.0`) · Status: Unified release (2026-12-23)

Jytron v20 unifies Jytron's capability-sealed streaming syntax (`.jyt`) and zero-libc W^X compiler into **Jytron**. Jytron no longer continues as a separate language. Legacy `.jy` programs and `jytron-pack-b/jyc2.py` remain preserved unchanged for backwards compatibility until `.jyt` reaches parity across all legacy workloads.

## 1. File Extensions & Unified Driver (`jytronc`)

| Extension / Flag | Target Compiler | Purpose |
|---|---|---|
| `.jyt` (and `.ktp`) | `jytron-jyt` | Unified v20 streaming, capability-sealed, zero-libc native compiler (`arm64`, `x86_64`, `wasm32`, `wgsl`, `macho-arm64`, `spirv`, etc.) |
| `.jy` or `-c` | `jytron` | Legacy Jytron C11 VM / AOT compiler (preserved unchanged) |

`install.sh` builds and installs `jytron` (legacy runtime/AOT), `jytron-jyt` (streaming extra targets), the `jytronc` unified dispatcher, and `jytron-fmt`, `jytron-lsp`, `jytron-pkg` with **zero Python dependency** (verified in a clean environment with a failing decoy `python3`/`python` on `PATH`).

## 2. Core Syntax (`.jyt`)

- **Dataflow output:** `expr -> ekran` (canonical alias) or `expr -> @1` (stdout), `expr -> @2` (stderr). `print(...)` and `if`/`else` are rejected at compile time.
- **Exhaustive 3-pole decision:** `x ?` with mandatory `+ :`, `0 :`, and `- :` arms (lowers to branchless `CSEL` on AArch64).
- **Symmetric 4-bit type:** `s4` ∈ `[-7..+7]` (`0x8` / `-8` rejected statically and at runtime with exit code `6`).
- **Explicit state & bounded loops:** `state s: i64 = 0`, `expr -> s`, `0..N | i ->`.
- **Bounded recursion:** `rule f(n: 0..MAX) -> T`.
- **Buffers & SoA tables:** `bytes[N]`, `canvas[W, H]`, `audio[N]`, `table[N] { col: T }`, `shape` tagged unions.
- **Byte-order & streaming I/O:** `(idx, val) -> buf`, `buf[idx]`, `b_get32(buf, off)`, `b_set32(buf, off, val)`, `buf.pread(path, off, len)`, `buf[0..len] -> @file(path)`.

## 3. Ported v19 Integer-Dot & Batched Linear Kernels (`jytron/jytron_v19_sdot.h`)

Zero-libc AArch64 NEON `SDOT.4s` kernels with runtime `AT_HWCAP_ASIMDDP` detection and overflow-safe ARMv8.0 `SMULL`/`SADDLP` fallback:

- `sdot_i8(a, b, n) -> i64`: signed `int8 × int8` dot product (`n` positive multiple of 16, compile-time bounds checked).
- `quant_g64(x, xq, xsc, n, B)`: per-group-64 `f32 -> int8` quantization (`n >= 64` multiple of 64, `B` in `1..8`).
- `lin_p8_g64(w, ws, xq, xsc, y, R, K, B, mode)`: batched `int8` linear kernel (`ws` packed IEEE-754 `f16`):
  - `mode = 0`: `s64` (per-group-64 `f16` `w_sc` × `f32` `x_sc`)
  - `mode = 1`: `row_g64` (per-row `f16` `w_sc` × per-group-64 `f32` `x_sc`)
  - `mode = 2`: `row_opt` — `B=1 K=576` (`pin16`, `ldnp_q`), `B=3 R%4=0` (`4r×3t`), `B=4 R%4=0` (`4r×4t`), `B=8 R%2=0` (`2r×8t`), plus safe generic fallback.

## 4. Security Model (Default-OFF Capabilities & Strict Runtime Traps)

1. **File & network access are DENIED by default.** Declaring `[cap: file(...)]`, `[cap: out_file(...)]`, `[cap: net(...)]`, `pread`, `http_get`, `serve`, or `@file(...)` fails at compile time unless explicitly granted on the CLI:
   - `--allow-file` (read access)
   - `--allow-out-file` (write access)
   - `--allow-net` (TCP/HTTP client/server access)
   - `--require-sha` (rejects `file(...)` capabilities missing `sha256:"..."`)
2. **Path traversal protection:** empty paths and paths containing `..` are rejected at compile time.
3. **Strict runtime bounds checking (default ON):** out-of-range reads/writes on `bytes`, `table`, `b_get32`, `b_set32`, `pread`, and `dump` trap with exit code **`2`**. Pass `--clamp-bounds` only to opt into legacy clamping.
4. **Strict division-by-zero checks:** integer `/`, `%` and IEEE-754 float `/` (`+0.0` and `-0.0` on both AArch64 and x86-64) trap with exit code **`5`**.
5. **Runtime FIPS 180-4 SHA-256 verification:** files declared with `sha256:"..."` are re-hashed at startup; mismatch exits **`7`**.
6. **Memory safety:** emitted ELF64 binaries enforce strict W^X (`PT_LOAD` `R+X` and `R+W` never simultaneous).

## 5. Exit Codes

| Code | Meaning |
|---|---|
| `0` | Success |
| `2` | Out-of-bounds access (`.err_oob`) |
| `4` | File/network I/O error (`.err_file`) |
| `5` | Integer or float (`±0.0`) division by zero (`.err_div0`) |
| `6` | Forbidden `s4` nibble `0x8` / `-8` (`.err_s4`) |
| `7` | Runtime SHA-256 verification mismatch (`.err_sha`) |
| `8` | Bounded `rule` range violation (`.err_range`) |
| `9` | Invalid/empty `@0`/`@in` stdin integer (`.err_stdin`) |

## 6. Release Gate & Test Suites

- `tests_v20/run_v20_suite.py`: 10 positive `.jyt` tests + 18 negative `.jyt` tests (13 runtime + 5 compile-time) + 9 security/dispatch tests (`37/37`).
- `tests/test_jytron_stream.py`: full streaming cross-backend test suite (`arm64`, `x86_64`, `wasm32`, `wgsl`, `spirv`, PNG/HTTP/SHA256/pool, `9/9`).
- `manifests/claude_work_phone.sha256`: 410 phone `claude_work/` artifacts (`28,934,508 B`).
- Self-hosting fixed point (`S2 == S3`): `selfhost/jytronc_self.jyt` (copy of `jytron/selfhost/jytron_jyt_self.ktp`, `sha256=238c5293...`) and `selfhost/jytronc.jy` (`515,568 B`, `c2d4115d...`).

For legacy `.jy` internals see `LANG_ARCH.md`, `LANG_SPEC.md`, and `jytron-pack-b/SPEC.md` (read-only).
