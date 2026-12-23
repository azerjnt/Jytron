# Jytron v19 Progress (Measured A75 vs Emulator vs Analytic Estimate)

## Status (4/4 Closeout Items Complete on Real Cortex-A75 `bq-uni-termux`, `T=1 CPU 7`)
- **Phone sync:** `/home/bridgeuser/jytron/` synced with 16 files (`txz sha256=9c270c72...`, `arac/jy_llm_arm64_v18.py` excluded: phone `f114ba2c` vs Arena `a6739278`; `arac/test.sh` matched `5652fbc3`). Fixed `verify_lexer.py:48` (`.strip()`).
- **MoE SHA-once cached:** `dosya_oku_sha` verified once per expert (`dizi e_sha_ok[8]`), `neg_dosya_oku_sha`/`neg_moe_cached_bad` `rc=6`, `cold_loads=8`, `warm_reloads=0`, VM==ELF==Cached `max_d=0.0`.
- **Self-hosting:** `lexer_v1.jy` (`12,996 B`) + `parser_v1.jy` (`32,972 B`, `dizi st[8]`), ranked missing features in `selfhost/README.md` (`str`, `list`, `dict`+`global`, allocator, `argv`/import, extras).

## Verification Suite (`[emu]` vs Real Cortex-A75)
| Check | `[emu]` (`x86-64`) | Real A75 (`bq-uni-termux`, `T=1 CPU 7`) |
|---|---|---|
| `arac/test.sh --vm` | `10/10 \| 18/18 \| 27/28` (`t25`: no `numpy`) | **`10/10 \| 18/18 \| 28/28` (`kaldi: 0`)** |
| `verify_kayipsiz_parity.py` | **`14/14` `max_d=0.0`, `SHA-256 MATCH`** | **`14/14` `max_d=0.0`, `SHA-256 MATCH`** (0 stderr) |
| `selfhost/verify_lexer.py` | **`7/7` `.jytok` `SHA-256 MATCH`** | **`7/7` `.jytok` `SHA-256 MATCH`** (`12,996 B`) |
| `selfhost/verify_parser.py` | **`5/5` `.jybc` `SHA-256 MATCH`** | **`5/5` `.jybc` `SHA-256 MATCH`** (`32,972 B`) |

## Measured Real A75 — `ornek/smollm2_135m.jy` (`14,424 B` ELF, 0 stderr, `T=1 CPU 7`)
- `12×256` WikiText-2 (`n=1536` second-half; `pp64`/`tg32` on `v17_row.jp8`, 3-run median; `v18` base: `f16` `24.4359`, `Q4_K_M` `25.6506`/`45.26 ms`=`22.09 tok/s`):
  - `f16src_row` `"kayıpsız"`: PPL **`24.5772 ± 1.9533`** (`-0.0035` vs v18 `24.5807`, `+0.58%` vs f16; `ppl255=29.1461`) | `pp64=30.07 tok/s` | `tg32=32.87 ms` (**`30.42 tok/s`, `1.38×` vs Q4_K_M**).
  - `f16src_row` `"hızlı"`: PPL **`25.5258 ± 2.0367`** (`-0.0037` vs v18 `25.5295`, `+4.46%` vs f16; `ppl255=30.1634`) | `pp64=40.70 tok/s` | `tg32=24.19 ms` (**`41.34 tok/s`, `1.87×` vs Q4_K_M**).
  - `v17_row` `"kayıpsız"`: PPL **`25.8481 ± 2.0265`** (`-0.0038` vs v18 `25.8519`; `ppl255=30.8949`). Prior v18 `360M`: `Q8_0` `75.36 ms (13.27)` | `kayıpsız` `17.0448`/`76.73 ms (0.982×)` | `hızlı` `17.4028`/`60.57 ms (1.244×)`.

## MoE 8e/2a vs Param-Matched Dense (`196,608` FFN params — Real A75 vs `[emu]` vs Estimate)
| Metric | Analytic Estimate | `[emu]` insns (NOT cycles) | Real A75 (`500` iters, `T=1 CPU 7`) |
|---|---|---|---|
| Dense FFN (base) | `196,608 MAC`, `200,832 B` | `99,350` | **`61.45 us/tok`** (`1.00×`) |
| MoE compute only | `49,664 MAC` (`3.96×`), `50,960 B` (`3.94×`) | `36,538` (`2.72×`) | **`16.45 us/tok`** (**`3.74×`** `vs dense`) |
| MoE warm cached | — | `8c+8w`: `1,735,845` | **`17.83 us/tok`** (**`3.45×`** `vs dense`, **`28.77×`** `vs uncached`) |
| MoE uncached SHA | — | `137,425` (`0.72×`) | **`512.93 us/tok`** (`0.12×` `vs dense`) |
| Cold load+SHA (8e) | — | `cold1`: `317,842` | **`1553.92 us`** (`194.24 us/e`); 1st tok `421.46 us`; break-even **`35.6 tok`** |

## Kutup v2.1.0 — Wave 1 `futex` Barrier Fix & Wave 2 Feature Verification
- **Wave 1 (`parent_waiting` `[slot+0x50]` guard + 4× unrolled `SDOT.4s` + `STMT_LOOP` fusion into `.k_pool_dot_rep`/`.x_pool_dot_rep`, `N=262,144 × 1,000`, `acc=4631209000`):**
  - Real 8-core `aarch64` phone (`bq-uni-termux`, `run_w1.py`, `exit_code=0`): `sdot_1t` `46.81 ms -> 43.55 ms (6.02 GMAC/s)`, `sdot_2t` **`28.54 ms (9.19 GMAC/s, 1.53×)`**, `sdot_4t` unfused `110.68 ms -> 36.76 ms (7.13 GMAC/s, 3.01×)`, `sdot_4t` fused **`18.15 ms (14.44 GMAC/s, 6.10×)`**, `sdot_8t` fused **`11.45 ms (22.89 GMAC/s, 10.99× vs v2.0.0, 3.80× vs 1t)`**.
  - `x86_64` (2 vCPU AVX2, final `kutupc`): `x64_1t=8.30 ms (31.57 GMAC/s)`, `x64_2t_unfused=5.21 ms (50.33 GMAC/s)`, `x64_2t_fused=4.34 ms (60.42 GMAC/s, 1.91× vs 1t)`.
- **Wave 2 (`kutupc` v2.1.0 + `kutupc_asan` ASan/UBSan clean under `-Wall -Wextra -Wshadow -Werror`):**
  - Tagged unions (`shape`) + exhaustive match (`v21_shape_match.ktp`: `84, ping, -7`; non-exhaustive rejected on `aarch64` + `x86_64`), zero-libc `find_byte()` + `json_int()` (`v21_json_bytes.ktp`: `5, -1, 1, -12, 4200, 0`).
  - Additional structural emitters (`runtime_verified=no`): `--target macho` (`arm64-darwin` Mach-O 64-bit, `16,384 B`, `MH_MAGIC_64`, `LC_MAIN`+`LC_UUID`, `svc #0x80`) and `--target spirv` (SPIR-V 1.0, `412 B`, `103` words).
  - `native/jytronc.h` `nproc()` upgraded to `SYS_sched_getaffinity(123)` + popcount; `arm64_emu.py` fixed (`with open` + syscall `123`).
  - **Real 8-core `aarch64` phone (`bq-uni-termux`, `run_v21.py`, `exit_code=0`, `V21_PHONE_DONE=OK`):** `v21_shape_match.a64` -> `84, ping, -7`; `v21_json_bytes.a64` -> `5, -1, 1, -12, 4200, 0`; `jy_nproc.a64` -> **`8`**.
  - `python3 -W default -m unittest discover -s tests -p "test_*.py" -v` -> **`17/17 OK` (`3.073 s`, zero `ResourceWarning`)**.
- **Wave 3 (Jytron persistent pool + `SYS_exit_group(94)` fix + Kutup `wasm32` & companion v2.1.0 + `transformer.jy` bounds):**
  - `kutup/kutup_opt.h` (`shape_arms[a].expr` opt), `kutup/kutup_wasm.h` (v2.1.0 `wasm32`/`web` parity, zero JS imports), `kutup/kutup_{lsp,fmt,pkg}.c` bumped to `2.1.0` (`make -C kutup && make -C kutup asan` clean under `-Wall -Wextra -Wshadow -Werror`).
  - `lib/transformer.jy` `tr_forward_token` bounds validation returns `-1` on OOB (`test_transformer_bounds_validation`).
  - **Real-hardware bug caught & fixed (`native/jytronc.h` + `selfhost/jytronc.jy`):** All process exits previously called thread-only `SYS_exit (93)`, leaving persistent `CLONE_THREAD` workers alive in `futex_wait_queue_me` (`main` zombie `Z:0`, pipe never closed) on `n >= 4096`. Switched all 11 sites in `native/jytronc.h` and both sites (`675`, `4280`) in `selfhost/jytronc.jy` to **`SYS_exit_group (94)`**, upgraded `jc_dot_slice`/`st[39]` chunk `1024 -> 65536 B` (`add.4s` reduction) + `YIELD` + `sleeping=0` wake clear (`spin=1024`; `16384` regressed `8t` to `605.69 ms` on big.LITTLE CFS).
  - **Real 8-core `aarch64` phone (`bq-uni-termux`, `run_w3fin.py`, `exit_code=0`, `W3_FIN_PHONE_DONE=OK`):**
    - `selfhost/jytronc.jy` (`sha256=e3279199...`) bootstrap fixed point: `S_prev->S2` `105.7 ms`, `S2->S3` `99.2 ms`, `S3->S4` `97.4 ms`, **`S3 == S4`** `311,896 B` (`sha256=929034f75f2beae67896b928e8a4a8d2e0f023c053bb43df1142be0cf3b9726f`, `FIXED_POINT True`).
    - `WC_65K` (`65,536` × `-128*-128` = `1073741824`, `8t`): OK; `ODD_5003` (`nproc()=8`, `t=1,2,3,4,8` = `60001`): OK; `EG_4096..65536` exit immediately (`11.1–11.8 ms`).
    - `dot_i8_mt` without loop fusion (honest big.LITTLE measurement, `ok=True` on all):
      - `262,144 × 1,000`: `T=1` `53.81 ms (4.87 GMAC/s)`, `T=2` `86.73 ms (3.02, 0.62×)`, `T=4` `123.73 ms (2.12, 0.43×)`, `T=8` `149.67 ms (1.75, 0.36×)`. (Static `spin=16384` hit `T=4` `54.37 ms / 1.03×` but thrashed `T=8` to `605.69 ms / 0.09×`.)
      - `4,194,304 × 50`: `T=1` `66.75 ms (3.14 GMAC/s)`, `T=2` `87.14 ms (0.77×)`, `T=4` `81.33 ms (0.82×)`, `T=8` `83.43 ms (0.80×)`.
      - Contrast with Kutup v2.1.0 fused loop (`11.45 ms`, `22.89 GMAC/s`, `3.80×`): per-call `futex` barriers + equal static partitioning onto slower A55 cores explain why loop fusion/work-stealing is required for `jytronc` multi-core scaling.
  - Tests: `make -C native test` PASS; `make -C kutup && make -C kutup asan` PASS; `python3 -m unittest discover -s tests -v` -> **`19/19 OK` (`11.032 s`)** (incl. `test_w3_jytronc_exit_group_and_65k_sdot_mt`).
- **Wave 4 (Fused `LDAXR`/`STLXR` Work-Stealing + Real-LLM `SYS_pread64` Streaming + Full Verification Audit):**
  - **Bug caught & fixed during Wave 4A emulator parity:** `ja_mov(14, 31)` (`ORR X14, XZR, XZR`) zeroed `x14` instead of copying `SP` in `l_sgl` and `mt_oom` (`native/jytronc.h` + `selfhost/jytronc.jy`); fixed to `ja_add_i(14, 31, 0)` (`MOV X14, SP`). Also fixed `jc_pop_as_i64` clobbering `x16` (`reps` now popped into `x8`). Fixed `kutup/kutupc.c` `--target x86_64 --check` missing `!out_path` guard (`cannot open (null)`).
  - **Wave 4A — `dot_i8_mt_rep` single-barrier `LDAXR`/`STLXR` work-stealing pool (`native/jytron.c`, `native/jytronc.h`, `selfhost/jytronc.jy` `sha256=76f0945d...`):**
    - Added `CSEL`, `LDAXR`, `STLXR`, `CLREX` to `jytron-pack-b/arac/arm64_emu.py` (using `self.mem.read_u64`/`write_u64`).
    - **Real 8-core `aarch64` phone (`bq-uni-termux`, `go_w4a.py`, `da3f5abe`, `exit_code=0`, `W4A_PHONE_DONE=OK`):**
      - Fixed-point bootstrap: `S_prev->S2` `120.8 ms`, `S2->S3` `97.1 ms`, `S3->S4` `106.6 ms`, **`S3 == S4`** `320,101 B` (`sha256=a0c4f858e72e86a866cce4a0b2ebdfc67310d6c0e7efd06b5b23927cf9efebe3`, `FIXED_POINT True`).
      - `REP_5003`: `['8', '76', '76', '1292', '1292', '1292', '0']` PASS; `WC_65K_REP`: `4294967296` PASS.
      - **`262,144 × 1,000` (`dot_i8_mt_rep`, `ref=3145705`, `ok=True` on all):** `T=1` `52.16 ms (5.03 GMAC/s)`, `T=2` `36.41 ms (7.20, 1.43×)`, `T=4` `21.25 ms (12.34, 2.45×)`, **`T=8` `17.28 ms (15.17 GMAC/s, 3.02× vs 1t, 8.66× faster than Wave 3 `149.67 ms`)**.
      - **`4,194,304 × 50` (`dot_i8_mt_rep`, `ref=50331626`, `ok=True` on all):** `T=1` `54.04 ms (3.88 GMAC/s)`, `T=2` `49.96 ms (4.20, 1.08×)`, `T=4` `40.25 ms (5.21, 1.34×)`, **`T=8` `30.79 ms (6.81 GMAC/s, 1.75× vs 1t, 2.71× faster than Wave 3 `83.43 ms`)**.
  - **Wave 4B — `lib/transformer_stream.jy` (`sha256=f813f03b...`, pure-Jytron `SYS_pread64`, 128 KB window, `< 2.5 MB` scratch, `F32`/`F16`/`Q8_0`):**
    - Synthetic `185,120 B` GGUF v3 (`>128 KB` window, mixed `F16`+`F32`+`Q8_0`): VM == ARM64 AOT == Python `float64` (`max_diff=8.38e-07`).
    - **Real 8-core `aarch64` phone (`bq-uni-termux`, `go_w4b.py`, `67ca6c24`, `exit_code=0`, `W4B_PHONE_DONE=OK`, compiled by self-hosted `s4.elf`):**
      - `SmolLM2-135M-Instruct-f16.gguf` (`270,885,952 B`, `ver=3`, `nt=272`, `d=576`, `ffn=1536`, `L=30`, `bos=1`, `eos=2`): `ELF=118,785 B`, `open=79.21 ms`, Layer-0 FFN `736.80 ms`, **`PARITY_OK max_diff=7.96e-07`**.
      - `SmolLM2-360M-Instruct-Q8_0.gguf` (`386,405,280 B`, `ver=3`, `nt=290`, `d=960`, `ffn=2560`, `L=32`, `bos=1`, `eos=2`): `ELF=118,785 B`, `open=62.96 ms`, Layer-0 FFN `1241.13 ms`, **`PARITY_OK max_diff=8.49e-07`**.
  - **Wave 4C — Full Local Audit, Packaging & Structural Verifiers:**
    - `kutup/selfhost/kutupc_self.ktp` in `arm64_emu.py` (`self_in.ktp` padded 256 B): 2-run deterministic SHA-256 `20d75045d2d38e2d...` (`512 B` child ELF prints `'selftest wave4\\n\n'`).
    - `tests/verify_extra_targets.py`: `MACHO_STRUCT_OK` (`16,384 B`, `4` cmds, `__PAGEZERO`/`__TEXT`, `LC_MAIN`, `LC_UUID`, `svc #0x80`, `runtime_verified=no`) & `SPIRV_STRUCT_OK` (`340 B`, `v0x010000`, `bound=16`, `22` insns, `15` unique SSA defs, `runtime_verified=no`; verified `OpBitcast=124`, `OpSNegate=126`, `OpSDiv=135` vs Khronos spec).
    - `kutupc_asan --check` on all 28 runnable `kutup/examples/*.ktp` (with temp fixtures `v2_stream.bin`, `v2_bigvec.s4`, `w.s4`): **`56/56 PASS`** (`aarch64` + `x86_64`). Companion tools `kutup-{fmt,pkg,lsp}` ASan+UBSan `-Werror` smoke-tested PASS.
    - `python3 -m unittest discover -s tests -v`: **`22/22 OK` (`12.817 s`)** (added `test_w4_pack_init_parity` `0x77`/`0x00`, `test_w4_dot_i8_mt_rep_parity`, `test_w4_stream_gguf_mixed_types`).
    - Full `tests/test_jytron.py` directly under **`ASan+UBSan`** (`/tmp/jytron_asan`): **`13/13 OK` (`11.097 s`, zero findings/leaks)**.
    - Wheel rebuilt & installed: `/tmp/jy_wheel4/jytron-2.0.0-py3-none-linux_x86_64.whl` (`101,570 B`, `sha256=f6df07ad7599d79d22c16999b1ef9a557eb1c95777da0281bf1f8d530f4fb2fd`); `pip install --no-deps --target /tmp/jy_inst4` -> `jytron 2.0.0`, `jytronc 2.0.0`, `dot_i8_mt_rep` -> `126`.
- **Wave 5 (Self-Hosted 1 MiB + `include` + Dynamic Arena, Multi-Layer GGUF LLM w/ Blockwise `Q8_0` `SDOT.4s`, Kutup `win64`/Mach-O CS/Wayland):**
  - **Wave 5C (`native/jytron.c`, `native/jytronc.h`, `selfhost/jytronc.jy` `sha256=a5c6ee01...`):** 4× caps (`src`/`code` 1 MiB, `elf` 1.5 MiB), recursive relative `include` w/ diamond dedup & cycle rejection, and dynamic `SYS_mmap`/`SYS_munmap` arena (`arena_{alloc,cap,mark,reset,u8_read,u8_write,i64_read,i64_write}`).
    - **Real 8-core `aarch64` phone (`bq-uni-termux`, `go_w5c.py`, `09f67792`, `exit_code=0`, `W5C_PHONE_DONE=OK`):**
      - Fixed-point bootstrap: `s1->s2` `137.4 ms`, `s2->s3` `137.0 ms`, `s3->s4` `133.6 ms`, **`S2 == S3 == S4`** `365,514 B` (`sha256=84369bec22660fd75d5c67f70471d1e27fd3fa9f4139a9c7a98aefdfbdbb48e3`, `FIXED_POINT=True`).
      - `BIG_SRC` (`340,026 B` source): compiled `62.0 ms`, ELF `4,097 B`, out `42` PASS.
      - `INCLUDE_DIAMOND`: `93` PASS; `CIRCULAR_DETECT`: `'error: circular include detected'` PASS.
      - `DYN_ARENA_4MB`: `[0, 1048576, 2097152, 4194304, 171, 123456789012345, 998877665544, 32, 32, 123456789012345]` PASS.
    - Local ASan+UBSan (`/tmp/jy_asan_bin/jytron{,c}`): `ASAN_W5C_PASS` (`selfhost/jytronc.jy` -> `463,818 B` ELF), `tests/test_jytron.py` `13/13 OK`.
  - **Wave 5B (`lib/transformer_stream.jy`, final `sha256=5649f00cae077676cbac425400ba604cf1ec53bc3e1ec28c1e87690585df04be`):** Full multi-layer GGUF v2/v3 runner (`F32`/`F16`/`Q5_0`/`Q8_0`/`Q4_K`/`Q6_K`), NeoX RoPE, GQA + KV cache, SwiGLU FFN, O(1)-RAM top-5 + online NLL, `< 2.5 MB` scratch RAM.
    - **Bugs caught & fixed by ablation on real phone:** (1) `ab_jobs` requires `status='approved'` for `ab_device_poll`; (2) `ts_open_gguf()` calls `ts_init()`, resetting `ts_st[23]` to `0` (must set `ts_st[23]=1` after `ts_open_gguf()`); (3) **per-tensor** absmax `int8` quantization collapsed on `SmolLM2-360M` SwiGLU/RMSNorm outliers (`L0` diff `0.1597`, garbage `TOP5=['manac','charted','firehose','olkien','esthetics']`, `ppl=2.31M`). Replaced with **blockwise `Q8_0` (`f32 ts_act_sc[512]`, per-32-element scale)** — `L0` diff dropped **`14×`** (`0.1597 -> 0.0113`), `ppl` dropped **`24.6×`** (`2.31M -> 93.8K`), restoring exact #1/#2/#3 top-5 match.
    - **Real 8-core `aarch64` phone (`bq-uni-termux`, compiled by self-hosted `s4.elf` `84369bec...`, `cpufreq` live `614–1612 MHz`, `/proc/stat` & `/proc/loadavg` frozen under Android SELinux):**
      - `SmolLM2-135M-Instruct-Q4_K_M` (`105 MB`, `q4km`, `237d61c3`, `ELF=212,993 B`, `compile=62.0 ms`, `open=60.90 ms`): **`23,653.0 ms/tok` (`0.0423 tok/s`, `1.64×` vs f16)**, `TOP5=[198 'Ċ', 282 'Ġof', 260 'Ġthe', 314 'Ġis', 284 'Ġand']`, `logit0=24.9161`, `nll=11.7422`.
      - `SmolLM2-135M-Instruct-f16` (`270.9 MB`, `f16`, `0acaeb06`, `compile=57.4 ms`, `open=68.74 ms`): **`38,685.0 ms/tok` (`0.0258 tok/s`)**, `TOP5=[198 'Ċ', 260 'Ġthe', 28 ',', 282 'Ġof', 284 'Ġand']` (`#1` & 4/5 match w/ `Q4_K_M`), `logit0=23.2009`, `nll=10.7230`.
      - `SmolLM2-360M-Instruct-Q8_0` (`386.4 MB`, 32L, `d=960`, `ffn=2560`, `vocab=49,152`):
        - Scalar FP (`sdot=0`, `b605722a`): `57,891.6 ms/tok` (`0.0173 tok/s`), `L0=[0.5791, 0.8218, 0.0640]`, `TOP5=[2 '<|im_end|>', 6535 'Ġwriter', 2240 'Ġcity', 1463 'Ġhistory', 1646 'Ġkey']`, `logit0=21.3167`, `nll=11.0089`.
        - Per-tensor `SDOT.4s` (`sdot=1`, broken, `07b4f70c`): `4,508.2 ms/tok` (`0.2218 tok/s`, `12.84×`), `L0=[0.4194, 0.9459, 0.1480]`, `TOP5=['manac','charted','firehose','olkien','esthetics']`, `ppl=2,309,914`.
        - **Blockwise `Q8_0` `SDOT.4s` (`ts_act_sc[512]`, `876da6a6`):** **`6,166.0 ms/tok` (`0.1622 tok/s`, `9.39×` vs FP)**, `L0=[0.5904, 0.8116, 0.0586]`, `TOP5=[2 '<|im_end|>', 6535 'Ġwriter', 2240 'Ġcity', 3102 'Ġtown', 11401 'Ġcalendar']`, `logit0=21.7491`, `nll=11.4486`, `ppl=93,766.60`, all 8 cores `1612 MHz`.
        - **Live KV-cache generation (`w5b_kv_demo.py`, `a41ff5ff`, `W5B_KV_DEMO=OK`):** prompt `['The', 'Ġcapital', 'Ġof', 'ĠFrance']` prefill `19,287.3 ms` (`4.82 s/tok`), `AFTER_FRANCE_TOP5=[',', '.', 'Ġis', ')', ':']`, **`nll(" is")=1.9325`**, greedy 3-token decode `13,982.8 ms` (**`0.215 tok/s` / `4.66 s/tok`, `12.4×` vs FP**), text **`"The capital of France, the country,"`**.
  - **Wave 5D (`kutup/kutup_targets_extra.h`, `kutup/kutup_wayland.c`, `kutup/Makefile`, `tests/verify_extra_targets.py`, `tests/test_wayland_mock.py`):**
    - Built cleanly under `-Wall -Wextra -Wshadow -Werror` (+ ASan/UBSan on `kutupc_asan`; fixed `shm_ver` unused-but-set warning).
    - `MACHO_STRUCT_OK` (`16,640 B`, `ncmds=6`, `__PAGEZERO`/`__TEXT`/`__LINKEDIT`, `LC_CODE_SIGNATURE` 4/4 SHA-256 page hashes, `runtime_verified=no`).
    - `WIN64_STRUCT_OK` (`2,048 B`, PE32+ `AMD64`, `.text`/`.rdata`/`.idata`, `KERNEL32.dll` IAT, `runtime_verified=no`).
    - `SPIRV_STRUCT_OK` (`340 B`, `v0x010000`, `22` insns, `runtime_verified=no`); `WGSL_STRUCT_OK` (`816 B`).
    - `WAYLAND_MOCK_OK`: zero-lib `AF_UNIX`/`SCM_RIGHTS` memfd client (`kutup-wayland`, 10 msgs, 768 B pixel buffer verified).
  - **Final Wave 5 Verification & Packaging:**
    - `python3 -W default -m unittest discover -s tests -v`: **`25/25 OK` (`16.963 s`, zero warnings)** (incl. new `tests/test_wave5.py` covering 5C arena/include, 5B `Q5_0`/`Q6_K`/blockwise `Q8_0` outlier VM==AOT, and 5D structural/Wayland tests).
    - Wheel: `/tmp/jy_wheel5_final/jytron-2.0.0-py3-none-linux_x86_64.whl` (`105,708 B`, `sha256=72c4e4ba20b2d151e635f33918b0311f2dc85308933580b966342c091862da78`), smoke-installed to `/tmp/jy_inst5_final` (`jytron 2.0.0`). Note: `setup.py` packages the C11 `jytron` native binary (8 wheel entries, `lib/*.jy` lives in repo).
- **Wave 6 ("Close All Real Gaps" — `elif`/`break`/`continue`, `check`/`fmt`/`test`/`--profile`, `lib/std/*`, zero-copy `mmap` + MT `Q8_0`/`F16`/`Q4_K` matvec, `kutupc --targets` JSON, bundled wheel):**
  - **Language, stdlib & CLI (`native/jytron.c`, `native/jytronc.h`, `selfhost/jytronc.jy` `sha256=5cfb04ae53bbc130a67958f3b83d13de7e55214815b1e6d19b5fab94dbe64893`, `lib/std/{math,sort,str,hash,json,test}.jy`):** Added `elif`/`break`/`continue`, `check`/`fmt --check`/`test`/`--profile`, 6 pure-Jytron stdlib modules, `file_mmap_open`/`file_mmap_close`, and `q8_0_matvec_mmap`/`f16_matvec_mmap`/`q4_k_matvec_mmap` (`x14` + `SP` save fixes in `jc_mv_dyn`/`l_mvd_c` & `l_mvr_f`/`mvr_fill` caught & fixed on real phone).
  - **Self-host fixed point on real 8-core `aarch64` phone (`bq-uni-termux`, `patch_and_go.py`, `9cfcb0d0`, `exit_code=0`, `W6_PHONE_BOOT_AND_PARITY=OK`):**
    - `w5->s1` `163.6 ms`, `s1->s2` `158.8 ms`, `s2->s3` `162.2 ms`, `s3->s4` `155.0 ms`; **`S1 == S2 == S3 == S4`** `439,356 B` (`sha256=2e3cdc497db92726097cb90b780fe4309597fe0b474779d79aec0646fb9e1151`).
    - Hardware MT parity **`1T == 4T == 8T`** bit-exact: `q8=[2.28125, 4.5625, 9.3125]`, `f16=[-0.5, -0.5, 0.1875]`, `q4k=[-0.296875, -37.234375, -37.234375]`.
  - **Real-phone `SmolLM2` AI inference (`bq-uni-termux`, `w6_bench2.py`, compiled by self-hosted `s4.elf` `2e3cdc49...`, `lib/transformer_stream.jy` `sha256=5e6204c4ad911e6575c4abd97b43a8cd8915e43ff6f7ddd7710cb3c405a4ed5e`, `mmap_ok=1`, `compile=55.5–68.1 ms`, `elf=229–233 KB`, `open=61–75 ms`):**
    | Model & Mode | Job | `nt` | `fwd` / Decode | Speed / vs W5B | Exactness (`TOP5`, `logit0`, `nll`/`ppl`) |
    |---|---|---|---|---|---|
    | `SmolLM2-135M-f16` (`270.9 MB`) | `b0964bde` | `1T` | `1,041.2 ms` | `0.9605 tok/s` (`37.2×` vs W5B `38.69 s`) | `[198,260,28,282,284]`, `23.2009`, `10.7231` / `45,390.49` |
    | `SmolLM2-135M-f16` (`270.9 MB`) | `34f2e218` | `4T` | `584.5 ms` | `1.7109 tok/s` (`66.2×` vs W5B, `1.78×` vs `1T`) | identical (`1T==4T==8T`) |
    | **`SmolLM2-135M-f16` (`270.9 MB`)** | `5d4a29bb` | **`8T`** | **`547.8 ms`** | **`1.8256 tok/s` (`70.6×` vs W5B, `1.90×` vs `1T`)** | identical (`1T==4T==8T`) |
    | **`SmolLM2-360M-Q8_0` (`386.4 MB`, `SDOT.4s`)** | `cfc7d4ae` | **`1T`** | **`688.0 ms`** | **`1.4536 tok/s` (`84.1×` vs FP `57.89 s`, `8.96×` vs W5B `SDOT` `6.17 s`)** | `[2,6535,2240,3102,11401]`, `21.7491`, `11.4486` / `93,765.94` |
    | `SmolLM2-360M-Q8_0` (`386.4 MB`, `SDOT.4s`) | `62c0f969` | `4T` | `727.0 ms` | `1.3755 tok/s` (`79.6×` vs FP) | identical (`1T==4T==8T`) |
    | `SmolLM2-360M-Q8_0` (`386.4 MB`, `SDOT.4s`) | `ccad6490` | `8T` | `1,346.5 ms` | `0.7427 tok/s` (`43.0×` vs FP) | identical (`1T==4T==8T`) |
    | `kv_360m` (prefill 4 + decode 3) | `68578799` | `1T` | `2,715.3 ms` / `2,128.7 ms` | `709.6 ms/tok` (`1.409 tok/s`, `6.57×` vs W5B `SDOT` KV) | `', the country,'`, `top5=[28,282,314,30,338]`, `17.5981` |
    | **`kv_360m` (prefill 4 + decode 3)** | `f8ac6d44` | **`4T`** | `2,899.6 ms` / **`2,092.4 ms`** | **`697.5 ms/tok` (`1.434 tok/s`, `6.68×` vs W5B `SDOT` KV, `83.0×` vs FP)** | identical (`1T==4T==8T`) |
    | `kv_360m` (prefill 4 + decode 3) | `d7c2cdbb` | `8T` | `2,798.6 ms` / `2,148.8 ms` | `716.3 ms/tok` (`1.396 tok/s`, `6.51×` vs W5B `SDOT` KV) | identical (`1T==4T==8T`) |
    | `SmolLM2-135M-Q4_K_M` (`105.5 MB`) | `32b8844a` | `1T` | `20,538.3 ms` | `0.0487 tok/s` (`1.15×` vs W5B `23.65 s`) | `[198,282,260,314,284]`, `24.9161`, `11.7422` / `125,774.64` |
    | `SmolLM2-135M-Q4_K_M` (`105.5 MB`) | `822d605d` | `4T` | `19,506.1 ms` | `0.0513 tok/s` (`1.21×` vs W5B) | identical (`1T==4T==8T`) |
    | `SmolLM2-135M-Q4_K_M` (`105.5 MB`) | `c7c9748a` | `8T` | `19,314.4 ms` | `0.0518 tok/s` (`1.22×` vs W5B) | identical (`1T==4T==8T`) |
    - Honest diagnoses: (1) On `360M-Q8_0` (`freqs=[614..1612 MHz]`), `nt=1` (`688 ms`) beat `nt=4`/`nt=8` (`727`/`1,346.5 ms`) due to per-matvec thread-pool spawn/join (`236` calls/tok) and big.LITTLE stragglers; (2) on `135M-Q4_K_M`, `d=576` is not divisible by `256` (`576 % 256 = 64`), so only `down_proj` (`cols=1536`) takes `q4_k_matvec_mmap` while the remaining projections hit the scalar `pread64` fallback. Note also that `135m_f16`/`kv_360m` overlapped concurrently on the bridge worker queue.
  - **Honest Kutup `--targets` JSON (`kutup/kutupc.c`, rebuilt `-Werror` + `kutupc_asan`):** `aarch64`/`x86_64`/`wasm32` `runtime_verified: true`; `web`/`wgsl`/`spirv`/`macho`/`win64` `runtime_verified: false`.
  - **Kutup 3-Stage Self-Hosting Fixed Point & Optimization (`kutup/selfhost/kutupc_self.ktp`, `kutupc` v2.1.0 upgraded w/ `STMT_WHEN`/`STMT_BREAK` + `x86_64` `STMT_BYTES_LOAD_FILE`/`STMT_BYTES_DUMP` fix):**
    - Compiler substrate (`kutup/kutup_types.h`, `kutup/kutupc.c`, `kutup/kutup_x64.h`): added `when <expr> ->` (`expr <= 0` skips body) and `break` across `aarch64` & `x86_64`, fixed `x86_64` `STMT_BYTES_LOAD_FILE` (`cg->vars` registration, `preload_file`/`xcg_estimate_arena` sizing) & `STMT_BYTES_DUMP` bounds clamp. Rebuilt `kutup/kutupc` (`396,472 B`, `sha256=17f8e554...`) and `kutup/kutupc_asan` (`sha256=ad663c58...`) cleanly under `-Werror`; `x86_64`↔`aarch64` parity verified (`[13, 72, 101, 10, 211] MATCH: True` + `A64 ASAN_OK`), **`30/30` unittest OK (`19.883 s`)**.
    - **Progression on real phone `bq-uni-termux` (`FIXED_POINT_S2_EQ_S3: True` on v5, v6, and v7):**
      | Version | Source (`sha256`) | `s1->s2` | `s2->s3` | `s3->hello` | `s3->calc` | `s2`/`s3` ELF (`RO_BASE`) | `S2==S3` `sha256` | `x86_64` `s1_x64` |
      |---|---|---|---|---|---|---|---|---|
      | v5 (`3b899add`) | `6,390L`, `109,371 B` (`a31f786c...`) | `5,735.4 ms` | `15,459.1 ms` | `15,177.5 ms` | `15,180.3 ms` | `1,048,615 B` (`0x100000`) | `c70b0957...` | `1,084 ms` |
      | v6 (`8b6830e7`) | `5,682L`, `112,748 B` (`f4022a81...`) | `147.01 ms` med (`142.91–156.8`) | `364.82 ms` med (`362.54–365.11`) | `9.74 ms` | `9.59 ms` | `458,791 B` (`0x70000`) | `8798e852...` | `21.50 ms` med |
      | **v7 (`77a33586`)** | **`5,720L`, `113,947 B` (`3d334c83...`)** | **`148.23 ms` med (`145.54–149.92`)** | **`257.88 ms` med (`255.18–262.16`)** | **`10.70 ms`** | **`17.71 ms`** | **`262,183 B` (`0x40000`)** | **`ab367053...`** | **`20.10 ms` med (`min 15.31`)** |
      | **v8 (`a1f6a3dc`)** | **`116,153 B` (`238c5293...`)** | **`149.40 ms`** | **`263.87 ms`** | **`4.16 ms` (`4,119 B`)** | **`3.99 ms` (`4,108 B`)** | **`233,511 B` (dyn `0x39000`)** | **`d69fd578...`** | **`29.18 ms` med (`26.60–36.41`)** |
    - **v7 optimizations (`KUTUP_V7_3STAGE_DONE=OK`, `59.9×` faster `s2->s3` vs v5, `~165×` vs v1 `~42.5 s`, `58×` below `15 s`):** (1) `when`/`break` early loop exit across all 6 loops (`si`, `lxi`, `pi`, `cli`, `cgi`, `rci`) + `when` dispatch (`lm`/`lp`/`pm`/`iop`); (2) fixed `('cb', patch_loop_end)` -> `('cw', patch_loop_end)` so loops with conditional `break` patch `B.GE` cleanly (`COND_BRK` `s1=14.51 ms`, `s3=10.72 ms`, `262,179 B`, `eq=True`, `bytes=[30, 25]`); (3) skipped zero `movk #16/#32/#48` immediates in `emit_seq_u64`; (4) `pend_push` peephole eliminating `PUSH x0; POP x0` (`cp -= 4`) and rewriting `PUSH x0; POP x1` -> `MOV x1, x0` (`0xAA0003E1`), cutting emitted code `438,588 B` (v5) -> `374,940 B` (v6) -> **`224,296 B`** (v7, `-48.9%`), shrinking `s2.elf`/`s3.elf` **`-75.0%`** (`1,048,615 B` -> **`262,183 B`**, `1.68×` smaller than `jytronc` `439,356 B`).
    - v7 `s1.elf` (`184,345 B`, `sha256=02893a09...`, `ASAN_OK`, static ELF64 AArch64, 2 `PT_LOAD`, no dynamic section); `hello3.elf` (`262,166 B`, `e3af91d8...`, `rc=0`, `'hello from kutup v7\n'`), `calc3.elf` (`262,181 B`, `2dca408e...`, `rc=0`, `bytes=[24]`), `brk3.elf` (`262,179 B`, `c7c182d7...`, `rc=0`, `bytes=[30, 25]`).
    - `kutup-pkg` verified locally (`init` -> `add` SHA-256 lock -> `verify ok: 1 module(s) sealed` -> `cap-diff` `ESCALATION: +out_file, +net, arena 65536 -> 131072`).
    - Honest caveat: `kutupc_self.ktp` compiles Kutup-Core (`src: bytes[131072]` -> AArch64 ELF64, `RO_BASE=0x40000` fixed `256 KiB` RX layout, `37.8 KB` headroom above `cp=224,296 B`); `kutupc --target x86_64` `file[0..1]` bug is now **resolved**.
  - **Final Wave 6 Verification & Bundled Wheel (post-`x14`/`SP` patch):**
    - `python3 -W default -m unittest discover -s tests -v`: **`30/30 OK` (`20.029 s`, zero warnings)** (incl. `tests/test_wave6.py`).
    - `/tmp/jy_asan_bin/jytron_w6` (`ASan+UBSan`): `check` passed on `selfhost/jytronc.jy`, `lib/transformer_stream.jy`, and all 6 `lib/std/*.jy`; `fmt --check`, `test`, `elif` VM + `build` clean (`0` findings).
    - Wheel `/tmp/jy_wheel6_final/jytron-2.0.0-py3-none-linux_x86_64.whl` (`147,336 B`, `sha256=054f1e55278857a6ea981313d710661d6b0bcb222f360d5039ca461b88e6e242`, `setup.py` bundles `lib/*.jy`, `lib/std/*.jy`, `examples/*.jy`), clean-installed to `/tmp/jy_inst6_final` (`jytron 2.0.0`).
- **Wave 7 (`q5_0`/`q6_k_matvec_mmap`, `jc_q8_0_row` `addv` + `chunk=64`, Kutup v8 dynamic `RO_BASE`):**
  - **Root causes fixed:** (1) `SmolLM2-135M-Q4_K_M` `19.31 s/tok` fallback was missing `q5_0_matvec_mmap` (`typ=6`, 166 tensors) and `q6_k_matvec_mmap` (`typ=14`, 14 tensors) — wired into `native/jytron.c`, `native/jytronc.h`, `selfhost/jytronc.jy`, and `lib/transformer_stream.jy` as zero-copy **scalar-float `mmap`** kernels (not `SDOT.4s`; `typ=12` tensors were already `cols=1536`); (2) `360M-Q8_0` multi-thread overhead reduced via persistent slab `jc_q8_0_row` (`addv`), `chunk=64` for large matrices, and adaptive small-matrix thread gating; (3) `kutup/selfhost/kutupc_self.ktp` v8 (`116,153 B`, `sha256=238c529306a9851eecc85be835a0625fa3382d23f3bcb2edae91959c2fefa58a`) dynamic `RO_BASE` initially dropped trailing `out[0..]` dump (`nsvcs=6`, `FileNotFoundError: self_out.elf`) because lexer loop `0..131072 | lxi ->` exhausted ticks at line `5779..5781` (`ro_p` truncated `39 -> 28 -> 26`, `ntok=34,569`); bumped to **`0..262144 | lxi ->`**.
  - **Jytron W7 phone bootstrap (`bq-uni-termux`, `8901e532`, `done`, `exit_code=0`, `FREQS=[1612×8]`):** `S1` `590,940 B` (`76763d47...`), `S1->S2` `177.40 ms`, `S2->S3` `164.58 ms`, `S3->S4` `161.66 ms`; **`S2 == S3 == S4`** **`459,868 B`** (`aa346b11d17c0fd29eb37ef6128c2c7b01a02a882a4cf6b33efe871a9d16b917`, `S1 != S2`), strict W^X (`LOAD off=0x0 filesz=0x6fd54 flags=5`, `LOAD off=0x70000 filesz=0x45c flags=4`), `JY_W7_BOOT_DONE=OK`.
  - **Jytron W7 phone benchmarks (`bq-uni-termux`, `a982d771`, `done`, `exit_code=0`, `elf=233,473 B`, `mmap_ok=1`, `W7_BENCHES_ALL_DONE=OK`):**
    | Model & Mode | `nt` | `fwd` / Decode | Speed / vs W6 | Exactness (`TOP5`, `logit0`, `nll`/`ppl`) |
    |---|---|---|---|---|
    | `SmolLM2-135M-Q4_K_M` | `1T` | `5,842.27 ms` | `0.1712 tok/s` (`3.52×` vs W6 `1T`) | `[198,282,260,314,284]`, `24.9161`, `11.7422` / `125,774.26` |
    | `SmolLM2-135M-Q4_K_M` | `2T` | `5,521.48 ms` | `0.1811 tok/s` | identical (`1T==2T==4T==8T`) |
    | `SmolLM2-135M-Q4_K_M` | `4T` | `5,383.02 ms` | `0.1858 tok/s` | identical (`1T==2T==4T==8T`) |
    | **`SmolLM2-135M-Q4_K_M`** | **`8T`** | **`5,183.78 ms`** | **`0.1929 tok/s` (`3.73×` vs W6 `19.31 s`, `4.56×` vs W5B `23.65 s`)** | identical (`1T==2T==4T==8T`) |
    | `SmolLM2-360M-Q8_0` (`SDOT.4s`) | `1T` | `1,343.99 ms` | `0.7441 tok/s` (slower vs W6 `688.0 ms` — uninvestigated) | `[2,6535,2240,3102,11401]`, `21.7491`, `11.4486` / `93,765.94` |
    | `SmolLM2-360M-Q8_0` (`SDOT.4s`) | `2T` | `710.07 ms` | `1.4083 tok/s` | identical (`1T==2T==4T==8T`) |
    | **`SmolLM2-360M-Q8_0` (`SDOT.4s`)** | **`4T`** | **`662.26 ms`** | **`1.5100 tok/s` (beats W6 `1T 688.0 ms` & `4T 727.0 ms`, `9.31×` vs W5B `SDOT`)** | identical (`1T==2T==4T==8T`) |
    | **`SmolLM2-360M-Q8_0` (`SDOT.4s`)** | **`8T`** | **`699.34 ms`** | **`1.4299 tok/s` (`1.93×` vs W6 `8T 1,346.5 ms`)** | identical (`1T==2T==4T==8T`) |
    | `kv_360m` (prefill 4 + decode 3) | `4T` | `2,756.21 ms` / `2,148.29 ms` | `716.10 ms/tok` (`1.3965 tok/s`, prefill faster vs W6 `2,899.6 ms`) | `', the country,'`, `top5=[28,282,314,30,338]`, `17.5981` |
    | `SmolLM2-135M-f16` | `1T` | `1,280.86 ms` | `0.7807 tok/s` (slower vs W6 `1,041.2 ms`, `f0/f1=[1612×8]` — uninvestigated) | `[198,260,28,282,284]`, `23.2009`, `10.7231` / `45,390.49` |
    | `SmolLM2-135M-f16` | `8T` | `595.01 ms` | `1.6806 tok/s` (vs W6 `547.8 ms`) | identical (`1T==8T`) |
    - Honest note: `360m_q8 1T` (`f0=[884,1612..]`/`f1=[..768,1040]`) and `135m_f16 1T` (`f0/f1=[1612×8]`) ran slower than W6 single-thread baselines — cause uninvestigated (possible DVFS/big-vs-little scheduling or code-layout change). `q5_0`/`q6_k` remain scalar-float `mmap` (no `SDOT.4s` yet).
  - **Kutup v8 dynamic `RO_BASE` (`bq-uni-termux`, `a1f6a3dc`, `done`, `exit_code=0`, `KUTUP_V8_FIX_3STAGE_DONE=OK`):**
    - `s1.elf` (`192,537 B`, `fe9a4731a5bc3f60ae62b53236ffe3733ffc697fb62332306ff2cf3bbcf371ee`, `== kutupc_asan`); local `s1_x64` median **`29.18 ms`** (`26.60–36.41 ms`).
    - Phone `S1->S2`: **`149.40 ms`**, `S2->S3`: **`263.87 ms`**; **`S2 == S3` (`S1 != S2`)**: **`233,511 B`** (`d69fd578fe61fb1cff30a44fcf776e8e7953fec293441f82043c45b0c5b1d7c6`, `e_entry=0x4000b0`, `nsvcs=10`, `PH0 flags=5 off=0x0 filesz=0x39000 align=0x10000`, `PH1 flags=4 off=0x39000 va=0x439000 filesz=0x27 align=0x1000`; **`-10.9%` vs v7, `-49.1%` vs v6, `-77.7%` vs v5**).
    - Child ELF smoke tests (`S1 == S3` bit-exact, **`63.6×–63.9×` smaller** than v7's fixed `262 KB` ELFs): `HELLO` (`s1=9.25 ms`, `s3=4.16 ms`, `4,119 B`, `'Hello from Kutup v8!\n'`), `CALC` (`s1=7.24 ms`, `s3=3.99 ms`, `4,108 B`, `bytes=[42]`), `COND_BRK` (`s1=6.37 ms`, `s3=5.95 ms`, `4,106 B`, `bytes=[28, 30]`).
    - Honest scope note: `kutupc_self.ktp` compiles the Kutup-Core subset (`src: bytes[131072]` -> AArch64 ELF64), not the entire multi-target C compiler.
  - **Local W7 verification:** `native/jytron` (`265,696 B`, 0 warnings), `kutup/kutupc` (`396,472 B`), `kutup/kutupc_asan` (`12,229,728 B`), `/tmp/jytron_w7_asan` clean; `tests/test_kutup.py` `9/9 OK` (`3.202 s`); full `unittest discover -s tests -v` **`31/31 OK` (`46.858 s`)**.

## Jytron v2.1.0 — Wave 8 Universal ARMv8.0/8.2+ Portability, Low-CPU Adaptive Spin & Real-Silicon `MADV_DONTNEED` Benchmarks
- **Version alignment:** Bumped Jytron `2.0.0 -> 2.1.0` (`pyproject.toml`, `jytron_pkg/__init__.py`, `setup.py`, `native/jytron.c`, `tests/test_jytron.py`), matching `KUTUP_VERSION "2.1.0"`. Removed stale `v1.0.0` header comments in `kutup/kutupc.c`, `kutup/kutup_x64.h`, `kutup/kutup_arm64_ext.h`, and `kutup/examples/*.ktp`.
- **Key Wave 8 changes:**
  - Runtime `AT_HWCAP` (`ASIMDDP`, bit 20) dispatch across `native/jytronc.h`, `native/jytron.c`, `selfhost/jytronc.jy`, `kutup/kutup_arm64_ext.h`, and `kutup/kutupc.c` with overflow-safe ARMv8.0 `SMULL`/`SMULL2`+`SADDLP.4s` fallback (zero `SIGILL` on `hwcap=0`).
  - Adaptive spin budget (`g_cpu_spin_budget=64`, Kutup pool `8192 -> 64`) + `cpu_caps()`, `set_cpu_mode(0=bal/64, 1=eco/0, 2=turbo/512)`, `file_madvise(meta,off,len,adv)`.
  - `quality("fast")`-gated vectorized quantized kernels (`Q8_0`, `Q4_K`, `Q5_0`, `Q6_K`, `F16`) + `lib/transformer_stream.jy` scaling (`135M..14B`, FP16 `pack8` KV, chunked `<=4096`-row matvec, RoPE `ts_rope_c/s[256]` cache, auto `MADV_SEQUENTIAL` + per-layer/chunk `MADV_DONTNEED`/`MADV_WILLNEED`).
  - Standalone CLI `examples/jytron_llm.jy` (`327,779 B` ARM64 ELF64, `sha256=5d74957b15f9040fd40f84d119622fc9db64ce3fb20a6676357533e92533c00d`): `<model.gguf> [threads] [cpu_mode] [tok_id] [evict: 0=auto,1=on,2=off] [n_steps]`.
- **Real 8-core `aarch64` phone benchmarks (`bq-uni-termux`, `MemTotal=5,889,036 kB`, `MemAvailable~1.36 GiB`, `asimddp`, jobs `7891afb3` / `de99a6bc` / `e92c86fb`, `exit_code=0`):**
  - **1-step sweep (`cpu_mode=0`, `spin=64`, `caps=7` = `SDOT|NEON|FPHP`, bit-exact `nxt`/`top5` across `1T/4T/8T`):**
    | Model | `1T` fwd (tok/s) | `4T` fwd (tok/s) | `8T` fwd (tok/s) | vs W7 baseline |
    |---|---|---|---|---|
    | `SmolLM2-135M-Q4_K_M` (`100.6 MB`) | `523.1 ms` (`1.91`) | **`389.6 ms` (`2.57`)** | `446.5 ms` (`2.24`) | **`13.3×` faster** vs W7 scalar `8T` (`5,183.78 ms`) |
    | `SmolLM2-135M-f16` (`258.3 MB`) | `865.1 ms` (`1.16`) | **`465.7 ms` (`2.15`)** | `475.4 ms` (`2.10`) | **`1.48×` faster** `1T` (vs `1,280.86 ms`), `1.25×` `8T` (vs `595.01 ms`) |
    | `SmolLM2-360M-Q8_0` (`368.5 MB`) | `1,209.1 ms` (`0.83`) | `646.5 ms` (`1.55`) | **`637.4 ms` (`1.57`)** | **`1.11×` faster** `1T` (vs `1,343.99 ms`), `4T ev=1`: `633.4 ms` (`1.58`) |
  - **`cpu_mode` spin sweep (`4T`, 2 steps):**
    - `135m_q4k`: `eco(0)` `914.5 ms` (`cpu 1161.1 ms`) | **`bal(64)` `866.6 ms` (`cpu 1134.5 ms`, fastest + lowest CPU)** | `turbo(512)` `898.8 ms` (`cpu 1198.1 ms`).
    - `360m_q8`: `eco(0)` `1284.0 ms` (`cpu 1803.9 ms`) | `bal(64)` `1290.2 ms` (`cpu 1826.9 ms`) | `turbo(512)` `1294.8 ms` (`cpu 1796.1 ms`) (~0.8% spread).
  - **`MADV_DONTNEED` peak RSS A/B (`4T`, 4-token decode, job `de99a6bc`, `EVICT4_OK`, bit-identical `nxt`/`top5`):**
    | Model (size) | `ev=2` (off) fwd / wall / RSS | `ev=1` (on) fwd / wall / RSS | Peak RSS Reduction |
    |---|---|---|---|
    | `135m_q4k` (`100.6 MB`) | `2039.9 ms` / `2168.2 ms` / `95.1 MB` | **`2034.9 ms` / `2119.0 ms` / `11.3 MB`** | **`8.4×` smaller** (`-49 ms` wall) |
    | `135m_f16` (`258.3 MB`) | `2181.2 ms` / `2334.0 ms` / `250.4 MB` | **`2200.7 ms` / `2287.9 ms` / `11.4 MB`** | **`22.0×` smaller** (`-46 ms` wall) |
    | `360m_q8` (`368.5 MB`) | `3101.4 ms` / `3242.9 ms` / `364.7 MB` | **`3004.0 ms` / `3092.6 ms` / `11.4 MB`** | **`32.0×` smaller** (`-150 ms` wall!) |
  - **Self-hosted Wave 8 `jytronc_s1.elf` on real phone (job `e92c86fb`, `S1_PHONE_OK`):** `611,452 B` (`sha256=f6a677b1...`) compiled `w8_smoke.jy` -> `12,289 B` in `22.2 ms`, output **`[3, 64, 0, 512, 262144, 0, 0, 0, 0]`**; also compiled `w7/jytronc.jy` in `270.7 ms` -> `459,868 B`.
- **Verification:** `make -C native && make -C kutup` (0 warnings, `-Werror`), `jytron 2.1.0` / `jytronc 2.1.0`, `python3 -m unittest discover -s tests -v` -> **`37/37 OK` (`52.865 s`)**.

## Wave 9 / 9b / 9c — All 14 GGUF Quant Types, Real HF `Q4_0`/`Q2_K`/`Q3_K_M`/`IQ4_XS`/`Qwen2.5-0.5B` Phone Benchmarks, Batch Prefill & INT8 KV
- **14 GGUF quant types (`native/{jytron.c,jytronc.h,jyasm.h}`, `lib/transformer_stream.jy`, `examples/jytron_llm.jy`):**
  - Added vectorized `quality("fast")` mmap matvec modes `7..14`: `Q4_0(2)`, `Q2_K(10)`, `Q3_K(11)`, `IQ4_XS(23)`, `IQ4_NL(20)`, `Q4_1(3)`, `Q5_1(7)`, `Q5_K(13)` (with ARMv8.0 `SMULL` fallback alongside `SDOT.4s`, `v8_vs_sdot=0` local parity).
  - Hardened `ts_open_gguf`: fail-fast `-11` on unsupported weight types (including `output_norm`), removed unused `vkvd` div-by-zero, guarded `vd>0`/`vcols>0`, fixed GPT-2 newline decoding (`Ċ` UTF-8 `0xC4 0x8A`, previously mistyped as `0xC5 0x8A` — fixed locally after phone run).
  - Added batched prefill (`--batch`), INT8 KV cache (`--kv-mode int8`), raw/chat prompting (`--prompt`, `--chat`, `--text`, `--temp`), MoE GGUF support (`tests/test_wave9.py`).
- **Real 8-core `aarch64` phone (`bq-uni-termux`, `jytron_llm_w9c.elf`, `651,757 B`, `sha256=16f67de297fad911405a529bfdbc98af35b907276859dc6532bc463f711fd7df`, `4T ev=1`):**
  - Note: 5/15 base64 chunks (`2,4,9,10,12`) had transcription errors on upload (`09cfbf85`), pinpointed to 6 × 300B slices (`chk5.py`), patched (`fix6.py` `9bbadd35`, `15/15 OK`), then assembled & verified (`929ac979`, `exit_code=0`).
  - **8/8 real HF models, 4-step positional (`929ac979`, `rss=8.3–9.4 MB`):**
    | Model | `wall_ms` | `fwd_ms` | `rss_mb` | `top5` |
    |---|---|---|---|---|
    | `SmolLM2-135M-Q4_K_M` (`105.45 MB`) | `2641.3` | `2499.31` | `8.4` | `[588,253,441,2385,18948]` |
    | `SmolLM2-135M-f16` (`270.89 MB`) | `3007.5` | `2852.97` | `8.5` | `[550,1532,2240,701,1679]` |
    | `SmolLM2-135M-Q4_0` (`91.9 MB`) | `2465.9` | `2350.88` | `8.4` | `[768,550,805,582,701]` |
    | `SmolLM2-135M-Q2_K` (`88.2 MB`) | `2403.6` | `2286.14` | `8.3` | `[506,314,416,523,553]` |
    | `SmolLM2-135M-Q3_K_M` (`93.5 MB`) | `2558.0` | `2443.01` | `8.3` | `[768,701,1450,550,805]` |
    | `SmolLM2-135M-IQ4_XS` (`90.9 MB`) | `2398.3` | `2299.38` | `8.3` | `[253,588,18948,441,1535]` |
    | `SmolLM2-360M-Q8_0` (`386.41 MB`) | `3819.2` | `3724.29` | `9.4` | `[2,9690,4093,199,4]` |
    | `Qwen2.5-0.5B-Instruct-Q4_0` (`353.0 MB`, `151936` vocab, `24L`) | `5238.9` | `4989.41` | `8.3` | `[374,15946,481,323,10236]` |
  - **Batch prefill, INT8 KV & Chat (`e0940be4`, `exit_code=0`, `6.1–11.7 MB` RSS):**
    - `135M-Q4_K_M`: `B1_FP16` `2934.8 ms` (`tok=7042`) -> `B8_FP16` `2310.6 ms` (`1.27×`, `tok=7042`); `B8_INT8` (`max_seq=2048`, `rss=6.1 MB`) `"Paris.\n\nParis is the capital"`; `CHAT` (`"User: ... Assistant:"` wrapper vs ChatML) returned `<|im_end|>`.
    - `Qwen2.5-0.5B-Instruct-Q4_0`: `B1_FP16` `5629.2 ms` (`tok=12095`, `10.0 MB`) -> `B8_FP16` `4645.9 ms` (`1.21×`, `tok=12095`, `8.9 MB`); `B8_INT8` (`10.3 MB`) `"Paris. The capital of the"`; **`CHATRAW` (ChatML `<|im_start|>`, 21 prompt tok, `11.7 MB` RSS, `wall=27,119.9 ms`, `prefill=16,847.90 ms`, `decode=10,040.61 ms`) -> `"The capital of France is Paris.<|im_end|>"`**.
  - **7/7 SmolLM2 `"The capital of France is"` (`--batch 8 --kv-mode int8 --temp 0.0`, `8b5b1fa7`, `FREQS=1.54–1.61 GHz`, `5.8–11.6 MB` RSS):** ALL 7 produced `"Paris"`: `f16` (`8.2 MB`, `Paris.\n\nParis is`), `Q4_K_M` (`6.0 MB`, `Paris.\n\nParis is`), `Q4_0` (`6.0 MB`, `Paris.\n\nParis is`), `Q2_K` (`6.0 MB`, `Paris.\n\nParis.`), `Q3_K_M` (`6.0 MB`, `Paris.\n\nThe capital`), `IQ4_XS` (`5.8 MB`, `Paris.\n\nParis is`), `360M_Q8_0` (`11.6 MB`, `Paris.\nThe capital of`).
  - **Back-to-back `w9` vs `w9c` A/B (`df758928`, zero regression):** `135M_Q4_K_M` `22,204.3 -> 21,632.8 ms` (`fwd 22,097.2 -> 21,548.9 ms`), `360M_Q8_0` `1,620.0 -> 988.6 ms` (`fwd 1,491.1 -> 887.2 ms`), identical token outputs — the earlier `929ac979` spread vs pre-fix `w9` was thermal/DVFS variation.
  - **Known gap (at W9c):** `selfhost/jytronc.jy` did not yet mirror modes `7..14` / `ja_tbl`; `--chat` wrapped `"User: ... Assistant:"` rather than ChatML `<|im_start|>`; phone binary `16f67de2...` predated the local `Ċ` (`0xC4 0x8A`) decode fix. *(Resolved in Wave 10 below.)*

## Wave 10 / 10b — `IQ3_XXS`, Dynamic `SYS_mmap` Scratch, `INT4` KV, Fused Q8, Model-Aware `--chat`, `0.5B–3B` Phone Runs & Self-Hosted W10.1 Fixed Point
- **Key Wave 10 changes (`native/{jy_iq3_tables.h,jytron.c,jytronc.h}`, `lib/transformer_stream.jy`, `examples/jytron_llm.jy`, `selfhost/jytronc.jy`, `tests/test_wave10.py`):**
  - **W10.1 (`IQ3_XXS` + self-host mirror):** Added GGUF type `19` (`IQ3_XXS`, `98 B/256` elems, mode `15`) across C11 VM, AArch64 AOT (`SDOT`+`ARMv8.0` fallback), `lib/transformer_stream.jy`, and `selfhost/jytronc.jy` (`186,794 B`, `sha256=23c8fc0caecf5909d4a1b0bdaea5163ba9b9a53121630905c6cd94aa990f9418`, `st[48..65]`, modes `56..64` = `q4_0..iq3_xxs`, `mm_*`). Fixed unbound `l_215` (`mvr_empty`) by slicing `native/jytronc.h` `[4224:6457]`.
  - **W10.2 / W10.4 / W10.7 (scaling):** `--batch 1..32`, `--kv-mode int4|2`, `--max-ctx N` with dynamic `SYS_mmap` KV/scores/`ts_bx_mm` buffers (`ts_st[52]`).
  - **W10.5 (model-aware `--chat` + `Ċ` fix):** Fixed `lib/transformer_stream.jy` (`amax`, `ts_find_pat_tok`, `ts_encode_append`) and `examples/jytron_llm.jy` (`--chat`, cap `980`) including exact special-token handling and `0xC4 0x8A` (`Ċ`→`\n`) decode fix.
  - **W10.6 (kernel fusion):** `RMSNorm+Q8` / fused Q8 activation path (`--no-fuse` A/B flag) + real `0.5B–3B` phone validation.
- **Self-hosted W10.1 real-silicon bit-exact fixed point (`bq-uni-termux`, `run_sh_fp.py`, job `2f1efbe8`, `exit_code=0`):**
  - Unpacked & SHA-256 verified `jytronc_s1.elf` (`642,544 B`, `43bbe53f44144e544c19535e8be0396c5da75078a9c689fc35120a9294fa67e1`) and `jytronc_w10.jy` (`186,794 B`, `23c8fc0caecf5909d4a1b0bdaea5163ba9b9a53121630905c6cd94aa990f9418`).
  - `S1 -> S2`: `rc=0`, **`0.189 s`**, `515,568 B`; `S2 -> S3`: `rc=0`, **`0.174 s`**, `515,568 B`.
  - **`S2_SHA == S3_SHA = c2d4115dbcc762e26c4dfb991e5951406abb7d175f369f8bcc5e8fad7abe4ab2` (`FIXED_POINT= True`)**.
  - Local `LinuxAArch64Emu` (`all9.jy`, `33.92 s`, `24,598 B`): `iq3_xxs` `SDOT`+`ARMv8.0` `maxerr=0.1795`, other 8 quant modes compile-checked, `mm_*` `0,0,0,211,0`. Real-phone 9-mode numerical check (`run_s3_all9.py`, job `1b75d8b1`) passed local C11 VM (`MAXERR=2e-05`) and is queued on phone.
- **Real 8-core `aarch64` phone (`bq-uni-termux`, `jytron_llm_w10b.elf`, `815,809 B`, `sha256=bc9b51a6212ddc5deefb87cc509336977a51d26b4cbaef5efc895679092ec2fd`, `4T`, `--chat --prompt "What is the capital of France?"`, zero Python/C/libc):**
  | Model | Result | Timing | Output snippet |
  |---|---|---|---|
  | `SmolLM2-135M-Q4_K_M` (`6b914ebe`) | `FUSED` / `NOFUSE` identical | `17.9 s` (`8391.3/9043.0 ms`) / `16.9 s` (`7567.7/8890.3 ms`) | `'The answer is a question...'` (135M + BPE split) |
  | `SmolLM2-135M-Q5_K_M` | OK | `14.68 s` (`8298.6/5901.1 ms`) | — |
  | `Qwen2.5-0.5B-Instruct-Q4_0` (`e1bba547`) | `rc=0`, `ctx=2048` | `22.68 s` (`11860.5/9765.3 ms`) | **`'The capital of France is Paris.'`** |
  | `Qwen2.5-1.5B-Instruct-Q2_K` (`b9edc695`) | `rc=0`, `ctx=1170` | `46.52 s` (`26757.2/18655.4 ms`) | **`'The capital of France is Paris.'`** |
  | `Qwen2.5-3B-Instruct-Q2_K` (`4a6bd3f6`) | `rc=0`, `ctx=910` (`L=36,d=2048,ffn=11008,V=151936`) | `46297.5 / 36238.6 ms` | **`'The capital of France is Paris.'`** |
  | `DeepSeek-R1-Distill-Qwen-1.5B-IQ4_NL` (`cf35b192`) | `rc=0`, `ctx=1170` (`1.07 GB`, `GGUF v3`, `L=28,d=1536,ffn=8960`) | `45.29 s` (`18532.8/26241.8 ms`, 12 tok) | **`' The capital of France is Paris.\n\nAlright, so I just'`** |
  - Earlier `bench_w10.py c` (`1.5B-Q2_K`): `B1/B16` `22.37/21.35 s`, `FUSED/NOFUSE` `15.43/15.82 s`, `KV_FP16/INT4/CTX2560` 4/4 match.
- **Real 8-core `aarch64` phone (`bq-uni-termux`, `jytron_llm_w10d.elf`, `828,153 B`, `sha256=d8328f3254bbdd1a89004cd8bfc7ad2440c4784c8686bf770bb5249a7bb672b2` — Wave 10c/10d: `OLMoE` QK-norm + `norm_w=false` + `Q8_0` multi-expert fix):**
  - **Root causes fixed in `lib/transformer_stream.jy`:**
    1. Per-layer optional full-width `RMSNorm(n_embd)` on Q and K before NeoX RoPE (`blk.L.attn_{q,k}_norm.weight`, `ts_l_{qn,kn}_{off,typ}[64]`, `ts_rmsnorm_qk_abs`).
    2. `ts_st[51]=1` when `general.architecture == "olmoe"` disables top-K MoE weight renormalization (`norm_w=false`, matching `llama.cpp/src/models/olmoe.cpp`, fixing raw `' in the Rhone'` and chat `'\n\nExplanation of the'` drift seen on `w10c`).
    3. Multi-expert `Q8_0` stale `ts_act_i8` fix: re-quantize `(1, d)` for `ki > 0` when `ts_st[23] == 1 && (gt == 8 || ut == 8)` (verified on synthetic `/tmp/q8_moe.gguf`, VM==AOT `diff=0.000512`).
  - **Download & `s3_all9` resolved on phone:**
    - `OLMoE-1B-7B-0924-Instruct-Q2_K.gguf` download completed (`2799d42d`, `done`/`0`, `73.5 s`): `PAR_DONE 2562763584 OK= True` (`16L`, `d=2048`, `ffn_e=1024`, `16/16h`, `64` experts / top-8, `norm_w=false`, `NEOX`, `eps=1e-5`, `vocab=50304`, `bos=eos=50279`).
    - `s3_all9` (`2736ba9d`, `69,643 B`, compile `31.4 ms`, `RUN 0`): `max_diff=0.59854` vs F32-act VM came from Q8_0-act vs F32-act quantization gap (failed script's `assert mx < 0.25`); exact Python Q8_0-act reference matched all 9/9 modes within `5e-5`.
  - **Real `OLMoE-1B-7B-0924-Instruct-Q2_K.gguf` (`2.39 GiB` / `2,562,763,584 B`) phone results (`w10d`, zero Python/C/libc):**
    - `RAW_PARIS_6T` (`ee012a4f`, `4T`, `--prompt "The capital of France is" --max-tokens 6 --batch 8 --evict 1`): `rc=0`, `32.68 s` (`prefill 15,316.15 ms` / `decode 17,266.30 ms`), **`maxrss=12,408 KiB` (`12.12 MiB`, `201.7×` smaller than file)** -> **`' Paris. The currency of France'`**.
    - `CHAT_6T_4T` (`ee012a4f`, `4T`, `--chat --prompt "What is the capital of France?" --max-tokens 6 --batch 8 --evict 1`, `n_pt=11`): `rc=0`, `50.97 s` (`prefill 33,265.19 ms` / `decode 17,524.13 ms`), **`maxrss<=13,416 KiB` (`13.10 MiB`, `186.5×` smaller than file)** -> **`' The capital of France is Paris'`**.
    - `bench_olmoe_w10d.py` (`e64b358f`, `done`/`0`, `96.4 s`, `n_pt=5`, `5` decode steps):
      | Run | Wall | Prefill (`5` tok) | Decode (`5` tok) | `RUSAGE` `ru_maxrss` | Output |
      |---|---|---|---|---|---|
      | `RAW_4T_B8_EV1_A` (1st) | `33.28 s` | `16,156.09 ms` (`0.309 tok/s`) | `16,991.16 ms` (`0.294 tok/s`) | `12,864 KiB` (`12.56 MiB`) | `' Paris. The currency of France'` |
      | `RAW_4T_B8_EV1_B` (repeat) | `32.34 s` | `14,671.78 ms` (`0.341 tok/s`) | `17,543.60 ms` (`0.285 tok/s`) | `<=13,168 KiB` | `' Paris. The currency of France'` |
      | `RAW_8T_B8_EV1` (`8T`) | **`28.97 s`** | **`13,931.40 ms` (`0.359 tok/s`)** | **`14,909.33 ms` (`0.335 tok/s`, `1.18×`)** | `<=13,168 KiB` (`12.86 MiB`, `190.1×` < file) | `' Paris. The currency of France'` |
    - Prior `w10c` (`3ccf031b...`, pre-`norm_w=false`): `9baf7894` (`49.22/47.94 s`, `13,416 KiB`, `'\n\nExplanation of the'`), `ee2d352e` (`RAW_4T`: `' in the Rhone'`).
    - Vocab note (`ea7599ce`, `inspect_olmoe_tok.py`): `OLMoE-1B-7B-0924-Instruct-Q2_K.gguf` does not define dedicated `<|user|>`/`<|assistant|>` tokens in `tokenizer.ggml.tokens` (its `chat_template` emits literal text); `--chat` therefore fell back to `"User: ... Assistant:"` (`11` prompt tokens) and still answered `' The capital of France is Paris'`.
  - **Regression smoke on `w10d` (`b7520dd8`, `done`/`0`):** `Qwen2.5-0.5B-Q4_0` `23.24 s` (`11,943.62 / 10,274.94 ms`, `'The capital of France is Paris.'`); `SmolLM2-135M-Q5_K_M` `14.24 s` (`7,983.05 / 5,833.19 ms`, `'The answer is a very important information\n'`).
- **Local verification (clean, zero warnings):** `make -C kutup` (`-Wall -Wextra -Wshadow -Werror`) OK; `ASan+UBSan` `/tmp/jytron_asan` clean; `test_jytron`/`test_kutup`/`test_mini_llm_gguf`/`test_wayland_mock` **`22/22 OK` (`19.248 s`)**, `test_wave5..8` **`15/15 OK` (`61.210 s`)**, `test_wave10` **`6/6 OK`** (post-`ts_st[51]`: `olmoe_qknorm` `67.243 s` + other 5 tests `148.859 s`), `test_wave9` `-k moe` **`1/1 OK` (`97.697 s`, post-`ts_st[51]`)**, prior full `test_wave9` `6/6 OK` -> **`49/49` tests OK**.

## Honest Out-of-Environment Matrix (Cannot Execute Here)
| Item | Status | Reason |
|---|---|---|
| macOS Mach-O / `codesign` execution | `runtime_verified=no` (structural OK) | Linux sandbox; no macOS/Darwin ARM64 host |
| Windows native PE / runtime execution | Not tested | Linux sandbox; no Windows host/toolchain |
| Physical GPU Vulkan / SPIR-V / WebGPU | `runtime_verified=no` (structural OK) | No GPU driver, `spirv-val`, or `vulkaninfo` |
| Android `ANativeWindow` / Linux Wayland | Not implemented/tested | Headless CLI sandbox / Termux |
| Phone battery / thermal / mJ throttling | Not measurable | `/sys/class/power_supply/*` empty, `thermal_zone*=0`, `termux-battery-status` & `dumpsys` absent |
| Live PyPI publish | Local wheel verified | Requires live PyPI API token |

## Not Measured / Unproven & Git
- **OLMoE (`2.39 GiB`) streaming verified (`w10d`):** `12.1–13.1 MiB` peak RSS (`186.5×–201.7×` below file size), `0.335 tok/s` decode at `8T`. Unproven: `8×/15×/20×`, `JQ4K==Q4_K_M`, `sdot_batch_opt >43.3%`, `spec-decode T=1` (`0.357×–0.683×`), full self-hosted `jyc2`, energy/joule, macOS Mach-O execution, Windows execution, physical GPU Vulkan/WebGPU execution.
- Branch `arena/1e013b28-jytron` (PR open); `video_2d` untouched. Dense VM vs ELF: `max_d=9.766e-04` (`max_rel=1.610e-06`, `PASS-POLY`).
