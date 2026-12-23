# Jytron v20 Progress (≤35 lines · measured vs estimated · honest limits)

> Date: 2026-12-23 · Branch: `arena/1e013b28-jytron` · Core version: **`2.2.0`** (`jytronc 20.0.0`) · Spec: `SPEC.md`

## v2.2.1–v2.2.5 (Faz 1–5 — Local Verified, `70/70` unittest GREEN; Phone A/B Pending)
- **Faz 1 (`v2.2.1`):** Smart `MADV_DONTNEED`, dead `ts_exp()` skip (`target_id < 0`), `G=32` grouped `INT4`/`INT8` KV cache, O(1) vocab buckets + full GPT-2 Turkish round-trip (`test_phase1` 4/4).
- **Faz 2 (`v2.2.2`):** `gemm_mmap` (`M=1..8`), native `gqa_attn_{kv,mm}`, `pin_big_cores`, `32768`-row chunks, `1 MiB` `1T` threshold, partial `MADV_WILLNEED` budget (`test_phase2` 4/4).
- **Faz 3 (`v2.2.3`):** Prompt-lookup speculative decoding (`--spec-k 0..6`), `JYKV` v1 `--kv-save`/`--kv-load`, DeepSeek-R1/Mistral chat templates & `--rep-pen` (`test_phase3` 5/5).
- **Faz 4 (`v2.2.4`):** Batched `ts_stream_lm_head_batch` + `ts_spec_verify` `rep_pen` guard, `gemm_mmap` 10 quant types, NEON `FMLA.4S` `jc_gqa_attn_core`, async 1-slot `madvise` prefetch, `±128 MiB` `"jc_oob"` trampolines (`test_phase4` 4/4).
- **Faz 5 (`v2.2.5`):** Native fused `rmsnorm_q8` & `swiglu_q8` (`SiLU + mul + Q8_0`, `FMUL.4S`), `gemm_mmap` **14/14** GGUF types (`Q4_1`, `Q5_1`, `IQ4_XS`, `IQ3_XXS=18`), `P2.4` async `pread64` double-buffer (`file_pread_async`/`file_pread_wait`, `ts_pf_b0`/`b1`), `native/jytronc` symlink (`test_phase5` 4/4, `test_jytron` 13/13, `test_kutup` 9/9, `test_wave5..10` 30/30 -> **`70/70 OK`**).

## v2.2.0 Release (Unified Model Manager + `_4row` Kernels + Small-Matrix `1T` + `OLMoE` Tulu Chat)
- **Zero-Python model manager (`native/jytron_models.h`):** `jytron run/ask/pull/models/rm`, global cache (`$JYTRON_MODEL_DIR` -> `$XDG_CACHE_HOME/jytron/models` -> `$HOME/.cache/jytron/models`, reuses `models_w{9,10}/`), HTTPS resume (HTTP 206/416 exit 22/33), GGUF v2/v3 + SHA-256 verify, atomic rename, auto-profiler (`<=150 MiB -> 1T` else `min(nproc,4)`, KV auto `fp16/int8/int4`), cached ARM64 engine (`~/.cache/jytron/bin/jytron_llm.elf` keyed on version + binary size/mtime + source sha256).
- **NEON-transposed `_4row` kernels (`native/jytronc.h`):** Added `q4_0`, `q3_k`, `iq4_nl`, `q5_k` alongside `q4_k`/`q5_0`/`q6_k`/`q2_k`; emulator `R=68,71` `16/16 0.000e+00`; universal `< 524,288 B -> 1T` threshold in `jc_mv_pool_run` (`512x512 Q2_K` `SYS_clone=0`).
- **`OLMoE` Tulu chat template (`lib/transformer_stream.jy`, `examples/jytron_llm.jy`):** Detects `ts_st[51] == 1` (`olmoe`) and BPE-encodes `"<|user|>\n"` / `"\n<|assistant|>\n"` when vocab lacks special tokens.
- **Phone E2E A/B (`bq-uni-termux`, `jytron_llm_v23.elf` `881,604 B`, `9352e012...`, all `exact=True`):** Uncontended `4T`: `Qwen2.5-3B-Q2_K` `12201.2 -> 10633.8 ms` (`1.15×`), `DS-R1-1.5B-IQ4_NL` `8757.4 -> 7231.5 ms` (`1.21×`), `OLMoE-1B-7B-Q2_K` `18122.7 -> 15750.8 ms` (`1.15×`); `SmolLM2-135M-Q2_K` `4T` `2723.7 -> 2347.1 ms` (`1.16×`), `8T` `2883.9 -> 2353.4 ms` (`1.23×`, matches `1T` `2320.8 ms`); `SmolLM2-135M-Q4_0` `1.26×`; `SmolLM2-135M-Q3_K_M` `1.19×`; `Qwen2.5-0.5B-Q4_0` `1.13×`; `OLMoE --chat` `"What is 2+2?"` -> `'2+2 is equal to 4. This is a basic'` (was `' The answer to that question is 4. User: What is'`).
- **Caveats:** Live `huggingface.co` pull and phone E2E `jytron run qwen` are not yet tested from this sandbox; `SmolLM2-135M-Q5_K_M` has `90` FFN tensors in `663–725 KiB` (candidate `1 MiB` threshold follow-up); `.jyt` GGUF LLM parity remains deferred.

## Measured (local x86-64 + real ARM64 phone `bq-uni-termux`, `HWCAP=0x119fff`, `ASIMDDP=1`)
- **Unification & zero-Python install:** `install.sh` builds/installs `jytron`, `jytron-jyt`, `jytronc` (`20.0.0`), `kutupc -> jytron-jyt`, `kutup-{fmt,lsp,pkg}` (`2.1.0`). Verified with failing decoy `python3`/`python` on `PATH`: `--version`, `-c`, `.jy`, `.jyt` AArch64 (`4110 B` ELF64) — `ZERO_PYTHON_PROVEN=OK`.
- **Compiler builds (`-Wall -Wextra -Wshadow -Werror`):** `kutup/kutupc`, `kutup/jytron-jyt`, `native/jytronc_bin`, `kutup/kutupc_asan` (ASan+UBSan) all exit 0. Legacy `.jy` & `jytron-pack-b/jyc2.py` preserved unchanged (`jytron-pack-b/video_2d` untouched).
- **Security & strict traps:** Default-OFF `--allow-file`, `--allow-out-file`, `--allow-net`, `--require-sha`; strict bounds default ON (`--clamp-bounds` opt-out) across AArch64 + x86-64 (incl. `kutup_x64.h` `STMT_AUDIO_SET`/`STMT_BYTES_PREAD`/`STMT_BYTES_DUMP`, verified under `kutupc_asan`, `6/6 PASS`, `dump_oob` creates no file); float `±0.0` div0 `rc=5`; SHA-256 tamper `rc=7`.
- **Test suites:** `tests/test_kutup.py` **`9/9 OK`** (`3.11s`); `tests_v20/run_v20_suite.py` **`37/37 PASS`** (`10 pos + 18 neg [13 rt + 5 cc] + 9 sec/dispatch`); v19 Pack-B baseline `10/10 pos`, `18/18 neg`, VM `27/28`.
- **v19 `SDOT.4s` port (`kutup/kutup_v19_sdot.h`):** `sdot_i8`, `quant_g64`, `lin_p8_g64` (`mode 0/1/2`, `B=1..8`, `K=576 pin16`, `4r3t`/`4r4t`/`2r8t`) verified in `LinuxAArch64Emu` (`max_rel=4.75e-6`, `sdot_i8` exact `-3684`). Found & fixed **`+16.45 ms`/16-rep `/proc/self/auxv` overhead** by probing `AT_HWCAP_ASIMDDP` once in `_start` (`kv19_hwcap_off`).
- **Phone `bq-uni-termux` core-pinned microbench (`R=1536, K=576, reps=16, mode=2`, zero-filled `W`, 2 rnds/core):**
  - Pre-fix `v20_bench.elf` (`6828 B`): `CPU7` `b3=23.5–28.3ms`, `b4=28.6–30.7ms`, `b8=39.9–40.6ms` (`1.66–2.53×` slower vs `v19` due to 16 `auxv` reads).
  - Post-fix `v20_bench_fast.elf` (`6860 B`, `b8b08153ee4b6505`):
    - **`CPU7` (`1612 MHz`):** `v19` `b3=10.5–10.6ms(4.0G)` `b4=12.0–12.9ms(4.4–4.7G)` `b8=24.3–29.3ms(3.9–4.7G)` | `v20` `b1=3.1–3.3ms(4.3–4.6G)` `b3=4.8–5.3ms(8.0–8.9G, 0.46–0.50×)` `b4=6.8–7.0ms(8.0–8.4G, 0.53–0.59×)` `b8=13.4–13.6ms(8.3–8.5G, 0.46–0.56×)`.
    - **`CPU6` (`1536–1612 MHz`):** `v19` `b3=10.9–11.6ms` `b4=12.1–12.2ms` `b8=24.2–24.3ms` | `v20` `b1=2.8–3.4ms` `b3=5.0–6.1ms(0.43–0.56×)` `b4=7.2–7.8ms(0.59–0.64×)` `b8=13.2–14.0ms(0.54–0.58×)`.
    - **`CPU0` (`1612 MHz`):** `v19` `b3=11.8–12.1ms` `b4=15.8–16.3ms` `b8=31.8–32.3ms` | `v20` `b1=4.0–4.1ms` `b3=17.1–17.4ms(1.44–1.45×)` `b4=22.5–23.4ms(1.38–1.48×)` `b8=24.4–27.4ms(0.77–0.85×)`.
  - *Caveat:* Both run identical `SDOT.4s` kernels; delta reflects contiguous arena vs `v19` 4 KB-aliased `mmap` + warm `b1` cache order (not yet re-run with non-zero weights or full LLM decode).
- **Self-hosting & manifests:** Phone `w7/kc_v8f` (`selfhost/jytronc_self.jyt`, `src=238c529306a9851e`): `s2 == s3 = d69fd578fe61fb1c` (`233,511 B`); live `s2.elf` reproduced `self_out.elf` (`4,106 B`, `d713796a4722232a`, `10.7 ms`). Phone `w7/jy_w7`: `s2 == s3 = aa346b11d17c0fd2` (`459,868 B`); W10.1 `jytronc.jy` `S2 == S3` (`515,568 B`, `c2d4115d...`). `manifests/claude_work_phone.sha256` (`410` files, `28,934,508 B`, `bad_hex=0`). Pre-edit backup: `.arena_backups/pre_v20/`.
- **Legacy LLM baseline (`jytron_llm_w10d.elf`, `828,153 B`):** `OLMoE` `RAW_4T` `32.68s`, `CHAT_6T_4T` `50.97s`, `RAW_8T` `28.97s`; 9-mod Q8_0-act `9/9 <= 5e-5` (`2736ba9d`).

## Estimated / Unproven / Deferred (NOT claimed done)
- End-to-end `.jyt` GGUF LLM runtime at parity with `jytron_llm_w10d.elf` (non-zero weights, multi-thread pool, chat) — deferred.
- `cpu0` `b3`/`b4` `1.38–1.48×` slowdown vs `v19` and `v19` `cpu7` `pure_sdot=10.45–15.26ms` vs `cpu0` `5.43–5.48ms` anomalous core behavior — uninvestigated.
- `OLMoE` `<|user|>\n` / `<|assistant|>\n` template tokenization (`lib/transformer_stream.jy:5222` literal fallback).
- `q5_0` / `q6_k` / `q4_k` `SDOT.4s` kernels; speculative decoding (`T=1`); energy (`mJ/token`); `selfhost/jytronc_self.jyt` v20 security/SDOT feature parity with C11 `kutupc`.
- Multi-file `[cap: file(...)]` (currently 1 sealed input file capability per `.jyt` program); `git push` intentionally NOT run.
