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

## Not Measured / Unproven & Git
- Real open MoE (`OLMoE`/`Qwen1.5-MoE`): `ölçülmedi` (>~1.13 GB RAM). Unproven: `8×/15×/20×`, `JQ4K==Q4_K_M`, `sdot_batch_opt >43.3%`, `spec-decode T=1` (`0.357×–0.683×`), full self-hosted `jyc2`, energy/joule.
- No push, no backups, no deletions, `video_2d` untouched. Dense VM vs ELF: `max_d=9.766e-04` (`max_rel=1.610e-06`, `PASS-POLY`).
