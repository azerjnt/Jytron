# Jytron %100 Saf-Jytron (Zero External Languages) Taşıma Planı

Hedef: Repodaki **tüm** dış dil kodunu (`83.748` satır `.c` / `.h` / `.py` / `.sh`, `jytron-pack-b/` dahil) **%100 saf Jytron**'a (önce **ARM64 Linux ELF64** maksimum hız) taşımak ve sonunda yalnızca derlenmiş saf-Jytron sabit nokta binary tohumu (`stage2.elf`, `sha256(stage2) == sha256(stage3)`) + saf `.jy` kaynaklarını bırakmak.

> **Kural:** Hiçbir C/Python dosyası, saf Jytron karşılığı yazılıp **birebir eşitlik (parity) testi + `stage2 == stage3` sabit nokta doğrulaması** geçmeden silinmez.
> **Not:** Bu plandaki önceki `S2==S3`, ELF boyutları, SHA değerleri ve agregat test sayıları Q2_K kaldırılmadan önceki tarihsel kayıtlardır. Güncel cleanup doğrulaması `JTQ1 / Q2_K format cleanup` bölümündedir.

## Envanter Özeti (Başlangıç: commit `570b8a2`)

| Katman | Dizin | Dış Dil (Satır) | Mevcut Saf Jytron | Hedef |
|---|---|---:|---:|---|
| Derleyici çekirdeği | `native/jytronc.h`, `native/jyasm.h`, `native/jytronc_dispatch.c` | `12.329` (`.c/.h`) | `8.892` (`selfhost/jytronc.jy`) | **Faz 1** |
| JTQ2 v3 / VQ2D-K16 | `native/jquant/*` (`jquant.h`, `jquant_vq2d.h`, `jquant_cli.c`, `gguf2jtq2.c`, `jtq2_export_bench.c`) | `2.889` (`.c/.h`) | `0` | **Faz 2** |
| VM + CLI + Model yöneticisi | `native/jytron.c`, `native/jytron_models.h`, `native/sha256.h`, `native/jy_iq3_tables.h` | `7.073` (`.c/.h`) | `0` | **Faz 3** |
| LLM / MoE standart jytronhaneler | `lib/*.jy`, `lib/std/*.jy`, `examples/*.jy` | `0` | `11.138` (`.jy`) | **Faz 3–4** (MoE optimizasyonu + VQ2D-K16 bağlantısı) |
| Jytron araç zinciri | `jytron/*.c`, `jytron/*.h` | `15.725` (`.c/.h`) | `6.226` (`.ktp/.jyt`) | **Faz 5** |
| Test koşucusu + paketleyici + kurucu | `tests/*.py`, `tests_v20/*.py`, `jytron_pkg/*.py`, `setup.py`, `install.sh` | `10.745` (`.py/.sh`) | `0` | **Faz 6** |
| Araştırma/araç arşivi | `jytron-pack-b/*` | `34.587` (`.py/.c/.sh`) | `5.104` (`.jy`) | **Faz 7** |
| **TOPLAM** | | **`83.748`** | **`31.360`** | |

## Fazlar ve İlerleme

### Faz 1 — Derleyici (`selfhost/jytronc.jy` v2.4) **[TAMAMLANDI — BIT-EXACT FIXED-POINT]**
- [x] Envanter ve tam satır/dosya sayımı (`SELFHOST_PORT_PLAN.md`).
- [x] **`O(1)` FNV-1a Hash Sembol Tabloları** (`glob_ht[8192]`, `arr_ht[2048]`, `fn_ht[2048]`, `loc_ht[512]` + generation tag + MAP_ANONYMOUS `ht_reset_all()` fast-path). Sentetik 80-global/40-fn stres testinde `HEAD O(N)` (`11.49M` komut, `32.33s`) vs `v2.4 O(1)` (`9.08M` komut, `22.04s`) -> **`1.27×` daha az ARM64 komutu, `1.47×` hızlı**.
- [x] **Kapasite genişletmeleri** (`tok_*=131072`, `lbl_pos=65536`, `fix_*=131072`, `fn_*=1024`, `fn_ht=2048`, `all_loc_*=16384`).
- [x] **`JTQ2 v3` (`VQ2D-K16`) tam ARM64 desteği (`71/71` `TR_EXPRS`):** `jc_jtq2_vq2d_prep_x`, `jc_jtq2_vq2d_4tile` (`sub32`/`sub16`/`ESC`), `jc_jtq2_vq2d_gemm_4tile`, `jc_jtq2_vq2d_gemm_run`, `jc_jtq2_pool_run`, `jtq2_matvec_mmap`, `gemm_mmap(ttype=100)`.
- [x] `S1` derleme doğrulaması: `tiny_v24.jy` (`rc=0`, out=`42`), `examples/hello.jy`, `selfhost/tests/test_sha256.jy` (`33,037 B`, `ALL PASSED 3/3`), `selfhost/tests/test_models.jy` (`25,032 B`, `ALL PASSED`).
- [x] **`TestPhase7SelfhostParity` 4/4 OK:** `test_p7_1` (`71/71`), `test_p7_2` (15 builtin + `Q8_0` 13/13 supported types), `test_p7_3` (`>256K` RO pool), `test_p7_4` (selfhost AOT `Q2_K`/type-10 rejection).
- [x] **`S0 -> S1 -> S2 == S3` BIT-EXACT SABİT NOKTA DOĞRULANDI (`/tmp/jy_boot24c/`):**
  - `stage1.elf`: `1,003,184 B`, `sha256=7e35bffc7c8d14897de9e05d778b0c3ea20111b9874f5e3fa583796da81a3372` (`0.05s`)
  - `stage2.elf`: `773,808 B`, `sha256=cb16f6f074c259b19cbccba2d73675fa6785fb6227b944c0e6d35c4d4a8c101d` (`663,136,563` steps, `1273.88s`, `%22.9` daha küçük!)
  - `stage3.elf`: `773,808 B`, `sha256=cb16f6f074c259b19cbccba2d73675fa6785fb6227b944c0e6d35c4d4a8c101d` (`541,238,312` steps, S1→S2'den `%18.4` daha az komut!)
  - **`cmp -s stage2.elf stage3.elf` → EXIT 0 (`FIXED-POINT PASS`)**
- [x] **`bootstrap_selfhost` `[VERIFY stage2.elf]` 6/6 ALL PASSED** (`hello`, `functions`, `arrays`, `comments_bits`, `all_arrays`, `sys_io`) + **7 ek saf-Jytron testi OK** (`test_sha256`, `test_models`, `test_jytron_math`, `jytron_fmt` byte-exact!).
- [x] **`stage2.elf` geniş kapsamlı sıfır-C derleme doğrulaması (25+ ELF64):** `gguf2jtq2.jy` (`283,129 B`, `usage` emu PASS `23.76M` steps), `export_bench.jy` (F16 baseline; Stage-1 AOT PASS `25690112`/`3512392`/`863`, `143,422 B` ELF), `jy_test.jy` (`493,117 B`), `cli.jy` (`58,507 B`, `check-name` `SAFE`), `jy_install.jy` (`37,127 B`), `jytronc.jy` (`233,639 B` → `dot_s4.elf` & `fact.elf` triple zero-C PASS), `vq2d.jy` (`126,977 B`), `selftest_vq2d.jy` (`151,704 B`), `jytron_vm.jy` (`45,057 B`, `rc=0`), `test_jytron_lsp.jy` (`12,537 B`, `PASS`), `jytron_dispatch` (`20,632 B`), `jytron_types` (`8,193 B`), `jytron_arm64_sdot` (`12,289 B`), `packb_audit` (`12,289 B`).
- [x] **Duplike sembol temizliği (`stage2.elf` `fail(923)` yakaladı, C sessizce yutuyordu!):** `selfhost/cli.jy` + `selfhost/jy_test.jy` duplike `pack8 mdl_q[256]` kaldırıldı; `selfhost/jytron/jytron_lsp.jy` `kl_src` → `klsp_src` ayrıldı (`selfhost/`+`lib/` `56` dosyada `0` duplike `array`/`pack8`/`fn`).
- [x] `native/jytronc.h` ile `selfhost/jytronc.jy` graph builtin'leri parity: `quality`, `read_bin_sha`, `embed8`, `rmsnorm`, `rmsnorm_e`, `quant8`, `lin8`, `rope`, `kv_write`, `gqa`, `silu_mul`, `softmax`, `add_f`, `topk_f` ve `argmax_f`. Mevcut self-host emission handler'ları zaten var; `mod=1/0` graph programı VM/native AOT/self-host AOT arasında sayısal toleransla (`1e-4`) PASS; `read_bin_sha`/`load` success + missing/short/bad-hash RC `0/4/5/6/6` exact PASS. Current `S0->S1` `1,163,042 B`, SHA `83b347f2987bc8c4e6632f780b5557481345517acd4e06ef9aac46b80cdb3245`; mevcut `S2==S3` `892,706 B`, SHA `ab59949b0d1793fa364ea038277a0650735756ea2d8c1aac7652dbe32ec7530f` byte-identical. Bu emulator tabanlı parity'dir; gerçek Linux AOT/self-host `execve` kanıtı değildir.
- [ ] Gerçek ARM64 `bq-uni-termux` üzerinde `stage2.elf` ve `VQ2D-K16` donanım hız testi (`NEON/SDOT`; repo private olduğundan cihaz doğrudan `git pull` yapamıyor).

### Faz 2 — Saf Jytron `jquant` (`selfhost/jquant/*.jy`) **[ÇEKİRDEK TAMAMLANDI — 22/22 SHA-256 EXACT]**
- [x] `selfhost/jquant/vq2d.jy` (1,127 satır): VQ2D-K16 codebook, Lloyd/k-means, auto-clip + Huber `4.0f`, sparse ESC FP16 outlier encoder.
- [x] `selfhost/jquant/gguf2jtq2.jy` (1,321 satır): **22/22 SHA-256 EXACT vs C** (`3/3` presets `j2/j2h/j2+`, `13/13` supported GGUF input types `F32..IQ4_XS` (removed `Q2_K`/type 10 is rejected), `5/5` `--dimp`/`--gptq` combos). Standalone ARM64 ELF: `336,377 B`.
- [x] `selfhost/jquant/selftest_vq2d.jy` (222 satır): `SELFTEST VQ2D ALL PASSED` (`180,376 B`).
- [x] `selfhost/jquant/iq3_tables.jy` (393 satır): `native/jy_iq3_tables.h` birebir saf Jytron tabloları (`44,844 B`).
- [x] `selfhost/jquant/cli.jy`: Saf Jytron `jquant` CLI (`--version`, `--help`, `presets`, `selftest`; `S2` derli `4,713 B` ELF, emu OK).
- [x] `selfhost/jquant/export_bench.jy`: Saf Jytron `jtq2_export_bench.c` RNG + `JTQ2 v3` (`72 B` header + `70/74 B` block) vs supported F16 baseline; removed `Q2_K`/type 10 is rejected (`3584×3584`: `25,690,112 B` vs `3,512,392 B`, `863` permille tasarruf).
- [ ] Legacy tANS (`j2-tans`) migration sonrası `native/jquant/*` temizliği.

### Faz 3 — Saf Jytron VM + CLI + Model Yöneticisi (`selfhost/*.jy`) **[DEVAM EDİYOR]**
- [x] `selfhost/sha256.jy` (228 satır): FIPS 180-4 SHA-256 (`3/3` test vectors, `S1`/`S2` derli + emu pass).
- [x] `selfhost/models.jy` (197 satır): 12-model katalog + `mdl_safe_name`/`mdl_is_hex64`/`mdl_print_catalog` (`S1`/`S2` derli + emu pass).
- [x] `selfhost/cli.jy` (159+ satır): Birleşik saf Jytron CLI (`--version`, `--help`, `models`, `sha256 <file> [out_hex_file]`, `check-name`), `sha256sum` exact match (`66,699 B`).
- [x] `selfhost/jytron_dispatch.jy`: `native/jytronc_dispatch.c` (`97` satır) birebir saf Jytron yönlendirici (`.jyt`/`.ktp`, `.jy`, karışık bayrak reddi, `build_sibling`; `S2`: `20,632 B`).
- [x] `selfhost/jytron_vm.jy` (v4 core + Phase 3 standard ops): Saf Jytron bytecode VM çekirdeği (int, bitwise/shift, heap array, `vm_mem` byte buffer, IEEE-754 `f64` operations; saf tamsayı restoring `vm_f64_sqrt_bits` **`5,021/5,021` 0-ULP bit-exact** + underflow/`NaN` trap). Phase 3 standard ops: bounded `STR_LEN`/`STR_EQ`/`STR_COPY`/`STR_FIND`, file open/read/write/size/close + whole-file read/write, and integer `SUM_I64`/`DOT_I64`; native source VM, native AOT ve self-host Stage 2 AOT `TEST JYTRON VM STD ALL PASSED`. `F64_TO_I64` i64 sınırları self-host lexer'ın büyük ondalık literal taşmasını önlemek için exact IEEE-754 bit desenleriyle (`0x43E0000000000000`) ifade edildi; normal conversion ve iki sınır regresyonu `test_jytron_vm_std.jy` ile, NaN trap ise unified `jy_test.jy` ile üç çalışma modunda doğrulandı.
- [ ] Kalan native builtin parity (float/vector yüzeyi), self-host lexer büyük ondalık float literal parity ve model downloader/runner. Gerçek ARM64 cihaz/enerji/termal doğrulaması hâlâ açık.
- [x] `execve` dispatcher/emission: native VM gerçek Linux child/empty/`x`/`env-ok` RC=0, bad path `-2`; C AOT + saf `jytronc.jy` tampon ABI ve saf `jd_exec` sibling dispatch. Custom-emu AOT/self sonuçları host-mediated olup gerçek Linux kanıtı sayılmaz.
- [ ] Gerçek Linux AOT ve self-host `execve` syscall 221 doğrulaması (uygun gerçek AArch64 runner/device gerektirir).
- [x] Pure-Jytron model yöneticisi ve birleşik CLI: deterministik `test_model_manager.jy` native kaynak, native AOT ve self-host AOT'ta `TEST MODEL MANAGER ALL PASSED`; native kaynak CLI pull/rm/run başarısız durum matrisi geçiyor (başarı 0, hata 1, reddedilen indirmelerde cache kalmıyor).
- [x] Üst düzey `return <status>`: native kaynak, C AOT ve self-host AOT arasında düşük 8 bit proses çıkış durumu paritesi; `tests/test_top_level_return.py` üç çalışma modunu da doğruluyor.
- [x] Top-level return compiler değişikliğinden sonraki yeni sabit nokta: **Stage-2 == Stage-3**, her ikisi **921,383 B**, SHA-256 `896f172963983d05388d28df3c7414724476edd2ecb54a381a332704ec340c75` (`S1->S2`: 810,922,278 adım; `S2->S3`: 662,110,873 adım). Stage-2 derli model manager ve CLI regresyonları geçti; Stage-2 derli lexer ELF'i önceki exact-lexer artefaktıyla byte-identical; bootstrap verification **6/6 PASSED**.
- [ ] Gerçek ARM64 engine auto-compilation açık kalıyor. Custom emulator `clone` davranışı `-EAGAIN` döndürdüğü için cache kurulumunun AOT/emülatör sonuçları gerçek `execve` kanıtı sayılmaz.

### Faz 4 — Optimize MoE & LLM Motoru (`lib/*.jy`)
- [x] `lib/transformer_stream.jy`: `JTQ2 v3 / VQ2D-K16` (`ttype=100`) prefetch tahmini `(cols+3)/4` → `((cols+255)/256)*80` düzeltildi; `ts_stream_lm_head_batch` için chunked `lo+v0*rb_lm` (`v0>0`) JTQ2 blob bozulma guard'ı eklendi (`test_jtq2.py` 8/8 OK).
- [x] `lib/stream_moe.jy` (v2): Scan-resistant **hibrit LRU/LFU** expert cache (`moe_cache_get_hybrid`, `sm_slot_freq[16]`, `moe_cache_hit_rate_permille`, `pinned_saves`) + **`moe_topk_route`** + **`moe_prefetch_plan`** (cache'de olmayan top-k expert listesi) + **`moe_batched_route`** (N-token expert yük dengesi).
- [x] `lib/joe.jy`: sıfırdan saf-Jytron JoE router; full-softmax → top-k, isteğe bağlı selected-space renormalization ve kapasite sınırlı batch routing. `stream_moe.jy` top-k yolu JoE'ye delegate ediyor; cache/prefetch API'si korundu.
- [x] `lib/transformer_stream.jy`: `{arch}.expert_weights_norm` GGUF Boolean metadata parsing; explicit key KV sırasından bağımsız, mimari varsayılanından öncelikli. OLMoE chat-format bayrağı ile MoE normalization durumu `ts_moe_cfg` ile ayrıldı. `selfhost/tests/test_moe_metadata.jy` yedi sentetik GGUF durumunda geçti.
- [ ] `ts_stream_moe_layer` içindeki router bloğunu da JoE'ye delegate etmek; iki routing yolunun numeric parity testini tamamlamak.
- [ ] Gerçek `madvise` prefetch + batched expert GEMM; `VQ2D-K16` ARM64 çekirdeğini `0.72 ms` C `-O3` sınırına yaklaştırma.

### Faz 5 — Saf Jytron Jytron (`selfhost/jytron/*.jy`) **[DEVAM EDİYOR — 15 MODÜL BIT-EXACT]**
- [x] `selfhost/jytron/jytron_fmt.jy` (261 satır): **`32/32` EXACT BYTE-FOR-BYTE PARITY** vs `jytron/jytron_fmt.c` (`jytronc_self.ktp` `116,153 B` dahil, `24,807 B` ELF, `S2`: `20,711 B`, emu pass).
- [x] `selfhost/jytron/jytron_pkg.jy` (853 satır): **`jytron.lock` EXACT MATCH** vs `jytron/jytron_pkg.c`, `verify` emu pass (`119,529 B` ELF, `selfhost/sha256.jy` yeniden kullanıldı).
- [x] `selfhost/jytron/jytron_math.jy` (74 satır): IEEE-754 bit-exact `sin/cos/sqrt` (`TEST JYTRON MATH ALL PASSED`, `16,486 B` ELF, `S2`: `12,390 B`, emu pass).
- [x] `selfhost/jytron/jytron_seccomp.jy` (188 satır): **`1,024 / 1,024` BIT-FOR-BIT SHA-256 PARITY** (`2f677402d5b4f5d2...`, `57,385 B` ELF).
- [x] `selfhost/jytron/jytron_assets.jy` (766 satır): CRC-32 + PNG/WAV header + HTML/JSON escape + 5×7 font **`BIT-FOR-BIT SHA-256 PARITY`** (`84bfe53d063e3d95...`, `135,201 B` ELF).
- [x] `selfhost/jytron/jytron_opt.jy`: AST optimizer (double-neg, algebra, pow2 strength, dead 3-pole arm, builtin constant folding; `TEST JYTRON OPT ALL PASSED`, `61,613 B` ELF, emu pass).
- [x] `selfhost/jytron/jytron_wgsl.jy`: WebGPU WGSL 3-pole `select()` emitter (**byte-for-byte exact** vs `jytron/jytron_wgsl.h`, `73,763 B` ELF).
- [x] `selfhost/jytron/jytron_lsp.jy`: Static security/syntax diagnostic scanner (`TEST JYTRON LSP ALL PASSED`, `12,537 B` ELF, emu pass).
- [x] `selfhost/jytron/jytron_wayland.jy`: Wayland AF_UNIX wire-protocol packet builder (**SHA-256 exact** `b8e13b054912953c...`, `45,114 B` ELF, emu pass).
- [x] `selfhost/jytron/jytron_types.jy`: Simetrik `s4`/`s8` clamp/check/pack/unpack (`S2`: `8,193 B`).
- [x] `selfhost/jytron/jytron_arm64_enc.jy`: **37/37** AArch64 instruction encoders (**SHA-256 exact** vs `native/jyasm.h`, `e8713dbf9d94e4c5...`, **40/40** sınır değer testi exact, `73,764 B` ELF, `S2`: `28,673 B`).
- [x] `selfhost/jytron/jytron_arm64_sdot.jy`: **16/16** AArch64 NEON/FP32/SHA-256 Crypto encoder (**SHA-256 exact** vs `native/jyasm.h`, `63af6a62f26893ad...`, `S2`: `12,289 B`).
- [x] `selfhost/jytron/jytron_lex.jy`: Jytron `.ktp` tokenizer (`jytronc.c` kurallarıyla birebir; `30/30` repo `.ktp` dosyasında **`37,581/37,581` token-by-token exact**, `S2`: `28,673 B`, emu PASS).
- [x] `selfhost/jytron/jytron_elf.jy`: Saf Jytron W^X AArch64 ELF64 assembler & writer (`PT_LOAD PF_R|PF_X` + page-aligned `PF_R`, 0 libc, 0 RWX, `INT64_MIN` güvenli `ke_load_i64`, `chmod_exec`, `S2`: `57,345 B`).
- [x] `selfhost/jytron/jytron_jyt.jy` (v3): Saf Jytron Jytron -> AArch64 W^X ELF64 derleyicisi (`299,185 B` ELF, `test_jytronc.elf` `12/12` PASS). **7/29** gerçek `.ktp` örneği (`hello`, `hello_sealed`, `loop_sum` `428 B`, `pole` branchless `CSEL` `4,112 B`, `fact` recursive `BL/RET` `520 B`, `dot_s4` `s4[16]` + `(w * x) -> sum` + postfix 3-pole `-> @out` `4,144 B` `-131\nzit\n`, **`stdin_pole` `@in`/`@0`/`@giris` `4,117 B` `13/13` EXACT vs C** incl. `INT64_MAX`/`INT64_MIN`/overflow/invalid) + `s4 <- @in` runtime `exit 8` + `5/5` negatif kanal reddi.
- [ ] `jytronc.jy` v4: kalan `22/29` `.ktp` örneği (`canvas`/PNG/WAV, `http`/Wayland, `seccomp` sandbox, `jytronc_self.ktp`, x86_64/WASM32 backend'leri).

### Faz 6 — Saf Jytron Test Koşucusu & Paketleyici (`selfhost/jy_test.jy`, `selfhost/jy_install.jy`) **[ÇEKİRDEK TAMAMLANDI]**
- [x] `selfhost/jy_test.jy`: Birleşik sıfır-Python/sıfır-C test suite; güncel VM ile native source, native AOT ve self-host Stage-2 AOT **`22/22 PASSED, 0 FAILED`** (self-host runtime `403,078,161` adım; native AOT `518,723,491` adım).
- [x] `selfhost/jy_install.jy`: Saf Jytron release manifest & SHA-256 bütünlük doğrulayıcı (**`10/10 VERIFIED, MISSING: 0, 431,275 B`**).
- [ ] Kalan `tests/*.py`, `tests_v20/*.py`, `jytron_pkg/*.py`, `setup.py`, `install.sh` tam karşılıkları.

### Faz 7 — `jytron-pack-b/` Taşıma & Son Temizlik **[BAŞLADI]**
- [x] `selfhost/packb_audit.jy`: Saf Jytron dosya/yedek/dış-dil sınıflandırıcı (`10/10` exact, `S2`: `12,289 B`).
- [ ] Eski Python/C/Shell araçları/benchmark'ları saf Jytron'a taşınır; `.bak2..17` yedekleri temizlenir (yalnız parity tamamlandıktan sonra).

## JTQ1 / Q2_K format cleanup **[TAMAMLANDI]**

- GGML `Q2_K` tensor type 10 is removed from native VM/AOT dispatch, selfhost type mapping, native and selfhost converters, benchmarks, and public documentation. `gemm_mmap`/`qkv_mmap` reject it by returning `0` without writing output; converters exit nonzero. It is never redirected to another quantization format.
- `native/jquant/jtq2_export_bench.c` and `selfhost/jquant/export_bench.jy` now use F16 as the supported baseline. The native exporter was run successfully; the selfhost layout check reports `25690112`, `3512392`, and `863` permille.
- `lib/jtq.jy` JTQ1 types 101–104 and flattened MoE expert dimensions remain in scope. VM and ARM64 AOT probes cover flattened expert ranges; converter rejection and selfhost AOT rejection are covered by regression tests.
- Current post-removal bootstrap (`/tmp/jytron_q2k_bootstrap_2b`): `stage1.elf` is 1,323,664 B (`sha256=bae7b7dd34303f0f50e3e08ee2f13878cb41140b09e8ed6840824df08d42a6eb`); **`stage2.elf == stage3.elf` is 1,045,136 B** (`sha256=e93e0886c3e7d3549b16c3825c2110ae293afbbae493286675528e29ea01ed40`). S1->S2 took 978,383,683 steps/2517.27s; S2->S3 took 802,293,916 steps/3147.31s. `bootstrap_selfhost.py verify` passed **6/6 ALL PASSED**. Earlier `S2==S3` artifacts and sizes remain historical pre-removal records.
- Compiler label slot `st[57]` is reserved and unallocated after removing the Q2_K matvec helper and its blob binding. The precompiled-helper diff removes only that helper and the mode-8 dispatch; all remaining references in that helper blob resolve and no `st[57]` references remain. This compiler-label slot is separate from stream-state `ts_st[57]`. GGUF metadata value-size `10`, `mv_mode == 10` (IQ4_XS), and `ts_st[57]` were not confused with tensor type 10 or changed by this cleanup.
- Verification: `test_jtq2.py` (8/8), `test_phase2.py` (6/6), the combined Phase 4/5/6 run (11/11 in 319.813s), and full `test_phase7.py` (4/4 in 739.862s, including the extended selfhost QKV rejection test) passed. Phase 6 checks both removed type 10 and unsupported type 19 without writing output. Permanent VM, native AOT, and selfhost AOT QKV regression coverage returns `0` and preserves the `123.0`/`456.0`/`789.0` output sentinels. `test_selfhost_phases.py` passed 77 checks in VM and native AOT; `test_mini_llm_gguf.py`, `test_wayland_mock.py`, `make -C native test`, and `jquant selftest` also passed. The 1,000,000-row-offset array, maximum valid row index 999,999 (accepted in VM and native AOT; index 1,000,000 rejected), bounds hardening, supported-format parity, and flattened MoE expert dimensions are preserved.
- Include handling was audited and regression-tested without adding a native fallback: tests that concatenate `transformer_stream.jy` or `stream_moe.jy` now rewrite their `joe.jy`/`jtq.jy` includes to absolute repository paths through `tests/jy_test_utils.py` or the equivalent local test helper. The former native include fallback remains removed.
