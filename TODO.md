# Jytron — Yapılacaklar Listesi (TODO)

> Son güncelleme: 2026-12-22  
> Dal: `arena/1e013b28-jytron` (PR açık; mevcut değişiklikler henüz commit edilmedi)

---

## ✅ Tamamlananlar ve Doğrulananlar

- [x] **Faz 0 — Saf C11 Runtime & AOT (`native/`):** Sıfır Python bağımlılığı, C11 VM (`jytron`), C11 zero-libc ARM64 ELF64 derleyici (`jytronc` / `jytron build`), strict W^X, `OP_LOAD_BIN` taşma kontrolü (`rc=5`), `ASan+UBSan` temiz, `make -C native test` ve `unittest` (`7/7 OK`).
- [x] **Self-Hosting (`selfhost/jytronc.jy`):** Sıfır Python / C11 / libc ile sabit nokta (`stage2.elf == stage3.elf`, `303,704 B`, `sha256=d4de3e03798842e0953c5887ee09b704be48f7200e101d5823f4a2071d7b9931`), hem emülatörde hem **gerçek 8 çekirdekli `aarch64` telefonda (`bq-uni-termux`)** doğrulandı (`S1->S2=97.2 ms`, `S2->S3=98.6 ms`).
- [x] **Faz 1 (`lib/sys_ram.jy`, `lib/jq4k.jy`):** IEEE-754 `f16`/`f32` çözümleyicileri, `/proc/meminfo` & `/sys/devices/system/cpu/online` okuyucuları (gerçek telefonda `MemTotal=5,889,036 kB`, `MemAvailable=1,677,500 kB`, `8` çekirdek), `JQ4K` (`asym64`/`sym32`) + NEON `SDOT.4s` matvec.
- [x] **Faz 2 (`lib/stream_moe.jy`):** `SYS_pread64` satır satır streaming matvec ve MoE LRU uzman önbelleği.
- [x] **Faz 3 (`lib/gguf_bpe.jy`):** `GGUF` v2/v3 parser (`QKV bias`, untied `lm_head`, sınır/alignment güvenlik kontrolleri) + byte-level BPE encode/decode.
- [x] **Faz 1–3 gerçek telefon doğrulaması:** `77/77` kontrol PASS (`max_jq4k_err=4.12e-07`).
- [x] **İlk `clone`/`futex` `dot_i8_mt` (`native/jytronc.h`, `selfhost/jytronc.jy`):** Doğruluk PASS (gerçek telefonda `n=0..16384`, `-128*-128`, `1/2/4/8T`); `16 MiB × 2` DRAM benchmark'ında `1T=3.835 ms (8.75 GB/s)` -> `2T=2.848 ms (11.78 GB/s, 1.35×)`.
- [x] **Mini-LLM uçtan uca GGUF runner (`lib/transformer.jy`):** `mini.gguf` (`22,048 B`, 2L, `d=16`, QKV bias, untied `lm_head`) gerçek telefonda derleme `31.9 ms`, çalışma `17.68 ms`, `prompt=[0, 6, 4]`, `gen=[6, 2]`, `max_logit_err=1.14e-06`.

---

## [ ] Kalan Fazlar

### Faz 4 — Performans, Çok Çekirdek & Gerçek Ölçekli LLM
- [x] **Kalıcı `futex`-parked thread havuzu (8 slot, `native/jytronc.h` + `selfhost/jytronc.jy`):** 8-slot `SYS_mmap` + `SYS_clone` + hybrid `spin(1024)+YIELD+futex` havuzu, `65536 B` chunked 4× `SDOT` + `add.4s` reduction, ve **gerçek telefon `SYS_exit_group(94)` düzeltmesi** (`S3==S4` `311,896 B`, `sha256=929034f7...`, `WC_65K` `1073741824`, `ODD_5003` `60001`, `W3_FIN_PHONE_DONE=OK`).
  - Not: Loop füzyonu/iş çalma (work-stealing) henüz `jytronc`'ta yok; big.LITTLE `bq-uni-termux` üzerinde `262K×1000` `T=1` `53.81 ms` vs `T=8` `149.67 ms (0.36×)` ve `4M×50` `T=1` `66.75 ms` vs `T=4` `81.33 ms (0.82×)` (bkz. `PROGRESS.md`).
- [x] **`dot_i8_mt` döngü füzyonu + dinamik iş çalma (`jytronc`):** `dot_i8_mt_rep` (`LDAXR`/`STLXR` tek-bariyer dinamik iş çalma + `ja_add_i(14, 31, 0)` `SP` düzeltmesi, `native/jytron.c` + `native/jytronc.h` + `selfhost/jytronc.jy` `sha256=76f0945d...`). Gerçek 8 çekirdekli `aarch64` telefonda **`S3 == S4`** (`320,101 B`, `sha256=a0c4f858...`), **`262K×1000` `T=8` `17.28 ms` (`15.17 GMAC/s`, `3.02×` vs `1t`, `8.66×` hızlı vs Wave 3 `149.67 ms`)**, **`4M×50` `T=8` `30.79 ms` (`6.81 GMAC/s`, `1.75×`)**, `W4A_PHONE_DONE=OK`.
- [x] **Gerçek `nproc()` implementasyonu (`native/jytronc.h` + `selfhost/jytronc.jy`):** Sabit `1` yerine `SYS_sched_getaffinity(0, 16, mask)` (`123`) + popcount ile gerçek çekirdek sayısını döndürür (gerçek telefonda **`8`**, `arm64_emu.py` syscall `123` + `test_v21_jytronc_nproc_syscall`).
- [x] **Monotonik saat (`clock_ns`) builtin'i (`native/jytronc.h` + `selfhost/jytronc.jy`):** `SYS_clock_gettime(CLOCK_MONOTONIC)` ile süreç içi hassas benchmark ölçümü (gerçek telefonda `W3_FIN_PHONE_DONE=OK`).
- [x] **VM ↔ AOT `pack` / `pack8` sıfırlama/dolgu paritesi:** `pack` (4-bit offset-binary ham `0x77` = mantıksal `0`) ve `pack8` (`0x00`) `test_w4_pack_init_parity` ile VM ve AOT üzerinde doğrulandı (`ASan+UBSan` dahil).
- [x] **Büyük GGUF modelleri için streaming Transformer (`lib/transformer_stream.jy`, `sha256=f813f03b...`):** `64 KB` tampon sınırı olmadan `128 KB` `SYS_pread64` penceresi ve `< 2.5 MB` sabit RAM ile `F32`/`F16`/`Q8_0` desteği. Gerçek 8 çekirdekli `aarch64` telefonda `s4.elf` ile derlenip doğrulandı: `SmolLM2-135M-Instruct-f16.gguf` (`270.9 MB`, Layer-0 FFN `736.80 ms`, `max_diff=7.96e-07`) ve `SmolLM2-360M-Instruct-Q8_0.gguf` (`386.4 MB`, Layer-0 FFN `1241.13 ms`, `max_diff=8.49e-07`), `W4B_PHONE_DONE=OK`.
- [ ] **Gerçek açık MoE modeli benchmark'ı:** `OLMoE` / `Qwen1.5-MoE` veya bellek bütçesine sığan açık MoE modeli ile RAM-bütçeli LRU streaming ölçümü (`tok/s`, cache hit oranı, `cold` vs `warm`).
- [ ] **Spekülatif çözümleme (T=1 gerçek kazanç araştırması) ve çekirdek füzyonu:** `RMSNorm + Q8`, `SwiGLU + Q8`, `QKV` tek geçiş füzyonları ile DRAM geçişlerini ve CPU/enerji tüketimini düşür.
- [ ] **Enerji / joule ve ısı (throttling) ölçümü:** Telefonda token başına mJ ve uzun koşu termal kararlılık ölçümü.
- [ ] **Platform backend'leri (opsiyonel):** `x86-64` (AVX2 / AVX-512 VNNI) ve `Apple Silicon` (Mach-O ARM64) native kod üreticileri.
- [ ] **Gelişmiş `selfhost` derleyici özellikleri:** Çoklu dosya `import`, dinamik `arena` ayırıcı, tam `str`/`list`/`dict` tipleri, `262,144 B` kaynak tampon sınırını kaldırma.

### Faz 5 — Yeni Orijinal Programlama Dili: **Kutup (`.ktp`)**
- [x] **Tasarım belgesi (`LANG_SPEC.md`) + Tam Genel Amaçlı Mimari (`LANG_ARCH.md`):**
  - Python/C/Rust kopyası olmayan özgün sözdizimi (`"hello world\n" -> @1`, `print(...)` ve `if/else` yok!).
  - **Kademeli Mühür (Progressive Seal):** Başlıksız kolay mod + isteğe bağlı `[cap: ...]` kilitli mod + `--seal` otomatik mühür üretimi (`hello.elf == hello_sealed.elf`, `4,108 B`, `sha256=31f7af703ba7c009...`).
  - Çizim, 2D/3D oyun, web sitesi (backend `@net` + frontend `wasm32`), sistem programlama, AI/LLM, modül güvenliği ve `seccomp-bpf`/`Landlock` mimarisi `LANG_ARCH.md` içinde tanımlandı.
- [x] **v0.1 + v0.2.0 derleyici ve test paketi (`kutup/kutupc.c`, `tests/test_kutup.py`):**
  - `native/jyasm.h` ve `native/sha256.h` üzerinde strict W^X zero-libc ARM64 ELF64 çıktısı (`loop_sum.elf` **`356 B`**, `fact.elf` **`596 B`**, `game_tick.elf` **`868 B`**, `draw_scene.elf` **`4,119 B`**, `rtsha.elf` **`4,392 B`**).
  - `rule` (sınırlı özyineleme, `BL`/`RET`, `rc=8`), `state` + `expr -> state`, `0..N | i ->` döngüleri (iç içe destekli), `canvas[W, H]` + `(x, y, r, g, b) -> img` + `out_file("*.ppm")` (`scene_preview.png`), `@0`/`@in` (`rc=9`), `NEON SDOT.4s`, `CSEL`, **çalışma zamanı FIPS 180-4 SHA-256 doğrulama (`rc=7`)** ve `-8` nibble reddi (`rc=6`).
  - `-Wall -Wextra -Wshadow -Werror` + `ASan+UBSan` temiz; `tests/test_jytron.py` + `tests/test_kutup.py` **`14/14 OK`** (22 negatif güvenlik/sözdizimi reddi dahil).
- [x] **Gerçek 8 çekirdekli `aarch64` telefon doğrulaması (`bq-uni-termux`, iş `b1d00b3a-2a25-4143-9794-3d2427ba0fe1`):**
  - **`ALL_KUTUP_PHONE_CHECKS=17/17 PASS`** (hello, seal zero-overhead, CSEL, SDOT.4s, fact, loop_sum, game_tick, `@in` stdin, `rtsha` geçerli/tamper `rc=7`, `bad_neg8` `rc=6`, `draw_scene.elf` `12,301 B` `sha256=185495d572e6a74c`).
  - `sdot_bench.elf` (`s4[4096] × 1000` = `4.096M MAC`): `spawn=4.10 ms`, `total=5.02 ms`, `net=0.92 ms` (**`4.44 GMAC/s`** tek çekirdek!).
- [x] **v0.3–v1.0 (Linux `x86_64`, `wasm32`/`web`, `wgsl`, ve gerçek `aarch64` telefon doğrulandı):**
  - `f64`/`f32`/`u8`/`i32`/`u64`/`str`, `html_escape`, `table[N]` SoA ECS, reaktif `cell`, `frame` O(1) arena, `tick`, `audio[N]` (RIFF WAV 44.1kHz), `bytes[N]` (sıfır temizlemeli), alt-bant `-7..7` eşleme, `use` sıfır-yetkili modüller (`..` reddi, göreceli yol + SHA-256), `serve req -> @net` HTTP/1.1 TCP sunucu, `[cap: sandbox, cpu_sec, cpu 1..8, net(...), region, gpu]` (`seccomp-bpf` + `RLIMIT_CPU` + kalıcı `clone`/`futex` NEON `SDOT.4s` havuzu).
  - Beş hedef: `aarch64`, `x86_64` (`hello` `4,108 B`, `loop_sum` `371 B`, `mod_main` `344 B`, `math_f64` `4,135 B`, `png_scene` `4,109 B`, `synth_wav` `4,152 B`, `sandbox_demo` `4,195 B`, `http_hello` `4,797 B`), `wasm32` (`draw_scene.wasm` `853 B`, `math_f64.wasm` `260 B`, `ecs_table.wasm` `500 B`), `web`, `wgsl`.
  - Araçlar (`-Wall -Wextra -Wshadow -Werror`): `kutup-fmt`, `kutup-pkg` (`kutup.lock`, SHA-256 `rc=7`, `cap-diff` `rc=2`), `kutup-lsp` (stdio JSON-RPC 2.0).
  - **Üç mimari birebir parite:** `draw_scene` PPM `185495d572e6a74c` (`aarch64` = `x86_64` = `wasm32`); `png_scene` RFC 2083 PNG `577f75cfd9fe73d2` (`aarch64` = `x86_64`, tüm CRC-32 + Adler-32 + zlib `OK`).
  - **Gerçek 8 çekirdekli `aarch64` telefon (`bq-uni-termux`, `kutup_v10`):** `12/12` işlevsel test **`PASS`** (`draw_scene`, `math_f64`, `ecs_table`, `mod_main` `348 B`, `png_scene3` `577f75cfd9fe73d2` `30.25ms`, `synth_wav` `7.48ms`, `sandbox_seccomp` `8.07ms`, `http_hello` canlı `HTTP 200`, `pool_bench_4k_cpu4` `74419000`, `pb_16k_1c` `10.97ms` vs `pb_16k_4c` `72.59ms` **doğru ama `0.15×`** — `16K` elemanda `futex` uyku/uyandırma maliyeti baskın!, `kutupc_self2` deterministik `eebadf99117cdd82` -> çalışan `512 B` çocuk ELF `'merhaba oz-barindirma\n'`).
- [x] **v2.0.0 "Full-Stack Zero-Libc" (5 hedef + gerçek 8 çekirdekli `aarch64` telefon doğrulandı):**
  - **AST optimizer (`kutup_opt.h`):** Sabit katlama (`EXPR_INT`/`EXPR_FLOAT`/`EXPR_NEG`/builtin), cebirsel sadeleştirme, 2'nin kuvveti güç indirgeme, ölü 3-kutuplu dal silme — **5/5 hedefte** birebir `--report` çıktısı (`kutupc opt: folded=8 algebra=2 strength=1 dead_arms=1`).
  - **Sıfır-libm matematik & grafik:** `km_{sqrt,sin,cos}`, tamponlu PNG + CRC-32 tablo + ertelenmiş Adler-32, `SYS_mmap` büyük arena (`>= 65536 B`), `KA_FONT5X7` metin & çizgi çizimi (`line`, `text`), `zero_buf`, `clock_ns`, `nproc` (`SYS_sched_getaffinity`), `SYS_pread64` sabit bellekli akış (`v2_stream_pread`).
  - **Güvenlik & ağ:** Landlock + `setrlimit` + `seccomp-bpf` (`sandbox_demo`), HTTP/1.1 sunucu (`serve_net`, güvenlik başlıkları, `json_escape`, `POST`, `404`) + istemci (`http_get`), AVX2 / NEON `SDOT.4s` 8-slot `clone`/`futex` havuzu (`pool_min=65536`).
  - **Düzeltilen regresyonlar:** `kutup_wasm.h` (`0xAA`→`0xB0`, `WVar.is_bytes`/`bytes_len`, `max_mem_cursor`), `kutup_x64.h` (`xcg_emit_read_stdin_fn` `0x43`→`0x42` `REX.X` hatası, `STMT_MATCH_OUT_STR` `s->chan` yönlendirmesi), `kutup_wgsl.h` (`KutupCanvasParams` `time`/`_pad`/`uv`), `kutupc.c` (`EXPR_STR_LEN` `VAR_BYTES`, tüm hedeflerde `kutupc opt:`).
  - **Doğrulama:**
    - **Üç PNG `x86_64 == aarch64` (gerçek telefon) bit-exact parite:** `png_scene` `577f75cfd9fe73d2` (`64×64`, `12,420 B`, telefonda `30.25 ms` -> **`6.75 ms`, `4.48×` hızlanma!**), `v2_gfx_hud` `237004b2bf428750` (`128×64`, `24,708 B`, telefonda `6.47 ms`), `v2_big_canvas` `9c4d8614bafca448` (`512×512`, `787,072 B`, telefonda `20.11 ms`).
    - **Gerçek 8 çekirdekli `aarch64` telefon (`bq-uni-termux`, `run_v20.py`, `ALL_PHONE_V2_DONE=OK`):** `12/12` ELF PASS (`v2_math`, `v2_frames` `nproc=8`, `v2_stream_pread`, `sandbox_demo`, 3 PNG, canlı `http` `:18082` + client `b0=75` + `nosniff` + JSON escape + `POST` + `404`, `sdot_1t` `46.81 ms` = **`5.60 GMAC/s`** — v0.2 `4.44 GMAC/s`'e göre `+26%`). Not: `sdot_4t` (`110.68 ms`) ve `sdot_8t` (`125.85 ms`) doğru (`4631209000`) ancak **1000 dış döngü × big.LITTLE `futex` bariyer gecikmesi** yüzünden `1t`'den yavaş; dış döngüyü worker içine taşımak (1000 bariyer yerine 1 bariyer) v2.1 hedefidir.
    - **`x86_64`:** `26/27` örnek PASS (sadece harici `.s4` yolu isteyen `vec_from_file`/`pool_bench` ayrı), `v2_avx2_pool` `5.70 ms` (`46.03 GMAC/s`, 2 vCPU), `stdin_pole` `+3/0/-7/""/abc` PASS, `ASan+UBSan` temiz (`kutupc_asan`).
    - **`wasm32` (Node `v22.22.3`):** `12/12` PASS; **`wgsl`:** `png_scene.wgsl` + `v2_math.wgsl` geçerli.
  - **Kısıt ve kalan işler (dürüst not):** (1) `kutup/selfhost/kutupc_self.ktp` tam çok-hedefli C derleyicisinin değil, dize -> AArch64 ELF64 alt-küme derleyicisinin öz-barındırma çekirdeğidir; (2) Apple Silicon Mach-O ve SPIR-V çalıştırması, Android `ANativeWindow` / Linux Wayland pencere katmanı ve fiziksel GPU Vulkan/WebGPU koşusu ayrı donanım/OS gerektirir.
- [x] **v2.1.0 (`futex` bariyer düzeltmesi + `shape` + `json_int`/`find_byte` + `macho`/`spirv` yapısal üreticiler):**
  - **Wave 1 `futex` bariyer & `SDOT` düzeltmesi (gerçek 8 çekirdekli `aarch64` telefon `bq-uni-termux`, `W1_PHONE_DONE=OK`, `N=262,144 × 1,000`, `acc=4631209000`):**
    - `sdot_1t`: `46.81 ms` -> **`43.55 ms` (`6.02 GMAC/s`)**; `sdot_2t`: **`28.54 ms` (`9.19 GMAC/s`, `1.53×`)**.
    - `sdot_4t` (füzyonsuz): `110.68 ms` -> **`36.76 ms` (`7.13 GMAC/s`, `3.01×`, `1t`'den hızlı!)**.
    - `sdot_4t` (füzyonlu): `110.68 ms` -> **`18.15 ms` (`14.44 GMAC/s`, `6.10×`, `2.40×` vs `1t`)**.
    - `sdot_8t` (füzyonlu): `125.85 ms` -> **`11.45 ms` (`22.89 GMAC/s`, `10.99×`, `3.80×` vs `1t`)**.
    - `x86_64` (2 vCPU, AVX2): `x64_1t=8.30 ms (31.57 GMAC/s)`, `x64_2t_unfused=5.21 ms (50.33 GMAC/s)`, `x64_2t_fused=4.34 ms (60.42 GMAC/s, 1.91×)`.
  - **Wave 2 (`kutup/kutup_types.h`, `kutupc.c`, `kutup_x64.h`, `kutup_{arm64,x64}_ext.h`, `kutup_targets_extra.h`):**
    - Etiketli birleşimler (`shape`) + tükenir eşleme (`v21_shape_match.ktp` -> `84, ping, -7`; eksik varyant `aarch64` ve `x86_64`'te reddedildi).
    - Sıfır-libc `find_byte(buf, b)` + `json_int(buf, "key")` (`v21_json_bytes.ktp` -> `5, -1, 1, -12, 4200, 0`).
    - `--target macho` (`arm64-darwin` Mach-O 64-bit, `16,384 B`, `MH_MAGIC_64`, `LC_MAIN`+`LC_UUID`, `svc #0x80`, `runtime_verified=no`) ve `--target spirv` (Khronos SPIR-V 1.0, `412 B`, `103` word, `runtime_verified=no`).
    - **Gerçek 8 çekirdekli `aarch64` telefon (`bq-uni-termux`, `kutup_v21/run_v21.py`, `exit_code=0`, `V21_PHONE_DONE=OK`):** `v21_shape_match.a64` -> `84, ping, -7`; `v21_json_bytes.a64` -> `5, -1, 1, -12, 4200, 0`; `jy_nproc.a64` -> **`8`**.
    - `kutupc` + `kutupc_asan` (`-Wall -Wextra -Wshadow -Werror`, `ASan+UBSan`) temiz; `python3 -W default -m unittest discover -s tests -p "test_*.py" -v` -> **`17/17 OK` (`3.073 s`)**.

### Faz 6 — Dağıtım, Belgeleme & Depo Temizliği
- [x] **Wave 6 ("Close All Real Gaps") — Dil/CLI, stdlib, `mmap` MT LLM çekirdekleri, Kutup `--targets` & paketleme:**
  - `elif`/`break`/`continue`, `check`/`fmt --check`/`test`/`--profile` CLI, 6 `lib/std/{math,sort,str,hash,json,test}.jy` modülü, `file_mmap_{open,close}` + `q8_0`/`f16`/`q4_k_matvec_mmap` (`native/jytron.c`, `native/jytronc.h`, `selfhost/jytronc.jy` `5cfb04ae...`).
  - Gerçek telefon `bq-uni-termux` (`patch_and_go.py`, `9cfcb0d0`): `x14`/`SP` hataları düzeltildikten sonra **`S1 == S2 == S3 == S4`** `439,356 B` (`sha256=2e3cdc49...`, `155.0–163.6 ms`) ve **`1T == 4T == 8T` bit-exact** `Q8_0`/`F16`/`Q4_K` paritesi (`W6_PHONE_BOOT_AND_PARITY=OK`).
  - Gerçek telefon `SmolLM2` (`w6_bench2.py`, `mmap_ok=1`): **`135M-f16` `8T` `547.8 ms` (`1.8256 tok/s`, `70.6×` vs W5B)**, **`360M-Q8_0` `SDOT.4s` `1T` `688.0 ms` (`1.4536 tok/s`, `84.1×` vs FP, `8.96×` vs W5B `SDOT`)**, **`kv_360m` `4T` `697.5 ms/tok` (`1.434 tok/s`, `6.68×` vs W5B `SDOT` KV, `', the country,'`)**, `135M-Q4_K_M` `8T` `19,314.4 ms` (`1.22×`; `d=576 % 256 = 64` nedeniyle yalnızca `down_proj` mmap hız yolunu kullanır).
  - `kutupc --targets` dürüst JSON (`aarch64`/`x86_64`/`wasm32` `runtime_verified: true`; diğer 5 hedef `false`), `ASan+UBSan` temiz (`jytron_w6`, `kutupc_asan`), **`30/30` unittest OK (`20.029 s`)**, paket `/tmp/jy_wheel6_final/jytron-2.0.0-py3-none-linux_x86_64.whl` (`147,336 B`, `sha256=054f1e55...`, `lib/`+`examples/` dahil).
- [x] **Kutup 3-aşamalı öz-barındırma sabit noktası & optimizasyon (`kutup/selfhost/kutupc_self.ktp` v7, `5,720` satır, `113,947 B`, `3d334c83...`, gerçek telefon `bq-uni-termux`, `77a33586`):**
  - `kutupc` v2.1.0'a `when`/`break` (`STMT_WHEN`/`STMT_BREAK`) eklendi ve `kutupc --target x86_64` `STMT_BYTES_LOAD_FILE`/`STMT_BYTES_DUMP` hatası düzeltildi (`kutupc` `17f8e554...`, `kutupc_asan` `ad663c58...`, `-Werror` temiz, `30/30` unittest OK `19.883 s`).
  - v5 (`15,459.1 ms`, `1,048,615 B`, `c70b0957...`) -> v6 (`364.82 ms` med, `458,791 B`, `8798e852...`) -> **v7 (`257.88 ms` med / `255.18–262.16 ms`, `262,183 B`, `ab367053...`, `59.9×` hızlanma vs v5, `~165×` vs v1, `15 s` hedefinin `58×` altında!).**
  - `s1 -> s2`: **`148.23 ms`** med (`145.54–149.92`), `s2 -> s3`: **`257.88 ms`** med (`FIXED_POINT_S2_EQ_S3: True`), `s3 -> hello3.elf` (`10.70 ms`, `e3af91d8...`), `s3 -> calc3.elf` (`17.71 ms`, `2dca408e...`, `[24]`), `s3 -> brk3.elf` (`10.72 ms`, `c7c182d7...`, `[30, 25]`, `KUTUP_V7_3STAGE_DONE=OK`).
  - Optimizasyonlar: 6 döngüde `break` + `when` dispatch, `('cb'->'cw', patch_loop_end)` koşullu `break` düzeltmesi, `emit_seq_u64` sıfır `movk` atlama, `pend_push` peephole (`PUSH x0; POP x0` iptal + `PUSH x0; POP x1` -> `MOV x1, x0`; `cp` `438,588 B -> 224,296 B`, `RO_BASE=0x40000`, `s2.elf` `-75.0%`). `x86_64` `s1_x64` yerel: `1,084 ms -> 20.10 ms` med (`min 15.31 ms`).
  - `kutup-pkg` (`init`/`add`/`verify`/`cap-diff`) yerel doğrulandı (`verify ok: 1 module(s) sealed`, `ESCALATION: +out_file/+net/arena`).
- [x] **Wave 7 & Kutup v8 — Gerçek Telefon Doğrulaması (`bq-uni-termux`, `done`, `exit_code=0`):**
  - **`q5_0`/`q6_k_matvec_mmap` (`native/jytron.c`, `native/jytronc.h`, `selfhost/jytronc.jy`, `lib/transformer_stream.jy`):** `SmolLM2-135M-Q4_K_M` `pread64` geri dönüşü giderildi (sıfır-kopyalı **skaler-float `mmap`**, `SDOT.4s` değil); `jc_q8_0_row` (`addv`), `chunk=64`, küçük matris iş parçacığı eşiklemesi.
  - **Jytron W7 bootstrap (`8901e532`, `FREQS=[1612×8]`):** `S2 == S3 == S4` **`459,868 B`** (`aa346b11...`, `S1` `590,940 B` `76763d47...`, `177.40/164.58/161.66 ms`, strict W^X `flags=5`/`4`, `JY_W7_BOOT_DONE=OK`).
  - **Jytron W7 benchmarks (`a982d771`, `1T==2T==4T==8T` bit-exact):** `135m_q4k 8T` **`5,183.78 ms` (`3.73×` vs W6 `19.31 s`)**, `360m_q8 4T` **`662.26 ms`** / `8T` **`699.34 ms` (`1.93×` vs W6 `8T`)**, `kv_360m 4T` `716.10 ms/tok` (`prefill 2,756.21 ms`, `', the country,'`), `135m_f16 8T` `595.01 ms`. Dürüst not: `360m_q8 1T` (`1,343.99 ms`) ve `135m_f16 1T` (`1,280.86 ms`) W6'dan yavaştı (neden araştırılmadı).
  - **Kutup v8 dinamik `RO_BASE` (`kutup/selfhost/kutupc_self.ktp`, `116,153 B`, `238c5293...`, `a1f6a3dc`):** `0..131072 | lxi ->` döngü sınırının kesme hatası **`0..262144 | lxi ->`** ile giderildi. Telefonda **`S2 == S3` `233,511 B` (`d69fd578...`, `PH0 flags=5 0x39000`, `PH1 flags=4 0x27`, `149.40/263.87 ms`, `-10.9%` vs v7, `-77.7%` vs v5)**; çocuk ELF'ler `63.6×–63.9×` küçüldü (`HELLO` `4,119 B`/`4.16 ms`, `CALC` `4,108 B`/`3.99 ms` `[42]`, `COND_BRK` `4,106 B`/`5.95 ms` `[28, 30]`, `KUTUP_V8_FIX_3STAGE_DONE=OK`). (Kapsam notu: yalnızca Kutup-Core alt-kümesi.)
  - Yerel testler: `ASan+UBSan` temiz; `unittest` **`31/31 OK`**.
- [ ] **Kalan açık optimizasyonlar:** `q5_0`/`q6_k`/`q4_k` için NEON `SDOT.4s` hız yolu, `360m_q8 1T` ve `135m_f16 1T` tek-çekirdek regresyon analizi, gerçek açık MoE modeli benchmark'ı, enerji/termal ölçüm ve canlı PyPI token'ı.
- [x] `README.md`, `PROGRESS.md`, `TODO.md` ve `LANG_SPEC.md` Kutup v2.1.0 + Wave 3 + Wave 4 + **Wave 5** sonuçlarıyla güncellendi (bkz. `PROGRESS.md`).
- [x] **Wave 5C (`include`, 1 MiB sınırları, dinamik `SYS_mmap` arena):** `S2 == S3 == S4` (`365,514 B`, `sha256=84369bec...`), `340,026 B` kaynak `62.0 ms`, diamond `include` `93`, cycle reddi, `0->4 MiB` arena (`W5C_PHONE_DONE=OK`), `ASan+UBSan` temiz.
- [x] **Wave 5B (`lib/transformer_stream.jy`, `sha256=5649f00c...`):** 6 GGUF quant (`F32`/`F16`/`Q5_0`/`Q8_0`/`Q4_K`/`Q6_K`) + **blockwise `Q8_0` `SDOT.4s` (`ts_act_sc[512]`)**. Gerçek telefonda `s4.elf` ile: `135M-Q4_K_M` `23.65 s/tok`, `135M-f16` `38.69 s/tok`, `360M-Q8_0` FP `57.89 s/tok` -> **blockwise `SDOT.4s` `6.17 s/tok` (`9.39×`)**, canlı KV-cache decode **`4.66 s/tok` (`0.215 tok/s`, `12.4×`)**, `"The capital of France, the country,"`, `nll(" is")=1.9325`.
- [x] **Wave 5D (`kutup` ek hedefler + `kutup-wayland`):** `macho` (`16,640 B`, `LC_CODE_SIGNATURE` 4/4 SHA-256), `win64` (`2,048 B`, PE32+ `AMD64`, `KERNEL32.dll`), `spirv` (`340 B`), `wgsl` (`816 B`) — hepsi `runtime_verified=no` (yapısal OK); sıfır-kütüphaneli Wayland `AF_UNIX`/`SCM_RIGHTS` mock testi (`WAYLAND_MOCK_OK`).
- [x] `jytron-pack-b/arac/arm64_emu.py` (`with open`, syscall `123`, `CSEL`/`LDAXR`/`STLXR`/`CLREX`, `munmap`, `AND` masks); `python3 -W default -m unittest discover -s tests -v` -> **`25/25 OK` (`16.963 s`)**.
- [x] `v2.0.0` yerel paket doğrulaması: `jytron-2.0.0-py3-none-linux_x86_64.whl` (`105,708 B`, `sha256=72c4e4ba20b2d151e635f33918b0311f2dc85308933580b966342c091862da78`), `pip install --no-deps --target /tmp/jy_inst5_final` PASS. (Canlı PyPI yüklemesi için API token gerekir.)
- [ ] **Ortama göre doğrulanan/eksik:** `arena/1e013b28-jytron` dalındaki değişiklikleri gözden geçirip commit/push et ve PR'ı güncelle/birleştir.
- [ ] Ortam dışı kalan maddeler (bkz. `PROGRESS.md`): macOS Mach-O/`codesign`, Windows native, fiziksel GPU Vulkan/SPIR-V/WebGPU, `ANativeWindow`/Wayland, telefon pil/ısı telemetrisi, canlı PyPI yayını.
