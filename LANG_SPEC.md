# Jytron (`.ktp`) — Dil Tasarım Belgesi v2.0.0

> Çalışma adı: **Jytron** (uzantı: `.ktp`, ASCII-temiz)
> Hedef: Python/C/Rust kopyası olmayan, **kolay öğrenilen**, **sıfır runtime / düşük CPU tüketimli**, **yetki-temelli (capability-first) ve simetrik güvenli** genel amaçlı dil (bkz. `LANG_ARCH.md`).  
> Durum: **v2.0.0 ("Full-Stack Zero-Libc")** — 5 hedef (`aarch64`, `x86_64`, `wasm32`, `web`, `wgsl`), `jytron-fmt`/`jytron-pkg`/`jytron-lsp`, `x86_64` + Node `v22` + gerçek 8 çekirdekli `aarch64` telefonda doğrulanmış (`jytron/jytron_jyt.c`).

---

## 1. Neden `Jytron`? (Temel Felsefe)

| Sorun (Klasik Diller) | Jytron Çözümü |
|---|---|
| `print("hello")` gibi global ve gizli yan etkiler | Yönlü kanal akışı: `"hello world\n" -> @1` (veya `@out`) |
| `if / else` ikili düşünce, atlanamayan `0` durumu | Kapsayıcı 3 jytronlu karar: **`-` / `0` / `+`** ve **`0 : _`** (zero-skip) |
| Her dosyada elle kaynak formu doldurma eziyeti | **Kademeli Mühür (Progressive Seal):** başlık yazmadan çalışır, derleyici sınırı kendi çıkarır; isterken `[cap: ...]` ile kilitlenir |
| GC, VM, gizli heap ayırma, gereksiz ara diziler | **Sıfır GC, sıfır heap, sıfır libc**, derleme anı katlama (constant folding), dallanmasız `CSEL` ve **`NEON SDOT.4s`** |
| Eksik dal (`+7 / -7` yazıp `+3`'ü unutma) & taşma | Derleyici **3 kutbun tamamını** zorunlu tutar; **`s4`** tipinde **`-8` yasaktır** (`[-7..+7]` simetrik) |
| Tedarik zinciri / izinsiz dosya veya ağ erişimi | `file`, `net`, `env`, `exec` varsayılan olarak **KAPALI**; `file` için açık `[cap: ...]` + **SHA-256 mühür** |

---

## 2. Kolaylık ↔ Güvenlik Dengesi: Kademeli Mühür

Sıradan bir merhaba programına `[cap: @1 1KB, arena 0B, ops 8]` yazmak zorunda kalmak insanı yorar — çünkü byte/komut saymayı insan değil **derleyici** yapmalıdır.

### Seviye 1 — Günlük / Kolay Kullanım (Başlıksız, Varsayılan Güvenli)
```text
"hello world\n" -> @1
```
veya okunaklı yerleşik takma adla:
```text
"hello world\n" -> @out
```
- `print("hello world")` **20 karakterdir**; `"hello world" -> @1` **19 karakterdir** — daha kısadır, İngilizce anahtar kelime içermez ve verinin nereye gittiği açıkça görünür.
- Başlık olmasa da:
  - `heap = 0B` (GC / `malloc` asla yok),
  - `file`, `net`, `env`, `exec` **kapalı**,
  - `arena` ve `ops` derleyici tarafından otomatik hesaplanır.
- `jytronc --seal hello.ktp` komutu, bu dosyanın tam asgari mührünü üretir:
  ```text
  [cap: @1 12B, arena 0B, ops 9]
  ```

### Seviye 2 — Kilitli / Denetlenebilir Mod (`[cap: ...]`)
Üretim kodu, AI modeli, dosya okuma veya güvenlik denetimi için üst sınırlar dosyanın en üstüne sabitlenir:
```text
[cap: @1 16B, arena 0B, ops 16]

"hello world\n" -> @1
```
Program beyan edilen `@1`, `@2`, `arena` veya `ops` sınırından **1 byte / 1 komut bile fazla** isterse derleme **reddedilir**.

---

## 3. Operatör ve Kanal Kararları

### Akış Okları (Sadece 2 Temel Ok!)
- **`->`** : gönder / yaz / indirge (`"merhaba\n" -> @1`, `(w * x) -> sum -> @1`).
- **`<-`** : mühürlü dış kaynaktan oku (`w: s4[16] <- file[0..8]`).
- `+>` oku v0.1 çekirdeğinde bilinçli olarak **yoktur**; tek yönlü ok hem öğrenmeyi kolaylaştırır hem metin/sayı anlam karmaşasını önler.

### Kanallar (Kanonik + Sıfır Maliyetli Takma Ad)
| Kanonik | Takma Ad | Anlam |
|---|---|---|
| `@0` | `@in` | Standart girdi (v0.2 yol haritası) |
| `@1` | `@out` | Standart çıktı (Linux fd 1) |
| `@2` | `@err` | Standart hata (Linux fd 2) |

İkisi de derleme anında doğrudan aynı Linux dosya tanıtıcısına (`1` / `2`) iner; çalışma zamanı maliyeti **0 byte, 0 cycle**.

### Çıktı Formatı Kuralları
- **Metin (`"..."`)**: tam ham byte'ları yazar (`\n` otomatik eklenmez; gizli davranış yok). Desteklenen kaçışlar: `\n`, `\t`, `\r`, `\\`, `\"`.
- **Tamsayı (`i64` / `s4` / `sum`)**: işaretli ondalık + `\n` yazar (`INT64_MIN` dahil UB yok, sıfır libc).

---

## 4. Simetrik Veri Tipleri ve Değişmezlik

Tüm bağlamalar varsayılan olarak **değişmezdir (immutable)**.

- **`s4`**: simetrik 4-bit işaretli tamsayı, kesinlikle **`[-7 .. +7]`** aralığındadır.
  - **`-8` yasaktır**: sabit ifadelerde derleme hatası; dosyadan okunan packed nibble'larda çalışma zamanı reddi (`exit code 6`).
  - İkili paketleme (`file[baslangic..bitis]`): her byte **2 adet** signed two's-complement 4-bit nibble taşır (önce alt nibble `[3:0]`, sonra üst nibble `[7:4]`). `bitis - baslangic == N / 2` olması derleme anında zorunludur.
- **`i64`**: 64-bit işaretli tamsayı (derleme anında sıfıra bölme reddedilir; çalışma zamanında bölme/0 koruması `exit code 5`).
- **`s4[N]`**: sabit boyutlu vektör (`1 <= N <= 65536`), derleyici tarafından 16 byte hizalı ve `0` dolgulu olarak yığında tutulur; döngü içi sınır kontrolü **0**'dır ve doğrudan **ARM64 `NEON SDOT.4s`** komutuna iner.

---

## 5. Kapsayıcı 3 Jytronlu Karar (`- / 0 / +`, `if` / `else` Yok)

### Deyim Formu (`0 : _` = Zero-Skip)
```text
sinyal: s4 = +3

sinyal ?
  + : "pozitif\n" -> @1
  0 : _
  - : "negatif\n" -> @1
```

### Dallanmasız Değer Formu (`ARM64 CSEL`)
```text
kod = sinyal ?
  + : 1
  0 : 0
  - : -1

kod -> @1
```
Çalışma zamanında **`CMP` + 2× `CSEL`** üretir (sıfır dallanma, sıfır branch mispredict).

### Kanal Yönlendirmeli Form
```text
sinyal ?
  + : "pozitif\n"
  0 : "notr\n"
  - : "negatif\n"
-> @out
```

---

## 6. v2.0.0 "Full-Stack Zero-Libc" Özeti

| Alan | Özellik |
|---|---|
| **Beş hedef** | `aarch64` (varsayılan, strict W^X ELF64), `x86_64` (strict W^X ELF64), `wasm32`, `web` (tek dosya HTML), `wgsl` (WebGPU `fs_main`/`cs_main`) |
| **AST Optimizer (`jytron_opt.h`)** | Sabit katlama (`EXPR_INT`/`EXPR_FLOAT`/`EXPR_NEG`/builtin), cebirsel sadeleştirme, 2'nin kuvveti güç indirgeme, ölü 3-jytronlu dal silme (`--no-fold` ile kapatılabilir; tüm hedefler `--report` üzerinde `jytronc opt:` satırı verir) |
| **Sıfır-libm Matematik & Akış** | `km_{sqrt,sin,cos}`, `min`/`max`/`clamp`/`abs`/`mod`, `clock_ns`, `nproc` (`SYS_sched_getaffinity`), `zero_buf`, `SYS_pread64` sabit bellekli akış |
| **Grafik & Ses** | `canvas[W, H]`, `line`, `text` (`KA_FONT5X7`), tamponlu PNG + CRC-32 tablo + ertelenmiş Adler-32, büyük arenalar için `SYS_mmap`, `audio[N]` (RIFF WAV 44.1 kHz) |
| **Güvenlik & Ağ** | `[cap: sandbox, cpu_sec, cpu 1..8, net(...), file(..., sha256:"..."), out_file(...), region, gpu]` — Landlock + `setrlimit` + `seccomp-bpf`, HTTP/1.1 sunucu (`serve_net`, `json_escape`, `X-Content-Type-Options: nosniff`, `POST`, `404`) + istemci (`http_get`) |
| **Çok Çekirdek & SIMD** | AVX2 (`x86_64`) / NEON `SDOT.4s` (`aarch64`), 8 slot `clone`/`futex` havuzu (`pool_min=65536`) |
| **Araçlar & Testler** | `jytron-fmt`, `jytron-pkg` (`jytron.lock`, SHA-256 `rc=7`), `jytron-lsp`, `jytron/selfhost/jytron_jyt_self.ktp` (`512 B` alt-küme öz-barındırma çekirdeği) |

### Doğrulanmış Çapraz-Mimari Parite (`x86_64` == Gerçek 8 Çekirdekli `aarch64` Telefon `bq-uni-termux`)
- `png_scene` (`64×64`, `12,420 B`): **`577f75cfd9fe73d2`** (telefonda `6.75 ms`, v1.0.0 `30.25 ms`'e göre `4.48×` hızlanma)
- `v2_gfx_hud` (`128×64`, `24,708 B`): **`237004b2bf428750`** (telefonda `6.47 ms`)
- `v2_big_canvas` (`512×512`, `787,072 B`, `SYS_mmap`): **`9c4d8614bafca448`** (telefonda `20.11 ms`)
- `v2_avx2_pool` / `sdot_{1,4,8}t` (`N=262,144 × 1000`): **`acc=4631209000`** (`x86_64` 2 vCPU `5.70 ms` / `46.03 GMAC/s`; `aarch64` `1t` `46.81 ms` / `5.60 GMAC/s`, v0.2 `4.44 GMAC/s`'e göre `+26%`; `4t`/`8t` doğru ancak 1000 dış döngü × `futex` bariyer maliyeti yüzünden `1t`'den yavaş)
- `wasm32` (Node `v22.22.3`): `12/12` PASS; `v2_http_app` + `v2_http_client` (`:18082`): `x86_64` ve `aarch64` telefonda `HTTP 200`/`nosniff`/`json_escape`/`POST`/`404` PASS.

**Güvenlik Kuralı:** `+`, `0`, `-` jytronlarının üçü de **tam olarak bir kez** bulunmak zorundadır. Eksik jytron, yinelenen jytron veya `+7 :` gibi boşluk bırakan tekil dal derleyici tarafından reddedilir.

---

## 6. Vektör Boru Hattı ve Gerçekçi Düşük CPU

```text
w: s4[16] = [+7, -3, 0, +2, -1, +4, 0, -7, +1, +2, -3, +4, -5, +6, -7, 0]
x: s4[16] = [+1, +2, +3, -4, +5, -6, +7, -1, +2, -2, +3, -3, +4, -4, +5, -5]

(w * x) -> sum -> @1
```
- Sabit vektörlerde derleyici sonucu **derleme anında katlar** (`0` çalışma zamanı MAC döngüsü).
- Dinamik (`file[...]`) veya `--no-fold` modunda derleyici 16 byte hizalı **`NEON SDOT.4s`** döngüsü + `UMOV`/`SXTW` indirgemesi üretir.
- Dürüst performans notu: CPU tasarrufu ok işaretinin şeklinden değil; **sıfır GC/VM/libc, derleme anı katlama, `CSEL`, `SDOT.4s`, `0 : _` atlama, sınır kontrolü silme ve tek `SYS_write` toplulaştırmadan** gelir.
- Dürüst `ops` notu: kullanıcı alanında donanım döngü sayacı kilitlemek yerine `ops` derleme anında **en kötü durum komut üst sınırını (0 çalışma zamanı maliyeti)** kanıtlar.

---

## 7. Mühürlü Dosya Okuma ve SHA-256

```text
[cap: file("vec.bin", sha256:"<64-hex>"), @1 32B]

w: s4[16] <- file[0..8]
x: s4[16] <- file[8..16]

(w * x) -> sum -> @1
```
- **v0.2.0:** `sha256:"..."` kontrolü **hem derleme anında** (`native/sha256.h`) **hem de çalışma zamanında** (gömülü saf-ALU ARM64 FIPS 180-4 SHA-256 rutini ile `openat`/`read`/`close` üzerinden **tüm dosya** taranarak!) zorunludur. İkili üretildikten sonra diskte tek bir bit değiştirilirse ikili **`exit code 7`** ile durur.
- Çalışma zamanında eksik/hatalı okuma **`exit code 4`**, bozuk `-8` nibble **`exit code 6`** ile güvenli biçimde durur.

---

## 8. Çıktı İkilisi, v0.2 Özellikleri ve Güvenlik Özeti

- `native/jyasm.h` ile üretilen **strict W^X zero-libc ARM64 ELF64**:
  - `PT_LOAD` #1: `PF_R | PF_X` (kod),
  - `PT_LOAD` #2: `PF_R` (salt-okunur sabit veri; yalnızca gerekirse),
  - `PF_W | PF_X` yok, `PT_INTERP` yok, dinamik sembol yok, `malloc`/`eval`/FFI yok.
- **v0.2.0 ekleri:** `rule` (sınırlı özyineleme, `BL`/`RET`, `rc=8`), `state` + `expr -> state`, `0..N | i ->` sınırlı döngüleri (iç içe destekli), `canvas[W, H]` RGB24 çizim (`(x, y, r, g, b) -> img`, `out_file("*.ppm")`), `@0`/`@in` tamsayı okuma (`rc=9`), ve çalışma zamanı FIPS 180-4 SHA-256 (`rc=7`).
- Çıkış kodları: `0` başarı, `4` dosya I/O hatası, `5` sıfıra bölme, `6` geçersiz `s4` (`-8`/aralık), `7` çalışma zamanı SHA-256 uyuşmazlığı, `8` `rule` aralık ihlali, `9` geçersiz `@in` girdisi.

---

## 9. Jytron v1.0.0 Doğrulanmış Özeti ve Tam Mimari

- **Derleyici (`jytron/jytron_jyt.c` + 8 modüler başlık):** `aarch64`, `x86_64`, `wasm32`, `web` (bağımsız HTML+JS) ve `wgsl` (WebGPU gölgelendirici) hedefleri (`--target aarch64|x86_64|wasm32|web|wgsl`, `--check`, `--seal`, `--report`, `--no-fold`).
- **Dil ve güvenlik ekleri:** `f64`/`f32`/`u8`/`i32`/`u64`/`str`, `html_escape` (XSS korumalı), `table[N]` SoA ECS, reaktif `cell`, `frame` O(1) arena geri sarma, `tick`, `audio[N]` (RIFF WAV 44.1kHz 16-bit PCM), `bytes[N]` (sıfır temizlemeli ikili tampon), alt-bant `-7..7` tam eşleme, `use` sıfır-varsayılan-yetkili modüller (`..` reddi + SHA-256), `serve req -> @net` HTTP/1.1 TCP sunucu, `[cap: sandbox, cpu_sec, cpu 1..8, net(...), region, gpu]` (Linux `seccomp-bpf` + `RLIMIT_CPU` + `Landlock`, kalıcı 8-slot `clone`/`futex` NEON `SDOT.4s` işçi havuzu), ve gömülü **RFC 2083 PNG** (CRC-32 + Adler-32 + zlib stored IDAT).
- **Ekosistem araçları:** `jytron-fmt` (biçimlendirici), `jytron-pkg` (SHA-256 `jytron.lock` + `cap-diff` yetki tırmanışı algılama `rc=2`/`rc=7`), `jytron-lsp` (stdio JSON-RPC 2.0).
- **Öz-barındırma (`jytron/selfhost/jytron_jyt_self.ktp`, v8 dinamik `RO_BASE`):** `bytes[131072] <- file` ile Jytron-Core alt-kümesini okuyup `cp`-boyutlu dinamik `RO_BASE` (strict W^X `PH0 flags=5` + `PH1 flags=4`) bağımsız AArch64 ELF64 üreten öz-barındırma derleyicisi. Gerçek `aarch64` telefon `bq-uni-termux` üzerinde **`S2 == S3` (`233,511 B`, `sha256=d69fd578...`)** sabit noktası ve **`4.1 KB`** çocuk ikililer (`HELLO` `4,119 B`, `CALC` `4,108 B`, `COND_BRK` `4,106 B`) doğrulandı (`JYTRON_V8_FIX_3STAGE_DONE=OK`). Tüm çok-hedefli C derleyicisinin kendisinin `.ktp`'ye yeniden yazılması henüz tamamlanmadı (bu yalnızca Jytron-Core alt-kümesidir).
- **Üç mimaride birebir piksel/PNG paritesi:** `draw_scene` (`64×64` P6 PPM `12,301 B`) -> `aarch64` telefon = `x86_64` (`4,119 B`) = `wasm32` (`853 B`, Node v22) = `185495d572e6a74c`; `png_scene` (`64×64` PNG `12,420 B`) -> `aarch64` telefon = `x86_64` (`4,109 B`) = `577f75cfd9fe73d2`.
- **Mevcut platform sınırları:** macOS / Apple Silicon Mach-O kod üreticisi, fiziksel pencere/ekran (`ANativeWindow`/Wayland) ve gerçek GPU Vulkan/WebGPU çalıştırması Linux sandbox ve başsız Android ortamında doğrulanamaz. Tam mimari ayrıntıları için bkz. **`LANG_ARCH.md`**.

---

## 10. Jytron v2.1.0 Ekleri ve Doğrulanmış Performans (Wave 1 + Wave 2)

- **Çok Çekirdekli `futex` Bariyer Düzeltmesi + 4× `SDOT` Açılımı + `STMT_LOOP` Füzyonu (Wave 1):**
  - Kök nedenler: (1) `.kpw_done`/`.xpw_done` içinde koşulsuz `FUTEX_WAKE_PRIVATE` (`7×1000` gereksiz syscall) -> `[slot+0x50]` `parent_waiting` koruması; (2) tek `SDOT` (`16 B/iter`) gecikme bağımlılığı -> 4× açılmış `v0..v3` (`64 B/iter`); (3) değişmez `STMT_LOOP` için `1,000` ayrı bariyer -> `.k_pool_dot_rep`/`.x_pool_dot_rep` ile **tek bariyer füzyonu** (`[pool+0x80]`, `[pool+0x88]`, `[pool+0xC0]`).
  - **Gerçek 8 çekirdekli `aarch64` telefon (`bq-uni-termux`, `N=262,144 × 1,000`, `acc=4631209000`):**
    - `sdot_1t`: `46.81 ms` -> **`43.55 ms` (`6.02 GMAC/s`, `1.07×`)**
    - `sdot_2t`: **`28.54 ms` (`9.19 GMAC/s`, `1.53×` vs `1t`)**
    - `sdot_4t` (füzyonsuz): `110.68 ms` -> **`36.76 ms` (`7.13 GMAC/s`, `3.01×`, `1t`'den hızlı)**
    - `sdot_4t` (füzyonlu): `110.68 ms` -> **`18.15 ms` (`14.44 GMAC/s`, `6.10×`, `2.40×` vs `1t`)**
    - `sdot_8t` (füzyonlu): `125.85 ms` -> **`11.45 ms` (`22.89 GMAC/s`, `10.99×`, `3.80×` vs `1t`)**
  - **`x86_64` (2 vCPU, AVX2 `v2_avx2_pool`, `acc=4631209000`):**
    - `x64_1t`: **`8.30 ms` (`31.57 GMAC/s`)**
    - `x64_2t_unfused`: `5.70 ms` -> **`5.21 ms` (`50.33 GMAC/s`, `1.09×`)**
    - `x64_2t_fused`: `5.70 ms` -> **`4.34 ms` (`60.42 GMAC/s`, `1.31×`, `1.91×` vs `1t`)**
- **Dil, stdlib ve limitler (`jytron/jytron_types.h`, `jytronc.c`, `jytron_x64.h`, `jytron_{arm64,x64}_ext.h`):**
  - Etiketli birleşimler (`shape Name`, opsiyonel `(i64)` yükü, `x: Name = Variant[(expr)]`) ve **tükenir (exhaustive) desen eşleme** (`x ?`) — eksik/yinelenen/bilinmeyen varyant hem `aarch64` hem `x86_64`'te sert derleme hatası.
  - Sıfır-libc `find_byte(buf, b)` ve `json_int(buf, "key")` (`aarch64` + `x86_64`, `v21_json_bytes.ktp`: `5, -1, 1, -12, 4200, 0`).
  - Artırılan tavanlar: `K_MAX_CANVAS_DIM=1024`, `K_MAX_VARS=256`, `K_MAX_RULES=128`, `K_MAX_PARAMS=8`, `K_MAX_ROUTES=48`, `K_MAX_SHAPES=32`, `K_MAX_VARIANTS=16`.
- **Ek ikili hedefler (`jytron/jytron_targets_extra.h`, yalnızca yapısal doğrulama — `runtime_verified=no`):**
  - `--target macho`: `arm64-darwin` Mach-O 64-bit (`MH_MAGIC_64=0xFEEDFACF`, `CPU_TYPE_ARM64`, `__PAGEZERO`, `__TEXT`, `LC_MAIN`, `LC_UUID`, Darwin `svc #0x80`). Çalıştırma testi macOS ARM64 donanımı gerektirir.
  - `--target spirv`: Khronos SPIR-V 1.0 (`0x07230203`, `Shader`/`GLSL450`/`GLCompute`/`LocalSize 8 8 1`/`GlobalInvocationId`, kural `i32` SSA). Çalıştırma testi Vulkan/WebGPU GPU sürücüsü gerektirir.
- **Jytron `native/jytronc.h`:** `nproc()` sabit `1`'den gerçek `SYS_sched_getaffinity(0, 16, mask)` (`123`) + popcount'a yükseltildi (`arm64_emu.py` syscall `123` + `with open(...)` düzeltmesi dahil).
- **Gerçek 8 çekirdekli `aarch64` telefon (`bq-uni-termux`, `jytron_v21/run_v21.py`, `exit_code=0`, `V21_PHONE_DONE=OK`):** `v21_shape_match.a64` -> `84, ping, -7`; `v21_json_bytes.a64` -> `5, -1, 1, -12, 4200, 0`; `jy_nproc.a64` (`native/jytronc` `SYS_sched_getaffinity(123)`) -> **`8`**.
- **Testler:** `-Wall -Wextra -Wshadow -Werror` + `ASan+UBSan` (`jytronc_asan`) temiz; `python3 -W default -m unittest discover -s tests -p "test_*.py" -v` -> **`17/17 OK` (`3.073 s`, sıfır `ResourceWarning`)**.

### Wave 3 Parite & Jytron Self-Host Doğrulaması
- **`jytron`:** `jytron_opt.h` (`shape_arms[a].expr` optimizasyonu), `jytron_wasm.h` (v2.1.0 `wasm32`/`web` sıfır-JS-import paritesi), `jytron-{lsp,fmt,pkg}` v2.1.0 (`make -C jytron && make -C jytron asan` temiz).
- **`lib/transformer.jy`:** `tr_forward_token` sınır dışı erişimde `-1` döndürür (`test_transformer_bounds_validation`).
- **`native/jytronc.h` + `selfhost/jytronc.jy`:** Gerçek telefonda yakalanan `SYS_exit (93)` → kalıcı worker asılı kalma hatası tüm süreç çıkışlarında **`SYS_exit_group (94)`** ile düzeltildi; `nproc()` (`123`), `clock_ns()` (`113`), `65536 B` chunk + `add.4s` azaltma, `spin(1024)+YIELD+sleeping=0` eklendi. Gerçek 8 çekirdekli `aarch64` telefonda **`S3 == S4`** (`311,896 B`, `sha256=929034f75f2beae67896b928e8a4a8d2e0f023c053bb43df1142be0cf3b9726f`, `WC_65K=1073741824`, `ODD_5003=60001`, `W3_FIN_PHONE_DONE=OK`) doğrulandı.
- **Birleşik test sonucu:** `make -C native test` + `make -C jytron && make -C jytron asan` + `python3 -m unittest discover -s tests -v` -> **`19/19 OK` (`11.032 s`)**.

### Wave 4 Son Doğrulama (`jytronc_asan`, Ek Hedefler, `dot_i8_mt_rep`, `transformer_stream.jy`)
- **`jytron`:** `jytronc.c` `--target x86_64 --check` `!out_path` koruması eklendi; **`jytronc_asan --check` 28/28 runnable örnek × 2 hedef = `56/56 PASS`**. `jytron-{fmt,pkg,lsp}` ASan+UBSan `-Werror` temiz. `tests/verify_extra_targets.py`: `MACHO_STRUCT_OK` (`16,384 B`, `svc #0x80`, `runtime_verified=no`) ve `SPIRV_STRUCT_OK` (`340 B`, `v0x010000`, `15` SSA tanımı, `runtime_verified=no`). `jytronc_self.ktp` emülatörde 2 bağımsız koşuda deterministik (`sha256=20d75045d2d38e2d...`, `512 B` çocuk ELF `'selftest wave4\\n\n'`).
- **`jytron` (`dot_i8_mt_rep` + `lib/transformer_stream.jy`):** Gerçek 8 çekirdekli `aarch64` telefonda `S3 == S4` (`320,101 B`, `sha256=a0c4f858...`), **`262K×1000` `T=8` `17.28 ms` (`15.17 GMAC/s`, `3.02×`)**, **`4M×50` `T=8` `30.79 ms` (`6.81 GMAC/s`, `1.75×`)**; gerçek `SmolLM2-135M-f16` (`270.9 MB`, `max_diff=7.96e-07`) ve `SmolLM2-360M-Q8_0` (`386.4 MB`, `max_diff=8.49e-07`) **`W4B_PHONE_DONE=OK`**.
- **Testler & paket:** `python3 -m unittest discover -s tests -v` -> **`22/22 OK` (`12.817 s`)**; `tests/test_jytron.py` **`ASan+UBSan` altında `13/13 OK` (`11.097 s`)**; wheel `jytron-2.0.0-py3-none-linux_x86_64.whl` (`101,570 B`, `sha256=f6df07ad...`) doğrulandı.

### Wave 7 & Jytron v8 Doğrulaması (Gerçek `aarch64` Telefon `bq-uni-termux`)
- **Jytron W7 (`native/jytron.{c}`, `native/jytronc.h`, `selfhost/jytronc.jy`, `lib/transformer_stream.jy`):** `q5_0_matvec_mmap` (`typ=6`, 166 tensör) ve `q6_k_matvec_mmap` (`typ=14`, 14 tensör) sıfır-kopyalı **skaler-float `mmap`** çekirdekleri (`SDOT.4s` değil!) + kalıcı slab üzerinde `jc_q8_0_row` (`addv`), `chunk=64` ve küçük matris iş parçacığı eşiklemesi.
  - Bootstrap (`8901e532`, `FREQS=[1612×8]`): `S1` `590,940 B` (`76763d47...`), `S1->S2` `177.40 ms`, `S2->S3` `164.58 ms`, `S3->S4` `161.66 ms`, **`S2 == S3 == S4` (`459,868 B`, `aa346b11...`, `S1 != S2`)**, strict W^X (`flags=5` `0x6fd54`, `flags=4` `0x45c`).
  - Benchmarks (`a982d771`, `1T==2T==4T==8T` bit-exact): `135m_q4k 8T` **`5,183.78 ms` (`0.1929 tok/s`, `3.73×` vs W6 `19.31 s`)**; `360m_q8 4T` **`662.26 ms` (`1.5100 tok/s`)** / `8T` **`699.34 ms` (`1.93×` vs W6 `8T 1,346.5 ms`)**; `kv_360m 4T` prefill `2,756.21 ms` / decode3 `2,148.29 ms` (`716.10 ms/tok`, `', the country,'`); `135m_f16 8T` `595.01 ms` (vs W6 `547.8 ms`). Dürüst not: `360m_q8 1T` (`1,343.99 ms`) ve `135m_f16 1T` (`1,280.86 ms`) W6'dan (`688.0 ms`/`1,041.2 ms`) yavaştı — neden araştırılmadı (olası DVFS/çekirdek çizelgeleme farkı).
- **Jytron v8 (`jytron/selfhost/jytron_jyt_self.ktp`, `116,153 B`, `238c5293...`, Jytron-Core alt-kümesi, iş `a1f6a3dc`):** `dyn_rb=(cp+4095)/4096*4096` dinamik `RO_BASE` + `lxi` döngü sınır düzeltmesi (`131072 -> 262144`; aksi hâlde tam öz-derlemede `out[0..]` çıktısı kesiliyordu). Telefonda: `S1->S2` `149.40 ms`, `S2->S3` `263.87 ms`, **`S2 == S3` `233,511 B` (`d69fd578...`, `PH0 flags=5 0x39000`, `PH1 flags=4 0x27`)**, `HELLO` (`4,119 B`, `4.16 ms`), `CALC` (`4,108 B`, `3.99 ms`, `[42]`), `COND_BRK` (`4,106 B`, `5.95 ms`, `[28, 30]`), `JYTRON_V8_FIX_3STAGE_DONE=OK`. Yerel `s1_x64` medyanı `29.18 ms`.
