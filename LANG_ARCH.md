# Jytron (`.ktp`) — Tam Genel Amaçlı Dil ve Platform Mimarisi

> **Amaç:** Diğer dillerle (Python, C, Rust, JavaScript, Go, shader dilleri) yapılan **her şeyi** — **çizim, 2D/3D oyun, web sitesi (backend + frontend), CLI/sistem araçları, derleyici ve AI/LLM** — **tek bir özgün, kolay, aşırı düşük CPU tüketimli ve yetki-mühürlü dil** ile yapabilmek.  
> **Durum:** Çekirdek **v0.2** (`aarch64-linux` zero-libc W^X ELF64) aktif ve gerçek telefonda doğrulanacak; `v0.3–v1.0` katmanları aşağıda kesin arayüzleriyle tanımlıdır.

---

## 1. Mimarinin 5 Değişmez Yasası

Jytron büyüyüp genel amaçlı hâle gelirken **asla** bozulmayacak çekirdek kurallar:

1. **Kopya Olmayan Tek Zihinsel Model:** `print(...)`, `if/else`, `for`, `while`, `class`, `null`, `try/catch` yok. Her şey:
   - **`->`** (gönder / yaz / güncelle / indirge), **`<-`** (mühürlü oku),
   - **`-` / `0` / `+`** (kapsayıcı 3 jytronlu karar; `0 : _` zero-skip),
   - **`rule`** (saf/sınırlı fonksiyon), **`state`** (açık durum), **`0..N | i ->`** (sınırlı döngü).
2. **Kademeli Mühür (Kolay ↔ Kilitli):** Başlangıçta `[cap: ...]` yazmak zorunlu değil; derleyici sınırı kendi hesaplar (`--seal`). Ama **`file`, `out_file`, `net`, `gpu`, `audio`, `input`, `exec`** yetkileri başlıkta açıkça verilmedikçe **kapalıdır**. İçe aktarılan (`use`) her modül **varsayılan sıfır yetkiyle** başlar.
3. **Sıfır GC, Sıfır Gizli Heap:** Üç açık bellek katmanı — **Statik Arena**, **Kare/İstek Arena (`frame`)** ve **Açık Bölge (`region`/`mmap`)**. Çöp toplayıcı (GC) ve gizli `malloc` hiçbir hedefte (ARM64, x86-64, WASM) bulunmaz.
4. **Gerçek Düşük CPU:** Sabit katlama (constant folding), dallanmasız `ARM64 CSEL`, `NEON SDOT.4s` / `AVX2 VNNI`, sınır kontrolsüz şekil tipleri (`s4[N]`, `canvas[W,H]`), `SoA` sütun düzeni, tek/toplu syscall ve değişmeyen reaktif `cell`'lerde **0 CPU**.
5. **Doğrulanabilir Güvenlik:** Strict W^X ELF64, derleme + **çalışma zamanı SHA-256** dosya mühürü (`rc=7`), simetrik `s4` `-8` reddi (`rc=6`), `rule` aralık koruması (`rc=8`), `[cap: ...]`'ten otomatik üretilen Linux **`seccomp-bpf` + `Landlock` + `RLIMIT_CPU`**.

---

## 2. Katmanlı Sistem Diyagramı

```text
  .ktp kaynak kodu (tek dil: çizim, oyun, web, sistem, AI)
         │
         ▼
  [1] Frontend & Doğrulayıcı (Lexer -> AST -> Tip/Aralık/Jytron/Yetki Kanıtlayıcı)
      • Kademeli mühür çıkarımı (--seal) ve [cap: ...] doğrulaması
      • 3 jytronlu kapsayıcılık (- / 0 / + ve alt bantlar)
      • ops (en kötü durum komut), arena (byte), @1/@2 üst sınır kanıtı
      • Değişmezlik & yetki sızıntısı engeli (use modülleri 0 yetkiyle başlar)
         │
         ▼
  [2] Jytron Orta Temsili (K-IR: SSA + Şekil/Aralık Tipleri + Füzyon Grafiği)
      • Sabit katlama (constant folding)
      • Döngü ve SIMD füzyonu ((a * b + c) -> sum, ara dizi yok)
      • Dalsız indirme (3 jytron -> CSEL / cmov / wasm select)
      • Güvenlik düşürmesi (s4 != -8, rule aralık, bounds prove/check)
         │
         ├──► [3a] aarch64-linux ELF64 (W^X, zero-libc, NEON SDOT.4s, rt-SHA256)  ← AKTİF (v0.2)
         ├──► [3b] x86_64-linux  ELF64 (W^X, zero-libc, AVX2/VNNI)                ← v0.3
         ├──► [3c] wasm32        (tarayıcı frontend, ~2–10 KB, sıfır JS runtime)  ← v0.4
         ├──► [3d] arm64-darwin  Mach-O (Apple Silicon, Metal köprüsü)            ← v0.5
         └──► [3e] spirv / wgsl  (Vulkan / WebGPU compute & fragment shader)      ← v1.0
         │
         ▼
  [4] İnce Yetki Sürücüleri (Stdlib — her biri ayrı [cap: ...] ister)
      @0/@1/@2 (stdio) | file / out_file | draw / canvas | game / frame / audio
      @net (HTTP/TLS/WS) | @dom / @webgl (WASM host) | @ai (s4/JQ4K/GGUF)
         │
         ▼
  [5] İşletim Sistemi Kafesi (jytronc tarafından otomatik üretilir)
      W^X + seccomp-bpf syscall listesi + Landlock yol kilidi + RLIMIT_CPU/AS
```

---

## 3. Çekirdek Dil Özeti (Genel Amaçlı)

### 3.1 Tipler ve Bellek Yapısı
| Kategori | Tip | Açıklama | Durum |
|---|---|---|---|
| Simetrik skaler | `s4` | `[-7..+7]`, `-8` yasak (derleme + çalışma zamanı `rc=6`) | v0.1 ✅ |
| Tam sayılar | `i64`, `u8`, `i32`, `u64` | İşaretli/işaretsiz, taşma/bölme-0 korumalı (`rc=5`) | `i64` v0.1 ✅, diğerleri v0.3 |
| Ondalıklı | `f32`, `f64`, `f16` | IEEE-754 (fizik, oyun, grafik, AI) | v0.3 |
| Sabit vektör | `s4[N]`, `f32[N]` | 16B hizalı, SIMD (`SDOT.4s` / `FMLA`), sıfır sınır kontrolü | `s4[N]` v0.1 ✅ |
| Metin & Byte | `str`, `bytes[N]` | Sıfır-kopya dilim (`ptr + len`), UTF-8 | sabit `str` v0.1 ✅, dilim v0.3 |
| Çizim tamponu | `canvas[W, H]` | Statik arena RGB24/RGBA32 piksel tamponu | **RGB24 v0.2 ✅** |
| Veri / ECS tablosu | `table[N] { x: f32, y: f32, hp: i32 }` | Otomatik **SoA** (Structure-of-Arrays) yerleşimi — L1 önbellek maksimum | v0.3 |
| Etiketli birlik | `shape { ... }` | Kapsayıcı eşleme (`null` yerine!) | v0.3 |
| Durum | `state ad: T = ilk` | Açık ve tek okla güncellenir: `yeni -> ad` | **v0.2 ✅** |

### 3.2 Soyutlama ve Kontrol Akışı
- **Saf kural / sınırlı özyineleme (`rule`):**
  ```text
  rule fact(n: 0..20) -> i64
    n - 1 ?
      - : 1
      0 : 1
      + : n * fact(n - 1)
  ```
  *(v0.2 ✅: gerçek AArch64 `BL`/`RET`, derleme + çalışma zamanı aralık koruması `rc=8`.)*
- **Sınırlı döngü (`0..N | i ->`):**
  ```text
  state toplam: i64 = 0
  0..101 | i ->
    toplam + i -> toplam
  toplam -> @1
  ```
  *(v0.2 ✅: sonsuz `while` yok; derleyici `ops` üst sınırını çarpımla kesin kanıtlar.)*
- **Alt-bant aralık eşleme (v0.3):** `s ? -7..-1 : ...  0 : _  1..7 : ...` — boşluk veya çakışma derleme hatası.
- **Sınırsız olay döngüsü (oyun & sunucu, v0.3):** Yalnızca **`[cap: loop(60hz)]`** veya **`[cap: net(...)]`** yetkisiyle açılan açık **`tick`** / **`serve`** kancası; her tur sonunda **`frame` arena 1 tek komutla sıfırlanır**.

### 3.3 3 Katmanlı Sıfır-GC Bellek Modeli
1. **`arena` (Statik / Yığın):** Derleme anında boyutu sabitlenir (`0 malloc`, `0 mmap`). v0.1/v0.2 ✅
2. **`frame` (Tur/Kare Arenası, v0.3):** Oyun karesi (16.6 ms) veya HTTP isteği bittiğinde işaretçi başa döner (`sp = base`) — sıfır parçalanma, sıfır GC duraklaması!
3. **`region` (Bölge / Büyük Veri, v0.4):** Büyük dosyalar/dokular/LLM ağırlıkları için açık `mmap` / `SYS_pread64` akışı; kapsam bitince tek `munmap`.

### 3.4 Eşzamanlılık (`clone`/`futex` Havuzu, v0.3)
Jytron'da gerçek 8 çekirdekli telefonda öğrendiğimiz kritik ders: her çağrıda `clone()`/`SYS_exit()` (~`0.3–0.4 ms`) maliyeti küçük işleri yavaşlatıyor. Jytron'ta:
- **Tek seferlik kalıcı 8-slot `futex`-parked iş havuzu** (`[cap: cpu 4]` ile çekirdek sayısı sınırlandırılır).
- İşçiler paylaşılan ham pointer yerine **mühürlü kanal / bölünmüş dilim (`w[0..k]`)** alır → **derleme anında veri yarışı (data race) yok!**

### 3.5 Modül ve Paket Güvenliği (`use`, v0.3)
```text
use "math/vec"                     // 0 yetkiyle yüklenir (sadece saf hesap!)
use "net/http" { @net }            // yalnızca @net devredilir, dosya okuyamaz!
use "img/png"  { out_file }        // ağ açamaz!
```
Paket yöneticisi (`jytron-pkg`) her bağımlılığı **SHA-256 içerik özeti** + **yetki zarfı** ile kilitler. Bir jytronhane güncellemede gizlice `net` isterse güncelleme durdurulur.

---

## 4. Her Alan İçin Somut Jytron Mimarisi

### A. Çizim, Görüntü & 2D Grafik — **v0.2'de Çalışan Gerçek PPM Çizici!**
```text
[cap: out_file("scene.ppm")]

img: canvas[64, 64]

0..64 | y ->
  0..64 | x ->
    dx = x - 32
    dy = y - 32
    d = dx * dx + dy * dy - 324
    d ?
      - : (x, y, 255, 195, 55) -> img
      0 : (x, y, 255, 245, 210) -> img
      + : (x, y, x * 3, y * 2, 110 + y) -> img

img -> @file("scene.ppm")
```
- **v0.2 (aktif):** `canvas[W, H]` + `(x, y, r, g, b) -> img` (sınır + 0..255 kırpma korumalı) + `P6` PPM çıkışı.
- **v0.3–v0.5:** Saf-Jytron `PNG`/`SVG`/`QOI` kodlayıcılar, Anti-aliased SDF çizgiler/yazı tipi rasterizer (STB yerine), Linux DRM/Wayland/X11 ve Android `ANativeWindow` ince `@screen` sürücüsü.

### B. 2D/3D Oyun Motoru (60/120 FPS, Sıfır GC Takılma)
- **Fizik & Oyun Durumu (`v0.2 demo: game_tick.ktp` ✅):** `state px, py, vx, vy` + 3 jytronlu sekme (`- / 0 / +`).
- **Tam Motor (`v0.3–v1.0`):**
  - **SoA ECS (`table[4096]`):** Konum, hız ve hasar ayrı bitişik dizilerde → NEON/AVX2 ile tek geçişte binlerce varlık güncellenir.
  - **`[cap: game(60hz), screen, input, audio]`:** Sabit zaman adımlı (`fixed dt`) güncelleme + `frame` arena (her karede **0 GC pause**).
  - **Ses (`@audio`):** Sıfır bağımlılıklı PCM mikser → `.wav` veya Linux ALSA / Android AAudio.
  - **3D & GPU (`@gpu`):** İnce mühürlü Vulkan / OpenGL ES 3 / WebGPU köprüsü + Jytron'tan doğrudan **SPIR-V / WGSL** shader derleme (CPU ve GPU kodu aynı dilde!).

### C. Web Sitesi — Backend (`@net` HTTP Sunucusu, v0.3–v0.4)
```text
[cap: net(listen:"0.0.0.0:8080"), arena 64KB]

serve req -> @net
  req.path ?
    "/"     : "<h1>Merhaba Jytron</h1>" -> @conn(200, "text/html")
    "/api"  : api_yaniti(req) -> @conn(200, "application/json")
    _       : "Bulunamadi" -> @conn(404, "text/plain")
```
- Zero-libc Linux `socket`/`bind`/`listen`/`accept4`/`epoll` (süper düşük RAM: ~200 KB RSS, mikrosaniye gecikme!).
- **`frame` arena** her istekte sıfırlanır (bellek sızıntısı yapısal olarak yok).
- **Güvenlik:** Varsayılan `html_escape` ile XSS koruması, parametreli SQL köprüsü (`@db`), derleme zamanında sabitlenen rota tablosu ve `seccomp-bpf` kilidi.
- **TLS/HTTPS:** İzole ayrı yetki modülü (`use "net/tls" { @net }` — başlangıçta ince `libssl`/`rustls` veya pure-Jytron TLS 1.3).

### D. Web Sitesi — Frontend (`Jytron -> WASM`, v0.4)
- **Neden mükemmel uyum?** Jytron'ta zaten `libc`, `GC`, `OS thread` ve `null` yok; düz arena belleği doğrudan WebAssembly **Linear Memory** ile 1-1 örtüşür!
- Çıktı: Tipik bir arayüz veya 2D Canvas oyunu **~2–10 KB `.wasm`** (JavaScript framework bundle'larından `50×–200×` küçük!).
- **Reaktif Hücre (`cell`):** Değişmeyen bileşenlerde **0 CPU döngüsü**.
- `@dom`, `@canvas2d`, `@webgpu` tarayıcıya ince ve yetki-kontrollü host import'larıyla bağlanır (izinsiz script/fetch yok!).

### E. Sistem Kodlama, Derleyici & AI/LLM
- **CLI / Sunucu / Gömülü IoT:** `4 KB` statik ikili, sıfır bağımlılık, `@0`/`@in` pipe desteği (v0.2 ✅), `file`/`out_file` SHA-256 mühürü (v0.2 ✅ çalışma zamanı!).
- **AI/LLM Çıkarım Motoru:** Jytron'un `s4` / `JQ4K` / `GGUF` / `MoE` / `NEON SDOT.4s` altyapısı doğrudan Jytron'un doğal veri tipidir (`w: s4[4096] <- file[...]`).
- **Self-Hosting (`v0.4`):** Jytron derleyicisi Jytron ile yazılıp `S2 == S3` sabit noktası kanıtlanır.

---

## 5. Geliştirici Araç Takımı Planı

| Araç | Görev |
|---|---|
| `jytronc` | Derleme (`-o`), otomatik mühür (`--seal`), kaynak raporu (`--report`), hedef seçimi (`--target aarch64/x86_64/wasm32`), kontrol (`--check`) |
| `jytron-fmt` | Tek kanonik girinti ve `->` / `- / 0 / +` hizalama |
| `jytron-lsp` | VS Code / Neovim için her `rule` üzerinde anlık `arena / ops / cap` rozeti ve kapsamlı hata mesajı |
| `jytron-pkg` | SHA-256 içerik-adresli paket kilidi + sürüm yükseltmede otomatik yetki farkı (cap diff) |

---

## 6. Dürüst Fiziksel Sınırlar ve Gerçekçi Yol Haritası

- **Tarayıcı DOM / Mobil Mağaza / Vulkan sürücüsü:** İşletim sistemi ve tarayıcı sınırlarında ince yetki köprüleri (host API) gereklidir; hiçbir dil kernel/GPU sürücüsünü sihirle yok edemez. Jytron'un farkı, tüm uygulama mantığını **sıfır GC, sıfır gizli yetki ve minimum CPU/RAM** ile bu ince köprülere bağlamasıdır.
- **Yol Haritası:**
  - **v0.1 ✅:** İsteğe bağlı `[cap: ...]`, `--seal`, `@1/@out/@2/@err`, `s4`/`i64`/`s4[N]`, `- / 0 / +` (`0 : _`, `CSEL`), `NEON SDOT.4s`, compile-time SHA-256 `file`.
  - **v0.2 ✅ (bu adım):** `rule` (`BL`/`RET`, sınırlı özyineleme, aralık koruması `rc=8`), `state` + `expr -> state`, `0..N | i ->` döngüleri (iç içe destekli), **`canvas[W, H]` + `(x, y, r, g, b) -> img` + `out_file("*.ppm")` gerçek çizim**, **`@0/@in` okuma**, **çalışma zamanı FIPS 180-4 SHA-256 doğrulama (`rc=7`)**, **gerçek 8 çekirdekli `aarch64` telefon testi**.
  - **v0.3:** `f32`/`f64`/`u8`/`i32`/`str` dilimleri, `table[N]` SoA ECS, alt-bant eşleme (`-7..-1`, `0`, `1..7`), `use` sıfır-yetkili modüller, kalıcı 8-slot `futex` havuzu, `seccomp-bpf`/`Landlock`, `x86-64` AVX2 backend, `PNG`/`WAV` kodlayıcılar.
  - **v0.4:** `frame` arena, `tick`/`serve` olay döngüsü, `@net` HTTP/1.1 + XSS-korumalı HTML, **`wasm32` tarayıcı backend**, reaktif `cell`, `Jytron-in-Jytron` self-host (`S2 == S3`).
  - **v0.5–v1.0:** Android `ANativeWindow` / Linux Wayland / Apple Silicon Mach-O, Vulkan/WebGPU (`SPIR-V`/`WGSL`), `jytron-lsp`, `jytron-pkg`, kararlı v1.0.
