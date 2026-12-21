# Jytron Dil Belirtimi v1 (`SPEC.md`)

**Sürüm:** v1.0 (v18 hardening + post-v18 dil tamamlama)  
**Hedef platformlar:** Saf Python VM (`jytron.py`) ve sıfır-libc bağımsız ARM64 Linux ELF derleyicisi (`jyc2.py`, NEON + SDOT + opsiyonel ARMv8 SHA-256).

---

## 1. Sözdizimi

- **Satır yönelimli dil.** Her deyim tek satırda yer alır; boşluk/sekme yok sayılır.
- **Yorumlar:** `#` karakteri satır sonuna kadar yok sayılır (`"..."` dizge sabitleri içindeki `#` korunur).
- **TR / EN anahtar kelime eş anlamlıları (`ALIAS`):**
  `yaz`/`print`, `eger`/`if`, `degilse`/`else`, `son`/`end`, `tekrar`/`while`, `don`/`return`,
  `dizi`/`array`, `paket`/`pack`, `paket8`/`pack8`, `yukle`/`load`, `yarim`/`half`, `tek`/`f32`,
  `dosya_oku`/`read_bin`, `dosya_yaz`/`write_bin`, `dogrusal8`/`lin8`, `topla_f`/`add_f`,
  `silu_carp`/`silu_mul`, `nicem8`/`quant8`, `gom8`/`embed8`, `kv_yaz`/`kv_write`, `saat_ns`/`clock_ns`.
- **Akış denetimi:**
  - `eger <koşul> ... [degilse ...] son`
  - `tekrar <koşul> ... son`
  - `fonksiyon ad(p1, p2, ...) ... don <ifade> son` (en fazla 500 özyineleme derinliği, VM).
  - Üst seviyede `don` ve çıplak (değersiz) `don` **derleme hatasıdır**.
- **İfadeler:** `+`, `-`, `*`, `/` (tamsayı ve `f64`/`f32` yükseltme), karşılaştırmalar `<`, `>`, `<=`, `>=`, `==`, `!=`.
- **Tanımlayıcılar:** `[A-Za-z_][A-Za-z0-9_]*` (ASCII regex; `jytron.py:TOKEN`).

---

## 2. Veri Tipleri ve Bellek Düzeni

| Tip | Bildirim | Eleman Aralığı / Düzen | Boyut / Hizalama Sınırı |
|---|---|---|---|
| **Tamsayı skaler** | `x = 42` | 64-bit işaretli (`i64`) | — |
| **Kayan nokta skaler** | `x = 1.5` | IEEE-754 `f64` (`jyc2`: `d0..`) | `tek[i]` okunduğunda `f64`'e genişler |
| **`dizi`** | `dizi a[N]` | 64-bit işaretli (`i64`), sıfır-ilklendirilmiş | `1 <= N <= 100,000,000` (VM/derleyici) |
| **`int8`** | `int8 x[N]` | 8-bit işaretli (`-128..127`) | `N % 16 == 0`, `1 <= N <= 100,000,000` |
| **`yarim`** | `yarim s[N]` | 16-bit işaretsiz (`0..65535`, tipik FP16 bit) | `1 <= N <= 100,000,000`; değer `0..65535` |
| **`tek`** | `tek f[N]` | IEEE-754 `binary32` (`f32`, 4 bayt) | `1 <= N <= 200,000,000` |
| **`paket`** | `paket w[N]` | 4-bit paketli (`-7..+7`, kod `15` yasak/rezerve) | 32 hücre / 16 bayt blok, `1 <= N <= 100,000,000` |
| **`paket8`** | `paket8 w[N]` | Ham 8-bit bayt/int8 tamponu | `N % 16 == 0`, `1 <= N <= 200,000,000` |

> **Önemli (`jyc2` bellek sınırı):** Toplam `mmap` veri alanı **512 MB** (`pt <= 512 * 1024 * 1024`) ile sınırlıdır.

---

## 3. İç İşlevler ve Transformer / MoE Deyimleri

### 3.1 Genel ve Dosya / Bütünlük
- `yaz(ifade)` — tamsayı, `f64` veya dizge yazar.
- `yukle("dosya", "<64-hex sha256>", hedef1, ...)` — tüm dosyayı okuyup `SHA-256` doğrular; `paket` hedeflerinde `nibble == 15` reddedilir.
- `dosya_oku("dosya", tampon, n_bayt, dosya_ofset)` — ofsetten `n_bayt` ham bayt okur (`jyc2`: kısa okuma/hata -> `exit 21`).
- `dosya_oku_sha("dosya", "<64-hex sha256>", tampon, n_bayt, dosya_ofset)` — kısmi dosya okuma + **yığın scratch üzerinde donanım `SHA256H` doğrulaması** (tampon sonunu kirletmez). Hata kodları: açma/seek/okuma `4`, kısa okuma `5`, özet uyuşmazlığı `6`.
- `dosya_yaz("dosya", tampon, n_bayt)` — `jyc2`: hata -> `exit 22`; VM: `int8` hedefleri 1 bayt/eleman, `tek` 4 bayt `<f`, `dizi` 8 bayt `<q`, `paket8` ham bayt yazar.
- `saat_ns()` — monotonik nanosaniye (`CLOCK_MONOTONIC`).
- `u8_oku(p8, off)` / `u8_yaz(p8, off, val)` — bayt okuma/yazma (`0 <= off < cap` sınır kontrollü).
- `u32_oku(p8, off)` / `u32_yaz(p8, off, val)` — 32-bit little-endian okuma/yazma.
- `u64_oku(p8, off)` / `u64_yaz(p8, off, val)` — 64-bit little-endian okuma/yazma.

### 3.2 Yoğun Çekirdek ve Sıralama (4-bit / 8-bit)
- `nokta4(w_p4, x_i8, n, w_off, x_off)` — 4-bit paketli nokta çarpım (`n % 32 == 0`, `n <= 1,048,576`).
- `matvec4`, `matvec4e`, `matmul4`, `smatvec4`, `katman4f`, `kat2` — 4-bit paketli matris-vektör / matris-matris çekirdekleri (`t=0..8` iş parçacığı).
- `matvec8`, `matmul8` — 8-bit `paket8` çekirdekleri (`K % 64 == 0`, `B <= 1024`, `t <= 8`).
- `topk(skor_dizi, idx_dizi, val_dizi, n, k)` / `topkf(...)` — `dizi` üzerinde top-k (eşitlikte küçük indis, `1 <= k <= min(n, 32)`).
- **`topkf_tek(skor_f32, idx_dizi, val_f32, n, k)`** — `tek` (`f32`) MoE yönlendirici skorları üzerinde top-k (`idx`: `i64`, `val`: `f32`, **NaN reddeder -> `exit 2`**, eşitlikte küçük indis, `1 <= k <= min(n, 32)`).

### 3.3 Native Transformer & Kalite Modu
- **`kalite("kayıpsız" | "hızlı")`** — varsayılan **`"kayıpsız"` (`act_g64=1`)**.
  - `"kayıpsız"` (64 elemanlık grup başına `f32` aktivasyon ölçeği): **`jyc2.py` uyarı üretmeden** doğrudan `jtr_quant_batch_g64` ve `jtr_lin_p8_g64` (`row` + `s64`, `B=1..8`) ARM64 NEON SDOT çekirdeklerini üretir; `jytron.py` VM ile **`max_d_y = 0.000e+00`, `SHA-256 MATCH`**.
  - `"hızlı"` (token başına tek `f32` aktivasyon ölçeği): `jtr_quant_batch` ve `jtr_lin_p8` (`row_pin16_k576` hızlı yolu dahil) kullanır.
  - Bilinmeyen kalite değeri derleme/VM hatası verir (`neg_kalite.jy`).
- `gom8(w_p8, x_f32, tok_id, w_off, s_off, d, mod)` — token embedding (`mod=1` row, `mod=0` s64).
- `rmsnorm(x, w_p8, out, x_off, w_off, out_off, n)` (`eps=1e-5`) / `rmsnorm_e(..., eps_um)` (`eps=eps_um*1e-6`).
- `nicem8(x_f32, xq_i8, xsc_f32, x_off, n, B)` — `f32 -> int8` nicemleme (`K < 64` veya `K % 64 != 0` ise otomatik token-başı fallback).
- `dogrusal8(w_p8, xq_i8, xsc_f32, y_f32, w_off, s_off, y_off, R, K, B, mod)` — SDOT matris çarpımı (`mod=1` row, `mod=0` s64).
- `rope(qk, cos, sin, qk_off, pos, n_head, hd)` — interleaved RoPE rotasyonu.
- `kv_yaz(k, v, kc, vc, layer, pos, max_ctx, kv_dim)` — KV önbellek yazımı.
- `gqa(q, kc, vc, o, att, layer, pos, max_ctx, n_h, n_kv, hd)` — Grouped-Query Attention (`1/sqrt(hd)` dinamik).
- `silu_carp(gate, up, n)` — 4-wide NEON SiLU×Up (6. derece exp polinomu, maks göreli hata `~2e-7`).
- `softmax(x, out, n)` — kararlı max-çıkarılmış softmax.
- `topla_f(a, b, n)` — `a[i] += b[i]` (4-wide NEON).
- `argmax_f(x, n)` — en büyük eleman indisi (eşitlikte küçük indis).
- VM-only yardımcılar (`jyc2.py` derlemesinde henüz yok): `gguf_yukle`, `tok_yukle`, `tok_kodla`, `tok_coz`.

---

## 4. Hata ve Çıkış Kodları

| Çıkış kodu | Anlamı | Kaynak |
|---|---|---|
| `0` | Başarılı tamamlanma | Normal çıkış |
| `1` | Derleme/sözdizimi/tip hatası veya VM `Exception` | `jyc2.py`, `jytron.py` |
| `2` | Çalışma zamanı güvenlik/sınır ihlali (`oob`, `div0`, `fdiv0`, `NaN` in `topkf`/`topkf_tek`, `yarim` `>65535`, `paket`/`paket8`/`int8` taşması, negatif indis) | `jyc2.py` (`oob`) |
| `3` | `mmap` bellek ayırma hatası | `jyc2.py` (`mfail`) |
| `4` | Dosya açılamadı / `lseek` / okuma hatası | `yukle`, `dosya_oku_sha` |
| `5` | Dosya boyutu uyuşmuyor / kısa okuma | `yukle`, `dosya_oku_sha` |
| `6` | `SHA-256` özet uyuşmazlığı | `yukle`, `dosya_oku_sha` |
| `7` | 4-bit `paket` içinde yasak kod `15` | `yukle` |
| `21` | `dosya_oku` açma/okuma hatası | `jtr_read_file_off` |
| `22` | `dosya_yaz` açma/yazma hatası | `jtr_write_file` |

---

## 5. Güvenlik Garantileri

1. **Tam sınır kontrolü:** `dizi`, `int8`, `yarim`, `tek`, `paket`, `paket8`, `u8_oku`, `u8_yaz` erişimlerinde işaretsiz `cmp + b.hs oob` (`exit 2`).
2. **Sıfıra bölme koruması:** Hem tamsayı `/` hem kayan nokta `/` sıfır bölende `exit 2` (`neg_div_zero.jy`, `neg_fdiv_zero.jy`).
3. **Aralık doğrulama:** `yarim` `0..65535`, `int8` `-128..127`, `paket` `-7..+7` (kod `15` reddedilir: `exit 7`), `paket8` `-128..127`.
4. **Kriptografik bütünlük:** `yukle` ve `dosya_oku_sha` donanım ARMv8 `SHA256H/SHA256H2/SHA256SU0/SHA256SU1` talimatlarıyla okunan baytları doğrular (`exit 6`). `dosya_oku_sha`, `2×64 B` yığın tamponu kullandığı için hedef `tampon` sınırının dışına asla yazmaz.
5. **NaN / sonlu değer kontrolü:** `topkf` ve `topkf_tek` `fcmp s1, s1; b.vs oob` ile NaN'ı reddeder (`exit 2`).
6. **Sıfır libc / sıfır dinamik bağlama:** Üretilen ARM64 ELF'ler yalnızca Linux syscall'larını kullanır (`openat`, `lseek`, `read`, `write`, `close`, `mmap`, `clock_gettime`, `clone`, `futex`, `exit`).

---

## 6. Bilinen Sınırlar

- **`65536` (`yarim` / `u16`) sınırı:** `yarim` değerleri `0..65535` ile sınırlıdır (`65536` -> `exit 2`). `selfhost/lexer_v1.jy` sabit `src[65536]` bayt kaynak sınırı kullanır.
- **Derleyici `ADR` menzili:** `jyc2_tr.py` metin/SHA sabitleri `ADR` (`±1 MB`) ile adreslenir; çok büyük (`>1 MB`) kod bölümleri desteklenmez.
- **Boyut sınırları:** `mmap <= 512 MB`, `vec_heap = 1 MB`, `topk k <= 32`, `B <= 1024`, `tt <= 8`, `R, K <= 1,048,576`, `yukle` dosya adı `<= 255` bayt, VM özyineleme `<= 500`.
- **`kalite` derleme-zamanı semantiği:** `jyc2.py` içinde `kalite("...")` deyimi **derleme zamanında** geçerli `tr_kalite` bayrağını değiştirir; dinamik çalışma zamanı dallanması (değişken argümanlı `kalite`) desteklenmez.
- **Eksik genel amaçlı özellikler:** dinamik dizi/`malloc`, hash `dict`, birinci sınıf dizge/`re`, `argv`, modül `import`, `class`, `try/except`, `u32_oku`/`u64_oku` için henüz `jyc2.py`'de açık üst-sınır kontrolü (`u8_oku`/`u8_yaz`'da var).
- **VM `t25.jy` bağımlılığı:** `t25.jy` VM referansı `numpy` gerektirir; yerel x86-64 sandbox'ta `numpy` olmadığı için `27/28 [emu]`, Termux ARM64'te `28/28`.
- **MoE `dosya_oku_sha` sabiti:** Şu an SHA-256 hex argümanı dizge sabitidir; bu nedenle uzman dağıtımı sabit atlama dallanması (`eger eid == 0 ...`) kullanır.
- **`silu_carp` hassasiyeti:** `jtr_silu_mul` 6. derece exp polinomu kullanır (Python `math.exp`'e göre `~2e-7` göreli fark; büyük çıktı genliklerinde ~`1e-3` mutlak fark doğurabilir).

---

## 7. Ölçümler vs Tahminler (Tabanlarıyla Birlikte)

### 7.1 Gerçek Cortex-A75 (`bq-uni-termux`, `T=1 CPU7`) — v18 Önceki Ölçümler
| Model / Yöntem | Taban / Kaynak | PPL (`12×256` WikiText-2) | `tg32` (`ms/tok`) | `tok/s` | `GB/s` | Oran (taban belirtili) |
|---|---|---|---|---|---|---|
| `llama.cpp f16` (`135M`, `270.89 MB`) | `fa29a616` | `24.4359 ± 1.9465` | — | — | — | Taban (`1.00×` f16) |
| `llama.cpp Q4_K_M` (`135M`, `~93 MB`) | `v16` | `25.6506 ± 2.0232` | `45.26` | `22.09` | — | `1.00×` (`Q4_K_M` taban) |
| `jy_llm_arm64_v18` `135M row kayıpsız` (`135.07 MB`, `g64=1`) | v18 Python-gen | `24.5807` (`+0.59%` vs f16) | `34.53` | `28.96` | — | `1.31×` (`vs llama Q4_K_M 22.09 tok/s`) |
| `jy_llm_arm64_v18` `135M row hızlı` (`g64=0`) | v18 Python-gen | `25.5295` (`+4.48%` vs f16) | `26.34` (taslak `23.55`) | `37.97` (`42.46`) | `5.735` (taslak) | `1.72×–1.92×` (`vs llama Q4_K_M 22.09 tok/s`) |
| `llama.cpp Q8_0` (`360M`) | v18 (`T=1`) | — | `75.36` | `13.27` | — | `1.00×` (`Q8_0` taban) |
| `jy_llm_arm64_v18` `360M row kayıpsız` (`362.70 MB`, `g64=1`) | `127348ab`, `1793c20e` | `17.0448 ± 0.0771` | `76.73` | `13.03` | `4.727` | `0.982×` (`vs llama Q8_0 13.27 tok/s`) |
| `jy_llm_arm64_v18` `360M row hızlı` (`g64=0`) | `127348ab`, `1793c20e` | `17.4028 ± 0.0770` | `60.57` | `16.51` | `5.988` | `1.244×` (`vs llama Q8_0 13.27 tok/s`) |
| `135M JQ4K sym32_mixed` (`101.33 MB`, `g64=1`) | `c5c40401` | `27.9495 ± 0.0807` | — | — | — | — |
| `135M JQ4K sym32_i8` / `asym64_i8` (`88.27 MB`, `g64=1`) | `c5c40401` | `31.8836` / `33.4992` | — | — | — | — |

### 7.2 v19 Doğrulamalar (`arm64_emu` vs Gerçek Cortex-A75 `bq-uni-termux`, `T=1 CPU 7`)

| Doğrulama | `[emu]` (`x86-64`) | Gerçek Cortex-A75 (`T=1 CPU 7`) |
|---|---|---|
| `arac/test.sh --vm` | `10/10 \| 18/18 \| 27/28` (`t25.jy`: `numpy` yok) | **`10/10 \| 18/18 \| 28/28` (`kaldi: 0`)** |
| `verify_kayipsiz_parity.py` | **`14/14` `max_d=0.0`, `SHA-256 MATCH`** | **`14/14` `max_d=0.0`, `SHA-256 MATCH`** (`0` stderr; `a75_ns` wall incl. `fork/exec`) |
| `selfhost/verify_lexer.py` (`12,996 B`) | **`7/7` `.jytok` `SHA-256 MATCH`** | **`7/7` `.jytok` `SHA-256 MATCH`** (`0` stderr) |
| `selfhost/verify_parser.py` (`32,972 B`) | **`5/5` `.jybc` `SHA-256 MATCH`** | **`5/5` `.jybc` `SHA-256 MATCH`** (`0` stderr) |

- **Native `ornek/smollm2_135m.jy` ELF (`14,424 B`, 0 stderr, `T=1 CPU 7`, `12×256` WikiText-2 `n=1536` second-half `nxt=128..255`):**
  - `f16src_row` `"kayıpsız"` (`g64=1`): PPL **`24.5772 ± 1.9533`** (`ppl255=29.1461`, `124.11s`, `+0.58%` vs f16, `-0.0035` vs `v18 24.5807`).
  - `f16src_row` `"hızlı"` (`g64=0`): PPL **`25.5258 ± 2.0367`** (`ppl255=30.1634`, `97.84s`, `+4.46%` vs f16, `-0.0037` vs `v18 25.5295`).
  - `v17_row` `"kayıpsız"` (`g64=1`): PPL **`25.8481 ± 2.0265`** (`ppl255=30.8949`, `131.57s`, `-0.0038` vs `v18 25.8519`).
  - Hız (`smollm2.jp8` == `v17_row.jp8`, 3 koşu medyanı; `f16src` aynı boyut/düzen): `"kayıpsız"` `pp64=30.07 tok/s (33.26 ms/tok)`, `tg32=32.87 ms/tok (30.42 tok/s, 1.38× vs Q4_K_M 22.09)`; `"hızlı"` `pp64=40.70 tok/s (24.57 ms/tok)`, `tg32=24.19 ms/tok (41.34 tok/s, 1.87× vs Q4_K_M 22.09)`.
  - `v19` vs `v18` sabit `-0.0035..-0.0038` PPL farkı (`Δnll ≈ -0.00014 nats/tok`), `jtr_softmax` 6. derece exp polinomu normalizasyon sabiti farkıdır.
- **Sentetik MoE (`8` uzman, `2` aktif, `d=64`, `d_ff=128`) vs aynı toplam parametreli yoğun FFN (`d=64`, `d_ff=1024`, ikisi de `196,608` FFN ağırlığı) — uzman başına tek seferlik önbellekli SHA-256:**
  - Doğruluk: `neg_dosya_oku_sha rc=6`, `neg_moe_cached_bad rc=6`, `cold_loads=8`, `warm_reloads=0`, MoE VM==ELF==Cached `top2=['2', '1']`, **`max_d=0.000e+00`** (`sha=7d5513093a73ee02`), Dense VM vs ELF `max_d=9.766e-04` (`max_rel=1.610e-06`, `PASS-POLY`).
  - Analitik tahmin: FFN MAC/tok `49,664` vs `196,608` (**`3.96×`**); ağırlık bayt/tok `50,960 B` vs `200,832 B` (**`3.94×`**).
  - `[emu]` dinamik talimat (CPU döngüsü **değildir**): `dense=99,350`, `moe_compute=36,538` (`2.72×`), `moe_uncached_sha=137,425` (`0.72×`), `moe_cached_cold1=317,842`, `moe_cached_8c+8w=1,735,845`.
  - **Gerçek Cortex-A75 (`500` iter):** `dense=61.45 us/tok` (`1.00×`), `moe_compute=16.45 us/tok` (**`3.74×`** `vs dense`), `moe_warm_cached=17.83 us/tok` (**`3.45×`** `vs dense`, **`28.77×`** `vs uncached`), `moe_uncached_sha=512.93 us/tok` (`0.12×` `vs dense`). İlk yükleme+SHA (`cold`): **`1553.92 us`** (8 uzman, **`194.24 us/uzman`**; 1. tok `421.46 us`, `load=396.50 us`). Başa-baş: **`35.6 token`**.
  - Gerçek açık küçük MoE modeli (örn. `OLMoE-1B-7B` ~4 GB Q4, `Qwen1.5-MoE-A2.7B` ~7+ GB Q4): telefonun **`~1.13 GB MemAvailable`** RAM'ine sığmadığı için **`ölçülmedi`**.
- **Self-hosting notu (`fn` scoping & diğer kısıtlar):** Hem `jytron.py` VM (`self.env[a]`) hem `jyc2.py` (`fn_ltypes`) `fn` içi skaler atamaları yerel kapsar (`dizi st[8]` gerekir); çıplak `fn()` çağrısı sözdizimi hatasıdır; VM `u32_yaz` yalnızca `paket8` destekler.

---

## 8. Kanıtlanmayan İddialar

- `8× / 15× / 20×` genel hızlanma iddiaları (**kanıtlanmadı**).
- `JQ4K`'nın `llama.cpp Q4_K_M` kalite/hız eşitliği (**kanıtlanmadı**; mevcut `int8 row` hem kalite hem hızda öndedir).
- `sdot_batch_opt` için tepe GMAC/s'nin `>43.3%` üstüne çıkması (**kanıtlanmadı**; ölçülen tepe `43.3%`, `5.52/12.76 GMAC/s` `960×2560 b8`).
- Spekülatif çözme `360M+135M` `T=1` hızlanması (`0.357×–0.683×` ölçüldü, `<1×`).
- Gerçek küçük MoE modelinin telefon RAM'inde çalışabilirliği (**ölçülmedi / sığmıyor**).
- Tam self-hosted `jyc2` derleyicisi (**yapılmadı**; lexer ve çekirdek parser tamamlandı, `jyc2` kod üreticisi/register allocator yapılmadı).
- Enerji / watt / joule-per-token ölçümleri (**sensör okunamıyor — ölçülmedi**).
