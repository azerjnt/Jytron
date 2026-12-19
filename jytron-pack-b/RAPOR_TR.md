# Jytron v2 — Detaylı Mühendislik ve Ölçüm Raporu

**Tarih:** 2026-12-19  
**Dal:** `arena/1e013b28-jytron` (taban: `085f1d0`)  
**Ölçüm ortamı ayrımı:**
- **Bu oturumda canlı çalıştırılanlar:**
  - `x86_64` Intel Xeon @ 2.60 GHz (2 çekirdek, Python 3.11.2, `numpy 2.4.6`, `gcc 12.2.0 -O3 -mavx2 -mfma -mf16c`)
  - **`arac/arm64_emu.py`**: Saf Python AArch64 ELF64 kod çözücü/yürütücü (W^X segment denetimi, ARMv8-A int/FP/NEON/`SDOT`/`SHA-256`, Linux syscall'lar; `clone` için `-11` EAGAIN tek-iş-parçacıklı geri düşüş). **Fonksiyonel bit-birebir doğrulama içindir, hız ölçümü değildir.**
- **Tarihsel ARM64 BQ telefon logları (`jytron-pack-b-workcopy.zip` -> `sonuc/`):** Bu oturumda **yeniden koşulmamıştır** (bu ortamda ARM64 donanımı veya `qemu-aarch64` yoktur). Karşılaştırma tablolarında ayrı etiketlenmiştir.

---

## 1. Tamamlanan Yazılım ve Dil Çalışmaları

| Bileşen | Değişiklik | Doğrulama |
|---|---|---|
| `jyrun.py` | `jyc2.compile_code(code, funcs)` ile `fn` desteği düzeltildi | `arac/test_v2_kernels.py` (`jyrun_fn_fix`) PASS |
| `jytron.py` | 4 yeni opcode (32–35: `MATMUL4`, `SMATVEC4`, `TOPK`, `MATVEC4E`); tırnak-duyarlı `lex()` (`#` metin içinde korunur); `Parser.expect_id` doğrulaması; `Q15` sınıf belgelemesi; `--metrics` ve `vm.metrics` sayaçları; 1.048.576 eleman sınırı; `mvf` ofset desteği | `testler/t25.jy --metrics`, `lexer_and_parser_guards`, 25/25 regresyon PASS |
| `jyc2.py` | **`65.536` dizi sınırı kaldırıldı:** tüm diziler `x28` tabanlı `mmap` arenasına taşındı (1.048.576 eleman / 512 MB üst sınır); `pks` 16B hizalı; `syn` 4256 B (`B` alanı 128, işçi yığınları 160+); `NOKTA4`/`MATVEC4` `umulh` + `rr*kk<=0x7FFFFFFF` taşma denetimleri; **`MATMUL4`** (4-token döşeme + 1-token kuyruk), **`SMATVEC4`** (sütun-ana seyrek, `cbz` sıfır aktivasyon atlama + `fmla4s_e`), **`TOPK`/`TOPKF`** (`NaN` reddi `b.vs`, aliasing derleme reddi), **`MATVEC4E`** (MoE tek uzman dilimi); `embed` rodata bağlantısı | `arac/test_v2_kernels.py` — 10/10 altın test + tüm yeni çekirdekler **VM == ARM64 ELF bit-birebir** |
| `jyyk.py` | `x19 -> x28` dizi tabanı; **`<8B` paket kopyalama taşma hatası (`cbz`)** düzeltildi; gömülü `embed` salt-okunur segment desteği (çalışma anında ARM64 SHA-256 + nibble `15` denetimi hâlâ zorunlu) | `pack15` tek kuyruk (`1,7,17,33,65`), `bad_tail` (`rc=7`), `bad_sha` (`rc=6`), `t25_standalone.elf` PASS |
| `jyasm.py` | `write_elf_with_rodata()` — 2 segmentli **W^X** ELF64 (`PT_LOAD R-X` kod + sayfa hizalı `PT_LOAD R--` salt-okunur gömülü model) | `jypack.py inspect` -> `wx_ok: true` |
| `jypack.py` | Tek dosya paketleyici: `build-elf` (bağımsız gömülü W^X ARM64 ELF), `build-pkg` (`JYPK\x01` + JSON manifest + SHA-256), `verify`, `inspect` | Boş `/tmp` dizininde harici `model.q15` olmadan `t25_standalone.elf` (455.680 B) **256/256 bit-birebir** PASS |
| `disa_col.py` | `model_q.npz` -> sütun-ana `sonuc/model_col.q15` (409.600 B, SHA-256: `08d98945...de72a`, 0..14 nibble, rezerve `15` yok) | `eval_full_100k.py` + `jy_bench_c.c` doğrulandı |
| `arac/arm64_emu.py` | Saf Python AArch64 ELF64 doğrulayıcı/yürütücü (W^X denetimi dahil) | `t25.jy` 5.450.056 komut, 256/256 bit-birebir |
| `arac/test_v2_kernels.py` | Tek komutta tüm dil/çekirdek/paket/altın test paketi | **25/25 PASS** |

**Not (Bayat `PROJE.md` maddesi):** Başlatılmamış `paket` hücrelerinin `-7` yerine `0` (`0x77`, nibble `7`) olması zaten `jytron.py` ve `jyc2.py` içinde uygulanmıştı; bu oturumda `zero_1/7/17/33/65` testleriyle ARM64 emülasyonunda yeniden doğrulandı.

---

## 2. Kalite, Seyreklik, Ölçek Yolu ve Düşük Bit (100.000 Holdout Örneği)

Betik: `arac/eval_full_100k.py` (`sonuc/eval_full_100k.json`)  
Veri kümesi: Python stdlib iç bölmesi (`train = 7.178.230 B`, `holdout = 841.008 B`, `n = 100.000` benzersiz konum).  
*(Not: `model_f` bu holdout kesitinde `1.9760 bpc` vermektedir; eski tarihsel `is_olc.log` ise farklı bir stdlib kesitinde `2.1093 bpc` ölçmüştü. Tüm delta değerleri kendi baseline'ına göre hesaplanır.)*

| Yöntem | Bit/Ağırlık | `bpc` | `Δbpc` (vs `model_f`) | Not |
|---|---:|---:|---:|---|
| `model_f` FP32 (baseline) | 32.00 | **1.9760** | 0.0000 | Yoğun referans |
| `fp16` | 16.00 | 1.9760 | +0.0000 ± 0.0000 | Kayıpsız |
| `Q4_0` (asimetrik -8..+7) | 4.50 | 1.9944 | +0.0184 ± 0.0007 | Standart 4-bit kıyas |
| `q15` düzgün (-7..+7 tam sayı) | 4.50 | 1.9988 | +0.0228 ± 0.0008 | `TABLO` olmadan |
| **`q15 TABLO` (PTQ, `model_f`'den)** | 4.50 | **1.9904** | **+0.0144 ± 0.0006** | **`Q4_0`'dan daha iyi** |
| **`q15 TABLO QAT` (`model_q`, fp32 act)** | 4.50 | **1.9848** | **+0.0088 ± 0.0006** | Üretim QAT modeli |
| **`q15_native_row` (`TABLO` + `fp16` + `int8` act)** | 4.50 | **1.9849** | **+0.0089 ± 0.0006** | `int8` aktivasyon ek kaybı sadece **+0.0001** |
| `q15_native_row_fmla_order` | 4.50 | 1.9849 | +0.0089 ± 0.0006 | `rmse=0.0`, `top1=1.0` (aynı float32 sırası) |
| `q15 TABLO` **64-sütun paylaşımlı `fp16`** | **4.25** | **1.9911** | **+0.0151 ± 0.0007** | Ölçek belleği **%50 azalır** |
| `q15 TABLO` **2-satır paylaşımlı `fp16`** | 4.25 | 1.9978 | +0.0218 ± 0.0009 | 64-sütundan **+0.0067 bpc daha kötü** |
| `q15 TABLO` 128-sütun paylaşımlı `fp16` | 4.125 | 1.9997 | +0.0237 ± 0.0008 | Ölçek belleği %75 azalır |
| `q15 TABLO` 4-satır paylaşımlı `fp16` | 4.125 | 2.0105 | +0.0344 ± 0.0010 | Önerilmez |
| `q15_sparse_col` (`model_q` repacked PTQ) | 4.50 | 2.0032 | +0.0272 ± 0.0009 | Satır-ana QAT -> sütun-ana yeniden niceleme (`cos=0.9993`, `top1=91.09%`) |
| `2-bit` (-2..+1, f16 ölçek) PTQ | 2.50 | 2.2932 | +0.3172 ± 0.0029 | Çok ağır kayıp |
| Üçlü (`-1,0,+1`) PTQ | 2.50 | 3.8605 | +1.8845 ± 0.0050 | Çöküyor |
| Üçlü (`-1,0,+1`) **500-adım QAT** | 2.50 | 2.2364 | +0.2604 ± 0.0028 | PTQ'dan **1.62 bpc toparlandı**, ama hâlâ 4.5b'nin çok gerisinde |

### Sütun-Ana Yeniden QAT Kontrolü (`sonuc/col_qat_experiment.json`, `n = 20.000`)
- `model_f` FP32: `1.9130 bpc`
- Satır-ana QAT -> sütun-ana PTQ yeniden paket: `1.9403 bpc` (`Δ = +0.0273`)
- **Sütun-ana 500-adım QAT (17.8 s):** `1.9345 bpc` (`Δ = +0.0215`) — `-0.0058 bpc` iyileşme doğrulandı. Tam eğitimle satır-ana QAT'ye yaklaşması beklenir.

### Gerçek Aktivasyon Seyrekliği (100.000 Holdout Ortalaması)

| Katman | Boyut (`K × R`) | Sıfır Eleman % | 32'lik Tam Sıfır Blok % | Yoğun Bayt (Ağırlık+Ölçek) | Sütun-Ana Seyrek Bayt | Okuma Azalması |
|---|---|---:|---:|---:|---:|---:|
| `L1` | `512 × 512` | **0.6%** | 0.000% | 147.456 B | 146.540 B | **1.01×** (yoğun bırak) |
| `L2` | `512 × 512` | **67.5%** | 0.001% | 147.456 B | 48.045 B | **3.07×** |
| `L3` | `512 × 256` | **81.3%** | 0.336% | 73.728 B | 13.842 B | **5.33×** |
| **Toplam** | — | — | — | **368.640 B** | **208.427 B** | **1.77×** |

**Ana bulgu:** 32-elemanlı satır bloğu atlama pratikte **%0.001–%0.34** ile işe yaramaz. Gerçek kazanç **hibrit mimaridedir**: `L1` yoğun satır-ana `matvec4s` + `L2/L3` sütun-ana eleman-düzeyi seyrek `smatvec4s`.  
**Ölçek yolu bulgusu:** **2-satır** paylaşımlı ölçek yerine **64-sütun** paylaşımlı ölçek (aynı nöron satırında) ölçek belleğini yarıya indirip 2-satırdan **-0.0067 bpc daha iyi** kalite verir.

---

## 3. Hız ve Bayt Ölçümleri (`x86_64` C/AVX2 vs Önbellek Dışı DRAM vs Tarihsel ARM64)

### 3A. Gerçek `model.q15` (447 KB — L2 Önbellek İçi!) — `arac/jy_bench_c.c`
Derleme: `gcc -O3 -std=c11 -mavx2 -mfma -mf16c`  
Doğrulama: **`t25_mismatches = 0`** (256/256 IEEE-754 bit-birebir `testler/t25.beklenen`).

| Çekirdek (`x86_64` Xeon AVX2) | `us / token` | `q15 B=1`'e göre | `FP32 C`'ye göre | Okunan Ağırlık+Ölçek / tok |
|---|---:|---:|---:|---:|
| `fp32_dense_b1` (C/AVX2 baseline) | 85.22 us | — | 1.00× | 2.62 MB (tüm katmanlar fp32) |
| `q15_matvec4s` (`B=1`) | 77.52 us | 1.00× | **1.10×** | 368.640 B |
| `q15_matmul4s` (`B=2`, tail) | 79.97 us | 0.97× | 1.07× | 184.320 B (2× azalma) |
| `q15_matmul4s` (`B=4`, 1 tam tile) | **60.44 us** | **1.28×** | **1.41×** | **92.160 B** (4× azalma) |
| `q15_matmul4s` (`B=8`, 2 tam tile) | **59.05 us** | **1.31×** | **1.44×** | **46.080 B** (8× azalma) |
| **`q15_hybrid_sparse` (`L1` yoğun + `L2/L3` `smatvec4s`)** | **48.12 us** | **1.61×** | **1.77×** | **210.704 B** (**1.75×** azalma) |
| **MoE 8 uzman (`512×512`), tümü yoğun** | 226.50 us | — | — | 1.179.648 B |
| **MoE 8 uzman (`512×512`), `top-2` aktif** | **56.43 us** | **4.01×** (vs 8 uzman) | — | **294.912 B** (**4.00×** azalma) |

*(Neden 447 KB modelde `q15_b1` sadece `1.10×` vs C/AVX2 FP32? Çünkü model L2/L3 önbelleğe sığıyor ve AVX2'de donanım `SDOT` yok: `abs + sign + maddubs + madd + hsum` decode yükü baskın çıkıyor.)*

### 3B. Önbellek Dışı (DRAM-bound!) Büyük Model — `arac/jy_bench_dram.c`
Boyut: 4 katman × `(2048 × 4096)` = **33,55M parametre** (`128.00 MiB` FP32 vs `18.00 MiB` 4.5-bit Q15).

| Çekirdek (`x86_64` Xeon AVX2, DRAM) | Süre / tok | `q15 B=1`'e göre | `FP32 DRAM`'a göre | Efektif Bant |
|---|---:|---:|---:|---:|
| `fp32_b1` (128 MiB okuma) | 13.666 ms | — | 1.00× | 9.37 GB/s |
| `q15_matvec4s` (`B=1`, 18 MiB okuma) | 4.372 ms | 1.00× | **3.13×** | 4.12 GB/s *(hâlâ yarı hesap-sınırlı)* |
| `q15_matmul4s` (`B=4`, 10.816 ms/çağrı) | **2.704 ms** | **1.62×** | **5.05×** | — |
| `q15_matmul4s` (`B=8`) | 2.722 ms | 1.61× | 5.02× | — |
| `q15_smatvec4s` (`%68` sıfır — `L2` gerçekliği) | **1.154 ms** | **3.79×** | **11.84×** | — |
| `q15_smatvec4s` (`%81` sıfır — `L3` gerçekliği) | **0.650 ms** | **6.72×** | **21.02×** | — |
| Speculative (`B=4` verify @ `2.67 tok/ver` projeksiyon) | 4.051 ms | 1.08× | 3.37× | *(AVX2 decode yükü yüzünden kısıtlı)* |

*(Uyarı: `q15_smatvec4s` için `%68`/`%81` sayıları yalnızca **tek bir seyrek katman** (`L2` veya `L3`) içindir; `L1` neredeyse yoğun (`%0.6` sıfır) olduğundan tüm ağ için gerçekçi kazanç `L1+L2+L3` birleşiminde ölçülmelidir — 3 katmanlı `model.q15`'te **1.61×–1.77×**.)*

### 3C. Tarihsel ARM64 BQ Telefon Logları (`sonuc/` zip'ten — BU OTURUMDA YENİDEN KOŞULMADI)
- `bench.log`: `t25` native `234.0 us` vs `numpy_fp32` `682.4 us` (`2.92×`).
- `bench_matched.log` (cpu 0, 4000 geçiş): native `415.1 us` vs `model_q` dense FP32 `1983.0 us` (**4.78×**) ve decoded Q4 dense `2027.8 us` (**4.89×**).
- `holdout_native_report.json` (641.636 B): native Q15 `2.116505 bpc` vs `model_f` `2.111137` (`+0.005367`), `model_q` `2.121738` (`-0.005233`), `cos = 0.999569`, `top1 = 93.97%`.
- `kt28` doğrulaması: ELF 8.588 B, 16 bayt exact match (`305d203d3d20275d272c20275f646963`), medyan `17.2 ms` duvar / `10.4 ms` CPU.

---

## 4. Kayıpsız Speculative Decoding (`16 × 64 = 1.024` Otoregresif Holdout Token)

### 4A. Python / NumPy (`arac/eval_speculative.py`, `sonuc/speculative_report.json`)
- Baseline `model_q` Q15 tek-token: `0.493 s` CPU, `368.640 B/token`.
- Taslak A (**4-gram + 3-gram**, `0.17 s` kurulum, ~165 KB tablo):
  - `K=1`: **exact=True**, kabul `%68.2`, `1.68 tok/verify`, hedef `219.960 B/tok` (**1.68×** azalma), CPU `0.329 s` (**1.50×** hızlanma)
  - `K=4`: **exact=True**, kabul `%72.0`, `2.67 tok/verify`, hedef `137.880 B/tok` (**2.67×** azalma), CPU `0.443 s` (**1.11×**)
  - `K=8`: **exact=True**, kabul `%72.8`, `3.14 tok/verify`, hedef `117.360 B/tok` (**3.14×** azalma), CPU `0.436 s` (**1.13×**)
- Taslak B (**Küçük MLP** `C=16, D=8, H=64`, `24.576` ağırlık ≈ `13.8 KB` @ 4.5b, `2.69 s` eğitim):
  - `K=1`: **exact=True**, kabul `%63.6`, `1.63 tok/verify`, CPU `0.332 s` (**1.48×** hızlanma)
  - `K=8`: **exact=True**, kabul `%65.7`, `2.65 tok/verify`, hedef `139.320 B/tok` (**2.65×** azalma), CPU `0.549 s` (`0.90×` — Python döngü ek yükü).

### 4B. C/AVX2 Uçtan Uca (`arac/jy_bench_c.c`, `sonuc/bench_c_x86_64.json`)
- Baseline `B=1`: `0.0790 s` CPU, `368.640 B/tok`.
- `4-gram` taslak + `matmul4s(B=K+1)`:
  - `K=1`: **exact=True**, kabul `%75.5`, `1.75 tok/verify`, hedef `210.960 B/tok` (**1.75×** bayt), `0.0992 s` (`0.80×` CPU)
  - `K=4`: **exact=True**, kabul `%78.6`, `3.05 tok/verify`, hedef `120.960 B/tok` (**3.05×** bayt), `0.1020 s` (`0.78×` CPU)
  - `K=8`: **exact=True**, kabul `%79.0`, `3.74 tok/verify`, hedef **`98.640 B/tok`** (**3.74×** bayt!), `0.1399 s` (`0.57×` CPU)

**Dürüst yorum:** Her koşuda **%100.0 kayıpsız exact match** kanıtlandı ve hedef ağırlık baytı okuması **3.05×–3.74×** düştü. Ancak **küçük 447 KB model L2 önbelleğe sığdığı için** ve `x86_64` AVX2 `matvec4s` decode hesap-sınırlı olduğu için duvar saati hızlanması elde edilmedi. Gerçek hızlanma için **DRAM bant genişliği duvarındaki daha büyük model** veya **ARM64 `SDOT` / AVX-512 `VNNI`** gerekir.

---

## 5. "20×" ve "0 Kayıp" İddiaları Hakkında Dürüst Değerlendirme

| Kaldıraç | Kalite Etkisi (`bpc`) | Ölçülen Bayt Azalması | Ölçülen Hızlanma (Kendi Baseline'ına Göre) |
|---|---|---|---|
| `q15 TABLO` (4.5b vs FP32) | `+0.0089 bpc` (0 değil, ~%0.45) | **7.1×** (FP32'ye göre) | `4.78×` tarihsel ARM64 / `3.13×` x86_64 DRAM / `1.10×` x86_64 L2 |
| `matmul4s` (`B=4`, çok-token) | **0 (kayıpsız, bit-birebir)** | **4.00×** (token başına) | `1.28×` L2 / `1.62×` DRAM (vs `q15 B=1`) |
| `smatvec4s` (hibrit L2/L3 seyrek) | `+0.0183` PTQ *(yeniden QAT ile kapanıyor)* | **1.75×–1.77×** (tüm ağ) | `1.61×` (L2 tüm ağ); tek katman DRAM `3.79×`–`6.72×` |
| Speculative (`4-gram`, `K=4..8`) | **0 (kayıpsız, %100 exact)** | **3.05×–3.74×** | `1.50×` NumPy `K=1` / `0.78×` AVX2 L2 / `1.08×` AVX2 DRAM |
| MoE (`top-2 / 8 uzman`) | Mimariye bağlı | **4.00×** | **`4.01×`** (8 uzman yoğununa göre) |
| 64-sütun paylaşımlı `fp16` ölçek | `+0.0063` (vs 32'lik QAT) | Ölçekte **2.00×** | Ölçek yüklemesi %50 azalır |
| Üçlü (`-1,0,+1`) 500-adım QAT | `+0.2604` (ağır kayıp) | ~1.8×–2.1× (vs 4.5b) | Henüz optimize edilmedi |

- **“Kayıp sıfır” iddiası:** 4.5-bit `-7..+7` + `TABLO` için **yanlış**; gerçek kayıp `+0.0089 bpc`. Sıfır kayıp yalnızca `fp16` (`+0.0000`) ile ölçüldü.
- **“Tek başına çekirdekle 20× hızlanma” iddiası:** **Yanlış.** Tek başına yoğun `4.5-bit` en iyi `~3.1×–4.8×` bandında; **20×+** ancak **MoE (`4×`) + seyrek aktivasyon (`1.8×–3.8×`) + 4-bit niceleme (`3.1×–4.8×`)** gibi **birden fazla ortogonal kaldıracın büyük DRAM-bound modelde** birleşmesiyle yaklaşılabilir (ör. `L3 %81` sıfır katmanda tek başına bile `21.02×` görüldü, ama `L1` yoğun olduğu için uçtan uca toplam çok daha düşüktür).

---

## 6. Sınırlar ve Sonraki Yol Haritası

1. **Gerçek ARM64 BQ telefon testi (kritik açık iş):** Bu ortamda ARM64 donanımı yok; yeni `matmul4s`, `smatvec4s`, `topk`, `matvec4e`, `jypack.py build-elf` ve `big_array_120k` ELF'lerinin gerçek donanımda (özellikle çok iş parçacıklı `clone`/`futex` yoluyla!) koşup süresinin ölçülmesi gerekiyor.
2. **Sütun-ana tam QAT eğitimi:** `L1` satır-ana + `L2/L3` sütun-ana hibrit eğitimle `+0.0183 bpc` yeniden niceleme farkını kapatmak.
3. **`jyc2.py` dil açığı:** VM'de bulunan ondalık sayılar, vektörler, `sub_i <= 4000B` çerçevesi, `fn` <=8 parametre, ve `jyc.compile_code` monkeypatch temizliği.
4. **Donanım `VNNI` / `SDOT` ve `ld2` + 64-sütun ölçek yolu:** AVX2'deki `abs+sign+maddubs+madd` darboğazını AVX-512 VNNI veya ARM64 `SDOT` + 64-sütun paylaşımlı ölçekle kırmak.
5. **Üretim modeli ölçeği:** `100 MB+` gerçek Transformer / MoE mimarisiyle speculative decoding ve `matmul4s` kazançlarını DRAM duvarında yeniden ölçmek.
6. **Bu oturumdaki `sonuc/` JSON/ikili çıktıları:** `.gitignore` kapsamında olduğu için repoya eklenmedi; `arac/eval_full_100k.py`, `arac/eval_speculative.py`, `arac/prep_bench_c.py`, `arac/jy_bench_c.c`, `arac/jy_bench_dram.c` ve `arac/test_v2_kernels.py` ile tamamı yeniden üretilebilir.
