# Jytron v2 — Detaylı Mühendislik ve Ölçüm Raporu

**Tarih:** 2026-12-19  
**Dal:** `arena/1e013b28-jytron` (taban: `085f1d0`)  
**Ölçüm ortamı ayrımı:**
- **Gerçek ARM64 BQ telefon (`bq-uni-termux`, `aarch64`, Python 3.14.4, `numpy 2.5.5`):**
  - Topoloji: `6× Cortex-A55` (`0xd05`, CPU 0–5) + `2× Cortex-A75` (`0xd0a`, CPU 6–7), `BogoMIPS 52.00`, `asimddp fphp asimdhp`.
  - Bu oturumda Supabase köprüsü üzerinden **canlı derlendi, doğrulandı ve ölçüldü** (`sonuc/arm64_v2_baseline.json`, `arm64_v2_opt.json`, `arm64_v2_opt2.json`, `arm64_v2_final.json`).
- **Yerel `x86_64` ortamı:**
  - Intel Xeon @ 2.60 GHz (2 çekirdek, Python 3.11.2, `numpy 2.4.6`, `gcc 12.2.0 -O3 -mavx2 -mfma -mf16c`)
  - **`arac/arm64_emu.py`**: Saf Python AArch64 ELF64 doğrulayıcı/yürütücü (W^X, int/FP/NEON/`SDOT`/`SHA-256`). **Fonksiyonel bit-birebir doğrulama içindir, hız ölçümü değildir.**
- **Tarihsel ARM64 logları (`jytron-pack-b-workcopy.zip` -> `sonuc/`):** Ayrı etiketlenmiştir.

---

## 1. Tamamlanan Yazılım ve Dil Çalışmaları

| Bileşen | Değişiklik | Doğrulama |
|---|---|---|
| `jyrun.py` | `jyc2.compile_code(code, funcs)` ile `fn` desteği düzeltildi | `arac/test_v2_kernels.py` (`jyrun_fn_fix`) PASS |
| `jytron.py` | 4 yeni opcode (32–35: `MATMUL4`, `SMATVEC4`, `TOPK`, `MATVEC4E`); tırnak-duyarlı `lex()` (`#` metin içinde korunur); `Parser.expect_id` doğrulaması; `Q15` sınıf belgelemesi; `--metrics` ve `vm.metrics` sayaçları; 1.048.576 eleman sınırı; `mvf` ofset desteği | `testler/t25.jy --metrics`, `lexer_and_parser_guards`, 25/25 regresyon PASS |
| `jyc2.py` | **`65.536` dizi sınırı kaldırıldı:** tüm diziler `x28` tabanlı `mmap` arenasına taşındı (1.048.576 eleman / 512 MB üst sınır); `pks` 16B hizalı; `syn` 4256 B (`B` alanı 128, `mm_xbuf` işaretçisi 136, işçi yığınları 160+); `NOKTA4`/`MATVEC4` taşma denetimleri; **`MATVEC4` 2-satır döşeme + `ld2+uzp1+fcvtl+fmla4s_e`** (`M` bit-20 düzeltmesi dahil); **`MATMUL4` 4-token ağırlık/ölçek paylaşımı + 64B-hizalı `mm_xbuf` (256 KB) parça-harmanlı döşeme** (Cortex-A75 L1D çakışma giderici); **`SMATVEC4`** (sütun-ana seyrek, `cbz` sıfır aktivasyon atlama); **`TOPK`/`TOPKF`** (`NaN` reddi `b.vs`, aliasing derleme reddi); **`MATVEC4E`** (MoE tek uzman); `embed` rodata bağlantısı | `test_v2_kernels.py` **25/25 PASS** (emu) + **29/29 PASS canlı ARM64** (`bq-uni-termux`, `apply_and_run_final.py`) |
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

### 3C. Canlı ARM64 BQ Telefon (`bq-uni-termux`, `6× A55 + 2× A75`) — **29/29 Test PASS**

**Kök neden bulgusu (`diag_mm.py`):** `K=2048` ikinin kuvveti olduğunda `matmul4s` içinde 4 token satırına eşzamanlı adım atmak Cortex-A75 L1D önbellek kümelerinde **2.90× yavaşlamaya** yol açıyordu (`1024×2048`: `1483.5 us/tok` vs `1024×2016`: `510.9 us/tok`; `512×2048`: `0.724` vs `512×2016`: `0.260 ns/MAC`). Ayrıca `smatvec4s` içine eklenen `8B` blok atlama dalı rastgele %68–81 sıfırda **%10.5 yavaşlattığı** için geri alındı (`opt2 -> final`).

**Çözüm:** `MATMUL4` başlangıcında `clone()` öncesi 4-token gruplarını `mm_xbuf` içine `[c: t0(128B), t1(128B), t2(128B), t3(128B)]` şeklinde **ardışık 512B döşemeler** halinde tek seferde paketleyip `4qp` hızlı yoluna geçmek (`B4==0`, `K<128` veya `B4*K>262144` ise otomatik `4q` geri düşüş).

#### Canlı ARM64 Evrimi (Cortex-A75 CPU 7 medyan duvar `us` / parantez içi CPU `us`)

| Ölçüm (`bq-uni-termux`, CPU 7) | Baseline v2 (`b9313e3e`) | Opt 1 (`ld2+fmla4s_e`, `69e411f2`) | Final (+`mm_xbuf`, `a5466169`) | Kazanç (vs Base) | vs `numpy fp32` |
|---|---:|---:|---:|---:|---:|
| **`t25` `matvec4s` B=1, T=1** | 264.05 (248.35) | 228.91 (221.98) | **231.53 (223.93)** *(opt2: 208.43)* | **1.14×–1.27×** | **3.57×** (`827.14`) |
| **`t25` `hybrid_sparse` (L1+L2/L3)** | 246.50 (233.98) | 243.63 | **225.19 (226.99)** | **1.09×** | **3.67×** (`827.14`) |
| **`t25` `matmul4s` B=2** (tok başına) | 270.55 | 217.26 | **200.96 (201.37)** | **1.35×** | **4.12×** |
| **`t25` `matmul4s` B=4** (tok başına) | 249.49 | **146.33** | 172.10 (**154.09**) | **1.45×–1.70×** | **4.81×–5.37×** |
| **`t25` `matmul4s` B=8** (tok başına) | 229.68 | 145.37 | **143.68 (138.92)** | **1.60×** | **5.76× wall / 5.82× cpu** |
| **`1024×2048` `mm_B4` T=1** (tok baş.) | 1,819.95 (`7.28 ms`) | 1,482.23 (`5.93 ms`) | **475.36 (`1.90 ms`)** | **3.83×** | **4.00×** (`1,900.02`) |
| **`2048×4096` `mv_T1`** (`33.55 MB`) | 3,401.67 | 3,203.10 | **2,936.18 (3,045.80)** | **1.16×** | **2.62×** (`7,679.07`) |
| **`2048×4096` `mm_B4` T=1** (tok baş.) | 7,382.68 (`29.53 ms`) | 4,005.46 (`16.02 ms`) | **1,864.70 (1,705.23)** | **3.96×** | **4.12×** (`7,679.07`) |
| **`4096×4096` `mv_T1`** (`67.11 MB`) | 6,822.97 | 6,089.03 | **5,859.89 (5,831.07)** | **1.16×** | **2.67×** (`15,637.38`) |
| **`4096×4096` `mv_T2` (CPU 6,7)** | 5,073.35 | 5,508.89 | 5,273.08 *(opt2: 4,858.59)* | ~1.0× | **2.97×–3.22×** |
| **`4096×4096` `mm_B4` T=1** (tok baş.) | 14,336.98 (`57.35 ms`) | 7,902.10 (`31.61 ms`) | **3,431.92 (3,398.33)** | **4.18×** | **4.56×** (`15,637.38`) |
| **`smatvec4s` `1024×2048` zero %0** | 2,099.30 | 2,088.61 | **1,993.36 (1,909.83)** | 1.05× | 0.95× |
| **`smatvec4s` `1024×2048` zero %68** | 629.41 | 665.36 | **623.93 (612.52)** | *(and7 geri alındı)* | **3.05×** (`1,900.02`) |
| **`smatvec4s` `1024×2048` zero %81** | 387.14 | 432.51 | **421.29 (393.17)** | *(and7 geri alındı)* | **4.51×** (`1,900.02`) |
| **`moe_8×512×512` `top2` vs `all8`** | 229.41 / 982.35 | 310.94 / 944.89 | **229.34 / 995.58** | **`4.34× wall / 4.24× cpu`** | — |
| **Bağımsız W^X ELF (`jypack`)** | 455,680 B, 31.74 ms | 459,776 B, 24.13 ms | **459,776 B, 31.75 ms** | **29/29 PASS** | — |

#### Çift Büyük Çekirdek (`CPU 6,7`, Cortex-A75) Bonus `matmul4s` Sonuçları (`a5466169`)

| Matris & Batch | `T=2` Toplam Duvar | **Token Başına Duvar** | CPU Toplam | vs `numpy fp32` (`T=1`, tek çekirdek) | vs `q15 mv_T1` |
|---|---:|---:|---:|---:|---:|
| `1024×2048`, `B=4`, `T=2` | 2,111.54 us | 527.88 us/tok | 2,916.00 us | **3.60×** (`1,900.02 us`) | 1.48× |
| **`2048×4096`, `B=4`, `T=2`** | **5,154.18 us** | **1,288.55 us/tok** | 8,013.50 us | **5.96×** (`7,679.07 us`) | **2.28×** |
| **`4096×4096`, `B=4`, `T=2`** | **11,116.99 us** | **2,779.25 us/tok** | 16,164.00 us | **5.63×** (`15,637.38 us`) | **2.11×** |
| **`4096×4096`, `B=8`, `T=2`** | **15,444.43 us** | **1,930.55 us/tok** | 28,327.75 us | **8.10×** (`15,637.38 us`) | **3.04×** |

*(8 token `4096×4096` `T=2` toplam duvar süresi `15.44 ms`, tek çekirdek `numpy fp32`'nin **1 token** süresinden (`15.64 ms`) bile kısadır!)*

### 3D. Tarihsel ARM64 BQ Telefon Logları (`sonuc/` zip'ten — Önceki Oturum)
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
| `q15 TABLO` (4.5b vs FP32) | `+0.0089 bpc` (0 değil, ~%0.45) | **7.1×** (FP32'ye göre) | **Canlı ARM64 `t25` `3.57×` vs `numpy fp32`** (`2.62×–2.67×` büyük matris) / `4.78×` tarihsel ARM64 / `3.13×` x86_64 DRAM |
| `matmul4s` (`B=4..8`, çok-token) | **0 (kayıpsız, bit-birebir)** | **4.00×–8.00×** (token başına) | **Canlı ARM64 `4096×4096`: `1.71×` (`B=4 T=1`), `3.04×` (`B=8 T=2`) vs `q15 mv_T1`; `8.10×` vs tek çekirdek `numpy fp32`!** (`1.28×` L2 / `1.62×` DRAM x86_64) |
| `smatvec4s` (hibrit L2/L3 seyrek) | `+0.0183` PTQ *(yeniden QAT ile kapanıyor)* | **1.75×–1.77×** (tüm ağ) | **Canlı ARM64 `1024×2048` tek katman: `3.05×` (%68) / `4.51×` (%81) vs `numpy fp32`**; `1.61×` (L2 tüm ağ x86_64); tek katman DRAM `3.79×`–`6.72×` |
| Speculative (`4-gram`, `K=4..8`) | **0 (kayıpsız, %100 exact)** | **3.05×–3.74×** | `1.50×` NumPy `K=1` / `0.78×` AVX2 L2 / `1.08×` AVX2 DRAM |
| MoE (`top-2 / 8 uzman`) | Mimariye bağlı | **4.00×** | **Canlı ARM64 `4.34× wall / 4.24× cpu`** / `4.01×` x86_64 |
| 64-sütun paylaşımlı `fp16` ölçek | `+0.0063` (vs 32'lik QAT) | Ölçekte **2.00×** | Ölçek yüklemesi %50 azalır |
| Üçlü (`-1,0,+1`) 500-adım QAT | `+0.2604` (ağır kayıp) | ~1.8×–2.1× (vs 4.5b) | Henüz optimize edilmedi |

- **“Kayıp sıfır” iddiası:** 4.5-bit `-7..+7` + `TABLO` için **yanlış**; gerçek kayıp `+0.0089 bpc`. Sıfır kayıp yalnızca `fp16` (`+0.0000`) ile ölçüldü.
- **“Tek başına çekirdekle 20× hızlanma” iddiası:** **Yanlış.** Tek başına yoğun `4.5-bit` en iyi `~3.1×–4.8×` bandında; **20×+** ancak **MoE (`4×`) + seyrek aktivasyon (`1.8×–3.8×`) + 4-bit niceleme (`3.1×–4.8×`)** gibi **birden fazla ortogonal kaldıracın büyük DRAM-bound modelde** birleşmesiyle yaklaşılabilir (ör. `L3 %81` sıfır katmanda tek başına bile `21.02×` görüldü, ama `L1` yoğun olduğu için uçtan uca toplam çok daha düşüktür).

---

## 6. Sınırlar ve Sonraki Yol Haritası

1. **Canlı ARM64 doğrulaması tamamlandı (`bq-uni-termux`, 29/29 PASS):** Yeni çekirdekler (`matmul4s`, `smatvec4s`, `topk`, `matvec4e`), `big_array_120k`, çok iş parçacıklı `clone`/`futex` (`T=2,4`), bağımsız W^X `jypack` ELF ve L1D çakışma giderici `mm_xbuf` gerçek Cortex-A75 üzerinde doğrulandı.
2. **Sütun-ana tam QAT eğitimi:** `L1` satır-ana + `L2/L3` sütun-ana hibrit eğitimle `+0.0183 bpc` yeniden niceleme farkını kapatmak.
3. **`jyc2.py` dil açığı:** VM'de bulunan ondalık sayılar, vektörler, `sub_i <= 4000B` çerçevesi, `fn` <=8 parametre, ve `jyc.compile_code` monkeypatch temizliği.
4. **Küçük modelde çoklu iş parçacığı ek yükü + `64-sütun` ölçek yolu:** `t25` (`447 KB`) boyutunda `T=2` bariyer/futex maliyeti `1.77 ms` olduğundan `T=2` sadece `>= 4096×4096` / büyük modellerde kârlıdır; `64-sütun` paylaşımlı `fp16` ölçek (`4.25 bit`, `-0.0067 bpc` daha iyi vs 2-satır) ve AVX-512 `VNNI` yolu açık fırsattır.
5. **Üretim modeli ölçeği & canlı speculative döngüsü:** `100 MB+` gerçek Transformer / MoE mimarisiyle `4-gram` taslak + `matmul4s` doğrulamasını gerçek ARM64 DRAM duvarında uçtan uca ölçmek.
6. **Bu oturumdaki `sonuc/` JSON/ikili çıktıları:** `.gitignore` kapsamında olduğu için repoya eklenmedi; yerel testler `arac/*.py`, canlı ARM64 sonuçları `bq-uni-termux:~/jytron/sonuc/arm64_v2_{baseline,opt,opt2,final}.json` içindedir.
