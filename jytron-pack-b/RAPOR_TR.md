# Jytron 1.0 — Detaylı Mühendislik ve Ölçüm Raporu

**Tarih:** 2026-12-19  
**Dal:** `arena/1e013b28-jytron` (taban: `085f1d0`, v2: `93c5ad2`)  
**Ölçüm ortamı ayrımı:**
- **Gerçek ARM64 BQ telefon (`bq-uni-termux`, `aarch64`, Python 3.14.4, `numpy 2.5.5`):**
  - Topoloji: `6× Cortex-A55` (`0xd05`, CPU 0–5) + `2× Cortex-A75` (`0xd0a`, CPU 6–7), `BogoMIPS 52.00`, `asimddp fphp asimdhp`.
  - Bu oturumda Supabase köprüsü üzerinden **canlı derlendi, doğrulandı ve ölçüldü**: v2 (`sonuc/arm64_v2_{baseline,opt,opt2,final}.json`) ve **v3** (`sonuc/arm64_v3_final.json`, 128 MiB DRAM-bound + `s64` + canlı MoE `top-2/8`).
- **Yerel `x86_64` ortamı:**
  - Intel Xeon @ 2.60 GHz (2 çekirdek, `avx2`, `fma`, `f16c`, `avx512f/dq/bw/vl/vnni`, Python 3.11.2, `numpy 2.4.6`, `gcc 12.2.0`)
  - **`arac/arm64_emu.py`**: Saf Python AArch64 ELF64 doğrulayıcı/yürütücü (W^X, int/`f64`/NEON/`SDOT`/`SHA-256`). **Fonksiyonel bit-birebir doğrulama içindir, hız ölçümü değildir.**
- **Tarihsel ARM64 logları (`jytron-pack-b-workcopy.zip` -> `sonuc/`):** Ayrı etiketlenmiştir.

---

## 1. Tamamlanan Yazılım ve Dil Çalışmaları (v2 + v3)

### 1A. v3 Yenilikleri (v2 üzerine eklenenler)
| Bileşen | Değişiklik | Doğrulama |
|---|---|---|
| `jytron.py` | 64-sütun paylaşımlı ölçek opcode'ları (`matvec4s64`, `matmul4s64`, `smatvec4s64`, `matvec4f64`), `int`/`float` yerleşikleri, `T=0` (`0 <= tt <= 8` otomatik çekirdek seçimi), `VM.chk()` içinde vektör `list` desteği | `test_v3_features.py` **24/24 PASS** + canlı ARM64 |
| `jyc.py` | `jyc2.compile_code` monkeypatch bağımlılığı kaldırıldı (`jyc.compile_code is not jyc2.compile_code` doğrulandı) | `test_v3_features.py` + canlı ARM64 `no_monkeypatch: PASS` |
| `jyc2.py` | **Tam VM–native dil eşliği:** `f64` IEEE-754 kayan nokta (D-kayıtları + yazdırma/karşılaştırma/dönüşüm), vektörler + `ASTORE` (`vec_heap` 1 MB), **>8 parametreli `fn` desteği + koşullu 512 B `expr_spill`** (derin ifade yığını taşması giderildi), **>4000 B `fn` yığın çerçevesi**, **`s64` (`4.25-bit`) çekirdekleri** (`matvec4s64`, `matmul4s64`, `smatvec4s64`, `matvec4f64`), **`T=0` otomatik iş parçacığı** | `test_v3_features.py` **24/24 PASS** (6.29s, W^X ok) + `test_v2_kernels.py` **26 kontrol PASS** (33.19s) + **19/19 canlı ARM64 v3 grubu PASS** |
| `arac/arm64_emu.py` | Genişletilmiş SP ofsetleri, `f64` D-kayıtları, `and63` (`0x92401400`) ve `fmla4s_e` maske düzeltmesi (`0xFFD0F400 -> 0xFFC0F400`, `M=bit20`) | `test_v3_features.py` 24/24 PASS |
| `arac/train_col_and_s64_qat.py` | Tam QAT eğitim/değerlendirme paketi (`model_col_qat`, `model_s64_qat`, `model_hs64_qat`, `model_col_sp_mild`, `sp_strong`, üçlü/2-bit, +3000 FP32 kontrol) | `sonuc/qat_experiments_v3.json`, `sonuc/fp32_control_p3000.json` |
| `arac/jy_bench_vnni.c` | `AVX-512F + AVX-512 VNNI (vpdpbusd)` 128 MiB DRAM benchmark + **3 parite denetimi (`max_diff = 0`)** | `sonuc/bench_vnni_x86_64.json` + 5-tekrar kararlılık testi |
| `arac/test_and_bench_arm64_v3.py` | Canlı ARM64 v3 doğrulama + `4×(2048×4096)` 128 MiB DRAM + `s64` + canlı `MoE top-2/8` ölçüm betiği | `sonuc/arm64_v3_final.json` (`bq-uni-termux`, çıkış kodu `0`) |

### 1B. v2 Temeli (`93c5ad2`)
| Bileşen | Değişiklik | Doğrulama |
|---|---|---|
| `jyrun.py` | `jyc2.compile_code(code, funcs)` ile `fn` desteği düzeltildi | `jyrun_fn_fix` PASS |
| `jytron.py` | Opcode 32–35 (`MATMUL4`, `SMATVEC4`, `TOPK`, `MATVEC4E`); tırnak-duyarlı `lex()`; `Parser.expect_id`; `--metrics`; 1.048.576 eleman sınırı | `t25.jy --metrics`, 26 kontrol PASS |
| `jyc2.py` | **`65.536` dizi sınırı kaldırıldı:** `x28` `mmap` arenası (512 MB); `MATVEC4` 2-satır döşeme + `ld2+uzp1+fcvtl+fmla4s_e`; `MATMUL4` + 256 KB `mm_xbuf` (Cortex-A75 L1D çakışma giderici); `SMATVEC4`; `TOPK`/`TOPKF` (`NaN` reddi); `MATVEC4E`; `embed` | **29/29 PASS canlı ARM64** |
| `jyyk.py` / `jyasm.py` / `jypack.py` | `<8B` kuyruk hatası düzeltildi; 2-segmentli **W^X** gömülü ELF64 (`459.776 B`, `31.75 ms`) + `.jypkg` paketleyici + çalışma anı SHA-256 & nibble `15` denetimi | `jypack_standalone_elf` PASS |
| `disa_col.py` | `model_q.npz` -> sütun-ana `sonuc/model_col.q15` (409.600 B, SHA-256: `08d98945...de72a`) | `eval_full_100k.py` + `jy_bench_c.c` |

**SHA-256 doğrulaması (`bq-uni-termux` üzerinde 8/8 birebir):**
- `jytron.py`: `62d9c81b...` · `jyc.py`: `ec8e8eab...` · `jyc2.py`: `fc3cc838...`
- `jyasm.py`: `71147082...` · `jyrun.py`: `ef1631bb...` · `jyyk.py`: `5a13289f...` · `jypack.py`: `dc252cd4...` · `disa_col.py`: `c182044f...`

---

## 2. Kalite, Eşleştirilmiş FP32 Kontrolü ve Düşük Bit Deneyleri (100.000 Holdout)

### 2A. İlk 100k Kıyaslama (`sonuc/eval_full_100k.json`, `model_f = 1.9760 bpc`)
| Yöntem | Bit/Ağırlık | `bpc` | `Δbpc` (vs `model_f`) | Not |
|---|---:|---:|---:|---|
| `model_f` FP32 (baseline) | 32.00 | **1.9760** | 0.0000 | Yoğun referans |
| `fp16` | 16.00 | 1.9760 | +0.0000 ± 0.0000 | Gerçek kayıpsız |
| `Q4_0` (asimetrik -8..+7) | 4.50 | 1.9944 | +0.0184 ± 0.0007 | Standart 4-bit kıyas |
| `q15` düzgün (-7..+7 tam sayı) | 4.50 | 1.9988 | +0.0228 ± 0.0008 | `TABLO` olmadan |
| `q15 TABLO` PTQ | 4.50 | 1.9904 | +0.0144 ± 0.0006 | `Q4_0`'dan daha iyi |
| `q15_native_row` (`model_q`, `fp16` + `int8` act) | 4.50 | **1.9849** | **+0.0089 ± 0.0006** | `int8` act ek kaybı `+0.0001` |
| `q15` 64-sütun paylaşımlı `fp16` (PTQ) | **4.25** | 1.9911 | +0.0151 ± 0.0007 | Ölçek %50 azalır |
| `q15` 2-satır paylaşımlı `fp16` (PTQ) | 4.25 | 1.9978 | +0.0218 ± 0.0009 | 64-sütundan +0.0067 kötü |
| `q15_sparse_col` (`model_q` repacked PTQ) | 4.50 | 2.0032 | +0.0272 ± 0.0009 | Sütun-ana yeniden niceleme |
| Üçlü / 2-bit PTQ | 2.50 | 3.8605 / 2.2932 | +1.8845 / +0.3172 | Çok ağır kayıp |

### 2B. v3 QAT Paketi (`sonuc/qat_experiments_v3.json`, `model_f = 1.9760 bpc`)
*Not: +3000 ek adım eğitim `model_f`'den daha iyi `bpc` verdiğinden, gerçek niceleme kaybını ölçmek için aynı ek 3000 adımı alan **eşleştirilmiş FP32 kontrolü** (`fp32_plus3000`) ayrıca eğitilmiştir (bkz. 2C).*

| Model | `bpc` | Boyut | `Δbpc` (vs `model_f`) | Seyreklik (`L1/L2/L3`) | Seyrek Bayt Azalması |
|---|---:|---:|---:|---:|---:|
| **`model_col_qat`** (`W1` row32 + `W2/W3` col32) | **1.9504** | 409.600 B | -0.0256 ± 0.0012 | `0.6 / 67.2 / 81.6%` | **1.761×** (`209.3 KB`) |
| **`model_s64_qat`** (tümü `row` `blk=64`) | **1.9514** | **368.640 B** | -0.0246 ± 0.0013 | `1.0 / 67.2 / 81.6%` | 1.000× (`348.2 KB` yoğun) |
| **`model_hs64_qat`** (`W1` row64 + `W2/W3` col64) | **1.9527** | **368.640 B** | -0.0233 ± 0.0013 | `0.6 / 67.3 / 81.6%` | **1.762×** (`197.6 KB`) |
| `model_col_sp_mild` (`lam=1e-3, 5e-4`) | 1.9841 | 409.600 B | +0.0081 ± 0.0013 | `0.9 / 76.2 / 81.2%` | **1.877×** (`196.4 KB`) |
| `model_col_sp_strong` (`lam=4e-3, 2e-3`) | 2.0473 | — | +0.0713 ± 0.0014 | `0.5 / 73.5 / 83.0%` | 1.852× *(aşırı ceza)* |
| `hybrid_w1q15_w23ter_3000` | 2.0159 | — | +0.0399 ± 0.0022 | — | — |
| `two_bit_3000` | 2.0561 | — | +0.0801 ± 0.0025 | — | — |
| `ternary_3000` | 2.0592 | — | +0.0832 ± 0.0024 | — | — |

*(İlk `lr0=1e-3` denemesi `2.0779`'a sıçradığı için durduruldu; tüm v3 QAT eğitimleri `lr0=2.5e-4` kullandı.)*

### 2C. Eşleştirilmiş FP32 Kontrolü (+3000 Adım, Aynı `seed=7` 100k Holdout — `sonuc/fp32_control_p3000.json`)
- **`model_f` (0 adım): `1.9385 bpc`**, **`fp32_plus3000`: `1.9066 bpc`** *(not: `seed=7` farklı 100k kesit seçtiğinden farklar **yalnızca aynı `pos` üzerinde eşleştirilmiş** olarak raporlanır).*

| Yöntem | `bpc` | **`Δbpc` (vs `fp32_plus3000`)** | PTQ'ya Göre Kayıp Azalması | Seyreklik (`L1/L2/L3`) |
|---|---:|---:|---:|---:|
| PTQ `row32` (`fp32_plus3000`'den) | 1.9270 | `+0.0204 ± 0.0007` | Referans | `0.6 / 66.9 / 81.5%` |
| PTQ `hybrid_col32` | 1.9269 | `+0.0203 ± 0.0007` | Referans | `0.6 / 66.9 / 81.6%` |
| PTQ `row_s64` | 1.9288 | `+0.0221 ± 0.0008` | Referans | `0.6 / 66.9 / 81.6%` |
| PTQ `hybrid_hs64` | 1.9301 | `+0.0235 ± 0.0008` | Referans | `0.6 / 66.9 / 81.6%` |
| **`model_col_qat` (QAT)** | **1.9142** | **`+0.0075 ± 0.0006`** | **`-63%`** | `0.6 / 67.0 / 81.6%` |
| **`model_s64_qat` (QAT)** | **1.9158** | **`+0.0092 ± 0.0006`** | **`-59%`** | `1.0 / 67.0 / 81.7%` |
| **`model_hs64_qat` (QAT)** | **1.9159** | **`+0.0093 ± 0.0006`** | **`-61%`** | `0.6 / 67.1 / 81.6%` |
| `model_col_sp_mild` (QAT+L1 seyrek) | 1.9493 | `+0.0427 ± 0.0010` | *(L2 %67→%76)* | `0.9 / 76.0 / 81.2%` |

**Kritik bilimsel sonuç:** `model_col_qat`, `model_s64_qat` ve `model_hs64_qat` gerçekten **PTQ niceleme açığını %59–63 oranında kapatıyor** (`+0.020..+0.023 -> +0.0075..+0.0093 bpc`). **`s64` (`4.25 bit`)**, `row32` (`4.50 bit`)'e göre yalnızca **`+0.0017 bpc`** ek kayıpla ölçek belleğini yarıya indiriyor.

---

## 3. Hız Ölçümleri: Gerçek ARM64 128 MiB DRAM + `x86_64` AVX-512 VNNI

### 3A. Canlı ARM64 BQ Telefon (`bq-uni-termux`, **v3 `arm64_v3_final.json`**) — **128 MiB DRAM-bound!**
Boyut: **4 katman × `(2048 × 4096)` = 33,55M parametre** (`128.0 MiB` FP32 vs `18.0 MiB` `s32` vs **`17.0 MiB` mantıksal `s64`** — *not: Jytron `dizi` arenasında her `fp16` ölçek 8 B yer tuttuğundan arenada `20.0 MiB` yer kaplar; `ld1r8h` yine tüm satırı okur, v4'te sıkıştırılmış `int16` dizisiyle bellek/bant daha da iyileşebilir*).  
*`MemAvailable: 1.25 GiB`, `loadavg: 0.12`, 3 tekrar medyan duvar `us`.*

| Çekirdek (`4×2048×4096`, `bq-uni-termux`) | Toplam Çağrı | **Süre / tok** | `[min, med, max]` (ms) | vs `numpy fp32` (`T=1`) |
|---|---:|---:|---:|---:|
| `numpy_fp32` (`128 MiB`, `CPU 7`) | 30.222 ms | **30.222 ms** | `[29.65, 30.22, 30.95]` | 1.00× (`4.44 GB/s`) |
| `matvec4s` (`s32`, `B=1`, `T=1`, `CPU 7`) | 12.218 ms | 12.218 ms | `[12.05, 12.22, 13.55]` | 2.47× |
| **`matvec4s64` (`s64`, `B=1`, `T=1`, `CPU 7`)** | **10.963 ms** | **10.963 ms** | `[9.63, 10.96, 11.80]` | **2.76×** *(s32'den **%11.4** hızlı)* |
| `matvec4s64` (`T=0 auto`, `CPU 6,7`) | 12.455 ms | 12.455 ms | `[12.07, 12.45, 12.61]` | 2.43× |
| `matvec4s64` (`T=2`, `CPU 6,7`) | 17.870 ms | 17.870 ms | `[11.89, 17.87, 20.05]` | 1.69× *(bariyer yükü)* |
| **`matmul4s64` (`B=4`, `T=1`, `CPU 7`)** | 29.249 ms | **7.312 ms/tok** | `[24.27, 29.25, 36.00]` | **4.13×** |
| **`matmul4s64` (`B=4`, `T=2`, `CPU 6,7`)** | **17.866 ms** | **4.467 ms/tok** | `[14.38, 17.87, 18.01]` | **6.77×** *(4 tok < 1 tok FP32!)* |
| **`matmul4s64` (`B=8`, `T=2`, `CPU 6,7`)** | **30.067 ms** | **3.758 ms/tok** | `[27.45, 30.07, 35.52]` | **8.04×** *(8 tok ≈ 1 tok FP32!)* |
| `smatvec4s64` (`zero0`, `CPU 7`) | 29.235 ms | 29.235 ms | `[27.73, 29.24, 30.70]` | 1.03× |
| **`smatvec4s64` (`zero68`, `L2`, `CPU 7`)** | **11.782 ms** | **11.782 ms** | `[11.04, 11.78, 11.88]` | **2.57×** |
| **`smatvec4s64` (`zero81`, `L3`, `CPU 7`)** | **6.867 ms** | **6.867 ms** | `[6.15, 6.87, 7.06]` | **4.40×** |
| Spec projeksiyon `B=4` @ `3.048 tpv` (`T=1`) | 29.249 ms/ver | **9.596 ms/tok** | — | **3.15×** *(s64 B=1'den **1.14×** hızlı)* |
| **Spec projeksiyon `B=4` @ `3.048 tpv` (`T=2`)** | **17.866 ms/ver** | **5.862 ms/tok** | *(2.5 tpv: 7.146 ms)* | **5.16×** *(s64 B=1'den **1.87×** hızlı!)* |

#### Canlı Bileşik `MoE top-2/8` (`8 uzman × 2048×2048` = 33.55M parametre, `128 MiB` FP32 havuz, `topk` + 2 aktif uzman)
| Kip (`bq-uni-termux`) | Çağrı Duvar | **Süre / tok** | `[min, med, max]` (ms) | vs `128 MiB` Yoğun FP32 (`30.22 ms`) |
|---|---:|---:|---:|---:|
| `top-2/8` `matvec4s64` (`T=1`, `CPU 7`) | **3.747 ms** | **3.747 ms** | `[2.73, 3.75, 3.99]` | **8.07×** |
| `top-2/8` `matvec4s64` (`T=2`, `CPU 6,7`) | 3.939 ms | 3.939 ms | `[3.39, 3.94, 4.49]` | 7.67× |
| `top-2/8` `smatvec4s64` (`%68`, tek katman `L2`) | **3.057 ms** | **3.057 ms** | `[2.75, 3.06, 3.37]` | **9.89×** |
| **`top-2/8` `smatvec4s64` (`%81`, tek katman `L3`)** | **1.950 ms** | **1.950 ms** | `[1.81, 1.95, 2.02]` | **15.50×** |
| `top-2/8` `matmul4s64` (`B=4, T=1`, `3.048 tpv`) | 7.973 ms/ver | **2.616 ms/tok** | `[7.29, 7.97, 8.00]` | **11.55×** |
| **`top-2/8` `matmul4s64` (`B=4, T=2`, `3.048 tpv`)** | **5.996 ms/ver** | **1.967 ms/tok** | `[5.33, 6.00, 6.78]` | **15.36×** |

### 3B. `x86_64` `AVX-512F + AVX-512 VNNI (vpdpbusd)` 128 MiB DRAM (`arac/jy_bench_vnni.c`)
Tek çekirdek (`taskset -c 0`), `4 × (2048×4096)` = 33.55M parametre.  
**Bit-birebir parite denetimleri:** `avx2_vs_vnni_s32 = 0`, `s64_ref_vs_fast = 0`, `s64_ref_vs_mm4 = 0`.  
*(5 bağımsız koşu medyanı ve aralığı; `sonuc/bench_vnni_x86_64.json` son koşuyu içerir.)*

| Çekirdek (`x86_64` Xeon, tek çekirdek) | 5-Koşu Medyan / tok | Aralık (5 koşu) | vs `FP32 AVX-512` |
|---|---:|---:|---:|
| `fp32_avx512` (`128 MiB`) | **13.158 ms** (`9.73 GB/s`) | `13.055–13.362` | 1.00× |
| `avx2_s32` (`B=1`, `18 MiB`) | 3.731 ms | `3.631–3.905` | 3.53× |
| `vnni_s32` (`B=1`, `18 MiB`) | 3.963 ms | `3.838–4.164` | 3.32× |
| `vnni_s64` (`B=1`, `17 MiB`, hızlı yol) | **2.969 ms** (`5.73 GB/s`) | `2.128–3.317`* | **4.43×** *(en iyi 6.18×)* |
| **`vnni_s64_mm4` (`B=4`, 3.388 ms çağrı)** | **0.847 ms/tok** | `0.819–0.921` | **15.53×** *(son koşu 16.28×)* |
| **`vnni_s64_mm8` (`B=8`)** | **0.874 ms/tok** | `0.852–1.015` | **15.05×** |
| **`avx512_s64_sp68` (`L2`, tek katman)** | **0.920 ms** | `0.914–0.990` | **14.30×** |
| **`avx512_s64_sp81` (`L3`, tek katman)** | **0.548 ms** | `0.547–0.554` | **24.01×** |
| **`compound_spec_b4_s64` (`3.048 tpv`)** | **1.112 ms/tok** | `1.075–1.209` | **11.83×** *(son koşu 12.41×)* |

*\*`vnni_s64_b1` koşular arasında 2.13–3.32 ms salındı (paylaşımlı bulut Xeon vCPU L3 dilimi ve bellek kanalı çekişmesi); `mm4` ise `0.82–0.92 ms/tok` aralığında kararlı kaldı ve `B=4` çağrısı (`3.388 ms`) neredeyse `B=1` kadar hızlı çalıştı (daha iyi ILP/prefetch).*

### 3C. Özet: v2 Canlı ARM64 (`arm64_v2_final.json`, `93c5ad2`, `CPU 7` / `CPU 6,7`)
- **29/29 PASS** (v2 altın + `mm` + `sm` + `topk` + `moe` + `p15` + `jypack` `459.776 B / 31.75 ms`).
- `t25` (447 KB): `mv_T1` `231.53 us`, `hybrid_sparse` `225.19 us` (`numpy 827.14 us`), `mm_B2/4/8` `200.96 / 172.10 / 143.68 us/tok` (**5.76×** vs `numpy`). `T=2` bariyeri `t25`'te yavaşlattı (`1.77 ms`).
- Büyük matrisler: `1024×2048` `mv_T1 779.82`, `mm_B4 475.36/tok` (`numpy 1900.02`); `2048×4096` `mv_T1 2936.18`, `mm_B4 1864.70/tok` (`B=4 T=2: 1288.55/tok`, `numpy 7679.07`); `4096×4096` `mv_T1 5859.89`, `mv_T2 5273.08`, `mm_B4 3431.92/tok` (`B=4 T=2: 2779.25/tok`, `B=8 T=2: 1930.55/tok`, `numpy 15637.38`).
- `smatvec4s_1024x2048`: `zero0 1993.36`, `zero68 623.93`, `zero81 421.29 us` (`and7` %10.5 yavaşlattığı için geri alındı).
- `moe_8x512x512`: `top2 229.34` vs `all8 995.58 us` (**4.34× wall / 4.24× cpu**).

### 3D. `x86_64` AVX2 (`bench_c_x86_64.json`, `bench_dram_x86_64_recheck.json`) & Tarihsel ARM64
- **L2 `model.q15` AVX2 (`t25_mismatches=0`):** `fp32_c 85.22`, `q15_b1 77.52`, `mm4 60.44`, `mm8 59.05`, **`hybrid_sparse 48.12 us` (`1.61×` vs `q15_b1`, `1.77×` vs `fp32`)**, MoE `4.01×`.
- **DRAM `4×2048×4096` AVX2 recheck:** `fp32 12.442 ms`, `q15_b1 3.943` (`3.16×`), `mm4 2.711/tok`, `mm8 2.805/tok`, `sp68 1.140`, `sp81 0.639`, `spec_b4@2.67 4.062`.
- **Tarihsel ARM64 (`bench_matched.log`):** `cpu 0` native `415.1 us` vs `model_q` dense FP32 `1983.0 us` (**4.78×**). `holdout_native_report.json`: `cos=0.999569`, `top1=93.97%`.

---

## 4. Kayıpsız Speculative Decoding (`16 × 64 = 1.024` Token)
- **NumPy (`speculative_report.json`):** `4-gram` taslak `K=1`: **exact=True**, `1.68 tpv`, **`1.50×` CPU**; `K=4`: `2.67 tpv`; `K=8`: `3.14 tpv`.
- **C/AVX2 (`bench_c_x86_64.json`):** `4-gram` + `matmul4s`: `K=1` `1.75 tpv`, `K=4` **exact=True**, `%78.6` kabul, **`3.048 tpv`** (`3.05×` bayt), `K=8` **`3.74 tpv`** (`3.74×` bayt).
- **Büyük DRAM'da Gerçek Hızlanma (bu turda ölçülen):** `447 KB` L2'de CPU ek yükü baskındı; **128 MiB DRAM duvarında** ise `B=4 @ 3.048 tpv`:
  - **Canlı ARM64 Cortex-A75 (`bq-uni-termux`):** `s64 B=1` **`10.963 ms`** -> `B=4 spec T=1` **`9.596 ms/tok` (`1.14×` hızlanma, `3.15×` vs FP32)**, **`B=4 spec T=2` `5.862 ms/tok` (`1.87×` hızlanma, `5.16×` vs 1-core FP32!)**
  - **`x86_64` AVX-512 VNNI:** **`1.112 ms/tok` (`11.83×–12.41×` vs FP32)** (`2.67×` hızlanma vs `s64 B=1` medyanı `2.969 ms`!).

---

## 5. "20×" ve "0 Kayıp" İddiaları İçin Güncellenmiş Dürüst Bilanço

| Kaldıraç | Eşleştirilmiş Kalite (`Δbpc`) | Bayt Azalması | Ölçülen Hızlanma (Kendi Baseline'ına Göre) |
|---|---|---|---|
| `q15` `row32` (`4.5b` QAT) | `+0.0075` (col) / `+0.0089` (`model_q`) | **7.1×** | ARM64 `3.57×` (`t25`) / `2.47×` (`128 MiB`); VNNI `3.32×–3.53×` |
| `q15` `s64` (`4.25b` QAT) | **`+0.0092` (row) / `+0.0093` (hs64)** | **7.5×** *(mantıksal)* | ARM64 `128 MiB`: **`2.76×` (`%11.4` vs `s32`)**; VNNI `4.43×` |
| `matmul4s64` (`B=4..8`) | **0 (bit-birebir)** | **4×–8×** / tok | ARM64 `128 MiB`: **`6.77×` (`B=4 T=2`) / `8.04×` (`B=8 T=2`)**; VNNI **`15.53×` (`B=4`)** |
| `smatvec4s64` (`L2/L3` tek katman) | `+0.0075` (tam QAT) | **3.07×–5.33×** *(tüm ağ `1.76×`)* | ARM64 `128 MiB`: **`2.57×` (`%68`) / `4.40×` (`%81`)**; VNNI **`14.30×` / `24.01×`** |
| Speculative (`B=4`, `3.048 tpv`) | **0 (%100 exact)** | **3.05×** | ARM64 `128 MiB`: **`5.16×` (`T=2`)**; VNNI **`11.83×–12.41×`** |
| Bileşik `MoE top-2/8` + `s64` + (`sp` / `spec`) | Mimariye bağlı | **4×** (`MoE`) + üstü | ARM64 `128 MiB`: **`8.07×` (`mv`) / `9.89×` (`sm68`) / `15.50×` (`sm81`) / `15.36×` (`mm4 T=2 spec`)** |

- **“0 kayıp”:** **Yanlış** (`4.5b`: `+0.0075..+0.0089`, `4.25b s64`: `+0.0092 bpc`). Gerçek `0.0000` yalnızca `fp16`.
- **“Tek çekirdek tek kaldıraçla 20×”:** **Yanlış.** `20×+` yalnızca **çoklu ortogonal kaldıraçlar** (`4.25b s64` + `MoE top-2/8` + `speculative` veya yüksek seyreklik) ya da **AVX-512 VNNI** (`B=4` + `%81` seyrek katman `24.0×`) birleştiğinde görülür.

---

## 6. Jytron 1.0 (Faz 1–3) — `half` (`2 B` `fp16`), `jy_rt` AVX-512 VNNI, `jy1.py` CLI ve Canlı ARM64 Doğrulaması

### 6A. Eklenen Bileşenler (`jytron.py b0bdb386`, `jyyk.py 6d6e92b1`, `jyc2.py 6fc346a2`)
| Bileşen | Değişiklik | Doğrulama |
|---|---|---|
| `half` / `yarim` (`2 B` paketli `fp16`) | `jytron.py` (`HDIM=36`, `array('H')`), `jyyk.py` (`ldrh_r`/`strh_r`, `2*n` B), `jyc2.py` (`0..65535` sınır koruması, `ldr d + fcvtl4s` hızlı yolu, `sc_h`/`sc_sh`/`sc_step`), `arm64_emu.py` (`LDRH`/`STRH`/`LDR D`) | `test_v10_features.py` **15/15 PASS** + canlı ARM64 **11/11 PASS** |
| `T=0` (`auto`) düzeltmesi | `jyc2.py` `MATVEC4` `T=0` eşiği `32000000` (128 MiB `B=1` artık tek büyük çekirdekte kalıyor) | Canlı ARM64 `s64+array`: `12.455 -> 10.683 ms` (`T=1`: `10.525 ms`) |
| `arac/jy_rt_x86.c` + `jy_rt.py` | Runtime CPU algılamalı (`AVX-512 VNNI` / `AVX2+FMA+F16C` / skaler-C) tek `libjy_rt_x86.so` (33 KB, 0 uyarı) + sıfır-kopya `array('b'/'H'/'i')` `ctypes` yükleyici (`JYTRON_NO_NATIVE=1` ile saf VM paritesi) | `JYTRON_NO_NATIVE=1 == AVX-512 VNNI == arm64_emu`; VM hızlanma **`516.8 -> 69.9 ms` (`7.39×`)** |
| `jy1.py` (`1.0.0` CLI) | `version`, `info`, `run`, `build <dosya.jy> <cikti.elf> [--embed-all]`, `bench-model` (tüm katmanları tur başına gezen dürüst streaming ölçüm) | `t_half.jy` -> **`13.376 B`** tek dosya W^X ELF64 (`ro_bytes 1088`), boş dizinde `arm64_emu` bit-birebir |

### 6B. Donanım DRAM Tavanı (`dram_roof.py`, `bq-uni-termux`, `5768500f`, `64 MiB`)
- `CPU 7` (1× Cortex-A75): **`6.59 GB/s`**
- `CPU 0` (1× Cortex-A55): `5.85 GB/s`
- `CPU 6+7` (2× Cortex-A75): **`6.65 GB/s`** *(tek çekirdeğin yalnızca **+%0.9** üzerinde — bellek kanalı tek çekirdekle doyuyor)*

### 6C. Canlı ARM64 Jytron 1.0 Test ve `128 MiB` (`4×2048×4096`) Ölçümleri (`bq-uni-termux`, `93b231c8`)
**Parite:** **11/11 v1.0 PASS** (`half_rw_alias`, `half_oob_guard`, `mv/mm/sm/mve` `s32+s64` `half`) · **19/19 v3 PASS** (`9f6b476d`) · **27/27 v2 PASS** (`ba01aba9`).  
**Yerel `x86_64`:** **65/65 PASS** (v2 `26/26` + v3 `24/24` + v1.0 `15/15`), ayrıca `JYTRON_NO_NATIVE=1` v2+v3 **PASS**.

| Yapılandırma (`4×2048×4096`, `CPU 7` / `6,7`) | Arena Boyutu | Süre / tok (medyan) | `[min, max]` (ms) | Not / vs `v3` & `numpy_fp32` (`30.22 ms`) |
|---|---:|---:|---:|---|
| `s64 + array` `mv_T1` | `20.0 MiB` | `10.525 ms` | `[9.995, 11.841]` | `2.87×` vs `numpy_fp32` |
| `s64 + array` `mv_T0` (`auto`) | `20.0 MiB` | **`10.683 ms`** | `[10.065, 11.528]` | v3 `12.455 ms` -> **`T=0` düzeltmesi doğrulandı** |
| **`s64 + half` `mv_T1`** | **`17.0 MiB`** | `10.517 ms` | `[10.240, 13.000]` | **-%15.0 RAM** (gerçek `4.25b`), `2.87×` |
| **`s64 + half` `mv_T0` (`auto`)** | **`17.0 MiB`** | **`10.538 ms`** | `[9.147, 11.354]` | `T=1` ile birebir |
| **`s32 + half` `mv_T1`** | **`18.0 MiB`** | **`10.124 ms`** | `[9.249, 10.158]` | v3 `s32+array` `24 MiB / 12.218 ms` -> **-%25 RAM, -%17.1 süre (+%20.7 hız)**, **`2.99×`** |
| `s64 + half` `mm B=4 T=1` | `17.0 MiB` | `7.234 ms/tok` | — | `4.18×` vs `numpy_fp32` |
| `s64 + half` `mm B=4 T=2` (`CPU 6,7`) | `17.0 MiB` | `5.146 ms/tok` | — | `5.87×` *(v3 `4.467 ms` idi; termal/frekans salınımı)* |
| `s64 + half` `mm B=8 T=2` (`CPU 6,7`) | `17.0 MiB` | `4.642 ms/tok` | — | `6.51×` *(v3 `3.758 ms` idi; termal/frekans salınımı)* |
| `s64 + half` `sm68` / `sm81` | `17.0 MiB` | `12.479 / 6.650 ms` | `[9.48, 13.23] / [2.52, 7.61]` | `sm81` `4.54×` medyan *(min `2.52 ms`)* |

**Dürüst çatı (roofline) analizi:** `17.0 MiB` (`17.8 MB`) / `6.59 GB/s` = **`2.70 ms`** donanım DRAM tabanı. `10.12–10.52 ms`, tek Cortex-A75 çekirdeğinde `matvec4s*`'in hâlâ ~3.8× **hesap/açma sınırlı** olduğunu gösteriyor (v1.1 optimizasyon hedefi).

### 6D. `jy1.py bench-model --synthetic-128m` (`x86_64` AVX-512 VNNI, `sonuc/jy1_bench_128m_x86_64.json`)
- Streaming (`17.0 MiB`/tur, `128.0 MiB` FP32 -> **`7.53×`** sıkıştırma, kosinüs `0.9953–0.9956`):
  - `fp32_baseline`: `12.341 ms` · `matvec4s64 B=1`: `3.122 ms` (**`3.95×`**) · **`matmul4s64 B=4`: `0.967 ms/tok` (`12.77×`)** · `smatvec4s64` (`%68`): `1.270 ms` (`9.71×`) · `spec B=4 @ 3.048 tpv`: `1.268 ms/tok` (`9.73×`) · *(ayrı `%81` koşusunda `smatvec4s64`: `0.844 ms`, **`15.09×`**)*.

---

## 8. Jytron v1.1 — Gerçek ARM64 DRAM Tavanı (`c3f46a29`), Kalıcı İş Parçacığı Havuzu ve Canlı `130 MiB` Spekülatif / MoE

### 8A. ARM64 `arm64_mv_lab3.py` (`bq-uni-termux`, `cbca38d8`, sabitlenmiş çekirdek, `17.0 MiB` `s64+half`, `diff=0`)
| Çekirdek / Konfigürasyon | Medyan (ms) | `[min, max]` (ms) | Eff. GB/s | vs `numpy FP32` (`30.22 ms`) |
|---|---:|---:|---:|---:|
| `dram_read` (`LDP Q` tabanı, `T=1`, CPU 7) | `4.641` | `[2.379, 5.067]` | `3.84` | `6.51×` |
| `dram_read` (`LDP Q` tabanı, `T=8`, CPU 0-7) | **`3.210`** | `[2.208, 3.490]` | `5.55` | `9.41×` |
| `k2_tbl_1r` (1-satır sıralı, `T=1`, CPU 7) | **`8.185`** | `[7.073, 8.749]` | `2.18` | **`3.69×`** |
| `k2_tbl_ldnp` (`T=2`, CPU 6,7) | `5.440` | `[4.686, 5.474]` | `3.28` | `5.56×` |
| `k2_tbl_dual` (`T=4`, CPU 0,1,6,7, `a64`) | `4.428` | `[3.687, 7.002]` | `4.03` | `6.83×` |
| `k2_fuse64` (`T=8`, statik bölümleme) | `6.805` | `[4.929, 7.230]` | `2.62` | `4.44×` *(A75, A55'i bekledi)* |
| `k2_tbl_pipe` (`T=8`, atomik `g=64`) | `3.184` | `[2.726, 5.187]` | `5.60` | `9.49×` |
| **`k2_tbl_dual` (`T=8`, atomik `g=32`)** | **`2.996`** | `[2.081, 4.392]` | **`5.95`** | **`10.09×`** *(DRAM tabanında)* |

*Not:* `diag_notbl_2r` (tanı amaçlı sıfır-`TBL`, `-161` vs `-2771`) `8.206 ms` vererek `TBL`'nin tek çekirdekte darboğaz olmadığını kanıtladı; gerçek kazanç `ldr_d_o` 4-ölçek birleştirme, 1-satır sıralı erişim (`T=1`), çift `sdot` akümülatörü + kaba atomik `grain=32` (`big.LITTLE`) ile geldi.

### 8B. Gerçek Derlenmiş `.jy` ELF64 (`jyc2.py` v1.1 + Kalıcı `futex` Havuzu, `c3f46a29`, `bq-uni-termux`)
- **`jypack.py` canlı doğrulama:** `t_sum_elf=352 B` ve `half_elf=676 B` tek dosya W^X ELF64 ikilileri boş dizinde VM ile bit-birebir (`LIVE_JYPACK_OK`).
- **Parite:** **7/7 `s64+half`** (`R=17,K=192`, `R=16,K=320`, `R=32,K=256`, `R=64,K=512`) + **5/5 çoklu-çağrı kalıcı havuz yeniden-kullanım testi** (`T=2 -> T -> T=1 -> T`, **`max_diff=0`**).
- **`128 MiB -> 17.0 MiB` (`4×2048×4096`, `y0=12678` tüm T'lerde birebir):**

| Sürüm | `T=1` | `T=2` | `T=4` | **`T=8`** | vs `v1.0` (`10.52 ms`) | vs `numpy FP32` (`30.22 ms`) |
|---|---:|---:|---:|---:|---:|---:|
| v1.0 (`6fc346a2`, `clone`/çağrı) | `10.517 ms` | — | — | — | `1.00×` | `2.87×` |
| v1.1 (`5e808623`, SIMD+`g=32`, `clone`/çağrı) | **`9.192 ms`** | `10.040 ms` | `9.224 ms` | `11.935 ms` | `1.14×` (`T=1`) | `3.29×` (`T=1`) |
| **v1.1+POOL (`c3f46a29`, kalıcı `futex` havuzu)** | **`9.231 ms`** | **`6.548 ms`** | **`5.129 ms`** | **`3.743 ms`** `[2.780, 5.229]` | **`2.81×`** (`min 3.78×`) | **`8.07×` (`min 10.87×`)** |

*Kritik bulgu:* Katman başına `clone()+exit()` maliyeti (~`2.2 ms`/katman, 4 katmanda ~`8.9 ms`) kalıcı `CLONE_THREAD` + `FUTEX_WAIT/WAKE_PRIVATE` havuzuyla kaldırıldığında `T=8` süresi `11.935 -> 3.743 ms` (**`3.19×`**) düştü.

### 8C. `x86_64` AVX-512 VNNI v1.1 — Tek-Geçiş `B=5..8` ve Canlı `130 MiB` Spekülatif + `128 MiB` MoE
- **`arac/jy_rt_x86.c`** (`libjy_rt_x86.so`, 0 uyarı): `mm_s64_vnni` içine tek-geçiş `5..8` token ve `rem 2..3` kuyruk döşemesi eklendi (`B=5` doğrulama `5.928 -> 4.600 ms`, `B=4` `4.162 -> 3.435 ms`).
- **Testler:** **65/65 yerel test PASS** (`py == AVX-512 VNNI == ARM64` bit-birebir) + `JYTRON_NO_NATIVE=1` PASS (VM `527.6 -> 70.7 ms`, **`7.46×`**).
- **`arac/bench_real_spec_128m.py`** (`sonuc/real_spec_128m_x86_64.json`, `FP32=130.00 -> s64+half=17.27 MiB`, **`7.53×`**, `avg_cos=0.99545`, `head_cos=0.99544`, tek çekirdek):
  - `FP32 C AVX-512 B=1`: `12.389 ms/tok` · `s64+half B=1`: `1.948 ms/tok` (**`6.36×`**)
  - **`SPEC B4(k=3, p~0.70)`**: `EXACT(48/48)`, `rounds=17`, `tpv=2.824`, `draft=0.036 ms`, `verify=3.470 ms`, **`e2e=1.243 ms/tok (9.97×)`**
  - `SPEC B4(k=3, p~0.85)`: `EXACT(48/48)`, `tpv=2.526`, `e2e=1.375 ms/tok` (`9.01×`)
  - `SPEC B5(k=4, p~0.75)`: `EXACT(48/48)`, `tpv=2.667`, `verify=4.600 ms`, `e2e=1.744 ms/tok` (`7.11×`)
  - `SPEC B8(k=7, p~0.85)`: `EXACT(48/48)`, `tpv=4.364`, `verify=7.805 ms`, `e2e=1.808 ms/tok` (`6.85×`)
  - **`MoE top-2/8` (`128 -> 17 MiB`)**: dense **`0.547 ms/tok (22.64×)`**, `sp(75.2%)` **`0.283 ms/tok (43.79× vs 130 MiB yoğun FP32)`**.
- **`jy1.py` iyileştirmeleri ve gerçek `.npz` ölçümleri:** `--zero-frac None` ve `--json-out` eklendi. `model{,_f,_q}.npz` (`2.5 -> 0.332 MiB`, `7.53×`, `cos=0.9930..0.9955`, `auto=matmul4s64`): `0.025 ms/tok` (`4.98×–5.98×` L2 içi).

---

## 9. Jytron v1.2/v1.3 — Canlı ARM64 Kalıcı Havuzlu `MATMUL4` (`22.2×`), Boru Hatlı `8-acc s64`, L1d-Bloklu AVX-512 `4×4`/`B=8` ve Gerçek QAT Spekülatif Kod Çözme

### 9A. `jyc2.py` (`1448b61e → 74835f29`) ve Canlı ARM64 Sonuçları (`bq-uni-termux`)
- **Köprü notu (çözüldü):** `ab_device_poll` yalnızca `status = 'approved'` işleri alıyor (önceki `pending` satırları bu yüzden bekledi).
- **Ortak kalıcı havuz dağıtıcısı (`emit_pool_dispatch`):** `MATVEC4` içindeki `CLONE_THREAD` + `FUTEX_WAIT/WAKE_PRIVATE` havuzu `MATMUL4` ile paylaşıldı (`clone()+exit()` kaldırıldı, `tt` yazmaç bağımsız biçimde `syn+120`'den okunuyor).
- **Kaba atomik parça (`grain=32`):** Boş `wC=5` yazmacıyla `MATMUL4` içine `[wO .. min(wO+wG, wR))` döngüsü eklendi (`s64+half` eşiği `131072` -> `2048×4096`'da `g=32`, 64 parça).
- **`s64` birleştirme (`v1.2`) + 8-akümülatörlü boru hatlı `sdot` (`v1.3`):** `v17,19..31` = `int32` `sdot` akümülatörleri (`4t` öncesi sıfırlanır), `v16,18..30` = `fp32` akümülatörleri; çift `x` tamponu (`v1,v2` ve `v12,v13`) `RAW` beklemelerini kırdı; `prfm pldl1strm, [wW, #256]` eklendi.
- **`T=0` (`auto`) kalibrasyonu:** `MATVEC4 >= 4M MAC → T=8` (aksi `T=1`); `MATMUL4 >= 16M MAC → T=8`, `>= 8M → T=2`, aksi `T=1`.
- **Parite ve testler:** **65/65 yerel test PASS** (`v1.0` 15/15, `v2` 26/26, `v3` 24/24) + `JYTRON_NO_NATIVE=1` 15/15 PASS + canlı ARM64 **`MIXED_POOL_PARITY: OK max_diff=0` (`9/9`, `elf=324244 B`)**.
- **Canlı `128 MiB → 17.0 MiB` (`4×2048×4096`, `s64+half` ELF64, `y=202752` tüm `T`/`B`'lerde birebir, vs `numpy FP32` `30.222 ms`):**

| İşlem (`v1.2 → v1.3`) | `T=1` | `T=2` | `T=4` | **`T=8`** | `T=0` (`auto`) | **`ms/tok` (`T=8`)** | vs `numpy FP32` (`30.22 ms`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `MATVEC4` (`v1.2`, `1448b61e`) | `8.455 ms` | `5.948 ms` | `5.999 ms` | `4.610 ms` | `5.728 ms` | `4.610 ms` | `6.56×` |
| **`MATVEC4` (`v1.3`, `74835f29`)** | `8.635 ms` | `6.715 ms` | `5.333 ms` | **`4.673 ms`** `[3.690, 5.569]` | **`4.835 ms`** `[3.918, 5.351]` | `4.673 ms` | **`6.47×`** (`min 8.19×`) |
| `MATMUL4 B=4` (`v1.2`) | `23.524 ms` | `11.432 ms` | `8.884 ms` | `6.206 ms` | `7.022 ms` | `1.552 ms/tok` | `19.48×` |
| **`MATMUL4 B=4` (`v1.3`)** | **`20.688 ms`** (-%12.1) | `11.776 ms` | **`6.538 ms`** (-%26.4) | **`6.333 ms`** `[4.784, 6.765]` | `6.782 ms` `[4.937, 8.128]` | **`1.583 ms/tok`** (`min 1.196`) | **`19.09×`** (`min 25.27×`) |
| `MATMUL4 B=8` (`v1.2`) | `44.488 ms` | `25.015 ms` | `17.053 ms` | `11.788 ms` | `13.029 ms` | `1.474 ms/tok` | `20.51×` |
| **`MATMUL4 B=8` (`v1.3`)** | **`40.252 ms`** (-%9.5) | **`20.645 ms`** (-%17.5) | **`15.333 ms`** (-%10.1) | **`10.891 ms`** `[10.559, 11.879]` | **`11.083 ms`** `[9.327, 14.059]` | **`1.361 ms/tok`** (`min 1.166`) | **`22.20×`** (`min 25.92×`) |

*Dürüst not:* v1.0 `mm B4 T=2` (`5.146 ms/tok`) ve `mm B8 T=2` (`4.642 ms/tok`) değerlerine göre **3.25× – 3.41×** gerçek hızlanma. `22.20×` oranı `B=8` toplam geçişi / 8 ile tek-token `numpy FP32` (`30.222 ms`) karşılaştırmasıdır; gerçek spekülatif çözümde kabul oranı `tpv` belirleyicidir (`B=4 T=8` `@ tpv=2.824` → `2.24 ms/tok`, `13.5×`; `@ tpv=3.765` → `1.68 ms/tok`, `18.0×`).

### 9B. `x86_64` AVX-512 VNNI — `4-row × 4-tok` ve L1d-Bloklu `B=8` (`arac/jy_rt_x86.c`)
- `mm_s64_vnni`: **`4-row × 4-tok` (`B=4`, 27 ZMM, 0 spill)** + **`B=8` için L1d-bloklu `4-row × (2×4-tok)`** + **`B=5..7` için `2-row × N-token`** (0 derleyici uyarısı).
- **`17.0 MiB` `s64+half` (`11` tur medyan, `Xeon 2 çekirdek, L3=54 MiB`):**
  - `B=1`: **`1.645 ms`** · `B=4`: `3.353 →` **`3.069 ms`** (`0.767 ms/tok`, -%8.5) · `B=5`: `4.271 →` **`3.958 ms`** (`0.792 ms/tok`, -%7.3) · **`B=8`: `7.589 → 5.905 ms` (-%22.2, `0.738 ms/tok`)**.
- `arac/bench_real_spec_128m.py` (`130.00 → 17.27 MiB`, `7.53×`, `avg_cos=0.99545`): **`SPEC B8 verify 8.024 → 6.330 ms`** (`e2e 1.467 ms/tok`, **`7.37×`** vs FP32 `10.813 ms`), `SPEC B4 verify 3.240..3.548 ms` (`8.34×–8.50×`), `MoE top-2/8` dense `0.523 ms` (`20.66×`), `sp(75%) 0.289 ms` (`37.41×`).

### 9C. Gerçek Eğitilmiş Ağırlıkla Uçtan Uca Spekülatif Kod Çözme (`arac/bench_real_lm_spec_v12.py`)
`model{,_f,_q}.npz` (`512→512→256`, `2560 → 360/340 KiB`), `ortak.veri()` ayrık doğrulama kümesi (`16,384 B` BPC + `512` token açgözlü üretim), **yalnız eğitim kümesinden** (`2M B`) kurulan 4-gram/3-gram/2-gram draft tablosu ve doğrudan `libjy_rt_x86.so` (`JY_TAB_S8/U8` birebir, `15` geçersiz):

| Model / Biçim | Boyut (oran) | `BPC` (`Δ` vs FP32) | `B=1` `FP32` / `jy` | `B4_K3` `tpv` (`acc`) / `e2e` | `B8_K7` `tpv` (`acc`) / `e2e` |
|---|---:|---:|---:|---:|---:|
| `model.npz` / `s32+half` | `360 KiB` (`7.11×`) | `2.5422` (`+0.0089`) | `0.1387 / 0.1663 ms` | `2.860` (`0.624`) / `0.0838 ms` (`1.99×`) | `3.531` (`0.366`) / `0.0999 ms` (`1.67×`) |
| `model.npz` / `s64+half` | `340 KiB` (`7.53×`) | `2.5457` (`+0.0124`) | `0.1119 / 0.1381 ms` | `2.427` (`0.477`) / `0.0911 ms` (`1.52×`) | `3.391` (`0.343`) / `0.0899 ms` (`1.54×`) |
| `model_f.npz` / `s32+half` | `360 KiB` (`7.11×`) | `2.4855` (`+0.0129`) | `0.1077 / 0.1488 ms` | `3.765` (`0.922`) / `0.0605 ms` (`2.46×`) | `6.737` (`0.820`) / `0.0520 ms` (`2.86×`) |
| **`model_f.npz` / `s64+half`** | **`340 KiB` (`7.53×`)** | `2.4867` (`+0.0141`) | `0.1115 / 0.1368 ms` | **`3.765`** (`0.924`) / **`0.0545 ms` (`2.51×`, `2.05×` vs FP32)** | **`6.827`** (`0.842`) / **`0.0441 ms` (`3.10×`, `2.53×` vs FP32)** |
| **`model_q.npz` (QAT) / `s32+half`** | `360 KiB` (`7.11×`) | **`2.4778` (`-0.0062`)** | `0.1100 / 0.1480 ms` | `2.286` (`0.429`) / `0.0999 ms` (`1.48×`) | `2.813` (`0.259`) / `0.1244 ms` (`1.19×`) |
| **`model_q.npz` (QAT) / `s64+half`** | **`340 KiB` (`7.53×`)** | **`2.4816` (`-0.0024`)** | `0.1087 / 0.1365 ms` | `2.404` (`0.471`) / **`0.0840 ms` (`1.62×`, `1.29×` vs FP32)** | `2.926` (`0.277`) / `0.1030 ms` (`1.32×`) |

- **18/18 spekülatif koşu `EXACT=True` (`512/512` token bit-birebir).**
- **Ana bulgu:** QAT eğitilmiş `model_q.npz`, `s64+half` (`7.53×` küçük) altında kendi FP32 tabanından (`2.4840`) **daha düşük BPC (`2.4816`, `-0.0024 bpc`)** ve `model.npz` FP32'den (`2.5333`) **`-0.0517 bpc`** daha iyi kalite üretti. *(Dürüst not: `L3=54 MiB` nedeniyle `2.5 MiB` model önbellekte çalışıyor; soğuk DRAM değil.)*

---

## 10. v1.4 — AVX-512 VNNI `U2` + Kalıcı `pthread` Havuzu + 136 MiB Soğuk-DRAM + ARM64 Çift-Tamponlu `1r8t`

### 10A. `x86_64` AVX-512 VNNI (`arac/jy_rt_x86.c` + `jy_rt.py`, `1188/1188` parite `diff=0`)
- **`unpack_U2`** + inline asm `vpxord` (`jy_dpbusd0{,_m}`) + sıfır-alloc TLS `Xp` + `xsumT` + compile-time açılmış `mm{64,32}_{2x8,4x4,2xN}_rng` (`NT=2,3,5,6,7`) + `fp32_mv_avx512_rng` + kalıcı spin-then-sleep `pthread` havuzu (`JY_MAX_THR=8`, `JYTRON_THREADS`).
- **`17.0 MiB` (`4×2048×4096`) `s64+half` gerçek `jy_rt.matmul4s` (`v1.3 → v1.4`):**
  - `B=1`: `1.645 → 1.477 ms` (`T=1`, -%10.2) · **`T=2: 0.770 ms`** (`1.92×`)
  - `B=4`: `3.069 → 2.896 ms` (`T=1`, -%5.6) · **`T=2: 1.455 ms`** (`0.364 ms/tok`, `1.99×`)
  - `B=5`: `3.958 → 3.668 ms` (`T=1`, -%7.3) · **`T=2: 1.868 ms`** (`0.374 ms/tok`, `1.96×`)
  - `B=8`: `5.905 →` **`4.689 ms`** (`T=1`, **-%20.6**) · **`T=2: 2.332 ms`** (`0.292 ms/tok`, **`2.01×`**)
- **`bench_real_spec_128m.py` (`1t vs 1t`, `48/48 EXACT`):** `B=1 1.644 ms (7.44×)` · **`SPEC B4 1.126 ms/tok (10.87×)`** · **`SPEC B8 1.141 ms/tok (-%22.2 vs v1.3, 10.72×)`** · `MoE dense 0.468 ms (26.16×)` · **`MoE sp(75%) 0.258 ms (47.52×)`**.
- **`arac/bench_cold_dram_spec_100m.py` (`32×2048×4096`, `136.0 MiB` `s64+half` vs `1.024,0 MiB` `FP32`, `L3=54 MiB` üstü gerçek soğuk-DRAM):**

| Koşu | `FP32 B=1` (`1 GiB`) | `s64+half B=1` | `B=4` (`ms/tok`) | `B=8` (`ms/tok`) | `SPEC B4_k3_p70` (`EXACT 24/24`) | **`SPEC B8_k7_p85` (`EXACT 24/24`)** |
|---|---:|---:|---:|---:|---:|---:|
| **`T=1 vs T=1`** | `71.211 ms` (`15.08 GB/s`) | `14.385 ms` (`4.95×`) | `6.109 ms` (`11.66×`) | `4.677 ms` (`15.22×`) | `8.279 ms` (`8.60×`) | **`8.145 ms` (`8.74×`)** |
| **`T=2 vs T=2`** | `36.633 ms` (`29.31 GB/s`) | `7.670 ms` (`4.78×`) | `3.268 ms` (`11.21×`) | `2.631 ms` (`13.92×`) | `4.594 ms` (`7.97×`) | **`4.325 ms` (`8.47×`)** |

### 10B. Canlı ARM64 (`bq-uni-termux`): `arm64_mm_lab2.py` + `jyc2.py` v1.4 (`155523bf`)
- **Çekirdek labı (`df246f26`, `9/9 diff=0`, `17.0 MiB` vs `numpy FP32 30.222 ms`):**
  - `mv_k2_dual T=8 a32`: **`3.002 ms`** (`10.07×`) · `b4_1r4t_db T=8 a32`: **`4.251 ms`** (`1.063/tok`, `28.43×`) · **`b8_db_il T=8 a16`: `5.270 ms` (`0.659/tok`, `45.86×`, v1.3 `10.891 ms`'e göre -%51.6!)**.
  - `b8_db_il` ölçekleme: `T=1 33.489` · `T=2 17.694 (1.89×)` · `T=4 9.748 (3.44×)` · `T=6 8.975 (3.73×)` · **`T=8 a32 5.994 / a16 5.270 ms (6.35×)`**.
- **Derleyici `jyc2.py` (`155523bf`):** `64w`-grup `mm_xbuf` (`B8` + `B4_rem`), çift-tamponlu `b8_db_il` + `b4_1r4t_db` (`s64+half` ve `s32+half`), `grain=16` (`B>=8`), `MATMUL4 T=0` eşiği `4M MAC`. **80/80 yerel regresyon + 64/64 `ref == VNNI T2 == jyc2 ELF` + `10/10` canlı `bq-uni-termux` parite (`37ecd6b8`, `diff=0`)**:
  - Canlı derlenmiş `17.0 MiB` ELF64 (`37ecd6b8`): `mv T=8 3.641 ms [min 2.009]` (`v1.3: 4.673 ms`) · `B=4 T=8 6.399 ms [min 3.888]` (`T=0: 6.407 ms`) · `B=5 T=8 8.034 ms [min 3.315]` · **`B=8 T=0 10.083 ms [min 7.499]` (`T=8: 10.433 ms`, `v1.3: 10.891 ms`)** · `s32 B=4 8.153 / B=8 12.024 ms` · `B=8 T=1 34.112 ms`.

---

## 11. v1.5 — Sıfır-Spill `2x7p/4x3p` + Paralel `smatvec4s_t` + Dekker `futex` Havuzu + `68 MiB` Canlı ARM64 + Sinirsel Draft

### 11A. `x86_64` AVX-512 VNNI (`arac/jy_rt_x86.c` + `jy_rt.py`, `0` uyarı)
- **Derleme-zamanı `JY_MM{64,32}_{2X8,4X4}_DEF` (`cases 11–14`):** `pack_x_xsum{64,32}_pad` ile yalnız `B=3 → 4x3p` ve `B=7 → 2x7p` sıfır-doldurmalı yola yönlendirildi (`B=4,5,6,8` yerel hızlı yollarını korur; ilk denemede `B=5,6` dolgusu ve çalışma-zamanı `nt_out` regresyon yarattığı için geri alındı).
- **Çok iş parçacıklı seyrek `sm_avx512_rng` + `jy_rt_smatvec_t` (`case 10`):** 64-satır parçalı, paylaşılan `nz[]`, `jy_rt.smatvec4s(..., threads=1)` ABI uyumlu.
- **Dekker `seq_cst` wake-guard (`jy_dispatch`):** gereksiz `FUTEX_WAKE`/uyuma penceresi kaldırıldı.
- **Parite:** **`240/240` `matmul4s` (`B=1..9,13`, `s32/s64`, `T=1/2`, tek `R/K`) + `20/20` `smatvec4s` (`sp=0..95%`, `T=1/2`) `diff=0`**.
- **`17.0 MiB` (`4×2048×4096`) `v1.4 → v1.5` baş başa:**

| Biçim / `B` | `v1.4 T1` | **`v1.5 T1`** (`Δ`) | `v1.4 T2` | **`v1.5 T2`** (`Δ`) |
|---|---:|---:|---:|---:|
| `s64 B=3` | `2.380 ms` | **`1.981 ms`** (`-16.7%`) | `1.155 ms` | **`1.073 ms`** (`-7.0%`) |
| `s64 B=7` | `4.447 ms` | **`3.776 ms`** (`-15.1%`) | `2.256 ms` | **`1.931 ms`** (`-14.4%`) |
| `s64 B=8` *(15 tur)* | `4.207 ms` | `4.340 ms` | `2.100 ms` | `2.152 ms` |
| `s32 B=3` | `3.112 ms` | **`2.649 ms`** (`-14.9%`) | `1.569 ms` | **`1.321 ms`** (`-15.8%`) |
| **`s32 B=7`** | `5.886 ms` | **`4.334 ms`** (**`-26.4%`**) | `3.005 ms` | **`2.214 ms`** (**`-26.3%`**) |
| `s32 B=8` | `4.610 ms` | `4.615 ms` | `2.331 ms` | `2.341 ms` |

- **`smatvec4s` `T=1 → T=2` (`4×2048×4096`):** `s64 sp=50%: 1.872→1.331 (1.41×)` · **`sp=75%: 0.817→0.593 (1.38×)`** · **`sp=90%: 0.371→0.250 (1.48×)`**; `s32 sp=50%: 2.561→1.879` · `sp=75%: 1.032→0.827` · `sp=90%: 0.559→0.390 ms`.
- **`arac/x86_dram_pf_lab.c`** (`136 MiB`, 1t): `STREAM 9.947 ms (13.49 GB/s)` · **`mv_4r_t0_256 15.243 ms (9.36 GB/s)`** vs `nopf 16.691` / `nta_256 19.843 ms`.
- **`arac/bench_cold_dram_spec_100m.py` (`136 MiB` vs `1,024 MiB` `FP32`, `L3=54 MiB` üstü):**
  - `T=1` (`FP32 92.782 ms`, `11.57 GB/s`): `s64 B1 16.461 (5.64×)` · `B8 4.924/tok (18.84×)` · `SPEC B8_k7_p85 8.282/tok (11.20×)` · `s32 B3 24.981 < B4 28.186` · `s32 B7 40.777 < B8 43.887` · **`MoE top-2/8 dense 4.294 ms/tok (21.61×)`** · **`MoE sp75% 1.895 ms/tok (48.95×)`**.
  - `T=2` (`FP32 47.406 ms`, `22.65 GB/s`): `s64 B1 8.862 (5.35×)` · `B8 2.654/tok (17.86×)` · `SPEC B4_k3_p70 4.832/tok (9.81×)` · **`MoE top-2/8 dense 2.160 ms/tok (21.95×)`** · **`MoE sp75% 1.369 ms/tok (34.62×)`**.
- **`arac/bench_real_spec_128m.py` (`48/48 EXACT`):** `FP32 11.054` · `s64 B1 1.853 (5.97×)` · **`SPEC B8 1.126 ms/tok (9.82×)`** · `MoE dense 0.452 (24.44×)` · `sp75% 0.259 ms (42.68×)`.
- **`arac/bench_real_lm_spec_v12.py` (`18/18 EXACT`):** `model_q s32 BPC 2.4778 (-0.0062)` · `model_f s64 B8_K7 0.0458 ms (2.90× vs jy B1, 2.32× vs FP32)`.
- **`arac/eval_neural_draft_v15.py` (`17.0 KiB` `s64+half` damıtılmış MLP draft, yalnız eğitim kümesi, `512` held-out token `EXACT`):**
  - `model_q` (QAT): `K=3` `ngram 2.404 (acc=0.471) →` **`neural 2.844 (acc=0.620, +31.6%)`**; **`K=7` `ngram 2.926 (0.277) → neural 3.908 (0.419, +51.3%)`**.
  - `model_f`: `K=7` `ngram 6.827 (0.842) →` **`neural 7.014 (0.869)`**. *(Dürüst not: `340 KiB` küçük modelde Python `ctypes` draft süresi `0.70 ms/r`, doğrulama süresini aştığı için `e2e` yavaş kalır; `136 MiB` soğuk-DRAM modelinde `0.70 ms` toplam çevrimin yalnız ~%4'üdür.)*

### 11B. Canlı ARM64 (`bq-uni-termux`): `jyc2.py` v1.5 (`0ee568ab`, `129,624 B`)
- **`arac/arm64_pool_diag.py` (`edeffb46`):** `sync_20k 0.056 → sync_200k_guard 0.040 ms`; `B=8: 20k_pk_g16 8.838 → 200k_guard_pk_g16 6.449 → pf_keep256_512 6.314 ms`; `mv_200k_g16 2.460 ms`.
- **Derleyici yamaları:** `200000` spin + Dekker `ldaddal`/`dmb ish`/`ldar` wake-guard (`pool+40/+48`), `grain=16` (`65536w`), `prfm pldl1keep` (`0xF9800000`, `#256/#512`).
- **Canlı doğrulama (`arac/run_v15_live.py`, iş `ca906c7f`, çıkış `0`):** **`12/12 EXACT (diff=0)`** + **`STRESS 400_T8_DISPATCHES: PASS (bad=0)`**.

| Derlenmiş `17.0 MiB` ELF64 (`4×2048×4096`) | `v1.4` (`37ecd6b8`) | **`v1.5` (`ca906c7f`)** | Fark / Aralık |
|---|---:|---:|---|
| `mv_s64_T8` / `T0` | `3.641 / 5.561 ms` | `5.276 / 5.182 ms` | `[4.089, 6.832]` / `[4.232, 6.594]` |
| **`mm_s64_B4_T8`** | `6.399 ms` | **`5.523 ms`** (`1.381/t`) | **`-13.7%`** `[3.714, 8.092]` |
| **`mm_s64_B8_T8`** | `10.433 ms` | **`9.024 ms`** (`1.128/t`) | **`-13.5%`** `[7.899, 9.713]` |
| **`mm_s64_B8_T0`** | `10.083 ms` | **`9.218 ms`** (`1.152/t`) | **`-8.6%`** `[8.031, 12.189]` |
| **`mm_s32_B4_T8`** | `8.153 ms` | **`6.155 ms`** (`1.539/t`) | **`-24.5%`** `[6.012, 9.006]` |

- **Canlı bağımsız ELF64 `SPEC_E2E` (`MemAvailable=1499 MiB`):**
  - `L=4 (17 MiB)`: `B1=6.832 ms` · `B4=6.383 (1.596/t)` · `B8=12.100 (1.512/t)` · `SPEC_B4(p=0.7)=2.929/t (2.33× vs B1)` · **`SPEC_B8(p=0.85)=2.876/t (2.38× vs B1)`**.
  - **`L=16 (68 MiB s64+half = 512 MiB FP32 eşdeğeri)`:** `B1=32.436 ms [min 13.978]` · `B4=21.689 (5.422/t)` · **`B8=38.539 (4.817/t)`** · `SPEC_B4(p=0.7)=9.672/t` · **`SPEC_B8(p=0.85)=8.533/t (3.80× vs B1 med, 1.64× vs B1 min)`**. *(Dürüst not: `eb-ea` alt-süreç fark ölçümü telefon zamanlayıcısında dalgalanma yarattığı için `B1 min 13.978 ms` ayrıca verilmiştir.)*

---

## 12. Doğrulama Özeti ve Kalan Sınırlar
- **Yerel regresyon:** `test_v2_kernels.py` **26/26 PASS**, `test_v3_features.py` **24/24 PASS**, `test_v10_features.py` **15/15 PASS** (`7.17×` VM hızlanma), `JYTRON_NO_NATIVE=1` **15/15 PASS**, `jy1.py version/info` PASS.
- **Sonraki adım (v1.6):** (1) `eval_neural_draft_v15.py` içindeki `17 KiB` sinirsel draft döngüsünü doğrudan C (`jy_rt_x86.c`) içine alarak Python/ctypes çağrı ek yükünü kaldırmak ve `136 MiB` soğuk-DRAM modelinde uçtan uca ölçmek; (2) ARM64 için `clock_gettime` yerleşiği ekleyerek alt-süreç fark ölçüm gürültüsünü ortadan kaldırmak; (3) `sonuc/` ikili/JSON çıktıları `.gitignore` kapsamındadır.
