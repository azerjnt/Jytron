# Jytron v3 — Detaylı Mühendislik ve Ölçüm Raporu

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

## 6. Kalan Sınırlar ve v4 Fikirleri
1. **Gerçek `fp16` sıkıştırılmış ölçek dizisi:** `jyc2.py` `array` türü her ölçeği 8 B sakladığı için `17 MiB` mantıksal `s64` verisi arenada `20 MiB` yer tutuyor; `int16`/`fp16` paketli ölçek dizisi `s64` bant kullanımını ~%15 daha düşürecektir.
2. **Sanal `T=0` (`auto`) eşiği:** Canlı ARM64'te `128 MiB` `4×2048×4096` `B=1` `matvec4s64` üzerinde `T=2` bariyeri `T=1`'den yavaş çıktı (`10.96 vs 12.45/17.87 ms`), oysa `B=4/8` `matmul4s64`'te `T=2` devasa kazanç verdi (`29.25 -> 17.87 ms`). `T=0` sezgisi `mv` ile `mm` için ayrı eşik kullanmalı.
3. **Çift-uçlu gerçek ağırlık + taslak döngüsü:** `arm64_v3_final.json` `128 MiB` DRAM ölçümlerinde gerçek `4-gram` taslak + `matmul4s64` doğrulaması ölçülü `3.048 tpv` oranı üzerinden projekte edildi; sonraki adım gerçek eğitilmiş `100 MB+` ağırlık ve canlı dil döngüsüdür.
4. **`sonuc/` ikili ve JSON çıktıları:** `.gitignore` kapsamında olduğu için repoya eklenmez; bu oturumun tüm JSON/betik kanıtları `jytron-pack-b/sonuc/` ve `bq-uni-termux:~/jytron/sonuc/` içindedir.
