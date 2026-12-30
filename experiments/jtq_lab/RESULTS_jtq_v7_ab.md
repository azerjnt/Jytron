# JTQ v7 / v4 Side-by-Side A/B Raporu

Tarih: 2026-12-30  
Host: 4 vCPU x86_64 (`AVX-512F/DQ/BW/VL/VNNI`, `AVX2`, `FMA`, `F16C`, `POPCNT`, `BMI1/2`)  
Derleme: `gcc -O3 -std=gnu99` (`-march=native` **gerektirmez**; runtime CPUID dispatch ile `AVX512-VNNI` → `AVX2+FMA+F16C` → `Portable-LUT4R`).

---

## 1. Entegre Edilen Çekirdekler (`./jquant v7bench`, `3584×3584`, `1T`, SOA pack dahil)

| Katman | BPW | v6 Scalar (ms / Mw/s) | **v7 AVX-512 VNNI (ms / Mw/s)** | **Duvar Hızlanma** | **CPU Zamanı Azalması** | **ParDB** |
|---|---:|---:|---:|---:|---:|---:|
| **`JTQ2K`** | 2.625 | `9.701 ms` / `1,324.1 Mw/s` | **`0.703 ms` / `18,259.8 Mw/s`** | **`13.79×`** | **`14.00×`** | `135.2 dB` |
| **`JTQ4K`** | 4.500 | `8.983 ms` / `1,429.9 Mw/s` | **`0.878 ms` / `14,624.2 Mw/s`** | **`10.23×`** | **`10.13×`** | `133.5 dB` |
| **`JTQ8K`** | 8.500 | `4.364 ms` / `2,943.5 Mw/s` | **`1.439 ms` / `8,926.8 Mw/s`** | **`3.03×`** | **`3.00×`** | `133.7 dB` |

*(Lab ölçümü, SOA pack ayrı tek katman maliyeti `0.0305 ms` iken: `JTQ2K` **`21.3 Bw/s` (`14.78×`)**, `JTQ4K` **`18.1 Bw/s` (`12.52×`)**, `JTQ8K` **`13.2 Bw/s` (`3.91×`)**.)*

### AVX2 ve Portable Geri Düşüm (1T, `3584×3584` Lab)
- **`JTQ2K` AVX2+4row**: `1.402 ms` (`9,162.2 Mw/s`) → **`6.37×` wall / `6.18×` CPU** (`ParDB=133.0 dB`)
- **`JTQ4K` AVX2+4row**: `1.565 ms` (`8,207.2 Mw/s`) → **`6.45×` wall / `6.50×` CPU** (`ParDB=132.5 dB`)
- **`JTQ4K` Portable-LUT4R**: `2.597 ms` (`4,945.5 Mw/s`) → **`3.89×` wall / `3.90×` CPU** (`ParDB=120.0 dB`)
- **`JTQ8K` AVX2 (`abs+sign`, taşmasız)**: `1.382 ms` (`9,295.3 Mw/s`) → **`2.98×` wall / `2.91×` CPU** (`ParDB=137.4 dB`)

---

## 2. Kalite İyileştirmeleri (Aynı BPW, Sıfır Ek Boyut!)

- **`JTQ2K v7` encoder** (`jquant_jtq2k.h`): genişletilmiş `nstep=11` L2 araması, `[0.52..1.06]` outlier-dirençli `(d, dm)` ızgarası, 5-pass CD + son `L` yeniden nicemleme → tüm dağılımlarda `+0.04..0.05 dB` (`8`-katman uçtan uca `12.33 → 12.42 dB`, `RelErr 24.19% → 23.94%`).
- **`JTQ2K v7 + Block-GPTQ`** (`jtq2k_encode_row_gptq`, `QwenCorr 128×1024`, held-out `X_test N=128`, **tam `2.625 bpw`**):
  - `v6 RTN+noWHT`: `aSQNR=10.42 dB` | `aRel=30.14%` | `CosSim=0.95457`
  - `v6 RTN+WHT32`: `aSQNR=12.49 dB` | `aRel=23.75%` | `CosSim=0.97180`
  - **`v7 BlockGPTQ+WHT32`**: **`aSQNR=17.85 dB` (`+5.36 dB`)** | **`aRel=12.81%` (`1.85×` daha düşük hata!)** | **`CosSim=0.99179`**
- **`JTQ4K v7` encoder** (`jquant_jtq4k.h`): `[0.56..1.04]` 13 adımlı kırpma ızgarası + erken çıkışlı 4-pass L2 refit → `+0.03 dB` (tam `4.500 bpw`).

---

## 3. `JTQ3-ZIdx` v3 vs v4 Lab Bulguları (`3584×3584`, `1T`)

Entegre edilen (`jquant_jtq3_zidx.h`, disk formatı değişmedi):
- `DENSE_MASK` blokları için **runtime `AVX-512 __mmask64 + vpdpbusd`** çekirdeği (`z1.5`–`z4.5` bloklarda **`4.5×–6.0×` hızlanma**, `ParDB=144–145 dB`).

Yeni format prototipleri (`experiments/jtq_lab/jtq_v7_round3.c`, **bir sonraki adım için hazır**):
| Mod | v3 `blk64` | **v4 `C256` / `HYB-C256` / `FLAT-u16`** | **Hızlanma / CPU** |
|---|---|---|---|
| `z0.4-real` | `0.475 bpw`, `2.862 ms` | `C256`: **`0.407 bpw` (-14.3%)**, `1.536 ms` (`8.4 Bw/s`) / `FLAT-u16`: `0.577 bpw`, **`0.504 ms` (`25.5 Bw/s`)** | **`1.86×` (`C256`) / `5.68×` (`FLAT`)** |
| `z0.8-real` | `1.029 bpw`, `4.297 ms` | `HYB-C256`: **`0.959 bpw` (-6.8%)**, `1.950 ms` (`6.6 Bw/s`) | **`2.20×` wall / `2.13×` CPU** |
| `z1.5-med` | `3.147 bpw`, `6.695 ms` | `HYB-C256`: `3.417 bpw`, **`1.121 ms` (`11.5 Bw/s`)** | **`5.97×` wall / `6.00×` CPU** |
| `z4.5-dense` | `5.208 bpw`, `10.488 ms` | `HYB-C256`: **`5.139 bpw` (-1.3%)**, **`2.315 ms` (`5.5 Bw/s`)** | **`4.53×` wall / `4.67×` CPU** |

---

## 4. Uçtan Uca `mmap` Ring-Buffer Süiti (`8 katman`, `21.00M param`, `./jtq_stream_bench --selftest`)

| Katman | Dosya MiB | BPW | aSQNR | RelErr | **Eski ms/tok** | **Yeni v7 ms/tok** | VmHWM |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`JTQ2K`** | `6.71` | `2.680` | **`12.42 dB`** | **`23.94%`** | `36.65 ms` | **`18.14 ms` (`2.02×` hızlı)** | `84 MB` |
| **`AUTO`** | `6.01` | `2.400` | `7.19 dB` | `43.71%` | `23.66 ms` | **`18.81 ms` (`1.26×` hızlı)** | `84 MB` |
| **`JTQ4K`** | `11.40` | `4.552` | `22.38 dB` | `7.60%` | `30.47 ms` | **`19.92 ms` (`1.53×` hızlı)** | `85 MB` |
| **`JTQ8K`** | `21.40` | `8.546` | `42.97 dB` | `0.71%` | `28.18 ms` | **`27.13 ms`** (I/O sınırlı) | `85 MB` |
| `j2.7` (tANS) | `7.78` | `3.109` | `16.17 dB` | `15.54%` | `55.75 ms` | `53.03 ms` | `84 MB` |

## 5. Başarısız / Elenen Hipotezler (Şeffaflık)
- **`WHT256`**: `10×` süper-ağırlıkları 256 ağırlığa yaydığı için `WHT32`'ye göre `Outlier` dağılımında `-0.39 dB` (`JTQ2K`) ve `-0.55 dB` (`JTQ4K`) kaybetti; elendi.
- **İlk `JTQ8K AVX2` (`^0x80` + `maddubs_epi16`)**: `255 × 127 × 2 = 64,770 > 32,767` int16 taşması yaptı (`ParDB=19.1 dB`); `_mm256_abs_epi8` + `_mm256_sign_epi8` (`max 32,258 < 32,767`) ile düzeltilerek **`ParDB=137.4 dB`** elde edildi.
- **İlk `JTQ2K D_imp+GPTQ` taslağı**: yanlış ters-sıralı Cholesky faktörü yüzünden geriledi; doğru `H^{-1}` blok-Schur (`jtq2k_encode_row_gptq`) ile **`+5.36 dB`** kazançla düzeltildi.
