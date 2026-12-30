# JTQ v8 vs JTQ v7 Side-by-Side A/B Raporu

**Karsilastirma Politikasi:** Yalnizca **JTQ v8 vs JTQ v7** (v6 disarida birakildi).
**Donanim:** x86-64 Cascade Lake 2.9 GHz, AVX-512 VNNI (L1d 32K / L2 1M / L3 38.5M).
**Derleme:** Tasinabilir C99 + runtime CPUID dispatch (`-march=native` gerektirmez; AVX-512 VNNI -> AVX2+FMA+F16C -> Portable).

---

## 1. Uretim A/B Sonuclari (`./native/jquant/jquant v8bench`, 3584x3584, AVX-512 VNNI)

| Katman / Mod | BPW (v7 -> v8) | Boyut | v7 Duvar / CPU | v8 Duvar / CPU | Hiz (Mw/s, GB/s) | Kazanc (Duvar / CPU) | Parite |
|---|---:|---:|---:|---:|---:|---:|---:|
| **JTQ2K 1T** | 2.625 -> **2.625** | 4.21 MB | 0.531 ms / 0.500 cpu | **0.340 ms / 0.375 cpu** | 37,787.6 Mw/s (12.4 GB/s) | **1.56x / 1.33x** | 132.9 dB |
| **JTQ2K 4T** | 2.625 -> **2.625** | 4.21 MB | 0.191 ms (67.1 Bw/s) | **0.117 ms (109.6 Bw/s)** | 109,600 Mw/s | **1.63x / 1.14x** | 132.9 dB |
| **JTQ4K 1T** | 4.500 -> **4.500** | 7.23 MB | 0.731 ms / 0.625 cpu | **0.338 ms / 0.375 cpu** | 38,050.9 Mw/s (21.4 GB/s) | **2.17x / 1.67x** | 124.3 dB |
| **JTQ4K 4T** | 4.500 -> **4.500** | 7.23 MB | 0.227 ms (56.7 Bw/s) | **0.106 ms (121.5 Bw/s)** | 121,500 Mw/s | **2.14x / 1.00x** | 124.3 dB |
| **JTQ8K 1T** | 8.500 -> **8.500** | 13.65 MB | 1.059 ms / 1.000 cpu | **0.700 ms / 0.688 cpu** | 18,352.1 Mw/s (19.5 GB/s) | **1.51x / 1.45x** | 133.7 dB |
| **JTQ8K 4T** | 8.500 -> **8.500** | 13.65 MB | 0.228 ms (56.3 Bw/s) | **0.223 ms (57.6 Bw/s)** | 57,600 Mw/s | **1.02x / 1.60x** | 133.7 dB |
| **ZIdx d=1.80 dz=0.65** | 1.504 -> **1.443 (-4.1%)** | — | 6.188 ms / 6.000 cpu | **2.768 ms / 3.000 cpu** | — | **2.24x / 2.00x** | 120.0 dB |
| **ZIdx d=1.40 dz=0.70** | 2.115 -> **2.069 (-2.2%)** | — | 5.069 ms / 5.000 cpu | **2.969 ms / 2.500 cpu** | — | **1.71x / 2.00x** | 120.0 dB |
| **ZIdx d=1.00 dz=0.75** | 3.323 -> **3.322** | — | 5.124 ms / 5.000 cpu | **2.813 ms / 2.500 cpu** | — | **1.82x / 2.00x** | 120.0 dB |

- **Tail (`R=19`) parite testi:** `JTQ2K=138.7 dB | JTQ4K=137.0 dB | JTQ8K=144.4 dB` (sifir tasma, tam guvenli).
- **JTQ4K Kalite (4.500 bpw, WHT32):** `v7 Linear wSQNR=22.31 dB` -> **`v8 LM-GAU4 wSQNR=22.62 dB (+0.31 dB)`**. Lab (Round 3, korelasyonlu aykiri giris `X`): `aSQNR 21.90 -> 22.29 dB (+0.39 dB)`, `RelErr 7.62% -> 7.35%`.

---

## 2. AVX2+FMA+F16C Sonuclari (Round 2 Lab, V16 sifir-`hadd`)

| Katman | Duvar Kazanci | CPU Kazanci | Parite |
|---|---:|---:|---:|
| **JTQ2K** | **1.75x** | **1.86x** | 132.1 dB |
| **JTQ4K** | **3.25x** | **3.75x** | 132.4 dB |
| **JTQ8K** | **1.87x** | **1.78x** | 140.0 dB |

---

## 3. Fiziksel Donanim Tavani (1T AVX-512 Ham L3 Okuma)

| Katman (Boyut) | Ham L3 Tavani | v8 En Iyi Lab / Uretim | Tavan Orani | Darbogaz |
|---|---:|---:|---:|---|
| **JTQ2K** (4.21 MB) | 0.180 ms (23.4 GB/s) | 0.360–0.402 ms (10.5–12.1 GB/s) | ~45–52% | Port-0 `dpbusd` + `srli16` cekismesi |
| **JTQ4K** (7.23 MB) | 0.326 ms (22.2 GB/s) | 0.331 ms (21.8 GB/s, Round 2b) / 0.404 ms (`v8bench`) | **81–98.2%** | Shift-free `0x0F`/`0xF0` SoA ile bellek tavanina dayandi |
| **JTQ8K** (13.65 MB) | 0.660 ms (20.7 GB/s) | 0.654 ms (20.9 GB/s, Round 2) / 0.708 ms (`v8bench`) | **93–100%** | Bellek bant genisligi siniri |

---

## 4. Yapilan Mimari Degisiklikler (Uretime Alinan)

- **`native/jquant/jquant_v8_simd.h`**: `JTQ2_FLAG_V16` (8192u) — v7 ile birebir ayni BPW'de 16-satir dikey VNNI paketleri (`JTQ2KV16`, `JTQ4K-V16-SoA` shift-free `0x0F`/`0xF0`, `JTQ8KV16` on-XOR'lu `^0x80`). Sicak dongude sifir yatay indirgeme, `perm_b`, `hadd` ve `unpack`.
- **`native/jquant/jquant_jtq3_zidx4.h`**: `JTQ2_FLAG_ZIDX4` (32768u) — 256-agirlik bloklu `HYB-C256` seyrek format; satir basina 56 yerine 1 yatay indirgeme, 4-yollu acilmis split-list + `ext` kuyrugu, v3 ile bit-kesin parite (`120.0+ dB`).
- **`native/jquant/jquant_jtq4k.h`**: Opsiyonel `JTQ2_FLAG_GAU4` (16384u) — WHT32 sonrasi simetrik sifirsiz Lloyd-Max Gaussian-4 kod kitabi (ekstra BPW yok).
- **`native/jquant/jtq_stream_bench.c` & `jquant_cli.c`**: `ZIDX4` ve `V16` seffaf mmap dagitimi ve `./jquant v8bench` A/B paketi.
- **`native/jquant/gguf2jtq2.c` & `native/jytron.c`**: `native/jytron.c` geriye donuk uyumlulugu icin varsayilan dosya uretimi v7/`JTQ2_FLAG_ZIDX` olarak korundu.

---

## 5. Reddedilen Hipotezler

1. **`JTQ2K` decoupled 2D grid + LS (12.13 dB) & 2-bit free-sign level curves (12.14 dB):** v7'nin mevcut `jtq2k_make_qkx2_l2` 12-adimli L2 + 3-gecisli CD kodlayicisinin (12.30 dB) gerisinde kaldi -> reddedildi.
2. **`JTQ2K-S32` (2.375 bpw, 32-agirlik alt-blok):** Kalite sert dustu (7.18 dB) -> reddedildi.
3. **`JTQ2K` shift-free `0x03/0x0C/0x30/0xC0` (0.393 ms) & `vpadd+mul` (0.409 ms):** Ekstra `cvtepi32_ps` + `fmadd` yuku nedeniyle duzeltilmis `dpwssd` (0.360 ms) cekirdeginden yavas -> reddedildi.
4. **`JTQ4K` asimetrik `NF4` (22.08 dB):** WHT32 Gaussian dagilimi simetrik oldugu icin Linear'in (22.36 dB) gerisinde kaldi -> simetrik `LM-GAU4` secildi.
5. **`JTQ8K-SoA` (0.741 ms):** 13.65 MB'de cift akis TLB/prefetch yuku nedeniyle paketlenmis `JTQ8KV16`'dan (0.654 ms) yavas -> reddedildi.

---

## 6. Dogrulama & Hata Duzeltmeleri

- `JTQ4KV16` / `JTQ8KV16` 64 B katlari olmadigi icin `_mm512_load_si512` kaynakli segfault -> `_mm512_loadu_si512` / `_mm256_loadu_si256` ile duzeltildi.
- `jtq2k_v16_avx512_vnni` icinde negatif `dt0` isaret biti sizintisi (`Par=-3.9 dB`) -> `_mm512_and_si512(dt0, lo16)` ile duzeltildi (`Par=132.9 dB`).
- `jtq2k_v16_avx512_vnni` icinde UBSan tarafindan yakalanan isaretli `int32_t << 16` tasmasina (`bs_pair`) karsi `uint32_t` kaydirma ile duzeltildi.
- `make -C native/jquant clean all test v8bench`, `make -C native/jquant streamtest`, `make -C native all test` ve ASan+UBSan testleri temiz sekilde gecirilmektedir.
