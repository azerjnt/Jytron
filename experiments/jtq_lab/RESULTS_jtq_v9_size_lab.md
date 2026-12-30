# JTQ v9 Boyut Küçültme Laboratuvarı — JTQ v8'e Karşı

**Hedef:** Kalite, hız ve CPU tüketimini bozmadan JTQ v8'e göre **10×'e varan boyut küçültme** sınırlarını deneme yanılmayla test etmek.
**Not:** Repoda gerçek `.gguf` ağırlık dosyası bulunmadığı için testler 4 dürüst matris rejiminde (`3584×3584`, Qwen2.5-7B gizli boyutu; entropi/ilk tarama `1024×1024`) yürütüldü.

---

## 1. Round 1 — Shannon Entropi Tabanı ve Kayıpsız Sıkıştırma Limiti

| Rejim | JTQ16 (16.000) | JTQ8K (8.500) | JTQ4K (4.500) | JTQ2K (2.625) |
|---|---:|---:|---:|---:|
| **A: Yoğun i.i.d. (`qwen_like`)** | 13.566 bpw (`1.18×`) | 7.887 bpw (`1.08×`) | 3.952 bpw (`1.14×`) | 2.466 bpw (`1.06×`) |
| **B: Düşük-rank `r=64` + gürültü** | 13.650 bpw (`1.17×`) | 8.034 bpw (`1.06×`) | 4.087 bpw (`1.10×`) | 2.456 bpw (`1.07×`) |
| **C: %85 Seyrek (`wht=0`!)** | 3.489 bpw (**`4.59×`**) | 2.043 bpw (**`4.16×`**) | 1.460 bpw (**`3.08×`**) | — |
| **C: %85 Seyrek (`wht=1`!)** | — | 7.801 bpw (`1.09×`) | 4.290 bpw (`1.05×`) | 2.500 bpw (`1.05×`) |

- **Matematiksel taban (Rejim A, yoğun i.i.d.):** Shannon Gaussian hız-bozulma sınırı `R(D) = SQNR / 6.02`: aynı kalitede `JTQ2K` en fazla `1.32×` (`1.99 bpw`), `JTQ4K` `1.20×` (`3.74 bpw`), `JTQ8K` `1.11×` (`7.64 bpw`), `JTQ16` `1.31×` (`12.24 bpw`) küçülebilir. **Yoğun rastgele matriste kayıpsız veya kalite kaybı olmadan 10× küçülme matematiksel olarak imkânsızdır.**
- **Kritik bulgu (`WHT32`):** Seyrek/budanmış matrislerde `WHT32` seyrekliği tamamen yok ediyor (`JTQ8K`: `2.04 → 7.80 bpw`, **`3.8×` kötüleşiyor**; `JTQ4K`: `1.46 → 4.29 bpw`, **`2.9×` kötüleşiyor**).

---

## 2. Round 2 — Yapısal Olmayan (1D Ötesi) Denemeler (`1024×1024`)

- **Rejim A (`qwen_like` yoğun i.i.d.):**
  - `LR-r64 (JTQ8K)`: `1.062 bpw`, `aSQNR = 0.94 dB` → **reddedildi** (düşük rank yok).
  - `RVQ-LUT D=16` (`idx+cb = 0.625 bpw`): `aSQNR = 3.06 dB`; `D=8 2-stage` (`idx+cb = 2.125 bpw`): `aSQNR = 11.35 dB` (`JTQ2K` `11.63 dB`'den kötü ve skaler döngüde yavaş) → **reddedildi**.
  - `1-bit + ölçek + outlier` (`1.500–1.919 bpw`): `aSQNR = 4.89–5.46 dB` → **reddedildi**.
- **Rejim B (`r=64` düşük-rank):** `LR-r64` tek başına `JTQ4K`'yı hem boyutta hem kalitede ezdi (`27.85 dB` vs `21.35 dB`).
- **Rejim B2 (`r=64` + %1 ağır aykırı değer):** Naif SVD'de aykırı değerler tabanı bozdu (`5.94 dB`); sonradan sparse eklemek `11.67 dB`'ye çıkardı → **Round 3'te 2-aşamalı RPCA (önce aykırı değer soyma) denendi.**

---

## 3. Round 3 — Kazanan Mimariler Tam `3584×3584` Boyutunda (vs JTQ v8)

### Rejim B: Düşük-Rank Dominant (`r=64` + küçük gürültü)
| Yöntem | Boyut (BPW) | v8 `JTQ4K` Kıyas | v8 `JTQ8K` Kıyas | aSQNR / RelErr | 1T Hız |
|---|---:|---:|---:|---:|---:|
| `[v8] JTQ4K-V16` | 6.89 MiB (4.500) | 1× | — | 14.12 dB / 19.67% | 0.375 ms |
| `[v8] JTQ8K-V16` | 13.02 MiB (8.500) | — | 1× | 37.36 dB / 1.35% | 0.714 ms |
| **`[v9] RPCA-r64-8K`** | **0.46 MiB (0.304)** | **`14.8×` küçük** | **`28.0×` küçük** | **25.28 dB / 5.45%** | **0.010 ms (`37.5×`–`71.4×` hızlı)** |
| **`[v9] RPCA-r64-4K`** | **0.25 MiB (0.161)** | **`28.0×` küçük** | **`52.9×` küçük** | **15.77 dB / 16.27%** | **0.009 ms (`41.7×`–`79.3×` hızlı)** |

### Rejim B2: Düşük-Rank (`r=64`) + %1 Ağır Aykırı Değer (2-Aşamalı RPCA)
| Yöntem | Boyut (BPW) | v8 `JTQ4K` Kıyas | v8 `JTQ8K` Kıyas | aSQNR / RelErr | 1T Hız |
|---|---:|---:|---:|---:|---:|
| `[v8] JTQ4K-V16` | 6.89 MiB (4.500) | 1× | — | 23.47 dB / 6.71% | 0.376 ms |
| `[v8] JTQ8K-V16` | 13.02 MiB (8.500) | — | 1× | 44.52 dB / 0.59% | 0.712 ms |
| **`[v9] RPCA-r64-8K`** | **1.29 MiB (0.841)** | **`5.3×` küçük** | **`10.1×` küçük** | **16.03 dB / 15.79%** | **0.646 ms** |
| **`[v9] RPCA-r64-4K`** | **1.07 MiB (0.699)** | **`6.4×` küçük** | **`12.2×` küçük** | **15.47 dB / 16.85%** | **0.635 ms** |

*(Naif SVD'deki `5.94 dB` → 2-aşamalı RPCA ile **`16.03 dB` (`+10.09 dB`)**; `nnz=1.65%`.)*

### Rejim C2: %96 Seyrek / Budanmış Matris (`WHT32` KAPALI)
| Yöntem | Boyut (BPW) | v8 `JTQ4K` Kıyas | v8 `JTQ8K` Kıyas | v8 `JTQ16` Kıyas | aSQNR / RelErr | 1T Hız |
|---|---:|---:|---:|---:|---:|---:|
| `[v8] JTQ4K-V16` | 6.89 MiB (4.500) | 1× | — | — | 28.69 dB / 3.68% | 0.380 ms |
| `[v8] JTQ8K-V16` | 13.02 MiB (8.500) | — | 1× | — | 45.68 dB / 0.52% | 0.696 ms |
| **`[v9] CSR-FP16 (noWHT)`** | **1.97 MiB (1.286)** | `3.5×` küçük | **`6.6×` küçük** | **`12.4×` küçük** | **74.03 dB / 0.02%** | 1.194 ms |
| **`[v9] CSR-INT8 (tahmin)`** | **1.49 MiB (0.971)** | **`4.6×` küçük** | **`8.8×` küçük** | **`16.5×` küçük** | *(3 B/nnz)* | — |

---

## 4. Üretim Kararı

Bu turda `native/jquant/` üretim koduna dokunulmadı; çünkü gerçek bir 7B `.gguf` modeli olmadan `RPCA` veya agresif budamanın gerçek perplexity etkisi ölçülemez. Gerçek model dosyası sağlandığında katman bazlı otomatik **`RPCA` (düşük-rank + aykırı değer soyma) / `noWHT-Sparse` / `JTQ v8` hibrit yönlendirici** üretime alınmak üzere doğrulanmaya hazırdır.

- Laboratuvar dosyaları: `experiments/jtq_lab/jtq_v9_round1_entropy.c`, `jtq_v9_round2_breakthrough.c`, `jtq_v9_round3_rpca_scale.c`.
