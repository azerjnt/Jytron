# JTQ v10 Laboratuvarı — Seyrek WHT32 Düzeltmesi ve Looped / Recurrent-Depth vs JTQ v8

## 1. Üretime Alınan Düzeltme: Seyrek Katmanlarda WHT32 Koruması

`jquant_jtq2k.h`, `jquant_jtq4k.h` ve `jquant_jtq8k.h` içindeki `detect_wht32()` fonksiyonlarına `>= %65` sıfır oranı koruması eklendi:
- **Önceki durum (`%90` seyrek, `1024×1024`):** `jtq2k_detect_wht32()` `1` döndürüyordu (`WHT32` açılıyor, sıfırları 32'lik bloklara yayıyordu).
- **Düzeltme sonrası (`%90` seyrek → `0`, yoğun → `1`):**
  - `JTQ4K`: `24.74 → 26.73 dB wSQNR` (**`+1.99 dB`**), çıktıdaki tam sıfırlar `%82.1 → %90.7`
  - `JTQ8K`: `49.33 → 50.85 dB wSQNR` (**`+1.52 dB`**), çıktıdaki tam sıfırlar `%84.0 → %90.0`

---

## 2. Olumsuz/Dürüst Matematik Testleri (Mevcut Eğitilmiş Rastgele Ağırlıklar)

- **Tek katman içi `4×` döngüsel çekirdek katlama (`512×512`, `4` çeyrek için 1 ortak çekirdek + diyagonal bükümler):** `wSQNR = 1.49 dB`, `RelErr = %84.23` → bağımsız yoğun i.i.d. matriste geçersiz (**reddedildi**).
- **Eğitim sonrası katman bağlama (`L=4`, `r=64 LoRA`, `1.688 bpw`):**
  - `ρ = 0.00` (bağımsız katmanlar): `1.80 dB` (`%81.3` hata) → çalışmaz
  - `ρ = 0.70`: `6.93 dB` (`%45.0` hata)
  - `ρ = 0.90`: `11.44 dB` (`%26.8` hata)
  - `ρ = 0.97`: `15.84 dB` (`%16.1` hata)

---

## 3. Gerçek Looped / Recurrent-Depth Mimarisi (L3-Hot Çekirdek + Adım-LoRA vs Düz JTQ v8)

### A. `L = 8` Döngü Yığını (`8 × 3584×3584`, `r=64` Adım-LoRA)
| Mimari | Boyut (BPW) | vs v8 `8K` | vs v8 `4K` | vs v8 `2K` | 1T Duvar / CPU |
|---|---:|---:|---:|---:|---:|
| `[v8] Düz 8× JTQ8K-V16` | 104.12 MiB (8.500) | 1× | — | — | 9.83 ms / 10.00 ms |
| `[v8] Düz 8× JTQ4K-V16` | 55.12 MiB (4.500) | — | 1× | — | 5.52 ms / 5.33 ms |
| `[v8] Düz 8× JTQ2K-V16` | 32.16 MiB (2.625) | — | — | 1× | 7.13 ms / 7.33 ms |
| **`[LOOP8] 1×4K + 8×LoRA64`** | **8.86 MiB (0.723)** | **`11.8×` küçük** | **`6.2×` küçük** | `3.6×` küçük | **3.35 ms / 2.67 ms** |
| **`[LOOP8] 1×2K + 8×LoRA64`** | **5.99 MiB (0.489)** | **`17.4×` küçük** | **`9.2×` küçük** | **`5.4×` küçük** | **3.92 ms / 4.00 ms** |
| **`[LOOP8] Saf 1×2K (Huginn)** | **4.02 MiB (0.328)** | **`25.9×` küçük** | **`13.7×` küçük** | **`8.0×` küçük** | — |

### B. `L = 16` Döngü Yığını (`16 × 3584×3584`, `r=32` Adım-LoRA, `38.5 MB` L3 Önbellek Sınırı Testi)
| Mimari | Boyut (BPW) | vs v8 `8K` | vs v8 `4K` | vs v8 `2K` | 1T Duvar / CPU |
|---|---:|---:|---:|---:|---:|
| `[v8] Düz 16× JTQ8K-V16` | 208.25 MiB (8.500) | 1× | — | — | 21.50 ms / 21.00 ms |
| `[v8] Düz 16× JTQ4K-V16` | 110.25 MiB (4.500) | — | 1× | — | 13.79 ms / 14.00 ms |
| `[v8] Düz 16× JTQ2K-V16` | 64.31 MiB (2.625) | — | — | 1× | 15.61 ms / 16.00 ms |
| **`[LOOP16] 1×8K + 16×LoRA32`** | **14.98 MiB (0.612)** | **`13.9×` küçük** | **`7.4×` küçük** | **`4.3×` küçük** | **12.65 ms / 12.00 ms** |
| **`[LOOP16] 1×4K + 16×LoRA32`** | **8.86 MiB (0.362)** | **`23.5×` küçük** | **`12.4×` küçük** | **`7.3×` küçük** | **7.30 ms / 7.00 ms** |
| **`[LOOP16] 1×2K + 16×LoRA32`** | **5.99 MiB (0.244)** | **`34.8×` küçük** | **`18.4×` küçük** | **`10.7×` küçük** | **8.39 ms / 8.00 ms** |

**Neden hem 10×–35× küçük hem ~1.9× daha hızlı?** Çünkü düz katmanlar DRAM'dan 64–208 MiB akıtırken, `JTQ-LOOP` tek `4–13 MiB` çekirdeği **L3 önbelleğinde sıcak tutuyor** ve adım başına yalnızca küçük bir rank-32 LoRA ekliyor. **Önemli koşul:** Bu tasarımın kalitesi ancak model eğitimde veya damıtma/ince ayarla (Looped / Relaxed Recursive Transformer) bu paylaşımlı çekirdeğe oturtulduğunda korunur; bağımsız eğitilmiş standart bir modelde dönüştürme sonrası tek başına kayıpsız uygulanamaz.
