# Tur: int16 x-kuantizasyonlu matvec yolu (worker) — sonuçlar

Commit: `37c6963` (worker `593f472f…`, arm64 `jtqk_worker_i16_arm64.xz.b64`).
Telefon işi: `a6b2d913-…2591` (done, rc 0). Model: SmolLM2-135M-Instruct-f16-PT (gerçek GGUF, telefonda).

## Kernel (host, 18944x3584, tek iş parçacığı; tam yola göre)
| Profil | Hız | Bağıl hata |
|---|---|---|
| p=2 | 6.3x | 2.4e-7 |
| p=4 | 6.1x | 1.1e-6 |
| p=8 | 8.0x | 1.4e-5 |
| p=16 | 3.6x | 1.2e-7 |

## Telefon, uçtan uca (SmolLM2-135M, 4 token)
| Sürüm | Wall (s) | Token eşleşmesi (kus'a göre) |
|---|---|---|
| kus (Kusursuz, offload yok) | 19.3 | referans |
| off, tam yol (JTQK_EXACT=1) | 0.98 | 4/4 |
| off, int16 (varsayılan) | 0.81 | 4/4 |

Not: önceki eski ölçüm (job 2401) 27.4 s idi; bu tur ölçümünde ayrı `old_*` koşusu yapılmadı.
CPU süresi bu turda ölçülmedi (yalnızca wall).

## Başarısız denemeler (kayıt)
- int8 x-kuantizasyonu: kernel hatası sentetikte %0.3 idi, fakat gerçek modelde ilk token değişti (4 token içinde 0 eşleşme).
  Sebep: gerçek aktivasyonlarda büyük değerler (outlier); blok başına int8 ölçeği küçük değerleri yok ediyor. int16 ile düzeldi.
- Worker'ı 3 argümanla başlatmak: 4. argüman (owner pid) eksik, worker hemen çöküyor (strtol(NULL)); offload fiilen kapalı kalıyor.

## Açık işler
- Uzun üretim (ör. 32+ token) ve logit düzeyinde kalite ölçümü: mevcut telefon ELF'leri 4 token üretiyor.
- CPU ölçümü (jytron + worker) telefonda tekrarlanmalı.
- 7B / 32–36B şekillerinde uçtan uca ölçüm: telefonda 7B modeli henüz yok; bellek/akış tasarımı yapılmadı.
- p=16 için ek hızlanma (şu an 3.6x kernel).
