# Faz 1: `jytron pull` akışı denetimi ve düzeltmeler

## Ekrandaki davranışın açıklaması

Termux'taki iki çalıştırma:

- `jytron pull qwen:7b-coder` → JTQ2 seçildi → **hiç indirme başlamadı**, sadece dosya yolu yazdı.
- Aynı komut → JTQ4 seçildi → indirme başladı.

Kök neden: `jm_find_cached_file` önbellekte bir dosya **var olduğu için** döndürüyordu.
Boyut ve GGUF başlığı kontrol edilmiyordu. Önbellekteki `...JTQ2.jtq.gguf` dosyası
boş veya bozuk olduğu için indirme/dönüştürme hiç çalışmadı. Önbellek isabetinde hiçbir
mesaj basılmadığı için kullanıcı bunu fark edemedi.

## Denetlenen yerler

| Yer | Durum |
|---|---|
| `jm_find_cached_file` (önbellek kontrolü) | **Hata**: boyut / GGUF doğrulaması yok, sessiz isabet |
| `jm_download_model_ex` (indirme) | Sağlam: `.part` ile devam, GGUF doğrulaması, SHA-256 kontrolü, başarısızlıkta `.part` korunur |
| `jm_resolve_jtq_model` (tier seçimi → indirme → dönüştürme) | Sağlam akış; cache isabetinde mesaj yoktu |
| `jm_convert_to_jtq` (dönüştürme) | Geçici çıktı, rc kontrolü, GGUF doğrulaması, sonra `rename`; başarısızlıkta temizlik |
| Staging (`.staging/`) | Dönüştürme sonrası ham dosya silinir (`remove_upstream`) |

## Yapılan düzeltmeler (`native/jytron_models.h`)

1. `jm_cache_entry_ok`: önbellek dosyası yalnızca `size > 0` ve geçerli GGUF başlığı ise kullanılır.
   Geçersiz dosya `cache_dir` içindeyse silinir ve kullanıcıya nedeni yazılır.
2. Tier önbellek isabeti artık `[jytron] using cached JTQ2 model: ...` diye bildirilir.

## Test

`tools/jtq_pull_selftest.py` yerel bir HTTP sunucusu ve sentetik GGUF ile çalışır
(ağ veya Hugging Face gerektirmez).

| Senaryo | Eski binary | Yeni binary |
|---|---|---|
| JTQ2 / JTQ4 / JTQ8 / JTQ16 temiz dönüştürme | PASS (4/4) | PASS (4/4) |
| Önbellek isabeti mesajı | FAIL | PASS |
| Boş önbellek dosyası yeniden üretilir | FAIL | PASS |
| Bozuk (GGUF olmayan) önbellek dosyası yeniden üretilir | FAIL | PASS |
| `-` ile orijinal dosya indirme | PASS | PASS |
| `.part` dosyasından devam | PASS | PASS |
| **Toplam** | **10/13** | **13/13** |

Test çıktısı: `tools/jtq_pull_selftest.py` (eski binary için `--jytron scratch/native_old/jytron`).

## Kalan notlar

- Telefondaki mevcut boş/bozuk `qwen2.5-coder-7b-instruct-q8_0.JTQ2.jtq.gguf` yeni binary ile
  bir sonraki `pull`'da otomatik silinir ve yeniden üretilir.
- Telefonun kullanılabilir RAM'i (~1,4–1,7 GB) JTQ2 için bile yetersiz (~2,6 GB tahmin).
  Bu, bir uyarıyla devam ediyor. Bu tür modeller için "hiçbir tier sığmıyor" durumunu
  daha açık söyleyen bir öneri Faz 3'te değerlendirilecek.
