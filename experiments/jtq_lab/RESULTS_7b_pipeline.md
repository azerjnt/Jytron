# 7B hattı (telefon bq-uni-termux) — doğrulanmış gözlemler

Durum: devam ediyor. Bu dosya yalnızca ölçülmüş/gözlenmiş değerleri içerir.

## Ölçümler
- RAM: toplam 5.89 GB, kullanılabilir ~1.3 GB (boşta, ölçüm anında). Swap 3.65 GB. CPU 8 çekirdek.
- Boş disk: ~56.8 GB (başlangıç), ~44.5 GB (kısmi dosyalar silindikten sonra değil, ölçüm anında).
- Depolama: sıralı okuma 444 MB/s (2 GB dosya, tamponlu); mmap rastgele 3 MB parça 903 MB/s.
  Not: dosya yeni yazıldığı için sayfa önbelleği etkisi olabilir; tekrar ölçülecek.
- HF indirme (telefondan): Q8_0 8,098,525,184 B, SHA256 b36a4e1c…f685f (boyut eşleşti), ~6–8 MB/s, 1355 s.
  Q4_K_M indirmesi durduruldu (dönüştürücü Q4_K girdisini desteklemiyor).
- FP16 kaynağı: 15,237,853,184 B (HEAD 200).

## Dönüştürücü (selfhost/jquant/jtq_convert.jy)
- Açık `--preset 2` telefonda "requested JTQ profile exceeds RAM capacity" ile reddedildi (RAM-uyum kontrolü).
  `--stream` bayrağı eklendi: yalnızca bu kontrolü atlar. Host'ta src.gguf için --stream ve --stream'siz çıktılar bayt-bayt aynı (doğrulandı).
- `--preset auto` (Q8_0 girdi): çıktı 6.1 GB'da durduruldu (hâlâ büyüyordu) — sıkıştırma yok.
- `--preset 2 --stream` (Q8_0 girdi, 7B): çıktı 8,373,335,344 B; kaynak Q8_0 8,098,525,184 B'tan BÜYÜK. Sıkıştırma gözlenmedi.
  Dönüşüm durduruldu (tamamlanmadı). Kısmi çıktılar silindi.
- Dönüştürücü çıkış hızı: ~1.6 MB/s (tek iş parçacığı).
- Başlık ayrıştırması: dönüşüm sırasında yazılan başlık yer tutucu (ofsetler 0, tipler kaynak tipi); son başlık doğrulanmadı.

## Açık sorular
- Q8_0 girdisinin dönüşümde neden sıkışmadığı (jc_should_convert / kodlama yolu) bilinmiyor; kaynak kodu okunup doğrulanmadı.
- F16 kaynağıyla (SmolLM2-f16 ile daha önce çalıştı) aynı akış denenecek.
