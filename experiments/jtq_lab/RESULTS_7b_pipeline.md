# 7B hattı (telefon bq-uni-termux) — doğrulanmış gözlemler

Durum: devam ediyor. Bu dosya yalnızca ölçülmüş/gözlenmiş değerleri içerir.

## Ölçümler
- RAM: toplam 5.89 GB, kullanılabilir ~1.3 GB (boşta, ölçüm anında). Swap 3.65 GB. CPU 8 çekirdek.
- Boş disk: 56.8 GB (ilk ölçüm), 44.5 GB (kısmi dosya silindikten sonra, F16 indirmesi öncesi).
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

## KÖK NEDEN: blok-bazlı kalite kapısı FP16 yedeğine düşürüyor (gerçek Qwen2.5-7B F16 ağırlıkları, telefonda ölçüldü)
Kaynak: lib/jtq.jy jtq_encode_block — bağıl RMSE > threshold ise blok FP16 (514 B / 256 değer) olarak yazılır.
Varsayılan eşikler: p=2 → 0.40, p=4 → 0.08. Kuantize blok: 6 + quant_bytes (p=2: 70 B, p=4: 134 B).

Ölçüm (her tensörde ilk 1500 blok, 256'lık):
| Tensör | p | eşik | FP16 yedeğe düşen (min/max) | FP16 yedeğe düşen (clip araması) | ort. bağıl RMSE min/max → clip |
|---|---|---|---|---|---|
| blk.0.ffn_gate | 2 | 0.40 | 20989/21000 (%99.9) | 5711/21000 (%27) | 0.711 → 0.410 |
| blk.14.attn_q | 2 | 0.40 | 21000/21000 (%100) | 8521/21000 (%41) | 0.688 → 0.414 |
| blk.0.ffn_gate | 4 | 0.08 | 20989/21000 | 20932/21000 | 0.155 → 0.130 |
| blk.14.attn_q | 4 | 0.08 | 21000/21000 | 20991/21000 | 0.137 → 0.126 |

Sonuç: mevcut JTQ2/JTQ4 kodlayıcısı gerçek ağırlıklarda neredeyse hiç sıkıştırmıyor. 7B çıktıları bu yüzden
kaynak boyutunu aşıyor (Q8 girdi → 8.37 GB; F16 girdi preset 2 → 6.2 GB+ ve büyüyordu, durduruldu).
Kanıt kaynak: 514 B FP16 bloğu / 256 değer ≈ 16 bit/değer; kuantize blok 70 B (2.2 bit) ve 134 B (4.2 bit).

Sonraki adım (planlanan): kodlayıcıda clip/ölçek araması + yeniden kuantalama (format değişmez; yalnızca encoder),
ardından blok düşme oranı ve gerçek model kalitesi (logit/token) ölçümü.

## Clip araması ile kuantize-yalnız hata (telefon, Qwen2.5-7B F16, tensör başına 40 satır örneği)
| Tensör | blok | p=2 ort.rel.RMSE | p=2 eşik(0.40) aşan | p=4 ort.rel.RMSE | p=4 eşik(0.08) aşan |
|---|---|---|---|---|---|
| blk.0.ffn_gate | 560 | 0.289 | %23.7 | 0.156 | %99.5 |
| blk.14.attn_q | 560 | 0.409 | %26.6 | 0.134 | %100 |
| blk.27.ffn_down | 2960 | 0.353 | %5.1 | 0.101 | %94.5 |
| blk.14.ffn_up | 560 | 0.363 | %9.3 | 0.104 | %99.3 |

Yorum: p=4 eşiği (0.08) 4-bitlik formatın doğal hatasının (~0.10–0.16) altında; bu eşik ile p=4 fiilen çalışmaz.
p=2 için 0.40 eşiği kabul edilebilir kalite sınırı değil; kalite etkisi uçtan uca (logit/token) ölçülmeden söylenemez.
Kuantize-yalnız bit/değer (blok başlığı dahil): p=2 ≈ 70·8/256 = 2.19, p=4 ≈ 134·8/256 = 4.19.

## Clip-search kodlayıcı (commit 4d694e3), telefonda tam F16 dönüşümü — çalışıyor
- Kod: lib/jtq.jy jtq_encode_block → clip araması (13 adım, 1.0..0.4) + eşikler p=2 0.45, p=4 0.20. Format/çözücü değişmedi.
- Host testleri: tests.test_jtq2, test_jtq1_policy, test_jtq_cli_regressions, test_joe_and_jtq_tiers, test_jytron geçti.
- ARM64 ELF: sha 2361c547702c561e (experiments/jtq_lab/jtq_convert_clip_arm64.xz.b64), telefonda SHA doğrulandı.
- Dönüşüm: --preset 2 --stream --yes --no-sqnr, kaynak arena_7b/f16.gguf (15,237,853,184 B).
- Gözlem: çıktı 6 dakikada ~40 MB; kaynak okuma hızı /proc/io ile ölçüldü: 0.65 MB/s (tamamlanma tahmini ~6–7 saat).
  Eski kodlayıcıya göre yaklaşık 2–3 kat yavaş (clip araması 13×256 değer/blok).
- Açık: (1) tamamlanınca çıktı boyutu ve FP16 blok oranı; (2) uçtan uca logit/token kalite ölçümü; (3) hız için kaba-ince arama.
