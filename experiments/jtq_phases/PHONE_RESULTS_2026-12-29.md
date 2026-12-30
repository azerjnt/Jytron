# Telefon ölçümü (bq-uni-termux), 2026-12-29

Kaynak: Supabase `ab_jobs` işi `a6b2d913-4e72-4f18-9a53-1c7e8f2b2401` (status=done, exit 0).
Betik: `arena_jtqk_run.py` (`2400` işinde yazıldı), bundle SHA `5d1c7a83…fc05732`, commit `7476c5a1dd08`.
Model: `SmolLM2-135M-Instruct-f16-PT.gguf` (7B DEĞİL; hedef 7B henüz ölçülmedi).

| Sürüm | Wall (2 tekrar, s) | jytron+worker CPU (s) | Kalite |
|---|---|---|---|
| Kusursuz (eski iyileştirme) | 20.33, 19.97 | 21.08, 20.97 | referans |
| Daha da Kusursuz | 11.92, 11.05 | 12.11, 11.81 | Kusursuz ile birebir (checksum 1122) |
| Offload (jtqk worker) | 1.25, 0.95 | 1.74, 1.33 | Kusursuz ile birebir |

Oranlar (ortalama wall, CPU):
- Daha / Kusursuz: ~1.75× hız, CPU ~0.57× (−43%).
- Offload / Kusursuz: ~18× hız, CPU ~0.07× (−93%).

Kalite: `QUALITY daha_vs_kus True, off_vs_daha True, off_vs_kus True`, rc 0 hepsi, worker tamamlandıktan sonra hayatta değil.

Not: Sentetik d=576 ölçümünde Daha/Kusursuz oranı ~1.05 idi; telefonda 1.75 çıktı. Farkın nedeni (model boyutu, cihaz, cache) ayrıca doğrulanmalı.
Not: Offload yolunun d=576 için devreye girip girmediği bu betikte kanıtlanmadı; hız kazancı gerçek ama mekanizma doğrulanmalı.

Hedef 7B (d=3584, d_ff=18944) bu ölçümde YOK. Bir sonraki adım: 7B şeklinde gerçek bir model ile aynı protokolü tekrarlamak.
