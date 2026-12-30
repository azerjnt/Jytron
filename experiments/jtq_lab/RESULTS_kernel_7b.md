# JTQ8 matvec kernel laboratuvarı (7B şekli)

Kod: `experiments/jtq_lab/kern_lab.c` (REF / V1 / V2). Telefon binary'si: `kern_lab_arm64.xz.b64`
(aarch64-linux-musl, statik, sha256 `5052f7ba…98a7`), telefonda `arena_lab_run.py` ile GitHub
commit `63dc34b` üzerinden çekilip çalıştırıldı (job `a6b2d913-…2521`, done, rc 0).

REF, `tools/jtqk/jtqk_worker.c` ile aynı blok formatını ve aynı matematiği kullanan yeniden yazımdır
(double, değer başına). Üretim worker'ının birebir kopyası değildir.

## Telefon (aarch64, tek iş parçacığı, en iyi 5 tekrar)

| Şekil (rows×cols) | REF | V1 (cebirsel, float) | V2 (int8 x, int32) | V2 hız | V2 bağıl hata |
|---|---|---|---|---|---|
| 3584×3584   | 42.2 ms | 24.4 ms | 4.2 ms  | 10.05× | 2.7e-3 |
| 18944×3584  | 223 ms  | 129 ms  | 22.1 ms | 10.11× | 3.5e-3 |
| 3584×18944  | 223 ms  | 129 ms  | 22.0 ms | 10.12× | 2.9e-3 |

CPU süresi duvar süresiyle eşit (tek iş parçacığı). Hata: çıktı vektörü üzerinden göreli L2 hata.

## Host (x86, 18944×3584): V1 1.19×, V2 7.9×, V2 hata 3.5e-3.

## Yorum

- V1 neredeyse bit-düzeyinde eşdeğer (hata ~3e-7), ama hız kazancı küçük (1.7×).
- V2, x'in blok başına int8 kuantizasyonuyla ~10× hız veriyor; hata %0.3'ün altında.
  Bu, %5 kalite kaybı sınırının çok altında. Tek matvec düzeyinde; model düzeyinde (katman birikimi,
  token üretimi) ayrıca ölçülmeli.
- Kapsam: bu yalnızca JTQ8 matvec çekirdeği. JTQ2/4/16, offload entegrasyonu, Jytron runtime'a
  entegrasyon ve gerçek model kalite ölçümü henüz yapılmadı.
