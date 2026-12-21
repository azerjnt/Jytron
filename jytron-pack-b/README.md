# Jytron v19 (Dil Tamamlama + Gerçek Cortex-A75 Doğrulama)

Jytron, saf Python VM (`jytron.py`) ve sıfır-libc bağımsız ARM64 Linux ELF derleyicisi (`jyc2.py`, NEON + SDOT + ARMv8 SHA-256) sunan sade, Türkçe/İngilizce çift sözdizimli bir sistem ve çıkarım dilidir.

Ayrıntılı dil belirtimi için: **[`SPEC.md`](SPEC.md)**. Self-hosting planı ve eksik özellik listesi için: **[`selfhost/README.md`](selfhost/README.md)**.

## Tek Komutla Kurulum ve Doğrulama

```bash
# Temel doğrulama (SHA-256 + pozitif/negatif test paketi + örnek program)
./jytron-pack-b/install_and_run.sh

# Tam v19 doğrulama (+ native kayıpsız bit-exact, MoE 8e/2a SHA-once, self-hosted lexer)
./jytron-pack-b/install_and_run.sh --full jytron-pack-b/testler/hello.jy

# Gerçek ARM64 donanım doğrulamaları (T=1 CPU 7)
bash arac/test.sh --vm
python3 arac/verify_kayipsiz_parity.py --native
python3 arac/moe_bench.py --dir /tmp/jytron_moe_v19 --native --iters 500
python3 selfhost/verify_lexer.py --native
python3 selfhost/verify_parser.py --native
```

## v19 Gerçek Cortex-A75 vs `[emu]` Doğrulama Özeti

| Suite / Doğrulama | `[emu]` (`x86-64`) | Gerçek Cortex-A75 (`bq-uni-termux`, `T=1 CPU 7`) | Not |
|---|---|---|---|
| `arac/test.sh --vm` | `10/10 \| 18/18 \| 27/28` (`t25.jy` needs `numpy`) | **`10/10 \| 18/18 \| 28/28` (`kaldi: 0`)** | `rt 13/13, cc 5/5` |
| `verify_kayipsiz_parity.py` | **`14/14` `max_d=0.0`, `SHA-256 MATCH`** | **`14/14` `max_d=0.0`, `SHA-256 MATCH`** | `0` stderr; `a75_ns` wall incl. `fork/exec` |
| `selfhost/verify_lexer.py` | **`7/7` byte-for-byte `SHA-256`** | **`7/7` byte-for-byte `SHA-256`** | `lexer_v1 = 12,996 B` ELF, 0 stderr |
| `selfhost/verify_parser.py` | **`5/5` byte-for-byte `SHA-256`** | **`5/5` byte-for-byte `SHA-256`** | `parser_v1 = 32,972 B` ELF, 0 stderr |

## `ornek/smollm2_135m.jy` Saf `.jy` ELF — Gerçek Cortex-A75 (`T=1 CPU 7`, `14,424 B`, 0 stderr)

`12×256` WikiText-2 (`n=1536` skorlanmış token, `llama-perplexity` second-half `nxt=128..255` standardı; ayrıca tam `ppl255` parantez içinde). `pp64` ve `tg32` hızları `smollm2.jp8` (`== v17/smollm2_135m_row.jp8`, `135,067,920 B`) üzerinde 3 koşu medyanıdır (`f16src` aynı boyut ve düzendedir).

| Model / Mod | `v18` Python-gen PPL | **`v19` Saf `.jy` PPL (`n=1536`)** | `pp64` (`tok/s`) | `tg32` (`ms/tok`, `tok/s`) | Oran (taban belirtili) |
|---|---|---|---|---|---|
| `llama.cpp f16` (`270.89 MB`) | `24.4359 ± 1.9465` | — | — | — | `1.00×` (f16 PPL tabanı) |
| `llama.cpp Q4_K_M` (`~93 MB`) | `25.6506 ± 2.0232` | — | — | `45.26` (`22.09`) | `1.00×` (`Q4_K_M` hız tabanı) |
| **`f16src_row` `"kayıpsız"`** (`g64=1`) | `24.5807` | **`24.5772 ± 1.9533`** (`ppl255=29.1461`) | `30.07` (`33.26 ms/tok`)* | `32.87` (**`30.42`**)* | **`1.38×`** (`vs Q4_K_M 22.09 tok/s`) |
| **`f16src_row` `"hızlı"`** (`g64=0`) | `25.5295` | **`25.5258 ± 2.0367`** (`ppl255=30.1634`) | `40.70` (`24.57 ms/tok`)* | `24.19` (**`41.34`**)* | **`1.87×`** (`vs Q4_K_M 22.09 tok/s`) |
| **`v17_row` `"kayıpsız"`** (`g64=1`) | `25.8519` | **`25.8481 ± 2.0265`** (`ppl255=30.8949`) | `30.07` (`2128.71 ms`) | `32.87` (**`30.42`**) | **`1.38×`** (`vs Q4_K_M 22.09 tok/s`) |

- `v19` vs `v18` PPL farkı `-0.0035..-0.0038` (`Δnll ≈ -0.00014 nats/tok`): `jtr_softmax` 6. derece exp polinomu normalizasyon sabiti farkıdır.
- `v18` `360M` referansı (`jy_llm_arm64_v18.py`, `T=1 CPU 7`): `Q8_0` `75.36 ms (13.27 tok/s, 1.00× taban)` | `row kayıpsız` `17.0448`, `76.73 ms (13.03, 0.982×)` | `row hızlı` `17.4028`, `60.57 ms (16.51, 1.244×)`.

## MoE `8` Uzman / `2` Aktif — Uzman Başına Tek Seferlik Önbellekli SHA-256 (`arac/moe_bench.py`)

Sentetik **8-uzman / 2-aktif** MoE (`d=64, d_ff=128`) vs **aynı toplam parametreli yoğun FFN** (`d=64, d_ff=1024`, ikisi de `196,608` FFN ağırlığı). Güvenlik: `neg_dosya_oku_sha rc=6`, `neg_moe_cached_bad rc=6`, `cold_loads=8`, `warm_reloads=0`, MoE VM==ELF==Cached `max_d=0.0`, Dense VM vs ELF `max_d=9.766e-04` (`max_rel=1.610e-06`, `PASS-POLY`).

| Metrik | Analitik Tahmin | `[emu]` (dinamik insn, CPU döngüsü **değil**) | **Gerçek Cortex-A75 (`500` iter)** |
|---|---|---|---|
| Yoğun FFN (taban) | `196,608 MAC`, `200,832 B/tok` | `99,350` insn | **`61.45 us/tok`** (`1.00×`) |
| MoE yalnızca hesaplama | `49,664 MAC` (**`3.96×`**), `50,960 B` (**`3.94×`**) | `36,538` insn (`2.72×`) | **`16.45 us/tok`** (**`3.74×`** `vs dense`) |
| MoE sıcak önbellekli (`warm`) | — | `8c+8w` birleşik: `1,735,845` | **`17.83 us/tok`** (**`3.45×`** `vs dense`, **`28.77×`** `vs uncached`) |
| MoE önbelleksiz her tok SHA | — | `137,425` insn (`0.72×`) | **`512.93 us/tok`** (`0.12×` `vs dense`) |
| İlk yükleme + SHA (`cold`) | — | `cold1`: `317,842` | **`1553.92 us`** (8 uzman, **`194.24 us/uzman`**); 1. tok `421.46 us` (`load=396.50 us`) |
| Başa-baş noktası (break-even) | — | — | **`35.6 token`** (`1553.92 / (61.45 - 17.83)`) |

## Telefon Senkronizasyonu ve Kanıtlanmayan İddialar

- Telefon `/home/bridgeuser/jytron/` (`34df17d` `tag: v18` üzerine) 16 kaynak/doküman dosyası + `verify_lexer.py` düzeltmesiyle eşitlendi (`arac/jy_llm_arm64_v18.py` telefon `f114ba2c` vs Arena `a6739278` farklı olduğu için dışarıda bırakıldı); `arac/test.sh` zaten eşleşiyordu (`5652fbc3`).
- **Kanıtlanmayan / Ölçülmeyen:** `8×/15×/20×` hızlanmalar (`kanıtlanmadı`); `JQ4K`–`Q4_K_M` eşitliği (`kanıtlanmadı`); `sdot_batch_opt >43.3%` (`kanıtlanmadı`); `spec-decode T=1` (`0.357×–0.683×`); gerçek büyük açık MoE modelleri (`OLMoE`/`Qwen1.5-MoE`, `ölçülmedi` — `~1.13 GB MemAvailable`'a sığmaz); tam self-hosted `jyc2` (`yapılmadı`); enerji/joule (`ölçülmedi`).
