# Jytron - proje notlari (Claude'un calisma hafizasi, once bunu oku)

## Amac ve kurallar (kullanicidan)
- Jytron: kullanicinin KENDI programlama dili. Python sadece temel/iskele; dil ayaga kalkinca Python cikarilacak
  (tek bagimsiz ikili dosya, Python gibi kurulabilir olacak).
- Baska programlama dili ve hazir/baska yapay zeka modeli urune girmez. (objdump gibi tani araclari sadece dogrulama icin.)
- Agirlik durumlari dil seviyesinde KESINLIKLE -7..+7 (15 durum). -127..+127 plan DEGILDI: o sadece ic cozucu tablo (TABLO).
- Hedef: ~20 kat az CPU, kalite kaybi ~0 (OLCEREK kanitla, iddia etme), telefonda calisabilir. Guvenlik tasarimla gelir
  (isaretci yok, sinir kontrolu, SHA-256 dogrulamali model yukleme, yazilabilir+calistirilabilir bellek yok).
- Kullanici tam yetki verdi. Az adim, toplu komut, gereksiz islem yapma. Kullanici Turkce yazar; cevaplar Turkce, kisa.
- Ortam: BQ telefon, Termux + Ubuntu (proot), ARM64 (NEON, SDOT, fp16), 8 cekirdek, ~5.7 GB RAM (bos ~1.6 GB).

## Dosya haritasi (~/jytron)
- jytron.py   : sozcuk cozucu + ayristirici + bytecode + VM (jump table). Q15 sinifi, numpy yolu, yukle(SHA-256).
- jyc2.py     : ANA derleyici (bytecode -> ARM64 ELF): NEON, kayan nokta, atomik, clone (cok is parcacigi). jyc.py = ilk surum.
- jyasm.py    : ARM64 kodlayici + ELF yazici.   jyserver.py : MCP sunucusu (DOKUNMA, baglanti buna bagli).
- model.q15 (447 KB, SHA dogrulamali), model*.npz (fp32/kuantize), egitim.py + kt*.py + mm*gen*: onceki agent'in egitim/uretici
  betikleri (OKUNMADI).
- testler/ : altin testler (.jy + .beklenen [+ .cikis]).   arsiv/ : eski denemeler, yamalar, yedekler, eski ikili dosyalar.
- sonuc/ : bench.log, is_*.log.   jy : calisma araci.   yedek_pm7/ : yama 26 oncesi yorumlayici/derleyici kopyasi.

## Dil ozeti
- degisken, tam sayi/ondalik, vektor, if/else/while/fn (Turkce + Ingilizce takma adlar: eger/degilse/tekrar/son/don/yaz).
- array (8 bayt hucre), paket/pack (4 bit, durum -7..+7), int8; load/yukle(dosya, sha, ...), print(metin), putb.
- nokta4, matvec4/matvec4s, katman4f, nicemle4f, cikti4f (4 bit x int8 SDOT cekirdekleri).
- Paket blok duzeni: 32 agirlik = 16 bayt; hucre i -> bayt (i>>5)*16+(i&15), yarim bayt (i>>4)&1. Durum k -> nibble k+7.

## Komutlar
`./jy durum | test [--vm] | bench | run f.jy | bg ad komut | bak ad | kaydet "mesaj"`

## Olcumler
- Bant (tek cekirdek, SDOT okuma): RAM 6.7 GB/s, L2 9.2 GB/s.
- t25 model (3 katman, 655360 agirlik, ~0.41 MB/gecis): Jytron native ~240 us/gecis, numpy fp32 ~700 us -> 2.9x. Tavan ~45 us.

## Sunucu notu
- jyserver.py tek is parcacikli bloke eder: 90+ sn suren komut baglantiyi koparir. Uzun isler: `./jy bg ad komut`, sonra `./jy bak ad`.
- Tunel adresi her baslatmada degisir (baglayici silinip yeniden eklenir).

## Bulgular (2026-12-16)
- Cekirdekler: 0-5 kucuk (~420 us/gecis), 6-7 buyuk (~235 us). Calistirma varsayilan olarak buyuk cekirdege gider.
- t25 model = karakter dil modeli (egitim.py, numpy ile egitilmis, 16 harf baglam -> 512 -> 512 -> 256). Zaman %99 matvec4s.
- matvec4s: ~10.5 ns / 32'lik blok (~0.33 ns/agirlik), satir ek yuku ~15 ns. Cekirdek HESAP sinirli (bant degil): buyuk modelde
  bile 0.33 ns/agirlik > bant siniri ~0.08 ns/agirlik.
- Buyuk cekirdek komut maliyetleri (ns, bagimsiz): and .40, ushr .52, fadd/fmul .6, tbl .92, sdot 1.2, scvtf 1.2, fcvtl 1.2,
  ld1x4 5.3 (!), ldp q x6 14.2 (192 B). arac/lab.py bunlari olcer (`PYTHONPATH=. python arac/lab.py hepsi`).
- Cekirdek dongusu (4 blok=128 agirlik) 42 ns; ldp ile yukleme degistirmek kazandirmadi (41.5). Tahmini toplam kazanc
  mikro-optimizasyonla ~%20-35 (ld2+fmla-elemanli olcek yolu, 2 satir birlikte).
- Aktivasyon seyrekligi: girdi %1, katman1 ciktisi %54, katman2 ciktisi %88 sifir; 32'lik tam sifir blok YOK (blok atlama ise yaramaz).
  Eleman duzeyinde seyreklik: sutun-ana agirlik + sifir olmayan listesi ile ~1.6x az okuma (kayipsiz) mumkun.
- Kalite (olc.py, fp32 2.1093 bpc): q15 tablo 4.50 bit +0.0096 bpc, q15 duz(-7..+7 tam sayi) +0.0211, Q4_0 +0.0126, tablo+aykiri 4.6 bit +0.0100.
  Yani 4.5 bitte kayip sifir degil (~%0.5 bpc). Sifir kayip icin fp16 (16 bit) gerekir.
- Sonuc: ~7x (donanim tabani) + modele ozel hileler olmadan 20x gorunmuyor. Olasi yollar: ucli/2 bit egitim, seyrek aktivasyonlu egitim.

## Acik isler (2026-12-19 guncellendi)
1. [TAMAMLANDI] Baslatilmamis paket hucresi zaten `0x77` (kod 7 = deger 0) ile baslatiliyor (`jytron.py` ve `jyc2.py`).
2. [TAMAMLANDI - CANLI ARM64 29/29 PASS] Cekirdek genisletmesi + cok-token `matmul4s` (`B`-token agirlik/olcek paylasimi + `ld2+uzp1+fcvtl+fmla4s_e` + 256 KB `mm_xbuf` L1D cakisma giderici), sutun-ana seyrek `smatvec4s` (8B `and7` denendi, %10.5 yavaslattigi icin geri alindi), MoE `topk`/`topkf`/`matvec4e`, `65.536` dizi siniri kaldirildi (`x28` `mmap` arena, 1M eleman / 512 MB), `jypack.py` tek dosya W^X gomulu ELF (459.776 B, 31.75 ms) ve `.jypkg` paketleyici, `--metrics` sayaci.
   Canli `bq-uni-termux` (`6x A55 + 2x A75`): `t25` `mv_T1` `231.5 us` (`opt2` `208.4 us`), `hybrid` `225.2 us`, `mm_B8` `143.7 us/tok` (**5.76x** vs `numpy fp32`), `4096x4096` `mm_B4` `14.34 -> 3.43 ms/tok` (**4.18x** vs baseline, **4.56x** vs `numpy`), `4096x4096` `mm_B8_T2` (`cpu 6,7`) **`1.93 ms/tok`** (**8.10x** vs tek cekirdek `numpy`), `smatvec4s` %81 sifir `421.3 us` (`393.2 cpu`, **4.51x** vs `numpy`), `moe top2` **`4.34x`**. Detaylar: `RAPOR_TR.md`.
3. [TAMAMLANDI] Sutun-ana seyrek cekirdek (`smatvec4s`, `disa_col.py`) + 500 adim sutun-ana QAT denemesi (`+0.0273 -> +0.0215 bpc`).
4. [TAMAMLANDI] Ucli (`-1,0,+1`), 2-bit ve paylasimli olcek (`2-row`, `64-col`, `128-col`, `4-row`) 100.000 ornek degerlendirmesi.
5. [TAMAMLANDI - v3, CANLI ARM64 + AVX-512 VNNI] Tam QAT suite (`model_col_qat`, `model_s64_qat`, `model_hs64_qat`, `sp_mild`, +3000 eslestirilmis FP32 kontrol: QAT PTQ acigini %59-%63 kapatti -> `+0.0075..+0.0093 bpc`); `jyc2.py` tam VM esligi (`f64`, vektorler/`ASTORE`, `>8` param + 512 B `expr_spill`, `>4000 B` cerceve, `s64`, `T=0`, monkeypatch kaldirildi, `test_v3_features.py` 24/24 + `test_v2_kernels.py` 26 kontrol PASS); canli `bq-uni-termux` 128 MiB DRAM (`4x2048x4096`): `numpy fp32 30.22 ms`, `s64 mv_T1 10.96 ms (2.76x)`, `mm4 T=2 4.47 ms/tok (6.77x)`, `mm8 T=2 3.76 ms/tok (8.04x)`, `spec B=4 T=2 5.86 ms/tok (5.16x)`, bileşik `MoE top-2/8` **`15.36x-15.50x`**; `x86_64` AVX-512 VNNI (`max_diff=0`): `fp32 13.16 ms`, `mm4 0.85 ms/tok (15.5x)`, `sp81 0.55 ms (24.0x)`, `spec 1.11 ms/tok (11.8x)`. Detaylar: `RAPOR_TR.md`.
6. [TAMAMLANDI - Jytron 1.0, CANLI ARM64 + AVX-512 VNNI]
   - Faz 1: `half`/`yarim` (`2 B` paketli `fp16` dizisi, `0..65535` sinir korumasi, `ldr d + fcvtl4s`, `jyyk.py` `ldrh_r`/`strh_r`, `arm64_emu.py` destegi) + `T=0` (`auto`) `MATVEC4` esigi `32000000`. Arena boyutu: `s64` `20 -> 17 MiB` (-%15), `s32` `24 -> 18 MiB` (-%25).
   - Faz 2: `arac/jy_rt_x86.c` + `jy_rt.py` (`libjy_rt_x86.so` 33 KB, runtime AVX-512 VNNI / AVX2 / skaler-C, sifir-kopya `array('b'/'H'/'i')`, `JYTRON_NO_NATIVE=1`). VM hizlanma `516.8 -> 69.9 ms` (`7.39x`).
   - Faz 3: `jy1.py` (`1.0.0` CLI: `version`, `info`, `run`, `build <dosya.jy> <cikti.elf> [--embed-all]`, streaming `bench-model`). `t_half.jy` -> `13.376 B` tek dosya W^X ELF64 (`arm64_emu` bos dizin bit-birebir). `128m` VNNI streaming: `mm4 0.967 ms/tok (12.77x)`, `sm81 0.844 ms (15.09x)`.
   - Canli `bq-uni-termux` dogrulama: `11/11` v1.0 PASS (`93b231c8`), `19/19` v3 PASS (`9f6b476d`), `27/27` v2 PASS (`ba01aba9`); yerel **65/65 PASS** + `JYTRON_NO_NATIVE=1` PASS. DRAM tavani (`5768500f`, `64 MiB`): `CPU 7` `6.59 GB/s`, `CPU 6+7` `6.65 GB/s` (+%0.9). `128 MiB` v1.0: `s64+half T=0` `10.538 ms` (`T=1` `10.517 ms`), `s64+array T=0` `12.455 -> 10.683 ms`, **`s32+half mv_T1 10.124 ms`** (v3 `12.218 ms`'ten **-%17.1 sure / +%20.7 hiz**, `2.99x` vs `numpy`). Detaylar: `RAPOR_TR.md`.
7. [TAMAMLANDI - v1.1, CANLI ARM64 `bq-uni-termux` + `x86_64` AVX-512 VNNI]
   - **ARM64 `jyc2.py` (`c3f46a29`)**: `k2_tbl_1r` (`T=1` tek-satir sirali) + `k2_tbl_dual` (`T>=2` cift akümulatorlu, `s64+half` 4-olcek `ldr_d_o` + `prfm pldl1strm`) + kaba `grain=32` (`131072`) + **kalici `futex` is parcacigi havuzu** (`exit_group(94)`, `clone` ek yuku katman basina ~`2.2 ms -> ~0`).
     - Live `jypack.py` (`t_sum_elf=352 B`, `half_elf=676 B`, bos dizinde bit-birebir) + **5/5 havuz yeniden-kullanim paritesi (`max_diff=0`)** + **7/7 `s64+half` paritesi**.
     - `128 MiB -> 17.0 MiB` derlenmis `.jy` ELF64 (`4x2048x4096`): `T=1` `10.517 -> 9.231 ms (3.27x)`, `T=2` `6.548 ms (4.62x)`, `T=4` `5.129 ms (5.89x)`, **`T=8` `11.935 -> 3.743 ms` (`min 2.780 ms`, `4.76 GB/s`, `8.07x` medyan / `10.87x` min vs `numpy FP32` `30.22 ms`, `2.81x` daha hizli vs v1.0, `y0=12678` tum T'lerde birebir!)**.
     - `arm64_mv_lab3.py` (`cbca38d8`, sabitlenmis CPU `0-7`, `a32`): `k2_tbl_1r` `T=1` `8.185 ms (3.69x)`, **`k2_tbl_dual` `T=8` `2.996 ms` (`min 2.081 ms`, `5.95 GB/s`, `10.09x` vs `numpy`)** (`dram_read_T8` `3.210 ms`).
8. [TAMAMLANDI - v1.2/v1.3, CANLI ARM64 `bq-uni-termux` + `x86_64` AVX-512 VNNI]
   - **`jyc2.py` (`1448b61e -> 74835f29`)**: `emit_pool_dispatch()` ortak yardimcisiyla **`MATMUL4` kalici `futex` havuzuna tasindi** (`clone()+exit()` kaldirildi), bos `wC=5` yazmaciyla kaba **`grain=32` (`131072`) satir parcasi dongusu** + `4qp` icinde **`s64` `sdot` birlestirme** + **`v1.3` 8-akumulatorlu boru hatli `sdot`** (tek yazmaclar `v17,19..31` = `int32`, ciftler `v16,18..30` = `fp32`, cift `x` tamponu `v1,v2`/`v12,v13`) + `prfm pldl1strm` eklendi. `T=0` (`auto`): `MATVEC4 >= 4M MAC -> T=8`, `MATMUL4 >= 16M MAC -> T=8` (`>= 8M -> T=2`, aksi `T=1`). **65/65 yerel test PASS + `JYTRON_NO_NATIVE=1` 15/15 PASS.**
   - **Canli ARM64 (`bq-uni-termux`, `8a294354`, `ab_jobs` `status='approved'` koku cozuldu!)**: **`MIXED_POOL_PARITY: OK max_diff=0` (`9/9`, `elf=324244 B`)**; `128 MiB -> 17.0 MiB` `s64+half` ELF64 (`y=202752` tum `T` ve `B`'lerde birebir, vs `numpy FP32` `30.222 ms`):
     - `MATVEC4`: `T=1 8.635 ms`, `T=0 4.835 ms (min 3.918)`, **`T=8 4.673 ms (min 3.690, 6.47x / min 8.19x)`**.
     - `MATMUL4 B=4`: `T=1 20.688 ms`, `T=4 6.538 ms`, **`T=8 6.333 ms (min 4.784 = 1.196 ms/tok, 19.09x medyan / 25.27x min; v1.0 T=2 5.146 ms/tok -> 3.25x hiz)`**.
     - `MATMUL4 B=8`: `T=1 40.252 ms`, `T=2 20.645 ms`, **`T=8 10.891 ms (min 10.559 = 1.320 ms/tok, 22.20x medyan; T=0 min 9.327 = 1.166 ms/tok, 25.92x min)`**.
   - **`arac/jy_rt_x86.c` (`libjy_rt_x86.so`, 0 uyari)**: `mm_s64_vnni` **`4-row x 4-tok` (`B=4`)** + L1d-bloklu **`4-row x (2x4-tok)` (`B=8`)** + **`2-row x {5,6,7}`**. `17M` medyan (`11` tur, Xeon `L3=54 MiB`): `B=1 1.645`, `B=4 3.069 (0.767/tok)`, `B=5 3.958 (0.792/tok)`, **`B=8 7.589 -> 5.905 ms (-22.2%, 0.738/tok)`**; `bench_real_spec_128m.py`: `SPEC B8 verify 8.024 -> 6.330 ms (7.37x)`, `SPEC B4 verify 3.240..3.548 ms (8.34x-8.50x)`.
   - **Gercek egitilmis agirlikla uctan uca spekulatif kod cozme (`arac/bench_real_lm_spec_v12.py`, `model{,_f,_q}.npz` -> `ortak.veri()` `16,384 B` held-out BPC + `512` token, yalniz egitim 4-gram draft):** **`model_q_qat s64+half (7.53x) BPC=2.4816 (-0.0024 vs FP32)`**, `model_f s64+half`: `B4_K3` **`0.0545 ms/tok (2.51x vs jy B1, 2.05x vs FP32 B1)`**, **`B8_K7 0.0666 -> 0.0441 ms/tok (-33.8%, 3.10x vs jy B1, 2.53x vs FP32 B1)`** (`EXACT=True 18/18`).
   - **`x86_64` AVX-512 VNNI (`arac/jy_rt_x86.c`)**: `mm_s64_vnni` tek-gecis `B=5..8` ve `rem 2..3` doseme eklendi (0 uyari); **65/65 yerel test PASS** + `JYTRON_NO_NATIVE=1` PASS; `jy1.py` `--zero-frac None` ve `--json-out` duzeltildi; gercek `.npz` modelleri (`model{,_f,_q}.npz`, `2.5 -> 0.332 MiB`, `7.53x`, `cos=0.993..0.996`).
   - **Canli `130 MiB` spekulatif + `128 MiB` MoE (`arac/bench_real_spec_128m.py`, tek cekirdek AVX-512 VNNI, `48/48` EXACT parity):** `FP32` `12.389 ms/tok`, `s64+half B=1` `1.948 ms/tok (6.36x)`, **`SPEC B4(k=3, p~0.70)` `1.243 ms/tok` (`9.97x`, `tpv=2.824`)**, `B5` verify `5.928 -> 4.600 ms (7.11x)`, **`MoE top-2/8` dense `0.547 ms/tok (22.64x)`**, **`sp(75%)` `0.283 ms/tok (43.79x)`**.
8. [TAMAMLANDI - v1.4, CANLI ARM64 `bq-uni-termux` + `x86_64` AVX-512 VNNI + 136 MiB Soguk-DRAM]
   - **`arac/jy_rt_x86.c` + `jy_rt.py` (`libjy_rt_x86.so`, 0 uyari, 1188/1188 parity `diff=0`)**:
     - `unpack_U2` (`vpshufb` + `vpaddb` + `vpxord` inline asm `jy_dpbusd0`), sifir-alloc TLS `Xp` paketleme + `xsumT`, `mm{64,32}_{2x8,4x4,2xN}_rng` (compile-time unrolled `2x{2,3,5,6,7}`!), `mv_s{64,32}_vnni_rng`, `fp32_mv_avx512_rng`, kalici spin-then-sleep `pthread` havuzu (`JY_MAX_THR=8`, `JYTRON_THREADS`), yeni ABI: `jy_rt_{set_threads,matvec_t,matmul_t,fp32_mv_t}` (`jy_rt.py` `threads=` parametresi).
     - `17.0 MiB` (`4x2048x4096`) `s64+half` gercek `jy_rt.matmul4s` (`v1.3 T1 -> v1.4 T1 -> v1.4 T2`): `B=1: 1.645 -> 1.477 -> 0.770 ms (1.92x)` | `B=4: 3.069 -> 2.896 -> 1.455 ms (0.364/tok)` | `B=5: 3.958 -> 3.668 -> 1.868 ms (0.374/tok)` | **`B=8: 5.905 -> 4.689 (-20.6%) -> 2.332 ms (0.292/tok, 2.01x)`**.
     - `bench_real_spec_128m.py` (`1t vs 1t`, `48/48 EXACT`): `B1 1.872 -> 1.644 ms (7.44x)`, **`SPEC B4 1.272 -> 1.126 ms (10.87x)`**, **`SPEC B8 1.467 -> 1.141 ms (-22.2%, 10.72x)`**, `MoE dense 0.523 -> 0.468 ms (26.16x)`, **`MoE sp75% 0.289 -> 0.258 ms (47.52x)`**.
     - **`arac/bench_cold_dram_spec_100m.py` (`32x2048x4096`, `136.0 MiB` `s64+half` vs `1,024.0 MiB` `FP32`, Xeon `L3=54 MiB` otesi)**:
       - `1t vs 1t`: `FP32 71.211 ms (15.08 GB/s)` | `B1 14.385 ms (4.95x, 9.91 GB/s)` | `B4 6.109/tok (11.66x)` | `B8 4.677/tok (15.22x)` | **`SPEC B8_k7_p85 (EXACT 24/24, tpv=4.8) 8.145 ms/tok (1.77x vs jy B1, 8.74x vs FP32)`**.
       - `2t vs 2t`: `FP32 36.633 ms (29.31 GB/s)` | `B1 7.670 ms (4.78x, 18.59 GB/s)` | `B4 3.268/tok (11.21x)` | `B8 2.631/tok (13.92x)` | **`SPEC B8_k7_p85 (EXACT 24/24, tpv=4.8) 4.325 ms/tok (1.77x vs jy B1, 8.47x vs FP32)`**.
   - **Canli ARM64 `arm64_mm_lab{,2}.py` (`bq-uni-termux`, `90e37dc3` + `df246f26`, `diff=0`):**
     - `B=1` `mv_k2_dual T8 a32`: **`3.002 ms`** (`10.07x vs numpy 30.222 ms`; v1.3 `4.673 ms`'ten -%35.8).
9. [TAMAMLANDI - v1.5, CANLI ARM64 `bq-uni-termux` + `x86_64` AVX-512 VNNI + Gercek Sinirsel Draft]
   - **`arac/jy_rt_x86.c` + `jy_rt.py` (`libjy_rt_x86.so`, 0 uyari):**
     - `pack_x_xsum{64,32}_pad` + compile-time **`JY_MM{64,32}_{2X8,4X4}_DEF`** (`mm*_{2x8,2x7p,4x4,4x3p}_rng`, `cases 11-14`; yalniz `B=3 -> 4x3p`, `B=7 -> 2x7p` dolgulaniyor, `B=4,5,6,8` yerel yollarini koruyor!), **`sm_avx512_rng` + `jy_rt_smatvec_t`** (`case 10`, 64-satir parcalari, `threads=` ABI, `smatvec4s`), Dekker `seq_cst` wake-guard (`jy_dispatch`).
     - Parite: **`240/240` `matmul4s` + `20/20` `smatvec4s` (`diff=0`)** (ilk derleme `784/784`).
     - **`17.0 MiB` (`4x2048x4096`) `v1.4 -> v1.5`:** `s64 B3 2.380/1.155 -> 1.981/1.073 (-16.7%/-7.0%)`, `B7 4.447/2.256 -> 3.776/1.931 (-15.1%/-14.4%)`; `s32 B3 3.112/1.569 -> 2.649/1.321 (-14.9%/-15.8%)`, **`B7 5.886/3.005 -> 4.334/2.214 (-26.4%/-26.3%)`**; `B8` `s64 T2 2.152 ms` (15 tur, sifir regresyon). `smatvec4s64`: `sp=50% 1.872->1.331 ms (1.41x)`, **`sp=75% 0.817->0.593 ms (1.38x)`**, **`sp=90% 0.371->0.250 ms (1.48x)`**.
     - **`bench_cold_dram_spec_100m.py` (`136 MiB` vs `1,024 MiB` `FP32`):** `T=1` (`FP32 92.782 ms`): `B1 16.461 (5.64x)`, `B8 4.924/tok (18.84x)`, `SPEC B8 8.282 (11.20x)`, `s32 B3 24.981 < B4 28.186`, `s32 B7 40.777 < B8 43.887`, **`MoE top-2/8 dense 4.294 ms (21.61x)`**, **`sp75% 1.895 ms (48.95x)`**. `T=2` (`FP32 47.406 ms`): `B1 8.862 (5.35x)`, `B8 2.654/tok (17.86x)`, **`MoE dense 2.160 ms (21.95x)`**, **`sp75% 1.369 ms (34.62x)`**.
     - **`arac/x86_dram_pf_lab.c`** (`136 MiB`, 1t): `STREAM 9.947 ms (13.49 GB/s)`, `mv_4r_t0_256 15.243 (9.36 GB/s)` vs `nopf 16.691` / `nta_256 19.843 ms`.
     - **`arac/eval_neural_draft_v15.py`** (`17.0 KiB` `s64+half` damitilmis MLP draft, `train`-only, 512 held-out token `EXACT`): **`model_q K=7 ngram 2.926 (0.277) -> neural 3.908 (0.419, +51.3% kabul)`**, **`model_f K=7 -> 7.014 (0.869)`** *(kucuk `340 KiB` hedefte `ctypes` draft `0.70 ms/r` pahali; `136 MiB` soguk DRAM'da ~%4).*
     - **`bench_real_spec_128m.py`** (`48/48 EXACT`): `SPEC B8 1.126 ms (9.82x)`, `MoE dense 0.452 ms (24.44x)`, `sp75% 0.259 ms (42.68x)`. **`bench_real_lm_spec_v12.py`** (`18/18 EXACT`): `model_q s32 BPC 2.4778 (-0.0062)`, `model_f s64 B8_K7 0.0458 ms (2.90x vs jy B1, 2.32x vs FP32)`.
   - **ARM64 `jyc2.py` (`0ee568ab`, 129,624 B):** `200000` spin + Dekker `ldaddal`/`dmb ish`/`ldar` wake-guard (`pool+40/+48`), `grain=16` (`65536w`), `prfm pldl1keep` (`#256/#512`).
     - **`arm64_pool_diag.py` (`edeffb46`):** `sync_20k 0.056 -> sync_200k_guard 0.040 ms`, `B=8: 8.838 -> 6.449 ms` (`pf_keep256_512 6.314 ms`), `mv 2.460 ms`.
     - **Canli `arac/run_v15_live.py` (`ca906c7f`, `bq-uni-termux`):** **`12/12 EXACT (diff=0)`** + **`STRESS 400_T8_DISPATCHES: PASS (bad=0)`**; `17 MiB` ELF64 (`v1.4 -> v1.5`): **`B4 T8 6.399 -> 5.523 ms (-13.7%, min 3.714)`**, **`B8 T8 10.433 -> 9.024 ms (-13.5%, min 7.899)`**, **`B8 T0 10.083 -> 9.218 ms (-8.6%)`**, **`s32 B4 8.153 -> 6.155 ms (-24.5%)`**; **`SPEC_E2E` (`L=4` `17 MiB` + `L=16` `68 MiB`, `MemAvailable=1499 MiB`)**: `L=4 B4 6.383 / SPEC_B8 2.876/t (2.38x vs B1)`, `L=16 B1 32.436 [min 13.978] / B4 21.689 / B8 38.539 (4.817/t) / SPEC_B8 8.533/t (3.80x vs B1 med, 1.64x vs B1 min)`.
   - **Yerel regresyon:** `test_v2_kernels.py` 26/26 PASS, `test_v3_features.py` 24/24 PASS, `test_v10_features.py` 15/15 PASS (`7.17x` VM), `JYTRON_NO_NATIVE=1` 15/15 PASS, `jy1.py version/info` OK.
     - `B=4` `b4_1r4t_db T8 a32`: **`4.251 ms`** (`1.063/tok`, `28.43x`; v1.3 `6.333 ms`'ten -%32.9).
     - **`B=8` `b8_db_il` (cift-tamponlu `w` + tok-aralikli `TBL` + `a16`): `5.270 ms` (`0.659/tok`, `45.86x`; `a32: 5.994 ms`; v1.3 `10.891 ms`'ten -%51.6!)**.
   - **`jyc2.py` v1.4 (`155523bf`) + `arm64_emu.py` (`ZIP1 vd.4h`, `LDR Ht`):** Birlesik `64w`-grup `mm_xbuf` (`B8` + `B4_rem`), **`b8_db_il`** (`s64+half` & `s32+half`), **`b4_1r4t_db`** (`s64+half` & `s32+half`), `grain=16` (`65536` `B>=8`), `MATMUL4 T=0` esigi `4M MAC`. **80/80 test + 64/64 `ref == VNNI T2 == jyc2 ELF` (`R=17`, `K=128/256/320/512`, `B=1..12`) + `10/10` canli `bq-uni-termux` parite (`37ecd6b8`, `diff=0`)!**
     - Canli derlenmis `17.0 MiB` ELF64 (`37ecd6b8`): `mv T8 3.641 ms [min 2.009]` (`v1.3: 4.673`, -%22.1), `B4 T8 6.399 ms [min 3.888]` (`T0: 6.407`), `B5 T8 8.034 ms [min 3.315]`, **`B8 T0 10.083 ms [min 7.499]` (`T8: 10.433`, `v1.3: 10.891`, -%7.4 / min -%31.1)**, `s32 B4 8.153 / B8 12.024 ms`.
9. [ACIK - v1.5] `jyc2.py` `pool_wrk` `futex` uyku/uyandirma ek yukunu azaltma (`20k -> 200k` spin / kosullu `FUTEX_WAKE`, lab2 `5.270 ms` ile ELF `10.083 ms` farkini kapatmak icin) + `100 MB+` gercek egitilmis agirlikla canli dil dongusu.
10. Yeni kod her zaman -7..+7 kuralina uymali (`15` ayrilmis gecersiz kod).
