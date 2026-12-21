# Jytron Self-Hosting Planı ve İlk İki Adım (`v1`: Lexer + Çekirdek Parser)

Bu dizin, `jyc2.py` derleyicisinin Jytron dilinde yeniden yazılabilirliğini değerlendirir ve ilk iki somut adımı — **tam özellikli lexer** (`lexer_v1.jy`) ve **özyinelemeli çekirdek parser** (`parser_v1.jy`) — **gerçek Cortex-A75 donanımında** ve **`arm64_emu.py` emülatöründe** byte-for-byte doğrulanmış biçimde sunar.

## 1. Bileşen Durumu

| Bileşen | Durum | Jytron'da yazılabilir mi? | Açıklama |
|---|---|---|---|
| **Lexer** (`jytron.lex`) | **TAMAMLANDI** (`selfhost/lexer_v1.jy`, `12,996 B` ELF, 0 stderr) | **Evet** | `paket8`, `u8_oku`/`u8_yaz`, `u32_yaz`, `u64_oku`, `dosya_oku`/`dosya_yaz`; 21 TR/EN `ALIAS` `alias.bin`'den yüklenir. |
| **Çekirdek Parser** (`jytron.Parser` alt kümesi) | **TAMAMLANDI** (`selfhost/parser_v1.jy`, `32,972 B` ELF, 0 stderr) | **Evet (çekirdek)** | Gerçek özyinelemeli descent: `eger`/`degilse`/`son`, `tekrar`/`son`, `fn`/`don`/`son`, `yaz`, `putb`, 6 dizi bildirimi (`dizi`/`paket`/`int8`/`yarim`/`paket8`/`tek`), atama, `ALOAD`/`ASTORE`, `CALL`, `VEC`, `-`, `< > == <= >= !=`, `+ - * /`, `( )`. Global paylaşımlı durum `dizi st[8]` içinde. |
| **TR/NEON/SHA Parser deyimleri** (`TR_OP`, `TR_EXPR`, `matvec4*`, `yukle`) | Kısmi / Planlandı | **Kısmen** | Doğrusal anahtar kelime tablosu ile eklenebilir, ancak dizge eşleştirme çok uzar. |
| **Register allocator & tip çıkarımı** (`jyc2.py`) | Yapılamaz (mevcut dilde) | **Hayır** | Dinamik `dict` / `list.append` / çok-geçişli grafik ve sembol tabloları yok. |
| **ARM64/NEON/SHA256 kod üreticisi** (`jyc2_tr.py`, `jyyk.py`, `jysha.py`) | Yapılamaz (mevcut dilde) | **Hayır** | Dinamik dize biçimlendirme, `struct.pack`, `hashlib`, `import`, `argv`, `malloc` yok. |

## 2. Yetersiz Dil Özellikleri (Önem Sırasıyla)

1. **Dize (`str`) tipi ve temel işlemler:** Alt-dize, eşitlik karşılaştırması, birleştirme, `len`, düzenli ifade yok. (`parser_v1.jy` içinde her anahtar kelime `tok_eq(cur, 101, 103, 101, 114, ...)` ASCII bayt dizisi olarak yazılmak zorunda kaldı.)
2. **Dinamik liste (`list`) / yeniden boyutlandırılabilir dizi:** `append`/`pop`/dilimleme yok. (`tok_tag[16384]`, `ins_arg_off[16384]`, `b_kind[128]` gibi sabit tavanlı `dizi`ler gerekiyor.)
3. **Sözlük / hash tablosu (`dict`) + `global` kapsam:** Sembol tablosu, fonksiyon tablosu, etiket adları ve `ALIAS` eşlemesi için O(1) arama yok. Ayrıca hem `jytron.py` VM (`self.env[a]`) hem `jyc2.py` (`fn_ltypes`) `fn` içindeki skaler atamaları yerel kapsar; global skaler mutasyonu sessizce etkisiz kalır (`dizi st[8]` paylaşımlı tamponu gerekir).
4. **Dinamik bellek ayırıcı (`malloc`/`free`/GC):** Sabit `mmap` boyutları (`src[65536]`, `out[262144]`), yapısal AST düğümü veya keyfi büyüklükte kaynak dosya desteklenemiyor.
5. **Komut satırı argümanları (`argv`) ve modül `import`:** Girdi/çıktı dosya adları sabit (`lex_in.jy`, `lex_out.jytok`, `parse_out.jybc`) ve meta boyutlar yan dosyadan (`lex_meta.bin`, `tok_meta.bin`) okunuyor.
6. **Ek dil/araç kısıtları:** Çıplak `fn(...)` deyim çağrısı sözdizimi hatasıdır (`z = fn(...)` ataması gerekir); `jytron.py` VM `u32_yaz` yalnızca `paket8` (`self.p8s`) dizilerini destekler (`tek` üzerinde `KeyError`). Ayrıca `break`/`continue`, `class`/`struct`, `try/except`, keyfi duyarlılıklı tamsayı, UTF-8 tam `\w` sınıflandırması ve `u32_oku`/`u64_oku` üst-sınır koruması yoktur.

## 3. Doğrulama Sonuçları (`arm64_emu` vs Gerçek Cortex-A75)

| Test Paketi | Python Referans | `arm64_emu` (`x86-64`) | Gerçek Cortex-A75 (`bq-uni-termux`, `T=1 CPU 7`) |
|---|---|---|---|
| `verify_lexer.py` (`lexer_v1.jy`, `12,996 B`) | `7/7` `.jytok` | **`7/7` byte-for-byte `SHA-256` MATCH** | **`7/7` byte-for-byte `SHA-256` MATCH** |
| `verify_parser.py` (`parser_v1.jy`, `32,972 B`) | `5/5` `.jybc` | **`5/5` byte-for-byte `SHA-256` MATCH** | **`5/5` byte-for-byte `SHA-256` MATCH** |

- Parser testleri: `hello.jy` (`3` ins/`44 B`/`230e7460772e0f1f`), `functions.jy` (`128`/`1066 B`/`73f1d31ed1bcc43e`), `english_core.jy` (`30`/`262 B`/`610596e5770fa62b`), `pm7.jy` (`29`/`235 B`/`06555786e7e487f4`), `core_full.jy` (`69`/`539 B`/`b3a14ca4dfa17366`).
- Lexer düzeltmesi: `verify_lexer.py:48` içindeki `J._strip_comment(line)` çağrısına `jytron.py:69` ile eşleşecek biçimde `.strip()` eklendi (girintili `#` yorum satırlarında sahte boşluk token'ı önlendi; `lexer_v1.jy` doğruydu).

```bash
python3 selfhost/verify_lexer.py           # [emu] 7/7: .jy -> .jytok SHA-256
python3 selfhost/verify_lexer.py --native  # ARM64 donanım (taskset -c 7)
python3 selfhost/verify_parser.py          # [emu] 5/5: .jy -> .jytok -> .jybc SHA-256
python3 selfhost/verify_parser.py --native # ARM64 donanım (taskset -c 7)
```
