# Jytron

Jytron, sıfır-libc bağımsız **ARM64 Linux ELF derleyicisi** (`jyc2.py` — NEON + SDOT + ARMv8 SHA-256) ve **Python'dan bağımsız yerel C11 çalışma zamanı / VM** (`native/jytron`) sunan, Türkçe/İngilizce çift sözdizimli bir sistem ve çıkarım dilidir.

Ayrıntılı dil belirtimi ve gerçek Cortex-A75 doğrulama sonuçları için: [`jytron-pack-b/README.md`](jytron-pack-b/README.md), [`jytron-pack-b/SPEC.md`](jytron-pack-b/SPEC.md) ve [`PROGRESS.md`](PROGRESS.md).

## 1. Python Olmadan Bağımsız Kurulum (Önerilen — Zero Python)

```bash
./install.sh
# veya:
make -C native && make -C native install
```

Bu komut saf C11 kaynak kodunu (`native/jytron.c` + `native/sha256.h`, yalnızca `libc` + `libm`) derler ve `jytron` ikilisini `~/.local/bin/jytron` konumuna kurar. Çalışma zamanında Python gerektirmez (`ldd`: yalnızca `libc.so.6` ve `libm.so.6`).

```bash
jytron                          # Etkileşimli REPL
jytron -c 'yaz(40 + 2)'         # Satır içi çalıştırma
jytron dosya.jy                 # Program çalıştırma
jytron --bytecode dosya.jy      # Bayt kodu dökümü
jytron --metrics dosya.jy       # JSON çalışma metrikleri (stderr)
```

## 2. `pip install Jytron` ile Kurulum

PyPI paket adı büyük/küçük harf duyarsızdır (`pip install Jytron` ve `pip install jytron` aynı paketi kurar).

> **Yayın durumu:** PyPI Trusted Publishing iş akışı (`.github/workflows/publish-pypi.yml`) hazırdır. `pypi.org` üzerinde Pending Publisher tanımlanıp `v1.0.0` etiketi gönderildiğinde aşağıdaki komut herkes için tek satırda çalışır:

```bash
pip install Jytron
# (veya: pip install jytron)
```

PyPI yayını öncesi / yerel arşivlerden kurulum:

```bash
# Yerel depodan:
pip install .

# Kaynak arşivden (C derleyicisi varsa yerel C11 ikilisini otomatik derler):
pip install jytron-1.0.0.tar.gz

# Hazır wheel dosyasından:
pip install jytron-1.0.0-py3-none-any.whl

# C derleyicisi olmayan cihazlarda (ör. clang kurulu olmayan Termux):
# setup.py otomatik olarak saf-Python VM yedek moduna düşer; ayrıca:
JYTRON_PURE_PY=1 pip install .
```

Kurulumdan sonra sistem genelinde üç komut gelir:
- **`jytron`**: Yerel C11 ikilisi derlendiyse `os.execv` ile doğrudan Python-dışı yerel süreci başlatır (`manylinux2014` x86_64/aarch64 ve `macosx_11_0_arm64` wheel'lerinde hazır gelir; derleyici olmayan platformlarda saf-Python VM yedeğini çalıştırır).
- **`jytronc dosya.jy [-o cikti]`**: `.jy` kaynağını sıfır-libc bağımsız ARM64 Linux ELF ikilisine derler *(AOT kod üreticisi `jyc2.py` şu an hâlâ Python tabanlıdır)*.
- **`jytron-py dosya.jy`**: Referans Python VM (`jytron.py`) ile çalıştırır.

## PyPI Yayını (Bakım Notu — Token Gerekmez)

`.github/workflows/publish-pypi.yml`, `v*` etiketi gönderildiğinde (`sdist` + `manylinux2014_x86_64` + `manylinux2014_aarch64` + `macosx_11_0_arm64`) paketlerini derler, smoke-test ve `twine check --strict` doğrular, ardından OIDC **Trusted Publishing** ile PyPI'ye yükler:

1. `https://pypi.org/manage/account/publishing/` → **Add a new pending publisher**:
   - **PyPI Project Name:** `jytron`
   - **Owner:** `azerjnt`
   - **Repository name:** `Jytron`
   - **Workflow name:** `publish-pypi.yml`
   - **Environment name:** `pypi`
2. GitHub'da PR'ı `main` dalına birleştirin ve etiket gönderin:
   ```bash
   git tag v1.0.0 && git push origin v1.0.0
   ```

## Bilinen Sınırlar
- `native/jytron` tam bağımsızdır (C11, `28/28` test + `14/14` `kayıpsız` SHA-256 parity + `7/7` self-hosted lexer + `5/5` self-hosted parser); ancak **`jytronc` / `jyc2.py`** (ARM64 makine kodu üreten AOT derleyici) henüz C'ye veya Jytron'a port edilmemiştir.
- `gguf_yukle`, `tok_yukle`, `tok_kodla`, `tok_coz` ve Python prototip `kuantla`/`rastgele`/`hata` yardımcıları `native/jytron` içinde henüz yoktur; bunlar `jytron-py` tarafında kalır.
- Windows'ta `native/jytron.c` POSIX başlıkları kullandığı için `pip install` otomatik olarak saf-Python VM yedeğine düşer.
- `import`, `argv`, dinamik `str`/`list`/`dict`/`malloc` özellikleri için bkz. [`jytron-pack-b/selfhost/README.md`](jytron-pack-b/selfhost/README.md).
