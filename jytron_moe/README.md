# Clean-room Jytron MoE

Bu dizin, `jytron-pack-b/` altındaki dış referans paketini değiştirmeden,
yeni Jytron kaynaklarıyla MoE işlevini yeniden yazmak için ayrılmıştır.

## Mevcut kapsam

- `moe_core.jy`: deterministik **8 uzman / top-2** router, SwiGLU expert FFN ve
  aynı ağırlıklarla parameter-matched dense baseline. Dış model dosyası veya
  Python çalışma zamanı gerektirmez.
- `test_moe.py`: bağımsız Python referans hesaplayıcısı, VM karşılaştırması ve
  ARM64 AOT bayt-bayt parity testi.

## Çalıştırma

```bash
python3 jytron_moe/test_moe.py
```

Tek programı VM ile çalıştırmak için:

```bash
mkdir -p /tmp/jytron_moe_run
cd /tmp/jytron_moe_run
python3 /home/user/Jytron/jytron-pack-b/jytron.py \
  /home/user/Jytron/jytron_moe/moe_core.jy
```

Çıktılar `moe_out.bin` ve `dense_out.bin` olarak yazılır.

## Ölçüm baseline’ı

Dış paketin hazır fixture’ları eksik olduğu için gerçek CPU mikro baseline’ı
`/tmp` içinde sentetik veriyle alınmıştır:

- SIMD: AVX-512 VNNI; scalar/SIMD mismatch: 0.
- Dense 8 expert: 4.500 µs/token.
- Top-2: 1.091 µs/token; hızlanım: 4.125×.
- Ağırlık okuması: 16.384 → 4.096 byte/token.

`moe_bench.py` ile kalite/parity baseline’ı:

- MoE VM ↔ ARM64 ELF ↔ cached: `max_d=0`, aynı top-2 ve SHA-256.
- Dense VM/ELF: `max_d=9.766e-04`, `max_rel=1.610e-06`, SHA farklı.
- Emülatör adım sayıları gerçek CPU cycles değildir; CPU iddiasında
  kullanılmamıştır.

## Native yol bulgusu

Küçük `K` değerlerinde dış AOT `dogrusal8` yolu VM’den farklı (sıfır) sonuç
üretebiliyor. `K=64` ve `kalite("kayıpsız")` ile yapılan smoke testinde VM ve
AOT çıktıları birebir aynıdır. Hızlı implementasyon bu bulguyu regresyon testi
olarak içermelidir.

## Sonraki aşamalar

- 64-elemmanlı bloklara dayalı native `nicem8`/`dogrusal8` MoE ve dense yolları.
- Gerçek 128M/100M speculative-decoding ve SIMD runtime karşılıkları.
- GGUF/expert dosya yükleme, SHA-256 tamper testleri ve ARM64 emülatör
  karşılıkları; her aşama ayrı baseline ve parity testiyle doğrulanacaktır.
