CC ?= gcc
CFLAGS ?= -O3 -std=gnu99 -Wall -Wextra -Wno-unused-function -pthread
LDFLAGS ?= -lm -pthread

all: jquant gguf2jtq2 jtq2_export_bench jtq_stream_bench

jquant: jquant_cli.c jquant.h jquant_vq2d.h jquant_fast_tiers.h jquant_jtq3_zidx.h jquant_jtq3_zidx4.h jquant_jtq2k.h jquant_jtq4k.h jquant_jtq8k.h jquant_v7_simd.h jquant_v8_simd.h jquant_v9.h jquant_v9_simd.h jquant_v10.h jquant_v10_simd.h jquant_v11.h jquant_v11_simd.h jquant_v12.h jquant_v13.h
	$(CC) $(CFLAGS) jquant_cli.c -o jquant $(LDFLAGS)

gguf2jtq2: gguf2jtq2.c jquant.h jquant_vq2d.h jquant_fast_tiers.h jquant_jtq3_zidx.h jquant_jtq3_zidx4.h jquant_jtq2k.h jquant_jtq4k.h jquant_jtq8k.h jquant_v8_simd.h jquant_v9.h jquant_v9_simd.h jquant_v10.h jquant_v10_simd.h jquant_v11.h jquant_v11_simd.h jquant_v12.h jquant_v13.h ../jy_progress.h
	$(CC) $(CFLAGS) gguf2jtq2.c -o gguf2jtq2 $(LDFLAGS)

jtq2_export_bench: jtq2_export_bench.c jquant.h jquant_vq2d.h jquant_fast_tiers.h jquant_jtq3_zidx.h
	$(CC) $(CFLAGS) jtq2_export_bench.c -o jtq2_export_bench $(LDFLAGS)

jtq_stream_bench: jtq_stream_bench.c jquant.h jquant_vq2d.h jquant_fast_tiers.h jquant_jtq3_zidx.h jquant_jtq3_zidx4.h jquant_jtq2k.h jquant_jtq4k.h jquant_jtq8k.h jquant_v7_simd.h jquant_v8_simd.h jquant_v9.h jquant_v9_simd.h jquant_v10.h jquant_v10_simd.h jquant_v11.h jquant_v11_simd.h jquant_v12.h jquant_v13.h
	$(CC) $(CFLAGS) jtq_stream_bench.c -o jtq_stream_bench $(LDFLAGS)

test: jquant
	./jquant selftest

streamtest: gguf2jtq2 jtq_stream_bench
	./jtq_stream_bench --selftest

bench: jquant
	./jquant bench

v7bench: jquant
	./jquant v7bench

v8bench: jquant
	./jquant v8bench

v9bench: jquant
	./jquant v9bench

v10bench: jquant
	./jquant v10bench

v11bench: jquant
	./jquant v11bench

v12bench: jquant
	./jquant v12bench

v13bench: jquant
	./jquant v13bench

clean:
	rm -f jquant gguf2jtq2 jtq2_export_bench jtq_stream_bench
