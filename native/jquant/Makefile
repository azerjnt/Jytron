CC ?= gcc
CFLAGS ?= -O3 -std=gnu99 -Wall -Wextra -Wno-unused-function -pthread
LDFLAGS ?= -lm -pthread

all: jquant gguf2jtq2 jtq2_export_bench

jquant: jquant_cli.c jquant.h jquant_vq2d.h jquant_fast_tiers.h
	$(CC) $(CFLAGS) jquant_cli.c -o jquant $(LDFLAGS)

gguf2jtq2: gguf2jtq2.c jquant.h jquant_vq2d.h jquant_fast_tiers.h
	$(CC) $(CFLAGS) gguf2jtq2.c -o gguf2jtq2 $(LDFLAGS)

jtq2_export_bench: jtq2_export_bench.c jquant.h jquant_vq2d.h jquant_fast_tiers.h
	$(CC) $(CFLAGS) jtq2_export_bench.c -o jtq2_export_bench $(LDFLAGS)

test: jquant
	./jquant selftest

bench: jquant
	./jquant bench

clean:
	rm -f jquant gguf2jtq2 jtq2_export_bench
