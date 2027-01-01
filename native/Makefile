CC ?= cc
CFLAGS ?= -O2 -std=c11 -Wall -Wextra -Wshadow -Wno-unused-parameter
LDFLAGS ?= -lm -pthread
PREFIX ?= $(HOME)/.local
BINDIR ?= $(PREFIX)/bin
SHAREDIR ?= $(PREFIX)/share/jytron

.PHONY: all install uninstall clean test

all: jytron jytronc jytron-jyt gguf2jtq2

jytron: jytron.c jytronc.h jyasm.h sha256.h sha256_x86.h jytron_models.h jy_progress.h jquant/jquant_v9.h jquant/jquant_v9_simd.h jquant/jquant_v10.h jquant/jquant_v10_simd.h jquant/jquant_v11.h jquant/jquant_v11_simd.h jquant/jquant_v12.h jquant/jquant_v13.h
	$(CC) $(CFLAGS) -o $@ jytron.c $(LDFLAGS)

# jytronc is the unified frontend, not a symlink to the legacy .jy compiler.
jytronc: jytronc_dispatch.c
	$(CC) -O2 -std=c11 -Wall -Wextra -Wshadow -Werror -o $@ jytronc_dispatch.c

jytron-jyt: ../jytron/jytron_jyt.c ../jytron/jytron_types.h ../jytron/jytron_seccomp.h ../jytron/jytron_x64_asm.h ../jytron/jytron_x64.h ../jytron/jytron_assets.h ../jytron/jytron_wasm.h ../jytron/jytron_wgsl.h ../jytron/jytron_arm64_ext.h ../jytron/jytron_targets_extra.h jyasm.h sha256.h
	$(CC) -O2 -std=c11 -Wall -Wextra -Wshadow -Werror -Wno-unused-function -I. -o $@ ../jytron/jytron_jyt.c

gguf2jtq2: jquant/gguf2jtq2.c jquant/jquant.h jquant/jquant_fast_tiers.h jquant/jquant_vq2d.h jquant/jquant_jtq3_zidx.h jquant/jquant_v8_simd.h jquant/jquant_v9.h jquant/jquant_v9_simd.h jquant/jquant_v10.h jquant/jquant_v10_simd.h jquant/jquant_v11.h jquant/jquant_v11_simd.h jquant/jquant_v12.h jquant/jquant_v13.h jy_progress.h
	$(CC) -O3 -std=gnu99 -Wall -Wextra -Werror -Wno-unused-function -pthread -o $@ jquant/gguf2jtq2.c -lm -pthread

install: all
	install -d "$(DESTDIR)$(BINDIR)" "$(DESTDIR)$(SHAREDIR)/examples" "$(DESTDIR)$(SHAREDIR)/lib"
	install -m 755 jytron "$(DESTDIR)$(BINDIR)/jytron"
	install -m 755 jytronc "$(DESTDIR)$(BINDIR)/jytronc"
	install -m 755 jytron-jyt "$(DESTDIR)$(BINDIR)/jytron-jyt"
	install -m 755 gguf2jtq2 "$(DESTDIR)$(BINDIR)/gguf2jtq2"
	install -m 644 ../examples/jytron_llm.jy "$(DESTDIR)$(SHAREDIR)/examples/jytron_llm.jy"
	install -m 644 ../lib/*.jy "$(DESTDIR)$(SHAREDIR)/lib/"

uninstall:
	rm -f "$(DESTDIR)$(BINDIR)/jytron" "$(DESTDIR)$(BINDIR)/jytronc" "$(DESTDIR)$(BINDIR)/jytron-jyt" "$(DESTDIR)$(BINDIR)/gguf2jtq2"

test: all
	./jytron --version
	./jytronc --version
	./jytron-jyt --version
	./jytron -c 'print(40 + 2)'

clean:
	rm -f jytron jytronc jytron-jyt
