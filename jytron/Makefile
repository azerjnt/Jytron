CC ?= cc
CFLAGS ?= -O2 -std=c11 -Wall -Wextra -Wshadow -Werror -Wno-unused-function -I../native
PREFIX ?= $(HOME)/.local
BINDIR ?= $(PREFIX)/bin

.PHONY: all clean test asan tools

all: jytron-jyt tools

tools: jytron-fmt jytron-pkg jytron-lsp jytron-wayland

jytron-jyt: jytron_jyt.c jytron_types.h jytron_seccomp.h jytron_x64_asm.h jytron_x64.h jytron_assets.h jytron_wasm.h jytron_wgsl.h jytron_arm64_ext.h jytron_targets_extra.h ../native/jyasm.h ../native/sha256.h
	$(CC) $(CFLAGS) -o $@ jytron_jyt.c

jytron-fmt: jytron_fmt.c
	$(CC) $(CFLAGS) -o $@ jytron_fmt.c

jytron-pkg: jytron_pkg.c ../native/sha256.h
	$(CC) $(CFLAGS) -o $@ jytron_pkg.c

jytron-lsp: jytron_lsp.c
	$(CC) $(CFLAGS) -o $@ jytron_lsp.c

jytron-wayland: jytron_wayland.c
	$(CC) $(CFLAGS) -o $@ jytron_wayland.c

asan: jytron_jyt.c jytron_types.h jytron_seccomp.h jytron_x64_asm.h jytron_x64.h jytron_assets.h jytron_wasm.h jytron_wgsl.h jytron_arm64_ext.h jytron_targets_extra.h ../native/jyasm.h ../native/sha256.h
	$(CC) -O1 -g -std=c11 -Wall -Wextra -Wshadow -Werror -Wno-unused-function -fsanitize=address,undefined -fno-omit-frame-pointer -I../native -o jytron-jyt-asan jytron_jyt.c

test: all
	./jytron-jyt --version
	./jytron-fmt --version
	./jytron-pkg --version
	./jytron-lsp --version
	./jytron-jyt --seal examples/hello.ktp

clean:
	rm -f jytron-jyt jytron-jyt-asan jytron-fmt jytron-pkg jytron-lsp jytron-wayland
