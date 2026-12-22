CC ?= cc
CFLAGS ?= -O2 -std=c11 -Wall -Wextra -Wshadow -Werror -Wno-unused-function -I../native
PREFIX ?= $(HOME)/.local
BINDIR ?= $(PREFIX)/bin

.PHONY: all clean test asan tools

all: kutupc tools

tools: kutup-fmt kutup-pkg kutup-lsp kutup-wayland

kutupc: kutupc.c kutup_types.h kutup_seccomp.h kutup_x64_asm.h kutup_x64.h kutup_assets.h kutup_wasm.h kutup_wgsl.h kutup_arm64_ext.h kutup_targets_extra.h ../native/jyasm.h ../native/sha256.h
	$(CC) $(CFLAGS) -o $@ kutupc.c

kutup-fmt: kutup_fmt.c
	$(CC) $(CFLAGS) -o $@ kutup_fmt.c

kutup-pkg: kutup_pkg.c ../native/sha256.h
	$(CC) $(CFLAGS) -o $@ kutup_pkg.c

kutup-lsp: kutup_lsp.c
	$(CC) $(CFLAGS) -o $@ kutup_lsp.c

kutup-wayland: kutup_wayland.c
	$(CC) $(CFLAGS) -o $@ kutup_wayland.c

asan: kutupc.c kutup_types.h kutup_seccomp.h kutup_x64_asm.h kutup_x64.h kutup_assets.h kutup_wasm.h kutup_wgsl.h kutup_arm64_ext.h kutup_targets_extra.h ../native/jyasm.h ../native/sha256.h
	$(CC) -O1 -g -std=c11 -Wall -Wextra -Wshadow -Werror -Wno-unused-function -fsanitize=address,undefined -fno-omit-frame-pointer -I../native -o kutupc_asan kutupc.c

test: all
	./kutupc --version
	./kutup-fmt --version
	./kutup-pkg --version
	./kutup-lsp --version
	./kutupc --seal examples/hello.ktp

clean:
	rm -f kutupc kutupc_asan kutup-fmt kutup-pkg kutup-lsp kutup-wayland
