CC ?= cc
CFLAGS ?= -O2 -std=c11 -Wall -Wextra -Wshadow -Wno-unused-parameter
LDFLAGS ?= -lm -pthread
PREFIX ?= $(HOME)/.local
BINDIR ?= $(PREFIX)/bin

SHAREDIR ?= $(PREFIX)/share/jytron

.PHONY: all install uninstall clean test

all: jytron jytronc

jytron: jytron.c jytronc.h jyasm.h sha256.h jytron_models.h
	$(CC) $(CFLAGS) -o $@ jytron.c $(LDFLAGS)

jytronc: jytron
	ln -sf jytron jytronc

install: jytron
	install -d "$(DESTDIR)$(BINDIR)" "$(DESTDIR)$(SHAREDIR)/examples" "$(DESTDIR)$(SHAREDIR)/lib"
	install -m 755 jytron "$(DESTDIR)$(BINDIR)/jytron"
	ln -sf jytron "$(DESTDIR)$(BINDIR)/jytronc"
	install -m 644 ../examples/jytron_llm.jy "$(DESTDIR)$(SHAREDIR)/examples/jytron_llm.jy"
	install -m 644 ../lib/*.jy "$(DESTDIR)$(SHAREDIR)/lib/"

uninstall:
	rm -f "$(DESTDIR)$(BINDIR)/jytron" "$(DESTDIR)$(BINDIR)/jytronc"

test: jytron jytronc
	./jytron --version
	./jytronc --version
	./jytron -c 'print(40 + 2)'

clean:
	rm -f jytron jytronc
