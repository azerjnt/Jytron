CC ?= cc
CFLAGS ?= -O2 -std=c11 -Wall -Wextra -Wshadow -Wno-unused-parameter
LDFLAGS ?= -lm
PREFIX ?= $(HOME)/.local
BINDIR ?= $(PREFIX)/bin

.PHONY: all install uninstall clean test

all: jytron

jytron: jytron.c sha256.h
	$(CC) $(CFLAGS) -o $@ jytron.c $(LDFLAGS)

install: jytron
	install -d "$(DESTDIR)$(BINDIR)"
	install -m 755 jytron "$(DESTDIR)$(BINDIR)/jytron"

uninstall:
	rm -f "$(DESTDIR)$(BINDIR)/jytron"

test: jytron
	./jytron --version
	./jytron -c 'yaz(40 + 2)'

clean:
	rm -f jytron
