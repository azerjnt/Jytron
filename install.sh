#!/bin/sh
# Jytron Standalone Installer (ZERO Python required!)
# Builds the native C11 `jytron` runtime/VM and installs it into $PREFIX/bin.
set -eu

HERE="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
PREFIX="${PREFIX:-$HOME/.local}"
BINDIR="${BINDIR:-$PREFIX/bin}"

echo "=== Jytron Bagimsiz Kurulum (Python gerektirmez) ==="
CC="${CC:-}"
if [ -z "$CC" ]; then
  if command -v cc >/dev/null 2>&1; then CC=cc
  elif command -v gcc >/dev/null 2>&1; then CC=gcc
  elif command -v clang >/dev/null 2>&1; then CC=clang
  else
    echo "HATA: C derleyicisi bulunamadi (cc/gcc/clang)." >&2
    echo "Termux icin: pkg install clang" >&2
    echo "Debian/Ubuntu icin: sudo apt install gcc libc6-dev" >&2
    echo "Alternatif (Python ile): pip install ." >&2
    exit 1
  fi
fi

echo "Derleyici: $CC | Hedef: $BINDIR/jytron"
mkdir -p "$BINDIR"
"$CC" -O2 -std=c11 -Wall -Wextra -Wshadow -Wno-unused-parameter \
  -o "$BINDIR/jytron" "$HERE/native/jytron.c" -lm
chmod 755 "$BINDIR/jytron"

echo "Dogrulaniyor:"
"$BINDIR/jytron" --version
RES="$("$BINDIR/jytron" -c 'yaz(40 + 2)')"
if [ "$RES" != "42" ]; then
  echo "HATA: oz-test basarisiz (beklenen 42, alinan '$RES')" >&2
  exit 1
fi
echo "Oz-test: OK (40 + 2 = $RES)"

case ":${PATH}:" in
  *":$BINDIR:"*) echo "Hazir! Terminale 'jytron' yazarak baslayabilirsin." ;;
  *) echo "Not: '$BINDIR' PATH icinde degil. Eklemek icin:"
     echo "  export PATH=\"$BINDIR:\$PATH\"" ;;
esac
