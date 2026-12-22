#!/bin/sh
# Jytron 2.0 Standalone Installer (ZERO Python required)
# Builds the native C11 `jytron` runtime/VM + embedded `jytronc` ARM64 ELF64
# compiler and installs both into $BINDIR (default: ~/.local/bin).
set -eu

HERE="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
PREFIX="${PREFIX:-$HOME/.local}"
BINDIR="${BINDIR:-$PREFIX/bin}"

echo "=== Jytron 2.0 Standalone Install (Zero Python) ==="
CC="${CC:-}"
if [ -z "$CC" ]; then
  if command -v cc >/dev/null 2>&1; then CC=cc
  elif command -v gcc >/dev/null 2>&1; then CC=gcc
  elif command -v clang >/dev/null 2>&1; then CC=clang
  else
    echo "ERROR: no C compiler found (cc/gcc/clang)." >&2
    echo "Termux:        pkg install clang" >&2
    echo "Debian/Ubuntu: sudo apt install gcc libc6-dev" >&2
    echo "macOS:         xcode-select --install" >&2
    exit 1
  fi
fi

echo "Compiler: $CC | Target: $BINDIR/jytron (+ jytronc symlink)"
mkdir -p "$BINDIR"
"$CC" -O2 -std=c11 -Wall -Wextra -Wshadow -Wno-unused-parameter \
  -o "$BINDIR/jytron" "$HERE/native/jytron.c" -lm -pthread
chmod 755 "$BINDIR/jytron"
ln -sf jytron "$BINDIR/jytronc"

echo "Verifying:"
"$BINDIR/jytron" --version
"$BINDIR/jytronc" --version
RES="$("$BINDIR/jytron" -c 'print(40 + 2)')"
if [ "$RES" != "42" ]; then
  echo "ERROR: self-test failed (expected 42, got '$RES')" >&2
  exit 1
fi
echo "Self-test: OK (40 + 2 = $RES)"

case ":${PATH}:" in
  *":$BINDIR:"*) echo "Ready! Run 'jytron' for the REPL or 'jytronc file.jy -o out' to compile." ;;
  *) echo "Note: '$BINDIR' is not in PATH. Add it with:"
     echo "  export PATH=\"$BINDIR:\$PATH\"" ;;
esac
