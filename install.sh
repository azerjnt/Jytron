#!/bin/sh
# Jytron v20 Unified Standalone Installer (ZERO Python required)
# Builds and installs:
#   - jytron      : legacy Jytron (.jy) C11 runtime + VM + embedded AOT compiler
#   - jytron-jyt  : unified Jytron v20 (.jyt / .ktp) streaming W^X compiler
#   - jytronc     : unified dispatcher (.jyt/.ktp -> jytron-jyt, .jy -> jytron)
#   - kutupc      : compatibility symlink -> jytron-jyt
#   - kutup-fmt, kutup-lsp, kutup-pkg : companion zero-libc C11 tools (core 2.2.0)
set -eu

HERE="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
PREFIX="${PREFIX:-$HOME/.local}"
BINDIR="${BINDIR:-$PREFIX/bin}"

echo "=== Jytron v20 Unified Standalone Install (Zero Python) ==="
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

echo "Compiler: $CC | Target: $BINDIR"
mkdir -p "$BINDIR"

# 1. Legacy .jy runtime/compiler (preserved unchanged for backwards compatibility)
"$CC" -O2 -std=c11 -Wall -Wextra -Wshadow -Wno-unused-parameter \
  -o "$BINDIR/jytron" "$HERE/native/jytron.c" -lm -pthread
chmod 755 "$BINDIR/jytron"

# 2. Unified v20 .jyt/.ktp streaming compiler (default-OFF file/net, -> ekran, v19 SDOT)
"$CC" -O2 -std=c11 -Wall -Wextra -Wshadow -Werror -Wno-unused-function \
  -I"$HERE/native" -o "$BINDIR/jytron-jyt" "$HERE/kutup/kutupc.c"
chmod 755 "$BINDIR/jytron-jyt"
ln -sf jytron-jyt "$BINDIR/kutupc"

# 3. Unified jytronc dispatcher (.jyt -> jytron-jyt, .jy -> jytron)
"$CC" -O2 -std=c11 -Wall -Wextra -Wshadow -Werror \
  -o "$BINDIR/jytronc" "$HERE/native/jytronc_dispatch.c"
chmod 755 "$BINDIR/jytronc"

# 4. Companion zero-libc tools (fmt, lsp, pkg)
for tool in fmt lsp pkg; do
  "$CC" -O2 -std=c11 -Wall -Wextra -Wshadow -Werror -Wno-unused-function \
    -I"$HERE/native" -o "$BINDIR/kutup-$tool" "$HERE/kutup/kutup_${tool}.c"
  chmod 755 "$BINDIR/kutup-$tool"
done

# 5. Built-in LLM engine sources (so `jytron run/ask` works from any directory)
SHAREDIR="${SHAREDIR:-$PREFIX/share/jytron}"
mkdir -p "$SHAREDIR/examples" "$SHAREDIR/lib"
cp -f "$HERE/examples/jytron_llm.jy" "$SHAREDIR/examples/"
cp -f "$HERE/lib/"*.jy "$SHAREDIR/lib/"

echo "Verifying (no Python invoked):"
"$BINDIR/jytron" --version
"$BINDIR/jytronc" --version
RES="$("$BINDIR/jytron" -c 'print(40 + 2)')"
if [ "$RES" != "42" ]; then
  echo "ERROR: legacy .jy self-test failed (expected 42, got '$RES')" >&2
  exit 1
fi
echo "Legacy .jy self-test: OK (40 + 2 = $RES)"

TMPJ="$(mktemp "${TMPDIR:-/tmp}/jyt_smoke.XXXXXX")"
cat > "$TMPJ" <<'EOF'
[cap: ekran 32B]
"jytron-v20-ok\n" -> ekran
EOF
TMPE="${TMPJ}.elf"
"$BINDIR/jytronc" "$TMPJ" -o "$TMPE" --target arm64
[ -s "$TMPE" ] || { echo "ERROR: .jyt arm64 compile failed" >&2; exit 1; }
echo "Unified .jyt AArch64 compile self-test: OK ($(wc -c < "$TMPE") B ELF64)"

case ":${PATH}:" in
  *":$BINDIR:"*) echo "Ready! Run 'jytronc file.jyt -o out' or 'jytronc file.jy -o out'." ;;
  *) echo "Note: '$BINDIR' is not in PATH. Add it with:"
     echo "  export PATH=\"$BINDIR:\$PATH\"" ;;
esac
