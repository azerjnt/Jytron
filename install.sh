#!/bin/sh
# Jytron v20 Unified Standalone Installer (ZERO Python required)
# Builds and installs:
#   - jytron      : legacy Jytron (.jy) C11 runtime + VM + embedded AOT compiler
#   - jytron-jyt  : unified Jytron v20 streaming W^X compiler (.jyt; .ktp legacy alias)
#   - jytronc     : unified dispatcher (.jyt/.ktp -> jytron-jyt, .jy -> jytron)
#   - jytron-fmt, jytron-lsp, jytron-pkg : companion zero-libc C11 tools (core 2.2.0)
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

TOTAL_STEPS=10
CUR_STEP=0
draw_bar() {
  label="$1"
  done_n="$2"
  total_n="$3"
  pct=$(( done_n * 100 / total_n ))
  cols=72
  if [ -t 2 ]; then
    if [ -n "${COLUMNS:-}" ] && [ "$COLUMNS" -gt 0 ] 2>/dev/null; then
      cols="$COLUMNS"
    elif command -v tput >/dev/null 2>&1; then
      tc="$(tput cols 2>/dev/null || echo 72)"
      if [ "$tc" -gt 0 ] 2>/dev/null; then cols="$tc"; fi
    fi
  fi
  bar_w=20
  lbl_w=22
  if [ "$cols" -lt 60 ]; then bar_w=10; lbl_w=18; fi
  filled=$(( pct * bar_w / 100 ))
  bar=""
  i=0
  while [ "$i" -lt "$bar_w" ]; do
    if [ "$i" -lt "$filled" ]; then bar="${bar}█"; else bar="${bar}░"; fi
    i=$(( i + 1 ))
  done
  if [ -t 2 ]; then
    printf "\r\033[2K[jytron] %-${lbl_w}s |%s| %3d%%" "$label" "$bar" "$pct" >&2
    if [ "$done_n" -ge "$total_n" ]; then printf "\n" >&2; fi
  else
    printf "[jytron] %-${lbl_w}s |%s| %3d%%\n" "$label" "$bar" "$pct" >&2
  fi
}

# 1. Legacy .jy runtime/compiler (preserved unchanged for backwards compatibility)
CUR_STEP=$(( CUR_STEP + 1 )); draw_bar "build jytron" "$CUR_STEP" "$TOTAL_STEPS"
"$CC" -O2 -std=c11 -Wall -Wextra -Wshadow -Wno-unused-parameter \
  -o "$BINDIR/jytron" "$HERE/native/jytron.c" -lm -pthread
chmod 755 "$BINDIR/jytron"

# 2. Unified v20 streaming compiler (default-OFF file/net, -> ekran, v19 SDOT)
CUR_STEP=$(( CUR_STEP + 1 )); draw_bar "build jytron-jyt" "$CUR_STEP" "$TOTAL_STEPS"
"$CC" -O2 -std=c11 -Wall -Wextra -Wshadow -Werror -Wno-unused-function \
  -I"$HERE/native" -o "$BINDIR/jytron-jyt" "$HERE/jytron/jytron_jyt.c"
chmod 755 "$BINDIR/jytron-jyt"

# 3. Unified jytronc dispatcher (.jyt -> jytron-jyt, .jy -> jytron)
CUR_STEP=$(( CUR_STEP + 1 )); draw_bar "build jytronc" "$CUR_STEP" "$TOTAL_STEPS"
"$CC" -O2 -std=c11 -Wall -Wextra -Wshadow -Werror \
  -o "$BINDIR/jytronc" "$HERE/native/jytronc_dispatch.c"
chmod 755 "$BINDIR/jytronc"

# 4. Companion zero-libc tools (fmt, lsp, pkg)
for tool in fmt lsp pkg; do
  CUR_STEP=$(( CUR_STEP + 1 )); draw_bar "build jytron-$tool" "$CUR_STEP" "$TOTAL_STEPS"
  "$CC" -O2 -std=c11 -Wall -Wextra -Wshadow -Werror -Wno-unused-function \
    -I"$HERE/native" -o "$BINDIR/jytron-$tool" "$HERE/jytron/jytron_${tool}.c"
  chmod 755 "$BINDIR/jytron-$tool"
done

# 4b. JTQ v9 converter (auto-invoked by `jytron run/ask` for device-aware JTQ2/4/8/16 conversion)
CUR_STEP=$(( CUR_STEP + 1 )); draw_bar "build gguf2jtq2 (v9)" "$CUR_STEP" "$TOTAL_STEPS"
"$CC" -O3 -std=gnu99 -Wall -Wextra -Werror -Wno-unused-function -pthread \
  -o "$BINDIR/gguf2jtq2" "$HERE/native/jquant/gguf2jtq2.c" -lm -pthread
chmod 755 "$BINDIR/gguf2jtq2"

# 5. Built-in LLM engine sources (so `jytron run/ask` works from any directory)
CUR_STEP=$(( CUR_STEP + 1 )); draw_bar "install stdlib" "$CUR_STEP" "$TOTAL_STEPS"
SHAREDIR="${SHAREDIR:-$PREFIX/share/jytron}"
mkdir -p "$SHAREDIR/examples" "$SHAREDIR/lib"
cp -f "$HERE/examples/jytron_llm.jy" "$SHAREDIR/examples/"
cp -f "$HERE/lib/"*.jy "$SHAREDIR/lib/"

CUR_STEP=$(( CUR_STEP + 1 )); draw_bar "verify runtime" "$CUR_STEP" "$TOTAL_STEPS"
"$BINDIR/jytron" --version
"$BINDIR/jytronc" --version
RES="$("$BINDIR/jytron" -c 'print(40 + 2)')"
if [ "$RES" != "42" ]; then
  echo "ERROR: legacy .jy self-test failed (expected 42, got '$RES')" >&2
  exit 1
fi

CUR_STEP=$(( CUR_STEP + 1 )); draw_bar "verify arm64 elf" "$CUR_STEP" "$TOTAL_STEPS"
TMPD="$(mktemp -d "${TMPDIR:-/tmp}/jyt_smoke.XXXXXX")"
trap 'rm -rf "$TMPD"' EXIT HUP INT TERM
TMPJ="$TMPD/smoke.jyt"
cat > "$TMPJ" <<'EOF'
[cap: ekran 32B]
"jytron-v20-ok\n" -> ekran
EOF
TMPE="$TMPD/smoke.elf"
"$BINDIR/jytronc" "$TMPJ" -o "$TMPE" --target arm64
[ -s "$TMPE" ] || { echo "ERROR: .jyt arm64 compile failed" >&2; exit 1; }
draw_bar "install complete" "$TOTAL_STEPS" "$TOTAL_STEPS"
echo "Self-tests OK: jytron(42), jytronc AArch64 ($(wc -c < "$TMPE") B ELF64)"

case ":${PATH}:" in
  *":$BINDIR:"*) echo "Ready! Run 'jytronc file.jyt -o out' or 'jytronc file.jy -o out'." ;;
  *) echo "Note: '$BINDIR' is not in PATH. Add it with:"
     echo "  export PATH=\"$BINDIR:\$PATH\"" ;;
esac
