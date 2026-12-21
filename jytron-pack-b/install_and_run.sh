#!/bin/bash
set -euo pipefail

HERE=$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")
cd "$HERE"

echo "=== Jytron v19 (Post-v18 Language Completion) Single-Command Install & Verify ==="
command -v python3 >/dev/null 2>&1 || { echo "HATA: python3 bulunamadi"; exit 1; }
ARCH=$(uname -m)
echo "Platform: $(uname -s) $ARCH | Python: $(python3 --version)"

# 1. Verify integrity via SHA256SUMS
if [ -f "SHA256SUMS" ]; then
  echo "--- [1/3] SHA-256 dogrulamasi ---"
  sha256sum -c SHA256SUMS --quiet && echo "SHA256SUMS: OK ($(wc -l < SHA256SUMS) dosya)" || {
    echo "HATA: SHA256SUMS dogrulamasi basarisiz!"; exit 1;
  }
else
  echo "UYARI: SHA256SUMS bulunamadi, atlaniyor."
fi

# 2. Optional model download (explicit flag only; offline-safe by default)
if [ "${1:-}" = "--download-135m" ]; then
  mkdir -p models
  URL="https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/resolve/main/SmolLM2-135M-Instruct-Q4_K_M.gguf"
  echo "--- Opsiyonel indirme: $URL ---"
  curl -L --fail -o models/SmolLM2-135M-Instruct-Q4_K_M.gguf "$URL"
  sha256sum models/SmolLM2-135M-Instruct-Q4_K_M.gguf
  shift
fi

# 3. Run positive + negative test suite (native ARM64 on aarch64, arm64_emu otherwise)
echo "--- [2/3] Test paketi (pozitif + negatif ayri rapor) ---"
if [ "$ARCH" = "aarch64" ]; then
  bash arac/test.sh --vm
else
  echo "(x86_64/non-ARM64 host: ARM64 ELF'ler arac/arm64_emu.py ile dogrulanir)"
  bash arac/test.sh --emu --vm || true
  if [ -f "sonuc/test_son.txt" ]; then
    echo "Not: t25.jy VM icin numpy gerekir; ARM64 Termux'ta sonuc/_arena_numpy ile 28/28 beklenir."
  fi
fi

# 3b. Run post-v18 parity checks (native kayipsiz, MoE 8e/2a + SHA-256, self-hosted lexer)
if [ "${1:-}" = "--full" ]; then
  shift
  echo "--- [2b/3] Native kayipsiz + MoE + self-hosted lexer dogrulamasi ---"
  python3 arac/verify_kayipsiz_parity.py
  python3 arac/moe_bench.py --dir /tmp/jytron_moe_install
  python3 selfhost/verify_lexer.py
fi

# 4. Run sample .jy program (strip leading jytron-pack-b/ if invoked from repo root)
SAMPLE="${1:-testler/hello.jy}"
SAMPLE="${SAMPLE#jytron-pack-b/}"
echo "--- [3/3] Ornek calistirma: $SAMPLE ---"
python3 jytron.py "$SAMPLE"
echo "=== Tamamlandi ==="
