"""Thin launcher package for the standalone pure-C11 Jytron binary (zero Python runtime)."""
from __future__ import annotations

import os
from pathlib import Path

__version__ = "2.2.7"

PKG_ROOT = Path(__file__).resolve().parent


def native_binary_path() -> Path | None:
    exe = PKG_ROOT / "bin" / ("jytron.exe" if os.name == "nt" else "jytron")
    if exe.is_file() and os.access(exe, os.X_OK):
        return exe
    return None
