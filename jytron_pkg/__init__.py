"""Thin launchers for the bundled native Jytron toolchain (zero Python runtime)."""
from __future__ import annotations

import os
from pathlib import Path

__version__ = "2.7.6"

PKG_ROOT = Path(__file__).resolve().parent


def native_binary_path(name: str = "jytron") -> Path | None:
    exe = PKG_ROOT / "bin" / (f"{name}.exe" if os.name == "nt" else name)
    if exe.is_file() and os.access(exe, os.X_OK):
        return exe
    return None
