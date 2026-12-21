"""Jytron package wrapper around the standalone C11 runtime and ARM64 ELF compiler."""
from __future__ import annotations

import os
from pathlib import Path

__version__ = "1.0.0"

PKG_ROOT = Path(__file__).resolve().parent


def native_binary_path() -> Path | None:
    exe = PKG_ROOT / "bin" / ("jytron.exe" if os.name == "nt" else "jytron")
    if exe.is_file() and os.access(exe, os.X_OK):
        return exe
    return None


def core_dir() -> Path:
    bundled = PKG_ROOT / "core"
    if (bundled / "jytron.py").is_file():
        return bundled
    repo_core = PKG_ROOT.parent / "jytron-pack-b"
    if (repo_core / "jytron.py").is_file():
        return repo_core
    return bundled
