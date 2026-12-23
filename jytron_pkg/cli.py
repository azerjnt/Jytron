"""CLI launchers for the standalone native C11 `jytron` and `jytronc` binary."""
from __future__ import annotations

import os
import sys

from . import native_binary_path


def _exec_native(argv0: str) -> None:
    exe = native_binary_path()
    if exe is None:
        print(
            "jytron: standalone native binary is missing. "
            "Reinstall with a C11 compiler (pip install --force-reinstall Jytron) "
            "or run ./install.sh.",
            file=sys.stderr,
        )
        raise SystemExit(1)
    # Let the native binary locate bundled lib/ and examples/ next to bin/jytron.
    os.environ.setdefault("JYTRON_HOME", str(exe.parent.parent))
    # Replace the Python process completely with the standalone native C11 binary.
    os.execv(str(exe), [argv0] + sys.argv[1:])


def main_jytron() -> None:
    _exec_native("jytron")


def main_jytronc() -> None:
    _exec_native("jytronc")
