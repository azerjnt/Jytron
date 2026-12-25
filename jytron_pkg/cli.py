"""CLI launchers for the bundled native Jytron runtime and unified dispatcher."""
from __future__ import annotations

import os
import sys

from . import native_binary_path


def _exec_native(argv0: str) -> None:
    exe = native_binary_path(argv0)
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
    # Keep the executable path in argv[0].  The unified dispatcher uses it to
    # locate its sibling binaries inside this package, rather than relying on
    # the caller's PATH.
    os.execv(str(exe), [str(exe)] + sys.argv[1:])


def main_jytron() -> None:
    _exec_native("jytron")


def main_jytronc() -> None:
    _exec_native("jytronc")
