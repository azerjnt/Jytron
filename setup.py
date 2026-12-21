from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

from setuptools import setup
from setuptools.command.build_py import build_py as _build_py

try:
    from setuptools.command.develop import develop as _develop
except ImportError:
    _develop = None

ROOT = Path(__file__).resolve().parent
PACK_B = ROOT / "jytron-pack-b"
PKG_DIR = ROOT / "jytron_pkg"
CORE_MODULES = [
    "jytron.py",
    "jy_tr_ops.py",
    "jyc.py",
    "jyc2.py",
    "jyc2_tr.py",
    "jyasm.py",
    "jyyk.py",
    "jysha.py",
    "jybw.py",
    "jybw4.py",
]


def find_cc():
    # native/jytron.c uses POSIX.1-2008 headers (<unistd.h>, getline, clock_gettime).
    if os.name == "nt":
        return None
    env_cc = os.environ.get("CC")
    if env_cc and shutil.which(env_cc):
        base = os.path.basename(env_cc).lower()
        if base not in ("cl", "cl.exe"):
            return env_cc
    for c in ("cc", "gcc", "clang"):
        p = shutil.which(c)
        if p:
            return p
    return None


def prepare_core_and_native(build_lib_pkg: Path | None = None, compile_native: bool = True):
    # Stage core Python modules from jytron-pack-b/ (single source of truth)
    dst_core = (build_lib_pkg / "core") if build_lib_pkg else (PKG_DIR / "core")
    dst_core.mkdir(parents=True, exist_ok=True)
    init_f = dst_core / "__init__.py"
    if not init_f.exists():
        init_f.write_text("# Bundled Jytron core modules\n", encoding="utf-8")
    for mod in CORE_MODULES:
        src = PACK_B / mod
        if src.exists():
            shutil.copy2(src, dst_core / mod)

    if not compile_native or os.environ.get("JYTRON_PURE_PY") == "1":
        return False

    cc = find_cc()
    native_src = ROOT / "native" / "jytron.c"
    if not cc or not native_src.exists():
        print(
            "jytron: C compiler not found; installing pure-Python VM fallback "
            "(install gcc/clang and reinstall for standalone native C11 binary).",
            file=sys.stderr,
        )
        return False

    dst_bin_dir = (build_lib_pkg / "bin") if build_lib_pkg else (PKG_DIR / "bin")
    dst_bin_dir.mkdir(parents=True, exist_ok=True)
    exe_name = "jytron.exe" if os.name == "nt" else "jytron"
    out_exe = dst_bin_dir / exe_name
    cmd = [
        cc,
        "-O2",
        "-std=c11",
        "-Wall",
        "-Wextra",
        "-Wshadow",
        "-Wno-unused-parameter",
        "-o",
        str(out_exe),
        str(native_src),
        "-lm",
    ]
    print("jytron: building standalone native runtime:", " ".join(cmd), file=sys.stderr)
    res = subprocess.run(cmd, cwd=str(ROOT))
    if res.returncode != 0:
        print(
            "jytron: warning: native C11 build failed; falling back to pure-Python VM.",
            file=sys.stderr,
        )
        if out_exe.exists():
            out_exe.unlink()
        return False
    os.chmod(out_exe, 0o755)
    return True


class BuildPyWithNative(_build_py):
    def run(self):
        super().run()
        pkg_out = Path(self.build_lib) / "jytron_pkg"
        prepare_core_and_native(build_lib_pkg=pkg_out, compile_native=True)


cmdclass = {"build_py": BuildPyWithNative}
if _develop is not None:
    class DevelopWithNative(_develop):
        def run(self):
            prepare_core_and_native(build_lib_pkg=None, compile_native=True)
            super().run()
    cmdclass["develop"] = DevelopWithNative


# Mark wheel platform-specific only when a native binary is compiled (unless JYTRON_PURE_PY=1)
pure_py = os.environ.get("JYTRON_PURE_PY") == "1" or find_cc() is None

try:
    # setuptools >= 70.1 integrates bdist_wheel; fall back to wheel for older setuptools.
    from setuptools.command.bdist_wheel import bdist_wheel as _bdist_wheel
except ImportError:
    try:
        from wheel.bdist_wheel import bdist_wheel as _bdist_wheel
    except ImportError:
        _bdist_wheel = None

if _bdist_wheel is not None:
    class BdistWheel(_bdist_wheel):
        def finalize_options(self):
            super().finalize_options()
            if not pure_py:
                self.root_is_pure = False

        def get_tag(self):
            _, _, plat = super().get_tag()
            if not pure_py:
                # Allow CI (manylinux2014 / macosx) to set the PyPI-compatible platform tag.
                override = os.environ.get("JYTRON_WHEEL_PLAT", "").strip()
                if override:
                    plat = override
                # Native binary does not link libpython, so it works on any Python 3.x on this OS/arch.
                return "py3", "none", plat
            return "py3", "none", "any"

    cmdclass["bdist_wheel"] = BdistWheel

setup(
    packages=["jytron_pkg"],
    include_package_data=False,
    cmdclass=cmdclass,
)
