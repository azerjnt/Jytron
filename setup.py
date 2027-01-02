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
PKG_DIR = ROOT / "jytron_pkg"


def find_cc() -> str | None:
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


def _draw_box_bar(label: str, done: int, total: int, width: int = 20) -> None:
    pct = int(done * 100 / total) if total > 0 else 100
    is_tty = sys.stderr.isatty()
    cols = shutil.get_terminal_size((72, 24)).columns if is_tty else 80
    bar_w = width if cols >= 60 else 10
    lbl_w = 22 if cols >= 60 else 18
    lbl = label[:lbl_w]
    filled = int(pct * bar_w / 100)
    bar = ("█" * filled) + ("░" * (bar_w - filled))
    line = f"[jytron] {lbl:<{lbl_w}s} |{bar}| {pct:3d}%"
    if is_tty:
        end = "\n" if done >= total else ""
        sys.stderr.write(f"\r\x1b[2K{line}{end}")
    else:
        sys.stderr.write(f"{line}\n")
    sys.stderr.flush()


def build_native(build_lib_pkg: Path | None = None) -> Path:
    if os.name == "nt":
        raise SystemExit(
            "jytron 3.0.0 requires a POSIX C11 toolchain (Linux, macOS, Termux, or WSL). "
            "Native Windows support is not yet implemented."
        )
    cc = find_cc()
    if not cc:
        raise SystemExit(
            "jytron 3.0.0 requires a C11 compiler (cc/gcc/clang) to build the standalone runtime.\n"
            "  Termux:        pkg install clang\n"
            "  Debian/Ubuntu: sudo apt install gcc libc6-dev\n"
            "  macOS:         xcode-select --install\n"
            "Or install a prebuilt wheel with: pip install Jytron"
        )
    native_src = ROOT / "native" / "jytron.c"
    if not native_src.exists():
        raise SystemExit(f"jytron: missing native source file: {native_src}")

    dst_bin_dir = (build_lib_pkg / "bin") if build_lib_pkg else (PKG_DIR / "bin")
    dst_bin_dir.mkdir(parents=True, exist_ok=True)
    out_exe = dst_bin_dir / "jytron"
    dispatch_exe = dst_bin_dir / "jytronc"
    streaming_exe = dst_bin_dir / "jytron-jyt"
    gguf2jtq2_exe = dst_bin_dir / "gguf2jtq2"
    targets = [
        ("build jytron", [
            cc, "-O2", "-std=c11", "-Wall", "-Wextra", "-Wshadow",
            "-Wno-unused-parameter", "-o", str(out_exe), str(native_src),
            "-lm", "-pthread",
        ], out_exe),
        ("build jytronc", [
            cc, "-O2", "-std=c11", "-Wall", "-Wextra", "-Wshadow", "-Werror",
            "-o", str(dispatch_exe), str(ROOT / "native" / "jytronc_dispatch.c"),
        ], dispatch_exe),
        ("build jytron-jyt", [
            cc, "-O2", "-std=c11", "-Wall", "-Wextra", "-Wshadow", "-Werror",
            "-Wno-unused-function", "-I", str(ROOT / "native"), "-o",
            str(streaming_exe), str(ROOT / "jytron" / "jytron_jyt.c"),
        ], streaming_exe),
        ("build gguf2jtq2 (v9)", [
            cc, "-O3", "-std=gnu99", "-Wall", "-Wextra",
            "-Wno-unused-function", "-pthread", "-o",
            str(gguf2jtq2_exe), str(ROOT / "native" / "jquant" / "gguf2jtq2.c"),
            "-lm", "-pthread",
        ], gguf2jtq2_exe),
    ]
    total = len(targets) + 1
    for idx, (lbl, cmd, exe) in enumerate(targets, start=1):
        _draw_box_bar(lbl, idx - 1, total)
        res = subprocess.run(cmd, cwd=str(ROOT))
        if res.returncode != 0:
            if exe.exists():
                exe.unlink()
            raise SystemExit(f"\njytron: native C11 build failed on {lbl} (exit {res.returncode})")
        os.chmod(exe, 0o755)
    _draw_box_bar("native build done", total, total)
    return out_exe


def bundle_assets(dst_pkg: Path) -> None:
    for sub in ("lib", "examples", "selfhost/jytron"):
        src_dir = ROOT / sub
        if not src_dir.is_dir():
            continue
        dst_dir = dst_pkg / sub
        dst_dir.parent.mkdir(parents=True, exist_ok=True)
        if dst_dir.exists():
            shutil.rmtree(dst_dir)
        shutil.copytree(
            src_dir,
            dst_dir,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.elf", "*.o"),
        )


class BuildPyWithNative(_build_py):
    def run(self):
        super().run()
        pkg_out = Path(self.build_lib) / "jytron_pkg"
        build_native(build_lib_pkg=pkg_out)
        bundle_assets(pkg_out)


cmdclass = {"build_py": BuildPyWithNative}
if _develop is not None:
    class DevelopWithNative(_develop):
        def run(self):
            build_native(build_lib_pkg=None)
            bundle_assets(PKG_DIR)
            super().run()
    cmdclass["develop"] = DevelopWithNative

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
            self.root_is_pure = False

        def get_tag(self):
            _, _, plat = super().get_tag()
            override = os.environ.get("JYTRON_WHEEL_PLAT", "").strip()
            if override:
                plat = override
            # Standalone C11 binary does not link libpython, so it works on any Python 3.x on this OS/arch.
            return "py3", "none", plat

    cmdclass["bdist_wheel"] = BdistWheel

setup(
    packages=["jytron_pkg"],
    include_package_data=False,
    cmdclass=cmdclass,
)
