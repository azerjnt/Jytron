"""Jytron 1.0 native SIMD runtime loader (x86_64 AVX-512 VNNI / AVX2 / scalar C).

Lazily compiles `arac/jy_rt_x86.c` -> `sonuc/libjy_rt_x86.so` on first use when `gcc`
is available and no prebuilt `.so` is present. Zero external Python dependencies (ctypes only).
Set `JYTRON_NO_NATIVE=1` to force pure-Python VM execution for parity checks.
"""
from __future__ import annotations
import array
import ctypes
import os
import platform
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC_C = ROOT / "arac" / "jy_rt_x86.c"
SO_PATH = ROOT / "sonuc" / "libjy_rt_x86.so"

_LIB = None
_TRIED = False


def _load_lib():
    global _LIB, _TRIED
    if _TRIED:
        return _LIB
    _TRIED = True
    if os.environ.get("JYTRON_NO_NATIVE") == "1":
        return None
    if platform.machine() not in ("x86_64", "AMD64"):
        return None
    if not SO_PATH.exists() and SRC_C.exists() and shutil.which("gcc"):
        SO_PATH.parent.mkdir(exist_ok=True)
        try:
            subprocess.check_call(
                ["gcc", "-O3", "-pthread", "-shared", "-fPIC", "-std=c11", "-o", str(SO_PATH), str(SRC_C), "-lm"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except subprocess.CalledProcessError:
            return None
    if not SO_PATH.exists():
        return None
    try:
        lib = ctypes.CDLL(str(SO_PATH))
        lib.jy_rt_simd_level.restype = ctypes.c_int
        lib.jy_rt_simd_name.restype = ctypes.c_char_p
        u8p = ctypes.POINTER(ctypes.c_uint8)
        i8p = ctypes.POINTER(ctypes.c_int8)
        u16p = ctypes.POINTER(ctypes.c_uint16)
        i32p = ctypes.POINTER(ctypes.c_int32)
        fp = ctypes.POINTER(ctypes.c_float)
        lib.jy_rt_set_threads.argtypes = [ctypes.c_int]
        lib.jy_rt_set_threads.restype = ctypes.c_int
        lib.jy_rt_matvec.argtypes = [u8p, i8p, u16p, i32p, ctypes.c_int, ctypes.c_int, ctypes.c_int]
        lib.jy_rt_matvec.restype = ctypes.c_int
        lib.jy_rt_matvec_t.argtypes = [u8p, i8p, u16p, i32p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
        lib.jy_rt_matvec_t.restype = ctypes.c_int
        lib.jy_rt_matmul.argtypes = [u8p, i8p, u16p, i32p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
        lib.jy_rt_matmul.restype = ctypes.c_int
        lib.jy_rt_matmul_t.argtypes = [u8p, i8p, u16p, i32p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
        lib.jy_rt_matmul_t.restype = ctypes.c_int
        lib.jy_rt_smatvec.argtypes = [u8p, i8p, u16p, i32p, ctypes.c_int, ctypes.c_int, ctypes.c_int]
        lib.jy_rt_smatvec.restype = ctypes.c_int
        lib.jy_rt_smatvec_t.argtypes = [u8p, i8p, u16p, i32p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
        lib.jy_rt_smatvec_t.restype = ctypes.c_int
        lib.jy_rt_fp32_mv.argtypes = [fp, fp, fp, ctypes.c_int, ctypes.c_int]
        lib.jy_rt_fp32_mv.restype = ctypes.c_int
        lib.jy_rt_fp32_mv_t.argtypes = [fp, fp, fp, ctypes.c_int, ctypes.c_int, ctypes.c_int]
        lib.jy_rt_fp32_mv_t.restype = ctypes.c_int
        _LIB = lib
    except OSError:
        return None
    return _LIB


def available() -> bool:
    return _load_lib() is not None


def simd_name() -> str:
    lib = _load_lib()
    if lib is None:
        return "pure-python"
    return lib.jy_rt_simd_name().decode("ascii", "replace")


def _as_u8_ptr(buf, off=0):
    if isinstance(buf, bytearray):
        return ctypes.cast((ctypes.c_uint8 * (len(buf) - off)).from_buffer(buf, off), ctypes.POINTER(ctypes.c_uint8))
    if isinstance(buf, bytes):
        if off:
            buf = buf[off:]
        return ctypes.cast(ctypes.c_char_p(buf), ctypes.POINTER(ctypes.c_uint8))
    return ctypes.cast(buf, ctypes.POINTER(ctypes.c_uint8))


def _as_i8_ptr(x_seq, count, off=0):
    if isinstance(x_seq, array.array) and x_seq.typecode == "b":
        return ctypes.cast(x_seq.buffer_info()[0] + off, ctypes.POINTER(ctypes.c_int8))
    if isinstance(x_seq, bytearray):
        return ctypes.cast((ctypes.c_uint8 * (len(x_seq) - off)).from_buffer(x_seq, off), ctypes.POINTER(ctypes.c_int8))
    return (ctypes.c_int8 * count)(*x_seq[off:off + count])


def _as_u16_ptr(sc_seq, count, off=0):
    if isinstance(sc_seq, array.array) and sc_seq.typecode == "H":
        return ctypes.cast(sc_seq.buffer_info()[0] + off * 2, ctypes.POINTER(ctypes.c_uint16))
    if isinstance(sc_seq, bytearray):
        return ctypes.cast((ctypes.c_uint8 * (len(sc_seq) - off * 2)).from_buffer(sc_seq, off * 2), ctypes.POINTER(ctypes.c_uint16))
    return (ctypes.c_uint16 * count)(*(int(v) & 0xFFFF for v in sc_seq[off:off + count]))


def _call_with_out(fn, y_out, count, y_off=0):
    if isinstance(y_out, array.array) and y_out.typecode == "i":
        out_ptr = ctypes.cast(y_out.buffer_info()[0] + y_off * 4, ctypes.POINTER(ctypes.c_int32))
        return fn(out_ptr) == 0
    out = (ctypes.c_int32 * count)()
    if fn(out) != 0:
        return False
    y_out[y_off:y_off + count] = out
    return True


def set_threads(nthreads: int) -> int:
    lib = _load_lib()
    if lib is None:
        return 1
    return int(lib.jy_rt_set_threads(int(nthreads)))


def matvec4s(pw, x_seq, sc_seq, y_out, R: int, K: int, blk: int = 32,
             w_off: int = 0, x_off: int = 0, s_off: int = 0, y_off: int = 0,
             threads: int = 1) -> bool:
    lib = _load_lib()
    if lib is None:
        return False
    ns = R * (K // blk)
    wp = _as_u8_ptr(pw, w_off)
    xp = _as_i8_ptr(x_seq, K, x_off)
    sp = _as_u16_ptr(sc_seq, ns, s_off)
    return _call_with_out(lambda out: lib.jy_rt_matvec_t(wp, xp, sp, out, R, K, blk, int(threads)), y_out, R, y_off)


def matmul4s(pw, X_seq, sc_seq, Y_out, R: int, K: int, B: int, blk: int = 32,
             threads: int = 1) -> bool:
    lib = _load_lib()
    if lib is None:
        return False
    ns = R * (K // blk)
    wp = _as_u8_ptr(pw)
    xp = _as_i8_ptr(X_seq, B * K)
    sp = _as_u16_ptr(sc_seq, ns)
    return _call_with_out(lambda out: lib.jy_rt_matmul_t(wp, xp, sp, out, R, K, B, blk, int(threads)), Y_out, B * R, 0)


def smatvec4s(pw, x_seq, sc_seq, y_out, R: int, K: int, blk: int = 32,
              threads: int = 1) -> bool:
    lib = _load_lib()
    if lib is None:
        return False
    ns = K * (R // blk)
    wp = _as_u8_ptr(pw)
    xp = _as_i8_ptr(x_seq, K)
    sp = _as_u16_ptr(sc_seq, ns)
    return _call_with_out(lambda out: lib.jy_rt_smatvec_t(wp, xp, sp, out, R, K, blk, int(threads)), y_out, R, 0)
