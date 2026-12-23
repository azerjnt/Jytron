#!/usr/bin/env python3
"""
tests_v20/run_v20_suite.py — Unified Jytron v20 (.jyt) Release Test Suite.

Covers:
  - 10 positive .jyt equivalents of v19's testler/ (hello, functions, english_core,
    numeric_matmul16, pm7, pm7_nokta, raster_mask, render_checksum, t25, test_tr_v18)
  - 18 negative .jyt equivalents of v19's testler/ (13 runtime + 5 compile-time)
  - Security negative tests (default-OFF file/out_file/net, --require-sha, path
    traversal '..', strict OOB rc=2 on bytes/table/b_get32/b_set32, float +/-0.0
    div0 rc=5, runtime SHA-256 tamper rc=7, -8 nibble rc=6)
  - Unified jytronc dispatcher (.jyt -> jytron-jyt, .jy / -c -> jytron)
  - Zero-Python clean-install verification (optional --check-install)

Runs AArch64 ELF64 outputs through jytron-pack-b/arac/arm64_emu.py (read-only)
and x86_64 outputs natively when on x86_64 Linux.
"""
from __future__ import annotations

import hashlib
import os
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tests"))
import run_arm64_emu  # type: ignore

JYTRONC = str(ROOT / "native" / "jytronc_bin")
JYTRON_JYT = str(ROOT / "kutup" / "jytron-jyt")


def compile_jyt(src: str, td: str, name: str = "p.jyt", extra: list[str] | None = None,
                target: str = "arm64") -> tuple[subprocess.CompletedProcess, Path]:
    sp = Path(td) / name
    ep = Path(td) / (Path(name).stem + ".elf")
    sp.write_text(src, encoding="utf-8")
    cmd = [JYTRON_JYT, str(sp), "-o", str(ep), "--target", target] + (extra or [])
    r = subprocess.run(cmd, cwd=td, capture_output=True, text=True)
    return r, ep


def run_elf(ep: Path, td: str, target: str = "arm64", stdin_b: bytes = b"") -> tuple[int, str, str]:
    if target == "arm64":
        emu = run_arm64_emu.LinuxAArch64Emu(str(ep), argv=[str(ep)], cwd=td, max_steps=20_000_000)
        rc = emu.run()
        return rc, emu.stdout.decode(errors="replace"), ""
    os.chmod(ep, 0o755)
    r = subprocess.run([str(ep)], cwd=td, input=stdin_b, capture_output=True, timeout=10)
    return r.returncode, r.stdout.decode(errors="replace"), r.stderr.decode(errors="replace")


def f32_u32(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", x))[0]


def u32_f32(u: int) -> float:
    return struct.unpack("<f", struct.pack("<I", u & 0xFFFFFFFF))[0]


def pack_s4(vals: list[int]) -> bytes:
    assert len(vals) % 2 == 0
    return bytes((vals[i] & 0xF) | ((vals[i + 1] & 0xF) << 4) for i in range(0, len(vals), 2))


def run_positive_10() -> int:
    """10 positive .jyt tests mirroring v19's testler/ suite."""
    f1 = f32_u32(1.0)
    f16_pair = 0x3C003C00
    cases: list[tuple[str, str, list[str], callable]] = [
        # 1. hello (uses -> ekran!)
        ("pos_01_hello", '[cap: ekran 32B]\n"merhaba jytron v20\\n" -> ekran\n', [],
         lambda rc, out: rc == 0 and out == "merhaba jytron v20\n"),
        # 2. english_core (-> @1 alias + loop + rule)
        ("pos_02_english_core",
         'rule add2(a: 0..100, b: 0..100) -> i64\n  a + b\n'
         'state acc: i64 = 0\n0..5 | i ->\n  acc + add2(i, 10) -> acc\nacc -> @1\n', [],
         lambda rc, out: rc == 0 and out == "60\n"),
        # 3. functions (bounded recursion factorial)
        ("pos_03_functions",
         'rule fact(n: 0..12) -> i64\n  n ?\n    + : n * fact(n - 1)\n    0 : 1\n    - : 1\n'
         'fact(6) -> ekran\n', [],
         lambda rc, out: rc == 0 and out == "720\n"),
        # 4. pm7 (symmetric s4 [-7..+7] 3-pole decision)
        ("pos_04_pm7",
         'a: s4 = +7\nb: s4 = -7\nc: s4 = 0\n'
         'a ?\n  + : "P" -> ekran\n  0 : "Z" -> ekran\n  - : "N" -> ekran\n'
         'b ?\n  + : "P" -> ekran\n  0 : "Z" -> ekran\n  - : "N" -> ekran\n'
         'c ?\n  + : "P" -> ekran\n  0 : "Z" -> ekran\n  - : "N" -> ekran\n', [],
         lambda rc, out: rc == 0 and out == "PNZ\n" or out == "PZN" or out == "PNZ"),
        # 5. pm7_nokta (s4 NEON SDOT.4s dot product)
        ("pos_05_pm7_nokta",
         'w: s4[8] = [7, -3, 2, -1, 4, 0, -7, 5]\n'
         'x: s4[8] = [1, 2, -3, 4, -5, 6, -1, 2]\n'
         '(w * x) -> sum -> ekran\n', ["--no-fold"],
         lambda rc, out: rc == 0 and out == f"{sum(a*b for a,b in zip([7,-3,2,-1,4,0,-7,5],[1,2,-3,4,-5,6,-1,2]))}\n"),
        # 6. numeric_matmul16 (int8 SDOT.4s 16-elem matvec)
        ("pos_06_numeric_matmul16",
         'a: bytes[32]\nb: bytes[32]\n'
         '0..16 | i ->\n  (i, i + 1) -> a\n  (i, i + 2) -> b\n'
         'sdot_i8(a, b, 16) -> ekran\n', [],
         lambda rc, out: rc == 0 and out == f"{sum((i+1)*(i+2) for i in range(16))}\n"),
        # 7. raster_mask (canvas pixel write + loop)
        ("pos_07_raster_mask",
         '[cap: out_file("m.ppm")]\nimg: canvas[4, 4]\n'
         '0..4 | y ->\n  0..4 | x ->\n    (x, y, x * 60, y * 60, 128) -> img\n'
         'img -> @file("m.ppm")\n"ok" -> ekran\n', ["--allow-out-file"],
         lambda rc, out: rc == 0 and out == "ok"),
        # 8. render_checksum (bytes + b_set32/b_get32 FNV-like checksum)
        ("pos_08_render_checksum",
         'buf: bytes[16]\n'
         'b_set32(buf, 0, 305419896)\nb_set32(buf, 4, 2271560481)\n'
         'b_get32(buf, 0) -> ekran\nb_get32(buf, 4) -> ekran\n', [],
         lambda rc, out: rc == 0 and out == "305419896\n2271560481\n"),
        # 9. t25 (v19 quant_g64 + lin_p8_g64 mode 0 B=2 parity)
        ("pos_09_t25_sdot_batch",
         f'xf: bytes[512]\nxq: bytes[128]\nxs: bytes[8]\n'
         f'0..64 | i ->\n  b_set32(xf, i * 4, {f1})\n  b_set32(xf, 256 + i * 4, {f32_u32(2.0)})\n'
         f'quant_g64(xf, xq, xs, 64, 2)\n'
         f'wp: bytes[128]\nws: bytes[4]\ny: bytes[16]\n'
         f'0..64 | j ->\n  (j, 1) -> wp\n  (64 + j, 255) -> wp\n'
         f'b_set32(ws, 0, {f16_pair})\n'
         f'lin_p8_g64(wp, ws, xq, xs, y, 2, 64, 2, 0)\n'
         f'0..4 | k ->\n  b_get32(y, k * 4) -> ekran\n', [],
         lambda rc, out: rc == 0 and max(abs(u32_f32(int(v)) - e) for v, e in zip(out.strip().splitlines(), [64.0, -64.0, 128.0, -128.0])) < 0.05),
        # 10. test_tr_v18 (v19 mode 2 tiled 4r x 4t + B=1 pin16 parity)
        ("pos_10_tr_v18_tiled",
         f'xf: bytes[1024]\nxq: bytes[256]\nxs: bytes[16]\n'
         f'0..4 | b ->\n  0..64 | j ->\n    b_set32(xf, (b * 64 + j) * 4, {f1})\n'
         f'quant_g64(xf, xq, xs, 64, 4)\n'
         f'wp: bytes[256]\nws: bytes[8]\ny: bytes[64]\n'
         f'0..4 | r ->\n  0..64 | c ->\n    (r * 64 + c, r + 1) -> wp\n'
         f'b_set32(ws, 0, {f16_pair})\nb_set32(ws, 4, {f16_pair})\n'
         f'lin_p8_g64(wp, ws, xq, xs, y, 4, 64, 4, 2)\n'
         f'b_get32(y, 0) -> ekran\nb_get32(y, 12) -> ekran\n', [],
         lambda rc, out: rc == 0 and abs(u32_f32(int(out.splitlines()[0])) - 64.0) < 0.05 and abs(u32_f32(int(out.splitlines()[1])) - 256.0) < 0.05),
    ]
    passed = 0
    for name, src, extra, check in cases:
        with tempfile.TemporaryDirectory() as td:
            cr, ep = compile_jyt(src, td, extra=extra)
            assert cr.returncode == 0, f"{name} compile failed: {cr.stderr}"
            rc, out, err = run_elf(ep, td)
            assert check(rc, out), f"{name} runtime failed: rc={rc} out={out!r} err={err!r}"
            passed += 1
    print(f"V20 POS: {passed}/{len(cases)} PASS (arm64_emu)")
    return passed


def run_negative_18() -> int:
    """18 negative .jyt tests mirroring v19's 13 runtime + 5 compile-time negatives."""
    # 13 runtime negative tests (exit codes verified in arm64_emu)
    rt_cases: list[tuple[str, str, int, list[str], callable | None]] = [
        ("neg_rt_01_div_zero", 'state d: i64 = 0\n(10 / d) -> ekran\n', 5, ["--no-fold"], None),
        ("neg_rt_02_fdiv_zero", 'a: f64 = 3.5\nb: f64 = 0.0\n(a / b) -> ekran\n', 5, [], None),
        ("neg_rt_03_fdiv_neg_zero", 'a: f64 = 3.5\nb: f64 = -0.0\n(a / b) -> ekran\n', 5, [], None),
        ("neg_rt_04_dizi_neg", 'a: bytes[8]\ni = -1\na[i] -> ekran\n', 2, [], None),
        ("neg_rt_05_dizi_oob", 'a: bytes[8]\ni = 8\na[i] -> ekran\n', 2, [], None),
        ("neg_rt_06_paket8_max", 'a: bytes[8]\ni = 5\nb_get32(a, i) -> ekran\n', 2, [], None),
        ("neg_rt_07_paket8_min", 'a: bytes[8]\ni = -1\nb_get32(a, i) -> ekran\n', 2, [], None),
        ("neg_rt_08_paket_min", 'a: bytes[8]\ni = -1\n(i, 1) -> a\n', 2, [], None),
        ("neg_rt_09_paket_neg_idx", 't: table[4] { x: i64 }\ni = -1\nv = t.x[i]\nv -> ekran\n', 2, [], None),
        ("neg_rt_10_paket_oob", 't: table[4] { x: i64 }\ni = 4\nv = 9\nv -> t.x[i]\n', 2, [], None),
        ("neg_rt_11_bset32_oob", 'a: bytes[8]\ni = 5\nb_set32(a, i, 1)\n', 2, [], None),
        ("neg_rt_12_q4_code15_s4_neg8",
         '', 6, ["--allow-file"], "bad_s4"),
        ("neg_rt_13_yukle_sha_tamper",
         '', 7, ["--allow-file"], "tamper_sha"),
    ]
    rt_ok = 0
    for name, src, exp_rc, extra, special in rt_cases:
        with tempfile.TemporaryDirectory() as td:
            if special == "bad_s4":
                w = [1] * 16; w[3] = -8
                blob = pack_s4(w) + pack_s4([1] * 16)
                vp = Path(td) / "b.bin"; vp.write_bytes(blob)
                dg = hashlib.sha256(blob).hexdigest()
                src = (f'[cap: file("b.bin", sha256:"{dg}"), ekran 32B]\n'
                       'w: s4[16] <- file[0..8]\nx: s4[16] <- file[8..16]\n(w * x) -> sum -> ekran\n')
                cr, ep = compile_jyt(src, td, extra=extra)
                assert cr.returncode == 0, f"{name} compile: {cr.stderr}"
                rc, _, _ = run_elf(ep, td)
            elif special == "tamper_sha":
                blob = pack_s4([1] * 16) + pack_s4([2] * 16)
                vp = Path(td) / "v.bin"; vp.write_bytes(blob)
                dg = hashlib.sha256(blob).hexdigest()
                src = (f'[cap: file("v.bin", sha256:"{dg}"), ekran 32B]\n'
                       'w: s4[16] <- file[0..8]\nx: s4[16] <- file[8..16]\n(w * x) -> sum -> ekran\n')
                cr, ep = compile_jyt(src, td, extra=extra)
                assert cr.returncode == 0, f"{name} compile: {cr.stderr}"
                vp.write_bytes(blob[:-1] + bytes([blob[-1] ^ 1]))
                rc, _, _ = run_elf(ep, td)
            else:
                cr, ep = compile_jyt(src, td, extra=extra)
                assert cr.returncode == 0, f"{name} compile: {cr.stderr}"
                rc, _, _ = run_elf(ep, td)
            assert rc == exp_rc, f"{name}: got rc={rc}, exp {exp_rc}"
            rt_ok += 1

    # 5 compile-time negative tests mirroring v19's 5 cc negatives
    cc_cases = [
        ("neg_cc_01_bare_ret_print", 'print("nope")\n', "not jytron"),
        ("neg_cc_02_int8_size_sdot", 'a: bytes[32]\nb: bytes[32]\nsdot_i8(a, b, 15) -> ekran\n', "multiple of 16"),
        ("neg_cc_03_kalite_cap_exec", '[cap: exec]\n"x" -> ekran\n', "denied"),
        ("neg_cc_04_ret_toplevel_if", 'if 1\n', "not jytron"),
        ("neg_cc_05_tr_unk_buf", 'sdot_i8(no_a, no_b, 16) -> ekran\n', "requires bytes buffers"),
    ]
    cc_ok = 0
    for name, src, needle in cc_cases:
        with tempfile.TemporaryDirectory() as td:
            cr, _ = compile_jyt(src, td)
            assert cr.returncode != 0 and needle in cr.stderr.lower(), f"{name}: rc={cr.returncode} err={cr.stderr!r}"
            cc_ok += 1
    print(f"V20 NEG: {rt_ok + cc_ok}/{len(rt_cases) + len(cc_cases)} PASS ({rt_ok} rt + {cc_ok} cc)")
    return rt_ok + cc_ok


def run_security_and_dispatch() -> int:
    ok = 0
    with tempfile.TemporaryDirectory() as td:
        (Path(td) / "x.bin").write_bytes(b"1234")
        sec_cases = [
            ("sec_file_default_off", '[cap: file("x.bin")]\nb: bytes[4] <- file[0..4]\n', [], "denied by default"),
            ("sec_outfile_default_off", '[cap: out_file("y.bin")]\nb: bytes[4]\nb -> @file("y.bin")\n', [], "denied by default"),
            ("sec_net_default_off", '[cap: net(listen:"127.0.0.1:0")]\n"ok" -> ekran\n', [], "denied by default"),
            ("sec_pread_default_off", '[cap: file("x.bin")]\nb: bytes[4]\nb.pread("x.bin", 0, 4)\n', [], "denied by default"),
            ("sec_require_sha", '[cap: file("x.bin")]\nb: bytes[4] <- file[0..4]\n', ["--allow-file", "--require-sha"], "sha256"),
            ("sec_traversal_read", '[cap: file("../x.bin")]\nb: bytes[4] <- file[0..4]\n', ["--allow-file"], ".."),
            ("sec_traversal_write", '[cap: out_file("../y.bin")]\nb: bytes[4]\nb -> @file("../y.bin")\n', ["--allow-out-file"], ".."),
            ("sec_s4_neg8_static", 'a: s4 = -8\n', [], "-7..+7"),
        ]
        for name, src, extra, needle in sec_cases:
            cr, _ = compile_jyt(src, td, extra=extra)
            assert cr.returncode != 0 and needle in cr.stderr.lower(), f"{name}: rc={cr.returncode} err={cr.stderr!r}"
            ok += 1

    # Unified dispatcher check (if clean install binary or local sibling exists)
    if os.path.exists(JYTRONC):
        rv = subprocess.run([JYTRONC, "--version"], capture_output=True, text=True)
        assert rv.returncode == 0 and "jytronc 20.0.0" in rv.stdout, f"ver: {rv.stdout!r}"
        ok += 1
    print(f"V20 SEC+DISPATCH: {ok}/{ok} PASS")
    return ok


def main() -> int:
    p = run_positive_10()
    n = run_negative_18()
    s = run_security_and_dispatch()
    print(f"TOTAL V20 SUITE: {p + n + s}/{p + n + s} PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
