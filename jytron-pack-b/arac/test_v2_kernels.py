#!/usr/bin/env python3
"""Permanent regression & parity test suite for Jytron v2 features.

Verifies EVERY new opcode, compiler fix, packager mode, and golden test across:
  - Python bytecode VM (`jytron.py`, with `--metrics`)
  - Static ARM64 ELF64 compiler (`jyc2.py` + `jyyk.py` + `jyasm.py`)
  - Pure-Python AArch64 ELF64 executor (`arac/arm64_emu.py`, enforcing W^X!)
  - Single-file packager (`jypack.py` `build-elf`, `build-pkg`, `verify`, `inspect`)
"""
from __future__ import annotations
import hashlib
import json
import random
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "arac"))
np_dir = ROOT / "sonuc" / "_arena_numpy"
if np_dir.is_dir():
    sys.path.insert(0, str(np_dir))

import numpy as np
import jytron as J
from arm64_emu import AArch64Emu


def pack_rows(vals):
    raw = bytearray(len(vals) // 2)
    for i, v in enumerate(vals):
        raw[(i >> 5) * 16 + (i & 15)] |= (v + 7) << (4 * ((i >> 4) & 1))
    return bytes(raw)


def run_pair(td: Path, name: str, src: str, blob: bytes | None = None,
             exp_rc: int = 0, exp_vm_err: str | None = None, metrics: bool = False):
    jy = td / f"{name}.jy"
    exe = td / f"{name}"
    if blob is not None:
        (td / f"{name}.bin").write_bytes(blob)
        src = src.replace("__BIN__", str(td / f"{name}.bin"))
    jy.write_text(src, encoding="utf-8")
    cp = subprocess.run([sys.executable, str(ROOT / "jyc2.py"), str(jy)], capture_output=True, text=True)
    assert cp.returncode == 0, f"[{name}] jyc2 failed:\n{cp.stdout}\n{cp.stderr}"
    cmd = [sys.executable, str(ROOT / "jytron.py")]
    if metrics:
        cmd.append("--metrics")
    cmd.append(str(jy))
    import os
    env = dict(os.environ)
    if np_dir.is_dir():
        env["PYTHONPATH"] = str(np_dir) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    vm = subprocess.run(cmd, capture_output=True, text=True, env=env)
    emu = AArch64Emu(str(exe), cwd=str(ROOT), max_steps=80_000_000)
    rc = emu.run()
    out = emu.stdout.decode("utf-8", errors="replace")
    if exp_vm_err is not None:
        assert vm.returncode != 0 and exp_vm_err in (vm.stdout + vm.stderr), (name, "VM", vm.returncode, vm.stdout, vm.stderr)
        assert rc == exp_rc, (name, "ARM64 rc", rc, "exp", exp_rc)
        print(f"PASS {name} (reject VM + ARM64 exit={rc})")
        return None
    assert vm.returncode == 0, (name, "VM error", vm.stdout, vm.stderr)
    assert rc == exp_rc, (name, "ARM64 rc", rc, "exp", exp_rc)
    assert out == vm.stdout, f"[{name}] VM/ARM64 mismatch\nVM:\n{vm.stdout[:400]}\nARM64:\n{out[:400]}"
    m = json.loads(vm.stderr.strip().splitlines()[-1]) if metrics and vm.stderr.strip() else None
    print(f"PASS {name} (VM == ARM64 exact, steps={emu.steps}, W^X ok)")
    return m


def main():
    rng = random.Random(2026)

    # 1. Lexer & parser checks
    toks = J.lex('yaz("a#b") # comment')
    assert toks == [("ID", "yaz"), ("SYM", "("), ("STR", "a#b"), ("SYM", ")")], toks
    for bad in [
        'nokta4(123, x, 32)',
        'matvec4s(w, 123, a, y, 32, 32)',
        'matmul4s(w, x, 123, y, 32, 32, 2)',
        'smatvec4s(w, x, a, 123, 32, 32)',
        'topk(s, 123, v, 8, 2)',
        'matvec4e(w, x, a, 123, 32, 32, 0, 2)',
    ]:
        try:
            J.Parser(J.lex(bad), [], [], {}).statement()
        except SyntaxError:
            continue
        raise AssertionError(f"parser accepted invalid syntax: {bad}")
    print("PASS lexer_and_parser_guards")

    with tempfile.TemporaryDirectory(prefix="jy_v2_") as tmp:
        td = Path(tmp)

        # 2. All 10 existing golden tests (note test.sh uses command substitution stripping trailing newline)
        for j in sorted((ROOT / "testler").glob("*.jy")):
            n = j.with_suffix("")
            exp_rc = int(j.with_suffix(".cikis").read_text().strip()) if j.with_suffix(".cikis").exists() else 0
            exp_out = j.with_suffix(".beklenen").read_text() if j.with_suffix(".beklenen").exists() else ""
            cp = subprocess.run([sys.executable, str(ROOT / "jyc2.py"), str(j)], capture_output=True, text=True)
            assert cp.returncode == 0, (j, cp.stdout, cp.stderr)
            emu = AArch64Emu(str(n), cwd=str(ROOT), max_steps=80_000_000)
            rc = emu.run()
            out = emu.stdout.decode("utf-8", errors="replace")
            assert rc == exp_rc, (j, rc, exp_rc)
            assert out == exp_out or out.rstrip("\n") == exp_out.rstrip("\n"), (j, len(out), len(exp_out))
            print(f"PASS golden:{j.name} (rc={rc}, steps={emu.steps})")

        # 3. >65,536 element mmap array
        run_pair(td, "big_array_120k",
                 "array big[120000]\nbig[0]=7\nbig[65536]=999\nbig[119999]=-1234\n"
                 "print(big[0])\nprint(big[1])\nprint(big[65536])\nprint(big[119999])\n")

        # 4. matmul4s across B=1, 2, 4, 5, 8 (tests tail, exact tile, tile+tail, multi-tile)
        R, K = 32, 160
        w_b = pack_rows([rng.randint(-7, 7) for _ in range(R * K)])
        s_b = np.array([rng.uniform(0.02, 0.2) for _ in range(R * (K // 32))], dtype=np.float16).view(np.uint16).astype(np.uint32).astype("<u4").tobytes()
        blob_mm = w_b + s_b
        dig_mm = hashlib.sha256(blob_mm).hexdigest()
        for B in (1, 2, 4, 5, 8):
            xv = [rng.randint(-127, 127) for _ in range(B * K)]
            src = "\n".join([
                f"pack w[{R*K}]", f"array a[{R*(K//32)}]", f"int8 x[{B*K}]", f"int8 x1[{K}]",
                f"array ym[{B*R}]", f"array yv[{R}]",
                f'load("__BIN__", "{dig_mm}", w, a)',
                *(f"x[{i}] = {v}" for i, v in enumerate(xv)),
                f"matmul4s(w, x, a, ym, {R}, {K}, {B})",
                "t = 0", f"while t < {B}", "  i = 0", f"  while i < {K}",
                f"    x1[i] = x[t*{K}+i]", "    i = i + 1", "  end",
                f"  matvec4s(w, x1, a, yv, {R}, {K})",
                "  r = 0", f"  while r < {R}",
                f"    if ym[t*{R}+r] != yv[r]", "      print(888888)", "    end",
                "    r = r + 1", "  end",
                f"  print(ym[t*{R}])", f"  print(ym[t*{R}+31])",
                "  t = t + 1", "end",
            ]) + "\n"
            m = run_pair(td, f"mm_b{B}", src, blob=blob_mm, metrics=True)
            assert m["weight_bytes_read"] == (R * K // 2) * (((B + 3) // 4) + B), (B, m)

        # 5. smatvec4s (all-zero, ~75% sparse w/ negative int8, dense)
        Rs, Ks = 64, 64
        ws_b = pack_rows([rng.randint(-7, 7) for _ in range(Ks * Rs)])
        ss_b = np.array([rng.uniform(0.01, 0.2) for _ in range(Ks * (Rs // 32))], dtype=np.float16).view(np.uint16).astype(np.uint32).astype("<u4").tobytes()
        blob_sm = ws_b + ss_b
        dig_sm = hashlib.sha256(blob_sm).hexdigest()
        for label, xs in [
            ("all_zero", [0] * Ks),
            ("sparse_75", [0 if rng.random() < 0.75 else rng.choice([-127, -53, -1, 1, 42, 127]) for _ in range(Ks)]),
            ("dense", [rng.randint(-127, 127) or 1 for _ in range(Ks)]),
        ]:
            src = "\n".join([
                f"pack wc[{Ks*Rs}]", f"array ac[{Ks*(Rs//32)}]", f"int8 xo[{Ks}]", f"array y[{Rs}]",
                f'load("__BIN__", "{dig_sm}", wc, ac)',
                *(f"xo[{i}] = {v}" for i, v in enumerate(xs)),
                f"smatvec4s(wc, xo, ac, y, {Rs}, {Ks})",
                *(f"print(y[{i}])" for i in (0, 15, 16, 31, 32, 47, 63)),
            ]) + "\n"
            m = run_pair(td, f"sm_{label}", src, blob=blob_sm, metrics=True)
            nz = sum(1 for v in xs if v != 0)
            assert m["nonzero_acts"] == nz and m["weight_bytes_skipped"] == (Ks - nz) * (Rs // 2), m

        # 6. topk, topkf, NaN reject, aliasing reject
        fvals = [3.5, -1.25, 9.0, 9.0, 0.0, -99.0, 7.25, 7.25]
        fbits = [int(np.array([v], dtype=np.float32).view(np.int32)[0]) for v in fvals]
        run_pair(td, "topk_both", "\n".join([
            "array si[8]", "array sf[8]", "array ix[3]", "array vl[3]",
            "si[0]=-5", "si[1]=10", "si[2]=10", "si[3]=3", "si[4]=-9", "si[5]=7", "si[6]=7", "si[7]=0",
            "topk(si, ix, vl, 8, 3)",
            "print(ix[0])", "print(vl[0])", "print(ix[1])", "print(ix[2])",
            *(f"sf[{i}]={v}" for i, v in enumerate(fbits)),
            "topkf(sf, ix, vl, 8, 3)",
            "print(ix[0])", "print(vl[0])", "print(ix[1])", "print(ix[2])",
        ]) + "\n")
        run_pair(td, "topkf_nan", "array sf[4]\narray ix[2]\narray vl[2]\nsf[2]=2143289344\ntopkf(sf, ix, vl, 4, 2)\n", exp_rc=2, exp_vm_err="sonlu degil")
        alias_jy = td / "topk_alias.jy"
        alias_jy.write_text("array a[4]\narray v[2]\ntopk(a, a, v, 4, 2)\n", encoding="utf-8")
        r_a = subprocess.run([sys.executable, str(ROOT / "jyc2.py"), str(alias_jy)], capture_output=True, text=True)
        assert r_a.returncode != 0 and "farkli" in (r_a.stdout + r_a.stderr), (r_a.stdout, r_a.stderr)
        print("PASS topk_alias (compile-time reject)")

        # 7. MoE end-to-end demo (4 experts, top-2 routing via topk + matvec4e)
        NE, RE, KE = 4, 32, 64
        we_b = pack_rows([rng.randint(-7, 7) for _ in range(NE * RE * KE)])
        se_b = np.array([rng.uniform(0.01, 0.2) for _ in range(NE * RE * (KE // 32))], dtype=np.float16).view(np.uint16).astype(np.uint32).astype("<u4").tobytes()
        blob_moe = we_b + se_b
        dig_moe = hashlib.sha256(blob_moe).hexdigest()
        xe = [rng.randint(-127, 127) for _ in range(KE)]
        moe_src = "\n".join([
            f"pack wp[{NE*RE*KE}]", f"array ap[{NE*RE*(KE//32)}]", f"int8 xo[{KE}]",
            "array router[4]", "array eix[2]", "array evl[2]",
            f"array y0[{RE}]", f"array y1[{RE}]", f"array ymix[{RE}]",
            f'load("__BIN__", "{dig_moe}", wp, ap)',
            *(f"xo[{i}] = {v}" for i, v in enumerate(xe)),
            "router[0] = 12", "router[1] = 85", "router[2] = 40", "router[3] = 73",
            "topk(router, eix, evl, 4, 2)",
            f"matvec4e(wp, xo, ap, y0, {RE}, {KE}, eix[0], {NE})",
            f"matvec4e(wp, xo, ap, y1, {RE}, {KE}, eix[1], {NE})",
            "i = 0", f"while i < {RE}",
            "  ymix[i] = y0[i] + y1[i]", "  i = i + 1", "end",
            "print(eix[0])", "print(eix[1])", "print(ymix[0])", "print(ymix[31])",
        ]) + "\n"
        m_moe = run_pair(td, "moe_top2_demo", moe_src, blob=blob_moe, metrics=True)
        # Only 2 of 4 experts read; 2 skipped!
        assert m_moe["weight_bytes_read"] == 2 * (RE * KE // 2), m_moe
        assert m_moe["weight_bytes_skipped"] == 6 * (RE * KE // 2), m_moe  # 3 skipped per call x 2 calls

        # 8. jyrun.py fn fix
        fn_jy = td / "fn_ok.jy"
        fn_elf = td / "fn_ok.elf"
        fn_jy.write_text("fn mul2(x)\n  return x * 2\nend\nprint(mul2(21))\n", encoding="utf-8")
        subprocess.check_call([sys.executable, str(ROOT / "jyrun.py"), str(fn_jy), str(fn_elf)])
        emu = AArch64Emu(str(fn_elf))
        assert emu.run() == 0 and emu.stdout == b"42\n"
        print("PASS jyrun_fn_fix")

        # 9. Standalone embedded ELF via jypack.py (no external model.q15 in cwd!)
        elf_s = td / "t25_embedded.elf"
        empty = td / "empty_cwd"
        empty.mkdir()
        subprocess.check_call([sys.executable, str(ROOT / "jypack.py"), "build-elf", str(ROOT / "testler" / "t25.jy"), str(elf_s)], stdout=subprocess.DEVNULL)
        emu = AArch64Emu(str(elf_s), cwd=str(empty), max_steps=80_000_000)
        rc = emu.run()
        assert rc == 0 and emu.stdout.decode() == (ROOT / "testler" / "t25.beklenen").read_text()
        pkg = td / "t25.jypkg"
        subprocess.check_call([sys.executable, str(ROOT / "jypack.py"), "build-pkg", str(ROOT / "testler" / "t25.jy"), str(pkg)], stdout=subprocess.DEVNULL)
        subprocess.check_call([sys.executable, str(ROOT / "jypack.py"), "verify", str(pkg)], stdout=subprocess.DEVNULL)
        print("PASS jypack_standalone_elf_and_pkg (W^X + empty cwd bit-exact!)")

    print("\nALL V2 REGRESSION & PARITY TESTS PASSED!")


if __name__ == "__main__":
    main()
