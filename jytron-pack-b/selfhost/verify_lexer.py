#!/usr/bin/env python3
"""
Proves that Jytron self-hosted lexer (selfhost/lexer_v1.jy) emits BYTE-FOR-BYTE identical
token-bytecode (.jytok) to Python jytron.lex() across:
  1. Python jytron.lex()
  2. Jytron VM running selfhost/lexer_v1.jy
  3. jyc2.py native ARM64 ELF running selfhost/lexer_v1 [arm64_emu or --native A75]
"""
import argparse
import hashlib
import re
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "arac"))

import jytron as J

SELF_LEXER = ROOT / "selfhost" / "lexer_v1.jy"
ALIAS_LIST = list(J.ALIAS.items())


def build_alias_bin() -> bytes:
    buf = bytearray()
    for src, dst in ALIAS_LIST:
        sb = src.encode("utf-8")
        db = dst.encode("utf-8")
        buf.append(len(sb))
        buf.extend(sb)
        buf.append(len(db))
        buf.extend(db)
    return bytes(buf)


def py_lex_to_jytok(source_bytes: bytes) -> bytes:
    """Encode Python jytron.lex() output into the exact same .jytok binary format."""
    text = source_bytes.decode("utf-8")
    lines = text.splitlines(keepends=False)
    body = bytearray()
    ntok = 0
    for line in lines:
        # Match jytron.py TOKEN regex on each comment-stripped line
        stripped = J._strip_comment(line).strip()
        pos = 0
        while pos < len(stripped):
            m = J.TOKEN.match(stripped, pos)
            if not m:
                break
            pos = m.end()
            num, ident, st, sym = m.groups()
            if num:
                tag = 2 if "." in num else 1
                raw = num.encode("utf-8")
            elif ident:
                tag = 3
                raw = J.ALIAS.get(ident, ident).encode("utf-8")
            elif st is not None:
                tag = 4
                raw = st.encode("utf-8")
            else:
                tag = 5
                raw = sym.encode("utf-8")
            body.append(tag)
            body.extend(struct.pack("<I", len(raw)))
            body.extend(raw)
            ntok += 1
        body.append(6)
        body.extend(struct.pack("<I", 0))
        ntok += 1
    hdr = b"JTOK" + struct.pack("<II", 1, ntok)
    return hdr + bytes(body)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--native", action="store_true")
    args = ap.parse_args()

    # Compile selfhost/lexer_v1.jy with jyc2.py (zero warnings!)
    cp = subprocess.run([sys.executable, str(ROOT / "jyc2.py"), str(SELF_LEXER)], cwd=str(ROOT), capture_output=True, text=True)
    if cp.returncode != 0:
        raise RuntimeError(f"jyc2 failed:\n{cp.stdout}\n{cp.stderr}")
    assert cp.stderr.strip() == "", f"unexpected stderr: {cp.stderr!r}"
    elf = SELF_LEXER.with_suffix("")
    print(f"[BUILD] {elf.name}: {elf.stat().st_size} bytes, zero stderr warnings")

    if not args.native:
        import arm64_emu as EMU

    alias_bytes = build_alias_bin()
    targets = [
        ROOT / "testler" / "hello.jy",
        ROOT / "testler" / "functions.jy",
        ROOT / "testler" / "english_core.jy",
        ROOT / "testler" / "pm7.jy",
        ROOT / "testler" / "numeric_matmul16.jy",
        ROOT / "testler" / "test_tr_v18.jy",
        ROOT / "ornek" / "smollm2_135m.jy",
    ]

    all_ok = True
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        (tmp / "alias.bin").write_bytes(alias_bytes)
        for t in targets:
            src_bytes = t.read_bytes()
            py_tok = py_lex_to_jytok(src_bytes)
            sha_py = hashlib.sha256(py_tok).hexdigest()[:16]
            (tmp / "lex_in.jy").write_bytes(src_bytes)
            (tmp / "lex_meta.bin").write_bytes(struct.pack("<QQ", len(src_bytes), len(alias_bytes)))

            # Run Jytron VM on selfhost/lexer_v1.jy
            vp = subprocess.run([sys.executable, str(ROOT / "jytron.py"), str(SELF_LEXER)], cwd=str(tmp), capture_output=True, text=True)
            assert vp.returncode == 0, f"VM failed on {t.name}: {vp.stderr}"
            vm_tok = (tmp / "lex_out.jytok").read_bytes()
            sha_vm = hashlib.sha256(vm_tok).hexdigest()[:16]

            # Run native ARM64 ELF
            if args.native:
                ep = subprocess.run(["taskset", "-c", "7", str(elf)], cwd=str(tmp), capture_output=True, text=True)
                rc = ep.returncode
                assert rc == 0, f"native ELF failed on {t.name}: rc={rc}"
            else:
                em = EMU.AArch64Emu(str(elf), cwd=str(tmp), max_steps=100_000_000)
                rc = em.run()
                assert rc == 0, f"emu ELF failed on {t.name}: rc={rc}"
            elf_tok = (tmp / "lex_out.jytok").read_bytes()
            sha_elf = hashlib.sha256(elf_tok).hexdigest()[:16]

            ok = (py_tok == vm_tok == elf_tok)
            all_ok = all_ok and ok
            print(
                f"[{'PASS' if ok else 'DIFF'}] {t.name:22s} | bytes={len(py_tok):5d} | "
                f"py={sha_py} vm={sha_vm} elf={sha_elf}"
            )
            if not ok:
                for idx in range(min(len(py_tok), len(elf_tok))):
                    if py_tok[idx] != elf_tok[idx]:
                        print(f"   first diff at byte {idx}: py={py_tok[idx:idx+12]!r} elf={elf_tok[idx:idx+12]!r}")
                        break

    if not all_ok:
        sys.exit(1)
    print(f"RESULT: ALL {len(targets)}/{len(targets)} SELF-HOSTED LEXER BYTECODE CHECKS BYTE-FOR-BYTE IDENTICAL!")


if __name__ == "__main__":
    main()
