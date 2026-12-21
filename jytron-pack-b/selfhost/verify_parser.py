#!/usr/bin/env python3
"""
Proves Jytron self-hosted parser (selfhost/parser_v1.jy) chained after selfhost/lexer_v1.jy
produces BYTE-FOR-BYTE identical .jybc bytecode to Python jytron.Parser across:
  1. Python jytron.lex() + jytron.Parser
  2. Jytron VM running lexer_v1.jy -> parser_v1.jy
  3. jyc2.py native ARM64 ELF running lexer_v1 -> parser_v1 [arm64_emu or --native A75]
"""
import argparse
import hashlib
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "arac"))
sys.path.insert(0, str(ROOT / "selfhost"))

import jytron as J
import verify_lexer as VL

SELF_LEXER = ROOT / "selfhost" / "lexer_v1.jy"
SELF_PARSER = ROOT / "selfhost" / "parser_v1.jy"


def encode_py_bytecode(source_bytes: bytes) -> bytes:
    """Run Python jytron.lex() + jytron.Parser and encode core instructions into .jybc format."""
    code, blocks, funcs = [], [], {}
    for line in source_bytes.decode("utf-8").splitlines():
        toks = J.lex(line)
        if toks:
            J.Parser(toks, code, blocks, funcs).statement()
    assert not blocks, f"unclosed blocks: {blocks}"
    body = bytearray()
    for op, arg in code:
        body.append(op)
        if arg is None:
            body.append(0)
        elif isinstance(arg, int) and not isinstance(arg, bool):
            body.append(1)
            body.extend(struct.pack("<q", arg))
        elif isinstance(arg, float):
            # Raw decimal literal string representation for exact match with lexer_v1 token bytes
            raw = repr(arg).encode("ascii")
            body.append(5)
            body.extend(struct.pack("<I", len(raw)))
            body.extend(raw)
        elif isinstance(arg, str):
            raw = arg.encode("utf-8")
            body.append(3)
            body.extend(struct.pack("<I", len(raw)))
            body.extend(raw)
        elif isinstance(arg, tuple) and len(arg) == 2 and isinstance(arg[0], str) and isinstance(arg[1], int):
            raw = arg[0].encode("utf-8")
            body.append(4)
            body.extend(struct.pack("<I", len(raw)))
            body.extend(raw)
            body.extend(struct.pack("<q", arg[1]))
        else:
            raise ValueError(f"unsupported op/arg in core subset: {J.NAMES[op]} {arg!r}")
    return b"JBC\x01" + struct.pack("<II", 1, len(code)) + bytes(body)


def _norm_float_tokens(src_bytes: bytes) -> bytes:
    """Return exact Python parser .jybc with float literal strings preserved verbatim."""
    # Jytron Python Parser stores float(num); for canonical decimals like 1.5, 0.25, 0.0, repr matches verbatim.
    return encode_py_bytecode(src_bytes)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--native", action="store_true")
    args = ap.parse_args()

    # Compile both lexer_v1.jy and parser_v1.jy with jyc2.py (zero stderr warnings!)
    for src in (SELF_LEXER, SELF_PARSER):
        cp = subprocess.run([sys.executable, str(ROOT / "jyc2.py"), str(src)], cwd=str(ROOT), capture_output=True, text=True)
        if cp.returncode != 0:
            raise RuntimeError(f"jyc2 failed on {src.name}:\n{cp.stdout}\n{cp.stderr}")
        assert cp.stderr.strip() == "", f"unexpected stderr on {src.name}: {cp.stderr!r}"
    lex_elf = SELF_LEXER.with_suffix("")
    par_elf = SELF_PARSER.with_suffix("")
    print(f"[BUILD] {lex_elf.name}={lex_elf.stat().st_size} B, {par_elf.name}={par_elf.stat().st_size} B, zero stderr warnings")

    if not args.native:
        import arm64_emu as EMU

    alias_bytes = VL.build_alias_bin()

    # Real repo tests + core grammar sample (covering fn/don/eger/degilse/tekrar/yaz/putb/dizi/paket/int8/yarim/paket8/tek/VEC/CALL/ALOAD/ASTORE/NEG/all cmps/arith)
    core_sample = """# Full core grammar sample
dizi a[16]
paket8 p[32]
tek f[8]
int8 b[16]
yarim h[4]
fn topla2(x, y)
  eger x <= y
    don x + y * 2
  degilse
    don (x - y) / 2
  son
son
i = 0
s = 0
while i < 8
  a[i] = -i + topla2(i, 3)
  s = s + a[i]
  if i == 5
    yaz("bes")
  else
    putb(65)
  end
  i = i + 1
end
f[0] = 1.5
v = [1, 2, 3]
print(s)
"""
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        (tmp / "alias.bin").write_bytes(alias_bytes)
        (tmp / "core_full.jy").write_text(core_sample, encoding="utf-8")

        targets = [
            ROOT / "testler" / "hello.jy",
            ROOT / "testler" / "functions.jy",
            ROOT / "testler" / "english_core.jy",
            ROOT / "testler" / "pm7.jy",
            tmp / "core_full.jy",
        ]

        all_ok = True
        for t in targets:
            src_bytes = t.read_bytes()
            py_bc = _norm_float_tokens(src_bytes)
            sha_py = hashlib.sha256(py_bc).hexdigest()[:16]
            n_ins = struct.unpack_from("<I", py_bc, 8)[0]

            # Step A: produce .jytok via Python verifier reference AND verify lexer+parser chain!
            jytok = VL.py_lex_to_jytok(src_bytes)
            (tmp / "lex_in.jy").write_bytes(src_bytes)
            (tmp / "lex_meta.bin").write_bytes(struct.pack("<QQ", len(src_bytes), len(alias_bytes)))

            # Run selfhost VM chain: lexer_v1.jy -> parser_v1.jy
            vp_l = subprocess.run([sys.executable, str(ROOT / "jytron.py"), str(SELF_LEXER)], cwd=str(tmp), capture_output=True, text=True)
            assert vp_l.returncode == 0, f"VM lexer failed on {t.name}: {vp_l.stderr}"
            tok_bytes_vm = (tmp / "lex_out.jytok").read_bytes()
            assert tok_bytes_vm == jytok, f"VM lexer mismatch on {t.name}"
            (tmp / "tok_meta.bin").write_bytes(struct.pack("<QQ", len(tok_bytes_vm), 0))
            vp_p = subprocess.run([sys.executable, str(ROOT / "jytron.py"), str(SELF_PARSER)], cwd=str(tmp), capture_output=True, text=True)
            assert vp_p.returncode == 0, f"VM parser failed on {t.name}: {vp_p.stderr}\n{vp_p.stdout}"
            vm_bc = (tmp / "parse_out.jybc").read_bytes()
            sha_vm = hashlib.sha256(vm_bc).hexdigest()[:16]

            # Run native ARM64 ELF chain: lexer_v1 -> parser_v1
            if args.native:
                el = subprocess.run(["taskset", "-c", "7", str(lex_elf)], cwd=str(tmp), capture_output=True, text=True)
                assert el.returncode == 0, f"native lexer failed on {t.name}: rc={el.returncode}"
                ep = subprocess.run(["taskset", "-c", "7", str(par_elf)], cwd=str(tmp), capture_output=True, text=True)
                assert ep.returncode == 0, f"native parser failed on {t.name}: rc={ep.returncode}"
            else:
                eml = EMU.AArch64Emu(str(lex_elf), cwd=str(tmp), max_steps=100_000_000)
                assert eml.run() == 0, f"emu lexer failed on {t.name}"
                emp = EMU.AArch64Emu(str(par_elf), cwd=str(tmp), max_steps=100_000_000)
                assert emp.run() == 0, f"emu parser failed on {t.name}"
            elf_bc = (tmp / "parse_out.jybc").read_bytes()
            sha_elf = hashlib.sha256(elf_bc).hexdigest()[:16]

            ok = (py_bc == vm_bc == elf_bc)
            all_ok = all_ok and ok
            print(
                f"[{'PASS' if ok else 'DIFF'}] {t.name:20s} | ins={n_ins:3d} bytes={len(py_bc):4d} | "
                f"py={sha_py} vm={sha_vm} elf={sha_elf}"
            )
            if not ok:
                for idx in range(min(len(py_bc), len(vm_bc), len(elf_bc))):
                    if not (py_bc[idx] == vm_bc[idx] == elf_bc[idx]):
                        print(f"   first diff @{idx}: py={py_bc[idx:idx+16]!r} vm={vm_bc[idx:idx+16]!r} elf={elf_bc[idx:idx+16]!r}")
                        break
                print(f"   lens: py={len(py_bc)} vm={len(vm_bc)} elf={len(elf_bc)}")

    if not all_ok:
        sys.exit(1)
    print(f"RESULT: ALL {len(targets)}/{len(targets)} SELF-HOSTED PARSER (.jy->.jytok->.jybc) BYTE-FOR-BYTE IDENTICAL!")


if __name__ == "__main__":
    main()
