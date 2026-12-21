"""CLI entry points for `jytron`, `jytronc`, and `jytron-py`."""
from __future__ import annotations

import os
import sys
from pathlib import Path

from . import __version__, core_dir, native_binary_path


def _ensure_core_path() -> Path:
    cd = core_dir()
    if str(cd) not in sys.path:
        sys.path.insert(0, str(cd))
    return cd


def _run_py_repl():
    import jytron as J

    tty = sys.stdin.isatty()
    if tty:
        print(f"Jytron {__version__} (Python VM yedek calisma zamani; cikmak icin 'cik' veya Ctrl-D)")
    code, blocks, funcs = [], [], {}
    vm = J.VM(funcs)
    vm.funcs = funcs  # empty dict is falsy in VM.__init__ (funcs or {})
    exec_pc = 0
    while True:
        try:
            line = input("... " if blocks else "jytron> ") if tty else sys.stdin.readline()
            if not tty and line == "":
                break
        except EOFError:
            break
        line = line.rstrip("\r\n")
        if not blocks and line.strip() in ("exit", "quit", "cik"):
            break
        toks = J.lex(line)
        if not toks:
            continue
        saved_code, saved_blocks = len(code), len(blocks)
        try:
            J.Parser(toks, code, blocks, funcs).statement()
        except SyntaxError as e:
            del code[saved_code:]
            del blocks[saved_blocks:]
            if not blocks:
                try:
                    p = J.Parser(toks, code, blocks, funcs)
                    p.cond()
                    if p.peek()[0] == "END":
                        p.emit(J.PRINT)
                    else:
                        raise SyntaxError(f"beklenmeyen '{p.peek()[1]}'")
                except SyntaxError:
                    del code[saved_code:]
                    del blocks[saved_blocks:]
                    print(f"Sozdizimi hatasi: {e}", file=sys.stderr)
                    continue
            else:
                print(f"Sozdizimi hatasi: {e}", file=sys.stderr)
                continue
        if not blocks and len(code) > exec_pc:
            vm.pc = exec_pc
            n_code = len(code)
            while vm.pc < n_code:
                op, arg = code[vm.pc]
                vm.pc += 1
                vm.table[op](arg)
            exec_pc = n_code


def _run_py_vm(args: list[str]) -> int:
    _ensure_core_path()
    import jytron as J

    if "--version" in args or "-V" in args:
        print(f"jytron {__version__} (Python VM fallback)")
        return 0
    if "--help" in args or "-h" in args:
        print("kullanim: jytron [--bytecode] [--metrics] [--version] [-c \"kod\"] [dosya.jy]")
        print("  (argumansiz calistirildiginda etkilesimli REPL acilir)")
        return 0
    if "-c" in args:
        idx = args.index("-c")
        if idx + 1 >= len(args):
            print("Hata: -c bir kod dizgesi bekliyor", file=sys.stderr)
            return 1
        src = args[idx + 1]
        code, blocks, funcs = [], [], {}
        for no, line in enumerate(src.replace(";", "\n").splitlines(), 1):
            toks = J.lex(line)
            if not toks:
                continue
            try:
                J.Parser(toks, code, blocks, funcs).statement()
            except SyntaxError as e:
                print(f"Satir {no}: sozdizimi hatasi: {e}", file=sys.stderr)
                return 1
        if blocks:
            print("Hata: son ile kapatilmamis blok var", file=sys.stderr)
            return 1
        vm = J.VM(funcs)
        vm.run(code)
        return 0
    if not args:
        _run_py_repl()
        return 0
    sys.argv = ["jytron"] + args
    J.main()
    return 0


def main_jytron():
    exe = native_binary_path()
    if exe is not None:
        # Replace Python process completely with the standalone native C11 binary!
        os.execv(str(exe), [str(exe)] + sys.argv[1:])
    raise SystemExit(_run_py_vm(sys.argv[1:]))


def main_jytron_py():
    raise SystemExit(_run_py_vm(sys.argv[1:]))


def main_jytronc():
    args = sys.argv[1:]
    if not args or "--help" in args or "-h" in args:
        print("kullanim: jytronc <dosya.jy> [-o <cikti>]")
        print("  .jy kaynagini sifir-libc ARM64 Linux ELF ikilisine derler (jyc2.py).")
        return
    if "--version" in args or "-V" in args:
        print(f"jytronc {__version__} (ARM64 AOT ELF derleyici, Python barindirmali jyc2)")
        return
    out_path = None
    src_path = None
    i = 0
    while i < len(args):
        if args[i] == "-o" and i + 1 < len(args):
            out_path = args[i + 1]
            i += 2
        elif src_path is None:
            src_path = args[i]
            i += 1
        else:
            print(f"Hata: beklenmeyen arguman: {args[i]}", file=sys.stderr)
            raise SystemExit(1)
    if not src_path:
        print("Hata: kaynak dosya belirtilmedi", file=sys.stderr)
        raise SystemExit(1)

    _ensure_core_path()
    import jyasm as A
    import jyc2
    import jytron as J

    code, blocks, funcs = [], [], {}
    try:
        with open(src_path, encoding="utf-8") as f:
            for no, line in enumerate(f, 1):
                toks = J.lex(line)
                if not toks:
                    continue
                try:
                    J.Parser(toks, code, blocks, funcs).statement()
                except SyntaxError as e:
                    print(f"Satir {no}: sozdizimi hatasi: {e}", file=sys.stderr)
                    raise SystemExit(1)
    except OSError as e:
        print(f"Hata: dosya acilamadi: {src_path} ({e})", file=sys.stderr)
        raise SystemExit(1)
    if blocks:
        print("Hata: son ile kapatilmamis blok var", file=sys.stderr)
        raise SystemExit(1)
    try:
        words = jyc2.compile_code(code, funcs)
    except ValueError as e:
        print(f"Derleme hatasi: {e}", file=sys.stderr)
        raise SystemExit(1)
    out = out_path if out_path else os.path.splitext(src_path)[0]
    A.write_elf(words, out)
    print(f"{out} olustu: {os.path.getsize(out)} bayt, {len(words)} komut")
