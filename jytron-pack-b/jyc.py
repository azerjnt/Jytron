import sys, os
import jytron as J
import jyasm as A

def print_int(a):
    a.label("print_int")
    a.e(A.sub_i(31, 31, 48))
    a.e(A.add_i(9, 31, 47))
    a.e(A.movz(10, 10))
    a.e(A.strb(10, 9))
    a.e(A.mov(12, 9))
    a.e(A.movz(11, 10))
    a.e(A.movz(13, 0))
    a.e(A.cmp_i(0, 0))
    a.bcond(A.GE, "pi_pos")
    a.e(A.sub_r(0, 31, 0))
    a.e(A.movz(13, 1))
    a.label("pi_pos")
    a.label("pi_loop")
    a.e(A.udiv(14, 0, 11))
    a.e(A.msub(15, 14, 11, 0))
    a.e(A.add_i(15, 15, 48))
    a.e(A.sub_i(12, 12, 1))
    a.e(A.strb(15, 12))
    a.e(A.mov(0, 14))
    a.cbnz(0, "pi_loop")
    a.cbz(13, "pi_nosign")
    a.e(A.movz(15, 45))
    a.e(A.sub_i(12, 12, 1))
    a.e(A.strb(15, 12))
    a.label("pi_nosign")
    a.e(A.movz(0, 1))
    a.e(A.mov(1, 12))
    a.e(A.sub_r(2, 9, 12))
    a.e(A.add_i(2, 2, 1))
    a.e(A.movz(8, 64))
    a.e(A.SVC)
    a.e(A.add_i(31, 31, 48))
    a.e(A.RET)

BIN = {J.ADD: A.add_r, J.SUB: A.sub_r, J.MUL: A.mul, J.DIV: A.sdiv}
CMP = {J.LT: A.LT, J.GT: A.GT, J.EQ: A.EQ, J.LE: A.LE, J.GE: A.GE, J.NE: A.NE}

def load_imm(a, r, v):
    a.e(A.movz(r, v & 0xFFFF))
    for hw in (1, 2, 3):
        part = (v >> (16 * hw)) & 0xFFFF
        if part:
            a.e(A.movk(r, part, hw))

def compile_code(code, funcs=None):
    if funcs:
        raise ValueError("native function parameters require jyc2")
    slots = {}
    for op, arg in code:
        if op == J.STORE and arg not in slots:
            slots[arg] = len(slots)
    a = A.Asm()
    frame = (len(slots) * 8 + 15) // 16 * 16
    if frame > 4000:
        raise ValueError("cok fazla degisken")
    if frame:
        a.e(A.sub_i(31, 31, frame))
    a.e(A.add_i(19, 31, 0))
    for i in range(len(slots)):
        a.e(A.str_(31, 19, 8 * i))
    for i, (op, arg) in enumerate(code):
        a.label(f"b{i}")
        if op == J.PUSH:
            if not isinstance(arg, int) or arg >= 2 ** 63:
                raise ValueError("su an sadece tam sayilar destekleniyor")
            load_imm(a, 0, arg)
            a.e(A.push(0))
        elif op == J.LOAD:
            if arg not in slots:
                raise ValueError(f"'{arg}' tanimli degil")
            a.e(A.ldr(0, 19, 8 * slots[arg]))
            a.e(A.push(0))
        elif op == J.STORE:
            a.e(A.pop(0))
            a.e(A.str_(0, 19, 8 * slots[arg]))
        elif op in BIN:
            a.e(A.pop(1)); a.e(A.pop(0))
            a.e(BIN[op](0, 0, 1))
            a.e(A.push(0))
        elif op == J.NEG:
            a.e(A.pop(0)); a.e(A.sub_r(0, 31, 0)); a.e(A.push(0))
        elif op in CMP:
            a.e(A.pop(1)); a.e(A.pop(0))
            a.e(A.cmp_r(0, 1)); a.e(A.cset(0, CMP[op]))
            a.e(A.push(0))
        elif op == J.JMP:
            a.b(f"b{arg}")
        elif op == J.JZ:
            a.e(A.pop(0)); a.cbz(0, f"b{arg}")
        elif op == J.PRINT:
            a.e(A.pop(0)); a.bl("print_int")
        else:
            raise ValueError(f"makine koduna cevrilemeyen komut: {J.NAMES[op]}")
    a.label(f"b{len(code)}")
    a.e(A.movz(0, 0)); a.e(A.movz(8, 93)); a.e(A.SVC)
    print_int(a)
    a.link()
    return a.w

def main(compile_fn=None):
    if len(sys.argv) != 2:
        print("kullanim: python jyc.py dosya.jy")
        return
    code, blocks, funcs = [], [], {}
    for no, line in enumerate(open(sys.argv[1], encoding="utf-8"), 1):
        toks = J.lex(line)
        if not toks:
            continue
        try:
            J.Parser(toks, code, blocks, funcs).statement()
        except SyntaxError as e:
            sys.exit(f"Satir {no}: sozdizimi hatasi: {e}")
    if blocks:
        sys.exit("Hata: son ile kapatilmamis blok var")
    fn = compile_code if compile_fn is None else compile_fn
    try:
        words = fn(code, funcs)
    except ValueError as e:
        sys.exit(f"Derleme hatasi: {e}")
    out = os.path.splitext(sys.argv[1])[0]
    A.write_elf(words, out)
    print(f"{out} olustu: {os.path.getsize(out)} bayt, {len(words)} komut")

if __name__ == "__main__":
    main()
