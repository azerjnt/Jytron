#!/usr/bin/env python3
# Jytron v0.1
import sys, re, struct, random, math, array as _array

PUSH, LOAD, STORE, ADD, SUB, MUL, DIV, VEC, CALL, PRINT, NEG, JMP, JZ, LT, GT, EQ, LE, GE, NE, RET, DIM, ALOAD, ASTORE, PDIM, I8DIM, NOKTA4, MATVEC4, KATMAN4F, KAT2, YUKLE, PRINTS, PUTB, MATMUL4, SMATVEC4, TOPK, MATVEC4E, HDIM, P8DIM, MATVEC8, MATMUL8, FDIM, TR_OP, TR_EXPR = range(43)

def pack_bytes(n):
    """Bytes for n logical cells in 32-cell blocks of 16 packed bytes."""
    blocks, partial = divmod(n, 32)
    return blocks * 16 + min(partial, 16)


TOKEN = re.compile(r"\s*(?:(\d+\.?\d*)|([A-Za-z_]\w*)|\"([^\"]*)\"|(==|!=|<=|>=|.))")

ALIAS = {"print": "yaz", "if": "eger", "else": "degilse", "end": "son", "while": "tekrar", "return": "don", "array": "dizi", "pack": "paket", "pack8": "paket8", "load": "yukle", "half": "yarim", "f32": "tek", "read_bin": "dosya_oku", "write_bin": "dosya_yaz", "lin8": "dogrusal8", "add_f": "topla_f", "silu_mul": "silu_carp", "quant8": "nicem8", "embed8": "gom8", "kv_write": "kv_yaz", "clock_ns": "saat_ns"}

TR_STMTS = {
    "dosya_oku":     (1, 1, 2),   # (n_str, n_id, n_expr): (path, buf, n_bytes, off)
    "dosya_oku_sha": (2, 1, 2),   # (path, sha64, buf, n_bytes, off) -> exit 4/5/6
    "dosya_yaz":     (1, 1, 1),   # (path, buf, n_bytes)
    "gguf_yukle":    (1, 1, 0),   # (path, meta_dizi)
    "tok_yukle":     (1, 0, 0),   # (path)
    "kalite":        (1, 0, 0),   # ("kayıpsız" | "hızlı") — varsayilan "kayıpsız" (act_g64=1)
    "tok_coz":       (0, 1, 1),   # (ids_dizi, n_tok)
    "gom8":          (0, 2, 5),   # (w_p8, x_f32, tok_id, w_off, s_off, d, mod)
    "rmsnorm":       (0, 3, 4),   # (x_f32, w_p8, out_f32, x_off, w_off, out_off, n)
    "rmsnorm_e":     (0, 3, 5),   # (x_f32, w_p8, out_f32, x_off, w_off, out_off, n, eps_um)
    "nicem8":        (0, 3, 3),   # (x_f32, xq_i8, xsc_f32, x_off, n, B)
    "dogrusal8":     (0, 4, 7),   # (w_p8, xq_i8, xsc_f32, y_f32, w_off, s_off, y_off, R, K, B, mod)
    "rope":          (0, 3, 4),   # (qk_f32, cos_f32, sin_f32, qk_off, pos, n_head, hd)
    "kv_yaz":        (0, 4, 4),   # (k_f32, v_f32, kc_f32, vc_f32, layer, pos, max_ctx, kv_dim)
    "gqa":           (0, 5, 6),   # (q_f32, kc_f32, vc_f32, o_f32, att_f32, layer, pos, max_ctx, n_h, n_kv, hd)
    "silu_carp":     (0, 2, 1),   # (gate_f32, up_f32, n)
    "softmax":       (0, 2, 1),   # (x_f32, out_f32, n)
    "topla_f":       (0, 2, 1),   # (a_f32, b_f32, n)
    "topkf_tek":     (0, 3, 2),   # (skor_f32, idx_dizi, val_f32, n, k)
    "u8_yaz":        (0, 1, 2),   # (p8_buf, byte_off, val)
    "u32_yaz":       (0, 1, 2),   # (p8_buf, byte_off, val)
    "u64_yaz":       (0, 1, 2),   # (p8_buf, byte_off, val)
    "tok_kodla":     (1, 1, 1),   # (text, ids_dizi, n_out_or_max)
}
TR_EXPRS = {
    "argmax_f": (1, 1),  # (x_f32, n)
    "saat_ns":  (0, 0),  # ()
    "u8_oku":   (1, 1),  # (p8_buf, byte_off)
    "u32_oku":  (1, 1),  # (p8_buf, byte_off)
    "u64_oku":  (1, 1),  # (p8_buf, byte_off)
}

def _strip_comment(line):
    in_str = False
    esc = False
    for idx, ch in enumerate(line):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
            elif ch == "#":
                return line[:idx]
    return line

def lex(line):
    line, out, pos = _strip_comment(line).strip(), [], 0
    while pos < len(line):
        m = TOKEN.match(line, pos)
        if not m:
            break
        pos = m.end()
        num, ident, st, sym = m.groups()
        if num:
            out.append(("NUM", float(num) if "." in num else int(num)))
        elif ident:
            out.append(("ID", ALIAS.get(ident, ident)))
        elif st is not None:
            out.append(("STR", st))
        else:
            out.append(("SYM", sym))
    return out

class Parser:
    def __init__(self, toks, code, blocks=None, funcs=None):
        self.t, self.i, self.code = toks, 0, code
        self.blocks = blocks if blocks is not None else []
        self.funcs = funcs if funcs is not None else {}

    def peek(self):
        return self.t[self.i] if self.i < len(self.t) else ("END", None)

    def next(self):
        tok = self.peek()
        self.i += 1
        return tok

    def expect(self, s):
        v = self.next()[1]
        if v != s:
            raise SyntaxError(f"'{s}' bekleniyordu, '{v}' bulundu")

    def expect_id(self, ctx=""):
        k, v = self.next()
        if k != "ID":
            raise SyntaxError(f"{ctx}: tanimlayici bekleniyordu, '{v}' bulundu")
        return v

    def emit(self, op, arg=None):
        self.code.append((op, arg))

    def hole(self, op):
        self.code.append((op, None))
        return len(self.code) - 1

    def patch(self, idx):
        self.code[idx] = (self.code[idx][0], len(self.code))

    def statement(self):
        k, v = self.peek()
        nxt = self.t[self.i + 1] if self.i + 1 < len(self.t) else ("END", None)
        if (k, v) == ("ID", "eger"):
            self.next()
            self.cond()
            self.blocks.append(["eger", self.hole(JZ)])
        elif (k, v) == ("ID", "tekrar"):
            self.next()
            start = len(self.code)
            self.cond()
            self.blocks.append(["tekrar", start, self.hole(JZ)])
        elif (k, v) == ("ID", "degilse"):
            self.next()
            if not self.blocks or self.blocks[-1][0] != "eger":
                raise SyntaxError("degilse icin eger yok")
            _, j = self.blocks.pop()
            k2 = self.hole(JMP)
            self.patch(j)
            self.blocks.append(["degilse", k2])
        elif (k, v) == ("ID", "son"):
            self.next()
            if not self.blocks:
                raise SyntaxError("son icin acik blok yok")
            b = self.blocks.pop()
            if b[0] == "fn":
                self.emit(PUSH, 0)
                self.emit(RET)
                self.patch(b[1])
            elif b[0] == "tekrar":
                self.emit(JMP, b[1])
                self.patch(b[2])
            else:
                self.patch(b[1])
        elif (k, v) == ("ID", "fn"):
            if self.blocks:
                raise SyntaxError("fn tanimlari en ust duzeyde olmali")
            self.next()
            nk, name = self.next()
            if nk != "ID":
                raise SyntaxError("fn adi bir tanimlayici olmali")
            if name in BUILTINS:
                raise SyntaxError(f"built-in function name is reserved: {name}")
            if name in self.funcs:
                raise SyntaxError(f"function already defined: {name}")
            self.expect("(")
            params = []
            if self.peek() != ("SYM", ")"):
                nk, pname = self.next()
                if nk != "ID":
                    raise SyntaxError("fn parametresi bir tanimlayici olmali")
                params.append(pname)
                while self.peek() == ("SYM", ","):
                    self.next()
                    nk, pname = self.next()
                    if nk != "ID":
                        raise SyntaxError("fn parametresi bir tanimlayici olmali")
                    if pname in params:
                        raise SyntaxError(f"duplicate function parameter: {pname}")
                    params.append(pname)
            self.expect(")")
            j = self.hole(JMP)
            self.funcs[name] = (len(self.code), params)
            self.blocks.append(["fn", j])
        elif (k, v) == ("ID", "don"):
            self.next()
            if not any(b[0] == "fn" for b in self.blocks):
                raise SyntaxError("return is only valid inside a function")
            if self.peek() == (None, None):
                raise SyntaxError("don: ifade bekleniyordu")
            self.cond()
            self.emit(RET)
        elif (k, v) == ("ID", "yaz") and nxt == ("SYM", "(") and self.i + 2 < len(self.t) and self.t[self.i + 2][0] == "STR":
            self.next(); self.next()
            txt = self.next()[1]
            self.expect(")")
            self.emit(PRINTS, txt + "\n")
        elif (k, v) == ("ID", "putb") and nxt == ("SYM", "("):
            self.next(); self.next()
            self.cond()
            self.expect(")")
            self.emit(PUTB)
        elif (k, v) == ("ID", "yaz") and nxt == ("SYM", "("):
            self.next(); self.next()
            self.cond()
            self.expect(")")
            self.emit(PRINT)
        elif k == "ID" and v in ("nicemle4f", "cikti4f") and nxt == ("SYM", "("):
            self.next(); self.next()
            nm = []
            for _ in range(3 if v == "nicemle4f" else 4):
                nm.append(self.expect_id(v))
                self.expect(",")
            self.cond()
            self.expect(")")
            self.emit(KAT2, (("n",) if v == "nicemle4f" else ("c",)) + tuple(nm))
        elif k == "ID" and v == "yukle" and nxt == ("SYM", "("):
            self.next(); self.next()
            fk, fn = self.next()
            self.expect(",")
            hk, hx = self.next()
            if fk != "STR" or hk != "STR":
                raise SyntaxError("yukle: dosya adi ve hash dizgi olmali")
            nm = []
            while self.peek() == ("SYM", ","):
                self.next()
                kk, name = self.next()
                if kk != "ID":
                    raise SyntaxError("yukle: hedef bir ad olmali")
                nm.append(name)
            self.expect(")")
            if not nm:
                raise SyntaxError("yukle: en az bir hedef gerekli")
            self.emit(YUKLE, (fn, hx, tuple(nm)))
        elif k == "ID" and v == "katman4f" and nxt == ("SYM", "("):
            self.next(); self.next()
            nm = []
            for _ in range(4):
                nm.append(self.expect_id(v))
                self.expect(",")
            self.cond()
            self.expect(")")
            self.emit(KATMAN4F, tuple(nm))
        elif k == "ID" and v in ("matvec4", "matvec4f", "matvec4s", "matvec4f64", "matvec4s64") and nxt == ("SYM", "("):
            self.next(); self.next()
            nm = []
            for _ in range(4):
                nm.append(self.expect_id(v))
                self.expect(",")
            self.cond()
            self.expect(",")
            self.cond()
            if self.peek() == ("SYM", ","):
                self.next()
                self.cond()
            else:
                self.emit(PUSH, 1)
            self.expect(")")
            tags = ()
            if v in ("matvec4s", "matvec4s64"):
                tags = ("f", "s")
            elif v in ("matvec4f", "matvec4f64"):
                tags = ("f",)
            if v.endswith("64"):
                tags = tags + ("64",)
            self.emit(MATVEC4, tuple(nm) + tags)
        elif k == "ID" and v in ("matmul4f", "matmul4s", "matmul4f64", "matmul4s64") and nxt == ("SYM", "("):
            self.next(); self.next()
            nm = []
            for _ in range(4):
                nm.append(self.expect_id(v))
                self.expect(",")
            self.cond()
            self.expect(",")
            self.cond()
            self.expect(",")
            self.cond()
            if self.peek() == ("SYM", ","):
                self.next()
                self.cond()
            else:
                self.emit(PUSH, 1)
            self.expect(")")
            tags = ("f", "s") if "4s" in v else ("f",)
            if v.endswith("64"):
                tags = tags + ("64",)
            self.emit(MATMUL4, tuple(nm) + tags)
        elif k == "ID" and v in ("smatvec4s", "smatvec4s64") and nxt == ("SYM", "("):
            self.next(); self.next()
            nm = []
            for _ in range(4):
                nm.append(self.expect_id(v))
                self.expect(",")
            self.cond()
            self.expect(",")
            self.cond()
            self.expect(")")
            self.emit(SMATVEC4, tuple(nm) + (("64",) if v.endswith("64") else ()))
        elif k == "ID" and v in ("topk", "topkf") and nxt == ("SYM", "("):
            self.next(); self.next()
            nm = []
            for _ in range(3):
                nm.append(self.expect_id(v))
                self.expect(",")
            self.cond()
            self.expect(",")
            self.cond()
            self.expect(")")
            self.emit(TOPK, (("f",) if v == "topkf" else ("i",)) + tuple(nm))
        elif k == "ID" and v in ("matvec4e", "matvec4e64") and nxt == ("SYM", "("):
            self.next(); self.next()
            nm = []
            for _ in range(4):
                nm.append(self.expect_id(v))
                self.expect(",")
            for idx_arg in range(4):
                if idx_arg:
                    self.expect(",")
                self.cond()
            self.expect(")")
            self.emit(MATVEC4E, tuple(nm) + (("64",) if v.endswith("64") else ()))
        elif k == "ID" and v in ("matvec8s64", "matvec8r") and nxt == ("SYM", "("):
            self.next(); self.next()
            nm = []
            for _ in range(4):
                nm.append(self.expect_id(v))
                self.expect(",")
            self.cond(); self.expect(","); self.cond()
            if self.peek() == ("SYM", ","):
                self.next(); self.cond()
            else:
                self.emit(PUSH, 1)
            self.expect(")")
            self.emit(MATVEC8, tuple(nm) + (("r",) if v == "matvec8r" else ("64",)))
        elif k == "ID" and v in ("matmul8s64", "matmul8r") and nxt == ("SYM", "("):
            self.next(); self.next()
            nm = []
            for _ in range(4):
                nm.append(self.expect_id(v))
                self.expect(",")
            self.cond(); self.expect(","); self.cond(); self.expect(","); self.cond()
            if self.peek() == ("SYM", ","):
                self.next(); self.cond()
            else:
                self.emit(PUSH, 1)
            self.expect(")")
            self.emit(MATMUL8, tuple(nm) + (("r",) if v == "matmul8r" else ("64",)))
        elif (k, v) == ("ID", "paket8"):
            self.next()
            k2, name = self.next()
            self.expect("[")
            n = self.next()[1]
            if k2 != "ID" or not isinstance(n, int) or n <= 0 or n % 16 or n > 200000000:
                raise SyntaxError("paket8 ad[N]: N pozitif, 16'nin kati ve en fazla 200000000 olmali")
            self.expect("]")
            self.emit(P8DIM, (name, n))
        elif (k, v) == ("ID", "tek"):
            self.next()
            k2, name = self.next()
            self.expect("[")
            n = self.next()[1]
            if k2 != "ID" or not isinstance(n, int) or n <= 0 or n > 200000000:
                raise SyntaxError("tek ad[N]: N pozitif tam sayi ve en fazla 200000000 olmali")
            self.expect("]")
            self.emit(FDIM, (name, n))
        elif k == "ID" and v in TR_STMTS and nxt == ("SYM", "("):
            self.next(); self.next()
            n_str, n_id, n_ex = TR_STMTS[v]
            strs, ids = [], []
            for j in range(n_str):
                if j: self.expect(",")
                tk, tv = self.next()
                if tk != "STR":
                    raise SyntaxError(f"{v}: dizgi argumani bekleniyordu")
                strs.append(tv)
            for j in range(n_id):
                if n_str or j: self.expect(",")
                ids.append(self.expect_id(v))
            for j in range(n_ex):
                if n_str or n_id or j: self.expect(",")
                self.cond()
            self.expect(")")
            self.emit(TR_OP, (v, tuple(strs), tuple(ids), n_ex))
        elif (k, v) == ("ID", "paket"):
            self.next()
            k2, name = self.next()
            self.expect("[")
            n = self.next()[1]
            if k2 != "ID" or not isinstance(n, int) or n <= 0 or n > 100000000:
                raise SyntaxError("paket ad[N]: N pozitif ve en fazla 100000000 olmali")
            self.expect("]")
            self.emit(PDIM, (name, n))
        elif (k, v) == ("ID", "int8"):
            self.next()
            k2, name = self.next()
            self.expect("[")
            n = self.next()[1]
            if k2 != "ID" or not isinstance(n, int) or n <= 0 or n % 16 or n > 100000000:
                raise SyntaxError("int8 ad[N]: N, 16'nin kati olmali")
            self.expect("]")
            self.emit(I8DIM, (name, n))
        elif (k, v) == ("ID", "yarim"):
            self.next()
            k2, name = self.next()
            self.expect("[")
            n = self.next()[1]
            if k2 != "ID" or not isinstance(n, int) or n <= 0 or n > 100000000:
                raise SyntaxError("half ad[N]: N pozitif tam sayi olmali")
            self.expect("]")
            self.emit(HDIM, (name, n))
        elif (k, v) == ("ID", "dizi"):
            self.next()
            k2, name = self.next()
            self.expect("[")
            n = self.next()[1]
            if k2 != "ID" or not isinstance(n, int) or n <= 0 or n > 1000000:
                raise SyntaxError("dizi ad[N] seklinde, N pozitif tam sayi")
            self.expect("]")
            self.emit(DIM, (name, n))
        elif k == "ID" and nxt == ("SYM", "["):
            self.next(); self.next()
            self.cond()
            self.expect("]")
            self.expect("=")
            self.cond()
            self.emit(ASTORE, v)
        elif k == "ID" and nxt == ("SYM", "="):
            self.next(); self.next()
            self.cond()
            self.emit(STORE, v)
        else:
            raise SyntaxError("anlasilmayan ifade")
        if self.peek()[0] != "END":
            raise SyntaxError(f"beklenmeyen '{self.peek()[1]}'")

    def cond(self):
        self.expr()
        k, v = self.peek()
        if k == "SYM" and v in CMPS:
            self.next()
            self.expr()
            self.emit(CMPS[v])

    def expr(self):
        self.term()
        while self.peek()[0] == "SYM" and self.peek()[1] in ("+", "-"):
            op = self.next()[1]
            self.term()
            self.emit(ADD if op == "+" else SUB)

    def term(self):
        self.atom()
        while self.peek()[0] == "SYM" and self.peek()[1] in ("*", "/"):
            op = self.next()[1]
            self.atom()
            self.emit(MUL if op == "*" else DIV)

    def args(self, closer):
        n = 0
        if self.peek() != ("SYM", closer):
            self.expr()
            n = 1
            while self.peek() == ("SYM", ","):
                self.next()
                self.expr()
                n += 1
        self.expect(closer)
        return n

    def atom(self):
        k, v = self.next()
        if k == "NUM":
            self.emit(PUSH, v)
        elif k == "ID":
            if self.peek() == ("SYM", "("):
                self.next()
                if v == "nokta4":
                    w = self.expect_id("nokta4")
                    self.expect(",")
                    x = self.expect_id("nokta4")
                    self.expect(",")
                    self.cond()
                    if self.peek() == ("SYM", ","):
                        self.next()
                        self.cond()
                        if self.peek() == ("SYM", ","):
                            self.next()
                            self.cond()
                        else:
                            self.emit(PUSH, 0)
                    else:
                        self.emit(PUSH, 0)
                        self.emit(PUSH, 0)
                    self.expect(")")
                    self.emit(NOKTA4, (w, x))
                elif v in TR_EXPRS:
                    n_id, n_ex = TR_EXPRS[v]
                    ids = []
                    for j in range(n_id):
                        if j: self.expect(",")
                        ids.append(self.expect_id(v))
                    for j in range(n_ex):
                        if n_id or j: self.expect(",")
                        self.cond()
                    self.expect(")")
                    self.emit(TR_EXPR, (v, tuple(ids), n_ex))
                else:
                    self.emit(CALL, (v, self.args(")")))
            else:
                if self.peek() == ("SYM", "["):
                    self.next()
                    self.cond()
                    self.expect("]")
                    self.emit(ALOAD, v)
                else:
                    self.emit(LOAD, v)
        elif (k, v) == ("SYM", "("):
            self.cond()
            self.expect(")")
        elif (k, v) == ("SYM", "["):
            self.emit(VEC, self.args("]"))
        elif (k, v) == ("SYM", "-"):
            self.atom()
            self.emit(NEG)
        else:
            raise SyntaxError(f"beklenmeyen '{v}'")

NAMES = ["PUSH","LOAD","STORE","ADD","SUB","MUL","DIV","VEC","CALL","PRINT","NEG","JMP","JZ","LT","GT","EQ","LE","GE","NE","RET","DIM","ALOAD","ASTORE","PDIM","I8DIM","NOKTA4","MATVEC4","KATMAN4F","KAT2","YUKLE","PRINTS","PUTB","MATMUL4","SMATVEC4","TOPK","MATVEC4E","HDIM","P8DIM","MATVEC8","MATMUL8","FDIM","TR_OP","TR_EXPR"]
TABLO = [-127, -98, -76, -58, -41, -26, -13, 0, 13, 26, 41, 58, 76, 98, 127, 0]
CMPS = {"<": LT, ">": GT, "==": EQ, "<=": LE, ">=": GE, "!=": NE}

def idiv(x, y):
    if isinstance(x, int) and isinstance(y, int):
        if y == 0:
            raise ValueError("sifira bolme")
        q = abs(x) // abs(y)
        return q if (x < 0) == (y < 0) else -q
    return x / y

def bc(f, a, b):
    la, lb = isinstance(a, list), isinstance(b, list)
    if la and lb:
        if len(a) != len(b):
            raise ValueError("vektor boyutlari uyusmuyor")
        return [f(x, y) for x, y in zip(a, b)]
    if la:
        return [f(x, b) for x in a]
    if lb:
        return [f(a, y) for y in b]
    return f(a, b)

BUILTINS = {
    "topla": lambda v: sum(v),
    "nokta": lambda a, b: sum(bc(lambda x, y: x * y, a, b)),
    "uzunluk": lambda v: len(v),
    "int": lambda x: int(x),
    "float": lambda x: float(x),
}

random.seed(1)

def f16(v):
    return struct.unpack("e", struct.pack("e", v))[0]

class Q15:
    """High-level uniform -7..+7 prototype quantizer for VM built-in `kuantla()`.

    Note: The production model pipeline (`nicem.py`, `disa.py`, `model.q15`,
    `nokta4`, `matvec4*`, `matmul4*`, `smatvec4s`, `matvec4e`) still exposes
    15 legal language states -7..+7 (stored as nibbles 0..14; 15 is reserved),
    but decodes nibbles through the non-uniform 15-entry inner table `TABLO`.
    """
    def __init__(self, W):
        self.rows, self.cols = len(W), len(W[0])
        if self.cols % 32:
            raise ValueError("sutun sayisi 32 nin kati olmali")
        self.scales, self.data = [], bytearray()
        for row in W:
            for b in range(0, self.cols, 32):
                blk = row[b:b + 32]
                m = max(abs(v) for v in blk)
                sc = f16(m / 7) or 1.0
                self.scales.append(sc)
                q = [max(-7, min(7, round(v / sc))) + 7 for v in blk]
                for i in range(0, 32, 2):
                    self.data.append((q[i] << 4) | q[i + 1])

    def nbytes(self):
        return len(self.data) + 2 * len(self.scales)

    def matvec(self, x):
        if len(x) != self.cols:
            raise ValueError("vektor boyutu matrisle uyusmuyor")
        nb, out = self.cols // 32, []
        for r in range(self.rows):
            acc = 0.0
            for b in range(nb):
                off, xo, s = (r * nb + b) * 16, b * 32, 0
                for i in range(16):
                    byte = self.data[off + i]
                    s += ((byte >> 4) - 7) * x[xo + 2 * i] + ((byte & 15) - 7) * x[xo + 2 * i + 1]
                acc += s * self.scales[r * nb + b]
            out.append(acc)
        return out

    def __repr__(self):
        return f"q15[{self.rows}x{self.cols}]"

def _mm(W, x):
    if isinstance(W, Q15):
        return W.matvec(x)
    return [sum(a * b for a, b in zip(r, x)) for r in W]

def _rast(*d):
    if len(d) == 1:
        return [random.gauss(0, 1) for _ in range(d[0])]
    return [[random.gauss(0, 0.02) for _ in range(d[1])] for _ in range(d[0])]

def _hata(a, b):
    num = math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))
    return num / math.sqrt(sum(x * x for x in a))

BUILTINS.update({
    "matmul": _mm,
    "kuantla": Q15,
    "bayt": lambda q: q.nbytes(),
    "boyut16": lambda W: len(W) * len(W[0]) * 2,
    "rastgele": _rast,
    "hata": _hata,
})

class VM:
    def __init__(self, funcs=None):
        self.st, self.env, self.arrs, self.paks, self.p8s, self.f32s, self.i8s, self.halfs = [], {}, {}, {}, {}, {}, set(), set()
        self.glob, self.funcs, self.frames = self.env, funcs or {}, []
        self._tok = None
        self.reset_metrics()
        # JUMP TABLE: opcode numarasi -> dogrudan fonksiyon
        self.table = [self.push, self.load, self.store, self.add, self.sub,
                      self.mul, self.div, self.vec, self.call, self.show, self.neg,
                      self.jmp, self.jz, self.lt, self.gt, self.eq, self.le, self.ge, self.ne, self.ret,
                      self.dim, self.aload, self.astore, self.pdim, self.i8dim, self.nokta4, self.matvec4, self.katman4f, self.kat2, self.yukle, self.prints, self.putb,
                      self.matmul4, self.smatvec4, self.topk, self.matvec4e, self.hdim,
                      self.p8dim, self.matvec8, self.matmul8,
                      self.fdim, self.tr_op, self.tr_expr]

    def reset_metrics(self):
        self.metrics = {
            "weight_bytes_read": 0,
            "weight_bytes_skipped": 0,
            "scale_bytes_read": 0,
            "scale_bytes_skipped": 0,
            "act_bytes_read": 0,
            "act_bytes_written": 0,
            "mac_ops": 0,
            "mac_ops_skipped": 0,
            "nonzero_acts": 0,
            "total_acts": 0,
            "kernel_calls": {},
        }

    def _bump(self, name):
        kc = self.metrics["kernel_calls"]
        kc[name] = kc.get(name, 0) + 1

    def run(self, code):
        self.pc, n = 0, len(code)
        # Top-level scalar names are module globals and begin at zero in both VM and native code.
        fn_regions = set()
        for entry, _params in self.funcs.values():
            if isinstance(entry, int) and 0 < entry <= n:
                skip_op, end = code[entry - 1]
                if skip_op == JMP and isinstance(end, int) and entry < end <= n:
                    fn_regions.update(range(entry - 1, end))
        for i, (op, name) in enumerate(code):
            if i not in fn_regions and op == STORE:
                self.glob.setdefault(name, 0)
        while self.pc < n:
            op, arg = code[self.pc]
            self.pc += 1
            self.table[op](arg)

    def push(self, a): self.st.append(a)
    def load(self, a):
        if a in self.env:
            self.st.append(self.env[a])
        elif a in self.glob:
            self.st.append(self.glob[a])
        else:
            raise NameError(f"'{a}' tanimli degil")
    def store(self, a): self.env[a] = self.st.pop()
    def binop(self, f):
        b, a = self.st.pop(), self.st.pop()
        self.st.append(bc(f, a, b))
    def add(self, a): self.binop(lambda x, y: x + y)
    def sub(self, a): self.binop(lambda x, y: x - y)
    def mul(self, a): self.binop(lambda x, y: x * y)
    def div(self, a): self.binop(idiv)
    def neg(self, a): self.st.append(bc(lambda x, y: x * y, self.st.pop(), -1))
    def dim(self, a):
        self.arrs[a[0]] = [0] * a[1]
    def chk(self, a, i):
        if a in self.arrs:
            arr = self.arrs[a]
        elif a in self.env and isinstance(self.env[a], (list, _array.array)):
            arr = self.env[a]
        elif a in self.glob and isinstance(self.glob[a], (list, _array.array)):
            arr = self.glob[a]
        else:
            raise NameError("dizi degil: " + a)
        if not isinstance(i, int) or i < 0 or i >= len(arr):
            raise ValueError("indeks sinir disi: " + a + "[" + str(i) + "]")
        return arr
    def i8dim(self, a):
        self.arrs[a[0]] = [0] * a[1]
        self.i8s.add(a[0])
    def hdim(self, a):
        self.arrs[a[0]] = _array.array("H", bytes(2 * a[1]))
        self.halfs.add(a[0])
    def nokta4(self, a):
        xo = self.st.pop()
        o = self.st.pop()
        n = self.st.pop()
        w, x = a
        if w not in self.paks or x not in self.i8s:
            raise NameError("nokta4(paket, int8, n) bekleniyordu")
        pw, nw = self.paks[w]
        xs = self.arrs[x]
        if not isinstance(n, int) or n <= 0 or n % 32 or n > len(xs) or n > 1048576 or not isinstance(o, int) or o < 0 or o % 32 or o + n > nw or not isinstance(xo, int) or xo < 0 or xo + n > len(xs):
            raise ValueError("nokta4: n sinir disi")
        self._bump("nokta4")
        self.metrics["weight_bytes_read"] += n // 2
        self.metrics["act_bytes_read"] += n
        self.metrics["mac_ops"] += n
        t = 0
        for i in range(n):
            j = o + i
            q = (pw[(j >> 5) * 16 + (j & 15)] >> (4 * ((j >> 4) & 1))) & 15
            t += TABLO[q] * xs[xo + i]
        self.st.append(t)
    def yukle(self, a):
        import hashlib
        fn, hx, names = a
        if len(hx) != 64 or any(c not in "0123456789abcdef" for c in hx):
            raise ValueError("yukle: hash 64 haneli kucuk harf sha256 olmali")
        if len(set(names)) != len(names):
            raise ValueError("yukle: ayni hedef iki kez yazilmis")
        sizes = []
        for nm in names:
            if nm in self.paks:
                sizes.append(pack_bytes(self.paks[nm][1]))
            elif nm in self.p8s:
                sizes.append(self.p8s[nm][1])
            elif nm in self.halfs:
                sizes.append(2 * len(self.arrs[nm]))
            elif nm in self.arrs and nm not in self.i8s:
                sizes.append(4 * len(self.arrs[nm]))
            else:
                raise NameError("yukle: hedef paket ya da dizi olmali: " + nm)
        top = sum(sizes)
        try:
            with open(fn, "rb") as f:
                data = f.read(top + 1)
        except OSError:
            raise ValueError("yukle: dosya acilamadi: " + fn)
        if len(data) != top:
            raise ValueError("yukle: boyut uyusmuyor")
        if hashlib.sha256(data).hexdigest() != hx:
            raise ValueError("yukle: hash tutmuyor")
        off = 0
        for nm, sz in zip(names, sizes):
            if nm in self.paks:
                block = data[off:off + sz]
                if any((b & 15) == 15 or (b >> 4) == 15 for b in block):
                    raise ValueError("load: packed payload contains reserved code 15")
            off += sz
        o = 0
        for nm, sz in zip(names, sizes):
            if nm in self.paks:
                if len(self.paks[nm][0]) != sz:
                    raise ValueError("yukle: paket bellegi beklenen boyutta degil")
                self.paks[nm][0][:] = data[o:o + sz]
            elif nm in self.p8s:
                if len(self.p8s[nm][0]) != sz:
                    raise ValueError("yukle: paket8 bellegi beklenen boyutta degil")
                self.p8s[nm][0][:] = data[o:o + sz]
            elif nm in self.halfs:
                ha = _array.array("H")
                ha.frombytes(data[o:o + sz])
                if sys.byteorder != "little":
                    ha.byteswap()
                self.arrs[nm] = ha
            else:
                ar = self.arrs[nm]
                for i in range(len(ar)):
                    ar[i] = int.from_bytes(data[o + 4 * i:o + 4 * i + 4], "little", signed=True)
            o += sz
    def putb(self, a):
        v = self.st.pop()
        if not isinstance(v, int) or v < 0 or v > 255:
            raise ValueError("putb: 0..255 olmali")
        sys.stdout.flush()
        sys.stdout.buffer.write(bytes([v]))
        sys.stdout.buffer.flush()
    def prints(self, a):
        sys.stdout.write(a)
    def matvec4(self, a):
        tt = self.st.pop()
        kk = self.st.pop()
        rr = self.st.pop()
        tags = set(a[4:])
        flt = "f" in tags
        prs = "s" in tags
        s64 = "64" in tags
        blk = 64 if s64 else 32
        w, x, sc, y = a[:4]
        if w not in self.paks or x not in self.i8s or sc not in self.arrs or y not in self.arrs or sc in self.i8s or y in self.i8s:
            raise NameError("matvec4(paket, int8, dizi, dizi, R, K) bekleniyordu")
        pw, nw = self.paks[w]
        xs = self.arrs[x]
        ss = self.arrs[sc]
        ys = self.arrs[y]
        if not isinstance(rr, int) or not isinstance(kk, int) or rr <= 0 or rr > 1048576 or kk <= 0 or kk % blk or kk > 1048576 or kk > len(xs) or kk > blk * len(ss) or rr > len(ys) or rr * kk > nw or rr * kk > 0x7FFFFFFF or not isinstance(tt, int) or tt < 0 or tt > 8:
            raise ValueError("matvec4: sinir disi")
        if prs and rr * kk > blk * len(ss):
            raise ValueError("matvec4: sinir disi")
        nm = ("matvec4s" if prs else "matvec4f" if flt else "matvec4") + ("64" if s64 else "")
        self._bump(nm)
        nb = kk // blk
        self.metrics["weight_bytes_read"] += rr * kk // 2
        self.metrics["scale_bytes_read"] += (rr * nb if prs else nb) * (2 if flt else 8)
        self.metrics["act_bytes_read"] += kk
        self.metrics["mac_ops"] += rr * kk
        self.metrics["total_acts"] += kk
        self.metrics["nonzero_acts"] += sum(1 for v in xs[:kk] if v != 0)
        if flt:
            self.mvf(pw, xs, ss, ys, rr, kk, prs, blk=blk)
            return
        for r in range(rr):
            acc = 0
            for b in range(kk // 32):
                q = 0
                for i in range(32):
                    j = r * kk + b * 32 + i
                    c = (pw[(j >> 5) * 16 + (j & 15)] >> (4 * ((j >> 4) & 1))) & 15
                    q += TABLO[c] * xs[b * 32 + i]
                acc += ss[b] * q
            acc &= 0xFFFFFFFF
            if acc >= 0x80000000:
                acc -= 0x100000000
            ys[r] = acc
    def mvf(self, pw, xs, ss, ys, rr, kk, prs=False, w_off=0, x_off=0, s_off=0, y_off=0, blk=32):
        nb_s = kk // blk
        if prs and rr * nb_s > (len(ss) - s_off):
            raise ValueError("matvec4: sinir disi")
        if prs:
            try:
                import jy_rt
                if jy_rt.matvec4s(pw, xs, ss, ys, rr, kk, blk=blk, w_off=w_off, x_off=x_off, s_off=s_off, y_off=y_off):
                    return
            except ImportError:
                pass
        import numpy as np
        f32 = np.float32
        nb = kk // 32
        rep = blk // 32
        tab = np.array(TABLO, dtype=np.int64)
        w_bytes = rr * kk // 2
        pwa = np.frombuffer(bytes(pw[w_off:w_off + w_bytes]), dtype=np.uint8).astype(np.int64)
        xa = np.array(list(xs[x_off:x_off + kk]), dtype=np.int64)
        sc_cnt = nb_s * (rr if prs else 1)
        sa = np.array([int(v) & 0xFFFF for v in ss[s_off:s_off + sc_cnt]], dtype=np.uint16).view(np.float16).astype(f32)
        qn = nb // 4
        with np.errstate(all="ignore"):
            for r in range(rr):
                j = np.arange(r * kk, (r + 1) * kk)
                c = (pwa[(j >> 5) * 16 + (j & 15)] >> (4 * ((j >> 4) & 1))) & 15
                p = (tab[c] * xa).reshape(nb, 2, 4, 4).sum(axis=(1, 3))
                s_row = sa[r * nb_s:(r + 1) * nb_s] if prs else sa
                if rep > 1:
                    s_row = np.repeat(s_row, rep)
                m = p.astype(f32) * s_row[:, None]
                acc = [np.zeros(4, dtype=f32) for _ in range(4)]
                for b in range(nb):
                    k = b % 4 if b < 4 * qn else 0
                    acc[k] = acc[k] + m[b]
                v = (acc[0] + acc[1]) + (acc[2] + acc[3])
                t = (v[0] + v[1]) + (v[2] + v[3])
                if t != t:
                    o = 0
                elif t >= 2147483648.0:
                    o = 2147483647
                elif t <= -2147483648.0:
                    o = -2147483648
                else:
                    o = int(np.rint(t))
                ys[y_off + r] = o

    def matmul4(self, a):
        tt = self.st.pop()
        bb = self.st.pop()
        kk = self.st.pop()
        rr = self.st.pop()
        tags = set(a[4:])
        prs = "s" in tags
        s64 = "64" in tags
        blk = 64 if s64 else 32
        w, x, sc, y = a[:4]
        if w not in self.paks or x not in self.i8s or sc not in self.arrs or y not in self.arrs or sc in self.i8s or y in self.i8s:
            raise NameError("matmul4s(paket, int8, dizi, dizi, R, K, B[, T]) bekleniyordu")
        pw, nw = self.paks[w]
        xs = self.arrs[x]
        ss = self.arrs[sc]
        ys = self.arrs[y]
        if (not isinstance(rr, int) or not isinstance(kk, int) or not isinstance(bb, int) or not isinstance(tt, int)
                or rr <= 0 or rr > 1048576 or kk <= 0 or kk % blk or kk > 1048576
                or bb <= 0 or bb > 1024 or tt < 0 or tt > 8
                or rr * kk > nw or rr * kk > 0x7FFFFFFF
                or bb * kk > len(xs) or bb * rr > len(ys)
                or (prs and rr * (kk // blk) > len(ss)) or (not prs and kk // blk > len(ss))):
            raise ValueError("matmul4: sinir disi")
        self._bump(("matmul4s" if prs else "matmul4f") + ("64" if s64 else ""))
        nb = kk // 32
        nb_s = kk // blk
        rep = blk // 32
        # Multi-token tiled matmul reads packed weights and scales ONCE per tile of B tokens (tile=4 in native kernel).
        tiles = (bb + 3) // 4
        self.metrics["weight_bytes_read"] += tiles * (rr * kk // 2)
        self.metrics["scale_bytes_read"] += tiles * ((rr * nb_s if prs else nb_s) * 2)
        self.metrics["act_bytes_read"] += bb * kk
        self.metrics["mac_ops"] += bb * rr * kk
        self.metrics["total_acts"] += bb * kk
        self.metrics["nonzero_acts"] += sum(1 for v in xs[:bb * kk] if v != 0)
        if prs:
            try:
                import jy_rt
                if jy_rt.matmul4s(pw, xs, ss, ys, rr, kk, bb, blk=blk):
                    return
            except ImportError:
                pass
        import numpy as np
        f32 = np.float32
        tab = np.array(TABLO, dtype=np.int64)
        pwa = np.frombuffer(bytes(pw[:rr * kk // 2]), dtype=np.uint8).astype(np.int64)
        xa = np.array(list(xs[:bb * kk]), dtype=np.int64).reshape(bb, kk)
        sc_cnt = nb_s * (rr if prs else 1)
        sa = np.array([int(v) & 0xFFFF for v in ss[:sc_cnt]], dtype=np.uint16).view(np.float16).astype(f32)
        qn = nb // 4
        with np.errstate(all="ignore"):
            for r in range(rr):
                j = np.arange(r * kk, (r + 1) * kk)
                c = (pwa[(j >> 5) * 16 + (j & 15)] >> (4 * ((j >> 4) & 1))) & 15
                w_row = tab[c]
                s_row = sa[r * nb_s:(r + 1) * nb_s] if prs else sa
                if rep > 1:
                    s_row = np.repeat(s_row, rep)
                p = (w_row[None, :] * xa).reshape(bb, nb, 2, 4, 4).sum(axis=(2, 4))
                m = p.astype(f32) * s_row[None, :, None]
                for t_idx in range(bb):
                    acc = [np.zeros(4, dtype=f32) for _ in range(4)]
                    for b in range(nb):
                        slot = b % 4 if b < 4 * qn else 0
                        acc[slot] = acc[slot] + m[t_idx, b]
                    v = (acc[0] + acc[1]) + (acc[2] + acc[3])
                    tot = (v[0] + v[1]) + (v[2] + v[3])
                    if tot != tot:
                        o = 0
                    elif tot >= 2147483648.0:
                        o = 2147483647
                    elif tot <= -2147483648.0:
                        o = -2147483648
                    else:
                        o = int(np.rint(tot))
                    ys[t_idx * rr + r] = o

    def smatvec4(self, a):
        kk = self.st.pop()
        rr = self.st.pop()
        wc, x, ac, y = a[:4]
        s64 = "64" in a[4:]
        blk = 64 if s64 else 32
        if wc not in self.paks or x not in self.i8s or ac not in self.arrs or y not in self.arrs or ac in self.i8s or y in self.i8s:
            raise NameError("smatvec4s(paket, int8, dizi, dizi, R, K) bekleniyordu")
        pw, nw = self.paks[wc]
        xs = self.arrs[x]
        ss = self.arrs[ac]
        ys = self.arrs[y]
        if (not isinstance(rr, int) or not isinstance(kk, int)
                or rr <= 0 or rr % blk or rr > 1048576
                or kk <= 0 or kk > 1048576
                or rr * kk > nw or rr * kk > 0x7FFFFFFF
                or kk > len(xs) or rr > len(ys)
                or kk * (rr // blk) > len(ss)):
            raise ValueError("smatvec4s: sinir disi")
        self._bump("smatvec4s64" if s64 else "smatvec4s")
        try:
            import jy_rt
            if jy_rt.smatvec4s(pw, xs, ss, ys, rr, kk, blk=blk):
                nz = sum(1 for v in xs[:kk] if v != 0)
                col_bytes = rr // 2
                nb_s = rr // blk
                self.metrics["weight_bytes_read"] += nz * col_bytes
                self.metrics["weight_bytes_skipped"] += (kk - nz) * col_bytes
                self.metrics["scale_bytes_read"] += nz * nb_s * 2
                self.metrics["scale_bytes_skipped"] += (kk - nz) * nb_s * 2
                self.metrics["act_bytes_read"] += kk
                self.metrics["mac_ops"] += nz * rr
                self.metrics["mac_ops_skipped"] += (kk - nz) * rr
                self.metrics["total_acts"] += kk
                self.metrics["nonzero_acts"] += nz
                return
        except ImportError:
            pass
        import numpy as np
        f32 = np.float32
        nb_col = rr // 32
        nb_s = rr // blk
        rep = blk // 32
        col_bytes = rr // 2
        acc = np.zeros(rr, dtype=f32)
        tab = np.array(TABLO, dtype=np.int64)
        nz = 0
        with np.errstate(all="ignore"):
            for k in range(kk):
                xv = int(xs[k])
                if xv == 0:
                    continue
                nz += 1
                coff = k * col_bytes
                soff = k * nb_s
                cb = np.frombuffer(bytes(pw[coff:coff + col_bytes]), dtype=np.uint8)
                lo = tab[(cb & 15).astype(np.int64)]
                hi = tab[((cb >> 4) & 15).astype(np.int64)]
                w_col = np.stack((lo.reshape(nb_col, 16), hi.reshape(nb_col, 16)), axis=1).reshape(nb_col, 32)
                s_col = np.array([int(v) & 0xFFFF for v in ss[soff:soff + nb_s]], dtype=np.uint16).view(np.float16).astype(f32)
                if rep > 1:
                    s_col = np.repeat(s_col, rep)
                sc_eff = (f32(xv) * s_col).astype(f32)[:, None]
                acc = (acc + (w_col.astype(f32) * sc_eff).reshape(rr)).astype(f32)
        self.metrics["act_bytes_read"] += kk
        self.metrics["total_acts"] += kk
        self.metrics["nonzero_acts"] += nz
        self.metrics["weight_bytes_read"] += nz * col_bytes
        self.metrics["weight_bytes_skipped"] += (kk - nz) * col_bytes
        self.metrics["scale_bytes_read"] += nz * nb_s * 2
        self.metrics["scale_bytes_skipped"] += (kk - nz) * nb_s * 2
        self.metrics["mac_ops"] += nz * rr
        self.metrics["mac_ops_skipped"] += (kk - nz) * rr
        for r in range(rr):
            t = acc[r]
            if t != t:
                o = 0
            elif t >= 2147483648.0:
                o = 2147483647
            elif t <= -2147483648.0:
                o = -2147483648
            else:
                o = int(np.rint(t))
            ys[r] = o

    def topk(self, a):
        kk = self.st.pop()
        nn = self.st.pop()
        mode, scores, idx_name, vals_name = a
        ok = lambda nm: nm in self.arrs and nm not in self.i8s
        if not ok(scores) or not ok(idx_name) or not ok(vals_name):
            raise NameError("topk(dizi, dizi, dizi, n, k) bekleniyordu")
        sc = self.arrs[scores]
        ix = self.arrs[idx_name]
        vl = self.arrs[vals_name]
        if (not isinstance(nn, int) or not isinstance(kk, int)
                or nn <= 0 or nn > 1048576 or nn > len(sc)
                or kk <= 0 or kk > 32 or kk > nn or kk > len(ix) or kk > len(vl)):
            raise ValueError("topk: sinir disi")
        self._bump("topkf" if mode == "f" else "topk")
        if mode == "f":
            def fkey(v):
                u = int(v) & 0xFFFFFFFF
                f = struct.unpack("<f", struct.pack("<I", u))[0]
                if f != f:
                    raise ValueError("topkf: sonlu degil")
                return f
            items = [(fkey(sc[i]), -i, i, int(sc[i])) for i in range(nn)]
        else:
            items = [(int(sc[i]), -i, i, int(sc[i])) for i in range(nn)]
        items.sort(reverse=True)
        for j in range(kk):
            ix[j] = items[j][2]
            vl[j] = items[j][3]

    def matvec4e(self, a):
        ne = self.st.pop()
        eid = self.st.pop()
        kk = self.st.pop()
        rr = self.st.pop()
        w, x, sc, y = a[:4]
        s64 = "64" in a[4:]
        blk = 64 if s64 else 32
        if w not in self.paks or x not in self.i8s or sc not in self.arrs or y not in self.arrs or sc in self.i8s or y in self.i8s:
            raise NameError("matvec4e(paket, int8, dizi, dizi, R, K, eid, ne) bekleniyordu")
        pw, nw = self.paks[w]
        xs = self.arrs[x]
        ss = self.arrs[sc]
        ys = self.arrs[y]
        if (not isinstance(rr, int) or not isinstance(kk, int) or not isinstance(eid, int) or not isinstance(ne, int)
                or rr <= 0 or rr > 1048576 or kk <= 0 or kk % blk or kk > 1048576
                or ne <= 0 or eid < 0 or eid >= ne
                or kk > len(xs) or rr > len(ys)
                or ne * rr * kk > nw or ne * rr * kk > 0x7FFFFFFFFFFFFFFF
                or ne * rr * (kk // blk) > len(ss)):
            raise ValueError("matvec4e: sinir disi")
        self._bump("matvec4e64" if s64 else "matvec4e")
        nb = kk // blk
        exp_w_bytes = rr * kk // 2
        exp_sc = rr * nb
        self.metrics["weight_bytes_read"] += exp_w_bytes
        self.metrics["weight_bytes_skipped"] += (ne - 1) * exp_w_bytes
        self.metrics["scale_bytes_read"] += exp_sc * 2
        self.metrics["scale_bytes_skipped"] += (ne - 1) * exp_sc * 2
        self.metrics["act_bytes_read"] += kk
        self.metrics["mac_ops"] += rr * kk
        self.metrics["total_acts"] += kk
        self.metrics["nonzero_acts"] += sum(1 for v in xs[:kk] if v != 0)
        self.mvf(pw, xs, ss, ys, rr, kk, prs=True, w_off=eid * exp_w_bytes, s_off=eid * exp_sc, blk=blk)
    def katman4f(self, a):
        import numpy as np
        f32 = np.float32
        rr = self.st.pop()
        y, bi, sx, xo = a
        if y not in self.arrs or bi not in self.arrs or sx not in self.arrs or xo not in self.i8s or y in self.i8s or bi in self.i8s or sx in self.i8s:
            raise NameError("katman4f(dizi, dizi, dizi, int8, R) bekleniyordu")
        ys, bs, ss, xs = self.arrs[y], self.arrs[bi], self.arrs[sx], self.arrs[xo]
        if not isinstance(rr, int) or rr <= 0 or rr % 16 or rr > len(ys) or rr > len(bs) or rr > len(xs) or len(ss) < 1:
            raise ValueError("katman4f: sinir disi")
        with np.errstate(all="ignore"):
            si = np.array([int(ss[0]) & 0xFFFFFFFF], dtype=np.uint32).view(f32)[0]
            bia = np.array([int(v) & 0xFFFFFFFF for v in bs[:rr]], dtype=np.uint32).view(f32)
            yy = np.array([int(v) for v in ys[:rr]], dtype=np.int64).astype(np.int32).astype(f32)
            v = yy * (si / f32(127)) + bia
            if not np.isfinite(si) or not np.isfinite(v).all():
                raise ValueError("katman4f: sonlu degil")
            r = np.maximum(v, f32(0))
            so = np.abs(r).max() / f32(127)
            if so == 0:
                so = f32(1)
            q = np.clip(np.rint(r / so), -127, 127).astype(np.int64)
            so = f32(so)
        self._bump("katman4f")
        self.metrics["act_bytes_read"] += rr * 4
        self.metrics["act_bytes_written"] += rr
        for i in range(rr):
            xs[i] = int(q[i])
        ss[0] = int(np.array([so], dtype=f32).view(np.int32)[0])
    def kat2(self, a):
        import numpy as np
        f32 = np.float32
        rr = self.st.pop()
        ok = lambda n: n in self.arrs and n not in self.i8s
        if a[0] == "n":
            xf, sx, xo = a[1:]
            if not ok(xf) or not ok(sx) or xo not in self.i8s:
                raise NameError("nicemle4f(dizi, dizi, int8, R) bekleniyordu")
            xs, ss, oo = self.arrs[xf], self.arrs[sx], self.arrs[xo]
            if not isinstance(rr, int) or rr <= 0 or rr % 16 or rr > len(xs) or rr > len(oo) or len(ss) < 1:
                raise ValueError("nicemle4f: sinir disi")
            with np.errstate(all="ignore"):
                x = np.array([int(v) & 0xFFFFFFFF for v in xs[:rr]], dtype=np.uint32).view(f32)
                if not np.isfinite(x).all():
                    raise ValueError("nicemle4f: sonlu degil")
                so = np.abs(x).max() / f32(127)
                if so == 0:
                    so = f32(1)
                q = np.clip(np.rint(x / so), -127, 127).astype(np.int64)
                so = f32(so)
            self._bump("nicemle4f")
            self.metrics["act_bytes_read"] += rr * 4
            self.metrics["act_bytes_written"] += rr
            for i in range(rr):
                oo[i] = int(q[i])
            ss[0] = int(np.array([so], dtype=f32).view(np.int32)[0])
        else:
            y, bi, sx, lg = a[1:]
            if not ok(y) or not ok(bi) or not ok(sx) or not ok(lg):
                raise NameError("cikti4f(dizi, dizi, dizi, dizi, R) bekleniyordu")
            ys, bs, ss, ls = self.arrs[y], self.arrs[bi], self.arrs[sx], self.arrs[lg]
            if not isinstance(rr, int) or rr <= 0 or rr % 16 or rr > len(ys) or rr > len(bs) or rr > len(ls) or len(ss) < 1:
                raise ValueError("cikti4f: sinir disi")
            with np.errstate(all="ignore"):
                si = np.array([int(ss[0]) & 0xFFFFFFFF], dtype=np.uint32).view(f32)[0]
                bia = np.array([int(v) & 0xFFFFFFFF for v in bs[:rr]], dtype=np.uint32).view(f32)
                yy = np.array([int(v) for v in ys[:rr]], dtype=np.int64).astype(np.int32).astype(f32)
                v = (yy * (si / f32(127)) + bia).astype(f32)
                if not np.isfinite(si) or not np.isfinite(v).all():
                    raise ValueError("cikti4f: sonlu degil")
                vb = v.view(np.int32)
            self._bump("cikti4f")
            self.metrics["act_bytes_read"] += rr * 4
            self.metrics["act_bytes_written"] += rr * 4
            for i in range(rr):
                ls[i] = int(vb[i])
    def p8dim(self, a):
        self.p8s[a[0]] = (bytearray(a[1]), a[1])
    def _mv8_core(self, pw, xs, ss, ys, rr, kk, bb, row_sc):
        import numpy as np
        f32 = np.float32
        W = np.frombuffer(bytes(pw[:rr * kk]), dtype=np.int8).reshape(rr, kk)
        X = np.array(list(xs[:bb * kk]), dtype=np.int8).reshape(bb, kk)
        if row_sc:
            sf = np.array([int(v) & 0xFFFF for v in ss[:rr]], dtype=np.uint16).view(np.float16).astype(f32)
            with np.errstate(all="ignore"):
                acc = (X.astype(np.int32) @ W.astype(np.int32).T).astype(f32)
                y = acc * sf[None, :]
                for t in range(bb):
                    for r in range(rr):
                        v = y[t, r]
                        ys[t * rr + r] = 0 if v != v else (2147483647 if v >= 2147483648.0 else (-2147483648 if v <= -2147483648.0 else int(np.rint(v))))
            self.metrics["scale_bytes_read"] += rr * 2
        else:
            ng = kk // 64
            sf = np.array([int(v) & 0xFFFF for v in ss[:rr * ng]], dtype=np.uint16).view(np.float16).astype(f32).reshape(rr, ng)
            Wb = W.astype(np.int32).reshape(rr, ng, 4, 4, 4)
            with np.errstate(all="ignore"):
                for t in range(bb):
                    xt = X[t].astype(np.int32).reshape(1, ng, 4, 4, 4)
                    acc4 = np.zeros((rr, 4), dtype=f32)
                    for bi in range(ng):
                        d4 = np.sum(Wb[:, bi] * xt[:, bi], axis=(1, 3)).astype(f32)
                        acc4 = (acc4.astype(np.float64) + d4.astype(np.float64) * sf[:, bi:bi + 1].astype(np.float64)).astype(f32)
                    vf = ((acc4[:, 0] + acc4[:, 1]).astype(f32) + (acc4[:, 2] + acc4[:, 3]).astype(f32))
                    for r in range(rr):
                        v = vf[r]
                        ys[t * rr + r] = 0 if v != v else (2147483647 if v >= 2147483648.0 else (-2147483648 if v <= -2147483648.0 else int(np.rint(v))))
            self.metrics["scale_bytes_read"] += rr * ng * 2
        self.metrics["weight_bytes_read"] += rr * kk
        self.metrics["act_bytes_read"] += bb * kk
        self.metrics["act_bytes_written"] += bb * rr * 4
        self.metrics["mac_ops"] += bb * rr * kk
    def matvec8(self, a):
        tt = self.st.pop(); kk = self.st.pop(); rr = self.st.pop()
        row_sc = "r" in a[4:]; w, x, sc, y = a[:4]
        if w not in self.p8s or x not in self.i8s or sc not in self.arrs or y not in self.arrs or sc in self.i8s or y in self.i8s:
            raise NameError("matvec8(paket8, int8, yarim/dizi, dizi, R, K[, T]) bekleniyordu")
        pw, nw = self.p8s[w]; xs, ss, ys = self.arrs[x], self.arrs[sc], self.arrs[y]
        need_s = rr if row_sc else rr * (kk // 64)
        if not isinstance(rr, int) or not isinstance(kk, int) or rr <= 0 or rr > 1048576 or kk <= 0 or kk % 64 or kk > 1048576 or kk > len(xs) or rr > len(ys) or rr * kk > nw or rr * kk > 0x7FFFFFFF or need_s > len(ss) or not isinstance(tt, int) or tt < 0 or tt > 8:
            raise ValueError("matvec8: sinir disi")
        self._bump("matvec8r" if row_sc else "matvec8s64")
        self._mv8_core(pw, xs, ss, ys, rr, kk, 1, row_sc)
    def matmul8(self, a):
        tt = self.st.pop(); bb = self.st.pop(); kk = self.st.pop(); rr = self.st.pop()
        row_sc = "r" in a[4:]; w, x, sc, y = a[:4]
        if w not in self.p8s or x not in self.i8s or sc not in self.arrs or y not in self.arrs or sc in self.i8s or y in self.i8s:
            raise NameError("matmul8(paket8, int8, yarim/dizi, dizi, R, K, B[, T]) bekleniyordu")
        pw, nw = self.p8s[w]; xs, ss, ys = self.arrs[x], self.arrs[sc], self.arrs[y]
        need_s = rr if row_sc else rr * (kk // 64)
        if not isinstance(rr, int) or not isinstance(kk, int) or not isinstance(bb, int) or bb <= 0 or bb > 1024 or rr <= 0 or rr > 1048576 or kk <= 0 or kk % 64 or kk > 1048576 or bb * kk > len(xs) or bb * rr > len(ys) or rr * kk > nw or rr * kk > 0x7FFFFFFF or need_s > len(ss) or not isinstance(tt, int) or tt < 0 or tt > 8:
            raise ValueError("matmul8: sinir disi")
        self._bump("matmul8r" if row_sc else "matmul8s64")
        self._mv8_core(pw, xs, ss, ys, rr, kk, bb, row_sc)
    def pdim(self, a):
        # Canonical code 7 in both nibbles represents the language value zero.
        self.paks[a[0]] = (bytearray([0x77]) * pack_bytes(a[1]), a[1])
    def ploc(self, a, i):
        p, n = self.paks[a]
        if not isinstance(i, int) or i < 0 or i >= n:
            raise ValueError("indeks sinir disi: " + a + "[" + str(i) + "]")
        return p, (i >> 5) * 16 + (i & 15), 4 * ((i >> 4) & 1)
    def aload(self, a):
        i = self.st.pop()
        if a in self.paks:
            p, b, sh = self.ploc(a, i)
            q = (p[b] >> sh) & 15
            if q == 15:
                raise ValueError("packed read: reserved code 15 is invalid")
            self.st.append(q - 7)
        elif a in self.p8s:
            p, n = self.p8s[a]
            if not isinstance(i, int) or i < 0 or i >= n:
                raise ValueError("indeks sinir disi: " + a + "[" + str(i) + "]")
            v = p[i]
            self.st.append(v - 256 if v >= 128 else v)
        elif a in self.f32s:
            p, n = self.f32s[a]
            if not isinstance(i, int) or i < 0 or i >= n:
                raise ValueError("indeks sinir disi: " + a + "[" + str(i) + "]")
            self.st.append(p[i])
        else:
            self.st.append(self.chk(a, i)[i])
    def astore(self, a):
        v = self.st.pop()
        i = self.st.pop()
        if a in self.paks:
            if not isinstance(v, int) or v < -7 or v > 7:
                raise ValueError("paket degeri -7..+7 olmali")
            p, b, sh = self.ploc(a, i)
            p[b] = (p[b] & (0xF0 >> sh)) | ((v + 7) << sh)
        elif a in self.p8s:
            p, n = self.p8s[a]
            if not isinstance(i, int) or i < 0 or i >= n:
                raise ValueError("indeks sinir disi: " + a + "[" + str(i) + "]")
            if not isinstance(v, int) or v < -128 or v > 127:
                raise ValueError("paket8 degeri -128..127 olmali")
            p[i] = v & 255
        elif a in self.f32s:
            p, n = self.f32s[a]
            if not isinstance(i, int) or i < 0 or i >= n:
                raise ValueError("indeks sinir disi: " + a + "[" + str(i) + "]")
            p[i] = struct.unpack("<f", struct.pack("<f", float(v)))[0]
        else:
            if a in self.i8s and (not isinstance(v, int) or v < -128 or v > 127):
                raise ValueError("int8 degeri -128..127 olmali")
            if a in self.halfs and (not isinstance(v, int) or v < 0 or v > 65535):
                raise ValueError("half degeri 0..65535 olmali")
            self.chk(a, i)[i] = v
    def vec(self, n):
        items = [self.st.pop() for _ in range(n)][::-1]
        self.st.append(items)
    def call(self, a):
        name, n = a
        args = [self.st.pop() for _ in range(n)][::-1]
        if name in BUILTINS:
            self.st.append(BUILTINS[name](*args))
            return
        if name not in self.funcs:
            raise NameError(f"'{name}' fonksiyonu yok")
        entry, params = self.funcs[name]
        if len(params) != n:
            raise ValueError(f"'{name}' {len(params)} arguman bekliyor, {n} verildi")
        if len(self.frames) > 500:
            raise ValueError("cok derin ozyineleme")
        self.frames.append((self.pc, self.env))
        self.env = dict(zip(params, args))
        self.pc = entry
    def jmp(self, a): self.pc = a
    def jz(self, a): self.pc = (a, self.pc)[bool(self.st.pop())]
    def cmp(self, f):
        b, a = self.st.pop(), self.st.pop()
        self.st.append(int(f(a, b)))
    def lt(self, a): self.cmp(lambda x, y: x < y)
    def gt(self, a): self.cmp(lambda x, y: x > y)
    def eq(self, a): self.cmp(lambda x, y: x == y)
    def le(self, a): self.cmp(lambda x, y: x <= y)
    def ge(self, a): self.cmp(lambda x, y: x >= y)
    def ne(self, a): self.cmp(lambda x, y: x != y)
    def fdim(self, a):
        self.f32s[a[0]] = ([0.0] * a[1], a[1])
    def tr_op(self, a):
        import time as _time, jy_tr_ops as T
        op, strs, ids, n_ex = a
        vals = [self.st.pop() for _ in range(n_ex)][::-1]
        if op == "dosya_oku":
            T.read_buf_bytes(self, ids[0], int(vals[0]), int(vals[1]), strs[0])
        elif op == "dosya_oku_sha":
            import hashlib as _hl
            hx = strs[1]
            if len(hx) != 64 or any(c not in "0123456789abcdef" for c in hx):
                raise ValueError("dosya_oku_sha: hash 64 haneli kucuk harf sha256 olmali")
            n_b, off_b = int(vals[0]), int(vals[1])
            if n_b < 0 or off_b < 0:
                raise ValueError("dosya_oku_sha: negatif boyut veya ofset")
            with open(strs[0], "rb") as _f:
                if off_b:
                    _f.seek(off_b)
                data = _f.read(n_b)
            if len(data) < n_b:
                raise ValueError(f"dosya_oku_sha: {strs[0]} kisa ({len(data)} < {n_b})")
            if _hl.sha256(data).hexdigest() != hx:
                raise ValueError("dosya_oku_sha: hash tutmuyor")
            nm = ids[0]
            if nm in self.p8s:
                buf, cap = self.p8s[nm]
                if n_b > cap: raise ValueError("dosya_oku_sha: sinir disi")
                buf[:n_b] = data
            elif nm in self.f32s:
                buf, cap = self.f32s[nm]
                if n_b % 4 or (n_b // 4) > cap: raise ValueError("dosya_oku_sha: sinir disi")
                buf[:n_b // 4] = list(struct.unpack(f"<{n_b // 4}f", data))
            elif nm in self.i8s:
                buf = self.arrs[nm]
                if n_b > len(buf): raise ValueError("dosya_oku_sha: sinir disi")
                buf[:n_b] = [x - 256 if x >= 128 else x for x in data]
            elif nm in self.h16s:
                buf, cap = self.h16s[nm]
                if n_b > cap: raise ValueError("dosya_oku_sha: sinir disi")
                buf[:n_b] = data
            elif nm in self.arrs:
                buf = self.arrs[nm]
                if n_b % 4 or (n_b // 4) > len(buf): raise ValueError("dosya_oku_sha: sinir disi")
                buf[:n_b // 4] = list(struct.unpack(f"<{n_b // 4}i", data))
            else:
                raise ValueError("dosya_oku_sha: desteklenmeyen hedef tampon: " + nm)
        elif op == "dosya_yaz":
            T.write_buf_bytes(self, ids[0], int(vals[0]), strs[0])
        elif op == "gguf_yukle":
            m = T.gguf_read_meta(strs[0]); dst = self.arrs[ids[0]]
            for j, k in enumerate(("n_layer", "d", "d_ff", "n_h", "n_kv", "hd", "vocab")):
                dst[j] = int(m[k])
        elif op == "tok_yukle":
            self._tok = T.JyTokBin(strs[0])
        elif op == "tok_kodla":
            if self._tok is None: raise ValueError("tok_kodla: once tok_yukle cagir")
            toks = self._tok.encode(strs[0]); dst = self.arrs[ids[0]]; cap = int(vals[0])
            for j, tid in enumerate(toks[:cap]): dst[j] = tid
            if len(dst) > cap: dst[cap] = len(toks)
        elif op == "tok_coz":
            if self._tok is None: raise ValueError("tok_coz: once tok_yukle cagir")
            sys.stdout.write(self._tok.decode([int(x) for x in self.arrs[ids[0]][:int(vals[0])]]))
        elif op == "gom8":
            tok_id, w_off, s_off, d, mod = [int(v) for v in vals]
            T.op_embed(self.p8s[ids[0]][0], w_off, s_off, tok_id, self.f32s[ids[1]][0], d, mod == 1)
        elif op in ("rmsnorm", "rmsnorm_e"):
            x_off, w_off, o_off, n = [int(v) for v in vals[:4]]
            eps = (vals[4] * 1e-6) if op == "rmsnorm_e" else 1e-5
            T.op_rmsnorm(self.f32s[ids[0]][0], x_off, self.p8s[ids[1]][0], w_off, self.f32s[ids[2]][0], o_off, n, eps)
        elif op == "kalite":
            self._kalite = T.kalite_coz(strs[0])
        elif op == "nicem8":
            x_off, n, B = [int(v) for v in vals]
            xq = self.arrs[ids[1]]; xsc = self.f32s[ids[2]][0]
            qmode = getattr(self, "_kalite", T.VARSAYILAN_KALITE)
            for t in range(B):
                tmp = [0] * n
                if qmode == T.KALITE_KAYIPSIZ and n >= 64 and (n % 64) == 0:
                    T.op_quant_i8_g64(self.f32s[ids[0]][0], x_off + t * n, tmp, xsc, t, n)
                else:
                    T.op_quant_i8(self.f32s[ids[0]][0], x_off + t * n, tmp, xsc, t, n)
                xq[t * n:(t + 1) * n] = tmp
        elif op == "dogrusal8":
            w_off, s_off, y_off, R, K, B, mod = [int(v) for v in vals]
            qmode = getattr(self, "_kalite", T.VARSAYILAN_KALITE)
            if qmode == T.KALITE_KAYIPSIZ and K >= 64 and (K % 64) == 0:
                T.op_lin_p8_g64(self.p8s[ids[0]][0], w_off, s_off, self.arrs[ids[1]], self.f32s[ids[2]][0],
                                self.f32s[ids[3]][0], y_off, R, K, B, mod == 1)
            else:
                T.op_lin_p8(self.p8s[ids[0]][0], w_off, s_off, self.arrs[ids[1]], self.f32s[ids[2]][0],
                            self.f32s[ids[3]][0], y_off, R, K, B, mod == 1)
        elif op == "rope":
            qk_off, pos, n_h, hd = [int(v) for v in vals]
            T.op_rope(self.f32s[ids[0]][0], qk_off, self.f32s[ids[1]][0], self.f32s[ids[2]][0], pos, n_h, hd)
        elif op == "kv_yaz":
            layer, pos, max_ctx, kv_dim = [int(v) for v in vals]
            T.op_kv_yaz(self.f32s[ids[0]][0], self.f32s[ids[1]][0], self.f32s[ids[2]][0], self.f32s[ids[3]][0], layer, pos, max_ctx, kv_dim)
        elif op == "gqa":
            layer, pos, max_ctx, n_h, n_kv, hd = [int(v) for v in vals]
            T.op_gqa(self.f32s[ids[0]][0], self.f32s[ids[1]][0], self.f32s[ids[2]][0],
                     self.f32s[ids[3]][0], self.f32s[ids[4]][0], layer, pos, max_ctx, n_h, n_kv, hd)
        elif op == "silu_carp":
            T.op_silu_mul(self.f32s[ids[0]][0], self.f32s[ids[1]][0], int(vals[0]))
        elif op == "softmax":
            T.op_softmax(self.f32s[ids[0]][0], self.f32s[ids[1]][0], int(vals[0]))
        elif op == "topla_f":
            T.op_add_f(self.f32s[ids[0]][0], self.f32s[ids[1]][0], int(vals[0]))
        elif op == "topkf_tek":
            import math as _math
            sc_buf, sc_n = self.f32s[ids[0]]
            idx_buf = self.arrs[ids[1]]
            val_buf, val_n = self.f32s[ids[2]]
            n, k = int(vals[0]), int(vals[1])
            if ids[0] == ids[2] or ids[0] == ids[1] or ids[1] == ids[2]:
                raise ValueError("topkf_tek: skor/indeks/deger dizileri farkli olmali")
            if n <= 0 or n > sc_n or k <= 0 or k > 32 or k > n or k > len(idx_buf) or k > val_n:
                raise ValueError("topkf_tek: sinir disi")
            for i in range(n):
                if not _math.isfinite(sc_buf[i]):
                    raise ValueError("topkf_tek: sonlu degil")
            used = set()
            for j in range(k):
                best_i, best_v = None, None
                for i in range(n):
                    if i in used: continue
                    v = sc_buf[i]
                    if best_v is None or v > best_v:
                        best_i, best_v = i, v
                used.add(best_i)
                idx_buf[j] = best_i
                val_buf[j] = best_v
        elif op == "u8_yaz":
            bo, v = int(vals[0]), int(vals[1]) & 0xFF
            p, cap = self.p8s[ids[0]]
            if bo < 0 or bo >= cap:
                raise ValueError("u8_yaz: sinir disi")
            p[bo] = v
        elif op == "u32_yaz":
            bo, v = int(vals[0]), int(vals[1]) & 0xFFFFFFFF
            self.p8s[ids[0]][0][bo:bo + 4] = struct.pack("<I", v)
        elif op == "u64_yaz":
            bo, v = int(vals[0]), int(vals[1]) & 0xFFFFFFFFFFFFFFFF
            self.p8s[ids[0]][0][bo:bo + 8] = struct.pack("<Q", v)
        else:
            raise ValueError(f"bilinmeyen TR_OP: {op}")
        self._bump(op)
    def tr_expr(self, a):
        import time as _time, jy_tr_ops as T
        op, ids, n_ex = a
        vals = [self.st.pop() for _ in range(n_ex)][::-1]
        if op == "argmax_f":
            self.st.append(T.op_argmax_f(self.f32s[ids[0]][0], int(vals[0])))
        elif op == "saat_ns":
            self.st.append(_time.monotonic_ns())
        elif op == "u8_oku":
            bo = int(vals[0]); p, cap = self.p8s[ids[0]]
            if bo < 0 or bo >= cap:
                raise ValueError("u8_oku: sinir disi")
            self.st.append(int(p[bo]))
        elif op == "u32_oku":
            bo = int(vals[0]); p = self.p8s[ids[0]][0]
            self.st.append(struct.unpack("<I", bytes(p[bo:bo + 4]))[0])
        elif op == "u64_oku":
            bo = int(vals[0]); p = self.p8s[ids[0]][0]
            self.st.append(struct.unpack("<Q", bytes(p[bo:bo + 8]))[0])
        else:
            raise ValueError(f"bilinmeyen TR_EXPR: {op}")
    def ret(self, a):
        self.pc, self.env = self.frames.pop()
    def show(self, a): print(self.st.pop())

def main():
    show_bc = "--bytecode" in sys.argv
    show_metrics = "--metrics" in sys.argv
    args = [a for a in sys.argv[1:] if a not in ("--bytecode", "--metrics")]
    if len(args) != 1:
        print("kullanim: python jytron.py [--bytecode] [--metrics] dosya.jy")
        return
    code, blocks, funcs = [], [], {}
    for no, line in enumerate(open(args[0], encoding="utf-8"), 1):
        toks = lex(line)
        if not toks:
            continue
        try:
            Parser(toks, code, blocks, funcs).statement()
        except SyntaxError as e:
            sys.exit(f"Satir {no}: sozdizimi hatasi: {e}")
    if blocks:
        sys.exit("Hata: son ile kapatilmamis blok var")
    if show_bc:
        for i, (op, arg) in enumerate(code):
            print(i, NAMES[op], "" if arg is None else arg)
        return
    vm = VM(funcs)
    try:
        vm.run(code)
    except (NameError, ValueError, ZeroDivisionError) as e:
        sys.exit(f"Calisma hatasi: {e}")
    if show_metrics:
        import json
        sys.stderr.write(json.dumps(vm.metrics, sort_keys=True) + "\n")

if __name__ == "__main__":
    main()
