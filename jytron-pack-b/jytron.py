#!/usr/bin/env python3
# Jytron v0.1
import sys, re, struct, random, math

PUSH, LOAD, STORE, ADD, SUB, MUL, DIV, VEC, CALL, PRINT, NEG, JMP, JZ, LT, GT, EQ, LE, GE, NE, RET, DIM, ALOAD, ASTORE, PDIM, I8DIM, NOKTA4, MATVEC4, KATMAN4F, KAT2, YUKLE, PRINTS, PUTB, MATVEC4B = range(33)

def pack_bytes(n):
    """Bytes for n logical cells in 32-cell blocks of 16 packed bytes."""
    blocks, partial = divmod(n, 32)
    return blocks * 16 + min(partial, 16)


TOKEN = re.compile(r"\s*(?:(\d+\.?\d*)|([A-Za-z_]\w*)|\"([^\"]*)\"|(==|!=|<=|>=|.))")

ALIAS = {"print": "yaz", "if": "eger", "else": "degilse", "end": "son", "while": "tekrar", "return": "don", "array": "dizi", "pack": "paket", "load": "yukle"}

def lex(line):
    line, out, pos = line.split("#")[0].strip(), [], 0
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
                nm.append(self.next()[1])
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
                nm.append(self.next()[1])
                self.expect(",")
            self.cond()
            self.expect(")")
            self.emit(KATMAN4F, tuple(nm))
        elif k == "ID" and v in ("matvec4b", "matvec4bf", "matvec4bs") and nxt == ("SYM", "("):
            self.next(); self.next()
            nm = []
            for _ in range(4):
                nk, name = self.next()
                if nk != "ID":
                    raise SyntaxError("matvec4b dizileri ad olmali")
                nm.append(name)
                self.expect(",")
            for _ in range(2):
                self.cond()
                self.expect(",")
            self.cond()
            if self.peek() == ("SYM", ","):
                self.next()
                self.cond()
            else:
                self.emit(PUSH, 1)
            self.expect(")")
            self.emit(MATVEC4B, tuple(nm) + (("f", "s") if v == "matvec4bs" else ("f",) if v == "matvec4bf" else ()))
        elif k == "ID" and v in ("matvec4", "matvec4f", "matvec4s") and nxt == ("SYM", "("):
            self.next(); self.next()
            nm = []
            for _ in range(4):
                nm.append(self.next()[1])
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
            self.emit(MATVEC4, tuple(nm) + (("f", "s") if v == "matvec4s" else ("f",) if v == "matvec4f" else ()))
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
                    w = self.next()[1]
                    self.expect(",")
                    x = self.next()[1]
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

NAMES = ["PUSH","LOAD","STORE","ADD","SUB","MUL","DIV","VEC","CALL","PRINT","NEG","JMP","JZ","LT","GT","EQ","LE","GE","NE","RET","DIM","ALOAD","ASTORE","PDIM","I8DIM","NOKTA4","MATVEC4","KATMAN4F","KAT2","YUKLE","PRINTS","PUTB","MATVEC4B"]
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
}

random.seed(1)

def f16(v):
    return struct.unpack("e", struct.pack("e", v))[0]

class Q15:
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
        self.st, self.env, self.arrs, self.paks, self.i8s = [], {}, {}, {}, set()
        self.glob, self.funcs, self.frames = self.env, funcs or {}, []
        # JUMP TABLE: opcode numarasi -> dogrudan fonksiyon
        self.table = [self.push, self.load, self.store, self.add, self.sub,
                      self.mul, self.div, self.vec, self.call, self.show, self.neg,
                      self.jmp, self.jz, self.lt, self.gt, self.eq, self.le, self.ge, self.ne, self.ret,
                      self.dim, self.aload, self.astore, self.pdim, self.i8dim, self.nokta4, self.matvec4, self.katman4f, self.kat2, self.yukle, self.prints, self.putb, self.matvec4b]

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
        if a not in self.arrs:
            raise NameError("dizi degil: " + a)
        if not isinstance(i, int) or i < 0 or i >= len(self.arrs[a]):
            raise ValueError("indeks sinir disi: " + a + "[" + str(i) + "]")
        return self.arrs[a]
    def i8dim(self, a):
        self.arrs[a[0]] = [0] * a[1]
        self.i8s.add(a[0])
    def nokta4(self, a):
        xo = self.st.pop()
        o = self.st.pop()
        n = self.st.pop()
        w, x = a
        if w not in self.paks or x not in self.i8s:
            raise NameError("nokta4(paket, int8, n) bekleniyordu")
        pw, nw = self.paks[w]
        xs = self.arrs[x]
        if not isinstance(n, int) or n <= 0 or n % 32 or n > len(xs) or n > 65536 or not isinstance(o, int) or o < 0 or o % 32 or o + n > nw or not isinstance(xo, int) or xo < 0 or xo + n > len(xs):
            raise ValueError("nokta4: n sinir disi")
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
        flt = len(a) > 4; prs = len(a) > 5; w, x, sc, y = a[:4]
        if w not in self.paks or x not in self.i8s or sc not in self.arrs or y not in self.arrs or sc in self.i8s or y in self.i8s:
            raise NameError("matvec4(paket, int8, dizi, dizi, R, K) bekleniyordu")
        pw, nw = self.paks[w]
        xs = self.arrs[x]
        ss = self.arrs[sc]
        ys = self.arrs[y]
        if not isinstance(rr, int) or not isinstance(kk, int) or rr <= 0 or kk <= 0 or kk % 32 or kk > 65536 or kk > len(xs) or kk > 32 * len(ss) or rr > len(ys) or rr * kk > nw or not isinstance(tt, int) or tt < 1 or tt > 8:
            raise ValueError("matvec4: sinir disi")
        if flt:
            self.mvf(pw, xs, ss, ys, rr, kk, prs)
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
    def matvec4b(self, a):
        """Reference batched matvec: X is batch-major [B, K], Y is [B, R]."""
        tt = self.st.pop()
        bb = self.st.pop()
        kk = self.st.pop()
        rr = self.st.pop()
        flt = len(a) > 4; prs = len(a) > 5; w, x, sc, y = a[:4]
        if w not in self.paks or x not in self.i8s or sc not in self.arrs or y not in self.arrs or sc in self.i8s or y in self.i8s:
            raise NameError("matvec4b(paket, int8, dizi, dizi, R, K, B) bekleniyordu")
        pw, nw = self.paks[w]
        xs, ss, ys = self.arrs[x], self.arrs[sc], self.arrs[y]
        if (not all(isinstance(v, int) for v in (rr, kk, bb, tt)) or
                rr <= 0 or kk <= 0 or kk % 32 or kk > 65536 or bb <= 0 or
                bb * kk > len(xs) or bb * rr > len(ys) or rr * kk > nw or
                kk > 32 * len(ss) or (prs and rr * (kk // 32) > len(ss)) or
                tt < 1 or tt > 8):
            raise ValueError("matvec4b: sinir disi")
        for batch in range(bb):
            xb = xs[batch * kk:(batch + 1) * kk]
            yb = ys[batch * rr:(batch + 1) * rr]
            if flt:
                self.mvf(pw, xb, ss, yb, rr, kk, prs)
                ys[batch * rr:(batch + 1) * rr] = yb
                continue
            for r in range(rr):
                acc = 0
                for block in range(kk // 32):
                    q = 0
                    for i in range(32):
                        j = r * kk + block * 32 + i
                        c = (pw[(j >> 5) * 16 + (j & 15)] >> (4 * ((j >> 4) & 1))) & 15
                        q += TABLO[c] * xb[block * 32 + i]
                    acc += ss[block] * q
                acc &= 0xFFFFFFFF
                if acc >= 0x80000000:
                    acc -= 0x100000000
                yb[r] = acc
            ys[batch * rr:(batch + 1) * rr] = yb
    def mvf(self, pw, xs, ss, ys, rr, kk, prs=False):
        if prs and rr * kk > 32 * len(ss):
            raise ValueError("matvec4: sinir disi")
        import numpy as np
        f32 = np.float32
        nb = kk // 32
        tab = np.array(TABLO, dtype=np.int64)
        pwa = np.frombuffer(bytes(pw), dtype=np.uint8).astype(np.int64)
        xa = np.array(list(xs[:kk]), dtype=np.int64)
        sa = np.array([int(v) & 0xFFFF for v in ss[:nb * (rr if prs else 1)]], dtype=np.uint16).view(np.float16).astype(f32)
        qn = nb // 4
        with np.errstate(all="ignore"):
            for r in range(rr):
                j = np.arange(r * kk, (r + 1) * kk)
                c = (pwa[(j >> 5) * 16 + (j & 15)] >> (4 * ((j >> 4) & 1))) & 15
                p = (tab[c] * xa).reshape(nb, 2, 4, 4).sum(axis=(1, 3))
                m = p.astype(f32) * (sa[r * nb:(r + 1) * nb] if prs else sa)[:, None]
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
                ys[r] = o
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
            for i in range(rr):
                ls[i] = int(vb[i])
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
        else:
            if a in self.i8s and (not isinstance(v, int) or v < -128 or v > 127):
                raise ValueError("int8 degeri -128..127 olmali")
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
    def ret(self, a):
        self.pc, self.env = self.frames.pop()
    def show(self, a): print(self.st.pop())

def main():
    args = [a for a in sys.argv[1:] if a != "--bytecode"]
    show_bc = "--bytecode" in sys.argv
    if len(args) != 1:
        print("kullanim: python jytron.py [--bytecode] dosya.jy")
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
    try:
        VM(funcs).run(code)
    except (NameError, ValueError, ZeroDivisionError) as e:
        sys.exit(f"Calisma hatasi: {e}")

if __name__ == "__main__":
    main()
