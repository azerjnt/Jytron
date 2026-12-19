import sys
sv = open("jytron.py").read()
sc = open("jyc2.py").read()
if "matvec4s" in sv or "prs" in sc:
    print("yama20 zaten uygulanmis"); sys.exit(0)
PV = [
 ('elif k == "ID" and v in ("matvec4", "matvec4f") and nxt == ("SYM", "("):',
  'elif k == "ID" and v in ("matvec4", "matvec4f", "matvec4s") and nxt == ("SYM", "("):'),
 ('self.emit(MATVEC4, tuple(nm) + (("f",) if v == "matvec4f" else ()))',
  'self.emit(MATVEC4, tuple(nm) + (("f", "s") if v == "matvec4s" else ("f",) if v == "matvec4f" else ()))'),
 ('flt = len(a) > 4; w, x, sc, y = a[:4]',
  'flt = len(a) > 4; prs = len(a) > 5; w, x, sc, y = a[:4]'),
 ('self.mvf(pw, xs, ss, ys, rr, kk)', 'self.mvf(pw, xs, ss, ys, rr, kk, prs)'),
 ('def mvf(self, pw, xs, ss, ys, rr, kk):',
  'def mvf(self, pw, xs, ss, ys, rr, kk, prs=False):\n        if prs and rr * kk > 32 * len(ss):\n            raise ValueError("matvec4: sinir disi")'),
 ('for v in ss[:nb]]', 'for v in ss[:nb * (rr if prs else 1)]]'),
 ('m = p.astype(f32) * sa[:, None]',
  'm = p.astype(f32) * (sa[r * nb:(r + 1) * nb] if prs else sa)[:, None]'),
]
I = "            "
PC = [
 ('flt = len(arg) > 4; w, x, sc, y = arg[:4]',
  'flt = len(arg) > 4; prs = len(arg) > 5; w, x, sc, y = arg[:4]'),
 ('load_imm(a, t2, nw); a.e(A.cmp_r(t1, t2)); a.bcond(8, "oob")',
  'load_imm(a, t2, nw); a.e(A.cmp_r(t1, t2)); a.bcond(8, "oob")\n' + I + 'if prs:\n' + I + '    load_imm(a, t2, 32 * ns); a.e(A.cmp_r(t1, t2)); a.bcond(8, "oob")'),
 ('a.e(lsl_i(wT1, wO, 3)); a.e(ldr_o(wD, wS, 32)); a.e(A.add_r(wD, wD, wT1))',
  'a.e(lsl_i(wT1, wO, 3)); a.e(ldr_o(wD, wS, 32)); a.e(A.add_r(wD, wD, wT1))\n' + I + 'if prs:\n' + I + '    a.e(ldr_o(wB, wS, 24)); a.e(mul_x(wT1, wO, wN)); a.e(lsl_i(wT1, wT1, 3)); a.e(A.add_r(wB, wB, wT1))'),
 ('a.e(str_post_x(wT1, wD))',
  'a.e(str_post_x(wT1, wD))\n' + I + 'if prs:\n' + I + '    a.e(lsl_i(wT1, wN, 3)); a.e(A.add_r(wB, wB, wT1))'),
]
for s, L in ((sv, PV), (sc, PC)):
    for a, b in L:
        if s.count(a) != 1:
            print("ESLESME YOK (%d):" % s.count(a), a[:50]); sys.exit(1)
for a, b in PV:
    sv = sv.replace(a, b)
for a, b in PC:
    sc = sc.replace(a, b)
compile(sv, "jytron.py", "exec"); compile(sc, "jyc2.py", "exec")
open("jytron.py", "w").write(sv); open("jyc2.py", "w").write(sc)
print("yama20 tamam")
