import sys
sp = " " * 20
def patch(p, pairs):
    s = open(p, encoding="utf-8").read()
    for old, new in pairs:
        if s.count(old) != 1:
            print("ESLESME YOK:", p, repr(old)); sys.exit(1)
        s = s.replace(old, new)
    return s
vm = patch("jytron.py", [
    ("        n = self.st.pop()\n        w, x = a\n",
     "        o = self.st.pop()\n        n = self.st.pop()\n        w, x = a\n"),
    ("or n > nw or n > len(xs) or n > 65536:",
     "or n > len(xs) or n > 65536 or not isinstance(o, int) or o < 0 or o % 32 or o + n > nw:"),
    ("            q = (pw[(i >> 5) * 16 + (i & 15)] >> (4 * ((i >> 4) & 1))) & 15\n",
     "            j = o + i\n            q = (pw[(j >> 5) * 16 + (j & 15)] >> (4 * ((j >> 4) & 1))) & 15\n"),
    ("self.cond()\n" + sp + "self.expect(\")\")\n" + sp + "self.emit(NOKTA4, (w, x))",
     "self.cond()\n" + sp + "if self.peek() == (\"SYM\", \",\"):\n" + sp + "    self.next()\n" + sp + "    self.cond()\n" + sp + "else:\n" + sp + "    self.emit(PUSH, 0)\n" + sp + "self.expect(\")\")\n" + sp + "self.emit(NOKTA4, (w, x))"),
])
mk = patch("jyc2.py", [
    ("            n = vs.pop()\n            offw, nw = pks[w]\n",
     "            o = vs.pop()\n            n = vs.pop()\n            offw, nw = pks[w]\n"),
    ('a.e(A.cmp_r(n, 12)); a.bcond(8, "oob")',
     'a.e(A.cmp_r(n, 12)); a.bcond(8, "oob")\n'
     '            a.e(and31(12, o)); a.cbnz(12, "oob")\n'
     '            load_imm(a, 13, nw); a.e(A.cmp_r(o, 13)); a.bcond(2, "oob")\n'
     '            a.e(A.add_r(12, o, n)); a.e(A.cmp_r(12, 13)); a.bcond(8, "oob")'),
    ("load_imm(a, 9, offw); a.e(A.add_r(9, 9, 28))",
     "load_imm(a, 9, offw); a.e(A.add_r(9, 9, 28))\n"
     "            a.e(lsr_i(12, o, 1)); a.e(A.add_r(9, 9, 12))"),
])
open("jytron.py", "w", encoding="utf-8").write(vm)
open("jyc2.py", "w", encoding="utf-8").write(mk)
print("yama8 tamam")
