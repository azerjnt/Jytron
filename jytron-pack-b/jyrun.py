import sys
import jytron as J
import jyc2
import jyasm as A

src, out = sys.argv[1], sys.argv[2]
code, blocks, funcs = [], [], {}
for no, line in enumerate(open(src, encoding="utf-8"), 1):
    toks = J.lex(line)
    if not toks:
        continue
    J.Parser(toks, code, blocks, funcs).statement()
if blocks:
    sys.exit("Hata: son ile kapatilmamis blok var")
w = jyc2.compile_code(code, funcs)
if w is None:
    sys.exit("compile_code bir sey dondurmuyor, tail -n 3 jyc2.py ciktisini gonder")
A.write_elf(w, out)
print(out, "olustu")
