s = open("jytron.py").read()
A = r'''TOKEN = re.compile(r"\s*(?:(\d+\.?\d*)|([A-Za-z_]\w*)|(==|!=|<=|>=|.))")'''
A2 = r'''TOKEN = re.compile(r"\s*(?:(\d+\.?\d*)|([A-Za-z_]\w*)|\"([^\"]*)\"|(==|!=|<=|>=|.))")'''
B = "def lex(line):"
B2 = 'ALIAS = {"print": "yaz", "if": "eger", "else": "degilse", "end": "son", "while": "tekrar", "return": "don", "array": "dizi", "pack": "paket", "load": "yukle"}\n\ndef lex(line):'
C = "        num, ident, sym = m.groups()"
C2 = "        num, ident, st, sym = m.groups()"
D = '            out.append(("ID", ident))'
D2 = '            out.append(("ID", ALIAS.get(ident, ident)))\n        elif st is not None:\n            out.append(("STR", st))'
for a in (A, B, C, D):
    if s.count(a) != 1:
        print("ESLESME YOK:", a[:50])
        raise SystemExit
for a, b in ((A, A2), (B, B2), (C, C2), (D, D2)):
    s = s.replace(a, b)
open("jytron.py", "w").write(s)
print("yama21 tamam")
