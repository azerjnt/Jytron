s = open("jyc2.py").read()
H = "            load_imm(a, 9, hi); a.e(A.str_(9, 10, 8))\n"
P = "        elif op == J.PRINT:\n"
Z = "    print_int(a)\n    a.link()\n"
pairs = [
    ("import jyc\n", "import jyc\nimport jyyk as Y\n"),
    ("    frame = (ab + 15) // 16 * 16\n",
     "    ykl, pt = Y.layout(code, arr, pks, pt)\n    frame = (ab + 15) // 16 * 16\n"),
    (H, H + "        if ykl is not None:\n            Y.init(a, ykl)\n"),
    (P, "        elif op == J.YUKLE:\n            if vs:\n"
        "                raise ValueError(\"yukle: ifade icinde kullanilamaz\")\n"
        "            Y.emit(a, arg, ykl, arr, pks)\n" + P),
    (Z, "    print_int(a)\n    if ykl is not None:\n        Y.tail(a)\n    a.link()\n"),
]
for a, b in pairs:
    if s.count(a) != 1:
        print("ESLESME YOK:", a[:50])
        raise SystemExit
for a, b in pairs:
    s = s.replace(a, b)
open("jyc2.py", "w").write(s)
print("yama23 tamam")
