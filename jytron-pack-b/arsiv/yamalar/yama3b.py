import sys
p = "jyc2.py"
s = open(p, encoding="utf-8").read()
def rep(old, new):
    global s
    if s.count(old) != 1:
        print("ESLESME YOK:", old); sys.exit(1)
    s = s.replace(old, new)
rep("elif op == J.NEG:", '''elif op == J.DIM:
            pass
        elif op == J.ALOAD:
            if arg not in arr:
                raise ValueError("'" + arg + "' dizi degil")
            i = vs.pop()
            off, n = arr[arg]
            load_imm(a, 12, n)
            a.e(A.cmp_r(i, 12)); a.bcond(2, "oob")
            abase(a, off)
            d = tmp(vs)
            a.e(ldr_x(d, 9, i))
            vs.append(d)
        elif op == J.ASTORE:
            if arg not in arr:
                raise ValueError("'" + arg + "' dizi degil")
            v = vs.pop()
            i = vs.pop()
            off, n = arr[arg]
            load_imm(a, 12, n)
            a.e(A.cmp_r(i, 12)); a.bcond(2, "oob")
            abase(a, off)
            a.e(str_x(v, 9, i))
        elif op == J.NEG:''')
rep("print_int(a)", '''a.label("oob")
    a.e(A.movz(0, 2)); a.e(A.movz(8, 93)); a.e(A.SVC)
    print_int(a)''')
open(p, "w", encoding="utf-8").write(s)
print("yama3b tamam")
