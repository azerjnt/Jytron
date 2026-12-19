import sys
p = "jyc2.py"
s = open(p, encoding="utf-8").read()
def rep(old, new):
    global s
    if s.count(old) != 1:
        print("ESLESME YOK:", old); sys.exit(1)
    s = s.replace(old, new)
rep("NREG = 8", '''NREG = 8

def ldr_x(t, n, m): return 0xF8607800 | (m << 16) | (n << 5) | t
def str_x(t, n, m): return 0xF8207800 | (m << 16) | (n << 5) | t
assert ldr_x(0, 1, 2) == 0xF8627820 and str_x(0, 1, 2) == 0xF8227820

def abase(a, off):
    if off <= 4095:
        a.e(A.add_i(9, 19, off))
    else:
        load_imm(a, 9, off)
        a.e(A.add_r(9, 19, 9))''')
rep("frame = (len(mem) * 8 + 15) // 16 * 16", '''varb = len(mem) * 8
    arr = {}
    ab = varb
    for op, arg in code:
        if op == J.DIM:
            if arg[0] in arr:
                raise ValueError("dizi iki kez tanimli: " + arg[0])
            if arg[1] > 65536:
                raise ValueError("dizi cok buyuk (en fazla 65536 eleman)")
            arr[arg[0]] = (ab, arg[1])
            ab += arg[1] * 8
    frame = (ab + 15) // 16 * 16''')
rep("if frame > 4000:", "if varb > 4000:")
rep("a.e(A.sub_i(31, 31, frame))", '''if frame <= 4000:
            a.e(A.sub_i(31, 31, frame))
        else:
            load_imm(a, 17, frame)
            a.e(A.add_i(16, 31, 0)); a.e(A.sub_r(16, 16, 17)); a.e(A.add_i(31, 16, 0))''')
rep("vs = []", '''for nm, (off, n) in arr.items():
        abase(a, off)
        a.e(A.movz(10, 0)); load_imm(a, 12, n)
        a.label("z_" + nm)
        a.e(str_x(31, 9, 10)); a.e(A.add_i(10, 10, 1)); a.e(A.cmp_r(10, 12)); a.bcond(3, "z_" + nm)
    vs = []''')
open(p, "w", encoding="utf-8").write(s)
print("yama3a tamam")
