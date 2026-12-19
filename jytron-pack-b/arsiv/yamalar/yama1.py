import sys
p = "jytron.py"
s = open(p, encoding="utf-8").read()
def rep(old, new):
    global s
    if s.count(old) != 1:
        print("ESLESME YOK:", old); sys.exit(1)
    s = s.replace(old, new)
rep("NE, RET = range(20)", "NE, RET, DIM, ALOAD, ASTORE = range(23)")
rep('"NE","RET"]', '"NE","RET","DIM","ALOAD","ASTORE"]')
rep("self.ge, self.ne, self.ret]", "self.ge, self.ne, self.ret,\n                      self.dim, self.aload, self.astore]")
rep("self.st, self.env = [], {}", "self.st, self.env, self.arrs = [], {}, {}")
rep("    def vec(self, n):", '''    def dim(self, a):
        self.arrs[a[0]] = [0] * a[1]
    def chk(self, a, i):
        if a not in self.arrs:
            raise NameError("dizi degil: " + a)
        if not isinstance(i, int) or i < 0 or i >= len(self.arrs[a]):
            raise ValueError("indeks sinir disi: " + a + "[" + str(i) + "]")
        return self.arrs[a]
    def aload(self, a):
        i = self.st.pop()
        self.st.append(self.chk(a, i)[i])
    def astore(self, a):
        v = self.st.pop()
        i = self.st.pop()
        self.chk(a, i)[i] = v
    def vec(self, n):''')
open(p, "w", encoding="utf-8").write(s)
print("yama1 tamam")
