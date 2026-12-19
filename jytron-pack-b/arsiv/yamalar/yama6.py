import sys
p = "jytron.py"
s = open(p, encoding="utf-8").read()
def rep(old, new):
    global s
    if s.count(old) != 1:
        print("ESLESME YOK:", old); sys.exit(1)
    s = s.replace(old, new)
rep("ASTORE, PDIM = range(24)", "ASTORE, PDIM, I8DIM, NOKTA4 = range(26)")
rep('"ASTORE","PDIM"]', '"ASTORE","PDIM","I8DIM","NOKTA4"]')
rep("self.astore, self.pdim]", "self.astore, self.pdim, self.i8dim, self.nokta4]")
rep("self.st, self.env, self.arrs, self.paks = [], {}, {}, {}", "self.st, self.env, self.arrs, self.paks, self.i8s = [], {}, {}, {}, set()")
rep("CMPS = {", "TABLO = [-127, -90, -62, -42, -27, -15, -6, 0, 6, 15, 27, 42, 62, 90, 127, 0]\nCMPS = {")
rep("    def pdim(self, a):", '''    def i8dim(self, a):
        self.arrs[a[0]] = [0] * a[1]
        self.i8s.add(a[0])
    def nokta4(self, a):
        n = self.st.pop()
        w, x = a
        if w not in self.paks or x not in self.i8s:
            raise NameError("nokta4(paket, int8, n) bekleniyordu")
        pw, nw = self.paks[w]
        xs = self.arrs[x]
        if not isinstance(n, int) or n <= 0 or n % 32 or n > nw or n > len(xs) or n > 65536:
            raise ValueError("nokta4: n sinir disi")
        t = 0
        for i in range(n):
            q = (pw[(i >> 5) * 16 + (i & 15)] >> (4 * ((i >> 4) & 1))) & 15
            t += TABLO[q] * xs[i]
        self.st.append(t)
    def pdim(self, a):''')
rep("self.chk(a, i)[i] = v", '''if a in self.i8s and (not isinstance(v, int) or v < -128 or v > 127):
                raise ValueError("int8 degeri -128..127 olmali")
            self.chk(a, i)[i] = v''')
rep('elif (k, v) == ("ID", "dizi"):', '''elif (k, v) == ("ID", "int8"):
            self.next()
            k2, name = self.next()
            self.expect("[")
            n = self.next()[1]
            if k2 != "ID" or not isinstance(n, int) or n <= 0 or n % 16 or n > 100000000:
                raise SyntaxError("int8 ad[N]: N, 16'nin kati olmali")
            self.expect("]")
            self.emit(I8DIM, (name, n))
        elif (k, v) == ("ID", "dizi"):''')
rep('self.emit(CALL, (v, self.args(")")))', '''if v == "nokta4":
                    w = self.next()[1]
                    self.expect(",")
                    x = self.next()[1]
                    self.expect(",")
                    self.cond()
                    self.expect(")")
                    self.emit(NOKTA4, (w, x))
                else:
                    self.emit(CALL, (v, self.args(")")))''')
open(p, "w", encoding="utf-8").write(s)
print("yama6 tamam")
