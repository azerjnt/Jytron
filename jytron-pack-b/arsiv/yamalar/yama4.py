import sys
p = "jytron.py"
s = open(p, encoding="utf-8").read()
def rep(old, new):
    global s
    if s.count(old) != 1:
        print("ESLESME YOK:", old); sys.exit(1)
    s = s.replace(old, new)
rep("ASTORE = range(23)", "ASTORE, PDIM = range(24)")
rep('"ASTORE"]', '"ASTORE","PDIM"]')
rep("self.dim, self.aload, self.astore]", "self.dim, self.aload, self.astore, self.pdim]")
rep("self.st, self.env, self.arrs = [], {}, {}", "self.st, self.env, self.arrs, self.paks = [], {}, {}, {}")
rep('''    def aload(self, a):
        i = self.st.pop()
        self.st.append(self.chk(a, i)[i])
    def astore(self, a):
        v = self.st.pop()
        i = self.st.pop()
        self.chk(a, i)[i] = v
''', '''    def pdim(self, a):
        self.paks[a[0]] = (bytearray(a[1] // 2), a[1])
    def ploc(self, a, i):
        p, n = self.paks[a]
        if not isinstance(i, int) or i < 0 or i >= n:
            raise ValueError("indeks sinir disi: " + a + "[" + str(i) + "]")
        return p, (i >> 5) * 16 + (i & 15), 4 * ((i >> 4) & 1)
    def aload(self, a):
        i = self.st.pop()
        if a in self.paks:
            p, b, sh = self.ploc(a, i)
            self.st.append((p[b] >> sh) & 15)
        else:
            self.st.append(self.chk(a, i)[i])
    def astore(self, a):
        v = self.st.pop()
        i = self.st.pop()
        if a in self.paks:
            if not isinstance(v, int) or v < 0 or v > 15:
                raise ValueError("paket degeri 0..15 olmali")
            p, b, sh = self.ploc(a, i)
            p[b] = (p[b] & (0xF0 >> sh)) | (v << sh)
        else:
            self.chk(a, i)[i] = v
''')
rep('elif (k, v) == ("ID", "dizi"):', '''elif (k, v) == ("ID", "paket"):
            self.next()
            k2, name = self.next()
            self.expect("[")
            n = self.next()[1]
            if k2 != "ID" or not isinstance(n, int) or n <= 0 or n % 32 or n > 100000000:
                raise SyntaxError("paket ad[N]: N, 32'nin kati olmali")
            self.expect("]")
            self.emit(PDIM, (name, n))
        elif (k, v) == ("ID", "dizi"):''')
open(p, "w", encoding="utf-8").write(s)
print("yama4 tamam")
