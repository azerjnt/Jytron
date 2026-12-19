import sys
p = "jytron.py"
s = open(p, encoding="utf-8").read()
def rep(old, new):
    global s
    if s.count(old) != 1:
        print("ESLESME YOK:", old); sys.exit(1)
    s = s.replace(old, new)
rep('elif k == "ID" and nxt == ("SYM", "="):', '''elif (k, v) == ("ID", "dizi"):
            self.next()
            k2, name = self.next()
            self.expect("[")
            n = self.next()[1]
            if k2 != "ID" or not isinstance(n, int) or n <= 0 or n > 1000000:
                raise SyntaxError("dizi ad[N] seklinde, N pozitif tam sayi")
            self.expect("]")
            self.emit(DIM, (name, n))
        elif k == "ID" and nxt == ("SYM", "["):
            self.next(); self.next()
            self.cond()
            self.expect("]")
            self.expect("=")
            self.cond()
            self.emit(ASTORE, v)
        elif k == "ID" and nxt == ("SYM", "="):''')
rep("self.emit(LOAD, v)", '''if self.peek() == ("SYM", "["):
                    self.next()
                    self.cond()
                    self.expect("]")
                    self.emit(ALOAD, v)
                else:
                    self.emit(LOAD, v)''')
open(p, "w", encoding="utf-8").write(s)
print("yama2 tamam")
