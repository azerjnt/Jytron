s = open("jytron.py").read()
c = open("jyc2.py").read()

sp = [
    ('            self.st.append((p[b] >> sh) & 15)\n',
     '            self.st.append(((p[b] >> sh) & 15) - 7)\n'),
    ('            if not isinstance(v, int) or v < 0 or v > 15:\n'
     '                raise ValueError("paket degeri 0..15 olmali")\n'
     '            p, b, sh = self.ploc(a, i)\n'
     '            p[b] = (p[b] & (0xF0 >> sh)) | (v << sh)\n',
     '            if not isinstance(v, int) or v < -7 or v > 7:\n'
     '                raise ValueError("paket degeri -7..+7 olmali")\n'
     '            p, b, sh = self.ploc(a, i)\n'
     '            p[b] = (p[b] & (0xF0 >> sh)) | ((v + 7) << sh)\n'),
]
cp = [
    ('            a.e(ldrb_r(d, 14, 13)); a.e(lsrv(d, d, 15)); a.e(and15(d, d))\n',
     '            a.e(ldrb_r(d, 14, 13)); a.e(lsrv(d, d, 15)); a.e(and15(d, d)); a.e(A.sub_i(d, d, 7))\n'),
    ('            a.e(A.cmp_i(v, 16)); a.bcond(2, "oob")\n            pidx(a, i, off)\n',
     '            a.e(A.add_i(10, v, 7)); a.e(A.cmp_i(10, 15)); a.bcond(2, "oob")\n            pidx(a, i, off)\n'),
    ('            a.e(lslv(10, v, 15)); a.e(orr_r(12, 12, 10))\n',
     '            a.e(lslv(10, 10, 15)); a.e(orr_r(12, 12, 10))\n'),
]

for src, pairs in ((s, sp), (c, cp)):
    for a, b in pairs:
        if src.count(a) != 1:
            print("ESLESME YOK (", src.count(a), "):", a[:60])
            raise SystemExit
for a, b in sp:
    s = s.replace(a, b)
for a, b in cp:
    c = c.replace(a, b)
open("jytron.py", "w").write(s)
open("jyc2.py", "w").write(c)
print("yama26 tamam: paket degerleri artik -7..+7")
