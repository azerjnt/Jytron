import struct
import jytron as J
import jyasm as A
import jysha as S
from jyc import load_imm

def ldr_x(t, n, m): return 0xF8607800 | (m << 16) | (n << 5) | t
def str_x(t, n, m): return 0xF8207800 | (m << 16) | (n << 5) | t
def ldrh_r(t, n, m): return 0x78607800 | (m << 16) | (n << 5) | t
def strh_r(t, n, m): return 0x78207800 | (m << 16) | (n << 5) | t
def ldrsw_r(t, n, m): return 0xB8A07800 | (m << 16) | (n << 5) | t
assert ldr_x(0, 1, 2) == 0xF8627820 and str_x(0, 1, 2) == 0xF8227820
assert ldrh_r(0, 1, 2) == 0x78627820 and strh_r(0, 1, 2) == 0x78227820

def and15(d, n): return 0x92400C00 | (n << 5) | d
def lsr_i(d, n, k): return 0xD340FC00 | (k << 16) | (n << 5) | d
def ldrb_r(t, n, m): return 0x38606800 | (m << 16) | (n << 5) | t
def strb_r(t, n, m): return 0x38206800 | (m << 16) | (n << 5) | t
assert and15(0, 1) == 0x92400C20 and lsr_i(0, 1, 4) == 0xD344FC20
assert ldrb_r(0, 1, 2) == 0x38626820 and strb_r(0, 1, 2) == 0x38226820

def put(a, off, data):
    data = data + bytes(-len(data) % 8)
    load_imm(a, 10, off)
    a.e(A.add_r(10, 10, 28))
    for j in range(0, len(data), 8):
        load_imm(a, 9, int.from_bytes(data[j:j + 8], "little"))
        a.e(A.str_(9, 10, j))

def base(a, r, off):
    load_imm(a, r, off)
    a.e(A.add_r(r, r, 28))
def layout(code, arr, pks, pt, h16m=None, p8s=None):
    h16m = h16m or {}
    p8s = p8s or {}
    ys = []
    for op, arg in code:
        if op == J.YUKLE and arg not in ys:
            ys.append(arg)
    if not ys:
        return None, pt
    pt = (pt + 15) // 16 * 16
    L = {"K": pt}
    pt += 256
    L["S"] = pt
    pt += 32
    ents, mx = {}, 0
    for arg in ys:
        fn, hx, names = arg
        enc = fn.encode()
        if not enc or len(enc) > 255 or 0 in enc:
            raise ValueError("yukle: dosya adi gecersiz")
        if len(hx) != 64 or any(c not in "0123456789abcdef" for c in hx):
            raise ValueError("yukle: hash 64 haneli kucuk harf sha256 olmali")
        if len(set(names)) != len(names):
            raise ValueError("yukle: ayni hedef iki kez yazilmis")
        sizes = []
        for nm in names:
            if nm in pks:
                sizes.append(J.pack_bytes(pks[nm][1]))
            elif nm in p8s:
                sizes.append(p8s[nm][1])
            elif nm in h16m:
                sizes.append(2 * h16m[nm][1])
            elif nm in arr:
                sizes.append(4 * arr[nm][1])
            else:
                raise ValueError("yukle: hedef paket ya da dizi olmali: " + nm)
        top = sum(sizes)
        nmo = pt
        pt += (len(enc) + 8) // 8 * 8
        exo = pt
        pt += 32
        ents[arg] = (nmo, exo, top, sizes)
        mx = max(mx, top)
    L["B"] = pt
    pt += (mx + 128 + 15) // 16 * 16
    L["E"] = ents
    return L, pt

def init(a, L):
    put(a, L["K"], struct.pack("<64I", *S.K))
    for (fn, hx, names), (nmo, exo, top, sizes) in L["E"].items():
        put(a, nmo, fn.encode() + b"\0")
        put(a, exo, struct.pack("<8I", *struct.unpack(">8I", bytes.fromhex(hx))))
def emit(a, arg, L, arr, pks, embed=None, h16m=None, p8s=None):
    h16m = h16m or {}
    p8s = p8s or {}
    fn, hx, names = arg
    nmo, exo, top, sizes = L["E"][arg]
    SO, KO, BO = L["S"], L["K"], L["B"]
    u = "yk%d" % len(a.w)
    if embed is not None and fn in embed:
        emb_addr, emb_len = embed[fn]
        if emb_len != top:
            raise ValueError("yukle: gomulu dosya boyutu uyusmuyor: " + fn)
        load_imm(a, 9, emb_addr)
        base(a, 10, BO)
        load_imm(a, 11, top // 8)
        a.e(A.movz(13, 0))
        a.cbz(11, u + "em2")
        a.label(u + "em")
        a.e(ldr_x(12, 9, 13)); a.e(str_x(12, 10, 13))
        a.e(A.add_i(13, 13, 1)); a.e(A.cmp_r(13, 11)); a.bcond(3, u + "em")
        a.label(u + "em2")
        if top % 8:
            rem = top % 8
            load_imm(a, 9, emb_addr + top - rem)
            base(a, 10, BO + top - rem)
            load_imm(a, 11, rem)
            a.e(A.movz(13, 0))
            a.label(u + "emt")
            a.e(ldrb_r(12, 9, 13)); a.e(strb_r(12, 10, 13))
            a.e(A.add_i(13, 13, 1)); a.e(A.cmp_r(13, 11)); a.bcond(3, u + "emt")
    else:
        load_imm(a, 0, (-100) & 0xFFFFFFFFFFFFFFFF)
        base(a, 1, nmo)
        a.e(A.movz(2, 0)); a.e(A.movz(3, 0)); a.e(A.movz(8, 56)); a.e(A.SVC)
        a.e(A.cmp_i(0, 0)); a.bcond(4, "lf4")
        a.e(A.mov(9, 0))
        base(a, 10, BO)
        load_imm(a, 11, top + 1)
        a.label(u + "r")
        a.e(A.mov(0, 9)); a.e(A.mov(1, 10)); a.e(A.mov(2, 11)); a.e(A.movz(8, 63)); a.e(A.SVC)
        a.e(A.cmp_i(0, 0)); a.bcond(4, "lf4")
        a.cbz(0, u + "d")
        a.e(A.add_r(10, 10, 0)); a.e(A.sub_r(11, 11, 0))
        a.cbnz(11, u + "r")
        a.label(u + "d")
        a.e(A.mov(0, 9)); a.e(A.movz(8, 57)); a.e(A.SVC)
        base(a, 12, BO)
        a.e(A.sub_r(12, 10, 12))
        load_imm(a, 13, top)
        a.e(A.cmp_r(12, 13)); a.bcond(A.NE, "lf5")
    total = (top + 9 + 63) // 64 * 64
    pad = b"\x80" + bytes(total - top - 9) + (8 * top).to_bytes(8, "big")
    put(a, BO + top, pad)
    put(a, SO, struct.pack("<8I", *S.H0))
    base(a, 0, SO); base(a, 2, KO); base(a, 15, BO)
    load_imm(a, 14, total // 64)
    a.label(u + "h")
    a.e(A.mov(1, 15)); a.bl("sha_block")
    a.e(A.add_i(15, 15, 64)); a.e(A.sub_i(14, 14, 1)); a.cbnz(14, u + "h")
    base(a, 0, SO); base(a, 1, exo)
    for j in range(4):
        a.e(A.ldr(2, 0, 8 * j)); a.e(A.ldr(3, 1, 8 * j))
        a.e(A.cmp_r(2, 3)); a.bcond(A.NE, "lf6")
    o = 0
    for k, (nm, sz) in enumerate(zip(names, sizes)):
        base(a, 9, BO + o)
        if nm in pks:
            load_imm(a, 11, sz)
            a.e(A.movz(13, 0))
            lbv = u + "p%d" % k
            a.label(lbv)
            a.e(ldrb_r(12, 9, 13))
            a.e(and15(14, 12))
            a.e(A.cmp_i(14, 15)); a.bcond(A.EQ, "lf7")
            a.e(lsr_i(14, 12, 4)); a.e(and15(14, 14))
            a.e(A.cmp_i(14, 15)); a.bcond(A.EQ, "lf7")
            a.e(A.add_i(13, 13, 1)); a.e(A.cmp_r(13, 11)); a.bcond(3, lbv)
            base(a, 9, BO + o)
            base(a, 10, pks[nm][0])
            load_imm(a, 11, sz // 8)
            ld = ldr_x
            st = str_x
        elif nm in p8s:
            base(a, 10, p8s[nm][0])
            load_imm(a, 11, sz // 8)
            ld = ldr_x
            st = str_x
        elif nm in h16m:
            off, n = h16m[nm]
            base(a, 10, off)
            load_imm(a, 11, n)
            ld = ldrh_r
            st = strh_r
        else:
            off, n = arr[nm]
            base(a, 10, off)
            load_imm(a, 11, n)
            ld = ldrsw_r
            st = str_x
        lb = u + "c%d" % k
        a.e(A.movz(13, 0))
        a.cbz(11, lb + "s")
        a.label(lb)
        a.e(ld(12, 9, 13)); a.e(st(12, 10, 13))
        a.e(A.add_i(13, 13, 1)); a.e(A.cmp_r(13, 11)); a.bcond(3, lb)
        a.label(lb + "s")
        if nm in pks and sz % 8:
            rem = sz % 8
            tail_off = sz - rem
            base(a, 9, BO + o + tail_off)
            base(a, 10, pks[nm][0] + tail_off)
            load_imm(a, 11, rem)
            a.e(A.movz(13, 0))
            lbt = u + "t%d" % k
            a.label(lbt)
            a.e(ldrb_r(12, 9, 13)); a.e(strb_r(12, 10, 13))
            a.e(A.add_i(13, 13, 1)); a.e(A.cmp_r(13, 11)); a.bcond(3, lbt)
        o += sz

def tail(a):
    for lab, c in (("lf4", 4), ("lf5", 5), ("lf6", 6), ("lf7", 7)):
        a.label(lab)
        a.e(A.movz(0, c)); a.e(A.movz(8, 93)); a.e(A.SVC)
    S.sha_block(a)
