import struct, os

def movz(r, i, hw=0): return 0xD2800000 | (hw << 21) | (i << 5) | r
def movk(r, i, hw): return 0xF2800000 | (hw << 21) | (i << 5) | r
def add_r(d, n, m): return 0x8B000000 | (m << 16) | (n << 5) | d
def sub_r(d, n, m): return 0xCB000000 | (m << 16) | (n << 5) | d
def mul(d, n, m): return 0x9B007C00 | (m << 16) | (n << 5) | d
def sdiv(d, n, m): return 0x9AC00C00 | (m << 16) | (n << 5) | d
def udiv(d, n, m): return 0x9AC00800 | (m << 16) | (n << 5) | d
def msub(d, n, m, a): return 0x9B008000 | (m << 16) | (a << 10) | (n << 5) | d
def mov(d, m): return 0xAA0003E0 | (m << 16) | d
def add_i(d, n, i): return 0x91000000 | (i << 10) | (n << 5) | d
def sub_i(d, n, i): return 0xD1000000 | (i << 10) | (n << 5) | d
def ldr(t, n, off): return 0xF9400000 | ((off // 8) << 10) | (n << 5) | t
def str_(t, n, off): return 0xF9000000 | ((off // 8) << 10) | (n << 5) | t
def strb(t, n): return 0x39000000 | (n << 5) | t
def push(r): return 0xF81F0FE0 | r
def pop(r): return 0xF84107E0 | r
def cmp_r(n, m): return 0xEB00001F | (m << 16) | (n << 5)
def cmp_i(n, i): return 0xF100001F | (i << 10) | (n << 5)
def cset(d, c): return 0x9A9F07E0 | ((c ^ 1) << 12) | d
SVC, RET = 0xD4000001, 0xD65F03C0
EQ, NE, GE, LT, GT, LE = 0, 1, 10, 11, 12, 13

class Asm:
    def __init__(self):
        self.w, self.lab, self.fix = [], {}, []
    def e(self, x):
        self.w.append(x & 0xFFFFFFFF)
    def label(self, n):
        self.lab[n] = len(self.w)
    def _br(self, base, n, kind):
        self.fix.append((len(self.w), n, kind))
        self.e(base)
    def b(self, n): self._br(0x14000000, n, 26)
    def bl(self, n): self._br(0x94000000, n, 26)
    def bcond(self, c, n): self._br(0x54000000 | c, n, 19)
    def cbz(self, r, n): self._br(0xB4000000 | r, n, 19)
    def cbnz(self, r, n): self._br(0xB5000000 | r, n, 19)
    def link(self):
        for i, n, kind in self.fix:
            off = self.lab[n] - i
            if kind == 26:
                self.w[i] |= off & 0x3FFFFFF
            else:
                self.w[i] |= (off & 0x7FFFF) << 5

def write_elf(words, path):
    BASE, HDR = 0x400000, 120
    body = b"".join(struct.pack("<I", x) for x in words)
    total = HDR + len(body)
    ident = b"\x7fELF" + bytes([2, 1, 1, 0]) + bytes(8)
    eh = ident + struct.pack("<HHIQQQIHHHHHH", 2, 183, 1, BASE + HDR, 64, 0, 0, 64, 56, 1, 64, 0, 0)
    ph = struct.pack("<IIQQQQQQ", 1, 5, 0, BASE, BASE, total, total, 0x1000)
    with open(path, "wb") as f:
        f.write(eh + ph + body)
    os.chmod(path, 0o755)

def write_elf_with_rodata(words, path, rodata):
    """Write an AArch64 ELF64 with separate PF_R|PF_X code and PF_R read-only data segments (W^X)."""
    BASE, HDR = 0x400000, 64 + 2 * 56
    body = b"".join(struct.pack("<I", x) for x in words)
    code_end = HDR + len(body)
    ro_off = (code_end + 0xFFF) & ~0xFFF
    ro_va = BASE + ro_off
    ro_len = len(rodata)
    ident = b"\x7fELF" + bytes([2, 1, 1, 0]) + bytes(8)
    eh = ident + struct.pack("<HHIQQQIHHHHHH", 2, 183, 1, BASE + HDR, 64, 0, 0, 64, 56, 2, 64, 0, 0)
    ph_rx = struct.pack("<IIQQQQQQ", 1, 5, 0, BASE, BASE, code_end, code_end, 0x1000)
    ph_ro = struct.pack("<IIQQQQQQ", 1, 4, ro_off, ro_va, ro_va, ro_len, ro_len, 0x1000)
    pad = bytes(ro_off - code_end)
    with open(path, "wb") as f:
        f.write(eh + ph_rx + ph_ro + body + pad + rodata)
    os.chmod(path, 0o755)
    return ro_va
