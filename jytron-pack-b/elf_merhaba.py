import struct, os

BASE = 0x400000
HDR = 64 + 56
msg = "Merhaba, ben Jytron! Python yok, sadece makine kodu.\n".encode()

def movz(rd, imm):
    return 0xD2800000 | (imm << 5) | rd

def adr(rd, off):
    return ((off & 3) << 29) | (0b10000 << 24) | (((off >> 2) & 0x7FFFF) << 5) | rd

SVC = 0xD4000001
code = [
    movz(0, 1),                 # x0 = 1 (stdout)
    adr(1, 8 * 4 - 1 * 4),      # x1 = mesajin adresi
    movz(2, len(msg)),          # x2 = uzunluk
    movz(8, 64),                # x8 = write
    SVC,
    movz(0, 0),                 # x0 = 0 (cikis kodu)
    movz(8, 93),                # x8 = exit
    SVC,
]
body = b"".join(struct.pack("<I", w) for w in code) + msg
total = HDR + len(body)

ident = b"\x7fELF" + bytes([2, 1, 1, 0]) + bytes(8)
ehdr = ident + struct.pack("<HHIQQQIHHHHHH", 2, 183, 1, BASE + HDR, 64, 0, 0, 64, 56, 1, 64, 0, 0)
phdr = struct.pack("<IIQQQQQQ", 1, 5, 0, BASE, BASE, total, total, 0x1000)

with open("merhaba", "wb") as f:
    f.write(ehdr + phdr + body)
os.chmod("merhaba", 0o755)
print("merhaba dosyasi olustu:", total, "bayt")
