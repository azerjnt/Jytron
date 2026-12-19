import subprocess, hashlib, struct, random
import jysha as S, jyasm as A
from jyc import load_imm

def build(msg):
    ml = len(msg)
    pad = msg + b"\x80"
    while len(pad) % 64 != 56:
        pad += b"\0"
    pad += (8 * ml).to_bytes(8, "big")
    a = A.Asm()
    a.e(A.sub_i(31, 31, 352))
    def put(off, data):
        for j in range(0, len(data), 8):
            load_imm(a, 9, int.from_bytes(data[j:j + 8], "little"))
            a.e(A.str_(9, 31, off + j))
    put(0, struct.pack("<64I", *S.K))
    put(256, struct.pack("<8I", *S.H0))
    for b in range(len(pad) // 64):
        put(288, pad[64 * b:64 * b + 64])
        a.e(A.add_i(0, 31, 256)); a.e(A.add_i(1, 31, 288)); a.e(A.add_i(2, 31, 0))
        a.bl("sha_block")
    a.e(A.movz(0, 1)); a.e(A.add_i(1, 31, 256)); a.e(A.movz(2, 32)); a.e(A.movz(8, 64)); a.e(A.SVC)
    a.e(A.movz(0, 0)); a.e(A.movz(8, 93)); a.e(A.SVC)
    S.sha_block(a)
    a.link()
    A.write_elf(a.w, "sha_t.elf")
random.seed(9)
bad = []
for n in (0, 3, 55, 56, 64, 100, 200):
    msg = bytes(random.randrange(256) for _ in range(n))
    build(msg)
    r = subprocess.run(["./sha_t.elf"], capture_output=True)
    ok = False
    if len(r.stdout) == 32:
        ok = struct.pack(">8I", *struct.unpack("<8I", r.stdout)) == hashlib.sha256(msg).digest()
    if not ok:
        bad.append((n, r.returncode))
print("sha256 blok", "ESIT" if not bad else "FARK " + str(bad))
