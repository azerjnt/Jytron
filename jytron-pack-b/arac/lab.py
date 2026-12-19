import sys, subprocess, time
import jyasm as A
import jyc
import jyc2 as K

def elf(body, iters, name):
    a = A.Asm()
    jyc.load_imm(a, 0, iters)
    a.e(A.sub_i(31, 31, 4096)); a.e(A.add_i(1, 31, 0))
    for r in range(32):
        a.e(K.eor16(r, r, r))
    a.e(A.movz(5, 0))
    a.label("L")
    a.e(A.add_i(3, 1, 0)); a.e(A.add_i(4, 1, 256)); a.e(A.add_i(6, 1, 512))
    for w in body:
        a.e(w)
    a.e(K.subs_i(0, 0, 1)); a.bcond(1, "L")
    a.e(A.movz(0, 0)); a.e(A.movz(8, 93)); a.e(A.SVC)
    a.link()
    A.write_elf(a.w, name)

def run(name):
    t = time.perf_counter()
    subprocess.run(["taskset", "-c", CORE, "./" + name])
    return time.perf_counter() - t

CORE = "7"

def measure(label, body, n1=1_000_000, n2=6_000_000):
    elf(body, n1, "lab_a"); elf(body, n2, "lab_b")
    ta = min(run("lab_a") for _ in range(3)); tb = min(run("lab_b") for _ in range(3))
    ns = (tb - ta) / (n2 - n1) * 1e9
    print(f"{label:26s} {ns:8.2f} ns/tur  {ns / len(body):7.3f} ns/komut", flush=True)
    return ns

def ldp_q(t1, t2, n, off):
    return 0xAD400000 | (((off // 16) & 0x7F) << 15) | (t2 << 10) | (n << 5) | t1

def rep(f, n=16):
    return [f(i) for i in range(n)]

def kernel():
    b = [K.ld1x4(0, 3), K.ld1x4(24, 4), K.ld1x4(28, 4)]
    for k in range(4):
        b += [K.and16(4 + k, k, 18), K.ushr4(8 + k, k)]
    for k in range(4):
        b += [K.tbl(4 + k, 17, 4 + k), K.tbl(8 + k, 17, 8 + k)]
    for k in range(4):
        b += [K.eor16(12 + k, 12 + k, 12 + k)]
    for k in range(4):
        b += [K.sdot(12 + k, 4 + k, 24 + 2 * k), K.sdot(12 + k, 8 + k, 25 + 2 * k)]
    for k in range(4):
        b += [K.ld1r8h(k, 6), K.fcvtl4s(k, k), K.scvtf4s(12 + k, 12 + k), K.fmul4s(12 + k, 12 + k, k), A.add_i(6, 6, 8)]
    for k in range(4):
        b += [K.fadd4s(20 + k, 20 + k, 12 + k)]
    return b

def kernel2():
    b = [ldp_q(0, 1, 3, 0), ldp_q(2, 3, 3, 32)]
    b += [ldp_q(24, 25, 4, 0), ldp_q(26, 27, 4, 32), ldp_q(28, 29, 4, 64), ldp_q(30, 31, 4, 96)]
    return b + kernel()[3:] + [A.add_i(3, 3, 64), A.add_i(4, 4, 128)]

TESTS = {
    "add bagimli": lambda: [A.add_i(5, 5, 1)] * 16,
    "sdot bagimsiz": lambda: rep(lambda i: K.sdot(8 + i % 8, 0, 1)),
    "sdot bagimli": lambda: [K.sdot(8, 0, 1)] * 16,
    "tbl": lambda: rep(lambda i: K.tbl(8 + i % 8, 30, i % 8)),
    "and16": lambda: rep(lambda i: K.and16(8 + i % 8, i % 8, 18)),
    "ushr4": lambda: rep(lambda i: K.ushr4(8 + i % 8, i % 8)),
    "scvtf": lambda: rep(lambda i: K.scvtf4s(8 + i % 8, i % 8)),
    "fmul": lambda: rep(lambda i: K.fmul4s(8 + i % 8, i % 8, 20)),
    "fadd": lambda: rep(lambda i: K.fadd4s(8 + i % 8, i % 8, 20)),
    "fcvtl": lambda: rep(lambda i: K.fcvtl4s(8 + i % 8, i % 8)),
    "ld1r8h": lambda: rep(lambda i: K.ld1r8h(8 + i % 8, 6)),
    "ld1x4 (x4)": lambda: [K.ld1x4(0, 3), K.ld1x4(4, 3), K.ld1x4(8, 3), K.ld1x4(12, 3)],
    "ldp q (x6, 192 B)": lambda: [ldp_q(0, 1, 3, 0), ldp_q(2, 3, 3, 32)] + [ldp_q(24, 25, 4, 0), ldp_q(26, 27, 4, 32), ldp_q(28, 29, 4, 64), ldp_q(30, 31, 4, 96)],
    "KERNEL 4 blok (128 w)": kernel,
    "KERNEL v2 (ldp yukleme)": kernel2,
}

if __name__ == "__main__":
    if len(sys.argv) > 2:
        CORE = sys.argv[2]
    names = [sys.argv[1]] if len(sys.argv) > 1 and sys.argv[1] != "hepsi" else list(TESTS)
    for n in names:
        measure(n, TESTS[n]())
