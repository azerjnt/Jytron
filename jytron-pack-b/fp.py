import ctypes, time, threading, os, sys
c1, c2, gap, n = int(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4])
libc = ctypes.CDLL(None, use_errno=True)
libc.syscall.restype = ctypes.c_long
libc.syscall.argtypes = [ctypes.c_long] * 7
a = ctypes.c_uint32(0)
b = ctypes.c_uint32(0)
def bekle(w):
    while w.value == 0:
        libc.syscall(98, ctypes.addressof(w), 128, 0, 0, 0, 0)
def uyandir(w):
    libc.syscall(98, ctypes.addressof(w), 129, 1, 0, 0, 0)
def ikinci():
    os.sched_setaffinity(0, {c2})
    for _ in range(n):
        bekle(a); a.value = 0; b.value = 1; uyandir(b)
th = threading.Thread(target=ikinci)
os.sched_setaffinity(0, {c1})
th.start()
tot = 0.0
for _ in range(n):
    if gap:
        time.sleep(gap / 1000)
    t0 = time.perf_counter()
    a.value = 1; uyandir(a); bekle(b); b.value = 0
    tot += time.perf_counter() - t0
th.join()
print("cekirdek %d-%d bosluk %g ms: tam tur %.1f us" % (c1, c2, gap, tot / n * 1e6))
