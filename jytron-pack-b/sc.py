import ctypes, time, threading
libc = ctypes.CDLL(None, use_errno=True)
libc.syscall.restype = ctypes.c_long
libc.syscall.argtypes = [ctypes.c_long] * 7
buf = ctypes.c_uint32(1)
ad = ctypes.addressof(buf)
n = 100000

def olc(ad_, *a):
    a = list(a) + [0] * (6 - len(a))
    t = time.perf_counter()
    for _ in range(n):
        libc.syscall(*a[:0], *([ad_] + a)) if False else libc.syscall(ad_, *a)
    return (time.perf_counter() - t) / n * 1e6

print("getpid        :", olc(172), "us")
print("futex WAKE    :", olc(98, ad, 1, 1))
print("futex WAIT(EAGAIN):", olc(98, ad, 0, 0))
m = 2000
t = time.perf_counter()
for _ in range(m):
    th = threading.Thread(target=lambda: None); th.start(); th.join()
print("thread baslat+bitir:", (time.perf_counter() - t) / m * 1e6, "us")
