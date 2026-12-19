import time, numpy as np
rng = np.random.default_rng(0)
W = [rng.standard_normal((512, 512)).astype(np.float32), rng.standard_normal((512, 512)).astype(np.float32), rng.standard_normal((256, 512)).astype(np.float32)]
x = rng.standard_normal(512).astype(np.float32)
def fwd():
    y = W[0] @ x
    y = np.maximum(y, 0)
    y = W[1] @ y
    y = np.maximum(y, 0)
    return W[2] @ y
for _ in range(200): fwd()
N = 20000
t0, c0 = time.perf_counter(), time.process_time()
for _ in range(N): fwd()
t1, c1 = time.perf_counter(), time.process_time()
print(f"numpy fp32: {(t1-t0)/N*1e6:.1f} us/gecis  (duvar) | cpu suresi {(c1-c0)/N*1e6:.1f} us/gecis")
