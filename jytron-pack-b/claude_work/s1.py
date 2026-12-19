import os, sys, shutil, subprocess, time, glob, resource
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
ROOT = os.getcwd()
BASE = os.path.join(ROOT, "claude_work", "base")

def load1():
    return float(open("/proc/loadavg").read().split()[0])

def sh(argv, timeout=150):
    r = subprocess.run(argv, cwd=BASE, capture_output=True, text=True, timeout=timeout)
    return r.returncode, r.stdout, r.stderr

print("yuk1:", load1(), "| cekirdek:", os.cpu_count())
if os.path.exists(BASE):
    shutil.rmtree(BASE)
skip = {".git", "arsiv", "claude_work", ".arena_backups", "__pycache__", "sonuc", "video_2d", "yedek_pm7"}
shutil.copytree(ROOT, BASE, ignore=lambda d, names: [n for n in names if n in skip])
tot = sum(os.path.getsize(os.path.join(dp, f)) for dp, _, fs in os.walk(BASE) for f in fs)
head = subprocess.run(["git", "--no-optional-locks", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
dstat = subprocess.run(["git", "--no-optional-locks", "diff", "--stat"], cwd=ROOT, capture_output=True, text=True).stdout.strip().splitlines()[-1:]
open(os.path.join(BASE, "KAYNAK.txt"), "w").write("HEAD %s\n%s\n" % (head, dstat))
print("kopya:", tot // 1024, "KB | HEAD", head, "|", dstat)

ok = bad = 0
for j in sorted(glob.glob(BASE + "/testler/*.jy")):
    name = os.path.basename(j)
    n = j[:-3]
    if not os.path.exists(n + ".beklenen"):
        print("atlandi (beklenen yok):", name)
        continue
    rc, out, err = sh(["python3", "jyc2.py", "testler/" + name])
    if rc != 0:
        print("DERLEME HATASI", name, err.strip()[-150:])
        bad += 1
        continue
    exp = int(open(n + ".cikis").read()) if os.path.exists(n + ".cikis") else 0
    rc, out, err = sh(["./testler/" + name[:-3]])
    if out.strip() == open(n + ".beklenen").read().strip() and rc == exp:
        ok += 1
    else:
        print("BASARISIZ", name, "cikis", rc)
        bad += 1
print("test:", ok, "gecti,", bad, "kaldi")

def cpu_run(b):
    r0 = resource.getrusage(resource.RUSAGE_CHILDREN)
    s = time.perf_counter()
    subprocess.run(["taskset", "-c", "7", b], cwd=BASE, capture_output=True)
    w = time.perf_counter() - s
    r1 = resource.getrusage(resource.RUSAGE_CHILDREN)
    return w, (r1.ru_utime - r0.ru_utime) + (r1.ru_stime - r0.ru_stime)

def mk(src, n):
    body = src[:45] + ["rep = 0", "while rep < %d" % n] + src[45:52] + ["rep = rep + 1", "end", "yaz(lg[0])"]
    p = "sonuc_b_%d.jy" % n
    open(os.path.join(BASE, p), "w").write("\n".join(body) + "\n")
    rc, o, e = sh(["python3", "jyc2.py", p])
    if rc != 0:
        raise SystemExit("bench derleme hatasi: " + e[-200:])
    return "./" + p[:-3]

if load1() < 1.5:
    src = open(BASE + "/testler/t25.jy").read().split("\n")
    N = 10001
    b1, bn = mk(src, 1), mk(src, N)
    for rnd in range(3):
        w1, c1 = min(cpu_run(b1) for _ in range(2))[0], min(cpu_run(b1) for _ in range(2))[1]
        wn, cn = cpu_run(bn)
        print("jytron q15 us/gecis: duvar %.1f cpu %.1f" % ((wn - w1) / (N - 1) * 1e6, (cn - c1) / (N - 1) * 1e6))
    try:
        sys.path.insert(0, os.path.join(ROOT, "sonuc", "_arena_numpy"))
        import numpy as np
        try:
            os.sched_setaffinity(0, {7})
        except Exception:
            pass
        rng = np.random.default_rng(0)
        W = [rng.standard_normal(s).astype(np.float32) for s in ((512, 512), (512, 512), (256, 512))]
        x = rng.standard_normal(512).astype(np.float32)
        def fwd():
            y = np.maximum(W[0] @ x, 0)
            y = np.maximum(W[1] @ y, 0)
            return W[2] @ y
        for _ in range(100):
            fwd()
        n = 3000
        c0 = time.process_time(); w0 = time.perf_counter()
        for _ in range(n):
            fwd()
        print("numpy fp32 us/gecis: duvar %.1f cpu %.1f" % ((time.perf_counter() - w0) / n * 1e6, (time.process_time() - c0) / n * 1e6))
    except Exception as e:
        print("numpy yok/hata:", e)
else:
    print("yuk yuksek, olcum atlandi")
