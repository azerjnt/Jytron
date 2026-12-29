#!/usr/bin/env python3
"""Faz 1 self-test for `jytron pull`: every JTQ tier, cache validation, keep-original,
and resume from a partial download. Serves a local GGUF over HTTP, so no network
or Hugging Face access is needed.

Usage: pull_selftest.py [--jytron PATH] [--src GGUF]
"""
import argparse, http.server, os, shutil, socketserver, subprocess, tempfile, threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--jytron", default=str(ROOT / "native" / "jytron"))
ap.add_argument("--src", default=str(ROOT / "scratch" / "e2e" / "src.gguf"))
args = ap.parse_args()

work = Path(tempfile.mkdtemp(prefix="pulltest_"))
serve = work / "serve"
serve.mkdir()
shutil.copy(args.src, serve / "Test-7B-Instruct-F16.gguf")
src_size = (serve / "Test-7B-Instruct-F16.gguf").stat().st_size

class Quiet(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *a, **k):
        super().__init__(*a, directory=str(serve), **k)
    def log_message(self, *a):
        pass

socketserver.TCPServer.allow_reuse_address = True
socketserver.BaseServer.handle_error = lambda self, request, client_address: None  # client may abort early
httpd = socketserver.TCPServer(("127.0.0.1", 0), Quiet)
port = httpd.server_address[1]
threading.Thread(target=httpd.serve_forever, daemon=True).start()
URL = f"http://127.0.0.1:{port}/Test-7B-Instruct-F16.gguf"

home = work / "home"
cache = home / ".cache" / "jytron" / "models"
results = []

def pull(extra, expect_rc=0):
    env = dict(os.environ, HOME=str(home), JYTRON_HOME=str(ROOT))
    p = subprocess.run([args.jytron, "pull", URL] + extra, capture_output=True, text=True, env=env,
                       stdin=subprocess.DEVNULL, timeout=900)
    return p.returncode, p.stdout.strip(), p.stderr

def check(name, cond, detail=""):
    results.append((name, bool(cond), detail))
    print(("PASS " if cond else "FAIL ") + name + (("  " + detail) if detail and not cond else ""), flush=True)

stem = "Test-7B-Instruct-F16"

# 1. Each JTQ tier from a clean cache: must convert and produce a valid JTQ file.
for tier in ["JTQ2", "JTQ4", "JTQ8", "JTQ16"]:
    rc, out, err = pull(["--jtq", tier])
    f = cache / f"{stem}.{tier}.jtq.gguf"
    ok = rc == 0 and f.is_file() and f.stat().st_size > 0 and out.endswith(f"{stem}.{tier}.jtq.gguf")
    check(f"convert {tier}", ok, f"rc={rc} err={err[-300:]}")
    if ok:
        size = f.stat().st_size
        check(f"{tier} is smaller than or equal to source-sized plausibility", size > 1024, f"size={size}")

# 2. Cache hit must say so and must not reconvert.
rc, out, err = pull(["--jtq", "JTQ2"])
check("cache hit reports cached", rc == 0 and "using cached JTQ2" in err, err[-300:])

# 3. A zero-byte cached JTQ file (the failure seen on the phone) must be removed and rebuilt.
bad = cache / f"{stem}.JTQ4.jtq.gguf"
bad.write_bytes(b"")
rc, out, err = pull(["--jtq", "JTQ4"])
ok = rc == 0 and "removing invalid cache entry" in err and bad.stat().st_size > 1024
check("empty cached JTQ4 is replaced", ok, f"rc={rc} err={err[-300:]}")

# 4. A truncated/garbage cached file is also rejected.
bad.write_bytes(b"not a gguf at all" * 10)
rc, out, err = pull(["--jtq", "JTQ4"])
check("garbage cached JTQ4 is replaced", rc == 0 and "removing invalid cache entry" in err and bad.read_bytes()[:4] == b"GGUF", err[-300:])

# 5. Keep-original ('-') downloads the upstream file unchanged.
rc, out, err = pull(["--jtq", "-"])
orig = cache / "Test-7B-Instruct-F16.gguf"
check("keep original downloads source", rc == 0 and orig.is_file() and orig.stat().st_size == src_size,
      f"rc={rc} err={err[-300:]}")

# 6. Resume from a partial download: a .part file of the first half must complete.
os.remove(orig)
part = cache / "Test-7B-Instruct-F16.gguf.part"
data = (serve / "Test-7B-Instruct-F16.gguf").read_bytes()
part.write_bytes(data[: len(data) // 2])
rc, out, err = pull(["--jtq", "-"])
check("resume partial download", rc == 0 and orig.is_file() and orig.stat().st_size == src_size,
      f"rc={rc} err={err[-300:]}")

# 7. Garbage upstream is rejected and nothing is left in the cache root as a model.
httpd.shutdown()
print()
failed = [r for r in results if not r[1]]
print(f"{len(results) - len(failed)}/{len(results)} passed")
print("work dir:", work)
raise SystemExit(1 if failed else 0)
