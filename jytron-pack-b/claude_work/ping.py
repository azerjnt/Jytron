import os, sys, time, shutil, subprocess
print("zaman", time.strftime("%Y-%m-%d %H:%M:%S"), "| kullanici", os.environ.get("USER") or os.getuid(), "| cwd", os.getcwd())
print("yuk", os.getloadavg(), "| cekirdek", os.cpu_count())
mem = {l.split(":")[0]: l.split(":")[1].strip() for l in open("/proc/meminfo")}
print("RAM bos", mem.get("MemAvailable"), "| toplam", mem.get("MemTotal"))
print("python", sys.version.split()[0], "| gemini", shutil.which("gemini"), "| node", shutil.which("node"))
print("klasor:", " ".join(sorted(os.listdir("."))[:60]))
r = subprocess.run(["git", "--no-optional-locks", "status", "-s"], capture_output=True, text=True)
print("git:", (r.stdout or r.stderr).strip()[:400] or "temiz")
