import subprocess, sys, os
env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8")

def vm(src):
    open("t26.jy", "w", encoding="utf-8").write(src)
    return subprocess.run([sys.executable, "jytron.py", "t26.jy"], capture_output=True, env=env).stdout

def mach(src):
    open("t26.jy", "w", encoding="utf-8").write(src)
    c = subprocess.run([sys.executable, "jyrun.py", "t26.jy", "t26.elf"], capture_output=True, env=env)
    if c.returncode != 0:
        return b"DERLEME HATASI " + c.stdout + c.stderr
    return subprocess.run(["./t26.elf"], capture_output=True).stdout
cases = [
    ("hello world", 'print("hello world")\n', "hello world\n"),
    ("bos ve karisik", 'print("")\nprint(7)\nprint("a b")\n', "\n7\na b\n"),
    ("dongu", 'i = 0\nwhile i < 3\nprint("tur")\nprint(i)\ni = i + 1\nend\n', "tur\n0\ntur\n1\ntur\n2\n"),
    ("turkce", 'print("merhaba dünya ğüşiöç")\n', "merhaba dünya ğüşiöç\n"),
    ("iki ayni", 'print("x")\nprint("x")\n', "x\nx\n"),
    ("dizili", 'array d[2]\nd[1] = 5\nprint("dizi")\nprint(d[1])\n', "dizi\n5\n"),
]
for ad, src, exp in cases:
    e = exp.encode()
    print(ad, "ESIT" if vm(src) == e and mach(src) == e else "FARK")
