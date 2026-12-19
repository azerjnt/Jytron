import subprocess, sys, os
env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
def vm(src):
    open("t27.jy", "w").write(src)
    r = subprocess.run([sys.executable, "jytron.py", "t27.jy"], capture_output=True, env=env)
    return r.stdout, r.returncode
def mach(src):
    open("t27.jy", "w").write(src)
    c = subprocess.run([sys.executable, "jyrun.py", "t27.jy", "t27.elf"], capture_output=True, env=env)
    if c.returncode != 0:
        return b"DERLEME HATASI", -1
    r = subprocess.run(["./t27.elf"], capture_output=True)
    return r.stdout, r.returncode
ok_cases = [
    ("hi", "putb(72)\nputb(105)\nputb(10)\n", b"Hi\n"),
    ("utf8", "putb(195)\nputb(188)\nputb(10)\n", "ü\n".encode()),
    ("karisik", 'print("a")\nputb(66)\nputb(10)\nprint(3)\n', b"a\nB\n3\n"),
    ("dongu", "i = 0\nwhile i < 5\nputb(65 + i)\ni = i + 1\nend\nputb(10)\n", b"ABCDE\n"),
]
for ad, src, exp in ok_cases:
    print(ad, "ESIT" if vm(src)[0] == exp and mach(src)[0] == exp else "FARK")
for ad, src in (("disi 256", "putb(256)\n"), ("disi eksi", "putb(0 - 1)\n")):
    v = vm(src); m = mach(src)
    print(ad, "ESIT" if v[1] != 0 and m == (b"", 2) else "FARK")
