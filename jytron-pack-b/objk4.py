import subprocess, shutil, re
import jysha as S, jyasm
exe = shutil.which("objdump") or "/data/data/com.termux/files/usr/bin/objdump"
T = [(S.sha256h(0, 1, 2), "sha256h q0, q1, v2.4s"), (S.sha256h2(3, 4, 5), "sha256h2 q3, q4, v5.4s"),
     (S.sha256su1(6, 7, 8), "sha256su1 v6.4s, v7.4s, v8.4s"), (S.sha256su0(9, 10), "sha256su0 v9.4s, v10.4s"),
     (S.add4s(11, 12, 13), "add v11.4s, v12.4s, v13.4s"), (S.mov16b(14, 15), "mov v14.16b, v15.16b"),
     (S.rev32_16b(16, 17), "rev32 v16.16b, v17.16b"), (S.ld1_4s(18, 1), "ld1 {v18.4s}, [x1]"),
     (S.st1_4s(19, 2), "st1 {v19.4s}, [x2]"), (S.ldr_q(20, 3, 32), "ldr q20, [x3, #0x20]"),
     (S.str_q(21, 4, 48), "str q21, [x4, #0x30]")]
jyasm.write_elf([w for w, _ in T], "o.elf")
out = subprocess.run([exe, "-d", "o.elf"], capture_output=True, text=True).stdout
def norm(t):
    t = re.sub(r"\s+", " ", t.split("//")[0].split(";")[0]).strip()
    return t.replace("{ ", "{").replace(" }", "}")
got = []
for l in out.splitlines():
    m = re.match(r"\s*([0-9a-f]+):\s+([0-9a-f]{8})\s+(.*)$", l)
    if m and int(m.group(1), 16) >= 0x400078:
        got.append((int(m.group(2), 16), norm(m.group(3))))
bad = 0
for (w, e), (gw, g) in zip(T, got):
    if gw != w or norm(e) != g:
        bad += 1; print("FARK beklenen:", e, "%08x" % w, "| objdump:", g, "%08x" % gw)
print("objdump", "ESIT" if bad == 0 and len(got) >= len(T) else "FARK (%d, %d/%d satir)" % (bad, len(got), len(T)))
