import subprocess, shutil, struct, re
import jyc2 as C
exe = shutil.which("objdump") or "/data/data/com.termux/files/usr/bin/objdump"
T = [(C.fmul_s(1, 2, 3), "fmul s1, s2, s3"), (C.fdiv_s(1, 2, 3), "fdiv s1, s2, s3"),
     (C.fadd_s(1, 2, 3), "fadd s1, s2, s3"), (C.fmax_s(1, 2, 3), "fmax s1, s2, s3"),
     (C.fmin_s(1, 2, 3), "fmin s1, s2, s3"), (C.fabs_s(1, 2), "fabs s1, s2"),
     (C.fcmp_s(1, 2), "fcmp s1, s2"), (C.fcmp0_s(1), "fcmp s1, #0.0"),
     (C.scvtf_sw(1, 2), "scvtf s1, w2"), (C.fmov_sw(1, 2), "fmov s1, w2"),
     (C.fmov_ws(1, 2), "fmov w1, s2"), (C.fmov_sw(7, 31), "fmov s7, wzr"),
     (C.ldr_s_o(1, 2, 8), "ldr s1, [x2, #8]"), (C.ldr_w_r(1, 2, 3), "ldr w1, [x2, x3]"),
     (C.ldr_s_r(1, 2, 3), "ldr s1, [x2, x3]"), (C.fcvtns_w(1, 2), "fcvtns w1, s2")]
open("o.bin", "wb").write(b"".join(struct.pack("<I", w) for w, _ in T))
import jyasm
jyasm.write_elf([w for w, _ in T], "o.elf")
out = subprocess.run([exe, "-d", "o.elf"], capture_output=True, text=True).stdout
if not out.strip(): print("objdump bos cikti")
got = []
for l in out.splitlines():
    p = l.split("\t")
    if len(p) >= 3 and re.match(r"\s*[0-9a-f]+:", p[0]):
        got.append(re.sub(r"\s+", " ", " ".join(p[2:]).split("//")[0]).strip().replace(" ,", ","))
bad = 0
for (w, e), g in zip(T, got):
    if re.sub(r"\s+", " ", e) != g:
        bad += 1; print("FARK beklenen:", e, "| objdump:", g)
print("objdump", "ESIT" if bad == 0 and len(got) == len(T) else "FARK (%d, %d/%d satir)" % (bad, len(got), len(T)))
