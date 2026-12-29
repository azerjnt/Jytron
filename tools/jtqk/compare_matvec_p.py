import re, struct, subprocess, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
REF = str(ROOT / 'scratch' / 'refp')

Path(REF).mkdir(exist_ok=True)
def ref_bits(model, base, rows, cols):
    drv = f'''include "{(ROOT / 'lib' / 'jtq.jy').as_posix()}"
pack8 pbuf[512]
pl = str_put(pbuf, 0, "{model}")
fd = file_open(pbuf, pl)
i = 0
while i < {cols}
  jtq_mv_x[i] = float((i % 17) - 8) / 8.0
  i = i + 1
end
rc = jtq_matvec_range_fd(fd, {base}, 0, {rows}, {cols})
r = 0
while r < {rows}
  print(f64_bits(float(jtq_mv_out[r])))
  r = r + 1
end
'''
    Path(f'{REF}/r.jy').write_text(drv)
    out = subprocess.run([str(ROOT / 'native' / 'jytron'), f'{REF}/r.jy'], capture_output=True, text=True, timeout=600).stdout.split()
    return [int(x) % (1 << 64) for x in out]
tot = bad = 0
for model in sys.argv[1:]:
    d = open(model, 'rb').read()
    for m in re.finditer(b'JTQ1', d):
        o = m.start()
        _, v, p, rows, cols = struct.unpack('<4sHHII', d[o:o+16])
        ref = ref_bits(model, o, rows, cols)
        c = subprocess.run([str(ROOT / 'scratch' / 'jtqk_test2'), model, str(o), str(rows), str(cols)], capture_output=True, text=True).stdout.split()
        cv = [int(x) for x in c[1:]]
        mism = sum(1 for a, b in zip(ref, cv) if a != b) + abs(len(ref) - len(cv))
        tot += len(ref); bad += mism
        print(Path(model).name, 'p=%d' % p, 'off', o, rows, 'x', cols, 'rc', c[0], 'mismatch', mism, flush=True)
print('TOTAL outputs', tot, 'mismatches', bad)
