import re, sys

for fn in sys.argv[1:]:
    src = open(fn).read().split("\n")
    paks = set(re.findall(r"^(?:paket|pack)\s+(\w+)\[", "\n".join(src), re.M))
    out, n = [], 0
    for ln in src:
        m = re.match(r"^(\s*)(\w+)\[([^\]]+)\]\s*=\s*(.+?)\s*$", ln)
        if m and m.group(2) in paks and not re.match(r"^(-?\d+|0 - \d+)$", m.group(4)):
            ln = f"{m.group(1)}{m.group(2)}[{m.group(3)}] = ({m.group(4)}) - 7"
            n += 1
        out.append(ln)
    open(fn, "w").write("\n".join(out))
    if n:
        print(f"{fn}: ifade donusen={n}")
