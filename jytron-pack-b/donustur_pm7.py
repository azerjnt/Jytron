import re, sys

for fn in sys.argv[1:]:
    src = open(fn).read().split("\n")
    paks = set(re.findall(r"^(?:paket|pack)\s+(\w+)\[", "\n".join(src), re.M))
    out, n, other, bad = [], 0, 0, 0
    for ln in src:
        m = re.match(r"^(\s*)(\w+)\[([^\]]+)\]\s*=\s*(\d+)\s*$", ln)
        if m and m.group(2) in paks:
            v = int(m.group(4)) - 7
            if v > 7:
                bad += 1
            else:
                ln = f"{m.group(1)}{m.group(2)}[{m.group(3)}] = " + (str(v) if v >= 0 else f"0 - {-v}")
                n += 1
        else:
            m2 = re.match(r"^\s*(\w+)\[[^\]]+\]\s*=", ln)
            if m2 and m2.group(1) in paks:
                other += 1
        out.append(ln)
    open(fn, "w").write("\n".join(out))
    print(f"{fn}: donusen={n} elle_bakilacak={other} gecersiz(kod15)={bad}")
