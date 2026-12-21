"""v1.5 live ARM64 verification & benchmark driver for bq-uni-termux."""
import base64, gzip, hashlib, json, os, struct, subprocess, sys, tempfile, time
from pathlib import Path

BASE = Path(__file__).resolve().parent

def unpack_jyc2():
    p = BASE / "jyc2.py"
    raw = p.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()[:8]
    return sha, len(raw)

REPO_DIR = Path.cwd()
if not (REPO_DIR / "jytron.py").exists():
    for cand in [Path.home() / "jytron" / "jytron-pack-b", Path("jytron-pack-b"), BASE.parent.parent / "jytron-pack-b", BASE.parent.parent]:
        if (cand / "jytron.py").exists():
            REPO_DIR = cand
            break

sha8, sz = unpack_jyc2()
print(f"using v1.5 jyc2.py sha8={sha8} bytes={sz} repo={REPO_DIR}", flush=True)
import importlib.util
sys.path.insert(0, str(REPO_DIR))
sys.path.insert(0, str(BASE))
import jytron as J, jyasm as A
_spec = importlib.util.spec_from_file_location("jyc2", str(BASE / "jyc2.py"))
jyc2 = importlib.util.module_from_spec(_spec)
sys.modules["jyc2"] = jyc2
_spec.loader.exec_module(jyc2)
assert hashlib.sha256(Path(jyc2.__file__).read_bytes()).hexdigest()[:8] == sha8, jyc2.__file__

def compile_elf(src_text: str, out_elf: Path):
    code, funcs, blocks = [], {}, []
    for line in src_text.splitlines():
        toks = J.lex(line)
        if not toks:
            continue
        J.Parser(toks, code, blocks, funcs).statement()
    assert not blocks
    words = jyc2.compile_code(code, funcs=funcs)
    A.write_elf(words, str(out_elf))

def init_x_jy(var: str, n: int, seed: int = 13) -> str:
    return (f"i = 0\nwhile i < {n}\n"
            f"    t = i * 37 + {seed}\n"
            f"    q = t / 121\n"
            f"    {var}[i] = t - q * 121 - 60\n"
            f"    i = i + 1\nend\n")

def make_files(d: Path, R: int, K: int, B: int, s64: bool, seed: int = 7, x_seed: int = 13):
    blk = 64 if s64 else 32
    nb = K // blk
    tab = J.TABLO
    import random
    rng = random.Random(seed)
    nib = bytes([((rng.randrange(15)) << 4) | rng.randrange(15) for _ in range(R * K // 2)])
    sc_vals = [rng.choice([0.0625, 0.125, -0.09375, 0.15625, -0.0625]) for _ in range(R * nb)]
    sc_b = struct.pack(f"<{len(sc_vals)}e", *sc_vals)
    x_vals = [((i * 37 + x_seed) % 121) - 60 for i in range(B * K)]
    (d / "w.bin").write_bytes(nib)
    (d / "s.bin").write_bytes(sc_b)
    # Reference exact int result using J.TABLO and fp16 values
    sc_f = struct.unpack(f"<{len(sc_vals)}e", sc_b)
    ref = []
    for t in range(B):
        xt = x_vals[t*K:(t+1)*K]
        for r in range(R):
            acc = 0.0
            rb = r * (K // 2)
            for g in range(nb):
                gb = rb + g * (blk // 2)
                s_val = sc_f[r * nb + g]
                dot = 0
                if blk == 64:
                    for bi in range(16):
                        b0 = nib[gb + bi]; b1 = nib[gb + 16 + bi]
                        dot += tab[b0 & 15] * xt[g*64 + bi]
                        dot += tab[b0 >> 4] * xt[g*64 + 16 + bi]
                        dot += tab[b1 & 15] * xt[g*64 + 32 + bi]
                        dot += tab[b1 >> 4] * xt[g*64 + 48 + bi]
                else:
                    for bi in range(16):
                        b0 = nib[gb + bi]
                        dot += tab[b0 & 15] * xt[g*32 + bi]
                        dot += tab[b0 >> 4] * xt[g*32 + 16 + bi]
                acc += float(dot) * s_val
            # round-to-nearest-even matches fcvtns
            ref.append(int(round(acc)))
    return ref

def fsha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()

def run_parity_suite(d: Path):
    cases = [
        ("mv_s64_T1", 32, 256, 1, True, 1, "mv"),
        ("mv_s64_T8", 32, 256, 1, True, 8, "mv"),
        ("mv_s64_T0", 32, 256, 1, True, 0, "mv"),
        ("mv_s64_R19_T8", 19, 256, 1, True, 8, "mv"),
        ("mm_s64_B4_T8", 32, 256, 4, True, 8, "mm"),
        ("mm_s64_B5_T8", 32, 256, 5, True, 8, "mm"),
        ("mm_s64_B8_T1", 32, 256, 8, True, 1, "mm"),
        ("mm_s64_B8_T8", 32, 256, 8, True, 8, "mm"),
        ("mm_s64_B8_T0", 32, 256, 8, True, 0, "mm"),
        ("mm_s64_R19_B8_T8", 19, 256, 8, True, 8, "mm"),
        ("mm_s32_B4_T8", 32, 256, 4, False, 8, "mm"),
        ("mm_s32_B8_T8", 32, 256, 8, False, 8, "mm"),
    ]
    passed = 0
    for idx, (tag, R, K, B, s64, T, kind) in enumerate(cases):
        cd = d / tag; cd.mkdir()
        ref = make_files(cd, R, K, B, s64, seed=100 + idx, x_seed=17 + idx * 3)
        hw, hs = fsha(cd / "w.bin"), fsha(cd / "s.bin")
        blk = 64 if s64 else 32
        op = ("matvec4s64" if s64 else "matvec4s") if kind == "mv" else ("matmul4s64" if s64 else "matmul4s")
        call = f"{op}(w, x, s, y, {R}, {K}, {T})" if kind == "mv" else f"{op}(w, x, s, y, {R}, {K}, {B}, {T})"
        src = f"""
pack w[{R * K}]
int8 x[{B * K}]
half s[{R * (K // blk)}]
array y[{B * R}]
load("w.bin", "{hw}", w)
load("s.bin", "{hs}", s)
{init_x_jy("x", B * K, 17 + idx * 3)}
{call}
i = 0
while i < {B * R}
    print(y[i])
    i = i + 1
end
"""
        elf = cd / "t.elf"
        compile_elf(src, elf)
        r = subprocess.run([str(elf)], cwd=str(cd), capture_output=True, text=True, timeout=30)
        assert r.returncode == 0, f"{tag} rc={r.returncode} err={r.stderr}"
        got = [int(ln.strip()) for ln in r.stdout.strip().splitlines() if ln.strip()]
        assert len(got) == len(ref), f"{tag} len {len(got)} != {len(ref)}"
        maxd = max(abs(a - b) for a, b in zip(got, ref))
        assert maxd == 0, f"{tag} maxd={maxd} got[:5]={got[:5]} ref[:5]={ref[:5]}"
        print(f"  PARITY {tag:18s}: EXACT (diff=0)", flush=True)
        passed += 1
    return passed

def run_stress_race(d: Path):
    """100 alternating T=8 dispatches (mv + mm B=8 + mm B=4) to stress Dekker wake-guard pool."""
    sd = d / "stress"; sd.mkdir()
    R, K = 128, 256
    ref1 = make_files(sd, R, K, 1, True, seed=777, x_seed=19)
    ref8 = make_files(sd, R, K, 8, True, seed=777, x_seed=29)
    # Checksum of ref1 + ref8
    chk1 = sum(ref1)
    chk8 = sum(ref8)
    hw, hs = fsha(sd / "w.bin"), fsha(sd / "s.bin")
    src = f"""
pack w[{R * K}]
int8 x1[{K}]
int8 x8[{8 * K}]
half s[{R * (K // 64)}]
array y1[{R}]
array y8[{8 * R}]
load("w.bin", "{hw}", w)
load("s.bin", "{hs}", s)
{init_x_jy("x1", K, 19)}
{init_x_jy("x8", 8 * K, 29)}
it = 0
bad = 0
while it < 100
    matvec4s64(w, x1, s, y1, {R}, {K}, 8)
    matmul4s64(w, x8, s, y8, {R}, {K}, 8, 8)
    matmul4s64(w, x8, s, y8, {R}, {K}, 4, 8)
    matmul4s64(w, x8, s, y8, {R}, {K}, 8, 8)
    c1 = 0
    i = 0
    while i < {R}
        c1 = c1 + y1[i]
        i = i + 1
    end
    c8 = 0
    i = 0
    while i < {8 * R}
        c8 = c8 + y8[i]
        i = i + 1
    end
    if c1 != {chk1}
        bad = bad + 1
    end
    if c8 != {chk8}
        bad = bad + 1
    end
    it = it + 1
end
print(bad)
"""
    elf = sd / "stress.elf"
    compile_elf(src, elf)
    r = subprocess.run([str(elf)], cwd=str(sd), capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, f"stress rc={r.returncode}"
    bad = int(r.stdout.strip())
    assert bad == 0, f"STRESS FAILED bad={bad}"
    print("  STRESS 400_T8_DISPATCHES: PASS (bad=0)", flush=True)
    return True

def run_bench_17m(d: Path):
    """Live 17.0 MiB 4x2048x4096 bench with internal loop differential (zero spawn noise)."""
    bd = d / "b17m"; bd.mkdir()
    R, K, L = 2048, 4096, 4
    w_n = R * K
    for s64 in (True, False):
        blk = 64 if s64 else 32
        tag = "s64" if s64 else "s32"
        (bd / f"w_{tag}.bin").write_bytes(bytes([0x69, 0x3A, 0xC5, 0x4B]) * (w_n // 8))
        sc_b = struct.pack("<4e", 0.0625, 0.125, -0.09375, 0.15625)
        (bd / f"s_{tag}.bin").write_bytes(sc_b * ((R * (K // blk)) // 4))
    h_w = {t: fsha(bd / f"w_{t}.bin") for t in ("s64", "s32")}
    h_s = {t: fsha(bd / f"s_{t}.bin") for t in ("s64", "s32")}

    def bench_case(name, op, s64, B, T, reps=10, cpus="0-7"):
        blk = 64 if s64 else 32
        tag = "s64" if s64 else "s32"
        def make_src(nrep):
            lines = [f"pack w{l}[{w_n}]" for l in range(L)]
            lines += [f"half s{l}[{R * (K // blk)}]" for l in range(L)]
            lines += [f"int8 x[{8 * K}]", f"array y[{B * R}]"]
            lines += [f'load("w_{tag}.bin", "{h_w[tag]}", w{l})' for l in range(L)]
            lines += [f'load("s_{tag}.bin", "{h_s[tag]}", s{l})' for l in range(L)]
            lines += init_x_jy("x", 8 * K, 13).splitlines()
            lines += [f"it = 0", f"while it < {nrep}"]
            for l in range(L):
                c = (f"{op}(w{l}, x, s{l}, y, {R}, {K}, {T})" if "vec" in op
                     else f"{op}(w{l}, x, s{l}, y, {R}, {K}, {B}, {T})")
                lines.append(f"    {c}")
            lines += ["    it = it + 1", "end", "print(y[0])"]
            return "\n".join(lines) + "\n"
        ea = bd / f"a_{name}.elf"; eb = bd / f"b_{name}.elf"
        compile_elf(make_src(2), ea)
        compile_elf(make_src(2 + reps), eb)
        subprocess.run(["taskset", "-c", cpus, str(ea)], cwd=str(bd), check=True, stdout=subprocess.DEVNULL)
        ts = []
        for _ in range(5):
            t0 = time.perf_counter(); subprocess.run(["taskset", "-c", cpus, str(ea)], cwd=str(bd), check=True, stdout=subprocess.DEVNULL); t1 = time.perf_counter()
            t2 = time.perf_counter(); subprocess.run(["taskset", "-c", cpus, str(eb)], cwd=str(bd), check=True, stdout=subprocess.DEVNULL); t3 = time.perf_counter()
            ts.append(((t3 - t2) - (t1 - t0)) * 1000.0 / reps)
        ts.sort()
        print(f"  BENCH {name:16s}: {ts[2]:6.3f} ms [{ts[0]:.3f},{ts[-1]:.3f}]", flush=True)
        return {"median_ms": round(ts[2], 3), "min_ms": round(ts[0], 3), "max_ms": round(ts[-1], 3)}

    res = {}
    res["mv_s64_T1"]    = bench_case("mv_s64_T1",    "matvec4s64", True,  1, 1, reps=4, cpus="7")
    res["mv_s64_T8"]    = bench_case("mv_s64_T8",    "matvec4s64", True,  1, 8, reps=12)
    res["mv_s64_T0"]    = bench_case("mv_s64_T0",    "matvec4s64", True,  1, 0, reps=12)
    res["mm_s64_B4_T8"] = bench_case("mm_s64_B4_T8", "matmul4s64", True,  4, 8, reps=10)
    res["mm_s64_B4_T0"] = bench_case("mm_s64_B4_T0", "matmul4s64", True,  4, 0, reps=10)
    res["mm_s64_B5_T8"] = bench_case("mm_s64_B5_T8", "matmul4s64", True,  5, 8, reps=10)
    res["mm_s64_B8_T1"] = bench_case("mm_s64_B8_T1", "matmul4s64", True,  8, 1, reps=2, cpus="7")
    res["mm_s64_B8_T8"] = bench_case("mm_s64_B8_T8", "matmul4s64", True,  8, 8, reps=10)
    res["mm_s64_B8_T0"] = bench_case("mm_s64_B8_T0", "matmul4s64", True,  8, 0, reps=10)
    res["mm_s32_B4_T8"] = bench_case("mm_s32_B4_T8", "matmul4s",   False, 4, 8, reps=10)
    res["mm_s32_B8_T8"] = bench_case("mm_s32_B8_T8", "matmul4s",   False, 8, 8, reps=10)
    return res

def run_arm64_spec_e2e(d: Path):
    """Real standalone compiled AArch64 ELF64 speculative decoding (16L 68 MiB cold-DRAM + 4L 17 MiB)!"""
    sd = d / "spec_e2e"; sd.mkdir()
    R, K = 2048, 4096
    # Check free MemAvailable before allocating 68 MiB
    mem_avail_mb = 0
    try:
        for ln in open("/proc/meminfo"):
            if ln.startswith("MemAvailable:"):
                mem_avail_mb = int(ln.split()[1]) // 1024
    except Exception:
        pass
    print(f"  SPEC_E2E MemAvailable={mem_avail_mb} MiB", flush=True)
    # Prepare 1 layer file reused across 16 distinct buffers (68 MiB s64+half, exceeds mobile L3/SLC!)
    (sd / "w.bin").write_bytes(bytes([0x69, 0x3A, 0xC5, 0x4B]) * ((R * K) // 8))
    (sd / "s.bin").write_bytes(struct.pack("<4e", 0.0625, 0.125, -0.09375, 0.15625) * ((R * (K // 64)) // 4))
    (sd / "x.bin").write_bytes(bytes([13, 241, 7, 19]) * ((8 * K) // 4))
    # Tiny draft layer (128 x 2048, 128 KiB weights)
    DR, DK = 128, 2048
    (sd / "dw.bin").write_bytes(bytes([0x5A, 0x3C, 0x96, 0x4B]) * ((DR * DK) // 8))
    (sd / "ds.bin").write_bytes(struct.pack("<4e", 0.0625, 0.125, -0.09375, 0.15625) * ((DR * (DK // 64)) // 4))
    hw, hs = fsha(sd / "w.bin"), fsha(sd / "s.bin")
    hdw, hds = fsha(sd / "dw.bin"), fsha(sd / "ds.bin")

    results = {"mem_avail_mb": mem_avail_mb}
    configs = [(4, 17.0, 10)]
    if mem_avail_mb >= 384 or mem_avail_mb == 0:
        configs.append((16, 68.0, 4))
    for L, mib, reps in configs:
        # Target B=1, B=4, B=8, Draft B=1 (k=3 & k=7) inside standalone ELF64
        def run_op(tag, body_lines, nrep):
            lines = [f"pack w{l}[{R*K}]" for l in range(L)]
            lines += [f"half s{l}[{R*(K//64)}]" for l in range(L)]
            lines += [f"pack dw[{DR*DK}]", f"half ds[{DR*(DK//64)}]", f"int8 dx[{DK}]", f"array dy[{DR}]"]
            lines += [f"int8 x[{8*K}]", f"array y[{8*R}]"]
            lines += [f'load("w.bin", "{hw}", w{l})' for l in range(L)]
            lines += [f'load("s.bin", "{hs}", s{l})' for l in range(L)]
            lines += [f'load("dw.bin", "{hdw}", dw)', f'load("ds.bin", "{hds}", ds)']
            lines += init_x_jy("dx", DK, 7).splitlines()
            lines += init_x_jy("x", 8 * K, 13).splitlines()
            lines += [f"it = 0", f"while it < {nrep}"]
            lines += ["    " + ln for ln in body_lines]
            lines += ["    it = it + 1", "end", "print(y[0])"]
            ea = sd / f"sp_a_{tag}.elf"; eb = sd / f"sp_b_{tag}.elf"
            hdr = lines[:-(5 + len(body_lines))]
            compile_elf("\n".join(hdr) + "\nit = 0\nwhile it < 1\n" + "\n".join("    " + ln for ln in body_lines) + "\n    it = it + 1\nend\nprint(y[0])\n", ea)
            compile_elf("\n".join(lines) + "\n", eb)
            subprocess.run(["taskset", "-c", "0-7", str(ea)], cwd=str(sd), check=True, stdout=subprocess.DEVNULL)
            ts = []
            for _ in range(5):
                t0 = time.perf_counter(); subprocess.run(["taskset", "-c", "0-7", str(ea)], cwd=str(sd), check=True, stdout=subprocess.DEVNULL); t1 = time.perf_counter()
                t2 = time.perf_counter(); subprocess.run(["taskset", "-c", "0-7", str(eb)], cwd=str(sd), check=True, stdout=subprocess.DEVNULL); t3 = time.perf_counter()
                ts.append(((t3 - t2) - (t1 - t0)) * 1000.0 / (nrep - 1))
            ts.sort()
            return ts[2], ts[0], ts[-1]

        b1_m, b1_mn, b1_mx = run_op(f"L{L}_b1", [f"matvec4s64(w{l}, x, s{l}, y, {R}, {K}, 8)" for l in range(L)], reps + 1)
        b4_m, b4_mn, b4_mx = run_op(f"L{L}_b4", [f"matmul4s64(w{l}, x, s{l}, y, {R}, {K}, 4, 8)" for l in range(L)], reps + 1)
        b8_m, b8_mn, b8_mx = run_op(f"L{L}_b8", [f"matmul4s64(w{l}, x, s{l}, y, {R}, {K}, 8, 8)" for l in range(L)], reps + 1)
        # Real draft step x3 (B4_k3) and x7 (B8_k7) + target verify!
        sp4_lines = [f"matvec4s64(dw, dx, ds, dy, {DR}, {DK}, 1)"] * 3 + [f"matmul4s64(w{l}, x, s{l}, y, {R}, {K}, 4, 8)" for l in range(L)]
        sp8_lines = [f"matvec4s64(dw, dx, ds, dy, {DR}, {DK}, 1)"] * 7 + [f"matmul4s64(w{l}, x, s{l}, y, {R}, {K}, 8, 8)" for l in range(L)]
        s4_m, _, _ = run_op(f"L{L}_sp4", sp4_lines, reps + 1)
        s8_m, _, _ = run_op(f"L{L}_sp8", sp8_lines, reps + 1)
        # At expected acceptance alpha=0.70 (tpv_B4=3.0) and alpha=0.85 (tpv_B8=4.8) — same formula as cold_dram_spec_100m
        tpv4, tpv8 = 3.0, 4.8
        row = {
            "layers": L, "s64_mib": mib,
            "b1_ms": round(b1_m, 3), "b1_min": round(b1_mn, 3), "b1_max": round(b1_mx, 3),
            "b1_gbps": round((mib * 1.048576) / max(b1_m, 1e-6), 2),
            "b4_ms": round(b4_m, 3), "b4_per_tok": round(b4_m / 4.0, 3),
            "b8_ms": round(b8_m, 3), "b8_per_tok": round(b8_m / 8.0, 3),
            "spec_b4_k3_cycle_ms": round(s4_m, 3), "spec_b4_tok_ms": round(s4_m / tpv4, 3),
            "spec_b4_vs_b1": round(b1_m / (s4_m / tpv4), 2),
            "spec_b8_k7_cycle_ms": round(s8_m, 3), "spec_b8_tok_ms": round(s8_m / tpv8, 3),
            "spec_b8_vs_b1": round(b1_m / (s8_m / tpv8), 2),
        }
        results[f"L{L}"] = row
        print(f"  SPEC_E2E L={L} ({mib:.0f} MiB): B1={b1_m:.3f} ms ({row['b1_gbps']} GB/s) | B4={b4_m:.3f} ({row['b4_per_tok']}/t) | B8={b8_m:.3f} ({row['b8_per_tok']}/t) | SPEC_B4(p=0.7)={row['spec_b4_tok_ms']}/t ({row['spec_b4_vs_b1']}x vs B1) | SPEC_B8(p=0.85)={row['spec_b8_tok_ms']}/t ({row['spec_b8_vs_b1']}x vs B1)", flush=True)
    return results

def main():
    with tempfile.TemporaryDirectory(prefix="jy_v15_") as td:
        d = Path(td)
        p_ok = run_parity_suite(d)
        run_stress_race(d)
        b17 = run_bench_17m(d)
        spec = run_arm64_spec_e2e(d)
        out = {"jyc2_sha8": sha8, "parity_passed": p_ok, "bench_17m": b17, "spec_e2e": spec}
        print("=== V15_LIVE_JSON ===")
        print(json.dumps(out, indent=2))

if __name__ == "__main__":
    main()
