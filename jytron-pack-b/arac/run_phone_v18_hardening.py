"""
Single-command Termux/ARM64 runner for v18 hardening verification once bq-uni-termux reconnects.
Runs:
  1. Backup remote root -> claude_work/backups/pre_v18_hardening_<ts>/
  2. Print SHA-256 diff vs shipped SHA256SUMS
  3. Run real ARM64 test suite (arac/test.sh --vm -> positive & negative reported separately)
  4. Build & run sdot_batch_opt benchmark (pure Cortex-A75 SDOT peak GMAC/s + B=3/4/8 efficiency)
  5. Export JQ4K 4.500 bpw models (135M from f16.gguf, 360M from Q8_0.gguf) with RMSE report
  (Never executes git push; never touches video_2d.)
"""
import datetime, hashlib, json, os, shutil, struct, subprocess, sys
from pathlib import Path

ROOT = Path("/home/bridgeuser/jytron")
PACK = ROOT / "jytron-pack-b" if (ROOT / "jytron-pack-b").exists() else ROOT
WORK = Path("/home/bridgeuser/jytron/claude_work")
OUT = WORK / "v18_hardening"
OUT.mkdir(parents=True, exist_ok=True)


def sha16(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()[:16]


def step_backup():
    ts = datetime.datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")
    bdir = WORK / "backups" / f"pre_v18_hardening_{ts}"
    bdir.mkdir(parents=True, exist_ok=True)
    for fn in ("jytron.py", "jyc2.py", "jyc2_tr.py", "jy_tr_ops.py", "jy_rt.py"):
        src = PACK / fn
        if src.exists():
            shutil.copy2(src, bdir / fn)
    print(f"[1/5] Backup saved: {bdir}")


def step_sha_diff():
    sums = PACK / "SHA256SUMS"
    if not sums.exists():
        print("[2/5] No SHA256SUMS found, skipping diff.")
        return
    diffs = []
    for line in sums.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        exp, rel = line.split(None, 1)
        p = PACK / rel
        if not p.exists():
            diffs.append(("MISSING", rel, exp[:16], "-"))
        else:
            got = hashlib.sha256(p.read_bytes()).hexdigest()
            if got != exp:
                diffs.append(("DIFF", rel, exp[:16], got[:16]))
    print(f"[2/5] SHA diff count: {len(diffs)}")
    for d in diffs:
        print(" ", d)
    (OUT / "sha_diff.json").write_text(json.dumps(diffs, indent=2), encoding="utf-8")


def step_tests():
    print("[3/5] Running real ARM64 test suite...")
    r = subprocess.run(["bash", "arac/test.sh", "--vm"], cwd=str(PACK), text=True, capture_output=True)
    print(r.stdout)
    if r.returncode != 0:
        print(r.stderr)
        sys.exit(r.returncode)


def step_sdot_bench():
    print("[4/5] Measuring Cortex-A75 peak SDOT GMAC/s & B=3/4/8 efficiency...")
    sys.path.insert(0, str(PACK))
    sys.path.insert(0, str(PACK / "arac"))
    import sdot_batch_opt as S
    elf = OUT / "sdot_bench_a75.elf"
    meta = S.build_sdot_bench_elf(str(elf), R=1536, K=576, iters_peak=2000000, reps_mm=16)
    os.chmod(elf, 0o755)
    raw = subprocess.check_output(["taskset", "-c", "7", str(elf)])
    t_peak, t_b3, t_b4, t_b8 = struct.unpack("<4Q", raw)
    g_peak = meta["peak_macs"] / t_peak
    g_b3 = meta["b3_macs"] / t_b3
    g_b4 = meta["b4_macs"] / t_b4
    g_b8 = meta["b8_macs"] / t_b8
    res = {
        "pure_sdot_gmacs": g_peak,
        "b3_4r3t_gmacs": g_b3, "b3_pct_of_peak": 100.0 * g_b3 / g_peak,
        "b4_4r4t_gmacs": g_b4, "b4_pct_of_peak": 100.0 * g_b4 / g_peak,
        "b8_2r8t_gmacs": g_b8, "b8_pct_of_peak": 100.0 * g_b8 / g_peak,
        "raw_ns": [t_peak, t_b3, t_b4, t_b8],
    }
    print(json.dumps(res, indent=2))
    (OUT / "sdot_bench_a75.json").write_text(json.dumps(res, indent=2), encoding="utf-8")


def step_export_jq4k():
    print("[5/5] Exporting JQ4K 4.500 bpw models (asym64 + sym32)...")
    env = os.environ.copy()
    np_dir = ROOT / "sonuc" / "_arena_numpy"
    if np_dir.exists():
        env["PYTHONPATH"] = f"{np_dir}:{env.get('PYTHONPATH', '')}"
    jobs = [
        (WORK / "v18/models/SmolLM2-135M-Instruct-f16.gguf", "135m_asym64_i8", "asym64", "i8"),
        (WORK / "v18/models/SmolLM2-135M-Instruct-f16.gguf", "135m_sym32_i8",  "sym32",  "i8"),
        (WORK / "v18/models/SmolLM2-360M-Instruct-Q8_0.gguf", "360m_asym64_i8", "asym64", "i8"),
    ]
    for src, tag, fmt, keep in jobs:
        if not src.exists():
            print(f"  SKIP missing {src}")
            continue
        subprocess.check_call([
            sys.executable, str(PACK / "arac/export_jq4k.py"),
            "--src", str(src),
            "--out", str(OUT / f"{tag}.jq4"),
            "--meta", str(OUT / f"{tag}.meta.json"),
            "--fmt", fmt, "--keep-emb-lm", keep,
        ], env=env)


if __name__ == "__main__":
    step_backup()
    step_sha_diff()
    step_tests()
    step_sdot_bench()
    step_export_jq4k()
    print("DONE. Review", OUT, "then run local/remote git commit & tag v18 (NO push).")
