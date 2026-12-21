#!/usr/bin/env python3
"""Apply v3 diffs on bq-uni-termux, verify exact SHA-256, run 29 v2 + 24 v3 tests + 128 MiB DRAM bench."""
import base64
import gzip
import hashlib
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path("/home/bridgeuser/jytron")
BASE = ROOT / "claude_work" / "base"
STAGE2 = ROOT / "claude_work" / "v2_stage"
STAGE3 = ROOT / "claude_work" / "v3_stage"

EXPECT_SHA = {
    "jyasm.py": "71147082bae1973b27fb4ef73454f2edf81e466794f193c66ed383b2a947e0f5",
    "jyrun.py": "ef1631bbfb38b62a621b21a79634b9559c4af0f115ce7aa6b460c2939e9501de",
    "jyyk.py": "5a13289ffebb778e0edcd8db7f852ac6943f94f760cc030a9a54b80dd80a1441",
    "jytron.py": "62d9c81bd9bd6fd7900b5a6a1a939ce4edbe20812874a7f4c19da72b59e3140b",
    "jyc.py": "ec8e8eab571694eb350e4c90a20f73ced4cb9efc1c8c71cefa8734575aabb111",
    "jyc2.py": "fc3cc838c0307c22d922993661e153a8b39b8f2bb6e3aa7402eca1cb53a985a1",
    "jypack.py": "dc252cd43a859e0e7a51dc069bc277d2e8e015eb4a6444657076d3800103d202",
    "disa_col.py": "c182044fc939687e9d4e13f66682b8b2a47e7d8419ae00d2f35de8d0a26fb71a",
}


def apply_unified(base_dir: Path, patch_text: str):
    cur_file = None
    hunks = []

    def flush():
        if cur_file is None:
            return
        fp = base_dir / cur_file
        orig = fp.read_text(encoding="utf-8").splitlines(keepends=True)
        out = []
        pos = 0
        for start_old, ctx_lines in hunks:
            idx = start_old - 1
            if idx < pos:
                raise RuntimeError(f"overlapping hunk in {cur_file}: {idx} < {pos}")
            out.extend(orig[pos:idx])
            p = idx
            for hl in ctx_lines:
                tag, body = hl[0], hl[1:]
                if tag == " ":
                    if p >= len(orig) or orig[p] != body:
                        raise RuntimeError(f"ctx mismatch {cur_file}:{p+1}")
                    out.append(body)
                    p += 1
                elif tag == "-":
                    if p >= len(orig) or orig[p] != body:
                        raise RuntimeError(f"del mismatch {cur_file}:{p+1}")
                    p += 1
                elif tag == "+":
                    out.append(body)
            pos = p
        out.extend(orig[pos:])
        fp.write_text("".join(out), encoding="utf-8")

    for ln in patch_text.splitlines(keepends=True):
        if ln.startswith("diff --git "):
            flush()
            hunks = []
            cur_file = None
        elif ln.startswith("+++ b/jytron-pack-b/"):
            cur_file = ln[len("+++ b/jytron-pack-b/"):].strip()
        elif ln.startswith("@@ "):
            m = re.match(r"@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@", ln)
            s_old = int(m.group(1))
            c_old = int(m.group(2)) if m.group(2) is not None else 1
            if c_old == 0:
                s_old += 1
            hunks.append((s_old, []))
        elif hunks and ln[0] in " +-":
            hunks[-1][1].append(ln)
    flush()


def main():
    with tempfile.TemporaryDirectory(prefix="jy_v3_run_") as tmp:
        work = Path(tmp)
        for f in BASE.glob("*.py"):
            shutil.copy2(f, work / f.name)
        (work / "arac").mkdir()
        (work / "testler").mkdir()
        for f in (BASE / "testler").glob("*.*"):
            shutil.copy2(f, work / "testler" / f.name)

        # Apply v2 patches first (matching commit 93c5ad2)
        for pfn in ("p_small.diff", "p_tr.diff", "p_c2.diff", "p_c2_final.diff"):
            apply_unified(work, (STAGE2 / pfn).read_text(encoding="utf-8"))
        for fn in ("jypack.py", "disa_col.py"):
            shutil.copy2(STAGE2 / fn, work / fn)

        # Apply v3 diff (jytron.py, jyc.py, jyc2.py)
        b64 = (STAGE3 / "v3_p1.b64").read_text().strip() + (STAGE3 / "v3_p2.b64").read_text().strip()
        v3_patch = gzip.decompress(base64.b64decode(b64)).decode("utf-8")
        apply_unified(work, v3_patch)

        for fn, exp in EXPECT_SHA.items():
            got = hashlib.sha256((work / fn).read_bytes()).hexdigest()
            if got != exp:
                raise RuntimeError(f"SHA mismatch {fn}: got={got} exp={exp}")
        print("V3: ALL 8 CORE FILES SHA-256 VERIFIED EXACT!", flush=True)

        env = dict(os.environ)
        env["PYTHONPATH"] = str(ROOT / "sonuc" / "_arena_numpy")

        # 1. Regression: existing v2 29/29 test suite (test mode only — skips duplicate v2 benches)
        shutil.copy2(STAGE2 / "test_and_bench_arm64.py", work / "arac" / "test_and_bench_arm64.py")
        r2 = subprocess.run([sys.executable, "arac/test_and_bench_arm64.py", "tests"], cwd=str(work), env=env, timeout=300)
        if r2.returncode != 0:
            raise RuntimeError(f"v2 regression tests failed rc={r2.returncode}")
        print("V2 REGRESSION TESTS: ALL PASSED!", flush=True)

        # 2. Full v3 native ARM64 tests + 128 MiB DRAM-bound + speculative + compound MoE bench
        shutil.copy2(STAGE3 / "test_and_bench_arm64_v3.py", work / "arac" / "test_and_bench_arm64_v3.py")
        r3 = subprocess.run([sys.executable, "arac/test_and_bench_arm64_v3.py"], cwd=str(work), env=env, timeout=600)
        if r3.returncode != 0:
            sys.exit(r3.returncode)


if __name__ == "__main__":
    main()
