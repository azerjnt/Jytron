#!/usr/bin/env python3
"""Build the on-device bundle: Kusursuz / Daha / Offload speed+quality ELFs (aarch64)
plus the aarch64 jtqk worker.  All runtime ELFs use the same driver with mmap ON
(the `ts_st[25] = 0` mmap-disable line is removed on purpose).

Usage: build_phone_bundle.py OUT_DIR MODEL_ON_DEVICE VOCAB PROMPT TOKENS
Requires: native/jytron (builds aarch64 ELFs), a worker built beforehand at OUT_DIR/jtqk_worker_arm64.
"""
import hashlib, importlib.util, io, json, lzma, subprocess, sys, tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
JY = ROOT / "native" / "jytron"
spec = importlib.util.spec_from_file_location("rjo", ROOT / "tools" / "jtq_real_old_fixed.py")
rjo = importlib.util.module_from_spec(spec); spec.loader.exec_module(rjo)


def variants():
    old = subprocess.check_output(["git", "show", "dfebdcd:lib/jtq.jy"], cwd=ROOT, text=True)
    kus = subprocess.check_output(["git", "show", "e082b3e:lib/jtq.jy"], cwd=ROOT, text=True)
    # Daha da Kusursuz (champion, e082b3e) and the current runtime lib/jtq.jy,
    # which includes the jtqk worker offload (auto-started by the runtime).
    daha = subprocess.check_output(["git", "show", "e082b3e:lib/jtq_daha_kusursuz.jy"], cwd=ROOT, text=True)
    off = (ROOT / "lib" / "jtq.jy").read_text(encoding="utf-8")
    return {"old": old, "kus": kus, "daha": daha, "off": off}


def main() -> None:
    out_dir, model, vocab, prompt, tokens = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for name, jtq_text in variants().items():
        for mode, capture in (("quality", True), ("speed", False)):
            source = rjo.make_runtime(jtq_text, vocab, capture)
            # Drop only the driver's mmap-disabling override; the phone protocol keeps mmap on.
            body = rjo.driver(model, vocab, prompt, tokens, capture)
            assert body.count("  ts_st[25] = 0\n") == 1, body.count("  ts_st[25] = 0\n")
            source += body.replace("  ts_st[25] = 0\n", "", 1)
            stem = f"{name}_{mode}"
            src = out_dir / f"{stem}.jy"
            src.write_text(source, encoding="utf-8")
            elf = out_dir / f"{stem}.elf"
            r = subprocess.run([str(JY), "build", str(src), "-o", str(elf)], cwd=ROOT, capture_output=True, text=True, timeout=900)
            if r.returncode != 0 or not elf.is_file():
                raise SystemExit(f"build failed {stem}: {r.stdout}\n{r.stderr}")
            manifest[stem] = {"elf_bytes": elf.stat().st_size, "sha256": hashlib.sha256(elf.read_bytes()).hexdigest()}
            print(stem, manifest[stem], flush=True)
    # The runtime starts ./jtqk_worker from its working directory, so the bundle ships it under that name.
    worker = out_dir / "jtqk_worker_arm64"
    manifest["jtqk_worker"] = {"elf_bytes": worker.stat().st_size, "sha256": hashlib.sha256(worker.read_bytes()).hexdigest()}
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    names = [f"{s}.elf" for s in ("old_speed", "old_quality", "kus_speed", "kus_quality", "daha_speed", "daha_quality", "off_speed", "off_quality")] + ["jtqk_worker_arm64", "manifest.json"]
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as t:
        for n in names:
            t.add(out_dir / n, arcname=("jtqk_worker" if n == "jtqk_worker_arm64" else n))
    data = lzma.compress(buf.getvalue(), preset=9 | lzma.PRESET_EXTREME)
    (out_dir / "offload_bundle.tar.xz").write_bytes(data)
    print("bundle", len(data), hashlib.sha256(data).hexdigest())


if __name__ == "__main__":
    main()
