#!/usr/bin/env python3
"""Build matched old-HEAD/current JTQ1 real-model probe executables.

The generated programs are self-contained Jytron sources.  The only inference
codec difference is lib/jtq.jy (HEAD versus the working tree); the streaming
runtime, model, prompt, and driver are shared.  Quality programs print every
logit as f64_bits for an exact remote comparison.  Speed programs do not print
logits and measure only the requested token loop.

This tool does not download or convert a model.  The caller supplies an
existing JTQ1 GGUF path that is valid on the device.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
JY = ROOT / "native" / "jytron"
RUNTIME = ROOT / "lib" / "transformer_stream.jy"
CURRENT_JTQ = ROOT / "lib" / "jtq.jy"


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def inline_text(text: str, base: Path, seen: set[Path]) -> str:
    """Inline quoted include lines, preserving all other source text."""
    out: list[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("include "):
            raw = stripped[len("include ") :].strip()
            if len(raw) >= 2 and raw[0] == '"' and raw[-1] == '"':
                inc = Path(raw[1:-1])
                if not inc.is_absolute():
                    inc = base / inc
                inc = inc.resolve()
                if inc in seen:
                    continue
                seen.add(inc)
                out.append(inline_text(inc.read_text(encoding="utf-8"), inc.parent, seen))
                continue
        out.append(line)
    return "\n".join(out) + "\n"


def old_jtq() -> str:
    return subprocess.check_output(
        ["git", "show", "HEAD:lib/jtq.jy"], cwd=ROOT, text=True,
    )


def make_runtime(jtq_text: str, vocab: int, capture_logits: bool) -> str:
    # Replace the include before recursively inlining it.  The old and new
    # sources therefore see exactly the same policy and Joe dependencies.
    text = RUNTIME.read_text(encoding="utf-8")
    anchor = 'include "jtq.jy"'
    if text.count(anchor) != 1:
        raise RuntimeError("streaming runtime JTQ include anchor changed")
    text = text.replace(anchor, jtq_text, 1)
    source = inline_text(text, RUNTIME.parent, set())
    if capture_logits:
        anchor = "f32 ts_top_val[64]"
        if source.count(anchor) != 1:
            raise RuntimeError("streaming runtime top-k declaration changed")
        source = source.replace(
            anchor, anchor + f"\nf32 ts_all_logits[{vocab}]", 1,
        )
        anchor = "      if v == target_id"
        if source.count(anchor) != 1:
            raise RuntimeError("streaming runtime logit anchor changed")
        source = source.replace(
            anchor, "      ts_all_logits[v] = lv\n" + anchor, 1,
        )
    return source


def driver(model: str, vocab: int, prompt: int, tokens: int, capture: bool) -> str:
    if capture:
        body = f'''
pl = str_put(ts_path, 0, "{model}")
rc = ts_open_gguf(pl)
print("OPEN_RC")
print(rc)
if rc == 0
  ts_st[25] = 0
  ts_st[23] = 0
  ts_st[24] = 1
  tok = 0
  i = 0
  while i < {tokens}
    if i == 0
      tok = ts_forward_token({prompt}, 0, 0 - 1)
    else
      tok = ts_forward_token(tok, i, 0 - 1)
    end
    print("TOKEN_INDEX")
    print(i)
    print("TOKEN_ID")
    print(tok)
    v = 0
    while v < {vocab}
      print(f64_bits(ts_all_logits[v]))
      v = v + 1
    end
    i = i + 1
  end
  tmp = ts_close()
end
print("DONE")
'''
    else:
        body = f'''
pl = str_put(ts_path, 0, "{model}")
rc = ts_open_gguf(pl)
print("OPEN_RC")
print(rc)
if rc == 0
  ts_st[25] = 0
  ts_st[23] = 0
  ts_st[24] = 1
  t0 = clock_ns()
  tok = 0
  checksum = 0
  i = 0
  while i < {tokens}
    if i == 0
      tok = ts_forward_token({prompt}, 0, 0 - 1)
    else
      tok = ts_forward_token(tok, i, 0 - 1)
    end
    print("TOKEN_INDEX")
    print(i)
    print("TOKEN_ID")
    print(tok)
    checksum = checksum + tok
    i = i + 1
  end
  t1 = clock_ns()
  print("WALL_NS")
  print(t1 - t0)
  print("TOKEN_CHECKSUM")
  print(checksum)
  tmp = ts_close()
end
print("DONE")
'''
    return body


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="JTQ1 GGUF path on the device")
    ap.add_argument("--vocab", type=int, required=True)
    ap.add_argument("--prompt", type=int, required=True)
    ap.add_argument("--tokens", type=int, default=4)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--build", action="store_true")
    args = ap.parse_args()
    if args.vocab < 1 or args.tokens < 1 or args.tokens > 32:
        raise ValueError("vocab must be positive and tokens must be in 1..32")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    old_text = old_jtq()
    fixed_text = CURRENT_JTQ.read_text(encoding="utf-8")
    manifest: dict[str, object] = {
        "model": args.model,
        "vocab": args.vocab,
        "prompt": args.prompt,
        "tokens": args.tokens,
        "old_jtq_sha256": sha(old_text.encode()),
        "fixed_jtq_sha256": sha(fixed_text.encode()),
        "runtime_sha256": sha(RUNTIME.read_bytes()),
        "outputs": {},
    }
    for variant, jtq_text in (("old", old_text), ("fixed", fixed_text)):
        for mode, capture in (("quality", True), ("speed", False)):
            source = make_runtime(jtq_text, args.vocab, capture)
            source += driver(args.model, args.vocab, args.prompt, args.tokens, capture)
            stem = f"{variant}_{mode}"
            src = args.out_dir / f"{stem}.jy"
            src.write_text(source, encoding="utf-8")
            item: dict[str, object] = {
                "source": str(src), "source_bytes": src.stat().st_size,
                "source_sha256": sha(src.read_bytes()),
            }
            if args.build:
                elf = args.out_dir / f"{stem}.elf"
                result = subprocess.run(
                    [str(JY), "build", str(src), "-o", str(elf)],
                    cwd=ROOT, capture_output=True, text=True, timeout=600,
                )
                item["build_returncode"] = result.returncode
                item["build_stdout"] = result.stdout
                item["build_stderr"] = result.stderr
                if result.returncode != 0:
                    raise RuntimeError(f"build failed for {stem}: {result.stdout}\n{result.stderr}")
                item["elf"] = str(elf)
                item["elf_bytes"] = elf.stat().st_size
                item["elf_sha256"] = sha(elf.read_bytes())
            manifest["outputs"][stem] = item  # type: ignore[index]
            print(stem, json.dumps(item, sort_keys=True), flush=True)
    manifest_path = args.out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print("REAL_OLD_FIXED_GENERATED", str(manifest_path), flush=True)


if __name__ == "__main__":
    main()
