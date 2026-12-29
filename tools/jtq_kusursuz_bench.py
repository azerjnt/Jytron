#!/usr/bin/env python3
"""Reproducible JTQ1 reference/fast full-logit and timing probe.

This is a synthetic model benchmark (one layer by default).  It does not
measure answer quality, energy, thermal behavior, or calibrated device
performance.  The default reference codec variant is benchmark-only;
production lib/jtq.jy is not edited by this tool.  `--old-head` instead uses
the actual HEAD:lib/jtq.jy as the old inference reference for a controlled
old-vs-fixed comparison.  Dimension options allow the same probe to check
non-square FFN shapes such as d=576 and d_ff=1536.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import resource
import struct
import subprocess
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
JY = ROOT / "native" / "jytron"
CONVERTER = ROOT / "selfhost" / "jquant" / "jtq_convert.jy"
RUNTIME = ROOT / "lib" / "transformer_stream.jy"
PRODUCTION_JTQ = ROOT / "lib" / "jtq.jy"
POLICY = ROOT / "lib" / "jtq_policy.jy"
JOE = ROOT / "lib" / "joe.jy"

D = 256
D_FF = 256
VOCAB = 32
N_LAYERS = 1
N_HEADS = 2
N_KV = 2
HD = D // N_HEADS
KV_DIM = N_KV * HD
EPS = 1e-5
TOKENS = 8


def _gs(value: str) -> bytes:
    raw = value.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _gkv(key: str, value_type: int, payload: bytes) -> bytes:
    return _gs(key) + struct.pack("<I", value_type) + payload


def _f32(value: float) -> float:
    return struct.unpack("<f", struct.pack("<f", value))[0]


def _f32s(values: list[float]) -> list[float]:
    return [_f32(value) for value in values]


def _det_mat(seed: int, rows: int, cols: int, scale: float = 0.25) -> list[float]:
    return _f32s([
        math.sin((seed * 97 + i * 31 + 3) * 0.17) * scale
        for i in range(rows * cols)
    ])


def _build_gguf() -> bytes:
    """Build the same deterministic F32 model used by the probe."""
    tokens = ["<bos>", "<eos>", "h", "i", "!", " ", "hi"] + [f"t{i}" for i in range(7, VOCAB)]
    merges = ["h i"]
    tensors: list[tuple[str, list[int], bytes]] = []

    def add(name: str, dims: list[int], values: list[float]) -> None:
        values = _f32s(values)
        tensors.append((name, dims, struct.pack(f"<{len(values)}f", *values)))

    add("token_embd.weight", [D, VOCAB], _det_mat(1, VOCAB, D, 0.35))
    add("output_norm.weight", [D], [1.0 + 0.05 * math.sin(i) for i in range(D)])
    add("output.weight", [D, VOCAB], _det_mat(2, VOCAB, D, 0.4))
    for layer in range(N_LAYERS):
        seed = (layer + 1) * 10
        prefix = f"blk.{layer}"
        add(f"{prefix}.attn_norm.weight", [D], [1.0 + 0.03 * math.cos(i + layer) for i in range(D)])
        add(f"{prefix}.attn_q.weight", [D, D], _det_mat(seed + 1, D, D, 0.25))
        add(f"{prefix}.attn_k.weight", [D, KV_DIM], _det_mat(seed + 2, D, KV_DIM, 0.25))
        add(f"{prefix}.attn_v.weight", [D, KV_DIM], _det_mat(seed + 3, D, KV_DIM, 0.25))
        add(f"{prefix}.attn_q.bias", [D], _det_mat(seed + 8, 1, D, 0.1))
        add(f"{prefix}.attn_k.bias", [KV_DIM], _det_mat(seed + 9, 1, KV_DIM, 0.1))
        add(f"{prefix}.attn_v.bias", [KV_DIM], _det_mat(seed + 10, 1, KV_DIM, 0.1))
        add(f"{prefix}.attn_output.weight", [D, D], _det_mat(seed + 4, D, D, 0.25))
        add(f"{prefix}.ffn_norm.weight", [D], [1.0 + 0.02 * math.sin(i) for i in range(D)])
        # GGUF dimensions are (row width, row count), matching the
        # repository's transformer tests: gate/up are [d, ffn], down is
        # [ffn, d].  Keeping this order matters when d != ffn.
        add(f"{prefix}.ffn_gate.weight", [D, D_FF], _det_mat(seed + 5, D_FF, D, 0.22))
        add(f"{prefix}.ffn_up.weight", [D, D_FF], _det_mat(seed + 6, D_FF, D, 0.22))
        add(f"{prefix}.ffn_down.weight", [D_FF, D], _det_mat(seed + 7, D, D_FF, 0.22))

    kv = b"".join([
        _gkv("general.architecture", 8, _gs("llama")),
        _gkv("general.alignment", 4, struct.pack("<I", 32)),
        _gkv("llama.block_count", 4, struct.pack("<I", N_LAYERS)),
        _gkv("llama.embedding_length", 4, struct.pack("<I", D)),
        _gkv("llama.feed_forward_length", 4, struct.pack("<I", D_FF)),
        _gkv("llama.attention.head_count", 4, struct.pack("<I", N_HEADS)),
        _gkv("llama.attention.head_count_kv", 4, struct.pack("<I", N_KV)),
        _gkv("llama.attention.layer_norm_rms_epsilon", 6, struct.pack("<f", EPS)),
        _gkv("tokenizer.ggml.bos_token_id", 4, struct.pack("<I", 0)),
        _gkv("tokenizer.ggml.eos_token_id", 4, struct.pack("<I", 1)),
        _gkv("tokenizer.ggml.tokens", 9, struct.pack("<IQ", 8, VOCAB) + b"".join(_gs(t) for t in tokens)),
        _gkv("tokenizer.ggml.merges", 9, struct.pack("<IQ", 8, len(merges)) + b"".join(_gs(m) for m in merges)),
    ])
    tensor_header = bytearray()
    tensor_blob = bytearray()
    for name, dims, raw in tensors:
        offset = len(tensor_blob)
        tensor_header.extend(_gs(name))
        tensor_header.extend(struct.pack("<I", len(dims)))
        for dim in dims:
            tensor_header.extend(struct.pack("<Q", dim))
        tensor_header.extend(struct.pack("<IQ", 0, offset))  # F32
        tensor_blob.extend(raw)
        tensor_blob.extend(b"\x00" * ((32 - len(tensor_blob) % 32) % 32))
    header = struct.pack("<IIQQ", 0x46554747, 3, len(tensors), 12) + kv + bytes(tensor_header)
    header += b"\x00" * ((32 - len(header) % 32) % 32)
    return header + bytes(tensor_blob)


# This is the pre-fast, decode-row-then-dot implementation, kept only as an
# oracle in a temporary benchmark codec.  It is not a second production codec.
REFERENCE_RANGE = '''fn jtq_matvec_range_fd(fd, base_off, first_row, rows, cols)
  if rows < 1
    return 0 - 40
  end
  if rows > 32768
    return 0 - 41
  end
  if first_row < 0
    return 0 - 42
  end
  if cols < 256
    return 0 - 43
  end
  if cols > 28672
    return 0 - 43
  end
  rc = jtq_read_header_at(fd, base_off)
  if rc != 0
    return rc
  end
  if jtq_meta[2] != cols
    return 0 - 43
  end
  if first_row > jtq_meta[1]
    return 0 - 44
  end
  if rows > jtq_meta[1] - first_row
    return 0 - 44
  end
  r = 0
  while r < rows
    rc = jtq_decode_row_fd(fd, base_off, first_row + r, cols)
    if rc != 0
      return rc
    end
    acc = 0.0
    i = 0
    while i < cols
      acc = acc + jtq_row_out[i] * jtq_mv_x[i]
      i = i + 1
    end
    jtq_mv_out[r] = acc
    r = r + 1
  end
  return rows
end
'''


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _runtime_source(jtq_path: Path) -> str:
    source = RUNTIME.read_text(encoding="utf-8")
    source = source.replace('include "joe.jy"', f'include "{JOE.as_posix()}"', 1)
    source = source.replace('include "jtq.jy"', f'include "{jtq_path.as_posix()}"', 1)
    # The probe has a 32-token vocabulary.  Store every logit, rather than
    # relying on top-K or a fixed target token as numerical evidence.
    anchor = "f32 ts_top_val[64]"
    if source.count(anchor) != 1:
        raise RuntimeError("lm-head declaration anchor changed")
    source = source.replace(anchor, anchor + f"\nf32 ts_all_logits[{VOCAB}]", 1)
    anchor = "      if v == target_id"
    if source.count(anchor) != 1:
        raise RuntimeError("lm-head logit anchor changed")
    return source.replace(anchor, "      ts_all_logits[v] = lv\n" + anchor, 1)


def _quality_driver(runtime: str, model: Path) -> str:
    return runtime + f'''
pl = str_put(ts_path, 0, "{model}")
rc = ts_open_gguf(pl)
print(rc)
if rc == 0
  ts_st[25] = 0
  ts_st[23] = 0
  ts_st[24] = 1
  tok = ts_forward_token(0, 0, 0 - 1)
  print(tok)
  v = 0
  while v < {VOCAB}
    print(f64_bits(ts_all_logits[v]))
    v = v + 1
  end
  tmp = ts_close()
end
'''


def _speed_driver(runtime: str, model: Path, tokens: int) -> str:
    return runtime + f'''
pl = str_put(ts_path, 0, "{model}")
rc = ts_open_gguf(pl)
print(rc)
if rc == 0
  ts_st[25] = 0
  ts_st[23] = 0
  ts_st[24] = 1
  t0 = clock_ns()
  tok = 0
  i = 0
  while i < {tokens}
    tok = ts_forward_token((i * 7) % {VOCAB}, i, 0 - 1)
    i = i + 1
  end
  t1 = clock_ns()
  print(t1 - t0)
  print(tok)
  tmp = ts_close()
end
'''


def _run(driver: Path, timeout: int = 1800) -> tuple[str, float, float]:
    before = resource.getrusage(resource.RUSAGE_CHILDREN)
    started = time.perf_counter()
    proc = subprocess.run([str(JY), str(driver)], capture_output=True, text=True, timeout=timeout)
    wall = time.perf_counter() - started
    after = resource.getrusage(resource.RUSAGE_CHILDREN)
    cpu = (after.ru_utime - before.ru_utime) + (after.ru_stime - before.ru_stime)
    if proc.returncode != 0:
        raise RuntimeError(f"Jytron failed ({proc.returncode}):\n{proc.stdout}\n{proc.stderr}\n{driver}")
    return proc.stdout, wall, cpu


def _quality(run: tuple[str, float, float]) -> dict:
    lines = run[0].strip().splitlines()
    if len(lines) != VOCAB + 2 or lines[0] != "0":
        raise RuntimeError(f"unexpected quality output: {run[0]}")
    token = int(lines[1])
    bits = [int(line) & 0xFFFFFFFFFFFFFFFF for line in lines[2:]]
    logits = [struct.unpack("<d", struct.pack("<Q", bit))[0] for bit in bits]
    return {"token": token, "logit_f64_bits": bits, "logits": logits, "wall_s": run[1], "cpu_s": run[2]}


def _bits_equal(a: dict, b: dict) -> bool:
    return a["token"] == b["token"] and a["logit_f64_bits"] == b["logit_f64_bits"]


def _logit_metrics(a: dict, b: dict) -> dict:
    differences = [abs(x - y) for x, y in zip(a["logits"], b["logits"])]
    return {
        "token_equal": a["token"] == b["token"],
        "all_logit_f64_bits_equal": a["logit_f64_bits"] == b["logit_f64_bits"],
        "max_abs_logit_diff": max(differences),
        "mean_abs_logit_diff": sum(differences) / len(differences),
    }


def main() -> None:
    global D, D_FF, VOCAB, N_LAYERS, N_HEADS, N_KV, HD, KV_DIM
    parser = argparse.ArgumentParser()
    parser.add_argument("--quality-only", action="store_true")
    parser.add_argument(
        "--old-head", action="store_true",
        help="use actual HEAD:lib/jtq.jy as the old inference reference",
    )
    parser.add_argument("--runs", type=int, default=2, help="interleaved timing pairs")
    parser.add_argument("--tokens", type=int, default=TOKENS)
    parser.add_argument("--d", type=int, default=D, help="embedding width")
    parser.add_argument("--d-ff", type=int, default=D_FF, help="feed-forward width")
    parser.add_argument("--vocab", type=int, default=VOCAB)
    parser.add_argument("--layers", type=int, default=N_LAYERS)
    parser.add_argument("--heads", type=int, default=N_HEADS)
    parser.add_argument("--kv-heads", type=int, default=N_KV)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    D, D_FF, VOCAB, N_LAYERS = args.d, args.d_ff, args.vocab, args.layers
    N_HEADS, N_KV = args.heads, args.kv_heads
    if args.runs < 1 or args.tokens < 1:
        raise SystemExit("--runs must be positive and --tokens must be positive")
    if D < 1 or D > 8192 or D_FF < 1 or D_FF > 28672:
        raise SystemExit("dimensions must be within the transformer scratch limits")
    if VOCAB < 8 or N_LAYERS < 1:
        raise SystemExit("vocab must be at least 8 and layers must be positive")
    if N_HEADS < 1 or D % N_HEADS != 0 or N_KV < 1 or N_KV > N_HEADS:
        raise SystemExit("head counts must divide the embedding width and kv-heads <= heads")
    HD = D // N_HEADS
    KV_DIM = N_KV * HD
    if KV_DIM > 2048 or args.tokens > VOCAB:
        raise SystemExit("kv dimension exceeds 2048 or tokens exceed vocab")

    with tempfile.TemporaryDirectory(prefix="jtq-kusursuz-") as temporary:
        work = Path(temporary)
        source_model = work / "source.gguf"
        converted_model = work / "jtq16.gguf"
        source_model.write_bytes(_build_gguf())
        conversion = subprocess.run([
            str(JY), str(CONVERTER), str(source_model), str(converted_model),
            "--preset", "16", "--yes", "--no-sqnr", "--quant-embd",
        ], capture_output=True, text=True, timeout=1800)
        if conversion.returncode != 0 or not converted_model.is_file():
            raise RuntimeError(f"JTQ1 conversion failed:\n{conversion.stdout}\n{conversion.stderr}")

        production_bytes = PRODUCTION_JTQ.read_bytes()
        production = production_bytes.decode("utf-8")
        marker = "fn jtq_matvec_range_fd(fd, base_off, first_row, rows, cols)\n"
        if production.count(marker) != 1:
            raise RuntimeError("production JTQ range wrapper anchor changed")
        old_head_bytes = None
        if args.old_head:
            old_head_bytes = subprocess.check_output(
                ["git", "show", "HEAD:lib/jtq.jy"], cwd=ROOT,
            )
            reference = old_head_bytes.decode("utf-8")
            reference_path = work / "jtq_old_head_benchmark.jy"
        else:
            reference = production[:production.index(marker)] + REFERENCE_RANGE
            reference_path = work / "jtq_reference_benchmark.jy"
        reference = reference.replace('include "jtq_policy.jy"', f'include "{POLICY.as_posix()}"', 1)
        reference_path.write_text(reference, encoding="utf-8")

        fast_runtime = _runtime_source(PRODUCTION_JTQ)
        reference_runtime = _runtime_source(reference_path)
        drivers = {
            "fast": (fast_runtime, PRODUCTION_JTQ),
            "reference": (reference_runtime, reference_path),
        }
        quality_runs = {}
        for name, (runtime, _) in drivers.items():
            driver = work / f"quality_{name}.jy"
            driver.write_text(_quality_driver(runtime, converted_model), encoding="utf-8")
            quality_runs[name] = _quality(_run(driver))
        quality = {
            "fast": quality_runs["fast"],
            "reference": quality_runs["reference"],
            "comparison": _logit_metrics(quality_runs["fast"], quality_runs["reference"]),
        }
        print(json.dumps(quality["comparison"], sort_keys=True))

        timings = []
        if not args.quality_only:
            for rep in range(args.runs):
                pair = {}
                order = ("fast", "reference") if rep % 2 == 0 else ("reference", "fast")
                for name in order:
                    runtime, _ = drivers[name]
                    driver = work / f"speed_{name}_{rep}.jy"
                    driver.write_text(_speed_driver(runtime, converted_model, args.tokens), encoding="utf-8")
                    stdout, wall, cpu = _run(driver)
                    lines = stdout.strip().splitlines()
                    if len(lines) < 3:
                        raise RuntimeError(f"unexpected speed output for {name}: {stdout}")
                    pair[name] = {
                        "wall_s": wall,
                        "cpu_s": cpu,
                        "internal_ns": int(lines[-2]),
                        "token_checksum": int(lines[-1]),
                    }
                if pair["fast"]["token_checksum"] != pair["reference"]["token_checksum"]:
                    raise RuntimeError(f"timing token checksum mismatch in rep {rep}: {pair}")
                timings.append({"rep": rep, "order": list(order), "variants": pair})
                print(json.dumps(timings[-1], sort_keys=True))

        scope = "synthetic JTQ1 reference/fast probe; not answer-quality, energy, thermal, or calibrated-performance evidence"
        sources = {
            "runtime_sha256": _sha(RUNTIME.read_bytes()),
            "production_jtq_sha256": _sha(production_bytes),
            "benchmark_reference_jtq_sha256": _sha(reference_path.read_bytes()),
        }
        reference_mode = "benchmark-reference"
        if old_head_bytes is not None:
            scope = "synthetic JTQ1 actual HEAD-old vs fixed inference probe; conversion shared and outside timed region; not answer-quality, energy, thermal, or calibrated-performance evidence"
            reference_mode = "old-head"
            sources["old_head_jtq_sha256"] = _sha(old_head_bytes)
            sources["old_head_reference_path_sha256"] = _sha(reference_path.read_bytes())
        result = {
            "scope": scope,
            "reference_mode": reference_mode,
            "model": {
                "d": D, "d_ff": D_FF, "vocab": VOCAB, "layers": N_LAYERS,
                "heads": N_HEADS, "kv_heads": N_KV, "head_dim": HD, "kv_dim": KV_DIM,
                "source_bytes": source_model.stat().st_size,
                "source_sha256": _sha(source_model.read_bytes()),
                "converted_bytes": converted_model.stat().st_size,
                "converted_sha256": _sha(converted_model.read_bytes()),
                "profile": 16,
            },
            "sources": sources,
            "converter": {"returncode": conversion.returncode, "stdout": conversion.stdout, "stderr": conversion.stderr},
            "quality": quality,
            "timings": timings,
        }
        if args.output:
            args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(json.dumps({"output": str(args.output) if args.output else None, "timing_pairs": len(timings)}, sort_keys=True))


if __name__ == "__main__":
    main()
