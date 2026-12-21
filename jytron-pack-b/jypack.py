#!/usr/bin/env python3
"""Jytron single-file packager (`jypack.py`).

Modes:
  build-elf <src.jy> <out.elf> [--embed-all | --embed a,b]
      Compiles a Jytron program and embeds SHA-256 verified load() payloads into
      a separate PF_R (non-writable, non-executable) ELF64 segment (W^X intact).
      The resulting ARM64 binary runs standalone with zero external model files
      while still performing runtime ARM64 SHA-256 and reserved-code-15 checks.

  build-pkg <src.jy> <out.jypkg>
      Packs source + referenced load() assets into one integrity-checked archive
      (format: b"JYPK\\x01" + u32 manifest_len + JSON manifest + payload bytes).

  verify <pkg.jypkg>
      Verifies archive magic, manifest schema, asset sizes, and SHA-256 digests.

  inspect <file.jypkg|file.elf>
      Prints segment / manifest summary (including W^X verification for ELF64).
"""
from __future__ import annotations
import hashlib
import json
import os
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import jyasm as A
import jytron as J
import jyc2

MAGIC = b"JYPK\x01"


def parse_jy(src_path: Path):
    code, blocks, funcs = [], [], {}
    for no, line in enumerate(src_path.read_text(encoding="utf-8").splitlines(), 1):
        toks = J.lex(line)
        if not toks:
            continue
        try:
            J.Parser(toks, code, blocks, funcs).statement()
        except SyntaxError as exc:
            raise SystemExit(f"{src_path}:{no}: syntax error: {exc}")
    if blocks:
        raise SystemExit(f"{src_path}: unclosed block")
    return code, funcs


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def collect_loads(code, base_dir: Path):
    seen = {}
    for op, arg in code:
        if op != J.YUKLE:
            continue
        fn, hx, _names = arg
        if fn in seen:
            if seen[fn][0] != hx:
                raise ValueError(f"conflicting SHA-256 for load target '{fn}'")
            continue
        p = Path(fn)
        if not p.is_absolute():
            cand = (base_dir / p)
            if not cand.exists():
                cand = (ROOT / p)
            p = cand
        if not p.is_file():
            raise FileNotFoundError(f"load asset not found: {fn}")
        data = p.read_bytes()
        actual = sha256_hex(data)
        if actual != hx:
            raise ValueError(f"SHA-256 mismatch for '{fn}': expected {hx}, got {actual}")
        seen[fn] = (hx, data)
    return seen


def build_elf(src_path: Path, out_path: Path, embed_filter: set[str] | None):
    code, funcs = parse_jy(src_path)
    assets = collect_loads(code, src_path.parent)
    chosen = {}
    for fn, (hx, data) in assets.items():
        if embed_filter is None or fn in embed_filter:
            chosen[fn] = (hx, data)
    if not chosen:
        words = jyc2.compile_code(code, funcs)
        A.write_elf(words, str(out_path))
        return {"mode": "elf", "embedded": [], "elf_bytes": out_path.stat().st_size}

    # Build aligned rodata blob first.
    ro = bytearray()
    rel_map = {}
    for fn, (hx, data) in chosen.items():
        while len(ro) % 16:
            ro.append(0)
        rel_map[fn] = (len(ro), len(data))
        ro.extend(data)
    ro_bytes = bytes(ro)

    # First pass computes code size to know exact PF_R segment virtual address.
    # Because load_imm() uses movz + up to 3 movk depending on address bits, reserve
    # worst-case VA in pass 1 OR iterate until ro_va stabilizes (converges in <= 2 passes!).
    ro_va_guess = 0x400000 + 0x1000
    for _ in range(5):
        embed_map = {fn: (ro_va_guess + off, sz) for fn, (off, sz) in rel_map.items()}
        words = jyc2.compile_code(code, funcs, embed=embed_map)
        hdr = 64 + 2 * 56
        code_end = hdr + len(words) * 4
        actual_va = 0x400000 + ((code_end + 0xFFF) & ~0xFFF)
        if actual_va == ro_va_guess:
            break
        ro_va_guess = actual_va
    else:
        raise RuntimeError("failed to converge embedded rodata virtual address")

    final_va = A.write_elf_with_rodata(words, str(out_path), ro_bytes)
    assert final_va == ro_va_guess, (final_va, ro_va_guess)
    return {
        "mode": "elf-embedded",
        "ro_vaddr": hex(final_va),
        "ro_bytes": len(ro_bytes),
        "embedded": [{"name": fn, "bytes": len(d), "sha256": hx} for fn, (hx, d) in chosen.items()],
        "elf_bytes": out_path.stat().st_size,
        "elf_sha256": sha256_hex(out_path.read_bytes()),
    }


def build_pkg(src_path: Path, out_path: Path):
    code, _funcs = parse_jy(src_path)
    src_bytes = src_path.read_bytes()
    assets = collect_loads(code, src_path.parent)
    payload = bytearray()
    entries = []
    # Entry 0: main source
    entries.append({"name": src_path.name, "role": "source", "offset": 0, "size": len(src_bytes), "sha256": sha256_hex(src_bytes)})
    payload.extend(src_bytes)
    for fn, (hx, data) in assets.items():
        entries.append({"name": fn, "role": "asset", "offset": len(payload), "size": len(data), "sha256": hx})
        payload.extend(data)
    manifest = {
        "format": "jypkg-v1",
        "entry": src_path.name,
        "entries": entries,
        "payload_sha256": sha256_hex(bytes(payload)),
    }
    mbytes = json.dumps(manifest, sort_keys=True).encode("utf-8")
    out_path.write_bytes(MAGIC + struct.pack("<I", len(mbytes)) + mbytes + bytes(payload))
    return {"mode": "pkg", "pkg_bytes": out_path.stat().st_size, "entries": len(entries), "payload_sha256": manifest["payload_sha256"]}


def read_pkg(path: Path):
    raw = path.read_bytes()
    if raw[:5] != MAGIC:
        raise ValueError("invalid JYPK magic")
    mlen = struct.unpack_from("<I", raw, 5)[0]
    if 9 + mlen > len(raw):
        raise ValueError("truncated manifest")
    manifest = json.loads(raw[9:9 + mlen].decode("utf-8"))
    payload = raw[9 + mlen:]
    if sha256_hex(payload) != manifest["payload_sha256"]:
        raise ValueError("payload SHA-256 mismatch")
    for e in manifest["entries"]:
        off, sz = int(e["offset"]), int(e["size"])
        if off < 0 or sz < 0 or off + sz > len(payload):
            raise ValueError(f"entry out of range: {e['name']}")
        if sha256_hex(payload[off:off + sz]) != e["sha256"]:
            raise ValueError(f"entry SHA-256 mismatch: {e['name']}")
    return manifest, payload


def inspect_elf(path: Path):
    raw = path.read_bytes()
    if raw[:4] != b"\x7fELF" or raw[4] != 2 or raw[5] != 1:
        raise ValueError("not ELF64 little-endian")
    e_type, e_machine, e_version, e_entry, e_phoff, e_shoff, e_flags, e_ehsize, e_phentsize, e_phnum = struct.unpack_from("<HHIQQQIHHH", raw, 16)
    segs = []
    wx_ok = True
    for i in range(e_phnum):
        p_type, p_flags, p_offset, p_vaddr, p_paddr, p_filesz, p_memsz, p_align = struct.unpack_from("<IIQQQQQQ", raw, e_phoff + i * e_phentsize)
        is_wx = bool((p_flags & 2) and (p_flags & 1))
        if is_wx:
            wx_ok = False
        perms = ("R" if p_flags & 4 else "-") + ("W" if p_flags & 2 else "-") + ("X" if p_flags & 1 else "-")
        segs.append({"index": i, "type": p_type, "perms": perms, "offset": p_offset, "vaddr": hex(p_vaddr), "filesz": p_filesz, "memsz": p_memsz, "wx_violation": is_wx})
    return {"format": "elf64", "machine": e_machine, "entry": hex(e_entry), "size": len(raw), "wx_ok": wx_ok, "segments": segs}


def main():
    if len(sys.argv) < 3:
        print(__doc__)
        sys.exit(2)
    cmd = sys.argv[1]
    if cmd == "build-elf":
        src = Path(sys.argv[2])
        out = Path(sys.argv[3])
        ef = None
        if len(sys.argv) >= 5 and sys.argv[4] == "--embed" and len(sys.argv) >= 6:
            ef = set(sys.argv[5].split(","))
        info = build_elf(src, out, ef)
        print(json.dumps(info, indent=2))
    elif cmd == "build-pkg":
        info = build_pkg(Path(sys.argv[2]), Path(sys.argv[3]))
        print(json.dumps(info, indent=2))
    elif cmd == "verify":
        manifest, _payload = read_pkg(Path(sys.argv[2]))
        print(json.dumps({"ok": True, "entries": len(manifest["entries"]), "payload_sha256": manifest["payload_sha256"]}, indent=2))
    elif cmd == "inspect":
        p = Path(sys.argv[2])
        if p.read_bytes()[:4] == b"\x7fELF":
            print(json.dumps(inspect_elf(p), indent=2))
        else:
            manifest, _ = read_pkg(p)
            print(json.dumps(manifest, indent=2))
    else:
        raise SystemExit(f"unknown command: {cmd}")


if __name__ == "__main__":
    main()
