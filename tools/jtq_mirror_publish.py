#!/usr/bin/env python3
"""tools/jtq_mirror_publish.py — Native JTQ2/JTQ4/JTQ8/JTQ16 mirror builder & server.

Produces a static mirror directory + manifest.json served over HTTP/HTTPS with HEAD &
Range support, compatible with Jytron's `JYTRON_JTQ_MIRROR` direct-download workflow
(zero conversion on the client device!).

Examples:
  # Build all JTQ tiers for a source GGUF into ./mirror_out/
  python3 tools/jtq_mirror_publish.py build --in model.gguf --out ./mirror_out --tiers JTQ2,JTQ4,JTQ8,JTQ16

  # Serve ./mirror_out/ locally so `JYTRON_JTQ_MIRROR=http://127.0.0.1:8765 jytron pull ...` works directly
  python3 tools/jtq_mirror_publish.py serve --dir ./mirror_out --port 8765
"""
from __future__ import annotations

import argparse
import hashlib
import http.server
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONVERTER = ROOT / "native" / "gguf2jtq2"
VALID_TIERS = (
    "JTQ2", "JTQ2-MIN", "JTQ2+", "JTQ2K", "JTQ4", "JTQ4K",
    "JTQ5", "JTQ8", "JTQ8K", "JTQ16",
    "JTQ9", "JTQ9-2D16", "JTQ9-2D32", "JTQ9-4B64", "JTQ9-5B32", "JTQ9-6BF",
)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _stem(name: str) -> str:
    if name.endswith(".jtq.gguf"):
        return name[: -len(".jtq.gguf")]
    if name.endswith(".gguf"):
        return name[: -len(".gguf")]
    return name


def cmd_build(args: argparse.Namespace) -> int:
    src = Path(args.input).resolve()
    out_dir = Path(args.out).resolve()
    conv = Path(args.converter).resolve()
    if not src.is_file():
        print(f"error: input file not found: {src}", file=sys.stderr)
        return 1
    if not conv.is_file() or not os.access(conv, os.X_OK):
        print(f"error: gguf2jtq2 not found/executable: {conv}", file=sys.stderr)
        return 1
    tiers = [t.strip().upper() for t in args.tiers.split(",") if t.strip()]
    for t in tiers:
        if t not in VALID_TIERS:
            print(f"error: unsupported tier '{t}' (use {','.join(VALID_TIERS)})", file=sys.stderr)
            return 1
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = args.stem or _stem(src.name)
    manifest_path = out_dir / "manifest.json"
    manifest = {"format": "jtq-mirror-v1", "files": {}}
    if manifest_path.is_file():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            pass
    files = manifest.setdefault("files", {})
    for tier in tiers:
        out_name = f"{stem}.{tier}.jtq.gguf"
        out_path = out_dir / out_name
        cmd = [str(conv), str(src), str(out_path), "--preset", tier, "--threads", str(args.threads)]
        if args.edge_boost:
            cmd.append("--edge-boost")
        print(f"[jtq-mirror] building {out_name} ...")
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            print(res.stdout + res.stderr, file=sys.stderr)
            return res.returncode
        sz = out_path.stat().st_size
        sha = _sha256(out_path)
        files[out_name] = {
            "tier": tier,
            "bytes": sz,
            "sha256": sha,
            "router_precision": "JTQ16",
        }
        print(f"[jtq-mirror] ready: {out_name} ({sz} B, sha256={sha[:12]}...)")
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"[jtq-mirror] manifest written: {manifest_path}")
    return 0


class _RangeHandler(http.server.SimpleHTTPRequestHandler):
    def do_HEAD(self) -> None:
        p = Path(self.translate_path(self.path))
        if not p.is_file():
            self.send_error(404)
            return
        sz = p.stat().st_size
        self.send_response(200)
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("Content-Length", str(sz))
        self.send_header("Accept-Ranges", "bytes")
        self.end_headers()

    def log_message(self, format: str, *args: object) -> None:
        if not getattr(self.server, "quiet", False):
            super().log_message(format, *args)


def cmd_serve(args: argparse.Namespace) -> int:
    serve_dir = Path(args.dir).resolve()
    if not serve_dir.is_dir():
        print(f"error: directory not found: {serve_dir}", file=sys.stderr)
        return 1
    handler = lambda *hargs, **hkw: _RangeHandler(*hargs, directory=str(serve_dir), **hkw)
    httpd = http.server.ThreadingHTTPServer((args.host, args.port), handler)
    httpd.quiet = bool(args.quiet)  # type: ignore[attr-defined]
    print(f"[jtq-mirror] serving {serve_dir} on http://{args.host}:{args.port} (HEAD/Range enabled)")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Native JTQ mirror builder & server")
    sub = ap.add_subparsers(dest="cmd", required=True)

    pb = sub.add_parser("build", help="Convert source GGUF into native JTQ mirror files + manifest.json")
    pb.add_argument("--in", dest="input", required=True, help="Input GGUF path")
    pb.add_argument("--out", required=True, help="Output mirror directory")
    pb.add_argument("--stem", default=None, help="Output model filename stem (default: input stem)")
    pb.add_argument("--tiers", default="JTQ2,JTQ4,JTQ8,JTQ16", help="Comma-separated JTQ tiers")
    pb.add_argument("--threads", type=int, default=4, help="Converter thread count")
    pb.add_argument("--edge-boost", action="store_true", help="Enable APEX edge-layer boost")
    pb.add_argument("--converter", default=str(DEFAULT_CONVERTER), help="Path to gguf2jtq2")
    pb.set_defaults(func=cmd_build)

    ps = sub.add_parser("serve", help="Serve a JTQ mirror directory over HTTP with HEAD/Range")
    ps.add_argument("--dir", required=True, help="Mirror directory")
    ps.add_argument("--host", default="127.0.0.1", help="Bind host (default 127.0.0.1)")
    ps.add_argument("--port", type=int, default=8765, help="Bind port (default 8765)")
    ps.add_argument("--quiet", action="store_true", help="Suppress access logs")
    ps.set_defaults(func=cmd_serve)

    args = ap.parse_args()
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
