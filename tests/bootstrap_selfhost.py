#!/usr/bin/env python3
"""Reproducible fixed-point bootstrap check for selfhost/jytronc.jy.

Verifies:
  Stage 0 (native/jytronc) -> stage1.elf (standalone zero-libc ARM64 ELF64)
  Stage 1 (stage1.elf)     -> stage2.elf (under LinuxAArch64Emu)
  Stage 2 (stage2.elf)     -> stage3.elf (under LinuxAArch64Emu)
  Assert: stage2.elf == stage3.elf byte-for-byte (identical SHA-256)
  Verify: stage2.elf compiles and executes examples + systems/array tests.
"""

import argparse
import hashlib
import os
import struct
import subprocess
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "tests"))
import run_arm64_emu  # noqa: E402

JYC0 = os.path.join(REPO, "native", "jytronc")
JY0 = os.path.join(REPO, "native", "jytron")
SRC = os.path.join(REPO, "selfhost", "jytronc.jy")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def check_elf64_wx(path):
    data = open(path, "rb").read()
    assert data[:4] == b"\x7fELF", f"{path}: bad ELF magic"
    assert data[4] == 2 and data[5] == 1, f"{path}: not ELF64 LE"
    e_machine = struct.unpack_from("<H", data, 18)[0]
    assert e_machine == 183, f"{path}: not AArch64 (e_machine={e_machine})"
    e_phoff = struct.unpack_from("<Q", data, 32)[0]
    e_phentsize, e_phnum = struct.unpack_from("<HH", data, 54)
    has_rx = False
    has_data = False
    for i in range(e_phnum):
        off = e_phoff + i * e_phentsize
        p_type, p_flags = struct.unpack_from("<II", data, off)
        assert p_type == 1, f"{path}: unexpected program header type {p_type} (must be static PT_LOAD only)"
        # Strict W^X: never writable and executable simultaneously
        assert not ((p_flags & 2) and (p_flags & 1)), f"{path}: W+X segment forbidden (flags={p_flags})"
        if p_flags == 5:
            has_rx = True
        elif p_flags in (4, 6):
            has_data = True
    assert has_rx and has_data, f"{path}: expected RX plus R/RW PT_LOAD segments"
    return len(data)


def run_emu_compile(compiler_elf, src_path, out_path, workdir, max_steps):
    if os.path.exists(out_path):
        os.unlink(out_path)
    t0 = time.time()
    emu = run_arm64_emu.LinuxAArch64Emu(
        compiler_elf,
        argv=[compiler_elf, src_path, "-o", out_path],
        cwd=workdir,
        max_steps=max_steps,
    )
    rc = emu.run()
    dt = time.time() - t0
    out = bytes(emu.stdout).decode(errors="replace").strip()
    if rc != 0 or "error" in out.lower() or not os.path.exists(out_path):
        raise RuntimeError(f"compile failed rc={rc} steps={emu.steps:,} ({dt:.2f}s) stdout={out!r}")
    return rc, emu.steps, dt, out


def run_vm_selfhost_compile(src_path, out_path, workdir):
    """Run the Jytron self-hosted compiler with the native Jytron VM.

    This is an experimental bootstrap path: the compiler itself is Jytron
    source executed by Jytron, not the native C11 ``jytronc`` compiler.  The
    Python harness only starts the VM and checks its output artifact.
    """
    if os.path.exists(out_path):
        os.unlink(out_path)
    t0 = time.time()
    try:
        proc = subprocess.run(
            [JY0, SRC, src_path, "-o", out_path],
            cwd=workdir,
            capture_output=True,
            text=True,
            timeout=600,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"Jytron VM self-host compile timed out: {exc}") from exc
    dt = time.time() - t0
    out = proc.stdout.strip()
    if proc.returncode != 0 or "error" in out.lower() or not os.path.exists(out_path):
        raise RuntimeError(
            f"Jytron VM self-host compile failed rc={proc.returncode} "
            f"({dt:.2f}s) stdout={out!r} stderr={proc.stderr.strip()!r}"
        )
    return proc.returncode, dt, out


def verify_stage_compiler(compiler_elf, workdir):
    cases = [
        ("hello", open(os.path.join(REPO, "examples", "hello.jy")).read(), [], "Hello from Jytron 2.0!\n42\n"),
        ("functions", open(os.path.join(REPO, "examples", "functions.jy")).read(), [], "720\n123\n"),
        ("arrays", open(os.path.join(REPO, "examples", "arrays.jy")).read(), [], "100\n2.000000\n"),
        (
            "comments_bits",
            "# leading comment — utf8\nprint(0x100 | (0x0F << 4) ^ 0x33)\nprint(17 % 5)\nprint('A')\nprint('#')\nprint(-9 >> 1)\nprint(16 >> 2)\nprint(f64_bits(1.5))\n",
            [],
            "451\n2\n65\n35\n9223372036854775803\n4\n4609434218613702656\n",
        ),
        (
            "all_arrays",
            "array a[4]\nf32 f[4]\npack8 p8[16]\nint8 q[16]\nhalf h[4]\npack pk[32]\n"
            "a[0] = 11\nf[1] = 2.5\np8[0] = -77\nq[1] = -42\nh[2] = 12345\n"
            "pk[0] = -7\npk[16] = 6\n"
            "print(a[0])\nprint(f[1])\nprint(p8[0])\nprint(q[1])\nprint(h[2])\nprint(pk[0])\nprint(pk[16])\n",
            [],
            "11\n2.500000\n-77\n-42\n12345\n-7\n6\n",
        ),
        (
            "sys_io",
            'pack8 a[64]\npack8 b[64]\npack8 p[64]\n'
            'n = str_put(a, 0, "hello\\nworld")\n'
            'print(n)\nprint(str_eq(a, 0, 5, "hello"))\n'
            'buf_fill(b, 0, 8, 0x5A)\n'
            'buf_copy(b, a, 2, 0, 5)\n'
            'print(buf_eq(a, b, 0, 2, 5))\n'
            'print(argc())\n'
            'l1 = argv(p, 1)\n'
            'print(str_eq(p, 0, l1, "xyz"))\n'
            'print(write_file(p, a, l1, n))\n'
            'chmod_exec(p, l1)\n'
            'print(read_file(p, b, l1, 64))\n'
            'print(buf_eq(a, b, 0, 0, n))\n',
            ["xyz"],
            "11\n1\n1\n2\n1\n11\n11\n1\n",
        ),
    ]
    for name, src, argv, expected in cases:
        fin = os.path.join(workdir, f"t_{name}.jy")
        fout = os.path.join(workdir, f"t_{name}.elf")
        with open(fin, "w") as f:
            f.write(src)
        rc, steps, dt, out = run_emu_compile(compiler_elf, fin, fout, workdir, 20_000_000)
        sz = check_elf64_wx(fout)
        emu = run_arm64_emu.LinuxAArch64Emu(fout, argv=[fout] + argv, cwd=workdir, max_steps=20_000_000)
        r2 = emu.run()
        got = bytes(emu.stdout).decode()
        if r2 != 0 or got != expected:
            raise AssertionError(f"{name}: rc={r2} got={got!r} expected={expected!r}")
        print(f"  [PASS] {name}: {sz:,} B W^X static ELF64 ({steps:,} compile steps, {dt:.2f}s)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True, help="Output directory for stage artifacts")
    ap.add_argument("--phase", choices=["s1", "s2", "s3", "verify", "all"], default="all")
    ap.add_argument("--max-steps", type=int, default=800_000_000)
    ap.add_argument(
        "--vm-selfhost",
        action="store_true",
        help="Experimental: compile Stage 2 by running selfhost/jytronc.jy with native Jytron VM",
    )
    args = ap.parse_args()
    if args.vm_selfhost and args.phase == "s1":
        ap.error("--vm-selfhost does not build a Stage 1; use --phase s2, s3, verify, or all")

    os.makedirs(args.dir, exist_ok=True)
    s1 = os.path.join(args.dir, "stage1.elf")
    s2 = os.path.join(args.dir, "stage2.elf")
    s3 = os.path.join(args.dir, "stage3.elf")

    if args.phase in ("s1", "all") and not args.vm_selfhost:
        t0 = time.time()
        c0 = subprocess.run([JYC0, SRC, "-o", s1], capture_output=True, text=True)
        if c0.returncode != 0:
            raise RuntimeError(f"Stage 0 failed: {c0.stdout} {c0.stderr}")
        sz1 = check_elf64_wx(s1)
        print(f"[S0 -> S1] {sz1:,} B sha256={sha256_file(s1)} ({time.time()-t0:.2f}s)", flush=True)

    if args.phase in ("s2", "all"):
        if args.vm_selfhost:
            rc, dt, out = run_vm_selfhost_compile(SRC, s2, args.dir)
            sz2 = check_elf64_wx(s2)
            print(f"[VM Jytron -> S2] {sz2:,} B sha256={sha256_file(s2)} ({dt:.2f}s) out={out!r}", flush=True)
        else:
            rc, steps, dt, out = run_emu_compile(s1, SRC, s2, args.dir, args.max_steps)
            sz2 = check_elf64_wx(s2)
            print(f"[S1 -> S2] {sz2:,} B sha256={sha256_file(s2)} steps={steps:,} ({dt:.2f}s) out={out!r}", flush=True)

    if args.phase in ("s3", "all"):
        rc, steps, dt, out = run_emu_compile(s2, SRC, s3, args.dir, args.max_steps)
        sz3 = check_elf64_wx(s3)
        h2, h3 = sha256_file(s2), sha256_file(s3)
        print(f"[S2 -> S3] {sz3:,} B sha256={h3} steps={steps:,} ({dt:.2f}s) out={out!r}", flush=True)
        b2, b3 = open(s2, "rb").read(), open(s3, "rb").read()
        if b2 != b3:
            first = next((i for i, (x, y) in enumerate(zip(b2, b3)) if x != y), min(len(b2), len(b3)))
            raise AssertionError(f"FIXED-POINT MISMATCH: len(s2)={len(b2)} len(s3)={len(b3)} first_diff={first} sha2={h2} sha3={h3}")
        print(f"[FIXED-POINT] PASS: stage2.elf == stage3.elf ({len(b2):,} B, sha256={h2})", flush=True)

    if args.phase in ("verify", "all"):
        print("[VERIFY stage2.elf]", flush=True)
        verify_stage_compiler(s2, args.dir)
        print("[VERIFY] ALL PASSED", flush=True)


if __name__ == "__main__":
    main()
