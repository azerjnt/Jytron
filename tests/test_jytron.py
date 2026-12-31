"""End-to-end test suite for Jytron 2.0 (VM + pure-C11 ARM64 AOT compiler)."""
from __future__ import annotations

import hashlib
import math
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from tests.jy_test_utils import transformer_stream_source

ROOT = Path(__file__).resolve().parent.parent
JY = shutil.which("jytron") or str(ROOT / "native" / "jytron")
JYC = shutil.which("jytronc") or str(ROOT / "native" / "jytronc")
EMU_DIR = ROOT / "jytron-pack-b" / "arac"

HAS_EMU = False
arm64_emu = None
if (EMU_DIR / "arm64_emu.py").is_file():
    sys.path.insert(0, str(EMU_DIR))
    import arm64_emu as _emu  # type: ignore

    arm64_emu = _emu
    HAS_EMU = True


def _run_vm(code: str, cwd: str) -> subprocess.CompletedProcess[str]:
    src = Path(cwd) / "prog.jy"
    src.write_text(code, encoding="utf-8")
    return subprocess.run([JY, str(src)], cwd=cwd, capture_output=True, text=True)


def _compile_aot(code: str, cwd: str, use_build_subcmd: bool = False) -> tuple[subprocess.CompletedProcess[str], Path]:
    src = Path(cwd) / "prog.jy"
    out = Path(cwd) / "prog.elf"
    src.write_text(code, encoding="utf-8")
    cmd = [JY, "build", str(src), "-o", str(out)] if use_build_subcmd else [JYC, str(src), "-o", str(out)]
    res = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    return res, out


def _run_aot_emu(out: Path, cwd: str, max_steps: int = 10_000_000) -> tuple[int, str]:
    assert HAS_EMU and arm64_emu is not None
    emu = arm64_emu.AArch64Emu(str(out), cwd=cwd, max_steps=max_steps)
    rc = emu.run()
    return rc, bytes(emu.stdout).decode("utf-8", errors="replace")


def _assert_lines_close(tc: unittest.TestCase, vm_lines: list[str], aot_lines: list[str], tol: float = 1e-4) -> None:
    tc.assertEqual(len(vm_lines), len(aot_lines), f"line count mismatch: VM={vm_lines} AOT={aot_lines}")
    for a, b in zip(vm_lines, aot_lines):
        if a == b:
            continue
        if "." in a or "." in b:
            tc.assertLessEqual(abs(float(a) - float(b)), tol, f"float mismatch: VM={a} AOT={b}")
        else:
            tc.fail(f"output mismatch: VM={a!r} AOT={b!r}")


class Jytron2Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not Path(JY).is_file():
            subprocess.run(["make", "-C", str(ROOT / "native")], check=True)

    def test_cli_and_english_repl(self) -> None:
        v = subprocess.run([JY, "--version"], capture_output=True, text=True)
        self.assertEqual(v.returncode, 0)
        self.assertIn("2.9.0", v.stdout)

        vc = subprocess.run([JYC, "--version"], capture_output=True, text=True)
        self.assertEqual(vc.returncode, 0)
        self.assertIn("jytronc 20.0.0", vc.stdout)
        self.assertIn("unified Jytron", vc.stdout)

        r = subprocess.run([JY], input="print(40 + 2)\nexit\n", capture_output=True, text=True)
        self.assertEqual(r.returncode, 0)
        self.assertEqual(r.stdout.strip(), "42")

        rq = subprocess.run([JY], input="print(7 * 6)\nquit\n", capture_output=True, text=True)
        self.assertEqual(rq.returncode, 0)
        self.assertEqual(rq.stdout.strip(), "42")

        bad = subprocess.run([JY], input="cik\n", capture_output=True, text=True)
        self.assertNotEqual(bad.stderr, "", "removed Turkish command 'cik' should error")

    def test_examples_and_build_subcommand(self) -> None:
        for name, expected in [
            ("hello.jy", ["Hello from Jytron 2.0!", "42"]),
            ("functions.jy", ["720", "123"]),
            ("arrays.jy", ["100", "2.0"]),
        ]:
            src = (ROOT / "examples" / name).read_text(encoding="utf-8")
            with tempfile.TemporaryDirectory() as d:
                vr = _run_vm(src, d)
                self.assertEqual(vr.returncode, 0, vr.stderr)
                _assert_lines_close(self, vr.stdout.strip().splitlines(), expected)
                cr, out = _compile_aot(src, d, use_build_subcmd=(name == "hello.jy"))
                self.assertEqual(cr.returncode, 0, cr.stderr)
                self.assertTrue(out.is_file() and out.read_bytes()[:4] == b"\x7fELF")
                if HAS_EMU:
                    rc, aout = _run_aot_emu(out, d)
                    self.assertEqual(rc, 0)
                    _assert_lines_close(self, vr.stdout.strip().splitlines(), aout.strip().splitlines())

    def test_arrays_recursion_and_negative_checks(self) -> None:
        code = """
base = 100
fn fact(n)
  if n <= 1
    return 1
  end
  return n * fact(n - 1)
end
fn sum9(a, b, c, d, e, f, g, h, i)
  return a + b + c + d + e + f + g + h + i
end
array a[4]
f32 f[4]
pack8 p8[16]
int8 q[16]
half h[4]
pack pk[32]
a[0] = 11
a[3] = -99
f[1] = 2.5
p8[0] = 77
q[1] = -42
h[2] = 12345
pk[0] = -7
pk[16] = 6
pk[31] = -3
print(fact(6))
print(sum9(1, 2, 3, 4, 5, 6, 7, 8, 9))
print(base + 23)
print(a[0])
print(a[3])
print(f[1])
print(p8[0])
print(q[1])
print(h[2])
print(pk[0])
print(pk[16])
print(pk[31])
"""
        with tempfile.TemporaryDirectory() as d:
            vr = _run_vm(code, d)
            self.assertEqual(vr.returncode, 0, vr.stderr)
            cr, out = _compile_aot(code, d)
            self.assertEqual(cr.returncode, 0, cr.stderr)
            if HAS_EMU:
                rc, aout = _run_aot_emu(out, d)
                self.assertEqual(rc, 0)
                _assert_lines_close(self, vr.stdout.strip().splitlines(), aout.strip().splitlines())

            for neg in ("array a[4]\nprint(a[4])\n", "print(10 / 0)\n"):
                self.assertEqual(_run_vm(neg, d).returncode, 2)
                ncr, nout = _compile_aot(neg, d)
                self.assertEqual(ncr.returncode, 0, ncr.stderr)
                if HAS_EMU:
                    self.assertEqual(_run_aot_emu(nout, d)[0], 2)

    def test_vector_builtins(self) -> None:
        code = "v1 = [1, 2, 3, 4]\nv2 = [10, 20, 30, 40]\nprint(sum(v1))\nprint(dot(v1, v2))\nprint(len(v1))\n"
        with tempfile.TemporaryDirectory() as d:
            vr = _run_vm(code, d)
            self.assertEqual(vr.returncode, 0, vr.stderr)
            self.assertEqual(vr.stdout.strip().splitlines(), ["10", "300", "4"])

    def test_binary_io_and_sha256_contract(self) -> None:
        data = bytes([(i * 37 + 13) & 255 for i in range(96)])
        sha = hashlib.sha256(data).hexdigest()
        bad_sha = ("0" if sha[0] != "0" else "1") + sha[1:]
        ml_data = bytes([i & 127 for i in range(48)])
        ml_sha = hashlib.sha256(ml_data).hexdigest()
        ml_bad = ("0" if ml_sha[0] != "0" else "1") + ml_sha[1:]

        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "blob.bin").write_bytes(data)
            (Path(d) / "short.bin").write_bytes(data[:10])
            (Path(d) / "ml.bin").write_bytes(ml_data)

            ok_code = f"""
pack8 buf[96]
pack8 hdr[16]
pack8 a[16]
pack8 b[32]
read_bin("blob.bin", buf, 96, 0)
print(u8_read(buf, 0))
print(u32_read(buf, 4))
print(u64_read(buf, 8))
u8_write(hdr, 0, 123)
u32_write(hdr, 4, 305419896)
u64_write(hdr, 8, 9876543210)
write_bin("out_hdr.bin", hdr, 16)
read_bin_sha("blob.bin", "{sha}", buf, 96, 0)
print(u8_read(buf, 95))
load("ml.bin", "{ml_sha}", a, b)
print(u8_read(a, 5))
print(u8_read(b, 7))
"""
            vr = _run_vm(ok_code, d)
            self.assertEqual(vr.returncode, 0, vr.stderr)
            self.assertEqual((Path(d) / "out_hdr.bin").read_bytes(), struct.pack("<B3xIQ", 123, 305419896, 9876543210))
            cr, out = _compile_aot(ok_code, d)
            self.assertEqual(cr.returncode, 0, cr.stderr)
            if HAS_EMU:
                rc, aout = _run_aot_emu(out, d)
                self.assertEqual(rc, 0)
                self.assertEqual(vr.stdout, aout)

            cases = [
                (f'pack8 b[96]\nread_bin_sha("missing.bin", "{sha}", b, 96, 0)\n', 4),
                (f'pack8 b[96]\nread_bin_sha("short.bin", "{sha}", b, 96, 0)\n', 5),
                (f'pack8 b[96]\nread_bin_sha("blob.bin", "{bad_sha}", b, 96, 0)\n', 6),
                (f'pack8 a[16]\npack8 b[32]\nload("ml.bin", "{ml_bad}", a, b)\n', 6),
            ]
            for prog, expected_rc in cases:
                self.assertEqual(_run_vm(prog, d).returncode, expected_rc)
                ccr, cout = _compile_aot(prog, d)
                self.assertEqual(ccr.returncode, 0, ccr.stderr)
                if HAS_EMU:
                    self.assertEqual(_run_aot_emu(cout, d)[0], expected_rc)

    def test_sha_hook_does_not_capture_user_function(self) -> None:
        code = """
pack8 sh_state_buf[32]
pack8 sh_block[64]
fn sha256_block()
  return 42
end
print(sha256_block())
"""
        with tempfile.TemporaryDirectory() as d:
            vr = _run_vm(code, d)
            self.assertEqual(vr.returncode, 0, vr.stderr)
            self.assertEqual(vr.stdout.strip(), "42")
            cr, out = _compile_aot(code, d)
            self.assertEqual(cr.returncode, 0, cr.stderr)
            if HAS_EMU:
                rc, aout = _run_aot_emu(out, d)
                self.assertEqual(rc, 0)
                self.assertEqual(aout.strip(), "42")

    def test_sha_hook_provenance_is_not_a_path_suffix(self) -> None:
        # A user program may have any directory name.  In particular, a nested
        # file ending in selfhost/sha256.jy must not acquire the internal
        # native-transform hook merely because of its path.
        with tempfile.TemporaryDirectory() as d:
            module = Path(d) / "selfhost" / "sha256.jy"
            module.parent.mkdir()
            module.write_text(
                """
pack8 sh_state_buf[32]
pack8 sh_block[64]
array sh_meta[3]
sh_meta[2] = 1
fn sha256_block()
  return 42
end
fn trigger()
  print(sha256_block())
end
""".lstrip(),
                encoding="utf-8",
            )
            code = 'include "selfhost/sha256.jy"\ntrigger()\n'
            vr = _run_vm(code, d)
            self.assertEqual(vr.returncode, 0, vr.stderr)
            self.assertEqual(vr.stdout.strip(), "42")
            cr, out = _compile_aot(code, d)
            self.assertEqual(cr.returncode, 0, cr.stderr)
            if HAS_EMU:
                rc, aout = _run_aot_emu(out, d)
                self.assertEqual(rc, 0)
                self.assertEqual(aout.strip(), "42")

    def test_sha_hook_invalid_count_uses_scalar_fallback(self) -> None:
        # The VM falls back when a marked call's runtime batch count exceeds
        # the declared buffer.  AOT must take the same ordinary-call path,
        # rather than rejecting the program or reading beyond sh_block.
        with tempfile.TemporaryDirectory() as d:
            module = Path(d) / "marked.jy"
            module.write_text(
                """# @jytron-native-sha256-block
pack8 sh_state_buf[32]
pack8 sh_block[64]
array sh_meta[3]
sh_meta[2] = 2
fn sha256_block()
  return 42
end
fn trigger()
  print(sha256_block())
end
""",
                encoding="utf-8",
            )
            code = 'include "marked.jy"\ntrigger()\n'
            vr = _run_vm(code, d)
            self.assertEqual(vr.returncode, 0, vr.stderr)
            self.assertEqual(vr.stdout.strip(), "42")
            cr, out = _compile_aot(code, d)
            self.assertEqual(cr.returncode, 0, cr.stderr)
            if HAS_EMU:
                rc, aout = _run_aot_emu(out, d)
                self.assertEqual(rc, 0)
                self.assertEqual(aout.strip(), "42")

    def test_sha_alias_fallback_without_contract_arrays(self) -> None:
        # The explicit alias must retain the user's scalar function when the
        # native contract is absent, rather than reporting the alias as missing.
        with tempfile.TemporaryDirectory() as d:
            module = Path(d) / "alias.jy"
            module.write_text(
                """fn sha256_block()
  return 42
end
fn trigger()
  print(sha256_block_native())
end
""",
                encoding="utf-8",
            )
            code = 'include "alias.jy"\ntrigger()\n'
            vr = _run_vm(code, d)
            self.assertEqual(vr.returncode, 0, vr.stderr)
            self.assertEqual(vr.stdout.strip(), "42")
            cr, out = _compile_aot(code, d)
            self.assertEqual(cr.returncode, 0, cr.stderr)
            if HAS_EMU:
                rc, aout = _run_aot_emu(out, d)
                self.assertEqual(rc, 0)
                self.assertEqual(aout.strip(), "42")

    def test_transformer_ops_parity(self) -> None:
        K, R = 64, 8
        wq = bytes([(((i * 29 + 7) % 101) - 50) & 0xFF for i in range(R * K)])
        ws = b"".join(struct.pack("<e", 0.01 * (r + 1)) for r in range(R))
        rw = b"".join(struct.pack("<f", 0.5 + 0.01 * i) for i in range(K))
        blob = wq + ws + rw
        cos = b"".join(struct.pack("<f", math.cos(0.1 * i)) for i in range(K))
        sin = b"".join(struct.pack("<f", math.sin(0.1 * i)) for i in range(K))

        for mod in (1, 0):
            code = f"""
quality("lossless")
pack8 w[{len(blob)}]
f32 x[{K}]
f32 h[{K}]
f32 y[{R}]
f32 u[{K}]
f32 kc[128]
f32 vc[128]
f32 att[8]
f32 cos[{K}]
f32 sin[{K}]
f32 xsc[8]
int8 xq[{K}]
array tidx[2]
f32 tval[2]
read_bin("tr.bin", w, {len(blob)}, 0)
read_bin("cos.bin", cos, {len(cos)}, 0)
read_bin("sin.bin", sin, {len(sin)}, 0)
embed8(w, x, 2, 0, 512, {K}, {mod})
rmsnorm(x, w, h, 0, 528, 0, {K})
quant8(h, xq, xsc, 0, {K}, 1)
lin8(w, xq, xsc, y, 0, 512, 0, {R}, {K}, 1, {mod})
print(y[0])
print(y[7])
rope(h, cos, sin, 0, 1, 2, 32)
kv_write(h, x, kc, vc, 0, 1, 2, {K})
gqa(h, kc, vc, x, att, 0, 1, 2, 2, 2, 32)
print(x[0])
print(x[63])
i = 0
while i < {K}
  u[i] = 0.25
  i = i + 1
end
silu_mul(x, u, {K})
softmax(x, h, {K})
add_f(h, u, {K})
print(h[0])
print(argmax_f(h, {K}))
topk_f(y, tidx, tval, {R}, 2)
print(tidx[0])
print(tidx[1])
print(tval[0])
rmsnorm_e(x, w, h, 0, 528, 0, {K}, 10)
print(h[0])
quality("fast")
quant8(h, xq, xsc, 0, {K}, 1)
lin8(w, xq, xsc, y, 0, 512, 0, {R}, {K}, 1, {mod})
print(y[0])
print(y[7])
print(argmax_f(y, {R}))
"""
            with tempfile.TemporaryDirectory() as d:
                (Path(d) / "tr.bin").write_bytes(blob)
                (Path(d) / "cos.bin").write_bytes(cos)
                (Path(d) / "sin.bin").write_bytes(sin)
                vr = _run_vm(code, d)
                self.assertEqual(vr.returncode, 0, vr.stderr)
                cr, out = _compile_aot(code, d)
                self.assertEqual(cr.returncode, 0, cr.stderr)
                if HAS_EMU:
                    rc, aout = _run_aot_emu(out, d)
                    self.assertEqual(rc, 0)
                    _assert_lines_close(self, vr.stdout.strip().splitlines(), aout.strip().splitlines(), tol=1e-4)

    def test_systems_sdot_pread_and_oversized_load(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            # 1. Oversized load() must exit with code 5 on BOTH VM and AOT.
            big = Path(d) / "big.bin"
            big.write_bytes(b"\x01" * 32)
            sha16 = hashlib.sha256(b"\x01" * 16).hexdigest()
            ov_code = f'pack8 w[16]\nload("{big}", "{sha16}", w)\nprint(1)\n'
            self.assertEqual(_run_vm(ov_code, d).returncode, 5)
            cr, ov_elf = _compile_aot(ov_code, d)
            self.assertEqual(cr.returncode, 0, cr.stderr)
            if HAS_EMU:
                rc_ov, _ = _run_aot_emu(ov_elf, d)
                self.assertEqual(rc_ov, 5)

            # 2. pack default 0x77, bits_f64, char literals, pread64, file_size, NEON SDOT & pthread dot_i8_mt.
            raw_a = bytes([((i * 19 + 5) % 251 - 125) & 0xFF for i in range(5003)])
            raw_b = bytes([((i * 7 + 101) % 251 - 125) & 0xFF for i in range(5003)])
            pa = Path(d) / "a.bin"
            pb = Path(d) / "b.bin"
            pa.write_bytes(raw_a)
            pb.write_bytes(raw_b)
            s8 = lambda x: x - 256 if x >= 128 else x
            exp_full = sum(s8(raw_a[i]) * s8(raw_b[i]) for i in range(5003))
            exp_sub = sum(s8(raw_a[17 + i]) * s8(raw_b[31 + i]) for i in range(1055))
            code = f"""
pack pk[32]
pack8 p[256]
pack8 a[6000]
pack8 b[6000]
print(pk[0])
print(pk[17])
print('#')
print('\\'')
print(-9 >> 1)
print(f64_bits(bits_f64(0x3FF8000000000000)))
pl = str_put(p, 0, "{pa}")
fa = file_open(p, pl)
print(file_size(fa))
print(file_read_at(a, fa, 0, 5003))
print(file_close(fa))
pl = str_put(p, 0, "{pb}")
fb = file_open(p, pl)
print(file_read_at(b, fb, 0, 5003))
print(file_close(fb))
print(dot_i8(a, b, 0, 0, 5003))
print(dot_i8(a, b, 17, 31, 1055))
print(dot_i8_mt(a, b, 0, 0, 5003, 4))
print(dot_i8(a, b, 6000, 6000, 0))
print(nproc() >= 1)
"""
            exp_lines = [
                "0", "0", "35", "39", "9223372036854775803", "4609434218613702656",
                "5003", "5003", "0", "5003", "0",
                str(exp_full), str(exp_sub), str(exp_full), "0", "1",
            ]
            vr = _run_vm(code, d)
            self.assertEqual(vr.returncode, 0, vr.stderr)
            self.assertEqual(vr.stdout.strip().splitlines(), exp_lines)
            cr2, elf2 = _compile_aot(code, d)
            self.assertEqual(cr2.returncode, 0, cr2.stderr)
            if HAS_EMU:
                # Use LinuxAArch64Emu (supports SYS_pread64=67, AND/EOR/ASRV/MSUB).
                sys.path.insert(0, str(ROOT / "tests"))
                import run_arm64_emu  # type: ignore

                emu = run_arm64_emu.LinuxAArch64Emu(str(elf2), argv=[str(elf2)], cwd=d, max_steps=20_000_000)
                rc2 = emu.run()
                self.assertEqual(rc2, 0)
                self.assertEqual(bytes(emu.stdout).decode().strip().splitlines(), exp_lines)

            # 3. Negative OOB check on dot_i8 (overflow-safe subtraction check).
            oob_code = """
pack8 a[16]
pack8 b[16]
print(dot_i8(a, b, 16, 0, 1))
"""
            self.assertEqual(_run_vm(oob_code, d).returncode, 2)
            cr3, elf3 = _compile_aot(oob_code, d)
            self.assertEqual(cr3.returncode, 0, cr3.stderr)
            if HAS_EMU:
                sys.path.insert(0, str(ROOT / "tests"))
                import run_arm64_emu  # type: ignore

                emu3 = run_arm64_emu.LinuxAArch64Emu(str(elf3), argv=[str(elf3)], cwd=d)
                self.assertEqual(emu3.run(), 2)

    def test_v21_jytronc_nproc_syscall(self) -> None:
        import struct
        with tempfile.TemporaryDirectory() as d:
            cr, elf = _compile_aot("print(nproc())\n", d)
            self.assertEqual(cr.returncode, 0, cr.stderr)
            blob = Path(elf).read_bytes()
            # ARM64 movz x8, #123 (SYS_sched_getaffinity)
            self.assertIn(struct.pack("<I", 0xD2800F68), blob)

    def test_transformer_bounds_validation(self) -> None:
        tr_libs = (
            (ROOT / "lib" / "sys_ram.jy").read_text()
            + "\n"
            + (ROOT / "lib" / "gguf_bpe.jy").read_text()
            + "\n"
            + (ROOT / "lib" / "transformer.jy").read_text()
        )
        src = (
            tr_libs
            + "\n"
            + "gg_meta[3] = 5\n"
            + "print(tr_forward_token(0, 0))\n"
            + "gg_meta[3] = 1\n"
            + "gg_meta[4] = 512\n"
            + "print(tr_forward_token(0, 0))\n"
            + "gg_meta[4] = 16\n"
            + "gg_meta[5] = 32\n"
            + "gg_meta[6] = 2\n"
            + "gg_meta[7] = 2\n"
            + "gg_meta[14] = 8\n"
            + "tr_cfg[0] = 64\n"
            + "print(tr_forward_token(0, 64))\n"
        )
        with tempfile.TemporaryDirectory() as d:
            r = _run_vm(src, d)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertEqual(r.stdout.strip().splitlines(), ["-1", "-1", "-1"])

    def test_w3_jytronc_exit_group_and_65k_sdot_mt(self) -> None:
        import struct
        src = (
            "pack8 a[65536]\n"
            "pack8 b[65536]\n"
            "i = 0\n"
            "while i < 65536\n"
            "  u8_write(a, i, 128)\n"
            "  u8_write(b, i, 128)\n"
            "  i = i + 1\n"
            "end\n"
            "print(dot_i8(a, b, 0, 0, 65536))\n"
            "print(dot_i8_mt(a, b, 0, 0, 65536, 4))\n"
        )
        with tempfile.TemporaryDirectory() as d:
            cr, elf = _compile_aot(src, d)
            self.assertEqual(cr.returncode, 0, cr.stderr)
            blob = Path(elf).read_bytes()
            # Process exits must use SYS_exit_group(94), never thread-only SYS_exit(93)
            self.assertNotIn(struct.pack("<I", 0xD2800BA8), blob)
            self.assertIn(struct.pack("<I", 0xD2800BC8), blob)
            if HAS_EMU:
                rc, out = _run_aot_emu(elf, d)
                self.assertEqual(rc, 0)
                exp = str(65536 * 128 * 128)
                self.assertEqual(out.strip().splitlines(), [exp, exp])

    def test_w4_pack_init_parity(self) -> None:
        # pack (4-bit offset-binary: raw 0x77 encodes logical 0) vs pack8 (raw 0x00)
        src = (
            "pack p[32]\n"
            "pack8 q[16]\n"
            "print(p[0])\n"
            "print(p[16])\n"
            "print(p[31])\n"
            "print(u8_read(q, 0))\n"
            "print(u8_read(q, 15))\n"
            'write_bin("p_raw.bin", p, 16)\n'
            'write_bin("q_raw.bin", q, 16)\n'
        )
        with tempfile.TemporaryDirectory() as d:
            vr = _run_vm(src, d)
            self.assertEqual(vr.returncode, 0, vr.stderr)
            self.assertEqual(vr.stdout.strip().splitlines(), ["0", "0", "0", "0", "0"])
            self.assertEqual((Path(d) / "p_raw.bin").read_bytes(), b"\x77" * 16)
            self.assertEqual((Path(d) / "q_raw.bin").read_bytes(), b"\x00" * 16)
            cr, elf = _compile_aot(src, d)
            self.assertEqual(cr.returncode, 0, cr.stderr)
            if HAS_EMU:
                rc, aout = _run_aot_emu(elf, d)
                self.assertEqual(rc, 0)
                self.assertEqual(aout.strip().splitlines(), ["0", "0", "0", "0", "0"])
                self.assertEqual((Path(d) / "p_raw.bin").read_bytes(), b"\x77" * 16)
                self.assertEqual((Path(d) / "q_raw.bin").read_bytes(), b"\x00" * 16)

    def test_w4_dot_i8_mt_rep_parity(self) -> None:
        src = (
            "pack8 a[5008]\n"
            "pack8 b[5008]\n"
            "u8_write(a, 0, 3)\n"
            "u8_write(b, 0, 7)\n"
            "u8_write(a, 5002, 5)\n"
            "u8_write(b, 5002, 11)\n"
            "print(dot_i8(a, b, 0, 0, 5003))\n"
            "print(dot_i8_mt_rep(a, b, 0, 0, 5003, 1, 17))\n"
            "print(dot_i8_mt_rep(a, b, 0, 0, 5003, 4, 17))\n"
            "print(dot_i8_mt_rep(a, b, 0, 0, 5003, 8, 17))\n"
            "print(dot_i8_mt_rep(a, b, 0, 0, 5003, 8, 0))\n"
        )
        with tempfile.TemporaryDirectory() as d:
            vr = _run_vm(src, d)
            self.assertEqual(vr.returncode, 0, vr.stderr)
            self.assertEqual(vr.stdout.strip().splitlines(), ["76", "1292", "1292", "1292", "0"])
            cr, elf = _compile_aot(src, d)
            self.assertEqual(cr.returncode, 0, cr.stderr)
            if HAS_EMU:
                rc, aout = _run_aot_emu(elf, d)
                self.assertEqual(rc, 0)
                self.assertEqual(aout.strip().splitlines(), ["76", "1292", "1292", "1292", "0"])

    def test_w4_stream_gguf_mixed_types(self) -> None:
        import math, struct
        def make_q8(vals):
            out = bytearray()
            for i in range(0, len(vals), 32):
                blk = vals[i:i+32]
                amax = max(abs(x) for x in blk)
                sc = struct.unpack("<e", struct.pack("<e", amax / 127.0 if amax > 0 else 0.0))[0]
                inv = (1.0 / sc) if sc != 0 else 0.0
                out += struct.pack("<e", sc)
                for x in blk:
                    out.append(max(-127, min(127, int(round(x * inv)))) & 0xFF)
            return bytes(out)
        def dq_q8(raw, n):
            res = []
            for i in range(n // 32):
                sc = struct.unpack_from("<e", raw, i * 34)[0]
                for j in range(32):
                    res.append(float(sc) * float(struct.unpack_from("<b", raw, i * 34 + 2 + j)[0]))
            return res
        def gs(s):
            b = s.encode("ascii")
            return struct.pack("<Q", len(b)) + b
        d_m, ffn = 32, 64
        emb = [[math.sin((r * 7 + c * 3) * 0.1) * 0.4 for c in range(d_m)] for r in range(2)]
        nrm = [0.9 + 0.01 * c for c in range(d_m)]
        gt = [[math.cos((r * 5 + c * 7) * 0.09) * 0.1 for c in range(d_m)] for r in range(ffn)]
        up = [[math.sin((r * 3 + c * 11) * 0.06) * 0.1 for c in range(d_m)] for r in range(ffn)]
        dn = [[math.cos((r * 9 + c * 5) * 0.08) * 0.08 for c in range(ffn)] for r in range(d_m)]
        emb_b = b"".join(struct.pack("<e", v) for row in emb for v in row)
        nrm_b = b"".join(struct.pack("<f", v) for v in nrm)
        gt_b = make_q8([v for row in gt for v in row])
        up_b = b"".join(struct.pack("<e", v) for row in up for v in row)
        dn_b = make_q8([v for row in dn for v in row])
        tens = [("token_embd.weight", [d_m, 2], 1, emb_b), ("blk.0.attn_norm.weight", [d_m], 0, nrm_b),
                ("blk.0.ffn_gate.weight", [d_m, ffn], 8, gt_b), ("blk.0.ffn_up.weight", [d_m, ffn], 1, up_b),
                ("blk.0.ffn_down.weight", [ffn, d_m], 8, dn_b)]
        kvs = [("general.alignment", 4, struct.pack("<I", 32)), ("llama.embedding_length", 4, struct.pack("<I", d_m)),
               ("llama.feed_forward_length", 4, struct.pack("<I", ffn)), ("llama.block_count", 4, struct.pack("<I", 1)),
               ("llama.attention.layer_norm_rms_epsilon", 6, struct.pack("<f", 1e-5)), ("pad.big", 8, gs("P" * 140000))]
        hdr = struct.pack("<IIQQ", 0x46554747, 3, len(tens), len(kvs))
        kv_b = b"".join(gs(k) + struct.pack("<I", vt) + vb for k, vt, vb in kvs)
        t_b, data = bytearray(), bytearray()
        for nm, dims, tt, tb in tens:
            while len(data) % 32: data.append(0)
            off = len(data); data += tb
            t_b += gs(nm) + struct.pack("<I", len(dims)) + b"".join(struct.pack("<Q", x) for x in dims) + struct.pack("<IQ", tt, off)
        pre = hdr + kv_b + bytes(t_b)
        full = pre + b"\x00" * ((32 - len(pre) % 32) % 32) + bytes(data)
        x = [struct.unpack("<e", struct.pack("<e", v))[0] for v in emb[1]]
        inv = 1.0 / math.sqrt(sum(v * v for v in x) / d_m + 1e-5)
        xb = [x[i] * inv * struct.unpack("<f", struct.pack("<f", nrm[i]))[0] for i in range(d_m)]
        gd, ud, dd = dq_q8(gt_b, ffn * d_m), [struct.unpack_from("<e", up_b, 2 * i)[0] for i in range(ffn * d_m)], dq_q8(dn_b, d_m * ffn)
        h = [(lambda g: g / (1.0 + math.exp(-g)))(sum(gd[r * d_m + c] * xb[c] for c in range(d_m))) * sum(ud[r * d_m + c] * xb[c] for c in range(d_m)) for r in range(ffn)]
        ref0 = sum(dd[c] * h[c] for c in range(ffn))
        with tempfile.TemporaryDirectory() as d:
            gp = os.path.join(d, "syn.gguf")
            Path(gp).write_bytes(full)
            pw = "\n".join(f"u8_write(ts_path, {i}, {ord(ch)})" for i, ch in enumerate(gp))
            src = transformer_stream_source(ROOT) + f"\n{pw}\nprint(ts_open_gguf({len(gp)}))\nprint(ts_load_embed(1, {d_m}))\nprint(ts_stream_ffn_layer(0, {d_m}, {ffn}, 0))\nprint(int(ts_out[0] * 1000000.0))\nprint(ts_close())\n"
            vr = _run_vm(src, d)
            self.assertEqual(vr.returncode, 0, vr.stderr)
            lines = [int(v) for v in vr.stdout.strip().splitlines()]
            self.assertEqual(lines[:3], [0, 0, 0])
            self.assertLess(abs(lines[3] / 1e6 - ref0), 1e-4)


if __name__ == "__main__":
    unittest.main()
