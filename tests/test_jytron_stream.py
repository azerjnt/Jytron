"""End-to-end verification suite for the Jytron v0.2.0 compiler (jytron/jytron_jyt.c).

Executes emitted zero-libc W^X AArch64 ELF64 binaries via LinuxAArch64Emu
(extended locally with ARM64 CSEL, stderr capture, and stdin_buf for @0/@in)
without modifying jytron-pack-b/.
"""
from __future__ import annotations

import hashlib
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
JYTRON_JYT = ROOT / "jytron" / "jytron-jyt"
JYTRON_JYT_ASAN = ROOT / "jytron" / "jytron-jyt-asan"
EXAMPLES = ROOT / "jytron" / "examples"

sys.path.insert(0, str(ROOT / "tests"))
import run_arm64_emu  # type: ignore


class JytronEmu(run_arm64_emu.LinuxAArch64Emu):
    def __init__(self, path: str, cwd: str | None = None, stdin_bytes: bytes = b""):
        self.stderr_buf = bytearray()
        self.stdin_rem = stdin_bytes
        super().__init__(path, argv=[path], cwd=cwd, max_steps=20_000_000)

    def _syscall(self) -> bool:
        nr = run_arm64_emu.arm64_emu.s64(self._gx(8))
        fd = run_arm64_emu.arm64_emu.s64(self._gx(0))
        if nr == 64 and fd == 2:  # write stderr
            buf, cnt = self._gx(1), self._gx(2)
            self.stderr_buf.extend(self.mem.read_bytes(buf, cnt))
            self._sx(0, cnt)
            return False
        if nr == 63 and fd == 0:  # read stdin (@0 / @in)
            buf, cnt = self._gx(1), self._gx(2)
            chunk = self.stdin_rem[:cnt]
            self.stdin_rem = self.stdin_rem[cnt:]
            if chunk:
                self.mem.write_bytes(buf, chunk)
            self._sx(0, len(chunk))
            return False
        return super()._syscall()

    def _exec(self, w: int, pc: int) -> None:
        # CSEL Xd, Xn, Xm, cond (0x9A800000)
        if (w & 0xFFE00C00) == 0x9A800000:
            rd, rn, rm = w & 0x1F, (w >> 5) & 0x1F, (w >> 16) & 0x1F
            cond = (w >> 12) & 0xF
            self._sx(rd, self._gx(rn) if self._cond(cond) else self._gx(rm))
            return
        super()._exec(w, pc)


def inspect_elf_wx_and_opcodes(elf_path: Path) -> tuple[bool, int, set[int]]:
    data = elf_path.read_bytes()
    assert data[:4] == b"\x7fELF"
    assert struct.unpack_from("<H", data, 18)[0] == 183  # EM_AARCH64
    e_phoff = struct.unpack_from("<Q", data, 32)[0]
    e_phentsize, e_phnum = struct.unpack_from("<HH", data, 54)
    has_wx_violation = False
    has_interp = False
    code_words: set[int] = set()
    for i in range(e_phnum):
        off = e_phoff + i * e_phentsize
        p_type, p_flags, p_offset, _v, _p, p_filesz, _m, _a = struct.unpack_from("<IIQQQQQQ", data, off)
        if p_type == 3:
            has_interp = True
        if p_type == 1 and (p_flags & 2) and (p_flags & 1):
            has_wx_violation = True
        if p_type == 1 and (p_flags & 1):
            hdr_sz = 64 + 56 * e_phnum
            code = data[hdr_sz:p_offset + p_filesz]
            for j in range(0, len(code) - (len(code) % 4), 4):
                code_words.add(struct.unpack_from("<I", code, j)[0])
    assert not has_interp, "ELF must not contain PT_INTERP (zero-libc)"
    return (not has_wx_violation), len(data), code_words


def pack_s4(vals: list[int]) -> bytes:
    assert len(vals) % 2 == 0
    return bytes((vals[i] & 0xF) | ((vals[i + 1] & 0xF) << 4) for i in range(0, len(vals), 2))


def ref_draw_scene_ppm() -> bytes:
    pixels = bytearray()
    for y in range(64):
        for x in range(64):
            dx, dy = x - 32, y - 30
            d = dx * dx + dy * dy - 324
            if d < 0:
                r, g, b = 255, 195, 55
            elif d == 0:
                r, g, b = 255, 248, 210
            else:
                r, g, b = 24 + x * 2, 30 + y * 2, 110 + y * 2
            pixels.extend((max(0, min(255, r)), max(0, min(255, g)), max(0, min(255, b))))
    return b"P6\n64 64\n255\n" + bytes(pixels)


def ref_game_tick() -> tuple[int, int]:
    px, py, vx, vy = 3, 5, 2, 1
    for _ in range(60):
        px += vx
        py += vy
        if px >= 10:
            vx = -vx
        if px <= 0:
            vx = -vx
        if py >= 8:
            vy = -vy
        if py <= 0:
            vy = -vy
    return px, py


class TestJytronV2(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not JYTRON_JYT.exists():
            subprocess.run(["make", "-C", str(ROOT / "jytron"), "all"], check=True)
        cls.compiler = JYTRON_JYT_ASAN if JYTRON_JYT_ASAN.exists() else JYTRON_JYT

    def _compile(self, src_text: str, extra: list[str] | None = None, cwd: str | None = None):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        src = Path(td.name) / "prog.ktp"
        elf = Path(td.name) / "prog.elf"
        src.write_text(src_text, encoding="utf-8")
        res = subprocess.run(
            [str(self.compiler), str(src), "-o", str(elf)] + (extra or []),
            capture_output=True, text=True, cwd=cwd or td.name,
        )
        return res, elf, Path(td.name)

    def _run_elf(self, elf: Path, cwd: str | None = None, stdin_bytes: bytes = b"") -> tuple[int, str, str]:
        emu = JytronEmu(str(elf), cwd=cwd or str(elf.parent), stdin_bytes=stdin_bytes)
        rc = emu.run()
        return rc, bytes(emu.stdout).decode("utf-8"), bytes(emu.stderr_buf).decode("utf-8")

    def test_v01_examples_and_seal_zero_overhead(self) -> None:
        w = [7, -3, 0, 2, -1, 4, 0, -7, 1, 2, -3, 4, -5, 6, -7, 0]
        x = [1, 2, 3, -4, 5, -6, 7, -1, 2, -2, 3, -3, 4, -4, 5, -5]
        exp_dot = sum(a * b for a, b in zip(w, x))
        cases = [
            ("hello.ktp", "hello world\n"),
            ("hello_sealed.ktp", "hello world\n"),
            ("pole.ktp", "pozitif\n1\n"),
            ("dot_s4.ktp", f"{exp_dot}\nzit\n"),
            ("fact.ktp", "720\n479001600\n"),
            ("loop_sum.ktp", "5050\n"),
            ("game_tick.ktp", f"{ref_game_tick()[0]}\n{ref_game_tick()[1]}\n"),
        ]
        digests = {}
        for fname, exp_out in cases:
            with self.subTest(example=fname):
                with tempfile.TemporaryDirectory() as td:
                    elf = Path(td) / "out.elf"
                    res = subprocess.run(
                        [str(self.compiler), str(EXAMPLES / fname), "-o", str(elf), "--seal", "--report"],
                        capture_output=True, text=True,
                    )
                    self.assertEqual(res.returncode, 0, msg=res.stderr)
                    wx_ok, size, _ = inspect_elf_wx_and_opcodes(elf)
                    self.assertTrue(wx_ok)
                    self.assertLess(size, 8192)
                    digests[fname] = hashlib.sha256(elf.read_bytes()).hexdigest()
                    rc, out, err = self._run_elf(elf)
                    self.assertEqual((rc, out, err), (0, exp_out, ""))
        self.assertEqual(digests["hello.ktp"], digests["hello_sealed.ktp"])

    def test_draw_scene_ppm_exact_pixels(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            elf = Path(td) / "draw.elf"
            res = subprocess.run(
                [str(self.compiler), str(EXAMPLES / "draw_scene.ktp"), "-o", str(elf), "--allow-out-file", "--report"],
                capture_output=True, text=True,
            )
            self.assertEqual(res.returncode, 0, msg=res.stderr)
            self.assertIn("canvas=1", res.stderr)
            self.assertIn("loops=2", res.stderr)
            wx_ok, _, _ = inspect_elf_wx_and_opcodes(elf)
            self.assertTrue(wx_ok)
            rc, out, _ = self._run_elf(elf, cwd=td)
            self.assertEqual((rc, out), (0, ""))
            got_ppm = (Path(td) / "scene.ppm").read_bytes()
            self.assertEqual(got_ppm, ref_draw_scene_ppm())

    def test_stdin_channel_in(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            elf = Path(td) / "stdin.elf"
            res = subprocess.run(
                [str(self.compiler), str(EXAMPLES / "stdin_pole.ktp"), "-o", str(elf)],
                capture_output=True, text=True,
            )
            self.assertEqual(res.returncode, 0, msg=res.stderr)
            for raw, exp_rc, exp_out in [
                (b"+42\n", 0, "pozitif\n"),
                (b"  0\n", 0, "notr\n"),
                (b"-17\n", 0, "negatif\n"),
                (b"\n", 9, ""),
                (b"abc\n", 9, ""),
            ]:
                with self.subTest(stdin=raw):
                    rc, out, _ = self._run_elf(elf, stdin_bytes=raw)
                    self.assertEqual((rc, out), (exp_rc, exp_out))

    def test_dot_s4_runtime_neon_sdot_and_csel(self) -> None:
        w = [7, -7, 3, -2, 1]
        x = [-1, -7, 4, 5, -6]
        exp = sum(a * b for a, b in zip(w, x))
        src = f"w: s4[5] = {w}\nx: s4[5] = {x}\nw * x -> sum -> @out\n"
        res, elf, _ = self._compile(src, extra=["--no-fold", "--report"])
        self.assertEqual(res.returncode, 0, msg=res.stderr)
        self.assertIn("sdot=1", res.stderr)
        _, _, opcodes = inspect_elf_wx_and_opcodes(elf)
        self.assertTrue(any((op & 0xFFE0FC00) == 0x4E809400 for op in opcodes))
        self.assertEqual(self._run_elf(elf)[:2], (0, f"{exp}\n"))

        src_c = "s: s4 = -5\nk = s ?\n  + : 1\n  0 : 0\n  - : -1\nk -> @1\n"
        res_c, elf_c, _ = self._compile(src_c, extra=["--no-fold", "--report"])
        self.assertEqual(res_c.returncode, 0, msg=res_c.stderr)
        self.assertIn("csel=2", res_c.stderr)
        _, _, opcodes_c = inspect_elf_wx_and_opcodes(elf_c)
        self.assertTrue(any((op & 0xFFE00C00) == 0x9A800000 for op in opcodes_c))
        self.assertEqual(self._run_elf(elf_c)[:2], (0, "-1\n"))

    def test_runtime_sha256_all_padding_boundaries_and_tamper_and_neg8(self) -> None:
        w = [7, -3, 0, 2, -1, 4, 0, -7, 1, 2, -3, 4, -5, 6, -7, 0]
        x = [1, 2, 3, -4, 5, -6, 7, -1, 2, -2, 3, -3, 4, -4, 5, -5]
        base = pack_s4(w) + pack_s4(x)
        exp = sum(a * b for a, b in zip(w, x))

        # Test 16B (<56), 56B (datalen==56 -> 2nd pad block!), 130B (multi-block streaming)
        for extra_len in (0, 40, 114):
            blob = base + bytes((i * 37) & 0xFF for i in range(extra_len))
            digest = hashlib.sha256(blob).hexdigest()
            with self.subTest(file_bytes=len(blob)):
                with tempfile.TemporaryDirectory() as td:
                    vpath = Path(td) / "vec.bin"
                    vpath.write_bytes(blob)
                    src = (
                        f'[cap: file("{vpath}", sha256:"{digest}"), @1 32B]\n'
                        "w: s4[16] <- file[0..8]\n"
                        "x: s4[16] <- file[8..16]\n"
                        "(w * x) -> sum -> @1\n"
                    )
                    res, elf, _ = self._compile(src, extra=["--allow-file", "--report"], cwd=td)
                    self.assertEqual(res.returncode, 0, msg=res.stderr)
                    self.assertIn("rt_sha256=yes", res.stderr)
                    self.assertEqual(self._run_elf(elf, cwd=td)[:2], (0, f"{exp}\n"))

                    # Tamper AFTER compiling -> runtime exit code 7!
                    vpath.write_bytes(blob[:-1] + bytes([blob[-1] ^ 1]))
                    rc_tamper, out_tamper, _ = self._run_elf(elf, cwd=td)
                    self.assertEqual((rc_tamper, out_tamper), (7, ""))

        # Valid SHA-256 with forbidden s4 nibble 0x8 (-8) -> runtime exit code 6!
        bad_w = list(w)
        bad_w[5] = -8
        bad_blob = pack_s4(bad_w) + pack_s4(x)
        bad_digest = hashlib.sha256(bad_blob).hexdigest()
        with tempfile.TemporaryDirectory() as td:
            vpath = Path(td) / "bad.bin"
            vpath.write_bytes(bad_blob)
            src = (
                f'[cap: file("{vpath}", sha256:"{bad_digest}"), @1 32B]\n'
                "w: s4[16] <- file[0..8]\n"
                "x: s4[16] <- file[8..16]\n"
                "(w * x) -> sum -> @1\n"
            )
            res, elf, _ = self._compile(src, extra=["--allow-file"], cwd=td)
            self.assertEqual(res.returncode, 0, msg=res.stderr)
            self.assertEqual(self._run_elf(elf, cwd=td)[0], 6)

    def test_negative_security_and_syntax_rejections(self) -> None:
        bad_cases = [
            ("print_rejected", 'print("hello world")\n', "not jytron (.jyt) syntax"),
            ("if_else_rejected", "if 1\n", "not jytron (.jyt) syntax"),
            ("s4_neg8_scalar", "a: s4 = -8\n", "-7..+7"),
            ("s4_pos8_scalar", "a: s4 = +8\n", "-7..+7"),
            ("s4_neg8_vec", "w: s4[2] = [1, -8]\n", "-7..+7"),
            ("missing_pole", 's: s4 = 1\ns ?\n  + : "p" -> @1\n  0 : _\n', "expected pole arm"),
            ("duplicate_pole", 's: s4 = 1\ns ?\n  + : "a" -> @1\n  + : "b" -> @1\n  0 : _\n', "duplicate pole"),
            ("partial_pole_plus7", 's: s4 = 7\ns ?\n  +7 : "hi" -> @1\n  0 : _\n  -7 : "lo" -> @1\n', "non-exhaustive"),
            ("cap_out1_exceeded", '[cap: @1 5B]\n"hello world\\n" -> @1\n', "cap violation"),
            ("cap_ops_exceeded", '[cap: ops 3]\n"hello world\\n" -> @1\n', "cap violation"),
            ("cap_net_denied", '[cap: net]\n"hi" -> @1\n', "denied by default"),
            ("cap_exec_denied", '[cap: exec]\n"hi" -> @1\n', "denied"),
            ("file_without_cap", "w: s4[2] <- file[0..1]\n", "denied"),
            ("out_file_without_cap", 'img: canvas[4, 4]\nimg -> @file("x.ppm")\n', "denied"),
            ("out_file_mismatch", '[cap: out_file("a.ppm")]\nimg: canvas[4, 4]\nimg -> @file("b.ppm")\n', "denied"),
            ("mutate_immutable_state", "x = 1\n2 -> x\n", "immutable"),
            ("rule_arg_out_of_range", "rule f(n: 0..5) -> i64\n  n + 1\nf(6) -> @1\n", "out of range"),
            ("unbounded_recursion", "rule bad(n: i64) -> i64\n  bad(n - 1)\nbad(1) -> @1\n", "bounded range"),
            ("div_by_zero", "a = 10 / 0\na -> @1\n", "division by zero"),
            ("vec_len_mismatch", "w: s4[2] = [1, 2]\nx: s4[3] = [1, 2, 3]\n(w * x) -> sum -> @1\n", "length mismatch"),
            ("immutable_rebind", "a = 1\na = 2\n", "already defined"),
            ("undefined_var", "nope -> @1\n", "undefined"),
        ]
        for name, src, needle in bad_cases:
            with self.subTest(case=name):
                res, _, _ = self._compile(src)
                self.assertNotEqual(res.returncode, 0, msg=f"{name} unexpectedly succeeded")
                self.assertIn(needle.lower(), res.stderr.lower(), msg=f"{name}: stderr={res.stderr!r}")

    def test_int64_min_and_arithmetic_no_fold(self) -> None:
        src = (
            "a: i64 = -9223372036854775808\n"
            "a -> @1\n"
            "b = (10 + 32) * 2 - 4\n"
            "b -> @1\n"
            "c = -99 / 3\n"
            "c -> @1\n"
        )
        res, elf, _ = self._compile(src, extra=["--no-fold"])
        self.assertEqual(res.returncode, 0, msg=res.stderr)
        self.assertEqual(self._run_elf(elf)[:2], (0, "-9223372036854775808\n80\n-33\n"))

    def test_v20_opt_report_all_targets_and_x64_full_stack(self) -> None:
        import json, os, shutil, struct, urllib.error, urllib.request, zlib

        ex = ROOT / "jytron" / "examples"
        jytron_jyt = str(ROOT / "jytron" / "jytron-jyt")

        with tempfile.TemporaryDirectory() as td:
            # 1) All 5 targets report identical AST optimizer counters
            for tgt, mode in (
                ("aarch64", "stack"),
                ("x86_64", "stack"),
                ("wasm32", "linear"),
                ("web", "linear"),
                ("wgsl", "gpu"),
            ):
                r = subprocess.run(
                    [jytron_jyt, str(ex / "v2_math.ktp"), "-o", os.path.join(td, f"m_{tgt}"), "--target", tgt, "--report"],
                    capture_output=True, text=True,
                )
                self.assertEqual(r.returncode, 0, msg=f"{tgt}: {r.stderr}")
                self.assertIn(f"jytron-jyt opt: folded=8 algebra=2 strength=1 dead_arms=1 arena_mode={mode} pool_min=65536", r.stderr)

            # 2) x86_64 v2_math (folded and --no-fold), v2_frames, v2_stream_pread, stdin_pole
            for extra in ([], ["--no-fold"]):
                out = os.path.join(td, "v2_math")
                cr = subprocess.run([jytron_jyt, str(ex / "v2_math.ktp"), "-o", out, "--target", "x86_64", *extra], capture_output=True, text=True)
                self.assertEqual(cr.returncode, 0, msg=cr.stderr)
                rr = subprocess.run([out], capture_output=True, text=True, timeout=10)
                self.assertEqual(rr.returncode, 0)
                for needle in ("sin(pi/2)=1.0000", "cos(0)=1.0000", "sqrt(2)=1.4142", "sin(10)=-0.5440", "cos(10)=-0.8391", "dead=99"):
                    self.assertIn(needle, rr.stdout)

            out_f = os.path.join(td, "v2_frames")
            self.assertEqual(subprocess.run([jytron_jyt, str(ex / "v2_frames.ktp"), "-o", out_f, "--target", "x86_64"], capture_output=True).returncode, 0)
            rf = subprocess.run([out_f], capture_output=True, text=True, timeout=10)
            self.assertEqual(rf.returncode, 0)
            for needle in ("len=7", "f1=77", "f2_zero=0", "clock_ok=1"):
                self.assertIn(needle, rf.stdout)

            sdata = bytearray(100032)
            for i in range(16):
                sdata[100000 + i] = 0xA0 + i
            Path(td, "v2_stream.bin").write_bytes(sdata)
            shutil.copy(ex / "v2_stream_pread.ktp", Path(td, "v2_stream_pread.ktp"))
            out_sp = os.path.join(td, "v2_stream_pread")
            cr = subprocess.run([jytron_jyt, os.path.join(td, "v2_stream_pread.ktp"), "-o", out_sp, "--target", "x86_64", "--allow-file"], cwd=td, capture_output=True, text=True)
            self.assertEqual(cr.returncode, 0, msg=cr.stderr)
            rsp = subprocess.run([out_sp], cwd=td, capture_output=True, text=True, timeout=10)
            self.assertEqual((rsp.returncode, "b0=160" in rsp.stdout, "b15=175" in rsp.stdout), (0, True, True))

            out_spole = os.path.join(td, "stdin_pole")
            self.assertEqual(subprocess.run([jytron_jyt, str(ex / "stdin_pole.ktp"), "-o", out_spole, "--target", "x86_64"], capture_output=True).returncode, 0)
            for inp, exp_rc, exp_out in (("3\n", 0, "pozitif\n"), ("0\n", 0, "notr\n"), ("-7\n", 0, "negatif\n"), ("", 9, ""), ("abc\n", 9, "")):
                rp = subprocess.run([out_spole], input=inp, capture_output=True, text=True, timeout=5)
                self.assertEqual((rp.returncode, rp.stdout), (exp_rc, exp_out))

            # 3) Bit-exact PNG parity hashes matching real ARM64 phone output
            def check_png(path: str, exp_wh: tuple[int, int], exp_sha16: str) -> None:
                raw = Path(path).read_bytes()
                self.assertEqual(raw[:8], b"\x89PNG\r\n\x1a\n")
                pos, idat, w, h = 8, b"", 0, 0
                while pos < len(raw):
                    ln = struct.unpack(">I", raw[pos:pos + 4])[0]
                    typ = raw[pos + 4:pos + 8]
                    dat = raw[pos + 8:pos + 8 + ln]
                    crc = struct.unpack(">I", raw[pos + 8 + ln:pos + 12 + ln])[0]
                    self.assertEqual(crc, zlib.crc32(typ + dat) & 0xFFFFFFFF)
                    if typ == b"IHDR":
                        w, h = struct.unpack(">II", dat[:8])
                    elif typ == b"IDAT":
                        idat += dat
                    pos += 12 + ln
                self.assertEqual((w, h), exp_wh)
                self.assertEqual(len(zlib.decompress(idat)), h * (1 + 3 * w))
                self.assertEqual(hashlib.sha256(raw).hexdigest()[:16], exp_sha16)

            for nm, pf, wh, sha16 in (
                ("png_scene", "v1_scene.png", (64, 64), "577f75cfd9fe73d2"),
                ("v2_gfx_hud", "v2_hud.png", (128, 64), "bf36764e6bb21896"),
                ("v2_big_canvas", "v2_big.png", (512, 512), "9c4d8614bafca448"),
            ):
                exe = os.path.join(td, nm)
                cr = subprocess.run([jytron_jyt, str(ex / f"{nm}.ktp"), "-o", exe, "--target", "x86_64", "--allow-out-file"], cwd=td, capture_output=True, text=True)
                self.assertEqual(cr.returncode, 0, msg=cr.stderr)
                rr = subprocess.run([exe], cwd=td, capture_output=True, text=True, timeout=20)
                self.assertEqual(rr.returncode, 0, msg=rr.stderr)
                check_png(os.path.join(td, pf), wh, sha16)

            # 4) x86_64 AVX2/pool matvec exactness
            n = 262144
            elems = [((i * 5 + 3) % 15) - 7 for i in range(n)]
            packed = bytes((elems[i] & 0xF) | ((elems[i + 1] & 0xF) << 4) for i in range(0, n, 2))
            Path(td, "v2_bigvec.s4").write_bytes(packed)
            shutil.copy(ex / "v2_avx2_pool.ktp", Path(td, "v2_avx2_pool.ktp"))
            out_av = os.path.join(td, "v2_avx2_pool")
            cr = subprocess.run([jytron_jyt, os.path.join(td, "v2_avx2_pool.ktp"), "-o", out_av, "--target", "x86_64", "--allow-file"], cwd=td, capture_output=True, text=True)
            self.assertEqual(cr.returncode, 0, msg=cr.stderr)
            rav = subprocess.run([out_av], cwd=td, capture_output=True, text=True, timeout=20)
            self.assertEqual(rav.returncode, 0)
            self.assertIn(f"acc={sum(x * x for x in elems) * 1000}", rav.stdout)

            # 5) Live loopback HTTP/1.1 server + client
            for nm in ("v2_http_app", "v2_http_client"):
                cr = subprocess.run([jytron_jyt, str(ex / f"{nm}.ktp"), "-o", os.path.join(td, nm), "--target", "x86_64", "--allow-net"], cwd=td, capture_output=True, text=True)
                self.assertEqual(cr.returncode, 0, msg=cr.stderr)
            srv = subprocess.Popen([os.path.join(td, "v2_http_app")], cwd=td, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            try:
                srv.stdout.readline()
                cli = subprocess.run([os.path.join(td, "v2_http_client")], cwd=td, capture_output=True, text=True, timeout=5)
                self.assertEqual(cli.returncode, 0)
                self.assertIn("b0=74\nb1=121\nb2=116\nb3=114\nb4=111\n", cli.stdout)
                with urllib.request.urlopen("http://127.0.0.1:18082/api/info?a=1", timeout=5) as u:
                    self.assertEqual(json.loads(u.read().decode()), {"lang": "jytron", "ver": "2.0"})
                    self.assertEqual(u.headers.get("X-Content-Type-Options"), "nosniff")
                with urllib.request.urlopen("http://127.0.0.1:18082/api/esc", timeout=5) as u:
                    self.assertIn('\\"quoted\\"', u.read().decode())
                req = urllib.request.Request("http://127.0.0.1:18082/echo", method="POST", data=b"x")
                with urllib.request.urlopen(req, timeout=5) as u:
                    self.assertIn("POST_RECEIVED", u.read().decode())
                with self.assertRaises(urllib.error.HTTPError) as ctx:
                    urllib.request.urlopen("http://127.0.0.1:18082/nope", timeout=5)
                self.assertEqual(ctx.exception.code, 404)
                srv.wait(timeout=5)
                self.assertEqual(srv.returncode, 0)
            finally:
                if srv.poll() is None:
                    srv.kill()
                    srv.wait(timeout=5)
                if srv.stdout:
                    srv.stdout.close()
                if srv.stderr:
                    srv.stderr.close()

            # 6) WGSL shader output sanity
            wg = os.path.join(td, "png_scene.wgsl")
            self.assertEqual(subprocess.run([jytron_jyt, str(ex / "png_scene.ktp"), "-o", wg, "--target", "wgsl", "--allow-out-file"], capture_output=True).returncode, 0)
            wg_txt = Path(wg).read_text()
            self.assertIn("JytronCanvasParams", wg_txt)
            self.assertIn("fn fs_main", wg_txt)

            # 7) wasm32 smoke check in Node if available
            node = shutil.which("node")
            if node:
                wasm_p = os.path.join(td, "v2_frames.wasm")
                self.assertEqual(subprocess.run([jytron_jyt, str(ex / "v2_frames.ktp"), "-o", wasm_p, "--target", "wasm32"], capture_output=True).returncode, 0)
                js = (
                    "const fs=require('fs');const buf=fs.readFileSync(process.argv[1]);let out='',mem;"
                    "WebAssembly.instantiate(buf,{env:{"
                    "out1:(p,l)=>{out+=Buffer.from(mem.buffer,p,l).toString();},"
                    "out2:()=>{},"
                    "out_i64:(v)=>{out+=v.toString()+'\\n';},"
                    "out_f64:(v)=>{out+=v.toFixed(4)+'\\n';}"
                    "}}).then(r=>{mem=r.instance.exports.memory;r.instance.exports.main();process.stdout.write(out);});"
                )
                rn = subprocess.run([node, "-e", js, wasm_p], capture_output=True, text=True, timeout=10)
                self.assertEqual(rn.returncode, 0, msg=rn.stderr)
                for needle in ("nproc=1", "len=7", "f1=77", "f2_zero=0", "clock_ok=1"):
                    self.assertIn(needle, rn.stdout)

    def test_v21_shape_json_findbyte_targets_and_pool(self) -> None:
        import os
        import shutil
        import struct
        jytron_jyt = str(self.compiler)
        ex = ROOT / "jytron" / "examples"
        with tempfile.TemporaryDirectory() as td:
            # 1) shape tagged union + exhaustive match on x86_64 & aarch64 compile
            sh_x64 = os.path.join(td, "sh.x64")
            sh_a64 = os.path.join(td, "sh.a64")
            self.assertEqual(subprocess.run([jytron_jyt, str(ex / "v21_shape_match.ktp"), "--target", "x86_64", "-o", sh_x64], capture_output=True).returncode, 0)
            self.assertEqual(subprocess.run([jytron_jyt, str(ex / "v21_shape_match.ktp"), "--target", "aarch64", "-o", sh_a64], capture_output=True).returncode, 0)
            os.chmod(sh_x64, 0o755)
            rx = subprocess.run([sh_x64], capture_output=True, text=True, timeout=10)
            self.assertEqual(rx.returncode, 0, msg=rx.stderr)
            self.assertEqual(rx.stdout, "84\nping\n-7\n")

            # Negative: non-exhaustive shape match must fail on both aarch64 and x86_64
            bad = os.path.join(td, "bad_shape.ktp")
            Path(bad).write_text('[cap: @1 64B, arena 64B, ops 2048]\nshape S\n    A\n    B\nx: S = A\nx ?\n    A: "a\\n" -> @1\n', encoding="utf-8")
            for tgt in ("aarch64", "x86_64"):
                rb = subprocess.run([jytron_jyt, bad, "--target", tgt, "-o", os.path.join(td, f"bad.{tgt}")], capture_output=True, text=True)
                self.assertNotEqual(rb.returncode, 0)
                self.assertIn("non-exhaustive", rb.stderr)

            # 2) find_byte() + json_int() on x86_64 & aarch64 compile
            jb_x64 = os.path.join(td, "jb.x64")
            jb_a64 = os.path.join(td, "jb.a64")
            self.assertEqual(subprocess.run([jytron_jyt, str(ex / "v21_json_bytes.ktp"), "--target", "x86_64", "-o", jb_x64], capture_output=True).returncode, 0)
            self.assertEqual(subprocess.run([jytron_jyt, str(ex / "v21_json_bytes.ktp"), "--target", "aarch64", "-o", jb_a64], capture_output=True).returncode, 0)
            os.chmod(jb_x64, 0o755)
            rj = subprocess.run([jb_x64], capture_output=True, text=True, timeout=10)
            self.assertEqual(rj.returncode, 0, msg=rj.stderr)
            self.assertEqual(rj.stdout, "5\n-1\n1\n-12\n4200\n0\n")

            # 3) Mach-O 64-bit ARM64 structural validation (runtime_verified=no)
            macho_p = os.path.join(td, "hello.macho")
            rm = subprocess.run([jytron_jyt, str(ex / "hello.ktp"), "--target", "macho", "-o", macho_p, "--report"], capture_output=True, text=True)
            self.assertEqual(rm.returncode, 0, msg=rm.stderr)
            self.assertIn("runtime_verified=no", rm.stderr)
            mb = Path(macho_p).read_bytes()
            magic, cputype, _, filetype, ncmds, sizeofcmds, _, _ = struct.unpack_from("<IIIIIIII", mb, 0)
            self.assertEqual((magic, cputype, filetype), (0xFEEDFACF, 0x0100000C, 2))
            off = 32
            cmds = []
            for _ in range(ncmds):
                cmd, csz = struct.unpack_from("<II", mb, off)
                cmds.append(cmd)
                off += csz
            self.assertEqual(off, 32 + sizeofcmds)
            self.assertIn(0x80000028, cmds)  # LC_MAIN
            self.assertIn(0x1B, cmds)        # LC_UUID
            self.assertIn(b"\x01\x10\x00\xd4", mb)  # svc #0x80

            # 4) SPIR-V 1.0 compute shader structural validation (runtime_verified=no)
            spv_src = os.path.join(td, "spv.ktp")
            Path(spv_src).write_text("[cap: gpu, @1 64B, arena 64B, ops 64]\nrule f(x: i64) -> i64\n    x * 3 + 7\nf(5) -> @1\n", encoding="utf-8")
            spv_p = os.path.join(td, "spv.spv")
            rs = subprocess.run([jytron_jyt, spv_src, "--target", "spirv", "-o", spv_p, "--report"], capture_output=True, text=True)
            self.assertEqual(rs.returncode, 0, msg=rs.stderr)
            self.assertIn("runtime_verified=no", rs.stderr)
            sb = Path(spv_p).read_bytes()
            self.assertEqual(len(sb) % 4, 0)
            words = struct.unpack(f"<{len(sb)//4}I", sb)
            self.assertEqual((words[0], words[1]), (0x07230203, 0x00010000))
            self.assertGreater(words[3], 0)
            wi = 5
            ops = []
            while wi < len(words):
                wc = words[wi] >> 16
                self.assertGreaterEqual(wc, 1)
                self.assertLessEqual(wi + wc, len(words))
                ops.append(words[wi] & 0xFFFF)
                wi += wc
            for op in (14, 15, 16, 17):
                self.assertIn(op, ops)

            # 5) Wave 1 pool fusion vs unfused exactness (x86_64)
            n = 262144
            vals = [((i * 7 + 3) % 15) - 7 for i in range(n)]
            want = sum(v * v for v in vals) * 1000
            raw = bytearray(n // 2)
            for i in range(0, n, 2):
                raw[i // 2] = (vals[i] & 0xF) | ((vals[i + 1] & 0xF) << 4)
            Path(td, "v2_bigvec.s4").write_bytes(raw)
            base = (ex / "v2_avx2_pool.ktp").read_text(encoding="utf-8")
            for name, src_txt in (
                ("1t", base.replace("cpu 2", "cpu 1")),
                ("2t_fused", base),
                ("2t_unfused", base.replace("  s = (w * w) -> sum", "  s = (w * w) -> sum\n  d = r")),
            ):
                kp = Path(td, f"p_{name}.ktp")
                ep = Path(td, f"p_{name}.x64")
                kp.write_text(src_txt, encoding="utf-8")
                self.assertEqual(subprocess.run([jytron_jyt, str(kp), "--target", "x86_64", "--allow-file", "-o", str(ep)], cwd=td, capture_output=True).returncode, 0)
                os.chmod(ep, 0o755)
                rp = subprocess.run([str(ep)], cwd=td, capture_output=True, text=True, timeout=10)
                self.assertEqual(rp.returncode, 0, msg=rp.stderr)
                self.assertIn(f"acc={want}", rp.stdout.replace("\n", ""))

            # 6) wasm32 parity for shape tagged union + find_byte + json_int
            node = shutil.which("node")
            if node:
                js = (
                    "const fs=require('fs');const buf=fs.readFileSync(process.argv[1]);let out='',mem;"
                    "WebAssembly.instantiate(buf,{env:{"
                    "out1:(p,l)=>{out+=Buffer.from(mem.buffer,p,l).toString();},"
                    "out2:(p,l)=>{out+=Buffer.from(mem.buffer,p,l).toString();},"
                    "out_i64:(v)=>{out+=v.toString()+'\\n';},"
                    "out_f64:(v)=>{out+=v.toFixed(4)+'\\n';}"
                    "}}).then(r=>{mem=r.instance.exports.memory;r.instance.exports.main();process.stdout.write(out);});"
                )
                for fn, want_out in (
                    ("v21_shape_match.ktp", "84\nping\n-7\n"),
                    ("v21_json_bytes.ktp", "5\n-1\n1\n-12\n4200\n0\n"),
                ):
                    wp = os.path.join(td, fn + ".wasm")
                    self.assertEqual(subprocess.run([jytron_jyt, str(ex / fn), "--target", "wasm32", "-o", wp], capture_output=True).returncode, 0)
                    rn = subprocess.run([node, "-e", js, wp], capture_output=True, text=True, timeout=10)
                    self.assertEqual(rn.returncode, 0, msg=rn.stderr)
                    self.assertEqual(rn.stdout, want_out)
                rbw = subprocess.run([jytron_jyt, bad, "--target", "wasm32", "-o", os.path.join(td, "bad.wasm")], capture_output=True, text=True)
                self.assertNotEqual(rbw.returncode, 0)
                self.assertIn("non-exhaustive", rbw.stderr)

            # 7) Companion toolchain (jytron-fmt, jytron-pkg, jytron-lsp) v2.2.0 smoke
            import json
            fmt_bin = str(ROOT / "jytron" / "jytron-fmt")
            pkg_bin = str(ROOT / "jytron" / "jytron-pkg")
            lsp_bin = str(ROOT / "jytron" / "jytron-lsp")
            self.assertIn("2.2.0", subprocess.run([fmt_bin, "--version"], capture_output=True, text=True).stdout)
            self.assertIn("2.2.0", subprocess.run([pkg_bin, "--version"], capture_output=True, text=True).stdout)
            self.assertIn("2.2.0", subprocess.run([lsp_bin, "--version"], capture_output=True, text=True).stdout)
            self.assertEqual(subprocess.run([fmt_bin, str(ex / "v21_shape_match.ktp")], capture_output=True).returncode, 0)
            pkg_dir = os.path.join(td, "pkg")
            os.makedirs(pkg_dir)
            self.assertEqual(subprocess.run([pkg_bin, "init"], cwd=pkg_dir, capture_output=True).returncode, 0)
            # jytron-pkg refuses absolute paths on purpose; add the example by a relative name.
            import shutil
            shutil.copy(str(ex / "v21_shape_match.ktp"), os.path.join(pkg_dir, "v21_shape_match.ktp"))
            self.assertEqual(subprocess.run([pkg_bin, "add", "v21_shape_match.ktp"], cwd=pkg_dir, capture_output=True).returncode, 0)
            pv = subprocess.run([pkg_bin, "verify"], cwd=pkg_dir, capture_output=True, text=True)
            self.assertEqual(pv.returncode, 0)
            self.assertIn("verify ok", pv.stdout)
            def lsp_msg(o: dict) -> bytes:
                b = json.dumps(o).encode()
                return f"Content-Length: {len(b)}\r\n\r\n".encode() + b
            s_path = str(ex / "v21_shape_match.ktp")
            lp = subprocess.run(
                [lsp_bin],
                input=(
                    lsp_msg({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"capabilities": {}}})
                    + lsp_msg({"jsonrpc": "2.0", "method": "textDocument/didOpen", "params": {"textDocument": {"uri": "file://" + s_path, "languageId": "jytron", "version": 1, "text": (ex / "v21_shape_match.ktp").read_text()}}})
                    + lsp_msg({"jsonrpc": "2.0", "id": 2, "method": "textDocument/completion", "params": {"textDocument": {"uri": "file://" + s_path}, "position": {"line": 0, "character": 0}}})
                    + lsp_msg({"jsonrpc": "2.0", "id": 3, "method": "shutdown", "params": None})
                    + lsp_msg({"jsonrpc": "2.0", "method": "exit", "params": None})
                ),
                capture_output=True,
                timeout=10,
            )
            self.assertEqual(lp.returncode, 0)
            ls_out = lp.stdout.decode()
            for tok in ('"version":"2.2.0"', '"diagnostics":[]', '"label":"shape"', '"label":"find_byte"', '"label":"json_int"', '"label":"nproc"'):
                self.assertIn(tok, ls_out)


if __name__ == "__main__":
    unittest.main()
