from __future__ import annotations

import json
import math
import os
import struct
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
JY = str(ROOT / "native" / "jytron")
JYC = str(ROOT / "native" / "jytronc")
JYTRONC = str(ROOT / "jytron" / "jytron-jyt")
EMU_SCRIPT = str(ROOT / "tests" / "run_arm64_emu.py")
ASAN_JY = "/tmp/jy_asan_bin/jytron_w6"


def _run_emu(elf_path: str) -> tuple[int, str, str]:
    r = subprocess.run(["python3", EMU_SCRIPT, elf_path], capture_output=True, text=True, timeout=60)
    return r.returncode, r.stdout, r.stderr


class TestWave6(unittest.TestCase):
    def test_elif_break_continue_vm_and_aot(self) -> None:
        src = """fn classify(x)
  if x < 0
    return -1
  elif x == 0
    return 0
  elif x < 10
    return 1
  else
    return 2
  end
end
s = 0
i = 0
while i < 10
  i = i + 1
  if i == 3
    continue
  end
  if i == 8
    break
  end
  j = 0
  while j < 5
    j = j + 1
    if j == 2
      continue
    end
    if j == 4
      break
    end
    s = s + i * j
  end
end
print(classify(-7))
print(classify(0))
print(classify(5))
print(classify(42))
print(s)
"""
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "ctrl.jy")
            with open(p, "w") as f:
                f.write(src)
            rv = subprocess.run([JY, p], capture_output=True, text=True, check=True)
            # i in {1,2,4,5,6,7} sum=25; j in {1,3} sum=4 => s = 100
            exp = ["-1", "0", "1", "2", "100"]
            self.assertEqual(rv.stdout.strip().splitlines(), exp)

            elf = os.path.join(td, "ctrl.elf")
            subprocess.run([JYC, p, "-o", elf], capture_output=True, text=True, check=True)
            rc, aout, aerr = _run_emu(elf)
            self.assertEqual(rc, 0, aerr)
            self.assertEqual(aout.strip().splitlines(), exp)

            if os.path.isfile(ASAN_JY):
                ra = subprocess.run([ASAN_JY, p], capture_output=True, text=True, check=True)
                self.assertEqual(ra.stdout.strip().splitlines(), exp)

            # Negative tests: break/continue outside loop, orphan elif
            for bad in ("break\n", "continue\n", "elif 1\nend\n"):
                bp = os.path.join(td, "bad.jy")
                with open(bp, "w") as f:
                    f.write(bad)
                rb = subprocess.run([JY, "check", bp], capture_output=True, text=True)
                self.assertNotEqual(rb.returncode, 0, f"expected error for {bad!r}")

    def test_cli_check_fmt_test_profile(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ugly = os.path.join(td, "test_sample.jy")
            with open(ugly, "w") as f:
                f.write("fn f(x)\nif x < 0\nreturn 0\nelif x == 0\nreturn 1\nelse\nreturn 2\nend\nend\nprint(f(5))\n")

            self.assertEqual(subprocess.run([JY, "check", ugly], capture_output=True, text=True).returncode, 0)
            self.assertNotEqual(subprocess.run([JY, "fmt", "--check", ugly], capture_output=True, text=True).returncode, 0)
            subprocess.run([JY, "fmt", "-w", ugly], capture_output=True, text=True, check=True)
            self.assertEqual(subprocess.run([JY, "fmt", "--check", ugly], capture_output=True, text=True).returncode, 0)

            rt = subprocess.run([JY, "test", td], capture_output=True, text=True, check=True)
            self.assertIn("1 passed, 0 failed", rt.stdout)

            rp = subprocess.run([JY, "--profile", ugly], capture_output=True, text=True, check=True)
            self.assertEqual(rp.stdout.strip(), "2")
            prof = json.loads(rp.stderr.strip().splitlines()[-1])
            for k in ("wall_ms", "max_rss_kb", "bytecode_ops", "funcs"):
                self.assertIn(k, prof)
            self.assertGreater(prof["bytecode_ops"], 0)
            self.assertEqual(prof["funcs"], 1)

    def test_mmap_and_matvec_kernels_exact(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            binp = os.path.join(td, "weights.bin")
            q8_bytes = bytearray()
            w_q8 = []
            for row in range(3):
                sc = 0.25 * (row + 1)
                qs = [((k * 3 - 48 + row * 7) % 63) - 31 for k in range(32)]
                q8_bytes += struct.pack("<e", sc) + bytes((q & 0xFF) for q in qs)
                w_q8.append((sc, qs))
            act_i8 = [((k % 9) - 4) for k in range(32)]
            act_sc = 0.125
            exp_q8 = [sc * act_sc * sum(q * a for q, a in zip(qs, act_i8)) for sc, qs in w_q8]

            f16_off = len(q8_bytes)
            f16_bytes = bytearray()
            exp_f16 = []
            x32 = [((k % 5) - 2) * 0.5 for k in range(32)]
            for row in range(2):
                vals = [0.25 * (k + 1) * (1 if row == 0 else -1) for k in range(32)]
                for v in vals:
                    f16_bytes += struct.pack("<e", v)
                exp_f16.append(sum(struct.unpack("<e", struct.pack("<e", v))[0] * x for v, x in zip(vals, x32)))

            q4k_off = f16_off + len(f16_bytes)
            q4k_bytes = bytearray()
            exp_q4k = []
            x256 = [((k % 9) - 4) * 0.25 for k in range(256)]
            for row in range(2):
                d = 0.125 * (row + 1)
                dmin = 0.0625 * (row + 1)
                scb = bytearray([1, 2, 3, 4, 1, 1, 2, 1, 0x12, 0x23, 0x11, 0x02])
                qsb = bytearray([((k * 3 + row * 5) & 0xF) | (((k + 1 + row * 2) & 0xF) << 4) for k in range(128)])
                q4k_bytes += struct.pack("<ee", d, dmin) + bytes(scb) + bytes(qsb)
                df = struct.unpack("<e", struct.pack("<e", d))[0]
                dmf = struct.unpack("<e", struct.pack("<e", dmin))[0]

                def gsc(j: int) -> tuple[int, int]:
                    if j < 4:
                        return scb[j] & 63, scb[j + 4] & 63
                    return (scb[j + 4] & 15) | ((scb[j - 4] >> 6) << 4), (scb[j + 4] >> 4) | ((scb[j] >> 6) << 4)

                acc = 0.0
                for ch in range(4):
                    s1, m1 = gsc(2 * ch)
                    s2, m2 = gsc(2 * ch + 1)
                    for l in range(32):
                        b = qsb[ch * 32 + l]
                        acc += (df * s1 * (b & 15) - dmf * m1) * x256[ch * 64 + l]
                        acc += (df * s2 * (b >> 4) - dmf * m2) * x256[ch * 64 + 32 + l]
                exp_q4k.append(acc)

            blob = q8_bytes + f16_bytes + q4k_bytes
            with open(binp, "wb") as f:
                f.write(blob)

            prog = os.path.join(td, "mv.jy")
            lines = [
                "pack8 path[128]", "pack8 dst[16]", "pack8 act8[32]", "array meta[4]",
                "f32 sc1[1]", "f32 out_q8[3]", "f32 out_f16[2]", "f32 out_q4k[2]",
                "f32 x32[32]", "f32 x256[256]",
            ]
            for i, ch in enumerate(binp.encode()):
                lines.append(f"path[{i}] = {ch}")
            for i, a in enumerate(act_i8):
                lines.append(f"act8[{i}] = {a}")
            lines.append(f"sc1[0] = {act_sc}")
            for i, v in enumerate(x32):
                lines.append(f"x32[{i}] = {v}")
            for i, v in enumerate(x256):
                lines.append(f"x256[{i}] = {v}")
            lines += [
                f"rc = file_mmap_open(path, meta, {len(binp)})",
                "print(rc)",
                "print(meta[1])",
                "print(mmap_u8_read(meta, 2))",
                "print(mmap_copy(dst, meta, 0, 0, 4))",
                "rq = q8_0_matvec_mmap(out_q8, meta, act8, sc1, 0, 3, 32, 1)",
                "print(out_q8[0])", "print(out_q8[1])", "print(out_q8[2])",
                f"rf = f16_matvec_mmap(out_f16, meta, x32, {f16_off}, 2, 32, 1)",
                "print(out_f16[0])", "print(out_f16[1])",
                f"rk = q4_k_matvec_mmap(out_q4k, meta, x256, {q4k_off}, 2, 256, 1)",
                "print(out_q4k[0])", "print(out_q4k[1])",
                "print(file_mmap_close(meta))",
            ]
            with open(prog, "w") as f:
                f.write("\n".join(lines) + "\n")

            rv = subprocess.run([JY, prog], capture_output=True, text=True, check=True)
            vout = rv.stdout.strip().splitlines()
            self.assertEqual(int(vout[0]), 0)
            self.assertEqual(int(vout[1]), len(blob))
            self.assertEqual(int(vout[2]), blob[2])
            self.assertEqual(int(vout[3]), 4)
            self.assertEqual(int(vout[-1]), 0)

            for i, e in enumerate(exp_q8):
                self.assertAlmostEqual(float(vout[4 + i]), e, places=3)
            for i, e in enumerate(exp_f16):
                self.assertAlmostEqual(float(vout[7 + i]), e, places=3)
            for i, e in enumerate(exp_q4k):
                self.assertAlmostEqual(float(vout[9 + i]), e, places=2)

            elf = os.path.join(td, "mv.elf")
            subprocess.run([JYC, prog, "-o", elf], capture_output=True, text=True, check=True)
            rc, aout, aerr = _run_emu(elf)
            self.assertEqual(rc, 0, aerr)
            eout = aout.strip().splitlines()
            self.assertEqual(len(eout), len(vout))
            for vo, eo in zip(vout, eout):
                self.assertAlmostEqual(float(vo), float(eo), places=3)

            if os.path.isfile(ASAN_JY):
                ra = subprocess.run([ASAN_JY, prog], capture_output=True, text=True, check=True)
                self.assertEqual(ra.stdout.strip().splitlines(), vout)

    def test_stdlib_modules_vm_and_aot(self) -> None:
        src = f"""include "{ROOT / 'lib' / 'std' / 'math.jy'}"
include "{ROOT / 'lib' / 'std' / 'sort.jy'}"
include "{ROOT / 'lib' / 'std' / 'str.jy'}"
include "{ROOT / 'lib' / 'std' / 'hash.jy'}"
include "{ROOT / 'lib' / 'std' / 'json.jy'}"
include "{ROOT / 'lib' / 'std' / 'test.jy'}"

t_reset()
t_assert_eq(m_abs(0 - 42), 42)
t_assert_eq(m_clamp(15, 0, 10), 10)
t_assert_eq(m_pow_i(3, 5), 243)
t_assert_eq(m_gcd(48, 18), 6)
t_assert_near(m_sqrt(9.0), 3.0, 0.001)
t_assert_near(m_exp(0.0), 1.0, 0.001)
t_assert_near(m_ln(1.0), 0.0, 0.001)
t_assert_near(m_sin(0.0), 0.0, 0.001)
t_assert_near(m_cos(0.0), 1.0, 0.001)
t_assert_near(m_tanh(0.0), 0.0, 0.001)

std_sort_i64[0] = 30
std_sort_i64[1] = 10
std_sort_i64[2] = 50
std_sort_i64[3] = 20
std_sort_i64[4] = 40
rc = sort_i64_asc(5)
t_assert_eq(is_sorted_i64(5), 1)
t_assert_eq(std_sort_i64[0], 10)
t_assert_eq(std_sort_i64[4], 50)
t_assert_eq(bsearch_i64(5, 30), 2)
t_assert_eq(bsearch_i64(5, 99), 0 - 1)

# "-123"
std_sa[0] = 45
std_sa[1] = 49
std_sa[2] = 50
std_sa[3] = 51
t_assert_eq(str_parse_i64_a(0, 4), 0 - 123)
t_assert_eq(str_to_lower_b(65), 97)
t_assert_true(str_fnv1a_a(0, 4) != 0)

rc = ht_init()
rc = ht_put(100, 777)
rc = ht_put(200, 888)
t_assert_eq(ht_has(100), 1)
t_assert_eq(ht_get(100, 0), 777)
t_assert_eq(ht_get(999, 0 - 1), 0 - 1)

# JSON: {{"n": 42}}
json_buf[0] = 123
json_buf[1] = 34
json_buf[2] = 110
json_buf[3] = 34
json_buf[4] = 58
json_buf[5] = 32
json_buf[6] = 52
json_buf[7] = 50
json_buf[8] = 125
json_key[0] = 110
pos = json_find_key(9, 1)
t_assert_eq(json_read_i64(pos, 9), 42)

print(t_passed())
print(t_failed())
"""
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "std_all.jy")
            with open(p, "w") as f:
                f.write(src)
            rv = subprocess.run([JY, p], capture_output=True, text=True, check=True)
            self.assertEqual(rv.stdout.strip().splitlines(), ["22", "0"], rv.stdout)

            elf = os.path.join(td, "std_all.elf")
            subprocess.run([JYC, p, "-o", elf], capture_output=True, text=True, check=True)
            rc, aout, aerr = _run_emu(elf)
            self.assertEqual(rc, 0, aerr)
            self.assertEqual(aout.strip().splitlines(), ["22", "0"], aout)

    def test_jytron_targets_and_selfhost_stage1(self) -> None:
        r = subprocess.run([JYTRONC, "--targets"], capture_output=True, text=True, check=True)
        items = json.loads(r.stdout)
        by_name = {d["target"]: d for d in items}
        self.assertEqual(set(by_name.keys()), {"aarch64", "x86_64", "wasm32", "web", "wgsl", "spirv", "macho", "win64"})
        for k in ("aarch64", "x86_64", "wasm32"):
            self.assertTrue(by_name[k]["runtime_verified"])
        for k in ("web", "wgsl", "spirv", "macho", "win64"):
            self.assertFalse(by_name[k]["runtime_verified"])

        with tempfile.TemporaryDirectory() as td:
            s1 = os.path.join(td, "s1.elf")
            rc = subprocess.run([JYC, str(ROOT / "selfhost" / "jytronc.jy"), "-o", s1], capture_output=True, text=True, check=True)
            data = Path(s1).read_bytes()
            self.assertEqual(data[:4], b"\x7fELF")
            self.assertGreater(len(data), 400000)


if __name__ == "__main__":
    unittest.main()
