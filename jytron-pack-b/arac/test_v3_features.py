"""Local parity tests for v3 Jytron/jyc2 features:
- Scalar f64 arithmetic, comparisons, conversions (int/float), print_float
- Vector literals, indexing/mutation, builtins (uzunluk/topla/nokta), elementwise & broadcast ops
- Functions with >8 parameters (stack-passed args) and >4000 B local frames
- 64-col shared fp16 scale kernels (matvec4s64, matvec4f64, matmul4s64, smatvec4s64)
- T == 0 auto-thread heuristic and runtime guards (K % 64 != 0, R % 64 != 0)
- jyc.main(compile_fn=jyc2.compile_code) CLI path without monkeypatching
"""
import hashlib
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "arac"))

import jytron as J
from arm64_emu import AArch64Emu


def run_vm_and_arm(src, data_files=None, expect_rc=0, expect_vm_rc=None, label=""):
    if expect_vm_rc is None:
        expect_vm_rc = expect_rc
    with tempfile.TemporaryDirectory(prefix="jy_v3_") as td:
        td = Path(td)
        if data_files:
            for name, content in data_files.items():
                (td / name).write_bytes(content)
        jy_path = td / "prog.jy"
        exe_path = td / "prog"
        jy_path.write_text(src, encoding="utf-8")

        import os
        env = dict(os.environ)
        env["PYTHONPATH"] = str(ROOT / "sonuc" / "_arena_numpy")
        vm = subprocess.run(
            [sys.executable, str(ROOT / "jytron.py"), str(jy_path)],
            cwd=str(td), env=env, capture_output=True, text=True, timeout=60,
        )
        assert vm.returncode == expect_vm_rc, f"[{label}] VM rc={vm.returncode} != {expect_vm_rc}\nout={vm.stdout}\nerr={vm.stderr}"

        cp = subprocess.run(
            [sys.executable, str(ROOT / "jyc2.py"), str(jy_path)],
            cwd=str(td), capture_output=True, text=True, timeout=60,
        )
        assert cp.returncode == 0, f"[{label}] compile failed:\nout={cp.stdout}\nerr={cp.stderr}"

        emu = AArch64Emu(str(exe_path), cwd=str(td), max_steps=15_000_000)
        rc = emu.run()
        out = emu.stdout.decode("utf-8", errors="replace")
        assert rc == expect_rc, f"[{label}] ARM64 rc={rc} != {expect_rc}\narm_out={out}"

        if expect_rc == 0:
            if out != vm.stdout:
                vl = vm.stdout.splitlines()
                al = out.splitlines()
                assert len(vl) == len(al), f"[{label}] line count mismatch\nVM:\n{vm.stdout!r}\nARM64:\n{out!r}"
                for li, (v, a_s) in enumerate(zip(vl, al)):
                    if v != a_s:
                        try:
                            fv, fa = float(v), float(a_s)
                            assert abs(fv - fa) <= 1e-6 * max(1.0, abs(fv)), (li, v, a_s)
                        except Exception:
                            raise AssertionError(f"[{label}] line {li} mismatch: VM={v!r} ARM64={a_s!r}")
        print(f"PASS {label} (rc={rc}, steps={emu.steps}, W^X ok)")
        return vm.stdout, out


def pack_nibbles_split16(idx_2d):
    """Pack uint8 indices (N_rows, M_cols) where M_cols % 32 == 0 into split-16 nibble blocks."""
    rows, cols = idx_2d.shape
    assert cols % 32 == 0
    b = idx_2d.reshape(rows, cols // 32, 32)
    return (b[:, :, :16] | (b[:, :, 16:] << 4)).astype(np.uint8).tobytes()


def pack_s64(mat_i8_or_f, mode="row"):
    """Build packed 4-bit nibble bytes (TABLO indices) and fp16 scale array for blk=64."""
    tab = np.array(J.TABLO[:15], dtype=np.float32)
    R, K = mat_i8_or_f.shape
    w = mat_i8_or_f.astype(np.float32)
    if mode == "row":
        assert K % 64 == 0
        nb = K // 64
        wb = w.reshape(R, nb, 64)
        mx = np.max(np.abs(wb), axis=2)
        sc = np.where(mx > 0, mx / 127.0, 1.0).astype(np.float16).astype(np.float32)
        norm = wb / sc[:, :, None]
        idx = np.argmin(np.abs(norm[:, :, :, None] - tab[None, None, None, :]), axis=3).astype(np.uint8).reshape(R, K)
        pk = pack_nibbles_split16(idx)
        sc_u64 = sc.astype(np.float16).view(np.uint16).astype(np.int64).reshape(-1)
        return pk, sc_u64
    else:
        assert R % 64 == 0
        nb = R // 64
        wt = w.T.copy()
        wb = wt.reshape(K, nb, 64)
        mx = np.max(np.abs(wb), axis=2)
        sc = np.where(mx > 0, mx / 127.0, 1.0).astype(np.float16).astype(np.float32)
        norm = wb / sc[:, :, None]
        idx = np.argmin(np.abs(norm[:, :, :, None] - tab[None, None, None, :]), axis=3).astype(np.uint8).reshape(K, R)
        pk = pack_nibbles_split16(idx)
        sc_u64 = sc.astype(np.float16).view(np.uint16).astype(np.int64).reshape(-1)
        return pk, sc_u64


def make_bundle(pk, sc):
    """Jytron load() format: raw bytes concatenated in declared order (pack=N/2, array=4*len)."""
    blob = pk + np.asarray(sc, dtype="<i4").tobytes()
    sha = hashlib.sha256(blob).hexdigest()
    return blob, sha


def x_inits(name, X):
    return "\n".join(f"{name}[{i}] = {int(v)}" for i, v in enumerate(X))


def main():
    # 1. Scalar float + print_float + int/float builtins + comparisons
    src_f64 = """
x = 3.5
y = -1.25
print(x + y)
print(x - y)
print(x * y)
print(x / y)
print(-x)
print(int(3.9))
print(int(-3.9))
print(float(42))
print(1.0 / 3.0)
print(0.0)
print(123456.789)
print(0.00025)
if x > y
  print(1)
else
  print(0)
end
if 2.5 == float(5) / 2.0
  print(1)
else
  print(0)
end
print(int(10.0) + int(2.7))
"""
    run_vm_and_arm(src_f64, label="f64_basic_and_print_float")

    # 2. Vector ops & builtins
    src_vec = """
a = [1, 2, 3, 4]
b = [10, 20, 30, 40]
print(uzunluk(a))
print(topla(a))
print(nokta(a, b))
c = a + b
print(c[0])
print(c[3])
print(topla(c))
d = a * 3
print(topla(d))
d[2] = 99
print(d[2])
vf = [1.5, 2.5, 3.0]
vg = vf * 2.0
print(vg[0])
print(vg[1])
print(topla(vg))
print(nokta(vf, vg))
vh = [1, 2, 3] + 0.5
print(topla(vh))
"""
    run_vm_and_arm(src_vec, label="vectors_and_builtins")

    # 3. Function >8 parameters (11 int args, 10 float args)
    src_fn11 = """
fn karma(a, b, c, d, e, f, g, h, i, j, k)
  return (a + b + c + d + e + f + g + h) + i * 10 + j * 100 + k * 1000
end
fn fkarma(a, b, c, d, e, f, g, h, i, j)
  return a + b + c + d + e + f + g + h + i + j
end
print(karma(1, 2, 3, 4, 5, 6, 7, 8, 9, 2, 3))
print(fkarma(1.5, 2.5, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.5, 10.5))
"""
    run_vm_and_arm(src_fn11, label="fn_gt8_params_int_and_f64")

    # 4. Large local frame (> 4000 bytes: 520 local variables = 4160 bytes)
    assigns = "\n".join(f"  v{i} = {i}" for i in range(520))
    sums = " + ".join(f"v{i}" for i in (0, 1, 250, 500, 519))
    src_bigframe = f"""
fn bigframe(x)
{assigns}
  return x + {sums}
end
print(bigframe(7))
"""
    run_vm_and_arm(src_bigframe, label="fn_frame_gt4000B")

    # 5. s64 kernels: K=64, K=192 (tail!), K=320 (quad+tail!), K=256
    rng = np.random.default_rng(123)
    for R, K in [(16, 64), (17, 192), (16, 320), (32, 256)]:
        W = rng.normal(0, 1.0, (R, K)).astype(np.float32)
        pk, sc = pack_s64(W, mode="row")
        X = rng.integers(-60, 60, size=(K,), dtype=np.int8)
        blob, sha = make_bundle(pk, sc)
        src_mv = f"""
pack w[{R * K}]
int8 x[{K}]
array s[{len(sc)}]
array y[{R}]
load("d.bin", "{sha}", w, s)
{x_inits("x", X)}
matvec4s64(w, x, s, y, {R}, {K}, 1)
i = 0
while i < {R}
  print(y[i])
  i = i + 1
end
"""
        run_vm_and_arm(src_mv, {"d.bin": blob}, label=f"matvec4s64_R{R}_K{K}_T1")
        run_vm_and_arm(src_mv.replace(", 1)", ", 0)"), {"d.bin": blob}, label=f"matvec4s64_R{R}_K{K}_T0")

    # 6. matvec4f64 (single shared scale per 64-col block across rows)
    R, K = 12, 192
    W = rng.normal(0, 1.0, (R, K)).astype(np.float32)
    tab = np.array(J.TABLO[:15], dtype=np.float32)
    wb = W.reshape(R, K // 64, 64)
    mx = np.max(np.abs(wb), axis=(0, 2))
    sc_f = np.where(mx > 0, mx / 127.0, 1.0).astype(np.float16).astype(np.float32)
    norm = wb / sc_f[None, :, None]
    idx = np.argmin(np.abs(norm[:, :, :, None] - tab[None, None, None, :]), axis=3).astype(np.uint8).reshape(R, K)
    pk_f = pack_nibbles_split16(idx)
    sc_f_u64 = sc_f.astype(np.float16).view(np.uint16).astype(np.int64)
    X = rng.integers(-60, 60, size=(K,), dtype=np.int8)
    blob, sha = make_bundle(pk_f, sc_f_u64)
    src_mvf = f"""
pack w[{R * K}]
int8 x[{K}]
array s[{len(sc_f_u64)}]
array y[{R}]
load("d.bin", "{sha}", w, s)
{x_inits("x", X)}
matvec4f64(w, x, s, y, {R}, {K}, 1)
i = 0
while i < {R}
  print(y[i])
  i = i + 1
end
"""
    run_vm_and_arm(src_mvf, {"d.bin": blob}, label="matvec4f64_R12_K192")

    # 7. matmul4s64 for B=1, 4, 5, 8 with K=192 (non-multiple-of-128) and K=256
    for K, B in [(192, 1), (192, 4), (192, 5), (256, 4), (256, 5), (256, 8)]:
        R = 16
        W = rng.normal(0, 1.0, (R, K)).astype(np.float32)
        pk, sc = pack_s64(W, mode="row")
        X = rng.integers(-60, 60, size=(B * K,), dtype=np.int8)
        blob, sha = make_bundle(pk, sc)
        src_mm = f"""
pack w[{R * K}]
int8 x[{B * K}]
array s[{len(sc)}]
array y[{B * R}]
load("d.bin", "{sha}", w, s)
{x_inits("x", X)}
matmul4s64(w, x, s, y, {R}, {K}, {B}, 0)
i = 0
while i < {B * R}
  print(y[i])
  i = i + 1
end
"""
        run_vm_and_arm(src_mm, {"d.bin": blob}, label=f"matmul4s64_R{R}_K{K}_B{B}_T0")

    # 8. smatvec4s64 (R=64, 128) with ~70% zeros
    for R, K in [(64, 48), (128, 64)]:
        W = rng.normal(0, 1.0, (R, K)).astype(np.float32)
        pk, sc = pack_s64(W, mode="col")
        X = rng.integers(-60, 60, size=(K,), dtype=np.int8)
        X[rng.random(K) < 0.7] = 0
        blob, sha = make_bundle(pk, sc)
        src_sm = f"""
pack wc[{R * K}]
int8 x[{K}]
array ac[{len(sc)}]
array y[{R}]
load("d.bin", "{sha}", wc, ac)
{x_inits("x", X)}
smatvec4s64(wc, x, ac, y, {R}, {K})
i = 0
while i < {R}
  print(y[i])
  i = i + 1
end
"""
        run_vm_and_arm(src_sm, {"d.bin": blob}, label=f"smatvec4s64_R{R}_K{K}")

    # 9. Runtime guard checks (K=32 for matvec4s64, R=32 for smatvec4s64)
    src_bad_mv = """
pack w[512]
int8 x[32]
array s[16]
array y[16]
matvec4s64(w, x, s, y, 16, 32, 1)
"""
    run_vm_and_arm(src_bad_mv, expect_rc=2, expect_vm_rc=1, label="guard_matvec4s64_K32")

    src_bad_sm = """
pack wc[512]
int8 x[16]
array ac[16]
array y[32]
smatvec4s64(wc, x, ac, y, 32, 16)
"""
    run_vm_and_arm(src_bad_sm, expect_rc=2, expect_vm_rc=1, label="guard_smatvec4s64_R32")

    # 10. Check jyc2 does NOT monkeypatch jyc.compile_code
    import jyc, jyc2
    assert jyc.compile_code is not jyc2.compile_code, "jyc2 must not monkeypatch jyc.compile_code"
    print("PASS no_monkeypatch_jyc_compile_code")

    print("\nALL V3 FEATURE PARITY & GUARD TESTS PASSED!")


if __name__ == "__main__":
    main()
