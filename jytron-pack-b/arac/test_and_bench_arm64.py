#!/usr/bin/env python3
"""Live ARM64 hardware verification & benchmark suite for Jytron v2.

Designed to run natively on aarch64 Linux (e.g. BQ phone via Termux/PRoot) inside a
clean temporary working directory copied from `/home/bridgeuser/jytron` assets.
Tests EVERY v2 opcode/feature natively (including multithreaded clone/futex paths!)
and measures real hardware latency across single big core (7), 2 big cores (6,7),
and all 8 cores.
"""
from __future__ import annotations
import hashlib
import json
import os
import platform
import random
import resource
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
          "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = "1"

ROOT = Path(__file__).resolve().parents[1]
ASSET_ROOT = Path("/home/bridgeuser/jytron")
NP_DIR = ASSET_ROOT / "sonuc" / "_arena_numpy"
if NP_DIR.is_dir():
    sys.path.insert(0, str(NP_DIR))
if (ROOT / "sonuc" / "_arena_numpy").is_dir():
    sys.path.insert(0, str(ROOT / "sonuc" / "_arena_numpy"))
sys.path.insert(0, str(ROOT))

import numpy as np
import jytron as J


def env_with_np():
    e = dict(os.environ)
    p = str(NP_DIR) if NP_DIR.is_dir() else str(ROOT / "sonuc" / "_arena_numpy")
    e["PYTHONPATH"] = p + (os.pathsep + e["PYTHONPATH"] if e.get("PYTHONPATH") else "")
    return e


def pack_rows(vals):
    raw = bytearray(len(vals) // 2)
    for i, v in enumerate(vals):
        raw[(i >> 5) * 16 + (i & 15)] |= (v + 7) << (4 * ((i >> 4) & 1))
    return bytes(raw)


def compile_jy(src_path: Path):
    cp = subprocess.run([sys.executable, str(ROOT / "jyc2.py"), str(src_path)],
                        capture_output=True, text=True, cwd=str(ROOT))
    if cp.returncode != 0:
        raise RuntimeError(f"jyc2 failed on {src_path}:\n{cp.stdout}\n{cp.stderr}")
    return src_path.with_suffix("")


def run_native(exe: Path, cwd: Path, cpus: str | None = "7", timeout: int = 120):
    cmd = [str(exe)]
    if cpus and shutil.which("taskset"):
        cmd = ["taskset", "-c", cpus, str(exe)]
    r0 = resource.getrusage(resource.RUSAGE_CHILDREN)
    t0 = time.perf_counter()
    cp = subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True, timeout=timeout)
    wall = time.perf_counter() - t0
    r1 = resource.getrusage(resource.RUSAGE_CHILDREN)
    cpu = (r1.ru_utime - r0.ru_utime) + (r1.ru_stime - r0.ru_stime)
    return cp.returncode, cp.stdout, cp.stderr, wall, cpu


def bench_loop_pair(name: str, mk_src, reps: int, cwd: Path, cpus: str = "7", rounds: int = 3):
    """Subtracted-loop measurement: (run(N) - run(1)) / (N - 1) removes process startup."""
    s1 = cwd / f"_b_{name}_1.jy"
    sn = cwd / f"_b_{name}_n.jy"
    s1.write_text(mk_src(1), encoding="utf-8")
    sn.write_text(mk_src(reps), encoding="utf-8")
    e1 = compile_jy(s1)
    en = compile_jy(sn)
    rc1, o1, err1, _, _ = run_native(e1, cwd, cpus=cpus)
    rcn, on, errn, _, _ = run_native(en, cwd, cpus=cpus)
    if rc1 != 0 or rcn != 0:
        raise RuntimeError(f"bench {name} failed: rc1={rc1} ({err1}) rcn={rcn} ({errn})")
    walls, cpus_t = [], []
    for _ in range(rounds):
        _, _, _, w1, c1 = run_native(e1, cwd, cpus=cpus)
        _, _, _, wn, cn = run_native(en, cwd, cpus=cpus)
        walls.append((wn - w1) / (reps - 1) * 1e6)
        cpus_t.append((cn - c1) / (reps - 1) * 1e6)
    walls.sort()
    cpus_t.sort()
    s1.unlink(missing_ok=True); sn.unlink(missing_ok=True)
    e1.unlink(missing_ok=True); en.unlink(missing_ok=True)
    return {
        "wall_us": round(walls[len(walls) // 2], 2),
        "cpu_us": round(cpus_t[len(cpus_t) // 2], 2),
        "walls_us": [round(x, 2) for x in walls],
        "out_sample": o1.strip()[:60],
    }


def make_model_col_q15(out_path: Path):
    Zq = np.load(ROOT / "model_q.npz")
    L = np.load(ROOT / "tablo_q.npy").astype(np.float32)
    chunks = []
    for k in ("W1", "W2", "W3"):
        W = Zq[k].astype(np.float32)
        K, R = W.shape
        nb = R // 32
        B = np.ascontiguousarray(W).reshape(K, nb, 32)
        s = np.abs(B).max(2, keepdims=True).astype(np.float16).astype(np.float32)
        s = np.where(s == 0, np.float32(1.0), s)
        mids = (L[1:] + L[:-1]) / 2
        ix = np.searchsorted(mids, B / s).astype(np.int64)
        c = ix.reshape(-1, 2, 16)
        pk = (c[:, 0, :] | (c[:, 1, :] << 4)).astype(np.uint8).reshape(-1)
        h = s[..., 0].astype(np.float16)
        sc = h.view(np.uint16).astype(np.uint32).astype("<u4").reshape(-1)
        chunks.append(pk.tobytes())
        chunks.append(sc.tobytes())
    data = b"".join(chunks)
    out_path.write_bytes(data)
    return hashlib.sha256(data).hexdigest(), len(data)


def main():
    assert platform.machine() == "aarch64", f"Expected aarch64, got {platform.machine()}"
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    # Ensure model assets symlinked into ROOT if running from temp extract
    for fn in ("model.q15", "model.npz", "model_f.npz", "model_q.npz", "tablo_q.npy"):
        dst = ROOT / fn
        src = ASSET_ROOT / fn
        if not dst.exists() and src.exists():
            dst.symlink_to(src)

    report = {
        "arch": platform.machine(),
        "python": sys.version.split()[0],
        "loadavg_start": Path("/proc/loadavg").read_text().strip(),
        "tests": {},
        "benchmarks": {},
    }
    env = env_with_np()
    rng = random.Random(2026)

    with tempfile.TemporaryDirectory(prefix="jy_arm64_") as tmp:
        td = Path(tmp)
        for fn in ("model.q15", "model_q.npz", "tablo_q.npy"):
            if (ROOT / fn).exists() and not (td / fn).exists():
                (td / fn).symlink_to(ROOT / fn)

        if mode in ("all", "tests"):
            # 1. All 10 golden tests natively on ARM64!
            golden_ok = 0
            for j in sorted((ROOT / "testler").glob("*.jy")):
                exe = compile_jy(j)
                exp_rc = int(j.with_suffix(".cikis").read_text().strip()) if j.with_suffix(".cikis").exists() else 0
                exp_out = j.with_suffix(".beklenen").read_text() if j.with_suffix(".beklenen").exists() else ""
                rc, out, err, wall, _ = run_native(exe, ROOT, cpus="7")
                assert rc == exp_rc, (j.name, rc, exp_rc, err)
                assert out == exp_out or out.rstrip("\n") == exp_out.rstrip("\n"), (j.name, len(out), len(exp_out))
                golden_ok += 1
            report["tests"]["golden"] = f"{golden_ok}/10 PASS"
            print(f"PASS golden: {golden_ok}/10 native ARM64", flush=True)

            # Helper to verify VM == native ARM64 ELF
            def check_pair(name, src, blob=None, exp_rc=0, exp_vm_err=None):
                jy = td / f"{name}.jy"
                if blob is not None:
                    bp = td / f"{name}.bin"
                    bp.write_bytes(blob)
                    src = src.replace("__BIN__", str(bp))
                jy.write_text(src, encoding="utf-8")
                exe = compile_jy(jy)
                vm = subprocess.run([sys.executable, str(ROOT / "jytron.py"), str(jy)],
                                    capture_output=True, text=True, env=env, cwd=str(td))
                rc, out, err, _, _ = run_native(exe, td, cpus="6,7")
                if exp_vm_err:
                    assert vm.returncode != 0 and exp_vm_err in (vm.stdout + vm.stderr), (name, vm.returncode, vm.stderr)
                    assert rc == exp_rc, (name, rc, exp_rc)
                else:
                    assert vm.returncode == 0, (name, vm.stderr)
                    assert rc == exp_rc and out == vm.stdout, (name, rc, out[:200], vm.stdout[:200])
                report["tests"][name] = "PASS"
                print(f"PASS {name} (native ARM64)", flush=True)

            # 2. >65,536 array
            check_pair("big_array_120k",
                       "array big[120000]\nbig[0]=7\nbig[65536]=999\nbig[119999]=-1234\n"
                       "print(big[0])\nprint(big[1])\nprint(big[65536])\nprint(big[119999])\n")

            # 3. matmul4s T=1 & T=2 (multithreaded clone+futex!)
            R, K = 64, 160
            w_b = pack_rows([rng.randint(-7, 7) for _ in range(R * K)])
            s_b = np.array([rng.uniform(0.02, 0.2) for _ in range(R * (K // 32))], dtype=np.float16).view(np.uint16).astype(np.uint32).astype("<u4").tobytes()
            blob_mm = w_b + s_b
            dig_mm = hashlib.sha256(blob_mm).hexdigest()
            for B, T in ((1, 1), (2, 1), (4, 1), (5, 1), (8, 1), (5, 2), (8, 4)):
                xv = [rng.randint(-127, 127) for _ in range(B * K)]
                src = "\n".join([
                    f"pack w[{R*K}]", f"array a[{R*(K//32)}]", f"int8 x[{B*K}]", f"int8 x1[{K}]",
                    f"array ym[{B*R}]", f"array yv[{R}]",
                    f'load("__BIN__", "{dig_mm}", w, a)',
                    *(f"x[{i}] = {v}" for i, v in enumerate(xv)),
                    f"matmul4s(w, x, a, ym, {R}, {K}, {B}, {T})",
                    "t = 0", f"while t < {B}", "  i = 0", f"  while i < {K}",
                    f"    x1[i] = x[t*{K}+i]", "    i = i + 1", "  end",
                    f"  matvec4s(w, x1, a, yv, {R}, {K})",
                    "  r = 0", f"  while r < {R}",
                    f"    if ym[t*{R}+r] != yv[r]", "      print(888888)", "    end",
                    "    r = r + 1", "  end",
                    f"  print(ym[t*{R}])", f"  print(ym[t*{R}+63])",
                    "  t = t + 1", "end",
                ]) + "\n"
                check_pair(f"mm_B{B}_T{T}", src, blob=blob_mm)

            # 4. smatvec4s
            Rs, Ks = 64, 96
            ws_b = pack_rows([rng.randint(-7, 7) for _ in range(Ks * Rs)])
            ss_b = np.array([rng.uniform(0.01, 0.2) for _ in range(Ks * (Rs // 32))], dtype=np.float16).view(np.uint16).astype(np.uint32).astype("<u4").tobytes()
            blob_sm = ws_b + ss_b
            dig_sm = hashlib.sha256(blob_sm).hexdigest()
            for lbl, xs in [("zero", [0] * Ks), ("sp75", [0 if rng.random() < 0.75 else rng.choice([-127, -17, 1, 99, 127]) for _ in range(Ks)]), ("dense", [rng.randint(-127, 127) or 1 for _ in range(Ks)])]:
                check_pair(f"sm_{lbl}", "\n".join([
                    f"pack wc[{Ks*Rs}]", f"array ac[{Ks*(Rs//32)}]", f"int8 xo[{Ks}]", f"array y[{Rs}]",
                    f'load("__BIN__", "{dig_sm}", wc, ac)',
                    *(f"xo[{i}] = {v}" for i, v in enumerate(xs)),
                    f"smatvec4s(wc, xo, ac, y, {Rs}, {Ks})",
                    *(f"print(y[{i}])" for i in (0, 15, 16, 31, 32, 47, 63)),
                ]) + "\n", blob=blob_sm)

            # 5. topk, topkf, NaN reject, matvec4e
            fvals = [3.5, -1.25, 9.0, 9.0, 0.0, -99.0, 7.25, 7.25]
            fbits = [int(np.array([v], dtype=np.float32).view(np.int32)[0]) for v in fvals]
            check_pair("topk_both", "\n".join([
                "array si[8]", "array sf[8]", "array ix[3]", "array vl[3]",
                "si[0]=-5", "si[1]=10", "si[2]=10", "si[3]=3", "si[4]=-9", "si[5]=7", "si[6]=7", "si[7]=0",
                "topk(si, ix, vl, 8, 3)", "print(ix[0])", "print(vl[0])", "print(ix[1])", "print(ix[2])",
                *(f"sf[{i}]={v}" for i, v in enumerate(fbits)),
                "topkf(sf, ix, vl, 8, 3)", "print(ix[0])", "print(vl[0])", "print(ix[1])", "print(ix[2])",
            ]) + "\n")
            check_pair("topkf_nan", "array sf[4]\narray ix[2]\narray vl[2]\nsf[2]=2143289344\ntopkf(sf, ix, vl, 4, 2)\n", exp_rc=2, exp_vm_err="sonlu degil")

            NE, RE, KE = 4, 32, 64
            we_b = pack_rows([rng.randint(-7, 7) for _ in range(NE * RE * KE)])
            se_b = np.array([rng.uniform(0.01, 0.2) for _ in range(NE * RE * (KE // 32))], dtype=np.float16).view(np.uint16).astype(np.uint32).astype("<u4").tobytes()
            blob_moe = we_b + se_b
            dig_moe = hashlib.sha256(blob_moe).hexdigest()
            xe = [rng.randint(-127, 127) for _ in range(KE)]
            check_pair("moe_top2", "\n".join([
                f"pack wp[{NE*RE*KE}]", f"array ap[{NE*RE*(KE//32)}]", f"int8 xo[{KE}]",
                "array router[4]", "array eix[2]", "array evl[2]",
                f"array y0[{RE}]", f"array y1[{RE}]", f"array ymix[{RE}]",
                f'load("__BIN__", "{dig_moe}", wp, ap)',
                *(f"xo[{i}] = {v}" for i, v in enumerate(xe)),
                "router[0]=12", "router[1]=85", "router[2]=40", "router[3]=73",
                "topk(router, eix, evl, 4, 2)",
                f"matvec4e(wp, xo, ap, y0, {RE}, {KE}, eix[0], {NE})",
                f"matvec4e(wp, xo, ap, y1, {RE}, {KE}, eix[1], {NE})",
                "i=0", f"while i < {RE}", "  ymix[i] = y0[i] + y1[i]", "  i=i+1", "end",
                "print(eix[0])", "print(eix[1])", "print(ymix[0])", "print(ymix[31])",
            ]) + "\n", blob=blob_moe)

            # 6. pack15 odd tails & bad SHA & bad nibble 15
            for n in (1, 7, 17, 33, 65):
                check_pair(f"p15_z{n}", "\n".join([f"pack p[{n}]"] + [f"print(p[{i}])" for i in range(n)]) + "\n")
                sz = (n // 32) * 16 + min(n % 32, 16)
                raw = bytearray(sz)
                for i in range(n):
                    v = (i % 15) - 7
                    raw[(i >> 5) * 16 + (i & 15)] |= (v + 7) << (4 * ((i >> 4) & 1))
                dg = hashlib.sha256(raw).hexdigest()
                check_pair(f"p15_l{n}", "\n".join([f"pack p[{n}]", f'load("__BIN__","{dg}",p)', *(f"print(p[{i}])" for i in range(n))]) + "\n", blob=bytes(raw))
            bad15 = bytearray(17); bad15[16] = 0x0F
            check_pair("p15_bad15", f'pack p[33]\nload("__BIN__","{hashlib.sha256(bad15).hexdigest()}",p)\nprint(p[32])\n', blob=bytes(bad15), exp_rc=7, exp_vm_err="reserved code 15")
            check_pair("p15_badsha", f'pack p[32]\nload("__BIN__","{"0"*64}",p)\nprint(p[0])\n', blob=bytes([0x77])*16, exp_rc=6, exp_vm_err="hash tutmuyor")

            # 7. jypack standalone W^X embedded ELF run from empty dir!
            elf_s = td / "t25_embedded.elf"
            empty = td / "empty_cwd"
            empty.mkdir()
            subprocess.check_call([sys.executable, str(ROOT / "jypack.py"), "build-elf", str(ROOT / "testler" / "t25.jy"), str(elf_s)], stdout=subprocess.DEVNULL)
            rc, out, err, wall, cpu = run_native(elf_s, empty, cpus="7")
            assert rc == 0 and out == (ROOT / "testler" / "t25.beklenen").read_text(), (rc, err, len(out))
            report["tests"]["jypack_standalone_elf"] = f"PASS (bytes={elf_s.stat().st_size}, cold_wall_ms={wall*1000:.2f})"
            print(f"PASS jypack_standalone_elf (native ARM64, no model.q15, {elf_s.stat().st_size} B, cold={wall*1000:.2f} ms)", flush=True)

            # 8. jyrun.py fn fix
            fj = td / "fn_ok.jy"; fe = td / "fn_ok.elf"
            fj.write_text("fn mul2(x)\n  return x * 2\nend\nprint(mul2(21))\n")
            subprocess.check_call([sys.executable, str(ROOT / "jyrun.py"), str(fj), str(fe)], stdout=subprocess.DEVNULL)
            rc, out, _, _, _ = run_native(fe, td, cpus="7")
            assert rc == 0 and out == "42\n"
            report["tests"]["jyrun_fn_fix"] = "PASS"
            print("PASS jyrun_fn_fix (native ARM64)", flush=True)

        if mode in ("all", "bench"):
            # Prepare model_col.q15 for hybrid sparse real-model benchmark!
            col_p = td / "model_col.q15"
            col_sha, col_sz = make_model_col_q15(col_p)
            q15_sha = hashlib.sha256((ROOT / "model.q15").read_bytes()).hexdigest()

            # A. Real t25 model: matvec4s (B=1, T=1 & T=2), matmul4s (B=4 & B=8), hybrid sparse!
            t25_setup = f"""
pack w1[262144]
array a1[8192]
pack w2[262144]
array a2[8192]
pack w3[131072]
array a3[4096]
array c1[512]
array c2[512]
array c3[256]
array em[8192]
array ctx[16]
array xf[512]
int8 xo[512]
array sx[1]
array y1[512]
array y2[512]
array y3[256]
array lg[256]
load("model.q15", "{q15_sha}", w1, a1, w2, a2, w3, a3, c1, c2, c3, em)
ctx[0]=199
ctx[1]=7
ctx[2]=32
ctx[3]=81
ctx[4]=21
ctx[5]=154
ctx[6]=15
ctx[7]=137
ctx[8]=242
ctx[9]=198
ctx[10]=218
ctx[11]=202
ctx[12]=227
ctx[13]=68
ctx[14]=187
ctx[15]=49
i = 0
while i < 16
  t = ctx[i] * 32
  j = 0
  while j < 32
    xf[i * 32 + j] = em[t + j]
    j = j + 1
  end
  i = i + 1
end
nicemle4f(xf, sx, xo, 512)
"""
            b1 = bench_loop_pair("t25_mv_T1", lambda n: t25_setup + f"""
rep = 0
while rep < {n}
  matvec4s(w1, xo, a1, y1, 512, 512)
  katman4f(y1, c1, sx, xo, 512)
  matvec4s(w2, xo, a2, y2, 512, 512)
  katman4f(y2, c2, sx, xo, 512)
  matvec4s(w3, xo, a3, y3, 256, 512)
  cikti4f(y3, c3, sx, lg, 256)
  nicemle4f(xf, sx, xo, 512)
  rep = rep + 1
end
print(lg[0])
""", 401, td, cpus="7")
            report["benchmarks"]["t25_matvec4s_B1_T1_cpu7"] = b1
            print("BENCH t25_matvec4s_B1_T1_cpu7:", b1, flush=True)

            b1_t2 = bench_loop_pair("t25_mv_T2", lambda n: t25_setup + f"""
rep = 0
while rep < {n}
  matvec4s(w1, xo, a1, y1, 512, 512, 2)
  katman4f(y1, c1, sx, xo, 512)
  matvec4s(w2, xo, a2, y2, 512, 512, 2)
  katman4f(y2, c2, sx, xo, 512)
  matvec4s(w3, xo, a3, y3, 256, 512, 2)
  cikti4f(y3, c3, sx, lg, 256)
  nicemle4f(xf, sx, xo, 512)
  rep = rep + 1
end
print(lg[0])
""", 301, td, cpus="6,7")
            report["benchmarks"]["t25_matvec4s_B1_T2_cpu67"] = b1_t2
            print("BENCH t25_matvec4s_B1_T2_cpu67:", b1_t2, flush=True)

            # B=4 & B=8 matmul4s on real model.q15 layers (divide by B for per-token us!)
            for B in (2, 4, 8):
                mm_src = lambda n, B=B: f"""
pack w1[262144]
array a1[8192]
pack w2[262144]
array a2[8192]
pack w3[131072]
array a3[4096]
int8 xo[{B*512}]
array y1[{B*512}]
array y2[{B*512}]
array y3[{B*256}]
array c1[512]
array c2[512]
array c3[256]
array em[8192]
load("model.q15", "{q15_sha}", w1, a1, w2, a2, w3, a3, c1, c2, c3, em)
rep = 0
while rep < {n}
  matmul4s(w1, xo, a1, y1, 512, 512, {B})
  matmul4s(w2, xo, a2, y2, 512, 512, {B})
  matmul4s(w3, xo, a3, y3, 256, 512, {B})
  rep = rep + 1
end
print(y3[0])
"""
                bm = bench_loop_pair(f"t25_mm_B{B}", mm_src, 201 if B <= 4 else 121, td, cpus="7")
                bm["wall_us_per_tok"] = round(bm["wall_us"] / B, 2)
                bm["cpu_us_per_tok"] = round(bm["cpu_us"] / B, 2)
                report["benchmarks"][f"t25_matmul4s_B{B}_cpu7"] = bm
                print(f"BENCH t25_matmul4s_B{B}_cpu7:", bm, flush=True)

            # Real hybrid sparse t25: L1 dense + L2/L3 column-major smatvec4s!
            hyb_setup = f"""
pack w1[262144]
array a1[8192]
pack w2[262144]
array a2[8192]
pack w3[131072]
array a3[4096]
pack w1c[262144]
array a1c[8192]
pack w2c[262144]
array a2c[8192]
pack w3c[131072]
array a3c[4096]
array c1[512]
array c2[512]
array c3[256]
array em[8192]
array ctx[16]
array xf[512]
int8 xo[512]
array sx[1]
array y1[512]
array y2[512]
array y3[256]
array lg[256]
load("model.q15", "{q15_sha}", w1, a1, w2, a2, w3, a3, c1, c2, c3, em)
load("model_col.q15", "{col_sha}", w1c, a1c, w2c, a2c, w3c, a3c)
ctx[0]=199
ctx[1]=7
ctx[2]=32
ctx[3]=81
ctx[4]=21
ctx[5]=154
ctx[6]=15
ctx[7]=137
ctx[8]=242
ctx[9]=198
ctx[10]=218
ctx[11]=202
ctx[12]=227
ctx[13]=68
ctx[14]=187
ctx[15]=49
i = 0
while i < 16
  t = ctx[i] * 32
  j = 0
  while j < 32
    xf[i * 32 + j] = em[t + j]
    j = j + 1
  end
  i = i + 1
end
nicemle4f(xf, sx, xo, 512)
"""
            bh = bench_loop_pair("t25_hybrid_sparse", lambda n: hyb_setup + f"""
rep = 0
while rep < {n}
  matvec4s(w1, xo, a1, y1, 512, 512)
  katman4f(y1, c1, sx, xo, 512)
  smatvec4s(w2c, xo, a2c, y2, 512, 512)
  katman4f(y2, c2, sx, xo, 512)
  smatvec4s(w3c, xo, a3c, y3, 256, 512)
  cikti4f(y3, c3, sx, lg, 256)
  nicemle4f(xf, sx, xo, 512)
  rep = rep + 1
end
print(lg[0])
""", 401, td, cpus="7")
            report["benchmarks"]["t25_hybrid_sparse_cpu7"] = bh
            print("BENCH t25_hybrid_sparse_cpu7:", bh, flush=True)

            # B. Real numpy fp32 baseline on cpu 7
            try:
                os.sched_setaffinity(0, {7})
            except Exception:
                pass
            Zq = np.load(ROOT / "model_q.npz")
            E, W1, b1n, W2, b2n, W3, b3n = [Zq[k].astype(np.float32) for k in ("E", "W1", "b1", "W2", "b2", "W3", "b3")]
            W1t, W2t, W3t = np.ascontiguousarray(W1.T), np.ascontiguousarray(W2.T), np.ascontiguousarray(W3.T)
            idx = np.array([199,7,32,81,21,154,15,137,242,198,218,202,227,68,187,49], dtype=np.int64)
            x0 = E[idx].reshape(512)
            for _ in range(20):
                h = np.maximum(W1t @ x0 + b1n, 0)
                h = np.maximum(W2t @ h + b2n, 0)
                _ = W3t @ h + b3n
            c0 = time.process_time(); w0 = time.perf_counter()
            for _ in range(1000):
                h = np.maximum(W1t @ x0 + b1n, 0)
                h = np.maximum(W2t @ h + b2n, 0)
                _ = W3t @ h + b3n
            report["benchmarks"]["t25_numpy_fp32_cpu7"] = {
                "wall_us": round((time.perf_counter() - w0) / 1000 * 1e6, 2),
                "cpu_us": round((time.process_time() - c0) / 1000 * 1e6, 2),
            }
            print("BENCH t25_numpy_fp32_cpu7:", report["benchmarks"]["t25_numpy_fp32_cpu7"], flush=True)

            # C. Large DRAM-bound matrices now enabled by >65,536 array removal! (1024x2048 & 4096x4096!)
            for R, KK, reps in ((1024, 2048, 121), (2048, 4096, 31), (4096, 4096, 15)):
                bmv1 = bench_loop_pair(f"big_{R}x{KK}_T1", lambda n, R=R, KK=KK: f"""
pack w[{R*KK}]
array a[{R*KK//32}]
int8 x[{KK}]
array y[{R}]
rep = 0
while rep < {n}
  matvec4s(w, x, a, y, {R}, {KK})
  rep = rep + 1
end
print(y[0])
""", reps, td, cpus="7", rounds=3)
                bmv2 = bench_loop_pair(f"big_{R}x{KK}_T2", lambda n, R=R, KK=KK: f"""
pack w[{R*KK}]
array a[{R*KK//32}]
int8 x[{KK}]
array y[{R}]
rep = 0
while rep < {n}
  matvec4s(w, x, a, y, {R}, {KK}, 2)
  rep = rep + 1
end
print(y[0])
""", reps, td, cpus="6,7", rounds=3)
                bmm4 = bench_loop_pair(f"big_{R}x{KK}_B4_T1", lambda n, R=R, KK=KK: f"""
pack w[{R*KK}]
array a[{R*KK//32}]
int8 x[{4*KK}]
array y[{4*R}]
rep = 0
while rep < {n}
  matmul4s(w, x, a, y, {R}, {KK}, 4)
  rep = rep + 1
end
print(y[0])
""", max(5, reps // 2), td, cpus="7", rounds=3)
                bmm4["wall_us_per_tok"] = round(bmm4["wall_us"] / 4, 2)
                bmm4["cpu_us_per_tok"] = round(bmm4["cpu_us"] / 4, 2)
                # numpy fp32 ref on cpu 7
                Wn = np.random.default_rng(0).standard_normal((R, KK)).astype(np.float32)
                xn = np.random.default_rng(1).standard_normal(KK).astype(np.float32)
                for _ in range(3):
                    _ = Wn @ xn
                nt = 60 if R <= 1024 else 15
                c0 = time.process_time(); w0 = time.perf_counter()
                for _ in range(nt):
                    _ = Wn @ xn
                np_ms = {
                    "wall_us": round((time.perf_counter() - w0) / nt * 1e6, 2),
                    "cpu_us": round((time.process_time() - c0) / nt * 1e6, 2),
                    "matrix_mb": round(Wn.nbytes / 1e6, 2),
                }
                report["benchmarks"][f"matrix_{R}x{KK}"] = {
                    "q15_mv_T1_cpu7": bmv1,
                    "q15_mv_T2_cpu67": bmv2,
                    "q15_mm_B4_T1_cpu7": bmm4,
                    "numpy_fp32_cpu7": np_ms,
                }
                print(f"BENCH matrix_{R}x{KK}:", json.dumps(report["benchmarks"][f"matrix_{R}x{KK}"]), flush=True)
                del Wn, xn

            # D. Sparse smatvec4s scaling at real L2 (68% zero) and L3 (81% zero) on 1024x2048!
            for zero_pct in (0, 68, 81):
                inits = []
                for i in range(2048):
                    if (i % 100) >= zero_pct:
                        inits.append(f"x[{i}] = {(i % 120) + 1}")
                sp_src = lambda n, inits=inits: "\n".join([
                    "pack wc[2097152]", "array ac[65536]", "int8 x[2048]", "array y[1024]",
                    *inits, f"rep = 0", f"while rep < {n}",
                    "  smatvec4s(wc, x, ac, y, 1024, 2048)",
                    "  rep = rep + 1", "end", "print(y[0])",
                ]) + "\n"
                bsp = bench_loop_pair(f"sm_1024x2048_z{zero_pct}", sp_src, 61 if zero_pct else 25, td, cpus="7", rounds=3)
                report["benchmarks"][f"smatvec4s_1024x2048_zero{zero_pct}_cpu7"] = bsp
                print(f"BENCH smatvec4s_1024x2048_zero{zero_pct}:", bsp, flush=True)

            # E. MoE 8 experts x 512x512: top-2 vs all 8 dense!
            moe_all = bench_loop_pair("moe_all8", lambda n: f"""
pack wp[2097152]
array ap[65536]
int8 x[512]
array y[512]
rep = 0
while rep < {n}
  e = 0
  while e < 8
    matvec4e(wp, x, ap, y, 512, 512, e, 8)
    e = e + 1
  end
  rep = rep + 1
end
print(y[0])
""", 41, td, cpus="7")
            moe_top2 = bench_loop_pair("moe_top2", lambda n: f"""
pack wp[2097152]
array ap[65536]
int8 x[512]
array rt[8]
array ix[2]
array vl[2]
array y[512]
rt[0]=12
rt[1]=85
rt[2]=40
rt[3]=73
rt[4]=5
rt[5]=61
rt[6]=22
rt[7]=9
rep = 0
while rep < {n}
  topk(rt, ix, vl, 8, 2)
  matvec4e(wp, x, ap, y, 512, 512, ix[0], 8)
  matvec4e(wp, x, ap, y, 512, 512, ix[1], 8)
  rep = rep + 1
end
print(y[0])
""", 81, td, cpus="7")
            report["benchmarks"]["moe_8x512x512_cpu7"] = {
                "all8": moe_all,
                "top2": moe_top2,
                "speedup_wall_x": round(moe_all["wall_us"] / moe_top2["wall_us"], 3),
                "speedup_cpu_x": round(moe_all["cpu_us"] / moe_top2["cpu_us"], 3),
            }
            print("BENCH moe_8x512x512_cpu7:", report["benchmarks"]["moe_8x512x512_cpu7"], flush=True)

    report["loadavg_end"] = Path("/proc/loadavg").read_text().strip()
    out_p = ASSET_ROOT / "sonuc" / "arm64_v2_baseline.json"
    out_p.parent.mkdir(exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("=== SUMMARY JSON ===")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
