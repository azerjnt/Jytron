#!/usr/bin/env python3
"""Jytron v1.5 ARM64 pool barrier + pack + grain + prefetch diagnostic.

Measures the exact breakdown behind compiled jyc2 v1.4 B=8 (10.083 ms, 4 barriers/pass)
vs zero-barrier lab2 B=8 (5.270 ms) directly on live bq-uni-termux silicon!
Tests:
  1. Single-thread X-pack cost (4 x 32 KiB per pass)
  2. Pure barrier cost (4 barriers/pass, 0 compute):
       - spin=20k + unconditional FUTEX_WAKE (current jyc2.py)
       - spin=200k + sleepers-guarded FUTEX_WAKE (skip syscall when spinning!)
       - spin=1M + sleepers-guarded FUTEX_WAKE
  3. Full 4-layer 17.0 MiB B=8 b8_db_il with 4 real barriers/pass across spin & grain (8/16/32/64)
     AND interleaved TBL placement (tok=0,1,2,3 vs tok=0,2,4,6) + prfm distances!
  4. Full 4-layer 17.0 MiB B=4 b4_1r4t_db & B=1 mv_k2_dual with opt barrier!
  5. Optional 68.0 MiB cold-DRAM check (16x2048x4096 s64+half)!
"""
import json, struct, subprocess, sys, tempfile, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import jyasm as A
import jytron as J
import arm64_mm_lab as M
import arm64_mm_lab2 as M2

def add_w_i(d, n, imm): return 0x11000000 | ((imm & 0xFFF) << 10) | (n << 5) | d
def ldar_w(t, n): return 0x88DFFC00 | (n << 5) | t
def stlr_w(t, n): return 0x889FFC00 | (n << 5) | t
def ldaddal_w(s, n, t): return 0xB8E00000 | (s << 16) | (n << 5) | t
def movn0(d): return 0x12800000 | d  # movn wd, #0 -> -1
def str_w_o(t, n, o=0): return 0xB9000000 | ((o // 4) << 10) | (n << 5) | t
def ldr_w_o(t, n, o=0): return 0xB9400000 | ((o // 4) << 10) | (n << 5) | t
def cbnz_w(t, a, lab): a.f.append((len(a.w), lab, "cbz", t | 0x20))  # use explicit bcond below
def svc_futex_wake(a, addr_reg, cnt=8):
    a.e(A.mov(0, addr_reg)); a.e(A.movz(1, 129)); a.e(A.movz(2, cnt)); a.e(A.movz(3, 0))
    a.e(A.movz(8, 98)); a.e(A.SVC)
def svc_futex_wait(a, addr_reg, val_reg):
    a.e(A.mov(0, addr_reg)); a.e(A.movz(1, 128)); a.e(A.mov(2, val_reg)); a.e(A.movz(3, 0))
    a.e(A.movz(8, 98)); a.e(A.SVC)

def emit_b8_custom(a, lb, pf_mode="256_384", tbl_sched="0123", use_yield_pf=False):
    wW, wX, wP, wD, wR0, wR1, wK = 0, 1, 2, 3, 4, 5, 6
    wWp, wXp, wPp, wQ, wT1, wT2 = 7, 8, 9, 10, 16, 17
    wRowB, scRowB = 13, 14
    a.e(M.lsl_i(19, 18, 3))
    a.e(M.lsr_i(wRowB, wK, 1))
    a.e(M.lsr_i(scRowB, wK, 5))
    a.e(M.ldr_q_o(14, 28, 0))
    a.e(M.ldr_q_o(15, 28, 16))
    a.e(M.mul_x(9, wR0, wRowB)); a.e(A.add_r(wW, wW, 9))
    a.e(M.mul_x(9, wR0, scRowB)); a.e(A.add_r(wP, wP, 9))
    a.e(M.lsl_i(9, wR0, 3)); a.e(A.add_r(wD, wD, 9))
    a.label(lb + "r")
    a.e(A.cmp_r(wR0, wR1)); a.bcond(2, lb + "end")
    a.e(A.mov(wWp, wW)); a.e(A.mov(wPp, wP)); a.e(A.mov(wXp, wX))
    a.e(M.lsr_i(wQ, wK, 8))
    for rv in range(16, 24): a.e(M.eor16(rv, rv, rv))
    a.e(M.ldp_q(0, 1, wWp, 0))
    a.e(M.and16(4, 0, 15)); a.e(M.ushr4(5, 0)); a.e(M.and16(6, 1, 15)); a.e(M.ushr4(7, 1))
    a.e(M.tbl(4, 14, 4)); a.e(M.tbl(5, 14, 5)); a.e(M.tbl(6, 14, 6)); a.e(M.tbl(7, 14, 7))
    a.e(M.ldr_d_o(12, wPp, 0)); a.e(M.fcvtl4s(12, 12)); a.e(A.add_i(wPp, wPp, 8))
    tbl_toks = (0, 1, 2, 3) if tbl_sched == "0123" else (0, 2, 4, 6)
    a.label(lb + "q")
    if pf_mode == "256_384":
        a.e(M.prfm_s(1, wWp, 256)); a.e(M.prfm_s(1, wWp, 384))
    elif pf_mode == "keep_256_512":
        a.e(M.prfm_s(0, wWp, 256)); a.e(M.prfm_s(0, wWp, 512))
    elif pf_mode == "strm_512":
        a.e(M.prfm_s(1, wWp, 512))
    elif pf_mode == "keep_128_256":
        a.e(M.prfm_s(0, wWp, 128)); a.e(M.prfm_s(0, wWp, 256))
    for si in range(4):
        cur = 4 if (si & 1) == 0 else 8
        nxt = 8 if (si & 1) == 0 else 4
        if si < 3:
            a.e(M.ldp_q(0, 1, wWp, 32 * (si + 1)))
            a.e(M.and16(nxt, 0, 15)); a.e(M.ushr4(nxt + 1, 0))
            a.e(M.and16(nxt + 2, 1, 15)); a.e(M.ushr4(nxt + 3, 1))
        for tok in range(8):
            bo = 64 * tok
            a.e(M.ldp_q(0, 1, wXp, bo)); a.e(M.ldp_q(2, 3, wXp, bo + 32))
            if si < 3 and tok in tbl_toks:
                ti = tbl_toks.index(tok)
                a.e(M.tbl(nxt + ti, 14, nxt + ti))
            a.e(M.eor16(24 + tok, 24 + tok, 24 + tok))
            a.e(M.sdot(24 + tok, cur, 0)); a.e(M.sdot(24 + tok, cur + 1, 1))
            a.e(M.sdot(24 + tok, cur + 2, 2)); a.e(M.sdot(24 + tok, cur + 3, 3))
        if tbl_sched == "0246_sc":
            for tok in range(8):
                a.e(M.scvtf4s(24 + tok, 24 + tok))
                a.e(M.fmla4s_e(16 + tok, 24 + tok, 12, si))
        else:
            for tok in range(8): a.e(M.scvtf4s(24 + tok, 24 + tok))
            for tok in range(8): a.e(M.fmla4s_e(16 + tok, 24 + tok, 12, si))
        a.e(A.add_i(wXp, wXp, 512))
    a.e(A.add_i(wWp, wWp, 128))
    a.e(M.subs_i(wQ, wQ, 1)); a.bcond(0, lb + "qd")
    a.e(M.ldp_q(0, 1, wWp, 0))
    a.e(M.and16(4, 0, 15)); a.e(M.ushr4(5, 0)); a.e(M.and16(6, 1, 15)); a.e(M.ushr4(7, 1))
    a.e(M.tbl(4, 14, 4)); a.e(M.tbl(5, 14, 5)); a.e(M.tbl(6, 14, 6)); a.e(M.tbl(7, 14, 7))
    a.e(M.ldr_d_o(12, wPp, 0)); a.e(M.fcvtl4s(12, 12)); a.e(A.add_i(wPp, wPp, 8))
    a.b(lb + "q")
    a.label(lb + "qd")
    a.e(A.mov(wT2, wD))
    for tok in range(8):
        M.emit_fin_store(a, 16 + tok, wT1, wT2)
        if tok < 7: a.e(A.add_r(wT2, wT2, 19))
    a.e(A.add_r(wW, wW, wRowB)); a.e(A.add_r(wP, wP, scRowB)); a.e(A.add_i(wD, wD, 8))
    a.e(A.add_i(wR0, wR0, 1)); a.b(lb + "r")
    a.label(lb + "end")

def build_pool_diag_elf(path, mode, R, K, L, passes, B=8, grain=16, spin=20000, guard_wake=False, do_pack=False,
                        pf_mode="256_384", tbl_sched="0123", nthreads=8, spin_only=False):
    """Real persistent futex pool (exact jyc2.py pool protocol) with configurable spin/wake/pack/kernel."""
    w_bytes = R * K // 2
    sc_bytes = R * (K // 64) * 2
    layer_stride = (w_bytes + sc_bytes + 4095) & ~4095
    pool_off = 4096
    stk_base = 8192
    off_xraw = (stk_base + nthreads * 16384 + 4095) & ~4095
    off_xbuf = (off_xraw + B * K + 4095) & ~4095
    off_y = (off_xbuf + B * K + 4095) & ~4095
    off_w = (off_y + B * R * 8 + 4095) & ~4095
    arena_sz = off_w + L * layer_stride
    # Pool layout at [pool_off]:
    #   +0: gen (u32), +4: rem (u32), +8: sleepers (u32), +12: chunk_ctr (u32),
    #   +16: w_base (u64), +24: sc_base (u64), +32: stop (u32)

    a = A.Asm()
    M.emit_mmap(a, arena_sz, 28)
    tab_b = bytes([v & 0xFF for v in J.TABLO])
    for i in range(0, 16, 8):
        M.load_imm(a, 0, int.from_bytes(tab_b[i:i+8], "little")); a.e(M.str_o(0, 28, i))
    M.load_imm(a, 0, 0x0F0F0F0F0F0F0F0F)
    a.e(M.str_o(0, 28, 16)); a.e(M.str_o(0, 28, 24))
    # Fill Xraw & Xbuf
    if mode != "sync_only":
        M.load_imm(a, 0, off_xraw); a.e(A.add_r(0, 0, 28))
        M.load_imm(a, 1, off_xbuf); a.e(A.add_r(1, 1, 28))
        M.load_imm(a, 2, (B * K) // 8)
        M.load_imm(a, 3, 0x11223344F5E6D708)
        a.label("fx"); a.e(M.str_post_x(3, 0)); a.e(M.str_post_x(3, 1)); a.e(M.subs_i(2, 2, 1)); a.bcond(1, "fx")
        # Touch first page of every layer so mmap page-faults happen BEFORE timing loop
        M.load_imm(a, 20, off_w); a.e(A.add_r(20, 20, 28)); a.e(A.movz(21, 0))
        pat = 0xD2A460E18539C627
        sc_pat = struct.unpack("<Q", struct.pack("<4e", 0.0625, 0.125, -0.09375, 0.15625))[0]
        a.label("fl")
        a.e(A.mov(0, 20)); M.load_imm(a, 1, w_bytes // 8); M.load_imm(a, 2, pat)
        a.label("fw"); a.e(M.str_post_x(2, 0)); a.e(M.subs_i(1, 1, 1)); a.bcond(1, "fw")
        M.load_imm(a, 1, sc_bytes // 8); M.load_imm(a, 2, sc_pat)
        a.label("fs"); a.e(M.str_post_x(2, 0)); a.e(M.subs_i(1, 1, 1)); a.bcond(1, "fs")
        M.load_imm(a, 0, layer_stride); a.e(A.add_r(20, 20, 0))
        a.e(A.add_i(21, 21, 1)); a.e(A.cmp_i(21, L)); a.bcond(3, "fl")

    M.load_imm(a, 19, pool_off); a.e(A.add_r(19, 19, 28))
    a.e(str_w_o(31, 19, 0)); a.e(str_w_o(31, 19, 4)); a.e(str_w_o(31, 19, 8)); a.e(str_w_o(31, 19, 32))

    # Spawn nthreads-1 persistent workers (matching jyc2.py flags 0x050F00!)
    if mode != "pack_only" and nthreads > 1:
        a.e(A.movz(20, 0))  # my_gen = 0
        for tid in range(1, nthreads):
            M.load_imm(a, 1, stk_base + tid * 16384 + 16384 - 64); a.e(A.add_r(1, 1, 28))
            M.load_imm(a, 0, 0x050F00)
            a.e(A.movz(2, 0)); a.e(A.movz(3, 0)); a.e(A.movz(4, 0))
            a.e(A.movz(8, 220)); a.e(A.SVC)
            a.cbz(0, "pw_entry")

    # --- MAIN LOOP: passes x L layers ---
    a.e(A.movz(23, 0))  # pass
    a.label("mp")
    a.e(A.movz(24, 0))  # layer
    M.load_imm(a, 25, off_w); a.e(A.add_r(25, 25, 28))
    a.label("ml")

    if do_pack or mode == "pack_only":
        # Exact jyc2.py 64w-group B=8 packer (single-threaded!)
        M.load_imm(a, 3, off_xraw); a.e(A.add_r(3, 3, 28))
        M.load_imm(a, 8, off_xbuf); a.e(A.add_r(8, 8, 28))
        M.load_imm(a, 1, K); M.load_imm(a, 7, K // 64)
        a.e(A.movz(10, 0))
        a.label("pk8g")
        a.e(M.lsl_i(11, 10, 6)); a.e(A.add_r(12, 3, 11))
        for tok in range(B):
            a.e(M.ldp_q(0, 1, 12, 0)); a.e(M.stp_q(0, 1, 8, 0))
            a.e(M.ldp_q(0, 1, 12, 32)); a.e(M.stp_q(0, 1, 8, 32))
            a.e(A.add_i(8, 8, 64))
            if tok < B - 1: a.e(A.add_r(12, 12, 1))
        a.e(A.add_i(10, 10, 1)); a.e(A.cmp_r(10, 7)); a.bcond(3, "pk8g")

    if mode != "pack_only":
        # Dispatch layer to pool
        a.e(M.str_o(25, 19, 16))
        M.load_imm(a, 0, w_bytes); a.e(A.add_r(0, 25, 0)); a.e(M.str_o(0, 19, 24))
        a.e(str_w_o(31, 19, 12))  # chunk_ctr = 0
        if nthreads > 1:
            a.e(A.movz(0, nthreads - 1)); a.e(str_w_o(0, 19, 4))  # rem = nthreads - 1
            a.e(M.dmb_ish())
            a.e(A.add_i(13, 19, 0))
            a.e(ldar_w(10, 13)); a.e(add_w_i(10, 10, 1)); a.e(stlr_w(10, 13))
            if guard_wake:
                a.e(M.dmb_ish())
                a.e(ldr_w_o(11, 19, 8))  # sleepers (ordered strictly AFTER gen++!)
                a.cbz(11, "skip_wk")
                svc_futex_wake(a, 13, 8)
                a.label("skip_wk")
            else:
                svc_futex_wake(a, 13, 8)
        a.bl("do_work")
        if nthreads > 1:
            a.e(A.add_i(13, 19, 4))  # &rem
            a.label("mw")
            M.load_imm(a, 15, spin)
            a.label("mws")
            a.e(ldar_w(2, 13)); a.cbz(2, "mwd")
            a.e(M.yield_i())
            a.e(M.subs_i(15, 15, 1)); a.bcond(1, "mws")
            if spin_only:
                a.b("mw")
            svc_futex_wait(a, 13, 2)
            a.b("mw")
            a.label("mwd")
            a.e(M.dmb_ish())

    M.load_imm(a, 0, layer_stride); a.e(A.add_r(25, 25, 0))
    a.e(A.add_i(24, 24, 1)); a.e(A.cmp_i(24, L)); a.bcond(3, "ml")
    a.e(A.add_i(23, 23, 1)); M.load_imm(a, 0, passes); a.e(A.cmp_r(23, 0)); a.bcond(3, "mp")

    # Clean exit (exit_group terminates all workers!)
    M.load_imm(a, 0, off_y); a.e(A.add_r(0, 0, 28)); a.e(M.ldr_o(0, 0, 0)); M.emit_print_i64(a, 0)
    a.e(A.movz(0, 0)); a.e(A.movz(8, 94)); a.e(A.SVC)

    # --- WORKER LOOP ---
    if mode != "pack_only" and nthreads > 1:
        a.label("pw_entry")
        a.e(A.add_i(13, 19, 0))  # &gen
        a.label("pw_lp")
        M.load_imm(a, 15, spin)
        a.label("pw_sp")
        a.e(ldar_w(21, 13)); a.e(A.cmp_r(21, 20)); a.bcond(1, "pw_go")
        a.e(M.yield_i())
        a.e(M.subs_i(15, 15, 1)); a.bcond(1, "pw_sp")
        if spin_only:
            a.b("pw_lp")
        if guard_wake:
            a.e(A.movz(0, 1)); a.e(A.add_i(1, 19, 8)); a.e(ldaddal_w(0, 1, 2))
            a.e(M.dmb_ish())
            a.e(ldar_w(21, 13)); a.e(A.cmp_r(21, 20)); a.bcond(0, "pw_slp")
            a.e(movn0(0)); a.e(A.add_i(1, 19, 8)); a.e(ldaddal_w(0, 1, 2))
            a.b("pw_go")
            a.label("pw_slp")
            svc_futex_wait(a, 13, 20)
            a.e(movn0(0)); a.e(A.add_i(1, 19, 8)); a.e(ldaddal_w(0, 1, 2))
        else:
            svc_futex_wait(a, 13, 20)
        a.b("pw_lp")
        a.label("pw_go")
        a.e(A.mov(20, 21))
        a.e(M.dmb_ish())
        a.bl("do_work")
        a.e(M.dmb_ish())
        a.e(A.add_i(3, 19, 4))  # &rem
        a.e(movn0(0)); a.e(ldaddal_w(0, 3, 1))
        if not spin_only:
            a.e(A.cmp_i(1, 1)); a.bcond(1, "pw_entry")
            if guard_wake:
                # Main is usually spinning too; waking 1 is rare & harmless only when main slept
                pass
            svc_futex_wake(a, 3, 1)
        a.b("pw_entry")

    # --- WORK BODY ---
    a.label("do_work")
    if mode == "sync_only":
        a.e(A.RET)
    else:
        a.e(0xA9BF7BF3)  # stp x19, x30, [sp, #-16]!
        a.label("wk_lp")
        M.load_imm(a, 0, grain); a.e(A.add_i(1, 19, 12)); a.e(M.ldadd_w(0, 1, 4))
        M.load_imm(a, 9, R); a.e(A.cmp_r(4, 9)); a.bcond(2, "wk_done")
        a.e(A.add_i(5, 4, grain)); a.e(A.cmp_r(5, 9)); a.bcond(9, "wk_mc"); a.e(A.mov(5, 9)); a.label("wk_mc")
        a.e(M.ldr_o(0, 19, 16))
        M.load_imm(a, 1, off_xbuf); a.e(A.add_r(1, 1, 28))
        a.e(M.ldr_o(2, 19, 24))
        M.load_imm(a, 3, off_y); a.e(A.add_r(3, 3, 28))
        M.load_imm(a, 6, K); M.load_imm(a, 18, R)
        a.e(0xA9BE53F3)  # stp x19, x20, [sp, #-32]!
        if mode == "b8":
            emit_b8_custom(a, f"k{len(a.w)}", pf_mode=pf_mode, tbl_sched=tbl_sched)
        elif mode == "b4":
            M2.emit_mm2(a, "b4_1r4t_db", f"k{len(a.w)}")
        elif mode == "mv":
            M2._ORIG_EMIT_MM(a, "mv_k2_dual", f"k{len(a.w)}")
        a.e(0xA8C253F3)  # ldp x19, x20, [sp], #32
        a.b("wk_lp")
        a.label("wk_done")
        a.e(0xA8C17BF3)  # ldp x19, x30, [sp], #16
        a.e(A.RET)

    a.link()
    A.write_elf(a.w, str(path))

def main():
    if "--emu" in sys.argv:
        import arm64_emu as E
        with tempfile.TemporaryDirectory() as td:
            elf = Path(td) / "d.elf"
            build_pool_diag_elf(elf, "b8", 32, 256, 2, 1, B=8, grain=16, nthreads=1, do_pack=True)
            em = E.AArch64Emu(str(elf), cwd=td)
            rc = em.run()
            print("EMU POOL DIAG OK rc=", rc, "out=", em.stdout.decode().strip())
        return
    R, K, L = 2048, 4096, 4
    out = {}
    with tempfile.TemporaryDirectory(prefix="jy_pdiag_") as td:
        d = Path(td)
        def bench(tag, pa, pb, **kw):
            ea, eb = d / f"a_{tag}.elf", d / f"b_{tag}.elf"
            build_pool_diag_elf(ea, passes=pa, **kw)
            build_pool_diag_elf(eb, passes=pb, **kw)
            cs = kw.get("cpus", "0-7")
            subprocess.run(["taskset", "-c", cs, str(ea)], check=True, stdout=subprocess.DEVNULL)
            ts = []
            for _ in range(5):
                t0 = time.perf_counter(); subprocess.run(["taskset", "-c", cs, str(ea)], check=True, stdout=subprocess.DEVNULL); t1 = time.perf_counter()
                t2 = time.perf_counter(); subprocess.run(["taskset", "-c", cs, str(eb)], check=True, stdout=subprocess.DEVNULL); t3 = time.perf_counter()
                ts.append(((t3 - t2) - (t1 - t0)) * 1000.0 / (pb - pa))
            ts.sort()
            out[tag] = {"median_ms": round(ts[2], 3), "min_ms": round(ts[0], 3), "max_ms": round(ts[-1], 3)}
            print(f"  DIAG {tag:34s}: {ts[2]:6.3f} ms [{ts[0]:.3f},{ts[-1]:.3f}]", flush=True)

        # Remove non-build kwarg cpus cleanly via helper
        def run_c(tag, pa, pb, cpus="0-7", **kw):
            ea, eb = d / f"a_{tag}.elf", d / f"b_{tag}.elf"
            build_pool_diag_elf(ea, passes=pa, **kw)
            build_pool_diag_elf(eb, passes=pb, **kw)
            subprocess.run(["taskset", "-c", cpus, str(ea)], check=True, stdout=subprocess.DEVNULL)
            ts = []
            for _ in range(5):
                t0 = time.perf_counter(); subprocess.run(["taskset", "-c", cpus, str(ea)], check=True, stdout=subprocess.DEVNULL); t1 = time.perf_counter()
                t2 = time.perf_counter(); subprocess.run(["taskset", "-c", cpus, str(eb)], check=True, stdout=subprocess.DEVNULL); t3 = time.perf_counter()
                ts.append(((t3 - t2) - (t1 - t0)) * 1000.0 / (pb - pa))
            ts.sort()
            out[tag] = {"median_ms": round(ts[2], 3), "min_ms": round(ts[0], 3), "max_ms": round(ts[-1], 3)}
            print(f"  DIAG {tag:34s}: {ts[2]:6.3f} ms [{ts[0]:.3f},{ts[-1]:.3f}]", flush=True)

        # 1. Pure pack cost (4x32 KiB per pass)
        run_c("pack_only_B8_4L", 20, 120, mode="pack_only", R=R, K=K, L=L, B=8, do_pack=True, nthreads=1, cpus="7")
        # 2. Pure 4-barrier sync cost
        run_c("sync_20k_uncond",  20, 120, mode="sync_only", R=R, K=K, L=L, B=8, spin=20000, guard_wake=False)
        run_c("sync_200k_guard",  20, 120, mode="sync_only", R=R, K=K, L=L, B=8, spin=200000, guard_wake=True)
        run_c("sync_spin_only",   20, 120, mode="sync_only", R=R, K=K, L=L, B=8, spin=200000, guard_wake=True, spin_only=True)
        # 3. Full 4-layer 17 MiB B=8 b8_db_il (real 4 barriers/pass!)
        run_c("b8_20k_uncond_pk_g16",  2, 8, mode="b8", R=R, K=K, L=L, B=8, grain=16, spin=20000, guard_wake=False, do_pack=True)
        run_c("b8_200k_guard_pk_g16",  2, 8, mode="b8", R=R, K=K, L=L, B=8, grain=16, spin=200000, guard_wake=True, do_pack=True)
        run_c("b8_200k_guard_nopk_g16",2, 8, mode="b8", R=R, K=K, L=L, B=8, grain=16, spin=200000, guard_wake=True, do_pack=False)
        run_c("b8_spin_only_pk_g16",   2, 8, mode="b8", R=R, K=K, L=L, B=8, grain=16, spin=200000, guard_wake=True, do_pack=True, spin_only=True)
        run_c("b8_200k_guard_pk_g8",   2, 8, mode="b8", R=R, K=K, L=L, B=8, grain=8,  spin=200000, guard_wake=True, do_pack=True)
        run_c("b8_200k_guard_pk_g32",  2, 8, mode="b8", R=R, K=K, L=L, B=8, grain=32, spin=200000, guard_wake=True, do_pack=True)
        run_c("b8_200k_guard_pk_g64",  2, 8, mode="b8", R=R, K=K, L=L, B=8, grain=64, spin=200000, guard_wake=True, do_pack=True)
        # 4. Prefetch + TBL schedule tweaks on B=8
        run_c("b8_pf_keep256_512",     2, 8, mode="b8", R=R, K=K, L=L, B=8, grain=16, spin=200000, guard_wake=True, do_pack=False, pf_mode="keep_256_512")
        run_c("b8_pf_strm512",         2, 8, mode="b8", R=R, K=K, L=L, B=8, grain=16, spin=200000, guard_wake=True, do_pack=False, pf_mode="strm_512")
        run_c("b8_pf_keep128_256",     2, 8, mode="b8", R=R, K=K, L=L, B=8, grain=16, spin=200000, guard_wake=True, do_pack=False, pf_mode="keep_128_256")
        run_c("b8_tbl_0246",           2, 8, mode="b8", R=R, K=K, L=L, B=8, grain=16, spin=200000, guard_wake=True, do_pack=False, tbl_sched="0246")
        # 5. B=4 & B=1 with guard vs uncond
        run_c("b4_20k_uncond_g32",     2, 8, mode="b4", R=R, K=K, L=L, B=4, grain=32, spin=20000, guard_wake=False, do_pack=True)
        run_c("b4_200k_guard_g16",     2, 8, mode="b4", R=R, K=K, L=L, B=4, grain=16, spin=200000, guard_wake=True, do_pack=True)
        run_c("b4_spin_only_g16",      2, 8, mode="b4", R=R, K=K, L=L, B=4, grain=16, spin=200000, guard_wake=True, do_pack=True, spin_only=True)
        run_c("mv_20k_uncond_g32",     2, 10, mode="mv", R=R, K=K, L=L, B=1, grain=32, spin=20000, guard_wake=False, do_pack=False)
        run_c("mv_200k_guard_g16",     2, 10, mode="mv", R=R, K=K, L=L, B=1, grain=16, spin=200000, guard_wake=True, do_pack=False)
        run_c("mv_spin_only_g32",      2, 10, mode="mv", R=R, K=K, L=L, B=1, grain=32, spin=200000, guard_wake=True, do_pack=False, spin_only=True)
    print("=== POOL_DIAG_JSON ===")
    print(json.dumps(out, indent=2))

if __name__ == "__main__":
    main()
