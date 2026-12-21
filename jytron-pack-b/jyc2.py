import sys
import jytron as J
import jyasm as A
import jyc
import jyyk as Y
from jyc import print_int, load_imm, BIN, CMP

NREG = 8

from jybw4 import sdot, and16, ushr4, tbl, ld1_1, movi_imm, eor16, addv_s, subs_i
from jybw import add4s, ld1x4
from jysha import ldr_q, str_q
def ldrsb_r(t, n, m): return 0x38A06800 | (m << 16) | (n << 5) | t
def and31(d, n): return 0x92401000 | (n << 5) | d
def smov_x(d, n): return 0x4E042C00 | (n << 5) | d
assert ldrsb_r(0, 1, 2) == 0x38A26820 and and31(0, 1) == 0x92401020 and smov_x(0, 1) == 0x4E042C20

def movn0(r): return 0x92800000 | r
def lsr_i(d, n, k): return 0xD340FC00 | (k << 16) | (n << 5) | d
def lsl_i(d, n, k): return 0xD3400000 | (((64 - k) % 64) << 16) | ((63 - k) << 10) | (n << 5) | d
def and15(d, n): return 0x92400C00 | (n << 5) | d
def and1(d, n): return 0x92400000 | (n << 5) | d
def lslv(d, n, m): return 0x9AC02000 | (m << 16) | (n << 5) | d
def lsrv(d, n, m): return 0x9AC02400 | (m << 16) | (n << 5) | d
def bic(d, n, m): return 0x8A200000 | (m << 16) | (n << 5) | d
def orr_r(d, n, m): return 0xAA000000 | (m << 16) | (n << 5) | d
def ldrb_r(t, n, m): return 0x38606800 | (m << 16) | (n << 5) | t
def strb_r(t, n, m): return 0x38206800 | (m << 16) | (n << 5) | t
assert lsr_i(0, 1, 5) == 0xD345FC20 and lsl_i(0, 1, 4) == 0xD37CEC20
assert and15(0, 1) == 0x92400C20 and and1(0, 1) == 0x92400020
assert lslv(0, 1, 2) == 0x9AC22020 and lsrv(0, 1, 2) == 0x9AC22420
assert bic(0, 1, 2) == 0x8A220020 and orr_r(0, 1, 2) == 0xAA020020
assert ldrb_r(0, 1, 2) == 0x38626820 and strb_r(0, 1, 2) == 0x38226820

def pidx(a, i, off):
    a.e(lsr_i(13, i, 5)); a.e(lsl_i(13, 13, 4))
    a.e(and15(14, i)); a.e(A.add_r(13, 13, 14))
    a.e(lsr_i(15, i, 4)); a.e(and1(15, 15)); a.e(lsl_i(15, 15, 2))
    load_imm(a, 14, off); a.e(A.add_r(14, 14, 28))

def ldr_x(t, n, m): return 0xF8607800 | (m << 16) | (n << 5) | t
def str_x(t, n, m): return 0xF8207800 | (m << 16) | (n << 5) | t
def ldr_x_b_tmp(t, n, m): return 0xF8606800 | (m << 16) | (n << 5) | t
def str_x_b_tmp(t, n, m): return 0xF8206800 | (m << 16) | (n << 5) | t
assert ldr_x(0, 1, 2) == 0xF8627820 and str_x(0, 1, 2) == 0xF8227820

def tmp(vs):
    for r in range(8):
        if r not in vs:
            return r
    raise ValueError("ifade cok karmasik")

def ld1r4s(t, n): return 0x4D40C800 | (n << 5) | t
def mla4s(d, n, m): return 0x4EA09400 | (m << 16) | (n << 5) | d
def mul_x(d, n, m): return 0x9B007C00 | (m << 16) | (n << 5) | d
def str_post_x(t, n): return 0xF8008400 | (n << 5) | t
assert ld1r4s(0, 1) == 0x4D40C820 and mla4s(0, 1, 2) == 0x4EA29420
assert mul_x(0, 1, 2) == 0x9B027C20 and str_post_x(0, 1) == 0xF8008420

def str_o(t, n, o): return 0xF9000000 | ((o // 8) << 10) | (n << 5) | t
def ldr_o(t, n, o): return 0xF9400000 | ((o // 8) << 10) | (n << 5) | t
def ldr_w(t, n, o): return 0xB9400000 | ((o // 4) << 10) | (n << 5) | t
def ldadd_x(s, n, t): return 0xF8200000 | (s << 16) | (n << 5) | t
def ldaddal_w(s, n, t): return 0xB8E00000 | (s << 16) | (n << 5) | t
def ldar_w(t, n): return 0x88DFFC00 | (n << 5) | t
def stlr_w(t, n): return 0x889FFC00 | (n << 5) | t
def str_w_o(t, n, off): return 0xB9000000 | ((off // 4) << 10) | (n << 5) | t
def add_w_i(d, n, i): return 0x11000000 | (i << 10) | (n << 5) | d
def yield_i(): return 0xD503203F
DMB_ISH = 0xD5033BBF
assert str_o(0, 1, 0) == 0xF9000020 and ldr_o(0, 1, 0) == 0xF9400020 and ldr_o(0, 1, 8) == 0xF9400420
assert ldr_w(0, 1, 0) == 0xB9400020 and ldadd_x(0, 2, 1) == 0xF8200041

def ld1r8h(t, n): return 0x4D40C400 | (n << 5) | t
def ldr_d_o(t, n, o=0): return 0xFD400000 | ((o // 8) << 10) | (n << 5) | t
def ldr_h_o(t, n, o=0): return 0x7D400000 | ((o // 2) << 10) | (n << 5) | t
def fcvts_h(d, n): return 0x1EE24000 | (n << 5) | d
def ins_h(d, idx, rn): return 0x4E001C00 | (((idx << 2) | 2) << 16) | (rn << 5) | d
def prfm_keep(n, off=0): return 0xF9800000 | ((off // 8) << 10) | (n << 5)
def ldrh_r(t, n, m): return 0x78607800 | (m << 16) | (n << 5) | t
def strh_r(t, n, m): return 0x78207800 | (m << 16) | (n << 5) | t
assert ldr_d_o(0, 1) == 0xFD400020 and ldrh_r(0, 1, 2) == 0x78627820 and strh_r(0, 1, 2) == 0x78227820
def fcvtl4s(d, n): return 0x0E217800 | (n << 5) | d
def scvtf4s(d, n): return 0x4E21D800 | (n << 5) | d
def fmul4s(d, n, m): return 0x6E20DC00 | (m << 16) | (n << 5) | d
def fadd4s(d, n, m): return 0x4E20D400 | (m << 16) | (n << 5) | d
def faddp4s(d, n, m): return 0x6E20D400 | (m << 16) | (n << 5) | d
def faddps(d, n): return 0x7E30D800 | (n << 5) | d
def fcvtns_w(d, n): return 0x1E200000 | (n << 5) | d
def sxtw_x(d, n): return 0x93407C00 | (n << 5) | d

def sc_ldf(a, s, d, p):
    a.e(ld1r8h(s, p)); a.e(fcvtl4s(s, s)); a.e(scvtf4s(d, d)); a.e(fmul4s(d, d, s))

def sc_fin(a, rt):
    a.e(faddp4s(20, 20, 20)); a.e(faddps(20, 20)); a.e(fcvtns_w(rt, 20)); a.e(sxtw_x(rt, rt))


def _fp(base, d, n, m=0): return base | (m << 16) | (n << 5) | d
def fmul_s(d, n, m): return _fp(0x1E200800, d, n, m)
def fdiv_s(d, n, m): return _fp(0x1E201800, d, n, m)
def fadd_s(d, n, m): return _fp(0x1E202800, d, n, m)
def fmax_s(d, n, m): return _fp(0x1E204800, d, n, m)
def fmin_s(d, n, m): return _fp(0x1E205800, d, n, m)
def fabs_s(d, n): return _fp(0x1E20C000, d, n)
def fcmp_s(n, m): return 0x1E202000 | (m << 16) | (n << 5)
def fcmp0_s(n): return 0x1E202008 | (n << 5)
def scvtf_sw(d, n): return _fp(0x1E220000, d, n)
def fmov_sw(d, n): return _fp(0x1E270000, d, n)
def fmov_ws(d, n): return _fp(0x1E260000, d, n)
def ldr_s_o(t, n, o): return 0xBD400000 | ((o // 4) << 10) | (n << 5) | t
def ldr_w_r(t, n, m): return 0xB8606800 | (m << 16) | (n << 5) | t
def ldr_s_r(t, n, m): return 0xBC606800 | (m << 16) | (n << 5) | t

def fsub_s(d, n, m): return _fp(0x1E203800, d, n, m)
def fmla4s(d, n, m): return 0x4E20CC00 | (m << 16) | (n << 5) | d
def fmla4s_e(d, n, m, idx): return 0x4F801000 | ((idx & 1) << 21) | ((m >> 4) << 20) | ((m & 15) << 16) | ((idx >> 1) << 11) | (n << 5) | d
def fmul4s_e(d, n, m, idx): return 0x4F809000 | ((idx & 1) << 21) | ((m >> 4) << 20) | ((m & 15) << 16) | ((idx >> 1) << 11) | (n << 5) | d
def ldp_q(t1, t2, n, off): return 0xAD400000 | (((off // 16) & 0x7F) << 15) | (t2 << 10) | (n << 5) | t1
def stp_q(t1, t2, n, off): return 0xAD000000 | (((off // 16) & 0x7F) << 15) | (t2 << 10) | (n << 5) | t1
def ld2_4s(t, n): return 0x4C408800 | (n << 5) | t
def uzp1_8h(d, n, m): return 0x4E401800 | (m << 16) | (n << 5) | d
def dup4s_w(d, n): return 0x4E040C00 | (n << 5) | d
def sxtl8h(d, n): return 0x0F08A400 | (n << 5) | d
def sxtl2_8h(d, n): return 0x4F08A400 | (n << 5) | d
def sxtl4s(d, n): return 0x0F10A400 | (n << 5) | d
def sxtl2_4s(d, n): return 0x4F10A400 | (n << 5) | d
def str_s_o(t, n, o): return 0xBD000000 | ((o // 4) << 10) | (n << 5) | t
def ldr_q_r(t, n, m): return 0x3CE06800 | (m << 16) | (n << 5) | t
def str_q_r(t, n, m): return 0x3CA06800 | (m << 16) | (n << 5) | t
def str_s_r(t, n, m): return 0xBC206800 | (m << 16) | (n << 5) | t
def umulh(d, n, m): return 0x9BC07C00 | (m << 16) | (n << 5) | d
def fcvtzs_w(d, n): return 0x1E380000 | (n << 5) | d
def cset_gt(d): return A.cset(d, A.GT)
def mov_s(d, n): return 0x1E204000 | (n << 5) | d
def ldr_sb_r(t, n, m): return ldrsb_r(t, n, m)
def fmov_sx(d, n): return 0x9E270000 | (n << 5) | d
def scvtf_sx(d, n): return 0x9E220000 | (n << 5) | d
def and63(d, n): return 0x92401400 | (n << 5) | d
def fadd_d(d, n, m): return _fp(0x1E602800, d, n, m)
def fsub_d(d, n, m): return _fp(0x1E603800, d, n, m)
def fmul_d(d, n, m): return _fp(0x1E600800, d, n, m)
def fdiv_d(d, n, m): return _fp(0x1E601800, d, n, m)
def fneg_d(d, n): return _fp(0x1E614000, d, n)
def fabs_d(d, n): return _fp(0x1E60C000, d, n)
def fmov_dd(d, n): return _fp(0x1E604000, d, n)
def fmov_dx(d, n): return _fp(0x9E670000, d, n)
def fmov_xd(d, n): return _fp(0x9E660000, d, n)
def scvtf_dx(d, n): return _fp(0x9E620000, d, n)
def fcvtzs_xd(d, n): return _fp(0x9E780000, d, n)
def fcvtns_xd(d, n): return _fp(0x9E600000, d, n)
def fcmp_d(n, m): return 0x1E602000 | (m << 16) | (n << 5)
def fcmp0_d(n): return 0x1E602008 | (n << 5)
def add_sp_x(d, n, m): return 0x8B206000 | (m << 16) | (n << 5) | d
def sub_sp_x(d, n, m): return 0xCB206000 | (m << 16) | (n << 5) | d
def _sp_add(a, imm):
    if imm == 0:
        return
    if imm <= 4000:
        a.e(A.add_i(31, 31, imm))
    else:
        load_imm(a, 17, imm)
        a.e(add_sp_x(31, 31, 17))
def _sp_sub(a, imm):
    if imm == 0:
        return
    if imm <= 4000:
        a.e(A.sub_i(31, 31, imm))
    else:
        load_imm(a, 17, imm)
        a.e(sub_sp_x(31, 31, 17))
def _ldr_off(a, rt, base, off):
    if 0 <= off <= 32760 and off % 8 == 0:
        a.e(A.ldr(rt, base, off))
    else:
        load_imm(a, 17, off)
        a.e(add_sp_x(17, base, 17) if base == 31 else A.add_r(17, base, 17))
        a.e(A.ldr(rt, 17, 0))
def _str_off(a, rt, base, off):
    if 0 <= off <= 32760 and off % 8 == 0:
        a.e(A.str_(rt, base, off))
    else:
        load_imm(a, 17, off)
        a.e(add_sp_x(17, base, 17) if base == 31 else A.add_r(17, base, 17))
        a.e(A.str_(rt, 17, 0))
def print_float(a):
    """Print IEEE-754 double in x0 as [-]int.frac\\n (6 decimal places, trailing zeros trimmed)."""
    import struct as _st
    a.label("print_float")
    _sp_sub(a, 64)
    a.e(A.add_i(9, 31, 63))
    a.e(A.movz(10, 10)); a.e(A.strb(10, 9))
    a.e(fmov_dx(0, 0))
    # NaN check
    a.e(A.movz(13, 0))
    a.e(fcmp_d(0, 0)); a.bcond(6, "pf_nan")
    # Extract sign bit
    a.e(lsr_i(13, 0, 63))
    a.e(fabs_d(0, 0))
    # Guard huge values (> 1e15) -> print "inf\n"
    lim_bits = _st.unpack("<Q", _st.pack("<d", 1e15))[0]
    load_imm(a, 10, lim_bits); a.e(fmov_dx(1, 10))
    a.e(fcmp_d(0, 1)); a.bcond(A.GT, "pf_inf")
    # ip = trunc(x), frac = round((x - ip) * 1_000_000.0)
    a.e(fcvtzs_xd(14, 0))       # ip
    a.e(scvtf_dx(1, 14))
    a.e(fsub_d(2, 0, 1))
    mil_bits = _st.unpack("<Q", _st.pack("<d", 1000000.0))[0]
    load_imm(a, 10, mil_bits); a.e(fmov_dx(3, 10))
    a.e(fmul_d(2, 2, 3))
    a.e(fcvtns_xd(15, 2))       # frac in 0..1000000
    load_imm(a, 10, 1000000)
    a.e(A.cmp_r(15, 10)); a.bcond(3, "pf_nc")
    a.e(A.add_i(14, 14, 1)); a.e(A.movz(15, 0))
    a.label("pf_nc")
    # Format 6 fractional digits reversed from buf[62] backwards, trimming trailing zeros down to 1 digit
    a.e(A.mov(12, 9)); a.e(A.movz(11, 10)); a.e(A.movz(16, 6)); a.e(A.movz(17, 0))
    a.label("pf_fl")
    a.e(A.udiv(1, 15, 11)); a.e(A.msub(2, 1, 11, 15)); a.e(A.mov(15, 1))
    a.cbnz(17, "pf_em")
    a.cbnz(2, "pf_em")
    a.e(A.cmp_i(16, 1)); a.bcond(A.EQ, "pf_em")
    a.b("pf_sk")
    a.label("pf_em")
    a.e(A.movz(17, 1))
    a.e(A.add_i(2, 2, 48)); a.e(A.sub_i(12, 12, 1)); a.e(A.strb(2, 12))
    a.label("pf_sk")
    a.e(A.sub_i(16, 16, 1)); a.cbnz(16, "pf_fl")
    # Decimal point '.'
    a.e(A.movz(2, 46)); a.e(A.sub_i(12, 12, 1)); a.e(A.strb(2, 12))
    # Format integer part ip (x14)
    a.label("pf_il")
    a.e(A.udiv(1, 14, 11)); a.e(A.msub(2, 1, 11, 14)); a.e(A.mov(14, 1))
    a.e(A.add_i(2, 2, 48)); a.e(A.sub_i(12, 12, 1)); a.e(A.strb(2, 12))
    a.cbnz(14, "pf_il")
    a.cbz(13, "pf_ns")
    a.e(A.movz(2, 45)); a.e(A.sub_i(12, 12, 1)); a.e(A.strb(2, 12))
    a.label("pf_ns")
    a.e(A.movz(0, 1)); a.e(A.mov(1, 12)); a.e(A.sub_r(2, 9, 12)); a.e(A.add_i(2, 2, 1))
    a.e(A.movz(8, 64)); a.e(A.SVC)
    _sp_add(a, 64); a.e(A.RET)
    a.label("pf_nan")
    a.e(A.movz(2, 110)); a.e(A.sub_i(12, 9, 1)); a.e(A.strb(2, 12))
    a.e(A.movz(2, 97)); a.e(A.sub_i(12, 12, 1)); a.e(A.strb(2, 12))
    a.e(A.movz(2, 110)); a.e(A.sub_i(12, 12, 1)); a.e(A.strb(2, 12))
    a.b("pf_ns")
    a.label("pf_inf")
    a.e(A.mov(12, 9))
    a.e(A.movz(2, 102)); a.e(A.sub_i(12, 12, 1)); a.e(A.strb(2, 12))
    a.e(A.movz(2, 110)); a.e(A.sub_i(12, 12, 1)); a.e(A.strb(2, 12))
    a.e(A.movz(2, 105)); a.e(A.sub_i(12, 12, 1)); a.e(A.strb(2, 12))
    a.b("pf_ns")
def abase(a, off):
    # All arrays (`dizi`) live in the RW mmap arena anchored at x28 (no stack overflow risk).
    load_imm(a, 9, off)
    a.e(A.add_r(9, 28, 9))

def compile_code(code, funcs=None, embed=None):
    funcs = funcs or {}
    functions = {}
    occupied = set()
    fn_body = set()
    fn_skip = set()
    for fname, (entry, params) in funcs.items():
        if not isinstance(entry, int) or entry <= 0 or entry >= len(code):
            raise ValueError(f"fn '{fname}': invalid entry")
        if len(set(params)) != len(params):
            raise ValueError(f"fn '{fname}': duplicate parameters")
        skip_op, end = code[entry - 1]
        if skip_op != J.JMP or not isinstance(end, int) or not entry < end <= len(code):
            raise ValueError(f"fn '{fname}': invalid function body bounds")
        region = set(range(entry - 1, end))
        if occupied & region:
            raise ValueError("nested or overlapping fn definitions are not supported")
        occupied.update(region); fn_skip.add(entry - 1); fn_body.update(range(entry, end))
        functions[fname] = {"entry": entry, "end": end, "params": tuple(params)}
    top_indices = [i for i in range(len(code)) if i not in occupied]
    global_names = []
    for i in top_indices:
        op, arg = code[i]
        if op == J.STORE and arg not in global_names:
            global_names.append(arg)
    if functions:
        # Globals live in the main frame; x20..x27 are saved and reused as per-call locals.
        reg = {}
        mem = {n: 8 * i for i, n in enumerate(global_names)}
    else:
        names = global_names
        reg = {n: 20 + i for i, n in enumerate(names[:NREG])}
        mem = {n: 8 * i for i, n in enumerate(names[NREG:])}
    varb = len(mem) * 8
    fn_scopes = {}
    for fname, info in functions.items():
        entry, end, params = info["entry"], info["end"], info["params"]
        local_names = list(params)
        for op, arg in code[entry:end]:
            if op in (J.DIM, J.PDIM, J.I8DIM, J.HDIM):
                raise ValueError(f"fn '{fname}': local array declarations are not yet supported")
            if op == J.STORE and arg not in local_names:
                local_names.append(arg)
        lreg = {n: 20 + i for i, n in enumerate(local_names[:NREG])}
        lmem = {n: 80 + 8 * i for i, n in enumerate(local_names[NREG:])}
        frame_size = (80 + 8 * len(lmem) + 15) // 16 * 16
        fn_scopes[fname] = {"locals": local_names, "reg": lreg, "mem": lmem,
                            "params": params, "frame": frame_size}
    def validate_local_reads(fname, info, scope):
        start, end = info["entry"], info["end"]
        local = set(scope["locals"])
        succ = {}; preds = {i: [] for i in range(start, end)}
        for i in range(start, end):
            op, arg = code[i]
            if op == J.JMP:
                targets = [arg]
            elif op == J.JZ:
                targets = [arg] + ([i + 1] if i + 1 < end else [])
            elif op == J.RET:
                targets = []
            else:
                targets = [i + 1] if i + 1 < end else []
            for target in targets:
                if not isinstance(target, int) or not start <= target < end:
                    raise ValueError(f"fn '{fname}': control flow escapes function body")
                preds[target].append(i)
            succ[i] = targets
        reachable=set(); todo=[start]
        while todo:
            i=todo.pop()
            if i in reachable: continue
            reachable.add(i); todo.extend(succ[i])
        ins={i:set(local) for i in reachable}; outs={i:set(local) for i in reachable}
        changed=True
        while changed:
            changed=False
            for i in sorted(reachable):
                incoming=[outs[p] for p in preds[i] if p in reachable]
                if i==start: incoming=[set(info["params"])]+incoming
                new_in=set.intersection(*incoming) if incoming else set()
                op,arg=code[i]; new_out=set(new_in)
                if op==J.STORE and arg in local: new_out.add(arg)
                if new_in!=ins[i] or new_out!=outs[i]:
                    ins[i]=new_in; outs[i]=new_out; changed=True
        for i in reachable:
            op,arg=code[i]
            if op==J.LOAD and arg in local and arg not in ins[i] and arg not in global_names:
                raise ValueError(f"fn '{fname}': local '{arg}' may be read before assignment")
    for fname, info in functions.items():
        validate_local_reads(fname, info, fn_scopes[fname])
    arr = {}
    pt = 0
    for op, arg in code:
        if op == J.DIM:
            if arg[0] in arr:
                raise ValueError("dizi iki kez tanimli: " + arg[0])
            if arg[1] > 1000000:
                raise ValueError("dizi cok buyuk (en fazla 1000000 eleman)")
            arr[arg[0]] = (pt, arg[1])
            pt += arg[1] * 8
    pks = {}
    for op, arg in code:
        if op == J.PDIM:
            if arg[0] in pks or arg[0] in arr:
                raise ValueError("ad iki kez tanimli: " + arg[0])
            pks[arg[0]] = (pt, arg[1])
            pt += (J.pack_bytes(arg[1]) + 15) // 16 * 16
    p8s = {}
    for op, arg in code:
        if op == J.P8DIM:
            if arg[0] in pks or arg[0] in p8s or arg[0] in arr:
                raise ValueError("ad iki kez tanimli: " + arg[0])
            p8s[arg[0]] = (pt, arg[1])
            pt += (arg[1] + 15) // 16 * 16
    f32s = {}
    for op, arg in code:
        if op == J.FDIM:
            if arg[0] in pks or arg[0] in p8s or arg[0] in f32s or arg[0] in arr:
                raise ValueError("ad iki kez tanimli: " + arg[0])
            f32s[arg[0]] = (pt, arg[1])
            pt += (arg[1] * 4 + 15) // 16 * 16
    i8m = {}
    for op, arg in code:
        if op == J.I8DIM:
            if arg[0] in pks or arg[0] in p8s or arg[0] in arr or arg[0] in i8m:
                raise ValueError("ad iki kez tanimli: " + arg[0])
            i8m[arg[0]] = (pt, arg[1])
            pt += (arg[1] + 15) // 16 * 16
    h16m = {}
    for op, arg in code:
        if op == J.HDIM:
            if arg[0] in pks or arg[0] in p8s or arg[0] in arr or arg[0] in i8m or arg[0] in h16m:
                raise ValueError("ad iki kez tanimli: " + arg[0])
            h16m[arg[0]] = (pt, arg[1])
            pt += (arg[1] * 2 + 15) // 16 * 16
    tabo = None
    syn = None
    mm_xbuf = None
    mm_xbuf_bytes = 262144
    sp_acc = None
    sp_acc_len = 0
    vec_cur = None
    vec_heap = None
    vec_heap_bytes = 1048576
    expr_spill = None
    needs_tab = any(op in (J.NOKTA4, J.MATVEC4, J.MATMUL4, J.SMATVEC4, J.MATVEC4E) for op, arg in code)
    needs_syn = any(op in (J.MATVEC4, J.MATMUL4, J.MATVEC4E, J.MATVEC8, J.MATMUL8) for op, arg in code)
    needs_vec = any(op == J.VEC for op, arg in code)
    needs_spill = any(op == J.CALL and arg[1] > 7 for op, arg in code)
    if needs_tab:
        tabo = pt
        pt += 16
    if needs_syn:
        pt = (pt + 15) & ~15
        syn = pt
        pt += 8192
    pool_labels = []
    def emit_pool_dispatch(lb_name):
        fn_id = len(pool_labels)
        pool_labels.append(lb_name + "w")
        load_imm(a, 13, syn); a.e(A.add_r(13, 13, 28)); a.e(ldr_o(14, 13, 120))  # x14 = tt
        a.e(A.cmp_i(14, 1)); a.bcond(9, lb_name + "j")  # tt <= 1 -> inline, zero pool touch!
        load_imm(a, 12, syn + 4256); a.e(A.add_r(12, 12, 28))  # x12 = pool
        a.e(ldr_o(11, 12, 0))      # x11 = nspawn (0..7)
        a.e(A.sub_i(14, 14, 1))    # x14 = desired workers (1..7)
        a.e(A.cmp_r(11, 14)); a.bcond(2, lb_name + "ps0")
        a.e(0xA9BE53F3)  # stp x19, x20, [sp, #-32]!
        a.e(0xA9015BF5)  # stp x21, x22, [sp, #16]
        a.e(A.mov(19, 12))
        a.e(A.add_i(13, 19, 8)); a.e(ldar_w(20, 13))
        a.e(A.mov(21, 14))
        a.label(lb_name + "spL")
        a.e(A.cmp_r(11, 21)); a.bcond(2, lb_name + "spD")
        a.e(A.add_i(22, 11, 1))
        a.e(lsl_i(1, 22, 9)); a.e(A.add_r(1, 1, 19)); a.e(A.add_i(1, 1, 64))
        load_imm(a, 0, 0x050F00)
        a.e(A.movz(2, 0)); a.e(A.movz(3, 0)); a.e(A.movz(4, 0))
        a.e(A.movz(8, 220)); a.e(A.SVC)
        a.cbz(0, "pool_wrk")
        a.e(A.cmp_i(0, 0)); a.bcond(11, lb_name + "spD")
        a.e(A.add_i(11, 11, 1))
        a.b(lb_name + "spL")
        a.label(lb_name + "spD")
        a.e(str_o(11, 19, 0))
        a.e(0xA9415BF5)  # ldp x21, x22, [sp, #16]
        a.e(0xA8C253F3)  # ldp x19, x20, [sp], #32
        a.label(lb_name + "ps0")
        a.cbz(11, lb_name + "j")
        load_imm(a, 13, syn); a.e(A.add_r(13, 13, 28)); a.e(ldr_o(14, 13, 120))
        load_imm(a, 10, fn_id); a.e(str_o(10, 12, 16))
        a.e(str_o(14, 12, 32))
        a.e(str_w_o(11, 12, 24))
        a.e(DMB_ISH)
        a.e(A.add_i(13, 12, 8))
        a.e(ldar_w(10, 13)); a.e(add_w_i(10, 10, 1)); a.e(stlr_w(10, 13))
        # v1.5 wake guard: only invoke FUTEX_WAKE(&gen) if >=1 worker is actually sleeping!
        a.e(DMB_ISH)
        a.e(A.add_i(10, 12, 40)); a.e(ldar_w(10, 10)); a.cbz(10, lb_name + "nw")
        a.e(A.mov(0, 13)); a.e(A.movz(1, 129)); a.e(A.movz(2, 8)); a.e(A.movz(3, 0))
        a.e(A.movz(8, 98)); a.e(A.SVC)
        a.label(lb_name + "nw")
        a.bl(lb_name + "w")
        load_imm(a, 12, syn + 4256); a.e(A.add_r(12, 12, 28))
        a.e(A.add_i(13, 12, 24))
        a.e(A.add_i(14, 12, 48))  # &pool.main_sleep
        a.label(lb_name + "pw")
        load_imm(a, 15, 200000)
        a.label(lb_name + "pws")
        a.e(ldar_w(2, 13)); a.cbz(2, lb_name + "x")
        a.e(yield_i())
        a.e(subs_i(15, 15, 1)); a.bcond(1, lb_name + "pws")
        # Dekker wake guard before FUTEX_WAIT(&rem): main_sleep++ -> dmb ish -> recheck rem
        a.e(A.movz(0, 1)); a.e(ldaddal_w(0, 14, 10))
        a.e(DMB_ISH)
        a.e(ldar_w(2, 13)); a.cbz(2, lb_name + "pwx")
        a.e(A.mov(0, 13)); a.e(A.movz(1, 128)); a.e(A.movz(3, 0))
        a.e(A.movz(8, 98)); a.e(A.SVC)
        a.e(movn0(0)); a.e(ldaddal_w(0, 14, 10))
        a.b(lb_name + "pw")
        a.label(lb_name + "pwx")
        a.e(movn0(0)); a.e(ldaddal_w(0, 14, 10))
        a.b(lb_name + "x")
        a.label(lb_name + "j")
        a.bl(lb_name + "w")
        a.label(lb_name + "x")
        a.e(DMB_ISH); a.b(lb_name + "z")
    if any(op == J.MATMUL4 for op, arg in code):
        pt = (pt + 63) & ~63
        mm_xbuf = pt
        pt += mm_xbuf_bytes
    if any(op == J.SMATVEC4 for op, arg in code):
        for op, arg in code:
            if op == J.SMATVEC4 and arg[3] in arr:
                sp_acc_len = max(sp_acc_len, arr[arg[3]][1])
        sp_acc = pt
        pt += (sp_acc_len * 4 + 15) // 16 * 16
    if needs_vec:
        pt = (pt + 15) & ~15
        vec_cur = pt
        pt += 16
        vec_heap = pt
        pt += vec_heap_bytes
    if needs_spill:
        pt = (pt + 15) & ~15
        expr_spill = pt
        pt += 512
    strs = {}
    for op, arg in code:
        if op == J.PRINTS and arg not in strs:
            strs[arg] = pt
            pt += (len(arg.encode()) + 8) // 8 * 8
    ykl, pt = Y.layout(code, arr, pks, pt, h16m=h16m, p8s=p8s)
    if pt > 512 * 1024 * 1024:
        raise ValueError("toplam bellek alani 512 MB sinirini asiyor")
    frame = (varb + 15) // 16 * 16
    a = A.Asm()
    _sp_sub(a, frame)
    a.e(A.add_i(19, 31, 0))
    for r in reg.values():
        a.e(A.movz(r, 0))
    for off in mem.values():
        _str_off(a, 31, 19, off)
    # Arrays (`dizi`) live in MAP_ANONYMOUS mmap memory, which Linux zero-initializes.
    if pt:
        load_imm(a, 1, pt)
        a.e(A.movz(0, 0)); a.e(A.movz(2, 3)); a.e(A.movz(3, 0x22))
        a.e(movn0(4)); a.e(A.movz(5, 0)); a.e(A.movz(8, 222)); a.e(A.SVC)
        a.e(A.cmp_i(0, 0)); a.bcond(4, "mfail")
        a.e(A.mov(28, 0))
        if vec_cur is not None:
            load_imm(a, 9, vec_cur); a.e(A.add_r(9, 9, 28))
            load_imm(a, 10, vec_heap); a.e(A.add_r(10, 10, 28))
            a.e(str_o(10, 9, 0))
            load_imm(a, 10, vec_heap + vec_heap_bytes); a.e(A.add_r(10, 10, 28))
            a.e(str_o(10, 9, 8))
        # Initialize every logical packed cell to zero (code 7 in each nibble).
        # Fill full words first, then the exact byte tail; payload loads overwrite this later.
        for nm, (off, n) in pks.items():
            count = J.pack_bytes(n)
            words, tail = divmod(count, 8)
            load_imm(a, 9, off); a.e(A.add_r(9, 9, 28))
            if words:
                fill = "zpk_" + nm
                load_imm(a, 10, 0x7777777777777777)
                load_imm(a, 11, words)
                a.label(fill)
                a.e(A.str_(10, 9, 0)); a.e(A.add_i(9, 9, 8))
                a.e(A.sub_i(11, 11, 1)); a.e(A.cmp_i(11, 0)); a.bcond(A.NE, fill)
            if tail:
                load_imm(a, 10, 0x77)
                for _ in range(tail):
                    a.e(A.strb(10, 9)); a.e(A.add_i(9, 9, 1))
        if tabo is not None:
            tb = [v & 255 for v in J.TABLO[:16]]
            lo = sum(tb[k] << (8 * k) for k in range(8))
            hi = sum(tb[8 + k] << (8 * k) for k in range(8))
            assert lo < 2 ** 63 and hi < 2 ** 63
            load_imm(a, 10, tabo); a.e(A.add_r(10, 10, 28))
            load_imm(a, 9, lo); a.e(A.str_(9, 10, 0))
            load_imm(a, 9, hi); a.e(A.str_(9, 10, 8))
        if ykl is not None:
            Y.init(a, ykl)
        for txt, off in strs.items():
            Y.put(a, off, txt.encode())
    # Static value-type inference ("i" | "f" | "vi" | "vf") for native f64, vectors, and print_float.
    # Pure integer programs stay strictly "i" with zero overhead or behavior change.
    import struct as _struct
    needs_fprint = False
    g_types = {n: "i" for n in global_names}
    fn_ptypes = {fn: ["i"] * len(info["params"]) for fn, info in functions.items()}
    fn_rtypes = {fn: "i" for fn in functions}
    fn_ltypes = {fn: {n: "i" for n in sc["locals"]} for fn, sc in fn_scopes.items()}
    def _join_t(t1, t2):
        if t1 == t2: return t1
        if t1 in ("i", "f") and t2 in ("i", "f"): return "f"
        if t1 in ("vi", "vf") and t2 in ("vi", "vf"): return "vf"
        if t1 in ("vi", "vf") and t2 in ("i", "f"): return "vf" if (t1 == "vf" or t2 == "f") else "vi"
        if t2 in ("vi", "vf") and t1 in ("i", "f"): return "vf" if (t2 == "vf" or t1 == "f") else "vi"
        return t2
    fn_start = {info["entry"]: name for name, info in functions.items()}
    fn_end = {info["end"]: name for name, info in functions.items()}
    def _infer_pass():
        changed = False
        cur_f = None
        ts = []
        for idx_i, (op, arg) in enumerate(code):
            if idx_i in fn_end:
                cur_f = None; ts = []
            if idx_i in fn_start:
                cur_f = fn_start[idx_i]; ts = []
                for pi, pn in enumerate(fn_scopes[cur_f]["params"]):
                    if fn_ltypes[cur_f][pn] != fn_ptypes[cur_f][pi]:
                        fn_ltypes[cur_f][pn] = _join_t(fn_ltypes[cur_f][pn], fn_ptypes[cur_f][pi])
                        changed = True
            if op == J.PUSH:
                ts.append("f" if isinstance(arg, float) else "i")
            elif op == J.LOAD:
                if cur_f is not None and arg in fn_ltypes[cur_f]:
                    ts.append(fn_ltypes[cur_f][arg])
                else:
                    ts.append(g_types.get(arg, "i"))
            elif op == J.STORE:
                t = ts.pop() if ts else "i"
                if cur_f is not None and arg in fn_ltypes[cur_f]:
                    nt = _join_t(fn_ltypes[cur_f][arg], t)
                    if nt != fn_ltypes[cur_f][arg]:
                        fn_ltypes[cur_f][arg] = nt; changed = True
                elif arg in g_types:
                    nt = _join_t(g_types[arg], t)
                    if nt != g_types[arg]:
                        g_types[arg] = nt; changed = True
            elif op == J.VEC:
                cnt = arg
                ets = ts[-cnt:] if cnt else []
                if cnt: ts = ts[:-cnt]
                ts.append("vf" if any(x == "f" for x in ets) else "vi")
            elif op in BIN:
                tb = ts.pop() if ts else "i"
                ta = ts.pop() if ts else "i"
                ts.append(_join_t(ta, tb))
            elif op == J.NEG:
                ta = ts.pop() if ts else "i"
                ts.append(ta)
            elif op in CMP:
                if ts: ts.pop()
                if ts: ts.pop()
                ts.append("i")
            elif op == J.ALOAD:
                if ts: ts.pop()
                if arg in f32s:
                    ts.append("f")
                elif arg in pks or arg in p8s or arg in i8m or arg in arr:
                    ts.append("i")
                else:
                    vt = (fn_ltypes[cur_f].get(arg) if cur_f is not None else None) or g_types.get(arg, "vi")
                    ts.append("f" if vt == "vf" else "i")
            elif op == J.ASTORE:
                if ts: ts.pop()
                if ts: ts.pop()
            elif op == J.CALL:
                fn, argc = arg
                ats = ts[-argc:] if argc else []
                if argc: ts = ts[:-argc]
                if fn == "float":
                    ts.append("f")
                elif fn in ("int", "uzunluk"):
                    ts.append("i")
                elif fn == "topla":
                    ts.append("f" if (ats and ats[0] == "vf") else "i")
                elif fn == "nokta":
                    ts.append("f" if any(x in ("vf", "f") for x in ats) else "i")
                elif fn in functions:
                    for pi in range(min(argc, len(fn_ptypes[fn]))):
                        nt = _join_t(fn_ptypes[fn][pi], ats[pi])
                        if nt != fn_ptypes[fn][pi]:
                            fn_ptypes[fn][pi] = nt; changed = True
                    ts.append(fn_rtypes[fn])
                else:
                    ts.append("i")
            elif op == J.RET:
                rt = ts.pop() if ts else "i"
                if cur_f is not None:
                    nt = _join_t(fn_rtypes[cur_f], rt)
                    if nt != fn_rtypes[cur_f]:
                        fn_rtypes[cur_f] = nt; changed = True
            elif op == J.NOKTA4:
                for _ in range(3):
                    if ts: ts.pop()
                ts.append("i")
            elif op in (J.MATVEC4, J.SMATVEC4, J.TOPK, J.MATVEC8):
                cnt = 3 if op in (J.MATVEC4, J.MATVEC8) else 2
                for _ in range(cnt):
                    if ts: ts.pop()
            elif op in (J.MATMUL4, J.MATVEC4E, J.MATMUL8):
                for _ in range(4):
                    if ts: ts.pop()
            elif op in (J.KATMAN4F, J.KAT2):
                if ts: ts.pop()
            elif op in (J.JZ, J.PRINT, J.PUTB):
                if ts: ts.pop()
            elif op in (J.JMP, J.DIM, J.PDIM, J.P8DIM, J.FDIM, J.I8DIM, J.HDIM, J.YUKLE, J.PRINTS):
                if op == J.JMP: ts = []
            elif op == J.TR_OP:
                for _ in range(arg[3]):
                    if ts: ts.pop()
            elif op == J.TR_EXPR:
                for _ in range(arg[2]):
                    if ts: ts.pop()
                ts.append("i")
        return changed
    for _ in range(8):
        if not _infer_pass():
            break
    needs_tr = any(op in (J.TR_OP, J.TR_EXPR) for op, arg in code)
    needs_tr_sha = any(op == J.TR_OP and arg[0] == "dosya_oku_sha" for op, arg in code)
    tr_strs = []
    tr_shas = []
    tr_adrs = []
    tr_kalite = 1  # Varsayilan "kayıpsız" (act_g64=1), jytron.py VM ile ayni!
    def _tr_str_label(s):
        idx = len(tr_strs)
        tr_strs.append(s)
        return f"ro_tr_{idx}"
    def _tr_sha_label(hx):
        if len(hx) != 64 or any(c not in "0123456789abcdef" for c in hx):
            raise ValueError("dosya_oku_sha: hash 64 haneli kucuk harf sha256 olmali")
        idx = len(tr_shas)
        tr_shas.append(hx)
        return f"ro_tr_sha_{idx}"
    def _tr_adr(rd, lab):
        tr_adrs.append((len(a.w), rd, lab))
        a.e(0x10000000 | rd)
    def _tr_buf_off(name):
        if name in p8s: return p8s[name][0]
        if name in f32s: return f32s[name][0]
        if name in i8m: return i8m[name][0]
        if name in arr: return arr[name][0]
        raise ValueError("TR: bilinmeyen tampon '" + name + "'")
    def _tr_buf_bytes(name):
        if name in p8s: return p8s[name][1]
        if name in f32s: return f32s[name][1] * 4
        if name in i8m: return i8m[name][1]
        if name in arr: return arr[name][1] * 4
        raise ValueError("TR: bilinmeyen tampon '" + name + "'")
    needs_fprint = (
        any(op == J.PUSH and isinstance(arg, float) for op, arg in code)
        or any(op == J.CALL and arg[0] == "float" for op, arg in code)
        or any(op == J.ALOAD and arg in f32s for op, arg in code)
    )
    vs = []
    vtypes = []
    current_fn = None
    def _var_type_of(name):
        if current_fn is not None and name in fn_ltypes[current_fn]:
            return fn_ltypes[current_fn][name]
        return g_types.get(name, "i")
    def _spill_addr(slot, scratch=14):
        load_imm(a, scratch, expr_spill + 8 * slot)
        a.e(A.add_r(scratch, scratch, 28))
    def _alloc_tmp():
        for r in range(8):
            if r not in vs:
                return r
        if expr_spill is None:
            raise ValueError("ifade cok karmasik")
        used = {x[1] for x in vs if isinstance(x, tuple)}
        slot = next((s for s in range(64) if s not in used), None)
        if slot is None:
            raise ValueError("ifade cok karmasik")
        for idx, x in enumerate(vs):
            if isinstance(x, int) and 0 <= x < 8:
                _spill_addr(slot, 14)
                a.e(str_o(x, 14, 0))
                vs[idx] = ("sp", slot)
                return x
        raise ValueError("ifade cok karmasik")
    def _emit_to_f64_reg(dreg, gpr, ttag):
        if ttag == "f":
            a.e(fmov_dx(dreg, gpr))
        else:
            a.e(scvtf_dx(dreg, gpr))
    def _emit_vec_alloc(len_reg, etype_imm):
        # Allocates (len + 2)*8 bytes from vec_heap, writes [len, etype], returns ptr in x16.
        a.e(A.add_i(14, len_reg, 2)); a.e(lsl_i(14, 14, 3))
        load_imm(a, 13, vec_cur); a.e(A.add_r(13, 13, 28))
        a.e(ldr_o(16, 13, 0))
        a.e(ldr_o(15, 13, 8))
        a.e(A.add_r(17, 16, 14))
        a.e(A.cmp_r(17, 15)); a.bcond(8, "oob")
        a.e(str_o(17, 13, 0))
        a.e(str_o(len_reg, 16, 0))
        a.e(A.movz(17, etype_imm)); a.e(str_o(17, 16, 8))
    def enter_function(name):
        scope = fn_scopes[name]; frame_size = scope["frame"]
        _sp_sub(a, frame_size)
        for k, r in enumerate(range(20, 28)):
            _str_off(a, r, 31, 8 * k)
        _str_off(a, 29, 31, 64); _str_off(a, 30, 31, 72)
        a.e(A.add_i(29, 31, 0))
        for k, param in enumerate(scope["params"]):
            if k < 8:
                src = k
            else:
                _ldr_off(a, 16, 29, frame_size + 8 * (k - 8))
                src = 16
            if param in scope["reg"]:
                dst = scope["reg"][param]
                if dst != src: a.e(A.mov(dst, src))
            else:
                _str_off(a, src, 29, scope["mem"][param])
        params_set = set(scope["params"])
        for local in scope["locals"]:
            if local in params_set: continue
            if local in mem: _ldr_off(a, 16, 19, mem[local])
            else: a.e(A.movz(16, 0))
            if local in scope["reg"]:
                if scope["reg"][local] != 16: a.e(A.mov(scope["reg"][local], 16))
            else:
                _str_off(a, 16, 29, scope["mem"][local])
    for i, (op, arg) in enumerate(code):
        if i in fn_end:
            if current_fn != fn_end[i] or vs:
                raise ValueError("internal fn end/stack mismatch")
            current_fn = None
        if i in fn_start:
            if current_fn is not None or vs:
                raise ValueError("fn entry with nonempty expression stack")
            current_fn = fn_start[i]
            a.label("fn_" + current_fn)
            enter_function(current_fn)
        a.label(f"b{i}")
        if op == J.PUSH:
            d = _alloc_tmp()
            if isinstance(arg, float):
                bits = _struct.unpack("<Q", _struct.pack("<d", arg))[0]
                load_imm(a, d, bits)
                vs.append(d); vtypes.append("f")
            elif isinstance(arg, int) and -2**63 <= arg < 2**63:
                load_imm(a, d, arg & ((1 << 64) - 1))
                vs.append(d); vtypes.append("i")
            else:
                raise ValueError("desteklenmeyen sabit: " + repr(arg))
        elif op == J.LOAD:
            vt = _var_type_of(arg)
            if current_fn is not None:
                scope = fn_scopes[current_fn]
                if arg in scope["reg"]:
                    vs.append(scope["reg"][arg]); vtypes.append(vt)
                elif arg in scope["mem"]:
                    d = _alloc_tmp(); _ldr_off(a, d, 29, scope["mem"][arg]); vs.append(d); vtypes.append(vt)
                elif arg in mem:
                    d = _alloc_tmp(); _ldr_off(a, d, 19, mem[arg]); vs.append(d); vtypes.append(vt)
                else:
                    raise ValueError(f"'{arg}' tanimli degil")
            elif arg in reg:
                vs.append(reg[arg]); vtypes.append(vt)
            elif arg in mem:
                d = _alloc_tmp(); _ldr_off(a, d, 19, mem[arg]); vs.append(d); vtypes.append(vt)
            else:
                raise ValueError(f"'{arg}' tanimli degil")
        elif op == J.STORE:
            r = vs.pop()
            rt = vtypes.pop()
            vt = _var_type_of(arg)
            if vt == "f" and rt == "i":
                a.e(scvtf_dx(0, r)); a.e(fmov_xd(16, 0)); r = 16
            if current_fn is not None:
                scope = fn_scopes[current_fn]
                if arg in scope["reg"]:
                    if r != scope["reg"][arg]: a.e(A.mov(scope["reg"][arg], r))
                elif arg in scope["mem"]:
                    _str_off(a, r, 29, scope["mem"][arg])
                else:
                    raise ValueError(f"fn '{current_fn}': local '{arg}' missing")
            elif arg in reg:
                if r != reg[arg]: a.e(A.mov(reg[arg], r))
            elif arg in mem:
                _str_off(a, r, 19, mem[arg])
            else:
                raise ValueError(f"'{arg}' tanimli degil")
        elif op == J.VEC:
            cnt = arg
            if cnt > len(vs):
                raise ValueError("ic hata: vektor arguman yetersiz")
            elems = vs[-cnt:] if cnt else []
            ets = vtypes[-cnt:] if cnt else []
            if cnt:
                vs = vs[:-cnt]; vtypes = vtypes[:-cnt]
            is_flt = any(t == "f" for t in ets)
            a.e(A.movz(12, cnt))
            _emit_vec_alloc(12, 1 if is_flt else 0)
            for k, (er, et) in enumerate(zip(elems, ets)):
                if is_flt and et == "i":
                    a.e(scvtf_dx(0, er)); a.e(fmov_xd(14, 0)); a.e(str_o(14, 16, 16 + 8 * k))
                else:
                    a.e(str_o(er, 16, 16 + 8 * k))
            d = tmp(vs); a.e(A.mov(d, 16))
            vs.append(d); vtypes.append("vf" if is_flt else "vi")
        elif op in BIN:
            y = vs.pop(); ty = vtypes.pop()
            x = vs.pop(); tx = vtypes.pop()
            d = tmp(vs)
            if tx in ("vi", "vf") or ty in ("vi", "vf"):
                if vec_cur is None:
                    raise ValueError("vektor aritmetigi icin vektor tanimi gerekli")
                lbv = "vb" + str(len(a.w))
                out_f = (tx == "vf" or ty == "vf" or tx == "f" or ty == "f")
                # Load vector length into x12; check matching lengths if both are vectors.
                if tx in ("vi", "vf") and ty in ("vi", "vf"):
                    a.e(ldr_o(12, x, 0)); a.e(ldr_o(14, y, 0))
                    a.e(A.cmp_r(12, 14)); a.bcond(A.NE, "oob")
                elif tx in ("vi", "vf"):
                    a.e(ldr_o(12, x, 0))
                else:
                    a.e(ldr_o(12, y, 0))
                # Save x, y, len before _emit_vec_alloc (uses x13..x17)
                _sp_sub(a, 32); _str_off(a, x, 31, 0); _str_off(a, y, 31, 8); _str_off(a, 12, 31, 16)
                _emit_vec_alloc(12, 1 if out_f else 0)
                _ldr_off(a, 9, 31, 0); _ldr_off(a, 10, 31, 8); _ldr_off(a, 12, 31, 16); _sp_add(a, 32)
                a.e(A.mov(11, 16)); a.e(A.movz(13, 0))
                a.label(lbv)
                a.e(A.cmp_r(13, 12)); a.bcond(2, lbv + "e")
                a.e(lsl_i(14, 13, 3)); a.e(A.add_i(14, 14, 16))
                if tx in ("vi", "vf"): a.e(ldr_x_b_tmp(15, 9, 14))
                else: a.e(A.mov(15, 9))
                if ty in ("vi", "vf"): a.e(ldr_x_b_tmp(17, 10, 14))
                else: a.e(A.mov(17, 10))
                if out_f:
                    _emit_to_f64_reg(0, 15, "f" if tx in ("f", "vf") else "i")
                    _emit_to_f64_reg(1, 17, "f" if ty in ("f", "vf") else "i")
                    if op == J.DIV: a.e(fcmp0_d(1)); a.bcond(A.EQ, "oob")
                    fop = {J.ADD: fadd_d, J.SUB: fsub_d, J.MUL: fmul_d, J.DIV: fdiv_d}[op]
                    a.e(fop(0, 0, 1)); a.e(fmov_xd(15, 0))
                else:
                    if op == J.DIV: a.cbz(17, "oob")
                    a.e(BIN[op](15, 15, 17))
                a.e(str_x_b_tmp(15, 11, 14))
                a.e(A.add_i(13, 13, 1)); a.b(lbv)
                a.label(lbv + "e")
                a.e(A.mov(d, 11)); vs.append(d); vtypes.append("vf" if out_f else "vi")
            elif tx == "f" or ty == "f":
                _emit_to_f64_reg(0, x, tx)
                _emit_to_f64_reg(1, y, ty)
                if op == J.DIV: a.e(fcmp0_d(1)); a.bcond(A.EQ, "oob")
                fop = {J.ADD: fadd_d, J.SUB: fsub_d, J.MUL: fmul_d, J.DIV: fdiv_d}[op]
                a.e(fop(0, 0, 1))
                a.e(fmov_xd(d, 0))
                vs.append(d); vtypes.append("f")
            else:
                if op == J.DIV: a.cbz(y, "oob")
                a.e(BIN[op](d, x, y))
                vs.append(d); vtypes.append("i")
        elif op in (J.DIM, J.PDIM, J.P8DIM, J.FDIM, J.I8DIM, J.HDIM):
            pass
        elif op == J.ALOAD and arg in f32s:
            i = vs.pop(); vtypes.pop()
            off, n = f32s[arg]
            load_imm(a, 12, n)
            a.e(A.cmp_r(i, 12)); a.bcond(2, "oob")
            load_imm(a, 14, off); a.e(A.add_r(14, 14, 28))
            a.e(lsl_i(13, i, 2)); a.e(ldr_s_r(0, 14, 13))
            a.e(0x1E22C000)  # fcvt d0, s0
            d = tmp(vs); a.e(fmov_xd(d, 0))
            vs.append(d); vtypes.append("f")
        elif op == J.ASTORE and arg in f32s:
            v = vs.pop(); vt = vtypes.pop()
            i = vs.pop(); vtypes.pop()
            off, n = f32s[arg]
            load_imm(a, 12, n)
            a.e(A.cmp_r(i, 12)); a.bcond(2, "oob")
            if vt == "f":
                a.e(fmov_dx(0, v)); a.e(0x1E624000)  # fcvt s0, d0
            else:
                a.e(scvtf_sw(0, v))
            load_imm(a, 14, off); a.e(A.add_r(14, 14, 28))
            a.e(lsl_i(13, i, 2)); a.e(str_s_r(0, 14, 13))
        elif op == J.TR_OP:
            top, tstrs, tids, tn = arg
            vals = [vs.pop() for _ in range(tn)][::-1]
            for _ in range(tn): vtypes.pop()
            if vs:
                raise ValueError("TR_OP: ifade cok karmasik")
            # Save all scalar arg regs on stack first so loading x0..x4 never clobbers vals!
            if tn:
                a.e(0xD10103FF)  # sub sp, sp, #64
                for j, vr in enumerate(vals):
                    a.e(0xF90003E0 | (j << 10) | (31 << 5) | vr)
            def _ld(dst, j):
                a.e(0xF94003E0 | (j << 10) | (31 << 5) | dst)
            def _done_sp():
                if tn: a.e(0x910103FF)
            if top == "kalite":
                import jy_tr_ops as _T
                tr_kalite = _T.kalite_coz(tstrs[0])
                _done_sp()
            elif top == "dosya_oku":
                slab = _tr_str_label(tstrs[0]); _tr_adr(0, slab)
                load_imm(a, 1, _tr_buf_off(tids[0])); a.e(A.add_r(1, 1, 28))
                _ld(2, 0); _ld(3, 1); _done_sp(); a.bl("jtr_read_file_off")
            elif top == "dosya_oku_sha":
                slab = _tr_str_label(tstrs[0]); _tr_adr(0, slab)
                hlab = _tr_sha_label(tstrs[1]); _tr_adr(1, hlab)
                load_imm(a, 2, _tr_buf_off(tids[0])); a.e(A.add_r(2, 2, 28))
                _ld(3, 0); _ld(4, 1); _done_sp()
                load_imm(a, 12, _tr_buf_bytes(tids[0]))
                a.e(A.cmp_r(3, 12)); a.bcond(8, "oob")  # HI -> n > buf_bytes
                a.e(A.cmp_i(3, 0)); a.bcond(4, "oob")   # LT -> negative n
                a.e(A.cmp_i(4, 0)); a.bcond(4, "oob")   # LT -> negative off
                _tr_adr(5, "ro_tr_sha_k")
                a.bl("jtr_read_file_sha")
            elif top == "dosya_yaz":
                slab = _tr_str_label(tstrs[0]); _tr_adr(0, slab)
                load_imm(a, 1, _tr_buf_off(tids[0])); a.e(A.add_r(1, 1, 28))
                _ld(2, 0); _done_sp(); a.bl("jtr_write_file")
            elif top == "gom8":
                load_imm(a, 0, _tr_buf_off(tids[0])); a.e(A.add_r(0, 0, 28))
                a.e(A.mov(1, 0))
                _ld(9, 1); _ld(10, 2); a.e(A.add_r(0, 0, 9)); a.e(A.add_r(1, 1, 10))
                load_imm(a, 2, _tr_buf_off(tids[1])); a.e(A.add_r(2, 2, 28))
                _ld(3, 0); _ld(4, 3); _ld(5, 4); _done_sp()
                a.bl("jtr_embed")
            elif top in ("rmsnorm", "rmsnorm_e"):
                import struct as _st
                load_imm(a, 0, _tr_buf_off(tids[0])); a.e(A.add_r(0, 0, 28)); _ld(9, 0); a.e(lsl_i(9, 9, 2)); a.e(A.add_r(0, 0, 9))
                load_imm(a, 1, _tr_buf_off(tids[1])); a.e(A.add_r(1, 1, 28)); _ld(9, 1); a.e(A.add_r(1, 1, 9))
                load_imm(a, 2, _tr_buf_off(tids[2])); a.e(A.add_r(2, 2, 28)); _ld(9, 2); a.e(lsl_i(9, 9, 2)); a.e(A.add_r(2, 2, 9))
                _ld(3, 3)
                if top == "rmsnorm_e":
                    _ld(10, 4); load_imm(a, 9, _st.unpack("<I", _st.pack("<f", 1e-6))[0]); a.e(fmov_sw(0, 9))
                    a.e(scvtf_sw(1, 10)); a.e(fmul_s(0, 0, 1)); a.e(fmov_ws(4, 0))
                else:
                    load_imm(a, 4, _st.unpack("<I", _st.pack("<f", 1e-5))[0])
                _done_sp(); a.bl("jtr_rmsnorm")
            elif top == "nicem8":
                load_imm(a, 0, _tr_buf_off(tids[0])); a.e(A.add_r(0, 0, 28)); _ld(9, 0); a.e(lsl_i(9, 9, 2)); a.e(A.add_r(0, 0, 9))
                load_imm(a, 1, _tr_buf_off(tids[1])); a.e(A.add_r(1, 1, 28))
                load_imm(a, 2, _tr_buf_off(tids[2])); a.e(A.add_r(2, 2, 28))
                _ld(3, 1); _ld(4, 2); _done_sp()
                a.bl("jtr_quant_batch_g64" if tr_kalite == 1 else "jtr_quant_batch")
            elif top == "dogrusal8":
                load_imm(a, 0, _tr_buf_off(tids[0])); a.e(A.add_r(0, 0, 28))
                _ld(9, 0); _ld(10, 1); a.e(A.add_r(1, 0, 10)); a.e(A.add_r(0, 0, 9))
                load_imm(a, 2, _tr_buf_off(tids[1])); a.e(A.add_r(2, 2, 28))
                load_imm(a, 3, _tr_buf_off(tids[2])); a.e(A.add_r(3, 3, 28))
                load_imm(a, 4, _tr_buf_off(tids[3])); a.e(A.add_r(4, 4, 28))
                _ld(9, 2); a.e(lsl_i(9, 9, 2)); a.e(A.add_r(4, 4, 9))
                _ld(5, 3); _ld(6, 4); _ld(7, 5); _ld(8, 6); _done_sp()
                a.bl("jtr_lin_p8_g64" if tr_kalite == 1 else "jtr_lin_p8")
            elif top == "rope":
                load_imm(a, 0, _tr_buf_off(tids[0])); a.e(A.add_r(0, 0, 28)); _ld(9, 0); a.e(lsl_i(9, 9, 2)); a.e(A.add_r(0, 0, 9))
                load_imm(a, 1, _tr_buf_off(tids[1])); a.e(A.add_r(1, 1, 28))
                load_imm(a, 2, _tr_buf_off(tids[2])); a.e(A.add_r(2, 2, 28))
                _ld(3, 1); _ld(4, 2); _ld(5, 3); _done_sp()
                a.bl("jtr_rope")
            elif top == "kv_yaz":
                load_imm(a, 0, _tr_buf_off(tids[0])); a.e(A.add_r(0, 0, 28))
                load_imm(a, 1, _tr_buf_off(tids[1])); a.e(A.add_r(1, 1, 28))
                load_imm(a, 2, _tr_buf_off(tids[2])); a.e(A.add_r(2, 2, 28))
                load_imm(a, 3, _tr_buf_off(tids[3])); a.e(A.add_r(3, 3, 28))
                _ld(4, 0); _ld(5, 1); _ld(6, 2); _ld(7, 3); _done_sp()
                a.bl("jtr_kv_yaz")
            elif top == "gqa":
                load_imm(a, 0, _tr_buf_off(tids[0])); a.e(A.add_r(0, 0, 28))
                load_imm(a, 1, _tr_buf_off(tids[1])); a.e(A.add_r(1, 1, 28))
                load_imm(a, 2, _tr_buf_off(tids[2])); a.e(A.add_r(2, 2, 28))
                load_imm(a, 3, _tr_buf_off(tids[3])); a.e(A.add_r(3, 3, 28))
                load_imm(a, 4, _tr_buf_off(tids[4])); a.e(A.add_r(4, 4, 28))
                _ld(10, 0); _ld(5, 1); _ld(11, 2); _ld(7, 3); _ld(12, 4); _ld(9, 5); _done_sp()
                a.e(0x9AC00800 | (12 << 16) | (7 << 5) | 8)  # grp = n_h / n_kv
                a.e(mul_x(6, 12, 9)); a.e(lsl_i(6, 6, 2))
                a.e(mul_x(13, 10, 11)); a.e(mul_x(13, 13, 6))
                a.e(A.add_r(1, 1, 13)); a.e(A.add_r(2, 2, 13))
                a.e(lsl_i(9, 9, 2))
                a.bl("jtr_gqa")
            elif top == "silu_carp":
                load_imm(a, 0, _tr_buf_off(tids[0])); a.e(A.add_r(0, 0, 28))
                load_imm(a, 1, _tr_buf_off(tids[1])); a.e(A.add_r(1, 1, 28))
                _ld(2, 0); _done_sp(); a.bl("jtr_silu_mul")
            elif top == "softmax":
                load_imm(a, 0, _tr_buf_off(tids[0])); a.e(A.add_r(0, 0, 28))
                load_imm(a, 1, _tr_buf_off(tids[1])); a.e(A.add_r(1, 1, 28))
                _ld(2, 0); _done_sp(); a.bl("jtr_softmax")
            elif top == "topla_f":
                load_imm(a, 0, _tr_buf_off(tids[0])); a.e(A.add_r(0, 0, 28))
                load_imm(a, 1, _tr_buf_off(tids[1])); a.e(A.add_r(1, 1, 28))
                _ld(2, 0); _done_sp(); a.bl("jtr_add_f")
            elif top == "topkf_tek":
                if tids[0] not in f32s or tids[1] not in arr or tids[2] not in f32s:
                    raise ValueError("topkf_tek(tek, dizi, tek, n, k) bekleniyordu")
                if len(set(tids)) != 3:
                    raise ValueError("topkf_tek: skor/indeks/deger dizileri farkli olmali")
                load_imm(a, 0, f32s[tids[0]][0]); a.e(A.add_r(0, 0, 28))
                load_imm(a, 1, arr[tids[1]][0]); a.e(A.add_r(1, 1, 28))
                load_imm(a, 2, f32s[tids[2]][0]); a.e(A.add_r(2, 2, 28))
                _ld(3, 0); _ld(4, 1); _done_sp()
                a.cbz(3, "oob"); load_imm(a, 12, min(f32s[tids[0]][1], 1048576)); a.e(A.cmp_r(3, 12)); a.bcond(8, "oob")
                a.cbz(4, "oob"); load_imm(a, 12, min(arr[tids[1]][1], f32s[tids[2]][1], 32)); a.e(A.cmp_r(4, 12)); a.bcond(8, "oob")
                a.e(A.cmp_r(4, 3)); a.bcond(8, "oob")
                a.bl("jtr_topkf_tek")
            elif top == "u8_yaz":
                load_imm(a, 14, _tr_buf_off(tids[0])); a.e(A.add_r(14, 14, 28))
                _ld(9, 0); _ld(10, 1); _done_sp()
                load_imm(a, 12, _tr_buf_bytes(tids[0]))
                a.e(A.cmp_r(9, 12)); a.bcond(2, "oob")  # HS -> unsigned off >= cap
                a.e(0x38206800 | (9 << 16) | (14 << 5) | 10)
            elif top == "u32_yaz":
                load_imm(a, 14, _tr_buf_off(tids[0])); a.e(A.add_r(14, 14, 28))
                _ld(9, 0); _ld(10, 1); _done_sp()
                a.e(0xB8206800 | (9 << 16) | (14 << 5) | 10)
            elif top == "u64_yaz":
                load_imm(a, 14, _tr_buf_off(tids[0])); a.e(A.add_r(14, 14, 28))
                _ld(9, 0); _ld(10, 1); _done_sp()
                a.e(0xF8206800 | (9 << 16) | (14 << 5) | 10)
            else:
                raise ValueError("jyc2: henuz desteklenmeyen TR_OP: " + top)
        elif op == J.TR_EXPR:
            top, tids, tn = arg
            vals = [vs.pop() for _ in range(tn)][::-1]
            for _ in range(tn): vtypes.pop()
            if top == "argmax_f":
                a.e(A.mov(9, vals[0]))
                load_imm(a, 0, _tr_buf_off(tids[0])); a.e(A.add_r(0, 0, 28))
                a.e(A.mov(1, 9)); a.bl("jtr_argmax")
                d = tmp(vs); a.e(A.mov(d, 0))
                vs.append(d); vtypes.append("i")
            elif top == "saat_ns":
                a.bl("jtr_clock_ns")
                d = tmp(vs); a.e(A.mov(d, 0))
                vs.append(d); vtypes.append("i")
            elif top == "u8_oku":
                load_imm(a, 12, _tr_buf_bytes(tids[0]))
                a.e(A.cmp_r(vals[0], 12)); a.bcond(2, "oob")  # HS -> unsigned off >= cap
                load_imm(a, 14, _tr_buf_off(tids[0])); a.e(A.add_r(14, 14, 28))
                d = tmp(vs)
                a.e(0x38606800 | (vals[0] << 16) | (14 << 5) | d)
                vs.append(d); vtypes.append("i")
            elif top == "u32_oku":
                load_imm(a, 14, _tr_buf_off(tids[0])); a.e(A.add_r(14, 14, 28))
                d = tmp(vs)
                a.e(0xB8606800 | (vals[0] << 16) | (14 << 5) | d)
                vs.append(d); vtypes.append("i")
            elif top == "u64_oku":
                load_imm(a, 14, _tr_buf_off(tids[0])); a.e(A.add_r(14, 14, 28))
                d = tmp(vs)
                a.e(0xF8606800 | (vals[0] << 16) | (14 << 5) | d)
                vs.append(d); vtypes.append("i")
            else:
                raise ValueError("jyc2: bilinmeyen TR_EXPR: " + top)
        elif op == J.ALOAD and arg in p8s:
            i = vs.pop(); vtypes.pop()
            off, n = p8s[arg]
            load_imm(a, 12, n)
            a.e(A.cmp_r(i, 12)); a.bcond(2, "oob")
            load_imm(a, 14, off); a.e(A.add_r(14, 14, 28))
            d = tmp(vs)
            a.e(ldrsb_r(d, 14, i))
            vs.append(d); vtypes.append("i")
        elif op == J.ASTORE and arg in p8s:
            v = vs.pop(); vtypes.pop()
            i = vs.pop(); vtypes.pop()
            off, n = p8s[arg]
            load_imm(a, 12, n)
            a.e(A.cmp_r(i, 12)); a.bcond(2, "oob")
            a.e(A.add_i(10, v, 128)); a.e(A.cmp_i(10, 256)); a.bcond(2, "oob")
            load_imm(a, 14, off); a.e(A.add_r(14, 14, 28))
            a.e(strb_r(v, 14, i))
        elif op == J.ALOAD and arg in i8m:
            i = vs.pop(); vtypes.pop()
            off, n = i8m[arg]
            load_imm(a, 12, n)
            a.e(A.cmp_r(i, 12)); a.bcond(2, "oob")
            load_imm(a, 14, off); a.e(A.add_r(14, 14, 28))
            d = tmp(vs)
            a.e(ldrsb_r(d, 14, i))
            vs.append(d); vtypes.append("i")
        elif op == J.ASTORE and arg in i8m:
            v = vs.pop(); vtypes.pop()
            i = vs.pop(); vtypes.pop()
            off, n = i8m[arg]
            load_imm(a, 12, n)
            a.e(A.cmp_r(i, 12)); a.bcond(2, "oob")
            a.e(A.add_i(10, v, 128)); a.e(A.cmp_i(10, 256)); a.bcond(2, "oob")
            load_imm(a, 14, off); a.e(A.add_r(14, 14, 28))
            a.e(strb_r(v, 14, i))
        elif op == J.KATMAN4F:
            y, bi, sx, xo = arg
            if y not in arr or bi not in arr or sx not in arr or xo not in i8m:
                raise ValueError("katman4f(dizi, dizi, dizi, int8, R) bekleniyordu")
            rr = vs.pop(); vtypes.pop()
            if vs:
                raise ValueError("ifade cok karmasik")
            offy, ny = arr[y]
            offb, nb2 = arr[bi]
            offs, ns2 = arr[sx]
            offx, nx2 = i8m[xo]
            fr = [9, 10, 11, 12, 13, 14, 15] + [q for q in range(8) if q != rr]
            py, pb, px, ps, o, lim, t, u = fr[:8]
            lb = "k18" + str(len(a.w))
            a.cbz(rr, "oob")
            a.e(and15(t, rr)); a.cbnz(t, "oob")
            load_imm(a, t, min(ny, nb2, nx2)); a.e(A.cmp_r(rr, t)); a.bcond(8, "oob")
            a.e(lsl_i(lim, rr, 3))
            load_imm(a, py, offy); a.e(A.add_r(py, py, 28))
            load_imm(a, pb, offb); a.e(A.add_r(pb, pb, 28))
            load_imm(a, px, offx); a.e(A.add_r(px, px, 28))
            load_imm(a, ps, offs); a.e(A.add_r(ps, ps, 28))
            a.e(ldr_s_o(0, ps, 0))
            load_imm(a, u, 0x7F7FFFFF); a.e(fmov_sw(1, u))
            a.e(fabs_s(2, 0)); a.e(fcmp_s(2, 1)); a.bcond(8, "oob")
            load_imm(a, u, 0x42FE0000); a.e(fmov_sw(6, u))
            a.e(fdiv_s(0, 0, 6))
            a.e(fmov_sw(7, 31)); a.e(fmov_sw(4, 31))
            a.e(A.movz(o, 0))
            a.label(lb + "A")
            a.e(ldr_w_r(t, py, o)); a.e(scvtf_sw(2, t)); a.e(fmul_s(2, 2, 0))
            a.e(ldr_s_r(3, pb, o)); a.e(fadd_s(2, 2, 3))
            a.e(fabs_s(3, 2)); a.e(fcmp_s(3, 1)); a.bcond(8, "oob")
            a.e(fmax_s(2, 2, 7)); a.e(fmax_s(4, 4, 2))
            a.e(A.add_i(o, o, 8)); a.e(A.cmp_r(o, lim)); a.bcond(3, lb + "A")
            a.e(fdiv_s(5, 4, 6)); a.e(fcmp0_s(5)); a.bcond(1, lb + "N")
            load_imm(a, u, 0x3F800000); a.e(fmov_sw(5, u))
            a.label(lb + "N")
            a.e(A.movz(o, 0))
            a.label(lb + "B")
            a.e(ldr_w_r(t, py, o)); a.e(scvtf_sw(2, t)); a.e(fmul_s(2, 2, 0))
            a.e(ldr_s_r(3, pb, o)); a.e(fadd_s(2, 2, 3))
            a.e(fmax_s(2, 2, 7)); a.e(fdiv_s(2, 2, 5)); a.e(fmin_s(2, 2, 6))
            a.e(fcvtns_w(t, 2)); a.e(lsr_i(u, o, 3)); a.e(strb_r(t, px, u))
            a.e(A.add_i(o, o, 8)); a.e(A.cmp_r(o, lim)); a.bcond(3, lb + "B")
            a.e(fmov_ws(t, 5)); a.e(sxtw_x(t, t)); a.e(A.str_(t, ps, 0))
        elif op == J.KAT2 and arg[0] == "n":
            xf, sx, xo = arg[1:]
            if xf not in arr or sx not in arr or xo not in i8m:
                raise ValueError("nicemle4f(dizi, dizi, int8, R) bekleniyordu")
            rr = vs.pop()
            if vs:
                raise ValueError("ifade cok karmasik")
            offf, nf = arr[xf]
            offs, ns2 = arr[sx]
            offx, nx2 = i8m[xo]
            fr = [9, 10, 11, 12, 13, 14, 15] + [q for q in range(8) if q != rr]
            pf, px, ps, o, lim, t, u = fr[:7]
            lb = "k19" + str(len(a.w))
            a.cbz(rr, "oob")
            a.e(and15(t, rr)); a.cbnz(t, "oob")
            load_imm(a, t, min(nf, nx2)); a.e(A.cmp_r(rr, t)); a.bcond(8, "oob")
            a.e(lsl_i(lim, rr, 3))
            load_imm(a, pf, offf); a.e(A.add_r(pf, pf, 28))
            load_imm(a, px, offx); a.e(A.add_r(px, px, 28))
            load_imm(a, ps, offs); a.e(A.add_r(ps, ps, 28))
            load_imm(a, u, 0x7F7FFFFF); a.e(fmov_sw(1, u))
            load_imm(a, u, 0x42FE0000); a.e(fmov_sw(6, u))
            a.e(fmov_sw(7, 31)); a.e(fmov_sw(4, 31))
            a.e(fsub_s(8, 7, 6))
            a.e(A.movz(o, 0))
            a.label(lb + "A")
            a.e(ldr_s_r(2, pf, o)); a.e(fabs_s(3, 2)); a.e(fcmp_s(3, 1)); a.bcond(8, "oob")
            a.e(fmax_s(4, 4, 3))
            a.e(A.add_i(o, o, 8)); a.e(A.cmp_r(o, lim)); a.bcond(3, lb + "A")
            a.e(fdiv_s(5, 4, 6)); a.e(fcmp0_s(5)); a.bcond(1, lb + "N")
            load_imm(a, u, 0x3F800000); a.e(fmov_sw(5, u))
            a.label(lb + "N")
            a.e(A.movz(o, 0))
            a.label(lb + "B")
            a.e(ldr_s_r(2, pf, o)); a.e(fdiv_s(2, 2, 5))
            a.e(fmin_s(2, 2, 6)); a.e(fmax_s(2, 2, 8))
            a.e(fcvtns_w(t, 2)); a.e(lsr_i(u, o, 3)); a.e(strb_r(t, px, u))
            a.e(A.add_i(o, o, 8)); a.e(A.cmp_r(o, lim)); a.bcond(3, lb + "B")
            a.e(fmov_ws(t, 5)); a.e(sxtw_x(t, t)); a.e(A.str_(t, ps, 0))
        elif op == J.KAT2:
            y, bi, sx, lg = arg[1:]
            if y not in arr or bi not in arr or sx not in arr or lg not in arr:
                raise ValueError("cikti4f(dizi, dizi, dizi, dizi, R) bekleniyordu")
            rr = vs.pop(); vtypes.pop()
            if vs:
                raise ValueError("ifade cok karmasik")
            offy, ny = arr[y]
            offb, nb2 = arr[bi]
            offs, ns2 = arr[sx]
            offl, nl = arr[lg]
            fr = [9, 10, 11, 12, 13, 14, 15] + [q for q in range(8) if q != rr]
            py, pb, pl, ps, o, lim, t, u = fr[:8]
            lb = "k19" + str(len(a.w))
            a.cbz(rr, "oob")
            a.e(and15(t, rr)); a.cbnz(t, "oob")
            load_imm(a, t, min(ny, nb2, nl)); a.e(A.cmp_r(rr, t)); a.bcond(8, "oob")
            a.e(lsl_i(lim, rr, 3))
            load_imm(a, py, offy); a.e(A.add_r(py, py, 28))
            load_imm(a, pb, offb); a.e(A.add_r(pb, pb, 28))
            load_imm(a, pl, offl); a.e(A.add_r(pl, pl, 28))
            load_imm(a, ps, offs); a.e(A.add_r(ps, ps, 28))
            a.e(ldr_s_o(0, ps, 0))
            load_imm(a, u, 0x7F7FFFFF); a.e(fmov_sw(1, u))
            a.e(fabs_s(2, 0)); a.e(fcmp_s(2, 1)); a.bcond(8, "oob")
            load_imm(a, u, 0x42FE0000); a.e(fmov_sw(6, u))
            a.e(fdiv_s(0, 0, 6))
            a.e(A.movz(o, 0))
            a.label(lb + "L")
            a.e(ldr_w_r(t, py, o)); a.e(scvtf_sw(2, t)); a.e(fmul_s(2, 2, 0))
            a.e(ldr_s_r(3, pb, o)); a.e(fadd_s(2, 2, 3))
            a.e(fabs_s(3, 2)); a.e(fcmp_s(3, 1)); a.bcond(8, "oob")
            a.e(fmov_ws(t, 2)); a.e(sxtw_x(t, t)); a.e(lsr_i(u, o, 3)); a.e(str_x(t, pl, u))
            a.e(A.add_i(o, o, 8)); a.e(A.cmp_r(o, lim)); a.bcond(3, lb + "L")
        elif op in (J.MATVEC4, J.MATVEC4E):
            if op == J.MATVEC4E:
                w, x, sc, y = arg[:4]
                s64 = "64" in arg[4:]
                if w not in pks or x not in i8m or (sc not in arr and sc not in h16m) or y not in arr:
                    raise ValueError("matvec4e(paket, int8, dizi, dizi, R, K, eid, ne) bekleniyordu")
                sc_h = sc in h16m; sc_sh = 1 if sc_h else 3; sc_step = 2 if sc_h else 8
                flt, prs = True, True
                ne_r = vs.pop(); vtypes.pop()
                eid_r = vs.pop(); vtypes.pop()
                kk = vs.pop(); vtypes.pop()
                rr = vs.pop(); vtypes.pop()
                if vs:
                    raise ValueError("ifade cok karmasik")
                busy = (rr, kk, eid_r, ne_r)
                fr = [9, 10, 11, 12, 13, 14, 15] + [q for q in range(8) if q not in busy]
                rw, rx, rs, ry, sy, t1, t2, g = fr[:8]
                offw, nw = pks[w]
                offx, nx = i8m[x]
                offs, ns = h16m[sc] if sc_h else arr[sc]
                offy, ny = arr[y]
                lb = "mve" + str(len(a.w))
                a.cbz(ne_r, "oob")
                a.e(A.cmp_r(eid_r, ne_r)); a.bcond(2, "oob")
                a.cbz(rr, "oob")
                load_imm(a, t1, min(ny, 1048576)); a.e(A.cmp_r(rr, t1)); a.bcond(8, "oob")
                a.cbz(kk, "oob")
                a.e((and63 if s64 else and31)(t1, kk)); a.cbnz(t1, "oob")
                load_imm(a, t1, min(nx, 1048576)); a.e(A.cmp_r(kk, t1)); a.bcond(8, "oob")
                a.e(umulh(t2, rr, kk)); a.cbnz(t2, "oob")
                a.e(mul_x(t1, rr, kk))
                load_imm(a, t2, 0x7FFFFFFF); a.e(A.cmp_r(t1, t2)); a.bcond(8, "oob")
                a.e(umulh(t2, t1, ne_r)); a.cbnz(t2, "oob")
                a.e(mul_x(t2, t1, ne_r))
                load_imm(a, g, nw); a.e(A.cmp_r(t2, g)); a.bcond(8, "oob")
                a.e(lsr_i(t2, t2, 6 if s64 else 5))
                load_imm(a, g, ns); a.e(A.cmp_r(t2, g)); a.bcond(8, "oob")
                load_imm(a, rw, offw); a.e(A.add_r(rw, rw, 28))
                a.e(mul_x(t2, eid_r, t1)); a.e(lsr_i(t2, t2, 1)); a.e(A.add_r(rw, rw, t2))
                load_imm(a, rs, offs); a.e(A.add_r(rs, rs, 28))
                a.e(mul_x(t2, eid_r, t1)); a.e(lsr_i(t2, t2, 6 if s64 else 5)); a.e(lsl_i(t2, t2, sc_sh)); a.e(A.add_r(rs, rs, t2))
                load_imm(a, rx, offx); a.e(A.add_r(rx, rx, 28))
                load_imm(a, ry, offy); a.e(A.add_r(ry, ry, 28))
                load_imm(a, sy, syn); a.e(A.add_r(sy, sy, 28))
                a.e(str_o(rw, sy, 8)); a.e(str_o(rx, sy, 16)); a.e(str_o(rs, sy, 24)); a.e(str_o(ry, sy, 32))
                a.e(str_o(rr, sy, 40)); a.e(str_o(kk, sy, 48))
                a.e(A.movz(t1, 1)); a.e(str_o(t1, sy, 120)); a.e(str_o(31, sy, 0)); a.e(str_o(t1, sy, 56))
                a.bl(lb + "w")
                a.b(lb + "z")
            else:
                tags = set(arg[4:])
                flt = "f" in tags; prs = "s" in tags; s64 = "64" in tags
                blk = 64 if s64 else 32
                w, x, sc, y = arg[:4]
                if w not in pks or x not in i8m or (sc not in arr and sc not in h16m) or y not in arr:
                    raise ValueError("matvec4(paket, int8, dizi, dizi, R, K) bekleniyordu")
                sc_h = sc in h16m; sc_sh = 1 if sc_h else 3; sc_step = 2 if sc_h else 8
                tt = vs.pop(); vtypes.pop()
                kk = vs.pop(); vtypes.pop()
                rr = vs.pop(); vtypes.pop()
                if vs:
                    raise ValueError("ifade cok karmasik")
                offw, nw = pks[w]
                offx, nx = i8m[x]
                offs, ns = h16m[sc] if sc_h else arr[sc]
                offy, ny = arr[y]
                fr = [9, 10, 11, 12, 13, 14, 15] + [q for q in range(8) if q not in (tt, kk, rr)]
                rw, rx, rs, ry, sy, t1, t2, g = fr[:8]
                lb = "mv" + str(len(a.w))
                a.e(A.cmp_i(tt, 8)); a.bcond(8, "oob")
                a.cbz(rr, "oob")
                load_imm(a, t1, min(ny, 1048576)); a.e(A.cmp_r(rr, t1)); a.bcond(8, "oob")
                a.cbz(kk, "oob")
                a.e((and63 if s64 else and31)(t1, kk)); a.cbnz(t1, "oob")
                load_imm(a, t1, min(nx, 1048576, ns * blk)); a.e(A.cmp_r(kk, t1)); a.bcond(8, "oob")
                a.e(umulh(t2, rr, kk)); a.cbnz(t2, "oob")
                a.e(mul_x(t1, rr, kk))
                load_imm(a, t2, 0x7FFFFFFF); a.e(A.cmp_r(t1, t2)); a.bcond(8, "oob")
                load_imm(a, t2, nw); a.e(A.cmp_r(t1, t2)); a.bcond(8, "oob")
                if prs:
                    load_imm(a, t2, blk * ns); a.e(A.cmp_r(t1, t2)); a.bcond(8, "oob")
                # v1.2 auto-thread heuristic when T == 0: with persistent futex pool + grain=32,
                # T=8 is 2.47x faster than T=1 on 128 MiB layers (3.74 ms vs 9.23 ms).
                # Keep small matrices (< 4M MACs, e.g. t25) on T=1 with zero spawn overhead.
                # v1.6 default policy (A.4): T=0 -> T=1 (never T=8)
                a.cbnz(tt, lb + "th")
                a.e(A.movz(tt, 1))
                a.label(lb + "th")
                load_imm(a, rw, offw); a.e(A.add_r(rw, rw, 28))
                load_imm(a, rx, offx); a.e(A.add_r(rx, rx, 28))
                load_imm(a, rs, offs); a.e(A.add_r(rs, rs, 28))
                load_imm(a, ry, offy); a.e(A.add_r(ry, ry, 28))
                load_imm(a, sy, syn); a.e(A.add_r(sy, sy, 28))
                a.e(str_o(rw, sy, 8)); a.e(str_o(rx, sy, 16)); a.e(str_o(rs, sy, 24)); a.e(str_o(ry, sy, 32))
                a.e(str_o(rr, sy, 40)); a.e(str_o(kk, sy, 48)); a.e(str_o(tt, sy, 120)); a.e(str_o(31, sy, 0))
                # v1.5 grain=16 (65536w) beats g=32 on live big.LITTLE bq-uni-termux (-31.4% mv, -32.3% b8!)
                a.e(A.movz(g, 1)); load_imm(a, t2, 65536 if (s64 and prs and sc_h) else 32768)
                a.label(lb + "G")
                a.e(mul_x(t1, g, kk)); a.e(A.cmp_r(t1, t2)); a.bcond(2, lb + "H")
                a.e(mul_x(t1, g, tt)); a.e(lsl_i(t1, t1, 2)); a.e(A.cmp_r(t1, rr)); a.bcond(2, lb + "H")
                a.e(lsl_i(g, g, 1)); a.b(lb + "G")
                a.label(lb + "H")
                a.e(str_o(g, sy, 56))
                emit_pool_dispatch(lb)
            wS, wK, wR, wG, wO, wC, wP, wT1, wT2 = 0, 1, 2, 3, 4, 5, 6, 7, 8
            wW, wX, wB, wD, wN, wQ, wA, wW1, wP1 = 9, 10, 11, 12, 13, 14, 15, 16, 17
            a.label(lb + "w")
            load_imm(a, wS, syn); a.e(A.add_r(wS, wS, 28))
            a.e(ldr_o(wK, wS, 48)); a.e(ldr_o(wR, wS, 40)); a.e(ldr_o(wG, wS, 56))
            a.e(ldr_o(wX, wS, 16)); a.e(ldr_o(wB, wS, 24))
            load_imm(a, wT1, tabo); a.e(A.add_r(wT1, wT1, 28)); a.e(ld1_1(17, wT1))
            a.e(movi_imm(18, 0x0F))
            a.e(lsr_i(wN, wK, 5))
            a.label(lb + "g")
            a.e(ldadd_x(wG, wS, wO))
            a.e(A.cmp_r(wO, wR)); a.bcond(2, lb + "d")
            a.e(A.add_r(wC, wO, wG)); a.e(A.cmp_r(wC, wR)); a.bcond(9, lb + "m")
            a.e(A.mov(wC, wR))
            a.label(lb + "m")
            a.e(A.sub_r(wC, wC, wO))
            a.e(mul_x(wT1, wO, wK)); a.e(lsr_i(wT1, wT1, 1)); a.e(ldr_o(wW, wS, 8)); a.e(A.add_r(wW, wW, wT1))
            a.e(lsl_i(wT1, wO, 3)); a.e(ldr_o(wD, wS, 32)); a.e(A.add_r(wD, wD, wT1))
            if prs:
                a.e(ldr_o(wB, wS, 24))
                if s64:
                    a.e(lsr_i(wT1, wK, 6)); a.e(mul_x(wT1, wO, wT1))
                else:
                    a.e(mul_x(wT1, wO, wN))
                a.e(lsl_i(wT1, wT1, sc_sh)); a.e(A.add_r(wB, wB, wT1))
            if flt:
                # v1.1 Cortex-A75 winner:
                #   - s64+half T==1 -> 1-row sequential k2_tbl_1r (8.185 ms vs 10.517 ms v1.0, -22%!)
                #   - s64+half T>=2 -> 2-row dual-acc fused k2_tbl_dual + grain=32 (2.996 ms @ T=8, 10.09x!)
                if s64 and prs and sc_h:
                    a.e(ldr_o(wT1, wS, 120))  # tt
                    a.e(A.cmp_i(wT1, 1)); a.bcond(0, lb + "r")  # T==1 -> 1-row sequential k2_tbl_1r!
                    a.label(lb + "r2")
                    a.e(A.cmp_i(wC, 2)); a.bcond(3, lb + "r1ck")
                    a.e(lsr_i(wT1, wK, 1)); a.e(A.add_r(wW1, wW, wT1))
                    a.e(A.mov(wA, wX)); a.e(A.mov(wP, wB))
                    a.e(lsr_i(wT1, wK, 6)); a.e(lsl_i(wT1, wT1, 1)); a.e(A.add_r(wP1, wB, wT1))
                    a.e(lsr_i(wQ, wN, 3))  # K / 256 (4 s64 blocks = 8 x 32-weight halves!)
                    a.e(lsl_i(wT2, wQ, 3)); a.e(A.sub_r(wT2, wN, wT2))  # remainder 32-weight blocks
                    for rv in (20, 21, 22, 23): a.e(eor16(rv, rv, rv))
                    a.cbz(wQ, lb + "t2")
                    a.label(lb + "q2s")
                    a.e(ldr_d_o(14, wP)); a.e(fcvtl4s(14, 14)); a.e(A.add_i(wP, wP, 8))
                    a.e(ldr_d_o(15, wP1)); a.e(fcvtl4s(15, 15)); a.e(A.add_i(wP1, wP1, 8))
                    a.e(0xF9800000 | ((256 // 8) << 10) | (wW << 5))   # prfm pldl1keep, [wW, #256]
                    a.e(0xF9800000 | ((256 // 8) << 10) | (wW1 << 5))  # prfm pldl1keep, [wW1, #256]
                    for si in range(4):
                        xo, wo = 64 * si, 32 * si
                        a.e(ldp_q(24, 25, wA, xo)); a.e(ldp_q(26, 27, wA, xo + 32))
                        a.e(ldp_q(0, 1, wW, wo)); a.e(ldp_q(2, 3, wW1, wo))
                        for k in range(4): a.e(and16(4 + k, k, 18)); a.e(ushr4(8 + k, k))
                        for k in range(4): a.e(tbl(4 + k, 17, 4 + k)); a.e(tbl(8 + k, 17, 8 + k))
                        a.e(eor16(12, 12, 12)); a.e(eor16(16, 16, 16))
                        a.e(eor16(13, 13, 13)); a.e(eor16(19, 19, 19))
                        a.e(sdot(12, 4, 24)); a.e(sdot(16, 8, 25))
                        a.e(sdot(13, 6, 24)); a.e(sdot(19, 10, 25))
                        a.e(sdot(12, 5, 26)); a.e(sdot(16, 9, 27))
                        a.e(sdot(13, 7, 26)); a.e(sdot(19, 11, 27))
                        a.e(add4s(12, 12, 16)); a.e(add4s(13, 13, 19))
                        a.e(scvtf4s(12, 12)); a.e(scvtf4s(13, 13))
                        a.e(fmla4s_e(20 + (si & 1), 12, 14, si))
                        a.e(fmla4s_e(22 + (si & 1), 13, 15, si))
                    a.e(A.add_i(wA, wA, 256)); a.e(A.add_i(wW, wW, 128)); a.e(A.add_i(wW1, wW1, 128))
                    a.e(subs_i(wQ, wQ, 1)); a.bcond(1, lb + "q2s")
                    a.label(lb + "t2")
                    a.cbz(wT2, lb + "e2s")
                    # Handle remaining 32-weight blocks (at most 7, odd K%256) safely with per-pair s64 scale
                    a.e(A.movz(wQ, 0))  # half-index parity inside s64 pair
                    a.label(lb + "b2s")
                    a.e(A.cmp_i(wQ, 0)); a.bcond(1, lb + "b2sk")
                    a.e(ld1r8h(14, wP)); a.e(fcvtl4s(14, 14)); a.e(A.add_i(wP, wP, 2))
                    a.e(ld1r8h(15, wP1)); a.e(fcvtl4s(15, 15)); a.e(A.add_i(wP1, wP1, 2))
                    a.label(lb + "b2sk")
                    a.e(ld1_1(24, wA)); a.e(A.add_i(wA, wA, 16))
                    a.e(ld1_1(25, wA)); a.e(A.add_i(wA, wA, 16))
                    a.e(ld1_1(0, wW)); a.e(A.add_i(wW, wW, 16))
                    a.e(ld1_1(1, wW1)); a.e(A.add_i(wW1, wW1, 16))
                    a.e(and16(4, 0, 18)); a.e(ushr4(8, 0))
                    a.e(and16(5, 1, 18)); a.e(ushr4(9, 1))
                    a.e(tbl(4, 17, 4)); a.e(tbl(8, 17, 8))
                    a.e(tbl(5, 17, 5)); a.e(tbl(9, 17, 9))
                    a.e(eor16(12, 12, 12)); a.e(eor16(13, 13, 13))
                    a.e(sdot(12, 4, 24)); a.e(sdot(12, 8, 25))
                    a.e(sdot(13, 5, 24)); a.e(sdot(13, 9, 25))
                    a.e(scvtf4s(12, 12)); a.e(scvtf4s(13, 13))
                    a.e(fmla4s_e(20, 12, 14, 0)); a.e(fmla4s_e(22, 13, 15, 0))
                    a.e(0xD2400000 | (wQ << 5) | wQ)  # eor wQ, wQ, #1
                    a.e(subs_i(wT2, wT2, 1)); a.bcond(1, lb + "b2s")
                    a.label(lb + "e2s")
                    for r_acc in (20, 22):
                        a.e(fadd4s(r_acc, r_acc, r_acc + 1))
                        a.e(faddp4s(r_acc, r_acc, r_acc)); a.e(faddps(r_acc, r_acc))
                        a.e(fcvtns_w(wT1, r_acc)); a.e(sxtw_x(wT1, wT1)); a.e(str_post_x(wT1, wD))
                    a.e(A.mov(wW, wW1)); a.e(A.mov(wB, wP1))
                    a.e(A.sub_i(wC, wC, 2)); a.b(lb + "r2")
                    a.label(lb + "r1ck")
                    a.cbz(wC, lb + "g")
                else:
                    # 2-row tiled SIMD kernel: load 64B of activations ONCE for 2 rows; s64 halves scale loads & bytes.
                    a.label(lb + "r2")
                    a.e(A.cmp_i(wC, 2)); a.bcond(3, lb + "r1ck")
                    a.e(lsr_i(wT1, wK, 1)); a.e(A.add_r(wW1, wW, wT1))
                    a.e(A.mov(wA, wX)); a.e(A.mov(wP, wB))
                    if prs:
                        if s64:
                            a.e(lsr_i(wT1, wK, 6)); a.e(lsl_i(wT1, wT1, sc_sh))
                        else:
                            a.e(lsl_i(wT1, wN, sc_sh))
                        a.e(A.add_r(wP1, wB, wT1))
                    a.e(lsr_i(wQ, wN, 2))
                    a.e(lsl_i(wT2, wQ, 2)); a.e(A.sub_r(wT2, wN, wT2))
                    for r in (20, 21, 22, 23, 28, 29, 30, 31):
                        a.e(eor16(r, r, r))
                    s1 = 15 if prs else 14
                    a.cbz(wQ, lb + "t2")
                    a.label(lb + "q2")
                    if not s64:
                        if sc_h:
                            a.e(ldr_d_o(14, wP)); a.e(fcvtl4s(14, 14)); a.e(A.add_i(wP, wP, 8))
                            if prs:
                                a.e(ldr_d_o(15, wP1)); a.e(fcvtl4s(15, 15)); a.e(A.add_i(wP1, wP1, 8))
                        else:
                            a.e(ld2_4s(0, wP)); a.e(uzp1_8h(14, 0, 0)); a.e(fcvtl4s(14, 14)); a.e(A.add_i(wP, wP, 32))
                            if prs:
                                a.e(ld2_4s(0, wP1)); a.e(uzp1_8h(15, 0, 0)); a.e(fcvtl4s(15, 15)); a.e(A.add_i(wP1, wP1, 32))
                    for pair in range(2):
                        if s64:
                            a.e(ld1r8h(14, wP)); a.e(fcvtl4s(14, 14)); a.e(A.add_i(wP, wP, sc_step))
                            if prs:
                                a.e(ld1r8h(15, wP1)); a.e(fcvtl4s(15, 15)); a.e(A.add_i(wP1, wP1, sc_step))
                        xo, wo = 64 * pair, 32 * pair
                        a.e(ldp_q(24, 25, wA, xo)); a.e(ldp_q(26, 27, wA, xo + 32))
                        a.e(ldp_q(0, 1, wW, wo)); a.e(ldp_q(2, 3, wW1, wo))
                        for k in range(4):
                            a.e(and16(4 + k, k, 18)); a.e(ushr4(8 + k, k))
                        for k in range(4):
                            a.e(tbl(4 + k, 17, 4 + k)); a.e(tbl(8 + k, 17, 8 + k))
                        a.e(eor16(12, 12, 12)); a.e(eor16(13, 13, 13))
                        a.e(eor16(0, 0, 0)); a.e(eor16(1, 1, 1))
                        a.e(sdot(12, 4, 24)); a.e(sdot(12, 8, 25))
                        a.e(sdot(13, 5, 26)); a.e(sdot(13, 9, 27))
                        a.e(sdot(0, 6, 24)); a.e(sdot(0, 10, 25))
                        a.e(sdot(1, 7, 26)); a.e(sdot(1, 11, 27))
                        a.e(scvtf4s(12, 12)); a.e(scvtf4s(13, 13))
                        a.e(scvtf4s(0, 0)); a.e(scvtf4s(1, 1))
                        b0 = 2 * pair
                        a.e(fmla4s_e(20 + b0, 12, 14, 0 if s64 else b0)); a.e(fmla4s_e(21 + b0, 13, 14, 0 if s64 else b0 + 1))
                        a.e(fmla4s_e(28 + b0, 0, s1, 0 if s64 else b0)); a.e(fmla4s_e(29 + b0, 1, s1, 0 if s64 else b0 + 1))
                    a.e(A.add_i(wA, wA, 128)); a.e(A.add_i(wW, wW, 64)); a.e(A.add_i(wW1, wW1, 64))
                    a.e(subs_i(wQ, wQ, 1)); a.bcond(1, lb + "q2")
                    a.label(lb + "t2")
                    a.cbz(wT2, lb + "e2")
                    if s64:
                        a.e(ld1r8h(14, wP)); a.e(fcvtl4s(14, 14)); a.e(A.add_i(wP, wP, sc_step))
                        if prs:
                            a.e(ld1r8h(15, wP1)); a.e(fcvtl4s(15, 15)); a.e(A.add_i(wP1, wP1, sc_step))
                    a.label(lb + "b2")
                    a.e(ld1_1(24, wA)); a.e(A.add_i(wA, wA, 16))
                    a.e(ld1_1(25, wA)); a.e(A.add_i(wA, wA, 16))
                    a.e(ld1_1(0, wW)); a.e(A.add_i(wW, wW, 16))
                    a.e(ld1_1(1, wW1)); a.e(A.add_i(wW1, wW1, 16))
                    a.e(and16(4, 0, 18)); a.e(ushr4(8, 0))
                    a.e(and16(5, 1, 18)); a.e(ushr4(9, 1))
                    a.e(tbl(4, 17, 4)); a.e(tbl(8, 17, 8))
                    a.e(tbl(5, 17, 5)); a.e(tbl(9, 17, 9))
                    a.e(eor16(12, 12, 12)); a.e(eor16(13, 13, 13))
                    a.e(sdot(12, 4, 24)); a.e(sdot(12, 8, 25))
                    a.e(sdot(13, 5, 24)); a.e(sdot(13, 9, 25))
                    if not s64:
                        a.e(ld1r8h(14, wP)); a.e(fcvtl4s(14, 14)); a.e(A.add_i(wP, wP, sc_step))
                        if prs:
                            a.e(ld1r8h(15, wP1)); a.e(fcvtl4s(15, 15)); a.e(A.add_i(wP1, wP1, sc_step))
                    a.e(scvtf4s(12, 12)); a.e(scvtf4s(13, 13))
                    a.e(fmla4s_e(20, 12, 14, 0)); a.e(fmla4s_e(28, 13, s1, 0))
                    a.e(subs_i(wT2, wT2, 1)); a.bcond(1, lb + "b2")
                    a.label(lb + "e2")
                    a.e(fadd4s(20, 20, 21)); a.e(fadd4s(22, 22, 23)); a.e(fadd4s(20, 20, 22))
                    a.e(faddp4s(20, 20, 20)); a.e(faddps(20, 20)); a.e(fcvtns_w(wT1, 20)); a.e(sxtw_x(wT1, wT1)); a.e(str_post_x(wT1, wD))
                    a.e(fadd4s(28, 28, 29)); a.e(fadd4s(30, 30, 31)); a.e(fadd4s(28, 28, 30))
                    a.e(faddp4s(28, 28, 28)); a.e(faddps(28, 28)); a.e(fcvtns_w(wT1, 28)); a.e(sxtw_x(wT1, wT1)); a.e(str_post_x(wT1, wD))
                    a.e(A.mov(wW, wW1))
                    if prs:
                        a.e(A.mov(wB, wP1))
                    a.e(A.sub_i(wC, wC, 2)); a.b(lb + "r2")
                    a.label(lb + "r1ck")
                    a.cbz(wC, lb + "g")
            a.label(lb + "r")
            if flt and s64 and prs and sc_h:
                # v1.1 k2_tbl_1r winner for single-core (8.185 ms median / 7.073 ms min vs 10.517 ms v1.0, -22%!)
                a.e(A.add_i(wA, wX, 0)); a.e(A.add_i(wP, wB, 0)); a.e(lsr_i(wQ, wN, 3))
                a.e(lsl_i(wT2, wQ, 3)); a.e(A.sub_r(wT2, wN, wT2))
                for r in (20, 21, 22, 23): a.e(eor16(r, r, r))
                a.cbz(wQ, lb + "t")
                a.label(lb + "q")
                a.e(ldr_d_o(14, wP)); a.e(fcvtl4s(14, 14)); a.e(A.add_i(wP, wP, 8))
                a.e(0xF9800000 | ((256 // 8) << 10) | (wW << 5))  # prfm pldl1keep, [wW, #256]
                for si in range(4):
                    a.e(ldp_q(0, 1, wW, 32 * si))
                    a.e(ldp_q(24, 25, wA, 64 * si)); a.e(ldp_q(26, 27, wA, 64 * si + 32))
                    a.e(and16(4, 0, 18)); a.e(ushr4(8, 0))
                    a.e(and16(5, 1, 18)); a.e(ushr4(9, 1))
                    a.e(tbl(4, 17, 4)); a.e(tbl(8, 17, 8))
                    a.e(tbl(5, 17, 5)); a.e(tbl(9, 17, 9))
                    a.e(eor16(12, 12, 12)); a.e(eor16(13, 13, 13))
                    a.e(sdot(12, 4, 24)); a.e(sdot(13, 8, 25))
                    a.e(sdot(12, 5, 26)); a.e(sdot(13, 9, 27))
                    a.e(add4s(12, 12, 13)); a.e(scvtf4s(12, 12))
                    a.e(fmla4s_e(20 + si, 12, 14, si))
                a.e(A.add_i(wW, wW, 128)); a.e(A.add_i(wA, wA, 256))
                a.e(subs_i(wQ, wQ, 1)); a.bcond(1, lb + "q")
                a.label(lb + "t")
                a.cbz(wT2, lb + "e")
                a.e(A.movz(wQ, 0))
                a.label(lb + "b")
                a.e(A.cmp_i(wQ, 0)); a.bcond(1, lb + "bsk")
                a.e(ld1r8h(27, wP)); a.e(fcvtl4s(27, 27)); a.e(A.add_i(wP, wP, sc_step))
                a.label(lb + "bsk")
                a.e(ld1_1(0, wW)); a.e(A.add_i(wW, wW, 16))
                a.e(and16(4, 0, 18)); a.e(ushr4(8, 0))
                a.e(tbl(4, 17, 4)); a.e(tbl(8, 17, 8))
                a.e(ld1_1(24, wA)); a.e(A.add_i(wA, wA, 16))
                a.e(ld1_1(25, wA)); a.e(A.add_i(wA, wA, 16))
                a.e(eor16(26, 26, 26))
                a.e(sdot(26, 4, 24)); a.e(sdot(26, 8, 25))
                a.e(scvtf4s(26, 26)); a.e(fmla4s_e(20, 26, 27, 0))
                a.e(0xD2400000 | (wQ << 5) | wQ)  # eor wQ, wQ, #1
                a.e(subs_i(wT2, wT2, 1)); a.bcond(1, lb + "b")
            else:
                a.e(A.add_i(wA, wX, 0)); a.e(A.add_i(wP, wB, 0)); a.e(lsr_i(wQ, wN, 2))
                a.e(lsl_i(wT2, wQ, 2)); a.e(A.sub_r(wT2, wN, wT2))
                for r in (20, 21, 22, 23):
                    a.e(eor16(r, r, r))
                a.cbz(wQ, lb + "t")
                a.label(lb + "q")
                if flt:
                    a.e(ldp_q(0, 1, wW, 0)); a.e(ldp_q(2, 3, wW, 32)); a.e(A.add_i(wW, wW, 64))
                    a.e(ldp_q(24, 25, wA, 0)); a.e(ldp_q(26, 27, wA, 32))
                    a.e(ldp_q(28, 29, wA, 64)); a.e(ldp_q(30, 31, wA, 96)); a.e(A.add_i(wA, wA, 128))
                    for k in range(4):
                        a.e(and16(4 + k, k, 18)); a.e(ushr4(8 + k, k))
                    for k in range(4):
                        a.e(tbl(4 + k, 17, 4 + k)); a.e(tbl(8 + k, 17, 8 + k))
                    if s64:
                        a.e(ld1r8h(0, wP)); a.e(fcvtl4s(0, 0)); a.e(A.add_i(wP, wP, sc_step))
                        a.e(ld1r8h(1, wP)); a.e(fcvtl4s(1, 1)); a.e(A.add_i(wP, wP, sc_step))
                    elif sc_h:
                        a.e(ldr_d_o(0, wP)); a.e(fcvtl4s(0, 0)); a.e(A.add_i(wP, wP, 8))
                    else:
                        a.e(ld2_4s(0, wP)); a.e(uzp1_8h(0, 0, 0)); a.e(fcvtl4s(0, 0)); a.e(A.add_i(wP, wP, 32))
                    for k in range(4):
                        a.e(eor16(12 + k, 12 + k, 12 + k))
                    for k in range(4):
                        a.e(sdot(12 + k, 4 + k, 24 + 2 * k)); a.e(sdot(12 + k, 8 + k, 25 + 2 * k))
                    for k in range(4):
                        a.e(scvtf4s(12 + k, 12 + k))
                    for k in range(4):
                        a.e(fmla4s_e(20 + k, 12 + k, (k >> 1) if s64 else 0, 0 if s64 else k))
                else:
                    a.e(ld1x4(0, wW))
                    a.e(ld1x4(24, wA)); a.e(ld1x4(28, wA))
                    for k in range(4):
                        a.e(and16(4 + k, k, 18)); a.e(ushr4(8 + k, k))
                    for k in range(4):
                        a.e(tbl(4 + k, 17, 4 + k)); a.e(tbl(8 + k, 17, 8 + k))
                    for k in range(4):
                        a.e(eor16(12 + k, 12 + k, 12 + k))
                    for k in range(4):
                        a.e(sdot(12 + k, 4 + k, 24 + 2 * k)); a.e(sdot(12 + k, 8 + k, 25 + 2 * k))
                    for k in range(4):
                        a.e(ld1r4s(k, wP)); a.e(A.add_i(wP, wP, 8))
                    for k in range(4):
                        a.e(mla4s(20 + k, 12 + k, k))
                a.e(subs_i(wQ, wQ, 1)); a.bcond(1, lb + "q")
                a.label(lb + "t")
                a.cbz(wT2, lb + "e")
                if flt and s64:
                    a.e(ld1r8h(27, wP)); a.e(fcvtl4s(27, 27)); a.e(A.add_i(wP, wP, sc_step))
                a.label(lb + "b")
                a.e(ld1_1(0, wW)); a.e(A.add_i(wW, wW, 16))
                a.e(and16(4, 0, 18)); a.e(ushr4(8, 0))
                a.e(tbl(4, 17, 4)); a.e(tbl(8, 17, 8))
                a.e(ld1_1(24, wA)); a.e(A.add_i(wA, wA, 16))
                a.e(ld1_1(25, wA)); a.e(A.add_i(wA, wA, 16))
                a.e(eor16(26, 26, 26))
                a.e(sdot(26, 4, 24)); a.e(sdot(26, 8, 25))
                if flt and s64:
                    a.e(scvtf4s(26, 26)); a.e(fmla4s_e(20, 26, 27, 0))
                else:
                    sc_ldf(a, 27, 26, wP) if flt else a.e(ld1r4s(27, wP)); a.e(A.add_i(wP, wP, sc_step))
                    a.e(fadd4s(20, 20, 26) if flt else mla4s(20, 26, 27))
                a.e(subs_i(wT2, wT2, 1)); a.bcond(1, lb + "b")
            a.label(lb + "e")
            a.e((fadd4s if flt else add4s)(20, 20, 21)); a.e((fadd4s if flt else add4s)(22, 22, 23)); a.e((fadd4s if flt else add4s)(20, 20, 22))
            sc_fin(a, wT1) if flt else (a.e(addv_s(20, 20)), a.e(smov_x(wT1, 20))); a.e(str_post_x(wT1, wD))
            if prs:
                if s64:
                    a.e(lsr_i(wT1, wK, 6)); a.e(lsl_i(wT1, wT1, sc_sh))
                else:
                    a.e(lsl_i(wT1, wN, sc_sh))
                a.e(A.add_r(wB, wB, wT1))
            a.e(subs_i(wC, wC, 1)); a.bcond(1, lb + "r")
            a.b(lb + "g")
            a.label(lb + "d")
            a.e(A.RET)
            a.label(lb + "z")
        elif op == J.MATMUL4:
            tags = set(arg[4:])
            prs = "s" in tags; s64 = "64" in tags
            blk = 64 if s64 else 32
            w, x, sc, y = arg[:4]
            if w not in pks or x not in i8m or (sc not in arr and sc not in h16m) or y not in arr:
                raise ValueError("matmul4s(paket, int8, dizi, dizi, R, K, B[, T]) bekleniyordu")
            sc_h = sc in h16m; sc_sh = 1 if sc_h else 3; sc_step = 2 if sc_h else 8
            tt = vs.pop(); vtypes.pop()
            bb = vs.pop(); vtypes.pop()
            kk = vs.pop(); vtypes.pop()
            rr = vs.pop(); vtypes.pop()
            if vs:
                raise ValueError("ifade cok karmasik")
            offw, nw = pks[w]
            offx, nx = i8m[x]
            offs, ns = h16m[sc] if sc_h else arr[sc]
            offy, ny = arr[y]
            fr = [9, 10, 11, 12, 13, 14, 15] + [q for q in range(8) if q not in (tt, kk, rr, bb)]
            rw, rx, rs, ry, sy, t1, t2, g = fr[:8]
            lb = "mm" + str(len(a.w))
            a.e(A.cmp_i(tt, 8)); a.bcond(8, "oob")
            a.cbz(bb, "oob"); load_imm(a, t1, 1024); a.e(A.cmp_r(bb, t1)); a.bcond(8, "oob")
            a.cbz(rr, "oob"); load_imm(a, t1, 1048576); a.e(A.cmp_r(rr, t1)); a.bcond(8, "oob")
            a.cbz(kk, "oob"); a.e((and63 if s64 else and31)(t1, kk)); a.cbnz(t1, "oob")
            load_imm(a, t1, 1048576); a.e(A.cmp_r(kk, t1)); a.bcond(8, "oob")
            a.e(umulh(t2, rr, kk)); a.cbnz(t2, "oob")
            a.e(mul_x(t1, rr, kk))
            load_imm(a, t2, 0x7FFFFFFF); a.e(A.cmp_r(t1, t2)); a.bcond(8, "oob")
            load_imm(a, t2, nw); a.e(A.cmp_r(t1, t2)); a.bcond(8, "oob")
            if prs:
                load_imm(a, t2, blk * ns); a.e(A.cmp_r(t1, t2)); a.bcond(8, "oob")
            else:
                a.e(lsr_i(t2, kk, 6 if s64 else 5)); load_imm(a, g, ns); a.e(A.cmp_r(t2, g)); a.bcond(8, "oob")
            # v1.4 auto-thread heuristic when T == 0: calibrated on live bq-uni-termux (T=8 wins B=1/4/8!).
            # v1.6 default policy (A.4): T=0 -> T=1 (never T=8)
            a.cbnz(tt, lb + "th")
            a.e(A.movz(tt, 1))
            a.label(lb + "th")
            a.e(umulh(t2, bb, kk)); a.cbnz(t2, "oob")
            a.e(mul_x(t1, bb, kk)); load_imm(a, t2, nx); a.e(A.cmp_r(t1, t2)); a.bcond(8, "oob")
            a.e(umulh(t2, bb, rr)); a.cbnz(t2, "oob")
            a.e(mul_x(t1, bb, rr)); load_imm(a, t2, ny); a.e(A.cmp_r(t1, t2)); a.bcond(8, "oob")
            load_imm(a, rw, offw); a.e(A.add_r(rw, rw, 28))
            load_imm(a, rx, offx); a.e(A.add_r(rx, rx, 28))
            load_imm(a, rs, offs); a.e(A.add_r(rs, rs, 28))
            load_imm(a, ry, offy); a.e(A.add_r(ry, ry, 28))
            load_imm(a, sy, syn); a.e(A.add_r(sy, sy, 28))
            a.e(str_o(rw, sy, 8)); a.e(str_o(rx, sy, 16)); a.e(str_o(rs, sy, 24)); a.e(str_o(ry, sy, 32))
            a.e(str_o(rr, sy, 40)); a.e(str_o(kk, sy, 48)); a.e(str_o(tt, sy, 120)); a.e(str_o(bb, sy, 128))
            a.e(str_o(31, sy, 0))
            # v1.5 grain=16 (65536w) for both B=4 and B=8: prevents LITTLE-core tail stalls (6.449 vs 9.524 ms!)
            a.e(A.movz(g, 1))
            load_imm(a, t2, 65536 if (s64 and prs and sc_h) else 32768)
            a.label(lb + "G")
            a.e(mul_x(t1, g, kk)); a.e(A.cmp_r(t1, t2)); a.bcond(2, lb + "H")
            a.e(mul_x(t1, g, tt)); a.e(lsl_i(t1, t1, 2)); a.e(A.cmp_r(t1, rr)); a.bcond(2, lb + "H")
            a.e(lsl_i(g, g, 1)); a.b(lb + "G")
            a.label(lb + "H")
            a.e(str_o(g, sy, 56))
            # v1.4 unified 64w-group packer for prs+sc_h when K >= 256 and K % 256 == 0:
            #   - First B8 = (B//8)*8 tokens in 512B chunks: [g: tok0(64B)..tok7(64B)]
            #   - Next B4_rem = ((B-B8)//4)*4 tokens in 256B chunks: [g: tok0(64B)..tok3(64B)]
            # Eliminates L1D cache-set conflict aliasing and enables single-pass dual-buffered 1r8t + 1r4t!
            load_imm(a, 0, syn); a.e(A.add_r(0, 0, 28))
            a.e(ldr_o(1, 0, 48))   # K
            a.e(ldr_o(2, 0, 128))  # B
            a.e(ldr_o(3, 0, 16))   # wX
            load_imm(a, 4, mm_xbuf); a.e(A.add_r(4, 4, 28))
            a.e(str_o(31, 0, 136))
            if prs and sc_h:
                a.e(lsr_i(5, 2, 2)); a.e(lsl_i(5, 5, 2))  # B4_tot
                a.cbz(5, lb + "pkd")
                a.e(lsr_i(7, 1, 8)); a.cbz(7, lb + "pkd")  # K >= 256
                a.e(lsl_i(6, 7, 8)); a.e(A.sub_r(6, 1, 6)) # x6 = K % 256
                a.cbnz(6, lb + "pkd")                      # require K % 256 == 0
                a.e(lsr_i(7, 1, 6))             # ng = K // 64
                a.e(umulh(6, 5, 1)); a.cbnz(6, lb + "pkd")
                a.e(mul_x(6, 5, 1))
                load_imm(a, 14, mm_xbuf_bytes); a.e(A.cmp_r(6, 14)); a.bcond(8, lb + "pkd")
                a.e(str_o(4, 0, 136))
                a.e(A.mov(8, 4))                # dst cursor
                a.e(lsr_i(13, 2, 3)); a.e(lsl_i(13, 13, 3))  # B8 = (B//8)*8
                a.e(A.movz(9, 0))               # t0 = 0
                a.label(lb + "pk8")
                a.e(A.cmp_r(9, 13)); a.bcond(2, lb + "pk4i")
                a.e(A.movz(10, 0))              # g = 0
                a.label(lb + "pk8g")
                a.e(A.cmp_r(10, 7)); a.bcond(2, lb + "pk8n")
                a.e(lsl_i(11, 10, 6))           # g * 64
                a.e(mul_x(12, 9, 1)); a.e(A.add_r(12, 12, 11)); a.e(A.add_r(12, 3, 12))
                for tok in range(8):
                    a.e(ldp_q(0, 1, 12, 0)); a.e(stp_q(0, 1, 8, 0))
                    a.e(ldp_q(0, 1, 12, 32)); a.e(stp_q(0, 1, 8, 32))
                    a.e(A.add_i(8, 8, 64))
                    if tok < 7: a.e(A.add_r(12, 12, 1))
                a.e(A.add_i(10, 10, 1)); a.b(lb + "pk8g")
                a.label(lb + "pk8n")
                a.e(A.add_i(9, 9, 8)); a.b(lb + "pk8")
                a.label(lb + "pk4i")
                a.e(A.cmp_r(9, 5)); a.bcond(2, lb + "pkd")
                a.e(A.movz(10, 0))              # g = 0
                a.label(lb + "pk4g")
                a.e(A.cmp_r(10, 7)); a.bcond(2, lb + "pkd")
                a.e(lsl_i(11, 10, 6))
                a.e(mul_x(12, 9, 1)); a.e(A.add_r(12, 12, 11)); a.e(A.add_r(12, 3, 12))
                for tok in range(4):
                    a.e(ldp_q(0, 1, 12, 0)); a.e(stp_q(0, 1, 8, 0))
                    a.e(ldp_q(0, 1, 12, 32)); a.e(stp_q(0, 1, 8, 32))
                    a.e(A.add_i(8, 8, 64))
                    if tok < 3: a.e(A.add_r(12, 12, 1))
                a.e(A.add_i(10, 10, 1)); a.b(lb + "pk4g")
            else:
                a.e(lsr_i(5, 2, 2)); a.e(lsl_i(5, 5, 2))
                a.cbz(5, lb + "pkd")
                a.e(lsr_i(7, 1, 7)); a.cbz(7, lb + "pkd")
                a.e(umulh(6, 5, 1)); a.cbnz(6, lb + "pkd")
                a.e(mul_x(6, 5, 1))
                load_imm(a, 14, mm_xbuf_bytes); a.e(A.cmp_r(6, 14)); a.bcond(8, lb + "pkd")
                a.e(str_o(4, 0, 136))
                a.e(A.mov(8, 4)); a.e(A.movz(9, 0))
                a.label(lb + "pkt")
                a.e(A.cmp_r(9, 5)); a.bcond(2, lb + "pkd")
                a.e(A.movz(10, 0))
                a.label(lb + "pkc")
                a.e(A.cmp_r(10, 7)); a.bcond(2, lb + "pktn")
                a.e(lsl_i(11, 10, 7))
                a.e(mul_x(12, 9, 1)); a.e(A.add_r(12, 12, 11)); a.e(A.add_r(12, 3, 12))
                for tok in range(4):
                    for off in (0, 32, 64, 96):
                        a.e(ldp_q(0, 1, 12, off)); a.e(stp_q(0, 1, 8, off))
                    a.e(A.add_i(8, 8, 128))
                    if tok < 3: a.e(A.add_r(12, 12, 1))
                a.e(A.add_i(10, 10, 1)); a.b(lb + "pkc")
                a.label(lb + "pktn")
                a.e(A.add_i(9, 9, 4)); a.b(lb + "pkt")
            a.label(lb + "pkd")
            emit_pool_dispatch(lb)
            # Worker: 4-token tiled weight-reuse kernel (v14=TABLO, v15=0x0F, v16..v31 = 4 tokens x 4 slots).
            wS, wK, wR, wG, wO, wC, wP, wT1, wT2 = 0, 1, 2, 3, 4, 5, 6, 7, 8
            wW, wX, wB, wD, wN, wQ, wBoff, wXp, wT0 = 9, 10, 11, 12, 13, 14, 15, 16, 17
            a.label(lb + "w")
            load_imm(a, wS, syn); a.e(A.add_r(wS, wS, 28))
            a.e(ldr_o(wK, wS, 48)); a.e(ldr_o(wR, wS, 40)); a.e(ldr_o(wG, wS, 56))
            load_imm(a, wT1, tabo); a.e(A.add_r(wT1, wT1, 28)); a.e(ld1_1(14, wT1))
            a.e(movi_imm(15, 0x0F))
            a.e(lsr_i(wN, wK, 5))
            a.label(lb + "rg")
            a.e(ldadd_x(wG, wS, wO))
            a.e(A.cmp_r(wO, wR)); a.bcond(2, lb + "wd")
            # Coarse big.LITTLE row chunk loop: process wC rows [wO..min(wO+wG,wR)) per atomic pull!
            a.e(A.add_r(wC, wO, wG)); a.e(A.cmp_r(wC, wR)); a.bcond(9, lb + "mc")
            a.e(A.mov(wC, wR))
            a.label(lb + "mc")
            a.e(A.sub_r(wC, wC, wO))
            a.label(lb + "rl")
            # Process this row `wO` across all B tokens:
            #   - For prs+sc_h packed (64w groups, K%256==0): v1.4 dual-buffered 1r8t_db_il -> 1r4t_db -> 1t tail
            #   - Otherwise: existing 4q/4t/1t path
            a.e(A.movz(wT0, 0))
            a.label(lb + "tk")
            if prs and sc_h:
                a.e(ldr_o(wT1, wS, 136))
                a.cbz(wT1, lb + "t1")
                a.e(ldr_o(wT2, wS, 128))
                a.e(A.add_i(wP, wT0, 8)); a.e(A.cmp_r(wP, wT2)); a.bcond(8, lb + "d4c")
                # --- v1.4 b8_db_il (s64+half) / b8_db_il_s32 (s32+half) ---
                # Keep x0=wS, x1=wK, x2=wR, x3=wG, x4=wO, x5=wC, x17=wT0 untouched!
                dWp, dPp, dXp, dQ, dYs, dT1, dT2, dD = 6, 7, 8, 9, 10, 11, 12, 13
                a.e(lsr_i(dT1, wK, 1)); a.e(mul_x(dT1, wO, dT1)); a.e(ldr_o(dWp, wS, 8)); a.e(A.add_r(dWp, dWp, dT1))
                a.e(lsr_i(dT1, wK, 5 if s64 else 4)); a.e(mul_x(dT1, wO, dT1)); a.e(ldr_o(dPp, wS, 24)); a.e(A.add_r(dPp, dPp, dT1))
                a.e(mul_x(dT1, wT0, wK)); a.e(ldr_o(dXp, wS, 136)); a.e(A.add_r(dXp, dXp, dT1))
                a.e(mul_x(dT1, wT0, wR)); a.e(A.add_r(dT1, dT1, wO)); a.e(lsl_i(dT1, dT1, 3))
                a.e(ldr_o(dD, wS, 32)); a.e(A.add_r(dD, dD, dT1))
                a.e(lsl_i(dYs, wR, 3))
                a.e(lsr_i(dQ, wK, 8))
                for rv in range(16, 24): a.e(eor16(rv, rv, rv))
                # Prologue si=0 -> v4..v7; scales -> v12 (s64) or v12,v13 (s32)
                a.e(ldp_q(0, 1, dWp, 0))
                a.e(and16(4, 0, 15)); a.e(ushr4(5, 0)); a.e(and16(6, 1, 15)); a.e(ushr4(7, 1))
                a.e(tbl(4, 14, 4)); a.e(tbl(5, 14, 5)); a.e(tbl(6, 14, 6)); a.e(tbl(7, 14, 7))
                if s64:
                    a.e(ldr_d_o(12, dPp)); a.e(fcvtl4s(12, 12)); a.e(A.add_i(dPp, dPp, 8))
                else:
                    a.e(ldr_d_o(12, dPp)); a.e(fcvtl4s(12, 12))
                    a.e(ldr_d_o(13, dPp, 8)); a.e(fcvtl4s(13, 13))
                    a.e(A.add_i(dPp, dPp, 16))
                a.label(lb + "b8q")
                a.e(0xF9800000 | ((256 // 8) << 10) | (dWp << 5))
                a.e(0xF9800000 | ((512 // 8) << 10) | (dWp << 5))
                for si in range(4):
                    cur = 4 if (si & 1) == 0 else 8
                    nxt = 8 if (si & 1) == 0 else 4
                    if si < 3:
                        a.e(ldp_q(0, 1, dWp, 32 * (si + 1)))
                        a.e(and16(nxt, 0, 15)); a.e(ushr4(nxt + 1, 0))
                        a.e(and16(nxt + 2, 1, 15)); a.e(ushr4(nxt + 3, 1))
                    for tok in range(8):
                        bo = 64 * tok
                        a.e(ldp_q(0, 1, dXp, bo)); a.e(ldp_q(2, 3, dXp, bo + 32))
                        if si < 3 and tok < 4:
                            a.e(tbl(nxt + tok, 14, nxt + tok))
                        a.e(eor16(24 + tok, 24 + tok, 24 + tok))
                        if s64:
                            a.e(sdot(24 + tok, cur, 0)); a.e(sdot(24 + tok, cur + 1, 1))
                            a.e(sdot(24 + tok, cur + 2, 2)); a.e(sdot(24 + tok, cur + 3, 3))
                        else:
                            a.e(sdot(24 + tok, cur, 0)); a.e(sdot(24 + tok, cur + 1, 1))
                    if s64:
                        for tok in range(8): a.e(scvtf4s(24 + tok, 24 + tok))
                        for tok in range(8): a.e(fmla4s_e(16 + tok, 24 + tok, 12, si))
                    else:
                        sc_r = 12 if si < 2 else 13
                        l0 = 2 * (si & 1); l1 = l0 + 1
                        for tok in range(8):
                            a.e(scvtf4s(24 + tok, 24 + tok))
                            a.e(fmla4s_e(16 + tok, 24 + tok, sc_r, l0))
                        for tok in range(8):
                            a.e(ldp_q(2, 3, dXp, 64 * tok + 32))
                            a.e(eor16(24 + tok, 24 + tok, 24 + tok))
                            a.e(sdot(24 + tok, cur + 2, 2)); a.e(sdot(24 + tok, cur + 3, 3))
                        for tok in range(8):
                            a.e(scvtf4s(24 + tok, 24 + tok))
                            a.e(fmla4s_e(16 + tok, 24 + tok, sc_r, l1))
                    a.e(A.add_i(dXp, dXp, 512))
                a.e(A.add_i(dWp, dWp, 128))
                a.e(subs_i(dQ, dQ, 1)); a.bcond(0, lb + "b8e")
                a.e(ldp_q(0, 1, dWp, 0))
                a.e(and16(4, 0, 15)); a.e(ushr4(5, 0)); a.e(and16(6, 1, 15)); a.e(ushr4(7, 1))
                a.e(tbl(4, 14, 4)); a.e(tbl(5, 14, 5)); a.e(tbl(6, 14, 6)); a.e(tbl(7, 14, 7))
                if s64:
                    a.e(ldr_d_o(12, dPp)); a.e(fcvtl4s(12, 12)); a.e(A.add_i(dPp, dPp, 8))
                else:
                    a.e(ldr_d_o(12, dPp)); a.e(fcvtl4s(12, 12))
                    a.e(ldr_d_o(13, dPp, 8)); a.e(fcvtl4s(13, 13))
                    a.e(A.add_i(dPp, dPp, 16))
                a.b(lb + "b8q")
                a.label(lb + "b8e")
                for tok in range(8):
                    rv = 16 + tok
                    a.e(faddp4s(rv, rv, rv)); a.e(faddps(rv, rv)); a.e(fcvtns_w(dT1, rv)); a.e(sxtw_x(dT1, dT1))
                    a.e(str_o(dT1, dD, 0))
                    if tok < 7: a.e(A.add_r(dD, dD, dYs))
                a.e(A.add_i(wT0, wT0, 8)); a.b(lb + "tk")
                # --- v1.4 b4_1r4t_db (s64+half) / b4_1r4t_db_s32 (s32+half) ---
                a.label(lb + "d4c")
                a.e(A.add_i(wP, wT0, 4)); a.e(A.cmp_r(wP, wT2)); a.bcond(8, lb + "t1")
                a.e(lsr_i(dT1, wK, 1)); a.e(mul_x(dT1, wO, dT1)); a.e(ldr_o(dWp, wS, 8)); a.e(A.add_r(dWp, dWp, dT1))
                a.e(lsr_i(dT1, wK, 5 if s64 else 4)); a.e(mul_x(dT1, wO, dT1)); a.e(ldr_o(dPp, wS, 24)); a.e(A.add_r(dPp, dPp, dT1))
                a.e(mul_x(dT1, wT0, wK)); a.e(ldr_o(dXp, wS, 136)); a.e(A.add_r(dXp, dXp, dT1))
                a.e(mul_x(dT1, wT0, wR)); a.e(A.add_r(dT1, dT1, wO)); a.e(lsl_i(dT1, dT1, 3))
                a.e(ldr_o(dD, wS, 32)); a.e(A.add_r(dD, dD, dT1))
                a.e(lsl_i(dYs, wR, 3))
                a.e(lsr_i(dQ, wK, 8))
                for rv in range(16, 20): a.e(eor16(rv, rv, rv))
                a.e(ldp_q(0, 1, dWp, 0))
                a.e(and16(4, 0, 15)); a.e(ushr4(5, 0)); a.e(and16(6, 1, 15)); a.e(ushr4(7, 1))
                a.e(tbl(4, 14, 4)); a.e(tbl(5, 14, 5)); a.e(tbl(6, 14, 6)); a.e(tbl(7, 14, 7))
                if s64:
                    a.e(ldr_d_o(12, dPp)); a.e(fcvtl4s(12, 12)); a.e(A.add_i(dPp, dPp, 8))
                else:
                    a.e(ldr_d_o(12, dPp)); a.e(fcvtl4s(12, 12))
                    a.e(ldr_d_o(13, dPp, 8)); a.e(fcvtl4s(13, 13))
                    a.e(A.add_i(dPp, dPp, 16))
                a.label(lb + "b4q")
                a.e(0xF9800000 | ((256 // 8) << 10) | (dWp << 5))
                a.e(0xF9800000 | ((512 // 8) << 10) | (dWp << 5))
                for si in range(4):
                    cur = 4 if (si & 1) == 0 else 8
                    nxt = 8 if (si & 1) == 0 else 4
                    if si < 3:
                        a.e(ldp_q(0, 1, dWp, 32 * (si + 1)))
                        a.e(and16(nxt, 0, 15)); a.e(ushr4(nxt + 1, 0))
                        a.e(and16(nxt + 2, 1, 15)); a.e(ushr4(nxt + 3, 1))
                        a.e(tbl(nxt, 14, nxt)); a.e(tbl(nxt + 1, 14, nxt + 1))
                        a.e(tbl(nxt + 2, 14, nxt + 2)); a.e(tbl(nxt + 3, 14, nxt + 3))
                    for tok in range(4):
                        bo = 64 * tok
                        a.e(ldp_q(0, 1, dXp, bo)); a.e(ldp_q(2, 3, dXp, bo + 32))
                        a.e(eor16(24 + tok, 24 + tok, 24 + tok))
                        if s64:
                            a.e(sdot(24 + tok, cur, 0)); a.e(sdot(24 + tok, cur + 1, 1))
                            a.e(sdot(24 + tok, cur + 2, 2)); a.e(sdot(24 + tok, cur + 3, 3))
                        else:
                            a.e(eor16(28 + tok, 28 + tok, 28 + tok))
                            a.e(sdot(24 + tok, cur, 0)); a.e(sdot(24 + tok, cur + 1, 1))
                            a.e(sdot(28 + tok, cur + 2, 2)); a.e(sdot(28 + tok, cur + 3, 3))
                    if s64:
                        for tok in range(4): a.e(scvtf4s(24 + tok, 24 + tok))
                        for tok in range(4): a.e(fmla4s_e(16 + tok, 24 + tok, 12, si))
                    else:
                        sc_r = 12 if si < 2 else 13
                        l0 = 2 * (si & 1); l1 = l0 + 1
                        for tok in range(4):
                            a.e(scvtf4s(24 + tok, 24 + tok)); a.e(scvtf4s(28 + tok, 28 + tok))
                        for tok in range(4):
                            a.e(fmla4s_e(16 + tok, 24 + tok, sc_r, l0))
                            a.e(fmla4s_e(16 + tok, 28 + tok, sc_r, l1))
                    a.e(A.add_i(dXp, dXp, 256))
                a.e(A.add_i(dWp, dWp, 128))
                a.e(subs_i(dQ, dQ, 1)); a.bcond(0, lb + "b4e")
                a.e(ldp_q(0, 1, dWp, 0))
                a.e(and16(4, 0, 15)); a.e(ushr4(5, 0)); a.e(and16(6, 1, 15)); a.e(ushr4(7, 1))
                a.e(tbl(4, 14, 4)); a.e(tbl(5, 14, 5)); a.e(tbl(6, 14, 6)); a.e(tbl(7, 14, 7))
                if s64:
                    a.e(ldr_d_o(12, dPp)); a.e(fcvtl4s(12, 12)); a.e(A.add_i(dPp, dPp, 8))
                else:
                    a.e(ldr_d_o(12, dPp)); a.e(fcvtl4s(12, 12))
                    a.e(ldr_d_o(13, dPp, 8)); a.e(fcvtl4s(13, 13))
                    a.e(A.add_i(dPp, dPp, 16))
                a.b(lb + "b4q")
                a.label(lb + "b4e")
                for tok in range(4):
                    rv = 16 + tok
                    a.e(faddp4s(rv, rv, rv)); a.e(faddps(rv, rv)); a.e(fcvtns_w(dT1, rv)); a.e(sxtw_x(dT1, dT1))
                    a.e(str_o(dT1, dD, 0))
                    if tok < 3: a.e(A.add_r(dD, dD, dYs))
                a.e(A.add_i(wT0, wT0, 4)); a.b(lb + "tk")
            else:
                a.e(ldr_o(wT1, wS, 128))
                a.e(A.add_i(wT2, wT0, 4)); a.e(A.cmp_r(wT2, wT1)); a.bcond(8, lb + "t1")
            # 4-token tile starting at token wT0 for row wO
            a.e(mul_x(wT1, wO, wK)); a.e(lsr_i(wT1, wT1, 1)); a.e(ldr_o(wW, wS, 8)); a.e(A.add_r(wW, wW, wT1))
            a.e(ldr_o(wB, wS, 24))
            if prs:
                if s64:
                    a.e(lsr_i(wT1, wK, 6)); a.e(mul_x(wT1, wO, wT1))
                else:
                    a.e(mul_x(wT1, wO, wN))
                a.e(lsl_i(wT1, wT1, sc_sh)); a.e(A.add_r(wB, wB, wT1))
            a.e(mul_x(wT1, wT0, wK)); a.e(ldr_o(wX, wS, 16)); a.e(A.add_r(wX, wX, wT1))
            a.e(mul_x(wT1, wT0, wR)); a.e(A.add_r(wT1, wT1, wO)); a.e(lsl_i(wT1, wT1, 3))
            a.e(ldr_o(wD, wS, 32)); a.e(A.add_r(wD, wD, wT1))
            a.e(A.mov(wP, wB)); a.e(A.movz(wBoff, 0))
            a.e(lsr_i(wQ, wN, 2))
            a.e(lsl_i(wT2, wQ, 2)); a.e(A.sub_r(wT2, wN, wT2))
            for r in range(16, 32):
                a.e(eor16(r, r, r))
            a.cbz(wQ, lb + "4t")
            a.e(ldr_o(wXp, wS, 136))
            a.cbz(wXp, lb + "4q")
            # Packed fast path: 4 tokens x 128B are contiguous in 512B chunks -> zero L1D aliasing, zero ptr adds!
            a.e(lsr_i(wT1, wT0, 2)); a.e(mul_x(wT1, wT1, wQ)); a.e(lsl_i(wT1, wT1, 9))
            a.e(A.add_r(wXp, wXp, wT1))
            a.label(lb + "4qp")
            a.e(0xF9800000 | ((256 // 8) << 10) | (wW << 5))  # prfm pldl1keep, [wW, #256]
            a.e(ldp_q(0, 1, wW, 0)); a.e(ldp_q(2, 3, wW, 32)); a.e(A.add_i(wW, wW, 64))
            for k in range(4):
                a.e(and16(4 + k, k, 15)); a.e(ushr4(8 + k, k))
            for k in range(4):
                a.e(tbl(4 + k, 14, 4 + k)); a.e(tbl(8 + k, 14, 8 + k))
            if s64:
                a.e(ld1r8h(0, wP)); a.e(fcvtl4s(0, 0)); a.e(A.add_i(wP, wP, sc_step))
                a.e(ld1r8h(3, wP)); a.e(fcvtl4s(3, 3)); a.e(A.add_i(wP, wP, sc_step))
            elif sc_h:
                a.e(ldr_d_o(0, wP)); a.e(fcvtl4s(0, 0)); a.e(A.add_i(wP, wP, 8))
            else:
                a.e(ld2_4s(0, wP)); a.e(uzp1_8h(0, 0, 0)); a.e(fcvtl4s(0, 0)); a.e(A.add_i(wP, wP, 32))
            for tok in range(4):
                bo = 128 * tok
                if s64:
                    # v1.3 pipelined 8-acc s64: odd regs v17,19..31 = int32 sdot accs (cleared before 4t!),
                    # even regs v16,18..30 = fp32 accs. Dual x-buffers (v1,v2) and (v12,v13) break RAW stalls!
                    r0 = 17 + 4 * tok
                    r1 = 19 + 4 * tok
                    a.e(ldp_q(1, 2, wXp, bo)); a.e(ldp_q(12, 13, wXp, bo + 32))
                    a.e(eor16(r0, r0, r0))
                    a.e(sdot(r0, 4, 1)); a.e(sdot(r0, 8, 2))
                    a.e(sdot(r0, 5, 12)); a.e(sdot(r0, 9, 13))
                    a.e(ldp_q(1, 2, wXp, bo + 64)); a.e(ldp_q(12, 13, wXp, bo + 96))
                    a.e(eor16(r1, r1, r1))
                    a.e(sdot(r1, 6, 1)); a.e(sdot(r1, 10, 2))
                    a.e(sdot(r1, 7, 12)); a.e(sdot(r1, 11, 13))
                else:
                    a.e(ldp_q(1, 2, wXp, bo)); a.e(eor16(12, 12, 12))
                    a.e(ldp_q(3, 13, wXp, bo + 32))
                    a.e(sdot(12, 4, 1)); a.e(sdot(12, 8, 2))
                    a.e(eor16(1, 1, 1)); a.e(sdot(1, 5, 3)); a.e(sdot(1, 9, 13))
                    a.e(scvtf4s(12, 12)); a.e(scvtf4s(1, 1))
                    a.e(fmla4s_e(16 + 4 * tok, 12, 0, 0)); a.e(fmla4s_e(16 + 4 * tok + 1, 1, 0, 1))
                    a.e(ldp_q(1, 2, wXp, bo + 64)); a.e(eor16(12, 12, 12))
                    a.e(ldp_q(3, 13, wXp, bo + 96))
                    a.e(sdot(12, 6, 1)); a.e(sdot(12, 10, 2))
                    a.e(eor16(1, 1, 1)); a.e(sdot(1, 7, 3)); a.e(sdot(1, 11, 13))
                    a.e(scvtf4s(12, 12)); a.e(scvtf4s(1, 1))
                    a.e(fmla4s_e(16 + 4 * tok + 2, 12, 0, 2)); a.e(fmla4s_e(16 + 4 * tok + 3, 1, 0, 3))
            if s64:
                for tok in range(4):
                    a.e(scvtf4s(17 + 4 * tok, 17 + 4 * tok))
                    a.e(scvtf4s(19 + 4 * tok, 19 + 4 * tok))
                for tok in range(4):
                    a.e(fmla4s_e(16 + 4 * tok, 17 + 4 * tok, 0, 0))
                    a.e(fmla4s_e(18 + 4 * tok, 19 + 4 * tok, 3, 0))
            a.e(A.add_i(wXp, wXp, 512))
            a.e(subs_i(wQ, wQ, 1)); a.bcond(1, lb + "4qp")
            if s64:
                for tok in range(4):
                    a.e(eor16(17 + 4 * tok, 17 + 4 * tok, 17 + 4 * tok))
                    a.e(eor16(19 + 4 * tok, 19 + 4 * tok, 19 + 4 * tok))
            a.e(lsr_i(wBoff, wN, 2)); a.e(lsl_i(wBoff, wBoff, 7))
            a.b(lb + "4t")
            a.label(lb + "4q")
            # Decode 4 weight blocks (64B = 128 weights) + scales ONCE across all 4 tokens!
            a.e(ldp_q(0, 1, wW, 0)); a.e(ldp_q(2, 3, wW, 32)); a.e(A.add_i(wW, wW, 64))
            for k in range(4):
                a.e(and16(4 + k, k, 15)); a.e(ushr4(8 + k, k))
            for k in range(4):
                a.e(tbl(4 + k, 14, 4 + k)); a.e(tbl(8 + k, 14, 8 + k))
            if s64:
                a.e(ld1r8h(0, wP)); a.e(fcvtl4s(0, 0)); a.e(A.add_i(wP, wP, sc_step))
                a.e(ld1r8h(3, wP)); a.e(fcvtl4s(3, 3)); a.e(A.add_i(wP, wP, sc_step))
            elif sc_h:
                a.e(ldr_d_o(0, wP)); a.e(fcvtl4s(0, 0)); a.e(A.add_i(wP, wP, 8))
            else:
                a.e(ld2_4s(0, wP)); a.e(uzp1_8h(0, 0, 0)); a.e(fcvtl4s(0, 0)); a.e(A.add_i(wP, wP, 32))
            a.e(A.add_r(wXp, wX, wBoff))
            for tok in range(4):
                if s64:
                    a.e(ldp_q(1, 2, wXp, 0)); a.e(eor16(12, 12, 12))
                    a.e(sdot(12, 4, 1)); a.e(sdot(12, 8, 2))
                    a.e(ldp_q(1, 2, wXp, 32)); a.e(eor16(13, 13, 13))
                    a.e(sdot(13, 5, 1)); a.e(sdot(13, 9, 2))
                    a.e(scvtf4s(12, 12)); a.e(scvtf4s(13, 13))
                    a.e(fmla4s_e(16 + 4 * tok, 12, 0, 0)); a.e(fmla4s_e(16 + 4 * tok + 1, 13, 0, 0))
                    a.e(ldp_q(1, 2, wXp, 64)); a.e(eor16(12, 12, 12))
                    a.e(sdot(12, 6, 1)); a.e(sdot(12, 10, 2))
                    a.e(ldp_q(1, 2, wXp, 96)); a.e(eor16(13, 13, 13))
                    a.e(sdot(13, 7, 1)); a.e(sdot(13, 11, 2))
                    a.e(scvtf4s(12, 12)); a.e(scvtf4s(13, 13))
                    a.e(fmla4s_e(16 + 4 * tok + 2, 12, 3, 0)); a.e(fmla4s_e(16 + 4 * tok + 3, 13, 3, 0))
                else:
                    a.e(ldp_q(1, 2, wXp, 0)); a.e(eor16(12, 12, 12))
                    a.e(ldp_q(3, 13, wXp, 32))
                    a.e(sdot(12, 4, 1)); a.e(sdot(12, 8, 2))
                    a.e(eor16(1, 1, 1)); a.e(sdot(1, 5, 3)); a.e(sdot(1, 9, 13))
                    a.e(scvtf4s(12, 12)); a.e(scvtf4s(1, 1))
                    a.e(fmla4s_e(16 + 4 * tok, 12, 0, 0)); a.e(fmla4s_e(16 + 4 * tok + 1, 1, 0, 1))
                    a.e(ldp_q(1, 2, wXp, 64)); a.e(eor16(12, 12, 12))
                    a.e(ldp_q(3, 13, wXp, 96))
                    a.e(sdot(12, 6, 1)); a.e(sdot(12, 10, 2))
                    a.e(eor16(1, 1, 1)); a.e(sdot(1, 7, 3)); a.e(sdot(1, 11, 13))
                    a.e(scvtf4s(12, 12)); a.e(scvtf4s(1, 1))
                    a.e(fmla4s_e(16 + 4 * tok + 2, 12, 0, 2)); a.e(fmla4s_e(16 + 4 * tok + 3, 1, 0, 3))
                if tok < 3:
                    a.e(A.add_r(wXp, wXp, wK))
            a.e(A.add_i(wBoff, wBoff, 128))
            a.e(subs_i(wQ, wQ, 1)); a.bcond(1, lb + "4q")
            a.label(lb + "4t")
            a.cbz(wT2, lb + "4e")
            if s64:
                a.e(ld1r8h(3, wP)); a.e(fcvtl4s(3, 3)); a.e(A.add_i(wP, wP, sc_step))
            a.label(lb + "4b")
            a.e(ld1_1(0, wW)); a.e(A.add_i(wW, wW, 16))
            a.e(and16(1, 0, 15)); a.e(ushr4(2, 0))
            a.e(tbl(1, 14, 1)); a.e(tbl(2, 14, 2))
            if not s64:
                a.e(ld1r8h(3, wP)); a.e(fcvtl4s(3, 3)); a.e(A.add_i(wP, wP, sc_step))
            a.e(A.add_r(wXp, wX, wBoff))
            for tok in range(4):
                a.e(ld1_1(4, wXp)); a.e(A.add_i(wT1, wXp, 16)); a.e(ld1_1(5, wT1))
                a.e(eor16(6, 6, 6))
                a.e(sdot(6, 1, 4)); a.e(sdot(6, 2, 5))
                a.e(scvtf4s(6, 6)); a.e(fmul4s(6, 6, 3))
                a.e(fadd4s(16 + 4 * tok, 16 + 4 * tok, 6))
                if tok < 3:
                    a.e(A.add_r(wXp, wXp, wK))
            a.e(A.add_i(wBoff, wBoff, 32))
            a.e(subs_i(wT2, wT2, 1)); a.bcond(1, lb + "4b")
            a.label(lb + "4e")
            a.e(lsl_i(wT2, wR, 3))
            for tok in range(4):
                b0 = 16 + 4 * tok
                a.e(fadd4s(b0, b0, b0 + 1)); a.e(fadd4s(b0 + 2, b0 + 2, b0 + 3)); a.e(fadd4s(b0, b0, b0 + 2))
                a.e(faddp4s(b0, b0, b0)); a.e(faddps(b0, b0)); a.e(fcvtns_w(wT1, b0)); a.e(sxtw_x(wT1, wT1))
                a.e(str_o(wT1, wD, 0))
                if tok < 3:
                    a.e(A.add_r(wD, wD, wT2))
            a.e(A.add_i(wT0, wT0, 4)); a.b(lb + "tk")
            # 1-token tail
            a.label(lb + "t1")
            a.e(lsr_i(wN, wK, 5))
            a.e(ldr_o(wT1, wS, 128)); a.e(A.cmp_r(wT0, wT1)); a.bcond(2, lb + "rn")
            a.e(mul_x(wT1, wO, wK)); a.e(lsr_i(wT1, wT1, 1)); a.e(ldr_o(wW, wS, 8)); a.e(A.add_r(wW, wW, wT1))
            a.e(ldr_o(wB, wS, 24))
            if prs:
                if s64:
                    a.e(lsr_i(wT1, wK, 6)); a.e(mul_x(wT1, wO, wT1))
                else:
                    a.e(mul_x(wT1, wO, wN))
                a.e(lsl_i(wT1, wT1, sc_sh)); a.e(A.add_r(wB, wB, wT1))
            a.e(mul_x(wT1, wT0, wK)); a.e(ldr_o(wX, wS, 16)); a.e(A.add_r(wX, wX, wT1))
            a.e(mul_x(wT1, wT0, wR)); a.e(A.add_r(wT1, wT1, wO)); a.e(lsl_i(wT1, wT1, 3))
            a.e(ldr_o(wD, wS, 32)); a.e(A.add_r(wD, wD, wT1))
            a.e(A.mov(wP, wB)); a.e(A.mov(wXp, wX))
            a.e(lsr_i(wQ, wN, 2)); a.e(lsl_i(wT2, wQ, 2)); a.e(A.sub_r(wT2, wN, wT2))
            for r in (16, 17, 18, 19):
                a.e(eor16(r, r, r))
            a.cbz(wQ, lb + "1t")
            a.label(lb + "1q")
            a.e(ldp_q(0, 1, wW, 0)); a.e(ldp_q(2, 3, wW, 32)); a.e(A.add_i(wW, wW, 64))
            for k in range(4):
                a.e(and16(4 + k, k, 15)); a.e(ushr4(8 + k, k))
            for k in range(4):
                a.e(tbl(4 + k, 14, 4 + k)); a.e(tbl(8 + k, 14, 8 + k))
            if s64:
                a.e(ld1r8h(0, wP)); a.e(fcvtl4s(0, 0)); a.e(A.add_i(wP, wP, sc_step))
                a.e(ld1r8h(1, wP)); a.e(fcvtl4s(1, 1)); a.e(A.add_i(wP, wP, sc_step))
            elif sc_h:
                a.e(ldr_d_o(0, wP)); a.e(fcvtl4s(0, 0)); a.e(A.add_i(wP, wP, 8))
            else:
                a.e(ld2_4s(0, wP)); a.e(uzp1_8h(0, 0, 0)); a.e(fcvtl4s(0, 0)); a.e(A.add_i(wP, wP, 32))
            a.e(ldp_q(24, 25, wXp, 0)); a.e(ldp_q(26, 27, wXp, 32))
            a.e(ldp_q(28, 29, wXp, 64)); a.e(ldp_q(30, 31, wXp, 96)); a.e(A.add_i(wXp, wXp, 128))
            for k in range(4):
                a.e(eor16(20 + k, 20 + k, 20 + k))
            for k in range(4):
                a.e(sdot(20 + k, 4 + k, 24 + 2 * k)); a.e(sdot(20 + k, 8 + k, 25 + 2 * k))
            for k in range(4):
                a.e(scvtf4s(20 + k, 20 + k))
            for k in range(4):
                a.e(fmla4s_e(16 + k, 20 + k, (k >> 1) if s64 else 0, 0 if s64 else k))
            a.e(subs_i(wQ, wQ, 1)); a.bcond(1, lb + "1q")
            a.label(lb + "1t")
            a.cbz(wT2, lb + "1e")
            if s64:
                a.e(ld1r8h(3, wP)); a.e(fcvtl4s(3, 3)); a.e(A.add_i(wP, wP, sc_step))
            a.label(lb + "1b")
            a.e(ld1_1(0, wW)); a.e(A.add_i(wW, wW, 16))
            a.e(and16(1, 0, 15)); a.e(ushr4(2, 0))
            a.e(tbl(1, 14, 1)); a.e(tbl(2, 14, 2))
            if not s64:
                a.e(ld1r8h(3, wP)); a.e(fcvtl4s(3, 3)); a.e(A.add_i(wP, wP, sc_step))
            a.e(ld1_1(4, wXp)); a.e(A.add_i(wXp, wXp, 16))
            a.e(ld1_1(5, wXp)); a.e(A.add_i(wXp, wXp, 16))
            a.e(eor16(6, 6, 6))
            a.e(sdot(6, 1, 4)); a.e(sdot(6, 2, 5))
            a.e(scvtf4s(6, 6)); a.e(fmul4s(6, 6, 3))
            a.e(fadd4s(16, 16, 6))
            a.e(subs_i(wT2, wT2, 1)); a.bcond(1, lb + "1b")
            a.label(lb + "1e")
            a.e(fadd4s(16, 16, 17)); a.e(fadd4s(18, 18, 19)); a.e(fadd4s(16, 16, 18))
            a.e(faddp4s(16, 16, 16)); a.e(faddps(16, 16)); a.e(fcvtns_w(wT1, 16)); a.e(sxtw_x(wT1, wT1))
            a.e(str_o(wT1, wD, 0))
            a.e(A.add_i(wT0, wT0, 1)); a.b(lb + "t1")
            a.label(lb + "rn")
            a.e(A.add_i(wO, wO, 1)); a.e(subs_i(wC, wC, 1)); a.bcond(1, lb + "rl")
            a.b(lb + "rg")
            a.label(lb + "wd")
            a.e(A.RET)
            a.label(lb + "z")
        elif op == J.SMATVEC4:
            wc, x, ac, y = arg[:4]
            s64 = "64" in arg[4:]
            if wc not in pks or x not in i8m or (ac not in arr and ac not in h16m) or y not in arr:
                raise ValueError("smatvec4s(paket, int8, dizi, dizi, R, K) bekleniyordu")
            sc_h = ac in h16m; sc_sh = 1 if sc_h else 3; sc_step = 2 if sc_h else 8
            kk = vs.pop(); vtypes.pop()
            rr = vs.pop(); vtypes.pop()
            if vs:
                raise ValueError("ifade cok karmasik")
            offw, nw = pks[wc]
            offx, nx = i8m[x]
            offs, ns = h16m[ac] if sc_h else arr[ac]
            offy, ny = arr[y]
            lb = "sm" + str(len(a.w))
            if rr != 14: a.e(A.mov(14, rr))
            if kk != 15: a.e(A.mov(15, kk))
            a.cbz(14, "oob"); a.e((and63 if s64 else and31)(7, 14)); a.cbnz(7, "oob")
            load_imm(a, 7, min(ny, sp_acc_len, 1048576)); a.e(A.cmp_r(14, 7)); a.bcond(8, "oob")
            a.cbz(15, "oob"); load_imm(a, 7, min(nx, 1048576)); a.e(A.cmp_r(15, 7)); a.bcond(8, "oob")
            a.e(umulh(7, 14, 15)); a.cbnz(7, "oob")
            a.e(mul_x(7, 14, 15))
            load_imm(a, 6, 0x7FFFFFFF); a.e(A.cmp_r(7, 6)); a.bcond(8, "oob")
            load_imm(a, 6, nw); a.e(A.cmp_r(7, 6)); a.bcond(8, "oob")
            a.e(lsr_i(0, 14, 6 if s64 else 5))
            a.e(mul_x(7, 15, 0)); load_imm(a, 6, ns); a.e(A.cmp_r(7, 6)); a.bcond(8, "oob")
            load_imm(a, 9, offw); a.e(A.add_r(9, 9, 28))
            load_imm(a, 10, offx); a.e(A.add_r(10, 10, 28))
            load_imm(a, 11, offs); a.e(A.add_r(11, 11, 28))
            load_imm(a, 12, offy); a.e(A.add_r(12, 12, 28))
            load_imm(a, 13, sp_acc); a.e(A.add_r(13, 13, 28))
            a.e(eor16(0, 0, 0)); a.e(A.movz(1, 0)); a.e(lsl_i(7, 14, 2))
            a.label(lb + "zr")
            a.e(str_q_r(0, 13, 1)); a.e(A.add_i(1, 1, 16)); a.e(A.cmp_r(1, 7)); a.bcond(3, lb + "zr")
            load_imm(a, 7, tabo); a.e(A.add_r(7, 7, 28)); a.e(ld1_1(17, 7))
            a.e(movi_imm(18, 0x0F))
            a.e(A.movz(2, 0))
            a.label(lb + "cl")
            a.e(ldrsb_r(3, 10, 2))
            a.cbz(3, lb + "sk")
            a.e(scvtf_sw(3, 3))
            a.e(mul_x(7, 2, 14)); a.e(lsr_i(7, 7, 1)); a.e(A.add_r(4, 9, 7))
            a.e(mul_x(7, 2, 0)); a.e(lsl_i(7, 7, sc_sh)); a.e(A.add_r(5, 11, 7))
            a.e(A.mov(6, 13)); a.e(A.mov(1, 0))
            a.label(lb + "bk")
            a.e(ld1r8h(6, 5)); a.e(fcvtl4s(6, 6)); a.e(A.add_i(5, 5, sc_step))
            a.e(fmul_s(6, 6, 3))
            for _sub in range(2 if s64 else 1):
                a.e(ld1_1(0, 4)); a.e(A.add_i(4, 4, 16))
                a.e(and16(4, 0, 18)); a.e(ushr4(5, 0))
                a.e(tbl(4, 17, 4)); a.e(tbl(5, 17, 5))
                for half_v in (4, 5):
                    a.e(sxtl8h(7, half_v)); a.e(sxtl2_8h(8, half_v))
                    a.e(sxtl4s(9, 7)); a.e(sxtl2_4s(10, 7))
                    a.e(sxtl4s(11, 8)); a.e(sxtl2_4s(12, 8))
                    for q_i, vr in enumerate((9, 10, 11, 12)):
                        a.e(scvtf4s(vr, vr))
                        a.e(ldr_q(13, 6, 16 * q_i))
                        a.e(fmla4s_e(13, vr, 6, 0))
                        a.e(str_q(13, 6, 16 * q_i))
                    a.e(A.add_i(6, 6, 64))
            a.e(subs_i(1, 1, 1)); a.bcond(1, lb + "bk")
            a.label(lb + "sk")
            a.e(A.add_i(2, 2, 1)); a.e(A.cmp_r(2, 15)); a.bcond(3, lb + "cl")
            a.e(A.movz(1, 0))
            a.label(lb + "fn")
            a.e(lsl_i(7, 1, 2)); a.e(ldr_s_r(0, 13, 7))
            a.e(fcvtns_w(3, 0)); a.e(sxtw_x(3, 3)); a.e(str_x(3, 12, 1))
            a.e(A.add_i(1, 1, 1)); a.e(A.cmp_r(1, 14)); a.bcond(3, lb + "fn")
        elif op == J.TOPK:
            mode, scores, idx_name, vals_name = arg
            if scores not in arr or idx_name not in arr or vals_name not in arr:
                raise ValueError("topk(dizi, dizi, dizi, n, k) bekleniyordu")
            if len({scores, idx_name, vals_name}) != 3:
                raise ValueError("topk: skor/indeks/deger dizileri farkli olmali")
            kk = vs.pop(); vtypes.pop()
            nn = vs.pop(); vtypes.pop()
            if vs:
                raise ValueError("ifade cok karmasik")
            if nn != 14: a.e(A.mov(14, nn))
            if kk != 15: a.e(A.mov(15, kk))
            offs, ns = arr[scores]
            offi, ni = arr[idx_name]
            offv, nv = arr[vals_name]
            lb = "tk" + str(len(a.w))
            a.cbz(14, "oob"); load_imm(a, 7, min(ns, 1048576)); a.e(A.cmp_r(14, 7)); a.bcond(8, "oob")
            a.cbz(15, "oob"); load_imm(a, 7, min(ni, nv, 32)); a.e(A.cmp_r(15, 7)); a.bcond(8, "oob")
            a.e(A.cmp_r(15, 14)); a.bcond(8, "oob")
            load_imm(a, 9, offs); a.e(A.add_r(9, 9, 28))
            load_imm(a, 10, offi); a.e(A.add_r(10, 10, 28))
            load_imm(a, 11, offv); a.e(A.add_r(11, 11, 28))
            # Registers: x0=j, x1=i, x2=p, x3=found, x4=best_i, x5=best_v (int) / s0 (fp32), x6=cur
            a.e(A.movz(0, 0))
            a.label(lb + "ou")
            a.e(A.movz(3, 0)); a.e(A.movz(4, 0)); a.e(A.movz(1, 0))
            a.label(lb + "in")
            a.e(A.movz(2, 0))
            a.label(lb + "ck")
            a.e(A.cmp_r(2, 0)); a.bcond(2, lb + "ok")
            a.e(ldr_x(7, 10, 2)); a.e(A.cmp_r(7, 1)); a.bcond(A.EQ, lb + "nx")
            a.e(A.add_i(2, 2, 1)); a.b(lb + "ck")
            a.label(lb + "ok")
            if mode == "f":
                a.e(lsl_i(7, 1, 3)); a.e(ldr_s_r(1, 9, 7))
                a.e(fcmp_s(1, 1)); a.bcond(6, "oob")  # VS -> NaN rejected
                a.cbz(3, lb + "tk")
                a.e(fcmp_s(1, 0)); a.bcond(A.GT, lb + "tk")
                a.b(lb + "nx")
                a.label(lb + "tk")
                a.e(A.movz(3, 1)); a.e(A.mov(4, 1)); a.e(mov_s(0, 1))
            else:
                a.e(ldr_x(6, 9, 1))
                a.cbz(3, lb + "tk")
                a.e(A.cmp_r(6, 5)); a.bcond(A.GT, lb + "tk")
                a.b(lb + "nx")
                a.label(lb + "tk")
                a.e(A.movz(3, 1)); a.e(A.mov(4, 1)); a.e(A.mov(5, 6))
            a.label(lb + "nx")
            a.e(A.add_i(1, 1, 1)); a.e(A.cmp_r(1, 14)); a.bcond(3, lb + "in")
            a.e(str_x(4, 10, 0))
            if mode == "f":
                a.e(fmov_ws(5, 0)); a.e(sxtw_x(5, 5))
            a.e(str_x(5, 11, 0))
            a.e(A.add_i(0, 0, 1)); a.e(A.cmp_r(0, 15)); a.bcond(3, lb + "ou")
        elif op == J.NOKTA4:
            w, x = arg
            if w not in pks or x not in i8m:
                raise ValueError("nokta4(paket, int8, n) bekleniyordu")
            xo = vs.pop(); vtypes.pop()
            o = vs.pop(); vtypes.pop()
            n = vs.pop(); vtypes.pop()
            offw, nw = pks[w]
            offx, nx = i8m[x]
            a.cbz(n, "oob")
            a.e(and31(12, n)); a.cbnz(12, "oob")
            load_imm(a, 12, min(nw, nx, 1048576))
            a.e(A.cmp_r(n, 12)); a.bcond(8, "oob")
            a.e(and31(12, o)); a.cbnz(12, "oob")
            load_imm(a, 13, nw); a.e(A.cmp_r(o, 13)); a.bcond(2, "oob")
            a.e(A.add_r(12, o, n)); a.e(A.cmp_r(12, 13)); a.bcond(8, "oob")
            load_imm(a, 13, nx); a.e(A.cmp_r(xo, 13)); a.bcond(2, "oob")
            a.e(A.add_r(12, xo, n)); a.e(A.cmp_r(12, 13)); a.bcond(8, "oob")
            a.e(lsr_i(11, n, 5))
            load_imm(a, 9, offw); a.e(A.add_r(9, 9, 28))
            a.e(lsr_i(12, o, 1)); a.e(A.add_r(9, 9, 12))
            load_imm(a, 10, offx); a.e(A.add_r(10, 10, 28))
            a.e(A.add_r(10, 10, xo))
            load_imm(a, 12, tabo); a.e(A.add_r(12, 12, 28)); a.e(ld1_1(17, 12))
            a.e(movi_imm(18, 0x0F))
            for r in (20, 21, 22, 23):
                a.e(eor16(r, r, r))
            a.e(lsr_i(14, 11, 2)); a.e(lsl_i(13, 14, 2)); a.e(A.sub_r(13, 11, 13))
            lb = "nk" + str(len(a.w))
            a.cbz(14, lb + "t")
            a.label(lb)
            a.e(ld1x4(0, 9))
            a.e(ld1x4(24, 10)); a.e(ld1x4(28, 10))
            for k in range(4):
                a.e(and16(4 + k, k, 18)); a.e(ushr4(8 + k, k))
            for k in range(4):
                a.e(tbl(4 + k, 17, 4 + k)); a.e(tbl(8 + k, 17, 8 + k))
            for k in range(4):
                a.e(sdot(20 + k, 4 + k, 24 + 2 * k)); a.e(sdot(20 + k, 8 + k, 25 + 2 * k))
            a.e(subs_i(14, 14, 1)); a.bcond(1, lb)
            a.label(lb + "t")
            a.cbz(13, lb + "e")
            a.label(lb + "u")
            a.e(ld1_1(0, 9)); a.e(A.add_i(9, 9, 16))
            a.e(and16(4, 0, 18)); a.e(ushr4(8, 0))
            a.e(tbl(4, 17, 4)); a.e(tbl(8, 17, 8))
            a.e(ld1_1(24, 10)); a.e(A.add_i(10, 10, 16))
            a.e(ld1_1(25, 10)); a.e(A.add_i(10, 10, 16))
            a.e(sdot(20, 4, 24)); a.e(sdot(20, 8, 25))
            a.e(subs_i(13, 13, 1)); a.bcond(1, lb + "u")
            a.label(lb + "e")
            a.e(add4s(20, 20, 21)); a.e(add4s(22, 22, 23)); a.e(add4s(20, 20, 22))
            a.e(addv_s(20, 20))
            d = tmp(vs)
            a.e(smov_x(d, 20))
            vs.append(d); vtypes.append("i")
        elif op == J.ALOAD and arg in pks:
            i = vs.pop(); vtypes.pop()
            off, n = pks[arg]
            load_imm(a, 12, n)
            a.e(A.cmp_r(i, 12)); a.bcond(2, "oob")
            pidx(a, i, off)
            d = tmp(vs)
            a.e(ldrb_r(d, 14, 13)); a.e(lsrv(d, d, 15)); a.e(and15(d, d))
            a.e(A.cmp_i(d, 15)); a.bcond(A.EQ, "oob")
            a.e(A.sub_i(d, d, 7))
            vs.append(d); vtypes.append("i")
        elif op == J.ASTORE and arg in pks:
            v = vs.pop(); vtypes.pop()
            i = vs.pop(); vtypes.pop()
            off, n = pks[arg]
            load_imm(a, 12, n)
            a.e(A.cmp_r(i, 12)); a.bcond(2, "oob")
            a.e(A.add_i(10, v, 7)); a.e(A.cmp_i(10, 15)); a.bcond(2, "oob")
            pidx(a, i, off)
            a.e(ldrb_r(12, 14, 13))
            a.e(A.movz(9, 15)); a.e(lslv(9, 9, 15)); a.e(bic(12, 12, 9))
            a.e(lslv(10, 10, 15)); a.e(orr_r(12, 12, 10))
            a.e(strb_r(12, 14, 13))
        elif op == J.ALOAD:
            i = vs.pop(); vtypes.pop()
            if arg in arr:
                off, n = arr[arg]
                load_imm(a, 12, n)
                a.e(A.cmp_r(i, 12)); a.bcond(2, "oob")
                abase(a, off)
                d = tmp(vs)
                a.e(ldr_x(d, 9, i))
                vs.append(d); vtypes.append("i")
            elif arg in h16m:
                off, n = h16m[arg]
                load_imm(a, 12, n)
                a.e(A.cmp_r(i, 12)); a.bcond(2, "oob")
                abase(a, off)
                d = tmp(vs)
                a.e(ldrh_r(d, 9, i))
                vs.append(d); vtypes.append("i")
            else:
                vt = _var_type_of(arg)
                if vt not in ("vi", "vf"):
                    raise ValueError("'" + arg + "' dizi veya vektor degil")
                # Load vector pointer into x9
                if current_fn is not None and arg in fn_scopes[current_fn]["reg"]:
                    vr = fn_scopes[current_fn]["reg"][arg]
                elif current_fn is not None and arg in fn_scopes[current_fn]["mem"]:
                    _ldr_off(a, 9, 29, fn_scopes[current_fn]["mem"][arg]); vr = 9
                elif arg in reg:
                    vr = reg[arg]
                elif arg in mem:
                    _ldr_off(a, 9, 19, mem[arg]); vr = 9
                else:
                    raise ValueError("'" + arg + "' tanimli degil")
                a.e(ldr_o(12, vr, 0)); a.e(A.cmp_r(i, 12)); a.bcond(2, "oob")
                a.e(lsl_i(13, i, 3)); a.e(A.add_i(13, 13, 16))
                d = tmp(vs)
                a.e(ldr_x_b_tmp(d, vr, 13))
                vs.append(d); vtypes.append("f" if vt == "vf" else "i")
        elif op == J.ASTORE:
            v = vs.pop(); vt_val = vtypes.pop()
            i = vs.pop(); vtypes.pop()
            if arg in arr:
                off, n = arr[arg]
                load_imm(a, 12, n)
                a.e(A.cmp_r(i, 12)); a.bcond(2, "oob")
                abase(a, off)
                a.e(str_x(v, 9, i))
            elif arg in h16m:
                off, n = h16m[arg]
                load_imm(a, 12, n)
                a.e(A.cmp_r(i, 12)); a.bcond(2, "oob")
                load_imm(a, 12, 65536); a.e(A.cmp_r(v, 12)); a.bcond(2, "oob")
                abase(a, off)
                a.e(strh_r(v, 9, i))
            else:
                vt = _var_type_of(arg)
                if vt not in ("vi", "vf"):
                    raise ValueError("'" + arg + "' dizi degil")
                if current_fn is not None and arg in fn_scopes[current_fn]["reg"]:
                    vr = fn_scopes[current_fn]["reg"][arg]
                elif current_fn is not None and arg in fn_scopes[current_fn]["mem"]:
                    _ldr_off(a, 9, 29, fn_scopes[current_fn]["mem"][arg]); vr = 9
                elif arg in reg:
                    vr = reg[arg]
                elif arg in mem:
                    _ldr_off(a, 9, 19, mem[arg]); vr = 9
                else:
                    raise ValueError("'" + arg + "' tanimli degil")
                a.e(ldr_o(12, vr, 0)); a.e(A.cmp_r(i, 12)); a.bcond(2, "oob")
                a.e(lsl_i(13, i, 3)); a.e(A.add_i(13, 13, 16))
                if vt == "vf" and vt_val == "i":
                    a.e(scvtf_dx(0, v)); a.e(fmov_xd(14, 0)); a.e(str_x_b_tmp(14, vr, 13))
                else:
                    a.e(str_x_b_tmp(v, vr, 13))
        elif op == J.NEG:
            r = vs.pop(); rt = vtypes.pop()
            d = tmp(vs)
            if rt == "f":
                a.e(fmov_dx(0, r)); a.e(fneg_d(0, 0)); a.e(fmov_xd(d, 0))
                vs.append(d); vtypes.append("f")
            elif rt in ("vi", "vf"):
                lbn = "vn" + str(len(a.w))
                a.e(ldr_o(12, r, 0))
                _sp_sub(a, 16); _str_off(a, r, 31, 0); _str_off(a, 12, 31, 8)
                _emit_vec_alloc(12, 1 if rt == "vf" else 0)
                _ldr_off(a, 9, 31, 0); _ldr_off(a, 12, 31, 8); _sp_add(a, 16)
                a.e(A.mov(11, 16)); a.e(A.movz(13, 0))
                a.label(lbn)
                a.e(A.cmp_r(13, 12)); a.bcond(2, lbn + "e")
                a.e(lsl_i(14, 13, 3)); a.e(A.add_i(14, 14, 16))
                a.e(ldr_x_b_tmp(15, 9, 14))
                if rt == "vf":
                    a.e(fmov_dx(0, 15)); a.e(fneg_d(0, 0)); a.e(fmov_xd(15, 0))
                else:
                    a.e(A.sub_r(15, 31, 15))
                a.e(str_x_b_tmp(15, 11, 14))
                a.e(A.add_i(13, 13, 1)); a.b(lbn)
                a.label(lbn + "e")
                a.e(A.mov(d, 11)); vs.append(d); vtypes.append(rt)
            else:
                a.e(A.sub_r(d, 31, r))
                vs.append(d); vtypes.append("i")
        elif op in CMP:
            y = vs.pop(); ty = vtypes.pop()
            x = vs.pop(); tx = vtypes.pop()
            d = tmp(vs)
            if tx == "f" or ty == "f":
                _emit_to_f64_reg(0, x, tx)
                _emit_to_f64_reg(1, y, ty)
                a.e(fcmp_d(0, 1))
                # For IEEE NaN, != is true and <,>,<=,>=,== are false; use HI/GT/GE/EQ/CC/LS carefully.
                fcmp_cond = {J.LT: 4, J.GT: A.GT, J.EQ: A.EQ, J.LE: 9, J.GE: A.GE, J.NE: A.NE}[op]
                a.e(A.cset(d, fcmp_cond))
            else:
                a.e(A.cmp_r(x, y))
                a.e(A.cset(d, CMP[op]))
            vs.append(d); vtypes.append("i")
        elif op == J.JMP:
            a.b(f"b{arg}")
        elif op == J.JZ:
            r = vs.pop(); vtypes.pop()
            a.cbz(r, f"b{arg}")
        elif op == J.CALL:
            fname, argc = arg
            if argc > len(vs):
                raise ValueError(f"call '{fname}': argument stack underflow")
            if fname == "int" and argc == 1:
                r = vs.pop(); rt = vtypes.pop()
                d = tmp(vs)
                if rt == "f":
                    a.e(fmov_dx(0, r)); a.e(fcvtzs_xd(d, 0))
                elif r != d:
                    a.e(A.mov(d, r))
                vs.append(d); vtypes.append("i")
            elif fname == "float" and argc == 1:
                r = vs.pop(); rt = vtypes.pop()
                d = tmp(vs)
                if rt == "i":
                    a.e(scvtf_dx(0, r)); a.e(fmov_xd(d, 0))
                elif r != d:
                    a.e(A.mov(d, r))
                vs.append(d); vtypes.append("f")
            elif fname == "uzunluk" and argc == 1:
                r = vs.pop(); rt = vtypes.pop()
                if rt not in ("vi", "vf"):
                    raise ValueError("uzunluk: vektor bekleniyordu")
                d = tmp(vs); a.e(ldr_o(d, r, 0))
                vs.append(d); vtypes.append("i")
            elif fname == "topla" and argc == 1:
                r = vs.pop(); rt = vtypes.pop()
                if rt not in ("vi", "vf"):
                    raise ValueError("topla: vektor bekleniyordu")
                lbs = "vs" + str(len(a.w))
                a.e(ldr_o(12, r, 0)); a.e(A.movz(13, 0))
                if rt == "vf":
                    a.e(fmov_dx(0, 31))
                else:
                    a.e(A.movz(15, 0))
                a.label(lbs)
                a.e(A.cmp_r(13, 12)); a.bcond(2, lbs + "e")
                a.e(lsl_i(14, 13, 3)); a.e(A.add_i(14, 14, 16))
                a.e(ldr_x_b_tmp(16, r, 14))
                if rt == "vf":
                    a.e(fmov_dx(1, 16)); a.e(fadd_d(0, 0, 1))
                else:
                    a.e(A.add_r(15, 15, 16))
                a.e(A.add_i(13, 13, 1)); a.b(lbs)
                a.label(lbs + "e")
                d = tmp(vs)
                if rt == "vf":
                    a.e(fmov_xd(d, 0)); vs.append(d); vtypes.append("f")
                else:
                    a.e(A.mov(d, 15)); vs.append(d); vtypes.append("i")
            elif fname == "nokta" and argc == 2:
                rb = vs.pop(); tb = vtypes.pop()
                ra = vs.pop(); ta = vtypes.pop()
                if ta not in ("vi", "vf") or tb not in ("vi", "vf"):
                    raise ValueError("nokta: iki vektor bekleniyordu")
                lbk = "vd" + str(len(a.w))
                out_f = (ta == "vf" or tb == "vf")
                a.e(ldr_o(12, ra, 0)); a.e(ldr_o(14, rb, 0))
                a.e(A.cmp_r(12, 14)); a.bcond(A.NE, "oob")
                a.e(A.movz(13, 0))
                if out_f:
                    a.e(fmov_dx(0, 31))
                else:
                    a.e(A.movz(15, 0))
                a.label(lbk)
                a.e(A.cmp_r(13, 12)); a.bcond(2, lbk + "e")
                a.e(lsl_i(14, 13, 3)); a.e(A.add_i(14, 14, 16))
                a.e(ldr_x_b_tmp(16, ra, 14)); a.e(ldr_x_b_tmp(17, rb, 14))
                if out_f:
                    _emit_to_f64_reg(1, 16, "f" if ta == "vf" else "i")
                    _emit_to_f64_reg(2, 17, "f" if tb == "vf" else "i")
                    a.e(fmul_d(1, 1, 2)); a.e(fadd_d(0, 0, 1))
                else:
                    a.e(mul_x(16, 16, 17)); a.e(A.add_r(15, 15, 16))
                a.e(A.add_i(13, 13, 1)); a.b(lbk)
                a.label(lbk + "e")
                d = tmp(vs)
                if out_f:
                    a.e(fmov_xd(d, 0)); vs.append(d); vtypes.append("f")
                else:
                    a.e(A.mov(d, 15)); vs.append(d); vtypes.append("i")
            else:
                if fname not in functions:
                    raise ValueError(f"native fn '{fname}' not found or unsupported")
                params = functions[fname]["params"]
                if argc != len(params):
                    raise ValueError(f"fn '{fname}' expects {len(params)} arguments, got {argc}")
                saved = tuple(vs)
                saved_t = tuple(vtypes)
                for r in saved:
                    a.e(A.sub_i(31, 31, 16))
                    if isinstance(r, tuple):
                        _spill_addr(r[1], 14); a.e(ldr_o(16, 14, 0)); a.e(A.str_(16, 31, 0))
                    else:
                        a.e(A.str_(r, 31, 0))
                # Args are at [sp + 16*(argc - 1 - k)] in saved area; promote int->float if callee expects float.
                extra_cnt = max(0, argc - 8)
                extra_bytes = (extra_cnt * 8 + 15) // 16 * 16
                if extra_bytes:
                    _sp_sub(a, extra_bytes)
                    for k in range(8, argc):
                        _ldr_off(a, 16, 31, extra_bytes + 16 * (argc - 1 - k))
                        at = saved_t[len(saved_t) - argc + k]
                        if fn_ptypes[fname][k] == "f" and at == "i":
                            a.e(scvtf_dx(0, 16)); a.e(fmov_xd(16, 0))
                        _str_off(a, 16, 31, 8 * (k - 8))
                for k in range(min(argc, 8)):
                    _ldr_off(a, k, 31, extra_bytes + 16 * (argc - 1 - k))
                    at = saved_t[len(saved_t) - argc + k]
                    if fn_ptypes[fname][k] == "f" and at == "i":
                        a.e(scvtf_dx(0, k)); a.e(fmov_xd(k, 0))
                a.bl("fn_" + fname)
                a.e(A.mov(16, 0))
                if extra_bytes:
                    _sp_add(a, extra_bytes)
                for r in reversed(saved):
                    if isinstance(r, tuple):
                        a.e(A.ldr(17, 31, 0)); _spill_addr(r[1], 14); a.e(str_o(17, 14, 0))
                    else:
                        a.e(A.ldr(r, 31, 0))
                    a.e(A.add_i(31, 31, 16))
                if argc:
                    vs = vs[:-argc]; vtypes = vtypes[:-argc]
                d = _alloc_tmp(); a.e(A.mov(d, 16))
                vs.append(d); vtypes.append(fn_rtypes[fname])
        elif op == J.RET:
            if current_fn is None:
                raise ValueError("RET outside fn")
            if len(vs) != 1:
                raise ValueError(f"fn '{current_fn}' must return exactly one value")
            result = vs.pop(); rt = vtypes.pop(); scope = fn_scopes[current_fn]
            if fn_rtypes[current_fn] == "f" and rt == "i":
                a.e(scvtf_dx(0, result)); a.e(fmov_xd(16, 0))
            else:
                a.e(A.mov(16, result))
            for k, r in enumerate(range(20, 28)):
                _ldr_off(a, r, 31, 8 * k)
            _ldr_off(a, 29, 31, 64); _ldr_off(a, 30, 31, 72)
            _sp_add(a, scope["frame"])
            a.e(A.mov(0, 16)); a.e(A.RET)
        elif op in (J.MATVEC8, J.MATMUL8):
            is_mm = (op == J.MATMUL8)
            tags = set(arg[4:])
            row_sc = "r" in tags
            w, x, sc, y = arg[:4]
            if w not in p8s or x not in i8m or (sc not in arr and sc not in h16m) or y not in arr:
                raise ValueError(("matmul8" if is_mm else "matvec8") + "(paket8, int8, yarim/dizi, dizi, R, K" + (", B" if is_mm else "") + "[, T]) bekleniyordu")
            sc_h = sc in h16m; sc_sh = 1 if sc_h else 3; sc_step = 2 if sc_h else 8
            tt = vs.pop(); vtypes.pop()
            if is_mm:
                bb = vs.pop(); vtypes.pop()
            kk = vs.pop(); vtypes.pop()
            rr = vs.pop(); vtypes.pop()
            if vs:
                raise ValueError("ifade cok karmasik")
            offw, nw = p8s[w]
            offx, nx = i8m[x]
            offs, ns = h16m[sc] if sc_h else arr[sc]
            offy, ny = arr[y]
            used = (tt, kk, rr, bb) if is_mm else (tt, kk, rr)
            fr = [9, 10, 11, 12, 13, 14, 15] + [q for q in range(8) if q not in used]
            rw, rx, rs, ry, sy, t1, t2, g = fr[:8]
            lb = ("m8_" if is_mm else "v8_") + str(len(a.w))
            a.e(A.cmp_i(tt, 8)); a.bcond(8, "oob")
            if is_mm:
                a.cbz(bb, "oob"); load_imm(a, t1, 1024); a.e(A.cmp_r(bb, t1)); a.bcond(8, "oob")
            a.cbz(rr, "oob"); load_imm(a, t1, 1048576); a.e(A.cmp_r(rr, t1)); a.bcond(8, "oob")
            a.cbz(kk, "oob")
            a.e(0x92401400 | (kk << 5) | t1); a.cbnz(t1, "oob")
            load_imm(a, t1, 1048576); a.e(A.cmp_r(kk, t1)); a.bcond(8, "oob")
            a.e(umulh(t2, rr, kk)); a.cbnz(t2, "oob")
            a.e(mul_x(t1, rr, kk))
            load_imm(a, t2, 0x7FFFFFFF); a.e(A.cmp_r(t1, t2)); a.bcond(8, "oob")
            load_imm(a, t2, nw); a.e(A.cmp_r(t1, t2)); a.bcond(8, "oob")
            if row_sc:
                load_imm(a, t2, ns); a.e(A.cmp_r(rr, t2)); a.bcond(8, "oob")
            else:
                load_imm(a, t2, 64 * ns); a.e(A.cmp_r(t1, t2)); a.bcond(8, "oob")
            if is_mm:
                a.e(umulh(t2, bb, kk)); a.cbnz(t2, "oob")
                a.e(mul_x(t1, bb, kk)); load_imm(a, t2, nx); a.e(A.cmp_r(t1, t2)); a.bcond(8, "oob")
                a.e(umulh(t2, bb, rr)); a.cbnz(t2, "oob")
                a.e(mul_x(t1, bb, rr)); load_imm(a, t2, ny); a.e(A.cmp_r(t1, t2)); a.bcond(8, "oob")
            else:
                load_imm(a, t2, nx); a.e(A.cmp_r(kk, t2)); a.bcond(8, "oob")
                load_imm(a, t2, ny); a.e(A.cmp_r(rr, t2)); a.bcond(8, "oob")
            a.cbnz(tt, lb + "th")
            a.e(A.movz(tt, 1))
            a.label(lb + "th")
            load_imm(a, rw, offw); a.e(A.add_r(rw, rw, 28))
            load_imm(a, rx, offx); a.e(A.add_r(rx, rx, 28))
            load_imm(a, rs, offs); a.e(A.add_r(rs, rs, 28))
            load_imm(a, ry, offy); a.e(A.add_r(ry, ry, 28))
            load_imm(a, sy, syn); a.e(A.add_r(sy, sy, 28))
            a.e(str_o(rw, sy, 8)); a.e(str_o(rx, sy, 16)); a.e(str_o(rs, sy, 24)); a.e(str_o(ry, sy, 32))
            a.e(str_o(rr, sy, 40)); a.e(str_o(kk, sy, 48)); a.e(str_o(tt, sy, 120))
            if is_mm:
                a.e(str_o(bb, sy, 128))
            else:
                a.e(A.movz(t1, 1)); a.e(str_o(t1, sy, 128))
            a.e(str_o(31, sy, 0))
            a.e(A.movz(g, 1)); load_imm(a, t2, 65536)
            a.label(lb + "G")
            a.e(mul_x(t1, g, kk)); a.e(A.cmp_r(t1, t2)); a.bcond(2, lb + "H")
            a.e(mul_x(t1, g, tt)); a.e(lsl_i(t1, t1, 2)); a.e(A.cmp_r(t1, rr)); a.bcond(2, lb + "H")
            a.e(lsl_i(g, g, 1)); a.b(lb + "G")
            a.label(lb + "H")
            a.e(str_o(g, sy, 56))
            emit_pool_dispatch(lb)
            wS, wK, wR, wG, wO, wC, wP, wT1, wT2 = 0, 1, 2, 3, 4, 5, 6, 7, 8
            wW, wX, wB, wD, wN, wQ, wA, wW1, wP1 = 9, 10, 11, 12, 13, 14, 15, 16, 17
            a.label(lb + "w")
            a.e(A.sub_i(31, 31, 32))
            load_imm(a, wS, syn); a.e(A.add_r(wS, wS, 28))
            a.e(ldr_o(wK, wS, 48)); a.e(ldr_o(wR, wS, 40)); a.e(ldr_o(wG, wS, 56))
            a.e(lsl_i(wW1, wR, 3))
            a.label(lb + "g")
            a.e(ldadd_x(wG, wS, wO))
            a.e(A.cmp_r(wO, wR)); a.bcond(2, lb + "d")
            a.e(A.add_r(wC, wO, wG)); a.e(A.cmp_r(wC, wR)); a.bcond(9, lb + "m")
            a.e(A.mov(wC, wR))
            a.label(lb + "m")
            a.e(str_o(wO, 31, 8)); a.e(str_o(wC, 31, 16))
            a.e(str_o(31, 31, 0))
            a.label(lb + "tl")
            a.e(ldr_o(wT1, 31, 0))
            a.e(ldr_o(wT2, wS, 128))
            a.e(A.sub_r(wT2, wT2, wT1))
            a.cbz(wT2, lb + "g")
            tbs = (8, 4, 2, 1) if is_mm else (1,)
            for tb in tbs:
                if tb > 1:
                    a.e(A.cmp_i(wT2, tb)); a.bcond(3, lb + f"nx{tb}")
                a.e(ldr_o(wO, 31, 8)); a.e(ldr_o(wC, 31, 16))
                a.e(mul_x(wT1, wO, wK)); a.e(ldr_o(wW, wS, 8)); a.e(A.add_r(wW, wW, wT1))
                a.e(ldr_o(wT1, 31, 0)); a.e(mul_x(wT1, wT1, wK)); a.e(ldr_o(wX, wS, 16)); a.e(A.add_r(wX, wX, wT1))
                a.e(ldr_o(wT1, 31, 0)); a.e(mul_x(wT1, wT1, wR)); a.e(A.add_r(wT1, wT1, wO)); a.e(lsl_i(wT1, wT1, 3))
                a.e(ldr_o(wD, wS, 32)); a.e(A.add_r(wD, wD, wT1))
                a.e(ldr_o(wB, wS, 24))
                if row_sc:
                    a.e(lsl_i(wT1, wO, sc_sh))
                else:
                    a.e(lsr_i(wT1, wK, 6)); a.e(mul_x(wT1, wO, wT1)); a.e(lsl_i(wT1, wT1, sc_sh))
                a.e(A.add_r(wB, wB, wT1))
                a.e(A.sub_r(wC, wC, wO))
                rl = lb + f"r{tb}"
                a.label(rl)
                for t in range(tb):
                    a.e(eor16(16 + t, 16 + t, 16 + t))
                    if row_sc:
                        a.e(eor16(24 + t, 24 + t, 24 + t))
                a.e(A.mov(wP, wW)); a.e(A.mov(wN, wX))
                a.e(prfm_keep(wP, 256)); a.e(prfm_keep(wP, 512))
                if row_sc:
                    a.e(ldr_h_o(12, wB, 0)); a.e(fcvts_h(12, 12)); a.e(A.add_i(wB, wB, sc_step))
                    a.e(lsr_i(wQ, wK, 6))
                    kl = rl + "k"
                    a.label(kl)
                    a.e(prfm_keep(wP, 512))
                    a.e(ldp_q(4, 5, wP, 0)); a.e(ldp_q(6, 7, wP, 32))
                    a.e(A.mov(wA, wN))
                    for t in range(tb):
                        a.e(ldp_q(0, 1, wA, 0)); a.e(ldp_q(2, 3, wA, 32))
                        a.e(sdot(16 + t, 4, 0)); a.e(sdot(24 + t, 5, 1))
                        a.e(sdot(16 + t, 6, 2)); a.e(sdot(24 + t, 7, 3))
                        if t < tb - 1: a.e(A.add_r(wA, wA, wK))
                    a.e(A.add_i(wP, wP, 64)); a.e(A.add_i(wN, wN, 64))
                    a.e(subs_i(wQ, wQ, 1)); a.bcond(1, kl)
                    a.e(A.mov(wW, wP))
                    a.e(A.mov(wT2, wD))
                    for t in range(tb):
                        rv = 16 + t
                        a.e(add4s(rv, rv, 24 + t)); a.e(addv_s(rv, rv))
                        a.e(fmov_ws(wT1, rv)); a.e(scvtf_sw(0, wT1)); a.e(fmul_s(0, 0, 12))
                        a.e(fcvtns_w(wT1, 0)); a.e(sxtw_x(wT1, wT1)); a.e(str_o(wT1, wT2, 0))
                        if t < tb - 1: a.e(A.add_r(wT2, wT2, wW1))
                else:
                    a.e(lsr_i(wQ, wK, 8))
                    a.cbz(wQ, rl + "tl")
                    kl = rl + "k"
                    a.label(kl)
                    a.e(prfm_keep(wP, 512))
                    if sc_h:
                        a.e(ldr_d_o(12, wB, 0)); a.e(fcvtl4s(12, 12)); a.e(A.add_i(wB, wB, 8))
                    else:
                        for si in range(4):
                            a.e(0x79400000 | ((si * 4) << 10) | (wB << 5) | wT1)
                            a.e(ins_h(12, si, wT1))
                        a.e(fcvtl4s(12, 12)); a.e(A.add_i(wB, wB, 32))
                    for si in range(4):
                        a.e(ldp_q(4, 5, wP, si * 64)); a.e(ldp_q(6, 7, wP, si * 64 + 32))
                        a.e(A.mov(wA, wN))
                        for t in range(tb):
                            a.e(ldp_q(0, 1, wA, si * 64)); a.e(ldp_q(2, 3, wA, si * 64 + 32))
                            a.e(eor16(24 + t, 24 + t, 24 + t))
                            a.e(sdot(24 + t, 4, 0)); a.e(sdot(24 + t, 5, 1))
                            a.e(sdot(24 + t, 6, 2)); a.e(sdot(24 + t, 7, 3))
                            a.e(scvtf4s(24 + t, 24 + t))
                            a.e(fmla4s_e(16 + t, 24 + t, 12, si))
                            if t < tb - 1: a.e(A.add_r(wA, wA, wK))
                    a.e(A.add_i(wP, wP, 256)); a.e(A.add_i(wN, wN, 256))
                    a.e(subs_i(wQ, wQ, 1)); a.bcond(1, kl)
                    a.label(rl + "tl")
                    a.e(lsr_i(wP1, wK, 6)); a.e(0x92400400 | (wP1 << 5) | wP1)
                    a.cbz(wP1, rl + "fn")
                    a.label(rl + "tk")
                    a.e(ldr_h_o(12, wB, 0)); a.e(fcvtl4s(12, 12)); a.e(A.add_i(wB, wB, sc_step))
                    a.e(ldp_q(4, 5, wP, 0)); a.e(ldp_q(6, 7, wP, 32))
                    a.e(A.mov(wA, wN))
                    for t in range(tb):
                        a.e(ldp_q(0, 1, wA, 0)); a.e(ldp_q(2, 3, wA, 32))
                        a.e(eor16(24 + t, 24 + t, 24 + t))
                        a.e(sdot(24 + t, 4, 0)); a.e(sdot(24 + t, 5, 1))
                        a.e(sdot(24 + t, 6, 2)); a.e(sdot(24 + t, 7, 3))
                        a.e(scvtf4s(24 + t, 24 + t))
                        a.e(fmla4s_e(16 + t, 24 + t, 12, 0))
                        if t < tb - 1: a.e(A.add_r(wA, wA, wK))
                    a.e(A.add_i(wP, wP, 64)); a.e(A.add_i(wN, wN, 64))
                    a.e(subs_i(wP1, wP1, 1)); a.bcond(1, rl + "tk")
                    a.label(rl + "fn")
                    a.e(A.mov(wW, wP))
                    a.e(A.mov(wT2, wD))
                    for t in range(tb):
                        rv = 16 + t
                        a.e(faddp4s(rv, rv, rv)); a.e(faddps(rv, rv))
                        a.e(fcvtns_w(wT1, rv)); a.e(sxtw_x(wT1, wT1)); a.e(str_o(wT1, wT2, 0))
                        if t < tb - 1: a.e(A.add_r(wT2, wT2, wW1))
                a.e(A.add_i(wD, wD, 8))
                a.e(subs_i(wC, wC, 1)); a.bcond(1, rl)
                a.e(ldr_o(wT1, 31, 0)); a.e(A.add_i(wT1, wT1, tb)); a.e(str_o(wT1, 31, 0))
                a.b(lb + "tl")
                if tb > 1:
                    a.label(lb + f"nx{tb}")
            a.label(lb + "d")
            a.e(A.add_i(31, 31, 32))
            a.e(A.RET)
            a.label(lb + "z")
        elif op == J.YUKLE:
            if vs:
                raise ValueError("yukle: ifade icinde kullanilamaz")
            Y.emit(a, arg, ykl, arr, pks, embed=embed, h16m=h16m, p8s=p8s)
        elif op == J.PUTB:
            r = vs.pop(); vtypes.pop()
            if vs:
                raise ValueError("putb: ifade icinde kullanilamaz")
            a.e(A.cmp_i(r, 256)); a.bcond(2, "oob")
            a.e(A.sub_i(31, 31, 16)); a.e(A.strb(r, 31))
            a.e(A.movz(0, 1)); a.e(A.add_i(1, 31, 0)); a.e(A.movz(2, 1)); a.e(A.movz(8, 64)); a.e(A.SVC)
            a.e(A.add_i(31, 31, 16))
        elif op == J.PRINTS:
            if vs:
                raise ValueError("print: ifade icinde kullanilamaz")
            bs = arg.encode()
            Y.base(a, 1, strs[arg])
            a.e(A.movz(0, 1)); load_imm(a, 2, len(bs)); a.e(A.movz(8, 64)); a.e(A.SVC)
        elif op == J.PRINT:
            r = vs.pop(); rt = vtypes.pop()
            if r != 0:
                a.e(A.mov(0, r))
            if rt == "f":
                a.bl("print_float")
            else:
                a.bl("print_int")
        else:
            raise ValueError(f"makine koduna cevrilemeyen komut: {J.NAMES[op]}")
    if len(code) in fn_end:
        if current_fn != fn_end[len(code)] or vs:
            raise ValueError("internal final fn end/stack mismatch")
        current_fn = None
    if vs:
        raise ValueError("ic hata: yigin dengesiz")
    ex_nr = 94 if pool_labels else 93  # exit_group cleanly reaps persistent CLONE_THREAD workers
    a.label(f"b{len(code)}")
    a.e(A.movz(0, 0)); a.e(A.movz(8, ex_nr)); a.e(A.SVC)
    a.label("mfail")
    a.e(A.movz(0, 3)); a.e(A.movz(8, ex_nr)); a.e(A.SVC)
    a.label("oob")
    a.e(A.movz(0, 2)); a.e(A.movz(8, ex_nr)); a.e(A.SVC)
    if pool_labels:
        # Persistent worker loop: x19 = pool, x20 = my_gen, x22 = tid (1..7), x28 = arena
        a.label("pool_wrk")
        a.e(A.add_i(13, 19, 8))   # &pool.gen
        a.e(A.add_i(14, 19, 40))  # &pool.sleepers
        a.label("pw_lp")
        load_imm(a, 15, 200000)
        a.label("pw_sp")
        a.e(ldar_w(21, 13))
        a.e(A.cmp_r(21, 20)); a.bcond(1, "pw_go")
        a.e(yield_i())
        a.e(subs_i(15, 15, 1)); a.bcond(1, "pw_sp")
        # Dekker wake guard: sleepers++ -> dmb ish -> recheck gen before FUTEX_WAIT
        a.e(A.movz(0, 1)); a.e(ldaddal_w(0, 14, 2))
        a.e(DMB_ISH)
        a.e(ldar_w(21, 13))
        a.e(A.cmp_r(21, 20)); a.bcond(1, "pw_go_d")
        a.e(A.mov(0, 13)); a.e(A.movz(1, 128)); a.e(A.mov(2, 20)); a.e(A.movz(3, 0))
        a.e(A.movz(8, 98)); a.e(A.SVC)  # FUTEX_WAIT_PRIVATE(&gen, my_gen)
        a.e(movn0(0)); a.e(ldaddal_w(0, 14, 2))
        a.b("pw_lp")
        a.label("pw_go_d")
        a.e(movn0(0)); a.e(ldaddal_w(0, 14, 2))
        a.label("pw_go")
        a.e(A.mov(20, 21))
        a.e(DMB_ISH)
        a.e(ldr_o(16, 19, 32))   # pool.tt (active thread limit 1..8)
        a.e(A.cmp_r(22, 16)); a.bcond(2, "pw_ack")  # tid >= tt -> skip work, ack!
        a.bl("pool_disp")
        a.label("pw_ack")
        a.e(DMB_ISH)
        a.e(A.add_i(3, 19, 24))  # &pool.rem
        a.e(movn0(0))            # w0 = -1
        a.e(ldaddal_w(0, 3, 1))  # old_rem = atomic_fetch_add(&rem, -1)
        a.e(A.cmp_i(1, 1)); a.bcond(1, "pool_wrk")
        a.e(DMB_ISH)
        a.e(A.add_i(2, 19, 48)); a.e(ldar_w(2, 2)); a.cbz(2, "pool_wrk")
        a.e(A.mov(0, 3)); a.e(A.movz(1, 129)); a.e(A.movz(2, 1)); a.e(A.movz(3, 0))
        a.e(A.movz(8, 98)); a.e(A.SVC)  # FUTEX_WAKE_PRIVATE(&rem, 1)
        a.b("pool_wrk")
        a.label("pool_disp")
        a.e(ldr_o(16, 19, 16))   # pool.fn_id
        for fi, flab in enumerate(pool_labels):
            load_imm(a, 17, fi)
            a.e(A.cmp_r(16, 17))
            a.bcond(0, flab)     # tail-branch into lb+"w" (which ends with RET -> back to pw_ack!)
        a.e(A.RET)
    print_int(a)
    if needs_fprint:
        print_float(a)
    if ykl is not None or needs_tr_sha:
        Y.tail(a)
    if needs_tr:
        import jyc2_tr as _JTR
        _JTR.emit_tr_runtime(a, A, with_sha=needs_tr_sha)
        if needs_tr_sha:
            import struct as _st_sha, jysha as _jsha
            a.label("ro_tr_sha_k")
            _kb = _st_sha.pack("<64I", *_jsha.K)
            for _k in range(0, len(_kb), 4):
                a.e(int.from_bytes(_kb[_k:_k + 4], "little"))
            for _hi, _hx in enumerate(tr_shas):
                a.label(f"ro_tr_sha_{_hi}")
                _hb = _st_sha.pack("<8I", *_st_sha.unpack(">8I", bytes.fromhex(_hx)))
                for _k in range(0, 32, 4):
                    a.e(int.from_bytes(_hb[_k:_k + 4], "little"))
        for _si, _ss in enumerate(tr_strs):
            a.label(f"ro_tr_{_si}")
            _b = _ss.encode("utf-8") + b"\x00"
            while len(_b) % 4: _b += b"\x00"
            for _k in range(0, len(_b), 4):
                a.e(int.from_bytes(_b[_k:_k + 4], "little"))
    a.link()
    if needs_tr:
        for _pos, _rd, _lab in tr_adrs:
            _off = (a.lab[_lab] - _pos) * 4
            _immlo = _off & 3; _immhi = (_off >> 2) & 0x7FFFF
            a.w[_pos] = 0x10000000 | (_immlo << 29) | (_immhi << 5) | _rd
    return a.w

if __name__ == "__main__":
    jyc.main(compile_fn=compile_code)
