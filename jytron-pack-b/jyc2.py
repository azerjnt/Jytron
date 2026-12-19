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
DMB_ISH = 0xD5033BBF
assert str_o(0, 1, 0) == 0xF9000020 and ldr_o(0, 1, 0) == 0xF9400020 and ldr_o(0, 1, 8) == 0xF9400420
assert ldr_w(0, 1, 0) == 0xB9400020 and ldadd_x(0, 2, 1) == 0xF8200041

def ld1r8h(t, n): return 0x4D40C400 | (n << 5) | t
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
        if len(params) > 8:
            raise ValueError(f"fn '{fname}': native ABI supports at most 8 parameters")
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
            if op in (J.DIM, J.PDIM, J.I8DIM):
                raise ValueError(f"fn '{fname}': local array declarations are not yet supported")
            if op == J.STORE and arg not in local_names:
                local_names.append(arg)
        lreg = {n: 20 + i for i, n in enumerate(local_names[:NREG])}
        lmem = {n: 80 + 8 * i for i, n in enumerate(local_names[NREG:])}
        frame_size = (80 + 8 * len(lmem) + 15) // 16 * 16
        if frame_size > 4000:
            raise ValueError(f"fn '{fname}': local frame exceeds 4000 bytes")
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
    i8m = {}
    for op, arg in code:
        if op == J.I8DIM:
            if arg[0] in pks or arg[0] in arr or arg[0] in i8m:
                raise ValueError("ad iki kez tanimli: " + arg[0])
            i8m[arg[0]] = (pt, arg[1])
            pt += (arg[1] + 15) // 16 * 16
    tabo = None
    syn = None
    mm_xbuf = None
    mm_xbuf_bytes = 262144
    sp_acc = None
    sp_acc_len = 0
    needs_tab = any(op in (J.NOKTA4, J.MATVEC4, J.MATMUL4, J.SMATVEC4, J.MATVEC4E) for op, arg in code)
    needs_syn = any(op in (J.MATVEC4, J.MATMUL4, J.MATVEC4E) for op, arg in code)
    if needs_tab:
        tabo = pt
        pt += 16
    if needs_syn:
        syn = pt
        pt += 4256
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
    strs = {}
    for op, arg in code:
        if op == J.PRINTS and arg not in strs:
            strs[arg] = pt
            pt += (len(arg.encode()) + 8) // 8 * 8
    ykl, pt = Y.layout(code, arr, pks, pt)
    if pt > 512 * 1024 * 1024:
        raise ValueError("toplam bellek alani 512 MB sinirini asiyor")
    frame = (varb + 15) // 16 * 16
    if varb > 4000:
        raise ValueError("cok fazla degisken")
    a = A.Asm()
    if frame:
        if frame <= 4000:
            a.e(A.sub_i(31, 31, frame))
        else:
            load_imm(a, 17, frame)
            a.e(A.add_i(16, 31, 0)); a.e(A.sub_r(16, 16, 17)); a.e(A.add_i(31, 16, 0))
    a.e(A.add_i(19, 31, 0))
    for r in reg.values():
        a.e(A.movz(r, 0))
    for off in mem.values():
        a.e(A.str_(31, 19, off))
    # Arrays (`dizi`) live in MAP_ANONYMOUS mmap memory, which Linux zero-initializes.
    if pt:
        load_imm(a, 1, pt)
        a.e(A.movz(0, 0)); a.e(A.movz(2, 3)); a.e(A.movz(3, 0x22))
        a.e(movn0(4)); a.e(A.movz(5, 0)); a.e(A.movz(8, 222)); a.e(A.SVC)
        a.e(A.cmp_i(0, 0)); a.bcond(4, "mfail")
        a.e(A.mov(28, 0))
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
    vs = []
    fn_start = {info["entry"]: name for name, info in functions.items()}
    fn_end = {info["end"]: name for name, info in functions.items()}
    current_fn = None
    def enter_function(name):
        scope = fn_scopes[name]; frame_size = scope["frame"]
        a.e(A.sub_i(31, 31, frame_size))
        for k, r in enumerate(range(20, 28)):
            a.e(A.str_(r, 31, 8 * k))
        a.e(A.str_(29, 31, 64)); a.e(A.str_(30, 31, 72))
        a.e(A.add_i(29, 31, 0))
        for k, param in enumerate(scope["params"]):
            if param in scope["reg"]:
                dst = scope["reg"][param]
                if dst != k: a.e(A.mov(dst, k))
            else:
                a.e(A.str_(k, 29, scope["mem"][param]))
        params_set=set(scope["params"])
        for local in scope["locals"]:
            if local in params_set: continue
            if local in mem: a.e(A.ldr(16, 19, mem[local]))
            else: a.e(A.movz(16, 0))
            if local in scope["reg"]:
                if scope["reg"][local] != 16: a.e(A.mov(scope["reg"][local], 16))
            else:
                a.e(A.str_(16, 29, scope["mem"][local]))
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
            if not isinstance(arg, int) or arg >= 2 ** 63:
                raise ValueError("su an sadece tam sayilar destekleniyor")
            d = tmp(vs)
            load_imm(a, d, arg)
            vs.append(d)
        elif op == J.LOAD:
            if current_fn is not None:
                scope = fn_scopes[current_fn]
                if arg in scope["reg"]:
                    vs.append(scope["reg"][arg])
                elif arg in scope["mem"]:
                    d = tmp(vs); a.e(A.ldr(d, 29, scope["mem"][arg])); vs.append(d)
                elif arg in mem:
                    d = tmp(vs); a.e(A.ldr(d, 19, mem[arg])); vs.append(d)
                else:
                    raise ValueError(f"'{arg}' tanimli degil")
            elif arg in reg:
                vs.append(reg[arg])
            elif arg in mem:
                d = tmp(vs); a.e(A.ldr(d, 19, mem[arg])); vs.append(d)
            else:
                raise ValueError(f"'{arg}' tanimli degil")
        elif op == J.STORE:
            r = vs.pop()
            if current_fn is not None:
                scope = fn_scopes[current_fn]
                if arg in scope["reg"]:
                    if r != scope["reg"][arg]: a.e(A.mov(scope["reg"][arg], r))
                elif arg in scope["mem"]:
                    a.e(A.str_(r, 29, scope["mem"][arg]))
                else:
                    raise ValueError(f"fn '{current_fn}': local '{arg}' missing")
            elif arg in reg:
                if r != reg[arg]: a.e(A.mov(reg[arg], r))
            elif arg in mem:
                a.e(A.str_(r, 19, mem[arg]))
            else:
                raise ValueError(f"'{arg}' tanimli degil")
        elif op in BIN:
            y = vs.pop()
            x = vs.pop()
            d = tmp(vs)
            if op == J.DIV: a.cbz(y, "oob")
            a.e(BIN[op](d, x, y))
            vs.append(d)
        elif op in (J.DIM, J.PDIM, J.I8DIM):
            pass
        elif op == J.ALOAD and arg in i8m:
            i = vs.pop()
            off, n = i8m[arg]
            load_imm(a, 12, n)
            a.e(A.cmp_r(i, 12)); a.bcond(2, "oob")
            load_imm(a, 14, off); a.e(A.add_r(14, 14, 28))
            d = tmp(vs)
            a.e(ldrsb_r(d, 14, i))
            vs.append(d)
        elif op == J.ASTORE and arg in i8m:
            v = vs.pop()
            i = vs.pop()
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
            rr = vs.pop()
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
            rr = vs.pop()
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
                w, x, sc, y = arg
                if w not in pks or x not in i8m or sc not in arr or y not in arr:
                    raise ValueError("matvec4e(paket, int8, dizi, dizi, R, K, eid, ne) bekleniyordu")
                flt, prs = True, True
                ne_r = vs.pop()
                eid_r = vs.pop()
                kk = vs.pop()
                rr = vs.pop()
                if vs:
                    raise ValueError("ifade cok karmasik")
                busy = (rr, kk, eid_r, ne_r)
                fr = [9, 10, 11, 12, 13, 14, 15] + [q for q in range(8) if q not in busy]
                rw, rx, rs, ry, sy, t1, t2, g = fr[:8]
                offw, nw = pks[w]
                offx, nx = i8m[x]
                offs, ns = arr[sc]
                offy, ny = arr[y]
                lb = "mve" + str(len(a.w))
                a.cbz(ne_r, "oob")
                a.e(A.cmp_r(eid_r, ne_r)); a.bcond(2, "oob")
                a.cbz(rr, "oob")
                load_imm(a, t1, min(ny, 1048576)); a.e(A.cmp_r(rr, t1)); a.bcond(8, "oob")
                a.cbz(kk, "oob")
                a.e(and31(t1, kk)); a.cbnz(t1, "oob")
                load_imm(a, t1, min(nx, 1048576)); a.e(A.cmp_r(kk, t1)); a.bcond(8, "oob")
                a.e(umulh(t2, rr, kk)); a.cbnz(t2, "oob")
                a.e(mul_x(t1, rr, kk))
                load_imm(a, t2, 0x7FFFFFFF); a.e(A.cmp_r(t1, t2)); a.bcond(8, "oob")
                a.e(umulh(t2, t1, ne_r)); a.cbnz(t2, "oob")
                a.e(mul_x(t2, t1, ne_r))
                load_imm(a, g, nw); a.e(A.cmp_r(t2, g)); a.bcond(8, "oob")
                a.e(lsr_i(t2, t2, 5))
                load_imm(a, g, ns); a.e(A.cmp_r(t2, g)); a.bcond(8, "oob")
                load_imm(a, rw, offw); a.e(A.add_r(rw, rw, 28))
                a.e(mul_x(t2, eid_r, t1)); a.e(lsr_i(t2, t2, 1)); a.e(A.add_r(rw, rw, t2))
                load_imm(a, rs, offs); a.e(A.add_r(rs, rs, 28))
                a.e(mul_x(t2, eid_r, t1)); a.e(lsr_i(t2, t2, 5)); a.e(lsl_i(t2, t2, 3)); a.e(A.add_r(rs, rs, t2))
                load_imm(a, rx, offx); a.e(A.add_r(rx, rx, 28))
                load_imm(a, ry, offy); a.e(A.add_r(ry, ry, 28))
                load_imm(a, sy, syn); a.e(A.add_r(sy, sy, 28))
                a.e(str_o(rw, sy, 8)); a.e(str_o(rx, sy, 16)); a.e(str_o(rs, sy, 24)); a.e(str_o(ry, sy, 32))
                a.e(str_o(rr, sy, 40)); a.e(str_o(kk, sy, 48))
                a.e(A.movz(t1, 1)); a.e(str_o(t1, sy, 120)); a.e(str_o(31, sy, 0)); a.e(str_o(t1, sy, 56))
                a.bl(lb + "w")
                a.b(lb + "z")
            else:
                flt = len(arg) > 4; prs = len(arg) > 5; w, x, sc, y = arg[:4]
                if w not in pks or x not in i8m or sc not in arr or y not in arr:
                    raise ValueError("matvec4(paket, int8, dizi, dizi, R, K) bekleniyordu")
                tt = vs.pop()
                kk = vs.pop()
                rr = vs.pop()
                if vs:
                    raise ValueError("ifade cok karmasik")
                offw, nw = pks[w]
                offx, nx = i8m[x]
                offs, ns = arr[sc]
                offy, ny = arr[y]
                fr = [9, 10, 11, 12, 13, 14, 15] + [q for q in range(8) if q not in (tt, kk, rr)]
                rw, rx, rs, ry, sy, t1, t2, g = fr[:8]
                lb = "mv" + str(len(a.w))
                a.cbz(tt, "oob"); a.e(A.cmp_i(tt, 8)); a.bcond(8, "oob")
                a.cbz(rr, "oob")
                load_imm(a, t1, min(ny, 1048576)); a.e(A.cmp_r(rr, t1)); a.bcond(8, "oob")
                a.cbz(kk, "oob")
                a.e(and31(t1, kk)); a.cbnz(t1, "oob")
                load_imm(a, t1, min(nx, 1048576, ns * 32)); a.e(A.cmp_r(kk, t1)); a.bcond(8, "oob")
                a.e(umulh(t2, rr, kk)); a.cbnz(t2, "oob")
                a.e(mul_x(t1, rr, kk))
                load_imm(a, t2, 0x7FFFFFFF); a.e(A.cmp_r(t1, t2)); a.bcond(8, "oob")
                load_imm(a, t2, nw); a.e(A.cmp_r(t1, t2)); a.bcond(8, "oob")
                if prs:
                    load_imm(a, t2, 32 * ns); a.e(A.cmp_r(t1, t2)); a.bcond(8, "oob")
                load_imm(a, rw, offw); a.e(A.add_r(rw, rw, 28))
                load_imm(a, rx, offx); a.e(A.add_r(rx, rx, 28))
                load_imm(a, rs, offs); a.e(A.add_r(rs, rs, 28))
                load_imm(a, ry, offy); a.e(A.add_r(ry, ry, 28))
                load_imm(a, sy, syn); a.e(A.add_r(sy, sy, 28))
                a.e(str_o(rw, sy, 8)); a.e(str_o(rx, sy, 16)); a.e(str_o(rs, sy, 24)); a.e(str_o(ry, sy, 32))
                a.e(str_o(rr, sy, 40)); a.e(str_o(kk, sy, 48)); a.e(str_o(tt, sy, 120)); a.e(str_o(31, sy, 0))
                a.e(A.movz(g, 1)); load_imm(a, t2, 32768)
                a.label(lb + "G")
                a.e(mul_x(t1, g, kk)); a.e(A.cmp_r(t1, t2)); a.bcond(2, lb + "H")
                a.e(mul_x(t1, g, tt)); a.e(lsl_i(t1, t1, 2)); a.e(A.cmp_r(t1, rr)); a.bcond(2, lb + "H")
                a.e(lsl_i(g, g, 1)); a.b(lb + "G")
                a.label(lb + "H")
                a.e(str_o(g, sy, 56))
                load_imm(a, 12, syn); a.e(A.add_r(12, 12, 28))
                a.e(ldr_o(11, 12, 120)); a.e(A.movz(10, 1))
                a.label(lb + "c")
                a.e(A.cmp_r(10, 11)); a.bcond(2, lb + "j")
                a.e(lsl_i(13, 10, 3)); a.e(A.add_r(13, 13, 12)); a.e(A.add_i(13, 13, 56))
                a.e(A.movz(1, 1)); a.e(str_o(1, 13, 0))
                a.e(lsl_i(1, 10, 9)); a.e(A.add_r(1, 1, 12)); a.e(A.add_i(1, 1, 160))
                load_imm(a, 0, 0x250F00)
                a.e(A.movz(2, 0)); a.e(A.movz(3, 0)); a.e(A.mov(4, 13))
                a.e(A.movz(8, 220)); a.e(A.SVC)
                a.cbz(0, lb + "k")
                a.e(A.cmp_i(0, 0)); a.bcond(5, lb + "o")
                a.e(str_o(31, 13, 0))
                a.label(lb + "o")
                a.e(A.add_i(10, 10, 1)); a.b(lb + "c")
                a.label(lb + "j")
                a.bl(lb + "w")
                load_imm(a, 12, syn); a.e(A.add_r(12, 12, 28))
                a.e(ldr_o(11, 12, 120)); a.e(A.movz(10, 1))
                a.label(lb + "u")
                a.e(A.cmp_r(10, 11)); a.bcond(2, lb + "x")
                a.e(lsl_i(13, 10, 3)); a.e(A.add_r(13, 13, 12)); a.e(A.add_i(13, 13, 56))
                a.label(lb + "v")
                a.e(ldr_w(2, 13, 0)); a.cbz(2, lb + "n")
                a.e(A.mov(0, 13)); a.e(A.movz(1, 0)); a.e(A.movz(3, 0)); a.e(A.movz(8, 98)); a.e(A.SVC)
                a.b(lb + "v")
                a.label(lb + "n")
                a.e(A.add_i(10, 10, 1)); a.b(lb + "u")
                a.label(lb + "x")
                a.e(DMB_ISH); a.b(lb + "z")
                a.label(lb + "k")
                a.bl(lb + "w")
                a.e(DMB_ISH); a.e(A.movz(0, 0)); a.e(A.movz(8, 93)); a.e(A.SVC)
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
                a.e(ldr_o(wB, wS, 24)); a.e(mul_x(wT1, wO, wN)); a.e(lsl_i(wT1, wT1, 3)); a.e(A.add_r(wB, wB, wT1))
            if flt:
                # 2-row tiled SIMD kernel: load 64B of activations ONCE for 2 rows, batch 4 f16 scales with ld2+uzp1+fcvtl, fuse fmla4s_e.
                a.label(lb + "r2")
                a.e(A.cmp_i(wC, 2)); a.bcond(3, lb + "r1ck")
                a.e(lsr_i(wT1, wK, 1)); a.e(A.add_r(wW1, wW, wT1))
                a.e(A.mov(wA, wX)); a.e(A.mov(wP, wB))
                if prs:
                    a.e(lsl_i(wT1, wN, 3)); a.e(A.add_r(wP1, wB, wT1))
                a.e(lsr_i(wQ, wN, 2))
                a.e(lsl_i(wT2, wQ, 2)); a.e(A.sub_r(wT2, wN, wT2))
                for r in (20, 21, 22, 23, 28, 29, 30, 31):
                    a.e(eor16(r, r, r))
                s1 = 15 if prs else 14
                a.cbz(wQ, lb + "t2")
                a.label(lb + "q2")
                a.e(ld2_4s(0, wP)); a.e(uzp1_8h(14, 0, 0)); a.e(fcvtl4s(14, 14)); a.e(A.add_i(wP, wP, 32))
                if prs:
                    a.e(ld2_4s(0, wP1)); a.e(uzp1_8h(15, 0, 0)); a.e(fcvtl4s(15, 15)); a.e(A.add_i(wP1, wP1, 32))
                for pair in range(2):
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
                    a.e(fmla4s_e(20 + b0, 12, 14, b0)); a.e(fmla4s_e(21 + b0, 13, 14, b0 + 1))
                    a.e(fmla4s_e(28 + b0, 0, s1, b0)); a.e(fmla4s_e(29 + b0, 1, s1, b0 + 1))
                a.e(A.add_i(wA, wA, 128)); a.e(A.add_i(wW, wW, 64)); a.e(A.add_i(wW1, wW1, 64))
                a.e(subs_i(wQ, wQ, 1)); a.bcond(1, lb + "q2")
                a.label(lb + "t2")
                a.cbz(wT2, lb + "e2")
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
                a.e(ld1r8h(14, wP)); a.e(fcvtl4s(14, 14)); a.e(A.add_i(wP, wP, 8))
                if prs:
                    a.e(ld1r8h(15, wP1)); a.e(fcvtl4s(15, 15)); a.e(A.add_i(wP1, wP1, 8))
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
                a.e(ld2_4s(0, wP)); a.e(uzp1_8h(0, 0, 0)); a.e(fcvtl4s(0, 0)); a.e(A.add_i(wP, wP, 32))
                for k in range(4):
                    a.e(eor16(12 + k, 12 + k, 12 + k))
                for k in range(4):
                    a.e(sdot(12 + k, 4 + k, 24 + 2 * k)); a.e(sdot(12 + k, 8 + k, 25 + 2 * k))
                for k in range(4):
                    a.e(scvtf4s(12 + k, 12 + k))
                for k in range(4):
                    a.e(fmla4s_e(20 + k, 12 + k, 0, k))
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
            a.label(lb + "b")
            a.e(ld1_1(0, wW)); a.e(A.add_i(wW, wW, 16))
            a.e(and16(4, 0, 18)); a.e(ushr4(8, 0))
            a.e(tbl(4, 17, 4)); a.e(tbl(8, 17, 8))
            a.e(ld1_1(24, wA)); a.e(A.add_i(wA, wA, 16))
            a.e(ld1_1(25, wA)); a.e(A.add_i(wA, wA, 16))
            a.e(eor16(26, 26, 26))
            a.e(sdot(26, 4, 24)); a.e(sdot(26, 8, 25))
            sc_ldf(a, 27, 26, wP) if flt else a.e(ld1r4s(27, wP)); a.e(A.add_i(wP, wP, 8))
            a.e(fadd4s(20, 20, 26) if flt else mla4s(20, 26, 27))
            a.e(subs_i(wT2, wT2, 1)); a.bcond(1, lb + "b")
            a.label(lb + "e")
            a.e((fadd4s if flt else add4s)(20, 20, 21)); a.e((fadd4s if flt else add4s)(22, 22, 23)); a.e((fadd4s if flt else add4s)(20, 20, 22))
            sc_fin(a, wT1) if flt else (a.e(addv_s(20, 20)), a.e(smov_x(wT1, 20))); a.e(str_post_x(wT1, wD))
            if prs:
                a.e(lsl_i(wT1, wN, 3)); a.e(A.add_r(wB, wB, wT1))
            a.e(subs_i(wC, wC, 1)); a.bcond(1, lb + "r")
            a.b(lb + "g")
            a.label(lb + "d")
            a.e(A.RET)
            a.label(lb + "z")
        elif op == J.MATMUL4:
            prs = len(arg) > 5; w, x, sc, y = arg[:4]
            if w not in pks or x not in i8m or sc not in arr or y not in arr:
                raise ValueError("matmul4s(paket, int8, dizi, dizi, R, K, B[, T]) bekleniyordu")
            tt = vs.pop()
            bb = vs.pop()
            kk = vs.pop()
            rr = vs.pop()
            if vs:
                raise ValueError("ifade cok karmasik")
            offw, nw = pks[w]
            offx, nx = i8m[x]
            offs, ns = arr[sc]
            offy, ny = arr[y]
            fr = [9, 10, 11, 12, 13, 14, 15] + [q for q in range(8) if q not in (tt, kk, rr, bb)]
            rw, rx, rs, ry, sy, t1, t2, g = fr[:8]
            lb = "mm" + str(len(a.w))
            a.cbz(tt, "oob"); a.e(A.cmp_i(tt, 8)); a.bcond(8, "oob")
            a.cbz(bb, "oob"); load_imm(a, t1, 1024); a.e(A.cmp_r(bb, t1)); a.bcond(8, "oob")
            a.cbz(rr, "oob"); load_imm(a, t1, 1048576); a.e(A.cmp_r(rr, t1)); a.bcond(8, "oob")
            a.cbz(kk, "oob"); a.e(and31(t1, kk)); a.cbnz(t1, "oob")
            load_imm(a, t1, 1048576); a.e(A.cmp_r(kk, t1)); a.bcond(8, "oob")
            a.e(umulh(t2, rr, kk)); a.cbnz(t2, "oob")
            a.e(mul_x(t1, rr, kk))
            load_imm(a, t2, 0x7FFFFFFF); a.e(A.cmp_r(t1, t2)); a.bcond(8, "oob")
            load_imm(a, t2, nw); a.e(A.cmp_r(t1, t2)); a.bcond(8, "oob")
            if prs:
                load_imm(a, t2, 32 * ns); a.e(A.cmp_r(t1, t2)); a.bcond(8, "oob")
            else:
                a.e(lsr_i(t2, kk, 5)); load_imm(a, g, ns); a.e(A.cmp_r(t2, g)); a.bcond(8, "oob")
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
            a.e(str_o(31, sy, 0)); a.e(A.movz(g, 1)); a.e(str_o(g, sy, 56))
            # Pack 4-token groups into chunk-interleaved 512B tiles ([c: t0(128B),t1,t2,t3]) in mm_xbuf ONCE
            # to completely eliminate Cortex-A75 2KB/4KB L1D cache-set conflict aliasing on power-of-2 K.
            load_imm(a, 0, syn); a.e(A.add_r(0, 0, 28))
            a.e(ldr_o(1, 0, 48))   # K
            a.e(ldr_o(2, 0, 128))  # B
            a.e(ldr_o(3, 0, 16))   # wX
            load_imm(a, 4, mm_xbuf); a.e(A.add_r(4, 4, 28))
            a.e(lsr_i(5, 2, 2)); a.e(lsl_i(5, 5, 2))  # B4
            a.e(str_o(31, 0, 136))
            a.cbz(5, lb + "pkd")
            a.e(lsr_i(7, 1, 7))    # nc = K // 128
            a.cbz(7, lb + "pkd")
            a.e(umulh(6, 5, 1)); a.cbnz(6, lb + "pkd")
            a.e(mul_x(6, 5, 1))
            load_imm(a, 14, mm_xbuf_bytes); a.e(A.cmp_r(6, 14)); a.bcond(8, lb + "pkd")
            a.e(str_o(4, 0, 136))
            a.e(A.mov(8, 4))       # dst cursor
            a.e(A.movz(9, 0))      # t0 = 0
            a.label(lb + "pkt")
            a.e(A.cmp_r(9, 5)); a.bcond(2, lb + "pkd")
            a.e(A.movz(10, 0))     # c = 0
            a.label(lb + "pkc")
            a.e(A.cmp_r(10, 7)); a.bcond(2, lb + "pktn")
            a.e(lsl_i(11, 10, 7))  # c * 128
            a.e(mul_x(12, 9, 1)); a.e(A.add_r(12, 12, 11)); a.e(A.add_r(12, 3, 12))
            for tok in range(4):
                for off in (0, 32, 64, 96):
                    a.e(ldp_q(0, 1, 12, off))
                    a.e(stp_q(0, 1, 8, off))
                a.e(A.add_i(8, 8, 128))
                if tok < 3:
                    a.e(A.add_r(12, 12, 1))
            a.e(A.add_i(10, 10, 1)); a.b(lb + "pkc")
            a.label(lb + "pktn")
            a.e(A.add_i(9, 9, 4)); a.b(lb + "pkt")
            a.label(lb + "pkd")
            load_imm(a, 12, syn); a.e(A.add_r(12, 12, 28))
            a.e(ldr_o(11, 12, 120)); a.e(A.movz(10, 1))
            a.label(lb + "c")
            a.e(A.cmp_r(10, 11)); a.bcond(2, lb + "j")
            a.e(lsl_i(13, 10, 3)); a.e(A.add_r(13, 13, 12)); a.e(A.add_i(13, 13, 56))
            a.e(A.movz(1, 1)); a.e(str_o(1, 13, 0))
            a.e(lsl_i(1, 10, 9)); a.e(A.add_r(1, 1, 12)); a.e(A.add_i(1, 1, 160))
            load_imm(a, 0, 0x250F00)
            a.e(A.movz(2, 0)); a.e(A.movz(3, 0)); a.e(A.mov(4, 13))
            a.e(A.movz(8, 220)); a.e(A.SVC)
            a.cbz(0, lb + "k")
            a.e(A.cmp_i(0, 0)); a.bcond(5, lb + "o")
            a.e(str_o(31, 13, 0))
            a.label(lb + "o")
            a.e(A.add_i(10, 10, 1)); a.b(lb + "c")
            a.label(lb + "j")
            a.bl(lb + "w")
            load_imm(a, 12, syn); a.e(A.add_r(12, 12, 28))
            a.e(ldr_o(11, 12, 120)); a.e(A.movz(10, 1))
            a.label(lb + "u")
            a.e(A.cmp_r(10, 11)); a.bcond(2, lb + "x")
            a.e(lsl_i(13, 10, 3)); a.e(A.add_r(13, 13, 12)); a.e(A.add_i(13, 13, 56))
            a.label(lb + "v")
            a.e(ldr_w(2, 13, 0)); a.cbz(2, lb + "n")
            a.e(A.mov(0, 13)); a.e(A.movz(1, 0)); a.e(A.movz(3, 0)); a.e(A.movz(8, 98)); a.e(A.SVC)
            a.b(lb + "v")
            a.label(lb + "n")
            a.e(A.add_i(10, 10, 1)); a.b(lb + "u")
            a.label(lb + "x")
            a.e(DMB_ISH); a.b(lb + "z")
            a.label(lb + "k")
            a.bl(lb + "w")
            a.e(DMB_ISH); a.e(A.movz(0, 0)); a.e(A.movz(8, 93)); a.e(A.SVC)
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
            # Process this row `wO` across all B tokens in tiles of 4 (plus 1-token tail).
            a.e(A.movz(wT0, 0))
            a.label(lb + "tk")
            a.e(ldr_o(wT1, wS, 128))
            a.e(A.add_i(wT2, wT0, 4)); a.e(A.cmp_r(wT2, wT1)); a.bcond(8, lb + "t1")
            # 4-token tile starting at token wT0 for row wO
            a.e(mul_x(wT1, wO, wK)); a.e(lsr_i(wT1, wT1, 1)); a.e(ldr_o(wW, wS, 8)); a.e(A.add_r(wW, wW, wT1))
            a.e(ldr_o(wB, wS, 24))
            if prs:
                a.e(mul_x(wT1, wO, wN)); a.e(lsl_i(wT1, wT1, 3)); a.e(A.add_r(wB, wB, wT1))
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
            a.e(ldp_q(0, 1, wW, 0)); a.e(ldp_q(2, 3, wW, 32)); a.e(A.add_i(wW, wW, 64))
            for k in range(4):
                a.e(and16(4 + k, k, 15)); a.e(ushr4(8 + k, k))
            for k in range(4):
                a.e(tbl(4 + k, 14, 4 + k)); a.e(tbl(8 + k, 14, 8 + k))
            a.e(ld2_4s(0, wP)); a.e(uzp1_8h(0, 0, 0)); a.e(fcvtl4s(0, 0)); a.e(A.add_i(wP, wP, 32))
            for tok in range(4):
                bo = 128 * tok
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
            a.e(A.add_i(wXp, wXp, 512))
            a.e(subs_i(wQ, wQ, 1)); a.bcond(1, lb + "4qp")
            a.e(lsr_i(wBoff, wN, 2)); a.e(lsl_i(wBoff, wBoff, 7))
            a.b(lb + "4t")
            a.label(lb + "4q")
            # Decode 4 weight blocks (64B = 128 weights) + 4 fp16 scales ONCE across all 4 tokens!
            # v14=TABLO, v15=0x0F, v16..v31 = 4 tokens x 4 slots (bit-exact order vs matvec4s).
            a.e(ldp_q(0, 1, wW, 0)); a.e(ldp_q(2, 3, wW, 32)); a.e(A.add_i(wW, wW, 64))
            for k in range(4):
                a.e(and16(4 + k, k, 15)); a.e(ushr4(8 + k, k))
            for k in range(4):
                a.e(tbl(4 + k, 14, 4 + k)); a.e(tbl(8 + k, 14, 8 + k))
            a.e(ld2_4s(0, wP)); a.e(uzp1_8h(0, 0, 0)); a.e(fcvtl4s(0, 0)); a.e(A.add_i(wP, wP, 32))
            a.e(A.add_r(wXp, wX, wBoff))
            for tok in range(4):
                # Read 128 contiguous bytes per token with dual-buffered (v1,v2,v12) and (v3,v13,v1) for ILP.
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
            a.label(lb + "4b")
            a.e(ld1_1(0, wW)); a.e(A.add_i(wW, wW, 16))
            a.e(and16(1, 0, 15)); a.e(ushr4(2, 0))
            a.e(tbl(1, 14, 1)); a.e(tbl(2, 14, 2))
            a.e(ld1r8h(3, wP)); a.e(fcvtl4s(3, 3)); a.e(A.add_i(wP, wP, 8))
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
            a.e(ldr_o(wT1, wS, 128)); a.e(A.cmp_r(wT0, wT1)); a.bcond(2, lb + "rg")
            a.e(mul_x(wT1, wO, wK)); a.e(lsr_i(wT1, wT1, 1)); a.e(ldr_o(wW, wS, 8)); a.e(A.add_r(wW, wW, wT1))
            a.e(ldr_o(wB, wS, 24))
            if prs:
                a.e(mul_x(wT1, wO, wN)); a.e(lsl_i(wT1, wT1, 3)); a.e(A.add_r(wB, wB, wT1))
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
                a.e(fmla4s_e(16 + k, 20 + k, 0, k))
            a.e(subs_i(wQ, wQ, 1)); a.bcond(1, lb + "1q")
            a.label(lb + "1t")
            a.cbz(wT2, lb + "1e")
            a.label(lb + "1b")
            a.e(ld1_1(0, wW)); a.e(A.add_i(wW, wW, 16))
            a.e(and16(1, 0, 15)); a.e(ushr4(2, 0))
            a.e(tbl(1, 14, 1)); a.e(tbl(2, 14, 2))
            a.e(ld1r8h(3, wP)); a.e(fcvtl4s(3, 3)); a.e(A.add_i(wP, wP, 8))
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
            a.label(lb + "wd")
            a.e(A.RET)
            a.label(lb + "z")
        elif op == J.SMATVEC4:
            wc, x, ac, y = arg
            if wc not in pks or x not in i8m or ac not in arr or y not in arr:
                raise ValueError("smatvec4s(paket, int8, dizi, dizi, R, K) bekleniyordu")
            kk = vs.pop()
            rr = vs.pop()
            if vs:
                raise ValueError("ifade cok karmasik")
            offw, nw = pks[wc]
            offx, nx = i8m[x]
            offs, ns = arr[ac]
            offy, ny = arr[y]
            lb = "sm" + str(len(a.w))
            # Save rr and kk into x14/x15 before touching other regs.
            if rr != 14: a.e(A.mov(14, rr))
            if kk != 15: a.e(A.mov(15, kk))
            a.cbz(14, "oob"); a.e(and31(7, 14)); a.cbnz(7, "oob")
            load_imm(a, 7, min(ny, sp_acc_len, 1048576)); a.e(A.cmp_r(14, 7)); a.bcond(8, "oob")
            a.cbz(15, "oob"); load_imm(a, 7, min(nx, 1048576)); a.e(A.cmp_r(15, 7)); a.bcond(8, "oob")
            a.e(umulh(7, 14, 15)); a.cbnz(7, "oob")
            a.e(mul_x(7, 14, 15))
            load_imm(a, 6, 0x7FFFFFFF); a.e(A.cmp_r(7, 6)); a.bcond(8, "oob")
            load_imm(a, 6, nw); a.e(A.cmp_r(7, 6)); a.bcond(8, "oob")
            a.e(lsr_i(0, 14, 5))
            a.e(mul_x(7, 15, 0)); load_imm(a, 6, ns); a.e(A.cmp_r(7, 6)); a.bcond(8, "oob")
            load_imm(a, 9, offw); a.e(A.add_r(9, 9, 28))
            load_imm(a, 10, offx); a.e(A.add_r(10, 10, 28))
            load_imm(a, 11, offs); a.e(A.add_r(11, 11, 28))
            load_imm(a, 12, offy); a.e(A.add_r(12, 12, 28))
            load_imm(a, 13, sp_acc); a.e(A.add_r(13, 13, 28))
            # Zero float32 accumulator buffer `sp_acc[0..R-1]` (R is a multiple of 32).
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
            a.e(mul_x(7, 2, 0)); a.e(lsl_i(7, 7, 3)); a.e(A.add_r(5, 11, 7))
            a.e(A.mov(6, 13)); a.e(A.mov(1, 0))
            a.label(lb + "bk")
            a.e(ld1_1(0, 4)); a.e(A.add_i(4, 4, 16))
            a.e(and16(4, 0, 18)); a.e(ushr4(5, 0))
            a.e(tbl(4, 17, 4)); a.e(tbl(5, 17, 5))
            a.e(ld1r8h(6, 5)); a.e(fcvtl4s(6, 6)); a.e(A.add_i(5, 5, 8))
            a.e(fmul_s(6, 6, 3))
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
            kk = vs.pop()
            nn = vs.pop()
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
            xo = vs.pop()
            o = vs.pop()
            n = vs.pop()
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
            vs.append(d)
        elif op == J.ALOAD and arg in pks:
            i = vs.pop()
            off, n = pks[arg]
            load_imm(a, 12, n)
            a.e(A.cmp_r(i, 12)); a.bcond(2, "oob")
            pidx(a, i, off)
            d = tmp(vs)
            a.e(ldrb_r(d, 14, 13)); a.e(lsrv(d, d, 15)); a.e(and15(d, d))
            a.e(A.cmp_i(d, 15)); a.bcond(A.EQ, "oob")
            a.e(A.sub_i(d, d, 7))
            vs.append(d)
        elif op == J.ASTORE and arg in pks:
            v = vs.pop()
            i = vs.pop()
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
            if arg not in arr:
                raise ValueError("'" + arg + "' dizi degil")
            i = vs.pop()
            off, n = arr[arg]
            load_imm(a, 12, n)
            a.e(A.cmp_r(i, 12)); a.bcond(2, "oob")
            abase(a, off)
            d = tmp(vs)
            a.e(ldr_x(d, 9, i))
            vs.append(d)
        elif op == J.ASTORE:
            if arg not in arr:
                raise ValueError("'" + arg + "' dizi degil")
            v = vs.pop()
            i = vs.pop()
            off, n = arr[arg]
            load_imm(a, 12, n)
            a.e(A.cmp_r(i, 12)); a.bcond(2, "oob")
            abase(a, off)
            a.e(str_x(v, 9, i))
        elif op == J.NEG:
            r = vs.pop()
            d = tmp(vs)
            a.e(A.sub_r(d, 31, r))
            vs.append(d)
        elif op in CMP:
            y = vs.pop()
            x = vs.pop()
            d = tmp(vs)
            a.e(A.cmp_r(x, y))
            a.e(A.cset(d, CMP[op]))
            vs.append(d)
        elif op == J.JMP:
            a.b(f"b{arg}")
        elif op == J.JZ:
            a.cbz(vs.pop(), f"b{arg}")
        elif op == J.CALL:
            fname, argc = arg
            if fname not in functions:
                raise ValueError(f"native fn '{fname}' not found or unsupported")
            params = functions[fname]["params"]
            if argc != len(params):
                raise ValueError(f"fn '{fname}' expects {len(params)} arguments, got {argc}")
            if argc > 8 or argc > len(vs):
                raise ValueError(f"fn '{fname}' argument count is unsupported")
            saved = tuple(vs)
            for r in saved:
                a.e(A.sub_i(31, 31, 16)); a.e(A.str_(r, 31, 0))
            for k in range(argc):
                a.e(A.ldr(k, 31, 16 * (argc - 1 - k)))
            a.bl("fn_" + fname)
            a.e(A.mov(16, 0))
            for r in reversed(saved):
                a.e(A.ldr(r, 31, 0)); a.e(A.add_i(31, 31, 16))
            if argc: vs = vs[:-argc]
            d = tmp(vs); a.e(A.mov(d, 16)); vs.append(d)
        elif op == J.RET:
            if current_fn is None:
                raise ValueError("RET outside fn")
            if len(vs) != 1:
                raise ValueError(f"fn '{current_fn}' must return exactly one value")
            result = vs.pop(); scope = fn_scopes[current_fn]
            a.e(A.mov(16, result))
            for k, r in enumerate(range(20, 28)):
                a.e(A.ldr(r, 31, 8 * k))
            a.e(A.ldr(29, 31, 64)); a.e(A.ldr(30, 31, 72))
            a.e(A.add_i(31, 31, scope["frame"]))
            a.e(A.mov(0, 16)); a.e(A.RET)
        elif op == J.YUKLE:
            if vs:
                raise ValueError("yukle: ifade icinde kullanilamaz")
            Y.emit(a, arg, ykl, arr, pks, embed=embed)
        elif op == J.PUTB:
            r = vs.pop()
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
            r = vs.pop()
            if r != 0:
                a.e(A.mov(0, r))
            a.bl("print_int")
        else:
            raise ValueError(f"makine koduna cevrilemeyen komut: {J.NAMES[op]}")
    if len(code) in fn_end:
        if current_fn != fn_end[len(code)] or vs:
            raise ValueError("internal final fn end/stack mismatch")
        current_fn = None
    if vs:
        raise ValueError("ic hata: yigin dengesiz")
    a.label(f"b{len(code)}")
    a.e(A.movz(0, 0)); a.e(A.movz(8, 93)); a.e(A.SVC)
    a.label("mfail")
    a.e(A.movz(0, 3)); a.e(A.movz(8, 93)); a.e(A.SVC)
    a.label("oob")
    a.e(A.movz(0, 2)); a.e(A.movz(8, 93)); a.e(A.SVC)
    print_int(a)
    if ykl is not None:
        Y.tail(a)
    a.link()
    return a.w

jyc.compile_code = compile_code

if __name__ == "__main__":
    jyc.main()
