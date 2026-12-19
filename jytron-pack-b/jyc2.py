import sys
import jytron as J
import jyasm as A
import jyc
import jyyk as Y
from jyc import print_int, load_imm, BIN, CMP

NREG = 8

from jybw4 import sdot, and16, ushr4, tbl, ld1_1, movi_imm, eor16, addv_s, subs_i
from jybw import add4s, ld1x4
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

def abase(a, off):
    if off <= 4095:
        a.e(A.add_i(9, 19, off))
    else:
        load_imm(a, 9, off)
        a.e(A.add_r(9, 19, 9))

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
def compile_code(code, funcs=None):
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
    ab = varb
    for op, arg in code:
        if op == J.DIM:
            if arg[0] in arr:
                raise ValueError("dizi iki kez tanimli: " + arg[0])
            if arg[1] > 65536:
                raise ValueError("dizi cok buyuk (en fazla 65536 eleman)")
            arr[arg[0]] = (ab, arg[1])
            ab += arg[1] * 8
    pks = {}
    pt = 0
    for op, arg in code:
        if op == J.PDIM:
            if arg[0] in pks or arg[0] in arr:
                raise ValueError("ad iki kez tanimli: " + arg[0])
            pks[arg[0]] = (pt, arg[1])
            pt += J.pack_bytes(arg[1])
    i8m = {}
    for op, arg in code:
        if op == J.I8DIM:
            if arg[0] in pks or arg[0] in arr or arg[0] in i8m:
                raise ValueError("ad iki kez tanimli: " + arg[0])
            i8m[arg[0]] = (pt, arg[1])
            pt += (arg[1] + 15) // 16 * 16
    tabo = None
    syn = None
    if any(op in (J.NOKTA4, J.MATVEC4, J.MATVEC4B) for op, arg in code):
        tabo = pt
        pt += 16
        if any(op in (J.MATVEC4, J.MATVEC4B) for op, arg in code):
            syn = pt
            pt += 4224
    strs = {}
    for op, arg in code:
        if op == J.PRINTS and arg not in strs:
            strs[arg] = pt
            pt += (len(arg.encode()) + 8) // 8 * 8
    ykl, pt = Y.layout(code, arr, pks, pt)
    frame = (ab + 15) // 16 * 16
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
    for nm, (off, n) in arr.items():
        abase(a, off)
        a.e(A.movz(10, 0)); load_imm(a, 12, n)
        a.label("z_" + nm)
        a.e(str_x(31, 9, 10)); a.e(A.add_i(10, 10, 1)); a.e(A.cmp_r(10, 12)); a.bcond(3, "z_" + nm)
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
            load_imm(a, py, offy); a.e(A.add_r(py, py, 19))
            load_imm(a, pb, offb); a.e(A.add_r(pb, pb, 19))
            load_imm(a, px, offx); a.e(A.add_r(px, px, 28))
            load_imm(a, ps, offs); a.e(A.add_r(ps, ps, 19))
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
            load_imm(a, pf, offf); a.e(A.add_r(pf, pf, 19))
            load_imm(a, px, offx); a.e(A.add_r(px, px, 28))
            load_imm(a, ps, offs); a.e(A.add_r(ps, ps, 19))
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
            load_imm(a, py, offy); a.e(A.add_r(py, py, 19))
            load_imm(a, pb, offb); a.e(A.add_r(pb, pb, 19))
            load_imm(a, pl, offl); a.e(A.add_r(pl, pl, 19))
            load_imm(a, ps, offs); a.e(A.add_r(ps, ps, 19))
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
        elif op in (J.MATVEC4, J.MATVEC4B):
            is_batch = op == J.MATVEC4B
            flt = len(arg) > 4; prs = len(arg) > 5; w, x, sc, y = arg[:4]
            if w not in pks or x not in i8m or sc not in arr or y not in arr:
                kind = "matvec4b" if is_batch else "matvec4"
                raise ValueError(f"{kind}(paket, int8, dizi, dizi, ...) bekleniyordu")
            tt = vs.pop()
            bb = vs.pop() if is_batch else None
            kk = vs.pop()
            rr = vs.pop()
            if vs:
                raise ValueError("ifade cok karmasik")
            offw, nw = pks[w]
            offx, nx = i8m[x]
            offs, ns = arr[sc]
            offy, ny = arr[y]
            dims = (tt, kk, rr, bb) if is_batch else (tt, kk, rr)
            fr = [9, 10, 11, 12, 13, 14, 15] + [q for q in range(8) if q not in dims]
            rw, rx, rs, ry, sy, t1, t2, g = fr[:8]
            lb = "mv" + str(len(a.w))
            a.cbz(tt, "oob"); a.e(A.cmp_i(tt, 8)); a.bcond(8, "oob")
            a.cbz(rr, "oob")
            load_imm(a, t1, min(ny, 65536)); a.e(A.cmp_r(rr, t1)); a.bcond(8, "oob")
            if is_batch:
                a.cbz(bb, "oob"); load_imm(a, t1, 65536); a.e(A.cmp_r(bb, t1)); a.bcond(8, "oob")
                a.e(mul_x(t1, rr, bb))
                load_imm(a, t2, min(ny, 65536)); a.e(A.cmp_r(t1, t2)); a.bcond(8, "oob")
            a.cbz(kk, "oob")
            a.e(and31(t1, kk)); a.cbnz(t1, "oob")
            if is_batch:
                load_imm(a, t2, 65536); a.e(A.cmp_r(kk, t2)); a.bcond(8, "oob")
                load_imm(a, t2, min(65536, ns * 32)); a.e(A.cmp_r(kk, t2)); a.bcond(8, "oob")
                a.e(mul_x(t1, bb, kk))
                load_imm(a, t2, min(nx, 65536)); a.e(A.cmp_r(t1, t2)); a.bcond(8, "oob")
            else:
                load_imm(a, t1, min(nx, 65536, ns * 32)); a.e(A.cmp_r(kk, t1)); a.bcond(8, "oob")
            a.e(mul_x(t1, rr, kk))
            load_imm(a, t2, nw); a.e(A.cmp_r(t1, t2)); a.bcond(8, "oob")
            if prs:
                load_imm(a, t2, 32 * ns); a.e(A.cmp_r(t1, t2)); a.bcond(8, "oob")
            load_imm(a, rw, offw); a.e(A.add_r(rw, rw, 28))
            load_imm(a, rx, offx); a.e(A.add_r(rx, rx, 28))
            load_imm(a, rs, offs); a.e(A.add_r(rs, rs, 19))
            load_imm(a, ry, offy); a.e(A.add_r(ry, ry, 19))
            load_imm(a, sy, syn); a.e(A.add_r(sy, sy, 28))
            a.e(str_o(rw, sy, 8)); a.e(str_o(rx, sy, 16)); a.e(str_o(rs, sy, 24)); a.e(str_o(ry, sy, 32))
            if is_batch:
                a.e(mul_x(t1, rr, bb)); a.e(str_o(t1, sy, 40)); a.e(str_o(rr, sy, 64))
            else:
                a.e(str_o(rr, sy, 40))
            a.e(str_o(kk, sy, 48)); a.e(str_o(tt, sy, 120)); a.e(str_o(31, sy, 0))
            a.e(A.movz(g, 1))
            a.label(lb + "G")
            a.e(mul_x(t1, g, kk)); load_imm(a, t2, 32768); a.e(A.cmp_r(t1, t2)); a.bcond(2, lb + "H")
            a.e(mul_x(t1, g, tt)); a.e(lsl_i(t1, t1, 2))
            if is_batch:
                a.e(mul_x(t2, rr, bb)); a.e(A.cmp_r(t1, t2))
            else:
                a.e(A.cmp_r(t1, rr))
            a.bcond(2, lb + "H")
            a.e(lsl_i(g, g, 1)); a.b(lb + "G")
            a.label(lb + "H")
            a.e(str_o(g, sy, 56))
            load_imm(a, 12, syn); a.e(A.add_r(12, 12, 28))
            a.e(ldr_o(11, 12, 120)); a.e(A.movz(10, 1))
            a.label(lb + "c")
            a.e(A.cmp_r(10, 11)); a.bcond(2, lb + "j")
            a.e(lsl_i(13, 10, 3)); a.e(A.add_r(13, 13, 12)); a.e(A.add_i(13, 13, 56))
            a.e(A.movz(1, 1)); a.e(str_o(1, 13, 0))
            a.e(lsl_i(1, 10, 9)); a.e(A.add_r(1, 1, 12)); a.e(A.add_i(1, 1, 128))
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
            wW, wX, wB, wD, wN, wQ, wA = 9, 10, 11, 12, 13, 14, 15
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
            if not is_batch:
                a.e(mul_x(wT1, wO, wK)); a.e(lsr_i(wT1, wT1, 1)); a.e(ldr_o(wW, wS, 8)); a.e(A.add_r(wW, wW, wT1))
                a.e(lsl_i(wT1, wO, 3)); a.e(ldr_o(wD, wS, 32)); a.e(A.add_r(wD, wD, wT1))
                if prs:
                    a.e(ldr_o(wB, wS, 24)); a.e(mul_x(wT1, wO, wN)); a.e(lsl_i(wT1, wT1, 3)); a.e(A.add_r(wB, wB, wT1))
            a.label(lb + "r")
            if is_batch:
                a.e(ldr_o(wT2, wS, 64)); a.e(A.udiv(wT1, wO, wT2)); a.e(A.msub(wQ, wT1, wT2, wO))
                a.e(ldr_o(wW, wS, 8)); a.e(mul_x(wT2, wQ, wK)); a.e(lsr_i(wT2, wT2, 1)); a.e(A.add_r(wW, wW, wT2))
                a.e(ldr_o(wD, wS, 32)); a.e(lsl_i(wT2, wO, 3)); a.e(A.add_r(wD, wD, wT2))
                a.e(ldr_o(wA, wS, 16)); a.e(mul_x(wT2, wT1, wK)); a.e(A.add_r(wA, wA, wT2))
                a.e(ldr_o(wP, wS, 24))
                if prs:
                    a.e(mul_x(wT2, wQ, wN)); a.e(lsl_i(wT2, wT2, 3)); a.e(A.add_r(wP, wP, wT2))
            else:
                a.e(A.add_i(wA, wX, 0)); a.e(A.add_i(wP, wB, 0))
            a.e(lsr_i(wQ, wN, 2))
            a.e(lsl_i(wT2, wQ, 2)); a.e(A.sub_r(wT2, wN, wT2))
            for r in (20, 21, 22, 23):
                a.e(eor16(r, r, r))
            a.cbz(wQ, lb + "t")
            a.label(lb + "q")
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
                sc_ldf(a, k, 12 + k, wP) if flt else a.e(ld1r4s(k, wP)); a.e(A.add_i(wP, wP, 8))
            for k in range(4):
                a.e(fadd4s(20 + k, 20 + k, 12 + k) if flt else mla4s(20 + k, 12 + k, k))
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
            if prs and not is_batch:
                a.e(lsl_i(wT1, wN, 3)); a.e(A.add_r(wB, wB, wT1))
            if is_batch:
                a.e(A.add_i(wO, wO, 1))
            a.e(subs_i(wC, wC, 1)); a.bcond(1, lb + "r")
            a.b(lb + "g")
            a.label(lb + "d")
            a.e(A.RET)
            a.label(lb + "z")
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
            load_imm(a, 12, min(nw, nx, 65536))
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
            Y.emit(a, arg, ykl, arr, pks)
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
