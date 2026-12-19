#!/usr/bin/env python3
"""Regression tests for Jytron's 15-state packed integer invariant."""
import hashlib
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TMP = ROOT / 'sonuc'
TMP.mkdir(exist_ok=True)

def run(argv):
    return subprocess.run(argv, cwd=ROOT, text=True, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, timeout=60, check=False)

def compile_and_run(name, source, blob=None):
    rel = Path('sonuc') / f'_arena_pack15_{name}.jy'
    src = ROOT / rel
    exe = src.with_suffix('')
    payload = TMP / '_arena_pack15_payload.bin'
    src.write_text(source, encoding='utf-8')
    if blob is not None:
        payload.write_bytes(blob)
    comp = run([sys.executable, 'jyc2.py', rel.as_posix()])
    if comp.returncode != 0 or not exe.is_file():
        raise AssertionError(f'{name}: compile failed ({comp.returncode}): {comp.stdout[-2000:]}')
    vm = run([sys.executable, 'jytron.py', rel.as_posix()])
    native = run([str(exe)])
    return vm, native, comp, src, exe, payload

def assert_ok_pair(name, source, expected):
    vm, native, comp, *_ = compile_and_run(name, source)
    assert vm.returncode == 0 and vm.stdout == expected, (name, 'VM', vm.returncode, repr(vm.stdout))
    assert native.returncode == 0 and native.stdout == expected, (name, 'native', native.returncode, repr(native.stdout))
    print(f'PASS {name}: VM/native exact output ({len(expected.encode())} bytes)')

def assert_rejected_pair(name, source, vm_fragment, native_code, blob=None):
    vm, native, comp, *_ = compile_and_run(name, source, blob=blob)
    assert vm.returncode == 1 and vm_fragment in vm.stdout, (name, 'VM', vm.returncode, repr(vm.stdout))
    assert native.returncode == native_code, (name, 'native', native.returncode, repr(native.stdout))
    print(f'PASS {name}: VM rejects (exit 1); native rejects (exit {native_code})')


def assert_valid_load_pair():
    values = [i % 15 - 7 for i in range(32)]
    raw = bytearray(16)
    for i, value in enumerate(values):
        raw[(i >> 5) * 16 + (i & 15)] |= (value + 7) << (4 * ((i >> 4) & 1))
    blob = bytes(raw)
    digest = hashlib.sha256(blob).hexdigest()
    source = chr(10).join([
        'pack p[32]',
        f'load("sonuc/_arena_pack15_payload.bin","{digest}",p)',
        *(f'print(p[{i}])' for i in range(32)),
    ]) + chr(10)
    expected = chr(10).join(str(value) for value in values) + chr(10)
    vm, native, comp, *_ = compile_and_run('valid_load_all_codes', source, blob=blob)
    assert comp.returncode == 0, ('valid_load_all_codes', 'compile', comp.returncode, repr(comp.stdout))
    assert vm.returncode == 0 and vm.stdout == expected, ('valid_load_all_codes', 'VM', vm.returncode, repr(vm.stdout))
    assert native.returncode == 0 and native.stdout == expected, ('valid_load_all_codes', 'native', native.returncode, repr(native.stdout))
    print('PASS valid load: VM/native exact values across all 15 legal codes')

def assert_native_scalar_aload_rejects_reserved():
    import shutil
    isolated = TMP / '_arena_pack15_native_aload_testmods'
    rel = Path('sonuc') / '_arena_pack15_native_aload.jy'
    src = ROOT / rel
    exe = src.with_suffix('')
    payload = TMP / '_arena_pack15_native_aload_payload.bin'
    artifacts = (isolated, src, exe, payload)
    if any(path.exists() for path in artifacts):
        raise AssertionError('refusing to overwrite an unexpected isolated native ALOAD artifact')
    modules = ('jytron.py', 'jyasm.py', 'jyc.py', 'jyyk.py', 'jysha.py', 'jybw4.py', 'jybw.py', 'jyc2.py')
    old = """        if nm in pks:
            load_imm(a, 11, sz)
            a.e(A.movz(13, 0))
            lbv = u + "p%d" % k
            a.label(lbv)
            a.e(ldrb_r(12, 9, 13))
            a.e(and15(14, 12))
            a.e(A.cmp_i(14, 15)); a.bcond(A.EQ, "lf7")
            a.e(lsr_i(14, 12, 4)); a.e(and15(14, 14))
            a.e(A.cmp_i(14, 15)); a.bcond(A.EQ, "lf7")
            a.e(A.add_i(13, 13, 1)); a.e(A.cmp_r(13, 11)); a.bcond(3, lbv)
            base(a, 9, BO + o)
            base(a, 10, pks[nm][0])
"""
    new = """        if nm in pks:
            # Test-only bypass of loader nibble scan; scalar ALOAD generation remains production code.
            base(a, 9, BO + o)
            base(a, 10, pks[nm][0])
"""
    try:
        isolated.mkdir()
        for name in modules:
            shutil.copy2(ROOT / name, isolated / name)
        jyyk_copy = isolated / 'jyyk.py'
        code = jyyk_copy.read_text(encoding='utf-8')
        if code.count(old) != 1:
            raise AssertionError(f'expected exactly one loader scan to bypass in test copy, found {code.count(old)}')
        jyyk_copy.write_text(code.replace(old, new, 1), encoding='utf-8')
        blob = bytes([0x0F]) + bytes(15)
        payload.write_bytes(blob)
        digest = hashlib.sha256(blob).hexdigest()
        source = chr(10).join([
            'pack p[32]',
            f'load("sonuc/_arena_pack15_native_aload_payload.bin","{digest}",p)',
            'print(p[0])',
        ]) + chr(10)
        src.write_text(source, encoding='utf-8')
        comp = run([sys.executable, str(isolated / 'jyc2.py'), rel.as_posix()])
        if comp.returncode != 0 or not exe.is_file():
            raise AssertionError(('isolated native compile', comp.returncode, repr(comp.stdout[-2000:])))
        native = run([str(exe)])
        assert native.returncode == 2, ('isolated native scalar ALOAD', native.returncode, repr(native.stdout))
        print('PASS native scalar ALOAD: rejects reserved code 15 (exit 2) after test-only loader-scan bypass')
    finally:
        for path in (src, exe, payload):
            if path.exists():
                path.unlink()
        if isolated.exists():
            shutil.rmtree(isolated)


def assert_pack_length_boundaries():
    # Cover short tails, the low/high-nibble split, and starts of later 32-cell blocks.
    sizes = (1, 7, 8, 15, 16, 17, 31, 32, 33, 47, 48, 49, 63, 64, 65)
    lines = [f'pack p{n}[{n}]' for n in sizes]
    expected_values = []
    for n in sizes:
        values = [i % 15 - 7 for i in range(n)]
        lines.extend(f'p{n}[{i}] = {value}' for i, value in enumerate(values))
        expected_values.extend(values)
    for n in sizes:
        lines.extend(f'print(p{n}[{i}])' for i in range(n))
    source = chr(10).join(lines) + chr(10)
    expected = ''.join(str(value) + chr(10) for value in expected_values)
    assert_ok_pair('pack_length_boundaries', source, expected)

def assert_pack_zero_initialization():
    for n in (1, 7, 8, 17, 32, 33, 65):
        lines = [f'pack p[{n}]']
        lines.extend(f'print(p[{i}])' for i in range(n))
        expected = '0' + chr(10)
        expected *= n
        assert_ok_pair(f'zero_init_{n}', chr(10).join(lines) + chr(10), expected)


def assert_valid_load_sizes():
    # Exercise byte-copy tails (7 and 1), full words, and partial 32-cell blocks.
    for n in (1, 7, 8, 17, 33, 49, 65):
        values = [i % 15 - 7 for i in range(n)]
        size = (n // 32) * 16 + min(n % 32, 16)
        raw = bytearray(size)
        for i, value in enumerate(values):
            raw[(i >> 5) * 16 + (i & 15)] |= (value + 7) << (4 * ((i >> 4) & 1))
        blob = bytes(raw)
        digest = hashlib.sha256(blob).hexdigest()
        lines = [
            f'pack p[{n}]',
            f'load("sonuc/_arena_pack15_payload.bin","{digest}",p)',
            *(f'print(p[{i}])' for i in range(n)),
        ]
        source = chr(10).join(lines) + chr(10)
        expected = ''.join(str(value) + chr(10) for value in values)
        vm, native, comp, *_ = compile_and_run(f'valid_load_size_{n}', source, blob=blob)
        assert comp.returncode == 0, (n, 'compile', comp.returncode, repr(comp.stdout))
        assert vm.returncode == 0 and vm.stdout == expected, (n, 'VM', vm.returncode, repr(vm.stdout))
        assert native.returncode == 0 and native.stdout == expected, (n, 'native', native.returncode, repr(native.stdout))
        print(f'PASS valid load p[{n}]: exact VM/native values; payload {size} bytes')

def assert_reserved_odd_tail_rejected():
    blob = bytearray(17)
    blob[16] = 0x0F  # reserved low nibble is the logical p[32] cell
    digest = hashlib.sha256(blob).hexdigest()
    source = chr(10).join([
        'pack p[33]',
        f'load("sonuc/_arena_pack15_payload.bin","{digest}",p)',
        'print(p[32])',
    ]) + chr(10)
    assert_rejected_pair('reserved_odd_tail', source, 'reserved code 15', 7, blob=bytes(blob))

def main():
    values = list(range(-7, 8))
    lines = ['pack states[32]']
    lines += [f'states[{i}] = {value}' for i, value in enumerate(values)]
    lines += [f'print(states[{i}])' for i in range(len(values))]
    expected = ''.join(f'{value}\n' for value in values)
    assert_ok_pair('all_15_values', '\n'.join(lines) + '\n', expected)

    assert_valid_load_pair()
    assert_native_scalar_aload_rejects_reserved()

    assert_pack_length_boundaries()
    assert_pack_zero_initialization()
    assert_valid_load_sizes()
    assert_rejected_pair('pack_33_upper_index', chr(10).join(['pack p[33]', 'print(p[33])']) + chr(10), 'indeks sinir disi', 2)
    assert_rejected_pair('pack_33_negative_index', chr(10).join(['pack p[33]', 'print(p[0 - 1])']) + chr(10), 'indeks sinir disi', 2)
    assert_reserved_odd_tail_rejected()

    for label, value in (('below_min', -8), ('above_max', 8)):
        src = f'pack p[32]\np[0] = {value}\nprint(p[0])\n'
        assert_rejected_pair(label, src, 'paket degeri -7..+7 olmali', 2)

    for label, index in (('negative_index', '0 - 1'), ('upper_index', '32')):
        src = f'pack p[32]\nprint(p[{index}])\n'
        assert_rejected_pair(label, src, 'indeks sinir disi', 2)

    for label, byte, index in (('reserved_low_nibble', 0x0F, 0),
                               ('reserved_high_nibble', 0xF0, 16)):
        blob = bytes([byte]) + bytes(15)
        digest = hashlib.sha256(blob).hexdigest()
        src = (f'pack p[32]\nload(\"sonuc/_arena_pack15_payload.bin\",'
               f'\"{digest}\",p)\nprint(p[{index}])\n')
        assert_rejected_pair(label, src, 'reserved code 15', 7, blob=blob)

    sys.path.insert(0, str(ROOT))
    import jytron as J
    for label, byte, index in (('VM_low', 0x0F, 0), ('VM_high', 0xF0, 16)):
        vm = J.VM()
        vm.paks['p'] = (bytearray([byte]) + bytearray(15), 32)
        vm.st.append(index)
        try:
            vm.aload('p')
        except ValueError as exc:
            assert 'reserved code 15' in str(exc), (label, str(exc))
        else:
            raise AssertionError(f'{label}: reserved nibble was exposed as {vm.st[-1]}')
        print(f'PASS {label}: direct interpreter read rejects reserved nibble')

    print('PASS pack15: zero-initialized pack cells, all 15 legal values, bounds, and reserved nibble rejection.')

if __name__ == '__main__':
    try:
        main()
    finally:
        for pattern in ('_arena_pack15_*.jy', '_arena_pack15_*'):
            for path in TMP.glob(pattern):
                if path.is_file():
                    path.unlink()
