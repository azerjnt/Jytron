
#!/usr/bin/env python3
"""PACK boundary/load parity: six data cases and native exit-2 bounds guard."""
import hashlib
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "sonuc"
NL = chr(10)

def run(argv):
    return subprocess.run(argv, cwd=ROOT, text=True, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, timeout=90, check=False)

def packed(values):
    raw = bytearray((len(values)//32)*16 + min(len(values)%32,16))
    for i, value in enumerate(values):
        if not -7 <= value <= 7:
            raise ValueError("test data outside -7..+7")
        raw[(i>>5)*16+(i&15)] |= (value+7) << (4*((i>>4)&1))
    return bytes(raw)

def case(name, n, values, use_load=False):
    with tempfile.TemporaryDirectory(prefix="_kt28_pack_", dir=OUT) as tmp:
        d = Path(tmp)
        rel = Path("sonuc") / d.name
        source = rel / (name + ".jy")
        exe = (ROOT / source).with_suffix("")
        lines = [f"pack p[{n}]"]
        if use_load:
            data = packed(values)
            (d / "payload.bin").write_bytes(data)
            digest = hashlib.sha256(data).hexdigest()
            payload_path = (rel / "payload.bin").as_posix()
            lines.append(f'load("{payload_path}","{digest}",p)')
        else:
            lines.extend(f"p[{i}] = {v}" for i, v in enumerate(values))
        lines.extend(f"print(p[{i}])" for i in range(n))
        (ROOT / source).write_text(NL.join(lines)+NL, encoding="utf-8")
        c = run([sys.executable, "jyc2.py", source.as_posix()])
        if c.returncode or not exe.is_file():
            raise AssertionError(name+" compile: "+c.stdout[-1500:])
        vm = run([sys.executable, "jytron.py", source.as_posix()])
        native = run([str(exe)])
        expected = NL.join(str(v) for v in values)+NL
        if (vm.returncode, vm.stdout) != (0, expected):
            raise AssertionError((name, "VM", vm.returncode, repr(vm.stdout[-500:])))
        if (native.returncode, native.stdout) != (0, expected):
            raise AssertionError((name, "native", native.returncode, repr(native.stdout[-500:])))
        print("ESIT "+name+(" load-tail" if use_load else " allocate/store"))

def out_of_bounds():
    with tempfile.TemporaryDirectory(prefix="_kt28_pack_oob_", dir=OUT) as tmp:
        rel = Path("sonuc") / Path(tmp).name / "oob.jy"
        exe = (ROOT / rel).with_suffix("")
        (ROOT / rel).write_text(NL.join(["pack p[1]", "print(p[1])"])+NL, encoding="utf-8")
        c = run([sys.executable, "jyc2.py", rel.as_posix()])
        if c.returncode or not exe.is_file():
            raise AssertionError("oob compile: "+c.stdout[-1500:])
        vm = run([sys.executable, "jytron.py", rel.as_posix()])
        native = run([str(exe)])
        if vm.returncode != 1 or "indeks sinir disi" not in vm.stdout:
            raise AssertionError(("oob VM", vm.returncode, vm.stdout))
        if native.returncode != 2 or native.stdout:
            raise AssertionError(("oob native", native.returncode, native.stdout))
        print("ESIT out_of_bounds: VM exit 1; native exit 2")

if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    case("alloc_1",1,[-7])
    case("alloc_7",7,[-7,-5,-1,0,3,6,7])
    case("alloc_32",32,[i%15-7 for i in range(32)])
    case("alloc_33",33,[i%15-7 for i in range(33)])
    case("load_tail_33",33,[i%15-7 for i in range(33)],True)
    case("load_tail_65",65,[i%15-7 for i in range(65)],True)
    out_of_bounds()
    print("ESIT KT28_PACK: six parity cases; native bounds guard exit 2")
