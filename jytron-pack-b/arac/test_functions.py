#!/usr/bin/env python3
import shutil, subprocess, sys, tempfile
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
TMP = ROOT / "sonuc"
TMP.mkdir(parents=True, exist_ok=True)
WORK = Path(tempfile.mkdtemp(prefix="_arena_functions_", dir=TMP))
def run(argv):
    return subprocess.run(argv, cwd=ROOT, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=40, check=False)
def require(ok, msg):
    if not ok:
        raise AssertionError(msg)
def main():
    cases = {
        "builtin_shadow": ("fn topla(a, b)\n  return 99\nend\nprint(topla(1, 2))\n", "built-in function name is reserved"),
        "duplicate_parameter": ("fn bad(x, x)\n  return x\nend\nprint(bad(1, 1))\n", "duplicate function parameter"),
        "local_uninitialized": ("fn bad()\n  return local_value\n  local_value = 1\nend\nprint(bad())\n", "local 'local_value' may be read before assignment"),
        "unknown_call": ("print(not_defined(1))\n", "native fn 'not_defined' not found"),
    }
    for name, (source, diagnostic) in cases.items():
        path = WORK / (name + ".jy")
        path.write_text(source, encoding="utf-8")
        vm = run([sys.executable, "jytron.py", str(path.relative_to(ROOT))])
        native = run([sys.executable, "jyc2.py", str(path.relative_to(ROOT))])
        require(vm.returncode != 0, name + ": VM accepted invalid source")
        require(native.returncode != 0, name + ": native compiler accepted invalid source")
        require(diagnostic in native.stdout, name + ": missing native diagnostic: " + native.stdout[-1000:])
        require(not path.with_suffix("").exists(), name + ": failed compilation left executable")
        print("PASS " + name + ": VM and native path reject; native diagnostic is explicit")
    path = WORK / "nine_arguments.jy"
    path.write_text("fn nine(a,b,c,d,e,f,g,h,i)\n return a+b+c+d+e+f+g+h+i\nend\nprint(nine(1,2,3,4,5,6,7,8,9))\n", encoding="utf-8")
    vm = run([sys.executable, "jytron.py", str(path.relative_to(ROOT))])
    require(vm.returncode == 0 and vm.stdout == "45\n", "VM should execute the 9-argument function: " + repr(vm.stdout))
    native = run([sys.executable, "jyc2.py", str(path.relative_to(ROOT))])
    require(native.returncode != 0 and "native ABI supports at most 8 parameters" in native.stdout,
            "native compiler must clearly reject >8 arguments: " + native.stdout[-1000:])
    require(not path.with_suffix("").exists(), "rejected >8-argument function left executable")
    print("PASS nine_arguments: VM executes; native compiler clearly reports its 8-parameter limit")
try:
    main()
finally:
    shutil.rmtree(WORK, ignore_errors=True)
