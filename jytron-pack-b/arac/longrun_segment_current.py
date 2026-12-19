#!/usr/bin/env python3
"""One bounded segment of Jytron's cross-workload endurance/quality suite."""
from pathlib import Path
import argparse, hashlib, json, os, platform, resource, shutil, statistics, subprocess, sys, tempfile, time
from datetime import datetime, timezone

ROOT=Path(__file__).resolve().parents[1]
np_path=ROOT/"sonuc"/"_arena_numpy"
if np_path.is_dir(): sys.path.insert(0,str(np_path))
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","BLIS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","NUMEXPR_NUM_THREADS"): os.environ[k]="1"
try:
    cpus=sorted(os.sched_getaffinity(0))
    if cpus: os.sched_setaffinity(0,{cpus[0]}); affinity=cpus[0]
    else: affinity="unavailable"
except (AttributeError,OSError): affinity="unavailable"
import numpy as np

REPS=100
RENDER_EXPECTED=3148553*REPS
MATMUL_EXPECTED=-137061888*REPS
RENDER_JY='''total = 0
rep = 0
while rep < 100
  sum = 0
  y = 0
  while y < 64
    x = 0
    while x < 64
      dx = x - 32
      dy = y - 32
      if dx * dx + dy * dy < 484
        sum = sum + (y * 64 + x + 1)
      end
      x = x + 1
    end
    y = y + 1
  end
  total = total + sum
  rep = rep + 1
end
print(total)
'''
MATMUL_JY='''array a[256]
array b[256]
r = 0
while r < 16
  k = 0
  while k < 16
    a[r * 16 + k] = r * 3 - k * 2 + 1
    b[r * 16 + k] = r - k * 3 + 2
    k = k + 1
  end
  r = r + 1
end
total = 0
rep = 0
while rep < 100
  check = 0
  r = 0
  while r < 16
    c = 0
    while c < 16
      acc = 0
      k = 0
      while k < 16
        acc = acc + a[r * 16 + k] * b[k * 16 + c]
        k = k + 1
      end
      check = check + acc * (r * 16 + c + 1)
      c = c + 1
    end
    r = r + 1
  end
  total = total + check
  rep = rep + 1
end
print(total)
'''
C_RENDER=r'''#include <stdio.h>
int main(void){ long long total=0; for(int rep=0;rep<100;rep++){ long long s=0; for(int y=0;y<64;y++){ int dy=y-32; for(int x=0;x<64;x++){ int dx=x-32; if(dx*dx+dy*dy<484) s+=(long long)y*64+x+1; } } total+=s; } printf("%lld\n",total); return 0; }
'''
C_MATMUL=r'''#include <stdio.h>
int main(void){ long long a[256],b[256],total=0; for(int r=0;r<16;r++) for(int k=0;k<16;k++){ a[r*16+k]=r*3-k*2+1; b[r*16+k]=r-k*3+2; } for(int rep=0;rep<100;rep++){ long long check=0; for(int r=0;r<16;r++) for(int c=0;c<16;c++){ long long acc=0; for(int k=0;k<16;k++) acc+=a[r*16+k]*b[k*16+c]; check+=acc*(r*16+c+1); } total+=check; } printf("%lld\n",total); return 0; }
'''

def child(binary, timeout=10):
    r0=resource.getrusage(resource.RUSAGE_CHILDREN); w0=time.perf_counter()
    p=subprocess.run([str(binary)],cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=timeout)
    wall=time.perf_counter()-w0; r1=resource.getrusage(resource.RUSAGE_CHILDREN)
    cpu=(r1.ru_utime-r0.ru_utime)+(r1.ru_stime-r0.ru_stime)
    if p.returncode: raise RuntimeError(f"{binary.name} exit {p.returncode}: {p.stdout[:1200]!r}")
    return p.stdout.decode("utf-8","replace").strip(),cpu,wall

def compile_jy(tmp,name,source):
    path=tmp/(name+".jy"); path.write_text(source,encoding="utf-8")
    p=subprocess.run([sys.executable,"jyc2.py",path.relative_to(ROOT).as_posix()],cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=35)
    binary=path.with_suffix("")
    if p.returncode or not binary.is_file(): raise RuntimeError(f"{name} compile failed: {(p.stdout or '')[-1800:]}")
    return binary

def compile_c(tmp,cc,name,source):
    src=tmp/(name+".c"); binary=tmp/(name+"_c"); src.write_text(source,encoding="utf-8")
    p=subprocess.run([cc,"-O3","-std=c11",str(src),"-o",str(binary)],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=20)
    if p.returncode or not binary.is_file(): return None,(p.stdout or "")[-1200:]
    return binary,""

def summarize(values):
    if not values: return None
    return {"median_cpu_ms_per_invocation":statistics.median(x[0] for x in values)*1000,
            "median_wall_ms_per_invocation":statistics.median(x[1] for x in values)*1000,
            "samples":len(values)}

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("segment",help="unique id such as preflight or 001")
    ap.add_argument("--duration",type=float,default=95.0)
    ap.add_argument("--cooldown",type=float,default=0.35)
    args=ap.parse_args()
    if not args.segment.replace("_","").isalnum() or args.duration<=0 or args.duration>108: raise SystemExit("invalid segment/duration")
    overall0=time.monotonic(); start_iso=datetime.now(timezone.utc).isoformat()
    self0=time.process_time(); child0=resource.getrusage(resource.RUSAGE_CHILDREN)
    report_dir=ROOT/"sonuc"/"longrun_current_20261217"; report_dir.mkdir(parents=True,exist_ok=True)
    report_path=report_dir/("segment_"+args.segment+".json")
    if report_path.exists(): raise SystemExit(f"refusing to overwrite existing segment report: {report_path.name}")
    tmp=Path(tempfile.mkdtemp(prefix="_arena_segment_"+args.segment+"_",dir=str(ROOT/"sonuc")))
    try:
        binaries={"render_jy":compile_jy(tmp,"render",RENDER_JY),"matmul_jy":compile_jy(tmp,"matmul",MATMUL_JY),"t25_jy":compile_jy(tmp,"t25",(ROOT/"testler"/"t25.jy").read_text(encoding="utf-8"))}
        cc=shutil.which("cc") or shutil.which("clang") or shutil.which("gcc")
        c_note="no C compiler found in trusted-run PATH"
        if cc:
            binaries["render_c"],e1=compile_c(tmp,cc,"render",C_RENDER)
            binaries["matmul_c"],e2=compile_c(tmp,cc,"matmul",C_MATMUL)
            if binaries["render_c"] and binaries["matmul_c"]: c_note=cc+" -O3 -std=c11"
            else:
                binaries.pop("render_c",None); binaries.pop("matmul_c",None); c_note="C compile unavailable: "+(e1 or e2)
        xs=np.arange(64,dtype=np.int64); yy,xx=np.meshgrid(xs,xs,indexing="ij")
        dx=xx-32; dy=yy-32; weights=yy*64+xx+1
        A=np.fromfunction(lambda r,k:r*3-k*2+1,(16,16),dtype=np.int64).astype(np.int64)
        B=np.fromfunction(lambda k,c:k-c*3+2,(16,16),dtype=np.int64).astype(np.int64)
        mw=np.arange(1,257,dtype=np.int64).reshape(16,16)
        def ref_render():
            total=0
            for _ in range(REPS): total+=int(np.sum(weights*((dx*dx+dy*dy)<484),dtype=np.int64))
            return total
        def ref_matmul():
            total=0
            for _ in range(REPS): total+=int(np.sum((A@B)*mw,dtype=np.int64))
            return total
        if ref_render()!=RENDER_EXPECTED or ref_matmul()!=MATMUL_EXPECTED: raise RuntimeError("NumPy reference checksum self-check failed")
        # Validate the full pixel map and exact numerical fixture before timing.
        full_map=ROOT/"testler"/"raster_mask.beklenen"
        full_src=ROOT/"testler"/"raster_mask.jy"
        if not full_map.is_file() or not full_src.is_file(): raise RuntimeError("exact raster fixture missing")
        full_bin=compile_jy(tmp,"raster_full",full_src.read_text(encoding="utf-8"))
        full_out,_,_=child(full_bin)
        if full_out.splitlines()!=full_map.read_text(encoding="utf-8").splitlines(): raise RuntimeError("full 64x64 Jytron raster differs from exact reference")
        expected_t25_path=ROOT/"testler"/"t25.beklenen"
        expected_t25=expected_t25_path.read_text(encoding="utf-8").strip() if expected_t25_path.is_file() else None
        baseline_t25_hash=None
        samples={k:[] for k in ("render_jy","matmul_jy","render_c","matmul_c","render_numpy","matmul_numpy","t25_jy")}
        cycles=0
        while time.monotonic()-overall0 < args.duration:
            order=("jy","numpy","c") if cycles%2==0 else ("numpy","c","jy")
            for engine in order:
                if engine=="jy":
                    for key,expected,label in (("render_jy",str(RENDER_EXPECTED),"render"),("matmul_jy",str(MATMUL_EXPECTED),"matmul")):
                        out,cpu,wall=child(binaries[key])
                        if out!=expected: raise RuntimeError(f"Jytron {label} checksum mismatch: {out!r} != {expected}")
                        samples[key].append((cpu,wall))
                    out,cpu,wall=child(binaries["t25_jy"])
                    digest=hashlib.sha256(out.encode()).hexdigest()
                    if expected_t25 is not None and out!=expected_t25: raise RuntimeError("native t25 differs from testler/t25.beklenen")
                    if baseline_t25_hash is None: baseline_t25_hash=digest
                    elif digest!=baseline_t25_hash: raise RuntimeError("native t25 output changed within endurance segment")
                    samples["t25_jy"].append((cpu,wall))
                elif engine=="numpy":
                    for key,fn,expected in (("render_numpy",ref_render,RENDER_EXPECTED),("matmul_numpy",ref_matmul,MATMUL_EXPECTED)):
                        c0=time.process_time(); w0=time.perf_counter(); out=fn(); cpu=time.process_time()-c0; wall=time.perf_counter()-w0
                        if out!=expected: raise RuntimeError(f"NumPy {key} checksum mismatch")
                        samples[key].append((cpu,wall))
                elif engine=="c" and "render_c" in binaries:
                    for key,expected in (("render_c",str(RENDER_EXPECTED)),("matmul_c",str(MATMUL_EXPECTED))):
                        out,cpu,wall=child(binaries[key])
                        if out!=expected: raise RuntimeError(f"C {key} checksum mismatch: {out!r} != {expected}")
                        samples[key].append((cpu,wall))
            cycles+=1
            if args.cooldown: time.sleep(args.cooldown)
        if cycles<1: raise RuntimeError("no workload cycles completed")
        elapsed=time.monotonic()-overall0; end_iso=datetime.now(timezone.utc).isoformat()
        self_cpu=time.process_time()-self0; child1=resource.getrusage(resource.RUSAGE_CHILDREN)
        children_cpu=(child1.ru_utime-child0.ru_utime)+(child1.ru_stime-child0.ru_stime)
        source_hashes={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in ("jytron.py","jyc2.py","jyyk.py","testler/raster_mask.jy","testler/numeric_matmul16.jy","testler/t25.jy","model.q15")}
        timings={k:summarize(v) for k,v in samples.items() if v}
        ratios={}
        for task in ("render","matmul"):
            jy=timings.get(task+"_jy"); nu=timings.get(task+"_numpy"); c=timings.get(task+"_c")
            if jy and nu: ratios[task+"_numpy_cpu_over_jytron"]=nu["median_cpu_ms_per_invocation"]/jy["median_cpu_ms_per_invocation"]
            if jy and c: ratios[task+"_C_cpu_over_jytron"]=c["median_cpu_ms_per_invocation"]/jy["median_cpu_ms_per_invocation"]
        report={"segment":args.segment,"started_utc":start_iso,"finished_utc":end_iso,"elapsed_wall_seconds":elapsed,"target_wall_seconds":args.duration,"parent_cpu_seconds":self_cpu,"child_cpu_seconds":children_cpu,"total_cpu_seconds":self_cpu+children_cpu,"cycles":cycles,"cooldown_seconds_per_cycle":args.cooldown,"engine":"Jytron AArch64 native vs single-thread NumPy reference and optional -O3 same-algorithm C; all workloads exact checksums; full raster exact pixel-map comparison","c_compiler":c_note,"python":sys.version.split()[0],"numpy":np.__version__,"machine":platform.machine(),"cpu_affinity":affinity,"source_sha256":source_hashes,"segment_script_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),"generated_benchmark_sources_sha256":{"render_jy":hashlib.sha256(RENDER_JY.encode()).hexdigest(),"matmul_jy":hashlib.sha256(MATMUL_JY.encode()).hexdigest()},"timings":timings,"cpu_time_ratios":ratios,"t25_native_output_sha256":baseline_t25_hash,"quality_gates":{"64x64_circle_pixels":"exact full text map compared to precomputed reference every segment; checksum exact each cycle","16x16_integer_matmul":"exact int64 checksum vs independently computed NumPy/C reference each cycle","t25_q15":"native output exact against fixture if present, otherwise stable output SHA within segment"},"notes":"Per-process timings include process startup and output; NumPy timings are in-process kernel times. Ratios are diagnostic per 100-work-unit invocation, not a universal 20x claim. Energy is not measured."}
        tmpout=report_path.with_suffix(".tmp"); tmpout.write_text(json.dumps(report,indent=2,sort_keys=True)+"\n",encoding="utf-8"); os.replace(tmpout,report_path)
        print(f"segment={args.segment} elapsed={elapsed:.3f}s cycles={cycles} CPU={self_cpu+children_cpu:.3f}s affinity={affinity}")
        print(f"C baseline: {c_note}")
        print("timings ms/invocation (render/matmul = 100 work units; t25 = one pass): "+json.dumps(timings,sort_keys=True))
        print("CPU ratios reference/Jytron: "+json.dumps(ratios,sort_keys=True))
        print(f"exact checks PASS: full 64x64 mask; render checksum={RENDER_EXPECTED}; 16x16 matmul checksum={MATMUL_EXPECTED}; native t25 stable")
        print(f"report: {report_path.relative_to(ROOT)}")
    finally:
        shutil.rmtree(tmp,ignore_errors=True)

if __name__=="__main__": main()
