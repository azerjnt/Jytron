#!/usr/bin/env python3
"""Native Q15 quality evaluation on an evenly spaced internal holdout sample."""
from pathlib import Path
import hashlib, json, os, platform, resource, shutil, subprocess, sys, tempfile, time
from datetime import datetime
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
np_path=ROOT/"sonuc"/"_arena_numpy"
if np_path.is_dir(): sys.path.insert(0,str(np_path))
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","BLIS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","NUMEXPR_NUM_THREADS"): os.environ[k]="1"
try:
    cpus=sorted(os.sched_getaffinity(0)); os.sched_setaffinity(0,{cpus[0]}) if cpus else None; affinity=cpus[0] if cpus else "unavailable"
except (AttributeError,OSError): affinity="unavailable"
import numpy as np
from ortak import veri, bpc as common_bpc
N=int(sys.argv[1]) if len(sys.argv)>1 else 4096
if N<1024: raise SystemExit("use at least 1024 contexts")
def load_npz(name):
    with np.load(ROOT/name,allow_pickle=False) as z: return {k:np.array(z[k],dtype=np.float32,copy=True) for k in ("E","W1","b1","W2","b2","W3","b3")}
def qact(x):
    s=np.max(np.abs(x),axis=1,keepdims=True).astype(np.float32)/np.float32(127.0)
    s=np.where(s==0,np.float32(1.0),s).astype(np.float32)
    return np.clip(np.rint(x/s),-127,127).astype(np.int8),s
def forward(P,tok,quantized):
    x=P["E"][tok].reshape(len(tok),512).astype(np.float32,copy=False)
    if quantized:
        q,s=qact(x); x=q.astype(np.float32)*s
    for layer in (1,2,3):
        z=x@P[f"W{layer}"]+P[f"b{layer}"]
        if layer<3:
            x=np.maximum(z,np.float32(0.0))
            if quantized:
                q,s=qact(x); x=q.astype(np.float32)*s
        else: return z.astype(np.float32,copy=False)
def bpc(logits,y):
    z=np.asarray(logits,dtype=np.float64); m=np.max(z,axis=1)
    return float((m+np.log(np.exp(z-m[:,None]).sum(axis=1))-z[np.arange(len(y)),y]).mean()/np.log(2.0))
def metrics(a,b):
    a=np.asarray(a,dtype=np.float32); b=np.asarray(b,dtype=np.float32); d=a-b
    cos=float(np.sum(a.astype(np.float64)*b.astype(np.float64))/max(float(np.linalg.norm(a)*np.linalg.norm(b)),1e-30))
    ka=np.argpartition(a,-5,axis=1)[:,-5:]; kb=np.argpartition(b,-5,axis=1)[:,-5:]
    overlap=float(np.mean([len(set(x.tolist())&set(y.tolist())) for x,y in zip(ka,kb)]))
    return {"rmse":float(np.sqrt(np.mean(d*d))),"relative_l2":float(np.linalg.norm(d)/max(float(np.linalg.norm(b)),1e-30)),"max_abs":float(np.max(np.abs(d))),"cosine":cos,"top1_agreement":float(np.mean(np.argmax(a,axis=1)==np.argmax(b,axis=1))),"top5_overlap":overlap}
train,hold=veri(); he=np.asarray(hold,dtype=np.uint8)
if len(he)<N+17: raise RuntimeError(f"holdout too short: {len(he)} bytes")
stride=max(1,(len(he)-17)//N)
pos=np.arange(0,len(he)-17,stride,dtype=np.int64)[:N]
if len(pos)!=N or len(np.unique(pos))!=N: raise RuntimeError("sample positions are not unique or complete")
tok=he[pos[:,None]+np.arange(16,dtype=np.int64)].astype(np.int64); targets=he[pos+16].astype(np.int64)
model_q=load_npz("model_q.npz"); model_f=load_npz("model_f.npz")
ref_q=forward(model_q,tok,True); ref_f=forward(model_f,tok,False)
if not np.isfinite(ref_q).all() or not np.isfinite(ref_f).all(): raise RuntimeError("dense reference produced non-finite logits")
manual_f_bpc=bpc(ref_f,targets); common_f_bpc=common_bpc(model_f,he,n=N)
if abs(manual_f_bpc-common_f_bpc)>0.002: raise RuntimeError(f"independent model_f BPC check mismatch: manual={manual_f_bpc}, ortak={common_f_bpc}")
q15=ROOT/"model.q15"; qhash=hashlib.sha256(q15.read_bytes()).hexdigest()
t25=(ROOT/"testler"/"t25.jy").read_text(encoding="utf-8").splitlines()
load_line=next(x.strip() for x in t25 if x.strip().startswith("load("))
if qhash not in load_line: raise RuntimeError("model.q15 hash does not match testler/t25.jy")
lines=["pack w1[262144]","array a1[8192]","pack w2[262144]","array a2[8192]","pack w3[131072]","array a3[4096]","array c1[512]","array c2[512]","array c3[256]","array em[8192]",f"array ctx[{N*16}]","array xf[512]","int8 xo[512]","array sx[1]","array y1[512]","array y2[512]","array y3[256]","array lg[256]",load_line]
for i,v in enumerate(tok.reshape(-1)): lines.append(f"ctx[{i}] = {int(v)}")
lines += ["sample = 0",f"while sample < {N}","  i = 0","  while i < 16","    t = ctx[sample * 16 + i] * 32","    j = 0","    while j < 32","      xf[i * 32 + j] = em[t + j]","      j = j + 1","    end","    i = i + 1","  end","  nicemle4f(xf, sx, xo, 512)","  matvec4s(w1, xo, a1, y1, 512, 512)","  katman4f(y1, c1, sx, xo, 512)","  matvec4s(w2, xo, a2, y2, 512, 512)","  katman4f(y2, c2, sx, xo, 512)","  matvec4s(w3, xo, a3, y3, 256, 512)","  cikti4f(y3, c3, sx, lg, 256)","  i = 0","  while i < 256","    print(lg[i])","    i = i + 1","  end","  sample = sample + 1","end",""]
source="\n".join(lines); source_hash=hashlib.sha256(source.encode()).hexdigest()
tmp=Path(tempfile.mkdtemp(prefix="_arena_native_holdout_",dir=str(ROOT/"sonuc")))
try:
    src=tmp/"heldout.jy"; binary=tmp/"heldout"; raw=tmp/"logits.txt"; src.write_text(source,encoding="utf-8")
    t0=time.perf_counter(); cp=subprocess.run([sys.executable,"jyc2.py",src.relative_to(ROOT).as_posix()],cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=65)
    compile_s=time.perf_counter()-t0
    if cp.returncode or not binary.is_file(): raise RuntimeError("native compile failed: "+(cp.stdout or "")[-2500:])
    r0=resource.getrusage(resource.RUSAGE_CHILDREN); w0=time.perf_counter()
    with raw.open("wb") as out: run=subprocess.run([str(binary)],cwd=ROOT,stdout=out,stderr=subprocess.PIPE,timeout=75)
    wall=time.perf_counter()-w0; r1=resource.getrusage(resource.RUSAGE_CHILDREN); cpu=(r1.ru_utime-r0.ru_utime)+(r1.ru_stime-r0.ru_stime)
    if run.returncode: raise RuntimeError("native Q15 run failed: "+run.stderr.decode("utf-8","replace")[-2500:])
    with raw.open("r",encoding="ascii") as f: vals=np.fromiter((int(s) for s in f),dtype=np.int64,count=N*256)
    if vals.size!=N*256: raise RuntimeError(f"native output count mismatch: expected {N*256}, got {vals.size}")
    native=vals.astype(np.int32).view("<f4").reshape(N,256).copy()
    if not np.isfinite(native).all(): raise RuntimeError("native Q15 produced NaN or infinity")
    nb, qb, fb=bpc(native,targets),bpc(ref_q,targets),bpc(ref_f,targets)
    report={"time_local":datetime.now().astimezone().isoformat(),"case":"native_q15_stratified_internal_python_stdlib_holdout","sample_contexts":N,"sample_positions_unique":True,"sampling":"fixed deterministic stride across holdout, context length 16, next-byte target","sample_stride_bytes":stride,"holdout_bytes":int(len(he)),"holdout_sha256":hashlib.sha256(he.tobytes()).hexdigest(),"train_bytes":int(len(train)),"native_q15_sha256":qhash,"model_q_sha256":hashlib.sha256((ROOT/"model_q.npz").read_bytes()).hexdigest(),"model_f_sha256":hashlib.sha256((ROOT/"model_f.npz").read_bytes()).hexdigest(),"native_compiler_sha256":hashlib.sha256((ROOT/"jyc2.py").read_bytes()).hexdigest(),"generated_jy_sha256":source_hash,"python":sys.version.split()[0],"numpy":np.__version__,"machine":platform.machine(),"cpu_affinity":affinity,"native_compile_seconds":compile_s,"native_run_wall_seconds_including_logit_emission":wall,"native_run_cpu_seconds_including_logit_emission":cpu,"native_q15_bpc":nb,"model_q_dense_fp32_int8_activation_bpc":qb,"model_f_dense_fp32_bpc":fb,"model_f_ortak_bpc":common_f_bpc,"model_f_manual_vs_ortak_delta_bpc":manual_f_bpc-common_f_bpc,"native_q15_delta_bpc_vs_model_q_int8_path":nb-qb,"native_q15_delta_bpc_vs_model_f":nb-fb,"native_vs_model_q_dense_int8_logits":metrics(native,ref_q),"native_vs_model_f_logits":metrics(native,ref_f),"quality_scope":"byte-level next-token internal Python standard-library holdout only; stratified sample, not natural-language/rendering or product-quality evidence; no zero-loss claim"}
    (ROOT/"sonuc"/"holdout_native_report.json").write_text(json.dumps(report,indent=2,sort_keys=True)+"\n",encoding="utf-8")
    print(f"native Q15 heldout: {N} unique stratified contexts / {len(he)} heldout bytes")
    print(f"sampled BPC: native={nb:.6f}; dense model_q+int8 act={qb:.6f}; model_f={fb:.6f}; ortak model_f check={common_f_bpc:.6f}")
    print(f"delta BPC: native-model_q_int8={nb-qb:+.6f}; native-model_f={nb-fb:+.6f}")
    print("native vs model_q int8 logits: "+str(report["native_vs_model_q_dense_int8_logits"]))
    print("native vs model_f logits: "+str(report["native_vs_model_f_logits"]))
    print(f"compile={compile_s:.2f}s; native CPU={cpu:.2f}s wall={wall:.2f}s including textual logit output")
    print(f"holdout sha256={report['holdout_sha256']}; model.q15 sha256={qhash}")
finally: shutil.rmtree(tmp,ignore_errors=True)
