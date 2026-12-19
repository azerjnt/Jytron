#!/usr/bin/env python3
"""Build and verify a single-ELF Jytron greedy-byte loop against a NumPy Q15 reference."""
from pathlib import Path
import hashlib, json, os, shutil, subprocess, sys

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'sonuc'
LOGDIR=OUT/'b_regression_logs'
LOGDIR.mkdir(parents=True,exist_ok=True)
NPDIR=OUT/'_arena_numpy'
if NPDIR.is_dir(): sys.path.insert(0,str(NPDIR))
import numpy as np
import jytron as J

STEPS=16
TMP=OUT/'_kt28_native_build'
JY_OUT=ROOT/'kt28.jy'
ELF_OUT=ROOT/'kt28.elf'
MANIFEST=OUT/'kt28_build.json'
EXPECTED_HEX=OUT/'kt28_expected.hex'
LOGFILE=LOGDIR/'kt28.log'
records=[]
def emit(s):
    print(s)
    records.append(str(s))
def sha(data):
    return hashlib.sha256(data).hexdigest()
def file_sha(path):
    return sha(path.read_bytes())
def compiler_fingerprint():
    h=hashlib.sha256()
    for name in ('jytron.py','jyc2.py','jyyk.py','jyc.py','jyasm.py','jyrun.py'):
        p=ROOT/name
        if not p.is_file(): raise FileNotFoundError(p)
        h.update(name.encode()+b'\0'+p.read_bytes())
    return h.hexdigest()
def copy_toolchain(dst):
    for p in ROOT.iterdir():
        if p.is_file() and (p.suffix=='.py' or p.name=='jy'):
            shutil.copy2(p,dst/p.name)
    for name in ('model.q15','model.sha256'):
        shutil.copy2(ROOT/name,dst/name)
def model_reference(data):
    f32=np.float32
    tb=np.asarray(J.TABLO[:16],dtype=np.int64)
    raw=np.frombuffer(data,dtype=np.uint8)
    def weights(byte_offset,scale_offset,rows,cols):
        i=np.arange(rows*cols)
        by=raw[byte_offset+(i>>5)*16+(i&15)]
        q=(by>>(((i>>4)&1)*4).astype(np.uint8))&15
        w=tb[q].reshape(rows,cols).astype(f32)
        n=rows*(cols//32)
        u=np.frombuffer(data,dtype='<u4',count=n,offset=scale_offset)&0xFFFF
        sc=u.astype(np.uint16).view(np.float16).astype(f32).reshape(rows,cols//32)
        return w,sc
    W1=weights(0,131072,512,512)
    W2=weights(163840,294912,512,512)
    W3=weights(327680,393216,256,512)
    b1=np.frombuffer(data,dtype='<f4',count=512,offset=409600)
    b2=np.frombuffer(data,dtype='<f4',count=512,offset=411648)
    b3=np.frombuffer(data,dtype='<f4',count=256,offset=413696)
    E=np.frombuffer(data,dtype='<f4',count=8192,offset=414720).reshape(256,32)
    def layer(x,wp):
        W,sc=wp
        sx=f32(np.abs(x).max())/f32(127)
        if sx==0: sx=f32(1)
        xq=np.clip(np.rint(x/sx),-127,127).astype(f32)
        y=np.zeros(W.shape[0],dtype=f32)
        for b in range(W.shape[1]//32):
            lo=32*b
            y+=(W[:,lo:lo+32]@xq[lo:lo+32])*sc[:,b]
        return np.rint(y)*(sx/f32(127))
    def logits(ctx):
        x=E[np.asarray(ctx,dtype=np.int64)].reshape(512).astype(f32)
        a1=np.maximum(layer(x,W1)+b1,f32(0))
        a2=np.maximum(layer(a1,W2)+b2,f32(0))
        return (layer(a2,W3)+b3).astype(f32)
    return logits

def jy_program(context,model_hash):
    lines=[
        'pack w1[262144]','array a1[8192]','pack w2[262144]','array a2[8192]',
        'pack w3[131072]','array a3[4096]','array c1[512]','array c2[512]',
        'array c3[256]','array em[8192]','array ctx[16]','array xf[512]',
        'int8 xo[512]','array sx[1]','array y1[512]','array y2[512]',
        'array y3[256]','array lg[256]',
        f'load("model.q15", "{model_hash}", w1, a1, w2, a2, w3, a3, c1, c2, c3, em)',
    ]
    lines += [f'ctx[{i}] = {int(v)}' for i,v in enumerate(context)]
    lines += [
        'step = 0',f'while step < {STEPS}',
        '  i = 0','  while i < 16','    t = ctx[i] * 32','    j = 0',
        '    while j < 32','      xf[i * 32 + j] = em[t + j]',
        '      j = j + 1','    end','    i = i + 1','  end',
        '  nicemle4f(xf, sx, xo, 512)',
        '  matvec4s(w1, xo, a1, y1, 512, 512)',
        '  katman4f(y1, c1, sx, xo, 512)',
        '  matvec4s(w2, xo, a2, y2, 512, 512)',
        '  katman4f(y2, c2, sx, xo, 512)',
        '  matvec4s(w3, xo, a3, y3, 256, 512)',
        '  cikti4f(y3, c3, sx, lg, 256)',
        '  best = 0','  best_key = 0 - 1','  i = 0','  while i < 256',
        '    bits = lg[i]','    if bits < 0','      key = 0 - bits','    else',
        '      key = bits + 2147483648','    end','    if key > best_key',
        '      best_key = key','      best = i','    end','    i = i + 1','  end',
        '  putb(best)','  i = 0','  while i < 15','    ctx[i] = ctx[i + 1]',
        '    i = i + 1','  end','  ctx[15] = best','  step = step + 1','end',
    ]
    return '\n'.join(lines)+'\n'

if TMP.exists():
    raise SystemExit(f'refusing unexpected build workspace: {TMP}')
TMP.mkdir(parents=True)
passed=False
try:
    copy_toolchain(TMP)
    env=dict(os.environ)
    if NPDIR.is_dir(): env['PYTHONPATH']=str(NPDIR)+os.pathsep+env.get('PYTHONPATH','')
    fn_src=TMP/'fn_probe.jy'
    fn_src.write_text('fn add(a, b)\n  return a + b\nend\nprint(add(19, 23))\n',encoding='utf-8')
    fn_vm=subprocess.run([sys.executable,'jytron.py','fn_probe.jy'],cwd=TMP,env=env,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=120,check=False)
    fn_comp=subprocess.run([sys.executable,'jyc2.py','fn_probe.jy'],cwd=TMP,env=env,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=120,check=False)
    fn_ok=False
    if fn_comp.returncode==0 and (TMP/'fn_probe').is_file():
        fn_native=subprocess.run([str(TMP/'fn_probe')],cwd=TMP,env=env,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=120,check=False)
        fn_ok=fn_vm.returncode==0 and fn_vm.stdout=='42\n' and fn_native.returncode==0 and fn_native.stdout=='42\n'
        emit(f'native fn probe: {"ESIT" if fn_ok else "NOT WORKING"}; VM={fn_vm.returncode}/{fn_vm.stdout!r}, native={fn_native.returncode}/{fn_native.stdout!r}')
    else:
        emit(f'native fn probe: NOT SUPPORTED for parameters; compile exit={fn_comp.returncode}; diagnostic={fn_comp.stdout.strip()!r}; VM={fn_vm.returncode}/{fn_vm.stdout!r}')

    model_path=ROOT/'model.q15'
    model_data=model_path.read_bytes()
    model_hash=(ROOT/'model.sha256').read_text(encoding='utf-8').split()[0]
    if sha(model_data)!=model_hash: raise ValueError('model.q15 SHA-256 does not match model.sha256')
    context_bytes=(ROOT/'jytron.py').read_bytes()[2000:2016]
    if len(context_bytes)!=16: raise ValueError(f'fixed context has {len(context_bytes)} bytes, expected 16')
    context=list(context_bytes)
    source=jy_program(context,model_hash)
    src_hash=sha(source.encode())
    tool_hash=compiler_fingerprint()
    artifacts=(JY_OUT,ELF_OUT,MANIFEST)
    any_artifact=any(p.exists() for p in artifacts)
    if any_artifact:
        if not all(p.is_file() for p in artifacts):
            raise FileExistsError('partial kt28 source/ELF/manifest exists; refusing to overwrite')
        manifest=json.loads(MANIFEST.read_text(encoding='utf-8'))
        expected={'source_sha256':src_hash,'compiler_sha256':tool_hash,'model_sha256':model_hash,'binary_sha256':file_sha(ELF_OUT)}
        if JY_OUT.read_text(encoding='utf-8')!=source or any(manifest.get(k)!=v for k,v in expected.items()):
            raise FileExistsError('existing kt28 artifact does not match source/toolchain/model; refusing to overwrite')
        exe=ELF_OUT
        run_cwd=ROOT
        emit('reusing verified kt28.jy/kt28.elf build (hash manifest matches)')
    else:
        src=TMP/'kt28.jy'
        exe=TMP/'kt28.elf'
        src.write_text(source,encoding='utf-8')
        comp=subprocess.run([sys.executable,'jyrun.py','kt28.jy','kt28.elf'],cwd=TMP,env=env,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=300,check=False)
        if comp.returncode!=0 or not exe.is_file():
            raise RuntimeError(f'Jytron compile failed ({comp.returncode}): {comp.stdout[-3000:]}')
        run_cwd=TMP
        emit(f'compiled one native ELF: {exe.name} ({exe.stat().st_size} bytes)')

    native=subprocess.run([str(exe)],cwd=run_cwd,env=env,stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=180,check=False)
    ref_logits=model_reference(model_data)
    ctx=np.asarray(context,dtype=np.int64)
    expected_tokens=[]
    key_agree=True
    for _ in range(STEPS):
        logits=ref_logits(ctx)
        if not np.isfinite(logits).all(): raise ValueError('NumPy reference produced a non-finite logit')
        bits=logits.view(np.int32).astype(np.int64)
        keys=np.where(bits<0,-bits,bits+(1<<31))
        token=int(np.argmax(keys))
        if token!=int(np.argmax(logits)): key_agree=False
        expected_tokens.append(token)
        ctx[:-1]=ctx[1:]
        ctx[-1]=token
    expected=bytes(expected_tokens)
    first=next((i for i,(a,b) in enumerate(zip(native.stdout,expected)) if a!=b),None)
    ok=(native.returncode==0 and len(native.stdout)==STEPS and native.stdout==expected and key_agree)
    emit('fixed 16-byte context: '+str(context))
    emit('signed-logit key vs NumPy float argmax: '+('ESIT' if key_agree else 'FARK'))
    if native.stderr: emit('native stderr: '+native.stderr.decode('utf-8','replace')[-1000:])
    if first is None and len(native.stdout)==len(expected):
        emit(f'first divergence: none across {STEPS} generated bytes')
    else:
        emit(f'first divergence: {first}; native={native.stdout.hex()} NumPy={expected.hex()}')
    emit('single-ELF greedy bytes vs NumPy Q15 reference: '+('ESIT' if ok else 'FARK'))
    emit('native bytes hex: '+native.stdout.hex())
    emit('NumPy bytes hex:  '+expected.hex())
    if not ok: raise RuntimeError(f'greedy parity failed; native exit={native.returncode}, bytes={len(native.stdout)}, divergence={first}, signed_key_agree={key_agree}')

    if not any_artifact:
        shutil.copy2(TMP/'kt28.jy',JY_OUT)
        shutil.copy2(TMP/'kt28.elf',ELF_OUT)
        manifest={'source_sha256':src_hash,'compiler_sha256':tool_hash,'model_sha256':model_hash,'binary_sha256':file_sha(ELF_OUT),'context_source':'jytron.py bytes[2000:2016]','steps':STEPS}
        MANIFEST.write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
        emit('saved deliverables: kt28.jy, kt28.elf, sonuc/kt28_build.json')
    EXPECTED_HEX.write_text(expected.hex()+'\n',encoding='ascii')
    passed=True
finally:
    (LOGDIR/'kt28.log').write_text('\n'.join(records)+'\n',encoding='utf-8')
    if passed:
        shutil.rmtree(TMP,ignore_errors=True)
        print('temporary fn probe/build files cleaned; expected hex and build artifacts retained')
    else:
        print('kept temporary build workspace for diagnosis:',TMP)
if not passed: raise SystemExit(1)
