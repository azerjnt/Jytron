import base64, concurrent.futures, gzip, json, os, shutil, subprocess, tarfile, time, urllib.request
from pathlib import Path
ENV = dict(l.split('=', 1) for l in Path('/home/bridgeuser/video-2d/.env').read_text().splitlines() if '=' in l and not l.strip().startswith('#'))
KEY = ENV['PROXYAPI_KEY'].strip().strip('"').strip("'")
FF = next((p for p in ['/home/bridgeuser/video-2d/tools/ffmpeg/ffmpeg', shutil.which('ffmpeg') or ''] if p and os.path.isfile(p)), 'ffmpeg')
OUT = Path('/home/bridgeuser/video-2d/yt04_geri_ge_vo')
if OUT.exists():
    shutil.rmtree(OUT)
OUT.mkdir(parents=True, exist_ok=True)
URI = "https://www.googleapis.com/upload/drive/v3/files?uploadType=resumable&supportsAllDrives=True&upload_id=AEM5jnHmbXyMTW_vkOI1pvncpo8V2SuuRZOFuggIkHF3AvvKKtQzi8hm3l0JStXemiOBdMzHznpZI3NfSrc9JXyzanHJWjicWCYFmXBBSP34peo&session_crd=AHSoBRWDuXs2BlkprGpmBUxrBV4h2cdwM6tBxCYBhpe6L7XneatCkLoA12snu6FuY3aN9ASE_hmQTNas8z8&upload_protocol=resumable"
B64 = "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"
ITEMS = json.loads(gzip.decompress(base64.b64decode(B64)).decode('utf-8'))

def synth(it):
    cid, v, txt = it
    fp = OUT / f'{cid}.flac'
    if fp.exists() and fp.stat().st_size > 2000:
        return f'SKIP:{cid}'
    body = json.dumps({'model': 'heygen/heygen-voice-1-turbo', 'voice': v, 'input': txt, 'language': 'tr', 'response_format': 'pcm'}, ensure_ascii=False).encode('utf-8')
    last = ''
    for att in range(4):
        try:
            req = urllib.request.Request('https://api.proxyapi.ru/v1/audio/speech', data=body, headers={'Authorization': f'Bearer {KEY}', 'Content-Type': 'application/json'})
            pcm = urllib.request.urlopen(req, timeout=60).read()
            if len(pcm) < 4000:
                raise RuntimeError(f'short pcm {len(pcm)}')
            subprocess.run([FF, '-y', '-loglevel', 'error', '-f', 's16le', '-ar', '44100', '-ac', '1', '-i', 'pipe:0', '-ar', '48000', '-c:a', 'flac', str(fp)], input=pcm, check=True)
            return f'OK:{cid}'
        except Exception as e:
            last = str(e); time.sleep(1.5 * (att + 1))
    return f'ERR:{cid}:{last[:80]}'

t0 = time.time()
with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
    res = list(ex.map(synth, ITEMS))
errs = [r for r in res if r.startswith('ERR:')]
print(f'SYNTH_DONE {len(res)-len(errs)}/{len(res)} in {time.time()-t0:.1f}s errs={errs[:6]}')
if errs:
    raise SystemExit(1)
tp = Path('/home/bridgeuser/video-2d/yt04_geri_ge_vo.tar')
with tarfile.open(tp, 'w') as tf:
    for cid, _, _ in ITEMS:
        tf.add(OUT / f'{cid}.flac', arcname=f'{cid}.flac')
sz = tp.stat().st_size
CHUNK = 4 * 1024 * 1024
off = 0
with open(tp, 'rb') as f:
    while off < sz:
        data = f.read(CHUNK); end = off + len(data) >= sz
        req = urllib.request.Request(URI, data=data, method='PUT', headers={
            'X-Goog-Upload-Offset': str(off),
            'X-Goog-Upload-Command': 'upload, finalize' if end else 'upload',
            'X-Goog-Upload-Total-Size': str(sz),
            'Content-Type': 'application/x-tar',
        })
        with urllib.request.urlopen(req, timeout=180) as r:
            st = r.headers.get('X-Goog-Upload-Status')
            body = r.read().decode('utf-8', 'ignore')
            print(f'CHUNK off={off} len={len(data)} st={st}')
            if end:
                print('FINAL:', body[:400])
        off += len(data)
print(f'UPLOAD_DONE bytes={sz}')
