import base64, concurrent.futures, gzip, json, os, shutil, subprocess, tarfile, time, urllib.request
from pathlib import Path

ENV = dict(l.split('=', 1) for l in Path('/home/bridgeuser/video-2d/.env').read_text().splitlines() if '=' in l and not l.strip().startswith('#'))
KEY = ENV['PROXYAPI_KEY'].strip().strip('\"').strip("'")
FF = next((p for p in ['/home/bridgeuser/video-2d/tools/ffmpeg/ffmpeg', shutil.which('ffmpeg') or ''] if p and os.path.isfile(p)), 'ffmpeg')
OUT = Path('/home/bridgeuser/video-2d/yt04_sans_vo')
OUT.mkdir(parents=True, exist_ok=True)
URI = "https://www.googleapis.com/upload/drive/v3/files?uploadType=resumable&supportsAllDrives=True&upload_id=AEM5jnFgsVY6k4EMbvDRcmoy33Ncf05hmSW0t5twG_2pfMU-BEhYXMh6I5x6ABD-ntV-uEdvg-koKUSmZFa-qAj0rIVzIESOkeUcH8nd-qG4Rw&session_crd=AHSoBRUy0YiBD-nyH_DlingDrn1rx0ojbzvZXPfFAxuEWk7N3RBqfwufBM9PXlShUsP6-Lota6w-a95Yp4s&upload_protocol=resumable"

B64 = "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"
LINES = json.loads(gzip.decompress(base64.b64decode(B64)).decode('utf-8'))


def synth(item):
    cid, voice, text = item
    fp = OUT / f'{cid}.flac'
    if fp.exists() and fp.stat().st_size > 2000:
        return f'SKIP:{cid}'
    body = json.dumps({
        'model': 'heygen/heygen-voice-1-turbo',
        'voice': voice,
        'input': text,
        'language': 'tr',
        'response_format': 'pcm',
    }, ensure_ascii=False).encode('utf-8')
    last = ''
    for att in range(3):
        try:
            req = urllib.request.Request('https://api.proxyapi.ru/v1/audio/speech', data=body, headers={
                'Authorization': f'Bearer {KEY}', 'Content-Type': 'application/json'
            })
            pcm = urllib.request.urlopen(req, timeout=45).read()
            if len(pcm) < 4000:
                raise RuntimeError(f'short pcm {len(pcm)}')
            subprocess.run([FF, '-y', '-loglevel', 'error', '-f', 's16le', '-ar', '44100', '-ac', '1',
                            '-i', 'pipe:0', '-ar', '48000', '-c:a', 'flac', str(fp)], input=pcm, check=True)
            return f'OK:{cid}'
        except Exception as e:
            last = str(e); time.sleep(1.0 * (att + 1))
    return f'ERR:{cid}:{last[:80]}'


t0 = time.time()
todo = [x for x in LINES if not ((OUT / f'{x[0]}.flac').exists() and (OUT / f'{x[0]}.flac').stat().st_size > 2000)]
with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
    res = list(ex.map(synth, todo))
errs = [r for r in res if r.startswith('ERR:')]
have = sum(1 for x in LINES if (OUT / f'{x[0]}.flac').exists() and (OUT / f'{x[0]}.flac').stat().st_size > 2000)
print(f'RUN {len(res)} new in {time.time()-t0:.1f}s errs={errs[:5]} HAVE {have}/{len(LINES)}')
if have < len(LINES):
    raise SystemExit(2)
tp = Path('/home/bridgeuser/video-2d/yt04_sans_vo_flac.tar')
with tarfile.open(tp, 'w') as tf:
    for cid, _, _ in LINES:
        tf.add(OUT / f'{cid}.flac', arcname=f'{cid}.flac')
sz = tp.stat().st_size
req = urllib.request.Request(URI, data=tp.read_bytes(), method='PUT', headers={
    'X-Goog-Upload-Offset': '0',
    'X-Goog-Upload-Command': 'upload, finalize',
    'X-Goog-Upload-Total-Size': str(sz),
    'Content-Type': 'application/x-tar',
})
with urllib.request.urlopen(req, timeout=90) as r:
    print('UP_STATUS:', r.headers.get('X-Goog-Upload-Status'), sz)
    print(r.read().decode('utf-8', 'ignore')[:400])
