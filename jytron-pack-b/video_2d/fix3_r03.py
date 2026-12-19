import json, os, shutil, subprocess, tarfile, urllib.request
from pathlib import Path
ENV = dict(l.split('=', 1) for l in Path('/home/bridgeuser/video-2d/.env').read_text().splitlines() if '=' in l and not l.strip().startswith('#'))
KEY = ENV['PROXYAPI_KEY'].strip().strip('"').strip("'")
FF = next((p for p in ['/home/bridgeuser/video-2d/tools/ffmpeg/ffmpeg', shutil.which('ffmpeg') or ''] if p and os.path.isfile(p)), 'ffmpeg')
OUT = Path('/home/bridgeuser/video-2d/r03_vo_fix3'); OUT.mkdir(parents=True, exist_ok=True)
ITEMS = [
    ["005", "bram", "Kol saatim seksen lira."],
    ["034", "bram", "[panicked] Kartım sıfır! Arkadaşım Burak'ı arayayım, bana kırk lira göndersin!"],
    ["037", "bram", "Eyvah, müdürüm!"],
]
for cid, v, txt in ITEMS:
    body = json.dumps({'model': 'heygen/heygen-voice-1-turbo', 'voice': v, 'input': txt, 'language': 'tr', 'response_format': 'pcm'}, ensure_ascii=False).encode('utf-8')
    req = urllib.request.Request('https://api.proxyapi.ru/v1/audio/speech', data=body, headers={'Authorization': f'Bearer {KEY}', 'Content-Type': 'application/json'})
    pcm = urllib.request.urlopen(req, timeout=45).read()
    subprocess.run([FF, '-y', '-loglevel', 'error', '-f', 's16le', '-ar', '44100', '-ac', '1', '-i', 'pipe:0', '-ar', '48000', '-c:a', 'flac', str(OUT / f'{cid}.flac')], input=pcm, check=True)
tp = Path('/home/bridgeuser/video-2d/r03_fix3.tar')
with tarfile.open(tp, 'w') as tf:
    for cid, _, _ in ITEMS:
        tf.add(OUT / f'{cid}.flac', arcname=f'{cid}.flac')
data = tp.read_bytes()
URI = "https://www.googleapis.com/upload/drive/v3/files?uploadType=resumable&supportsAllDrives=True&upload_id=AEM5jnFuo0e4IW9a4NFJHaW-jVTHPQUDrmUAtpWSqCl7_7D0rVV4E4qT2UgxZsDGHK85W9V-vcP-MV5A-ZmknpN9VBMvaG9zZtjAjoz_kJcYrg&session_crd=AHSoBRV_ULFIXvkBM0-4ofyaj0H8OpUeQp3Zx-JZArDY5kvZg5okRGiNtM2vGZO9cHr33DG06nrYmH1lXTU&upload_protocol=resumable"
req = urllib.request.Request(URI, data=data, method='PUT', headers={'X-Goog-Upload-Offset': '0', 'X-Goog-Upload-Command': 'upload, finalize', 'X-Goog-Upload-Total-Size': str(len(data)), 'Content-Type': 'application/x-tar'})
print(urllib.request.urlopen(req, timeout=60).read().decode('utf-8', 'ignore')[:300])
