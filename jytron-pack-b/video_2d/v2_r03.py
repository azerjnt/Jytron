import json, os, shutil, subprocess, tarfile, time, urllib.request
from pathlib import Path
ENV = dict(l.split('=', 1) for l in Path('/home/bridgeuser/video-2d/.env').read_text().splitlines() if '=' in l and not l.strip().startswith('#'))
KEY = ENV['PROXYAPI_KEY'].strip().strip('"').strip("'")
FF = next((p for p in ['/home/bridgeuser/video-2d/tools/ffmpeg/ffmpeg', shutil.which('ffmpeg') or ''] if p and os.path.isfile(p)), 'ffmpeg')
OUT = Path('/home/bridgeuser/video-2d/r03_vo_v2'); OUT.mkdir(parents=True, exist_ok=True)
ITEMS = [
    ["004", "bram", "[surprised] Kupanın üstünde neden kırk beş lira yazıyor?! Gözüm mü bozuldu ya?"],
    ["012", "bram", "[confused] Ama saatin üstünde bin iki yüz lira yazıyor."],
    ["024", "bram", "[surprised] Yani ben eşyaların gerçek fiyatını mı görebiliyorum?! O zaman müdürün iki yüz binlik saati gerçekten bin iki yüz liraymış!"],
    ["026", "bram", "On beş lira. [pause] Otuz lira. [pause] Burası hep boş."],
    ["028b", "bram", "[happy] Eğer bu tablo gerçekten bu kadar ediyorsa, ben köşeyi döndüm!"],
]
t0 = time.time()
for cid, v, txt in ITEMS:
    body = json.dumps({'model': 'heygen/heygen-voice-1-turbo', 'voice': v, 'input': txt, 'language': 'tr', 'response_format': 'pcm'}, ensure_ascii=False).encode('utf-8')
    req = urllib.request.Request('https://api.proxyapi.ru/v1/audio/speech', data=body, headers={'Authorization': f'Bearer {KEY}', 'Content-Type': 'application/json'})
    pcm = urllib.request.urlopen(req, timeout=45).read()
    subprocess.run([FF, '-y', '-loglevel', 'error', '-f', 's16le', '-ar', '44100', '-ac', '1', '-i', 'pipe:0', '-ar', '48000', '-c:a', 'flac', str(OUT / f'{cid}.flac')], input=pcm, check=True)
tp = Path('/home/bridgeuser/video-2d/r03_v2.tar')
with tarfile.open(tp, 'w') as tf:
    for cid, _, _ in ITEMS:
        tf.add(OUT / f'{cid}.flac', arcname=f'{cid}.flac')
data = tp.read_bytes()
URI = "https://www.googleapis.com/upload/drive/v3/files?uploadType=resumable&supportsAllDrives=True&upload_id=AEM5jnGjCNyIJeYPVtjd7t3IpEIg3nDcLb_0cQX02CkpCWMt_DBAKzWnmn235vkJCBIXvdfEKG-GoSjEm6pcwO5ArSTYmAPC9b5opB_Un24m_w&session_crd=AHSoBRV4AGVdokoyplzCkzCKV-AK_n2NqUa9T5xg92YkDhJ1pEAqP-1rQGc11WtZyvqo_5GhvBDkGHkP9og&upload_protocol=resumable"
req = urllib.request.Request(URI, data=data, method='PUT', headers={'X-Goog-Upload-Offset': '0', 'X-Goog-Upload-Command': 'upload, finalize', 'X-Goog-Upload-Total-Size': str(len(data)), 'Content-Type': 'application/x-tar'})
print(f'V2_DONE n={len(ITEMS)} bytes={len(data)} elapsed={time.time()-t0:.1f}s')
print(urllib.request.urlopen(req, timeout=60).read().decode('utf-8', 'ignore')[:300])
