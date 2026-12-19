import json, os, shutil, subprocess, tarfile, urllib.request
from pathlib import Path

ENV = dict(l.split('=', 1) for l in Path('/home/bridgeuser/video-2d/.env').read_text().splitlines() if '=' in l and not l.strip().startswith('#'))
KEY = ENV['PROXYAPI_KEY'].strip().strip('"').strip("'")
FF = next((p for p in ['/home/bridgeuser/video-2d/tools/ffmpeg/ffmpeg', '/home/bridgeuser/video-2d/tools/ffmpeg', shutil.which('ffmpeg') or ''] if p and os.path.isfile(p)), 'ffmpeg')
OUT = Path('/home/bridgeuser/video-2d/r01_vo'); OUT.mkdir(parents=True, exist_ok=True)
FIX = [
    ('003', 'hugh',   'Bir fener tam yüzünde patlıyor!'),
    ('015', 'hugh',   'Bin sekiz yüz on beş Tahıl Yasası çıktı. Un fiyatı ikiye katlandı!'),
    ('020', 'lucian', 'Zeki çocuk. Tam yüz sekiz peni, sınırın dokuz katı.'),
    ('030', 'lucian', 'Seçimini yap çocuk. Sadece üç saniyen var.'),
]
tp = Path('/home/bridgeuser/video-2d/r01_fix4.tar')
with tarfile.open(tp, 'w') as tf:
    for cid, v, txt in FIX:
        body = json.dumps({'model': 'heygen/heygen-voice-1-turbo', 'voice': v, 'input': txt, 'language': 'tr', 'response_format': 'pcm'}).encode()
        req = urllib.request.Request('https://api.proxyapi.ru/v1/audio/speech', data=body,
            headers={'Authorization': f'Bearer {KEY}', 'Content-Type': 'application/json'})
        with urllib.request.urlopen(req, timeout=45) as resp: pcm = resp.read()
        fp = OUT / f'{cid}.flac'
        subprocess.run([FF, '-y', '-loglevel', 'error', '-f', 's16le', '-ar', '44100', '-ac', '1',
                        '-i', 'pipe:0', '-ar', '48000', '-c:a', 'flac', str(fp)], input=pcm, check=True)
        tf.add(fp, arcname=f'{cid}.flac')
        print(f"OK {cid} ({fp.stat().st_size} B)")
print(f"FIX4_DONE bytes={tp.stat().st_size}")
