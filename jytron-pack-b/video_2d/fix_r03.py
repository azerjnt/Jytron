import concurrent.futures, json, os, shutil, subprocess, tarfile, time, urllib.request
from pathlib import Path

ENV = dict(l.split('=', 1) for l in Path('/home/bridgeuser/video-2d/.env').read_text().splitlines() if '=' in l and not l.strip().startswith('#'))
KEY = ENV['PROXYAPI_KEY'].strip().strip('"').strip("'")
FF = next((p for p in ['/home/bridgeuser/video-2d/tools/ffmpeg/ffmpeg', shutil.which('ffmpeg') or ''] if p and os.path.isfile(p)), 'ffmpeg')
OUT = Path('/home/bridgeuser/video-2d/r03_vo_fix'); OUT.mkdir(parents=True, exist_ok=True)
ITEMS = [
    ["005", "bram", "Saat, seksen lira."],
    ["008", "hugh", "Beş saat sonra. Ofiste."],
    ["011", "rory", "[excited] Vay be, müdürüm, çok havalı duruyor!"],
    ["015", "bram", "[nervous] Şey, çok havalı duruyor dedim müdürüm."],
    ["021", "bram", "Cezve iki yüz lira."],
    ["022", "bram", "[surprised] Radyo beş yüz. Etikette de beş yüz!"],
    ["024", "bram", "[happy] Müdürün iki yüz binlik saati gerçekten bin iki yüzmüş!"],
    ["031", "gareth", "Kutu yüz lira oğlum. Düz yüz lira."],
    ["032", "bram", "Bende altmış lira var. Kırk lirasını yarın getirsem?"],
    ["034", "bram", "[panicked] Kartım sıfır! Burak'ı arayayım, bana kırk lira göndersin!"],
    ["037", "bram", "Müdürüm!"],
    ["045", "hugh", "A seçeneği: Altı bin beş yüz liralık telefonunu rehin bırak, yarın beş yüz vereceğim de. Ama patronun bir şey olduğunu anlayabilir!"],
    ["046", "hugh", "B seçeneği: Salim Usta'ya gerçeği söyle, yarı yarıya ortak olalım de. Ya inanmazsa ya da seni kovup tabloyu kendi alırsa?"],
]

def do_one(it):
    cid, v, txt = it
    fp = OUT / f'{cid}.flac'
    body = json.dumps({'model': 'heygen/heygen-voice-1-turbo', 'voice': v, 'input': txt, 'language': 'tr', 'response_format': 'pcm'}, ensure_ascii=False).encode('utf-8')
    last_err = None
    for att in range(3):
        try:
            req = urllib.request.Request('https://api.proxyapi.ru/v1/audio/speech', data=body,
                headers={'Authorization': f'Bearer {KEY}', 'Content-Type': 'application/json'})
            with urllib.request.urlopen(req, timeout=45) as resp:
                pcm = resp.read()
            if len(pcm) < 2000:
                raise RuntimeError(f'short pcm {len(pcm)}')
            subprocess.run([FF, '-y', '-loglevel', 'error', '-f', 's16le', '-ar', '44100', '-ac', '1',
                            '-i', 'pipe:0', '-ar', '48000', '-c:a', 'flac', str(fp)], input=pcm, check=True)
            return (cid, fp.stat().st_size)
        except Exception as e:
            last_err = str(e); time.sleep(1.5 * (att + 1))
    raise RuntimeError(f'{cid}: {last_err}')

t0 = time.time()
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
    res = list(ex.map(do_one, ITEMS))
tp = Path('/home/bridgeuser/video-2d/r03_fix.tar')
with tarfile.open(tp, 'w') as tf:
    for cid, _, _ in ITEMS:
        tf.add(OUT / f'{cid}.flac', arcname=f'{cid}.flac')
URI = "https://www.googleapis.com/upload/drive/v3/files?uploadType=resumable&supportsAllDrives=True&upload_id=AEM5jnEgm377Ul17fgRrEu1AdluWzxYhL0-pZw9wxsESIE4K9InSQ8Ul8VLt9OLhhR8l6qtDsMeQ95E2OOgQEBO3-v-z3rIVvO3FGw3LIOUmkw&session_crd=AHSoBRXaP7qsVXF9z7Ki5i0j1rGhfSoiaulaKmcvx4cxGarTgekaR3oZ43ksHRz-_ecrMHYvSNStK1ORkPk&upload_protocol=resumable"
data = tp.read_bytes()
req = urllib.request.Request(URI, data=data, method='PUT', headers={
    'X-Goog-Upload-Offset': '0',
    'X-Goog-Upload-Command': 'upload, finalize',
    'X-Goog-Upload-Total-Size': str(len(data)),
    'Content-Type': 'application/x-tar',
})
with urllib.request.urlopen(req, timeout=90) as r:
    body = r.read().decode('utf-8', 'ignore')
print(f'R03_FIX_DONE n={len(res)} bytes={len(data)} elapsed={time.time()-t0:.1f}s')
print(body[:350])
