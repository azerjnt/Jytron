import json, os, shutil, subprocess, sys, time, urllib.request, urllib.error
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ENV = dict(l.split('=', 1) for l in Path('/home/bridgeuser/video-2d/.env').read_text().splitlines() if '=' in l and not l.strip().startswith('#'))
KEY = ENV['PROXYAPI_KEY'].strip().strip('"').strip("'")
OUT = Path('/home/bridgeuser/video-2d/yt02_5cag_vo')
OUT.mkdir(parents=True, exist_ok=True)
FF = next((p for p in ['/home/bridgeuser/video-2d/tools/ffmpeg/ffmpeg', '/home/bridgeuser/video-2d/tools/ffmpeg', shutil.which('ffmpeg') or ''] if p and os.path.isfile(p)), 'ffmpeg')
LINES = json.loads(Path('/home/bridgeuser/jytron/video_2d/yt02_5cag_lines.json').read_text('utf-8'))

only = set(sys.argv[1:])
if only:
    LINES = [r for r in LINES if r[0] in only]
    print('ONLY:', sorted(only), flush=True)

def synth(item):
    lid, voice, text = item
    fl = OUT / f'{lid}.flac'
    if not only and fl.exists() and fl.stat().st_size > 2000:
        return (lid, 'CACHED')
    body = {
        'model': 'heygen/heygen-voice-1-turbo',
        'voice': voice,
        'input': text,
        'language': 'tr',
        'response_format': 'pcm',
    }
    for att in range(3):
        try:
            req = urllib.request.Request(
                'https://api.proxyapi.ru/v1/audio/speech',
                data=json.dumps(body, ensure_ascii=False).encode('utf-8'),
                headers={'Authorization': 'Bearer ' + KEY, 'Content-Type': 'application/json'},
            )
            with urllib.request.urlopen(req, timeout=35) as r:
                pcm = r.read()
            if len(pcm) < 4000:
                raise RuntimeError(f'short pcm {len(pcm)}')
            raw = OUT / f'{lid}.pcm'
            raw.write_bytes(pcm)
            subprocess.run([FF, '-y', '-v', 'error', '-f', 's16le', '-ar', '44100', '-ac', '1', '-i', str(raw),
                            '-ar', '48000', '-ac', '1', '-c:a', 'flac', '-compression_level', '5', str(fl)], check=True)
            raw.unlink(missing_ok=True)
            return (lid, 'OK')
        except Exception as e:
            if att == 2:
                print(f'FAIL {lid}: {e}', flush=True)
                return (lid, f'FAIL:{e}')
            time.sleep(1.5 * (att + 1))
    return (lid, 'FAIL')

t0 = time.time()
done = 0
with ThreadPoolExecutor(max_workers=8) as ex:
    for res in ex.map(synth, LINES):
        done += 1
        if done % 20 == 0 or done == len(LINES):
            print(f'  {done}/{len(LINES)} ({time.time()-t0:.1f}s)', flush=True)

ok = sorted(p.name for p in OUT.glob('*.flac') if p.stat().st_size > 2000)
tar_p = Path('/home/bridgeuser/video-2d/yt02_5cag_vo_flac.tar')
if only:
    tar_p = Path('/home/bridgeuser/video-2d/yt02_5cag_retry.tar')
    files = [f'{i}.flac' for i in sorted(only) if (OUT / f'{i}.flac').exists()]
else:
    files = ok
subprocess.run(['tar', '-cf', str(tar_p), '-C', str(OUT)] + files, check=True)
print(f'SYNTH_DONE ok={len(ok)} tar={tar_p.name} bytes={tar_p.stat().st_size} elapsed={time.time()-t0:.1f}s', flush=True)
