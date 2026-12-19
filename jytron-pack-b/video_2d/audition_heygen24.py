import json, os, subprocess, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ENV = dict(l.split('=',1) for l in Path('/home/bridgeuser/video-2d/.env').read_text().splitlines() if '=' in l)
KEY = ENV['PROXYAPI_KEY'].strip()
OUT = Path('/home/bridgeuser/video-2d/audition_tr'); OUT.mkdir(parents=True, exist_ok=True)
FF = '/home/bridgeuser/video-2d/tools/ffmpeg'

# Resume-safe: skip already generated non-empty WAVs!
MALE = ['jonah','soren','vincent','lucian','kieran','hugh','bram','ewan','simon','weston','gareth','rory']
FEMALE = ['nadine','tabitha','elowen','jocelyn','marielle','corinne','noelle','iona','cecily','felicity','meredith','sabrina']
TEXT_M = '[serious] Saat gece iki on d\u00f6rt. [whispers] \u00dc\u00e7 y\u00fcz sekiz on y\u0131ld\u0131r bo\u015f... ama telefonu \u015fu an \u00e7al\u0131yor!'
TEXT_F = '[scared] L\u00fctfen kapatma! Ben Selin. [whispers] Kap\u0131m d\u0131\u015far\u0131dan kilitlendi, i\u00e7erisi buz gibi!'

jobs = [(f'M_{v}', v, TEXT_M) for v in MALE] + [(f'F_{v}', v, TEXT_F) for v in FEMALE]
jobs += [
    ('T_plain', 'soren', 'Saat gece iki on d\u00f6rt. \u00dc\u00e7 y\u00fcz sekiz on y\u0131ld\u0131r bo\u015f, ama telefonu \u015fu an \u00e7al\u0131yor!'),
    ('T_whispers', 'soren', '[whispers] Saat gece iki on d\u00f6rt. \u00dc\u00e7 y\u00fcz sekiz on y\u0131ld\u0131r bo\u015f, ama telefonu \u015fu an \u00e7al\u0131yor!'),
    ('T_drop', 'soren', '[softly] Saat gece iki on d\u00f6rt. [voice dropping to a whisper] \u00dc\u00e7 y\u00fcz sekiz on y\u0131ld\u0131r bo\u015f, [gasps] ama telefonu \u015fu an \u00e7al\u0131yor!'),
    ('T_angry', 'soren', '[angry] Sak\u0131n yukar\u0131 \u00e7\u0131kma! [building to a shout] O oda on y\u0131ld\u0131r bo\u015f!'),
    ('T_old_bad', 'soren', '[whispering] Saat gece iki on d\u00f6rt. \u00dc\u00e7 y\u00fcz sekiz on y\u0131ld\u0131r bo\u015f, ama telefonu \u015fu an \u00e7al\u0131yor!'),
]

existing = sorted(p.stem for p in OUT.glob('*.wav') if p.stat().st_size > 2000)
print(f'EXISTING={len(existing)}/{len(jobs)}', existing, flush=True)

def synth(item):
    name, voice, text = item
    wav = OUT / f'{name}.wav'
    if wav.exists() and wav.stat().st_size > 2000:
        return (name, 'CACHED', wav.stat().st_size)
    body = {'model':'heygen/heygen-voice-1-turbo','voice':voice,'input':text,'language':'tr','response_format':'pcm'}
    for att in range(2):
        try:
            req = urllib.request.Request('https://api.proxyapi.ru/v1/audio/speech', data=json.dumps(body).encode(),
                headers={'Authorization':'Bearer '+KEY,'Content-Type':'application/json'})
            with urllib.request.urlopen(req, timeout=30) as r:
                pcm = r.read()
            raw = OUT / f'{name}.pcm'; raw.write_bytes(pcm)
            subprocess.run([FF,'-y','-v','error','-f','s16le','-ar','44100','-ac','1','-i',str(raw),'-ar','24000','-ac','1','-c:a','pcm_s16le',str(wav)], check=True)
            raw.unlink(missing_ok=True)
            print(f'  OK {name} {len(pcm)}B', flush=True)
            return (name, 'OK', len(pcm))
        except urllib.error.HTTPError as e:
            msg = e.read().decode('utf-8','ignore')[:100]
            print(f'  ERR {name} {e.code} {msg}', flush=True)
            if e.code == 400: return (name, f'400:{msg}', 0)
            time.sleep(1.5)
        except Exception as e:
            print(f'  EXC {name} {e}', flush=True)
            time.sleep(1.5)
    return (name, 'FAIL', 0)

t0 = time.time()
with ThreadPoolExecutor(max_workers=8) as ex:
    res = list(ex.map(synth, jobs))
ok_files = sorted(p.stem for p in OUT.glob('*.wav') if p.stat().st_size > 2000)
tar_inputs = []
for n in ok_files:
    mp = OUT / f'{n}.mp3'
    if not mp.exists():
        subprocess.run([FF,'-y','-v','error','-i',str(OUT/f'{n}.wav'),'-ar','24000','-ac','1','-b:a','64k',str(mp)], check=True)
    tar_inputs.append(f'{n}.mp3')
(OUT/'meta.json').write_text(json.dumps(res, indent=2))
tar_p = Path('/home/bridgeuser/video-2d/audition_tr_bundle.tar')
subprocess.run(['tar','-cf',str(tar_p),'-C',str(OUT),'meta.json']+tar_inputs, check=True)
print(f'DONE ok={len(ok_files)}/{len(jobs)} bundle={tar_p.stat().st_size}B in {time.time()-t0:.1f}s')
