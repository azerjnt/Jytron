import json, os, shutil, subprocess, sys, tarfile, time, urllib.request, urllib.error, wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ENV = dict(l.split('=',1) for l in Path('/home/bridgeuser/video-2d/.env').read_text().splitlines() if '=' in l)
KEY = ENV['PROXYAPI_KEY'].strip()
OUT = Path('/home/bridgeuser/video-2d/audition_10s'); OUT.mkdir(parents=True, exist_ok=True)

# Find real executable ffmpeg binary if present
ff = shutil.which('ffmpeg')
if not ff:
    for p in Path('/home/bridgeuser/video-2d/tools').rglob('*'):
        if p.is_file() and 'ffmpeg' in p.name and os.access(p, os.X_OK):
            ff = str(p); break
print('FF_BIN:', ff, flush=True)

# Ordered alphabetically (1..12) so user can easily say 'K3 ele, E7 kalsin'
FEMALE = [
    ('K01', 'cecily',   'Sesili'),
    ('K02', 'corinne',  'Korin'),
    ('K03', 'elowen',   'Eloven'),
    ('K04', 'felicity', 'Felisiti'),
    ('K05', 'iona',     'Ayona'),
    ('K06', 'jocelyn',  'Coslin'),
    ('K07', 'marielle', 'Mariyel'),
    ('K08', 'meredith', 'Meredit'),
    ('K09', 'nadine',   'Nadin'),
    ('K10', 'noelle',   'Noel'),
    ('K11', 'sabrina',  'Sabrina'),
    ('K12', 'tabitha',  'Tabita'),
]
MALE = [
    ('E01', 'bram',    'Bram'),
    ('E02', 'ewan',    'Yu\u0131n'),
    ('E03', 'gareth',  'Ger\u0131t'),
    ('E04', 'hugh',    'Hyu'),
    ('E05', 'jonah',   'Cona'),
    ('E06', 'kieran',  'Kiran'),
    ('E07', 'lucian',  'Lu\u015f\u0131n'),
    ('E08', 'rory',    'Rori'),
    ('E09', 'simon',   'Saym\u0131n'),
    ('E10', 'soren',   'Soren'),
    ('E11', 'vincent', 'Vinsent'),
    ('E12', 'weston',  'Vest\u0131n'),
]
NUM_TR = {1:'bir',2:'iki',3:'\u00fc\u00e7',4:'d\u00f6rt',5:'be\u015f',6:'alt\u0131',7:'yedi',8:'sekiz',9:'dokuz',10:'on',11:'on bir',12:'on iki'}

# ~10s multi-emotion scripts (ALL verified official HeyGen 201 tags, never two tags side-by-side!)
TEXT_F = '[as if sharing a secret] Sana bir s\u0131r verece\u011fim. [cheerful] Bug\u00fcn hayat\u0131m\u0131n en g\u00fczel g\u00fcn\u00fcyd\u00fc! [gasps] Bekle, [panicked] kap\u0131n\u0131n arkas\u0131nda biri var! [whispers] Sak\u0131n ses \u00e7\u0131karma... [angry] Hemen a\u00e7 kap\u0131y\u0131!'
TEXT_M = '[calm] Bu geceki hikaye yeni ba\u015fl\u0131yor. [happy] Ba\u015fta her \u015fey harikayd\u0131! [surprised] Bir dakika... [whispers] \u015fu g\u00f6lge az \u00f6nce k\u0131p\u0131rdad\u0131. [angry] Sak\u0131n gitme! [building to a shout] Hemen geri d\u00f6n!'

mode = sys.argv[1] if len(sys.argv) > 1 else 'all'
jobs = []
if mode in ('f', 'all'):
    for i, (code, vid, pron) in enumerate(FEMALE, 1):
        jobs.append((f'{code}_{vid}', vid, TEXT_F))
        jobs.append((f'A_{code}', 'noelle', f'[calm] Kad\u0131n {NUM_TR[i]}, {pron}.'))
if mode in ('m', 'all'):
    for i, (code, vid, pron) in enumerate(MALE, 1):
        jobs.append((f'{code}_{vid}', vid, TEXT_M))
        jobs.append((f'A_{code}', 'lucian', f'[calm] Erkek {NUM_TR[i]}, {pron}.'))

def synth(item):
    name, voice, text = item
    wav = OUT / f'{name}.wav'
    if wav.exists() and wav.stat().st_size > 2000:
        return (name, 'CACHED')
    body = {'model':'heygen/heygen-voice-1-turbo','voice':voice,'input':text,'language':'tr','response_format':'pcm'}
    for att in range(3):
        try:
            req = urllib.request.Request('https://api.proxyapi.ru/v1/audio/speech', data=json.dumps(body).encode(),
                headers={'Authorization':'Bearer '+KEY,'Content-Type':'application/json'})
            with urllib.request.urlopen(req, timeout=35) as r:
                pcm = r.read()
            if len(pcm) < 2000: raise RuntimeError(f'short pcm {len(pcm)}')
            with wave.open(str(wav), 'wb') as wf:
                wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(44100); wf.writeframes(pcm)
            return (name, f'OK:{len(pcm)}')
        except urllib.error.HTTPError as e:
            msg = e.read().decode('utf-8','ignore')[:80]
            if e.code == 400: return (name, f'400:{msg}')
            time.sleep(2)
        except Exception as e:
            time.sleep(2)
    return (name, 'FAIL')

t0 = time.time()
if jobs:
    with ThreadPoolExecutor(max_workers=8) as ex:
        res = list(ex.map(synth, jobs))
    ok = sum(1 for _, s in res if s.startswith('OK') or s == 'CACHED')
    bad = [(n, s) for n, s in res if not (s.startswith('OK') or s == 'CACHED')]
    print(f'MODE={mode} OK={ok}/{len(jobs)} BAD={bad} in {time.time()-t0:.1f}s', flush=True)

if mode in ('pack', 'all'):
    tar_p = Path('/home/bridgeuser/video-2d/audition_10s_bundle.tar')
    wavs = sorted(OUT.glob('*.wav'))
    with tarfile.open(tar_p, 'w') as tf:
        for w in wavs:
            if ff:
                mp = OUT / (w.stem + '.mp3')
                if not mp.exists():
                    subprocess.run([ff,'-y','-v','error','-i',str(w),'-ar','44100','-ac','1','-b:a','96k',str(mp)], check=True)
                tf.add(mp, arcname=mp.name)
            else:
                tf.add(w, arcname=w.name)
    print(f'PACK_OK files={len(wavs)} size={tar_p.stat().st_size}B ff={ff}')
