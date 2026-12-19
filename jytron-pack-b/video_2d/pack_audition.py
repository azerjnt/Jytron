import json, os, shutil, subprocess, tarfile, urllib.request, wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

OUT = Path('/home/bridgeuser/video-2d/audition_tr')
print('FILES:', sorted((p.name, p.stat().st_size) for p in OUT.iterdir())[:40])
print('FFMPEG_WHICH:', shutil.which('ffmpeg'))
for cand in ['/usr/bin/ffmpeg', '/home/bridgeuser/video-2d/tools/ffmpeg', '/data/data/com.termux/files/usr/bin/ffmpeg']:
    print('CAND:', cand, os.path.exists(cand), os.access(cand, os.X_OK) if os.path.exists(cand) else False)

# Convert every existing .pcm to .wav using stdlib wave (zero ffmpeg needed!)
for pcm in sorted(OUT.glob('*.pcm')):
    if pcm.stat().st_size < 1000: continue
    wav = OUT / (pcm.stem + '.wav')
    if not wav.exists() or wav.stat().st_size < 1000:
        with wave.open(str(wav), 'wb') as wf:
            wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(44100)
            wf.writeframes(pcm.read_bytes())

MALE = ['jonah','soren','vincent','lucian','kieran','hugh','bram','ewan','simon','weston','gareth','rory']
FEMALE = ['nadine','tabitha','elowen','jocelyn','marielle','corinne','noelle','iona','cecily','felicity','meredith','sabrina']
TEXT_M = '[serious] Saat gece iki on d\u00f6rt. [whispers] \u00dc\u00e7 y\u00fcz sekiz on y\u0131ld\u0131r bo\u015f... ama telefonu \u015fu an \u00e7al\u0131yor!'
TEXT_F = '[scared] L\u00fctfen kapatma! Ben Selin. [whispers] Kap\u0131m d\u0131\u015far\u0131dan kilitlendi, i\u00e7erisi buz gibi!'
jobs = [(f'M_{v}', v, TEXT_M) for v in MALE] + [(f'F_{v}', v, TEXT_F) for v in FEMALE] + [
    ('T_plain', 'soren', 'Saat gece iki on d\u00f6rt. \u00dc\u00e7 y\u00fcz sekiz on y\u0131ld\u0131r bo\u015f, ama telefonu \u015fu an \u00e7al\u0131yor!'),
    ('T_whispers', 'soren', '[whispers] Saat gece iki on d\u00f6rt. \u00dc\u00e7 y\u00fcz sekiz on y\u0131ld\u0131r bo\u015f, ama telefonu \u015fu an \u00e7al\u0131yor!'),
    ('T_drop', 'soren', '[softly] Saat gece iki on d\u00f6rt. [voice dropping to a whisper] \u00dc\u00e7 y\u00fcz sekiz on y\u0131ld\u0131r bo\u015f, [gasps] ama telefonu \u015fu an \u00e7al\u0131yor!'),
    ('T_angry', 'soren', '[angry] Sak\u0131n yukar\u0131 \u00e7\u0131kma! [building to a shout] O oda on y\u0131ld\u0131r bo\u015f!'),
    ('T_old_bad', 'soren', '[whispering] Saat gece iki on d\u00f6rt. \u00dc\u00e7 y\u00fcz sekiz on y\u0131ld\u0131r bo\u015f, ama telefonu \u015fu an \u00e7al\u0131yor!'),
]
missing = [j for j in jobs if not (OUT / (j[0] + '.wav')).exists() or (OUT / (j[0] + '.wav')).stat().st_size < 2000]
print(f'WAV_READY={len(jobs)-len(missing)}/{len(jobs)} MISSING={len(missing)}', [m[0] for m in missing])

if missing:
    ENV = dict(l.split('=',1) for l in Path('/home/bridgeuser/video-2d/.env').read_text().splitlines() if '=' in l)
    KEY = ENV['PROXYAPI_KEY'].strip()
    def get_one(item):
        name, voice, text = item
        body = {'model':'heygen/heygen-voice-1-turbo','voice':voice,'input':text,'language':'tr','response_format':'pcm'}
        req = urllib.request.Request('https://api.proxyapi.ru/v1/audio/speech', data=json.dumps(body).encode(),
            headers={'Authorization':'Bearer '+KEY,'Content-Type':'application/json'})
        try:
            with urllib.request.urlopen(req, timeout=30) as r: data = r.read()
            with wave.open(str(OUT/(name+'.wav')), 'wb') as wf:
                wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(44100); wf.writeframes(data)
            print('  FETCHED', name, len(data), flush=True)
        except Exception as e:
            print('  ERR', name, e, flush=True)
    with ThreadPoolExecutor(max_workers=8) as ex:
        list(ex.map(get_one, missing))

# Pack all WAVs (or MP3s if system ffmpeg exists!) into audition_tr_bundle.tar
ff = shutil.which('ffmpeg') or ('/usr/bin/ffmpeg' if os.path.exists('/usr/bin/ffmpeg') else None)
tar_p = Path('/home/bridgeuser/video-2d/audition_tr_bundle.tar')
with tarfile.open(tar_p, 'w') as tf:
    for wav in sorted(OUT.glob('*.wav')):
        if ff:
            mp = OUT / (wav.stem + '.mp3')
            subprocess.run([ff,'-y','-v','error','-i',str(wav),'-ar','24000','-ac','1','-b:a','64k',str(mp)], check=True)
            tf.add(mp, arcname=mp.name)
        else:
            tf.add(wav, arcname=wav.name)
print(f'BUNDLE_OK used_ff={ff} size={tar_p.stat().st_size}B wavs={len(list(OUT.glob("*.wav")))}')
