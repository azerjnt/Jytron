import concurrent.futures, json, math, os, re, struct, subprocess, sys, time, urllib.error, urllib.request, wave
from pathlib import Path

ROOT = Path('/home/bridgeuser/video-2d')
ENV_FILE = ROOT / '.env'
KEY = os.environ.get('PROXYAPI_KEY', '').strip()
if not KEY and ENV_FILE.exists():
    for line in ENV_FILE.read_text(encoding='utf-8', errors='ignore').splitlines():
        line = line.strip()
        if line.startswith('PROXYAPI_KEY='):
            KEY = line.split('=', 1)[1].strip().strip('"').strip("'")
            break
if not KEY:
    sys.exit('ERROR: PROXYAPI_KEY missing. Put PROXYAPI_KEY=... in /home/bridgeuser/video-2d/.env')

FF = str(ROOT / 'tools/ffmpeg/ffmpeg')
OUT = ROOT / 'ep01/vo_segs'
OUT.mkdir(parents=True, exist_ok=True)

LINES = [
    ('01', 'ANLATICI', 'gareth', 'dry',   '[tense] Saat gece iki on dört. Üç yüz sekiz on yıldır boş.'),
    ('02', 'ANLATICI', 'gareth', 'dry',   '[whispering] Ama telefonu şu an çalıyor.'),
    ('03', 'ANLATICI', 'gareth', 'dry',   'Eski bir otelde ilk gece vardiyan. Yarın kiranı ödemek için bu paraya mecbursun.'),
    ('04', 'ANLATICI', 'gareth', 'dry',   'İki saat önce müdür Murat, çıkarken masana sarı bir not bıraktı.'),
    ('05', 'MURAT',    'hugh',   'dry',   '[serious] Sadece üç kural var. Uyarsan sabah üç bin beş yüz liran hazır.'),
    ('06', 'MURAT',    'hugh',   'dry',   '[quietly] Bir: İkiden sonra kimseye anahtar verme. İki: Üç yüz sekiz boş; ışığı yanarsa sakın çıkma.'),
    ('07', 'MURAT',    'hugh',   'dry',   '[tense] Üç: Arka ofis kapısı çalarsa asla açma.'),
    ('08', 'ANLATICI', 'gareth', 'dry',   'Dışarıda fırtına var. Cep telefonun çekmiyor; sadece kırmızı otel telefonu çalışıyor.'),
    ('09', 'ANLATICI', 'gareth', 'dry',   '[nervous] Kırmızı ışık tekrar yanıyor: Oda üç yüz sekiz. Ahizeyi kaldırıyorsun.'),
    ('10', 'SELİN',    'nadine', 'phone', '[whispering] Lütfen kapatma! Ben Selin. Kapım dışarıdan kilitlendi!'),
    ('11', 'ANLATICI', 'gareth', 'dry',   'Genç bir kadın. Sesi titriyor, arkadan metalik bir tıkırtı geliyor.'),
    ('12', 'SELİN',    'nadine', 'phone', '[fearful] İçerisi buz gibi. Ne olur, sadece anahtarı getirip kapıyı aralar mısın?'),
    ('13', 'ANLATICI', 'gareth', 'dry',   'Arkandaki panoya dönüyorsun. Üç yüz sekizin tek anahtarı hâlâ çivisinde asılı.'),
    ('14', 'ANLATICI', 'gareth', 'dry',   '[suspicious] Güvenlik monitörüne bakıyorsun. Üçüncü kat koridoru tamamen boş.'),
    ('15', 'ANLATICI', 'gareth', 'dry',   '[shocked] Ama üç yüz sekizin kapı altından ince, sarı bir ışık sızıyor!'),
    ('16', 'ANLATICI', 'gareth', 'dry',   'Selin\'i beklemeye alıp hız tuşu birden hemen müdür Murat\'ı arıyorsun.'),
    ('17', 'MURAT',    'hugh',   'phone', '[angry] Sakın yukarı çıkma! O oda on yıldır boş!'),
    ('18', 'MURAT',    'hugh',   'phone', '[urgent] Kapıyı açarsan her şey biter. Olduğun yerde kal, beş dakikaya oradayım!'),
    ('19', 'ANLATICI', 'gareth', 'dry',   'Hat kesiliyor. Kalbin kulaklarında atıyor.'),
    ('20', 'ANLATICI', 'gareth', 'dry',   'Diğer hatta dönüyorsun. Selin bu kez buz gibi fısıldıyor.'),
    ('21', 'SELİN',    'nadine', 'phone', '[scared] Murat\'ı mı aradın? Geçen ayki bekçiyi odaya o kilitledi.'),
    ('22', 'SELİN',    'nadine', 'phone', '[urgent] İnanmıyorsan dört numaralı kameraya bak!'),
    ('23', 'ANLATICI', 'gareth', 'dry',   '[tense] Ekranı çeviriyorsun: Arka giriş. Murat\'ın arabası... hiç gitmemiş.'),
    ('24', 'ANLATICI', 'gareth', 'dry',   '[shocked] Ve Murat, elinde koca bir demir kilitle arka kapıya koşuyor!'),
    ('25', 'ANLATICI', 'gareth', 'dry',   '[suspicious] Murat yalan söyledi. Ama dur... Selin onu aradığını nereden bildi?!'),
    ('26', 'ANLATICI', 'gareth', 'dry',   '[urgent] Ön döner kapı gece sürgülü; dışarı çıkamıyorsun.'),
    ('27', 'ANLATICI', 'gareth', 'dry',   '[dramatic] Tam o an arka kapıda anahtar dönüyor! Lobi asansörü ise açık... üç saniyen var!'),
    ('28', 'ANLATICI', 'gareth', 'dry',   '[curious] Peki sen olsan ne yapardın?'),
    ('29', 'ANLATICI', 'gareth', 'dry',   '[intense] A: Anahtarı kapıp asansörle üç yüz sekize mi çıkarsın?'),
    ('30', 'ANLATICI', 'gareth', 'dry',   '[intense] B: Kuralı koruyup aşağıda Murat\'la mı yüzleşirsin?'),
    ('31', 'ANLATICI', 'gareth', 'dry',   '[excited] Yorumlara A ya da B yaz. İkinci bölüm senin seçiminle başlıyor!'),
]

PAUSES = {
    '01': 0.14, '02': 0.45, '08': 0.28, '10': 0.20, '13': 0.24, '15': 0.30,
    '18': 0.22, '19': 0.28, '22': 0.20, '24': 0.38, '25': 0.32, '27': 0.52,
    '28': 0.18, '29': 0.20, '30': 0.22, '31': 1.35,
}

def wav_dur(p):
    with wave.open(str(p), 'rb') as w:
        return w.getnframes() / float(w.getframerate())

def norm_trim_pcm(raw):
    n = len(raw) // 2
    if n < 2000: return raw
    samples = struct.unpack(f'<{n}h', raw[:n*2])
    pk = max(1, max(abs(x) for x in samples))
    gain = (0.88 * 32767.0) / pk
    thr = max(100, int(0.004 * pk))
    a = 0
    while a < n and abs(samples[a]) < thr: a += 1
    b = n - 1
    while b > a and abs(samples[b]) < thr: b -= 1
    a = max(0, a - 1100)
    b = min(n, b + 1500)
    trimmed = [max(-32767, min(32767, int(samples[i] * gain))) for i in range(a, b)]
    return struct.pack(f'<{len(trimmed)}h', *trimmed)

def synth_one(item):
    lid, spk, voice, mode, text = item
    wav_p = OUT / f'{lid}.wav'
    if wav_p.exists() and wav_p.stat().st_size > 8000:
        return lid, 'CACHED', round(wav_dur(wav_p), 3)
    for att in range(3):
        inp = text if att < 2 else re.sub(r'\[[^\]]+\]\s*', '', text)
        body = json.dumps({'model': 'heygen/heygen-voice-1-turbo', 'voice': voice, 'input': inp, 'response_format': 'pcm', 'language': 'tr'}).encode('utf-8')
        req = urllib.request.Request('https://api.proxyapi.ru/v1/audio/speech', data=body, headers={'Authorization': f'Bearer {KEY}', 'Content-Type': 'application/json'}, method='POST')
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                raw = r.read()
            if len(raw) < 4000: raise RuntimeError(f'short {len(raw)}')
            pcm_p = OUT / f'{lid}.pcm'
            pcm_p.write_bytes(norm_trim_pcm(raw))
            af = 'highpass=f=360,lowpass=f=3100,acompressor=threshold=-20dB:ratio=3.5:attack=5:release=60,alimiter=limit=0.92' if mode == 'phone' else 'highpass=f=75,alimiter=limit=0.92'
            subprocess.run([FF, '-y', '-v', 'error', '-f', 's16le', '-ar', '44100', '-ac', '1', '-i', str(pcm_p), '-ar', '48000', '-ac', '1', '-af', af, '-c:a', 'pcm_s16le', str(wav_p)], check=True)
            pcm_p.unlink(missing_ok=True)
            return lid, f'OK({att})', round(wav_dur(wav_p), 3)
        except urllib.error.HTTPError as e:
            msg = e.read().decode('utf-8', 'ignore')[:160]
            if att == 2: return lid, f'HTTP_{e.code}:{msg}', 0.0
            time.sleep(1.5 * (att + 1))
        except Exception as e:
            if att == 2: return lid, f'ERR:{e}', 0.0
            time.sleep(1.5 * (att + 1))

# Smoke first
s0 = synth_one(LINES[0])
print('SMOKE', s0, flush=True)
if not str(s0[1]).startswith(('OK', 'CACHED')): sys.exit(1)

t0 = time.time()
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
    res = [s0] + list(ex.map(synth_one, LINES[1:]))
for lid, st, d in sorted(res):
    print(f'{lid} {st:8s} {d:5.3f}s', flush=True)
    if d <= 0: sys.exit(f'FAILED {lid}')

# Assemble concat WAV (at 1.0x first, compute atempo to hit ~119.5s if >122s or <115s)
raw_durs = {lid: d for lid, _, d in res}
pause_sum = sum(PAUSES.get(lid, 0.14) for lid, *_ in LINES)
speech_sum = sum(raw_durs.values())
target_total = 119.8
target_speech = target_total - pause_sum
atempo = speech_sum / target_speech
if 0.96 <= atempo <= 1.03: atempo = 1.0
else: atempo = max(0.92, min(1.16, round(atempo, 3)))
print(f'speech_sum={speech_sum:.2f}s pause_sum={pause_sum:.2f}s -> atempo={atempo}', flush=True)

cat_list = []
timeline = []
cur = 0.0
for lid, spk, voice, mode, text in LINES:
    src = OUT / f'{lid}.wav'
    use = OUT / f'{lid}_spd.wav'
    if atempo != 1.0:
        subprocess.run([FF, '-y', '-v', 'error', '-i', str(src), '-af', f'atempo={atempo}', '-ar', '48000', '-ac', '1', '-c:a', 'pcm_s16le', str(use)], check=True)
    else:
        use = src
    d = wav_dur(use)
    clean = re.sub(r'\[[^\]]+\]\s*', '', text)
    timeline.append({'id': lid, 'speaker': spk, 'voice': voice, 'mode': mode, 'start': round(cur, 3), 'end': round(cur + d, 3), 'dur': round(d, 3), 'text': clean, 'raw_text': text})
    cat_list.append(str(use))
    cur += d
    pg = PAUSES.get(lid, 0.14)
    if pg > 0:
        sp = OUT / f'sil_{lid}.wav'
        subprocess.run([FF, '-y', '-v', 'error', '-f', 'lavfi', '-i', f'anullsrc=r=48000:cl=mono:d={pg}', '-c:a', 'pcm_s16le', str(sp)], check=True)
        cat_list.append(str(sp))
        cur += pg

list_f = OUT / 'concat.txt'
list_f.write_text('\n'.join(f"file '{p}'" for p in cat_list), encoding='utf-8')
flac_p = ROOT / 'ep01/voiceover_48k.flac'
subprocess.run([FF, '-y', '-v', 'error', '-f', 'concat', '-safe', '0', '-i', str(list_f), '-ar', '48000', '-ac', '1', '-c:a', 'flac', '-compression_level', '8', str(flac_p)], check=True)
(ROOT / 'ep01/sync_timeline.json').write_text(json.dumps({'duration': round(cur, 3), 'atempo': atempo, 'segments': timeline}, ensure_ascii=False, indent=2), encoding='utf-8')
print(f'ASSEMBLED {flac_p} size={flac_p.stat().st_size} dur={cur:.3f}s in {time.time()-t0:.1f}s')
