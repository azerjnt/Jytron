import concurrent.futures, json, os, shutil, subprocess, tarfile, time, urllib.request
from pathlib import Path

ENV = dict(l.split('=', 1) for l in Path('/home/bridgeuser/video-2d/.env').read_text().splitlines() if '=' in l and not l.strip().startswith('#'))
KEY = ENV['PROXYAPI_KEY'].strip().strip('"').strip("'")
FF = next((p for p in ['/home/bridgeuser/video-2d/tools/ffmpeg/ffmpeg', '/home/bridgeuser/video-2d/tools/ffmpeg', shutil.which('ffmpeg') or ''] if p and os.path.isfile(p)), 'ffmpeg')
OUT = Path('/home/bridgeuser/video-2d/r03_vo'); OUT.mkdir(parents=True, exist_ok=True)
ITEMS = [["001", "bram", "[whispers] Dört milyon sekiz yüz bin mi?!"], ["002", "bram", "[panicked] Olamaz, cebimde sadece altmış lira var!"], ["003", "hugh", "Aynı günün sabahı. Saat sekiz."], ["004", "bram", "[confused] Kırk beş lira mı? Gözüm mü bozuldu ya?"], ["005", "bram", "Saat seksen lira."], ["006", "bram", "[curious] Telefon altı bin beş yüz. Allah Allah, uykusuzluktan herhalde."], ["007", "bram", "[sighs] Kart sıfır. Cepte son altmış lira. Maaş yarına kaldı, bugün idare ederiz."], ["008", "hugh", "Beş saat sonra, ofiste."], ["009", "weston", "[sarcastic] Kaan, bu saat hâlâ çalışıyor mu? Pazardan elli liraya mı aldın?"], ["010", "weston", "[confident] Bak buna. İki yüz bin lira. İsviçre’den."], ["011", "rory", "[excited] Vay be, müdürüm çok şık duruyor."], ["012", "bram", "[surprised] Bin iki yüz lira mı?"], ["013", "weston", "[cold] Ne dedin sen?"], ["014", "rory", "[nervous] İki yüz bin dedi oğlum, duymadın mı?"], ["015", "bram", "[nervous] Şey, çok şık duruyor dedim müdürüm."], ["016", "weston", "[cold] İşine bak. Arka depoyu topla, beş buçukta çıkabilirsin."], ["017", "weston", "Ben saat altıda Vefa Eskici’ye uğrayacağım. Odama eski bir tablo bakıyorum."], ["018", "rory", "[whispers] Oğlum delirdin mi? Adama niye bin iki yüz dedin?"], ["019", "bram", "[serious] Haklı. Ya uyduruyorum, ya da bu gözler gerçekten doğru söylüyor."], ["020", "hugh", "Depoyu bitirdin. Saat beşi kırk beş geçe, Vefa Eskici’nin önündesin."], ["021", "bram", "Cezve iki yüz."], ["022", "bram", "[surprised] Radyo beş yüz. Kâğıtta da beş yüz!"], ["023", "bram", "[surprised] Bu da mı sahte?! Yüz yirmi lira!"], ["024", "bram", "[happy] Müdürün iki yüz binlik saati harbiden bin iki yüzmüş!"], ["025", "gareth", "[warm] Hoş geldin evladım, bak bakalım. Arka kutudakiler hep yüz lira."], ["026", "bram", "On beş. Otuz. Burası boş."], ["028", "bram", "[whispers] Dört milyon sekiz yüz bin mi?!"], ["029", "bram", "[panicked] Olamaz, cebimde sadece altmış lira var!"], ["030", "bram", "[nervous] Usta, şu eski çizik tablo kaç lira?"], ["031", "gareth", "Kutu yüz lira oğlum. Düz yüz."], ["032", "bram", "Bende altmış var. Kırk lirasını yarın getirsem?"], ["033", "gareth", "[softly] Kusura bakma, veresiye yok. Git çek gel, burada duruyor."], ["034", "bram", "[panicked] Kartım sıfır! Burak’ı arayayım, kırk lira göndersin!"], ["035", "hugh", "Tam o an saat altı oldu. Kapı zili çaldı."], ["036", "weston", "[sarcastic] Kaan? Hurda mı topluyorsun?"], ["037", "bram", "[nervous] Müdürüm."], ["038", "weston", "[curious] Dur bakayım. Çerçevesi fena değilmiş, benim odaya gider."], ["039", "weston", "Usta, ben buna iki yüz lira veririm."], ["040", "gareth", "Önce bu genç baktı beyefendi. Ama kırk lirası eksik."], ["041", "weston", "[confident] İki yüz mü dedim? Al, üç yüz olsun. Önemli olan keyif. Ver bana usta."], ["042", "bram", "[panicked] Üç yüz mü?! Tablo dört milyon sekiz yüz bin!"], ["043", "weston", "[cold] Uzat bakalım Kaan. Mesai bitti."], ["044", "hugh", "[serious] Üç saniyen var!"], ["045", "hugh", "A: Altı bin beş yüz liralık telefonunu rehin bırak, yarın beş yüz vereceğim de. Ama patronun bir şey olduğunu anlayabilir!"], ["046", "hugh", "B: Salim Usta’ya gerçeği söyle, yarı yarıya ortak olalım de. Ya inanmazsa ya da seni kovup tabloyu kendi alırsa?"], ["047", "hugh", "[excited] Yorumlara A ya da B yaz! İkinci bölüm seçiminle başlayacak."]]

def do_one(it):
    cid, v, txt = it
    fp = OUT / f'{cid}.flac'
    if fp.exists() and fp.stat().st_size > 4000:
        return (cid, 'skip', fp.stat().st_size)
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
            tmp = OUT / f'{cid}.tmp.flac'
            subprocess.run([FF, '-y', '-loglevel', 'error', '-f', 's16le', '-ar', '44100', '-ac', '1',
                            '-i', 'pipe:0', '-ar', '48000', '-c:a', 'flac', str(tmp)], input=pcm, check=True)
            tmp.replace(fp)
            return (cid, 'ok', fp.stat().st_size)
        except Exception as e:
            last_err = str(e)
            time.sleep(1.5 * (att + 1))
    raise RuntimeError(f'{cid} failed: {last_err}')

t0 = time.time()
done = []
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
    for res in ex.map(do_one, ITEMS):
        done.append(res)
tp = Path('/home/bridgeuser/video-2d/r03_vo_flac.tar')
with tarfile.open(tp, 'w') as tf:
    for cid, _, _ in ITEMS:
        tf.add(OUT / f'{cid}.flac', arcname=f'{cid}.flac')
ok_n = sum(1 for _, s, _ in done if s == 'ok')
sk_n = sum(1 for _, s, _ in done if s == 'skip')
print(f'R03_SYNTH_DONE total={len(done)} ok={ok_n} skip={sk_n} tar_bytes={tp.stat().st_size} elapsed={time.time()-t0:.1f}s')
