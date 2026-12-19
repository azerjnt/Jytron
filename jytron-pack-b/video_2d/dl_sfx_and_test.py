import json, os, struct, subprocess, tempfile, time, urllib.parse, urllib.request, wave
from pathlib import Path

ROOT = Path("/home/bridgeuser/video-2d")
FFMPEG = str(ROOT / "tools/ffmpeg/ffmpeg")
CHROME = str(ROOT / "tools/chrome/chrome-headless-shell-linux-arm64/chrome-headless-shell")
SFX_RAW = ROOT / "sfx/raw"
SFX_WAV = ROOT / "sfx/wav"
SFX_RAW.mkdir(parents=True, exist_ok=True)
SFX_WAV.mkdir(parents=True, exist_ok=True)

# Verified Openverse commercial-safe CC0 / CC BY Freesound previews
ITEMS = [
    ("btn_click_a", "https://cdn.freesound.org/previews/188/188388_3501487-hq.mp3", "https://freesound.org/s/188388/", "Mid-High Tone Button Click", "wubitog", "CC0 1.0"),
    ("btn_click_b", "https://cdn.freesound.org/previews/647/647631_14138998-hq.mp3", "https://freesound.org/s/647631/", "button_ click_sound.m4a", "NorthernElevatorFan1", "CC0 1.0"),
    ("elev_ding_a", "https://cdn.freesound.org/previews/514/514865_6142149-hq.mp3", "https://freesound.org/s/514865/", "Elevator Ping 02.wav", "MATRIXXX_", "CC0 1.0"),
    ("elev_ding_b", "https://cdn.freesound.org/previews/514/514864_6142149-hq.mp3", "https://freesound.org/s/514864/", "Elevator Ping 03.wav", "MATRIXXX_", "CC0 1.0"),
    ("elev_door_close", "https://cdn.freesound.org/previews/257/257902_2792951-hq.mp3", "https://freesound.org/s/257902/", "elevator door close 3", "Yoyodaman234", "CC0 1.0"),
    ("clock_tick", "https://cdn.freesound.org/previews/408/408741_7707368-hq.mp3", "https://freesound.org/s/408741/", "Alarm clock ticking.wav", "straget", "CC0 1.0"),
    ("paper_unfold", "https://cdn.freesound.org/previews/547/547980_2891553-hq.mp3", "https://freesound.org/s/547980/", "Paper Unfolding Quickly", "coolernow123", "CC0 1.0"),
    ("note_open", "https://cdn.freesound.org/previews/711/711853_365075-hq.mp3", "https://freesound.org/s/711853/", "opening_note", "dalexgray", "CC0 1.0"),
    ("cash_bell", "https://cdn.freesound.org/previews/91/91924_634166-hq.mp3", "https://freesound.org/s/91924/", "Till With Bell.wav", "Benboncan", "CC BY 4.0"),
    ("soft_ding", "https://cdn.freesound.org/previews/394/394795_6887623-hq.mp3", "https://freesound.org/s/394795/", "Ding.wav", "LanooskiProduction", "CC0 1.0"),
    ("cup_tap", "https://cdn.freesound.org/previews/368/368613_3302499-hq.mp3", "https://freesound.org/s/368613/", "cup_02.wav", "Nightflame", "CC0 1.0"),
    ("key_insert", "https://cdn.freesound.org/previews/632/632483_3008343-hq.mp3", "https://freesound.org/s/632483/", "Inserting a key into a steel padlock (Take A)", "ani_music", "CC0 1.0"),
    ("key_click", "https://cdn.freesound.org/previews/632/632485_3008343-hq.mp3", "https://freesound.org/s/632485/", "Opening a steel padlock shackle (Take A)", "ani_music", "CC0 1.0"),
    ("airport_amb", "https://cdn.freesound.org/previews/680/680664_14164674-hq.mp3", "https://freesound.org/s/680664/", "Airport Terminal Ambience", "wesleywestmusic", "CC0 1.0"),
    ("suitcase_roll", "https://cdn.freesound.org/previews/423/423705_8455865-hq.mp3", "https://freesound.org/s/423705/", "Rolling suitcase 2", "Aurelon", "CC0 1.0"),
    ("footsteps", "https://cdn.freesound.org/previews/251/251435_4510103-hq.mp3", "https://freesound.org/s/251435/", "STEPS IN CORRIDOR.wav", "colo777", "CC0 1.0"),
    ("bgm_intrigue", "https://cdn.freesound.org/previews/569/569642_2346185-hq.mp3", "https://freesound.org/s/569642/", "Pizzicato Intrigue.wav", "younoise", "CC0 1.0"),
    ("bgm_pizz", "https://cdn.freesound.org/previews/529/529008_11030713-hq.mp3", "https://freesound.org/s/529008/", "Short Pizzicato Song", "DanJFilms", "CC0 1.0"),
    ("bgm_lofi", "https://cdn.freesound.org/previews/629/629147_12574855-hq.mp3", "https://freesound.org/s/629147/", "Chill Lofi Melody Loop 95 BPM.wav", "holizna", "CC0 1.0"),
]

def measure_wav(path):
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        n = wf.getnframes()
        raw = wf.readframes(n)
    s = struct.unpack(f"<{n}h", raw)
    pk = 0
    pk_i = 0
    # scan in 1ms steps for speed
    step = max(1, sr // 1000)
    for i in range(0, n, step):
        v = abs(s[i])
        if v > pk:
            pk = v
            pk_i = i
    thresh = pk * 0.25
    atk_i = 0
    for i in range(0, n, step):
        if abs(s[i]) >= thresh:
            atk_i = i
            break
    rms = (sum(x*x for x in s[::step]) / max(1, len(s[::step]))) ** 0.5
    return {
        "dur": round(n / sr, 3),
        "peak_s": round(pk_i / sr, 3),
        "attack_s": round(atk_i / sr, 3),
        "peak_db": round(20 * __import__("math").log10(max(1, pk) / 32768.0), 1),
        "rms_db": round(20 * __import__("math").log10(max(1, rms) / 32768.0), 1),
    }

manifest = {}
credits = [
    "# Ses ve Font Lisans / Atıf Kayıtları (CREDITS.md)",
    "",
    "Tüm harici ses efektleri ve müzik parçaları Openverse Audio API (ticari kullanıma uygun `CC0` / `CC BY` filtresi) üzerinden Freesound kaynaklarından alınmıştır. Sentetik sinüs bip veya jenerik whoosh kullanılmamıştır.",
    "",
    "| Anahtar | Başlık | Üretici | Lisans | Kaynak Sayfası |",
    "| :--- | :--- | :--- | :--- | :--- |",
]

for key, url, page, title, creator, lic in ITEMS:
    mp3 = SFX_RAW / f"{key}.mp3"
    wav = SFX_WAV / f"{key}.wav"
    if not mp3.exists():
        subprocess.run(["curl", "-fL", "--retry", "3", "-sS", "-o", str(mp3), url], check=True, timeout=60)
    if not wav.exists():
        ch = "2" if key.startswith("bgm_") else "1"
        subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-i", str(mp3), "-ar", "48000", "-ac", ch, "-c:a", "pcm_s16le", str(wav)], check=True, timeout=60)
    if key.startswith("bgm_"):
        with wave.open(str(wav), "rb") as wf:
            info = {"dur": round(wf.getnframes() / wf.getframerate(), 3), "channels": wf.getnchannels()}
    else:
        info = measure_wav(wav)
    manifest[key] = {"wav": str(wav), "page": page, "title": title, "creator": creator, "license": lic, **info}
    credits.append(f"| `{key}` | {title} | {creator} | {lic} | {page} |")
    print(f"SFX {key:16} {info}", flush=True)

credits += [
    "",
    "## Font",
    "- **Nunito** (Vernon Adams, Cyreal, Jacques Le Bailly) — SIL Open Font License (OFL 1.1) — https://fonts.google.com/specimen/Nunito",
    "",
    "## Seslendirme (TTS)",
    "- **HeyGen Voice 1 Turbo** (`heygen/heygen-voice-1-turbo`) — ProxyAPI üzerinden üretildi; 4 ses: `gareth` (anlatıcı), `ewan` (kiracı), `hugh` (mühendis), `nadine` (psikolog).",
    "",
]
(ROOT / "sfx/manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
(ROOT / "CREDITS.md").write_text("\n".join(credits), encoding="utf-8")

# Quick chrome-headless-shell CDP smoke + speed benchmark (5 frames 1080x1920 Canvas 2D)
test_mjs = ROOT / "engine/_bench_chrome.mjs"
test_mjs.write_text(r'''
import {spawn} from 'node:child_process';
import {createServer} from 'node:http';
import {readFileSync} from 'node:fs';
import {mkdtemp, rm, writeFile} from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';

const chrome = '/home/bridgeuser/video-2d/tools/chrome/chrome-headless-shell-linux-arm64/chrome-headless-shell';
const fontPath = '/home/bridgeuser/video-2d/tools/fonts/Nunito-Var.ttf';

const html = `<!doctype html><html><head><meta charset="utf-8"><style>
@font-face{font-family:'Nunito';src:url('/font.ttf') format('truetype');font-weight:100 900;font-style:normal;}
html,body{margin:0;padding:0;overflow:hidden;background:#000}canvas{display:block}
</style></head><body><canvas id="c" width="1080" height="1920"></canvas><script>
const c=document.getElementById('c'), g=c.getContext('2d');
window.renderFrame = (f) => {
  g.fillStyle = '#efe2c8'; g.fillRect(0,0,1080,1920);
  g.fillStyle = '#43291c';
  for(let i=0;i<60;i++){ g.beginPath(); g.arc(100+(i*73+f*9)%900, 200+(i*131)%1500, 35, 0, 7); g.fill(); }
  g.font = '900 92px Nunito, sans-serif'; g.textAlign='center';
  g.lineWidth=14; g.strokeStyle='#141414'; g.strokeText('ĞÜŞİÖÇğüşiöç ' + f, 540, 1340);
  g.fillStyle='#fff'; g.fillText('ĞÜŞİÖÇğüşiöç ' + f, 540, 1340);
  return true;
};
document.fonts.ready.then(() => { window.READY = true; });
</script></body></html>`;

const srv = createServer((req, res) => {
  if (req.url === '/font.ttf') { res.writeHead(200, {'content-type':'font/ttf'}); res.end(readFileSync(fontPath)); return; }
  res.writeHead(200, {'content-type':'text/html; charset=utf-8'}); res.end(html);
});
await new Promise(r => srv.listen(0, '127.0.0.1', r));
const port = srv.address().port;
const prof = await mkdtemp(path.join(os.tmpdir(), 'ch2d-'));
const flags = ['--headless=new', '--no-sandbox', '--disable-setuid-sandbox', '--disable-dev-shm-usage',
  '--disable-gpu', '--use-gl=angle', '--use-angle=swiftshader-webgl', '--enable-unsafe-swiftshader',
  `--user-data-dir=${prof}`, '--remote-debugging-port=0', '--hide-scrollbars', '--mute-audio',
  '--window-size=1080,1920', 'about:blank'];
const br = spawn(chrome, flags, {stdio: ['ignore','pipe','pipe']});
let errBuf = ''; br.stderr.on('data', d => { errBuf += d.toString(); });
let target = null;
for (let i = 0; i < 60 && !target; i++) {
  await new Promise(r => setTimeout(r, 200));
  try {
    const dp = readFileSync(path.join(prof, 'DevToolsActivePort'), 'utf8').split('\n')[0].trim();
    const list = await (await fetch(`http://127.0.0.1:${dp}/json/list`)).json();
    target = list.find(t => t.type === 'page');
  } catch {}
}
if (!target) { console.error('NO TARGET:', errBuf.slice(0, 800)); br.kill('SIGKILL'); srv.close(); process.exit(1); }
const ws = new WebSocket(target.webSocketDebuggerUrl);
await new Promise(r => ws.addEventListener('open', r));
let id = 1; const wait = new Map();
ws.addEventListener('message', e => { const m = JSON.parse(e.data); if (m.id && wait.has(m.id)) { wait.get(m.id)(m); wait.delete(m.id); } });
const send = (m, p={}) => new Promise(r => { const i=id++; wait.set(i, r); ws.send(JSON.stringify({id:i, method:m, params:p})); });
const ev = async expr => (await send('Runtime.evaluate', {expression: expr, awaitPromise: true, returnByValue: true})).result.result.value;
await send('Runtime.enable'); await send('Page.enable');
await send('Emulation.setDeviceMetricsOverride', {width:1080, height:1920, deviceScaleFactor:1, mobile:false});
await send('Page.navigate', {url: `http://127.0.0.1:${port}/`});
for (let i=0;i<80;i++) { if (await ev('window.READY===true').catch(()=>false)) break; await new Promise(r=>setTimeout(r,100)); }
const fontsLoaded = await ev('[...document.fonts].filter(f=>f.status==="loaded").map(f=>f.family+":"+f.weight)');
console.log('FONTS_LOADED:', fontsLoaded);

const t0 = Date.now();
for (let f=0; f<5; f++) {
  await ev(`renderFrame(${f})`);
  const s = await send('Page.captureScreenshot', {format: 'jpeg', quality: 92});
  if (f===0) await writeFile('/home/bridgeuser/video-2d/out/bench_cdp.jpg', Buffer.from(s.result.data, 'base64'));
}
const dtJpg = (Date.now() - t0) / 5;

const t1 = Date.now();
for (let f=0; f<5; f++) {
  const du = await ev(`(renderFrame(${f}), document.getElementById('c').toDataURL('image/png'))`);
  if (f===0) await writeFile('/home/bridgeuser/video-2d/out/bench_png.png', Buffer.from(du.split(',')[1], 'base64'));
}
const dtPng = (Date.now() - t1) / 5;

const t2 = Date.now();
for (let f=0; f<5; f++) {
  const du = await ev(`(renderFrame(${f}), document.getElementById('c').toDataURL('image/jpeg', 0.94))`);
  if (f===0) await writeFile('/home/bridgeuser/video-2d/out/bench_cjpg.jpg', Buffer.from(du.split(',')[1], 'base64'));
}
const dtCJpg = (Date.now() - t2) / 5;

console.log(`BENCH ms/frame: cdp_jpg=${dtJpg.toFixed(1)}, canvas_png=${dtPng.toFixed(1)}, canvas_jpg=${dtCJpg.toFixed(1)}`);
br.kill('SIGKILL'); srv.close();
await rm(prof, {recursive:true, force:true}).catch(()=>{});
process.exit(0);
''')

print("=== Testing chrome-headless-shell CDP ===", flush=True)
r = subprocess.run(["node", str(test_mjs)], capture_output=True, text=True, timeout=60)
print("RC:", r.returncode)
print(r.stdout)
if r.stderr:
    print("STDERR:", r.stderr[:800])
