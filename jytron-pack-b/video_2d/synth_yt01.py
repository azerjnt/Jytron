import json, os, subprocess, sys, tarfile, time, urllib.request, urllib.error, wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BANNED = {"cecily", "nadine", "ewan", "simon", "soren", "vincent"}
ENV = dict(l.split("=", 1) for l in Path("/home/bridgeuser/video-2d/.env").read_text().splitlines() if "=" in l)
KEY = ENV["PROXYAPI_KEY"].strip()
FF = "/home/bridgeuser/video-2d/tools/ffmpeg/ffmpeg"
OUT = Path("/home/bridgeuser/video-2d/yt01_vo")
OUT.mkdir(parents=True, exist_ok=True)

rows = json.loads(Path("/home/bridgeuser/jytron/video_2d/yt01_lines.json").read_text(encoding="utf-8"))
for lid, voice, _ in rows:
    if voice.lower() in BANNED:
        raise SystemExit(f"ABORT: banned voice {voice} on {lid}")

mode = sys.argv[1] if len(sys.argv) > 1 else "all"

def synth(item):
    lid, voice, text = item
    wav = OUT / f"{lid}_{voice}.wav"
    if wav.exists() and wav.stat().st_size > 4000:
        return (lid, "CACHED")
    body = {
        "model": "heygen/heygen-voice-1-turbo",
        "voice": voice,
        "input": text,
        "language": "tr",
        "response_format": "pcm",
        "expressiveness_boost": 1.0,
    }
    for att in range(4):
        try:
            req = urllib.request.Request(
                "https://api.proxyapi.ru/v1/audio/speech",
                data=json.dumps(body).encode("utf-8"),
                headers={"Authorization": "Bearer " + KEY, "Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=40) as r:
                pcm = r.read()
            if len(pcm) < 3000:
                raise RuntimeError(f"short pcm {len(pcm)}")
            with wave.open(str(wav), "wb") as wf:
                wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(44100); wf.writeframes(pcm)
            return (lid, f"OK:{len(pcm)}")
        except urllib.error.HTTPError as e:
            msg = e.read().decode("utf-8", "ignore")[:100]
            if e.code == 400:
                return (lid, f"400:{msg}")
            time.sleep(2 * (att + 1))
        except Exception as e:
            time.sleep(2 * (att + 1))
    return (lid, "FAIL")

t0 = time.time()
if mode.startswith("b"):
    # b0: 0..35, b1: 35..70, b2: 70..end
    bi = int(mode[1:])
    batch = rows[bi*35:(bi+1)*35]
    with ThreadPoolExecutor(max_workers=8) as ex:
        res = list(ex.map(synth, batch))
    ok = sum(1 for _, s in res if s.startswith("OK") or s == "CACHED")
    bad = [(n, s) for n, s in res if not (s.startswith("OK") or s == "CACHED")]
    print(f"BATCH={mode} OK={ok}/{len(batch)} BAD={bad} in {time.time()-t0:.1f}s", flush=True)
elif mode == "pack":
    tar_p = Path("/home/bridgeuser/video-2d/yt01_vo_flac.tar")
    wavs = sorted(OUT.glob("*.wav"))
    def to_flac(w):
        fl = OUT / (w.stem + ".flac")
        if not fl.exists() or fl.stat().st_size < 1000:
            subprocess.run([FF, "-y", "-v", "error", "-i", str(w), "-c:a", "flac", "-compression_level", "5", str(fl)], check=True)
        return fl
    with ThreadPoolExecutor(max_workers=4) as ex:
        flacs = list(ex.map(to_flac, wavs))
    with tarfile.open(tar_p, "w") as tf:
        for fl in sorted(flacs):
            tf.add(fl, arcname=fl.name)
    print(f"PACK_OK files={len(flacs)} size={tar_p.stat().st_size}B in {time.time()-t0:.1f}s", flush=True)
