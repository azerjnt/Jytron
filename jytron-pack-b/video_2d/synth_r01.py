import base64, concurrent.futures, json, os, shutil, subprocess, sys, tarfile, time, urllib.request
from pathlib import Path

B64 = "W3siaWQiOiIwMDEiLCJ2b2ljZSI6Imh1Z2giLCJ0ZXh0IjoiU2FhdCBkw7ZydCBvbiBpa2kuIFlhxJ9tdXIgYWx0xLFuZGFzxLFuLiJ9LHsiaWQiOiIwMDIiLCJ2b2ljZSI6Imh1Z2giLCJ0ZXh0IjoiQ2ViaW5kZSBvbiBiaXIgcGVuaS4gVGFtIGJpciBwZW5pIGVrc2lrISJ9LHsiaWQiOiIwMDMiLCJ2b2ljZSI6Imh1Z2giLCJ0ZXh0IjoiRmVuZXIgecO8esO8bmRlIHBhdGzEsXlvci4ifSx7ImlkIjoiMDA0Iiwidm9pY2UiOiJ3ZXN0b24iLCJ0ZXh0IjoiS8SxcMSxcmRhbWEhIEJ1IGVrbWVrIG9uIGlraSBwZW5pLiBZYW5pIGlwISJ9LHsiaWQiOiIwMDUiLCJ2b2ljZSI6Imh1Z2giLCJ0ZXh0Ijoiw5zDpyBoYWZ0YSDDtm5jZS4gQmluIHNla2l6IHnDvHogb24gYmXFnywgTG9uZHJhLiDDnMOnIGt1cmFsIHZhci4ifSx7ImlkIjoiMDA2Iiwidm9pY2UiOiJodWdoIiwidGV4dCI6IkJpcjogQmlyIHNvbXVuIG9uIGlraSBwZW5pLiBCaXIgZ8O8bmzDvGsgbWFhxZ8uIn0seyJpZCI6IjAwNyIsInZvaWNlIjoiaHVnaCIsInRleHQiOiLEsGtpOiBPbiBiaXIgcGVuaSBrw7zDp8O8ayBzdcOnLiBPbiBpa2kgcGVuaSBpZGFtISJ9LHsiaWQiOiIwMDgiLCJ2b2ljZSI6Imh1Z2giLCJ0ZXh0Ijoiw5zDpzogS8SxcsSxayBzb211bmxhciBkw7ZydHRlIGFya2Egc2VwZXRlIGF0xLFsxLFyLiBCZWvDp2kgZMO2cnQgb25kYSBkw7ZuZXIuIn0seyJpZCI6IjAwOSIsInZvaWNlIjoiaHVnaCIsInRleHQiOiJTZW4gZsSxcsSxbsSxbiDDp8SxcmHEn8Sxc8Sxbi4gQcOnxLHEn8SxIGlsayBnZWNlIGJ1bGR1biEifSx7ImlkIjoiMDEwIiwidm9pY2UiOiJicmFtIiwidGV4dCI6IkvEsXLEsWsgc29tdW51IGlraXllIGLDtmxlcnNlbSwgaGVyIHlhcsSxbSBhbHTEsSBwZW5pISJ9LHsiaWQiOiIwMTEiLCJ2b2ljZSI6Imh1Z2giLCJ0ZXh0IjoixLBkYW0gc8SxbsSxcsSxbsSxbiB5YXLEsXPEsSEgT24gc2VraXogc2FiYWggdGVrIGVrc2lrIHlvay4ifSx7ImlkIjoiMDEyIiwidm9pY2UiOiJodWdoIiwidGV4dCI6IkvDvMOnw7xrIGthcmRlxZ9pbiBLbGFyYSwgw7zDpyBheWTEsXIgaWxrIGtleiBzxLFjYWsgZWttZWsgeWl5b3IuIn0seyJpZCI6IjAxMyIsInZvaWNlIjoiZmVsaWNpdHkiLCJ0ZXh0IjoiQcSfYWJleSwgYnVnw7xuIGRlIHPEsWNhayEgQXJ0xLFrIMO8xZ/DvG3DvHlvcnVtLiJ9LHsiaWQiOiIwMTQiLCJ2b2ljZSI6Imh1Z2giLCJ0ZXh0IjoiT24gZG9rdXp1bmN1IHNhYmFoIGdlcsOnZWsgbWF0ZW1hdGlrIHZ1cmR1LiJ9LHsiaWQiOiIwMTUiLCJ2b2ljZSI6Imh1Z2giLCJ0ZXh0IjoiQmluIHNla2l6IHnDvHogb24gYmXFnyBUYWjEsWwgWWFzYXPEsSDDp8Sxa3TEsS4gVW4gaWtpeWUga2F0bGFuZMSxISJ9LHsiaWQiOiIwMTYiLCJ2b2ljZSI6ImtpZXJhbiIsInRleHQiOiJCdWfDvG5kZW4gc29ucmEgeWFyxLFtIHNvbXVuIGJpbGUgb24gaWtpIHBlbmkhIn0seyJpZCI6IjAxNyIsInZvaWNlIjoiaHVnaCIsInRleHQiOiJHZXLDp2VrIHZlcmk6IE9uIGlraSBwZW5pIHPEsW7EsXLEsSBiaW4gaWtpIHnDvHogeWV0bWnFnyBiZcWfdGVuIGJlcmksIGJlxZ8gecO8eiBrxLFyayB5xLFsZMSxciBnw7xuY2VsbGVubWVtacWfdGkhIn0seyJpZCI6IjAxOCIsInZvaWNlIjoiaHVnaCIsInRleHQiOiLEsGtpIHnDvHogeWlybWkgc3XDp2EgaWRhbSB2YXJkxLEuIEbEsXLEsW5jxLEgZGVmdGVyaSBhw6d0xLE6IE9uIHNla2l6IGfDvG5kZSB0YW0gecO8eiBzZWtpeiBwZW5pISJ9LHsiaWQiOiIwMTkiLCJ2b2ljZSI6Imh1Z2giLCJ0ZXh0IjoiRsSxcsSxbmPEsSBiZWvDp2l5aSBkZcSfaWwsIE3DvGZldHRpxZ8gSGV5bOKAmWkgw6dhxJ/EsXJkxLEuIn0seyJpZCI6IjAyMCIsInZvaWNlIjoibHVjaWFuIiwidGV4dCI6Ilpla2kgw6dvY3VrLiBZw7x6IHNla2l6IHBlbmksIHPEsW7EsXLEsW4gZG9rdXoga2F0xLEuIn0seyJpZCI6IjAyMSIsInZvaWNlIjoibHVjaWFuIiwidGV4dCI6IllhcsSxbiBhc8SxbMSxcnPEsW4uIEFtYSBkYWhhIGl5aSBiaXIgacWfaW0gdmFyLiJ9LHsiaWQiOiIwMjIiLCJ2b2ljZSI6Imx1Y2lhbiIsInRleHQiOiJLYXLFn8SxZGFraSDDvMOnIHVzdGEgeWFzYWsgYnJvxZ/DvHIgYmFzxLF5b3IuIEFuYWh0YXLEsSB2ZXIuIn0seyJpZCI6IjAyMyIsInZvaWNlIjoibHVjaWFuIiwidGV4dCI6IkRvc3lhbsSxIHlha2F5xLFtLiBFbGxpIMWfaWxpbiB2ZSBrYXJkZcWfaW5lIGRva3RvciEifSx7ImlkIjoiMDI0Iiwidm9pY2UiOiJodWdoIiwidGV4dCI6Ikxpc3RleWUgYmFrxLF5b3JzdW4uIEthbsSxbiBkb251eW9yISJ9LHsiaWQiOiIwMjUiLCJ2b2ljZSI6Imh1Z2giLCJ0ZXh0Ijoiw5zDp8O8IGRlIEtsYXJh4oCZeWEgaGVyIGvEscWfIGJhdHRhbml5ZSBnZXRpcmVuIG1hc3VtIGJhYmFsYXIhIn0seyJpZCI6IjAyNiIsInZvaWNlIjoiYnJhbSIsInRleHQiOiJPbmxhcsSxIHZlcmVtZW0hIEJhxZ9rYSB5b2wgeW9rIG11PyEifSx7ImlkIjoiMDI3Iiwidm9pY2UiOiJsdWNpYW4iLCJ0ZXh0IjoiUmVkZGVkZXJzZW4gc2VuIG1haGtlbWV5ZS4gS2xhcmEgeWFyxLFuIHlldGltaGFuZXllLiJ9LHsiaWQiOiIwMjgiLCJ2b2ljZSI6Imh1Z2giLCJ0ZXh0IjoixZ5pbcWfZWsgw6dha8SxeW9yLiBNYXNhZGEgYW5haHRhciB2ZSBrxLFybcSxesSxIG3DvGjDvHIuIn0seyJpZCI6IjAyOSIsInZvaWNlIjoiaHVnaCIsInRleHQiOiJDYW1kYW4gS2xhcmEga8O8w6fDvGsgZWxpeWxlIHNhbmEgYmFrxLF5b3IuIn0seyJpZCI6IjAzMCIsInZvaWNlIjoibHVjaWFuIiwidGV4dCI6IlNlw6dpbWluaSB5YXAgw6dvY3VrLiDDnMOnIHNhbml5ZW4gdmFyLiJ9LHsiaWQiOiIwMzEiLCJ2b2ljZSI6Imh1Z2giLCJ0ZXh0IjoiQTogxLBzaW1sZXJpIHZlci4gS2xhcmEga3VydHVsc3VuLCDDvMOnIGJhYmEgeWFuc8Sxbi4ifSx7ImlkIjoiMDMyIiwidm9pY2UiOiJodWdoIiwidGV4dCI6IkI6IFR1dHVrbGFuLiDDnMOnIGFpbGV5aSBrb3J1LCBLbGFyYSB5YWxuxLF6IGthbHPEsW4hIn0seyJpZCI6IjAzMyIsInZvaWNlIjoiaHVnaCIsInRleHQiOiJZb3J1bWxhcmEgQSB5YSBkYSBCIHlheiEgxLBraW5jaSBiw7Zsw7xtIHNlw6dpbWlubGUgYmHFn2xheWFjYWsuIn1d"
rows = json.loads(base64.b64decode(B64).decode())
ENV = dict(l.split('=', 1) for l in Path('/home/bridgeuser/video-2d/.env').read_text().splitlines() if '=' in l and not l.strip().startswith('#'))
KEY = ENV['PROXYAPI_KEY'].strip().strip('"').strip("'")
FF = next((p for p in ['/home/bridgeuser/video-2d/tools/ffmpeg/ffmpeg', '/home/bridgeuser/video-2d/tools/ffmpeg', shutil.which('ffmpeg') or ''] if p and os.path.isfile(p)), 'ffmpeg')
OUT = Path('/home/bridgeuser/video-2d/r01_vo'); OUT.mkdir(parents=True, exist_ok=True)
only = set(sys.argv[1:])

def one(r):
    cid = r['id']
    if only and cid not in only: return cid
    fp = OUT / f'{cid}.flac'
    if fp.exists() and fp.stat().st_size > 2000 and not only: return cid
    body = json.dumps({
        'model': 'heygen/heygen-voice-1-turbo',
        'voice': r['voice'],
        'input': r['text'],
        'language': 'tr',
        'response_format': 'pcm',
    }).encode()
    for att in range(4):
        try:
            req = urllib.request.Request('https://api.proxyapi.ru/v1/audio/speech', data=body,
                headers={'Authorization': f'Bearer {KEY}', 'Content-Type': 'application/json'})
            with urllib.request.urlopen(req, timeout=45) as resp:
                pcm = resp.read()
            if len(pcm) < 2000: raise RuntimeError(f'short pcm {len(pcm)}')
            subprocess.run([FF, '-y', '-loglevel', 'error', '-f', 's16le', '-ar', '44100', '-ac', '1',
                            '-i', 'pipe:0', '-ar', '48000', '-c:a', 'flac', str(fp)], input=pcm, check=True)
            return cid
        except Exception as e:
            if att == 3: raise
            time.sleep(1.5 * (att + 1))

t0 = time.time()
with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
    done = list(ex.map(one, rows))
tar_p = Path('/home/bridgeuser/video-2d/r01_vo_flac.tar')
with tarfile.open(tar_p, 'w') as tf:
    for r in rows:
        fp = OUT / f"{r['id']}.flac"
        if fp.exists(): tf.add(fp, arcname=f"{r['id']}.flac")
print(f"R01_SYNTH_DONE ok={len(done)} tar={tar_p.name} bytes={tar_p.stat().st_size} elapsed={time.time()-t0:.1f}s")
