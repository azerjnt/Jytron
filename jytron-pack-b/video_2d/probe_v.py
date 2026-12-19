import json, urllib.request, urllib.error
from pathlib import Path
ENV = dict(l.split('=',1) for l in Path('/home/bridgeuser/video-2d/.env').read_text().splitlines() if '=' in l)
KEY = ENV['PROXYAPI_KEY'].strip()
for body in [
    {'model':'heygen/heygen-voice-1-turbo','voice':'__invalid_voice_xyz__','input':'a','language':'tr','response_format':'pcm'},
    {'model':'heygen/heygen-voice-1-turbo','voice':'nadine','input':'a','language':'tr','response_format':'pcm','__bad_field__':1},
]:
    try:
        req = urllib.request.Request('https://api.proxyapi.ru/v1/audio/speech', data=json.dumps(body).encode(),
            headers={'Authorization':'Bearer '+KEY,'Content-Type':'application/json'})
        with urllib.request.urlopen(req, timeout=15) as r:
            print('200', len(r.read()))
    except urllib.error.HTTPError as e:
        print('HTTP', e.code, e.read().decode('utf-8','ignore')[:2000])
