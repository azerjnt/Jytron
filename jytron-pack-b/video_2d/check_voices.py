import json, urllib.request, urllib.error
from pathlib import Path
ENV = dict(l.split('=',1) for l in Path('/home/bridgeuser/video-2d/.env').read_text().splitlines() if '=' in l)
KEY = ENV['PROXYAPI_KEY'].strip()
for url in ['https://api.proxyapi.ru/v1/models', 'https://api.proxyapi.ru/v1/models/heygen/heygen-voice-1-turbo', 'https://api.proxyapi.ru/v1/audio/voices']:
    try:
        req = urllib.request.Request(url, headers={'Authorization':'Bearer '+KEY})
        with urllib.request.urlopen(req, timeout=15) as r:
            txt = r.read().decode('utf-8','ignore')
        if 'models' in url and 'heygen' not in url:
            d = json.loads(txt)
            items = [m for m in d.get('data', d if isinstance(d,list) else []) if 'heygen' in str(m).lower()]
            print(url, '200 heygen_count=', len(items), json.dumps(items)[:1500])
        else:
            print(url, '200 len=', len(txt), txt[:1500])
    except urllib.error.HTTPError as e:
        print(url, 'HTTP', e.code, e.read().decode('utf-8','ignore')[:300])
    except Exception as e:
        print(url, 'EXC', e)
