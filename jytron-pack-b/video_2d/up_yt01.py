import urllib.request, urllib.error, time
from pathlib import Path
URI = 'https://www.googleapis.com/upload/drive/v3/files?uploadType=resumable&supportsAllDrives=True&upload_id=AEM5jnHg2o6vI5CM0mSflBwl-7XQcifJSyAlzzJ7nvmBgXbCH47GlTwCK3OXsTGCshMspfFrXQPlHIUtvSazE6gJTsTQGmWa3ud46Mrm8K6f5A&session_crd=AHSoBRXgNGemtthAS0EV59ZdwFeJ14JXny3NEoadiVEGpmvqbHOjeaX8DXHo5tLu99819gAHy4MI9_jwCyA&upload_protocol=resumable'
data = Path('/home/bridgeuser/video-2d/yt01_vo_flac.tar').read_bytes()
total, chunk = len(data), 4*1024*1024
off = 0
# Query offset
try:
    qr = urllib.request.Request(URI, method='PUT', headers={'X-Goog-Upload-Command': 'query', 'Content-Length': '0'})
    with urllib.request.urlopen(qr, timeout=20) as r:
        off = int(r.headers.get('X-Goog-Upload-Size-Received', '0'))
except Exception as e:
    print('QERR', e)
print('START', off, total, flush=True)
body = ''
while off < total:
    part = data[off:off+chunk]
    cmd = 'upload, finalize' if off+len(part) >= total else 'upload'
    for att in range(3):
        try:
            req = urllib.request.Request(URI, data=part, method='PUT', headers={'X-Goog-Upload-Offset': str(off), 'X-Goog-Upload-Command': cmd, 'X-Goog-Upload-Total-Size': str(total), 'Content-Length': str(len(part))})
            with urllib.request.urlopen(req, timeout=60) as r:
                st = r.headers.get('X-Goog-Upload-Status'); body = r.read().decode('utf-8','ignore')
            break
        except Exception as e:
            print('RETRY', att, e, flush=True); time.sleep(2)
    else:
        raise SystemExit(2)
    off += len(part); print(f'OK {off}/{total} {st}', flush=True)
print('BODY:', body[:400])
