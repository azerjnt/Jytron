import urllib.request
from pathlib import Path
URI = 'https://www.googleapis.com/upload/drive/v3/files?uploadType=resumable&supportsAllDrives=True&upload_id=AEM5jnHsIx3wr0GPV7o4qY3RSpIt3-rvKqmhjji4ZlqOYfjge5QUCx36B8Nl_zD5AsyXtss878lfV959NILZyr4vZDfCc9GqnsKIovDnFSQJovY&session_crd=AHSoBRXAZzDXZXRV_-OniumHj4Xv0k1VUF65qt2d8XfFQrY6hsXsni8V6pgAlNpUwxBWo2jZlvbGnOPexK4&upload_protocol=resumable'
data = Path('/home/bridgeuser/video-2d/audition_10s_bundle.tar').read_bytes()
total, chunk, off = len(data), 2*1024*1024, 0
while off < total:
    part = data[off:off+chunk]
    cmd = 'upload, finalize' if off+len(part)>=total else 'upload'
    req = urllib.request.Request(URI, data=part, method='PUT', headers={'X-Goog-Upload-Offset':str(off),'X-Goog-Upload-Command':cmd,'X-Goog-Upload-Total-Size':str(total),'Content-Length':str(len(part))})
    with urllib.request.urlopen(req, timeout=60) as r:
        st = r.headers.get('X-Goog-Upload-Status'); body = r.read().decode('utf-8','ignore')
    off += len(part); print(f'OK {off}/{total} {st}', flush=True)
print('BODY:', body[:350])
